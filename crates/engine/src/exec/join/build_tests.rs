use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use storage::value::Literal;

use crate::error::EngineResult;
use crate::exec::join::build::{BuildNullKeys, BuildPartition, HashBuildSink, HashBuildState};
use crate::exec::join::runtime_filter::{KeyMinMax, RuntimeFilters};
use crate::exec::join::table::PartitionHashTable;
use crate::exec::join::{eval_join_keys, hash_key, partition_of};
use crate::exec::spill::{SpillFile, SpillReader};
use crate::exec::{ExecContext, PhysicalOperator, SlotValue, Source, drive_async};
use crate::expr::{BinaryOp, Expr, ScalarValue};
use crate::logical::JoinType;

fn test_ctx(threads: usize, enable_runtime_filters: bool) -> ExecContext {
    let mut ctx = ExecContext::new(Arc::new(StorageRuntime::new(threads).unwrap()));
    ctx.enable_runtime_filters = enable_runtime_filters;
    ctx
}

fn bounded_ctx(
    threads: usize,
    memory_limit: usize,
    spill_dir: PathBuf,
    enable_runtime_filters: bool,
) -> ExecContext {
    let mut ctx = test_ctx(threads, enable_runtime_filters);
    ctx.memory_limit = Some(memory_limit);
    ctx.spill_dir = Some(spill_dir);
    ctx
}

fn kv_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Utf8View, true),
    ]))
}

fn kv_batch(rows: &[(Option<i64>, Option<&str>)]) -> RecordBatch {
    let ks: Vec<Option<i64>> = rows.iter().map(|r| r.0).collect();
    let vs: Vec<Option<&str>> = rows.iter().map(|r| r.1).collect();
    RecordBatch::try_new(
        kv_schema(),
        vec![
            Arc::new(Int64Array::from(ks)),
            Arc::new(StringViewArray::from(vs)),
        ],
    )
    .unwrap()
}

fn col(index: usize, name: &str) -> Expr {
    Expr::Column {
        index,
        name: name.to_string(),
    }
}

struct PerWorkerSource {
    worker_batches: Vec<Vec<RecordBatch>>,
}

impl Source for PerWorkerSource {
    type Global = ();
    type Local = VecDeque<RecordBatch>;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(())
    }

    fn init_local(&self, _global: &Self::Global, worker_id: usize) -> Self::Local {
        self.worker_batches
            .get(worker_id)
            .cloned()
            .unwrap_or_default()
            .into()
    }

    async fn next(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        Ok(local.pop_front())
    }
}

fn run_build(
    sink: HashBuildSink,
    worker_batches: Vec<Vec<RecordBatch>>,
    ctx: &ExecContext,
) -> Arc<HashBuildState> {
    let worker_count = worker_batches.len().max(1);
    let source = PerWorkerSource { worker_batches };
    ctx.runtime.handle().block_on(async {
        drive_async(
            source,
            Vec::<PhysicalOperator>::new(),
            sink,
            &[],
            ctx,
            worker_count,
        )
        .await
        .unwrap()
    })
}

fn probe_partition_count(state: &HashBuildState, key_arrays: &[ArrayRef]) -> usize {
    let rows = state.converter.convert_columns(key_arrays).unwrap();
    let bytes = rows.row(0);
    let hash = hash_key(bytes.as_ref());
    let part_id = partition_of(hash);
    match &state.partitions[part_id] {
        BuildPartition::Resident(table) => table.probe(hash, bytes.as_ref()).count(),
        BuildPartition::Empty => 0,
        BuildPartition::Spilled(_) => panic!("expected resident partition for direct probe"),
    }
}

fn resident_tables(state: &HashBuildState) -> impl Iterator<Item = &PartitionHashTable> {
    state.partitions.iter().filter_map(|p| match p {
        BuildPartition::Resident(table) => Some(table),
        BuildPartition::Empty | BuildPartition::Spilled(_) => None,
    })
}

async fn spill_read_all(
    file: &SpillFile,
    runtime: &StorageRuntime,
) -> EngineResult<Vec<RecordBatch>> {
    let mut reader = SpillReader::open(file, runtime).await?;
    let mut out = Vec::new();
    while let Some(batch) = reader.next_batch(runtime).await? {
        out.push(batch);
    }
    Ok(out)
}

fn read_all_null_key_rows(state: &HashBuildState, runtime: &StorageRuntime) -> usize {
    match &state.null_keys {
        BuildNullKeys::Resident(batches) => batches.iter().map(RecordBatch::num_rows).sum(),
        BuildNullKeys::Spilled(file) => {
            let batches = runtime
                .handle()
                .block_on(spill_read_all(file, runtime))
                .unwrap();
            let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(total, file.row_count());
            total
        }
    }
}

fn collect_partition_key_counts(
    state: &HashBuildState,
    right_keys: &[Expr],
    runtime: &StorageRuntime,
) -> HashMap<i64, usize> {
    let mut counts = HashMap::new();
    for (part_id, part) in state.partitions.iter().enumerate() {
        let batches: Vec<RecordBatch> = match part {
            BuildPartition::Empty => continue,
            BuildPartition::Resident(table) => vec![table.batch().clone()],
            BuildPartition::Spilled(file) => {
                let batches = runtime
                    .handle()
                    .block_on(spill_read_all(file, runtime))
                    .unwrap();
                let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
                assert_eq!(rows, file.row_count());
                batches
            }
        };
        for batch in batches {
            let keys = eval_join_keys(&batch, right_keys).unwrap();
            assert!(keys.all_valid(), "partition {part_id} must not hold nulls");
            let key_rows = state.converter.convert_columns(&keys.arrays).unwrap();
            let ks = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..batch.num_rows() {
                let hash = hash_key(key_rows.row(i).as_ref());
                assert_eq!(partition_of(hash), part_id);
                *counts.entry(ks.value(i)).or_default() += 1;
            }
        }
    }
    counts
}

#[test]
fn build_rejects_empty_keys_and_formats_display() {
    assert!(HashBuildSink::new(kv_schema(), vec![], JoinType::Inner).is_err());
    let sink =
        HashBuildSink::new(kv_schema(), vec![col(0, "k"), col(1, "v")], JoinType::Right).unwrap();
    assert_eq!(sink.to_string(), "HashBuildSink: RIGHT, keys=[#0 k, #1 v]");
}

#[test]
fn empty_and_all_null_builds_respect_runtime_filter_and_null_semantics() {
    let all_null = kv_batch(&[(None, Some("a")), (None, Some("b"))]);
    let ctx = test_ctx(2, true);

    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
    ] {
        let empty_state = run_build(
            HashBuildSink::new(kv_schema(), vec![col(0, "k")], join_type).unwrap(),
            vec![vec![RecordBatch::new_empty(kv_schema())]],
            &ctx,
        );
        assert!(!empty_state.has_spilled());
        assert!(empty_state.spill_dir.path().is_none());
        if join_type.allows_probe_runtime_filter() {
            assert!(matches!(
                empty_state.runtime_filters,
                Some(RuntimeFilters::Empty)
            ));
        } else {
            assert!(empty_state.runtime_filters.is_none());
        }
        assert!(
            empty_state
                .partitions
                .iter()
                .all(|p| matches!(p, BuildPartition::Empty))
        );
        assert_eq!(read_all_null_key_rows(&empty_state, &ctx.runtime), 0);

        let null_state = run_build(
            HashBuildSink::new(kv_schema(), vec![col(0, "k")], join_type).unwrap(),
            vec![vec![all_null.clone()]],
            &ctx,
        );
        assert!(!null_state.has_spilled());
        assert!(null_state.spill_dir.path().is_none());
        if join_type.allows_probe_runtime_filter() {
            assert!(matches!(
                null_state.runtime_filters,
                Some(RuntimeFilters::Empty)
            ));
        } else {
            assert!(null_state.runtime_filters.is_none());
        }
        assert!(
            null_state
                .partitions
                .iter()
                .all(|p| matches!(p, BuildPartition::Empty))
        );
        let expected_nulls = if join_type.emits_unmatched_build() {
            2
        } else {
            0
        };
        assert_eq!(
            read_all_null_key_rows(&null_state, &ctx.runtime),
            expected_nulls
        );
    }
}

#[test]
fn multi_worker_build_flushes_staging_tracks_matches_and_builds_runtime_filters() {
    let num_workers = 4usize;
    let rows_per_worker = 18_000usize;
    let mut worker_batches = Vec::new();
    // Use 8 distinct valid keys so each worker exceeds SCATTER_FLUSH_ROWS per hot partition
    // and triggers concurrent global partition flushes during sink.
    for w in 0..num_workers {
        let mut rows = Vec::with_capacity(rows_per_worker);
        for i in 0..rows_per_worker {
            let global_i = w * rows_per_worker + i;
            if global_i.is_multiple_of(10) {
                // Partial NULL compound key: k must be excluded from min/max and partitions.
                rows.push((Some(-10_000 - global_i as i64), None));
            } else if global_i.is_multiple_of(17) {
                rows.push((None, Some("z_excluded")));
            } else {
                rows.push((Some((global_i % 8) as i64), Some("ok")));
            }
        }
        worker_batches.push(vec![
            kv_batch(&rows[..rows_per_worker / 2]),
            kv_batch(&rows[rows_per_worker / 2..]),
        ]);
    }

    let mut expected_non_null = 0usize;
    let mut expected_null = 0usize;
    let mut expected_key_counts = HashMap::<i64, usize>::new();
    for batches in &worker_batches {
        for batch in batches {
            let ks = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let vs = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                if ks.is_null(i) || vs.is_null(i) {
                    expected_null += 1;
                } else {
                    expected_non_null += 1;
                    *expected_key_counts.entry(ks.value(i)).or_default() += 1;
                }
            }
        }
    }
    let expected_min = *expected_key_counts.keys().min().unwrap();
    let expected_max = *expected_key_counts.keys().max().unwrap();

    let ctx = test_ctx(4, true);
    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
    ] {
        let sink =
            HashBuildSink::new(kv_schema(), vec![col(0, "k"), col(1, "v")], join_type).unwrap();
        let state = run_build(sink, worker_batches.clone(), &ctx);
        assert!(!state.has_spilled());
        assert!(state.spill_dir.path().is_none());

        let total_rows: usize = resident_tables(&state)
            .map(PartitionHashTable::num_rows)
            .sum();
        assert_eq!(total_rows, expected_non_null);

        let non_empty_parts = resident_tables(&state).count();
        assert!(non_empty_parts > 1);

        for (&k, &expected_count) in &expected_key_counts {
            let got = probe_partition_count(
                &state,
                &[
                    Arc::new(Int64Array::from(vec![k])),
                    Arc::new(StringViewArray::from(vec!["ok"])),
                ],
            );
            assert_eq!(got, expected_count);
        }

        let tracks_unmatched = join_type.emits_unmatched_build();
        assert_eq!(
            read_all_null_key_rows(&state, &ctx.runtime),
            if tracks_unmatched { expected_null } else { 0 }
        );

        let mut unmatched_total = 0usize;
        let mut buf = Vec::new();
        for table in resident_tables(&state) {
            let mut cursor = 0;
            while cursor < table.num_rows() {
                cursor = table.collect_unmatched(cursor, 512, &mut buf);
                unmatched_total += buf.len();
            }
        }
        assert_eq!(
            unmatched_total,
            if tracks_unmatched {
                expected_non_null
            } else {
                0
            }
        );

        if join_type.allows_probe_runtime_filter() {
            let Some(RuntimeFilters::Active {
                key_ranges,
                bloom,
                converter,
            }) = &state.runtime_filters
            else {
                panic!("expected active runtime filters");
            };
            assert_eq!(key_ranges.len(), 2);

            let Some(KeyMinMax { min, max }) = &key_ranges[0] else {
                panic!("expected key 0 min/max");
            };
            assert!(matches!(min, Literal::Int64(v) if *v == expected_min));
            assert!(matches!(max, Literal::Int64(v) if *v == expected_max));
            let Some(KeyMinMax { min, max }) = &key_ranges[1] else {
                panic!("expected key 1 min/max");
            };
            assert!(matches!(min, Literal::Utf8(v) if v == "ok"));
            assert!(matches!(max, Literal::Utf8(v) if v == "ok"));

            let bloom = bloom.as_ref().expect("expected bloom filter");
            for &k in expected_key_counts.keys() {
                let rows = converter
                    .convert_columns(&[
                        Arc::new(Int64Array::from(vec![k])),
                        Arc::new(StringViewArray::from(vec!["ok"])),
                    ])
                    .unwrap();
                assert!(bloom.contains(hash_key(rows.row(0).as_ref())));
            }
        } else {
            assert!(state.runtime_filters.is_none());
        }
    }
}

#[test]
fn disabled_runtime_filters_context_omits_filters_for_inner_and_right() {
    let batch = kv_batch(&[(Some(1), Some("a")), (Some(2), Some("b"))]);
    let disabled_ctx = test_ctx(2, false);

    for join_type in [JoinType::Inner, JoinType::Right] {
        let non_empty = run_build(
            HashBuildSink::new(kv_schema(), vec![col(0, "k")], join_type).unwrap(),
            vec![vec![batch.clone()]],
            &disabled_ctx,
        );
        assert!(non_empty.runtime_filters.is_none());

        let empty = run_build(
            HashBuildSink::new(kv_schema(), vec![col(0, "k")], join_type).unwrap(),
            vec![vec![RecordBatch::new_empty(kv_schema())]],
            &disabled_ctx,
        );
        assert!(empty.runtime_filters.is_none());
    }
}

#[test]
fn single_key_full_batch_fast_path_and_expression_key() {
    let rows: Vec<_> = (0..1_500).map(|_| (Some(7), Some("same"))).collect();
    let batch = kv_batch(&rows);

    let key_expr = Expr::Binary {
        left: Box::new(col(0, "k")),
        op: BinaryOp::Add,
        right: Box::new(Expr::Literal(ScalarValue::Int64(1))),
    };
    let ctx = test_ctx(2, true);
    let sink = HashBuildSink::new(kv_schema(), vec![key_expr], JoinType::Inner).unwrap();
    let state = run_build(sink, vec![vec![batch]], &ctx);
    assert_eq!(state.right_schema, kv_schema());
    assert_eq!(state.key_types, vec![DataType::Int64]);

    let non_empty: Vec<_> = resident_tables(&state).collect();
    assert_eq!(non_empty.len(), 1);
    assert_eq!(non_empty[0].num_rows(), 1_500);
    assert_eq!(
        probe_partition_count(&state, &[Arc::new(Int64Array::from(vec![8]))]),
        1_500
    );
    assert_eq!(
        probe_partition_count(&state, &[Arc::new(Int64Array::from(vec![7]))]),
        0
    );
    let original_k = non_empty[0]
        .batch()
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(original_k.value(0), 7);
}

#[test]
fn unsupported_min_max_key_type_still_emits_bloom_filter() {
    let schema = Arc::new(Schema::new(vec![Field::new("f", DataType::Float64, false)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Float64Array::from(vec![1.5, 2.5, 3.5]))],
    )
    .unwrap();
    let ctx = test_ctx(1, true);
    let sink = HashBuildSink::new(schema, vec![col(0, "f")], JoinType::Inner).unwrap();
    let state = run_build(sink, vec![vec![batch]], &ctx);

    let Some(RuntimeFilters::Active {
        key_ranges,
        bloom: Some(bloom),
        converter,
    }) = &state.runtime_filters
    else {
        panic!("expected active runtime filters with bloom");
    };
    assert_eq!(key_ranges.len(), 1);
    assert!(key_ranges[0].is_none());
    let rows = converter
        .convert_columns(&[Arc::new(Float64Array::from(vec![2.5]))])
        .unwrap();
    assert!(bloom.contains(hash_key(rows.row(0).as_ref())));
}

#[test]
fn forced_spill_evicts_partitions_preserves_all_rows_and_cleans_up_dir() {
    let spill_root = tempfile::tempdir().unwrap();
    let payload = "p".repeat(64);
    let mut worker_batches = Vec::new();
    let mut expected_counts = HashMap::<i64, usize>::new();
    let mut expected_nulls = 0usize;

    for w in 0..4usize {
        let mut batches = Vec::new();
        for b in 0..4usize {
            let mut rows = Vec::with_capacity(512);
            for i in 0..512usize {
                let global_i = (w * 4 + b) * 512 + i;
                if global_i.is_multiple_of(13) {
                    rows.push((None, Some(payload.as_str())));
                    expected_nulls += 1;
                } else {
                    let key = (global_i % 400) as i64;
                    rows.push((Some(key), Some(payload.as_str())));
                    *expected_counts.entry(key).or_default() += 1;
                }
            }
            batches.push(kv_batch(&rows));
        }
        worker_batches.push(batches);
    }

    let ctx = bounded_ctx(4, 64 * 1024, spill_root.path().to_path_buf(), true);
    let right_keys = vec![col(0, "k")];

    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
    ] {
        let sink = HashBuildSink::new(kv_schema(), right_keys.clone(), join_type).unwrap();
        let state = run_build(sink, worker_batches.clone(), &ctx);

        assert!(state.has_spilled());
        let spill_path = state
            .spill_dir
            .path()
            .expect("spilled build must create spill directory");
        assert!(spill_path.starts_with(spill_root.path()));
        assert!(spill_path.exists());

        let spilled_count = state
            .partitions
            .iter()
            .filter(|p| matches!(p, BuildPartition::Spilled(_)))
            .count();
        assert!(spilled_count > 0);

        let got_counts = collect_partition_key_counts(&state, &right_keys, &ctx.runtime);
        assert_eq!(got_counts, expected_counts);

        let got_nulls = read_all_null_key_rows(&state, &ctx.runtime);
        assert_eq!(
            got_nulls,
            if join_type.emits_unmatched_build() {
                expected_nulls
            } else {
                0
            }
        );

        if join_type.allows_probe_runtime_filter() {
            let Some(RuntimeFilters::Active {
                key_ranges, bloom, ..
            }) = &state.runtime_filters
            else {
                panic!("expected active runtime filters under 64 KiB spill");
            };
            // Below 1 MiB limit, spilled bloom is omitted while min/max bounds remain active.
            assert!(bloom.is_none());
            let Some(KeyMinMax { min, max }) = &key_ranges[0] else {
                panic!("expected key 0 min/max");
            };
            assert!(matches!(min, Literal::Int64(0)));
            assert!(matches!(max, Literal::Int64(399)));
        } else {
            assert!(state.runtime_filters.is_none());
        }

        drop(state);
        assert!(
            !spill_path.exists(),
            "spill directory must clean up on drop"
        );
    }
}

#[test]
fn all_null_outer_build_spills_null_key_rows_under_tight_limit() {
    let spill_root = tempfile::tempdir().unwrap();
    let payload = "n".repeat(96);
    let rows: Vec<_> = (0..1_024).map(|_| (None, Some(payload.as_str()))).collect();
    let batch = kv_batch(&rows);
    let worker_batches = vec![
        vec![batch.clone(), batch.clone()],
        vec![batch.clone(), batch],
    ];

    let ctx = bounded_ctx(2, 64 * 1024, spill_root.path().to_path_buf(), true);
    for join_type in [JoinType::Right, JoinType::Full] {
        let sink = HashBuildSink::new(kv_schema(), vec![col(0, "k")], join_type).unwrap();
        let state = run_build(sink, worker_batches.clone(), &ctx);

        assert!(!state.has_spilled());
        assert!(matches!(state.null_keys, BuildNullKeys::Spilled(_)));
        assert_eq!(read_all_null_key_rows(&state, &ctx.runtime), 4_096);
        if join_type.allows_probe_runtime_filter() {
            assert!(matches!(state.runtime_filters, Some(RuntimeFilters::Empty)));
        } else {
            assert!(state.runtime_filters.is_none());
        }

        let spill_path = state.spill_dir.path().unwrap();
        drop(state);
        assert!(!spill_path.exists());
    }
}

#[test]
fn finalize_spill_before_build_evicts_when_index_overhead_exceeds_limit() {
    let spill_root = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let n = 8_000usize;
    let ks: Vec<i64> = (0..n as i64).collect();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ks))]).unwrap();

    // Raw batch (64 KiB) + hashes (64 KiB) = 128 KiB, which fits under a 160 KiB limit during
    // sink, while hash-table buckets + next + row keys push finalize past 160 KiB.
    let raw_bytes = batch.get_array_memory_size() + n * std::mem::size_of::<u64>();
    let limit = raw_bytes + 32 * 1024;
    let ctx = bounded_ctx(2, limit, spill_root.path().to_path_buf(), true);
    let right_keys = vec![col(0, "k")];
    let sink = HashBuildSink::new(schema, right_keys.clone(), JoinType::Inner).unwrap();
    let state = run_build(sink, vec![vec![batch]], &ctx);

    assert!(state.has_spilled());
    let spilled = state
        .partitions
        .iter()
        .filter(|p| matches!(p, BuildPartition::Spilled(_)))
        .count();
    let resident = resident_tables(&state).count();
    assert!(spilled > 0);
    assert!(resident > 0);

    let got_counts = collect_partition_key_counts(&state, &right_keys, &ctx.runtime);
    assert_eq!(got_counts.len(), n);
    assert!(got_counts.values().all(|&c| c == 1));
}

#[test]
fn spilled_build_over_one_mib_limit_populates_shared_bloom_for_spilled_and_resident_keys() {
    let spill_root = tempfile::tempdir().unwrap();
    let payload = "x".repeat(256);
    let mut worker_batches = Vec::new();
    let mut expected_keys = HashMap::<i64, usize>::new();

    // ~8,000 rows * ~270 B = ~2.1 MiB payload, forcing spill under 1 MiB limit while staying
    // well below the 64 KiB spilled bloom's 131,072-key saturation cap.
    for w in 0..4usize {
        let mut rows = Vec::with_capacity(2_000);
        for i in 0..2_000usize {
            let key = (w * 2_000 + i) as i64;
            rows.push((Some(key), Some(payload.as_str())));
            *expected_keys.entry(key).or_default() += 1;
        }
        worker_batches.push(vec![kv_batch(&rows[..1_000]), kv_batch(&rows[1_000..])]);
    }

    let ctx = bounded_ctx(4, 1024 * 1024, spill_root.path().to_path_buf(), true);
    let right_keys = vec![col(0, "k")];
    let sink = HashBuildSink::new(kv_schema(), right_keys.clone(), JoinType::Inner).unwrap();
    let state = run_build(sink, worker_batches.clone(), &ctx);

    assert!(state.has_spilled());
    let spilled = state
        .partitions
        .iter()
        .filter(|p| matches!(p, BuildPartition::Spilled(_)))
        .count();
    let resident = resident_tables(&state).count();
    assert!(spilled > 0);
    assert!(resident > 0);

    let got_counts = collect_partition_key_counts(&state, &right_keys, &ctx.runtime);
    assert_eq!(got_counts, expected_keys);

    let Some(RuntimeFilters::Active {
        key_ranges,
        bloom: Some(bloom),
        converter,
    }) = &state.runtime_filters
    else {
        panic!("expected active runtime filters with spilled bloom");
    };
    let Some(KeyMinMax { min, max }) = &key_ranges[0] else {
        panic!("expected key 0 min/max");
    };
    assert!(matches!(min, Literal::Int64(0)));
    assert!(matches!(max, Literal::Int64(7_999)));

    for &key in expected_keys.keys() {
        let rows = converter
            .convert_columns(&[Arc::new(Int64Array::from(vec![key]))])
            .unwrap();
        assert!(
            bloom.contains(hash_key(rows.row(0).as_ref())),
            "spilled bloom false negative for key {key}"
        );
    }

    // Disabling runtime filters on a spilled build must still omit filters.
    let disabled_ctx = bounded_ctx(4, 1024 * 1024, spill_root.path().to_path_buf(), false);
    let disabled_sink = HashBuildSink::new(kv_schema(), right_keys, JoinType::Inner).unwrap();
    let disabled_state = run_build(disabled_sink, worker_batches, &disabled_ctx);
    assert!(disabled_state.has_spilled());
    assert!(disabled_state.runtime_filters.is_none());
}

#[test]
fn oversaturated_spilled_bloom_is_dropped_while_min_max_stays_active() {
    let spill_root = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    // 1 MiB limit allocates a 64 KiB (524,288-bit) spilled bloom, useful up to 131,072 rows.
    // Feed 140,000 rows so the build spills AND exceeds the bloom saturation cap.
    let rows_per_worker = 35_000i64;
    let mut worker_batches = Vec::new();
    for w in 0..4i64 {
        let start = w * rows_per_worker;
        let ks: Vec<i64> = (start..start + rows_per_worker).collect();
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ks))]).unwrap();
        worker_batches.push(vec![batch]);
    }

    let ctx = bounded_ctx(4, 1024 * 1024, spill_root.path().to_path_buf(), true);
    let right_keys = vec![col(0, "k")];
    let sink = HashBuildSink::new(schema, right_keys.clone(), JoinType::Inner).unwrap();
    let state = run_build(sink, worker_batches, &ctx);

    assert!(state.has_spilled());
    let Some(RuntimeFilters::Active {
        key_ranges, bloom, ..
    }) = &state.runtime_filters
    else {
        panic!("expected active min/max runtime filter after dropping oversaturated bloom");
    };
    assert!(bloom.is_none());
    let Some(KeyMinMax { min, max }) = &key_ranges[0] else {
        panic!("expected key 0 min/max");
    };
    assert!(matches!(min, Literal::Int64(0)));
    assert!(matches!(max, Literal::Int64(139_999)));

    let got_counts = collect_partition_key_counts(&state, &right_keys, &ctx.runtime);
    assert_eq!(got_counts.len(), 140_000);
}

#[test]
fn finalize_spill_before_build_evicts_null_keys_when_largest() {
    let spill_root = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    // 2,000 null rows (~16 KiB) + 8,000 valid rows split across 64 partitions (~4-5 KiB projected
    // each) so null_keys is larger than any single keyed partition.
    let mut vals: Vec<Option<i64>> = Vec::with_capacity(10_000);
    vals.resize(2_000, None);
    vals.extend((0..8_000i64).map(Some));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vals))]).unwrap();

    let right_keys = vec![col(0, "k")];
    let unlimited = run_build(
        HashBuildSink::new(schema.clone(), right_keys.clone(), JoinType::Right).unwrap(),
        vec![vec![batch.clone()]],
        &test_ctx(1, true),
    );
    let projected_resident: usize = resident_tables(&unlimited)
        .map(PartitionHashTable::estimated_bytes)
        .sum();
    // Choose a limit slightly above the projected resident tables so sink never spills, finalize
    // exceeds the limit because of null_keys, and spilling null_keys alone brings memory under
    // the limit while keeping every keyed partition resident.
    let limit = projected_resident + 4 * 1024;
    let ctx = bounded_ctx(1, limit, spill_root.path().to_path_buf(), true);
    let sink = HashBuildSink::new(schema, right_keys.clone(), JoinType::Right).unwrap();
    let state = run_build(sink, vec![vec![batch]], &ctx);

    assert!(!state.has_spilled());
    assert!(matches!(state.null_keys, BuildNullKeys::Spilled(_)));
    assert_eq!(read_all_null_key_rows(&state, &ctx.runtime), 2_000);
    let got_counts = collect_partition_key_counts(&state, &right_keys, &ctx.runtime);
    assert_eq!(got_counts.len(), 8_000);
}

#[test]
fn all_null_outer_build_spills_in_finalize_when_combine_exceeds_limit() {
    let spill_root = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    // Under a 64 KiB limit with 4 workers, each worker's staging cap is 4 KiB.
    // Batch 1 (1,600 nulls per worker -> ~12.8 KiB each) flushes ~51.2 KiB into global null_keys
    // without exceeding 64 KiB during sink; batch 2 (420 nulls per worker -> ~3.4 KiB each) stays
    // under the 4 KiB staging cap during sink, then combine pushes global null_keys to ~65 KiB so
    // finalize must spill it.
    let batch1 = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![None; 1_600]))],
    )
    .unwrap();
    let batch2 = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![None; 420]))],
    )
    .unwrap();
    let worker_batches: Vec<Vec<RecordBatch>> = (0..4)
        .map(|_| vec![batch1.clone(), batch2.clone()])
        .collect();

    let ctx = bounded_ctx(4, 64 * 1024, spill_root.path().to_path_buf(), true);
    let sink = HashBuildSink::new(schema, vec![col(0, "k")], JoinType::Right).unwrap();
    let state = run_build(sink, worker_batches, &ctx);

    assert!(!state.has_spilled());
    assert!(matches!(state.null_keys, BuildNullKeys::Spilled(_)));
    assert!(matches!(state.runtime_filters, Some(RuntimeFilters::Empty)));
    assert_eq!(read_all_null_key_rows(&state, &ctx.runtime), 8_080);
}

#[test]
fn finalize_only_keyed_spill_over_one_mib_allocates_spilled_bloom() {
    let spill_root = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    // 60,000 i64 rows -> ~480 KiB raw + ~480 KiB hashes = ~960 KiB (< 1 MiB during sink),
    // while finalize hash-table index + key rows push projected memory well past 1 MiB.
    let n = 60_000usize;
    let ks: Vec<i64> = (0..n as i64).collect();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ks))]).unwrap();

    let ctx = bounded_ctx(1, 1024 * 1024, spill_root.path().to_path_buf(), true);
    let right_keys = vec![col(0, "k")];
    let sink = HashBuildSink::new(schema, right_keys.clone(), JoinType::Inner).unwrap();
    let state = run_build(sink, vec![vec![batch]], &ctx);

    assert!(state.has_spilled());
    let Some(RuntimeFilters::Active {
        bloom: Some(bloom),
        converter,
        ..
    }) = &state.runtime_filters
    else {
        panic!("expected spilled bloom allocated during finalize spill-before-build");
    };
    for k in (0..n as i64).step_by(97) {
        let rows = converter
            .convert_columns(&[Arc::new(Int64Array::from(vec![k]))])
            .unwrap();
        assert!(bloom.contains(hash_key(rows.row(0).as_ref())));
    }
    let got_counts = collect_partition_key_counts(&state, &right_keys, &ctx.runtime);
    assert_eq!(got_counts.len(), n);
}

#[test]
fn resident_build_omits_optional_bloom_instead_of_spilling_when_tables_fit() {
    let spill_root = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    // 4,000 rows need a 8 KiB adaptive bloom; size the memory limit so all 64 resident tables fit
    // with < 8 KiB headroom remaining, keeping everything resident and omitting only the bloom.
    let n = 4_000usize;
    let ks: Vec<i64> = (0..n as i64).collect();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ks))]).unwrap();
    let unlimited = run_build(
        HashBuildSink::new(schema.clone(), vec![col(0, "k")], JoinType::Inner).unwrap(),
        vec![vec![batch.clone()]],
        &test_ctx(1, true),
    );
    let projected_resident: usize = resident_tables(&unlimited)
        .map(PartitionHashTable::estimated_bytes)
        .sum();
    let limit = projected_resident + 1_024;
    let ctx = bounded_ctx(1, limit, spill_root.path().to_path_buf(), true);
    let state = run_build(
        HashBuildSink::new(schema, vec![col(0, "k")], JoinType::Inner).unwrap(),
        vec![vec![batch]],
        &ctx,
    );

    assert!(!state.has_spilled());
    assert!(state.spill_dir.path().is_none());
    let Some(RuntimeFilters::Active {
        key_ranges, bloom, ..
    }) = &state.runtime_filters
    else {
        panic!("expected min/max runtime filter even when bloom exceeds headroom");
    };
    assert!(bloom.is_none());
    assert!(key_ranges[0].is_some());
}

#[test]
fn finalize_accounts_for_exact_wide_string_key_row_bytes() {
    let spill_root = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "k",
        DataType::Utf8View,
        false,
    )]));
    // 512-byte unique string keys: converted key rows alone take ~260 KiB for 500 rows, which
    // would be missed by a fixed 24-byte-per-row guess but must trigger finalize spilling here.
    let strings: Vec<String> = (0..500usize)
        .map(|i| format!("{i:08}_{}", "w".repeat(503)))
        .collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringViewArray::from(
            strings.iter().map(String::as_str).collect::<Vec<_>>(),
        ))],
    )
    .unwrap();

    let unlimited = run_build(
        HashBuildSink::new(schema.clone(), vec![col(0, "k")], JoinType::Inner).unwrap(),
        vec![vec![batch.clone()]],
        &test_ctx(1, true),
    );
    let raw_compacted_plus_hashes: usize = resident_tables(&unlimited)
        .map(|t| t.batch().get_array_memory_size() + t.num_rows() * std::mem::size_of::<u64>())
        .sum();
    let exact_resident_bytes: usize = resident_tables(&unlimited)
        .map(PartitionHashTable::estimated_bytes)
        .sum();
    // Place the limit comfortably above raw data + hashes (and above a 24 B/row key guess) yet
    // well below the real hash-table + wide-string-key footprint so finalize spills.
    let limit = raw_compacted_plus_hashes + 48 * 1024;
    assert!(exact_resident_bytes > limit + 100 * 1024);

    let ctx = bounded_ctx(1, limit, spill_root.path().to_path_buf(), true);
    let state = run_build(
        HashBuildSink::new(schema, vec![col(0, "k")], JoinType::Inner).unwrap(),
        vec![vec![batch]],
        &ctx,
    );
    assert!(state.has_spilled());
    let resident_bytes: usize = resident_tables(&state)
        .map(PartitionHashTable::estimated_bytes)
        .sum();
    assert!(resident_bytes < exact_resident_bytes);
    assert!(resident_bytes <= limit + 8 * 1024);
}
