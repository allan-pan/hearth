use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use storage::value::Literal;

use crate::error::EngineResult;
use crate::exec::join::build::{HashBuildSink, HashBuildState};
use crate::exec::join::runtime_filter::{KeyMinMax, RuntimeFilters};
use crate::exec::join::table::PartitionHashTable;
use crate::exec::join::{hash_key, partition_of};
use crate::exec::{ExecContext, PhysicalOperator, SlotValue, Source, drive_async};
use crate::expr::{BinaryOp, Expr, ScalarValue};
use crate::logical::JoinType;

fn test_ctx(threads: usize, enable_runtime_filters: bool) -> ExecContext {
    let mut ctx = ExecContext::new(Arc::new(StorageRuntime::new(threads).unwrap()));
    ctx.enable_runtime_filters = enable_runtime_filters;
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
    state.partitions[part_id]
        .as_ref()
        .map_or(0, |table| table.probe(hash, bytes.as_ref()).count())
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
        if join_type.allows_probe_runtime_filter() {
            assert!(matches!(
                empty_state.runtime_filters,
                Some(RuntimeFilters::Empty)
            ));
        } else {
            assert!(empty_state.runtime_filters.is_none());
        }
        assert!(empty_state.partitions.iter().all(Option::is_none));
        assert!(empty_state.null_key_batches.is_empty());

        let null_state = run_build(
            HashBuildSink::new(kv_schema(), vec![col(0, "k")], join_type).unwrap(),
            vec![vec![all_null.clone()]],
            &ctx,
        );
        if join_type.allows_probe_runtime_filter() {
            assert!(matches!(
                null_state.runtime_filters,
                Some(RuntimeFilters::Empty)
            ));
        } else {
            assert!(null_state.runtime_filters.is_none());
        }
        assert!(null_state.partitions.iter().all(Option::is_none));
        let null_rows: usize = null_state
            .null_key_batches
            .iter()
            .map(|b| b.num_rows())
            .sum();
        let expected_nulls = if join_type.emits_unmatched_build() {
            2
        } else {
            0
        };
        assert_eq!(null_rows, expected_nulls);
    }
}

#[test]
fn multi_worker_build_flushes_staging_tracks_matches_and_builds_runtime_filters() {
    let num_workers = 4usize;
    let rows_per_worker = 18_000usize;
    let mut worker_batches = Vec::new();
    // Use 8 distinct valid keys so each worker exceeds PARTITION_FLUSH_ROWS per hot partition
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

        let total_rows: usize = state
            .partitions
            .iter()
            .filter_map(Option::as_ref)
            .map(PartitionHashTable::num_rows)
            .sum();
        assert_eq!(total_rows, expected_non_null);

        let non_empty_parts = state.partitions.iter().filter(|p| p.is_some()).count();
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

        let null_rows: usize = state.null_key_batches.iter().map(|b| b.num_rows()).sum();
        let tracks_unmatched = join_type.emits_unmatched_build();
        assert_eq!(null_rows, if tracks_unmatched { expected_null } else { 0 });

        let mut unmatched_total = 0usize;
        let mut buf = Vec::new();
        for table in state.partitions.iter().filter_map(Option::as_ref) {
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

    let non_empty: Vec<_> = state.partitions.iter().filter_map(Option::as_ref).collect();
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
