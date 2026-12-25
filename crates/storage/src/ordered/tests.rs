use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, Float64Array, Int64Array, StringViewArray, TimestampNanosecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use futures::FutureExt;

use super::*;
use crate::ingest::{SyncPolicy, TableWriter, WriteConfig};
use crate::scan::CmpOp;
use crate::table::TableSpec;
use crate::value::Literal;

fn partition_is_disjoint(handle: &OrderedScanHandle, idx: usize) -> bool {
    matches!(
        *handle.partitions[idx].lock().unwrap(),
        Some(PartitionPlan::Disjoint { .. })
    )
}

fn partition_is_merge(handle: &OrderedScanHandle, idx: usize) -> bool {
    matches!(
        *handle.partitions[idx].lock().unwrap(),
        Some(PartitionPlan::Merge { .. })
    )
}

fn sym_ts_schema(nullable: bool) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, nullable),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            nullable,
        ),
        Field::new("val", DataType::Int64, false),
    ]))
}

fn sym_ts_batch(schema: &SchemaRef, rows: &[(Option<&str>, Option<i64>, i64)]) -> RecordBatch {
    let syms: Vec<Option<&str>> = rows.iter().map(|r| r.0).collect();
    let ts: Vec<Option<i64>> = rows.iter().map(|r| r.1).collect();
    let vals: Vec<i64> = rows.iter().map(|r| r.2).collect();
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(StringViewArray::from(syms)) as ArrayRef,
            Arc::new(TimestampNanosecondArray::from(ts)) as ArrayRef,
            Arc::new(Int64Array::from(vals)) as ArrayRef,
        ],
    )
    .unwrap()
}

fn flush_sorted_files(
    rt: &Arc<StorageRuntime>,
    schema: SchemaRef,
    sort_key: &[&str],
    file_batches: Vec<RecordBatch>,
    mem_batches: Vec<RecordBatch>,
) -> (Snapshot, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let spec = TableSpec::new(schema, sort_key.iter().copied()).unwrap();
    let writer = TableWriter::create(
        Arc::clone(rt),
        dir.path().join("tbl"),
        spec,
        WriteConfig {
            sync: SyncPolicy::None,
            flush_rows: NonZeroUsize::new(10_000_000).unwrap(),
        },
    )
    .unwrap();
    for batch in file_batches {
        writer.append(batch).unwrap();
        writer.flush().unwrap();
    }
    for batch in mem_batches {
        writer.append(batch).unwrap();
    }
    let snap = writer.snapshot();
    drop(writer);
    (snap, dir)
}

fn collect_ordered(
    rt: &StorageRuntime,
    handle: &OrderedScanHandle,
) -> Vec<(Option<String>, Option<i64>, i64)> {
    rt.handle().block_on(async {
        let mut out = Vec::new();
        for p in 0..handle.partition_count() {
            let mut worker = handle
                .take_worker(p)
                .expect("partition should be available");
            while let Some(batch) = worker.next_batch().await {
                let batch = batch.unwrap();
                let syms = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                let ts = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<TimestampNanosecondArray>()
                    .unwrap();
                let vals = batch
                    .column(2)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                for i in 0..batch.num_rows() {
                    let s = (!syms.is_null(i)).then(|| syms.value(i).to_owned());
                    let t = (!ts.is_null(i)).then(|| ts.value(i));
                    out.push((s, t, vals.value(i)));
                }
            }
        }
        out
    })
}

fn expected_nulls_last(
    mut rows: Vec<(Option<String>, Option<i64>, i64)>,
) -> Vec<(Option<String>, Option<i64>, i64)> {
    rows.sort_by(|a, b| {
        let cmp_opt = |x: &Option<String>, y: &Option<String>| match (x, y) {
            (Some(a), Some(b)) => a.cmp(b),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        };
        let cmp_i64 = |x: Option<i64>, y: Option<i64>| match (x, y) {
            (Some(a), Some(b)) => a.cmp(&b),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        };
        cmp_opt(&a.0, &b.0)
            .then_with(|| cmp_i64(a.1, b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    rows
}

#[test]
fn disjoint_fast_path_activates_for_non_overlapping_files_and_merges_on_composite_tie() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(false);

    // Non-overlapping on sym: file 1 [AAPL..GOOG], file 2 [MSFT..TSLA] (flushed out of order).
    let f1 = sym_ts_batch(
        &schema,
        &[(Some("MSFT"), Some(10), 1), (Some("TSLA"), Some(20), 2)],
    );
    let f2 = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(30), 3), (Some("GOOG"), Some(40), 4)],
    );
    let (snap, _dir) =
        flush_sorted_files(&rt, schema.clone(), &["sym", "ts"], vec![f1, f2], vec![]);

    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::all(&schema),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_disjoint(&handle, 0));
    let rows = collect_ordered(&rt, &handle);
    assert_eq!(
        rows,
        vec![
            (Some("AAPL".into()), Some(30), 3),
            (Some("GOOG".into()), Some(40), 4),
            (Some("MSFT".into()), Some(10), 1),
            (Some("TSLA".into()), Some(20), 2),
        ]
    );

    // Boundary equality on composite sort key (sym, ts): f1 max sym == f2 min sym ("GOOG")
    // MUST force k-way merge so (GOOG, 5) precedes (GOOG, 50).
    let t1 = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(1), 1), (Some("GOOG"), Some(50), 2)],
    );
    let t2 = sym_ts_batch(
        &schema,
        &[(Some("GOOG"), Some(5), 3), (Some("MSFT"), Some(1), 4)],
    );
    let (tie_snap, _dir2) =
        flush_sorted_files(&rt, schema.clone(), &["sym", "ts"], vec![t1, t2], vec![]);
    let tie_handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &tie_snap,
            &Projection::all(&schema),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_merge(&tie_handle, 0));
    assert_eq!(
        collect_ordered(&rt, &tie_handle),
        vec![
            (Some("AAPL".into()), Some(1), 1),
            (Some("GOOG".into()), Some(5), 3),
            (Some("GOOG".into()), Some(50), 2),
            (Some("MSFT".into()), Some(1), 4),
        ]
    );

    // Single-column sort key with boundary equality (f1.max == f2.min) stays on Disjoint fast path.
    let s1 = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(1), 1), (Some("GOOG"), Some(50), 2)],
    );
    let s2 = sym_ts_batch(
        &schema,
        &[(Some("GOOG"), Some(5), 3), (Some("MSFT"), Some(1), 4)],
    );
    let (single_snap, _dir3) =
        flush_sorted_files(&rt, schema.clone(), &["sym"], vec![s1, s2], vec![]);
    let single_handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &single_snap,
            &Projection::all(&schema),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_disjoint(&single_handle, 0));
}

#[test]
fn kway_merge_combines_overlapping_files_live_memory_nulls_last_and_duplicates() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(true);

    let f1 = sym_ts_batch(
        &schema,
        &[
            (Some("AAPL"), Some(10), 1),
            (Some("AAPL"), Some(30), 2),
            (Some("MSFT"), Some(20), 3),
            (None, Some(5), 4),
        ],
    );
    let f2 = sym_ts_batch(
        &schema,
        &[
            (Some("AAPL"), Some(20), 5),
            (Some("AAPL"), None, 6),
            (Some("GOOG"), Some(15), 7),
            (None, None, 8),
        ],
    );
    // Unsorted live memory batch with overlapping keys, duplicates, and NULLs.
    let mem = sym_ts_batch(
        &schema,
        &[
            (None, Some(1), 9),
            (Some("AAPL"), Some(20), 10),
            (Some("GOOG"), Some(10), 11),
            (Some("MSFT"), None, 12),
        ],
    );

    let (snap, _dir) =
        flush_sorted_files(&rt, schema.clone(), &["sym", "ts"], vec![f1, f2], vec![mem]);

    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::all(&schema),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_merge(&handle, 0));
    let got = collect_ordered(&rt, &handle);

    let expected = expected_nulls_last(vec![
        (Some("AAPL".into()), Some(10), 1),
        (Some("AAPL".into()), Some(20), 5),
        (Some("AAPL".into()), Some(20), 10),
        (Some("AAPL".into()), Some(30), 2),
        (Some("AAPL".into()), None, 6),
        (Some("GOOG".into()), Some(10), 11),
        (Some("GOOG".into()), Some(15), 7),
        (Some("MSFT".into()), Some(20), 3),
        (Some("MSFT".into()), None, 12),
        (None, Some(1), 9),
        (None, Some(5), 4),
        (None, None, 8),
    ]);
    assert_eq!(got.len(), expected.len());
    let got_keys: Vec<_> = got.iter().map(|r| (r.0.clone(), r.1)).collect();
    let exp_keys: Vec<_> = expected.iter().map(|r| (r.0.clone(), r.1)).collect();
    assert_eq!(got_keys, exp_keys);
    assert_eq!(expected_nulls_last(got), expected);
}

#[test]
fn key_range_partitioning_matches_single_worker_across_1_2_4_8_workers_with_nulls() {
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let schema = sym_ts_schema(true);

    // Two tightly interleaved files spanning 16 symbols x 1,500 rows + trailing NULLs (~24k rows).
    let mut f1_rows = Vec::new();
    let mut f2_rows = Vec::new();
    let syms: Vec<String> = (0..16).map(|i| format!("SYM{i:02}")).collect();
    for (s_idx, sym) in syms.iter().enumerate() {
        for j in 0..1_500i64 {
            let ts = j * 100 + (s_idx as i64);
            if j % 2 == 0 {
                f1_rows.push((Some(sym.as_str()), Some(ts), j));
            } else {
                f2_rows.push((Some(sym.as_str()), Some(ts), j));
            }
        }
    }
    f1_rows.push((None, Some(10), 99_001));
    f2_rows.push((None, Some(20), 99_002));
    f2_rows.push((None, None, 99_003));

    let f1 = sym_ts_batch(&schema, &f1_rows);
    let f2 = sym_ts_batch(&schema, &f2_rows);
    let mem = sym_ts_batch(
        &schema,
        &[(Some("SYM03"), Some(50), 88_001), (None, Some(15), 88_002)],
    );

    let (snap, _dir) =
        flush_sorted_files(&rt, schema.clone(), &["sym", "ts"], vec![f1, f2], vec![mem]);

    let baseline_handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::all(&schema),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    let baseline = collect_ordered(&rt, &baseline_handle);
    assert_eq!(baseline.len(), 16 * 1_500 + 5);

    for target_workers in [1, 2, 4, 8] {
        let ranges = rt
            .handle()
            .block_on(plan_key_ranges(
                &rt,
                &[&snap],
                SplitAlignment::Exact,
                target_workers,
            ))
            .unwrap();
        if target_workers > 1 {
            assert!(
                ranges.len() > 1,
                "expected multiple ranges for target_workers={target_workers}"
            );
        } else {
            assert_eq!(ranges.len(), 1);
        }

        let handle = rt
            .handle()
            .block_on(scan_ordered_async(
                &rt,
                &snap,
                &Projection::all(&schema),
                &Predicate::True,
                ranges,
            ))
            .unwrap();
        let got = collect_ordered(&rt, &handle);
        assert_eq!(
            got, baseline,
            "mismatch for target_workers={target_workers}"
        );

        // Re-taking a consumed partition or out-of-range id returns None.
        assert!(handle.take_worker(0).is_none());
        assert!(handle.take_worker(handle.partition_count() + 5).is_none());
    }
}

#[test]
fn kway_merge_strips_unprojected_sort_key_columns() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(false);

    // Two overlapping files sorted by (sym, ts); project only ["val"].
    let f1 = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(10), 100), (Some("AAPL"), Some(30), 300)],
    );
    let f2 = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(20), 200), (Some("AAPL"), Some(40), 400)],
    );
    let (snap, _dir) = flush_sorted_files(&rt, schema, &["sym", "ts"], vec![f1, f2], vec![]);

    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::new(["val"]),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_merge(&handle, 0));

    let vals = rt.handle().block_on(async {
        let mut worker = handle.take_worker(0).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = worker.next_batch().await {
            let batch = batch.unwrap();
            assert_eq!(batch.num_columns(), 1);
            assert_eq!(batch.schema().field(0).name(), "val");
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            out.extend_from_slice(col.values());
        }
        out
    });
    assert_eq!(vals, vec![100, 200, 300, 400]);
}

#[test]
fn rejects_unsorted_snapshot_and_empty_ranges() {
    let rt = Arc::new(StorageRuntime::new(1).unwrap());
    let schema = sym_ts_schema(false);
    let unsorted = Snapshot::empty(schema.clone());

    assert!(
        rt.handle()
            .block_on(scan_ordered_async(
                &rt,
                &unsorted,
                &Projection::all(&schema),
                &Predicate::True,
                vec![KeyRange::full()],
            ))
            .is_err()
    );

    let mut sorted_sym = Snapshot::empty(schema.clone());
    sorted_sym.sort_key = Arc::from(["sym".to_owned()]);
    assert!(
        rt.handle()
            .block_on(scan_ordered_async(
                &rt,
                &sorted_sym,
                &Projection::all(&schema),
                &Predicate::True,
                Vec::new(),
            ))
            .is_err()
    );
}

#[test]
fn per_partition_mem_filter_preserves_disjoint_fast_path_for_unaffected_partitions() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(false);

    // Two disjoint files: AAPL and MSFT.
    let f1 = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(10), 1), (Some("AAPL"), Some(20), 2)],
    );
    let f2 = sym_ts_batch(
        &schema,
        &[(Some("MSFT"), Some(10), 3), (Some("MSFT"), Some(20), 4)],
    );
    // Live memory only has rows in AAPL (plus one filtered-out MSFT row with val=0).
    let mem = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(15), 5), (Some("MSFT"), Some(15), 0)],
    );
    let (snap, _dir) =
        flush_sorted_files(&rt, schema.clone(), &["sym", "ts"], vec![f1, f2], vec![mem]);

    let ranges = vec![
        KeyRange {
            lower: KeyBound::Unbounded,
            upper: KeyBound::Excluded(Literal::Utf8("MSFT".into())),
            include_nulls: false,
        },
        KeyRange {
            lower: KeyBound::Included(Literal::Utf8("MSFT".into())),
            upper: KeyBound::Unbounded,
            include_nulls: true,
        },
    ];
    let filter = Predicate::Compare {
        column: "val".into(),
        op: CmpOp::Gt,
        value: Literal::Int64(0),
    };

    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::all(&schema),
            &filter,
            ranges,
        ))
        .unwrap();

    // Partition 0 (AAPL) has a surviving mem row -> Merge; Partition 1 (MSFT) has none -> Disjoint.
    assert!(partition_is_merge(&handle, 0));
    assert!(partition_is_disjoint(&handle, 1));

    let rows = collect_ordered(&rt, &handle);
    assert_eq!(
        rows,
        vec![
            (Some("AAPL".into()), Some(10), 1),
            (Some("AAPL".into()), Some(15), 5),
            (Some("AAPL".into()), Some(20), 2),
            (Some("MSFT".into()), Some(10), 3),
            (Some("MSFT".into()), Some(20), 4),
        ]
    );
}

#[test]
fn empty_projection_preserves_row_counts_on_disjoint_and_merge_paths() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(false);

    let f1 = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(10), 1), (Some("AAPL"), Some(30), 2)],
    );
    let f2_disjoint = sym_ts_batch(&schema, &[(Some("MSFT"), Some(20), 3)]);
    let f2_overlap = sym_ts_batch(
        &schema,
        &[(Some("AAPL"), Some(20), 3), (Some("MSFT"), Some(40), 4)],
    );

    let (disjoint_snap, _dir1) = flush_sorted_files(
        &rt,
        schema.clone(),
        &["sym", "ts"],
        vec![f1.clone(), f2_disjoint],
        vec![],
    );
    let (merge_snap, _dir2) =
        flush_sorted_files(&rt, schema, &["sym", "ts"], vec![f1, f2_overlap], vec![]);

    for (snap, expect_rows, expect_disjoint) in [(&disjoint_snap, 3, true), (&merge_snap, 4, false)]
    {
        let handle = rt
            .handle()
            .block_on(scan_ordered_async(
                &rt,
                snap,
                &Projection::new(std::iter::empty::<&str>()),
                &Predicate::True,
                vec![KeyRange::full()],
            ))
            .unwrap();
        assert_eq!(partition_is_disjoint(&handle, 0), expect_disjoint);
        let count: usize = rt.handle().block_on(async {
            let mut worker = handle.take_worker(0).unwrap();
            let mut total = 0;
            while let Some(batch) = worker.next_batch().await {
                let batch = batch.unwrap();
                assert_eq!(batch.num_columns(), 0);
                total += batch.num_rows();
            }
            total
        });
        assert_eq!(count, expect_rows);
    }
}

#[test]
fn float_sort_key_falls_back_to_merge_when_block_bounds_absent() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("score", DataType::Float64, false),
        Field::new("id", DataType::Int64, false),
    ]));
    let f1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![1.5, 3.5])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1, 3])) as ArrayRef,
        ],
    )
    .unwrap();
    let f2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![2.5, 4.5])) as ArrayRef,
            Arc::new(Int64Array::from(vec![2, 4])) as ArrayRef,
        ],
    )
    .unwrap();
    let (snap, _dir) = flush_sorted_files(&rt, schema.clone(), &["score"], vec![f1, f2], vec![]);

    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::all(&schema),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_merge(&handle, 0));

    let ids = rt.handle().block_on(async {
        let mut worker = handle.take_worker(0).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = worker.next_batch().await {
            let batch = batch.unwrap();
            let col = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            out.extend_from_slice(col.values());
        }
        out
    });
    assert_eq!(ids, vec![1, 2, 3, 4]);
}

#[test]
fn cancel_and_mid_stream_worker_drop_terminate_cleanly() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(false);

    let f1_rows: Vec<_> = (0..20_000i64)
        .map(|i| (Some("AAPL"), Some(i * 2), i))
        .collect();
    let f2_rows: Vec<_> = (0..20_000i64)
        .map(|i| (Some("MSFT"), Some(i * 2 + 1), i))
        .collect();
    let f1 = sym_ts_batch(&schema, &f1_rows);
    let f2 = sym_ts_batch(&schema, &f2_rows);
    let (snap, _dir) =
        flush_sorted_files(&rt, schema.clone(), &["sym", "ts"], vec![f1, f2], vec![]);

    let ranges = vec![
        KeyRange {
            lower: KeyBound::Unbounded,
            upper: KeyBound::Excluded(Literal::Utf8("MSFT".into())),
            include_nulls: false,
        },
        KeyRange {
            lower: KeyBound::Included(Literal::Utf8("MSFT".into())),
            upper: KeyBound::Unbounded,
            include_nulls: true,
        },
    ];

    // Drop worker 0 mid-stream; worker 1 must still complete cleanly.
    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::all(&schema),
            &Predicate::True,
            ranges.clone(),
        ))
        .unwrap();
    rt.handle().block_on(async {
        let mut w0 = handle.take_worker(0).unwrap();
        assert!(w0.next_batch().await.is_some());
        drop(w0);

        let mut w1 = handle.take_worker(1).unwrap();
        let mut w1_rows = 0;
        while let Some(batch) = w1.next_batch().await {
            w1_rows += batch.unwrap().num_rows();
        }
        assert_eq!(w1_rows, 20_000);
    });

    // Explicit handle.cancel() stops active workers cleanly.
    let cancel_handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::all(&schema),
            &Predicate::True,
            ranges,
        ))
        .unwrap();
    rt.handle().block_on(async {
        let mut w0 = cancel_handle.take_worker(0).unwrap();
        assert!(w0.next_batch().await.is_some());
        cancel_handle.cancel();
        assert!(w0.next_batch().await.is_none());
    });
}

#[test]
fn kway_merger_is_cancellation_safe_across_dropped_futures() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(false);

    // Two interleaved multi-chunk files so KWayMerger hits multiple refills.
    let f1_rows: Vec<_> = (0..12_000i64)
        .map(|i| (Some("AAPL"), Some(i * 2), i * 2))
        .collect();
    let f2_rows: Vec<_> = (0..12_000i64)
        .map(|i| (Some("AAPL"), Some(i * 2 + 1), i * 2 + 1))
        .collect();
    let (snap, _dir) = flush_sorted_files(
        &rt,
        schema.clone(),
        &["sym", "ts"],
        vec![
            sym_ts_batch(&schema, &f1_rows),
            sym_ts_batch(&schema, &f2_rows),
        ],
        vec![],
    );

    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &snap,
            &Projection::new(["val"]),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_merge(&handle, 0));

    let got = rt.handle().block_on(async {
        let mut worker = handle.take_worker(0).unwrap();
        let mut vals = Vec::with_capacity(24_000);
        loop {
            // Probe once and immediately drop the future if pending, then actually await it.
            if let Some(res) = worker.next_batch().now_or_never() {
                match res {
                    Some(batch) => {
                        let b = batch.unwrap();
                        let col = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                        vals.extend_from_slice(col.values());
                    }
                    None => break,
                }
                continue;
            }
            match worker.next_batch().await {
                Some(batch) => {
                    let b = batch.unwrap();
                    let col = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                    vals.extend_from_slice(col.values());
                }
                None => break,
            }
        }
        vals
    });

    let expected: Vec<i64> = (0..24_000i64).collect();
    assert_eq!(got, expected);
}

#[test]
fn multi_block_ordered_scan_bounds_batch_sizes_on_disjoint_and_merge_paths() {
    use crate::block_index::BLOCK_ROWS;

    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = sym_ts_schema(false);
    let max_rows = BLOCK_ROWS as usize;

    let aapl_even: Vec<_> = (0..20_000i64)
        .map(|i| (Some("AAPL"), Some(i * 2), i * 2))
        .collect();
    let aapl_odd: Vec<_> = (0..20_000i64)
        .map(|i| (Some("AAPL"), Some(i * 2 + 1), i * 2 + 1))
        .collect();
    let msft_rows: Vec<_> = (0..20_000i64)
        .map(|i| (Some("MSFT"), Some(i), 100_000 + i))
        .collect();

    // Disjoint path: two multi-block files on non-overlapping symbols.
    let (disjoint_snap, _dir1) = flush_sorted_files(
        &rt,
        schema.clone(),
        &["sym", "ts"],
        vec![
            sym_ts_batch(&schema, &aapl_even),
            sym_ts_batch(&schema, &msft_rows),
        ],
        vec![],
    );
    let disjoint_handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &disjoint_snap,
            &Projection::all(&schema),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_disjoint(&disjoint_handle, 0));

    let disjoint_total = rt.handle().block_on(async {
        let mut w = disjoint_handle.take_worker(0).unwrap();
        let mut total = 0usize;
        while let Some(batch) = w.next_batch().await {
            let len = batch.unwrap().num_rows();
            assert!(len > 0 && len <= max_rows, "batch size {len} > {max_rows}");
            total += len;
        }
        total
    });
    assert_eq!(disjoint_total, 40_000);

    // Non-contiguous surviving blocks (block 0 and block 2) with middle block skipped.
    let skip_middle = Predicate::Or(vec![
        Predicate::compare("val", CmpOp::Lt, 200i64),
        Predicate::compare("val", CmpOp::Ge, 36_000i64),
    ]);
    let pruned_handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &disjoint_snap,
            &Projection::new(["val"]),
            &skip_middle,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_disjoint(&pruned_handle, 0));
    assert!(pruned_handle.pruning_report().blocks_skipped > 0);
    let pruned_count: usize = rt.handle().block_on(async {
        let mut w = pruned_handle.take_worker(0).unwrap();
        let mut total = 0;
        while let Some(batch) = w.next_batch().await {
            let len = batch.unwrap().num_rows();
            assert!(len > 0 && len <= max_rows);
            total += len;
        }
        total
    });
    // aapl_even has values 0, 2, ..., 39998 (100 < 200 and 2000 >= 36000); msft_rows has 20000 >= 36000.
    assert_eq!(pruned_count, 100 + 2_000 + 20_000);

    // Merge path: two interleaved multi-block files plus a small unsorted in-memory batch
    // so in-memory run exhaustion mid-merge is exercised too.
    let mem = sym_ts_batch(
        &schema,
        &[
            (Some("AAPL"), Some(50_000), 50_000),
            (Some("AAPL"), Some(-1), -1),
        ],
    );
    let (merge_snap, _dir2) = flush_sorted_files(
        &rt,
        schema.clone(),
        &["sym", "ts"],
        vec![
            sym_ts_batch(&schema, &aapl_even),
            sym_ts_batch(&schema, &aapl_odd),
        ],
        vec![mem],
    );
    let merge_handle = rt
        .handle()
        .block_on(scan_ordered_async(
            &rt,
            &merge_snap,
            &Projection::new(["val"]),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    assert!(partition_is_merge(&merge_handle, 0));

    let vals = rt.handle().block_on(async {
        let mut w = merge_handle.take_worker(0).unwrap();
        let mut out = Vec::with_capacity(40_002);
        while let Some(batch) = w.next_batch().await {
            let batch = batch.unwrap();
            assert!(
                batch.num_rows() > 0 && batch.num_rows() <= max_rows,
                "merge batch size {} > {max_rows}",
                batch.num_rows()
            );
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            out.extend_from_slice(col.values());
        }
        out
    });
    assert_eq!(vals.len(), 40_002);
    assert_eq!(vals[0], -1);
    assert_eq!(vals[1..40_001], (0..40_000i64).collect::<Vec<_>>()[..]);
    assert_eq!(vals[40_001], 50_000);
}
