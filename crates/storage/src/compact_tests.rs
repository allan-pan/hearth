use std::path::Path;

use arrow::array::{Array, ArrayRef, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema};

use super::*;
use crate::table::{sort_batch_with_converter, sort_key_converter};
use crate::value::Literal;
use crate::write::write_tablefile;

fn fake_file(id: u64, row_count: u64) -> TableFile {
    TableFile {
        id,
        path: TableFile::path_in(Path::new("."), id),
        row_count,
        size_bytes: row_count * 8,
        stats: Vec::new(),
    }
}

#[test]
fn config_defaults_and_validation() {
    let default = CompactionConfig::default();
    assert!(default.enabled);
    assert_eq!(default.min_files, 4);
    assert_eq!(default.max_files_per_job, 32);
    assert_eq!(default.tier_size_ratio.get(), 2);
    assert_eq!(default.target_file_rows.get(), 2_097_152);
    assert_eq!(default.max_file_rows.get(), 4_194_304);
    default.validate().unwrap();

    let disabled = CompactionConfig::disabled();
    assert!(!disabled.enabled);
    disabled.validate().unwrap();

    for min_files in [0, 1] {
        let bad = CompactionConfig {
            min_files,
            ..default
        };
        assert!(matches!(bad.validate(), Err(StorageError::Plan(_))));
    }

    let bad_max_files = CompactionConfig {
        min_files: 4,
        max_files_per_job: 3,
        ..default
    };
    assert!(matches!(
        bad_max_files.validate(),
        Err(StorageError::Plan(_))
    ));

    let bad_max_rows = CompactionConfig {
        target_file_rows: NonZeroU64::new(1_000).unwrap(),
        max_file_rows: NonZeroU64::new(1_999).unwrap(),
        ..default
    };
    assert!(matches!(
        bad_max_rows.validate(),
        Err(StorageError::Plan(_))
    ));

    let overflow_target = CompactionConfig {
        target_file_rows: NonZeroU64::new(u64::MAX).unwrap(),
        max_file_rows: NonZeroU64::new(u64::MAX).unwrap(),
        ..default
    };
    assert!(matches!(
        overflow_target.validate(),
        Err(StorageError::Plan(_))
    ));
}

#[test]
fn pick_tier_job_selects_lowest_eligible_tier_caps_max_files_and_breaks_ties_by_id() {
    let cfg = CompactionConfig {
        min_files: 3,
        max_files_per_job: 4,
        tier_size_ratio: NonZeroU64::new(2).unwrap(),
        target_file_rows: NonZeroU64::new(10_000).unwrap(),
        max_file_rows: NonZeroU64::new(20_000).unwrap(),
        enabled: true,
    }
    .validated()
    .unwrap();

    let files = vec![
        fake_file(20, 5_000),
        fake_file(21, 6_000),
        fake_file(22, 7_000),
        fake_file(1, 100),
        fake_file(2, 150),
        fake_file(14, 1_500),
        fake_file(12, 1_000),
        fake_file(10, 1_000),
        fake_file(15, 2_000),
        fake_file(13, 1_200),
    ];

    let picked = pick_tier_job(&files, &cfg).unwrap();
    let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
    assert_eq!(picked_ids, vec![10, 12, 13, 14]);
}

#[test]
fn pick_tier_job_does_not_starve_tier_after_stray_smaller_file() {
    let cfg = CompactionConfig {
        min_files: 4,
        max_files_per_job: 8,
        tier_size_ratio: NonZeroU64::new(2).unwrap(),
        target_file_rows: NonZeroU64::new(100_000).unwrap(),
        max_file_rows: NonZeroU64::new(200_000).unwrap(),
        enabled: true,
    }
    .validated()
    .unwrap();

    let files = vec![
        fake_file(1, 5_500),
        fake_file(2, 10_000),
        fake_file(3, 10_000),
        fake_file(4, 12_000),
        fake_file(5, 12_000),
    ];
    let picked = pick_tier_job(&files, &cfg).unwrap();
    let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
    assert_eq!(picked_ids, vec![2, 3, 4, 5]);
}

#[test]
fn pick_tier_job_respects_disabled_target_rows_ratio_one_and_zero_row_files() {
    let disabled = CompactionConfig::disabled().validated().unwrap();
    let small = vec![
        fake_file(1, 10),
        fake_file(2, 10),
        fake_file(3, 10),
        fake_file(4, 10),
    ];
    assert!(pick_tier_job(&small, &disabled).is_none());

    let cfg = CompactionConfig {
        min_files: 3,
        max_files_per_job: 8,
        tier_size_ratio: NonZeroU64::new(2).unwrap(),
        target_file_rows: NonZeroU64::new(1_000).unwrap(),
        max_file_rows: NonZeroU64::new(2_000).unwrap(),
        enabled: true,
    }
    .validated()
    .unwrap();

    let large_only = vec![
        fake_file(1, 1_000),
        fake_file(2, 1_000),
        fake_file(3, 1_500),
        fake_file(4, 2_000),
    ];
    assert!(pick_tier_job(&large_only, &cfg).is_none());

    let with_zero_rows = vec![
        fake_file(1, 0),
        fake_file(2, 1),
        fake_file(3, 2),
        fake_file(4, 5),
    ];
    let picked = pick_tier_job(&with_zero_rows, &cfg).unwrap();
    let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
    assert_eq!(picked_ids, vec![1, 2, 3]);

    let exact_ratio = CompactionConfig {
        min_files: 3,
        tier_size_ratio: NonZeroU64::new(1).unwrap(),
        ..CompactionConfig::default()
    }
    .validated()
    .unwrap();
    let mixed = vec![
        fake_file(1, 100),
        fake_file(2, 101),
        fake_file(3, 200),
        fake_file(4, 200),
        fake_file(5, 200),
    ];
    let picked = pick_tier_job(&mixed, &exact_ratio).unwrap();
    let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
    assert_eq!(picked_ids, vec![3, 4, 5]);
}

fn sym_ts_spec(nullable_sym: bool) -> TableSpec {
    let schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, nullable_sym),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    TableSpec::new(schema, ["sym", "ts"]).unwrap()
}

fn write_sorted_sym_ts_file(
    rt: &StorageRuntime,
    dir: &Path,
    spec: &TableSpec,
    id: u64,
    rows: &[(Option<&str>, i64, i64)],
) -> TableFile {
    let syms: Vec<Option<&str>> = rows.iter().map(|r| r.0).collect();
    let ts: Vec<i64> = rows.iter().map(|r| r.1).collect();
    let vals: Vec<i64> = rows.iter().map(|r| r.2).collect();
    let batch = RecordBatch::try_new(
        spec.schema().clone(),
        vec![
            Arc::new(StringViewArray::from(syms)) as ArrayRef,
            Arc::new(Int64Array::from(ts)) as ArrayRef,
            Arc::new(Int64Array::from(vals)) as ArrayRef,
        ],
    )
    .unwrap();
    let converter = sort_key_converter(spec.schema(), &[0, 1]).unwrap();
    let sorted = sort_batch_with_converter(&batch, &converter, &[0, 1]).unwrap();
    write_tablefile(rt, dir, id, sorted).unwrap()
}

fn collect_sym_ts_ordered(
    rt: &Arc<StorageRuntime>,
    spec: &TableSpec,
    files: &[TableFile],
) -> (bool, Vec<(Option<String>, i64, i64)>) {
    let snap = Snapshot::for_spec(spec, files);
    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            rt,
            &snap,
            &Projection::all(spec.schema()),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    let disjoint = handle.is_partition_disjoint(0);
    let mut worker = handle.take_worker(0).unwrap();
    let mut out = Vec::new();
    while let Some(batch) = rt.handle().block_on(worker.next_batch()) {
        let batch = batch.unwrap();
        let syms = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        let ts = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let vals = batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for i in 0..batch.num_rows() {
            let sym = if syms.is_null(i) {
                None
            } else {
                Some(syms.value(i).to_owned())
            };
            out.push((sym, ts.value(i), vals.value(i)));
        }
    }
    (disjoint, out)
}

fn compaction_cfg(target: u64, max: u64) -> ValidatedCompactionConfig {
    CompactionConfig {
        target_file_rows: NonZeroU64::new(target).unwrap(),
        max_file_rows: NonZeroU64::new(max).unwrap(),
        ..CompactionConfig::default()
    }
    .validated()
    .unwrap()
}

struct CommittedCompaction {
    files: Vec<TableFile>,
    stats: CompactionStats,
}

fn run_compaction(
    rt: &Arc<StorageRuntime>,
    dir: &Path,
    spec: &TableSpec,
    inputs: &[TableFile],
    cfg: &ValidatedCompactionConfig,
    start_id: u64,
) -> CommittedCompaction {
    let cancel = AtomicBool::new(false);
    let mut next_id = start_id;
    let (files, stats) = execute_compaction(rt, dir, spec, inputs, cfg, &cancel, || {
        let id = next_id;
        next_id += 1;
        id
    })
    .unwrap()
    .unwrap()
    .commit();
    CommittedCompaction { files, stats }
}

#[test]
fn execute_compaction_splits_sorted_files_at_leading_key_boundaries_and_hits_disjoint_path() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let spec = sym_ts_spec(false);
    let symbols = ["A", "B", "C", "D", "E", "F"];

    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for file_idx in 0..4usize {
        let mut rows = Vec::new();
        for (s_idx, &sym) in symbols.iter().enumerate() {
            for j in 0..10i64 {
                let ts = (file_idx as i64) * 100 + j;
                let val = (s_idx as i64) * 1_000 + ts;
                rows.push((Some(sym), ts, val));
                expected.push((Some(sym.to_owned()), ts, val));
            }
        }
        inputs.push(write_sorted_sym_ts_file(
            &rt,
            dir.path(),
            &spec,
            file_idx as u64 + 1,
            &rows,
        ));
    }
    expected.sort();

    let cfg = compaction_cfg(70, 140);
    let out = run_compaction(&rt, dir.path(), &spec, &inputs, &cfg, 100);

    assert_eq!(out.stats.files_in, 4);
    assert_eq!(out.stats.files_out, 3);
    assert_eq!(out.stats.rows_compacted, 240);
    assert!(out.stats.bytes_in > 0 && out.stats.bytes_out > 0);
    assert_eq!(
        out.files.iter().map(|f| f.row_count).collect::<Vec<_>>(),
        vec![80, 80, 80]
    );
    for pair in out.files.windows(2) {
        let prev_max = pair[0].stats[0].max.as_ref().unwrap();
        let next_min = pair[1].stats[0].min.as_ref().unwrap();
        assert_eq!(prev_max.compare(next_min), Some(std::cmp::Ordering::Less));
    }
    assert!(pick_tier_job(&out.files, &cfg).is_none());

    let (disjoint, got) = collect_sym_ts_ordered(&rt, &spec, &out.files);
    assert!(disjoint);
    assert_eq!(got, expected);
}

#[test]
fn execute_compaction_absorbs_tail_and_handles_cross_batch_boundaries() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let spec = sym_ts_spec(false);
    let block = BLOCK_ROWS as usize;

    let mut inputs = Vec::new();
    for file_idx in 0..2usize {
        let mut rows = Vec::new();
        for sym in ["AAPL", "GOOG", "MSFT"] {
            for j in 0..(block / 2) {
                let ts = (j * 2 + file_idx) as i64;
                rows.push((Some(sym), ts, ts));
            }
        }
        inputs.push(write_sorted_sym_ts_file(
            &rt,
            dir.path(),
            &spec,
            file_idx as u64 + 1,
            &rows,
        ));
    }

    let cfg = compaction_cfg(block as u64, (block * 2) as u64);
    let out = run_compaction(&rt, dir.path(), &spec, &inputs, &cfg, 10);

    assert_eq!(
        out.files.iter().map(|f| f.row_count).collect::<Vec<_>>(),
        vec![block as u64, (block * 2) as u64]
    );
    assert!(matches!(
        &out.files[0].stats[0].max,
        Some(Literal::Utf8(s)) if s == "AAPL"
    ));
    assert!(matches!(
        &out.files[1].stats[0].min,
        Some(Literal::Utf8(s)) if s == "GOOG"
    ));
    let (disjoint, got) = collect_sym_ts_ordered(&rt, &spec, &out.files);
    assert!(disjoint);
    assert_eq!(got.len(), block * 3);

    let absorb_cfg = compaction_cfg((block * 2) as u64, (block * 4) as u64);
    let absorbed = run_compaction(&rt, dir.path(), &spec, &inputs, &absorb_cfg, 20);
    assert_eq!(absorbed.files.len(), 1);
    assert_eq!(absorbed.files[0].row_count, (block * 3) as u64);

    let cont_dir = tempfile::tempdir().unwrap();
    let mut cont_rows = Vec::new();
    for ts in 0..(block + 100) as i64 {
        cont_rows.push((Some("AAPL"), ts, ts));
    }
    for ts in 0..(block * 2) as i64 {
        cont_rows.push((Some("MSFT"), ts, ts));
    }
    let mid = cont_rows.len() / 2;
    let c1 = write_sorted_sym_ts_file(&rt, cont_dir.path(), &spec, 1, &cont_rows[..mid]);
    let c2 = write_sorted_sym_ts_file(&rt, cont_dir.path(), &spec, 2, &cont_rows[mid..]);
    let cont_out = run_compaction(&rt, cont_dir.path(), &spec, &[c1, c2], &cfg, 10);
    assert_eq!(
        cont_out
            .files
            .iter()
            .map(|f| f.row_count)
            .collect::<Vec<_>>(),
        vec![(block + 100) as u64, (block * 2) as u64]
    );
    let (cont_disjoint, cont_got) = collect_sym_ts_ordered(&rt, &spec, &cont_out.files);
    assert!(cont_disjoint);
    assert_eq!(cont_got.len(), block * 3 + 100);
}

#[test]
fn execute_compaction_caps_dominant_key_clamps_tail_and_handles_nulls_last() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let spec = sym_ts_spec(true);

    let mut dominant_inputs = Vec::new();
    let mut expected_dominant = Vec::new();
    for file_idx in 0..2usize {
        let mut rows = Vec::new();
        for j in 0..150i64 {
            let ts = j * 2 + file_idx as i64;
            rows.push((Some("AAPL"), ts, ts));
            expected_dominant.push((Some("AAPL".to_owned()), ts, ts));
        }
        dominant_inputs.push(write_sorted_sym_ts_file(
            &rt,
            dir.path(),
            &spec,
            file_idx as u64 + 1,
            &rows,
        ));
    }
    expected_dominant.sort();

    let out = run_compaction(
        &rt,
        dir.path(),
        &spec,
        &dominant_inputs,
        &compaction_cfg(60, 120),
        100,
    );
    assert_eq!(
        out.files.iter().map(|f| f.row_count).collect::<Vec<_>>(),
        vec![120, 120, 60]
    );
    let (_, got) = collect_sym_ts_ordered(&rt, &spec, &out.files);
    assert_eq!(got, expected_dominant);

    let clamp_dir = tempfile::tempdir().unwrap();
    let clamp_rows: Vec<(Option<&str>, i64, i64)> =
        (0..250i64).map(|ts| (Some("AAPL"), ts, ts)).collect();
    let f1 = write_sorted_sym_ts_file(&rt, clamp_dir.path(), &spec, 1, &clamp_rows[..125]);
    let f2 = write_sorted_sym_ts_file(&rt, clamp_dir.path(), &spec, 2, &clamp_rows[125..]);
    let clamped = run_compaction(
        &rt,
        clamp_dir.path(),
        &spec,
        &[f1, f2],
        &compaction_cfg(100, 200),
        10,
    );
    assert_eq!(
        clamped
            .files
            .iter()
            .map(|f| f.row_count)
            .collect::<Vec<_>>(),
        vec![150, 100]
    );

    let null_dir = tempfile::tempdir().unwrap();
    let mut null_rows = Vec::new();
    let mut expected_nulls = Vec::new();
    for ts in 0..80i64 {
        null_rows.push((Some("AAPL"), ts, ts));
        expected_nulls.push((Some("AAPL".to_owned()), ts, ts));
    }
    for ts in 0..80i64 {
        null_rows.push((None, ts, ts));
        expected_nulls.push((None, ts, ts));
    }
    let half = null_rows.len() / 2;
    let n1 = write_sorted_sym_ts_file(&rt, null_dir.path(), &spec, 1, &null_rows[..half]);
    let n2 = write_sorted_sym_ts_file(&rt, null_dir.path(), &spec, 2, &null_rows[half..]);
    let null_out = run_compaction(
        &rt,
        null_dir.path(),
        &spec,
        &[n1, n2],
        &compaction_cfg(50, 100),
        10,
    );
    assert_eq!(
        null_out
            .files
            .iter()
            .map(|f| f.row_count)
            .collect::<Vec<_>>(),
        vec![80, 80]
    );
    assert_eq!(null_out.files[0].stats[0].null_count, 0);
    assert_eq!(null_out.files[1].stats[0].null_count, 80);
    let (disjoint, got_nulls) = collect_sym_ts_ordered(&rt, &spec, &null_out.files);
    assert!(disjoint);
    assert_eq!(got_nulls, expected_nulls);
}

#[test]
fn execute_compaction_unsorted_table_cuts_at_target_and_preserves_multiset() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let spec = TableSpec::unsorted(schema.clone());

    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    let mut next_val = 0i64;
    for (file_idx, len) in [(1u64, 90usize), (2, 85), (3, 75)] {
        let vals: Vec<i64> = (next_val..next_val + len as i64).rev().collect();
        next_val += len as i64;
        expected.extend_from_slice(&vals);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vals)) as ArrayRef],
        )
        .unwrap();
        inputs.push(write_tablefile(&rt, dir.path(), file_idx, batch).unwrap());
    }
    expected.sort_unstable();

    let out = run_compaction(
        &rt,
        dir.path(),
        &spec,
        &inputs,
        &compaction_cfg(80, 160),
        10,
    );

    assert_eq!(
        out.files.iter().map(|f| f.row_count).collect::<Vec<_>>(),
        vec![80, 80, 90]
    );
    let snap = Snapshot::from_files(0, schema, out.files);
    let batches: Vec<RecordBatch> =
        crate::stream::scan(&rt, &snap, &Projection::new(["id"]), &Predicate::True, None)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    let mut got = crate::test_util::int64_values(&batches);
    got.sort_unstable();
    assert_eq!(got, expected);
}

#[test]
fn execute_compaction_cancellation_unlinks_partial_outputs_and_zero_rows_writes_nothing() {
    let rt = Arc::new(StorageRuntime::new(1).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let spec = TableSpec::unsorted(schema.clone());

    let empty1 =
        write_tablefile(&rt, dir.path(), 1, RecordBatch::new_empty(schema.clone())).unwrap();
    let empty2 =
        write_tablefile(&rt, dir.path(), 2, RecordBatch::new_empty(schema.clone())).unwrap();
    let cfg = compaction_cfg(50, 100);
    let cancel = AtomicBool::new(false);
    let (empty_files, empty_stats) = execute_compaction(
        &rt,
        dir.path(),
        &spec,
        &[empty1, empty2],
        &cfg,
        &cancel,
        || panic!("zero-row compaction should not allocate file IDs"),
    )
    .unwrap()
    .unwrap()
    .commit();
    assert!(empty_files.is_empty());
    assert_eq!(empty_stats.files_in, 2);
    assert_eq!(empty_stats.files_out, 0);
    assert_eq!(empty_stats.rows_compacted, 0);

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..200i64)) as ArrayRef],
    )
    .unwrap();
    let f3 = write_tablefile(&rt, dir.path(), 3, batch.slice(0, 100)).unwrap();
    let f4 = write_tablefile(&rt, dir.path(), 4, batch.slice(100, 100)).unwrap();

    let pre_cancelled = AtomicBool::new(true);
    let none = execute_compaction(
        &rt,
        dir.path(),
        &spec,
        &[f3.clone(), f4.clone()],
        &cfg,
        &pre_cancelled,
        || panic!("pre-cancelled compaction must not allocate file IDs"),
    )
    .unwrap();
    assert!(none.is_none());

    let mid_cancel = AtomicBool::new(false);
    let mut next_id = 50u64;
    let cancelled = execute_compaction(
        &rt,
        dir.path(),
        &spec,
        &[f3.clone(), f4.clone()],
        &cfg,
        &mid_cancel,
        || {
            let id = next_id;
            next_id += 1;
            mid_cancel.store(true, Ordering::Release);
            id
        },
    )
    .unwrap();
    assert!(cancelled.is_none());
    assert!(!TableFile::path_in(dir.path(), 50).exists());
    assert!(!TableFile::path_in(dir.path(), 51).exists());

    let mut alloc_call = 0usize;
    let err = execute_compaction(&rt, dir.path(), &spec, &[f3, f4], &cfg, &cancel, || {
        alloc_call += 1;
        if alloc_call == 1 { 60 } else { 3 }
    });
    assert!(err.is_err());
    assert!(!TableFile::path_in(dir.path(), 60).exists());
    assert!(TableFile::path_in(dir.path(), 3).exists());
}
