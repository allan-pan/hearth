use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};

use super::*;
use crate::block_index::{BlockIndex, DEFAULT_BLOCK_ROWS};
use crate::scan::CmpOp;
use crate::table::TableFile;
use crate::test_util::{sample_batch, write_table};
use crate::value::Literal;

fn plan_with_indexes<'a>(
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
    target_workers: usize,
    index_for: impl Fn(&TableFile) -> Option<&'a BlockIndex>,
) -> StorageResult<ScanPlan> {
    let mut phase = plan_phase_one(snapshot, projection, predicate, limit)?;
    let planned: Vec<_> = phase
        .candidates
        .iter()
        .map(|c| {
            let ranges = match (&phase.filter, index_for(c.file)) {
                (Some(filter), Some(idx)) => {
                    let pruned = idx.prune(filter);
                    phase.pruning_report.record_pruned_blocks(&pruned);
                    pruned.ranges
                }
                _ => {
                    phase.pruning_report.record_unpruned(c.file.row_count);
                    vec![Range {
                        start: 0,
                        end: c.rows,
                    }]
                }
            };
            (
                PlannedFile::Lazy {
                    path: c.file.path.clone(),
                    size_bytes: c.file.size_bytes,
                },
                ranges,
            )
        })
        .collect();
    Ok(build_splits(phase, planned, target_workers))
}

fn plan(
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
    target_workers: usize,
) -> StorageResult<ScanPlan> {
    plan_with_indexes(
        snapshot,
        projection,
        predicate,
        limit,
        target_workers,
        |_| None,
    )
}

fn file(id: u64, row_count: u64) -> TableFile {
    TableFile {
        id,
        path: PathBuf::from(format!("{id}.vortex")),
        row_count,
        size_bytes: 0,
        stats: Vec::new(),
    }
}

fn file_with_id(id: u64, min: i64, max: i64, nulls: u64) -> TableFile {
    TableFile {
        stats: vec![ColumnStats {
            name: "id".to_string(),
            min: Some(Literal::Int64(min)),
            max: Some(Literal::Int64(max)),
            null_count: nulls,
        }],
        ..file(id, 3)
    }
}

fn snapshot(files: Vec<TableFile>) -> Snapshot {
    Snapshot::from_files(0, sample_batch().schema(), files)
}

fn id_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let ids = Arc::new(Int64Array::from_iter_values(0..rows as i64)) as ArrayRef;
    RecordBatch::try_new(schema, vec![ids]).unwrap()
}

fn plan_with_workers(
    files: Vec<TableFile>,
    predicate: &Predicate,
    limit: Option<usize>,
    target_workers: usize,
) -> ScanPlan {
    plan(
        &snapshot(files),
        &Projection::new(["id"]),
        predicate,
        limit,
        target_workers,
    )
    .unwrap()
}

fn plan_with(files: Vec<TableFile>, predicate: &Predicate, limit: Option<usize>) -> ScanPlan {
    plan_with_workers(files, predicate, limit, 1)
}

fn id_equals_one() -> Predicate {
    Predicate::compare("id", CmpOp::Eq, 1i64)
}

fn id(op: CmpOp, value: i64) -> Predicate {
    Predicate::compare("id", op, value)
}

fn file_splits(plan: &ScanPlan) -> Vec<(usize, Range<u64>)> {
    plan.work
        .iter()
        .filter_map(|item| match item {
            WorkItem::FileSplit { file_index, rows } => Some((*file_index, rows.clone())),
            WorkItem::MemBatch(_) => None,
        })
        .collect()
}

fn splits_for_file(plan: &ScanPlan, file_index: usize) -> Vec<Range<u64>> {
    file_splits(plan)
        .into_iter()
        .filter_map(|(idx, rows)| (idx == file_index).then_some(rows))
        .collect()
}

fn file_paths(plan: &ScanPlan) -> Vec<PathBuf> {
    plan.files
        .iter()
        .map(|f| match f {
            PlannedFile::Lazy { path, .. } => path.clone(),
            PlannedFile::Opened(_) => panic!("unexpected opened file in sync test"),
        })
        .collect()
}

fn split_count(plan: &ScanPlan) -> usize {
    file_splits(plan).len()
}

#[test]
fn small_files_are_one_split_each() {
    let plan = plan_with(vec![file(1, 3), file(2, 5)], &id_equals_one(), None);

    assert_eq!(split_count(&plan), 2);
    assert_eq!(file_paths(&plan)[1], PathBuf::from("2.vortex"));
    assert_eq!(splits_for_file(&plan, 1), vec![0..5]);
    assert_eq!(plan.pruning_report.files_total, 2);
    assert_eq!(plan.pruning_report.files_skipped, 0);
}

#[test]
fn large_file_splits_into_131072_row_ranges() {
    let plan = plan_with(vec![file(1, 300_000)], &id_equals_one(), None);
    assert_eq!(
        splits_for_file(&plan, 0),
        vec![0..131_072, 131_072..262_144, 262_144..300_000]
    );
}

#[test]
fn file_of_exactly_one_split_is_one_split() {
    let plan = plan_with(vec![file(1, 131_072)], &id_equals_one(), None);
    assert_eq!(split_count(&plan), 1);
}

#[test]
fn split_starts_and_inner_ends_align_to_blocks() {
    for workers in [0, 1, 4, 12] {
        let plan = plan_with_workers(vec![file(1, 1_000_000)], &id_equals_one(), None, workers);
        let splits = splits_for_file(&plan, 0);
        assert!(!splits.is_empty());
        for split in &splits {
            assert_eq!(split.start % BLOCK_ROWS_U64, 0);
            if split.end != 1_000_000 {
                assert_eq!(split.end % BLOCK_ROWS_U64, 0);
            }
        }
    }
}

#[test]
fn adaptive_splits_shrink_for_parallel_workers_and_cap_at_max() {
    // Medium single-file table with 4 workers shrinks from 131,072 to 24,576 rows per split.
    let medium = plan_with_workers(vec![file(1, 300_000)], &Predicate::True, None, 4);
    let medium_splits = splits_for_file(&medium, 0);
    assert_eq!(medium_splits[0], 0..24_576);
    assert_eq!(medium_splits.len(), 13);
    assert_eq!(medium_splits.last().unwrap().end, 300_000);

    // Small table with many workers bottoms out at one 8,192-row block per split.
    let small = plan_with_workers(vec![file(1, 50_000)], &Predicate::True, None, 8);
    let small_splits = splits_for_file(&small, 0);
    assert_eq!(small_splits[0], 0..BLOCK_ROWS_U64);
    assert_eq!(small_splits.len(), 7);

    // Large table caps at MAX_SPLIT_ROWS (131,072) even with multiple workers.
    let large = plan_with_workers(vec![file(1, 10_000_000)], &Predicate::True, None, 4);
    let large_splits = splits_for_file(&large, 0);
    assert_eq!(large_splits[0], 0..MAX_SPLIT_ROWS);
}

#[test]
fn mem_batches_slice_into_morsels_before_file_splits_and_skip_empty() {
    let b1 = id_batch(20_000);
    let empty = id_batch(0);
    let b2 = id_batch(500);
    let mut snap = Snapshot::from_files(0, b1.schema(), vec![file(1, 10_000)]);
    snap.mem_batches = Arc::from([b1, empty, b2]);

    let plan = plan(&snap, &Projection::new(["id"]), &Predicate::True, None, 2).unwrap();
    let mem_bounds: Vec<(usize, i64, i64)> = plan
        .work
        .iter()
        .take(4)
        .map(|item| match item {
            WorkItem::MemBatch(b) => {
                let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                (b.num_rows(), ids.value(0), ids.value(b.num_rows() - 1))
            }
            WorkItem::FileSplit { .. } => panic!("expected MemBatch before FileSplit"),
        })
        .collect();
    assert_eq!(
        mem_bounds,
        vec![
            (8_192, 0, 8_191),
            (8_192, 8_192, 16_383),
            (3_616, 16_384, 19_999),
            (500, 0, 499),
        ]
    );
    assert!(
        plan.work[4..]
            .iter()
            .all(|item| matches!(item, WorkItem::FileSplit { file_index: 0, .. }))
    );
    assert_eq!(plan.work.len(), 6);
}

#[test]
fn limit_covered_by_mem_batches_slices_exact_rows_and_skips_files() {
    let mut snap = Snapshot::from_files(
        0,
        id_batch(1).schema(),
        vec![file(1, 100_000), file(2, 100_000)],
    );
    snap.mem_batches = Arc::from([id_batch(20_000)]);

    let mem_only = plan(
        &snap,
        &Projection::new(["id"]),
        &Predicate::True,
        Some(100),
        4,
    )
    .unwrap();
    assert_eq!(mem_only.work.len(), 1);
    assert!(matches!(mem_only.work[0], WorkItem::MemBatch(ref b) if b.num_rows() == 100));
    assert!(mem_only.files.is_empty());

    let exact_mem = plan(
        &snap,
        &Projection::new(["id"]),
        &Predicate::True,
        Some(20_000),
        4,
    )
    .unwrap();
    assert_eq!(exact_mem.work.len(), 3);
    assert!(exact_mem.files.is_empty());
}

#[test]
fn limit_spanning_mem_into_files_plans_exact_tail_range() {
    let mut snap = Snapshot::from_files(
        0,
        id_batch(1).schema(),
        vec![file(1, 100_000), file(2, 100_000)],
    );
    snap.mem_batches = Arc::from([id_batch(20_000)]);

    let one_past_mem = plan(
        &snap,
        &Projection::new(["id"]),
        &Predicate::True,
        Some(20_001),
        4,
    )
    .unwrap();
    assert_eq!(one_past_mem.files.len(), 1);
    assert_eq!(splits_for_file(&one_past_mem, 0), vec![0..1]);

    let mid_file = plan(
        &snap,
        &Projection::new(["id"]),
        &Predicate::True,
        Some(45_000),
        4,
    )
    .unwrap();
    assert_eq!(
        splits_for_file(&mid_file, 0),
        vec![0..8_192, 8_192..16_384, 16_384..24_576, 24_576..25_000]
    );
}

#[test]
fn filtered_limit_keeps_all_mem_morsels_and_disk_splits() {
    let mut snap = Snapshot::from_files(
        0,
        id_batch(1).schema(),
        vec![file(1, 100_000), file(2, 100_000)],
    );
    snap.mem_batches = Arc::from([id_batch(20_000)]);

    let filtered = plan(
        &snap,
        &Projection::new(["id"]),
        &id_equals_one(),
        Some(10),
        4,
    )
    .unwrap();
    assert_eq!(filtered.files.len(), 2);
    let mem_count = filtered
        .work
        .iter()
        .filter(|item| matches!(item, WorkItem::MemBatch(_)))
        .count();
    assert_eq!(mem_count, 3);
    assert_eq!(splits_for_file(&filtered, 0).last().unwrap().end, 100_000);
    assert_eq!(splits_for_file(&filtered, 1).last().unwrap().end, 100_000);

    let zero = plan(
        &snap,
        &Projection::new(["id"]),
        &id_equals_one(),
        Some(0),
        4,
    )
    .unwrap();
    assert!(zero.work.is_empty());
    assert!(zero.files.is_empty());
}

#[test]
fn pruned_files_do_not_inflate_adaptive_split_size() {
    let huge_pruned = TableFile {
        row_count: 10_000_000,
        ..file_with_id(1, 0, 10, 0)
    };
    let small_kept = TableFile {
        row_count: 50_000,
        ..file_with_id(2, 100, 200, 0)
    };
    let plan = plan_with_workers(vec![huge_pruned, small_kept], &id(CmpOp::Ge, 100), None, 8);
    assert_eq!(plan.pruning_report.files_skipped, 1);
    assert_eq!(file_paths(&plan), vec![PathBuf::from("2.vortex")]);
    assert_eq!(splits_for_file(&plan, 0)[0], 0..BLOCK_ROWS_U64);
}

#[test]
fn empty_file_is_not_planned() {
    let plan = plan_with(vec![file(1, 0)], &Predicate::True, None);
    assert!(plan.files.is_empty());
    assert!(plan.work.is_empty());
}

#[test]
fn true_predicate_plans_no_filter() {
    let plan = plan_with(vec![file(1, 3)], &Predicate::True, None);
    assert!(plan.filter.is_none());
}

#[test]
fn limit_cuts_splits_inside_a_large_file() {
    let plan = plan_with(vec![file(1, 300_000)], &Predicate::True, Some(1));
    assert_eq!(splits_for_file(&plan, 0), vec![0..1]);
}

#[test]
fn limit_cuts_splits_when_no_filter() {
    let plan = plan_with(
        vec![file(1, 3), file(2, 5), file(3, 4)],
        &Predicate::True,
        Some(6),
    );
    assert_eq!(split_count(&plan), 2);
}

#[test]
fn limit_keeps_all_splits_when_filtered() {
    let plan = plan_with(vec![file(1, 3), file(2, 5)], &id_equals_one(), Some(1));
    assert_eq!(split_count(&plan), 2);
}

#[test]
fn limit_zero_plans_nothing_even_with_a_filter() {
    let plan = plan_with(vec![file(1, 3), file(2, 5)], &id_equals_one(), Some(0));
    assert!(plan.files.is_empty());
    assert!(plan.work.is_empty());
}

#[test]
fn plan_rejects_unknown_projection_column() {
    let result = plan(
        &snapshot(vec![file(1, 3)]),
        &Projection::new(["missing"]),
        &id_equals_one(),
        None,
        1,
    );
    assert!(result.is_err());
}

#[test]
fn plan_rejects_bad_predicate() {
    let result = plan(
        &snapshot(vec![file(1, 3)]),
        &Projection::new(["id"]),
        &Predicate::compare("name", CmpOp::Eq, 1i64),
        None,
        1,
    );
    assert!(result.is_err());
}

#[test]
fn plan_empty_snapshot_has_no_splits() {
    let plan = plan_with(vec![], &id_equals_one(), None);
    assert!(plan.files.is_empty());
    assert!(plan.work.is_empty());
    assert_eq!(plan.pruning_report.files_total, 0);
}

#[test]
fn each_operator_prunes_by_the_right_bound() {
    let cases = [
        (CmpOp::Eq, vec![0, 4], vec![1, 2, 3]),
        (CmpOp::Lt, vec![0, 1], vec![2, 4]),
        (CmpOp::Le, vec![0], vec![1, 4]),
        (CmpOp::Gt, vec![3, 4], vec![0, 2]),
        (CmpOp::Ge, vec![4], vec![0, 3]),
    ];
    for (op, skips, keeps) in cases {
        for v in skips {
            let plan = plan_with(vec![file_with_id(1, 1, 3, 0)], &id(op, v), None);
            assert_eq!(
                plan.pruning_report.files_skipped, 1,
                "id {op:?} {v} should skip"
            );
            assert!(plan.files.is_empty());
        }
        for v in keeps {
            let plan = plan_with(vec![file_with_id(1, 1, 3, 0)], &id(op, v), None);
            assert_eq!(
                plan.pruning_report.files_skipped, 0,
                "id {op:?} {v} should keep"
            );
        }
    }
}

#[test]
fn in_list_keeps_file_if_any_value_may_match() {
    let in_list = |values: Vec<i64>| Predicate::In {
        column: "id".to_string(),
        values: values.into_iter().map(Literal::from).collect(),
    };
    let skipped = |p| {
        plan_with(vec![file_with_id(1, 1, 3, 0)], &p, None)
            .pruning_report
            .files_skipped
    };
    assert_eq!(skipped(in_list(vec![0, 4])), 1);
    assert_eq!(skipped(in_list(vec![0, 2])), 0);
}

#[test]
fn is_null_skips_file_without_nulls() {
    let file = TableFile {
        stats: vec![ColumnStats {
            name: "name".to_string(),
            min: Some(Literal::from("a")),
            max: Some(Literal::from("c")),
            null_count: 0,
        }],
        ..file(1, 3)
    };
    let plan = plan_with(
        vec![file],
        &Predicate::IsNull {
            column: "name".to_string(),
        },
        None,
    );
    assert!(plan.files.is_empty());
    assert_eq!(plan.pruning_report.files_skipped, 1);
}

#[test]
fn missing_stats_keep_file() {
    let plan = plan_with(vec![file(1, 3)], &id(CmpOp::Gt, 5), None);
    assert_eq!(split_count(&plan), 1);
}

#[test]
fn narrow_filter_keeps_only_matching_file() {
    let plan = plan_with(
        vec![file_with_id(1, 1, 3, 0), file_with_id(2, 4, 6, 0)],
        &id(CmpOp::Eq, 5),
        None,
    );
    assert_eq!(plan.files.len(), 1);
    assert_eq!(file_paths(&plan)[0], PathBuf::from("2.vortex"));
    assert_eq!(plan.pruning_report.files_total, 2);
    assert_eq!(plan.pruning_report.files_skipped, 1);
    assert_eq!(plan.pruning_report.blocks_total, 2);
    assert_eq!(plan.pruning_report.blocks_skipped, 1);
    assert_eq!(plan.pruning_report.rows_total, 6);
    assert_eq!(plan.pruning_report.rows_skipped, 3);
}

#[test]
fn block_pruning_cuts_splits_only_over_surviving_ranges_and_counts_skipped_blocks() {
    let batch = id_batch(40_960); // 5 full blocks of 8,192 rows: [0..8192), ..., [32768..40960)
    let idx = BlockIndex::from_batch(&batch, DEFAULT_BLOCK_ROWS).unwrap();
    let tf = TableFile {
        id: 1,
        path: PathBuf::from("1.vortex"),
        row_count: 40_960,
        size_bytes: 1024,
        stats: idx.file_stats(),
    };
    let snap = Snapshot::from_files(0, batch.schema(), vec![tf]);

    // Only block 1 (8192..16384) and block 4 (32768..40960) survive.
    let pred = Predicate::Or(vec![
        Predicate::compare("id", CmpOp::Eq, 10_000i64),
        Predicate::compare("id", CmpOp::Ge, 35_000i64),
    ]);
    let plan = plan_with_indexes(&snap, &Projection::new(["id"]), &pred, None, 1, |_| {
        Some(&idx)
    })
    .unwrap();

    assert_eq!(plan.pruning_report.files_total, 1);
    assert_eq!(plan.pruning_report.files_skipped, 0);
    assert_eq!(plan.pruning_report.blocks_total, 5);
    assert_eq!(plan.pruning_report.blocks_skipped, 3);
    assert_eq!(plan.pruning_report.rows_total, 40_960);
    assert_eq!(plan.pruning_report.rows_skipped, 3 * 8_192);
    assert_eq!(
        splits_for_file(&plan, 0),
        vec![8_192..16_384, 32_768..40_960]
    );

    // Predicate matching file bounds [0..40959] but zero blocks when a gap exists drops file.
    let gapped = RecordBatch::try_new(
        batch.schema(),
        vec![Arc::new(Int64Array::from_iter_values(
            (0..8_192i64).chain(100_000..108_192i64),
        )) as ArrayRef],
    )
    .unwrap();
    let gapped_idx = BlockIndex::from_batch(&gapped, DEFAULT_BLOCK_ROWS).unwrap();
    let gapped_tf = TableFile {
        id: 2,
        path: PathBuf::from("2.vortex"),
        row_count: 16_384,
        size_bytes: 1024,
        stats: gapped_idx.file_stats(),
    };
    let gapped_snap = Snapshot::from_files(0, gapped.schema(), vec![gapped_tf]);
    let gap_plan = plan_with_indexes(
        &gapped_snap,
        &Projection::new(["id"]),
        &Predicate::compare("id", CmpOp::Eq, 50_000i64),
        None,
        1,
        |_| Some(&gapped_idx),
    )
    .unwrap();
    assert!(gap_plan.files.is_empty());
    assert!(gap_plan.work.is_empty());
    assert_eq!(gap_plan.pruning_report.files_skipped, 0);
    assert_eq!(gap_plan.pruning_report.blocks_total, 2);
    assert_eq!(gap_plan.pruning_report.blocks_skipped, 2);
    assert_eq!(gap_plan.pruning_report.rows_total, 16_384);
    assert_eq!(gap_plan.pruning_report.rows_skipped, 16_384);
}

#[test]
fn int32_stats_prune_file() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
    let file = TableFile {
        stats: vec![ColumnStats {
            name: "x".to_string(),
            min: Some(Literal::Int32(1)),
            max: Some(Literal::Int32(3)),
            null_count: 0,
        }],
        ..file(1, 3)
    };
    let snap = Snapshot::from_files(0, schema, vec![file]);
    let predicate = Predicate::compare("x", CmpOp::Gt, 5i64);
    let plan = plan(&snap, &Projection::new(["x"]), &predicate, None, 1).unwrap();
    assert!(plan.files.is_empty());
    assert_eq!(plan.pruning_report.files_skipped, 1);
}

#[test]
fn plan_async_opens_filtered_files_keeps_unfiltered_lazy_and_propagates_errors() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let table = write_table(
        schema,
        vec![vec![
            Arc::new(Int64Array::from_iter_values(0..32_768i64)) as ArrayRef
        ]],
    );
    let rt = StorageRuntime::new(2).unwrap();

    // Unfiltered plan stays lazy and keeps all 4 blocks unpruned.
    let unfiltered = rt
        .handle()
        .block_on(plan_async(
            &rt,
            &table.snapshot,
            &Projection::new(["id"]),
            &Predicate::True,
            Some(100),
            1,
        ))
        .unwrap();
    assert_eq!(unfiltered.files.len(), 1);
    assert!(matches!(unfiltered.files[0], PlannedFile::Lazy { .. }));
    assert_eq!(unfiltered.pruning_report.blocks_total, 4);
    assert_eq!(unfiltered.pruning_report.blocks_skipped, 0);
    assert_eq!(unfiltered.pruning_report.rows_total, 32_768);
    assert_eq!(splits_for_file(&unfiltered, 0), vec![0..100]);

    // Filtered plan eagerly opens & caches the file and prunes 3 of 4 blocks.
    let pred = Predicate::compare("id", CmpOp::Eq, 20_000i64);
    let filtered = rt
        .handle()
        .block_on(plan_async(
            &rt,
            &table.snapshot,
            &Projection::new(["id"]),
            &pred,
            None,
            1,
        ))
        .unwrap();
    assert_eq!(filtered.files.len(), 1);
    assert!(matches!(filtered.files[0], PlannedFile::Opened(_)));
    assert_eq!(filtered.pruning_report.blocks_total, 4);
    assert_eq!(filtered.pruning_report.blocks_skipped, 3);
    assert_eq!(splits_for_file(&filtered, 0), vec![16_384..24_576]);

    // Single-block filtered file stays lazy because file-level stats already cover its sole block.
    let small_snap = Snapshot::from_files(
        0,
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)])),
        vec![file(9, 100)],
    );
    let small_filtered = rt
        .handle()
        .block_on(plan_async(
            &rt,
            &small_snap,
            &Projection::new(["id"]),
            &pred,
            None,
            1,
        ))
        .unwrap();
    assert_eq!(small_filtered.files.len(), 1);
    assert!(matches!(small_filtered.files[0], PlannedFile::Lazy { .. }));
    assert_eq!(small_filtered.pruning_report.blocks_total, 1);
    assert_eq!(small_filtered.pruning_report.blocks_skipped, 0);

    // Missing multi-block file on filtered plan propagates error during plan_async.
    let mut bad_snap = table.snapshot.clone();
    let mut missing_file = bad_snap.files[0].clone();
    missing_file.path = missing_file.path.with_file_name("missing.vortex");
    bad_snap.files = Arc::from([missing_file]);
    assert!(
        rt.handle()
            .block_on(plan_async(
                &rt,
                &bad_snap,
                &Projection::new(["id"]),
                &pred,
                None,
                1,
            ))
            .is_err()
    );
}
