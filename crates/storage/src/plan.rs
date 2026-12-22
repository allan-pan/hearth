//! Scan planning: validates a request against a snapshot, slices in-memory batches into morsels,
//! prunes files by their stats, and cuts surviving files into adaptive block-aligned splits.

use std::cmp::Ordering;
use std::ops::Range;
use std::path::PathBuf;

use arrow::record_batch::RecordBatch;

use crate::error::StorageResult;
use crate::scan::{CmpOp, Predicate, Projection};
use crate::table::{ColumnStats, Snapshot};
use crate::value::Literal;

#[derive(Debug, Clone)]
pub struct PruningReport {
    pub files_total: u64,
    pub files_skipped: u64,
}

const BLOCK_ROWS: u64 = 8_192;
const MAX_SPLIT_BLOCKS: u64 = 16;
const MAX_SPLIT_ROWS: u64 = MAX_SPLIT_BLOCKS * BLOCK_ROWS;
const TARGET_SPLITS_PER_WORKER: u64 = 4;
const MEM_MORSEL_ROWS: usize = 8_192;

#[derive(Debug, Clone)]
pub(crate) enum WorkItem {
    MemBatch(RecordBatch),
    FileSplit { file_index: usize, rows: Range<u64> },
}

#[derive(Debug, Clone)]
pub(crate) struct ScanPlan {
    pub projection_indices: Vec<usize>,
    pub files: Vec<PathBuf>,
    pub work: Vec<WorkItem>,
    pub pruning_report: PruningReport,
    pub filter: Option<Predicate>,
}

fn consume_limit(remaining: &mut Option<u64>, available: u64) -> u64 {
    match remaining {
        Some(rem) => {
            let take = available.min(*rem);
            *rem -= take;
            take
        }
        None => available,
    }
}

pub(crate) fn plan(
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
    target_workers: usize,
) -> StorageResult<ScanPlan> {
    let projection_indices = projection.resolve_indices(&snapshot.schema)?;
    let filter = match predicate.coerce(&snapshot.schema)? {
        Predicate::True => None,
        p => Some(p),
    };
    let mut remaining = match (limit, &filter) {
        (Some(0), _) => Some(0),
        (Some(n), None) => Some(n as u64),
        _ => None,
    };

    let mut work = Vec::new();
    for batch in snapshot.mem_batches.iter() {
        if remaining == Some(0) {
            break;
        }
        let rows = consume_limit(&mut remaining, batch.num_rows() as u64) as usize;
        for offset in (0..rows).step_by(MEM_MORSEL_ROWS) {
            let len = MEM_MORSEL_ROWS.min(rows - offset);
            work.push(WorkItem::MemBatch(batch.slice(offset, len)));
        }
    }

    let mut files = Vec::new();
    let mut file_rows = Vec::new();
    let mut disk_rows: u64 = 0;
    let mut files_skipped = 0;
    for file in snapshot.files.iter() {
        if remaining == Some(0) {
            break;
        }
        if filter.as_ref().is_some_and(|f| !can_match(f, &file.stats)) {
            files_skipped += 1;
            continue;
        }
        let rows = consume_limit(&mut remaining, file.row_count);
        if rows == 0 {
            continue;
        }
        files.push(file.path.clone());
        file_rows.push(rows);
        disk_rows = disk_rows.saturating_add(rows);
    }

    let split_rows = if target_workers <= 1 {
        MAX_SPLIT_ROWS
    } else {
        let target_splits = (target_workers as u64).saturating_mul(TARGET_SPLITS_PER_WORKER);
        let raw_blocks = disk_rows.div_ceil(target_splits).div_ceil(BLOCK_ROWS);
        raw_blocks.clamp(1, MAX_SPLIT_BLOCKS) * BLOCK_ROWS
    };

    for (file_index, rows) in file_rows.into_iter().enumerate() {
        for start in (0..rows).step_by(split_rows as usize) {
            let end = start.saturating_add(split_rows).min(rows);
            work.push(WorkItem::FileSplit {
                file_index,
                rows: start..end,
            });
        }
    }

    Ok(ScanPlan {
        projection_indices,
        files,
        work,
        pruning_report: PruningReport {
            files_total: snapshot.files.len() as u64,
            files_skipped,
        },
        filter,
    })
}

fn can_match(predicate: &Predicate, stats: &[ColumnStats]) -> bool {
    match predicate {
        Predicate::Compare { column, op, value } => {
            bounds(stats, column).is_none_or(|(min, max)| may_hold(*op, min, max, value))
        }
        Predicate::In { column, values } => bounds(stats, column)
            .is_none_or(|(min, max)| values.iter().any(|v| may_hold(CmpOp::Eq, min, max, v))),
        Predicate::IsNull { column } => stats
            .iter()
            .find(|s| s.name == *column)
            .is_none_or(|s| s.null_count > 0),
        Predicate::And(parts) => parts.iter().all(|p| can_match(p, stats)),
        Predicate::Or(parts) => parts.iter().any(|p| can_match(p, stats)),
        Predicate::Not(_) => true,
        Predicate::True => true,
    }
}

fn bounds<'a>(stats: &'a [ColumnStats], column: &str) -> Option<(&'a Literal, &'a Literal)> {
    let stat = stats.iter().find(|s| s.name == column)?;
    Some((stat.min.as_ref()?, stat.max.as_ref()?))
}

fn may_hold(op: CmpOp, min: &Literal, max: &Literal, value: &Literal) -> bool {
    let min_vs_value = min.compare(value);
    let max_vs_value = max.compare(value);
    match op {
        CmpOp::Lt => min_vs_value.is_none_or(Ordering::is_lt),
        CmpOp::Le => min_vs_value.is_none_or(Ordering::is_le),
        CmpOp::Gt => max_vs_value.is_none_or(Ordering::is_gt),
        CmpOp::Ge => max_vs_value.is_none_or(Ordering::is_ge),
        CmpOp::Eq => {
            min_vs_value.is_none_or(Ordering::is_le) && max_vs_value.is_none_or(Ordering::is_ge)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::TableFile;
    use crate::test_util::sample_batch;
    use arrow::array::{ArrayRef, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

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

    fn split_count(plan: &ScanPlan) -> usize {
        file_splits(plan).len()
    }

    #[test]
    fn small_files_are_one_split_each() {
        let plan = plan_with(vec![file(1, 3), file(2, 5)], &id_equals_one(), None);

        assert_eq!(split_count(&plan), 2);
        assert_eq!(plan.files[1], PathBuf::from("2.vortex"));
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
                assert_eq!(split.start % BLOCK_ROWS, 0);
                if split.end != 1_000_000 {
                    assert_eq!(split.end % BLOCK_ROWS, 0);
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
        assert_eq!(small_splits[0], 0..BLOCK_ROWS);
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
        assert_eq!(plan.files, vec![PathBuf::from("2.vortex")]);
        assert_eq!(splits_for_file(&plan, 0)[0], 0..BLOCK_ROWS);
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
        assert_eq!(plan.files[0], PathBuf::from("2.vortex"));
        assert_eq!(plan.pruning_report.files_total, 2);
        assert_eq!(plan.pruning_report.files_skipped, 1);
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
}
