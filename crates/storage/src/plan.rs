//! Scan planning: validates a request against a snapshot, slices in-memory batches into morsels,
//! prunes files and intra-file blocks by their stats, and cuts surviving spans into adaptive
//! block-aligned splits.

use std::ops::Range;
use std::path::PathBuf;

use arrow::record_batch::RecordBatch;
use futures::future::try_join_all;
use vortex::file::VortexFile;

use crate::block_index::{BLOCK_ROWS, PrunedRanges};
use crate::error::StorageResult;
use crate::runtime::StorageRuntime;
use crate::scan::{ColumnStatView, Predicate, Projection, can_match_stats};
use crate::table::{ColumnStats, Snapshot, TableFile};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruningReport {
    pub files_total: u64,
    pub files_skipped: u64,
    pub blocks_total: u64,
    pub blocks_skipped: u64,
    pub rows_total: u64,
    pub rows_skipped: u64,
}

impl PruningReport {
    pub(crate) fn record_unpruned(&mut self, rows: u64) {
        self.blocks_total += rows.div_ceil(BLOCK_ROWS_U64);
        self.rows_total += rows;
    }

    pub(crate) fn record_skipped_file(&mut self, rows: u64) {
        let blocks = rows.div_ceil(BLOCK_ROWS_U64);
        self.files_skipped += 1;
        self.blocks_total += blocks;
        self.blocks_skipped += blocks;
        self.rows_total += rows;
        self.rows_skipped += rows;
    }

    pub(crate) fn record_pruned_blocks(&mut self, pruned: &PrunedRanges) {
        self.blocks_total += pruned.blocks_total;
        self.blocks_skipped += pruned.blocks_skipped;
        self.rows_total += pruned.rows_total;
        self.rows_skipped += pruned.rows_skipped;
    }
}

const BLOCK_ROWS_U64: u64 = BLOCK_ROWS as u64;
const MAX_SPLIT_BLOCKS: u64 = 16;
const MAX_SPLIT_ROWS: u64 = MAX_SPLIT_BLOCKS * BLOCK_ROWS_U64;
const TARGET_SPLITS_PER_WORKER: u64 = 4;
const MEM_MORSEL_ROWS: usize = 8_192;

#[derive(Debug, Clone)]
pub(crate) enum WorkItem {
    MemBatch(RecordBatch),
    FileSplit { file_index: usize, rows: Range<u64> },
}

#[derive(Clone)]
pub(crate) enum PlannedFile {
    Opened(Box<VortexFile>),
    Lazy { path: PathBuf, size_bytes: u64 },
}

impl PlannedFile {
    pub(crate) async fn open(&self, runtime: &StorageRuntime) -> StorageResult<VortexFile> {
        match self {
            Self::Opened(file) => Ok((**file).clone()),
            Self::Lazy { path, size_bytes } => {
                let cached = runtime.open_cached(path, *size_bytes).await?;
                Ok(cached.file.clone())
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct ScanPlan {
    pub projection_indices: Vec<usize>,
    pub files: Vec<PlannedFile>,
    pub work: Vec<WorkItem>,
    pub pruning_report: PruningReport,
    pub filter: Option<Predicate>,
}

struct FileCandidate<'a> {
    file: &'a TableFile,
    rows: u64,
}

struct PhaseOnePlan<'a> {
    projection_indices: Vec<usize>,
    filter: Option<Predicate>,
    work: Vec<WorkItem>,
    candidates: Vec<FileCandidate<'a>>,
    pruning_report: PruningReport,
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

fn plan_phase_one<'a>(
    snapshot: &'a Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
) -> StorageResult<PhaseOnePlan<'a>> {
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

    let mut candidates = Vec::new();
    let mut pruning_report = PruningReport {
        files_total: snapshot.files.len() as u64,
        ..PruningReport::default()
    };

    for file in snapshot.files.iter() {
        if remaining == Some(0) {
            pruning_report.record_unpruned(file.row_count);
            continue;
        }
        if filter
            .as_ref()
            .is_some_and(|f| !can_match(f, file.row_count, &file.stats))
        {
            pruning_report.record_skipped_file(file.row_count);
            continue;
        }
        let rows = consume_limit(&mut remaining, file.row_count);
        if rows == 0 {
            continue;
        }
        candidates.push(FileCandidate { file, rows });
    }

    Ok(PhaseOnePlan {
        projection_indices,
        filter,
        work,
        candidates,
        pruning_report,
    })
}

fn build_splits(
    mut phase: PhaseOnePlan<'_>,
    planned: Vec<(PlannedFile, Vec<Range<u64>>)>,
    target_workers: usize,
) -> ScanPlan {
    let mut files = Vec::with_capacity(planned.len());
    let mut file_ranges = Vec::with_capacity(planned.len());
    let mut disk_rows = 0u64;

    for (planned_file, ranges) in planned {
        if ranges.is_empty() {
            continue;
        }
        for range in &ranges {
            disk_rows = disk_rows.saturating_add(range.end - range.start);
        }
        files.push(planned_file);
        file_ranges.push(ranges);
    }

    let split_rows = if target_workers <= 1 {
        MAX_SPLIT_ROWS
    } else {
        let target_splits = (target_workers as u64).saturating_mul(TARGET_SPLITS_PER_WORKER);
        let raw_blocks = disk_rows.div_ceil(target_splits).div_ceil(BLOCK_ROWS_U64);
        raw_blocks.clamp(1, MAX_SPLIT_BLOCKS) * BLOCK_ROWS_U64
    };

    for (file_index, ranges) in file_ranges.into_iter().enumerate() {
        for range in ranges {
            for start in (range.start..range.end).step_by(split_rows as usize) {
                let end = start.saturating_add(split_rows).min(range.end);
                phase.work.push(WorkItem::FileSplit {
                    file_index,
                    rows: start..end,
                });
            }
        }
    }

    ScanPlan {
        projection_indices: phase.projection_indices,
        files,
        work: phase.work,
        pruning_report: phase.pruning_report,
        filter: phase.filter,
    }
}

pub(crate) async fn plan_async(
    runtime: &StorageRuntime,
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
    target_workers: usize,
) -> StorageResult<ScanPlan> {
    let mut phase = plan_phase_one(snapshot, projection, predicate, limit)?;
    let planned = if let Some(ref filter) = phase.filter {
        // Single-block files (row_count <= BLOCK_ROWS) were already checked by file-level stats,
        // so only multi-block files benefit from eager opening for intra-file block pruning.
        let opened = try_join_all(
            phase
                .candidates
                .iter()
                .filter(|c| c.file.row_count > BLOCK_ROWS_U64)
                .map(|c| runtime.open_cached(&c.file.path, c.file.size_bytes)),
        )
        .await?;
        let mut opened_iter = opened.into_iter();

        phase
            .candidates
            .iter()
            .filter_map(|c| {
                if c.file.row_count > BLOCK_ROWS_U64 {
                    let cached = opened_iter
                        .next()
                        .expect("opened list matches multi-block candidates");
                    let pruned = cached.block_index.prune(filter);
                    phase.pruning_report.record_pruned_blocks(&pruned);
                    (!pruned.ranges.is_empty()).then(|| {
                        (
                            PlannedFile::Opened(Box::new(cached.file.clone())),
                            pruned.ranges,
                        )
                    })
                } else {
                    phase.pruning_report.record_unpruned(c.file.row_count);
                    Some((
                        PlannedFile::Lazy {
                            path: c.file.path.clone(),
                            size_bytes: c.file.size_bytes,
                        },
                        vec![Range {
                            start: 0,
                            end: c.rows,
                        }],
                    ))
                }
            })
            .collect()
    } else {
        phase
            .candidates
            .iter()
            .map(|c| {
                phase.pruning_report.record_unpruned(c.file.row_count);
                (
                    PlannedFile::Lazy {
                        path: c.file.path.clone(),
                        size_bytes: c.file.size_bytes,
                    },
                    vec![Range {
                        start: 0,
                        end: c.rows,
                    }],
                )
            })
            .collect()
    };

    Ok(build_splits(phase, planned, target_workers))
}

pub(crate) fn can_match(predicate: &Predicate, row_count: u64, stats: &[ColumnStats]) -> bool {
    can_match_stats(predicate, row_count, &|column| {
        let stat = stats.iter().find(|s| s.name == column)?;
        Some(ColumnStatView {
            bounds: stat.min.as_ref().zip(stat.max.as_ref()),
            null_count: stat.null_count,
        })
    })
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
