//! Hybrid ordered scanning across sorted `.vortex` files and live in-memory batches,
//! with block-index-driven key-range partitioning across parallel workers.

mod merge;
mod partition;
mod reader;

#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use futures::future::try_join_all;
use vortex::expr::Expression;
use vortex::session::VortexSession;

use crate::block_index::ColumnBounds;
use crate::error::{StorageError, StorageResult};
use crate::mem_filter::filter_and_project;
use crate::plan::{PruningReport, can_match};
use crate::pushdown::{predicate_expr, projection_expr};
use crate::reclaim::SnapshotLease;
use crate::runtime::StorageRuntime;
use crate::scan::{Predicate, Projection};
use crate::stream::CancelToken;
use crate::table::Snapshot;

pub use partition::{KeyBound, KeyRange, SplitAlignment, plan_key_ranges};

use merge::KWayMerger;
use partition::range_to_predicate;
use reader::{DisjointReader, FileRunSpec};

/// Shared handle for a key-range partitioned ordered scan.
pub struct OrderedScanHandle {
    partitions: Vec<Mutex<Option<PartitionPlan>>>,
    pruning_report: PruningReport,
    shared: Arc<OrderedScanShared>,
}

impl Drop for OrderedScanHandle {
    fn drop(&mut self) {
        self.partitions.clear();
    }
}

impl OrderedScanHandle {
    pub fn partition_count(&self) -> usize {
        self.partitions.len()
    }

    /// Takes ownership of the ordered stream for `partition_id`.
    ///
    /// Returns `None` if `partition_id >= self.partition_count()` or if the partition has already
    /// been taken, preventing accidental duplicate scans of the same key range.
    pub fn take_worker(&self, partition_id: usize) -> Option<OrderedScanWorker> {
        let slot = self.partitions.get(partition_id)?;
        let plan = slot.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        let state = match plan {
            PartitionPlan::Empty => WorkerMode::Done,
            PartitionPlan::Disjoint { runs, filter_expr } => {
                WorkerMode::Disjoint(DisjointReader::new(runs, filter_expr))
            }
            PartitionPlan::Merge {
                runs,
                filter_expr,
                mem_batch,
            } => WorkerMode::MergePending {
                runs,
                filter_expr,
                mem_batch,
            },
        };
        Some(OrderedScanWorker {
            shared: Arc::clone(&self.shared),
            state,
        })
    }

    pub fn cancel(&self) {
        self.shared.cancel.cancel();
    }

    pub fn pruning_report(&self) -> &PruningReport {
        &self.pruning_report
    }

    #[cfg(test)]
    pub(crate) fn is_partition_disjoint(&self, partition_id: usize) -> bool {
        let guard = self.partitions[partition_id]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        matches!(
            guard.as_ref().expect("partition already taken"),
            PartitionPlan::Disjoint { .. }
        )
    }
}

pub(super) struct OrderedScanShared {
    runtime: Arc<StorageRuntime>,
    session: VortexSession,
    output_schema: SchemaRef,
    output_projection: Expression,
    /// Schema read during k-way merge (caller projection plus any unprojected sort-key columns).
    merge_schema: SchemaRef,
    merge_projection: Expression,
    /// Positions of `snapshot.sort_key` columns within `merge_schema`.
    sort_key_merge_positions: Vec<usize>,
    cancel: CancelToken,
    _snapshot_pin: Option<Arc<SnapshotLease>>,
}

enum PartitionPlan {
    Empty,
    Disjoint {
        runs: Vec<FileRunSpec>,
        filter_expr: Option<Expression>,
    },
    Merge {
        runs: Vec<FileRunSpec>,
        filter_expr: Option<Expression>,
        mem_batch: Option<RecordBatch>,
    },
}

/// Plans an ordered scan across `ranges`, choosing the zero-merge disjoint fast path per
/// partition whenever surviving files do not overlap on `sort_key[0]` and no live memory rows
/// fall into that partition's range.
pub async fn scan_ordered_async(
    runtime: &Arc<StorageRuntime>,
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    ranges: Vec<KeyRange>,
) -> StorageResult<OrderedScanHandle> {
    if snapshot.sort_key.is_empty() {
        return Err(StorageError::Plan(
            "ordered scan requires a non-empty sort key".into(),
        ));
    }
    if ranges.is_empty() {
        return Err(StorageError::Plan(
            "ordered scan requires at least one key range".into(),
        ));
    }

    let output_indices = projection.resolve_indices(&snapshot.schema)?;
    let output_schema = Arc::new(snapshot.schema.project(&output_indices)?);
    let user_filter = match predicate.coerce(&snapshot.schema)? {
        Predicate::True => None,
        p => Some(p),
    };

    let sort_key_schema_indices: Vec<usize> = snapshot
        .sort_key
        .iter()
        .map(|name| {
            snapshot
                .schema
                .index_of(name)
                .map_err(|_| StorageError::Plan(format!("unknown sort key column {name}")))
        })
        .collect::<StorageResult<_>>()?;

    let mut merge_projection_indices = output_indices;
    let mut merge_projection_columns = projection.columns.clone();
    let mut sort_key_merge_positions = Vec::with_capacity(sort_key_schema_indices.len());
    for (sk_name, &sk_schema_idx) in snapshot.sort_key.iter().zip(&sort_key_schema_indices) {
        if let Some(pos) = merge_projection_indices
            .iter()
            .position(|&idx| idx == sk_schema_idx)
        {
            sort_key_merge_positions.push(pos);
        } else {
            let pos = merge_projection_indices.len();
            merge_projection_indices.push(sk_schema_idx);
            merge_projection_columns.push(sk_name.clone());
            sort_key_merge_positions.push(pos);
        }
    }
    let merge_schema = Arc::new(snapshot.schema.project(&merge_projection_indices)?);
    let merge_identity_indices: Vec<usize> = (0..merge_schema.fields().len()).collect();

    // Filter live memory batches by `user_filter` once up front into `merge_schema` (which always
    // contains `sort_key[0]`), so per-partition range filtering does not repeat user-filter work
    // and partitions without matching live rows can still take the zero-merge disjoint fast path.
    let mut user_filtered_mem = Vec::new();
    for batch in snapshot.mem_batches.iter() {
        if batch.num_rows() == 0 {
            continue;
        }
        let projected = filter_and_project(batch, user_filter.as_ref(), &merge_projection_indices)?;
        if projected.num_rows() > 0 {
            user_filtered_mem.push(projected);
        }
    }

    let mut pruning_report = PruningReport {
        files_total: snapshot.files.len() as u64,
        ..PruningReport::default()
    };
    let mut surviving_files = Vec::new();
    for file in snapshot.files.iter() {
        if let Some(ref f) = user_filter
            && !can_match(f, file.row_count, &file.stats)
        {
            pruning_report.record_skipped_file(file.row_count);
            continue;
        }
        if file.row_count == 0 {
            continue;
        }
        surviving_files.push(file);
    }

    let opened = try_join_all(
        surviving_files
            .iter()
            .map(|f| runtime.open_cached(&f.path, f.size_bytes)),
    )
    .await?;

    let mut user_pruned_files = Vec::with_capacity(opened.len());
    for cached in opened {
        if let Some(ref f) = user_filter {
            let pruned = cached.block_index.prune(f);
            pruning_report.record_pruned_blocks(&pruned);
            if !pruned.ranges.is_empty() {
                user_pruned_files.push((cached, pruned.ranges));
            }
        } else {
            let row_count = cached.block_index.row_count();
            pruning_report.record_unpruned(row_count);
            user_pruned_files.push((
                cached,
                vec![Range {
                    start: 0,
                    end: row_count,
                }],
            ));
        }
    }

    let leading_col = snapshot.sort_key[0].as_str();
    let leading_nullable = snapshot
        .schema
        .field(sort_key_schema_indices[0])
        .is_nullable();
    let composite_key = snapshot.sort_key.len() > 1;

    let mut partitions = Vec::with_capacity(ranges.len());
    for range in &ranges {
        let range_pred = range_to_predicate(leading_col, leading_nullable, range);
        let coerced_range = match range_pred.coerce(&snapshot.schema)? {
            Predicate::True => None,
            p => Some(p),
        };
        let partition_mem = filter_partition_mem(
            &user_filtered_mem,
            coerced_range.as_ref(),
            &merge_identity_indices,
            &merge_schema,
        )?;
        let partition_filter = combine_filters(user_filter.as_ref(), coerced_range.as_ref());
        let filter_expr = partition_filter.as_ref().map(predicate_expr);

        let mut runs_with_bounds = Vec::new();
        for (cached, user_ranges) in &user_pruned_files {
            let surviving_ranges = match coerced_range.as_ref() {
                Some(rp) => cached.block_index.prune_within(rp, user_ranges),
                None => user_ranges.clone(),
            };
            if surviving_ranges.is_empty() {
                continue;
            }
            let bounds = cached
                .block_index
                .column_bounds(leading_col, &surviving_ranges);
            runs_with_bounds.push((
                FileRunSpec {
                    file: cached.file.clone(),
                    ranges: surviving_ranges,
                    block_rows: cached.block_index.block_rows(),
                },
                bounds,
            ));
        }

        let plan = if runs_with_bounds.is_empty() && partition_mem.is_none() {
            PartitionPlan::Empty
        } else if partition_mem.is_none()
            && let Some(ordered_runs) = try_order_disjoint(&runs_with_bounds, composite_key)
        {
            PartitionPlan::Disjoint {
                runs: ordered_runs,
                filter_expr,
            }
        } else {
            let runs = runs_with_bounds.into_iter().map(|(spec, _)| spec).collect();
            PartitionPlan::Merge {
                runs,
                filter_expr,
                mem_batch: partition_mem,
            }
        };
        partitions.push(Mutex::new(Some(plan)));
    }

    let shared = Arc::new(OrderedScanShared {
        runtime: Arc::clone(runtime),
        session: runtime.session(),
        output_schema,
        output_projection: projection_expr(&projection.columns),
        merge_schema,
        merge_projection: projection_expr(&merge_projection_columns),
        sort_key_merge_positions,
        cancel: CancelToken::new(false),
        _snapshot_pin: snapshot.pin.clone(),
    });

    Ok(OrderedScanHandle {
        shared,
        partitions,
        pruning_report,
    })
}

fn filter_partition_mem(
    user_filtered_mem: &[RecordBatch],
    range_filter: Option<&Predicate>,
    identity_indices: &[usize],
    merge_schema: &SchemaRef,
) -> StorageResult<Option<RecordBatch>> {
    if user_filtered_mem.is_empty() {
        return Ok(None);
    }
    let mut kept = Vec::new();
    for batch in user_filtered_mem {
        let filtered = match range_filter {
            Some(rp) => filter_and_project(batch, Some(rp), identity_indices)?,
            None => batch.clone(),
        };
        if filtered.num_rows() > 0 {
            kept.push(filtered);
        }
    }
    if kept.is_empty() {
        return Ok(None);
    }
    if kept.len() == 1 {
        Ok(kept.pop())
    } else {
        Ok(Some(concat_batches(merge_schema, &kept)?))
    }
}

fn combine_filters(user: Option<&Predicate>, range: Option<&Predicate>) -> Option<Predicate> {
    match (user, range) {
        (None, None) => None,
        (Some(u), None) => Some(u.clone()),
        (None, Some(r)) => Some(r.clone()),
        (Some(u), Some(r)) => Some(Predicate::And(vec![u.clone(), r.clone()])),
    }
}

/// Attempts to order `runs` so they can be streamed sequentially with zero merge overhead.
///
/// Returns `Some(ordered_runs)` iff every adjacent pair is provably non-overlapping under
/// `ASC NULLS LAST` ordering on `sort_key`.
fn try_order_disjoint(
    runs: &[(FileRunSpec, Option<ColumnBounds>)],
    composite_key: bool,
) -> Option<Vec<FileRunSpec>> {
    if runs.len() <= 1 {
        return Some(runs.iter().map(|(spec, _)| spec.clone()).collect());
    }

    let mut indexed: Vec<(usize, &ColumnBounds)> = Vec::with_capacity(runs.len());
    let mut sample_min = None;
    for (i, (_, bounds)) in runs.iter().enumerate() {
        let b = bounds.as_ref()?;
        if let ColumnBounds::Range { min, .. } = b {
            if let Some(first) = sample_min {
                min.compare(first)?;
            } else {
                sample_min = Some(min);
            }
        }
        indexed.push((i, b));
    }

    indexed.sort_by(|(_, a), (_, b)| match (a, b) {
        (ColumnBounds::AllNull, ColumnBounds::AllNull) => Ordering::Equal,
        (ColumnBounds::AllNull, ColumnBounds::Range { .. }) => Ordering::Greater,
        (ColumnBounds::Range { .. }, ColumnBounds::AllNull) => Ordering::Less,
        (ColumnBounds::Range { min: min_a, .. }, ColumnBounds::Range { min: min_b, .. }) => {
            min_a.compare(min_b).expect("validated comparable")
        }
    });

    for pair in indexed.windows(2) {
        let (_, prev) = pair[0];
        let (_, next) = pair[1];
        let ColumnBounds::Range {
            max: prev_max,
            has_nulls: false,
            ..
        } = prev
        else {
            // A run containing NULLs spans to +infinity (NULLS LAST), so no run can follow it
            // without merging.
            return None;
        };
        match next {
            ColumnBounds::AllNull => {}
            ColumnBounds::Range { min: next_min, .. } => {
                let ord = prev_max.compare(next_min)?;
                let ok = if composite_key {
                    ord.is_lt()
                } else {
                    ord.is_le()
                };
                if !ok {
                    return None;
                }
            }
        }
    }

    Some(
        indexed
            .into_iter()
            .map(|(i, _)| runs[i].0.clone())
            .collect(),
    )
}

/// Per-partition pull cursor yielding non-empty batches in global `ASC NULLS LAST` sort order.
pub struct OrderedScanWorker {
    state: WorkerMode,
    shared: Arc<OrderedScanShared>,
}

impl Drop for OrderedScanWorker {
    fn drop(&mut self) {
        self.state = WorkerMode::Done;
    }
}

enum WorkerMode {
    Disjoint(DisjointReader),
    MergePending {
        runs: Vec<FileRunSpec>,
        filter_expr: Option<Expression>,
        mem_batch: Option<RecordBatch>,
    },
    Merging(Box<KWayMerger>),
    Done,
}

impl OrderedScanWorker {
    pub async fn next_batch(&mut self) -> Option<StorageResult<RecordBatch>> {
        if matches!(self.state, WorkerMode::Done) {
            return None;
        }
        if self.shared.cancel.stopped() {
            self.state = WorkerMode::Done;
            return None;
        }

        // Synchronously construct the merger before any `.await` so dropping the future mid-poll
        // leaves the worker in `WorkerMode::Merging` with all pending refills intact.
        if matches!(self.state, WorkerMode::MergePending { .. }) {
            let WorkerMode::MergePending {
                runs,
                filter_expr,
                mem_batch,
            } = std::mem::replace(&mut self.state, WorkerMode::Done)
            else {
                unreachable!()
            };
            match KWayMerger::new(&self.shared, runs, filter_expr, mem_batch) {
                Ok(merger) => self.state = WorkerMode::Merging(Box::new(merger)),
                Err(e) => return self.shared.cancel.cancel().then_some(Err(e)),
            }
        }

        let result = match &mut self.state {
            WorkerMode::Done => return None,
            WorkerMode::Disjoint(reader) => reader.next_batch(&self.shared).await,
            WorkerMode::Merging(merger) => merger.next_batch(&self.shared).await,
            WorkerMode::MergePending { .. } => unreachable!(),
        };

        match result {
            None => {
                self.state = WorkerMode::Done;
                None
            }
            Some(Ok(batch)) => Some(Ok(batch)),
            Some(Err(e)) => {
                self.state = WorkerMode::Done;
                self.shared.cancel.cancel().then_some(Err(e))
            }
        }
    }
}
