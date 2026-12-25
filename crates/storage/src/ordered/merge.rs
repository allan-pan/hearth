//! Bounded-memory streaming k-way merge with zero-allocation min-heap and cancel-safe refills.

use std::sync::Arc;

use arrow::array::UInt32Array;
use arrow::compute::{interleave_record_batch, take_record_batch};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::{Row, RowConverter, Rows};
use vortex::expr::Expression;

use crate::block_index::BLOCK_ROWS;
use crate::error::{StorageError, StorageResult};
use crate::ordered::OrderedScanShared;
use crate::ordered::reader::{FileRunSpec, SequentialRunReader};
use crate::table::sort_key_converter;

const MERGE_OUTPUT_BATCH_ROWS: usize = BLOCK_ROWS as usize;
const ZERO_COPY_STREAK_ROWS: usize = 1_024;

struct ActiveBatch {
    batch: RecordBatch,
    rows: Rows,
    cursor: usize,
}

impl ActiveBatch {
    fn from_sorted(
        batch: RecordBatch,
        converter: &RowConverter,
        key_positions: &[usize],
    ) -> StorageResult<Self> {
        let key_cols: Vec<_> = key_positions
            .iter()
            .map(|&pos| batch.column(pos).clone())
            .collect();
        let rows = converter.convert_columns(&key_cols)?;
        Ok(Self {
            batch,
            rows,
            cursor: 0,
        })
    }

    fn from_unsorted(
        batch: RecordBatch,
        converter: &RowConverter,
        key_positions: &[usize],
    ) -> StorageResult<Self> {
        let key_cols: Vec<_> = key_positions
            .iter()
            .map(|&pos| batch.column(pos).clone())
            .collect();
        let rows = converter.convert_columns(&key_cols)?;
        if batch.num_rows() <= 1 {
            return Ok(Self {
                batch,
                rows,
                cursor: 0,
            });
        }

        let row_count = u32::try_from(batch.num_rows()).map_err(|_| {
            StorageError::Internal("batch exceeds u32 row count for sorting".into())
        })?;
        let mut indices: Vec<u32> = (0..row_count).collect();
        indices.sort_by(|&a, &b| rows.row(a as usize).cmp(&rows.row(b as usize)));
        if indices.windows(2).all(|w| w[0] < w[1]) {
            return Ok(Self {
                batch,
                rows,
                cursor: 0,
            });
        }

        let sorted = take_record_batch(&batch, &UInt32Array::from(indices))?;
        Self::from_sorted(sorted, converter, key_positions)
    }

    fn current_row(&self) -> Row<'_> {
        self.rows.row(self.cursor)
    }

    fn is_exhausted(&self) -> bool {
        self.cursor >= self.batch.num_rows()
    }
}

struct MergeRun {
    reader: Option<SequentialRunReader>,
    active: Option<ActiveBatch>,
}

impl MergeRun {
    fn current_row(&self) -> Row<'_> {
        self.active
            .as_ref()
            .expect("heap entry implies active batch")
            .current_row()
    }

    async fn refill(
        &mut self,
        shared: &OrderedScanShared,
        converter: &RowConverter,
    ) -> StorageResult<bool> {
        self.active = None;
        let Some(reader) = self.reader.as_mut() else {
            return Ok(false);
        };
        let Some(batch) = reader
            .next_batch(&shared.session, &shared.merge_schema, &shared.cancel)
            .await
            .transpose()?
        else {
            self.reader = None;
            return Ok(false);
        };
        self.active = Some(ActiveBatch::from_sorted(
            batch,
            converter,
            &shared.sort_key_merge_positions,
        )?);
        Ok(true)
    }
}

pub(super) struct KWayMerger {
    converter: RowConverter,
    runs: Vec<MergeRun>,
    /// Index-based min-heap over `runs`, ordered by `(runs[idx].current_row(), idx)`.
    heap: Vec<usize>,
    /// Run indices awaiting their next chunk before the next merge step. Drained at the start of
    /// `next_batch` so every merge step is synchronous and cancellation-safe.
    pending_refills: Vec<usize>,
}

impl KWayMerger {
    pub(super) fn new(
        shared: &OrderedScanShared,
        file_runs: Vec<FileRunSpec>,
        filter_expr: Option<Expression>,
        mem_batch: Option<RecordBatch>,
    ) -> StorageResult<Self> {
        let converter = sort_key_converter(&shared.merge_schema, &shared.sort_key_merge_positions)?;
        let cap = file_runs.len() + usize::from(mem_batch.is_some());
        let mut runs = Vec::with_capacity(cap);
        let mut pending_refills = Vec::with_capacity(file_runs.len());

        for spec in file_runs {
            let reader =
                SequentialRunReader::new(spec, &shared.merge_projection, filter_expr.as_ref())?;
            pending_refills.push(runs.len());
            runs.push(MergeRun {
                reader: Some(reader),
                active: None,
            });
        }
        // Reverse so `pending_refills.pop()` fills run 0 first.
        pending_refills.reverse();

        let mut merger = Self {
            converter,
            runs,
            heap: Vec::with_capacity(cap),
            pending_refills,
        };

        if let Some(mem) = mem_batch {
            let active = ActiveBatch::from_unsorted(
                mem,
                &merger.converter,
                &shared.sort_key_merge_positions,
            )?;
            let run_idx = merger.runs.len();
            merger.runs.push(MergeRun {
                reader: None,
                active: Some(active),
            });
            merger.push_min(run_idx);
        }

        Ok(merger)
    }

    fn run_less(&self, a: usize, b: usize) -> bool {
        (self.runs[a].current_row(), a) < (self.runs[b].current_row(), b)
    }

    fn push_min(&mut self, run_idx: usize) {
        let mut pos = self.heap.len();
        self.heap.push(run_idx);
        while pos > 0 {
            let parent = (pos - 1) / 2;
            if self.run_less(self.heap[pos], self.heap[parent]) {
                self.heap.swap(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    fn pop_min(&mut self) -> Option<usize> {
        if self.heap.is_empty() {
            return None;
        }
        let min = self.heap.swap_remove(0);
        let len = self.heap.len();
        let mut pos = 0;
        loop {
            let left = 2 * pos + 1;
            let right = left + 1;
            let mut smallest = pos;
            if left < len && self.run_less(self.heap[left], self.heap[smallest]) {
                smallest = left;
            }
            if right < len && self.run_less(self.heap[right], self.heap[smallest]) {
                smallest = right;
            }
            if smallest == pos {
                break;
            }
            self.heap.swap(pos, smallest);
            pos = smallest;
        }
        Some(min)
    }

    pub(super) async fn next_batch(
        &mut self,
        shared: &OrderedScanShared,
    ) -> Option<StorageResult<RecordBatch>> {
        // Perform all async chunk refills before mutating heap/cursors or accumulating output.
        while let Some(&run_idx) = self.pending_refills.last() {
            if shared.cancel.stopped() {
                return None;
            }
            match self.runs[run_idx].refill(shared, &self.converter).await {
                Ok(true) => {
                    self.pending_refills.pop();
                    self.push_min(run_idx);
                }
                Ok(false) => {
                    if shared.cancel.stopped() {
                        return None;
                    }
                    self.pending_refills.pop();
                }
                Err(e) => return Some(Err(e)),
            }
        }

        if shared.cancel.stopped() || self.heap.is_empty() {
            return None;
        }

        let mut run_slots: Vec<Option<usize>> = vec![None; self.runs.len()];
        let mut out_batches: Vec<RecordBatch> = Vec::new();
        let mut out_indices: Vec<(usize, usize)> = Vec::new();

        while let Some(run_idx) = self.pop_min() {
            let second_key = self.heap.first().map(|&idx| self.runs[idx].current_row());
            let (start, streak_end, sole_run) = {
                let active = self.runs[run_idx]
                    .active
                    .as_ref()
                    .expect("heap entry implies active batch");
                let start = active.cursor;
                let remaining_cap = MERGE_OUTPUT_BATCH_ROWS - out_indices.len();
                let scan_limit = active.batch.num_rows().min(start + remaining_cap);
                let streak_end = match second_key {
                    None => scan_limit,
                    Some(limit_key) => {
                        let mut end = start + 1;
                        while end < scan_limit && active.rows.row(end) <= limit_key {
                            end += 1;
                        }
                        end
                    }
                };
                (start, streak_end, second_key.is_none())
            };

            let take_len = streak_end - start;
            let active = self.runs[run_idx]
                .active
                .as_mut()
                .expect("heap entry implies active batch");
            active.cursor = streak_end;
            let exhausted = active.is_exhausted();

            // Zero-copy fast path when output is empty and the streak is large enough to amortize
            // downstream batch overhead (or is the sole surviving run).
            if out_indices.is_empty() && (take_len >= ZERO_COPY_STREAK_ROWS || sole_run) {
                let sliced = active.batch.slice(start, take_len);
                if exhausted {
                    self.runs[run_idx].active = None;
                    if self.runs[run_idx].reader.is_some() {
                        self.pending_refills.push(run_idx);
                    }
                } else {
                    self.push_min(run_idx);
                }
                return Some(strip_merge_columns(shared, sliced));
            }

            let batch_slot = *run_slots[run_idx].get_or_insert_with(|| {
                let slot = out_batches.len();
                out_batches.push(active.batch.clone());
                slot
            });
            out_indices.extend((start..streak_end).map(|r| (batch_slot, r)));

            if exhausted {
                self.runs[run_idx].active = None;
                if self.runs[run_idx].reader.is_some() {
                    self.pending_refills.push(run_idx);
                    break;
                }
            } else {
                self.push_min(run_idx);
            }
            if out_indices.len() >= MERGE_OUTPUT_BATCH_ROWS {
                break;
            }
        }

        if out_indices.is_empty() {
            return None;
        }
        let batch_refs: Vec<&RecordBatch> = out_batches.iter().collect();
        let merged = match interleave_record_batch(&batch_refs, &out_indices) {
            Ok(batch) => batch,
            Err(e) => return Some(Err(e.into())),
        };
        Some(strip_merge_columns(shared, merged))
    }
}

fn strip_merge_columns(
    shared: &OrderedScanShared,
    batch: RecordBatch,
) -> StorageResult<RecordBatch> {
    let keep = shared.output_schema.fields().len();
    if batch.num_columns() == keep {
        return Ok(batch);
    }
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(&shared.output_schema),
        batch.columns()[..keep].to_vec(),
        &options,
    )?)
}
