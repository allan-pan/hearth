//! `O(1)`-state key-and-time-ordered streaming ASOF worker supporting all four `AsofMatchOp`s.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow::array::UInt32Array;
use arrow::compute::take_record_batch;
use arrow::record_batch::RecordBatch;
use arrow::row::{Row, RowConverter};
use storage::ordered::OrderedScanWorker;

use crate::error::EngineResult;
use crate::exec::asof::eval_asof_side;
use crate::logical::AsofMatchOp;

use super::{
    MatchBuffer, RightCursor, StreamingAsofGlobal, StreamingAsofSource, gc_byte_views,
    pull_filtered_batch,
};

/// Saved latest matching right row for backward ops (`GtEq`, `Gt`).
///
/// Zero-copy (`InCurrent`) while pointing into `RightCursor::current`; detached into a GC'd 1-row
/// `RecordBatch` only when `RightCursor` rolls over so old 8,192-row buffers drop immediately.
struct SavedMatch {
    key: Option<Vec<u8>>,
    loc: SavedLoc,
}

enum SavedLoc {
    InCurrent {
        row_idx: usize,
    },
    Detached {
        batch_id: u64,
        single_row: RecordBatch,
    },
}

pub(super) struct KeyAndTimeWorker {
    left: OrderedScanWorker,
    right: RightCursor,
    converter: Option<Arc<RowConverter>>,
    saved: Option<SavedMatch>,
}

impl KeyAndTimeWorker {
    pub(super) fn new(
        left: OrderedScanWorker,
        right: OrderedScanWorker,
        converter: Option<Arc<RowConverter>>,
    ) -> Self {
        Self {
            left,
            right: RightCursor::new(right),
            converter,
            saved: None,
        }
    }

    async fn advance_right(
        &mut self,
        src: &StreamingAsofSource,
        global: &StreamingAsofGlobal,
    ) -> EngineResult<bool> {
        if let Some(active) = self.right.current.as_mut() {
            if active.advance_in_batch() {
                return Ok(true);
            }
            // Right batch is exhausted. If `saved` points into it, detach and GC that single row
            // before dropping the 8,192-row right batch.
            if let Some(saved) = self.saved.as_mut()
                && let SavedLoc::InCurrent { row_idx } = saved.loc
            {
                let idx = UInt32Array::from(vec![row_idx as u32]);
                let single_row = gc_byte_views(take_record_batch(&active.batch, &idx)?)?;
                let batch_id = self.right.alloc_batch_id();
                saved.loc = SavedLoc::Detached {
                    batch_id,
                    single_row,
                };
            }
            self.right.current = None;
        }
        self.right
            .ensure_loaded(src, self.converter.as_deref(), global)
            .await
    }

    pub(super) async fn next_batch(
        &mut self,
        src: &StreamingAsofSource,
        global: &StreamingAsofGlobal,
    ) -> EngineResult<Option<RecordBatch>> {
        let is_backward = matches!(src.match_op, AsofMatchOp::GtEq | AsofMatchOp::Gt);
        let right_col_count = src.right.schema().fields().len();

        while let Some(left_batch) =
            pull_filtered_batch(&mut self.left, &src.left.operators, global).await?
        {
            let num_rows = left_batch.num_rows();
            let left_side = eval_asof_side(&left_batch, &src.left_ts, &src.left_keys)?;
            let left_key_rows = self
                .converter
                .as_deref()
                .map(|c| c.convert_columns(&left_side.key_arrays))
                .transpose()?;

            let mut out_buf = MatchBuffer::with_capacity(num_rows, right_col_count);

            for i in 0..num_rows {
                if left_side.valid.as_ref().is_some_and(|nb| nb.is_null(i)) {
                    out_buf.push_none();
                    continue;
                }

                let l_ts = left_side.timestamps.value(i);
                let l_key_row = left_key_rows.as_ref().map(|r| r.row(i));
                let l_key = l_key_row.as_ref().map(|r| r.as_ref());

                if is_backward
                    && let Some(saved) = &self.saved
                    && saved.key.as_deref() != l_key
                {
                    self.saved = None;
                }

                // Unified advance loop:
                // - Backward (`GtEq`/`Gt`): advance through all qualifying rows (`r_ts <= l_ts` /
                //   `r_ts < l_ts`), recording each so ties land on the LAST matching right row.
                // - Forward (`LtEq`/`Lt`): advance past non-qualifying rows (`r_ts < l_ts` /
                //   `r_ts <= l_ts`), stopping at the FIRST qualifying right row.
                while self
                    .right
                    .ensure_loaded(src, self.converter.as_deref(), global)
                    .await?
                {
                    let active = self
                        .right
                        .current
                        .as_ref()
                        .expect("ensure_loaded returned true");
                    match compare_keys(active.key_row(), l_key_row) {
                        Ordering::Less => {
                            self.advance_right(src, global).await?;
                        }
                        Ordering::Greater => break,
                        Ordering::Equal => {
                            if !right_should_advance(src.match_op, active.ts_value(), l_ts) {
                                break;
                            }
                            if is_backward {
                                match self.saved.as_mut() {
                                    Some(existing) => {
                                        existing.loc = SavedLoc::InCurrent {
                                            row_idx: active.cursor,
                                        };
                                    }
                                    None => {
                                        self.saved = Some(SavedMatch {
                                            key: l_key.map(|k| k.to_vec()),
                                            loc: SavedLoc::InCurrent {
                                                row_idx: active.cursor,
                                            },
                                        });
                                    }
                                }
                            }
                            self.advance_right(src, global).await?;
                        }
                    }
                }

                if global.is_cancelled() {
                    return Ok(None);
                }

                if is_backward {
                    match self.saved.as_ref() {
                        Some(saved) => match &saved.loc {
                            SavedLoc::InCurrent { row_idx } => {
                                let active = self
                                    .right
                                    .current
                                    .as_ref()
                                    .expect("InCurrent implies active right batch");
                                out_buf.push_match(active.batch_id, &active.batch, *row_idx)?;
                            }
                            SavedLoc::Detached {
                                batch_id,
                                single_row,
                            } => {
                                out_buf.push_match(*batch_id, single_row, 0)?;
                            }
                        },
                        None => out_buf.push_none(),
                    }
                } else {
                    match self.right.current.as_ref() {
                        Some(active) if compare_keys(active.key_row(), l_key_row).is_eq() => {
                            out_buf.push_match(active.batch_id, &active.batch, active.cursor)?;
                        }
                        _ => out_buf.push_none(),
                    }
                }
            }

            if let Some(out) = out_buf.finish(
                &left_batch,
                src.right.schema(),
                &src.output_schema,
                src.join_type,
            )? {
                return Ok(Some(out));
            }
        }
        Ok(None)
    }
}

fn compare_keys(right: Option<Row<'_>>, left: Option<Row<'_>>) -> Ordering {
    match (right, left) {
        (Some(rk), Some(lk)) => rk.cmp(&lk),
        _ => Ordering::Equal,
    }
}

fn right_should_advance(op: AsofMatchOp, right_ts: i64, left_ts: i64) -> bool {
    match op {
        AsofMatchOp::GtEq | AsofMatchOp::Lt => right_ts <= left_ts,
        AsofMatchOp::Gt | AsofMatchOp::LtEq => right_ts < left_ts,
    }
}
