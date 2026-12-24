//! Timestamp-only-ordered streaming ASOF worker (`GtEq` / `Gt`) with bounded pool compaction.

use arrow::compute::interleave_record_batch;
use arrow::record_batch::RecordBatch;
use storage::ordered::OrderedScanWorker;

use crate::error::EngineResult;
use crate::exec::DEFAULT_BATCH_SIZE;
use crate::exec::asof::eval_asof_side;
use crate::exec::hash_table::{GroupConverter, GroupTable};

use super::{
    MAX_POOLED_BATCHES, MatchBuffer, RightCursor, StreamingAsofGlobal, StreamingAsofSource,
    gc_byte_views, pull_filtered_batch,
};

pub(super) struct TimeOnlyWorker {
    left: OrderedScanWorker,
    right: RightCursor,
    /// `true` for `Gt` (`r_ts < l_ts`), `false` for `GtEq` (`r_ts <= l_ts`).
    strict: bool,
    table: GroupTable,
    /// Latest `(pool_batch_idx, row_idx)` for each `key_id` in `table`.
    latest: Vec<(usize, usize)>,
    /// Retained `(batch_id, RecordBatch)` entries referenced by `latest`.
    pool: Vec<(u64, RecordBatch)>,
    pool_rows: usize,
    /// Pool index for `self.right.current` once at least one row from it is referenced by `latest`.
    current_pool_slot: Option<usize>,
}

impl TimeOnlyWorker {
    pub(super) fn new(
        left: OrderedScanWorker,
        right: OrderedScanWorker,
        converter: GroupConverter,
        strict: bool,
    ) -> Self {
        Self {
            left,
            right: RightCursor::new(right),
            strict,
            table: GroupTable::with_converter(converter),
            latest: Vec::new(),
            pool: Vec::new(),
            pool_rows: 0,
            current_pool_slot: None,
        }
    }

    fn maybe_compact(&mut self) -> EngineResult<()> {
        let row_threshold = 4 * self.latest.len().max(DEFAULT_BATCH_SIZE);
        if self.pool.is_empty()
            || self.latest.is_empty()
            || (self.pool_rows <= row_threshold && self.pool.len() < MAX_POOLED_BATCHES)
        {
            return Ok(());
        }
        let batch_refs: Vec<&RecordBatch> = self.pool.iter().map(|(_, b)| b).collect();
        let compacted = gc_byte_views(interleave_record_batch(&batch_refs, &self.latest)?)?;
        let live_len = self.latest.len();
        let batch_id = self.right.alloc_batch_id();
        self.pool.clear();
        self.pool.push((batch_id, compacted));
        self.pool_rows = live_len;
        for (i, slot) in self.latest.iter_mut().enumerate() {
            *slot = (0, i);
        }
        Ok(())
    }

    pub(super) async fn next_batch(
        &mut self,
        src: &StreamingAsofSource,
        global: &StreamingAsofGlobal,
    ) -> EngineResult<Option<RecordBatch>> {
        let right_col_count = src.right.schema().fields().len();

        while let Some(left_batch) =
            pull_filtered_batch(&mut self.left, &src.left.operators, global).await?
        {
            let num_rows = left_batch.num_rows();
            let left_side = eval_asof_side(&left_batch, &src.left_ts, &src.left_keys)?;
            let left_key_rows = self.table.convert_columns(&left_side.key_arrays)?;
            let mut out_buf = MatchBuffer::with_capacity(num_rows, right_col_count);

            for i in 0..num_rows {
                if left_side.valid.as_ref().is_some_and(|nb| nb.is_null(i)) {
                    out_buf.push_none();
                    continue;
                }
                let l_ts = left_side.timestamps.value(i);

                while self
                    .right
                    .ensure_loaded(src, Some(self.table.converter()), global)
                    .await?
                {
                    let active = self
                        .right
                        .current
                        .as_mut()
                        .expect("ensure_loaded returned true");
                    let r_ts = active.ts_value();
                    let qualifies = if self.strict {
                        r_ts < l_ts
                    } else {
                        r_ts <= l_ts
                    };
                    if !qualifies {
                        break;
                    }

                    let key_row = active
                        .key_row()
                        .expect("TimeOnly always passes converter to RightCursor");
                    let key_id = self.table.insert_or_get(key_row) as usize;
                    let row_idx = active.cursor;
                    let pool_slot = *self.current_pool_slot.get_or_insert_with(|| {
                        let s = self.pool.len();
                        self.pool_rows += active.batch.num_rows();
                        self.pool.push((active.batch_id, active.batch.clone()));
                        s
                    });
                    let exhausted = !active.advance_in_batch();

                    if key_id == self.latest.len() {
                        self.latest.push((pool_slot, row_idx));
                    } else {
                        self.latest[key_id] = (pool_slot, row_idx);
                    }

                    if exhausted {
                        self.right.current = None;
                        self.current_pool_slot = None;
                        self.maybe_compact()?;
                    }
                }

                if global.is_cancelled() {
                    return Ok(None);
                }

                match self.table.get(left_key_rows.row(i)) {
                    Some(key_id) => {
                        let (pool_slot, row_idx) = self.latest[key_id as usize];
                        let (batch_id, ref batch) = self.pool[pool_slot];
                        out_buf.push_match(batch_id, batch, row_idx)?;
                    }
                    None => out_buf.push_none(),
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
