use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, UInt32Array, new_null_array};
use arrow::compute::{concat_batches, filter_record_batch, take};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use crate::error::EngineResult;
use crate::exec::DEFAULT_BATCH_SIZE;
use crate::exec::eval::{ColumnarValue, evaluate};
use crate::exec::join::compact_utf8_view;
use crate::exec::join::table::PartitionHashTable;
use crate::expr::Expr;
use crate::logical::JoinType;

#[derive(Default)]
pub(super) struct ProbeScratch {
    pub(super) left_indices: Vec<u32>,
    pub(super) right_indices: Vec<u32>,
    pub(super) unmatched_indices: Vec<u32>,
}

impl ProbeScratch {
    pub(super) fn release(&mut self) {
        self.left_indices = Vec::new();
        self.right_indices = Vec::new();
        self.unmatched_indices = Vec::new();
    }
}

pub(super) struct ProbeOutputSpec {
    pub(super) join_type: JoinType,
    pub(super) left_keys: Vec<Expr>,
    pub(super) filter: Option<Expr>,
    pub(super) filter_schema: Option<SchemaRef>,
    pub(super) left_schema: SchemaRef,
    pub(super) right_schema: SchemaRef,
    pub(super) output_schema: SchemaRef,
    pub(super) output_has_utf8_view: bool,
}

impl ProbeOutputSpec {
    pub(super) fn part_stop_rows(&self) -> usize {
        if self.filter.is_some() {
            DEFAULT_BATCH_SIZE / 2
        } else {
            DEFAULT_BATCH_SIZE
        }
    }

    pub(super) fn materialize_matches(
        &self,
        probe_batch: &RecordBatch,
        build_batch: &RecordBatch,
        left_indices: &[u32],
        right_indices: &[u32],
        probe_matched: Option<&mut [bool]>,
        on_build_match: impl FnMut(u32),
    ) -> EngineResult<Option<RecordBatch>> {
        let count = left_indices.len();
        debug_assert_eq!(count, right_indices.len());
        if count == 0 {
            return Ok(None);
        }

        let left_cols = take_columns(probe_batch, left_indices)?;
        let right_cols = take_columns(build_batch, right_indices)?;
        let mut cols = Vec::with_capacity(left_cols.len() + right_cols.len());
        cols.extend(left_cols);
        cols.extend(right_cols);

        let batch_schema = self.filter_schema.as_ref().unwrap_or(&self.output_schema);
        let candidate = RecordBatch::try_new_with_options(
            batch_schema.clone(),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(count)),
        )?;

        let selection = match &self.filter {
            None => MatchSelection::All,
            Some(expr) => eval_residual_filter(expr, &candidate)?,
        };

        mark_matches(
            &selection,
            left_indices,
            right_indices,
            probe_matched,
            on_build_match,
        );

        let surviving = match selection {
            MatchSelection::None => return Ok(None),
            MatchSelection::All => candidate,
            MatchSelection::Mask(mask) => filter_record_batch(&candidate, &mask)?,
        };

        if self.filter.is_some() {
            Ok(Some(relabel_schema(&surviving, &self.output_schema)?))
        } else {
            Ok(Some(surviving))
        }
    }

    pub(super) fn emit_unmatched_probe_chunk(
        &self,
        probe_batch: &RecordBatch,
        probe_matched: &[bool],
        unmatched_cursor: &mut usize,
        budget: usize,
        scratch: &mut Vec<u32>,
    ) -> EngineResult<Option<RecordBatch>> {
        let num_rows = probe_batch.num_rows();
        scratch.clear();
        while *unmatched_cursor < num_rows && scratch.len() < budget {
            let row = *unmatched_cursor;
            *unmatched_cursor += 1;
            if !probe_matched[row] {
                scratch.push(row as u32);
            }
        }
        if scratch.is_empty() {
            return Ok(None);
        }
        let left_cols = take_columns(probe_batch, scratch)?;
        Ok(Some(pad_right_nulls(
            left_cols,
            scratch.len(),
            &self.right_schema,
            &self.output_schema,
        )?))
    }

    pub(super) fn emit_unmatched_build_chunk(
        &self,
        table: &PartitionHashTable,
        row_cursor: &mut usize,
        scratch: &mut Vec<u32>,
    ) -> EngineResult<Option<RecordBatch>> {
        *row_cursor = table.collect_unmatched(*row_cursor, DEFAULT_BATCH_SIZE, scratch);
        if scratch.is_empty() {
            return Ok(None);
        }
        let right_cols = take_columns(table.batch(), scratch)?;
        Ok(Some(pad_left_nulls(
            &self.left_schema,
            right_cols,
            scratch.len(),
            &self.output_schema,
        )?))
    }

    pub(super) fn combine_pending(
        &self,
        mut pending: Vec<RecordBatch>,
    ) -> EngineResult<Option<RecordBatch>> {
        let batch = match pending.len() {
            0 => return Ok(None),
            1 => pending.pop().unwrap(),
            _ => concat_batches(&self.output_schema, pending.iter())?,
        };
        if self.output_has_utf8_view {
            Ok(Some(compact_utf8_view(batch)?))
        } else {
            Ok(Some(batch))
        }
    }
}

enum MatchSelection {
    All,
    None,
    Mask(BooleanArray),
}

fn eval_residual_filter(expr: &Expr, batch: &RecordBatch) -> EngineResult<MatchSelection> {
    match evaluate(expr, batch)? {
        ColumnarValue::Scalar(scalar) => {
            let b = scalar.as_boolean();
            Ok(if b.is_valid(0) && b.value(0) {
                MatchSelection::All
            } else {
                MatchSelection::None
            })
        }
        ColumnarValue::Array(mask_arr) => {
            let mask = mask_arr.as_boolean();
            let true_count = mask.true_count();
            if true_count == 0 {
                Ok(MatchSelection::None)
            } else if true_count == batch.num_rows() {
                Ok(MatchSelection::All)
            } else {
                Ok(MatchSelection::Mask(mask.clone()))
            }
        }
    }
}

fn mark_matches(
    selection: &MatchSelection,
    left_indices: &[u32],
    right_indices: &[u32],
    mut probe_matched: Option<&mut [bool]>,
    mut on_build_match: impl FnMut(u32),
) {
    match selection {
        MatchSelection::None => {}
        MatchSelection::All => {
            for &build_row in right_indices {
                on_build_match(build_row);
            }
            if let Some(matched) = probe_matched.as_deref_mut() {
                for &probe_row in left_indices {
                    matched[probe_row as usize] = true;
                }
            }
        }
        MatchSelection::Mask(mask) => {
            for k in 0..left_indices.len() {
                if mask.is_valid(k) && mask.value(k) {
                    on_build_match(right_indices[k]);
                    if let Some(matched) = probe_matched.as_deref_mut() {
                        matched[left_indices[k] as usize] = true;
                    }
                }
            }
        }
    }
}

pub(super) fn slice_next_chunk(batch: &RecordBatch, offset: &mut usize) -> RecordBatch {
    let num_rows = batch.num_rows();
    let len = DEFAULT_BATCH_SIZE.min(num_rows - *offset);
    let slice = if *offset == 0 && len == num_rows {
        batch.clone()
    } else {
        batch.slice(*offset, len)
    };
    *offset += len;
    slice
}

fn take_columns(batch: &RecordBatch, indices: &[u32]) -> EngineResult<Vec<ArrayRef>> {
    let index_array = UInt32Array::from_iter_values(indices.iter().copied());
    batch
        .columns()
        .iter()
        .map(|col| Ok(take(col.as_ref(), &index_array, None)?))
        .collect()
}

fn relabel_schema(batch: &RecordBatch, schema: &SchemaRef) -> EngineResult<RecordBatch> {
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        batch.columns().to_vec(),
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

pub(super) fn pad_right_nulls(
    left_cols: Vec<ArrayRef>,
    num_rows: usize,
    right_schema: &Schema,
    output_schema: &SchemaRef,
) -> EngineResult<RecordBatch> {
    let mut cols = Vec::with_capacity(left_cols.len() + right_schema.fields().len());
    cols.extend(left_cols);
    for field in right_schema.fields() {
        cols.push(new_null_array(field.data_type(), num_rows));
    }
    Ok(RecordBatch::try_new_with_options(
        output_schema.clone(),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )?)
}

pub(super) fn pad_left_nulls(
    left_schema: &Schema,
    right_cols: Vec<ArrayRef>,
    num_rows: usize,
    output_schema: &SchemaRef,
) -> EngineResult<RecordBatch> {
    let mut cols = Vec::with_capacity(left_schema.fields().len() + right_cols.len());
    for field in left_schema.fields() {
        cols.push(new_null_array(field.data_type(), num_rows));
    }
    cols.extend(right_cols);
    Ok(RecordBatch::try_new_with_options(
        output_schema.clone(),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )?)
}
