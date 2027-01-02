use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, UInt32Array};
use arrow::buffer::NullBuffer;
use arrow::compute::{concat_batches, take_record_batch};
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::Rows;
use rapidhash::v3::rapidhash_v3;

use crate::error::EngineResult;
use crate::exec::eval;
use crate::expr::Expr;

mod build;
mod build_spill;
#[cfg(test)]
mod build_tests;
mod probe;
mod probe_drain;
#[cfg(test)]
mod probe_drain_tests;
mod probe_materialize;
mod probe_spill;
#[cfg(test)]
mod probe_spill_tests;
#[cfg(test)]
mod probe_tests;
mod runtime_filter;
mod sync;
mod table;
#[cfg(test)]
mod test_util;

pub use build::{HashBuildSink, HashBuildState};
pub use probe::{HashProbeOp, ProbeGlobal, ProbeLocal};
pub use runtime_filter::RuntimeFilterSpec;
pub(crate) use runtime_filter::{
    CompiledRuntimeFilters, RuntimeFilterDemand, RuntimeFilterInit, RuntimeFilterScratch,
};

pub(crate) const RADIX_BITS: u32 = 6;
pub(crate) const NUM_PARTITIONS: usize = 1 << RADIX_BITS;
const MAX_STAGING_BYTE_CAP: usize = 2 * 1024 * 1024;

pub(super) fn worker_staging_byte_cap(
    memory_limit: Option<usize>,
    worker_count: usize,
) -> Option<usize> {
    let workers = worker_count.max(1);
    memory_limit.map(|limit| (limit / (4usize.saturating_mul(workers))).min(MAX_STAGING_BYTE_CAP))
}

#[derive(Default)]
pub(super) struct BatchBuffer {
    pub(super) batches: Vec<RecordBatch>,
    pub(super) bytes: usize,
    pub(super) rows: usize,
}

impl BatchBuffer {
    pub(super) fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    pub(super) fn push(&mut self, batch: RecordBatch) -> usize {
        let bytes = batch.get_array_memory_size();
        self.rows = self.rows.saturating_add(batch.num_rows());
        self.bytes = self.bytes.saturating_add(bytes);
        self.batches.push(batch);
        bytes
    }

    pub(super) fn append_from(&mut self, other: &mut BatchBuffer) {
        if other.batches.is_empty() {
            return;
        }
        self.batches.append(&mut other.batches);
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.rows = self.rows.saturating_add(other.rows);
        other.bytes = 0;
        other.rows = 0;
    }

    pub(super) fn take(&mut self) -> (Vec<RecordBatch>, usize) {
        let batches = std::mem::take(&mut self.batches);
        let bytes = self.bytes;
        self.bytes = 0;
        self.rows = 0;
        (batches, bytes)
    }
}

pub(super) fn concat_or_pop(
    schema: &SchemaRef,
    batches: &mut Vec<RecordBatch>,
) -> EngineResult<RecordBatch> {
    if batches.len() == 1 {
        Ok(batches.pop().unwrap())
    } else {
        let batch = concat_batches(schema, batches.iter())?;
        batches.clear();
        Ok(batch)
    }
}

pub(super) fn schema_has_utf8_view(schema: &Schema) -> bool {
    schema
        .fields()
        .iter()
        .any(|f| matches!(f.data_type(), DataType::Utf8View))
}

pub(super) fn take_partition_batch(
    input: &RecordBatch,
    indices: &[u32],
    has_utf8_view: bool,
) -> EngineResult<RecordBatch> {
    if indices.len() == input.num_rows() {
        return Ok(input.clone());
    }
    let index_array = UInt32Array::from_iter_values(indices.iter().copied());
    let took = take_record_batch(input, &index_array)?;
    if has_utf8_view {
        compact_utf8_view(took)
    } else {
        Ok(took)
    }
}

#[inline]
pub(super) fn hash_key(key_bytes: &[u8]) -> u64 {
    rapidhash_v3(key_bytes)
}

#[inline]
pub(crate) fn partition_of(hash: u64) -> usize {
    (hash >> (64 - RADIX_BITS)) as usize
}

pub(crate) fn hash_rows(rows: &Rows, out: &mut Vec<u64>) {
    out.clear();
    out.reserve(rows.num_rows());
    for row in rows.iter() {
        out.push(hash_key(row.as_ref()));
    }
}

pub(crate) struct EvaluatedKeys {
    pub(crate) arrays: Vec<ArrayRef>,
    pub(crate) valid: Option<NullBuffer>,
}

impl EvaluatedKeys {
    pub(crate) fn is_valid(&self, row: usize) -> bool {
        self.valid.as_ref().is_none_or(|n| n.is_valid(row))
    }

    pub(crate) fn all_valid(&self) -> bool {
        self.valid.is_none()
    }
}

pub(crate) fn eval_join_keys(
    batch: &RecordBatch,
    key_exprs: &[Expr],
) -> EngineResult<EvaluatedKeys> {
    let num_rows = batch.num_rows();
    let arrays: Vec<ArrayRef> = key_exprs
        .iter()
        .map(|expr| eval::evaluate(expr, batch)?.into_array(num_rows))
        .collect::<EngineResult<_>>()?;
    let valid = NullBuffer::union_many(arrays.iter().map(|a| a.nulls()))
        .filter(|nulls| nulls.null_count() > 0);
    Ok(EvaluatedKeys { arrays, valid })
}

pub(super) fn compact_utf8_view(batch: RecordBatch) -> EngineResult<RecordBatch> {
    let schema = batch.schema();
    let columns: Vec<ArrayRef> = batch
        .columns()
        .iter()
        .map(|col| match col.as_string_view_opt() {
            Some(sv) => Arc::new(sv.gc()) as ArrayRef,
            None => col.clone(),
        })
        .collect();
    Ok(RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::exec::hash_table::build_converter;

    #[test]
    fn partition_of_uses_top_radix_bits() {
        assert_eq!(partition_of(0), 0);
        assert_eq!(partition_of((1u64 << 58) - 1), 0);
        assert_eq!(partition_of(1u64 << 58), 1);
        assert_eq!(partition_of(63u64 << 58), NUM_PARTITIONS - 1);
        assert_eq!(partition_of(u64::MAX), NUM_PARTITIONS - 1);
    }

    #[test]
    fn eval_join_keys_unions_nulls_and_hashes_consistently() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int64, true),
            Field::new("k2", DataType::Utf8View, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3), Some(1)])),
                Arc::new(StringViewArray::from(vec![
                    Some("a"),
                    Some("b"),
                    None,
                    Some("a"),
                ])),
            ],
        )
        .unwrap();

        let keys = eval_join_keys(
            &batch,
            &[
                Expr::Column {
                    index: 0,
                    name: "k1".to_string(),
                },
                Expr::Column {
                    index: 1,
                    name: "k2".to_string(),
                },
            ],
        )
        .unwrap();
        assert!(!keys.all_valid());
        assert!(keys.is_valid(0));
        assert!(!keys.is_valid(1));
        assert!(!keys.is_valid(2));
        assert!(keys.is_valid(3));

        let converter = build_converter(&[DataType::Int64, DataType::Utf8View]).unwrap();
        let rows = converter.convert_columns(&keys.arrays).unwrap();
        let mut hashes = vec![99];
        hash_rows(&rows, &mut hashes);
        assert_eq!(hashes.len(), 4);
        assert_eq!(hashes[0], hashes[3]);
    }
}
