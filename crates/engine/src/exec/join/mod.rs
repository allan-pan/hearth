#![cfg_attr(
    not(test),
    expect(dead_code, reason = "hash join components wired in upcoming commits")
)]

use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray};
use arrow::buffer::NullBuffer;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::Rows;
use rapidhash::v3::rapidhash_v3;

use crate::error::EngineResult;
use crate::exec::eval;
use crate::expr::Expr;

pub(crate) mod build;
mod build_spill;
#[cfg(test)]
mod build_tests;
pub(crate) mod probe;
#[cfg(test)]
mod probe_tests;
pub(crate) mod runtime_filter;
pub(crate) mod sync;
pub(crate) mod table;

pub(crate) const RADIX_BITS: u32 = 6;
pub(crate) const NUM_PARTITIONS: usize = 1 << RADIX_BITS;

#[inline]
pub(crate) fn hash_key(key_bytes: &[u8]) -> u64 {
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

pub(crate) fn compact_utf8_view(batch: RecordBatch) -> EngineResult<RecordBatch> {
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
