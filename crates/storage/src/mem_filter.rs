//! Direct Arrow predicate evaluation and projection for in-memory batches.

use arrow::array::{ArrayRef, BooleanArray, Datum};
use arrow::compute::kernels::cmp::{eq, gt, gt_eq, lt, lt_eq};
use arrow::compute::{and_kleene, filter_record_batch, is_null, not, or_kleene};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;

use crate::error::{StorageError, StorageResult};
use crate::scan::{CmpOp, Predicate};
use crate::value::Literal;

pub(crate) fn filter_and_project(
    batch: &RecordBatch,
    predicate: Option<&Predicate>,
    projection: &[usize],
) -> StorageResult<RecordBatch> {
    let projected = batch.project(projection)?;
    match predicate {
        Some(Predicate::True) | None => Ok(projected),
        Some(pred) => {
            let mask = eval_predicate(batch, pred)?;
            Ok(filter_record_batch(&projected, &mask)?)
        }
    }
}

fn eval_predicate(batch: &RecordBatch, predicate: &Predicate) -> StorageResult<BooleanArray> {
    let rows = batch.num_rows();
    match predicate {
        Predicate::Compare { column, op, value } => compare_column(batch, column, *op, value),
        Predicate::In { column, values } => fold_masks(
            values
                .iter()
                .map(|v| compare_column(batch, column, CmpOp::Eq, v)),
            or_kleene,
            rows,
            false,
        ),
        Predicate::IsNull { column } => Ok(is_null(column_array(batch, column)?.as_ref())?),
        Predicate::And(parts) => fold_masks(
            parts.iter().map(|p| eval_predicate(batch, p)),
            and_kleene,
            rows,
            true,
        ),
        Predicate::Or(parts) => fold_masks(
            parts.iter().map(|p| eval_predicate(batch, p)),
            or_kleene,
            rows,
            false,
        ),
        Predicate::Not(inner) => Ok(not(&eval_predicate(batch, inner)?)?),
        Predicate::True => Ok(constant_bool(rows, true)),
    }
}

fn fold_masks(
    masks: impl IntoIterator<Item = StorageResult<BooleanArray>>,
    combine: fn(&BooleanArray, &BooleanArray) -> Result<BooleanArray, ArrowError>,
    rows: usize,
    empty_value: bool,
) -> StorageResult<BooleanArray> {
    let mut acc: Option<BooleanArray> = None;
    for mask in masks {
        let mask = mask?;
        acc = Some(match acc {
            Some(prev) => combine(&prev, &mask)?,
            None => mask,
        });
    }
    Ok(acc.unwrap_or_else(|| constant_bool(rows, empty_value)))
}

fn column_array<'a>(batch: &'a RecordBatch, name: &str) -> StorageResult<&'a ArrayRef> {
    batch
        .column_by_name(name)
        .ok_or_else(|| StorageError::Plan(format!("unknown column {name}")))
}

fn compare_column(
    batch: &RecordBatch,
    column: &str,
    op: CmpOp,
    value: &Literal,
) -> StorageResult<BooleanArray> {
    let array = column_array(batch, column)?;
    let scalar = value.to_arrow_scalar()?;
    apply_cmp(array, &scalar, op)
}

fn apply_cmp(lhs: &dyn Datum, rhs: &dyn Datum, op: CmpOp) -> StorageResult<BooleanArray> {
    Ok(match op {
        CmpOp::Eq => eq(lhs, rhs)?,
        CmpOp::Lt => lt(lhs, rhs)?,
        CmpOp::Le => lt_eq(lhs, rhs)?,
        CmpOp::Gt => gt(lhs, rhs)?,
        CmpOp::Ge => gt_eq(lhs, rhs)?,
    })
}

fn constant_bool(len: usize, value: bool) -> BooleanArray {
    BooleanArray::from(vec![value; len])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, Date32Array, Decimal128Array, Int32Array, Int64Array, StringViewArray,
        TimestampNanosecondArray,
    };
    use arrow::datatypes::{DataType, Field, Schema, TimeUnit};

    use super::*;
    use crate::runtime::StorageRuntime;
    use crate::scan::Projection;
    use crate::stream::scan;
    use crate::test_util::{int64_values, write_table};

    fn all_types_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("i32_col", DataType::Int32, true),
            Field::new("sym", DataType::Utf8View, true),
            Field::new("day", DataType::Date32, true),
            Field::new("price", DataType::Decimal128(10, 2), true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        ]));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int32Array::from(vec![Some(10), None, Some(30), Some(40)])),
            Arc::new(StringViewArray::from(vec![
                Some("AAPL"),
                Some("MSFT"),
                None,
                Some("GOOG"),
            ])),
            Arc::new(Date32Array::from(vec![
                Some(100),
                Some(200),
                Some(300),
                None,
            ])),
            Arc::new(
                Decimal128Array::from(vec![Some(1050), Some(2000), None, Some(-500)])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(TimestampNanosecondArray::from(vec![
                Some(-100),
                Some(0),
                Some(500),
                None,
            ])),
        ];
        RecordBatch::try_new(schema, cols).unwrap()
    }

    fn eval_ids(batch: &RecordBatch, predicate: Predicate) -> Vec<i64> {
        let coerced = predicate.coerce(&batch.schema()).unwrap();
        let out = filter_and_project(batch, Some(&coerced), &[0]).unwrap();
        int64_values(&[out])
    }

    #[test]
    fn comparisons_and_null_semantics_across_all_types() {
        let batch = all_types_batch();

        assert_eq!(
            eval_ids(&batch, Predicate::compare("i32_col", CmpOp::Gt, 10i64)),
            vec![3, 4]
        );
        assert_eq!(
            eval_ids(&batch, Predicate::compare("i32_col", CmpOp::Le, 30i64)),
            vec![1, 3]
        );
        assert_eq!(
            eval_ids(&batch, Predicate::compare("sym", CmpOp::Eq, "MSFT")),
            vec![2]
        );
        assert_eq!(
            eval_ids(
                &batch,
                Predicate::compare("day", CmpOp::Ge, Literal::Date32(200))
            ),
            vec![2, 3]
        );
        assert_eq!(
            eval_ids(
                &batch,
                Predicate::compare(
                    "price",
                    CmpOp::Lt,
                    Literal::Decimal128 {
                        value: 1500,
                        precision: 10,
                        scale: 2,
                    }
                )
            ),
            vec![1, 4]
        );
        assert_eq!(
            eval_ids(
                &batch,
                Predicate::compare("ts", CmpOp::Ge, Literal::TimestampNanos(0))
            ),
            vec![2, 3]
        );
    }

    #[test]
    fn kleene_combinators_in_is_null_and_not_match_vortex_row_for_row() {
        let batch = all_types_batch();
        let table = write_table(batch.schema(), vec![batch.columns().to_vec()]);
        let rt = Arc::new(StorageRuntime::new(1, 1).unwrap());

        let predicates = vec![
            Predicate::True,
            Predicate::IsNull {
                column: "i32_col".into(),
            },
            Predicate::Not(Box::new(Predicate::compare("i32_col", CmpOp::Eq, 10i64))),
            Predicate::In {
                column: "sym".into(),
                values: vec!["AAPL".into(), "GOOG".into()],
            },
            Predicate::In {
                column: "sym".into(),
                values: vec![],
            },
            Predicate::Or(vec![
                Predicate::compare("i32_col", CmpOp::Eq, 10i64),
                Predicate::compare("sym", CmpOp::Eq, "MSFT"),
            ]),
            Predicate::And(vec![
                Predicate::compare("i32_col", CmpOp::Ge, 10i64),
                Predicate::Not(Box::new(Predicate::IsNull {
                    column: "sym".into(),
                })),
            ]),
            Predicate::And(vec![]),
            Predicate::Or(vec![]),
        ];

        for pred in predicates {
            let mem_ids = eval_ids(&batch, pred.clone());
            let vortex_batches: Vec<_> =
                scan(&rt, &table.snapshot, &Projection::new(["id"]), &pred, None)
                    .unwrap()
                    .map(|b| b.unwrap())
                    .collect();
            let mut vortex_ids = int64_values(&vortex_batches);
            vortex_ids.sort();
            assert_eq!(mem_ids, vortex_ids, "mismatch for predicate: {pred}");
        }
    }

    #[test]
    fn filter_runs_before_projection_and_reorders_columns() {
        let batch = all_types_batch();
        let pred = Predicate::compare("i32_col", CmpOp::Eq, 40i64)
            .coerce(&batch.schema())
            .unwrap();
        // Project only ["sym", "id"] while filtering on non-projected "i32_col".
        let out = filter_and_project(&batch, Some(&pred), &[2, 0]).unwrap();
        assert_eq!(out.num_rows(), 1);
        assert_eq!(out.num_columns(), 2);
        assert_eq!(out.schema().field(0).name(), "sym");
        assert_eq!(out.schema().field(1).name(), "id");
        let id_col = out.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(id_col.value(0), 4);
    }
}
