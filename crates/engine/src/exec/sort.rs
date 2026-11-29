use std::fmt;

use arrow::array::{ArrayRef, UInt32Array};
use arrow::compute::{SortOptions, concat_batches, take_record_batch};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};

use crate::error::{EngineError, EngineResult};
use crate::exec::{Sink, SinkResult, eval};
use crate::expr::SortKey;

pub struct SortSink {
    keys: Vec<SortKey>,
    converter: RowConverter,
    schema: SchemaRef,
}

impl SortSink {
    #[cfg_attr(not(test), expect(dead_code, reason = "wired in physical planner"))]
    pub fn new(keys: Vec<SortKey>, schema: SchemaRef) -> EngineResult<Self> {
        if keys.is_empty() {
            return Err(EngineError::Execution(
                "sort requires at least one sort key".to_string(),
            ));
        }
        let converter = build_sort_converter(&keys, &schema)?;
        Ok(Self {
            keys,
            converter,
            schema,
        })
    }
}

impl Sink for SortSink {
    type Global = Vec<RecordBatch>;
    type Local = Vec<RecordBatch>;
    type Output = Vec<RecordBatch>;

    fn init_global(&self) -> Self::Global {
        Vec::new()
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    fn sink(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        if input.num_rows() > 0 {
            local.push(input);
        }
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        if global.is_empty() {
            *global = local;
        } else {
            global.extend(local);
        }
        Ok(())
    }

    fn finalize(&self, mut global: Self::Global) -> EngineResult<Self::Output> {
        if global.is_empty() {
            return Ok(vec![]);
        }
        let batch = if global.len() == 1 {
            global.pop().unwrap()
        } else {
            concat_batches(&self.schema, &global)?
        };
        let num_rows = u32::try_from(batch.num_rows())
            .map_err(|_| EngineError::Execution("too many rows to sort".to_string()))?;
        let key_arrays = eval_sort_keys(&self.keys, &batch)?;
        let rows = self.converter.convert_columns(&key_arrays)?;
        let mut indices: Vec<u32> = (0..num_rows).collect();
        indices.sort_unstable_by(|&a, &b| rows.row(a as usize).cmp(&rows.row(b as usize)));
        let sorted = take_record_batch(&batch, &UInt32Array::from(indices))?;
        Ok(vec![sorted])
    }
}

impl fmt::Display for SortSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SortSink: ")?;
        for (i, key) in self.keys.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{key}")?;
        }
        Ok(())
    }
}

fn build_sort_converter(keys: &[SortKey], schema: &Schema) -> EngineResult<RowConverter> {
    let sort_fields = keys
        .iter()
        .map(|key| {
            SortField::new_with_options(
                key.expr.data_type(schema),
                SortOptions {
                    descending: !key.ascending,
                    nulls_first: key.nulls_first,
                },
            )
        })
        .collect();
    Ok(RowConverter::new(sort_fields)?)
}

fn eval_sort_keys(keys: &[SortKey], batch: &RecordBatch) -> EngineResult<Vec<ArrayRef>> {
    keys.iter()
        .map(|key| eval::evaluate(&key.expr, batch)?.into_array(batch.num_rows()))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        Array, AsArray, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array,
        Int64Array, StringViewArray,
    };
    use arrow::datatypes::{
        DataType, Date32Type, Decimal128Type, Field, Float64Type, Int32Type, Int64Type, Schema,
    };

    use super::*;
    use crate::expr::{BinaryOp, Expr, ScalarValue};

    fn col(index: usize, name: &str) -> Expr {
        Expr::Column {
            index,
            name: name.into(),
        }
    }

    fn key(expr: Expr, ascending: bool, nulls_first: bool) -> SortKey {
        SortKey {
            expr,
            ascending,
            nulls_first,
        }
    }

    fn run_sort(sink: &SortSink, batches: Vec<RecordBatch>) -> Vec<RecordBatch> {
        let mut global = sink.init_global();
        let mut local = sink.init_local(&global);
        for batch in batches {
            assert!(matches!(
                sink.sink(&global, &mut local, batch).unwrap(),
                SinkResult::NeedMoreInput
            ));
        }
        sink.combine(&mut global, local).unwrap();
        sink.finalize(global).unwrap()
    }

    fn single_col_schema(name: &str, data_type: DataType) -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new(name, data_type, true)]))
    }

    #[test]
    fn sort_rejects_empty_keys() {
        let schema = single_col_schema("id", DataType::Int64);
        let err = SortSink::new(vec![], schema).err().unwrap();
        assert!(matches!(err, EngineError::Execution(_)));
    }

    #[test]
    fn sort_empty_input_and_zero_row_batches_return_empty() {
        let schema = single_col_schema("id", DataType::Int64);
        let sink = SortSink::new(vec![key(col(0, "id"), true, false)], schema.clone()).unwrap();

        assert!(run_sort(&sink, vec![]).is_empty());

        let empty_batch = RecordBatch::new_empty(schema);
        assert!(run_sort(&sink, vec![empty_batch.clone(), empty_batch]).is_empty());
    }

    #[test]
    fn sort_single_batch_and_multi_batch() {
        let schema = single_col_schema("id", DataType::Int64);
        let sink = SortSink::new(vec![key(col(0, "id"), true, false)], schema.clone()).unwrap();

        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![30, 10, 20]))],
        )
        .unwrap();
        let out = run_sort(&sink, vec![b1.clone()]);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[10, 20, 30]
        );

        let b2 = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![5, 25, 15]))])
            .unwrap();
        let out = run_sort(&sink, vec![b1, b2]);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[5, 10, 15, 20, 25, 30]
        );
    }

    #[test]
    fn sort_null_ordering_asc_and_desc() {
        let schema = single_col_schema("v", DataType::Int64);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![
                Some(2),
                None,
                Some(1),
                None,
                Some(3),
            ]))],
        )
        .unwrap();

        let asc = SortSink::new(vec![key(col(0, "v"), true, false)], schema.clone()).unwrap();
        let out = run_sort(&asc, vec![batch.clone()]);
        let col_asc: Vec<Option<i64>> = out[0]
            .column(0)
            .as_primitive::<Int64Type>()
            .iter()
            .collect();
        assert_eq!(col_asc, vec![Some(1), Some(2), Some(3), None, None]);

        let desc = SortSink::new(vec![key(col(0, "v"), false, true)], schema).unwrap();
        let out = run_sort(&desc, vec![batch]);
        let col_desc: Vec<Option<i64>> = out[0]
            .column(0)
            .as_primitive::<Int64Type>()
            .iter()
            .collect();
        assert_eq!(col_desc, vec![None, None, Some(3), Some(2), Some(1)]);
    }

    fn sort_single_col(array: ArrayRef) -> ArrayRef {
        let schema = single_col_schema("v", array.data_type().clone());
        let sink = SortSink::new(vec![key(col(0, "v"), true, false)], schema.clone()).unwrap();
        let batch = RecordBatch::try_new(schema, vec![array]).unwrap();
        run_sort(&sink, vec![batch])[0].column(0).clone()
    }

    #[test]
    fn sort_supports_all_types_including_float_nan_and_signed_zero() {
        let out = sort_single_col(Arc::new(Int32Array::from(vec![
            Some(3),
            None,
            Some(-1),
            Some(2),
        ])));
        assert_eq!(
            out.as_primitive::<Int32Type>().iter().collect::<Vec<_>>(),
            vec![Some(-1), Some(2), Some(3), None]
        );

        let out = sort_single_col(Arc::new(Float64Array::from(vec![
            Some(f64::NAN),
            Some(1.0),
            Some(-0.0),
            None,
            Some(0.0),
            Some(-2.5),
        ])));
        let arr = out.as_primitive::<Float64Type>();
        assert_eq!(arr.value(0), -2.5);
        assert_eq!(arr.value(1), 0.0);
        assert_eq!(arr.value(2), 0.0);
        assert_eq!(arr.value(3), 1.0);
        assert!(arr.value(4).is_nan());
        assert!(arr.is_null(5));

        let dec = Decimal128Array::from(vec![Some(350), None, Some(-100), Some(25)])
            .with_data_type(DataType::Decimal128(10, 2));
        let out = sort_single_col(Arc::new(dec));
        assert_eq!(
            out.as_primitive::<Decimal128Type>()
                .iter()
                .collect::<Vec<_>>(),
            vec![Some(-100), Some(25), Some(350), None]
        );

        let out = sort_single_col(Arc::new(Date32Array::from(vec![
            Some(200),
            Some(10),
            None,
            Some(50),
        ])));
        assert_eq!(
            out.as_primitive::<Date32Type>().iter().collect::<Vec<_>>(),
            vec![Some(10), Some(50), Some(200), None]
        );

        let out = sort_single_col(Arc::new(StringViewArray::from(vec![
            Some("cherry"),
            None,
            Some("apple"),
            Some("banana"),
        ])));
        assert_eq!(
            out.as_string_view().iter().collect::<Vec<_>>(),
            vec![Some("apple"), Some("banana"), Some("cherry"), None]
        );

        let out = sort_single_col(Arc::new(BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
            Some(true),
        ])));
        assert_eq!(
            out.as_boolean().iter().collect::<Vec<_>>(),
            vec![Some(false), Some(true), Some(true), None]
        );
    }

    #[test]
    fn sort_multi_key_tie_breaking() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("dept", DataType::Utf8View, true),
            Field::new("salary", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringViewArray::from(vec!["b", "a", "b", "a"])),
                Arc::new(Int64Array::from(vec![100, 200, 300, 50])),
            ],
        )
        .unwrap();
        let sink = SortSink::new(
            vec![
                key(col(0, "dept"), true, false),
                key(col(1, "salary"), false, true),
            ],
            schema,
        )
        .unwrap();
        let out = run_sort(&sink, vec![batch]);
        let depts: Vec<&str> = out[0]
            .column(0)
            .as_string_view()
            .iter()
            .map(Option::unwrap)
            .collect();
        let salaries = out[0].column(1).as_primitive::<Int64Type>().values();
        assert_eq!(depts, vec!["a", "a", "b", "b"]);
        assert_eq!(salaries, &[200, 50, 300, 100]);
    }

    #[test]
    fn sort_computed_and_scalar_key_expressions() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![10, 1, 5])),
                Arc::new(Int64Array::from(vec![1, 20, 2])),
            ],
        )
        .unwrap();

        // Computed key: a + b -> sums are 11, 21, 7 -> order: (5, 2), (10, 1), (1, 20)
        let sum_expr = Expr::Binary {
            left: Box::new(col(0, "a")),
            op: BinaryOp::Add,
            right: Box::new(col(1, "b")),
        };
        let sink = SortSink::new(vec![key(sum_expr, true, false)], schema.clone()).unwrap();
        let out = run_sort(&sink, vec![batch.clone()]);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[5, 10, 1]
        );

        // Scalar key: 1 + 1 (all tied, verifies scalar broadcasting doesn't error)
        let scalar_expr = Expr::Binary {
            left: Box::new(Expr::Literal(ScalarValue::Int64(1))),
            op: BinaryOp::Add,
            right: Box::new(Expr::Literal(ScalarValue::Int64(1))),
        };
        let sink = SortSink::new(vec![key(scalar_expr, true, false)], schema).unwrap();
        let out = run_sort(&sink, vec![batch]);
        assert_eq!(out[0].num_rows(), 3);
        let mut a_vals: Vec<i64> = out[0]
            .column(0)
            .as_primitive::<Int64Type>()
            .values()
            .to_vec();
        a_vals.sort();
        assert_eq!(a_vals, vec![1, 5, 10]);
    }

    #[test]
    fn sort_combines_multiple_locals() {
        let schema = single_col_schema("id", DataType::Int64);
        let sink = SortSink::new(vec![key(col(0, "id"), true, false)], schema.clone()).unwrap();

        let mut global = sink.init_global();

        let mut l1 = sink.init_local(&global);
        sink.sink(
            &global,
            &mut l1,
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![4, 1]))])
                .unwrap(),
        )
        .unwrap();

        let mut l2 = sink.init_local(&global);
        sink.sink(
            &global,
            &mut l2,
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![3, 2]))]).unwrap(),
        )
        .unwrap();

        sink.combine(&mut global, l1).unwrap();
        sink.combine(&mut global, l2).unwrap();
        let out = sink.finalize(global).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[1, 2, 3, 4]
        );
    }

    #[test]
    fn sort_display_formats_keys() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let sink = SortSink::new(
            vec![
                key(col(0, "id"), true, false),
                key(col(1, "name"), false, true),
            ],
            schema,
        )
        .unwrap();
        assert_eq!(
            sink.to_string(),
            "SortSink: #0 id ASC NULLS LAST, #1 name DESC NULLS FIRST"
        );
        assert_eq!(
            crate::exec::PhysicalSink::Sort(sink).to_string(),
            "SortSink: #0 id ASC NULLS LAST, #1 name DESC NULLS FIRST"
        );
    }
}
