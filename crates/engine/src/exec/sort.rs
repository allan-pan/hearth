use std::collections::BinaryHeap;
use std::fmt;

use arrow::array::{ArrayRef, UInt32Array};
use arrow::compute::{SortOptions, concat_batches, interleave_record_batch, take_record_batch};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use arrow::row::{OwnedRow, RowConverter, Rows, SortField};

use crate::error::{EngineError, EngineResult};
use crate::exec::{DEFAULT_BATCH_SIZE, ExecContext, Sink, SinkResult, eval};
use crate::expr::SortKey;

pub struct SortSink {
    keys: Vec<SortKey>,
    converter: RowConverter,
    schema: SchemaRef,
}

impl SortSink {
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

    fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<Self::Global> {
        Ok(Vec::new())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    async fn sink(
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

    async fn finalize(
        &self,
        mut global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
        if global.is_empty() {
            return Ok(Vec::new());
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
        fmt_keys(f, &self.keys)
    }
}

pub struct TopNSink {
    keys: Vec<SortKey>,
    converter: RowConverter,
    skip: usize,
    fetch: usize,
    limit: usize,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct TopNEntry {
    key: OwnedRow,
    batch_idx: usize,
    row_idx: usize,
}

#[derive(Default)]
pub struct TopNState {
    batches: Vec<RecordBatch>,
    buffered_rows: usize,
    heap: BinaryHeap<TopNEntry>,
}

impl TopNSink {
    pub fn new(
        keys: Vec<SortKey>,
        skip: usize,
        fetch: usize,
        schema: SchemaRef,
    ) -> EngineResult<Self> {
        if keys.is_empty() || fetch == 0 {
            return Err(EngineError::Execution(
                "top-n requires at least one sort key and a non-zero fetch count".to_string(),
            ));
        }
        let limit = skip.checked_add(fetch).ok_or_else(|| {
            EngineError::Execution("top-n skip + fetch overflows usize".to_string())
        })?;
        let converter = build_sort_converter(&keys, &schema)?;
        Ok(Self {
            keys,
            converter,
            skip,
            fetch,
            limit,
        })
    }
}

impl Sink for TopNSink {
    type Global = TopNState;
    type Local = TopNState;
    type Output = Vec<RecordBatch>;

    fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<TopNState> {
        Ok(TopNState::default())
    }

    fn init_local(&self, _global: &Self::Global) -> TopNState {
        TopNState::default()
    }

    async fn sink(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        if input.num_rows() == 0 {
            return Ok(SinkResult::NeedMoreInput);
        }
        let key_arrays = eval_sort_keys(&self.keys, &input)?;
        let rows = self.converter.convert_columns(&key_arrays)?;
        local.push_batch(input, &rows, self.limit)?;
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        global.merge(local, self.limit)
    }

    async fn finalize(
        &self,
        global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
        global.into_sorted_batches(self.skip)
    }
}

fn compaction_threshold(k: usize) -> usize {
    k.saturating_mul(4).max(DEFAULT_BATCH_SIZE * 2)
}

impl fmt::Display for TopNSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TopNSink: skip {}, fetch {}, by [",
            self.skip, self.fetch
        )?;
        fmt_keys(f, &self.keys)?;
        write!(f, "]")
    }
}

impl TopNState {
    fn push_entry(&mut self, entry: TopNEntry, limit: usize) {
        if self.heap.len() < limit {
            self.heap.push(entry);
        } else if let Some(mut top) = self.heap.peek_mut()
            && entry.key < top.key
        {
            *top = entry;
        }
    }

    fn push_batch(&mut self, input: RecordBatch, rows: &Rows, limit: usize) -> EngineResult<()> {
        let batch_idx = self.batches.len();
        let mut kept_any = false;

        for (row_idx, row) in rows.iter().enumerate() {
            if self.heap.len() < limit {
                self.heap.push(TopNEntry {
                    key: row.owned(),
                    batch_idx,
                    row_idx,
                });
                kept_any = true;
            } else if let Some(mut top) = self.heap.peek_mut()
                && row.as_ref() < top.key.as_ref()
            {
                *top = TopNEntry {
                    key: row.owned(),
                    batch_idx,
                    row_idx,
                };
                kept_any = true;
            }
        }

        if kept_any {
            self.buffered_rows += input.num_rows();
            self.batches.push(input);
            self.compact(limit)?;
        }
        Ok(())
    }

    fn merge(&mut self, other: Self, limit: usize) -> EngineResult<()> {
        if other.heap.is_empty() {
            return Ok(());
        }
        if self.heap.is_empty() {
            *self = other;
            return Ok(());
        }

        let winners: Vec<TopNEntry> = if self.heap.len() < limit {
            other.heap.into_vec()
        } else {
            let worst = &self.heap.peek().expect("non-empty heap").key;
            other
                .heap
                .into_vec()
                .into_iter()
                .filter(|entry| entry.key < *worst)
                .collect()
        };
        if winners.is_empty() {
            return Ok(());
        }

        let batch = materialize_batches(&other.batches, &winners)?;
        let batch_idx = self.batches.len();
        self.buffered_rows += batch.num_rows();
        self.batches.push(batch);

        for (row_idx, mut entry) in winners.into_iter().enumerate() {
            entry.batch_idx = batch_idx;
            entry.row_idx = row_idx;
            self.push_entry(entry, limit);
        }
        self.compact(limit)
    }

    fn into_sorted_batches(self, skip: usize) -> EngineResult<Vec<RecordBatch>> {
        if self.heap.len() <= skip {
            return Ok(Vec::new());
        }
        let sorted = self.heap.into_sorted_vec();
        Ok(vec![materialize_batches(&self.batches, &sorted[skip..])?])
    }

    fn compact(&mut self, limit: usize) -> EngineResult<()> {
        if self.buffered_rows <= compaction_threshold(limit) {
            return Ok(());
        }
        if self.heap.is_empty() {
            self.batches.clear();
            self.buffered_rows = 0;
            return Ok(());
        }
        let mut entries = std::mem::take(&mut self.heap).into_vec();
        let compacted = match materialize_batches(&self.batches, &entries) {
            Ok(batch) => batch,
            Err(err) => {
                self.heap = BinaryHeap::from(entries);
                return Err(err);
            }
        };
        self.buffered_rows = compacted.num_rows();
        self.batches = vec![compacted];
        for (row_idx, entry) in entries.iter_mut().enumerate() {
            entry.batch_idx = 0;
            entry.row_idx = row_idx;
        }
        self.heap = BinaryHeap::from(entries);
        Ok(())
    }
}

fn materialize_batches(
    batches: &[RecordBatch],
    entries: &[TopNEntry],
) -> EngineResult<RecordBatch> {
    let batch_refs: Vec<&RecordBatch> = batches.iter().collect();
    let indices: Vec<(usize, usize)> = entries
        .iter()
        .map(|entry| (entry.batch_idx, entry.row_idx))
        .collect();
    Ok(interleave_record_batch(&batch_refs, &indices)?)
}

fn fmt_keys(f: &mut fmt::Formatter<'_>, keys: &[SortKey]) -> fmt::Result {
    for (i, key) in keys.iter().enumerate() {
        if i > 0 {
            write!(f, ", ")?;
        }
        write!(f, "{key}")?;
    }
    Ok(())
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

    fn run_sink<S: Sink<Output = Vec<RecordBatch>>>(
        sink: &S,
        batches: Vec<RecordBatch>,
    ) -> Vec<RecordBatch> {
        let ctx = crate::exec::test_context();
        ctx.runtime.handle().block_on(async {
            let mut global = sink.init_global(&ctx, 1).unwrap();
            let mut local = sink.init_local(&global);
            for batch in batches {
                assert!(matches!(
                    sink.sink(&global, &mut local, batch).await.unwrap(),
                    SinkResult::NeedMoreInput
                ));
            }
            sink.combine(&mut global, local).unwrap();
            sink.finalize(global, &ctx, 1).await.unwrap()
        })
    }

    fn single_col_schema(name: &str, data_type: DataType) -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new(name, data_type, true)]))
    }

    #[test]
    fn sort_rejects_empty_keys() {
        let schema = single_col_schema("id", DataType::Int64);
        let err = SortSink::new(Vec::new(), schema).err().unwrap();
        assert!(matches!(err, EngineError::Execution(_)));
    }

    #[test]
    fn sort_empty_input_and_zero_row_batches_return_empty() {
        let schema = single_col_schema("id", DataType::Int64);
        let sink = SortSink::new(vec![key(col(0, "id"), true, false)], schema.clone()).unwrap();

        assert!(run_sink(&sink, Vec::new()).is_empty());

        let empty_batch = RecordBatch::new_empty(schema);
        assert!(run_sink(&sink, vec![empty_batch.clone(), empty_batch]).is_empty());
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
        let out = run_sink(&sink, vec![b1.clone()]);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[10, 20, 30]
        );

        let b2 = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![5, 25, 15]))])
            .unwrap();
        let out = run_sink(&sink, vec![b1, b2]);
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
        let out = run_sink(&asc, vec![batch.clone()]);
        let col_asc: Vec<Option<i64>> = out[0]
            .column(0)
            .as_primitive::<Int64Type>()
            .iter()
            .collect();
        assert_eq!(col_asc, vec![Some(1), Some(2), Some(3), None, None]);

        let desc = SortSink::new(vec![key(col(0, "v"), false, true)], schema).unwrap();
        let out = run_sink(&desc, vec![batch]);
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
        run_sink(&sink, vec![batch])[0].column(0).clone()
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
        let out = run_sink(&sink, vec![batch]);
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
        let out = run_sink(&sink, vec![batch.clone()]);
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
        let out = run_sink(&sink, vec![batch]);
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

        let ctx = crate::exec::test_context();
        let out = ctx.runtime.handle().block_on(async {
            let mut global = sink.init_global(&ctx, 1).unwrap();

            let mut l1 = sink.init_local(&global);
            sink.sink(
                &global,
                &mut l1,
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![4, 1]))])
                    .unwrap(),
            )
            .await
            .unwrap();

            let mut l2 = sink.init_local(&global);
            sink.sink(
                &global,
                &mut l2,
                RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![3, 2]))]).unwrap(),
            )
            .await
            .unwrap();

            sink.combine(&mut global, l1).unwrap();
            sink.combine(&mut global, l2).unwrap();
            sink.finalize(global, &ctx, 1).await.unwrap()
        });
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

    #[test]
    fn top_n_rejects_invalid_constructor_args() {
        let schema = single_col_schema("id", DataType::Int64);
        assert!(matches!(
            TopNSink::new(Vec::new(), 0, 5, schema.clone())
                .err()
                .unwrap(),
            EngineError::Execution(_)
        ));
        assert!(matches!(
            TopNSink::new(vec![key(col(0, "id"), true, false)], 0, 0, schema.clone())
                .err()
                .unwrap(),
            EngineError::Execution(_)
        ));
        assert!(matches!(
            TopNSink::new(vec![key(col(0, "id"), true, false)], usize::MAX, 1, schema)
                .err()
                .unwrap(),
            EngineError::Execution(_)
        ));
    }

    #[test]
    fn top_n_skip_zero_skip_nonzero_and_empty_cases() {
        let schema = single_col_schema("id", DataType::Int64);
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![50, 10, 40]))],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![20, 60, 30]))],
        )
        .unwrap();

        // skip = 0, fetch = 3
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 0, 3, schema.clone()).unwrap();
        let out = run_sink(&sink, vec![b1.clone(), b2.clone()]);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[10, 20, 30]
        );

        // skip = 2, fetch = 3
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 2, 3, schema.clone()).unwrap();
        let out = run_sink(&sink, vec![b1.clone(), b2.clone()]);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[30, 40, 50]
        );

        // skip >= total_rows -> empty
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 6, 5, schema.clone()).unwrap();
        assert!(run_sink(&sink, vec![b1.clone(), b2.clone()]).is_empty());

        // empty input and 0-row batches -> empty
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 0, 5, schema.clone()).unwrap();
        assert!(run_sink(&sink, Vec::new()).is_empty());
        assert!(run_sink(&sink, vec![RecordBatch::new_empty(schema.clone())]).is_empty());

        // large k on tiny input -> returns all rows without huge preallocation
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 0, 1_000_000, schema).unwrap();
        let out = run_sink(&sink, vec![b1]);
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[10, 40, 50]
        );
    }

    #[test]
    fn top_n_drops_losing_batches_without_retaining_them() {
        let schema = single_col_schema("id", DataType::Int64);
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 0, 2, schema.clone()).unwrap();
        let ctx = crate::exec::test_context();
        let global = sink.init_global(&ctx, 1).unwrap();
        let mut local = sink.init_local(&global);

        let winners = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let losers = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from(vec![100, 200, 300]))],
        )
        .unwrap();

        ctx.runtime.handle().block_on(async {
            sink.sink(&global, &mut local, winners).await.unwrap();
            assert_eq!(local.batches.len(), 1);
            sink.sink(&global, &mut local, losers).await.unwrap();
            assert_eq!(local.batches.len(), 1);
            assert_eq!(local.buffered_rows, 3);
        });
    }

    #[test]
    fn top_n_compacts_reverse_sorted_batches() {
        let schema = single_col_schema("id", DataType::Int64);
        let k = 4;
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 0, k, schema.clone()).unwrap();
        let ctx = crate::exec::test_context();
        let mut global = sink.init_global(&ctx, 1).unwrap();
        let mut local = sink.init_local(&global);

        // Push 20 reverse-sorted batches of 1,000 rows each (20,000 > DEFAULT_BATCH_SIZE * 2).
        // Every batch beats the previous top-4, forcing compaction.
        let batch_rows = 1_000i64;
        let num_batches = 20i64;
        let out = ctx.runtime.handle().block_on(async {
            for b in (0..num_batches).rev() {
                let start = b * batch_rows;
                let vals: Vec<i64> = (start..start + batch_rows).rev().collect();
                let batch =
                    RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vals))])
                        .unwrap();
                sink.sink(&global, &mut local, batch).await.unwrap();
                assert!(local.buffered_rows <= compaction_threshold(k));
            }
            assert!(local.batches.len() < num_batches as usize);

            sink.combine(&mut global, local).unwrap();
            sink.finalize(global, &ctx, 1).await.unwrap()
        });
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[0, 1, 2, 3]
        );
    }

    #[test]
    fn top_n_combines_multiple_locals_with_batch_remapping() {
        let schema = single_col_schema("id", DataType::Int64);
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 1, 3, schema.clone()).unwrap();

        let ctx = crate::exec::test_context();
        let mut global = sink.init_global(&ctx, 1).unwrap();

        let out = ctx.runtime.handle().block_on(async {
            let mut l1 = sink.init_local(&global);
            sink.sink(
                &global,
                &mut l1,
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int64Array::from(vec![20, 5]))],
                )
                .unwrap(),
            )
            .await
            .unwrap();
            sink.sink(
                &global,
                &mut l1,
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int64Array::from(vec![2, 30]))],
                )
                .unwrap(),
            )
            .await
            .unwrap();

            let mut l2 = sink.init_local(&global);
            sink.sink(
                &global,
                &mut l2,
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int64Array::from(vec![15, 1]))],
                )
                .unwrap(),
            )
            .await
            .unwrap();
            sink.sink(
                &global,
                &mut l2,
                RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![4, 3]))]).unwrap(),
            )
            .await
            .unwrap();

            // Empty local combine is a no-op
            let empty_local = sink.init_local(&global);
            sink.combine(&mut global, empty_local).unwrap();
            assert!(global.heap.is_empty());

            sink.combine(&mut global, l1).unwrap();
            sink.combine(&mut global, l2).unwrap();
            sink.finalize(global, &ctx, 1).await.unwrap()
        });
        // Global top-4 are [1, 2, 3, 4]; skip 1 -> [2, 3, 4]
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().values(),
            &[2, 3, 4]
        );
    }

    #[test]
    fn top_n_multi_key_and_null_ordering() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("dept", DataType::Utf8View, true),
            Field::new("salary", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringViewArray::from(vec![
                    Some("b"),
                    None,
                    Some("a"),
                    Some("a"),
                    Some("b"),
                ])),
                Arc::new(Int64Array::from(vec![
                    Some(100),
                    Some(500),
                    Some(50),
                    None,
                    Some(300),
                ])),
            ],
        )
        .unwrap();

        // dept ASC NULLS LAST, salary DESC NULLS FIRST ->
        // ("a", NULL), ("a", 50), ("b", 300), ("b", 100), (NULL, 500)
        let sink = TopNSink::new(
            vec![
                key(col(0, "dept"), true, false),
                key(col(1, "salary"), false, true),
            ],
            0,
            3,
            schema,
        )
        .unwrap();
        let out = run_sink(&sink, vec![batch]);
        let depts: Vec<Option<&str>> = out[0].column(0).as_string_view().iter().collect();
        let salaries: Vec<Option<i64>> = out[0]
            .column(1)
            .as_primitive::<Int64Type>()
            .iter()
            .collect();
        assert_eq!(depts, vec![Some("a"), Some("a"), Some("b")]);
        assert_eq!(salaries, vec![None, Some(50), Some(300)]);
    }

    #[test]
    fn top_n_slot_source_slices_output_and_display() {
        use crate::exec::{PhysicalSink, SlotId, SlotSource, SlotValue, Source};

        let schema = single_col_schema("id", DataType::Int64);
        let sink =
            TopNSink::new(vec![key(col(0, "id"), true, false)], 0, 5, schema.clone()).unwrap();
        assert_eq!(
            sink.to_string(),
            "TopNSink: skip 0, fetch 5, by [#0 id ASC NULLS LAST]"
        );

        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from(vec![7, 3, 5, 1, 6, 2, 4]))],
        )
        .unwrap();
        let out = run_sink(&sink, vec![batch]);
        assert_eq!(
            PhysicalSink::TopN(sink).to_string(),
            "TopNSink: skip 0, fetch 5, by [#0 id ASC NULLS LAST]"
        );

        let slots = vec![SlotValue::Batches(out)];
        let source = SlotSource::new(SlotId(0)).with_batch_size(2);
        let rt = Arc::new(storage::runtime::StorageRuntime::new(1).unwrap());
        let ctx = ExecContext::new(rt.clone());
        let (sizes, vals) = rt.handle().block_on(async {
            let global = source.init_global(&slots, &ctx, 1).await.unwrap();
            let mut sizes = Vec::new();
            let mut vals = Vec::new();
            while let Some(chunk) = source.next(&global, &mut ()).await.unwrap() {
                sizes.push(chunk.num_rows());
                vals.extend_from_slice(chunk.column(0).as_primitive::<Int64Type>().values());
            }
            (sizes, vals)
        });
        assert_eq!(sizes, vec![2, 2, 1]);
        assert_eq!(vals, vec![1, 2, 3, 4, 5]);
    }
}
