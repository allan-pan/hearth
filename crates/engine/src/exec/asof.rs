//! ASOF JOIN execution: partitioned sorted build sink and parallel binary-search probe operator.

use std::fmt;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, UInt32Array, new_null_array};
use arrow::buffer::{NullBuffer, ScalarBuffer};
use arrow::compute::{concat_batches, filter, filter_record_batch, take};
use arrow::datatypes::{
    DataType, Date32Type, Int32Type, Int64Type, SchemaRef, TimestampNanosecondType, UInt32Type,
};
use arrow::record_batch::RecordBatch;

use crate::error::{EngineError, EngineResult};
use crate::exec::eval;
use crate::exec::hash_table::{self, GroupConverter, GroupTable};
use crate::exec::{ExecContext, OperatorResult, Sink, SinkResult, SlotId, SlotValue};
use crate::expr::Expr;
use crate::logical::{AsofJoinType, AsofMatchOp, asof_join_schema};
use crate::types::{is_asof_match_type, is_timestamp_nanos};

#[cfg(test)]
mod tests;

pub struct AsofIndex {
    right_batch: RecordBatch,
    ts_type: DataType,
    key_types: Vec<DataType>,
    table: Option<GroupTable>,
    partitions: Vec<Partition>,
}

#[derive(Default)]
struct Partition {
    timestamps: Vec<i64>,
    row_indices: Vec<u32>,
}

impl Partition {
    fn push(&mut self, ts: i64, row_index: u32) {
        self.timestamps.push(ts);
        self.row_indices.push(row_index);
    }

    fn sort(&mut self, scratch: &mut Vec<(i64, u32)>) {
        if self.timestamps.is_sorted() {
            return;
        }
        scratch.clear();
        scratch.extend(
            self.timestamps
                .iter()
                .copied()
                .zip(self.row_indices.iter().copied()),
        );
        scratch.sort_by_key(|&(ts, _)| ts);
        for (i, &(ts, idx)) in scratch.iter().enumerate() {
            self.timestamps[i] = ts;
            self.row_indices[i] = idx;
        }
    }

    fn find(&self, probe_ts: i64, op: AsofMatchOp) -> Option<u32> {
        match op {
            AsofMatchOp::GtEq => {
                let p = self.timestamps.partition_point(|&t| t <= probe_ts);
                p.checked_sub(1).map(|i| self.row_indices[i])
            }
            AsofMatchOp::Gt => {
                let p = self.timestamps.partition_point(|&t| t < probe_ts);
                p.checked_sub(1).map(|i| self.row_indices[i])
            }
            AsofMatchOp::LtEq => {
                let p = self.timestamps.partition_point(|&t| t < probe_ts);
                self.row_indices.get(p).copied()
            }
            AsofMatchOp::Lt => {
                let p = self.timestamps.partition_point(|&t| t <= probe_ts);
                self.row_indices.get(p).copied()
            }
        }
    }
}

pub(crate) fn validate_asof_types(
    left_ts: &DataType,
    right_ts: &DataType,
    left_keys: &[DataType],
    right_keys: &[DataType],
) -> EngineResult<()> {
    if left_ts != right_ts {
        return Err(EngineError::Execution(format!(
            "ASOF left timestamp type {left_ts} does not match right timestamp type {right_ts}"
        )));
    }
    if left_keys != right_keys {
        return Err(EngineError::Execution(format!(
            "ASOF left key types {left_keys:?} do not match right key types {right_keys:?}"
        )));
    }
    Ok(())
}

impl AsofIndex {
    fn is_empty(&self) -> bool {
        self.partitions.is_empty()
    }

    fn validate_probe(
        &self,
        ts_type: &DataType,
        key_types: &[DataType],
        left_schema: &SchemaRef,
        join_type: AsofJoinType,
        output_schema: &SchemaRef,
    ) -> EngineResult<()> {
        validate_asof_types(ts_type, &self.ts_type, key_types, &self.key_types)?;
        let expected_output = asof_join_schema(left_schema, &self.right_batch.schema(), join_type);
        if expected_output != *output_schema {
            return Err(EngineError::Execution(
                "ASOF probe output schema does not match joined input schemas".to_string(),
            ));
        }
        Ok(())
    }

    fn probe_batch(
        &self,
        probe_batch: &RecordBatch,
        left_ts: &Expr,
        left_keys: &[Expr],
        match_op: AsofMatchOp,
    ) -> EngineResult<UInt32Array> {
        let num_rows = probe_batch.num_rows();
        let side = eval_asof_side(probe_batch, left_ts, left_keys)?;

        let matches: UInt32Array = match &self.table {
            None => (0..num_rows)
                .map(|i| {
                    if side.valid.as_ref().is_some_and(|nb| nb.is_null(i)) {
                        return None;
                    }
                    self.partitions[0].find(side.timestamps.value(i), match_op)
                })
                .collect(),
            Some(table) => {
                let rows = table.convert_columns(&side.key_arrays)?;
                (0..num_rows)
                    .map(|i| {
                        if side.valid.as_ref().is_some_and(|nb| nb.is_null(i)) {
                            return None;
                        }
                        let part_id = table.get(rows.row(i))? as usize;
                        self.partitions[part_id].find(side.timestamps.value(i), match_op)
                    })
                    .collect()
            }
        };
        Ok(matches)
    }
}

pub struct AsofBuildSink {
    right_schema: SchemaRef,
    right_ts: Expr,
    ts_type: DataType,
    right_keys: Vec<Expr>,
    key_types: Vec<DataType>,
    converter: Option<GroupConverter>,
}

impl AsofBuildSink {
    pub fn new(
        right_schema: SchemaRef,
        right_ts: Expr,
        right_keys: Vec<Expr>,
    ) -> EngineResult<Self> {
        let ts_type = right_ts.data_type(&right_schema);
        if !is_asof_match_type(&ts_type) {
            return Err(EngineError::Execution(format!(
                "unsupported ASOF timestamp type {ts_type}"
            )));
        }
        let key_types: Vec<DataType> = right_keys
            .iter()
            .map(|expr| expr.data_type(&right_schema))
            .collect();
        let converter = if key_types.is_empty() {
            None
        } else {
            Some(hash_table::build_converter(&key_types)?)
        };
        Ok(Self {
            right_schema,
            right_ts,
            ts_type,
            right_keys,
            key_types,
            converter,
        })
    }

    fn empty_index(&self) -> Arc<AsofIndex> {
        Arc::new(AsofIndex {
            right_batch: RecordBatch::new_empty(self.right_schema.clone()),
            ts_type: self.ts_type.clone(),
            key_types: self.key_types.clone(),
            table: None,
            partitions: Vec::new(),
        })
    }
}

impl Sink for AsofBuildSink {
    type Global = Vec<RecordBatch>;
    type Local = Vec<RecordBatch>;
    type Output = Arc<AsofIndex>;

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
        let right_batch = match global.len() {
            0 => return Ok(self.empty_index()),
            1 => global.pop().unwrap(),
            _ => concat_batches(&self.right_schema, &global)?,
        };
        let num_rows = right_batch.num_rows();
        if u32::try_from(num_rows).is_err() {
            return Err(EngineError::Execution(
                "ASOF JOIN right side exceeds u32::MAX rows".to_string(),
            ));
        }

        let side = eval_asof_side(&right_batch, &self.right_ts, &self.right_keys)?;

        let mut table = self
            .converter
            .as_ref()
            .map(|c| GroupTable::with_converter(Arc::clone(c)));
        let rows = table
            .as_ref()
            .map(|t| t.convert_columns(&side.key_arrays))
            .transpose()?;

        let mut partitions: Vec<Partition> = Vec::new();
        for i in 0..num_rows {
            if side.valid.as_ref().is_some_and(|nb| nb.is_null(i)) {
                continue;
            }
            let part_id = match (&mut table, &rows) {
                (Some(t), Some(rows)) => t.insert_or_get(rows.row(i)) as usize,
                _ => 0,
            };
            if part_id == partitions.len() {
                partitions.push(Partition::default());
            }
            partitions[part_id].push(side.timestamps.value(i), i as u32);
        }
        if partitions.is_empty() {
            return Ok(self.empty_index());
        }

        let mut scratch = Vec::new();
        for partition in &mut partitions {
            partition.sort(&mut scratch);
        }

        Ok(Arc::new(AsofIndex {
            right_batch,
            ts_type: self.ts_type.clone(),
            key_types: self.key_types.clone(),
            table,
            partitions,
        }))
    }
}

impl fmt::Display for AsofBuildSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AsofBuildSink: ts={}, keys=[", self.right_ts)?;
        for (i, key) in self.right_keys.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{key}")?;
        }
        write!(f, "]")
    }
}

pub struct AsofProbeOp {
    pub build_slot: SlotId,
    join_type: AsofJoinType,
    match_op: AsofMatchOp,
    left_ts: Expr,
    left_keys: Vec<Expr>,
    ts_type: DataType,
    key_types: Vec<DataType>,
    left_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl AsofProbeOp {
    pub fn new(
        build_slot: SlotId,
        join_type: AsofJoinType,
        match_op: AsofMatchOp,
        left_ts: Expr,
        left_keys: Vec<Expr>,
        left_schema: SchemaRef,
        output_schema: SchemaRef,
    ) -> EngineResult<Self> {
        let ts_type = left_ts.data_type(&left_schema);
        if !is_asof_match_type(&ts_type) {
            return Err(EngineError::Execution(format!(
                "unsupported ASOF timestamp type {ts_type}"
            )));
        }
        let key_types = left_keys
            .iter()
            .map(|expr| expr.data_type(&left_schema))
            .collect();
        Ok(Self {
            build_slot,
            join_type,
            match_op,
            left_ts,
            left_keys,
            ts_type,
            key_types,
            left_schema,
            output_schema,
        })
    }

    pub fn validate_against_build(&self, build: &AsofBuildSink) -> EngineResult<()> {
        validate_asof_types(
            &self.ts_type,
            &build.ts_type,
            &self.key_types,
            &build.key_types,
        )
    }

    pub fn init_global(&self, slots: &[SlotValue]) -> EngineResult<Arc<AsofIndex>> {
        let index = self.build_slot.get(slots)?.as_asof_index()?;
        index.validate_probe(
            &self.ts_type,
            &self.key_types,
            &self.left_schema,
            self.join_type,
            &self.output_schema,
        )?;
        Ok(Arc::clone(index))
    }

    pub fn execute(
        &self,
        index: &AsofIndex,
        probe_batch: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        let num_rows = probe_batch.num_rows();
        if num_rows == 0 {
            return Ok(OperatorResult::NeedMoreInput(None));
        }

        if index.is_empty() {
            return match self.join_type {
                AsofJoinType::Inner => Ok(OperatorResult::NeedMoreInput(None)),
                AsofJoinType::Left => {
                    let right_schema = index.right_batch.schema();
                    let mut columns =
                        Vec::with_capacity(probe_batch.num_columns() + right_schema.fields().len());
                    columns.extend(probe_batch.columns().iter().cloned());
                    for field in right_schema.fields() {
                        columns.push(new_null_array(field.data_type(), num_rows));
                    }
                    let out = RecordBatch::try_new(self.output_schema.clone(), columns)?;
                    Ok(OperatorResult::NeedMoreInput(Some(out)))
                }
            };
        }

        let right_indices =
            index.probe_batch(probe_batch, &self.left_ts, &self.left_keys, self.match_op)?;
        let (left_batch, right_indices) = match self.join_type {
            AsofJoinType::Left => (probe_batch.clone(), right_indices),
            AsofJoinType::Inner => {
                let nulls = right_indices.null_count();
                if nulls == num_rows {
                    return Ok(OperatorResult::NeedMoreInput(None));
                }
                if nulls == 0 {
                    (probe_batch.clone(), right_indices)
                } else {
                    let mask = BooleanArray::new(
                        right_indices
                            .nulls()
                            .expect("null_count > 0 implies NullBuffer")
                            .inner()
                            .clone(),
                        None,
                    );
                    let left = filter_record_batch(probe_batch, &mask)?;
                    let filtered = filter(&right_indices, &mask)?;
                    let right = filtered.as_primitive::<UInt32Type>().clone();
                    (left, right)
                }
            }
        };

        let mut columns =
            Vec::with_capacity(left_batch.num_columns() + index.right_batch.num_columns());
        columns.extend(left_batch.columns().iter().cloned());
        for col in index.right_batch.columns() {
            columns.push(take(col.as_ref(), &right_indices, None)?);
        }
        let out = RecordBatch::try_new(self.output_schema.clone(), columns)?;
        Ok(OperatorResult::NeedMoreInput(Some(out)))
    }
}

impl fmt::Display for AsofProbeOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AsofProbe: {}, build={}, ts={}, op={}, keys=[",
            self.join_type, self.build_slot, self.left_ts, self.match_op
        )?;
        for (i, key) in self.left_keys.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{key}")?;
        }
        write!(f, "]")
    }
}

pub(crate) enum TimestampsBuffer {
    I64(ScalarBuffer<i64>),
    I32(ScalarBuffer<i32>),
}

impl TimestampsBuffer {
    pub(crate) fn from_array(array: &dyn Array) -> EngineResult<Self> {
        match array.data_type() {
            dt if is_timestamp_nanos(dt) => Ok(Self::I64(
                array
                    .as_primitive::<TimestampNanosecondType>()
                    .values()
                    .clone(),
            )),
            DataType::Int64 => Ok(Self::I64(
                array.as_primitive::<Int64Type>().values().clone(),
            )),
            DataType::Int32 => Ok(Self::I32(
                array.as_primitive::<Int32Type>().values().clone(),
            )),
            DataType::Date32 => Ok(Self::I32(
                array.as_primitive::<Date32Type>().values().clone(),
            )),
            other => Err(EngineError::Execution(format!(
                "unsupported ASOF timestamp type {other}"
            ))),
        }
    }

    pub(crate) fn value(&self, index: usize) -> i64 {
        match self {
            Self::I64(s) => s[index],
            Self::I32(s) => i64::from(s[index]),
        }
    }
}

pub(crate) struct EvaluatedAsofSide {
    pub(crate) timestamps: TimestampsBuffer,
    pub(crate) key_arrays: Vec<ArrayRef>,
    pub(crate) valid: Option<NullBuffer>,
}

pub(crate) fn eval_asof_side(
    batch: &RecordBatch,
    ts_expr: &Expr,
    key_exprs: &[Expr],
) -> EngineResult<EvaluatedAsofSide> {
    let num_rows = batch.num_rows();
    let ts_array = eval::evaluate(ts_expr, batch)?.into_array(num_rows)?;
    let timestamps = TimestampsBuffer::from_array(ts_array.as_ref())?;
    let key_arrays: Vec<ArrayRef> = key_exprs
        .iter()
        .map(|expr| eval::evaluate(expr, batch)?.into_array(num_rows))
        .collect::<EngineResult<_>>()?;
    let valid = NullBuffer::union_many(
        std::iter::once(ts_array.nulls()).chain(key_arrays.iter().map(|a| a.nulls())),
    );
    Ok(EvaluatedAsofSide {
        timestamps,
        key_arrays,
        valid,
    })
}
