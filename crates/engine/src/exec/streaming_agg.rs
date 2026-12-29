//! Streaming group-by aggregation over pre-ordered input streams.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use arrow::row::Rows;

use crate::error::{EngineError, EngineResult};
use crate::exec::aggregate::accumulator::Accumulator;
use crate::exec::aggregate::{eval_agg_arg, fmt_list};
use crate::exec::eval::{self, ColumnarValue};
use crate::exec::hash_table::{self, GroupConverter, GroupTable};
use crate::exec::{DEFAULT_BATCH_SIZE, ExecContext, Sink, SinkResult};
use crate::expr::{AggExpr, Expr};

#[cfg(test)]
#[path = "streaming_agg_tests.rs"]
mod tests;

/// Streaming grouping strategy selected by the physical planner based on input sort order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamingAggMode {
    /// Input is already ordered by all `group_by` expressions (in any permutation).
    FullKey,
    /// Input is ordered by the `group_by` expressions at `prefix_positions` (a non-empty strict
    /// subset of `0..group_by.len()`); remaining `group_by` columns are hashed within each prefix.
    PrefixHash { prefix_positions: Vec<usize> },
}

struct PrefixConfig {
    positions: Vec<usize>,
    converter: GroupConverter,
}

/// Streaming group-by sink that emits completed groups as input keys advance.
///
/// Relies on the upstream source yielding rows ordered by all `group_by` keys (`FullKey`) or by
/// `prefix_positions` (`PrefixHash`), and on `drive_async` combining worker locals in `0..workers`
/// order so key-range partitioned workers never split a group and preserve global output order.
pub struct StreamingAggregateSink {
    group_by: Vec<Expr>,
    aggregates: Vec<AggExpr>,
    group_converter: GroupConverter,
    prefix: Option<PrefixConfig>,
    input_schema: SchemaRef,
    schema: SchemaRef,
    batch_size: usize,
}

enum GroupState {
    FullKey(Rows),
    PrefixHash {
        current_prefix: Option<Vec<u8>>,
        table: GroupTable,
    },
}

struct ChunkBuffer {
    accumulators: Vec<Accumulator>,
    group_ids: Vec<u32>,
    completed: Vec<RecordBatch>,
}

pub struct StreamingAggLocal {
    groups: GroupState,
    buf: ChunkBuffer,
}

impl StreamingAggregateSink {
    pub fn new(
        group_by: Vec<Expr>,
        aggregates: Vec<AggExpr>,
        mode: StreamingAggMode,
        input_schema: SchemaRef,
        schema: SchemaRef,
    ) -> EngineResult<Self> {
        if group_by.is_empty() {
            return Err(EngineError::Execution(
                "streaming aggregate requires at least one group key".to_string(),
            ));
        }
        for agg in &aggregates {
            Accumulator::new(agg, &input_schema)?;
        }

        let key_types: Vec<_> = group_by
            .iter()
            .map(|expr| expr.data_type(&input_schema))
            .collect();
        let group_converter = hash_table::build_converter(&key_types)?;

        let prefix = match mode {
            StreamingAggMode::FullKey => None,
            StreamingAggMode::PrefixHash { prefix_positions } => {
                if prefix_positions.is_empty() || prefix_positions.len() >= group_by.len() {
                    return Err(EngineError::Execution(format!(
                        "prefix-hash streaming aggregate requires 1..{} prefix positions, got {}",
                        group_by.len(),
                        prefix_positions.len()
                    )));
                }
                let mut seen = HashSet::with_capacity(prefix_positions.len());
                let mut prefix_types = Vec::with_capacity(prefix_positions.len());
                for &pos in &prefix_positions {
                    if pos >= group_by.len() {
                        return Err(EngineError::Execution(format!(
                            "prefix position {pos} out of bounds for {} group keys",
                            group_by.len()
                        )));
                    }
                    if !seen.insert(pos) {
                        return Err(EngineError::Execution(format!(
                            "duplicate prefix position {pos} in streaming aggregate"
                        )));
                    }
                    prefix_types.push(key_types[pos].clone());
                }
                let converter = hash_table::build_converter(&prefix_types)?;
                Some(PrefixConfig {
                    positions: prefix_positions,
                    converter,
                })
            }
        };

        Ok(Self {
            group_by,
            aggregates,
            group_converter,
            prefix,
            input_schema,
            schema,
            batch_size: DEFAULT_BATCH_SIZE,
        })
    }

    #[cfg(test)]
    pub(crate) fn with_batch_size(mut self, batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch_size must be positive");
        self.batch_size = batch_size;
        self
    }

    fn init_accumulators(&self) -> Vec<Accumulator> {
        self.aggregates
            .iter()
            .map(|agg| Accumulator::new(agg, &self.input_schema).expect("validated in constructor"))
            .collect()
    }

    fn apply_slice(
        buf: &mut ChunkBuffer,
        agg_values: &[Option<ColumnarValue>],
        start: usize,
        end: usize,
        num_groups: usize,
    ) -> EngineResult<()> {
        let len = end - start;
        if len == 0 {
            return Ok(());
        }
        debug_assert_eq!(buf.group_ids.len(), len);
        for acc in &mut buf.accumulators {
            acc.resize(num_groups);
        }
        for (acc, val) in buf.accumulators.iter_mut().zip(agg_values) {
            let sliced = val.as_ref().map(|v| v.slice(start, len));
            acc.update_batch(sliced.as_ref(), &buf.group_ids)?;
        }
        Ok(())
    }

    fn emit_batch(
        &self,
        mut key_columns: Vec<ArrayRef>,
        accumulators: Vec<Accumulator>,
        completed: &mut Vec<RecordBatch>,
    ) -> EngineResult<()> {
        for acc in accumulators {
            key_columns.push(acc.finalize()?);
        }
        completed.push(RecordBatch::try_new(self.schema.clone(), key_columns)?);
        Ok(())
    }
}

impl Sink for StreamingAggregateSink {
    type Global = Vec<RecordBatch>;
    type Local = StreamingAggLocal;
    type Output = Vec<RecordBatch>;

    fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<Self::Global> {
        Ok(Vec::new())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        let groups = match &self.prefix {
            None => GroupState::FullKey(self.group_converter.empty_rows(0, 0)),
            Some(_) => GroupState::PrefixHash {
                current_prefix: None,
                table: GroupTable::with_converter(Arc::clone(&self.group_converter)),
            },
        };
        StreamingAggLocal {
            groups,
            buf: ChunkBuffer {
                accumulators: self.init_accumulators(),
                group_ids: Vec::new(),
                completed: Vec::new(),
            },
        }
    }

    async fn sink(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        let num_rows = input.num_rows();
        if num_rows == 0 {
            return Ok(SinkResult::NeedMoreInput);
        }

        let key_arrays: Vec<ArrayRef> = self
            .group_by
            .iter()
            .map(|expr| eval::evaluate(expr, &input)?.into_array(num_rows))
            .collect::<EngineResult<_>>()?;
        let agg_values: Vec<Option<ColumnarValue>> = self
            .aggregates
            .iter()
            .map(|agg| eval_agg_arg(agg, &input))
            .collect::<EngineResult<_>>()?;
        let group_rows = self.group_converter.convert_columns(&key_arrays)?;

        let buf = &mut local.buf;
        let mut chunk_start = 0usize;
        buf.group_ids.clear();

        let final_groups = match (&self.prefix, &mut local.groups) {
            (None, GroupState::FullKey(keys)) => {
                for i in 0..num_rows {
                    let row = group_rows.row(i);
                    let n = keys.num_rows();
                    let gid = if n > 0 && keys.row(n - 1) == row {
                        (n - 1) as u32
                    } else {
                        if n >= self.batch_size {
                            Self::apply_slice(buf, &agg_values, chunk_start, i, n)?;
                            let key_cols = self.group_converter.convert_rows(keys.iter())?;
                            keys.clear();
                            let accs =
                                std::mem::replace(&mut buf.accumulators, self.init_accumulators());
                            self.emit_batch(key_cols, accs, &mut buf.completed)?;
                            buf.group_ids.clear();
                            chunk_start = i;
                        }
                        let id = keys.num_rows() as u32;
                        keys.push(row);
                        id
                    };
                    buf.group_ids.push(gid);
                }
                keys.num_rows()
            }
            (
                Some(prefix),
                GroupState::PrefixHash {
                    current_prefix,
                    table,
                },
            ) => {
                let prefix_arrays: Vec<ArrayRef> = prefix
                    .positions
                    .iter()
                    .map(|&pos| Arc::clone(&key_arrays[pos]))
                    .collect();
                let prefix_rows = prefix.converter.convert_columns(&prefix_arrays)?;

                // `table` hashes the full `group_by` tuple (including `prefix.positions`), so once
                // the ordered prefix advances no subsequent row can match any earlier entry in
                // `table`. We only flush and replace `table` at a prefix boundary once
                // `table.len() >= self.batch_size`, avoiding per-prefix reallocation churn.
                for i in 0..num_rows {
                    let row_prefix = prefix_rows.row(i);
                    let row_prefix_bytes = row_prefix.as_ref();
                    if current_prefix.as_deref() != Some(row_prefix_bytes) {
                        if table.len() >= self.batch_size {
                            Self::apply_slice(buf, &agg_values, chunk_start, i, table.len())?;
                            let finished_table = std::mem::replace(
                                table,
                                GroupTable::with_converter(Arc::clone(&self.group_converter)),
                            );
                            let accs =
                                std::mem::replace(&mut buf.accumulators, self.init_accumulators());
                            self.emit_batch(
                                finished_table.into_arrays()?,
                                accs,
                                &mut buf.completed,
                            )?;
                            buf.group_ids.clear();
                            chunk_start = i;
                        }
                        match current_prefix {
                            Some(prev) => {
                                prev.clear();
                                prev.extend_from_slice(row_prefix_bytes);
                            }
                            None => *current_prefix = Some(row_prefix_bytes.to_vec()),
                        }
                    }
                    buf.group_ids.push(table.insert_or_get(group_rows.row(i)));
                }
                table.len()
            }
            _ => unreachable!("streaming aggregate mode and local state always match"),
        };

        Self::apply_slice(buf, &agg_values, chunk_start, num_rows, final_groups)?;
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        let StreamingAggLocal { groups, mut buf } = local;
        let key_cols = match groups {
            GroupState::FullKey(keys) if keys.num_rows() > 0 => {
                Some(self.group_converter.convert_rows(keys.iter())?)
            }
            GroupState::PrefixHash { table, .. } if !table.is_empty() => Some(table.into_arrays()?),
            _ => None,
        };
        if let Some(cols) = key_cols {
            self.emit_batch(cols, buf.accumulators, &mut buf.completed)?;
        }
        global.append(&mut buf.completed);
        Ok(())
    }

    async fn finalize(
        &self,
        global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
        Ok(global)
    }
}

impl fmt::Display for StreamingAggregateSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.prefix {
            None => write!(f, "StreamingAggregateSink(full): group by [")?,
            Some(prefix) => {
                write!(f, "StreamingAggregateSink(prefix=[")?;
                fmt_list(f, &prefix.positions)?;
                write!(f, "]): group by [")?;
            }
        }
        fmt_list(f, &self.group_by)?;
        write!(f, "], aggregates [")?;
        fmt_list(f, &self.aggregates)?;
        write!(f, "]")
    }
}
