//! Physical planner: LogicalPlan → PhysicalPlan.

use std::fmt;
use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use storage::runtime::StorageRuntime;
use storage::scan::Projection;

use crate::error::EngineResult;
use crate::exec::{
    AggregateSink, AsofBuildSink, AsofProbeOp, CollectSink, FilterOp, LimitOp, PhysicalOperator,
    PhysicalSink, PhysicalSource, Pipeline, ProjectOp, ScanSource, SlotId, SlotSource, SortSink,
    TopNSink,
};
use crate::logical::{LogicalPlan, aggregate_schema, asof_join_schema, project_schema};

#[cfg_attr(not(test), expect(dead_code, reason = "wired by physical planner"))]
mod order;
mod pushdown;

use pushdown::pushdown_predicate;

const TOP_N_MAX_K: usize = 1_000_000;

pub struct PhysicalPlan {
    pub schema: SchemaRef,
    pub pipelines: Vec<Pipeline>,
}

pub fn plan(logical: &LogicalPlan, runtime: Arc<StorageRuntime>) -> EngineResult<PhysicalPlan> {
    let mut builder = PipelineBuilder::new(runtime);
    let partial = builder.build(logical)?;
    let schema = partial.schema.clone();
    builder.seal(partial, PhysicalSink::Collect(CollectSink));
    Ok(PhysicalPlan {
        schema,
        pipelines: builder.pipelines,
    })
}

struct PartialPipeline {
    source: PhysicalSource,
    operators: Vec<PhysicalOperator>,
    schema: SchemaRef,
}

impl PartialPipeline {
    fn from_source(source: PhysicalSource, schema: SchemaRef) -> Self {
        Self {
            source,
            operators: Vec::new(),
            schema,
        }
    }
}

struct PipelineBuilder {
    runtime: Arc<StorageRuntime>,
    pipelines: Vec<Pipeline>,
}

impl PipelineBuilder {
    fn new(runtime: Arc<StorageRuntime>) -> Self {
        Self {
            runtime,
            pipelines: Vec::new(),
        }
    }

    fn seal(&mut self, partial: PartialPipeline, sink: PhysicalSink) -> SlotId {
        let slot = SlotId(self.pipelines.len());
        self.pipelines.push(Pipeline {
            source: partial.source,
            operators: partial.operators,
            sink,
        });
        slot
    }

    fn break_pipeline(
        &mut self,
        partial: PartialPipeline,
        sink: PhysicalSink,
        schema: SchemaRef,
    ) -> PartialPipeline {
        let slot = self.seal(partial, sink);
        PartialPipeline::from_source(PhysicalSource::Slot(SlotSource::new(slot)), schema)
    }

    fn build(&mut self, logical: &LogicalPlan) -> EngineResult<PartialPipeline> {
        match logical {
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
            } => {
                let schema = logical.schema();
                let projection = match projection {
                    Some(indices) => Projection::new(
                        indices
                            .iter()
                            .map(|&i| snapshot.schema.field(i).name().as_str()),
                    ),
                    None => Projection::all(&snapshot.schema),
                };
                let source = ScanSource::new(
                    table.as_str(),
                    self.runtime.clone(),
                    snapshot.clone(),
                    projection,
                );
                Ok(PartialPipeline::from_source(
                    PhysicalSource::Scan(source),
                    schema,
                ))
            }
            LogicalPlan::Filter { input, predicate } => {
                let mut partial = self.build(input)?;
                if partial.operators.is_empty()
                    && let Some(scan_pred) = partial.source.predicate_mut()
                {
                    *scan_pred = pushdown_predicate(predicate, &partial.schema);
                }
                partial.operators.push(PhysicalOperator::Filter(FilterOp {
                    predicate: predicate.clone(),
                }));
                Ok(partial)
            }
            LogicalPlan::Project { input, exprs } => {
                let mut partial = self.build(input)?;
                let schema = project_schema(&partial.schema, exprs);
                partial.operators.push(PhysicalOperator::Project(ProjectOp {
                    exprs: exprs.iter().map(|(e, _)| e.clone()).collect(),
                    schema: schema.clone(),
                }));
                partial.schema = schema;
                Ok(partial)
            }
            LogicalPlan::Limit { input, skip, fetch } => match (*fetch, input.as_ref()) {
                (Some(0), _) => Ok(PartialPipeline::from_source(
                    PhysicalSource::Empty,
                    input.schema(),
                )),
                (
                    Some(n),
                    LogicalPlan::Sort {
                        input: sort_input,
                        keys,
                    },
                ) if skip.checked_add(n).is_some_and(|k| k <= TOP_N_MAX_K) => {
                    let partial = self.build(sort_input)?;
                    let schema = partial.schema.clone();
                    let sink = TopNSink::new(keys.clone(), *skip, n, schema.clone())?;
                    Ok(self.break_pipeline(partial, PhysicalSink::TopN(sink), schema))
                }
                _ => {
                    let mut partial = self.build(input)?;
                    if let Some(n) = *fetch
                        && let Some(scan_limit) = skip.checked_add(n)
                        && partial
                            .operators
                            .iter()
                            .all(|op| matches!(op, PhysicalOperator::Project(_)))
                        && let PhysicalSource::Scan(scan) = &mut partial.source
                    {
                        scan.limit = Some(scan_limit);
                    }
                    partial.operators.push(PhysicalOperator::Limit(LimitOp {
                        skip: *skip,
                        fetch: *fetch,
                    }));
                    Ok(partial)
                }
            },
            LogicalPlan::Aggregate {
                input,
                group_by,
                aggregates,
            } => {
                let partial = self.build(input)?;
                let schema = aggregate_schema(&partial.schema, group_by, aggregates);
                let sink = AggregateSink::new(
                    group_by.clone(),
                    aggregates.clone(),
                    partial.schema.clone(),
                    schema.clone(),
                )?;
                Ok(self.break_pipeline(partial, PhysicalSink::Aggregate(sink), schema))
            }
            LogicalPlan::Sort { input, keys } => {
                let partial = self.build(input)?;
                let schema = partial.schema.clone();
                let sink = SortSink::new(keys.clone(), schema.clone())?;
                Ok(self.break_pipeline(partial, PhysicalSink::Sort(sink), schema))
            }
            LogicalPlan::AsofJoin(join) => {
                let mut left_partial = self.build(&join.left)?;
                let right_partial = self.build(&join.right)?;
                let right_schema = right_partial.schema.clone();
                let (left_keys, right_keys): (Vec<_>, Vec<_>) =
                    join.eq_keys.iter().cloned().unzip();
                let build_sink = AsofBuildSink::new(
                    right_schema.clone(),
                    join.right_timestamp.clone(),
                    right_keys,
                )?;
                let output_schema =
                    asof_join_schema(&left_partial.schema, &right_schema, join.join_type);
                let build_slot = SlotId(self.pipelines.len());
                let probe_op = AsofProbeOp::new(
                    build_slot,
                    join.join_type,
                    join.match_op,
                    join.left_timestamp.clone(),
                    left_keys,
                    left_partial.schema,
                    output_schema.clone(),
                )?;
                probe_op.validate_against_build(&build_sink)?;

                let sealed_slot = self.seal(right_partial, PhysicalSink::AsofBuild(build_sink));
                debug_assert_eq!(sealed_slot, build_slot);
                left_partial
                    .operators
                    .push(PhysicalOperator::AsofProbe(probe_op));
                left_partial.schema = output_schema;
                Ok(left_partial)
            }
        }
    }
}

impl fmt::Display for PhysicalPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, pipeline) in self.pipelines.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "P{}: {pipeline}", i + 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
