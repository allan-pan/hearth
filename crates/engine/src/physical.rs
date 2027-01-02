use std::fmt;
use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use storage::ordered::SplitAlignment;
use storage::runtime::StorageRuntime;
use storage::scan::{Predicate, Projection};
use storage::table::Snapshot;

use crate::error::EngineResult;
use crate::exec::{
    AggregateSink, AsofBuildSink, AsofInputOp, AsofProbeOp, AsofScanInput, CollectSink, FilterOp,
    HashBuildSink, HashProbeOp, LimitOp, OrderedPartitioning, OrderedScanSource, PhysicalOperator,
    PhysicalSink, PhysicalSource, Pipeline, ProjectOp, RuntimeFilterDemand, RuntimeFilterSpec,
    ScanSource, SlotId, SlotSource, SortSink, StreamingAggregateSink, StreamingAsofConfig,
    StreamingAsofSource, TopNSink, and_scan_predicate, ordered_partitioning,
};
use crate::expr::{Expr, SortKey};
use crate::logical::{
    JoinType, LogicalPlan, aggregate_schema, asof_join_schema, join_schema, project_schema,
};

mod order;
mod pushdown;

use order::{
    Ordering, RequiredAlignment, match_streaming_aggregate, match_streaming_asof,
    potential_ordering, scan_ordering,
};
use pushdown::pushdown_predicate;

const TOP_N_MAX_K: usize = 1_000_000;

pub struct PhysicalPlan {
    pub schema: SchemaRef,
    pub pipelines: Vec<Pipeline>,
}

pub fn plan(logical: &LogicalPlan, runtime: Arc<StorageRuntime>) -> EngineResult<PhysicalPlan> {
    let mut builder = PipelineBuilder::new(runtime);
    let partial = builder.build(logical, WantOrder::Any)?;
    let schema = partial.schema.clone();
    builder.seal(partial, PhysicalSink::Collect(CollectSink));
    Ok(PhysicalPlan {
        schema,
        pipelines: builder.pipelines,
    })
}

#[derive(Clone, Copy)]
enum WantOrder {
    Any,
    Ordered(SplitAlignment),
}

impl WantOrder {
    fn or_exact(self) -> Self {
        match self {
            Self::Any => Self::Ordered(SplitAlignment::Exact),
            ordered @ Self::Ordered(_) => ordered,
        }
    }

    fn alignment_or_exact(self) -> SplitAlignment {
        match self {
            Self::Any => SplitAlignment::Exact,
            Self::Ordered(alignment) => alignment,
        }
    }
}

struct PartialPipeline {
    source: PhysicalSource,
    operators: Vec<PhysicalOperator>,
    schema: SchemaRef,
    order: Ordering,
}

impl PartialPipeline {
    fn from_source(source: PhysicalSource, schema: SchemaRef, order: Ordering) -> Self {
        Self {
            source,
            operators: Vec::new(),
            schema,
            order,
        }
    }

    fn satisfies_alignment(&self, upstream: &[Pipeline], required: RequiredAlignment) -> bool {
        match ordered_partitioning(&self.source, &self.operators, upstream) {
            OrderedPartitioning::SingleWorker => true,
            OrderedPartitioning::KeyRange(actual) => required == RequiredAlignment::Split(actual),
            OrderedPartitioning::Unordered => false,
        }
    }
}

fn storage_projection(snapshot: &Snapshot, projection: Option<&[usize]>) -> Projection {
    match projection {
        Some(indices) => Projection::new(
            indices
                .iter()
                .map(|&i| snapshot.schema.field(i).name().as_str()),
        ),
        None => Projection::all(&snapshot.schema),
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
        order: Ordering,
    ) -> PartialPipeline {
        let slot = self.seal(partial, sink);
        PartialPipeline::from_source(PhysicalSource::Slot(SlotSource::new(slot)), schema, order)
    }

    fn build_for_sort(
        &mut self,
        input: &LogicalPlan,
        keys: &[SortKey],
        want_order: WantOrder,
    ) -> EngineResult<(PartialPipeline, bool)> {
        let request = if potential_ordering(input).satisfies(keys) {
            want_order.or_exact()
        } else {
            WantOrder::Any
        };
        let partial = self.build(input, request)?;
        let already_sorted = partial.order.satisfies(keys);
        Ok((partial, already_sorted))
    }

    fn build(
        &mut self,
        logical: &LogicalPlan,
        want_order: WantOrder,
    ) -> EngineResult<PartialPipeline> {
        match logical {
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
            } => {
                let schema = logical.schema();
                let storage_proj = storage_projection(snapshot, projection.as_deref());
                if let WantOrder::Ordered(alignment) = want_order
                    && let Some(leading_col) = snapshot.sort_key.first()
                    && snapshot.schema.index_of(leading_col).ok().is_some_and(|i| {
                        alignment.supports_type(snapshot.schema.field(i).data_type())
                    })
                {
                    let order = scan_ordering(snapshot, projection.as_deref());
                    if !order.keys.is_empty() {
                        let source = OrderedScanSource::new(
                            table.as_str(),
                            self.runtime.clone(),
                            snapshot.clone(),
                            storage_proj,
                            alignment,
                        );
                        return Ok(PartialPipeline::from_source(
                            PhysicalSource::OrderedScan(source),
                            schema,
                            order,
                        ));
                    }
                }
                let source = ScanSource::new(
                    table.as_str(),
                    self.runtime.clone(),
                    snapshot.clone(),
                    storage_proj,
                );
                Ok(PartialPipeline::from_source(
                    PhysicalSource::Scan(source),
                    schema,
                    Ordering::default(),
                ))
            }
            LogicalPlan::Filter { input, predicate } => {
                let mut partial = self.build(input, want_order)?;
                if partial
                    .operators
                    .iter()
                    .all(|op| matches!(op, PhysicalOperator::Filter(_)))
                    && let Some(scan_pred) = partial.source.predicate_mut()
                {
                    and_scan_predicate(scan_pred, pushdown_predicate(predicate, &partial.schema));
                }
                partial.operators.push(PhysicalOperator::Filter(FilterOp {
                    predicate: predicate.clone(),
                }));
                Ok(partial)
            }
            LogicalPlan::Project { input, exprs } => {
                let mut partial = self.build(input, want_order)?;
                let schema = project_schema(&partial.schema, exprs);
                partial.operators.push(PhysicalOperator::Project(ProjectOp {
                    exprs: exprs.iter().map(|(e, _)| e.clone()).collect(),
                    schema: schema.clone(),
                }));
                partial.order = partial.order.project(exprs);
                partial.schema = schema;
                Ok(partial)
            }
            LogicalPlan::Limit { input, skip, fetch } => match (*fetch, input.as_ref()) {
                (Some(0), _) => Ok(PartialPipeline::from_source(
                    PhysicalSource::Empty,
                    input.schema(),
                    Ordering::default(),
                )),
                (
                    _,
                    LogicalPlan::Sort {
                        input: sort_input,
                        keys,
                    },
                ) => {
                    let (mut partial, already_sorted) =
                        self.build_for_sort(sort_input, keys, want_order)?;
                    if already_sorted {
                        partial.operators.push(PhysicalOperator::Limit(LimitOp {
                            skip: *skip,
                            fetch: *fetch,
                        }));
                        return Ok(partial);
                    }
                    let schema = partial.schema.clone();
                    let order = Ordering::from_sort_keys(keys, &schema);
                    if let Some(n) = *fetch
                        && skip.checked_add(n).is_some_and(|k| k <= TOP_N_MAX_K)
                    {
                        let sink = TopNSink::new(keys.clone(), *skip, n, schema.clone())?;
                        return Ok(self.break_pipeline(
                            partial,
                            PhysicalSink::TopN(sink),
                            schema,
                            order,
                        ));
                    }
                    let sink = SortSink::new(keys.clone(), schema.clone())?;
                    let mut sorted =
                        self.break_pipeline(partial, PhysicalSink::Sort(sink), schema, order);
                    sorted.operators.push(PhysicalOperator::Limit(LimitOp {
                        skip: *skip,
                        fetch: *fetch,
                    }));
                    Ok(sorted)
                }
                _ => {
                    let mut partial = self.build(input, want_order)?;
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
                let input_schema = input.schema();
                let schema = aggregate_schema(&input_schema, group_by, aggregates);
                let request = if !group_by.is_empty()
                    && let Some(agg_plan) =
                        match_streaming_aggregate(&potential_ordering(input), group_by, &schema)
                    && let RequiredAlignment::Split(alignment) = agg_plan.required_alignment
                {
                    WantOrder::Ordered(alignment)
                } else {
                    WantOrder::Any
                };

                let partial = self.build(input, request)?;
                if !group_by.is_empty()
                    && let Some(confirmed) =
                        match_streaming_aggregate(&partial.order, group_by, &schema)
                    && partial.satisfies_alignment(&self.pipelines, confirmed.required_alignment)
                {
                    let sink = StreamingAggregateSink::new(
                        group_by.clone(),
                        aggregates.clone(),
                        confirmed.mode,
                        partial.schema.clone(),
                        schema.clone(),
                    )?;
                    return Ok(self.break_pipeline(
                        partial,
                        PhysicalSink::StreamingAggregate(sink),
                        schema,
                        confirmed.output_order,
                    ));
                }

                let sink = AggregateSink::new(
                    group_by.clone(),
                    aggregates.clone(),
                    partial.schema.clone(),
                    schema.clone(),
                )?;
                Ok(self.break_pipeline(
                    partial,
                    PhysicalSink::Aggregate(sink),
                    schema,
                    Ordering::default(),
                ))
            }
            LogicalPlan::Sort { input, keys } => {
                let (partial, already_sorted) = self.build_for_sort(input, keys, want_order)?;
                if already_sorted {
                    return Ok(partial);
                }
                let schema = partial.schema.clone();
                let order = Ordering::from_sort_keys(keys, &schema);
                let sink = SortSink::new(keys.clone(), schema.clone())?;
                Ok(self.break_pipeline(partial, PhysicalSink::Sort(sink), schema, order))
            }
            LogicalPlan::AsofJoin(join) => {
                if let (Some((left_input, left_order)), Some((right_input, right_order))) = (
                    try_extract_asof_input(&join.left)?,
                    try_extract_asof_input(&join.right)?,
                ) && let Some(asof_plan) = match_streaming_asof(&left_order, &right_order, join)
                {
                    let output_schema =
                        asof_join_schema(left_input.schema(), right_input.schema(), join.join_type);
                    let source = StreamingAsofSource::new(StreamingAsofConfig {
                        runtime: self.runtime.clone(),
                        left: left_input,
                        right: right_input,
                        mode: asof_plan.mode,
                        alignment: want_order.alignment_or_exact(),
                        join_type: join.join_type,
                        match_op: join.match_op,
                        left_ts: join.left_timestamp.clone(),
                        right_ts: join.right_timestamp.clone(),
                        left_keys: asof_plan.left_keys,
                        right_keys: asof_plan.right_keys,
                        output_schema: output_schema.clone(),
                    })?;
                    return Ok(PartialPipeline::from_source(
                        PhysicalSource::StreamingAsof(Box::new(source)),
                        output_schema,
                        left_order,
                    ));
                }

                let mut left_partial = self.build(&join.left, want_order)?;
                let right_partial = self.build(&join.right, WantOrder::Any)?;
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
            LogicalPlan::Join(join) => {
                let mut left_partial = self.build(&join.left, WantOrder::Any)?;
                let right_partial = self.build(&join.right, WantOrder::Any)?;
                let right_schema = right_partial.schema.clone();
                let (left_keys, right_keys): (Vec<_>, Vec<_>) =
                    join.eq_keys.iter().cloned().unzip();
                let mut build_sink =
                    HashBuildSink::new(right_schema.clone(), right_keys, join.join_type)?;
                let output_schema =
                    join_schema(&left_partial.schema, &right_schema, join.join_type);
                let build_slot = SlotId(self.pipelines.len());
                let probe_op = HashProbeOp::new(
                    build_slot,
                    join.join_type,
                    left_keys.clone(),
                    join.filter.clone(),
                    left_partial.schema.clone(),
                    output_schema.clone(),
                )?;
                probe_op.validate_against_build(&build_sink)?;
                let runtime_filter_demand = if join.join_type.allows_probe_runtime_filter() {
                    attach_runtime_filter(
                        &mut left_partial,
                        build_slot,
                        &left_keys,
                        build_sink.key_types(),
                    )
                } else {
                    RuntimeFilterDemand::None
                };
                build_sink.set_runtime_filter_demand(runtime_filter_demand);
                let sealed_slot = self.seal(right_partial, PhysicalSink::HashBuild(build_sink));
                debug_assert_eq!(sealed_slot, build_slot);

                left_partial
                    .operators
                    .push(PhysicalOperator::HashProbe(probe_op));
                left_partial.schema = output_schema;
                left_partial.order = Ordering::default();
                Ok(left_partial)
            }
        }
    }
}

fn attach_runtime_filter(
    left_partial: &mut PartialPipeline,
    build_slot: SlotId,
    left_keys: &[Expr],
    build_key_types: &[DataType],
) -> RuntimeFilterDemand {
    let PhysicalSource::Scan(scan) = &mut left_partial.source else {
        return RuntimeFilterDemand::None;
    };
    if scan.limit.is_some() {
        return RuntimeFilterDemand::None;
    }

    let mut col_indices: Vec<Option<usize>> = left_keys
        .iter()
        .map(|expr| match expr {
            Expr::Column { index, .. } => Some(*index),
            _ => None,
        })
        .collect();

    for op in left_partial.operators.iter().rev() {
        match op {
            PhysicalOperator::Filter(_) => {}
            PhysicalOperator::Project(project) => {
                for slot in &mut col_indices {
                    *slot = slot.and_then(|idx| match project.exprs.get(idx) {
                        Some(Expr::Column { index, .. }) => Some(*index),
                        _ => None,
                    });
                }
            }
            PhysicalOperator::HashProbe(inner_probe) => {
                if inner_probe.join_type() != JoinType::Inner {
                    return RuntimeFilterDemand::None;
                }
                let left_len = inner_probe.left_schema().fields().len();
                for slot in &mut col_indices {
                    if let Some(idx) = *slot
                        && idx >= left_len
                    {
                        *slot = None;
                    }
                }
            }
            PhysicalOperator::Limit(_) | PhysicalOperator::AsofProbe(_) => {
                return RuntimeFilterDemand::None;
            }
        }
    }

    let key_proj_indices: Vec<Option<usize>> = col_indices
        .into_iter()
        .zip(build_key_types)
        .map(|(proj_slot, expected_type)| {
            proj_slot.filter(|&proj_idx| {
                scan.projection
                    .columns
                    .get(proj_idx)
                    .and_then(|col_name| scan.snapshot.schema.field_with_name(col_name).ok())
                    .is_some_and(|field| field.data_type() == expected_type)
            })
        })
        .collect();

    let demand = if key_proj_indices.iter().all(Option::is_some) {
        RuntimeFilterDemand::MinMaxAndBloom
    } else if key_proj_indices.iter().any(Option::is_some) {
        RuntimeFilterDemand::MinMaxOnly
    } else {
        RuntimeFilterDemand::EmptyOnly
    };

    scan.runtime_filters.push(RuntimeFilterSpec {
        build_slot,
        key_proj_indices,
    });
    demand
}

fn try_extract_asof_input(
    logical: &LogicalPlan,
) -> EngineResult<Option<(AsofScanInput, Ordering)>> {
    let mut chain_rev: Vec<&LogicalPlan> = Vec::new();
    let mut current = logical;
    let (table, snapshot, projection) = loop {
        match current {
            LogicalPlan::Filter { input, .. } | LogicalPlan::Project { input, .. } => {
                chain_rev.push(current);
                current = input;
            }
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
            } => break (table, snapshot, projection),
            _ => return Ok(None),
        }
    };

    if snapshot.sort_key.is_empty() {
        return Ok(None);
    }
    let mut order = scan_ordering(snapshot, projection.as_deref());
    if order.keys.is_empty() {
        return Ok(None);
    }

    let storage_proj = storage_projection(snapshot, projection.as_deref());
    let mut schema = current.schema();
    let mut saw_project = false;
    let mut predicate = Predicate::True;
    let mut ops = Vec::with_capacity(chain_rev.len());

    for node in chain_rev.into_iter().rev() {
        match node {
            LogicalPlan::Filter {
                predicate: expr, ..
            } => {
                if !saw_project {
                    and_scan_predicate(&mut predicate, pushdown_predicate(expr, &schema));
                }
                ops.push(AsofInputOp::Filter(FilterOp {
                    predicate: expr.clone(),
                }));
            }
            LogicalPlan::Project { exprs, .. } => {
                saw_project = true;
                schema = project_schema(&schema, exprs);
                order = order.project(exprs);
                ops.push(AsofInputOp::Project(ProjectOp {
                    exprs: exprs.iter().map(|(e, _)| e.clone()).collect(),
                    schema: schema.clone(),
                }));
            }
            _ => unreachable!("only Filter and Project are pushed onto chain_rev"),
        }
    }

    if order.keys.is_empty() {
        return Ok(None);
    }

    let input = AsofScanInput::new(
        table.as_str(),
        snapshot.clone(),
        storage_proj,
        predicate,
        ops,
    )?;
    Ok(Some((input, order)))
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
mod join_tests;
#[cfg(test)]
mod order_tests;
#[cfg(test)]
mod tests;
