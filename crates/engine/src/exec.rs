//! Vectorized push-based pipeline driver, operators, and expression evaluation.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use arrow::record_batch::RecordBatch;

use crate::QueryResult;
use crate::error::{EngineError, EngineResult};
use crate::physical::PhysicalPlan;

mod aggregate;
mod asof;
mod eval;
mod filter;
mod hash_table;
mod limit;
mod pool;
mod project;
mod result;
mod scan;
mod sort;
#[cfg(test)]
mod tests;

pub use aggregate::AggregateSink;
pub use asof::{AsofBuildSink, AsofIndex, AsofProbeOp};
pub use eval::evaluate_constant;
pub use filter::FilterOp;
pub use limit::LimitOp;
pub use project::ProjectOp;
pub use result::CollectSink;
pub use scan::ScanSource;
pub use sort::{SortSink, TopNSink};

use pool::WorkerPool;

const DEFAULT_BATCH_SIZE: usize = 8_192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotId(pub usize);

impl SlotId {
    pub fn get(self, slots: &[SlotValue]) -> EngineResult<&SlotValue> {
        slots
            .get(self.0)
            .ok_or_else(|| EngineError::Execution(format!("slot {self} is out of bounds")))
    }
}

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "P{}", self.0 + 1)
    }
}

pub enum SlotValue {
    Batches(Vec<RecordBatch>),
    AsofIndex(Arc<AsofIndex>),
}

impl SlotValue {
    pub fn as_batches(&self) -> EngineResult<&[RecordBatch]> {
        match self {
            Self::Batches(batches) => Ok(batches),
            Self::AsofIndex(_) => Err(EngineError::Execution(
                "expected Batches in slot, found AsofIndex".to_string(),
            )),
        }
    }

    pub fn into_batches(self) -> EngineResult<Vec<RecordBatch>> {
        match self {
            Self::Batches(batches) => Ok(batches),
            Self::AsofIndex(_) => Err(EngineError::Execution(
                "expected Batches in slot, found AsofIndex".to_string(),
            )),
        }
    }

    pub fn as_asof_index(&self) -> EngineResult<&Arc<AsofIndex>> {
        match self {
            Self::AsofIndex(index) => Ok(index),
            Self::Batches(_) => Err(EngineError::Execution(
                "expected AsofIndex in slot, found Batches".to_string(),
            )),
        }
    }
}

pub struct SlotSource {
    slot: SlotId,
    batch_size: usize,
}

impl SlotSource {
    pub fn new(slot: SlotId) -> Self {
        Self {
            slot,
            batch_size: DEFAULT_BATCH_SIZE,
        }
    }

    #[cfg(test)]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch_size must be positive");
        self.batch_size = batch_size;
        self
    }
}

pub struct SlotSourceGlobal {
    slices: Vec<RecordBatch>,
    cursor: AtomicUsize,
}

impl Source for SlotSource {
    type Global = SlotSourceGlobal;
    type Local = ();

    fn init_global(&self, slots: &[SlotValue]) -> EngineResult<Self::Global> {
        let batches = self.slot.get(slots)?.as_batches()?;
        let mut slices = Vec::new();
        for batch in batches {
            let mut offset = 0;
            while offset < batch.num_rows() {
                let len = self.batch_size.min(batch.num_rows() - offset);
                slices.push(batch.slice(offset, len));
                offset += len;
            }
        }
        Ok(SlotSourceGlobal {
            slices,
            cursor: AtomicUsize::new(0),
        })
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    fn next(
        &self,
        global: &Self::Global,
        _local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        let idx = global.cursor.fetch_add(1, Ordering::Relaxed);
        Ok(global.slices.get(idx).cloned())
    }

    fn cancel(&self, global: &Self::Global) {
        global
            .cursor
            .fetch_max(global.slices.len(), Ordering::Relaxed);
    }
}

pub enum PhysicalOperator {
    Filter(FilterOp),
    Project(ProjectOp),
    Limit(LimitOp),
    AsofProbe(AsofProbeOp),
}

pub enum OperatorGlobal {
    Stateless,
    Limit(limit::LimitGlobal),
    AsofProbe(Arc<AsofIndex>),
}

impl Operator for PhysicalOperator {
    type Global = OperatorGlobal;
    type Local = ();

    fn init_global(&self, slots: &[SlotValue]) -> EngineResult<Self::Global> {
        Ok(match self {
            Self::Filter(_) | Self::Project(_) => OperatorGlobal::Stateless,
            Self::Limit(op) => OperatorGlobal::Limit(op.init_global()),
            Self::AsofProbe(op) => OperatorGlobal::AsofProbe(op.init_global(slots)?),
        })
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    fn execute(
        &self,
        global: &Self::Global,
        _local: &mut Self::Local,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        match (self, global) {
            (Self::Filter(op), OperatorGlobal::Stateless) => op.execute(input),
            (Self::Project(op), OperatorGlobal::Stateless) => op.execute(input),
            (Self::Limit(_), OperatorGlobal::Limit(state)) => Ok(state.execute(input)),
            (Self::AsofProbe(op), OperatorGlobal::AsofProbe(index)) => op.execute(index, input),
            _ => unreachable!("operator and global state always match"),
        }
    }
}

pub enum OperatorResult {
    NeedMoreInput(Option<RecordBatch>),
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "no multi-output operator implemented yet")
    )]
    HaveMoreOutput(RecordBatch),
    Finished(Option<RecordBatch>),
}

pub enum SinkResult {
    NeedMoreInput,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "no early-finishing sink implemented yet")
    )]
    Finished,
}

pub trait Source: Sync {
    type Global: Sync;
    type Local;

    fn init_global(&self, slots: &[SlotValue]) -> EngineResult<Self::Global>;
    fn init_local(&self, global: &Self::Global) -> Self::Local;
    fn next(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>>;
    fn cancel(&self, _global: &Self::Global) {}
}

pub trait Operator: Sync {
    type Global: Sync;
    type Local;

    fn init_global(&self, slots: &[SlotValue]) -> EngineResult<Self::Global>;
    fn init_local(&self, global: &Self::Global) -> Self::Local;
    fn execute(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult>;
}

pub trait Sink: Sync {
    type Global: Sync;
    type Local: Send;
    type Output;

    fn init_global(&self) -> Self::Global;
    fn init_local(&self, global: &Self::Global) -> Self::Local;
    fn sink(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult>;
    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()>;
    fn finalize(&self, global: Self::Global) -> EngineResult<Self::Output>;
}

struct EmptySource;

impl Source for EmptySource {
    type Global = ();
    type Local = ();

    fn init_global(&self, _slots: &[SlotValue]) -> EngineResult<Self::Global> {
        Ok(())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    fn next(
        &self,
        _global: &Self::Global,
        _local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        Ok(None)
    }
}

pub enum PhysicalSource {
    Scan(ScanSource),
    Empty,
    Slot(SlotSource),
}

pub enum PhysicalSink {
    Collect(CollectSink),
    Aggregate(AggregateSink),
    Sort(SortSink),
    TopN(TopNSink),
    AsofBuild(AsofBuildSink),
}

pub struct Pipeline {
    pub source: PhysicalSource,
    pub operators: Vec<PhysicalOperator>,
    pub sink: PhysicalSink,
}

impl PhysicalSource {
    fn read_slot(&self) -> Option<SlotId> {
        match self {
            Self::Slot(source) => Some(source.slot),
            Self::Scan(_) | Self::Empty => None,
        }
    }
}

impl PhysicalOperator {
    fn read_slot(&self) -> Option<SlotId> {
        match self {
            Self::Filter(_) | Self::Project(_) | Self::Limit(_) => None,
            Self::AsofProbe(op) => Some(op.build_slot),
        }
    }
}

impl PhysicalSink {
    pub fn produces_ordered(&self) -> bool {
        match self {
            Self::Sort(_) | Self::TopN(_) => true,
            Self::Collect(_) | Self::Aggregate(_) | Self::AsofBuild(_) => false,
        }
    }
}

impl Pipeline {
    fn read_slots(&self) -> impl Iterator<Item = SlotId> + '_ {
        self.source.read_slot().into_iter().chain(
            self.operators
                .iter()
                .filter_map(PhysicalOperator::read_slot),
        )
    }

    pub fn is_parallelizable(&self, upstream: &[Pipeline]) -> bool {
        match &self.source {
            PhysicalSource::Scan(_) => true,
            PhysicalSource::Empty => false,
            PhysicalSource::Slot(slot) => !upstream[slot.slot.0].sink.produces_ordered(),
        }
    }
}

impl fmt::Display for PhysicalSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scan(scan) => write!(f, "{scan}"),
            Self::Empty => write!(f, "Empty"),
            Self::Slot(source) => write!(f, "SlotSource({})", source.slot),
        }
    }
}

impl fmt::Display for PhysicalOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Filter(filter) => write!(f, "Filter: {}", filter.predicate),
            Self::Project(project) => {
                write!(f, "Project: ")?;
                for (i, (expr, field)) in project
                    .exprs
                    .iter()
                    .zip(project.schema.fields())
                    .enumerate()
                {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    expr.fmt_aliased(f, field.name())?;
                }
                Ok(())
            }
            Self::Limit(limit) => {
                write!(f, "Limit: skip {}, fetch ", limit.skip)?;
                match limit.fetch {
                    Some(n) => write!(f, "{n}"),
                    None => write!(f, "all"),
                }
            }
            Self::AsofProbe(op) => write!(f, "{op}"),
        }
    }
}

impl fmt::Display for PhysicalSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Collect(_) => write!(f, "CollectSink"),
            Self::Aggregate(sink) => write!(f, "{sink}"),
            Self::Sort(sink) => write!(f, "{sink}"),
            Self::TopN(sink) => write!(f, "{sink}"),
            Self::AsofBuild(sink) => write!(f, "{sink}"),
        }
    }
}

impl fmt::Display for Pipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.source)?;
        for op in &self.operators {
            write!(f, " → {op}")?;
        }
        write!(f, " → {}", self.sink)
    }
}

pub struct Executor {
    threads: usize,
    pool: OnceLock<WorkerPool>,
}

impl Executor {
    pub fn new(threads: usize) -> Self {
        assert!(threads > 0, "number of threads must be greater than zero");
        Self {
            threads,
            pool: OnceLock::new(),
        }
    }

    #[cfg(test)]
    pub fn has_pool(&self) -> bool {
        self.pool.get().is_some()
    }

    pub fn execute(&self, plan: PhysicalPlan) -> EngineResult<QueryResult> {
        let Some((last, rest)) = plan.pipelines.split_last() else {
            return Err(EngineError::Execution(
                "physical plan has no pipelines".to_string(),
            ));
        };
        if !matches!(last.sink, PhysicalSink::Collect(_)) {
            return Err(EngineError::Execution(
                "final pipeline must end in CollectSink".to_string(),
            ));
        }
        for (idx, pipeline) in plan.pipelines.iter().enumerate() {
            for slot in pipeline.read_slots() {
                if slot.0 >= idx {
                    return Err(EngineError::Execution(format!(
                        "pipeline {} reads slot {slot} before it has been produced",
                        SlotId(idx),
                    )));
                }
            }
        }
        let mut completed = Vec::with_capacity(rest.len());
        for (i, pipeline) in rest.iter().enumerate() {
            let pool = self.pool_for(pipeline, &plan.pipelines[..i]);
            completed.push(run(pipeline, &completed, pool)?);
        }
        let last_pool = self.pool_for(last, rest);
        let batches = run(last, &completed, last_pool)?.into_batches()?;
        Ok(QueryResult {
            schema: plan.schema,
            batches,
        })
    }

    fn pool_for(&self, pipeline: &Pipeline, upstream: &[Pipeline]) -> Option<&WorkerPool> {
        (self.threads > 1 && pipeline.is_parallelizable(upstream))
            .then(|| self.pool.get_or_init(|| WorkerPool::new(self.threads)))
    }
}

fn run(
    pipeline: &Pipeline,
    slots: &[SlotValue],
    pool: Option<&WorkerPool>,
) -> EngineResult<SlotValue> {
    match &pipeline.source {
        PhysicalSource::Scan(source) => run_sink(source, pipeline, slots, pool),
        PhysicalSource::Empty => run_sink(&EmptySource, pipeline, slots, pool),
        PhysicalSource::Slot(source) => run_sink(source, pipeline, slots, pool),
    }
}

fn run_sink<S: Source>(
    source: &S,
    pipeline: &Pipeline,
    slots: &[SlotValue],
    pool: Option<&WorkerPool>,
) -> EngineResult<SlotValue> {
    let ops = &pipeline.operators;
    match &pipeline.sink {
        PhysicalSink::Collect(sink) => {
            Ok(SlotValue::Batches(drive(source, ops, sink, slots, pool)?))
        }
        PhysicalSink::Aggregate(sink) => {
            Ok(SlotValue::Batches(drive(source, ops, sink, slots, pool)?))
        }
        PhysicalSink::Sort(sink) => Ok(SlotValue::Batches(drive(source, ops, sink, slots, pool)?)),
        PhysicalSink::TopN(sink) => Ok(SlotValue::Batches(drive(source, ops, sink, slots, pool)?)),
        PhysicalSink::AsofBuild(sink) => {
            Ok(SlotValue::AsofIndex(drive(source, ops, sink, slots, pool)?))
        }
    }
}

pub fn drive<S: Source, O: Operator, K: Sink>(
    source: &S,
    operators: &[O],
    sink: &K,
    slots: &[SlotValue],
    pool: Option<&WorkerPool>,
) -> EngineResult<K::Output> {
    let op_globals: Vec<O::Global> = operators
        .iter()
        .map(|op| op.init_global(slots))
        .collect::<EngineResult<_>>()?;
    let source_global = source.init_global(slots)?;
    let mut sink_global = sink.init_global();
    let stopped = AtomicBool::new(false);

    let run_one = || {
        PipelineWorker {
            source,
            source_global: &source_global,
            source_local: source.init_local(&source_global),
            operators,
            op_globals: &op_globals,
            op_locals: operators
                .iter()
                .zip(&op_globals)
                .map(|(op, g)| op.init_local(g))
                .collect(),
            sink,
            sink_global: &sink_global,
            sink_local: sink.init_local(&sink_global),
            stopped: &stopped,
        }
        .run()
    };

    let outcomes = match pool {
        Some(pool) => {
            let results = Mutex::new(Vec::new());
            pool.run(|_| results.lock().unwrap().push(run_one()));
            results.into_inner().unwrap()
        }
        None => vec![run_one()],
    };
    drop(source_global);

    let locals: Vec<K::Local> = outcomes.into_iter().collect::<EngineResult<_>>()?;
    for local in locals {
        sink.combine(&mut sink_global, local)?;
    }
    sink.finalize(sink_global)
}

struct PipelineWorker<'a, S: Source, O: Operator, K: Sink> {
    source: &'a S,
    source_global: &'a S::Global,
    source_local: S::Local,
    operators: &'a [O],
    op_globals: &'a [O::Global],
    op_locals: Vec<O::Local>,
    sink: &'a K,
    sink_global: &'a K::Global,
    sink_local: K::Local,
    stopped: &'a AtomicBool,
}

impl<S: Source, O: Operator, K: Sink> PipelineWorker<'_, S, O, K> {
    fn run(mut self) -> EngineResult<K::Local> {
        let outcome = self.drain();
        if outcome.is_err() {
            self.stop();
        }
        outcome.map(|()| self.sink_local)
    }

    fn drain(&mut self) -> EngineResult<()> {
        while !self.stopped.load(Ordering::Acquire) {
            let Some(batch) = self
                .source
                .next(self.source_global, &mut self.source_local)?
            else {
                break;
            };
            if self.push_from(0, batch)? {
                self.stop();
                break;
            }
        }
        Ok(())
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.source.cancel(self.source_global);
    }

    fn push_from(&mut self, op_idx: usize, batch: RecordBatch) -> EngineResult<bool> {
        if op_idx == self.operators.len() {
            return Ok(matches!(
                self.sink
                    .sink(self.sink_global, &mut self.sink_local, batch)?,
                SinkResult::Finished
            ));
        }

        loop {
            match self.operators[op_idx].execute(
                &self.op_globals[op_idx],
                &mut self.op_locals[op_idx],
                &batch,
            )? {
                OperatorResult::NeedMoreInput(None) => return Ok(false),
                OperatorResult::NeedMoreInput(Some(out)) => {
                    return self.push_from(op_idx + 1, out);
                }
                OperatorResult::HaveMoreOutput(out) => {
                    if self.push_from(op_idx + 1, out)? {
                        return Ok(true);
                    }
                }
                OperatorResult::Finished(out) => {
                    if let Some(out) = out {
                        self.push_from(op_idx + 1, out)?;
                    }
                    return Ok(true);
                }
            }
        }
    }
}
