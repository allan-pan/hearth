//! Vectorized push-based pipeline driver, operators, and expression evaluation.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use arrow::record_batch::RecordBatch;

use crate::QueryResult;
use crate::error::{EngineError, EngineResult};
use crate::physical::PhysicalPlan;

mod aggregate;
mod eval;
mod filter;
mod limit;
mod pool;
mod project;
mod result;
mod scan;
mod sort;
#[cfg(test)]
mod tests;

pub use aggregate::AggregateSink;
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

pub enum SlotValue {
    Batches(Vec<RecordBatch>),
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
        let SlotValue::Batches(batches) = &slots[self.slot.0];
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
}

pub enum OperatorGlobal {
    Stateless,
    Limit(limit::LimitGlobal),
}

impl Operator for PhysicalOperator {
    type Global = OperatorGlobal;
    type Local = ();

    fn init_global(&self) -> Self::Global {
        match self {
            Self::Filter(_) | Self::Project(_) => OperatorGlobal::Stateless,
            Self::Limit(op) => OperatorGlobal::Limit(op.init_global()),
        }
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

    fn init_global(&self) -> Self::Global;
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
}

pub struct Pipeline {
    pub source: PhysicalSource,
    pub operators: Vec<PhysicalOperator>,
    pub sink: PhysicalSink,
}

impl PhysicalSink {
    pub fn produces_ordered(&self) -> bool {
        match self {
            Self::Sort(_) | Self::TopN(_) => true,
            Self::Collect(_) | Self::Aggregate(_) => false,
        }
    }
}

impl Pipeline {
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
            Self::Slot(source) => write!(f, "SlotSource(P{})", source.slot.0 + 1),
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
        let mut completed = Vec::with_capacity(rest.len());
        for (i, pipeline) in rest.iter().enumerate() {
            let pool = self.pool_for(pipeline, &plan.pipelines[..i]);
            completed.push(run(pipeline, &completed, pool)?);
        }
        let last_pool = self.pool_for(last, rest);
        let SlotValue::Batches(batches) = run(last, &completed, last_pool)?;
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
    match &pipeline.sink {
        PhysicalSink::Collect(sink) => Ok(SlotValue::Batches(drive(
            source,
            &pipeline.operators,
            sink,
            slots,
            pool,
        )?)),
        PhysicalSink::Aggregate(sink) => Ok(SlotValue::Batches(drive(
            source,
            &pipeline.operators,
            sink,
            slots,
            pool,
        )?)),
        PhysicalSink::Sort(sink) => Ok(SlotValue::Batches(drive(
            source,
            &pipeline.operators,
            sink,
            slots,
            pool,
        )?)),
        PhysicalSink::TopN(sink) => Ok(SlotValue::Batches(drive(
            source,
            &pipeline.operators,
            sink,
            slots,
            pool,
        )?)),
    }
}

pub fn drive<S: Source, O: Operator, K: Sink>(
    source: &S,
    operators: &[O],
    sink: &K,
    slots: &[SlotValue],
    pool: Option<&WorkerPool>,
) -> EngineResult<K::Output> {
    let source_global = source.init_global(slots)?;
    let op_globals: Vec<O::Global> = operators.iter().map(Operator::init_global).collect();
    let mut sink_global = sink.init_global();
    let stopped = AtomicBool::new(false);

    if let Some(pool) = pool {
        let results = Mutex::new(Vec::new());
        pool.run(|_| {
            let outcome = run_worker(
                source,
                &source_global,
                operators,
                &op_globals,
                sink,
                &sink_global,
                &stopped,
            );
            if outcome.is_err() {
                stopped.store(true, Ordering::Release);
                source.cancel(&source_global);
            }
            results.lock().unwrap().push(outcome);
        });
        drop(source_global);

        let locals: Vec<K::Local> = results
            .into_inner()
            .unwrap()
            .into_iter()
            .collect::<EngineResult<_>>()?;
        for local in locals {
            sink.combine(&mut sink_global, local)?;
        }
    } else {
        let outcome = run_worker(
            source,
            &source_global,
            operators,
            &op_globals,
            sink,
            &sink_global,
            &stopped,
        );
        drop(source_global);
        sink.combine(&mut sink_global, outcome?)?;
    }

    sink.finalize(sink_global)
}

#[allow(clippy::too_many_arguments)]
fn run_worker<S: Source, O: Operator, K: Sink>(
    source: &S,
    source_global: &S::Global,
    operators: &[O],
    op_globals: &[O::Global],
    sink: &K,
    sink_global: &K::Global,
    stopped: &AtomicBool,
) -> EngineResult<K::Local> {
    let mut source_local = source.init_local(source_global);
    let mut op_locals: Vec<O::Local> = operators
        .iter()
        .zip(op_globals)
        .map(|(op, g)| op.init_local(g))
        .collect();
    let mut sink_local = sink.init_local(sink_global);

    while !stopped.load(Ordering::Acquire) {
        let Some(batch) = source.next(source_global, &mut source_local)? else {
            break;
        };
        let finished = push_from(
            0,
            operators,
            op_globals,
            &mut op_locals,
            sink,
            sink_global,
            &mut sink_local,
            batch,
        )?;
        if finished {
            stopped.store(true, Ordering::Release);
            source.cancel(source_global);
            break;
        }
    }
    Ok(sink_local)
}

#[allow(clippy::too_many_arguments)]
fn push_from<O: Operator, K: Sink>(
    op_idx: usize,
    operators: &[O],
    op_globals: &[O::Global],
    op_locals: &mut [O::Local],
    sink: &K,
    sink_global: &K::Global,
    sink_local: &mut K::Local,
    batch: RecordBatch,
) -> EngineResult<bool> {
    if op_idx == operators.len() {
        return Ok(matches!(
            sink.sink(sink_global, sink_local, batch)?,
            SinkResult::Finished
        ));
    }

    loop {
        match operators[op_idx].execute(&op_globals[op_idx], &mut op_locals[op_idx], &batch)? {
            OperatorResult::NeedMoreInput(None) => return Ok(false),
            OperatorResult::NeedMoreInput(Some(out)) => {
                return push_from(
                    op_idx + 1,
                    operators,
                    op_globals,
                    op_locals,
                    sink,
                    sink_global,
                    sink_local,
                    out,
                );
            }
            OperatorResult::HaveMoreOutput(out) => {
                let finished = push_from(
                    op_idx + 1,
                    operators,
                    op_globals,
                    op_locals,
                    sink,
                    sink_global,
                    sink_local,
                    out,
                )?;
                if finished {
                    return Ok(true);
                }
            }
            OperatorResult::Finished(out) => {
                if let Some(out) = out {
                    push_from(
                        op_idx + 1,
                        operators,
                        op_globals,
                        op_locals,
                        sink,
                        sink_global,
                        sink_local,
                        out,
                    )?;
                }
                return Ok(true);
            }
        }
    }
}
