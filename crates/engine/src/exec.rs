//! Vectorized push-based pipeline driver, operators, and expression evaluation.

use std::any::Any;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use tokio::task::JoinSet;

use crate::QueryResult;
use crate::error::{EngineError, EngineResult};
use crate::physical::PhysicalPlan;

mod aggregate;
mod asof;
#[cfg(test)]
mod driver_tests;
mod eval;
mod filter;
mod hash_table;
mod limit;
mod project;
mod result;
mod scan;
mod sort;
mod streaming_agg;
mod streaming_asof;
#[cfg(test)]
mod tests;

pub use aggregate::AggregateSink;
pub use asof::{AsofBuildSink, AsofIndex, AsofProbeOp};
pub use eval::evaluate_constant;
pub use filter::FilterOp;
pub use limit::LimitOp;
pub use project::ProjectOp;
pub use result::CollectSink;
pub use scan::{OrderedScanSource, ScanSource};
pub use sort::{SortSink, TopNSink};
pub use streaming_agg::{StreamingAggMode, StreamingAggregateSink};
pub use streaming_asof::{
    AsofInputOp, AsofScanInput, StreamingAsofConfig, StreamingAsofMode, StreamingAsofSource,
};

const DEFAULT_BATCH_SIZE: usize = 8_192;

#[derive(Clone)]
pub struct ExecContext {
    pub runtime: Arc<StorageRuntime>,
    pub memory_limit: Option<usize>,
    pub spill_dir: Option<PathBuf>,
    pub enable_runtime_filters: bool,
}

impl ExecContext {
    pub fn new(runtime: Arc<StorageRuntime>) -> Self {
        Self {
            runtime,
            memory_limit: None,
            spill_dir: None,
            enable_runtime_filters: true,
        }
    }
}

#[cfg(test)]
pub(crate) fn test_context() -> ExecContext {
    static RT: std::sync::OnceLock<Arc<StorageRuntime>> = std::sync::OnceLock::new();
    let rt = RT
        .get_or_init(|| Arc::new(StorageRuntime::new(1).expect("test runtime")))
        .clone();
    ExecContext::new(rt)
}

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

    async fn init_global(
        &self,
        slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Global> {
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

    fn init_local(&self, _global: &Self::Global, _worker_id: usize) -> Self::Local {}

    async fn next(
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

    fn init_global(
        &self,
        slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(match self {
            Self::Filter(_) | Self::Project(_) => OperatorGlobal::Stateless,
            Self::Limit(op) => OperatorGlobal::Limit(op.init_global()),
            Self::AsofProbe(op) => OperatorGlobal::AsofProbe(op.init_global(slots)?),
        })
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    async fn execute(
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

/// Pull-based pipeline source driven by [`drive_async`].
///
/// `drive_async` calls [`Source::init_global`] once with the exact `worker_count` (`>= 1`) it will
/// spawn, then calls [`Source::init_local`] once per worker with a unique `worker_id` in
/// `0..worker_count` (possibly concurrently and in arbitrary order). Completed worker locals are
/// later combined into the sink in strict `0..worker_count` order.
pub trait Source: Send + Sync + 'static {
    type Global: Send + Sync + 'static;
    type Local: Send + 'static;

    fn init_global(
        &self,
        slots: &[SlotValue],
        ctx: &ExecContext,
        worker_count: usize,
    ) -> impl Future<Output = EngineResult<Self::Global>> + Send;
    fn init_local(&self, global: &Self::Global, worker_id: usize) -> Self::Local;
    fn next(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
    ) -> impl Future<Output = EngineResult<Option<RecordBatch>>> + Send;
    fn cancel(&self, _global: &Self::Global) {}
}

pub trait Operator: Send + Sync + 'static {
    type Global: Send + Sync + 'static;
    type Local: Send + 'static;

    fn init_global(
        &self,
        slots: &[SlotValue],
        ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<Self::Global>;
    fn init_local(&self, global: &Self::Global) -> Self::Local;
    fn execute(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
        input: &RecordBatch,
    ) -> impl Future<Output = EngineResult<OperatorResult>> + Send;
}

pub trait Sink: Send + Sync + 'static {
    type Global: Send + Sync + 'static;
    type Local: Send + 'static;
    type Output: Send + 'static;

    fn init_global(&self, ctx: &ExecContext, worker_count: usize) -> EngineResult<Self::Global>;
    fn init_local(&self, global: &Self::Global) -> Self::Local;
    fn sink(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> impl Future<Output = EngineResult<SinkResult>> + Send;
    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()>;
    fn finalize(
        &self,
        global: Self::Global,
        ctx: &ExecContext,
        worker_count: usize,
    ) -> impl Future<Output = EngineResult<Self::Output>> + Send;
}

struct EmptySource;

impl Source for EmptySource {
    type Global = ();
    type Local = ();

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(())
    }

    fn init_local(&self, _global: &Self::Global, _worker_id: usize) -> Self::Local {}

    async fn next(
        &self,
        _global: &Self::Global,
        _local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        Ok(None)
    }
}

pub enum PhysicalSource {
    Scan(ScanSource),
    OrderedScan(OrderedScanSource),
    StreamingAsof(Box<StreamingAsofSource>),
    Empty,
    Slot(SlotSource),
}

pub enum PhysicalSink {
    Collect(CollectSink),
    Aggregate(AggregateSink),
    StreamingAggregate(StreamingAggregateSink),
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
            Self::Scan(_) | Self::OrderedScan(_) | Self::StreamingAsof(_) | Self::Empty => None,
        }
    }

    pub(crate) fn predicate_mut(&mut self) -> Option<&mut storage::scan::Predicate> {
        match self {
            Self::Scan(scan) => Some(&mut scan.predicate),
            Self::OrderedScan(scan) => Some(&mut scan.predicate),
            Self::StreamingAsof(_) | Self::Slot(_) | Self::Empty => None,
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

/// How a pipeline's workers partition an ordered stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderedPartitioning {
    /// Runs on a single worker; no group or ordering boundary can split across workers.
    SingleWorker,
    /// Runs on parallel key-range workers aligned to [`storage::ordered::SplitAlignment`].
    KeyRange(storage::ordered::SplitAlignment),
    /// Unordered source (parallel file scan or unordered upstream slot).
    Unordered,
}

pub(crate) fn ordered_partitioning(
    source: &PhysicalSource,
    operators: &[PhysicalOperator],
    upstream: &[Pipeline],
) -> OrderedPartitioning {
    let has_limit = operators
        .iter()
        .any(|op| matches!(op, PhysicalOperator::Limit(_)));
    match source {
        PhysicalSource::Scan(_) => OrderedPartitioning::Unordered,
        PhysicalSource::Empty => OrderedPartitioning::SingleWorker,
        // LimitOp shares a single global counter across workers, so an ordered pipeline with
        // Limit must stay single-worker to preserve global prefix semantics.
        PhysicalSource::OrderedScan(scan) => {
            if has_limit {
                OrderedPartitioning::SingleWorker
            } else {
                OrderedPartitioning::KeyRange(scan.alignment)
            }
        }
        PhysicalSource::StreamingAsof(asof) => {
            if !asof.supports_parallel() || has_limit {
                OrderedPartitioning::SingleWorker
            } else {
                OrderedPartitioning::KeyRange(asof.alignment())
            }
        }
        PhysicalSource::Slot(slot) => {
            if upstream
                .get(slot.slot.0)
                .is_some_and(|p| p.produces_ordered(&upstream[..slot.slot.0]))
            {
                OrderedPartitioning::SingleWorker
            } else {
                OrderedPartitioning::Unordered
            }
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

    fn has_limit(&self) -> bool {
        self.operators
            .iter()
            .any(|op| matches!(op, PhysicalOperator::Limit(_)))
    }

    fn requires_ordered_input(&self) -> bool {
        matches!(
            self.sink,
            PhysicalSink::Collect(_) | PhysicalSink::StreamingAggregate(_)
        ) || self.has_limit()
    }

    pub fn produces_ordered(&self, upstream: &[Pipeline]) -> bool {
        match &self.sink {
            PhysicalSink::Sort(_) | PhysicalSink::TopN(_) | PhysicalSink::StreamingAggregate(_) => {
                true
            }
            PhysicalSink::Collect(_) => match &self.source {
                PhysicalSource::OrderedScan(_) | PhysicalSource::StreamingAsof(_) => true,
                PhysicalSource::Slot(slot) => upstream
                    .get(slot.slot.0)
                    .is_some_and(|p| p.produces_ordered(&upstream[..slot.slot.0])),
                PhysicalSource::Scan(_) | PhysicalSource::Empty => false,
            },
            PhysicalSink::Aggregate(_) | PhysicalSink::AsofBuild(_) => false,
        }
    }

    pub fn is_parallelizable(&self, upstream: &[Pipeline]) -> bool {
        match ordered_partitioning(&self.source, &self.operators, upstream) {
            OrderedPartitioning::Unordered | OrderedPartitioning::KeyRange(_) => true,
            OrderedPartitioning::SingleWorker => {
                matches!(self.source, PhysicalSource::Slot(_)) && !self.requires_ordered_input()
            }
        }
    }
}

impl fmt::Display for PhysicalSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scan(scan) => write!(f, "{scan}"),
            Self::OrderedScan(scan) => write!(f, "{scan}"),
            Self::StreamingAsof(asof) => write!(f, "{asof}"),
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
            Self::StreamingAggregate(sink) => write!(f, "{sink}"),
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

pub async fn execute_async(
    plan: PhysicalPlan,
    ctx: &ExecContext,
    threads: usize,
) -> EngineResult<QueryResult> {
    assert!(threads > 0, "number of threads must be greater than zero");
    let Some(last) = plan.pipelines.last() else {
        return Err(EngineError::Execution(
            "physical plan has no pipelines".to_string(),
        ));
    };
    if !matches!(last.sink, PhysicalSink::Collect(_)) {
        return Err(EngineError::Execution(
            "final pipeline must end in CollectSink".to_string(),
        ));
    }

    let mut worker_counts = Vec::with_capacity(plan.pipelines.len());
    for (idx, pipeline) in plan.pipelines.iter().enumerate() {
        for slot in pipeline.read_slots() {
            if slot.0 >= idx {
                return Err(EngineError::Execution(format!(
                    "pipeline {} reads slot {slot} before it has been produced",
                    SlotId(idx),
                )));
            }
        }
        let workers = if pipeline.is_parallelizable(&plan.pipelines[..idx]) {
            threads
        } else {
            1
        };
        worker_counts.push(workers);
    }

    let mut completed = Vec::with_capacity(plan.pipelines.len() - 1);
    let mut iter = plan.pipelines.into_iter().zip(worker_counts);
    let (last_pipeline, last_workers) = iter.next_back().expect("validated non-empty above");
    for (pipeline, worker_count) in iter {
        completed.push(run_async(pipeline, &completed, ctx, worker_count).await?);
    }
    let batches = run_async(last_pipeline, &completed, ctx, last_workers)
        .await?
        .into_batches()?;
    Ok(QueryResult {
        schema: plan.schema,
        batches,
    })
}

async fn run_async(
    pipeline: Pipeline,
    slots: &[SlotValue],
    ctx: &ExecContext,
    worker_count: usize,
) -> EngineResult<SlotValue> {
    let ops = pipeline.operators;
    match pipeline.source {
        PhysicalSource::Scan(source) => {
            run_sink_async(source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::OrderedScan(source) => {
            run_sink_async(source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::StreamingAsof(source) => {
            run_sink_async(*source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::Empty => {
            run_sink_async(EmptySource, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::Slot(source) => {
            run_sink_async(source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
    }
}

async fn run_sink_async<S: Source>(
    source: S,
    ops: Vec<PhysicalOperator>,
    sink: PhysicalSink,
    slots: &[SlotValue],
    ctx: &ExecContext,
    worker_count: usize,
) -> EngineResult<SlotValue> {
    match sink {
        PhysicalSink::Collect(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::Aggregate(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::StreamingAggregate(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::Sort(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::TopN(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::AsofBuild(sink) => Ok(SlotValue::AsofIndex(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
    }
}

struct SharedPipeline<S: Source, O: Operator, K: Sink> {
    source: S,
    source_global: S::Global,
    operators: Vec<O>,
    op_globals: Vec<O::Global>,
    sink: K,
    sink_global: K::Global,
    stopped: AtomicBool,
}

impl<S: Source, O: Operator, K: Sink> SharedPipeline<S, O, K> {
    fn stop(&self) {
        if !self.stopped.swap(true, Ordering::AcqRel) {
            self.source.cancel(&self.source_global);
        }
    }
}

struct WorkerGroup<'a, S: Source, O: Operator, K: Sink> {
    shared: &'a SharedPipeline<S, O, K>,
    join_set: JoinSet<EngineResult<(usize, K::Local)>>,
    aborted: bool,
}

impl<S: Source, O: Operator, K: Sink> WorkerGroup<'_, S, O, K> {
    fn abort(&mut self) {
        if !self.aborted {
            self.aborted = true;
            self.shared.stop();
            self.join_set.abort_all();
        }
    }
}

impl<S: Source, O: Operator, K: Sink> Drop for WorkerGroup<'_, S, O, K> {
    fn drop(&mut self) {
        if !self.join_set.is_empty() {
            self.abort();
        }
    }
}

enum WorkerOutcome<L> {
    Ok(Vec<Option<L>>),
    Err(EngineError),
    Panic(Box<dyn Any + Send>),
}

pub async fn drive_async<S: Source, O: Operator, K: Sink>(
    source: S,
    operators: Vec<O>,
    sink: K,
    slots: &[SlotValue],
    ctx: &ExecContext,
    worker_count: usize,
) -> EngineResult<K::Output> {
    assert!(worker_count > 0, "worker_count must be greater than zero");
    let op_globals: Vec<O::Global> = operators
        .iter()
        .map(|op| op.init_global(slots, ctx, worker_count))
        .collect::<EngineResult<_>>()?;
    let sink_global = sink.init_global(ctx, worker_count)?;
    let source_global = source.init_global(slots, ctx, worker_count).await?;
    let shared = Arc::new(SharedPipeline {
        source,
        source_global,
        operators,
        op_globals,
        sink,
        sink_global,
        stopped: AtomicBool::new(false),
    });

    let outcome = {
        let mut group = WorkerGroup {
            shared: &shared,
            join_set: JoinSet::new(),
            aborted: false,
        };
        for worker_id in 0..worker_count {
            let shared = shared.clone();
            group.join_set.spawn_on(
                async move {
                    let local = PipelineWorker::new(&shared, worker_id).run().await?;
                    Ok((worker_id, local))
                },
                ctx.runtime.handle(),
            );
        }

        let mut locals = Vec::with_capacity(worker_count);
        locals.resize_with(worker_count, || None);
        let mut outcome = WorkerOutcome::Ok(locals);
        while let Some(joined) = group.join_set.join_next().await {
            match joined {
                Ok(Ok((worker_id, local))) => {
                    if let WorkerOutcome::Ok(locals) = &mut outcome {
                        assert!(
                            locals[worker_id].replace(local).is_none(),
                            "duplicate completion for worker {worker_id}"
                        );
                    }
                }
                Ok(Err(err)) => {
                    group.abort();
                    if matches!(outcome, WorkerOutcome::Ok(_)) {
                        outcome = WorkerOutcome::Err(err);
                    }
                }
                Err(join_err) => {
                    group.abort();
                    if join_err.is_panic() {
                        if !matches!(outcome, WorkerOutcome::Panic(_)) {
                            outcome = WorkerOutcome::Panic(join_err.into_panic());
                        }
                    } else if matches!(outcome, WorkerOutcome::Ok(_)) {
                        outcome = WorkerOutcome::Err(EngineError::Execution(format!(
                            "worker task failed: {join_err}"
                        )));
                    }
                }
            }
        }
        outcome
    };

    let locals = match outcome {
        WorkerOutcome::Ok(locals) => locals,
        WorkerOutcome::Err(err) => return Err(err),
        WorkerOutcome::Panic(panic) => std::panic::resume_unwind(panic),
    };

    let SharedPipeline {
        sink,
        mut sink_global,
        ..
    } = Arc::into_inner(shared).expect("all worker tasks finished");

    let finalize_ctx = ctx.clone();
    let mut finalize = JoinSet::new();
    finalize.spawn_on(
        async move {
            for local in locals {
                let local = local.expect("every spawned worker completed");
                sink.combine(&mut sink_global, local)?;
            }
            sink.finalize(sink_global, &finalize_ctx, worker_count)
                .await
        },
        ctx.runtime.handle(),
    );
    match finalize
        .join_next()
        .await
        .expect("finalize task was spawned")
    {
        Ok(result) => result,
        Err(join_err) if join_err.is_panic() => std::panic::resume_unwind(join_err.into_panic()),
        Err(join_err) => Err(EngineError::Execution(format!(
            "finalize task failed: {join_err}"
        ))),
    }
}

struct PipelineWorker<'a, S: Source, O: Operator, K: Sink> {
    shared: &'a SharedPipeline<S, O, K>,
    source_local: S::Local,
    op_locals: Vec<O::Local>,
    sink_local: K::Local,
    push_stack: Vec<(usize, RecordBatch)>,
}

impl<'a, S: Source, O: Operator, K: Sink> PipelineWorker<'a, S, O, K> {
    fn new(shared: &'a SharedPipeline<S, O, K>, worker_id: usize) -> Self {
        let source_local = shared.source.init_local(&shared.source_global, worker_id);
        let op_locals = shared
            .operators
            .iter()
            .zip(&shared.op_globals)
            .map(|(op, g)| op.init_local(g))
            .collect();
        let sink_local = shared.sink.init_local(&shared.sink_global);
        let push_stack = Vec::with_capacity(shared.operators.len() + 1);
        Self {
            shared,
            source_local,
            op_locals,
            sink_local,
            push_stack,
        }
    }

    async fn run(mut self) -> EngineResult<K::Local> {
        let outcome = self.drain().await;
        if outcome.is_err() {
            self.shared.stop();
        }
        outcome.map(|()| self.sink_local)
    }

    async fn drain(&mut self) -> EngineResult<()> {
        while !self.shared.stopped.load(Ordering::Acquire) {
            let Some(batch) = self
                .shared
                .source
                .next(&self.shared.source_global, &mut self.source_local)
                .await?
            else {
                break;
            };
            if self.shared.stopped.load(Ordering::Acquire) {
                break;
            }
            if self.push_batch(batch).await? {
                self.shared.stop();
                break;
            }
            tokio::task::consume_budget().await;
        }
        Ok(())
    }

    async fn push_batch(&mut self, batch: RecordBatch) -> EngineResult<bool> {
        self.push_stack.clear();
        self.push_stack.push((0, batch));
        let mut finished = false;

        while let Some((op_idx, batch)) = self.push_stack.pop() {
            if op_idx == self.shared.operators.len() {
                if matches!(
                    self.shared
                        .sink
                        .sink(&self.shared.sink_global, &mut self.sink_local, batch)
                        .await?,
                    SinkResult::Finished
                ) {
                    self.push_stack.clear();
                    return Ok(true);
                }
                continue;
            }

            match self.shared.operators[op_idx]
                .execute(
                    &self.shared.op_globals[op_idx],
                    &mut self.op_locals[op_idx],
                    &batch,
                )
                .await?
            {
                OperatorResult::NeedMoreInput(None) => {}
                OperatorResult::NeedMoreInput(Some(out)) => {
                    self.push_stack.push((op_idx + 1, out));
                }
                OperatorResult::HaveMoreOutput(out) => {
                    self.push_stack.push((op_idx, batch));
                    self.push_stack.push((op_idx + 1, out));
                    tokio::task::consume_budget().await;
                }
                OperatorResult::Finished(opt_out) => {
                    finished = true;
                    self.push_stack.clear();
                    if let Some(out) = opt_out {
                        self.push_stack.push((op_idx + 1, out));
                    }
                }
            }
        }
        Ok(finished)
    }
}
