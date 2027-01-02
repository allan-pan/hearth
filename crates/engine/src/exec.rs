//! Vectorized push-based pipeline driver, operators, and expression evaluation.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;

use crate::error::{EngineError, EngineResult};

mod aggregate;
mod asof;
mod driver;
#[cfg(test)]
mod driver_tests;
mod eval;
mod filter;
#[cfg(test)]
mod flush_tests;
mod hash_table;
mod join;
mod limit;
mod project;
mod result;
mod scan;
#[cfg(test)]
mod scan_rf_tests;
mod sort;
mod spill;
mod streaming_agg;
mod streaming_asof;
#[cfg(test)]
mod tests;

pub use aggregate::AggregateSink;
pub use asof::{AsofBuildSink, AsofIndex, AsofProbeOp};
#[cfg(test)]
pub use driver::drive_async;
pub use driver::execute_async;
#[cfg(test)]
use driver::run_async;
pub use eval::evaluate_constant;
pub use filter::FilterOp;
pub(crate) use join::RuntimeFilterDemand;
pub use join::{HashBuildSink, HashBuildState, HashProbeOp, RuntimeFilterSpec};
pub use limit::LimitOp;
pub use project::ProjectOp;
pub use result::CollectSink;
pub use scan::{OrderedScanSource, ScanSource};
pub use sort::{SortSink, TopNSink};
pub use streaming_agg::{StreamingAggMode, StreamingAggregateSink};
pub use streaming_asof::{
    AsofInputOp, AsofScanInput, StreamingAsofConfig, StreamingAsofMode, StreamingAsofSource,
};

pub(crate) const DEFAULT_BATCH_SIZE: usize = 8_192;

pub(crate) fn and_scan_predicate(
    existing: &mut storage::scan::Predicate,
    added: storage::scan::Predicate,
) {
    use storage::scan::Predicate;

    if matches!(added, Predicate::True) {
        return;
    }
    match existing {
        Predicate::True => *existing = added,
        Predicate::And(parts) => match added {
            Predicate::And(more) => parts.extend(more),
            other => parts.push(other),
        },
        _ => {
            let prev = std::mem::replace(existing, Predicate::True);
            let mut parts = vec![prev];
            match added {
                Predicate::And(more) => parts.extend(more),
                other => parts.push(other),
            }
            *existing = Predicate::And(parts);
        }
    }
}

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

#[cfg(test)]
pub(super) fn int_batch(values: &[i64]) -> RecordBatch {
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values.to_vec()))]).unwrap()
}

#[cfg(test)]
pub(super) fn collect_values(batches: &[RecordBatch]) -> Vec<i64> {
    use arrow::array::Int64Array;

    batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect()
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
    HashBuild(Arc<HashBuildState>),
}

impl SlotValue {
    fn kind(&self) -> &'static str {
        match self {
            Self::Batches(_) => "Batches",
            Self::AsofIndex(_) => "AsofIndex",
            Self::HashBuild(_) => "HashBuild",
        }
    }

    pub fn as_batches(&self) -> EngineResult<&[RecordBatch]> {
        match self {
            Self::Batches(batches) => Ok(batches),
            other => Err(EngineError::Execution(format!(
                "expected Batches in slot, found {}",
                other.kind()
            ))),
        }
    }

    pub fn into_batches(self) -> EngineResult<Vec<RecordBatch>> {
        match self {
            Self::Batches(batches) => Ok(batches),
            other => Err(EngineError::Execution(format!(
                "expected Batches in slot, found {}",
                other.kind()
            ))),
        }
    }

    pub fn as_asof_index(&self) -> EngineResult<&Arc<AsofIndex>> {
        match self {
            Self::AsofIndex(index) => Ok(index),
            other => Err(EngineError::Execution(format!(
                "expected AsofIndex in slot, found {}",
                other.kind()
            ))),
        }
    }

    pub fn as_hash_build(&self) -> EngineResult<&Arc<HashBuildState>> {
        match self {
            Self::HashBuild(state) => Ok(state),
            other => Err(EngineError::Execution(format!(
                "expected HashBuild in slot, found {}",
                other.kind()
            ))),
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
    HashProbe(HashProbeOp),
}

pub enum OperatorGlobal {
    Stateless,
    Limit(limit::LimitGlobal),
    AsofProbe(Arc<AsofIndex>),
    HashProbe(Box<join::ProbeGlobal>),
}

pub enum OperatorLocal {
    Stateless,
    HashProbe(Box<join::ProbeLocal>),
}

impl Operator for PhysicalOperator {
    type Global = OperatorGlobal;
    type Local = OperatorLocal;

    fn init_global(
        &self,
        slots: &[SlotValue],
        ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(match self {
            Self::Filter(_) | Self::Project(_) => OperatorGlobal::Stateless,
            Self::Limit(op) => OperatorGlobal::Limit(op.init_global()),
            Self::AsofProbe(op) => OperatorGlobal::AsofProbe(op.init_global(slots)?),
            Self::HashProbe(op) => {
                OperatorGlobal::HashProbe(Box::new(op.init_global(slots, ctx, worker_count)?))
            }
        })
    }

    fn init_local(&self, global: &Self::Global) -> Self::Local {
        match (self, global) {
            (Self::Filter(_) | Self::Project(_), OperatorGlobal::Stateless)
            | (Self::Limit(_), OperatorGlobal::Limit(_))
            | (Self::AsofProbe(_), OperatorGlobal::AsofProbe(_)) => OperatorLocal::Stateless,
            (Self::HashProbe(op), OperatorGlobal::HashProbe(state)) => {
                OperatorLocal::HashProbe(Box::new(op.init_local(state)))
            }
            _ => unreachable!("operator and global state always match"),
        }
    }

    async fn execute(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        match (self, global, local) {
            (Self::Filter(op), OperatorGlobal::Stateless, OperatorLocal::Stateless) => {
                op.execute(input)
            }
            (Self::Project(op), OperatorGlobal::Stateless, OperatorLocal::Stateless) => {
                op.execute(input)
            }
            (Self::Limit(_), OperatorGlobal::Limit(state), OperatorLocal::Stateless) => {
                Ok(state.execute(input))
            }
            (Self::AsofProbe(op), OperatorGlobal::AsofProbe(index), OperatorLocal::Stateless) => {
                op.execute(index, input)
            }
            (
                Self::HashProbe(op),
                OperatorGlobal::HashProbe(state),
                OperatorLocal::HashProbe(local),
            ) => op.execute(state, local, input).await,
            _ => unreachable!("operator, global, and local state always match"),
        }
    }

    async fn flush(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<FlushResult> {
        match (self, global, local) {
            (
                Self::Filter(_) | Self::Project(_),
                OperatorGlobal::Stateless,
                OperatorLocal::Stateless,
            )
            | (Self::Limit(_), OperatorGlobal::Limit(_), OperatorLocal::Stateless)
            | (Self::AsofProbe(_), OperatorGlobal::AsofProbe(_), OperatorLocal::Stateless) => {
                Ok(FlushResult::Done(None))
            }
            (
                Self::HashProbe(op),
                OperatorGlobal::HashProbe(state),
                OperatorLocal::HashProbe(local),
            ) => op.flush(state, local).await,
            _ => unreachable!("operator, global, and local state always match"),
        }
    }

    fn cancel(&self, global: &Self::Global) {
        match (self, global) {
            (Self::Filter(_) | Self::Project(_), OperatorGlobal::Stateless)
            | (Self::Limit(_), OperatorGlobal::Limit(_))
            | (Self::AsofProbe(_), OperatorGlobal::AsofProbe(_)) => {}
            (Self::HashProbe(op), OperatorGlobal::HashProbe(state)) => op.cancel(state),
            _ => unreachable!("operator and global state always match"),
        }
    }
}

pub enum OperatorResult {
    NeedMoreInput(Option<RecordBatch>),
    HaveMoreOutput(RecordBatch),
    Finished(Option<RecordBatch>),
}

pub enum FlushResult {
    Done(Option<RecordBatch>),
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
    fn flush(
        &self,
        _global: &Self::Global,
        _local: &mut Self::Local,
    ) -> impl Future<Output = EngineResult<FlushResult>> + Send {
        async { Ok(FlushResult::Done(None)) }
    }
    fn cancel(&self, _global: &Self::Global) {}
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
    HashBuild(HashBuildSink),
}

pub struct Pipeline {
    pub source: PhysicalSource,
    pub operators: Vec<PhysicalOperator>,
    pub sink: PhysicalSink,
}

impl PhysicalSource {
    fn read_slots(&self) -> Vec<SlotId> {
        match self {
            Self::Slot(source) => vec![source.slot],
            Self::Scan(scan) => scan
                .runtime_filters
                .iter()
                .map(|rf| rf.build_slot)
                .collect(),
            Self::OrderedScan(_) | Self::StreamingAsof(_) | Self::Empty => Vec::new(),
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
            Self::HashProbe(op) => Some(op.build_slot),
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

struct StreamOrder {
    partitioning: OrderedPartitioning,
    pinned_single_worker: bool,
}

fn stream_order(
    source: &PhysicalSource,
    operators: &[PhysicalOperator],
    upstream: &[Pipeline],
) -> StreamOrder {
    let mut state = match source {
        PhysicalSource::Scan(_) => StreamOrder {
            partitioning: OrderedPartitioning::Unordered,
            pinned_single_worker: false,
        },
        PhysicalSource::Empty => StreamOrder {
            partitioning: OrderedPartitioning::Unordered,
            pinned_single_worker: true,
        },
        PhysicalSource::OrderedScan(scan) => StreamOrder {
            partitioning: OrderedPartitioning::KeyRange(scan.alignment),
            pinned_single_worker: false,
        },
        PhysicalSource::StreamingAsof(asof) => {
            if asof.supports_parallel() {
                StreamOrder {
                    partitioning: OrderedPartitioning::KeyRange(asof.alignment()),
                    pinned_single_worker: false,
                }
            } else {
                StreamOrder {
                    partitioning: OrderedPartitioning::SingleWorker,
                    pinned_single_worker: true,
                }
            }
        }
        PhysicalSource::Slot(slot) => {
            if upstream
                .get(slot.slot.0)
                .is_some_and(|p| p.produces_ordered(&upstream[..slot.slot.0]))
            {
                StreamOrder {
                    partitioning: OrderedPartitioning::SingleWorker,
                    pinned_single_worker: false,
                }
            } else {
                StreamOrder {
                    partitioning: OrderedPartitioning::Unordered,
                    pinned_single_worker: false,
                }
            }
        }
    };

    for op in operators {
        match op {
            PhysicalOperator::Filter(_)
            | PhysicalOperator::Project(_)
            | PhysicalOperator::AsofProbe(_) => {}
            PhysicalOperator::Limit(_) => {
                if state.partitioning != OrderedPartitioning::Unordered {
                    state.partitioning = OrderedPartitioning::SingleWorker;
                    state.pinned_single_worker = true;
                }
            }
            PhysicalOperator::HashProbe(_) => {
                state.partitioning = OrderedPartitioning::Unordered;
            }
        }
    }

    state
}

pub(crate) fn ordered_partitioning(
    source: &PhysicalSource,
    operators: &[PhysicalOperator],
    upstream: &[Pipeline],
) -> OrderedPartitioning {
    stream_order(source, operators, upstream).partitioning
}

impl Pipeline {
    fn read_slots(&self) -> impl Iterator<Item = SlotId> + '_ {
        self.source.read_slots().into_iter().chain(
            self.operators
                .iter()
                .filter_map(PhysicalOperator::read_slot),
        )
    }

    pub fn produces_ordered(&self, upstream: &[Pipeline]) -> bool {
        match &self.sink {
            PhysicalSink::Sort(_) | PhysicalSink::TopN(_) | PhysicalSink::StreamingAggregate(_) => {
                true
            }
            PhysicalSink::Collect(_) => {
                stream_order(&self.source, &self.operators, upstream).partitioning
                    != OrderedPartitioning::Unordered
            }
            PhysicalSink::Aggregate(_)
            | PhysicalSink::AsofBuild(_)
            | PhysicalSink::HashBuild(_) => false,
        }
    }

    pub fn is_parallelizable(&self, upstream: &[Pipeline]) -> bool {
        let state = stream_order(&self.source, &self.operators, upstream);
        !state.pinned_single_worker
            && (state.partitioning != OrderedPartitioning::SingleWorker
                || !matches!(
                    self.sink,
                    PhysicalSink::Collect(_) | PhysicalSink::StreamingAggregate(_)
                ))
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
            Self::HashProbe(op) => write!(f, "{op}"),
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
            Self::HashBuild(sink) => write!(f, "{sink}"),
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
