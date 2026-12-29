//! Bounded-memory streaming ASOF JOIN source over two ordered table scans.

mod key_and_time;
mod time_only;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, UInt32Array, new_null_array};
use arrow::buffer::NullBuffer;
use arrow::compute::{SortOptions, filter_record_batch, interleave, interleave_record_batch, take};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::{Row, RowConverter, Rows, SortField};
use storage::ordered::{self, KeyRange, OrderedScanHandle, OrderedScanWorker, SplitAlignment};
use storage::runtime::StorageRuntime;
use storage::scan::{Predicate, Projection};
use storage::table::Snapshot;

use crate::error::{EngineError, EngineResult};
use crate::exec::asof::{TimestampsBuffer, eval_asof_side, validate_asof_types};
use crate::exec::hash_table::{self, GroupConverter};
use crate::exec::{
    DEFAULT_BATCH_SIZE, ExecContext, FilterOp, OperatorResult, ProjectOp, SlotValue, Source,
};
use crate::expr::Expr;
use crate::logical::{AsofJoinType, AsofMatchOp, asof_join_schema};
use crate::types::is_asof_match_type;

use key_and_time::KeyAndTimeWorker;
use time_only::TimeOnlyWorker;

/// Cap on pooled right batches before compacting so selective right filters or sparse left batches
/// cannot pin unbounded Arrow buffers below the row threshold.
pub(super) const MAX_POOLED_BATCHES: usize = 64;

/// Sentinel batch ID reserved for compacted batches inside [`MatchBuffer`]. Real batches start at 1.
const COMPACTED_BATCH_ID: u64 = 0;

/// Stateless residual operator allowed between an ordered scan and a streaming ASOF join.
pub enum AsofInputOp {
    Filter(FilterOp),
    Project(ProjectOp),
}

impl AsofInputOp {
    fn execute(&self, batch: &RecordBatch) -> EngineResult<Option<RecordBatch>> {
        let res = match self {
            Self::Filter(op) => op.execute(batch)?,
            Self::Project(op) => op.execute(batch)?,
        };
        match res {
            OperatorResult::NeedMoreInput(opt) => Ok(opt),
            OperatorResult::HaveMoreOutput(_) | OperatorResult::Finished(_) => {
                unreachable!("FilterOp and ProjectOp only return NeedMoreInput")
            }
        }
    }
}

/// Ordered scan plus optional stateless Filter/Project chain feeding one side of a streaming ASOF.
pub struct AsofScanInput {
    pub table: String,
    pub snapshot: Snapshot,
    pub projection: Projection,
    pub predicate: Predicate,
    pub operators: Vec<AsofInputOp>,
    schema: SchemaRef,
}

impl AsofScanInput {
    pub fn new(
        table: impl Into<String>,
        snapshot: Snapshot,
        projection: Projection,
        predicate: Predicate,
        operators: Vec<AsofInputOp>,
    ) -> EngineResult<Self> {
        let table = table.into();
        if snapshot.sort_key.is_empty() {
            return Err(EngineError::Execution(format!(
                "streaming ASOF input '{table}' requires a non-empty sort key"
            )));
        }
        let indices: Vec<usize> = projection
            .columns
            .iter()
            .map(|name| {
                snapshot.schema.index_of(name).map_err(|_| {
                    EngineError::Execution(format!(
                        "streaming ASOF input '{table}' projects unknown column '{name}'"
                    ))
                })
            })
            .collect::<EngineResult<_>>()?;
        let mut schema = Arc::new(snapshot.schema.project(&indices)?);
        for op in &operators {
            if let AsofInputOp::Project(project) = op {
                schema = Arc::clone(&project.schema);
            }
        }
        Ok(Self {
            table,
            snapshot,
            projection,
            predicate,
            operators,
            schema,
        })
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Traces `expr` backwards through `self.operators` and `self.projection` to see if it is an
    /// unmodified column reference to `self.snapshot.sort_key[0]`, returning its storage type.
    fn unmodified_leading_sort_key_type(&self, expr: &Expr) -> Option<&DataType> {
        let mut current = expr;
        for op in self.operators.iter().rev() {
            if let AsofInputOp::Project(project) = op {
                let Expr::Column { index, .. } = current else {
                    return None;
                };
                current = project.exprs.get(*index)?;
            }
        }
        let Expr::Column { index, .. } = current else {
            return None;
        };
        let col_name = self.projection.columns.get(*index)?;
        if col_name != self.snapshot.sort_key.first()? {
            return None;
        }
        self.snapshot
            .schema
            .field_with_name(col_name)
            .ok()
            .map(|f| f.data_type())
    }
}

/// Streaming ASOF join strategy chosen by the physical planner based on input sort orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingAsofMode {
    /// Both inputs are ordered `ASC NULLS LAST` on `(eq_keys, ts)` (or `(ts)` when `eq_keys` is
    /// empty). Supports all four match ops and both `Left`/`Inner` with `O(1)` right state per
    /// worker. Parallelizable across key-range workers when `eq_keys[0]` maps unmodified to
    /// `snapshot.sort_key[0]` with identical storage types on both sides.
    KeyAndTime,
    /// Both inputs are ordered `ASC NULLS LAST` on `(ts)` only, with non-empty `eq_keys` and
    /// `GtEq`/`Gt` match op. Single-worker with `O(distinct eq_keys)` right state and periodic
    /// pool compaction.
    TimeOnly,
}

enum ModeState {
    KeyAndTime {
        converter: Option<Arc<RowConverter>>,
    },
    TimeOnly {
        converter: GroupConverter,
        /// `true` for `Gt` (`r_ts < l_ts`), `false` for `GtEq` (`r_ts <= l_ts`).
        strict: bool,
    },
}

/// Streaming ASOF JOIN source pulling from two key-range-aligned ordered scans.
pub struct StreamingAsofSource {
    runtime: Arc<StorageRuntime>,
    pub(super) left: AsofScanInput,
    pub(super) right: AsofScanInput,
    mode: ModeState,
    alignment: SplitAlignment,
    can_parallelize: bool,
    pub(super) join_type: AsofJoinType,
    pub(super) match_op: AsofMatchOp,
    pub(super) left_ts: Expr,
    pub(super) right_ts: Expr,
    pub(super) left_keys: Vec<Expr>,
    pub(super) right_keys: Vec<Expr>,
    pub(super) output_schema: SchemaRef,
}

pub struct StreamingAsofConfig {
    pub runtime: Arc<StorageRuntime>,
    pub left: AsofScanInput,
    pub right: AsofScanInput,
    pub mode: StreamingAsofMode,
    pub alignment: SplitAlignment,
    pub join_type: AsofJoinType,
    pub match_op: AsofMatchOp,
    pub left_ts: Expr,
    pub right_ts: Expr,
    pub left_keys: Vec<Expr>,
    pub right_keys: Vec<Expr>,
    pub output_schema: SchemaRef,
}

impl StreamingAsofSource {
    pub fn new(config: StreamingAsofConfig) -> EngineResult<Self> {
        let left_ts_type = config.left_ts.data_type(config.left.schema());
        let right_ts_type = config.right_ts.data_type(config.right.schema());
        if !is_asof_match_type(&left_ts_type) {
            return Err(EngineError::Execution(format!(
                "unsupported ASOF timestamp type {left_ts_type}"
            )));
        }
        let left_key_types: Vec<DataType> = config
            .left_keys
            .iter()
            .map(|e| e.data_type(config.left.schema()))
            .collect();
        let right_key_types: Vec<DataType> = config
            .right_keys
            .iter()
            .map(|e| e.data_type(config.right.schema()))
            .collect();
        validate_asof_types(
            &left_ts_type,
            &right_ts_type,
            &left_key_types,
            &right_key_types,
        )?;

        let expected_output = asof_join_schema(
            config.left.schema(),
            config.right.schema(),
            config.join_type,
        );
        if expected_output != config.output_schema {
            return Err(EngineError::Execution(
                "streaming ASOF output schema does not match left/right schemas and join type"
                    .to_string(),
            ));
        }

        let (mode, can_parallelize) = match config.mode {
            StreamingAsofMode::KeyAndTime => {
                let converter = if left_key_types.is_empty() {
                    None
                } else {
                    let fields: Vec<SortField> = left_key_types
                        .iter()
                        .cloned()
                        .map(|dt| {
                            SortField::new_with_options(
                                dt,
                                SortOptions {
                                    descending: false,
                                    nulls_first: false,
                                },
                            )
                        })
                        .collect();
                    Some(Arc::new(RowConverter::new(fields)?))
                };
                // Key-range partitioning splits raw storage `snapshot.sort_key[0]` before residual
                // operators run, so parallel execution is only safe when `eq_keys[0]` traces
                // unmodified to `sort_key[0]` with identical storage types on both sides.
                let parallel = match (config.left_keys.first(), config.right_keys.first()) {
                    (Some(lk), Some(rk)) => {
                        match (
                            config.left.unmodified_leading_sort_key_type(lk),
                            config.right.unmodified_leading_sort_key_type(rk),
                        ) {
                            (Some(lt), Some(rt)) if lt == rt => config.alignment.supports_type(lt),
                            _ => false,
                        }
                    }
                    _ => false,
                };
                (ModeState::KeyAndTime { converter }, parallel)
            }
            StreamingAsofMode::TimeOnly => {
                if config.left_keys.is_empty() {
                    return Err(EngineError::Execution(
                        "TimeOnly streaming ASOF requires non-empty equality keys".to_string(),
                    ));
                }
                let strict = match config.match_op {
                    AsofMatchOp::GtEq => false,
                    AsofMatchOp::Gt => true,
                    other => {
                        return Err(EngineError::Execution(format!(
                            "TimeOnly streaming ASOF only supports >= and >, got {other}"
                        )));
                    }
                };
                (
                    ModeState::TimeOnly {
                        converter: hash_table::build_converter(&left_key_types)?,
                        strict,
                    },
                    false,
                )
            }
        };

        Ok(Self {
            runtime: config.runtime,
            left: config.left,
            right: config.right,
            mode,
            alignment: config.alignment,
            can_parallelize,
            join_type: config.join_type,
            match_op: config.match_op,
            left_ts: config.left_ts,
            right_ts: config.right_ts,
            left_keys: config.left_keys,
            right_keys: config.right_keys,
            output_schema: config.output_schema,
        })
    }

    pub fn supports_parallel(&self) -> bool {
        self.can_parallelize
    }

    pub fn alignment(&self) -> SplitAlignment {
        self.alignment
    }
}

pub struct StreamingAsofGlobal {
    left: OrderedScanHandle,
    right: OrderedScanHandle,
    cancelled: AtomicBool,
}

impl StreamingAsofGlobal {
    pub(super) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

pub struct StreamingAsofLocal {
    state: Option<WorkerState>,
}

enum WorkerState {
    KeyAndTime(Box<KeyAndTimeWorker>),
    TimeOnly(Box<TimeOnlyWorker>),
}

impl Source for StreamingAsofSource {
    type Global = StreamingAsofGlobal;
    type Local = StreamingAsofLocal;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<Self::Global> {
        let ranges = if self.supports_parallel() {
            ordered::plan_key_ranges(
                &self.runtime,
                &[&self.left.snapshot, &self.right.snapshot],
                self.alignment,
                worker_count,
            )
            .await?
        } else {
            vec![KeyRange::full()]
        };

        let left = ordered::scan_ordered_async(
            &self.runtime,
            &self.left.snapshot,
            &self.left.projection,
            &self.left.predicate,
            ranges.clone(),
        )
        .await?;
        let right = ordered::scan_ordered_async(
            &self.runtime,
            &self.right.snapshot,
            &self.right.projection,
            &self.right.predicate,
            ranges,
        )
        .await?;

        Ok(StreamingAsofGlobal {
            left,
            right,
            cancelled: AtomicBool::new(false),
        })
    }

    fn init_local(&self, global: &Self::Global, worker_id: usize) -> Self::Local {
        let (Some(left_worker), Some(right_worker)) = (
            global.left.take_worker(worker_id),
            global.right.take_worker(worker_id),
        ) else {
            return StreamingAsofLocal { state: None };
        };

        let state = match &self.mode {
            ModeState::KeyAndTime { converter } => WorkerState::KeyAndTime(Box::new(
                KeyAndTimeWorker::new(left_worker, right_worker, converter.clone()),
            )),
            ModeState::TimeOnly { converter, strict } => WorkerState::TimeOnly(Box::new(
                TimeOnlyWorker::new(left_worker, right_worker, Arc::clone(converter), *strict),
            )),
        };

        StreamingAsofLocal { state: Some(state) }
    }

    async fn next(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        if global.is_cancelled() {
            local.state = None;
            return Ok(None);
        }
        let Some(state) = local.state.as_mut() else {
            return Ok(None);
        };
        let batch = match state {
            WorkerState::KeyAndTime(w) => w.next_batch(self, global).await?,
            WorkerState::TimeOnly(w) => w.next_batch(self, global).await?,
        };
        if batch.is_none() {
            local.state = None;
        }
        Ok(batch)
    }

    fn cancel(&self, global: &Self::Global) {
        global.cancelled.store(true, Ordering::Release);
        global.left.cancel();
        global.right.cancel();
    }
}

fn fmt_scan_input_details(
    f: &mut fmt::Formatter<'_>,
    side: &str,
    input: &AsofScanInput,
) -> fmt::Result {
    if !input.projection.is_all(&input.snapshot.schema) {
        write!(f, ", {side}_cols=[{}]", input.projection.columns.join(", "))?;
    }
    if !matches!(input.predicate, Predicate::True) {
        write!(f, ", {side}_filter=[{}]", input.predicate)?;
    }
    if !input.operators.is_empty() {
        write!(f, ", {side}_ops=[")?;
        for (i, op) in input.operators.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            match op {
                AsofInputOp::Filter(flt) => write!(f, "Filter({})", flt.predicate)?,
                AsofInputOp::Project(_) => write!(f, "Project")?,
            }
        }
        write!(f, "]")?;
    }
    Ok(())
}

impl fmt::Display for StreamingAsofSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode_label = match &self.mode {
            ModeState::KeyAndTime { .. } => "key_and_time",
            ModeState::TimeOnly { .. } => "time_only",
        };
        write!(
            f,
            "StreamingAsof({mode_label}, {}, {} {} {}, ts=({}, {}), keys=[",
            self.join_type,
            self.left.table,
            self.match_op,
            self.right.table,
            self.left_ts,
            self.right_ts,
        )?;
        for (i, (lk, rk)) in self.left_keys.iter().zip(&self.right_keys).enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "({lk}, {rk})")?;
        }
        write!(f, "]")?;
        fmt_scan_input_details(f, "left", &self.left)?;
        fmt_scan_input_details(f, "right", &self.right)?;
        if self.can_parallelize
            && let SplitAlignment::TimeBucketNanos(interval) = self.alignment
        {
            write!(f, ", align={interval}ns")?;
        }
        write!(f, ")")
    }
}

/// Pulls the next non-empty batch from `worker` after running residual stateless `ops`.
pub(super) async fn pull_filtered_batch(
    worker: &mut OrderedScanWorker,
    ops: &[AsofInputOp],
    global: &StreamingAsofGlobal,
) -> EngineResult<Option<RecordBatch>> {
    while !global.is_cancelled() {
        let Some(batch) = worker.next_batch().await.transpose()? else {
            return Ok(None);
        };
        if global.is_cancelled() {
            return Ok(None);
        }
        if batch.num_rows() == 0 {
            continue;
        }
        let mut current = Some(batch);
        for op in ops {
            let Some(b) = current else {
                break;
            };
            current = op.execute(&b)?.filter(|out| out.num_rows() > 0);
        }
        if let Some(b) = current {
            return Ok(Some(b));
        }
    }
    Ok(None)
}

/// Pre-evaluated right batch positioned at the current valid row (non-null `ts` and `eq_keys`).
pub(super) struct ActiveRightBatch {
    pub(super) batch_id: u64,
    pub(super) batch: RecordBatch,
    timestamps: TimestampsBuffer,
    key_rows: Option<Rows>,
    valid: Option<NullBuffer>,
    pub(super) cursor: usize,
}

impl ActiveRightBatch {
    fn from_batch(
        batch_id: u64,
        batch: RecordBatch,
        right_ts: &Expr,
        right_keys: &[Expr],
        converter: Option<&RowConverter>,
    ) -> EngineResult<Option<Self>> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(None);
        }
        let side = eval_asof_side(&batch, right_ts, right_keys)?;
        let Some(cursor) = next_valid_row(side.valid.as_ref(), 0, num_rows) else {
            return Ok(None);
        };
        let key_rows = converter
            .map(|c| c.convert_columns(&side.key_arrays))
            .transpose()?;
        Ok(Some(Self {
            batch_id,
            batch,
            timestamps: side.timestamps,
            key_rows,
            valid: side.valid,
            cursor,
        }))
    }

    pub(super) fn ts_value(&self) -> i64 {
        self.timestamps.value(self.cursor)
    }

    pub(super) fn key_row(&self) -> Option<Row<'_>> {
        self.key_rows.as_ref().map(|rows| rows.row(self.cursor))
    }

    /// Advances `cursor` to the next valid row within this batch. Returns `false` if exhausted.
    pub(super) fn advance_in_batch(&mut self) -> bool {
        match next_valid_row(self.valid.as_ref(), self.cursor + 1, self.batch.num_rows()) {
            Some(next) => {
                self.cursor = next;
                true
            }
            None => false,
        }
    }
}

fn next_valid_row(valid: Option<&NullBuffer>, start: usize, len: usize) -> Option<usize> {
    let Some(nb) = valid else {
        return (start < len).then_some(start);
    };
    (start..len).find(|&i| nb.is_valid(i))
}

pub(super) struct RightCursor {
    worker: OrderedScanWorker,
    pub(super) current: Option<ActiveRightBatch>,
    eof: bool,
    next_batch_id: u64,
}

impl RightCursor {
    pub(super) fn new(worker: OrderedScanWorker) -> Self {
        Self {
            worker,
            current: None,
            eof: false,
            next_batch_id: 1,
        }
    }

    pub(super) fn alloc_batch_id(&mut self) -> u64 {
        let id = self.next_batch_id;
        self.next_batch_id = self
            .next_batch_id
            .checked_add(1)
            .expect("batch_id overflow");
        id
    }

    pub(super) async fn ensure_loaded(
        &mut self,
        src: &StreamingAsofSource,
        converter: Option<&RowConverter>,
        global: &StreamingAsofGlobal,
    ) -> EngineResult<bool> {
        if global.is_cancelled() {
            self.current = None;
            return Ok(false);
        }
        if self.current.is_some() {
            return Ok(true);
        }
        if self.eof {
            return Ok(false);
        }
        while let Some(batch) =
            pull_filtered_batch(&mut self.worker, &src.right.operators, global).await?
        {
            let batch_id = self.alloc_batch_id();
            if let Some(active) = ActiveRightBatch::from_batch(
                batch_id,
                batch,
                &src.right_ts,
                &src.right_keys,
                converter,
            )? {
                self.current = Some(active);
                return Ok(true);
            }
        }
        if !global.is_cancelled() {
            self.eof = true;
        }
        Ok(false)
    }
}

/// Compacts out-of-line `Utf8View`/`BinaryView` data buffers so retained rows do not pin
/// historical 8,192-row buffers.
pub(super) fn gc_byte_views(batch: RecordBatch) -> EngineResult<RecordBatch> {
    let needs_gc = batch.columns().iter().any(|col| match col.data_type() {
        DataType::Utf8View => !col.as_string_view().data_buffers().is_empty(),
        DataType::BinaryView => !col.as_binary_view().data_buffers().is_empty(),
        _ => false,
    });
    if !needs_gc {
        return Ok(batch);
    }
    let num_rows = batch.num_rows();
    let schema = batch.schema();
    let columns: Vec<ArrayRef> = batch
        .columns()
        .iter()
        .map(|col| match col.data_type() {
            DataType::Utf8View if !col.as_string_view().data_buffers().is_empty() => {
                Arc::new(col.as_string_view().gc()) as ArrayRef
            }
            DataType::BinaryView if !col.as_binary_view().data_buffers().is_empty() => {
                Arc::new(col.as_binary_view().gc()) as ArrayRef
            }
            _ => Arc::clone(col),
        })
        .collect();
    let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
    Ok(RecordBatch::try_new_with_options(
        schema, columns, &options,
    )?)
}

/// Per-`left_batch` match accumulator that deduplicates referenced right batches by monotonic
/// `batch_id` and compacts referenced right rows when the transient batch pool exceeds budget.
pub(super) struct MatchBuffer {
    batches: Vec<(u64, RecordBatch)>,
    batch_rows: usize,
    matches: Vec<Option<(usize, usize)>>,
    right_col_count: usize,
    #[cfg(test)]
    compactions: usize,
}

impl MatchBuffer {
    pub(super) fn with_capacity(num_rows: usize, right_col_count: usize) -> Self {
        Self {
            batches: Vec::new(),
            batch_rows: 0,
            matches: Vec::with_capacity(num_rows),
            right_col_count,
            #[cfg(test)]
            compactions: 0,
        }
    }

    pub(super) fn push_none(&mut self) {
        self.matches.push(None);
    }

    pub(super) fn push_match(
        &mut self,
        batch_id: u64,
        batch: &RecordBatch,
        row_idx: usize,
    ) -> EngineResult<()> {
        if self.right_col_count == 0 {
            self.matches.push(Some((0, 0)));
            return Ok(());
        }
        let slot = match self.batches.last() {
            Some(&(last_id, _)) if last_id == batch_id => self.batches.len() - 1,
            _ => match self.batches.iter().position(|&(id, _)| id == batch_id) {
                Some(idx) => idx,
                None => {
                    let has_compacted = self
                        .batches
                        .first()
                        .is_some_and(|&(id, _)| id == COMPACTED_BATCH_ID);
                    let uncompacted_batches = self.batches.len() - usize::from(has_compacted);
                    if self.batches.len() >= MAX_POOLED_BATCHES
                        || (uncompacted_batches >= 4 && self.batch_rows > 4 * DEFAULT_BATCH_SIZE)
                    {
                        self.compact()?;
                    }
                    let idx = self.batches.len();
                    self.batch_rows += batch.num_rows();
                    self.batches.push((batch_id, batch.clone()));
                    idx
                }
            },
        };
        self.matches.push(Some((slot, row_idx)));
        Ok(())
    }

    fn compact(&mut self) -> EngineResult<()> {
        #[cfg(test)]
        {
            self.compactions += 1;
        }
        let mut live_pairs: Vec<(usize, usize)> = Vec::new();
        for m in &mut self.matches {
            if let Some(pair) = m.as_mut() {
                let compact_idx = live_pairs.len();
                live_pairs.push(*pair);
                *pair = (0, compact_idx);
            }
        }
        if live_pairs.is_empty() {
            self.batches.clear();
            self.batch_rows = 0;
            return Ok(());
        }
        let refs: Vec<&RecordBatch> = self.batches.iter().map(|(_, b)| b).collect();
        let compacted = gc_byte_views(interleave_record_batch(&refs, &live_pairs)?)?;
        self.batch_rows = live_pairs.len();
        self.batches.clear();
        self.batches.push((COMPACTED_BATCH_ID, compacted));
        Ok(())
    }

    pub(super) fn finish(
        self,
        left_batch: &RecordBatch,
        right_schema: &SchemaRef,
        output_schema: &SchemaRef,
        join_type: AsofJoinType,
    ) -> EngineResult<Option<RecordBatch>> {
        let num_rows = left_batch.num_rows();
        debug_assert_eq!(self.matches.len(), num_rows);
        let matched_count = self.matches.iter().filter(|m| m.is_some()).count();

        if matched_count == 0 {
            return match join_type {
                AsofJoinType::Inner => Ok(None),
                AsofJoinType::Left => {
                    let mut columns =
                        Vec::with_capacity(left_batch.num_columns() + right_schema.fields().len());
                    columns.extend(left_batch.columns().iter().cloned());
                    for field in right_schema.fields() {
                        columns.push(new_null_array(field.data_type(), num_rows));
                    }
                    let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
                    Ok(Some(RecordBatch::try_new_with_options(
                        Arc::clone(output_schema),
                        columns,
                        &options,
                    )?))
                }
            };
        }

        let (filtered_left, out_rows) = match join_type {
            AsofJoinType::Left => (left_batch.clone(), num_rows),
            AsofJoinType::Inner if matched_count == num_rows => (left_batch.clone(), num_rows),
            AsofJoinType::Inner => {
                let mask = BooleanArray::from_iter(self.matches.iter().map(|m| Some(m.is_some())));
                let left = filter_record_batch(left_batch, &mask)?;
                let rows = left.num_rows();
                (left, rows)
            }
        };

        let mut columns = Vec::with_capacity(filtered_left.num_columns() + self.right_col_count);
        columns.extend(filtered_left.columns().iter().cloned());

        if self.right_col_count > 0 {
            if self.batches.len() == 1 {
                let right_indices: UInt32Array = match join_type {
                    AsofJoinType::Left => self
                        .matches
                        .iter()
                        .map(|m| m.map(|(_, row_idx)| row_idx as u32))
                        .collect(),
                    AsofJoinType::Inner => self
                        .matches
                        .iter()
                        .filter_map(|m| m.map(|(_, row_idx)| row_idx as u32))
                        .collect(),
                };
                for col in self.batches[0].1.columns() {
                    columns.push(take(col.as_ref(), &right_indices, None)?);
                }
            } else {
                let needs_null_row = join_type == AsofJoinType::Left && matched_count < num_rows;
                let null_cols: Vec<ArrayRef> = if needs_null_row {
                    right_schema
                        .fields()
                        .iter()
                        .map(|f| new_null_array(f.data_type(), 1))
                        .collect()
                } else {
                    Vec::new()
                };
                let pairs: Vec<(usize, usize)> = match join_type {
                    AsofJoinType::Left if needs_null_row => self
                        .matches
                        .iter()
                        .map(|m| match m {
                            Some((slot, row_idx)) => (slot + 1, *row_idx),
                            None => (0, 0),
                        })
                        .collect(),
                    AsofJoinType::Left => self
                        .matches
                        .iter()
                        .map(|m| m.expect("matched_count == num_rows"))
                        .collect(),
                    AsofJoinType::Inner => self.matches.iter().filter_map(|m| *m).collect(),
                };
                let mut col_refs: Vec<&dyn Array> =
                    Vec::with_capacity(self.batches.len() + usize::from(needs_null_row));
                for col_idx in 0..self.right_col_count {
                    col_refs.clear();
                    if let Some(null_col) = null_cols.get(col_idx) {
                        col_refs.push(null_col.as_ref());
                    }
                    for (_, rb) in &self.batches {
                        col_refs.push(rb.column(col_idx).as_ref());
                    }
                    columns.push(interleave(&col_refs, &pairs)?);
                }
            }
        }

        let options = RecordBatchOptions::new().with_row_count(Some(out_rows));
        Ok(Some(RecordBatch::try_new_with_options(
            Arc::clone(output_schema),
            columns,
            &options,
        )?))
    }
}
