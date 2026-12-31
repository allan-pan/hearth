use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, UInt32Array, new_null_array};
use arrow::compute::{concat_batches, filter_record_batch, take};
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::Rows;
use storage::runtime::StorageRuntime;

use crate::error::{EngineError, EngineResult};
use crate::exec::eval::{ColumnarValue, evaluate};
use crate::exec::join::build::{BuildNullKeys, BuildPartition, HashBuildState};
use crate::exec::join::sync::{BarrierOutcome, CancelableBarrier};
use crate::exec::join::table::PartitionHashTable;
use crate::exec::join::{
    NUM_PARTITIONS, compact_utf8_view, eval_join_keys, hash_key, partition_of,
};
use crate::exec::spill::SpillReader;
use crate::exec::{DEFAULT_BATCH_SIZE, ExecContext, FlushResult, OperatorResult, SlotId};
use crate::expr::Expr;
use crate::logical::{JoinType, join_filter_schema, join_schema};

pub struct HashProbeOp {
    pub build_slot: SlotId,
    join_type: JoinType,
    left_keys: Vec<Expr>,
    key_types: Vec<DataType>,
    filter: Option<Expr>,
    left_schema: SchemaRef,
    output_schema: SchemaRef,
    has_utf8_view: bool,
}

impl HashProbeOp {
    pub fn new(
        build_slot: SlotId,
        join_type: JoinType,
        left_keys: Vec<Expr>,
        filter: Option<Expr>,
        left_schema: SchemaRef,
        output_schema: SchemaRef,
    ) -> EngineResult<Self> {
        if left_keys.is_empty() {
            return Err(EngineError::Execution(
                "hash join probe requires at least one equality key".to_string(),
            ));
        }
        let key_types: Vec<DataType> = left_keys
            .iter()
            .map(|expr| expr.data_type(&left_schema))
            .collect();
        let has_utf8_view = output_schema
            .fields()
            .iter()
            .any(|f| matches!(f.data_type(), DataType::Utf8View));
        Ok(Self {
            build_slot,
            join_type,
            left_keys,
            key_types,
            filter,
            left_schema,
            output_schema,
            has_utf8_view,
        })
    }

    pub(crate) fn init_global_with_build(
        &self,
        build: Arc<HashBuildState>,
        ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<ProbeGlobal> {
        if self.key_types != build.key_types {
            return Err(EngineError::Execution(format!(
                "hash join left key types {:?} do not match right key types {:?}",
                self.key_types, build.key_types
            )));
        }
        let expected_output = join_schema(&self.left_schema, &build.right_schema, self.join_type);
        if expected_output != self.output_schema {
            return Err(EngineError::Execution(
                "hash join probe output schema does not match joined input schemas".to_string(),
            ));
        }
        let filter_schema = if let Some(filter) = &self.filter {
            let schema = join_filter_schema(&self.left_schema, &build.right_schema);
            let filter_type = filter.data_type(&schema);
            if filter_type != DataType::Boolean {
                return Err(EngineError::Execution(format!(
                    "hash join residual filter must return Boolean, got {filter_type}"
                )));
            }
            Some(schema)
        } else {
            None
        };
        if build.has_spilled() {
            return Err(EngineError::NotSupported(
                "spilled hash join probe is not yet implemented".to_string(),
            ));
        }
        let no_keyed_build_rows = build
            .partitions
            .iter()
            .all(|p| matches!(p, BuildPartition::Empty));
        let barrier = self
            .join_type
            .emits_unmatched_build()
            .then(|| CancelableBarrier::new(worker_count.max(1)));
        Ok(ProbeGlobal {
            build,
            filter_schema,
            no_keyed_build_rows,
            barrier,
            unmatched_cursor: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            runtime: ctx.runtime.clone(),
        })
    }

    pub(crate) fn init_local(&self, _global: &ProbeGlobal) -> ProbeLocal {
        ProbeLocal {
            part_probes: Box::new(std::array::from_fn(|_| Vec::new())),
            probe_matched: Vec::new(),
            left_indices: Vec::new(),
            right_indices: Vec::new(),
            unmatched_indices: Vec::new(),
            empty_build_offset: 0,
            active: None,
            flush: FlushState::BeforeBarrier,
        }
    }

    pub(crate) fn cancel(&self, global: &ProbeGlobal) {
        global.cancelled.store(true, Ordering::Release);
        if let Some(barrier) = &global.barrier {
            barrier.cancel();
        }
    }

    pub(crate) async fn execute(
        &self,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        let num_rows = input.num_rows();
        if num_rows == 0 {
            return Ok(OperatorResult::NeedMoreInput(None));
        }
        if num_rows >= u32::MAX as usize {
            return Err(EngineError::Execution(
                "hash join probe batch exceeds u32::MAX - 1 rows".to_string(),
            ));
        }

        if global.no_keyed_build_rows {
            return self.execute_empty_build(global, local, input);
        }

        if local.active.is_none() {
            self.prepare_probe_batch(global, local, input)?;
        }
        debug_assert_eq!(local.active.as_ref().map(|c| c.num_rows), Some(num_rows));
        self.step_active_probe(global, local, input)
    }

    fn execute_empty_build(
        &self,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        if !self.join_type.emits_unmatched_probe() {
            return Ok(OperatorResult::NeedMoreInput(None));
        }
        let slice = slice_next_chunk(input, &mut local.empty_build_offset);
        let out = pad_right_nulls(
            slice.columns().to_vec(),
            slice.num_rows(),
            &global.build.right_schema,
            &self.output_schema,
        )?;
        if local.empty_build_offset < input.num_rows() {
            Ok(OperatorResult::HaveMoreOutput(out))
        } else {
            local.empty_build_offset = 0;
            Ok(OperatorResult::NeedMoreInput(Some(out)))
        }
    }

    fn prepare_probe_batch(
        &self,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
        input: &RecordBatch,
    ) -> EngineResult<()> {
        let num_rows = input.num_rows();
        for probes in local.part_probes.iter_mut() {
            probes.clear();
        }
        if self.join_type.emits_unmatched_probe() {
            local.probe_matched.clear();
            local.probe_matched.resize(num_rows, false);
        }

        let keys = eval_join_keys(input, &self.left_keys)?;
        let key_rows = global.build.converter.convert_columns(&keys.arrays)?;
        for (row_idx, row) in key_rows.iter().enumerate() {
            if !keys.is_valid(row_idx) {
                continue;
            }
            let hash = hash_key(row.as_ref());
            let part_id = partition_of(hash);
            if let BuildPartition::Resident(table) = &global.build.partitions[part_id]
                && let Some(head) = table.bucket_head(hash)
            {
                local.part_probes[part_id].push(ProbeEntry {
                    probe_row: row_idx as u32,
                    hash,
                    head,
                });
            }
        }

        local.active = Some(ResidentProbeCursor {
            key_rows,
            num_rows,
            part_idx: 0,
            entry_idx: 0,
            chain_cursor: None,
            unmatched_cursor: 0,
        });
        Ok(())
    }

    fn step_active_probe(
        &self,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        let emits_unmatched_probe = self.join_type.emits_unmatched_probe();
        let emits_unmatched_build = self.join_type.emits_unmatched_build();
        let mut cursor = local
            .active
            .take()
            .expect("step_active_probe requires prepared cursor");

        let mut pending: Vec<RecordBatch> = Vec::new();
        let mut pending_rows = 0usize;
        let part_stop_rows = if self.filter.is_some() {
            DEFAULT_BATCH_SIZE / 2
        } else {
            DEFAULT_BATCH_SIZE
        };

        while cursor.part_idx < NUM_PARTITIONS && pending_rows < part_stop_rows {
            if global.cancelled.load(Ordering::Acquire) {
                return Ok(OperatorResult::Finished(None));
            }
            let part_id = cursor.part_idx;
            let entries = &local.part_probes[part_id];
            if cursor.entry_idx >= entries.len() {
                cursor.part_idx += 1;
                cursor.entry_idx = 0;
                cursor.chain_cursor = None;
                continue;
            }
            let BuildPartition::Resident(table) = &global.build.partitions[part_id] else {
                cursor.part_idx += 1;
                cursor.entry_idx = 0;
                cursor.chain_cursor = None;
                continue;
            };

            let budget = DEFAULT_BATCH_SIZE - pending_rows;
            local.left_indices.clear();
            local.right_indices.clear();

            while cursor.entry_idx < entries.len() && local.left_indices.len() < budget {
                let entry = entries[cursor.entry_idx];
                let mut chain = Some(cursor.chain_cursor.take().unwrap_or(entry.head));
                let key_bytes = cursor.key_rows.row(entry.probe_row as usize);
                while local.left_indices.len() < budget {
                    let Some(build_row) =
                        table.probe_next(&mut chain, entry.hash, key_bytes.as_ref())
                    else {
                        break;
                    };
                    local.left_indices.push(entry.probe_row);
                    local.right_indices.push(build_row);
                }
                if chain.is_some() {
                    cursor.chain_cursor = chain;
                    break;
                }
                cursor.entry_idx += 1;
            }

            if local.left_indices.is_empty() {
                continue;
            }

            let matched = self.materialize_matches(
                input,
                table,
                global,
                local,
                emits_unmatched_build,
                emits_unmatched_probe,
            )?;
            if let Some(batch) = matched {
                pending_rows += batch.num_rows();
                pending.push(batch);
            }
        }

        if emits_unmatched_probe
            && cursor.part_idx >= NUM_PARTITIONS
            && pending_rows < DEFAULT_BATCH_SIZE
            && cursor.unmatched_cursor < cursor.num_rows
        {
            let budget = DEFAULT_BATCH_SIZE - pending_rows;
            local.unmatched_indices.clear();
            while cursor.unmatched_cursor < cursor.num_rows
                && local.unmatched_indices.len() < budget
            {
                let row = cursor.unmatched_cursor;
                cursor.unmatched_cursor += 1;
                if !local.probe_matched[row] {
                    local.unmatched_indices.push(row as u32);
                }
            }
            if !local.unmatched_indices.is_empty() {
                let left_unmatched = take_columns(input, &local.unmatched_indices)?;
                let batch = pad_right_nulls(
                    left_unmatched,
                    local.unmatched_indices.len(),
                    &global.build.right_schema,
                    &self.output_schema,
                )?;
                pending_rows += batch.num_rows();
                pending.push(batch);
            }
        }

        let finished = cursor.part_idx >= NUM_PARTITIONS
            && (!emits_unmatched_probe || cursor.unmatched_cursor >= cursor.num_rows);
        let out = combine_pending(&self.output_schema, pending, self.has_utf8_view)?;

        if finished {
            Ok(OperatorResult::NeedMoreInput(out))
        } else {
            let batch = out.expect("unfinished probe only stops when pending reaches batch cap");
            debug_assert_eq!(pending_rows, batch.num_rows());
            local.active = Some(cursor);
            Ok(OperatorResult::HaveMoreOutput(batch))
        }
    }

    fn materialize_matches(
        &self,
        probe_batch: &RecordBatch,
        table: &PartitionHashTable,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
        mark_build: bool,
        mark_probe: bool,
    ) -> EngineResult<Option<RecordBatch>> {
        let count = local.left_indices.len();
        debug_assert_eq!(count, local.right_indices.len());
        if count == 0 {
            return Ok(None);
        }

        let left_cols = take_columns(probe_batch, &local.left_indices)?;
        let right_cols = take_columns(table.batch(), &local.right_indices)?;
        let mut cols = Vec::with_capacity(left_cols.len() + right_cols.len());
        cols.extend(left_cols);
        cols.extend(right_cols);

        let batch_schema = global.filter_schema.as_ref().unwrap_or(&self.output_schema);
        let candidate = RecordBatch::try_new_with_options(
            batch_schema.clone(),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(count)),
        )?;

        let selection = match &self.filter {
            None => MatchSelection::All,
            Some(expr) => eval_residual_filter(expr, &candidate)?,
        };

        let probe_matched = mark_probe.then_some(local.probe_matched.as_mut_slice());
        mark_matches(
            &selection,
            table,
            &local.left_indices,
            &local.right_indices,
            mark_build,
            probe_matched,
        );

        let surviving = match selection {
            MatchSelection::None => return Ok(None),
            MatchSelection::All => candidate,
            MatchSelection::Mask(mask) => filter_record_batch(&candidate, &mask)?,
        };

        if self.filter.is_some() {
            Ok(Some(relabel_schema(&surviving, &self.output_schema)?))
        } else {
            Ok(Some(surviving))
        }
    }

    pub(crate) async fn flush(
        &self,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
    ) -> EngineResult<FlushResult> {
        if !self.join_type.emits_unmatched_build() {
            return Ok(FlushResult::Done(None));
        }

        loop {
            if global.cancelled.load(Ordering::Acquire) {
                local.flush = FlushState::Done;
                return Ok(FlushResult::Finished(None));
            }

            match &mut local.flush {
                FlushState::BeforeBarrier => {
                    let barrier = global
                        .barrier
                        .as_ref()
                        .expect("barrier exists when emitting unmatched build rows");
                    if barrier.wait().await == BarrierOutcome::Cancelled {
                        local.flush = FlushState::Done;
                        return Ok(FlushResult::Finished(None));
                    }
                    local.flush = FlushState::Idle;
                }
                FlushState::Done => return Ok(FlushResult::Done(None)),
                FlushState::Idle => {
                    let task_id = global.unmatched_cursor.fetch_add(1, Ordering::Relaxed);
                    if task_id < NUM_PARTITIONS {
                        if matches!(
                            global.build.partitions[task_id],
                            BuildPartition::Resident(_)
                        ) {
                            local.flush = FlushState::ResidentPartition {
                                part_id: task_id,
                                row_cursor: 0,
                            };
                        }
                    } else if task_id == NUM_PARTITIONS {
                        match NullKeysDrain::open(&global.build.null_keys, &global.runtime).await? {
                            Some(drain) => local.flush = FlushState::NullKeys(drain),
                            None => {
                                local.flush = FlushState::Done;
                                return Ok(FlushResult::Done(None));
                            }
                        }
                    } else {
                        local.flush = FlushState::Done;
                        return Ok(FlushResult::Done(None));
                    }
                }
                FlushState::ResidentPartition {
                    part_id,
                    row_cursor,
                } => {
                    let BuildPartition::Resident(table) = &global.build.partitions[*part_id] else {
                        local.flush = FlushState::Idle;
                        continue;
                    };
                    *row_cursor = table.collect_unmatched(
                        *row_cursor,
                        DEFAULT_BATCH_SIZE,
                        &mut local.unmatched_indices,
                    );
                    if !local.unmatched_indices.is_empty() {
                        let right_cols = take_columns(table.batch(), &local.unmatched_indices)?;
                        let out = pad_left_nulls(
                            &self.left_schema,
                            right_cols,
                            local.unmatched_indices.len(),
                            &self.output_schema,
                        )?;
                        if *row_cursor >= table.num_rows() {
                            local.flush = FlushState::Idle;
                        }
                        return Ok(FlushResult::HaveMoreOutput(out));
                    }
                    local.flush = FlushState::Idle;
                }
                FlushState::NullKeys(drain) => {
                    match drain
                        .next_chunk(&global.build.null_keys, &global.runtime)
                        .await?
                    {
                        Some(slice) => {
                            let out = pad_left_nulls(
                                &self.left_schema,
                                slice.columns().to_vec(),
                                slice.num_rows(),
                                &self.output_schema,
                            )?;
                            return Ok(FlushResult::HaveMoreOutput(out));
                        }
                        None => {
                            local.flush = FlushState::Done;
                            return Ok(FlushResult::Done(None));
                        }
                    }
                }
            }
        }
    }
}

impl fmt::Display for HashProbeOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HashProbeOp: {}, build={}, keys=[",
            self.join_type, self.build_slot
        )?;
        for (i, key) in self.left_keys.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{key}")?;
        }
        write!(f, "]")?;
        if let Some(filter) = &self.filter {
            write!(f, ", filter=[{filter}]")?;
        }
        Ok(())
    }
}

pub struct ProbeGlobal {
    build: Arc<HashBuildState>,
    filter_schema: Option<SchemaRef>,
    no_keyed_build_rows: bool,
    barrier: Option<CancelableBarrier>,
    unmatched_cursor: AtomicUsize,
    cancelled: AtomicBool,
    runtime: Arc<StorageRuntime>,
}

#[derive(Clone, Copy)]
struct ProbeEntry {
    probe_row: u32,
    hash: u64,
    head: u32,
}

struct ResidentProbeCursor {
    key_rows: Rows,
    num_rows: usize,
    part_idx: usize,
    entry_idx: usize,
    chain_cursor: Option<u32>,
    unmatched_cursor: usize,
}

enum NullKeysDrain {
    Resident {
        batch_idx: usize,
        row_offset: usize,
    },
    Spilled {
        reader: SpillReader,
        current: Option<RecordBatch>,
        row_offset: usize,
    },
}

impl NullKeysDrain {
    async fn open(
        null_keys: &BuildNullKeys,
        runtime: &StorageRuntime,
    ) -> EngineResult<Option<Self>> {
        match null_keys {
            BuildNullKeys::Resident(batches) if !batches.is_empty() => Ok(Some(Self::Resident {
                batch_idx: 0,
                row_offset: 0,
            })),
            BuildNullKeys::Spilled(file) if file.row_count() > 0 => Ok(Some(Self::Spilled {
                reader: SpillReader::open(file, runtime).await?,
                current: None,
                row_offset: 0,
            })),
            _ => Ok(None),
        }
    }

    async fn next_chunk(
        &mut self,
        null_keys: &BuildNullKeys,
        runtime: &StorageRuntime,
    ) -> EngineResult<Option<RecordBatch>> {
        match (self, null_keys) {
            (
                Self::Resident {
                    batch_idx,
                    row_offset,
                },
                BuildNullKeys::Resident(batches),
            ) => {
                while *batch_idx < batches.len() {
                    let batch = &batches[*batch_idx];
                    if *row_offset >= batch.num_rows() {
                        *batch_idx += 1;
                        *row_offset = 0;
                        continue;
                    }
                    let slice = slice_next_chunk(batch, row_offset);
                    if *row_offset >= batch.num_rows() {
                        *batch_idx += 1;
                        *row_offset = 0;
                    }
                    return Ok(Some(slice));
                }
                Ok(None)
            }
            (
                Self::Spilled {
                    reader,
                    current,
                    row_offset,
                },
                BuildNullKeys::Spilled(_),
            ) => loop {
                if let Some(batch) = current.as_ref()
                    && *row_offset < batch.num_rows()
                {
                    let slice = slice_next_chunk(batch, row_offset);
                    if *row_offset >= batch.num_rows() {
                        *current = None;
                        *row_offset = 0;
                    }
                    return Ok(Some(slice));
                }
                match reader.next_batch(runtime).await? {
                    Some(next) if next.num_rows() > 0 => {
                        *current = Some(next);
                        *row_offset = 0;
                    }
                    Some(_) => {}
                    None => return Ok(None),
                }
            },
            _ => unreachable!("NullKeysDrain variant always matches BuildNullKeys"),
        }
    }
}

enum FlushState {
    BeforeBarrier,
    Idle,
    ResidentPartition { part_id: usize, row_cursor: usize },
    NullKeys(NullKeysDrain),
    Done,
}

pub struct ProbeLocal {
    part_probes: Box<[Vec<ProbeEntry>; NUM_PARTITIONS]>,
    probe_matched: Vec<bool>,
    left_indices: Vec<u32>,
    right_indices: Vec<u32>,
    unmatched_indices: Vec<u32>,
    empty_build_offset: usize,
    active: Option<ResidentProbeCursor>,
    flush: FlushState,
}

enum MatchSelection {
    All,
    None,
    Mask(BooleanArray),
}

fn eval_residual_filter(expr: &Expr, batch: &RecordBatch) -> EngineResult<MatchSelection> {
    match evaluate(expr, batch)? {
        ColumnarValue::Scalar(scalar) => {
            let b = scalar.as_boolean();
            Ok(if b.is_valid(0) && b.value(0) {
                MatchSelection::All
            } else {
                MatchSelection::None
            })
        }
        ColumnarValue::Array(mask_arr) => {
            let mask = mask_arr.as_boolean();
            let true_count = mask.true_count();
            if true_count == 0 {
                Ok(MatchSelection::None)
            } else if true_count == batch.num_rows() {
                Ok(MatchSelection::All)
            } else {
                Ok(MatchSelection::Mask(mask.clone()))
            }
        }
    }
}

fn mark_matches(
    selection: &MatchSelection,
    table: &PartitionHashTable,
    left_indices: &[u32],
    right_indices: &[u32],
    mark_build: bool,
    mut probe_matched: Option<&mut [bool]>,
) {
    if !mark_build && probe_matched.is_none() {
        return;
    }
    match selection {
        MatchSelection::None => {}
        MatchSelection::All => {
            if mark_build {
                for &build_row in right_indices {
                    table.mark_matched(build_row);
                }
            }
            if let Some(matched) = probe_matched.as_deref_mut() {
                for &probe_row in left_indices {
                    matched[probe_row as usize] = true;
                }
            }
        }
        MatchSelection::Mask(mask) => {
            for k in 0..left_indices.len() {
                if mask.is_valid(k) && mask.value(k) {
                    if mark_build {
                        table.mark_matched(right_indices[k]);
                    }
                    if let Some(matched) = probe_matched.as_deref_mut() {
                        matched[left_indices[k] as usize] = true;
                    }
                }
            }
        }
    }
}

fn slice_next_chunk(batch: &RecordBatch, offset: &mut usize) -> RecordBatch {
    let num_rows = batch.num_rows();
    let len = DEFAULT_BATCH_SIZE.min(num_rows - *offset);
    let slice = if *offset == 0 && len == num_rows {
        batch.clone()
    } else {
        batch.slice(*offset, len)
    };
    *offset += len;
    slice
}

fn take_columns(batch: &RecordBatch, indices: &[u32]) -> EngineResult<Vec<ArrayRef>> {
    let index_array = UInt32Array::from_iter_values(indices.iter().copied());
    batch
        .columns()
        .iter()
        .map(|col| Ok(take(col.as_ref(), &index_array, None)?))
        .collect()
}

fn relabel_schema(batch: &RecordBatch, schema: &SchemaRef) -> EngineResult<RecordBatch> {
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        batch.columns().to_vec(),
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

fn pad_right_nulls(
    left_cols: Vec<ArrayRef>,
    num_rows: usize,
    right_schema: &Schema,
    output_schema: &SchemaRef,
) -> EngineResult<RecordBatch> {
    let mut cols = Vec::with_capacity(left_cols.len() + right_schema.fields().len());
    cols.extend(left_cols);
    for field in right_schema.fields() {
        cols.push(new_null_array(field.data_type(), num_rows));
    }
    Ok(RecordBatch::try_new_with_options(
        output_schema.clone(),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )?)
}

fn pad_left_nulls(
    left_schema: &Schema,
    right_cols: Vec<ArrayRef>,
    num_rows: usize,
    output_schema: &SchemaRef,
) -> EngineResult<RecordBatch> {
    let mut cols = Vec::with_capacity(left_schema.fields().len() + right_cols.len());
    for field in left_schema.fields() {
        cols.push(new_null_array(field.data_type(), num_rows));
    }
    cols.extend(right_cols);
    Ok(RecordBatch::try_new_with_options(
        output_schema.clone(),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )?)
}

fn combine_pending(
    schema: &SchemaRef,
    mut pending: Vec<RecordBatch>,
    has_utf8_view: bool,
) -> EngineResult<Option<RecordBatch>> {
    match pending.len() {
        0 => Ok(None),
        1 => Ok(pending.pop()),
        _ => {
            let combined = concat_batches(schema, pending.iter())?;
            if has_utf8_view {
                Ok(Some(compact_utf8_view(combined)?))
            } else {
                Ok(Some(combined))
            }
        }
    }
}
