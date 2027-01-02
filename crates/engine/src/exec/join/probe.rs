use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use arrow::row::Rows;
use storage::runtime::StorageRuntime;

use crate::error::{EngineError, EngineResult};
use crate::exec::join::build::{BuildNullKeys, BuildPartition, HashBuildSink, HashBuildState};
use crate::exec::join::probe_drain::SpilledPartitionDrain;
use crate::exec::join::probe_materialize::{
    ProbeOutputSpec, ProbeScratch, pad_left_nulls, pad_right_nulls, slice_next_chunk,
};
use crate::exec::join::probe_spill::{ProbeSpillGlobal, ProbeSpillLocal, SpillFileStream};
use crate::exec::join::sync::{BarrierOutcome, CancelableBarrier};
use crate::exec::join::{
    NUM_PARTITIONS, eval_join_keys, hash_key, partition_of, schema_has_utf8_view,
};
use crate::exec::{
    DEFAULT_BATCH_SIZE, ExecContext, FlushResult, OperatorResult, SlotId, SlotValue,
};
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
    left_has_utf8_view: bool,
    output_has_utf8_view: bool,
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
        let left_has_utf8_view = schema_has_utf8_view(&left_schema);
        let output_has_utf8_view = schema_has_utf8_view(&output_schema);
        Ok(Self {
            build_slot,
            join_type,
            left_keys,
            key_types,
            filter,
            left_schema,
            output_schema,
            left_has_utf8_view,
            output_has_utf8_view,
        })
    }

    pub(crate) fn join_type(&self) -> JoinType {
        self.join_type
    }

    pub(crate) fn left_schema(&self) -> &SchemaRef {
        &self.left_schema
    }

    pub fn validate_against_build(&self, build: &HashBuildSink) -> EngineResult<()> {
        self.validate_build_contract(build.join_type, &build.right_schema, &build.key_types)?;
        Ok(())
    }

    fn validate_build_contract(
        &self,
        build_join_type: JoinType,
        right_schema: &SchemaRef,
        build_key_types: &[DataType],
    ) -> EngineResult<Option<SchemaRef>> {
        if self.join_type != build_join_type {
            return Err(EngineError::Execution(format!(
                "hash join probe type {} does not match build type {build_join_type}",
                self.join_type
            )));
        }
        if self.key_types != build_key_types {
            return Err(EngineError::Execution(format!(
                "hash join left key types {:?} do not match right key types {:?}",
                self.key_types, build_key_types
            )));
        }
        let expected_output = join_schema(&self.left_schema, right_schema, self.join_type);
        if expected_output != self.output_schema {
            return Err(EngineError::Execution(
                "hash join probe output schema does not match joined input schemas".to_string(),
            ));
        }
        if let Some(filter) = &self.filter {
            let schema = join_filter_schema(&self.left_schema, right_schema);
            let filter_type = filter.data_type(&schema);
            if filter_type != DataType::Boolean {
                return Err(EngineError::Execution(format!(
                    "hash join residual filter must return Boolean, got {filter_type}"
                )));
            }
            Ok(Some(schema))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn init_global(
        &self,
        slots: &[SlotValue],
        ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<ProbeGlobal> {
        if ctx.memory_limit == Some(0) {
            return Err(EngineError::Execution(
                "hash join memory limit must be greater than zero".to_string(),
            ));
        }
        let build = self.build_slot.get(slots)?.as_hash_build()?.clone();
        let filter_schema =
            self.validate_build_contract(build.join_type, &build.right_schema, &build.key_types)?;
        let has_spilled = build.has_spilled();
        let no_keyed_build_rows = !has_spilled
            && build
                .partitions
                .iter()
                .all(|p| matches!(p, BuildPartition::Empty));
        let needs_barrier = self.join_type.emits_unmatched_build() || has_spilled;
        let barrier = needs_barrier.then(|| CancelableBarrier::new(worker_count.max(1)));
        let spill = has_spilled.then(|| {
            let pinned = build.pinned_resident_bytes();
            let drain_limit = ctx
                .memory_limit
                .map(|limit| limit.saturating_sub(pinned).max(1));
            ProbeSpillGlobal::new(
                self.left_schema.clone(),
                build.spill_dir.clone(),
                ctx.runtime.clone(),
                drain_limit,
                worker_count,
            )
        });
        let spec = ProbeOutputSpec {
            join_type: self.join_type,
            left_keys: self.left_keys.clone(),
            filter: self.filter.clone(),
            filter_schema,
            left_schema: self.left_schema.clone(),
            right_schema: build.right_schema.clone(),
            output_schema: self.output_schema.clone(),
            output_has_utf8_view: self.output_has_utf8_view,
        };
        Ok(ProbeGlobal {
            build,
            spec,
            no_keyed_build_rows,
            barrier,
            spill,
            flush_cursor: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            runtime: ctx.runtime.clone(),
        })
    }

    pub(crate) fn init_local(&self, global: &ProbeGlobal) -> ProbeLocal {
        ProbeLocal {
            part_probes: Box::new(std::array::from_fn(|_| Vec::new())),
            matched_or_spilled: Vec::new(),
            scratch: ProbeScratch::default(),
            empty_build_offset: 0,
            active: None,
            spill: global.spill.as_ref().map(|_| ProbeSpillLocal::new()),
            flush: FlushState::BeforeBarrier,
        }
    }

    pub(crate) fn cancel(&self, global: &ProbeGlobal) {
        if let Some(barrier) = &global.barrier {
            barrier.cancel();
        }
        if let Some(spill) = &global.spill {
            spill.cancel();
        }
        global.cancelled.store(true, Ordering::Release);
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
            self.prepare_probe_batch(global, local, input).await?;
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
        let slice = slice_next_chunk(
            input,
            &mut local.empty_build_offset,
            self.left_has_utf8_view,
        )?;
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

    async fn prepare_probe_batch(
        &self,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
        input: &RecordBatch,
    ) -> EngineResult<()> {
        let num_rows = input.num_rows();
        let emits_unmatched_probe = self.join_type.emits_unmatched_probe();
        for probes in local.part_probes.iter_mut() {
            probes.clear();
        }
        if emits_unmatched_probe {
            local.matched_or_spilled.clear();
            local.matched_or_spilled.resize(num_rows, false);
        }

        let keys = eval_join_keys(input, &self.left_keys)?;
        let key_rows = global.build.converter.convert_columns(&keys.arrays)?;
        let mut has_spilled_rows = false;
        for (row_idx, row) in key_rows.iter().enumerate() {
            if !keys.is_valid(row_idx) {
                continue;
            }
            let hash = hash_key(row.as_ref());
            let part_id = partition_of(hash);
            match &global.build.partitions[part_id] {
                BuildPartition::Empty => {}
                BuildPartition::Resident(table) => {
                    if let Some(head) = table.bucket_head(hash) {
                        local.part_probes[part_id].push(ProbeEntry {
                            probe_row: row_idx as u32,
                            hash,
                            head,
                        });
                    }
                }
                BuildPartition::Spilled(_) => {
                    let spill_local = local
                        .spill
                        .as_mut()
                        .expect("spill local exists when build has spilled");
                    spill_local.push_row(part_id, row_idx as u32);
                    has_spilled_rows = true;
                    if emits_unmatched_probe {
                        local.matched_or_spilled[row_idx] = true;
                    }
                }
            }
        }

        if has_spilled_rows {
            let spill_global = global
                .spill
                .as_ref()
                .expect("spill global exists when build has spilled");
            let spill_local = local
                .spill
                .as_mut()
                .expect("spill local exists when build has spilled");
            spill_local
                .scatter_and_flush(input, self.left_has_utf8_view, spill_global)
                .await?;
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
        let part_stop_rows = global.spec.part_stop_rows();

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
            local.scratch.left_indices.clear();
            local.scratch.right_indices.clear();

            while cursor.entry_idx < entries.len() && local.scratch.left_indices.len() < budget {
                let entry = entries[cursor.entry_idx];
                let mut chain = Some(cursor.chain_cursor.take().unwrap_or(entry.head));
                let key_bytes = cursor.key_rows.row(entry.probe_row as usize);
                while local.scratch.left_indices.len() < budget {
                    let Some(build_row) =
                        table.probe_next(&mut chain, entry.hash, key_bytes.as_ref())
                    else {
                        break;
                    };
                    local.scratch.left_indices.push(entry.probe_row);
                    local.scratch.right_indices.push(build_row);
                }
                if chain.is_some() {
                    cursor.chain_cursor = chain;
                    break;
                }
                cursor.entry_idx += 1;
            }

            if local.scratch.left_indices.is_empty() {
                continue;
            }

            let matched = global.spec.materialize_matches(
                input,
                table.batch(),
                &local.scratch.left_indices,
                &local.scratch.right_indices,
                |probe_row, build_row| {
                    if emits_unmatched_probe {
                        local.matched_or_spilled[probe_row as usize] = true;
                    }
                    if emits_unmatched_build {
                        table.mark_matched(build_row);
                    }
                },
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
            && let Some(batch) = global.spec.emit_unmatched_probe_chunk(
                input,
                |row| local.matched_or_spilled[row],
                &mut cursor.unmatched_cursor,
                DEFAULT_BATCH_SIZE - pending_rows,
                &mut local.scratch.unmatched_indices,
            )?
        {
            pending_rows += batch.num_rows();
            pending.push(batch);
        }

        let finished = cursor.part_idx >= NUM_PARTITIONS
            && (!emits_unmatched_probe || cursor.unmatched_cursor >= cursor.num_rows);
        let out = global.spec.combine_pending(pending)?;

        if finished {
            Ok(OperatorResult::NeedMoreInput(out))
        } else {
            let batch = out.expect("unfinished probe only stops when pending reaches batch cap");
            debug_assert_eq!(pending_rows, batch.num_rows());
            local.active = Some(cursor);
            Ok(OperatorResult::HaveMoreOutput(batch))
        }
    }

    pub(crate) async fn flush(
        &self,
        global: &ProbeGlobal,
        local: &mut ProbeLocal,
    ) -> EngineResult<FlushResult> {
        if global.barrier.is_none() {
            return Ok(FlushResult::Done(None));
        }

        loop {
            if global.cancelled.load(Ordering::Acquire) {
                local.flush = FlushState::Done;
                return Ok(FlushResult::Finished(None));
            }

            match &mut local.flush {
                FlushState::BeforeBarrier => {
                    local.release_streaming_scratch();
                    if let (Some(spill_global), Some(spill_local)) =
                        (global.spill.as_ref(), local.spill.take())
                    {
                        spill_local
                            .flush_all(spill_global, &global.cancelled)
                            .await?;
                    }
                    if global.cancelled.load(Ordering::Acquire) {
                        local.flush = FlushState::Done;
                        return Ok(FlushResult::Finished(None));
                    }
                    let barrier = global.barrier.as_ref().expect("barrier checked above");
                    let outcome = barrier
                        .wait_and_run_leader(|| async {
                            if let Some(spill) = global.spill.as_ref() {
                                spill.finish_probe_writers().await?;
                            }
                            Ok(())
                        })
                        .await?;
                    if outcome == BarrierOutcome::Cancelled {
                        local.flush = FlushState::Done;
                        return Ok(FlushResult::Finished(None));
                    }
                    local.flush = FlushState::Idle;
                }
                FlushState::Done => return Ok(FlushResult::Done(None)),
                FlushState::Idle => {
                    let task_id = global.flush_cursor.fetch_add(1, Ordering::Relaxed);
                    if task_id < NUM_PARTITIONS {
                        match &global.build.partitions[task_id] {
                            BuildPartition::Empty => {}
                            BuildPartition::Resident(_) => {
                                if self.join_type.emits_unmatched_build() {
                                    local.flush = FlushState::ResidentPartition {
                                        part_id: task_id,
                                        row_cursor: 0,
                                    };
                                }
                            }
                            BuildPartition::Spilled(spilled_build) => {
                                let spill = global
                                    .spill
                                    .as_ref()
                                    .expect("spill state exists when build has spilled");
                                match spill.probe_file(task_id) {
                                    None => {
                                        if self.join_type.emits_unmatched_build()
                                            && spilled_build.file.row_count() > 0
                                        {
                                            let stream = SpillFileStream::open(
                                                &spilled_build.file,
                                                &global.runtime,
                                            )
                                            .await?;
                                            local.flush = FlushState::SpilledBuildOnly(stream);
                                        }
                                    }
                                    Some(probe_file) => {
                                        let Some(drain) = SpilledPartitionDrain::open(
                                            task_id,
                                            spilled_build,
                                            probe_file,
                                            &global.build,
                                            spill,
                                            self.join_type,
                                            &global.cancelled,
                                        )
                                        .await?
                                        else {
                                            local.flush = FlushState::Done;
                                            return Ok(FlushResult::Finished(None));
                                        };
                                        local.flush = FlushState::SpilledPartition(Box::new(drain));
                                    }
                                }
                            }
                        }
                    } else if task_id == NUM_PARTITIONS {
                        if !self.join_type.emits_unmatched_build() {
                            local.flush = FlushState::Done;
                            return Ok(FlushResult::Done(None));
                        }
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
                    if let Some(out) = global.spec.emit_unmatched_build_chunk(
                        table,
                        row_cursor,
                        &mut local.scratch.unmatched_indices,
                    )? {
                        if *row_cursor >= table.num_rows() {
                            local.flush = FlushState::Idle;
                        }
                        return Ok(FlushResult::HaveMoreOutput(out));
                    }
                    local.flush = FlushState::Idle;
                }
                FlushState::SpilledBuildOnly(stream) => {
                    match stream.next_chunk(&global.runtime).await? {
                        Some(slice) => {
                            let out = pad_left_nulls(
                                &self.left_schema,
                                slice.columns().to_vec(),
                                slice.num_rows(),
                                &self.output_schema,
                            )?;
                            return Ok(FlushResult::HaveMoreOutput(out));
                        }
                        None => local.flush = FlushState::Idle,
                    }
                }
                FlushState::SpilledPartition(drain) => {
                    let spill = global
                        .spill
                        .as_ref()
                        .expect("spill state exists when draining spilled partition");
                    match drain
                        .next_batch(
                            &global.spec,
                            &global.build,
                            spill,
                            &mut local.scratch,
                            &global.cancelled,
                        )
                        .await?
                    {
                        Some(out) => return Ok(FlushResult::HaveMoreOutput(out)),
                        None => local.flush = FlushState::Idle,
                    }
                }
                FlushState::NullKeys(drain) => {
                    match drain
                        .next_chunk(
                            &global.build.null_keys,
                            &global.build.right_schema,
                            &global.runtime,
                        )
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
    spec: ProbeOutputSpec,
    no_keyed_build_rows: bool,
    barrier: Option<CancelableBarrier>,
    spill: Option<ProbeSpillGlobal>,
    flush_cursor: AtomicUsize,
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
    Resident { batch_idx: usize, row_offset: usize },
    Spilled(SpillFileStream),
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
            BuildNullKeys::Spilled(file) if file.row_count() > 0 => Ok(Some(Self::Spilled(
                SpillFileStream::open(file, runtime).await?,
            ))),
            _ => Ok(None),
        }
    }

    async fn next_chunk(
        &mut self,
        null_keys: &BuildNullKeys,
        right_schema: &SchemaRef,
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
                let has_utf8_view = schema_has_utf8_view(right_schema);
                while *batch_idx < batches.len() {
                    let batch = &batches[*batch_idx];
                    if *row_offset >= batch.num_rows() {
                        *batch_idx += 1;
                        *row_offset = 0;
                        continue;
                    }
                    let slice = slice_next_chunk(batch, row_offset, has_utf8_view)?;
                    if *row_offset >= batch.num_rows() {
                        *batch_idx += 1;
                        *row_offset = 0;
                    }
                    return Ok(Some(slice));
                }
                Ok(None)
            }
            (Self::Spilled(stream), BuildNullKeys::Spilled(_)) => stream.next_chunk(runtime).await,
            _ => unreachable!("NullKeysDrain variant always matches BuildNullKeys"),
        }
    }
}

enum FlushState {
    BeforeBarrier,
    Idle,
    ResidentPartition { part_id: usize, row_cursor: usize },
    SpilledBuildOnly(SpillFileStream),
    SpilledPartition(Box<SpilledPartitionDrain>),
    NullKeys(NullKeysDrain),
    Done,
}

pub struct ProbeLocal {
    part_probes: Box<[Vec<ProbeEntry>; NUM_PARTITIONS]>,
    matched_or_spilled: Vec<bool>,
    scratch: ProbeScratch,
    empty_build_offset: usize,
    active: Option<ResidentProbeCursor>,
    spill: Option<ProbeSpillLocal>,
    flush: FlushState,
}

impl ProbeLocal {
    fn release_streaming_scratch(&mut self) {
        self.active = None;
        for probes in self.part_probes.iter_mut() {
            *probes = Vec::new();
        }
        self.matched_or_spilled = Vec::new();
        self.scratch.release();
    }
}
