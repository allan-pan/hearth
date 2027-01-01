use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use arrow::row::Rows;
use storage::runtime::StorageRuntime;
use tokio::task::JoinSet;

use crate::error::{EngineError, EngineResult};
use crate::exec::DEFAULT_BATCH_SIZE;
use crate::exec::join::build::{HashBuildState, SpilledBuild};
use crate::exec::join::probe_materialize::{ProbeOutputSpec, ProbeScratch, slice_next_chunk};
use crate::exec::join::sync::{DrainBudget, DrainPermit};
use crate::exec::join::table::PartitionHashTable;
use crate::exec::join::{
    BatchBuffer, NUM_PARTITIONS, concat_or_pop, eval_join_keys, hash_key, take_partition_batch,
    worker_staging_byte_cap,
};
use crate::exec::spill::{
    SPILL_IO_BUFFER_BYTES, SpillDir, SpillFile, SpillReader, SpillWriterSlot,
};

pub(super) struct ProbeSpillGlobal {
    writers: Box<[SpillWriterSlot; NUM_PARTITIONS]>,
    probe_files: OnceLock<Box<[Option<SpillFile>; NUM_PARTITIONS]>>,
    drain_budget: DrainBudget,
    staging_byte_cap: Option<usize>,
    left_schema: SchemaRef,
    spill_dir: Arc<SpillDir>,
    runtime: Arc<StorageRuntime>,
}

impl ProbeSpillGlobal {
    pub(super) fn new(
        left_schema: SchemaRef,
        spill_dir: Arc<SpillDir>,
        runtime: Arc<StorageRuntime>,
        drain_limit: Option<usize>,
        worker_count: usize,
    ) -> Self {
        Self {
            writers: Box::new(std::array::from_fn(|_| SpillWriterSlot::default())),
            probe_files: OnceLock::new(),
            drain_budget: DrainBudget::new(drain_limit),
            staging_byte_cap: worker_staging_byte_cap(drain_limit, worker_count),
            left_schema,
            spill_dir,
            runtime,
        }
    }

    pub(super) fn cancel(&self) {
        self.drain_budget.cancel();
    }

    pub(super) async fn append_batches(
        &self,
        part_id: usize,
        batches: Vec<RecordBatch>,
    ) -> EngineResult<()> {
        self.writers[part_id]
            .append_batches(&self.spill_dir, &self.left_schema, batches, &self.runtime)
            .await
    }

    pub(super) async fn finish_probe_writers(&self) -> EngineResult<()> {
        let mut active = Vec::new();
        for (part_id, slot) in self.writers.iter().enumerate() {
            if let Some(writer) = slot.take().await {
                active.push((part_id, writer));
            }
        }
        let mut files: Box<[Option<SpillFile>; NUM_PARTITIONS]> =
            Box::new(std::array::from_fn(|_| None));
        if active.len() <= 1 {
            for (part_id, writer) in active {
                let file = writer.finish(&self.runtime).await?;
                if file.row_count() > 0 {
                    files[part_id] = Some(file);
                }
            }
        } else {
            let mut join_set = JoinSet::new();
            for (part_id, writer) in active {
                let runtime = self.runtime.clone();
                join_set.spawn_on(
                    async move {
                        let file = writer.finish(&runtime).await?;
                        Ok::<_, EngineError>((part_id, file))
                    },
                    self.runtime.handle(),
                );
            }
            while let Some(joined) = join_set.join_next().await {
                match joined {
                    Ok(Ok((part_id, file))) => {
                        if file.row_count() > 0 {
                            files[part_id] = Some(file);
                        }
                    }
                    Ok(Err(err)) => return Err(err),
                    Err(join_err) if join_err.is_panic() => {
                        std::panic::resume_unwind(join_err.into_panic());
                    }
                    Err(join_err) => {
                        return Err(EngineError::Execution(format!(
                            "hash join probe spill finish task failed: {join_err}"
                        )));
                    }
                }
            }
        }
        assert!(
            self.probe_files.set(files).is_ok(),
            "finish_probe_writers called once by barrier leader"
        );
        Ok(())
    }

    pub(super) fn probe_file(&self, part_id: usize) -> Option<&SpillFile> {
        self.probe_files
            .get()
            .expect("probe_files finalized by barrier leader")[part_id]
            .as_ref()
    }
}

pub(super) struct ProbeSpillLocal {
    staging: Box<[BatchBuffer; NUM_PARTITIONS]>,
    staging_bytes: usize,
    spill_indices: Box<[Vec<u32>; NUM_PARTITIONS]>,
}

impl ProbeSpillLocal {
    pub(super) fn new() -> Self {
        Self {
            staging: Box::new(std::array::from_fn(|_| BatchBuffer::default())),
            staging_bytes: 0,
            spill_indices: Box::new(std::array::from_fn(|_| Vec::new())),
        }
    }

    pub(super) fn push_row(&mut self, part_id: usize, row_idx: u32) {
        self.spill_indices[part_id].push(row_idx);
    }

    async fn flush_bucket(
        &mut self,
        part_id: usize,
        global: &ProbeSpillGlobal,
    ) -> EngineResult<()> {
        if self.staging[part_id].is_empty() {
            return Ok(());
        }
        let (batches, bytes) = self.staging[part_id].take();
        self.staging_bytes = self.staging_bytes.saturating_sub(bytes);
        global.append_batches(part_id, batches).await
    }

    async fn enforce_staging_cap(&mut self, global: &ProbeSpillGlobal) -> EngineResult<()> {
        if let Some(cap) = global.staging_byte_cap
            && self.staging_bytes > cap
        {
            let target = cap / 2;
            while self.staging_bytes > target {
                let (part_id, bytes) = self
                    .staging
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, b)| b.bytes)
                    .map(|(idx, b)| (idx, b.bytes))
                    .expect("staging has NUM_PARTITIONS buckets");
                if bytes == 0 {
                    break;
                }
                self.flush_bucket(part_id, global).await?;
            }
        }
        Ok(())
    }

    pub(super) async fn scatter_and_flush(
        &mut self,
        input: &RecordBatch,
        left_has_utf8_view: bool,
        global: &ProbeSpillGlobal,
    ) -> EngineResult<()> {
        let num_rows = input.num_rows();
        for part_id in 0..NUM_PARTITIONS {
            let count = self.spill_indices[part_id].len();
            if count == 0 {
                continue;
            }
            let full_batch = count == num_rows;
            let part_batch =
                take_partition_batch(input, &self.spill_indices[part_id], left_has_utf8_view)?;
            self.spill_indices[part_id].clear();
            let added = self.staging[part_id].push(part_batch);
            self.staging_bytes = self.staging_bytes.saturating_add(added);
            if self.staging[part_id].bytes >= SPILL_IO_BUFFER_BYTES {
                self.flush_bucket(part_id, global).await?;
            }
            self.enforce_staging_cap(global).await?;
            if full_batch {
                break;
            }
        }
        Ok(())
    }

    pub(super) async fn flush_all(
        mut self,
        global: &ProbeSpillGlobal,
        cancelled: &AtomicBool,
    ) -> EngineResult<()> {
        for part_id in 0..NUM_PARTITIONS {
            if cancelled.load(Ordering::Acquire) {
                return Ok(());
            }
            if !self.staging[part_id].is_empty() {
                self.flush_bucket(part_id, global).await?;
            }
        }
        Ok(())
    }
}

pub(super) struct SpillFileStream {
    reader: SpillReader,
    current: Option<RecordBatch>,
    row_offset: usize,
}

impl SpillFileStream {
    pub(super) async fn open(file: &SpillFile, runtime: &StorageRuntime) -> EngineResult<Self> {
        Ok(Self {
            reader: SpillReader::open(file, runtime).await?,
            current: None,
            row_offset: 0,
        })
    }

    pub(super) async fn next_chunk(
        &mut self,
        runtime: &StorageRuntime,
    ) -> EngineResult<Option<RecordBatch>> {
        loop {
            if let Some(batch) = self.current.as_ref()
                && self.row_offset < batch.num_rows()
            {
                let slice = slice_next_chunk(batch, &mut self.row_offset);
                if self.row_offset >= batch.num_rows() {
                    self.current = None;
                    self.row_offset = 0;
                }
                return Ok(Some(slice));
            }
            match self.reader.next_batch(runtime).await? {
                Some(next) if next.num_rows() > 0 => {
                    self.current = Some(next);
                    self.row_offset = 0;
                }
                Some(_) => {}
                None => return Ok(None),
            }
        }
    }
}

struct SingleTableProbeBatch {
    batch: RecordBatch,
    key_rows: Rows,
    row_idx: usize,
    active_chain: Option<(u64, u32)>,
    probe_matched: Vec<bool>,
    unmatched_cursor: usize,
}

impl SingleTableProbeBatch {
    fn new(
        batch: RecordBatch,
        spec: &ProbeOutputSpec,
        build: &HashBuildState,
        track_probe_matches: bool,
    ) -> EngineResult<Self> {
        let keys = eval_join_keys(&batch, &spec.left_keys)?;
        debug_assert!(
            keys.all_valid(),
            "spilled probe partition must not contain null keys"
        );
        let key_rows = build.converter.convert_columns(&keys.arrays)?;
        let probe_matched = if track_probe_matches {
            vec![false; batch.num_rows()]
        } else {
            Vec::new()
        };
        Ok(Self {
            batch,
            key_rows,
            row_idx: 0,
            active_chain: None,
            probe_matched,
            unmatched_cursor: 0,
        })
    }

    fn is_done(&self, emit_unmatched_probe: bool) -> bool {
        let num_rows = self.batch.num_rows();
        self.row_idx >= num_rows && (!emit_unmatched_probe || self.unmatched_cursor >= num_rows)
    }

    fn step_probe(
        &mut self,
        table: &mut PartitionHashTable,
        spec: &ProbeOutputSpec,
        scratch: &mut ProbeScratch,
        cancelled: &AtomicBool,
    ) -> EngineResult<Option<RecordBatch>> {
        let emits_unmatched_probe = spec.join_type.emits_unmatched_probe();
        let emits_unmatched_build = spec.join_type.emits_unmatched_build();
        let part_stop_rows = spec.part_stop_rows();
        let num_rows = self.batch.num_rows();
        let mut pending = Vec::new();
        let mut pending_rows = 0usize;

        while self.row_idx < num_rows && pending_rows < part_stop_rows {
            if cancelled.load(Ordering::Acquire) {
                return Ok(None);
            }
            let budget = DEFAULT_BATCH_SIZE - pending_rows;
            scratch.left_indices.clear();
            scratch.right_indices.clear();

            while self.row_idx < num_rows && scratch.left_indices.len() < budget {
                let row_bytes = self.key_rows.row(self.row_idx);
                let (hash, mut chain) = match self.active_chain.take() {
                    Some((hash, cursor)) => (hash, Some(cursor)),
                    None => {
                        let hash = hash_key(row_bytes.as_ref());
                        (hash, table.bucket_head(hash))
                    }
                };
                while scratch.left_indices.len() < budget {
                    let Some(build_row) = table.probe_next(&mut chain, hash, row_bytes.as_ref())
                    else {
                        break;
                    };
                    scratch.left_indices.push(self.row_idx as u32);
                    scratch.right_indices.push(build_row);
                }
                if let Some(cursor) = chain {
                    self.active_chain = Some((hash, cursor));
                    break;
                }
                self.row_idx += 1;
            }

            if scratch.left_indices.is_empty() {
                continue;
            }

            let (build_batch, mut build_marker) = table.batch_and_marker_mut();
            let matched = spec.materialize_matches(
                &self.batch,
                build_batch,
                &scratch.left_indices,
                &scratch.right_indices,
                emits_unmatched_probe.then_some(self.probe_matched.as_mut_slice()),
                |build_row| {
                    if emits_unmatched_build {
                        build_marker.mark(build_row);
                    }
                },
            )?;
            if let Some(batch) = matched {
                pending_rows += batch.num_rows();
                pending.push(batch);
            }
        }

        if emits_unmatched_probe
            && self.row_idx >= num_rows
            && pending_rows < DEFAULT_BATCH_SIZE
            && self.unmatched_cursor < num_rows
            && let Some(batch) = spec.emit_unmatched_probe_chunk(
                &self.batch,
                &self.probe_matched,
                &mut self.unmatched_cursor,
                DEFAULT_BATCH_SIZE - pending_rows,
                &mut scratch.unmatched_indices,
            )?
        {
            pending.push(batch);
        }

        spec.combine_pending(pending)
    }
}

enum DrainPhase {
    Probing,
    UnmatchedBuild { row_cursor: usize },
    Done,
}

pub(super) struct SpilledPartitionDrain {
    _permit: DrainPermit,
    table: PartitionHashTable,
    probe_reader: SpillReader,
    active_batch: Option<SingleTableProbeBatch>,
    phase: DrainPhase,
}

impl SpilledPartitionDrain {
    pub(super) async fn open(
        spilled_build: &SpilledBuild,
        probe_file: &SpillFile,
        build: &HashBuildState,
        spill: &ProbeSpillGlobal,
        track_matches: bool,
        cancelled: &AtomicBool,
    ) -> EngineResult<Option<Self>> {
        if cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let needed = spilled_build.projected_table_bytes(track_matches);
        if !spill.drain_budget.fits_single_chunk(needed) {
            return Err(EngineError::NotSupported(
                "oversized spilled hash join partition requires chunked skew fallback".to_string(),
            ));
        }
        let Some(permit) = spill.drain_budget.acquire(needed).await else {
            return Ok(None);
        };

        let mut build_reader = SpillReader::open(&spilled_build.file, &spill.runtime).await?;
        let mut build_batches = Vec::new();
        while let Some(batch) = build_reader.next_batch(&spill.runtime).await? {
            if cancelled.load(Ordering::Acquire) {
                return Ok(None);
            }
            if batch.num_rows() > 0 {
                build_batches.push(batch);
            }
        }
        if cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let build_batch = if build_batches.is_empty() {
            RecordBatch::new_empty(build.right_schema.clone())
        } else {
            concat_or_pop(&build.right_schema, &mut build_batches)?
        };
        let keys = eval_join_keys(&build_batch, &build.right_keys)?;
        debug_assert!(
            keys.all_valid(),
            "spilled build partition must not contain null keys"
        );
        let key_rows = build.converter.convert_columns(&keys.arrays)?;
        let table = PartitionHashTable::build(build_batch, key_rows, None, track_matches)?;
        let probe_reader = SpillReader::open(probe_file, &spill.runtime).await?;

        Ok(Some(Self {
            _permit: permit,
            table,
            probe_reader,
            active_batch: None,
            phase: DrainPhase::Probing,
        }))
    }

    pub(super) async fn next_batch(
        &mut self,
        spec: &ProbeOutputSpec,
        build: &HashBuildState,
        scratch: &mut ProbeScratch,
        runtime: &StorageRuntime,
        cancelled: &AtomicBool,
    ) -> EngineResult<Option<RecordBatch>> {
        let emits_unmatched_probe = spec.join_type.emits_unmatched_probe();
        let emits_unmatched_build = spec.join_type.emits_unmatched_build();

        loop {
            if cancelled.load(Ordering::Acquire) {
                self.phase = DrainPhase::Done;
                return Ok(None);
            }

            match &mut self.phase {
                DrainPhase::Done => return Ok(None),
                DrainPhase::Probing => {
                    if self.active_batch.is_none() {
                        match self.probe_reader.next_batch(runtime).await? {
                            Some(batch) if batch.num_rows() > 0 => {
                                self.active_batch = Some(SingleTableProbeBatch::new(
                                    batch,
                                    spec,
                                    build,
                                    emits_unmatched_probe,
                                )?);
                            }
                            Some(_) => continue,
                            None => {
                                self.phase = if emits_unmatched_build {
                                    DrainPhase::UnmatchedBuild { row_cursor: 0 }
                                } else {
                                    DrainPhase::Done
                                };
                                continue;
                            }
                        }
                    }

                    let active = self.active_batch.as_mut().expect("active_batch populated");
                    let out = active.step_probe(&mut self.table, spec, scratch, cancelled)?;
                    if cancelled.load(Ordering::Acquire) {
                        self.phase = DrainPhase::Done;
                        return Ok(None);
                    }
                    if active.is_done(emits_unmatched_probe) {
                        self.active_batch = None;
                    }
                    if let Some(out) = out {
                        return Ok(Some(out));
                    }
                }
                DrainPhase::UnmatchedBuild { row_cursor } => {
                    if let Some(out) = spec.emit_unmatched_build_chunk(
                        &self.table,
                        row_cursor,
                        &mut scratch.unmatched_indices,
                    )? {
                        if *row_cursor >= self.table.num_rows() {
                            self.phase = DrainPhase::Done;
                        }
                        return Ok(Some(out));
                    }
                    self.phase = DrainPhase::Done;
                    return Ok(None);
                }
            }
        }
    }
}
