use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use tokio::task::JoinSet;

use crate::error::{EngineError, EngineResult};
use crate::exec::join::probe_materialize::slice_next_chunk;
use crate::exec::join::sync::DrainBudget;
use crate::exec::join::{
    BatchBuffer, NUM_PARTITIONS, schema_has_utf8_view, take_partition_batch,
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

    pub(super) fn drain_budget(&self) -> &DrainBudget {
        &self.drain_budget
    }

    pub(super) fn runtime(&self) -> &StorageRuntime {
        &self.runtime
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
    has_utf8_view: bool,
}

impl SpillFileStream {
    pub(super) async fn open(file: &SpillFile, runtime: &StorageRuntime) -> EngineResult<Self> {
        let has_utf8_view = schema_has_utf8_view(file.schema());
        Ok(Self {
            reader: SpillReader::open(file, runtime).await?,
            current: None,
            row_offset: 0,
            has_utf8_view,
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
                let slice = slice_next_chunk(batch, &mut self.row_offset, self.has_utf8_view)?;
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
