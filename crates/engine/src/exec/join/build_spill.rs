use std::mem::size_of;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use tokio::sync::Mutex as AsyncMutex;

use crate::error::EngineResult;
use crate::exec::join::NUM_PARTITIONS;
use crate::exec::join::build::{BuildNullKeys, BuildPartition};
use crate::exec::join::runtime_filter::SplitBlockBloom;
use crate::exec::join::table::PartitionHashTable;
use crate::exec::spill::{MemoryTracker, SpillDir, SpillFile, SpillWriter};

pub(super) const SCATTER_FLUSH_ROWS: usize = 1_024;
const SPILL_WRITE_CHUNK_BYTES: usize = 64 * 1024;
const SPILL_WRITE_CHUNK_ROWS: usize = 4_096;

#[derive(Default)]
pub(super) struct BatchBuffer {
    pub(super) batches: Vec<RecordBatch>,
    pub(super) bytes: usize,
    pub(super) rows: usize,
}

impl BatchBuffer {
    pub(super) fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    pub(super) fn push(&mut self, batch: RecordBatch) -> usize {
        let bytes = batch.get_array_memory_size();
        self.rows = self.rows.saturating_add(batch.num_rows());
        self.bytes = self.bytes.saturating_add(bytes);
        self.batches.push(batch);
        bytes
    }

    fn append_from(&mut self, other: &mut BatchBuffer) {
        if other.batches.is_empty() {
            return;
        }
        self.batches.append(&mut other.batches);
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.rows = self.rows.saturating_add(other.rows);
        other.bytes = 0;
        other.rows = 0;
    }

    fn should_write_spill(&self) -> bool {
        self.bytes >= SPILL_WRITE_CHUNK_BYTES || self.rows >= SPILL_WRITE_CHUNK_ROWS
    }

    fn take(&mut self) -> (Vec<RecordBatch>, usize) {
        let batches = std::mem::take(&mut self.batches);
        let bytes = self.bytes;
        self.bytes = 0;
        self.rows = 0;
        (batches, bytes)
    }
}

#[derive(Default)]
pub(super) struct PartitionBuffer {
    pub(super) data: BatchBuffer,
    pub(super) hashes: Vec<u64>,
    pub(super) key_bytes: usize,
}

impl PartitionBuffer {
    pub(super) fn from_null_buffer(data: BatchBuffer) -> Self {
        Self {
            data,
            hashes: Vec::new(),
            key_bytes: 0,
        }
    }

    pub(super) fn row_count(&self) -> usize {
        self.data.rows
    }

    pub(super) fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    fn hashes_bytes(&self) -> usize {
        self.hashes.len().saturating_mul(size_of::<u64>())
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.data.bytes.saturating_add(self.hashes_bytes())
    }

    fn projected_table_bytes(&self, track_matches: bool) -> usize {
        let rows = self.row_count();
        let key_rows_bytes = self
            .key_bytes
            .saturating_add(rows.saturating_add(1).saturating_mul(size_of::<usize>()))
            .saturating_add(size_of::<arrow::row::Rows>());
        self.data
            .bytes
            .saturating_add(PartitionHashTable::estimate_index_bytes(
                rows,
                track_matches,
            ))
            .saturating_add(key_rows_bytes)
    }

    pub(super) fn should_flush(&self) -> bool {
        self.row_count() >= SCATTER_FLUSH_ROWS
    }

    fn drain_into(&mut self, dst: &mut PartitionBuffer) {
        if self.is_empty() {
            return;
        }
        dst.data.append_from(&mut self.data);
        dst.hashes.append(&mut self.hashes);
        dst.key_bytes = dst.key_bytes.saturating_add(self.key_bytes);
        self.key_bytes = 0;
    }
}

enum PartitionSlot {
    Resident(PartitionBuffer),
    Spilled(BatchBuffer),
}

impl Default for PartitionSlot {
    fn default() -> Self {
        Self::Resident(PartitionBuffer::default())
    }
}

struct SpilledPush {
    hashes: Vec<u64>,
    batches_to_write: Vec<RecordBatch>,
}

impl PartitionSlot {
    fn push(
        &mut self,
        mut buffer: PartitionBuffer,
        memory: &MemoryTracker,
        check_write_chunk: bool,
    ) -> Option<SpilledPush> {
        match self {
            Self::Resident(dst) => {
                let added = buffer.total_bytes();
                buffer.drain_into(dst);
                memory.add(added);
                None
            }
            Self::Spilled(pending) => {
                let prev_bytes = pending.bytes;
                let batch_bytes = buffer.data.bytes;
                let hashes = std::mem::take(&mut buffer.hashes);
                pending.append_from(&mut buffer.data);
                let batches_to_write = if check_write_chunk && pending.should_write_spill() {
                    memory.release(prev_bytes);
                    pending.take().0
                } else {
                    memory.add(batch_bytes);
                    Vec::new()
                };
                Some(SpilledPush {
                    hashes,
                    batches_to_write,
                })
            }
        }
    }
}

#[derive(Default)]
struct PartitionStore {
    slot: Mutex<PartitionSlot>,
    writer: AsyncMutex<Option<SpillWriter>>,
}

#[derive(Clone, Copy)]
enum StoreId {
    Partition(usize),
    NullKeys,
}

enum EvictionTarget {
    Spilled(StoreId),
    Resident(StoreId),
}

pub(super) struct FinalizedSpills {
    pub(super) resident: Vec<(usize, PartitionBuffer)>,
    pub(super) built_partitions: Box<[BuildPartition; NUM_PARTITIONS]>,
    pub(super) null_keys: BuildNullKeys,
    pub(super) spill_dir: Arc<SpillDir>,
    pub(super) has_spilled: bool,
    pub(super) spilled_bloom: Option<SplitBlockBloom>,
    pub(super) bloom_headroom: Option<usize>,
}

struct SpillConfig {
    schema: SchemaRef,
    collect_rf: bool,
    spill_dir: Arc<SpillDir>,
    runtime: Arc<StorageRuntime>,
}

pub(super) struct BuildSpillPool {
    partitions: Box<[PartitionStore; NUM_PARTITIONS]>,
    null_keys: PartitionStore,
    spilled_bloom: OnceLock<Option<SplitBlockBloom>>,
    memory: MemoryTracker,
    config: SpillConfig,
}

impl BuildSpillPool {
    pub(super) fn new(
        schema: SchemaRef,
        collect_rf: bool,
        memory_limit: Option<usize>,
        spill_dir: Option<&Path>,
        runtime: Arc<StorageRuntime>,
    ) -> Self {
        Self {
            partitions: Box::new(std::array::from_fn(|_| PartitionStore::default())),
            null_keys: PartitionStore::default(),
            spilled_bloom: OnceLock::new(),
            memory: MemoryTracker::new(memory_limit),
            config: SpillConfig {
                schema,
                collect_rf,
                spill_dir: Arc::new(SpillDir::new(spill_dir)),
                runtime,
            },
        }
    }

    fn store(&self, id: StoreId) -> &PartitionStore {
        match id {
            StoreId::Partition(part_id) => &self.partitions[part_id],
            StoreId::NullKeys => &self.null_keys,
        }
    }

    fn get_or_init_spilled_bloom(&self) -> Option<&SplitBlockBloom> {
        self.spilled_bloom
            .get_or_init(|| {
                if !self.config.collect_rf {
                    return None;
                }
                let limit = self.memory.limit()?;
                let bloom = SplitBlockBloom::for_spilled_build(limit)?;
                self.memory.add(bloom.byte_size());
                Some(bloom)
            })
            .as_ref()
    }

    fn insert_spilled_hashes(&self, hashes: &[u64]) {
        if hashes.is_empty() {
            return;
        }
        if let Some(bloom) = self.get_or_init_spilled_bloom() {
            for &hash in hashes {
                bloom.insert(hash);
            }
        }
    }

    async fn write_batches(&self, id: StoreId, batches: Vec<RecordBatch>) -> EngineResult<()> {
        if batches.is_empty() {
            return Ok(());
        }
        let mut writer_guard = self.store(id).writer.lock().await;
        if writer_guard.is_none() {
            *writer_guard = Some(
                SpillWriter::create(
                    self.config.spill_dir.clone(),
                    self.config.schema.clone(),
                    &self.config.runtime,
                )
                .await?,
            );
        }
        writer_guard
            .as_mut()
            .expect("writer initialized above")
            .append_batches(batches, &self.config.runtime)
            .await
    }

    pub(super) async fn append_partition(
        &self,
        part_id: usize,
        buffer: PartitionBuffer,
    ) -> EngineResult<()> {
        self.append_buffer(StoreId::Partition(part_id), buffer)
            .await
    }

    pub(super) async fn append_null_buffer(&self, buffer: BatchBuffer) -> EngineResult<()> {
        self.append_buffer(StoreId::NullKeys, PartitionBuffer::from_null_buffer(buffer))
            .await
    }

    async fn append_buffer(&self, id: StoreId, buffer: PartitionBuffer) -> EngineResult<()> {
        if buffer.is_empty() {
            return Ok(());
        }
        let spilled = self
            .store(id)
            .slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(buffer, &self.memory, true);
        if let Some(pushed) = spilled {
            self.insert_spilled_hashes(&pushed.hashes);
            if !pushed.batches_to_write.is_empty() {
                self.write_batches(id, pushed.batches_to_write).await?;
            }
        }
        Ok(())
    }

    pub(super) fn combine_partition(&mut self, part_id: usize, buffer: PartitionBuffer) {
        if buffer.is_empty() {
            return;
        }
        let spilled_hashes = self.partitions[part_id]
            .slot
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .push(buffer, &self.memory, false)
            .map(|pushed| pushed.hashes);
        if let Some(hashes) = spilled_hashes {
            self.insert_spilled_hashes(&hashes);
        }
    }

    pub(super) fn combine_null_buffer(&mut self, buffer: BatchBuffer) {
        if buffer.is_empty() {
            return;
        }
        self.null_keys
            .slot
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .push(
                PartitionBuffer::from_null_buffer(buffer),
                &self.memory,
                false,
            );
    }

    fn pick_eviction_target(&self) -> Option<EvictionTarget> {
        let mut best_spilled: Option<(StoreId, usize)> = None;
        let mut best_resident: Option<(StoreId, usize)> = None;
        let all_ids = (0..NUM_PARTITIONS)
            .map(StoreId::Partition)
            .chain(std::iter::once(StoreId::NullKeys));

        for id in all_ids {
            let slot = self
                .store(id)
                .slot
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match &*slot {
                PartitionSlot::Spilled(pending)
                    if pending.bytes > 0 && best_spilled.is_none_or(|(_, b)| pending.bytes > b) =>
                {
                    best_spilled = Some((id, pending.bytes));
                }
                PartitionSlot::Resident(buf) => {
                    let bytes = buf.total_bytes();
                    if bytes > 0 && best_resident.is_none_or(|(_, b)| bytes > b) {
                        best_resident = Some((id, bytes));
                    }
                }
                _ => {}
            }
        }

        match (best_spilled, best_resident) {
            (Some((sid, sbytes)), Some((_, rbytes)))
                if sbytes >= SPILL_WRITE_CHUNK_BYTES / 2 || sbytes >= rbytes =>
            {
                Some(EvictionTarget::Spilled(sid))
            }
            (_, Some((rid, _))) => Some(EvictionTarget::Resident(rid)),
            (Some((sid, _)), None) => Some(EvictionTarget::Spilled(sid)),
            (None, None) => None,
        }
    }

    pub(super) async fn evict_if_over_limit(&self) -> EngineResult<()> {
        while self.memory.is_over_limit() {
            let Some(target) = self.pick_eviction_target() else {
                break;
            };
            match target {
                EvictionTarget::Spilled(id) => {
                    let batches = {
                        let mut slot = self
                            .store(id)
                            .slot
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        match &mut *slot {
                            PartitionSlot::Spilled(pending) if pending.bytes > 0 => {
                                let (batches, bytes) = pending.take();
                                self.memory.release(bytes);
                                Some(batches)
                            }
                            _ => None,
                        }
                    };
                    if let Some(batches) = batches {
                        self.write_batches(id, batches).await?;
                    }
                }
                EvictionTarget::Resident(id) => {
                    // Initialize spilled Bloom before flipping a keyed partition to Spilled so
                    // concurrent writers observing Spilled always see the initialized Bloom.
                    if matches!(id, StoreId::Partition(_)) {
                        let _ = self.get_or_init_spilled_bloom();
                    }
                    let evicted = {
                        let mut slot = self
                            .store(id)
                            .slot
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        match &mut *slot {
                            PartitionSlot::Resident(buf) if !buf.is_empty() => {
                                let buf = std::mem::take(buf);
                                *slot = PartitionSlot::Spilled(BatchBuffer::default());
                                self.memory.release(buf.total_bytes());
                                Some(buf)
                            }
                            _ => None,
                        }
                    };
                    if let Some(buf) = evicted {
                        self.insert_spilled_hashes(&buf.hashes);
                        drop(buf.hashes);
                        self.write_batches(id, buf.data.batches).await?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) async fn finish_spills(
        self,
        track_matches: bool,
        total_non_null_rows: usize,
    ) -> EngineResult<FinalizedSpills> {
        let BuildSpillPool {
            partitions,
            null_keys,
            spilled_bloom,
            memory,
            config,
        } = self;

        let (null_keys, mut null_bytes) = match null_keys
            .slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            PartitionSlot::Resident(buf) => {
                (BuildNullKeys::Resident(buf.data.batches), buf.data.bytes)
            }
            PartitionSlot::Spilled(pending) => {
                match finish_spill_writer(null_keys.writer.into_inner(), pending.batches, &config)
                    .await?
                {
                    Some(file) => (BuildNullKeys::Spilled(file), 0),
                    None => (BuildNullKeys::Resident(Vec::new()), 0),
                }
            }
        };

        let mut built_partitions: Box<[BuildPartition; NUM_PARTITIONS]> =
            Box::new(std::array::from_fn(|_| BuildPartition::Empty));
        let mut resident: Vec<(usize, PartitionBuffer)> = Vec::new();
        let mut has_spilled = false;
        for (part_id, store) in partitions.into_iter().enumerate() {
            match store.slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
                PartitionSlot::Resident(buffer) if !buffer.is_empty() => {
                    resident.push((part_id, buffer));
                }
                PartitionSlot::Resident(_) => {}
                PartitionSlot::Spilled(pending) => {
                    if let Some(file) =
                        finish_spill_writer(store.writer.into_inner(), pending.batches, &config)
                            .await?
                    {
                        built_partitions[part_id] = BuildPartition::Spilled(file);
                        has_spilled = true;
                    }
                }
            }
        }

        let mut finalized = FinalizedSpills {
            resident,
            built_partitions,
            null_keys,
            spill_dir: config.spill_dir.clone(),
            has_spilled,
            spilled_bloom: spilled_bloom
                .into_inner()
                .flatten()
                .filter(|b| b.is_useful_for(total_non_null_rows)),
            bloom_headroom: None,
        };

        if let Some(limit) = memory.limit() {
            finalized
                .evict_resident_to_fit(
                    limit,
                    &mut null_bytes,
                    track_matches,
                    total_non_null_rows,
                    &config,
                )
                .await?;
        }

        Ok(finalized)
    }
}

impl FinalizedSpills {
    async fn evict_resident_to_fit(
        &mut self,
        limit: usize,
        null_bytes: &mut usize,
        track_matches: bool,
        total_non_null_rows: usize,
        config: &SpillConfig,
    ) -> EngineResult<()> {
        let mut total_resident_projected: usize = self
            .resident
            .iter()
            .map(|(_, buf)| buf.projected_table_bytes(track_matches))
            .sum();

        loop {
            let bloom_bytes = if self.has_spilled {
                self.spilled_bloom.as_ref().map_or(0, |b| b.byte_size())
            } else {
                0
            };
            let used_projected = total_resident_projected
                .saturating_add(*null_bytes)
                .saturating_add(bloom_bytes);
            if used_projected <= limit {
                self.bloom_headroom = (!self.has_spilled).then_some(limit - used_projected);
                return Ok(());
            }

            let largest_part = self
                .resident
                .iter()
                .enumerate()
                .max_by_key(|(_, (_, buf))| buf.projected_table_bytes(track_matches))
                .map(|(idx, (_, buf))| (idx, buf.projected_table_bytes(track_matches)));
            let spill_nulls = match largest_part {
                Some((_, part_bytes)) => *null_bytes > part_bytes,
                None => *null_bytes > 0,
            };

            if spill_nulls {
                let prev =
                    std::mem::replace(&mut self.null_keys, BuildNullKeys::Resident(Vec::new()));
                *null_bytes = 0;
                if let BuildNullKeys::Resident(batches) = prev
                    && let Some(file) = finish_spill_writer(None, batches, config).await?
                {
                    self.null_keys = BuildNullKeys::Spilled(file);
                }
                continue;
            }

            let Some((idx, part_projected)) = largest_part else {
                return Ok(());
            };
            let (part_id, buf) = self.resident.swap_remove(idx);
            if !self.has_spilled {
                self.has_spilled = true;
                if self.spilled_bloom.is_none() && config.collect_rf {
                    self.spilled_bloom = SplitBlockBloom::for_spilled_build(limit)
                        .filter(|b| b.is_useful_for(total_non_null_rows));
                }
            }
            if let Some(bloom) = self.spilled_bloom.as_mut() {
                for &hash in &buf.hashes {
                    bloom.insert_mut(hash);
                }
            }
            let file = finish_spill_writer(None, buf.data.batches, config).await?;
            total_resident_projected = total_resident_projected.saturating_sub(part_projected);
            if let Some(file) = file {
                self.built_partitions[part_id] = BuildPartition::Spilled(file);
            }
        }
    }
}

async fn finish_spill_writer(
    mut writer: Option<SpillWriter>,
    pending: Vec<RecordBatch>,
    config: &SpillConfig,
) -> EngineResult<Option<SpillFile>> {
    if writer.is_none() && pending.is_empty() {
        return Ok(None);
    }
    if writer.is_none() {
        writer = Some(
            SpillWriter::create(
                config.spill_dir.clone(),
                config.schema.clone(),
                &config.runtime,
            )
            .await?,
        );
    }
    let mut writer = writer.expect("writer initialized above");
    if !pending.is_empty() {
        writer.append_batches(pending, &config.runtime).await?;
    }
    Ok(Some(writer.finish(&config.runtime).await?))
}
