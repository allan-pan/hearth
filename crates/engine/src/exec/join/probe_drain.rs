use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};

use arrow::compute::concat_batches;
use arrow::record_batch::RecordBatch;
use arrow::row::Rows;
use storage::runtime::StorageRuntime;

use crate::error::EngineResult;
use crate::exec::DEFAULT_BATCH_SIZE;
use crate::exec::join::build::{HashBuildState, SpilledBuild};
use crate::exec::join::probe_materialize::{ProbeOutputSpec, ProbeScratch};
use crate::exec::join::probe_spill::ProbeSpillGlobal;
use crate::exec::join::sync::DrainPermit;
use crate::exec::join::table::PartitionHashTable;
use crate::exec::join::{
    compact_utf8_view, concat_or_pop, eval_join_keys, hash_key, schema_has_utf8_view,
};
use crate::exec::spill::{SPILL_COALESCE_MAX_BYTES, SpillFile, SpillReader};
use crate::logical::JoinType;

struct RowBitset {
    words: Vec<u64>,
    len: usize,
}

impl RowBitset {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            len,
        }
    }

    fn byte_size(&self) -> usize {
        self.words.len().saturating_mul(size_of::<u64>())
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx / 64] |= 1u64 << (idx % 64);
    }

    #[inline]
    fn is_set(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len);
        (self.words[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    fn has_unset(&self) -> bool {
        let full_words = self.len / 64;
        if self.words[..full_words].iter().any(|&w| w != u64::MAX) {
            return true;
        }
        let rem = self.len % 64;
        if rem > 0 {
            let mask = (1u64 << rem) - 1;
            return (self.words[full_words] & mask) != mask;
        }
        false
    }
}

enum ProbeMatchTracker {
    None,
    Inline(Vec<bool>),
    Bitset(RowBitset),
}

impl ProbeMatchTracker {
    fn prepare_batch(&mut self, num_rows: usize) {
        if let Self::Inline(matched) = self {
            matched.clear();
            matched.resize(num_rows, false);
        }
    }

    #[inline]
    fn mark(&mut self, batch_start: usize, probe_row: u32) {
        match self {
            Self::None => {}
            Self::Inline(matched) => matched[probe_row as usize] = true,
            Self::Bitset(bitset) => bitset.set(batch_start + probe_row as usize),
        }
    }

    fn is_inline(&self) -> bool {
        matches!(self, Self::Inline(_))
    }
}

struct ActiveProbeBatch {
    batch: RecordBatch,
    key_rows: Rows,
    batch_start: usize,
    row_idx: usize,
    active_chain: Option<(u64, u32)>,
    unmatched_cursor: usize,
}

impl ActiveProbeBatch {
    fn new(
        batch: RecordBatch,
        batch_start: usize,
        spec: &ProbeOutputSpec,
        build: &HashBuildState,
    ) -> EngineResult<Self> {
        let keys = eval_join_keys(&batch, &spec.left_keys)?;
        debug_assert!(
            keys.all_valid(),
            "spilled probe partition must not contain null keys"
        );
        let key_rows = build.converter.convert_columns(&keys.arrays)?;
        Ok(Self {
            batch,
            key_rows,
            batch_start,
            row_idx: 0,
            active_chain: None,
            unmatched_cursor: 0,
        })
    }

    fn is_done(&self, inline_unmatched: bool) -> bool {
        let num_rows = self.batch.num_rows();
        self.row_idx >= num_rows && (!inline_unmatched || self.unmatched_cursor >= num_rows)
    }

    fn step_probe(
        &mut self,
        table: &mut PartitionHashTable,
        spec: &ProbeOutputSpec,
        scratch: &mut ProbeScratch,
        pending: &mut Vec<RecordBatch>,
        cancelled: &AtomicBool,
        mut on_probe_match: impl FnMut(u32),
    ) -> EngineResult<usize> {
        let emits_unmatched_build = spec.join_type.emits_unmatched_build();
        let part_stop_rows = spec.part_stop_rows();
        let num_rows = self.batch.num_rows();
        let mut pending_rows = 0usize;

        while self.row_idx < num_rows && pending_rows < part_stop_rows {
            if cancelled.load(Ordering::Acquire) {
                return Ok(pending_rows);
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
                |probe_row, build_row| {
                    on_probe_match(probe_row);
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

        Ok(pending_rows)
    }
}

struct PendingBuildBatch {
    batch: RecordBatch,
    offset: usize,
    orig_bytes: usize,
}

impl PendingBuildBatch {
    fn new(batch: RecordBatch) -> Self {
        let orig_bytes = batch.get_array_memory_size();
        Self {
            batch,
            offset: 0,
            orig_bytes,
        }
    }

    fn remaining_rows(&self) -> usize {
        self.batch.num_rows() - self.offset
    }

    fn estimated_remaining_bytes(&self) -> usize {
        let orig_rows = self.batch.num_rows().max(1);
        ((self.orig_bytes as u128 * self.remaining_rows() as u128) / orig_rows as u128) as usize
    }

    fn take_prefix(&mut self, rows: usize, has_utf8_view: bool) -> EngineResult<RecordBatch> {
        let orig_rows = self.batch.num_rows();
        if self.offset == 0 && rows == orig_rows {
            self.offset = orig_rows;
            return Ok(self.batch.clone());
        }
        let slice = self.batch.slice(self.offset, rows);
        self.offset += rows;
        let copied = concat_batches(&self.batch.schema(), std::iter::once(&slice))?;
        if has_utf8_view {
            compact_utf8_view(copied)
        } else {
            Ok(copied)
        }
    }
}

struct BuildChunkLoader {
    reader: SpillReader,
    pending: Option<PendingBuildBatch>,
    avg_key_bytes_per_row: usize,
    chunk_budget: usize,
    right_has_utf8_view: bool,
}

impl BuildChunkLoader {
    async fn next_chunk(
        &mut self,
        build: &HashBuildState,
        runtime: &StorageRuntime,
        track_matches: bool,
        cancelled: &AtomicBool,
    ) -> EngineResult<Option<RecordBatch>> {
        let mut chunk_batches = Vec::new();
        let mut chunk_data_bytes = 0usize;
        let mut chunk_rows = 0usize;

        loop {
            if cancelled.load(Ordering::Acquire) {
                return Ok(None);
            }
            let mut pending = match self.pending.take() {
                Some(p) if p.remaining_rows() > 0 => p,
                _ => match self.reader.next_batch(runtime).await? {
                    Some(batch) if batch.num_rows() > 0 => PendingBuildBatch::new(batch),
                    Some(_) => continue,
                    None => break,
                },
            };

            let rem_rows = pending.remaining_rows();
            let rem_bytes = pending.estimated_remaining_bytes();
            let new_data = chunk_data_bytes.saturating_add(rem_bytes);
            let new_rows = chunk_rows.saturating_add(rem_rows);
            let new_keys = new_rows.saturating_mul(self.avg_key_bytes_per_row);
            let new_projected = PartitionHashTable::estimate_total_bytes(
                new_data,
                new_rows,
                new_keys,
                track_matches,
            );

            if new_projected <= self.chunk_budget {
                let batch = pending.take_prefix(rem_rows, self.right_has_utf8_view)?;
                chunk_data_bytes = chunk_data_bytes.saturating_add(batch.get_array_memory_size());
                chunk_rows = new_rows;
                chunk_batches.push(batch);
                continue;
            }

            let take_rows = largest_fitting_prefix(
                chunk_data_bytes,
                chunk_rows,
                rem_rows,
                rem_bytes,
                self.avg_key_bytes_per_row,
                track_matches,
                self.chunk_budget,
            );
            if take_rows == 0 {
                self.pending = Some(pending);
                break;
            }
            let head = pending.take_prefix(take_rows, self.right_has_utf8_view)?;
            if pending.remaining_rows() > 0 {
                self.pending = Some(pending);
            }
            chunk_batches.push(head);
            break;
        }

        if chunk_batches.is_empty() {
            Ok(None)
        } else {
            Ok(Some(concat_or_pop(
                &build.right_schema,
                &mut chunk_batches,
            )?))
        }
    }
}

fn largest_fitting_prefix(
    base_data: usize,
    base_rows: usize,
    rem_rows: usize,
    rem_bytes: usize,
    avg_key_bytes_per_row: usize,
    track_matches: bool,
    chunk_budget: usize,
) -> usize {
    let min_rows = usize::from(base_rows == 0);
    if rem_rows <= min_rows {
        return min_rows;
    }
    let fits = |take: usize| {
        let est_data = base_data
            .saturating_add(((rem_bytes as u128 * take as u128) / rem_rows as u128) as usize);
        let total_rows = base_rows.saturating_add(take);
        let est_keys = total_rows.saturating_mul(avg_key_bytes_per_row);
        PartitionHashTable::estimate_total_bytes(est_data, total_rows, est_keys, track_matches)
            <= chunk_budget
    };
    if min_rows == 0 && !fits(1) {
        return 0;
    }
    let mut lo = 1usize;
    let mut hi = rem_rows - 1;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

struct UnmatchedProbeBatch {
    batch: RecordBatch,
    batch_start: usize,
    cursor: usize,
}

enum DrainPhase {
    LoadNextChunk,
    Probing {
        table: Box<PartitionHashTable>,
        probe_reader: SpillReader,
        active: Option<Box<ActiveProbeBatch>>,
        global_row_offset: usize,
    },
    UnmatchedBuild {
        table: Box<PartitionHashTable>,
        row_cursor: usize,
    },
    UnmatchedProbe {
        bitset: RowBitset,
        probe_reader: SpillReader,
        active: Option<UnmatchedProbeBatch>,
        global_row_offset: usize,
    },
    Done,
}

pub(super) struct SpilledPartitionDrain {
    _permit: DrainPermit,
    part_id: usize,
    build_loader: Option<BuildChunkLoader>,
    probe_tracker: ProbeMatchTracker,
    phase: DrainPhase,
}

impl SpilledPartitionDrain {
    fn next_phase_after_chunk(&self) -> DrainPhase {
        if self.build_loader.is_some() {
            DrainPhase::LoadNextChunk
        } else {
            DrainPhase::Done
        }
    }

    pub(super) async fn open(
        part_id: usize,
        spilled_build: &SpilledBuild,
        probe_file: &SpillFile,
        build: &HashBuildState,
        spill: &ProbeSpillGlobal,
        join_type: JoinType,
        cancelled: &AtomicBool,
    ) -> EngineResult<Option<Self>> {
        if cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let emits_unmatched_probe = join_type.emits_unmatched_probe();
        let emits_unmatched_build = join_type.emits_unmatched_build();
        let needed = spilled_build.projected_table_bytes(emits_unmatched_build);

        if spill.drain_budget().fits_single_chunk(needed) {
            let Some(permit) = spill.drain_budget().acquire(needed).await else {
                return Ok(None);
            };
            let mut build_reader = SpillReader::open(&spilled_build.file, spill.runtime()).await?;
            let mut build_batches = Vec::new();
            while let Some(batch) = build_reader.next_batch(spill.runtime()).await? {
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
            let table = Box::new(build_spilled_table(
                build_batch,
                build,
                emits_unmatched_build,
            )?);
            let probe_reader = SpillReader::open(probe_file, spill.runtime()).await?;
            let probe_tracker = if emits_unmatched_probe {
                ProbeMatchTracker::Inline(Vec::new())
            } else {
                ProbeMatchTracker::None
            };
            return Ok(Some(Self {
                _permit: permit,
                part_id,
                build_loader: None,
                probe_tracker,
                phase: DrainPhase::Probing {
                    table,
                    probe_reader,
                    active: None,
                    global_row_offset: 0,
                },
            }));
        }

        let Some(permit) = spill.drain_budget().acquire_all().await else {
            return Ok(None);
        };
        if cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }

        let (probe_tracker, bitset_bytes) = if emits_unmatched_probe {
            let bitset = RowBitset::new(probe_file.row_count());
            let bytes = bitset.byte_size();
            (ProbeMatchTracker::Bitset(bitset), bytes)
        } else {
            (ProbeMatchTracker::None, 0)
        };
        let drain_limit = spill
            .drain_budget()
            .memory_limit()
            .expect("chunked drain only runs when DrainBudget has a memory limit");
        let remaining = drain_limit.saturating_sub(bitset_bytes);
        let probe_headroom = SPILL_COALESCE_MAX_BYTES
            .min(probe_file.byte_size())
            .min(remaining / 4);
        let chunk_budget = remaining.saturating_sub(probe_headroom).max(1);

        let build_loader = BuildChunkLoader {
            reader: SpillReader::open(&spilled_build.file, spill.runtime()).await?,
            pending: None,
            avg_key_bytes_per_row: spilled_build
                .key_bytes
                .div_ceil(spilled_build.file.row_count().max(1)),
            chunk_budget,
            right_has_utf8_view: schema_has_utf8_view(&build.right_schema),
        };

        Ok(Some(Self {
            _permit: permit,
            part_id,
            build_loader: Some(build_loader),
            probe_tracker,
            phase: DrainPhase::LoadNextChunk,
        }))
    }

    pub(super) async fn next_batch(
        &mut self,
        spec: &ProbeOutputSpec,
        build: &HashBuildState,
        spill: &ProbeSpillGlobal,
        scratch: &mut ProbeScratch,
        cancelled: &AtomicBool,
    ) -> EngineResult<Option<RecordBatch>> {
        let emits_unmatched_build = spec.join_type.emits_unmatched_build();

        loop {
            if cancelled.load(Ordering::Acquire) {
                self.phase = DrainPhase::Done;
                return Ok(None);
            }

            match &mut self.phase {
                DrainPhase::Done => return Ok(None),
                DrainPhase::LoadNextChunk => {
                    let loader = self
                        .build_loader
                        .as_mut()
                        .expect("LoadNextChunk requires chunked BuildChunkLoader");
                    let chunk_batch = loader
                        .next_chunk(build, spill.runtime(), emits_unmatched_build, cancelled)
                        .await?;
                    if cancelled.load(Ordering::Acquire) {
                        self.phase = DrainPhase::Done;
                        return Ok(None);
                    }
                    let probe_file = spill
                        .probe_file(self.part_id)
                        .expect("chunked drain opened with existing probe file");
                    let Some(chunk_batch) = chunk_batch else {
                        self.build_loader = None;
                        let prev_tracker =
                            std::mem::replace(&mut self.probe_tracker, ProbeMatchTracker::None);
                        if let ProbeMatchTracker::Bitset(bitset) = prev_tracker
                            && bitset.has_unset()
                        {
                            let probe_reader =
                                SpillReader::open(probe_file, spill.runtime()).await?;
                            self.phase = DrainPhase::UnmatchedProbe {
                                bitset,
                                probe_reader,
                                active: None,
                                global_row_offset: 0,
                            };
                        } else {
                            self.phase = DrainPhase::Done;
                        }
                        continue;
                    };

                    let table = Box::new(build_spilled_table(
                        chunk_batch,
                        build,
                        emits_unmatched_build,
                    )?);
                    let probe_reader = SpillReader::open(probe_file, spill.runtime()).await?;
                    self.phase = DrainPhase::Probing {
                        table,
                        probe_reader,
                        active: None,
                        global_row_offset: 0,
                    };
                }
                DrainPhase::Probing {
                    table,
                    probe_reader,
                    active,
                    global_row_offset,
                } => {
                    if active.is_none() {
                        match probe_reader.next_batch(spill.runtime()).await? {
                            Some(batch) if batch.num_rows() > 0 => {
                                let batch_start = *global_row_offset;
                                *global_row_offset += batch.num_rows();
                                self.probe_tracker.prepare_batch(batch.num_rows());
                                *active = Some(Box::new(ActiveProbeBatch::new(
                                    batch,
                                    batch_start,
                                    spec,
                                    build,
                                )?));
                            }
                            Some(_) => continue,
                            None => {
                                let next = self.next_phase_after_chunk();
                                let prev = std::mem::replace(&mut self.phase, next);
                                if emits_unmatched_build
                                    && let DrainPhase::Probing { table, .. } = prev
                                {
                                    self.phase = DrainPhase::UnmatchedBuild {
                                        table,
                                        row_cursor: 0,
                                    };
                                }
                                continue;
                            }
                        }
                    }

                    let probe_batch = active.as_mut().expect("active probe batch populated");
                    let batch_start = probe_batch.batch_start;
                    let tracker = &mut self.probe_tracker;
                    let mut pending = Vec::new();
                    let pending_rows = probe_batch.step_probe(
                        table,
                        spec,
                        scratch,
                        &mut pending,
                        cancelled,
                        |probe_row| tracker.mark(batch_start, probe_row),
                    )?;
                    if cancelled.load(Ordering::Acquire) {
                        self.phase = DrainPhase::Done;
                        return Ok(None);
                    }

                    let num_rows = probe_batch.batch.num_rows();
                    if let ProbeMatchTracker::Inline(matched) = &self.probe_tracker
                        && probe_batch.row_idx >= num_rows
                        && pending_rows < DEFAULT_BATCH_SIZE
                        && probe_batch.unmatched_cursor < num_rows
                        && let Some(batch) = spec.emit_unmatched_probe_chunk(
                            &probe_batch.batch,
                            |row| matched[row],
                            &mut probe_batch.unmatched_cursor,
                            DEFAULT_BATCH_SIZE - pending_rows,
                            &mut scratch.unmatched_indices,
                        )?
                    {
                        pending.push(batch);
                    }

                    if probe_batch.is_done(self.probe_tracker.is_inline()) {
                        *active = None;
                    }
                    if let Some(out) = spec.combine_pending(pending)? {
                        return Ok(Some(out));
                    }
                }
                DrainPhase::UnmatchedBuild { table, row_cursor } => {
                    if let Some(out) = spec.emit_unmatched_build_chunk(
                        table,
                        row_cursor,
                        &mut scratch.unmatched_indices,
                    )? {
                        if *row_cursor >= table.num_rows() {
                            self.phase = self.next_phase_after_chunk();
                        }
                        return Ok(Some(out));
                    }
                    self.phase = self.next_phase_after_chunk();
                }
                DrainPhase::UnmatchedProbe {
                    bitset,
                    probe_reader,
                    active,
                    global_row_offset,
                } => {
                    if active.is_none() {
                        match probe_reader.next_batch(spill.runtime()).await? {
                            Some(batch) if batch.num_rows() > 0 => {
                                let batch_start = *global_row_offset;
                                *global_row_offset += batch.num_rows();
                                *active = Some(UnmatchedProbeBatch {
                                    batch,
                                    batch_start,
                                    cursor: 0,
                                });
                            }
                            Some(_) => continue,
                            None => {
                                self.phase = DrainPhase::Done;
                                return Ok(None);
                            }
                        }
                    }

                    let current = active.as_mut().expect("active unmatched probe populated");
                    let batch_start = current.batch_start;
                    let out = spec.emit_unmatched_probe_chunk(
                        &current.batch,
                        |row| bitset.is_set(batch_start + row),
                        &mut current.cursor,
                        DEFAULT_BATCH_SIZE,
                        &mut scratch.unmatched_indices,
                    )?;
                    if current.cursor >= current.batch.num_rows() {
                        *active = None;
                    }
                    if let Some(out) = out {
                        return Ok(Some(spec.maybe_compact(out)?));
                    }
                }
            }
        }
    }
}

fn build_spilled_table(
    build_batch: RecordBatch,
    build: &HashBuildState,
    track_matches: bool,
) -> EngineResult<PartitionHashTable> {
    let keys = eval_join_keys(&build_batch, &build.right_keys)?;
    debug_assert!(
        keys.all_valid(),
        "spilled build partition must not contain null keys"
    );
    let key_rows = build.converter.convert_columns(&keys.arrays)?;
    PartitionHashTable::build(build_batch, key_rows, None, track_matches)
}
