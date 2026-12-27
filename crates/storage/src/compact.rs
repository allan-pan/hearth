use std::num::NonZeroU64;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use arrow::record_batch::RecordBatch;
use arrow::row::{OwnedRow, RowConverter};

use crate::block_index::BLOCK_ROWS;
use crate::error::{StorageError, StorageResult};
use crate::ordered::{KeyRange, OrderedScanHandle, OrderedScanWorker, scan_ordered_async};
use crate::runtime::StorageRuntime;
use crate::scan::{Predicate, Projection};
use crate::stream::{BatchStream, scan};
use crate::table::{Snapshot, TableFile, TableSpec, sort_key_converter};
use crate::write::write_tablefile_batches;

const DEFAULT_MIN_FILES: usize = 4;
const DEFAULT_MAX_FILES_PER_JOB: usize = 32;
const DEFAULT_TIER_SIZE_RATIO: NonZeroU64 = NonZeroU64::new(2).unwrap();
const DEFAULT_TARGET_FILE_ROWS: NonZeroU64 = NonZeroU64::new(256 * BLOCK_ROWS as u64).unwrap();
const DEFAULT_MAX_FILE_ROWS: NonZeroU64 =
    NonZeroU64::new(DEFAULT_TARGET_FILE_ROWS.get() * 2).unwrap();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionConfig {
    /// Spawn a background compactor thread. Default: `true`.
    pub enabled: bool,
    /// Minimum files in one size tier to trigger automatic compaction. Default: `4`.
    pub min_files: usize,
    /// Maximum files merged in one automatic compaction job. Default: `32`.
    pub max_files_per_job: usize,
    /// Maximum row-count ratio (`max_rows <= min_rows * tier_size_ratio`) inside a tier.
    /// A value of `1` groups only equal-row-count files. Default: `2`.
    pub tier_size_ratio: NonZeroU64,
    /// Target rows per compacted output file. Files with `row_count >= target_file_rows`
    /// are excluded from automatic size tiers. Default: `2_097_152` (256 * 8,192).
    pub target_file_rows: NonZeroU64,
    /// Hard cap per output file when a single leading sort key spans more than
    /// `target_file_rows`. Must satisfy `max_file_rows >= 2 * target_file_rows`.
    /// Default: `4_194_304` (512 * 8,192).
    pub max_file_rows: NonZeroU64,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_files: DEFAULT_MIN_FILES,
            max_files_per_job: DEFAULT_MAX_FILES_PER_JOB,
            tier_size_ratio: DEFAULT_TIER_SIZE_RATIO,
            target_file_rows: DEFAULT_TARGET_FILE_ROWS,
            max_file_rows: DEFAULT_MAX_FILE_ROWS,
        }
    }
}

impl CompactionConfig {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> StorageResult<()> {
        (*self).validated().map(|_| ())
    }

    pub(crate) fn validated(self) -> StorageResult<ValidatedCompactionConfig> {
        if self.min_files < 2 {
            return Err(StorageError::Plan(format!(
                "compaction min_files must be >= 2, got {}",
                self.min_files
            )));
        }
        if self.max_files_per_job < self.min_files {
            return Err(StorageError::Plan(format!(
                "compaction max_files_per_job ({}) must be >= min_files ({})",
                self.max_files_per_job, self.min_files
            )));
        }
        let min_max_rows =
            self.target_file_rows.get().checked_mul(2).ok_or_else(|| {
                StorageError::Plan("compaction target_file_rows is too large".into())
            })?;
        if self.max_file_rows.get() < min_max_rows {
            return Err(StorageError::Plan(format!(
                "compaction max_file_rows ({}) must be >= 2 * target_file_rows ({min_max_rows})",
                self.max_file_rows.get()
            )));
        }
        Ok(ValidatedCompactionConfig(self))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidatedCompactionConfig(CompactionConfig);

impl ValidatedCompactionConfig {
    pub(crate) fn get(&self) -> &CompactionConfig {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionStats {
    pub files_in: usize,
    pub files_out: usize,
    pub rows_compacted: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
}

pub(crate) fn pick_tier_job(
    files: &[TableFile],
    config: &ValidatedCompactionConfig,
) -> Option<Vec<TableFile>> {
    let config = config.get();
    if !config.enabled {
        return None;
    }

    let target_rows = config.target_file_rows.get();
    let mut eligible: Vec<&TableFile> =
        files.iter().filter(|f| f.row_count < target_rows).collect();
    if eligible.len() < config.min_files {
        return None;
    }

    eligible.sort_unstable_by_key(|f| (f.row_count, f.id));

    let ratio = config.tier_size_ratio.get();
    let mut tier_end = 0;
    for tier_start in 0..=eligible.len() - config.min_files {
        let limit = eligible[tier_start].row_count.max(1).saturating_mul(ratio);
        while tier_end < eligible.len() && eligible[tier_end].row_count <= limit {
            tier_end += 1;
        }

        let tier_len = tier_end - tier_start;
        if tier_len >= config.min_files {
            let take = tier_len.min(config.max_files_per_job);
            return Some(
                eligible[tier_start..tier_start + take]
                    .iter()
                    .map(|&f| f.clone())
                    .collect(),
            );
        }
        if tier_end == eligible.len() {
            break;
        }
    }

    None
}

pub(crate) struct CompactionOutput {
    outputs: OutputGuard,
    stats: CompactionStats,
}

impl CompactionOutput {
    pub(crate) fn files(&self) -> &[TableFile] {
        &self.outputs.files
    }

    pub(crate) fn keep_uncommitted(self) {
        let _ = self.outputs.disarm();
    }

    pub(crate) fn commit(self) -> (Vec<TableFile>, CompactionStats) {
        (self.outputs.disarm(), self.stats)
    }
}

enum CompactionStream {
    Sorted {
        worker: OrderedScanWorker,
        handle: OrderedScanHandle,
    },
    Unsorted(BatchStream),
}

impl CompactionStream {
    fn open(runtime: &Arc<StorageRuntime>, snapshot: &Snapshot) -> StorageResult<Self> {
        let projection = Projection::all(&snapshot.schema);
        if snapshot.sort_key.is_empty() {
            Ok(Self::Unsorted(scan(
                runtime,
                snapshot,
                &projection,
                &Predicate::True,
                None,
            )?))
        } else {
            let handle = runtime.handle().block_on(scan_ordered_async(
                runtime,
                snapshot,
                &projection,
                &Predicate::True,
                vec![KeyRange::full()],
            ))?;
            let worker = handle
                .take_worker(0)
                .ok_or_else(|| StorageError::Internal("ordered scan missing partition 0".into()))?;
            Ok(Self::Sorted { worker, handle })
        }
    }

    fn next_batch(&mut self, runtime: &StorageRuntime) -> Option<StorageResult<RecordBatch>> {
        match self {
            Self::Sorted { worker, .. } => runtime.handle().block_on(worker.next_batch()),
            Self::Unsorted(stream) => stream.next(),
        }
    }
}

impl Drop for CompactionStream {
    fn drop(&mut self) {
        if let Self::Sorted { handle, .. } = self {
            handle.cancel();
        }
    }
}

struct OutputGuard {
    files: Vec<TableFile>,
    rows_written: u64,
}

impl OutputGuard {
    fn new() -> Self {
        Self {
            files: Vec::new(),
            rows_written: 0,
        }
    }

    fn push(&mut self, file: TableFile) {
        self.rows_written += file.row_count;
        self.files.push(file);
    }

    fn disarm(mut self) -> Vec<TableFile> {
        std::mem::take(&mut self.files)
    }
}

impl Drop for OutputGuard {
    fn drop(&mut self) {
        for file in &self.files {
            let _ = std::fs::remove_file(&file.path);
        }
    }
}

enum SplitMode {
    FixedTarget,
    LeadingKey {
        col_idx: usize,
        converter: RowConverter,
        last_key: Option<OwnedRow>,
    },
}

struct FileSplitter {
    target: u64,
    max: u64,
    mode: SplitMode,
}

impl FileSplitter {
    fn new(spec: &TableSpec, config: &ValidatedCompactionConfig) -> StorageResult<Self> {
        let mode = match spec.sort_key().first() {
            None => SplitMode::FixedTarget,
            Some(leading_col) => {
                let col_idx = spec.schema().index_of(leading_col)?;
                let converter = sort_key_converter(spec.schema(), &[col_idx])?;
                SplitMode::LeadingKey {
                    col_idx,
                    converter,
                    last_key: None,
                }
            }
        };
        Ok(Self {
            target: config.get().target_file_rows.get(),
            max: config.get().max_file_rows.get(),
            mode,
        })
    }

    fn reset_file(&mut self) {
        if let SplitMode::LeadingKey { last_key, .. } = &mut self.mode {
            *last_key = None;
        }
    }

    fn next_cut(
        &mut self,
        batch: &RecordBatch,
        offset: usize,
        current_rows: u64,
        remaining_from_file_start: u64,
    ) -> StorageResult<Option<usize>> {
        if remaining_from_file_start <= self.max {
            return Ok(None);
        }

        let rem_in_batch = batch.num_rows() - offset;
        let rem_u64 = rem_in_batch as u64;
        let min_take = self.target.saturating_sub(current_rows);
        if min_take > rem_u64 {
            return Ok(None);
        }

        let lo = min_take as usize;
        let SplitMode::LeadingKey {
            col_idx,
            converter,
            last_key,
        } = &mut self.mode
        else {
            return Ok(Some(lo));
        };

        let col = batch.column(*col_idx);
        if lo == 0 {
            debug_assert!(offset == 0 && last_key.is_some());
            let first = converter.convert_columns(&[col.slice(offset, 1)])?;
            if last_key
                .as_ref()
                .is_some_and(|prev| prev.row() != first.row(0))
            {
                return Ok(Some(0));
            }
        }

        if lo == rem_in_batch {
            let tail = converter.convert_columns(&[col.slice(batch.num_rows() - 1, 1)])?;
            *last_key = Some(tail.row(0).owned());
            return Ok(None);
        }

        let max_file_len = self.max.min(remaining_from_file_start - self.target);
        let max_take = max_file_len.saturating_sub(current_rows);
        let hi = max_take.min(rem_u64) as usize;
        let must_cut = max_take <= rem_u64;

        let start = offset + lo.max(1) - 1;
        let end = offset + hi.min(rem_in_batch - 1);
        let window = converter.convert_columns(&[col.slice(start, end - start + 1)])?;
        for i in 1..window.num_rows() {
            if window.row(i - 1) != window.row(i) {
                return Ok(Some(start - offset + i));
            }
        }

        if must_cut {
            Ok(Some(hi))
        } else {
            *last_key = Some(window.row(window.num_rows() - 1).owned());
            Ok(None)
        }
    }
}

struct CompactionSink<'a, F> {
    runtime: &'a StorageRuntime,
    dir: &'a Path,
    schema: arrow::datatypes::SchemaRef,
    total_input_rows: u64,
    cancel: &'a AtomicBool,
    alloc_file_id: F,
    splitter: FileSplitter,
    current_batches: Vec<RecordBatch>,
    current_rows: u64,
    outputs: OutputGuard,
}

impl<'a, F: FnMut() -> u64> CompactionSink<'a, F> {
    fn push_batch(&mut self, batch: RecordBatch) -> StorageResult<ControlFlow<()>> {
        let mut offset = 0usize;
        while offset < batch.num_rows() {
            let remaining = self
                .total_input_rows
                .saturating_sub(self.outputs.rows_written);
            match self
                .splitter
                .next_cut(&batch, offset, self.current_rows, remaining)?
            {
                None => {
                    let rem = batch.num_rows() - offset;
                    push_slice(&mut self.current_batches, &batch, offset, rem);
                    self.current_rows += rem as u64;
                    break;
                }
                Some(take) => {
                    if take > 0 {
                        push_slice(&mut self.current_batches, &batch, offset, take);
                        self.current_rows += take as u64;
                        offset += take;
                    }
                    if self.flush()?.is_break() {
                        return Ok(ControlFlow::Break(()));
                    }
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    fn flush(&mut self) -> StorageResult<ControlFlow<()>> {
        if self.current_batches.is_empty() {
            return Ok(ControlFlow::Continue(()));
        }
        if self.cancel.load(Ordering::Acquire) {
            return Ok(ControlFlow::Break(()));
        }
        let file_id = (self.alloc_file_id)();
        let written = write_tablefile_batches(
            self.runtime,
            self.dir,
            file_id,
            self.schema.clone(),
            std::mem::take(&mut self.current_batches),
        )?;
        self.outputs.push(written);
        self.current_rows = 0;
        self.splitter.reset_file();
        Ok(ControlFlow::Continue(()))
    }

    fn finish(mut self, files_in: usize, bytes_in: u64) -> StorageResult<Option<CompactionOutput>> {
        if self.flush()?.is_break() {
            return Ok(None);
        }
        let rows_out = self.outputs.rows_written;
        if rows_out != self.total_input_rows {
            return Err(StorageError::Internal(format!(
                "compaction row count mismatch: expected {}, wrote {rows_out}",
                self.total_input_rows
            )));
        }
        if self.cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let bytes_out: u64 = self.outputs.files.iter().map(|f| f.size_bytes).sum();
        let stats = CompactionStats {
            files_in,
            files_out: self.outputs.files.len(),
            rows_compacted: rows_out,
            bytes_in,
            bytes_out,
        };
        Ok(Some(CompactionOutput {
            outputs: self.outputs,
            stats,
        }))
    }
}

pub(crate) fn execute_compaction(
    runtime: &Arc<StorageRuntime>,
    dir: &Path,
    spec: &TableSpec,
    inputs: &[TableFile],
    config: &ValidatedCompactionConfig,
    cancel: &AtomicBool,
    alloc_file_id: impl FnMut() -> u64,
) -> StorageResult<Option<CompactionOutput>> {
    if cancel.load(Ordering::Acquire) {
        return Ok(None);
    }

    let mut total_input_rows = 0u64;
    let mut bytes_in = 0u64;
    for file in inputs {
        total_input_rows = total_input_rows
            .checked_add(file.row_count)
            .ok_or_else(|| StorageError::Internal("compaction input row count overflow".into()))?;
        bytes_in = bytes_in.saturating_add(file.size_bytes);
    }

    if total_input_rows == 0 {
        return Ok(Some(CompactionOutput {
            outputs: OutputGuard::new(),
            stats: CompactionStats {
                files_in: inputs.len(),
                files_out: 0,
                rows_compacted: 0,
                bytes_in,
                bytes_out: 0,
            },
        }));
    }

    let mut sink = CompactionSink {
        runtime,
        dir,
        schema: spec.schema().clone(),
        total_input_rows,
        cancel,
        alloc_file_id,
        splitter: FileSplitter::new(spec, config)?,
        current_batches: Vec::new(),
        current_rows: 0,
        outputs: OutputGuard::new(),
    };
    let input_snap = Snapshot::for_spec(spec, inputs);
    let mut stream = CompactionStream::open(runtime, &input_snap)?;

    loop {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let Some(batch) = stream.next_batch(runtime).transpose()? else {
            break;
        };
        if batch.num_rows() == 0 {
            continue;
        }
        if sink.push_batch(batch)?.is_break() {
            return Ok(None);
        }
    }

    sink.finish(inputs.len(), bytes_in)
}

fn push_slice(dst: &mut Vec<RecordBatch>, batch: &RecordBatch, offset: usize, len: usize) {
    if offset == 0 && len == batch.num_rows() {
        dst.push(batch.clone());
    } else {
        dst.push(batch.slice(offset, len));
    }
}

#[cfg(test)]
#[path = "compact_tests.rs"]
mod tests;
