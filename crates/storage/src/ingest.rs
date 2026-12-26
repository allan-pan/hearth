//! Concurrent table ingestion, double-buffered backpressure, sorted flush, and crash recovery.

use std::collections::HashSet;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use arrow::compute::concat_batches;
use arrow::record_batch::RecordBatch;

use crate::compact::{CompactionConfig, ValidatedCompactionConfig};
use crate::error::{StorageError, StorageResult};
use crate::manifest::{ManifestLog, ManifestRecovered};
use crate::runtime::StorageRuntime;
use crate::table::{Snapshot, TableFile, TableSpec, sort_batch_with_converter, sort_key_converter};
use crate::wal::Wal;
use crate::write::{is_temp_file_name, write_tablefile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncPolicy {
    EveryBatch,
    Periodic(Duration),
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteConfig {
    pub sync: SyncPolicy,
    pub flush_rows: NonZeroUsize,
    pub compaction: CompactionConfig,
}

impl WriteConfig {
    pub fn validate(&self) -> StorageResult<()> {
        (*self).validated().map(|_| ())
    }

    pub(crate) fn validated(self) -> StorageResult<ValidatedWriteConfig> {
        Ok(ValidatedWriteConfig {
            sync: self.sync,
            flush_rows: self.flush_rows,
            compaction: self.compaction.validated()?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidatedWriteConfig {
    sync: SyncPolicy,
    flush_rows: NonZeroUsize,
    #[allow(dead_code)]
    compaction: ValidatedCompactionConfig,
}

struct ActiveBuffer {
    batches: Vec<RecordBatch>,
    rows: usize,
}

impl ActiveBuffer {
    fn from_batches(batches: Vec<RecordBatch>) -> Self {
        let rows = batches.iter().map(RecordBatch::num_rows).sum();
        Self { batches, rows }
    }

    fn push(&mut self, batch: RecordBatch) {
        self.rows += batch.num_rows();
        self.batches.push(batch);
    }

    fn take_sealed(&mut self) -> Arc<[RecordBatch]> {
        self.rows = 0;
        Arc::from(std::mem::take(&mut self.batches))
    }

    fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn as_slice(&self) -> &[RecordBatch] {
        &self.batches
    }
}

enum WalMode {
    Disabled,
    SyncEveryBatch(Wal),
    SyncPeriodic {
        wal: Wal,
        interval: Duration,
        sync_deadline: Option<Instant>,
    },
}

impl WalMode {
    fn append(&mut self, lsn: u64, batch: &RecordBatch) -> StorageResult<bool> {
        match self {
            WalMode::Disabled => Ok(false),
            WalMode::SyncEveryBatch(wal) => {
                wal.append(lsn, batch)?;
                wal.sync_data()?;
                Ok(false)
            }
            WalMode::SyncPeriodic {
                wal,
                interval,
                sync_deadline,
            } => {
                wal.append(lsn, batch)?;
                if sync_deadline.is_none() {
                    *sync_deadline = Some(Instant::now() + *interval);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    fn rotate(&mut self) {
        match self {
            WalMode::Disabled => {}
            WalMode::SyncEveryBatch(wal) => wal.rotate(),
            WalMode::SyncPeriodic {
                wal, sync_deadline, ..
            } => {
                wal.rotate();
                *sync_deadline = None;
            }
        }
    }

    fn unlink_up_to(&mut self, committed_lsn: u64) {
        match self {
            WalMode::Disabled => {}
            WalMode::SyncEveryBatch(wal) | WalMode::SyncPeriodic { wal, .. } => {
                let _ = wal.unlink_up_to(committed_lsn);
            }
        }
    }

    fn pending_sync_deadline(&self) -> Option<Instant> {
        match self {
            WalMode::SyncPeriodic { sync_deadline, .. } => *sync_deadline,
            WalMode::Disabled | WalMode::SyncEveryBatch(_) => None,
        }
    }

    fn take_pending_sync_file(&mut self) -> Option<Arc<File>> {
        let WalMode::SyncPeriodic {
            wal, sync_deadline, ..
        } = self
        else {
            return None;
        };
        sync_deadline.take()?;
        wal.active_file()
    }
}

struct WriterState {
    active: ActiveBuffer,
    sealed: Option<Arc<[RecordBatch]>>,
    files: Arc<[TableFile]>,
    wal: WalMode,
    next_lsn: u64,
    next_file_id: u64,
    flushed_lsn: u64,
    flush_target_lsn: u64,
    version: u64,
    shutdown: bool,
    sticky_error: Option<String>,
}

impl WriterState {
    fn check_healthy(&self) -> StorageResult<()> {
        if let Some(msg) = &self.sticky_error {
            return Err(StorageError::Internal(format!(
                "background flush failed: {msg}"
            )));
        }
        Ok(())
    }
}

struct WriterShared {
    runtime: Arc<StorageRuntime>,
    dir: PathBuf,
    spec: TableSpec,
    flush_rows: usize,
    snapshot: RwLock<Snapshot>,
    state: Mutex<WriterState>,
    condvar: Condvar,
}

impl WriterShared {
    fn publish_and_unlock(&self, state: MutexGuard<'_, WriterState>, notify: bool) {
        let next = build_snapshot(&self.spec, &state);
        let old = {
            let mut guard = self.snapshot.write().unwrap();
            std::mem::replace(&mut *guard, next)
        };
        if notify {
            self.condvar.notify_all();
        }
        drop(state);
        drop(old);
    }

    fn latch_error(&self, state: &mut WriterState, err: StorageError) {
        state.sticky_error = Some(err.to_string());
        self.condvar.notify_all();
    }
}

pub struct TableWriter {
    shared: Arc<WriterShared>,
    flusher: Option<JoinHandle<()>>,
}

impl TableWriter {
    pub fn create(
        runtime: Arc<StorageRuntime>,
        dir: PathBuf,
        spec: TableSpec,
        config: WriteConfig,
    ) -> StorageResult<Self> {
        let config = config.validated()?;
        if let Some(parent) = dir.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::create_dir(&dir)?;

        let init = ManifestLog::create(&dir, &spec).and_then(|manifest| {
            let recovered = ManifestRecovered::empty(spec);
            Self::finish_open(runtime, dir.clone(), config, manifest, recovered)
        });
        if init.is_err() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        init
    }

    pub fn open(
        runtime: Arc<StorageRuntime>,
        dir: PathBuf,
        config: WriteConfig,
    ) -> StorageResult<Self> {
        let config = config.validated()?;
        Self::open_validated(runtime, dir, config)
    }

    pub(crate) fn open_validated(
        runtime: Arc<StorageRuntime>,
        dir: PathBuf,
        config: ValidatedWriteConfig,
    ) -> StorageResult<Self> {
        let (manifest, recovered) = ManifestLog::open(&dir)?;
        Self::finish_open(runtime, dir, config, manifest, recovered)
    }

    fn finish_open(
        runtime: Arc<StorageRuntime>,
        dir: PathBuf,
        config: ValidatedWriteConfig,
        manifest: ManifestLog,
        recovered: ManifestRecovered,
    ) -> StorageResult<Self> {
        let active_ids: HashSet<u64> = recovered.files.iter().map(|f| f.id).collect();
        cleanup_orphans(&dir, &active_ids)?;

        let (wal, batches, last_lsn) = match config.sync {
            SyncPolicy::None => (WalMode::Disabled, Vec::new(), recovered.committed_lsn),
            SyncPolicy::EveryBatch => {
                let (wal, wal_recovered) = Wal::open(&dir, recovered.committed_lsn)?;
                (
                    WalMode::SyncEveryBatch(wal),
                    wal_recovered.batches,
                    wal_recovered.last_lsn,
                )
            }
            SyncPolicy::Periodic(interval) => {
                let (wal, wal_recovered) = Wal::open(&dir, recovered.committed_lsn)?;
                (
                    WalMode::SyncPeriodic {
                        wal,
                        interval,
                        sync_deadline: None,
                    },
                    wal_recovered.batches,
                    wal_recovered.last_lsn,
                )
            }
        };

        let state = WriterState {
            active: ActiveBuffer::from_batches(batches),
            sealed: None,
            files: Arc::from(recovered.files),
            wal,
            next_lsn: last_lsn + 1,
            next_file_id: recovered.next_file_id,
            flushed_lsn: recovered.committed_lsn,
            flush_target_lsn: recovered.committed_lsn,
            version: 0,
            shutdown: false,
            sticky_error: None,
        };
        let snapshot = build_snapshot(&recovered.spec, &state);

        let shared = Arc::new(WriterShared {
            runtime,
            dir,
            spec: recovered.spec,
            flush_rows: config.flush_rows.get(),
            snapshot: RwLock::new(snapshot),
            state: Mutex::new(state),
            condvar: Condvar::new(),
        });
        let flusher_shared = shared.clone();
        let flusher = thread::spawn(move || flusher_loop(flusher_shared, manifest));

        Ok(Self {
            shared,
            flusher: Some(flusher),
        })
    }

    pub fn spec(&self) -> &TableSpec {
        &self.shared.spec
    }

    pub fn append(&self, batch: RecordBatch) -> StorageResult<u64> {
        if batch.schema().as_ref() != self.shared.spec.schema().as_ref() {
            return Err(StorageError::Plan(
                "batch schema does not match table schema".into(),
            ));
        }

        let mut state = self.shared.state.lock().unwrap();
        state.check_healthy()?;

        if batch.num_rows() == 0 {
            return Ok(state.next_lsn - 1);
        }

        while state.active.rows() >= self.shared.flush_rows {
            state = self.shared.condvar.wait(state).unwrap();
            state.check_healthy()?;
        }

        let lsn = state.next_lsn;
        let armed_timer = state.wal.append(lsn, &batch)?;

        state.next_lsn += 1;
        state.active.push(batch);
        state.version += 1;
        let notify = (state.active.rows() >= self.shared.flush_rows && state.sealed.is_none())
            || armed_timer;
        self.shared.publish_and_unlock(state, notify);
        Ok(lsn)
    }

    pub fn flush(&self) -> StorageResult<()> {
        let mut state = self.shared.state.lock().unwrap();
        state.check_healthy()?;
        if state.active.is_empty() && state.sealed.is_none() {
            return Ok(());
        }

        let target = state.next_lsn - 1;
        state.flush_target_lsn = state.flush_target_lsn.max(target);
        self.shared.condvar.notify_all();

        while state.flushed_lsn < target {
            state = self.shared.condvar.wait(state).unwrap();
            state.check_healthy()?;
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Snapshot {
        self.shared.snapshot.read().unwrap().clone()
    }
}

pub(crate) fn load_table_readonly(dir: &Path) -> StorageResult<Snapshot> {
    let manifest = ManifestLog::read_only(dir)?;
    let wal = Wal::read_only(dir, manifest.committed_lsn)?;
    Ok(Snapshot {
        version: 0,
        files: Arc::from(manifest.files),
        schema: manifest.spec.schema().clone(),
        sort_key: manifest.spec.sort_key_arc(),
        mem_batches: Arc::from(wal.batches),
        pin: None,
    })
}

impl Drop for TableWriter {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap();
            state.shutdown = true;
            self.shared.condvar.notify_all();
        }
        if let Some(flusher) = self.flusher.take() {
            let _ = flusher.join();
        }
    }
}

fn flusher_loop(shared: Arc<WriterShared>, mut manifest: ManifestLog) {
    loop {
        let mut state = shared.state.lock().unwrap();

        if state.shutdown {
            let file_to_sync = state.wal.take_pending_sync_file();
            drop(state);
            if let Some(file) = file_to_sync {
                let _ = file.sync_data();
            }
            break;
        }

        let should_flush = !state.active.is_empty()
            && (state.active.rows() >= shared.flush_rows
                || state.flush_target_lsn > state.flushed_lsn);
        if should_flush {
            let batches = state.active.take_sealed();
            state.sealed = Some(batches.clone());
            let high_water_lsn = state.next_lsn - 1;
            let file_id = state.next_file_id;
            state.next_file_id += 1;
            state.wal.rotate();
            shared.condvar.notify_all();
            drop(state);

            let result = flush_sealed(&shared, &mut manifest, file_id, high_water_lsn, &batches);

            let mut state = shared.state.lock().unwrap();
            match result {
                Ok(file) => {
                    let mut next_files = Vec::with_capacity(state.files.len() + 1);
                    next_files.extend(state.files.iter().cloned());
                    next_files.push(file);
                    state.files = Arc::from(next_files);
                    state.sealed = None;
                    state.flushed_lsn = high_water_lsn;
                    state.version += 1;
                    state.wal.unlink_up_to(high_water_lsn);
                    shared.publish_and_unlock(state, true);
                }
                Err(err) => {
                    shared.latch_error(&mut state, err);
                    break;
                }
            }
            continue;
        }

        if let Some(deadline) = state.wal.pending_sync_deadline() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if !remaining.is_zero() {
                let _ = shared.condvar.wait_timeout(state, remaining).unwrap();
                continue;
            }
            let file_to_sync = state.wal.take_pending_sync_file();
            drop(state);
            if let Some(file) = file_to_sync
                && let Err(err) = file.sync_data()
            {
                let mut state = shared.state.lock().unwrap();
                shared.latch_error(&mut state, err.into());
                break;
            }
        } else {
            drop(shared.condvar.wait(state).unwrap());
        }
    }
}

fn flush_sealed(
    shared: &WriterShared,
    manifest: &mut ManifestLog,
    file_id: u64,
    high_water_lsn: u64,
    batches: &[RecordBatch],
) -> StorageResult<TableFile> {
    let sorted = sort_batches(&shared.spec, batches)?;
    let file = write_tablefile(&shared.runtime, &shared.dir, file_id, sorted)?;
    manifest.append_add_file(high_water_lsn, &file)?;
    Ok(file)
}

fn build_snapshot(spec: &TableSpec, state: &WriterState) -> Snapshot {
    let mem_batches: Arc<[RecordBatch]> = match &state.sealed {
        Some(sealed) => sealed
            .iter()
            .chain(state.active.as_slice().iter())
            .cloned()
            .collect(),
        None => Arc::from(state.active.as_slice()),
    };
    Snapshot {
        version: state.version,
        schema: spec.schema().clone(),
        sort_key: spec.sort_key_arc(),
        mem_batches,
        files: state.files.clone(),
        pin: None,
    }
}

fn cleanup_orphans(dir: &Path, active_files: &HashSet<u64>) -> StorageResult<()> {
    let mut orphans = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(file_name) = name.to_str() else {
            continue;
        };
        let is_unreferenced_vortex =
            TableFile::parse_id(file_name).is_some_and(|file_id| !active_files.contains(&file_id));
        if is_temp_file_name(file_name) || is_unreferenced_vortex {
            orphans.push(path);
        }
    }

    for orphan in orphans {
        std::fs::remove_file(orphan)?;
    }
    Ok(())
}

fn sort_batches(spec: &TableSpec, batches: &[RecordBatch]) -> StorageResult<RecordBatch> {
    let batch = if batches.len() == 1 {
        batches[0].clone()
    } else {
        concat_batches(spec.schema(), batches)?
    };
    if spec.sort_key().is_empty() || batch.num_rows() <= 1 {
        return Ok(batch);
    }

    let key_indices: Vec<usize> = spec
        .sort_key()
        .iter()
        .map(|col_name| spec.schema().index_of(col_name))
        .collect::<Result<_, _>>()?;
    let converter = sort_key_converter(spec.schema(), &key_indices)?;
    sort_batch_with_converter(&batch, &converter, &key_indices)
}
