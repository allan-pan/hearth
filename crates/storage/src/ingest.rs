//! Concurrent table ingestion, double-buffered backpressure, sorted flush, and crash recovery.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use arrow::array::UInt32Array;
use arrow::compute::{concat_batches, take_record_batch};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};

use crate::error::{StorageError, StorageResult};
use crate::manifest::{ManifestLog, ManifestRecovered};
use crate::runtime::StorageRuntime;
use crate::table::{Snapshot, TableFile, TableSpec};
use crate::wal::Wal;
use crate::write::{is_temp_file_name, write_tablefile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncPolicy {
    EveryBatch,
    Periodic(Duration),
    None,
}

struct WriterState {
    active: Vec<RecordBatch>,
    active_rows: usize,
    files: Arc<[TableFile]>,
    wal: Option<Wal>,
    manifest: ManifestLog,
    next_lsn: u64,
    next_file_id: u64,
    version: u64,
}

pub struct TableWriter {
    runtime: Arc<StorageRuntime>,
    dir: PathBuf,
    spec: TableSpec,
    sync: SyncPolicy,
    #[allow(dead_code)]
    flush_rows: usize,
    snapshot: RwLock<Snapshot>,
    state: Mutex<WriterState>,
}

impl TableWriter {
    pub fn open(
        runtime: Arc<StorageRuntime>,
        dir: PathBuf,
        spec: TableSpec,
        sync: SyncPolicy,
        flush_rows: usize,
    ) -> StorageResult<Self> {
        if flush_rows == 0 {
            return Err(StorageError::Plan(
                "flush_rows must be greater than 0".into(),
            ));
        }
        std::fs::create_dir_all(&dir)?;
        let (manifest, recovered) = ManifestLog::open_or_create(&dir, &spec)?;
        Self::finish_open(runtime, dir, sync, flush_rows, manifest, recovered)
    }

    pub fn open_existing(
        runtime: Arc<StorageRuntime>,
        dir: PathBuf,
        sync: SyncPolicy,
        flush_rows: usize,
    ) -> StorageResult<Self> {
        if flush_rows == 0 {
            return Err(StorageError::Plan(
                "flush_rows must be greater than 0".into(),
            ));
        }
        let (manifest, recovered) = ManifestLog::open(&dir)?;
        Self::finish_open(runtime, dir, sync, flush_rows, manifest, recovered)
    }

    fn finish_open(
        runtime: Arc<StorageRuntime>,
        dir: PathBuf,
        sync: SyncPolicy,
        flush_rows: usize,
        manifest: ManifestLog,
        recovered: ManifestRecovered,
    ) -> StorageResult<Self> {
        let active_ids: HashSet<u64> = recovered.files.iter().map(|f| f.id).collect();
        cleanup_orphans(&dir, &active_ids)?;

        let (wal, active, last_lsn) = match sync {
            SyncPolicy::None => (None, Vec::new(), recovered.committed_lsn),
            SyncPolicy::EveryBatch | SyncPolicy::Periodic(_) => {
                let (wal, wal_recovered) = Wal::open(&dir, recovered.committed_lsn)?;
                (Some(wal), wal_recovered.batches, wal_recovered.last_lsn)
            }
        };
        let active_rows: usize = active.iter().map(RecordBatch::num_rows).sum();
        let files: Arc<[TableFile]> = Arc::from(recovered.files);

        let state = WriterState {
            active,
            active_rows,
            files,
            wal,
            manifest,
            next_lsn: last_lsn + 1,
            next_file_id: recovered.next_file_id,
            version: 0,
        };
        let snapshot = build_snapshot(&recovered.spec, &state);

        Ok(Self {
            runtime,
            dir,
            spec: recovered.spec,
            sync,
            flush_rows,
            snapshot: RwLock::new(snapshot),
            state: Mutex::new(state),
        })
    }

    pub fn spec(&self) -> &TableSpec {
        &self.spec
    }

    pub fn append(&self, batch: RecordBatch) -> StorageResult<u64> {
        if batch.schema().as_ref() != self.spec.schema().as_ref() {
            return Err(StorageError::Plan(
                "batch schema does not match table schema".into(),
            ));
        }

        let mut state = self.state.lock().unwrap();
        if batch.num_rows() == 0 {
            return Ok(state.next_lsn - 1);
        }

        let lsn = state.next_lsn;
        if let Some(wal) = &mut state.wal {
            wal.append(lsn, &batch)?;
            if self.sync == SyncPolicy::EveryBatch {
                wal.sync_data()?;
            }
        }

        state.next_lsn += 1;
        state.active_rows += batch.num_rows();
        state.active.push(batch);
        state.version += 1;
        self.publish_snapshot(&state);
        Ok(lsn)
    }

    pub fn flush(&self) -> StorageResult<()> {
        let mut state = self.state.lock().unwrap();
        if state.active_rows == 0 {
            return Ok(());
        }

        let high_water_lsn = state.next_lsn - 1;
        let file_id = state.next_file_id;
        state.next_file_id += 1;
        if let Some(wal) = &mut state.wal {
            wal.rotate();
        }

        let sorted = sort_batches(&self.spec, &state.active)?;
        let file = write_tablefile(&self.runtime, &self.dir, file_id, sorted)?;
        state.manifest.append_add_file(high_water_lsn, &file)?;

        let mut next_files = Vec::with_capacity(state.files.len() + 1);
        next_files.extend(state.files.iter().cloned());
        next_files.push(file);
        state.files = Arc::from(next_files);
        state.active.clear();
        state.active_rows = 0;
        state.version += 1;
        self.publish_snapshot(&state);

        if let Some(wal) = &mut state.wal {
            let _ = wal.unlink_up_to(high_water_lsn);
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Snapshot {
        self.snapshot.read().unwrap().clone()
    }

    fn publish_snapshot(&self, state: &WriterState) {
        *self.snapshot.write().unwrap() = build_snapshot(&self.spec, state);
    }
}

fn build_snapshot(spec: &TableSpec, state: &WriterState) -> Snapshot {
    Snapshot {
        version: state.version,
        schema: spec.schema().clone(),
        sort_key: spec.sort_key_arc(),
        mem_batches: Arc::from(state.active.as_slice()),
        files: state.files.clone(),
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

    let row_count = u32::try_from(batch.num_rows())
        .map_err(|_| StorageError::Internal("flush batch exceeds u32 row count".into()))?;
    let mut sort_fields = Vec::with_capacity(spec.sort_key().len());
    let mut key_columns = Vec::with_capacity(spec.sort_key().len());
    for col_name in spec.sort_key() {
        let idx = spec.schema().index_of(col_name)?;
        sort_fields.push(SortField::new(spec.schema().field(idx).data_type().clone()));
        key_columns.push(batch.column(idx).clone());
    }

    let converter = RowConverter::new(sort_fields)?;
    let rows = converter.convert_columns(&key_columns)?;
    let mut indices: Vec<u32> = (0..row_count).collect();
    indices.sort_by(|&a, &b| rows.row(a as usize).cmp(&rows.row(b as usize)));
    Ok(take_record_batch(&batch, &UInt32Array::from(indices))?)
}
