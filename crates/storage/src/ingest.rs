//! Concurrent table ingestion, double-buffered backpressure, sorted flush, and crash recovery.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use arrow::record_batch::RecordBatch;

use crate::error::{StorageError, StorageResult};
use crate::manifest::{ManifestLog, ManifestRecovered};
use crate::runtime::StorageRuntime;
use crate::table::{Snapshot, TableFile, TableSpec};
use crate::wal::Wal;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncPolicy {
    EveryBatch,
    Periodic(Duration),
    None,
}

#[allow(dead_code)]
struct WriterState {
    active: Vec<RecordBatch>,
    active_rows: usize,
    files: Vec<TableFile>,
    wal: Option<Wal>,
    manifest: ManifestLog,
    next_lsn: u64,
    next_file_id: u64,
    version: u64,
}

#[allow(dead_code)]
pub struct TableWriter {
    runtime: Arc<StorageRuntime>,
    dir: PathBuf,
    spec: TableSpec,
    sync: SyncPolicy,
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
                "flush rows must be greater than 0".into(),
            ));
        }
        std::fs::create_dir_all(&dir)?;

        let (manifest, recovered) = if dir.join("manifest.log").exists() {
            let (manifest, recovered) = ManifestLog::open(&dir)?;
            if recovered.spec != spec {
                return Err(StorageError::Plan(
                    "table spec does not match existing manifest".into(),
                ));
            }
            (manifest, recovered)
        } else {
            let manifest = ManifestLog::create(&dir, &spec)?;
            let recovered = ManifestRecovered {
                spec,
                files: Vec::new(),
                committed_lsn: 0,
                next_file_id: 1,
            };
            (manifest, recovered)
        };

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
                "flush rows must be greater than 0".into(),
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

        let snapshot = Snapshot {
            version: 0,
            schema: recovered.spec.schema().clone(),
            sort_key: recovered.spec.sort_key_arc(),
            mem_batches: Arc::from(active.as_slice()),
            files: Arc::from(recovered.files.as_slice()),
        };

        let state = WriterState {
            active,
            active_rows,
            files: recovered.files,
            wal,
            manifest,
            next_lsn: last_lsn + 1,
            next_file_id: recovered.next_file_id,
            version: 0,
        };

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

    pub fn snapshot(&self) -> Snapshot {
        self.snapshot.read().unwrap().clone()
    }

    fn publish_snapshot(&self, state: &WriterState) {
        let next = Snapshot {
            version: state.version,
            schema: self.spec.schema().clone(),
            sort_key: self.spec.sort_key_arc(),
            mem_batches: Arc::from(state.active.as_slice()),
            files: Arc::from(state.files.as_slice()),
        };
        *self.snapshot.write().unwrap() = next;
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
        let is_temp = file_name.starts_with('.') && file_name.ends_with(".tmp");
        let is_unreferenced_vortex = file_name
            .strip_suffix(".vortex")
            .and_then(|s| s.parse::<u64>().ok())
            .is_some_and(|file_id| !active_files.contains(&file_id));
        if is_temp || is_unreferenced_vortex {
            orphans.push(path);
        }
    }

    for orphan in orphans {
        std::fs::remove_file(orphan)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::scan::{Predicate, Projection};
    use crate::stream::scan;
    use crate::test_util::int64_values;

    fn test_runtime() -> Arc<StorageRuntime> {
        Arc::new(StorageRuntime::new(1, 2).unwrap())
    }

    fn test_spec() -> TableSpec {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("sym", DataType::Utf8View, false),
        ]));
        TableSpec::new(schema, ["sym", "id"]).unwrap()
    }

    fn make_batch(ids: &[i64], syms: &[&str]) -> RecordBatch {
        let schema = test_spec().schema().clone();
        let id_col = Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef;
        let sym_col = Arc::new(StringViewArray::from(syms.to_vec())) as ArrayRef;
        RecordBatch::try_new(schema, vec![id_col, sym_col]).unwrap()
    }

    fn scan_ids(rt: &Arc<StorageRuntime>, snap: &Snapshot) -> Vec<i64> {
        let batches: Vec<_> = scan(rt, snap, &Projection::new(["id"]), &Predicate::True, None)
            .unwrap()
            .map(|b| b.unwrap())
            .collect();
        let mut ids = int64_values(&batches);
        ids.sort();
        ids
    }

    #[test]
    fn append_and_crash_recovery_replays_wal_on_open_and_open_existing() {
        let dir = tempfile::tempdir().unwrap();
        let rt = test_runtime();
        let spec = test_spec();

        let writer = TableWriter::open(
            rt.clone(),
            dir.path().to_path_buf(),
            spec.clone(),
            SyncPolicy::EveryBatch,
            100,
        )
        .unwrap();
        assert_eq!(writer.append(make_batch(&[1, 2], &["A", "B"])).unwrap(), 1);
        assert_eq!(writer.append(make_batch(&[3], &["A"])).unwrap(), 2);
        // Empty batch returns current LSN without bumping version.
        let v_before = writer.snapshot().version;
        assert_eq!(writer.append(make_batch(&[], &[])).unwrap(), 2);
        assert_eq!(writer.snapshot().version, v_before);
        assert_eq!(scan_ids(&rt, &writer.snapshot()), vec![1, 2, 3]);
        drop(writer);

        let reopened = TableWriter::open(
            rt.clone(),
            dir.path().to_path_buf(),
            spec,
            SyncPolicy::EveryBatch,
            100,
        )
        .unwrap();
        assert_eq!(scan_ids(&rt, &reopened.snapshot()), vec![1, 2, 3]);
        assert_eq!(reopened.append(make_batch(&[4], &["C"])).unwrap(), 3);
        drop(reopened);

        let existing = TableWriter::open_existing(
            rt.clone(),
            dir.path().to_path_buf(),
            SyncPolicy::EveryBatch,
            100,
        )
        .unwrap();
        assert_eq!(existing.spec, test_spec());
        assert_eq!(scan_ids(&rt, &existing.snapshot()), vec![1, 2, 3, 4]);
    }

    #[test]
    fn open_rejects_zero_flush_rows_and_spec_mismatch_and_bad_batch_schema() {
        let dir = tempfile::tempdir().unwrap();
        let rt = test_runtime();
        let spec = test_spec();

        assert!(matches!(
            TableWriter::open(
                rt.clone(),
                dir.path().to_path_buf(),
                spec.clone(),
                SyncPolicy::None,
                0
            ),
            Err(StorageError::Plan(_))
        ));

        let writer = TableWriter::open(
            rt.clone(),
            dir.path().to_path_buf(),
            spec,
            SyncPolicy::None,
            10,
        )
        .unwrap();
        let wrong_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let bad_batch = RecordBatch::try_new(
            wrong_schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )
        .unwrap();
        assert!(matches!(
            writer.append(bad_batch),
            Err(StorageError::Plan(_))
        ));
        drop(writer);

        let wrong_spec = TableSpec::unsorted(wrong_schema);
        assert!(matches!(
            TableWriter::open(
                rt,
                dir.path().to_path_buf(),
                wrong_spec,
                SyncPolicy::None,
                10
            ),
            Err(StorageError::Plan(_))
        ));
    }

    #[test]
    fn open_cleans_orphan_tmp_and_unreferenced_vortex_files() {
        let dir = tempfile::tempdir().unwrap();
        let rt = test_runtime();
        let spec = test_spec();

        let writer = TableWriter::open(
            rt.clone(),
            dir.path().to_path_buf(),
            spec.clone(),
            SyncPolicy::None,
            10,
        )
        .unwrap();
        drop(writer);

        let orphan_tmp = dir.path().join(".1.vortex.123-0.tmp");
        let orphan_vortex = dir.path().join("99.vortex");
        std::fs::write(&orphan_tmp, b"partial").unwrap();
        std::fs::write(&orphan_vortex, b"unreferenced").unwrap();

        let _reopened =
            TableWriter::open(rt, dir.path().to_path_buf(), spec, SyncPolicy::None, 10).unwrap();
        assert!(!orphan_tmp.exists());
        assert!(!orphan_vortex.exists());
        assert!(dir.path().join("manifest.log").exists());
    }
}
