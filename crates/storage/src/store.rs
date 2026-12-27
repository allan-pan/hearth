//! Durable directory-backed multi-table store managing one [`TableWriter`] per table subdirectory.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::compact::CompactionStats;
use crate::error::{StorageError, StorageResult};
use crate::ingest::{TableWriter, ValidatedWriteConfig, WriteConfig, load_table_readonly};
use crate::manifest::ManifestLog;
use crate::runtime::StorageRuntime;
use crate::table::{Snapshot, TableSpec};

static NEXT_STAGING_ID: AtomicU64 = AtomicU64::new(0);

const STAGING_PREFIX: &str = ".create-";
const STAGING_SUFFIX: &str = ".tmp";

pub struct TableStore {
    runtime: Arc<StorageRuntime>,
    root_dir: PathBuf,
    config: ValidatedWriteConfig,
    create_lock: Mutex<()>,
    tables: RwLock<HashMap<String, Arc<TableWriter>>>,
}

impl TableStore {
    pub fn open(
        runtime: Arc<StorageRuntime>,
        root_dir: PathBuf,
        config: WriteConfig,
    ) -> StorageResult<Self> {
        let config = config.validated()?;
        std::fs::create_dir_all(&root_dir)?;

        let discovered = discover_entries(&root_dir)?;

        for staging in discovered.stale_staging {
            let _ = std::fs::remove_dir_all(staging);
        }
        let mut tables = HashMap::with_capacity(discovered.tables.len());
        for (table_name, path) in discovered.tables {
            let writer = TableWriter::open_validated(runtime.clone(), path, config)?;
            tables.insert(table_name, Arc::new(writer));
        }

        Ok(Self {
            runtime,
            root_dir,
            config,
            create_lock: Mutex::new(()),
            tables: RwLock::new(tables),
        })
    }

    /// Table names must be non-empty ASCII lowercase (`[a-z_][a-z0-9_]*`) so they are portable
    /// across case-insensitive filesystems and match normalized unquoted SQL identifiers.
    pub fn create_table(&self, name: &str, spec: TableSpec) -> StorageResult<Arc<TableWriter>> {
        if !is_valid_table_name(name) {
            return Err(StorageError::Plan(format!("invalid table name: {name}")));
        }
        let _create_guard = self.create_lock.lock().unwrap();
        if self.tables.read().unwrap().contains_key(name) {
            return Err(StorageError::Plan(format!("table already exists: {name}")));
        }

        let table_dir = self.root_dir.join(name);
        if table_dir.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("path already exists: {}", table_dir.display()),
            )
            .into());
        }

        let staging_dir = self.root_dir.join(format!(
            "{STAGING_PREFIX}{name}-{}-{}{STAGING_SUFFIX}",
            std::process::id(),
            NEXT_STAGING_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&staging_dir)?;

        let staged = (|| -> StorageResult<()> {
            let _manifest = ManifestLog::create(&staging_dir, &spec)?;
            std::fs::rename(&staging_dir, &table_dir)?;
            Ok(())
        })();
        if let Err(err) = staged {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(err);
        }

        let writer = Arc::new(TableWriter::open_validated(
            self.runtime.clone(),
            table_dir,
            self.config,
        )?);
        self.tables
            .write()
            .unwrap()
            .insert(name.to_owned(), writer.clone());
        Ok(writer)
    }

    pub fn writer(&self, name: &str) -> Option<Arc<TableWriter>> {
        self.tables.read().unwrap().get(name).cloned()
    }

    pub fn snapshot(&self, name: &str) -> Option<Snapshot> {
        self.tables.read().unwrap().get(name).map(|w| w.snapshot())
    }

    /// Runs a full compaction on the named table and waits for completion.
    pub fn compact_table(&self, name: &str) -> StorageResult<CompactionStats> {
        let writer = self
            .writer(name)
            .ok_or_else(|| StorageError::Plan(format!("table not found: {name}")))?;
        writer.compact()
    }
}

/// Loads read-only snapshots of every table in `root_dir` without modifying disk.
///
/// Assumes inactive directory: no concurrent [`TableWriter`] may flush and
/// remove WAL segments between reading `manifest.log` and reading WAL files.
pub fn load_readonly(root_dir: &Path) -> StorageResult<BTreeMap<String, Snapshot>> {
    let discovered = discover_entries(root_dir)?;
    let mut snapshots = BTreeMap::new();
    for (table_name, path) in discovered.tables {
        snapshots.insert(table_name, load_table_readonly(&path)?);
    }
    Ok(snapshots)
}

struct DiscoveredEntries {
    tables: Vec<(String, PathBuf)>,
    stale_staging: Vec<PathBuf>,
}

fn discover_entries(root_dir: &Path) -> StorageResult<DiscoveredEntries> {
    let mut stale_staging = Vec::new();
    let mut tables = Vec::new();
    for entry in std::fs::read_dir(root_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let path = entry.path();
        let name = entry.file_name();
        if let Some(s) = name.to_str()
            && is_staging_dir_name(s)
        {
            stale_staging.push(path);
            continue;
        }
        if !ManifestLog::exists_in(&path) {
            continue;
        }
        let Some(table_name) = name.to_str() else {
            return Err(StorageError::Internal(format!(
                "non-UTF-8 table directory name: {:?}",
                name
            )));
        };
        if !is_valid_table_name(table_name) {
            return Err(StorageError::Internal(format!(
                "invalid table directory name on disk: {table_name}"
            )));
        }
        tables.push((table_name.to_owned(), path));
    }
    Ok(DiscoveredEntries {
        tables,
        stale_staging,
    })
}

fn is_staging_dir_name(name: &str) -> bool {
    name.starts_with(STAGING_PREFIX) && name.ends_with(STAGING_SUFFIX)
}

fn is_valid_table_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    let valid_first = bytes
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b == b'_');
    let valid_rest = bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    valid_first && valid_rest
}

#[cfg(test)]
mod tests {
    use arrow::array::{ArrayRef, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;

    use super::*;
    use crate::ingest::SyncPolicy;
    use crate::test_util::write_config;

    fn test_spec() -> TableSpec {
        TableSpec::unsorted(Arc::new(Schema::new(vec![Field::new(
            "id",
            DataType::Int64,
            false,
        )])))
    }

    #[test]
    fn rejects_invalid_and_duplicate_table_names() {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let store = TableStore::open(
            rt,
            dir.path().to_path_buf(),
            write_config(SyncPolicy::None, 100),
        )
        .unwrap();
        let spec = test_spec();

        for bad in [
            "", ".", "..", "a/b", "a\\b", "/abs", "a\0b", "Ticks", "1abc", "a-b",
        ] {
            assert!(
                matches!(
                    store.create_table(bad, spec.clone()),
                    Err(StorageError::Plan(_))
                ),
                "expected invalid table name error for {bad:?}"
            );
        }

        store.create_table("ticks_1", spec.clone()).unwrap();
        assert!(store.writer("ticks_1").is_some());
        assert!(store.snapshot("ticks_1").is_some());
        assert!(matches!(
            store.create_table("ticks_1", spec),
            Err(StorageError::Plan(_))
        ));
    }

    #[test]
    fn create_table_refuses_to_hijack_existing_unrelated_directory() {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let unrelated = dir.path().join("existing");
        std::fs::create_dir(&unrelated).unwrap();
        let sentinel = unrelated.join("keep.txt");
        std::fs::write(&sentinel, b"important").unwrap();

        let store = TableStore::open(
            rt,
            dir.path().to_path_buf(),
            write_config(SyncPolicy::None, 100),
        )
        .unwrap();
        assert!(matches!(
            store.create_table("existing", test_spec()),
            Err(StorageError::Io(ref e)) if e.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert!(sentinel.exists());
        assert!(!ManifestLog::exists_in(&unrelated));
    }

    #[test]
    fn open_sweeps_stale_staging_recovers_tables_and_rejects_invalid_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let spec = test_spec();

        {
            let store = TableStore::open(
                rt.clone(),
                dir.path().to_path_buf(),
                write_config(SyncPolicy::EveryBatch, 100),
            )
            .unwrap();
            let writer = store.create_table("trades", spec.clone()).unwrap();
            let batch = RecordBatch::try_new(
                spec.schema().clone(),
                vec![Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef],
            )
            .unwrap();
            writer.append(batch).unwrap();
        }

        let stale = dir.path().join(".create-aborted-99-0.tmp");
        std::fs::create_dir(&stale).unwrap();
        std::fs::write(dir.path().join("README.txt"), b"ignore me").unwrap();
        std::fs::create_dir(dir.path().join("NotATable")).unwrap();

        let reopened = TableStore::open(
            rt.clone(),
            dir.path().to_path_buf(),
            write_config(SyncPolicy::EveryBatch, 100),
        )
        .unwrap();
        assert!(!stale.exists());
        assert!(reopened.writer("trades").is_some());
        assert_eq!(reopened.snapshot("trades").unwrap().mem_batches.len(), 1);
        assert!(reopened.writer("NotATable").is_none());
        drop(reopened);

        let bad_dir = dir.path().join("BadName");
        drop(
            TableWriter::create(
                rt.clone(),
                bad_dir,
                spec,
                write_config(SyncPolicy::None, 100),
            )
            .unwrap(),
        );
        assert!(matches!(
            TableStore::open(
                rt,
                dir.path().to_path_buf(),
                write_config(SyncPolicy::None, 100)
            ),
            Err(StorageError::Internal(_))
        ));
    }

    #[test]
    fn load_readonly_loads_flushed_files_and_unflushed_wal_batches() {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let spec = TableSpec::new(test_spec().schema().clone(), ["id"]).unwrap();

        {
            let store = TableStore::open(
                rt,
                dir.path().to_path_buf(),
                write_config(SyncPolicy::EveryBatch, 100),
            )
            .unwrap();
            let writer = store.create_table("events", spec.clone()).unwrap();
            let flushed = RecordBatch::try_new(
                spec.schema().clone(),
                vec![Arc::new(Int64Array::from(vec![10, 20])) as ArrayRef],
            )
            .unwrap();
            writer.append(flushed).unwrap();
            writer.flush().unwrap();

            let live = RecordBatch::try_new(
                spec.schema().clone(),
                vec![Arc::new(Int64Array::from(vec![30, 40, 50])) as ArrayRef],
            )
            .unwrap();
            writer.append(live).unwrap();
        }

        let snapshots = load_readonly(dir.path()).unwrap();
        assert_eq!(snapshots.len(), 1);
        let snap = snapshots.get("events").unwrap();
        assert_eq!(snap.version, 0);
        assert_eq!(snap.schema, *spec.schema());
        assert_eq!(snap.sort_key.as_ref(), ["id"]);
        assert_eq!(snap.files.len(), 1);
        assert_eq!(snap.files[0].row_count, 2);
        assert_eq!(snap.mem_batches.len(), 1);
        assert_eq!(snap.mem_batches[0].num_rows(), 3);
    }

    #[test]
    fn load_readonly_does_not_create_missing_dir_or_mutate_stale_staging() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does_not_exist");
        assert!(matches!(
            load_readonly(&missing),
            Err(StorageError::Io(ref e)) if e.kind() == std::io::ErrorKind::NotFound
        ));
        assert!(!missing.exists());

        let file_path = dir.path().join("not_a_dir");
        std::fs::write(&file_path, b"hello").unwrap();
        assert!(matches!(
            load_readonly(&file_path),
            Err(StorageError::Io(_))
        ));

        let stale = dir.path().join(".create-aborted-99-0.tmp");
        std::fs::create_dir(&stale).unwrap();
        let snapshots = load_readonly(dir.path()).unwrap();
        assert!(snapshots.is_empty());
        assert!(stale.exists());
    }

    #[test]
    fn load_readonly_works_for_sync_policy_none_tables() {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let spec = test_spec();

        {
            let store = TableStore::open(
                rt,
                dir.path().to_path_buf(),
                write_config(SyncPolicy::None, 100),
            )
            .unwrap();
            let writer = store.create_table("metrics", spec.clone()).unwrap();
            let batch = RecordBatch::try_new(
                spec.schema().clone(),
                vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef],
            )
            .unwrap();
            writer.append(batch).unwrap();
            writer.flush().unwrap();
        }

        let snapshots = load_readonly(dir.path()).unwrap();
        let snap = snapshots.get("metrics").unwrap();
        assert_eq!(snap.files.len(), 1);
        assert_eq!(snap.files[0].row_count, 4);
        assert!(snap.mem_batches.is_empty());
    }

    #[test]
    fn open_and_writer_reject_invalid_compaction_config_before_touching_disk() {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let bad_config = WriteConfig {
            compaction: crate::compact::CompactionConfig {
                min_files: 1,
                ..crate::compact::CompactionConfig::default()
            },
            ..write_config(SyncPolicy::None, 100)
        };

        let store_path = dir.path().join("store");
        assert!(matches!(
            TableStore::open(rt.clone(), store_path.clone(), bad_config),
            Err(StorageError::Plan(_))
        ));
        assert!(!store_path.exists());

        let writer_parent = dir.path().join("nested");
        let writer_path = writer_parent.join("table");
        assert!(matches!(
            TableWriter::create(rt.clone(), writer_path.clone(), test_spec(), bad_config),
            Err(StorageError::Plan(_))
        ));
        assert!(!writer_parent.exists());

        assert!(matches!(
            TableWriter::open(rt, writer_path, bad_config),
            Err(StorageError::Plan(_))
        ));
    }

    #[test]
    fn compact_table_merges_flushed_files_and_rejects_missing_table() {
        let spec = test_spec();
        for compaction in [
            crate::compact::CompactionConfig::disabled(),
            crate::compact::CompactionConfig::default(),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let rt = Arc::new(StorageRuntime::new(1).unwrap());
            let store = TableStore::open(
                rt,
                dir.path().to_path_buf(),
                WriteConfig {
                    compaction,
                    ..write_config(SyncPolicy::None, 100)
                },
            )
            .unwrap();

            assert!(matches!(
                store.compact_table("missing"),
                Err(StorageError::Plan(_))
            ));

            let writer = store.create_table("ticks", spec.clone()).unwrap();
            for vals in [vec![1, 2], vec![3, 4, 5]] {
                let batch = RecordBatch::try_new(
                    spec.schema().clone(),
                    vec![Arc::new(Int64Array::from(vals)) as ArrayRef],
                )
                .unwrap();
                writer.append(batch).unwrap();
                writer.flush().unwrap();
            }
            assert_eq!(store.snapshot("ticks").unwrap().files.len(), 2);

            let stats = store.compact_table("ticks").unwrap();
            assert_eq!(stats.files_in, 2);
            assert_eq!(stats.files_out, 1);
            assert_eq!(stats.rows_compacted, 5);
            assert_eq!(store.snapshot("ticks").unwrap().files.len(), 1);

            let noop = store.compact_table("ticks").unwrap();
            assert_eq!(noop, CompactionStats::default());
        }
    }
}
