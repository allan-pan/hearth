//! Shared Tokio worker pool that runs Vortex and storage work.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use tokio::runtime::{Builder, Runtime};
use tokio::sync::OnceCell;
use vortex::VortexSessionDefault;
use vortex::file::{OpenOptionsSessionExt, VortexFile};
use vortex::io::runtime::{AbortHandleRef, Executor, Handle};
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;

use crate::block_index::{BLOCK_INDEX_METADATA_KEY, BlockIndex};
use crate::error::{StorageError, StorageResult};

pub(crate) struct CachedFile {
    pub file: VortexFile,
    pub block_index: BlockIndex,
}

struct CacheEntry {
    size_bytes: u64,
    cell: Arc<OnceCell<Arc<CachedFile>>>,
}

#[derive(Default)]
struct FileCache {
    entries: Mutex<HashMap<PathBuf, CacheEntry>>,
}

struct PendingEntryGuard<'a> {
    cache: &'a FileCache,
    path: &'a Path,
    cell: Arc<OnceCell<Arc<CachedFile>>>,
}

impl Drop for PendingEntryGuard<'_> {
    fn drop(&mut self) {
        if self.cell.initialized() {
            return;
        }
        let mut entries = self.cache.lock_entries();
        // Remove only when no concurrent waiter holds a clone (strong_count == 2: map + guard).
        if entries
            .get(self.path)
            .is_some_and(|e| Arc::ptr_eq(&e.cell, &self.cell) && Arc::strong_count(&e.cell) == 2)
        {
            entries.remove(self.path);
        }
    }
}

impl FileCache {
    fn lock_entries(&self) -> std::sync::MutexGuard<'_, HashMap<PathBuf, CacheEntry>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    async fn open_cached(
        &self,
        session: &VortexSession,
        path: &Path,
        size_bytes: u64,
    ) -> StorageResult<Arc<CachedFile>> {
        let (cell, replaced) = {
            let mut entries = self.lock_entries();
            if let Some(entry) = entries.get(path)
                && entry.size_bytes == size_bytes
            {
                (Arc::clone(&entry.cell), None)
            } else {
                let cell = Arc::new(OnceCell::new());
                let prev = entries.insert(
                    path.to_path_buf(),
                    CacheEntry {
                        size_bytes,
                        cell: Arc::clone(&cell),
                    },
                );
                (cell, prev)
            }
        };
        drop(replaced);

        let guard = PendingEntryGuard {
            cache: self,
            path,
            cell,
        };

        guard
            .cell
            .get_or_try_init(|| open_vortex_file(session, path, size_bytes))
            .await
            .map(Arc::clone)
    }

    fn evict(&self, path: &Path) {
        let removed = {
            let mut entries = self.lock_entries();
            entries.remove(path)
        };
        drop(removed);
    }
}

async fn open_vortex_file(
    session: &VortexSession,
    path: &Path,
    size_bytes: u64,
) -> StorageResult<Arc<CachedFile>> {
    let mut opts = session.open_options().include_metadata();
    if size_bytes > 0 {
        opts = opts.with_file_size(size_bytes);
    }
    let file = opts.open_path(path).await?.with_caching();
    let segment = file
        .metadata_segment(BLOCK_INDEX_METADATA_KEY)
        .ok_or_else(|| {
            StorageError::Internal(format!(
                "missing required {BLOCK_INDEX_METADATA_KEY} metadata segment in {}",
                path.display()
            ))
        })?;
    let block_index = BlockIndex::decode(segment.as_slice())?;
    if block_index.row_count() != file.row_count() {
        return Err(StorageError::Internal(format!(
            "block index row_count {} does not match Vortex file row_count {} in {}",
            block_index.row_count(),
            file.row_count(),
            path.display()
        )));
    }
    Ok(Arc::new(CachedFile { file, block_index }))
}

struct WorkerExecutor {
    handle: tokio::runtime::Handle,
}

impl Executor for WorkerExecutor {
    fn spawn(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
        Box::new(self.handle.spawn(fut).abort_handle())
    }

    fn spawn_io(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
        Box::new(self.handle.spawn(fut).abort_handle())
    }

    fn spawn_cpu(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
        Box::new(self.handle.spawn(async move { task() }).abort_handle())
    }

    fn spawn_blocking_io(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
        Box::new(self.handle.spawn_blocking(task).abort_handle())
    }
}

/// Safe to drop inside an async context: the worker pool shuts down in the background.
pub struct StorageRuntime {
    runtime: Option<Runtime>,
    _executor: Arc<dyn Executor>,
    session: VortexSession,
    threads: usize,
    file_cache: FileCache,
}

impl StorageRuntime {
    /// `threads` must be >= 1.
    pub fn new(threads: usize) -> std::io::Result<Self> {
        if threads == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "threads must be >= 1",
            ));
        }
        let runtime = Builder::new_multi_thread()
            .worker_threads(threads)
            .thread_name("hearth-worker")
            .enable_all()
            .build()?;
        let executor: Arc<dyn Executor> = Arc::new(WorkerExecutor {
            handle: runtime.handle().clone(),
        });
        let session = VortexSession::default().with_handle(Handle::new(Arc::downgrade(&executor)));
        Ok(Self {
            runtime: Some(runtime),
            _executor: executor,
            session,
            threads,
            file_cache: FileCache::default(),
        })
    }

    pub fn default_threads() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }

    /// 1 worker thread per core (fallback: 1).
    pub fn with_defaults() -> std::io::Result<Self> {
        Self::new(Self::default_threads())
    }

    /// Session bound weakly to this pool; stops working once this runtime is dropped.
    pub fn session(&self) -> VortexSession {
        self.session.clone()
    }

    pub fn handle(&self) -> &tokio::runtime::Handle {
        self.runtime
            .as_ref()
            .expect("runtime present until drop")
            .handle()
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub(crate) async fn open_cached(
        &self,
        path: &Path,
        size_bytes: u64,
    ) -> StorageResult<Arc<CachedFile>> {
        self.file_cache
            .open_cached(&self.session, path, size_bytes)
            .await
    }

    pub(crate) fn evict_cached(&self, path: &Path) {
        self.file_cache.evict(path);
    }
}

impl Drop for StorageRuntime {
    fn drop(&mut self) {
        // Tokio panics if a Runtime is dropped in an async context; shutdown_background does not.
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::arrow::ArrowSessionExt;
    use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt};

    #[test]
    fn storage_runtime_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<StorageRuntime>();
    }

    #[test]
    fn rejects_zero_threads() {
        assert!(StorageRuntime::new(0).is_err());
    }

    #[test]
    fn executor_tasks_run_on_worker_pool() {
        let rt = StorageRuntime::new(2).unwrap();
        let session = rt.session();
        let handle = RuntimeSessionExt::handle(&session);

        let spawned = handle.spawn(async { std::thread::current().name().map(String::from) });
        let io = handle.spawn_io(async { std::thread::current().name().map(String::from) });
        let cpu = handle.spawn_cpu(|| std::thread::current().name().map(String::from));

        assert_eq!(
            rt.handle().block_on(spawned).as_deref(),
            Some("hearth-worker")
        );
        assert_eq!(rt.handle().block_on(io).as_deref(), Some("hearth-worker"));
        assert_eq!(rt.handle().block_on(cpu).as_deref(), Some("hearth-worker"));
    }

    #[test]
    fn vortex_round_trip_on_session() {
        let rt = StorageRuntime::new(2).unwrap();
        let session = rt.session();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("roundtrip.vortex");

        let rows = rt
            .handle()
            .block_on(async {
                let batch = crate::test_util::sample_batch();
                let schema = batch.schema();
                let array = session.arrow().from_arrow_record_batch(batch, &schema)?;
                session
                    .write_options()
                    .write(
                        &mut tokio::fs::File::create(&path).await?,
                        array.to_array_stream(),
                    )
                    .await?;
                let read = session
                    .open_options()
                    .open_path(path.clone())
                    .await?
                    .scan()?
                    .into_array_stream()?
                    .read_all()
                    .await?;
                Ok::<_, Box<dyn std::error::Error>>(read.len())
            })
            .unwrap();
        assert_eq!(rows, 3);
    }

    #[test]
    fn drop_after_work_does_not_panic() {
        let rt = StorageRuntime::new(1).unwrap();
        let session = rt.session();
        let handle = RuntimeSessionExt::handle(&session);
        let v = rt.handle().block_on(handle.spawn_cpu(|| 41 + 1));
        assert_eq!(v, 42);
        drop(rt);
    }

    #[test]
    fn drop_inside_async_context_does_not_panic() {
        let rt = StorageRuntime::new(1).unwrap();
        let outer = tokio::runtime::Runtime::new().unwrap();
        outer.block_on(async move { drop(rt) });
    }

    #[test]
    fn open_cached_reuses_handle_cleans_up_errors_and_rejects_missing_index() {
        let rt = Arc::new(StorageRuntime::new(2).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let file =
            crate::write::write_tablefile(&rt, dir.path(), 1, crate::test_util::sample_batch())
                .unwrap();

        let (first, second) = rt.handle().block_on(async {
            let a = rt.open_cached(&file.path, file.size_bytes).await.unwrap();
            let b = rt.open_cached(&file.path, file.size_bytes).await.unwrap();
            (a, b)
        });
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.block_index.row_count(), 3);

        // Failed open removes its cache slot rather than leaking an empty OnceCell.
        let missing = dir.path().join("missing.vortex");
        assert!(rt.handle().block_on(rt.open_cached(&missing, 0)).is_err());
        assert!(!rt.file_cache.entries.lock().unwrap().contains_key(&missing));

        // Raw Vortex file without hearth.block_index.v1 is rejected.
        let raw_path = dir.path().join("raw.vortex");
        let err = rt
            .handle()
            .block_on(async {
                let batch = crate::test_util::sample_batch();
                let schema = batch.schema();
                let array = rt
                    .session()
                    .arrow()
                    .from_arrow_record_batch(batch, &schema)
                    .unwrap();
                rt.session()
                    .write_options()
                    .write(
                        &mut tokio::fs::File::create(&raw_path).await.unwrap(),
                        array.to_array_stream(),
                    )
                    .await
                    .unwrap();
                let size = std::fs::metadata(&raw_path).unwrap().len();
                rt.open_cached(&raw_path, size).await
            })
            .err()
            .expect("missing block index must error");
        assert!(matches!(err, StorageError::Internal(_)));
        assert!(
            !rt.file_cache
                .entries
                .lock()
                .unwrap()
                .contains_key(&raw_path)
        );
    }

    #[test]
    fn evict_cached_removes_only_target_entry_and_is_noop_for_absent_paths() {
        let rt = StorageRuntime::new(1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let file1 =
            crate::write::write_tablefile(&rt, dir.path(), 1, crate::test_util::sample_batch())
                .unwrap();
        let file2 =
            crate::write::write_tablefile(&rt, dir.path(), 2, crate::test_util::sample_batch())
                .unwrap();

        rt.evict_cached(&file1.path);

        let (first, other) = rt.handle().block_on(async {
            let a = rt.open_cached(&file1.path, file1.size_bytes).await.unwrap();
            let b = rt.open_cached(&file2.path, file2.size_bytes).await.unwrap();
            (a, b)
        });
        assert_eq!(Arc::strong_count(&first), 2);
        assert_eq!(Arc::strong_count(&other), 2);

        rt.evict_cached(&file1.path);
        assert_eq!(Arc::strong_count(&first), 1);
        let held_rows = rt.handle().block_on(async {
            first
                .file
                .scan()
                .unwrap()
                .into_array_stream()
                .unwrap()
                .read_all()
                .await
                .unwrap()
                .len()
        });
        assert_eq!(held_rows, 3);

        let (reopened, other_again) = rt.handle().block_on(async {
            let a = rt.open_cached(&file1.path, file1.size_bytes).await.unwrap();
            let b = rt.open_cached(&file2.path, file2.size_bytes).await.unwrap();
            (a, b)
        });
        assert!(!Arc::ptr_eq(&first, &reopened));
        assert!(Arc::ptr_eq(&other, &other_again));

        std::fs::remove_file(&file1.path).unwrap();
        rt.evict_cached(&file1.path);
        let err = rt
            .handle()
            .block_on(rt.open_cached(&file1.path, file1.size_bytes))
            .err()
            .expect("evicted and deleted file must fail to reopen");
        assert!(matches!(err, StorageError::Vortex(_)));
    }
}
