//! Shared Tokio worker pool that runs Vortex and storage work.

use std::sync::Arc;

use futures::future::BoxFuture;
use tokio::runtime::{Builder, Runtime};
use vortex::VortexSessionDefault;
use vortex::io::runtime::{AbortHandleRef, Executor, Handle};
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;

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
}
