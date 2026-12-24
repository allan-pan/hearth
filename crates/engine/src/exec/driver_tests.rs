use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow::array::Int64Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use tokio::sync::{Barrier, oneshot};

use super::*;

fn int_batch(values: &[i64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values.to_vec()))]).unwrap()
}

fn collect_values(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect()
}

struct ThreadRecordingSource {
    cursor: AtomicUsize,
    total: usize,
    names: Arc<Mutex<Vec<Option<String>>>>,
}

impl Source for ThreadRecordingSource {
    type Global = ();
    type Local = ();

    async fn init_global(&self, _slots: &[SlotValue], _target_workers: usize) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &()) {}

    async fn next(&self, _global: &(), _local: &mut ()) -> EngineResult<Option<RecordBatch>> {
        if self.cursor.fetch_add(1, Ordering::Relaxed) >= self.total {
            return Ok(None);
        }
        self.names
            .lock()
            .unwrap()
            .push(std::thread::current().name().map(String::from));
        Ok(Some(int_batch(&[1])))
    }
}

struct ThreadRecordingSink {
    names: Arc<Mutex<Vec<Option<String>>>>,
}

impl Sink for ThreadRecordingSink {
    type Global = Vec<RecordBatch>;
    type Local = Vec<RecordBatch>;
    type Output = Vec<RecordBatch>;

    fn init_global(&self) -> Self::Global {
        Vec::new()
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    fn sink(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        local.push(input);
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        self.names
            .lock()
            .unwrap()
            .push(std::thread::current().name().map(String::from));
        global.extend(local);
        Ok(())
    }

    fn finalize(&self, global: Self::Global) -> EngineResult<Self::Output> {
        self.names
            .lock()
            .unwrap()
            .push(std::thread::current().name().map(String::from));
        Ok(global)
    }
}

#[test]
fn drive_async_runs_workers_combine_and_finalize_on_storage_runtime() {
    for workers in [1, 4] {
        let rt = StorageRuntime::new(workers).unwrap();
        let source_names = Arc::new(Mutex::new(Vec::new()));
        let sink_names = Arc::new(Mutex::new(Vec::new()));
        let source = ThreadRecordingSource {
            cursor: AtomicUsize::new(0),
            total: workers * 2,
            names: source_names.clone(),
        };
        let sink = ThreadRecordingSink {
            names: sink_names.clone(),
        };

        let outer = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let out = outer
            .block_on(drive_async::<_, PhysicalOperator, _>(
                source,
                Vec::new(),
                sink,
                &[],
                &rt,
                workers,
            ))
            .unwrap();

        assert_eq!(out.len(), workers * 2);
        let seen_source = source_names.lock().unwrap();
        assert_eq!(seen_source.len(), workers * 2);
        assert!(
            seen_source
                .iter()
                .all(|name| name.as_deref() == Some("hearth-worker")),
            "expected all workers on hearth-worker, saw {seen_source:?}"
        );
        let seen_sink = sink_names.lock().unwrap();
        assert_eq!(seen_sink.len(), workers + 1);
        assert!(
            seen_sink
                .iter()
                .all(|name| name.as_deref() == Some("hearth-worker")),
            "expected combine/finalize on hearth-worker, saw {seen_sink:?}"
        );
    }
}

struct DropGuard {
    counter: Arc<AtomicUsize>,
    expected: usize,
    done: Arc<Mutex<Option<oneshot::Sender<()>>>>,
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        if self.counter.fetch_add(1, Ordering::SeqCst) + 1 == self.expected
            && let Some(tx) = self.done.lock().unwrap().take()
        {
            let _ = tx.send(());
        }
    }
}

struct StallingSource {
    started: Arc<Barrier>,
    cancelled: Arc<AtomicBool>,
    dropped_workers: Arc<AtomicUsize>,
    all_dropped: Arc<Mutex<Option<oneshot::Sender<()>>>>,
    expected_workers: usize,
    fail_first_worker: bool,
    worker_seq: AtomicUsize,
}

impl Source for StallingSource {
    type Global = ();
    type Local = DropGuard;

    async fn init_global(&self, _slots: &[SlotValue], _target_workers: usize) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &()) -> DropGuard {
        DropGuard {
            counter: self.dropped_workers.clone(),
            expected: self.expected_workers,
            done: self.all_dropped.clone(),
        }
    }

    async fn next(
        &self,
        _global: &(),
        _local: &mut DropGuard,
    ) -> EngineResult<Option<RecordBatch>> {
        let id = self.worker_seq.fetch_add(1, Ordering::Relaxed);
        self.started.wait().await;
        if self.fail_first_worker && id == 0 {
            return Err(EngineError::Execution("sibling error".to_string()));
        }
        std::future::pending::<()>().await;
        Ok(None)
    }

    fn cancel(&self, _global: &()) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
}

#[test]
fn dropping_drive_async_future_cancels_source_and_aborts_workers() {
    for workers in [1, 3] {
        let rt = Arc::new(StorageRuntime::new(workers).unwrap());
        let started = Arc::new(Barrier::new(workers + 1));
        let cancelled = Arc::new(AtomicBool::new(false));
        let dropped_workers = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = oneshot::channel();
        let source = StallingSource {
            started: started.clone(),
            cancelled: cancelled.clone(),
            dropped_workers: dropped_workers.clone(),
            all_dropped: Arc::new(Mutex::new(Some(done_tx))),
            expected_workers: workers,
            fail_first_worker: false,
            worker_seq: AtomicUsize::new(0),
        };

        let rt_task = rt.clone();
        rt.handle().block_on(async {
            let mut drive_task = tokio::spawn(async move {
                let _ = drive_async::<_, PhysicalOperator, _>(
                    source,
                    Vec::new(),
                    CollectSink,
                    &[],
                    &rt_task,
                    workers,
                )
                .await;
            });
            started.wait().await;
            drive_task.abort();
            let _ = (&mut drive_task).await;
            done_rx.await.unwrap();
        });

        assert!(cancelled.load(Ordering::SeqCst));
        assert_eq!(dropped_workers.load(Ordering::SeqCst), workers);
    }
}

#[test]
fn worker_error_aborts_stalled_siblings_immediately() {
    let workers = 3;
    let rt = StorageRuntime::new(workers).unwrap();
    let started = Arc::new(Barrier::new(workers));
    let cancelled = Arc::new(AtomicBool::new(false));
    let dropped_workers = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = oneshot::channel();
    let source = StallingSource {
        started,
        cancelled: cancelled.clone(),
        dropped_workers: dropped_workers.clone(),
        all_dropped: Arc::new(Mutex::new(Some(done_tx))),
        expected_workers: workers,
        fail_first_worker: true,
        worker_seq: AtomicUsize::new(0),
    };

    let err = rt.handle().block_on(async {
        let err = drive_async::<_, PhysicalOperator, _>(
            source,
            Vec::new(),
            CollectSink,
            &[],
            &rt,
            workers,
        )
        .await
        .unwrap_err();
        done_rx.await.unwrap();
        err
    });

    assert!(matches!(err, EngineError::Execution(msg) if msg == "sibling error"));
    assert!(cancelled.load(Ordering::SeqCst));
    assert_eq!(dropped_workers.load(Ordering::SeqCst), workers);
}

struct TestParallelSource {
    batches: Vec<RecordBatch>,
    cursor: AtomicUsize,
    panic_indices: Vec<usize>,
    fail_indices: Vec<usize>,
    barrier: Option<Arc<Barrier>>,
    cancelled: Arc<AtomicBool>,
}

impl Source for TestParallelSource {
    type Global = ();
    type Local = ();

    async fn init_global(&self, _slots: &[SlotValue], _target_workers: usize) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &()) {}

    async fn next(&self, _global: &(), _local: &mut ()) -> EngineResult<Option<RecordBatch>> {
        if self.cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let idx = self.cursor.fetch_add(1, Ordering::Relaxed);
        if let Some(barrier) = &self.barrier {
            barrier.wait().await;
        }
        if self.panic_indices.contains(&idx) {
            panic!("worker panic at {idx}");
        }
        if self.fail_indices.contains(&idx) {
            return Err(EngineError::Execution(format!("boom at {idx}")));
        }
        Ok(self.batches.get(idx).cloned())
    }

    fn cancel(&self, _global: &()) {
        self.cancelled.store(true, Ordering::Release);
    }
}

struct TrackingSink {
    combined: Arc<AtomicBool>,
    finalized: Arc<AtomicBool>,
}

impl Sink for TrackingSink {
    type Global = Vec<RecordBatch>;
    type Local = Vec<RecordBatch>;
    type Output = Vec<RecordBatch>;

    fn init_global(&self) -> Self::Global {
        Vec::new()
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    fn sink(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        local.push(input);
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        self.combined.store(true, Ordering::SeqCst);
        global.extend(local);
        Ok(())
    }

    fn finalize(&self, global: Self::Global) -> EngineResult<Self::Output> {
        self.finalized.store(true, Ordering::SeqCst);
        Ok(global)
    }
}

#[test]
fn drive_parallel_combines_results_across_workers() {
    let rt = StorageRuntime::new(4).unwrap();
    let batches: Vec<RecordBatch> = (0..20).map(|i| int_batch(&[i, i + 100])).collect();
    let source = TestParallelSource {
        batches,
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: Vec::new(),
        barrier: None,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    let out = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            source,
            Vec::new(),
            CollectSink,
            &[],
            &rt,
            4,
        ))
        .unwrap();

    let mut values = collect_values(&out);
    values.sort();
    let mut expected: Vec<i64> = (0..20).flat_map(|i| [i, i + 100]).collect();
    expected.sort();
    assert_eq!(values, expected);
}

#[test]
fn drive_parallel_early_finish_cancels_source_and_stops() {
    let rt = StorageRuntime::new(4).unwrap();
    let batches: Vec<RecordBatch> = (0..100).map(|i| int_batch(&[i])).collect();
    let cancelled = Arc::new(AtomicBool::new(false));
    let source = TestParallelSource {
        batches,
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: Vec::new(),
        barrier: None,
        cancelled: cancelled.clone(),
    };
    let ops = vec![PhysicalOperator::Limit(LimitOp {
        skip: 0,
        fetch: Some(3),
    })];
    let out = rt
        .handle()
        .block_on(drive_async(source, ops, CollectSink, &[], &rt, 4))
        .unwrap();

    assert!(cancelled.load(Ordering::Acquire));
    assert_eq!(collect_values(&out).len(), 3);
}

#[test]
fn drive_parallel_error_cancels_source_and_skips_combine_and_finalize() {
    let rt = StorageRuntime::new(4).unwrap();
    let batches: Vec<RecordBatch> = (0..20).map(|i| int_batch(&[i])).collect();
    let cancelled = Arc::new(AtomicBool::new(false));
    let combined = Arc::new(AtomicBool::new(false));
    let finalized = Arc::new(AtomicBool::new(false));
    let source = TestParallelSource {
        batches,
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: vec![2],
        barrier: None,
        cancelled: cancelled.clone(),
    };
    let sink = TrackingSink {
        combined: combined.clone(),
        finalized: finalized.clone(),
    };

    let err = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            source,
            Vec::new(),
            sink,
            &[],
            &rt,
            4,
        ))
        .unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg == "boom at 2"));
    assert!(cancelled.load(Ordering::Acquire));
    assert!(!combined.load(Ordering::SeqCst));
    assert!(!finalized.load(Ordering::SeqCst));
}

#[test]
fn drive_parallel_double_panic_and_error_unwinds_cleanly_and_keeps_runtime_healthy() {
    let rt = StorageRuntime::new(4).unwrap();
    let cancelled = Arc::new(AtomicBool::new(false));
    let source = TestParallelSource {
        batches: (0..20).map(|i| int_batch(&[i])).collect(),
        cursor: AtomicUsize::new(0),
        panic_indices: vec![0, 1],
        fail_indices: vec![2],
        barrier: Some(Arc::new(Barrier::new(4))),
        cancelled: cancelled.clone(),
    };

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = rt.handle().block_on(drive_async::<_, PhysicalOperator, _>(
            source,
            Vec::new(),
            CollectSink,
            &[],
            &rt,
            4,
        ));
    }));
    let payload = panicked.expect_err("worker panic should unwind to caller");
    let msg = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        msg == "worker panic at 0" || msg == "worker panic at 1",
        "unexpected panic: {msg}"
    );
    assert!(cancelled.load(Ordering::Acquire));

    let healthy = TestParallelSource {
        batches: vec![int_batch(&[42])],
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: Vec::new(),
        barrier: None,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    let out = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            healthy,
            Vec::new(),
            CollectSink,
            &[],
            &rt,
            4,
        ))
        .unwrap();
    assert_eq!(out.len(), 1);
}

struct CoopSource {
    total: usize,
    processed: Arc<AtomicUsize>,
    started: Mutex<Option<oneshot::Sender<()>>>,
}

impl Source for CoopSource {
    type Global = ();
    type Local = ();

    async fn init_global(&self, _slots: &[SlotValue], _target_workers: usize) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &()) {}

    async fn next(&self, _global: &(), _local: &mut ()) -> EngineResult<Option<RecordBatch>> {
        let idx = self.processed.fetch_add(1, Ordering::SeqCst);
        if idx == 0
            && let Some(tx) = self.started.lock().unwrap().take()
        {
            let _ = tx.send(());
        }
        if idx >= self.total {
            return Ok(None);
        }
        Ok(Some(int_batch(&[idx as i64])))
    }
}

#[test]
fn tight_in_memory_pipeline_yields_cooperatively_to_sibling_tasks() {
    let rt = Arc::new(StorageRuntime::new(1).unwrap());
    let total = 512;
    let processed = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = oneshot::channel();
    let source = CoopSource {
        total,
        processed: processed.clone(),
        started: Mutex::new(Some(started_tx)),
    };

    let rt_pipeline = rt.clone();
    let seen_mid_pipeline = rt.handle().block_on(async move {
        let (sibling_ready_tx, sibling_ready_rx) = oneshot::channel();
        let sibling_task = tokio::spawn(async move {
            let _ = sibling_ready_tx.send(());
            started_rx.await.unwrap();
            processed.load(Ordering::SeqCst)
        });
        sibling_ready_rx.await.unwrap();

        let pipeline_task = tokio::spawn(async move {
            drive_async::<_, PhysicalOperator, _>(
                source,
                Vec::new(),
                CollectSink,
                &[],
                &rt_pipeline,
                1,
            )
            .await
            .unwrap()
            .len()
        });

        let observed = sibling_task.await.unwrap();
        assert_eq!(pipeline_task.await.unwrap(), total);
        observed
    });

    assert!(
        seen_mid_pipeline < total,
        "expected sibling task to run before all {total} batches finished, observed {seen_mid_pipeline}"
    );
}
