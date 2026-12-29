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

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &(), _worker_id: usize) {}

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

    fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<Self::Global> {
        Ok(Vec::new())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    async fn sink(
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

    async fn finalize(
        &self,
        global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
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
        let rt = Arc::new(StorageRuntime::new(workers).unwrap());
        let ctx = ExecContext::new(rt);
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
                &ctx,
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
    cancel_calls: Arc<AtomicUsize>,
    dropped_workers: Arc<AtomicUsize>,
    all_dropped: Arc<Mutex<Option<oneshot::Sender<()>>>>,
    expected_workers: usize,
    fail_first_worker: bool,
    worker_seq: AtomicUsize,
}

impl Source for StallingSource {
    type Global = ();
    type Local = DropGuard;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &(), _worker_id: usize) -> DropGuard {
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
        self.cancel_calls.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn dropping_drive_async_future_cancels_source_and_aborts_workers() {
    for workers in [1, 3] {
        let rt = Arc::new(StorageRuntime::new(workers).unwrap());
        let started = Arc::new(Barrier::new(workers + 1));
        let cancel_calls = Arc::new(AtomicUsize::new(0));
        let dropped_workers = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = oneshot::channel();
        let source = StallingSource {
            started: started.clone(),
            cancel_calls: cancel_calls.clone(),
            dropped_workers: dropped_workers.clone(),
            all_dropped: Arc::new(Mutex::new(Some(done_tx))),
            expected_workers: workers,
            fail_first_worker: false,
            worker_seq: AtomicUsize::new(0),
        };

        let ctx_task = ExecContext::new(rt.clone());
        rt.handle().block_on(async {
            let mut drive_task = tokio::spawn(async move {
                let _ = drive_async::<_, PhysicalOperator, _>(
                    source,
                    Vec::new(),
                    CollectSink,
                    &[],
                    &ctx_task,
                    workers,
                )
                .await;
            });
            started.wait().await;
            drive_task.abort();
            let _ = (&mut drive_task).await;
            done_rx.await.unwrap();
        });

        assert_eq!(cancel_calls.load(Ordering::SeqCst), 1);
        assert_eq!(dropped_workers.load(Ordering::SeqCst), workers);
    }
}

#[test]
fn worker_error_aborts_stalled_siblings_immediately() {
    let workers = 3;
    let rt = Arc::new(StorageRuntime::new(workers).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let started = Arc::new(Barrier::new(workers));
    let cancel_calls = Arc::new(AtomicUsize::new(0));
    let dropped_workers = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = oneshot::channel();
    let source = StallingSource {
        started,
        cancel_calls: cancel_calls.clone(),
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
            &ctx,
            workers,
        )
        .await
        .unwrap_err();
        done_rx.await.unwrap();
        err
    });

    assert!(matches!(err, EngineError::Execution(msg) if msg == "sibling error"));
    assert_eq!(cancel_calls.load(Ordering::SeqCst), 1);
    assert_eq!(dropped_workers.load(Ordering::SeqCst), workers);
}

struct TestParallelSource {
    batches: Vec<RecordBatch>,
    cursor: AtomicUsize,
    panic_indices: Vec<usize>,
    fail_indices: Vec<usize>,
    barrier: Option<Arc<Barrier>>,
    cancel_calls: Arc<AtomicUsize>,
}

impl Source for TestParallelSource {
    type Global = ();
    type Local = ();

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &(), _worker_id: usize) {}

    async fn next(&self, _global: &(), _local: &mut ()) -> EngineResult<Option<RecordBatch>> {
        if self.cancel_calls.load(Ordering::Acquire) > 0 {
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
        self.cancel_calls.fetch_add(1, Ordering::SeqCst);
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

    fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<Self::Global> {
        Ok(Vec::new())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    async fn sink(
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

    async fn finalize(
        &self,
        global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
        self.finalized.store(true, Ordering::SeqCst);
        Ok(global)
    }
}

#[test]
fn drive_parallel_combines_results_across_workers() {
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let batches: Vec<RecordBatch> = (0..20).map(|i| int_batch(&[i, i + 100])).collect();
    let source = TestParallelSource {
        batches,
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: Vec::new(),
        barrier: None,
        cancel_calls: Arc::new(AtomicUsize::new(0)),
    };
    let out = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            source,
            Vec::new(),
            CollectSink,
            &[],
            &ctx,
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
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let batches: Vec<RecordBatch> = (0..100).map(|i| int_batch(&[i])).collect();
    let cancel_calls = Arc::new(AtomicUsize::new(0));
    let source = TestParallelSource {
        batches,
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: Vec::new(),
        barrier: None,
        cancel_calls: cancel_calls.clone(),
    };
    let ops = vec![PhysicalOperator::Limit(LimitOp {
        skip: 0,
        fetch: Some(3),
    })];
    let out = rt
        .handle()
        .block_on(drive_async(source, ops, CollectSink, &[], &ctx, 4))
        .unwrap();

    assert_eq!(cancel_calls.load(Ordering::SeqCst), 1);
    assert_eq!(collect_values(&out).len(), 3);
}

#[test]
fn drive_parallel_error_cancels_source_and_skips_combine_and_finalize() {
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let batches: Vec<RecordBatch> = (0..20).map(|i| int_batch(&[i])).collect();
    let cancel_calls = Arc::new(AtomicUsize::new(0));
    let combined = Arc::new(AtomicBool::new(false));
    let finalized = Arc::new(AtomicBool::new(false));
    let source = TestParallelSource {
        batches,
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: vec![2],
        barrier: None,
        cancel_calls: cancel_calls.clone(),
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
            &ctx,
            4,
        ))
        .unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg == "boom at 2"));
    assert_eq!(cancel_calls.load(Ordering::SeqCst), 1);
    assert!(!combined.load(Ordering::SeqCst));
    assert!(!finalized.load(Ordering::SeqCst));
}

#[test]
fn drive_parallel_double_panic_and_error_unwinds_cleanly_and_keeps_runtime_healthy() {
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let cancel_calls = Arc::new(AtomicUsize::new(0));
    let source = TestParallelSource {
        batches: (0..20).map(|i| int_batch(&[i])).collect(),
        cursor: AtomicUsize::new(0),
        panic_indices: vec![0, 1],
        fail_indices: vec![2],
        barrier: Some(Arc::new(Barrier::new(4))),
        cancel_calls: cancel_calls.clone(),
    };

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = rt.handle().block_on(drive_async::<_, PhysicalOperator, _>(
            source,
            Vec::new(),
            CollectSink,
            &[],
            &ctx,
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
    assert_eq!(cancel_calls.load(Ordering::SeqCst), 1);

    let healthy = TestParallelSource {
        batches: vec![int_batch(&[42])],
        cursor: AtomicUsize::new(0),
        panic_indices: Vec::new(),
        fail_indices: Vec::new(),
        barrier: None,
        cancel_calls: Arc::new(AtomicUsize::new(0)),
    };
    let out = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            healthy,
            Vec::new(),
            CollectSink,
            &[],
            &ctx,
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

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &(), _worker_id: usize) {}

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

    let ctx_pipeline = ExecContext::new(rt.clone());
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
                &ctx_pipeline,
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

struct ReverseOrderLocal {
    worker_id: usize,
    emitted: bool,
    gate: Option<oneshot::Receiver<()>>,
    release: Option<oneshot::Sender<()>>,
}

impl Drop for ReverseOrderLocal {
    fn drop(&mut self) {
        if let Some(tx) = self.release.take() {
            let _ = tx.send(());
        }
    }
}

struct ReverseOrderSource {
    /// Each worker `w` takes its `(gate, release)` in `init_local`, awaits `gate` before emitting
    /// its own `worker_id`, and notifies `release` when its worker local drops as `run()` exits —
    /// forcing completion in reverse worker order `worker_count - 1, ..., 1, 0`.
    gates: Vec<Mutex<Option<oneshot::Receiver<()>>>>,
    releases: Vec<Mutex<Option<oneshot::Sender<()>>>>,
}

impl Source for ReverseOrderSource {
    type Global = ();
    type Local = ReverseOrderLocal;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &(), worker_id: usize) -> Self::Local {
        ReverseOrderLocal {
            worker_id,
            emitted: false,
            gate: self.gates[worker_id].lock().unwrap().take(),
            release: self.releases[worker_id].lock().unwrap().take(),
        }
    }

    async fn next(
        &self,
        _global: &(),
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        if local.emitted {
            return Ok(None);
        }
        if let Some(rx) = local.gate.take() {
            rx.await.unwrap();
        }
        local.emitted = true;
        Ok(Some(int_batch(&[local.worker_id as i64])))
    }
}

#[test]
fn drive_async_passes_worker_ids_and_combines_in_index_order() {
    let workers = 4;
    for threads in [1, workers] {
        let rt = Arc::new(StorageRuntime::new(threads).unwrap());
        let ctx = ExecContext::new(rt.clone());

        let gates: Vec<Mutex<Option<oneshot::Receiver<()>>>> =
            (0..workers).map(|_| Mutex::new(None)).collect();
        let releases: Vec<Mutex<Option<oneshot::Sender<()>>>> =
            (0..workers).map(|_| Mutex::new(None)).collect();
        // Chain worker 3 -> releases worker 2 -> releases worker 1 -> releases worker 0.
        for w in 0..(workers - 1) {
            let (tx, rx) = oneshot::channel();
            *gates[w].lock().unwrap() = Some(rx);
            *releases[w + 1].lock().unwrap() = Some(tx);
        }

        let source = ReverseOrderSource { gates, releases };
        let out = rt
            .handle()
            .block_on(drive_async::<_, PhysicalOperator, _>(
                source,
                Vec::new(),
                CollectSink,
                &[],
                &ctx,
                workers,
            ))
            .unwrap();

        assert_eq!(collect_values(&out), vec![0, 1, 2, 3]);
    }
}

#[test]
fn drive_async_forwards_exec_context_and_worker_count_and_propagates_sink_init_error() {
    type RecordedCtx = (Option<usize>, Option<PathBuf>, bool, usize);

    struct RecordingSource(Arc<Mutex<Option<RecordedCtx>>>);
    impl Source for RecordingSource {
        type Global = ();
        type Local = ();
        async fn init_global(
            &self,
            _slots: &[SlotValue],
            ctx: &ExecContext,
            worker_count: usize,
        ) -> EngineResult<()> {
            *self.0.lock().unwrap() = Some((
                ctx.memory_limit,
                ctx.spill_dir.clone(),
                ctx.enable_runtime_filters,
                worker_count,
            ));
            Ok(())
        }
        fn init_local(&self, _global: &(), _worker_id: usize) {}
        async fn next(&self, _global: &(), _local: &mut ()) -> EngineResult<Option<RecordBatch>> {
            Ok(None)
        }
    }

    struct RecordingOp(Arc<Mutex<Option<RecordedCtx>>>);
    impl Operator for RecordingOp {
        type Global = ();
        type Local = ();
        fn init_global(
            &self,
            _slots: &[SlotValue],
            ctx: &ExecContext,
            worker_count: usize,
        ) -> EngineResult<()> {
            *self.0.lock().unwrap() = Some((
                ctx.memory_limit,
                ctx.spill_dir.clone(),
                ctx.enable_runtime_filters,
                worker_count,
            ));
            Ok(())
        }
        fn init_local(&self, _global: &()) {}
        async fn execute(
            &self,
            _g: &(),
            _l: &mut (),
            input: &RecordBatch,
        ) -> EngineResult<OperatorResult> {
            Ok(OperatorResult::NeedMoreInput(Some(input.clone())))
        }
    }

    struct ContextSink {
        init_seen: Arc<Mutex<Option<RecordedCtx>>>,
        finalize_seen: Arc<Mutex<Option<RecordedCtx>>>,
        fail_init: bool,
    }
    impl Sink for ContextSink {
        type Global = ();
        type Local = ();
        type Output = ();
        fn init_global(&self, ctx: &ExecContext, worker_count: usize) -> EngineResult<()> {
            if self.fail_init {
                return Err(EngineError::Execution("sink init boom".to_string()));
            }
            *self.init_seen.lock().unwrap() = Some((
                ctx.memory_limit,
                ctx.spill_dir.clone(),
                ctx.enable_runtime_filters,
                worker_count,
            ));
            Ok(())
        }
        fn init_local(&self, _global: &()) {}
        async fn sink(
            &self,
            _g: &(),
            _l: &mut (),
            _input: RecordBatch,
        ) -> EngineResult<SinkResult> {
            Ok(SinkResult::NeedMoreInput)
        }
        fn combine(&self, _g: &mut (), _l: ()) -> EngineResult<()> {
            Ok(())
        }
        async fn finalize(
            &self,
            _g: (),
            ctx: &ExecContext,
            worker_count: usize,
        ) -> EngineResult<()> {
            *self.finalize_seen.lock().unwrap() = Some((
                ctx.memory_limit,
                ctx.spill_dir.clone(),
                ctx.enable_runtime_filters,
                worker_count,
            ));
            Ok(())
        }
    }

    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let ctx = ExecContext {
        runtime: rt.clone(),
        memory_limit: Some(4 * 1024 * 1024),
        spill_dir: Some(PathBuf::from("/tmp/hearth-test-spill")),
        enable_runtime_filters: false,
    };
    let expected = Some((
        Some(4 * 1024 * 1024),
        Some(PathBuf::from("/tmp/hearth-test-spill")),
        false,
        3,
    ));

    let src_seen = Arc::new(Mutex::new(None));
    let op_seen = Arc::new(Mutex::new(None));
    let init_seen = Arc::new(Mutex::new(None));
    let fin_seen = Arc::new(Mutex::new(None));
    rt.handle()
        .block_on(drive_async(
            RecordingSource(src_seen.clone()),
            vec![RecordingOp(op_seen.clone())],
            ContextSink {
                init_seen: init_seen.clone(),
                finalize_seen: fin_seen.clone(),
                fail_init: false,
            },
            &[],
            &ctx,
            3,
        ))
        .unwrap();

    assert_eq!(*src_seen.lock().unwrap(), expected);
    assert_eq!(*op_seen.lock().unwrap(), expected);
    assert_eq!(*init_seen.lock().unwrap(), expected);
    assert_eq!(*fin_seen.lock().unwrap(), expected);

    let skipped_src = Arc::new(Mutex::new(None));
    let err = rt
        .handle()
        .block_on(drive_async::<_, RecordingOp, _>(
            RecordingSource(skipped_src.clone()),
            Vec::new(),
            ContextSink {
                init_seen: Arc::new(Mutex::new(None)),
                finalize_seen: Arc::new(Mutex::new(None)),
                fail_init: true,
            },
            &[],
            &ctx,
            2,
        ))
        .unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg == "sink init boom"));
    assert_eq!(*skipped_src.lock().unwrap(), None);
}
