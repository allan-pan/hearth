use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use tokio::sync::watch;

use super::*;

struct VecSource {
    batches: Vec<RecordBatch>,
    cursor: AtomicUsize,
}

impl VecSource {
    fn new(batches: Vec<RecordBatch>) -> Self {
        Self {
            batches,
            cursor: AtomicUsize::new(0),
        }
    }
}

impl Source for VecSource {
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
        let idx = self.cursor.fetch_add(1, Ordering::Relaxed);
        Ok(self.batches.get(idx).cloned())
    }
}

enum FlushOp {
    BufferChunks { chunk_size: usize, add: i64 },
    FlushFinished(i64),
    Limit(LimitOp),
}

enum FlushOpGlobal {
    Stateless,
    Limit(limit::LimitGlobal),
}

impl Operator for FlushOp {
    type Global = FlushOpGlobal;
    type Local = Vec<i64>;

    fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(match self {
            Self::Limit(op) => FlushOpGlobal::Limit(op.init_global()),
            Self::BufferChunks { .. } | Self::FlushFinished(_) => FlushOpGlobal::Stateless,
        })
    }

    fn init_local(&self, _global: &Self::Global) -> Vec<i64> {
        Vec::new()
    }

    async fn execute(
        &self,
        global: &Self::Global,
        buf: &mut Vec<i64>,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        match (self, global) {
            (Self::Limit(_), FlushOpGlobal::Limit(state)) => Ok(state.execute(input)),
            (Self::BufferChunks { add, .. }, FlushOpGlobal::Stateless) => {
                buf.extend(
                    collect_values(std::slice::from_ref(input))
                        .into_iter()
                        .map(|v| v + *add),
                );
                Ok(OperatorResult::NeedMoreInput(None))
            }
            (Self::FlushFinished(_), FlushOpGlobal::Stateless) => {
                buf.extend(collect_values(std::slice::from_ref(input)));
                Ok(OperatorResult::NeedMoreInput(None))
            }
            _ => unreachable!(),
        }
    }

    async fn flush(&self, _global: &Self::Global, buf: &mut Vec<i64>) -> EngineResult<FlushResult> {
        match self {
            Self::Limit(_) => Ok(FlushResult::Done(None)),
            Self::BufferChunks { chunk_size, .. } => {
                if buf.is_empty() {
                    return Ok(FlushResult::Done(None));
                }
                let take = (*chunk_size).min(buf.len());
                let chunk: Vec<i64> = buf.drain(..take).collect();
                let batch = int_batch(&chunk);
                if buf.is_empty() {
                    Ok(FlushResult::Done(Some(batch)))
                } else {
                    Ok(FlushResult::HaveMoreOutput(batch))
                }
            }
            Self::FlushFinished(tag) => {
                if buf.is_empty() {
                    return Ok(FlushResult::Finished(None));
                }
                buf.push(*tag);
                let out = int_batch(buf);
                buf.clear();
                Ok(FlushResult::Finished(Some(out)))
            }
        }
    }
}

fn run_single_flush(ops: Vec<FlushOp>) -> Vec<RecordBatch> {
    let ctx = test_context();
    let source = VecSource::new(vec![int_batch(&[1, 2, 3]), int_batch(&[4])]);
    ctx.runtime
        .handle()
        .block_on(drive_async(source, ops, CollectSink, &[], &ctx, 1))
        .unwrap()
}

#[test]
fn flush_drains_chained_multi_batch_operators_in_order() {
    let out = run_single_flush(vec![
        FlushOp::BufferChunks {
            chunk_size: 2,
            add: 10,
        },
        FlushOp::BufferChunks {
            chunk_size: 3,
            add: 100,
        },
    ]);
    assert_eq!(out.len(), 2);
    assert_eq!(collect_values(&out), vec![111, 112, 113, 114]);
}

#[test]
fn upstream_limit_and_flush_finished_still_flush_downstream_operators() {
    let limit_then_flush = run_single_flush(vec![
        FlushOp::Limit(LimitOp {
            skip: 0,
            fetch: Some(2),
        }),
        FlushOp::BufferChunks {
            chunk_size: 10,
            add: 100,
        },
    ]);
    assert_eq!(collect_values(&limit_then_flush), vec![101, 102]);

    let finish_then_flush = run_single_flush(vec![
        FlushOp::FlushFinished(99),
        FlushOp::BufferChunks {
            chunk_size: 10,
            add: 1,
        },
    ]);
    assert_eq!(collect_values(&finish_then_flush), vec![2, 3, 4, 5, 100]);
}

#[test]
fn downstream_limit_stops_upstream_multi_batch_flush() {
    let out = run_single_flush(vec![
        FlushOp::BufferChunks {
            chunk_size: 1,
            add: 10,
        },
        FlushOp::Limit(LimitOp {
            skip: 0,
            fetch: Some(2),
        }),
    ]);
    assert_eq!(collect_values(&out), vec![11, 12]);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BarrierOutcome {
    Waiting,
    Released,
    Cancelled,
}

struct BarrierState {
    expected: usize,
    arrived_tx: watch::Sender<usize>,
    outcome_tx: watch::Sender<BarrierOutcome>,
    cancel_calls: Arc<AtomicUsize>,
    emit_chunks: usize,
    fail_on_worker: Option<usize>,
    worker_seq: AtomicUsize,
}

enum BarrierPipelineOp {
    FlushBarrier {
        arrived_tx: watch::Sender<usize>,
        cancel_calls: Arc<AtomicUsize>,
        emit_chunks: usize,
        fail_on_worker: Option<usize>,
    },
    Limit(LimitOp),
}

enum BarrierOpGlobal {
    Barrier(BarrierState),
    Limit(limit::LimitGlobal),
}

struct BarrierLocal {
    entered: bool,
    emitted: usize,
}

impl Operator for BarrierPipelineOp {
    type Global = BarrierOpGlobal;
    type Local = BarrierLocal;

    fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(match self {
            Self::FlushBarrier {
                arrived_tx,
                cancel_calls,
                emit_chunks,
                fail_on_worker,
            } => {
                let (outcome_tx, _) = watch::channel(BarrierOutcome::Waiting);
                BarrierOpGlobal::Barrier(BarrierState {
                    expected: worker_count,
                    arrived_tx: arrived_tx.clone(),
                    outcome_tx,
                    cancel_calls: cancel_calls.clone(),
                    emit_chunks: *emit_chunks,
                    fail_on_worker: *fail_on_worker,
                    worker_seq: AtomicUsize::new(0),
                })
            }
            Self::Limit(op) => BarrierOpGlobal::Limit(op.init_global()),
        })
    }

    fn init_local(&self, _global: &Self::Global) -> BarrierLocal {
        BarrierLocal {
            entered: false,
            emitted: 0,
        }
    }

    async fn execute(
        &self,
        global: &Self::Global,
        _local: &mut BarrierLocal,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        match (self, global) {
            (Self::FlushBarrier { .. }, BarrierOpGlobal::Barrier(_)) => {
                Ok(OperatorResult::NeedMoreInput(Some(input.clone())))
            }
            (Self::Limit(_), BarrierOpGlobal::Limit(state)) => Ok(state.execute(input)),
            _ => unreachable!(),
        }
    }

    async fn flush(
        &self,
        global: &Self::Global,
        local: &mut BarrierLocal,
    ) -> EngineResult<FlushResult> {
        let BarrierOpGlobal::Barrier(state) = global else {
            return Ok(FlushResult::Done(None));
        };
        if !local.entered {
            local.entered = true;
            let seq = state.worker_seq.fetch_add(1, Ordering::Relaxed);
            if state.fail_on_worker == Some(seq) {
                return Err(EngineError::Execution("flush boom".to_string()));
            }
            let mut rx = state.outcome_tx.subscribe();
            let mut reached = false;
            state.arrived_tx.send_modify(|n| {
                *n += 1;
                reached = *n == state.expected;
            });
            if reached {
                state.outcome_tx.send_if_modified(|cur| {
                    if *cur == BarrierOutcome::Waiting {
                        *cur = BarrierOutcome::Released;
                        true
                    } else {
                        false
                    }
                });
            }
            let outcome = *rx
                .wait_for(|v| *v != BarrierOutcome::Waiting)
                .await
                .expect("outcome sender lives in global state");
            if outcome == BarrierOutcome::Cancelled {
                return Ok(FlushResult::Done(None));
            }
        }
        if local.emitted >= state.emit_chunks {
            return Ok(FlushResult::Done(None));
        }
        local.emitted += 1;
        let out = int_batch(&[local.emitted as i64]);
        if local.emitted < state.emit_chunks {
            Ok(FlushResult::HaveMoreOutput(out))
        } else {
            Ok(FlushResult::Done(Some(out)))
        }
    }

    fn cancel(&self, global: &Self::Global) {
        if let BarrierOpGlobal::Barrier(state) = global {
            state.cancel_calls.fetch_add(1, Ordering::SeqCst);
            state.outcome_tx.send_replace(BarrierOutcome::Cancelled);
        }
    }
}

struct GatedWorker0Source {
    wait_arrived: usize,
    arrived_rx: watch::Receiver<usize>,
    fail_worker0: bool,
    emit_worker0: bool,
}

impl Source for GatedWorker0Source {
    type Global = ();
    type Local = (usize, bool, watch::Receiver<usize>);

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }

    fn init_local(&self, _global: &(), worker_id: usize) -> Self::Local {
        (worker_id, false, self.arrived_rx.clone())
    }

    async fn next(
        &self,
        _global: &(),
        (worker_id, done, rx): &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        if *worker_id != 0 || *done {
            return Ok(None);
        }
        *done = true;
        let _ = rx.wait_for(|&n| n >= self.wait_arrived).await;
        if self.fail_worker0 {
            Err(EngineError::Execution("worker0 boom".to_string()))
        } else if self.emit_worker0 {
            Ok(Some(int_batch(&[7])))
        } else {
            Ok(None)
        }
    }
}

struct EarlyStopSink(usize);

impl Sink for EarlyStopSink {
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
        if local.len() >= self.0 {
            Ok(SinkResult::Finished)
        } else {
            Ok(SinkResult::NeedMoreInput)
        }
    }
    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        global.extend(local);
        Ok(())
    }
    async fn finalize(
        &self,
        global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
        Ok(global)
    }
}

#[test]
fn flush_barrier_releases_across_all_workers_without_cancellation() {
    let rt = Arc::new(StorageRuntime::new(3).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let (arrived_tx, arrived_rx) = watch::channel(0usize);
    let cancel_calls = Arc::new(AtomicUsize::new(0));
    let out = rt
        .handle()
        .block_on(drive_async(
            GatedWorker0Source {
                wait_arrived: 2,
                arrived_rx,
                fail_worker0: false,
                emit_worker0: false,
            },
            vec![BarrierPipelineOp::FlushBarrier {
                arrived_tx,
                cancel_calls: cancel_calls.clone(),
                emit_chunks: 2,
                fail_on_worker: None,
            }],
            CollectSink,
            &[],
            &ctx,
            3,
        ))
        .unwrap();
    let mut vals = collect_values(&out);
    vals.sort();
    assert_eq!(vals, vec![1, 1, 1, 2, 2, 2]);
    assert_eq!(cancel_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn early_limit_during_execute_or_flush_cancels_upstream_barrier() {
    let rt = Arc::new(StorageRuntime::new(3).unwrap());
    let ctx = ExecContext::new(rt.clone());

    let (arrived_tx, arrived_rx) = watch::channel(0usize);
    let cancel_calls = Arc::new(AtomicUsize::new(0));
    let out = rt
        .handle()
        .block_on(drive_async(
            GatedWorker0Source {
                wait_arrived: 2,
                arrived_rx,
                fail_worker0: false,
                emit_worker0: true,
            },
            vec![
                BarrierPipelineOp::FlushBarrier {
                    arrived_tx,
                    cancel_calls: cancel_calls.clone(),
                    emit_chunks: 2,
                    fail_on_worker: None,
                },
                BarrierPipelineOp::Limit(LimitOp {
                    skip: 0,
                    fetch: Some(1),
                }),
            ],
            CollectSink,
            &[],
            &ctx,
            3,
        ))
        .unwrap();
    assert_eq!(collect_values(&out), vec![7]);
    assert_eq!(cancel_calls.load(Ordering::SeqCst), 1);

    let (arrived_tx, arrived_rx) = watch::channel(0usize);
    let cancel_calls = Arc::new(AtomicUsize::new(0));
    let out = rt
        .handle()
        .block_on(drive_async(
            GatedWorker0Source {
                wait_arrived: 2,
                arrived_rx,
                fail_worker0: false,
                emit_worker0: false,
            },
            vec![
                BarrierPipelineOp::FlushBarrier {
                    arrived_tx,
                    cancel_calls: cancel_calls.clone(),
                    emit_chunks: 5,
                    fail_on_worker: None,
                },
                BarrierPipelineOp::Limit(LimitOp {
                    skip: 0,
                    fetch: Some(2),
                }),
            ],
            CollectSink,
            &[],
            &ctx,
            3,
        ))
        .unwrap();
    assert_eq!(collect_values(&out).len(), 2);
    assert_eq!(cancel_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn source_error_flush_error_and_drop_cancel_parked_flush_barriers() {
    let rt = Arc::new(StorageRuntime::new(3).unwrap());
    let ctx = ExecContext::new(rt.clone());

    let (arrived_tx, arrived_rx) = watch::channel(0usize);
    let err_cancels = Arc::new(AtomicUsize::new(0));
    let err = rt
        .handle()
        .block_on(drive_async(
            GatedWorker0Source {
                wait_arrived: 2,
                arrived_rx,
                fail_worker0: true,
                emit_worker0: false,
            },
            vec![BarrierPipelineOp::FlushBarrier {
                arrived_tx,
                cancel_calls: err_cancels.clone(),
                emit_chunks: 0,
                fail_on_worker: None,
            }],
            CollectSink,
            &[],
            &ctx,
            3,
        ))
        .unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg == "worker0 boom"));
    assert_eq!(err_cancels.load(Ordering::SeqCst), 1);

    let (arrived_tx, arrived_rx) = watch::channel(0usize);
    let flush_err_cancels = Arc::new(AtomicUsize::new(0));
    let err = rt
        .handle()
        .block_on(drive_async(
            GatedWorker0Source {
                wait_arrived: 2,
                arrived_rx,
                fail_worker0: false,
                emit_worker0: false,
            },
            vec![BarrierPipelineOp::FlushBarrier {
                arrived_tx,
                cancel_calls: flush_err_cancels.clone(),
                emit_chunks: 0,
                fail_on_worker: Some(2),
            }],
            CollectSink,
            &[],
            &ctx,
            3,
        ))
        .unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg == "flush boom"));
    assert_eq!(flush_err_cancels.load(Ordering::SeqCst), 1);

    let (arrived_tx, mut arrived_rx_wait) = watch::channel(0usize);
    let drop_cancels = Arc::new(AtomicUsize::new(0));
    let ctx_task = ctx.clone();
    let drop_cancels_task = drop_cancels.clone();
    let arrived_rx_src = arrived_rx_wait.clone();
    rt.handle().block_on(async move {
        let mut task = tokio::spawn(async move {
            let _ = drive_async(
                GatedWorker0Source {
                    wait_arrived: 3,
                    arrived_rx: arrived_rx_src,
                    fail_worker0: false,
                    emit_worker0: false,
                },
                vec![BarrierPipelineOp::FlushBarrier {
                    arrived_tx,
                    cancel_calls: drop_cancels_task,
                    emit_chunks: 0,
                    fail_on_worker: None,
                }],
                CollectSink,
                &[],
                &ctx_task,
                3,
            )
            .await;
        });
        arrived_rx_wait.wait_for(|&n| n >= 2).await.unwrap();
        task.abort();
        let _ = (&mut task).await;
    });
    assert_eq!(drop_cancels.load(Ordering::SeqCst), 1);
}

#[test]
fn stage_scoped_limit_leaves_downstream_barrier_live_and_sink_finish_cancels_all() {
    let rt = Arc::new(StorageRuntime::new(3).unwrap());
    let ctx = ExecContext::new(rt.clone());

    let (down_tx, _) = watch::channel(0usize);
    let down_cancels = Arc::new(AtomicUsize::new(0));
    let out = rt
        .handle()
        .block_on(drive_async(
            VecSource::new(vec![int_batch(&[10]), int_batch(&[20]), int_batch(&[30])]),
            vec![
                BarrierPipelineOp::Limit(LimitOp {
                    skip: 0,
                    fetch: Some(1),
                }),
                BarrierPipelineOp::FlushBarrier {
                    arrived_tx: down_tx,
                    cancel_calls: down_cancels.clone(),
                    emit_chunks: 1,
                    fail_on_worker: None,
                },
            ],
            CollectSink,
            &[],
            &ctx,
            3,
        ))
        .unwrap();
    let vals = collect_values(&out);
    assert_eq!(vals.len(), 4);
    assert_eq!(down_cancels.load(Ordering::SeqCst), 0);

    let (up_tx, up_rx) = watch::channel(0usize);
    let (mid_down_tx, _) = watch::channel(0usize);
    let up_cancels = Arc::new(AtomicUsize::new(0));
    let mid_down_cancels = Arc::new(AtomicUsize::new(0));
    let out = rt
        .handle()
        .block_on(drive_async(
            GatedWorker0Source {
                wait_arrived: 2,
                arrived_rx: up_rx,
                fail_worker0: false,
                emit_worker0: true,
            },
            vec![
                BarrierPipelineOp::FlushBarrier {
                    arrived_tx: up_tx,
                    cancel_calls: up_cancels.clone(),
                    emit_chunks: 5,
                    fail_on_worker: None,
                },
                BarrierPipelineOp::Limit(LimitOp {
                    skip: 0,
                    fetch: Some(1),
                }),
                BarrierPipelineOp::FlushBarrier {
                    arrived_tx: mid_down_tx,
                    cancel_calls: mid_down_cancels.clone(),
                    emit_chunks: 1,
                    fail_on_worker: None,
                },
            ],
            CollectSink,
            &[],
            &ctx,
            3,
        ))
        .unwrap();
    let mut vals = collect_values(&out);
    vals.sort();
    assert_eq!(vals, vec![1, 1, 1, 7]);
    assert_eq!(up_cancels.load(Ordering::SeqCst), 1);
    assert_eq!(mid_down_cancels.load(Ordering::SeqCst), 0);

    let (sink_up_tx, sink_up_rx) = watch::channel(0usize);
    let sink_up_cancels = Arc::new(AtomicUsize::new(0));
    let out = rt
        .handle()
        .block_on(drive_async(
            GatedWorker0Source {
                wait_arrived: 2,
                arrived_rx: sink_up_rx,
                fail_worker0: false,
                emit_worker0: true,
            },
            vec![BarrierPipelineOp::FlushBarrier {
                arrived_tx: sink_up_tx,
                cancel_calls: sink_up_cancels.clone(),
                emit_chunks: 5,
                fail_on_worker: None,
            }],
            EarlyStopSink(1),
            &[],
            &ctx,
            3,
        ))
        .unwrap();
    assert_eq!(collect_values(&out), vec![7]);
    assert_eq!(sink_up_cancels.load(Ordering::SeqCst), 1);
}

#[test]
fn concurrent_flush_finished_does_not_drop_sibling_flush_output() {
    struct SiblingFinishOp;

    struct SiblingGlobal {
        seq: AtomicUsize,
        finished_tx: watch::Sender<bool>,
    }

    impl Operator for SiblingFinishOp {
        type Global = SiblingGlobal;
        type Local = bool;

        fn init_global(
            &self,
            _slots: &[SlotValue],
            _ctx: &ExecContext,
            _worker_count: usize,
        ) -> EngineResult<Self::Global> {
            let (finished_tx, _) = watch::channel(false);
            Ok(SiblingGlobal {
                seq: AtomicUsize::new(0),
                finished_tx,
            })
        }
        fn init_local(&self, _global: &Self::Global) -> bool {
            false
        }
        async fn execute(
            &self,
            _global: &Self::Global,
            _done: &mut bool,
            input: &RecordBatch,
        ) -> EngineResult<OperatorResult> {
            Ok(OperatorResult::NeedMoreInput(Some(input.clone())))
        }
        async fn flush(&self, global: &Self::Global, done: &mut bool) -> EngineResult<FlushResult> {
            if *done {
                return Ok(FlushResult::Done(None));
            }
            *done = true;
            let id = global.seq.fetch_add(1, Ordering::AcqRel);
            if id == 0 {
                let mut rx = global.finished_tx.subscribe();
                let _ = rx.wait_for(|&v| v).await;
                Ok(FlushResult::Done(Some(int_batch(&[100]))))
            } else {
                Ok(FlushResult::Finished(Some(int_batch(&[200]))))
            }
        }
        fn cancel(&self, global: &Self::Global) {
            global.finished_tx.send_replace(true);
        }
    }

    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let out = rt
        .handle()
        .block_on(drive_async(
            VecSource::new(Vec::new()),
            vec![SiblingFinishOp],
            CollectSink,
            &[],
            &ctx,
            2,
        ))
        .unwrap();
    let mut vals = collect_values(&out);
    vals.sort();
    assert_eq!(vals, vec![100, 200]);
}
