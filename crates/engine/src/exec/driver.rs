use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow::record_batch::RecordBatch;
use tokio::task::JoinSet;

use crate::QueryResult;
use crate::error::{EngineError, EngineResult};
use crate::exec::{
    EmptySource, ExecContext, FlushResult, Operator, OperatorResult, PhysicalOperator,
    PhysicalSink, PhysicalSource, Pipeline, Sink, SinkResult, SlotId, SlotValue, Source,
};
use crate::physical::PhysicalPlan;

pub async fn execute_async(
    plan: PhysicalPlan,
    ctx: &ExecContext,
    threads: usize,
) -> EngineResult<QueryResult> {
    assert!(threads > 0, "number of threads must be greater than zero");
    let Some(last) = plan.pipelines.last() else {
        return Err(EngineError::Execution(
            "physical plan has no pipelines".to_string(),
        ));
    };
    if !matches!(last.sink, PhysicalSink::Collect(_)) {
        return Err(EngineError::Execution(
            "final pipeline must end in CollectSink".to_string(),
        ));
    }

    let mut worker_counts = Vec::with_capacity(plan.pipelines.len());
    for (idx, pipeline) in plan.pipelines.iter().enumerate() {
        for slot in pipeline.read_slots() {
            if slot.0 >= idx {
                return Err(EngineError::Execution(format!(
                    "pipeline {} reads slot {slot} before it has been produced",
                    SlotId(idx),
                )));
            }
        }
        let workers = if pipeline.is_parallelizable(&plan.pipelines[..idx]) {
            threads
        } else {
            1
        };
        worker_counts.push(workers);
    }

    let mut completed = Vec::with_capacity(plan.pipelines.len() - 1);
    let mut iter = plan.pipelines.into_iter().zip(worker_counts);
    let (last_pipeline, last_workers) = iter.next_back().expect("validated non-empty above");
    for (pipeline, worker_count) in iter {
        completed.push(run_async(pipeline, &completed, ctx, worker_count).await?);
    }
    let batches = run_async(last_pipeline, &completed, ctx, last_workers)
        .await?
        .into_batches()?;
    Ok(QueryResult {
        schema: plan.schema,
        batches,
    })
}

pub(super) async fn run_async(
    pipeline: Pipeline,
    slots: &[SlotValue],
    ctx: &ExecContext,
    worker_count: usize,
) -> EngineResult<SlotValue> {
    let ops = pipeline.operators;
    match pipeline.source {
        PhysicalSource::Scan(source) => {
            run_sink_async(source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::OrderedScan(source) => {
            run_sink_async(source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::StreamingAsof(source) => {
            run_sink_async(*source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::Empty => {
            run_sink_async(EmptySource, ops, pipeline.sink, slots, ctx, worker_count).await
        }
        PhysicalSource::Slot(source) => {
            run_sink_async(source, ops, pipeline.sink, slots, ctx, worker_count).await
        }
    }
}

async fn run_sink_async<S: Source>(
    source: S,
    ops: Vec<PhysicalOperator>,
    sink: PhysicalSink,
    slots: &[SlotValue],
    ctx: &ExecContext,
    worker_count: usize,
) -> EngineResult<SlotValue> {
    match sink {
        PhysicalSink::Collect(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::Aggregate(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::StreamingAggregate(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::Sort(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::TopN(sink) => Ok(SlotValue::Batches(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::AsofBuild(sink) => Ok(SlotValue::AsofIndex(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
        PhysicalSink::HashBuild(sink) => Ok(SlotValue::HashBuild(
            drive_async(source, ops, sink, slots, ctx, worker_count).await?,
        )),
    }
}

#[derive(Default)]
struct CancelProgress {
    source: bool,
    ops: usize,
}

struct StageWatermark {
    op_count: usize,
    stopped_ops: AtomicUsize,
    sink_stopped: AtomicBool,
    cancelled: Mutex<CancelProgress>,
}

impl StageWatermark {
    fn new(op_count: usize) -> Self {
        Self {
            op_count,
            stopped_ops: AtomicUsize::new(0),
            sink_stopped: AtomicBool::new(false),
            cancelled: Mutex::new(CancelProgress::default()),
        }
    }

    fn is_source_stopped(&self) -> bool {
        self.sink_stopped.load(Ordering::Acquire) || self.stopped_ops.load(Ordering::Acquire) > 0
    }

    fn is_operator_stopped(&self, op_idx: usize) -> bool {
        op_idx < self.stopped_ops.load(Ordering::Acquire)
    }

    fn is_sink_stopped(&self) -> bool {
        self.sink_stopped.load(Ordering::Acquire)
    }

    fn next_live_operator(&self, from_op: usize) -> Option<usize> {
        let next = from_op.max(self.stopped_ops.load(Ordering::Acquire));
        (next < self.op_count).then_some(next)
    }

    fn stop_through_op(
        &self,
        op_idx: usize,
        cancel_source: impl FnOnce(),
        mut cancel_op: impl FnMut(usize),
    ) {
        let target = (op_idx + 1).min(self.op_count);
        self.stopped_ops.fetch_max(target, Ordering::AcqRel);
        self.cancel_prefix(target, cancel_source, &mut cancel_op);
    }

    fn stop_all(&self, cancel_source: impl FnOnce(), mut cancel_op: impl FnMut(usize)) {
        self.stopped_ops.fetch_max(self.op_count, Ordering::AcqRel);
        self.sink_stopped.store(true, Ordering::Release);
        self.cancel_prefix(self.op_count, cancel_source, &mut cancel_op);
    }

    fn cancel_prefix(
        &self,
        op_end: usize,
        cancel_source: impl FnOnce(),
        cancel_op: &mut impl FnMut(usize),
    ) {
        let mut state = self.cancelled.lock().unwrap_or_else(|e| e.into_inner());
        if !state.source {
            state.source = true;
            cancel_source();
        }
        while state.ops < op_end {
            let op_idx = state.ops;
            state.ops += 1;
            cancel_op(op_idx);
        }
    }
}

struct SharedPipeline<S: Source, O: Operator, K: Sink> {
    source: S,
    source_global: S::Global,
    operators: Vec<O>,
    op_globals: Vec<O::Global>,
    sink: K,
    sink_global: K::Global,
    stages: StageWatermark,
}

impl<S: Source, O: Operator, K: Sink> SharedPipeline<S, O, K> {
    fn stop_through_op(&self, op_idx: usize) {
        self.stages.stop_through_op(
            op_idx,
            || self.source.cancel(&self.source_global),
            |idx| self.operators[idx].cancel(&self.op_globals[idx]),
        );
    }

    fn stop_all(&self) {
        self.stages.stop_all(
            || self.source.cancel(&self.source_global),
            |idx| self.operators[idx].cancel(&self.op_globals[idx]),
        );
    }
}

struct WorkerGroup<'a, S: Source, O: Operator, K: Sink> {
    shared: &'a SharedPipeline<S, O, K>,
    join_set: JoinSet<EngineResult<(usize, K::Local)>>,
    aborted: bool,
}

impl<S: Source, O: Operator, K: Sink> WorkerGroup<'_, S, O, K> {
    fn abort(&mut self) {
        if !self.aborted {
            self.aborted = true;
            self.shared.stop_all();
            self.join_set.abort_all();
        }
    }
}

impl<S: Source, O: Operator, K: Sink> Drop for WorkerGroup<'_, S, O, K> {
    fn drop(&mut self) {
        if !self.join_set.is_empty() {
            self.abort();
        }
    }
}

enum WorkerOutcome<L> {
    Ok(Vec<Option<L>>),
    Err(EngineError),
    Panic(Box<dyn Any + Send>),
}

pub async fn drive_async<S: Source, O: Operator, K: Sink>(
    source: S,
    operators: Vec<O>,
    sink: K,
    slots: &[SlotValue],
    ctx: &ExecContext,
    worker_count: usize,
) -> EngineResult<K::Output> {
    assert!(worker_count > 0, "worker_count must be greater than zero");
    let op_globals: Vec<O::Global> = operators
        .iter()
        .map(|op| op.init_global(slots, ctx, worker_count))
        .collect::<EngineResult<_>>()?;
    let sink_global = sink.init_global(ctx, worker_count)?;
    let source_global = source.init_global(slots, ctx, worker_count).await?;
    let stages = StageWatermark::new(operators.len());
    let shared = Arc::new(SharedPipeline {
        source,
        source_global,
        operators,
        op_globals,
        sink,
        sink_global,
        stages,
    });

    let outcome = {
        let mut group = WorkerGroup {
            shared: &shared,
            join_set: JoinSet::new(),
            aborted: false,
        };
        for worker_id in 0..worker_count {
            let shared = shared.clone();
            group.join_set.spawn_on(
                async move {
                    let local = PipelineWorker::new(&shared, worker_id).run().await?;
                    Ok((worker_id, local))
                },
                ctx.runtime.handle(),
            );
        }

        let mut locals = Vec::with_capacity(worker_count);
        locals.resize_with(worker_count, || None);
        let mut outcome = WorkerOutcome::Ok(locals);
        while let Some(joined) = group.join_set.join_next().await {
            match joined {
                Ok(Ok((worker_id, local))) => {
                    if let WorkerOutcome::Ok(locals) = &mut outcome {
                        assert!(
                            locals[worker_id].replace(local).is_none(),
                            "duplicate completion for worker {worker_id}"
                        );
                    }
                }
                Ok(Err(err)) => {
                    group.abort();
                    if matches!(outcome, WorkerOutcome::Ok(_)) {
                        outcome = WorkerOutcome::Err(err);
                    }
                }
                Err(join_err) => {
                    group.abort();
                    if join_err.is_panic() {
                        if !matches!(outcome, WorkerOutcome::Panic(_)) {
                            outcome = WorkerOutcome::Panic(join_err.into_panic());
                        }
                    } else if matches!(outcome, WorkerOutcome::Ok(_)) {
                        outcome = WorkerOutcome::Err(EngineError::Execution(format!(
                            "worker task failed: {join_err}"
                        )));
                    }
                }
            }
        }
        outcome
    };

    let locals = match outcome {
        WorkerOutcome::Ok(locals) => locals,
        WorkerOutcome::Err(err) => return Err(err),
        WorkerOutcome::Panic(panic) => std::panic::resume_unwind(panic),
    };

    let SharedPipeline {
        sink,
        mut sink_global,
        ..
    } = Arc::into_inner(shared).expect("all worker tasks finished");

    let finalize_ctx = ctx.clone();
    let mut finalize = JoinSet::new();
    finalize.spawn_on(
        async move {
            for local in locals {
                let local = local.expect("every spawned worker completed");
                sink.combine(&mut sink_global, local)?;
            }
            sink.finalize(sink_global, &finalize_ctx, worker_count)
                .await
        },
        ctx.runtime.handle(),
    );
    match finalize
        .join_next()
        .await
        .expect("finalize task was spawned")
    {
        Ok(result) => result,
        Err(join_err) if join_err.is_panic() => std::panic::resume_unwind(join_err.into_panic()),
        Err(join_err) => Err(EngineError::Execution(format!(
            "finalize task failed: {join_err}"
        ))),
    }
}

struct PipelineWorker<'a, S: Source, O: Operator, K: Sink> {
    shared: &'a SharedPipeline<S, O, K>,
    source_local: S::Local,
    op_locals: Vec<O::Local>,
    sink_local: K::Local,
    push_stack: Vec<(usize, RecordBatch)>,
}

impl<'a, S: Source, O: Operator, K: Sink> PipelineWorker<'a, S, O, K> {
    fn new(shared: &'a SharedPipeline<S, O, K>, worker_id: usize) -> Self {
        let source_local = shared.source.init_local(&shared.source_global, worker_id);
        let op_locals = shared
            .operators
            .iter()
            .zip(&shared.op_globals)
            .map(|(op, g)| op.init_local(g))
            .collect();
        let sink_local = shared.sink.init_local(&shared.sink_global);
        let push_stack = Vec::with_capacity(shared.operators.len() + 1);
        Self {
            shared,
            source_local,
            op_locals,
            sink_local,
            push_stack,
        }
    }

    async fn run(mut self) -> EngineResult<K::Local> {
        let outcome = self.drain().await;
        if outcome.is_err() {
            self.shared.stop_all();
        }
        outcome.map(|()| self.sink_local)
    }

    async fn drain(&mut self) -> EngineResult<()> {
        while !self.shared.stages.is_source_stopped() {
            let Some(batch) = self
                .shared
                .source
                .next(&self.shared.source_global, &mut self.source_local)
                .await?
            else {
                break;
            };
            if self.shared.stages.is_source_stopped() {
                break;
            }
            self.push_from(0, batch).await?;
            tokio::task::consume_budget().await;
        }
        self.flush_operators().await
    }

    async fn flush_operators(&mut self) -> EngineResult<()> {
        let mut op_idx = 0;
        while let Some(idx) = self.shared.stages.next_live_operator(op_idx) {
            op_idx = idx;
            let (out, more) = match self.shared.operators[op_idx]
                .flush(&self.shared.op_globals[op_idx], &mut self.op_locals[op_idx])
                .await?
            {
                FlushResult::Done(out) => (out, false),
                FlushResult::HaveMoreOutput(out) => (Some(out), true),
                FlushResult::Finished(out) => {
                    self.shared.stop_through_op(op_idx);
                    (out, false)
                }
            };
            if let Some(batch) = out {
                self.push_from(op_idx + 1, batch).await?;
            }
            if more && !self.shared.stages.is_operator_stopped(op_idx) {
                tokio::task::consume_budget().await;
            } else {
                op_idx += 1;
            }
        }
        Ok(())
    }

    async fn push_from(&mut self, start_idx: usize, batch: RecordBatch) -> EngineResult<()> {
        self.push_stack.clear();
        self.push_stack.push((start_idx, batch));

        while let Some((op_idx, batch)) = self.push_stack.pop() {
            if op_idx == self.shared.operators.len() {
                if self.shared.stages.is_sink_stopped() {
                    continue;
                }
                if matches!(
                    self.shared
                        .sink
                        .sink(&self.shared.sink_global, &mut self.sink_local, batch)
                        .await?,
                    SinkResult::Finished
                ) {
                    self.shared.stop_all();
                    self.push_stack.clear();
                    return Ok(());
                }
                continue;
            }
            if self.shared.stages.is_operator_stopped(op_idx) {
                continue;
            }

            match self.shared.operators[op_idx]
                .execute(
                    &self.shared.op_globals[op_idx],
                    &mut self.op_locals[op_idx],
                    &batch,
                )
                .await?
            {
                OperatorResult::NeedMoreInput(None) => {}
                OperatorResult::NeedMoreInput(Some(out)) => {
                    self.push_stack.push((op_idx + 1, out));
                }
                OperatorResult::HaveMoreOutput(out) => {
                    self.push_stack.push((op_idx, batch));
                    self.push_stack.push((op_idx + 1, out));
                    tokio::task::consume_budget().await;
                }
                OperatorResult::Finished(opt_out) => {
                    self.shared.stop_through_op(op_idx);
                    self.push_stack.clear();
                    if let Some(out) = opt_out {
                        self.push_stack.push((op_idx + 1, out));
                    }
                }
            }
        }
        Ok(())
    }
}
