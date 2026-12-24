use std::ops::Range;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::array::{Array, StructArray};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use futures::StreamExt;
use futures::future::{Either, select};
use tokio::sync::{Mutex, Notify, OnceCell, mpsc};
use tokio::task::JoinHandle;
use vortex::array::VortexSessionExecute;
use vortex::arrow::ArrowSessionExt;
use vortex::expr::{BoundExpression, Expression};
use vortex::file::VortexFile;
use vortex::session::VortexSession;

use crate::error::{StorageError, StorageResult};
use crate::mem_filter::filter_and_project;
use crate::plan::{PlannedFile, PruningReport, WorkItem, plan_async};
use crate::pushdown::{predicate_expr, projection_expr};
use crate::runtime::StorageRuntime;
use crate::scan::{Predicate, Projection};
use crate::table::Snapshot;

const READ_AHEAD_CAPACITY: usize = 1;

/// Shared lock-free handle for a planned scan.
///
/// Multiple workers call [`ScanHandle::worker`] to obtain independent [`ScanWorker`] cursors that
/// pull disjoint slices of in-memory batches and Vortex file splits.
pub struct ScanHandle {
    shared: Arc<ScanShared>,
    pruning_report: PruningReport,
}

impl ScanHandle {
    pub fn worker(&self) -> ScanWorker {
        ScanWorker {
            shared: self.shared.clone(),
            state: WorkerState::Idle,
        }
    }

    pub fn cancel(&self) {
        self.shared.cancel();
    }

    pub fn pruning_report(&self) -> &PruningReport {
        &self.pruning_report
    }
}

pub(crate) struct PrefetchReader {
    rx: mpsc::Receiver<vortex::array::ArrayRef>,
    task: Option<JoinHandle<StorageResult<()>>>,
}

impl Drop for PrefetchReader {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

impl PrefetchReader {
    pub(crate) fn spawn<F>(
        runtime: &StorageRuntime,
        producer: impl FnOnce(mpsc::Sender<vortex::array::ArrayRef>) -> F,
    ) -> Self
    where
        F: Future<Output = StorageResult<()>> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel(READ_AHEAD_CAPACITY);
        let task = runtime.handle().spawn(producer(tx));
        Self {
            rx,
            task: Some(task),
        }
    }

    async fn next_array(
        &mut self,
        cancel: &CancelToken,
    ) -> Option<StorageResult<vortex::array::ArrayRef>> {
        self.task.as_ref()?;
        let Some(item) = cancel.or_cancel(self.rx.recv()).await else {
            if let Some(task) = self.task.take() {
                task.abort();
            }
            return None;
        };
        match item {
            Some(array) => Some(Ok(array)),
            None => {
                let task = self.task.as_mut()?;
                let Some(joined) = cancel.or_cancel(task).await else {
                    if let Some(task) = self.task.take() {
                        task.abort();
                    }
                    return None;
                };
                self.task = None;
                match joined {
                    Ok(Ok(())) => None,
                    Ok(Err(e)) => Some(Err(e)),
                    Err(join_err) => Some(Err(StorageError::Internal(format!(
                        "vortex reader task failed: {join_err}"
                    )))),
                }
            }
        }
    }

    pub(crate) async fn next_batch(
        &mut self,
        session: &VortexSession,
        schema: &SchemaRef,
        cancel: &CancelToken,
    ) -> Option<StorageResult<RecordBatch>> {
        loop {
            let array = match self.next_array(cancel).await? {
                Ok(array) => array,
                Err(e) => return Some(Err(e)),
            };
            match to_record_batch(session, array, schema) {
                Ok(batch) if batch.num_rows() == 0 => {
                    tokio::task::consume_budget().await;
                }
                res => return Some(res),
            }
        }
    }
}

pub(crate) async fn stream_vortex_ranges(
    file: &VortexFile,
    ranges: &[Range<u64>],
    proj: &BoundExpression,
    filter: Option<&BoundExpression>,
    cancel: &CancelToken,
    tx: &mpsc::Sender<vortex::array::ArrayRef>,
    mut on_chunk: impl FnMut(),
) -> StorageResult<()> {
    for range in ranges {
        if cancel.stopped() {
            return Ok(());
        }
        let mut builder = file
            .scan()?
            .with_row_range(range.clone())
            .with_projection(proj.clone());
        if let Some(f) = filter {
            builder = builder.with_filter(f.clone());
        }
        let mut chunks = Box::pin(builder.into_array_stream()?);
        loop {
            let Some(Ok(permit)) = cancel.or_cancel(tx.reserve()).await else {
                return Ok(());
            };
            match cancel.or_cancel(chunks.next()).await {
                None => return Ok(()),
                Some(None) => break,
                Some(Some(chunk)) => {
                    let array = chunk?;
                    on_chunk();
                    permit.send(array);
                }
            }
        }
    }
    Ok(())
}

enum WorkerState {
    Idle,
    Reading(PrefetchReader),
    Done,
}

/// Per-worker pull cursor over a shared [`ScanHandle`].
///
/// Yields non-empty Arrow batches in arbitrary order across splits (preserving row order within a
/// split), enforces exact global row limits, and aborts its private read-ahead task on drop.
pub struct ScanWorker {
    shared: Arc<ScanShared>,
    state: WorkerState,
}

impl ScanWorker {
    pub async fn next_batch(&mut self) -> Option<StorageResult<RecordBatch>> {
        if matches!(self.state, WorkerState::Done) {
            return None;
        }
        loop {
            if self.shared.stopped() {
                self.state = WorkerState::Done;
                return None;
            }

            let batch = match &mut self.state {
                WorkerState::Done => return None,
                WorkerState::Reading(reader) => {
                    match reader
                        .next_batch(
                            &self.shared.session,
                            &self.shared.schema,
                            &self.shared.cancel,
                        )
                        .await
                    {
                        Some(res) => res,
                        None if self.shared.stopped() => {
                            self.state = WorkerState::Done;
                            return None;
                        }
                        None => {
                            self.state = WorkerState::Idle;
                            continue;
                        }
                    }
                }
                WorkerState::Idle => {
                    let idx = self.shared.cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = self.shared.work.get(idx) else {
                        self.state = WorkerState::Done;
                        return None;
                    };
                    match item {
                        WorkItem::MemBatch(batch) => filter_and_project(
                            batch,
                            self.shared.mem_filter.as_ref(),
                            &self.shared.projection_indices,
                        ),
                        WorkItem::FileSplit { file_index, rows } => {
                            let shared = self.shared.clone();
                            let file_index = *file_index;
                            let rows = rows.clone();
                            let reader = PrefetchReader::spawn(&self.shared.runtime, move |tx| {
                                prefetch_split(shared, file_index, rows, tx)
                            });
                            self.state = WorkerState::Reading(reader);
                            continue;
                        }
                    }
                }
            };

            match batch {
                Ok(batch) if batch.num_rows() == 0 => {
                    tokio::task::consume_budget().await;
                }
                Ok(batch) => {
                    let (granted, exhausted) = self.shared.reserve(batch.num_rows());
                    if exhausted {
                        self.state = WorkerState::Done;
                    }
                    if granted == 0 {
                        return None;
                    }
                    let batch = if granted < batch.num_rows() {
                        batch.slice(0, granted)
                    } else {
                        batch
                    };
                    return Some(Ok(batch));
                }
                Err(e) => {
                    self.state = WorkerState::Done;
                    return self.shared.cancel().then_some(Err(e));
                }
            }
        }
    }
}

/// Synchronous stream of non-empty Arrow batches from a single-worker scan.
///
/// Batch order across splits is unspecified (row order holds within a split).
/// Yields at most `limit` rows, terminates after the first `Err`, and cancels readers on drop.
pub struct BatchStream {
    handle: ScanHandle,
    worker: Mutex<ScanWorker>,
}

impl BatchStream {
    pub fn pruning_report(&self) -> &PruningReport {
        self.handle.pruning_report()
    }

    /// # Panics
    ///
    /// Panics if called from a Tokio runtime thread (uses `block_on`).
    pub fn next_batch(&self) -> Option<StorageResult<RecordBatch>> {
        self.handle.shared.runtime.handle().block_on(async {
            let mut worker = self.worker.lock().await;
            worker.next_batch().await
        })
    }

    pub fn cancel(&self) {
        self.handle.cancel();
    }
}

impl Iterator for BatchStream {
    type Item = StorageResult<RecordBatch>;

    /// # Panics
    ///
    /// Panics if called from a Tokio runtime thread (uses `block_on`).
    fn next(&mut self) -> Option<Self::Item> {
        self.handle
            .shared
            .runtime
            .handle()
            .block_on(self.worker.get_mut().next_batch())
    }
}

impl Drop for BatchStream {
    fn drop(&mut self) {
        self.cancel();
    }
}

enum RowLimit {
    Unlimited,
    Limited(AtomicUsize),
}

pub(crate) struct CancelToken {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancelToken {
    pub(crate) fn new(initially_cancelled: bool) -> Self {
        Self {
            cancelled: AtomicBool::new(initially_cancelled),
            notify: Notify::new(),
        }
    }

    pub(crate) fn stopped(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub(crate) fn cancel(&self) -> bool {
        let was_cancelled = self.cancelled.swap(true, Ordering::SeqCst);
        self.notify.notify_waiters();
        !was_cancelled
    }

    async fn cancelled(&self) {
        let mut notified = pin!(self.notify.notified());
        notified.as_mut().enable();
        if self.stopped() {
            return;
        }
        notified.await;
    }

    pub(crate) async fn or_cancel<F: Future>(&self, fut: F) -> Option<F::Output> {
        let cancel = pin!(self.cancelled());
        let fut = pin!(fut);
        match select(cancel, fut).await {
            Either::Left(((), _)) => None,
            Either::Right((val, _)) => Some(val),
        }
    }
}

struct ScanShared {
    runtime: Arc<StorageRuntime>,
    session: VortexSession,
    schema: SchemaRef,
    projection: Expression,
    projection_indices: Vec<usize>,
    filter: Option<Expression>,
    mem_filter: Option<Predicate>,
    files: Vec<FileSource>,
    work: Vec<WorkItem>,
    cursor: AtomicUsize,
    remaining: RowLimit,
    cancel: CancelToken,
    #[cfg(test)]
    chunks_read: AtomicUsize,
}

impl ScanShared {
    fn stopped(&self) -> bool {
        self.cancel.stopped()
    }

    fn cancel(&self) -> bool {
        self.cancel.cancel()
    }

    async fn or_cancel<F: Future>(&self, fut: F) -> Option<F::Output> {
        self.cancel.or_cancel(fut).await
    }

    fn reserve(&self, want: usize) -> (usize, bool) {
        if self.stopped() {
            return (0, true);
        }
        let RowLimit::Limited(remaining) = &self.remaining else {
            return (want, false);
        };
        let Ok(before) = remaining.try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
            (left > 0).then(|| left.saturating_sub(want))
        }) else {
            return (0, true);
        };
        let granted = want.min(before);
        let exhausted = granted == before;
        if exhausted {
            self.cancel();
        }
        (granted, exhausted)
    }
}

struct FileSource {
    planned: PlannedFile,
    opened: OnceCell<OpenedFile>,
}

struct OpenedFile {
    file: VortexFile,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
}

impl FileSource {
    async fn open(&self, shared: &ScanShared) -> StorageResult<&OpenedFile> {
        self.opened
            .get_or_try_init(|| async {
                let file = self.planned.open(&shared.runtime).await?;
                let dtype = file.dtype();
                let projection = shared.projection.bind(dtype)?;
                let filter = shared.filter.as_ref().map(|f| f.bind(dtype)).transpose()?;
                Ok::<_, StorageError>(OpenedFile {
                    file,
                    projection,
                    filter,
                })
            })
            .await
    }
}

pub async fn scan_parallel_async(
    runtime: &Arc<StorageRuntime>,
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
    target_workers: usize,
) -> StorageResult<ScanHandle> {
    let scan_plan = plan_async(
        runtime,
        snapshot,
        projection,
        predicate,
        limit,
        target_workers,
    )
    .await?;
    let projected_schema = Arc::new(snapshot.schema.project(&scan_plan.projection_indices)?);
    let files = scan_plan
        .files
        .into_iter()
        .map(|planned| FileSource {
            planned,
            opened: OnceCell::new(),
        })
        .collect();

    let shared = Arc::new(ScanShared {
        runtime: runtime.clone(),
        session: runtime.session(),
        schema: projected_schema,
        projection: projection_expr(&projection.columns),
        projection_indices: scan_plan.projection_indices,
        filter: scan_plan.filter.as_ref().map(predicate_expr),
        mem_filter: scan_plan.filter,
        files,
        work: scan_plan.work,
        cursor: AtomicUsize::new(0),
        remaining: match limit {
            Some(n) => RowLimit::Limited(AtomicUsize::new(n)),
            None => RowLimit::Unlimited,
        },
        cancel: CancelToken::new(limit == Some(0)),
        #[cfg(test)]
        chunks_read: AtomicUsize::new(0),
    });

    Ok(ScanHandle {
        shared,
        pruning_report: scan_plan.pruning_report,
    })
}

/// # Panics
///
/// Panics if called from a Tokio runtime thread (uses `block_on`).
pub fn scan(
    runtime: &Arc<StorageRuntime>,
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
) -> StorageResult<BatchStream> {
    let handle = runtime.handle().block_on(scan_parallel_async(
        runtime, snapshot, projection, predicate, limit, 1,
    ))?;
    let worker = handle.worker();
    Ok(BatchStream {
        handle,
        worker: Mutex::new(worker),
    })
}

async fn prefetch_split(
    shared: Arc<ScanShared>,
    file_index: usize,
    rows: Range<u64>,
    tx: mpsc::Sender<vortex::array::ArrayRef>,
) -> StorageResult<()> {
    let Some(opened) = shared
        .or_cancel(shared.files[file_index].open(&shared))
        .await
    else {
        return Ok(());
    };
    let opened = opened?;
    stream_vortex_ranges(
        &opened.file,
        std::slice::from_ref(&rows),
        &opened.projection,
        opened.filter.as_ref(),
        &shared.cancel,
        &tx,
        || {
            #[cfg(test)]
            shared.chunks_read.fetch_add(1, Ordering::SeqCst);
        },
    )
    .await
}

fn to_record_batch(
    session: &VortexSession,
    array: vortex::array::ArrayRef,
    schema: &SchemaRef,
) -> StorageResult<RecordBatch> {
    let mut ctx = session.create_execution_ctx();
    let arrow_array = session.arrow().execute_arrow(array, None, &mut ctx)?;
    let structs = arrow_array
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| {
            StorageError::Internal(format!(
                "expected a struct array, got {}",
                arrow_array.data_type()
            ))
        })?;
    let batch = RecordBatch::from(structs);
    if batch.schema() != *schema {
        let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
        Ok(RecordBatch::try_new_with_options(
            schema.clone(),
            batch.columns().to_vec(),
            &options,
        )?)
    } else {
        Ok(batch)
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
