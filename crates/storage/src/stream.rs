//! Bridge from the async Vortex scan to the synchronous engine.
//!
//! [`scan`] plans a scan, then a driver task on the storage I/O pool reads the splits and pushes
//! Arrow batches into a bounded channel. The engine pulls them with [`BatchStream`], a plain
//! [`Iterator`].
//!
//! Each split is read chunk by chunk as Vortex produces it. The filter and the projection are
//! passed to the Vortex scan (see `pushdown`), so Vortex drops non-matching rows and reads only
//! the needed columns. Each file is opened once, by the first of its splits to run, and its
//! other splits reuse it. Converting each chunk to Arrow runs on the storage CPU pool. At most
//! `cpu_threads` splits are read at once, and the channel holds at most `2 * cpu_threads`
//! batches, so a slow consumer stops the readers instead of buffering the whole table.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow::array::{Array, StructArray};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use futures::StreamExt;
use tokio::sync::{OnceCell, mpsc};
use tokio::task::AbortHandle;
use vortex::array::VortexSessionExecute;
use vortex::arrow::ArrowSessionExt;
use vortex::expr::{BoundExpression, Expression};
use vortex::file::{OpenOptionsSessionExt, VortexFile};
use vortex::session::VortexSession;

use crate::error::{StorageError, StorageResult};
use crate::mem_filter::filter_and_project;
use crate::plan::{PruningReport, WorkItem, plan};
use crate::pushdown::{predicate_expr, projection_expr};
use crate::runtime::StorageRuntime;
use crate::scan::{Predicate, Projection};
use crate::table::Snapshot;

/// Synchronous stream of non-empty Arrow batches from a scan.
///
/// Batches interleave across splits/files in arbitrary order (row order holds within a split).
/// Yields at most `limit` rows, terminates after the first `Err`, and cancels readers on drop.
pub struct BatchStream {
    rx: Mutex<mpsc::Receiver<StorageResult<RecordBatch>>>,
    pruning_report: PruningReport,
    cancelled: Arc<AtomicBool>,
    closed: AtomicBool,
    driver_abort: AbortHandle,
    #[cfg(test)]
    chunks_read: Arc<AtomicUsize>,
    _runtime: Arc<StorageRuntime>,
}

impl BatchStream {
    pub fn pruning_report(&self) -> &PruningReport {
        &self.pruning_report
    }

    /// # Panics
    ///
    /// Panics if called from a Tokio runtime thread (uses `blocking_recv`).
    pub fn next_batch(&self) -> Option<StorageResult<RecordBatch>> {
        if self.closed.load(Ordering::Acquire) {
            return None;
        }
        let mut rx = self.rx.lock().unwrap();
        if self.closed.load(Ordering::Acquire) {
            return None;
        }
        let item = rx.blocking_recv()?;
        if self.closed.load(Ordering::Acquire) {
            return None;
        }
        if item.is_err() {
            self.cancel();
        }
        Some(item)
    }

    pub fn cancel(&self) {
        self.closed.store(true, Ordering::Release);
        self.cancelled.store(true, Ordering::SeqCst);
        self.driver_abort.abort();
    }

    #[cfg(test)]
    fn chunks_read(&self) -> usize {
        self.chunks_read.load(Ordering::SeqCst)
    }
}

impl Iterator for BatchStream {
    type Item = StorageResult<RecordBatch>;

    /// # Panics
    ///
    /// Panics if called from a Tokio runtime thread (uses `blocking_recv`).
    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch()
    }
}

impl Drop for BatchStream {
    fn drop(&mut self) {
        self.cancel();
    }
}

const CHANNEL_CAPACITY_PER_THREAD: usize = 2;

enum RowLimit {
    Unlimited,
    Limited(AtomicUsize),
}

struct Shared {
    session: VortexSession,
    cpu: tokio::runtime::Handle,
    schema: SchemaRef,
    projection: Expression,
    projection_indices: Vec<usize>,
    filter: Option<Expression>,
    mem_filter: Option<Predicate>,
    tx: mpsc::Sender<StorageResult<RecordBatch>>,
    cancelled: Arc<AtomicBool>,
    #[cfg(test)]
    chunks_read: Arc<AtomicUsize>,
    remaining: RowLimit,
}

impl Shared {
    fn stopped(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn reserve(&self, want: usize) -> usize {
        let RowLimit::Limited(remaining) = &self.remaining else {
            return want;
        };
        let before = remaining.update(Ordering::SeqCst, Ordering::SeqCst, |left| {
            left - want.min(left)
        });
        let granted = want.min(before);
        if granted == before {
            self.cancelled.store(true, Ordering::SeqCst);
        }
        granted
    }

    async fn emit(&self, batch: RecordBatch) -> bool {
        if batch.num_rows() == 0 {
            return true;
        }
        let granted = self.reserve(batch.num_rows());
        if granted == 0 {
            return false;
        }
        let batch = if granted < batch.num_rows() {
            batch.slice(0, granted)
        } else {
            batch
        };
        self.tx.send(Ok(batch)).await.is_ok()
    }

    async fn fail(&self, e: StorageError) {
        self.cancelled.store(true, Ordering::SeqCst);
        let _ = self.tx.send(Err(e)).await;
    }
}

struct FileSource {
    path: PathBuf,
    opened: OnceCell<OpenedFile>,
}

struct OpenedFile {
    file: VortexFile,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
}

impl FileSource {
    async fn open(&self, shared: &Shared) -> StorageResult<&OpenedFile> {
        self.opened
            .get_or_try_init(|| async {
                let file = shared.session.open_options().open_path(&self.path).await?;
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

pub fn scan(
    runtime: &Arc<StorageRuntime>,
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
) -> StorageResult<BatchStream> {
    let threads = runtime.threads();
    let scan_plan = plan(snapshot, projection, predicate, limit, threads)?;
    let projected_schema = Arc::new(snapshot.schema.project(&scan_plan.projection_indices)?);

    let file_sources: Vec<Arc<FileSource>> = scan_plan
        .files
        .into_iter()
        .map(|path| {
            Arc::new(FileSource {
                path,
                opened: OnceCell::new(),
            })
        })
        .collect();
    let mut mem_batches = Vec::new();
    let mut splits = Vec::new();
    for item in scan_plan.work {
        match item {
            WorkItem::MemBatch(batch) => mem_batches.push(batch),
            WorkItem::FileSplit { file_index, rows } => {
                splits.push((file_sources[file_index].clone(), rows));
            }
        }
    }

    let (tx, rx) = mpsc::channel(CHANNEL_CAPACITY_PER_THREAD * threads);
    let cancelled = Arc::new(AtomicBool::new(false));
    #[cfg(test)]
    let chunks_read = Arc::new(AtomicUsize::new(0));

    let shared = Arc::new(Shared {
        session: runtime.session(),
        cpu: runtime.handle().clone(),
        schema: projected_schema,
        projection: projection_expr(&projection.columns),
        projection_indices: scan_plan.projection_indices,
        filter: scan_plan.filter.as_ref().map(predicate_expr),
        mem_filter: scan_plan.filter,
        tx,
        cancelled: cancelled.clone(),
        #[cfg(test)]
        chunks_read: chunks_read.clone(),
        remaining: match limit {
            Some(n) => RowLimit::Limited(AtomicUsize::new(n)),
            None => RowLimit::Unlimited,
        },
    });

    let driver_abort = runtime
        .handle()
        .spawn(async move {
            futures::stream::iter(mem_batches)
                .for_each_concurrent(threads, |batch| {
                    let shared = shared.clone();
                    async move {
                        if let Err(e) = scan_mem_batch(&shared, batch).await {
                            shared.fail(e).await;
                        }
                    }
                })
                .await;
            futures::stream::iter(splits)
                .for_each_concurrent(threads, |(source, rows)| {
                    let shared = shared.clone();
                    async move {
                        if let Err(e) = read_split(&shared, &source, rows).await {
                            shared.fail(e).await;
                        }
                    }
                })
                .await;
        })
        .abort_handle();

    Ok(BatchStream {
        rx: Mutex::new(rx),
        pruning_report: scan_plan.pruning_report,
        cancelled,
        closed: AtomicBool::new(false),
        driver_abort,
        #[cfg(test)]
        chunks_read,
        _runtime: runtime.clone(),
    })
}

async fn read_split(
    shared: &Arc<Shared>,
    source: &FileSource,
    rows: Range<u64>,
) -> StorageResult<()> {
    if shared.stopped() {
        return Ok(());
    }
    let opened = source.open(shared).await?;
    let mut builder = opened
        .file
        .scan()?
        .with_row_range(rows)
        .with_projection(opened.projection.clone());
    if let Some(filter) = &opened.filter {
        builder = builder.with_filter(filter.clone());
    }
    let mut chunks = Box::pin(builder.into_array_stream()?);

    loop {
        if shared.stopped() {
            return Ok(());
        }
        let Some(chunk) = chunks.next().await else {
            return Ok(());
        };
        let chunk = chunk?;
        #[cfg(test)]
        shared.chunks_read.fetch_add(1, Ordering::SeqCst);

        let session = shared.session.clone();
        let schema = shared.schema.clone();
        let batch = shared
            .cpu
            .spawn(async move { to_record_batch(&session, chunk, &schema) })
            .await
            .map_err(|e| StorageError::Internal(format!("cpu task failed: {e}")))??;

        if !shared.emit(batch).await {
            return Ok(());
        }
    }
}

async fn scan_mem_batch(shared: &Arc<Shared>, batch: RecordBatch) -> StorageResult<()> {
    if shared.stopped() {
        return Ok(());
    }
    let task_shared = shared.clone();
    let filtered = shared
        .cpu
        .spawn(async move {
            filter_and_project(
                &batch,
                task_shared.mem_filter.as_ref(),
                &task_shared.projection_indices,
            )
        })
        .await
        .map_err(|e| StorageError::Internal(format!("cpu task failed: {e}")))??;

    shared.emit(filtered).await;
    Ok(())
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
        Ok(RecordBatch::try_new(
            schema.clone(),
            batch.columns().to_vec(),
        )?)
    } else {
        Ok(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::CmpOp;
    use crate::test_util::{TestTable, int64_values, write_table};
    use arrow::array::{ArrayRef, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::time::Duration;

    fn id_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
    }

    fn id_table(ranges: &[Range<i64>]) -> TestTable {
        let files = ranges
            .iter()
            .map(|range| vec![Arc::new(Int64Array::from_iter_values(range.clone())) as ArrayRef])
            .collect();
        write_table(id_schema(), files)
    }

    fn single_id_table(range: Range<i64>) -> TestTable {
        id_table(std::slice::from_ref(&range))
    }

    fn runtime(cpu: usize) -> Arc<StorageRuntime> {
        Arc::new(StorageRuntime::new(cpu).unwrap())
    }

    fn ids() -> Projection {
        Projection::new(["id"])
    }

    fn collect(stream: BatchStream) -> Vec<RecordBatch> {
        stream.map(|b| b.unwrap()).collect()
    }

    #[test]
    fn full_scan_returns_every_row() {
        let table = single_id_table(0..300_000);
        let rt = runtime(2);
        let batches = collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap());

        assert!(
            batches
                .iter()
                .all(|b| b.num_rows() > 0 && b.num_rows() <= 131_072)
        );
        let values = int64_values(&batches);
        assert_eq!(values.len(), 300_000);
        assert_eq!(values.iter().sum::<i64>(), (0..300_000i64).sum::<i64>());
    }

    #[test]
    fn predicate_and_projection_apply() {
        let table = single_id_table(0..300_000);
        let rt = runtime(2);
        let predicate = Predicate::compare("id", CmpOp::Ge, 250_000i64);
        let batches = collect(scan(&rt, &table.snapshot, &ids(), &predicate, None).unwrap());

        assert!(batches.iter().all(|b| b.num_columns() == 1));
        let values = int64_values(&batches);
        assert_eq!(values.len(), 50_000);
        assert!(values.iter().all(|&v| v >= 250_000));
    }

    #[test]
    fn limit_is_exact() {
        let table = single_id_table(0..300_000);
        let rt = runtime(2);

        let batches =
            collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(10)).unwrap());
        assert_eq!(int64_values(&batches).len(), 10);

        let predicate = Predicate::compare("id", CmpOp::Gt, 100i64);
        let batches = collect(scan(&rt, &table.snapshot, &ids(), &predicate, Some(5)).unwrap());
        let values = int64_values(&batches);
        assert_eq!(values.len(), 5);
        assert!(values.iter().all(|&v| v > 100));
    }

    #[test]
    fn limit_is_exact_across_concurrent_splits() {
        let table = id_table(&[0..300_000, 300_000..600_000]);
        let rt = runtime(4);
        let predicate = Predicate::compare("id", CmpOp::Ge, 0i64);
        let batches =
            collect(scan(&rt, &table.snapshot, &ids(), &predicate, Some(150_000)).unwrap());
        assert_eq!(int64_values(&batches).len(), 150_000);
    }

    #[test]
    fn limit_zero_reads_nothing() {
        let table = single_id_table(0..1_000);
        let rt = runtime(1);
        let predicate = Predicate::compare("id", CmpOp::Ge, 0i64);
        let mut stream = scan(&rt, &table.snapshot, &ids(), &predicate, Some(0)).unwrap();
        assert!(stream.next().is_none());
        assert_eq!(stream.chunks_read(), 0);
    }

    #[test]
    fn empty_snapshot_yields_nothing() {
        let snap = Snapshot::empty(id_schema());
        let rt = runtime(1);
        let mut stream = scan(&rt, &snap, &ids(), &Predicate::True, None).unwrap();
        assert!(stream.next().is_none());
        assert_eq!(stream.pruning_report().files_total, 0);
    }

    #[test]
    fn unknown_projection_column_is_plan_error() {
        let snap = Snapshot::empty(id_schema());
        let rt = runtime(1);
        let result = scan(
            &rt,
            &snap,
            &Projection::new(["missing"]),
            &Predicate::True,
            None,
        );
        assert!(matches!(result, Err(StorageError::Plan(_))));
    }

    #[test]
    fn read_error_is_reported_then_stream_ends() {
        let mut table = single_id_table(0..10);
        let mut file = table.snapshot.files[0].clone();
        file.path = file.path.with_file_name("does-not-exist.vortex");
        table.snapshot.files = Arc::from([file]);
        let rt = runtime(1);
        let mut stream = scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap();
        assert!(matches!(stream.next(), Some(Err(StorageError::Vortex(_)))));
        assert!(stream.next().is_none());
    }

    #[test]
    fn dropping_the_stream_stops_reading() {
        let ranges: Vec<_> = (0..6).map(|i| i * 140_000..(i + 1) * 140_000).collect();
        let table = id_table(&ranges);
        let cpu_threads = 1;
        let rt = runtime(cpu_threads);

        let full = scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap();
        let full_chunks = full.chunks_read.clone();
        assert_eq!(int64_values(&collect(full)).len(), 840_000);
        let total = full_chunks.load(Ordering::SeqCst);

        let mut stream = scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap();
        let chunks = stream.chunks_read.clone();
        stream.next().unwrap().unwrap();
        let at_first = stream.chunks_read();
        drop(stream);
        std::thread::sleep(Duration::from_millis(300));
        let after = chunks.load(Ordering::SeqCst);
        eprintln!("chunks: full scan {total}, at first batch {at_first}, after drop {after}");

        let consumed = 1;
        let channel_capacity = CHANNEL_CAPACITY_PER_THREAD * cpu_threads;
        let pending_send = cpu_threads;
        let max_chunks = consumed + channel_capacity + pending_send;
        assert!(after <= max_chunks, "read {after} chunks after drop");
        assert!(total > max_chunks, "full scan read only {total} chunks");
    }

    #[test]
    fn dropping_stream_mid_scan_returns_quickly_and_cleanly() {
        let table = id_table(&[0..300_000, 300_000..600_000]);
        let rt = runtime(2);
        let mut stream = scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap();
        assert!(stream.next().unwrap().is_ok());

        let start = std::time::Instant::now();
        drop(stream);
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "drop took {:?}",
            start.elapsed()
        );

        let again = collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(5)).unwrap());
        assert_eq!(again.iter().map(|b| b.num_rows()).sum::<usize>(), 5);
    }

    #[test]
    fn pruning_report_passes_through() {
        let table = id_table(&[0..1_000, 1_000..2_000]);
        let rt = runtime(1);
        let predicate = Predicate::compare("id", CmpOp::Ge, 1_500i64);
        let stream = scan(&rt, &table.snapshot, &ids(), &predicate, None).unwrap();
        assert_eq!(stream.pruning_report().files_total, 2);
        assert_eq!(stream.pruning_report().files_skipped, 1);
        let values = int64_values(&collect(stream));
        assert_eq!(values.len(), 500);
        assert!(values.iter().all(|&v| v >= 1_500));
    }

    #[test]
    fn projected_batches_match_snapshot_schema() {
        use arrow::array::StringViewArray;

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let table = write_table(
            schema,
            vec![vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(StringViewArray::from(vec![Some("a"), None])) as ArrayRef,
            ]],
        );
        let rt = runtime(1);
        let proj = Projection::new(["name", "id"]);
        let batches = collect(scan(&rt, &table.snapshot, &proj, &Predicate::True, None).unwrap());
        assert_eq!(batches.len(), 1);
        assert_eq!(
            batches[0].schema(),
            Arc::new(Schema::new(vec![
                Field::new("name", DataType::Utf8View, true),
                Field::new("id", DataType::Int64, false),
            ]))
        );
    }

    #[test]
    fn cancel_wakes_thread_blocked_in_next_batch() {
        let rt = runtime(1);
        let (tx, rx) = mpsc::channel(1);
        let driver_abort = rt
            .handle()
            .spawn(async move {
                let _tx = tx;
                std::future::pending::<()>().await;
            })
            .abort_handle();
        let stream = Arc::new(BatchStream {
            rx: Mutex::new(rx),
            pruning_report: PruningReport {
                files_total: 0,
                files_skipped: 0,
            },
            cancelled: Arc::new(AtomicBool::new(false)),
            closed: AtomicBool::new(false),
            driver_abort,
            chunks_read: Arc::new(AtomicUsize::new(0)),
            _runtime: rt,
        });

        let puller_stream = stream.clone();
        let puller = std::thread::spawn(move || puller_stream.next_batch());

        std::thread::sleep(Duration::from_millis(20));

        let start = std::time::Instant::now();
        stream.cancel();
        let got = puller.join().unwrap();
        assert!(got.is_none());
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "cancel stalled for {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn unified_scan_reads_mem_batches_and_vortex_files_together() {
        let mut table = single_id_table(0..50);
        let mem1 = RecordBatch::try_new(
            id_schema(),
            vec![Arc::new(Int64Array::from_iter_values(50..75)) as ArrayRef],
        )
        .unwrap();
        let mem2 = RecordBatch::try_new(
            id_schema(),
            vec![Arc::new(Int64Array::from_iter_values(75..100)) as ArrayRef],
        )
        .unwrap();
        table.snapshot.mem_batches = Arc::from([mem1, mem2]);

        let rt = runtime(2);
        let pred = Predicate::compare("id", CmpOp::Ge, 40i64);
        let batches = collect(scan(&rt, &table.snapshot, &ids(), &pred, None).unwrap());
        let mut values = int64_values(&batches);
        values.sort();
        assert_eq!(values, (40..100i64).collect::<Vec<_>>());
    }

    #[test]
    fn unified_scan_enforces_exact_limit_and_limit_zero_across_mem_and_files() {
        let mut table = single_id_table(0..100);
        let mem = RecordBatch::try_new(
            id_schema(),
            vec![Arc::new(Int64Array::from_iter_values(100..120)) as ArrayRef],
        )
        .unwrap();
        table.snapshot.mem_batches = Arc::from([mem]);
        let rt = runtime(2);

        // Limit smaller than mem_batches.
        let batches =
            collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(5)).unwrap());
        assert_eq!(int64_values(&batches).len(), 5);

        // Limit spanning mem_batches into Vortex files.
        let batches =
            collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(35)).unwrap());
        assert_eq!(int64_values(&batches).len(), 35);

        // Limit zero emits nothing from either tier.
        let mut stream = scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(0)).unwrap();
        assert!(stream.next().is_none());
        assert_eq!(stream.chunks_read(), 0);
    }
}
