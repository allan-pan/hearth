use std::time::Duration;

use arrow::array::{ArrayRef, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use tokio::sync::{Barrier, oneshot};

use super::*;
use crate::scan::CmpOp;
use crate::test_util::{TestTable, int64_values, write_table};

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

fn runtime(threads: usize) -> Arc<StorageRuntime> {
    Arc::new(StorageRuntime::new(threads).unwrap())
}

fn ids() -> Projection {
    Projection::new(["id"])
}

fn scan_parallel(
    runtime: &Arc<StorageRuntime>,
    snapshot: &Snapshot,
    projection: &Projection,
    predicate: &Predicate,
    limit: Option<usize>,
    target_workers: usize,
) -> StorageResult<ScanHandle> {
    runtime.handle().block_on(scan_parallel_async(
        runtime,
        snapshot,
        projection,
        predicate,
        limit,
        target_workers,
    ))
}

fn collect(stream: BatchStream) -> Vec<RecordBatch> {
    stream.map(|b| b.unwrap()).collect()
}

fn collect_parallel(rt: &StorageRuntime, handle: &ScanHandle, workers: usize) -> Vec<RecordBatch> {
    rt.handle().block_on(async {
        let mut join_set = tokio::task::JoinSet::new();
        for _ in 0..workers {
            let mut worker = handle.worker();
            join_set.spawn(async move {
                let mut out = Vec::new();
                while let Some(batch) = worker.next_batch().await {
                    out.push(batch.unwrap());
                }
                out
            });
        }
        let mut all = Vec::new();
        while let Some(res) = join_set.join_next().await {
            all.extend(res.unwrap());
        }
        all
    })
}

fn stalled_active_split(rt: &StorageRuntime) -> (PrefetchReader, oneshot::Receiver<()>) {
    let (tx, rx) = mpsc::channel(1);
    let (drop_tx, drop_rx) = oneshot::channel();
    let task = rt.handle().spawn(async move {
        let _drop_tx = drop_tx;
        let _tx = tx;
        std::future::pending::<()>().await;
        Ok(())
    });
    (
        PrefetchReader {
            rx,
            task: Some(task),
        },
        drop_rx,
    )
}

#[test]
fn scan_handle_is_send_sync_and_worker_is_send() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    assert_send_sync::<ScanHandle>();
    assert_send::<ScanWorker>();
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

    let batches = collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(10)).unwrap());
    assert_eq!(int64_values(&batches).len(), 10);

    let predicate = Predicate::compare("id", CmpOp::Gt, 100i64);
    let batches = collect(scan(&rt, &table.snapshot, &ids(), &predicate, Some(5)).unwrap());
    let values = int64_values(&batches);
    assert_eq!(values.len(), 5);
    assert!(values.iter().all(|&v| v > 100));
}

#[test]
fn limit_is_exact_across_multi_file_scan() {
    let table = id_table(&[0..300_000, 300_000..600_000]);
    let rt = runtime(4);
    let predicate = Predicate::compare("id", CmpOp::Ge, 0i64);
    let batches = collect(scan(&rt, &table.snapshot, &ids(), &predicate, Some(150_000)).unwrap());
    assert_eq!(int64_values(&batches).len(), 150_000);
}

#[test]
fn limit_zero_reads_nothing() {
    let table = single_id_table(0..1_000);
    let rt = runtime(1);
    let predicate = Predicate::compare("id", CmpOp::Ge, 0i64);
    let mut stream = scan(&rt, &table.snapshot, &ids(), &predicate, Some(0)).unwrap();
    assert!(stream.next().is_none());
    assert_eq!(stream.handle.shared.chunks_read.load(Ordering::SeqCst), 0);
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
    let rt = runtime(1);

    let full = scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap();
    let full_shared = full.handle.shared.clone();
    assert_eq!(int64_values(&collect(full)).len(), 840_000);
    let total = full_shared.chunks_read.load(Ordering::SeqCst);

    let mut stream = scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap();
    let shared = stream.handle.shared.clone();
    stream.next().unwrap().unwrap();
    drop(stream);
    std::thread::sleep(Duration::from_millis(100));
    let after = shared.chunks_read.load(Ordering::SeqCst);

    let consumed = 1;
    let max_chunks = consumed + READ_AHEAD_CAPACITY;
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
    let snap = Snapshot::empty(id_schema());
    let handle = scan_parallel(&rt, &snap, &ids(), &Predicate::True, None, 1).unwrap();
    let mut worker = handle.worker();
    let (split, drop_rx) = stalled_active_split(&rt);
    worker.state = WorkerState::Reading(split);
    let stream = Arc::new(BatchStream {
        handle,
        worker: Mutex::new(worker),
    });

    let puller_stream = stream.clone();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let puller = std::thread::spawn(move || {
        entered_tx.send(()).unwrap();
        puller_stream.next_batch()
    });

    entered_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(20));

    let start = std::time::Instant::now();
    stream.cancel();
    assert!(puller.join().unwrap().is_none());
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "cancel stalled for {:?}",
        start.elapsed()
    );
    assert!(rt.handle().block_on(drop_rx).is_err());
}

#[test]
fn batch_stream_next_batch_handles_concurrent_sync_callers() {
    let table = id_table(&[0..10_000, 10_000..20_000, 20_000..30_000]);
    let rt = runtime(2);
    let stream = scan(&rt, &table.snapshot, &ids(), &Predicate::True, None).unwrap();
    let collected = std::sync::Mutex::new(Vec::new());

    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                while let Some(batch) = stream.next_batch() {
                    collected.lock().unwrap().push(batch.unwrap());
                }
            });
        }
    });

    let mut values = int64_values(&collected.into_inner().unwrap());
    values.sort();
    assert_eq!(values, (0..30_000i64).collect::<Vec<_>>());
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

    let batches = collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(5)).unwrap());
    assert_eq!(int64_values(&batches).len(), 5);

    let batches = collect(scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(35)).unwrap());
    assert_eq!(int64_values(&batches).len(), 35);

    let mut stream = scan(&rt, &table.snapshot, &ids(), &Predicate::True, Some(0)).unwrap();
    assert!(stream.next().is_none());
    assert_eq!(stream.handle.shared.chunks_read.load(Ordering::SeqCst), 0);
}

#[test]
fn all_filtered_out_mem_and_disk_batches_return_none() {
    let mut table = single_id_table(0..1_000);
    let mem = RecordBatch::try_new(
        id_schema(),
        vec![Arc::new(Int64Array::from_iter_values(1_000..20_000)) as ArrayRef],
    )
    .unwrap();
    table.snapshot.mem_batches = Arc::from([mem]);

    let rt = runtime(2);
    let pred = Predicate::compare("id", CmpOp::Eq, -1i64);
    let handle = scan_parallel(&rt, &table.snapshot, &ids(), &pred, None, 2).unwrap();
    assert!(collect_parallel(&rt, &handle, 2).is_empty());
}

#[test]
fn parallel_workers_pull_disjoint_rows_across_mem_and_files() {
    let mut table = id_table(&[0..50_000, 50_000..100_000]);
    let mem = RecordBatch::try_new(
        id_schema(),
        vec![Arc::new(Int64Array::from_iter_values(100_000..120_000)) as ArrayRef],
    )
    .unwrap();
    table.snapshot.mem_batches = Arc::from([mem]);

    let rt = runtime(4);
    let pred = Predicate::compare("id", CmpOp::Ge, 10_000i64);
    let handle = scan_parallel(&rt, &table.snapshot, &ids(), &pred, None, 4).unwrap();
    let batches = collect_parallel(&rt, &handle, 4);

    let mut values = int64_values(&batches);
    values.sort();
    assert_eq!(values, (10_000..120_000i64).collect::<Vec<_>>());
}

#[test]
fn parallel_workers_enforce_exact_limit_across_mem_and_files() {
    let mut table = id_table(&[0..100_000, 100_000..200_000]);
    let mem = RecordBatch::try_new(
        id_schema(),
        vec![Arc::new(Int64Array::from_iter_values(200_000..220_000)) as ArrayRef],
    )
    .unwrap();
    table.snapshot.mem_batches = Arc::from([mem]);

    let rt = runtime(4);
    let pred = Predicate::compare("id", CmpOp::Ge, 0i64);
    let handle = scan_parallel(&rt, &table.snapshot, &ids(), &pred, Some(75_000), 4).unwrap();
    let batches = collect_parallel(&rt, &handle, 4);

    let mut values = int64_values(&batches);
    assert_eq!(values.len(), 75_000);
    values.sort();
    values.dedup();
    assert_eq!(values.len(), 75_000);
}

#[test]
fn scan_worker_completes_after_handle_is_dropped() {
    let table = single_id_table(0..100);
    let rt = runtime(2);
    let handle = scan_parallel(&rt, &table.snapshot, &ids(), &Predicate::True, None, 1).unwrap();
    let mut worker = handle.worker();
    drop(handle);

    let values = rt.handle().block_on(async {
        let mut batches = Vec::new();
        while let Some(batch) = worker.next_batch().await {
            batches.push(batch.unwrap());
        }
        int64_values(&batches)
    });
    assert_eq!(values, (0..100i64).collect::<Vec<_>>());
}

#[test]
fn scan_handle_cancel_wakes_workers_and_aborts_read_ahead() {
    let rt = runtime(2);
    let snap = Snapshot::empty(id_schema());
    let handle = Arc::new(scan_parallel(&rt, &snap, &ids(), &Predicate::True, None, 2).unwrap());

    let mut worker_a = handle.worker();
    let mut worker_b = handle.worker();
    let (split_a, drop_a) = stalled_active_split(&rt);
    let (split_b, drop_b) = stalled_active_split(&rt);
    worker_a.state = WorkerState::Reading(split_a);
    worker_b.state = WorkerState::Reading(split_b);

    rt.handle().block_on(async {
        let started = Arc::new(Barrier::new(3));
        let s_a = started.clone();
        let s_b = started.clone();
        let task_a = tokio::spawn(async move {
            s_a.wait().await;
            worker_a.next_batch().await
        });
        let task_b = tokio::spawn(async move {
            s_b.wait().await;
            worker_b.next_batch().await
        });

        started.wait().await;
        tokio::task::yield_now().await;
        handle.cancel();

        assert!(task_a.await.unwrap().is_none());
        assert!(task_b.await.unwrap().is_none());
        assert!(drop_a.await.is_err());
        assert!(drop_b.await.is_err());
    });
}

#[test]
fn dropping_one_worker_aborts_its_read_ahead_without_cancelling_siblings() {
    let table = single_id_table(0..100);
    let rt = runtime(2);
    let handle = scan_parallel(&rt, &table.snapshot, &ids(), &Predicate::True, None, 2).unwrap();

    let mut dropped_worker = handle.worker();
    let (split, drop_rx) = stalled_active_split(&rt);
    dropped_worker.state = WorkerState::Reading(split);
    drop(dropped_worker);

    let mut sibling = handle.worker();
    let values = rt.handle().block_on(async {
        assert!(drop_rx.await.is_err());
        let mut batches = Vec::new();
        while let Some(batch) = sibling.next_batch().await {
            batches.push(batch.unwrap());
        }
        int64_values(&batches)
    });
    assert_eq!(values, (0..100i64).collect::<Vec<_>>());
}

#[test]
fn panicking_prefetch_task_returns_internal_error() {
    let rt = runtime(1);
    let snap = Snapshot::empty(id_schema());
    let handle = scan_parallel(&rt, &snap, &ids(), &Predicate::True, None, 1).unwrap();
    let mut worker = handle.worker();

    let (_tx, rx) = mpsc::channel(1);
    let task = rt.handle().spawn(async move {
        drop(_tx);
        panic!("boom in prefetch");
    });
    worker.state = WorkerState::Reading(PrefetchReader {
        rx,
        task: Some(task),
    });

    rt.handle().block_on(async {
        assert!(matches!(
            worker.next_batch().await,
            Some(Err(StorageError::Internal(_)))
        ));
        assert!(worker.next_batch().await.is_none());
    });
}

#[test]
fn parallel_worker_error_reports_once_and_cancels_siblings() {
    let mut table = id_table(&[0..10_000, 10_000..20_000]);
    let mut bad1 = table.snapshot.files[0].clone();
    bad1.path = bad1.path.with_file_name("missing-1.vortex");
    let mut bad2 = table.snapshot.files[1].clone();
    bad2.path = bad2.path.with_file_name("missing-2.vortex");
    table.snapshot.files = Arc::from([bad1, bad2]);

    let rt = runtime(3);
    let handle = scan_parallel(&rt, &table.snapshot, &ids(), &Predicate::True, None, 2).unwrap();

    let mut stalled_sibling = handle.worker();
    let (split, drop_rx) = stalled_active_split(&rt);
    stalled_sibling.state = WorkerState::Reading(split);

    let errors = rt.handle().block_on(async {
        let sibling_task = tokio::spawn(async move { stalled_sibling.next_batch().await });

        let mut join_set = tokio::task::JoinSet::new();
        for _ in 0..2 {
            let mut worker = handle.worker();
            join_set.spawn(async move {
                let mut err_count = 0usize;
                while let Some(item) = worker.next_batch().await {
                    if item.is_err() {
                        err_count += 1;
                        assert!(worker.next_batch().await.is_none());
                        break;
                    }
                }
                err_count
            });
        }
        let mut total_errors = 0;
        while let Some(res) = join_set.join_next().await {
            total_errors += res.unwrap();
        }
        assert!(sibling_task.await.unwrap().is_none());
        assert!(drop_rx.await.is_err());
        total_errors
    });

    assert_eq!(errors, 1);
}

#[test]
fn intra_file_block_pruning_skips_blocks_and_matches_unpruned_scan() {
    // 100,000 sorted rows in 1 file = 13 blocks (12 * 8,192 + 1,696).
    let table = single_id_table(0..100_000);
    let rt = runtime(2);

    // Narrow range inside block 5 (40_960..49_152): only 1 of 13 blocks should survive.
    let pred = Predicate::And(vec![
        Predicate::compare("id", CmpOp::Ge, 42_000i64),
        Predicate::compare("id", CmpOp::Lt, 43_000i64),
    ]);
    let handle = rt
        .handle()
        .block_on(scan_parallel_async(
            &rt,
            &table.snapshot,
            &ids(),
            &pred,
            None,
            2,
        ))
        .unwrap();
    let report = handle.pruning_report().clone();
    assert_eq!(report.files_total, 1);
    assert_eq!(report.files_skipped, 0);
    assert_eq!(report.blocks_total, 13);
    assert_eq!(report.blocks_skipped, 12);
    assert_eq!(report.rows_total, 100_000);
    assert_eq!(report.rows_skipped, 100_000 - 8_192);

    let mut values = int64_values(&collect_parallel(&rt, &handle, 2));
    values.sort();
    assert_eq!(values, (42_000..43_000i64).collect::<Vec<_>>());
}

#[test]
fn multi_file_pruning_combines_file_and_block_skip_counts() {
    // File 0: 0..32_768 (4 blocks, skipped at file level)
    // File 1: 32_768..65_536 (4 blocks, only block 2 [49_152..57_344] survives)
    let table = id_table(&[0..32_768, 32_768..65_536]);
    let rt = runtime(2);

    let pred = Predicate::And(vec![
        Predicate::compare("id", CmpOp::Ge, 50_000i64),
        Predicate::compare("id", CmpOp::Lt, 51_000i64),
    ]);
    let stream = scan(&rt, &table.snapshot, &ids(), &pred, None).unwrap();
    let report = stream.pruning_report().clone();
    assert_eq!(report.files_total, 2);
    assert_eq!(report.files_skipped, 1);
    assert_eq!(report.blocks_total, 8);
    assert_eq!(report.blocks_skipped, 7);
    assert_eq!(report.rows_total, 65_536);
    assert_eq!(report.rows_skipped, 65_536 - 8_192);

    let mut values = int64_values(&collect(stream));
    values.sort();
    assert_eq!(values, (50_000..51_000i64).collect::<Vec<_>>());
}
