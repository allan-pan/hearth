use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::error::StorageError;
use crate::ingest::{SyncPolicy, TableWriter};
use crate::runtime::StorageRuntime;
use crate::scan::{Predicate, Projection};
use crate::stream::scan;
use crate::table::{Snapshot, TableSpec};
use crate::test_util::int64_values;
use crate::value::Literal;

fn test_runtime() -> Arc<StorageRuntime> {
    Arc::new(StorageRuntime::new(1, 2).unwrap())
}

fn test_spec() -> TableSpec {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("sym", DataType::Utf8View, false),
    ]));
    TableSpec::new(schema, ["sym", "id"]).unwrap()
}

fn make_batch(ids: &[i64], syms: &[&str]) -> RecordBatch {
    let schema = test_spec().schema().clone();
    let id_col = Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef;
    let sym_col = Arc::new(StringViewArray::from(syms.to_vec())) as ArrayRef;
    RecordBatch::try_new(schema, vec![id_col, sym_col]).unwrap()
}

fn scan_ids(rt: &Arc<StorageRuntime>, snap: &Snapshot) -> Vec<i64> {
    let batches: Vec<_> = scan(rt, snap, &Projection::new(["id"]), &Predicate::True, None)
        .unwrap()
        .map(|b| b.unwrap())
        .collect();
    let mut ids = int64_values(&batches);
    ids.sort();
    ids
}

#[test]
fn append_and_crash_recovery_replays_wal_on_open_and_open_existing() {
    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    let writer = TableWriter::open(
        rt.clone(),
        dir.path().to_path_buf(),
        spec.clone(),
        SyncPolicy::EveryBatch,
        100,
    )
    .unwrap();
    assert_eq!(writer.append(make_batch(&[1, 2], &["A", "B"])).unwrap(), 1);
    assert_eq!(writer.append(make_batch(&[3], &["A"])).unwrap(), 2);
    let v_before = writer.snapshot().version;
    assert_eq!(writer.append(make_batch(&[], &[])).unwrap(), 2);
    assert_eq!(writer.snapshot().version, v_before);
    assert_eq!(scan_ids(&rt, &writer.snapshot()), vec![1, 2, 3]);
    drop(writer);

    let reopened = TableWriter::open(
        rt.clone(),
        dir.path().to_path_buf(),
        spec,
        SyncPolicy::EveryBatch,
        100,
    )
    .unwrap();
    assert_eq!(scan_ids(&rt, &reopened.snapshot()), vec![1, 2, 3]);
    assert_eq!(reopened.append(make_batch(&[4], &["C"])).unwrap(), 3);
    drop(reopened);

    let existing = TableWriter::open_existing(
        rt.clone(),
        dir.path().to_path_buf(),
        SyncPolicy::EveryBatch,
        100,
    )
    .unwrap();
    assert_eq!(existing.spec(), &test_spec());
    assert_eq!(scan_ids(&rt, &existing.snapshot()), vec![1, 2, 3, 4]);
}

#[test]
fn open_rejects_zero_flush_rows_and_spec_mismatch_and_bad_batch_schema() {
    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    assert!(matches!(
        TableWriter::open(
            rt.clone(),
            dir.path().to_path_buf(),
            spec.clone(),
            SyncPolicy::None,
            0
        ),
        Err(StorageError::Plan(_))
    ));

    let writer = TableWriter::open(
        rt.clone(),
        dir.path().to_path_buf(),
        spec,
        SyncPolicy::None,
        10,
    )
    .unwrap();
    let wrong_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let bad_batch = RecordBatch::try_new(
        wrong_schema.clone(),
        vec![Arc::new(Int64Array::from(vec![1]))],
    )
    .unwrap();
    assert!(matches!(
        writer.append(bad_batch),
        Err(StorageError::Plan(_))
    ));
    drop(writer);

    let wrong_spec = TableSpec::unsorted(wrong_schema);
    assert!(matches!(
        TableWriter::open(
            rt,
            dir.path().to_path_buf(),
            wrong_spec,
            SyncPolicy::None,
            10
        ),
        Err(StorageError::Plan(_))
    ));
}

#[test]
fn open_cleans_orphan_tmp_and_unreferenced_vortex_files() {
    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    let writer = TableWriter::open(
        rt.clone(),
        dir.path().to_path_buf(),
        spec.clone(),
        SyncPolicy::None,
        10,
    )
    .unwrap();
    drop(writer);

    let orphan_tmp = dir.path().join(".1.vortex.123-0.tmp");
    let orphan_vortex = dir.path().join("99.vortex");
    let non_numeric_vortex = dir.path().join("+1.vortex");
    std::fs::write(&orphan_tmp, b"partial").unwrap();
    std::fs::write(&orphan_vortex, b"unreferenced").unwrap();
    std::fs::write(&non_numeric_vortex, b"keep").unwrap();

    let _reopened =
        TableWriter::open(rt, dir.path().to_path_buf(), spec, SyncPolicy::None, 10).unwrap();
    assert!(!orphan_tmp.exists());
    assert!(!orphan_vortex.exists());
    assert!(non_numeric_vortex.exists());
    assert!(dir.path().join("manifest.log").exists());
}

#[test]
fn flush_sorts_by_sort_key_commits_manifest_and_unlinks_wal() {
    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    let writer = TableWriter::open(
        rt.clone(),
        dir.path().to_path_buf(),
        spec,
        SyncPolicy::EveryBatch,
        100,
    )
    .unwrap();
    writer
        .append(make_batch(&[30, 10, 20], &["MSFT", "AAPL", "MSFT"]))
        .unwrap();
    writer
        .append(make_batch(&[5, 15], &["AAPL", "GOOG"]))
        .unwrap();
    assert!(dir.path().join("wal-000001.log").exists());

    writer.flush().unwrap();

    let snap = writer.snapshot();
    assert!(snap.mem_batches.is_empty());
    assert_eq!(snap.files.len(), 1);
    assert_eq!(snap.files[0].row_count, 5);
    assert!(!dir.path().join("wal-000001.log").exists());

    assert!(matches!(
        snap.files[0].stats[0].min,
        Some(Literal::Int64(5))
    ));
    assert!(matches!(
        snap.files[0].stats[0].max,
        Some(Literal::Int64(30))
    ));
    assert!(matches!(&snap.files[0].stats[1].min, Some(Literal::Utf8(s)) if s == "AAPL"));
    assert!(matches!(&snap.files[0].stats[1].max, Some(Literal::Utf8(s)) if s == "MSFT"));

    let rt_single = Arc::new(StorageRuntime::new(1, 1).unwrap());
    let batches: Vec<_> = scan(
        &rt_single,
        &snap,
        &Projection::new(["sym", "id"]),
        &Predicate::True,
        None,
    )
    .unwrap()
    .map(|b| b.unwrap())
    .collect();
    let rows: Vec<(String, i64)> = batches
        .iter()
        .flat_map(|b| {
            let syms = b.column(0).as_string_view();
            let ids = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..b.num_rows()).map(move |i| (syms.value(i).to_owned(), ids.value(i)))
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            ("AAPL".into(), 5),
            ("AAPL".into(), 10),
            ("GOOG".into(), 15),
            ("MSFT".into(), 20),
            ("MSFT".into(), 30),
        ]
    );
    drop(writer);

    let reopened = TableWriter::open_existing(
        rt.clone(),
        dir.path().to_path_buf(),
        SyncPolicy::EveryBatch,
        100,
    )
    .unwrap();
    assert!(reopened.snapshot().mem_batches.is_empty());
    assert_eq!(reopened.snapshot().files.len(), 1);
    assert_eq!(scan_ids(&rt, &reopened.snapshot()), vec![5, 10, 15, 20, 30]);
}

#[test]
fn empty_flush_is_noop_and_unsorted_table_flushes_all_rows() {
    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = TableSpec::unsorted(test_spec().schema().clone());

    let writer = TableWriter::open(
        rt.clone(),
        dir.path().to_path_buf(),
        spec,
        SyncPolicy::None,
        10,
    )
    .unwrap();
    writer.flush().unwrap();
    assert_eq!(writer.snapshot().version, 0);
    assert!(writer.snapshot().files.is_empty());

    writer
        .append(make_batch(&[3, 1, 2], &["C", "A", "B"]))
        .unwrap();
    writer.flush().unwrap();
    assert_eq!(writer.snapshot().files.len(), 1);
    assert_eq!(scan_ids(&rt, &writer.snapshot()), vec![1, 2, 3]);
}

#[test]
fn background_flushes_and_concurrent_scans_never_drop_or_duplicate_rows() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    let writer = Arc::new(
        TableWriter::open(
            rt.clone(),
            dir.path().to_path_buf(),
            spec,
            SyncPolicy::EveryBatch,
            10,
        )
        .unwrap(),
    );

    let done = Arc::new(AtomicBool::new(false));
    let reader_writer = writer.clone();
    let reader_rt = rt.clone();
    let reader_done = done.clone();

    let reader = std::thread::spawn(move || {
        let mut prev_count = 0usize;
        let mut reads = 0usize;
        while !reader_done.load(Ordering::Acquire) {
            let snap = reader_writer.snapshot();
            let ids = scan_ids(&reader_rt, &snap);
            assert!(
                ids.len() >= prev_count,
                "row count regressed from {prev_count} to {}",
                ids.len()
            );
            // Every seen id must be unique and contiguous 0..ids.len().
            let expected: Vec<i64> = (0..ids.len() as i64).collect();
            assert_eq!(ids, expected, "gap or duplicate observed mid-flush");
            prev_count = ids.len();
            reads += 1;
        }
        assert!(reads > 0);
    });

    for batch_idx in 0..40i64 {
        let base = batch_idx * 5;
        let ids = [base, base + 1, base + 2, base + 3, base + 4];
        let syms = ["AAPL", "MSFT", "GOOG", "AAPL", "MSFT"];
        writer.append(make_batch(&ids, &syms)).unwrap();
    }
    writer.flush().unwrap();
    done.store(true, Ordering::Release);
    reader.join().unwrap();

    let snap = writer.snapshot();
    assert!(snap.mem_batches.is_empty());
    assert!(
        snap.files.len() >= 2,
        "expected multiple background flushes"
    );
    assert_eq!(scan_ids(&rt, &snap), (0..200i64).collect::<Vec<_>>());
}

#[test]
fn periodic_sync_recovers_unflushed_batches_on_drop_without_force_flushing() {
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    let writer = TableWriter::open(
        rt.clone(),
        dir.path().to_path_buf(),
        spec,
        SyncPolicy::Periodic(Duration::from_millis(20)),
        100,
    )
    .unwrap();
    writer
        .append(make_batch(&[1, 2, 3], &["A", "B", "C"]))
        .unwrap();
    std::thread::sleep(Duration::from_millis(50));
    writer.append(make_batch(&[4, 5], &["D", "E"])).unwrap();
    drop(writer);

    let reopened = TableWriter::open_existing(
        rt.clone(),
        dir.path().to_path_buf(),
        SyncPolicy::Periodic(Duration::from_millis(20)),
        100,
    )
    .unwrap();
    let snap = reopened.snapshot();
    assert!(snap.files.is_empty());
    assert_eq!(scan_ids(&rt, &snap), vec![1, 2, 3, 4, 5]);
}

#[test]
fn sticky_error_propagates_to_flush_and_subsequent_appends() {
    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    let writer =
        TableWriter::open(rt, dir.path().to_path_buf(), spec, SyncPolicy::None, 100).unwrap();
    writer.append(make_batch(&[1, 2], &["A", "B"])).unwrap();

    std::fs::create_dir(dir.path().join("1.vortex")).unwrap();

    assert!(matches!(writer.flush(), Err(StorageError::Internal(_))));
    assert!(matches!(
        writer.append(make_batch(&[3], &["C"])),
        Err(StorageError::Internal(_))
    ));
    assert!(matches!(writer.flush(), Err(StorageError::Internal(_))));
}

#[test]
fn backpressure_handles_burst_appends_exceeding_double_buffer_capacity() {
    let dir = tempfile::tempdir().unwrap();
    let rt = test_runtime();
    let spec = test_spec();

    let writer = Arc::new(
        TableWriter::open(
            rt.clone(),
            dir.path().to_path_buf(),
            spec,
            SyncPolicy::None,
            1_000,
        )
        .unwrap(),
    );

    let ids: Vec<i64> = (0..1_000).collect();
    let syms: Vec<&str> = (0..1_000)
        .map(|i| match i % 3 {
            0 => "AAPL",
            1 => "MSFT",
            _ => "GOOG",
        })
        .collect();
    let batch = make_batch(&ids, &syms);

    let mut handles = Vec::new();
    for _ in 0..4 {
        let w = writer.clone();
        let b = batch.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..5 {
                w.append(b.clone()).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    writer.flush().unwrap();

    let snap = writer.snapshot();
    assert!(snap.mem_batches.is_empty());
    let total_rows: u64 = snap.files.iter().map(|f| f.row_count).sum();
    assert_eq!(total_rows, 20_000);
    assert!(snap.files.len() >= 2);
}
