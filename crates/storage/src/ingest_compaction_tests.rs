use std::collections::HashSet;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::{cfg, collect_sym_id_rows, make_batch, scan_ids, test_runtime, test_spec};
use crate::compact::{CompactionConfig, pick_tier_job};
use crate::error::StorageError;
use crate::ingest::{SyncPolicy, TableWriter, WriteConfig};
use crate::manifest::ManifestLog;
use crate::ordered::{KeyRange, OrderedScanHandle, scan_ordered_async};
use crate::runtime::StorageRuntime;
use crate::scan::{Predicate, Projection};
use crate::stream::scan_parallel_async;
use crate::table::{Snapshot, TableFile};
use crate::test_util::int64_values;
use crate::write::{is_temp_file_name, write_tablefile};

fn drain_ordered(rt: &StorageRuntime, handle: &OrderedScanHandle) -> Vec<(String, i64)> {
    let batches = rt.handle().block_on(async {
        let mut worker = handle.take_worker(0).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = worker.next_batch().await {
            out.push(batch.unwrap());
        }
        out
    });
    collect_sym_id_rows(&batches)
}

fn scan_ordered_rows(rt: &Arc<StorageRuntime>, snap: &Snapshot) -> Vec<(String, i64)> {
    let handle = rt
        .handle()
        .block_on(scan_ordered_async(
            rt,
            snap,
            &Projection::new(["sym", "id"]),
            &Predicate::True,
            vec![KeyRange::full()],
        ))
        .unwrap();
    drain_ordered(rt, &handle)
}

fn wait_until(timeout: Duration, description: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for: {description}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn assert_evicted_and_deleted(rt: &StorageRuntime, files: &[TableFile]) {
    for file in files {
        assert!(
            !file.path.exists(),
            "expected replaced file {} to be unlinked",
            file.path.display()
        );
        let err = rt
            .handle()
            .block_on(rt.open_cached(&file.path, file.size_bytes))
            .err()
            .expect("evicted and unlinked file must not reopen from FileCache");
        assert!(
            matches!(err, StorageError::Vortex(_)),
            "expected Vortex open error for evicted file {}, got {err:?}",
            file.path.display()
        );
    }
}

fn assert_ordered_rows_match_ids(rows: &[(String, i64)], expected_ids: &[i64]) {
    assert_eq!(rows.len(), expected_ids.len());
    assert!(rows.windows(2).all(|w| w[0] <= w[1]));
    let mut ids: Vec<i64> = rows.iter().map(|(_, id)| *id).collect();
    ids.sort();
    assert_eq!(ids, expected_ids);
}

fn dir_has_new_vortex_file(dir: &Path, initial_max_id: u64) -> bool {
    std::fs::read_dir(dir).unwrap().any(|entry| {
        let name = entry.unwrap().file_name();
        let name = name.to_str().unwrap();
        TableFile::parse_id(name).is_some_and(|id| id > initial_max_id)
    })
}

struct ReaderGuard {
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ReaderGuard {
    fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(JoinHandle::is_finished)
    }

    fn finish(mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            handle.join().unwrap();
        }
    }
}

impl Drop for ReaderGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[test]
fn pinned_snapshot_retains_compacted_files_until_last_clone_drops() {
    let dir = tempfile::tempdir().unwrap();
    let table_dir = dir.path().join("table");
    let rt = test_runtime();
    let config = WriteConfig {
        compaction: CompactionConfig::default(),
        ..cfg(SyncPolicy::None, 100)
    };

    let writer = TableWriter::create(rt.clone(), table_dir, test_spec(), config).unwrap();
    for (ids, syms) in [
        ([30, 10, 20], ["MSFT", "AAPL", "GOOG"]),
        ([31, 11, 21], ["MSFT", "AAPL", "GOOG"]),
        ([32, 12, 22], ["MSFT", "AAPL", "GOOG"]),
    ] {
        writer.append(make_batch(&ids, &syms)).unwrap();
        writer.flush().unwrap();
    }

    let pinned = writer.snapshot();
    let pinned_clone = pinned.clone();
    assert_eq!(pinned.files.len(), 3);
    let old_files = pinned.files.to_vec();

    writer
        .append(make_batch(&[33, 13, 23], &["MSFT", "AAPL", "GOOG"]))
        .unwrap();
    writer.flush().unwrap();

    wait_until(
        Duration::from_secs(10),
        "background compaction to replace 4 files with 1",
        || writer.snapshot().files.len() == 1,
    );

    let active_ids: HashSet<u64> = writer.snapshot().files.iter().map(|f| f.id).collect();
    for file in &old_files {
        assert!(!active_ids.contains(&file.id));
        assert!(file.path.exists());
    }

    let expected_pinned_ids = vec![10, 11, 12, 20, 21, 22, 30, 31, 32];
    let expected_pinned_rows = vec![
        ("AAPL".into(), 10),
        ("AAPL".into(), 11),
        ("AAPL".into(), 12),
        ("GOOG".into(), 20),
        ("GOOG".into(), 21),
        ("GOOG".into(), 22),
        ("MSFT".into(), 30),
        ("MSFT".into(), 31),
        ("MSFT".into(), 32),
    ];
    assert_eq!(scan_ids(&rt, &pinned), expected_pinned_ids);
    assert_eq!(scan_ordered_rows(&rt, &pinned), expected_pinned_rows);

    drop(pinned);
    for file in &old_files {
        assert!(file.path.exists());
    }
    assert_eq!(scan_ids(&rt, &pinned_clone), expected_pinned_ids);

    drop(pinned_clone);
    wait_until(
        Duration::from_secs(10),
        "background compactor to unlink unpinned files",
        || old_files.iter().all(|f| !f.path.exists()),
    );
    assert_evicted_and_deleted(&rt, &old_files);
    assert_eq!(
        scan_ids(&rt, &writer.snapshot()),
        vec![10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]
    );
}

#[test]
fn active_scan_handles_pin_compacted_files_after_snapshot_drops() {
    let dir = tempfile::tempdir().unwrap();
    let table_dir = dir.path().join("table");
    let rt = test_runtime();
    let config = cfg(SyncPolicy::None, 100);

    let writer = TableWriter::create(rt.clone(), table_dir, test_spec(), config).unwrap();
    for (ids, syms) in [
        ([3, 1, 2], ["MSFT", "AAPL", "GOOG"]),
        ([6, 4, 5], ["MSFT", "AAPL", "GOOG"]),
        ([9, 7, 8], ["MSFT", "AAPL", "GOOG"]),
    ] {
        writer.append(make_batch(&ids, &syms)).unwrap();
        writer.flush().unwrap();
    }

    let snap = writer.snapshot();
    let old_files = snap.files.to_vec();
    assert_eq!(old_files.len(), 3);

    let (unordered_handle, ordered_handle) = rt.handle().block_on(async {
        let unordered = scan_parallel_async(
            &rt,
            &snap,
            &Projection::new(["id"]),
            &Predicate::True,
            None,
            1,
        )
        .await
        .unwrap();
        let ordered = scan_ordered_async(
            &rt,
            &snap,
            &Projection::new(["sym", "id"]),
            &Predicate::True,
            vec![KeyRange::full()],
        )
        .await
        .unwrap();
        (unordered, ordered)
    });
    drop(snap);

    let stats = writer.compact().unwrap();
    assert_eq!(stats.files_in, 3);
    assert_eq!(stats.files_out, 1);
    assert_eq!(writer.snapshot().files.len(), 1);
    for file in &old_files {
        assert!(file.path.exists());
    }

    let unordered_batches = rt.handle().block_on(async {
        let mut worker = unordered_handle.worker();
        let mut out = Vec::new();
        while let Some(batch) = worker.next_batch().await {
            out.push(batch.unwrap());
        }
        out
    });
    let mut unordered_ids = int64_values(&unordered_batches);
    unordered_ids.sort();
    assert_eq!(unordered_ids, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    drop(unordered_handle);

    for file in &old_files {
        assert!(file.path.exists());
    }

    assert_eq!(
        drain_ordered(&rt, &ordered_handle),
        vec![
            ("AAPL".into(), 1),
            ("AAPL".into(), 4),
            ("AAPL".into(), 7),
            ("GOOG".into(), 2),
            ("GOOG".into(), 5),
            ("GOOG".into(), 8),
            ("MSFT".into(), 3),
            ("MSFT".into(), 6),
            ("MSFT".into(), 9),
        ]
    );
    drop(ordered_handle);

    assert_evicted_and_deleted(&rt, &old_files);
}

#[test]
fn snapshot_outliving_writer_keeps_files_readable_then_reclaims_on_drop() {
    let dir = tempfile::tempdir().unwrap();
    let table_dir = dir.path().join("table");
    let rt = test_runtime();
    let config = WriteConfig {
        compaction: CompactionConfig::default(),
        ..cfg(SyncPolicy::None, 100)
    };

    let writer = TableWriter::create(rt.clone(), table_dir, test_spec(), config).unwrap();
    for (ids, syms) in [
        ([3, 1], ["MSFT", "AAPL"]),
        ([4, 2], ["MSFT", "AAPL"]),
        ([6, 5], ["MSFT", "AAPL"]),
    ] {
        writer.append(make_batch(&ids, &syms)).unwrap();
        writer.flush().unwrap();
    }

    let old_snap = writer.snapshot();
    let old_files = old_snap.files.to_vec();
    assert_eq!(old_files.len(), 3);

    writer
        .append(make_batch(&[8, 7], &["MSFT", "AAPL"]))
        .unwrap();
    writer.flush().unwrap();
    wait_until(
        Duration::from_secs(10),
        "background compaction to finish before writer drop",
        || writer.snapshot().files.len() == 1,
    );
    let compacted_path = writer.snapshot().files[0].path.clone();

    drop(writer);

    for file in &old_files {
        assert!(file.path.exists());
    }
    assert_eq!(scan_ids(&rt, &old_snap), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(
        scan_ordered_rows(&rt, &old_snap),
        vec![
            ("AAPL".into(), 1),
            ("AAPL".into(), 2),
            ("AAPL".into(), 5),
            ("MSFT".into(), 3),
            ("MSFT".into(), 4),
            ("MSFT".into(), 6),
        ]
    );

    drop(old_snap);
    assert_evicted_and_deleted(&rt, &old_files);
    assert!(compacted_path.exists());
}

#[test]
fn compaction_crash_recovery_pre_and_post_manifest_commit() {
    let dir = tempfile::tempdir().unwrap();
    let table_dir = dir.path().join("table");
    let rt = test_runtime();
    let config = cfg(SyncPolicy::None, 100);

    let writer = TableWriter::create(rt.clone(), table_dir.clone(), test_spec(), config).unwrap();
    for (ids, syms) in [
        ([3, 1, 2], ["MSFT", "AAPL", "GOOG"]),
        ([6, 4, 5], ["MSFT", "AAPL", "GOOG"]),
        ([9, 7, 8], ["MSFT", "AAPL", "GOOG"]),
    ] {
        writer.append(make_batch(&ids, &syms)).unwrap();
        writer.flush().unwrap();
    }
    let original_ids: Vec<u64> = writer.snapshot().files.iter().map(|f| f.id).collect();
    let next_file_id = original_ids.iter().copied().max().unwrap() + 1;
    drop(writer);

    let uncommitted_vortex =
        write_tablefile(&rt, &table_dir, next_file_id, make_batch(&[999], &["ZZZ"])).unwrap();
    let uncommitted_tmp = table_dir.join(format!(".{}.vortex.1-0.tmp", next_file_id + 1));
    std::fs::write(&uncommitted_tmp, b"partial").unwrap();

    let reopened = TableWriter::open(rt.clone(), table_dir.clone(), config).unwrap();
    assert!(!uncommitted_vortex.path.exists());
    assert!(!uncommitted_tmp.exists());
    assert_eq!(
        reopened
            .snapshot()
            .files
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        original_ids
    );
    assert_eq!(
        scan_ids(&rt, &reopened.snapshot()),
        (1..=9).collect::<Vec<_>>()
    );

    let pre_compact_bytes: Vec<(PathBuf, Vec<u8>)> = reopened
        .snapshot()
        .files
        .iter()
        .map(|f| (f.path.clone(), std::fs::read(&f.path).unwrap()))
        .collect();
    let stats = reopened.compact().unwrap();
    assert_eq!(stats.files_in, 3);
    assert_eq!(stats.files_out, 1);
    let compacted_id = reopened.snapshot().files[0].id;
    assert_eq!(compacted_id, next_file_id);
    drop(reopened);

    for (path, bytes) in &pre_compact_bytes {
        std::fs::write(path, bytes).unwrap();
    }

    let recovered = TableWriter::open(rt.clone(), table_dir, config).unwrap();
    for (path, _) in &pre_compact_bytes {
        assert!(!path.exists());
    }
    let snap = recovered.snapshot();
    assert_eq!(snap.files.len(), 1);
    assert_eq!(snap.files[0].id, compacted_id);
    assert_eq!(
        scan_ordered_rows(&rt, &snap),
        vec![
            ("AAPL".into(), 1),
            ("AAPL".into(), 4),
            ("AAPL".into(), 7),
            ("GOOG".into(), 2),
            ("GOOG".into(), 5),
            ("GOOG".into(), 8),
            ("MSFT".into(), 3),
            ("MSFT".into(), 6),
            ("MSFT".into(), 9),
        ]
    );
}

#[test]
fn writer_drop_cancels_inflight_compaction_and_cleans_uncommitted_files() {
    let dir = tempfile::tempdir().unwrap();
    let table_dir = dir.path().join("table");
    let rt = test_runtime();
    let disabled_cfg = cfg(SyncPolicy::None, 4_096);

    let writer =
        TableWriter::create(rt.clone(), table_dir.clone(), test_spec(), disabled_cfg).unwrap();
    let syms = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7"];
    let num_files = 24usize;
    let rows_per_file = 1_024usize;
    for file_idx in 0..num_files {
        let base = (file_idx * rows_per_file) as i64;
        let ids: Vec<i64> = (0..rows_per_file as i64).map(|i| base + i).collect();
        let batch_syms: Vec<&str> = (0..rows_per_file)
            .map(|i| syms[(file_idx + i) % syms.len()])
            .collect();
        writer.append(make_batch(&ids, &batch_syms)).unwrap();
        writer.flush().unwrap();
    }
    let initial_max_id = writer.snapshot().files.iter().map(|f| f.id).max().unwrap();
    drop(writer);

    let active_cfg = WriteConfig {
        compaction: CompactionConfig {
            min_files: 2,
            max_files_per_job: 12,
            target_file_rows: NonZeroU64::new(1_500).unwrap(),
            max_file_rows: NonZeroU64::new(3_000).unwrap(),
            ..CompactionConfig::default()
        },
        ..disabled_cfg
    };
    let validated_compaction = active_cfg.compaction.validated().unwrap();
    let writer = TableWriter::open(rt.clone(), table_dir.clone(), active_cfg).unwrap();

    wait_until(
        Duration::from_secs(10),
        "first uncommitted compacted output file to appear before writer drop",
        || dir_has_new_vortex_file(&table_dir, initial_max_id),
    );

    let drop_start = Instant::now();
    drop(writer);
    assert!(
        drop_start.elapsed() < Duration::from_secs(5),
        "TableWriter::drop took too long to cancel compaction: {:?}",
        drop_start.elapsed()
    );

    let manifest = ManifestLog::read_only(&table_dir).unwrap();
    assert!(
        pick_tier_job(&manifest.files, &validated_compaction).is_some(),
        "expected TableWriter::drop to stop compaction before quiescence"
    );

    let active_ids: HashSet<u64> = manifest.files.iter().map(|f| f.id).collect();
    let mut disk_ids = HashSet::new();
    for entry in std::fs::read_dir(&table_dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        let name = name.to_str().unwrap();
        assert!(
            !is_temp_file_name(name),
            "uncleaned temp file remained after drop: {name}"
        );
        if let Some(id) = TableFile::parse_id(name) {
            assert!(
                active_ids.contains(&id),
                "uncommitted or uncleaned vortex file remained after drop: {name}"
            );
            disk_ids.insert(id);
        }
    }
    assert_eq!(disk_ids, active_ids);

    let reopened = TableWriter::open(rt.clone(), table_dir, disabled_cfg).unwrap();
    let rows = scan_ordered_rows(&rt, &reopened.snapshot());
    let total_rows = num_files * rows_per_file;
    let expected_ids: Vec<i64> = (0..total_rows as i64).collect();
    assert_ordered_rows_match_ids(&rows, &expected_ids);
}

#[test]
fn concurrent_ingest_and_background_compaction_preserves_rows_order_and_wal_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let table_dir = dir.path().join("table");
    let rt = test_runtime();
    let config = WriteConfig {
        compaction: CompactionConfig {
            min_files: 3,
            max_files_per_job: 6,
            target_file_rows: NonZeroU64::new(60).unwrap(),
            max_file_rows: NonZeroU64::new(120).unwrap(),
            ..CompactionConfig::default()
        },
        ..cfg(SyncPolicy::EveryBatch, 20)
    };
    let validated_compaction = config.compaction.validated().unwrap();

    let writer =
        Arc::new(TableWriter::create(rt.clone(), table_dir.clone(), test_spec(), config).unwrap());
    let done = Arc::new(AtomicBool::new(false));
    let reader_seen_rows = Arc::new(AtomicUsize::new(0));
    let reader_writer = writer.clone();
    let reader_rt = rt.clone();
    let reader_done = done.clone();
    let reader_seen = reader_seen_rows.clone();

    let reader = ReaderGuard {
        done: done.clone(),
        handle: Some(std::thread::spawn(move || {
            let mut prev_count = 0usize;
            while !reader_done.load(Ordering::Acquire) {
                let snap = reader_writer.snapshot();
                let ids = scan_ids(&reader_rt, &snap);
                assert!(
                    ids.len() >= prev_count,
                    "row count regressed from {prev_count} to {}",
                    ids.len()
                );
                let expected: Vec<i64> = (0..ids.len() as i64).collect();
                assert_eq!(ids, expected);

                let ordered = scan_ordered_rows(&reader_rt, &snap);
                assert_ordered_rows_match_ids(&ordered, &expected);

                prev_count = ids.len();
                reader_seen.store(prev_count, Ordering::Release);
            }
        })),
    };

    let syms = ["AAPL", "MSFT", "GOOG", "NVDA", "META"];
    for batch_idx in 0..39i64 {
        let base = batch_idx * 10;
        let ids: Vec<i64> = (base..base + 10).collect();
        let batch_syms: Vec<&str> = (0..10)
            .map(|i| syms[(batch_idx as usize + i) % syms.len()])
            .collect();
        writer.append(make_batch(&ids, &batch_syms)).unwrap();
    }
    writer.flush().unwrap();

    wait_until(
        Duration::from_secs(10),
        "background compaction to reach quiescence",
        || {
            let snap = writer.snapshot();
            pick_tier_job(&snap.files, &validated_compaction).is_none()
                && snap.files.iter().any(|f| f.row_count > 20)
        },
    );

    let tail_ids: Vec<i64> = (390..400).collect();
    let tail_syms: Vec<&str> = (0..10).map(|i| syms[i % syms.len()]).collect();
    writer.append(make_batch(&tail_ids, &tail_syms)).unwrap();

    wait_until(
        Duration::from_secs(10),
        "reader thread to scan all 400 ingested rows",
        || reader.is_finished() || reader_seen_rows.load(Ordering::Acquire) == 400,
    );
    reader.finish();

    let before_drop = writer.snapshot();
    assert!(!before_drop.mem_batches.is_empty());
    let mut compacted_file_ids: Vec<u64> = before_drop.files.iter().map(|f| f.id).collect();
    compacted_file_ids.sort_unstable();
    let expected_ids: Vec<i64> = (0..400).collect();
    let expected_ordered = scan_ordered_rows(&rt, &before_drop);
    assert_ordered_rows_match_ids(&expected_ordered, &expected_ids);
    drop(before_drop);
    drop(writer);

    let reopened =
        TableWriter::open(rt.clone(), table_dir, cfg(SyncPolicy::EveryBatch, 20)).unwrap();
    let recovered_snap = reopened.snapshot();
    assert!(!recovered_snap.mem_batches.is_empty());
    let mut recovered_file_ids: Vec<u64> = recovered_snap.files.iter().map(|f| f.id).collect();
    recovered_file_ids.sort_unstable();
    assert_eq!(recovered_file_ids, compacted_file_ids);
    assert_eq!(scan_ids(&rt, &recovered_snap), expected_ids);
    assert_eq!(scan_ordered_rows(&rt, &recovered_snap), expected_ordered);
}
