use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::runtime::StorageRuntime;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WakeOutcome {
    Notified,
    TimedOut,
    Shutdown,
}

struct WakeState {
    notified: bool,
    shutdown: bool,
}

pub(crate) struct CompactorWake {
    state: Mutex<WakeState>,
    condvar: Condvar,
}

#[allow(dead_code)]
impl CompactorWake {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(WakeState {
                notified: false,
                shutdown: false,
            }),
            condvar: Condvar::new(),
        }
    }

    pub(crate) fn notify(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.notified = true;
        self.condvar.notify_one();
    }

    pub(crate) fn shutdown(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.shutdown = true;
        self.condvar.notify_all();
    }

    pub(crate) fn wait_timeout(&self, timeout: Duration) -> WakeOutcome {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.notified && !state.shutdown && !timeout.is_zero() {
            let deadline = Instant::now() + timeout;
            while !state.notified && !state.shutdown {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (guard, _) = self
                    .condvar
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                state = guard;
            }
        }
        if state.shutdown {
            return WakeOutcome::Shutdown;
        }
        if std::mem::replace(&mut state.notified, false) {
            WakeOutcome::Notified
        } else {
            WakeOutcome::TimedOut
        }
    }
}

pub(crate) struct SnapshotLease {
    version: u64,
    reclaimer: Arc<FileReclaimer>,
}

impl fmt::Debug for SnapshotLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnapshotLease")
            .field("version", &self.version)
            .finish()
    }
}

impl Drop for SnapshotLease {
    fn drop(&mut self) {
        self.reclaimer.release_version(self.version);
    }
}

struct ReclaimState {
    next_version: u64,
    live_versions: BTreeSet<u64>,
    retired: BTreeMap<u64, Vec<PathBuf>>,
    background_wake: Option<Arc<CompactorWake>>,
}

impl ReclaimState {
    fn has_eligible(&self) -> bool {
        let oldest_live = self.live_versions.first().copied();
        self.retired
            .first_key_value()
            .is_some_and(|(&v, _)| oldest_live.is_none_or(|min_v| v <= min_v))
    }

    fn take_eligible(&mut self) -> Vec<PathBuf> {
        let oldest_live = self.live_versions.first().copied();
        let mut eligible = Vec::new();
        while let Some(entry) = self.retired.first_entry() {
            if oldest_live.is_none_or(|min_v| *entry.key() <= min_v) {
                eligible.extend(entry.remove());
            } else {
                break;
            }
        }
        eligible
    }
}

pub(crate) struct FileReclaimer {
    runtime: Arc<StorageRuntime>,
    state: Mutex<ReclaimState>,
}

#[allow(dead_code)]
impl FileReclaimer {
    pub(crate) fn new(
        runtime: Arc<StorageRuntime>,
        background_wake: Option<Arc<CompactorWake>>,
    ) -> (Arc<Self>, Arc<SnapshotLease>) {
        let reclaimer = Arc::new(Self {
            runtime,
            state: Mutex::new(ReclaimState {
                next_version: 1,
                live_versions: BTreeSet::from([0]),
                retired: BTreeMap::new(),
                background_wake,
            }),
        });
        let initial_lease = Arc::new(SnapshotLease {
            version: 0,
            reclaimer: Arc::clone(&reclaimer),
        });
        (reclaimer, initial_lease)
    }

    pub(crate) fn advance(
        self: &Arc<Self>,
        retired_paths: impl IntoIterator<Item = PathBuf>,
    ) -> Arc<SnapshotLease> {
        let paths: Vec<PathBuf> = retired_paths.into_iter().collect();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let version = state.next_version;
        state.next_version = version
            .checked_add(1)
            .expect("compaction version counter overflow");
        state.live_versions.insert(version);
        let lease = Arc::new(SnapshotLease {
            version,
            reclaimer: Arc::clone(self),
        });
        if !paths.is_empty() {
            state.retired.insert(version, paths);
            self.finish_check(state);
        }
        lease
    }

    fn release_version(&self, version: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let was_oldest = state.live_versions.first() == Some(&version);
        state.live_versions.remove(&version);
        if !was_oldest {
            return;
        }
        self.finish_check(state);
    }

    pub(crate) fn drain_reclaimable(&self) -> usize {
        let paths = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.take_eligible()
        };
        self.reclaim_paths(paths)
    }

    pub(crate) fn set_background_inactive(&self) -> usize {
        let (old_wake, paths) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let old_wake = state.background_wake.take();
            let paths = state.take_eligible();
            (old_wake, paths)
        };
        drop(old_wake);
        self.reclaim_paths(paths)
    }

    fn finish_check(&self, mut state: MutexGuard<'_, ReclaimState>) {
        if let Some(wake) = state.background_wake.clone() {
            let notify = state.has_eligible();
            drop(state);
            if notify {
                wake.notify();
            }
        } else {
            let paths = state.take_eligible();
            drop(state);
            let _ = self.reclaim_paths(paths);
        }
    }

    fn reclaim_paths(&self, paths: Vec<PathBuf>) -> usize {
        let mut reclaimed = 0usize;
        for path in paths {
            self.runtime.evict_cached(&path);
            match std::fs::remove_file(&path) {
                Ok(()) => reclaimed += 1,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => reclaimed += 1,
                Err(_) => {}
            }
        }
        reclaimed
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::ordered::{KeyRange, scan_ordered_async};
    use crate::scan::{Predicate, Projection};
    use crate::stream::scan_parallel_async;
    use crate::table::{Snapshot, TableFile};
    use crate::test_util::sample_batch;
    use crate::write::write_tablefile;

    fn write_sample(rt: &StorageRuntime, dir: &Path, id: u64) -> TableFile {
        write_tablefile(rt, dir, id, sample_batch()).unwrap()
    }

    #[test]
    fn background_mode_pins_files_until_older_lease_drops_and_notifies_wake() {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let file1 = write_sample(&rt, dir.path(), 1);
        let file2 = write_sample(&rt, dir.path(), 2);

        rt.handle().block_on(async {
            rt.open_cached(&file1.path, file1.size_bytes).await.unwrap();
            rt.open_cached(&file2.path, file2.size_bytes).await.unwrap();
        });

        let wake = Arc::new(CompactorWake::new());
        let (reclaimer, lease0) = FileReclaimer::new(rt.clone(), Some(wake.clone()));
        let lease1 = reclaimer.advance([file1.path.clone()]);

        assert_eq!(reclaimer.drain_reclaimable(), 0);
        assert!(file1.path.exists());
        assert_eq!(wake.wait_timeout(Duration::ZERO), WakeOutcome::TimedOut);

        drop(lease0);
        assert_eq!(wake.wait_timeout(Duration::ZERO), WakeOutcome::Notified);
        assert!(file1.path.exists());

        assert_eq!(reclaimer.drain_reclaimable(), 1);
        assert!(!file1.path.exists());
        assert!(file2.path.exists());
        assert!(
            rt.handle()
                .block_on(rt.open_cached(&file1.path, file1.size_bytes))
                .is_err()
        );

        drop(lease1);
        assert_eq!(wake.wait_timeout(Duration::ZERO), WakeOutcome::TimedOut);

        wake.shutdown();
        assert_eq!(wake.wait_timeout(Duration::ZERO), WakeOutcome::Shutdown);
    }

    #[test]
    fn out_of_order_lease_drops_reclaim_only_versions_at_or_below_oldest_live() {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let file1 = write_sample(&rt, dir.path(), 1);
        let file2 = write_sample(&rt, dir.path(), 2);

        let wake = Arc::new(CompactorWake::new());
        let (reclaimer, lease0) = FileReclaimer::new(rt, Some(wake.clone()));
        let lease1 = reclaimer.advance([file1.path.clone()]);
        let lease2 = reclaimer.advance([file2.path.clone()]);

        drop(lease1);
        assert_eq!(wake.wait_timeout(Duration::ZERO), WakeOutcome::TimedOut);
        assert_eq!(reclaimer.drain_reclaimable(), 0);
        assert!(file1.path.exists());
        assert!(file2.path.exists());

        drop(lease0);
        assert_eq!(wake.wait_timeout(Duration::ZERO), WakeOutcome::Notified);
        assert_eq!(reclaimer.drain_reclaimable(), 2);
        assert!(!file1.path.exists());
        assert!(!file2.path.exists());

        drop(lease2);
    }

    #[test]
    fn inactive_background_reclaims_synchronously_on_last_blocking_lease_drop() {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let file1 = write_sample(&rt, dir.path(), 1);
        let file2 = write_sample(&rt, dir.path(), 2);

        let wake = Arc::new(CompactorWake::new());
        let (reclaimer, lease0) = FileReclaimer::new(rt, Some(wake.clone()));
        let lease1 = reclaimer.advance([file1.path.clone()]);
        let lease2 = reclaimer.advance([file2.path.clone()]);

        assert_eq!(reclaimer.set_background_inactive(), 0);
        assert!(file1.path.exists());
        assert!(file2.path.exists());

        drop(lease0);
        assert!(!file1.path.exists());
        assert!(file2.path.exists());
        assert_eq!(wake.wait_timeout(Duration::ZERO), WakeOutcome::TimedOut);

        drop(lease2);
        assert!(file2.path.exists());

        drop(lease1);
        assert!(!file2.path.exists());
    }

    #[test]
    fn advance_reclaims_immediately_when_no_older_lease_is_live() {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let file = write_sample(&rt, dir.path(), 1);

        let (reclaimer, lease0) = FileReclaimer::new(rt, None);
        drop(lease0);

        let _lease1 = reclaimer.advance([file.path.clone()]);
        assert!(!file.path.exists());
    }

    #[test]
    fn scan_handles_keep_snapshot_lease_alive_after_snapshot_drops() {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let file = write_sample(&rt, dir.path(), 1);
        let schema = sample_batch().schema();

        let (reclaimer, lease0) = FileReclaimer::new(rt.clone(), None);
        let _lease1 = reclaimer.advance([file.path.clone()]);

        let snap = Snapshot {
            version: 0,
            files: Arc::from([file.clone()]),
            schema: schema.clone(),
            sort_key: Arc::from([String::from("id")]),
            mem_batches: Arc::new([]),
            pin: Some(lease0),
        };

        let (scan_handle, ordered_handle) = rt.handle().block_on(async {
            let scan = scan_parallel_async(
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
                &Projection::new(["id"]),
                &Predicate::True,
                vec![KeyRange::full()],
            )
            .await
            .unwrap();
            (scan, ordered)
        });

        drop(snap);
        assert!(file.path.exists());

        let unordered_rows = rt.handle().block_on(async {
            let mut worker = scan_handle.worker();
            let mut total = 0usize;
            while let Some(batch) = worker.next_batch().await {
                total += batch.unwrap().num_rows();
            }
            total
        });
        assert_eq!(unordered_rows, 3);
        drop(scan_handle);
        assert!(file.path.exists());

        let ordered_rows = rt.handle().block_on(async {
            let mut worker = ordered_handle.take_worker(0).unwrap();
            let mut total = 0usize;
            while let Some(batch) = worker.next_batch().await {
                total += batch.unwrap().num_rows();
            }
            total
        });
        assert_eq!(ordered_rows, 3);

        drop(ordered_handle);
        assert!(!file.path.exists());
    }
}
