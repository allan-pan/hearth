use std::future::{Future, poll_fn};
use std::pin::pin;
use std::sync::Arc;
use std::task::Poll;

use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};

use crate::error::EngineResult;

const MAX_TOTAL_PERMITS: usize = 1 << 20;

#[must_use = "callers must handle BarrierOutcome::Cancelled"]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BarrierOutcome {
    Proceed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BarrierState {
    Waiting { arrived: usize },
    LeaderRunning,
    Released,
    Cancelled,
}

pub(crate) struct CancelableBarrier {
    parties: usize,
    tx: watch::Sender<BarrierState>,
}

impl CancelableBarrier {
    pub(crate) fn new(parties: usize) -> Self {
        assert!(parties > 0, "CancelableBarrier requires at least one party");
        let (tx, _rx) = watch::channel(BarrierState::Waiting { arrived: 0 });
        Self { parties, tx }
    }

    #[cfg(test)]
    pub(crate) async fn wait(&self) -> BarrierOutcome {
        self.wait_and_run_leader(|| async { Ok(()) })
            .await
            .expect("no-op leader closure cannot fail")
    }

    pub(crate) async fn wait_and_run_leader<F, Fut>(
        &self,
        on_leader: F,
    ) -> EngineResult<BarrierOutcome>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = EngineResult<()>>,
    {
        enum Role {
            Follower,
            Leader,
            Cancelled,
            Overflow,
        }

        let mut role = Role::Follower;
        self.tx.send_if_modified(|state| {
            match state {
                BarrierState::Cancelled => {
                    role = Role::Cancelled;
                }
                BarrierState::Waiting { arrived } => {
                    *arrived += 1;
                    if *arrived == self.parties {
                        *state = BarrierState::LeaderRunning;
                        role = Role::Leader;
                    } else {
                        role = Role::Follower;
                    }
                }
                BarrierState::LeaderRunning | BarrierState::Released => {
                    role = Role::Overflow;
                }
            }
            false
        });

        match role {
            Role::Overflow => panic!("CancelableBarrier received more arrivals than parties"),
            Role::Cancelled => Ok(BarrierOutcome::Cancelled),
            Role::Leader => {
                let guard = CancelGuard::new(self);
                let mut rx = self.tx.subscribe();
                let mut leader_fut = pin!(on_leader());
                let mut cancel_fut = pin!(rx.wait_for(|s| matches!(s, BarrierState::Cancelled)));
                let completed = poll_fn(|cx| {
                    if let Poll::Ready(res) = leader_fut.as_mut().poll(cx) {
                        return Poll::Ready(res.map(|()| true));
                    }
                    if cancel_fut.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(Ok(false));
                    }
                    Poll::Pending
                })
                .await?;
                if completed {
                    Ok(guard.release())
                } else {
                    guard.disarm();
                    Ok(BarrierOutcome::Cancelled)
                }
            }
            Role::Follower => {
                let guard = CancelGuard::new(self);
                let mut rx = self.tx.subscribe();
                let final_state = *rx
                    .wait_for(|state| {
                        matches!(state, BarrierState::Released | BarrierState::Cancelled)
                    })
                    .await
                    .expect("barrier sender outlives follower wait");
                guard.disarm();
                Ok(match final_state {
                    BarrierState::Released => BarrierOutcome::Proceed,
                    BarrierState::Cancelled => BarrierOutcome::Cancelled,
                    BarrierState::Waiting { .. } | BarrierState::LeaderRunning => unreachable!(),
                })
            }
        }
    }

    pub(crate) fn cancel(&self) {
        self.tx.send_if_modified(|state| {
            if matches!(state, BarrierState::Released | BarrierState::Cancelled) {
                false
            } else {
                *state = BarrierState::Cancelled;
                true
            }
        });
    }
}

struct CancelGuard<'a> {
    barrier: &'a CancelableBarrier,
    active: bool,
}

impl<'a> CancelGuard<'a> {
    fn new(barrier: &'a CancelableBarrier) -> Self {
        Self {
            barrier,
            active: true,
        }
    }

    fn disarm(mut self) {
        self.active = false;
    }

    fn release(mut self) -> BarrierOutcome {
        self.active = false;
        let mut released = false;
        self.barrier.tx.send_if_modified(|state| {
            if matches!(state, BarrierState::LeaderRunning) {
                *state = BarrierState::Released;
                released = true;
                true
            } else {
                false
            }
        });
        if released {
            BarrierOutcome::Proceed
        } else {
            BarrierOutcome::Cancelled
        }
    }
}

impl Drop for CancelGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.barrier.cancel();
        }
    }
}

#[must_use = "dropping DrainPermit immediately releases the reserved budget"]
#[derive(Debug)]
pub(crate) struct DrainPermit {
    _permit: OwnedSemaphorePermit,
}

#[derive(Clone, Copy)]
struct BudgetScale {
    limit_bytes: usize,
    unit_bytes: usize,
    total_permits: u32,
}

impl BudgetScale {
    fn new(limit_bytes: usize) -> Self {
        assert!(limit_bytes > 0, "DrainBudget memory_limit must be > 0");
        let unit_bytes = limit_bytes.div_ceil(MAX_TOTAL_PERMITS);
        let total_permits = (limit_bytes / unit_bytes) as u32;
        Self {
            limit_bytes,
            unit_bytes,
            total_permits,
        }
    }

    fn permits_for(self, bytes: usize) -> u32 {
        if bytes == 0 {
            return 0;
        }
        bytes
            .div_ceil(self.unit_bytes)
            .clamp(1, self.total_permits as usize) as u32
    }
}

pub(crate) struct DrainBudget {
    semaphore: Arc<Semaphore>,
    scale: Option<BudgetScale>,
}

impl DrainBudget {
    pub(crate) fn new(memory_limit: Option<usize>) -> Self {
        let scale = memory_limit.map(BudgetScale::new);
        let permits = scale.map_or(0, |s| s.total_permits as usize);
        Self {
            semaphore: Arc::new(Semaphore::new(permits)),
            scale,
        }
    }

    pub(crate) fn memory_limit(&self) -> Option<usize> {
        self.scale.map(|s| s.limit_bytes)
    }

    pub(crate) fn fits_single_chunk(&self, needed_bytes: usize) -> bool {
        self.scale.is_none_or(|s| needed_bytes <= s.limit_bytes)
    }

    #[cfg(test)]
    pub(crate) fn is_cancelled(&self) -> bool {
        self.semaphore.is_closed()
    }

    pub(crate) async fn acquire(&self, bytes: usize) -> Option<DrainPermit> {
        let permits = self.scale.map_or(0, |s| s.permits_for(bytes));
        self.acquire_permits(permits).await
    }

    pub(crate) async fn acquire_all(&self) -> Option<DrainPermit> {
        let permits = self.scale.map_or(0, |s| s.total_permits);
        self.acquire_permits(permits).await
    }

    async fn acquire_permits(&self, permits: u32) -> Option<DrainPermit> {
        let permit = self
            .semaphore
            .clone()
            .acquire_many_owned(permits)
            .await
            .ok()?;
        Some(DrainPermit { _permit: permit })
    }

    pub(crate) fn cancel(&self) {
        self.semaphore.close();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::{Context, Waker};

    use storage::runtime::StorageRuntime;
    use tokio::task::JoinSet;

    use super::*;
    use crate::error::EngineError;

    fn test_runtime() -> Arc<StorageRuntime> {
        Arc::new(StorageRuntime::new(4).unwrap())
    }

    fn arrived_count(barrier: &CancelableBarrier) -> usize {
        match *barrier.tx.borrow() {
            BarrierState::Waiting { arrived } => arrived,
            _ => barrier.parties,
        }
    }

    #[test]
    fn barrier_single_and_multi_party_leader_gates_followers() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let single = CancelableBarrier::new(1);
            let ran = AtomicUsize::new(0);
            let outcome = single
                .wait_and_run_leader(|| async {
                    ran.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(outcome, BarrierOutcome::Proceed);
            assert_eq!(ran.load(Ordering::Relaxed), 1);

            let barrier = Arc::new(CancelableBarrier::new(4));
            let leader_calls = Arc::new(AtomicUsize::new(0));
            let leader_done = Arc::new(AtomicBool::new(false));
            let (entered_tx, mut entered_rx) = watch::channel(false);
            let (gate_tx, gate_rx) = watch::channel(false);

            let mut set = JoinSet::new();
            for _ in 0..4 {
                let barrier = barrier.clone();
                let leader_calls = leader_calls.clone();
                let leader_done = leader_done.clone();
                let entered_tx = entered_tx.clone();
                let mut gate_rx = gate_rx.clone();
                set.spawn(async move {
                    let outcome = barrier
                        .wait_and_run_leader(|| async {
                            leader_calls.fetch_add(1, Ordering::SeqCst);
                            entered_tx.send_replace(true);
                            let _ = gate_rx.wait_for(|&open| open).await;
                            leader_done.store(true, Ordering::Release);
                            Ok(())
                        })
                        .await
                        .unwrap();
                    assert!(leader_done.load(Ordering::Acquire));
                    outcome
                });
            }

            entered_rx.wait_for(|&v| v).await.unwrap();
            gate_tx.send_replace(true);

            let mut outcomes = Vec::new();
            while let Some(res) = set.join_next().await {
                outcomes.push(res.unwrap());
            }
            assert_eq!(outcomes, vec![BarrierOutcome::Proceed; 4]);
            assert_eq!(leader_calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn barrier_wait_and_terminal_release_on_late_cancel() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let barrier = Arc::new(CancelableBarrier::new(3));
            let mut set = JoinSet::new();
            for _ in 0..3 {
                let barrier = barrier.clone();
                set.spawn(async move { barrier.wait().await });
            }
            let mut outcomes = Vec::new();
            while let Some(res) = set.join_next().await {
                outcomes.push(res.unwrap());
            }
            assert_eq!(outcomes, vec![BarrierOutcome::Proceed; 3]);

            let post_cancel = Arc::new(CancelableBarrier::new(2));
            let follower_barrier = post_cancel.clone();
            let follower = tokio::spawn(async move { follower_barrier.wait().await });
            while arrived_count(&post_cancel) < 1 {
                tokio::task::yield_now().await;
            }
            let leader_out = post_cancel.wait().await;
            post_cancel.cancel();
            assert_eq!(leader_out, BarrierOutcome::Proceed);
            assert_eq!(follower.await.unwrap(), BarrierOutcome::Proceed);
        });
    }

    #[test]
    fn barrier_cancel_before_and_during_wait_skips_leader() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let pre = CancelableBarrier::new(2);
            pre.cancel();
            let ran = AtomicUsize::new(0);
            let outcome = pre
                .wait_and_run_leader(|| async {
                    ran.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(outcome, BarrierOutcome::Cancelled);
            assert_eq!(ran.load(Ordering::Relaxed), 0);

            let barrier = Arc::new(CancelableBarrier::new(4));
            let leader_calls = Arc::new(AtomicUsize::new(0));
            let mut set = JoinSet::new();
            for _ in 0..3 {
                let barrier = barrier.clone();
                let leader_calls = leader_calls.clone();
                set.spawn(async move {
                    barrier
                        .wait_and_run_leader(|| async {
                            leader_calls.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        })
                        .await
                        .unwrap()
                });
            }

            while arrived_count(&barrier) < 3 {
                tokio::task::yield_now().await;
            }
            barrier.cancel();

            while let Some(res) = set.join_next().await {
                assert_eq!(res.unwrap(), BarrierOutcome::Cancelled);
            }
            let late = barrier
                .wait_and_run_leader(|| async {
                    leader_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(late, BarrierOutcome::Cancelled);
            assert_eq!(leader_calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn barrier_leader_error_and_panic_wake_followers() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let err_barrier = Arc::new(CancelableBarrier::new(3));
            let mut set = JoinSet::new();
            for _ in 0..3 {
                let barrier = err_barrier.clone();
                set.spawn(async move {
                    barrier
                        .wait_and_run_leader(|| async {
                            Err(EngineError::Execution("leader failed".to_string()))
                        })
                        .await
                });
            }
            let mut errs = 0;
            let mut cancelled = 0;
            while let Some(res) = set.join_next().await {
                match res.unwrap() {
                    Err(_) => errs += 1,
                    Ok(BarrierOutcome::Cancelled) => cancelled += 1,
                    Ok(BarrierOutcome::Proceed) => panic!("unexpected Proceed on leader error"),
                }
            }
            assert_eq!(errs, 1);
            assert_eq!(cancelled, 2);

            let panic_barrier = Arc::new(CancelableBarrier::new(2));
            let pb_follower = panic_barrier.clone();
            let follower = tokio::spawn(async move { pb_follower.wait().await });
            while arrived_count(&panic_barrier) < 1 {
                tokio::task::yield_now().await;
            }
            let pb_leader = panic_barrier.clone();
            async fn panicking_leader() -> EngineResult<()> {
                panic!("leader boom");
            }
            let leader =
                tokio::spawn(async move { pb_leader.wait_and_run_leader(panicking_leader).await });
            assert!(leader.await.unwrap_err().is_panic());
            assert_eq!(follower.await.unwrap(), BarrierOutcome::Cancelled);
        });
    }

    #[test]
    fn barrier_cancel_interrupts_suspended_leader_and_drop_guards_wake_peers() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let interrupt_barrier = Arc::new(CancelableBarrier::new(2));
            let (entered_tx, mut entered_rx) = watch::channel(false);
            let ib_follower = interrupt_barrier.clone();
            let follower = tokio::spawn(async move { ib_follower.wait().await });
            while arrived_count(&interrupt_barrier) < 1 {
                tokio::task::yield_now().await;
            }
            let ib_leader = interrupt_barrier.clone();
            let leader = tokio::spawn(async move {
                ib_leader
                    .wait_and_run_leader(|| async {
                        entered_tx.send_replace(true);
                        std::future::pending::<EngineResult<()>>().await
                    })
                    .await
            });
            entered_rx.wait_for(|&v| v).await.unwrap();
            interrupt_barrier.cancel();
            assert_eq!(leader.await.unwrap().unwrap(), BarrierOutcome::Cancelled);
            assert_eq!(follower.await.unwrap(), BarrierOutcome::Cancelled);

            let drop_leader_barrier = Arc::new(CancelableBarrier::new(2));
            let (l_entered_tx, mut l_entered_rx) = watch::channel(false);
            let dlb_follower = drop_leader_barrier.clone();
            let dl_follower = tokio::spawn(async move { dlb_follower.wait().await });
            while arrived_count(&drop_leader_barrier) < 1 {
                tokio::task::yield_now().await;
            }
            let dlb_leader = drop_leader_barrier.clone();
            let dl_leader = tokio::spawn(async move {
                dlb_leader
                    .wait_and_run_leader(|| async {
                        l_entered_tx.send_replace(true);
                        std::future::pending::<EngineResult<()>>().await
                    })
                    .await
            });
            l_entered_rx.wait_for(|&v| v).await.unwrap();
            dl_leader.abort();
            let _ = dl_leader.await;
            assert_eq!(dl_follower.await.unwrap(), BarrierOutcome::Cancelled);

            let drop_follower_barrier = Arc::new(CancelableBarrier::new(3));
            let df_a = drop_follower_barrier.clone();
            let df_b = drop_follower_barrier.clone();
            let aborted_follower = tokio::spawn(async move { df_a.wait().await });
            let peer_follower = tokio::spawn(async move { df_b.wait().await });
            while arrived_count(&drop_follower_barrier) < 2 {
                tokio::task::yield_now().await;
            }
            aborted_follower.abort();
            let _ = aborted_follower.await;
            assert_eq!(peer_follower.await.unwrap(), BarrierOutcome::Cancelled);
            let third_ran = AtomicUsize::new(0);
            let third_out = drop_follower_barrier
                .wait_and_run_leader(|| async {
                    third_ran.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(third_out, BarrierOutcome::Cancelled);
            assert_eq!(third_ran.load(Ordering::Relaxed), 0);

            let sync_cancel_barrier = Arc::new(CancelableBarrier::new(1));
            let sc = sync_cancel_barrier.clone();
            let outcome = sync_cancel_barrier
                .wait_and_run_leader(|| async move {
                    sc.cancel();
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(outcome, BarrierOutcome::Cancelled);
        });
    }

    #[test]
    #[should_panic(expected = "at least one party")]
    fn barrier_rejects_zero_parties() {
        let _ = CancelableBarrier::new(0);
    }

    #[test]
    #[should_panic(expected = "more arrivals than parties")]
    fn barrier_rejects_overflow_arrival() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let barrier = CancelableBarrier::new(1);
            assert_eq!(barrier.wait().await, BarrierOutcome::Proceed);
            let _ = barrier.wait().await;
        });
    }

    #[test]
    fn drain_budget_unlimited_and_extreme_scales() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let unlimited = DrainBudget::new(None);
            assert_eq!(unlimited.memory_limit(), None);
            assert!(unlimited.fits_single_chunk(usize::MAX));
            assert!(!unlimited.is_cancelled());
            let p1 = unlimited.acquire(usize::MAX).await.unwrap();
            let p2 = unlimited.acquire_all().await.unwrap();
            drop((p1, p2));
            unlimited.cancel();
            assert!(unlimited.is_cancelled());
            assert!(unlimited.acquire(0).await.is_none());
            assert!(unlimited.acquire(1024).await.is_none());
            assert!(unlimited.acquire_all().await.is_none());

            let tiny = DrainBudget::new(Some(1));
            assert!(tiny.acquire(1).await.is_some());
            assert!(tiny.acquire(1024 * 1024).await.is_some());

            let unaligned_large = DrainBudget::new(Some(MAX_TOTAL_PERMITS + 1));
            let half = unaligned_large
                .acquire(MAX_TOTAL_PERMITS / 2 + 1)
                .await
                .unwrap();
            let mut cx = Context::from_waker(Waker::noop());
            let mut second = pin!(unaligned_large.acquire(MAX_TOTAL_PERMITS / 2 + 1));
            assert!(second.as_mut().poll(&mut cx).is_pending());
            drop(half);
            assert!(second.await.is_some());

            let huge = DrainBudget::new(Some(usize::MAX));
            assert!(huge.acquire(usize::MAX).await.is_some());
        });
    }

    #[test]
    fn drain_budget_enforces_limits_full_grants_cancellation_and_waiter_drop() {
        let rt = test_runtime();
        rt.handle().block_on(async {
            let mut cx = Context::from_waker(Waker::noop());

            let unaligned = DrainBudget::new(Some(5_000));
            let u1 = unaligned.acquire(4_096).await.unwrap();
            {
                let mut u2 = pin!(unaligned.acquire(4_096));
                assert!(u2.as_mut().poll(&mut cx).is_pending());
                drop(u1);
                let u2_permit = u2.await.unwrap();
                drop(u2_permit);
            }

            let budget = DrainBudget::new(Some(64 * 1024));
            assert_eq!(budget.memory_limit(), Some(64 * 1024));
            assert!(budget.fits_single_chunk(64 * 1024));
            assert!(!budget.fits_single_chunk(64 * 1024 + 1));
            let _zero = budget.acquire(0).await.unwrap();

            let p1 = budget.acquire(32 * 1024).await.unwrap();
            let p2 = budget.acquire(32 * 1024).await.unwrap();

            {
                let mut dropped_waiter = pin!(budget.acquire(32 * 1024));
                assert!(dropped_waiter.as_mut().poll(&mut cx).is_pending());
            }

            let mut waiter = pin!(budget.acquire(32 * 1024));
            assert!(waiter.as_mut().poll(&mut cx).is_pending());
            drop(p1);
            let p3 = waiter.await.unwrap();

            let mut all_waiter = pin!(budget.acquire_all());
            assert!(all_waiter.as_mut().poll(&mut cx).is_pending());
            drop(p2);
            assert!(all_waiter.as_mut().poll(&mut cx).is_pending());
            drop(p3);
            let all_permit = all_waiter.await.unwrap();

            let mut cancelled_shared = pin!(budget.acquire(16 * 1024));
            let mut cancelled_all = pin!(budget.acquire_all());
            assert!(cancelled_shared.as_mut().poll(&mut cx).is_pending());
            assert!(cancelled_all.as_mut().poll(&mut cx).is_pending());
            budget.cancel();
            assert!(cancelled_shared.await.is_none());
            assert!(cancelled_all.await.is_none());
            assert!(budget.acquire(0).await.is_none());
            drop(all_permit);
        });
    }

    #[test]
    #[should_panic(expected = "memory_limit must be > 0")]
    fn drain_budget_rejects_zero_limit() {
        let _ = DrainBudget::new(Some(0));
    }
}
