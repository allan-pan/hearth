use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(usize) + Sync + 'static));

// SAFETY: The target closure is `Sync`, and `WorkerPool::run` waits for every
// worker to finish before returning so the erased reference cannot dangle.
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

impl JobPtr {
    // SAFETY: Caller must guarantee the referent outlives every `call` made
    // through the returned `JobPtr`.
    unsafe fn from_ref(f: &(dyn Fn(usize) + Sync)) -> Self {
        Self(unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize) + Sync),
                *const (dyn Fn(usize) + Sync + 'static),
            >(f)
        })
    }

    // SAFETY: The referent passed to `from_ref` must still be alive.
    unsafe fn call(self, worker_id: usize) {
        unsafe { (*self.0)(worker_id) }
    }
}

struct PoolState {
    generation: u64,
    job: Option<JobPtr>,
    remaining: usize,
    panic: Option<Box<dyn Any + Send>>,
    shutdown: bool,
}

struct Shared {
    state: Mutex<PoolState>,
    work_ready: Condvar,
    work_done: Condvar,
}

pub struct WorkerPool {
    threads: usize,
    dispatch: Mutex<()>,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    pub fn new(threads: usize) -> Self {
        assert!(threads > 0, "pool must have at least one thread");
        let shared = Arc::new(Shared {
            state: Mutex::new(PoolState {
                generation: 0,
                job: None,
                remaining: 0,
                panic: None,
                shutdown: false,
            }),
            work_ready: Condvar::new(),
            work_done: Condvar::new(),
        });
        let mut pool = Self {
            threads,
            dispatch: Mutex::new(()),
            shared,
            handles: Vec::with_capacity(threads - 1),
        };
        for id in 1..threads {
            let shared = pool.shared.clone();
            let handle = thread::Builder::new()
                .name(format!("hearth-exec-{id}"))
                .spawn(move || worker_loop(id, shared))
                .unwrap();
            pool.handles.push(handle);
        }
        pool
    }

    pub fn run<F>(&self, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if self.threads == 1 {
            f(0);
            return;
        }
        let panic = {
            let _dispatch = self.dispatch.lock().unwrap();
            // SAFETY: `run` waits for every worker to finish before returning,
            // so `f` stays alive for the entire time workers can read `job`.
            let job = unsafe { JobPtr::from_ref(&f) };
            {
                let mut state = self.shared.state.lock().unwrap();
                state.generation = state.generation.wrapping_add(1);
                state.remaining = self.threads - 1;
                state.job = Some(job);
                state.panic = None;
            }
            self.shared.work_ready.notify_all();

            let result = catch_unwind(AssertUnwindSafe(|| f(0)));
            let mut state = self.shared.state.lock().unwrap();
            while state.remaining > 0 {
                state = self.shared.work_done.wait(state).unwrap();
            }
            state.job = None;
            state.panic.take().or_else(|| result.err())
        };
        if let Some(panic) = panic {
            resume_unwind(panic);
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap();
            state.shutdown = true;
        }
        self.shared.work_ready.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(worker_id: usize, shared: Arc<Shared>) {
    let mut seen_gen: u64 = 0;
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap();
            while state.generation == seen_gen && !state.shutdown {
                state = shared.work_ready.wait(state).unwrap();
            }
            if state.shutdown {
                break;
            }
            seen_gen = state.generation;
            state.job.expect("job should be set before waking workers")
        };
        // SAFETY: `WorkerPool::run` keeps the target closure alive until all
        // workers decrement `remaining` to zero.
        let mut panic = catch_unwind(AssertUnwindSafe(|| unsafe { job.call(worker_id) })).err();
        let notify_done = {
            let mut state = shared.state.lock().unwrap();
            if state.panic.is_none() {
                state.panic = panic.take();
            }
            state.remaining -= 1;
            state.remaining == 0
        };
        if notify_done {
            shared.work_done.notify_one();
        }
        drop(panic);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread::{self, ThreadId};

    use super::*;

    #[test]
    #[should_panic]
    fn panics_on_zero_threads() {
        let _ = WorkerPool::new(0);
    }

    #[test]
    fn single_thread_pool_runs_on_caller_without_spawning() {
        let pool = WorkerPool::new(1);
        let caller = thread::current().id();
        let ran = Mutex::new(Vec::new());
        pool.run(|id| {
            ran.lock().unwrap().push((id, thread::current().id()));
        });
        assert_eq!(*ran.lock().unwrap(), vec![(0, caller)]);
    }

    #[test]
    fn runs_all_workers_in_parallel_with_expected_names() {
        let threads = 4;
        let pool = WorkerPool::new(threads);
        let barrier = Barrier::new(threads);
        let seen = Mutex::new(Vec::new());

        pool.run(|worker_id| {
            // Proves all `threads` workers execute concurrently rather than sequentially.
            barrier.wait();
            let name = thread::current().name().map(String::from);
            seen.lock().unwrap().push((worker_id, name));
        });

        let mut seen = seen.into_inner().unwrap();
        seen.sort_by_key(|(id, _)| *id);
        let ids: Vec<usize> = seen.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![0, 1, 2, 3]);
        for (worker_id, name) in seen.into_iter().skip(1) {
            assert_eq!(
                name.as_deref(),
                Some(format!("hearth-exec-{worker_id}").as_str())
            );
        }
    }

    #[test]
    fn reuses_workers_across_multiple_dispatches() {
        let pool = WorkerPool::new(4);
        let first = Mutex::new(HashSet::<ThreadId>::new());
        let second = Mutex::new(HashSet::<ThreadId>::new());

        pool.run(|_| {
            first.lock().unwrap().insert(thread::current().id());
        });
        pool.run(|_| {
            second.lock().unwrap().insert(thread::current().id());
        });

        let first = first.into_inner().unwrap();
        let second = second.into_inner().unwrap();
        assert_eq!(first.len(), 4);
        assert_eq!(first, second);
    }

    #[test]
    fn serializes_concurrent_callers() {
        let pool = Arc::new(WorkerPool::new(3));
        let active_dispatches = Arc::new(AtomicUsize::new(0));
        let overlap_detected = Arc::new(AtomicBool::new(false));
        let total_runs = Arc::new(AtomicUsize::new(0));

        let callers: Vec<_> = (0..4)
            .map(|_| {
                let pool = pool.clone();
                let active = active_dispatches.clone();
                let overlap = overlap_detected.clone();
                let total = total_runs.clone();
                thread::spawn(move || {
                    for _ in 0..10 {
                        let barrier = Barrier::new(3);
                        pool.run(|worker_id| {
                            if worker_id == 0 && active.fetch_add(1, Ordering::SeqCst) != 0 {
                                overlap.store(true, Ordering::SeqCst);
                            }
                            barrier.wait();
                            total.fetch_add(1, Ordering::Relaxed);
                            barrier.wait();
                            if worker_id == 0 {
                                active.fetch_sub(1, Ordering::SeqCst);
                            }
                        });
                    }
                })
            })
            .collect();

        for caller in callers {
            caller.join().unwrap();
        }

        assert!(!overlap_detected.load(Ordering::SeqCst));
        assert_eq!(total_runs.load(Ordering::SeqCst), 4 * 10 * 3);
    }

    #[test]
    fn propagates_worker_panic_and_keeps_pool_usable() {
        let pool = WorkerPool::new(4);
        let finished_others = AtomicUsize::new(0);

        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run(|worker_id| {
                if worker_id == 2 {
                    panic!("worker boom");
                }
                finished_others.fetch_add(1, Ordering::SeqCst);
            });
        }));

        let payload = result.expect_err("worker panic should propagate");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        assert_eq!(msg, Some("worker boom"));
        assert_eq!(finished_others.load(Ordering::SeqCst), 3);

        let sum = AtomicUsize::new(0);
        pool.run(|worker_id| {
            sum.fetch_add(worker_id + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::SeqCst), 1 + 2 + 3 + 4);
    }

    #[test]
    fn propagates_caller_panic_after_waiting_for_background_workers() {
        let pool = WorkerPool::new(4);
        let finished_bg = AtomicUsize::new(0);

        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run(|worker_id| {
                if worker_id == 0 {
                    panic!("caller boom");
                }
                finished_bg.fetch_add(1, Ordering::SeqCst);
            });
        }));

        assert!(result.is_err());
        assert_eq!(finished_bg.load(Ordering::SeqCst), 3);

        let ran = AtomicUsize::new(0);
        pool.run(|_| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::SeqCst), 4);
    }
}
