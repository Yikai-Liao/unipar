// SPDX-License-Identifier: MIT
//! Spawned `'static` tasks, true-suspending `spawn_compute`, and shard-colocated `lanes`.

use core::future::Future;
use core::num::NonZeroUsize;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use core::task::{Context, Poll, Waker};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use crate::scheduler::UnifiedRuntime;
use crate::{Error, FaultKind, Result};

struct JoinState<T> {
    result: Option<Result<T>>,
    waker: Option<Waker>,
}

/// Handle awaiting the completion of a spawned async task or compute closure.
#[derive(Debug)]
#[must_use = "JoinHandle resolves the task output when `.await`ed"]
pub struct JoinHandle<T> {
    state: Arc<Mutex<JoinState<T>>>,
}

impl<T> core::fmt::Debug for JoinState<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JoinState")
            .field("ready", &self.result.is_some())
            .finish()
    }
}

impl<T> Future for JoinHandle<T> {
    type Output = Result<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(res) = guard.result.take() {
            Poll::Ready(res)
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

fn complete_join_state<T>(state: &Arc<Mutex<JoinState<T>>>, outcome: Result<T>) {
    let waker = {
        let mut guard = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.result = Some(outcome);
        guard.waker.take()
    };
    if let Some(w) = waker {
        w.wake();
    }
}

struct CatchUnwindFuture<F>(F);

impl<F: Future> Future for CatchUnwindFuture<F> {
    type Output = Result<F::Output>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: Structural pin projection of single-field tuple wrapper.
        let inner = unsafe { self.map_unchecked_mut(|s| &mut s.0) };
        match catch_unwind(AssertUnwindSafe(|| inner.poll(cx))) {
            Ok(Poll::Ready(val)) => Poll::Ready(Ok(val)),
            Ok(Poll::Pending) => Poll::Pending,
            Err(_) => Poll::Ready(Err(Error::new(FaultKind::Panicked))),
        }
    }
}

/// Spawns a `'static` future onto the unified work-stealing pool.
pub fn spawn<F>(future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    spawn_with_affinity(None, future)
}

/// Spawns a `'static` future pinned to `shard_index`'s affinity ring and mailbox.
pub fn spawn_on<F>(shard_index: usize, future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    spawn_with_affinity(Some(shard_index), future)
}

fn spawn_with_affinity<F>(affinity: Option<usize>, future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    let state = Arc::new(Mutex::new(JoinState {
        result: None,
        waker: None,
    }));
    let sink = Arc::clone(&state);
    UnifiedRuntime::spawn_global_detached(affinity, async move {
        let outcome = CatchUnwindFuture(future).await;
        complete_join_state(&sink, outcome);
    });
    JoinHandle { state }
}

/// Offloads a `'static + Send` compute closure onto the work-stealing pool as an awaitable task.
///
/// For zero-copy non-`'static` stack borrows inside an `async fn`, prefer [`crate::compute_in_place`].
pub fn spawn_compute<F, R>(f: F) -> JoinHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let state = Arc::new(Mutex::new(JoinState {
        result: None,
        waker: None,
    }));
    let sink = Arc::clone(&state);
    UnifiedRuntime::spawn_global_detached(None, async move {
        let outcome = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(val) => Ok(val),
            Err(_) => Err(Error::new(FaultKind::Panicked)),
        };
        complete_join_state(&sink, outcome);
    });
    JoinHandle { state }
}

/// Cooperatively yields execution once so queued sibling tasks on the active shard can progress.
pub fn yield_now() -> YieldNow {
    YieldNow { yielded: false }
}

/// Future returned by [`yield_now`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct YieldNow {
    yielded: bool,
}

impl Future for YieldNow {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.yielded {
            Poll::Ready(())
        } else {
            self.yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

/// Builder configuring co-located coroutine lane groups (`(lane / width) % workers`).
#[derive(Debug, Clone, Copy)]
#[must_use]
pub struct LanesBuilder {
    groups: usize,
    width: NonZeroUsize,
}

/// Creates a lane-group builder for `groups` logical groups (default co-location width `1`).
pub const fn lanes(groups: usize) -> LanesBuilder {
    LanesBuilder {
        groups,
        width: NonZeroUsize::MIN,
    }
}

impl LanesBuilder {
    /// Co-locates `width` coupled tasks (e.g., `2` for client + server or producer + consumer)
    /// onto the exact same worker shard (`group_id % worker_count`) via its zero-atomic `AffRing`.
    pub const fn colocate(mut self, width: NonZeroUsize) -> Self {
        self.width = width;
        self
    }

    /// Spawns `groups * width` tasks using uniform group-preserving shard placement
    /// with a single shared atomic completion counter (zero per-lane `JoinHandle` allocation).
    pub async fn try_for_each<F, Fut, E>(self, factory: F) -> core::result::Result<(), E>
    where
        F: Fn(usize, usize) -> Fut + Sync,
        Fut: Future<Output = core::result::Result<(), E>> + Send + 'static,
        E: From<Error> + Send + 'static,
    {
        struct CompletionGroup<E> {
            remaining: AtomicUsize,
            has_err: AtomicBool,
            first_err: Mutex<Option<E>>,
            parent_waker: Mutex<Option<Waker>>,
        }

        impl<E> CompletionGroup<E> {
            fn record_error(&self, err: E) {
                if !self.has_err.swap(true, Ordering::AcqRel) {
                    *self
                        .first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(err);
                }
            }

            #[inline]
            fn arrive(&self) {
                if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let w = self
                        .parent_waker
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    if let Some(waker) = w {
                        waker.wake();
                    }
                }
            }
        }

        struct WaitGroup<E>(Arc<CompletionGroup<E>>);
        impl<E> Future for WaitGroup<E> {
            type Output = core::result::Result<(), E>;

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                if self.0.remaining.load(Ordering::Acquire) == 0 {
                    let err = self
                        .0
                        .first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    return match err {
                        Some(e) => Poll::Ready(Err(e)),
                        None => Poll::Ready(Ok(())),
                    };
                }
                *self
                    .0
                    .parent_waker
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cx.waker().clone());
                if self.0.remaining.load(Ordering::Acquire) == 0 {
                    let err = self
                        .0
                        .first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    match err {
                        Some(e) => Poll::Ready(Err(e)),
                        None => Poll::Ready(Ok(())),
                    }
                } else {
                    Poll::Pending
                }
            }
        }

        let groups = self.groups;
        let width = self.width.get();
        let total = groups.saturating_mul(width);
        if total == 0 {
            return Ok(());
        }

        let rt = UnifiedRuntime::global();
        let workers = rt.worker_count();
        let group = Arc::new(CompletionGroup::<E> {
            remaining: AtomicUsize::new(total + 1),
            has_err: AtomicBool::new(false),
            first_err: Mutex::new(None),
            parent_waker: Mutex::new(None),
        });

        let spawn_group = |group_id: usize| {
            let shard_id = group_id % workers;
            for role_id in 0..width {
                let fut = factory(group_id, role_id);
                let g = Arc::clone(&group);
                UnifiedRuntime::spawn_global_detached(Some(shard_id), async move {
                    match CatchUnwindFuture(fut).await {
                        Ok(Ok(())) => {}
                        Ok(Err(app_err)) => g.record_error(app_err),
                        Err(rt_err) => g.record_error(E::from(rt_err)),
                    }
                    g.arrive();
                });
            }
        };

        if groups >= workers.saturating_mul(4) && workers > 1 {
            rt.parallel_for_chunks(workers, |shard_id| {
                let mut group_id = shard_id;
                while group_id < groups {
                    spawn_group(group_id);
                    group_id += workers;
                }
            });
        } else {
            for group_id in 0..groups {
                spawn_group(group_id);
            }
        }

        group.arrive();
        WaitGroup(group).await
    }
}
