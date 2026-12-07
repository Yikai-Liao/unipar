// SPDX-License-Identifier: MIT
//! Monotonic timers and deadline-inheriting timeouts backed by per-shard 4-ary heaps.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};
use std::time::Duration;

use crate::error::Elapsed;
use crate::poller::{ShardPoller, monotonic_now_ns};
use crate::scheduler::{
    current_inherited_deadline_ns, with_current_or_global_poller, with_tightened_deadline,
};

fn deadline_after(duration: Duration) -> u64 {
    let delta = duration.as_nanos();
    let capped = if delta > u128::from(u64::MAX / 2) {
        u64::MAX / 2
    } else {
        delta as u64
    };
    monotonic_now_ns().saturating_add(capped)
}

/// Future returned by [`sleep`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct Sleep {
    deadline_ns: u64,
    registered: bool,
}

impl Future for Sleep {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if monotonic_now_ns() >= self.deadline_ns {
            return Poll::Ready(());
        }
        let dl = self.deadline_ns;
        let waker = cx.waker().clone();
        self.registered = true;
        with_current_or_global_poller(|poller| poller.submit_timer(dl, waker));
        if monotonic_now_ns() >= dl {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

/// Sleeps until `duration` has elapsed on the active shard's 4-ary timer heap.
pub fn sleep(duration: Duration) -> Sleep {
    Sleep {
        deadline_ns: deadline_after(duration),
        registered: false,
    }
}

/// Future returned by [`timeout`], enforcing monotonic deadline inheritance (`min(parent, child)`).
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct Timeout<F> {
    future: F,
    deadline_ns: u64,
    timer_armed: bool,
}

impl<F: Future> Future for Timeout<F> {
    type Output = core::result::Result<F::Output, Elapsed>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let effective_dl = self.deadline_ns.min(current_inherited_deadline_ns());
        // SAFETY: Pin projection moves neither `future` nor `Timeout`; scalar fields are `Unpin`.
        let (inner, timer_armed) = unsafe {
            let this = self.get_unchecked_mut();
            (Pin::new_unchecked(&mut this.future), &mut this.timer_armed)
        };

        let inner_poll = with_tightened_deadline(effective_dl, || inner.poll(cx));
        if let Poll::Ready(output) = inner_poll {
            return Poll::Ready(Ok(output));
        }

        if monotonic_now_ns() >= effective_dl {
            return Poll::Ready(Err(Elapsed::new()));
        }

        if !*timer_armed {
            *timer_armed = true;
            let waker = cx.waker().clone();
            with_current_or_global_poller(|poller| poller.submit_timer(effective_dl, waker));
            if monotonic_now_ns() >= effective_dl {
                return Poll::Ready(Err(Elapsed::new()));
            }
        }
        Poll::Pending
    }
}

/// Wraps `future` in a monotonic deadline that automatically tightens (`min(parent, child)`)
/// any nested [`Timeout`] scopes.
pub fn timeout<F: Future>(duration: Duration, future: F) -> Timeout<F> {
    Timeout {
        future,
        deadline_ns: deadline_after(duration),
        timer_armed: false,
    }
}
