// SPDX-License-Identifier: MIT
//! Platform-agnostic speculative readiness poller and 4-ary unified timer heap.
//!
//! Combines Unipar's three-stage generation-aligned user-space readiness pipeline
//! (`Fresh -> Aged -> Cold -> KernelArmed`), a C11 `AcqRel` atomic park/wake gate
//! (`wake_state`), an atomic earliest-deadline cache (`next_deadline_ns`), a 4-ary
//! timer min-heap, and OS readiness multiplexing (`poll(2)` on Unix, condvar elsewhere).

use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use core::task::Waker;
use std::io::{Read as _, Write as _};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::fd::AsRawFd as _;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

/// Monotonic nanosecond clock anchored to a lazy process-wide epoch.
#[must_use]
pub fn monotonic_now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let base = EPOCH.get_or_init(Instant::now);
    let elapsed = base.elapsed().as_nanos();
    if elapsed >= u128::from(u64::MAX - 1) {
        u64::MAX - 1
    } else {
        elapsed as u64
    }
}

/// Sentinel indicating no timer is currently armed on a shard.
pub const NO_DEADLINE_NS: u64 = u64::MAX;

const WAKE_IDLE: u32 = 0;
const WAKE_PARKED: u32 = 1;
const WAKE_NOTIFIED: u32 = 2;

/// Readiness direction requested for a registered descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interest {
    /// Readable (`POLLIN`).
    Readable,
    /// Writable (`POLLOUT`).
    Writable,
}

/// User-space speculative I/O generation stage before OS multiplexer blocking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeStage {
    /// Newly yielded `WouldBlock` waiter awaiting same-generation local peer progress.
    Fresh,
    /// Survived one queue generation; re-probed once more in user space.
    Aged,
    /// Survived two generations; eligible for blocking OS multiplexer promotion.
    Cold,
    /// Armed inside the OS readiness multiplexer (`poll(2)`).
    KernelArmed,
}

impl SpeculativeStage {
    /// Maps consecutive `WouldBlock` miss count (`0, 1, 2+`) onto speculative stages.
    #[must_use]
    pub const fn from_misses(misses: u8) -> Self {
        match misses {
            0 => Self::Fresh,
            1 => Self::Aged,
            _ => Self::KernelArmed,
        }
    }
}

#[cfg(unix)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

#[cfg(unix)]
const POLLIN: i16 = 0x0001;
#[cfg(unix)]
const POLLOUT: i16 = 0x0004;
#[cfg(unix)]
const POLLERR: i16 = 0x0008;
#[cfg(unix)]
const POLLHUP: i16 = 0x0010;
#[cfg(unix)]
const POLLNVAL: i16 = 0x0020;

#[cfg(unix)]
unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: u32, timeout: i32) -> i32;
}

#[cfg(unix)]
fn interest_mask(interest: Interest) -> i16 {
    match interest {
        Interest::Readable => POLLIN,
        Interest::Writable => POLLOUT,
    }
}

/// Abstract per-shard poller contract matching `unipar::detail::shard_poller`.
pub trait ShardPoller: Send + Sync {
    /// Lock-free earliest timer deadline in monotonic nanoseconds (`None` if empty).
    fn next_timer_deadline_ns(&self) -> Option<u64>;

    /// Arms a timer `waker` at `deadline_ns` inside the shard's 4-ary timer heap.
    fn submit_timer(&self, deadline_ns: u64, waker: Waker);

    /// Registers a one-shot descriptor readiness waiter (`Fresh` speculative stage).
    fn register_io(&self, raw_fd: i32, interest: Interest, waker: Waker);

    /// Deregisters all pending waiters for `raw_fd` prior to descriptor closure.
    fn deregister_io(&self, raw_fd: i32);

    /// Sweeps expired timers in user space without issuing kernel multiplexer syscalls.
    fn sweep_timers(&self, now_ns: u64) -> usize;

    /// Advances the `Fresh -> Aged -> KernelArmed` speculative user-space I/O pipeline.
    fn sweep_user_space(&self, allow_kernel_promote: bool) -> usize;

    /// Multiplexes kernel I/O readiness and timer expiration up to `max_block`.
    fn poll(&self, max_block: Option<Duration>) -> usize;

    /// Wakes a parked shard poller from any thread.
    fn wake(&self);
}

struct TimerEntry {
    deadline_ns: u64,
    seq: u64,
    waker: Waker,
}

/// Cache-friendly 4-ary min-heap (`d = 4`) matching `unified_timer_heap` in C++.
struct QuaternaryTimerHeap {
    nodes: Vec<TimerEntry>,
    next_seq: u64,
}

impl QuaternaryTimerHeap {
    const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            next_seq: 0,
        }
    }

    fn peek_deadline(&self) -> u64 {
        self.nodes.first().map_or(NO_DEADLINE_NS, |e| e.deadline_ns)
    }

    fn push(&mut self, deadline_ns: u64, waker: Waker) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let idx = self.nodes.len();
        self.nodes.push(TimerEntry {
            deadline_ns,
            seq,
            waker,
        });
        self.sift_up(idx);
    }

    fn pop_expired(&mut self, now_ns: u64) -> Option<Waker> {
        let first = self.nodes.first()?;
        if first.deadline_ns > now_ns {
            return None;
        }
        let last = self.nodes.pop()?;
        if self.nodes.is_empty() {
            return Some(last.waker);
        }
        let popped = core::mem::replace(&mut self.nodes[0], last);
        self.sift_down(0);
        Some(popped.waker)
    }

    fn precedes(a: &TimerEntry, b: &TimerEntry) -> bool {
        (a.deadline_ns, a.seq) < (b.deadline_ns, b.seq)
    }

    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) / 4;
            if Self::precedes(&self.nodes[idx], &self.nodes[parent]) {
                self.nodes.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.nodes.len();
        loop {
            let first_child = idx.saturating_mul(4).saturating_add(1);
            if first_child >= len {
                break;
            }
            let last_child = (first_child + 4).min(len);
            let mut smallest = first_child;
            for child in (first_child + 1)..last_child {
                if Self::precedes(&self.nodes[child], &self.nodes[smallest]) {
                    smallest = child;
                }
            }
            if Self::precedes(&self.nodes[smallest], &self.nodes[idx]) {
                self.nodes.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
}

struct IoWaiter {
    raw_fd: i32,
    interest: Interest,
    stage: SpeculativeStage,
    waker: Waker,
}

struct PollerState {
    timers: QuaternaryTimerHeap,
    waiters: Vec<IoWaiter>,
    #[cfg(unix)]
    pfds_scratch: Vec<PollFd>,
}

/// Default per-shard poller combining 4-ary timers, 3-stage user-space speculative
/// readiness, lock-free `wake_state` parking, and OS `poll(2)` multiplexing.
pub struct DefaultShardPoller {
    next_deadline_ns: AtomicU64,
    waiter_count: AtomicUsize,
    wake_state: AtomicU32,
    state: Mutex<PollerState>,
    #[cfg(unix)]
    wake_rx: UnixStream,
    #[cfg(unix)]
    wake_tx: UnixStream,
    #[cfg(not(unix))]
    cv: std::sync::Condvar,
}

impl core::fmt::Debug for DefaultShardPoller {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DefaultShardPoller")
            .field("next_deadline_ns", &self.next_timer_deadline_ns())
            .field("waiter_count", &self.waiter_count.load(Ordering::Relaxed))
            .finish()
    }
}

impl Default for DefaultShardPoller {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultShardPoller {
    /// Creates an initialized shard poller with its non-blocking self-wake channel.
    #[must_use]
    pub fn new() -> Self {
        #[cfg(unix)]
        let (wake_rx, wake_tx) = {
            let (rx, tx) = UnixStream::pair().expect("failed to create poller wake socketpair");
            rx.set_nonblocking(true)
                .expect("failed to configure non-blocking wake_rx");
            tx.set_nonblocking(true)
                .expect("failed to configure non-blocking wake_tx");
            (rx, tx)
        };

        Self {
            next_deadline_ns: AtomicU64::new(NO_DEADLINE_NS),
            waiter_count: AtomicUsize::new(0),
            wake_state: AtomicU32::new(WAKE_IDLE),
            state: Mutex::new(PollerState {
                timers: QuaternaryTimerHeap::new(),
                waiters: Vec::new(),
                #[cfg(unix)]
                pfds_scratch: Vec::new(),
            }),
            #[cfg(unix)]
            wake_rx,
            #[cfg(unix)]
            wake_tx,
            #[cfg(not(unix))]
            cv: std::sync::Condvar::new(),
        }
    }

    /// Arms `WAKE_PARKED` via an `AcqRel` swap prior to the worker's final queue recheck.
    pub(crate) fn prepare_park(&self) {
        self.wake_state.swap(WAKE_PARKED, Ordering::AcqRel);
    }

    /// Disarms `WAKE_PARKED` and drains any wake byte written while parked.
    pub(crate) fn abort_park(&self) {
        let prev = self.wake_state.swap(WAKE_IDLE, Ordering::AcqRel);
        #[cfg(unix)]
        if (prev & (WAKE_PARKED | WAKE_NOTIFIED)) == (WAKE_PARKED | WAKE_NOTIFIED) {
            self.drain_wake_pipe();
        }
    }

    /// Registers an I/O waiter at an explicit speculative stage (`Fresh`, `Aged`, or `KernelArmed`),
    /// skipping cross-thread wake signaling when invoked from the owning shard itself.
    pub(crate) fn register_io_staged(
        &self,
        raw_fd: i32,
        interest: Interest,
        stage: SpeculativeStage,
        waker: Waker,
        is_local_shard: bool,
    ) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard
            .waiters
            .iter_mut()
            .find(|w| w.raw_fd == raw_fd && w.interest == interest)
        {
            existing.stage = stage;
            if !existing.waker.will_wake(&waker) {
                existing.waker = waker;
            }
        } else {
            guard.waiters.push(IoWaiter {
                raw_fd,
                interest,
                stage,
                waker,
            });
            self.waiter_count
                .store(guard.waiters.len(), Ordering::Release);
        }
        drop(guard);
        if !is_local_shard {
            self.wake();
        }
    }

    #[cfg(unix)]
    fn drain_wake_pipe(&self) {
        let mut buf = [0u8; 64];
        let mut rx = &self.wake_rx;
        while let Ok(n) = rx.read(&mut buf) {
            if n == 0 {
                break;
            }
        }
    }

    #[cfg(unix)]
    fn poll_os_fds(&self, timeout_ms: i32) -> usize {
        let mut pfds = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut scratch = core::mem::take(&mut guard.pfds_scratch);
            scratch.clear();
            scratch.reserve(guard.waiters.len() + 1);
            scratch.push(PollFd {
                fd: self.wake_rx.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
            for w in &mut guard.waiters {
                w.stage = SpeculativeStage::KernelArmed;
                scratch.push(PollFd {
                    fd: w.raw_fd,
                    events: interest_mask(w.interest),
                    revents: 0,
                });
            }
            scratch
        };

        if timeout_ms == 0 && pfds.len() <= 1 {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pfds_scratch = pfds;
            return 0;
        }

        // SAFETY: `pfds` is a valid contiguous buffer of `pfds.len()` `PollFd` entries
        // exclusively owned by this stack frame for the duration of `poll(2)`.
        let ready_count = unsafe { poll(pfds.as_mut_ptr(), pfds.len() as u32, timeout_ms) };
        if ready_count <= 0 {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pfds_scratch = pfds;
            return 0;
        }

        if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP)) != 0 {
            self.drain_wake_pipe();
        }

        let mut ready_wakers = Vec::new();
        {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for pfd in pfds.iter().skip(1) {
                let err_or_match = POLLERR | POLLHUP | POLLNVAL | pfd.events;
                if (pfd.revents & err_or_match) == 0 {
                    continue;
                }
                let mut idx = 0;
                while idx < guard.waiters.len() {
                    let matches = guard.waiters[idx].raw_fd == pfd.fd
                        && interest_mask(guard.waiters[idx].interest) == pfd.events;
                    if matches {
                        let done = guard.waiters.remove(idx);
                        ready_wakers.push(done.waker);
                    } else {
                        idx += 1;
                    }
                }
            }
            self.waiter_count
                .store(guard.waiters.len(), Ordering::Release);
            guard.pfds_scratch = pfds;
        }

        let fired = ready_wakers.len();
        for waker in ready_wakers {
            waker.wake();
        }
        fired
    }
}

impl ShardPoller for DefaultShardPoller {
    fn next_timer_deadline_ns(&self) -> Option<u64> {
        let dl = self.next_deadline_ns.load(Ordering::Acquire);
        if dl == NO_DEADLINE_NS { None } else { Some(dl) }
    }

    fn submit_timer(&self, deadline_ns: u64, waker: Waker) {
        let should_wake = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let prev = guard.timers.peek_deadline();
            guard.timers.push(deadline_ns, waker);
            let next = guard.timers.peek_deadline();
            self.next_deadline_ns.store(next, Ordering::Release);
            next < prev
        };
        if should_wake {
            self.wake();
        }
    }

    fn register_io(&self, raw_fd: i32, interest: Interest, waker: Waker) {
        self.register_io_staged(raw_fd, interest, SpeculativeStage::Fresh, waker, false);
    }

    fn deregister_io(&self, raw_fd: i32) {
        if self.waiter_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.waiters.retain(|w| w.raw_fd != raw_fd);
        self.waiter_count
            .store(guard.waiters.len(), Ordering::Release);
    }

    fn sweep_timers(&self, now_ns: u64) -> usize {
        if self.next_deadline_ns.load(Ordering::Acquire) > now_ns {
            return 0;
        }
        let mut ready = Vec::new();
        {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while let Some(waker) = guard.timers.pop_expired(now_ns) {
                ready.push(waker);
            }
            self.next_deadline_ns
                .store(guard.timers.peek_deadline(), Ordering::Release);
        }
        let count = ready.len();
        for waker in ready {
            waker.wake();
        }
        count
    }

    fn sweep_user_space(&self, allow_kernel_promote: bool) -> usize {
        if self.waiter_count.load(Ordering::Acquire) == 0 {
            return 0;
        }

        if !allow_kernel_promote {
            let mut speculative_wakers = Vec::new();
            let has_kernel_armed = {
                let mut guard = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut idx = 0;
                while idx < guard.waiters.len() {
                    if guard.waiters[idx].stage != SpeculativeStage::KernelArmed {
                        let w = guard.waiters.remove(idx);
                        speculative_wakers.push(w.waker);
                    } else {
                        idx += 1;
                    }
                }
                self.waiter_count
                    .store(guard.waiters.len(), Ordering::Release);
                !guard.waiters.is_empty()
            };
            let mut fired = speculative_wakers.len();
            for waker in speculative_wakers {
                waker.wake();
            }
            #[cfg(unix)]
            if has_kernel_armed {
                fired += self.poll_os_fds(0);
            }
            #[cfg(not(unix))]
            let _ = has_kernel_armed;
            return fired;
        }

        #[cfg(unix)]
        {
            self.poll_os_fds(0)
        }
        #[cfg(not(unix))]
        {
            let mut ready = Vec::new();
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for w in guard.waiters.drain(..) {
                ready.push(w.waker);
            }
            self.waiter_count.store(0, Ordering::Release);
            drop(guard);
            let n = ready.len();
            for w in ready {
                w.wake();
            }
            n
        }
    }

    fn poll(&self, max_block: Option<Duration>) -> usize {
        let mut fired = self.sweep_user_space(true);
        fired += self.sweep_timers(monotonic_now_ns());
        if fired > 0 {
            self.abort_park();
            return fired;
        }

        let Some(budget) = max_block else {
            self.abort_park();
            return 0;
        };
        if budget.is_zero() {
            self.abort_park();
            return 0;
        }

        let prev = self.wake_state.fetch_or(WAKE_PARKED, Ordering::AcqRel);
        if (prev & WAKE_NOTIFIED) != 0 {
            self.abort_park();
            return 0;
        }

        let wait_dur = match self.next_timer_deadline_ns() {
            None => budget,
            Some(dl) => Duration::from_nanos(dl.saturating_sub(monotonic_now_ns())).min(budget),
        };

        #[cfg(unix)]
        {
            let ms = wait_dur.as_millis().min(i32::MAX as u128) as i32;
            let io_fired = self.poll_os_fds(ms.max(1));
            self.abort_park();
            io_fired + self.sweep_timers(monotonic_now_ns())
        }
        #[cfg(not(unix))]
        {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if (self.wake_state.load(Ordering::Acquire) & WAKE_NOTIFIED) == 0 {
                let _ = self
                    .cv
                    .wait_timeout(guard, wait_dur)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            self.abort_park();
            self.sweep_user_space(true) + self.sweep_timers(monotonic_now_ns())
        }
    }

    fn wake(&self) {
        let prev = self.wake_state.fetch_or(WAKE_NOTIFIED, Ordering::AcqRel);
        if (prev & (WAKE_PARKED | WAKE_NOTIFIED)) != WAKE_PARKED {
            return;
        }
        #[cfg(unix)]
        {
            let mut tx = &self.wake_tx;
            let _ = tx.write(&[1u8]);
        }
        #[cfg(not(unix))]
        {
            let _guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cv.notify_one();
        }
    }
}
