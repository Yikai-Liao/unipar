// SPDX-License-Identifier: MIT
//! Unified work-stealing + shard-affinity runtime with `PinGuard` elastic reentrancy,
//! Strict-Provenance pointer transport, and $O(D)$-stack `StealHandle` fork-join.

pub mod aff_ring;
pub mod spmc;

use core::any::Any;
use core::cell::{Cell, UnsafeCell};
use core::future::Future;
use core::marker::PhantomPinned;
use core::mem::ManuallyDrop;
use core::num::NonZeroUsize;
use core::pin::Pin;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::poller::{DefaultShardPoller, NO_DEADLINE_NS, ShardPoller, monotonic_now_ns};
use aff_ring::{AffRing, LifoSlot, Mailbox};
use spmc::{CachePadded, JobRef, SpmcQueue};

/// Heap-backed or scoped work header (`bit 0 == 1` in [`JobRef`]).
///
/// Includes `UnsafeCell<()>` so `&TaskNode` / `*const TaskNode` never carries a
/// `Freeze` (`readonly`) tag when embedded at offset `0` of a `#[repr(C)]` task struct.
#[repr(C, align(8))]
pub(crate) struct TaskNode {
    invoke: unsafe fn(*const Self),
    drop_unexecuted: unsafe fn(*const Self),
    _not_freeze: UnsafeCell<()>,
    _pin: PhantomPinned,
}

// SAFETY: `TaskNode` stores only plain function pointers and a zero-sized `UnsafeCell<()>`
// marker whose sole role is suppressing `Freeze` (`readonly`) tags on enclosing containers.
unsafe impl Send for TaskNode {}
// SAFETY: `TaskNode` fields are immutable after construction; interior mutability of
// enclosing containers is synchronized via their own atomic gates/locks.
unsafe impl Sync for TaskNode {}

impl core::fmt::Debug for TaskNode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TaskNode").finish_non_exhaustive()
    }
}

impl TaskNode {
    /// Constructs a `TaskNode` header with execution and shutdown-cleanup hooks.
    #[must_use]
    pub(crate) const fn new(
        invoke: unsafe fn(*const Self),
        drop_unexecuted: unsafe fn(*const Self),
    ) -> Self {
        Self {
            invoke,
            drop_unexecuted,
            _not_freeze: UnsafeCell::new(()),
            _pin: PhantomPinned,
        }
    }

    /// Tags an owning container pointer (`#[repr(C, align(8))]` with `TaskNode` at offset 0)
    /// into an odd-tagged [`JobRef`] while preserving full pointer provenance.
    ///
    /// # Safety
    ///
    /// `container_ptr` must be non-null, 8-byte aligned, and carry provenance over the entire
    /// enclosing allocation (not merely a subfield reference).
    #[must_use]
    pub(crate) unsafe fn tag_container<T>(container_ptr: *mut T) -> JobRef {
        debug_assert_eq!(container_ptr.addr() & 7, 0);
        let tagged = container_ptr.cast::<()>().map_addr(|a| a | 1);
        // SAFETY: `a | 1` is non-zero and `map_addr` preserves `container_ptr`'s provenance.
        JobRef::from_ptr(unsafe { NonNull::new_unchecked(tagged) })
    }
}

const TASK_IDLE: usize = 0;
const TASK_QUEUED: usize = 1;
const TASK_RUNNING: usize = 2;
const TASK_NOTIFIED_WHILE_RUNNING: usize = 3;

#[derive(Clone)]
enum RuntimeRef {
    Global(&'static RuntimeInner),
    Owned(Weak<RuntimeInner>),
}

impl RuntimeRef {
    #[inline]
    fn with_runtime(&self, f: impl FnOnce(&RuntimeInner)) -> bool {
        match self {
            Self::Global(rt) => {
                f(rt);
                true
            }
            Self::Owned(weak) => {
                if let Some(rt) = weak.upgrade() {
                    f(&rt);
                    true
                } else {
                    false
                }
            }
        }
    }
}

struct AsyncTaskVTable {
    poll_once: unsafe fn(*const AsyncTaskHeader),
    drop_ref: unsafe fn(*const AsyncTaskHeader),
}

/// Offset-0 header of a single-allocation spawned `AsyncTask<F>` (`bit 0 == 0` in [`JobRef`]).
#[repr(C, align(8))]
struct AsyncTaskHeader {
    vtable: &'static AsyncTaskVTable,
    runtime: RuntimeRef,
    affinity_shard: Option<usize>,
    state: AtomicUsize,
    _not_freeze: UnsafeCell<()>,
    _pin: PhantomPinned,
}

/// Single-allocation spawned async task storing `F` inline without `Box<dyn Future>`.
#[repr(C, align(8))]
struct AsyncTask<F> {
    header: AsyncTaskHeader,
    future: UnsafeCell<Option<F>>,
}

// SAFETY: `F` is `Send + 'static` and `AsyncTask`'s 4-state protocol (`tools/verify_proofs.py`
// obligation `8`) guarantees exclusive single-thread polling (`r <= 1`) with `AcqRel` handoff.
unsafe impl<F: Future<Output = ()> + Send + 'static> Send for AsyncTask<F> {}
// SAFETY: Shared references never access `future` except on the unique `TASK_RUNNING` worker.
unsafe impl<F: Future<Output = ()> + Send + 'static> Sync for AsyncTask<F> {}

impl<F: Future<Output = ()> + Send + 'static> AsyncTask<F> {
    const VTABLE: AsyncTaskVTable = AsyncTaskVTable {
        poll_once: Self::poll_once_raw,
        drop_ref: Self::drop_ref_raw,
    };

    const RAW_WAKER_VTABLE: RawWakerVTable = RawWakerVTable::new(
        Self::waker_clone,
        Self::waker_wake,
        Self::waker_wake_by_ref,
        Self::waker_drop,
    );

    #[inline]
    fn spawn_with_ref(runtime: RuntimeRef, affinity_shard: Option<usize>, fut: F) {
        let task = Arc::new(Self {
            header: AsyncTaskHeader {
                vtable: &Self::VTABLE,
                runtime,
                affinity_shard,
                state: AtomicUsize::new(TASK_QUEUED),
                _not_freeze: UnsafeCell::new(()),
                _pin: PhantomPinned,
            },
            future: UnsafeCell::new(Some(fut)),
        });
        Self::enqueue_owned(task);
    }

    #[inline]
    fn enqueue_owned(this: Arc<Self>) {
        let affinity = this.header.affinity_shard;
        let runtime = this.header.runtime.clone();
        let ptr = Arc::into_raw(this).cast_mut().cast::<()>();
        debug_assert_eq!(ptr.addr() & 1, 0);
        // SAFETY: `Arc::into_raw` returns a non-null 8-byte-aligned pointer with full provenance.
        let job = JobRef::from_ptr(unsafe { NonNull::new_unchecked(ptr) });
        let posted = runtime.with_runtime(|rt| match affinity {
            Some(shard) => rt.post_on(shard, job),
            None => rt.post(job),
        });
        if !posted {
            // SAFETY: Reclaims the unposted `Arc::into_raw` handle when an owned runtime dropped.
            let reclaimed = unsafe { Arc::from_raw(ptr.cast_const().cast::<Self>()) };
            reclaimed.header.state.store(TASK_IDLE, Ordering::Release);
        }
    }

    #[inline]
    fn schedule_owned(this: Arc<Self>) {
        let mut cur = this.header.state.load(Ordering::Relaxed);
        loop {
            match cur {
                TASK_IDLE => match this.header.state.compare_exchange_weak(
                    TASK_IDLE,
                    TASK_QUEUED,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        Self::enqueue_owned(this);
                        return;
                    }
                    Err(actual) => cur = actual,
                },
                TASK_RUNNING => match this.header.state.compare_exchange_weak(
                    TASK_RUNNING,
                    TASK_NOTIFIED_WHILE_RUNNING,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return,
                    Err(actual) => cur = actual,
                },
                TASK_QUEUED | TASK_NOTIFIED_WHILE_RUNNING => return,
                _ => unreachable!("invalid AsyncTask state"),
            }
        }
    }

    #[inline]
    fn schedule_borrowed(this: &Arc<Self>) {
        let mut cur = this.header.state.load(Ordering::Relaxed);
        loop {
            match cur {
                TASK_RUNNING => match this.header.state.compare_exchange_weak(
                    TASK_RUNNING,
                    TASK_NOTIFIED_WHILE_RUNNING,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return,
                    Err(actual) => cur = actual,
                },
                TASK_IDLE => match this.header.state.compare_exchange_weak(
                    TASK_IDLE,
                    TASK_QUEUED,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        Self::enqueue_owned(Arc::clone(this));
                        return;
                    }
                    Err(actual) => cur = actual,
                },
                TASK_QUEUED | TASK_NOTIFIED_WHILE_RUNNING => return,
                _ => unreachable!("invalid AsyncTask state"),
            }
        }
    }

    unsafe fn waker_clone(data: *const ()) -> RawWaker {
        // SAFETY: `data` points to a live `AsyncTask<F>` allocation managed by `Arc`.
        unsafe { Arc::increment_strong_count(data.cast::<Self>()) };
        RawWaker::new(data, &Self::RAW_WAKER_VTABLE)
    }

    unsafe fn waker_wake(data: *const ()) {
        // SAFETY: Consumes one owned strong count held by the by-value `Waker`.
        let task = unsafe { Arc::from_raw(data.cast::<Self>()) };
        Self::schedule_owned(task);
    }

    unsafe fn waker_wake_by_ref(data: *const ()) {
        // SAFETY: Borrows the strong count owned by `Waker` (or `poll_once_raw`'s stack `Arc`).
        let task = ManuallyDrop::new(unsafe { Arc::from_raw(data.cast::<Self>()) });
        Self::schedule_borrowed(&task);
    }

    unsafe fn waker_drop(data: *const ()) {
        // SAFETY: Releases one owned strong count held by `Waker`.
        unsafe { drop(Arc::from_raw(data.cast::<Self>())) };
    }

    unsafe fn drop_ref_raw(hdr: *const AsyncTaskHeader) {
        // SAFETY: Releases one queued `Arc<AsyncTask<F>>` reference on runtime shutdown.
        unsafe { drop(Arc::from_raw(hdr.cast::<Self>())) };
    }

    unsafe fn poll_once_raw(hdr: *const AsyncTaskHeader) {
        struct UnwindClearGuard<'a, F> {
            task: &'a AsyncTask<F>,
        }
        impl<F> Drop for UnwindClearGuard<'_, F> {
            fn drop(&mut self) {
                // SAFETY: Exclusive `TASK_RUNNING` owner clears panicked future on unwind.
                unsafe { *self.task.future.get() = None };
                self.task.header.state.store(TASK_IDLE, Ordering::Release);
            }
        }

        // SAFETY: `hdr` is the offset-0 header of `Arc<AsyncTask<F>>` from `enqueue_owned`.
        let this: Arc<Self> = unsafe { Arc::from_raw(hdr.cast::<Self>()) };
        this.header.state.store(TASK_RUNNING, Ordering::Release);

        let raw_borrow = Arc::as_ptr(&this).cast::<()>();
        // SAFETY: `ManuallyDrop<Waker>` is only lent by shared reference `&Waker` via `Context`,
        // so `poll` can only call `wake_by_ref` or `clone` while `this` stays live on stack.
        let waker = ManuallyDrop::new(unsafe {
            Waker::from_raw(RawWaker::new(raw_borrow, &Self::RAW_WAKER_VTABLE))
        });
        let mut cx = Context::from_waker(&waker);

        let unwind_guard = UnwindClearGuard { task: &this };
        let mut finished = true;
        {
            // SAFETY: Only the unique worker holding the sole `TASK_QUEUED` token enters
            // `poll_once_raw`; concurrent wakes only flip `TASK_RUNNING -> TASK_NOTIFIED`.
            let slot = unsafe { &mut *this.future.get() };
            if let Some(fut) = slot.as_mut() {
                // SAFETY: `fut` resides inside heap-allocated `Arc<Self>` and is never moved
                // out; it is only polled in place or dropped in place via `*slot = None`.
                let pinned = unsafe { Pin::new_unchecked(fut) };
                if pinned.poll(&mut cx).is_ready() {
                    *slot = None;
                } else {
                    finished = false;
                }
            }
        }
        core::mem::forget(unwind_guard);

        if finished {
            this.header.state.store(TASK_IDLE, Ordering::Release);
            return;
        }

        if this
            .header
            .state
            .compare_exchange(TASK_RUNNING, TASK_IDLE, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            this.header.state.store(TASK_QUEUED, Ordering::Release);
            Self::enqueue_owned(this);
        }
    }
}

/// Per-thread worker state using `Cell` fields so reentrant `PinGuard` or
/// `compute_in_place` polls never create overlapping `&mut` references.
struct WorkerTls {
    runtime_ptr: Cell<*const RuntimeInner>,
    shard_index: Cell<usize>,
    pinned_depth: Cell<u32>,
    join_depth: Cell<u32>,
    is_substitute: Cell<bool>,
    inherited_deadline_ns: Cell<u64>,
    rng_state: Cell<u32>,
    deque_cadence: Cell<u32>,
    lifo: LifoSlot,
    aff: AffRing,
}

impl WorkerTls {
    fn new() -> Self {
        Self {
            runtime_ptr: Cell::new(ptr::null()),
            shard_index: Cell::new(0),
            pinned_depth: Cell::new(0),
            join_depth: Cell::new(0),
            is_substitute: Cell::new(false),
            inherited_deadline_ns: Cell::new(NO_DEADLINE_NS),
            rng_state: Cell::new(0x9e37_79b9),
            deque_cadence: Cell::new(0),
            lifo: LifoSlot::new(),
            aff: AffRing::new(),
        }
    }

    fn next_rand(&self) -> u32 {
        let mut x = self.rng_state.get();
        if x == 0 {
            x = 0x9e37_79b9;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state.set(x);
        x
    }

    fn bound_to(&self, rt: &RuntimeInner) -> Option<usize> {
        if ptr::eq(self.runtime_ptr.get(), ptr::from_ref(rt)) {
            Some(self.shard_index.get())
        } else {
            None
        }
    }
}

thread_local! {
    static WORKER_TLS: WorkerTls = WorkerTls::new();
}

/// Returns the active thread's inherited monotonic deadline (`NO_DEADLINE_NS` if unbounded).
#[must_use]
pub(crate) fn current_inherited_deadline_ns() -> u64 {
    WORKER_TLS.with(|tls| tls.inherited_deadline_ns.get())
}

/// Runs `f` with a monotonically tightened deadline `min(current, deadline_ns)`.
pub(crate) fn with_tightened_deadline<R>(deadline_ns: u64, f: impl FnOnce() -> R) -> R {
    struct DeadlineRestore<'a> {
        cell: &'a Cell<u64>,
        prev: u64,
    }
    impl Drop for DeadlineRestore<'_> {
        fn drop(&mut self) {
            self.cell.set(self.prev);
        }
    }

    WORKER_TLS.with(|tls| {
        let prev = tls.inherited_deadline_ns.get();
        tls.inherited_deadline_ns.set(prev.min(deadline_ns));
        let _restore = DeadlineRestore {
            cell: &tls.inherited_deadline_ns,
            prev,
        };
        f()
    })
}

/// Executes `f` against the active shard's poller (or shard 0 from external threads).
pub(crate) fn with_current_or_global_poller_ctx<R>(
    f: impl FnOnce(&DefaultShardPoller, bool) -> R,
) -> R {
    WORKER_TLS.with(|tls| {
        let ptr = tls.runtime_ptr.get();
        if !ptr.is_null() {
            // SAFETY: `runtime_ptr` is non-null only while `worker_loop` holds `Arc<RuntimeInner>`.
            let rt = unsafe { &*ptr };
            let idx = tls.shard_index.get() % rt.shards.len();
            f(&rt.shards[idx].poller, true)
        } else {
            let rt = UnifiedRuntime::global();
            f(&rt.inner.shards[0].poller, false)
        }
    })
}

pub(crate) fn with_current_or_global_poller<R>(f: impl FnOnce(&DefaultShardPoller) -> R) -> R {
    with_current_or_global_poller_ctx(|poller, _| f(poller))
}

const PIN_COUNT_SHIFT: u32 = 32;
const PIN_ONE: u64 = 1u64 << PIN_COUNT_SHIFT;
const SUB_LIVE_BIT: u64 = 1u64;

/// Cache-aligned per-worker execution shard.
///
/// `pin_state` packs `(active_pins: u32) << 32 | (substitute_live: u32)` into a single
/// `AtomicU64` (formally verified in `tools/verify_proofs.py` obligation `4b` to prevent
/// lost-substitute exit races without sequentially-consistent fences).
pub(crate) struct Shard {
    /// Unpinned work-stealable SPMC ring.
    pub(crate) deque: Box<SpmcQueue>,
    /// Cross-thread shard-affinitized MPMC mailbox.
    pub(crate) mailbox: Mailbox,
    /// Per-shard speculative poller and 4-ary timer heap.
    pub(crate) poller: DefaultShardPoller,
    pin_state: AtomicU64,
}

impl core::fmt::Debug for Shard {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Shard")
            .field("deque", &self.deque)
            .field("mailbox", &self.mailbox)
            .finish_non_exhaustive()
    }
}

impl Shard {
    fn new() -> Self {
        Self {
            deque: Box::new(SpmcQueue::new()),
            mailbox: Mailbox::new(),
            poller: DefaultShardPoller::new(),
            pin_state: AtomicU64::new(0),
        }
    }
}

struct RuntimeInner {
    shards: Box<[CachePadded<Shard>]>,
    global_injector: Mailbox,
    idle_mask: CachePadded<AtomicU64>,
    stopping: AtomicBool,
    workers: Mutex<Vec<JoinHandle<()>>>,
    substitutes: Mutex<Vec<JoinHandle<()>>>,
}

/// Unified `P`-worker runtime hosting both work-stealing compute and shard-affinitized async I/O.
///
/// Worker threads hold strong references only to [`RuntimeInner`], so dropping the last
/// external `UnifiedRuntime` (or `Arc<UnifiedRuntime>`) deterministically signals shutdown,
/// joins all primary and substitute workers, and releases any unexecuted tasks.
pub struct UnifiedRuntime {
    inner: Arc<RuntimeInner>,
}

impl core::fmt::Debug for UnifiedRuntime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UnifiedRuntime")
            .field("worker_count", &self.worker_count())
            .finish()
    }
}

static GLOBAL_WORKERS_CONFIG: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_RUNTIME: OnceLock<Arc<UnifiedRuntime>> = OnceLock::new();

/// Configures the worker thread count of the process-wide global runtime before first dispatch.
pub fn configure(num_threads: NonZeroUsize) -> crate::Result<()> {
    if GLOBAL_RUNTIME.get().is_some() {
        return Err(crate::Error::new(crate::FaultKind::InvalidArgument));
    }
    GLOBAL_WORKERS_CONFIG.store(num_threads.get(), Ordering::Release);
    Ok(())
}

impl UnifiedRuntime {
    /// Returns the lazily initialized process-wide runtime.
    #[must_use]
    pub fn global() -> &'static Arc<Self> {
        GLOBAL_RUNTIME.get_or_init(|| {
            let configured = GLOBAL_WORKERS_CONFIG.load(Ordering::Acquire);
            let count = if configured > 0 {
                configured
            } else {
                thread::available_parallelism().map_or(4, NonZeroUsize::get)
            };
            Self::new(count)
        })
    }

    /// Spawns an isolated `UnifiedRuntime` instance with `num_threads` workers (`>= 1`).
    #[must_use]
    pub fn new(num_threads: usize) -> Arc<Self> {
        let count = num_threads.max(1);
        let shards: Vec<CachePadded<Shard>> =
            (0..count).map(|_| CachePadded(Shard::new())).collect();
        let inner = Arc::new(RuntimeInner {
            shards: shards.into_boxed_slice(),
            global_injector: Mailbox::new(),
            idle_mask: CachePadded(AtomicU64::new(0)),
            stopping: AtomicBool::new(false),
            workers: Mutex::new(Vec::with_capacity(count)),
            substitutes: Mutex::new(Vec::new()),
        });

        {
            let mut handles = inner
                .workers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for idx in 0..count {
                let clone = Arc::clone(&inner);
                let handle = thread::Builder::new()
                    .name(format!("unipar-w{idx}"))
                    .spawn(move || clone.worker_loop(idx, false))
                    .expect("failed to spawn unipar worker thread");
                handles.push(handle);
            }
        }
        Arc::new(Self { inner })
    }

    /// Number of primary physical shards in this runtime.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.inner.shards.len()
    }

    /// Crate-internal shard accessor for I/O deregistration.
    #[must_use]
    pub(crate) fn shard(&self, index: usize) -> &Shard {
        &self.inner.shards[index % self.inner.shards.len()]
    }

    /// Spawns a `'static` future onto the process-wide global runtime without `Weak` upgrades.
    pub fn spawn_global_detached<F>(affinity_shard: Option<usize>, fut: F)
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let inner: &'static RuntimeInner = Self::global().inner.as_ref();
        AsyncTask::spawn_with_ref(RuntimeRef::Global(inner), affinity_shard, fut);
    }

    /// Spawns an owned `'static` future onto this runtime instance.
    pub fn spawn_detached<F>(&self, affinity_shard: Option<usize>, fut: F)
    where
        F: Future<Output = ()> + Send + 'static,
    {
        if let Some(global) = GLOBAL_RUNTIME.get()
            && Arc::ptr_eq(&self.inner, &global.inner)
        {
            AsyncTask::spawn_with_ref(
                RuntimeRef::Global(global.inner.as_ref()),
                affinity_shard,
                fut,
            );
            return;
        }
        AsyncTask::spawn_with_ref(
            RuntimeRef::Owned(Arc::downgrade(&self.inner)),
            affinity_shard,
            fut,
        );
    }

    /// Synchronously drives `fut` to completion with deadlock-free `PinGuard` reentrancy.
    pub fn block_on<F: Future>(&self, fut: F) -> F::Output {
        self.inner.block_on(fut)
    }

    /// Stack-anchored cooperative compute execution allowing non-`'static` stack borrows.
    pub fn compute_in_place<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        self.inner.compute_in_place(f)
    }

    /// Scoped fork-join with $O(D)$ stack depth via `StealHandle` atomic pointer revocation.
    pub fn join<A, B, RA, RB>(&self, left: A, right: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        self.inner.join(left, right)
    }

    /// Flat $O(1)$-stack guided work-gang executing `num_chunks` chunks across up to `P` workers.
    pub fn parallel_for_chunks<F>(&self, num_chunks: usize, body: F)
    where
        F: Fn(usize) + Sync,
    {
        self.inner.parallel_for_chunks(num_chunks, body);
    }
}

impl RuntimeInner {
    fn worker_count(&self) -> usize {
        self.shards.len()
    }

    fn shard_owner_unpinned(&self, tls: &WorkerTls, idx: usize) -> bool {
        !tls.is_substitute.get()
            && tls.pinned_depth.get() == 0
            && (self.shards[idx].pin_state.load(Ordering::Acquire) >> PIN_COUNT_SHIFT) == 0
    }

    /// Posts an unpinned job to the local shard's stealable ring (or global injector).
    ///
    /// Avoids spurious peer wakeups when `job` lands in the private `LifoSlot` with
    /// nothing stealable in `shard.deque`.
    pub(crate) fn post(&self, job: JobRef) {
        let pushed_locally = WORKER_TLS.with(|tls| {
            if let Some(idx) = tls.bound_to(self)
                && self.shard_owner_unpinned(tls, idx)
            {
                if let Some(displaced) = tls.lifo.replace(job) {
                    if let Err(overflow) = self.shards[idx].deque.push(displaced) {
                        self.global_injector.push(overflow);
                    }
                    self.wake_one_idle_peer(Some(idx));
                } else if !self.shards[idx].deque.is_empty() {
                    self.wake_one_idle_peer(Some(idx));
                }
                return true;
            }
            false
        });
        if !pushed_locally {
            self.global_injector.push(job);
            self.wake_one_idle_peer(None);
        }
    }

    /// Posts a shard-affinitized job to `shard_index` (`AffRing` when local & unpinned,
    /// `Mailbox` otherwise).
    pub(crate) fn post_on(&self, shard_index: usize, job: JobRef) {
        let target = shard_index % self.shards.len();
        let (placed_aff, is_same_shard) = WORKER_TLS.with(|tls| {
            if tls.bound_to(self) == Some(target) {
                let placed = self.shard_owner_unpinned(tls, target) && tls.aff.push(job).is_ok();
                (placed, true)
            } else {
                (false, false)
            }
        });
        if !placed_aff {
            self.shards[target].mailbox.push(job);
            if !is_same_shard {
                self.shards[target].poller.wake();
            }
        }
    }

    fn wake_idle_peers(&self, max_to_wake: usize, skip_shard: Option<usize>) {
        if max_to_wake == 0 {
            return;
        }
        let mut mask = self.idle_mask.load(Ordering::Acquire);
        if let Some(skip) = skip_shard
            && skip < 64
        {
            mask &= !(1u64 << skip);
        }
        let mut woken = 0usize;
        while mask != 0 && woken < max_to_wake {
            let victim = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if victim < self.shards.len() {
                self.shards[victim].poller.wake();
                woken += 1;
            }
        }
        if woken == 0 && skip_shard.is_none() {
            self.shards[0].poller.wake();
        }
    }

    fn wake_one_idle_peer(&self, skip_shard: Option<usize>) {
        self.wake_idle_peers(1, skip_shard);
    }

    fn execute_job(job: JobRef) {
        let ptr = job.as_ptr();
        if (ptr.addr() & 1) != 0 {
            let node = ptr.map_addr(|a| a & !1usize).cast::<TaskNode>();
            // SAFETY: `node` carries full container provenance via `map_addr` and points
            // to a live `TaskNode` at offset 0 of its owning heap/refcounted handle.
            unsafe { ((*node).invoke)(node) };
        } else {
            let hdr = ptr.cast_const().cast::<AsyncTaskHeader>();
            // SAFETY: Even-tagged `JobRef` values consume one `Arc::into_raw` reference
            // pointing to offset-0 `AsyncTaskHeader` of `AsyncTask<F>`.
            unsafe { ((*hdr).vtable.poll_once)(hdr) };
        }
    }

    fn drop_unexecuted_job(job: JobRef) {
        let ptr = job.as_ptr();
        if (ptr.addr() & 1) != 0 {
            let node = ptr.map_addr(|a| a & !1usize).cast::<TaskNode>();
            // SAFETY: Releases one queued reference on shutdown without running user code.
            unsafe { ((*node).drop_unexecuted)(node) };
        } else {
            let hdr = ptr.cast_const().cast::<AsyncTaskHeader>();
            // SAFETY: Releases the queued `Arc<AsyncTask<F>>` strong count on runtime drop.
            unsafe { ((*hdr).vtable.drop_ref)(hdr) };
        }
    }

    fn pop_local(&self, tls: &WorkerTls, idx: usize) -> Option<JobRef> {
        let shard = &self.shards[idx];
        let can_touch_local = self.shard_owner_unpinned(tls, idx);

        if can_touch_local {
            if let Some(item) = tls.lifo.pop_bounded() {
                return Some(item);
            }
            let cad = tls.deque_cadence.get().wrapping_add(1);
            tls.deque_cadence.set(cad);
            if (cad & 7) == 0
                && let Some(item) = shard.deque.pop()
            {
                return Some(item);
            }
            if let Some(item) = tls.aff.pop() {
                return Some(item);
            }
            if let Some(item) = shard.mailbox.pop_and_drain_to_aff(&tls.aff) {
                return Some(item);
            }
            if let Some(item) = shard.deque.pop() {
                return Some(item);
            }
            if let Some(item) = tls.lifo.take_any() {
                return Some(item);
            }
        } else {
            if let Some(item) = shard.mailbox.pop() {
                return Some(item);
            }
            if let Some(item) = shard.deque.pop() {
                return Some(item);
            }
        }
        self.global_injector.pop()
    }

    fn steal_from_peers(&self, tls: &WorkerTls, self_idx: usize) -> Option<JobRef> {
        let n = self.shards.len();
        let dst = if self.shard_owner_unpinned(tls, self_idx) {
            Some(&*self.shards[self_idx].deque)
        } else {
            None
        };
        let start = (tls.next_rand() as usize) % n;
        let mut cached_now = 0u64;
        for step in 0..n {
            let v = (start + step) % n;
            if v != self_idx
                && !self.shards[v].deque.is_empty()
                && let Some(stolen) = self.shards[v].deque.steal_batch(dst)
            {
                return Some(stolen);
            }
            if let Some(dl) = self.shards[v].poller.next_timer_deadline_ns() {
                if cached_now == 0 {
                    cached_now = monotonic_now_ns();
                }
                if cached_now >= dl {
                    let _ = self.shards[v].poller.sweep_timers(cached_now);
                }
            }
        }
        None
    }

    /// Executes one non-blocking work/poller progression step on the current thread,
    /// catching any panic from unrelated stolen jobs so callers' stack fences stay sound.
    pub(crate) fn help_one_step(&self) -> bool {
        let job = WORKER_TLS.with(|tls| {
            let idx = tls.bound_to(self).unwrap_or(0);
            if let Some(j) = self.pop_local(tls, idx) {
                return Some(j);
            }
            let _ = self.shards[idx].poller.sweep_user_space(false);
            let _ = self.shards[idx].poller.sweep_timers(monotonic_now_ns());
            if let Some(j) = self.pop_local(tls, idx) {
                return Some(j);
            }
            self.steal_from_peers(tls, idx)
        });
        if let Some(j) = job {
            let _ = catch_unwind(AssertUnwindSafe(|| Self::execute_job(j)));
            true
        } else {
            core::hint::spin_loop();
            false
        }
    }

    fn worker_loop(self: Arc<Self>, idx: usize, is_substitute: bool) {
        struct TlsFlushAndReset<'a> {
            rt: &'a RuntimeInner,
            idx: usize,
        }
        impl Drop for TlsFlushAndReset<'_> {
            fn drop(&mut self) {
                let mailbox = &self.rt.shards[self.idx].mailbox;
                WORKER_TLS.with(|tls| {
                    if let Some(item) = tls.lifo.take_any() {
                        mailbox.push(item);
                    }
                    let _ = tls.aff.flush_to_mailbox(mailbox);
                    tls.runtime_ptr.set(ptr::null());
                    tls.is_substitute.set(false);
                });
            }
        }

        WORKER_TLS.with(|tls| {
            tls.runtime_ptr.set(Arc::as_ptr(&self));
            tls.shard_index.set(idx);
            tls.is_substitute.set(is_substitute);
            tls.rng_state.set(
                0x9e37_79b9
                    ^ ((idx as u32).wrapping_mul(0x85eb_ca6b))
                    ^ if is_substitute { 0xc2b2_ae35 } else { 0 },
            );
        });
        let _reset = TlsFlushAndReset { rt: &self, idx };

        let bit = if idx < 64 && !is_substitute {
            1u64 << idx
        } else {
            0
        };

        while !self.stopping.load(Ordering::Acquire) {
            if is_substitute {
                let state = self.shards[idx].pin_state.load(Ordering::Acquire);
                if (state >> PIN_COUNT_SHIFT) == 0
                    && self.shards[idx]
                        .pin_state
                        .compare_exchange(SUB_LIVE_BIT, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    return;
                }
            }

            let next_job = WORKER_TLS.with(|tls| {
                self.pop_local(tls, idx).or_else(|| {
                    if self.shards[idx].poller.sweep_user_space(false) > 0 {
                        self.pop_local(tls, idx)
                    } else {
                        self.steal_from_peers(tls, idx)
                    }
                })
            });

            if let Some(job) = next_job {
                let _ = catch_unwind(AssertUnwindSafe(|| Self::execute_job(job)));
                continue;
            }

            // Short user-space spin window matching `thread_parker::park()` in C++ so
            // back-to-back parallel dispatches avoid `poll(2)` / wake-pipe syscalls.
            let mut spun_job = None;
            for _ in 0..128 {
                core::hint::spin_loop();
                if self.stopping.load(Ordering::Relaxed) {
                    break;
                }
                spun_job = WORKER_TLS.with(|tls| {
                    self.pop_local(tls, idx)
                        .or_else(|| self.steal_from_peers(tls, idx))
                });
                if spun_job.is_some() {
                    break;
                }
            }
            if let Some(job) = spun_job {
                let _ = catch_unwind(AssertUnwindSafe(|| Self::execute_job(job)));
                continue;
            }

            if bit != 0 {
                self.idle_mask.fetch_or(bit, Ordering::Release);
            }
            self.shards[idx].poller.prepare_park();
            let recheck = WORKER_TLS.with(|tls| {
                self.pop_local(tls, idx)
                    .or_else(|| self.steal_from_peers(tls, idx))
            });
            if let Some(job) = recheck {
                self.shards[idx].poller.abort_park();
                if bit != 0 {
                    self.idle_mask.fetch_and(!bit, Ordering::Relaxed);
                }
                let _ = catch_unwind(AssertUnwindSafe(|| Self::execute_job(job)));
                continue;
            }

            let _ = self.shards[idx].poller.poll(Some(Duration::from_millis(2)));
            if bit != 0 {
                self.idle_mask.fetch_and(!bit, Ordering::Relaxed);
            }
        }

        if is_substitute {
            self.shards[idx]
                .pin_state
                .fetch_and(!SUB_LIVE_BIT, Ordering::AcqRel);
        }
    }

    fn enter_pin(self: &Arc<Self>, shard_idx: usize) {
        let shard = &self.shards[shard_idx];
        WORKER_TLS.with(|tls| {
            let prev = tls.pinned_depth.get();
            tls.pinned_depth.set(prev + 1);
            if let Some(item) = tls.lifo.take_any() {
                shard.mailbox.push(item);
            }
            let _ = tls.aff.flush_to_mailbox(&shard.mailbox);
        });

        // Packed single-word transition `(pins, sub) -> (pins + 1, 1)`; spawns substitute iff `sub == 0`.
        let mut cur = shard.pin_state.load(Ordering::Relaxed);
        let should_spawn = loop {
            let next = (cur + PIN_ONE) | SUB_LIVE_BIT;
            match shard.pin_state.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break (cur & SUB_LIVE_BIT) == 0,
                Err(actual) => cur = actual,
            }
        };

        if should_spawn {
            let clone = Arc::clone(self);
            match thread::Builder::new()
                .name(format!("unipar-sub{shard_idx}"))
                .spawn(move || clone.worker_loop(shard_idx, true))
            {
                Ok(handle) => {
                    let mut subs = self
                        .substitutes
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    subs.retain(|h| !h.is_finished());
                    subs.push(handle);
                }
                Err(_) => {
                    shard.pin_state.fetch_and(!SUB_LIVE_BIT, Ordering::AcqRel);
                }
            }
        }
        self.wake_one_idle_peer(Some(shard_idx));
    }

    fn leave_pin(&self, shard_idx: usize) {
        WORKER_TLS.with(|tls| {
            let cur = tls.pinned_depth.get();
            tls.pinned_depth.set(cur.saturating_sub(1));
        });
        let prev = self.shards[shard_idx]
            .pin_state
            .fetch_sub(PIN_ONE, Ordering::AcqRel);
        if (prev >> PIN_COUNT_SHIFT) == 1 {
            self.shards[shard_idx].poller.wake();
        }
    }

    /// Synchronously drives `fut` to completion with deadlock-free `PinGuard` reentrancy.
    pub fn block_on<F: Future>(self: &Arc<Self>, fut: F) -> F::Output {
        struct PinScope<'a> {
            rt: &'a Arc<RuntimeInner>,
            shard: Option<usize>,
        }
        impl Drop for PinScope<'_> {
            fn drop(&mut self) {
                if let Some(idx) = self.shard {
                    self.rt.leave_pin(idx);
                }
            }
        }

        struct ParkNotify {
            notified: AtomicBool,
            mtx: Mutex<bool>,
            cv: Condvar,
        }
        impl ParkNotify {
            fn wake(&self) {
                self.notified.store(true, Ordering::Release);
                let mut g = self
                    .mtx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *g = true;
                drop(g);
                self.cv.notify_one();
            }
        }

        unsafe fn clone_park(data: *const ()) -> RawWaker {
            // SAFETY: `data` came from `Arc::into_raw` on `ParkNotify`.
            unsafe { Arc::increment_strong_count(data.cast::<ParkNotify>()) };
            RawWaker::new(data, &PARK_VTABLE)
        }
        unsafe fn wake_park(data: *const ()) {
            // SAFETY: Consumes one `Arc<ParkNotify>` reference.
            let n = unsafe { Arc::from_raw(data.cast::<ParkNotify>()) };
            n.wake();
        }
        unsafe fn wake_ref_park(data: *const ()) {
            // SAFETY: Borrows `Arc<ParkNotify>` reference without consuming.
            let n =
                core::mem::ManuallyDrop::new(unsafe { Arc::from_raw(data.cast::<ParkNotify>()) });
            n.wake();
        }
        unsafe fn drop_park(data: *const ()) {
            // SAFETY: Drops one `Arc<ParkNotify>` reference.
            unsafe { drop(Arc::from_raw(data.cast::<ParkNotify>())) };
        }
        static PARK_VTABLE: RawWakerVTable =
            RawWakerVTable::new(clone_park, wake_park, wake_ref_park, drop_park);

        let on_shard = WORKER_TLS.with(|tls| tls.bound_to(self));
        if let Some(idx) = on_shard {
            self.enter_pin(idx);
        }
        let _pin_scope = PinScope {
            rt: self,
            shard: on_shard,
        };

        let notify = Arc::new(ParkNotify {
            notified: AtomicBool::new(true),
            mtx: Mutex::new(true),
            cv: Condvar::new(),
        });
        let raw_ptr = Arc::into_raw(Arc::clone(&notify)).cast::<()>();
        // SAFETY: `PARK_VTABLE` manages `Arc<ParkNotify>` reference counts soundly.
        let waker = unsafe { Waker::from_raw(RawWaker::new(raw_ptr, &PARK_VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = core::pin::pin!(fut);

        loop {
            if notify.notified.swap(false, Ordering::AcqRel)
                && let Poll::Ready(out) = fut.as_mut().poll(&mut cx)
            {
                return out;
            }
            if let Some(idx) = on_shard {
                if !self.help_one_step() {
                    let _ = self.shards[idx]
                        .poller
                        .poll(Some(Duration::from_micros(250)));
                }
            } else {
                let mut g = notify
                    .mtx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !notify.notified.load(Ordering::Acquire) && !*g {
                    let (mut after, _) = notify
                        .cv
                        .wait_timeout(g, Duration::from_millis(1))
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *after = false;
                } else {
                    *g = false;
                }
            }
        }
    }

    /// Stack-anchored cooperative compute execution allowing non-`'static` stack borrows.
    pub fn compute_in_place<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        WORKER_TLS.with(|tls| {
            if let Some(idx) = tls.bound_to(self) {
                if self.shard_owner_unpinned(tls, idx)
                    && let Some(parked) = tls.lifo.take_any()
                {
                    if let Err(overflow) = self.shards[idx].deque.push(parked) {
                        self.shards[idx].mailbox.push(overflow);
                    }
                    self.wake_one_idle_peer(Some(idx));
                } else if !self.shards[idx].deque.is_empty() {
                    self.wake_one_idle_peer(Some(idx));
                }
                let _ = self.shards[idx].poller.sweep_timers(monotonic_now_ns());
            }
        });
        f()
    }

    /// Scoped fork-join with $O(D)$ stack depth via `StealHandle` atomic pointer revocation.
    ///
    /// When the owner finishes `left()` before any thief pops the handle, `frame_ptr.swap(null)`
    /// revokes the stack pointer in $O(1)$ without waiting for FIFO queue drainage, preventing
    /// recursive FIFO stack-frame pileup while remaining free of sequentially-consistent fences.
    pub fn join<A, B, RA, RB>(&self, left: A, right: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        if self.worker_count() <= 1 || self.stopping.load(Ordering::Acquire) {
            let ra = left();
            let rb = right();
            return (ra, rb);
        }

        struct RightPayload<B, RB> {
            func: UnsafeCell<Option<B>>,
            output: UnsafeCell<Option<core::result::Result<RB, Box<dyn Any + Send>>>>,
        }

        #[repr(C, align(8))]
        struct StealHandle<B, RB> {
            node: TaskNode,
            frame_ptr: AtomicPtr<RightPayload<B, RB>>,
            thief_done: AtomicBool,
        }

        impl<B, RB> StealHandle<B, RB>
        where
            B: FnOnce() -> RB + Send,
            RB: Send,
        {
            unsafe fn invoke_node(raw: *const TaskNode) {
                // SAFETY: `raw` was produced by `Arc::into_raw` on `StealHandle<B, RB>`.
                let arc = unsafe { Arc::from_raw(raw.cast::<Self>()) };
                let claimed_ptr = arc.frame_ptr.swap(ptr::null_mut(), Ordering::AcqRel);
                if !claimed_ptr.is_null() {
                    // SAFETY: Winning non-null `swap` grants exclusive access to `RightPayload`,
                    // and `Owner`'s `ThiefWaitGuard` keeps `RightPayload` alive on stack until
                    // `thief_done.store(true, Release)` executes below.
                    unsafe {
                        let f = (*(*claimed_ptr).func.get()).take();
                        if let Some(callable) = f {
                            let res = catch_unwind(AssertUnwindSafe(callable));
                            *(*claimed_ptr).output.get() = Some(res);
                        }
                    }
                    arc.thief_done.store(true, Ordering::Release);
                }
            }

            unsafe fn drop_unexecuted_node(raw: *const TaskNode) {
                // SAFETY: Releases the queued `Arc<StealHandle>` reference during runtime drop.
                unsafe { drop(Arc::from_raw(raw.cast::<Self>())) };
            }
        }

        struct DepthAndThiefGuard<'a, B, RB> {
            rt: &'a RuntimeInner,
            handle: Arc<StealHandle<B, RB>>,
            must_wait_for_thief: bool,
            allow_help: bool,
        }
        impl<B, RB> Drop for DepthAndThiefGuard<'_, B, RB> {
            fn drop(&mut self) {
                if self.must_wait_for_thief {
                    while !self.handle.thief_done.load(Ordering::Acquire) {
                        if self.allow_help {
                            let _ = self.rt.help_one_step();
                        } else {
                            thread::yield_now();
                        }
                    }
                }
                WORKER_TLS.with(|tls| {
                    let d = tls.join_depth.get();
                    tls.join_depth.set(d.saturating_sub(1));
                });
            }
        }

        let mut payload = RightPayload {
            func: UnsafeCell::new(Some(right)),
            output: UnsafeCell::new(None),
        };

        let handle = Arc::new(StealHandle::<B, RB> {
            node: TaskNode::new(
                StealHandle::<B, RB>::invoke_node,
                StealHandle::<B, RB>::drop_unexecuted_node,
            ),
            frame_ptr: AtomicPtr::new(&raw mut payload),
            thief_done: AtomicBool::new(false),
        });

        let (enqueued, allow_help) = WORKER_TLS.with(|tls| {
            let depth = tls.join_depth.get();
            tls.join_depth.set(depth + 1);
            let raw_arc = Arc::into_raw(Arc::clone(&handle)).cast_mut();
            // SAFETY: `raw_arc` is a non-null 8-byte-aligned `StealHandle` allocation with
            // `TaskNode` at offset 0.
            let job = unsafe { TaskNode::tag_container(raw_arc) };

            if let Some(idx) = tls.bound_to(self) {
                if self.shard_owner_unpinned(tls, idx) {
                    match self.shards[idx].deque.push(job) {
                        Ok(()) => {
                            self.wake_one_idle_peer(Some(idx));
                            return (true, depth < 8);
                        }
                        Err(unfit) => {
                            Self::drop_unexecuted_job(unfit);
                            return (false, depth < 8);
                        }
                    }
                }
                Self::drop_unexecuted_job(job);
                (false, false)
            } else {
                self.global_injector.push(job);
                self.wake_one_idle_peer(None);
                (true, depth < 4)
            }
        });

        let mut guard = DepthAndThiefGuard {
            rt: self,
            handle: Arc::clone(&handle),
            must_wait_for_thief: enqueued,
            allow_help,
        };

        let left_res = catch_unwind(AssertUnwindSafe(left));

        let claimed_by_owner = !handle
            .frame_ptr
            .swap(ptr::null_mut(), Ordering::AcqRel)
            .is_null();
        if claimed_by_owner {
            // Owner revoked `frame_ptr` before any thief popped `handle`! No wait needed.
            guard.must_wait_for_thief = false;
            // SAFETY: Winning non-null `swap` proves no thief can ever touch `payload`.
            let f = unsafe { (*payload.func.get()).take() };
            if let Some(callable) = f {
                let rr = catch_unwind(AssertUnwindSafe(callable));
                // SAFETY: Exclusive owner access.
                unsafe { *payload.output.get() = Some(rr) };
            }
        }

        drop(guard);

        let ra = match left_res {
            Ok(v) => v,
            Err(p) => resume_unwind(p),
        };
        // SAFETY: Either `claimed_by_owner` ran inline above, or `guard.drop()` waited
        // until `thief_done` (`Acquire`) synchronized with the thief's `Release` store.
        let right_res = unsafe { (*payload.output.get()).take() }
            .expect("right branch must complete via owner revocation or thief execution");
        let rb = match right_res {
            Ok(v) => v,
            Err(p) => resume_unwind(p),
        };
        (ra, rb)
    }

    /// Flat $O(1)$-stack guided work-gang executing `num_chunks` chunks across up to `P` workers
    /// with zero per-item heap allocation and zero `'static` closure bounds.
    pub fn parallel_for_chunks<F>(&self, num_chunks: usize, body: F)
    where
        F: Fn(usize) + Sync,
    {
        if num_chunks == 0 {
            return;
        }
        let workers = self.worker_count();
        if num_chunks == 1 || workers <= 1 || self.stopping.load(Ordering::Acquire) {
            for idx in 0..num_chunks {
                body(idx);
            }
            return;
        }

        struct GangPayload<'a> {
            next_chunk: AtomicUsize,
            num_chunks: usize,
            body: &'a (dyn Fn(usize) + Sync),
            panic_slot: Mutex<Option<Box<dyn Any + Send>>>,
            cancelled: AtomicBool,
        }

        impl GangPayload<'_> {
            fn drain_chunks(&self) {
                loop {
                    if self.cancelled.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
                    if idx >= self.num_chunks {
                        break;
                    }
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| (self.body)(idx))) {
                        self.cancelled.store(true, Ordering::Relaxed);
                        let mut slot = self
                            .panic_slot
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if slot.is_none() {
                            *slot = Some(payload);
                        }
                        break;
                    }
                }
            }
        }

        const REVOKED_BIT: usize = 1usize << (usize::BITS - 1);

        #[repr(C, align(8))]
        struct GangShared {
            node: TaskNode,
            // Packs `REVOKED_BIT | active_in_flight_thieves`.
            gate: AtomicUsize,
            gang_ptr: AtomicPtr<()>,
        }

        impl GangShared {
            unsafe fn invoke_node(raw: *const TaskNode) {
                // SAFETY: `raw` came from `Arc::into_raw` on `GangShared`.
                let shared = unsafe { Arc::from_raw(raw.cast::<Self>()) };
                let mut cur = shared.gate.load(Ordering::Acquire);
                loop {
                    if (cur & REVOKED_BIT) != 0 {
                        return;
                    }
                    match shared.gate.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }

                let ptr = shared.gang_ptr.load(Ordering::Acquire);
                if !ptr.is_null() {
                    // SAFETY: Winning `gate` increment before `REVOKED_BIT` guarantees
                    // `GangRevokeFence` keeps `GangPayload` alive on the owner stack until
                    // `gate.fetch_sub(1, Release)` below completes.
                    let payload = unsafe { &*ptr.cast_const().cast::<GangPayload<'_>>() };
                    payload.drain_chunks();
                }
                shared.gate.fetch_sub(1, Ordering::Release);
            }

            unsafe fn drop_unexecuted_node(raw: *const TaskNode) {
                // SAFETY: Releases one queued `Arc<GangShared>` strong count.
                unsafe { drop(Arc::from_raw(raw.cast::<Self>())) };
            }
        }

        struct GangRevokeFence<'a> {
            shared: &'a GangShared,
        }
        impl Drop for GangRevokeFence<'_> {
            fn drop(&mut self) {
                self.shared
                    .gang_ptr
                    .store(ptr::null_mut(), Ordering::Release);
                let prev = self.shared.gate.fetch_or(REVOKED_BIT, Ordering::AcqRel);
                if (prev & !REVOKED_BIT) != 0 {
                    while (self.shared.gate.load(Ordering::Acquire) & !REVOKED_BIT) != 0 {
                        thread::yield_now();
                    }
                }
            }
        }

        let mut payload = GangPayload {
            next_chunk: AtomicUsize::new(0),
            num_chunks,
            body: &body,
            panic_slot: Mutex::new(None),
            cancelled: AtomicBool::new(false),
        };

        let shared = Arc::new(GangShared {
            node: TaskNode::new(GangShared::invoke_node, GangShared::drop_unexecuted_node),
            gate: AtomicUsize::new(0),
            gang_ptr: AtomicPtr::new((&raw mut payload).cast::<()>()),
        });

        let max_helpers = (workers - 1).min(num_chunks - 1);
        let mut skip_shard = None;
        for _ in 0..max_helpers {
            let raw_arc = Arc::into_raw(Arc::clone(&shared)).cast_mut();
            // SAFETY: `raw_arc` is 8-byte aligned with `TaskNode` at offset 0.
            let job = unsafe { TaskNode::tag_container(raw_arc) };
            WORKER_TLS.with(|tls| {
                if let Some(idx) = tls.bound_to(self)
                    && self.shard_owner_unpinned(tls, idx)
                {
                    skip_shard = Some(idx);
                    if let Err(unfit) = self.shards[idx].deque.push(job) {
                        Self::drop_unexecuted_job(unfit);
                    }
                } else {
                    self.global_injector.push(job);
                }
            });
        }
        self.wake_idle_peers(max_helpers, skip_shard);

        {
            let _fence = GangRevokeFence { shared: &shared };
            payload.drain_chunks();
        }

        let maybe_panic = payload
            .panic_slot
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(p) = maybe_panic {
            resume_unwind(p);
        }
    }
}

impl Drop for UnifiedRuntime {
    fn drop(&mut self) {
        self.inner.stopping.store(true, Ordering::Release);
        for shard in &self.inner.shards {
            shard.poller.wake();
        }
        let handles = {
            let mut guard = self
                .inner
                .workers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            core::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
        loop {
            let sub_handles = {
                let mut guard = self
                    .inner
                    .substitutes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                core::mem::take(&mut *guard)
            };
            if sub_handles.is_empty() {
                break;
            }
            for handle in sub_handles {
                let _ = handle.join();
            }
        }

        // Drain any residual queued references so shutting down leaks zero `Arc`s.
        for shard in &self.inner.shards {
            while let Some(job) = shard.deque.pop() {
                RuntimeInner::drop_unexecuted_job(job);
            }
            while let Some(job) = shard.mailbox.pop() {
                RuntimeInner::drop_unexecuted_job(job);
            }
        }
        while let Some(job) = self.inner.global_injector.pop() {
            RuntimeInner::drop_unexecuted_job(job);
        }
    }
}
