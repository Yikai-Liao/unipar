// SPDX-License-Identifier: MIT
//! Bounded 4096-slot lock-free SPMC FIFO work-stealing ring buffer.
//!
//! Preserves full Strict Provenance via `NonNull<()>` / `AtomicPtr<()>` slots and
//! uses only `Acquire`, `Release`, and `AcqRel` atomic orderings with zero
//! sequentially-consistent fences on either push or batch steal.

use core::ops::{Deref, DerefMut};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// 128-byte cache-line padding matching Apple M-series and modern x86_64 prefetcher lines.
#[repr(C, align(128))]
#[derive(Debug, Default)]
pub struct CachePadded<T>(pub T);

impl<T> Deref for CachePadded<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Non-null provenance-preserving tagged work item transported through scheduler queues.
///
/// Even addresses (`bit 0 == 0`) encode owned heap `AsyncTask` pointers; odd addresses
/// (`bit 0 == 1`) encode `TaskNode` pointers derived via `ptr.map_addr(|a| a | 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct JobRef(NonNull<()>);

// SAFETY: `JobRef` only wraps thread-safe scheduler task pointers (`AsyncTask` or `Send`
// synchronization handles) coordinated by atomic claim/release protocols.
unsafe impl Send for JobRef {}
// SAFETY: `JobRef` is an immutable tagged handle copied by value across worker threads.
unsafe impl Sync for JobRef {}

impl JobRef {
    /// Wraps a non-null provenance-carrying pointer.
    #[must_use]
    pub(crate) const fn from_ptr(ptr: NonNull<()>) -> Self {
        Self(ptr)
    }

    /// Wraps a non-zero integer token for queue-level unit tests without dereferencing.
    #[must_use]
    pub fn from_token(token: core::num::NonZeroUsize) -> Self {
        let p = ptr::without_provenance_mut::<()>(token.get());
        // SAFETY: `token` is guaranteed non-zero by `NonZeroUsize`.
        Self(unsafe { NonNull::new_unchecked(p) })
    }

    /// Attempts to wrap a raw `*mut ()`, returning `None` for null.
    #[must_use]
    pub(crate) fn try_from_ptr(raw: *mut ()) -> Option<Self> {
        NonNull::new(raw).map(Self)
    }

    /// Returns the underlying provenance-preserving raw pointer.
    #[must_use]
    pub const fn as_ptr(self) -> *mut () {
        self.0.as_ptr()
    }

    /// Returns the numeric address portion (for tag inspection or token tests only).
    #[must_use]
    pub fn addr(self) -> usize {
        self.0.addr().get()
    }
}

/// Bounded SPMC FIFO work-stealing ring buffer for unpinned tasks.
pub struct SpmcQueue {
    head: CachePadded<AtomicU64>,
    tail: CachePadded<AtomicU64>,
    slots: CachePadded<[AtomicPtr<()>; Self::CAPACITY]>,
}

impl core::fmt::Debug for SpmcQueue {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SpmcQueue")
            .field("len", &self.len())
            .field("capacity", &Self::CAPACITY)
            .finish()
    }
}

impl Default for SpmcQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl SpmcQueue {
    /// Fixed power-of-two ring capacity matching `cpp/src/scheduler.cpp`.
    pub const CAPACITY: usize = 4096;
    const MASK: usize = Self::CAPACITY - 1;
    const MAX_STEAL_BATCH: usize = 16;

    /// Creates an empty SPMC ring buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            head: CachePadded(AtomicU64::new(0)),
            tail: CachePadded(AtomicU64::new(0)),
            slots: CachePadded(core::array::from_fn(|_| AtomicPtr::new(ptr::null_mut()))),
        }
    }

    /// Approximate queue occupancy using relaxed loads.
    #[must_use]
    pub fn len(&self) -> usize {
        let t = self.tail.load(Ordering::Relaxed);
        let h = self.head.load(Ordering::Relaxed);
        let diff = t.wrapping_sub(h) as i64;
        if diff > 0 { diff as usize } else { 0 }
    }

    /// Returns `true` when the ring has no queued items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pushes an item onto the tail of the ring.
    ///
    /// Must only be called by the shard owner thread while unpinned.
    pub fn push(&self, item: JobRef) -> Result<(), JobRef> {
        let t = self.tail.load(Ordering::Relaxed);
        let h = self.head.load(Ordering::Acquire);
        if t.wrapping_sub(h) >= Self::CAPACITY as u64 {
            return Err(item);
        }
        self.slots[(t as usize) & Self::MASK].store(item.as_ptr(), Ordering::Relaxed);
        self.tail.store(t.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pops one FIFO item from the head of the ring.
    ///
    /// Safe for concurrent invocation by both the owner and stealing peers.
    #[must_use]
    pub fn pop(&self) -> Option<JobRef> {
        let mut h = self.head.load(Ordering::Relaxed);
        loop {
            let t = self.tail.load(Ordering::Acquire);
            if (t.wrapping_sub(h) as i64) <= 0 {
                return None;
            }
            let raw = self.slots[(h as usize) & Self::MASK].load(Ordering::Relaxed);
            match self.head.compare_exchange_weak(
                h,
                h.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return JobRef::try_from_ptr(raw),
                Err(actual) => h = actual,
            }
        }
    }

    /// Steals up to half of available items (`<= 16`) into `dst` in one `AcqRel` CAS,
    /// returning the first stolen item directly in registers.
    ///
    /// When `dst` is `Some`, `dst` must be distinct from `self` and exclusively owned
    /// by the calling worker thread.
    #[must_use]
    pub fn steal_batch(&self, dst: Option<&Self>) -> Option<JobRef> {
        let Some(dst) = dst.filter(|d| !ptr::eq(*d, self)) else {
            return self.pop();
        };
        let mut batch = [ptr::null_mut(); Self::MAX_STEAL_BATCH];
        let mut h = self.head.load(Ordering::Relaxed);
        loop {
            let t = self.tail.load(Ordering::Acquire);
            let avail = t.wrapping_sub(h) as i64;
            if avail <= 0 {
                return None;
            }

            let dst_t = dst.tail.load(Ordering::Relaxed);
            let dst_h = dst.head.load(Ordering::Acquire);
            let dst_used = dst_t.wrapping_sub(dst_h) as usize;
            let dst_free = Self::CAPACITY.saturating_sub(dst_used);
            let max_take = Self::MAX_STEAL_BATCH.min(dst_free.saturating_add(1));
            let half = ((avail as usize).saturating_add(1)) / 2;
            let take = max_take.min(half).max(1);

            for (offset, slot) in batch.iter_mut().take(take).enumerate() {
                let idx = (h.wrapping_add(offset as u64) as usize) & Self::MASK;
                *slot = self.slots[idx].load(Ordering::Relaxed);
            }

            match self.head.compare_exchange_weak(
                h,
                h.wrapping_add(take as u64),
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    for (i, &raw) in batch.iter().enumerate().take(take).skip(1) {
                        let dst_idx = (dst_t.wrapping_add((i - 1) as u64) as usize) & Self::MASK;
                        dst.slots[dst_idx].store(raw, Ordering::Relaxed);
                    }
                    if take > 1 {
                        dst.tail
                            .store(dst_t.wrapping_add((take - 1) as u64), Ordering::Release);
                    }
                    return JobRef::try_from_ptr(batch[0]);
                }
                Err(actual) => h = actual,
            }
        }
    }
}
