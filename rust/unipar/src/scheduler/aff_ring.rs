// SPDX-License-Identifier: MIT
//! Zero-atomic shard-local affinity ring (`AffRing`), bounded LIFO slot (`LifoSlot`),
//! and cross-thread lock-free MPMC shard inbox (`Mailbox`) preserving Strict Provenance.

use core::cell::Cell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::collections::VecDeque;
use std::sync::Mutex;

use super::spmc::{CachePadded, JobRef};

/// Zero-atomic thread-local bounded LIFO slot (`streak < 3`) preventing tail starvation.
#[derive(Debug)]
pub struct LifoSlot {
    slot: Cell<*mut ()>,
    streak: Cell<u32>,
}

impl Default for LifoSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl LifoSlot {
    /// Maximum consecutive LIFO pops before yielding to FIFO rings.
    pub const MAX_STREAK: u32 = 3;

    /// Creates an empty LIFO slot.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slot: Cell::new(ptr::null_mut()),
            streak: Cell::new(0),
        }
    }

    /// Returns `true` when an item is currently parked in the LIFO slot.
    #[must_use]
    pub fn is_occupied(&self) -> bool {
        !self.slot.get().is_null()
    }

    /// Installs `item` into the LIFO slot, returning any displaced older item so the
    /// caller can spill it into `AffRing` or `SpmcQueue`.
    #[must_use]
    pub fn replace(&self, item: JobRef) -> Option<JobRef> {
        let prev = self.slot.replace(item.as_ptr());
        JobRef::try_from_ptr(prev)
    }

    /// Pops the LIFO item only if the consecutive streak is below [`Self::MAX_STREAK`].
    /// Resets the streak counter whenever the cap is reached or the slot is empty.
    #[must_use]
    pub fn pop_bounded(&self) -> Option<JobRef> {
        let raw = self.slot.get();
        let cur = self.streak.get();
        if !raw.is_null() && cur < Self::MAX_STREAK {
            self.streak.set(cur + 1);
            self.slot.set(ptr::null_mut());
            return JobRef::try_from_ptr(raw);
        }
        self.streak.set(0);
        None
    }

    /// Unconditionally extracts any parked LIFO item (used during `PinGuard`,
    /// `compute_in_place` peer-wake flushes, and fallback drains).
    #[must_use]
    pub fn take_any(&self) -> Option<JobRef> {
        self.streak.set(0);
        JobRef::try_from_ptr(self.slot.replace(ptr::null_mut()))
    }
}

/// Zero-atomic shard-affinitized thread-local FIFO ring (4096 slots).
///
/// Uses `Cell<*mut ()>` interior mutability so pointer provenance is preserved without
/// creating `&mut` references across reentrant `PinGuard` or `compute_in_place` polls.
pub struct AffRing {
    head: Cell<u32>,
    tail: Cell<u32>,
    slots: Box<[Cell<*mut ()>; Self::CAPACITY]>,
}

impl core::fmt::Debug for AffRing {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AffRing")
            .field("len", &self.len())
            .field("capacity", &Self::CAPACITY)
            .finish()
    }
}

impl Default for AffRing {
    fn default() -> Self {
        Self::new()
    }
}

impl AffRing {
    /// Fixed power-of-two capacity matching `worker_tls::aff_cap` in C++.
    pub const CAPACITY: usize = 4096;
    const MASK: usize = Self::CAPACITY - 1;

    /// Allocates an empty thread-local affinity ring.
    #[must_use]
    pub fn new() -> Self {
        let vec: Vec<Cell<*mut ()>> = (0..Self::CAPACITY)
            .map(|_| Cell::new(ptr::null_mut()))
            .collect();
        let slots = vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact capacity allocated"));
        Self {
            head: Cell::new(0),
            tail: Cell::new(0),
            slots,
        }
    }

    /// Number of queued affinity items on this shard.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tail.get().wrapping_sub(self.head.get()) as usize
    }

    /// Returns `true` if no affinity items are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.head.get() == self.tail.get()
    }

    /// Pushes a shard-affinitized item with zero atomic instructions.
    pub fn push(&self, item: JobRef) -> Result<(), JobRef> {
        let h = self.head.get();
        let t = self.tail.get();
        if (t.wrapping_sub(h) as usize) == Self::CAPACITY {
            return Err(item);
        }
        self.slots[(t as usize) & Self::MASK].set(item.as_ptr());
        self.tail.set(t.wrapping_add(1));
        Ok(())
    }

    /// Pops the oldest shard-affinitized item with zero atomic instructions.
    #[must_use]
    pub fn pop(&self) -> Option<JobRef> {
        let h = self.head.get();
        let t = self.tail.get();
        if h == t {
            return None;
        }
        let slot = &self.slots[(h as usize) & Self::MASK];
        let raw = slot.replace(ptr::null_mut());
        self.head.set(h.wrapping_add(1));
        JobRef::try_from_ptr(raw)
    }

    /// Flushes all private thread-local affinity work to `mailbox` so a substitute
    /// worker can drive shard-pinned tasks while this OS thread is blocked in `PinGuard`.
    pub fn flush_to_mailbox(&self, mailbox: &Mailbox) -> usize {
        let mut moved = 0;
        while let Some(item) = self.pop() {
            mailbox.push(item);
            moved += 1;
        }
        moved
    }
}

struct MailboxCell {
    seq: AtomicUsize,
    data: AtomicPtr<()>,
}

/// Bounded Vyukov MPMC ring with lock-guarded overflow queue for shard-targeted
/// cross-thread wakes and global injection.
pub struct Mailbox {
    ring: Box<[MailboxCell; Self::CAPACITY]>,
    enqueue_pos: CachePadded<AtomicUsize>,
    dequeue_pos: CachePadded<AtomicUsize>,
    overflow_nonempty: AtomicBool,
    overflow: Mutex<VecDeque<JobRef>>,
}

impl core::fmt::Debug for Mailbox {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Mailbox")
            .field("approx_len", &self.approx_len())
            .finish()
    }
}

impl Default for Mailbox {
    fn default() -> Self {
        Self::new()
    }
}

impl Mailbox {
    /// Primary lock-free ring capacity before spilling to overflow deque.
    pub const CAPACITY: usize = 4096;
    const MASK: usize = Self::CAPACITY - 1;
    const ENQUEUE_SPIN_TRIES: usize = 64;

    /// Creates an empty cross-thread mailbox.
    #[must_use]
    pub fn new() -> Self {
        let cells: Vec<MailboxCell> = (0..Self::CAPACITY)
            .map(|i| MailboxCell {
                seq: AtomicUsize::new(i),
                data: AtomicPtr::new(ptr::null_mut()),
            })
            .collect();
        let ring = cells
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact capacity allocated"));
        Self {
            ring,
            enqueue_pos: CachePadded(AtomicUsize::new(0)),
            dequeue_pos: CachePadded(AtomicUsize::new(0)),
            overflow_nonempty: AtomicBool::new(false),
            overflow: Mutex::new(VecDeque::new()),
        }
    }

    /// Approximate number of items currently waiting in the lock-free ring.
    #[must_use]
    pub fn approx_len(&self) -> usize {
        let e = self.enqueue_pos.load(Ordering::Relaxed);
        let d = self.dequeue_pos.load(Ordering::Relaxed);
        e.saturating_sub(d)
    }

    /// Fast emptiness check across both the lock-free ring and overflow deque.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        if self.overflow_nonempty.load(Ordering::Acquire) {
            return false;
        }
        let pos = self.dequeue_pos.load(Ordering::Relaxed);
        let seq = self.ring[pos & Self::MASK].seq.load(Ordering::Acquire);
        seq != pos.wrapping_add(1)
    }

    /// Enqueues `item` from any thread without sequentially-consistent fences.
    pub fn push(&self, item: JobRef) {
        let mut pos = self.enqueue_pos.load(Ordering::Relaxed);
        for _ in 0..Self::ENQUEUE_SPIN_TRIES {
            let cell = &self.ring[pos & Self::MASK];
            let seq = cell.seq.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos as isize);
            if diff == 0 {
                match self.enqueue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        cell.data.store(item.as_ptr(), Ordering::Relaxed);
                        cell.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return;
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                break;
            } else {
                pos = self.enqueue_pos.load(Ordering::Relaxed);
            }
        }

        let mut guard = self
            .overflow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push_back(item);
        self.overflow_nonempty.store(true, Ordering::Release);
    }

    /// Pops one item from the lock-free ring or overflow deque.
    #[must_use]
    pub fn pop(&self) -> Option<JobRef> {
        let mut pos = self.dequeue_pos.load(Ordering::Relaxed);
        loop {
            let cell = &self.ring[pos & Self::MASK];
            let seq = cell.seq.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos.wrapping_add(1) as isize);
            if diff == 0 {
                match self.dequeue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let raw = cell.data.load(Ordering::Relaxed);
                        cell.seq
                            .store(pos.wrapping_add(Self::CAPACITY), Ordering::Release);
                        return JobRef::try_from_ptr(raw);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                break;
            } else {
                pos = self.dequeue_pos.load(Ordering::Relaxed);
            }
        }

        if !self.overflow_nonempty.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self
            .overflow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let item = guard.pop_front();
        if guard.is_empty() {
            self.overflow_nonempty.store(false, Ordering::Release);
        }
        item
    }

    /// Pops one item and batch-drains up to 63 additional items directly into
    /// the caller's thread-local `AffRing` (`cpp/src/scheduler.cpp` batch drain).
    #[must_use]
    pub fn pop_and_drain_to_aff(&self, aff: &AffRing) -> Option<JobRef> {
        let first = self.pop()?;
        for _ in 0..63 {
            let Some(extra) = self.pop() else {
                break;
            };
            if let Err(unfit) = aff.push(extra) {
                self.push(unfit);
                break;
            }
        }
        Some(first)
    }
}
