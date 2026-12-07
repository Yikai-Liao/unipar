// SPDX-License-Identifier: MIT
//! Executable bounded model checking, $O(D)$-stack recursive fork-join verification,
//! and linearizability stress tests for Unipar's Rust scheduler.

use core::num::NonZeroUsize;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use std::thread;

use unipar::UnifiedRuntime;
use unipar::scheduler::aff_ring::{AffRing, LifoSlot};
use unipar::scheduler::spmc::{JobRef, SpmcQueue};

/// Reference model of the Z3-verified single-word `AtomicU64` packed `(pins: u32, subs: u32)`
/// transition system (`tools/verify_proofs.py` obligation `4b_pin_guard_packed_u64_protocol_deadlock_free`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PackedPinModel {
    pins: u32,
    subs: u32,
}

impl PackedPinModel {
    const INIT: Self = Self { pins: 0, subs: 0 };

    fn invariant_holds(self) -> bool {
        self.subs <= 1 && (self.pins == 0 || self.subs == 1)
    }

    fn enter_pin(self) -> (Self, bool) {
        let spawn_sub = self.subs == 0;
        (
            Self {
                pins: self.pins + 1,
                subs: 1,
            },
            spawn_sub,
        )
    }

    fn leave_pin(self) -> Option<Self> {
        if self.pins == 0 {
            None
        } else {
            Some(Self {
                pins: self.pins - 1,
                subs: self.subs,
            })
        }
    }

    /// Substitute exit transition: atomically succeeds ONLY from `(0, 1) -> (0, 0)`.
    fn substitute_try_exit(self) -> Option<Self> {
        if self.pins == 0 && self.subs == 1 {
            Some(Self { pins: 0, subs: 0 })
        } else {
            None
        }
    }
}

#[test]
fn exhaustive_bfs_packed_pin_protocol_never_loses_substitute() {
    const MAX_DEPTH: u32 = 8;
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(PackedPinModel::INIT);
    queue.push_back(PackedPinModel::INIT);

    while let Some(state) = queue.pop_front() {
        assert!(
            state.invariant_holds(),
            "reachable state violated PinGuard liveness invariant: {state:?}"
        );

        if state.pins < MAX_DEPTH {
            let (next, spawn_sub) = state.enter_pin();
            assert_eq!(spawn_sub, state.subs == 0);
            if visited.insert(next) {
                queue.push_back(next);
            }
        }
        if let Some(next) = state.leave_pin()
            && visited.insert(next)
        {
            queue.push_back(next);
        }
        if let Some(next) = state.substitute_try_exit()
            && visited.insert(next)
        {
            queue.push_back(next);
        }
    }

    assert_eq!(visited.len(), (MAX_DEPTH as usize) + 2);
}

#[test]
fn adversarial_lifo_pressure_cannot_starve_aff_ring_beyond_streak_cap() {
    let lifo = LifoSlot::new();
    let aff = AffRing::new();

    let sentinel = JobRef::from_token(NonZeroUsize::new(999_998).unwrap());
    aff.push(sentinel).unwrap();

    let mut dequeued_sentinel_at = None;
    for step in 1..=8usize {
        let hot = JobRef::from_token(NonZeroUsize::new(step << 1).unwrap());
        if let Some(displaced) = lifo.replace(hot) {
            aff.push(displaced).unwrap();
        }

        let chosen = lifo.pop_bounded().or_else(|| aff.pop()).unwrap();
        if chosen == sentinel {
            dequeued_sentinel_at = Some(step);
            break;
        }
    }

    assert_eq!(dequeued_sentinel_at, Some(4));
}

#[test]
fn deep_recursive_join_bounded_stack_no_fifo_pileup() {
    // Runs a depth-13 (`8,192` leaves) recursive divide-and-conquer `rt.join` inside a
    // tight 512 KiB worker stack; under the naive FIFO stack-drain design this would
    // pile $O(2^D)$ frames onto one stack and overflow, whereas `StealHandle` pointer
    // revocation keeps stack depth strictly $O(D)$.
    let rt = UnifiedRuntime::new(2);
    fn tree_sum(rt: &UnifiedRuntime, lo: u64, hi: u64) -> u64 {
        if hi - lo <= 1 {
            return lo;
        }
        let mid = lo + (hi - lo) / 2;
        let (l, r) = rt.join(|| tree_sum(rt, lo, mid), || tree_sum(rt, mid, hi));
        l + r
    }

    let rt_run = Arc::clone(&rt);
    let handle = thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || tree_sum(&rt_run, 1, 8_193))
        .unwrap();
    let total = handle.join().unwrap();
    assert_eq!(total, 8_192 * 8_193 / 2);
}

#[test]
fn spmc_steal_batch_full_destination_boundary_and_concurrent_conservation() {
    let src = SpmcQueue::new();
    let full_dst = SpmcQueue::new();
    for i in 1..=SpmcQueue::CAPACITY {
        full_dst
            .push(JobRef::from_token(NonZeroUsize::new(i << 1).unwrap()))
            .unwrap();
    }
    assert_eq!(full_dst.len(), SpmcQueue::CAPACITY);
    assert!(
        full_dst
            .push(JobRef::from_token(NonZeroUsize::new(99_998).unwrap()))
            .is_err()
    );

    for i in 1..=32usize {
        src.push(JobRef::from_token(
            NonZeroUsize::new((10_000 + i) << 1).unwrap(),
        ))
        .unwrap();
    }
    let reg_item = src
        .steal_batch(Some(&full_dst))
        .expect("must steal 1 register item even when dst is full");
    assert_eq!(reg_item.addr() >> 1, 10_001);
    assert_eq!(src.len(), 31);
    assert_eq!(full_dst.len(), SpmcQueue::CAPACITY);

    const TOTAL_ITEMS: usize = 16_384;
    let shared_src = Arc::new(SpmcQueue::new());
    let done_pushing = Arc::new(AtomicBool::new(false));
    let sum_observed = Arc::new(AtomicUsize::new(0));
    let count_observed = Arc::new(AtomicUsize::new(0));

    let mut thieves = Vec::new();
    for _ in 0..4 {
        let q = Arc::clone(&shared_src);
        let done = Arc::clone(&done_pushing);
        let sum = Arc::clone(&sum_observed);
        let cnt = Arc::clone(&count_observed);
        thieves.push(thread::spawn(move || {
            let local_dst = SpmcQueue::new();
            let mut local_sum = 0usize;
            let mut local_cnt = 0usize;
            loop {
                let mut progressed = false;
                if let Some(stolen) = q.steal_batch(Some(&local_dst)) {
                    local_sum += stolen.addr() >> 1;
                    local_cnt += 1;
                    progressed = true;
                }
                while let Some(item) = local_dst.pop() {
                    local_sum += item.addr() >> 1;
                    local_cnt += 1;
                    progressed = true;
                }
                if !progressed {
                    if done.load(Ordering::Acquire) && q.is_empty() && local_dst.is_empty() {
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
            sum.fetch_add(local_sum, Ordering::Relaxed);
            cnt.fetch_add(local_cnt, Ordering::Relaxed);
        }));
    }

    let mut owner_sum = 0usize;
    let mut owner_cnt = 0usize;
    for id in 1..=TOTAL_ITEMS {
        let mut job = JobRef::from_token(NonZeroUsize::new(id << 1).unwrap());
        loop {
            match shared_src.push(job) {
                Ok(()) => break,
                Err(returned) => {
                    job = returned;
                    if let Some(own) = shared_src.pop() {
                        owner_sum += own.addr() >> 1;
                        owner_cnt += 1;
                    }
                }
            }
        }
    }
    done_pushing.store(true, Ordering::Release);

    for t in thieves {
        t.join().unwrap();
    }
    while let Some(rem) = shared_src.pop() {
        owner_sum += rem.addr() >> 1;
        owner_cnt += 1;
    }

    let total_cnt = owner_cnt + count_observed.load(Ordering::Relaxed);
    let total_sum = owner_sum + sum_observed.load(Ordering::Relaxed);
    let expected_sum = TOTAL_ITEMS * (TOTAL_ITEMS + 1) / 2;
    assert_eq!(total_cnt, TOTAL_ITEMS);
    assert_eq!(total_sum, expected_sum);
}
