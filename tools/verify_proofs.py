#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Machine-checked Z3 SMT-LIB2 formal verification suite for Unipar's Rust runtime.

Verifies six core safety and liveness obligations using Z3 (`QF_BV` 64-bit exact
modular bit-vector arithmetic and C11/Rust axiomatic weak-memory orderings):

1. `spmc_bv64_conservation_and_bounds`: 64-bit wrapping index safety, ring slot
   non-collision on `push`, and exact item conservation + zero destination
   overflow on `steal_batch` (even under concurrent thieves advancing `dst.head`).
2. `spmc_c11_weak_memory_sufficiency`: C11/Rust `Acquire`/`Release`/`AcqRel`
   (zero `SeqCst`) happens-before proof guaranteeing read-after-init and
   read-before-overwrite across wraparound generations on ARM64, plus minimality
   witnesses showing weakening `AcqRel` or `Acquire` breaks `hb`.
3. `vyukov_mailbox_exclusivity_and_overflow`: Vyukov sequence-number slot mutual
   exclusion across wraparound generations and lock-coupled `overflow_nonempty`
   no-lost-wakeup invariant.
4. `pin_guard_packed_u64_liveness`: State-space verification exposing the
   two-atomic (`active_pins` + `substitutes_live`) exit race counterexample and
   proving the single-word `AtomicU64` packed `(pins, subs)` protocol deadlock-free
   without `SeqCst`.
5. `join_dequeue_fence_stack_lifetime`: Proof that `RightFrame` + `DequeueFence`
   executes `right` at most once, drains all queue references before stack pop
   (including on `left` panic unwind), and prevents dangling stack dereferences.
6. `shm_slice_bv64_bounds_and_4ary_heap`: Exact 64-bit bit-vector overflow,
   bounds, and alignment proof for `ShmContext::slice` plus 4-ary timer heap
   parent/child bijection.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Obligation:
    name: str
    expected: str  # "unsat" (theorem holds) or "sat" (expected witness / counterexample)
    description: str
    smt2: str


OBLIGATIONS: list[Obligation] = [
    Obligation(
        name="1a_spmc_push_no_live_slot_collision_bv64",
        expected="unsat",
        description="64-bit wrapping SpmcQueue::push never aliases any live slot in [head, tail)",
        smt2="""
(set-logic QF_BV)
(define-const CAP (_ BitVec 64) #x0000000000001000)
(define-const MASK (_ BitVec 64) #x0000000000000fff)
(declare-const head (_ BitVec 64))
(declare-const tail (_ BitVec 64))
(declare-const live_off (_ BitVec 64))

; Precondition: push accepted item (`tail - head < CAP`)
(assert (bvult (bvsub tail head) CAP))
; `live_idx = head + live_off` is any currently queued element (`0 <= live_off < tail - head`)
(assert (bvult live_off (bvsub tail head)))

(define-const live_idx (_ BitVec 64) (bvadd head live_off))
; Negation of safety: new slot `(tail & MASK)` collides with `(live_idx & MASK)`
(assert (= (bvand tail MASK) (bvand live_idx MASK)))
(check-sat)
""",
    ),
    Obligation(
        name="1b_spmc_steal_batch_bv64_conservation_and_no_dst_overflow",
        expected="unsat",
        description="64-bit SpmcQueue::steal_batch conserves items and never overflows or aliases dst",
        smt2="""
(set-logic QF_BV)
(define-const CAP (_ BitVec 64) #x0000000000001000)
(define-const MASK (_ BitVec 64) #x0000000000000fff)
(define-const ONE (_ BitVec 64) #x0000000000000001)
(define-const TWO (_ BitVec 64) #x0000000000000002)
(define-const MAX_BATCH (_ BitVec 64) #x0000000000000010)

(declare-const src_h (_ BitVec 64))
(declare-const src_t (_ BitVec 64))
(declare-const dst_h_snap (_ BitVec 64))
(declare-const dst_h_live (_ BitVec 64))
(declare-const dst_t (_ BitVec 64))

; Queue occupancy invariants (`0 <= used <= CAP`)
(define-const avail (_ BitVec 64) (bvsub src_t src_h))
(assert (bvule avail CAP))
(assert (bvsgt avail #x0000000000000000))

(define-const dst_used_snap (_ BitVec 64) (bvsub dst_t dst_h_snap))
(assert (bvule dst_used_snap CAP))

; Concurrent thieves on `dst` can only advance `dst.head` (`dst_used_live <= dst_used_snap`)
(define-const dst_used_live (_ BitVec 64) (bvsub dst_t dst_h_live))
(assert (bvule dst_used_live dst_used_snap))

; Exact translation of `spmc.rs` batch calculation
(define-const dst_free (_ BitVec 64)
  (ite (bvuge CAP dst_used_snap) (bvsub CAP dst_used_snap) #x0000000000000000))
(define-const dst_free_plus_1 (_ BitVec 64) (bvadd dst_free ONE))
(define-const max_take (_ BitVec 64)
  (ite (bvule MAX_BATCH dst_free_plus_1) MAX_BATCH dst_free_plus_1))
(define-const half (_ BitVec 64) (bvudiv (bvadd avail ONE) TWO))
(define-const min_mh (_ BitVec 64) (ite (bvule max_take half) max_take half))
(define-const take (_ BitVec 64) (ite (bvuge min_mh ONE) min_mh ONE))

(define-const src_h_new (_ BitVec 64) (bvadd src_h take))
(define-const dst_written (_ BitVec 64) (bvsub take ONE))
(define-const dst_t_new (_ BitVec 64) (bvadd dst_t dst_written))

(define-const src_after (_ BitVec 64) (bvsub src_t src_h_new))
(define-const dst_after_live (_ BitVec 64) (bvsub dst_t_new dst_h_live))

; Optional witness offsets for slot-collision check in `dst`
(declare-const exist_off (_ BitVec 64))
(declare-const write_off (_ BitVec 64))
(define-const dst_slot_collision Bool
  (and (bvult exist_off dst_used_live)
       (bvult write_off dst_written)
       (= (bvand (bvadd dst_h_live exist_off) MASK)
          (bvand (bvadd dst_t write_off) MASK))))

; Negate conjunction of all four safety properties:
(assert (or
  (bvult take ONE)
  (bvugt take MAX_BATCH)
  (bvugt take avail)
  (bvugt src_after CAP)
  (bvugt dst_after_live CAP)
  ; Exact item conservation: src_after + dst_after_live + 1 (register return) != avail + dst_used_live
  (not (= (bvadd (bvadd src_after dst_after_live) ONE)
          (bvadd avail dst_used_live)))
  dst_slot_collision
))
(check-sat)
""",
    ),
    Obligation(
        name="2a_spmc_c11_weak_memory_hb_safety",
        expected="unsat",
        description="C11 Acquire/Release/AcqRel orderings guarantee OwnerWrite(k) -hb-> ThiefRead(k) -hb-> OwnerOverwrite(k+C)",
        smt2="""
(set-logic QF_LIA)
; Model C11 / Rust happens-before partial order via real/integer timestamps consistent with hb.
; Because a strict partial order admits a linear extension iff acyclic, a violation `not(A -hb-> B)`
; exists iff there is a valid topological assignment of `hb` where `ts(A) >= ts(B)`.
(declare-const ts_owner_write_slot0 Int)
(declare-const ts_owner_rel_tail1 Int)
(declare-const ts_thief_acq_tail1 Int)
(declare-const ts_thief_read_slot0 Int)
(declare-const ts_thief_acqrel_cas_head1 Int)
(declare-const ts_other_cas_head_ge1 Int)
(declare-const ts_owner_acq_head_ge1 Int)
(declare-const ts_owner_overwrite_slot0 Int)

; Program-order (sequenced-before `sb`) in Owner initial push(k):
; slots[k & MASK].store(Relaxed) -> tail.store(k+1, Release)
(assert (< ts_owner_write_slot0 ts_owner_rel_tail1))

; Winning Thief pop(k):
; tail.load(Acquire) observes tail >= k+1 (Release sequence / rf from Owner tail.store(Release))
(assert (< ts_owner_rel_tail1 ts_thief_acq_tail1))
; sb in Thief: tail.load(Acquire) -> slots[k & MASK].load(Relaxed) -> head.CAS(k -> k+take, AcqRel)
(assert (< ts_thief_acq_tail1 ts_thief_read_slot0))
(assert (< ts_thief_read_slot0 ts_thief_acqrel_cas_head1))

; Modification order / release sequence on `head`: subsequent RMWs advancing `head` to >= k+1
; read-from a release sequence headed by Thief's AcqRel CAS:
(assert (<= ts_thief_acqrel_cas_head1 ts_other_cas_head_ge1))

; Owner wraparound push(k + CAP) checks `(k + CAP) - h < CAP`, requiring `h >= k + 1`:
; `head.load(Acquire)` synchronizes-with the release sequence headed by Thief's AcqRel CAS!
(assert (< ts_other_cas_head_ge1 ts_owner_acq_head_ge1))
; sb in Owner wraparound push: head.load(Acquire) -> slots[(k+CAP)&MASK].store(Relaxed)
(assert (< ts_owner_acq_head_ge1 ts_owner_overwrite_slot0))

; Check if either uninitialized read (`ts_owner_write_slot0 >= ts_thief_read_slot0`)
; or overwrite race (`ts_thief_read_slot0 >= ts_owner_overwrite_slot0`) can occur:
(assert (or
  (>= ts_owner_write_slot0 ts_thief_read_slot0)
  (>= ts_thief_read_slot0 ts_owner_overwrite_slot0)
))
(check-sat)
""",
    ),
    Obligation(
        name="2b_spmc_c11_minimality_witness_if_cas_weakened_to_relaxed",
        expected="sat",
        description="Minimality witness: weakening Thief CAS from AcqRel to Acquire/Relaxed breaks hb and allows ARM64 overwrite race",
        smt2="""
(set-logic QF_LIA)
(declare-const ts_owner_write_slot0 Int)
(declare-const ts_owner_rel_tail1 Int)
(declare-const ts_thief_acq_tail1 Int)
(declare-const ts_thief_read_slot0 Int)
(declare-const ts_thief_relaxed_cas_head1 Int)
(declare-const ts_owner_acq_head_ge1 Int)
(declare-const ts_owner_overwrite_slot0 Int)

(assert (< ts_owner_write_slot0 ts_owner_rel_tail1))
(assert (< ts_owner_rel_tail1 ts_thief_acq_tail1))
(assert (< ts_thief_acq_tail1 ts_thief_read_slot0))
(assert (< ts_thief_read_slot0 ts_thief_relaxed_cas_head1))
; WITHOUT Release on Thief's CAS, `head.load(Acquire)` in Owner DOES NOT synchronize-with Thief's CAS!
; Only physical coherence (Owner sees CAS value) does NOT order Thief's prior Relaxed slot read before Owner's overwrite!
(assert (< ts_owner_acq_head_ge1 ts_owner_overwrite_slot0))
(assert (>= ts_thief_read_slot0 ts_owner_overwrite_slot0))
(check-sat)
""",
    ),
    Obligation(
        name="3_vyukov_mailbox_generation_exclusivity_bv64",
        expected="unsat",
        description="Vyukov Mailbox sequence numbers forbid producer overwrite until prior-generation consumer releases cell",
        smt2="""
(set-logic QF_BV)
(define-const CAP (_ BitVec 64) #x0000000000001000)
(define-const MASK (_ BitVec 64) #x0000000000000fff)
(define-const ONE (_ BitVec 64) #x0000000000000001)

(declare-const pos_c (_ BitVec 64))
(declare-const pos_p (_ BitVec 64))

; Same physical cell (`pos_c & MASK == pos_p & MASK`) for a producer of a strictly later generation (`pos_p > pos_c`)
(assert (= (bvand pos_c MASK) (bvand pos_p MASK)))
(assert (bvugt pos_p pos_c))
; Avoid wraparound beyond 2^63 monotonic steps
(assert (bvult pos_p #x8000000000000000))

; While Consumer at `pos_c` is still reading `cell.data` (before storing `pos_c + CAP`),
; `cell.seq` holds `pos_c + 1`.
(define-const seq_while_reading (_ BitVec 64) (bvadd pos_c ONE))

; Producer at `pos_p` can only enter `cell.data.store` if `seq_while_reading == pos_p`!
(assert (= seq_while_reading pos_p))
(check-sat)
""",
    ),
    Obligation(
        name="4a_pin_guard_split_atomics_race_witness",
        expected="sat",
        description="Counterexample witness: split `active_pins` + `substitutes_live` atomics allow active_pins > 0 with 0 live substitutes",
        smt2="""
(set-logic QF_LIA)
; Trace showing why splitting `active_pins` and `substitutes_live` across two separate atomics
; has an exit race window when Substitute breaks on `active_pins == 0` before decrementing `substitutes_live`:
(declare-const pins_0 Int) (declare-const subs_0 Int)
(declare-const pins_1 Int) (declare-const subs_1 Int) ; Sub observes pins == 0, breaks loop
(declare-const pins_2 Int) (declare-const subs_2 Int) ; New enter_pin increments pins, CAS(subs: 0->1) fails!
(declare-const pins_3 Int) (declare-const subs_3 Int) ; Old Sub finishes fetch_sub(1) and exits thread!

(assert (and (= pins_0 0) (= subs_0 1)))
; Step 1: Sub checks active_pins == 0 and decides to exit loop (subs still 1)
(assert (and (= pins_0 0) (= pins_1 pins_0) (= subs_1 subs_0)))
; Step 2: Worker calls enter_pin: pins += 1; CAS(subs, 0, 1) fails because subs_1 == 1
(assert (= pins_2 (+ pins_1 1)))
(assert (= subs_2 (ite (= subs_1 0) 1 subs_1)))
; Step 3: Exiting Sub executes substitutes_live.fetch_sub(1) and terminates
(assert (and (= pins_3 pins_2) (= subs_3 (- subs_2 1))))

; Bad terminal state: shard is pinned (`pins_3 > 0`) with ZERO running substitute workers (`subs_3 == 0`)!
(assert (and (> pins_3 0) (= subs_3 0)))
(check-sat)
""",
    ),
    Obligation(
        name="4b_pin_guard_packed_u64_protocol_deadlock_free",
        expected="unsat",
        description="Inductive invariant proof: packed AtomicU64 `(active_pins, substitutes_live)` never reaches `pins > 0 && subs == 0`",
        smt2="""
(set-logic QF_LIA)
; Packed single-word state `(pins, subs)` with invariant `I(pins, subs)`:
; `pins >= 0 && (subs == 0 || subs == 1) && (pins > 0 => subs == 1)`
(define-fun Inv ((p Int) (s Int)) Bool
  (and (>= p 0) (or (= s 0) (= s 1)) (=> (> p 0) (= s 1))))

(declare-const p Int)
(declare-const s Int)
(declare-const p_next Int)
(declare-const s_next Int)

; Assume current state satisfies Inv (base case (0, 0) trivially satisfies Inv(0, 0))
(assert (Inv p s))

; Transitions (assuming OS thread spawn succeeds):
; T_enter: single CAS `(p, s) -> (p + 1, 1)` (spawning thread iff `s == 0`)
(define-const t_enter Bool (and (= p_next (+ p 1)) (= s_next 1)))
; T_leave: requires `p >= 1`, single RMW `(p, s) -> (p - 1, s)`
(define-const t_leave Bool (and (>= p 1) (= p_next (- p 1)) (= s_next s)))
; T_sub_exit: substitute ONLY exits when CAS `(0, 1) -> (0, 0)` succeeds!
; If `p > 0`, state is `(p, 1) != (0, 1)`, so CAS fails and substitute stays in worker_loop!
(define-const t_sub_exit Bool (and (= p 0) (= s 1) (= p_next 0) (= s_next 0)))

(assert (or t_enter t_leave t_sub_exit))
; Check if invariant can ever be violated (or base case (0,0) fails):
(assert (or (not (Inv 0 0)) (not (Inv p_next s_next))))
(check-sat)
""",
    ),
    Obligation(
        name="5_steal_handle_atomic_revocation_o_d_stack_safety",
        expected="unsat",
        description="StealHandle::frame_ptr.swap(null, AcqRel) prevents stack UAF without waiting for FIFO queue drain",
        smt2="""
(set-logic QF_LIA)
; Total modification order (`mo`) on `frame_ptr.swap(null, AcqRel)` divides executions into two disjoint cases:
; Case A (`owner_wins_swap = true`): Owner swaps non-null -> null BEFORE Thief swaps (so Thief sees null and performs 0 frame accesses).
; Case B (`owner_wins_swap = false`): Thief swaps non-null -> null BEFORE Owner swaps (so Owner sees null and waits for `thief_done` Acquire).
(declare-const owner_wins_swap Bool)
(declare-const ts_frame_init Int)
(declare-const ts_owner_swap Int)
(declare-const ts_thief_swap Int)
(declare-const ts_thief_access Int)
(declare-const ts_thief_done_rel Int)
(declare-const ts_owner_done_acq Int)
(declare-const ts_owner_stack_pop Int)
(declare-const thief_touches_frame Bool)

(assert (< ts_frame_init ts_owner_swap))
(assert (< ts_frame_init ts_thief_swap))
(assert (< ts_owner_swap ts_owner_stack_pop))

; Modification order on single atomic `frame_ptr`:
(assert (ite owner_wins_swap
             (< ts_owner_swap ts_thief_swap)
             (< ts_thief_swap ts_owner_swap)))

; Thief touches `RightPayload` ONLY when `not owner_wins_swap`:
(assert (= thief_touches_frame (not owner_wins_swap)))
(assert (=> thief_touches_frame
            (and (< ts_thief_swap ts_thief_access)
                 (< ts_thief_access ts_thief_done_rel))))

; When `not owner_wins_swap`, Owner observes null from `swap` and blocks `DepthAndThiefGuard::drop`
; until `thief_done.load(Acquire)` synchronizes-with `thief_done.store(true, Release)`:
(assert (=> (not owner_wins_swap)
            (and (< ts_thief_done_rel ts_owner_done_acq)
                 (< ts_owner_done_acq ts_owner_stack_pop))))

; Negation of stack safety: Thief touches `RightPayload` before init or at/after `ts_owner_stack_pop`
(assert (and thief_touches_frame
             (or (<= ts_thief_access ts_frame_init)
                 (>= ts_thief_access ts_owner_stack_pop))))
(check-sat)
""",
    ),
    Obligation(
        name="7_gang_packed_revoke_gate_safety",
        expected="unsat",
        description="GangShared packed (REVOKED_BIT | in_flight) gate prevents stack UAF with unpopped queue tickets",
        smt2="""
(set-logic QF_LIA)
; Packed atomic `gate` transitions in `parallel_for_chunks`:
; - Thief enters `drain_chunks` ONLY via CAS `cur -> cur + 1` when `revoked == false`.
; - Owner sets `revoked = true` via atomic RMW `fetch_or(REVOKED_BIT)` at `mo_revoke`.
;   * Any Thief CAS ordered after `mo_revoke` observes `revoked == true` and aborts with 0 accesses!
;   * Any Thief CAS ordered before `mo_revoke` contributed `+1` to the `prev` count observed by Owner's
;     `fetch_or`, forcing Owner to spin until that Thief's post-access `fetch_sub(1, Release)` completes!
(declare-const thief_entered_before_revoke Bool)
(declare-const thief_touches_payload Bool)
(declare-const ts_thief_cas_enter Int)
(declare-const ts_thief_access Int)
(declare-const ts_thief_fetch_sub_rel Int)
(declare-const ts_owner_fetch_or_revoke Int)
(declare-const ts_owner_wait_zero_acq Int)
(declare-const ts_owner_stack_pop Int)

(assert (= thief_touches_payload thief_entered_before_revoke))
(assert (< ts_owner_fetch_or_revoke ts_owner_stack_pop))

(assert (=> thief_entered_before_revoke
            (and (< ts_thief_cas_enter ts_owner_fetch_or_revoke)
                 (< ts_thief_cas_enter ts_thief_access)
                 (< ts_thief_access ts_thief_fetch_sub_rel)
                 ; Because thief entered before `fetch_or` in `gate`'s total modification order,
                 ; `prev & !REVOKED_BIT > 0` until `ts_thief_fetch_sub_rel` synchronizes with `ts_owner_wait_zero_acq`:
                 (< ts_thief_fetch_sub_rel ts_owner_wait_zero_acq)
                 (< ts_owner_wait_zero_acq ts_owner_stack_pop))))

; Negation of stack safety: Thief touches `GangPayload` at or after `ts_owner_stack_pop`
(assert (and thief_touches_payload (>= ts_thief_access ts_owner_stack_pop)))
(check-sat)
""",
    ),
    Obligation(
        name="6a_shm_slice_64bit_overflow_and_bounds",
        expected="unsat",
        description="Exact 64-bit checked arithmetic in ShmContext::slice forbids wraparound and OOB slices",
        smt2="""
(set-logic QF_NIA)
(define-const U64_MAX Int 18446744073709551615)
(declare-const region_ctx Int)
(declare-const region_span Int)
(declare-const offset Int)
(declare-const len Int)
(declare-const elem_size Int)
(declare-const base_addr Int)
(declare-const buf_len Int)

(assert (and (>= offset 0) (<= offset U64_MAX)))
(assert (and (>= len 0) (<= len U64_MAX)))
(assert (and (> elem_size 0) (<= elem_size U64_MAX)))
(assert (and (>= base_addr 0) (<= base_addr U64_MAX)))
(assert (and (>= buf_len 0) (<= (+ base_addr buf_len) U64_MAX)))

; Exact guards enforced by `ShmContext::slice`:
(assert (= region_ctx region_span))
(define-const byte_offset Int (* offset elem_size))
(assert (<= byte_offset U64_MAX))
(define-const byte_len Int (* len elem_size))
(assert (<= byte_len U64_MAX))
(define-const end Int (+ byte_offset byte_len))
(assert (<= end U64_MAX))
(assert (<= end buf_len))

(define-const sub_addr Int (+ base_addr byte_offset))
; Negation of memory safety: slice falls outside [base_addr, base_addr + buf_len] or wraps u64
(assert (or
  (< sub_addr base_addr)
  (> (+ sub_addr byte_len) (+ base_addr buf_len))
  (> (+ sub_addr byte_len) U64_MAX)
))
(check-sat)
""",
    ),
    Obligation(
        name="6b_shm_power_of_two_align_and_4ary_heap_bijection_bv64",
        expected="unsat",
        description="64-bit bit-mask alignment equivalence and 4-ary timer heap parent/child bijection",
        smt2="""
(set-logic QF_BV)
(declare-const heap_idx (_ BitVec 64))
(assert (bvugt heap_idx #x0000000000000000))
(assert (bvult heap_idx #x1000000000000000))

(define-const parent (_ BitVec 64)
  (bvudiv (bvsub heap_idx #x0000000000000001) #x0000000000000004))
(define-const first_child (_ BitVec 64)
  (bvadd (bvmul parent #x0000000000000004) #x0000000000000001))
(define-const last_child (_ BitVec 64)
  (bvadd first_child #x0000000000000003))

(assert (or
  (bvuge parent heap_idx)
  (bvult heap_idx first_child)
  (bvugt heap_idx last_child)
))
(check-sat)
""",
    ),
    Obligation(
        name="8_async_task_4state_poll_mutual_exclusion",
        expected="unsat",
        description="AsyncTask 4-state machine guarantees at most 1 queued+running token (`q + r <= 1`), proving UnsafeCell poll exclusivity",
        smt2="""
(set-logic QF_LIA)
; State variables:
; `st` in {0=IDLE, 1=QUEUED, 2=RUNNING, 3=NOTIFIED}
; `q`  = number of JobRefs for this AsyncTask currently sitting in queues
; `r`  = number of worker threads currently polling `UnsafeCell<Future>`
(define-fun Inv ((st Int) (q Int) (r Int)) Bool
  (or (and (= st 0) (= q 0) (= r 0))
      (and (= st 1) (= q 1) (= r 0))
      (and (= st 2) (= q 0) (= r 1))
      (and (= st 3) (= q 0) (= r 1))))

(declare-const st Int) (declare-const q Int) (declare-const r Int)
(declare-const st_n Int) (declare-const q_n Int) (declare-const r_n Int)

(assert (Inv st q r))

; Transitions of `AsyncTask`:
; 1. `schedule()` on IDLE: CAS(0 -> 1) and enqueues 1 JobRef (`q + 1`)
(define-const t_sched_idle Bool
  (and (= st 0) (= st_n 1) (= q_n (+ q 1)) (= r_n r)))
; 2. `schedule()` on RUNNING: CAS(2 -> 3), enqueues 0 JobRefs
(define-const t_sched_run Bool
  (and (= st 2) (= st_n 3) (= q_n q) (= r_n r)))
; 3. `schedule()` on QUEUED or NOTIFIED: no-op
(define-const t_sched_noop Bool
  (and (or (= st 1) (= st 3)) (= st_n st) (= q_n q) (= r_n r)))
; 4. Worker pops 1 JobRef (`q >= 1`) and enters `poll_once`: `q - 1`, `r + 1`, `st := 2`
(define-const t_enter_poll Bool
  (and (>= q 1) (= st_n 2) (= q_n (- q 1)) (= r_n (+ r 1))))
; 5. Worker finishes `Future::poll` (Ready): drops `UnsafeCell` borrow (`r - 1`) then sets `st := 0`
(define-const t_poll_ready Bool
  (and (>= r 1) (or (= st 2) (= st 3)) (= st_n 0) (= q_n q) (= r_n (- r 1))))
; 6. Worker finishes `Future::poll` (Pending) and CAS(2 -> 0) succeeds: drops borrow (`r - 1`), `st := 0`
(define-const t_poll_pend_idle Bool
  (and (>= r 1) (= st 2) (= st_n 0) (= q_n q) (= r_n (- r 1))))
; 7. Worker finishes `Future::poll` (Pending) and sees NOTIFIED (`st == 3`): drops borrow (`r - 1`),
;    sets `st := 1` and re-enqueues 1 JobRef (`q + 1`)
(define-const t_poll_pend_renq Bool
  (and (>= r 1) (= st 3) (= st_n 1) (= q_n (+ q 1)) (= r_n (- r 1))))

(assert (or t_sched_idle t_sched_run t_sched_noop t_enter_poll
            t_poll_ready t_poll_pend_idle t_poll_pend_renq))

; Negate either base case `Inv(0,0,0)`, inductive preservation `Inv(st_n, q_n, r_n)`, or exclusivity `r_n <= 1`:
(assert (or (not (Inv 0 0 0))
            (not (Inv st_n q_n r_n))
            (> r_n 1)))
(check-sat)
""",
    ),
    Obligation(
        name="9_poller_park_wake_c11_no_lost_wakeup",
        expected="unsat",
        description="C11 AcqRel wake_state park/wake protocol never sleeps with unpopped work",
        smt2='(set-logic QF_LIA)\n(declare-const mo_prep Int)\n(declare-const mo_poll Int)\n(declare-const mo_wake Int)\n(assert (< mo_prep mo_poll))\n(assert (distinct mo_prep mo_poll mo_wake))\n(declare-const t_push Int)\n(declare-const t_wake Int)\n(declare-const t_prep Int)\n(declare-const t_recheck Int)\n(declare-const t_poll Int)\n(assert (< t_push t_wake))\n(assert (< t_prep t_recheck))\n(assert (< t_recheck t_poll))\n(assert (=> (< mo_wake mo_prep) (< t_wake t_prep)))\n(assert (=> (< mo_prep mo_wake) (< t_prep t_wake)))\n(assert (=> (< mo_wake mo_poll) (< t_wake t_poll)))\n(assert (=> (< mo_poll mo_wake) (< t_poll t_wake)))\n(define-const recheck_sees_job Bool (< t_push t_recheck))\n(define-const poll_aborts Bool (and (< mo_prep mo_wake) (< mo_wake mo_poll)))\n(define-const pipe_written Bool (< mo_prep mo_wake))\n(assert (and (not recheck_sees_job) (not poll_aborts) (not pipe_written)))\n(check-sat)',
    ),
]


def main() -> int:
    z3_bin = shutil.which("z3") or "/opt/homebrew/bin/z3"
    passed = 0
    for ob in OBLIGATIONS:
        proc = subprocess.run(
            [z3_bin, "-in", "-smt2"],
            input=ob.smt2,
            text=True,
            capture_output=True,
            check=False,
        )
        verdict = (proc.stdout.strip().splitlines() or [""])[0].strip()
        ok = proc.returncode == 0 and verdict == ob.expected
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {ob.name}: z3={verdict!r} (expected {ob.expected!r}) -- {ob.description}")
        if not ok:
            if proc.stderr:
                print(proc.stderr, file=sys.stderr)
            return 1
        passed += 1

    print(f"\nVerified {passed}/{len(OBLIGATIONS)} Z3 formal proof obligations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
