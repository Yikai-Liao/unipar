// SPDX-License-Identifier: MIT
//! Unipar: unified work-stealing + shard-affinity runtime, speculative async I/O,
//! multi-accumulator SIMD reductions, and crash-isolated shared-memory execution.

pub mod compat;
pub mod error;
pub mod future;
pub mod io;
pub mod net;
pub mod par;
pub mod poller;
pub mod scheduler;
pub mod shm;
pub mod simd;
pub mod task;
pub mod time;

use core::future::Future;

pub use error::{Elapsed, Error, FaultKind, Result};
pub use scheduler::{UnifiedRuntime, configure};
pub use shm::{IsolatedKernel, ShmBuffer, ShmContext, ShmPod, ShmSlice, fnv1a_64, worker_try_init};
pub use task::spawn;

/// Drop-in parallel iterator prelude compatible with `rayon::prelude::*`.
///
/// Intentionally excludes `Future` `.timeout()` extension traits so importing
/// `unipar::prelude::*` never collides with `tokio_stream` or `futures` traits.
pub mod prelude {
    pub use crate::par::{
        FromParallelIterator, IndexedParallelIterator, IntoParallelIterator,
        IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator, ParallelSlice,
        ParallelSliceMut,
    };
}

/// Synchronously drives `future` to completion on the global [`UnifiedRuntime`].
///
/// Safe to invoke reentrantly from inside worker threads or `extern "C"` callbacks
/// via `PinGuard` affinity flushing and elastic substitute worker provisioning.
pub fn block_on<F: Future>(future: F) -> F::Output {
    UnifiedRuntime::global().block_on(future)
}

/// Executes a non-`'static` compute closure synchronously on the caller's anchored stack frame.
///
/// Never yields `Poll::Pending` across `.await`, eliminating `std::mem::forget` stack UAF
/// while flushing private LIFO work to `SpmcQueue` and waking idle peers so sibling
/// connections and timers on the active shard remain responsive.
pub fn compute_in_place<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    UnifiedRuntime::global().compute_in_place(f)
}

/// Executes `left` and `right` potentially in parallel across the unified work-stealing pool
/// without heap allocation or `'static` bounds (drop-in replacement for `rayon::join`).
pub fn join<A, B, RA, RB>(left: A, right: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    UnifiedRuntime::global().join(left, right)
}
