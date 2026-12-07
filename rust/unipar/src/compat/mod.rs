// SPDX-License-Identifier: MIT
//! Adapter-edge wrappers isolating optional external ecosystem glue (`tokio-io`,
//! `tokio-shadow`, `hyper-compat`) from Unipar's zero-dependency core modules.

use core::future::Future;

use crate::task::{JoinHandle, spawn};

/// Adapter wrapping a Unipar [`crate::io::AsyncRead`] / [`crate::io::AsyncWrite`] stream
/// for third-party protocol crates (`tokio-io` / `hyper-compat` adapter edge).
#[derive(Debug)]
pub struct TokioIo<T> {
    inner: T,
}

impl<T> TokioIo<T> {
    /// Wraps `inner` for ecosystem I/O trait adaptation without leaving Unipar's single pool.
    #[must_use]
    pub const fn new(inner: T) -> Self {
        Self { inner }
    }

    /// Borrows the underlying Unipar stream.
    #[must_use]
    pub const fn inner(&self) -> &T {
        &self.inner
    }

    /// Mutably borrows the underlying Unipar stream.
    #[must_use]
    pub const fn inner_mut(&mut self) -> &mut T {
        &mut self.inner
    }

    /// Unwraps the underlying Unipar stream.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.inner
    }
}

/// Zero-sized executor handle routing third-party protocol background tasks (such as
/// HTTP/2 connection drivers) directly onto Unipar's unified work-stealing pool.
#[derive(Debug, Clone, Copy, Default)]
pub struct UniparExecutor;

impl UniparExecutor {
    /// Spawns `fut` onto Unipar's global runtime.
    pub fn execute<F>(&self, fut: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        spawn(fut)
    }
}
