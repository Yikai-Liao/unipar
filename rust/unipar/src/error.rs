// SPDX-License-Identifier: MIT
//! Zero-allocation error and timeout types aligned with Unipar shared semantics.

use core::fmt;
use std::io;

/// Failure categories shared across the C++20 and Rust runtimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaultKind {
    /// Operation exceeded its monotonic deadline before completion.
    TimedOut,
    /// Clean peer EOF occurred before an exact transfer completed.
    EndOfStream,
    /// Underlying OS socket, pipe, or shared-memory call failed.
    IoError,
    /// Operation was cancelled before completion.
    Cancelled,
    /// Crash-isolated worker process terminated unexpectedly (for example `SIGSEGV`).
    WorkerCrashed,
    /// A task closure or coroutine panicked across an execution boundary.
    Panicked,
    /// Caller supplied an out-of-bounds slice, mismatched length, or invalid handle.
    InvalidArgument,
    /// Bounded queue or shared-memory region exhausted capacity.
    CapacityExceeded,
}

/// Compact, zero-allocation runtime error value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error {
    kind: FaultKind,
    raw_os_error: i32,
}

impl Error {
    /// Constructs a runtime error with no OS errno attached.
    #[must_use]
    pub const fn new(kind: FaultKind) -> Self {
        Self {
            kind,
            raw_os_error: 0,
        }
    }

    /// Constructs an I/O error preserving a raw OS error code.
    #[must_use]
    pub const fn from_raw_os_error(code: i32) -> Self {
        Self {
            kind: FaultKind::IoError,
            raw_os_error: code,
        }
    }

    /// Returns the high-level fault category.
    #[must_use]
    pub const fn kind(self) -> FaultKind {
        self.kind
    }

    /// Returns the captured OS errno when nonzero.
    #[must_use]
    pub const fn raw_os_error(self) -> Option<i32> {
        if self.raw_os_error != 0 {
            Some(self.raw_os_error)
        } else {
            None
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.kind, self.raw_os_error()) {
            (FaultKind::TimedOut, _) => f.write_str("operation timed out"),
            (FaultKind::EndOfStream, _) => f.write_str("unexpected end of stream"),
            (FaultKind::IoError, Some(code)) => write!(f, "I/O error (os error {code})"),
            (FaultKind::IoError, None) => f.write_str("I/O error"),
            (FaultKind::Cancelled, _) => f.write_str("operation cancelled"),
            (FaultKind::WorkerCrashed, Some(sig)) => {
                write!(f, "isolated worker crashed (status {sig})")
            }
            (FaultKind::WorkerCrashed, None) => f.write_str("isolated worker crashed"),
            (FaultKind::Panicked, _) => f.write_str("task panicked"),
            (FaultKind::InvalidArgument, _) => f.write_str("invalid argument"),
            (FaultKind::CapacityExceeded, _) => f.write_str("capacity exceeded"),
        }
    }
}

impl std::error::Error for Error {}

impl From<FaultKind> for Error {
    fn from(kind: FaultKind) -> Self {
        Self::new(kind)
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        match err.kind() {
            io::ErrorKind::TimedOut => Self::new(FaultKind::TimedOut),
            io::ErrorKind::UnexpectedEof => Self::new(FaultKind::EndOfStream),
            io::ErrorKind::InvalidInput => Self::new(FaultKind::InvalidArgument),
            _ => Self {
                kind: FaultKind::IoError,
                raw_os_error: err.raw_os_error().unwrap_or(0),
            },
        }
    }
}

impl From<Error> for io::Error {
    fn from(err: Error) -> Self {
        if let Some(code) = err.raw_os_error()
            && err.kind == FaultKind::IoError
        {
            return Self::from_raw_os_error(code);
        }
        let kind = match err.kind {
            FaultKind::TimedOut => io::ErrorKind::TimedOut,
            FaultKind::EndOfStream => io::ErrorKind::UnexpectedEof,
            FaultKind::Cancelled => io::ErrorKind::Interrupted,
            FaultKind::InvalidArgument => io::ErrorKind::InvalidInput,
            FaultKind::IoError
            | FaultKind::WorkerCrashed
            | FaultKind::Panicked
            | FaultKind::CapacityExceeded => io::ErrorKind::Other,
        };
        Self::new(kind, err)
    }
}

/// Crate result alias backed by the zero-allocation [`Error`] value.
pub type Result<T> = core::result::Result<T, Error>;

/// Deadline expiration error returned by [`crate::time::timeout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Elapsed(());

impl Elapsed {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self(())
    }
}

impl fmt::Display for Elapsed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("deadline has elapsed")
    }
}

impl std::error::Error for Elapsed {}

impl From<Elapsed> for Error {
    fn from(_: Elapsed) -> Self {
        Self::new(FaultKind::TimedOut)
    }
}

impl From<Elapsed> for io::Error {
    fn from(elapsed: Elapsed) -> Self {
        Self::new(io::ErrorKind::TimedOut, elapsed)
    }
}
