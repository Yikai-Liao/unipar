// SPDX-License-Identifier: MIT
//! RFC 3128 I/O-safe async stream traits (`AsyncRead`, `AsyncWrite`) and zero-child-frame
//! value awaitables (`Read`, `ReadExact`, `Write`, `WriteAll`).

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};
use std::io;

/// Readiness-backed non-blocking byte-stream reader.
///
/// Actual OS reads execute synchronously inside `poll_read` while `&mut [u8]` is actively
/// borrowed on stack, ensuring dropping or forgetting a pending future is 100% memory-safe.
pub trait AsyncRead {
    /// Attempts to read bytes into `buf`.
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>>;
}

impl<T: AsyncRead + Unpin + ?Sized> AsyncRead for &mut T {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut **self).poll_read(cx, buf)
    }
}

/// Readiness-backed non-blocking byte-stream writer.
pub trait AsyncWrite {
    /// Attempts to write bytes from `buf`.
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>>;

    /// Flushes any buffered output.
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>>;

    /// Initiates graceful write-side shutdown.
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>>;
}

impl<T: AsyncWrite + Unpin + ?Sized> AsyncWrite for &mut T {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut **self).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut **self).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut **self).poll_shutdown(cx)
    }
}

/// Ergonomic async read methods mirroring `tokio::io::AsyncReadExt`.
pub trait AsyncReadExt: AsyncRead {
    /// Reads a single non-empty chunk (or `0` on clean peer EOF) into `buf`.
    fn read<'a>(&'a mut self, buf: &'a mut [u8]) -> Read<'a, Self>
    where
        Self: Unpin,
    {
        Read { reader: self, buf }
    }

    /// Reads until `buf` is completely filled, returning `UnexpectedEof` on premature EOF.
    fn read_exact<'a>(&'a mut self, buf: &'a mut [u8]) -> ReadExact<'a, Self>
    where
        Self: Unpin,
    {
        ReadExact {
            reader: self,
            buf,
            filled: 0,
        }
    }
}

impl<R: AsyncRead + ?Sized> AsyncReadExt for R {}

/// Ergonomic async write methods mirroring `tokio::io::AsyncWriteExt`.
pub trait AsyncWriteExt: AsyncWrite {
    /// Writes a single chunk from `buf`, returning the byte count transferred.
    fn write<'a>(&'a mut self, buf: &'a [u8]) -> Write<'a, Self>
    where
        Self: Unpin,
    {
        Write { writer: self, buf }
    }

    /// Loops until all bytes of `buf` are written (`WriteZero` if `0` bytes are accepted).
    fn write_all<'a>(&'a mut self, buf: &'a [u8]) -> WriteAll<'a, Self>
    where
        Self: Unpin,
    {
        WriteAll {
            writer: self,
            buf,
            written: 0,
        }
    }

    /// Flushes the underlying writer.
    fn flush(&mut self) -> Flush<'_, Self>
    where
        Self: Unpin,
    {
        Flush { writer: self }
    }
}

impl<W: AsyncWrite + ?Sized> AsyncWriteExt for W {}

/// Zero-child-frame future returned by [`AsyncReadExt::read`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct Read<'a, R: ?Sized> {
    reader: &'a mut R,
    buf: &'a mut [u8],
}

impl<R: AsyncRead + Unpin + ?Sized> Future for Read<'_, R> {
    type Output = io::Result<usize>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        Pin::new(&mut *this.reader).poll_read(cx, this.buf)
    }
}

/// Zero-child-frame future returned by [`AsyncReadExt::read_exact`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct ReadExact<'a, R: ?Sized> {
    reader: &'a mut R,
    buf: &'a mut [u8],
    filled: usize,
}

impl<R: AsyncRead + Unpin + ?Sized> Future for ReadExact<'_, R> {
    type Output = io::Result<usize>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        while this.filled < this.buf.len() {
            match Pin::new(&mut *this.reader).poll_read(cx, &mut this.buf[this.filled..]) {
                Poll::Ready(Ok(0)) => {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "early eof during read_exact",
                    )));
                }
                Poll::Ready(Ok(n)) => this.filled += n,
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => {}
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Pending => return Poll::Pending,
            }
        }
        Poll::Ready(Ok(this.filled))
    }
}

/// Zero-child-frame future returned by [`AsyncWriteExt::write`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct Write<'a, W: ?Sized> {
    writer: &'a mut W,
    buf: &'a [u8],
}

impl<W: AsyncWrite + Unpin + ?Sized> Future for Write<'_, W> {
    type Output = io::Result<usize>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        Pin::new(&mut *this.writer).poll_write(cx, this.buf)
    }
}

/// Zero-child-frame future returned by [`AsyncWriteExt::write_all`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct WriteAll<'a, W: ?Sized> {
    writer: &'a mut W,
    buf: &'a [u8],
    written: usize,
}

impl<W: AsyncWrite + Unpin + ?Sized> Future for WriteAll<'_, W> {
    type Output = io::Result<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        while this.written < this.buf.len() {
            match Pin::new(&mut *this.writer).poll_write(cx, &this.buf[this.written..]) {
                Poll::Ready(Ok(0)) => {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "write_all accepted zero bytes",
                    )));
                }
                Poll::Ready(Ok(n)) => this.written += n,
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => {}
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Pending => return Poll::Pending,
            }
        }
        Poll::Ready(Ok(()))
    }
}

/// Zero-child-frame future returned by [`AsyncWriteExt::flush`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct Flush<'a, W: ?Sized> {
    writer: &'a mut W,
}

impl<W: AsyncWrite + Unpin + ?Sized> Future for Flush<'_, W> {
    type Output = io::Result<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut *self.writer).poll_flush(cx)
    }
}

/// Lifetime-bound wrapper for an externally owned non-blocking socket (`RFC 3128` I/O Safety).
///
/// Statically prevents descriptor close-and-reuse races across `.await` points without
/// requiring ownership transfer from C FFI callers.
#[derive(Debug)]
pub struct AsyncBorrowedSocket<'a> {
    #[cfg(unix)]
    fd: std::os::fd::BorrowedFd<'a>,
    #[cfg(windows)]
    sock: std::os::windows::io::BorrowedSocket<'a>,
    #[cfg(unix)]
    read_misses: u8,
    #[cfg(unix)]
    write_misses: u8,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    nosigpipe_set: bool,
}

#[cfg(unix)]
impl<'a> AsyncBorrowedSocket<'a> {
    /// Wraps a borrowed Unix socket descriptor.
    #[must_use]
    pub const fn from_borrowed_fd(fd: std::os::fd::BorrowedFd<'a>) -> Self {
        Self {
            fd,
            read_misses: 0,
            write_misses: 0,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            nosigpipe_set: false,
        }
    }

    /// Returns the borrowed descriptor.
    #[must_use]
    pub const fn as_borrowed_fd(&self) -> std::os::fd::BorrowedFd<'a> {
        self.fd
    }
}

#[cfg(windows)]
impl<'a> AsyncBorrowedSocket<'a> {
    /// Wraps a borrowed Windows `SOCKET` handle.
    #[must_use]
    pub const fn from_borrowed_socket(sock: std::os::windows::io::BorrowedSocket<'a>) -> Self {
        Self { sock }
    }

    /// Returns the borrowed socket handle.
    #[must_use]
    pub const fn as_borrowed_socket(&self) -> std::os::windows::io::BorrowedSocket<'a> {
        self.sock
    }
}

#[cfg(unix)]
mod unix_borrowed_io {
    use core::pin::Pin;
    use core::task::{Context, Poll};
    use std::io;
    use std::os::fd::AsRawFd as _;

    use super::{AsyncBorrowedSocket, AsyncRead, AsyncWrite};
    use crate::poller::{Interest, SpeculativeStage};
    use crate::scheduler::with_current_or_global_poller_ctx;

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const SOL_SOCKET: i32 = 0xffff;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const SO_NOSIGPIPE: i32 = 0x1022;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const F_SETNOSIGPIPE: i32 = 73;

    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MSG_NOSIGNAL: i32 = 0x4000;
    #[cfg(target_os = "freebsd")]
    const MSG_NOSIGNAL: i32 = 0x2_0000;
    #[cfg(any(target_os = "netbsd", target_os = "openbsd"))]
    const MSG_NOSIGNAL: i32 = 0x0400;

    unsafe extern "C" {
        fn read(fd: i32, buf: *mut core::ffi::c_void, count: usize) -> isize;
        fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        fn setsockopt(
            socket: i32,
            level: i32,
            option_name: i32,
            option_value: *const core::ffi::c_void,
            option_len: u32,
        ) -> i32;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
        #[cfg(any(
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd"
        ))]
        fn send(socket: i32, buffer: *const core::ffi::c_void, length: usize, flags: i32) -> isize;
    }

    fn write_nosigpipe(sock: &mut AsyncBorrowedSocket<'_>, buf: &[u8]) -> isize {
        let raw_fd = sock.fd.as_raw_fd();
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if !sock.nosigpipe_set {
                let one: i32 = 1;
                // SAFETY: `raw_fd` is borrowed live for `'a` and `one` is a valid 4-byte `i32`.
                let rc = unsafe {
                    setsockopt(
                        raw_fd,
                        SOL_SOCKET,
                        SO_NOSIGPIPE,
                        (&raw const one).cast(),
                        core::mem::size_of::<i32>() as u32,
                    )
                };
                if rc != 0 {
                    // SAFETY: Fallback for pipe/FIFO descriptors on Darwin XNU (`F_SETNOSIGPIPE`).
                    let _ = unsafe { fcntl(raw_fd, F_SETNOSIGPIPE, 1) };
                }
                sock.nosigpipe_set = true;
            }
            // SAFETY: `raw_fd` has `SO_NOSIGPIPE`/`F_SETNOSIGPIPE` set and `buf` is valid on stack.
            unsafe { write(raw_fd, buf.as_ptr().cast(), buf.len()) }
        }
        #[cfg(any(
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd"
        ))]
        {
            // SAFETY: `send` with `MSG_NOSIGNAL` suppresses `SIGPIPE` per call on POSIX sockets.
            unsafe { send(raw_fd, buf.as_ptr().cast(), buf.len(), MSG_NOSIGNAL) }
        }
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd"
        )))]
        {
            // SAFETY: `raw_fd` is live for `'a` and `buf` is valid on stack.
            unsafe { write(raw_fd, buf.as_ptr().cast(), buf.len()) }
        }
    }

    impl AsyncRead for AsyncBorrowedSocket<'_> {
        fn poll_read(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut [u8],
        ) -> Poll<io::Result<usize>> {
            let raw_fd = self.fd.as_raw_fd();
            // SAFETY: `raw_fd` is live for lifetime `'a` of `BorrowedFd<'a>`, and `buf` is
            // exclusively borrowed on stack for the duration of this synchronous non-blocking syscall.
            let rc = unsafe { read(raw_fd, buf.as_mut_ptr().cast(), buf.len()) };
            if rc >= 0 {
                self.read_misses = 0;
                return Poll::Ready(Ok(rc as usize));
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::WouldBlock {
                let stage = SpeculativeStage::from_misses(self.read_misses);
                self.read_misses = self.read_misses.saturating_add(1);
                let waker = cx.waker().clone();
                with_current_or_global_poller_ctx(|poller, is_local| {
                    poller.register_io_staged(raw_fd, Interest::Readable, stage, waker, is_local);
                });
                Poll::Pending
            } else {
                Poll::Ready(Err(err))
            }
        }
    }

    impl AsyncWrite for AsyncBorrowedSocket<'_> {
        fn poll_write(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            let raw_fd = self.fd.as_raw_fd();
            let rc = write_nosigpipe(&mut self, buf);
            if rc >= 0 {
                self.write_misses = 0;
                return Poll::Ready(Ok(rc as usize));
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::WouldBlock {
                let stage = SpeculativeStage::from_misses(self.write_misses);
                self.write_misses = self.write_misses.saturating_add(1);
                let waker = cx.waker().clone();
                with_current_or_global_poller_ctx(|poller, is_local| {
                    poller.register_io_staged(raw_fd, Interest::Writable, stage, waker, is_local);
                });
                Poll::Pending
            } else {
                Poll::Ready(Err(err))
            }
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }
}
