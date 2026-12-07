// SPDX-License-Identifier: MIT
//! RFC 3128 I/O-safe non-blocking `TcpListener` and `TcpStream` with `.split()` halves.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};
use std::io::{self, Read as _, Write as _};
use std::net::{Shutdown, SocketAddr, ToSocketAddrs};

#[cfg(unix)]
use std::os::fd::AsRawFd as _;

use crate::io::{AsyncRead, AsyncWrite};
use crate::poller::{Interest, ShardPoller, SpeculativeStage};
use crate::scheduler::{UnifiedRuntime, with_current_or_global_poller_ctx};

#[cfg(unix)]
fn raw_descriptor<T: std::os::fd::AsRawFd>(io_obj: &T) -> i32 {
    io_obj.as_raw_fd()
}

#[cfg(not(unix))]
fn raw_descriptor<T>(_io_obj: &T) -> i32 {
    0
}

fn deregister_across_shards(raw_fd: i32) {
    let rt = UnifiedRuntime::global();
    for idx in 0..rt.worker_count() {
        rt.shard(idx).poller.deregister_io(raw_fd);
    }
}

/// Non-blocking TCP socket server integrated with Unipar's speculative shard poller.
#[derive(Debug)]
pub struct TcpListener {
    inner: std::net::TcpListener,
}

impl TcpListener {
    /// Binds a non-blocking TCP listener to `addr`.
    pub fn bind<A: ToSocketAddrs>(addr: A) -> io::Result<Self> {
        let inner = std::net::TcpListener::bind(addr)?;
        inner.set_nonblocking(true)?;
        Ok(Self { inner })
    }

    /// Wraps an existing `std::net::TcpListener`, switching it into non-blocking mode.
    pub fn from_std(inner: std::net::TcpListener) -> io::Result<Self> {
        inner.set_nonblocking(true)?;
        Ok(Self { inner })
    }

    /// Returns the local socket address of this listener.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }

    /// Asynchronously accepts an incoming connection.
    pub fn accept(&self) -> Accept<'_> {
        Accept {
            listener: self,
            misses: 0,
        }
    }
}

impl Drop for TcpListener {
    fn drop(&mut self) {
        #[cfg(unix)]
        deregister_across_shards(self.inner.as_raw_fd());
    }
}

/// Future returned by [`TcpListener::accept`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct Accept<'a> {
    listener: &'a TcpListener,
    misses: u8,
}

impl Future for Accept<'_> {
    type Output = io::Result<(TcpStream, SocketAddr)>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.listener.inner.accept() {
            Ok((stream, addr)) => {
                self.misses = 0;
                stream.set_nonblocking(true)?;
                Poll::Ready(Ok((
                    TcpStream {
                        inner: stream,
                        read_misses: 0,
                        write_misses: 0,
                    },
                    addr,
                )))
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                let fd = raw_descriptor(&self.listener.inner);
                let stage = SpeculativeStage::from_misses(self.misses);
                self.misses = self.misses.saturating_add(1);
                let waker = cx.waker().clone();
                with_current_or_global_poller_ctx(|poller, is_local| {
                    poller.register_io_staged(fd, Interest::Readable, stage, waker, is_local);
                });
                Poll::Pending
            }
            Err(err) => Poll::Ready(Err(err)),
        }
    }
}

/// Owned RFC 3128 I/O-safe non-blocking TCP byte stream.
#[derive(Debug)]
pub struct TcpStream {
    inner: std::net::TcpStream,
    read_misses: u8,
    write_misses: u8,
}

impl TcpStream {
    /// Connects to `addr` and switches the stream into non-blocking mode.
    pub fn connect<A: ToSocketAddrs>(addr: A) -> io::Result<Self> {
        let inner = std::net::TcpStream::connect(addr)?;
        inner.set_nonblocking(true)?;
        Ok(Self {
            inner,
            read_misses: 0,
            write_misses: 0,
        })
    }

    /// Wraps an existing `std::net::TcpStream`, switching it into non-blocking mode.
    pub fn from_std(inner: std::net::TcpStream) -> io::Result<Self> {
        inner.set_nonblocking(true)?;
        Ok(Self {
            inner,
            read_misses: 0,
            write_misses: 0,
        })
    }

    /// Enables or disables `TCP_NODELAY`.
    pub fn set_nodelay(&self, nodelay: bool) -> io::Result<()> {
        self.inner.set_nodelay(nodelay)
    }

    /// Local address of this socket.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }

    /// Remote peer address of this socket.
    pub fn peer_addr(&self) -> io::Result<SocketAddr> {
        self.inner.peer_addr()
    }

    /// Splits `&mut self` into borrowed full-duplex [`ReadHalf`] and [`WriteHalf`] handles.
    pub fn split(&mut self) -> (ReadHalf<'_>, WriteHalf<'_>) {
        (
            ReadHalf {
                inner: &self.inner,
                misses: 0,
            },
            WriteHalf {
                inner: &self.inner,
                misses: 0,
            },
        )
    }
}

impl Drop for TcpStream {
    fn drop(&mut self) {
        #[cfg(unix)]
        deregister_across_shards(self.inner.as_raw_fd());
    }
}

fn poll_std_read(
    mut stream: &std::net::TcpStream,
    misses: &mut u8,
    cx: &mut Context<'_>,
    buf: &mut [u8],
) -> Poll<io::Result<usize>> {
    match stream.read(buf) {
        Ok(n) => {
            *misses = 0;
            Poll::Ready(Ok(n))
        }
        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
            let fd = raw_descriptor(stream);
            let stage = SpeculativeStage::from_misses(*misses);
            *misses = misses.saturating_add(1);
            let waker = cx.waker().clone();
            with_current_or_global_poller_ctx(|poller, is_local| {
                poller.register_io_staged(fd, Interest::Readable, stage, waker, is_local);
            });
            Poll::Pending
        }
        Err(err) => Poll::Ready(Err(err)),
    }
}

fn poll_std_write(
    mut stream: &std::net::TcpStream,
    misses: &mut u8,
    cx: &mut Context<'_>,
    buf: &[u8],
) -> Poll<io::Result<usize>> {
    match stream.write(buf) {
        Ok(n) => {
            *misses = 0;
            Poll::Ready(Ok(n))
        }
        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
            let fd = raw_descriptor(stream);
            let stage = SpeculativeStage::from_misses(*misses);
            *misses = misses.saturating_add(1);
            let waker = cx.waker().clone();
            with_current_or_global_poller_ctx(|poller, is_local| {
                poller.register_io_staged(fd, Interest::Writable, stage, waker, is_local);
            });
            Poll::Pending
        }
        Err(err) => Poll::Ready(Err(err)),
    }
}

impl AsyncRead for TcpStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        poll_std_read(&this.inner, &mut this.read_misses, cx, buf)
    }
}

impl AsyncWrite for TcpStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        poll_std_write(&this.inner, &mut this.write_misses, cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let mut s = &self.get_mut().inner;
        Poll::Ready(s.flush())
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(self.get_mut().inner.shutdown(Shutdown::Write))
    }
}

#[cfg(unix)]
impl std::os::fd::AsFd for TcpStream {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        self.inner.as_fd()
    }
}

#[cfg(windows)]
impl std::os::windows::io::AsSocket for TcpStream {
    fn as_socket(&self) -> std::os::windows::io::BorrowedSocket<'_> {
        self.inner.as_socket()
    }
}

/// Borrowed read half of a [`TcpStream`] returned by [`TcpStream::split`].
#[derive(Debug)]
pub struct ReadHalf<'a> {
    inner: &'a std::net::TcpStream,
    misses: u8,
}

impl AsyncRead for ReadHalf<'_> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        poll_std_read(this.inner, &mut this.misses, cx, buf)
    }
}

/// Borrowed write half of a [`TcpStream`] returned by [`TcpStream::split`].
#[derive(Debug)]
pub struct WriteHalf<'a> {
    inner: &'a std::net::TcpStream,
    misses: u8,
}

impl AsyncWrite for WriteHalf<'_> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        poll_std_write(this.inner, &mut this.misses, cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let mut s = self.get_mut().inner;
        Poll::Ready(s.flush())
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(self.get_mut().inner.shutdown(Shutdown::Write))
    }
}
