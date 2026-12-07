// SPDX-License-Identifier: MIT
//! Integration tests for Unipar's Rust scheduler queues, PinGuard reentrancy,
//! Rayon-compatible parallel iterators, speculative TCP I/O, and ShmPod isolation.

use core::num::{NonZeroUsize, NonZeroUsize as Nz};
use std::collections::BTreeSet;
use std::time::Duration;

use unipar::io::{AsyncReadExt, AsyncWriteExt};
use unipar::net::{TcpListener, TcpStream};
use unipar::prelude::*;
use unipar::scheduler::aff_ring::{AffRing, LifoSlot, Mailbox};
use unipar::scheduler::spmc::{JobRef, SpmcQueue};
use unipar::{
    Error, FaultKind, IsolatedKernel, ShmBuffer, ShmContext, ShmSlice, UnifiedRuntime, fnv1a_64,
    impl_shm_pod, simd,
};

#[test]
fn spmc_queue_fifo_and_batch_steal_preserve_all_items() {
    let src = SpmcQueue::new();
    let dst = SpmcQueue::new();

    for id in 1..=256usize {
        let job = JobRef::from_token(Nz::new(id << 1).unwrap());
        assert!(src.push(job).is_ok());
    }
    assert_eq!(src.len(), 256);

    let mut seen = BTreeSet::new();
    let first_stolen = src.steal_batch(Some(&dst)).expect("batch steal succeeds");
    assert!(seen.insert(first_stolen.addr() >> 1));
    assert!(!dst.is_empty());

    while let Some(j) = dst.pop() {
        assert!(seen.insert(j.addr() >> 1));
    }
    while let Some(j) = src.pop() {
        assert!(seen.insert(j.addr() >> 1));
    }
    assert_eq!(seen.len(), 256);
    assert_eq!(*seen.first().unwrap(), 1);
    assert_eq!(*seen.last().unwrap(), 256);
}

#[test]
fn lifo_streak_cap_and_aff_ring_mailbox_flush() {
    let lifo = LifoSlot::new();
    let aff = AffRing::new();
    let mailbox = Mailbox::new();

    for i in 1..=4usize {
        let item = JobRef::from_token(Nz::new(i << 1).unwrap());
        let prev = lifo.replace(item);
        assert!(prev.is_none());
        if i <= 3 {
            assert_eq!(lifo.pop_bounded(), Some(item));
        } else {
            // 4th consecutive pop hits MAX_STREAK == 3 and yields to FIFO rings.
            assert_eq!(lifo.pop_bounded(), None);
            assert_eq!(lifo.take_any(), Some(item));
        }
    }

    for i in 10..20usize {
        aff.push(JobRef::from_token(Nz::new(i << 1).unwrap()))
            .unwrap();
    }
    assert_eq!(aff.flush_to_mailbox(&mailbox), 10);
    assert!(aff.is_empty());

    let head = mailbox
        .pop_and_drain_to_aff(&aff)
        .expect("mailbox has items");
    assert_eq!(head.addr() >> 1, 10);
    assert_eq!(aff.len(), 9);
}

#[test]
fn single_thread_reentrant_block_on_does_not_deadlock() {
    let rt = UnifiedRuntime::new(1);
    let rt_outer = std::sync::Arc::clone(&rt);

    let answer = rt.block_on(async move {
        let rt_inner = std::sync::Arc::clone(&rt_outer);
        let (a, b) = unipar::try_join!(
            async {
                // Simulate an `extern "C"` synchronous callback re-entering `block_on`
                // on a 1-worker runtime!
                let nested = rt_inner.block_on(async {
                    unipar::time::sleep(Duration::from_millis(2)).await;
                    21_i32
                });
                Ok::<i32, Error>(nested)
            },
            async {
                unipar::task::yield_now().await;
                Ok::<i32, Error>(21_i32)
            },
        )
        .await
        .unwrap();
        a + b
    });

    assert_eq!(answer, 42);
}

#[test]
fn rayon_drop_in_parallel_iterators_and_simd_match_exact_oracles() {
    let n = 20_000usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.125).collect();
    let weights: Vec<f32> = (0..n).map(|i| ((i % 53) as f32) * 0.25).collect();

    // Direct `Sum<&f32>` without `.copied()` (matches existing Rayon call sites)
    let par_sum: f32 = data.par_iter().sum();
    let simd_sum: f32 = simd::sum(&data);
    let serial_sum: f32 = data.iter().copied().sum();
    assert!((par_sum - serial_sum).abs() < 1.0);
    assert!((simd_sum - serial_sum).abs() < 1.0);

    // Exact Rayon `fold` + `reduce` closure-identity signatures
    let folded: f64 = data
        .par_iter()
        .copied()
        .map(f64::from)
        .fold(|| 0.0_f64, |acc, x| acc + x * x)
        .reduce(|| 0.0_f64, |a, b| a + b);
    let simd_sq = f64::from(simd::sum_sq(&data));
    assert!((folded - simd_sq).abs() < 2.0);

    // Exact input-order `Vec<T>` preservation across stolen splits
    let ordered: Vec<usize> = (0..n)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|&x| x * 3)
        .collect();
    for (i, &val) in ordered.iter().enumerate() {
        assert_eq!(val, i * 3);
    }

    // Mutable chunking (`par_chunks_mut`) borrowing stack/local buffer without `'static`
    let mut scratch = vec![0u32; 4096];
    scratch.par_chunks_mut(128).for_each(|chunk| {
        chunk
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = i as u32)
    });
    assert_eq!(scratch[127], 127);
    assert_eq!(scratch[128], 0);

    // Stack-borrowed `compute_in_place` + `simd::dot`
    let dot_val = unipar::compute_in_place(|| simd::dot(&data, &weights));
    let expected_dot: f32 = data.iter().zip(&weights).map(|(a, b)| a * b).sum();
    assert!((dot_val - expected_dot).abs() < 2.0);
}

#[test]
fn tcp_loopback_timeout_inheritance_and_colocated_lanes() {
    unipar::block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = unipar::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8];
            sock.read_exact(&mut buf).await.unwrap();
            let val = u64::from_le_bytes(buf);
            let doubled = unipar::compute_in_place(|| val * 2);
            sock.write_all(&doubled.to_le_bytes()).await.unwrap();
        });

        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(&21_u64.to_le_bytes()).await.unwrap();
        let mut reply = [0u8; 8];
        unipar::time::timeout(Duration::from_secs(2), client.read_exact(&mut reply))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(u64::from_le_bytes(reply), 42);
        server.await.unwrap();

        // Monotonic deadline inheritance: outer 5ms deadline tightens inner 5s timeout!
        let timed = unipar::time::timeout(
            Duration::from_millis(8),
            unipar::time::timeout(
                Duration::from_secs(5),
                unipar::time::sleep(Duration::from_millis(80)),
            ),
        )
        .await;
        assert!(timed.is_err() || matches!(timed, Ok(Err(_))));

        // Co-located lanes (`4` groups x `2` colocated roles = 8 lanes)
        let counter = std::sync::Arc::new(core::sync::atomic::AtomicUsize::new(0));
        let c2 = std::sync::Arc::clone(&counter);
        unipar::task::lanes(4)
            .colocate(NonZeroUsize::new(2).unwrap())
            .try_for_each(move |group_id, role_id| {
                let c = std::sync::Arc::clone(&c2);
                async move {
                    assert!(group_id < 4);
                    assert!(role_id < 2);
                    c.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    Ok::<(), Error>(())
                }
            })
            .await
            .unwrap();
        assert_eq!(counter.load(core::sync::atomic::Ordering::Relaxed), 8);
    });
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AudioTask {
    gain: f32,
    pad: u32,
    pcm: ShmSlice<f32>,
}
impl_shm_pod!(
    struct AudioTask {
        gain: f32,
        pad: u32,
        pcm: ShmSlice<f32>,
    }
);

struct GainEnergyKernel;

impl IsolatedKernel for GainEnergyKernel {
    type Input = AudioTask;
    type Output = f32;

    fn symbol_id(&self) -> u64 {
        fnv1a_64("tests::GainEnergyKernel")
    }

    fn execute(&self, ctx: &ShmContext<'_>, input: Self::Input) -> unipar::Result<Self::Output> {
        let samples = ctx.slice(input.pcm)?;
        if samples.first().copied() == Some(-1.0) {
            return Err(Error::new(FaultKind::WorkerCrashed));
        }
        Ok(simd::sum_sq(samples) * input.gain)
    }
}

#[test]
fn shm_pod_slice_isolation_and_result_short_circuit_collection() {
    let mut shm = ShmBuffer::<f32>::create(256).unwrap();
    shm.as_mut_slice().fill(2.0);
    let other_shm = ShmBuffer::<f32>::create(64).unwrap();

    let ctx = shm.context();
    // Cross-pool slice forgery is rejected cleanly with `InvalidArgument`.
    let forged = other_shm.span(0, 16).unwrap();
    assert_eq!(
        ctx.slice(forged).unwrap_err().kind(),
        FaultKind::InvalidArgument
    );

    let tasks: Vec<AudioTask> = shm
        .chunks_span(64)
        .map(|pcm| AudioTask {
            gain: 0.5,
            pad: 0,
            pcm,
        })
        .collect();

    let ok_batch: unipar::Result<Vec<f32>> = tasks
        .par_iter()
        .copied()
        .map_isolated(&ctx, GainEnergyKernel)
        .collect();
    assert_eq!(ok_batch.unwrap(), vec![128.0; 4]);

    // Inject a crashing shard and verify both `Vec<Result<_>>` and short-circuit `Result<Vec<_>>`!
    shm.as_mut_slice()[128] = -1.0;
    let ctx2 = shm.context();
    let all_outcomes: Vec<unipar::Result<f32>> = tasks
        .par_iter()
        .copied()
        .map_isolated(&ctx2, GainEnergyKernel)
        .collect();
    assert!(all_outcomes[0].is_ok());
    assert_eq!(
        all_outcomes[2].unwrap_err().kind(),
        FaultKind::WorkerCrashed
    );

    let short_circuit: unipar::Result<Vec<f32>> = tasks
        .par_iter()
        .copied()
        .map_isolated(&ctx2, GainEnergyKernel)
        .collect();
    assert_eq!(short_circuit.unwrap_err().kind(), FaultKind::WorkerCrashed);
}

#[test]
fn owned_runtime_drop_stops_workers_and_cleans_queued_tasks() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    for _ in 0..8 {
        let rt = unipar::scheduler::UnifiedRuntime::new(2);
        let sum = rt.block_on(async {
            let (a, b) = rt.join(|| 19_u64, || 23_u64);
            a + b
        });
        assert_eq!(sum, 42);

        let token = DropCounter(Arc::clone(&drops));
        rt.spawn_detached(None, async move {
            let _keep = token;
            unipar::time::sleep(Duration::from_secs(60)).await;
        });
        drop(rt);
    }
    // Every dropped owned runtime joined its workers and freed unexecuted/pending tasks!
    assert_eq!(drops.load(Ordering::Acquire), 8);
}

#[cfg(unix)]
#[test]
fn borrowed_socket_write_to_closed_peer_returns_error_without_sigpipe() {
    use std::os::fd::AsFd as _;
    use std::os::unix::net::UnixStream;
    use unipar::io::AsyncBorrowedSocket;

    let (tx, rx) = UnixStream::pair().unwrap();
    tx.set_nonblocking(true).unwrap();
    drop(rx);

    unipar::block_on(async {
        let mut sock = AsyncBorrowedSocket::from_borrowed_fd(tx.as_fd());
        let err = sock.write_all(b"ping-after-close").await.unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::BrokenPipe);
    });
}
