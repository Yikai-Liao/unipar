// SPDX-License-Identifier: MIT
//! Rust benchmark kernels (`rust-unipar` and `rayon-tokio`) matching `bench/cpp/worker.cpp`
//! bit-for-bit across all six 64-bit seed-dependent Foundry verification oracles.

use core::hint::black_box;
use core::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};

const WORKER_THREADS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RustImpl {
    Unipar,
    RayonTokio,
}

impl RustImpl {
    fn parse(col: &str) -> Option<Self> {
        let head = col.split('/').next().unwrap_or(col);
        match head {
            "rust-unipar" => Some(Self::Unipar),
            "rayon-tokio" => Some(Self::RayonTokio),
            _ => None,
        }
    }
}

fn ensure_unipar_configured() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        let _ = unipar::configure(NonZeroUsize::new(WORKER_THREADS).unwrap());
        let _ = unipar::UnifiedRuntime::global();
    });
}

fn rayon_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(WORKER_THREADS)
            .build()
            .expect("failed to build 4-thread Rayon benchmark pool")
    })
}

fn tokio_runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(WORKER_THREADS)
            .enable_io()
            .enable_time()
            .build()
            .expect("failed to build 4-thread Tokio benchmark runtime")
    })
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn iter_hash(mut x: u64, rounds: u32) -> u64 {
    for r in 0..rounds {
        x = mix64(x.wrapping_add(u64::from(r)));
    }
    x
}

#[derive(Clone, Copy)]
struct DisjointMutPtr<T>(*mut T);

// SAFETY: Benchmark kernels only index disjoint non-overlapping positions `[i]` or
// `[shard * stride .. (shard + 1) * stride]` per parallel worker iteration.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Shared across parallel closures writing exclusively to disjoint index partitions.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> DisjointMutPtr<T> {
    #[inline]
    fn raw(self) -> *mut T {
        self.0
    }
}

trait BenchKernel: Send {
    fn run_batch(&mut self, batch: usize);
    fn verify(&self) -> Result<u64, String>;
}

// ----------------------------------------------------------------------------
// 1. `simd_dot/2m@t4` (32 MiB f64 exact dyadic inner product)
// ----------------------------------------------------------------------------

struct SimdDotBench {
    mode: RustImpl,
    a: Vec<f64>,
    b: Vec<f64>,
    expected_bits: u64,
    last: f64,
}

impl SimdDotBench {
    const COUNT: usize = 1usize << 21;

    fn new(mode: RustImpl, seed: u64) -> Self {
        match mode {
            RustImpl::Unipar => ensure_unipar_configured(),
            RustImpl::RayonTokio => {
                let _ = rayon_pool();
            }
        }
        let mut a = vec![0.0_f64; Self::COUNT];
        let mut b = vec![0.0_f64; Self::COUNT];
        let mut st = mix64(seed ^ 0x1111);
        for i in 0..Self::COUNT {
            st = mix64(st.wrapping_add(i as u64));
            let qa = ((st & 31) as i32) - 16;
            let qb = (((st >> 8) & 31) as i32) - 16;
            a[i] = f64::from(qa) * 0.0625;
            b[i] = f64::from(qb) * 0.0625;
        }
        let expected = Self::scalar_dot_4way(&a, &b);
        Self {
            mode,
            a,
            b,
            expected_bits: expected.to_bits(),
            last: 0.0,
        }
    }

    #[inline]
    fn scalar_dot_4way(a: &[f64], b: &[f64]) -> f64 {
        let (ca, ra) = a.as_chunks::<8>();
        let (cb, rb) = b.as_chunks::<8>();
        let mut s0 = [0.0_f64; 2];
        let mut s1 = [0.0_f64; 2];
        let mut s2 = [0.0_f64; 2];
        let mut s3 = [0.0_f64; 2];
        for (xa, xb) in ca.iter().zip(cb.iter()) {
            for k in 0..2 {
                s0[k] = xa[k].mul_add(xb[k], s0[k]);
                s1[k] = xa[2 + k].mul_add(xb[2 + k], s1[k]);
                s2[k] = xa[4 + k].mul_add(xb[4 + k], s2[k]);
                s3[k] = xa[6 + k].mul_add(xb[6 + k], s3[k]);
            }
        }
        let mut tail = (s0[0] + s2[0]) + (s0[1] + s2[1]) + (s1[0] + s3[0]) + (s1[1] + s3[1]);
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            tail = x.mul_add(y, tail);
        }
        tail
    }
}

impl BenchKernel for SimdDotBench {
    fn run_batch(&mut self, batch: usize) {
        let mut acc = 0.0_f64;
        for _ in 0..batch {
            acc = match self.mode {
                RustImpl::Unipar => unipar::simd::dot(&self.a, &self.b),
                RustImpl::RayonTokio => rayon_pool().install(|| {
                    use rayon::prelude::*;
                    self.a
                        .par_chunks(65_536)
                        .zip(self.b.par_chunks(65_536))
                        .map(|(ca, cb)| Self::scalar_dot_4way(ca, cb))
                        .sum::<f64>()
                }),
            };
            black_box(acc);
        }
        self.last = acc;
    }

    fn verify(&self) -> Result<u64, String> {
        let got_bits = self.last.to_bits();
        if got_bits == self.expected_bits {
            Ok(mix64(got_bits))
        } else {
            Err(format!(
                "simd_dot mismatch: got {} expected {}",
                self.last,
                f64::from_bits(self.expected_bits)
            ))
        }
    }
}

// ----------------------------------------------------------------------------
// 2. `parallel_for_fine/64k@t4` (64K hash transform)
// ----------------------------------------------------------------------------

struct ParallelForFineBench {
    mode: RustImpl,
    seed: u64,
    input: Vec<u64>,
    output: Vec<u64>,
    expected_digest: u64,
}

impl ParallelForFineBench {
    const COUNT: usize = 65_536;

    fn new(mode: RustImpl, seed: u64) -> Self {
        match mode {
            RustImpl::Unipar => ensure_unipar_configured(),
            RustImpl::RayonTokio => {
                let _ = rayon_pool();
            }
        }
        let mut input = vec![0u64; Self::COUNT];
        let mut expected_xor = 0u64;
        for (i, slot) in input.iter_mut().enumerate() {
            let val = mix64(seed ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            *slot = val;
            expected_xor ^= iter_hash(val ^ seed, 4);
        }
        Self {
            mode,
            seed,
            input,
            output: vec![0u64; Self::COUNT],
            expected_digest: mix64(expected_xor ^ seed),
        }
    }
}

impl BenchKernel for ParallelForFineBench {
    fn run_batch(&mut self, batch: usize) {
        let seed = self.seed;
        let inp = self.input.as_slice();
        for _ in 0..batch {
            let out_ptr = DisjointMutPtr(self.output.as_mut_ptr());
            match self.mode {
                RustImpl::Unipar => {
                    use unipar::prelude::*;
                    (0..Self::COUNT).into_par_iter().for_each(|i| {
                        let v = iter_hash(inp[i] ^ seed, 4);
                        // SAFETY: Each parallel index `i in 0..COUNT` writes exclusively to `output[i]`.
                        unsafe { out_ptr.raw().add(i).write(v) };
                    });
                }
                RustImpl::RayonTokio => {
                    rayon_pool().install(|| {
                        use rayon::prelude::*;
                        (0..Self::COUNT).into_par_iter().for_each(|i| {
                            let v = iter_hash(inp[i] ^ seed, 4);
                            // SAFETY: Disjoint index write per `i in 0..COUNT`.
                            unsafe { out_ptr.raw().add(i).write(v) };
                        });
                    });
                }
            }
            black_box(self.output.as_ptr());
        }
    }

    fn verify(&self) -> Result<u64, String> {
        let got_xor = self.output.iter().fold(0u64, |acc, &v| acc ^ v);
        let digest = mix64(got_xor ^ self.seed);
        if digest == self.expected_digest {
            Ok(digest)
        } else {
            Err("parallel_for_fine digest mismatch".to_owned())
        }
    }
}

// ----------------------------------------------------------------------------
// 3. `imbalanced_steal/2k@t4` (2K tasks with 5% heavy-tail stragglers)
// ----------------------------------------------------------------------------

struct ImbalancedStealBench {
    mode: RustImpl,
    seed: u64,
    rounds: Vec<u32>,
    expected_sum: u64,
    last_sum: u64,
}

impl ImbalancedStealBench {
    const COUNT: usize = 2_048;

    fn new(mode: RustImpl, seed: u64) -> Self {
        match mode {
            RustImpl::Unipar => ensure_unipar_configured(),
            RustImpl::RayonTokio => {
                let _ = rayon_pool();
            }
        }
        let mut rounds = vec![16u32; Self::COUNT];
        let mut order: Vec<usize> = (0..Self::COUNT).collect();
        let mut rng = mix64(seed ^ 0x81_7426);
        for i in (1..Self::COUNT).rev() {
            rng = mix64(rng);
            let j = (rng % ((i + 1) as u64)) as usize;
            order.swap(i, j);
        }
        for &heavy_idx in order.iter().take(102) {
            rounds[heavy_idx] = 3_500;
        }
        let mut expected_sum = 0u64;
        for (i, &r) in rounds.iter().enumerate() {
            expected_sum = expected_sum.wrapping_add(iter_hash(seed ^ (i as u64), r));
        }
        Self {
            mode,
            seed,
            rounds,
            expected_sum,
            last_sum: 0,
        }
    }
}

impl BenchKernel for ImbalancedStealBench {
    fn run_batch(&mut self, batch: usize) {
        let seed = self.seed;
        let rounds = self.rounds.as_slice();
        let mut total = 0u64;
        for _ in 0..batch {
            total = match self.mode {
                RustImpl::Unipar => {
                    use unipar::prelude::*;
                    (0..Self::COUNT)
                        .into_par_iter()
                        .map(|i| iter_hash(seed ^ (i as u64), rounds[i]))
                        .reduce(|| 0u64, u64::wrapping_add)
                }
                RustImpl::RayonTokio => rayon_pool().install(|| {
                    use rayon::prelude::*;
                    (0..Self::COUNT)
                        .into_par_iter()
                        .map(|i| iter_hash(seed ^ (i as u64), rounds[i]))
                        .reduce(|| 0u64, u64::wrapping_add)
                }),
            };
            black_box(total);
        }
        self.last_sum = total;
    }

    fn verify(&self) -> Result<u64, String> {
        if self.last_sum == self.expected_sum {
            Ok(mix64(self.last_sum))
        } else {
            Err("imbalanced_steal sum mismatch".to_owned())
        }
    }
}

// ----------------------------------------------------------------------------
// 4. `skewed_groupby/128k@t4` (128K two-stage skewed group-by aggregation)
// ----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Event {
    key: u32,
    delta: u32,
}

#[derive(Clone, Copy, Default)]
struct Bucket {
    count: u64,
    sum: u64,
}

struct SkewedGroupByBench {
    mode: RustImpl,
    rows: Vec<Event>,
    partials: Vec<Bucket>,
    output: Vec<Bucket>,
    expected_digest: u64,
}

impl SkewedGroupByBench {
    const RECORDS: usize = 131_072;
    const BUCKETS: usize = 256;
    const SHARDS: usize = 64;
    const TILE: usize = 16;

    fn new(mode: RustImpl, seed: u64) -> Self {
        match mode {
            RustImpl::Unipar => ensure_unipar_configured(),
            RustImpl::RayonTokio => {
                let _ = rayon_pool();
            }
        }
        let mut rows = Vec::with_capacity(Self::RECORDS);
        let mut expected = vec![Bucket::default(); Self::BUCKETS];
        for i in 0..Self::RECORDS {
            let v = mix64(seed ^ ((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95)));
            let key = if (v & 7) == 0 {
                ((v >> 20) % (Self::BUCKETS as u64)) as u32
            } else {
                ((v >> 20) % 16) as u32
            };
            let ev = Event {
                key,
                delta: (v >> 32) as u32,
            };
            rows.push(ev);
            Self::aggregate_row(&mut expected[key as usize], ev);
        }
        let expected_digest = Self::hash_buckets(&expected);
        Self {
            mode,
            rows,
            partials: vec![Bucket::default(); Self::SHARDS * Self::BUCKETS],
            output: vec![Bucket::default(); Self::BUCKETS],
            expected_digest,
        }
    }

    #[inline]
    fn aggregate_row(bucket: &mut Bucket, row: Event) {
        if (row.delta & 7) == 0 {
            return;
        }
        bucket.count = bucket.count.wrapping_add(1);
        let add = if row.delta.is_multiple_of(31) {
            iter_hash(u64::from(row.delta), 12) & 0xffff
        } else {
            u64::from(row.delta)
        };
        bucket.sum = bucket.sum.wrapping_add(add);
    }

    fn hash_buckets(buckets: &[Bucket]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for bk in buckets {
            h = mix64(h ^ bk.count);
            h = mix64(h ^ bk.sum);
        }
        h
    }
}

impl BenchKernel for SkewedGroupByBench {
    fn run_batch(&mut self, batch: usize) {
        let rows = self.rows.as_slice();
        let span_len = Self::RECORDS / Self::SHARDS;
        for _ in 0..batch {
            let partials_ptr = DisjointMutPtr(self.partials.as_mut_ptr());
            let shard_fn = |shard: usize| {
                // SAFETY: Each `shard in 0..SHARDS` owns `[shard * BUCKETS .. (shard + 1) * BUCKETS]` exclusively.
                let part = unsafe {
                    core::slice::from_raw_parts_mut(
                        partials_ptr.raw().add(shard * Self::BUCKETS),
                        Self::BUCKETS,
                    )
                };
                part.fill(Bucket::default());
                let slice = &rows[shard * span_len..(shard + 1) * span_len];
                for &row in slice {
                    Self::aggregate_row(&mut part[row.key as usize], row);
                }
            };

            match self.mode {
                RustImpl::Unipar => {
                    use unipar::prelude::*;
                    (0..Self::SHARDS).into_par_iter().for_each(shard_fn);
                }
                RustImpl::RayonTokio => {
                    rayon_pool().install(|| {
                        use rayon::prelude::*;
                        (0..Self::SHARDS).into_par_iter().for_each(shard_fn);
                    });
                }
            }

            let partials_ro = self.partials.as_slice();
            let out_ptr = DisjointMutPtr(self.output.as_mut_ptr());
            let merge_fn = |block: usize| {
                let first = block * Self::TILE;
                // SAFETY: Each `block in 0..(BUCKETS / TILE)` owns `[first .. first + TILE]` exclusively.
                let tile_out = unsafe {
                    core::slice::from_raw_parts_mut(out_ptr.raw().add(first), Self::TILE)
                };
                tile_out.fill(Bucket::default());
                for shard in 0..Self::SHARDS {
                    let part = &partials_ro[shard * Self::BUCKETS + first..][..Self::TILE];
                    for k in 0..Self::TILE {
                        tile_out[k].count = tile_out[k].count.wrapping_add(part[k].count);
                        tile_out[k].sum = tile_out[k].sum.wrapping_add(part[k].sum);
                    }
                }
            };

            match self.mode {
                RustImpl::Unipar => {
                    use unipar::prelude::*;
                    (0..(Self::BUCKETS / Self::TILE))
                        .into_par_iter()
                        .for_each(merge_fn);
                }
                RustImpl::RayonTokio => {
                    rayon_pool().install(|| {
                        use rayon::prelude::*;
                        (0..(Self::BUCKETS / Self::TILE))
                            .into_par_iter()
                            .for_each(merge_fn);
                    });
                }
            }
            black_box(self.output.as_ptr());
        }
    }

    fn verify(&self) -> Result<u64, String> {
        let digest = Self::hash_buckets(&self.output);
        if digest == self.expected_digest {
            Ok(digest)
        } else {
            Err("skewed_groupby digest mismatch".to_owned())
        }
    }
}

// ----------------------------------------------------------------------------
// 5. `coro_dispatch/8k@t4` (8K 2-level stackless coroutine chains)
// ----------------------------------------------------------------------------

struct CoroDispatchBench {
    mode: RustImpl,
    seed: u64,
    results: Vec<u64>,
    expected_sum: u64,
}

impl CoroDispatchBench {
    const COUNT: usize = 8_192;

    fn new(mode: RustImpl, seed: u64) -> Self {
        match mode {
            RustImpl::Unipar => ensure_unipar_configured(),
            RustImpl::RayonTokio => {
                let _ = tokio_runtime();
            }
        }
        let mut expected_sum = 0u64;
        for i in 0..Self::COUNT {
            let x = seed
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(i as u64);
            let a = mix64(x);
            expected_sum = expected_sum.wrapping_add(mix64(a ^ 0x55aa_55aa));
        }
        Self {
            mode,
            seed,
            results: vec![0u64; Self::COUNT],
            expected_sum,
        }
    }

    async fn unipar_leaf(x: u64) -> u64 {
        unipar::task::yield_now().await;
        mix64(x)
    }

    async fn unipar_step(x: u64) -> u64 {
        let a = Self::unipar_leaf(x).await;
        Self::unipar_leaf(a ^ 0x55aa_55aa).await
    }

    async fn tokio_leaf(x: u64) -> u64 {
        tokio::task::yield_now().await;
        mix64(x)
    }

    async fn tokio_step(x: u64) -> u64 {
        let a = Self::tokio_leaf(x).await;
        Self::tokio_leaf(a ^ 0x55aa_55aa).await
    }
}

impl BenchKernel for CoroDispatchBench {
    fn run_batch(&mut self, batch: usize) {
        let seed = self.seed;
        for _ in 0..batch {
            let res_ptr = DisjointMutPtr(self.results.as_mut_ptr());
            match self.mode {
                RustImpl::Unipar => {
                    unipar::block_on(async move {
                        unipar::task::lanes(Self::COUNT)
                            .try_for_each(move |i, _| async move {
                                let x = seed
                                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                    .wrapping_add(i as u64);
                                let v = Self::unipar_step(x).await;
                                // SAFETY: Lane `i` writes exclusively to `results[i]` before barrier completion.
                                unsafe { res_ptr.raw().add(i).write(v) };
                                Ok::<(), unipar::Error>(())
                            })
                            .await
                            .expect("unipar coro_dispatch failed");
                    });
                }
                RustImpl::RayonTokio => {
                    tokio_runtime().block_on(async move {
                        let mut handles = Vec::with_capacity(Self::COUNT);
                        for i in 0..Self::COUNT {
                            handles.push(tokio::spawn(async move {
                                let x = seed
                                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                    .wrapping_add(i as u64);
                                let v = Self::tokio_step(x).await;
                                // SAFETY: Task `i` writes exclusively to `results[i]` before join.
                                unsafe { res_ptr.raw().add(i).write(v) };
                            }));
                        }
                        for h in handles {
                            h.await.expect("tokio coro_dispatch panicked");
                        }
                    });
                }
            }
            black_box(self.results.as_ptr());
        }
    }

    fn verify(&self) -> Result<u64, String> {
        let total = self
            .results
            .iter()
            .fold(0u64, |acc, &v| acc.wrapping_add(v));
        if total == self.expected_sum {
            Ok(mix64(total))
        } else {
            Err("coro_dispatch checksum mismatch".to_owned())
        }
    }
}

// ----------------------------------------------------------------------------
// 6. `async_pingpong/32x32@t4` (32 non-blocking Unix socketpairs x 32 round-trips)
// ----------------------------------------------------------------------------

#[cfg(unix)]
mod unix_pingpong {
    use super::*;
    use std::io;
    use std::os::fd::{AsRawFd, BorrowedFd, RawFd};
    use std::os::unix::net::UnixStream;
    use tokio::net::UnixStream as TokioUnixStream;
    use unipar::io::{AsyncBorrowedSocket, AsyncReadExt as _, AsyncWriteExt as _};

    async fn tokio_read_exact(stream: &TokioUnixStream, buf: &mut [u8]) -> io::Result<()> {
        let mut filled = 0usize;
        while filled < buf.len() {
            stream.readable().await?;
            match stream.try_read(&mut buf[filled..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "eof in tokio_read_exact",
                    ));
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    async fn tokio_write_all(stream: &TokioUnixStream, buf: &[u8]) -> io::Result<()> {
        let mut written = 0usize;
        while written < buf.len() {
            stream.writable().await?;
            match stream.try_write(&buf[written..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "write_zero in tokio_write_all",
                    ));
                }
                Ok(n) => written += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    pub(super) struct AsyncPingPongBench {
        mode: RustImpl,
        seed: u64,
        tokio_streams: Vec<(Arc<TokioUnixStream>, Arc<TokioUnixStream>)>,
        raw_fds: Vec<(RawFd, RawFd)>,
        _streams: Vec<(UnixStream, UnixStream)>,
        pair_hashes: [u64; Self::PAIRS],
        expected_digest: u64,
    }

    impl AsyncPingPongBench {
        const PAIRS: usize = 32;
        const TURNS: usize = 32;
        const MSG_BYTES: usize = 64;
        const XOR_MASK: u8 = 0x5A;

        pub(super) fn new(mode: RustImpl, seed: u64) -> Self {
            match mode {
                RustImpl::Unipar => ensure_unipar_configured(),
                RustImpl::RayonTokio => {
                    let _ = tokio_runtime();
                }
            }

            let mut streams = Vec::with_capacity(Self::PAIRS);
            let mut raw_fds = Vec::with_capacity(Self::PAIRS);
            let mut tokio_streams = Vec::new();

            if mode == RustImpl::RayonTokio {
                let _enter = tokio_runtime().enter();
                tokio_streams.reserve(Self::PAIRS);
                for _ in 0..Self::PAIRS {
                    let (c, s) = UnixStream::pair().expect("UnixStream::pair failed");
                    c.set_nonblocking(true).expect("set_nonblocking failed");
                    s.set_nonblocking(true).expect("set_nonblocking failed");
                    let tc =
                        Arc::new(TokioUnixStream::from_std(c).expect("TokioUnixStream client"));
                    let ts =
                        Arc::new(TokioUnixStream::from_std(s).expect("TokioUnixStream server"));
                    tokio_streams.push((tc, ts));
                }
            } else {
                for _ in 0..Self::PAIRS {
                    let (c, s) = UnixStream::pair().expect("UnixStream::pair failed");
                    c.set_nonblocking(true).expect("set_nonblocking failed");
                    s.set_nonblocking(true).expect("set_nonblocking failed");
                    raw_fds.push((c.as_raw_fd(), s.as_raw_fd()));
                    streams.push((c, s));
                }
            }

            let mut expected = 0u64;
            let mut buf = [0u8; Self::MSG_BYTES];
            for p in 0..Self::PAIRS {
                let mut h = 0u64;
                for t in 0..Self::TURNS {
                    Self::fill_payload(&mut buf, seed, p, t);
                    for b in &mut buf {
                        *b ^= Self::XOR_MASK;
                    }
                    h = mix64(h ^ fnv1a64(&buf, seed));
                }
                expected ^= h;
            }

            Self {
                mode,
                seed,
                tokio_streams,
                raw_fds,
                _streams: streams,
                pair_hashes: [0u64; Self::PAIRS],
                expected_digest: mix64(expected),
            }
        }

        #[inline]
        fn fill_payload(buf: &mut [u8; Self::MSG_BYTES], seed: u64, pair_idx: usize, turn: usize) {
            for w in 0..(Self::MSG_BYTES / 8) {
                let val =
                    mix64(seed ^ ((pair_idx as u64) << 20) ^ ((turn as u64) << 8) ^ (w as u64));
                buf[w * 8..(w + 1) * 8].copy_from_slice(&val.to_ne_bytes());
            }
        }
    }

    impl BenchKernel for AsyncPingPongBench {
        fn run_batch(&mut self, batch: usize) {
            let seed = self.seed;
            for _ in 0..batch {
                self.pair_hashes.fill(0);
                let hashes_ptr = DisjointMutPtr(self.pair_hashes.as_mut_ptr());

                match self.mode {
                    RustImpl::Unipar => {
                        let fds_copy = self.raw_fds.clone();
                        unipar::block_on(async move {
                            unipar::task::lanes(Self::PAIRS)
                                .colocate(NonZeroUsize::new(2).unwrap())
                                .try_for_each(move |p, role| {
                                    let (cfd, sfd) = fds_copy[p];
                                    async move {
                                        let mut tx = [0u8; Self::MSG_BYTES];
                                        let mut rx = [0u8; Self::MSG_BYTES];
                                        if role == 0 {
                                            // SAFETY: `self._streams` keeps `cfd` open for the entire batch.
                                            let bfd = unsafe { BorrowedFd::borrow_raw(cfd) };
                                            let mut sock =
                                                AsyncBorrowedSocket::from_borrowed_fd(bfd);
                                            let mut h = 0u64;
                                            for t in 0..Self::TURNS {
                                                Self::fill_payload(&mut tx, seed, p, t);
                                                sock.write_all(&tx).await?;
                                                sock.read_exact(&mut rx).await?;
                                                h = mix64(h ^ fnv1a64(&rx, seed));
                                            }
                                            // SAFETY: Client of pair `p` writes exclusively to `pair_hashes[p]`.
                                            unsafe { hashes_ptr.raw().add(p).write(h) };
                                        } else {
                                            // SAFETY: `self._streams` keeps `sfd` open for the entire batch.
                                            let bfd = unsafe { BorrowedFd::borrow_raw(sfd) };
                                            let mut sock =
                                                AsyncBorrowedSocket::from_borrowed_fd(bfd);
                                            for _ in 0..Self::TURNS {
                                                sock.read_exact(&mut rx).await?;
                                                for i in 0..Self::MSG_BYTES {
                                                    tx[i] = rx[i] ^ Self::XOR_MASK;
                                                }
                                                sock.write_all(&tx).await?;
                                            }
                                        }
                                        Ok::<(), unipar::Error>(())
                                    }
                                })
                                .await
                                .expect("unipar async_pingpong failed");
                        });
                    }
                    RustImpl::RayonTokio => {
                        let fds = self.tokio_streams.clone();
                        tokio_runtime().block_on(async move {
                            let mut handles = Vec::with_capacity(Self::PAIRS * 2);
                            for (p, (cfd, sfd)) in fds.into_iter().enumerate() {
                                handles.push(tokio::spawn(async move {
                                    let mut tx = [0u8; Self::MSG_BYTES];
                                    let mut rx = [0u8; Self::MSG_BYTES];
                                    let mut h = 0u64;
                                    for t in 0..Self::TURNS {
                                        Self::fill_payload(&mut tx, seed, p, t);
                                        tokio_write_all(&cfd, &tx).await.unwrap();
                                        tokio_read_exact(&cfd, &mut rx).await.unwrap();
                                        h = mix64(h ^ fnv1a64(&rx, seed));
                                    }
                                    // SAFETY: Client task `p` writes exclusively to `pair_hashes[p]`.
                                    unsafe { hashes_ptr.raw().add(p).write(h) };
                                }));
                                handles.push(tokio::spawn(async move {
                                    let mut tx = [0u8; Self::MSG_BYTES];
                                    let mut rx = [0u8; Self::MSG_BYTES];
                                    for _ in 0..Self::TURNS {
                                        tokio_read_exact(&sfd, &mut rx).await.unwrap();
                                        for i in 0..Self::MSG_BYTES {
                                            tx[i] = rx[i] ^ Self::XOR_MASK;
                                        }
                                        tokio_write_all(&sfd, &tx).await.unwrap();
                                    }
                                }));
                            }
                            for h in handles {
                                h.await.expect("tokio async_pingpong panicked");
                            }
                        });
                    }
                }
                black_box(self.pair_hashes.as_ptr());
            }
        }

        fn verify(&self) -> Result<u64, String> {
            let acc = self.pair_hashes.iter().fold(0u64, |a, &h| a ^ h);
            let digest = mix64(acc);
            if digest == self.expected_digest {
                Ok(digest)
            } else {
                Err("async_pingpong checksum mismatch".to_owned())
            }
        }
    }
}

// ----------------------------------------------------------------------------
// C ABI Bridge Called by `bench/cpp/worker.cpp`
// ----------------------------------------------------------------------------

/// Opaque FFI handle wrapping a prepared Rust benchmark kernel.
pub struct RustBenchHandle {
    kernel: Box<dyn BenchKernel>,
}

/// Prepares a Rust benchmark kernel (`op_id` 1..=6) for `rust-unipar` or `rayon-tokio`.
///
/// # Safety
///
/// `col_ptr` must point to `col_len` valid UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unipar_rust_bench_prepare(
    op_id: u32,
    col_ptr: *const u8,
    col_len: usize,
    seed: u64,
) -> *mut RustBenchHandle {
    if col_ptr.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Caller guarantees `col_ptr..col_ptr + col_len` is valid UTF-8 for this call.
    let col_bytes = unsafe { core::slice::from_raw_parts(col_ptr, col_len) };
    let Ok(col_str) = core::str::from_utf8(col_bytes) else {
        return core::ptr::null_mut();
    };
    let Some(mode) = RustImpl::parse(col_str) else {
        return core::ptr::null_mut();
    };

    let kernel: Box<dyn BenchKernel> = match op_id {
        1 => Box::new(SimdDotBench::new(mode, seed)),
        2 => Box::new(ParallelForFineBench::new(mode, seed)),
        3 => Box::new(ImbalancedStealBench::new(mode, seed)),
        4 => Box::new(SkewedGroupByBench::new(mode, seed)),
        5 => Box::new(CoroDispatchBench::new(mode, seed)),
        #[cfg(unix)]
        6 => Box::new(unix_pingpong::AsyncPingPongBench::new(mode, seed)),
        _ => return core::ptr::null_mut(),
    };

    Box::into_raw(Box::new(RustBenchHandle { kernel }))
}

/// Executes `batch` iterations on a prepared Rust benchmark handle.
///
/// # Safety
///
/// `handle` must be a valid non-null pointer returned by [`unipar_rust_bench_prepare`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unipar_rust_bench_run_batch(handle: *mut RustBenchHandle, batch: usize) {
    if handle.is_null() {
        return;
    }
    // SAFETY: Exclusive mutable access to live handle during `run_batch`.
    let h = unsafe { &mut *handle };
    h.kernel.run_batch(batch);
}

/// Verifies the last batch output and writes the 64-bit oracle digest into `*out_digest`.
/// Returns `1` on exact verification match, `0` on mismatch.
///
/// # Safety
///
/// `handle` and `out_digest` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unipar_rust_bench_verify(
    handle: *const RustBenchHandle,
    out_digest: *mut u64,
) -> i32 {
    if handle.is_null() || out_digest.is_null() {
        return 0;
    }
    // SAFETY: Shared read access to live handle and valid output `u64` pointer.
    let h = unsafe { &*handle };
    match h.kernel.verify() {
        Ok(digest) => {
            // SAFETY: `out_digest` is non-null and aligned.
            unsafe { *out_digest = digest };
            1
        }
        Err(_) => {
            // SAFETY: `out_digest` is non-null and aligned.
            unsafe { *out_digest = 0 };
            0
        }
    }
}

/// Releases a prepared Rust benchmark handle.
///
/// # Safety
///
/// `handle` must be null or a pointer returned by [`unipar_rust_bench_prepare`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unipar_rust_bench_destroy(handle: *mut RustBenchHandle) {
    if !handle.is_null() {
        // SAFETY: Reclaims the `Box` allocated in `unipar_rust_bench_prepare`.
        unsafe { drop(Box::from_raw(handle)) };
    }
}
