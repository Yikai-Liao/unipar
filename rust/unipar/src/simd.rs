// SPDX-License-Identifier: MIT
//! Isolated multi-accumulator SIMD reduction kernels and zero-allocation parallel tiling.
//!
//! Keeps eight independent vector accumulators (`acc0..acc7`) live per loop iteration
//! to saturate 4-wide NEON/AVX FMA pipelines across multi-cycle FMA latency while
//! remaining 100% portable and allocation-free across stable Rust targets.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::{Error, FaultKind, Result};

/// Float trait supporting wide multi-accumulator inner products, norms, and bit transport.
pub trait SimdFloat: Copy + Default + Send + Sync + 'static {
    /// Encodes `self` losslessly into a 64-bit atomic payload.
    fn to_u64_bits(self) -> u64;
    /// Reconstructs `Self` from its 64-bit atomic payload.
    fn from_u64_bits(bits: u64) -> Self;
    /// Computes the inner product $\sum_i a_i b_i$ of two equal-length slices.
    fn dot_slice(a: &[Self], b: &[Self]) -> Self;
    /// Computes the reassociating parallel-friendly sum $\sum_i a_i$.
    fn sum_slice(a: &[Self]) -> Self;
    /// Computes the squared-norm sum $\sum_i a_i^2$.
    fn sum_sq_slice(a: &[Self]) -> Self;
}

impl SimdFloat for f32 {
    #[inline]
    fn to_u64_bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    #[inline]
    fn from_u64_bits(bits: u64) -> Self {
        Self::from_bits(bits as u32)
    }

    #[inline]
    fn dot_slice(a: &[Self], b: &[Self]) -> Self {
        assert_eq!(a.len(), b.len(), "simd::dot slice length mismatch");
        let (a_chunks, a_rem) = a.as_chunks::<32>();
        let (b_chunks, b_rem) = b.as_chunks::<32>();
        let mut acc = [[0.0_f32; 4]; 8];
        for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
            for (g, slot) in acc.iter_mut().enumerate() {
                let base = g * 4;
                for (k, lane) in slot.iter_mut().enumerate() {
                    *lane = ca[base + k].mul_add(cb[base + k], *lane);
                }
            }
        }
        let mut total = 0.0_f32;
        let [a0, a1, a2, a3, a4, a5, a6, a7] = acc;
        for k in 0..4 {
            total += (a0[k] + a4[k]) + (a1[k] + a5[k]) + (a2[k] + a6[k]) + (a3[k] + a7[k]);
        }
        for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
            total = x.mul_add(y, total);
        }
        total
    }

    #[inline]
    fn sum_slice(a: &[Self]) -> Self {
        let (chunks, rem) = a.as_chunks::<32>();
        let mut acc = [[0.0_f32; 4]; 8];
        for c in chunks {
            for (g, slot) in acc.iter_mut().enumerate() {
                let base = g * 4;
                for (k, lane) in slot.iter_mut().enumerate() {
                    *lane += c[base + k];
                }
            }
        }
        let mut total = 0.0_f32;
        let [a0, a1, a2, a3, a4, a5, a6, a7] = acc;
        for k in 0..4 {
            total += (a0[k] + a4[k]) + (a1[k] + a5[k]) + (a2[k] + a6[k]) + (a3[k] + a7[k]);
        }
        for &x in rem {
            total += x;
        }
        total
    }

    #[inline]
    fn sum_sq_slice(a: &[Self]) -> Self {
        let (chunks, rem) = a.as_chunks::<32>();
        let mut acc = [[0.0_f32; 4]; 8];
        for c in chunks {
            for (g, slot) in acc.iter_mut().enumerate() {
                let base = g * 4;
                for (k, lane) in slot.iter_mut().enumerate() {
                    *lane = c[base + k].mul_add(c[base + k], *lane);
                }
            }
        }
        let mut total = 0.0_f32;
        let [a0, a1, a2, a3, a4, a5, a6, a7] = acc;
        for k in 0..4 {
            total += (a0[k] + a4[k]) + (a1[k] + a5[k]) + (a2[k] + a6[k]) + (a3[k] + a7[k]);
        }
        for &x in rem {
            total = x.mul_add(x, total);
        }
        total
    }
}

impl SimdFloat for f64 {
    #[inline]
    fn to_u64_bits(self) -> u64 {
        self.to_bits()
    }

    #[inline]
    fn from_u64_bits(bits: u64) -> Self {
        Self::from_bits(bits)
    }

    #[inline]
    fn dot_slice(a: &[Self], b: &[Self]) -> Self {
        assert_eq!(a.len(), b.len(), "simd::dot slice length mismatch");
        let (a_chunks, a_rem) = a.as_chunks::<16>();
        let (b_chunks, b_rem) = b.as_chunks::<16>();
        let mut acc = [[0.0_f64; 2]; 8];
        for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
            for (g, slot) in acc.iter_mut().enumerate() {
                let base = g * 2;
                for (k, lane) in slot.iter_mut().enumerate() {
                    *lane = ca[base + k].mul_add(cb[base + k], *lane);
                }
            }
        }
        let p0 = (acc[0][0] + acc[4][0]) + (acc[0][1] + acc[4][1]);
        let p1 = (acc[1][0] + acc[5][0]) + (acc[1][1] + acc[5][1]);
        let p2 = (acc[2][0] + acc[6][0]) + (acc[2][1] + acc[6][1]);
        let p3 = (acc[3][0] + acc[7][0]) + (acc[3][1] + acc[7][1]);
        let mut total = (p0 + p1) + (p2 + p3);
        for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
            total = x.mul_add(y, total);
        }
        total
    }

    #[inline]
    fn sum_slice(a: &[Self]) -> Self {
        let (chunks, rem) = a.as_chunks::<16>();
        let mut acc = [[0.0_f64; 2]; 8];
        for c in chunks {
            for (g, slot) in acc.iter_mut().enumerate() {
                let base = g * 2;
                for (k, lane) in slot.iter_mut().enumerate() {
                    *lane += c[base + k];
                }
            }
        }
        let p0 = (acc[0][0] + acc[4][0]) + (acc[0][1] + acc[4][1]);
        let p1 = (acc[1][0] + acc[5][0]) + (acc[1][1] + acc[5][1]);
        let p2 = (acc[2][0] + acc[6][0]) + (acc[2][1] + acc[6][1]);
        let p3 = (acc[3][0] + acc[7][0]) + (acc[3][1] + acc[7][1]);
        let mut total = (p0 + p1) + (p2 + p3);
        for &x in rem {
            total += x;
        }
        total
    }

    #[inline]
    fn sum_sq_slice(a: &[Self]) -> Self {
        let (chunks, rem) = a.as_chunks::<16>();
        let mut acc = [[0.0_f64; 2]; 8];
        for c in chunks {
            for (g, slot) in acc.iter_mut().enumerate() {
                let base = g * 2;
                for (k, lane) in slot.iter_mut().enumerate() {
                    *lane = c[base + k].mul_add(c[base + k], *lane);
                }
            }
        }
        let p0 = (acc[0][0] + acc[4][0]) + (acc[0][1] + acc[4][1]);
        let p1 = (acc[1][0] + acc[5][0]) + (acc[1][1] + acc[5][1]);
        let p2 = (acc[2][0] + acc[6][0]) + (acc[2][1] + acc[6][1]);
        let p3 = (acc[3][0] + acc[7][0]) + (acc[3][1] + acc[7][1]);
        let mut total = (p0 + p1) + (p2 + p3);
        for &x in rem {
            total = x.mul_add(x, total);
        }
        total
    }
}

fn parallel_reduce_float<T: SimdFloat>(len: usize, leaf: impl Fn(usize, usize) -> T + Sync) -> T {
    const PAR_THRESHOLD: usize = 16_384;
    const MAX_TILES: usize = 64;
    let rt = crate::scheduler::UnifiedRuntime::global();
    let workers = rt.worker_count();
    if len <= PAR_THRESHOLD || workers <= 1 {
        return leaf(0, len);
    }
    let target_tiles = (workers * 8).clamp(1, MAX_TILES);
    let chunk_len = len.div_ceil(target_tiles).max(PAR_THRESHOLD);
    let n_chunks = len.div_ceil(chunk_len);
    debug_assert!(n_chunks <= MAX_TILES);

    let partials: [AtomicU64; MAX_TILES] = core::array::from_fn(|_| AtomicU64::new(0));
    rt.parallel_for_chunks(n_chunks, |idx| {
        let lo = idx * chunk_len;
        let hi = (lo + chunk_len).min(len);
        let val = leaf(lo, hi);
        partials[idx].store(val.to_u64_bits(), Ordering::Relaxed);
    });

    let mut vals = [T::default(); MAX_TILES];
    for (dst, src) in vals[..n_chunks].iter_mut().zip(&partials[..n_chunks]) {
        *dst = T::from_u64_bits(src.load(Ordering::Relaxed));
    }
    T::sum_slice(&vals[..n_chunks])
}

/// Checked parallel + wide SIMD inner product returning `InvalidArgument` on length mismatch.
pub fn try_dot<T: SimdFloat>(a: &[T], b: &[T]) -> Result<T> {
    if a.len() != b.len() {
        return Err(Error::new(FaultKind::InvalidArgument));
    }
    Ok(parallel_reduce_float(a.len(), |lo, hi| {
        T::dot_slice(&a[lo..hi], &b[lo..hi])
    }))
}

/// Parallel + wide SIMD inner product of equal-length slices (`panics` on length mismatch).
#[must_use]
pub fn dot<T: SimdFloat>(a: &[T], b: &[T]) -> T {
    try_dot(a, b).expect("simd::dot requires equal slice lengths")
}

/// Parallel + wide SIMD sum over `a`.
#[must_use]
pub fn sum<T: SimdFloat>(a: &[T]) -> T {
    parallel_reduce_float(a.len(), |lo, hi| T::sum_slice(&a[lo..hi]))
}

/// Parallel + wide SIMD sum of squares over `a`.
#[must_use]
pub fn sum_sq<T: SimdFloat>(a: &[T]) -> T {
    parallel_reduce_float(a.len(), |lo, hi| T::sum_sq_slice(&a[lo..hi]))
}
