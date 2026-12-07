// SPDX-License-Identifier: MIT
//! Rayon-compatible parallel iterator traits backed by Unipar's flat $O(1)$-stack
//! work-gang engine and 4-way multi-accumulator SIMD reductions.

use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::scheduler::UnifiedRuntime;
use crate::shm::{IsolatedKernel, ShmContext};
use crate::simd;

/// Minimum element grain below which single-item parallel calls run inline on the caller.
pub const MIN_PARALLEL_GRAIN: usize = 8;

fn target_chunk_count(total_hint: usize, workers: usize) -> usize {
    if workers <= 1 || total_hint <= MIN_PARALLEL_GRAIN {
        1
    } else {
        let max_splits = (workers * 16).min(128);
        total_hint.div_ceil(MIN_PARALLEL_GRAIN).clamp(2, max_splits)
    }
}

/// Core parallel iterator contract matching `rayon::iter::ParallelIterator` signatures.
///
/// Evaluates pipelines in $O(1)$ stack depth without wrapping closures in `Arc`.
pub trait ParallelIterator: Sized + Send {
    /// Element type yielded across worker threads.
    type Item: Send;

    /// Estimated element count used to select inline fast-path vs parallel chunk count.
    fn cost_hint(&self) -> usize;

    /// Folds all elements sequentially on the current thread (used by the small-range fast path).
    fn fold_inline<Acc, F, C>(self, init: Acc, fold_op: &F, cancelled: &C) -> Acc
    where
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync;

    /// Splits execution across `num_chunks` (`>= 2`), producing one folded `Acc` per chunk
    /// in strict chunk order `0..actual_chunks`.
    fn fold_chunks_parallel<Acc, Id, F, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &F,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync;

    /// Applies `map_op` to every element in parallel without heap-allocating the closure.
    fn map<F, R>(self, map_op: F) -> Map<Self, F>
    where
        F: Fn(Self::Item) -> R + Sync + Send,
        R: Send,
    {
        Map { base: self, map_op }
    }

    /// Retains only elements satisfying `filter_op`.
    fn filter<P>(self, filter_op: P) -> Filter<Self, P>
    where
        P: Fn(&Self::Item) -> bool + Sync + Send,
    {
        Filter {
            base: self,
            filter_op,
        }
    }

    /// Copies `&'a T` elements by value (`T: Copy`).
    fn copied<'a, T>(self) -> Copied<Self>
    where
        Self: ParallelIterator<Item = &'a T>,
        T: 'a + Copy + Send + Sync,
    {
        Copied { base: self }
    }

    /// Clones `&'a T` elements by value (`T: Clone`).
    fn cloned<'a, T>(self) -> Cloned<Self>
    where
        Self: ParallelIterator<Item = &'a T>,
        T: 'a + Clone + Send + Sync,
    {
        Cloned { base: self }
    }

    /// Folds chunks into per-chunk accumulators initialized via `identity()`,
    /// matching `rayon::iter::ParallelIterator::fold`.
    fn fold<Acc, Id, F>(self, identity: Id, fold_op: F) -> Fold<Self, Id, F>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync + Send,
        F: Fn(Acc, Self::Item) -> Acc + Sync + Send,
    {
        Fold {
            base: self,
            identity,
            fold_op,
        }
    }

    /// Dispatches each element to a crash-isolated shared-memory kernel.
    fn map_isolated<'a, K>(self, ctx: &'a ShmContext<'a>, kernel: K) -> MapIsolated<'a, Self, K>
    where
        K: IsolatedKernel<Input = Self::Item>,
    {
        MapIsolated {
            base: self,
            ctx,
            kernel,
        }
    }

    /// Associatively reduces elements using `identity()` per chunk and `op(left, right)`
    /// across chunk boundaries, matching `rayon::iter::ParallelIterator::reduce`.
    fn reduce<OP, ID>(self, identity: ID, op: OP) -> Self::Item
    where
        OP: Fn(Self::Item, Self::Item) -> Self::Item + Sync + Send,
        ID: Fn() -> Self::Item + Sync + Send,
    {
        let rt = UnifiedRuntime::global();
        let chunks = target_chunk_count(self.cost_hint(), rt.worker_count());
        if chunks <= 1 {
            return self.fold_inline(identity(), &op, &|| false);
        }
        let partials = self.fold_chunks_parallel(rt, chunks, &identity, &op, &|| false);
        partials.into_iter().fold(identity(), &op)
    }

    /// Associatively reduces elements without requiring an explicit identity value.
    fn reduce_with<OP>(self, op: OP) -> Option<Self::Item>
    where
        OP: Fn(Self::Item, Self::Item) -> Self::Item + Sync + Send,
    {
        let rt = UnifiedRuntime::global();
        let chunks = target_chunk_count(self.cost_hint(), rt.worker_count());
        let fold_opt = |acc: Option<Self::Item>, item: Self::Item| match acc {
            Some(prev) => Some(op(prev, item)),
            None => Some(item),
        };
        if chunks <= 1 {
            return self.fold_inline(None, &fold_opt, &|| false);
        }
        let partials = self.fold_chunks_parallel(rt, chunks, &|| None, &fold_opt, &|| false);
        partials.into_iter().flatten().reduce(&op)
    }

    /// Executes `op` for every element across the unified pool.
    fn for_each<OP>(self, op: OP)
    where
        OP: Fn(Self::Item) + Sync + Send,
    {
        let rt = UnifiedRuntime::global();
        let chunks = target_chunk_count(self.cost_hint(), rt.worker_count());
        let unit_fold = |(), item| op(item);
        if chunks <= 1 {
            self.fold_inline((), &unit_fold, &|| false);
        } else {
            let _ = self.fold_chunks_parallel(rt, chunks, &|| (), &unit_fold, &|| false);
        }
    }

    /// Fallible parallel `for_each` that short-circuits remaining chunks on the first `Err`.
    fn try_for_each<OP, E>(self, op: OP) -> core::result::Result<(), E>
    where
        OP: Fn(Self::Item) -> core::result::Result<(), E> + Sync + Send,
        E: Send,
    {
        let rt = UnifiedRuntime::global();
        let chunks = target_chunk_count(self.cost_hint(), rt.worker_count());
        let failed = AtomicBool::new(false);
        let cancel = || failed.load(Ordering::Relaxed);
        let step = |acc: core::result::Result<(), E>, item| {
            acc?;
            let res = op(item);
            if res.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
            res
        };
        if chunks <= 1 {
            return self.fold_inline(Ok(()), &step, &cancel);
        }
        for part in self.fold_chunks_parallel(rt, chunks, &|| Ok(()), &step, &cancel) {
            part?;
        }
        Ok(())
    }

    /// Sums elements into `S`.
    fn sum<S>(self) -> S
    where
        S: ParallelSum<Self::Item>,
    {
        S::par_sum(self)
    }

    /// Counts elements yielded by this parallel iterator.
    fn count(self) -> usize {
        let rt = UnifiedRuntime::global();
        let chunks = target_chunk_count(self.cost_hint(), rt.worker_count());
        let step = |acc: usize, _: Self::Item| acc + 1;
        if chunks <= 1 {
            self.fold_inline(0, &step, &|| false)
        } else {
            self.fold_chunks_parallel(rt, chunks, &|| 0usize, &step, &|| false)
                .into_iter()
                .sum()
        }
    }

    /// Collects parallel results into `C` (preserving input order for `Vec<T>` and
    /// short-circuiting on first error for `Result<Vec<T>, E>`).
    fn collect<C>(self) -> C
    where
        C: FromParallelIterator<Self::Item>,
    {
        C::from_par_iter(self)
    }
}

/// Marker extension for random-access parallel iterators with exact known length.
pub trait IndexedParallelIterator: ParallelIterator {
    /// Exact number of elements before filtering.
    fn len(&self) -> usize;

    /// Returns `true` when `len() == 0`.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Parallel sum accumulator supporting both owned `T` and borrowed `&'a T` items.
pub trait ParallelSum<Item: Send>: Sized + Send {
    /// Reduces `iter` into `Self`.
    fn par_sum<I: ParallelIterator<Item = Item>>(iter: I) -> Self;
}

macro_rules! impl_parallel_sum {
    ($($t:ty => $zero:expr),* $(,)?) => {
        $(
            impl ParallelSum<$t> for $t {
                fn par_sum<I: ParallelIterator<Item = $t>>(iter: I) -> Self {
                    iter.reduce(|| $zero, |a, b| a + b)
                }
            }

            impl<'a> ParallelSum<&'a $t> for $t {
                fn par_sum<I: ParallelIterator<Item = &'a $t>>(iter: I) -> Self {
                    let rt = UnifiedRuntime::global();
                    let chunks = target_chunk_count(iter.cost_hint(), rt.worker_count());
                    let step = |acc: $t, &x: &'a $t| acc + x;
                    if chunks <= 1 {
                        iter.fold_inline($zero, &step, &|| false)
                    } else {
                        iter.fold_chunks_parallel(rt, chunks, &|| $zero, &step, &|| false)
                            .into_iter()
                            .fold($zero, |a, b| a + b)
                    }
                }
            }
        )*
    };
}

impl_parallel_sum!(
    u8 => 0, u16 => 0, u32 => 0, u64 => 0, u128 => 0, usize => 0,
    i8 => 0, i16 => 0, i32 => 0, i64 => 0, i128 => 0, isize => 0,
    f32 => 0.0, f64 => 0.0,
);

/// Helper sealing direct 4-way SIMD `.sum()` specialization on contiguous float slices.
pub trait SimdSliceSum<F: simd::SimdFloat>: Sized {
    /// Reduces a contiguous slice of `F` via 4-way multi-accumulator SIMD.
    fn sum_contiguous(slice: &[F]) -> Self;
}

impl SimdSliceSum<f32> for f32 {
    #[inline]
    fn sum_contiguous(slice: &[f32]) -> Self {
        simd::sum(slice)
    }
}

impl SimdSliceSum<f64> for f64 {
    #[inline]
    fn sum_contiguous(slice: &[f64]) -> Self {
        simd::sum(slice)
    }
}

/// Conversion target for [`ParallelIterator::collect`], matching `rayon::iter::FromParallelIterator`.
pub trait FromParallelIterator<T: Send>: Sized + Send {
    /// Builds `Self` from `par_iter`.
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>;
}

impl<T: Send> FromParallelIterator<T> for Vec<T> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        let iter = par_iter.into_par_iter();
        let hint = iter.cost_hint();
        let rt = UnifiedRuntime::global();
        let chunks = target_chunk_count(hint, rt.worker_count());
        let push_op = |mut vec: Vec<T>, item: T| {
            vec.push(item);
            vec
        };
        if chunks <= 1 {
            return iter.fold_inline(Vec::with_capacity(hint), &push_op, &|| false);
        }
        let per_chunk_cap = hint.div_ceil(chunks);
        let parts = iter.fold_chunks_parallel(
            rt,
            chunks,
            &|| Vec::with_capacity(per_chunk_cap),
            &push_op,
            &|| false,
        );
        let total_len: usize = parts.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total_len);
        for mut part in parts {
            out.append(&mut part);
        }
        out
    }
}

impl<T: Send, E: Send> FromParallelIterator<core::result::Result<T, E>>
    for core::result::Result<Vec<T>, E>
{
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = core::result::Result<T, E>>,
    {
        let iter = par_iter.into_par_iter();
        let hint = iter.cost_hint();
        let rt = UnifiedRuntime::global();
        let chunks = target_chunk_count(hint, rt.worker_count());
        let cancelled = AtomicBool::new(false);
        let check_cancel = || cancelled.load(Ordering::Relaxed);
        let step = |acc: core::result::Result<Vec<T>, E>, item: core::result::Result<T, E>| {
            let mut vec = acc?;
            match item {
                Ok(v) => {
                    vec.push(v);
                    Ok(vec)
                }
                Err(err) => {
                    cancelled.store(true, Ordering::Relaxed);
                    Err(err)
                }
            }
        };

        if chunks <= 1 {
            return iter.fold_inline(Ok(Vec::with_capacity(hint)), &step, &check_cancel);
        }
        let per_chunk_cap = hint.div_ceil(chunks);
        let parts = iter.fold_chunks_parallel(
            rt,
            chunks,
            &|| Ok(Vec::with_capacity(per_chunk_cap)),
            &step,
            &check_cancel,
        );
        let mut resolved = Vec::with_capacity(parts.len());
        let mut total_len = 0usize;
        for part in parts {
            let v = part?;
            total_len += v.len();
            resolved.push(v);
        }
        let mut out = Vec::with_capacity(total_len);
        for mut v in resolved {
            out.append(&mut v);
        }
        Ok(out)
    }
}

/// Conversion into a [`ParallelIterator`].
pub trait IntoParallelIterator {
    /// Parallel iterator type.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// Yielded element type.
    type Item: Send;

    /// Converts `self` into a parallel iterator.
    fn into_par_iter(self) -> Self::Iter;
}

impl<I: ParallelIterator> IntoParallelIterator for I {
    type Iter = Self;
    type Item = I::Item;

    fn into_par_iter(self) -> Self::Iter {
        self
    }
}

/// Shared-reference `.par_iter()` extension matching `rayon::iter::IntoParallelRefIterator`.
pub trait IntoParallelRefIterator<'data> {
    /// Parallel iterator type.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// Borrowed element type.
    type Item: Send + 'data;

    /// Creates a parallel iterator over shared references.
    fn par_iter(&'data self) -> Self::Iter;
}

/// Exclusive-reference `.par_iter_mut()` extension matching `rayon::iter::IntoParallelRefMutIterator`.
pub trait IntoParallelRefMutIterator<'data> {
    /// Parallel iterator type.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// Mutably borrowed element type.
    type Item: Send + 'data;

    /// Creates a parallel iterator over mutable references.
    fn par_iter_mut(&'data mut self) -> Self::Iter;
}

/// Slice chunking extensions matching `rayon::slice::ParallelSlice`.
pub trait ParallelSlice<T: Sync> {
    /// Returns the underlying slice.
    fn as_parallel_slice(&self) -> &[T];

    /// Parallel iterator over non-overlapping `chunk_size` sub-slices.
    fn par_chunks(&self, chunk_size: usize) -> ParChunks<'_, T> {
        assert!(chunk_size > 0, "chunk_size must not be zero");
        ParChunks {
            slice: self.as_parallel_slice(),
            chunk_size,
        }
    }
}

impl<T: Sync> ParallelSlice<T> for [T] {
    fn as_parallel_slice(&self) -> &[T] {
        self
    }
}

/// Mutable slice chunking extensions matching `rayon::slice::ParallelSliceMut`.
pub trait ParallelSliceMut<T: Send> {
    /// Returns the underlying mutable slice.
    fn as_parallel_slice_mut(&mut self) -> &mut [T];

    /// Parallel iterator over non-overlapping mutable `chunk_size` sub-slices.
    fn par_chunks_mut(&mut self, chunk_size: usize) -> ParChunksMut<'_, T> {
        assert!(chunk_size > 0, "chunk_size must not be zero");
        ParChunksMut {
            slice: self.as_parallel_slice_mut(),
            chunk_size,
        }
    }
}

impl<T: Send> ParallelSliceMut<T> for [T] {
    fn as_parallel_slice_mut(&mut self) -> &mut [T] {
        self
    }
}

fn execute_chunk_slots<Chunk, Acc, Run>(
    rt: &UnifiedRuntime,
    chunks: Vec<Chunk>,
    run_chunk: Run,
) -> Vec<Acc>
where
    Chunk: Send,
    Acc: Send,
    Run: Fn(Chunk) -> Acc + Sync,
{
    let count = chunks.len();
    let inputs: Vec<Mutex<Option<Chunk>>> =
        chunks.into_iter().map(|c| Mutex::new(Some(c))).collect();
    let outputs: Vec<Mutex<Option<Acc>>> = (0..count).map(|_| Mutex::new(None)).collect();

    rt.parallel_for_chunks(count, |idx| {
        let taken = inputs[idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(chunk) = taken {
            let acc = run_chunk(chunk);
            *outputs[idx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(acc);
        }
    });

    outputs
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("every parallel chunk slot must be evaluated")
        })
        .collect()
}

fn fold_slice_4way<'a, T, Acc, F, C>(
    slice: &'a [T],
    mut acc: Acc,
    fold_op: &F,
    cancelled: &C,
) -> Acc
where
    F: Fn(Acc, &'a T) -> Acc + Sync,
    C: Fn() -> bool + Sync,
{
    let (chunks, rem) = slice.as_chunks::<4>();
    for c in chunks {
        if cancelled() {
            return acc;
        }
        acc = fold_op(acc, &c[0]);
        acc = fold_op(acc, &c[1]);
        acc = fold_op(acc, &c[2]);
        acc = fold_op(acc, &c[3]);
    }
    for item in rem {
        if cancelled() {
            return acc;
        }
        acc = fold_op(acc, item);
    }
    acc
}

/// Parallel iterator over `&'a [T]`.
#[derive(Debug)]
pub struct SliceParIter<'a, T: Sync> {
    slice: &'a [T],
}

impl<F: simd::SimdFloat> SliceParIter<'_, F> {
    /// Direct 4-way multi-accumulator SIMD sum specialization for `&[f32]` and `&[f64]`.
    #[inline]
    pub fn sum<S: SimdSliceSum<F>>(self) -> S {
        S::sum_contiguous(self.slice)
    }
}

impl<'a, T: Sync + 'a> ParallelIterator for SliceParIter<'a, T> {
    type Item = &'a T;

    fn cost_hint(&self) -> usize {
        self.slice.len()
    }

    fn fold_inline<Acc, F, C>(self, init: Acc, fold_op: &F, cancelled: &C) -> Acc
    where
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        fold_slice_4way(self.slice, init, fold_op, cancelled)
    }

    fn fold_chunks_parallel<Acc, Id, F, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &F,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        if self.slice.is_empty() {
            return vec![identity()];
        }
        let chunk_len = self.slice.len().div_ceil(num_chunks.max(1)).max(1);
        let parts: Vec<&'a [T]> = self.slice.chunks(chunk_len).collect();
        execute_chunk_slots(rt, parts, |sub| {
            fold_slice_4way(sub, identity(), fold_op, cancelled)
        })
    }
}

impl<'a, T: Sync + 'a> IndexedParallelIterator for SliceParIter<'a, T> {
    fn len(&self) -> usize {
        self.slice.len()
    }
}

impl<'data, T: Sync + 'data> IntoParallelIterator for &'data [T] {
    type Iter = SliceParIter<'data, T>;
    type Item = &'data T;

    fn into_par_iter(self) -> Self::Iter {
        SliceParIter { slice: self }
    }
}

impl<'data, T: Sync + 'data> IntoParallelIterator for &'data Vec<T> {
    type Iter = SliceParIter<'data, T>;
    type Item = &'data T;

    fn into_par_iter(self) -> Self::Iter {
        SliceParIter {
            slice: self.as_slice(),
        }
    }
}

impl<'data, T: Sync + 'data> IntoParallelRefIterator<'data> for [T] {
    type Iter = SliceParIter<'data, T>;
    type Item = &'data T;

    fn par_iter(&'data self) -> Self::Iter {
        SliceParIter { slice: self }
    }
}

impl<'data, T: Sync + 'data> IntoParallelRefIterator<'data> for Vec<T> {
    type Iter = SliceParIter<'data, T>;
    type Item = &'data T;

    fn par_iter(&'data self) -> Self::Iter {
        SliceParIter {
            slice: self.as_slice(),
        }
    }
}

/// Parallel iterator over `&'a mut [T]`.
#[derive(Debug)]
pub struct SliceParIterMut<'a, T: Send> {
    slice: &'a mut [T],
}

impl<'a, T: Send + 'a> ParallelIterator for SliceParIterMut<'a, T> {
    type Item = &'a mut T;

    fn cost_hint(&self) -> usize {
        self.slice.len()
    }

    fn fold_inline<Acc, F, C>(self, mut acc: Acc, fold_op: &F, cancelled: &C) -> Acc
    where
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        for item in self.slice {
            if cancelled() {
                return acc;
            }
            acc = fold_op(acc, item);
        }
        acc
    }

    fn fold_chunks_parallel<Acc, Id, F, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &F,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        if self.slice.is_empty() {
            return vec![identity()];
        }
        let chunk_len = self.slice.len().div_ceil(num_chunks.max(1)).max(1);
        let parts: Vec<&'a mut [T]> = self.slice.chunks_mut(chunk_len).collect();
        execute_chunk_slots(rt, parts, |sub| {
            let mut acc = identity();
            for item in sub {
                if cancelled() {
                    break;
                }
                acc = fold_op(acc, item);
            }
            acc
        })
    }
}

impl<'a, T: Send + 'a> IndexedParallelIterator for SliceParIterMut<'a, T> {
    fn len(&self) -> usize {
        self.slice.len()
    }
}

impl<'data, T: Send + 'data> IntoParallelIterator for &'data mut [T] {
    type Iter = SliceParIterMut<'data, T>;
    type Item = &'data mut T;

    fn into_par_iter(self) -> Self::Iter {
        SliceParIterMut { slice: self }
    }
}

impl<'data, T: Send + 'data> IntoParallelIterator for &'data mut Vec<T> {
    type Iter = SliceParIterMut<'data, T>;
    type Item = &'data mut T;

    fn into_par_iter(self) -> Self::Iter {
        SliceParIterMut {
            slice: self.as_mut_slice(),
        }
    }
}

impl<'data, T: Send + 'data> IntoParallelRefMutIterator<'data> for [T] {
    type Iter = SliceParIterMut<'data, T>;
    type Item = &'data mut T;

    fn par_iter_mut(&'data mut self) -> Self::Iter {
        SliceParIterMut { slice: self }
    }
}

impl<'data, T: Send + 'data> IntoParallelRefMutIterator<'data> for Vec<T> {
    type Iter = SliceParIterMut<'data, T>;
    type Item = &'data mut T;

    fn par_iter_mut(&'data mut self) -> Self::Iter {
        SliceParIterMut {
            slice: self.as_mut_slice(),
        }
    }
}

/// Parallel iterator over owned `Vec<T>`.
#[derive(Debug)]
pub struct VecIntoParIter<T: Send> {
    items: Vec<T>,
}

impl<T: Send> ParallelIterator for VecIntoParIter<T> {
    type Item = T;

    fn cost_hint(&self) -> usize {
        self.items.len()
    }

    fn fold_inline<Acc, F, C>(self, mut acc: Acc, fold_op: &F, cancelled: &C) -> Acc
    where
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        for item in self.items {
            if cancelled() {
                return acc;
            }
            acc = fold_op(acc, item);
        }
        acc
    }

    fn fold_chunks_parallel<Acc, Id, F, C>(
        mut self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &F,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        if self.items.is_empty() {
            return vec![identity()];
        }
        let chunk_len = self.items.len().div_ceil(num_chunks.max(1)).max(1);
        let mut parts = Vec::with_capacity(num_chunks);
        while !self.items.is_empty() {
            let take = self.items.len().min(chunk_len);
            parts.push(self.items.drain(..take).collect::<Vec<T>>());
        }
        execute_chunk_slots(rt, parts, |sub| {
            let mut acc = identity();
            for item in sub {
                if cancelled() {
                    break;
                }
                acc = fold_op(acc, item);
            }
            acc
        })
    }
}

impl<T: Send> IntoParallelIterator for Vec<T> {
    type Iter = VecIntoParIter<T>;
    type Item = T;

    fn into_par_iter(self) -> Self::Iter {
        VecIntoParIter { items: self }
    }
}

/// Parallel iterator over fixed-size immutable slice chunks.
#[derive(Debug)]
pub struct ParChunks<'a, T: Sync> {
    slice: &'a [T],
    chunk_size: usize,
}

impl<'a, T: Sync + 'a> ParallelIterator for ParChunks<'a, T> {
    type Item = &'a [T];

    fn cost_hint(&self) -> usize {
        self.slice.len()
    }

    fn fold_inline<Acc, F, C>(self, mut acc: Acc, fold_op: &F, cancelled: &C) -> Acc
    where
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        for chunk in self.slice.chunks(self.chunk_size) {
            if cancelled() {
                return acc;
            }
            acc = fold_op(acc, chunk);
        }
        acc
    }

    fn fold_chunks_parallel<Acc, Id, F, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &F,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let total_user_chunks = self.slice.len().div_ceil(self.chunk_size);
        if total_user_chunks == 0 {
            return vec![identity()];
        }
        let user_chunks_per_group = total_user_chunks.div_ceil(num_chunks.max(1)).max(1);
        let group_elems = user_chunks_per_group.saturating_mul(self.chunk_size);
        let csize = self.chunk_size;
        let parts: Vec<&'a [T]> = self.slice.chunks(group_elems).collect();
        execute_chunk_slots(rt, parts, |group| {
            let mut acc = identity();
            for chunk in group.chunks(csize) {
                if cancelled() {
                    break;
                }
                acc = fold_op(acc, chunk);
            }
            acc
        })
    }
}

/// Parallel iterator over fixed-size mutable slice chunks.
#[derive(Debug)]
pub struct ParChunksMut<'a, T: Send> {
    slice: &'a mut [T],
    chunk_size: usize,
}

impl<'a, T: Send + 'a> ParallelIterator for ParChunksMut<'a, T> {
    type Item = &'a mut [T];

    fn cost_hint(&self) -> usize {
        self.slice.len()
    }

    fn fold_inline<Acc, F, C>(self, mut acc: Acc, fold_op: &F, cancelled: &C) -> Acc
    where
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        for chunk in self.slice.chunks_mut(self.chunk_size) {
            if cancelled() {
                return acc;
            }
            acc = fold_op(acc, chunk);
        }
        acc
    }

    fn fold_chunks_parallel<Acc, Id, F, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &F,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let total_user_chunks = self.slice.len().div_ceil(self.chunk_size);
        if total_user_chunks == 0 {
            return vec![identity()];
        }
        let user_chunks_per_group = total_user_chunks.div_ceil(num_chunks.max(1)).max(1);
        let group_elems = user_chunks_per_group.saturating_mul(self.chunk_size);
        let csize = self.chunk_size;
        let parts: Vec<&'a mut [T]> = self.slice.chunks_mut(group_elems).collect();
        execute_chunk_slots(rt, parts, |group| {
            let mut acc = identity();
            for chunk in group.chunks_mut(csize) {
                if cancelled() {
                    break;
                }
                acc = fold_op(acc, chunk);
            }
            acc
        })
    }
}

/// Zero-allocation parallel `map` combinator (borrows `map_op` on stack across workers).
#[derive(Debug)]
pub struct Map<I, F> {
    base: I,
    map_op: F,
}

impl<I, F, R> ParallelIterator for Map<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> R + Sync + Send,
    R: Send,
{
    type Item = R;

    fn cost_hint(&self) -> usize {
        self.base.cost_hint()
    }

    fn fold_inline<Acc, FO, C>(self, init: Acc, fold_op: &FO, cancelled: &C) -> Acc
    where
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let map_op = &self.map_op;
        self.base
            .fold_inline(init, &|acc, item| fold_op(acc, map_op(item)), cancelled)
    }

    fn fold_chunks_parallel<Acc, Id, FO, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &FO,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let map_op = &self.map_op;
        self.base.fold_chunks_parallel(
            rt,
            num_chunks,
            identity,
            &|acc, item| fold_op(acc, map_op(item)),
            cancelled,
        )
    }
}

/// Zero-allocation parallel `filter` combinator.
#[derive(Debug)]
pub struct Filter<I, P> {
    base: I,
    filter_op: P,
}

impl<I, P> ParallelIterator for Filter<I, P>
where
    I: ParallelIterator,
    P: Fn(&I::Item) -> bool + Sync + Send,
{
    type Item = I::Item;

    fn cost_hint(&self) -> usize {
        self.base.cost_hint()
    }

    fn fold_inline<Acc, FO, C>(self, init: Acc, fold_op: &FO, cancelled: &C) -> Acc
    where
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let pred = &self.filter_op;
        self.base.fold_inline(
            init,
            &|acc, item| if pred(&item) { fold_op(acc, item) } else { acc },
            cancelled,
        )
    }

    fn fold_chunks_parallel<Acc, Id, FO, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &FO,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let pred = &self.filter_op;
        self.base.fold_chunks_parallel(
            rt,
            num_chunks,
            identity,
            &|acc, item| if pred(&item) { fold_op(acc, item) } else { acc },
            cancelled,
        )
    }
}

/// Parallel `.copied()` combinator.
#[derive(Debug)]
pub struct Copied<I> {
    base: I,
}

impl<F: simd::SimdFloat> Copied<SliceParIter<'_, F>> {
    /// Direct 4-way multi-accumulator SIMD sum specialization for `.par_iter().copied().sum()`.
    #[inline]
    pub fn sum<S: SimdSliceSum<F>>(self) -> S {
        S::sum_contiguous(self.base.slice)
    }
}

impl<'a, I, T> ParallelIterator for Copied<I>
where
    I: ParallelIterator<Item = &'a T>,
    T: 'a + Copy + Send + Sync,
{
    type Item = T;

    fn cost_hint(&self) -> usize {
        self.base.cost_hint()
    }

    fn fold_inline<Acc, FO, C>(self, init: Acc, fold_op: &FO, cancelled: &C) -> Acc
    where
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        self.base
            .fold_inline(init, &|acc, &item| fold_op(acc, item), cancelled)
    }

    fn fold_chunks_parallel<Acc, Id, FO, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &FO,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        self.base.fold_chunks_parallel(
            rt,
            num_chunks,
            identity,
            &|acc, &item| fold_op(acc, item),
            cancelled,
        )
    }
}

/// Parallel `.cloned()` combinator.
#[derive(Debug)]
pub struct Cloned<I> {
    base: I,
}

impl<'a, I, T> ParallelIterator for Cloned<I>
where
    I: ParallelIterator<Item = &'a T>,
    T: 'a + Clone + Send + Sync,
{
    type Item = T;

    fn cost_hint(&self) -> usize {
        self.base.cost_hint()
    }

    fn fold_inline<Acc, FO, C>(self, init: Acc, fold_op: &FO, cancelled: &C) -> Acc
    where
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        self.base
            .fold_inline(init, &|acc, item| fold_op(acc, item.clone()), cancelled)
    }

    fn fold_chunks_parallel<Acc, Id, FO, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &FO,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        self.base.fold_chunks_parallel(
            rt,
            num_chunks,
            identity,
            &|acc, item| fold_op(acc, item.clone()),
            cancelled,
        )
    }
}

/// Zero-allocation parallel per-chunk `fold` combinator matching `rayon::iter::Fold`.
#[derive(Debug)]
pub struct Fold<I, Id, F> {
    base: I,
    identity: Id,
    fold_op: F,
}

impl<I, Acc, Id, F> ParallelIterator for Fold<I, Id, F>
where
    I: ParallelIterator,
    Acc: Send,
    Id: Fn() -> Acc + Sync + Send,
    F: Fn(Acc, I::Item) -> Acc + Sync + Send,
{
    type Item = Acc;

    fn cost_hint(&self) -> usize {
        self.base.cost_hint()
    }

    fn fold_inline<OutAcc, FO, C>(self, init: OutAcc, fold_op: &FO, cancelled: &C) -> OutAcc
    where
        FO: Fn(OutAcc, Self::Item) -> OutAcc + Sync,
        C: Fn() -> bool + Sync,
    {
        if cancelled() {
            return init;
        }
        let chunk_acc = self
            .base
            .fold_inline((self.identity)(), &self.fold_op, cancelled);
        fold_op(init, chunk_acc)
    }

    fn fold_chunks_parallel<OutAcc, OutId, FO, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        out_identity: &OutId,
        out_fold: &FO,
        cancelled: &C,
    ) -> Vec<OutAcc>
    where
        OutAcc: Send,
        OutId: Fn() -> OutAcc + Sync,
        FO: Fn(OutAcc, Self::Item) -> OutAcc + Sync,
        C: Fn() -> bool + Sync,
    {
        let partials = self.base.fold_chunks_parallel(
            rt,
            num_chunks,
            &self.identity,
            &self.fold_op,
            cancelled,
        );
        partials
            .into_iter()
            .map(|chunk_acc| {
                let mut out = out_identity();
                if !cancelled() {
                    out = out_fold(out, chunk_acc);
                }
                out
            })
            .collect()
    }
}

/// Zero-allocation parallel crash-isolated kernel combinator producing `unipar::Result<K::Output>`.
#[derive(Debug)]
pub struct MapIsolated<'a, I, K> {
    base: I,
    ctx: &'a ShmContext<'a>,
    kernel: K,
}

impl<'a, I, K> ParallelIterator for MapIsolated<'a, I, K>
where
    I: ParallelIterator,
    K: IsolatedKernel<Input = I::Item>,
{
    type Item = crate::Result<K::Output>;

    fn cost_hint(&self) -> usize {
        self.base.cost_hint()
    }

    fn fold_inline<Acc, FO, C>(self, init: Acc, fold_op: &FO, cancelled: &C) -> Acc
    where
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let kernel = &self.kernel;
        let ctx = self.ctx;
        self.base.fold_inline(
            init,
            &|acc, item| fold_op(acc, kernel.execute(ctx, item)),
            cancelled,
        )
    }

    fn fold_chunks_parallel<Acc, Id, FO, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &FO,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        FO: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let kernel = &self.kernel;
        let ctx = self.ctx;
        self.base.fold_chunks_parallel(
            rt,
            num_chunks,
            identity,
            &|acc, item| fold_op(acc, kernel.execute(ctx, item)),
            cancelled,
        )
    }
}

/// Parallel iterator over `core::ops::Range<usize>` matching `(0..n).into_par_iter()`.
#[derive(Debug, Clone)]
pub struct RangeParIter {
    range: core::ops::Range<usize>,
}

impl ParallelIterator for RangeParIter {
    type Item = usize;

    fn cost_hint(&self) -> usize {
        self.range.len()
    }

    fn fold_inline<Acc, F, C>(self, mut acc: Acc, fold_op: &F, cancelled: &C) -> Acc
    where
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        for idx in self.range {
            if cancelled() {
                return acc;
            }
            acc = fold_op(acc, idx);
        }
        acc
    }

    fn fold_chunks_parallel<Acc, Id, F, C>(
        self,
        rt: &UnifiedRuntime,
        num_chunks: usize,
        identity: &Id,
        fold_op: &F,
        cancelled: &C,
    ) -> Vec<Acc>
    where
        Acc: Send,
        Id: Fn() -> Acc + Sync,
        F: Fn(Acc, Self::Item) -> Acc + Sync,
        C: Fn() -> bool + Sync,
    {
        let total = self.range.len();
        if total == 0 {
            return vec![identity()];
        }
        let chunk_len = total.div_ceil(num_chunks.max(1)).max(1);
        let actual_chunks = total.div_ceil(chunk_len);
        let start = self.range.start;
        let end = self.range.end;
        let outputs: Vec<Mutex<Option<Acc>>> =
            (0..actual_chunks).map(|_| Mutex::new(None)).collect();

        rt.parallel_for_chunks(actual_chunks, |cidx| {
            let lo = start + cidx * chunk_len;
            let hi = (lo + chunk_len).min(end);
            let mut acc = identity();
            for i in lo..hi {
                if cancelled() {
                    break;
                }
                acc = fold_op(acc, i);
            }
            *outputs[cidx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(acc);
        });

        outputs
            .into_iter()
            .map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .expect("every parallel range chunk must complete")
            })
            .collect()
    }
}

impl IndexedParallelIterator for RangeParIter {
    fn len(&self) -> usize {
        self.range.len()
    }
}

impl IntoParallelIterator for core::ops::Range<usize> {
    type Iter = RangeParIter;
    type Item = usize;

    fn into_par_iter(self) -> Self::Iter {
        RangeParIter { range: self }
    }
}
