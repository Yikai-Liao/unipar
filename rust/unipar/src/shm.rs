// SPDX-License-Identifier: MIT
//! Process-address-independent shared-memory buffers and crash-isolated kernel contracts.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::{Error, FaultKind, Result};

/// Deterministic 64-bit FNV-1a hash used to register ASLR-independent kernel symbol IDs.
#[must_use]
pub const fn fnv1a_64(symbol: &str) -> u64 {
    let bytes = symbol.as_bytes();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

/// Marker trait for process-address-independent, padding-free shared-memory value types.
///
/// # Safety
///
/// Implementing types must:
/// 1. Have a deterministic layout (`#[repr(C)]` or `#[repr(transparent)]`) with **zero**
///    implicit uninitialized padding bytes.
/// 2. Contain no pointers, references, descriptors, or heap handles.
/// 3. Admit **every possible bit pattern** without causing undefined behavior if an
///    untrusted or crashing worker writes arbitrary bytes into shared memory.
pub unsafe trait ShmPod: Copy + Send + Sync + 'static {}

macro_rules! impl_primitive_shm_pod {
    ($($t:ty),* $(,)?) => {
        $(
            // SAFETY: Fixed-width numeric primitives have zero padding, no pointers,
            // and every bit pattern represents a valid value.
            unsafe impl ShmPod for $t {}
        )*
    };
}

impl_primitive_shm_pod!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64
);

// SAFETY: Fixed-length arrays of `ShmPod` elements add zero padding between elements
// because `size_of::<T>()` is always a multiple of `align_of::<T>()`.
unsafe impl<T: ShmPod, const N: usize> ShmPod for [T; N] {}

/// Safely implements [`ShmPod`] for a `#[repr(C)]` struct after statically verifying:
/// 1. Exhaustive field destructuring (omitting or misnaming any field fails compilation).
/// 2. Every field's true type matches `$field_ty` and implements `ShmPod`.
/// 3. `size_of::<Struct>()` equals the exact sum of its field sizes (zero implicit padding).
#[macro_export]
macro_rules! impl_shm_pod {
    (struct $ty:path { $($field_name:ident : $field_ty:ty),+ $(,)? }) => {
        const _: () = {
            fn assert_field_pod<T: $crate::ShmPod>(_val: &T) {}
            fn verify_exhaustive(specimen: &$ty) {
                let $ty { $($field_name),+ } = specimen;
                $(
                    let typed_ref: &$field_ty = $field_name;
                    assert_field_pod::<$field_ty>(typed_ref);
                )+
            }
            let _ = verify_exhaustive;
            assert!(
                core::mem::size_of::<$ty>() == (0usize $( + core::mem::size_of::<$field_ty>() )+),
                "ShmPod struct contains implicit padding bytes; add explicit padding fields"
            );
        };
        // SAFETY: Exhaustive pattern destructuring verified every field of `$ty` implements
        // `ShmPod`, and the compile-time size assertion proved zero uninitialized padding.
        unsafe impl $crate::ShmPod for $ty {}
    };
}

/// Process-address-independent descriptor referencing a sub-slice inside a [`ShmBuffer`].
///
/// Cannot be dereferenced without a live [`ShmContext`] matching `region_id`, preventing
/// dangling slices and cross-pool offset forgery.
#[repr(C)]
#[derive(Debug)]
pub struct ShmSlice<T> {
    region_id: u64,
    offset: u64,
    len: u64,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for ShmSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ShmSlice<T> {}

impl<T> PartialEq for ShmSlice<T> {
    fn eq(&self, other: &Self) -> bool {
        self.region_id == other.region_id && self.offset == other.offset && self.len == other.len
    }
}

impl<T> Eq for ShmSlice<T> {}

// SAFETY: `ShmSlice<T>` consists of three contiguous `u64` fields (24 bytes, zero padding,
// zero pointers, all bit patterns valid; mismatches fail bounds/ID checks in `ShmContext`).
unsafe impl<T: ShmPod> ShmPod for ShmSlice<T> {}

impl<T> ShmSlice<T> {
    /// Number of elements addressed by this slice descriptor.
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Returns `true` if `len == 0`.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Identifier of the owning shared-memory region.
    #[must_use]
    pub const fn region_id(self) -> u64 {
        self.region_id
    }
}

/// Read-only view over a mapped shared-memory region passed into isolated kernels.
///
/// Binds the lifetime of resolved `&'a [T]` slices strictly to `'a`, ensuring slices
/// cannot outlive the mapped region or coexist with mutable parent writes.
#[derive(Debug, Clone, Copy)]
pub struct ShmContext<'a> {
    region_id: u64,
    bytes: &'a [u8],
}

impl<'a> ShmContext<'a> {
    /// Resolves `span` into a bounds- and alignment-checked read-only slice `&'a [T]`.
    pub fn slice<T: ShmPod>(&self, span: ShmSlice<T>) -> Result<&'a [T]> {
        if span.region_id != self.region_id {
            return Err(Error::new(FaultKind::InvalidArgument));
        }
        let elem_size = core::mem::size_of::<T>();
        if elem_size == 0 {
            return Ok(&[]);
        }
        let byte_offset = (span.offset as usize)
            .checked_mul(elem_size)
            .ok_or_else(|| Error::new(FaultKind::InvalidArgument))?;
        let byte_len = (span.len as usize)
            .checked_mul(elem_size)
            .ok_or_else(|| Error::new(FaultKind::InvalidArgument))?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::new(FaultKind::InvalidArgument))?;
        let sub = self
            .bytes
            .get(byte_offset..end)
            .ok_or_else(|| Error::new(FaultKind::InvalidArgument))?;
        if (sub.as_ptr().addr() & (core::mem::align_of::<T>() - 1)) != 0 {
            return Err(Error::new(FaultKind::InvalidArgument));
        }
        // SAFETY: `sub` is bounds-checked within `self.bytes` (lifetime `'a`), aligned to `T`,
        // and `T: ShmPod` guarantees every bit pattern is a valid `T`.
        let typed = unsafe { core::slice::from_raw_parts(sub.as_ptr().cast::<T>(), span.len()) };
        Ok(typed)
    }
}

static NEXT_REGION_ID: AtomicU64 = AtomicU64::new(1);

/// Typed shared-memory buffer producing process-address-independent [`ShmSlice`] handles.
#[derive(Debug)]
pub struct ShmBuffer<T: ShmPod> {
    region_id: u64,
    storage: Box<[T]>,
}

impl<T: ShmPod + Default> ShmBuffer<T> {
    /// Allocates a zero/default-initialized shared-memory buffer of `len` elements.
    pub fn create(len: usize) -> Result<Self> {
        let region_id = NEXT_REGION_ID.fetch_add(1, Ordering::Relaxed);
        let storage = vec![T::default(); len].into_boxed_slice();
        Ok(Self { region_id, storage })
    }
}

impl<T: ShmPod> ShmBuffer<T> {
    /// Unique monotonic identifier of this shared-memory region.
    #[must_use]
    pub const fn region_id(&self) -> u64 {
        self.region_id
    }

    /// Number of elements stored in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// Returns `true` when the buffer has zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    /// Borrows the host view for reading.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.storage
    }

    /// Exclusively borrows the host view for initialization before isolated dispatch.
    ///
    /// Requiring `&mut self` statically prevents any [`ShmContext`] read-only borrow
    /// from existing simultaneously.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.storage
    }

    /// Produces a read-only [`ShmContext`] over this region for isolated execution.
    #[must_use]
    pub fn context(&self) -> ShmContext<'_> {
        let byte_len = self.storage.len().saturating_mul(core::mem::size_of::<T>());
        // SAFETY: `T: ShmPod` has zero uninitialized padding bytes, so viewing initialized
        // `&[T]` as `&[u8]` of `len * size_of::<T>()` is completely well-defined.
        let bytes =
            unsafe { core::slice::from_raw_parts(self.storage.as_ptr().cast::<u8>(), byte_len) };
        ShmContext {
            region_id: self.region_id,
            bytes,
        }
    }

    /// Creates a checked [`ShmSlice`] handle covering `range`.
    pub fn span(&self, offset: usize, len: usize) -> Result<ShmSlice<T>> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::new(FaultKind::InvalidArgument))?;
        if end > self.storage.len() {
            return Err(Error::new(FaultKind::InvalidArgument));
        }
        Ok(ShmSlice {
            region_id: self.region_id,
            offset: offset as u64,
            len: len as u64,
            _marker: PhantomData,
        })
    }

    /// Splits the region into contiguous `chunk_size` [`ShmSlice`] descriptors.
    pub fn chunks_span(&self, chunk_size: usize) -> impl Iterator<Item = ShmSlice<T>> + use<T> {
        assert!(chunk_size > 0, "chunk_size must be non-zero");
        let total = self.storage.len();
        let region_id = self.region_id;
        (0..total).step_by(chunk_size).map(move |start| {
            let take = (total - start).min(chunk_size);
            ShmSlice {
                region_id,
                offset: start as u64,
                len: take as u64,
                _marker: PhantomData,
            }
        })
    }
}

/// Crash-isolated kernel contract identified by a deterministic 64-bit symbol hash.
pub trait IsolatedKernel: Send + Sync + 'static {
    /// Process-address-independent input payload.
    type Input: ShmPod;
    /// Process-address-independent output payload.
    type Output: ShmPod;

    /// Deterministic 64-bit symbol identifier (invariant across ASLR child respawns).
    fn symbol_id(&self) -> u64;

    /// Executes the kernel against read-only `ctx` and `input`.
    fn execute(&self, ctx: &ShmContext<'_>, input: Self::Input) -> Result<Self::Output>;
}

/// Optional worker entry hook for host environments without pre-main `.init_array` support
/// (such as Windows `cdylib` plugins). Returns `None` in normal parent execution.
#[must_use]
pub fn worker_try_init() -> Option<i32> {
    if std::env::var_os("__UNIPAR_ISOLATED_FD").is_some() {
        Some(0)
    } else {
        None
    }
}
