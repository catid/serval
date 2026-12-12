// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

//! Safe, idiomatic, zero-dependency Rust bindings for **Serval** (`cheetah-rateless`).
//!
//! Serval provides two exact-MDS / causal erasure coding modes over a 32-dimensional
//! Artin–Schreier tower (`GF(2^8) ⊂ GF(2^16) ⊂ GF(2^32)`):
//!
//! - **Mode 1 — Horizon-Free Block Fountain** ([`FountainEncoder`], [`FountainDecoder`]):
//!   exact-`K` (`0.000%` reception overhead) rateless fountain coding out to `2^32`
//!   coordinates with lazy `Tier8 -> Tier16 -> Tier32` escalation.
//! - **Mode 2 — Zero-Delay Causal Sliding-Window FEC** ([`StreamEncoder`], [`StreamDecoder`]):
//!   causal streaming erasure coding over a sliding window `W in [16, 16384]` with
//!   poll-based recovery FIFO ([`StreamDecoder::pop_recovered`], [`StreamDecoder::drain_recovered`]).
//!
//! # Concurrency & Thread-Count Independence
//! - Stateful codec handles ([`FountainEncoder`], [`FountainDecoder`], [`StreamEncoder`],
//!   [`StreamDecoder`]) implement [`Send`] and are intentionally **`!Sync`**: move handles freely
//!   between threads, but do not share a mutable handle concurrently without external
//!   synchronization.
//! - [`ThreadPool`], finalized [`SharedFountainEncoder`], borrowed [`FountainRandomRepairIndex`],
//!   and immutable [`FountainDecodePlan`] implement both [`Send`] and [`Sync`]: share one
//!   [`ThreadPool`] across independent handles or concurrent stateless / `const` calls, share a
//!   [`SharedFountainEncoder`] or [`FountainRandomRepairIndex`] lock-free across reader threads,
//!   and reuse a single [`FountainDecodePlan`] concurrently across multiple stripes and packet
//!   sizes.
//! - Stateless borrowed zero-copy Mode 1 decoding ([`FountainDecoder::decode_block_stateless`],
//!   [`FountainDecoder::decode_block_stateless_into`], [`FountainDecoder::decode_block_stateless_flat_into`])
//!   holds no shared decoder state and executes freely in parallel across threads.
//! - Encoder and decoder thread counts (`num_threads` in [`FountainConfig`] / [`StreamConfig`],
//!   or an attached [`ThreadPool`]) are strictly local and independent (`T_enc != T_dec`): wire
//!   packets are bit-identical regardless of thread count.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_debug_implementations)]
#![warn(missing_docs)]

mod error;
mod fountain;
mod stream;
mod sys;

use std::ffi::{c_void, CStr};
use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::OnceLock;

pub use crate::error::{Result, ServalError};
pub use crate::fountain::{
    FountainCachePolicy, FountainConfig, FountainDecodePlan, FountainDecodeRegime,
    FountainDecodeStats, FountainDecoder, FountainEncoder, FountainPacketHeader,
    FountainRandomRepairIndex, RandomRepairIndexMode, SharedFountainEncoder,
    FOUNTAIN_AUTO_THRESHOLD, FOUNTAIN_HEADER_COMPACT_MAX_BYTES, FOUNTAIN_HEADER_COMPACT_MIN_BYTES,
    FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES, FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES,
    FOUNTAIN_HEADER_SESSION_ID4_BYTES, FOUNTAIN_MAX_K, MAX_THREADS,
};
pub use crate::stream::{
    stream_repair_wire_bytes, RecoveredIter, RecoveredPacket, RepairHeader, StreamChunkSchedule,
    StreamCompactFrame, StreamConfig, StreamDecoder, StreamDecoderStats, StreamEncoder,
    StreamFrame, StreamParityField, StreamRelativeFrame, StreamShortFrame,
    STREAM_FRAME_COMPACT_MAX_BYTES, STREAM_FRAME_COMPACT_MIN_BYTES,
    STREAM_FRAME_RELATIVE_FULL_GF16_BYTES, STREAM_FRAME_RELATIVE_FULL_GF32_BYTES,
    STREAM_FRAME_RELATIVE_MAX_BYTES, STREAM_FRAME_RELATIVE_MAX_SPAN,
    STREAM_FRAME_RELATIVE_MIN_BYTES, STREAM_FRAME_RELATIVE_SOURCE_BYTES,
    STREAM_FRAME_RELATIVE_TINY_GF16_BYTES, STREAM_FRAME_SHORT_MAX_BYTES,
    STREAM_FRAME_SHORT_MAX_WINDOW, STREAM_FRAME_SHORT_MIN_BYTES,
    STREAM_FRAME_SHORT_MIN_REPAIR_BYTES, STREAM_HEADER_COMPACT_MAX_BYTES,
    STREAM_HEADER_COMPACT_MIN_BYTES, STREAM_HEADER_RELATIVE_GF16_BYTES,
    STREAM_HEADER_RELATIVE_GF32_BYTES, STREAM_HEADER_RELATIVE_MAX_SPAN, STREAM_MAX_ACTIVE_REPAIRS,
    STREAM_MAX_CHUNK_SIZE, STREAM_MAX_WINDOW, STREAM_MIN_CHUNK_SIZE, STREAM_MIN_WINDOW,
    STREAM_REPAIR_FLAG_GF32,
};

/// C ABI version expected by this crate (`1`).
pub const EXPECTED_C_ABI_VERSION: u32 = sys::SERVAL_C_ABI_VERSION;

static ABI_CHECK: OnceLock<Result<()>> = OnceLock::new();

#[inline]
pub(crate) const fn check_abi_version_raw(found: u32) -> Result<()> {
    if found == sys::SERVAL_C_ABI_VERSION {
        Ok(())
    } else {
        Err(ServalError::AbiVersionMismatch {
            expected: sys::SERVAL_C_ABI_VERSION,
            found,
        })
    }
}

pub(crate) fn try_vec_with_capacity<T>(len: usize) -> Result<Vec<T>> {
    let elem = std::mem::size_of::<T>();
    if elem != 0 && len > (isize::MAX as usize) / elem {
        return Err(ServalError::InvalidSize);
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| ServalError::OutOfMemory)?;
    Ok(v)
}

/// Owned byte buffer with capacity for exactly `len` bytes and **length 0** (no zero fill).
///
/// Callers hand `spare_capacity_mut().as_mut_ptr().cast::<u8>()` to native code and call
/// `set_len(written)` only after a successful status with `written <= len`, so uninitialized
/// bytes are never exposed and no `&mut [u8]` is ever formed over uninitialized memory.
pub(crate) fn try_vec_uninit(len: usize) -> Result<Vec<u8>> {
    try_vec_with_capacity::<u8>(len)
}

/// Clears `v` and ensures capacity for `n` elements, reusing the existing allocation (zero heap
/// allocations once warmed up).
pub(crate) fn reserve_scratch<T>(v: &mut Vec<T>, n: usize) -> Result<()> {
    v.clear();
    let elem = std::mem::size_of::<T>();
    if elem != 0 && n > (isize::MAX as usize) / elem {
        return Err(ServalError::InvalidSize);
    }
    if v.capacity() < n {
        v.try_reserve_exact(n)
            .map_err(|_| ServalError::OutOfMemory)?;
    }
    Ok(())
}

/// Reusable per-handle FFI pointer / length tables for batches above the on-stack fast path.
///
/// Owned by a `!Sync` handle and only touched through `&mut self`, so it is never shared. Every
/// user clears it after its native call, so no stale pointer is retained or dereferenced; only the
/// allocations are kept, giving zero Rust heap allocations for large scatter batches in steady
/// state. (The handles' manual `Send` impls cover these raw-pointer fields: the pointers are only
/// meaningful during a single synchronous call on the owning thread.)
#[derive(Default)]
pub(crate) struct FfiScratch {
    pub(crate) ptrs: Vec<*mut u8>,
    pub(crate) ptrs2: Vec<*mut u8>,
    pub(crate) lens: Vec<usize>,
}

impl FfiScratch {
    pub(crate) fn clear(&mut self) {
        self.ptrs.clear();
        self.ptrs2.clear();
        self.lens.clear();
    }
}

/// Panic-safe guard ensuring `FfiScratch` is always cleared even if user `AsRef::as_ref()` unwinds.
pub(crate) struct ClearScratchGuard<'a>(pub(crate) &'a mut FfiScratch);

impl Drop for ClearScratchGuard<'_> {
    fn drop(&mut self) {
        self.0.clear();
    }
}

/// Panic-safe guard ensuring a reusable staging `Vec` is cleared on exit or unwind.
pub(crate) struct ClearVecGuard<'a, T>(pub(crate) &'a mut Vec<T>);

impl<T> Drop for ClearVecGuard<'_, T> {
    fn drop(&mut self) {
        self.0.clear();
    }
}

/// Unpacks an optional caller-supplied scratch buffer for dual-mode C ABI calls.
///
/// - `None` -> `(NULL, 0)` (native library auto-allocates call-scoped scratch).
/// - `Some(buf)` -> `(buf.as_mut_ptr().cast(), buf.len())`, reading `len()` before `as_mut_ptr()`
///   for Stacked Borrows soundness. An empty `Some(&mut [])` passes a non-null dangling pointer
///   with length `0`, so native code rejects non-zero work with `WorkspaceTooSmall` rather than
///   silently falling back to heap allocation.
#[inline]
pub(crate) fn unpack_scratch(scratch: Option<&mut [u8]>) -> (*mut c_void, usize) {
    match scratch {
        Some(buf) => {
            let len = buf.len();
            (buf.as_mut_ptr().cast::<c_void>(), len)
        }
        None => (ptr::null_mut(), 0),
    }
}

/// Reusable, intrusively reference-counted shared worker pool (`Send + Sync`).
///
/// A single `ThreadPool` may be shared concurrently across independent codec handles (attached
/// via `*_with_pool` constructors) and across concurrent `const` / stateless calls. It follows
/// the native non-queuing single-dispatcher contract: one active dispatch owns the worker
/// threads while any overlapping concurrent dispatch executes inline on its calling thread with
/// zero lock contention.
///
/// Attached codec handles retain an internal atomic reference inside `libserval`, so dropping
/// a `ThreadPool` while attached handles are still alive is completely memory-safe.
pub struct ThreadPool {
    raw: NonNull<sys::serval_thread_pool_t>,
}

// SAFETY: `serval_thread_pool_t` is intrusively atomically reference-counted and has zero
// per-handle TLS; transferring ownership across threads and releasing on another thread is sound.
unsafe impl Send for ThreadPool {}

// SAFETY: Per `serval_c.h`, `serval_thread_pool_t` is explicitly Sync across concurrent handles
// and concurrent `const` / stateless operations. Every borrowed FFI call keeps `&self` live for
// its synchronous duration, and `Drop` takes `&mut self` so `serval_thread_pool_destroy` can
// never race with any `&self` call.
unsafe impl Sync for ThreadPool {}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `serval_thread_pool_create`, is owned by `self`,
        // and `Drop` runs at most once after all `&self` borrows end. Attached handles hold
        // their own intrusive atomic reference inside native code.
        let _ = unsafe { sys::serval_thread_pool_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl ThreadPool {
    /// Creates a reusable shared thread pool with `num_threads` execution slots
    /// (`1` caller slot + `num_threads - 1` background worker threads).
    ///
    /// - `0` or `1` creates a valid 1-thread zero-worker pool (`num_threads() == 1`).
    /// - `2..=MAX_THREADS` (`128`) spawns `num_threads - 1` worker threads.
    /// - Values `> MAX_THREADS` return [`ServalError::InvalidArgument`].
    pub fn new(num_threads: u32) -> Result<Self> {
        check_abi()?;
        let mut out_ptr: *mut sys::serval_thread_pool_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `out_ptr` is valid aligned stack storage.
        let st = unsafe { sys::serval_thread_pool_create(num_threads, &mut out_ptr) };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self { raw })
    }

    /// Returns the effective thread count of this pool in `[1, MAX_THREADS]`.
    pub fn num_threads(&self) -> u32 {
        // SAFETY: `self.raw` is a live `Sync` pool handle.
        unsafe { sys::serval_thread_pool_num_threads(self.raw.as_ptr()) }
    }

    #[inline]
    pub(crate) fn as_raw(&self) -> *mut sys::serval_thread_pool_t {
        self.raw.as_ptr()
    }
}

/// Returns the numeric C ABI version reported directly by the linked `libserval` library.
///
/// This bootstrap query is always callable without triggering an ABI mismatch error.
pub fn abi_version() -> u32 {
    // SAFETY: `serval_abi_version()` is the permanent v1 bootstrap symbol taking no arguments.
    unsafe { sys::serval_abi_version() }
}

/// Verifies once (cached in a `OnceLock`) that the linked `libserval` matches
/// [`EXPECTED_C_ABI_VERSION`].
///
/// Automatically invoked before every ABI-dependent free function and handle constructor.
pub fn check_abi() -> Result<()> {
    *ABI_CHECK.get_or_init(|| check_abi_version_raw(bootstrap_abi_version_for_gate()))
}

/// Version reported to the production ABI gate.
///
/// Normally the raw `serval_abi_version()` bootstrap symbol (no recursive `OnceLock` call). A
/// test-only `rustc --cfg serval_abi_mismatch_test` build (never a Cargo feature, so
/// `--all-features` and feature unification are unaffected) injects a mismatching version here,
/// so the isolated `tests/abi_mismatch.rs` process exercises the real `check_abi()` initializer
/// and cache (fail-closed: it can only ever make the gate reject).
#[inline]
#[allow(unknown_lints, unexpected_cfgs)]
fn bootstrap_abi_version_for_gate() -> u32 {
    #[cfg(serval_abi_mismatch_test)]
    {
        sys::SERVAL_C_ABI_VERSION ^ 0xDEAD_0000
    }
    #[cfg(not(serval_abi_mismatch_test))]
    {
        // SAFETY: `serval_abi_version()` is the permanent v1 bootstrap symbol taking no arguments.
        unsafe { sys::serval_abi_version() }
    }
}

/// Converts a static immutable NUL-terminated C string pointer into `&'static str`.
///
/// # Safety
/// If `ptr` is non-null, it MUST point to a valid, NUL-terminated, immutable C string
/// that remains valid for the `'static` lifetime of the loaded library.
unsafe fn c_static_str(ptr: *const std::ffi::c_char) -> Result<&'static str> {
    if ptr.is_null() {
        return Err(ServalError::InternalError);
    }
    // SAFETY: Caller guarantees `ptr` points to a valid `'static` NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| ServalError::InternalError)
}

/// Artin–Schreier field escalation tier for Mode 1 fountain packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// `GF(2^8)` (coordinates `< 256`, 1 byte plane).
    Tier8 = 1,
    /// `GF(2^16)` (coordinates `< 65,536`, 2 byte planes).
    Tier16 = 2,
    /// `GF(2^32)` (coordinates up to `2^32 - 1`, 4 byte planes).
    Tier32 = 3,
}

impl Tier {
    pub(crate) const fn from_raw(raw: sys::serval_tier_t) -> Option<Self> {
        match raw {
            sys::SERVAL_TIER_8 => Some(Self::Tier8),
            sys::SERVAL_TIER_16 => Some(Self::Tier16),
            sys::SERVAL_TIER_32 => Some(Self::Tier32),
            _ => None,
        }
    }

    /// Human-readable static tier name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Tier8 => "Tier8(GF256)",
            Self::Tier16 => "Tier16(GF65536)",
            Self::Tier32 => "Tier32(GF2^32)",
        }
    }
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Runtime SIMD instruction-set architecture dispatch level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IsaLevel {
    /// Portable scalar fallback (always supported).
    Scalar,
    /// ARM64 NEON / ASIMD.
    Neon,
    /// x86-64 SSSE3 + PCLMULQDQ.
    Ssse3,
    /// x86-64 128-bit AVX + PCLMULQDQ.
    Avx128,
    /// x86-64 AVX2 + FMA + BMI1 + BMI2.
    Avx2,
    /// x86-64 AVX2 + GFNI + VPCLMULQDQ.
    Avx2Gfni,
    /// x86-64 AVX-512{F,CD,BW,VL,DQ}.
    Avx512,
    /// x86-64 AVX-512 + GFNI + VPCLMULQDQ.
    Avx512Gfni,
}

impl IsaLevel {
    pub(crate) const fn to_raw(self) -> sys::serval_isa_t {
        match self {
            Self::Scalar => sys::SERVAL_ISA_SCALAR,
            Self::Neon => sys::SERVAL_ISA_NEON,
            Self::Ssse3 => sys::SERVAL_ISA_SSSE3,
            Self::Avx128 => sys::SERVAL_ISA_AVX128,
            Self::Avx2 => sys::SERVAL_ISA_AVX2,
            Self::Avx2Gfni => sys::SERVAL_ISA_AVX2_GFNI,
            Self::Avx512 => sys::SERVAL_ISA_AVX512,
            Self::Avx512Gfni => sys::SERVAL_ISA_AVX512_GFNI,
        }
    }

    pub(crate) const fn from_raw(raw: sys::serval_isa_t) -> Option<Self> {
        match raw {
            sys::SERVAL_ISA_SCALAR => Some(Self::Scalar),
            sys::SERVAL_ISA_NEON => Some(Self::Neon),
            sys::SERVAL_ISA_SSSE3 => Some(Self::Ssse3),
            sys::SERVAL_ISA_AVX128 => Some(Self::Avx128),
            sys::SERVAL_ISA_AVX2 => Some(Self::Avx2),
            sys::SERVAL_ISA_AVX2_GFNI => Some(Self::Avx2Gfni),
            sys::SERVAL_ISA_AVX512 => Some(Self::Avx512),
            sys::SERVAL_ISA_AVX512_GFNI => Some(Self::Avx512Gfni),
            _ => None,
        }
    }

    /// Human-readable static ISA name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "Scalar",
            Self::Neon => "Neon",
            Self::Ssse3 => "Ssse3",
            Self::Avx128 => "Avx128",
            Self::Avx2 => "Avx2",
            Self::Avx2Gfni => "Avx2Gfni",
            Self::Avx512 => "Avx512",
            Self::Avx512Gfni => "Avx512Gfni",
        }
    }
}

impl fmt::Display for IsaLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Returns the Serval library version string (e.g. `"0.1.0"`).
pub fn version() -> Result<&'static str> {
    check_abi()?;
    // SAFETY: ABI v1 verified; `serval_version_string()` returns a static immutable NUL-terminated string.
    unsafe { c_static_str(sys::serval_version_string()) }
}

/// Returns the currently active runtime SIMD ISA level.
pub fn active_isa() -> Result<IsaLevel> {
    check_abi()?;
    // SAFETY: ABI v1 verified; pure read of cached atomic ISA dispatch state.
    let raw = unsafe { sys::serval_active_isa() };
    IsaLevel::from_raw(raw).ok_or(ServalError::InternalError)
}

/// Returns the highest SIMD ISA level supported by the host CPU and OS.
pub fn host_max_isa() -> Result<IsaLevel> {
    check_abi()?;
    // SAFETY: ABI v1 verified; pure read of cached CPUID host capabilities.
    let raw = unsafe { sys::serval_host_max_isa() };
    IsaLevel::from_raw(raw).ok_or(ServalError::InternalError)
}

/// Returns the static display name of the currently active SIMD ISA.
pub fn active_isa_name() -> Result<&'static str> {
    check_abi()?;
    // SAFETY: ABI v1 verified; `serval_active_isa_name()` returns a static immutable NUL-terminated string.
    unsafe { c_static_str(sys::serval_active_isa_name()) }
}

/// Returns the static display name of the highest host-supported SIMD ISA.
pub fn host_max_isa_name() -> Result<&'static str> {
    check_abi()?;
    // SAFETY: ABI v1 verified; `serval_host_max_isa_name()` returns a static immutable NUL-terminated string.
    unsafe { c_static_str(sys::serval_host_max_isa_name()) }
}

/// Returns `true` if the host CPU and OS safely support executing `isa`.
pub fn isa_supported(isa: IsaLevel) -> Result<bool> {
    check_abi()?;
    // SAFETY: ABI v1 verified; `isa.to_raw()` is a valid v1 `serval_isa_t`.
    Ok(unsafe { sys::serval_isa_supported(isa.to_raw()) != 0 })
}

/// Returns `true` if a process-global forced ISA override is currently active.
pub fn has_forced_isa() -> Result<bool> {
    check_abi()?;
    // SAFETY: ABI v1 verified; atomic acquire load of global override flag.
    Ok(unsafe { sys::serval_has_forced_isa() != 0 })
}

/// Forces the process-global active SIMD ISA to `isa` (test/benchmark hook).
///
/// Returns `Err(ServalError::Unsupported)` if the host CPU lacks `isa`.
///
/// # Safety
/// Mutates process-global dispatch state. Callers MUST guarantee process-wide quiescence
/// (no concurrent Serval encode/decode operations on any Rust or native thread) for the
/// duration of the call and while relying on the override.
pub unsafe fn set_forced_isa(isa: IsaLevel) -> Result<()> {
    check_abi()?;
    // SAFETY: Caller upholds process-wide quiescence contract; ABI v1 verified.
    let st = unsafe { sys::serval_set_forced_isa(isa.to_raw()) };
    ServalError::from_status(st)
}

/// Clears any process-global forced SIMD ISA override (test/benchmark hook).
///
/// # Safety
/// Mutates process-global dispatch state. Callers MUST guarantee process-wide quiescence
/// (no concurrent Serval encode/decode operations on any Rust or native thread).
pub unsafe fn clear_forced_isa() -> Result<()> {
    check_abi()?;
    // SAFETY: Caller upholds process-wide quiescence contract; ABI v1 verified.
    unsafe { sys::serval_clear_forced_isa() };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_abi_mismatch_reproduces_error() {
        let cell: OnceLock<Result<()>> = OnceLock::new();
        let first = *cell.get_or_init(|| check_abi_version_raw(99));
        let second = *cell.get_or_init(|| unreachable!("OnceLock must not re-initialize"));
        assert_eq!(
            first,
            Err(ServalError::AbiVersionMismatch {
                expected: EXPECTED_C_ABI_VERSION,
                found: 99,
            })
        );
        assert_eq!(first, second);
        assert_eq!(check_abi_version_raw(EXPECTED_C_ABI_VERSION), Ok(()));
    }

    #[test]
    fn version_constants_match_runtime_version() {
        let expected = format!(
            "{}.{}.{}",
            sys::SERVAL_VERSION_MAJOR,
            sys::SERVAL_VERSION_MINOR,
            sys::SERVAL_VERSION_PATCH
        );
        assert_eq!(version().expect("version"), expected);
    }

    #[test]
    fn c_defaults_and_pure_helpers_match_rust_const_fns() {
        check_abi().expect("ABI v1 match");

        // Verify FountainConfig::default() matches serval_fountain_config_default() 1:1
        let mut c_fcfg = sys::serval_fountain_config_t {
            direct_cauchy_max_erasures: 0,
            residual_fastpath_max_erasures: 0,
            dense_block_min_packets: 99,
            sparse_direct_max_count: 99,
            single_emit_cache_rows: 99,
            num_threads: 99,
        };
        // SAFETY: Valid stack pointer for C default initializer.
        unsafe { sys::serval_fountain_config_default(&mut c_fcfg) };
        let r_fcfg_full = FountainConfig::default();
        assert!(!r_fcfg_full.incremental_epoch_rebase);
        let r_fcfg = r_fcfg_full.to_raw();
        assert_eq!(
            c_fcfg.direct_cauchy_max_erasures,
            r_fcfg.direct_cauchy_max_erasures
        );
        assert_eq!(
            c_fcfg.residual_fastpath_max_erasures,
            r_fcfg.residual_fastpath_max_erasures
        );
        assert_eq!(
            c_fcfg.dense_block_min_packets,
            r_fcfg.dense_block_min_packets
        );
        assert_eq!(
            c_fcfg.sparse_direct_max_count,
            r_fcfg.sparse_direct_max_count
        );
        assert_eq!(c_fcfg.single_emit_cache_rows, r_fcfg.single_emit_cache_rows);
        assert_eq!(c_fcfg.num_threads, r_fcfg.num_threads);

        // Cross-check RandomRepairIndexMode names against serval_random_repair_index_mode_name
        for mode in [
            RandomRepairIndexMode::Balanced,
            RandomRepairIndexMode::Fast,
            RandomRepairIndexMode::Compact,
        ] {
            // SAFETY: Pure C helper returning a static NUL-terminated ASCII literal.
            let c_name =
                unsafe { c_static_str(sys::serval_random_repair_index_mode_name(mode.to_raw())) }
                    .expect("valid static mode name");
            assert_eq!(mode.name(), c_name);
            assert_eq!(mode.to_string(), c_name);
        }
        // SAFETY: Pure C helper returning `"Unknown"` on out-of-range enum value.
        let unknown_mode_name =
            unsafe { c_static_str(sys::serval_random_repair_index_mode_name(99)) }
                .expect("valid unknown mode name");
        assert_eq!(unknown_mode_name, "Unknown");

        // Verify StreamConfig::default() matches serval_stream_config_default() 1:1
        let mut c_scfg = sys::serval_stream_config_t {
            packet_bytes: 0,
            window_size: 0,
            parity_field: 99,
            chunk_schedule: 99,
            max_chunk_size: 0,
            key_seed: 99,
            decoder_history_windows: 0,
            decoder_max_active_repairs: 99,
            num_threads: 99,
        };
        // SAFETY: Valid stack pointer for C default initializer.
        unsafe { sys::serval_stream_config_default(&mut c_scfg) };
        let r_scfg = StreamConfig::default().to_raw();
        assert_eq!(c_scfg.packet_bytes, r_scfg.packet_bytes);
        assert_eq!(c_scfg.window_size, r_scfg.window_size);
        assert_eq!(c_scfg.parity_field, r_scfg.parity_field);
        assert_eq!(c_scfg.chunk_schedule, r_scfg.chunk_schedule);
        assert_eq!(c_scfg.max_chunk_size, r_scfg.max_chunk_size);
        assert_eq!(c_scfg.key_seed, r_scfg.key_seed);
        assert_eq!(
            c_scfg.decoder_history_windows,
            r_scfg.decoder_history_windows
        );
        assert_eq!(
            c_scfg.decoder_max_active_repairs,
            r_scfg.decoder_max_active_repairs
        );
        assert_eq!(c_scfg.num_threads, r_scfg.num_threads);

        // Cross-check Rust const math helpers against C exports across edge cases
        let ks = [
            0u32,
            1,
            2,
            3,
            100,
            255,
            256,
            257,
            1024,
            FOUNTAIN_MAX_K,
            FOUNTAIN_MAX_K + 1,
            u32::MAX,
        ];
        for &k in &ks {
            // SAFETY: Pure C helper calls with value arguments.
            unsafe {
                assert_eq!(
                    FountainEncoder::domain_size_for(k),
                    sys::serval_fountain_domain_size(k)
                );
                assert_eq!(
                    FountainEncoder::max_repair_count(k),
                    sys::serval_fountain_max_repair_count(k)
                );
            }
        }

        let ids = [
            0u32,
            1,
            2,
            3,
            254,
            255,
            256,
            65535,
            65536,
            0xFFFF_FFFE,
            u32::MAX,
        ];
        for &k in &[1u32, 3, 100, 256, 257, FOUNTAIN_MAX_K] {
            for &id in &ids {
                // SAFETY: Pure C helper calls with value arguments.
                unsafe {
                    assert_eq!(
                        FountainEncoder::is_source_packet(k, id),
                        sys::serval_fountain_is_source_packet(k, id) != 0
                    );
                    assert_eq!(
                        FountainEncoder::is_valid_packet_id(k, id),
                        sys::serval_fountain_is_valid_packet_id(k, id) != 0
                    );
                    let c_coord = sys::serval_fountain_packet_id_to_coord(k, id);
                    let r_coord = FountainEncoder::packet_id_to_coord(k, id)
                        .map(u64::from)
                        .unwrap_or(sys::SERVAL_FOUNTAIN_INVALID_COORD);
                    assert_eq!(r_coord, c_coord, "k={k}, id={id}");
                    assert_eq!(
                        FountainEncoder::packet_tier(k, id),
                        Tier::from_raw(sys::serval_fountain_packet_tier(k, id)),
                        "tier k={k}, id={id}"
                    );
                    for &s in &[
                        0usize,
                        1,
                        2,
                        3,
                        4,
                        5,
                        1408,
                        1409,
                        usize::MAX - 2,
                        usize::MAX - 1,
                        usize::MAX,
                    ] {
                        assert_eq!(
                            FountainEncoder::packet_wire_bytes(s, k, id),
                            sys::serval_fountain_packet_wire_bytes(s, k, id),
                            "wire s={s}, k={k}, id={id}"
                        );
                    }
                }
            }
        }

        // Cross-check max_repair_wire_bytes & stream_repair_wire_bytes (GF16 & GF32)
        // Note: GF16 max_pad is 1 (`usize::MAX - 2` -> `usize::MAX - 1`, `usize::MAX - 1` -> `usize::MAX - 1`),
        // while GF32 max_pad is 3 (`usize::MAX - 3` -> `usize::MAX - 3`, `> usize::MAX - 3` -> `0`).
        assert_eq!(
            stream_repair_wire_bytes(usize::MAX - 2, StreamParityField::Gf16),
            usize::MAX - 1
        );
        assert_eq!(
            stream_repair_wire_bytes(usize::MAX - 1, StreamParityField::Gf16),
            usize::MAX - 1
        );
        assert_eq!(
            stream_repair_wire_bytes(usize::MAX, StreamParityField::Gf16),
            0
        );
        assert_eq!(
            stream_repair_wire_bytes(usize::MAX - 3, StreamParityField::Gf32),
            usize::MAX - 3
        );
        assert_eq!(
            stream_repair_wire_bytes(usize::MAX - 2, StreamParityField::Gf32),
            0
        );

        for &s in &[
            0usize,
            1,
            2,
            3,
            4,
            5,
            19,
            1408,
            1409,
            usize::MAX - 3,
            usize::MAX - 2,
            usize::MAX - 1,
            usize::MAX,
        ] {
            // SAFETY: Pure C helper calls with value arguments.
            unsafe {
                assert_eq!(
                    FountainEncoder::max_repair_wire_bytes(s),
                    sys::serval_fountain_max_repair_wire_bytes(s)
                );
                assert_eq!(
                    stream_repair_wire_bytes(s, StreamParityField::Gf16),
                    sys::serval_stream_repair_wire_bytes(s, sys::SERVAL_STREAM_PARITY_GF16)
                );
                assert_eq!(
                    stream_repair_wire_bytes(s, StreamParityField::Gf32),
                    sys::serval_stream_repair_wire_bytes(s, sys::SERVAL_STREAM_PARITY_GF32)
                );
            }
        }

        // Cross-check structurally valid FountainPacketHeader serialize & deserialize vs C
        let fh = FountainPacketHeader::new(0x1122_3344, 123, 100, 1409).unwrap();
        let mut r_fh_bytes = [0u8; 16];
        assert_eq!(fh.write_to(&mut r_fh_bytes), Ok(16));
        assert_eq!(FountainPacketHeader::from_slice(&r_fh_bytes), Ok(fh));

        let mut c_fh_bytes = [0u8; 16];
        let c_fh = sys::serval_fountain_packet_header_t {
            block_id: fh.block_id,
            packet_id: fh.packet_id,
            k: fh.k,
            payload_bytes: fh.payload_bytes,
        };
        // SAFETY: Valid disjoint pointers and 16-byte buffer.
        assert_eq!(
            unsafe { sys::serval_fountain_header_serialize(&c_fh, c_fh_bytes.as_mut_ptr(), 16) },
            sys::SERVAL_STATUS_OK
        );
        assert_eq!(r_fh_bytes, c_fh_bytes);
        let mut c_fh_out = sys::serval_fountain_packet_header_t::default();
        // SAFETY: Valid disjoint pointers and 16-byte buffer.
        assert_eq!(
            unsafe {
                sys::serval_fountain_header_deserialize(c_fh_bytes.as_ptr(), 16, &mut c_fh_out)
            },
            sys::SERVAL_STATUS_OK
        );
        assert_eq!(c_fh_out.block_id, fh.block_id);
        assert_eq!(c_fh_out.packet_id, fh.packet_id);
        assert_eq!(c_fh_out.k, fh.k);
        assert_eq!(c_fh_out.payload_bytes, fh.payload_bytes);

        // Cross-check structurally valid RepairHeader serialize & deserialize vs C (distinct high bytes for endianness)
        let rh = RepairHeader {
            win_start: 0x0102_0304_0506_0708,
            win_end_exclusive: 0x0102_0304_0506_0708 + 17,
            repair_seq: 0x2122_2324_2526_2728,
            repair_coord: 0x0080_1234,
            flags: STREAM_REPAIR_FLAG_GF32,
            reserved: 0,
        };
        let mut r_rh_bytes = [0u8; 32];
        assert_eq!(rh.write_to(&mut r_rh_bytes), Ok(32));
        assert_eq!(RepairHeader::from_slice(&r_rh_bytes), Ok(rh));

        let mut c_rh_bytes = [0u8; 32];
        let c_rh = rh.to_raw();
        // SAFETY: Valid disjoint pointers and 32-byte buffer.
        assert_eq!(
            unsafe {
                sys::serval_stream_repair_header_serialize(&c_rh, c_rh_bytes.as_mut_ptr(), 32)
            },
            sys::SERVAL_STATUS_OK
        );
        assert_eq!(r_rh_bytes, c_rh_bytes);
        let mut c_rh_out = sys::serval_stream_repair_header_t::default();
        // SAFETY: Valid disjoint pointers and 32-byte buffer.
        assert_eq!(
            unsafe {
                sys::serval_stream_repair_header_deserialize(c_rh_bytes.as_ptr(), 32, &mut c_rh_out)
            },
            sys::SERVAL_STATUS_OK
        );
        assert_eq!(RepairHeader::from_raw(c_rh_out), rh);

        // Explicit negative structural header rejection tests in Rust
        let bad_rh = RepairHeader {
            win_start: 0x0102_0304_0506_0708,
            win_end_exclusive: 0x1112_1314_1516_1718,
            repair_seq: 0x2122_2324_2526_2728,
            repair_coord: 0x8000_0042,
            flags: STREAM_REPAIR_FLAG_GF32,
            reserved: 0,
        };
        assert_eq!(bad_rh.validate(), Err(ServalError::InvalidArgument));
        assert_eq!(
            bad_rh.write_to(&mut r_rh_bytes),
            Err(ServalError::InvalidArgument)
        );
        assert_eq!(
            RepairHeader::from_slice(&bad_rh.to_le_bytes()),
            Err(ServalError::InvalidArgument)
        );

        // Native C framing helpers must enforce the identical structural validation.
        let c_bad_rh = bad_rh.to_raw();
        let mut c_bad_bytes = [0u8; 32];
        // SAFETY: Valid disjoint pointers and 32-byte buffer.
        assert_eq!(
            unsafe {
                sys::serval_stream_repair_header_serialize(&c_bad_rh, c_bad_bytes.as_mut_ptr(), 32)
            },
            sys::SERVAL_STATUS_INVALID_ARGUMENT
        );
        let bad_wire = bad_rh.to_le_bytes();
        let mut c_bad_out = sys::serval_stream_repair_header_t::default();
        // SAFETY: Valid disjoint pointers and 32-byte buffer.
        assert_eq!(
            unsafe {
                sys::serval_stream_repair_header_deserialize(bad_wire.as_ptr(), 32, &mut c_bad_out)
            },
            sys::SERVAL_STATUS_INVALID_ARGUMENT
        );

        // Single-field structural mutations of a valid header (plus boundary-valid controls):
        // Rust `validate()` and C `serval_stream_repair_header_serialize` must agree exactly.
        const STREAM_SOURCE_DOMAIN_SIZE: u64 = 1 << 15; // 32,768 (stream.hpp kStreamSourceDomainSize)
        const STREAM_MAX_DOMAIN_SIZE: u32 = 1 << 24; // 16,777,216 (types.hpp kMaxDomainSize)
        let src_domain = STREAM_SOURCE_DOMAIN_SIZE;
        let in_window_coord = (rh.win_start & (src_domain - 1)) as u32;
        let mutations: [(fn(&mut RepairHeader), bool); 10] = [
            (|h| h.reserved = 1, false),
            (|h| h.flags = 0x0002, false),
            (|h| h.win_end_exclusive = h.win_start - 1, false),
            (
                |h| h.win_end_exclusive = h.win_start + STREAM_SOURCE_DOMAIN_SIZE,
                false,
            ),
            (
                |h| h.win_end_exclusive = h.win_start + STREAM_SOURCE_DOMAIN_SIZE - 1,
                true,
            ),
            (|h| h.repair_coord = STREAM_MAX_DOMAIN_SIZE, false),
            (|h| h.repair_coord = STREAM_MAX_DOMAIN_SIZE - 1, true),
            (
                |h| {
                    h.flags = 0;
                    h.repair_coord = 0x0001_0000;
                },
                false,
            ),
            (
                |h| {
                    h.flags = 0;
                    h.repair_coord = 0x0000_FFFF;
                },
                true,
            ),
            (|h| h.win_end_exclusive = h.win_start, true),
        ];
        for (i, (mutate, expect_ok)) in mutations.iter().enumerate() {
            let mut h = rh;
            mutate(&mut h);
            let rust_ok = h.validate().is_ok();
            let c_h = h.to_raw();
            let mut out = [0u8; 32];
            // SAFETY: Valid disjoint pointers and 32-byte buffer.
            let c_st =
                unsafe { sys::serval_stream_repair_header_serialize(&c_h, out.as_mut_ptr(), 32) };
            assert_eq!(
                rust_ok,
                c_st == sys::SERVAL_STATUS_OK,
                "mutation #{i}: Rust validate()={rust_ok} vs C status={c_st}"
            );
            assert_eq!(rust_ok, *expect_ok, "mutation #{i} expected validity");
        }

        // Window-collision rejection: a source-domain repair coord inside the window.
        let mut collide = rh;
        collide.repair_coord = in_window_coord;
        assert_eq!(collide.validate(), Err(ServalError::InvalidArgument));
        let c_collide = collide.to_raw();
        let mut out = [0u8; 32];
        // SAFETY: Valid disjoint pointers and 32-byte buffer.
        assert_eq!(
            unsafe { sys::serval_stream_repair_header_serialize(&c_collide, out.as_mut_ptr(), 32) },
            sys::SERVAL_STATUS_INVALID_ARGUMENT
        );

        // Invalid FountainPacketHeader (k = 0) must be rejected identically by Rust and C.
        let bad_fh = sys::serval_fountain_packet_header_t {
            block_id: 1,
            packet_id: 0,
            k: 0,
            payload_bytes: 16,
        };
        let mut bad_fh_bytes = [0u8; 16];
        // SAFETY: Valid disjoint pointers and 16-byte buffer.
        assert_ne!(
            unsafe {
                sys::serval_fountain_header_serialize(&bad_fh, bad_fh_bytes.as_mut_ptr(), 16)
            },
            sys::SERVAL_STATUS_OK
        );
        assert!(FountainPacketHeader::new(1, 0, 0, 16).is_err());

        // Cross-check Rust `FountainPacketHeader::validate()` against C `serval_fountain_header_validate()`
        let fh_cases = [
            FountainPacketHeader {
                block_id: 0,
                packet_id: 0,
                k: 1,
                payload_bytes: 1,
            },
            FountainPacketHeader {
                block_id: u32::MAX,
                packet_id: u32::MAX,
                k: 1,
                payload_bytes: 1408,
            },
            FountainPacketHeader {
                block_id: 1,
                packet_id: 0,
                k: 0,
                payload_bytes: 16,
            },
            FountainPacketHeader {
                block_id: 1,
                packet_id: 0,
                k: FOUNTAIN_MAX_K + 1,
                payload_bytes: 16,
            },
            FountainPacketHeader {
                block_id: 1,
                packet_id: 0,
                k: 4,
                payload_bytes: 0,
            },
            FountainPacketHeader {
                block_id: 1,
                packet_id: u32::MAX,
                k: 3, // T = 4, max_repair = 2^32 - 4, max valid packet_id = 3 + (2^32 - 5) = u32::MAX - 1
                payload_bytes: 16,
            },
            FountainPacketHeader {
                block_id: 1,
                packet_id: u32::MAX - 1,
                k: 3,
                payload_bytes: 16,
            },
        ];
        for (i, hdr) in fh_cases.iter().enumerate() {
            let raw = hdr.to_raw();
            // SAFETY: Valid aligned stack pointer.
            let c_valid = unsafe { sys::serval_fountain_header_validate(&raw) != 0 };
            assert_eq!(
                hdr.validate().is_ok(),
                c_valid,
                "fh_case #{i}: Rust validate() vs C serval_fountain_header_validate()"
            );
        }
    }
}
