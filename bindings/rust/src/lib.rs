//! Safe, idiomatic Rust bindings for **Serval (`SERVAL_1.0`, 101 C99 exports)** pure streaming FEC.
//!
//! Supports:
//! - **v1 Mode 2 (`StreamEncoder`, `StreamDecoder`)**: Zero-delay causal sliding-window streaming
//!   FEC (`GF(2^16)` / `GF(2^32)`, `W = 16..=16,384`, `1T` & shared [`ThreadPool`] `MT`, M2-Var /
//!   F1 Short / F2 Relative compact wire framing, callback or pull-FIFO recovery).
//! - **v2 Unified Streaming (`StreamV2Encoder`, `StreamV2Decoder`)**: Linear-window `R4` (`D=3` /
//!   `D=5`) & `R6` (`R6Ortho`) streaming over `M2-DEC`, 67-byte tiny burst `T32` (`0..=64 B`), and
//!   multi-tier Unequal Error Protection `STREAM_UEP` (`0..=16,383 B` variable-length payloads).
//!
//! # Quick Start (v2 R4 Streaming)
//! ```
//! use serval::{StreamV2Decoder, StreamV2Encoder, UepTier, V2Options, WireProfile};
//!
//! let opts = V2Options::default_for(WireProfile::V2StreamR4)?
//!     .with_window(64)
//!     .with_packet_bytes(128);
//! let mut enc = StreamV2Encoder::new(&opts)?;
//! let mut dec = StreamV2Decoder::new(&opts)?;
//!
//! let mut pkt = vec![0u8; 128];
//! for seq in 0..8u64 {
//!     pkt.fill((seq as u8).wrapping_mul(17).wrapping_add(3));
//!     enc.add_source(seq, UepTier::High, &pkt)?;
//!     if seq != 3 {
//!         dec.add_source(seq, UepTier::High, &pkt)?;
//!     }
//! }
//! let repair = enc.emit_repair(0)?;
//! dec.add_repair(0, 7, &repair)?;
//! let recovered = dec.drain_recovered()?;
//! assert_eq!(recovered.len(), 1);
//! assert_eq!(recovered[0].0, 3);
//! assert_eq!(recovered[0].1, UepTier::High);
//! assert_eq!(recovered[0].2, vec![(3u8).wrapping_mul(17).wrapping_add(3); 128]);
//! # Ok::<(), serval::Error>(())
//! ```

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_debug_implementations)]
#![warn(missing_docs)]

use std::ffi::CStr;
use std::fmt;
use std::ptr::NonNull;

pub use serval_sys as sys;

pub mod v1;
pub mod v2;

pub use v1::{
    repair_wire_bytes, ChunkSchedule, CompactFrame, ParityField, RepairHeader, StreamConfig,
    StreamDecoder, StreamDecoderStats, StreamEncoder,
};
pub use v2::{
    pack_uep_repair_ord, repair_max_wire_bytes, StreamV2Decoder, StreamV2Encoder, UepDecoderStats,
    UepDirective, UepTier, V2CodingLaw, V2Flags, V2Options, WireProfile,
};

/// Convenience `Result` alias for Serval operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Error / non-OK status codes returned by Serval (`serval_status_t`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Error {
    /// Additional packets are required (or recovered FIFO is currently empty).
    NeedMorePackets,
    /// Repair packet was linearly dependent on already-known equations.
    DependentRepair,
    /// Decoder recovered queue must be drained before ingesting this packet (`M2_LAZY_HORIZON`).
    NeedDrain,
    /// Invalid null/range/aliasing argument or disallowed re-entrant call.
    InvalidArgument,
    /// Invalid buffer, packet, or struct size.
    InvalidSize,
    /// Workspace base address was not 64-byte aligned.
    BadAlignment,
    /// Caller-supplied workspace buffer is smaller than required.
    WorkspaceTooSmall,
    /// Allocation failed.
    OutOfMemory,
    /// Decoder active repair or variable table capacity exceeded.
    CapacityExceeded,
    /// Duplicate packet rejected.
    DuplicatePacket,
    /// Requested profile, ISA, or feature is unsupported on this build/host.
    Unsupported,
    /// Internal invariant error.
    InternalError,
    /// Received repair or source data conflicted with existing algebraic equations.
    InconsistentEquation,
    /// Packet expired past recovery horizon before enough repairs arrived.
    ExpiredUnrecoverable,
    /// Authenticated transport required.
    AuthRequired,
    /// Unrecognized status code.
    Unknown(i32),
}

impl Error {
    /// Convert a raw `serval_status_t` into `Result<()>`.
    pub fn from_raw(code: sys::serval_status_t) -> Result<()> {
        match code {
            sys::SERVAL_STATUS_OK => Ok(()),
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Err(Self::NeedMorePackets),
            sys::SERVAL_STATUS_DEPENDENT_REPAIR => Err(Self::DependentRepair),
            sys::SERVAL_STATUS_NEED_DRAIN => Err(Self::NeedDrain),
            sys::SERVAL_STATUS_INVALID_ARGUMENT => Err(Self::InvalidArgument),
            sys::SERVAL_STATUS_INVALID_SIZE => Err(Self::InvalidSize),
            sys::SERVAL_STATUS_BAD_ALIGNMENT => Err(Self::BadAlignment),
            sys::SERVAL_STATUS_WORKSPACE_TOO_SMALL => Err(Self::WorkspaceTooSmall),
            sys::SERVAL_STATUS_OUT_OF_MEMORY => Err(Self::OutOfMemory),
            sys::SERVAL_STATUS_CAPACITY_EXCEEDED => Err(Self::CapacityExceeded),
            sys::SERVAL_STATUS_DUPLICATE_PACKET => Err(Self::DuplicatePacket),
            sys::SERVAL_STATUS_UNSUPPORTED => Err(Self::Unsupported),
            sys::SERVAL_STATUS_INTERNAL_ERROR => Err(Self::InternalError),
            sys::SERVAL_STATUS_INCONSISTENT_EQUATION => Err(Self::InconsistentEquation),
            sys::SERVAL_STATUS_EXPIRED_UNRECOVERABLE => Err(Self::ExpiredUnrecoverable),
            sys::SERVAL_STATUS_AUTH_REQUIRED => Err(Self::AuthRequired),
            other => Err(Self::Unknown(other)),
        }
    }

    /// Underlying raw `serval_status_t` value.
    pub fn raw_code(self) -> sys::serval_status_t {
        match self {
            Self::NeedMorePackets => sys::SERVAL_STATUS_NEED_MORE_PACKETS,
            Self::DependentRepair => sys::SERVAL_STATUS_DEPENDENT_REPAIR,
            Self::NeedDrain => sys::SERVAL_STATUS_NEED_DRAIN,
            Self::InvalidArgument => sys::SERVAL_STATUS_INVALID_ARGUMENT,
            Self::InvalidSize => sys::SERVAL_STATUS_INVALID_SIZE,
            Self::BadAlignment => sys::SERVAL_STATUS_BAD_ALIGNMENT,
            Self::WorkspaceTooSmall => sys::SERVAL_STATUS_WORKSPACE_TOO_SMALL,
            Self::OutOfMemory => sys::SERVAL_STATUS_OUT_OF_MEMORY,
            Self::CapacityExceeded => sys::SERVAL_STATUS_CAPACITY_EXCEEDED,
            Self::DuplicatePacket => sys::SERVAL_STATUS_DUPLICATE_PACKET,
            Self::Unsupported => sys::SERVAL_STATUS_UNSUPPORTED,
            Self::InternalError => sys::SERVAL_STATUS_INTERNAL_ERROR,
            Self::InconsistentEquation => sys::SERVAL_STATUS_INCONSISTENT_EQUATION,
            Self::ExpiredUnrecoverable => sys::SERVAL_STATUS_EXPIRED_UNRECOVERABLE,
            Self::AuthRequired => sys::SERVAL_STATUS_AUTH_REQUIRED,
            Self::Unknown(code) => code,
        }
    }

    /// Canonical C status string from `serval_status_string`.
    pub fn as_str(self) -> &'static str {
        status_string(self.raw_code())
    }

    /// Returns `true` when this status is a positive informational streaming code (`> 0`).
    pub fn is_informational(self) -> bool {
        matches!(
            self,
            Self::NeedMorePackets | Self::DependentRepair | Self::NeedDrain
        )
    }
}

/// Non-error outcome returned by `try_add_*` packet-ingestion methods (`SERVAL_STATUS_OK` and `> 0` codes).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum IngestOutcome {
    /// Packet accepted (`SERVAL_STATUS_OK`).
    Accepted,
    /// Packet accepted or staged; more packets are required (`SERVAL_STATUS_NEED_MORE_PACKETS`).
    NeedMorePackets,
    /// Repair packet was linearly dependent on already-known state (`SERVAL_STATUS_DEPENDENT_REPAIR`).
    DependentRepair,
    /// Recovered FIFO must be drained before ingesting this packet (`SERVAL_STATUS_NEED_DRAIN`).
    NeedDrain,
}

impl IngestOutcome {
    /// Convert a raw `serval_status_t` into `Result<IngestOutcome>`, mapping `0..=3` to `Ok(...)`
    /// and negative error codes to `Err(Error)`.
    pub fn from_raw(code: sys::serval_status_t) -> Result<Self> {
        match code {
            sys::SERVAL_STATUS_OK => Ok(Self::Accepted),
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Ok(Self::NeedMorePackets),
            sys::SERVAL_STATUS_DEPENDENT_REPAIR => Ok(Self::DependentRepair),
            sys::SERVAL_STATUS_NEED_DRAIN => Ok(Self::NeedDrain),
            other => Err(Error::from_raw(other).unwrap_err()),
        }
    }

    /// Underlying raw `serval_status_t` integer code.
    pub fn raw_code(self) -> sys::serval_status_t {
        match self {
            Self::Accepted => sys::SERVAL_STATUS_OK,
            Self::NeedMorePackets => sys::SERVAL_STATUS_NEED_MORE_PACKETS,
            Self::DependentRepair => sys::SERVAL_STATUS_DEPENDENT_REPAIR,
            Self::NeedDrain => sys::SERVAL_STATUS_NEED_DRAIN,
        }
    }

    /// Returns `true` if the packet returned `SERVAL_STATUS_OK`.
    pub fn is_accepted(self) -> bool {
        matches!(self, Self::Accepted)
    }

    /// Returns `true` if the caller must drain `pop_recovered` before re-submitting.
    pub fn needs_drain(self) -> bool {
        matches!(self, Self::NeedDrain)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for Error {}

/// Finite field tier (`serval_tier_t`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Tier {
    /// Invalid tier (`0`).
    Invalid,
    /// `GF(2^8)`.
    Tier8,
    /// `GF(2^16)`.
    Tier16,
    /// `GF(2^32)`.
    Tier32,
}

impl Tier {
    fn to_raw(self) -> sys::serval_tier_t {
        match self {
            Self::Invalid => sys::SERVAL_TIER_INVALID,
            Self::Tier8 => sys::SERVAL_TIER_8,
            Self::Tier16 => sys::SERVAL_TIER_16,
            Self::Tier32 => sys::SERVAL_TIER_32,
        }
    }

    /// Canonical name from `serval_tier_name`.
    pub fn name(self) -> &'static str {
        tier_name(self)
    }
}

/// Runtime SIMD instruction set architecture (`serval_isa_t`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Isa {
    /// Portable scalar fallback.
    Scalar,
    /// ARMv8.0-A NEON (AdvSIMD).
    Neon,
    /// x86-64 SSSE3 + PCLMULQDQ.
    Ssse3,
    /// x86-64 128-bit VEX AVX + SSSE3 + PCLMULQDQ.
    Avx128,
    /// x86-64 AVX2 + PCLMULQDQ.
    Avx2,
    /// x86-64 AVX2 + GFNI + VPCLMULQDQ.
    Avx2Gfni,
    /// x86-64 AVX-512 (F/BW/VL/DQ).
    Avx512,
    /// x86-64 AVX-512 + GFNI + VPCLMULQDQ.
    Avx512Gfni,
}

impl Isa {
    pub(crate) fn to_raw(self) -> sys::serval_isa_t {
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

    pub(crate) fn from_raw(raw: sys::serval_isa_t) -> Option<Self> {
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

    /// Canonical name from `serval_isa_name`.
    pub fn name(self) -> &'static str {
        isa_name(self)
    }
}

pub(crate) fn cstr_static(ptr: *const core::ffi::c_char, fallback: &'static str) -> &'static str {
    if ptr.is_null() {
        return fallback;
    }
    // SAFETY: All Serval C introspection functions return static NUL-terminated ASCII literals.
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or(fallback)
}

/// Return the compiled library ABI version (`SERVAL_C_ABI_VERSION == 1`).
pub fn abi_version() -> u32 {
    // SAFETY: Pure stateless C getter.
    unsafe { sys::serval_abi_version() }
}

/// Return the library version string (e.g. `"0.1.0"`).
pub fn version_string() -> &'static str {
    // SAFETY: Returns static ASCII literal.
    cstr_static(unsafe { sys::serval_version_string() }, "unknown")
}

/// Return the canonical string name for any raw `serval_status_t`.
pub fn status_string(status: sys::serval_status_t) -> &'static str {
    // SAFETY: Returns static ASCII literal.
    cstr_static(unsafe { sys::serval_status_string(status) }, "UNKNOWN")
}

/// Return the canonical string name for a [`Tier`].
pub fn tier_name(tier: Tier) -> &'static str {
    // SAFETY: Returns static ASCII literal.
    cstr_static(unsafe { sys::serval_tier_name(tier.to_raw()) }, "invalid")
}

/// Return the canonical string name for an [`Isa`].
pub fn isa_name(isa: Isa) -> &'static str {
    // SAFETY: Returns static ASCII literal.
    cstr_static(unsafe { sys::serval_isa_name(isa.to_raw()) }, "unknown")
}

/// Return the currently active runtime ISA.
pub fn active_isa() -> Isa {
    // SAFETY: Internally synchronized C getter.
    Isa::from_raw(unsafe { sys::serval_active_isa() }).unwrap_or(Isa::Scalar)
}

/// Return the maximum ISA supported by the current host CPU and OS.
pub fn host_max_isa() -> Isa {
    // SAFETY: Internally synchronized C getter.
    Isa::from_raw(unsafe { sys::serval_host_max_isa() }).unwrap_or(Isa::Scalar)
}

/// Return the active runtime ISA name.
pub fn active_isa_name() -> &'static str {
    // SAFETY: Returns static ASCII literal.
    cstr_static(unsafe { sys::serval_active_isa_name() }, "unknown")
}

/// Return the host maximum ISA name.
pub fn host_max_isa_name() -> &'static str {
    // SAFETY: Returns static ASCII literal.
    cstr_static(unsafe { sys::serval_host_max_isa_name() }, "unknown")
}

/// Check whether `isa` is compiled and supported by the host CPU and OS.
pub fn isa_supported(isa: Isa) -> bool {
    // SAFETY: Stateless C probe.
    unsafe { sys::serval_isa_supported(isa.to_raw()) != 0 }
}

/// Override the process-global active ISA (intended for testing/benchmarking when quiescent).
pub fn set_forced_isa(isa: Isa) -> Result<()> {
    // SAFETY: Internally synchronized atomic override in C++.
    Error::from_raw(unsafe { sys::serval_set_forced_isa(isa.to_raw()) })
}

/// Clear any process-global forced ISA override.
pub fn clear_forced_isa() {
    // SAFETY: Internally synchronized atomic clear in C++.
    unsafe { sys::serval_clear_forced_isa() };
}

/// Check whether a process-global forced ISA override is currently active.
pub fn has_forced_isa() -> bool {
    // SAFETY: Internally synchronized atomic load in C++.
    unsafe { sys::serval_has_forced_isa() != 0 }
}

/// Reusable, intrusively reference-counted thread pool (`serval_thread_pool_t`).
///
/// Safe to share across multiple [`StreamEncoder`] and [`StreamDecoder`] handles on different
/// threads (`Send + Sync`).
pub struct ThreadPool {
    raw: NonNull<sys::serval_thread_pool_t>,
}

// SAFETY: serval_thread_pool_t is documented as Send + Sync with atomic intrusive refcounting.
unsafe impl Send for ThreadPool {}
// SAFETY: serval_thread_pool_t uses a lock-free single-dispatcher contract safe under `&ThreadPool`.
unsafe impl Sync for ThreadPool {}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl ThreadPool {
    /// Create a reusable thread pool with `num_threads` execution slots (`0`/`1` = 1T; `2..=128` = MT).
    pub fn new(num_threads: u32) -> Result<Self> {
        let mut raw: *mut sys::serval_thread_pool_t = std::ptr::null_mut();
        // SAFETY: raw is a valid out-pointer.
        let rc = unsafe { sys::serval_thread_pool_create(num_threads, &mut raw) };
        Error::from_raw(rc)?;
        let raw = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        Ok(Self { raw })
    }

    /// Effective number of execution slots in `[1, SERVAL_MAX_THREADS]`.
    pub fn num_threads(&self) -> u32 {
        // SAFETY: self.raw is a valid live pool handle.
        unsafe { sys::serval_thread_pool_num_threads(self.raw.as_ptr()) }
    }

    pub(crate) fn as_raw(&self) -> *mut sys::serval_thread_pool_t {
        self.raw.as_ptr()
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        // SAFETY: Releases this handle's intrusive reference exactly once.
        unsafe {
            let _ = sys::serval_thread_pool_destroy(self.raw.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_packet(seq: u64, len: usize, tag: u64) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut x = 0xD1B5_4A32_D192_ED03u64 ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ tag;
        for chunk in out.chunks_mut(8) {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let bytes = z.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        out
    }

    #[test]
    fn common_introspection_and_pool() {
        assert_eq!(abi_version(), sys::SERVAL_C_ABI_VERSION);
        assert!(!version_string().is_empty());
        assert!(!status_string(sys::SERVAL_STATUS_OK).is_empty());
        assert!(!tier_name(Tier::Tier16).is_empty());
        assert!(!isa_name(Isa::Scalar).is_empty());
        assert!(!active_isa_name().is_empty());
        assert!(!host_max_isa_name().is_empty());
        assert!(isa_supported(Isa::Scalar));
        assert!(isa_supported(host_max_isa()));
        let _ = active_isa();

        assert!(!has_forced_isa());
        set_forced_isa(Isa::Scalar).expect("force scalar");
        assert!(has_forced_isa());
        assert_eq!(active_isa(), Isa::Scalar);
        clear_forced_isa();
        assert!(!has_forced_isa());

        let pool = ThreadPool::new(4).expect("pool 4");
        assert_eq!(pool.num_threads(), 4);
        assert_eq!(ThreadPool::new(129).unwrap_err(), Error::InvalidArgument);
    }

    #[test]
    fn v1_streaming_gf16_gf32_1t_mt_batch_callback_and_framing() {
        let pool = ThreadPool::new(4).expect("shared pool");
        for &(field, sched, mt) in &[
            (ParityField::Gf16, ChunkSchedule::Flat256, false),
            (ParityField::Gf32, ChunkSchedule::DyadicRamp, false),
            (ParityField::Gf16, ChunkSchedule::Flat256, true),
        ] {
            let cfg = StreamConfig {
                packet_bytes: 257,
                window_size: 64,
                parity_field: field,
                chunk_schedule: sched,
                max_chunk_size: 32,
                key_seed: 0x1234,
                ..Default::default()
            };

            let mut enc = if mt {
                StreamEncoder::with_pool(&cfg, &pool).expect("enc pool")
            } else {
                StreamEncoder::new(&cfg).expect("enc 1t")
            };
            let mut dec = if mt {
                StreamDecoder::with_pool(&cfg, &pool).expect("dec pool")
            } else {
                StreamDecoder::new(&cfg).expect("dec 1t")
            };
            assert_eq!(enc.num_threads(), if mt { 4 } else { 1 });
            assert_eq!(dec.num_threads(), if mt { 4 } else { 1 });
            assert_eq!(enc.packet_bytes(), 257);
            assert_eq!(enc.window_size(), 64);
            assert_eq!(
                enc.repair_wire_bytes(),
                repair_wire_bytes(257, field).expect("wire bytes")
            );
            assert_eq!(dec.packet_bytes(), 257);
            assert_eq!(dec.repair_wire_bytes(), enc.repair_wire_bytes());
            assert_eq!(dec.window_size(), 64);

            dec.set_verify_wire_consistency(true).expect("verify on");
            assert!(dec.verify_wire_consistency());

            let cb_seqs = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u64>::new()));
            let cb_clone = std::sync::Arc::clone(&cb_seqs);
            dec.set_recover_callback(move |seq, payload| {
                assert_eq!(payload.len(), 257);
                cb_clone.lock().unwrap().push(seq);
            })
            .expect("set cb");

            let total = 48u64;
            let dropped = [4u64, 5, 17, 29, 30, 31];
            let packets: Vec<Vec<u8>> = (0..total).map(|s| make_packet(s, 257, 77)).collect();

            for seq in 0..total {
                enc.add_source_packet(seq, &packets[seq as usize]).expect("enc add");
                if !dropped.contains(&seq) {
                    dec.add_source_packet(seq, &packets[seq as usize]).expect("dec add");
                }
            }
            assert_eq!(enc.window_start(), 0);
            assert_eq!(enc.window_end_exclusive(), total);
            assert_eq!(enc.active_window_count(), total as u32);
            assert!(dec.has_source_packet(0));
            assert!(!dec.has_source_packet(4));
            assert_eq!(dec.copy_source_packet(0).expect("copy 0"), packets[0]);

            // Emit 1 single repair + 2 pointer-batch repairs + 3 contiguous-batch repairs (= 6 total).
            let (h0, r0) = enc.emit_repair().expect("emit single");
            assert_eq!(enc.next_repair_seq(), 1);

            // Roundtrip all 4 wire framing formats on `h0` and source seq `17`.
            let raw32 = h0.serialize().expect("ser 32B");
            assert_eq!(RepairHeader::deserialize(&raw32).expect("deser 32B"), h0);
            let _ = h0.is_canonical_anchored();
            if h0.compact_size() > 0 {
                let c = h0.serialize_compact().expect("ser compact");
                let (h_c, used) = RepairHeader::deserialize_compact(&c).expect("deser compact");
                assert_eq!(used, c.len());
                assert_eq!(h_c.win_start, h0.win_start);
                assert_eq!(h_c.win_end_exclusive, h0.win_end_exclusive);
                assert_eq!(h_c.repair_coord, h0.repair_coord);
            }
            if h0.relative_size() > 0 {
                let r = h0.serialize_relative().expect("ser rel");
                let (h_r, used) =
                    RepairHeader::deserialize_relative(&r, 0, 100).expect("deser rel");
                assert_eq!(used, r.len());
                assert_eq!(h_r.win_start, h0.win_start);
            }
            // M2-Var compact frame
            let cf_src = CompactFrame::Source(17).serialize_compact().expect("cf src");
            assert_eq!(CompactFrame::compact_source_size(17), cf_src.len());
            assert_eq!(CompactFrame::compact_size_from_prefix(&cf_src), cf_src.len());
            assert_eq!(
                CompactFrame::deserialize_compact(&cf_src).expect("cf deser").0,
                CompactFrame::Source(17)
            );
            let cf_rep = CompactFrame::Repair(h0).serialize_compact().expect("cf rep");
            assert_eq!(CompactFrame::compact_size_from_prefix(&cf_rep), cf_rep.len());
            let (cf_rep_out, _) = CompactFrame::deserialize_compact(&cf_rep).expect("cf rep deser");
            assert!(matches!(cf_rep_out, CompactFrame::Repair(_)));

            // F1 short frame
            let sf_src = CompactFrame::Source(17).serialize_short().expect("sf src");
            assert_eq!(CompactFrame::short_source_size(17), sf_src.len());
            assert_eq!(CompactFrame::short_size_from_prefix(&sf_src), sf_src.len());
            assert_eq!(
                CompactFrame::deserialize_short(&sf_src).expect("sf deser").0,
                CompactFrame::Source(17)
            );
            let sf_rep = CompactFrame::Repair(h0).serialize_short().expect("sf rep");
            assert_eq!(CompactFrame::short_repair_size(&h0), sf_rep.len());
            let (sf_rep_out, _) = CompactFrame::deserialize_short(&sf_rep).expect("sf rep deser");
            assert!(matches!(sf_rep_out, CompactFrame::Repair(_)));

            // F2 relative frame
            let rf_src = CompactFrame::Source(17).serialize_relative().expect("rf src");
            assert_eq!(CompactFrame::relative_source_size(17), rf_src.len());
            assert_eq!(CompactFrame::relative_size_from_prefix(&rf_src), rf_src.len());
            assert_eq!(
                CompactFrame::deserialize_relative(&rf_src, 0, 100).expect("rf deser").0,
                CompactFrame::Source(17)
            );
            let rf_rep = CompactFrame::Repair(h0).serialize_relative().expect("rf rep");
            assert_eq!(CompactFrame::relative_repair_size(&h0), rf_rep.len());
            let (rf_rep_out, _) =
                CompactFrame::deserialize_relative(&rf_rep, 0, 100).expect("rf rep deser");
            assert!(matches!(rf_rep_out, CompactFrame::Repair(_)));

            // Ingest single, pointer batch (2), contiguous batch (3).
            dec.add_repair_packet(&h0, &r0).expect("add r0");
            assert!(dec.active_equation_count() >= 1);
            assert!(dec.unresolved_erasure_count() >= 1);

            let (hdrs_b, reps_b) = enc.emit_repair_batch(2).expect("emit batch");
            let rep_slices: Vec<&[u8]> = reps_b.iter().map(|v| v.as_slice()).collect();
            dec.add_repair_batch(&hdrs_b, &rep_slices).expect("add batch");

            let stride = enc.repair_wire_bytes();
            let mut flat = vec![0u8; 3 * stride];
            let hdrs_c = enc
                .emit_repair_batch_contiguous(3, &mut flat, stride)
                .expect("emit contig");
            dec.add_repair_batch_contiguous(&hdrs_c, &flat, stride)
                .expect("add contig");

            assert_eq!(dec.recovered_count(), dropped.len());
            let mut got = std::collections::BTreeMap::new();
            while let Some((seq, data)) = dec.pop_recovered().expect("pop") {
                got.insert(seq, data);
            }
            for &d in &dropped {
                assert_eq!(got.get(&d).expect("missing recovered"), &packets[d as usize]);
            }
            assert_eq!(cb_seqs.lock().unwrap().len(), dropped.len());

            let stats = dec.stats().expect("stats");
            assert_eq!(stats.packets_recovered, dropped.len() as u64);

            enc.advance_window(20).expect("advance window");
            assert_eq!(enc.window_start(), 20);
            enc.reset(None).expect("enc reset");
            assert_eq!(enc.active_window_count(), 0);
            dec.clear_recover_callback().expect("clear cb");
            dec.reset(None).expect("dec reset");
            assert_eq!(dec.recovered_count(), 0);
        }
    }

    #[test]
    fn v2_streaming_r4_d3_d5_r6_and_lazy_horizon() {
        assert!(!WireProfile::V2StreamR4.name().is_empty());
        assert!(!WireProfile::V2StreamT32.name().is_empty());

        for &(law, flags) in &[
            (V2CodingLaw::Default, V2Flags::NONE),
            (V2CodingLaw::R4D5, V2Flags::NONE),
            (V2CodingLaw::R6Ortho, V2Flags::NONE),
            (V2CodingLaw::Default, V2Flags::M2_LAZY_HORIZON),
        ] {
            let mut seed = [0u8; 32];
            for (i, b) in seed.iter_mut().enumerate() {
                *b = (i as u8).wrapping_add(1);
            }
            let opts = V2Options::default_for(WireProfile::V2StreamR4)
                .expect("v2 default R4")
                .with_window(64)
                .with_packet_bytes(192)
                .with_u_cap(32)
                .with_v_max(64)
                .with_coding_law(law)
                .with_flags(flags)
                .with_code_seed(seed)
                .with_session_epoch(1);

            assert!(StreamV2Encoder::workspace_bytes(&opts).expect("enc ws") > 0);
            assert!(StreamV2Decoder::workspace_bytes(&opts).expect("dec ws") > 0);
            assert_eq!(repair_max_wire_bytes(&opts).expect("max wire"), 192);

            let mut enc = StreamV2Encoder::new(&opts).expect("v2 enc");
            let mut dec = StreamV2Decoder::new(&opts).expect("v2 dec");

            let n = 40u64;
            let dropped = [3u64, 4, 15, 22, 23];
            let pkts: Vec<Vec<u8>> = (0..n).map(|s| make_packet(s, 192, 0xABCD)).collect();
            let mut recovered = std::collections::BTreeMap::new();
            let mut r_ord = 0u64;

            for seq in 0..n {
                enc.add_source(seq, UepTier::High, &pkts[seq as usize])
                    .expect("v2 enc add");
                if !dropped.contains(&seq) {
                    loop {
                        match dec.add_source(seq, UepTier::High, &pkts[seq as usize]) {
                            Ok(()) => break,
                            Err(Error::NeedDrain) => {
                                for (rs, rt, rd) in dec.drain_recovered().expect("drain") {
                                    assert_eq!(rt, UepTier::High);
                                    recovered.insert(rs, rd);
                                }
                            }
                            Err(e) => panic!("unexpected v2 dec add_source error: {e}"),
                        }
                    }
                }
                if seq == 6 || seq == 16 || seq == 25 || seq == 39 {
                    for _ in 0..2 {
                        let wire = enc.emit_repair(r_ord).expect("v2 emit");
                        assert_eq!(wire.len(), 192);
                        loop {
                            match dec.add_repair(r_ord, seq, &wire) {
                                Ok(()) | Err(Error::DependentRepair) => break,
                                Err(Error::NeedDrain) => {
                                    for (rs, rt, rd) in dec.drain_recovered().expect("drain") {
                                        assert_eq!(rt, UepTier::High);
                                        recovered.insert(rs, rd);
                                    }
                                }
                                Err(e) => panic!("unexpected v2 dec add_repair error: {e}"),
                            }
                        }
                        for (rs, rt, rd) in dec.drain_recovered().expect("drain") {
                            assert_eq!(rt, UepTier::High);
                            recovered.insert(rs, rd);
                        }
                        r_ord += 1;
                    }
                }
            }

            // Flush any lazy-staged repairs at EOS.
            if flags.contains(V2Flags::M2_LAZY_HORIZON) {
                let wire = enc.emit_repair(r_ord).expect("eos flush repair");
                loop {
                    match dec.add_repair(r_ord, n - 1, &wire) {
                        Ok(()) | Err(Error::DependentRepair) => break,
                        Err(Error::NeedDrain) => {
                            for (rs, rt, rd) in dec.drain_recovered().expect("drain") {
                                assert_eq!(rt, UepTier::High);
                                recovered.insert(rs, rd);
                            }
                        }
                        Err(e) => panic!("eos flush failed: {e}"),
                    }
                }
                for (rs, rt, rd) in dec.drain_recovered().expect("drain") {
                    assert_eq!(rt, UepTier::High);
                    recovered.insert(rs, rd);
                }
            }

            for &d in &dropped {
                assert_eq!(
                    recovered.get(&d).expect("missing v2 recovered packet"),
                    &pkts[d as usize]
                );
            }

            // Verify reset with a new session epoch works cleanly.
            enc.reset(2).expect("v2 enc reset");
            dec.reset(2).expect("v2 dec reset");
            enc.add_source(0, UepTier::High, &pkts[0]).expect("post-reset enc");
            dec.add_source(0, UepTier::High, &pkts[0]).expect("post-reset dec");
        }
    }

    #[test]
    fn v2_streaming_t32_variable_length_67b() {
        let opts = V2Options::default_for(WireProfile::V2StreamT32)
            .expect("t32 default")
            .with_reorder_capacity(32);
        assert_eq!(repair_max_wire_bytes(&opts).expect("t32 wire"), 67);
        let mut enc = StreamV2Encoder::new(&opts).expect("t32 enc");
        let mut dec = StreamV2Decoder::new(&opts).expect("t32 dec");

        // Variable lengths from 0..=64 bytes, including empty 0-byte packet and full 64-byte packets.
        let n = 36u64;
        let dropped = [0u64, 7, 8, 21];
        let pkts: Vec<Vec<u8>> = (0..n)
            .map(|s| {
                let len = match s {
                    0 => 0,
                    7 => 1,
                    8 => 64,
                    21 => 37,
                    _ => ((s * 13) % 65) as usize,
                };
                make_packet(s, len, 0x732)
            })
            .collect();

        let mut recovered = std::collections::BTreeMap::new();
        let mut r_ord = 0u64;
        for seq in 0..n {
            enc.add_source(seq, UepTier::High, &pkts[seq as usize])
                .expect("t32 enc add");
            if !dropped.contains(&seq) {
                dec.add_source(seq, UepTier::High, &pkts[seq as usize])
                    .expect("t32 dec add");
            }
            if seq == 2 || seq == 10 || seq == 24 || seq == n - 1 {
                for _ in 0..2 {
                    let wire = enc.emit_repair(r_ord).expect("t32 emit");
                    assert_eq!(wire.len(), 67);
                    match dec.add_repair(r_ord, seq, &wire) {
                        Ok(()) | Err(Error::DependentRepair) => {}
                        Err(e) => panic!("t32 add_repair error: {e}"),
                    }
                    for (rs, rt, rd) in dec.drain_recovered().expect("t32 drain") {
                        assert_eq!(rt, UepTier::High);
                        recovered.insert(rs, rd);
                    }
                    r_ord += 1;
                }
            }
        }

        for &d in &dropped {
            assert_eq!(
                recovered.get(&d).expect("missing t32 recovered packet"),
                &pkts[d as usize]
            );
        }

        // S2-P2-1: Popping a 0-byte T32 recovery into an empty slice consumes it cleanly (not NULL probe).
        let mut e0 = StreamV2Encoder::new(&opts).expect("t32 0b enc");
        let mut d0 = StreamV2Decoder::new(&opts).expect("t32 0b dec");
        e0.add_source(0, UepTier::High, &[]).expect("0b src");
        let w0 = e0.emit_repair(0).expect("0b rep");
        d0.add_repair(0, 0, &w0).expect("0b add_rep");
        let popped = d0.pop_recovered_into(&mut []).expect("0b pop_into");
        assert_eq!(popped, Some((0, UepTier::High, 0)));
        assert_eq!(d0.pop_recovered().expect("empty queue"), None);
    }

    #[test]
    fn l4_ingest_outcome_all_positive_statuses() {
        let r4_enc_opts = V2Options::default_for(WireProfile::V2StreamR4)
            .expect("r4 enc opts")
            .with_window(64)
            .with_packet_bytes(64);
        let r4_dec_opts = r4_enc_opts
            .with_u_cap(2)
            .with_v_max(4)
            .with_reorder_capacity(16);
        let mut r4_enc = StreamV2Encoder::new(&r4_enc_opts).expect("r4 enc");
        let mut r4_dec = StreamV2Decoder::new(&r4_dec_opts).expect("r4 dec");

        let pkts: Vec<Vec<u8>> = (0..8u64).map(|s| make_packet(s, 64, 0x44)).collect();
        for s in 0..8u64 {
            r4_enc
                .add_source(s, UepTier::High, &pkts[s as usize])
                .expect("enc src");
        }
        let rep0 = r4_enc.emit_repair(0).expect("rep0");
        let rep1 = r4_enc.emit_repair(1).expect("rep1");

        // 8 unknowns > v_max=4 -> staged in deferral buffer -> NeedMorePackets (1)!
        assert_eq!(
            r4_dec.try_add_repair(0, 7, &rep0).expect("try deferred"),
            IngestOutcome::NeedMorePackets
        );
        for s in 0..7u64 {
            assert_eq!(
                r4_dec
                    .try_add_source(s, UepTier::High, &pkts[s as usize])
                    .expect("try src"),
                IngestOutcome::Accepted
            );
        }
        // Before draining recovered seq 7, M2-DEC has pending_deliveries == 1 -> NeedDrain (3)!
        let drain_out = r4_dec.try_add_repair(1, 7, &rep1).expect("try need_drain");
        assert!(drain_out.needs_drain());
        assert_eq!(drain_out, IngestOutcome::NeedDrain);
        assert_eq!(drain_out.raw_code(), sys::SERVAL_STATUS_NEED_DRAIN);

        let rec = r4_dec.drain_recovered().expect("drain");
        assert_eq!(rec.len(), 1);
        assert_eq!(rec[0].0, 7);
        assert_eq!(rec[0].1, UepTier::High);
        assert_eq!(rec[0].2, pkts[7]);

        // After draining, all 0..7 are known -> rep1 is linearly dependent -> DependentRepair (2)!
        let dep_out = r4_dec.try_add_repair(1, 7, &rep1).expect("try dependent");
        assert!(!dep_out.is_accepted());
        assert_eq!(dep_out, IngestOutcome::DependentRepair);
        assert_eq!(dep_out.raw_code(), sys::SERVAL_STATUS_DEPENDENT_REPAIR);
        assert!(Error::DependentRepair.is_informational());
        assert_eq!(
            r4_dec.try_add_source(0, UepTier::High, &pkts[0]).unwrap_err(),
            Error::DuplicatePacket
        );
    }

    #[test]
    fn v2_uep_prioritized_recovery_and_errors() {
        assert_eq!(WireProfile::V2StreamUep.name(), "V2_STREAM_UEP");
        assert_eq!(
            pack_uep_repair_ord(0x8000_0000, UepDirective::Full).unwrap_err(),
            Error::InvalidArgument
        );

        for law in [
            V2CodingLaw::Default,
            V2CodingLaw::UepGf8NormCauchy,
            V2CodingLaw::Uep3TierEgs,
            V2CodingLaw::UepGf8SrCohort,
        ] {
            let opts = V2Options::default_for(WireProfile::V2StreamUep)
                .expect("uep opts")
                .with_coding_law(law)
                .with_window(24)
                .with_packet_bytes(180)
                .with_u_cap(12)
                .with_v_max(24)
                .with_reorder_capacity(8)
                .with_session_epoch(0x77);
            let mut enc = StreamV2Encoder::new(&opts).expect("uep enc");
            let mut dec = StreamV2Decoder::new(&opts).expect("uep dec");

            let tiers = [
                UepTier::High,
                UepTier::High,
                UepTier::Mid,
                UepTier::Low,
                UepTier::Low,
                UepTier::Low,
            ];
            let pkts = [
                Vec::new(),
                make_packet(1, 180, 0x81),
                make_packet(2, 99, 0x82),
                make_packet(3, 64, 0x83),
                make_packet(4, 17, 0x84),
                make_packet(5, 180, 0x85),
            ];
            let dropped = [0u64, 1, 3, 4];
            for s in 0..6u64 {
                enc.add_source(s, tiers[s as usize], &pkts[s as usize])
                    .expect("uep enc add");
                if !dropped.contains(&s) {
                    dec.add_source(s, tiers[s as usize], &pkts[s as usize])
                        .expect("uep dec add");
                }
            }

            if law != V2CodingLaw::UepGf8SrCohort {
                for r in 0..2u32 {
                    let ord = pack_uep_repair_ord(r, UepDirective::HighOnly).expect("pack h");
                    let wire = enc.emit_repair(ord).expect("emit high_only");
                    dec.add_repair(u64::from(r), 5, &wire).expect("add high_only");
                }
                let early = dec.drain_recovered().expect("drain early");
                assert_eq!(early.len(), 2);
                for (sq, tr, pl) in early {
                    assert!(sq == 0 || sq == 1);
                    assert_eq!(tr, UepTier::High);
                    assert_eq!(pl, pkts[sq as usize]);
                }

                for r in 2..4u32 {
                    let ord = pack_uep_repair_ord(r, UepDirective::Full).expect("pack full");
                    let wire = enc.emit_repair(ord).expect("emit full");
                    dec.add_repair(u64::from(r), 5, &wire).expect("add full");
                }
                let late = dec.drain_recovered().expect("drain late");
                assert_eq!(late.len(), 2);
                for (sq, tr, pl) in late {
                    assert!(sq == 3 || sq == 4);
                    assert_eq!(tr, UepTier::Low);
                    assert_eq!(pl, pkts[sq as usize]);
                }
            } else {
                let mut got = std::collections::BTreeMap::new();
                for r in 0..4u32 {
                    let ord = pack_uep_repair_ord(r, UepDirective::Full).expect("sr4 pack");
                    let wire = enc.emit_repair(ord).expect("sr4 emit");
                    dec.add_repair(u64::from(r), 5, &wire).expect("sr4 add");
                    for (sq, tr, pl) in dec.drain_recovered().expect("sr4 drain") {
                        got.insert(sq, (tr, pl));
                    }
                }
                assert_eq!(got.len(), 4);
                for &sq in &dropped {
                    assert_eq!(
                        got.get(&sq).expect("missing sr4 pkt"),
                        &(tiers[sq as usize], pkts[sq as usize].clone())
                    );
                }
            }

            let st = dec.uep_stats().expect("uep stats");
            assert_eq!(st.total_recoveries, 4);
            assert_eq!(
                enc.add_source(6, UepTier::High, &[0u8; 181]).unwrap_err(),
                Error::InvalidSize
            );
        }
    }

    #[test]
    fn v2_uep_tier_flags_and_sr6_selector() {
        // Option A: Non-UEP profiles reject non-High tiers and uep_stats() fail-closed.
        for prof in [WireProfile::V2StreamR4, WireProfile::V2StreamT32] {
            let mut o = V2Options::default_for(prof).expect("opts");
            if prof == WireProfile::V2StreamR4 {
                o = o.with_packet_bytes(64);
            }
            let mut pe = StreamV2Encoder::new(&o).expect("enc");
            let mut pd = StreamV2Decoder::new(&o).expect("dec");
            assert_eq!(
                pe.add_source(0, UepTier::Low, &[0u8; 64]).unwrap_err(),
                Error::InvalidArgument
            );
            assert_eq!(
                pd.add_source(0, UepTier::Mid, &[0u8; 64]).unwrap_err(),
                Error::InvalidArgument
            );
            assert_eq!(pd.uep_stats().unwrap_err(), Error::InvalidArgument);
        }

        // Option A: Legacy UEP flags (1<<6, 1<<8) are rejected fail-closed; STRICT_KNOWN_CHECK is accepted.
        for raw_flag in [1u32 << 6, 1u32 << 8] {
            let bad = V2Options::default_for(WireProfile::V2StreamUep)
                .expect("uep opts")
                .with_flags(V2Flags(raw_flag));
            assert_eq!(StreamV2Encoder::new(&bad).unwrap_err(), Error::InvalidArgument);
            assert_eq!(StreamV2Decoder::new(&bad).unwrap_err(), Error::InvalidArgument);
        }

        let strict = V2Options::default_for(WireProfile::V2StreamUep)
            .expect("uep opts")
            .with_flags_added(V2Flags::UEP_STRICT_KNOWN_CHECK);
        assert_eq!(strict.flags(), V2Flags::UEP_STRICT_KNOWN_CHECK);
        assert_eq!(strict.with_uep_sr_degree(6).unwrap_err(), Error::InvalidArgument);
        let _strict_enc = StreamV2Encoder::new(&strict).expect("strict enc");

        // Interop: V2CodingLaw::Default on V2StreamUep is wire-identical to UepGf8NormCauchy.
        let def_opts = V2Options::default_for(WireProfile::V2StreamUep)
            .expect("def opts")
            .with_window(24)
            .with_packet_bytes(160);
        let nc_opts = def_opts.with_coding_law(V2CodingLaw::UepGf8NormCauchy);
        let mut e_def = StreamV2Encoder::new(&def_opts).expect("e_def");
        let mut d_nc = StreamV2Decoder::new(&nc_opts).expect("d_nc");
        let p0 = make_packet(0, 77, 0xC1);
        let p1 = make_packet(1, 123, 0xC2);
        e_def.add_source(0, UepTier::High, &p0).expect("e0");
        e_def.add_source(1, UepTier::Low, &p1).expect("e1");
        d_nc.add_source(1, UepTier::Low, &p1).expect("d1");
        let ord_h = pack_uep_repair_ord(0, UepDirective::HighOnly).expect("pack h");
        let w0 = e_def.emit_repair(ord_h).expect("emit");
        d_nc.add_repair(0, 1, &w0).expect("add");
        assert_eq!(d_nc.drain_recovered().expect("drain"), vec![(0, UepTier::High, p0)]);

        // PUB-P2-8: SR4 vs SR6 selection via with_uep_sr_degree independent of u_cap.
        let sr4_base = V2Options::default_for(WireProfile::V2StreamUep)
            .expect("sr opts")
            .with_coding_law(V2CodingLaw::UepGf8SrCohort)
            .with_window(24)
            .with_packet_bytes(160);
        assert_eq!(sr4_base.with_uep_sr_degree(5).unwrap_err(), Error::InvalidArgument);
        let sr4_opts = sr4_base
            .with_u_cap(64)
            .with_v_max(64)
            .with_uep_sr_degree(4)
            .expect("sr4");
        let sr6_opts = sr4_base
            .with_u_cap(16)
            .with_v_max(32)
            .with_uep_sr_degree(6)
            .expect("sr6");
        assert_eq!(sr4_opts.attempt(), 4);
        assert_eq!(sr6_opts.attempt(), 6);
        assert!(
            StreamV2Encoder::workspace_bytes(&sr6_opts).expect("ws6")
                > StreamV2Encoder::workspace_bytes(&sr4_opts).expect("ws4")
        );

        let mut enc6 = StreamV2Encoder::new(&sr6_opts).expect("sr6 enc");
        let mut dec6 = StreamV2Decoder::new(&sr6_opts).expect("sr6 dec");
        let dropped = [0u64, 1, 3, 4, 6, 8];
        let pkts: Vec<Vec<u8>> = (0..10u64)
            .map(|s| make_packet(s, 100 + (s as usize) * 5, 0xB0u64 + s))
            .collect();
        for s in 0..10u64 {
            let tr = if s < 3 { UepTier::High } else { UepTier::Low };
            enc6.add_source(s, tr, &pkts[s as usize]).expect("sr6 enc add");
            if !dropped.contains(&s) {
                dec6.add_source(s, tr, &pkts[s as usize]).expect("sr6 dec add");
            }
        }
        let mut got = std::collections::BTreeMap::new();
        for r in 0..6u32 {
            let ord = pack_uep_repair_ord(r, UepDirective::Full).expect("sr6 pack");
            let wire = enc6.emit_repair(ord).expect("sr6 emit");
            dec6.add_repair(u64::from(r), 9, &wire).expect("sr6 add repair");
            for (sq, _tr, pl) in dec6.drain_recovered().expect("sr6 drain") {
                got.insert(sq, pl);
            }
        }
        assert_eq!(got.len(), 6);
        for &sq in &dropped {
            assert_eq!(got.get(&sq).expect("missing sr6 pkt"), &pkts[sq as usize]);
        }
    }
}
