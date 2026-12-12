// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

use std::ffi::c_int;
use std::fmt;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

use crate::error::{Result, ServalError};
use crate::{
    check_abi, reserve_scratch, sys, try_vec_uninit, try_vec_with_capacity, unpack_scratch,
    ClearScratchGuard, FfiScratch, ThreadPool, Tier,
};

/// Maximum accepted Mode 1 source block size `K` (`2^24 - 1 = 16,777,215`).
pub const FOUNTAIN_MAX_K: u32 = sys::SERVAL_FOUNTAIN_MAX_K;

/// Sentinel value selecting empirically calibrated automatic decoder regime thresholds.
pub const FOUNTAIN_AUTO_THRESHOLD: u32 = sys::SERVAL_FOUNTAIN_AUTO_THRESHOLD;

/// Maximum per-handle worker thread count accepted by `FountainConfig::num_threads`.
pub const MAX_THREADS: u32 = sys::SERVAL_MAX_THREADS;

/// Minimum wire size of a Mode 1 self-describing M1-Var compact header (`4` bytes).
pub const FOUNTAIN_HEADER_COMPACT_MIN_BYTES: usize = sys::SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES;

/// Maximum wire size of a Mode 1 self-describing M1-Var compact header (`16` bytes).
pub const FOUNTAIN_HEADER_COMPACT_MAX_BYTES: usize = sys::SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES;

/// Fixed wire size of a Mode 1 M1-S4 session header (`4` bytes: `packet_id` only).
pub const FOUNTAIN_HEADER_SESSION_ID4_BYTES: usize = sys::SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES;

/// Fixed wire size of a Mode 1 M1-B6 session header (`6` bytes: 16-bit `block_id` + `packet_id`).
pub const FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES: usize =
    sys::SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES;

/// Fixed wire size of a Mode 1 M1-B8 session header (`8` bytes: 32-bit `block_id` + `packet_id`).
pub const FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES: usize =
    sys::SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES;

const STACK_PTR_CAP: usize = 64;

/// Native admission rule for one-shot Fountain packet lengths (`serval_c.cpp`
/// `is_valid_fountain_packet_len`): source and Tier-8 repair packets accept `S` or
/// `align_up(S, 4)`; Tier-16/32 repairs require exactly `align_up(S, 4)`.
const fn is_admissible_fountain_packet_len(k: u32, s: usize, id: u32, len: usize) -> bool {
    let wire_aligned = FountainEncoder::max_repair_wire_bytes(s);
    if wire_aligned == 0 {
        return false;
    }
    if id < k || matches!(FountainEncoder::packet_tier(k, id), Some(Tier::Tier8)) {
        len == s || len == wire_aligned
    } else {
        len == wire_aligned
    }
}

#[inline]
const fn next_pow2_u32(v: u32) -> u32 {
    if v <= 1 {
        1
    } else if v > (1u32 << 31) {
        0
    } else {
        1u32 << (32 - (v - 1).leading_zeros())
    }
}

#[inline]
const fn tier_for_coord(coord: u32) -> Tier {
    if coord < (1u32 << 8) {
        Tier::Tier8
    } else if coord < (1u32 << 16) {
        Tier::Tier16
    } else {
        Tier::Tier32
    }
}

/// Decoder regime selected for the most recent Mode 1 decode operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FountainDecodeRegime {
    /// No decode has completed yet (or decoder was reset).
    None,
    /// Zero systematic packets were lost (`e_0 == 0`).
    ZeroLoss,
    /// Small-erasure direct tiled Cauchy matrix multiply.
    RegimeADirect,
    /// Forward residual subtraction fastpath.
    RegimeAResidual,
    /// Dense coset Swap-Ratio `O(D*T + K log K)` solver.
    RegimeBDense,
    /// Sparse subproduct-tree Swap-Ratio `O(k_s log^2 k_s)` solver.
    RegimeCSparse,
    /// Hybrid dense coset + sparse subproduct-tree Swap-Ratio solver.
    RegimeBCHybrid,
}

impl FountainDecodeRegime {
    pub(crate) const fn from_raw(raw: sys::serval_fountain_decode_regime_t) -> Option<Self> {
        match raw {
            sys::SERVAL_FOUNTAIN_REGIME_NONE => Some(Self::None),
            sys::SERVAL_FOUNTAIN_REGIME_ZERO_LOSS => Some(Self::ZeroLoss),
            sys::SERVAL_FOUNTAIN_REGIME_A_DIRECT => Some(Self::RegimeADirect),
            sys::SERVAL_FOUNTAIN_REGIME_A_RESIDUAL => Some(Self::RegimeAResidual),
            sys::SERVAL_FOUNTAIN_REGIME_B_DENSE => Some(Self::RegimeBDense),
            sys::SERVAL_FOUNTAIN_REGIME_C_SPARSE => Some(Self::RegimeCSparse),
            sys::SERVAL_FOUNTAIN_REGIME_BC_HYBRID => Some(Self::RegimeBCHybrid),
            _ => None,
        }
    }

    /// Human-readable static regime name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::ZeroLoss => "ZeroLoss",
            Self::RegimeADirect => "RegimeA_Direct",
            Self::RegimeAResidual => "RegimeA_Residual",
            Self::RegimeBDense => "RegimeB_Dense",
            Self::RegimeCSparse => "RegimeC_Sparse",
            Self::RegimeBCHybrid => "RegimeBC_Hybrid",
        }
    }
}

impl fmt::Display for FountainDecodeRegime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Opt-in persistent workspace cache policy for [`FountainEncoder`].
///
/// All three policies produce bit-identical wire packets for every repair index; they trade
/// persistent RAM footprint against single-packet / sequential emission acceleration caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FountainCachePolicy {
    /// Default policy (~3.01× block RAM): full epoch + DFS + micro-coset caches.
    #[default]
    Full = 0,
    /// Omits the persistent DFS cache (~2.01× block RAM).
    NoDfs = 1,
    /// Polynomial planes + source mask only (~1.004× block RAM).
    Minimal = 2,
}

impl FountainCachePolicy {
    pub(crate) const fn to_raw(self) -> sys::serval_fountain_cache_policy_t {
        match self {
            Self::Full => sys::SERVAL_FOUNTAIN_CACHE_FULL,
            Self::NoDfs => sys::SERVAL_FOUNTAIN_CACHE_NO_DFS,
            Self::Minimal => sys::SERVAL_FOUNTAIN_CACHE_MINIMAL,
        }
    }

    pub(crate) const fn from_raw(raw: sys::serval_fountain_cache_policy_t) -> Option<Self> {
        match raw {
            sys::SERVAL_FOUNTAIN_CACHE_FULL => Some(Self::Full),
            sys::SERVAL_FOUNTAIN_CACHE_NO_DFS => Some(Self::NoDfs),
            sys::SERVAL_FOUNTAIN_CACHE_MINIMAL => Some(Self::Minimal),
            _ => None,
        }
    }

    /// Human-readable static policy name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Full => "Full",
            Self::NoDfs => "NoDfs",
            Self::Minimal => "Minimal",
        }
    }
}

impl fmt::Display for FountainCachePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Memory-vs-speed construction profile for [`FountainRandomRepairIndex`].
///
/// All three modes emit bit-identical wire packets for every repair index; they trade
/// persistent index workspace against per-packet random-access emission latency.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RandomRepairIndexMode {
    /// Balanced speed and workspace footprint (default).
    #[default]
    Balanced = sys::SERVAL_RANDOM_REPAIR_INDEX_BALANCED,
    /// Lowest random-access emission latency at higher persistent workspace size.
    Fast = sys::SERVAL_RANDOM_REPAIR_INDEX_FAST,
    /// Smallest persistent workspace footprint at modest emission latency overhead.
    Compact = sys::SERVAL_RANDOM_REPAIR_INDEX_COMPACT,
}

impl RandomRepairIndexMode {
    pub(crate) const fn to_raw(self) -> sys::serval_random_repair_index_mode_t {
        match self {
            Self::Balanced => sys::SERVAL_RANDOM_REPAIR_INDEX_BALANCED,
            Self::Fast => sys::SERVAL_RANDOM_REPAIR_INDEX_FAST,
            Self::Compact => sys::SERVAL_RANDOM_REPAIR_INDEX_COMPACT,
        }
    }

    pub(crate) const fn from_raw(raw: sys::serval_random_repair_index_mode_t) -> Option<Self> {
        match raw {
            sys::SERVAL_RANDOM_REPAIR_INDEX_BALANCED => Some(Self::Balanced),
            sys::SERVAL_RANDOM_REPAIR_INDEX_FAST => Some(Self::Fast),
            sys::SERVAL_RANDOM_REPAIR_INDEX_COMPACT => Some(Self::Compact),
            _ => None,
        }
    }

    /// Human-readable static mode name matching `serval_random_repair_index_mode_name`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Balanced => "Balanced",
            Self::Fast => "Fast",
            Self::Compact => "Compact",
        }
    }
}

impl fmt::Display for RandomRepairIndexMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Configuration for a [`FountainEncoder`], [`FountainDecoder`], or [`FountainDecodePlan`].
///
/// Encoder and decoder instances maintain completely independent local thread counts
/// (`num_threads`), guaranteeing strict `T_enc != T_dec` wire interoperability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FountainConfig {
    /// Direct Cauchy erasure cutoff (`FOUNTAIN_AUTO_THRESHOLD` = auto, `0` = disabled).
    pub direct_cauchy_max_erasures: u32,
    /// Residual fastpath erasure cutoff (`FOUNTAIN_AUTO_THRESHOLD` = auto, `0` = disabled).
    pub residual_fastpath_max_erasures: u32,
    /// Minimum received repairs in one repair block to treat it as dense (`0` = auto).
    pub dense_block_min_packets: u32,
    /// Threshold for direct tiled Cauchy accumulation of sparse repairs (default `32`).
    pub sparse_direct_max_count: u32,
    /// Encoder micro-coset cache rows for single-packet `emit_repair` (default `16`, `0` = off).
    pub single_emit_cache_rows: u32,
    /// Local worker thread count (`0` or `1` = single-threaded default; `2..=128` = private pool).
    pub num_threads: u32,
    /// Enables opt-in incremental Tier-3 epoch rebasing (`F3-Alt`) on [`FountainEncoder`] to
    /// eliminate epoch-boundary latency cliffs on long-running carousels / data diodes
    /// (default `false`; ignored by [`FountainDecoder`] and [`FountainDecodePlan`]).
    pub incremental_epoch_rebase: bool,
}

impl Default for FountainConfig {
    fn default() -> Self {
        Self {
            direct_cauchy_max_erasures: FOUNTAIN_AUTO_THRESHOLD,
            residual_fastpath_max_erasures: FOUNTAIN_AUTO_THRESHOLD,
            dense_block_min_packets: 0,
            sparse_direct_max_count: 32,
            single_emit_cache_rows: 16,
            num_threads: 1,
            incremental_epoch_rebase: false,
        }
    }
}

impl FountainConfig {
    /// Sets the independent local worker thread count for this codec instance (`0`/`1` = 1T, `2..=128` = pool).
    pub const fn with_threads(mut self, num_threads: u32) -> Self {
        self.num_threads = num_threads;
        self
    }

    /// Sets the direct Cauchy fastpath erasure threshold.
    pub const fn with_direct_cauchy_max_erasures(mut self, max_erasures: u32) -> Self {
        self.direct_cauchy_max_erasures = max_erasures;
        self
    }

    /// Sets the residual fastpath erasure threshold.
    pub const fn with_residual_fastpath_max_erasures(mut self, max_erasures: u32) -> Self {
        self.residual_fastpath_max_erasures = max_erasures;
        self
    }

    /// Sets the dense block minimum packet count (`0` = auto).
    pub const fn with_dense_block_min_packets(mut self, min_packets: u32) -> Self {
        self.dense_block_min_packets = min_packets;
        self
    }

    /// Sets the sparse direct Cauchy cutoff.
    pub const fn with_sparse_direct_max_count(mut self, max_count: u32) -> Self {
        self.sparse_direct_max_count = max_count;
        self
    }

    /// Sets the single-packet repair emission micro-coset cache size (`0` = disabled).
    pub const fn with_single_emit_cache_rows(mut self, rows: u32) -> Self {
        self.single_emit_cache_rows = rows;
        self
    }

    /// Enables or disables opt-in incremental Tier-3 epoch rebasing (`F3-Alt`) on
    /// [`FountainEncoder`] (default `false`).
    ///
    /// Wire packets are bit-identical regardless of this flag; enabling it smooths Tier-3
    /// epoch-boundary rebase latency at the cost of extra persistent encoder workspace.
    pub const fn with_incremental_epoch_rebase(mut self, enable: bool) -> Self {
        self.incremental_epoch_rebase = enable;
        self
    }

    pub(crate) const fn to_raw(self) -> sys::serval_fountain_config_t {
        sys::serval_fountain_config_t {
            direct_cauchy_max_erasures: self.direct_cauchy_max_erasures,
            residual_fastpath_max_erasures: self.residual_fastpath_max_erasures,
            dense_block_min_packets: self.dense_block_min_packets,
            sparse_direct_max_count: self.sparse_direct_max_count,
            single_emit_cache_rows: self.single_emit_cache_rows,
            num_threads: self.num_threads,
        }
    }

    pub(crate) const fn to_raw_rebase(self) -> c_int {
        if self.incremental_epoch_rebase {
            1
        } else {
            0
        }
    }
}

/// Diagnostic snapshot from the most recent [`FountainDecoder`] decode operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FountainDecodeStats {
    /// Decode regime selected.
    pub regime: FountainDecodeRegime,
    /// Highest field tier required (initialized to the decoder's base tier before the first decode;
    /// `None` only if an invalid/unrecognized tier value was returned).
    pub active_tier: Option<Tier>,
    /// Source block size `K`.
    pub k: u32,
    /// Dyadic FFT domain size `T = next_pow2(K)`.
    pub domain_t: u32,
    /// Number of erased systematic packets reconstructed (`e_0`).
    pub lost_source_count: u32,
    /// Number of repair packets consumed (`== lost_source_count`).
    pub repair_used_count: u32,
    /// Number of active dense repair blocks.
    pub dense_block_count: u32,
    /// Number of sparse repair points solved via subproduct tree / direct Cauchy.
    pub sparse_repair_count: u32,
    /// Maximum domain coordinate among packets selected for decode.
    pub max_coord: u32,
}

impl FountainDecodeStats {
    pub(crate) fn from_raw(raw: sys::serval_fountain_decode_stats_t) -> Self {
        Self {
            regime: FountainDecodeRegime::from_raw(raw.regime)
                .unwrap_or(FountainDecodeRegime::None),
            active_tier: Tier::from_raw(raw.active_tier),
            k: raw.k,
            domain_t: raw.domain_t,
            lost_source_count: raw.lost_source_count,
            repair_used_count: raw.repair_used_count,
            dense_block_count: raw.dense_block_count,
            sparse_repair_count: raw.sparse_repair_count,
            max_coord: raw.max_coord,
        }
    }
}

/// Optional compact 16-byte little-endian framing header for Mode 1 packets.
///
/// Fieldwise little-endian encoding guarantees identical wire bytes on both
/// little-endian and big-endian hosts. Use [`Self::new`], [`Self::validate`],
/// [`Self::write_to`], and [`Self::from_slice`] for validated ABI-v1 framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FountainPacketHeader {
    /// Application-defined block identifier.
    pub block_id: u32,
    /// Wire packet ID (`[0, k)` = systematic source; `>= k` = repair with `repair_idx = packet_id - k`).
    pub packet_id: u32,
    /// Source block size `K`.
    pub k: u32,
    /// Original source payload size `S` in bytes (repair wire length may be `align_up(S, 4)` in Tier 2/3).
    pub payload_bytes: u32,
}

impl FountainPacketHeader {
    /// Fixed serialized byte width (`16` bytes).
    pub const ENCODED_BYTES: usize = sys::SERVAL_FOUNTAIN_HEADER_BYTES;

    /// Minimum M1-Var self-describing compact header wire width (`4` bytes).
    pub const COMPACT_MIN_BYTES: usize = FOUNTAIN_HEADER_COMPACT_MIN_BYTES;

    /// Maximum M1-Var self-describing compact header wire width (`16` bytes).
    pub const COMPACT_MAX_BYTES: usize = FOUNTAIN_HEADER_COMPACT_MAX_BYTES;

    /// Fixed M1-S4 session header wire width (`4` bytes).
    pub const SESSION_ID4_BYTES: usize = FOUNTAIN_HEADER_SESSION_ID4_BYTES;

    /// Fixed M1-B6 session header wire width (`6` bytes).
    pub const SESSION_BLK16_ID4_BYTES: usize = FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES;

    /// Fixed M1-B8 session header wire width (`8` bytes).
    pub const SESSION_BLK32_ID4_BYTES: usize = FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES;

    /// Checked constructor validating `k`, `payload_bytes` (`1..=u32::MAX`), and `packet_id`.
    pub fn new(block_id: u32, packet_id: u32, k: u32, payload_bytes: usize) -> Result<Self> {
        if payload_bytes == 0 || payload_bytes > (u32::MAX as usize) {
            return Err(ServalError::InvalidSize);
        }
        let hdr = Self {
            block_id,
            packet_id,
            k,
            payload_bytes: payload_bytes as u32,
        };
        hdr.validate()?;
        Ok(hdr)
    }

    /// Validates structural header fields matching `serval_fountain_header_validate`:
    /// `1 <= k <= FOUNTAIN_MAX_K`, `payload_bytes >= 1` with `align_up(S, 4)` representable
    /// in `usize`, and `packet_id` within the valid `2^32` horizon.
    pub const fn validate(&self) -> Result<()> {
        if self.payload_bytes == 0
            || FountainEncoder::max_repair_wire_bytes(self.payload_bytes as usize) == 0
            || !FountainEncoder::is_valid_packet_id(self.k, self.packet_id)
        {
            return Err(ServalError::InvalidArgument);
        }
        Ok(())
    }

    pub(crate) const fn to_raw(self) -> sys::serval_fountain_packet_header_t {
        sys::serval_fountain_packet_header_t {
            block_id: self.block_id,
            packet_id: self.packet_id,
            k: self.k,
            payload_bytes: self.payload_bytes,
        }
    }

    pub(crate) const fn from_raw(raw: sys::serval_fountain_packet_header_t) -> Self {
        Self {
            block_id: raw.block_id,
            packet_id: raw.packet_id,
            k: raw.k,
            payload_bytes: raw.payload_bytes,
        }
    }

    /// Returns the exact M1-Var compact wire length in `[4, 16]` for leading tag byte `tag`,
    /// or `Ok(0)` if `tag` encodes reserved `k_code == 3`.
    pub fn compact_size_from_tag(tag: u8) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C helper.
        Ok(unsafe { sys::serval_fountain_header_compact_size_from_tag(tag) })
    }

    /// Returns the exact M1-Var compact wire length in `[4, 16]` for this header,
    /// or `Ok(0)` if the header fails structural validation.
    pub fn compact_size(&self) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        // SAFETY: ABI v1 verified; `raw` is valid aligned stack storage.
        Ok(unsafe { sys::serval_fountain_header_compact_size(&raw) })
    }

    /// Serializes this header in canonical minimal M1-Var compact format (`4..=16` bytes) into `out`.
    ///
    /// Returns the exact number of bytes written. On error, `out` is left untouched.
    pub fn write_compact_to(&self, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr` (Stacked Borrows safe);
        // C rejects undersized / empty buffers before writing.
        let st = unsafe {
            sys::serval_fountain_header_serialize_compact(&raw, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Parses and validates a canonical M1-Var compact header from the prefix of `bytes`,
    /// returning `(header, bytes_consumed)`.
    pub fn from_compact_slice(bytes: &[u8]) -> Result<(Self, usize)> {
        check_abi()?;
        let mut raw = sys::serval_fountain_packet_header_t::default();
        let mut consumed: usize = 0;
        // SAFETY: ABI v1 verified; C checks `in_bytes < 4` before reading `bytes.as_ptr()`.
        let st = unsafe {
            sys::serval_fountain_header_deserialize_compact(
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut consumed,
            )
        };
        ServalError::from_status(st)?;
        Ok((Self::from_raw(raw), consumed))
    }

    /// Serializes this header in 4-byte M1-S4 session format (`packet_id` only; `(block_id, k, S)`
    /// known out-of-band) into `out[..4]`.
    pub fn write_session_id4_to(&self, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C validates `out_cap >= 4`.
        let st =
            unsafe { sys::serval_fountain_header_serialize_session_id4(&raw, out_ptr, out_len) };
        ServalError::from_status(st)?;
        Ok(Self::SESSION_ID4_BYTES)
    }

    /// Parses and validates a 4-byte M1-S4 session header using caller-supplied session metadata
    /// `(session_block_id, session_k, session_s)`.
    pub fn from_session_id4_slice(
        bytes: &[u8],
        session_block_id: u32,
        session_k: u32,
        session_s: u32,
    ) -> Result<Self> {
        check_abi()?;
        let mut raw = sys::serval_fountain_packet_header_t::default();
        // SAFETY: ABI v1 verified; C validates `in_bytes >= 4` before reading.
        let st = unsafe {
            sys::serval_fountain_header_deserialize_session_id4(
                bytes.as_ptr(),
                bytes.len(),
                session_block_id,
                session_k,
                session_s,
                &mut raw,
            )
        };
        ServalError::from_status(st)?;
        Ok(Self::from_raw(raw))
    }

    /// Serializes this header in 6-byte M1-B6 session format (16-bit `block_id` + `packet_id`;
    /// requires `block_id <= u16::MAX`, `(k, S)` known out-of-band) into `out[..6]`.
    pub fn write_session_blk16_id4_to(&self, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C validates `out_cap >= 6`.
        let st = unsafe {
            sys::serval_fountain_header_serialize_session_blk16_id4(&raw, out_ptr, out_len)
        };
        ServalError::from_status(st)?;
        Ok(Self::SESSION_BLK16_ID4_BYTES)
    }

    /// Parses and validates a 6-byte M1-B6 session header using session `(session_k, session_s)`.
    pub fn from_session_blk16_id4_slice(
        bytes: &[u8],
        session_k: u32,
        session_s: u32,
    ) -> Result<Self> {
        check_abi()?;
        let mut raw = sys::serval_fountain_packet_header_t::default();
        // SAFETY: ABI v1 verified; C validates `in_bytes >= 6` before reading.
        let st = unsafe {
            sys::serval_fountain_header_deserialize_session_blk16_id4(
                bytes.as_ptr(),
                bytes.len(),
                session_k,
                session_s,
                &mut raw,
            )
        };
        ServalError::from_status(st)?;
        Ok(Self::from_raw(raw))
    }

    /// Serializes this header in 8-byte M1-B8 session format (32-bit `block_id` + `packet_id`;
    /// `(k, S)` known out-of-band) into `out[..8]`.
    pub fn write_session_blk32_id4_to(&self, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C validates `out_cap >= 8`.
        let st = unsafe {
            sys::serval_fountain_header_serialize_session_blk32_id4(&raw, out_ptr, out_len)
        };
        ServalError::from_status(st)?;
        Ok(Self::SESSION_BLK32_ID4_BYTES)
    }

    /// Parses and validates an 8-byte M1-B8 session header using session `(session_k, session_s)`.
    pub fn from_session_blk32_id4_slice(
        bytes: &[u8],
        session_k: u32,
        session_s: u32,
    ) -> Result<Self> {
        check_abi()?;
        let mut raw = sys::serval_fountain_packet_header_t::default();
        // SAFETY: ABI v1 verified; C validates `in_bytes >= 8` before reading.
        let st = unsafe {
            sys::serval_fountain_header_deserialize_session_blk32_id4(
                bytes.as_ptr(),
                bytes.len(),
                session_k,
                session_s,
                &mut raw,
            )
        };
        ServalError::from_status(st)?;
        Ok(Self::from_raw(raw))
    }

    /// Raw unchecked little-endian packing of all four `u32` fields (endian-independent).
    ///
    /// Does not validate header fields; call [`Self::validate`] or [`Self::write_to`] for
    /// validated ABI-v1 wire framing.
    pub const fn to_le_bytes(&self) -> [u8; Self::ENCODED_BYTES] {
        let b0 = self.block_id.to_le_bytes();
        let b1 = self.packet_id.to_le_bytes();
        let b2 = self.k.to_le_bytes();
        let b3 = self.payload_bytes.to_le_bytes();
        [
            b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3], b2[0], b2[1], b2[2], b2[3],
            b3[0], b3[1], b3[2], b3[3],
        ]
    }

    /// Raw unchecked little-endian unpacking of 16 bytes (endian-independent).
    ///
    /// Does not validate header fields; call [`Self::validate`] or [`Self::from_slice`] for
    /// validated ABI-v1 wire framing.
    pub const fn from_le_bytes(bytes: [u8; Self::ENCODED_BYTES]) -> Self {
        Self {
            block_id: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            packet_id: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            k: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            payload_bytes: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        }
    }

    /// Validates `out.len() >= 16` (`InvalidSize`) and structural header fields (`InvalidArgument`)
    /// before writing 16 little-endian bytes into `out[..16]`.
    pub fn write_to(&self, out: &mut [u8]) -> Result<usize> {
        if out.len() < Self::ENCODED_BYTES {
            return Err(ServalError::InvalidSize);
        }
        self.validate()?;
        out[..Self::ENCODED_BYTES].copy_from_slice(&self.to_le_bytes());
        Ok(Self::ENCODED_BYTES)
    }

    /// Parses and validates a 16-byte little-endian header from the prefix of `bytes`.
    ///
    /// Returns [`ServalError::InvalidSize`] if `bytes.len() < 16`, or
    /// [`ServalError::InvalidArgument`] if structural fields are invalid.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < Self::ENCODED_BYTES {
            return Err(ServalError::InvalidSize);
        }
        let mut arr = [0u8; Self::ENCODED_BYTES];
        arr.copy_from_slice(&bytes[..Self::ENCODED_BYTES]);
        let hdr = Self::from_le_bytes(arr);
        hdr.validate()?;
        Ok(hdr)
    }
}

/// Owned RAII wrapper around `serval_fountain_encoder_t`, shared cleanly by mutable
/// [`FountainEncoder`] (`Send + !Sync`) and finalized immutable [`SharedFountainEncoder`]
/// (`Send + Sync`) so ownership transitions require zero `ManuallyDrop`/`mem::forget` tricks.
struct RawFountainEncoder(NonNull<sys::serval_fountain_encoder_t>);

impl Drop for RawFountainEncoder {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by a `serval_fountain_encoder_create*` entrypoint and is
        // exclusively owned by this RAII wrapper until `Drop` runs exactly once.
        let _ = unsafe { sys::serval_fountain_encoder_destroy(self.0.as_ptr()) };
    }
}

impl RawFountainEncoder {
    #[inline]
    fn as_ptr(&self) -> *mut sys::serval_fountain_encoder_t {
        self.0.as_ptr()
    }

    #[inline]
    fn as_const_ptr(&self) -> *const sys::serval_fountain_encoder_t {
        self.0.as_ptr().cast_const()
    }

    fn finalized(&self) -> bool {
        // SAFETY: Live handle; callers guarantee no concurrent mutation (`!Sync` or finalized `Sync`).
        unsafe { sys::serval_fountain_encoder_finalized(self.as_const_ptr()) != 0 }
    }

    fn source_count(&self) -> u32 {
        // SAFETY: Live handle; read-only accessor.
        unsafe { sys::serval_fountain_encoder_source_count(self.as_const_ptr()) }
    }

    fn domain_size(&self) -> u32 {
        // SAFETY: Live handle; read-only accessor.
        unsafe { sys::serval_fountain_encoder_domain_size(self.as_const_ptr()) }
    }

    fn packet_bytes(&self) -> usize {
        // SAFETY: Live handle; read-only accessor.
        unsafe { sys::serval_fountain_encoder_packet_bytes(self.as_const_ptr()) }
    }

    fn added_source_count(&self) -> u32 {
        // SAFETY: Live handle; read-only accessor.
        unsafe { sys::serval_fountain_encoder_added_source_count(self.as_const_ptr()) }
    }

    fn base_tier(&self) -> Option<Tier> {
        // SAFETY: Live handle; read-only accessor.
        Tier::from_raw(unsafe { sys::serval_fountain_encoder_base_tier(self.as_const_ptr()) })
    }

    fn active_tier(&self) -> Option<Tier> {
        // SAFETY: Live handle; read-only accessor.
        Tier::from_raw(unsafe { sys::serval_fountain_encoder_active_tier(self.as_const_ptr()) })
    }

    fn emitted_repairs(&self) -> u64 {
        // SAFETY: Live handle; read-only accessor.
        unsafe { sys::serval_fountain_encoder_emitted_repairs(self.as_const_ptr()) }
    }

    fn num_threads(&self) -> u32 {
        // SAFETY: Live handle; read-only accessor.
        unsafe { sys::serval_fountain_encoder_num_threads(self.as_const_ptr()) }
    }

    fn cache_policy(&self) -> Result<FountainCachePolicy> {
        let mut raw: sys::serval_fountain_cache_policy_t = 0;
        // SAFETY: Live handle and valid aligned stack output slot.
        let st =
            unsafe { sys::serval_fountain_encoder_cache_policy(self.as_const_ptr(), &mut raw) };
        ServalError::from_status(st)?;
        FountainCachePolicy::from_raw(raw).ok_or(ServalError::InternalError)
    }

    fn incremental_epoch_rebase(&self) -> bool {
        // SAFETY: Live handle; read-only accessor.
        unsafe { sys::serval_fountain_encoder_incremental_epoch_rebase(self.as_const_ptr()) != 0 }
    }

    fn emit_repair_const_into(
        &self,
        repair_idx: u32,
        out: &mut [u8],
        scratch: Option<&mut [u8]>,
    ) -> Result<usize> {
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let wire = FountainEncoder::repair_wire_bytes_for_index(s, k, repair_idx);
        if wire == 0 {
            return Err(ServalError::CapacityExceeded);
        }
        let out_len = out.len();
        if out_len < wire || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out.as_mut_ptr();
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut written: usize = 0;
        // SAFETY: `self` is a live handle with no concurrent mutation; `out` and optional `scratch`
        // are exclusively borrowed and mutually disjoint; `out_len` was read before `out_ptr`.
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair_const(
                self.as_const_ptr(),
                repair_idx,
                out_ptr,
                out_len,
                &mut written,
                sc_ptr,
                sc_len,
            )
        };
        ServalError::from_status(st)?;
        if written != wire || written > out_len {
            return Err(ServalError::InternalError);
        }
        Ok(written)
    }

    fn emit_repair_const(&self, repair_idx: u32, scratch: Option<&mut [u8]>) -> Result<Vec<u8>> {
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let wire = FountainEncoder::repair_wire_bytes_for_index(s, k, repair_idx);
        if wire == 0 {
            return Err(ServalError::CapacityExceeded);
        }
        if let Some(b) = scratch.as_deref() {
            // SAFETY: Handle is live (ABI v1 already verified); pure value-argument sizing helper.
            let req = unsafe { sys::serval_fountain_encoder_const_emit_scratch_bytes(k, s, 1) };
            if req == 0 {
                return Err(ServalError::InvalidSize);
            }
            if b.len() < req {
                return Err(ServalError::WorkspaceTooSmall);
            }
        }
        let mut buf = try_vec_uninit(wire)?;
        let out_ptr = buf.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut written: usize = 0;
        // SAFETY: `out_ptr` addresses `wire` bytes of owned unaliased spare capacity; `scratch`
        // (if `Some`) is exclusively borrowed and disjoint from `buf` and `self`.
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair_const(
                self.as_const_ptr(),
                repair_idx,
                out_ptr,
                wire,
                &mut written,
                sc_ptr,
                sc_len,
            )
        };
        ServalError::from_status(st)?;
        if written != wire || written > buf.capacity() {
            return Err(ServalError::InternalError);
        }
        // SAFETY: Native success initialized exactly `written == wire <= capacity` bytes.
        unsafe { buf.set_len(written) };
        Ok(buf)
    }

    /// Shared lock-free const scatter emitter (on-stack for `count <= 64`, fallible temporary
    /// Vec above `64` since `&self` may run concurrently across threads).
    ///
    /// # Safety
    /// For every `i < count`, `row(i)` must return a writable pointer valid for the returned
    /// capacity for the full call, pairwise disjoint and disjoint from `out_written` (`count`
    /// slots) and `scratch`. For `EmitKind::Set(ids)`, `ids.len() == count`.
    unsafe fn emit_scatter_const_raw(
        &self,
        kind: EmitKind<'_>,
        count: u32,
        mut row: impl FnMut(usize) -> (*mut u8, usize),
        out_written: *mut usize,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        let raw = self.as_const_ptr();
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let call = |ptrs: *const *mut u8, caps: *const usize| -> sys::serval_status_t {
            // SAFETY: Caller contract; `pool` (if `Some`) and `scratch` (if `Some`) stay borrowed
            // for the entire synchronous native call.
            unsafe {
                match kind {
                    EmitKind::Batch(start) => sys::serval_fountain_encoder_emit_repair_batch_const(
                        raw,
                        start,
                        count,
                        ptrs,
                        caps,
                        out_written,
                        pool_ptr,
                        sc_ptr,
                        sc_len,
                    ),
                    EmitKind::Set(ids) => sys::serval_fountain_encoder_emit_repair_set_const(
                        raw,
                        ids.as_ptr(),
                        count,
                        ptrs,
                        caps,
                        out_written,
                        pool_ptr,
                        sc_ptr,
                        sc_len,
                    ),
                }
            }
        };
        let n = count as usize;
        if n <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            let mut caps = [0usize; STACK_PTR_CAP];
            for i in 0..n {
                let (p, c) = row(i);
                ptrs[i] = p;
                caps[i] = c;
            }
            ServalError::from_status(call(ptrs.as_ptr(), caps.as_ptr()))
        } else {
            let mut ptrs = try_vec_with_capacity::<*mut u8>(n)?;
            let mut caps = try_vec_with_capacity::<usize>(n)?;
            for i in 0..n {
                let (p, c) = row(i);
                ptrs.push(p);
                caps.push(c);
            }
            ServalError::from_status(call(ptrs.as_ptr(), caps.as_ptr()))
        }
    }

    fn emit_repair_batch_const_into(
        &self,
        start_repair_idx: u32,
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        if outputs.len() != out_written.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count = u32::try_from(outputs.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
            let (sc_ptr, sc_len) = unpack_scratch(scratch);
            // SAFETY: Zero-count call with NULL output arrays validates finalized state & scratch.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_batch_const(
                    self.as_const_ptr(),
                    start_repair_idx,
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                )
            };
            return ServalError::from_status(st);
        }
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let max_repairs = FountainEncoder::max_repair_count(k);
        if u64::from(start_repair_idx) + u64::from(count) > u64::from(max_repairs) {
            return Err(ServalError::CapacityExceeded);
        }
        for (i, slice) in outputs.iter().enumerate() {
            let wire =
                FountainEncoder::repair_wire_bytes_for_index(s, k, start_repair_idx + (i as u32));
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            if slice.len() < wire {
                return Err(ServalError::InvalidSize);
            }
        }
        let written_ptr = out_written.as_mut_ptr();
        let row = |i: usize| {
            let sl: &mut [u8] = &mut *outputs[i];
            let cap = sl.len();
            (sl.as_mut_ptr(), cap)
        };
        // SAFETY: Mutually disjoint exclusive slices, validated capacities, `len()` before `as_mut_ptr()`.
        unsafe {
            self.emit_scatter_const_raw(
                EmitKind::Batch(start_repair_idx),
                count,
                row,
                written_ptr,
                pool,
                scratch,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_repair_batch_flat_const_into(
        &self,
        start_repair_idx: u32,
        count: u32,
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        if out_written.len() != (count as usize) {
            return Err(ServalError::InvalidArgument);
        }
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        if count == 0 {
            // SAFETY: Zero-count call with NULL arrays validates finalized state & scratch.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_batch_contiguous_const(
                    self.as_const_ptr(),
                    start_repair_idx,
                    0,
                    ptr::null_mut(),
                    0,
                    row_stride,
                    ptr::null_mut(),
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                )
            };
            return ServalError::from_status(st);
        }
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let max_repairs = FountainEncoder::max_repair_count(k);
        if u64::from(start_repair_idx) + u64::from(count) > u64::from(max_repairs) {
            return Err(ServalError::CapacityExceeded);
        }
        let eff_stride = if row_stride == 0 {
            FountainEncoder::max_repair_wire_bytes(s)
        } else {
            row_stride
        };
        let last_wire =
            FountainEncoder::repair_wire_bytes_for_index(s, k, start_repair_idx + (count - 1));
        if eff_stride == 0 || last_wire == 0 || eff_stride < last_wire {
            return Err(ServalError::InvalidSize);
        }
        let required = ((count as usize) - 1)
            .checked_mul(eff_stride)
            .and_then(|off| off.checked_add(last_wire))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();
        // SAFETY: `out_flat`, `out_written`, and optional `scratch` are disjoint exclusive borrows;
        // `out_len` was read before `out_ptr` and covers all `count` rows.
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair_batch_contiguous_const(
                self.as_const_ptr(),
                start_repair_idx,
                count,
                out_ptr,
                out_len,
                row_stride,
                out_written.as_mut_ptr(),
                pool_ptr,
                sc_ptr,
                sc_len,
            )
        };
        ServalError::from_status(st)
    }

    fn emit_repair_batch_const(
        &self,
        start_repair_idx: u32,
        count: u32,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<Vec<u8>>> {
        if count == 0 {
            self.emit_repair_batch_flat_const_into(
                start_repair_idx,
                0,
                &mut [],
                0,
                &mut [],
                pool,
                scratch,
            )?;
            return Ok(Vec::new());
        }
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let max_repairs = FountainEncoder::max_repair_count(k);
        if u64::from(start_repair_idx) + u64::from(count) > u64::from(max_repairs) {
            return Err(ServalError::CapacityExceeded);
        }
        if let Some(b) = scratch.as_deref() {
            let eff_threads = pool.map_or(1, ThreadPool::num_threads);
            // SAFETY: Handle is live (ABI v1 already verified); pure value-argument sizing helper.
            let req = unsafe {
                sys::serval_fountain_encoder_const_emit_batch_scratch_bytes(
                    k,
                    s,
                    count,
                    eff_threads,
                )
            };
            if req == 0 {
                return Err(ServalError::InvalidSize);
            }
            if b.len() < req {
                return Err(ServalError::WorkspaceTooSmall);
            }
        }
        let count_usize = usize::try_from(count).map_err(|_| ServalError::InvalidSize)?;
        let wire_of = |i: usize| {
            FountainEncoder::repair_wire_bytes_for_index(s, k, start_repair_idx + i as u32)
        };
        let mut rows = try_vec_with_capacity::<Vec<u8>>(count_usize)?;
        for i in 0..count_usize {
            let wire = wire_of(i);
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            rows.push(try_vec_uninit(wire)?);
        }
        let mut written = try_vec_with_capacity::<usize>(count_usize)?;
        written.resize(count_usize, 0);
        let written_ptr = written.as_mut_ptr();
        let row = |i: usize| {
            (
                rows[i].spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                wire_of(i),
            )
        };
        // SAFETY: Distinct owned unaliased rows with capacity `>= wire_of(i)`.
        unsafe {
            self.emit_scatter_const_raw(
                EmitKind::Batch(start_repair_idx),
                count,
                row,
                written_ptr,
                pool,
                scratch,
            )?;
        }
        FountainEncoder::finish_owned_rows(rows, &written, wire_of)
    }

    fn emit_repair_set_const_into(
        &self,
        repair_indices: &[u32],
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        if repair_indices.len() != outputs.len() || outputs.len() != out_written.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count =
            u32::try_from(repair_indices.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
            let (sc_ptr, sc_len) = unpack_scratch(scratch);
            // SAFETY: Zero-count set with NULL arrays validates finalized state & scratch.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_set_const(
                    self.as_const_ptr(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                )
            };
            return ServalError::from_status(st);
        }
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        for (&r_idx, slice) in repair_indices.iter().zip(outputs.iter()) {
            let wire = FountainEncoder::repair_wire_bytes_for_index(s, k, r_idx);
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            if slice.len() < wire {
                return Err(ServalError::InvalidSize);
            }
        }
        let written_ptr = out_written.as_mut_ptr();
        let row = |i: usize| {
            let sl: &mut [u8] = &mut *outputs[i];
            let cap = sl.len();
            (sl.as_mut_ptr(), cap)
        };
        // SAFETY: Mutually disjoint exclusive slices, validated capacities, `len()` before `as_mut_ptr()`.
        unsafe {
            self.emit_scatter_const_raw(
                EmitKind::Set(repair_indices),
                count,
                row,
                written_ptr,
                pool,
                scratch,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_repair_set_flat_const_into(
        &self,
        repair_indices: &[u32],
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        if repair_indices.len() != out_written.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count =
            u32::try_from(repair_indices.len()).map_err(|_| ServalError::InvalidArgument)?;
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        if count == 0 {
            // SAFETY: Zero-count set with NULL arrays validates finalized state & scratch.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_set_contiguous_const(
                    self.as_const_ptr(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    row_stride,
                    ptr::null_mut(),
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                )
            };
            return ServalError::from_status(st);
        }
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let eff_stride = if row_stride == 0 {
            FountainEncoder::max_repair_wire_bytes(s)
        } else {
            row_stride
        };
        if eff_stride == 0 {
            return Err(ServalError::InvalidSize);
        }
        let mut last_wire = 0usize;
        for &r_idx in repair_indices {
            let wire = FountainEncoder::repair_wire_bytes_for_index(s, k, r_idx);
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            if eff_stride < wire {
                return Err(ServalError::InvalidSize);
            }
            last_wire = wire;
        }
        let required = (repair_indices.len() - 1)
            .checked_mul(eff_stride)
            .and_then(|off| off.checked_add(last_wire))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();
        // SAFETY: Disjoint slices, validated stride/bounds, `out_len` read before `out_ptr`.
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair_set_contiguous_const(
                self.as_const_ptr(),
                repair_indices.as_ptr(),
                count,
                out_ptr,
                out_len,
                row_stride,
                out_written.as_mut_ptr(),
                pool_ptr,
                sc_ptr,
                sc_len,
            )
        };
        ServalError::from_status(st)
    }

    fn emit_repair_set_const(
        &self,
        repair_indices: &[u32],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<Vec<u8>>> {
        if repair_indices.is_empty() {
            self.emit_repair_set_flat_const_into(&[], &mut [], 0, &mut [], pool, scratch)?;
            return Ok(Vec::new());
        }
        u32::try_from(repair_indices.len()).map_err(|_| ServalError::InvalidArgument)?;
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        for &r_idx in repair_indices {
            if FountainEncoder::repair_wire_bytes_for_index(s, k, r_idx) == 0 {
                return Err(ServalError::CapacityExceeded);
            }
        }
        let n = repair_indices.len();
        let count = n as u32;
        if let Some(b) = scratch.as_deref() {
            let eff_threads = pool.map_or(1, ThreadPool::num_threads);
            // SAFETY: Handle is live (ABI v1 already verified); pure value-argument sizing helper.
            let req = unsafe {
                sys::serval_fountain_encoder_const_emit_set_scratch_bytes(k, s, count, eff_threads)
            };
            if req == 0 {
                return Err(ServalError::InvalidSize);
            }
            if b.len() < req {
                return Err(ServalError::WorkspaceTooSmall);
            }
        }
        let wire_of =
            |i: usize| FountainEncoder::repair_wire_bytes_for_index(s, k, repair_indices[i]);
        let mut rows = try_vec_with_capacity::<Vec<u8>>(n)?;
        for i in 0..n {
            rows.push(try_vec_uninit(wire_of(i))?);
        }
        let mut written = try_vec_with_capacity::<usize>(n)?;
        written.resize(n, 0);
        let written_ptr = written.as_mut_ptr();
        let row = |i: usize| {
            (
                rows[i].spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                wire_of(i),
            )
        };
        // SAFETY: Distinct owned unaliased rows with capacity `>= wire_of(i)`.
        unsafe {
            self.emit_scatter_const_raw(
                EmitKind::Set(repair_indices),
                count,
                row,
                written_ptr,
                pool,
                scratch,
            )?;
        }
        FountainEncoder::finish_owned_rows(rows, &written, wire_of)
    }
}

/// Mode 1 horizon-free exact-MDS block fountain encoder.
///
/// Exclusively owns its native codec state, workspaces, scratch arenas, and optional
/// private worker pool (or intrusive reference to a shared [`ThreadPool`]). Safe to move
/// between threads ([`Send`]), and intentionally **not [`Sync`]** because internal buffers
/// are mutated during encoding and stateful emission.
///
/// Once finalized (via [`Self::encode_block`], [`Self::encode_block_flat`],
/// [`Self::encode_block_strided`], or [`Self::finalize_source`]), call [`Self::into_shared`]
/// to obtain a lock-free [`SharedFountainEncoder`] (`Send + Sync`) for multi-threaded `const`
/// repair emission, and [`SharedFountainEncoder::into_encoder`] to reclaim mutable ownership.
pub struct FountainEncoder {
    inner: RawFountainEncoder,
    /// Reusable pointer/capacity tables for scatter batches above the on-stack fast path.
    scratch: FfiScratch,
}

/// Which native scatter emitter a shared emission core should invoke.
#[derive(Clone, Copy)]
enum EmitKind<'a> {
    Batch(u32),
    Set(&'a [u32]),
}

// SAFETY: Each `serval_fountain_encoder_t` exclusively owns its codec state, workspaces,
// scratch arenas, and optional private thread pool (or intrusive shared-pool reference) with
// zero per-handle TLS. Because `FountainEncoder` is `!Sync`, no two threads can access it
// concurrently; moving ownership across threads and destroying it on another thread is sound.
unsafe impl Send for FountainEncoder {}

impl fmt::Debug for FountainEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FountainEncoder")
            .field("k", &self.source_count())
            .field("domain_size", &self.domain_size())
            .field("packet_bytes", &self.packet_bytes())
            .field("finalized", &self.finalized())
            .field("active_tier", &self.active_tier())
            .field("cache_policy", &self.cache_policy().ok())
            .field("incremental_epoch_rebase", &self.incremental_epoch_rebase())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

/// Immutable, finalized Mode 1 fountain encoder safe to share lock-free across threads (`Send + Sync`).
///
/// Construct from a finalized [`FountainEncoder`] via [`FountainEncoder::into_shared`], share
/// across threads via `&SharedFountainEncoder` (e.g., `std::thread::scope`) or
/// `Arc<SharedFountainEncoder>`, and optionally reclaim exclusive mutable ownership via
/// [`Self::into_encoder`] once all shared borrows end.
///
/// Every `emit_*_const*` method reads ONLY immutable finalized polynomial planes and never
/// mutates internal encoder caches, [`Self::active_tier`], or [`Self::emitted_repairs`].
pub struct SharedFountainEncoder {
    inner: RawFountainEncoder,
}

// SAFETY: `RawFountainEncoder` exclusively owns its native `serval_fountain_encoder_t` with zero
// per-handle TLS; transferring ownership across threads and dropping on another thread is sound.
unsafe impl Send for SharedFountainEncoder {}

// SAFETY: `SharedFountainEncoder` can only be constructed after finalization succeeds
// (`serval_fountain_encoder_finalized(raw) != 0`), and exposes strictly
// `serval_fountain_encoder_emit_*_const` calls and read-only const getters (`serval_c.h`). No
// `&self` method mutates the C handle, and `into_encoder(self)` / `Drop` require exclusive
// ownership, statically preventing concurrent mutation or destruction while any `&self` exists.
unsafe impl Sync for SharedFountainEncoder {}

impl fmt::Debug for SharedFountainEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedFountainEncoder")
            .field("k", &self.source_count())
            .field("domain_size", &self.domain_size())
            .field("packet_bytes", &self.packet_bytes())
            .field("base_tier", &self.base_tier())
            .field("active_tier", &self.active_tier())
            .field("cache_policy", &self.cache_policy().ok())
            .field("incremental_epoch_rebase", &self.incremental_epoch_rebase())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl TryFrom<FountainEncoder> for SharedFountainEncoder {
    type Error = ServalError;

    fn try_from(encoder: FountainEncoder) -> Result<Self> {
        encoder.into_shared()
    }
}

impl From<SharedFountainEncoder> for FountainEncoder {
    fn from(shared: SharedFountainEncoder) -> Self {
        shared.into_encoder()
    }
}

impl SharedFountainEncoder {
    /// Reclaims exclusive mutable [`FountainEncoder`] ownership (preserving all warmed C caches,
    /// attached shared [`ThreadPool`], and counters) once all shared references have ended.
    pub fn into_encoder(self) -> FountainEncoder {
        FountainEncoder {
            inner: self.inner,
            scratch: FfiScratch::default(),
        }
    }

    /// Lock-free single repair emission into caller buffer `out` (`scratch == None` auto-allocates
    /// call-scoped scratch; `Some(buf)` performs zero heap allocations when sized via
    /// [`FountainEncoder::const_emit_scratch_bytes`]).
    pub fn emit_repair_const_into(
        &self,
        repair_idx: u32,
        out: &mut [u8],
        scratch: Option<&mut [u8]>,
    ) -> Result<usize> {
        self.inner.emit_repair_const_into(repair_idx, out, scratch)
    }

    /// Lock-free single repair emission returning an owned `Vec<u8>` of exact wire length.
    pub fn emit_repair_const(
        &self,
        repair_idx: u32,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<u8>> {
        self.inner.emit_repair_const(repair_idx, scratch)
    }

    /// Lock-free consecutive batch emission into disjoint caller slices.
    ///
    /// Uses `pool` if `Some` (otherwise strictly 1T, never borrowing the encoder's private/attached
    /// pool). Performs zero Rust heap allocations for `outputs.len() <= 64`; for zero Rust heap
    /// allocations at arbitrary batch sizes, use [`Self::emit_repair_batch_flat_const_into`].
    pub fn emit_repair_batch_const_into(
        &self,
        start_repair_idx: u32,
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner.emit_repair_batch_const_into(
            start_repair_idx,
            outputs,
            out_written,
            pool,
            scratch,
        )
    }

    /// Lock-free consecutive batch emission into a contiguous slab (`row_stride == 0` defaults to
    /// `max_repair_wire_bytes(S)`). Performs zero Rust heap allocations at all batch sizes (and
    /// zero native heap allocations when `scratch` is sized via
    /// [`FountainEncoder::const_emit_batch_scratch_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_repair_batch_flat_const_into(
        &self,
        start_repair_idx: u32,
        count: u32,
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner.emit_repair_batch_flat_const_into(
            start_repair_idx,
            count,
            out_flat,
            row_stride,
            out_written,
            pool,
            scratch,
        )
    }

    /// Lock-free consecutive batch emission returning `count` owned `Vec<u8>` payloads.
    pub fn emit_repair_batch_const(
        &self,
        start_repair_idx: u32,
        count: u32,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<Vec<u8>>> {
        self.inner
            .emit_repair_batch_const(start_repair_idx, count, pool, scratch)
    }

    /// Lock-free arbitrary repair-set emission into disjoint caller slices.
    ///
    /// Performs zero Rust heap allocations for `repair_indices.len() <= 64`; for zero Rust heap
    /// allocations at arbitrary set sizes, use [`Self::emit_repair_set_flat_const_into`].
    pub fn emit_repair_set_const_into(
        &self,
        repair_indices: &[u32],
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner
            .emit_repair_set_const_into(repair_indices, outputs, out_written, pool, scratch)
    }

    /// Lock-free arbitrary repair-set emission into a contiguous slab (`row_stride == 0` defaults
    /// to `max_repair_wire_bytes(S)`). Performs zero Rust heap allocations at all set sizes (and
    /// zero native heap allocations when `scratch` is sized via
    /// [`FountainEncoder::const_emit_set_scratch_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_repair_set_flat_const_into(
        &self,
        repair_indices: &[u32],
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner.emit_repair_set_flat_const_into(
            repair_indices,
            out_flat,
            row_stride,
            out_written,
            pool,
            scratch,
        )
    }

    /// Lock-free arbitrary repair-set emission returning owned `Vec<u8>` payloads.
    pub fn emit_repair_set_const(
        &self,
        repair_indices: &[u32],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<Vec<u8>>> {
        self.inner
            .emit_repair_set_const(repair_indices, pool, scratch)
    }

    /// Always `true` for a [`SharedFountainEncoder`].
    pub fn finalized(&self) -> bool {
        self.inner.finalized()
    }

    /// Configured source block size `K`.
    pub fn source_count(&self) -> u32 {
        self.inner.source_count()
    }

    /// Dyadic FFT domain size `T = next_pow2(K)`.
    pub fn domain_size(&self) -> u32 {
        self.inner.domain_size()
    }

    /// Configured original source packet size `S` in bytes.
    pub fn packet_bytes(&self) -> usize {
        self.inner.packet_bytes()
    }

    /// Number of source packets ingested before finalization.
    pub fn added_source_count(&self) -> u32 {
        self.inner.added_source_count()
    }

    /// Base field tier determined by `K`.
    pub fn base_tier(&self) -> Option<Tier> {
        self.inner.base_tier()
    }

    /// Highest field tier activated by prior mutable emissions (never modified by `const` calls).
    pub fn active_tier(&self) -> Option<Tier> {
        self.inner.active_tier()
    }

    /// Total number of mutable repairs emitted before sharing (never modified by `const` calls).
    pub fn emitted_repairs(&self) -> u64 {
        self.inner.emitted_repairs()
    }

    /// Active persistent cache policy of the underlying encoder.
    pub fn cache_policy(&self) -> Result<FountainCachePolicy> {
        self.inner.cache_policy()
    }

    /// Returns `true` if incremental Tier-3 epoch rebasing (`F3-Alt`) is enabled on this encoder.
    pub fn incremental_epoch_rebase(&self) -> bool {
        self.inner.incremental_epoch_rebase()
    }

    /// Effective worker thread count configured on the underlying encoder.
    pub fn num_threads(&self) -> u32 {
        self.inner.num_threads()
    }
}

impl FountainEncoder {
    /// Returns the dyadic FFT domain size `T = next_pow2(k)`, or `0` if `k` is invalid.
    pub const fn domain_size_for(k: u32) -> u32 {
        if k == 0 || k > FOUNTAIN_MAX_K {
            0
        } else {
            next_pow2_u32(k)
        }
    }

    /// Returns the exact number of valid 0-based repair indices (`2^32 - next_pow2(k)`), or `0` if `k` is invalid.
    pub const fn max_repair_count(k: u32) -> u32 {
        let t = Self::domain_size_for(k);
        if t == 0 {
            0
        } else {
            ((1u64 << 32) - (t as u64)) as u32
        }
    }

    /// Returns `true` if `packet_id` refers to a systematic source packet (`packet_id < k`).
    pub const fn is_source_packet(k: u32, packet_id: u32) -> bool {
        k > 0 && k <= FOUNTAIN_MAX_K && packet_id < k
    }

    /// Returns `true` if `packet_id` is a valid source or repair wire ID for block size `k`.
    pub const fn is_valid_packet_id(k: u32, packet_id: u32) -> bool {
        if k == 0 || k > FOUNTAIN_MAX_K {
            return false;
        }
        if packet_id < k {
            return true;
        }
        (packet_id - k) < Self::max_repair_count(k)
    }

    /// Maps a 0-based `repair_idx` to its wire `packet_id = k + repair_idx`, or `None` if out of range.
    pub const fn repair_packet_id(k: u32, repair_idx: u32) -> Option<u32> {
        if k == 0 || k > FOUNTAIN_MAX_K || repair_idx >= Self::max_repair_count(k) {
            None
        } else {
            Some(((k as u64) + (repair_idx as u64)) as u32)
        }
    }

    /// Maps a 0-based `repair_idx` to its field evaluation coordinate `T + repair_idx`, or `None` if out of range.
    pub const fn repair_coord(k: u32, repair_idx: u32) -> Option<u32> {
        let t = Self::domain_size_for(k);
        if t == 0 || repair_idx >= Self::max_repair_count(k) {
            None
        } else {
            Some(((t as u64) + (repair_idx as u64)) as u32)
        }
    }

    /// Maps a wire `packet_id` to its exact `GF(2^32)` evaluation coordinate in `[0, 2^32 - 1]`, or `None` if invalid.
    pub const fn packet_id_to_coord(k: u32, packet_id: u32) -> Option<u32> {
        if k == 0 || k > FOUNTAIN_MAX_K {
            return None;
        }
        if packet_id < k {
            return Some(packet_id);
        }
        let t = next_pow2_u32(k) as u64;
        let r_idx = (packet_id - k) as u64;
        let coord = t + r_idx;
        if coord >= (1u64 << 32) {
            None
        } else {
            Some(coord as u32)
        }
    }

    /// Returns the field tier for `(k, packet_id)`, or `None` if `(k, packet_id)` is invalid.
    pub const fn packet_tier(k: u32, packet_id: u32) -> Option<Tier> {
        let coord = match Self::packet_id_to_coord(k, packet_id) {
            Some(c) => c,
            None => return None,
        };
        let base = if k <= 1 {
            Tier::Tier8
        } else {
            tier_for_coord(next_pow2_u32(k) - 1)
        };
        let c_tier = tier_for_coord(coord);
        if (c_tier as u8) > (base as u8) {
            Some(c_tier)
        } else {
            Some(base)
        }
    }

    /// Maximum wire payload size of any repair packet for source packet size `packet_bytes` (`align_up(S, 4)`), or `0` on overflow/zero.
    pub const fn max_repair_wire_bytes(packet_bytes: usize) -> usize {
        if packet_bytes == 0 || packet_bytes > (usize::MAX - 3) {
            0
        } else {
            (packet_bytes + 3) & !3
        }
    }

    /// Exact canonical wire payload size for `packet_id` (`S` for source / Tier-8 repair; `align_up(S, 4)` for Tier-16/32 repair; `0` if invalid).
    pub const fn packet_wire_bytes(packet_bytes: usize, k: u32, packet_id: u32) -> usize {
        if packet_bytes == 0 || packet_bytes > (usize::MAX - 3) {
            return 0;
        }
        let tier = match Self::packet_tier(k, packet_id) {
            Some(t) => t,
            None => return 0,
        };
        if packet_id < k {
            packet_bytes
        } else {
            match tier {
                Tier::Tier8 => packet_bytes,
                Tier::Tier16 | Tier::Tier32 => (packet_bytes + 3) & !3,
            }
        }
    }

    /// Exact canonical wire payload size for 0-based `repair_idx` (`0` if invalid or overflow).
    pub const fn repair_wire_bytes_for_index(
        packet_bytes: usize,
        k: u32,
        repair_idx: u32,
    ) -> usize {
        match Self::repair_packet_id(k, repair_idx) {
            Some(pid) => Self::packet_wire_bytes(packet_bytes, k, pid),
            None => 0,
        }
    }

    /// Returns required persistent workspace bytes for `(k, packet_bytes, config, policy)`,
    /// honoring `config.incremental_epoch_rebase`, or `Ok(0)` on invalid arguments or overflow.
    pub fn workspace_bytes_with_policy(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        policy: FountainCachePolicy,
    ) -> Result<usize> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        // SAFETY: ABI v1 verified; `raw_cfg` is valid aligned stack storage.
        Ok(unsafe {
            sys::serval_fountain_encoder_workspace_bytes_ex(
                k,
                packet_bytes,
                &raw_cfg,
                policy.to_raw(),
                config.to_raw_rebase(),
            )
        })
    }

    /// Returns required temporary emit scratch bytes for `(k, packet_bytes, max_threads, policy)`,
    /// or `Ok(0)` on invalid arguments or overflow (`max_threads == 0` is treated as `1`).
    pub fn emit_scratch_bytes_with_policy(
        k: u32,
        packet_bytes: usize,
        max_threads: u32,
        policy: FountainCachePolicy,
    ) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C sizing helper.
        Ok(unsafe {
            sys::serval_fountain_encoder_emit_scratch_bytes_with_policy(
                k,
                packet_bytes,
                max_threads,
                policy.to_raw(),
            )
        })
    }

    /// Returns exact external scratch bytes required for single-packet `emit_repair_const*`
    /// (including 63-byte alignment slack), or `Ok(0)` on invalid arguments / overflow.
    pub fn const_emit_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C sizing helper.
        Ok(unsafe {
            sys::serval_fountain_encoder_const_emit_scratch_bytes(k, packet_bytes, max_threads)
        })
    }

    /// Returns exact external scratch bytes required for `emit_repair_batch*_const*`
    /// (including 63-byte alignment slack), or `Ok(0)` on invalid arguments / overflow.
    ///
    /// Note: this helper returns `>= 64` even when `count == 0` (matching `serval_c.h`), while
    /// `emit_repair_batch*_const*` short-circuits `count == 0` (`Ok(())` / `Ok(Vec::new())`)
    /// without acquiring scratch (so `Some(&mut [])` succeeds for `count == 0`).
    pub fn const_emit_batch_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        count: u32,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C sizing helper.
        Ok(unsafe {
            sys::serval_fountain_encoder_const_emit_batch_scratch_bytes(
                k,
                packet_bytes,
                count,
                max_threads,
            )
        })
    }

    /// Returns exact external scratch bytes required for `emit_repair_set*_const*`
    /// (including 63-byte alignment slack), or `Ok(0)` when `count == 0` or on invalid args / overflow.
    pub fn const_emit_set_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        count: u32,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C sizing helper.
        Ok(unsafe {
            sys::serval_fountain_encoder_const_emit_set_scratch_bytes(
                k,
                packet_bytes,
                count,
                max_threads,
            )
        })
    }

    /// Creates a new `FountainEncoder` with default single-threaded configuration.
    pub fn new(k: u32, packet_bytes: usize) -> Result<Self> {
        Self::with_config(k, packet_bytes, &FountainConfig::default())
    }

    /// Creates a new `FountainEncoder` with an explicit configuration (default [`FountainCachePolicy::Full`]).
    pub fn with_config(k: u32, packet_bytes: usize, config: &FountainConfig) -> Result<Self> {
        Self::with_policy(k, packet_bytes, config, FountainCachePolicy::Full)
    }

    /// Creates a new `FountainEncoder` with an explicit persistent cache policy
    /// (`Full`, `NoDfs`, or `Minimal`) and configuration (including `incremental_epoch_rebase`).
    pub fn with_policy(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        policy: FountainCachePolicy,
    ) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_fountain_encoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `raw_cfg` and `out_ptr` are valid aligned pointers for this call.
        let st = unsafe {
            sys::serval_fountain_encoder_create_ex(
                k,
                packet_bytes,
                &raw_cfg,
                policy.to_raw(),
                config.to_raw_rebase(),
                ptr::null_mut(),
                &mut out_ptr,
            )
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            inner: RawFountainEncoder(raw),
            scratch: FfiScratch::default(),
        })
    }

    /// Creates a new `FountainEncoder` with an explicit cache policy attached to a shared [`ThreadPool`].
    ///
    /// Spawns zero private worker threads: `pool`'s thread count overrides `config.num_threads`
    /// (which is still validated `<= MAX_THREADS`) for workspace sizing, dispatch, and
    /// [`Self::num_threads`] across both creation and subsequent resets. Honors
    /// `config.incremental_epoch_rebase`. The native encoder retains an intrusive atomic
    /// reference to `pool`, so dropping `pool` afterwards is safe.
    pub fn with_pool(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        policy: FountainCachePolicy,
        pool: &ThreadPool,
    ) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_fountain_encoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `raw_cfg`, `pool`, and `out_ptr` are valid for this call.
        let st = unsafe {
            sys::serval_fountain_encoder_create_ex(
                k,
                packet_bytes,
                &raw_cfg,
                policy.to_raw(),
                config.to_raw_rebase(),
                pool.as_raw(),
                &mut out_ptr,
            )
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            inner: RawFountainEncoder(raw),
            scratch: FfiScratch::default(),
        })
    }

    /// Converts a finalized `FountainEncoder` into a lock-free [`SharedFountainEncoder`] (`Send + Sync`).
    ///
    /// Succeeds if and only if [`Self::finalized`] is `true`; returns
    /// [`ServalError::InvalidArgument`] if the encoder has not been finalized yet.
    pub fn into_shared(self) -> Result<SharedFountainEncoder> {
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        Ok(SharedFountainEncoder { inner: self.inner })
    }

    /// Transactionally resets this encoder for a new block `(k, packet_bytes)`,
    /// preserving the encoder's existing configuration (including `num_threads`) and cache policy.
    ///
    /// On error or OOM, the encoder's previous initialized state remains intact.
    pub fn reset(&mut self, k: u32, packet_bytes: usize) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle; NULL cfg preserves config & policy.
        let st = unsafe {
            sys::serval_fountain_encoder_reset(self.inner.as_ptr(), k, packet_bytes, ptr::null())
        };
        ServalError::from_status(st)
    }

    /// Transactionally resets this encoder with a new configuration (including
    /// `config.incremental_epoch_rebase`), preserving the active cache policy.
    ///
    /// On error or OOM, the encoder's previous initialized state remains intact.
    pub fn reset_with_config(
        &mut self,
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
    ) -> Result<()> {
        let policy = self.cache_policy()?;
        let raw_cfg = config.to_raw();
        // SAFETY: Exclusive `&mut self` owns valid handle; `raw_cfg` lives through call.
        let st = unsafe {
            sys::serval_fountain_encoder_reset_ex(
                self.inner.as_ptr(),
                k,
                packet_bytes,
                &raw_cfg,
                policy.to_raw(),
                config.to_raw_rebase(),
            )
        };
        ServalError::from_status(st)
    }

    /// Transactionally resets this encoder with an explicit cache policy and optional new config.
    ///
    /// Pass `config = None` to preserve the existing config (including `num_threads` and
    /// `incremental_epoch_rebase`), or `Some(&cfg)` to replace it. Reallocates workspace/scratch
    /// to the new policy's footprint when the policy or rebase mode changes; on error or OOM,
    /// leaves the prior state intact.
    pub fn reset_with_policy(
        &mut self,
        k: u32,
        packet_bytes: usize,
        config: Option<&FountainConfig>,
        policy: FountainCachePolicy,
    ) -> Result<()> {
        let st = if let Some(cfg) = config {
            let raw_cfg = cfg.to_raw();
            // SAFETY: Exclusive `&mut self` owns valid handle; `raw_cfg` lives through call.
            unsafe {
                sys::serval_fountain_encoder_reset_ex(
                    self.inner.as_ptr(),
                    k,
                    packet_bytes,
                    &raw_cfg,
                    policy.to_raw(),
                    cfg.to_raw_rebase(),
                )
            }
        } else {
            // SAFETY: Exclusive `&mut self` owns valid handle; NULL cfg preserves config & rebase flag.
            unsafe {
                sys::serval_fountain_encoder_reset_with_policy(
                    self.inner.as_ptr(),
                    k,
                    packet_bytes,
                    ptr::null(),
                    policy.to_raw(),
                )
            }
        };
        ServalError::from_status(st)
    }

    /// Adds source packet `source_idx` (`0..k`) in streaming online mode (`data.len() == packet_bytes()`).
    pub fn add_source_packet(&mut self, source_idx: u32, data: &[u8]) -> Result<()> {
        let expected = self.packet_bytes();
        let data_len = data.len();
        if data_len != expected || data_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        // SAFETY: Handle is valid and exclusively borrowed; `data` has exact `expected` readable bytes.
        let st = unsafe {
            sys::serval_fountain_encoder_add_source_packet(
                self.inner.as_ptr(),
                source_idx,
                data.as_ptr(),
                data_len,
            )
        };
        ServalError::from_status(st)
    }

    /// Finalizes streaming online source ingestion after all `k` source packets have been added.
    pub fn finalize_source(&mut self) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle.
        let st = unsafe { sys::serval_fountain_encoder_finalize_source(self.inner.as_ptr()) };
        ServalError::from_status(st)
    }

    /// Bulk-encodes all `k` source packets in one call.
    ///
    /// Requires `sources.len() == source_count()` and each slice `len >= packet_bytes()`
    /// (consuming the first `packet_bytes()` bytes of each row, matching `serval_c.h`).
    /// Projects `AsRef<[u8]>` strictly once per element for soundness against interior mutability.
    pub fn encode_block<P: AsRef<[u8]>>(&mut self, sources: &[P]) -> Result<()> {
        let k = self.source_count();
        let s = self.packet_bytes();
        if sources.len() != (k as usize) {
            return Err(ServalError::InvalidSize);
        }
        if sources.len() <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null::<u8>(); STACK_PTR_CAP];
            for (dst, src) in ptrs.iter_mut().zip(sources.iter()) {
                let bytes = src.as_ref();
                if bytes.len() < s || bytes.is_empty() {
                    return Err(ServalError::InvalidSize);
                }
                *dst = bytes.as_ptr();
            }
            // SAFETY: Each `ptrs[i]` was derived from the single validated `as_ref()` view
            // with `len >= s`, and `sources` remains immutably borrowed through synchronous return.
            let st = unsafe {
                sys::serval_fountain_encoder_encode_block(self.inner.as_ptr(), ptrs.as_ptr(), k)
            };
            ServalError::from_status(st)
        } else {
            let guard = ClearScratchGuard(&mut self.scratch);
            reserve_scratch(&mut guard.0.ptrs, sources.len())?;
            for src in sources {
                let bytes = src.as_ref();
                if bytes.len() < s || bytes.is_empty() {
                    return Err(ServalError::InvalidSize);
                }
                guard.0.ptrs.push(bytes.as_ptr().cast_mut());
            }
            // SAFETY: Each pointer was derived from the single validated `as_ref()` view with
            // `len >= s` (only read by native code), and `sources` remains immutably borrowed
            // through synchronous return; `*mut u8` and `*const u8` share layout.
            let st = unsafe {
                sys::serval_fountain_encoder_encode_block(
                    self.inner.as_ptr(),
                    guard.0.ptrs.as_ptr().cast::<*const u8>(),
                    k,
                )
            };
            ServalError::from_status(st)
        }
    }

    /// Bulk encode from a contiguous tightly-packed `k * packet_bytes()` byte slice
    /// (zero Rust heap allocations).
    pub fn encode_block_flat(&mut self, data: &[u8]) -> Result<()> {
        self.encode_block_strided(data, 0)
    }

    /// Bulk encode from a strided contiguous buffer (`row_stride == 0` defaults to `packet_bytes()`,
    /// zero Rust heap allocations).
    pub fn encode_block_strided(&mut self, data: &[u8], row_stride: usize) -> Result<()> {
        let k = self.source_count() as usize;
        let s = self.packet_bytes();
        let eff_stride = if row_stride == 0 { s } else { row_stride };
        if eff_stride < s {
            return Err(ServalError::InvalidSize);
        }
        let required = k
            .checked_sub(1)
            .and_then(|km1| km1.checked_mul(eff_stride))
            .and_then(|off| off.checked_add(s))
            .ok_or(ServalError::InvalidSize)?;
        let data_len = data.len();
        if data_len < required || data_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        // SAFETY: `data` has at least `required` readable bytes covering all `k` rows at `eff_stride`.
        let st = unsafe {
            sys::serval_fountain_encoder_encode_block_contiguous(
                self.inner.as_ptr(),
                data.as_ptr(),
                data_len,
                row_stride,
            )
        };
        ServalError::from_status(st)
    }

    /// Emits a single repair packet at 0-based `repair_idx` into caller buffer `out`.
    ///
    /// Returns the exact number of wire bytes written (`S` for Tier 1, `align_up(S, 4)` for Tier 2/3).
    pub fn emit_repair_into(&mut self, repair_idx: u32, out: &mut [u8]) -> Result<usize> {
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let wire = Self::repair_wire_bytes_for_index(s, k, repair_idx);
        if wire == 0 {
            return Err(ServalError::CapacityExceeded);
        }
        let out_len = out.len();
        if out_len < wire || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: `out` is exclusively borrowed with `out_len >= wire` writable bytes;
        // `out_len` was read before deriving `out_ptr` (Stacked Borrows safe).
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair(
                self.inner.as_ptr(),
                repair_idx,
                out_ptr,
                out_len,
                &mut written,
            )
        };
        ServalError::from_status(st)?;
        if written != wire || written > out_len {
            return Err(ServalError::InternalError);
        }
        Ok(written)
    }

    /// Emits a single repair packet at 0-based `repair_idx`, returning an owned `Vec<u8>` of exact wire length.
    pub fn emit_repair(&mut self, repair_idx: u32) -> Result<Vec<u8>> {
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let wire = Self::repair_wire_bytes_for_index(s, k, repair_idx);
        if wire == 0 {
            return Err(ServalError::CapacityExceeded);
        }
        let mut buf = try_vec_uninit(wire)?;
        let out_ptr = buf.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        let mut written: usize = 0;
        // SAFETY: `out_ptr` addresses `wire` bytes of owned, exclusively held spare capacity;
        // native code only writes into it, and no Rust reference to it exists during the call.
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair(
                self.inner.as_ptr(),
                repair_idx,
                out_ptr,
                wire,
                &mut written,
            )
        };
        ServalError::from_status(st)?;
        if written != wire || written > buf.capacity() {
            return Err(ServalError::InternalError);
        }
        // SAFETY: Native success initialized exactly the first `written == wire <= capacity` bytes.
        unsafe { buf.set_len(written) };
        Ok(buf)
    }

    /// Shared scatter emission core: builds the pointer/capacity tables from `row(i)` (on-stack
    /// for `count <= 64`, reusable per-handle scratch above, so zero Rust heap allocations in
    /// steady state), invokes the native emitter exactly once, and clears the scratch.
    ///
    /// # Safety
    /// For every `i < count`, `row(i)` must return a pointer valid for writes of the returned
    /// capacity for the whole call, pairwise disjoint and disjoint from `out_written`, which must
    /// be valid for `count` writes. For `EmitKind::Set(ids)`, `ids.len() == count`.
    unsafe fn emit_scatter_raw(
        &mut self,
        kind: EmitKind<'_>,
        count: u32,
        mut row: impl FnMut(usize) -> (*mut u8, usize),
        out_written: *mut usize,
    ) -> Result<()> {
        let raw = self.inner.as_ptr();
        let call = |ptrs: *const *mut u8, caps: *const usize| -> sys::serval_status_t {
            // SAFETY: Upheld by the caller contract above; tables hold exactly `count` entries.
            unsafe {
                match kind {
                    EmitKind::Batch(start) => sys::serval_fountain_encoder_emit_repair_batch(
                        raw,
                        start,
                        count,
                        ptrs,
                        caps,
                        out_written,
                    ),
                    EmitKind::Set(ids) => sys::serval_fountain_encoder_emit_repair_set(
                        raw,
                        ids.as_ptr(),
                        count,
                        ptrs,
                        caps,
                        out_written,
                    ),
                }
            }
        };
        let n = count as usize;
        if n <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            let mut caps = [0usize; STACK_PTR_CAP];
            for i in 0..n {
                let (p, c) = row(i);
                ptrs[i] = p;
                caps[i] = c;
            }
            ServalError::from_status(call(ptrs.as_ptr(), caps.as_ptr()))
        } else {
            let guard = ClearScratchGuard(&mut self.scratch);
            reserve_scratch(&mut guard.0.ptrs, n)?;
            reserve_scratch(&mut guard.0.lens, n)?;
            for i in 0..n {
                let (p, c) = row(i);
                guard.0.ptrs.push(p);
                guard.0.lens.push(c);
            }
            ServalError::from_status(call(guard.0.ptrs.as_ptr(), guard.0.lens.as_ptr()))
        }
    }

    /// Emits `outputs.len()` consecutive repair packets starting at `start_repair_idx` into
    /// caller-supplied disjoint slices, writing exact per-packet wire byte counts into `out_written`.
    ///
    /// Performs zero Rust heap allocations for `outputs.len() <= 64`, and reuses per-handle
    /// pointer/capacity scratch above `64` (zero Rust heap allocations in steady state); for zero
    /// Rust heap allocations on the first call too, see [`Self::emit_repair_batch_flat_into`].
    pub fn emit_repair_batch_into(
        &mut self,
        start_repair_idx: u32,
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
    ) -> Result<()> {
        if outputs.len() != out_written.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count = u32::try_from(outputs.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            // SAFETY: Zero-count batch with NULL pointers validates handle/finalized state cleanly.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_batch(
                    self.inner.as_ptr(),
                    start_repair_idx,
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                )
            };
            return ServalError::from_status(st);
        }

        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let max_repairs = Self::max_repair_count(k);
        if u64::from(start_repair_idx) + u64::from(count) > u64::from(max_repairs) {
            return Err(ServalError::CapacityExceeded);
        }

        for (i, slice) in outputs.iter().enumerate() {
            let wire = Self::repair_wire_bytes_for_index(s, k, start_repair_idx + (i as u32));
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            if slice.len() < wire {
                return Err(ServalError::InvalidSize);
            }
        }

        let written_ptr = out_written.as_mut_ptr();
        let row = |i: usize| {
            let sl: &mut [u8] = &mut *outputs[i];
            let cap = sl.len();
            (sl.as_mut_ptr(), cap)
        };
        // SAFETY: Rust's `&mut [&mut [u8]]` guarantees mutually disjoint output slices, disjoint
        // from `out_written` (`count` slots), all live for the synchronous call; each `len()` is
        // read before `as_mut_ptr()` and every capacity was validated against its wire length.
        unsafe { self.emit_scatter_raw(EmitKind::Batch(start_repair_idx), count, row, written_ptr) }
    }

    /// Consecutive repair emission into a contiguous slab (`row_stride == 0` defaults to
    /// `max_repair_wire_bytes(S)`), performing zero Rust heap allocations (the native C library
    /// may still grow internal pointer/scratch arenas on demand for larger batches).
    pub fn emit_repair_batch_flat_into(
        &mut self,
        start_repair_idx: u32,
        count: u32,
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
    ) -> Result<()> {
        if out_written.len() != (count as usize) {
            return Err(ServalError::InvalidArgument);
        }
        if count == 0 {
            // SAFETY: Zero-count batch with NULL pointers validates handle/finalized state cleanly.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_batch_contiguous(
                    self.inner.as_ptr(),
                    start_repair_idx,
                    0,
                    ptr::null_mut(),
                    0,
                    row_stride,
                    ptr::null_mut(),
                )
            };
            return ServalError::from_status(st);
        }

        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let max_repairs = Self::max_repair_count(k);
        if u64::from(start_repair_idx) + u64::from(count) > u64::from(max_repairs) {
            return Err(ServalError::CapacityExceeded);
        }

        let eff_stride = if row_stride == 0 {
            Self::max_repair_wire_bytes(s)
        } else {
            row_stride
        };
        let last_wire = Self::repair_wire_bytes_for_index(s, k, start_repair_idx + (count - 1));
        if eff_stride == 0 || last_wire == 0 || eff_stride < last_wire {
            return Err(ServalError::InvalidSize);
        }
        let required = ((count as usize) - 1)
            .checked_mul(eff_stride)
            .and_then(|off| off.checked_add(last_wire))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();

        // SAFETY: `out_flat` and `out_written` are exclusively borrowed and disjoint;
        // `out_len` was read before deriving `out_ptr` and bounds were validated above.
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair_batch_contiguous(
                self.inner.as_ptr(),
                start_repair_idx,
                count,
                out_ptr,
                out_len,
                row_stride,
                out_written.as_mut_ptr(),
            )
        };
        ServalError::from_status(st)
    }

    /// Emits `count` consecutive repairs starting at `start_repair_idx`, returning exact-length `Vec<u8>` payloads.
    ///
    /// Every output row and all pointer/length metadata are allocated (at exact per-index wire
    /// length) BEFORE native emission, which then writes directly into the final rows. A Rust
    /// allocation failure therefore returns `Err(OutOfMemory)` without advancing
    /// [`Self::emitted_repairs`].
    pub fn emit_repair_batch(&mut self, start_repair_idx: u32, count: u32) -> Result<Vec<Vec<u8>>> {
        if count == 0 {
            self.emit_repair_batch_flat_into(start_repair_idx, 0, &mut [], 0, &mut [])?;
            return Ok(Vec::new());
        }
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let max_repairs = Self::max_repair_count(k);
        if u64::from(start_repair_idx) + u64::from(count) > u64::from(max_repairs) {
            return Err(ServalError::CapacityExceeded);
        }
        let count_usize = usize::try_from(count).map_err(|_| ServalError::InvalidSize)?;
        let wire_of =
            |i: usize| Self::repair_wire_bytes_for_index(s, k, start_repair_idx + i as u32);
        let mut rows = try_vec_with_capacity::<Vec<u8>>(count_usize)?;
        for i in 0..count_usize {
            let wire = wire_of(i);
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            rows.push(try_vec_uninit(wire)?);
        }
        let mut written = try_vec_with_capacity::<usize>(count_usize)?;
        written.resize(count_usize, 0);
        let written_ptr = written.as_mut_ptr();
        let row = |i: usize| {
            (
                rows[i].spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                wire_of(i),
            )
        };
        // SAFETY: Each row is a distinct owned allocation with spare capacity `>= wire_of(i)`
        // (never referenced by Rust during the call); `written` holds `count` disjoint slots.
        unsafe {
            self.emit_scatter_raw(EmitKind::Batch(start_repair_idx), count, row, written_ptr)?;
        }
        Self::finish_owned_rows(rows, &written, wire_of)
    }

    /// Commits natively written owned rows: every row must report exactly its expected wire
    /// length (`<=` its capacity) before `set_len` exposes the initialized bytes.
    fn finish_owned_rows(
        mut rows: Vec<Vec<u8>>,
        written: &[usize],
        expected: impl Fn(usize) -> usize,
    ) -> Result<Vec<Vec<u8>>> {
        for (i, (r, &w)) in rows.iter_mut().zip(written.iter()).enumerate() {
            if w != expected(i) || w > r.capacity() {
                return Err(ServalError::InternalError);
            }
            // SAFETY: Native success initialized exactly the first `w <= capacity` bytes.
            unsafe { r.set_len(w) };
        }
        Ok(rows)
    }

    /// Emits an arbitrary caller-specified set of repairs at `repair_indices` (unsorted, sparse,
    /// cross-tier, or duplicate indices allowed) into caller-supplied disjoint slices, writing exact
    /// per-packet wire byte counts into `out_written`.
    ///
    /// Performs zero Rust heap allocations for `repair_indices.len() <= 64`, and reuses per-handle
    /// scratch above `64` (zero Rust heap allocations in steady state).
    pub fn emit_repair_set_into(
        &mut self,
        repair_indices: &[u32],
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
    ) -> Result<()> {
        if repair_indices.len() != outputs.len() || outputs.len() != out_written.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count =
            u32::try_from(repair_indices.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            // SAFETY: Zero-count set with NULL pointers validates handle/finalized state cleanly.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_set(
                    self.inner.as_ptr(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                )
            };
            return ServalError::from_status(st);
        }

        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        for (&r_idx, slice) in repair_indices.iter().zip(outputs.iter()) {
            let wire = Self::repair_wire_bytes_for_index(s, k, r_idx);
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            if slice.len() < wire {
                return Err(ServalError::InvalidSize);
            }
        }

        let written_ptr = out_written.as_mut_ptr();
        let row = |i: usize| {
            let sl: &mut [u8] = &mut *outputs[i];
            let cap = sl.len();
            (sl.as_mut_ptr(), cap)
        };
        // SAFETY: `repair_indices` (`count` IDs), mutually disjoint `outputs`, and `out_written`
        // are disjoint and live for the synchronous call; `len()` is read before `as_mut_ptr()`.
        unsafe { self.emit_scatter_raw(EmitKind::Set(repair_indices), count, row, written_ptr) }
    }

    /// Arbitrary repair set emission into a contiguous slab (`row_stride == 0` defaults to
    /// `max_repair_wire_bytes(S)`), performing zero Rust heap allocations (the native C library
    /// may grow internal scratch arenas on demand for `emit_repair_set`).
    pub fn emit_repair_set_flat_into(
        &mut self,
        repair_indices: &[u32],
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
    ) -> Result<()> {
        if repair_indices.len() != out_written.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count =
            u32::try_from(repair_indices.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            // SAFETY: Zero-count set with NULL pointers validates handle/finalized state cleanly.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_set_contiguous(
                    self.inner.as_ptr(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    row_stride,
                    ptr::null_mut(),
                )
            };
            return ServalError::from_status(st);
        }

        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        let eff_stride = if row_stride == 0 {
            Self::max_repair_wire_bytes(s)
        } else {
            row_stride
        };
        if eff_stride == 0 {
            return Err(ServalError::InvalidSize);
        }
        let mut last_wire = 0usize;
        for &r_idx in repair_indices {
            let wire = Self::repair_wire_bytes_for_index(s, k, r_idx);
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            if eff_stride < wire {
                return Err(ServalError::InvalidSize);
            }
            last_wire = wire;
        }
        let required = (repair_indices.len() - 1)
            .checked_mul(eff_stride)
            .and_then(|off| off.checked_add(last_wire))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();

        // SAFETY: Disjoint slices, validated stride/bounds, `out_len` read before `out_ptr`.
        let st = unsafe {
            sys::serval_fountain_encoder_emit_repair_set_contiguous(
                self.inner.as_ptr(),
                repair_indices.as_ptr(),
                count,
                out_ptr,
                out_len,
                row_stride,
                out_written.as_mut_ptr(),
            )
        };
        ServalError::from_status(st)
    }

    /// Emits an arbitrary set of repairs at `repair_indices`, returning exact-length `Vec<u8>` payloads.
    ///
    /// Every output row and all metadata are allocated (at exact per-index wire length) BEFORE
    /// native emission writes directly into them, so a Rust allocation failure returns
    /// `Err(OutOfMemory)` without advancing [`Self::emitted_repairs`].
    pub fn emit_repair_set(&mut self, repair_indices: &[u32]) -> Result<Vec<Vec<u8>>> {
        if repair_indices.is_empty() {
            self.emit_repair_set_flat_into(&[], &mut [], 0, &mut [])?;
            return Ok(Vec::new());
        }
        u32::try_from(repair_indices.len()).map_err(|_| ServalError::InvalidArgument)?;
        if !self.finalized() {
            return Err(ServalError::InvalidArgument);
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        for &r_idx in repair_indices {
            if Self::repair_wire_bytes_for_index(s, k, r_idx) == 0 {
                return Err(ServalError::CapacityExceeded);
            }
        }
        let n = repair_indices.len();
        let count = n as u32;
        let wire_of = |i: usize| Self::repair_wire_bytes_for_index(s, k, repair_indices[i]);
        let mut rows = try_vec_with_capacity::<Vec<u8>>(n)?;
        for i in 0..n {
            rows.push(try_vec_uninit(wire_of(i))?);
        }
        let mut written = try_vec_with_capacity::<usize>(n)?;
        written.resize(n, 0);
        let written_ptr = written.as_mut_ptr();
        let row = |i: usize| {
            (
                rows[i].spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                wire_of(i),
            )
        };
        // SAFETY: Distinct owned rows with spare capacity `>= wire_of(i)` (never referenced by
        // Rust during the call); `written` holds `count` disjoint slots.
        unsafe {
            self.emit_scatter_raw(EmitKind::Set(repair_indices), count, row, written_ptr)?;
        }
        Self::finish_owned_rows(rows, &written, wire_of)
    }

    /// Zero-mutation `const` single repair emission into `out` (`&self`).
    ///
    /// Does not modify internal caches, [`Self::active_tier`], or [`Self::emitted_repairs`].
    /// For concurrent multi-threaded emission across threads, convert to a
    /// [`SharedFountainEncoder`] via [`Self::into_shared`].
    pub fn emit_repair_const_into(
        &self,
        repair_idx: u32,
        out: &mut [u8],
        scratch: Option<&mut [u8]>,
    ) -> Result<usize> {
        self.inner.emit_repair_const_into(repair_idx, out, scratch)
    }

    /// Zero-mutation `const` single repair emission returning an owned `Vec<u8>` (`&self`).
    pub fn emit_repair_const(
        &self,
        repair_idx: u32,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<u8>> {
        self.inner.emit_repair_const(repair_idx, scratch)
    }

    /// Zero-mutation `const` consecutive batch emission into disjoint caller slices (`&self`).
    pub fn emit_repair_batch_const_into(
        &self,
        start_repair_idx: u32,
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner.emit_repair_batch_const_into(
            start_repair_idx,
            outputs,
            out_written,
            pool,
            scratch,
        )
    }

    /// Zero-mutation `const` consecutive batch emission into a contiguous slab (`&self`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_repair_batch_flat_const_into(
        &self,
        start_repair_idx: u32,
        count: u32,
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner.emit_repair_batch_flat_const_into(
            start_repair_idx,
            count,
            out_flat,
            row_stride,
            out_written,
            pool,
            scratch,
        )
    }

    /// Zero-mutation `const` consecutive batch emission returning owned `Vec<u8>` payloads (`&self`).
    pub fn emit_repair_batch_const(
        &self,
        start_repair_idx: u32,
        count: u32,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<Vec<u8>>> {
        self.inner
            .emit_repair_batch_const(start_repair_idx, count, pool, scratch)
    }

    /// Zero-mutation `const` arbitrary repair-set emission into disjoint caller slices (`&self`).
    pub fn emit_repair_set_const_into(
        &self,
        repair_indices: &[u32],
        outputs: &mut [&mut [u8]],
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner
            .emit_repair_set_const_into(repair_indices, outputs, out_written, pool, scratch)
    }

    /// Zero-mutation `const` arbitrary repair-set emission into a contiguous slab (`&self`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_repair_set_flat_const_into(
        &self,
        repair_indices: &[u32],
        out_flat: &mut [u8],
        row_stride: usize,
        out_written: &mut [usize],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<()> {
        self.inner.emit_repair_set_flat_const_into(
            repair_indices,
            out_flat,
            row_stride,
            out_written,
            pool,
            scratch,
        )
    }

    /// Zero-mutation `const` arbitrary repair-set emission returning owned `Vec<u8>` payloads (`&self`).
    pub fn emit_repair_set_const(
        &self,
        repair_indices: &[u32],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<Vec<u8>>> {
        self.inner
            .emit_repair_set_const(repair_indices, pool, scratch)
    }

    /// Returns `true` once source encoding is finalized and repair emission is ready.
    pub fn finalized(&self) -> bool {
        self.inner.finalized()
    }

    /// Configured source block size `K`.
    pub fn source_count(&self) -> u32 {
        self.inner.source_count()
    }

    /// Dyadic FFT domain size `T = next_pow2(K)`.
    pub fn domain_size(&self) -> u32 {
        self.inner.domain_size()
    }

    /// Configured original source packet size `S` in bytes.
    pub fn packet_bytes(&self) -> usize {
        self.inner.packet_bytes()
    }

    /// Number of source packets ingested so far in streaming mode.
    pub fn added_source_count(&self) -> u32 {
        self.inner.added_source_count()
    }

    /// Base field tier determined by `K`.
    pub fn base_tier(&self) -> Option<Tier> {
        self.inner.base_tier()
    }

    /// Highest field tier activated by repairs emitted so far.
    pub fn active_tier(&self) -> Option<Tier> {
        self.inner.active_tier()
    }

    /// Total number of repairs emitted since the last `reset()`.
    pub fn emitted_repairs(&self) -> u64 {
        self.inner.emitted_repairs()
    }

    /// Active persistent cache policy of this encoder.
    pub fn cache_policy(&self) -> Result<FountainCachePolicy> {
        self.inner.cache_policy()
    }

    /// Returns `true` if incremental Tier-3 epoch rebasing (`F3-Alt`) is enabled on this encoder.
    pub fn incremental_epoch_rebase(&self) -> bool {
        self.inner.incremental_epoch_rebase()
    }

    /// Effective local worker thread count configured on this encoder.
    pub fn num_threads(&self) -> u32 {
        self.inner.num_threads()
    }
}

/// Opt-in, read-only random-access repair index borrowing a finalized [`FountainEncoder`] or
/// [`SharedFountainEncoder`] (`F2-A`, `Send + Sync`).
///
/// The lifetime parameter `'a` binds this index to the parent encoder so the Rust borrow checker
/// statically prevents mutating, resetting, or dropping the parent encoder while any index
/// referencing it is alive. Once constructed, [`Self::emit_repair_into`] and [`Self::emit_repair`]
/// execute lock-free across any number of threads and emit wire packets bit-identical to
/// [`FountainEncoder::emit_repair`].
///
/// # Examples
///
/// ```
/// use serval::{FountainEncoder, FountainRandomRepairIndex, RandomRepairIndexMode};
///
/// let sources: Vec<Vec<u8>> = (0..16u8).map(|i| vec![i.wrapping_mul(7); 64]).collect();
/// let mut enc = FountainEncoder::new(16, 64)?;
/// enc.encode_block(&sources)?;
///
/// let idx = FountainRandomRepairIndex::new(&enc, RandomRepairIndexMode::Balanced, None, None)?;
/// let repair = idx.emit_repair(100_000, None, None)?;
/// assert_eq!(repair, enc.emit_repair_const(100_000, None)?);
/// # Ok::<(), serval::ServalError>(())
/// ```
///
/// Mutating or resetting the parent encoder while the index is alive fails to compile:
///
/// ```compile_fail,E0502
/// use serval::{FountainEncoder, FountainRandomRepairIndex, RandomRepairIndexMode};
///
/// fn main() -> serval::Result<()> {
///     let sources: Vec<Vec<u8>> = (0..8u8).map(|i| vec![i; 32]).collect();
///     let mut enc = FountainEncoder::new(8, 32)?;
///     enc.encode_block(&sources)?;
///     let idx = FountainRandomRepairIndex::new(&enc, RandomRepairIndexMode::Balanced, None, None)?;
///     enc.reset(8, 32)?;
///     let _ = idx.emit_repair(0, None, None)?;
///     Ok(())
/// }
/// ```
///
/// Dropping the parent encoder while the index is alive also fails to compile:
///
/// ```compile_fail,E0505
/// use serval::{FountainEncoder, FountainRandomRepairIndex, RandomRepairIndexMode};
///
/// fn main() -> serval::Result<()> {
///     let sources: Vec<Vec<u8>> = (0..8u8).map(|i| vec![i; 32]).collect();
///     let mut enc = FountainEncoder::new(8, 32)?;
///     enc.encode_block(&sources)?;
///     let idx = FountainRandomRepairIndex::new(&enc, RandomRepairIndexMode::Compact, None, None)?;
///     drop(enc);
///     let _ = idx.emit_repair(0, None, None)?;
///     Ok(())
/// }
/// ```
pub struct FountainRandomRepairIndex<'a> {
    raw: NonNull<sys::serval_fountain_random_repair_index_t>,
    _encoder: PhantomData<&'a RawFountainEncoder>,
}

// SAFETY: `FountainRandomRepairIndex<'a>` exclusively owns its native index handle with zero
// per-handle TLS, while `'a` statically guarantees the finalized parent encoder cannot be mutated,
// reset, or dropped until after this index is destroyed. Every `&self` method on both the index
// and the parent encoder reads only immutable finalized state. The native index handle is passive
// (holds no back-registration or background threads), so `std::mem::forget` leaks only the index's
// own allocation without breaking soundness.
unsafe impl Send for FountainRandomRepairIndex<'_> {}

// SAFETY: Per `serval_c.h`, a constructed `serval_fountain_random_repair_index_t` is strictly
// immutable after creation: `emit_repair` and all getters take `const` pointers and use only
// caller/call-scoped scratch, while `'a` prevents parent mutation and `Drop` takes `&mut self`.
unsafe impl Sync for FountainRandomRepairIndex<'_> {}

impl Drop for FountainRandomRepairIndex<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `serval_fountain_random_repair_index_create`, is
        // exclusively owned by `self`, and `'a` guarantees the parent encoder outlives `Drop`.
        let _ = unsafe { sys::serval_fountain_random_repair_index_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for FountainRandomRepairIndex<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FountainRandomRepairIndex")
            .field("k", &self.source_count())
            .field("domain_size", &self.domain_size())
            .field("packet_bytes", &self.packet_bytes())
            .field("mode", &self.mode().ok())
            .finish()
    }
}

impl<'a> FountainRandomRepairIndex<'a> {
    /// Returns required persistent index workspace bytes for `(k, packet_bytes, mode)`,
    /// or `Ok(0)` on invalid arguments or overflow.
    pub fn workspace_bytes(
        k: u32,
        packet_bytes: usize,
        mode: RandomRepairIndexMode,
    ) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C sizing helper.
        Ok(unsafe {
            sys::serval_fountain_random_repair_index_workspace_bytes(k, packet_bytes, mode.to_raw())
        })
    }

    /// Returns exact external scratch bytes required to construct an index via [`Self::new`] or
    /// [`Self::from_shared`] (including 63-byte alignment slack), or `Ok(0)` on invalid arguments.
    pub fn init_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        mode: RandomRepairIndexMode,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C sizing helper.
        Ok(unsafe {
            sys::serval_fountain_random_repair_index_init_scratch_bytes(
                k,
                packet_bytes,
                mode.to_raw(),
                max_threads,
            )
        })
    }

    /// Returns exact external scratch bytes required for [`Self::emit_repair_into`] /
    /// [`Self::emit_repair`] (including 63-byte alignment slack), or `Ok(0)` on invalid arguments.
    pub fn emit_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        mode: RandomRepairIndexMode,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C sizing helper.
        Ok(unsafe {
            sys::serval_fountain_random_repair_index_emit_scratch_bytes(
                k,
                packet_bytes,
                mode.to_raw(),
                max_threads,
            )
        })
    }

    fn from_raw_encoder(
        encoder: &'a RawFountainEncoder,
        mode: RandomRepairIndexMode,
        pool: Option<&ThreadPool>,
        init_scratch: Option<&mut [u8]>,
    ) -> Result<Self> {
        check_abi()?;
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(init_scratch);
        let mut out_ptr: *mut sys::serval_fountain_random_repair_index_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `encoder` is a live handle whose immutable borrow `'a` is
        // tied to the returned index; `pool`, `init_scratch`, and `out_ptr` are valid and disjoint.
        let st = unsafe {
            sys::serval_fountain_random_repair_index_create(
                encoder.as_const_ptr(),
                mode.to_raw(),
                pool_ptr,
                sc_ptr,
                sc_len,
                &mut out_ptr,
            )
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            raw,
            _encoder: PhantomData,
        })
    }

    /// Builds a random-access repair index borrowing a finalized [`FountainEncoder`].
    ///
    /// Returns [`ServalError::InvalidArgument`] if `encoder` has not been finalized yet.
    /// Uses `pool` if `Some` (otherwise strictly 1T); passing `init_scratch = Some(buf)` sized
    /// via [`Self::init_scratch_bytes`] avoids temporary native heap allocation during build.
    pub fn new(
        encoder: &'a FountainEncoder,
        mode: RandomRepairIndexMode,
        pool: Option<&ThreadPool>,
        init_scratch: Option<&mut [u8]>,
    ) -> Result<Self> {
        Self::from_raw_encoder(&encoder.inner, mode, pool, init_scratch)
    }

    /// Builds a random-access repair index borrowing a finalized [`SharedFountainEncoder`].
    ///
    /// Uses `pool` if `Some` (otherwise strictly 1T); passing `init_scratch = Some(buf)` sized
    /// via [`Self::init_scratch_bytes`] avoids temporary native heap allocation during build.
    pub fn from_shared(
        encoder: &'a SharedFountainEncoder,
        mode: RandomRepairIndexMode,
        pool: Option<&ThreadPool>,
        init_scratch: Option<&mut [u8]>,
    ) -> Result<Self> {
        Self::from_raw_encoder(&encoder.inner, mode, pool, init_scratch)
    }

    /// Lock-free random-access single repair emission into caller buffer `out` (zero Rust heap
    /// allocations; zero native heap allocations when `scratch` is sized via
    /// [`Self::emit_scratch_bytes`]).
    ///
    /// Returns the exact number of wire bytes written (`S` for Tier 1, `align_up(S, 4)` for Tier 2/3).
    pub fn emit_repair_into(
        &self,
        repair_idx: u32,
        out: &mut [u8],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<usize> {
        let k = self.source_count();
        let s = self.packet_bytes();
        let wire = FountainEncoder::repair_wire_bytes_for_index(s, k, repair_idx);
        if wire == 0 {
            return Err(ServalError::CapacityExceeded);
        }
        let out_len = out.len();
        if out_len < wire || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out.as_mut_ptr();
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut written: usize = 0;
        // SAFETY: `self.raw` is a live immutable `Sync` index whose parent encoder is borrowed for
        // `'a`; `out_len` was read before `out_ptr` (Stacked Borrows safe); `out`, `scratch`, and
        // `written` are mutually disjoint and valid for the synchronous call.
        let st = unsafe {
            sys::serval_fountain_random_repair_index_emit_repair(
                self.raw.as_ptr(),
                repair_idx,
                out_ptr,
                out_len,
                &mut written,
                pool_ptr,
                sc_ptr,
                sc_len,
            )
        };
        ServalError::from_status(st)?;
        if written != wire || written > out_len {
            return Err(ServalError::InternalError);
        }
        Ok(written)
    }

    /// Lock-free random-access single repair emission returning an owned `Vec<u8>` of exact wire
    /// length (preflights caller `scratch` before allocating the output payload).
    pub fn emit_repair(
        &self,
        repair_idx: u32,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<Vec<u8>> {
        let k = self.source_count();
        let s = self.packet_bytes();
        let wire = FountainEncoder::repair_wire_bytes_for_index(s, k, repair_idx);
        if wire == 0 {
            return Err(ServalError::CapacityExceeded);
        }
        if let Some(b) = scratch.as_deref() {
            let eff_threads = pool.map_or(1, ThreadPool::num_threads);
            let mode = self.mode()?;
            // SAFETY: Handle is live (ABI v1 already verified); pure value-argument sizing helper.
            let req = unsafe {
                sys::serval_fountain_random_repair_index_emit_scratch_bytes(
                    k,
                    s,
                    mode.to_raw(),
                    eff_threads,
                )
            };
            if req == 0 {
                return Err(ServalError::InvalidSize);
            }
            if b.len() < req {
                return Err(ServalError::WorkspaceTooSmall);
            }
        }
        let mut buf = try_vec_uninit(wire)?;
        let out_ptr = buf.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut written: usize = 0;
        // SAFETY: `out_ptr` addresses `wire` bytes of owned unaliased spare capacity; `pool`,
        // `scratch`, and `written` stay valid and disjoint through synchronous return.
        let st = unsafe {
            sys::serval_fountain_random_repair_index_emit_repair(
                self.raw.as_ptr(),
                repair_idx,
                out_ptr,
                wire,
                &mut written,
                pool_ptr,
                sc_ptr,
                sc_len,
            )
        };
        ServalError::from_status(st)?;
        if written != wire || written > buf.capacity() {
            return Err(ServalError::InternalError);
        }
        // SAFETY: Native success initialized exactly `written == wire <= capacity` bytes.
        unsafe { buf.set_len(written) };
        Ok(buf)
    }

    /// Configured source block size `K` of the indexed block.
    pub fn source_count(&self) -> u32 {
        // SAFETY: Live immutable `Sync` handle.
        unsafe { sys::serval_fountain_random_repair_index_source_count(self.raw.as_ptr()) }
    }

    /// Dyadic FFT domain size `T = next_pow2(K)` of the indexed block.
    pub fn domain_size(&self) -> u32 {
        // SAFETY: Live immutable `Sync` handle.
        unsafe { sys::serval_fountain_random_repair_index_domain_size(self.raw.as_ptr()) }
    }

    /// Configured original source packet size `S` in bytes.
    pub fn packet_bytes(&self) -> usize {
        // SAFETY: Live immutable `Sync` handle.
        unsafe { sys::serval_fountain_random_repair_index_packet_bytes(self.raw.as_ptr()) }
    }

    /// Construction profile ([`RandomRepairIndexMode`]) of this index.
    pub fn mode(&self) -> Result<RandomRepairIndexMode> {
        let mut raw: sys::serval_random_repair_index_mode_t = 0;
        // SAFETY: Live immutable `Sync` handle and valid aligned stack output slot.
        let st =
            unsafe { sys::serval_fountain_random_repair_index_mode(self.raw.as_ptr(), &mut raw) };
        ServalError::from_status(st)?;
        RandomRepairIndexMode::from_raw(raw).ok_or(ServalError::InternalError)
    }
}

/// Mode 1 horizon-free exact-MDS block fountain decoder.
///
/// Exclusively owns its native decoder state, workspaces, and optional private worker pool.
/// Safe to move between threads ([`Send`]), and intentionally **not [`Sync`]**.
pub struct FountainDecoder {
    raw: NonNull<sys::serval_fountain_decoder_t>,
    /// Reusable pointer/length tables for scatter calls above the on-stack fast path.
    scratch: FfiScratch,
}

// SAFETY: Each `serval_fountain_decoder_t` exclusively owns its codec state, workspaces,
// and optional private thread pool with zero per-handle TLS. Because `FountainDecoder` is
// `!Sync`, moving exclusive ownership across threads and dropping on another thread is sound.
unsafe impl Send for FountainDecoder {}

impl Drop for FountainDecoder {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `serval_fountain_decoder_create` and is
        // exclusively owned by `self` until `Drop` runs exactly once.
        let _ = unsafe { sys::serval_fountain_decoder_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for FountainDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FountainDecoder")
            .field("k", &self.source_count())
            .field("domain_size", &self.domain_size())
            .field("packet_bytes", &self.packet_bytes())
            .field("received", &self.received_count())
            .field("can_decode", &self.can_decode())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl FountainDecoder {
    /// Creates a new `FountainDecoder` with default single-threaded configuration.
    pub fn new(k: u32, packet_bytes: usize) -> Result<Self> {
        Self::with_config(k, packet_bytes, &FountainConfig::default())
    }

    /// Creates a new `FountainDecoder` with an explicit configuration.
    pub fn with_config(k: u32, packet_bytes: usize, config: &FountainConfig) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_fountain_decoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `raw_cfg` and `out_ptr` are valid pointers for this call.
        let st =
            unsafe { sys::serval_fountain_decoder_create(k, packet_bytes, &raw_cfg, &mut out_ptr) };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            raw,
            scratch: FfiScratch::default(),
        })
    }

    /// Creates a new `FountainDecoder` attached to a reusable shared [`ThreadPool`].
    ///
    /// Spawns zero private worker threads: `pool`'s thread count overrides `config.num_threads`
    /// (which is still validated `<= MAX_THREADS`) for workspace sizing, dispatch, and
    /// [`Self::num_threads`] across both creation and subsequent resets. Dropping `pool` while
    /// this decoder remains alive is safe (native code holds an intrusive atomic reference).
    pub fn with_pool(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        pool: &ThreadPool,
    ) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_fountain_decoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `raw_cfg`, `pool`, and `out_ptr` are valid for this call.
        let st = unsafe {
            sys::serval_fountain_decoder_create_with_pool(
                k,
                packet_bytes,
                &raw_cfg,
                pool.as_raw(),
                &mut out_ptr,
            )
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            raw,
            scratch: FfiScratch::default(),
        })
    }

    /// Returns exact external scratch bytes required for stateless borrowed zero-copy decoding
    /// ([`Self::decode_block_stateless`], [`Self::decode_block_stateless_into`],
    /// [`Self::decode_block_stateless_missing_into`], [`Self::decode_block_stateless_flat_into`]),
    /// or `Ok(0)` on invalid arguments / overflow.
    ///
    /// `packet_count == 0` defaults to `k`; pass `packet_count >= actual_packet_count` whenever
    /// submitting more than `k` packets. Includes 63-byte alignment slack so any buffer alignment
    /// works cleanly for both scatter and contiguous stateless decode.
    pub fn decode_block_stateless_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        packet_count: u32,
        config: &FountainConfig,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        // SAFETY: ABI v1 verified; `raw_cfg` is valid aligned stack storage.
        Ok(unsafe {
            sys::serval_fountain_decode_block_scratch_bytes(
                k,
                packet_bytes,
                packet_count,
                &raw_cfg,
                max_threads,
            )
        })
    }

    /// Shared stateless scatter core for `decode_block_stateless_into` / `_missing_into`.
    ///
    /// # Safety
    /// Every pointer produced by `out_row(i)` for `i < k` must be NULL (surviving sources only)
    /// or valid for `packet_bytes` writes for the duration of the call, pairwise disjoint and
    /// disjoint from all inputs and `scratch`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_block_stateless_scatter_raw<P: AsRef<[u8]>>(
        k: u32,
        packet_bytes: usize,
        raw_cfg: &sys::serval_fountain_config_t,
        packet_ids: &[u32],
        packets: &[P],
        mut out_row: impl FnMut(usize) -> *mut u8,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        let pkt_count = packet_ids.len() as u32;
        let k_usize = k as usize;
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut raw_stats = sys::serval_fountain_decode_stats_t::default();

        let st = if packets.len() <= STACK_PTR_CAP && k_usize <= STACK_PTR_CAP {
            let mut in_ptrs = [ptr::null::<u8>(); STACK_PTR_CAP];
            let mut in_lens = [0usize; STACK_PTR_CAP];
            for ((dst_p, dst_l), pkt) in in_ptrs
                .iter_mut()
                .zip(in_lens.iter_mut())
                .zip(packets.iter())
            {
                let bytes = pkt.as_ref();
                *dst_l = bytes.len();
                *dst_p = bytes.as_ptr();
            }
            let mut out_ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            for (i, dst) in out_ptrs.iter_mut().enumerate().take(k_usize) {
                *dst = out_row(i);
            }
            // SAFETY: Every `(in_ptrs[i], in_lens[i])` comes from a single `as_ref()` view;
            // output pointers obey caller's disjointness & capacity contract; `pool` and `scratch`
            // remain borrowed for the synchronous call.
            unsafe {
                sys::serval_fountain_decode_block(
                    k,
                    packet_bytes,
                    raw_cfg,
                    packet_ids.as_ptr(),
                    in_ptrs.as_ptr(),
                    in_lens.as_ptr(),
                    pkt_count,
                    out_ptrs.as_ptr(),
                    k,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            }
        } else {
            let mut in_ptrs = try_vec_with_capacity::<*const u8>(packets.len())?;
            let mut in_lens = try_vec_with_capacity::<usize>(packets.len())?;
            for pkt in packets {
                let bytes = pkt.as_ref();
                in_lens.push(bytes.len());
                in_ptrs.push(bytes.as_ptr());
            }
            let mut out_ptrs = try_vec_with_capacity::<*mut u8>(k_usize)?;
            for i in 0..k_usize {
                out_ptrs.push(out_row(i));
            }
            // SAFETY: Same single-projection, disjointness, capacity, and lifetime guarantees.
            unsafe {
                sys::serval_fountain_decode_block(
                    k,
                    packet_bytes,
                    raw_cfg,
                    packet_ids.as_ptr(),
                    in_ptrs.as_ptr(),
                    in_lens.as_ptr(),
                    pkt_count,
                    out_ptrs.as_ptr(),
                    k,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            }
        };
        ServalError::from_status(st)?;
        Ok(FountainDecodeStats::from_raw(raw_stats))
    }

    /// Stateless, borrowed zero-copy, thread-safe Mode 1 block decode into caller-supplied
    /// disjoint slices (no decoder handle required).
    ///
    /// Freely concurrent across any number of threads. Uses `pool` if `Some` (otherwise strictly
    /// 1T, never spawning ephemeral OS threads); `scratch == None` auto-allocates temporary
    /// workspace while `Some(buf)` performs zero native heap allocations when sized via
    /// [`Self::decode_block_stateless_scratch_bytes`]. Projects `AsRef<[u8]>` strictly once per
    /// packet.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_block_stateless_into<P: AsRef<[u8]>>(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        packet_ids: &[u32],
        packets: &[P],
        outputs: &mut [&mut [u8]],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        check_abi()?;
        if k == 0 || k > FOUNTAIN_MAX_K {
            return Err(ServalError::InvalidArgument);
        }
        if packet_bytes == 0 || FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0 {
            return Err(ServalError::InvalidSize);
        }
        if config.num_threads > MAX_THREADS {
            return Err(ServalError::InvalidArgument);
        }
        if packet_ids.len() != packets.len() {
            return Err(ServalError::InvalidArgument);
        }
        let pkt_count =
            u32::try_from(packet_ids.len()).map_err(|_| ServalError::InvalidArgument)?;
        if outputs.len() != (k as usize) {
            return Err(ServalError::InvalidSize);
        }
        let raw_cfg = config.to_raw();
        if pkt_count == 0 {
            let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
            let (sc_ptr, sc_len) = unpack_scratch(scratch);
            let mut raw_stats = sys::serval_fountain_decode_stats_t::default();
            // SAFETY: Zero-packet call validates config & scratch and returns `NeedMorePackets`.
            let st = unsafe {
                sys::serval_fountain_decode_block(
                    k,
                    packet_bytes,
                    &raw_cfg,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    k,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            };
            ServalError::from_status(st)?;
            return Ok(FountainDecodeStats::from_raw(raw_stats));
        }
        for out in outputs.iter() {
            if out.len() < packet_bytes {
                return Err(ServalError::InvalidSize);
            }
        }
        let out_row = |i: usize| outputs[i].as_mut_ptr();
        // SAFETY: Mutually disjoint exclusive slices, each validated `>= packet_bytes` bytes.
        unsafe {
            Self::decode_block_stateless_scatter_raw(
                k,
                packet_bytes,
                &raw_cfg,
                packet_ids,
                packets,
                out_row,
                pool,
                scratch,
            )
        }
    }

    /// Stateless, borrowed zero-copy, thread-safe Mode 1 block decode into optional caller slices
    /// (`outputs.len() == k`), skipping surviving source copies where `outputs[i]` is `None`.
    ///
    /// Lost source slots MUST be `Some(buf)` with `buf.len() >= packet_bytes` (native returns
    /// [`ServalError::InvalidArgument`] if a lost source slot is `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_block_stateless_missing_into<P: AsRef<[u8]>>(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        packet_ids: &[u32],
        packets: &[P],
        outputs: &mut [Option<&mut [u8]>],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        check_abi()?;
        if k == 0 || k > FOUNTAIN_MAX_K {
            return Err(ServalError::InvalidArgument);
        }
        if packet_bytes == 0 || FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0 {
            return Err(ServalError::InvalidSize);
        }
        if config.num_threads > MAX_THREADS {
            return Err(ServalError::InvalidArgument);
        }
        if packet_ids.len() != packets.len() {
            return Err(ServalError::InvalidArgument);
        }
        let pkt_count =
            u32::try_from(packet_ids.len()).map_err(|_| ServalError::InvalidArgument)?;
        if outputs.len() != (k as usize) {
            return Err(ServalError::InvalidSize);
        }
        let raw_cfg = config.to_raw();
        if pkt_count == 0 {
            let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
            let (sc_ptr, sc_len) = unpack_scratch(scratch);
            let mut raw_stats = sys::serval_fountain_decode_stats_t::default();
            // SAFETY: Zero-packet call validates config & scratch and returns `NeedMorePackets`.
            let st = unsafe {
                sys::serval_fountain_decode_block(
                    k,
                    packet_bytes,
                    &raw_cfg,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    k,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            };
            ServalError::from_status(st)?;
            return Ok(FountainDecodeStats::from_raw(raw_stats));
        }
        for opt in outputs.iter() {
            if let Some(slice) = opt.as_deref() {
                if slice.len() < packet_bytes {
                    return Err(ServalError::InvalidSize);
                }
            }
        }
        let out_row = |i: usize| match outputs[i].as_deref_mut() {
            Some(slice) => slice.as_mut_ptr(),
            None => ptr::null_mut(),
        };
        // SAFETY: Non-null entries come from mutually disjoint `&mut [u8]` slices `>= packet_bytes`.
        unsafe {
            Self::decode_block_stateless_scatter_raw(
                k,
                packet_bytes,
                &raw_cfg,
                packet_ids,
                packets,
                out_row,
                pool,
                scratch,
            )
        }
    }

    /// Stateless, borrowed zero-copy, thread-safe contiguous Mode 1 block decode (zero Rust heap
    /// allocations at all block sizes, and zero native heap allocations when `scratch` is sized
    /// via [`Self::decode_block_stateless_scratch_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_block_stateless_flat_into(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        packet_ids: &[u32],
        packets_flat: &[u8],
        in_row_stride: usize,
        packet_lens: Option<&[usize]>,
        out_flat: &mut [u8],
        out_row_stride: usize,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        check_abi()?;
        if k == 0 || k > FOUNTAIN_MAX_K {
            return Err(ServalError::InvalidArgument);
        }
        if packet_bytes == 0 || FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0 {
            return Err(ServalError::InvalidSize);
        }
        if config.num_threads > MAX_THREADS {
            return Err(ServalError::InvalidArgument);
        }
        let pkt_count =
            u32::try_from(packet_ids.len()).map_err(|_| ServalError::InvalidArgument)?;
        if let Some(lens) = packet_lens {
            if lens.len() != packet_ids.len() {
                return Err(ServalError::InvalidArgument);
            }
        }
        let raw_cfg = config.to_raw();
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut raw_stats = sys::serval_fountain_decode_stats_t::default();
        if pkt_count == 0 {
            // SAFETY: Zero-packet call validates config & scratch and returns `NeedMorePackets`.
            let st = unsafe {
                sys::serval_fountain_decode_block_contiguous(
                    k,
                    packet_bytes,
                    &raw_cfg,
                    ptr::null(),
                    ptr::null(),
                    0,
                    in_row_stride,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    out_row_stride,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            };
            ServalError::from_status(st)?;
            return Ok(FountainDecodeStats::from_raw(raw_stats));
        }

        let eff_out_stride = if out_row_stride == 0 {
            packet_bytes
        } else {
            out_row_stride
        };
        if eff_out_stride < packet_bytes {
            return Err(ServalError::InvalidSize);
        }
        let out_required = (k as usize)
            .checked_sub(1)
            .and_then(|km1| km1.checked_mul(eff_out_stride))
            .and_then(|off| off.checked_add(packet_bytes))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < out_required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();
        let lens_ptr = match packet_lens {
            Some(l) if !l.is_empty() => l.as_ptr(),
            _ => ptr::null(),
        };
        // SAFETY: `packets_flat` (shared) and `out_flat` / `scratch` (exclusive) are disjoint;
        // `out_len` was read before `out_ptr`; native C validates input extent before reading.
        let st = unsafe {
            sys::serval_fountain_decode_block_contiguous(
                k,
                packet_bytes,
                &raw_cfg,
                packet_ids.as_ptr(),
                packets_flat.as_ptr(),
                packets_flat.len(),
                in_row_stride,
                lens_ptr,
                pkt_count,
                out_ptr,
                out_len,
                out_row_stride,
                pool_ptr,
                sc_ptr,
                sc_len,
                &mut raw_stats,
            )
        };
        ServalError::from_status(st)?;
        Ok(FountainDecodeStats::from_raw(raw_stats))
    }

    /// Stateless, borrowed zero-copy, thread-safe Mode 1 block decode returning `k` owned
    /// `Vec<u8>` source packets plus decode diagnostics.
    ///
    /// Projects `AsRef<[u8]>` strictly once per packet and validates every row's ID and length
    /// in native C order before allocating `k` uninitialized output rows (no zero-fill, no second
    /// copy).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_block_stateless<P: AsRef<[u8]>>(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        packet_ids: &[u32],
        packets: &[P],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<(Vec<Vec<u8>>, FountainDecodeStats)> {
        check_abi()?;
        if k == 0 || k > FOUNTAIN_MAX_K {
            return Err(ServalError::InvalidArgument);
        }
        if packet_bytes == 0 || FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0 {
            return Err(ServalError::InvalidSize);
        }
        if config.num_threads > MAX_THREADS {
            return Err(ServalError::InvalidArgument);
        }
        if packet_ids.len() != packets.len() {
            return Err(ServalError::InvalidArgument);
        }
        let pkt_count =
            u32::try_from(packet_ids.len()).map_err(|_| ServalError::InvalidArgument)?;
        let raw_cfg = config.to_raw();
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let mut raw_stats = sys::serval_fountain_decode_stats_t::default();
        if pkt_count == 0 {
            let (sc_ptr, sc_len) = unpack_scratch(scratch);
            // SAFETY: Zero-packet call validates config & scratch and returns `NeedMorePackets`.
            let st = unsafe {
                sys::serval_fountain_decode_block(
                    k,
                    packet_bytes,
                    &raw_cfg,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    k,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            };
            ServalError::from_status(st)?;
            return Err(ServalError::InternalError);
        }

        // 1. Project every packet's `AsRef<[u8]>` strictly once and validate IDs/lengths in C order
        //    BEFORE allocating `k * packet_bytes` output storage.
        let n = packets.len();
        let mut in_ptrs = try_vec_with_capacity::<*const u8>(n)?;
        let mut in_lens = try_vec_with_capacity::<usize>(n)?;
        for (&id, pkt) in packet_ids.iter().zip(packets.iter()) {
            let bytes = pkt.as_ref();
            let len = bytes.len();
            if !FountainEncoder::is_valid_packet_id(k, id) {
                return Err(ServalError::CapacityExceeded);
            }
            if !is_admissible_fountain_packet_len(k, packet_bytes, id, len) {
                return Err(ServalError::InvalidSize);
            }
            in_ptrs.push(bytes.as_ptr());
            in_lens.push(len);
        }
        if let Some(b) = scratch.as_deref() {
            let eff_threads = pool.map_or(1, ThreadPool::num_threads);
            // SAFETY: ABI v1 verified above; `raw_cfg` is valid aligned stack storage.
            let req = unsafe {
                sys::serval_fountain_decode_block_scratch_bytes(
                    k,
                    packet_bytes,
                    pkt_count,
                    &raw_cfg,
                    eff_threads,
                )
            };
            if req == 0 {
                return Err(ServalError::InvalidSize);
            }
            if b.len() < req {
                return Err(ServalError::WorkspaceTooSmall);
            }
        }
        let (sc_ptr, sc_len) = unpack_scratch(scratch);

        // 2. Allocate `k` uninitialized output rows and pointer table, decode directly into them.
        let k_usize = k as usize;
        let mut rows = try_vec_with_capacity::<Vec<u8>>(k_usize)?;
        for _ in 0..k_usize {
            rows.push(try_vec_uninit(packet_bytes)?);
        }
        let mut out_ptrs = try_vec_with_capacity::<*mut u8>(k_usize)?;
        for r in rows.iter_mut() {
            out_ptrs.push(r.spare_capacity_mut().as_mut_ptr().cast::<u8>());
        }
        // SAFETY: Every input pointer was derived from a single live `as_ref()` view; every output
        // row is a distinct owned allocation with spare capacity `>= packet_bytes` unaliased during
        // the call; `pool` and `scratch` stay borrowed through synchronous return.
        let st = unsafe {
            sys::serval_fountain_decode_block(
                k,
                packet_bytes,
                &raw_cfg,
                packet_ids.as_ptr(),
                in_ptrs.as_ptr(),
                in_lens.as_ptr(),
                pkt_count,
                out_ptrs.as_ptr(),
                k,
                pool_ptr,
                sc_ptr,
                sc_len,
                &mut raw_stats,
            )
        };
        ServalError::from_status(st)?;
        for r in rows.iter_mut() {
            // SAFETY: Native success wrote exactly `packet_bytes <= capacity` bytes per row.
            unsafe { r.set_len(packet_bytes) };
        }
        Ok((rows, FountainDecodeStats::from_raw(raw_stats)))
    }

    /// Transactionally resets this decoder for a new block `(k, packet_bytes)`,
    /// preserving the decoder's existing configuration (including `num_threads`).
    pub fn reset(&mut self, k: u32, packet_bytes: usize) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; NULL cfg preserves config.
        let st = unsafe {
            sys::serval_fountain_decoder_reset(self.raw.as_ptr(), k, packet_bytes, ptr::null())
        };
        ServalError::from_status(st)
    }

    /// Transactionally resets this decoder with a new configuration.
    pub fn reset_with_config(
        &mut self,
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
    ) -> Result<()> {
        let raw_cfg = config.to_raw();
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; `raw_cfg` lives through call.
        let st = unsafe {
            sys::serval_fountain_decoder_reset(self.raw.as_ptr(), k, packet_bytes, &raw_cfg)
        };
        ServalError::from_status(st)
    }

    fn fail_one_shot(&mut self, err: ServalError) -> ServalError {
        match self.clean_one_shot() {
            Ok(()) => err,
            Err(cleanup_err) => cleanup_err,
        }
    }

    /// Resets block state to an empty initialized decoder (config and `num_threads` preserved).
    ///
    /// Uses native C's documented one-shot clean-empty postcondition (`serval_c.h`: "On ANY
    /// error ... internal state is reset cleanly to an empty initialized decoder") via a
    /// zero-packet `decode_block`, rather than `reset()` (which preserves prior state on
    /// failure). Expected result is `NEED_MORE_PACKETS`; any other status means cleanup itself
    /// failed and is returned instead of being silently dropped.
    fn clean_one_shot(&mut self) -> Result<()> {
        // SAFETY: Live, exclusively borrowed handle; zero-count call with NULL arrays reads
        // and writes no caller memory.
        let st = unsafe {
            sys::serval_fountain_decoder_decode_block(
                self.raw.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
            )
        };
        if st == sys::SERVAL_STATUS_NEED_MORE_PACKETS {
            Ok(())
        } else {
            match ServalError::from_status(st) {
                Ok(()) => Err(ServalError::InternalError),
                Err(cleanup_err) => Err(cleanup_err),
            }
        }
    }

    /// Ingests one received systematic or repair packet.
    ///
    /// Native C validates (in this order) packet ID bounds (`CapacityExceeded`), then exact wire
    /// length (`InvalidSize`, including empty slices): both `S` and `align_up(S, 4)` are accepted
    /// for source and Tier-8 repair packets (trailing slack bytes are ignored), while Tier-16/32
    /// repairs require exact `align_up(S, 4)`. Returns [`ServalError::DuplicatePacket`] if
    /// `packet_id` is already retained.
    pub fn add_packet(&mut self, packet_id: u32, data: &[u8]) -> Result<()> {
        let data_len = data.len();
        // SAFETY: `self.raw` is valid and exclusively borrowed; `data.as_ptr()` is non-null
        // (dangling when empty) and readable for `data_len` bytes; native C rejects a zero
        // length before reading.
        let st = unsafe {
            sys::serval_fountain_decoder_add_packet(
                self.raw.as_ptr(),
                packet_id,
                data.as_ptr(),
                data_len,
            )
        };
        ServalError::from_status(st)
    }

    /// Returns `true` once `k` distinct valid packets have been accepted.
    pub fn can_decode(&self) -> bool {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_can_decode(self.raw.as_ptr()) != 0 }
    }

    /// Reconstructs all `k` source packets into caller-supplied disjoint slices
    /// (`outputs.len() == source_count()`, each `outputs[i].len() >= packet_bytes()`).
    /// Writes exact `packet_bytes()` bytes per row.
    pub fn decode_into(&mut self, outputs: &mut [&mut [u8]]) -> Result<()> {
        let k = self.source_count();
        let s = self.packet_bytes();
        if outputs.len() != (k as usize) {
            return Err(ServalError::InvalidSize);
        }
        for out in outputs.iter() {
            if out.len() < s {
                return Err(ServalError::InvalidSize);
            }
        }

        let row = |i: usize| outputs[i].as_mut_ptr();
        // SAFETY: Rust `&mut [&mut [u8]]` guarantees pairwise disjointness; every row has at
        // least `s` writable bytes and remains borrowed for the synchronous FFI call.
        unsafe { self.decode_scatter_raw(row) }
    }

    /// Shared scatter decode core: builds the `k`-entry output pointer table from `row(i)`
    /// (on-stack for `k <= 64`, reusable per-handle scratch above, so zero Rust heap allocations
    /// in steady state), invokes native `decode` once, and clears the scratch.
    ///
    /// # Safety
    /// For every `i < k`, `row(i)` must return NULL (surviving source rows only) or a pointer
    /// valid for writes of `packet_bytes()` bytes for the whole call, pairwise disjoint.
    unsafe fn decode_scatter_raw(&mut self, mut row: impl FnMut(usize) -> *mut u8) -> Result<()> {
        let k = self.source_count();
        let n = k as usize;
        let raw = self.raw.as_ptr();
        if n <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            for (i, dst) in ptrs.iter_mut().enumerate().take(n) {
                *dst = row(i);
            }
            // SAFETY: Upheld by the caller contract; the table holds exactly `k` entries.
            let st = unsafe { sys::serval_fountain_decoder_decode(raw, ptrs.as_ptr(), k) };
            ServalError::from_status(st)
        } else {
            let guard = ClearScratchGuard(&mut self.scratch);
            reserve_scratch(&mut guard.0.ptrs, n)?;
            for i in 0..n {
                guard.0.ptrs.push(row(i));
            }
            // SAFETY: Upheld by the caller contract; the table holds exactly `k` entries.
            let st = unsafe { sys::serval_fountain_decoder_decode(raw, guard.0.ptrs.as_ptr(), k) };
            ServalError::from_status(st)
        }
    }

    /// Reconstructs missing (and any requested surviving) source packets into caller-supplied
    /// optional slices (`outputs.len() == source_count()`).
    ///
    /// Surviving source slots may be `None` to skip copying; lost source slots MUST be `Some(buf)`
    /// with `buf.len() >= packet_bytes()` (C returns [`ServalError::InvalidArgument`] if any lost
    /// source slot is `None`).
    pub fn decode_missing_into(&mut self, outputs: &mut [Option<&mut [u8]>]) -> Result<()> {
        let k = self.source_count();
        let s = self.packet_bytes();
        if outputs.len() != (k as usize) {
            return Err(ServalError::InvalidSize);
        }
        for opt in outputs.iter() {
            if let Some(slice) = opt.as_deref() {
                if slice.len() < s {
                    return Err(ServalError::InvalidSize);
                }
            }
        }

        let row = |i: usize| match outputs[i].as_deref_mut() {
            Some(slice) => slice.as_mut_ptr(),
            None => ptr::null_mut(),
        };
        // SAFETY: Non-null entries come from disjoint `&mut [u8]` slices each `>= s` bytes; null
        // entries explicitly tell C to skip copying surviving source rows.
        unsafe { self.decode_scatter_raw(row) }
    }

    /// Decode into a tightly-packed `k * packet_bytes()` contiguous output slice
    /// (zero Rust heap allocations).
    pub fn decode_flat_into(&mut self, out_flat: &mut [u8]) -> Result<()> {
        self.decode_strided_into(out_flat, 0)
    }

    /// Decode into a strided contiguous output slice (`row_stride == 0` defaults to `packet_bytes()`,
    /// zero Rust heap allocations).
    pub fn decode_strided_into(&mut self, out_flat: &mut [u8], row_stride: usize) -> Result<()> {
        let k = self.source_count() as usize;
        let s = self.packet_bytes();
        let eff_stride = if row_stride == 0 { s } else { row_stride };
        if eff_stride < s {
            return Err(ServalError::InvalidSize);
        }
        let required = k
            .checked_sub(1)
            .and_then(|km1| km1.checked_mul(eff_stride))
            .and_then(|off| off.checked_add(s))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();
        // SAFETY: `out_flat` is exclusively borrowed with `out_len >= required` writable bytes;
        // `out_len` was read before deriving `out_ptr` (Stacked Borrows safe).
        let st = unsafe {
            sys::serval_fountain_decoder_decode_contiguous(
                self.raw.as_ptr(),
                out_ptr,
                out_len,
                row_stride,
            )
        };
        ServalError::from_status(st)
    }

    /// Reconstructs all `k` source packets into a single contiguous `Vec<u8>` of length `k * packet_bytes()`.
    pub fn decode_flat(&mut self) -> Result<Vec<u8>> {
        if !self.can_decode() {
            return Err(ServalError::NeedMorePackets);
        }
        let k = self.source_count() as usize;
        let s = self.packet_bytes();
        let total = k.checked_mul(s).ok_or(ServalError::InvalidSize)?;
        if total == 0 {
            return Err(ServalError::InvalidSize);
        }
        let mut flat = try_vec_uninit(total)?;
        let out_ptr = flat.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        // SAFETY: `out_ptr` addresses `total = k * s` bytes of owned spare capacity that no Rust
        // reference aliases; with `row_stride == 0` native code writes all `k` rows of `s` bytes.
        let st = unsafe {
            sys::serval_fountain_decoder_decode_contiguous(self.raw.as_ptr(), out_ptr, total, 0)
        };
        ServalError::from_status(st)?;
        // SAFETY: Native success initialized all `total` bytes (`k` tightly packed rows).
        unsafe { flat.set_len(total) };
        Ok(flat)
    }

    /// Reconstructs all `k` source packets, returning `k` owned `Vec<u8>` payloads of length `packet_bytes()`.
    ///
    /// Final rows are allocated before the native decode writes directly into them (no second
    /// flat copy); a Rust allocation failure leaves decoder state untouched.
    pub fn decode(&mut self) -> Result<Vec<Vec<u8>>> {
        if !self.can_decode() {
            return Err(ServalError::NeedMorePackets);
        }
        let k = self.source_count() as usize;
        let s = self.packet_bytes();
        let mut rows = try_vec_with_capacity::<Vec<u8>>(k)?;
        for _ in 0..k {
            rows.push(try_vec_uninit(s)?);
        }
        let row = |i: usize| rows[i].spare_capacity_mut().as_mut_ptr().cast::<u8>();
        // SAFETY: Distinct owned rows with spare capacity `>= s` that no Rust reference aliases.
        unsafe { self.decode_scatter_raw(row)? };
        for r in rows.iter_mut() {
            // SAFETY: Native success wrote exactly `s <= capacity` bytes into every row.
            unsafe { r.set_len(s) };
        }
        Ok(rows)
    }

    /// One-shot staged block decode into caller-supplied disjoint slices.
    ///
    /// Resets internal block state, ingests all `packets` with their `packet_ids` (accepting
    /// both `S` and `align_up(S, 4)` for source/Tier-8 packets), and reconstructs all `k` source
    /// packets. Projects `AsRef<[u8]>` strictly once per packet. On success, decoder stats and
    /// state remain reusable; on **any** error (including Rust preflight validation errors),
    /// internal block state is cleanly reset to an empty initialized decoder preserving config
    /// and `num_threads` (if that native cleanup itself fails, its error is returned instead).
    pub fn decode_block_into<P: AsRef<[u8]>>(
        &mut self,
        packet_ids: &[u32],
        packets: &[P],
        outputs: &mut [&mut [u8]],
    ) -> Result<()> {
        if packet_ids.len() != packets.len() {
            return Err(self.fail_one_shot(ServalError::InvalidArgument));
        }
        let pkt_count = match u32::try_from(packet_ids.len()) {
            Ok(c) => c,
            Err(_) => return Err(self.fail_one_shot(ServalError::InvalidArgument)),
        };
        if pkt_count == 0 {
            // Native C clears the decoder and reports `NeedMorePackets` before inspecting any
            // output pointers, count, or stride; mirror that precedence exactly.
            return Err(self.fail_one_shot(ServalError::NeedMorePackets));
        }
        let k = self.source_count();
        let s = self.packet_bytes();
        if outputs.len() != (k as usize) {
            return Err(self.fail_one_shot(ServalError::InvalidSize));
        }
        for out in outputs.iter() {
            if out.len() < s {
                return Err(self.fail_one_shot(ServalError::InvalidSize));
            }
        }

        if packets.len() <= STACK_PTR_CAP && outputs.len() <= STACK_PTR_CAP {
            let mut in_ptrs = [ptr::null::<u8>(); STACK_PTR_CAP];
            let mut in_lens = [0usize; STACK_PTR_CAP];
            for ((dst_p, dst_l), pkt) in in_ptrs
                .iter_mut()
                .zip(in_lens.iter_mut())
                .zip(packets.iter())
            {
                let bytes = pkt.as_ref();
                let len = bytes.len();
                *dst_l = len;
                // Non-null (dangling for empty slices): native C then rejects a zero length
                // with `InvalidSize` (identical to `decode_block`) instead of a NULL pointer.
                *dst_p = bytes.as_ptr();
            }
            let mut out_ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            for (dst, out) in out_ptrs.iter_mut().zip(outputs.iter_mut()) {
                *dst = out.as_mut_ptr();
            }
            let (ids_ptr, ptrs_ptr, lens_ptr) =
                (packet_ids.as_ptr(), in_ptrs.as_ptr(), in_lens.as_ptr());
            // SAFETY: Every `(in_ptrs[i], in_lens[i])` pair comes from a single `as_ref()` view;
            // `outputs` are mutually disjoint and disjoint from inputs; every output row has `>= s`
            // writable bytes and stays borrowed through synchronous return.
            let st = unsafe {
                sys::serval_fountain_decoder_decode_block(
                    self.raw.as_ptr(),
                    ids_ptr,
                    ptrs_ptr,
                    lens_ptr,
                    pkt_count,
                    out_ptrs.as_ptr(),
                    k,
                )
            };
            ServalError::from_status(st)
        } else {
            let reserved = {
                let sc = &mut self.scratch;
                reserve_scratch(&mut sc.ptrs, packets.len())
                    .and_then(|()| reserve_scratch(&mut sc.lens, packets.len()))
                    .and_then(|()| reserve_scratch(&mut sc.ptrs2, outputs.len()))
            };
            if let Err(e) = reserved {
                self.scratch.clear();
                return Err(self.fail_one_shot(e));
            }
            let guard = ClearScratchGuard(&mut self.scratch);
            for pkt in packets {
                let bytes = pkt.as_ref();
                guard.0.lens.push(bytes.len());
                guard.0.ptrs.push(bytes.as_ptr().cast_mut());
            }
            for out in outputs.iter_mut() {
                let o: &mut [u8] = out;
                guard.0.ptrs2.push(o.as_mut_ptr());
            }
            // SAFETY: Same single-projection (input pointers are only read; `*mut`/`*const`
            // share layout), disjointness, capacity, and borrow lifetime guarantees as above.
            let st = unsafe {
                sys::serval_fountain_decoder_decode_block(
                    self.raw.as_ptr(),
                    packet_ids.as_ptr(),
                    guard.0.ptrs.as_ptr().cast::<*const u8>(),
                    guard.0.lens.as_ptr(),
                    pkt_count,
                    guard.0.ptrs2.as_ptr(),
                    k,
                )
            };
            ServalError::from_status(st)
        }
    }

    /// One-shot contiguous block decode (zero Rust heap allocations).
    ///
    /// `in_row_stride == 0` defaults to `max_repair_wire_bytes(S)`; `out_row_stride == 0`
    /// defaults to `packet_bytes()`. If `packet_lens` is `None`, canonical wire lengths by
    /// `packet_id` are assumed. Rust validates `packet_lens` count and output buffer bounds;
    /// native C validates input extent bounds before reading. On any error, internal block
    /// state is reset cleanly to an empty initialized decoder (if that native cleanup itself
    /// fails, its error is returned instead).
    pub fn decode_block_flat_into(
        &mut self,
        packet_ids: &[u32],
        packets_flat: &[u8],
        in_row_stride: usize,
        packet_lens: Option<&[usize]>,
        out_flat: &mut [u8],
        out_row_stride: usize,
    ) -> Result<()> {
        let pkt_count = match u32::try_from(packet_ids.len()) {
            Ok(c) => c,
            Err(_) => return Err(self.fail_one_shot(ServalError::InvalidArgument)),
        };
        if let Some(lens) = packet_lens {
            if lens.len() != packet_ids.len() {
                return Err(self.fail_one_shot(ServalError::InvalidArgument));
            }
        }
        if pkt_count == 0 {
            // Native C clears the decoder and reports `NeedMorePackets` before inspecting any
            // output pointer, size, or stride; mirror that precedence exactly.
            return Err(self.fail_one_shot(ServalError::NeedMorePackets));
        }
        let k = self.source_count() as usize;
        let s = self.packet_bytes();
        let eff_out_stride = if out_row_stride == 0 {
            s
        } else {
            out_row_stride
        };
        if eff_out_stride < s {
            return Err(self.fail_one_shot(ServalError::InvalidSize));
        }
        let out_required = match k
            .checked_sub(1)
            .and_then(|km1| km1.checked_mul(eff_out_stride))
            .and_then(|off| off.checked_add(s))
        {
            Some(req) => req,
            None => return Err(self.fail_one_shot(ServalError::InvalidSize)),
        };
        let out_len = out_flat.len();
        if out_len < out_required || out_len == 0 {
            return Err(self.fail_one_shot(ServalError::InvalidSize));
        }

        let (ids_ptr, pkts_ptr, pkts_len, lens_ptr) = {
            let p_len = packets_flat.len();
            // Non-null (dangling when empty): native C then rejects an undersized input extent
            // with `InvalidSize`, matching the slice and allocating APIs.
            let p_ptr = packets_flat.as_ptr();
            let l_ptr = match packet_lens {
                Some(l) if !l.is_empty() => l.as_ptr(),
                _ => ptr::null(),
            };
            (packet_ids.as_ptr(), p_ptr, p_len, l_ptr)
        };
        let out_ptr = out_flat.as_mut_ptr();

        // SAFETY: `packets_flat` (shared) and `out_flat` (exclusive) cannot alias; `out_len`
        // was read before deriving `out_ptr`; an empty `packet_lens` is normalized to `NULL`,
        // while an empty `packets_flat` is passed as a dangling non-null pointer whose zero
        // extent C rejects before any read; C validates the full input extent before reading.
        let st = unsafe {
            sys::serval_fountain_decoder_decode_block_contiguous(
                self.raw.as_ptr(),
                ids_ptr,
                pkts_ptr,
                pkts_len,
                in_row_stride,
                lens_ptr,
                pkt_count,
                out_ptr,
                out_len,
                out_row_stride,
            )
        };
        ServalError::from_status(st)
    }

    /// One-shot block decode returning `k` owned `Vec<u8>` source packets.
    ///
    /// Projects each packet's `AsRef<[u8]>` exactly once, validates every row in native C order
    /// (packet ID range -> `CapacityExceeded`, then admitted wire length -> `InvalidSize`), then
    /// stages native ingestion exactly like native `decode_block` (clean decoder, `add_packet`
    /// in row order), so duplicate (`DuplicatePacket`), surplus-retention, and insufficient-count
    /// (`NeedMorePackets`) semantics are native's own. All of this happens before allocating
    /// `k * S` output storage; final rows are then allocated before the native decode writes
    /// directly into them (no second copy).
    ///
    /// On success, decoder state and stats remain populated and reusable. On any error
    /// (including Rust allocation failure) block state is reset to a clean empty decoder; in the
    /// defensive case where that native cleanup itself fails, the cleanup error is returned
    /// instead of the original error.
    pub fn decode_block<P: AsRef<[u8]>>(
        &mut self,
        packet_ids: &[u32],
        packets: &[P],
    ) -> Result<Vec<Vec<u8>>> {
        if packet_ids.len() != packets.len() {
            return Err(self.fail_one_shot(ServalError::InvalidArgument));
        }
        let pkt_count = match u32::try_from(packet_ids.len()) {
            Ok(c) => c,
            Err(_) => return Err(self.fail_one_shot(ServalError::InvalidArgument)),
        };
        if pkt_count == 0 {
            return Err(self.fail_one_shot(ServalError::NeedMorePackets));
        }
        let k_u32 = self.source_count();
        let k = k_u32 as usize;
        let s = self.packet_bytes();
        let n = packets.len();

        // 1. Project every packet's `AsRef<[u8]>` exactly once into reusable `(ptr, len)` scratch.
        //    A panic-safe `ClearScratchGuard` ensures no stale pointers persist if `as_ref()` unwinds.
        let reserved = {
            let sc = &mut self.scratch;
            reserve_scratch(&mut sc.ptrs, n).and_then(|()| reserve_scratch(&mut sc.lens, n))
        };
        if let Err(e) = reserved {
            self.scratch.clear();
            return Err(self.fail_one_shot(e));
        }
        {
            let guard = ClearScratchGuard(&mut self.scratch);
            for pkt in packets {
                let bytes = pkt.as_ref();
                guard.0.lens.push(bytes.len());
                guard.0.ptrs.push(bytes.as_ptr().cast_mut());
            }

            // 2. Validate rows in native C order (`serval_c.cpp` decode_block): per row, packet ID
            //    range (`CapacityExceeded`) then admitted wire length (`InvalidSize`).
            for (i, &id) in packet_ids.iter().enumerate() {
                if !FountainEncoder::is_valid_packet_id(k_u32, id) {
                    drop(guard);
                    return Err(self.fail_one_shot(ServalError::CapacityExceeded));
                }
                if !is_admissible_fountain_packet_len(k_u32, s, id, guard.0.lens[i]) {
                    drop(guard);
                    return Err(self.fail_one_shot(ServalError::InvalidSize));
                }
            }
            // 3. Stage native ingestion exactly like native `decode_block` (clean decoder, then
            //    `add_packet` in row order), so duplicate / surplus-retention semantics and status
            //    precedence are native's own -- still BEFORE allocating any `K * S` output storage.
            //    Drop `guard` before `fail_one_shot` so `&mut self` borrows cleanly.
            let raw = self.raw.as_ptr();
            // SAFETY: Zero-count one-shot reset with NULL arrays leaves an empty initialized decoder.
            let clean_st = unsafe {
                sys::serval_fountain_decoder_decode_block(
                    raw,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                )
            };
            if clean_st != sys::SERVAL_STATUS_NEED_MORE_PACKETS {
                drop(guard);
                return Err(match ServalError::from_status(clean_st) {
                    Ok(()) => ServalError::InternalError,
                    Err(cleanup_err) => cleanup_err,
                });
            }
            for (i, &id) in packet_ids.iter().enumerate() {
                let (p, len) = (guard.0.ptrs[i], guard.0.lens[i]);
                // SAFETY: `(p, len)` comes from a single live `as_ref()` view borrowed for this
                // whole call (non-null even when empty, only read); the handle is exclusively borrowed.
                let st = unsafe { sys::serval_fountain_decoder_add_packet(raw, id, p, len) };
                if let Err(e) = ServalError::from_status(st) {
                    drop(guard);
                    return Err(self.fail_one_shot(e));
                }
            }
        }
        if !self.can_decode() {
            return Err(self.fail_one_shot(ServalError::NeedMorePackets));
        }

        // 4. Allocate final owned (uninitialized) rows BEFORE native decode, so any Rust
        //    allocation failure leaves the decoder in the documented clean-empty state, and a
        //    successful decode writes directly into them (no zero fill, no second copy).
        let mut rows = match try_vec_with_capacity::<Vec<u8>>(k) {
            Ok(v) => v,
            Err(e) => return Err(self.fail_one_shot(e)),
        };
        for _ in 0..k {
            match try_vec_uninit(s) {
                Ok(r) => rows.push(r),
                Err(e) => return Err(self.fail_one_shot(e)),
            }
        }
        let row = |i: usize| rows[i].spare_capacity_mut().as_mut_ptr().cast::<u8>();
        // SAFETY: Distinct owned rows with spare capacity `>= s` that no Rust reference aliases.
        if let Err(e) = unsafe { self.decode_scatter_raw(row) } {
            return Err(self.fail_one_shot(e));
        }
        for r in rows.iter_mut() {
            // SAFETY: Native success wrote exactly `s <= capacity` bytes into every row.
            unsafe { r.set_len(s) };
        }
        Ok(rows)
    }

    /// Configured source block size `K`.
    pub fn source_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_source_count(self.raw.as_ptr()) }
    }

    /// Dyadic FFT domain size `T = next_pow2(K)`.
    pub fn domain_size(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_domain_size(self.raw.as_ptr()) }
    }

    /// Configured source packet size `S` in bytes.
    pub fn packet_bytes(&self) -> usize {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_packet_bytes(self.raw.as_ptr()) }
    }

    /// Number of distinct systematic source packets received so far.
    pub fn received_source_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_received_source_count(self.raw.as_ptr()) }
    }

    /// Number of retained repair packets received so far.
    pub fn received_repair_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_received_repair_count(self.raw.as_ptr()) }
    }

    /// Total distinct retained packets (`received_source_count() + received_repair_count()`).
    pub fn received_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_received_count(self.raw.as_ptr()) }
    }

    /// Number of missing systematic source packets (`k - received_source_count()`).
    pub fn missing_source_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_missing_source_count(self.raw.as_ptr()) }
    }

    /// Highest field tier observed across retained packets.
    pub fn active_tier(&self) -> Option<Tier> {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        Tier::from_raw(unsafe { sys::serval_fountain_decoder_active_tier(self.raw.as_ptr()) })
    }

    /// Decode regime selected by the last decode call.
    pub fn last_regime(&self) -> FountainDecodeRegime {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        let raw = unsafe { sys::serval_fountain_decoder_last_regime(self.raw.as_ptr()) };
        FountainDecodeRegime::from_raw(raw).unwrap_or(FountainDecodeRegime::None)
    }

    /// Returns a snapshot of diagnostic statistics from the most recent decode.
    pub fn last_stats(&self) -> FountainDecodeStats {
        let mut raw = sys::serval_fountain_decode_stats_t::default();
        // SAFETY: `self.raw` is a valid handle and `raw` is writable aligned stack storage.
        let _ = unsafe { sys::serval_fountain_decoder_last_stats(self.raw.as_ptr(), &mut raw) };
        FountainDecodeStats::from_raw(raw)
    }

    /// Effective local worker thread count configured on this decoder.
    pub fn num_threads(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_decoder_num_threads(self.raw.as_ptr()) }
    }

    /// Returns exact external scratch bytes required for [`Self::verify_extra_packet`]
    /// (including 63-byte alignment slack), or `Ok(0)` on invalid arguments / overflow.
    pub fn verify_extra_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        // SAFETY: ABI v1 verified; `raw_cfg` is valid aligned stack storage.
        Ok(unsafe {
            sys::serval_fountain_decoder_verify_extra_scratch_bytes(
                k,
                packet_bytes,
                &raw_cfg,
                max_threads,
            )
        })
    }

    /// Verifies an additional `(K+1)`-th packet against this decoder's canonical physical-`K`
    /// basis without mutating decoder state (`7.4a`, `&self`, zero Rust heap allocations).
    ///
    /// Returns:
    /// - `Ok(true)` when the extra packet is algebraically consistent (`syndrome == 0`).
    /// - `Ok(false)` when wire corruption is detected (`syndrome != 0`).
    /// - `Err(...)` on preflight or resource errors in strict native precedence:
    ///   [`ServalError::NeedMorePackets`] (`!self.can_decode()`),
    ///   [`ServalError::CapacityExceeded`] (out-of-range `packet_id`),
    ///   [`ServalError::DuplicatePacket`] (`packet_id` already in the canonical physical-`K` set;
    ///   displaced surplus repairs are accepted as distinct verification points),
    ///   [`ServalError::InvalidSize`] (inadmissible `data.len()`),
    ///   [`ServalError::WorkspaceTooSmall`] (undersized caller `scratch`), or
    ///   [`ServalError::OutOfMemory`].
    ///
    /// Passing `scratch = Some(buf)` sized via [`Self::verify_extra_scratch_bytes`] avoids
    /// temporary native heap allocations as well.
    pub fn verify_extra_packet(
        &self,
        packet_id: u32,
        data: &[u8],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<bool> {
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        // Sentinel `-1`: native writes `1` ONLY on `SERVAL_STATUS_OK`, writes `0` ONLY on
        // algebraic corruption (`SERVAL_STATUS_INVALID_ARGUMENT`), and leaves it untouched on
        // every preflight `SERVAL_STATUS_INVALID_ARGUMENT`.
        let mut consistent: c_int = -1;
        // SAFETY: `self.raw` is a live `!Sync` handle; `data.as_ptr()` is non-null even when
        // empty (native validates `data_bytes` before reading); `consistent`, `pool`, and
        // `scratch` stay valid and mutually disjoint through synchronous return.
        let st = unsafe {
            sys::serval_fountain_decoder_verify_extra_packet(
                self.raw.as_ptr(),
                packet_id,
                data.as_ptr(),
                data.len(),
                &mut consistent,
                pool_ptr,
                sc_ptr,
                sc_len,
            )
        };
        if st == sys::SERVAL_STATUS_OK {
            if consistent == 1 {
                Ok(true)
            } else {
                Err(ServalError::InternalError)
            }
        } else if st == sys::SERVAL_STATUS_INVALID_ARGUMENT && consistent == 0 {
            Ok(false)
        } else {
            match ServalError::from_status(st) {
                Ok(()) => Err(ServalError::InternalError),
                Err(e) => Err(e),
            }
        }
    }
}

/// Compact 1-bit-per-input-slot mask recording which packet slots in a [`FountainDecodePlan`]
/// are Tier-16/32 repairs requiring `align_up(packet_bytes, 4)` wire length.
///
/// Uses zero Rust heap allocations whenever all input slots share the same admission rule or
/// `packet_ids.len() <= 1,024`, falling back to a fallible `Vec<u64>` only for larger mixed plans.
enum PlanWireMask {
    AllAllowUnaligned,
    AllRequireAligned,
    Inline([u64; 16]),
    Heap(Vec<u64>),
}

impl PlanWireMask {
    #[inline]
    const fn slot_requires_aligned(k: u32, packet_id: u32) -> bool {
        packet_id >= k
            && matches!(
                FountainEncoder::packet_tier(k, packet_id),
                Some(Tier::Tier16 | Tier::Tier32)
            )
    }

    fn from_packet_ids(k: u32, packet_ids: &[u32]) -> Result<Self> {
        let mut aligned_count = 0usize;
        for &id in packet_ids {
            if Self::slot_requires_aligned(k, id) {
                aligned_count += 1;
            }
        }
        if aligned_count == 0 {
            return Ok(Self::AllAllowUnaligned);
        }
        if aligned_count == packet_ids.len() {
            return Ok(Self::AllRequireAligned);
        }
        if packet_ids.len() <= 16 * 64 {
            let mut bits = [0u64; 16];
            for (i, &id) in packet_ids.iter().enumerate() {
                if Self::slot_requires_aligned(k, id) {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
            }
            return Ok(Self::Inline(bits));
        }
        let words = packet_ids.len().div_ceil(64);
        let mut bits = try_vec_with_capacity::<u64>(words)?;
        bits.resize(words, 0);
        for (i, &id) in packet_ids.iter().enumerate() {
            if Self::slot_requires_aligned(k, id) {
                bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Ok(Self::Heap(bits))
    }

    #[inline]
    fn requires_aligned(&self, idx: usize) -> bool {
        match self {
            Self::AllAllowUnaligned => false,
            Self::AllRequireAligned => true,
            Self::Inline(bits) => (bits[idx >> 6] & (1u64 << (idx & 63))) != 0,
            Self::Heap(bits) => (bits[idx >> 6] & (1u64 << (idx & 63))) != 0,
        }
    }
}

/// Immutable, packet-size-independent Mode 1 multi-stripe decode plan (`7.5a`, `Send + Sync`).
///
/// Factorizes a fixed packet-ID arrival pattern once (independent of payload byte length `S`),
/// then decodes any number of stripes sharing that erasure pattern — concurrently across threads
/// and even across distinct `packet_bytes` values — without re-solving the linear system.
///
/// # Examples
///
/// ```
/// use serval::{FountainConfig, FountainDecodePlan, FountainEncoder};
///
/// let k = 8u32;
/// let s = 64usize;
/// let sources: Vec<Vec<u8>> = (0..k).map(|i| vec![(i as u8).wrapping_mul(13); s]).collect();
/// let mut enc = FountainEncoder::new(k, s)?;
/// enc.encode_block(&sources)?;
///
/// // Lose sources 0 and 3; supply repairs 0 and 1 instead.
/// let mut ids = Vec::new();
/// let mut packets = Vec::new();
/// for i in 0..k {
///     if i != 0 && i != 3 {
///         ids.push(i);
///         packets.push(sources[i as usize].clone());
///     }
/// }
/// for r in 0..2u32 {
///     ids.push(FountainEncoder::repair_packet_id(k, r).unwrap());
///     packets.push(enc.emit_repair(r)?);
/// }
///
/// let plan = FountainDecodePlan::new(k, &ids, &FountainConfig::default(), None, None)?;
/// let (decoded, stats) = plan.decode_stripe(s, &packets, None, None)?;
/// assert_eq!(decoded, sources);
/// assert_eq!(stats.lost_source_count, 2);
/// # Ok::<(), serval::ServalError>(())
/// ```
pub struct FountainDecodePlan {
    raw: NonNull<sys::serval_fountain_decode_plan_t>,
    wire_mask: PlanWireMask,
}

// SAFETY: `serval_fountain_decode_plan_t` exclusively owns its internal workspace and metadata
// with zero per-handle TLS; transferring ownership across threads and dropping on another thread
// is sound.
unsafe impl Send for FountainDecodePlan {}

// SAFETY: Per `serval_c.h`, a constructed `serval_fountain_decode_plan_t` is strictly immutable:
// all `decode_stripe*` calls and getters take `const` pointers and write only to caller outputs
// and per-call scratch, while `Drop` takes `&mut self` so destruction can never race with `&self`.
unsafe impl Sync for FountainDecodePlan {}

impl Drop for FountainDecodePlan {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `serval_fountain_decode_plan_create` and is
        // exclusively owned by `self` until `Drop` runs exactly once.
        let _ = unsafe { sys::serval_fountain_decode_plan_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for FountainDecodePlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FountainDecodePlan")
            .field("k", &self.source_count())
            .field("domain_size", &self.domain_size())
            .field("input_packet_count", &self.input_packet_count())
            .field("lost_source_count", &self.lost_source_count())
            .field("dense_block_count", &self.dense_block_count())
            .field("sparse_repair_count", &self.sparse_repair_count())
            .field("active_tier", &self.active_tier())
            .finish()
    }
}

impl FountainDecodePlan {
    /// Returns required persistent workspace bytes for a plan over `(k, packet_ids, config)`,
    /// or `Ok(0)` on invalid arguments, duplicate/invalid IDs, insufficient packets, or overflow.
    pub fn workspace_bytes(k: u32, packet_ids: &[u32], config: &FountainConfig) -> Result<usize> {
        check_abi()?;
        let pkt_count = match u32::try_from(packet_ids.len()) {
            Ok(c) => c,
            Err(_) => return Ok(0),
        };
        let raw_cfg = config.to_raw();
        // SAFETY: ABI v1 verified; `packet_ids.as_ptr()` is non-null even when empty (native
        // checks `pkt_count < k` before reading); `raw_cfg` is valid aligned stack storage.
        Ok(unsafe {
            sys::serval_fountain_decode_plan_workspace_bytes(
                k,
                packet_ids.as_ptr(),
                pkt_count,
                &raw_cfg,
            )
        })
    }

    /// Returns exact external scratch bytes required to construct a plan via [`Self::new`]
    /// (including 63-byte alignment slack), or `Ok(0)` on invalid arguments / overflow.
    pub fn init_scratch_bytes(
        k: u32,
        packet_ids: &[u32],
        config: &FountainConfig,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        let pkt_count = match u32::try_from(packet_ids.len()) {
            Ok(c) => c,
            Err(_) => return Ok(0),
        };
        let raw_cfg = config.to_raw();
        // SAFETY: ABI v1 verified; `packet_ids.as_ptr()` is non-null even when empty (native
        // checks `pkt_count < k` before reading); `raw_cfg` is valid aligned stack storage.
        Ok(unsafe {
            sys::serval_fountain_decode_plan_init_scratch_bytes(
                k,
                packet_ids.as_ptr(),
                pkt_count,
                &raw_cfg,
                max_threads,
            )
        })
    }

    /// Returns conservative upper-bound external scratch bytes for decoding any stripe of
    /// `(k, packet_bytes, packet_count, config, max_threads)` (including 63-byte alignment slack),
    /// or `Ok(0)` on invalid arguments / overflow.
    ///
    /// `packet_count == 0` defaults to `k`; pass `packet_count >= actual_packet_count` whenever
    /// submitting more than `k` packets (surplus packets). For a tighter bound tailored to an
    /// already-constructed plan, see [`Self::plan_stripe_scratch_bytes`].
    pub fn stripe_scratch_bytes(
        k: u32,
        packet_bytes: usize,
        packet_count: u32,
        config: &FountainConfig,
        max_threads: u32,
    ) -> Result<usize> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        // SAFETY: ABI v1 verified; `raw_cfg` is valid aligned stack storage.
        Ok(unsafe {
            sys::serval_fountain_decode_plan_stripe_scratch_bytes(
                k,
                packet_bytes,
                packet_count,
                &raw_cfg,
                max_threads,
            )
        })
    }

    /// Returns exact external scratch bytes tailored to this specific plan for stripes of size
    /// `packet_bytes` and thread budget `max_threads` (always `<= Self::stripe_scratch_bytes(...)`),
    /// or `0` on invalid `packet_bytes` / `max_threads > MAX_THREADS` / overflow.
    pub fn plan_stripe_scratch_bytes(&self, packet_bytes: usize, max_threads: u32) -> usize {
        // SAFETY: Live immutable `Sync` plan handle.
        unsafe {
            sys::serval_fountain_decode_plan_plan_stripe_scratch_bytes(
                self.raw.as_ptr(),
                packet_bytes,
                max_threads,
            )
        }
    }

    /// Constructs a reusable, packet-size-independent multi-stripe decode plan for `packet_ids`
    /// (zero Rust heap allocations when all input slots share the same alignment rule or
    /// `packet_ids.len() <= 1,024`; compact fallible 1-bit/slot bitset above `1,024`).
    ///
    /// Uses `pool` if `Some` (otherwise strictly 1T); passing `init_scratch = Some(buf)` sized
    /// via [`Self::init_scratch_bytes`] avoids temporary native heap allocation during setup.
    pub fn new(
        k: u32,
        packet_ids: &[u32],
        config: &FountainConfig,
        pool: Option<&ThreadPool>,
        init_scratch: Option<&mut [u8]>,
    ) -> Result<Self> {
        check_abi()?;
        let pkt_count =
            u32::try_from(packet_ids.len()).map_err(|_| ServalError::InvalidArgument)?;
        let raw_cfg = config.to_raw();
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(init_scratch);
        let mut out_ptr: *mut sys::serval_fountain_decode_plan_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `packet_ids.as_ptr()` is non-null even when empty (native
        // scans `0..pkt_count` and returns `NeedMorePackets` before reading); `raw_cfg`, `pool`,
        // `init_scratch`, and `out_ptr` are valid and disjoint through synchronous return.
        let st = unsafe {
            sys::serval_fountain_decode_plan_create(
                k,
                packet_ids.as_ptr(),
                pkt_count,
                &raw_cfg,
                pool_ptr,
                sc_ptr,
                sc_len,
                &mut out_ptr,
            )
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        // Wrap `raw` in `Self` before building `wire_mask` so `Drop` releases the native handle
        // deterministically if a large mixed plan (> 1,024 slots) fails heap allocation.
        let mut plan = Self {
            raw,
            wire_mask: PlanWireMask::AllAllowUnaligned,
        };
        plan.wire_mask = PlanWireMask::from_packet_ids(k, packet_ids)?;
        Ok(plan)
    }

    /// Shared scatter core for `decode_stripe_into` and `decode_stripe_missing_into`.
    ///
    /// # Safety
    /// Every pointer produced by `out_row(i)` for `i < self.source_count()` must be NULL
    /// (surviving sources are skipped; any NULL lost source slot is safely rejected by native
    /// validation with [`ServalError::InvalidArgument`] before any write) or valid for
    /// `packet_bytes` writes for the full call, pairwise disjoint and disjoint from all inputs
    /// and `scratch`.
    unsafe fn decode_stripe_scatter_raw<P: AsRef<[u8]>>(
        &self,
        packet_bytes: usize,
        packets: &[P],
        mut out_row: impl FnMut(usize) -> *mut u8,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        let pkt_count = packets.len() as u32;
        let k = self.source_count();
        let k_usize = k as usize;
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut raw_stats = sys::serval_fountain_decode_stats_t::default();

        let st = if packets.len() <= STACK_PTR_CAP && k_usize <= STACK_PTR_CAP {
            let mut in_ptrs = [ptr::null::<u8>(); STACK_PTR_CAP];
            let mut in_lens = [0usize; STACK_PTR_CAP];
            for ((dst_p, dst_l), pkt) in in_ptrs
                .iter_mut()
                .zip(in_lens.iter_mut())
                .zip(packets.iter())
            {
                let bytes = pkt.as_ref();
                *dst_l = bytes.len();
                *dst_p = bytes.as_ptr();
            }
            let mut out_ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            for (i, dst) in out_ptrs.iter_mut().enumerate().take(k_usize) {
                *dst = out_row(i);
            }
            // SAFETY: Every `(in_ptrs[i], in_lens[i])` comes from a single `as_ref()` view;
            // output pointers obey caller's disjointness & capacity contract; `pool` and `scratch`
            // remain borrowed through synchronous return.
            unsafe {
                sys::serval_fountain_decode_plan_decode_stripe(
                    self.raw.as_ptr(),
                    packet_bytes,
                    in_ptrs.as_ptr(),
                    in_lens.as_ptr(),
                    pkt_count,
                    out_ptrs.as_ptr(),
                    k,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            }
        } else {
            let mut in_ptrs = try_vec_with_capacity::<*const u8>(packets.len())?;
            let mut in_lens = try_vec_with_capacity::<usize>(packets.len())?;
            for pkt in packets {
                let bytes = pkt.as_ref();
                in_lens.push(bytes.len());
                in_ptrs.push(bytes.as_ptr());
            }
            let mut out_ptrs = try_vec_with_capacity::<*mut u8>(k_usize)?;
            for i in 0..k_usize {
                out_ptrs.push(out_row(i));
            }
            // SAFETY: Same single-projection, disjointness, capacity, and lifetime guarantees.
            unsafe {
                sys::serval_fountain_decode_plan_decode_stripe(
                    self.raw.as_ptr(),
                    packet_bytes,
                    in_ptrs.as_ptr(),
                    in_lens.as_ptr(),
                    pkt_count,
                    out_ptrs.as_ptr(),
                    k,
                    pool_ptr,
                    sc_ptr,
                    sc_len,
                    &mut raw_stats,
                )
            }
        };
        ServalError::from_status(st)?;
        Ok(FountainDecodeStats::from_raw(raw_stats))
    }

    /// Lock-free multi-stripe decode into caller-supplied disjoint slices (`outputs.len() == K`,
    /// `packets.len() == input_packet_count()`).
    ///
    /// Projects `AsRef<[u8]>` strictly once per packet. Performs zero Rust heap allocations when
    /// `input_packet_count() <= 64 && source_count() <= 64` (and zero native heap allocations when
    /// `scratch` is sized via [`Self::plan_stripe_scratch_bytes`] or [`Self::stripe_scratch_bytes`]).
    pub fn decode_stripe_into<P: AsRef<[u8]>>(
        &self,
        packet_bytes: usize,
        packets: &[P],
        outputs: &mut [&mut [u8]],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        if packet_bytes == 0 || FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0 {
            return Err(ServalError::InvalidSize);
        }
        if packets.len() != (self.input_packet_count() as usize)
            || outputs.len() != (self.source_count() as usize)
        {
            return Err(ServalError::InvalidSize);
        }
        for out in outputs.iter() {
            if out.len() < packet_bytes {
                return Err(ServalError::InvalidSize);
            }
        }
        let out_row = |i: usize| outputs[i].as_mut_ptr();
        // SAFETY: Mutually disjoint exclusive slices, each validated `>= packet_bytes` bytes.
        unsafe { self.decode_stripe_scatter_raw(packet_bytes, packets, out_row, pool, scratch) }
    }

    /// Lock-free multi-stripe decode into optional caller slices (`outputs.len() == K`), skipping
    /// copies for surviving source slots where `outputs[i]` is `None`.
    ///
    /// Lost source slots MUST be `Some(buf)` with `buf.len() >= packet_bytes` (native returns
    /// [`ServalError::InvalidArgument`] if any lost source slot is `None`).
    pub fn decode_stripe_missing_into<P: AsRef<[u8]>>(
        &self,
        packet_bytes: usize,
        packets: &[P],
        outputs: &mut [Option<&mut [u8]>],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        if packet_bytes == 0 || FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0 {
            return Err(ServalError::InvalidSize);
        }
        if packets.len() != (self.input_packet_count() as usize)
            || outputs.len() != (self.source_count() as usize)
        {
            return Err(ServalError::InvalidSize);
        }
        for opt in outputs.iter() {
            if let Some(slice) = opt.as_deref() {
                if slice.len() < packet_bytes {
                    return Err(ServalError::InvalidSize);
                }
            }
        }
        let out_row = |i: usize| match outputs[i].as_deref_mut() {
            Some(slice) => slice.as_mut_ptr(),
            None => ptr::null_mut(),
        };
        // SAFETY: Non-null entries come from mutually disjoint `&mut [u8]` slices `>= packet_bytes`.
        unsafe { self.decode_stripe_scatter_raw(packet_bytes, packets, out_row, pool, scratch) }
    }

    /// Lock-free contiguous multi-stripe decode (zero Rust heap allocations at all block sizes,
    /// and zero native heap allocations when `scratch` is sized via
    /// [`Self::plan_stripe_scratch_bytes`] or [`Self::stripe_scratch_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_stripe_flat_into(
        &self,
        packet_bytes: usize,
        packets_flat: &[u8],
        in_row_stride: usize,
        packet_lens: Option<&[usize]>,
        out_flat: &mut [u8],
        out_row_stride: usize,
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<FountainDecodeStats> {
        if packet_bytes == 0 || FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0 {
            return Err(ServalError::InvalidSize);
        }
        let pkt_count = self.input_packet_count();
        let k = self.source_count();
        if let Some(lens) = packet_lens {
            if lens.len() != (pkt_count as usize) {
                return Err(ServalError::InvalidArgument);
            }
        }
        let eff_out_stride = if out_row_stride == 0 {
            packet_bytes
        } else {
            out_row_stride
        };
        if eff_out_stride < packet_bytes {
            return Err(ServalError::InvalidSize);
        }
        let out_required = (k as usize)
            .checked_sub(1)
            .and_then(|km1| km1.checked_mul(eff_out_stride))
            .and_then(|off| off.checked_add(packet_bytes))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < out_required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();
        let lens_ptr = match packet_lens {
            Some(l) if !l.is_empty() => l.as_ptr(),
            _ => ptr::null(),
        };
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);
        let (sc_ptr, sc_len) = unpack_scratch(scratch);
        let mut raw_stats = sys::serval_fountain_decode_stats_t::default();
        // SAFETY: `self.raw` is a live immutable `Sync` plan; `packets_flat` (shared) and
        // `out_flat` / `scratch` (exclusive) are mutually disjoint; `out_len` was read before
        // `out_ptr` (Stacked Borrows safe); native C validates full input extent before reading.
        let st = unsafe {
            sys::serval_fountain_decode_plan_decode_stripe_contiguous(
                self.raw.as_ptr(),
                packet_bytes,
                packets_flat.as_ptr(),
                packets_flat.len(),
                in_row_stride,
                lens_ptr,
                pkt_count,
                out_ptr,
                out_len,
                out_row_stride,
                pool_ptr,
                sc_ptr,
                sc_len,
                &mut raw_stats,
            )
        };
        ServalError::from_status(st)?;
        Ok(FountainDecodeStats::from_raw(raw_stats))
    }

    /// Lock-free multi-stripe decode returning `K` owned `Vec<u8>` source packets plus decode
    /// diagnostics.
    ///
    /// Projects `AsRef<[u8]>` strictly once per packet and validates packet count, exact per-slot
    /// wire length (including Tier-16/32 `align_up(packet_bytes, 4)` admission), and caller
    /// `scratch` BEFORE allocating `K` uninitialized output rows (no zero fill, no second copy).
    pub fn decode_stripe<P: AsRef<[u8]>>(
        &self,
        packet_bytes: usize,
        packets: &[P],
        pool: Option<&ThreadPool>,
        scratch: Option<&mut [u8]>,
    ) -> Result<(Vec<Vec<u8>>, FountainDecodeStats)> {
        let wire_aligned = FountainEncoder::max_repair_wire_bytes(packet_bytes);
        if packet_bytes == 0 || wire_aligned == 0 {
            return Err(ServalError::InvalidSize);
        }
        let pkt_count = self.input_packet_count();
        let k = self.source_count();
        let n = packets.len();
        if n != (pkt_count as usize) {
            return Err(ServalError::InvalidSize);
        }
        let k_usize = k as usize;
        let _ = k_usize
            .checked_mul(packet_bytes)
            .ok_or(ServalError::InvalidSize)?;
        let eff_threads = pool.map_or(1, ThreadPool::num_threads);
        let pool_ptr = pool.map_or(ptr::null_mut(), ThreadPool::as_raw);

        // 1. Project every packet's `AsRef<[u8]>` strictly once and validate exact per-slot wire
        //    length (matching native `serval_fountain_decode_plan_decode_stripe`) BEFORE
        //    preflighting scratch or allocating `k * packet_bytes` output storage.
        let mut stack_in_ptrs = [ptr::null::<u8>(); STACK_PTR_CAP];
        let mut stack_in_lens = [0usize; STACK_PTR_CAP];
        let mut heap_in_ptrs: Vec<*const u8> = Vec::new();
        let mut heap_in_lens: Vec<usize> = Vec::new();
        let (in_ptrs_ptr, in_lens_ptr) = if n <= STACK_PTR_CAP {
            for (i, ((dst_p, dst_l), pkt)) in stack_in_ptrs
                .iter_mut()
                .zip(stack_in_lens.iter_mut())
                .zip(packets.iter())
                .enumerate()
            {
                let bytes = pkt.as_ref();
                let len = bytes.len();
                let valid = if self.wire_mask.requires_aligned(i) {
                    len == wire_aligned
                } else {
                    len == packet_bytes || len == wire_aligned
                };
                if !valid {
                    return Err(ServalError::InvalidSize);
                }
                *dst_l = len;
                *dst_p = bytes.as_ptr();
            }
            (stack_in_ptrs.as_ptr(), stack_in_lens.as_ptr())
        } else {
            heap_in_ptrs = try_vec_with_capacity::<*const u8>(n)?;
            heap_in_lens = try_vec_with_capacity::<usize>(n)?;
            for (i, pkt) in packets.iter().enumerate() {
                let bytes = pkt.as_ref();
                let len = bytes.len();
                let valid = if self.wire_mask.requires_aligned(i) {
                    len == wire_aligned
                } else {
                    len == packet_bytes || len == wire_aligned
                };
                if !valid {
                    return Err(ServalError::InvalidSize);
                }
                heap_in_lens.push(len);
                heap_in_ptrs.push(bytes.as_ptr());
            }
            (heap_in_ptrs.as_ptr(), heap_in_lens.as_ptr())
        };

        // 2. Preflight exact caller scratch BEFORE allocating `k` output rows.
        if let Some(b) = scratch.as_deref() {
            let req = self.plan_stripe_scratch_bytes(packet_bytes, eff_threads);
            if req == 0 {
                return Err(ServalError::InvalidSize);
            }
            if b.len() < req {
                return Err(ServalError::WorkspaceTooSmall);
            }
        }
        let (sc_ptr, sc_len) = unpack_scratch(scratch);

        // 3. Allocate `k` uninitialized output rows and decode directly into them.
        let mut rows = try_vec_with_capacity::<Vec<u8>>(k_usize)?;
        for _ in 0..k_usize {
            rows.push(try_vec_uninit(packet_bytes)?);
        }
        let mut stack_out_ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
        let mut heap_out_ptrs: Vec<*mut u8> = Vec::new();
        let out_ptrs_ptr = if k_usize <= STACK_PTR_CAP {
            for (dst, r) in stack_out_ptrs.iter_mut().zip(rows.iter_mut()) {
                *dst = r.spare_capacity_mut().as_mut_ptr().cast::<u8>();
            }
            stack_out_ptrs.as_ptr()
        } else {
            heap_out_ptrs = try_vec_with_capacity::<*mut u8>(k_usize)?;
            for r in rows.iter_mut() {
                heap_out_ptrs.push(r.spare_capacity_mut().as_mut_ptr().cast::<u8>());
            }
            heap_out_ptrs.as_ptr()
        };

        let mut raw_stats = sys::serval_fountain_decode_stats_t::default();
        // SAFETY: Every input pointer was derived from a single live `as_ref()` view; every output
        // row is a distinct owned allocation with spare capacity `>= packet_bytes` unaliased during
        // the call; `pool`, `scratch`, and the pointer tables remain live through synchronous return.
        let st = unsafe {
            sys::serval_fountain_decode_plan_decode_stripe(
                self.raw.as_ptr(),
                packet_bytes,
                in_ptrs_ptr,
                in_lens_ptr,
                pkt_count,
                out_ptrs_ptr,
                k,
                pool_ptr,
                sc_ptr,
                sc_len,
                &mut raw_stats,
            )
        };
        drop(heap_out_ptrs);
        drop(heap_in_ptrs);
        drop(heap_in_lens);
        ServalError::from_status(st)?;
        for r in rows.iter_mut() {
            // SAFETY: Native success wrote exactly `packet_bytes <= capacity` bytes per row.
            unsafe { r.set_len(packet_bytes) };
        }
        Ok((rows, FountainDecodeStats::from_raw(raw_stats)))
    }

    /// Configured source block size `K`.
    pub fn source_count(&self) -> u32 {
        // SAFETY: Live immutable `Sync` plan handle.
        unsafe { sys::serval_fountain_decode_plan_source_count(self.raw.as_ptr()) }
    }

    /// Dyadic FFT domain size `T = next_pow2(K)`.
    pub fn domain_size(&self) -> u32 {
        // SAFETY: Live immutable `Sync` plan handle.
        unsafe { sys::serval_fountain_decode_plan_domain_size(self.raw.as_ptr()) }
    }

    /// Number of input packet slots expected by every `decode_stripe*` call (`packet_ids.len()`).
    pub fn input_packet_count(&self) -> u32 {
        // SAFETY: Live immutable `Sync` plan handle.
        unsafe { sys::serval_fountain_decode_plan_input_packet_count(self.raw.as_ptr()) }
    }

    /// Number of erased systematic source packets reconstructed by this plan (`e_0`).
    pub fn lost_source_count(&self) -> u32 {
        // SAFETY: Live immutable `Sync` plan handle.
        unsafe { sys::serval_fountain_decode_plan_lost_source_count(self.raw.as_ptr()) }
    }

    /// Number of dense repair blocks factored in this plan.
    pub fn dense_block_count(&self) -> u32 {
        // SAFETY: Live immutable `Sync` plan handle.
        unsafe { sys::serval_fountain_decode_plan_dense_block_count(self.raw.as_ptr()) }
    }

    /// Number of sparse repair evaluations factored in this plan.
    pub fn sparse_repair_count(&self) -> u32 {
        // SAFETY: Live immutable `Sync` plan handle.
        unsafe { sys::serval_fountain_decode_plan_sparse_repair_count(self.raw.as_ptr()) }
    }

    /// Highest field tier required by the coordinates factored into this plan.
    pub fn active_tier(&self) -> Option<Tier> {
        // SAFETY: Live immutable `Sync` plan handle.
        Tier::from_raw(unsafe { sys::serval_fountain_decode_plan_active_tier(self.raw.as_ptr()) })
    }
}
