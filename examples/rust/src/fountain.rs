// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

use std::fmt;
use std::ptr::{self, NonNull};

use crate::error::{Result, ServalError};
use crate::{check_abi, sys, try_vec_with_capacity, try_vec_zeroed, Tier};

/// Maximum accepted Mode 1 source block size `K` (`2^24 - 1 = 16,777,215`).
pub const FOUNTAIN_MAX_K: u32 = sys::SERVAL_FOUNTAIN_MAX_K;

/// Sentinel value selecting empirically calibrated automatic decoder regime thresholds.
pub const FOUNTAIN_AUTO_THRESHOLD: u32 = sys::SERVAL_FOUNTAIN_AUTO_THRESHOLD;

/// Maximum per-handle worker thread count accepted by `FountainConfig::num_threads`.
pub const MAX_THREADS: u32 = sys::SERVAL_MAX_THREADS;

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

/// Configuration for a [`FountainEncoder`] or [`FountainDecoder`].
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

    /// Validates structural header fields matching `serval_fountain_header_{serialize,deserialize}`:
    /// `1 <= k <= FOUNTAIN_MAX_K`, `payload_bytes >= 1`, and `packet_id` within the valid `2^32` horizon.
    pub const fn validate(&self) -> Result<()> {
        if self.payload_bytes == 0 || !FountainEncoder::is_valid_packet_id(self.k, self.packet_id) {
            return Err(ServalError::InvalidArgument);
        }
        Ok(())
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

/// Mode 1 horizon-free exact-MDS block fountain encoder.
///
/// Exclusively owns its native codec state, workspaces, scratch arenas, and optional
/// private worker pool. Safe to move between threads ([`Send`]), and intentionally
/// **not [`Sync`]** because internal buffers are mutated during encoding and emission.
pub struct FountainEncoder {
    raw: NonNull<sys::serval_fountain_encoder_t>,
}

// SAFETY: Each `serval_fountain_encoder_t` exclusively owns its codec state, workspaces,
// scratch arenas, and optional private thread pool with zero per-handle TLS. Because
// `FountainEncoder` is `!Sync`, no two threads can access it concurrently; moving ownership
// across threads and destroying it on another thread is sound.
unsafe impl Send for FountainEncoder {}

impl Drop for FountainEncoder {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `serval_fountain_encoder_create` and is
        // exclusively owned by `self` until `Drop` runs exactly once.
        let _ = unsafe { sys::serval_fountain_encoder_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for FountainEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FountainEncoder")
            .field("k", &self.source_count())
            .field("domain_size", &self.domain_size())
            .field("packet_bytes", &self.packet_bytes())
            .field("finalized", &self.finalized())
            .field("active_tier", &self.active_tier())
            .field("num_threads", &self.num_threads())
            .finish()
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

    /// Creates a new `FountainEncoder` with default single-threaded configuration.
    pub fn new(k: u32, packet_bytes: usize) -> Result<Self> {
        Self::with_config(k, packet_bytes, &FountainConfig::default())
    }

    /// Creates a new `FountainEncoder` with an explicit configuration.
    pub fn with_config(k: u32, packet_bytes: usize, config: &FountainConfig) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_fountain_encoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `raw_cfg` and `out_ptr` are valid aligned pointers for this call.
        let st =
            unsafe { sys::serval_fountain_encoder_create(k, packet_bytes, &raw_cfg, &mut out_ptr) };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self { raw })
    }

    /// Transactionally resets this encoder for a new block `(k, packet_bytes)`,
    /// preserving the encoder's existing configuration (including `num_threads`).
    ///
    /// On error or OOM, the encoder's previous initialized state remains intact.
    pub fn reset(&mut self, k: u32, packet_bytes: usize) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; NULL cfg preserves config.
        let st = unsafe {
            sys::serval_fountain_encoder_reset(self.raw.as_ptr(), k, packet_bytes, ptr::null())
        };
        ServalError::from_status(st)
    }

    /// Transactionally resets this encoder with a new configuration.
    ///
    /// On error or OOM, the encoder's previous initialized state remains intact.
    pub fn reset_with_config(
        &mut self,
        k: u32,
        packet_bytes: usize,
        config: &FountainConfig,
    ) -> Result<()> {
        let raw_cfg = config.to_raw();
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; `raw_cfg` lives through call.
        let st = unsafe {
            sys::serval_fountain_encoder_reset(self.raw.as_ptr(), k, packet_bytes, &raw_cfg)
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
        // SAFETY: `self.raw` is valid and exclusively borrowed; `data` has exact `expected` readable bytes.
        let st = unsafe {
            sys::serval_fountain_encoder_add_source_packet(
                self.raw.as_ptr(),
                source_idx,
                data.as_ptr(),
                data_len,
            )
        };
        ServalError::from_status(st)
    }

    /// Finalizes streaming online source ingestion after all `k` source packets have been added.
    pub fn finalize_source(&mut self) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`.
        let st = unsafe { sys::serval_fountain_encoder_finalize_source(self.raw.as_ptr()) };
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
                sys::serval_fountain_encoder_encode_block(self.raw.as_ptr(), ptrs.as_ptr(), k)
            };
            ServalError::from_status(st)
        } else {
            let mut ptrs = try_vec_with_capacity::<*const u8>(sources.len())?;
            for src in sources {
                let bytes = src.as_ref();
                if bytes.len() < s || bytes.is_empty() {
                    return Err(ServalError::InvalidSize);
                }
                ptrs.push(bytes.as_ptr());
            }
            // SAFETY: Each `ptrs[i]` was derived from the single validated `as_ref()` view
            // with `len >= s`, and `sources` remains immutably borrowed through synchronous return.
            let st = unsafe {
                sys::serval_fountain_encoder_encode_block(self.raw.as_ptr(), ptrs.as_ptr(), k)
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
                self.raw.as_ptr(),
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
                self.raw.as_ptr(),
                repair_idx,
                out_ptr,
                out_len,
                &mut written,
            )
        };
        ServalError::from_status(st)?;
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
        let mut buf = try_vec_zeroed(wire)?;
        let written = self.emit_repair_into(repair_idx, &mut buf)?;
        buf.truncate(written);
        Ok(buf)
    }

    /// Emits `outputs.len()` consecutive repair packets starting at `start_repair_idx` into
    /// caller-supplied disjoint slices, writing exact per-packet wire byte counts into `out_written`.
    ///
    /// Performs zero Rust heap allocations for `outputs.len() <= 64` (note: the native C library
    /// may still grow internal pointer/scratch arenas on demand); for zero Rust heap allocations
    /// at arbitrary batch sizes, see [`Self::emit_repair_batch_flat_into`].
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
                    self.raw.as_ptr(),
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

        if outputs.len() <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            let mut caps = [0usize; STACK_PTR_CAP];
            for ((dst_p, dst_c), slice) in
                ptrs.iter_mut().zip(caps.iter_mut()).zip(outputs.iter_mut())
            {
                let cap = slice.len();
                *dst_c = cap;
                *dst_p = slice.as_mut_ptr();
            }
            // SAFETY: Rust's `&mut [&mut [u8]]` guarantees all output slices are mutually disjoint,
            // non-overlapping with `out_written`, and live for the entire synchronous FFI call;
            // `len()` is read before `as_mut_ptr()` and every `caps[i] >= wire[i]` was validated.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_batch(
                    self.raw.as_ptr(),
                    start_repair_idx,
                    count,
                    ptrs.as_ptr(),
                    caps.as_ptr(),
                    out_written.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)
        } else {
            let mut ptrs = try_vec_with_capacity::<*mut u8>(outputs.len())?;
            let mut caps = try_vec_with_capacity::<usize>(outputs.len())?;
            for slice in outputs.iter_mut() {
                let cap = slice.len();
                caps.push(cap);
                ptrs.push(slice.as_mut_ptr());
            }
            // SAFETY: Same disjointness, capacity, Stacked-Borrows, and lifetime guarantees as above.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_batch(
                    self.raw.as_ptr(),
                    start_repair_idx,
                    count,
                    ptrs.as_ptr(),
                    caps.as_ptr(),
                    out_written.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)
        }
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
                    self.raw.as_ptr(),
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
                self.raw.as_ptr(),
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
        let mut rows = try_vec_with_capacity::<Vec<u8>>(count_usize)?;
        for i in 0..count {
            let wire = Self::repair_wire_bytes_for_index(s, k, start_repair_idx + i);
            if wire == 0 {
                return Err(ServalError::CapacityExceeded);
            }
            rows.push(try_vec_zeroed(wire)?);
        }
        Self::emit_into_owned_rows(rows, |slices, written| {
            self.emit_repair_batch_into(start_repair_idx, slices, written)
        })
    }

    /// Shared owned-row emission: allocates scatter slices + `written` metadata up front, invokes
    /// `emit` (which may call native code exactly once), and verifies every row was written at
    /// its exact preallocated wire length.
    fn emit_into_owned_rows<F>(mut rows: Vec<Vec<u8>>, emit: F) -> Result<Vec<Vec<u8>>>
    where
        F: FnOnce(&mut [&mut [u8]], &mut [usize]) -> Result<()>,
    {
        let n = rows.len();
        let mut written = try_vec_with_capacity::<usize>(n)?;
        written.resize(n, 0);
        {
            let mut slices = try_vec_with_capacity::<&mut [u8]>(n)?;
            slices.extend(rows.iter_mut().map(|r| r.as_mut_slice()));
            emit(&mut slices, &mut written)?;
        }
        if rows.iter().zip(written.iter()).any(|(r, &w)| r.len() != w) {
            return Err(ServalError::InternalError);
        }
        Ok(rows)
    }

    /// Emits an arbitrary caller-specified set of repairs at `repair_indices` (unsorted, sparse,
    /// cross-tier, or duplicate indices allowed) into caller-supplied disjoint slices, writing exact
    /// per-packet wire byte counts into `out_written`.
    ///
    /// Performs zero Rust heap allocations for `repair_indices.len() <= 64` (native scratch may still grow).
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
                    self.raw.as_ptr(),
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

        if outputs.len() <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            let mut caps = [0usize; STACK_PTR_CAP];
            for ((dst_p, dst_c), slice) in
                ptrs.iter_mut().zip(caps.iter_mut()).zip(outputs.iter_mut())
            {
                let cap = slice.len();
                *dst_c = cap;
                *dst_p = slice.as_mut_ptr();
            }
            // SAFETY: `repair_indices`, `outputs`, and `out_written` are disjoint and live for
            // the entire synchronous FFI call; `len()` is read before `as_mut_ptr()`.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_set(
                    self.raw.as_ptr(),
                    repair_indices.as_ptr(),
                    count,
                    ptrs.as_ptr(),
                    caps.as_ptr(),
                    out_written.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)
        } else {
            let mut ptrs = try_vec_with_capacity::<*mut u8>(outputs.len())?;
            let mut caps = try_vec_with_capacity::<usize>(outputs.len())?;
            for slice in outputs.iter_mut() {
                let cap = slice.len();
                caps.push(cap);
                ptrs.push(slice.as_mut_ptr());
            }
            // SAFETY: Same disjointness, capacity, Stacked-Borrows, and lifetime guarantees as above.
            let st = unsafe {
                sys::serval_fountain_encoder_emit_repair_set(
                    self.raw.as_ptr(),
                    repair_indices.as_ptr(),
                    count,
                    ptrs.as_ptr(),
                    caps.as_ptr(),
                    out_written.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)
        }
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
                    self.raw.as_ptr(),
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
                self.raw.as_ptr(),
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
        let _count =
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
        let mut rows = try_vec_with_capacity::<Vec<u8>>(repair_indices.len())?;
        for &r_idx in repair_indices {
            rows.push(try_vec_zeroed(Self::repair_wire_bytes_for_index(
                s, k, r_idx,
            ))?);
        }
        Self::emit_into_owned_rows(rows, |slices, written| {
            self.emit_repair_set_into(repair_indices, slices, written)
        })
    }

    /// Returns `true` once source encoding is finalized and repair emission is ready.
    pub fn finalized(&self) -> bool {
        // SAFETY: `self.raw` is a live handle and `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_encoder_finalized(self.raw.as_ptr()) != 0 }
    }

    /// Configured source block size `K`.
    pub fn source_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_encoder_source_count(self.raw.as_ptr()) }
    }

    /// Dyadic FFT domain size `T = next_pow2(K)`.
    pub fn domain_size(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_encoder_domain_size(self.raw.as_ptr()) }
    }

    /// Configured original source packet size `S` in bytes.
    pub fn packet_bytes(&self) -> usize {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_encoder_packet_bytes(self.raw.as_ptr()) }
    }

    /// Number of source packets ingested so far in streaming mode.
    pub fn added_source_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_encoder_added_source_count(self.raw.as_ptr()) }
    }

    /// Base field tier determined by `K`.
    pub fn base_tier(&self) -> Option<Tier> {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        Tier::from_raw(unsafe { sys::serval_fountain_encoder_base_tier(self.raw.as_ptr()) })
    }

    /// Highest field tier activated by repairs emitted so far.
    pub fn active_tier(&self) -> Option<Tier> {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        Tier::from_raw(unsafe { sys::serval_fountain_encoder_active_tier(self.raw.as_ptr()) })
    }

    /// Total number of repairs emitted since the last `reset()`.
    pub fn emitted_repairs(&self) -> u64 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_encoder_emitted_repairs(self.raw.as_ptr()) }
    }

    /// Effective local worker thread count configured on this encoder.
    pub fn num_threads(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_fountain_encoder_num_threads(self.raw.as_ptr()) }
    }
}

/// Mode 1 horizon-free exact-MDS block fountain decoder.
///
/// Exclusively owns its native decoder state, workspaces, and optional private worker pool.
/// Safe to move between threads ([`Send`]), and intentionally **not [`Sync`]**.
pub struct FountainDecoder {
    raw: NonNull<sys::serval_fountain_decoder_t>,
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
        Ok(Self { raw })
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

        if outputs.len() <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            for (dst, slice) in ptrs.iter_mut().zip(outputs.iter_mut()) {
                *dst = slice.as_mut_ptr();
            }
            // SAFETY: Rust `&mut [&mut [u8]]` guarantees pairwise disjointness; every row has
            // at least `s` writable bytes and remains borrowed for the synchronous FFI call.
            let st =
                unsafe { sys::serval_fountain_decoder_decode(self.raw.as_ptr(), ptrs.as_ptr(), k) };
            ServalError::from_status(st)
        } else {
            let mut ptrs = try_vec_with_capacity::<*mut u8>(outputs.len())?;
            for slice in outputs.iter_mut() {
                ptrs.push(slice.as_mut_ptr());
            }
            // SAFETY: Same disjointness, bounds, and lifetime guarantees as above.
            let st =
                unsafe { sys::serval_fountain_decoder_decode(self.raw.as_ptr(), ptrs.as_ptr(), k) };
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

        if outputs.len() <= STACK_PTR_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_PTR_CAP];
            for (dst, opt) in ptrs.iter_mut().zip(outputs.iter_mut()) {
                *dst = match opt {
                    Some(slice) => slice.as_mut_ptr(),
                    None => ptr::null_mut(),
                };
            }
            // SAFETY: Non-null entries come from disjoint `&mut [u8]` slices each `>= s` bytes;
            // null entries explicitly tell C to skip copying surviving source rows.
            let st =
                unsafe { sys::serval_fountain_decoder_decode(self.raw.as_ptr(), ptrs.as_ptr(), k) };
            ServalError::from_status(st)
        } else {
            let mut ptrs = try_vec_with_capacity::<*mut u8>(outputs.len())?;
            for opt in outputs.iter_mut() {
                ptrs.push(match opt {
                    Some(slice) => slice.as_mut_ptr(),
                    None => ptr::null_mut(),
                });
            }
            // SAFETY: Same disjointness, bounds, and lifetime guarantees as above.
            let st =
                unsafe { sys::serval_fountain_decoder_decode(self.raw.as_ptr(), ptrs.as_ptr(), k) };
            ServalError::from_status(st)
        }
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
        let mut flat = try_vec_zeroed(total)?;
        self.decode_flat_into(&mut flat)?;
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
            rows.push(try_vec_zeroed(s)?);
        }
        // Identical zeroed rows: order by heap address (in place) so native overlap validation
        // stays linear for large `k`.
        rows.sort_unstable_by_key(|r| r.as_ptr() as usize);
        {
            let mut slices = try_vec_with_capacity::<&mut [u8]>(k)?;
            slices.extend(rows.iter_mut().map(|r| r.as_mut_slice()));
            self.decode_into(&mut slices)?;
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
            let mut in_ptrs = match try_vec_with_capacity::<*const u8>(packets.len()) {
                Ok(v) => v,
                Err(e) => return Err(self.fail_one_shot(e)),
            };
            let mut in_lens = match try_vec_with_capacity::<usize>(packets.len()) {
                Ok(v) => v,
                Err(e) => return Err(self.fail_one_shot(e)),
            };
            for pkt in packets {
                let bytes = pkt.as_ref();
                let len = bytes.len();
                in_lens.push(len);
                in_ptrs.push(bytes.as_ptr());
            }
            let mut out_ptrs = match try_vec_with_capacity::<*mut u8>(outputs.len()) {
                Ok(v) => v,
                Err(e) => return Err(self.fail_one_shot(e)),
            };
            for out in outputs.iter_mut() {
                out_ptrs.push(out.as_mut_ptr());
            }
            let (ids_ptr, ptrs_ptr, lens_ptr) =
                (packet_ids.as_ptr(), in_ptrs.as_ptr(), in_lens.as_ptr());
            // SAFETY: Same single-projection, disjointness, capacity, and borrow lifetime guarantees.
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

        // 1. Project every packet's `AsRef<[u8]>` exactly once into `(ptr, len)` metadata.
        let mut in_ptrs = match try_vec_with_capacity::<*const u8>(n) {
            Ok(v) => v,
            Err(e) => return Err(self.fail_one_shot(e)),
        };
        let mut in_lens = match try_vec_with_capacity::<usize>(n) {
            Ok(v) => v,
            Err(e) => return Err(self.fail_one_shot(e)),
        };
        for pkt in packets {
            let bytes = pkt.as_ref();
            let len = bytes.len();
            in_lens.push(len);
            in_ptrs.push(bytes.as_ptr());
        }

        // 2. Validate rows in native C order (`serval_c.cpp` decode_block): per row, packet ID
        //    range (`CapacityExceeded`) then admitted wire length (`InvalidSize`).
        for (&id, &len) in packet_ids.iter().zip(in_lens.iter()) {
            if !FountainEncoder::is_valid_packet_id(k_u32, id) {
                return Err(self.fail_one_shot(ServalError::CapacityExceeded));
            }
            if !is_admissible_fountain_packet_len(k_u32, s, id, len) {
                return Err(self.fail_one_shot(ServalError::InvalidSize));
            }
        }
        // 3. Stage native ingestion exactly like native `decode_block` (clean decoder, then
        //    `add_packet` in row order), so duplicate / surplus-retention semantics and status
        //    precedence are native's own -- still BEFORE allocating any `K * S` output storage.
        self.clean_one_shot()?;
        for ((&id, &p), &len) in packet_ids.iter().zip(in_ptrs.iter()).zip(in_lens.iter()) {
            // SAFETY: `(p, len)` comes from a single live `as_ref()` view borrowed for this
            // whole call (non-null even when empty); the handle is exclusively borrowed.
            let st =
                unsafe { sys::serval_fountain_decoder_add_packet(self.raw.as_ptr(), id, p, len) };
            if let Err(e) = ServalError::from_status(st) {
                return Err(self.fail_one_shot(e));
            }
        }
        if !self.can_decode() {
            return Err(self.fail_one_shot(ServalError::NeedMorePackets));
        }

        // 4. Allocate final owned rows and pointer metadata BEFORE native decode, so any Rust
        //    allocation failure leaves the decoder in the documented clean-empty state and a
        //    successful decode needs no second copy.
        let mut rows = match try_vec_with_capacity::<Vec<u8>>(k) {
            Ok(v) => v,
            Err(e) => return Err(self.fail_one_shot(e)),
        };
        for _ in 0..k {
            match try_vec_zeroed(s) {
                Ok(r) => rows.push(r),
                Err(e) => return Err(self.fail_one_shot(e)),
            }
        }
        rows.sort_unstable_by_key(|r| r.as_ptr() as usize);
        let mut out_ptrs = match try_vec_with_capacity::<*mut u8>(k) {
            Ok(v) => v,
            Err(e) => return Err(self.fail_one_shot(e)),
        };
        for row in rows.iter_mut() {
            out_ptrs.push(row.as_mut_ptr());
        }

        // SAFETY: Every `out_ptrs[i]` points to a distinct owned `Vec` of exactly `s` bytes
        // (pairwise disjoint), and the array holds exactly `k` entries.
        let st = unsafe {
            sys::serval_fountain_decoder_decode(self.raw.as_ptr(), out_ptrs.as_ptr(), k_u32)
        };
        if let Err(e) = ServalError::from_status(st) {
            return Err(self.fail_one_shot(e));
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
}
