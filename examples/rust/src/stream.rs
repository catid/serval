// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

use std::fmt;
use std::iter::FusedIterator;
use std::ptr::{self, NonNull};

use crate::error::{Result, ServalError};
use crate::{
    check_abi, reserve_scratch, sys, try_vec_uninit, try_vec_with_capacity, ClearScratchGuard,
    ClearVecGuard, FfiScratch, ThreadPool,
};

/// Minimum sliding window size `W` (`16` packets).
pub const STREAM_MIN_WINDOW: u32 = sys::SERVAL_STREAM_MIN_WINDOW;

/// Maximum sliding window size `W` (`16,384` packets).
pub const STREAM_MAX_WINDOW: u32 = sys::SERVAL_STREAM_MAX_WINDOW;

/// Minimum aligned source chunk size (`16` packets).
pub const STREAM_MIN_CHUNK_SIZE: u32 = sys::SERVAL_STREAM_MIN_CHUNK_SIZE;

/// Maximum aligned source chunk size (`256` packets).
pub const STREAM_MAX_CHUNK_SIZE: u32 = sys::SERVAL_STREAM_MAX_CHUNK_SIZE;

/// Maximum configurable decoder active repair equations (`65,536`).
pub const STREAM_MAX_ACTIVE_REPAIRS: u32 = sys::SERVAL_STREAM_MAX_ACTIVE_REPAIRS;

/// Repair header flag bit selecting `GF(2^32)` parity (`0` = `GF(2^16)`, `1` = `GF(2^32)`).
pub const STREAM_REPAIR_FLAG_GF32: u16 = sys::SERVAL_STREAM_REPAIR_FLAG_GF32;

/// Minimum wire size of a Mode 2 M2-Var compact repair header (`8` bytes).
pub const STREAM_HEADER_COMPACT_MIN_BYTES: usize = sys::SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES;

/// Maximum wire size of a Mode 2 M2-Var compact repair header (`14` bytes).
pub const STREAM_HEADER_COMPACT_MAX_BYTES: usize = sys::SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES;

/// Minimum wire size of a Mode 2 M2-Var [`StreamCompactFrame`] (`5` bytes).
pub const STREAM_FRAME_COMPACT_MIN_BYTES: usize = sys::SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES;

/// Maximum wire size of a Mode 2 M2-Var [`StreamCompactFrame`] (`14` bytes).
pub const STREAM_FRAME_COMPACT_MAX_BYTES: usize = sys::SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES;

/// Fixed wire size of a Mode 2 M2-R relative GF16 repair header (`6` bytes).
pub const STREAM_HEADER_RELATIVE_GF16_BYTES: usize = sys::SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES;

/// Fixed wire size of a Mode 2 M2-R relative GF32 repair header (`7` bytes).
pub const STREAM_HEADER_RELATIVE_GF32_BYTES: usize = sys::SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES;

/// Exclusive upper bound on authenticated `[min_win_start, max_win_start]` span for M2-R (`262,144`).
pub const STREAM_HEADER_RELATIVE_MAX_SPAN: u64 = sys::SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN;

/// Minimum wire size of a Mode 2 F1 [`StreamShortFrame`] (`2` bytes).
pub const STREAM_FRAME_SHORT_MIN_BYTES: usize = sys::SERVAL_STREAM_FRAME_SHORT_MIN_BYTES;

/// Minimum repair wire size of a Mode 2 F1 [`StreamShortFrame`] (`6` bytes).
pub const STREAM_FRAME_SHORT_MIN_REPAIR_BYTES: usize =
    sys::SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES;

/// Maximum wire size of a Mode 2 F1 [`StreamShortFrame`] (`14` bytes).
pub const STREAM_FRAME_SHORT_MAX_BYTES: usize = sys::SERVAL_STREAM_FRAME_SHORT_MAX_BYTES;

/// Maximum active window span eligible for 6..8 B F1 short GF16 repair framing (`256`).
pub const STREAM_FRAME_SHORT_MAX_WINDOW: u32 = sys::SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW;

/// Minimum wire size of a Mode 2 F2 [`StreamRelativeFrame`] (`2` bytes).
pub const STREAM_FRAME_RELATIVE_MIN_BYTES: usize = sys::SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES;

/// Fixed wire size of a Mode 2 F2 [`StreamRelativeFrame`] source frame (`2` bytes).
pub const STREAM_FRAME_RELATIVE_SOURCE_BYTES: usize =
    sys::SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES;

/// Fixed wire size of a Mode 2 F2 tiny GF16 repair frame (`5` bytes, `1 <= W <= 256`).
pub const STREAM_FRAME_RELATIVE_TINY_GF16_BYTES: usize =
    sys::SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES;

/// Fixed wire size of a Mode 2 F2 full GF16 repair frame (`6` bytes, `257 <= W <= 16,384`).
pub const STREAM_FRAME_RELATIVE_FULL_GF16_BYTES: usize =
    sys::SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES;

/// Fixed wire size of a Mode 2 F2 full GF32 repair frame (`7` bytes, `1 <= W <= 16,384`).
pub const STREAM_FRAME_RELATIVE_FULL_GF32_BYTES: usize =
    sys::SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES;

/// Maximum wire size of a Mode 2 F2 [`StreamRelativeFrame`] (`7` bytes).
pub const STREAM_FRAME_RELATIVE_MAX_BYTES: usize = sys::SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES;

/// Exclusive upper bound on authenticated `[min_seq, max_seq]` span for F2 (`32,768`).
pub const STREAM_FRAME_RELATIVE_MAX_SPAN: u64 = sys::SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN;

const STACK_BATCH_CAP: usize = 64;
const STREAM_SOURCE_DOMAIN_SIZE: u64 = 1u64 << 15; // 32,768
const STREAM_SOURCE_COORD_MASK: u64 = STREAM_SOURCE_DOMAIN_SIZE - 1; // 0x7FFF
const STREAM_MAX_DOMAIN_SIZE: u32 = 1u32 << 24; // 16,777,216

/// Finite field used for Mode 2 causal parity cosets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamParityField {
    /// `GF(2^16)` parity cosets (2 half-planes, wire size `align_up(S, 2)`). Default.
    Gf16,
    /// `GF(2^32)` parity cosets (4 quarter-planes, wire size `align_up(S, 4)`).
    Gf32,
}

impl StreamParityField {
    pub(crate) const fn to_raw(self) -> sys::serval_stream_parity_field_t {
        match self {
            Self::Gf16 => sys::SERVAL_STREAM_PARITY_GF16,
            Self::Gf32 => sys::SERVAL_STREAM_PARITY_GF32,
        }
    }

    #[allow(dead_code)]
    pub(crate) const fn from_raw(raw: sys::serval_stream_parity_field_t) -> Option<Self> {
        match raw {
            sys::SERVAL_STREAM_PARITY_GF16 => Some(Self::Gf16),
            sys::SERVAL_STREAM_PARITY_GF32 => Some(Self::Gf32),
            _ => None,
        }
    }

    /// Human-readable field name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gf16 => "GF16",
            Self::Gf32 => "GF32",
        }
    }
}

impl fmt::Display for StreamParityField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Source chunk commit schedule for Mode 2 sliding-window encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamChunkSchedule {
    /// 16-packet frontier promoted directly to flat aligned 256-chunks (default).
    Flat256,
    /// Bentley-Saxe aligned dyadic sibling merges `[16, 32, 64, 128, 256]`.
    DyadicRamp,
}

impl StreamChunkSchedule {
    pub(crate) const fn to_raw(self) -> sys::serval_stream_chunk_schedule_t {
        match self {
            Self::Flat256 => sys::SERVAL_STREAM_CHUNK_FLAT256,
            Self::DyadicRamp => sys::SERVAL_STREAM_CHUNK_DYADIC_RAMP,
        }
    }

    /// Human-readable schedule name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Flat256 => "Flat256",
            Self::DyadicRamp => "DyadicRamp",
        }
    }
}

impl fmt::Display for StreamChunkSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Exact Mode 2 repair wire payload length (`align_up(S, 2)` for GF16, `align_up(S, 4)` for GF32),
/// or `0` if `packet_bytes == 0` or overflows `usize` for the selected field's padding width.
pub const fn stream_repair_wire_bytes(packet_bytes: usize, field: StreamParityField) -> usize {
    let max_pad = match field {
        StreamParityField::Gf16 => 1usize,
        StreamParityField::Gf32 => 3usize,
    };
    if packet_bytes == 0 || packet_bytes > (usize::MAX - max_pad) {
        return 0;
    }
    match field {
        StreamParityField::Gf16 => ((packet_bytes >> 1) + (packet_bytes & 1)) * 2,
        StreamParityField::Gf32 => {
            ((packet_bytes >> 2) + if (packet_bytes & 3) != 0 { 1 } else { 0 }) * 4
        }
    }
}

/// Configuration for a Mode 2 [`StreamEncoder`] or [`StreamDecoder`].
///
/// Encoder and decoder instances maintain completely independent local thread counts
/// (`num_threads`), guaranteeing strict `T_enc != T_dec` wire interoperability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamConfig {
    /// Original source packet size `S >= 1` in bytes (default `1408`).
    pub packet_bytes: usize,
    /// Active causal sliding window width `W` in `[16, 16384]` (default `1024`).
    pub window_size: u32,
    /// Parity coset field (`Gf16` default, or `Gf32`).
    pub parity_field: StreamParityField,
    /// Source chunk commit schedule (`Flat256` default, or `DyadicRamp`).
    pub chunk_schedule: StreamChunkSchedule,
    /// Maximum aligned source chunk size, power of two in `[16, 256]` (default `256`).
    pub max_chunk_size: u32,
    /// Deterministic seed for the keyed parity coset bijection (default `0`).
    pub key_seed: u32,
    /// Decoder source history retention multiplier in `[1, 4]` (default `2`).
    /// Effective source retention ring & recovery FIFO capacity is
    /// `next_pow2(clamp(window_size * decoder_history_windows, 256, 65536))`.
    pub decoder_history_windows: u32,
    /// Decoder active equation cap (`0` = auto `max(2 * window_size, 256)`; else `[1, 65536]`,
    /// with explicit values `1..=15` clamped up to effective minimum `16`; default `0`).
    pub decoder_max_active_repairs: u32,
    /// Local worker thread count (`0` or `1` = single-threaded default; `2..=128` = private pool).
    pub num_threads: u32,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            packet_bytes: 1408,
            window_size: 1024,
            parity_field: StreamParityField::Gf16,
            chunk_schedule: StreamChunkSchedule::Flat256,
            max_chunk_size: STREAM_MAX_CHUNK_SIZE,
            key_seed: 0,
            decoder_history_windows: 2,
            decoder_max_active_repairs: 0,
            num_threads: 1,
        }
    }
}

impl StreamConfig {
    /// Constructs a canonical `StreamConfig` for `(window_size, packet_bytes)` with safe defaults.
    pub const fn new(window_size: u32, packet_bytes: usize) -> Self {
        Self {
            packet_bytes,
            window_size,
            parity_field: StreamParityField::Gf16,
            chunk_schedule: StreamChunkSchedule::Flat256,
            max_chunk_size: STREAM_MAX_CHUNK_SIZE,
            key_seed: 0,
            decoder_history_windows: 2,
            decoder_max_active_repairs: 0,
            num_threads: 1,
        }
    }

    /// Sets the parity field (`Gf16` or `Gf32`).
    pub const fn with_parity_field(mut self, field: StreamParityField) -> Self {
        self.parity_field = field;
        self
    }

    /// Sets the chunk commit schedule (`Flat256` or `DyadicRamp`).
    pub const fn with_chunk_schedule(mut self, schedule: StreamChunkSchedule) -> Self {
        self.chunk_schedule = schedule;
        self
    }

    /// Sets the maximum aligned source chunk size (power of 2 in `[16, 256]`).
    pub const fn with_max_chunk_size(mut self, max_chunk_size: u32) -> Self {
        self.max_chunk_size = max_chunk_size;
        self
    }

    /// Sets the deterministic parity coset key seed.
    pub const fn with_key_seed(mut self, key_seed: u32) -> Self {
        self.key_seed = key_seed;
        self
    }

    /// Sets the decoder retained source history window multiplier (`1..=4`).
    pub const fn with_decoder_history_windows(mut self, windows: u32) -> Self {
        self.decoder_history_windows = windows;
        self
    }

    /// Sets the decoder active equation cap (`0` = auto, else `1..=65536`; `1..=15` clamps to `16`).
    pub const fn with_decoder_max_active_repairs(mut self, max_repairs: u32) -> Self {
        self.decoder_max_active_repairs = max_repairs;
        self
    }

    /// Sets the independent local worker thread count (`0`/`1` = 1T, `2..=128` = private pool).
    pub const fn with_threads(mut self, num_threads: u32) -> Self {
        self.num_threads = num_threads;
        self
    }

    pub(crate) const fn to_raw(self) -> sys::serval_stream_config_t {
        sys::serval_stream_config_t {
            packet_bytes: self.packet_bytes,
            window_size: self.window_size,
            parity_field: self.parity_field.to_raw(),
            chunk_schedule: self.chunk_schedule.to_raw(),
            max_chunk_size: self.max_chunk_size,
            key_seed: self.key_seed,
            decoder_history_windows: self.decoder_history_windows,
            decoder_max_active_repairs: self.decoder_max_active_repairs,
            num_threads: self.num_threads,
        }
    }
}

/// 32-byte wire header accompanying each Mode 2 causal repair packet.
///
/// Fieldwise little-endian encoding guarantees identical wire bytes on both little-endian
/// and big-endian hosts. Use [`Self::validate`], [`Self::write_to`], and [`Self::from_slice`]
/// for validated ABI-v1 framing matching `serval_stream_repair_header_{serialize,deserialize}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RepairHeader {
    /// Inclusive oldest source sequence number covered by this repair packet.
    pub win_start: u64,
    /// Exclusive newest source sequence number covered by this repair packet.
    pub win_end_exclusive: u64,
    /// Monotonic repair packet ordinal (`0, 1, 2, ...`).
    pub repair_seq: u64,
    /// Field evaluation coordinate index in `W_24` (or `< 65536` for GF16).
    pub repair_coord: u32,
    /// Flags (bit 0: [`STREAM_REPAIR_FLAG_GF32`]).
    pub flags: u16,
    /// Reserved bytes (must be `0` in ABI v1).
    pub reserved: u16,
}

impl RepairHeader {
    /// Fixed serialized byte width (`32` bytes).
    pub const ENCODED_BYTES: usize = sys::SERVAL_STREAM_REPAIR_HEADER_BYTES;

    /// Minimum M2-Var compact repair header wire width (`8` bytes).
    pub const COMPACT_MIN_BYTES: usize = STREAM_HEADER_COMPACT_MIN_BYTES;

    /// Maximum M2-Var compact repair header wire width (`14` bytes).
    pub const COMPACT_MAX_BYTES: usize = STREAM_HEADER_COMPACT_MAX_BYTES;

    /// Fixed M2-R relative GF16 repair header wire width (`6` bytes).
    pub const RELATIVE_GF16_BYTES: usize = STREAM_HEADER_RELATIVE_GF16_BYTES;

    /// Fixed M2-R relative GF32 repair header wire width (`7` bytes).
    pub const RELATIVE_GF32_BYTES: usize = STREAM_HEADER_RELATIVE_GF32_BYTES;

    /// Exclusive upper bound on authenticated `[min_win_start, max_win_start]` span (`262,144`).
    pub const RELATIVE_MAX_SPAN: u64 = STREAM_HEADER_RELATIVE_MAX_SPAN;

    /// Returns the parity field indicated by [`Self::flags`].
    pub const fn parity_field(&self) -> StreamParityField {
        if (self.flags & STREAM_REPAIR_FLAG_GF32) != 0 {
            StreamParityField::Gf32
        } else {
            StreamParityField::Gf16
        }
    }

    /// Returns `true` if this header is a canonical anchored Mode 2 repair (`1 <= W <= 16,384`
    /// with coordinate in the canonical anchored parity half-space).
    pub fn is_canonical_anchored(&self) -> Result<bool> {
        check_abi()?;
        let raw = self.to_raw();
        // SAFETY: ABI v1 verified; `raw` is valid aligned stack storage.
        Ok(unsafe { sys::serval_stream_repair_header_is_canonical_anchored(&raw) != 0 })
    }

    /// Returns the exact M2-Var compact repair header wire width in `[8, 14]`, or `Ok(0)` if
    /// the header fails structural validation. Ignores `repair_seq` (omitted on wire).
    pub fn compact_size(&self) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        // SAFETY: ABI v1 verified; `raw` is valid aligned stack storage.
        Ok(unsafe { sys::serval_stream_repair_header_compact_size(&raw) })
    }

    /// Serializes this repair header in stateless canonical M2-Var compact format (`8..=14` bytes,
    /// omitting `repair_seq`) into `out`. Returns exact bytes written.
    pub fn write_compact_to(&self, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C validates bounds before write.
        let st = unsafe {
            sys::serval_stream_repair_header_serialize_compact(&raw, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Parses and validates a canonical M2-Var compact repair header from the prefix of `bytes`,
    /// returning `(header, bytes_consumed)` (`repair_seq` is decoded as `0`).
    pub fn from_compact_slice(bytes: &[u8]) -> Result<(Self, usize)> {
        check_abi()?;
        let mut raw = sys::serval_stream_repair_header_t::default();
        let mut consumed: usize = 0;
        // SAFETY: ABI v1 verified; C checks `in_bytes == 0` and tag lengths before reading.
        let st = unsafe {
            sys::serval_stream_repair_header_deserialize_compact(
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut consumed,
            )
        };
        ServalError::from_status(st)?;
        Ok((Self::from_raw(raw), consumed))
    }

    /// Returns the exact M2-R relative repair header wire width (`6` for GF16, `7` for GF32),
    /// or `Ok(0)` if the header is not canonical anchored or fails validation.
    pub fn relative_size(&self) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        // SAFETY: ABI v1 verified; `raw` is valid aligned stack storage.
        Ok(unsafe { sys::serval_stream_repair_header_relative_size(&raw) })
    }

    /// Serializes this canonical anchored repair header in opt-in M2-R transport-relative format
    /// (`6` B GF16 / `7` B GF32, omitting `repair_seq`) into `out`.
    ///
    /// # Security
    /// Use M2-R ONLY when the enclosing transport/AEAD layer authenticates
    /// `[min_win_start, max_win_start]` for this datagram with span `< 262,144`
    /// ([`STREAM_HEADER_RELATIVE_MAX_SPAN`]). For bare UDP or data diodes, use M2-Var compact
    /// framing ([`Self::write_compact_to`] / [`StreamCompactFrame`] / [`StreamShortFrame`]).
    pub fn write_relative_to(&self, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = self.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C validates bounds before write.
        let st = unsafe {
            sys::serval_stream_repair_header_serialize_relative(
                &raw,
                out_ptr,
                out_len,
                &mut written,
            )
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Parses and validates an M2-R relative repair header from the prefix of `bytes` within the
    /// transport-authenticated interval `[min_win_start, max_win_start]` (span `< 262,144`),
    /// returning `(header, bytes_consumed)` (`repair_seq` is decoded as `0`).
    ///
    /// # Security
    /// Only invoke with a `[min_win_start, max_win_start]` interval authenticated by the enclosing
    /// transport/AEAD layer.
    pub fn from_relative_slice(
        bytes: &[u8],
        min_win_start: u64,
        max_win_start: u64,
    ) -> Result<(Self, usize)> {
        check_abi()?;
        let mut raw = sys::serval_stream_repair_header_t::default();
        let mut consumed: usize = 0;
        // SAFETY: ABI v1 verified; C checks `in_bytes` before reading `bytes.as_ptr()`.
        let st = unsafe {
            sys::serval_stream_repair_header_deserialize_relative(
                bytes.as_ptr(),
                bytes.len(),
                min_win_start,
                max_win_start,
                &mut raw,
                &mut consumed,
            )
        };
        ServalError::from_status(st)?;
        Ok((Self::from_raw(raw), consumed))
    }

    /// Validates configuration-independent structural fields matching
    /// `serval_stream_repair_header_{serialize,deserialize}`:
    /// - known flag bits only (`flags & !STREAM_REPAIR_FLAG_GF32 == 0`) and `reserved == 0`
    /// - `win_end_exclusive >= win_start` and `win_end_exclusive - win_start < 32768`
    /// - `repair_coord < 65536` (GF16) or `< 2^24` (GF32)
    /// - for non-empty windows, `repair_coord` does not collide with source coordinates in `[win_start, win_end_exclusive)`
    pub const fn validate(&self) -> Result<()> {
        if (self.flags & !STREAM_REPAIR_FLAG_GF32) != 0 || self.reserved != 0 {
            return Err(ServalError::InvalidArgument);
        }
        if self.win_end_exclusive < self.win_start {
            return Err(ServalError::InvalidArgument);
        }
        let win_len = self.win_end_exclusive - self.win_start;
        if win_len >= STREAM_SOURCE_DOMAIN_SIZE {
            return Err(ServalError::InvalidArgument);
        }
        let is_gf32 = (self.flags & STREAM_REPAIR_FLAG_GF32) != 0;
        if is_gf32 {
            if self.repair_coord >= STREAM_MAX_DOMAIN_SIZE {
                return Err(ServalError::InvalidArgument);
            }
        } else if self.repair_coord >= 65_536 {
            return Err(ServalError::InvalidArgument);
        }
        if win_len > 0 && (self.repair_coord as u64) < STREAM_SOURCE_DOMAIN_SIZE {
            let start_mod = (self.win_start & STREAM_SOURCE_COORD_MASK) as u32;
            let end_mod = ((self.win_end_exclusive - 1) & STREAM_SOURCE_COORD_MASK) as u32;
            let collides = if start_mod <= end_mod {
                self.repair_coord >= start_mod && self.repair_coord <= end_mod
            } else {
                self.repair_coord >= start_mod || self.repair_coord <= end_mod
            };
            if collides {
                return Err(ServalError::InvalidArgument);
            }
        }
        Ok(())
    }

    /// Raw unchecked little-endian packing into 32 bytes (fieldwise, endian-safe).
    ///
    /// Does not validate header fields; call [`Self::validate`] or [`Self::write_to`] for
    /// validated ABI-v1 wire framing.
    pub const fn to_le_bytes(&self) -> [u8; Self::ENCODED_BYTES] {
        let a = self.win_start.to_le_bytes();
        let b = self.win_end_exclusive.to_le_bytes();
        let c = self.repair_seq.to_le_bytes();
        let d = self.repair_coord.to_le_bytes();
        let e = self.flags.to_le_bytes();
        let f = self.reserved.to_le_bytes();
        [
            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3], b[4], b[5],
            b[6], b[7], c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], d[0], d[1], d[2], d[3],
            e[0], e[1], f[0], f[1],
        ]
    }

    /// Raw unchecked little-endian unpacking from 32 bytes (fieldwise, endian-safe).
    ///
    /// Does not validate header fields; call [`Self::validate`] or [`Self::from_slice`] for
    /// validated ABI-v1 wire framing.
    pub const fn from_le_bytes(bytes: [u8; Self::ENCODED_BYTES]) -> Self {
        Self {
            win_start: u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            win_end_exclusive: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            repair_seq: u64::from_le_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]),
            repair_coord: u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            flags: u16::from_le_bytes([bytes[28], bytes[29]]),
            reserved: u16::from_le_bytes([bytes[30], bytes[31]]),
        }
    }

    /// Validates `out.len() >= 32` (`InvalidSize`) and structural header fields (`InvalidArgument`)
    /// before writing 32 little-endian bytes into `out[..32]`.
    pub fn write_to(&self, out: &mut [u8]) -> Result<usize> {
        if out.len() < Self::ENCODED_BYTES {
            return Err(ServalError::InvalidSize);
        }
        self.validate()?;
        out[..Self::ENCODED_BYTES].copy_from_slice(&self.to_le_bytes());
        Ok(Self::ENCODED_BYTES)
    }

    /// Parses and validates a 32-byte little-endian header from the prefix of `bytes`.
    ///
    /// Returns [`ServalError::InvalidSize`] if `bytes.len() < 32`, or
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

    pub(crate) const fn to_raw(self) -> sys::serval_stream_repair_header_t {
        sys::serval_stream_repair_header_t {
            win_start: self.win_start,
            win_end_exclusive: self.win_end_exclusive,
            repair_seq: self.repair_seq,
            repair_coord: self.repair_coord,
            flags: self.flags,
            reserved: self.reserved,
        }
    }

    pub(crate) const fn from_raw(raw: sys::serval_stream_repair_header_t) -> Self {
        Self {
            win_start: raw.win_start,
            win_end_exclusive: raw.win_end_exclusive,
            repair_seq: raw.repair_seq,
            repair_coord: raw.repair_coord,
            flags: raw.flags,
            reserved: raw.reserved,
        }
    }
}

/// Decoded Mode 2 multiplexed wire frame shared by [`StreamCompactFrame`],
/// [`StreamShortFrame`], and [`StreamRelativeFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamFrame {
    /// Systematic source packet frame carrying its source sequence number.
    Source(u64),
    /// Causal repair packet frame carrying its repair header (`repair_seq == 0` when omitted on wire).
    Repair(RepairHeader),
}

impl StreamFrame {
    pub(crate) fn from_raw(raw: sys::serval_stream_compact_frame_t) -> Result<Self> {
        if raw.reserved != 0 {
            return Err(ServalError::InternalError);
        }
        match raw.kind {
            sys::SERVAL_STREAM_FRAME_SOURCE => Ok(Self::Source(raw.source_seq)),
            sys::SERVAL_STREAM_FRAME_REPAIR => Ok(Self::Repair(RepairHeader::from_raw(raw.repair))),
            _ => Err(ServalError::InternalError),
        }
    }
}

/// Mode 2 stateless canonical M2-Var multiplexed wire framing (`5/7/9` B source, `8..=14` B repair).
///
/// Safe for bare UDP and one-way data diodes with zero out-of-band state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamCompactFrame;

impl StreamCompactFrame {
    /// Minimum encoded frame width (`5` bytes).
    pub const MIN_BYTES: usize = STREAM_FRAME_COMPACT_MIN_BYTES;
    /// Maximum encoded frame width (`14` bytes).
    pub const MAX_BYTES: usize = STREAM_FRAME_COMPACT_MAX_BYTES;

    /// Returns the total encoded frame byte length from a leading `prefix`, or `Ok(0)` if
    /// `prefix` is empty, truncated (`0xC0` escape needs 11 bytes), or has an invalid tag.
    pub fn size_from_prefix(prefix: &[u8]) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; C checks `prefix_len == 0` before reading.
        Ok(unsafe {
            sys::serval_stream_compact_frame_size_from_prefix(prefix.as_ptr(), prefix.len())
        })
    }

    /// Returns the canonical M2-Var source frame width (`5`, `7`, or `9` bytes), or `Ok(0)` if
    /// `seq` exceeds the valid Mode 2 source sequence range (`u64::MAX - 32`).
    pub fn source_size(seq: u64) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C helper.
        Ok(unsafe { sys::serval_stream_compact_frame_source_size(seq) })
    }

    /// Returns the canonical M2-Var repair frame width (`8..=14` bytes), or `Ok(0)` if invalid.
    pub fn repair_size(header: &RepairHeader) -> Result<usize> {
        header.compact_size()
    }

    /// Serializes a source packet sequence number in M2-Var format (`5/7/9` bytes) into `out`.
    pub fn write_source_to(seq: u64, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C checks capacity before write.
        let st = unsafe {
            sys::serval_stream_compact_frame_serialize_source(seq, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Serializes a repair header in M2-Var format (`8..=14` bytes, omitting `repair_seq`) into `out`.
    pub fn write_repair_to(header: &RepairHeader, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = header.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C checks capacity before write.
        let st = unsafe {
            sys::serval_stream_compact_frame_serialize_repair(&raw, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Parses and validates an M2-Var source or repair frame from the prefix of `bytes`,
    /// returning `(frame, bytes_consumed)`.
    pub fn from_slice(bytes: &[u8]) -> Result<(StreamFrame, usize)> {
        check_abi()?;
        let mut raw = sys::serval_stream_compact_frame_t::default();
        let mut consumed: usize = 0;
        // SAFETY: ABI v1 verified; C checks `in_bytes == 0` and full tag bounds before reading.
        let st = unsafe {
            sys::serval_stream_compact_frame_deserialize(
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut consumed,
            )
        };
        ServalError::from_status(st)?;
        Ok((StreamFrame::from_raw(raw)?, consumed))
    }
}

/// Mode 2 opt-in stateless F1 Short Absolute Multiplexed wire framing
/// (`2/3/4/5/7/9` B source, `6..=8` B short anchored GF16 repair for `1 <= W <= 256` &
/// `win_start < 2^32`, canonical fallback to `8..=14` B M2-Var).
///
/// Safe for bare UDP and one-way data diodes with zero out-of-band state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamShortFrame;

impl StreamShortFrame {
    /// Minimum encoded frame width (`2` bytes).
    pub const MIN_BYTES: usize = STREAM_FRAME_SHORT_MIN_BYTES;
    /// Minimum encoded repair frame width (`6` bytes).
    pub const MIN_REPAIR_BYTES: usize = STREAM_FRAME_SHORT_MIN_REPAIR_BYTES;
    /// Maximum encoded frame width (`14` bytes).
    pub const MAX_BYTES: usize = STREAM_FRAME_SHORT_MAX_BYTES;
    /// Maximum active window span eligible for 6..8 B short GF16 repair tags (`256`).
    pub const MAX_WINDOW: u32 = STREAM_FRAME_SHORT_MAX_WINDOW;

    /// Returns the total encoded F1 frame byte length from a leading `prefix`, or `Ok(0)` if
    /// `prefix` is empty, truncated (`0xC0` escape needs 11 bytes), or has a reserved tag.
    pub fn size_from_prefix(prefix: &[u8]) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; C checks `prefix_len == 0` before reading.
        Ok(unsafe {
            sys::serval_stream_short_frame_size_from_prefix(prefix.as_ptr(), prefix.len())
        })
    }

    /// Returns the canonical F1 source frame width (`2/3/4/5/7/9` bytes), or `Ok(0)` if `seq`
    /// exceeds the valid Mode 2 source sequence range (`u64::MAX - 32`).
    pub fn source_size(seq: u64) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C helper.
        Ok(unsafe { sys::serval_stream_short_frame_source_size(seq) })
    }

    /// Returns the canonical F1 repair frame width (`6..=14` bytes), or `Ok(0)` if invalid.
    pub fn repair_size(header: &RepairHeader) -> Result<usize> {
        check_abi()?;
        let raw = header.to_raw();
        // SAFETY: ABI v1 verified; `raw` is valid aligned stack storage.
        Ok(unsafe { sys::serval_stream_short_frame_repair_size(&raw) })
    }

    /// Serializes a source packet sequence number in F1 format (`2/3/4/5/7/9` bytes) into `out`.
    pub fn write_source_to(seq: u64, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C checks capacity before write.
        let st = unsafe {
            sys::serval_stream_short_frame_serialize_source(seq, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Serializes a repair header in F1 format (`6..=14` bytes, omitting `repair_seq`) into `out`.
    pub fn write_repair_to(header: &RepairHeader, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = header.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C checks capacity before write.
        let st = unsafe {
            sys::serval_stream_short_frame_serialize_repair(&raw, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Parses and validates a canonical F1 source or repair frame from the prefix of `bytes`,
    /// returning `(frame, bytes_consumed)`.
    pub fn from_slice(bytes: &[u8]) -> Result<(StreamFrame, usize)> {
        check_abi()?;
        let mut raw = sys::serval_stream_compact_frame_t::default();
        let mut consumed: usize = 0;
        // SAFETY: ABI v1 verified; C checks `in_bytes == 0` and tag bounds before reading.
        let st = unsafe {
            sys::serval_stream_short_frame_deserialize(
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut consumed,
            )
        };
        ServalError::from_status(st)?;
        Ok((StreamFrame::from_raw(raw)?, consumed))
    }
}

/// Mode 2 opt-in F2 (`b = 15`) Transport-Authenticated Relative Multiplexed wire framing
/// (`2` B source, `5` B tiny GF16 repair, `6` B full GF16 repair, `7` B full GF32 repair).
///
/// # Security
/// Use F2 ONLY under an enclosing AEAD transport (e.g. SRTP, DTLS, QUIC) that authenticates
/// the caller-supplied `[min_seq, max_seq]` window of span `< 32,768`
/// ([`STREAM_FRAME_RELATIVE_MAX_SPAN`]). For bare UDP or data diodes, use [`StreamShortFrame`]
/// or [`StreamCompactFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamRelativeFrame;

impl StreamRelativeFrame {
    /// Minimum encoded frame width (`2` bytes).
    pub const MIN_BYTES: usize = STREAM_FRAME_RELATIVE_MIN_BYTES;
    /// Fixed encoded source frame width (`2` bytes).
    pub const SOURCE_BYTES: usize = STREAM_FRAME_RELATIVE_SOURCE_BYTES;
    /// Fixed tiny GF16 repair frame width (`5` bytes, `1 <= W <= 256`).
    pub const TINY_GF16_BYTES: usize = STREAM_FRAME_RELATIVE_TINY_GF16_BYTES;
    /// Fixed full GF16 repair frame width (`6` bytes, `257 <= W <= 16,384`).
    pub const FULL_GF16_BYTES: usize = STREAM_FRAME_RELATIVE_FULL_GF16_BYTES;
    /// Fixed full GF32 repair frame width (`7` bytes, `1 <= W <= 16,384`).
    pub const FULL_GF32_BYTES: usize = STREAM_FRAME_RELATIVE_FULL_GF32_BYTES;
    /// Maximum encoded frame width (`7` bytes).
    pub const MAX_BYTES: usize = STREAM_FRAME_RELATIVE_MAX_BYTES;
    /// Exclusive upper bound on authenticated `[min_seq, max_seq]` span (`32,768`).
    pub const MAX_SPAN: u64 = STREAM_FRAME_RELATIVE_MAX_SPAN;

    /// Returns the exact F2 frame byte length (`2`, `5`, `6`, or `7`) from the first byte of
    /// `prefix`, or `Ok(0)` if `prefix` is empty or has a reserved tag (`1001xxxx` / `1011xxxx`).
    pub fn size_from_prefix(prefix: &[u8]) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; C checks `prefix_len == 0` before reading.
        Ok(unsafe {
            sys::serval_stream_relative_frame_size_from_prefix(prefix.as_ptr(), prefix.len())
        })
    }

    /// Returns the F2 source frame width (`2` bytes), or `Ok(0)` if `seq` exceeds `u64::MAX - 32`.
    pub fn source_size(seq: u64) -> Result<usize> {
        check_abi()?;
        // SAFETY: ABI v1 verified; pure value-argument C helper.
        Ok(unsafe { sys::serval_stream_relative_frame_source_size(seq) })
    }

    /// Returns the F2 repair frame width (`5`, `6`, or `7` bytes), or `Ok(0)` if not canonical anchored.
    pub fn repair_size(header: &RepairHeader) -> Result<usize> {
        check_abi()?;
        let raw = header.to_raw();
        // SAFETY: ABI v1 verified; `raw` is valid aligned stack storage.
        Ok(unsafe { sys::serval_stream_relative_frame_repair_size(&raw) })
    }

    /// Serializes a source packet sequence number in 2-byte F2 format into `out`.
    pub fn write_source_to(seq: u64, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C checks capacity before write.
        let st = unsafe {
            sys::serval_stream_relative_frame_serialize_source(seq, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Serializes a canonical anchored repair header in F2 format (`5/6/7` bytes, omitting
    /// `repair_seq`) into `out`.
    pub fn write_repair_to(header: &RepairHeader, out: &mut [u8]) -> Result<usize> {
        check_abi()?;
        let raw = header.to_raw();
        let out_len = out.len();
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: ABI v1 verified; `out_len` read before `out_ptr`; C checks capacity before write.
        let st = unsafe {
            sys::serval_stream_relative_frame_serialize_repair(&raw, out_ptr, out_len, &mut written)
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Parses and validates an F2 source or repair frame from the prefix of `bytes` within the
    /// transport-authenticated interval `[min_seq, max_seq]` (span `< 32,768`), returning
    /// `(frame, bytes_consumed)`.
    ///
    /// # Security
    /// Only invoke with a `[min_seq, max_seq]` interval authenticated by the enclosing AEAD transport.
    pub fn from_slice(bytes: &[u8], min_seq: u64, max_seq: u64) -> Result<(StreamFrame, usize)> {
        check_abi()?;
        let mut raw = sys::serval_stream_compact_frame_t::default();
        let mut consumed: usize = 0;
        // SAFETY: ABI v1 verified; C checks `in_bytes == 0` and tag bounds before reading.
        let st = unsafe {
            sys::serval_stream_relative_frame_deserialize(
                bytes.as_ptr(),
                bytes.len(),
                min_seq,
                max_seq,
                &mut raw,
                &mut consumed,
            )
        };
        ServalError::from_status(st)?;
        Ok((StreamFrame::from_raw(raw)?, consumed))
    }
}

/// Diagnostic counters snapshot for [`StreamDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StreamDecoderStats {
    /// Total systematic source packets ingested.
    pub source_received: u64,
    /// Total repair packets ingested.
    pub repairs_received: u64,
    /// Total erased source packets recovered.
    pub packets_recovered: u64,
    /// Stage 1 intact aligned chunk batch cancellations.
    pub stage1_chunk_cancellations: u64,
    /// Stage 2 damaged chunk survivor cancellations.
    pub stage2_chunk_cancellations: u64,
    /// Stage 3a degree-1 peels.
    pub stage3_deg1_peels: u64,
    /// Stage 3b dense Cauchy burst solves.
    pub stage3_dense_cauchy_solves: u64,
    /// Stage 3c staircase Gaussian/Schur pivots.
    pub stage3_staircase_pivots: u64,
    /// Equations held due to temporary linear dependence.
    pub singular_holds: u64,
}

impl StreamDecoderStats {
    pub(crate) const fn from_raw(raw: sys::serval_stream_decoder_stats_t) -> Self {
        Self {
            source_received: raw.source_received,
            repairs_received: raw.repairs_received,
            packets_recovered: raw.packets_recovered,
            stage1_chunk_cancellations: raw.stage1_chunk_cancellations,
            stage2_chunk_cancellations: raw.stage2_chunk_cancellations,
            stage3_deg1_peels: raw.stage3_deg1_peels,
            stage3_dense_cauchy_solves: raw.stage3_dense_cauchy_solves,
            stage3_staircase_pivots: raw.stage3_staircase_pivots,
            singular_holds: raw.singular_holds,
        }
    }
}

/// An erased source packet recovered by [`StreamDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredPacket {
    /// Source sequence number of the recovered packet.
    pub seq: u64,
    /// Recovered exact `packet_bytes` payload.
    pub data: Vec<u8>,
}

/// Mode 2 zero-delay causal sliding-window FEC encoder.
///
/// Exclusively owns its native encoder state, workspaces, scratch arenas, and optional
/// private worker pool. Safe to move between threads ([`Send`]), and intentionally
/// **not [`Sync`]**.
pub struct StreamEncoder {
    raw: NonNull<sys::serval_stream_encoder_t>,
    /// Set once a successful emit has produced the final repair ordinal (`u64::MAX`); cleared on
    /// reset. Lets owned emits report exhaustion before any allocation (native order).
    repair_exhausted: bool,
    /// Reusable pointer/capacity tables for scatter batches above the on-stack fast path.
    scratch: FfiScratch,
    /// Reusable native header staging for batches above the on-stack fast path.
    hdrs: Vec<sys::serval_stream_repair_header_t>,
}

// SAFETY: Each `serval_stream_encoder_t` exclusively owns its codec state, workspaces,
// scratch arenas, and optional private thread pool with zero per-handle TLS. Because
// `StreamEncoder` is `!Sync`, moving exclusive ownership across threads and dropping on
// another thread is sound.
unsafe impl Send for StreamEncoder {}

impl Drop for StreamEncoder {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `serval_stream_encoder_create` and is
        // exclusively owned by `self` until `Drop` runs exactly once.
        let _ = unsafe { sys::serval_stream_encoder_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for StreamEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamEncoder")
            .field("window_size", &self.window_size())
            .field("packet_bytes", &self.packet_bytes())
            .field("repair_wire_bytes", &self.repair_wire_bytes())
            .field("window_start", &self.window_start())
            .field("window_end_exclusive", &self.window_end_exclusive())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl StreamEncoder {
    /// Creates a new `StreamEncoder` configured by `config`.
    pub fn new(config: &StreamConfig) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_stream_encoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `raw_cfg` and `out_ptr` are valid pointers for this call.
        let st = unsafe { sys::serval_stream_encoder_create(&raw_cfg, &mut out_ptr) };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            raw,
            repair_exhausted: false,
            scratch: FfiScratch::default(),
            hdrs: Vec::new(),
        })
    }

    /// Creates a new `StreamEncoder` attached to a reusable shared [`ThreadPool`].
    ///
    /// Spawns zero private worker threads: `pool`'s thread count overrides `config.num_threads`
    /// (which is still validated `<= MAX_THREADS`) for dispatch and [`Self::num_threads`] across
    /// both creation and subsequent resets. Dropping `pool` while this encoder remains alive is
    /// safe (native code retains an intrusive atomic reference).
    pub fn with_pool(config: &StreamConfig, pool: &ThreadPool) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_stream_encoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `raw_cfg`, `pool`, and `out_ptr` are valid for this call.
        let st = unsafe {
            sys::serval_stream_encoder_create_with_pool(&raw_cfg, pool.as_raw(), &mut out_ptr)
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            raw,
            repair_exhausted: false,
            scratch: FfiScratch::default(),
            hdrs: Vec::new(),
        })
    }

    /// Transactionally resets this encoder to an empty stream, preserving its existing
    /// configuration (including `num_threads`).
    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; NULL cfg preserves config.
        let st = unsafe { sys::serval_stream_encoder_reset(self.raw.as_ptr(), ptr::null()) };
        ServalError::from_status(st)?;
        self.repair_exhausted = false;
        Ok(())
    }

    /// Records exhaustion if any successfully emitted header carries the final ordinal.
    fn note_emitted(&mut self, headers: &[RepairHeader]) {
        if headers.iter().any(|h| h.repair_seq == u64::MAX) {
            self.repair_exhausted = true;
        }
    }

    /// Transactionally resets this encoder with a new configuration.
    ///
    /// On error or OOM, the previous stream state remains intact.
    pub fn reset_with_config(&mut self, config: &StreamConfig) -> Result<()> {
        let raw_cfg = config.to_raw();
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; `raw_cfg` lives through call.
        let st = unsafe { sys::serval_stream_encoder_reset(self.raw.as_ptr(), &raw_cfg) };
        ServalError::from_status(st)?;
        self.repair_exhausted = false;
        Ok(())
    }

    /// Pushes the next causal source packet `seq` (`data.len() == packet_bytes()`).
    pub fn add_source_packet(&mut self, seq: u64, data: &[u8]) -> Result<()> {
        let expected = self.packet_bytes();
        let data_len = data.len();
        if data_len != expected || data_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        // SAFETY: `self.raw` is valid and exclusively borrowed; `data` has exact `expected` readable bytes.
        let st = unsafe {
            sys::serval_stream_encoder_add_source_packet(
                self.raw.as_ptr(),
                seq,
                data.as_ptr(),
                data_len,
            )
        };
        ServalError::from_status(st)
    }

    /// Advances `window_start` forward (e.g. on receiver ACK), retiring packets `< new_win_start`.
    pub fn advance_window(&mut self, new_win_start: u64) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`.
        let st =
            unsafe { sys::serval_stream_encoder_advance_window(self.raw.as_ptr(), new_win_start) };
        ServalError::from_status(st)
    }

    /// Emits one causal repair packet covering the active window into `out`.
    ///
    /// Returns `(header, repair_wire_bytes)` on success, or [`ServalError::NeedMorePackets`]
    /// if the active window is empty.
    pub fn emit_repair_into(&mut self, out: &mut [u8]) -> Result<(RepairHeader, usize)> {
        let wire = self.repair_wire_bytes();
        let out_len = out.len();
        if out_len < wire || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out.as_mut_ptr();
        // SAFETY: `out` has `out_len >= wire` writable bytes and stays exclusively borrowed for
        // the call; `out_len` was read before `out_ptr` (Stacked Borrows safe).
        let hdr = unsafe { self.emit_repair_raw(out_ptr, out_len)? };
        Ok((hdr, wire))
    }

    /// Single native emit into `out_ptr` (`cap` writable bytes); records exhaustion on success.
    ///
    /// # Safety
    /// `out_ptr` must be valid for writes of `cap >= repair_wire_bytes()` bytes for the call.
    unsafe fn emit_repair_raw(&mut self, out_ptr: *mut u8, cap: usize) -> Result<RepairHeader> {
        let mut raw_hdr = sys::serval_stream_repair_header_t::default();
        // SAFETY: Upheld by the caller; `raw_hdr` is valid aligned stack storage.
        let st = unsafe {
            sys::serval_stream_encoder_emit_repair(self.raw.as_ptr(), out_ptr, cap, &mut raw_hdr)
        };
        ServalError::from_status(st)?;
        let hdr = RepairHeader::from_raw(raw_hdr);
        self.note_emitted(&[hdr]);
        Ok(hdr)
    }

    /// Emits one causal repair packet covering the active window, returning `(header, payload)`.
    ///
    /// Allocation-free preflight in native order: sequence exhaustion (`CapacityExceeded`), then
    /// an empty window (`NeedMorePackets`); only then is the single (uninitialized) output row
    /// allocated, and its length is set only after native code wrote all `wire` bytes.
    pub fn emit_repair(&mut self) -> Result<(RepairHeader, Vec<u8>)> {
        if self.repair_exhausted {
            return Err(ServalError::CapacityExceeded);
        }
        if self.active_window_count() == 0 {
            return Err(ServalError::NeedMorePackets);
        }
        let wire = self.repair_wire_bytes();
        let mut buf = try_vec_uninit(wire)?;
        let out_ptr = buf.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        // SAFETY: `out_ptr` addresses `wire` bytes of owned spare capacity no Rust reference aliases.
        let hdr = unsafe { self.emit_repair_raw(out_ptr, wire)? };
        // SAFETY: Native success wrote exactly `repair_wire_bytes() == wire <= capacity` bytes.
        unsafe { buf.set_len(wire) };
        Ok((hdr, buf))
    }

    /// Shared scatter emission core: builds pointer/capacity tables and native header staging
    /// from `row(i, &mut items[i])` (on-stack for `count <= 64`, reusable per-handle scratch
    /// above, so zero Rust heap allocations in steady state), emits once, deposits converted
    /// headers via `on_header(&mut items[i], hdr)`, updates exhaustion tracking, and clears scratch.
    ///
    /// # Safety
    /// For every `i < items.len()`, `row(i, &mut items[i])` must return a pointer valid for writes
    /// of the returned capacity (`>= repair_wire_bytes()`) for the whole call, pairwise disjoint.
    unsafe fn emit_batch_raw<T>(
        &mut self,
        items: &mut [T],
        mut row: impl FnMut(usize, &mut T) -> (*mut u8, usize),
        mut on_header: impl FnMut(&mut T, RepairHeader),
    ) -> Result<()> {
        let n = items.len();
        let count = u32::try_from(n).map_err(|_| ServalError::InvalidArgument)?;
        let raw = self.raw.as_ptr();
        let mut hit_max = false;
        if n <= STACK_BATCH_CAP {
            let mut ptrs = [ptr::null_mut::<u8>(); STACK_BATCH_CAP];
            let mut caps = [0usize; STACK_BATCH_CAP];
            let mut raw_hdrs = [sys::serval_stream_repair_header_t::default(); STACK_BATCH_CAP];
            for (i, item) in items.iter_mut().enumerate() {
                let (p, c) = row(i, item);
                ptrs[i] = p;
                caps[i] = c;
            }
            // SAFETY: Caller contract; tables hold exactly `count` entries, disjoint from rows.
            let st = unsafe {
                sys::serval_stream_encoder_emit_repair_batch(
                    raw,
                    count,
                    ptrs.as_ptr(),
                    caps.as_ptr(),
                    raw_hdrs.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)?;
            for (item, &src) in items.iter_mut().zip(raw_hdrs.iter()) {
                let hdr = RepairHeader::from_raw(src);
                if hdr.repair_seq == u64::MAX {
                    hit_max = true;
                }
                on_header(item, hdr);
            }
        } else {
            let sc_guard = ClearScratchGuard(&mut self.scratch);
            let hdr_guard = ClearVecGuard(&mut self.hdrs);
            reserve_scratch(&mut sc_guard.0.ptrs, n)?;
            reserve_scratch(&mut sc_guard.0.lens, n)?;
            reserve_scratch(hdr_guard.0, n)?;
            for (i, item) in items.iter_mut().enumerate() {
                let (p, c) = row(i, item);
                sc_guard.0.ptrs.push(p);
                sc_guard.0.lens.push(c);
            }
            hdr_guard
                .0
                .resize(n, sys::serval_stream_repair_header_t::default());
            // SAFETY: Caller contract; tables hold exactly `count` entries, disjoint from rows.
            let st = unsafe {
                sys::serval_stream_encoder_emit_repair_batch(
                    raw,
                    count,
                    sc_guard.0.ptrs.as_ptr(),
                    sc_guard.0.lens.as_ptr(),
                    hdr_guard.0.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)?;
            for (item, &src) in items.iter_mut().zip(hdr_guard.0.iter()) {
                let hdr = RepairHeader::from_raw(src);
                if hdr.repair_seq == u64::MAX {
                    hit_max = true;
                }
                on_header(item, hdr);
            }
        }
        if hit_max {
            self.repair_exhausted = true;
        }
        Ok(())
    }

    /// Emits `outputs.len()` consecutive causal repair packets into caller-supplied disjoint slices.
    ///
    /// Performs zero Rust heap allocations for `outputs.len() <= 64`, and reuses per-handle
    /// pointer/capacity/header scratch above `64` (zero Rust heap allocations in steady state).
    pub fn emit_repair_batch_into(
        &mut self,
        outputs: &mut [&mut [u8]],
        out_headers: &mut [RepairHeader],
    ) -> Result<()> {
        if outputs.len() != out_headers.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count = u32::try_from(outputs.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            // SAFETY: Zero-count batch with NULL pointers validates handle cleanly.
            let st = unsafe {
                sys::serval_stream_encoder_emit_repair_batch(
                    self.raw.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                )
            };
            return ServalError::from_status(st);
        }

        let wire = self.repair_wire_bytes();
        for out in outputs.iter() {
            if out.len() < wire {
                return Err(ServalError::InvalidSize);
            }
        }

        let row = |i: usize, _: &mut RepairHeader| {
            let sl: &mut [u8] = &mut *outputs[i];
            let cap = sl.len();
            (sl.as_mut_ptr(), cap)
        };
        // SAFETY: Rust `&mut [&mut [u8]]` guarantees mutually disjoint output slices (each
        // `>= wire` bytes, validated above), live for the call; `len()` read before `as_mut_ptr()`.
        unsafe { self.emit_batch_raw(out_headers, row, |dst, hdr| *dst = hdr) }
    }

    /// Emits `count` consecutive causal repair packets into a contiguous slab (`row_stride == 0`
    /// defaults to `repair_wire_bytes()`). Performs zero Rust heap allocations for `count <= 64`,
    /// and reuses per-handle header staging above `64` (zero Rust heap allocations in steady state).
    pub fn emit_repair_batch_flat_into(
        &mut self,
        count: u32,
        out_flat: &mut [u8],
        row_stride: usize,
        out_headers: &mut [RepairHeader],
    ) -> Result<()> {
        if out_headers.len() != (count as usize) {
            return Err(ServalError::InvalidArgument);
        }
        if count == 0 {
            // SAFETY: Zero-count batch with NULL pointers validates handle cleanly.
            let st = unsafe {
                sys::serval_stream_encoder_emit_repair_batch_contiguous(
                    self.raw.as_ptr(),
                    0,
                    ptr::null_mut(),
                    0,
                    row_stride,
                    ptr::null_mut(),
                )
            };
            return ServalError::from_status(st);
        }

        let wire = self.repair_wire_bytes();
        let eff_stride = if row_stride == 0 { wire } else { row_stride };
        if eff_stride < wire {
            return Err(ServalError::InvalidSize);
        }
        let count_usize = usize::try_from(count).map_err(|_| ServalError::InvalidSize)?;
        let required = (count_usize - 1)
            .checked_mul(eff_stride)
            .and_then(|off| off.checked_add(wire))
            .ok_or(ServalError::InvalidSize)?;
        let out_len = out_flat.len();
        if out_len < required || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out_flat.as_mut_ptr();

        if count_usize <= STACK_BATCH_CAP {
            let mut raw_hdrs = [sys::serval_stream_repair_header_t::default(); STACK_BATCH_CAP];
            // SAFETY: `out_flat` and `raw_hdrs` are disjoint; `out_len` was read before `out_ptr`.
            let st = unsafe {
                sys::serval_stream_encoder_emit_repair_batch_contiguous(
                    self.raw.as_ptr(),
                    count,
                    out_ptr,
                    out_len,
                    row_stride,
                    raw_hdrs.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)?;
            for (dst, &src) in out_headers.iter_mut().zip(raw_hdrs.iter()) {
                *dst = RepairHeader::from_raw(src);
            }
            self.note_emitted(out_headers);
            Ok(())
        } else {
            let hdr_guard = ClearVecGuard(&mut self.hdrs);
            reserve_scratch(hdr_guard.0, count_usize)?;
            hdr_guard
                .0
                .resize(count_usize, sys::serval_stream_repair_header_t::default());
            // SAFETY: `out_flat` and the reusable header staging are disjoint; `out_len` was read
            // before `out_ptr`; staging holds exactly `count` headers.
            let st = unsafe {
                sys::serval_stream_encoder_emit_repair_batch_contiguous(
                    self.raw.as_ptr(),
                    count,
                    out_ptr,
                    out_len,
                    row_stride,
                    hdr_guard.0.as_mut_ptr(),
                )
            };
            ServalError::from_status(st)?;
            for (dst, &src) in out_headers.iter_mut().zip(hdr_guard.0.iter()) {
                *dst = RepairHeader::from_raw(src);
            }
            drop(hdr_guard);
            self.note_emitted(out_headers);
            Ok(())
        }
    }

    /// Emits `count` consecutive causal repair packets, returning `(header, payload)` pairs.
    pub fn emit_repair_batch(&mut self, count: u32) -> Result<Vec<(RepairHeader, Vec<u8>)>> {
        if count == 0 {
            self.emit_repair_batch_flat_into(0, &mut [], 0, &mut [])?;
            return Ok(Vec::new());
        }
        // Allocation-free preflight in native order: sequence exhaustion (final ordinal already
        // emitted, or the batch would cross `u64::MAX`) -> `CapacityExceeded`, then an empty
        // window -> `NeedMorePackets`; only then are `count` rows allocated.
        if self.repair_exhausted
            || self
                .next_repair_seq()
                .checked_add(u64::from(count - 1))
                .is_none()
        {
            return Err(ServalError::CapacityExceeded);
        }
        if self.active_window_count() == 0 {
            return Err(ServalError::NeedMorePackets);
        }
        let count_usize = usize::try_from(count).map_err(|_| ServalError::InvalidSize)?;
        let wire = self.repair_wire_bytes();
        // Allocate every final row, header slot, and scatter-pointer table BEFORE native emission
        // writes directly into them, so a Rust allocation failure returns `Err(OutOfMemory)`
        // without consuming `next_repair_seq` (a retry then produces identical headers).
        let mut out = try_vec_with_capacity::<(RepairHeader, Vec<u8>)>(count_usize)?;
        for _ in 0..count_usize {
            out.push((RepairHeader::default(), try_vec_uninit(wire)?));
        }
        // Rows are interchangeable empty buffers, so order them by heap address (in place, no
        // allocation): native overlap validation is linear for address-monotonic scatter tables
        // but falls back to a quadratic scan above 64 rows otherwise.
        out.sort_unstable_by_key(|(_, pkt)| pkt.as_ptr() as usize);
        let row = |_: usize, (_, pkt): &mut (RepairHeader, Vec<u8>)| {
            (pkt.spare_capacity_mut().as_mut_ptr().cast::<u8>(), wire)
        };
        // SAFETY: Distinct owned rows with spare capacity `>= wire` that no Rust reference
        // aliases during the call; headers are written directly into `out[i].0` after success.
        unsafe {
            self.emit_batch_raw(&mut out, row, |(hdr_slot, _), hdr| *hdr_slot = hdr)?;
        }
        for (_, pkt) in &mut out {
            // SAFETY: Native success wrote exactly `wire <= capacity` bytes into every row.
            unsafe { pkt.set_len(wire) };
        }
        Ok(out)
    }

    /// Configured source packet size `S` in bytes.
    pub fn packet_bytes(&self) -> usize {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_packet_bytes(self.raw.as_ptr()) }
    }

    /// Exact repair wire payload size (`align_up(S, 2)` for GF16, `align_up(S, 4)` for GF32).
    pub fn repair_wire_bytes(&self) -> usize {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_repair_wire_bytes(self.raw.as_ptr()) }
    }

    /// Configured sliding window width `W`.
    pub fn window_size(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_window_size(self.raw.as_ptr()) }
    }

    /// Inclusive oldest sequence number currently in the active window.
    pub fn window_start(&self) -> u64 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_window_start(self.raw.as_ptr()) }
    }

    /// Exclusive newest sequence number currently in the active window.
    pub fn window_end_exclusive(&self) -> u64 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_window_end_exclusive(self.raw.as_ptr()) }
    }

    /// Number of source packets currently active in the sliding window.
    pub fn active_window_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_active_window_count(self.raw.as_ptr()) }
    }

    /// Next monotonic repair ordinal to be emitted.
    pub fn next_repair_seq(&self) -> u64 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_next_repair_seq(self.raw.as_ptr()) }
    }

    /// Effective local worker thread count configured on this encoder.
    pub fn num_threads(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_encoder_num_threads(self.raw.as_ptr()) }
    }
}

/// Mode 2 zero-delay causal sliding-window FEC decoder.
///
/// Uses the native pull-based recovery FIFO (`pop_recovered`, `pop_recovered_into`,
/// `pop_recovered_seq`, `drain_recovered`) exclusively — never registering a Rust callback
/// across `extern "C"` — eliminating cross-FFI panic-unwinding and re-entrancy hazards.
///
/// Exclusively owns its native decoder state, workspaces, scratch arenas, and optional
/// private worker pool. Safe to move between threads ([`Send`]), and intentionally
/// **not [`Sync`]**.
pub struct StreamDecoder {
    raw: NonNull<sys::serval_stream_decoder_t>,
    /// Reusable pointer/length tables for repair batches above the on-stack fast path.
    scratch: FfiScratch,
    /// Reusable native header staging for repair batches above the on-stack fast path.
    hdrs: Vec<sys::serval_stream_repair_header_t>,
}

// SAFETY: Each `serval_stream_decoder_t` exclusively owns its codec state, workspaces,
// scratch arenas, and optional private thread pool with zero per-handle TLS, and no
// Rust callback is ever registered. Because `StreamDecoder` is `!Sync`, moving exclusive
// ownership across threads and dropping on another thread is sound.
unsafe impl Send for StreamDecoder {}

impl Drop for StreamDecoder {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `serval_stream_decoder_create`, is exclusively
        // owned by `self`, and no C callback is registered so destroy cannot fail on reentry.
        let _ = unsafe { sys::serval_stream_decoder_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for StreamDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamDecoder")
            .field("window_size", &self.window_size())
            .field("packet_bytes", &self.packet_bytes())
            .field("repair_wire_bytes", &self.repair_wire_bytes())
            .field("pending_recovered", &self.pending_recovered_count())
            .field("active_equations", &self.active_equation_count())
            .field("verify_wire_consistency", &self.verify_wire_consistency())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl StreamDecoder {
    /// Creates a new poll-mode `StreamDecoder` configured by `config`.
    pub fn new(config: &StreamConfig) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_stream_decoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `on_recover == None` selects pure poll FIFO mode.
        let st = unsafe {
            sys::serval_stream_decoder_create(&raw_cfg, None, ptr::null_mut(), &mut out_ptr)
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            raw,
            scratch: FfiScratch::default(),
            hdrs: Vec::new(),
        })
    }

    /// Creates a new poll-mode `StreamDecoder` attached to a reusable shared [`ThreadPool`].
    ///
    /// Spawns zero private worker threads: `pool`'s thread count overrides `config.num_threads`
    /// (which is still validated `<= MAX_THREADS`) for dispatch and [`Self::num_threads`] across
    /// both creation and subsequent resets. Dropping `pool` while this decoder remains alive is
    /// safe (native code retains an intrusive atomic reference).
    pub fn with_pool(config: &StreamConfig, pool: &ThreadPool) -> Result<Self> {
        check_abi()?;
        let raw_cfg = config.to_raw();
        let mut out_ptr: *mut sys::serval_stream_decoder_t = ptr::null_mut();
        // SAFETY: ABI v1 verified; `on_recover == None` selects pure poll FIFO mode.
        let st = unsafe {
            sys::serval_stream_decoder_create_with_pool(
                &raw_cfg,
                None,
                ptr::null_mut(),
                pool.as_raw(),
                &mut out_ptr,
            )
        };
        ServalError::from_status(st)?;
        let raw = NonNull::new(out_ptr).ok_or(ServalError::InternalError)?;
        Ok(Self {
            raw,
            scratch: FfiScratch::default(),
            hdrs: Vec::new(),
        })
    }

    /// Transactionally resets this decoder, preserving its existing configuration
    /// (including `num_threads`) and clearing active equations, history, stats, and FIFO.
    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; NULL cfg preserves config.
        let st = unsafe {
            sys::serval_stream_decoder_reset(self.raw.as_ptr(), ptr::null(), None, ptr::null_mut())
        };
        ServalError::from_status(st)
    }

    /// Transactionally resets this decoder with a new configuration.
    ///
    /// Preserves [`Self::verify_wire_consistency`]. On error or OOM, the previous decoder
    /// state remains intact.
    pub fn reset_with_config(&mut self, config: &StreamConfig) -> Result<()> {
        let raw_cfg = config.to_raw();
        // SAFETY: Exclusive `&mut self` owns valid handle `self.raw`; `raw_cfg` lives through call.
        let st = unsafe {
            sys::serval_stream_decoder_reset(self.raw.as_ptr(), &raw_cfg, None, ptr::null_mut())
        };
        ServalError::from_status(st)
    }

    /// Opt-in strict algebraic wire-consistency verification across redundant all-known repairs,
    /// retained duplicate sources, duplicate active repairs, and overdetermined newly-deg-0 /
    /// linearly-dependent equations (`true` enables strict verification; `false` restores the
    /// default trust-transport mode).
    ///
    /// Default is `false` (trust transport, matching authenticated transports such as
    /// AEAD / DTLS / QUIC). Enable (`true`) on unauthenticated links or diagnostics; toggling
    /// mid-stream is prospective only (it does not retroactively authenticate previously accepted
    /// packets). Odd-`S` zero-padding, empty-window zero payload, and header/bounds checks remain
    /// always fail-closed.
    ///
    /// Safe to toggle mid-stream; persists across [`Self::reset`] and [`Self::reset_with_config`].
    pub fn set_verify_wire_consistency(&mut self, enable: bool) -> Result<()> {
        // SAFETY: Exclusive `&mut self` owns live handle `self.raw` and no C callback is active.
        let st = unsafe {
            sys::serval_stream_decoder_set_verify_wire_consistency(
                self.raw.as_ptr(),
                u8::from(enable),
            )
        };
        ServalError::from_status(st)
    }

    /// Returns `true` if opt-in strict [`Self::set_verify_wire_consistency`] is enabled
    /// (default `false`).
    pub fn verify_wire_consistency(&self) -> bool {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_get_verify_wire_consistency(self.raw.as_ptr()) != 0 }
    }

    /// Ingests a received systematic source packet `seq` (`data.len() == packet_bytes()`).
    ///
    /// Any newly recovered erased packets are queued into the pull FIFO; retrieve them with
    /// [`Self::pop_recovered`], [`Self::pop_recovered_into`], or [`Self::drain_recovered`].
    pub fn add_source_packet(&mut self, seq: u64, data: &[u8]) -> Result<()> {
        let expected = self.packet_bytes();
        let data_len = data.len();
        if data_len != expected || data_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        // SAFETY: `self.raw` is valid and exclusively borrowed; `data` has exact `expected` readable bytes.
        let st = unsafe {
            sys::serval_stream_decoder_add_source_packet(
                self.raw.as_ptr(),
                seq,
                data.as_ptr(),
                data_len,
            )
        };
        ServalError::from_status(st)
    }

    /// Ingests a single received causal repair packet (`data.len() == repair_wire_bytes()`).
    pub fn add_repair_packet(&mut self, header: &RepairHeader, data: &[u8]) -> Result<()> {
        let expected = self.repair_wire_bytes();
        let data_len = data.len();
        if data_len != expected || data_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let raw_hdr = header.to_raw();
        // SAFETY: `raw_hdr` and `data` are valid and immutable for the synchronous FFI call.
        let st = unsafe {
            sys::serval_stream_decoder_add_repair_packet(
                self.raw.as_ptr(),
                &raw_hdr,
                data.as_ptr(),
                data_len,
            )
        };
        ServalError::from_status(st)
    }

    /// Ingests a batch of repair packets (enabling shared `V_4`-coset Stage 1/2 batch cancellation).
    ///
    /// Projects `AsRef<[u8]>` strictly once per repair for soundness against interior mutability.
    ///
    /// **Partial commit on error:** Earlier valid repairs in the batch may commit decoder state
    /// and enqueue newly recovered packets into the recovery FIFO before a later malformed or
    /// contradictory repair returns `Err(...)`. Callers should still drain the recovery FIFO
    /// (and avoid blindly replaying the entire batch) when an error occurs.
    pub fn add_repair_batch<P: AsRef<[u8]>>(
        &mut self,
        headers: &[RepairHeader],
        repairs: &[P],
    ) -> Result<()> {
        if headers.len() != repairs.len() {
            return Err(ServalError::InvalidArgument);
        }
        let count = u32::try_from(headers.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            // SAFETY: Zero-count batch with NULL pointers validates handle cleanly.
            let st = unsafe {
                sys::serval_stream_decoder_add_repair_batch(
                    self.raw.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                )
            };
            return ServalError::from_status(st);
        }

        let wire = self.repair_wire_bytes();
        if headers.len() <= STACK_BATCH_CAP {
            let mut raw_hdrs = [sys::serval_stream_repair_header_t::default(); STACK_BATCH_CAP];
            let mut ptrs = [ptr::null::<u8>(); STACK_BATCH_CAP];
            let mut lens = [0usize; STACK_BATCH_CAP];
            for (((dst_h, dst_p), dst_l), (hdr, rep)) in raw_hdrs
                .iter_mut()
                .zip(ptrs.iter_mut())
                .zip(lens.iter_mut())
                .zip(headers.iter().zip(repairs.iter()))
            {
                let bytes = rep.as_ref();
                let len = bytes.len();
                if len != wire || len == 0 {
                    return Err(ServalError::InvalidSize);
                }
                *dst_h = hdr.to_raw();
                *dst_p = bytes.as_ptr();
                *dst_l = len;
            }
            // SAFETY: Every `(ptrs[i], lens[i])` comes from a single validated `as_ref()` view
            // with `len == wire`, and `repairs` stays immutably borrowed through return.
            let st = unsafe {
                sys::serval_stream_decoder_add_repair_batch(
                    self.raw.as_ptr(),
                    raw_hdrs.as_ptr(),
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    count,
                )
            };
            ServalError::from_status(st)
        } else {
            let n = headers.len();
            let hdr_guard = ClearVecGuard(&mut self.hdrs);
            let sc_guard = ClearScratchGuard(&mut self.scratch);
            reserve_scratch(hdr_guard.0, n)?;
            reserve_scratch(&mut sc_guard.0.ptrs, n)?;
            reserve_scratch(&mut sc_guard.0.lens, n)?;
            for (hdr, rep) in headers.iter().zip(repairs.iter()) {
                let bytes = rep.as_ref();
                let len = bytes.len();
                if len != wire || len == 0 {
                    return Err(ServalError::InvalidSize);
                }
                hdr_guard.0.push(hdr.to_raw());
                sc_guard.0.ptrs.push(bytes.as_ptr().cast_mut());
                sc_guard.0.lens.push(len);
            }
            // SAFETY: Every `(ptrs[i], lens[i])` comes from a single validated `as_ref()` view
            // with `len == wire` (only read; `*mut`/`*const` share layout), and `repairs` stays
            // immutably borrowed through return.
            let st = unsafe {
                sys::serval_stream_decoder_add_repair_batch(
                    self.raw.as_ptr(),
                    hdr_guard.0.as_ptr(),
                    sc_guard.0.ptrs.as_ptr().cast::<*const u8>(),
                    sc_guard.0.lens.as_ptr(),
                    count,
                )
            };
            ServalError::from_status(st)
        }
    }

    /// Ingests a batch of repair packets from a contiguous slab (`row_stride == 0` defaults to
    /// `repair_wire_bytes()`).
    ///
    /// **Partial commit on error:** Earlier valid repairs in the batch may commit decoder state
    /// and enqueue newly recovered packets into the recovery FIFO before a later malformed or
    /// contradictory repair returns `Err(...)`. Callers should still inspect/drain the FIFO
    /// after an error.
    pub fn add_repair_batch_flat(
        &mut self,
        headers: &[RepairHeader],
        repairs_flat: &[u8],
        row_stride: usize,
    ) -> Result<()> {
        let count = u32::try_from(headers.len()).map_err(|_| ServalError::InvalidArgument)?;
        if count == 0 {
            // SAFETY: Zero-count batch with NULL pointers validates handle cleanly.
            let st = unsafe {
                sys::serval_stream_decoder_add_repair_batch_contiguous(
                    self.raw.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    row_stride,
                    0,
                )
            };
            return ServalError::from_status(st);
        }

        let wire = self.repair_wire_bytes();
        let eff_stride = if row_stride == 0 { wire } else { row_stride };
        if eff_stride < wire {
            return Err(ServalError::InvalidSize);
        }
        let required = (headers.len() - 1)
            .checked_mul(eff_stride)
            .and_then(|off| off.checked_add(wire))
            .ok_or(ServalError::InvalidSize)?;
        let flat_len = repairs_flat.len();
        if flat_len < required || flat_len == 0 {
            return Err(ServalError::InvalidSize);
        }

        if headers.len() <= STACK_BATCH_CAP {
            let mut raw_hdrs = [sys::serval_stream_repair_header_t::default(); STACK_BATCH_CAP];
            for (dst, hdr) in raw_hdrs.iter_mut().zip(headers.iter()) {
                *dst = hdr.to_raw();
            }
            // SAFETY: `raw_hdrs` and `repairs_flat` are valid and immutable with checked bounds.
            let st = unsafe {
                sys::serval_stream_decoder_add_repair_batch_contiguous(
                    self.raw.as_ptr(),
                    raw_hdrs.as_ptr(),
                    repairs_flat.as_ptr(),
                    flat_len,
                    row_stride,
                    count,
                )
            };
            ServalError::from_status(st)
        } else {
            let hdr_guard = ClearVecGuard(&mut self.hdrs);
            reserve_scratch(hdr_guard.0, headers.len())?;
            hdr_guard.0.extend(headers.iter().map(|h| h.to_raw()));
            // SAFETY: The reusable header staging and `repairs_flat` are valid and immutable with
            // checked bounds for the call.
            let st = unsafe {
                sys::serval_stream_decoder_add_repair_batch_contiguous(
                    self.raw.as_ptr(),
                    hdr_guard.0.as_ptr(),
                    repairs_flat.as_ptr(),
                    flat_len,
                    row_stride,
                    count,
                )
            };
            ServalError::from_status(st)
        }
    }

    /// Current depth of the bounded recovery FIFO (capped at the effective source retention ring
    /// capacity `next_pow2(clamp(window_size * decoder_history_windows, 256, 65536))`).
    ///
    /// This is an upper bound: un-popped packets evicted past the retained source history are
    /// skipped on pop.
    pub fn pending_recovered_count(&self) -> usize {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_recovered_count(self.raw.as_ptr()) }
    }

    /// Pops only the sequence number of the next live recovered packet without copying its payload
    /// (call [`Self::copy_source_packet`] if you later need its payload while still in history).
    ///
    /// Returns `Ok(Some(seq))` when a live entry was popped, or `Ok(None)` when the FIFO is empty.
    pub fn pop_recovered_seq(&mut self) -> Result<Option<u64>> {
        let mut seq: u64 = 0;
        let mut written: usize = 0;
        // SAFETY: `out_data == NULL` and `out_cap == 0` selects sequence-only polling per `serval_c.h`.
        let st = unsafe {
            sys::serval_stream_decoder_pop_recovered(
                self.raw.as_ptr(),
                &mut seq,
                ptr::null_mut(),
                0,
                &mut written,
            )
        };
        match st {
            sys::SERVAL_STATUS_OK => Ok(Some(seq)),
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Ok(None),
            other => Err(ServalError::from_status(other).unwrap_err()),
        }
    }

    /// Pops the next recovered packet into caller-supplied buffer `out` (`out.len() >= packet_bytes()`).
    ///
    /// - Returns `Ok(Some(seq))` when a live recovered packet was written into `out[..packet_bytes()]`.
    /// - Returns `Ok(None)` when the recovery FIFO is empty.
    /// - Returns `Err(ServalError::InvalidSize)` **without popping** if `out.len() < packet_bytes()`.
    pub fn pop_recovered_into(&mut self, out: &mut [u8]) -> Result<Option<u64>> {
        let s = self.packet_bytes();
        let out_len = out.len();
        if out_len < s || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out.as_mut_ptr();
        let mut seq: u64 = 0;
        let mut written: usize = 0;
        // SAFETY: `out` is exclusively borrowed with `out_len >= s`; `out_len` was read before
        // deriving `out_ptr` (Stacked Borrows safe), and `seq`/`written` are stack locals.
        let st = unsafe {
            sys::serval_stream_decoder_pop_recovered(
                self.raw.as_ptr(),
                &mut seq,
                out_ptr,
                out_len,
                &mut written,
            )
        };
        match st {
            sys::SERVAL_STATUS_OK => {
                if written != s {
                    return Err(ServalError::InternalError);
                }
                Ok(Some(seq))
            }
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Ok(None),
            other => Err(ServalError::from_status(other).unwrap_err()),
        }
    }

    /// Pops the next recovered packet as an owned [`RecoveredPacket`].
    ///
    /// Returns `Ok(None)` when the recovery FIFO is empty, and propagates any unexpected
    /// native error as `Err(e)`.
    pub fn pop_recovered(&mut self) -> Result<Option<RecoveredPacket>> {
        if self.pending_recovered_count() == 0 {
            return Ok(None);
        }
        let s = self.packet_bytes();
        if s == 0 {
            return Err(ServalError::InternalError);
        }
        let mut buf = try_vec_uninit(s)?;
        let out_ptr = buf.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        let mut seq: u64 = 0;
        let mut written: usize = 0;
        // SAFETY: `out_ptr` addresses `s` bytes of owned spare capacity that no Rust reference
        // aliases; `seq` / `written` are stack locals.
        let st = unsafe {
            sys::serval_stream_decoder_pop_recovered(
                self.raw.as_ptr(),
                &mut seq,
                out_ptr,
                s,
                &mut written,
            )
        };
        match st {
            sys::SERVAL_STATUS_OK => {
                if written != s {
                    return Err(ServalError::InternalError);
                }
                // SAFETY: Native success wrote exactly `written == s <= capacity` bytes.
                unsafe { buf.set_len(written) };
                Ok(Some(RecoveredPacket { seq, data: buf }))
            }
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Ok(None),
            other => Err(ServalError::from_status(other).unwrap_err()),
        }
    }

    /// Returns a draining iterator over all currently pending recovered packets.
    ///
    /// Stops cleanly when the FIFO is drained (`None`) or after yielding one `Err(e)`.
    pub fn drain_recovered(&mut self) -> RecoveredIter<'_> {
        RecoveredIter {
            decoder: self,
            done: false,
        }
    }

    /// Returns `true` if source packet `seq` is currently known within retained decoder history.
    pub fn has_source_packet(&self, seq: u64) -> bool {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_has_source_packet(self.raw.as_ptr(), seq) != 0 }
    }

    /// Copies retained source packet `seq` into `out` (`out.len() >= packet_bytes()`).
    ///
    /// Returns `Ok(packet_bytes)` if copied, or `Err(ServalError::NeedMorePackets)` if `seq`
    /// is not known or has been evicted from retained history.
    pub fn copy_source_packet(&self, seq: u64, out: &mut [u8]) -> Result<usize> {
        let s = self.packet_bytes();
        let out_len = out.len();
        if out_len < s || out_len == 0 {
            return Err(ServalError::InvalidSize);
        }
        let out_ptr = out.as_mut_ptr();
        let mut written: usize = 0;
        // SAFETY: `self.raw` is a live handle (`!Sync`), `out_len >= s` was read before `out_ptr`.
        let st = unsafe {
            sys::serval_stream_decoder_copy_source_packet(
                self.raw.as_ptr(),
                seq,
                out_ptr,
                out_len,
                &mut written,
            )
        };
        ServalError::from_status(st)?;
        Ok(written)
    }

    /// Configured source packet size `S` in bytes.
    pub fn packet_bytes(&self) -> usize {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_packet_bytes(self.raw.as_ptr()) }
    }

    /// Exact repair wire payload size (`align_up(S, 2)` for GF16, `align_up(S, 4)` for GF32).
    pub fn repair_wire_bytes(&self) -> usize {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_repair_wire_bytes(self.raw.as_ptr()) }
    }

    /// Configured sliding window width `W`.
    pub fn window_size(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_window_size(self.raw.as_ptr()) }
    }

    /// Number of currently active unresolved repair equations.
    pub fn active_equation_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_active_equation_count(self.raw.as_ptr()) }
    }

    /// Number of currently unresolved erased source packets referenced by active equations.
    pub fn unresolved_erasure_count(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_unresolved_erasure_count(self.raw.as_ptr()) }
    }

    /// Returns a snapshot of cumulative decoder statistics.
    pub fn stats(&self) -> StreamDecoderStats {
        let mut raw = sys::serval_stream_decoder_stats_t::default();
        // SAFETY: Live handle (`!Sync`) and valid aligned stack storage `raw`.
        let _ = unsafe { sys::serval_stream_decoder_stats(self.raw.as_ptr(), &mut raw) };
        StreamDecoderStats::from_raw(raw)
    }

    /// Effective local worker thread count configured on this decoder.
    pub fn num_threads(&self) -> u32 {
        // SAFETY: Live handle, `!Sync` prevents concurrent mutation.
        unsafe { sys::serval_stream_decoder_num_threads(self.raw.as_ptr()) }
    }
}

/// Draining iterator returned by [`StreamDecoder::drain_recovered`].
#[derive(Debug)]
pub struct RecoveredIter<'a> {
    decoder: &'a mut StreamDecoder,
    done: bool,
}

impl Iterator for RecoveredIter<'_> {
    type Item = Result<RecoveredPacket>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.decoder.pop_recovered() {
            Ok(Some(pkt)) => Some(Ok(pkt)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(err) => {
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

impl FusedIterator for RecoveredIter<'_> {}
