//! Safe Rust API for Serval v1 Mode 2 zero-delay causal sliding-window streaming FEC.

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::slice;

use crate::{sys, Error, IngestOutcome, Result, ThreadPool};

/// Finite field used for v1 Mode 2 streaming repair symbols.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ParityField {
    /// `GF(2^16)` (2-byte repair alignment).
    Gf16,
    /// `GF(2^32)` (4-byte repair alignment).
    Gf32,
}

impl ParityField {
    pub(crate) fn to_raw(self) -> sys::serval_stream_parity_field_t {
        match self {
            Self::Gf16 => sys::SERVAL_STREAM_PARITY_GF16,
            Self::Gf32 => sys::SERVAL_STREAM_PARITY_GF32,
        }
    }

    pub(crate) fn from_raw(raw: sys::serval_stream_parity_field_t) -> Self {
        match raw {
            sys::SERVAL_STREAM_PARITY_GF32 => Self::Gf32,
            _ => Self::Gf16,
        }
    }
}

/// Chunk schedule for v1 Mode 2 streaming windows.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ChunkSchedule {
    /// Fixed chunk width up to 256 packets (default).
    Flat256,
    /// Dyadic ramp chunk schedule.
    DyadicRamp,
}

impl ChunkSchedule {
    pub(crate) fn to_raw(self) -> sys::serval_stream_chunk_schedule_t {
        match self {
            Self::Flat256 => sys::SERVAL_STREAM_CHUNK_FLAT256,
            Self::DyadicRamp => sys::SERVAL_STREAM_CHUNK_DYADIC_RAMP,
        }
    }

    pub(crate) fn from_raw(raw: sys::serval_stream_chunk_schedule_t) -> Self {
        match raw {
            sys::SERVAL_STREAM_CHUNK_DYADIC_RAMP => Self::DyadicRamp,
            _ => Self::Flat256,
        }
    }
}

/// Configuration for [`StreamEncoder`] and [`StreamDecoder`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct StreamConfig {
    /// Source packet payload size in bytes (`S >= 1`).
    pub packet_bytes: usize,
    /// Sliding window size `W` in `[16, 16384]`.
    pub window_size: u32,
    /// Repair finite field (`GF16` or `GF32`).
    pub parity_field: ParityField,
    /// Chunk schedule (`Flat256` or `DyadicRamp`).
    pub chunk_schedule: ChunkSchedule,
    /// Maximum chunk size (power of 2 in `[16, 256]`).
    pub max_chunk_size: u32,
    /// Deterministic parity coset seed.
    pub key_seed: u32,
    /// Decoder history multiplier in `[1, 4]`.
    pub decoder_history_windows: u32,
    /// Maximum active repairs (`0` = auto).
    pub decoder_max_active_repairs: u32,
    /// Private worker count (`0` or `1` = 1T; `2..=128` = private pool).
    pub num_threads: u32,
}

impl Default for StreamConfig {
    fn default() -> Self {
        let mut raw = sys::serval_stream_config_t::default();
        // SAFETY: raw is valid writable storage.
        unsafe { sys::serval_stream_config_default(&mut raw) };
        Self {
            packet_bytes: raw.packet_bytes,
            window_size: raw.window_size,
            parity_field: ParityField::from_raw(raw.parity_field),
            chunk_schedule: ChunkSchedule::from_raw(raw.chunk_schedule),
            max_chunk_size: raw.max_chunk_size,
            key_seed: raw.key_seed,
            decoder_history_windows: raw.decoder_history_windows,
            decoder_max_active_repairs: raw.decoder_max_active_repairs,
            num_threads: raw.num_threads,
        }
    }
}

impl StreamConfig {
    pub(crate) fn to_raw(self) -> sys::serval_stream_config_t {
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

/// Exact repair wire length in bytes (`align_up(packet_bytes, 2)` for GF16, `align_up(..., 4)` for GF32).
pub fn repair_wire_bytes(packet_bytes: usize, field: ParityField) -> Result<usize> {
    // SAFETY: Pure stateless helper.
    let n = unsafe { sys::serval_stream_repair_wire_bytes(packet_bytes, field.to_raw()) };
    if n == 0 {
        Err(Error::InvalidSize)
    } else {
        Ok(n)
    }
}

/// Mode 2 causal repair header (`serval_stream_repair_header_t`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct RepairHeader {
    /// Inclusive oldest source sequence number covered by this repair.
    pub win_start: u64,
    /// Exclusive newest source sequence number covered by this repair.
    pub win_end_exclusive: u64,
    /// Monotonic repair ordinal (omitted by compact/relative framing).
    pub repair_seq: u64,
    /// Field evaluation coordinate.
    pub repair_coord: u32,
    /// Header flags (bit 0: `SERVAL_STREAM_REPAIR_FLAG_GF32`).
    pub flags: u16,
    /// Reserved (must be 0).
    pub reserved: u16,
}

impl RepairHeader {
    pub(crate) fn to_raw(self) -> sys::serval_stream_repair_header_t {
        sys::serval_stream_repair_header_t {
            win_start: self.win_start,
            win_end_exclusive: self.win_end_exclusive,
            repair_seq: self.repair_seq,
            repair_coord: self.repair_coord,
            flags: self.flags,
            reserved: self.reserved,
        }
    }

    pub(crate) fn from_raw(r: sys::serval_stream_repair_header_t) -> Self {
        Self {
            win_start: r.win_start,
            win_end_exclusive: r.win_end_exclusive,
            repair_seq: r.repair_seq,
            repair_coord: r.repair_coord,
            flags: r.flags,
            reserved: r.reserved,
        }
    }

    /// Serialize to portable 32-byte little-endian wire header.
    pub fn serialize(&self) -> Result<[u8; sys::SERVAL_STREAM_REPAIR_HEADER_BYTES]> {
        let raw = self.to_raw();
        let mut out = [0u8; sys::SERVAL_STREAM_REPAIR_HEADER_BYTES];
        // SAFETY: raw and out are disjoint valid buffers.
        let rc = unsafe {
            sys::serval_stream_repair_header_serialize(&raw, out.as_mut_ptr(), out.len())
        };
        Error::from_raw(rc)?;
        Ok(out)
    }

    /// Deserialize a 32-byte wire repair header.
    pub fn deserialize(bytes: &[u8]) -> Result<Self> {
        let mut raw = sys::serval_stream_repair_header_t::default();
        // SAFETY: bytes and raw are disjoint valid buffers.
        let rc = unsafe {
            sys::serval_stream_repair_header_deserialize(bytes.as_ptr(), bytes.len(), &mut raw)
        };
        Error::from_raw(rc)?;
        Ok(Self::from_raw(raw))
    }

    /// Return whether this header uses canonical anchored compact encoding.
    pub fn is_canonical_anchored(&self) -> bool {
        let raw = self.to_raw();
        // SAFETY: raw is a valid struct reference.
        unsafe { sys::serval_stream_repair_header_is_canonical_anchored(&raw) != 0 }
    }

    /// Encoded byte length under stateless M2-Var compact framing (`0` if invalid).
    pub fn compact_size(&self) -> usize {
        let raw = self.to_raw();
        // SAFETY: raw is a valid struct reference.
        unsafe { sys::serval_stream_repair_header_compact_size(&raw) }
    }

    /// Serialize using stateless M2-Var compact framing (`8..=14` bytes).
    pub fn serialize_compact(&self) -> Result<Vec<u8>> {
        let raw = self.to_raw();
        let mut buf = [0u8; sys::SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES];
        let mut written = 0usize;
        // SAFETY: raw, buf, and written are disjoint valid storage.
        let rc = unsafe {
            sys::serval_stream_repair_header_serialize_compact(
                &raw,
                buf.as_mut_ptr(),
                buf.len(),
                &mut written,
            )
        };
        Error::from_raw(rc)?;
        Ok(buf[..written].to_vec())
    }

    /// Deserialize a stateless M2-Var compact repair header, returning `(header, bytes_consumed)`.
    pub fn deserialize_compact(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut raw = sys::serval_stream_repair_header_t::default();
        let mut consumed = 0usize;
        // SAFETY: bytes, raw, and consumed are disjoint valid storage.
        let rc = unsafe {
            sys::serval_stream_repair_header_deserialize_compact(
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut consumed,
            )
        };
        Error::from_raw(rc)?;
        Ok((Self::from_raw(raw), consumed))
    }

    /// Encoded byte length under transport-authenticated M2-R relative framing (`0` if invalid).
    pub fn relative_size(&self) -> usize {
        let raw = self.to_raw();
        // SAFETY: raw is a valid struct reference.
        unsafe { sys::serval_stream_repair_header_relative_size(&raw) }
    }

    /// Serialize using transport-authenticated M2-R relative framing (`6` or `7` bytes).
    pub fn serialize_relative(&self) -> Result<Vec<u8>> {
        let raw = self.to_raw();
        let mut buf = [0u8; sys::SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES];
        let mut written = 0usize;
        // SAFETY: raw, buf, and written are disjoint valid storage.
        let rc = unsafe {
            sys::serval_stream_repair_header_serialize_relative(
                &raw,
                buf.as_mut_ptr(),
                buf.len(),
                &mut written,
            )
        };
        Error::from_raw(rc)?;
        Ok(buf[..written].to_vec())
    }

    /// Deserialize a transport-authenticated M2-R relative repair header within `[min_win_start, max_win_start]`.
    pub fn deserialize_relative(
        bytes: &[u8],
        min_win_start: u64,
        max_win_start: u64,
    ) -> Result<(Self, usize)> {
        let mut raw = sys::serval_stream_repair_header_t::default();
        let mut consumed = 0usize;
        // SAFETY: bytes, raw, and consumed are disjoint valid storage.
        let rc = unsafe {
            sys::serval_stream_repair_header_deserialize_relative(
                bytes.as_ptr(),
                bytes.len(),
                min_win_start,
                max_win_start,
                &mut raw,
                &mut consumed,
            )
        };
        Error::from_raw(rc)?;
        Ok((Self::from_raw(raw), consumed))
    }
}

/// Multiplexed Mode 2 wire frame (M2-Var compact, F1 Short absolute, or F2 Relative).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CompactFrame {
    /// Source packet sequence number frame.
    Source(u64),
    /// Repair packet header frame.
    Repair(RepairHeader),
}

impl CompactFrame {
    fn from_raw(raw: sys::serval_stream_compact_frame_t) -> Result<Self> {
        match raw.kind {
            sys::SERVAL_STREAM_FRAME_SOURCE => Ok(Self::Source(raw.source_seq)),
            sys::SERVAL_STREAM_FRAME_REPAIR => Ok(Self::Repair(RepairHeader::from_raw(raw.repair))),
            _ => Err(Error::InvalidArgument),
        }
    }

    /// Inspect M2-Var compact frame length from leading prefix bytes (`0` if invalid/truncated).
    pub fn compact_size_from_prefix(prefix: &[u8]) -> usize {
        // SAFETY: prefix is valid for prefix.len() bytes.
        unsafe { sys::serval_stream_compact_frame_size_from_prefix(prefix.as_ptr(), prefix.len()) }
    }

    /// Encoded M2-Var source frame length (`5`, `7`, or `9` bytes).
    pub fn compact_source_size(seq: u64) -> usize {
        // SAFETY: Stateless helper.
        unsafe { sys::serval_stream_compact_frame_source_size(seq) }
    }

    /// Serialize under M2-Var compact multiplexed framing.
    pub fn serialize_compact(&self) -> Result<Vec<u8>> {
        let mut buf = [0u8; sys::SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES];
        let mut written = 0usize;
        let rc = match *self {
            Self::Source(seq) => unsafe {
                sys::serval_stream_compact_frame_serialize_source(
                    seq,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut written,
                )
            },
            Self::Repair(hdr) => {
                let raw = hdr.to_raw();
                unsafe {
                    sys::serval_stream_compact_frame_serialize_repair(
                        &raw,
                        buf.as_mut_ptr(),
                        buf.len(),
                        &mut written,
                    )
                }
            }
        };
        Error::from_raw(rc)?;
        Ok(buf[..written].to_vec())
    }

    /// Deserialize an M2-Var compact multiplexed frame.
    pub fn deserialize_compact(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut raw = sys::serval_stream_compact_frame_t::default();
        let mut consumed = 0usize;
        // SAFETY: Disjoint valid buffers.
        let rc = unsafe {
            sys::serval_stream_compact_frame_deserialize(
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut consumed,
            )
        };
        Error::from_raw(rc)?;
        Ok((Self::from_raw(raw)?, consumed))
    }

    /// Inspect F1 Short frame length from leading prefix bytes (`0` if invalid/truncated).
    pub fn short_size_from_prefix(prefix: &[u8]) -> usize {
        // SAFETY: prefix is valid for prefix.len() bytes.
        unsafe { sys::serval_stream_short_frame_size_from_prefix(prefix.as_ptr(), prefix.len()) }
    }

    /// Encoded F1 Short source frame length (`2..=9` bytes).
    pub fn short_source_size(seq: u64) -> usize {
        // SAFETY: Stateless helper.
        unsafe { sys::serval_stream_short_frame_source_size(seq) }
    }

    /// Encoded F1 Short repair frame length (`6..=14` bytes).
    pub fn short_repair_size(hdr: &RepairHeader) -> usize {
        let raw = hdr.to_raw();
        // SAFETY: raw is valid.
        unsafe { sys::serval_stream_short_frame_repair_size(&raw) }
    }

    /// Serialize under F1 Short absolute multiplexed framing.
    pub fn serialize_short(&self) -> Result<Vec<u8>> {
        let mut buf = [0u8; sys::SERVAL_STREAM_FRAME_SHORT_MAX_BYTES];
        let mut written = 0usize;
        let rc = match *self {
            Self::Source(seq) => unsafe {
                sys::serval_stream_short_frame_serialize_source(
                    seq,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut written,
                )
            },
            Self::Repair(hdr) => {
                let raw = hdr.to_raw();
                unsafe {
                    sys::serval_stream_short_frame_serialize_repair(
                        &raw,
                        buf.as_mut_ptr(),
                        buf.len(),
                        &mut written,
                    )
                }
            }
        };
        Error::from_raw(rc)?;
        Ok(buf[..written].to_vec())
    }

    /// Deserialize an F1 Short absolute multiplexed frame.
    pub fn deserialize_short(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut raw = sys::serval_stream_compact_frame_t::default();
        let mut consumed = 0usize;
        // SAFETY: Disjoint valid buffers.
        let rc = unsafe {
            sys::serval_stream_short_frame_deserialize(
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut consumed,
            )
        };
        Error::from_raw(rc)?;
        Ok((Self::from_raw(raw)?, consumed))
    }

    /// Inspect F2 Relative frame length from leading prefix byte (`0` if invalid).
    pub fn relative_size_from_prefix(prefix: &[u8]) -> usize {
        // SAFETY: prefix is valid for prefix.len() bytes.
        unsafe { sys::serval_stream_relative_frame_size_from_prefix(prefix.as_ptr(), prefix.len()) }
    }

    /// Encoded F2 Relative source frame length (`2` bytes).
    pub fn relative_source_size(seq: u64) -> usize {
        // SAFETY: Stateless helper.
        unsafe { sys::serval_stream_relative_frame_source_size(seq) }
    }

    /// Encoded F2 Relative repair frame length (`5`, `6`, or `7` bytes).
    pub fn relative_repair_size(hdr: &RepairHeader) -> usize {
        let raw = hdr.to_raw();
        // SAFETY: raw is valid.
        unsafe { sys::serval_stream_relative_frame_repair_size(&raw) }
    }

    /// Serialize under transport-authenticated F2 Relative multiplexed framing.
    pub fn serialize_relative(&self) -> Result<Vec<u8>> {
        let mut buf = [0u8; sys::SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES];
        let mut written = 0usize;
        let rc = match *self {
            Self::Source(seq) => unsafe {
                sys::serval_stream_relative_frame_serialize_source(
                    seq,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut written,
                )
            },
            Self::Repair(hdr) => {
                let raw = hdr.to_raw();
                unsafe {
                    sys::serval_stream_relative_frame_serialize_repair(
                        &raw,
                        buf.as_mut_ptr(),
                        buf.len(),
                        &mut written,
                    )
                }
            }
        };
        Error::from_raw(rc)?;
        Ok(buf[..written].to_vec())
    }

    /// Deserialize a transport-authenticated F2 Relative multiplexed frame within `[min_seq, max_seq]`.
    pub fn deserialize_relative(bytes: &[u8], min_seq: u64, max_seq: u64) -> Result<(Self, usize)> {
        let mut raw = sys::serval_stream_compact_frame_t::default();
        let mut consumed = 0usize;
        // SAFETY: Disjoint valid buffers.
        let rc = unsafe {
            sys::serval_stream_relative_frame_deserialize(
                bytes.as_ptr(),
                bytes.len(),
                min_seq,
                max_seq,
                &mut raw,
                &mut consumed,
            )
        };
        Error::from_raw(rc)?;
        Ok((Self::from_raw(raw)?, consumed))
    }
}

/// Diagnostic counters returned by [`StreamDecoder::stats`].
pub type StreamDecoderStats = sys::serval_stream_decoder_stats_t;

/// Serval v1 Mode 2 zero-delay causal sliding-window encoder (`Send`, `!Sync`).
pub struct StreamEncoder {
    raw: NonNull<sys::serval_stream_encoder_t>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: serval_stream_encoder_t exclusively owns its state and is safe to move across threads.
unsafe impl Send for StreamEncoder {}

impl fmt::Debug for StreamEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamEncoder")
            .field("packet_bytes", &self.packet_bytes())
            .field("window_size", &self.window_size())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl StreamEncoder {
    /// Create a v1 streaming encoder with optional private worker pool (`cfg.num_threads`).
    pub fn new(cfg: &StreamConfig) -> Result<Self> {
        let raw_cfg = cfg.to_raw();
        let mut raw: *mut sys::serval_stream_encoder_t = std::ptr::null_mut();
        // SAFETY: raw_cfg and raw are valid disjoint pointers.
        let rc = unsafe { sys::serval_stream_encoder_create(&raw_cfg, &mut raw) };
        Error::from_raw(rc)?;
        let raw = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        Ok(Self {
            raw,
            _not_sync: PhantomData,
        })
    }

    /// Create a v1 streaming encoder attached to a shared [`ThreadPool`].
    pub fn with_pool(cfg: &StreamConfig, pool: &ThreadPool) -> Result<Self> {
        let raw_cfg = cfg.to_raw();
        let mut raw: *mut sys::serval_stream_encoder_t = std::ptr::null_mut();
        // SAFETY: C retains an intrusive atomic reference to `pool`.
        let rc = unsafe {
            sys::serval_stream_encoder_create_with_pool(&raw_cfg, pool.as_raw(), &mut raw)
        };
        Error::from_raw(rc)?;
        let raw = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        Ok(Self {
            raw,
            _not_sync: PhantomData,
        })
    }

    /// Transactional reset (`None` preserves existing config).
    pub fn reset(&mut self, cfg: Option<&StreamConfig>) -> Result<()> {
        let raw_cfg = cfg.copied().map(StreamConfig::to_raw);
        let ptr = raw_cfg
            .as_ref()
            .map_or(std::ptr::null(), |c| c as *const sys::serval_stream_config_t);
        // SAFETY: self.raw is valid.
        Error::from_raw(unsafe { sys::serval_stream_encoder_reset(self.raw.as_ptr(), ptr) })
    }

    /// Add source packet `seq` into the causal sliding window.
    pub fn add_source_packet(&mut self, seq: u64, data: &[u8]) -> Result<()> {
        // SAFETY: data is borrowed only for the duration of this call.
        let rc = unsafe {
            sys::serval_stream_encoder_add_source_packet(
                self.raw.as_ptr(),
                seq,
                data.as_ptr(),
                data.len(),
            )
        };
        Error::from_raw(rc)
    }

    /// Advance the active window start upon cumulative ACK.
    pub fn advance_window(&mut self, new_win_start: u64) -> Result<()> {
        // SAFETY: self.raw is valid.
        Error::from_raw(unsafe {
            sys::serval_stream_encoder_advance_window(self.raw.as_ptr(), new_win_start)
        })
    }

    /// Emit one causal repair packet into a newly allocated buffer.
    pub fn emit_repair(&mut self) -> Result<(RepairHeader, Vec<u8>)> {
        let mut out = vec![0u8; self.repair_wire_bytes()];
        let hdr = self.emit_repair_into(&mut out)?;
        Ok((hdr, out))
    }

    /// Emit one causal repair packet directly into `out`.
    pub fn emit_repair_into(&mut self, out: &mut [u8]) -> Result<RepairHeader> {
        let mut raw_hdr = sys::serval_stream_repair_header_t::default();
        // SAFETY: self.raw, out, and raw_hdr are valid disjoint memory.
        let rc = unsafe {
            sys::serval_stream_encoder_emit_repair(
                self.raw.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                &mut raw_hdr,
            )
        };
        Error::from_raw(rc)?;
        Ok(RepairHeader::from_raw(raw_hdr))
    }

    /// Emit `count` consecutive causal repair packets into separate buffers.
    pub fn emit_repair_batch(&mut self, count: u32) -> Result<(Vec<RepairHeader>, Vec<Vec<u8>>)> {
        let n = count as usize;
        let wire = self.repair_wire_bytes();
        let mut bufs: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; wire]).collect();
        let ptrs: Vec<*mut u8> = bufs.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let caps: Vec<usize> = vec![wire; n];
        let mut raw_hdrs = vec![sys::serval_stream_repair_header_t::default(); n];
        // SAFETY: All `bufs[i]` are mutually disjoint heap allocations of `wire` bytes.
        let rc = unsafe {
            sys::serval_stream_encoder_emit_repair_batch(
                self.raw.as_ptr(),
                count,
                ptrs.as_ptr(),
                caps.as_ptr(),
                raw_hdrs.as_mut_ptr(),
            )
        };
        Error::from_raw(rc)?;
        let hdrs = raw_hdrs.into_iter().map(RepairHeader::from_raw).collect();
        Ok((hdrs, bufs))
    }

    /// Emit `count` consecutive causal repair packets into a contiguous strided buffer.
    pub fn emit_repair_batch_contiguous(
        &mut self,
        count: u32,
        out_data: &mut [u8],
        row_stride: usize,
    ) -> Result<Vec<RepairHeader>> {
        let mut raw_hdrs = vec![sys::serval_stream_repair_header_t::default(); count as usize];
        // SAFETY: out_data and raw_hdrs are disjoint valid buffers.
        let rc = unsafe {
            sys::serval_stream_encoder_emit_repair_batch_contiguous(
                self.raw.as_ptr(),
                count,
                out_data.as_mut_ptr(),
                out_data.len(),
                row_stride,
                raw_hdrs.as_mut_ptr(),
            )
        };
        Error::from_raw(rc)?;
        Ok(raw_hdrs.into_iter().map(RepairHeader::from_raw).collect())
    }

    /// Configured source packet byte length.
    pub fn packet_bytes(&self) -> usize {
        unsafe { sys::serval_stream_encoder_packet_bytes(self.raw.as_ptr()) }
    }

    /// Exact wire length of emitted repair payloads.
    pub fn repair_wire_bytes(&self) -> usize {
        unsafe { sys::serval_stream_encoder_repair_wire_bytes(self.raw.as_ptr()) }
    }

    /// Configured sliding window size `W`.
    pub fn window_size(&self) -> u32 {
        unsafe { sys::serval_stream_encoder_window_size(self.raw.as_ptr()) }
    }

    /// Oldest sequence number currently inside the active window.
    pub fn window_start(&self) -> u64 {
        unsafe { sys::serval_stream_encoder_window_start(self.raw.as_ptr()) }
    }

    /// Exclusive upper sequence number bound of the active window.
    pub fn window_end_exclusive(&self) -> u64 {
        unsafe { sys::serval_stream_encoder_window_end_exclusive(self.raw.as_ptr()) }
    }

    /// Number of active source packets currently in the window.
    pub fn active_window_count(&self) -> u32 {
        unsafe { sys::serval_stream_encoder_active_window_count(self.raw.as_ptr()) }
    }

    /// Next monotonic repair sequence ordinal to be emitted.
    pub fn next_repair_seq(&self) -> u64 {
        unsafe { sys::serval_stream_encoder_next_repair_seq(self.raw.as_ptr()) }
    }

    /// Effective execution thread count.
    pub fn num_threads(&self) -> u32 {
        unsafe { sys::serval_stream_encoder_num_threads(self.raw.as_ptr()) }
    }
}

impl Drop for StreamEncoder {
    fn drop(&mut self) {
        // SAFETY: Destroys uniquely owned C encoder handle once.
        unsafe {
            let _ = sys::serval_stream_encoder_destroy(self.raw.as_ptr());
        }
    }
}

type RecoverCallbackBox = Box<dyn FnMut(u64, &[u8]) + Send + 'static>;

unsafe extern "C" fn recover_callback_trampoline(
    user_ctx: *mut c_void,
    seq: u64,
    data: *const u8,
    packet_bytes: usize,
) {
    if user_ctx.is_null() || data.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `user_ctx` points to the heap-allocated `Box<RecoverCallbackBox>` owned by
        // `StreamDecoder` for as long as the callback is registered.
        let cb = unsafe { &mut *(user_ctx as *mut RecoverCallbackBox) };
        // SAFETY: C guarantees `data` is valid for `packet_bytes` reads during the callback.
        let payload = unsafe { slice::from_raw_parts(data, packet_bytes) };
        cb(seq, payload);
    }));
}

/// Serval v1 Mode 2 zero-delay causal sliding-window decoder (`Send`, `!Sync`).
pub struct StreamDecoder {
    raw: NonNull<sys::serval_stream_decoder_t>,
    callback: Option<Box<RecoverCallbackBox>>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: serval_stream_decoder_t and the boxed Send callback are exclusively owned.
unsafe impl Send for StreamDecoder {}

impl fmt::Debug for StreamDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamDecoder")
            .field("packet_bytes", &self.packet_bytes())
            .field("window_size", &self.window_size())
            .field("recovered_count", &self.recovered_count())
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl StreamDecoder {
    /// Create a v1 streaming decoder with optional private worker pool (`cfg.num_threads`).
    pub fn new(cfg: &StreamConfig) -> Result<Self> {
        let raw_cfg = cfg.to_raw();
        let mut raw: *mut sys::serval_stream_decoder_t = std::ptr::null_mut();
        // SAFETY: Valid disjoint pointers.
        let rc = unsafe {
            sys::serval_stream_decoder_create(&raw_cfg, None, std::ptr::null_mut(), &mut raw)
        };
        Error::from_raw(rc)?;
        let raw = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        Ok(Self {
            raw,
            callback: None,
            _not_sync: PhantomData,
        })
    }

    /// Create a v1 streaming decoder attached to a shared [`ThreadPool`].
    pub fn with_pool(cfg: &StreamConfig, pool: &ThreadPool) -> Result<Self> {
        let raw_cfg = cfg.to_raw();
        let mut raw: *mut sys::serval_stream_decoder_t = std::ptr::null_mut();
        // SAFETY: C retains an intrusive atomic reference to `pool`.
        let rc = unsafe {
            sys::serval_stream_decoder_create_with_pool(
                &raw_cfg,
                None,
                std::ptr::null_mut(),
                pool.as_raw(),
                &mut raw,
            )
        };
        Error::from_raw(rc)?;
        let raw = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        Ok(Self {
            raw,
            callback: None,
            _not_sync: PhantomData,
        })
    }

    /// Register an immediate causal recovery callback (replaces any prior callback).
    pub fn set_recover_callback<F>(&mut self, cb: F) -> Result<()>
    where
        F: FnMut(u64, &[u8]) + Send + 'static,
    {
        let mut boxed: Box<RecoverCallbackBox> = Box::new(Box::new(cb));
        let ctx = (&mut *boxed as *mut RecoverCallbackBox).cast::<c_void>();
        // SAFETY: `boxed` stays pinned on the heap in `self.callback` until cleared or dropped.
        let rc = unsafe {
            sys::serval_stream_decoder_set_recover_callback(
                self.raw.as_ptr(),
                Some(recover_callback_trampoline),
                ctx,
            )
        };
        Error::from_raw(rc)?;
        self.callback = Some(boxed);
        Ok(())
    }

    /// Clear any registered recovery callback.
    pub fn clear_recover_callback(&mut self) -> Result<()> {
        // SAFETY: Clears C callback pointer before dropping `self.callback`.
        let rc = unsafe {
            sys::serval_stream_decoder_set_recover_callback(
                self.raw.as_ptr(),
                None,
                std::ptr::null_mut(),
            )
        };
        Error::from_raw(rc)?;
        self.callback = None;
        Ok(())
    }

    /// Transactional reset (`None` preserves existing config; clears any registered callback).
    pub fn reset(&mut self, cfg: Option<&StreamConfig>) -> Result<()> {
        let raw_cfg = cfg.copied().map(StreamConfig::to_raw);
        let ptr = raw_cfg
            .as_ref()
            .map_or(std::ptr::null(), |c| c as *const sys::serval_stream_config_t);
        // SAFETY: self.raw is valid; clears C callback atomically on OK before dropping Rust box.
        let rc = unsafe {
            sys::serval_stream_decoder_reset(self.raw.as_ptr(), ptr, None, std::ptr::null_mut())
        };
        Error::from_raw(rc)?;
        self.callback = None;
        Ok(())
    }

    /// Enable or disable strict algebraic wire-consistency verification.
    pub fn set_verify_wire_consistency(&mut self, enable: bool) -> Result<()> {
        // SAFETY: self.raw is valid.
        Error::from_raw(unsafe {
            sys::serval_stream_decoder_set_verify_wire_consistency(
                self.raw.as_ptr(),
                u8::from(enable),
            )
        })
    }

    /// Return whether strict algebraic wire-consistency verification is enabled.
    pub fn verify_wire_consistency(&self) -> bool {
        // SAFETY: self.raw is valid.
        unsafe { sys::serval_stream_decoder_get_verify_wire_consistency(self.raw.as_ptr()) != 0 }
    }

    /// Ingest a received source packet.
    pub fn add_source_packet(&mut self, seq: u64, data: &[u8]) -> Result<()> {
        // SAFETY: data is borrowed only for the duration of this call.
        Error::from_raw(unsafe {
            sys::serval_stream_decoder_add_source_packet(
                self.raw.as_ptr(),
                seq,
                data.as_ptr(),
                data.len(),
            )
        })
    }

    /// Ingest a single received repair packet.
    pub fn add_repair_packet(&mut self, hdr: &RepairHeader, repair_data: &[u8]) -> Result<()> {
        let raw_hdr = hdr.to_raw();
        // SAFETY: raw_hdr and repair_data are borrowed only for this call.
        Error::from_raw(unsafe {
            sys::serval_stream_decoder_add_repair_packet(
                self.raw.as_ptr(),
                &raw_hdr,
                repair_data.as_ptr(),
                repair_data.len(),
            )
        })
    }

    /// Ingest a batch of repair packets from separate slices.
    pub fn add_repair_batch(&mut self, hdrs: &[RepairHeader], repairs: &[&[u8]]) -> Result<()> {
        if hdrs.len() != repairs.len() {
            return Err(Error::InvalidArgument);
        }
        let count = u32::try_from(hdrs.len()).map_err(|_| Error::InvalidSize)?;
        let raw_hdrs: Vec<sys::serval_stream_repair_header_t> =
            hdrs.iter().copied().map(RepairHeader::to_raw).collect();
        let ptrs: Vec<*const u8> = repairs.iter().map(|s| s.as_ptr()).collect();
        let lens: Vec<usize> = repairs.iter().map(|s| s.len()).collect();
        // SAFETY: All slices stay live across the synchronous C call.
        Error::from_raw(unsafe {
            sys::serval_stream_decoder_add_repair_batch(
                self.raw.as_ptr(),
                raw_hdrs.as_ptr(),
                ptrs.as_ptr(),
                lens.as_ptr(),
                count,
            )
        })
    }

    /// Ingest a contiguous strided batch of repair packets.
    pub fn add_repair_batch_contiguous(
        &mut self,
        hdrs: &[RepairHeader],
        repairs_data: &[u8],
        row_stride: usize,
    ) -> Result<()> {
        let count = u32::try_from(hdrs.len()).map_err(|_| Error::InvalidSize)?;
        let raw_hdrs: Vec<sys::serval_stream_repair_header_t> =
            hdrs.iter().copied().map(RepairHeader::to_raw).collect();
        // SAFETY: raw_hdrs and repairs_data stay live across the call.
        Error::from_raw(unsafe {
            sys::serval_stream_decoder_add_repair_batch_contiguous(
                self.raw.as_ptr(),
                raw_hdrs.as_ptr(),
                repairs_data.as_ptr(),
                repairs_data.len(),
                row_stride,
                count,
            )
        })
    }

    /// Ingest a source packet, returning positive informational codes via [`IngestOutcome`].
    pub fn try_add_source_packet(&mut self, seq: u64, data: &[u8]) -> Result<IngestOutcome> {
        // SAFETY: data is borrowed only for the duration of this call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_decoder_add_source_packet(
                self.raw.as_ptr(),
                seq,
                data.as_ptr(),
                data.len(),
            )
        })
    }

    /// Ingest a single repair packet, returning positive informational codes via [`IngestOutcome`].
    pub fn try_add_repair_packet(
        &mut self,
        hdr: &RepairHeader,
        repair_data: &[u8],
    ) -> Result<IngestOutcome> {
        let raw_hdr = hdr.to_raw();
        // SAFETY: raw_hdr and repair_data are borrowed only for this call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_decoder_add_repair_packet(
                self.raw.as_ptr(),
                &raw_hdr,
                repair_data.as_ptr(),
                repair_data.len(),
            )
        })
    }

    /// Ingest a repair batch, returning positive informational codes via [`IngestOutcome`].
    pub fn try_add_repair_batch(
        &mut self,
        hdrs: &[RepairHeader],
        repairs: &[&[u8]],
    ) -> Result<IngestOutcome> {
        if hdrs.len() != repairs.len() {
            return Err(Error::InvalidArgument);
        }
        let count = u32::try_from(hdrs.len()).map_err(|_| Error::InvalidSize)?;
        let raw_hdrs: Vec<sys::serval_stream_repair_header_t> =
            hdrs.iter().copied().map(RepairHeader::to_raw).collect();
        let ptrs: Vec<*const u8> = repairs.iter().map(|s| s.as_ptr()).collect();
        let lens: Vec<usize> = repairs.iter().map(|s| s.len()).collect();
        // SAFETY: All slices stay live across the synchronous C call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_decoder_add_repair_batch(
                self.raw.as_ptr(),
                raw_hdrs.as_ptr(),
                ptrs.as_ptr(),
                lens.as_ptr(),
                count,
            )
        })
    }

    /// Ingest a contiguous repair batch, returning positive informational codes via [`IngestOutcome`].
    pub fn try_add_repair_batch_contiguous(
        &mut self,
        hdrs: &[RepairHeader],
        repairs_data: &[u8],
        row_stride: usize,
    ) -> Result<IngestOutcome> {
        let count = u32::try_from(hdrs.len()).map_err(|_| Error::InvalidSize)?;
        let raw_hdrs: Vec<sys::serval_stream_repair_header_t> =
            hdrs.iter().copied().map(RepairHeader::to_raw).collect();
        // SAFETY: raw_hdrs and repairs_data stay live across the call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_decoder_add_repair_batch_contiguous(
                self.raw.as_ptr(),
                raw_hdrs.as_ptr(),
                repairs_data.as_ptr(),
                repairs_data.len(),
                row_stride,
                count,
            )
        })
    }

    /// Upper-bound count of recovered packets currently waiting in the pull FIFO.
    pub fn recovered_count(&self) -> usize {
        unsafe { sys::serval_stream_decoder_recovered_count(self.raw.as_ptr()) }
    }

    /// Pop the next recovered source packet into a newly allocated `Vec<u8>`.
    pub fn pop_recovered(&mut self) -> Result<Option<(u64, Vec<u8>)>> {
        let mut out = vec![0u8; self.packet_bytes()];
        match self.pop_recovered_into(&mut out)? {
            Some((seq, n)) => {
                out.truncate(n);
                Ok(Some((seq, out)))
            }
            None => Ok(None),
        }
    }

    /// Pop the next recovered source packet into `out`, returning `Ok(None)` if empty.
    pub fn pop_recovered_into(&mut self, out: &mut [u8]) -> Result<Option<(u64, usize)>> {
        let mut seq = 0u64;
        let mut written = 0usize;
        // SAFETY: seq, out, and written are valid disjoint buffers.
        let rc = unsafe {
            sys::serval_stream_decoder_pop_recovered(
                self.raw.as_ptr(),
                &mut seq,
                out.as_mut_ptr(),
                out.len(),
                &mut written,
            )
        };
        match rc {
            sys::SERVAL_STATUS_OK => Ok(Some((seq, written))),
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Ok(None),
            other => Err(Error::from_raw(other).unwrap_err()),
        }
    }

    /// Check whether source packet `seq` is currently retained in decoder history.
    pub fn has_source_packet(&self, seq: u64) -> bool {
        unsafe { sys::serval_stream_decoder_has_source_packet(self.raw.as_ptr(), seq) != 0 }
    }

    /// Copy retained source packet `seq` into a newly allocated `Vec<u8>`.
    pub fn copy_source_packet(&self, seq: u64) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.packet_bytes()];
        let n = self.copy_source_packet_into(seq, &mut out)?;
        out.truncate(n);
        Ok(out)
    }

    /// Copy retained source packet `seq` directly into `out`.
    pub fn copy_source_packet_into(&self, seq: u64, out: &mut [u8]) -> Result<usize> {
        let mut written = 0usize;
        // SAFETY: out and written are disjoint valid buffers.
        let rc = unsafe {
            sys::serval_stream_decoder_copy_source_packet(
                self.raw.as_ptr(),
                seq,
                out.as_mut_ptr(),
                out.len(),
                &mut written,
            )
        };
        Error::from_raw(rc)?;
        Ok(written)
    }

    /// Configured source packet byte length.
    pub fn packet_bytes(&self) -> usize {
        unsafe { sys::serval_stream_decoder_packet_bytes(self.raw.as_ptr()) }
    }

    /// Expected repair wire payload byte length.
    pub fn repair_wire_bytes(&self) -> usize {
        unsafe { sys::serval_stream_decoder_repair_wire_bytes(self.raw.as_ptr()) }
    }

    /// Configured sliding window size `W`.
    pub fn window_size(&self) -> u32 {
        unsafe { sys::serval_stream_decoder_window_size(self.raw.as_ptr()) }
    }

    /// Current number of active unresolved repair equations.
    pub fn active_equation_count(&self) -> u32 {
        unsafe { sys::serval_stream_decoder_active_equation_count(self.raw.as_ptr()) }
    }

    /// Current number of unresolved missing source packets.
    pub fn unresolved_erasure_count(&self) -> u32 {
        unsafe { sys::serval_stream_decoder_unresolved_erasure_count(self.raw.as_ptr()) }
    }

    /// Retrieve decoder diagnostic counters.
    pub fn stats(&self) -> Result<StreamDecoderStats> {
        let mut st = sys::serval_stream_decoder_stats_t::default();
        // SAFETY: st is valid writable storage.
        let rc = unsafe { sys::serval_stream_decoder_stats(self.raw.as_ptr(), &mut st) };
        Error::from_raw(rc)?;
        Ok(st)
    }

    /// Effective execution thread count.
    pub fn num_threads(&self) -> u32 {
        unsafe { sys::serval_stream_decoder_num_threads(self.raw.as_ptr()) }
    }
}

impl Drop for StreamDecoder {
    fn drop(&mut self) {
        // SAFETY: Destroy C decoder handle BEFORE dropping `self.callback`.
        unsafe {
            let _ = sys::serval_stream_decoder_destroy(self.raw.as_ptr());
        }
    }
}
