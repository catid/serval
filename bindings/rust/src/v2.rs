//! Safe Rust API for Serval v2 streaming FEC (`R4`, `R4_D5`, `R6_ORTHO`, `M2-DEC`, `T32`).

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::cell::Cell;
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::{cstr_static, sys, Error, IngestOutcome, Isa, Result};

const WORKSPACE_ALIGNMENT: usize = 64;

/// Serval wire profile identifier (`serval_wire_profile_t`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum WireProfile {
    /// Permanent v1 streaming profile (`0`).
    V1,
    /// Serval v2 linear-window streaming (`R4` / `R4_D5` / `R6_ORTHO` over `M2-DEC`).
    V2StreamR4,
    /// Serval v2 67-byte tiny burst streaming (`T32`, variable payloads `0..=64 B`).
    V2StreamT32,
    /// Experimental `T64` profile (requires compile-time `SERVAL_ENABLE_EXPERIMENTAL_V2`).
    V2StreamT64,
}

impl WireProfile {
    pub(crate) fn to_raw(self) -> sys::serval_wire_profile_t {
        match self {
            Self::V1 => sys::SERVAL_WIRE_V1,
            Self::V2StreamR4 => sys::SERVAL_WIRE_V2_STREAM_R4,
            Self::V2StreamT32 => sys::SERVAL_WIRE_V2_STREAM_T32,
            Self::V2StreamT64 => sys::SERVAL_WIRE_V2_STREAM_T64,
        }
    }

    /// Canonical wire profile name from `serval_wire_profile_name`.
    pub fn name(self) -> &'static str {
        // SAFETY: Returns static ASCII literal.
        cstr_static(unsafe { sys::serval_wire_profile_name(self.to_raw()) }, "unknown")
    }
}

/// Serval v2 coding law selector (`serval_v2_coding_law_t`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum V2CodingLaw {
    /// Default coding law (`R4 D=3` for `V2StreamR4`; `W=64` for `V2StreamT32`).
    #[default]
    Default,
    /// `D=5` 9-slot sender queue on `V2StreamR4`.
    R4D5,
    /// `R6` 6-moment witness law on `V2StreamR4`.
    R6Ortho,
}

impl V2CodingLaw {
    fn to_raw(self) -> sys::serval_v2_coding_law_t {
        match self {
            Self::Default => sys::SERVAL_V2_LAW_DEFAULT,
            Self::R4D5 => sys::SERVAL_V2_LAW_R4_D5,
            Self::R6Ortho => sys::SERVAL_V2_LAW_R6_ORTHO,
        }
    }
}

/// Bitflag mask for [`V2Options::flags`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct V2Flags(pub u32);

impl V2Flags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// Use lazy full-scan repair evaluator on encoder.
    pub const LAZY_FULL_SCAN: Self = Self(sys::SERVAL_V2_FLAG_LAZY_FULL_SCAN);
    /// Use SHAKE128 reference PRF instead of default split-key SipHash-2-4.
    pub const REF_SHAKE128: Self = Self(sys::SERVAL_V2_FLAG_REF_SHAKE128);
    /// Opt-in `M2-DEC` lazy reorder-horizon repair staging (`+0 B` workspace).
    pub const M2_LAZY_HORIZON: Self = Self(sys::SERVAL_V2_FLAG_M2_LAZY_HORIZON);

    /// Combine two flag masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Test whether all bits in `other` are set.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Unified 160-byte Serval v2 options record (`serval_v2_options_t`).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct V2Options {
    raw: sys::serval_v2_options_t,
}

impl V2Options {
    /// Populate profile-specific validated defaults via `serval_stream_v2_config_default`.
    pub fn default_for(profile: WireProfile) -> Result<Self> {
        let mut raw = sys::serval_v2_options_t::default();
        // SAFETY: raw is valid writable storage.
        let rc = unsafe { sys::serval_stream_v2_config_default(&mut raw, profile.to_raw()) };
        Error::from_raw(rc)?;
        Ok(Self { raw })
    }

    /// Set sliding window length `W`.
    pub fn with_window(mut self, w: u32) -> Self {
        self.raw.w = w;
        self
    }

    /// Set payload size in bytes (`packet_bytes`).
    pub fn with_packet_bytes(mut self, packet_bytes: u32) -> Self {
        self.raw.packet_bytes = packet_bytes;
        self
    }

    /// Set coding law (`Default`, `R4D5`, or `R6Ortho`).
    pub fn with_coding_law(mut self, law: V2CodingLaw) -> Self {
        self.raw.coding_law = law.to_raw();
        self
    }

    /// Set v2 option flags (`V2Flags`).
    pub fn with_flags(mut self, flags: V2Flags) -> Self {
        self.raw.flags = flags.0;
        self
    }

    /// Set decoder active pivot capacity `u_cap`.
    pub fn with_u_cap(mut self, u_cap: u32) -> Self {
        self.raw.u_cap = u_cap;
        self
    }

    /// Set decoder active variable capacity `v_max`.
    pub fn with_v_max(mut self, v_max: u32) -> Self {
        self.raw.v_max = v_max;
        self
    }

    /// Set decoder reorder horizon capacity.
    pub fn with_reorder_capacity(mut self, reorder_capacity: u32) -> Self {
        self.raw.reorder_capacity = reorder_capacity;
        self
    }

    /// Set decoder pending repair staging capacity.
    pub fn with_pending_capacity(mut self, pending_capacity: u32) -> Self {
        self.raw.pending_capacity = pending_capacity;
        self
    }

    /// Override runtime ISA (`None` restores `SERVAL_V2_ISA_AUTO`).
    pub fn with_isa(mut self, isa: Option<Isa>) -> Self {
        self.raw.isa = isa.map_or(sys::SERVAL_V2_ISA_AUTO, Isa::to_raw);
        self
    }

    /// Set initial session epoch.
    pub fn with_session_epoch(mut self, session_epoch: u64) -> Self {
        self.raw.session_epoch = session_epoch;
        self
    }

    /// Set 32-byte coding seed.
    pub fn with_code_seed(mut self, code_seed: [u8; 32]) -> Self {
        self.raw.code_seed = code_seed;
        self
    }

    /// Configured payload size in bytes.
    pub fn packet_bytes(&self) -> u32 {
        self.raw.packet_bytes
    }

    /// Configured window length `W`.
    pub fn window(&self) -> u32 {
        self.raw.w
    }

    /// Raw underlying C options struct.
    pub fn as_raw(&self) -> &sys::serval_v2_options_t {
        &self.raw
    }
}

struct AlignedWorkspace {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: Exclusively owns its heap allocation.
unsafe impl Send for AlignedWorkspace {}

impl AlignedWorkspace {
    fn new(bytes: usize) -> Result<Self> {
        let size = bytes.max(WORKSPACE_ALIGNMENT);
        let layout = Layout::from_size_align(size, WORKSPACE_ALIGNMENT)
            .map_err(|_| Error::InvalidSize)?;
        // SAFETY: layout is non-zero with 64-byte power-of-two alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Ok(Self { ptr, layout })
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr().cast::<c_void>()
    }
}

impl Drop for AlignedWorkspace {
    fn drop(&mut self) {
        // SAFETY: ptr was allocated with self.layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Serval v2 streaming encoder (`R4`, `R4_D5`, `R6_ORTHO`, `T32`; `Send`, `!Sync`).
pub struct StreamV2Encoder {
    raw: NonNull<sys::serval_stream_v2_encoder_t>,
    opts: V2Options,
    // Destroyed AFTER `serval_stream_v2_encoder_destroy` in `Drop`.
    _workspace: AlignedWorkspace,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: Exclusively owns its workspace and handle state.
unsafe impl Send for StreamV2Encoder {}

impl fmt::Debug for StreamV2Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamV2Encoder")
            .field("profile", &self.opts.raw.profile)
            .field("w", &self.opts.raw.w)
            .field("packet_bytes", &self.opts.raw.packet_bytes)
            .finish()
    }
}

impl StreamV2Encoder {
    /// Query required 64-byte-aligned workspace size in bytes.
    pub fn workspace_bytes(opts: &V2Options) -> Result<usize> {
        let mut bytes = 0usize;
        // SAFETY: opts and bytes are valid disjoint pointers.
        let rc = unsafe { sys::serval_stream_v2_encoder_workspace_bytes(opts.as_raw(), &mut bytes) };
        Error::from_raw(rc)?;
        Ok(bytes)
    }

    /// Create a Serval v2 streaming encoder backed by an owned 64B-aligned workspace.
    pub fn new(opts: &V2Options) -> Result<Self> {
        let ws_bytes = Self::workspace_bytes(opts)?;
        let mut workspace = AlignedWorkspace::new(ws_bytes)?;
        let mut raw: *mut sys::serval_stream_v2_encoder_t = std::ptr::null_mut();
        // SAFETY: workspace is 64B-aligned and sized to ws_bytes; C borrows it until destroy().
        let rc = unsafe {
            sys::serval_stream_v2_encoder_create(
                opts.as_raw(),
                workspace.as_mut_ptr(),
                ws_bytes,
                &mut raw,
            )
        };
        Error::from_raw(rc)?;
        let raw = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        Ok(Self {
            raw,
            opts: *opts,
            _workspace: workspace,
            _not_sync: PhantomData,
        })
    }

    /// Options used to configure this encoder.
    pub fn options(&self) -> V2Options {
        self.opts
    }

    /// Reset the encoder stream with a new `session_epoch`.
    pub fn reset(&mut self, session_epoch: u64) -> Result<()> {
        // SAFETY: self.raw is valid.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_encoder_reset(self.raw.as_ptr(), session_epoch)
        })
    }

    /// Add contiguous 0-based source packet `seq` (`0, 1, 2, ...`).
    pub fn add_source(&mut self, seq: u64, data: &[u8]) -> Result<()> {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        // SAFETY: data is borrowed only for this synchronous call.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_encoder_add_source(self.raw.as_ptr(), seq, ptr, data.len())
        })
    }

    /// Emit a v2 repair wire packet for `repair_ord` into a newly allocated `Vec<u8>`.
    pub fn emit_repair(&mut self, repair_ord: u64) -> Result<Vec<u8>> {
        let extra = if self.opts.raw.profile == sys::SERVAL_WIRE_V2_STREAM_T32 {
            3usize
        } else {
            0usize
        };
        let cap = (self.opts.raw.packet_bytes as usize)
            .checked_add(extra)
            .ok_or(Error::InvalidSize)?;
        let mut out = vec![0u8; cap];
        let n = self.emit_repair_into(repair_ord, &mut out)?;
        out.truncate(n);
        Ok(out)
    }

    /// Emit a v2 repair wire packet directly into `out`, returning bytes written.
    pub fn emit_repair_into(&mut self, repair_ord: u64, out: &mut [u8]) -> Result<usize> {
        let mut written = 0usize;
        // SAFETY: out and written are disjoint valid writable storage.
        let rc = unsafe {
            sys::serval_stream_v2_encoder_emit_repair(
                self.raw.as_ptr(),
                repair_ord,
                out.as_mut_ptr(),
                out.len(),
                &mut written,
            )
        };
        Error::from_raw(rc)?;
        Ok(written)
    }
}

impl Drop for StreamV2Encoder {
    fn drop(&mut self) {
        // SAFETY: Release C borrow of `_workspace` BEFORE `_workspace` is deallocated.
        unsafe {
            sys::serval_stream_v2_encoder_destroy(self.raw.as_ptr());
        }
    }
}

/// Serval v2 streaming decoder (`M2-DEC` for `R4`/`R6` and `T32`; `Send`, `!Sync`).
pub struct StreamV2Decoder {
    raw: NonNull<sys::serval_stream_v2_decoder_t>,
    opts: V2Options,
    // Destroyed AFTER `serval_stream_v2_decoder_destroy` in `Drop`.
    _workspace: AlignedWorkspace,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: Exclusively owns its workspace and handle state.
unsafe impl Send for StreamV2Decoder {}

impl fmt::Debug for StreamV2Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamV2Decoder")
            .field("profile", &self.opts.raw.profile)
            .field("w", &self.opts.raw.w)
            .field("packet_bytes", &self.opts.raw.packet_bytes)
            .finish()
    }
}

impl StreamV2Decoder {
    /// Query required 64-byte-aligned workspace size in bytes.
    pub fn workspace_bytes(opts: &V2Options) -> Result<usize> {
        let mut bytes = 0usize;
        // SAFETY: opts and bytes are valid disjoint pointers.
        let rc = unsafe { sys::serval_stream_v2_decoder_workspace_bytes(opts.as_raw(), &mut bytes) };
        Error::from_raw(rc)?;
        Ok(bytes)
    }

    /// Create a Serval v2 streaming decoder backed by an owned 64B-aligned workspace.
    pub fn new(opts: &V2Options) -> Result<Self> {
        let ws_bytes = Self::workspace_bytes(opts)?;
        let mut workspace = AlignedWorkspace::new(ws_bytes)?;
        let mut raw: *mut sys::serval_stream_v2_decoder_t = std::ptr::null_mut();
        // SAFETY: workspace is 64B-aligned and sized to ws_bytes; C borrows it until destroy().
        let rc = unsafe {
            sys::serval_stream_v2_decoder_create(
                opts.as_raw(),
                workspace.as_mut_ptr(),
                ws_bytes,
                &mut raw,
            )
        };
        Error::from_raw(rc)?;
        let raw = NonNull::new(raw).ok_or(Error::OutOfMemory)?;
        Ok(Self {
            raw,
            opts: *opts,
            _workspace: workspace,
            _not_sync: PhantomData,
        })
    }

    /// Options used to configure this decoder.
    pub fn options(&self) -> V2Options {
        self.opts
    }

    /// Reset the decoder stream with a new `session_epoch`.
    pub fn reset(&mut self, session_epoch: u64) -> Result<()> {
        // SAFETY: self.raw is valid.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_decoder_reset(self.raw.as_ptr(), session_epoch)
        })
    }

    /// Ingest a received source packet `seq`.
    pub fn add_source(&mut self, seq: u64, data: &[u8]) -> Result<()> {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        // SAFETY: data is borrowed only for this synchronous call.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_decoder_add_source(self.raw.as_ptr(), seq, ptr, data.len())
        })
    }

    /// Ingest a received v2 repair packet emitted at `newest_seq` with ordinal `repair_ord`.
    pub fn add_repair(&mut self, repair_ord: u64, newest_seq: u64, wire: &[u8]) -> Result<()> {
        // SAFETY: wire is borrowed only for this synchronous call.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_decoder_add_repair(
                self.raw.as_ptr(),
                repair_ord,
                newest_seq,
                wire.as_ptr(),
                wire.len(),
            )
        })
    }

    /// Ingest a received source packet `seq`, mapping positive informational codes to [`IngestOutcome`].
    pub fn try_add_source(&mut self, seq: u64, data: &[u8]) -> Result<IngestOutcome> {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        // SAFETY: data is borrowed only for this synchronous call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_v2_decoder_add_source(self.raw.as_ptr(), seq, ptr, data.len())
        })
    }

    /// Ingest a received v2 repair packet, mapping positive informational statuses
    /// (`NeedMorePackets`, `DependentRepair`, `NeedDrain`) to `Ok(IngestOutcome)` without raising `Err`.
    pub fn try_add_repair(
        &mut self,
        repair_ord: u64,
        newest_seq: u64,
        wire: &[u8],
    ) -> Result<IngestOutcome> {
        // SAFETY: wire is borrowed only for this synchronous call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_v2_decoder_add_repair(
                self.raw.as_ptr(),
                repair_ord,
                newest_seq,
                wire.as_ptr(),
                wire.len(),
            )
        })
    }

    /// Pop the next recovered source packet into a newly allocated `Vec<u8>`.
    pub fn pop_recovered(&mut self) -> Result<Option<(u64, Vec<u8>)>> {
        let mut out = vec![0u8; self.opts.raw.packet_bytes as usize];
        match self.pop_recovered_into(&mut out)? {
            Some((seq, n)) => {
                out.truncate(n);
                Ok(Some((seq, out)))
            }
            None => Ok(None),
        }
    }

    /// Pop the next recovered source packet directly into `out`, returning `Ok(None)` when empty.
    pub fn pop_recovered_into(&mut self, out: &mut [u8]) -> Result<Option<(u64, usize)>> {
        let mut seq = 0u64;
        let mut written = 0usize;
        // SAFETY: seq, out, and written are valid disjoint storage.
        let rc = unsafe {
            sys::serval_stream_v2_decoder_pop_recovered(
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

    /// Drain all currently recovered packets from the decoder queue.
    pub fn drain_recovered(&mut self) -> Result<Vec<(u64, Vec<u8>)>> {
        let mut out = Vec::new();
        while let Some(item) = self.pop_recovered()? {
            out.push(item);
        }
        Ok(out)
    }
}

impl Drop for StreamV2Decoder {
    fn drop(&mut self) {
        // SAFETY: Release C borrow of `_workspace` BEFORE `_workspace` is deallocated.
        unsafe {
            sys::serval_stream_v2_decoder_destroy(self.raw.as_ptr());
        }
    }
}
