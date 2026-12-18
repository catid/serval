//! Safe Rust API for Serval v2 streaming FEC (`R4`, `R4_D5`, `R6_ORTHO`, `M2-DEC`, `T32`, `STREAM_UEP`).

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
    /// Serval v2 Unequal Error Protection & variable-length streaming (`STREAM_UEP`).
    V2StreamUep,
}

impl WireProfile {
    pub(crate) fn to_raw(self) -> sys::serval_wire_profile_t {
        match self {
            Self::V1 => sys::SERVAL_WIRE_V1,
            Self::V2StreamR4 => sys::SERVAL_WIRE_V2_STREAM_R4,
            Self::V2StreamT32 => sys::SERVAL_WIRE_V2_STREAM_T32,
            Self::V2StreamT64 => sys::SERVAL_WIRE_V2_STREAM_T64,
            Self::V2StreamUep => sys::SERVAL_WIRE_V2_STREAM_UEP,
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
    /// 2-tier causal `GF(2^32)` shifted-Cauchy UEP on `V2StreamUep`.
    Uep2TierEgs,
    /// 3-tier causal `GF(2^32)` shifted-Cauchy UEP on `V2StreamUep`.
    Uep3TierEgs,
    /// `GF(2^8)` (`0x11D`) Row0-XOR NormCauchy + 2-stage H-first Schur UEP on `V2StreamUep`.
    UepGf8NormCauchy,
    /// `GF(2^16)` 2-plane Cauchy UEP on `V2StreamUep`.
    UepGf16Cauchy,
    /// `GF(2^8)` (`0x11D`) Jeff Reid self-reciprocal RS cohort UEP on `V2StreamUep`.
    UepGf8SrCohort,
}

impl V2CodingLaw {
    fn to_raw(self) -> sys::serval_v2_coding_law_t {
        match self {
            Self::Default => sys::SERVAL_V2_LAW_DEFAULT,
            Self::R4D5 => sys::SERVAL_V2_LAW_R4_D5,
            Self::R6Ortho => sys::SERVAL_V2_LAW_R6_ORTHO,
            Self::Uep2TierEgs => sys::SERVAL_V2_LAW_UEP_2TIER_EGS,
            Self::Uep3TierEgs => sys::SERVAL_V2_LAW_UEP_3TIER_EGS,
            Self::UepGf8NormCauchy => sys::SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
            Self::UepGf16Cauchy => sys::SERVAL_V2_LAW_UEP_GF16_CAUCHY,
            Self::UepGf8SrCohort => sys::SERVAL_V2_LAW_UEP_GF8_SR_COHORT,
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
    /// Caller prepends 1-byte priority tier `[0..2]` to source payloads on `V2StreamUep`.
    pub const UEP_PREFIX_TIER: Self = Self(sys::SERVAL_V2_FLAG_UEP_PREFIX_TIER);
    /// Verify all-known repair equations on `V2StreamUep` decoder.
    pub const UEP_STRICT_KNOWN_CHECK: Self = Self(sys::SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK);
    /// Pass priority tier via zero-copy [`StreamUepEncoder`] / [`StreamUepDecoder`].
    pub const UEP_SEPARATE_TIER: Self = Self(sys::SERVAL_V2_FLAG_UEP_SEPARATE_TIER);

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

    /// Populate validated `STREAM_UEP` defaults (`UEP_SEPARATE_TIER`) for `coding_law`.
    pub fn default_uep(coding_law: V2CodingLaw) -> Result<Self> {
        let mut raw = sys::serval_v2_options_t::default();
        // SAFETY: raw is valid writable storage.
        let rc = unsafe { sys::serval_stream_v2_uep_config_default(&mut raw, coding_law.to_raw()) };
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

    /// Set v2 option flags (`V2Flags`), replacing existing flags.
    pub fn with_flags(mut self, flags: V2Flags) -> Self {
        self.raw.flags = flags.0;
        self
    }

    /// Add v2 option flags (`V2Flags`) without clearing existing flags (such as `UEP_SEPARATE_TIER`).
    pub fn with_flags_added(mut self, flags: V2Flags) -> Self {
        self.raw.flags |= flags.0;
        self
    }

    /// Configured option flags.
    pub fn flags(&self) -> V2Flags {
        V2Flags(self.raw.flags)
    }

    /// Set raw `attempt` selector (for `UepGf8SrCohort`, `6` selects `SR6` and `0`/`4` selects `SR4`).
    pub fn with_attempt(mut self, attempt: u32) -> Self {
        self.raw.attempt = attempt;
        self
    }

    /// Select validated Jeff Reid self-reciprocal cohort degree (`4` for `SR4`, `6` for `SR6`).
    pub fn with_uep_sr_degree(mut self, degree: u32) -> Result<Self> {
        if self.raw.coding_law != sys::SERVAL_V2_LAW_UEP_GF8_SR_COHORT || !matches!(degree, 4 | 6) {
            return Err(Error::InvalidArgument);
        }
        self.raw.attempt = degree;
        Ok(self)
    }

    /// Configured `attempt` selector.
    pub fn attempt(&self) -> u32 {
        self.raw.attempt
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
        let cap = if self.opts.raw.profile == sys::SERVAL_WIRE_V2_STREAM_UEP {
            uep_repair_max_wire_bytes(&self.opts)?
        } else {
            let extra = if self.opts.raw.profile == sys::SERVAL_WIRE_V2_STREAM_T32 {
                3usize
            } else {
                0usize
            };
            (self.opts.raw.packet_bytes as usize)
                .checked_add(extra)
                .ok_or(Error::InvalidSize)?
        };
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

/// Source packet priority tier for `STREAM_UEP` (`0 = High`, `1 = Mid`, `2 = Low`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum UepTier {
    /// Highest priority (IDR / keyframes / `L0` base temporal layer / critical headers).
    High,
    /// Medium priority (`L1` temporal layer / P-frames).
    Mid,
    /// Lowest priority (`L2` discardable enhancement layer / non-ref B-frames).
    Low,
}

impl UepTier {
    fn to_raw(self) -> sys::serval_uep_tier_t {
        match self {
            Self::High => sys::SERVAL_UEP_TIER_HIGH,
            Self::Mid => sys::SERVAL_UEP_TIER_MID,
            Self::Low => sys::SERVAL_UEP_TIER_LOW,
        }
    }

    fn from_raw(raw: sys::serval_uep_tier_t) -> Result<Self> {
        match raw {
            sys::SERVAL_UEP_TIER_HIGH => Ok(Self::High),
            sys::SERVAL_UEP_TIER_MID => Ok(Self::Mid),
            sys::SERVAL_UEP_TIER_LOW => Ok(Self::Low),
            _ => Err(Error::InternalError),
        }
    }
}

/// Repair scope & priority directive for `STREAM_UEP`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum UepDirective {
    /// Coding-law default tier schedule.
    #[default]
    Default,
    /// Protect `High` (tier 0) packets only.
    HighOnly,
    /// Protect `High` + `Mid` (tiers 0..=1) packets.
    HighMid,
    /// Protect `High` + `Mid` + `Low` (tiers 0..=2) full window.
    Full,
    /// Scoped single latest contiguous `High` run.
    LatestHighRun,
    /// Scoped `High` within `custom_span` and `qwire_cap`.
    ScopedHigh {
        /// Active trailing window span (`1..=W`).
        custom_span: u8,
        /// Optional wire-symbol cap (`0` = uncapped).
        qwire_cap: u16,
    },
    /// Scoped `High` + `Mid` within `custom_span` and `qwire_cap`.
    ScopedHighMid {
        /// Active trailing window span (`1..=W`).
        custom_span: u8,
        /// Optional wire-symbol cap (`0` = uncapped).
        qwire_cap: u16,
    },
    /// Scoped `Full` within `custom_span` and `qwire_cap`.
    ScopedFull {
        /// Active trailing window span (`1..=W`).
        custom_span: u8,
        /// Optional wire-symbol cap (`0` = uncapped).
        qwire_cap: u16,
    },
}

impl UepDirective {
    fn unpack(self) -> (sys::serval_uep_directive_t, u8, u16) {
        match self {
            Self::Default => (sys::SERVAL_UEP_DIRECTIVE_DEFAULT, 0, 0),
            Self::HighOnly => (sys::SERVAL_UEP_DIRECTIVE_HIGH_ONLY, 0, 0),
            Self::HighMid => (sys::SERVAL_UEP_DIRECTIVE_HIGH_MID, 0, 0),
            Self::Full => (sys::SERVAL_UEP_DIRECTIVE_FULL, 0, 0),
            Self::LatestHighRun => (sys::SERVAL_UEP_DIRECTIVE_LATEST_HIGH_RUN, 0, 0),
            Self::ScopedHigh { custom_span, qwire_cap } => {
                (sys::SERVAL_UEP_DIRECTIVE_SCOPED_HIGH, custom_span, qwire_cap)
            }
            Self::ScopedHighMid { custom_span, qwire_cap } => {
                (sys::SERVAL_UEP_DIRECTIVE_SCOPED_HIGH_MID, custom_span, qwire_cap)
            }
            Self::ScopedFull { custom_span, qwire_cap } => {
                (sys::SERVAL_UEP_DIRECTIVE_SCOPED_FULL, custom_span, qwire_cap)
            }
        }
    }
}

/// Telemetry counters returned by [`StreamUepDecoder::stats`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct UepDecoderStats {
    /// Repairs skipped immediately because all referenced source packets were already known.
    pub early_out_zero_unknown: u64,
    /// Repairs found linearly dependent on existing tableau pivots.
    pub dependent_repairs: u64,
    /// Equations rejected due to inconsistent payload or length/tier padding.
    pub inconsistent_rejected: u64,
    /// Tainted pivots evicted during transactional clash recovery.
    pub poisoned_pivots_evicted: u64,
    /// Late packets dropped past the sliding window + reorder horizon.
    pub late_packets_dropped: u64,
    /// Delivery queue saturation events.
    pub delivery_overflows: u64,
    /// Unrecovered expired variables projected out of the tableau.
    pub projected_vars: u64,
    /// Early `High`-tier recoveries unlocked by Stage-2 H-first Schur elimination.
    pub schur_h_early_recoveries: u64,
    /// Total source packets recovered by the UEP decoder.
    pub total_recoveries: u64,
    /// Currently active unknown variables in the tableau.
    pub active_vars: u32,
    /// Currently active independent pivot equations in the tableau.
    pub active_pivots: u32,
    /// Recovered packets currently waiting in the delivery queue.
    pub pending_deliveries: u32,
}

/// Pack a validated 64-bit `repair_ord` word for `serval_stream_v2_encoder_emit_repair`.
pub fn uep_pack_repair_ord(ord31: u32, directive: UepDirective) -> Result<u64> {
    let (dir_raw, span, qcap) = directive.unpack();
    let mut out = 0u64;
    // SAFETY: out is valid writable storage.
    let rc = unsafe {
        sys::serval_stream_v2_uep_pack_repair_ord(ord31, dir_raw, span, qcap, &mut out)
    };
    Error::from_raw(rc)?;
    Ok(out)
}

/// Query maximum wire repair packet size in bytes (`16 B` header + planar symbol payload).
pub fn uep_repair_max_wire_bytes(opts: &V2Options) -> Result<usize> {
    let mut bytes = 0usize;
    // SAFETY: opts and bytes are disjoint valid pointers.
    let rc = unsafe { sys::serval_stream_v2_uep_repair_max_wire_bytes(opts.as_raw(), &mut bytes) };
    Error::from_raw(rc)?;
    Ok(bytes)
}

/// First-class zero-copy Unequal Error Protection (`STREAM_UEP`) encoder (`Send`, `!Sync`).
#[derive(Debug)]
pub struct StreamUepEncoder {
    inner: StreamV2Encoder,
    max_wire: usize,
}

impl StreamUepEncoder {
    /// Create a UEP streaming encoder backed by an owned 64B-aligned workspace.
    pub fn new(opts: &V2Options) -> Result<Self> {
        if opts.raw.profile != sys::SERVAL_WIRE_V2_STREAM_UEP
            || (opts.raw.flags & sys::SERVAL_V2_FLAG_UEP_SEPARATE_TIER) == 0
            || (opts.raw.flags & sys::SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0
        {
            return Err(Error::InvalidArgument);
        }
        let max_wire = uep_repair_max_wire_bytes(opts)?;
        let inner = StreamV2Encoder::new(opts)?;
        Ok(Self { inner, max_wire })
    }

    /// Options used to configure this encoder.
    pub fn options(&self) -> V2Options {
        self.inner.options()
    }

    /// Reset the encoder stream with a new `session_epoch`.
    pub fn reset(&mut self, session_epoch: u64) -> Result<()> {
        self.inner.reset(session_epoch)
    }

    /// Add contiguous 0-based source packet `seq` with priority `tier` (zero extra buffer copy).
    pub fn add_source(&mut self, seq: u64, tier: UepTier, data: &[u8]) -> Result<()> {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        // SAFETY: self.inner.raw is valid and data is borrowed only for this synchronous call.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_uep_encoder_add_source(
                self.inner.raw.as_ptr(),
                seq,
                tier.to_raw(),
                ptr,
                data.len(),
            )
        })
    }

    /// Emit a UEP repair packet for `ord31` (`0..2^31`) with `directive` into a `Vec<u8>`.
    pub fn emit_repair(&mut self, ord31: u32, directive: UepDirective) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.max_wire];
        let n = self.emit_repair_into(ord31, directive, &mut out)?;
        out.truncate(n);
        Ok(out)
    }

    /// Emit a UEP repair packet directly into `out`, returning bytes written.
    pub fn emit_repair_into(
        &mut self,
        ord31: u32,
        directive: UepDirective,
        out: &mut [u8],
    ) -> Result<usize> {
        let (dir_raw, span, qcap) = directive.unpack();
        let mut written = 0usize;
        // SAFETY: self.inner.raw, out, and written are valid disjoint storage.
        let rc = unsafe {
            sys::serval_stream_v2_uep_encoder_emit_repair(
                self.inner.raw.as_ptr(),
                ord31,
                dir_raw,
                span,
                qcap,
                out.as_mut_ptr(),
                out.len(),
                &mut written,
            )
        };
        Error::from_raw(rc)?;
        Ok(written)
    }
}

/// First-class zero-copy Unequal Error Protection (`STREAM_UEP`) decoder (`Send`, `!Sync`).
#[derive(Debug)]
pub struct StreamUepDecoder {
    inner: StreamV2Decoder,
}

impl StreamUepDecoder {
    /// Create a UEP streaming decoder backed by an owned 64B-aligned workspace.
    pub fn new(opts: &V2Options) -> Result<Self> {
        if opts.raw.profile != sys::SERVAL_WIRE_V2_STREAM_UEP
            || (opts.raw.flags & sys::SERVAL_V2_FLAG_UEP_SEPARATE_TIER) == 0
            || (opts.raw.flags & sys::SERVAL_V2_FLAG_UEP_PREFIX_TIER) != 0
        {
            return Err(Error::InvalidArgument);
        }
        let inner = StreamV2Decoder::new(opts)?;
        Ok(Self { inner })
    }

    /// Options used to configure this decoder.
    pub fn options(&self) -> V2Options {
        self.inner.options()
    }

    /// Reset the decoder stream with a new `session_epoch`.
    pub fn reset(&mut self, session_epoch: u64) -> Result<()> {
        self.inner.reset(session_epoch)
    }

    /// Ingest a received source packet `seq` with priority `tier`.
    pub fn add_source(&mut self, seq: u64, tier: UepTier, data: &[u8]) -> Result<()> {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        // SAFETY: self.inner.raw is valid and data is borrowed only for this synchronous call.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_uep_decoder_add_source(
                self.inner.raw.as_ptr(),
                seq,
                tier.to_raw(),
                ptr,
                data.len(),
            )
        })
    }

    /// Ingest a received source packet `seq`, mapping positive informational codes to [`IngestOutcome`].
    pub fn try_add_source(
        &mut self,
        seq: u64,
        tier: UepTier,
        data: &[u8],
    ) -> Result<IngestOutcome> {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        // SAFETY: self.inner.raw is valid and data is borrowed only for this synchronous call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_v2_uep_decoder_add_source(
                self.inner.raw.as_ptr(),
                seq,
                tier.to_raw(),
                ptr,
                data.len(),
            )
        })
    }

    /// Ingest a received UEP repair packet emitted at `newest_seq` with 31-bit ordinal `ord31`.
    pub fn add_repair(&mut self, ord31: u32, newest_seq: u64, wire: &[u8]) -> Result<()> {
        // SAFETY: self.inner.raw is valid and wire is borrowed only for this synchronous call.
        Error::from_raw(unsafe {
            sys::serval_stream_v2_uep_decoder_add_repair(
                self.inner.raw.as_ptr(),
                ord31,
                newest_seq,
                wire.as_ptr(),
                wire.len(),
            )
        })
    }

    /// Ingest a received UEP repair packet, mapping positive informational codes to [`IngestOutcome`].
    pub fn try_add_repair(
        &mut self,
        ord31: u32,
        newest_seq: u64,
        wire: &[u8],
    ) -> Result<IngestOutcome> {
        // SAFETY: self.inner.raw is valid and wire is borrowed only for this synchronous call.
        IngestOutcome::from_raw(unsafe {
            sys::serval_stream_v2_uep_decoder_add_repair(
                self.inner.raw.as_ptr(),
                ord31,
                newest_seq,
                wire.as_ptr(),
                wire.len(),
            )
        })
    }

    /// Pop the next recovered `(seq, tier, payload)` tuple into a `Vec<u8>`.
    pub fn pop_recovered(&mut self) -> Result<Option<(u64, UepTier, Vec<u8>)>> {
        let mut out = vec![0u8; self.inner.opts.raw.packet_bytes as usize];
        match self.pop_recovered_into(&mut out)? {
            Some((seq, tier, n)) => {
                out.truncate(n);
                Ok(Some((seq, tier, out)))
            }
            None => Ok(None),
        }
    }

    /// Pop the next recovered source packet directly into `out`, returning `Ok(None)` when empty.
    pub fn pop_recovered_into(&mut self, out: &mut [u8]) -> Result<Option<(u64, UepTier, usize)>> {
        let mut seq = 0u64;
        let mut tier_raw: sys::serval_uep_tier_t = 0;
        let mut written = 0usize;
        let out_ptr = if out.is_empty() {
            std::ptr::null_mut()
        } else {
            out.as_mut_ptr()
        };
        // SAFETY: seq, tier_raw, out, and written are valid disjoint storage.
        let rc = unsafe {
            sys::serval_stream_v2_uep_decoder_pop_recovered(
                self.inner.raw.as_ptr(),
                &mut seq,
                &mut tier_raw,
                out_ptr,
                out.len(),
                &mut written,
            )
        };
        match rc {
            sys::SERVAL_STATUS_OK => Ok(Some((seq, UepTier::from_raw(tier_raw)?, written))),
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Ok(None),
            other => Err(Error::from_raw(other).unwrap_err()),
        }
    }

    /// Drain all currently recovered `(seq, tier, payload)` packets from the decoder queue.
    pub fn drain_recovered(&mut self) -> Result<Vec<(u64, UepTier, Vec<u8>)>> {
        let mut out = Vec::new();
        while let Some(item) = self.pop_recovered()? {
            out.push(item);
        }
        Ok(out)
    }

    /// Snapshot current UEP decoder telemetry counters.
    pub fn stats(&self) -> Result<UepDecoderStats> {
        let mut raw = sys::serval_uep_decoder_stats_t::default();
        // SAFETY: self.inner.raw and raw are valid disjoint pointers.
        let rc = unsafe { sys::serval_stream_v2_uep_decoder_stats(self.inner.raw.as_ptr(), &mut raw) };
        Error::from_raw(rc)?;
        Ok(UepDecoderStats {
            early_out_zero_unknown: raw.early_out_zero_unknown,
            dependent_repairs: raw.dependent_repairs,
            inconsistent_rejected: raw.inconsistent_rejected,
            poisoned_pivots_evicted: raw.poisoned_pivots_evicted,
            late_packets_dropped: raw.late_packets_dropped,
            delivery_overflows: raw.delivery_overflows,
            projected_vars: raw.projected_vars,
            schur_h_early_recoveries: raw.schur_h_early_recoveries,
            total_recoveries: raw.total_recoveries,
            active_vars: raw.active_vars,
            active_pivots: raw.active_pivots,
            pending_deliveries: raw.pending_deliveries,
        })
    }
}
