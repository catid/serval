use core::ffi::{c_void, CStr};
use core::fmt;
use core::ptr::NonNull;
use std::alloc::{alloc_zeroed, dealloc, Layout};

use serval_sys as ffi;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Neon,
    Ssse3,
    Avx128,
    Avx2,
    Avx2Gfni,
    Avx512,
    Avx512Gfni,
}

impl Isa {
    pub(crate) fn to_raw(self) -> ffi::serval_isa_t {
        match self {
            Self::Scalar => ffi::SERVAL_SCALAR,
            Self::Neon => ffi::SERVAL_NEON,
            Self::Ssse3 => ffi::SERVAL_SSSE3,
            Self::Avx128 => ffi::SERVAL_AVX128,
            Self::Avx2 => ffi::SERVAL_AVX2,
            Self::Avx2Gfni => ffi::SERVAL_AVX2_GFNI,
            Self::Avx512 => ffi::SERVAL_AVX512,
            Self::Avx512Gfni => ffi::SERVAL_AVX512_GFNI,
        }
    }

    pub fn try_from_raw(v: ffi::serval_isa_t) -> Result<Self> {
        match v {
            ffi::SERVAL_SCALAR => Ok(Self::Scalar),
            ffi::SERVAL_NEON => Ok(Self::Neon),
            ffi::SERVAL_SSSE3 => Ok(Self::Ssse3),
            ffi::SERVAL_AVX128 => Ok(Self::Avx128),
            ffi::SERVAL_AVX2 => Ok(Self::Avx2),
            ffi::SERVAL_AVX2_GFNI => Ok(Self::Avx2Gfni),
            ffi::SERVAL_AVX512 => Ok(Self::Avx512),
            ffi::SERVAL_AVX512_GFNI => Ok(Self::Avx512Gfni),
            _ => Err(Error::new(ErrorKind::Invalid, None)),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Auto,
    General,
    Tiny,
    Priority,
    Priority8,
    Priority16,
}

impl Mode {
    pub(crate) fn to_raw(self) -> ffi::serval_mode_t {
        match self {
            Self::Auto => ffi::SERVAL_MODE_AUTO,
            Self::General => ffi::SERVAL_MODE_GENERAL,
            Self::Tiny => ffi::SERVAL_MODE_TINY,
            Self::Priority => ffi::SERVAL_MODE_PRIORITY,
            Self::Priority8 => ffi::SERVAL_MODE_PRIORITY_8,
            Self::Priority16 => ffi::SERVAL_MODE_PRIORITY_16,
        }
    }

    pub fn try_from_raw(v: ffi::serval_mode_t) -> Result<Self> {
        match v {
            ffi::SERVAL_MODE_AUTO => Ok(Self::Auto),
            ffi::SERVAL_MODE_GENERAL => Ok(Self::General),
            ffi::SERVAL_MODE_TINY => Ok(Self::Tiny),
            ffi::SERVAL_MODE_PRIORITY => Ok(Self::Priority),
            ffi::SERVAL_MODE_PRIORITY_8 => Ok(Self::Priority8),
            ffi::SERVAL_MODE_PRIORITY_16 => Ok(Self::Priority16),
            _ => Err(Error::new(ErrorKind::Invalid, None)),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Framing {
    #[default]
    Varlen,
    FixedSize,
}

impl Framing {
    pub(crate) fn to_raw(self) -> ffi::serval_framing_t {
        match self {
            Self::Varlen => ffi::SERVAL_VARLEN,
            Self::FixedSize => ffi::SERVAL_FIXED_SIZE,
        }
    }

    pub fn try_from_raw(v: ffi::serval_framing_t) -> Result<Self> {
        match v {
            ffi::SERVAL_VARLEN => Ok(Self::Varlen),
            ffi::SERVAL_FIXED_SIZE => Ok(Self::FixedSize),
            _ => Err(Error::new(ErrorKind::Invalid, None)),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    #[default]
    High,
    Medium,
    Low,
}

impl Priority {
    pub(crate) fn to_raw(self) -> ffi::serval_priority_t {
        match self {
            Self::High => ffi::SERVAL_HIGH,
            Self::Medium => ffi::SERVAL_MED,
            Self::Low => ffi::SERVAL_LOW,
        }
    }

    pub fn try_from_raw(v: ffi::serval_priority_t) -> Result<Self> {
        match v {
            ffi::SERVAL_HIGH => Ok(Self::High),
            ffi::SERVAL_MED => Ok(Self::Medium),
            ffi::SERVAL_LOW => Ok(Self::Low),
            _ => Err(Error::new(ErrorKind::Invalid, None)),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scope {
    #[default]
    Normal,
    HighOnly,
    HighMedium,
    All,
    Tail,
}

impl Scope {
    pub(crate) fn to_raw(self) -> ffi::serval_scope_t {
        match self {
            Self::Normal => ffi::SERVAL_NORMAL,
            Self::HighOnly => ffi::SERVAL_HIGH_ONLY,
            Self::HighMedium => ffi::SERVAL_HIGH_MED,
            Self::All => ffi::SERVAL_ALL,
            Self::Tail => ffi::SERVAL_TAIL,
        }
    }
}

/// Non-negative consumed status outcomes (`status >= 0`: packet accepted, do not retry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Outcome {
    #[default]
    Accepted,
    Deferred,
    Duplicate,
    Dependent,
    Expired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Empty,
    Drain,
    Invalid,
    Size { required: Option<usize> },
    Alignment,
    Capacity,
    Inconsistent,
    Unsupported,
    Exhausted,
    NoMemory,
    Unknown(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub done: Option<usize>,
}

impl Error {
    pub const fn new(kind: ErrorKind, done: Option<usize>) -> Self {
        Self { kind, done }
    }

    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    pub const fn batch_done(&self) -> Option<usize> {
        self.done
    }

    pub(crate) fn from_status(st: ffi::serval_status_t, required: Option<usize>) -> Self {
        Self::from_status_with_done(st, required, None)
    }

    pub(crate) fn from_batch_status(st: ffi::serval_status_t, done: usize) -> Self {
        Self::from_status_with_done(st, None, Some(done))
    }

    fn from_status_with_done(
        st: ffi::serval_status_t,
        required: Option<usize>,
        done: Option<usize>,
    ) -> Self {
        let kind = match st {
            ffi::SERVAL_EMPTY => ErrorKind::Empty,
            ffi::SERVAL_DRAIN => ErrorKind::Drain,
            ffi::SERVAL_INVALID => ErrorKind::Invalid,
            ffi::SERVAL_SIZE => ErrorKind::Size { required },
            ffi::SERVAL_ALIGNMENT => ErrorKind::Alignment,
            ffi::SERVAL_CAPACITY => ErrorKind::Capacity,
            ffi::SERVAL_INCONSISTENT => ErrorKind::Inconsistent,
            ffi::SERVAL_UNSUPPORTED => ErrorKind::Unsupported,
            ffi::SERVAL_EXHAUSTED => ErrorKind::Exhausted,
            ffi::SERVAL_NO_MEMORY => ErrorKind::NoMemory,
            other => ErrorKind::Unknown(other),
        };
        Self { kind, done }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            ErrorKind::Empty => write!(f, "SERVAL_EMPTY")?,
            ErrorKind::Drain => write!(f, "SERVAL_DRAIN")?,
            ErrorKind::Invalid => write!(f, "SERVAL_INVALID")?,
            ErrorKind::Size { required: Some(n) } => write!(f, "SERVAL_SIZE (required={n})")?,
            ErrorKind::Size { required: None } => write!(f, "SERVAL_SIZE")?,
            ErrorKind::Alignment => write!(f, "SERVAL_ALIGNMENT")?,
            ErrorKind::Capacity => write!(f, "SERVAL_CAPACITY")?,
            ErrorKind::Inconsistent => write!(f, "SERVAL_INCONSISTENT")?,
            ErrorKind::Unsupported => write!(f, "SERVAL_UNSUPPORTED")?,
            ErrorKind::Exhausted => write!(f, "SERVAL_EXHAUSTED")?,
            ErrorKind::NoMemory => write!(f, "SERVAL_NO_MEMORY")?,
            ErrorKind::Unknown(code) => {
                let s = unsafe { CStr::from_ptr(ffi::serval_status_string(code)) };
                write!(f, "{}", s.to_string_lossy())?;
            }
        }
        if let Some(done) = self.done {
            write!(f, " (done={done})")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}

pub type Result<T> = core::result::Result<T, Error>;

pub fn version() -> &'static str {
    unsafe {
        CStr::from_ptr(ffi::serval_version())
            .to_str()
            .unwrap_or("1.0.0")
    }
}

pub fn active_isa() -> Isa {
    Isa::try_from_raw(unsafe { ffi::serval_active_isa() }).unwrap_or(Isa::Scalar)
}

pub fn isa_supported(isa: Isa) -> bool {
    unsafe { ffi::serval_isa_supported(isa.to_raw()) != 0 }
}

/// Peer-shared stream wire contract (`StreamParams::default()` selects `W=128, S=1408, Auto, Varlen`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamParams {
    pub epoch: u64,
    pub window_packets: u32,
    pub max_packet_bytes: u32,
    pub mode: Mode,
    pub framing: Framing,
    pub code_seed: [u8; 32],
}

impl Default for StreamParams {
    fn default() -> Self {
        Self {
            epoch: 0,
            window_packets: 128,
            max_packet_bytes: 1408,
            mode: Mode::Auto,
            framing: Framing::Varlen,
            code_seed: [0u8; 32],
        }
    }
}

impl StreamParams {
    pub(crate) fn to_raw(&self) -> ffi::serval_stream_params_t {
        ffi::serval_stream_params_t {
            epoch: self.epoch,
            window_packets: self.window_packets,
            max_packet_bytes: self.max_packet_bytes,
            mode: self.mode.to_raw(),
            framing: self.framing.to_raw(),
            code_seed: self.code_seed,
        }
    }

    pub fn plan(&self) -> Result<Plan> {
        make_plan(self, None)
    }

    pub fn plan_with_limits(&self, limits: &DecoderLimits) -> Result<Plan> {
        make_plan(self, Some(limits))
    }
}

/// Local receiver resource limits and optional SIMD ISA override (`None` selects mode default;
/// `Some(0)` maps cleanly to `SERVAL_NONE` for explicit zero `reorder_packets` / `pending_repairs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecoderLimits {
    pub max_active_erasures: Option<u32>,
    pub reorder_packets: Option<u32>,
    pub pending_repairs: Option<u32>,
    pub isa: Option<Isa>,
}

impl DecoderLimits {
    pub(crate) fn to_raw(self) -> Result<ffi::serval_decoder_limits_t> {
        let map_opt_zero = |v: Option<u32>| -> Result<u32> {
            match v {
                None => Ok(0),
                Some(0) => Ok(ffi::SERVAL_NONE),
                Some(ffi::SERVAL_NONE) => Err(Error::new(ErrorKind::Invalid, None)),
                Some(n) => Ok(n),
            }
        };
        let max_u = match self.max_active_erasures {
            None => 0,
            Some(0) | Some(ffi::SERVAL_NONE) => return Err(Error::new(ErrorKind::Invalid, None)),
            Some(n) => n,
        };
        Ok(ffi::serval_decoder_limits_t {
            max_active_erasures: max_u,
            reorder_packets: map_opt_zero(self.reorder_packets)?,
            pending_repairs: map_opt_zero(self.pending_repairs)?,
            isa: self.isa.map_or(ffi::SERVAL_AUTO, Isa::to_raw),
            on_recovered: None,
            user_context: core::ptr::null_mut(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub encoder_workspace_bytes: usize,
    pub decoder_workspace_bytes: usize,
    pub max_repair_bytes: usize,
    pub window_packets: u32,
    pub max_packet_bytes: u32,
    pub resolved_mode: Mode,
    pub framing: Framing,
    pub max_active_erasures: u32,
    pub reorder_packets: u32,
    pub pending_repairs: u32,
    pub resolved_isa: Isa,
}

pub fn make_plan(params: &StreamParams, limits: Option<&DecoderLimits>) -> Result<Plan> {
    let raw_p = params.to_raw();
    let raw_l_storage;
    let lim_ptr = if let Some(l) = limits {
        raw_l_storage = l.to_raw()?;
        &raw_l_storage as *const ffi::serval_decoder_limits_t
    } else {
        core::ptr::null()
    };
    let mut out = ffi::serval_plan_t::default();
    let st = unsafe { ffi::serval_plan(&raw_p, lim_ptr, &mut out) };
    if st != ffi::SERVAL_OK {
        return Err(Error::from_status(st, None));
    }
    Ok(Plan {
        encoder_workspace_bytes: out.encoder_workspace_bytes,
        decoder_workspace_bytes: out.decoder_workspace_bytes,
        max_repair_bytes: out.max_repair_bytes,
        window_packets: out.window_packets,
        max_packet_bytes: out.max_packet_bytes,
        resolved_mode: Mode::try_from_raw(out.resolved_mode)?,
        framing: Framing::try_from_raw(out.framing)?,
        max_active_erasures: out.max_active_erasures,
        reorder_packets: out.reorder_packets,
        pending_repairs: out.pending_repairs,
        resolved_isa: Isa::try_from_raw(out.resolved_isa)?,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub scope: Scope,
    pub span: u32,
    pub max_source_bytes: u32,
}

impl Request {
    pub(crate) fn to_raw(self) -> ffi::serval_request_t {
        ffi::serval_request_t {
            scope: self.scope.to_raw(),
            span: self.span,
            max_source_bytes: self.max_source_bytes,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    pub end: u64,
    pub bytes: u32,
    pub flags: u32,
}

const _: () = assert!(core::mem::size_of::<Frame>() == core::mem::size_of::<ffi::serval_frame_t>());
const _: () = assert!(core::mem::align_of::<Frame>() == core::mem::align_of::<ffi::serval_frame_t>());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet {
    pub seq: u64,
    pub bytes: usize,
    pub priority: Priority,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub recovered: u64,
    pub dependent: u64,
    pub inconsistent: u64,
    pub expired: u64,
    pub projected: u64,
    pub pivots: u32,
    pub variables: u32,
    pub deferred: u32,
    pub queued: u32,
}

struct AlignedArena {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedArena {
    fn new(size: usize) -> Result<Self> {
        let alloc_sz = size.max(ffi::SERVAL_ALIGNMENT_BYTES);
        let layout = Layout::from_size_align(alloc_sz, ffi::SERVAL_ALIGNMENT_BYTES)
            .map_err(|_| Error::new(ErrorKind::Size { required: Some(alloc_sz) }, None))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(Error::new(ErrorKind::NoMemory, None))?;
        Ok(Self { ptr, layout })
    }

    fn as_void_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr().cast::<c_void>()
    }

    fn len(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

pub struct Encoder {
    handle: NonNull<ffi::serval_encoder_t>,
    _arena: AlignedArena,
}

unsafe impl Send for Encoder {}

impl Encoder {
    pub fn new(params: &StreamParams) -> Result<Self> {
        Self::with_isa(params, None)
    }

    pub fn with_isa(params: &StreamParams, isa: Option<Isa>) -> Result<Self> {
        let lim = DecoderLimits {
            isa,
            ..DecoderLimits::default()
        };
        let plan = make_plan(params, Some(&lim))?;
        let arena = AlignedArena::new(plan.encoder_workspace_bytes)?;
        let raw_p = params.to_raw();
        let raw_isa = isa.map_or(ffi::SERVAL_AUTO, Isa::to_raw);
        let mut handle: *mut ffi::serval_encoder_t = core::ptr::null_mut();
        let st = unsafe {
            ffi::serval_encoder_create(&raw_p, raw_isa, arena.as_void_ptr(), arena.len(), &mut handle)
        };
        if st != ffi::SERVAL_OK {
            return Err(Error::from_status(st, None));
        }
        let handle = NonNull::new(handle).ok_or(Error::new(ErrorKind::Invalid, None))?;
        Ok(Self {
            handle,
            _arena: arena,
        })
    }

    pub fn reset(&mut self, epoch: u64) -> Result<()> {
        let st = unsafe { ffi::serval_encoder_reset(self.handle.as_ptr(), epoch) };
        if st == ffi::SERVAL_OK {
            Ok(())
        } else {
            Err(Error::from_status(st, None))
        }
    }

    /// Append the next contiguous source packet and return its assigned 0-based sequence number.
    pub fn add_source(&mut self, data: &[u8], priority: Priority) -> Result<u64> {
        let ptr = if data.is_empty() {
            core::ptr::null()
        } else {
            data.as_ptr()
        };
        let mut out_seq = 0u64;
        let st = unsafe {
            ffi::serval_encoder_add_source(
                self.handle.as_ptr(),
                ptr,
                data.len(),
                priority.to_raw(),
                &mut out_seq,
            )
        };
        if st == ffi::SERVAL_OK {
            Ok(out_seq)
        } else {
            Err(Error::from_status(st, None))
        }
    }

    /// Emit one self-describing repair packet into `dst`. Returns `Ok(None)` when no sources exist yet.
    pub fn emit_repair_into(&mut self, dst: &mut [u8], request: Request) -> Result<Option<Frame>> {
        let mut frame = ffi::serval_frame_t::default();
        let raw_req = request.to_raw();
        let ptr = if dst.is_empty() {
            core::ptr::null_mut()
        } else {
            dst.as_mut_ptr()
        };
        let st = unsafe {
            ffi::serval_encoder_emit_repair(
                self.handle.as_ptr(),
                &raw_req,
                ptr,
                dst.len(),
                &mut frame,
            )
        };
        match st {
            ffi::SERVAL_OK => Ok(Some(Frame {
                end: frame.end,
                bytes: frame.bytes,
                flags: frame.flags,
            })),
            ffi::SERVAL_EMPTY => Ok(None),
            other => {
                let req = if other == ffi::SERVAL_SIZE && frame.bytes > 0 {
                    Some(frame.bytes as usize)
                } else {
                    None
                };
                Err(Error::from_status(other, req))
            }
        }
    }

    /// Emit up to `dst_slices.len()` self-describing repair packets into scatter-gather buffers
    /// without hot-path heap allocation for batches `<= 64`.
    pub fn emit_repair_batch(
        &mut self,
        dst_slices: &mut [&mut [u8]],
        mut out_frames: Option<&mut [Frame]>,
        request: Request,
    ) -> Result<usize> {
        let count = dst_slices.len();
        if let Some(ref frames) = out_frames {
            if frames.len() < count {
                return Err(Error::new(ErrorKind::Invalid, Some(0)));
            }
        }
        if count == 0 {
            return Ok(0);
        }
        let raw_req = request.to_raw();
        let fptr = match out_frames {
            Some(ref mut frames) => frames.as_mut_ptr().cast::<ffi::serval_frame_t>(),
            None => core::ptr::null_mut(),
        };
        let mut emitted = 0usize;

        let st = if count <= 64 {
            let mut stack_spans = [ffi::serval_mut_span_t {
                data: core::ptr::null_mut(),
                bytes: 0,
            }; 64];
            for (i, sl) in dst_slices.iter_mut().enumerate() {
                stack_spans[i] = ffi::serval_mut_span_t {
                    data: if sl.is_empty() {
                        core::ptr::null_mut()
                    } else {
                        sl.as_mut_ptr()
                    },
                    bytes: sl.len(),
                };
            }
            unsafe {
                ffi::serval_encoder_emit_repair_batch(
                    self.handle.as_ptr(),
                    &raw_req,
                    stack_spans.as_ptr(),
                    count,
                    fptr,
                    &mut emitted,
                )
            }
        } else {
            let mut heap_spans = Vec::with_capacity(count);
            for sl in dst_slices.iter_mut() {
                heap_spans.push(ffi::serval_mut_span_t {
                    data: if sl.is_empty() {
                        core::ptr::null_mut()
                    } else {
                        sl.as_mut_ptr()
                    },
                    bytes: sl.len(),
                });
            }
            unsafe {
                ffi::serval_encoder_emit_repair_batch(
                    self.handle.as_ptr(),
                    &raw_req,
                    heap_spans.as_ptr(),
                    count,
                    fptr,
                    &mut emitted,
                )
            }
        };

        match st {
            ffi::SERVAL_OK => Ok(emitted),
            ffi::SERVAL_EMPTY if emitted == 0 => Ok(0),
            other => Err(Error::from_batch_status(other, emitted)),
        }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { ffi::serval_encoder_destroy(self.handle.as_ptr()) };
    }
}

pub struct Decoder {
    handle: NonNull<ffi::serval_decoder_t>,
    _arena: AlignedArena,
}

unsafe impl Send for Decoder {}

fn map_outcome(st: ffi::serval_status_t) -> Result<Outcome> {
    match st {
        ffi::SERVAL_OK => Ok(Outcome::Accepted),
        ffi::SERVAL_DEFERRED => Ok(Outcome::Deferred),
        ffi::SERVAL_DUPLICATE => Ok(Outcome::Duplicate),
        ffi::SERVAL_DEPENDENT => Ok(Outcome::Dependent),
        ffi::SERVAL_EXPIRED => Ok(Outcome::Expired),
        err => Err(Error::from_status(err, None)),
    }
}

impl Decoder {
    pub fn new(params: &StreamParams) -> Result<Self> {
        Self::with_limits(params, None)
    }

    pub fn with_limits(params: &StreamParams, limits: Option<&DecoderLimits>) -> Result<Self> {
        let plan = make_plan(params, limits)?;
        let arena = AlignedArena::new(plan.decoder_workspace_bytes)?;
        let raw_p = params.to_raw();
        let raw_l_storage;
        let lim_ptr = if let Some(l) = limits {
            raw_l_storage = l.to_raw()?;
            &raw_l_storage as *const ffi::serval_decoder_limits_t
        } else {
            core::ptr::null()
        };
        let mut handle: *mut ffi::serval_decoder_t = core::ptr::null_mut();
        let st = unsafe {
            ffi::serval_decoder_create(&raw_p, lim_ptr, arena.as_void_ptr(), arena.len(), &mut handle)
        };
        if st != ffi::SERVAL_OK {
            return Err(Error::from_status(st, None));
        }
        let handle = NonNull::new(handle).ok_or(Error::new(ErrorKind::Invalid, None))?;
        Ok(Self {
            handle,
            _arena: arena,
        })
    }

    pub fn reset(&mut self, epoch: u64) -> Result<()> {
        let st = unsafe { ffi::serval_decoder_reset(self.handle.as_ptr(), epoch) };
        if st == ffi::SERVAL_OK {
            Ok(())
        } else {
            Err(Error::from_status(st, None))
        }
    }

    pub fn add_source(&mut self, seq: u64, data: &[u8], priority: Priority) -> Result<Outcome> {
        let ptr = if data.is_empty() {
            core::ptr::null()
        } else {
            data.as_ptr()
        };
        let st = unsafe {
            ffi::serval_decoder_add_source(
                self.handle.as_ptr(),
                seq,
                ptr,
                data.len(),
                priority.to_raw(),
            )
        };
        map_outcome(st)
    }

    /// Ingest one self-describing repair packet `wire`.
    pub fn add_repair(&mut self, wire: &[u8]) -> Result<Outcome> {
        let ptr = if wire.is_empty() {
            core::ptr::null()
        } else {
            wire.as_ptr()
        };
        let st = unsafe {
            ffi::serval_decoder_add_repair(self.handle.as_ptr(), ptr, wire.len())
        };
        map_outcome(st)
    }

    /// Ingest up to `repairs.len()` self-describing repair slices without hot-path heap allocation
    /// for batches `<= 64`. On negative status (e.g. `ErrorKind::Drain`), returns `Err(e)` with
    /// `e.batch_done() == Some(consumed)`.
    pub fn add_repair_batch(
        &mut self,
        repairs: &[&[u8]],
        mut out_outcomes: Option<&mut [Outcome]>,
    ) -> Result<usize> {
        let count = repairs.len();
        if let Some(ref outs) = out_outcomes {
            if outs.len() < count {
                return Err(Error::new(ErrorKind::Invalid, Some(0)));
            }
        }
        if count == 0 {
            return Ok(0);
        }
        let mut consumed = 0usize;

        if count <= 64 {
            let mut stack_spans = [ffi::serval_span_t {
                data: core::ptr::null(),
                bytes: 0,
            }; 64];
            let mut stack_sts = [ffi::SERVAL_INVALID; 64];
            for (i, sl) in repairs.iter().enumerate() {
                stack_spans[i] = ffi::serval_span_t {
                    data: if sl.is_empty() {
                        core::ptr::null()
                    } else {
                        sl.as_ptr()
                    },
                    bytes: sl.len(),
                };
            }
            let st_ptr = if out_outcomes.is_some() {
                stack_sts.as_mut_ptr()
            } else {
                core::ptr::null_mut()
            };
            let st = unsafe {
                ffi::serval_decoder_add_repair_batch(
                    self.handle.as_ptr(),
                    stack_spans.as_ptr(),
                    count,
                    st_ptr,
                    &mut consumed,
                )
            };
            if let Some(ref mut outs) = out_outcomes {
                for i in 0..consumed {
                    outs[i] = map_outcome(stack_sts[i])?;
                }
            }
            if st == ffi::SERVAL_OK {
                Ok(consumed)
            } else {
                Err(Error::from_batch_status(st, consumed))
            }
        } else {
            let mut heap_spans = Vec::with_capacity(count);
            for sl in repairs.iter() {
                heap_spans.push(ffi::serval_span_t {
                    data: if sl.is_empty() {
                        core::ptr::null()
                    } else {
                        sl.as_ptr()
                    },
                    bytes: sl.len(),
                });
            }
            let mut heap_sts = if out_outcomes.is_some() {
                vec![ffi::SERVAL_INVALID; count]
            } else {
                Vec::new()
            };
            let st_ptr = if out_outcomes.is_some() {
                heap_sts.as_mut_ptr()
            } else {
                core::ptr::null_mut()
            };
            let st = unsafe {
                ffi::serval_decoder_add_repair_batch(
                    self.handle.as_ptr(),
                    heap_spans.as_ptr(),
                    count,
                    st_ptr,
                    &mut consumed,
                )
            };
            if let Some(ref mut outs) = out_outcomes {
                for i in 0..consumed {
                    outs[i] = map_outcome(heap_sts[i])?;
                }
            }
            if st == ffi::SERVAL_OK {
                Ok(consumed)
            } else {
                Err(Error::from_batch_status(st, consumed))
            }
        }
    }

    pub fn peek_recovered(&self) -> Result<Option<Packet>> {
        let mut pkt = ffi::serval_packet_t::default();
        let st = unsafe { ffi::serval_decoder_peek_recovered(self.handle.as_ptr(), &mut pkt) };
        match st {
            ffi::SERVAL_OK => Ok(Some(Packet {
                seq: pkt.seq,
                bytes: pkt.bytes as usize,
                priority: Priority::try_from_raw(pkt.priority)?,
            })),
            ffi::SERVAL_EMPTY => Ok(None),
            err => Err(Error::from_status(err, None)),
        }
    }

    pub fn pop_recovered_into(&mut self, dst: &mut [u8]) -> Result<Option<Packet>> {
        let mut pkt = ffi::serval_packet_t::default();
        let ptr = if dst.is_empty() {
            core::ptr::null_mut()
        } else {
            dst.as_mut_ptr()
        };
        let st = unsafe {
            ffi::serval_decoder_pop_recovered(self.handle.as_ptr(), ptr, dst.len(), &mut pkt)
        };
        match st {
            ffi::SERVAL_OK => Ok(Some(Packet {
                seq: pkt.seq,
                bytes: pkt.bytes as usize,
                priority: Priority::try_from_raw(pkt.priority)?,
            })),
            ffi::SERVAL_EMPTY => Ok(None),
            ffi::SERVAL_SIZE => Err(Error::new(
                ErrorKind::Size {
                    required: Some(pkt.bytes as usize),
                },
                None,
            )),
            err => Err(Error::from_status(err, None)),
        }
    }

    pub fn flush(&mut self) -> Result<()> {
        let st = unsafe { ffi::serval_decoder_flush(self.handle.as_ptr()) };
        if st == ffi::SERVAL_OK {
            Ok(())
        } else {
            Err(Error::from_status(st, None))
        }
    }

    pub fn stats(&self) -> Result<Stats> {
        let mut raw = ffi::serval_stats_t::default();
        let st = unsafe { ffi::serval_decoder_stats(self.handle.as_ptr(), &mut raw) };
        if st == ffi::SERVAL_OK {
            Ok(Stats {
                recovered: raw.recovered,
                dependent: raw.dependent,
                inconsistent: raw.inconsistent,
                expired: raw.expired,
                projected: raw.projected,
                pivots: raw.pivots,
                variables: raw.variables,
                deferred: raw.deferred,
                queued: raw.queued,
            })
        } else {
            Err(Error::from_status(st, None))
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe { ffi::serval_decoder_destroy(self.handle.as_ptr()) };
    }
}
