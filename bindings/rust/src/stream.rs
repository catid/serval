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

    pub(crate) fn from_raw(v: ffi::serval_isa_t) -> Self {
        match v {
            ffi::SERVAL_NEON => Self::Neon,
            ffi::SERVAL_SSSE3 => Self::Ssse3,
            ffi::SERVAL_AVX128 => Self::Avx128,
            ffi::SERVAL_AVX2 => Self::Avx2,
            ffi::SERVAL_AVX2_GFNI => Self::Avx2Gfni,
            ffi::SERVAL_AVX512 => Self::Avx512,
            ffi::SERVAL_AVX512_GFNI => Self::Avx512Gfni,
            _ => Self::Scalar,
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

    pub(crate) fn from_raw(v: ffi::serval_priority_t) -> Self {
        match v {
            ffi::SERVAL_MED => Self::Medium,
            ffi::SERVAL_LOW => Self::Low,
            _ => Self::High,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Accepted,
    Empty,
    Drain,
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
    Isa::from_raw(unsafe { ffi::serval_active_isa() })
}

pub fn isa_supported(isa: Isa) -> bool {
    unsafe { ffi::serval_isa_supported(isa.to_raw()) != 0 }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub epoch: u64,
    pub window_packets: u32,
    pub max_packet_bytes: u32,
    pub max_active_erasures: u32,
    pub reorder_packets: Option<u32>,
    pub pending_repairs: Option<u32>,
    pub isa: Option<Isa>,
    pub enable_priority: bool,
    pub fixed_size: bool,
    pub code_seed: [u8; 32],
}

impl Default for Options {
    fn default() -> Self {
        Self {
            epoch: 0,
            window_packets: 128,
            max_packet_bytes: 1408,
            max_active_erasures: 0,
            reorder_packets: None,
            pending_repairs: None,
            isa: None,
            enable_priority: false,
            fixed_size: false,
            code_seed: [0u8; 32],
        }
    }
}

impl Options {
    pub(crate) fn to_raw(&self) -> ffi::serval_options_t {
        ffi::serval_options_t {
            epoch: self.epoch,
            window_packets: self.window_packets,
            max_packet_bytes: self.max_packet_bytes,
            max_active_erasures: self.max_active_erasures,
            reorder_packets: self.reorder_packets.unwrap_or(ffi::SERVAL_AUTO),
            pending_repairs: self.pending_repairs.unwrap_or(ffi::SERVAL_AUTO),
            isa: self.isa.map_or(ffi::SERVAL_AUTO, Isa::to_raw),
            enable_priority: u32::from(self.enable_priority),
            fixed_size: u32::from(self.fixed_size),
            code_seed: self.code_seed,
        }
    }

    pub fn repair_max_bytes(&self) -> Result<usize> {
        let raw = self.to_raw();
        let mut out = 0usize;
        let st = unsafe { ffi::serval_repair_max_bytes(&raw, &mut out) };
        if st == ffi::SERVAL_OK {
            Ok(out)
        } else {
            Err(Error::from_status(st, None))
        }
    }

    pub fn encoder_workspace_bytes(&self) -> Result<usize> {
        let raw = self.to_raw();
        let mut out = 0usize;
        let st = unsafe { ffi::serval_encoder_workspace_bytes(&raw, &mut out) };
        if st == ffi::SERVAL_OK {
            Ok(out)
        } else {
            Err(Error::from_status(st, None))
        }
    }

    pub fn decoder_workspace_bytes(&self) -> Result<usize> {
        let raw = self.to_raw();
        let mut out = 0usize;
        let st = unsafe { ffi::serval_decoder_workspace_bytes(&raw, &mut out) };
        if st == ffi::SERVAL_OK {
            Ok(out)
        } else {
            Err(Error::from_status(st, None))
        }
    }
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
    pub bytes: usize,
}

const _: () = assert!(core::mem::size_of::<Frame>() == core::mem::size_of::<ffi::serval_frame_t>());
const _: () = assert!(core::mem::align_of::<Frame>() == core::mem::align_of::<ffi::serval_frame_t>());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet {
    pub seq: u64,
    pub priority: Priority,
    pub bytes: usize,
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
    pub fn new(options: &Options) -> Result<Self> {
        let ws_bytes = options.encoder_workspace_bytes()?;
        let arena = AlignedArena::new(ws_bytes)?;
        let raw_opts = options.to_raw();
        let mut handle: *mut ffi::serval_encoder_t = core::ptr::null_mut();
        let st = unsafe {
            ffi::serval_encoder_create(&raw_opts, arena.as_void_ptr(), arena.len(), &mut handle)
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

    pub fn add_source(&mut self, seq: u64, data: &[u8], priority: Priority) -> Result<()> {
        let ptr = if data.is_empty() {
            core::ptr::null()
        } else {
            data.as_ptr()
        };
        let st = unsafe {
            ffi::serval_encoder_add_source(
                self.handle.as_ptr(),
                seq,
                priority.to_raw(),
                ptr,
                data.len(),
            )
        };
        if st == ffi::SERVAL_OK {
            Ok(())
        } else {
            Err(Error::from_status(st, None))
        }
    }

    pub fn emit_repair_into(&mut self, dst: &mut [u8], request: Request) -> Result<Frame> {
        let mut frame = ffi::serval_frame_t::default();
        let ptr = if dst.is_empty() {
            core::ptr::null_mut()
        } else {
            dst.as_mut_ptr()
        };
        let st = unsafe {
            ffi::serval_encoder_emit_repair(
                self.handle.as_ptr(),
                request.to_raw(),
                ptr,
                dst.len(),
                &mut frame,
            )
        };
        if st == ffi::SERVAL_OK {
            Ok(Frame {
                end: frame.end,
                bytes: frame.bytes,
            })
        } else {
            let req = if st == ffi::SERVAL_SIZE && frame.bytes > 0 {
                Some(frame.bytes)
            } else {
                None
            };
            Err(Error::from_status(st, req))
        }
    }

    pub fn emit_repair_batch_into(
        &mut self,
        dst: &mut [u8],
        stride: usize,
        frames: &mut [Frame],
        request: Request,
    ) -> Result<usize> {
        let mut done = 0usize;
        let ptr = if dst.is_empty() {
            core::ptr::null_mut()
        } else {
            dst.as_mut_ptr()
        };
        let fptr = if frames.is_empty() {
            core::ptr::null_mut()
        } else {
            frames.as_mut_ptr().cast::<ffi::serval_frame_t>()
        };
        let st = unsafe {
            ffi::serval_encoder_emit_repair_batch(
                self.handle.as_ptr(),
                request.to_raw(),
                ptr,
                dst.len(),
                stride,
                fptr,
                frames.len(),
                &mut done,
            )
        };
        if st == ffi::SERVAL_OK {
            Ok(done)
        } else {
            Err(Error::from_batch_status(st, done))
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
        ffi::SERVAL_EMPTY => Ok(Outcome::Empty),
        ffi::SERVAL_DRAIN => Ok(Outcome::Drain),
        ffi::SERVAL_DEFERRED => Ok(Outcome::Deferred),
        ffi::SERVAL_DUPLICATE => Ok(Outcome::Duplicate),
        ffi::SERVAL_DEPENDENT => Ok(Outcome::Dependent),
        ffi::SERVAL_EXPIRED => Ok(Outcome::Expired),
        err => Err(Error::from_status(err, None)),
    }
}

impl Decoder {
    pub fn new(options: &Options) -> Result<Self> {
        let ws_bytes = options.decoder_workspace_bytes()?;
        let arena = AlignedArena::new(ws_bytes)?;
        let raw_opts = options.to_raw();
        let mut handle: *mut ffi::serval_decoder_t = core::ptr::null_mut();
        let st = unsafe {
            ffi::serval_decoder_create(&raw_opts, arena.as_void_ptr(), arena.len(), &mut handle)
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
                priority.to_raw(),
                ptr,
                data.len(),
            )
        };
        map_outcome(st)
    }

    pub fn add_repair(&mut self, end: u64, wire: &[u8]) -> Result<Outcome> {
        let ptr = if wire.is_empty() {
            core::ptr::null()
        } else {
            wire.as_ptr()
        };
        let st = unsafe {
            ffi::serval_decoder_add_repair(self.handle.as_ptr(), end, ptr, wire.len())
        };
        map_outcome(st)
    }

    pub fn add_repair_batch(
        &mut self,
        src: &[u8],
        stride: usize,
        frames: &[Frame],
    ) -> Result<(usize, Outcome)> {
        let mut done = 0usize;
        let ptr = if src.is_empty() {
            core::ptr::null()
        } else {
            src.as_ptr()
        };
        let fptr = if frames.is_empty() {
            core::ptr::null()
        } else {
            frames.as_ptr().cast::<ffi::serval_frame_t>()
        };
        let st = unsafe {
            ffi::serval_decoder_add_repair_batch(
                self.handle.as_ptr(),
                ptr,
                src.len(),
                stride,
                fptr,
                frames.len(),
                &mut done,
            )
        };
        let out = map_outcome(st).map_err(|mut e| {
            e.done = Some(done);
            e
        })?;
        Ok((done, out))
    }

    pub fn pop_recovered_into(&mut self, dst: &mut [u8]) -> Result<Option<Packet>> {
        let mut pkt = ffi::serval_packet_t::default();
        let ptr = if dst.is_empty() {
            // Non-null sentinel for 0-byte pop when dst is empty slice, whereas peek_recovered passes NULL!
            core::ptr::NonNull::<u8>::dangling().as_ptr()
        } else {
            dst.as_mut_ptr()
        };
        let st = unsafe {
            ffi::serval_decoder_pop_recovered(self.handle.as_ptr(), ptr, dst.len(), &mut pkt)
        };
        match st {
            ffi::SERVAL_OK => Ok(Some(Packet {
                seq: pkt.seq,
                priority: Priority::from_raw(pkt.priority),
                bytes: pkt.bytes,
            })),
            ffi::SERVAL_EMPTY => Ok(None),
            ffi::SERVAL_SIZE => Err(Error::new(
                ErrorKind::Size {
                    required: Some(pkt.bytes),
                },
                None,
            )),
            err => Err(Error::from_status(err, None)),
        }
    }

    pub fn peek_recovered(&mut self) -> Result<Option<Packet>> {
        let mut pkt = ffi::serval_packet_t::default();
        let st = unsafe {
            ffi::serval_decoder_pop_recovered(
                self.handle.as_ptr(),
                core::ptr::null_mut(),
                0,
                &mut pkt,
            )
        };
        match st {
            ffi::SERVAL_SIZE => Ok(Some(Packet {
                seq: pkt.seq,
                priority: Priority::from_raw(pkt.priority),
                bytes: pkt.bytes,
            })),
            ffi::SERVAL_EMPTY => Ok(None),
            err => Err(Error::from_status(err, None)),
        }
    }

    pub fn flush(&mut self) -> Result<Outcome> {
        let st = unsafe { ffi::serval_decoder_flush(self.handle.as_ptr()) };
        map_outcome(st)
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
