//! Low-level C99 FFI bindings for Serval (`SERVAL_1.0`, exact 21 exported functions).
#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_void};

pub type serval_status_t = i32;
pub type serval_isa_t = u32;
pub type serval_mode_t = u32;
pub type serval_framing_t = u32;
pub type serval_priority_t = u32;
pub type serval_scope_t = u32;

pub const SERVAL_OK: serval_status_t = 0;
pub const SERVAL_DEFERRED: serval_status_t = 1;
pub const SERVAL_DUPLICATE: serval_status_t = 2;
pub const SERVAL_DEPENDENT: serval_status_t = 3;
pub const SERVAL_EXPIRED: serval_status_t = 4;

pub const SERVAL_INVALID: serval_status_t = -1;
pub const SERVAL_SIZE: serval_status_t = -2;
pub const SERVAL_ALIGNMENT: serval_status_t = -3;
pub const SERVAL_CAPACITY: serval_status_t = -4;
pub const SERVAL_INCONSISTENT: serval_status_t = -5;
pub const SERVAL_UNSUPPORTED: serval_status_t = -6;
pub const SERVAL_EXHAUSTED: serval_status_t = -7;
pub const SERVAL_NO_MEMORY: serval_status_t = -8;
pub const SERVAL_EMPTY: serval_status_t = -9;
pub const SERVAL_DRAIN: serval_status_t = -10;

pub const SERVAL_AUTO: serval_isa_t = 0;
pub const SERVAL_SCALAR: serval_isa_t = 1;
pub const SERVAL_NEON: serval_isa_t = 2;
pub const SERVAL_SSSE3: serval_isa_t = 3;
pub const SERVAL_AVX128: serval_isa_t = 4;
pub const SERVAL_AVX2: serval_isa_t = 5;
pub const SERVAL_AVX2_GFNI: serval_isa_t = 6;
pub const SERVAL_AVX512: serval_isa_t = 7;
pub const SERVAL_AVX512_GFNI: serval_isa_t = 8;
pub const SERVAL_WASM_SIMD128: serval_isa_t = 9;

pub const SERVAL_NONE: u32 = u32::MAX;
pub const SERVAL_ALIGNMENT_BYTES: usize = 64;

pub const SERVAL_MODE_AUTO: serval_mode_t = 0;
pub const SERVAL_MODE_GENERAL: serval_mode_t = 1;
pub const SERVAL_MODE_TINY: serval_mode_t = 2;
pub const SERVAL_MODE_PRIORITY: serval_mode_t = 3;
pub const SERVAL_MODE_PRIORITY_8: serval_mode_t = 4;
pub const SERVAL_MODE_PRIORITY_16: serval_mode_t = 5;

pub const SERVAL_VARLEN: serval_framing_t = 0;
pub const SERVAL_FIXED_SIZE: serval_framing_t = 1;

pub const SERVAL_HIGH: serval_priority_t = 0;
pub const SERVAL_MED: serval_priority_t = 1;
pub const SERVAL_LOW: serval_priority_t = 2;

pub const SERVAL_NORMAL: serval_scope_t = 0;
pub const SERVAL_HIGH_ONLY: serval_scope_t = 1;
pub const SERVAL_HIGH_MED: serval_scope_t = 2;
pub const SERVAL_ALL: serval_scope_t = 3;
pub const SERVAL_TAIL: serval_scope_t = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct serval_span_t {
    pub data: *const u8,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct serval_mut_span_t {
    pub data: *mut u8,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct serval_frame_t {
    pub end: u64,
    pub bytes: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct serval_packet_t {
    pub seq: u64,
    pub bytes: u32,
    pub priority: serval_priority_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct serval_request_t {
    pub scope: serval_scope_t,
    pub span: u32,
    pub max_source_bytes: u32,
}

pub type serval_recovered_fn =
    Option<unsafe extern "C" fn(user_context: *mut c_void, packet: serval_packet_t, payload: *const u8)>;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct serval_stream_params_t {
    pub epoch: u64,
    pub window_packets: u32,
    pub max_packet_bytes: u32,
    pub mode: serval_mode_t,
    pub framing: serval_framing_t,
    pub code_seed: [u8; 32],
}

impl Default for serval_stream_params_t {
    fn default() -> Self {
        Self {
            epoch: 0,
            window_packets: 128,
            max_packet_bytes: 1408,
            mode: SERVAL_MODE_AUTO,
            framing: SERVAL_VARLEN,
            code_seed: [0u8; 32],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct serval_decoder_limits_t {
    pub max_active_erasures: u32,
    pub reorder_packets: u32,
    pub pending_repairs: u32,
    pub isa: serval_isa_t,
    pub on_recovered: serval_recovered_fn,
    pub user_context: *mut c_void,
}

impl Default for serval_decoder_limits_t {
    fn default() -> Self {
        Self {
            max_active_erasures: 0,
            reorder_packets: 0,
            pending_repairs: 0,
            isa: SERVAL_AUTO,
            on_recovered: None,
            user_context: core::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct serval_plan_t {
    pub encoder_workspace_bytes: usize,
    pub decoder_workspace_bytes: usize,
    pub max_repair_bytes: usize,
    pub window_packets: u32,
    pub max_packet_bytes: u32,
    pub resolved_mode: serval_mode_t,
    pub framing: serval_framing_t,
    pub max_active_erasures: u32,
    pub reorder_packets: u32,
    pub pending_repairs: u32,
    pub resolved_isa: serval_isa_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct serval_stats_t {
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

const _: () = assert!(core::mem::size_of::<serval_frame_t>() == 16);
const _: () = assert!(core::mem::size_of::<serval_packet_t>() == 16);
const _: () = assert!(core::mem::size_of::<serval_request_t>() == 12);
const _: () = assert!(core::mem::size_of::<serval_stream_params_t>() == 56);
const _: () = assert!(core::mem::size_of::<serval_stats_t>() == 56);

#[repr(C)]
pub struct serval_encoder_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct serval_decoder_t {
    _private: [u8; 0],
}

extern "C" {
    pub fn serval_version() -> *const c_char;
    pub fn serval_status_string(status: serval_status_t) -> *const c_char;
    pub fn serval_active_isa() -> serval_isa_t;
    pub fn serval_isa_supported(isa: serval_isa_t) -> i32;

    pub fn serval_plan(
        params: *const serval_stream_params_t,
        limits: *const serval_decoder_limits_t,
        out_plan: *mut serval_plan_t,
    ) -> serval_status_t;

    pub fn serval_encoder_create(
        params: *const serval_stream_params_t,
        isa: serval_isa_t,
        workspace: *mut c_void,
        workspace_bytes: usize,
        out_enc: *mut *mut serval_encoder_t,
    ) -> serval_status_t;
    pub fn serval_encoder_destroy(enc: *mut serval_encoder_t);
    pub fn serval_encoder_reset(enc: *mut serval_encoder_t, epoch: u64) -> serval_status_t;
    pub fn serval_encoder_add_source(
        enc: *mut serval_encoder_t,
        data: *const u8,
        bytes: usize,
        priority: serval_priority_t,
        out_seq: *mut u64,
    ) -> serval_status_t;
    pub fn serval_encoder_emit_repair(
        enc: *mut serval_encoder_t,
        request: *const serval_request_t,
        dst: *mut u8,
        capacity: usize,
        out_frame: *mut serval_frame_t,
    ) -> serval_status_t;
    pub fn serval_encoder_emit_repair_batch(
        enc: *mut serval_encoder_t,
        request: *const serval_request_t,
        dst_spans: *const serval_mut_span_t,
        count: usize,
        out_frames: *mut serval_frame_t,
        out_emitted: *mut usize,
    ) -> serval_status_t;

    pub fn serval_decoder_create(
        params: *const serval_stream_params_t,
        limits: *const serval_decoder_limits_t,
        workspace: *mut c_void,
        workspace_bytes: usize,
        out_dec: *mut *mut serval_decoder_t,
    ) -> serval_status_t;
    pub fn serval_decoder_destroy(dec: *mut serval_decoder_t);
    pub fn serval_decoder_reset(dec: *mut serval_decoder_t, epoch: u64) -> serval_status_t;
    pub fn serval_decoder_add_source(
        dec: *mut serval_decoder_t,
        seq: u64,
        data: *const u8,
        bytes: usize,
        priority: serval_priority_t,
    ) -> serval_status_t;
    pub fn serval_decoder_add_repair(
        dec: *mut serval_decoder_t,
        wire: *const u8,
        bytes: usize,
    ) -> serval_status_t;
    pub fn serval_decoder_add_repair_batch(
        dec: *mut serval_decoder_t,
        repairs: *const serval_span_t,
        count: usize,
        out_statuses: *mut serval_status_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub fn serval_decoder_peek_recovered(
        dec: *const serval_decoder_t,
        out_packet: *mut serval_packet_t,
    ) -> serval_status_t;
    pub fn serval_decoder_pop_recovered(
        dec: *mut serval_decoder_t,
        dst: *mut u8,
        capacity: usize,
        out_packet: *mut serval_packet_t,
    ) -> serval_status_t;
    pub fn serval_decoder_flush(dec: *mut serval_decoder_t) -> serval_status_t;
    pub fn serval_decoder_stats(
        dec: *const serval_decoder_t,
        out_stats: *mut serval_stats_t,
    ) -> serval_status_t;
}
