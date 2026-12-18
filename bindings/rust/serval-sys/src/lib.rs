//! Raw C99 FFI bindings for **Serval (`SERVAL_1.0`, exact 107 exported symbols)**.
//!
//! Matches `include/serval/serval_c.h` verbatim (16 common/ISA/pool + 67 v1 streaming + 24 v2/UEP streaming).

#![no_std]
#![allow(non_camel_case_types)]
#![allow(non_upper_case_globals)]

use core::ffi::{c_char, c_int, c_void};

pub const SERVAL_C_ABI_VERSION: u32 = 1;
pub const SERVAL_VERSION_MAJOR: u32 = 0;
pub const SERVAL_VERSION_MINOR: u32 = 1;
pub const SERVAL_VERSION_PATCH: u32 = 0;
pub const SERVAL_MAX_THREADS: u32 = 128;

pub const SERVAL_STREAM_MIN_WINDOW: u32 = 16;
pub const SERVAL_STREAM_MAX_WINDOW: u32 = 16_384;
pub const SERVAL_STREAM_MIN_CHUNK_SIZE: u32 = 16;
pub const SERVAL_STREAM_MAX_CHUNK_SIZE: u32 = 256;
pub const SERVAL_STREAM_MAX_ACTIVE_REPAIRS: u32 = 65_536;
pub const SERVAL_STREAM_REPAIR_FLAG_GF32: u16 = 0x0001;
pub const SERVAL_STREAM_REPAIR_HEADER_BYTES: usize = 32;
pub const SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES: usize = 8;
pub const SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES: usize = 14;
pub const SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES: usize = 5;
pub const SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES: usize = 14;
pub const SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES: usize = 6;
pub const SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES: usize = 7;
pub const SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN: u64 = 262_144;
pub const SERVAL_STREAM_FRAME_SHORT_MIN_BYTES: usize = 2;
pub const SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES: usize = 6;
pub const SERVAL_STREAM_FRAME_SHORT_MAX_BYTES: usize = 14;
pub const SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW: u32 = 256;
pub const SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES: usize = 2;
pub const SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES: usize = 2;
pub const SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES: usize = 5;
pub const SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES: usize = 6;
pub const SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES: usize = 7;
pub const SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES: usize = 7;
pub const SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN: u64 = 32_768;

pub type serval_status_t = i32;
pub const SERVAL_STATUS_OK: serval_status_t = 0;
pub const SERVAL_STATUS_NEED_MORE_PACKETS: serval_status_t = 1;
pub const SERVAL_STATUS_DEPENDENT_REPAIR: serval_status_t = 2;
pub const SERVAL_STATUS_NEED_DRAIN: serval_status_t = 3;
pub const SERVAL_STATUS_INVALID_ARGUMENT: serval_status_t = -1;
pub const SERVAL_STATUS_INVALID_SIZE: serval_status_t = -2;
pub const SERVAL_STATUS_BAD_ALIGNMENT: serval_status_t = -3;
pub const SERVAL_STATUS_WORKSPACE_TOO_SMALL: serval_status_t = -4;
pub const SERVAL_STATUS_OUT_OF_MEMORY: serval_status_t = -5;
pub const SERVAL_STATUS_CAPACITY_EXCEEDED: serval_status_t = -6;
pub const SERVAL_STATUS_DUPLICATE_PACKET: serval_status_t = -7;
pub const SERVAL_STATUS_UNSUPPORTED: serval_status_t = -8;
pub const SERVAL_STATUS_INTERNAL_ERROR: serval_status_t = -9;
pub const SERVAL_STATUS_INCONSISTENT_EQUATION: serval_status_t = -10;
pub const SERVAL_STATUS_EXPIRED_UNRECOVERABLE: serval_status_t = -11;
pub const SERVAL_STATUS_AUTH_REQUIRED: serval_status_t = -12;

pub type serval_tier_t = u32;
pub const SERVAL_TIER_INVALID: serval_tier_t = 0;
pub const SERVAL_TIER_8: serval_tier_t = 1;
pub const SERVAL_TIER_16: serval_tier_t = 2;
pub const SERVAL_TIER_32: serval_tier_t = 3;

pub type serval_isa_t = u32;
pub const SERVAL_ISA_SCALAR: serval_isa_t = 0;
pub const SERVAL_ISA_NEON: serval_isa_t = 1;
pub const SERVAL_ISA_SSSE3: serval_isa_t = 2;
pub const SERVAL_ISA_AVX128: serval_isa_t = 3;
pub const SERVAL_ISA_AVX2: serval_isa_t = 4;
pub const SERVAL_ISA_AVX2_GFNI: serval_isa_t = 5;
pub const SERVAL_ISA_AVX512: serval_isa_t = 6;
pub const SERVAL_ISA_AVX512_GFNI: serval_isa_t = 7;

pub type serval_stream_parity_field_t = u32;
pub const SERVAL_STREAM_PARITY_GF16: serval_stream_parity_field_t = 0;
pub const SERVAL_STREAM_PARITY_GF32: serval_stream_parity_field_t = 1;

pub type serval_stream_chunk_schedule_t = u32;
pub const SERVAL_STREAM_CHUNK_FLAT256: serval_stream_chunk_schedule_t = 0;
pub const SERVAL_STREAM_CHUNK_DYADIC_RAMP: serval_stream_chunk_schedule_t = 1;

pub type serval_stream_compact_frame_kind_t = u32;
pub const SERVAL_STREAM_FRAME_SOURCE: serval_stream_compact_frame_kind_t = 0;
pub const SERVAL_STREAM_FRAME_REPAIR: serval_stream_compact_frame_kind_t = 1;

pub type serval_wire_profile_t = u32;
pub const SERVAL_WIRE_V1: serval_wire_profile_t = 0;
pub const SERVAL_WIRE_V2_STREAM_R4: serval_wire_profile_t = 1;
pub const SERVAL_WIRE_V2_STREAM_T32: serval_wire_profile_t = 2;
pub const SERVAL_WIRE_V2_STREAM_T64: serval_wire_profile_t = 100;
pub const SERVAL_WIRE_V2_STREAM_UEP: serval_wire_profile_t = 101;

pub const SERVAL_V2_ISA_AUTO: u32 = u32::MAX;

pub type serval_v2_role_t = u32;
pub const SERVAL_V2_ROLE_UNSPECIFIED: serval_v2_role_t = 0;
pub const SERVAL_V2_ROLE_ENCODER: serval_v2_role_t = 1;
pub const SERVAL_V2_ROLE_DECODER: serval_v2_role_t = 2;

pub type serval_v2_coding_law_t = u32;
pub const SERVAL_V2_LAW_DEFAULT: serval_v2_coding_law_t = 0;
pub const SERVAL_V2_LAW_R4_D5: serval_v2_coding_law_t = 2;
pub const SERVAL_V2_LAW_R6_ORTHO: serval_v2_coding_law_t = 3;
pub const SERVAL_V2_LAW_UEP_2TIER_EGS: serval_v2_coding_law_t = 10;
pub const SERVAL_V2_LAW_UEP_3TIER_EGS: serval_v2_coding_law_t = 11;
pub const SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY: serval_v2_coding_law_t = 12;
pub const SERVAL_V2_LAW_UEP_GF16_CAUCHY: serval_v2_coding_law_t = 13;
pub const SERVAL_V2_LAW_UEP_GF8_SR_COHORT: serval_v2_coding_law_t = 14;

pub type serval_v2_flags_t = u32;
pub const SERVAL_V2_FLAG_LAZY_FULL_SCAN: serval_v2_flags_t = 1 << 2;
pub const SERVAL_V2_FLAG_REF_SHAKE128: serval_v2_flags_t = 1 << 3;
pub const SERVAL_V2_FLAG_M2_LAZY_HORIZON: serval_v2_flags_t = 1 << 5;
pub const SERVAL_V2_FLAG_UEP_PREFIX_TIER: serval_v2_flags_t = 1 << 6;
pub const SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK: serval_v2_flags_t = 1 << 7;
pub const SERVAL_V2_FLAG_UEP_SEPARATE_TIER: serval_v2_flags_t = 1 << 8;

pub type serval_uep_tier_t = u8;
pub const SERVAL_UEP_TIER_HIGH: serval_uep_tier_t = 0;
pub const SERVAL_UEP_TIER_MID: serval_uep_tier_t = 1;
pub const SERVAL_UEP_TIER_LOW: serval_uep_tier_t = 2;

pub type serval_uep_directive_t = u32;
pub const SERVAL_UEP_DIRECTIVE_DEFAULT: serval_uep_directive_t = 0;
pub const SERVAL_UEP_DIRECTIVE_HIGH_ONLY: serval_uep_directive_t = 1;
pub const SERVAL_UEP_DIRECTIVE_HIGH_MID: serval_uep_directive_t = 2;
pub const SERVAL_UEP_DIRECTIVE_FULL: serval_uep_directive_t = 3;
pub const SERVAL_UEP_DIRECTIVE_LATEST_HIGH_RUN: serval_uep_directive_t = 4;
pub const SERVAL_UEP_DIRECTIVE_SCOPED_HIGH: serval_uep_directive_t = 5;
pub const SERVAL_UEP_DIRECTIVE_SCOPED_HIGH_MID: serval_uep_directive_t = 6;
pub const SERVAL_UEP_DIRECTIVE_SCOPED_FULL: serval_uep_directive_t = 7;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct serval_uep_decoder_stats_t {
    pub early_out_zero_unknown: u64,
    pub dependent_repairs: u64,
    pub inconsistent_rejected: u64,
    pub poisoned_pivots_evicted: u64,
    pub late_packets_dropped: u64,
    pub delivery_overflows: u64,
    pub projected_vars: u64,
    pub schur_h_early_recoveries: u64,
    pub total_recoveries: u64,
    pub active_vars: u32,
    pub active_pivots: u32,
    pub pending_deliveries: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct serval_thread_pool_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct serval_stream_encoder_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct serval_stream_decoder_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct serval_stream_v2_encoder_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct serval_stream_v2_decoder_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct serval_stream_config_t {
    pub packet_bytes: usize,
    pub window_size: u32,
    pub parity_field: serval_stream_parity_field_t,
    pub chunk_schedule: serval_stream_chunk_schedule_t,
    pub max_chunk_size: u32,
    pub key_seed: u32,
    pub decoder_history_windows: u32,
    pub decoder_max_active_repairs: u32,
    pub num_threads: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct serval_stream_repair_header_t {
    pub win_start: u64,
    pub win_end_exclusive: u64,
    pub repair_seq: u64,
    pub repair_coord: u32,
    pub flags: u16,
    pub reserved: u16,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct serval_stream_compact_frame_t {
    pub kind: serval_stream_compact_frame_kind_t,
    pub reserved: u32,
    pub source_seq: u64,
    pub repair: serval_stream_repair_header_t,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct serval_stream_decoder_stats_t {
    pub source_received: u64,
    pub repairs_received: u64,
    pub packets_recovered: u64,
    pub stage1_chunk_cancellations: u64,
    pub stage2_chunk_cancellations: u64,
    pub stage3_deg1_peels: u64,
    pub stage3_dense_cauchy_solves: u64,
    pub stage3_staircase_pivots: u64,
    pub singular_holds: u64,
}

pub type serval_stream_recover_fn = Option<
    unsafe extern "C" fn(user_ctx: *mut c_void, seq: u64, data: *const u8, packet_bytes: usize),
>;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct serval_v2_options_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub profile: u32,
    pub flags: u32,
    pub k: u32,
    pub w: u32,
    pub packet_bytes: u32,
    pub stripe_group_count: u32,
    pub u_cap: u32,
    pub v_max: u32,
    pub reorder_capacity: u32,
    pub pending_capacity: u32,
    pub role: u32,
    pub isa: u32,
    pub coding_law: u32,
    pub attempt: u32,
    pub session_epoch: u64,
    pub block_id: u64,
    pub source_id: u64,
    pub repair_id: u64,
    pub code_seed: [u8; 32],
    pub reserved: [u8; 32],
}

impl Default for serval_v2_options_t {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            abi_version: SERVAL_C_ABI_VERSION,
            profile: SERVAL_WIRE_V2_STREAM_R4,
            flags: 0,
            k: 0,
            w: 0,
            packet_bytes: 0,
            stripe_group_count: 0,
            u_cap: 0,
            v_max: 0,
            reorder_capacity: 0,
            pending_capacity: 0,
            role: SERVAL_V2_ROLE_UNSPECIFIED,
            isa: SERVAL_V2_ISA_AUTO,
            coding_law: SERVAL_V2_LAW_DEFAULT,
            attempt: 0,
            session_epoch: 0,
            block_id: 0,
            source_id: 0,
            repair_id: 0,
            code_seed: [0u8; 32],
            reserved: [0u8; 32],
        }
    }
}

// Compile-time ABI layout assertions matching include/serval/serval_c.h & src/serval_v2_c.cpp.
const _: () = {
    assert!(core::mem::size_of::<serval_stream_config_t>() == core::mem::size_of::<usize>() + 32);
    assert!(core::mem::size_of::<serval_stream_repair_header_t>() == 32);
    assert!(core::mem::size_of::<serval_stream_compact_frame_t>() == 48);
    assert!(core::mem::size_of::<serval_stream_decoder_stats_t>() == 72);
    assert!(core::mem::size_of::<serval_v2_options_t>() == 160);
    assert!(core::mem::size_of::<serval_uep_decoder_stats_t>() == 88);
    assert!(core::mem::offset_of!(serval_v2_options_t, k) == 16);
    assert!(core::mem::offset_of!(serval_v2_options_t, u_cap) == 32);
    assert!(core::mem::offset_of!(serval_v2_options_t, role) == 48);
    assert!(core::mem::offset_of!(serval_v2_options_t, session_epoch) == 64);
    assert!(core::mem::offset_of!(serval_v2_options_t, code_seed) == 96);
    assert!(core::mem::offset_of!(serval_v2_options_t, reserved) == 128);
};

extern "C" {
    // 1-16: Common, ISA & Shared Thread Pool
    pub fn serval_abi_version() -> u32;
    pub fn serval_version_string() -> *const c_char;
    pub fn serval_status_string(status: serval_status_t) -> *const c_char;
    pub fn serval_tier_name(tier: serval_tier_t) -> *const c_char;
    pub fn serval_isa_name(isa: serval_isa_t) -> *const c_char;
    pub fn serval_active_isa() -> serval_isa_t;
    pub fn serval_host_max_isa() -> serval_isa_t;
    pub fn serval_active_isa_name() -> *const c_char;
    pub fn serval_host_max_isa_name() -> *const c_char;
    pub fn serval_isa_supported(isa: serval_isa_t) -> c_int;
    pub fn serval_set_forced_isa(isa: serval_isa_t) -> serval_status_t;
    pub fn serval_clear_forced_isa();
    pub fn serval_has_forced_isa() -> c_int;
    pub fn serval_thread_pool_create(
        num_threads: u32,
        out_pool: *mut *mut serval_thread_pool_t,
    ) -> serval_status_t;
    pub fn serval_thread_pool_destroy(pool: *mut serval_thread_pool_t) -> serval_status_t;
    pub fn serval_thread_pool_num_threads(pool: *const serval_thread_pool_t) -> u32;

    // 17-44: v1 Mode 2 Helpers & Wire Framing
    pub fn serval_stream_config_default(out_cfg: *mut serval_stream_config_t);
    pub fn serval_stream_repair_wire_bytes(
        packet_bytes: usize,
        parity_field: serval_stream_parity_field_t,
    ) -> usize;
    pub fn serval_stream_repair_header_serialize(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> serval_status_t;
    pub fn serval_stream_repair_header_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        out_hdr: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub fn serval_stream_repair_header_is_canonical_anchored(
        hdr: *const serval_stream_repair_header_t,
    ) -> c_int;
    pub fn serval_stream_repair_header_compact_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub fn serval_stream_repair_header_serialize_compact(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_repair_header_deserialize_compact(
        in_buf: *const u8,
        in_bytes: usize,
        out_hdr: *mut serval_stream_repair_header_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_repair_header_relative_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub fn serval_stream_repair_header_serialize_relative(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_repair_header_deserialize_relative(
        in_buf: *const u8,
        in_bytes: usize,
        min_win_start: u64,
        max_win_start: u64,
        out_hdr: *mut serval_stream_repair_header_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_compact_frame_size_from_prefix(
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    pub fn serval_stream_compact_frame_source_size(seq: u64) -> usize;
    pub fn serval_stream_compact_frame_serialize_source(
        seq: u64,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_compact_frame_serialize_repair(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_compact_frame_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        out_frame: *mut serval_stream_compact_frame_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_short_frame_size_from_prefix(
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    pub fn serval_stream_short_frame_source_size(seq: u64) -> usize;
    pub fn serval_stream_short_frame_repair_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub fn serval_stream_short_frame_serialize_source(
        seq: u64,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_short_frame_serialize_repair(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_short_frame_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        out_frame: *mut serval_stream_compact_frame_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_relative_frame_size_from_prefix(
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    pub fn serval_stream_relative_frame_source_size(seq: u64) -> usize;
    pub fn serval_stream_relative_frame_repair_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub fn serval_stream_relative_frame_serialize_source(
        seq: u64,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_relative_frame_serialize_repair(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_relative_frame_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        min_seq: u64,
        max_seq: u64,
        out_frame: *mut serval_stream_compact_frame_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;

    // 45-61: v1 Stream Encoder
    pub fn serval_stream_encoder_create(
        cfg: *const serval_stream_config_t,
        out_enc: *mut *mut serval_stream_encoder_t,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_create_with_pool(
        cfg: *const serval_stream_config_t,
        pool: *mut serval_thread_pool_t,
        out_enc: *mut *mut serval_stream_encoder_t,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_destroy(enc: *mut serval_stream_encoder_t) -> serval_status_t;
    pub fn serval_stream_encoder_reset(
        enc: *mut serval_stream_encoder_t,
        cfg: *const serval_stream_config_t,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_add_source_packet(
        enc: *mut serval_stream_encoder_t,
        seq: u64,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_advance_window(
        enc: *mut serval_stream_encoder_t,
        new_win_start: u64,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_emit_repair(
        enc: *mut serval_stream_encoder_t,
        out: *mut u8,
        out_cap: usize,
        out_header: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_emit_repair_batch(
        enc: *mut serval_stream_encoder_t,
        count: u32,
        out_ptrs: *const *mut u8,
        out_caps: *const usize,
        out_headers: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_emit_repair_batch_contiguous(
        enc: *mut serval_stream_encoder_t,
        count: u32,
        out_data: *mut u8,
        out_bytes: usize,
        row_stride: usize,
        out_headers: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub fn serval_stream_encoder_packet_bytes(enc: *const serval_stream_encoder_t) -> usize;
    pub fn serval_stream_encoder_repair_wire_bytes(enc: *const serval_stream_encoder_t) -> usize;
    pub fn serval_stream_encoder_window_size(enc: *const serval_stream_encoder_t) -> u32;
    pub fn serval_stream_encoder_window_start(enc: *const serval_stream_encoder_t) -> u64;
    pub fn serval_stream_encoder_window_end_exclusive(enc: *const serval_stream_encoder_t) -> u64;
    pub fn serval_stream_encoder_active_window_count(enc: *const serval_stream_encoder_t) -> u32;
    pub fn serval_stream_encoder_next_repair_seq(enc: *const serval_stream_encoder_t) -> u64;
    pub fn serval_stream_encoder_num_threads(enc: *const serval_stream_encoder_t) -> u32;

    // 62-83: v1 Stream Decoder
    pub fn serval_stream_decoder_create(
        cfg: *const serval_stream_config_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
        out_dec: *mut *mut serval_stream_decoder_t,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_create_with_pool(
        cfg: *const serval_stream_config_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
        pool: *mut serval_thread_pool_t,
        out_dec: *mut *mut serval_stream_decoder_t,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_destroy(dec: *mut serval_stream_decoder_t) -> serval_status_t;
    pub fn serval_stream_decoder_reset(
        dec: *mut serval_stream_decoder_t,
        cfg: *const serval_stream_config_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_set_recover_callback(
        dec: *mut serval_stream_decoder_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_set_verify_wire_consistency(
        dec: *mut serval_stream_decoder_t,
        enable: u8,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_get_verify_wire_consistency(
        dec: *const serval_stream_decoder_t,
    ) -> c_int;
    pub fn serval_stream_decoder_add_source_packet(
        dec: *mut serval_stream_decoder_t,
        seq: u64,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_add_repair_packet(
        dec: *mut serval_stream_decoder_t,
        hdr: *const serval_stream_repair_header_t,
        repair_data: *const u8,
        repair_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_add_repair_batch(
        dec: *mut serval_stream_decoder_t,
        hdrs: *const serval_stream_repair_header_t,
        repair_ptrs: *const *const u8,
        repair_bytes_arr: *const usize,
        count: u32,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_add_repair_batch_contiguous(
        dec: *mut serval_stream_decoder_t,
        hdrs: *const serval_stream_repair_header_t,
        repairs_data: *const u8,
        repairs_bytes: usize,
        row_stride: usize,
        count: u32,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_recovered_count(dec: *const serval_stream_decoder_t) -> usize;
    pub fn serval_stream_decoder_pop_recovered(
        dec: *mut serval_stream_decoder_t,
        out_seq: *mut u64,
        out_data: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_has_source_packet(
        dec: *const serval_stream_decoder_t,
        seq: u64,
    ) -> c_int;
    pub fn serval_stream_decoder_copy_source_packet(
        dec: *const serval_stream_decoder_t,
        seq: u64,
        out_data: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_packet_bytes(dec: *const serval_stream_decoder_t) -> usize;
    pub fn serval_stream_decoder_repair_wire_bytes(dec: *const serval_stream_decoder_t) -> usize;
    pub fn serval_stream_decoder_window_size(dec: *const serval_stream_decoder_t) -> u32;
    pub fn serval_stream_decoder_active_equation_count(dec: *const serval_stream_decoder_t) -> u32;
    pub fn serval_stream_decoder_unresolved_erasure_count(
        dec: *const serval_stream_decoder_t,
    ) -> u32;
    pub fn serval_stream_decoder_stats(
        dec: *const serval_stream_decoder_t,
        out_stats: *mut serval_stream_decoder_stats_t,
    ) -> serval_status_t;
    pub fn serval_stream_decoder_num_threads(dec: *const serval_stream_decoder_t) -> u32;

    // 84-98: Serval v2 Unified Streaming (R4/R6/T32)
    pub fn serval_wire_profile_name(profile: serval_wire_profile_t) -> *const c_char;
    pub fn serval_stream_v2_config_default(
        out_opts: *mut serval_v2_options_t,
        profile: serval_wire_profile_t,
    ) -> serval_status_t;
    pub fn serval_stream_v2_encoder_workspace_bytes(
        opts: *const serval_v2_options_t,
        out_bytes: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_encoder_create(
        opts: *const serval_v2_options_t,
        workspace: *mut c_void,
        workspace_bytes: usize,
        out_enc: *mut *mut serval_stream_v2_encoder_t,
    ) -> serval_status_t;
    pub fn serval_stream_v2_encoder_reset(
        enc: *mut serval_stream_v2_encoder_t,
        session_epoch: u64,
    ) -> serval_status_t;
    pub fn serval_stream_v2_encoder_destroy(enc: *mut serval_stream_v2_encoder_t);
    pub fn serval_stream_v2_encoder_add_source(
        enc: *mut serval_stream_v2_encoder_t,
        seq: u64,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_encoder_emit_repair(
        enc: *mut serval_stream_v2_encoder_t,
        repair_ord: u64,
        out_wire: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_decoder_workspace_bytes(
        opts: *const serval_v2_options_t,
        out_bytes: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_decoder_create(
        opts: *const serval_v2_options_t,
        workspace: *mut c_void,
        workspace_bytes: usize,
        out_dec: *mut *mut serval_stream_v2_decoder_t,
    ) -> serval_status_t;
    pub fn serval_stream_v2_decoder_reset(
        dec: *mut serval_stream_v2_decoder_t,
        session_epoch: u64,
    ) -> serval_status_t;
    pub fn serval_stream_v2_decoder_destroy(dec: *mut serval_stream_v2_decoder_t);
    pub fn serval_stream_v2_decoder_add_source(
        dec: *mut serval_stream_v2_decoder_t,
        seq: u64,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_decoder_add_repair(
        dec: *mut serval_stream_v2_decoder_t,
        repair_ord: u64,
        newest_seq: u64,
        wire_data: *const u8,
        wire_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_decoder_pop_recovered(
        dec: *mut serval_stream_v2_decoder_t,
        out_seq: *mut u64,
        out_data: *mut u8,
        out_cap: usize,
        out_bytes: *mut usize,
    ) -> serval_status_t;

    // 99-107: Serval v2 First-Class Unequal Error Protection (STREAM_UEP)
    pub fn serval_stream_v2_uep_config_default(
        out_opts: *mut serval_v2_options_t,
        coding_law: serval_v2_coding_law_t,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_pack_repair_ord(
        ord31: u32,
        directive: serval_uep_directive_t,
        custom_span: u8,
        qwire_cap: u16,
        out_repair_ord: *mut u64,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_repair_max_wire_bytes(
        opts: *const serval_v2_options_t,
        out_wire_bytes: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_encoder_add_source(
        enc: *mut serval_stream_v2_encoder_t,
        seq: u64,
        tier: serval_uep_tier_t,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_encoder_emit_repair(
        enc: *mut serval_stream_v2_encoder_t,
        ord31: u32,
        directive: serval_uep_directive_t,
        custom_span: u8,
        qwire_cap: u16,
        out_wire: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_decoder_add_source(
        dec: *mut serval_stream_v2_decoder_t,
        seq: u64,
        tier: serval_uep_tier_t,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_decoder_add_repair(
        dec: *mut serval_stream_v2_decoder_t,
        ord31: u32,
        newest_seq: u64,
        wire_data: *const u8,
        wire_bytes: usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_decoder_pop_recovered(
        dec: *mut serval_stream_v2_decoder_t,
        out_seq: *mut u64,
        out_tier: *mut serval_uep_tier_t,
        out_data: *mut u8,
        out_cap: usize,
        out_bytes: *mut usize,
    ) -> serval_status_t;
    pub fn serval_stream_v2_uep_decoder_stats(
        dec: *const serval_stream_v2_decoder_t,
        out_stats: *mut serval_uep_decoder_stats_t,
    ) -> serval_status_t;
}
