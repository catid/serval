// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Private low-level FFI declarations mirroring include/serval/serval_c.h (ABI v1).
// All enum-like values cross the FFI boundary strictly as fixed-width i32 / u32
// integers; safe Rust wrappers validate and convert them explicitly.

#![allow(non_camel_case_types)]
#![allow(dead_code)]

use std::ffi::{c_char, c_int, c_void};
use std::marker::{PhantomData, PhantomPinned};
use std::mem::{align_of, size_of};

pub(crate) const SERVAL_C_ABI_VERSION: u32 = 1;
pub(crate) const SERVAL_VERSION_MAJOR: u32 = 0;
pub(crate) const SERVAL_VERSION_MINOR: u32 = 1;
pub(crate) const SERVAL_VERSION_PATCH: u32 = 0;
pub(crate) const SERVAL_MAX_THREADS: u32 = 128;

pub(crate) const SERVAL_STREAM_MIN_WINDOW: u32 = 16;
pub(crate) const SERVAL_STREAM_MAX_WINDOW: u32 = 16_384;
pub(crate) const SERVAL_STREAM_MIN_CHUNK_SIZE: u32 = 16;
pub(crate) const SERVAL_STREAM_MAX_CHUNK_SIZE: u32 = 256;
pub(crate) const SERVAL_STREAM_MAX_ACTIVE_REPAIRS: u32 = 65_536;
pub(crate) const SERVAL_STREAM_REPAIR_FLAG_GF32: u16 = 0x0001;
pub(crate) const SERVAL_STREAM_REPAIR_HEADER_BYTES: usize = 32;
pub(crate) const SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES: usize = 8;
pub(crate) const SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES: usize = 14;
pub(crate) const SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES: usize = 5;
pub(crate) const SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES: usize = 14;
pub(crate) const SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES: usize = 6;
pub(crate) const SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES: usize = 7;
pub(crate) const SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN: u64 = 262_144;
pub(crate) const SERVAL_STREAM_FRAME_SHORT_MIN_BYTES: usize = 2;
pub(crate) const SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES: usize = 6;
pub(crate) const SERVAL_STREAM_FRAME_SHORT_MAX_BYTES: usize = 14;
pub(crate) const SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW: u32 = 256;
pub(crate) const SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES: usize = 2;
pub(crate) const SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES: usize = 2;
pub(crate) const SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES: usize = 5;
pub(crate) const SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES: usize = 6;
pub(crate) const SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES: usize = 7;
pub(crate) const SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES: usize = 7;
pub(crate) const SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN: u64 = 32_768;

pub(crate) type serval_status_t = i32;
pub(crate) const SERVAL_STATUS_OK: serval_status_t = 0;
pub(crate) const SERVAL_STATUS_NEED_MORE_PACKETS: serval_status_t = 1;
pub(crate) const SERVAL_STATUS_INVALID_ARGUMENT: serval_status_t = -1;
pub(crate) const SERVAL_STATUS_INVALID_SIZE: serval_status_t = -2;
pub(crate) const SERVAL_STATUS_BAD_ALIGNMENT: serval_status_t = -3;
pub(crate) const SERVAL_STATUS_WORKSPACE_TOO_SMALL: serval_status_t = -4;
pub(crate) const SERVAL_STATUS_OUT_OF_MEMORY: serval_status_t = -5;
pub(crate) const SERVAL_STATUS_CAPACITY_EXCEEDED: serval_status_t = -6;
pub(crate) const SERVAL_STATUS_DUPLICATE_PACKET: serval_status_t = -7;
pub(crate) const SERVAL_STATUS_UNSUPPORTED: serval_status_t = -8;
pub(crate) const SERVAL_STATUS_INTERNAL_ERROR: serval_status_t = -9;

pub(crate) type serval_isa_t = u32;
pub(crate) const SERVAL_ISA_SCALAR: serval_isa_t = 0;
pub(crate) const SERVAL_ISA_NEON: serval_isa_t = 1;
pub(crate) const SERVAL_ISA_SSSE3: serval_isa_t = 2;
pub(crate) const SERVAL_ISA_AVX128: serval_isa_t = 3;
pub(crate) const SERVAL_ISA_AVX2: serval_isa_t = 4;
pub(crate) const SERVAL_ISA_AVX2_GFNI: serval_isa_t = 5;
pub(crate) const SERVAL_ISA_AVX512: serval_isa_t = 6;
pub(crate) const SERVAL_ISA_AVX512_GFNI: serval_isa_t = 7;

pub(crate) type serval_stream_parity_field_t = u32;
pub(crate) const SERVAL_STREAM_PARITY_GF16: serval_stream_parity_field_t = 0;
pub(crate) const SERVAL_STREAM_PARITY_GF32: serval_stream_parity_field_t = 1;

pub(crate) type serval_stream_chunk_schedule_t = u32;
pub(crate) const SERVAL_STREAM_CHUNK_FLAT256: serval_stream_chunk_schedule_t = 0;
pub(crate) const SERVAL_STREAM_CHUNK_DYADIC_RAMP: serval_stream_chunk_schedule_t = 1;

pub(crate) type serval_stream_compact_frame_kind_t = u32;
pub(crate) const SERVAL_STREAM_FRAME_SOURCE: serval_stream_compact_frame_kind_t = 0;
pub(crate) const SERVAL_STREAM_FRAME_REPAIR: serval_stream_compact_frame_kind_t = 1;

/// Opaque C handle types (Rustonomicon pattern: zero-sized, !Send, !Sync, !Unpin).
#[repr(C)]
pub(crate) struct serval_thread_pool_t {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
pub(crate) struct serval_stream_encoder_t {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
pub(crate) struct serval_stream_decoder_t {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct serval_stream_config_t {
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
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct serval_stream_repair_header_t {
    pub win_start: u64,
    pub win_end_exclusive: u64,
    pub repair_seq: u64,
    pub repair_coord: u32,
    pub flags: u16,
    pub reserved: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct serval_stream_compact_frame_t {
    pub kind: serval_stream_compact_frame_kind_t,
    pub reserved: u32,
    pub source_seq: u64,
    pub repair: serval_stream_repair_header_t,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct serval_stream_decoder_stats_t {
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

pub(crate) type serval_stream_recover_fn = Option<
    unsafe extern "C" fn(user_ctx: *mut c_void, seq: u64, data: *const u8, packet_bytes: usize),
>;

// Compile-time layout assertions (MSRV 1.75 compatible; field offsets verified in unit tests via ptr::addr_of!).
const _: () = {
    assert!(size_of::<serval_status_t>() == 4);
    assert!(size_of::<serval_isa_t>() == 4);
    assert!(size_of::<serval_stream_compact_frame_kind_t>() == 4);
    assert!(size_of::<serval_stream_config_t>() == size_of::<usize>() + 32);
    assert!(align_of::<serval_stream_config_t>() == align_of::<usize>());
    assert!(size_of::<serval_stream_repair_header_t>() == 32);
    assert!(align_of::<serval_stream_repair_header_t>() == align_of::<u64>());
    assert!(size_of::<serval_stream_compact_frame_t>() == 48);
    assert!(align_of::<serval_stream_compact_frame_t>() == align_of::<u64>());
    assert!(size_of::<serval_stream_decoder_stats_t>() == 72);
    assert!(align_of::<serval_stream_decoder_stats_t>() == align_of::<u64>());
};

extern "C" {
    // Version, status & ISA introspection
    pub(crate) fn serval_abi_version() -> u32;
    pub(crate) fn serval_version_string() -> *const c_char;
    pub(crate) fn serval_status_string(status: serval_status_t) -> *const c_char;
    pub(crate) fn serval_isa_name(isa: serval_isa_t) -> *const c_char;
    pub(crate) fn serval_active_isa() -> serval_isa_t;
    pub(crate) fn serval_host_max_isa() -> serval_isa_t;
    pub(crate) fn serval_active_isa_name() -> *const c_char;
    pub(crate) fn serval_host_max_isa_name() -> *const c_char;
    pub(crate) fn serval_isa_supported(isa: serval_isa_t) -> c_int;
    pub(crate) fn serval_set_forced_isa(isa: serval_isa_t) -> serval_status_t;
    pub(crate) fn serval_clear_forced_isa();
    pub(crate) fn serval_has_forced_isa() -> c_int;

    // Reusable shared thread pool
    pub(crate) fn serval_thread_pool_create(
        num_threads: u32,
        out_pool: *mut *mut serval_thread_pool_t,
    ) -> serval_status_t;
    pub(crate) fn serval_thread_pool_destroy(pool: *mut serval_thread_pool_t) -> serval_status_t;
    pub(crate) fn serval_thread_pool_num_threads(pool: *const serval_thread_pool_t) -> u32;

    // Mode 2 pure helpers
    pub(crate) fn serval_stream_config_default(out_cfg: *mut serval_stream_config_t);
    pub(crate) fn serval_stream_repair_wire_bytes(
        packet_bytes: usize,
        parity_field: serval_stream_parity_field_t,
    ) -> usize;
    pub(crate) fn serval_stream_repair_header_serialize(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_repair_header_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        out_hdr: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_repair_header_is_canonical_anchored(
        hdr: *const serval_stream_repair_header_t,
    ) -> c_int;
    pub(crate) fn serval_stream_repair_header_compact_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub(crate) fn serval_stream_repair_header_serialize_compact(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_repair_header_deserialize_compact(
        in_buf: *const u8,
        in_bytes: usize,
        out_hdr: *mut serval_stream_repair_header_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_repair_header_relative_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub(crate) fn serval_stream_repair_header_serialize_relative(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_repair_header_deserialize_relative(
        in_buf: *const u8,
        in_bytes: usize,
        min_win_start: u64,
        max_win_start: u64,
        out_hdr: *mut serval_stream_repair_header_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_compact_frame_size_from_prefix(
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    pub(crate) fn serval_stream_compact_frame_source_size(seq: u64) -> usize;
    pub(crate) fn serval_stream_compact_frame_serialize_source(
        seq: u64,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_compact_frame_serialize_repair(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_compact_frame_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        out_frame: *mut serval_stream_compact_frame_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_short_frame_size_from_prefix(
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    pub(crate) fn serval_stream_short_frame_source_size(seq: u64) -> usize;
    pub(crate) fn serval_stream_short_frame_repair_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub(crate) fn serval_stream_short_frame_serialize_source(
        seq: u64,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_short_frame_serialize_repair(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_short_frame_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        out_frame: *mut serval_stream_compact_frame_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_relative_frame_size_from_prefix(
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    pub(crate) fn serval_stream_relative_frame_source_size(seq: u64) -> usize;
    pub(crate) fn serval_stream_relative_frame_repair_size(
        hdr: *const serval_stream_repair_header_t,
    ) -> usize;
    pub(crate) fn serval_stream_relative_frame_serialize_source(
        seq: u64,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_relative_frame_serialize_repair(
        hdr: *const serval_stream_repair_header_t,
        out_buf: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_relative_frame_deserialize(
        in_buf: *const u8,
        in_bytes: usize,
        min_seq: u64,
        max_seq: u64,
        out_frame: *mut serval_stream_compact_frame_t,
        out_consumed: *mut usize,
    ) -> serval_status_t;

    // Mode 2 StreamEncoder
    pub(crate) fn serval_stream_encoder_create(
        cfg: *const serval_stream_config_t,
        out_enc: *mut *mut serval_stream_encoder_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_create_with_pool(
        cfg: *const serval_stream_config_t,
        pool: *mut serval_thread_pool_t,
        out_enc: *mut *mut serval_stream_encoder_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_destroy(
        enc: *mut serval_stream_encoder_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_reset(
        enc: *mut serval_stream_encoder_t,
        cfg: *const serval_stream_config_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_add_source_packet(
        enc: *mut serval_stream_encoder_t,
        seq: u64,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_advance_window(
        enc: *mut serval_stream_encoder_t,
        new_win_start: u64,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_emit_repair(
        enc: *mut serval_stream_encoder_t,
        out: *mut u8,
        out_cap: usize,
        out_header: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_emit_repair_batch(
        enc: *mut serval_stream_encoder_t,
        count: u32,
        out_ptrs: *const *mut u8,
        out_caps: *const usize,
        out_headers: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_emit_repair_batch_contiguous(
        enc: *mut serval_stream_encoder_t,
        count: u32,
        out_data: *mut u8,
        out_bytes: usize,
        row_stride: usize,
        out_headers: *mut serval_stream_repair_header_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_encoder_packet_bytes(enc: *const serval_stream_encoder_t) -> usize;
    pub(crate) fn serval_stream_encoder_repair_wire_bytes(
        enc: *const serval_stream_encoder_t,
    ) -> usize;
    pub(crate) fn serval_stream_encoder_window_size(enc: *const serval_stream_encoder_t) -> u32;
    pub(crate) fn serval_stream_encoder_window_start(enc: *const serval_stream_encoder_t) -> u64;
    pub(crate) fn serval_stream_encoder_window_end_exclusive(
        enc: *const serval_stream_encoder_t,
    ) -> u64;
    pub(crate) fn serval_stream_encoder_active_window_count(
        enc: *const serval_stream_encoder_t,
    ) -> u32;
    pub(crate) fn serval_stream_encoder_next_repair_seq(enc: *const serval_stream_encoder_t)
        -> u64;
    pub(crate) fn serval_stream_encoder_num_threads(enc: *const serval_stream_encoder_t) -> u32;

    // Mode 2 StreamDecoder
    pub(crate) fn serval_stream_decoder_create(
        cfg: *const serval_stream_config_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
        out_dec: *mut *mut serval_stream_decoder_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_create_with_pool(
        cfg: *const serval_stream_config_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
        pool: *mut serval_thread_pool_t,
        out_dec: *mut *mut serval_stream_decoder_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_destroy(
        dec: *mut serval_stream_decoder_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_reset(
        dec: *mut serval_stream_decoder_t,
        cfg: *const serval_stream_config_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_set_recover_callback(
        dec: *mut serval_stream_decoder_t,
        on_recover: serval_stream_recover_fn,
        user_ctx: *mut c_void,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_set_verify_wire_consistency(
        dec: *mut serval_stream_decoder_t,
        enable: u8,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_get_verify_wire_consistency(
        dec: *const serval_stream_decoder_t,
    ) -> c_int;
    pub(crate) fn serval_stream_decoder_add_source_packet(
        dec: *mut serval_stream_decoder_t,
        seq: u64,
        data: *const u8,
        data_bytes: usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_add_repair_packet(
        dec: *mut serval_stream_decoder_t,
        hdr: *const serval_stream_repair_header_t,
        repair_data: *const u8,
        repair_bytes: usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_add_repair_batch(
        dec: *mut serval_stream_decoder_t,
        hdrs: *const serval_stream_repair_header_t,
        repair_ptrs: *const *const u8,
        repair_bytes_arr: *const usize,
        count: u32,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_add_repair_batch_contiguous(
        dec: *mut serval_stream_decoder_t,
        hdrs: *const serval_stream_repair_header_t,
        repairs_data: *const u8,
        repairs_bytes: usize,
        row_stride: usize,
        count: u32,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_recovered_count(
        dec: *const serval_stream_decoder_t,
    ) -> usize;
    pub(crate) fn serval_stream_decoder_pop_recovered(
        dec: *mut serval_stream_decoder_t,
        out_seq: *mut u64,
        out_data: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_has_source_packet(
        dec: *const serval_stream_decoder_t,
        seq: u64,
    ) -> c_int;
    pub(crate) fn serval_stream_decoder_copy_source_packet(
        dec: *const serval_stream_decoder_t,
        seq: u64,
        out_data: *mut u8,
        out_cap: usize,
        out_written: *mut usize,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_packet_bytes(dec: *const serval_stream_decoder_t) -> usize;
    pub(crate) fn serval_stream_decoder_repair_wire_bytes(
        dec: *const serval_stream_decoder_t,
    ) -> usize;
    pub(crate) fn serval_stream_decoder_window_size(dec: *const serval_stream_decoder_t) -> u32;
    pub(crate) fn serval_stream_decoder_active_equation_count(
        dec: *const serval_stream_decoder_t,
    ) -> u32;
    pub(crate) fn serval_stream_decoder_unresolved_erasure_count(
        dec: *const serval_stream_decoder_t,
    ) -> u32;
    pub(crate) fn serval_stream_decoder_stats(
        dec: *const serval_stream_decoder_t,
        out_stats: *mut serval_stream_decoder_stats_t,
    ) -> serval_status_t;
    pub(crate) fn serval_stream_decoder_num_threads(dec: *const serval_stream_decoder_t) -> u32;
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use std::mem::MaybeUninit;
    use std::ptr::addr_of;

    fn byte_offset<T, F>(base: *const T, field: *const F) -> usize {
        (field as usize) - (base as usize)
    }

    #[test]
    fn verify_c_struct_field_offsets_msrv_1_75() {
        let sc = MaybeUninit::<serval_stream_config_t>::uninit();
        let p = sc.as_ptr();
        let sz = size_of::<usize>();
        unsafe {
            assert_eq!(byte_offset(p, addr_of!((*p).packet_bytes)), 0);
            assert_eq!(byte_offset(p, addr_of!((*p).window_size)), sz);
            assert_eq!(byte_offset(p, addr_of!((*p).parity_field)), sz + 4);
            assert_eq!(byte_offset(p, addr_of!((*p).chunk_schedule)), sz + 8);
            assert_eq!(byte_offset(p, addr_of!((*p).max_chunk_size)), sz + 12);
            assert_eq!(byte_offset(p, addr_of!((*p).key_seed)), sz + 16);
            assert_eq!(
                byte_offset(p, addr_of!((*p).decoder_history_windows)),
                sz + 20
            );
            assert_eq!(
                byte_offset(p, addr_of!((*p).decoder_max_active_repairs)),
                sz + 24
            );
            assert_eq!(byte_offset(p, addr_of!((*p).num_threads)), sz + 28);
        }

        let rh = MaybeUninit::<serval_stream_repair_header_t>::uninit();
        let p = rh.as_ptr();
        unsafe {
            assert_eq!(byte_offset(p, addr_of!((*p).win_start)), 0);
            assert_eq!(byte_offset(p, addr_of!((*p).win_end_exclusive)), 8);
            assert_eq!(byte_offset(p, addr_of!((*p).repair_seq)), 16);
            assert_eq!(byte_offset(p, addr_of!((*p).repair_coord)), 24);
            assert_eq!(byte_offset(p, addr_of!((*p).flags)), 28);
            assert_eq!(byte_offset(p, addr_of!((*p).reserved)), 30);
        }

        let cf = MaybeUninit::<serval_stream_compact_frame_t>::uninit();
        let p = cf.as_ptr();
        unsafe {
            assert_eq!(byte_offset(p, addr_of!((*p).kind)), 0);
            assert_eq!(byte_offset(p, addr_of!((*p).reserved)), 4);
            assert_eq!(byte_offset(p, addr_of!((*p).source_seq)), 8);
            assert_eq!(byte_offset(p, addr_of!((*p).repair)), 16);
        }

        let ss = MaybeUninit::<serval_stream_decoder_stats_t>::uninit();
        let p = ss.as_ptr();
        unsafe {
            assert_eq!(byte_offset(p, addr_of!((*p).source_received)), 0);
            assert_eq!(byte_offset(p, addr_of!((*p).repairs_received)), 8);
            assert_eq!(byte_offset(p, addr_of!((*p).packets_recovered)), 16);
            assert_eq!(
                byte_offset(p, addr_of!((*p).stage1_chunk_cancellations)),
                24
            );
            assert_eq!(
                byte_offset(p, addr_of!((*p).stage2_chunk_cancellations)),
                32
            );
            assert_eq!(byte_offset(p, addr_of!((*p).stage3_deg1_peels)), 40);
            assert_eq!(
                byte_offset(p, addr_of!((*p).stage3_dense_cauchy_solves)),
                48
            );
            assert_eq!(byte_offset(p, addr_of!((*p).stage3_staircase_pivots)), 56);
            assert_eq!(byte_offset(p, addr_of!((*p).singular_holds)), 64);
        }
    }
}
