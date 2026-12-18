"""Low-level ctypes bindings for Serval (SERVAL_1.0, exact 107 C99 exports)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

SERVAL_C_ABI_VERSION = 1
SERVAL_MAX_THREADS = 128
SERVAL_STREAM_MIN_WINDOW = 16
SERVAL_STREAM_MAX_WINDOW = 16_384
SERVAL_STREAM_REPAIR_FLAG_GF32 = 0x0001
SERVAL_STREAM_REPAIR_HEADER_BYTES = 32
SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES = 14
SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES = 7
SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES = 14
SERVAL_STREAM_FRAME_SHORT_MAX_BYTES = 14
SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES = 7
SERVAL_V2_ISA_AUTO = 0xFFFFFFFF

RECOVER_CB_TYPE = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t
)


class ServalStreamConfig(ctypes.Structure):
    _fields_ = [
        ("packet_bytes", ctypes.c_size_t),
        ("window_size", ctypes.c_uint32),
        ("parity_field", ctypes.c_uint32),
        ("chunk_schedule", ctypes.c_uint32),
        ("max_chunk_size", ctypes.c_uint32),
        ("key_seed", ctypes.c_uint32),
        ("decoder_history_windows", ctypes.c_uint32),
        ("decoder_max_active_repairs", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
    ]


class ServalStreamRepairHeader(ctypes.Structure):
    _fields_ = [
        ("win_start", ctypes.c_uint64),
        ("win_end_exclusive", ctypes.c_uint64),
        ("repair_seq", ctypes.c_uint64),
        ("repair_coord", ctypes.c_uint32),
        ("flags", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
    ]


class ServalStreamCompactFrame(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("source_seq", ctypes.c_uint64),
        ("repair", ServalStreamRepairHeader),
    ]


class ServalStreamDecoderStats(ctypes.Structure):
    _fields_ = [
        ("source_received", ctypes.c_uint64),
        ("repairs_received", ctypes.c_uint64),
        ("packets_recovered", ctypes.c_uint64),
        ("stage1_chunk_cancellations", ctypes.c_uint64),
        ("stage2_chunk_cancellations", ctypes.c_uint64),
        ("stage3_deg1_peels", ctypes.c_uint64),
        ("stage3_dense_cauchy_solves", ctypes.c_uint64),
        ("stage3_staircase_pivots", ctypes.c_uint64),
        ("singular_holds", ctypes.c_uint64),
    ]


class ServalV2Options(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("profile", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("w", ctypes.c_uint32),
        ("packet_bytes", ctypes.c_uint32),
        ("stripe_group_count", ctypes.c_uint32),
        ("u_cap", ctypes.c_uint32),
        ("v_max", ctypes.c_uint32),
        ("reorder_capacity", ctypes.c_uint32),
        ("pending_capacity", ctypes.c_uint32),
        ("role", ctypes.c_uint32),
        ("isa", ctypes.c_uint32),
        ("coding_law", ctypes.c_uint32),
        ("attempt", ctypes.c_uint32),
        ("session_epoch", ctypes.c_uint64),
        ("block_id", ctypes.c_uint64),
        ("source_id", ctypes.c_uint64),
        ("repair_id", ctypes.c_uint64),
        ("code_seed", ctypes.c_uint8 * 32),
        ("reserved", ctypes.c_uint8 * 32),
    ]


# Runtime ABI layout assertions matching include/serval/serval_c.h.
assert ctypes.sizeof(ServalStreamConfig) == ctypes.sizeof(ctypes.c_size_t) + 32
assert ctypes.sizeof(ServalStreamRepairHeader) == 32
assert ctypes.sizeof(ServalStreamCompactFrame) == 48
assert ctypes.sizeof(ServalStreamDecoderStats) == 72
class ServalUepDecoderStats(ctypes.Structure):
    _fields_ = [
        ("early_out_zero_unknown", ctypes.c_uint64),
        ("dependent_repairs", ctypes.c_uint64),
        ("inconsistent_rejected", ctypes.c_uint64),
        ("poisoned_pivots_evicted", ctypes.c_uint64),
        ("late_packets_dropped", ctypes.c_uint64),
        ("delivery_overflows", ctypes.c_uint64),
        ("projected_vars", ctypes.c_uint64),
        ("schur_h_early_recoveries", ctypes.c_uint64),
        ("total_recoveries", ctypes.c_uint64),
        ("active_vars", ctypes.c_uint32),
        ("active_pivots", ctypes.c_uint32),
        ("pending_deliveries", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


assert ctypes.sizeof(ServalV2Options) == 160
assert ServalV2Options.code_seed.offset == 96
assert ServalV2Options.reserved.offset == 128
assert ctypes.sizeof(ServalUepDecoderStats) == 88


def _find_library_path() -> Path:
    env_lib = os.environ.get("SERVAL_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
        raise FileNotFoundError(f"SERVAL_LIB={p} does not exist")

    pkg_dir = Path(__file__).resolve().parent
    for pattern in ("_libserval*.so", "_libserval*.dylib", "_libserval*.pyd"):
        matches = sorted(pkg_dir.glob(pattern))
        if matches:
            return matches[0]

    raise RuntimeError(
        "Serval native library not found in serval/. "
        "Run `python3 setup.py build_ext --inplace` (or set SERVAL_LIB)."
    )


def load_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_find_library_path()))

    c_vp = ctypes.c_void_p
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_u8 = ctypes.c_uint8
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_sz = ctypes.c_size_t
    c_int = ctypes.c_int
    c_charp = ctypes.c_char_p

    p_cfg = ctypes.POINTER(ServalStreamConfig)
    p_hdr = ctypes.POINTER(ServalStreamRepairHeader)
    p_frm = ctypes.POINTER(ServalStreamCompactFrame)
    p_st = ctypes.POINTER(ServalStreamDecoderStats)
    p_v2 = ctypes.POINTER(ServalV2Options)
    p_uep_st = ctypes.POINTER(ServalUepDecoderStats)

    # 1-16: Common, ISA & Shared Thread Pool
    lib.serval_abi_version.argtypes = []
    lib.serval_abi_version.restype = c_u32
    lib.serval_version_string.argtypes = []
    lib.serval_version_string.restype = c_charp
    lib.serval_status_string.argtypes = [c_i32]
    lib.serval_status_string.restype = c_charp
    lib.serval_tier_name.argtypes = [c_u32]
    lib.serval_tier_name.restype = c_charp
    lib.serval_isa_name.argtypes = [c_u32]
    lib.serval_isa_name.restype = c_charp
    lib.serval_active_isa.argtypes = []
    lib.serval_active_isa.restype = c_u32
    lib.serval_host_max_isa.argtypes = []
    lib.serval_host_max_isa.restype = c_u32
    lib.serval_active_isa_name.argtypes = []
    lib.serval_active_isa_name.restype = c_charp
    lib.serval_host_max_isa_name.argtypes = []
    lib.serval_host_max_isa_name.restype = c_charp
    lib.serval_isa_supported.argtypes = [c_u32]
    lib.serval_isa_supported.restype = c_int
    lib.serval_set_forced_isa.argtypes = [c_u32]
    lib.serval_set_forced_isa.restype = c_i32
    lib.serval_clear_forced_isa.argtypes = []
    lib.serval_clear_forced_isa.restype = None
    lib.serval_has_forced_isa.argtypes = []
    lib.serval_has_forced_isa.restype = c_int
    lib.serval_thread_pool_create.argtypes = [c_u32, ctypes.POINTER(c_vp)]
    lib.serval_thread_pool_create.restype = c_i32
    lib.serval_thread_pool_destroy.argtypes = [c_vp]
    lib.serval_thread_pool_destroy.restype = c_i32
    lib.serval_thread_pool_num_threads.argtypes = [c_vp]
    lib.serval_thread_pool_num_threads.restype = c_u32

    # 17-44: v1 Mode 2 Helpers & Framing
    lib.serval_stream_config_default.argtypes = [p_cfg]
    lib.serval_stream_config_default.restype = None
    lib.serval_stream_repair_wire_bytes.argtypes = [c_sz, c_u32]
    lib.serval_stream_repair_wire_bytes.restype = c_sz
    lib.serval_stream_repair_header_serialize.argtypes = [p_hdr, c_vp, c_sz]
    lib.serval_stream_repair_header_serialize.restype = c_i32
    lib.serval_stream_repair_header_deserialize.argtypes = [c_vp, c_sz, p_hdr]
    lib.serval_stream_repair_header_deserialize.restype = c_i32
    lib.serval_stream_repair_header_is_canonical_anchored.argtypes = [p_hdr]
    lib.serval_stream_repair_header_is_canonical_anchored.restype = c_int
    lib.serval_stream_repair_header_compact_size.argtypes = [p_hdr]
    lib.serval_stream_repair_header_compact_size.restype = c_sz
    lib.serval_stream_repair_header_serialize_compact.argtypes = [p_hdr, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_repair_header_serialize_compact.restype = c_i32
    lib.serval_stream_repair_header_deserialize_compact.argtypes = [c_vp, c_sz, p_hdr, ctypes.POINTER(c_sz)]
    lib.serval_stream_repair_header_deserialize_compact.restype = c_i32
    lib.serval_stream_repair_header_relative_size.argtypes = [p_hdr]
    lib.serval_stream_repair_header_relative_size.restype = c_sz
    lib.serval_stream_repair_header_serialize_relative.argtypes = [p_hdr, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_repair_header_serialize_relative.restype = c_i32
    lib.serval_stream_repair_header_deserialize_relative.argtypes = [
        c_vp, c_sz, c_u64, c_u64, p_hdr, ctypes.POINTER(c_sz),
    ]
    lib.serval_stream_repair_header_deserialize_relative.restype = c_i32
    lib.serval_stream_compact_frame_size_from_prefix.argtypes = [c_vp, c_sz]
    lib.serval_stream_compact_frame_size_from_prefix.restype = c_sz
    lib.serval_stream_compact_frame_source_size.argtypes = [c_u64]
    lib.serval_stream_compact_frame_source_size.restype = c_sz
    lib.serval_stream_compact_frame_serialize_source.argtypes = [c_u64, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_compact_frame_serialize_source.restype = c_i32
    lib.serval_stream_compact_frame_serialize_repair.argtypes = [p_hdr, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_compact_frame_serialize_repair.restype = c_i32
    lib.serval_stream_compact_frame_deserialize.argtypes = [c_vp, c_sz, p_frm, ctypes.POINTER(c_sz)]
    lib.serval_stream_compact_frame_deserialize.restype = c_i32
    lib.serval_stream_short_frame_size_from_prefix.argtypes = [c_vp, c_sz]
    lib.serval_stream_short_frame_size_from_prefix.restype = c_sz
    lib.serval_stream_short_frame_source_size.argtypes = [c_u64]
    lib.serval_stream_short_frame_source_size.restype = c_sz
    lib.serval_stream_short_frame_repair_size.argtypes = [p_hdr]
    lib.serval_stream_short_frame_repair_size.restype = c_sz
    lib.serval_stream_short_frame_serialize_source.argtypes = [c_u64, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_short_frame_serialize_source.restype = c_i32
    lib.serval_stream_short_frame_serialize_repair.argtypes = [p_hdr, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_short_frame_serialize_repair.restype = c_i32
    lib.serval_stream_short_frame_deserialize.argtypes = [c_vp, c_sz, p_frm, ctypes.POINTER(c_sz)]
    lib.serval_stream_short_frame_deserialize.restype = c_i32
    lib.serval_stream_relative_frame_size_from_prefix.argtypes = [c_vp, c_sz]
    lib.serval_stream_relative_frame_size_from_prefix.restype = c_sz
    lib.serval_stream_relative_frame_source_size.argtypes = [c_u64]
    lib.serval_stream_relative_frame_source_size.restype = c_sz
    lib.serval_stream_relative_frame_repair_size.argtypes = [p_hdr]
    lib.serval_stream_relative_frame_repair_size.restype = c_sz
    lib.serval_stream_relative_frame_serialize_source.argtypes = [c_u64, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_relative_frame_serialize_source.restype = c_i32
    lib.serval_stream_relative_frame_serialize_repair.argtypes = [p_hdr, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_relative_frame_serialize_repair.restype = c_i32
    lib.serval_stream_relative_frame_deserialize.argtypes = [
        c_vp, c_sz, c_u64, c_u64, p_frm, ctypes.POINTER(c_sz),
    ]
    lib.serval_stream_relative_frame_deserialize.restype = c_i32

    # 45-61: v1 Stream Encoder
    lib.serval_stream_encoder_create.argtypes = [p_cfg, ctypes.POINTER(c_vp)]
    lib.serval_stream_encoder_create.restype = c_i32
    lib.serval_stream_encoder_create_with_pool.argtypes = [p_cfg, c_vp, ctypes.POINTER(c_vp)]
    lib.serval_stream_encoder_create_with_pool.restype = c_i32
    lib.serval_stream_encoder_destroy.argtypes = [c_vp]
    lib.serval_stream_encoder_destroy.restype = c_i32
    lib.serval_stream_encoder_reset.argtypes = [c_vp, p_cfg]
    lib.serval_stream_encoder_reset.restype = c_i32
    lib.serval_stream_encoder_add_source_packet.argtypes = [c_vp, c_u64, c_vp, c_sz]
    lib.serval_stream_encoder_add_source_packet.restype = c_i32
    lib.serval_stream_encoder_advance_window.argtypes = [c_vp, c_u64]
    lib.serval_stream_encoder_advance_window.restype = c_i32
    lib.serval_stream_encoder_emit_repair.argtypes = [c_vp, c_vp, c_sz, p_hdr]
    lib.serval_stream_encoder_emit_repair.restype = c_i32
    lib.serval_stream_encoder_emit_repair_batch.argtypes = [
        c_vp, c_u32, ctypes.POINTER(c_vp), ctypes.POINTER(c_sz), p_hdr,
    ]
    lib.serval_stream_encoder_emit_repair_batch.restype = c_i32
    lib.serval_stream_encoder_emit_repair_batch_contiguous.argtypes = [
        c_vp, c_u32, c_vp, c_sz, c_sz, p_hdr,
    ]
    lib.serval_stream_encoder_emit_repair_batch_contiguous.restype = c_i32
    lib.serval_stream_encoder_packet_bytes.argtypes = [c_vp]
    lib.serval_stream_encoder_packet_bytes.restype = c_sz
    lib.serval_stream_encoder_repair_wire_bytes.argtypes = [c_vp]
    lib.serval_stream_encoder_repair_wire_bytes.restype = c_sz
    lib.serval_stream_encoder_window_size.argtypes = [c_vp]
    lib.serval_stream_encoder_window_size.restype = c_u32
    lib.serval_stream_encoder_window_start.argtypes = [c_vp]
    lib.serval_stream_encoder_window_start.restype = c_u64
    lib.serval_stream_encoder_window_end_exclusive.argtypes = [c_vp]
    lib.serval_stream_encoder_window_end_exclusive.restype = c_u64
    lib.serval_stream_encoder_active_window_count.argtypes = [c_vp]
    lib.serval_stream_encoder_active_window_count.restype = c_u32
    lib.serval_stream_encoder_next_repair_seq.argtypes = [c_vp]
    lib.serval_stream_encoder_next_repair_seq.restype = c_u64
    lib.serval_stream_encoder_num_threads.argtypes = [c_vp]
    lib.serval_stream_encoder_num_threads.restype = c_u32

    # 62-83: v1 Stream Decoder
    lib.serval_stream_decoder_create.argtypes = [p_cfg, c_vp, c_vp, ctypes.POINTER(c_vp)]
    lib.serval_stream_decoder_create.restype = c_i32
    lib.serval_stream_decoder_create_with_pool.argtypes = [p_cfg, c_vp, c_vp, c_vp, ctypes.POINTER(c_vp)]
    lib.serval_stream_decoder_create_with_pool.restype = c_i32
    lib.serval_stream_decoder_destroy.argtypes = [c_vp]
    lib.serval_stream_decoder_destroy.restype = c_i32
    lib.serval_stream_decoder_reset.argtypes = [c_vp, p_cfg, c_vp, c_vp]
    lib.serval_stream_decoder_reset.restype = c_i32
    lib.serval_stream_decoder_set_recover_callback.argtypes = [c_vp, c_vp, c_vp]
    lib.serval_stream_decoder_set_recover_callback.restype = c_i32
    lib.serval_stream_decoder_set_verify_wire_consistency.argtypes = [c_vp, c_u8]
    lib.serval_stream_decoder_set_verify_wire_consistency.restype = c_i32
    lib.serval_stream_decoder_get_verify_wire_consistency.argtypes = [c_vp]
    lib.serval_stream_decoder_get_verify_wire_consistency.restype = c_int
    lib.serval_stream_decoder_add_source_packet.argtypes = [c_vp, c_u64, c_vp, c_sz]
    lib.serval_stream_decoder_add_source_packet.restype = c_i32
    lib.serval_stream_decoder_add_repair_packet.argtypes = [c_vp, p_hdr, c_vp, c_sz]
    lib.serval_stream_decoder_add_repair_packet.restype = c_i32
    lib.serval_stream_decoder_add_repair_batch.argtypes = [
        c_vp, p_hdr, ctypes.POINTER(c_vp), ctypes.POINTER(c_sz), c_u32,
    ]
    lib.serval_stream_decoder_add_repair_batch.restype = c_i32
    lib.serval_stream_decoder_add_repair_batch_contiguous.argtypes = [
        c_vp, p_hdr, c_vp, c_sz, c_sz, c_u32,
    ]
    lib.serval_stream_decoder_add_repair_batch_contiguous.restype = c_i32
    lib.serval_stream_decoder_recovered_count.argtypes = [c_vp]
    lib.serval_stream_decoder_recovered_count.restype = c_sz
    lib.serval_stream_decoder_pop_recovered.argtypes = [
        c_vp, ctypes.POINTER(c_u64), c_vp, c_sz, ctypes.POINTER(c_sz),
    ]
    lib.serval_stream_decoder_pop_recovered.restype = c_i32
    lib.serval_stream_decoder_has_source_packet.argtypes = [c_vp, c_u64]
    lib.serval_stream_decoder_has_source_packet.restype = c_int
    lib.serval_stream_decoder_copy_source_packet.argtypes = [
        c_vp, c_u64, c_vp, c_sz, ctypes.POINTER(c_sz),
    ]
    lib.serval_stream_decoder_copy_source_packet.restype = c_i32
    lib.serval_stream_decoder_packet_bytes.argtypes = [c_vp]
    lib.serval_stream_decoder_packet_bytes.restype = c_sz
    lib.serval_stream_decoder_repair_wire_bytes.argtypes = [c_vp]
    lib.serval_stream_decoder_repair_wire_bytes.restype = c_sz
    lib.serval_stream_decoder_window_size.argtypes = [c_vp]
    lib.serval_stream_decoder_window_size.restype = c_u32
    lib.serval_stream_decoder_active_equation_count.argtypes = [c_vp]
    lib.serval_stream_decoder_active_equation_count.restype = c_u32
    lib.serval_stream_decoder_unresolved_erasure_count.argtypes = [c_vp]
    lib.serval_stream_decoder_unresolved_erasure_count.restype = c_u32
    lib.serval_stream_decoder_stats.argtypes = [c_vp, p_st]
    lib.serval_stream_decoder_stats.restype = c_i32
    lib.serval_stream_decoder_num_threads.argtypes = [c_vp]
    lib.serval_stream_decoder_num_threads.restype = c_u32

    # 84-98: Serval v2 Streaming (R4/R6/T32)
    lib.serval_wire_profile_name.argtypes = [c_u32]
    lib.serval_wire_profile_name.restype = c_charp
    lib.serval_stream_v2_config_default.argtypes = [p_v2, c_u32]
    lib.serval_stream_v2_config_default.restype = c_i32
    lib.serval_stream_v2_encoder_workspace_bytes.argtypes = [p_v2, ctypes.POINTER(c_sz)]
    lib.serval_stream_v2_encoder_workspace_bytes.restype = c_i32
    lib.serval_stream_v2_encoder_create.argtypes = [p_v2, c_vp, c_sz, ctypes.POINTER(c_vp)]
    lib.serval_stream_v2_encoder_create.restype = c_i32
    lib.serval_stream_v2_encoder_reset.argtypes = [c_vp, c_u64]
    lib.serval_stream_v2_encoder_reset.restype = c_i32
    lib.serval_stream_v2_encoder_destroy.argtypes = [c_vp]
    lib.serval_stream_v2_encoder_destroy.restype = None
    lib.serval_stream_v2_encoder_add_source.argtypes = [c_vp, c_u64, c_vp, c_sz]
    lib.serval_stream_v2_encoder_add_source.restype = c_i32
    lib.serval_stream_v2_encoder_emit_repair.argtypes = [c_vp, c_u64, c_vp, c_sz, ctypes.POINTER(c_sz)]
    lib.serval_stream_v2_encoder_emit_repair.restype = c_i32
    lib.serval_stream_v2_decoder_workspace_bytes.argtypes = [p_v2, ctypes.POINTER(c_sz)]
    lib.serval_stream_v2_decoder_workspace_bytes.restype = c_i32
    lib.serval_stream_v2_decoder_create.argtypes = [p_v2, c_vp, c_sz, ctypes.POINTER(c_vp)]
    lib.serval_stream_v2_decoder_create.restype = c_i32
    lib.serval_stream_v2_decoder_reset.argtypes = [c_vp, c_u64]
    lib.serval_stream_v2_decoder_reset.restype = c_i32
    lib.serval_stream_v2_decoder_destroy.argtypes = [c_vp]
    lib.serval_stream_v2_decoder_destroy.restype = None
    lib.serval_stream_v2_decoder_add_source.argtypes = [c_vp, c_u64, c_vp, c_sz]
    lib.serval_stream_v2_decoder_add_source.restype = c_i32
    lib.serval_stream_v2_decoder_add_repair.argtypes = [c_vp, c_u64, c_u64, c_vp, c_sz]
    lib.serval_stream_v2_decoder_add_repair.restype = c_i32
    lib.serval_stream_v2_decoder_pop_recovered.argtypes = [
        c_vp, ctypes.POINTER(c_u64), c_vp, c_sz, ctypes.POINTER(c_sz),
    ]
    lib.serval_stream_v2_decoder_pop_recovered.restype = c_i32

    # 99-107: Serval v2 First-Class Unequal Error Protection (STREAM_UEP)
    lib.serval_stream_v2_uep_config_default.argtypes = [p_v2, c_u32]
    lib.serval_stream_v2_uep_config_default.restype = c_i32
    lib.serval_stream_v2_uep_pack_repair_ord.argtypes = [
        c_u32, c_u32, c_u8, ctypes.c_uint16, ctypes.POINTER(c_u64),
    ]
    lib.serval_stream_v2_uep_pack_repair_ord.restype = c_i32
    lib.serval_stream_v2_uep_repair_max_wire_bytes.argtypes = [p_v2, ctypes.POINTER(c_sz)]
    lib.serval_stream_v2_uep_repair_max_wire_bytes.restype = c_i32
    lib.serval_stream_v2_uep_encoder_add_source.argtypes = [c_vp, c_u64, c_u8, c_vp, c_sz]
    lib.serval_stream_v2_uep_encoder_add_source.restype = c_i32
    lib.serval_stream_v2_uep_encoder_emit_repair.argtypes = [
        c_vp, c_u32, c_u32, c_u8, ctypes.c_uint16, c_vp, c_sz, ctypes.POINTER(c_sz),
    ]
    lib.serval_stream_v2_uep_encoder_emit_repair.restype = c_i32
    lib.serval_stream_v2_uep_decoder_add_source.argtypes = [c_vp, c_u64, c_u8, c_vp, c_sz]
    lib.serval_stream_v2_uep_decoder_add_source.restype = c_i32
    lib.serval_stream_v2_uep_decoder_add_repair.argtypes = [c_vp, c_u32, c_u64, c_vp, c_sz]
    lib.serval_stream_v2_uep_decoder_add_repair.restype = c_i32
    lib.serval_stream_v2_uep_decoder_pop_recovered.argtypes = [
        c_vp, ctypes.POINTER(c_u64), ctypes.POINTER(c_u8), c_vp, c_sz, ctypes.POINTER(c_sz),
    ]
    lib.serval_stream_v2_uep_decoder_pop_recovered.restype = c_i32
    lib.serval_stream_v2_uep_decoder_stats.argtypes = [c_vp, p_uep_st]
    lib.serval_stream_v2_uep_decoder_stats.restype = c_i32

    # Aligned allocator helper for v2 workspaces
    lib.serval_py_aligned_alloc.argtypes = [c_sz, c_sz]
    lib.serval_py_aligned_alloc.restype = c_vp
    lib.serval_py_aligned_free.argtypes = [c_vp]
    lib.serval_py_aligned_free.restype = None

    _ = c_u8p  # referenced by RECOVER_CB_TYPE
    return lib
