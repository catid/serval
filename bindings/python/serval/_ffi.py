"""Low-level ctypes declarations for Serval (SERVAL_1.0, exact 21 C99 exports)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

SERVAL_AUTO = 0
SERVAL_NONE = 0xFFFFFFFF
SERVAL_ALIGNMENT_BYTES = 64


class CServalSpan(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("bytes", ctypes.c_size_t),
    ]


class CServalMutSpan(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("bytes", ctypes.c_size_t),
    ]


class CServalFrame(ctypes.Structure):
    _fields_ = [
        ("end", ctypes.c_uint64),
        ("bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class CServalPacket(ctypes.Structure):
    _fields_ = [
        ("seq", ctypes.c_uint64),
        ("bytes", ctypes.c_uint32),
        ("priority", ctypes.c_uint32),
    ]


class CServalRequest(ctypes.Structure):
    _fields_ = [
        ("scope", ctypes.c_uint32),
        ("span", ctypes.c_uint32),
        ("max_source_bytes", ctypes.c_uint32),
    ]


class CServalStreamParams(ctypes.Structure):
    _fields_ = [
        ("epoch", ctypes.c_uint64),
        ("window_packets", ctypes.c_uint32),
        ("max_packet_bytes", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("framing", ctypes.c_uint32),
        ("code_seed", ctypes.c_uint8 * 32),
    ]


class CServalDecoderLimits(ctypes.Structure):
    _fields_ = [
        ("max_active_erasures", ctypes.c_uint32),
        ("reorder_packets", ctypes.c_uint32),
        ("pending_repairs", ctypes.c_uint32),
        ("isa", ctypes.c_uint32),
        ("on_recovered", ctypes.c_void_p),
        ("user_context", ctypes.c_void_p),
    ]


class CServalPlan(ctypes.Structure):
    _fields_ = [
        ("encoder_workspace_bytes", ctypes.c_size_t),
        ("decoder_workspace_bytes", ctypes.c_size_t),
        ("max_repair_bytes", ctypes.c_size_t),
        ("window_packets", ctypes.c_uint32),
        ("max_packet_bytes", ctypes.c_uint32),
        ("resolved_mode", ctypes.c_uint32),
        ("framing", ctypes.c_uint32),
        ("max_active_erasures", ctypes.c_uint32),
        ("reorder_packets", ctypes.c_uint32),
        ("pending_repairs", ctypes.c_uint32),
        ("resolved_isa", ctypes.c_uint32),
    ]


class CServalStats(ctypes.Structure):
    _fields_ = [
        ("recovered", ctypes.c_uint64),
        ("dependent", ctypes.c_uint64),
        ("inconsistent", ctypes.c_uint64),
        ("expired", ctypes.c_uint64),
        ("projected", ctypes.c_uint64),
        ("pivots", ctypes.c_uint32),
        ("variables", ctypes.c_uint32),
        ("deferred", ctypes.c_uint32),
        ("queued", ctypes.c_uint32),
    ]


if ctypes.sizeof(CServalFrame) != 16:
    raise AssertionError(f"sizeof(CServalFrame)={ctypes.sizeof(CServalFrame)} != 16")
if ctypes.sizeof(CServalPacket) != 16:
    raise AssertionError(f"sizeof(CServalPacket)={ctypes.sizeof(CServalPacket)} != 16")
if ctypes.sizeof(CServalRequest) != 12:
    raise AssertionError(f"sizeof(CServalRequest)={ctypes.sizeof(CServalRequest)} != 12")
if ctypes.sizeof(CServalStreamParams) != 56:
    raise AssertionError(f"sizeof(CServalStreamParams)={ctypes.sizeof(CServalStreamParams)} != 56")
if ctypes.sizeof(CServalStats) != 56:
    raise AssertionError(f"sizeof(CServalStats)={ctypes.sizeof(CServalStats)} != 56")


def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_status = ctypes.c_int32

    lib.serval_version.argtypes = []
    lib.serval_version.restype = ctypes.c_char_p

    lib.serval_status_string.argtypes = [c_status]
    lib.serval_status_string.restype = ctypes.c_char_p

    lib.serval_active_isa.argtypes = []
    lib.serval_active_isa.restype = ctypes.c_uint32

    lib.serval_isa_supported.argtypes = [ctypes.c_uint32]
    lib.serval_isa_supported.restype = ctypes.c_int32

    lib.serval_plan.argtypes = [
        ctypes.POINTER(CServalStreamParams),
        ctypes.POINTER(CServalDecoderLimits),
        ctypes.POINTER(CServalPlan),
    ]
    lib.serval_plan.restype = c_status

    lib.serval_encoder_create.argtypes = [
        ctypes.POINTER(CServalStreamParams),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.serval_encoder_create.restype = c_status

    lib.serval_encoder_destroy.argtypes = [ctypes.c_void_p]
    lib.serval_encoder_destroy.restype = None

    lib.serval_encoder_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.serval_encoder_reset.restype = c_status

    lib.serval_encoder_add_source.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.serval_encoder_add_source.restype = c_status

    lib.serval_encoder_emit_repair.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CServalRequest),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(CServalFrame),
    ]
    lib.serval_encoder_emit_repair.restype = c_status

    lib.serval_encoder_emit_repair_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CServalRequest),
        ctypes.POINTER(CServalMutSpan),
        ctypes.c_size_t,
        ctypes.POINTER(CServalFrame),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.serval_encoder_emit_repair_batch.restype = c_status

    lib.serval_decoder_create.argtypes = [
        ctypes.POINTER(CServalStreamParams),
        ctypes.POINTER(CServalDecoderLimits),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.serval_decoder_create.restype = c_status

    lib.serval_decoder_destroy.argtypes = [ctypes.c_void_p]
    lib.serval_decoder_destroy.restype = None

    lib.serval_decoder_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.serval_decoder_reset.restype = c_status

    lib.serval_decoder_add_source.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.serval_decoder_add_source.restype = c_status

    lib.serval_decoder_add_repair.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.serval_decoder_add_repair.restype = c_status

    lib.serval_decoder_add_repair_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CServalSpan),
        ctypes.c_size_t,
        ctypes.POINTER(c_status),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.serval_decoder_add_repair_batch.restype = c_status

    lib.serval_decoder_peek_recovered.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CServalPacket),
    ]
    lib.serval_decoder_peek_recovered.restype = c_status

    lib.serval_decoder_pop_recovered.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(CServalPacket),
    ]
    lib.serval_decoder_pop_recovered.restype = c_status

    lib.serval_decoder_flush.argtypes = [ctypes.c_void_p]
    lib.serval_decoder_flush.restype = c_status

    lib.serval_decoder_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CServalStats),
    ]
    lib.serval_decoder_stats.restype = c_status

    return lib


def load_library() -> ctypes.CDLL:
    env_path = os.environ.get("SERVAL_LIB_PATH")
    if env_path:
        return _bind_signatures(ctypes.CDLL(env_path))

    here = Path(__file__).resolve().parent
    for pattern in ("_libserval*.so", "_libserval*.dylib", "_libserval*.pyd"):
        matches = sorted(here.glob(pattern))
        if matches:
            return _bind_signatures(ctypes.CDLL(str(matches[0])))

    repo_root = here.parent.parent.parent
    for cand in (
        repo_root / "build/libserval.so.1",
        repo_root / "build/libserval.so",
        repo_root / "build/libserval.dylib",
    ):
        if cand.is_file():
            return _bind_signatures(ctypes.CDLL(str(cand)))

    raise RuntimeError(
        "Could not locate Serval shared library (_libserval or SERVAL_LIB_PATH). "
        "Run `pip install -e bindings/python --no-build-isolation` or set SERVAL_LIB_PATH."
    )
