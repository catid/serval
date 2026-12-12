# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Optional zero-dependency Python ctypes bindings for Serval (cheetah-rateless).

Provides idiomatic Python wrappers around the C99 FFI (``include/serval/serval_c.h``):
  - **Mode 1:** Horizon-free exact-MDS block fountain (:class:`FountainEncoder`, :class:`FountainDecoder`)
  - **Mode 2:** Zero-delay causal sliding-window FEC (:class:`StreamEncoder`, :class:`StreamDecoder`)
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional, Union

from ._ffi import (
    SERVAL_C_ABI_VERSION,
    SERVAL_FOUNTAIN_AUTO_THRESHOLD,
    SERVAL_FOUNTAIN_HEADER_BYTES,
    SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES,
    SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES,
    SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES,
    SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES,
    SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES,
    SERVAL_FOUNTAIN_INVALID_COORD,
    SERVAL_FOUNTAIN_MAX_K,
    SERVAL_MAX_THREADS,
    SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES,
    SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN,
    SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES,
    SERVAL_STREAM_FRAME_SHORT_MAX_BYTES,
    SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW,
    SERVAL_STREAM_FRAME_SHORT_MIN_BYTES,
    SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES,
    SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES,
    SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES,
    SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES,
    SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES,
    SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN,
    SERVAL_STREAM_MAX_ACTIVE_REPAIRS,
    SERVAL_STREAM_MAX_CHUNK_SIZE,
    SERVAL_STREAM_MAX_WINDOW,
    SERVAL_STREAM_MIN_CHUNK_SIZE,
    SERVAL_STREAM_MIN_WINDOW,
    SERVAL_STREAM_REPAIR_FLAG_GF32,
    SERVAL_STREAM_REPAIR_HEADER_BYTES,
    FountainCachePolicy,
    FountainDecodeRegime,
    IsaLevel,
    RandomRepairIndexMode,
    StreamChunkSchedule,
    StreamCompactFrameKind,
    StreamParityField,
    ThreadPool,
    Tier,
    check_uint32,
    get_library,
    load_library as _load_library_impl,
)
from .errors import (
    ServalBadAlignmentError,
    ServalCapacityExceededError,
    ServalClosedError,
    ServalDuplicatePacketError,
    ServalError,
    ServalInternalError,
    ServalInvalidArgumentError,
    ServalInvalidSizeError,
    ServalLibraryError,
    ServalNeedMorePacketsError,
    ServalOutOfMemoryError,
    ServalUnsupportedError,
    ServalWorkspaceTooSmallError,
    Status,
)
from .fountain import (
    FountainConfig,
    FountainDecodePlan,
    FountainDecoder,
    FountainDecodeStats,
    FountainEncoder,
    FountainPacketHeader,
    FountainRandomRepairIndex,
    fountain_decode_block,
    fountain_decode_block_flat_into,
    fountain_decode_block_into,
    fountain_decode_block_scratch_bytes,
    fountain_decode_plan_init_scratch_bytes,
    fountain_decode_plan_stripe_scratch_bytes,
    fountain_decode_plan_workspace_bytes,
    fountain_decoder_verify_extra_scratch_bytes,
    fountain_domain_size,
    fountain_encoder_const_emit_batch_scratch_bytes,
    fountain_encoder_const_emit_scratch_bytes,
    fountain_encoder_const_emit_set_scratch_bytes,
    fountain_encoder_emit_scratch_bytes,
    fountain_encoder_workspace_bytes,
    fountain_is_source_packet,
    fountain_is_valid_packet_id,
    fountain_max_repair_count,
    fountain_max_repair_wire_bytes,
    fountain_packet_id_to_coord,
    fountain_packet_tier,
    fountain_packet_wire_bytes,
    fountain_random_repair_index_emit_scratch_bytes,
    fountain_random_repair_index_init_scratch_bytes,
    fountain_random_repair_index_workspace_bytes,
    fountain_repair_coord,
    fountain_repair_packet_id,
    fountain_repair_wire_bytes_for_index,
    random_repair_index_mode_name,
)
from .stream import (
    RecoveredPacket,
    RepairHeader,
    StreamCompactFrame,
    StreamConfig,
    StreamDecoder,
    StreamDecoderStats,
    StreamEncoder,
    StreamRelativeFrame,
    StreamShortFrame,
    stream_repair_wire_bytes,
)

__version__ = "0.1.0"


def load_library(path: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Explicitly load ``libserval`` from ``path`` (or default discovery) and return its path.

    Returns the resolved filesystem path for explicit, environment-variable, and
    repository-build loads, or the dynamic linker SONAME when resolved via system search.
    Existing handles remain pinned to the shared library instance that created them.
    """
    return _load_library_impl(path).path


def abi_version() -> int:
    """Return the runtime C ABI version exported by ``libserval``."""
    return int(get_library().serval_abi_version())


def version() -> str:
    """Return the native Serval library version string."""
    raw = get_library().serval_version_string()
    return raw.decode("utf-8", errors="replace") if raw else ""


def active_isa() -> IsaLevel:
    """Return the currently active runtime SIMD :class:`IsaLevel`."""
    return IsaLevel(int(get_library().serval_active_isa()))


def host_max_isa() -> IsaLevel:
    """Return the highest SIMD :class:`IsaLevel` supported by the host CPU & OS."""
    return IsaLevel(int(get_library().serval_host_max_isa()))


def active_isa_name() -> str:
    """Return the human-readable name of the currently active SIMD ISA."""
    raw = get_library().serval_active_isa_name()
    return raw.decode("utf-8", errors="replace") if raw else "Unknown"


def host_max_isa_name() -> str:
    """Return the human-readable name of the highest host-supported SIMD ISA."""
    raw = get_library().serval_host_max_isa_name()
    return raw.decode("utf-8", errors="replace") if raw else "Unknown"


def isa_name(isa: Union[IsaLevel, int]) -> str:
    """Return the native name string for an :class:`IsaLevel`."""
    val = check_uint32(isa, "isa")
    raw = get_library().serval_isa_name(val)
    return raw.decode("utf-8", errors="replace") if raw else "Unknown"


def isa_supported(isa: Union[IsaLevel, int]) -> bool:
    """Return ``True`` iff the host CPU & OS safely support executing ``isa``."""
    val = check_uint32(isa, "isa")
    return bool(get_library().serval_isa_supported(val))


def has_forced_isa() -> bool:
    """Return ``True`` iff a process-global forced ISA override is active."""
    return bool(get_library().serval_has_forced_isa())


def set_forced_isa(isa: Union[IsaLevel, int]) -> None:
    """Override the process-global active SIMD ISA (quiescent test/benchmark hook ONLY).

    WARNING -- NOT THREAD-SAFE to use concurrently with native work: this changes the
    process-global SIMD dispatch used by every handle. Per ``serval_c.h``, callers MUST
    guarantee process-wide quiescence: no encode/decode/emit call may be in flight on
    ANY handle, in ANY thread (Python or native, including handles owned by other code
    in the same process) while the override changes. Per-handle locks do NOT provide
    this, and the GIL is released during native calls (same contract as the Go
    ``SetForcedISA`` and Rust bindings).
    Raises :class:`ServalInvalidArgumentError` on unknown enum values or
    :class:`ServalUnsupportedError` if the host lacks ``isa``.
    """
    val = check_uint32(isa, "isa")
    lib = get_library()
    st = lib.serval_set_forced_isa(val)
    lib.check(st, "set_forced_isa")


def clear_forced_isa() -> None:
    """Clear any process-global forced ISA override (quiescent test/benchmark hook ONLY).

    WARNING -- NOT THREAD-SAFE: same process-wide quiescence contract as
    :func:`set_forced_isa` (no native encode/decode/emit call in flight on any handle or
    thread while the override changes).
    """
    get_library().serval_clear_forced_isa()


@contextmanager
def scoped_isa_override(isa: Union[IsaLevel, int]) -> Iterator[IsaLevel]:
    """Temporarily force a process-global SIMD ISA for single-threaded parity tests.

    Saves both prior ``has_forced_isa()`` and ``active_isa()`` before applying
    ``isa``, and restores the exact previous override state on exit. Callers MUST
    ensure process-wide quiescence while entering/exiting this context manager.
    """
    lib = get_library()
    val = check_uint32(isa, "isa")
    had_prev = bool(lib.serval_has_forced_isa())
    prev_isa = int(lib.serval_active_isa())
    # Restoration guard starts BEFORE the setter: an interrupt on the setter's successful
    # return can never leave the process-global override changed (restoring an unchanged
    # prior state is harmless if the setter failed).
    try:
        st = lib.serval_set_forced_isa(val)
        lib.check(st, "scoped_isa_override")
        yield IsaLevel(int(lib.serval_active_isa()))
    finally:
        if had_prev:
            lib.serval_set_forced_isa(prev_isa)
        else:
            lib.serval_clear_forced_isa()


__all__ = [
    "__version__",
    # Constants
    "SERVAL_C_ABI_VERSION",
    "SERVAL_MAX_THREADS",
    "SERVAL_FOUNTAIN_MAX_K",
    "SERVAL_FOUNTAIN_AUTO_THRESHOLD",
    "SERVAL_FOUNTAIN_INVALID_COORD",
    "SERVAL_FOUNTAIN_HEADER_BYTES",
    "SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES",
    "SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES",
    "SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES",
    "SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES",
    "SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES",
    "SERVAL_STREAM_MIN_WINDOW",
    "SERVAL_STREAM_MAX_WINDOW",
    "SERVAL_STREAM_MIN_CHUNK_SIZE",
    "SERVAL_STREAM_MAX_CHUNK_SIZE",
    "SERVAL_STREAM_MAX_ACTIVE_REPAIRS",
    "SERVAL_STREAM_REPAIR_FLAG_GF32",
    "SERVAL_STREAM_REPAIR_HEADER_BYTES",
    "SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES",
    "SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES",
    "SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES",
    "SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES",
    "SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES",
    "SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES",
    "SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN",
    "SERVAL_STREAM_FRAME_SHORT_MIN_BYTES",
    "SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES",
    "SERVAL_STREAM_FRAME_SHORT_MAX_BYTES",
    "SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW",
    "SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES",
    "SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES",
    "SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES",
    "SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES",
    "SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES",
    "SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES",
    "SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN",
    # Enums & Errors
    "Status",
    "Tier",
    "IsaLevel",
    "FountainDecodeRegime",
    "FountainCachePolicy",
    "RandomRepairIndexMode",
    "StreamParityField",
    "StreamChunkSchedule",
    "StreamCompactFrameKind",
    "ServalError",
    "ServalNeedMorePacketsError",
    "ServalInvalidArgumentError",
    "ServalInvalidSizeError",
    "ServalBadAlignmentError",
    "ServalWorkspaceTooSmallError",
    "ServalOutOfMemoryError",
    "ServalCapacityExceededError",
    "ServalDuplicatePacketError",
    "ServalUnsupportedError",
    "ServalInternalError",
    "ServalClosedError",
    "ServalLibraryError",
    # Library & Introspection
    "load_library",
    "abi_version",
    "version",
    "active_isa",
    "host_max_isa",
    "active_isa_name",
    "host_max_isa_name",
    "isa_name",
    "isa_supported",
    "has_forced_isa",
    "set_forced_isa",
    "clear_forced_isa",
    "scoped_isa_override",
    # Shared Thread Pool
    "ThreadPool",
    # Mode 1
    "FountainConfig",
    "FountainDecodeStats",
    "FountainPacketHeader",
    "FountainEncoder",
    "FountainRandomRepairIndex",
    "FountainDecoder",
    "FountainDecodePlan",
    "fountain_domain_size",
    "fountain_max_repair_count",
    "fountain_is_source_packet",
    "fountain_is_valid_packet_id",
    "fountain_repair_packet_id",
    "fountain_repair_coord",
    "fountain_packet_id_to_coord",
    "fountain_packet_tier",
    "fountain_max_repair_wire_bytes",
    "fountain_packet_wire_bytes",
    "fountain_repair_wire_bytes_for_index",
    "fountain_encoder_workspace_bytes",
    "fountain_encoder_emit_scratch_bytes",
    "fountain_encoder_const_emit_scratch_bytes",
    "fountain_encoder_const_emit_batch_scratch_bytes",
    "fountain_encoder_const_emit_set_scratch_bytes",
    "random_repair_index_mode_name",
    "fountain_random_repair_index_workspace_bytes",
    "fountain_random_repair_index_init_scratch_bytes",
    "fountain_random_repair_index_emit_scratch_bytes",
    "fountain_decoder_verify_extra_scratch_bytes",
    "fountain_decode_block_scratch_bytes",
    "fountain_decode_block",
    "fountain_decode_block_into",
    "fountain_decode_block_flat_into",
    "fountain_decode_plan_workspace_bytes",
    "fountain_decode_plan_init_scratch_bytes",
    "fountain_decode_plan_stripe_scratch_bytes",
    # Mode 2
    "StreamConfig",
    "RepairHeader",
    "StreamCompactFrame",
    "StreamShortFrame",
    "StreamRelativeFrame",
    "RecoveredPacket",
    "StreamDecoderStats",
    "StreamEncoder",
    "StreamDecoder",
    "stream_repair_wire_bytes",
]
