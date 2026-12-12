# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Private ctypes FFI bindings, library loader, handle lifecycle, and buffer pinning."""

from __future__ import annotations

import array
import atexit
import ctypes
import ctypes.util
import gc
import mmap
import os
import sys
import threading
import weakref
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

from .errors import (
    ServalClosedError,
    ServalInternalError,
    ServalInvalidArgumentError,
    ServalLibraryError,
    ServalOutOfMemoryError,
    ServalUnsupportedError,
    Status,
    raise_for_status,
)

# ============================================================================
# ABI Constants (exact match to include/serval/serval_c.h)
# ============================================================================

SERVAL_C_ABI_VERSION: int = 1
SERVAL_MAX_THREADS: int = 128

SERVAL_FOUNTAIN_MAX_K: int = 16777215
SERVAL_FOUNTAIN_AUTO_THRESHOLD: int = 0xFFFFFFFF
SERVAL_FOUNTAIN_INVALID_COORD: int = 1 << 32  # 4,294,967,296
SERVAL_FOUNTAIN_HEADER_BYTES: int = 16
SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES: int = 4
SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES: int = 16
SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES: int = 4
SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES: int = 6
SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES: int = 8

SERVAL_STREAM_MIN_WINDOW: int = 16
SERVAL_STREAM_MAX_WINDOW: int = 16384
SERVAL_STREAM_MIN_CHUNK_SIZE: int = 16
SERVAL_STREAM_MAX_CHUNK_SIZE: int = 256
SERVAL_STREAM_MAX_ACTIVE_REPAIRS: int = 65536
SERVAL_STREAM_REPAIR_FLAG_GF32: int = 0x0001
SERVAL_STREAM_REPAIR_HEADER_BYTES: int = 32
SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES: int = 8
SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES: int = 14
SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES: int = 5
SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES: int = 14
SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES: int = 6
SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES: int = 7
SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN: int = 262144
SERVAL_STREAM_FRAME_SHORT_MIN_BYTES: int = 2
SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES: int = 6
SERVAL_STREAM_FRAME_SHORT_MAX_BYTES: int = 14
SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW: int = 256
SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES: int = 2
SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES: int = 2
SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES: int = 5
SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES: int = 6
SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES: int = 7
SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES: int = 7
SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN: int = 32768

UINT8_MAX: int = 0xFF
UINT16_MAX: int = 0xFFFF
UINT32_MAX: int = 0xFFFFFFFF
UINT64_MAX: int = 0xFFFFFFFFFFFFFFFF
SIZE_MAX: int = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1

# ============================================================================
# Public Enums (fixed-width 32-bit unsigned on the C ABI)
# ============================================================================


class Tier(IntEnum):
    """Artin-Schreier field escalation tier (matches ``serval_tier_t``)."""

    INVALID = 0
    TIER8 = 1
    TIER16 = 2
    TIER32 = 3


class IsaLevel(IntEnum):
    """Runtime SIMD ISA backend (matches ``serval_isa_t``)."""

    SCALAR = 0
    NEON = 1
    SSSE3 = 2
    AVX128 = 3
    AVX2 = 4
    AVX2_GFNI = 5
    AVX512 = 6
    AVX512_GFNI = 7


class FountainDecodeRegime(IntEnum):
    """Mode 1 decoder algorithm selected for a block (matches ``serval_fountain_decode_regime_t``)."""

    NONE = 0
    ZERO_LOSS = 1
    REGIME_A_DIRECT = 2
    REGIME_A_RESIDUAL = 3
    REGIME_B_DENSE = 4
    REGIME_C_SPARSE = 5
    REGIME_BC_HYBRID = 6


class FountainCachePolicy(IntEnum):
    """Mode 1 encoder persistent cache footprint policy (matches ``serval_fountain_cache_policy_t``)."""

    FULL = 0
    NO_DFS = 1
    MINIMAL = 2


class RandomRepairIndexMode(IntEnum):
    """Mode 1 opt-in random-repair jet index layout mode (matches ``serval_random_repair_index_mode_t``)."""

    BALANCED = 0
    FAST = 1
    COMPACT = 2

    def name_c(self) -> str:
        """Return the native C ABI name string for this index mode."""
        lib = get_library()
        require_extension_group(
            lib,
            "fountain_random_repair_index",
            _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX,
            "RandomRepairIndexMode.name_c",
        )
        raw = lib.serval_random_repair_index_mode_name(int(self))
        return raw.decode("utf-8", errors="replace") if raw else "Unknown"


class StreamParityField(IntEnum):
    """Mode 2 parity coset field (matches ``serval_stream_parity_field_t``)."""

    GF16 = 0
    GF32 = 1


class StreamChunkSchedule(IntEnum):
    """Mode 2 chunk commit schedule (matches ``serval_stream_chunk_schedule_t``)."""

    FLAT256 = 0
    DYADIC_RAMP = 1


class StreamCompactFrameKind(IntEnum):
    """Multiplexed Mode 2 frame kind (matches ``serval_stream_compact_frame_kind_t``)."""

    SOURCE = 0
    REPAIR = 1


# ============================================================================
# C ABI Structs (verified 1:1 against include/serval/serval_c.h; active even under -O)
# ============================================================================


class CFountainConfig(ctypes.Structure):
    _fields_ = [
        ("direct_cauchy_max_erasures", ctypes.c_uint32),
        ("residual_fastpath_max_erasures", ctypes.c_uint32),
        ("dense_block_min_packets", ctypes.c_uint32),
        ("sparse_direct_max_count", ctypes.c_uint32),
        ("single_emit_cache_rows", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
    ]


class CFountainDecodeStats(ctypes.Structure):
    _fields_ = [
        ("regime", ctypes.c_uint32),
        ("active_tier", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("domain_t", ctypes.c_uint32),
        ("lost_source_count", ctypes.c_uint32),
        ("repair_used_count", ctypes.c_uint32),
        ("dense_block_count", ctypes.c_uint32),
        ("sparse_repair_count", ctypes.c_uint32),
        ("max_coord", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class CFountainPacketHeader(ctypes.Structure):
    _fields_ = [
        ("block_id", ctypes.c_uint32),
        ("packet_id", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
    ]


class CStreamConfig(ctypes.Structure):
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


class CStreamRepairHeader(ctypes.Structure):
    _fields_ = [
        ("win_start", ctypes.c_uint64),
        ("win_end_exclusive", ctypes.c_uint64),
        ("repair_seq", ctypes.c_uint64),
        ("repair_coord", ctypes.c_uint32),
        ("flags", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
    ]


class CStreamCompactFrame(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("source_seq", ctypes.c_uint64),
        ("repair", CStreamRepairHeader),
    ]


class CStreamDecoderStats(ctypes.Structure):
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


def _verify_c_struct_sizes() -> None:
    expected = (
        (CFountainConfig, 24),
        (CFountainDecodeStats, 40),
        (CFountainPacketHeader, 16),
        (CStreamConfig, ctypes.sizeof(ctypes.c_size_t) + 32),
        (CStreamRepairHeader, 32),
        (CStreamCompactFrame, 48),
        (CStreamDecoderStats, 72),
    )
    for cls, exp_size in expected:
        got = ctypes.sizeof(cls)
        if got != exp_size:
            raise ServalLibraryError(
                f"C ABI struct {cls.__name__} layout mismatch: expected {exp_size} bytes, observed {got}",
                operation="abi_layout_check",
            )


_verify_c_struct_sizes()

# ============================================================================
# Strict Pre-FFI Integer & Allocation Validation Helpers
# ============================================================================


def check_int(value: Any, name: str) -> int:
    """Validate ``value`` is an ``int`` (not ``bool``) and normalize via base ``int.__index__``.

    Normalizing with ``int.__index__`` yields a plain builtin ``int`` immune to
    overridden comparison or ``__index__`` methods on adversarial ``int`` subclasses,
    while preserving ``IntEnum`` support.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not {type(value).__name__})")
    return int.__index__(value)


def _fmt_int(v: int) -> str:
    """Format ``v`` for diagnostics without unbounded int-to-decimal conversion.

    Python 3.11+ limits int->str conversion (``sys.set_int_max_str_digits``), so
    huge values are described by sign and bit length instead of decimal digits.
    """
    if v.bit_length() <= 128:
        return str(v)
    sign = "-" if v < 0 else ""
    return f"{sign}<{v.bit_length()}-bit integer>"


def _check_unsigned(value: Any, name: str, maximum: int, ctype_name: str) -> int:
    v = check_int(value, name)
    if v < 0:
        raise ValueError(f"{name} must be non-negative (got {_fmt_int(v)})")
    if v > maximum:
        raise OverflowError(
            f"{name} exceeds {ctype_name} maximum ({maximum}): got {_fmt_int(v)}"
        )
    return v


def check_uint8(value: Any, name: str) -> int:
    return _check_unsigned(value, name, UINT8_MAX, "uint8_t")


def check_uint16(value: Any, name: str) -> int:
    return _check_unsigned(value, name, UINT16_MAX, "uint16_t")


def check_uint32(value: Any, name: str) -> int:
    return _check_unsigned(value, name, UINT32_MAX, "uint32_t")


def check_uint64(value: Any, name: str) -> int:
    return _check_unsigned(value, name, UINT64_MAX, "uint64_t")


def check_size(value: Any, name: str) -> int:
    return _check_unsigned(value, name, SIZE_MAX, "size_t")


def check_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool (not {type(value).__name__})")
    return value


def reject_bare_buffer_as_sequence(obj: Any, name: str, hint: str) -> None:
    """Reject a single bytes-like/str object passed where an iterable of buffers is expected."""
    if isinstance(obj, (str, bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be a sequence of packet buffers, not {type(obj).__name__} ({hint})")


def alloc_bytearray(total_bytes: int, operation: str) -> bytearray:
    """Allocate a ``bytearray(total_bytes)``, translating OOM / overflow to ``ServalOutOfMemoryError``."""
    if total_bytes < 0 or total_bytes > SIZE_MAX:
        raise ServalOutOfMemoryError(
            f"requested allocation size {_fmt_int(total_bytes)} exceeds representable capacity",
            status=Status.OUT_OF_MEMORY,
            operation=operation,
        )
    try:
        return bytearray(total_bytes)
    except (MemoryError, OverflowError) as exc:
        raise ServalOutOfMemoryError(
            f"failed to allocate {total_bytes}-byte output buffer",
            status=Status.OUT_OF_MEMORY,
            operation=operation,
        ) from exc


def alloc_ctypes_array(
    elem_type: Any,
    count: int,
    operation: str,
    values: Any = None,
) -> Any:
    """Allocate ``(elem_type * count)(...)``, translating OOM / overflow to ``ServalOutOfMemoryError``."""
    if count < 0 or count * ctypes.sizeof(elem_type) > SIZE_MAX:
        raise ServalOutOfMemoryError(
            f"requested metadata array size ({_fmt_int(count)} items) exceeds representable capacity",
            status=Status.OUT_OF_MEMORY,
            operation=operation,
        )
    try:
        arr_type = elem_type * count
        if values is None:
            return arr_type()
        return arr_type(*values)
    except (MemoryError, OverflowError) as exc:
        raise ServalOutOfMemoryError(
            f"failed to allocate metadata array for {count} items",
            status=Status.OUT_OF_MEMORY,
            operation=operation,
        ) from exc


_EXACT_INT_TYPE_IDS = frozenset((id(int),))


def check_uint_tuple(values: Iterable[Any], name: str, maximum: int, ctype_name: str) -> tuple[int, ...]:
    """Validate every item of ``values`` as an unsigned int ``<= maximum``; return a tuple.

    Only an exact builtin ``list`` / ``tuple`` takes the fast path: item types are
    compared by IDENTITY (``id(type(x))``, never metaclass ``__hash__`` / ``__eq__``), and
    only when every item is an exact builtin ``int`` are the C-level ``min`` / ``max``
    range checks used. Anything else (``bool``, ``IntEnum`` or other ``int`` subclasses,
    non-ints, out-of-range values) is validated item by item with the scalar validator,
    raising the exact same ``TypeError`` / ``ValueError`` / ``OverflowError`` for the
    first offending item and normalizing ``int`` subclasses to plain ``int``. Other
    iterables are consumed lazily and validated item by item as they are produced, so
    an error is raised before the remainder of the iterator is pulled.
    """
    vt = type(values)
    if vt is tuple or vt is list:
        t = tuple(values)
        if not t or (
            set(map(id, map(type, t))) == _EXACT_INT_TYPE_IDS and min(t) >= 0 and max(t) <= maximum
        ):
            return t
        return tuple([_check_unsigned(x, name, maximum, ctype_name) for x in t])
    return tuple([_check_unsigned(x, name, maximum, ctype_name) for x in values])


def check_uint32_tuple(values: Iterable[Any], name: str) -> tuple[int, ...]:
    return check_uint_tuple(values, name, UINT32_MAX, "uint32_t")


def check_size_tuple(values: Iterable[Any], name: str) -> tuple[int, ...]:
    return check_uint_tuple(values, name, SIZE_MAX, "size_t")


# Per-handle reusable ctypes metadata arrays (ids / pointers / lengths / headers).
# Arrays above this many items are allocated per call and never retained, so one
# huge call cannot pin a large metadata allocation for the handle's lifetime.
_SCRATCH_MAX_CACHED_ITEMS = 1 << 16
_SCRATCH_MIN_ITEMS = 64


def scratch_array(
    state: "HandleState",
    key: str,
    elem_type: Any,
    count: int,
    operation: str,
    ptr_type: Any = None,
) -> tuple[Any, Any]:
    """Return ``(array, arg)``: a reusable ctypes array of ``>= count`` ``elem_type`` items.

    MUST be called with ``state.lock`` HELD, and the array may only be used while that
    same lock hold lasts (callers fill ``array[:count]`` before every native call and
    read results before unlocking). ``arg`` is the array itself, or a cached
    ``ctypes.cast(array, ptr_type)`` when ``ptr_type`` is given (e.g. a ``c_void_p``
    address array passed as ``uint8_t**``). Address arrays hold plain integers, so no
    caller buffer is ever kept alive by the cache. Capacity grows geometrically; the
    cache is dropped on ``close()``.
    """
    cache = state.scratch
    if cache is None:
        cache = state.scratch = {}
    ent = cache.get(key)
    if ent is not None and len(ent[0]) >= count:
        return ent
    if count > _SCRATCH_MAX_CACHED_ITEMS:
        arr = alloc_ctypes_array(elem_type, count, operation)
        return arr, _scratch_arg(arr, ptr_type)
    prev = len(ent[0]) if ent is not None else 0
    cap = max(count, _SCRATCH_MIN_ITEMS, min(2 * prev, _SCRATCH_MAX_CACHED_ITEMS))
    arr = alloc_ctypes_array(elem_type, cap, operation)
    ent = (arr, _scratch_arg(arr, ptr_type))
    cache[key] = ent
    return ent


def _scratch_arg(arr: Any, ptr_type: Any) -> Any:
    """The native argument for ``arr``: itself, or a typed pointer cast from its integer address.

    Casting from the integer address (not the array object) keeps the pointer free of
    ``_objects`` back-references, so no ``arr <-> pointer`` reference cycle is formed.
    The pointer does NOT own ``arr``: callers MUST keep the ``(arr, pointer)`` tuple
    returned by :func:`scratch_array` referenced until the native call returns (uncached
    tables above the cache cap are owned by nothing else).
    """
    if ptr_type is None:
        return arr
    return ctypes.cast(ctypes.addressof(arr), ptr_type)


# ============================================================================
# Uniform Zero-Copy Buffer Pinning & O(n log n) Disjointness Check
# ============================================================================

U8_PTR = ctypes.POINTER(ctypes.c_uint8)
U8_PTR_PTR = ctypes.POINTER(U8_PTR)
U32_PTR = ctypes.POINTER(ctypes.c_uint32)
INT_PTR = ctypes.POINTER(ctypes.c_int)
SIZE_PTR = ctypes.POINTER(ctypes.c_size_t)

# Valid non-null dummy pointer for explicitly supplied 0-length buffers so C sees
# `(non_null, 0)` (distinct from optional `NULL`, preserving INVALID_SIZE errors and
# preventing optional-NULL discard paths like serval_stream_decoder_pop_recovered!).
_EMPTY_SENTINEL_STORAGE = (ctypes.c_uint8 * 1)(0)
_EMPTY_SENTINEL_PTR = ctypes.cast(ctypes.addressof(_EMPTY_SENTINEL_STORAGE), U8_PTR)

# Raw byte / fixed-width scalar formats safe for direct byte mutation (no 'O'/'P'/structs).
_BYTE_SAFE_SCALAR_FORMATS = frozenset(
    {"B", "b", "c", "h", "H", "i", "I", "l", "L", "q", "Q", "f", "d", "e", "?"}
)

# Plain value-only ctypes scalar types (explicitly excluding py_object, c_void_p, c_char_p,
# c_wchar_p, POINTER(...), Structure, and Union).
_SAFE_CTYPES_SCALARS: frozenset[type[Any]] = frozenset(
    {
        ctypes.c_bool,
        ctypes.c_char,
        ctypes.c_byte,
        ctypes.c_ubyte,
        ctypes.c_short,
        ctypes.c_ushort,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_long,
        ctypes.c_ulong,
        ctypes.c_longlong,
        ctypes.c_ulonglong,
        ctypes.c_float,
        ctypes.c_double,
        ctypes.c_int8,
        ctypes.c_uint8,
        ctypes.c_int16,
        ctypes.c_uint16,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_int64,
        ctypes.c_uint64,
    }
)


def _is_byte_safe_scalar_format(raw_fmt: str) -> bool:
    fmt = raw_fmt[1:] if (len(raw_fmt) >= 2 and raw_fmt[0] in "@=<>!") else raw_fmt
    return fmt in _BYTE_SAFE_SCALAR_FORMATS


def _is_byte_safe_ctypes_type(ctype: Any) -> bool:
    cur = ctype
    seen_types: set[int] = set()
    while isinstance(cur, type) and issubclass(cur, ctypes.Array):
        if id(cur) in seen_types:
            raise TypeError(f"ctypes array element type chain is cyclic at {cur.__name__}")
        seen_types.add(id(cur))
        cur = cur._type_
    return cur in _SAFE_CTYPES_SCALARS


def _probe_python_buffer_wrapper_type() -> Any:
    """Return CPython 3.12+'s internal ``_buffer_wrapper`` type (or ``None``).

    For a Python-level ``__buffer__`` exporter, ``memoryview(obj).obj`` is an
    opaque internal wrapper rather than ``obj``; that wrapper adds no storage of
    its own, so provenance is established through the user exporter ``obj``.
    """
    if sys.version_info < (3, 12):
        return None

    class _Probe:
        def __init__(self) -> None:
            self._b = bytearray(1)

        def __buffer__(self, flags: int) -> memoryview:
            return memoryview(self._b)

        def __release_buffer__(self, view: memoryview) -> None:
            view.release()

    try:
        probe_mv = memoryview(_Probe())
    except TypeError:
        return None
    try:
        wrapper_type = type(probe_mv.obj)
    finally:
        probe_mv.release()
    if wrapper_type is _Probe or wrapper_type is bytearray:
        return None
    return wrapper_type


_PY_BUFFER_WRAPPER_TYPE = _probe_python_buffer_wrapper_type()


# C-level ctypes / array descriptors: read storage provenance WITHOUT Python attribute
# lookup, so a subclass cannot shadow ``_b_base_`` / ``_objects`` / ``typecode``.
_CTYPES_CDATA = ctypes.Array.__mro__[1]
_CDATA_B_BASE = _CTYPES_CDATA.__dict__["_b_base_"]
_CDATA_OBJECTS = _CTYPES_CDATA.__dict__["_objects"]
_CDATA_NEEDSFREE = _CTYPES_CDATA.__dict__["_b_needsfree_"]
_ARRAY_TYPECODE = array.array.__dict__["typecode"]


def _release_cdata_buffer_exports(arr: Any) -> None:
    """Release any ``memoryview`` export held internally by a ``ctypes.from_buffer`` object.

    Explicitly releases the export so a retained exception traceback holding a local
    ctypes array (or temporary probe) cannot keep a caller's ``bytearray`` resize-locked.
    """
    if not isinstance(arr, _CTYPES_CDATA):
        return
    pobj = _CDATA_OBJECTS.__get__(arr, type(arr))
    if type(pobj) is memoryview:
        pobj.release()
    elif type(pobj) is dict:
        first_exc: Optional[BaseException] = None
        for pv in pobj.values():
            if type(pv) is memoryview:
                exc = _safe_release_view(pv)
                if exc is not None and first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc


def _numpy_ndarray_type() -> Any:
    """Return ``numpy.ndarray`` if numpy is ALREADY imported (never imports it), else ``None``."""
    np_mod = sys.modules.get("numpy")
    nd = getattr(np_mod, "ndarray", None) if np_mod is not None else None
    return nd if isinstance(nd, type) else None


def _is_recognized_owner_type(cur: Any) -> bool:
    """True only for genuine ``numpy.ndarray`` instances (ownership metadata read via C descriptors)."""
    nd = _numpy_ndarray_type()
    return nd is not None and issubclass(type(cur), nd)


def _validate_writable_exporter(
    obj: Any, mv: memoryview, name: str, retain: Optional[list[memoryview]] = None
) -> None:
    """Prove ``mv`` and its whole exporter backing chain hold only byte-safe scalar storage.

    Accepted backing roots: ``bytearray``, ``mmap.mmap``, byte-safe ``array.array``,
    and value-only ctypes arrays/scalars (following ``_b_base_``/``_objects``).
    Every exported view reached is format-checked, including the view a Python 3.12+
    ``__buffer__`` exporter actually returned (inspected through CPython's opaque
    ``_buffer_wrapper`` while the owning export is still held open).
    Unfamiliar exporters always have their OWN uncast export re-checked (a byte-cast
    view's ``B`` format proves nothing about its owner). Genuine ``numpy.ndarray``
    instances (only if numpy is already imported) are inspected through ndarray's C-level
    descriptors (dtype must be a plain byte-safe scalar; ``base`` is walked, else
    ``flags.owndata`` must hold). Python-level ``__buffer__`` exporters must expose a
    non-``None`` ``.base`` chain that reaches accepted storage (their actual export is
    walked too). ctypes / ``array.array`` provenance is read through C-level descriptors,
    so subclasses cannot shadow it. Any other (unrecognized native) exporter, ownerless
    writable views, and cyclic chains are rejected. Any writable view whose storage safety cannot be established raises
    ``TypeError``, including empty slices and views over ``py_object``,
    ``c_void_p``/``POINTER``, ``Structure`` and ``Union`` storage.
    """
    done: set[int] = set()
    active: set[int] = set()
    fmt_verified: set[int] = set()  # Exporters whose own exported view format was checked.
    py_buffer_exporters: set[int] = set()  # Python-level __buffer__ exporters (via _buffer_wrapper).
    keepalive: list[Any] = []  # Pins every visited object so ids stay unique during validation.
    own_exports: dict[int, int] = {}  # id(view/wrapper acquired by verify_export(X)) -> id(X)

    def visit(cur: Any, via_export: bool, parent: Optional[int] = None) -> None:
        """DFS over the backing graph.

        ``via_export`` marks an edge from an exported view back to its exporter (e.g.
        ``memoryview.obj``); reaching an exporter that is currently being verified along
        such an edge is expected. Reaching an in-progress node along a provenance edge
        (``.base``, ``_b_base_``, ``_objects``) is a cycle that can never establish a root.
        """
        if cur is None:
            return
        cid = id(cur)
        if cid in done:
            return
        if cid in active:
            # The ONLY legitimate back-edge is from the export that verify_export(cur) itself
            # acquired (cur's own view, or the __buffer__ wrapper of that view) back to cur.
            if via_export and parent is not None and own_exports.get(parent) == cid:
                return
            raise TypeError(f"{name}: cyclic buffer provenance chain never reaches byte-safe storage")
        active.add(cid)
        keepalive.append(cur)
        try:
            check_node(cur)
        finally:
            active.discard(cid)
        done.add(cid)

    def cid_of_view_is_own_export(view: memoryview) -> bool:
        return id(view) in own_exports

    def _export_view_for_check(cur: Any, err_msg: str) -> memoryview:
        try:
            return memoryview(cur)
        except (TypeError, ValueError, BufferError) as exc:
            raise TypeError(err_msg) from exc

    def covering_source_retained(cur: Any, candidates: list[Any]) -> bool:
        """True iff a writable source view covers ``cur``'s bytes; retain a fresh export of it."""
        start = ctypes.addressof(cur)
        end = start + ctypes.sizeof(cur)
        for cand in candidates:
            if type(cand) is not memoryview:
                continue
            src: Optional[memoryview] = None
            keep = False
            probe: Any = None
            try:
                src = memoryview(cand)
                if not src.readonly and src.c_contiguous and src.nbytes > 0:
                    probe = ctypes.c_char.from_buffer(src)
                    src_start = ctypes.addressof(probe)
                    # Release the probe's own from_buffer export explicitly, so even a saved
                    # traceback that keeps `probe` alive cannot keep the source locked.
                    rel_exc = _safe_release_cdata(probe)
                    probe = None
                    if rel_exc is not None:
                        raise rel_exc
                    if src_start <= start and end <= src_start + src.nbytes:
                        if retain is not None:
                            retain.append(src)
                            keep = True
                        else:
                            rel_exc = _safe_release_view(src)
                            src = None
                            if rel_exc is not None:
                                raise rel_exc
                        return True
                rel_exc = _safe_release_view(src)
                src = None
                if rel_exc is not None:
                    raise rel_exc
            except (TypeError, ValueError, BufferError):
                if probe is not None:
                    _safe_release_cdata(probe)
                if src is not None and not keep:
                    _safe_release_view(src)
                continue
            except BaseException:
                if probe is not None:
                    _safe_release_cdata(probe)
                if src is not None and not keep:
                    _safe_release_view(src)
                raise
        return False

    def check_view_format(view: memoryview) -> None:
        try:
            fmt = view.format
        except ValueError as exc:  # Released view: provenance can no longer be inspected.
            raise TypeError(f"{name}: cannot inspect a released buffer view") from exc
        if not _is_byte_safe_scalar_format(fmt):
            raise TypeError(
                f"{name} writable buffer format {fmt!r} is not byte-safe "
                "(object/pointer/struct formats rejected)"
            )

    def verify_export(cur: Any) -> None:
        """Export ``cur``, walk the resulting view WHILE it is held open, then release it."""
        cur_mv: Optional[memoryview] = None
        try:
            cur_mv = _export_view_for_check(
                cur,
                f"{name}: backing object {type(cur).__name__!s} does not export a byte-safe buffer",
            )
            keepalive.append(cur_mv)
            own_exports[id(cur_mv)] = id(cur)
            visit(cur_mv, via_export=True)
            rel_exc = _safe_release_view(cur_mv)
            cur_mv = None
            if rel_exc is not None:
                raise rel_exc
        except BaseException:
            if cur_mv is not None:
                _safe_release_view(cur_mv)
            raise
        fmt_verified.add(id(cur))

    def check_node(cur: Any) -> None:
        cur_type = type(cur)  # type() cannot be spoofed by an overridden __class__.
        if cur_type is memoryview:
            check_view_format(cur)
            inner = cur.obj
            if inner is None:
                raise TypeError(f"{name}: ownerless writable memoryview (raw memory) is rejected")
            # A (possibly cast or sliced) view's format says nothing about its owner's
            # own export format, so the owner is NOT marked format-verified here.
            keepalive.append(inner)
            if cid_of_view_is_own_export(cur):
                own_exports[id(inner)] = own_exports[id(cur)]
            visit(inner, via_export=True, parent=id(cur))
            return

        if cur_type is bytearray or cur_type is mmap.mmap:
            return

        if _PY_BUFFER_WRAPPER_TYPE is not None and cur_type is _PY_BUFFER_WRAPPER_TYPE:
            # CPython 3.12+ wrapper around a Python-level __buffer__ exporter: its referents
            # are the view the exporter really returned plus the exporter itself. Walk both
            # now, while the outer export (and therefore the inner view) is still open.
            refs = gc.get_referents(cur)
            views = [r for r in refs if type(r) is memoryview]
            others = [r for r in refs if type(r) is not memoryview]
            if not views or not others:
                raise TypeError(f"{name}: cannot inspect Python __buffer__ exporter storage")
            for r in others:
                fmt_verified.add(id(r))
                py_buffer_exporters.add(id(r))
                keepalive.append(r)
            for v in views:
                visit(v, via_export=True, parent=id(cur))
            for r in others:
                visit(r, via_export=True, parent=id(cur))
            return

        if issubclass(cur_type, array.array):
            typecode = _ARRAY_TYPECODE.__get__(cur, cur_type)  # C-level, not shadowable.
            if not _is_byte_safe_scalar_format(typecode):
                raise TypeError(f"{name} writable array typecode {typecode!r} is not byte-safe")
            return

        if issubclass(cur_type, (ctypes.Structure, ctypes.Union)):
            raise TypeError(
                f"{name} writable structure/union storage ({cur_type.__name__}) is not byte-safe"
            )

        if issubclass(cur_type, (ctypes.Array, ctypes._SimpleCData)):  # type: ignore[attr-defined]
            if issubclass(cur_type, ctypes.Array):
                if not _is_byte_safe_ctypes_type(cur_type):
                    raise TypeError(
                        f"{name} writable ctypes array ({cur_type.__name__}) holds non-byte-safe elements"
                    )
            elif cur_type not in _SAFE_CTYPES_SCALARS:
                raise TypeError(f"{name} writable ctypes scalar ({cur_type.__name__}) is not byte-safe")
            # The C-level export format comes from ctypes' own storage info, not class attributes.
            own_mv: Optional[memoryview] = None
            try:
                own_mv = _export_view_for_check(
                    cur, f"{name}: ctypes object does not export a byte-safe buffer"
                )
                check_view_format(own_mv)
                rel_exc = _safe_release_view(own_mv)
                own_mv = None
                if rel_exc is not None:
                    raise rel_exc
            except BaseException:
                if own_mv is not None:
                    _safe_release_view(own_mv)
                raise
            # Provenance via C-level descriptors (a subclass cannot shadow these).
            b_base = _CDATA_B_BASE.__get__(cur, cur_type)
            objs = _CDATA_OBJECTS.__get__(cur, cur_type)
            obj_values = list(objs.values()) if type(objs) is dict else ([] if objs is None else [objs])
            if b_base is None and not _CDATA_NEEDSFREE.__get__(cur, cur_type):
                # Neither an owning ctypes base nor its own allocation: the ONLY acceptable
                # provenance is a from_buffer source view that covers this object's full
                # address range. An independent export of that source is retained for the
                # pin's lifetime (``_objects`` is mutable and could otherwise drop it).
                if not covering_source_retained(cur, obj_values):
                    raise TypeError(
                        f"{name}: ctypes object over foreign memory (no owning base, no covering "
                        "from_buffer source, no own allocation) is rejected"
                    )
            visit(b_base, via_export=False, parent=id(cur))
            for v in obj_values:
                visit(v, via_export=False, parent=id(cur))
            return

        if issubclass(cur_type, (bytes, str)):
            # Immutable roots can never back a writable view safely.
            raise TypeError(f"{name} writable view is backed by immutable {cur_type.__name__}")

        # Unfamiliar exporter: its own export must be format-checked (and walked) ...
        if id(cur) not in fmt_verified:
            verify_export(cur)
        # ... AND its backing storage provenance must be established.
        nd = _numpy_ndarray_type()
        if nd is not None and issubclass(cur_type, nd):
            # Genuine numpy.ndarray: read dtype/data/base/flags via ndarray's C descriptors so
            # a subclass cannot shadow them.
            def nd_attr(attr: str) -> Any:
                desc = nd.__dict__.get(attr)
                if desc is None or not hasattr(desc, "__get__"):
                    raise TypeError(f"{name}: cannot inspect numpy.ndarray.{attr}")
                return desc.__get__(cur, cur_type)

            dt = nd_attr("dtype")
            if (
                getattr(dt, "hasobject", True)
                or getattr(dt, "fields", None) is not None
                or getattr(dt, "subdtype", None) is not None
                or not _is_byte_safe_scalar_format(str(getattr(dt, "char", "")))
            ):
                raise TypeError(f"{name}: numpy array dtype {dt!r} is not byte-safe writable storage")
            raw_mv: Optional[memoryview] = None
            try:
                raw_mv = nd_attr("data")
                check_view_format(raw_mv)
                rel_exc = _safe_release_view(raw_mv)
                raw_mv = None
                if rel_exc is not None:
                    raise rel_exc
            except BaseException:
                if raw_mv is not None:
                    _safe_release_view(raw_mv)
                raise
            real_base = nd_attr("base")
            if real_base is not None:
                visit(real_base, via_export=False, parent=id(cur))
                return
            if bool(getattr(nd_attr("flags"), "owndata", False)):
                return
            raise TypeError(f"{name}: numpy array has neither a base nor its own data")
        if id(cur) in py_buffer_exporters:
            # Python-level __buffer__ exporter: its real export was walked through the wrapper;
            # its declared storage owner must ALSO be an accepted chain.
            base = getattr(cur, "base", None)
            if base is not None:
                visit(base, via_export=False, parent=id(cur))
                return
        raise TypeError(
            f"{name}: cannot establish byte-safe backing storage for writable exporter "
            f"{cur_type.__name__!s} (unrecognized native exporters are rejected; Python "
            "__buffer__ wrappers must expose a `.base` chain to bytearray/mmap/array/ctypes "
            "storage; or pass a bytearray, memoryview, array.array, mmap, or ctypes byte array)"
        )

    try:
        visit(mv, via_export=True)
        visit(obj, via_export=True)
    finally:
        # Release every caller object/view promptly and break the visit<->check_node
        # closure cycle so nothing is retained until a cyclic GC pass.
        keepalive.clear()
        own_exports.clear()
        visit = None  # type: ignore[assignment]
        check_node = None  # type: ignore[assignment]
        verify_export = None  # type: ignore[assignment]


class _PyBuffer(ctypes.Structure):
    """Exact CPython 3.9–3.14 ``Py_buffer`` layout (80B on 64-bit, 44B on 32-bit)."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),  # c_void_p (not py_object) so ctypes never touches refcounts
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_EXPECTED_PY_BUFFER_SIZE = 80 if ctypes.sizeof(ctypes.c_void_p) == 8 else 44
_USE_CPYTHON_GETBUFFER = (
    sys.implementation.name == "cpython"
    and (3, 9) <= sys.version_info[:2] <= (3, 14)
    and ctypes.sizeof(_PyBuffer) == _EXPECTED_PY_BUFFER_SIZE
)

if _USE_CPYTHON_GETBUFFER:
    # Use private subscript lookup on ctypes.pythonapi (PyDLL: retains GIL & checks PyErr)
    # so we never mutate globally cached attribute prototypes shared with other modules.
    _py_get_buffer = ctypes.pythonapi["PyObject_GetBuffer"]
    _py_get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
    _py_get_buffer.restype = ctypes.c_int

    _py_release_buffer = ctypes.pythonapi["PyBuffer_Release"]
    _py_release_buffer.argtypes = [ctypes.POINTER(_PyBuffer)]
    _py_release_buffer.restype = None
else:
    _py_get_buffer = None
    _py_release_buffer = None


def _unwrap_memoryview_root(mv: memoryview) -> Any:
    root: Any = mv.obj
    while type(root) is memoryview:  # type() cannot be spoofed by an overridden __class__.
        root = root.obj
    return root


def _safe_release_py_buffer(buf_struct: _PyBuffer, pb_ref: Any) -> None:
    if buf_struct.obj and _py_release_buffer is not None:
        try:
            _py_release_buffer(pb_ref)
        except BaseException:
            if buf_struct.obj:
                _py_release_buffer(pb_ref)


def _safe_release_cdata(arr: Any) -> Optional[BaseException]:
    try:
        _release_cdata_buffer_exports(arr)
        return None
    except BaseException as exc:
        try:
            _release_cdata_buffer_exports(arr)
        except BaseException:
            pass
        return exc


def _safe_release_view(view: memoryview) -> Optional[BaseException]:
    try:
        view.release()
        return None
    except BaseException as exc:
        try:
            view.release()
        except BaseException:
            pass
        return exc


def _safe_release_pin(pin: PinnedBuffer) -> Optional[BaseException]:
    try:
        pin.release()
        return None
    except BaseException as exc:
        try:
            pin.release()
        except BaseException:
            pass
        return exc


def _release_pin_parts(
    arr: Any,
    mv_cast: Optional[memoryview],
    mv: Optional[memoryview],
    retain: Optional[list[memoryview]],
) -> None:
    """Release partial pin exports in reverse acquisition order without masking an active error."""
    if arr is not None:
        _safe_release_cdata(arr)
    if mv_cast is not None:
        _safe_release_view(mv_cast)
    if mv is not None:
        _safe_release_view(mv)
    if retain:
        while retain:
            _safe_release_view(retain.pop())


def _release_pinned_body(
    pin: PinnedBuffer,
    first_exc: Optional[BaseException] = None,
    ka: Any = None,
    mv_cast: Optional[memoryview] = None,
    mv: Optional[memoryview] = None,
    retain: Optional[list[memoryview]] = None,
    rv: Optional[memoryview] = None,
) -> Optional[BaseException]:
    """Single-flat-try body for ``PinnedBuffer.release`` with zero prologue assignments."""
    try:
        pin.ptr = None
        pin.addr = 0
        ka = getattr(pin, "_keepalive", None)
        pin._keepalive = None
        mv_cast = getattr(pin, "_mv_cast", None)
        pin._mv_cast = None
        mv = getattr(pin, "_mv", None)
        pin._mv = None
        retain = getattr(pin, "_retain", None)
        pin._retain = None
        if ka is not None:
            exc = _safe_release_cdata(ka)
            ka = None
            if exc is not None and first_exc is None:
                first_exc = exc
        if mv_cast is not None:
            exc = _safe_release_view(mv_cast)
            mv_cast = None
            if exc is not None and first_exc is None:
                first_exc = exc
        if mv is not None:
            exc = _safe_release_view(mv)
            mv = None
            if exc is not None and first_exc is None:
                first_exc = exc
        if retain:
            while retain:
                rv = retain.pop()
                exc = _safe_release_view(rv)
                rv = None
                if exc is not None and first_exc is None:
                    first_exc = exc
    except BaseException as exc:
        if first_exc is None:
            first_exc = exc
        pin.ptr = None
        pin.addr = 0
        if ka is None:
            ka = getattr(pin, "_keepalive", None)
        pin._keepalive = None
        if ka is not None:
            _safe_release_cdata(ka)
        if mv_cast is None:
            mv_cast = getattr(pin, "_mv_cast", None)
        pin._mv_cast = None
        if mv_cast is not None:
            _safe_release_view(mv_cast)
        if mv is None:
            mv = getattr(pin, "_mv", None)
        pin._mv = None
        if mv is not None:
            _safe_release_view(mv)
        if rv is not None:
            _safe_release_view(rv)
        if retain is None:
            retain = getattr(pin, "_retain", None)
        pin._retain = None
        if retain:
            while retain:
                _safe_release_view(retain.pop())
    return first_exc


def _release_pins_body(
    pins: list[PinnedBuffer],
    first_exc: Optional[BaseException] = None,
    pin: Optional[PinnedBuffer] = None,
) -> Optional[BaseException]:
    """Single-flat-try body for ``BufferPinSet.release_all`` with zero prologue assignments."""
    try:
        while pins:
            pin = pins.pop()
            exc = _safe_release_pin(pin)
            pin = None
            if exc is not None and first_exc is None:
                first_exc = exc
    except BaseException as exc:
        if first_exc is None:
            first_exc = exc
        if pin is not None:
            _safe_release_pin(pin)
        while pins:
            _safe_release_pin(pins.pop())
    return first_exc


class PinnedBuffer:
    """A pinned, C-contiguous buffer view holding its export lock until ``release()``."""

    __slots__ = (
        "ptr",
        "addr",
        "nbytes",
        "is_write",
        "disjoint_provable",
        "_mv",
        "_mv_cast",
        "_keepalive",
        "_retain",
    )

    def __init__(
        self,
        *,
        ptr: Any,
        addr: int,
        nbytes: int,
        is_write: bool,
        disjoint_provable: bool,
        mv: memoryview,
        mv_cast: Optional[memoryview] = None,
        keepalive: Any = None,
        retain: Optional[list[memoryview]] = None,
    ) -> None:
        # Pre-initialize export slots before attaching any export so an interrupted
        # __init__ never leaves unset slots for __del__ / release() to trip over.
        self._mv: Optional[memoryview] = None
        self._mv_cast: Optional[memoryview] = None
        self._keepalive: Any = None
        self._retain: Optional[list[memoryview]] = None
        self.ptr = ptr
        self.addr = addr
        self.nbytes = nbytes
        self.is_write = is_write
        self.disjoint_provable = disjoint_provable
        self._mv = mv
        self._mv_cast = mv_cast
        self._keepalive = keepalive
        self._retain = retain

    @property
    def c_addr(self) -> int:
        """Integer address that ``ptr`` points at (exactly what C receives).

        Equals ``addr`` whenever that is known; otherwise (empty-buffer sentinel or a
        non-CPython read-only copy, where ``addr`` is 0 to opt out of overlap checks) it is
        derived from ``ptr``. Used to fill integer address tables without retaining objects.
        """
        a = self.addr
        if a:
            return a
        return ctypes.cast(self.ptr, ctypes.c_void_p).value or 0

    def byte_view(self, n: int) -> memoryview:
        """A new 1-D unsigned-byte ``memoryview`` of the first ``n`` exported bytes.

        Created BEFORE native calls so later copies need no allocation; the caller MUST
        ``release()`` it before this pin is released (so the export ends with the pin).
        """
        mv = self._mv_cast if self._mv_cast is not None else self._mv
        if mv is None:
            raise ValueError("pinned buffer already released")
        if mv.ndim != 1 or mv.format != "B" or (mv.strides and mv.strides[0] != 1):
            # Normalize to unit stride (e.g. a 1-element C-contiguous view with stride 2), so
            # a later slice-assignment copy is a plain memcpy; the temporary flattened view
            # is released even if slicing raises.
            with mv.cast("B") as flat:
                return flat[:n]
        return mv[:n]

    def release(self) -> None:
        """Release all buffer exports in strict reverse acquisition order.

        Never strands later exports if an exception (e.g. ``KeyboardInterrupt`` or a custom
        exporter's ``__release_buffer__`` error) interrupts an earlier step; the first
        exception is preserved and re-raised after every remaining export settles.
        Uses flat ``try:`` blocks (zero nested ``try:``) with zero prologue assignments
        outside ``try:``.
        """
        try:
            first_exc = _release_pinned_body(self)
        except BaseException:
            _release_pinned_body(self)
            raise
        if first_exc is not None:
            raise first_exc

    def __del__(self) -> None:
        ka: Any = None
        mv_cast: Optional[memoryview] = None
        mv: Optional[memoryview] = None
        retain: Optional[list[memoryview]] = None
        try:
            ka = getattr(self, "_keepalive", None)
            mv_cast = getattr(self, "_mv_cast", None)
            mv = getattr(self, "_mv", None)
            retain = getattr(self, "_retain", None)
            if ka is None and mv_cast is None and mv is None and not retain:
                return
            if (
                _release_pinned_body is not None
                and _safe_release_cdata is not None
                and _safe_release_view is not None
            ):
                _release_pinned_body(self)
                return
        except BaseException:
            pass
        # Best-effort fallback (e.g. interpreter shutdown tearing down module globals).
        try:
            self.ptr = None
            self.addr = 0
            if ka is None:
                ka = getattr(self, "_keepalive", None)
            self._keepalive = None
            if mv_cast is None:
                mv_cast = getattr(self, "_mv_cast", None)
            self._mv_cast = None
            if mv is None:
                mv = getattr(self, "_mv", None)
            self._mv = None
            if retain is None:
                retain = getattr(self, "_retain", None)
            self._retain = None
            if ka is not None:
                try:
                    if _CTYPES_CDATA is not None and _CDATA_OBJECTS is not None:
                        pobj = (
                            _CDATA_OBJECTS.__get__(ka, type(ka))
                            if isinstance(ka, _CTYPES_CDATA)
                            else None
                        )
                    else:
                        pobj = getattr(ka, "_objects", None)
                    if type(pobj) is memoryview:
                        pobj.release()
                    elif type(pobj) is dict:
                        for pv in pobj.values():
                            if type(pv) is memoryview:
                                try:
                                    pv.release()
                                except BaseException:
                                    pass
                except BaseException:
                    pass
            if mv_cast is not None:
                try:
                    mv_cast.release()
                except BaseException:
                    pass
            if mv is not None:
                try:
                    mv.release()
                except BaseException:
                    pass
            if retain:
                while retain:
                    try:
                        retain.pop().release()
                    except BaseException:
                        pass
        except BaseException:
            pass


def pin_readonly_buffer(
    obj: Any,
    *,
    name: str = "data",
    need_provable_disjoint: bool = False,
) -> PinnedBuffer:
    """Pin any C-contiguous bytes-like object for reading with zero-copy on CPython.

    ``need_provable_disjoint`` is advisory: when disjointness from writable outputs
    cannot be proven (non-CPython read-only copies of non-``bytes`` roots), the pin
    records ``disjoint_provable=False`` and :meth:`BufferPinSet.check_disjoint`
    rejects it only if a nonempty writable span is actually present.
    """
    if isinstance(obj, str):
        raise TypeError(f"{name} must be a bytes-like object, not str")
    mv: Optional[memoryview] = None
    mv_cast: Optional[memoryview] = None
    arr: Any = None
    buf_struct: Optional[_PyBuffer] = None
    pb_ref: Any = None
    try:
        mv = memoryview(obj)
        if not mv.c_contiguous:
            raise BufferError(f"{name} must be a C-contiguous buffer")
        n = mv.nbytes
        if n == 0:
            return PinnedBuffer(
                ptr=_EMPTY_SENTINEL_PTR,
                addr=0,
                nbytes=0,
                is_write=False,
                disjoint_provable=True,
                mv=mv,
            )

        if (
            _USE_CPYTHON_GETBUFFER
            and _py_get_buffer is not None
            and _py_release_buffer is not None
        ):
            buf_struct = _PyBuffer()
            pb_ref = ctypes.byref(buf_struct)
            # Single flat try: (no nested try: -> no CPython 3.12 inner-try NOP gap).
            # PyBUF_SIMPLE == 0; ctypes.pythonapi raises automatically on -1 leaving obj == NULL.
            rc = _py_get_buffer(mv, pb_ref, 0)
            if rc != 0:
                raise BufferError(f"{name}: PyObject_GetBuffer failed with rc={rc}")
            if buf_struct.buf is None or buf_struct.len != n:
                raise BufferError(f"{name}: unexpected Py_buffer length {buf_struct.len} != {n}")
            addr = int(buf_struct.buf)
            # Release the temporary Py_buffer export on `mv` immediately using the
            # pre-allocated `pb_ref` (zero allocations); `mv` itself retains the real
            # PEP 3118 export lock on `obj` until `PinnedBuffer.release()`.
            _py_release_buffer(pb_ref)
            ptr = ctypes.cast(addr, U8_PTR)
            return PinnedBuffer(
                ptr=ptr,
                addr=addr,
                nbytes=n,
                is_write=False,
                disjoint_provable=True,
                mv=mv,
            )

        # Non-CPython fallback: writable inputs still use zero-copy from_buffer with exact exported address.
        if not mv.readonly:
            if mv.format != "B":
                mv_cast = mv.cast("B")
            arr = (ctypes.c_uint8 * n).from_buffer(mv_cast if mv_cast is not None else mv)
            addr = ctypes.addressof(arr)
            ptr = ctypes.cast(addr, U8_PTR)
            return PinnedBuffer(
                ptr=ptr,
                addr=addr,
                nbytes=n,
                is_write=False,
                disjoint_provable=True,
                mv=mv,
                mv_cast=mv_cast,
                keepalive=arr,
            )

        # Read-only input on non-CPython: only exact immutable `bytes` roots are provably
        # disjoint from writable outputs without PyObject_GetBuffer (never guess via addressof!).
        # Unknown provenance is recorded on the pin and decided later by
        # BufferPinSet.check_disjoint(), which rejects it only if a nonempty writer exists.
        root = _unwrap_memoryview_root(mv)
        provable = type(root) is bytes

        arr_copy = (ctypes.c_uint8 * n).from_buffer_copy(mv)
        ptr = ctypes.cast(ctypes.addressof(arr_copy), U8_PTR)
        return PinnedBuffer(
            ptr=ptr,
            addr=0,
            nbytes=n,
            is_write=False,
            disjoint_provable=provable,
            mv=mv,
            keepalive=arr_copy,
        )
    except BaseException:
        if buf_struct is not None:
            _safe_release_py_buffer(buf_struct, pb_ref)
        _release_pin_parts(arr, mv_cast, mv, None)
        raise


def pin_writable_buffer(obj: Any, *, name: str = "out") -> PinnedBuffer:
    """Pin any byte-safe, C-contiguous writable buffer for zero-copy native writes."""
    if isinstance(obj, str):
        raise TypeError(f"{name} must be a writable bytes-like object, not str")
    retain: list[memoryview] = []  # Allocated BEFORE the export so no export can leak.
    mv: Optional[memoryview] = None
    mv_cast: Optional[memoryview] = None
    arr: Any = None
    try:
        mv = memoryview(obj)
        if mv.readonly:
            raise TypeError(f"{name} must be a writable buffer")
        if not mv.c_contiguous:
            raise BufferError(f"{name} must be a C-contiguous buffer")
        _validate_writable_exporter(obj, mv, name, retain)
        n = mv.nbytes
        if n == 0:
            return PinnedBuffer(
                ptr=_EMPTY_SENTINEL_PTR,
                addr=0,
                nbytes=0,
                is_write=True,
                disjoint_provable=True,
                mv=mv,
                retain=retain,
            )
        if mv.format != "B":
            mv_cast = mv.cast("B")
        arr = (ctypes.c_uint8 * n).from_buffer(mv_cast if mv_cast is not None else mv)
        addr = ctypes.addressof(arr)
        # Cast from integer addr (not arr) so pointer tables do not keep arr alive past release().
        ptr = ctypes.cast(addr, U8_PTR)
        return PinnedBuffer(
            ptr=ptr,
            addr=addr,
            nbytes=n,
            is_write=True,
            disjoint_provable=True,
            mv=mv,
            mv_cast=mv_cast,
            keepalive=arr,
            retain=retain,
        )
    except BaseException:
        _release_pin_parts(arr, mv_cast, mv, retain)
        raise


class BufferPinSet:
    """Manages multiple pinned buffers with reverse-order cleanup and O(n log n) overlap checking."""

    __slots__ = ("pins",)

    def __init__(self) -> None:
        self.pins: list[PinnedBuffer] = []

    def add_readonly(
        self,
        obj: Any,
        *,
        name: str = "data",
        need_provable_disjoint: bool = False,
    ) -> PinnedBuffer:
        pin: Optional[PinnedBuffer] = None
        try:
            pin = pin_readonly_buffer(
                obj, name=name, need_provable_disjoint=need_provable_disjoint
            )
            self.pins.append(pin)
            return pin
        except BaseException:
            if pin is not None:
                if self.pins and self.pins[-1] is pin:
                    self.pins.pop()
                _safe_release_pin(pin)
            raise

    def add_writable(self, obj: Any, *, name: str = "out") -> PinnedBuffer:
        pin: Optional[PinnedBuffer] = None
        try:
            pin = pin_writable_buffer(obj, name=name)
            self.pins.append(pin)
            return pin
        except BaseException:
            if pin is not None:
                if self.pins and self.pins[-1] is pin:
                    self.pins.pop()
                _safe_release_pin(pin)
            raise

    def check_disjoint(self) -> None:
        """Verify all write/write and read/write buffer intervals are disjoint in O(n log n)."""
        has_write = any(p.is_write and p.nbytes > 0 for p in self.pins)
        if not has_write:
            return

        intervals: list[tuple[int, int, bool]] = []
        for p in self.pins:
            if p.nbytes == 0:
                continue
            if not p.is_write and not p.disjoint_provable:
                raise ValueError(
                    "cannot verify disjointness of read-only input from writable output "
                    "on this Python runtime"
                )
            if p.addr != 0:
                intervals.append((p.addr, p.addr + p.nbytes, p.is_write))

        if len(intervals) < 2:
            return

        intervals.sort(key=lambda item: (item[0], item[1]))
        max_any_end = -1
        max_write_end = -1
        for start, end, is_write in intervals:
            if is_write:
                if start < max_any_end:
                    raise ValueError(
                        "output buffers must be pairwise disjoint and disjoint from input buffers"
                    )
                if end > max_write_end:
                    max_write_end = end
            else:
                if start < max_write_end:
                    raise ValueError("input and output buffers must not overlap")
            if end > max_any_end:
                max_any_end = end

    def release_all(self) -> None:
        try:
            first_exc = _release_pins_body(self.pins)
        except BaseException:
            _release_pins_body(self.pins)
            raise
        if first_exc is not None:
            raise first_exc

    def __del__(self) -> None:
        try:
            pins = getattr(self, "pins", None)
            if not pins:
                return
            if _release_pins_body is not None and _safe_release_pin is not None:
                _release_pins_body(pins)
                return
        except BaseException:
            pass
        try:
            pins = getattr(self, "pins", None)
            if pins:
                while pins:
                    try:
                        pins.pop().__del__()
                    except BaseException:
                        pass
        except BaseException:
            pass

    def __enter__(self) -> BufferPinSet:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            self.release_all()
        except BaseException:
            if self.pins:
                _release_pins_body(self.pins)
            raise


# ============================================================================
# Shared Library Discovery & Bootstrap-First ABI Binding
# ============================================================================


def _platform_lib_names() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libserval.dylib", "libserval.1.dylib")
    if sys.platform == "win32":
        return ("serval.dll", "libserval.dll")
    return ("libserval.so", "libserval.so.1")


def _system_sonames() -> tuple[str, ...]:
    """Bare loader names tried at the system-search stage (ABI-versioned name first)."""
    if sys.platform == "darwin":
        return ("libserval.1.dylib", "libserval.dylib")
    if sys.platform == "win32":
        return ("serval.dll", "libserval.dll")
    return ("libserval.so.1", "libserval.so")


def _search_dir_candidates(directory: Path, names: tuple[str, ...]) -> list[Path]:
    """Return canonical candidate paths inside ``directory`` (unresolved; see ``_probe_candidate``)."""
    out: list[Path] = []
    for name in names:
        out.append(directory / name)
    if sys.platform == "win32":
        for cfg in ("Release", "Debug", "RelWithDebInfo"):
            for name in names:
                out.append(directory / cfg / name)
    return out


def _probe_candidate(cand: Path, searched: list[str], errors: list[str]) -> Optional[str]:
    """Resolve ``cand`` inside the typed error boundary; return its absolute path if it is a file.

    Resolution failures (e.g. a symlink loop raising ``RuntimeError``/``OSError``) are
    recorded as load errors instead of escaping the ``ServalLibraryError`` boundary.
    """
    try:
        resolved = cand.resolve()
        cand_resolved = str(resolved)
        searched.append(cand_resolved)
        return cand_resolved if resolved.is_file() else None
    except (RuntimeError, OSError, ValueError) as exc:
        searched.append(str(cand))
        errors.append(f"cannot resolve candidate {str(cand)!r}: {exc}")
        return None


# ============================================================================
# Atomic Additive ABI v1 Extension Groups
# ============================================================================

_EXT_VERIFY_WIRE_CONSISTENCY: tuple[str, ...] = (
    "serval_stream_decoder_set_verify_wire_consistency",
    "serval_stream_decoder_get_verify_wire_consistency",
)
_EXT_FOUNTAIN_INCREMENTAL_REBASE: tuple[str, ...] = (
    "serval_fountain_encoder_workspace_bytes_ex",
    "serval_fountain_encoder_create_ex",
    "serval_fountain_encoder_reset_ex",
    "serval_fountain_encoder_incremental_epoch_rebase",
)
_EXT_FOUNTAIN_RANDOM_REPAIR_INDEX: tuple[str, ...] = (
    "serval_random_repair_index_mode_name",
    "serval_fountain_random_repair_index_workspace_bytes",
    "serval_fountain_random_repair_index_init_scratch_bytes",
    "serval_fountain_random_repair_index_emit_scratch_bytes",
    "serval_fountain_random_repair_index_create",
    "serval_fountain_random_repair_index_destroy",
    "serval_fountain_random_repair_index_emit_repair",
    "serval_fountain_random_repair_index_source_count",
    "serval_fountain_random_repair_index_domain_size",
    "serval_fountain_random_repair_index_packet_bytes",
    "serval_fountain_random_repair_index_mode",
)
_EXT_FOUNTAIN_VERIFY_EXTRA: tuple[str, ...] = (
    "serval_fountain_decoder_verify_extra_scratch_bytes",
    "serval_fountain_decoder_verify_extra_packet",
)
_EXT_FOUNTAIN_DECODE_PLAN: tuple[str, ...] = (
    "serval_fountain_decode_plan_workspace_bytes",
    "serval_fountain_decode_plan_init_scratch_bytes",
    "serval_fountain_decode_plan_stripe_scratch_bytes",
    "serval_fountain_decode_plan_plan_stripe_scratch_bytes",
    "serval_fountain_decode_plan_create",
    "serval_fountain_decode_plan_destroy",
    "serval_fountain_decode_plan_decode_stripe",
    "serval_fountain_decode_plan_decode_stripe_contiguous",
    "serval_fountain_decode_plan_source_count",
    "serval_fountain_decode_plan_domain_size",
    "serval_fountain_decode_plan_input_packet_count",
    "serval_fountain_decode_plan_lost_source_count",
    "serval_fountain_decode_plan_dense_block_count",
    "serval_fountain_decode_plan_sparse_repair_count",
    "serval_fountain_decode_plan_active_tier",
)

_ATOMIC_EXTENSION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("verify_wire_consistency", _EXT_VERIFY_WIRE_CONSISTENCY),
    ("fountain_incremental_rebase", _EXT_FOUNTAIN_INCREMENTAL_REBASE),
    ("fountain_random_repair_index", _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX),
    ("fountain_verify_extra", _EXT_FOUNTAIN_VERIFY_EXTRA),
    ("fountain_decode_plan", _EXT_FOUNTAIN_DECODE_PLAN),
)


def has_extension_group(lib: Any, symbols: tuple[str, ...]) -> bool:
    """Return ``True`` iff every symbol in an additive ABI v1 extension group is bound on ``lib``."""
    return all(getattr(lib, sym, None) is not None for sym in symbols)


def require_extension_group(
    lib: Any,
    group_name: str,
    symbols: tuple[str, ...],
    operation: str,
) -> None:
    """Ensure every symbol in an additive ABI v1 extension group is exported by ``lib``."""
    for sym in symbols:
        if getattr(lib, sym, None) is None:
            raise ServalUnsupportedError(
                f"{operation} requires the {group_name} ABI extension "
                f"(missing {sym!r} in loaded library {getattr(lib, 'path', '<unknown>')!r}; "
                "rebuild libserval from a Wave D or newer source tree)",
                status=Status.UNSUPPORTED,
                operation=operation,
            )


class ServalLib:
    """Validated, ABI-checked wrapper around one loaded ``ctypes.CDLL`` instance."""

    def __init__(self, cdll: ctypes.CDLL, path: str) -> None:
        self._cdll = cdll
        self.path = path

        # 1. Bootstrap-first: bind and verify serval_abi_version() BEFORE binding remaining v1 symbols.
        try:
            abi_fn = getattr(cdll, "serval_abi_version")
        except AttributeError as exc:
            raise ServalLibraryError(
                f"loaded library {path!r} does not export serval_abi_version",
                operation="load_library",
            ) from exc
        abi_fn.argtypes = []
        abi_fn.restype = ctypes.c_uint32
        found_abi = int(abi_fn())
        if found_abi != SERVAL_C_ABI_VERSION:
            raise ServalLibraryError(
                f"ABI version mismatch in {path!r}: expected {SERVAL_C_ABI_VERSION}, found {found_abi}",
                operation="load_library",
            )
        self.serval_abi_version = abi_fn

        # 2. Bind all v1 symbols with explicit argtypes and restype (zero default c_int).
        c_void_p = ctypes.c_void_p
        c_void_pp = ctypes.POINTER(ctypes.c_void_p)
        c_int = ctypes.c_int
        c_int32 = ctypes.c_int32
        c_uint8 = ctypes.c_uint8
        c_uint32 = ctypes.c_uint32
        c_uint64 = ctypes.c_uint64
        c_size_t = ctypes.c_size_t
        c_char_p = ctypes.c_char_p

        def bind(sym: str, argtypes: list[Any], restype: Any) -> Any:
            try:
                fn = getattr(cdll, sym)
            except AttributeError as exc:
                raise ServalLibraryError(
                    f"loaded library {path!r} is missing required v1 symbol {sym!r}",
                    operation="load_library",
                ) from exc
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        def bind_optional(sym: str, argtypes: list[Any], restype: Any) -> Any:
            try:
                fn = getattr(cdll, sym)
            except AttributeError:
                return None
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        # Version, Status, Tier & Runtime ISA Introspection
        self.serval_version_string = bind("serval_version_string", [], c_char_p)
        self.serval_status_string = bind("serval_status_string", [c_int32], c_char_p)
        self.serval_tier_name = bind("serval_tier_name", [c_uint32], c_char_p)
        self.serval_isa_name = bind("serval_isa_name", [c_uint32], c_char_p)
        self.serval_active_isa = bind("serval_active_isa", [], c_uint32)
        self.serval_host_max_isa = bind("serval_host_max_isa", [], c_uint32)
        self.serval_active_isa_name = bind("serval_active_isa_name", [], c_char_p)
        self.serval_host_max_isa_name = bind("serval_host_max_isa_name", [], c_char_p)
        self.serval_isa_supported = bind("serval_isa_supported", [c_uint32], c_int)
        self.serval_set_forced_isa = bind("serval_set_forced_isa", [c_uint32], c_int32)
        self.serval_clear_forced_isa = bind("serval_clear_forced_isa", [], None)
        self.serval_has_forced_isa = bind("serval_has_forced_isa", [], c_int)

        # Shared Reusable Thread Pool (Sync, intrusively reference-counted)
        self.serval_thread_pool_create = bind(
            "serval_thread_pool_create", [c_uint32, c_void_pp], c_int32
        )
        self.serval_thread_pool_destroy = bind(
            "serval_thread_pool_destroy", [c_void_p], c_int32
        )
        self.serval_thread_pool_num_threads = bind(
            "serval_thread_pool_num_threads", [c_void_p], c_uint32
        )

        # Mode 1 Pure Helpers
        self.serval_fountain_regime_name = bind("serval_fountain_regime_name", [c_uint32], c_char_p)
        self.serval_random_repair_index_mode_name = bind_optional(
            "serval_random_repair_index_mode_name", [c_uint32], c_char_p
        )
        self.serval_fountain_config_default = bind(
            "serval_fountain_config_default", [ctypes.POINTER(CFountainConfig)], None
        )
        self.serval_fountain_domain_size = bind("serval_fountain_domain_size", [c_uint32], c_uint32)
        self.serval_fountain_max_repair_count = bind(
            "serval_fountain_max_repair_count", [c_uint32], c_uint32
        )
        self.serval_fountain_is_source_packet = bind(
            "serval_fountain_is_source_packet", [c_uint32, c_uint32], c_int
        )
        self.serval_fountain_is_valid_packet_id = bind(
            "serval_fountain_is_valid_packet_id", [c_uint32, c_uint32], c_int
        )
        self.serval_fountain_repair_packet_id = bind(
            "serval_fountain_repair_packet_id", [c_uint32, c_uint32], c_uint32
        )
        self.serval_fountain_repair_coord = bind(
            "serval_fountain_repair_coord", [c_uint32, c_uint32], c_uint32
        )
        self.serval_fountain_packet_id_to_coord = bind(
            "serval_fountain_packet_id_to_coord", [c_uint32, c_uint32], c_uint64
        )
        self.serval_fountain_packet_tier = bind(
            "serval_fountain_packet_tier", [c_uint32, c_uint32], c_uint32
        )
        self.serval_fountain_max_repair_wire_bytes = bind(
            "serval_fountain_max_repair_wire_bytes", [c_size_t], c_size_t
        )
        self.serval_fountain_packet_wire_bytes = bind(
            "serval_fountain_packet_wire_bytes", [c_size_t, c_uint32, c_uint32], c_size_t
        )
        self.serval_fountain_repair_wire_bytes_for_index = bind(
            "serval_fountain_repair_wire_bytes_for_index", [c_size_t, c_uint32, c_uint32], c_size_t
        )
        self.serval_fountain_header_serialize = bind(
            "serval_fountain_header_serialize",
            [ctypes.POINTER(CFountainPacketHeader), U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_fountain_header_deserialize = bind(
            "serval_fountain_header_deserialize",
            [U8_PTR, c_size_t, ctypes.POINTER(CFountainPacketHeader)],
            c_int32,
        )
        self.serval_fountain_header_validate = bind(
            "serval_fountain_header_validate",
            [ctypes.POINTER(CFountainPacketHeader)],
            c_int,
        )
        self.serval_fountain_header_compact_size_from_tag = bind(
            "serval_fountain_header_compact_size_from_tag",
            [c_uint8],
            c_size_t,
        )
        self.serval_fountain_header_compact_size = bind(
            "serval_fountain_header_compact_size",
            [ctypes.POINTER(CFountainPacketHeader)],
            c_size_t,
        )
        self.serval_fountain_header_serialize_compact = bind(
            "serval_fountain_header_serialize_compact",
            [ctypes.POINTER(CFountainPacketHeader), U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_fountain_header_deserialize_compact = bind(
            "serval_fountain_header_deserialize_compact",
            [U8_PTR, c_size_t, ctypes.POINTER(CFountainPacketHeader), SIZE_PTR],
            c_int32,
        )
        self.serval_fountain_header_serialize_session_id4 = bind(
            "serval_fountain_header_serialize_session_id4",
            [ctypes.POINTER(CFountainPacketHeader), U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_fountain_header_deserialize_session_id4 = bind(
            "serval_fountain_header_deserialize_session_id4",
            [U8_PTR, c_size_t, c_uint32, c_uint32, c_uint32, ctypes.POINTER(CFountainPacketHeader)],
            c_int32,
        )
        self.serval_fountain_header_serialize_session_blk16_id4 = bind(
            "serval_fountain_header_serialize_session_blk16_id4",
            [ctypes.POINTER(CFountainPacketHeader), U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_fountain_header_deserialize_session_blk16_id4 = bind(
            "serval_fountain_header_deserialize_session_blk16_id4",
            [U8_PTR, c_size_t, c_uint32, c_uint32, ctypes.POINTER(CFountainPacketHeader)],
            c_int32,
        )
        self.serval_fountain_header_serialize_session_blk32_id4 = bind(
            "serval_fountain_header_serialize_session_blk32_id4",
            [ctypes.POINTER(CFountainPacketHeader), U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_fountain_header_deserialize_session_blk32_id4 = bind(
            "serval_fountain_header_deserialize_session_blk32_id4",
            [U8_PTR, c_size_t, c_uint32, c_uint32, ctypes.POINTER(CFountainPacketHeader)],
            c_int32,
        )

        # Mode 1 Fountain Encoder
        self.serval_fountain_encoder_workspace_bytes_with_policy = bind(
            "serval_fountain_encoder_workspace_bytes_with_policy",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_uint32],
            c_size_t,
        )
        self.serval_fountain_encoder_workspace_bytes_ex = bind_optional(
            "serval_fountain_encoder_workspace_bytes_ex",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_uint32, c_int],
            c_size_t,
        )
        self.serval_fountain_encoder_emit_scratch_bytes_with_policy = bind(
            "serval_fountain_encoder_emit_scratch_bytes_with_policy",
            [c_uint32, c_size_t, c_uint32, c_uint32],
            c_size_t,
        )
        self.serval_fountain_encoder_create = bind(
            "serval_fountain_encoder_create",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_void_pp],
            c_int32,
        )
        self.serval_fountain_encoder_create_with_policy = bind(
            "serval_fountain_encoder_create_with_policy",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_uint32, c_void_pp],
            c_int32,
        )
        self.serval_fountain_encoder_create_with_pool = bind(
            "serval_fountain_encoder_create_with_pool",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_uint32, c_void_p, c_void_pp],
            c_int32,
        )
        self.serval_fountain_encoder_create_ex = bind_optional(
            "serval_fountain_encoder_create_ex",
            [
                c_uint32,
                c_size_t,
                ctypes.POINTER(CFountainConfig),
                c_uint32,
                c_int,
                c_void_p,
                c_void_pp,
            ],
            c_int32,
        )
        self.serval_fountain_encoder_destroy = bind(
            "serval_fountain_encoder_destroy", [c_void_p], c_int32
        )
        self.serval_fountain_encoder_reset = bind(
            "serval_fountain_encoder_reset",
            [c_void_p, c_uint32, c_size_t, ctypes.POINTER(CFountainConfig)],
            c_int32,
        )
        self.serval_fountain_encoder_reset_with_policy = bind(
            "serval_fountain_encoder_reset_with_policy",
            [c_void_p, c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_uint32],
            c_int32,
        )
        self.serval_fountain_encoder_reset_ex = bind_optional(
            "serval_fountain_encoder_reset_ex",
            [c_void_p, c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_uint32, c_int],
            c_int32,
        )
        self.serval_fountain_encoder_add_source_packet = bind(
            "serval_fountain_encoder_add_source_packet",
            [c_void_p, c_uint32, U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_fountain_encoder_finalize_source = bind(
            "serval_fountain_encoder_finalize_source", [c_void_p], c_int32
        )
        self.serval_fountain_encoder_encode_block = bind(
            "serval_fountain_encoder_encode_block", [c_void_p, U8_PTR_PTR, c_uint32], c_int32
        )
        self.serval_fountain_encoder_encode_block_contiguous = bind(
            "serval_fountain_encoder_encode_block_contiguous",
            [c_void_p, U8_PTR, c_size_t, c_size_t],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair = bind(
            "serval_fountain_encoder_emit_repair",
            [c_void_p, c_uint32, U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_batch = bind(
            "serval_fountain_encoder_emit_repair_batch",
            [c_void_p, c_uint32, c_uint32, U8_PTR_PTR, SIZE_PTR, SIZE_PTR],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_batch_contiguous = bind(
            "serval_fountain_encoder_emit_repair_batch_contiguous",
            [c_void_p, c_uint32, c_uint32, U8_PTR, c_size_t, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_set = bind(
            "serval_fountain_encoder_emit_repair_set",
            [c_void_p, U32_PTR, c_uint32, U8_PTR_PTR, SIZE_PTR, SIZE_PTR],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_set_contiguous = bind(
            "serval_fountain_encoder_emit_repair_set_contiguous",
            [c_void_p, U32_PTR, c_uint32, U8_PTR, c_size_t, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_fountain_encoder_const_emit_scratch_bytes = bind(
            "serval_fountain_encoder_const_emit_scratch_bytes",
            [c_uint32, c_size_t, c_uint32],
            c_size_t,
        )
        self.serval_fountain_encoder_const_emit_batch_scratch_bytes = bind(
            "serval_fountain_encoder_const_emit_batch_scratch_bytes",
            [c_uint32, c_size_t, c_uint32, c_uint32],
            c_size_t,
        )
        self.serval_fountain_encoder_const_emit_set_scratch_bytes = bind(
            "serval_fountain_encoder_const_emit_set_scratch_bytes",
            [c_uint32, c_size_t, c_uint32, c_uint32],
            c_size_t,
        )
        self.serval_fountain_encoder_emit_repair_const = bind(
            "serval_fountain_encoder_emit_repair_const",
            [c_void_p, c_uint32, U8_PTR, c_size_t, SIZE_PTR, c_void_p, c_size_t],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_batch_const = bind(
            "serval_fountain_encoder_emit_repair_batch_const",
            [c_void_p, c_uint32, c_uint32, U8_PTR_PTR, SIZE_PTR, SIZE_PTR, c_void_p, c_void_p, c_size_t],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_batch_contiguous_const = bind(
            "serval_fountain_encoder_emit_repair_batch_contiguous_const",
            [
                c_void_p,
                c_uint32,
                c_uint32,
                U8_PTR,
                c_size_t,
                c_size_t,
                SIZE_PTR,
                c_void_p,
                c_void_p,
                c_size_t,
            ],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_set_const = bind(
            "serval_fountain_encoder_emit_repair_set_const",
            [c_void_p, U32_PTR, c_uint32, U8_PTR_PTR, SIZE_PTR, SIZE_PTR, c_void_p, c_void_p, c_size_t],
            c_int32,
        )
        self.serval_fountain_encoder_emit_repair_set_contiguous_const = bind(
            "serval_fountain_encoder_emit_repair_set_contiguous_const",
            [
                c_void_p,
                U32_PTR,
                c_uint32,
                U8_PTR,
                c_size_t,
                c_size_t,
                SIZE_PTR,
                c_void_p,
                c_void_p,
                c_size_t,
            ],
            c_int32,
        )
        self.serval_fountain_encoder_finalized = bind(
            "serval_fountain_encoder_finalized", [c_void_p], c_int
        )
        self.serval_fountain_encoder_source_count = bind(
            "serval_fountain_encoder_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_encoder_domain_size = bind(
            "serval_fountain_encoder_domain_size", [c_void_p], c_uint32
        )
        self.serval_fountain_encoder_packet_bytes = bind(
            "serval_fountain_encoder_packet_bytes", [c_void_p], c_size_t
        )
        self.serval_fountain_encoder_added_source_count = bind(
            "serval_fountain_encoder_added_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_encoder_base_tier = bind(
            "serval_fountain_encoder_base_tier", [c_void_p], c_uint32
        )
        self.serval_fountain_encoder_active_tier = bind(
            "serval_fountain_encoder_active_tier", [c_void_p], c_uint32
        )
        self.serval_fountain_encoder_emitted_repairs = bind(
            "serval_fountain_encoder_emitted_repairs", [c_void_p], c_uint64
        )
        self.serval_fountain_encoder_num_threads = bind(
            "serval_fountain_encoder_num_threads", [c_void_p], c_uint32
        )
        self.serval_fountain_encoder_cache_policy = bind(
            "serval_fountain_encoder_cache_policy", [c_void_p, U32_PTR], c_int32
        )
        self.serval_fountain_encoder_incremental_epoch_rebase = bind_optional(
            "serval_fountain_encoder_incremental_epoch_rebase", [c_void_p], c_int
        )

        # Mode 1 Opt-In Random-Repair Jet Index (Wave D F2-A)
        self.serval_fountain_random_repair_index_workspace_bytes = bind_optional(
            "serval_fountain_random_repair_index_workspace_bytes",
            [c_uint32, c_size_t, c_uint32],
            c_size_t,
        )
        self.serval_fountain_random_repair_index_init_scratch_bytes = bind_optional(
            "serval_fountain_random_repair_index_init_scratch_bytes",
            [c_uint32, c_size_t, c_uint32, c_uint32],
            c_size_t,
        )
        self.serval_fountain_random_repair_index_emit_scratch_bytes = bind_optional(
            "serval_fountain_random_repair_index_emit_scratch_bytes",
            [c_uint32, c_size_t, c_uint32, c_uint32],
            c_size_t,
        )
        self.serval_fountain_random_repair_index_create = bind_optional(
            "serval_fountain_random_repair_index_create",
            [c_void_p, c_uint32, c_void_p, c_void_p, c_size_t, c_void_pp],
            c_int32,
        )
        self.serval_fountain_random_repair_index_destroy = bind_optional(
            "serval_fountain_random_repair_index_destroy", [c_void_p], c_int32
        )
        self.serval_fountain_random_repair_index_emit_repair = bind_optional(
            "serval_fountain_random_repair_index_emit_repair",
            [c_void_p, c_uint32, U8_PTR, c_size_t, SIZE_PTR, c_void_p, c_void_p, c_size_t],
            c_int32,
        )
        self.serval_fountain_random_repair_index_source_count = bind_optional(
            "serval_fountain_random_repair_index_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_random_repair_index_domain_size = bind_optional(
            "serval_fountain_random_repair_index_domain_size", [c_void_p], c_uint32
        )
        self.serval_fountain_random_repair_index_packet_bytes = bind_optional(
            "serval_fountain_random_repair_index_packet_bytes", [c_void_p], c_size_t
        )
        self.serval_fountain_random_repair_index_mode = bind_optional(
            "serval_fountain_random_repair_index_mode", [c_void_p, U32_PTR], c_int32
        )

        # Mode 1 Fountain Decoder
        self.serval_fountain_decoder_create = bind(
            "serval_fountain_decoder_create",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_void_pp],
            c_int32,
        )
        self.serval_fountain_decoder_create_with_pool = bind(
            "serval_fountain_decoder_create_with_pool",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_void_p, c_void_pp],
            c_int32,
        )
        self.serval_fountain_decoder_destroy = bind(
            "serval_fountain_decoder_destroy", [c_void_p], c_int32
        )
        self.serval_fountain_decoder_reset = bind(
            "serval_fountain_decoder_reset",
            [c_void_p, c_uint32, c_size_t, ctypes.POINTER(CFountainConfig)],
            c_int32,
        )
        self.serval_fountain_decoder_add_packet = bind(
            "serval_fountain_decoder_add_packet",
            [c_void_p, c_uint32, U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_fountain_decoder_can_decode = bind(
            "serval_fountain_decoder_can_decode", [c_void_p], c_int
        )
        self.serval_fountain_decoder_decode = bind(
            "serval_fountain_decoder_decode", [c_void_p, U8_PTR_PTR, c_uint32], c_int32
        )
        self.serval_fountain_decoder_decode_contiguous = bind(
            "serval_fountain_decoder_decode_contiguous",
            [c_void_p, U8_PTR, c_size_t, c_size_t],
            c_int32,
        )
        # Mode 1 Fountain Decoder K+1 Syndrome Check (Wave D 7.4a)
        self.serval_fountain_decoder_verify_extra_scratch_bytes = bind_optional(
            "serval_fountain_decoder_verify_extra_scratch_bytes",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_uint32],
            c_size_t,
        )
        self.serval_fountain_decoder_verify_extra_packet = bind_optional(
            "serval_fountain_decoder_verify_extra_packet",
            [c_void_p, c_uint32, U8_PTR, c_size_t, INT_PTR, c_void_p, c_void_p, c_size_t],
            c_int32,
        )
        self.serval_fountain_decoder_decode_block = bind(
            "serval_fountain_decoder_decode_block",
            [c_void_p, U32_PTR, U8_PTR_PTR, SIZE_PTR, c_uint32, U8_PTR_PTR, c_uint32],
            c_int32,
        )
        self.serval_fountain_decoder_decode_block_contiguous = bind(
            "serval_fountain_decoder_decode_block_contiguous",
            [
                c_void_p,
                U32_PTR,
                U8_PTR,
                c_size_t,
                c_size_t,
                SIZE_PTR,
                c_uint32,
                U8_PTR,
                c_size_t,
                c_size_t,
            ],
            c_int32,
        )
        self.serval_fountain_decoder_source_count = bind(
            "serval_fountain_decoder_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_domain_size = bind(
            "serval_fountain_decoder_domain_size", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_packet_bytes = bind(
            "serval_fountain_decoder_packet_bytes", [c_void_p], c_size_t
        )
        self.serval_fountain_decoder_received_source_count = bind(
            "serval_fountain_decoder_received_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_received_repair_count = bind(
            "serval_fountain_decoder_received_repair_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_received_count = bind(
            "serval_fountain_decoder_received_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_missing_source_count = bind(
            "serval_fountain_decoder_missing_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_active_tier = bind(
            "serval_fountain_decoder_active_tier", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_last_regime = bind(
            "serval_fountain_decoder_last_regime", [c_void_p], c_uint32
        )
        self.serval_fountain_decoder_last_stats = bind(
            "serval_fountain_decoder_last_stats",
            [c_void_p, ctypes.POINTER(CFountainDecodeStats)],
            c_int32,
        )
        self.serval_fountain_decoder_num_threads = bind(
            "serval_fountain_decoder_num_threads", [c_void_p], c_uint32
        )

        # Stateless Mode 1 Block Decode
        self.serval_fountain_decode_block_scratch_bytes = bind(
            "serval_fountain_decode_block_scratch_bytes",
            [c_uint32, c_size_t, c_uint32, ctypes.POINTER(CFountainConfig), c_uint32],
            c_size_t,
        )
        self.serval_fountain_decode_block = bind(
            "serval_fountain_decode_block",
            [
                c_uint32,
                c_size_t,
                ctypes.POINTER(CFountainConfig),
                U32_PTR,
                U8_PTR_PTR,
                SIZE_PTR,
                c_uint32,
                U8_PTR_PTR,
                c_uint32,
                c_void_p,
                c_void_p,
                c_size_t,
                ctypes.POINTER(CFountainDecodeStats),
            ],
            c_int32,
        )
        self.serval_fountain_decode_block_contiguous = bind(
            "serval_fountain_decode_block_contiguous",
            [
                c_uint32,
                c_size_t,
                ctypes.POINTER(CFountainConfig),
                U32_PTR,
                U8_PTR,
                c_size_t,
                c_size_t,
                SIZE_PTR,
                c_uint32,
                U8_PTR,
                c_size_t,
                c_size_t,
                c_void_p,
                c_void_p,
                c_size_t,
                ctypes.POINTER(CFountainDecodeStats),
            ],
            c_int32,
        )

        # Mode 1 Immutable Shared Multi-Stripe Decode Plan (Wave D 7.5a)
        self.serval_fountain_decode_plan_workspace_bytes = bind_optional(
            "serval_fountain_decode_plan_workspace_bytes",
            [c_uint32, U32_PTR, c_uint32, ctypes.POINTER(CFountainConfig)],
            c_size_t,
        )
        self.serval_fountain_decode_plan_init_scratch_bytes = bind_optional(
            "serval_fountain_decode_plan_init_scratch_bytes",
            [c_uint32, U32_PTR, c_uint32, ctypes.POINTER(CFountainConfig), c_uint32],
            c_size_t,
        )
        self.serval_fountain_decode_plan_stripe_scratch_bytes = bind_optional(
            "serval_fountain_decode_plan_stripe_scratch_bytes",
            [c_uint32, c_size_t, c_uint32, ctypes.POINTER(CFountainConfig), c_uint32],
            c_size_t,
        )
        self.serval_fountain_decode_plan_plan_stripe_scratch_bytes = bind_optional(
            "serval_fountain_decode_plan_plan_stripe_scratch_bytes",
            [c_void_p, c_size_t, c_uint32],
            c_size_t,
        )
        self.serval_fountain_decode_plan_create = bind_optional(
            "serval_fountain_decode_plan_create",
            [
                c_uint32,
                U32_PTR,
                c_uint32,
                ctypes.POINTER(CFountainConfig),
                c_void_p,
                c_void_p,
                c_size_t,
                c_void_pp,
            ],
            c_int32,
        )
        self.serval_fountain_decode_plan_destroy = bind_optional(
            "serval_fountain_decode_plan_destroy", [c_void_p], c_int32
        )
        self.serval_fountain_decode_plan_decode_stripe = bind_optional(
            "serval_fountain_decode_plan_decode_stripe",
            [
                c_void_p,
                c_size_t,
                U8_PTR_PTR,
                SIZE_PTR,
                c_uint32,
                U8_PTR_PTR,
                c_uint32,
                c_void_p,
                c_void_p,
                c_size_t,
                ctypes.POINTER(CFountainDecodeStats),
            ],
            c_int32,
        )
        self.serval_fountain_decode_plan_decode_stripe_contiguous = bind_optional(
            "serval_fountain_decode_plan_decode_stripe_contiguous",
            [
                c_void_p,
                c_size_t,
                U8_PTR,
                c_size_t,
                c_size_t,
                SIZE_PTR,
                c_uint32,
                U8_PTR,
                c_size_t,
                c_size_t,
                c_void_p,
                c_void_p,
                c_size_t,
                ctypes.POINTER(CFountainDecodeStats),
            ],
            c_int32,
        )
        self.serval_fountain_decode_plan_source_count = bind_optional(
            "serval_fountain_decode_plan_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decode_plan_domain_size = bind_optional(
            "serval_fountain_decode_plan_domain_size", [c_void_p], c_uint32
        )
        self.serval_fountain_decode_plan_input_packet_count = bind_optional(
            "serval_fountain_decode_plan_input_packet_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decode_plan_lost_source_count = bind_optional(
            "serval_fountain_decode_plan_lost_source_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decode_plan_dense_block_count = bind_optional(
            "serval_fountain_decode_plan_dense_block_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decode_plan_sparse_repair_count = bind_optional(
            "serval_fountain_decode_plan_sparse_repair_count", [c_void_p], c_uint32
        )
        self.serval_fountain_decode_plan_active_tier = bind_optional(
            "serval_fountain_decode_plan_active_tier", [c_void_p], c_uint32
        )

        # Mode 2 Pure Helpers
        self.serval_stream_config_default = bind(
            "serval_stream_config_default", [ctypes.POINTER(CStreamConfig)], None
        )
        self.serval_stream_repair_wire_bytes = bind(
            "serval_stream_repair_wire_bytes", [c_size_t, c_uint32], c_size_t
        )
        self.serval_stream_repair_header_serialize = bind(
            "serval_stream_repair_header_serialize",
            [ctypes.POINTER(CStreamRepairHeader), U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_stream_repair_header_deserialize = bind(
            "serval_stream_repair_header_deserialize",
            [U8_PTR, c_size_t, ctypes.POINTER(CStreamRepairHeader)],
            c_int32,
        )
        self.serval_stream_repair_header_is_canonical_anchored = bind(
            "serval_stream_repair_header_is_canonical_anchored",
            [ctypes.POINTER(CStreamRepairHeader)],
            c_int,
        )
        self.serval_stream_repair_header_compact_size = bind(
            "serval_stream_repair_header_compact_size",
            [ctypes.POINTER(CStreamRepairHeader)],
            c_size_t,
        )
        self.serval_stream_repair_header_serialize_compact = bind(
            "serval_stream_repair_header_serialize_compact",
            [ctypes.POINTER(CStreamRepairHeader), U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_repair_header_deserialize_compact = bind(
            "serval_stream_repair_header_deserialize_compact",
            [U8_PTR, c_size_t, ctypes.POINTER(CStreamRepairHeader), SIZE_PTR],
            c_int32,
        )
        self.serval_stream_repair_header_relative_size = bind(
            "serval_stream_repair_header_relative_size",
            [ctypes.POINTER(CStreamRepairHeader)],
            c_size_t,
        )
        self.serval_stream_repair_header_serialize_relative = bind(
            "serval_stream_repair_header_serialize_relative",
            [ctypes.POINTER(CStreamRepairHeader), U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_repair_header_deserialize_relative = bind(
            "serval_stream_repair_header_deserialize_relative",
            [U8_PTR, c_size_t, c_uint64, c_uint64, ctypes.POINTER(CStreamRepairHeader), SIZE_PTR],
            c_int32,
        )
        self.serval_stream_compact_frame_size_from_prefix = bind(
            "serval_stream_compact_frame_size_from_prefix",
            [U8_PTR, c_size_t],
            c_size_t,
        )
        self.serval_stream_compact_frame_source_size = bind(
            "serval_stream_compact_frame_source_size",
            [c_uint64],
            c_size_t,
        )
        self.serval_stream_compact_frame_serialize_source = bind(
            "serval_stream_compact_frame_serialize_source",
            [c_uint64, U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_compact_frame_serialize_repair = bind(
            "serval_stream_compact_frame_serialize_repair",
            [ctypes.POINTER(CStreamRepairHeader), U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_compact_frame_deserialize = bind(
            "serval_stream_compact_frame_deserialize",
            [U8_PTR, c_size_t, ctypes.POINTER(CStreamCompactFrame), SIZE_PTR],
            c_int32,
        )
        self.serval_stream_short_frame_size_from_prefix = bind(
            "serval_stream_short_frame_size_from_prefix",
            [U8_PTR, c_size_t],
            c_size_t,
        )
        self.serval_stream_short_frame_source_size = bind(
            "serval_stream_short_frame_source_size",
            [c_uint64],
            c_size_t,
        )
        self.serval_stream_short_frame_repair_size = bind(
            "serval_stream_short_frame_repair_size",
            [ctypes.POINTER(CStreamRepairHeader)],
            c_size_t,
        )
        self.serval_stream_short_frame_serialize_source = bind(
            "serval_stream_short_frame_serialize_source",
            [c_uint64, U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_short_frame_serialize_repair = bind(
            "serval_stream_short_frame_serialize_repair",
            [ctypes.POINTER(CStreamRepairHeader), U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_short_frame_deserialize = bind(
            "serval_stream_short_frame_deserialize",
            [U8_PTR, c_size_t, ctypes.POINTER(CStreamCompactFrame), SIZE_PTR],
            c_int32,
        )
        self.serval_stream_relative_frame_size_from_prefix = bind(
            "serval_stream_relative_frame_size_from_prefix",
            [U8_PTR, c_size_t],
            c_size_t,
        )
        self.serval_stream_relative_frame_source_size = bind(
            "serval_stream_relative_frame_source_size",
            [c_uint64],
            c_size_t,
        )
        self.serval_stream_relative_frame_repair_size = bind(
            "serval_stream_relative_frame_repair_size",
            [ctypes.POINTER(CStreamRepairHeader)],
            c_size_t,
        )
        self.serval_stream_relative_frame_serialize_source = bind(
            "serval_stream_relative_frame_serialize_source",
            [c_uint64, U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_relative_frame_serialize_repair = bind(
            "serval_stream_relative_frame_serialize_repair",
            [ctypes.POINTER(CStreamRepairHeader), U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_relative_frame_deserialize = bind(
            "serval_stream_relative_frame_deserialize",
            [U8_PTR, c_size_t, c_uint64, c_uint64, ctypes.POINTER(CStreamCompactFrame), SIZE_PTR],
            c_int32,
        )

        # Mode 2 Stream Encoder
        self.serval_stream_encoder_create = bind(
            "serval_stream_encoder_create",
            [ctypes.POINTER(CStreamConfig), c_void_pp],
            c_int32,
        )
        self.serval_stream_encoder_create_with_pool = bind(
            "serval_stream_encoder_create_with_pool",
            [ctypes.POINTER(CStreamConfig), c_void_p, c_void_pp],
            c_int32,
        )
        self.serval_stream_encoder_destroy = bind(
            "serval_stream_encoder_destroy", [c_void_p], c_int32
        )
        self.serval_stream_encoder_reset = bind(
            "serval_stream_encoder_reset",
            [c_void_p, ctypes.POINTER(CStreamConfig)],
            c_int32,
        )
        self.serval_stream_encoder_add_source_packet = bind(
            "serval_stream_encoder_add_source_packet",
            [c_void_p, c_uint64, U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_stream_encoder_advance_window = bind(
            "serval_stream_encoder_advance_window", [c_void_p, c_uint64], c_int32
        )
        self.serval_stream_encoder_emit_repair = bind(
            "serval_stream_encoder_emit_repair",
            [c_void_p, U8_PTR, c_size_t, ctypes.POINTER(CStreamRepairHeader)],
            c_int32,
        )
        self.serval_stream_encoder_emit_repair_batch = bind(
            "serval_stream_encoder_emit_repair_batch",
            [c_void_p, c_uint32, U8_PTR_PTR, SIZE_PTR, ctypes.POINTER(CStreamRepairHeader)],
            c_int32,
        )
        self.serval_stream_encoder_emit_repair_batch_contiguous = bind(
            "serval_stream_encoder_emit_repair_batch_contiguous",
            [
                c_void_p,
                c_uint32,
                U8_PTR,
                c_size_t,
                c_size_t,
                ctypes.POINTER(CStreamRepairHeader),
            ],
            c_int32,
        )
        self.serval_stream_encoder_packet_bytes = bind(
            "serval_stream_encoder_packet_bytes", [c_void_p], c_size_t
        )
        self.serval_stream_encoder_repair_wire_bytes = bind(
            "serval_stream_encoder_repair_wire_bytes", [c_void_p], c_size_t
        )
        self.serval_stream_encoder_window_size = bind(
            "serval_stream_encoder_window_size", [c_void_p], c_uint32
        )
        self.serval_stream_encoder_window_start = bind(
            "serval_stream_encoder_window_start", [c_void_p], c_uint64
        )
        self.serval_stream_encoder_window_end_exclusive = bind(
            "serval_stream_encoder_window_end_exclusive", [c_void_p], c_uint64
        )
        self.serval_stream_encoder_active_window_count = bind(
            "serval_stream_encoder_active_window_count", [c_void_p], c_uint32
        )
        self.serval_stream_encoder_next_repair_seq = bind(
            "serval_stream_encoder_next_repair_seq", [c_void_p], c_uint64
        )
        self.serval_stream_encoder_num_threads = bind(
            "serval_stream_encoder_num_threads", [c_void_p], c_uint32
        )

        # Mode 2 Stream Decoder (pure poll-based FIFO; on_recover/user_ctx passed as NULL)
        self.serval_stream_decoder_create = bind(
            "serval_stream_decoder_create",
            [ctypes.POINTER(CStreamConfig), c_void_p, c_void_p, c_void_pp],
            c_int32,
        )
        self.serval_stream_decoder_create_with_pool = bind(
            "serval_stream_decoder_create_with_pool",
            [ctypes.POINTER(CStreamConfig), c_void_p, c_void_p, c_void_p, c_void_pp],
            c_int32,
        )
        self.serval_stream_decoder_destroy = bind(
            "serval_stream_decoder_destroy", [c_void_p], c_int32
        )
        self.serval_stream_decoder_reset = bind(
            "serval_stream_decoder_reset",
            [c_void_p, ctypes.POINTER(CStreamConfig), c_void_p, c_void_p],
            c_int32,
        )
        self.serval_stream_decoder_set_recover_callback = bind(
            "serval_stream_decoder_set_recover_callback",
            [c_void_p, c_void_p, c_void_p],
            c_int32,
        )
        # Wave C-4.5 additive ABI v1 extension (validated atomically below).
        self.serval_stream_decoder_set_verify_wire_consistency = bind_optional(
            "serval_stream_decoder_set_verify_wire_consistency",
            [c_void_p, ctypes.c_uint8],
            c_int32,
        )
        self.serval_stream_decoder_get_verify_wire_consistency = bind_optional(
            "serval_stream_decoder_get_verify_wire_consistency",
            [c_void_p],
            c_int,
        )
        self.serval_stream_decoder_add_source_packet = bind(
            "serval_stream_decoder_add_source_packet",
            [c_void_p, c_uint64, U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_stream_decoder_add_repair_packet = bind(
            "serval_stream_decoder_add_repair_packet",
            [c_void_p, ctypes.POINTER(CStreamRepairHeader), U8_PTR, c_size_t],
            c_int32,
        )
        self.serval_stream_decoder_add_repair_batch = bind(
            "serval_stream_decoder_add_repair_batch",
            [c_void_p, ctypes.POINTER(CStreamRepairHeader), U8_PTR_PTR, SIZE_PTR, c_uint32],
            c_int32,
        )
        self.serval_stream_decoder_add_repair_batch_contiguous = bind(
            "serval_stream_decoder_add_repair_batch_contiguous",
            [
                c_void_p,
                ctypes.POINTER(CStreamRepairHeader),
                U8_PTR,
                c_size_t,
                c_size_t,
                c_uint32,
            ],
            c_int32,
        )
        self.serval_stream_decoder_recovered_count = bind(
            "serval_stream_decoder_recovered_count", [c_void_p], c_size_t
        )
        self.serval_stream_decoder_pop_recovered = bind(
            "serval_stream_decoder_pop_recovered",
            [c_void_p, ctypes.POINTER(c_uint64), U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_decoder_has_source_packet = bind(
            "serval_stream_decoder_has_source_packet", [c_void_p, c_uint64], c_int
        )
        self.serval_stream_decoder_copy_source_packet = bind(
            "serval_stream_decoder_copy_source_packet",
            [c_void_p, c_uint64, U8_PTR, c_size_t, SIZE_PTR],
            c_int32,
        )
        self.serval_stream_decoder_packet_bytes = bind(
            "serval_stream_decoder_packet_bytes", [c_void_p], c_size_t
        )
        self.serval_stream_decoder_repair_wire_bytes = bind(
            "serval_stream_decoder_repair_wire_bytes", [c_void_p], c_size_t
        )
        self.serval_stream_decoder_window_size = bind(
            "serval_stream_decoder_window_size", [c_void_p], c_uint32
        )
        self.serval_stream_decoder_active_equation_count = bind(
            "serval_stream_decoder_active_equation_count", [c_void_p], c_uint32
        )
        self.serval_stream_decoder_unresolved_erasure_count = bind(
            "serval_stream_decoder_unresolved_erasure_count", [c_void_p], c_uint32
        )
        self.serval_stream_decoder_stats = bind(
            "serval_stream_decoder_stats",
            [c_void_p, ctypes.POINTER(CStreamDecoderStats)],
            c_int32,
        )
        self.serval_stream_decoder_num_threads = bind(
            "serval_stream_decoder_num_threads", [c_void_p], c_uint32
        )

        # Enforce atomic all-or-none export for every additive ABI v1 extension group
        # (rejects half-migrated shared libraries missing any symbol in an exported group).
        for group_name, symbols in _ATOMIC_EXTENSION_GROUPS:
            present_count = sum(1 for sym in symbols if getattr(self, sym) is not None)
            if 0 < present_count < len(symbols):
                missing_syms = [sym for sym in symbols if getattr(self, sym) is None]
                raise ServalLibraryError(
                    f"loaded library {path!r} exports an incomplete {group_name} "
                    f"extension (missing symbol(s): {', '.join(repr(s) for s in missing_syms)})",
                    operation="load_library",
                )

    def status_string(self, status_code: int) -> str:
        raw = self.serval_status_string(int(status_code))
        return raw.decode("utf-8", errors="replace") if raw else f"UnknownStatus({status_code})"

    def check(self, status_code: int, operation: str) -> None:
        if int(status_code) != int(Status.OK):
            raise_for_status(int(status_code), operation, self.status_string(int(status_code)))


_lib_lock = threading.Lock()
_default_lib: Optional[ServalLib] = None


def _try_load_cdll(path_str: str) -> ServalLib:
    try:
        cdll = ctypes.CDLL(path_str)
    except OSError as exc:
        raise ServalLibraryError(
            f"failed to load Serval shared library at {path_str!r}: {exc}",
            operation="load_library",
        ) from exc
    return ServalLib(cdll, path_str)


def _resolve_user_path(raw_path: str, source_label: str) -> Path:
    """Expand ``~`` and resolve ``raw_path``, mapping resolution failures to ``ServalLibraryError``."""
    try:
        return Path(raw_path).expanduser().resolve()
    except (RuntimeError, OSError, ValueError) as exc:
        raise ServalLibraryError(
            f"{source_label}: cannot resolve path {raw_path!r}: {exc}",
            operation="load_library",
        ) from exc


def _resolve_explicit_file(raw_path: str, source_label: str) -> str:
    if not raw_path:
        raise ServalLibraryError(
            f"{source_label} is set but empty",
            operation="load_library",
        )
    resolved = _resolve_user_path(raw_path, source_label)
    try:
        is_file = resolved.is_file()
    except OSError as exc:
        raise ServalLibraryError(
            f"{source_label}: cannot stat {str(resolved)!r}: {exc}",
            operation="load_library",
        ) from exc
    if not is_file:
        raise ServalLibraryError(
            f"{source_label} does not point to an existing shared library file: {str(resolved)!r}",
            operation="load_library",
        )
    return str(resolved)


def _default_repo_search_dirs() -> list[Path]:
    # examples/python/serval/_ffi.py -> parents[3] == repo root, parents[1] == examples/python
    this_file = Path(__file__).resolve()
    py_dir = this_file.parents[1]
    dirs: list[Path] = []
    if len(this_file.parents) > 3:
        repo_root = this_file.parents[3]
        dirs.append(repo_root / "build-verify")
        dirs.append(repo_root / "build")
    dirs.append(py_dir)
    return dirs


def _discover_and_load(explicit_path: Optional[Union[str, os.PathLike[str]]] = None) -> ServalLib:
    if explicit_path is not None:
        path_str = _resolve_explicit_file(os.fspath(explicit_path), "explicit library path")
        return _try_load_cdll(path_str)

    # 1. Explicit SERVAL_LIB_PATH override (distinguish unset vs empty; fail loudly if set!).
    if "SERVAL_LIB_PATH" in os.environ:
        path_str = _resolve_explicit_file(os.environ["SERVAL_LIB_PATH"], "SERVAL_LIB_PATH")
        return _try_load_cdll(path_str)

    names = _platform_lib_names()
    searched: list[str] = []
    errors: list[str] = []

    # 2. Explicit SERVAL_LIB_DIR override (distinguish unset vs empty; resolve paths before CDLL!).
    if "SERVAL_LIB_DIR" in os.environ:
        env_dir = os.environ["SERVAL_LIB_DIR"]
        if not env_dir:
            raise ServalLibraryError(
                "SERVAL_LIB_DIR is set but empty",
                operation="load_library",
            )
        dir_path = _resolve_user_path(env_dir, "SERVAL_LIB_DIR")
        for cand in _search_dir_candidates(dir_path, names):
            cand_resolved = _probe_candidate(cand, searched, errors)
            if cand_resolved is not None:
                try:
                    return _try_load_cdll(cand_resolved)
                except ServalLibraryError as exc:
                    errors.append(str(exc))
        detail = "; ".join(errors) if errors else "no matching library file found"
        raise ServalLibraryError(
            f"SERVAL_LIB_DIR={str(dir_path)!r} did not yield a valid libserval ({detail}); "
            f"searched: {', '.join(searched)}",
            operation="load_library",
        )

    # 3. Local repo build directories (precedence: build-verify/ -> build/ -> examples/python/).
    for directory in _default_repo_search_dirs():
        for cand in _search_dir_candidates(directory, names):
            cand_resolved = _probe_candidate(cand, searched, errors)
            if cand_resolved is not None:
                try:
                    return _try_load_cdll(cand_resolved)
                except ServalLibraryError as exc:
                    errors.append(str(exc))

    # 4. System shared-library search (bare linker names reserved strictly for this step):
    #    the ctypes.util.find_library() result first, then deduplicated platform SONAMEs
    #    (e.g. versioned libserval.so.1) that the dynamic loader may resolve even when
    #    find_library() cannot (private LD_LIBRARY_PATH / DYLD / PATH directories).
    sys_names: list[str] = []
    try:
        sys_found = ctypes.util.find_library("serval")
    except OSError as exc:
        searched.append("ctypes.util.find_library('serval') -> OSError")
        errors.append(f"ctypes.util.find_library('serval'): {exc}")
    else:
        if sys_found:
            sys_names.append(sys_found)
        else:
            searched.append("ctypes.util.find_library('serval') -> None")
    for soname in _system_sonames():
        if soname not in sys_names:
            sys_names.append(soname)
    for sys_name in sys_names:
        searched.append(f"system:{sys_name}")
        try:
            return _try_load_cdll(sys_name)
        except ServalLibraryError as exc:
            errors.append(str(exc))

    err_note = f" Load errors: {'; '.join(errors)}." if errors else ""
    raise ServalLibraryError(
        "Could not locate libserval shared library. "
        f"Searched: {', '.join(searched)}.{err_note} "
        "Build libserval first (e.g. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && "
        "cmake --build build --target serval_shared`) or set SERVAL_LIB_PATH=/path/to/libserval.so.",
        operation="load_library",
    )


def load_library(path: Optional[Union[str, os.PathLike[str]]] = None) -> ServalLib:
    """Load (or reload) ``libserval`` and install it as the default library for new handles.

    Existing encoder/decoder handles remain pinned to the ``ServalLib`` instance
    that created them and are unaffected by later calls to ``load_library()``.
    """
    global _default_lib
    loaded = _discover_and_load(path)
    with _lib_lock:
        _default_lib = loaded
    return loaded


def get_library() -> ServalLib:
    """Return the cached default :class:`ServalLib`, discovering and loading it on first use."""
    global _default_lib
    lib = _default_lib
    if lib is not None:
        return lib
    with _lib_lock:
        if _default_lib is None:
            _default_lib = _discover_and_load(None)
        return _default_lib


# ============================================================================
# Detached Cycle-Free Handle Lifetime Management
# ============================================================================


HANDLE_KIND_THREAD_POOL = "ThreadPool"
HANDLE_KIND_FOUNTAIN_ENCODER = "FountainEncoder"
HANDLE_KIND_FOUNTAIN_RANDOM_REPAIR_INDEX = "FountainRandomRepairIndex"
HANDLE_KIND_FOUNTAIN_DECODER = "FountainDecoder"
HANDLE_KIND_FOUNTAIN_DECODE_PLAN = "FountainDecodePlan"
HANDLE_KIND_STREAM_ENCODER = "StreamEncoder"
HANDLE_KIND_STREAM_DECODER = "StreamDecoder"


def _release_rlock_all(lock: threading.RLock) -> None:
    """Release every reentrant hold of ``lock`` owned by the current thread.

    Even if a single asynchronous ``BaseException`` (e.g., ``KeyboardInterrupt``)
    interrupts ``lock.release()``, the fallback loop finishes unwinding all holds
    before propagating the exception.
    """
    try:
        while True:
            try:
                lock.release()
            except RuntimeError:
                return
    except BaseException:
        while True:
            try:
                lock.release()
            except RuntimeError:
                break
        raise


class _SharedLockGuard:
    """Transient context manager for shared read acquisition on :class:`_RWLock`.

    Holds a per-acquisition token with full rollback on ``BaseException`` inside
    ``__enter__`` (using reentrant ``rw._lock`` unwinding so no interruption point can
    self-deadlock or leak ``rw._lock``), resilient waiter notification on ``__exit__``
    release, and a ``__del__`` safety net if an asynchronous exception aborts the
    ``__enter__`` return boundary before ``with`` activates ``__exit__``.
    """

    __slots__ = ("_rw", "_token")

    def __init__(self, rw: _RWLock) -> None:
        self._rw = rw
        self._token: Optional[object] = None

    def __enter__(self) -> _SharedLockGuard:
        if self._token is not None:
            raise RuntimeError("_SharedLockGuard is already entered")
        rw = self._rw
        token = object()
        tid = threading.get_ident()
        lock = rw._lock
        try:
            lock.acquire()
            while rw._writer is not None or rw._waiting_writers:
                rw._cond.wait()
            rw._readers.add(token)
            rw._reader_tids[token] = tid
            self._token = token
            lock.release()
            return self
        except BaseException:
            lock.acquire()
            try:
                rw._readers.discard(token)
                rw._reader_tids.pop(token, None)
            finally:
                try:
                    if not rw._readers:
                        rw._cond.notify_all()
                finally:
                    self._token = None
                    _release_rlock_all(lock)
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            token = self._token
            if token is None:
                return
            rw = self._rw
            lock = rw._lock
            lock.acquire()
            rw._readers.discard(token)
            rw._reader_tids.pop(token, None)
            if not rw._readers:
                rw._cond.notify_all()
            self._token = None
            lock.release()
        except BaseException:
            token = self._token
            rw = self._rw
            lock = rw._lock
            if token is not None:
                lock.acquire()
                try:
                    rw._readers.discard(token)
                    rw._reader_tids.pop(token, None)
                    if not rw._readers:
                        rw._cond.notify_all()
                    self._token = None
                finally:
                    _release_rlock_all(lock)
            else:
                _release_rlock_all(lock)
            raise

    def __del__(self) -> None:
        token = getattr(self, "_token", None)
        if token is not None:
            rw = self._rw
            lock = rw._lock
            try:
                lock.acquire()
                rw._readers.discard(token)
                rw._reader_tids.pop(token, None)
                if not rw._readers:
                    rw._cond.notify_all()
                self._token = None
                lock.release()
            except BaseException:
                lock.acquire()
                try:
                    rw._readers.discard(token)
                    rw._reader_tids.pop(token, None)
                    if not rw._readers:
                        rw._cond.notify_all()
                    self._token = None
                finally:
                    _release_rlock_all(lock)
                raise


class _ExclusiveLockGuard:
    """Transient context manager for exclusive write acquisition on :class:`_RWLock`.

    Holds a per-acquisition token with full rollback on ``BaseException`` inside
    ``__enter__`` (using reentrant ``rw._lock`` unwinding so no interruption point can
    self-deadlock or leak ``rw._lock``), resilient waiter notification on ``__exit__``
    release, and a ``__del__`` safety net if an asynchronous exception aborts the
    ``__enter__`` return boundary before ``with`` activates ``__exit__``.
    """

    __slots__ = ("_rw", "_token")

    def __init__(self, rw: _RWLock) -> None:
        self._rw = rw
        self._token: Optional[object] = None

    def __enter__(self) -> _ExclusiveLockGuard:
        if self._token is not None:
            raise RuntimeError("_ExclusiveLockGuard is already entered")
        rw = self._rw
        token = object()
        tid = threading.get_ident()
        lock = rw._lock
        try:
            lock.acquire()
            if rw._writer is None and not rw._readers:
                rw._writer = token
                rw._writer_guard_tid = tid
                self._token = token
            else:
                rw._waiting_writers.add(token)
                while rw._writer is not None or rw._readers:
                    rw._cond.wait()
                rw._writer = token
                rw._writer_guard_tid = tid
                rw._waiting_writers.discard(token)
                self._token = token
            lock.release()
            return self
        except BaseException:
            lock.acquire()
            changed = False
            try:
                if token in rw._waiting_writers:
                    rw._waiting_writers.discard(token)
                    changed = True
                if rw._writer is token:
                    rw._writer_guard_tid = None
                    rw._writer = None
                    changed = True
            finally:
                try:
                    if changed or (rw._writer is None and not rw._readers):
                        rw._cond.notify_all()
                finally:
                    self._token = None
                    _release_rlock_all(lock)
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            token = self._token
            if token is None:
                return
            rw = self._rw
            lock = rw._lock
            lock.acquire()
            if rw._writer is token:
                rw._writer_guard_tid = None
                rw._writer = None
            if rw._writer is None:
                rw._cond.notify_all()
            self._token = None
            lock.release()
        except BaseException:
            token = self._token
            rw = self._rw
            lock = rw._lock
            if token is not None:
                lock.acquire()
                try:
                    if rw._writer is token:
                        rw._writer_guard_tid = None
                        rw._writer = None
                    if rw._writer is None:
                        rw._cond.notify_all()
                    self._token = None
                finally:
                    _release_rlock_all(lock)
            else:
                _release_rlock_all(lock)
            raise

    def __del__(self) -> None:
        token = getattr(self, "_token", None)
        if token is not None:
            rw = self._rw
            lock = rw._lock
            try:
                lock.acquire()
                if rw._writer is token:
                    rw._writer_guard_tid = None
                    rw._writer = None
                if rw._writer is None:
                    rw._cond.notify_all()
                self._token = None
                lock.release()
            except BaseException:
                lock.acquire()
                try:
                    if rw._writer is token:
                        rw._writer_guard_tid = None
                        rw._writer = None
                    if rw._writer is None:
                        rw._cond.notify_all()
                    self._token = None
                finally:
                    _release_rlock_all(lock)
                raise


class _TryExclusiveLockGuard:
    """Non-blocking exclusive acquisition guard on :class:`_RWLock` (returns ``bool`` from ``__enter__``)."""

    __slots__ = ("_rw", "_token")

    def __init__(self, rw: _RWLock) -> None:
        self._rw = rw
        self._token: Optional[object] = None

    def __enter__(self) -> bool:
        if self._token is not None:
            raise RuntimeError("_TryExclusiveLockGuard is already entered")
        rw = self._rw
        token = object()
        tid = threading.get_ident()
        lock = rw._lock
        try:
            if not lock.acquire(blocking=False):
                return False
            if rw._writer is None and not rw._readers:
                rw._writer = token
                rw._writer_guard_tid = tid
                self._token = token
                lock.release()
                return True
            lock.release()
            return False
        except BaseException:
            if self._token is token:
                lock.acquire()
                acquired = True
            else:
                acquired = lock.acquire(blocking=False)
            if acquired:
                changed = False
                try:
                    if rw._writer is token:
                        rw._writer_guard_tid = None
                        rw._writer = None
                        changed = True
                finally:
                    try:
                        if changed:
                            rw._cond.notify_all()
                    finally:
                        self._token = None
                        _release_rlock_all(lock)
            else:
                _release_rlock_all(lock)
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            token = self._token
            if token is None:
                return
            rw = self._rw
            lock = rw._lock
            lock.acquire()
            if rw._writer is token:
                rw._writer_guard_tid = None
                rw._writer = None
            if rw._writer is None:
                rw._cond.notify_all()
            self._token = None
            lock.release()
        except BaseException:
            token = self._token
            rw = self._rw
            lock = rw._lock
            if token is not None:
                lock.acquire()
                try:
                    if rw._writer is token:
                        rw._writer_guard_tid = None
                        rw._writer = None
                    if rw._writer is None:
                        rw._cond.notify_all()
                    self._token = None
                finally:
                    _release_rlock_all(lock)
            else:
                _release_rlock_all(lock)
            raise

    def __del__(self) -> None:
        token = getattr(self, "_token", None)
        if token is not None:
            rw = self._rw
            lock = rw._lock
            try:
                lock.acquire()
                if rw._writer is token:
                    rw._writer_guard_tid = None
                    rw._writer = None
                if rw._writer is None:
                    rw._cond.notify_all()
                self._token = None
                lock.release()
            except BaseException:
                lock.acquire()
                try:
                    if rw._writer is token:
                        rw._writer_guard_tid = None
                        rw._writer = None
                    if rw._writer is None:
                        rw._cond.notify_all()
                    self._token = None
                finally:
                    _release_rlock_all(lock)
                raise


class _TryLockGuard:
    """Non-blocking acquisition guard for plain ``threading.Lock`` / duck-typed test locks."""

    __slots__ = ("_lock", "_acquired")

    def __init__(self, lock: Any) -> None:
        self._lock = lock
        self._acquired = False

    def __enter__(self) -> bool:
        if self._acquired:
            raise RuntimeError("_TryLockGuard is already entered")
        try:
            ok = bool(self._lock.acquire(False))
        except (TypeError, RuntimeError):
            return False
        self._acquired = ok
        return ok

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._acquired:
            self._acquired = False
            try:
                self._lock.release()
            except BaseException:
                try:
                    self._lock.release()
                except RuntimeError:
                    pass
                raise

    def __del__(self) -> None:
        if getattr(self, "_acquired", False):
            self._acquired = False
            try:
                self._lock.release()
            except BaseException:
                pass


class _RWLock:
    """Writer-preferring reader-writer lock for handles supporting concurrent ``const`` reads.

    Prevents reader-induced writer starvation by blocking newly arriving readers while
    any writer is waiting; newly arriving writers may acquire ahead of an already-waiting
    writer (non-FIFO among writers).

    Supports ``with lock:`` / ``acquire()`` / ``release()`` and ``_ExclusiveLockGuard(lock)``
    for exclusive access (mutations, ``reset``, ``close``, GC finalization),
    ``_TryExclusiveLockGuard(lock)`` for non-blocking GC/retry acquisition, and
    ``_SharedLockGuard(lock)`` for concurrent shared access (``const`` emission, shared
    ``ThreadPool`` borrowing, const getters). Holds zero references to guards, preserving
    cycle-free :class:`HandleState`.
    """

    __slots__ = (
        "_lock",
        "_cond",
        "_readers",
        "_reader_tids",
        "_writer",
        "_writer_tid",
        "_writer_guard_tid",
        "_waiting_writers",
    )

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._readers: set[object] = set()
        self._reader_tids: dict[object, int] = {}
        self._writer: Optional[object] = None
        self._writer_tid: Optional[int] = None
        self._writer_guard_tid: Optional[int] = None
        self._waiting_writers: set[object] = set()

    def held_by_current_thread(self) -> bool:
        """Return ``True`` iff the current thread currently holds a read or write lock."""
        tid = threading.get_ident()
        with self._lock:
            return (
                self._writer_tid == tid
                or self._writer_guard_tid == tid
                or tid in self._reader_tids.values()
            )

    def acquire(self) -> None:
        token = object()
        tid = threading.get_ident()
        lock = self._lock
        try:
            lock.acquire()
            if self._writer is None and not self._readers:
                self._writer = token
                self._writer_tid = tid
            else:
                self._waiting_writers.add(token)
                while self._writer is not None or self._readers:
                    self._cond.wait()
                self._writer = token
                self._writer_tid = tid
                self._waiting_writers.discard(token)
            lock.release()
        except BaseException:
            lock.acquire()
            changed = False
            try:
                if token in self._waiting_writers:
                    self._waiting_writers.discard(token)
                    changed = True
                if self._writer is token:
                    self._writer_tid = None
                    self._writer = None
                    changed = True
            finally:
                try:
                    if changed or (self._writer is None and not self._readers):
                        self._cond.notify_all()
                finally:
                    _release_rlock_all(lock)
            raise

    def release(self) -> None:
        try:
            notified = False
            tid = threading.get_ident()
            lock = self._lock
            lock.acquire()
            if self._writer is None or self._writer_tid != tid:
                lock.release()
                raise RuntimeError("cannot release un-acquired _RWLock")
            self._writer = None
            self._cond.notify_all()
            self._writer_tid = None
            notified = True
            lock.release()
        except BaseException:
            lock = self._lock
            if not locals().get("notified", False):
                tid = threading.get_ident()
                lock.acquire()
                try:
                    if self._writer_tid == tid:
                        self._writer = None
                        self._cond.notify_all()
                        self._writer_tid = None
                finally:
                    _release_rlock_all(lock)
            else:
                _release_rlock_all(lock)
            raise

    def __enter__(self) -> _RWLock:
        token = object()
        tid = threading.get_ident()
        lock = self._lock
        try:
            lock.acquire()
            if self._writer is None and not self._readers:
                self._writer = token
                self._writer_tid = tid
            else:
                self._waiting_writers.add(token)
                while self._writer is not None or self._readers:
                    self._cond.wait()
                self._writer = token
                self._writer_tid = tid
                self._waiting_writers.discard(token)
            lock.release()
            return self
        except BaseException:
            lock.acquire()
            changed = False
            try:
                if token in self._waiting_writers:
                    self._waiting_writers.discard(token)
                    changed = True
                if self._writer is token:
                    self._writer_tid = None
                    self._writer = None
                    changed = True
            finally:
                try:
                    if changed or (self._writer is None and not self._readers):
                        self._cond.notify_all()
                finally:
                    _release_rlock_all(lock)
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class HandleState:
    """Detached native handle state shared by methods, ``close()``, and finalizer.

    Holds zero references back to the Python wrapper object or its ``weakref.finalize``
    object, eliminating reference cycles while synchronizing daemon-thread exit races.

    ``slot`` is the ONE owning reference to the native handle (``None`` when nothing is
    owned). Creation, ``close()``, the GC finalizer, the destroy-retry queue and the
    interpreter-exit pass all claim this same slot (set it to ``None``) before calling
    native destroy, so a handle can never be destroyed twice. ``ready`` is a separate
    readiness flag published only after a successful create; public methods require
    both. ``retry_next`` links states awaiting a destroy retry (zero-allocation enqueue).
    ``scratch`` caches reusable ctypes metadata arrays (see :func:`scratch_array`); it is
    only touched while ``lock`` is held exclusively and is dropped when the handle is closed.
    ``handle_kind`` tags the native handle type created by ``_create_handle`` so multiple-
    inheritance wrapper confusion can never pass one native handle type as another.
    """

    __slots__ = (
        "lock",
        "borrow_lock",
        "lib",
        "destroy_fn",
        "slot",
        "ready",
        "type_name",
        "handle_kind",
        "retry_next",
        "scratch",
        "active_borrows",
        "borrowed_parent",
        "borrow_token",
        "__weakref__",
    )

    def __init__(
        self,
        lib: ServalLib,
        destroy_fn: Any,
        type_name: str,
        *,
        shared_lock: bool = False,
        handle_kind: Optional[str] = None,
        borrowed_parent: Optional[HandleState] = None,
        borrow_token: Optional[object] = None,
    ) -> None:
        self.lock: Any = _RWLock() if shared_lock else threading.Lock()
        # Strict non-allocating leaf lock guarding ``active_borrows`` so GC finalizers
        # releasing a child borrow can never contend with ``parent.lock`` (zero same-thread
        # cyclic-GC deadlock even while ``parent.shared_lock()`` or ``exclusive_lock()`` is held).
        self.borrow_lock: threading.Lock = threading.Lock()
        self.lib = lib
        self.destroy_fn = destroy_fn
        self.slot: Optional[ctypes.c_void_p] = None
        self.ready = False
        self.type_name = type_name
        self.handle_kind = handle_kind
        self.retry_next: Optional[HandleState] = None
        self.scratch: Optional[dict[str, tuple[Any, Any]]] = None
        self.active_borrows: set[object] = set()
        self.borrowed_parent: Optional[HandleState] = borrowed_parent
        self.borrow_token: Optional[object] = borrow_token

    def exclusive_lock(self) -> Any:
        """Context manager acquiring exclusive access with transient-guard rollback when supported."""
        lk = self.lock
        return _ExclusiveLockGuard(lk) if isinstance(lk, _RWLock) else lk

    def try_exclusive_lock(self) -> Any:
        """Non-blocking exclusive lock context manager whose ``__enter__`` returns ``bool``."""
        lk = self.lock
        return _TryExclusiveLockGuard(lk) if isinstance(lk, _RWLock) else _TryLockGuard(lk)

    def shared_lock(self) -> Any:
        """Context manager acquiring shared access when supported, else exclusive ``lock``."""
        lk = self.lock
        return _SharedLockGuard(lk) if isinstance(lk, _RWLock) else lk

    def active_borrow_count(self) -> int:
        """Return count of active dependent borrows under the leaf ``borrow_lock``."""
        with self.borrow_lock:
            return len(self.active_borrows)

    @property
    def ptr(self) -> Optional[ctypes.c_void_p]:
        """The published native handle, or ``None`` if not open (read-only view)."""
        slot = self.slot
        return slot if (self.ready and slot is not None) else None


# Destroy-retry queue: an intrusive singly linked list through HandleState.retry_next,
# so enqueueing a state after a known non-freeing destroy error never allocates. Nodes
# stay linked (rooted in shared state) until their destroy outcome is settled.
_pending_destroy_lock = threading.Lock()
_retry_head: Optional[HandleState] = None

# Every state that may still own a native handle (for the ordered interpreter-exit pass).
_live_lock = threading.Lock()
_live_states: "weakref.WeakSet[HandleState]" = weakref.WeakSet()
_shutting_down = False


def _enqueue_retry_locked(state: HandleState) -> None:
    """Link ``state`` onto the retry queue (caller holds ``_pending_destroy_lock``)."""
    global _retry_head
    node = _retry_head
    while node is not None:  # Never link the same state twice.
        if node is state:
            return
        node = node.retry_next
    state.retry_next = _retry_head
    _retry_head = state


def _unlink_retry_locked(state: HandleState) -> None:
    """Remove ``state`` from the retry queue if linked (caller holds the queue lock)."""
    global _retry_head
    prev: Optional[HandleState] = None
    node = _retry_head
    while node is not None:
        if node is state:
            if prev is None:
                _retry_head = node.retry_next
            else:
                prev.retry_next = node.retry_next
            node.retry_next = None
            return
        prev = node
        node = node.retry_next


def _pending_destroy_snapshot() -> list[HandleState]:
    """Return the states currently awaiting a destroy retry (diagnostics/tests)."""
    out: list[HandleState] = []
    with _pending_destroy_lock:
        node = _retry_head
        while node is not None:
            out.append(node)
            node = node.retry_next
    return out


def _release_borrowed_parent(parent: HandleState, token: object) -> None:
    """Idempotently discard ``token`` from ``parent.active_borrows`` under leaf ``parent.borrow_lock``.

    Because ``borrow_lock`` is a strict non-allocating leaf lock (never held across C calls or
    allocations), calling this from GC finalization or ``close()`` can never deadlock even if
    the same thread holds ``parent.shared_lock()`` or ``parent.exclusive_lock()``.
    """
    try:
        with parent.borrow_lock:
            parent.active_borrows.discard(token)
    except BaseException:
        with parent.borrow_lock:
            parent.active_borrows.discard(token)
        raise


def _finish_pending_parent_release_locked(state: HandleState) -> bool:
    """Release any remaining ``borrowed_parent`` token once ``state.slot is None`` (caller holds ``state.lock``).

    Retains ``state.borrowed_parent`` / ``state.borrow_token`` until ``_release_borrowed_parent``
    completes so an async interruption can never strand a borrow token permanently.
    """
    parent = state.borrowed_parent
    tok = state.borrow_token
    if parent is not None and tok is not None:
        _release_borrowed_parent(parent, tok)
        state.borrowed_parent = None
        state.borrow_token = None
        return True
    return False


def _finalize_handle_state_locked(state: HandleState, *, unlink_if_settled: bool) -> bool:
    """Core destroy logic with ``state.lock`` HELD exclusively. Returns ``True`` iff a parent borrow was released."""
    ptr = state.slot
    if ptr is None:
        state.scratch = None
        released = _finish_pending_parent_release_locked(state)
        if unlink_if_settled:
            with _pending_destroy_lock:
                _unlink_retry_locked(state)
        return released
    if state.active_borrow_count() > 0:
        # A dependent child handle (e.g. FountainRandomRepairIndex) still borrows this
        # native handle (possible under arbitrary cyclic-GC finalizer order): defer
        # destruction onto the retry queue until every dependent handle closes.
        with _pending_destroy_lock:
            _enqueue_retry_locked(state)
        return False
    was_ready = state.ready
    freed_or_uncertain = True
    released = False
    try:
        # Claim the single owning slot INSIDE try: before entering C so an asynchronous
        # interruption can never cause a double destroy (outcome uncertain -> never retried).
        state.slot = None
        state.ready = False
        status = int(state.destroy_fn(ptr))
        freed_or_uncertain = status == int(Status.OK)
        if not freed_or_uncertain:
            # Known non-OK return: freed_or_uncertain is already False so an interrupt before
            # restoring state.slot never releases the parent borrow while the child stays live.
            state.slot = ptr
            state.ready = was_ready
            with _pending_destroy_lock:
                _enqueue_retry_locked(state)
    finally:
        if not freed_or_uncertain:
            if state.slot is None:
                state.slot = ptr
                state.ready = was_ready
        elif state.slot is None:
            state.scratch = None
            released = _finish_pending_parent_release_locked(state)
            if unlink_if_settled:
                with _pending_destroy_lock:
                    _unlink_retry_locked(state)
    return released


def _finalize_handle_state(
    state: HandleState,
    *,
    retry_pending: bool = True,
    blocking: bool = True,
    unlink_if_settled: bool = False,
) -> bool:
    """GC/exit finalizer: destroy once; on a known non-freeing error, busy lock, or active borrow keep a retry owner.

    Lock order: ``child_state.lock -> parent_state.borrow_lock`` (leaf lock, zero deadlock with
    ``parent_state.lock``). Non-shutdown retries pass ``blocking=False`` (using
    ``try_exclusive_lock()``), and blocking calls also guard against same-thread ``_RWLock``
    re-entrancy by deferring to ``_retry_head``, eliminating same-thread cyclic-GC self-deadlock.
    Returns ``True`` iff this call released a ``borrowed_parent`` token.
    """
    released_parent = False
    if not blocking:
        with state.try_exclusive_lock() as acquired:
            if not acquired:
                with _pending_destroy_lock:
                    _enqueue_retry_locked(state)
                return False
            released_parent = _finalize_handle_state_locked(
                state, unlink_if_settled=unlink_if_settled
            )
    else:
        lk = state.lock
        if isinstance(lk, _RWLock) and lk.held_by_current_thread():
            with _pending_destroy_lock:
                _enqueue_retry_locked(state)
            return False
        with state.exclusive_lock():
            released_parent = _finalize_handle_state_locked(
                state, unlink_if_settled=unlink_if_settled
            )
    if released_parent:
        if retry_pending:
            _retry_pending_destroys()
        return True
    return False


def _retry_pending_destroys(continue_on_error: bool = False) -> None:
    """Retry native destruction for states whose finalizer received a non-freeing error or deferred lock/borrow.

    Every node stays linked in the shared queue until its own destroy outcome settles
    (freed, or ownership relinquished on an uncertain interrupted destroy), so an
    exception at any point never orphans an unattempted state. Normal runtime retries
    (``continue_on_error=False``) use non-blocking ``try_exclusive_lock()`` so cyclic-GC
    finalizers triggered while the same thread holds another handle's lock never deadlock;
    busy nodes remain safely linked for the next pass. With ``continue_on_error=True``
    (interpreter shutdown), an exception from one node does not skip remaining nodes.
    If a retry releases a ``borrowed_parent`` token, repeats once so any newly-unborrowed
    deferred parent settles promptly.
    """
    if continue_on_error:
        # Shutdown: process a snapshot so a concurrent unlink can never truncate the walk,
        # and keep going past ANY per-node exception (including BaseException).
        while True:
            released_any = False
            for snap in _pending_destroy_snapshot():
                try:
                    if _finalize_handle_state(
                        snap, retry_pending=False, blocking=True, unlink_if_settled=True
                    ):
                        released_any = True
                except BaseException:
                    pass
            if not released_any:
                break
        return
    while True:
        released_any = False
        with _pending_destroy_lock:
            node = _retry_head
        while node is not None:
            with _pending_destroy_lock:
                nxt = node.retry_next
            if _finalize_handle_state(
                node, retry_pending=False, blocking=False, unlink_if_settled=True
            ):
                released_any = True
            node = nxt
        if not released_any:
            break


def _shutdown_native_handles() -> None:
    """Single ordered interpreter-exit pass: finalize child handles, then parents, then retry failures.

    Running both steps in one callback makes the shutdown retry independent of whether
    another package registered ``weakref.finalize``'s own exit hook before Serval was
    imported (atexit is LIFO). Finalizing dependent child handles before parent handles
    (partitioned in a single pass, with ``borrowed_parent`` initialized before registration
    in ``_live_states``) guarantees borrowed parents are never destroyed before their dependents.
    """
    global _shutting_down
    try:
        with _live_lock:
            _shutting_down = True  # Later registrations are refused (cannot miss this pass).
            states = list(_live_states)
        children: list[HandleState] = []
        parents: list[HandleState] = []
        for st in states:
            if st.borrowed_parent is not None:
                children.append(st)
            else:
                parents.append(st)
        for st in children:
            try:
                _finalize_handle_state(st, retry_pending=False, blocking=True)
            except BaseException:
                pass
        for st in parents:
            try:
                _finalize_handle_state(st, retry_pending=False, blocking=True)
            except BaseException:
                pass
    finally:
        try:
            _retry_pending_destroys(continue_on_error=True)
        except BaseException:
            pass


atexit.register(_shutdown_native_handles)


class NativeHandle:
    """Base lifecycle mixin providing ``with ... as ...:``, idempotent ``close()``, and GC cleanup."""

    _state: HandleState
    _finalizer: weakref.finalize

    def _begin_init(self) -> None:
        """Atomically reserve this wrapper for exactly one initialization.

        Runs BEFORE any caller callbacks. A unique token is claimed with the atomic
        ``dict.setdefault``, so concurrent or re-entrant (e.g. from a caller's ``to_c()``
        hook) ``__init__`` calls on the same wrapper are rejected, preventing ``_state``
        (and its lock) from being swapped under concurrent method calls.
        """
        token = object()
        d = self.__dict__
        if "_state" in d or d.setdefault("_init_reserved", token) is not token:
            raise TypeError(
                f"{type(self).__name__} is already initialized; create a new instance "
                "instead of calling __init__ again"
            )

    def _create_handle(
        self,
        lib: ServalLib,
        destroy_fn: Any,
        type_name: str,
        operation: str,
        create_fn: Callable[[ctypes.c_void_p], int],
        *,
        shared_lock: bool = False,
        handle_kind: Optional[str] = None,
        borrowed_parent: Optional[HandleState] = None,
        borrow_token: Optional[object] = None,
    ) -> None:
        """Give the finalizer ownership of the out-slot BEFORE invoking native create.

        The zero-initialized out-slot is installed as the single owning ``state.slot``
        (under the handle lock) before entering C, so if creation is interrupted after C
        filled it (e.g. ``KeyboardInterrupt`` on the return path), every destroy path
        still claims and destroys it exactly once, while public methods and ``closed``
        never treat it as open. Only a successful create sets ``state.ready``.
        Native destroy functions accept NULL.

        When ``borrowed_parent`` and ``borrow_token`` are provided, they are stored on
        ``state`` BEFORE registering ``state`` in ``_live_states`` and released
        immediately under ``borrowed_parent.borrow_lock`` if creation fails without
        populating a non-NULL native handle.
        """
        if "_state" in self.__dict__:
            raise TypeError(f"{type_name} is already initialized")
        owned_by_state = False
        try:
            _retry_pending_destroys()
            raw_ptr = ctypes.c_void_p()
            state = HandleState(
                lib,
                destroy_fn,
                type_name,
                shared_lock=shared_lock,
                handle_kind=handle_kind,
                borrowed_parent=borrowed_parent,
                borrow_token=borrow_token,
            )
            null_on_ok = False
            st = int(Status.OK)
            # state.lock is held from registration through creation, so the exit pass (which
            # finalizes every registered state under its lock) can never miss this handle.
            with state.exclusive_lock():
                try:
                    with _live_lock:
                        if _shutting_down:
                            raise ServalLibraryError(
                                f"{type_name}: cannot create native handles during interpreter shutdown",
                                operation=operation,
                            )
                        _live_states.add(state)
                    self._state = state
                    self._finalizer = weakref.finalize(self, _finalize_handle_state, state)
                    state.slot = raw_ptr
                    owned_by_state = True
                    st = int(create_fn(raw_ptr))
                    if st != int(Status.OK):
                        state.slot = None  # Native create failed and leaves *out == NULL.
                        _finish_pending_parent_release_locked(state)
                    elif not raw_ptr.value:
                        state.slot = None
                        null_on_ok = True
                        _finish_pending_parent_release_locked(state)
                    else:
                        state.ready = True  # Single store publishes readiness; slot unchanged.
                except BaseException:
                    if state.slot is None or not raw_ptr.value:
                        _finish_pending_parent_release_locked(state)
                    raise
        except BaseException:
            if not owned_by_state and borrowed_parent is not None and borrow_token is not None:
                _release_borrowed_parent(borrowed_parent, borrow_token)
            raise
        if null_on_ok:
            self._finalizer.detach()
            raise ServalInternalError(
                f"{operation} returned OK with NULL native handle",
                status=Status.INTERNAL_ERROR,
                operation=operation,
            )
        if st != int(Status.OK):
            self._finalizer.detach()
            lib.check(st, operation)

    def _state_or_none(self) -> Optional[HandleState]:
        """The handle state, or ``None`` if initialization never installed one."""
        return object.__getattribute__(self, "__dict__").get("_state")

    def _require_state(
        self, operation: str, *, expected_kind: Optional[str] = None
    ) -> HandleState:
        """Return validated ``HandleState``, rejecting uninitialized or mismatched handles."""
        state = NativeHandle._state_or_none(self)
        if state is None:
            raise ServalClosedError(
                f"{type(self).__name__} handle was never initialized", operation=operation
            )
        if expected_kind is not None and (
            not isinstance(state, HandleState) or state.handle_kind != expected_kind
        ):
            raise TypeError(
                f"{operation} requires an initialized {expected_kind} handle "
                f"(got {type(self).__name__} backed by {getattr(state, 'type_name', type(state).__name__)})"
            )
        return state

    def _require_ptr_locked(
        self, operation: str, *, expected_kind: Optional[str] = None
    ) -> ctypes.c_void_p:
        state = NativeHandle._require_state(self, operation, expected_kind=expected_kind)
        slot = state.slot
        if slot is None or not state.ready:
            raise ServalClosedError(
                f"{state.type_name} handle has been closed",
                operation=operation,
            )
        return slot

    def _ensure_open(
        self, operation: str, *, expected_kind: Optional[str] = None
    ) -> None:
        """Fail fast with ``ServalClosedError`` before iterating inputs or pinning buffers."""
        state = NativeHandle._require_state(self, operation, expected_kind=expected_kind)
        with state.shared_lock():
            NativeHandle._require_ptr_locked(self, operation, expected_kind=expected_kind)

    def _on_closed_locked(self) -> None:
        """Idempotent hook run under the handle lock once the native handle is gone."""

    @property
    def closed(self) -> bool:
        """Return ``True`` if this handle has been closed (or was never initialized)."""
        state = NativeHandle._state_or_none(self)
        if state is None:
            return True
        with state.shared_lock():
            return state.slot is None or not state.ready

    def close(self) -> None:
        """Release native resources immediately. Idempotent.

        Claims the single owning slot before invoking native destroy so an asynchronous
        interruption (e.g., ``KeyboardInterrupt``) can never trigger a second destroy or
        use-after-free. On a known non-``OK`` return, restores the slot and keeps the GC
        finalizer attached for retryability. Refuses to close a handle while dependent
        borrowed handles (such as :class:`FountainRandomRepairIndex`) remain open.
        Wrapper-held per-handle payloads are released (idempotently, on every ``close()``
        of a closed handle too) once the native handle is gone or its destroy outcome is
        uncertain.
        """
        state = NativeHandle._state_or_none(self)
        if state is None:
            return  # Initialization never installed native state: nothing to release.
        detach = False
        released_parent = False
        with state.exclusive_lock():
            ptr = state.slot
            if ptr is None:
                state.scratch = None
                try:
                    released_parent = _finish_pending_parent_release_locked(state)
                finally:
                    self._on_closed_locked()
            else:
                n_borrows = state.active_borrow_count()
                if n_borrows > 0:
                    raise ServalInvalidArgumentError(
                        f"cannot close {state.type_name} while {n_borrows} "
                        "dependent handle(s) (e.g. FountainRandomRepairIndex) are still open; "
                        "close dependent handles first",
                        status=Status.INVALID_ARGUMENT,
                        operation=f"{state.type_name}.close",
                    )
                was_ready = state.ready
                freed_or_uncertain = True
                try:
                    state.slot = None
                    state.ready = False
                    status = int(state.destroy_fn(ptr))
                    freed_or_uncertain = status == int(Status.OK)
                    if not freed_or_uncertain:
                        # Known non-OK return (handle NOT freed): freed_or_uncertain is already
                        # False so an interrupt before restoring state.slot never releases any
                        # parent borrow while this handle remains live.
                        state.slot = ptr
                        state.ready = was_ready
                        state.lib.check(status, f"{state.type_name}.close")
                    detach = True
                finally:
                    if not freed_or_uncertain:
                        if state.slot is None:
                            state.slot = ptr
                            state.ready = was_ready
                    elif state.slot is None:
                        state.scratch = None
                        try:
                            # Release parent borrow under leaf ``parent.borrow_lock`` BEFORE
                            # unlocking ``state.lock`` so concurrent ``close()`` callers never
                            # observe ``closed == True`` while parent is still marked borrowed.
                            released_parent = _finish_pending_parent_release_locked(state)
                        finally:
                            self._on_closed_locked()
        if detach:
            self._finalizer.detach()
        if released_parent:
            _retry_pending_destroys()

    def __copy__(self) -> Any:
        state = NativeHandle._state_or_none(self)
        name = state.type_name if state is not None else type(self).__name__
        raise TypeError(f"{name} handles own native state and cannot be copied")

    def __deepcopy__(self, memo: Any) -> Any:
        state = NativeHandle._state_or_none(self)
        name = state.type_name if state is not None else type(self).__name__
        raise TypeError(f"{name} handles own native state and cannot be copied")

    def __enter__(self) -> Any:
        NativeHandle._ensure_open(self, "__enter__")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# ============================================================================
# Shared Reusable Thread Pool (Sync, Intrusively Reference-Counted)
# ============================================================================


class ThreadPool(NativeHandle):
    """Reusable shared worker pool (``serval_thread_pool_t``) safe to share across threads.

    Attach to multiple independent :class:`FountainEncoder`, :class:`FountainDecoder`,
    :class:`StreamEncoder`, or :class:`StreamDecoder` handles via ``pool=...`` (spawning
    zero private per-handle worker threads), or pass directly to concurrent ``const``
    repair emission and stateless ``fountain_decode_block*`` calls.

    Lifetime & concurrency:
      - Concurrent calls borrowing the same ``ThreadPool`` acquire a shared read lock and
        execute in parallel with the GIL released (non-queuing single-dispatcher contract:
        overlapping dispatches run inline on their calling thread with zero lock contention).
      - ``close()`` acquires the exclusive write lock so in-flight borrowed calls finish
        before releasing the Python wrapper's reference; handles already created with
        ``pool=...`` retain their own native intrusive reference and stay valid even after
        ``pool.close()``.
    """

    def __init__(self, num_threads: int = 1) -> None:
        self._begin_init()
        n = check_uint32(num_threads, "num_threads")
        lib = get_library()
        self._create_handle(
            lib,
            lib.serval_thread_pool_destroy,
            "ThreadPool",
            "ThreadPool.__init__",
            lambda out_ptr: lib.serval_thread_pool_create(n, ctypes.byref(out_ptr)),
            shared_lock=True,
            handle_kind=HANDLE_KIND_THREAD_POOL,
        )

    @property
    def num_threads(self) -> int:
        """Return effective execution thread count in ``[1, SERVAL_MAX_THREADS]``."""
        op = "ThreadPool.num_threads"
        state = _extract_pool_state(self, op)
        with state.shared_lock():
            ptr = _require_pool_ptr_locked(state, op)
            return int(state.lib.serval_thread_pool_num_threads(ptr))


def _extract_pool_state(pool: Any, operation: str) -> HandleState:
    """Validate that ``pool`` is backed by a genuine ``serval_thread_pool_t`` state.

    Guards against multiple-inheritance handle confusion (e.g. a subclass of both
    ``StreamEncoder`` and ``ThreadPool`` initialized via ``StreamEncoder.__init__``).
    """
    if not isinstance(pool, ThreadPool):
        raise TypeError(f"pool must be ThreadPool or None (not {type(pool).__name__})")
    state = NativeHandle._state_or_none(pool)
    if state is None:
        raise ServalClosedError("ThreadPool handle was never initialized", operation=operation)
    if not isinstance(state, HandleState) or state.handle_kind != HANDLE_KIND_THREAD_POOL:
        raise TypeError(
            f"pool must be an initialized ThreadPool handle "
            f"(got {type(pool).__name__} backed by {getattr(state, 'type_name', type(state).__name__)})"
        )
    return state


def _require_pool_ptr_locked(state: HandleState, operation: str) -> ctypes.c_void_p:
    slot = state.slot
    if slot is None or not state.ready:
        raise ServalClosedError(f"{state.type_name} handle has been closed", operation=operation)
    return slot


def validate_pool_arg(pool: Optional[ThreadPool], operation: str) -> None:
    """Validate optional ``pool`` type and fail fast if closed BEFORE pinning buffers."""
    if pool is None:
        return
    state = _extract_pool_state(pool, operation)
    with state.shared_lock():
        _require_pool_ptr_locked(state, operation)


class _PoolBorrow:
    """Scoped shared borrow of an optional :class:`ThreadPool` matching ``expected_lib``."""

    __slots__ = ("_pool", "_expected_lib", "_op", "_guard")

    def __init__(
        self,
        pool: Optional[ThreadPool],
        expected_lib: ServalLib,
        operation: str,
    ) -> None:
        self._pool = pool
        self._expected_lib = expected_lib
        self._op = operation
        self._guard: Any = None

    def __enter__(self) -> Optional[ctypes.c_void_p]:
        if self._guard is not None:
            raise RuntimeError("_PoolBorrow is already entered")
        pool = self._pool
        if pool is None:
            return None
        state = _extract_pool_state(pool, self._op)
        guard = state.shared_lock()
        is_rw_guard = isinstance(guard, _SharedLockGuard)
        entered = False
        try:
            guard.__enter__()
            entered = True
            self._guard = guard
            ptr = _require_pool_ptr_locked(state, self._op)
            if state.lib is not self._expected_lib:
                raise ServalInvalidArgumentError(
                    "pool belongs to a different loaded libserval instance",
                    status=Status.INVALID_ARGUMENT,
                    operation=self._op,
                )
            if state.destroy_fn is not getattr(
                self._expected_lib, "serval_thread_pool_destroy", None
            ):
                raise TypeError(
                    f"pool must be an initialized ThreadPool handle "
                    f"(got {type(pool).__name__})"
                )
            return ptr
        except BaseException:
            self._guard = None
            if is_rw_guard or entered:
                guard.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            guard = self._guard
            if guard is not None:
                if isinstance(guard, _SharedLockGuard):
                    guard.__exit__(exc_type, exc_val, exc_tb)
                    self._guard = None
                else:
                    self._guard = None
                    guard.__exit__(exc_type, exc_val, exc_tb)
        except BaseException:
            guard = self._guard
            if guard is not None:
                try:
                    guard.__exit__(exc_type, exc_val, exc_tb)
                finally:
                    self._guard = None
            raise

    def __del__(self) -> None:
        guard = getattr(self, "_guard", None)
        if guard is not None:
            try:
                guard.__exit__(None, None, None)
            finally:
                self._guard = None


def borrow_pool(
    pool: Optional[ThreadPool],
    expected_lib: ServalLib,
    operation: str,
) -> _PoolBorrow:
    """Return a context manager borrowing ``pool``'s native pointer under its shared lock."""
    return _PoolBorrow(pool, expected_lib, operation)
