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
from typing import Any, Callable, Optional, Union

from .errors import (
    ServalClosedError,
    ServalInternalError,
    ServalLibraryError,
    ServalOutOfMemoryError,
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

SERVAL_STREAM_MIN_WINDOW: int = 16
SERVAL_STREAM_MAX_WINDOW: int = 16384
SERVAL_STREAM_MIN_CHUNK_SIZE: int = 16
SERVAL_STREAM_MAX_CHUNK_SIZE: int = 256
SERVAL_STREAM_MAX_ACTIVE_REPAIRS: int = 65536
SERVAL_STREAM_REPAIR_FLAG_GF32: int = 0x0001
SERVAL_STREAM_REPAIR_HEADER_BYTES: int = 32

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


class StreamParityField(IntEnum):
    """Mode 2 parity coset field (matches ``serval_stream_parity_field_t``)."""

    GF16 = 0
    GF32 = 1


class StreamChunkSchedule(IntEnum):
    """Mode 2 chunk commit schedule (matches ``serval_stream_chunk_schedule_t``)."""

    FLAT256 = 0
    DYADIC_RAMP = 1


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


def check_uint16(value: Any, name: str) -> int:
    return _check_unsigned(value, name, UINT16_MAX, "uint16_t")


def check_uint32(value: Any, name: str) -> int:
    return _check_unsigned(value, name, UINT32_MAX, "uint32_t")


def check_uint64(value: Any, name: str) -> int:
    return _check_unsigned(value, name, UINT64_MAX, "uint64_t")


def check_size(value: Any, name: str) -> int:
    return _check_unsigned(value, name, SIZE_MAX, "size_t")


def check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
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


# ============================================================================
# Uniform Zero-Copy Buffer Pinning & O(n log n) Disjointness Check
# ============================================================================

U8_PTR = ctypes.POINTER(ctypes.c_uint8)
U8_PTR_PTR = ctypes.POINTER(U8_PTR)
U32_PTR = ctypes.POINTER(ctypes.c_uint32)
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

    def covering_source_retained(cur: Any, candidates: list[Any]) -> bool:
        """True iff a writable source view covers ``cur``'s bytes; retain a fresh export of it."""
        start = ctypes.addressof(cur)
        end = start + ctypes.sizeof(cur)
        for cand in candidates:
            if type(cand) is not memoryview:
                continue
            try:
                src = memoryview(cand)
            except (TypeError, ValueError, BufferError):
                continue
            keep = False
            try:
                if src.readonly or not src.c_contiguous or src.nbytes == 0:
                    continue
                probe = ctypes.c_char.from_buffer(src)
                try:
                    src_start = ctypes.addressof(probe)
                finally:
                    # Release the probe's own from_buffer export explicitly, so even a saved
                    # traceback that keeps `probe` alive cannot keep the source locked.
                    pobj = _CDATA_OBJECTS.__get__(probe, type(probe))
                    if type(pobj) is memoryview:
                        pobj.release()  # Allocation-free release path.
                    elif type(pobj) is dict:
                        for pv in pobj.values():
                            if type(pv) is memoryview:
                                pv.release()
                    del probe
                if src_start <= start and end <= src_start + src.nbytes:
                    if retain is not None:
                        retain.append(src)
                        keep = True
                    return True
            except (TypeError, ValueError, BufferError):
                continue
            finally:
                if not keep:
                    src.release()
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
        try:
            cur_mv = memoryview(cur)
        except (TypeError, ValueError, BufferError) as exc:
            raise TypeError(
                f"{name}: backing object {type(cur).__name__!s} does not export a byte-safe buffer"
            ) from exc
        keepalive.append(cur_mv)
        own_exports[id(cur_mv)] = id(cur)
        try:
            visit(cur_mv, via_export=True)
        finally:
            cur_mv.release()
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
            try:
                own_mv = memoryview(cur)
            except (TypeError, ValueError, BufferError) as exc:
                raise TypeError(f"{name}: ctypes object does not export a byte-safe buffer") from exc
            try:
                check_view_format(own_mv)
            finally:
                own_mv.release()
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
            raw_mv = nd_attr("data")
            try:
                check_view_format(raw_mv)
            finally:
                raw_mv.release()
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
        "_pb",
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
        pb: Optional[_PyBuffer] = None,
        keepalive: Any = None,
        retain: Optional[list[memoryview]] = None,
    ) -> None:
        self.ptr = ptr
        self.addr = addr
        self.nbytes = nbytes
        self.is_write = is_write
        self.disjoint_provable = disjoint_provable
        self._mv: Optional[memoryview] = mv
        self._mv_cast: Optional[memoryview] = mv_cast
        self._pb: Optional[_PyBuffer] = pb
        self._keepalive: Any = keepalive
        self._retain: Optional[list[memoryview]] = retain

    def release(self) -> None:
        """Release all buffer exports in strict reverse acquisition order."""
        self.ptr = None
        self.addr = 0
        self._keepalive = None
        pb = self._pb
        if pb is not None:
            self._pb = None
            if _py_release_buffer is not None:
                _py_release_buffer(ctypes.byref(pb))
        mv_cast = self._mv_cast
        if mv_cast is not None:
            self._mv_cast = None
            mv_cast.release()
        mv = self._mv
        if mv is not None:
            self._mv = None
            mv.release()
        retain = self._retain
        if retain:
            self._retain = None
            while retain:
                retain.pop().release()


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
    mv = memoryview(obj)
    mv_cast: Optional[memoryview] = None
    pb: Optional[_PyBuffer] = None
    try:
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

        if _USE_CPYTHON_GETBUFFER and _py_get_buffer is not None:
            buf_struct = _PyBuffer()
            # PyBUF_SIMPLE == 0; ctypes.pythonapi raises automatically on -1 without needing release.
            rc = _py_get_buffer(mv, ctypes.byref(buf_struct), 0)
            if rc != 0:
                raise BufferError(f"{name}: PyObject_GetBuffer failed with rc={rc}")
            pb = buf_struct
            if pb.buf is None or pb.len != n:
                raise BufferError(f"{name}: unexpected Py_buffer length {pb.len} != {n}")
            addr = int(pb.buf)
            ptr = ctypes.cast(addr, U8_PTR)
            return PinnedBuffer(
                ptr=ptr,
                addr=addr,
                nbytes=n,
                is_write=False,
                disjoint_provable=True,
                mv=mv,
                pb=pb,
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
        if pb is not None and _py_release_buffer is not None:
            _py_release_buffer(ctypes.byref(pb))
        if mv_cast is not None:
            mv_cast.release()
        mv.release()
        raise


def pin_writable_buffer(obj: Any, *, name: str = "out") -> PinnedBuffer:
    """Pin any byte-safe, C-contiguous writable buffer for zero-copy native writes."""
    if isinstance(obj, str):
        raise TypeError(f"{name} must be a writable bytes-like object, not str")
    retain: list[memoryview] = []  # Allocated BEFORE the export so no export can leak.
    mv = memoryview(obj)
    mv_cast: Optional[memoryview] = None
    try:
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
        if mv_cast is not None:
            mv_cast.release()
        mv.release()
        while retain:
            retain.pop().release()
        raise


class BufferPinSet:
    """Manages multiple pinned buffers with reverse-order cleanup and O(n log n) overlap checking."""

    __slots__ = ("pins",)

    def __init__(self) -> None:
        self.pins: list[PinnedBuffer] = []

    def _register(self, pin: PinnedBuffer) -> PinnedBuffer:
        try:
            self.pins.append(pin)
        except BaseException:
            pin.release()
            raise
        return pin

    def add_readonly(
        self,
        obj: Any,
        *,
        name: str = "data",
        need_provable_disjoint: bool = False,
    ) -> PinnedBuffer:
        pin = pin_readonly_buffer(obj, name=name, need_provable_disjoint=need_provable_disjoint)
        return self._register(pin)

    def add_writable(self, obj: Any, *, name: str = "out") -> PinnedBuffer:
        pin = pin_writable_buffer(obj, name=name)
        return self._register(pin)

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
        while self.pins:
            pin = self.pins.pop()
            pin.release()

    def __enter__(self) -> BufferPinSet:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release_all()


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

        # Mode 1 Pure Helpers
        self.serval_fountain_regime_name = bind("serval_fountain_regime_name", [c_uint32], c_char_p)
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

        # Mode 1 Fountain Encoder
        self.serval_fountain_encoder_create = bind(
            "serval_fountain_encoder_create",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_void_pp],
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

        # Mode 1 Fountain Decoder
        self.serval_fountain_decoder_create = bind(
            "serval_fountain_decoder_create",
            [c_uint32, c_size_t, ctypes.POINTER(CFountainConfig), c_void_pp],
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

        # Mode 2 Stream Encoder
        self.serval_stream_encoder_create = bind(
            "serval_stream_encoder_create",
            [ctypes.POINTER(CStreamConfig), c_void_pp],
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
    sys_found = ctypes.util.find_library("serval")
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
    """

    __slots__ = ("lock", "lib", "destroy_fn", "slot", "ready", "type_name", "retry_next", "__weakref__")

    def __init__(self, lib: ServalLib, destroy_fn: Any, type_name: str) -> None:
        self.lock = threading.Lock()
        self.lib = lib
        self.destroy_fn = destroy_fn
        self.slot: Optional[ctypes.c_void_p] = None
        self.ready = False
        self.type_name = type_name
        self.retry_next: Optional[HandleState] = None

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


def _finalize_handle_state(state: HandleState) -> None:
    """GC/exit finalizer: destroy once; on a known non-freeing error keep a retry owner."""
    with state.lock:
        ptr = state.slot
        if ptr is None:
            return
        was_ready = state.ready
        # Claim the single owning slot BEFORE entering C so an asynchronous interruption
        # can never cause a double destroy (outcome uncertain -> never retried).
        state.slot = None
        state.ready = False
        status = int(state.destroy_fn(ptr))
        if status != int(Status.OK):
            # Known non-OK return: the native handle was NOT freed. The weakref.finalize
            # registration is already consumed, so establish the retry owner BEFORE
            # releasing state.lock (lock order: state.lock -> queue lock; allocation-free).
            state.slot = ptr
            state.ready = was_ready
            with _pending_destroy_lock:
                _enqueue_retry_locked(state)


def _retry_pending_destroys(continue_on_error: bool = False) -> None:
    """Retry native destruction for states whose finalizer received a non-freeing error.

    Every node stays linked in the shared queue until its own destroy outcome settles
    (freed, or ownership relinquished on an uncertain interrupted destroy), so an
    exception at any point never orphans an unattempted state. The settled check and the
    unlink happen under the node's ``state.lock`` so a concurrent retry that restored and
    requeued the slot can never be unlinked. With ``continue_on_error`` (interpreter
    shutdown), an exception from one node does not skip the remaining nodes.
    """
    if continue_on_error:
        # Shutdown: process a snapshot so a concurrent unlink can never truncate the walk,
        # and keep going past ANY per-node exception (including BaseException).
        for snap in _pending_destroy_snapshot():
            try:
                _finalize_handle_state(snap)
                with snap.lock:
                    if snap.slot is None:
                        with _pending_destroy_lock:
                            _unlink_retry_locked(snap)
            except BaseException:
                pass
        return
    with _pending_destroy_lock:
        node = _retry_head
    while node is not None:
        with _pending_destroy_lock:
            nxt = node.retry_next
        _finalize_handle_state(node)  # Leaves the node linked on another non-freeing error.
        with node.lock:
            if node.slot is None:
                with _pending_destroy_lock:
                    _unlink_retry_locked(node)
        node = nxt


def _shutdown_native_handles() -> None:
    """Single ordered interpreter-exit pass: finalize every live handle, then retry failures.

    Running both steps in one callback makes the shutdown retry independent of whether
    another package registered ``weakref.finalize``'s own exit hook before Serval was
    imported (atexit is LIFO). Finalizers that run later find their state already closed.
    """
    global _shutting_down
    try:
        with _live_lock:
            _shutting_down = True  # Later registrations are refused (cannot miss this pass).
            states = list(_live_states)
        for st in states:
            try:
                _finalize_handle_state(st)  # Waits for any in-flight creation (state.lock).
            except BaseException:
                pass  # One handle's failure (even KeyboardInterrupt) never skips the rest.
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
    ) -> None:
        """Give the finalizer ownership of the out-slot BEFORE invoking native create.

        The zero-initialized out-slot is installed as the single owning ``state.slot``
        (under the handle lock) before entering C, so if creation is interrupted after C
        filled it (e.g. ``KeyboardInterrupt`` on the return path), every destroy path
        still claims and destroys it exactly once, while public methods and ``closed``
        never treat it as open. Only a successful create sets ``state.ready``.
        Native destroy functions accept NULL.
        """
        if "_state" in self.__dict__:
            raise TypeError(f"{type_name} is already initialized")
        _retry_pending_destroys()
        raw_ptr = ctypes.c_void_p()
        state = HandleState(lib, destroy_fn, type_name)
        null_on_ok = False
        # state.lock is held from registration through creation, so the exit pass (which
        # finalizes every registered state under its lock) can never miss this handle.
        with state.lock:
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
            st = int(create_fn(raw_ptr))
            if st != int(Status.OK):
                state.slot = None  # Native create failed and leaves *out == NULL.
            elif not raw_ptr.value:
                state.slot = None
                null_on_ok = True
            else:
                state.ready = True  # Single store publishes readiness; slot unchanged.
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
        return self.__dict__.get("_state")

    def _require_ptr_locked(self, operation: str) -> ctypes.c_void_p:
        state = self._state_or_none()
        if state is None:
            raise ServalClosedError(
                f"{type(self).__name__} handle was never initialized", operation=operation
            )
        slot = state.slot
        if slot is None or not state.ready:
            raise ServalClosedError(
                f"{state.type_name} handle has been closed",
                operation=operation,
            )
        return slot

    def _ensure_open(self, operation: str) -> None:
        """Fail fast with ``ServalClosedError`` before iterating inputs or pinning buffers."""
        state = self._state_or_none()
        if state is None:
            raise ServalClosedError(
                f"{type(self).__name__} handle was never initialized", operation=operation
            )
        with state.lock:
            self._require_ptr_locked(operation)

    def _on_closed_locked(self) -> None:
        """Idempotent hook run under the handle lock once the native handle is gone."""

    @property
    def closed(self) -> bool:
        """Return ``True`` if this handle has been closed (or was never initialized)."""
        state = self._state_or_none()
        if state is None:
            return True
        with state.lock:
            return state.slot is None or not state.ready

    def close(self) -> None:
        """Release native resources immediately. Idempotent.

        Claims the single owning slot before invoking native destroy so an asynchronous
        interruption (e.g., ``KeyboardInterrupt``) can never trigger a second destroy or
        use-after-free. On a known non-``OK`` return, restores the slot and keeps the GC
        finalizer attached for retryability. Wrapper-held per-handle payloads are released
        (idempotently, on every ``close()`` of a closed handle too) once the native handle
        is gone or its destroy outcome is uncertain.
        """
        state = self._state_or_none()
        if state is None:
            return  # Initialization never installed native state: nothing to release.
        detach = False
        with state.lock:
            ptr = state.slot
            if ptr is None:
                self._on_closed_locked()
                return
            was_ready = state.ready
            state.slot = None
            state.ready = False
            freed_or_uncertain = True
            try:
                status = int(state.destroy_fn(ptr))
                if status != int(Status.OK):
                    # Known non-OK return (handle NOT freed): restore retryability & keep finalizer!
                    state.slot = ptr
                    state.ready = was_ready
                    freed_or_uncertain = False
                    state.lib.check(status, f"{state.type_name}.close")
                detach = True
            finally:
                if freed_or_uncertain:
                    self._on_closed_locked()
        if detach:
            self._finalizer.detach()

    def __copy__(self) -> Any:
        raise TypeError(f"{self._state.type_name} handles own exclusive native state and cannot be copied")

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError(f"{self._state.type_name} handles own exclusive native state and cannot be copied")

    def __enter__(self) -> Any:
        self._ensure_open("__enter__")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
