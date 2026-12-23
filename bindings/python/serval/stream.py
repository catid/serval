"""Unified zero-payload-copy Python wrapper for Serval (SERVAL_1.0, exact 21 C99 exports)."""

from __future__ import annotations

import ctypes
import itertools
import operator
import sys
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Union

from ._ffi import (
    SERVAL_ALIGNMENT_BYTES,
    SERVAL_AUTO,
    SERVAL_NONE,
    CServalDecoderLimits,
    CServalFrame,
    CServalMutSpan,
    CServalPacket,
    CServalPlan,
    CServalRequest,
    CServalSpan,
    CServalStats,
    CServalStreamParams,
    load_library,
)

_LIB = load_library()

BufferLike = Union[bytes, bytearray, memoryview]
WritableBufferLike = Union[bytearray, memoryview]

NONE_LIMIT = SERVAL_NONE

_U32_MAX = 0xFFFF_FFFF
_U64_MAX = 0xFFFF_FFFF_FFFF_FFFF
_USIZE_MAX = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1


def _u_checked(val: int, max_val: int, name: str) -> int:
    if isinstance(val, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    iv = operator.index(val)
    if iv < 0 or iv > max_val:
        raise ValueError(f"{name}={iv} out of unsigned range [0, {max_val}]")
    return iv


def _u32(val: int, name: str) -> int:
    return _u_checked(val, _U32_MAX, name)


def _u64(val: int, name: str) -> int:
    return _u_checked(val, _U64_MAX, name)


def _usize(val: int, name: str) -> int:
    return _u_checked(val, _USIZE_MAX, name)


def _enum_u32(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int/IntEnum, not {type(val).__name__}")
    return _u32(val, name)


def _normalize_code_seed(raw: object) -> bytes:
    if isinstance(raw, (int, bool, str)):
        raise TypeError("code_seed must be a 32-byte buffer or iterable of byte integers")
    if isinstance(raw, bytes):
        seed_bytes = raw
    elif isinstance(raw, (bytearray, memoryview)):
        seed_bytes = bytes(raw)
    else:
        try:
            mv = memoryview(raw)  # type: ignore[arg-type]
        except TypeError:
            try:
                items = list(itertools.islice(raw, 33))  # type: ignore[arg-type]
                seed_bytes = bytes(items)
            except (TypeError, ValueError) as exc:
                raise ValueError("code_seed must be convertible to 32 bytes") from exc
        else:
            try:
                seed_bytes = mv.tobytes()
            finally:
                mv.release()
    if len(seed_bytes) != 32:
        raise ValueError(f"code_seed must be exactly 32 bytes, got {len(seed_bytes)}")
    return seed_bytes


# Zero-copy CPython buffer protocol bridge (PyObject_GetBuffer / PyBuffer_Release),
# with automatic safe memoryview fallback on PyPy, GraalPy, or Py_TRACE_REFS debug builds (S-10).
_PyBUF_SIMPLE = 0x0000
_PyBUF_WRITABLE = 0x0001

_USE_FAST_CPYTHON_PYBUF = (
    sys.implementation.name == "cpython"
    and not hasattr(sys, "getobjects")
    and hasattr(ctypes, "pythonapi")
)


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_void_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
        ("_pad0", ctypes.c_void_p),
        ("_pad1", ctypes.c_void_p),
    ]


if _USE_FAST_CPYTHON_PYBUF:
    _PYAPI = ctypes.pythonapi
    _PYAPI.PyObject_GetBuffer.argtypes = [
        ctypes.py_object,
        ctypes.POINTER(_PyBuffer),
        ctypes.c_int,
    ]
    _PYAPI.PyObject_GetBuffer.restype = ctypes.c_int
    _PYAPI.PyBuffer_IsContiguous.argtypes = [ctypes.POINTER(_PyBuffer), ctypes.c_char]
    _PYAPI.PyBuffer_IsContiguous.restype = ctypes.c_int
    _PYAPI.PyBuffer_Release.argtypes = [ctypes.POINTER(_PyBuffer)]
    _PYAPI.PyBuffer_Release.restype = None
else:
    _PYAPI = None  # type: ignore[assignment]


class _PinnedBuffer:
    __slots__ = ("ptr", "nbytes", "_pybuf", "_has_pybuf", "_mv", "_keep")

    def __init__(self, obj: object, writable: bool, force_fallback: bool = False) -> None:
        self._has_pybuf = False
        self._mv: Optional[memoryview] = None
        self._keep: object = None
        if _USE_FAST_CPYTHON_PYBUF and not force_fallback:
            view = _PyBuffer()
            flags = _PyBUF_WRITABLE if writable else _PyBUF_SIMPLE
            try:
                rc = _PYAPI.PyObject_GetBuffer(obj, ctypes.byref(view), flags)
            except BufferError as exc:
                kind = "writable and C-contiguous" if writable else "C-contiguous"
                raise ValueError(f"Buffer must be {kind}") from exc
            if rc != 0:
                kind = "writable and C-contiguous" if writable else "C-contiguous"
                raise ValueError(f"Buffer must be {kind}")
            if _PYAPI.PyBuffer_IsContiguous(ctypes.byref(view), b"C") != 1:
                _PYAPI.PyBuffer_Release(ctypes.byref(view))
                raise ValueError("Buffer must be C-contiguous")
            self._pybuf = view
            self._has_pybuf = True
            n = int(view.len)
            self.nbytes = n
            self.ptr = 0 if (n == 0 or view.buf is None) else int(view.buf)
        else:
            try:
                mv = memoryview(obj)  # type: ignore[arg-type]
            except TypeError as exc:
                kind = "writable and C-contiguous" if writable else "C-contiguous"
                raise ValueError(f"Buffer must be {kind}") from exc
            if not mv.c_contiguous:
                mv.release()
                raise ValueError("Buffer must be C-contiguous")
            if writable and mv.readonly:
                mv.release()
                raise ValueError("Buffer must be writable and C-contiguous")
            n = int(mv.nbytes)
            self.nbytes = n
            if n == 0:
                self._mv = mv
                self.ptr = 0
            elif not mv.readonly:
                bview = mv.cast("B") if mv.format != "B" or mv.ndim != 1 else mv
                if bview is not mv:
                    mv.release()
                arr = (ctypes.c_uint8 * n).from_buffer(bview)
                self._mv = bview
                self._keep = arr
                self.ptr = ctypes.addressof(arr)
            else:
                raw_copy = mv.tobytes()
                mv.release()
                arr_ro = ctypes.create_string_buffer(raw_copy, n)
                self._keep = arr_ro
                self.ptr = ctypes.addressof(arr_ro)

    def release(self) -> None:
        if self._has_pybuf:
            self._has_pybuf = False
            _PYAPI.PyBuffer_Release(ctypes.byref(self._pybuf))
        if self._mv is not None:
            self._keep = None
            self._mv.release()
            self._mv = None

    def __enter__(self) -> _PinnedBuffer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


class Status(IntEnum):
    OK = 0
    DEFERRED = 1
    DUPLICATE = 2
    DEPENDENT = 3
    EXPIRED = 4

    INVALID = -1
    SIZE = -2
    ALIGNMENT = -3
    CAPACITY = -4
    INCONSISTENT = -5
    UNSUPPORTED = -6
    EXHAUSTED = -7
    NO_MEMORY = -8
    EMPTY = -9
    DRAIN = -10


class ISA(IntEnum):
    AUTO = 0
    SCALAR = 1
    NEON = 2
    SSSE3 = 3
    AVX128 = 4
    AVX2 = 5
    AVX2_GFNI = 6
    AVX512 = 7
    AVX512_GFNI = 8
    WASM_SIMD128 = 9


class Mode(IntEnum):
    AUTO = 0
    GENERAL = 1
    TINY = 2
    PRIORITY = 3
    PRIORITY_8 = 4
    PRIORITY_16 = 5


class Framing(IntEnum):
    VARLEN = 0
    FIXED_SIZE = 1


class Priority(IntEnum):
    HIGH = 0
    MED = 1
    LOW = 2


class Scope(IntEnum):
    NORMAL = 0
    HIGH_ONLY = 1
    HIGH_MED = 2
    ALL = 3
    TAIL = 4


class Outcome(IntEnum):
    ACCEPTED = 0
    DEFERRED = 1
    DUPLICATE = 2
    DEPENDENT = 3
    EXPIRED = 4


def version() -> str:
    raw = _LIB.serval_version()
    return raw.decode("ascii") if raw else "1.0.0"


def status_string(code: int) -> str:
    raw = _LIB.serval_status_string(int(code))
    return raw.decode("ascii") if raw else "SERVAL_UNKNOWN_STATUS"


def active_isa() -> ISA:
    return ISA(int(_LIB.serval_active_isa()))


def isa_supported(isa: ISA) -> bool:
    return bool(_LIB.serval_isa_supported(_enum_u32(isa, "isa")))


class ServalError(RuntimeError):
    def __init__(
        self,
        code: int,
        required_bytes: Optional[int] = None,
        done: Optional[int] = None,
        *,
        frames: tuple[Frame, ...] = (),
        outcomes: tuple[Outcome, ...] = (),
    ) -> None:
        self.code = int(code)
        self.required_bytes = required_bytes
        self.done = done
        self.frames = frames
        self.outcomes = outcomes
        try:
            self.status: Optional[Status] = Status(self.code)
        except ValueError:
            self.status = None
        self.name = status_string(self.code)
        extras: list[str] = []
        if required_bytes is not None:
            extras.append(f"required={required_bytes}")
        if done is not None:
            extras.append(f"done={done}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        super().__init__(f"{self.name} ({self.code}){suffix}")


def _check(rc: int, required: Optional[int] = None, done: Optional[int] = None) -> None:
    if rc != Status.OK:
        raise ServalError(rc, required, done)


def _map_outcome(rc: int, done: Optional[int] = None) -> Outcome:
    if rc >= 0:
        return Outcome(rc)
    raise ServalError(rc, done=done)


def _alloc_aligned_workspace(nbytes: int) -> tuple[ctypes.Array[ctypes.c_uint8], int, int]:
    cap = max(_usize(nbytes, "workspace_bytes"), SERVAL_ALIGNMENT_BYTES)
    raw = (ctypes.c_uint8 * (cap + SERVAL_ALIGNMENT_BYTES))()
    base = ctypes.addressof(raw)
    aligned = (base + (SERVAL_ALIGNMENT_BYTES - 1)) & ~(SERVAL_ALIGNMENT_BYTES - 1)
    return raw, aligned, cap


@dataclass
class DecoderLimits:
    max_active_erasures: int = 0
    reorder_packets: int = 0
    pending_repairs: int = 0
    isa: ISA = ISA.AUTO

    def _to_c(self) -> CServalDecoderLimits:
        cl = CServalDecoderLimits()
        cl.max_active_erasures = _u32(self.max_active_erasures, "max_active_erasures")
        cl.reorder_packets = _u32(self.reorder_packets, "reorder_packets")
        cl.pending_repairs = _u32(self.pending_repairs, "pending_repairs")
        cl.isa = _enum_u32(self.isa, "isa")
        cl.on_recovered = None
        cl.user_context = None
        return cl


@dataclass(frozen=True)
class Plan:
    encoder_workspace_bytes: int
    decoder_workspace_bytes: int
    max_repair_bytes: int
    window_packets: int
    max_packet_bytes: int
    resolved_mode: Mode
    framing: Framing
    max_active_erasures: int
    reorder_packets: int
    pending_repairs: int
    resolved_isa: ISA


@dataclass
class StreamParams:
    epoch: int = 0
    window_packets: int = 128
    max_packet_bytes: int = 1408
    mode: Mode = Mode.AUTO
    framing: Framing = Framing.VARLEN
    code_seed: Union[BufferLike, Iterable[int]] = b"\x00" * 32

    def __post_init__(self) -> None:
        self.code_seed = _normalize_code_seed(self.code_seed)

    def _to_c(self) -> CServalStreamParams:
        seed_bytes = _normalize_code_seed(self.code_seed)
        self.code_seed = seed_bytes
        cp = CServalStreamParams()
        cp.epoch = _u64(self.epoch, "epoch")
        cp.window_packets = _u32(self.window_packets, "window_packets")
        cp.max_packet_bytes = _u32(self.max_packet_bytes, "max_packet_bytes")
        cp.mode = _enum_u32(self.mode, "mode")
        cp.framing = _enum_u32(self.framing, "framing")
        ctypes.memmove(cp.code_seed, seed_bytes, 32)
        return cp

    def plan(self, limits: Optional[DecoderLimits] = None) -> Plan:
        return make_plan(self, limits)

    def max_repair_bytes(self) -> int:
        return self.plan().max_repair_bytes


def make_plan(params: StreamParams, limits: Optional[DecoderLimits] = None) -> Plan:
    cp = params._to_c()
    cplan = CServalPlan()
    if limits is None:
        rc = _LIB.serval_plan(ctypes.byref(cp), None, ctypes.byref(cplan))
    else:
        cl = limits._to_c()
        rc = _LIB.serval_plan(ctypes.byref(cp), ctypes.byref(cl), ctypes.byref(cplan))
    _check(rc)
    return Plan(
        encoder_workspace_bytes=int(cplan.encoder_workspace_bytes),
        decoder_workspace_bytes=int(cplan.decoder_workspace_bytes),
        max_repair_bytes=int(cplan.max_repair_bytes),
        window_packets=int(cplan.window_packets),
        max_packet_bytes=int(cplan.max_packet_bytes),
        resolved_mode=Mode(int(cplan.resolved_mode)),
        framing=Framing(int(cplan.framing)),
        max_active_erasures=int(cplan.max_active_erasures),
        reorder_packets=int(cplan.reorder_packets),
        pending_repairs=int(cplan.pending_repairs),
        resolved_isa=ISA(int(cplan.resolved_isa)),
    )


@dataclass(frozen=True)
class Request:
    scope: Scope = Scope.NORMAL
    span: int = 0
    max_source_bytes: int = 0

    def _to_c(self) -> CServalRequest:
        return CServalRequest(
            _enum_u32(self.scope, "scope"),
            _u32(self.span, "span"),
            _u32(self.max_source_bytes, "max_source_bytes"),
        )


@dataclass(frozen=True)
class Frame:
    end: int
    bytes: int
    flags: int = 0


@dataclass(frozen=True)
class Packet:
    seq: int
    bytes: int
    priority: Priority


@dataclass(frozen=True)
class Stats:
    recovered: int
    dependent: int
    inconsistent: int
    expired: int
    projected: int
    pivots: int
    variables: int
    deferred: int
    queued: int


class Encoder:
    def __init__(self, params: StreamParams, isa: ISA = ISA.AUTO) -> None:
        self._lock = threading.Lock()
        self._handle = ctypes.c_void_p(0)
        self._ws_raw: Optional[ctypes.Array[ctypes.c_uint8]] = None
        isa_u = _enum_u32(isa, "isa")
        pl = make_plan(params, DecoderLimits(isa=ISA(isa_u)))
        ws_raw, aligned_addr, cap = _alloc_aligned_workspace(pl.encoder_workspace_bytes)
        cp = params._to_c()
        h = ctypes.c_void_p(0)
        _check(_LIB.serval_encoder_create(ctypes.byref(cp), isa_u, aligned_addr, cap, ctypes.byref(h)))
        self._ws_raw = ws_raw
        self._handle = h
        self._frame_scratch = CServalFrame()
        self._seq_scratch = ctypes.c_uint64(0)
        self._done_scratch = ctypes.c_size_t(0)

    def __enter__(self) -> Encoder:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if getattr(self, "_handle", None) and self._handle.value:
                _LIB.serval_encoder_destroy(self._handle)
                self._handle = ctypes.c_void_p(0)
            self._ws_raw = None

    def reset(self, epoch: int = 0) -> None:
        ep = _u64(epoch, "epoch")
        with self._lock:
            _check(_LIB.serval_encoder_reset(self._handle, ep))

    def add_source(self, data: BufferLike, priority: Priority = Priority.HIGH) -> int:
        pri_u = _enum_u32(priority, "priority")
        with _PinnedBuffer(data, writable=False) as pin:
            with self._lock:
                self._seq_scratch.value = 0
                rc = _LIB.serval_encoder_add_source(
                    self._handle,
                    pin.ptr,
                    pin.nbytes,
                    pri_u,
                    ctypes.byref(self._seq_scratch),
                )
                seq_v = int(self._seq_scratch.value)
        _check(rc)
        return seq_v

    def emit_repair_into(
        self,
        dst: WritableBufferLike,
        request: Optional[Request] = None,
    ) -> Frame:
        creq = None if request is None else request._to_c()
        req_ptr = None if creq is None else ctypes.byref(creq)
        with _PinnedBuffer(dst, writable=True) as pin:
            with self._lock:
                self._frame_scratch.end = 0
                self._frame_scratch.bytes = 0
                self._frame_scratch.flags = 0
                rc = _LIB.serval_encoder_emit_repair(
                    self._handle,
                    req_ptr,
                    pin.ptr,
                    pin.nbytes,
                    ctypes.byref(self._frame_scratch),
                )
                end_v = int(self._frame_scratch.end)
                bytes_v = int(self._frame_scratch.bytes)
                flags_v = int(self._frame_scratch.flags)
        if rc != Status.OK:
            req_bytes = bytes_v if (rc == Status.SIZE and bytes_v) else None
            raise ServalError(rc, req_bytes)
        return Frame(end_v, bytes_v, flags_v)

    def emit_repair_batch_into(
        self,
        dsts: Sequence[WritableBufferLike],
        request: Optional[Request] = None,
    ) -> list[Frame]:
        count = len(dsts)
        if count == 0:
            return []
        creq = None if request is None else request._to_c()
        req_ptr = None if creq is None else ctypes.byref(creq)
        pins: list[_PinnedBuffer] = []
        try:
            for d in dsts:
                pins.append(_PinnedBuffer(d, writable=True))
            spans = (CServalMutSpan * count)()
            cframes = (CServalFrame * count)()
            sentinel = ctypes.c_uint8(0)
            sentinel_addr = ctypes.addressof(sentinel)
            for i, p in enumerate(pins):
                spans[i].data = sentinel_addr if p.nbytes == 0 else p.ptr
                spans[i].bytes = p.nbytes
            with self._lock:
                self._done_scratch.value = 0
                rc = _LIB.serval_encoder_emit_repair_batch(
                    self._handle,
                    req_ptr,
                    spans,
                    count,
                    cframes,
                    ctypes.byref(self._done_scratch),
                )
                done_val = int(self._done_scratch.value)
                out = [
                    Frame(int(cframes[i].end), int(cframes[i].bytes), int(cframes[i].flags))
                    for i in range(done_val)
                ]
                req_bytes: Optional[int] = None
                if rc == Status.SIZE and done_val < count:
                    need_b = int(cframes[done_val].bytes)
                    if need_b > 0:
                        req_bytes = need_b
        finally:
            for p in reversed(pins):
                p.release()
        if rc != Status.OK:
            raise ServalError(rc, required_bytes=req_bytes, done=done_val, frames=tuple(out))
        return out


class Decoder:
    def __init__(self, params: StreamParams, limits: Optional[DecoderLimits] = None) -> None:
        self._lock = threading.Lock()
        self._handle = ctypes.c_void_p(0)
        self._ws_raw: Optional[ctypes.Array[ctypes.c_uint8]] = None
        pl = make_plan(params, limits)
        ws_raw, aligned_addr, cap = _alloc_aligned_workspace(pl.decoder_workspace_bytes)
        cp = params._to_c()
        h = ctypes.c_void_p(0)
        if limits is None:
            rc = _LIB.serval_decoder_create(ctypes.byref(cp), None, aligned_addr, cap, ctypes.byref(h))
        else:
            cl = limits._to_c()
            rc = _LIB.serval_decoder_create(
                ctypes.byref(cp), ctypes.byref(cl), aligned_addr, cap, ctypes.byref(h)
            )
        _check(rc)
        self._ws_raw = ws_raw
        self._handle = h
        self._pkt_scratch = CServalPacket()
        self._stats_scratch = CServalStats()
        self._done_scratch = ctypes.c_size_t(0)

    def __enter__(self) -> Decoder:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if getattr(self, "_handle", None) and self._handle.value:
                _LIB.serval_decoder_destroy(self._handle)
                self._handle = ctypes.c_void_p(0)
            self._ws_raw = None

    def reset(self, epoch: int = 0) -> None:
        ep = _u64(epoch, "epoch")
        with self._lock:
            _check(_LIB.serval_decoder_reset(self._handle, ep))

    def add_source(self, seq: int, data: BufferLike, priority: Priority = Priority.HIGH) -> Outcome:
        seq_u = _u64(seq, "seq")
        pri_u = _enum_u32(priority, "priority")
        with _PinnedBuffer(data, writable=False) as pin:
            with self._lock:
                rc = _LIB.serval_decoder_add_source(self._handle, seq_u, pin.ptr, pin.nbytes, pri_u)
        return _map_outcome(rc)

    def add_repair(self, wire: BufferLike) -> Outcome:
        with _PinnedBuffer(wire, writable=False) as pin:
            with self._lock:
                rc = _LIB.serval_decoder_add_repair(self._handle, pin.ptr, pin.nbytes)
        return _map_outcome(rc)

    def add_repair_batch(self, repairs: Sequence[BufferLike]) -> list[Outcome]:
        count = len(repairs)
        if count == 0:
            return []
        pins: list[_PinnedBuffer] = []
        try:
            for r in repairs:
                pins.append(_PinnedBuffer(r, writable=False))
            spans = (CServalSpan * count)()
            sts = (ctypes.c_int32 * count)()
            for i, p in enumerate(pins):
                spans[i].data = 0 if p.nbytes == 0 else p.ptr
                spans[i].bytes = p.nbytes
                sts[i] = int(Status.INVALID)
            with self._lock:
                self._done_scratch.value = 0
                rc = _LIB.serval_decoder_add_repair_batch(
                    self._handle,
                    spans,
                    count,
                    sts,
                    ctypes.byref(self._done_scratch),
                )
                done_val = int(self._done_scratch.value)
                out = [_map_outcome(int(sts[i])) for i in range(done_val)]
        finally:
            for p in reversed(pins):
                p.release()
        if rc < 0:
            raise ServalError(rc, done=done_val, outcomes=tuple(out))
        return out

    def peek_recovered(self) -> Optional[Packet]:
        with self._lock:
            self._pkt_scratch.seq = 0
            self._pkt_scratch.bytes = 0
            self._pkt_scratch.priority = 0
            rc = _LIB.serval_decoder_peek_recovered(
                self._handle, ctypes.byref(self._pkt_scratch)
            )
            seq_v = int(self._pkt_scratch.seq)
            bytes_v = int(self._pkt_scratch.bytes)
            pri_v = int(self._pkt_scratch.priority)
        if rc == Status.OK:
            return Packet(seq_v, bytes_v, Priority(pri_v))
        if rc == Status.EMPTY:
            return None
        raise ServalError(rc)

    def pop_recovered_into(self, dst: WritableBufferLike) -> Optional[Packet]:
        with _PinnedBuffer(dst, writable=True) as pin:
            with self._lock:
                self._pkt_scratch.seq = 0
                self._pkt_scratch.bytes = 0
                self._pkt_scratch.priority = 0
                rc = _LIB.serval_decoder_pop_recovered(
                    self._handle, pin.ptr, pin.nbytes, ctypes.byref(self._pkt_scratch)
                )
                seq_v = int(self._pkt_scratch.seq)
                bytes_v = int(self._pkt_scratch.bytes)
                pri_v = int(self._pkt_scratch.priority)
        if rc == Status.OK:
            return Packet(seq_v, bytes_v, Priority(pri_v))
        if rc == Status.EMPTY:
            return None
        if rc == Status.SIZE:
            raise ServalError(rc, bytes_v)
        raise ServalError(rc)

    def flush(self) -> None:
        with self._lock:
            _check(_LIB.serval_decoder_flush(self._handle))

    def stats(self) -> Stats:
        with self._lock:
            _check(_LIB.serval_decoder_stats(self._handle, ctypes.byref(self._stats_scratch)))
            s = self._stats_scratch
            return Stats(
                recovered=int(s.recovered),
                dependent=int(s.dependent),
                inconsistent=int(s.inconsistent),
                expired=int(s.expired),
                projected=int(s.projected),
                pivots=int(s.pivots),
                variables=int(s.variables),
                deferred=int(s.deferred),
                queued=int(s.queued),
            )
