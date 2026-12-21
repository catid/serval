"""Unified zero-payload-copy Python wrapper for Serval (SERVAL_1.0)."""

from __future__ import annotations

import ctypes
import operator
import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Union

from ._ffi import (
    SERVAL_ALIGNMENT_BYTES,
    SERVAL_AUTO,
    CServalFrame,
    CServalOptions,
    CServalPacket,
    CServalRequest,
    CServalStats,
    load_library,
)

_LIB = load_library()

BufferLike = Union[bytes, bytearray, memoryview]
WritableBufferLike = Union[bytearray, memoryview]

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


# Zero-copy CPython buffer protocol bridge (PyObject_GetBuffer / PyBuffer_Release).
# Eliminates all payload-sized copies for bytes, bytearray, and read-only/sliced memoryview.
_PyBUF_SIMPLE = 0x0000
_PyBUF_WRITABLE = 0x0001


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


def _acquire_buffer(obj: object, view: _PyBuffer, writable: bool) -> tuple[int, int]:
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
    n = int(view.len)
    ptr = 0 if (n == 0 or view.buf is None) else int(view.buf)
    return ptr, n


class Status(IntEnum):
    OK = 0
    EMPTY = 1
    DRAIN = 2
    DEFERRED = 3
    DUPLICATE = 4
    DEPENDENT = 5
    EXPIRED = 6

    INVALID = -1
    SIZE = -2
    ALIGNMENT = -3
    CAPACITY = -4
    INCONSISTENT = -5
    UNSUPPORTED = -6
    EXHAUSTED = -7
    NO_MEMORY = -8


class ISA(IntEnum):
    SCALAR = 0
    NEON = 1
    SSSE3 = 2
    AVX128 = 3
    AVX2 = 4
    AVX2_GFNI = 5
    AVX512 = 6
    AVX512_GFNI = 7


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
    EMPTY = 1
    DRAIN = 2
    DEFERRED = 3
    DUPLICATE = 4
    DEPENDENT = 5
    EXPIRED = 6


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
    ) -> None:
        self.code = int(code)
        self.required_bytes = required_bytes
        self.done = done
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
class Options:
    epoch: int = 0
    window_packets: int = 128
    max_packet_bytes: int = 1408
    max_active_erasures: int = 0
    reorder_packets: Optional[int] = None
    pending_repairs: Optional[int] = None
    isa: Optional[ISA] = None
    enable_priority: bool = False
    fixed_size: bool = False
    code_seed: bytes = b"\x00" * 32

    def _to_c(self) -> CServalOptions:
        if not isinstance(self.code_seed, (bytes, bytearray, memoryview)) or len(self.code_seed) != 32:
            raise ValueError("code_seed must be exactly 32 bytes")
        if not isinstance(self.enable_priority, bool):
            raise TypeError("enable_priority must be a bool")
        if not isinstance(self.fixed_size, bool):
            raise TypeError("fixed_size must be a bool")
        co = CServalOptions()
        co.epoch = _u64(self.epoch, "epoch")
        co.window_packets = _u32(self.window_packets, "window_packets")
        co.max_packet_bytes = _u32(self.max_packet_bytes, "max_packet_bytes")
        co.max_active_erasures = _u32(self.max_active_erasures, "max_active_erasures")
        co.reorder_packets = (
            SERVAL_AUTO
            if self.reorder_packets is None
            else _u32(self.reorder_packets, "reorder_packets")
        )
        co.pending_repairs = (
            SERVAL_AUTO
            if self.pending_repairs is None
            else _u32(self.pending_repairs, "pending_repairs")
        )
        co.isa = SERVAL_AUTO if self.isa is None else _enum_u32(self.isa, "isa")
        co.enable_priority = 1 if self.enable_priority else 0
        co.fixed_size = 1 if self.fixed_size else 0
        seed_bytes = bytes(self.code_seed)
        ctypes.memmove(co.code_seed, seed_bytes, 32)
        return co

    def repair_max_bytes(self) -> int:
        co = self._to_c()
        out = ctypes.c_size_t(0)
        _check(_LIB.serval_repair_max_bytes(ctypes.byref(co), ctypes.byref(out)))
        return int(out.value)

    def encoder_workspace_bytes(self) -> int:
        co = self._to_c()
        out = ctypes.c_size_t(0)
        _check(_LIB.serval_encoder_workspace_bytes(ctypes.byref(co), ctypes.byref(out)))
        return int(out.value)

    def decoder_workspace_bytes(self) -> int:
        co = self._to_c()
        out = ctypes.c_size_t(0)
        _check(_LIB.serval_decoder_workspace_bytes(ctypes.byref(co), ctypes.byref(out)))
        return int(out.value)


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


FrameArray = ctypes.Array[CServalFrame]


def make_frame_array(count: int) -> FrameArray:
    n = _usize(count, "count")
    return (CServalFrame * n)()


class Encoder:
    def __init__(self, options: Options) -> None:
        self._lock = threading.Lock()
        self._handle = ctypes.c_void_p(0)
        self._ws_raw: Optional[ctypes.Array[ctypes.c_uint8]] = None
        ws_bytes = options.encoder_workspace_bytes()
        ws_raw, aligned_addr, cap = _alloc_aligned_workspace(ws_bytes)
        co = options._to_c()
        h = ctypes.c_void_p(0)
        _check(_LIB.serval_encoder_create(ctypes.byref(co), aligned_addr, cap, ctypes.byref(h)))
        self._ws_raw = ws_raw
        self._handle = h
        self._frame_scratch = CServalFrame()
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

    def add_source(self, seq: int, data: BufferLike, priority: Priority = Priority.HIGH) -> None:
        seq_u = _u64(seq, "seq")
        pri_u = _enum_u32(priority, "priority")
        pybuf = _PyBuffer()
        ptr, n = _acquire_buffer(data, pybuf, writable=False)
        try:
            with self._lock:
                rc = _LIB.serval_encoder_add_source(self._handle, seq_u, pri_u, ptr, n)
        finally:
            _PYAPI.PyBuffer_Release(ctypes.byref(pybuf))
        _check(rc)

    def emit_repair_into(self, dst: WritableBufferLike, request: Request = Request()) -> Frame:
        creq = request._to_c()
        pybuf = _PyBuffer()
        ptr, cap = _acquire_buffer(dst, pybuf, writable=True)
        try:
            with self._lock:
                rc = _LIB.serval_encoder_emit_repair(
                    self._handle, creq, ptr, cap, ctypes.byref(self._frame_scratch)
                )
                end_v = int(self._frame_scratch.end)
                bytes_v = int(self._frame_scratch.bytes)
        finally:
            _PYAPI.PyBuffer_Release(ctypes.byref(pybuf))
        if rc != Status.OK:
            req = bytes_v if (rc == Status.SIZE and bytes_v) else None
            raise ServalError(rc, req)
        return Frame(end_v, bytes_v)

    def emit_repair_batch_into(
        self,
        dst: WritableBufferLike,
        stride: int,
        frames: FrameArray,
        request: Request = Request(),
    ) -> int:
        stride_u = _usize(stride, "stride")
        creq = request._to_c()
        n_frames = len(frames)
        pybuf = _PyBuffer()
        ptr, cap = _acquire_buffer(dst, pybuf, writable=True)
        try:
            with self._lock:
                self._done_scratch.value = 0
                rc = _LIB.serval_encoder_emit_repair_batch(
                    self._handle,
                    creq,
                    ptr,
                    cap,
                    stride_u,
                    frames,
                    n_frames,
                    ctypes.byref(self._done_scratch),
                )
                done_val = int(self._done_scratch.value)
        finally:
            _PYAPI.PyBuffer_Release(ctypes.byref(pybuf))
        _check(rc, done=done_val)
        return done_val


class Decoder:
    def __init__(self, options: Options) -> None:
        self._lock = threading.Lock()
        self._handle = ctypes.c_void_p(0)
        self._ws_raw: Optional[ctypes.Array[ctypes.c_uint8]] = None
        ws_bytes = options.decoder_workspace_bytes()
        ws_raw, aligned_addr, cap = _alloc_aligned_workspace(ws_bytes)
        co = options._to_c()
        h = ctypes.c_void_p(0)
        _check(_LIB.serval_decoder_create(ctypes.byref(co), aligned_addr, cap, ctypes.byref(h)))
        self._ws_raw = ws_raw
        self._handle = h
        self._pkt_scratch = CServalPacket()
        self._stats_scratch = CServalStats()
        self._done_scratch = ctypes.c_size_t(0)
        self._sentinel = ctypes.c_uint8(0)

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
        pybuf = _PyBuffer()
        ptr, n = _acquire_buffer(data, pybuf, writable=False)
        try:
            with self._lock:
                rc = _LIB.serval_decoder_add_source(self._handle, seq_u, pri_u, ptr, n)
        finally:
            _PYAPI.PyBuffer_Release(ctypes.byref(pybuf))
        return _map_outcome(rc)

    def add_repair(self, end: int, wire: BufferLike) -> Outcome:
        end_u = _u64(end, "end")
        pybuf = _PyBuffer()
        ptr, n = _acquire_buffer(wire, pybuf, writable=False)
        try:
            with self._lock:
                rc = _LIB.serval_decoder_add_repair(self._handle, end_u, ptr, n)
        finally:
            _PYAPI.PyBuffer_Release(ctypes.byref(pybuf))
        return _map_outcome(rc)

    def add_repair_batch(
        self,
        src: BufferLike,
        stride: int,
        frames: FrameArray,
        count: Optional[int] = None,
    ) -> tuple[int, Outcome]:
        stride_u = _usize(stride, "stride")
        max_frames = len(frames)
        if count is None:
            n_frames = max_frames
        else:
            n_frames = _usize(count, "count")
            if n_frames > max_frames:
                raise ValueError(f"count={n_frames} exceeds len(frames)={max_frames}")
        pybuf = _PyBuffer()
        ptr, cap = _acquire_buffer(src, pybuf, writable=False)
        try:
            with self._lock:
                self._done_scratch.value = 0
                rc = _LIB.serval_decoder_add_repair_batch(
                    self._handle,
                    ptr,
                    cap,
                    stride_u,
                    frames,
                    n_frames,
                    ctypes.byref(self._done_scratch),
                )
                done_val = int(self._done_scratch.value)
        finally:
            _PYAPI.PyBuffer_Release(ctypes.byref(pybuf))
        oc = _map_outcome(rc, done=done_val)
        return done_val, oc

    def pop_recovered_into(self, dst: WritableBufferLike) -> Optional[Packet]:
        pybuf = _PyBuffer()
        ptr, cap = _acquire_buffer(dst, pybuf, writable=True)
        try:
            with self._lock:
                call_ptr = ctypes.addressof(self._sentinel) if cap == 0 else ptr
                rc = _LIB.serval_decoder_pop_recovered(
                    self._handle, call_ptr, cap, ctypes.byref(self._pkt_scratch)
                )
                seq_v = int(self._pkt_scratch.seq)
                bytes_v = int(self._pkt_scratch.bytes)
                pri_v = int(self._pkt_scratch.priority)
        finally:
            _PYAPI.PyBuffer_Release(ctypes.byref(pybuf))
        if rc == Status.OK:
            return Packet(seq_v, bytes_v, Priority(pri_v))
        if rc == Status.EMPTY:
            return None
        if rc == Status.SIZE:
            raise ServalError(rc, bytes_v)
        raise ServalError(rc)

    def peek_recovered(self) -> Optional[Packet]:
        with self._lock:
            rc = _LIB.serval_decoder_pop_recovered(
                self._handle, 0, 0, ctypes.byref(self._pkt_scratch)
            )
            seq_v = int(self._pkt_scratch.seq)
            bytes_v = int(self._pkt_scratch.bytes)
            pri_v = int(self._pkt_scratch.priority)
        if rc == Status.SIZE:
            return Packet(seq_v, bytes_v, Priority(pri_v))
        if rc == Status.EMPTY:
            return None
        raise ServalError(rc)

    def flush(self) -> Outcome:
        with self._lock:
            return _map_outcome(_LIB.serval_decoder_flush(self._handle))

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
