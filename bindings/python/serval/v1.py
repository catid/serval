"""Serval v1 Mode 2 zero-delay causal sliding-window streaming API."""

from __future__ import annotations

import ctypes
import operator
import threading
import types
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Optional, Sequence

from . import (
    _LIB,
    ServalError,
    Status,
    ThreadPool,
    _NonCopyableHandle,
    _as_readable_buffer,
    _as_writable_buffer,
    _check,
    _check_ingest,
)


class _UnraisableCallbackError:
    """Triggers CPython's native UnraisableHookArgs construction via __del__ (never raising TypeError)."""

    __slots__ = ("_exc",)

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def __del__(self) -> None:
        if self._exc is not None:
            raise self._exc
from ._ffi import (
    RECOVER_CB_TYPE,
    SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES,
    SERVAL_STREAM_FRAME_SHORT_MAX_BYTES,
    SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES,
    SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES,
    SERVAL_STREAM_REPAIR_HEADER_BYTES,
    ServalStreamCompactFrame,
    ServalStreamConfig,
    ServalStreamDecoderStats,
    ServalStreamRepairHeader,
)


class ParityField(IntEnum):
    GF16 = 0
    GF32 = 1


class ChunkSchedule(IntEnum):
    FLAT256 = 0
    DYADIC_RAMP = 1


class CompactFrameKind(IntEnum):
    SOURCE = 0
    REPAIR = 1


@dataclass
class StreamConfig:
    packet_bytes: int = 1408
    window_size: int = 1024
    parity_field: ParityField = ParityField.GF16
    chunk_schedule: ChunkSchedule = ChunkSchedule.FLAT256
    max_chunk_size: int = 256
    key_seed: int = 0
    decoder_history_windows: int = 2
    decoder_max_active_repairs: int = 0
    num_threads: int = 0

    @classmethod
    def default(cls) -> "StreamConfig":
        raw = ServalStreamConfig()
        _LIB.serval_stream_config_default(ctypes.byref(raw))
        return cls(
            packet_bytes=int(raw.packet_bytes),
            window_size=int(raw.window_size),
            parity_field=ParityField(int(raw.parity_field)),
            chunk_schedule=ChunkSchedule(int(raw.chunk_schedule)),
            max_chunk_size=int(raw.max_chunk_size),
            key_seed=int(raw.key_seed),
            decoder_history_windows=int(raw.decoder_history_windows),
            decoder_max_active_repairs=int(raw.decoder_max_active_repairs),
            num_threads=int(raw.num_threads),
        )

    def _to_c(self) -> ServalStreamConfig:
        return ServalStreamConfig(
            packet_bytes=int(self.packet_bytes),
            window_size=int(self.window_size),
            parity_field=int(self.parity_field),
            chunk_schedule=int(self.chunk_schedule),
            max_chunk_size=int(self.max_chunk_size),
            key_seed=int(self.key_seed),
            decoder_history_windows=int(self.decoder_history_windows),
            decoder_max_active_repairs=int(self.decoder_max_active_repairs),
            num_threads=int(self.num_threads),
        )


def repair_wire_bytes(packet_bytes: int, parity_field: ParityField = ParityField.GF16) -> int:
    return int(_LIB.serval_stream_repair_wire_bytes(int(packet_bytes), int(parity_field)))


@dataclass(frozen=True)
class RepairHeader:
    win_start: int
    win_end_exclusive: int
    repair_seq: int
    repair_coord: int
    flags: int = 0
    reserved: int = 0

    def _to_c(self) -> ServalStreamRepairHeader:
        return ServalStreamRepairHeader(
            win_start=int(self.win_start),
            win_end_exclusive=int(self.win_end_exclusive),
            repair_seq=int(self.repair_seq),
            repair_coord=int(self.repair_coord),
            flags=int(self.flags),
            reserved=int(self.reserved),
        )

    @classmethod
    def _from_c(cls, c: ServalStreamRepairHeader) -> "RepairHeader":
        return cls(
            win_start=int(c.win_start),
            win_end_exclusive=int(c.win_end_exclusive),
            repair_seq=int(c.repair_seq),
            repair_coord=int(c.repair_coord),
            flags=int(c.flags),
            reserved=int(c.reserved),
        )

    def serialize(self) -> bytes:
        c = self._to_c()
        out = (ctypes.c_uint8 * SERVAL_STREAM_REPAIR_HEADER_BYTES)()
        _check(
            _LIB.serval_stream_repair_header_serialize(
                ctypes.byref(c), ctypes.c_void_p(ctypes.addressof(out)), len(out)
            )
        )
        return bytes(out)

    @classmethod
    def deserialize(cls, data: bytes | bytearray | memoryview) -> "RepairHeader":
        ptr, n, _k = _as_readable_buffer(data)
        c = ServalStreamRepairHeader()
        _check(_LIB.serval_stream_repair_header_deserialize(ptr, n, ctypes.byref(c)))
        return cls._from_c(c)

    def is_canonical_anchored(self) -> bool:
        c = self._to_c()
        return bool(_LIB.serval_stream_repair_header_is_canonical_anchored(ctypes.byref(c)))

    def compact_size(self) -> int:
        c = self._to_c()
        return int(_LIB.serval_stream_repair_header_compact_size(ctypes.byref(c)))

    def serialize_compact(self) -> bytes:
        c = self._to_c()
        out = (ctypes.c_uint8 * SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES)()
        written = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_repair_header_serialize_compact(
                ctypes.byref(c), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(written)
            )
        )
        return bytes(out[: int(written.value)])

    @classmethod
    def deserialize_compact(cls, data: bytes | bytearray | memoryview) -> tuple["RepairHeader", int]:
        ptr, n, _k = _as_readable_buffer(data)
        c = ServalStreamRepairHeader()
        consumed = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_repair_header_deserialize_compact(
                ptr, n, ctypes.byref(c), ctypes.byref(consumed)
            )
        )
        return cls._from_c(c), int(consumed.value)

    def relative_size(self) -> int:
        c = self._to_c()
        return int(_LIB.serval_stream_repair_header_relative_size(ctypes.byref(c)))

    def serialize_relative(self) -> bytes:
        c = self._to_c()
        out = (ctypes.c_uint8 * SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES)()
        written = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_repair_header_serialize_relative(
                ctypes.byref(c), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(written)
            )
        )
        return bytes(out[: int(written.value)])

    @classmethod
    def deserialize_relative(
        cls, data: bytes | bytearray | memoryview, min_win_start: int, max_win_start: int
    ) -> tuple["RepairHeader", int]:
        ptr, n, _k = _as_readable_buffer(data)
        c = ServalStreamRepairHeader()
        consumed = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_repair_header_deserialize_relative(
                ptr, n, int(min_win_start), int(max_win_start), ctypes.byref(c), ctypes.byref(consumed)
            )
        )
        return cls._from_c(c), int(consumed.value)


@dataclass(frozen=True)
class CompactFrame:
    kind: CompactFrameKind
    source_seq: int = 0
    repair: Optional[RepairHeader] = None

    @classmethod
    def _from_c(cls, c: ServalStreamCompactFrame) -> "CompactFrame":
        kind = CompactFrameKind(int(c.kind))
        if kind == CompactFrameKind.SOURCE:
            return cls(kind=kind, source_seq=int(c.source_seq), repair=None)
        return cls(kind=kind, source_seq=0, repair=RepairHeader._from_c(c.repair))

    # M2-Var compact framing
    @staticmethod
    def compact_size_from_prefix(prefix: bytes | bytearray | memoryview) -> int:
        ptr, n, _k = _as_readable_buffer(prefix)
        return int(_LIB.serval_stream_compact_frame_size_from_prefix(ptr, n))

    @staticmethod
    def compact_source_size(seq: int) -> int:
        return int(_LIB.serval_stream_compact_frame_source_size(int(seq)))

    @staticmethod
    def serialize_compact_source(seq: int) -> bytes:
        out = (ctypes.c_uint8 * SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES)()
        wr = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_compact_frame_serialize_source(
                int(seq), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(wr)
            )
        )
        return bytes(out[: int(wr.value)])

    @staticmethod
    def serialize_compact_repair(hdr: RepairHeader) -> bytes:
        c = hdr._to_c()
        out = (ctypes.c_uint8 * SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES)()
        wr = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_compact_frame_serialize_repair(
                ctypes.byref(c), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(wr)
            )
        )
        return bytes(out[: int(wr.value)])

    @classmethod
    def deserialize_compact(cls, data: bytes | bytearray | memoryview) -> tuple["CompactFrame", int]:
        ptr, n, _k = _as_readable_buffer(data)
        c = ServalStreamCompactFrame()
        used = ctypes.c_size_t(0)
        _check(_LIB.serval_stream_compact_frame_deserialize(ptr, n, ctypes.byref(c), ctypes.byref(used)))
        return cls._from_c(c), int(used.value)

    # F1 Short framing
    @staticmethod
    def short_size_from_prefix(prefix: bytes | bytearray | memoryview) -> int:
        ptr, n, _k = _as_readable_buffer(prefix)
        return int(_LIB.serval_stream_short_frame_size_from_prefix(ptr, n))

    @staticmethod
    def short_source_size(seq: int) -> int:
        return int(_LIB.serval_stream_short_frame_source_size(int(seq)))

    @staticmethod
    def short_repair_size(hdr: RepairHeader) -> int:
        c = hdr._to_c()
        return int(_LIB.serval_stream_short_frame_repair_size(ctypes.byref(c)))

    @staticmethod
    def serialize_short_source(seq: int) -> bytes:
        out = (ctypes.c_uint8 * SERVAL_STREAM_FRAME_SHORT_MAX_BYTES)()
        wr = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_short_frame_serialize_source(
                int(seq), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(wr)
            )
        )
        return bytes(out[: int(wr.value)])

    @staticmethod
    def serialize_short_repair(hdr: RepairHeader) -> bytes:
        c = hdr._to_c()
        out = (ctypes.c_uint8 * SERVAL_STREAM_FRAME_SHORT_MAX_BYTES)()
        wr = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_short_frame_serialize_repair(
                ctypes.byref(c), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(wr)
            )
        )
        return bytes(out[: int(wr.value)])

    @classmethod
    def deserialize_short(cls, data: bytes | bytearray | memoryview) -> tuple["CompactFrame", int]:
        ptr, n, _k = _as_readable_buffer(data)
        c = ServalStreamCompactFrame()
        used = ctypes.c_size_t(0)
        _check(_LIB.serval_stream_short_frame_deserialize(ptr, n, ctypes.byref(c), ctypes.byref(used)))
        return cls._from_c(c), int(used.value)

    # F2 Relative framing
    @staticmethod
    def relative_size_from_prefix(prefix: bytes | bytearray | memoryview) -> int:
        ptr, n, _k = _as_readable_buffer(prefix)
        return int(_LIB.serval_stream_relative_frame_size_from_prefix(ptr, n))

    @staticmethod
    def relative_source_size(seq: int) -> int:
        return int(_LIB.serval_stream_relative_frame_source_size(int(seq)))

    @staticmethod
    def relative_repair_size(hdr: RepairHeader) -> int:
        c = hdr._to_c()
        return int(_LIB.serval_stream_relative_frame_repair_size(ctypes.byref(c)))

    @staticmethod
    def serialize_relative_source(seq: int) -> bytes:
        out = (ctypes.c_uint8 * SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES)()
        wr = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_relative_frame_serialize_source(
                int(seq), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(wr)
            )
        )
        return bytes(out[: int(wr.value)])

    @staticmethod
    def serialize_relative_repair(hdr: RepairHeader) -> bytes:
        c = hdr._to_c()
        out = (ctypes.c_uint8 * SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES)()
        wr = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_relative_frame_serialize_repair(
                ctypes.byref(c), ctypes.c_void_p(ctypes.addressof(out)), len(out), ctypes.byref(wr)
            )
        )
        return bytes(out[: int(wr.value)])

    @classmethod
    def deserialize_relative(
        cls, data: bytes | bytearray | memoryview, min_seq: int, max_seq: int
    ) -> tuple["CompactFrame", int]:
        ptr, n, _k = _as_readable_buffer(data)
        c = ServalStreamCompactFrame()
        used = ctypes.c_size_t(0)
        _check(
            _LIB.serval_stream_relative_frame_deserialize(
                ptr, n, int(min_seq), int(max_seq), ctypes.byref(c), ctypes.byref(used)
            )
        )
        return cls._from_c(c), int(used.value)


@dataclass(frozen=True)
class StreamDecoderStats:
    source_received: int
    repairs_received: int
    packets_recovered: int
    stage1_chunk_cancellations: int
    stage2_chunk_cancellations: int
    stage3_deg1_peels: int
    stage3_dense_cauchy_solves: int
    stage3_staircase_pivots: int
    singular_holds: int


class StreamEncoder(_NonCopyableHandle):
    """Serval v1 Mode 2 zero-delay causal sliding-window encoder."""

    def __init__(self, config: Optional[StreamConfig] = None, *, pool: Optional[ThreadPool] = None) -> None:
        self._lock = threading.RLock()
        self._raw: Optional[int] = None
        cfg = (config or StreamConfig.default())._to_c()
        out = ctypes.c_void_p(0)
        if pool is not None:
            with pool._lock:
                pool_ptr = ctypes.c_void_p(pool._raw or 0)
                _check(_LIB.serval_stream_encoder_create_with_pool(ctypes.byref(cfg), pool_ptr, ctypes.byref(out)))
        else:
            _check(_LIB.serval_stream_encoder_create(ctypes.byref(cfg), ctypes.byref(out)))
        self._raw = int(out.value or 0)

    def close(self) -> None:
        with self._lock:
            if self._raw:
                rc = _LIB.serval_stream_encoder_destroy(ctypes.c_void_p(self._raw))
                if rc == Status.OK:
                    self._raw = None
                else:
                    _check(rc)

    def __enter__(self) -> "StreamEncoder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ptr(self) -> ctypes.c_void_p:
        if not self._raw:
            raise ServalError(Status.INVALID_ARGUMENT)
        return ctypes.c_void_p(self._raw)

    def reset(self, config: Optional[StreamConfig] = None) -> None:
        c = config._to_c() if config is not None else None
        with self._lock:
            raw_ptr = self._ptr()
            if c is None:
                _check(_LIB.serval_stream_encoder_reset(raw_ptr, None))
            else:
                _check(_LIB.serval_stream_encoder_reset(raw_ptr, ctypes.byref(c)))

    def add_source_packet(self, seq: int, data: bytes | bytearray | memoryview) -> None:
        seq_i = int(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_encoder_add_source_packet(raw_ptr, seq_i, ptr, n))

    def advance_window(self, new_win_start: int) -> None:
        win_i = int(new_win_start)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_encoder_advance_window(raw_ptr, win_i))

    def emit_repair_into(self, out_buf: bytearray | memoryview) -> RepairHeader:
        ptr, cap, _k = _as_writable_buffer(out_buf)
        hdr = ServalStreamRepairHeader()
        with self._lock:
            _check(_LIB.serval_stream_encoder_emit_repair(self._ptr(), ptr, cap, ctypes.byref(hdr)))
        return RepairHeader._from_c(hdr)

    def emit_repair(self) -> tuple[RepairHeader, bytes]:
        with self._lock:
            buf = bytearray(self.repair_wire_bytes)
            hdr = self.emit_repair_into(buf)
            return hdr, bytes(buf)

    def emit_repair_batch(self, count: int) -> tuple[list[RepairHeader], list[bytes]]:
        count_i = operator.index(count)
        if count_i <= 0:
            return [], []
        with self._lock:
            raw_ptr = self._ptr()
            wire = int(_LIB.serval_stream_encoder_repair_wire_bytes(raw_ptr))
            bufs = [(ctypes.c_uint8 * wire)() for _ in range(count_i)]
            ptrs = (ctypes.c_void_p * count_i)(*(ctypes.addressof(b) for b in bufs))
            caps = (ctypes.c_size_t * count_i)(*([wire] * count_i))
            hdrs = (ServalStreamRepairHeader * count_i)()
            _check(
                _LIB.serval_stream_encoder_emit_repair_batch(raw_ptr, count_i, ptrs, caps, hdrs)
            )
        return [RepairHeader._from_c(hdrs[i]) for i in range(count_i)], [bytes(b) for b in bufs]

    def emit_repair_batch_contiguous(
        self, count: int, out_buf: bytearray | memoryview, row_stride: int = 0
    ) -> list[RepairHeader]:
        count_i = int(count)
        stride_i = int(row_stride)
        if count_i <= 0:
            return []
        if stride_i < 0:
            raise ServalError(Status.INVALID_SIZE)
        ptr, cap, _k = _as_writable_buffer(out_buf)
        hdrs = (ServalStreamRepairHeader * count_i)()
        with self._lock:
            raw_ptr = self._ptr()
            _check(
                _LIB.serval_stream_encoder_emit_repair_batch_contiguous(
                    raw_ptr, count_i, ptr, cap, stride_i, hdrs
                )
            )
        return [RepairHeader._from_c(hdrs[i]) for i in range(count_i)]

    @property
    def packet_bytes(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_packet_bytes(self._ptr()))

    @property
    def repair_wire_bytes(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_repair_wire_bytes(self._ptr()))

    @property
    def window_size(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_window_size(self._ptr()))

    @property
    def window_start(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_window_start(self._ptr()))

    @property
    def window_end_exclusive(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_window_end_exclusive(self._ptr()))

    @property
    def active_window_count(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_active_window_count(self._ptr()))

    @property
    def next_repair_seq(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_next_repair_seq(self._ptr()))

    @property
    def num_threads(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_encoder_num_threads(self._ptr()))


class StreamDecoder(_NonCopyableHandle):
    """Serval v1 Mode 2 zero-delay causal sliding-window decoder."""

    def __init__(self, config: Optional[StreamConfig] = None, *, pool: Optional[ThreadPool] = None) -> None:
        self._lock = threading.RLock()
        self._raw: Optional[int] = None
        self._cb_keepalive: Optional[object] = None
        self._cb_depth: int = 0
        self._retired_cbs: list[object] = []
        self._pending_cb_exc: Optional[BaseException] = None
        cfg = (config or StreamConfig.default())._to_c()
        out = ctypes.c_void_p(0)
        if pool is not None:
            with pool._lock:
                pool_ptr = ctypes.c_void_p(pool._raw or 0)
                _check(
                    _LIB.serval_stream_decoder_create_with_pool(
                        ctypes.byref(cfg), None, None, pool_ptr, ctypes.byref(out)
                    )
                )
        else:
            _check(_LIB.serval_stream_decoder_create(ctypes.byref(cfg), None, None, ctypes.byref(out)))
        self._raw = int(out.value or 0)

    def _retire_callback_locked(self, old_cb: Optional[object]) -> None:
        if old_cb is None:
            return
        if self._cb_depth > 0:
            self._retired_cbs.append(old_cb)

    def close(self) -> None:
        with self._lock:
            if self._raw:
                rc = _LIB.serval_stream_decoder_destroy(ctypes.c_void_p(self._raw))
                if rc != Status.OK:
                    _check(rc)
                self._raw = None
                old_cb = self._cb_keepalive
                self._cb_keepalive = None
                self._retire_callback_locked(old_cb)

    def __enter__(self) -> "StreamDecoder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ptr(self) -> ctypes.c_void_p:
        if not self._raw:
            raise ServalError(Status.INVALID_ARGUMENT)
        return ctypes.c_void_p(self._raw)

    def set_recover_callback(self, callback: Optional[Callable[[int, bytes], None]]) -> None:
        with self._lock:
            if callback is None:
                _check(_LIB.serval_stream_decoder_set_recover_callback(self._ptr(), None, None))
                old_cb = self._cb_keepalive
                self._cb_keepalive = None
                self._retire_callback_locked(old_cb)
                return

            def _trampoline(_ctx: int, seq: int, data_ptr, length: int) -> None:
                self._cb_depth += 1
                try:
                    payload = ctypes.string_at(data_ptr, length)
                    callback(int(seq), payload)
                except Exception as exc:
                    # Record on self._pending_cb_exc and dispatch an authentic UnraisableHookArgs
                    # via CPython's native __del__ path (never passing SimpleNamespace to C unraisablehook).
                    self._pending_cb_exc = exc
                    trig = _UnraisableCallbackError(exc)
                    del trig
                finally:
                    self._cb_depth -= 1
                    if self._cb_depth == 0 and self._retired_cbs:
                        self._retired_cbs.clear()

            c_cb = RECOVER_CB_TYPE(_trampoline)
            cb_addr = ctypes.cast(c_cb, ctypes.c_void_p)
            _check(_LIB.serval_stream_decoder_set_recover_callback(self._ptr(), cb_addr, None))
            old_cb = self._cb_keepalive
            self._cb_keepalive = c_cb
            self._retire_callback_locked(old_cb)

    @property
    def last_callback_error(self) -> Optional[BaseException]:
        with self._lock:
            return self._pending_cb_exc

    def pop_callback_error(self) -> Optional[BaseException]:
        with self._lock:
            exc = self._pending_cb_exc
            self._pending_cb_exc = None
            return exc

    def reset(self, config: Optional[StreamConfig] = None) -> None:
        c = config._to_c() if config is not None else None
        with self._lock:
            raw_ptr = self._ptr()
            if c is None:
                _check(_LIB.serval_stream_decoder_reset(raw_ptr, None, None, None))
            else:
                _check(_LIB.serval_stream_decoder_reset(raw_ptr, ctypes.byref(c), None, None))
            old_cb = self._cb_keepalive
            self._cb_keepalive = None
            self._pending_cb_exc = None
            self._retire_callback_locked(old_cb)

    def set_verify_wire_consistency(self, enable: bool) -> None:
        en_i = 1 if bool(enable) else 0
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_decoder_set_verify_wire_consistency(raw_ptr, en_i))

    @property
    def verify_wire_consistency(self) -> bool:
        with self._lock:
            return bool(_LIB.serval_stream_decoder_get_verify_wire_consistency(self._ptr()))

    def try_add_source_packet(self, seq: int, data: bytes | bytearray | memoryview) -> Status:
        seq_i = int(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(_LIB.serval_stream_decoder_add_source_packet(raw_ptr, seq_i, ptr, n))

    def add_source_packet(self, seq: int, data: bytes | bytearray | memoryview) -> None:
        seq_i = int(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_decoder_add_source_packet(raw_ptr, seq_i, ptr, n))

    def try_add_repair_packet(self, header: RepairHeader, repair_data: bytes | bytearray | memoryview) -> Status:
        c_hdr = header._to_c()
        ptr, n, _k = _as_readable_buffer(repair_data)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(_LIB.serval_stream_decoder_add_repair_packet(raw_ptr, ctypes.byref(c_hdr), ptr, n))

    def add_repair_packet(self, header: RepairHeader, repair_data: bytes | bytearray | memoryview) -> None:
        c_hdr = header._to_c()
        ptr, n, _k = _as_readable_buffer(repair_data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_decoder_add_repair_packet(raw_ptr, ctypes.byref(c_hdr), ptr, n))

    def try_add_repair_batch(
        self, headers: Sequence[RepairHeader], repairs: Sequence[bytes | bytearray | memoryview]
    ) -> Status:
        if len(headers) != len(repairs):
            raise ServalError(Status.INVALID_ARGUMENT)
        count = len(headers)
        if count == 0:
            return Status.OK
        c_hdrs = (ServalStreamRepairHeader * count)(*(h._to_c() for h in headers))
        ptrs = (ctypes.c_void_p * count)()
        lens = (ctypes.c_size_t * count)()
        keep: list[object] = []
        for i, rep in enumerate(repairs):
            p, n, k = _as_readable_buffer(rep)
            ptrs[i] = p
            lens[i] = n
            keep.append(k)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(_LIB.serval_stream_decoder_add_repair_batch(raw_ptr, c_hdrs, ptrs, lens, count))

    def add_repair_batch(
        self, headers: Sequence[RepairHeader], repairs: Sequence[bytes | bytearray | memoryview]
    ) -> None:
        _check(int(self.try_add_repair_batch(headers, repairs)))

    def try_add_repair_batch_contiguous(
        self, headers: Sequence[RepairHeader], repairs_data: bytes | bytearray | memoryview, row_stride: int = 0
    ) -> Status:
        count = len(headers)
        stride_i = int(row_stride)
        if count == 0:
            return Status.OK
        if stride_i < 0:
            raise ServalError(Status.INVALID_SIZE)
        c_hdrs = (ServalStreamRepairHeader * count)(*(h._to_c() for h in headers))
        ptr, n, _k = _as_readable_buffer(repairs_data)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(
                _LIB.serval_stream_decoder_add_repair_batch_contiguous(
                    raw_ptr, c_hdrs, ptr, n, stride_i, count
                )
            )

    def add_repair_batch_contiguous(
        self, headers: Sequence[RepairHeader], repairs_data: bytes | bytearray | memoryview, row_stride: int = 0
    ) -> None:
        _check(int(self.try_add_repair_batch_contiguous(headers, repairs_data, row_stride)))

    @property
    def recovered_count(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_decoder_recovered_count(self._ptr()))

    def pop_recovered_into(self, out_buf: bytearray | memoryview) -> Optional[tuple[int, int]]:
        ptr, cap, _k = _as_writable_buffer(out_buf)
        seq = ctypes.c_uint64(0)
        wr = ctypes.c_size_t(0)
        with self._lock:
            rc = _LIB.serval_stream_decoder_pop_recovered(
                self._ptr(), ctypes.byref(seq), ptr, cap, ctypes.byref(wr)
            )
        if rc == Status.NEED_MORE_PACKETS:
            return None
        _check(rc)
        return int(seq.value), int(wr.value)

    def pop_recovered(self) -> Optional[tuple[int, bytes]]:
        with self._lock:
            buf = bytearray(self.packet_bytes)
            res = self.pop_recovered_into(buf)
        if res is None:
            return None
        seq, n = res
        return seq, bytes(buf[:n])

    def has_source_packet(self, seq: int) -> bool:
        seq_i = int(seq)
        with self._lock:
            raw_ptr = self._ptr()
            return bool(_LIB.serval_stream_decoder_has_source_packet(raw_ptr, seq_i))

    def copy_source_packet(self, seq: int) -> bytes:
        seq_i = int(seq)
        with self._lock:
            raw_ptr = self._ptr()
            pkt_b = int(_LIB.serval_stream_decoder_packet_bytes(raw_ptr))
            buf = bytearray(pkt_b)
            ptr, cap, _k = _as_writable_buffer(buf)
            wr = ctypes.c_size_t(0)
            _check(
                _LIB.serval_stream_decoder_copy_source_packet(
                    raw_ptr, seq_i, ptr, cap, ctypes.byref(wr)
                )
            )
        return bytes(buf[: int(wr.value)])

    @property
    def packet_bytes(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_decoder_packet_bytes(self._ptr()))

    @property
    def repair_wire_bytes(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_decoder_repair_wire_bytes(self._ptr()))

    @property
    def window_size(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_decoder_window_size(self._ptr()))

    @property
    def active_equation_count(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_decoder_active_equation_count(self._ptr()))

    @property
    def unresolved_erasure_count(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_decoder_unresolved_erasure_count(self._ptr()))

    @property
    def num_threads(self) -> int:
        with self._lock:
            return int(_LIB.serval_stream_decoder_num_threads(self._ptr()))

    def stats(self) -> StreamDecoderStats:
        c = ServalStreamDecoderStats()
        with self._lock:
            _check(_LIB.serval_stream_decoder_stats(self._ptr(), ctypes.byref(c)))
        return StreamDecoderStats(
            source_received=int(c.source_received),
            repairs_received=int(c.repairs_received),
            packets_recovered=int(c.packets_recovered),
            stage1_chunk_cancellations=int(c.stage1_chunk_cancellations),
            stage2_chunk_cancellations=int(c.stage2_chunk_cancellations),
            stage3_deg1_peels=int(c.stage3_deg1_peels),
            stage3_dense_cauchy_solves=int(c.stage3_dense_cauchy_solves),
            stage3_staircase_pivots=int(c.stage3_staircase_pivots),
            singular_holds=int(c.singular_holds),
        )
