"""Serval v2 streaming FEC API (R4, R4_D5, R6_ORTHO, M2-DEC, and 67B T32)."""

from __future__ import annotations

import ctypes
import threading
from enum import IntEnum, IntFlag
from typing import Optional

from . import (
    _LIB,
    ServalError,
    Status,
    _NonCopyableHandle,
    _as_readable_buffer,
    _as_writable_buffer,
    _check,
    _check_ingest,
    _cstr,
)
from ._ffi import ServalV2Options


class WireProfile(IntEnum):
    V1 = 0
    V2_STREAM_R4 = 1
    V2_STREAM_T32 = 2
    V2_STREAM_T64 = 100


def wire_profile_name(profile: WireProfile) -> str:
    return _cstr(_LIB.serval_wire_profile_name(int(profile)), "unknown")


class V2CodingLaw(IntEnum):
    DEFAULT = 0
    R4_D5 = 2
    R6_ORTHO = 3


class V2Flags(IntFlag):
    NONE = 0
    LAZY_FULL_SCAN = 1 << 2
    REF_SHAKE128 = 1 << 3
    M2_LAZY_HORIZON = 1 << 5


class V2Options:
    """Unified 160-byte serval_v2_options_t configuration wrapper."""

    def __init__(
        self,
        profile: WireProfile = WireProfile.V2_STREAM_R4,
        *,
        w: Optional[int] = None,
        packet_bytes: Optional[int] = None,
        coding_law: Optional[V2CodingLaw] = None,
        flags: Optional[V2Flags | int] = None,
        u_cap: Optional[int] = None,
        v_max: Optional[int] = None,
        reorder_capacity: Optional[int] = None,
        pending_capacity: Optional[int] = None,
        session_epoch: Optional[int] = None,
        code_seed: Optional[bytes] = None,
    ) -> None:
        raw = ServalV2Options()
        _check(_LIB.serval_stream_v2_config_default(ctypes.byref(raw), int(profile)))
        if w is not None:
            raw.w = int(w)
        if packet_bytes is not None:
            raw.packet_bytes = int(packet_bytes)
        if coding_law is not None:
            raw.coding_law = int(coding_law)
        if flags is not None:
            raw.flags = int(flags)
        if u_cap is not None:
            raw.u_cap = int(u_cap)
        if v_max is not None:
            raw.v_max = int(v_max)
        if reorder_capacity is not None:
            raw.reorder_capacity = int(reorder_capacity)
        if pending_capacity is not None:
            raw.pending_capacity = int(pending_capacity)
        if session_epoch is not None:
            raw.session_epoch = int(session_epoch)
        if code_seed is not None:
            if len(code_seed) != 32:
                raise ServalError(Status.INVALID_SIZE)
            for i, b in enumerate(code_seed):
                raw.code_seed[i] = b
        self._raw = raw

    @property
    def profile(self) -> WireProfile:
        return WireProfile(int(self._raw.profile))

    @property
    def w(self) -> int:
        return int(self._raw.w)

    @property
    def packet_bytes(self) -> int:
        return int(self._raw.packet_bytes)


class StreamV2Encoder(_NonCopyableHandle):
    """Serval v2 streaming encoder backed by an owned 64-byte-aligned native workspace."""

    def __init__(self, options: V2Options) -> None:
        self._lock = threading.RLock()
        self._raw: Optional[int] = None
        self._ws: Optional[int] = None
        self._opts = options

        ws_bytes = self.workspace_bytes(options)
        ws = _LIB.serval_py_aligned_alloc(64, ws_bytes)
        if not ws:
            raise MemoryError("failed to allocate Serval v2 encoder workspace")
        self._ws = int(ws)

        out = ctypes.c_void_p(0)
        try:
            _check(
                _LIB.serval_stream_v2_encoder_create(
                    ctypes.byref(options._raw),
                    ctypes.c_void_p(self._ws),
                    ws_bytes,
                    ctypes.byref(out),
                )
            )
            self._raw = int(out.value or 0)
        except Exception:
            self.close()
            raise

    @staticmethod
    def workspace_bytes(options: V2Options) -> int:
        out = ctypes.c_size_t(0)
        _check(_LIB.serval_stream_v2_encoder_workspace_bytes(ctypes.byref(options._raw), ctypes.byref(out)))
        return int(out.value)

    def close(self) -> None:
        with self._lock:
            if self._raw:
                _LIB.serval_stream_v2_encoder_destroy(ctypes.c_void_p(self._raw))
                self._raw = None
            if self._ws:
                _LIB.serval_py_aligned_free(ctypes.c_void_p(self._ws))
                self._ws = None

    def __enter__(self) -> "StreamV2Encoder":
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

    def reset(self, session_epoch: int) -> None:
        ep_i = int(session_epoch)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_encoder_reset(raw_ptr, ep_i))

    def add_source(self, seq: int, data: bytes | bytearray | memoryview) -> None:
        seq_i = int(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_encoder_add_source(raw_ptr, seq_i, ptr, n))

    def emit_repair_into(self, repair_ord: int, out_buf: bytearray | memoryview) -> int:
        ord_i = int(repair_ord)
        ptr, cap, _k = _as_writable_buffer(out_buf)
        wr = ctypes.c_size_t(0)
        with self._lock:
            raw_ptr = self._ptr()
            _check(
                _LIB.serval_stream_v2_encoder_emit_repair(
                    raw_ptr, ord_i, ptr, cap, ctypes.byref(wr)
                )
            )
        return int(wr.value)

    def emit_repair(self, repair_ord: int) -> bytes:
        extra = 3 if self._opts.profile == WireProfile.V2_STREAM_T32 else 0
        buf = bytearray(self._opts.packet_bytes + extra)
        n = self.emit_repair_into(repair_ord, buf)
        return bytes(buf[:n])


class StreamV2Decoder(_NonCopyableHandle):
    """Serval v2 streaming decoder (M2-DEC / T32) backed by a 64B-aligned native workspace."""

    def __init__(self, options: V2Options) -> None:
        self._lock = threading.RLock()
        self._raw: Optional[int] = None
        self._ws: Optional[int] = None
        self._opts = options

        ws_bytes = self.workspace_bytes(options)
        ws = _LIB.serval_py_aligned_alloc(64, ws_bytes)
        if not ws:
            raise MemoryError("failed to allocate Serval v2 decoder workspace")
        self._ws = int(ws)

        out = ctypes.c_void_p(0)
        try:
            _check(
                _LIB.serval_stream_v2_decoder_create(
                    ctypes.byref(options._raw),
                    ctypes.c_void_p(self._ws),
                    ws_bytes,
                    ctypes.byref(out),
                )
            )
            self._raw = int(out.value or 0)
        except Exception:
            self.close()
            raise

    @staticmethod
    def workspace_bytes(options: V2Options) -> int:
        out = ctypes.c_size_t(0)
        _check(_LIB.serval_stream_v2_decoder_workspace_bytes(ctypes.byref(options._raw), ctypes.byref(out)))
        return int(out.value)

    def close(self) -> None:
        with self._lock:
            if self._raw:
                _LIB.serval_stream_v2_decoder_destroy(ctypes.c_void_p(self._raw))
                self._raw = None
            if self._ws:
                _LIB.serval_py_aligned_free(ctypes.c_void_p(self._ws))
                self._ws = None

    def __enter__(self) -> "StreamV2Decoder":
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

    def reset(self, session_epoch: int) -> None:
        ep_i = int(session_epoch)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_decoder_reset(raw_ptr, ep_i))

    def try_add_source(self, seq: int, data: bytes | bytearray | memoryview) -> Status:
        seq_i = int(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(_LIB.serval_stream_v2_decoder_add_source(raw_ptr, seq_i, ptr, n))

    def add_source(self, seq: int, data: bytes | bytearray | memoryview) -> None:
        seq_i = int(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_decoder_add_source(raw_ptr, seq_i, ptr, n))

    def try_add_repair(self, repair_ord: int, newest_seq: int, wire: bytes | bytearray | memoryview) -> Status:
        ord_i = int(repair_ord)
        newest_i = int(newest_seq)
        ptr, n, _k = _as_readable_buffer(wire)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(
                _LIB.serval_stream_v2_decoder_add_repair(raw_ptr, ord_i, newest_i, ptr, n)
            )

    def add_repair(self, repair_ord: int, newest_seq: int, wire: bytes | bytearray | memoryview) -> None:
        ord_i = int(repair_ord)
        newest_i = int(newest_seq)
        ptr, n, _k = _as_readable_buffer(wire)
        with self._lock:
            raw_ptr = self._ptr()
            _check(
                _LIB.serval_stream_v2_decoder_add_repair(raw_ptr, ord_i, newest_i, ptr, n)
            )

    def pop_recovered_into(self, out_buf: bytearray | memoryview) -> Optional[tuple[int, int]]:
        ptr, cap, _k = _as_writable_buffer(out_buf)
        seq = ctypes.c_uint64(0)
        wr = ctypes.c_size_t(0)
        with self._lock:
            rc = _LIB.serval_stream_v2_decoder_pop_recovered(
                self._ptr(), ctypes.byref(seq), ptr, cap, ctypes.byref(wr)
            )
        if rc == Status.NEED_MORE_PACKETS:
            return None
        _check(rc)
        return int(seq.value), int(wr.value)

    def pop_recovered(self) -> Optional[tuple[int, bytes]]:
        buf = bytearray(self._opts.packet_bytes)
        res = self.pop_recovered_into(buf)
        if res is None:
            return None
        seq, n = res
        return seq, bytes(buf[:n])

    def drain_recovered(self) -> list[tuple[int, bytes]]:
        items: list[tuple[int, bytes]] = []
        while True:
            item = self.pop_recovered()
            if item is None:
                break
            items.append(item)
        return items
