# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC (StreamEncoder / StreamDecoder)."""

from __future__ import annotations

import ctypes
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from ._ffi import (
    HANDLE_KIND_STREAM_DECODER,
    HANDLE_KIND_STREAM_ENCODER,
    SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES,
    SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES,
    SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN,
    SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES,
    SERVAL_STREAM_FRAME_SHORT_MAX_BYTES,
    SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW,
    SERVAL_STREAM_FRAME_SHORT_MIN_BYTES,
    SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES,
    SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES,
    SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES,
    SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES,
    SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN,
    SERVAL_STREAM_REPAIR_FLAG_GF32,
    SERVAL_STREAM_REPAIR_HEADER_BYTES,
    U8_PTR,
    U8_PTR_PTR,
    UINT64_MAX,
    BufferPinSet,
    CStreamCompactFrame,
    CStreamConfig,
    CStreamDecoderStats,
    CStreamRepairHeader,
    HandleState,
    NativeHandle,
    StreamChunkSchedule,
    StreamCompactFrameKind,
    StreamParityField,
    ThreadPool,
    alloc_bytearray,
    borrow_pool,
    check_bool,
    check_size,
    check_uint16,
    check_uint32,
    check_uint64,
    get_library,
    reject_bare_buffer_as_sequence,
    scratch_array,
    validate_pool_arg,
)
from .errors import (
    ServalCapacityExceededError,
    ServalInternalError,
    ServalInvalidArgumentError,
    ServalInvalidSizeError,
    ServalLibraryError,
    ServalNeedMorePacketsError,
    ServalUnsupportedError,
    Status,
)

_STATUS_OK = int(Status.OK)
_STATUS_NEED_MORE = int(Status.NEED_MORE_PACKETS)
_FULL_SLICE = slice(None)


def _senc_state(handle: StreamEncoder, op: str) -> HandleState:
    return NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_STREAM_ENCODER)


def _senc_open(handle: StreamEncoder, op: str) -> HandleState:
    state = NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_STREAM_ENCODER)
    with state.shared_lock():
        NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_STREAM_ENCODER)
    return state


def _senc_ptr_locked(handle: StreamEncoder, op: str) -> ctypes.c_void_p:
    return NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_STREAM_ENCODER)


def _sdec_state(handle: StreamDecoder, op: str) -> HandleState:
    return NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_STREAM_DECODER)


def _sdec_open(handle: StreamDecoder, op: str) -> HandleState:
    state = NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_STREAM_DECODER)
    with state.shared_lock():
        NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_STREAM_DECODER)
    return state


def _sdec_ptr_locked(handle: StreamDecoder, op: str) -> ctypes.c_void_p:
    return NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_STREAM_DECODER)

# ============================================================================
# Value Dataclasses (Python >= 3.9 compatible)
# ============================================================================


@dataclass(frozen=True)
class StreamConfig:
    """Configuration for Mode 2 :class:`StreamEncoder` and :class:`StreamDecoder`.

    ``num_threads`` is strictly local per handle (``0`` or ``1`` = single-threaded
    default; ``2..128`` = private worker pool) and never coupled between encoder
    and decoder (``T_enc != T_dec`` is always supported).
    """

    window_size: int = 1024
    packet_bytes: int = 1408
    parity_field: StreamParityField = StreamParityField.GF16
    chunk_schedule: StreamChunkSchedule = StreamChunkSchedule.FLAT256
    max_chunk_size: int = 256
    key_seed: int = 0
    decoder_history_windows: int = 2
    decoder_max_active_repairs: int = 0
    num_threads: int = 1

    @classmethod
    def default(cls) -> StreamConfig:
        """Query the library's canonical default Mode 2 configuration."""
        lib = get_library()
        c_cfg = CStreamConfig()
        lib.serval_stream_config_default(ctypes.byref(c_cfg))
        return cls(
            window_size=int(c_cfg.window_size),
            packet_bytes=int(c_cfg.packet_bytes),
            parity_field=StreamParityField(int(c_cfg.parity_field)),
            chunk_schedule=StreamChunkSchedule(int(c_cfg.chunk_schedule)),
            max_chunk_size=int(c_cfg.max_chunk_size),
            key_seed=int(c_cfg.key_seed),
            decoder_history_windows=int(c_cfg.decoder_history_windows),
            decoder_max_active_repairs=int(c_cfg.decoder_max_active_repairs),
            num_threads=int(c_cfg.num_threads),
        )

    def to_c(self) -> CStreamConfig:
        c_cfg = CStreamConfig()
        c_cfg.packet_bytes = check_size(self.packet_bytes, "packet_bytes")
        c_cfg.window_size = check_uint32(self.window_size, "window_size")
        c_cfg.parity_field = check_uint32(self.parity_field, "parity_field")
        c_cfg.chunk_schedule = check_uint32(self.chunk_schedule, "chunk_schedule")
        c_cfg.max_chunk_size = check_uint32(self.max_chunk_size, "max_chunk_size")
        c_cfg.key_seed = check_uint32(self.key_seed, "key_seed")
        c_cfg.decoder_history_windows = check_uint32(
            self.decoder_history_windows, "decoder_history_windows"
        )
        c_cfg.decoder_max_active_repairs = check_uint32(
            self.decoder_max_active_repairs, "decoder_max_active_repairs"
        )
        c_cfg.num_threads = check_uint32(self.num_threads, "num_threads")
        return c_cfg


@dataclass(frozen=True)
class RepairHeader:
    """Mode 2 causal repair header (fixed 32 B, stateless M2-Var 8..14 B, and anchored M2-R 6/7 B)."""

    win_start: int
    win_end_exclusive: int
    repair_seq: int
    repair_coord: int
    flags: int = 0
    reserved: int = 0

    ENCODED_BYTES = SERVAL_STREAM_REPAIR_HEADER_BYTES
    COMPACT_MIN_BYTES = SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES
    COMPACT_MAX_BYTES = SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES
    RELATIVE_GF16_BYTES = SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES
    RELATIVE_GF32_BYTES = SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES
    RELATIVE_MAX_SPAN = SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN

    @property
    def parity_field(self) -> StreamParityField:
        return (
            StreamParityField.GF32
            if (self.flags & SERVAL_STREAM_REPAIR_FLAG_GF32) != 0
            else StreamParityField.GF16
        )

    def _to_c(self) -> CStreamRepairHeader:
        hdr = CStreamRepairHeader()
        hdr.win_start = check_uint64(self.win_start, "win_start")
        hdr.win_end_exclusive = check_uint64(self.win_end_exclusive, "win_end_exclusive")
        hdr.repair_seq = check_uint64(self.repair_seq, "repair_seq")
        hdr.repair_coord = check_uint32(self.repair_coord, "repair_coord")
        hdr.flags = check_uint16(self.flags, "flags")
        hdr.reserved = check_uint16(self.reserved, "reserved")
        return hdr

    @classmethod
    def _from_c(cls, c_hdr: CStreamRepairHeader) -> RepairHeader:
        return cls(
            win_start=int(c_hdr.win_start),
            win_end_exclusive=int(c_hdr.win_end_exclusive),
            repair_seq=int(c_hdr.repair_seq),
            repair_coord=int(c_hdr.repair_coord),
            flags=int(c_hdr.flags),
            reserved=int(c_hdr.reserved),
        )

    def is_canonical_anchored(self) -> bool:
        """Return ``True`` iff this header uses canonical anchored repair coordinates."""
        c_hdr = RepairHeader._to_c(self)
        return bool(get_library().serval_stream_repair_header_is_canonical_anchored(ctypes.byref(c_hdr)))

    def compact_size(self) -> int:
        """Return exact M2-Var compact wire size in ``[8, 14]``, or ``0`` if invalid."""
        c_hdr = RepairHeader._to_c(self)
        return int(get_library().serval_stream_repair_header_compact_size(ctypes.byref(c_hdr)))

    def relative_size(self) -> int:
        """Return exact M2-R relative wire size (``6`` GF16, ``7`` GF32), or ``0`` if invalid."""
        c_hdr = RepairHeader._to_c(self)
        return int(get_library().serval_stream_repair_header_relative_size(ctypes.byref(c_hdr)))

    def to_bytes(self) -> bytes:
        """Serialize this repair header into 32 portable little-endian bytes."""
        lib = get_library()
        c_hdr = RepairHeader._to_c(self)
        out = bytearray(SERVAL_STREAM_REPAIR_HEADER_BYTES)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_repair_header_serialize(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes
            )
            lib.check(st, "RepairHeader.to_bytes")
        return bytes(out)

    @classmethod
    def from_bytes(cls, data: Any) -> RepairHeader:
        """Deserialize a 32-byte little-endian Mode 2 repair header."""
        lib = get_library()
        c_hdr = CStreamRepairHeader()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_stream_repair_header_deserialize(
                pin.ptr, pin.nbytes, ctypes.byref(c_hdr)
            )
            lib.check(st, "RepairHeader.from_bytes")
        return cls._from_c(c_hdr)

    def to_compact_into(self, out: Any) -> int:
        """Serialize in stateless M2-Var form (8..14 B; omits ``repair_seq``) into ``out``."""
        lib = get_library()
        c_hdr = RepairHeader._to_c(self)
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_repair_header_serialize_compact(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "RepairHeader.to_compact_into")
        return int(written.value)

    def to_compact_bytes(self) -> bytes:
        """Serialize in stateless M2-Var form (8..14 B; decoded ``repair_seq`` is ``0``)."""
        out = bytearray(SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES)
        n = self.to_compact_into(out)
        return bytes(out[:n])

    @classmethod
    def from_compact_bytes(cls, data: Any) -> tuple[RepairHeader, int]:
        """Deserialize an M2-Var repair header (8..14 B); return ``(header, bytes_consumed)``."""
        lib = get_library()
        c_hdr = CStreamRepairHeader()
        consumed = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_stream_repair_header_deserialize_compact(
                pin.ptr, pin.nbytes, ctypes.byref(c_hdr), ctypes.byref(consumed)
            )
            lib.check(st, "RepairHeader.from_compact_bytes")
        return cls._from_c(c_hdr), int(consumed.value)

    def to_relative_into(self, out: Any) -> int:
        """Serialize in transport-anchored M2-R form (6 B GF16 / 7 B GF32) into ``out``.

        SECURITY WARNING: Use ONLY when the enclosing AEAD/transport layer authenticates
        ``[min_win_start, max_win_start]`` of width ``< 262,144`` for each datagram. For
        bare UDP or unauthenticated links, use :meth:`to_compact_into` instead.
        """
        lib = get_library()
        c_hdr = RepairHeader._to_c(self)
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_repair_header_serialize_relative(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "RepairHeader.to_relative_into")
        return int(written.value)

    def to_relative_bytes(self) -> bytes:
        """Serialize in transport-anchored M2-R form (6 B GF16 / 7 B GF32; see security warning)."""
        out = bytearray(SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES)
        n = self.to_relative_into(out)
        return bytes(out[:n])

    @classmethod
    def from_relative_bytes(
        cls,
        data: Any,
        *,
        min_win_start: int,
        max_win_start: int,
    ) -> tuple[RepairHeader, int]:
        """Deserialize an M2-R relative repair header anchored in ``[min_win_start, max_win_start]``.

        SECURITY WARNING: ``[min_win_start, max_win_start]`` (width ``< 262,144``) MUST be
        authenticated by the enclosing transport/AEAD layer. Returns ``(header, bytes_consumed)``.
        """
        min_ws = check_uint64(min_win_start, "min_win_start")
        max_ws = check_uint64(max_win_start, "max_win_start")
        lib = get_library()
        c_hdr = CStreamRepairHeader()
        consumed = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_stream_repair_header_deserialize_relative(
                pin.ptr, pin.nbytes, min_ws, max_ws, ctypes.byref(c_hdr), ctypes.byref(consumed)
            )
            lib.check(st, "RepairHeader.from_relative_bytes")
        return cls._from_c(c_hdr), int(consumed.value)


def _require_repair_header(header: Any) -> CStreamRepairHeader:
    if not isinstance(header, RepairHeader):
        raise TypeError(f"header must be a RepairHeader (not {type(header).__name__})")
    return RepairHeader._to_c(header)


@dataclass(frozen=True)
class StreamCompactFrame:
    """Multiplexed Mode 2 M2-Var wire frame (5/7/9 B source or 8..14 B repair).

    Also serves as the shared decoded frame value returned by
    :meth:`StreamShortFrame.deserialize` (F1) and :meth:`StreamRelativeFrame.deserialize` (F2).
    """

    kind: StreamCompactFrameKind
    source_seq: int = 0
    repair: Optional[RepairHeader] = None

    MIN_BYTES = SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES
    MAX_BYTES = SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES

    @property
    def is_source(self) -> bool:
        return self.kind == StreamCompactFrameKind.SOURCE

    @property
    def is_repair(self) -> bool:
        return self.kind == StreamCompactFrameKind.REPAIR

    @classmethod
    def _from_c(cls, c_frame: CStreamCompactFrame) -> StreamCompactFrame:
        kind = StreamCompactFrameKind(int(c_frame.kind))
        if kind == StreamCompactFrameKind.SOURCE:
            return cls(kind=kind, source_seq=int(c_frame.source_seq), repair=None)
        return cls(kind=kind, source_seq=0, repair=RepairHeader._from_c(c_frame.repair))

    @staticmethod
    def size_from_prefix(prefix: Any) -> int:
        """Return total M2-Var frame header bytes from leading ``prefix``, or ``0`` if invalid/short."""
        lib = get_library()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(prefix, name="prefix")
            return int(lib.serval_stream_compact_frame_size_from_prefix(pin.ptr, pin.nbytes))

    @staticmethod
    def source_size(seq: int) -> int:
        """Return exact M2-Var source frame header size (5/7/9 B), or ``0`` if ``seq`` invalid."""
        seq_val = check_uint64(seq, "seq")
        return int(get_library().serval_stream_compact_frame_source_size(seq_val))

    @staticmethod
    def repair_size(header: RepairHeader) -> int:
        """Return exact M2-Var repair frame header size (8..14 B), or ``0`` if invalid."""
        c_hdr = _require_repair_header(header)
        return int(get_library().serval_stream_repair_header_compact_size(ctypes.byref(c_hdr)))

    @staticmethod
    def serialize_source_into(seq: int, out: Any) -> int:
        """Serialize an M2-Var source frame header into ``out``; return bytes written."""
        seq_val = check_uint64(seq, "seq")
        lib = get_library()
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_compact_frame_serialize_source(
                seq_val, pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "StreamCompactFrame.serialize_source_into")
        return int(written.value)

    @staticmethod
    def serialize_source(seq: int) -> bytes:
        """Serialize an M2-Var source frame header (5/7/9 B)."""
        out = bytearray(SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES)
        n = StreamCompactFrame.serialize_source_into(seq, out)
        return bytes(out[:n])

    @staticmethod
    def serialize_repair_into(header: RepairHeader, out: Any) -> int:
        """Serialize an M2-Var repair frame header into ``out``; return bytes written."""
        c_hdr = _require_repair_header(header)
        lib = get_library()
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_compact_frame_serialize_repair(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "StreamCompactFrame.serialize_repair_into")
        return int(written.value)

    @staticmethod
    def serialize_repair(header: RepairHeader) -> bytes:
        """Serialize an M2-Var repair frame header (8..14 B)."""
        out = bytearray(SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES)
        n = StreamCompactFrame.serialize_repair_into(header, out)
        return bytes(out[:n])

    @classmethod
    def deserialize(cls, data: Any) -> tuple[StreamCompactFrame, int]:
        """Deserialize an M2-Var source or repair frame header; return ``(frame, bytes_consumed)``."""
        lib = get_library()
        c_frame = CStreamCompactFrame()
        consumed = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_stream_compact_frame_deserialize(
                pin.ptr, pin.nbytes, ctypes.byref(c_frame), ctypes.byref(consumed)
            )
            lib.check(st, "StreamCompactFrame.deserialize")
        return cls._from_c(c_frame), int(consumed.value)


class StreamShortFrame:
    """Opt-in Mode 2 F1 Short Absolute Multiplexed Frame (2..9 B source, 6..14 B repair).

    Stateless and safe over bare UDP or unauthenticated data diodes.
    """

    MIN_BYTES = SERVAL_STREAM_FRAME_SHORT_MIN_BYTES
    MAX_BYTES = SERVAL_STREAM_FRAME_SHORT_MAX_BYTES
    MAX_SHORT_WINDOW = SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW

    @staticmethod
    def size_from_prefix(prefix: Any) -> int:
        """Return total F1 frame header bytes from leading ``prefix``, or ``0`` if invalid/short."""
        lib = get_library()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(prefix, name="prefix")
            return int(lib.serval_stream_short_frame_size_from_prefix(pin.ptr, pin.nbytes))

    @staticmethod
    def source_size(seq: int) -> int:
        """Return exact F1 source frame header size (2/3/4/5/7/9 B), or ``0`` if invalid."""
        seq_val = check_uint64(seq, "seq")
        return int(get_library().serval_stream_short_frame_source_size(seq_val))

    @staticmethod
    def repair_size(header: RepairHeader) -> int:
        """Return exact F1 repair frame header size (6..14 B), or ``0`` if invalid."""
        c_hdr = _require_repair_header(header)
        return int(get_library().serval_stream_short_frame_repair_size(ctypes.byref(c_hdr)))

    @staticmethod
    def serialize_source_into(seq: int, out: Any) -> int:
        """Serialize an F1 source frame header into ``out``; return bytes written."""
        seq_val = check_uint64(seq, "seq")
        lib = get_library()
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_short_frame_serialize_source(
                seq_val, pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "StreamShortFrame.serialize_source_into")
        return int(written.value)

    @staticmethod
    def serialize_source(seq: int) -> bytes:
        """Serialize an F1 source frame header (2..9 B)."""
        out = bytearray(SERVAL_STREAM_FRAME_SHORT_MAX_BYTES)
        n = StreamShortFrame.serialize_source_into(seq, out)
        return bytes(out[:n])

    @staticmethod
    def serialize_repair_into(header: RepairHeader, out: Any) -> int:
        """Serialize an F1 repair frame header into ``out``; return bytes written."""
        c_hdr = _require_repair_header(header)
        lib = get_library()
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_short_frame_serialize_repair(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "StreamShortFrame.serialize_repair_into")
        return int(written.value)

    @staticmethod
    def serialize_repair(header: RepairHeader) -> bytes:
        """Serialize an F1 repair frame header (6..14 B)."""
        out = bytearray(SERVAL_STREAM_FRAME_SHORT_MAX_BYTES)
        n = StreamShortFrame.serialize_repair_into(header, out)
        return bytes(out[:n])

    @staticmethod
    def deserialize(data: Any) -> tuple[StreamCompactFrame, int]:
        """Deserialize an F1 source or repair frame header; return ``(frame, bytes_consumed)``."""
        lib = get_library()
        c_frame = CStreamCompactFrame()
        consumed = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_stream_short_frame_deserialize(
                pin.ptr, pin.nbytes, ctypes.byref(c_frame), ctypes.byref(consumed)
            )
            lib.check(st, "StreamShortFrame.deserialize")
        return StreamCompactFrame._from_c(c_frame), int(consumed.value)


class StreamRelativeFrame:
    """Opt-in Mode 2 F2 Relative Multiplexed Frame (2 B source, 5/6/7 B repair, ``b = 15``).

    SECURITY WARNING: Use ONLY under an enclosing AEAD transport (SRTP/DTLS/QUIC) that
    authenticates ``[min_seq, max_seq]`` with width ``< 32,768`` (``MAX_SPAN``). For bare
    UDP or unauthenticated links, use :class:`StreamShortFrame` or :class:`StreamCompactFrame`.
    """

    MIN_BYTES = SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES
    MAX_BYTES = SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES
    MAX_SPAN = SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN

    @staticmethod
    def size_from_prefix(prefix: Any) -> int:
        """Return total F2 frame header bytes (2/5/6/7 B) from 1-byte ``prefix``, or ``0`` if reserved/empty."""
        lib = get_library()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(prefix, name="prefix")
            return int(lib.serval_stream_relative_frame_size_from_prefix(pin.ptr, pin.nbytes))

    @staticmethod
    def source_size(seq: int) -> int:
        """Return exact F2 source frame header size (``2``), or ``0`` if ``seq`` exceeds stream max."""
        seq_val = check_uint64(seq, "seq")
        return int(get_library().serval_stream_relative_frame_source_size(seq_val))

    @staticmethod
    def repair_size(header: RepairHeader) -> int:
        """Return exact F2 repair frame header size (5/6/7 B), or ``0`` if invalid."""
        c_hdr = _require_repair_header(header)
        return int(get_library().serval_stream_relative_frame_repair_size(ctypes.byref(c_hdr)))

    @staticmethod
    def serialize_source_into(seq: int, out: Any) -> int:
        """Serialize an F2 2-byte source frame header into ``out``; return bytes written."""
        seq_val = check_uint64(seq, "seq")
        lib = get_library()
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_relative_frame_serialize_source(
                seq_val, pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "StreamRelativeFrame.serialize_source_into")
        return int(written.value)

    @staticmethod
    def serialize_source(seq: int) -> bytes:
        """Serialize an F2 2-byte source frame header."""
        out = bytearray(SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES)
        n = StreamRelativeFrame.serialize_source_into(seq, out)
        return bytes(out[:n])

    @staticmethod
    def serialize_repair_into(header: RepairHeader, out: Any) -> int:
        """Serialize an F2 5/6/7-byte repair frame header into ``out``; return bytes written."""
        c_hdr = _require_repair_header(header)
        lib = get_library()
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_stream_relative_frame_serialize_repair(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "StreamRelativeFrame.serialize_repair_into")
        return int(written.value)

    @staticmethod
    def serialize_repair(header: RepairHeader) -> bytes:
        """Serialize an F2 5/6/7-byte repair frame header."""
        out = bytearray(SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES)
        n = StreamRelativeFrame.serialize_repair_into(header, out)
        return bytes(out[:n])

    @staticmethod
    def deserialize(
        data: Any,
        *,
        min_seq: int,
        max_seq: int,
    ) -> tuple[StreamCompactFrame, int]:
        """Deserialize an F2 frame anchored in authenticated ``[min_seq, max_seq]`` (span ``< 32,768``).

        Returns ``(frame, bytes_consumed)``.
        """
        lo = check_uint64(min_seq, "min_seq")
        hi = check_uint64(max_seq, "max_seq")
        lib = get_library()
        c_frame = CStreamCompactFrame()
        consumed = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_stream_relative_frame_deserialize(
                pin.ptr, pin.nbytes, lo, hi, ctypes.byref(c_frame), ctypes.byref(consumed)
            )
            lib.check(st, "StreamRelativeFrame.deserialize")
        return StreamCompactFrame._from_c(c_frame), int(consumed.value)


@dataclass(frozen=True)
class RecoveredPacket:
    """A lost source packet reconstructed causally by :class:`StreamDecoder`."""

    seq: int
    data: bytes


@dataclass(frozen=True)
class StreamDecoderStats:
    """Cumulative diagnostic counters from :class:`StreamDecoder`."""

    source_received: int
    repairs_received: int
    packets_recovered: int
    stage1_chunk_cancellations: int
    stage2_chunk_cancellations: int
    stage3_deg1_peels: int
    stage3_dense_cauchy_solves: int
    stage3_staircase_pivots: int
    singular_holds: int

    @classmethod
    def _from_c(cls, st: CStreamDecoderStats) -> StreamDecoderStats:
        return cls(
            source_received=int(st.source_received),
            repairs_received=int(st.repairs_received),
            packets_recovered=int(st.packets_recovered),
            stage1_chunk_cancellations=int(st.stage1_chunk_cancellations),
            stage2_chunk_cancellations=int(st.stage2_chunk_cancellations),
            stage3_deg1_peels=int(st.stage3_deg1_peels),
            stage3_dense_cauchy_solves=int(st.stage3_dense_cauchy_solves),
            stage3_staircase_pivots=int(st.stage3_staircase_pivots),
            singular_holds=int(st.singular_holds),
        )


def stream_repair_wire_bytes(
    packet_bytes: int,
    parity_field: StreamParityField = StreamParityField.GF16,
) -> int:
    """Return exact Mode 2 repair wire length (``align_up(S, 2)`` GF16, ``align_up(S, 4)`` GF32)."""
    s = check_size(packet_bytes, "packet_bytes")
    field = check_uint32(parity_field, "parity_field")
    return int(get_library().serval_stream_repair_wire_bytes(s, field))


def _stream_cfg_to_c(config: StreamConfig) -> CStreamConfig:
    """Convert ``config`` (user code runs here, outside any lock) into a private base copy.

    Rejects ``to_c()`` overrides returning anything but a ``CStreamConfig`` BEFORE any
    handle state is touched, so ctypes marshalling can never fail mid-reset.
    """
    c_cfg = config.to_c()
    if not issubclass(type(c_cfg), CStreamConfig):  # type() ignores a spoofed __class__.
        raise TypeError("StreamConfig.to_c() must return a CStreamConfig")
    return CStreamConfig.from_buffer_copy(c_cfg)  # Copy checks the source buffer extent.


# ============================================================================
# Mode 2: StreamEncoder
# ============================================================================


class StreamEncoder(NativeHandle):
    """Zero-delay causal sliding-window Mode 2 streaming encoder."""

    def __init__(self, config: StreamConfig, *, pool: Optional[ThreadPool] = None) -> None:
        self._begin_init()
        op = "StreamEncoder.__init__"
        if not isinstance(config, StreamConfig):
            raise TypeError(f"config must be a StreamConfig (not {type(config).__name__})")
        validate_pool_arg(pool, op)
        c_cfg = _stream_cfg_to_c(config)
        lib = get_library()
        # True once a repair with repair_seq == UINT64_MAX was emitted (native exhaustion);
        # lets the emit preflight distinguish exhaustion without any allocation or probe.
        self._seq_exhausted = False

        def create_fn(out_ptr: ctypes.c_void_p) -> int:
            if pool is not None:
                with borrow_pool(pool, lib, op) as pool_ptr:
                    return int(
                        lib.serval_stream_encoder_create_with_pool(
                            ctypes.byref(c_cfg), pool_ptr, ctypes.byref(out_ptr)
                        )
                    )
            return int(lib.serval_stream_encoder_create(ctypes.byref(c_cfg), ctypes.byref(out_ptr)))

        self._create_handle(
            lib,
            lib.serval_stream_encoder_destroy,
            "StreamEncoder",
            op,
            create_fn,
            handle_kind=HANDLE_KIND_STREAM_ENCODER,
        )

    def reset(self, config: Optional[StreamConfig] = None) -> None:
        """Transactionally reset the stream encoder.

        Passing ``config=None`` restarts the stream while preserving the existing
        configuration (including ``num_threads``).
        """
        op = "StreamEncoder.reset"
        state = _senc_open(self, op)
        if config is not None and not isinstance(config, StreamConfig):
            raise TypeError(f"config must be StreamConfig or None (not {type(config).__name__})")
        c_cfg = _stream_cfg_to_c(config) if config is not None else None
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
            prev_exhausted = self._seq_exhausted
            self._seq_exhausted = False  # A (possibly interrupted) native reset restarts the sequence.
            st = state.lib.serval_stream_encoder_reset(ptr, cfg_arg)
            if st != int(Status.OK):
                self._seq_exhausted = prev_exhausted
                state.lib.check(st, op)

    def add_source_packet(self, seq: int, data: Any) -> None:
        """Push the next causal source packet ``seq`` (exact ``packet_bytes`` bytes)."""
        op = "StreamEncoder.add_source_packet"
        state = _senc_open(self, op)
        seq_val = check_uint64(seq, "seq")
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = _senc_ptr_locked(self, op)
                st = state.lib.serval_stream_encoder_add_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes
                )
                state.lib.check(st, op)

    def advance_window(self, new_win_start: int) -> None:
        """Advance ``window_start`` early (e.g., on receiver ACK), retiring packets ``< new_win_start``."""
        op = "StreamEncoder.advance_window"
        state = _senc_open(self, op)
        new_start = check_uint64(new_win_start, "new_win_start")
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            st = state.lib.serval_stream_encoder_advance_window(ptr, new_start)
            state.lib.check(st, op)

    def _preflight_emit_locked(self, state: HandleState, ptr: Any, count: int, operation: str) -> None:
        """Report native-precedence emit errors BEFORE allocating outputs (lock held).

        Allocation-free mirror of ``StreamEncoder::emit_repair_batch``: repair-sequence
        exhaustion or overflow (CAPACITY_EXCEEDED) beats an empty window
        (NEED_MORE_PACKETS). Exhaustion is known exactly from ``self._seq_exhausted``,
        set whenever a repair with ``repair_seq == UINT64_MAX`` is emitted.
        """
        nrs = int(state.lib.serval_stream_encoder_next_repair_seq(ptr))
        if self._seq_exhausted or count - 1 > UINT64_MAX - nrs:
            raise ServalCapacityExceededError(
                f"{count} repairs from repair_seq {nrs} exceed the 2^64 repair sequence space",
                status=Status.CAPACITY_EXCEEDED,
                operation=operation,
            )
        if int(state.lib.serval_stream_encoder_active_window_count(ptr)) == 0:
            raise ServalNeedMorePacketsError(
                "active stream window is empty", status=Status.NEED_MORE_PACKETS, operation=operation
            )

    def _note_emitted_locked(self, last_hdr: Any) -> None:
        """Record native repair-sequence exhaustion from the last emitted header (lock held)."""
        if last_hdr.repair_seq == UINT64_MAX:
            self._seq_exhausted = True

    def emit_repair(self) -> tuple[RepairHeader, bytes]:
        """Emit one causal repair packet covering the active window."""
        op = "StreamEncoder.emit_repair"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
            self._preflight_emit_locked(state, ptr, 1, op)
            out = alloc_bytearray(wire_len, op)
            c_hdr = CStreamRepairHeader()
            with BufferPinSet() as pins:
                pin = pins.add_writable(out, name="out")
                st = state.lib.serval_stream_encoder_emit_repair(
                    ptr, pin.ptr, pin.nbytes, ctypes.byref(c_hdr)
                )
                state.lib.check(st, op)
                self._note_emitted_locked(c_hdr)
            return RepairHeader._from_c(c_hdr), bytes(out)

    def emit_repair_into(self, out: Any) -> tuple[RepairHeader, int]:
        """Emit one causal repair zero-copy into writable buffer ``out``; return ``(header, bytes_written)``."""
        op = "StreamEncoder.emit_repair_into"
        state = _senc_open(self, op)
        c_hdr = CStreamRepairHeader()
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = _senc_ptr_locked(self, op)
                wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
                st = state.lib.serval_stream_encoder_emit_repair(
                    ptr, pin.ptr, pin.nbytes, ctypes.byref(c_hdr)
                )
                state.lib.check(st, op)
                self._note_emitted_locked(c_hdr)
        return RepairHeader._from_c(c_hdr), wire_len

    def emit_repair_batch(self, count: int) -> list[tuple[RepairHeader, bytes]]:
        """Emit ``count`` consecutive causal repair packets covering the active window."""
        op = "StreamEncoder.emit_repair_batch"
        state = _senc_open(self, op)
        cnt = check_uint32(count, "count")
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            if cnt == 0:
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, 0, None, 0, 0, None
                )
                state.lib.check(st, op)
                return []
            self._preflight_emit_locked(state, ptr, cnt, op)
            wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
            slab = alloc_bytearray(cnt * wire_len, op)
            c_hdrs = scratch_array(state, "hdrs", CStreamRepairHeader, cnt, op)[0]
            with BufferPinSet() as pins:
                pin = pins.add_writable(slab, name="slab")
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, cnt, pin.ptr, pin.nbytes, wire_len, c_hdrs
                )
                state.lib.check(st, op)
                self._note_emitted_locked(c_hdrs[cnt - 1])
            mv = memoryview(slab)
            try:
                return [
                    (
                        RepairHeader._from_c(c_hdrs[i]),
                        bytes(mv[i * wire_len : (i + 1) * wire_len]),
                    )
                    for i in range(cnt)
                ]
            finally:
                mv.release()

    def emit_repair_batch_into(self, outputs: Iterable[Any]) -> list[RepairHeader]:
        """Emit consecutive causal repairs zero-copy into ``outputs``; return their headers."""
        op = "StreamEncoder.emit_repair_batch_into"
        state = _senc_open(self, op)
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use emit_repair_batch_flat_into() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        cnt = check_uint32(len(out_tuple), "len(outputs)")
        with BufferPinSet() as pins:
            for i, buf in enumerate(out_tuple):
                pins.add_writable(buf, name=f"outputs[{i}]")
            pins.check_disjoint()
            with state.lock:
                ptr = _senc_ptr_locked(self, op)
                if cnt == 0:
                    st = state.lib.serval_stream_encoder_emit_repair_batch(
                        ptr, 0, None, None, None
                    )
                    state.lib.check(st, op)
                    return []
                c_hdrs = scratch_array(state, "hdrs", CStreamRepairHeader, cnt, op)[0]
                ptr_arr = scratch_array(state, "out_addrs", ctypes.c_void_p, cnt, op, U8_PTR_PTR)
                ptr_arr[0][:cnt] = [p.c_addr for p in pins.pins]
                cap_arr = scratch_array(state, "caps", ctypes.c_size_t, cnt, op)[0]
                cap_arr[:cnt] = [p.nbytes for p in pins.pins]
                st = state.lib.serval_stream_encoder_emit_repair_batch(
                    ptr, cnt, ptr_arr[1], cap_arr, c_hdrs
                )
                state.lib.check(st, op)
                self._note_emitted_locked(c_hdrs[cnt - 1])
                return [RepairHeader._from_c(c_hdrs[i]) for i in range(cnt)]

    def emit_repair_batch_flat_into(
        self,
        count: int,
        out: Any,
        *,
        row_stride: int = 0,
    ) -> list[RepairHeader]:
        """Emit ``count`` consecutive causal repairs zero-copy into one contiguous buffer ``out``.

        Native precedence is preserved: ``count == 0`` succeeds without touching ``out``;
        then the stride and destination extent are validated (INVALID_SIZE); then repair
        sequence exhaustion (CAPACITY_EXCEEDED) and an empty window (NEED_MORE_PACKETS).
        """
        op = "StreamEncoder.emit_repair_batch_flat_into"
        state = _senc_open(self, op)
        cnt = check_uint32(count, "count")
        if cnt == 0:
            # Native returns OK for count == 0 before inspecting any other argument.
            with state.lock:
                ptr = _senc_ptr_locked(self, op)
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, 0, None, 0, 0, None
                )
                state.lib.check(st, op)
            return []
        stride = check_size(row_stride, "row_stride")
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = _senc_ptr_locked(self, op)
                wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
                eff_stride = wire_len if stride == 0 else stride
                if eff_stride < wire_len or (cnt - 1) * eff_stride + wire_len > pin.nbytes:
                    raise ServalInvalidSizeError(
                        f"destination buffer too small ({pin.nbytes} B) for {cnt} repairs "
                        f"with stride {eff_stride} B and wire length {wire_len} B",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                self._preflight_emit_locked(state, ptr, cnt, op)
                c_hdrs = scratch_array(state, "hdrs", CStreamRepairHeader, cnt, op)[0]
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, cnt, pin.ptr, pin.nbytes, stride, c_hdrs
                )
                state.lib.check(st, op)
                self._note_emitted_locked(c_hdrs[cnt - 1])
                return [RepairHeader._from_c(c_hdrs[i]) for i in range(cnt)]

    @property
    def packet_bytes(self) -> int:
        op = "StreamEncoder.packet_bytes"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_packet_bytes(ptr))

    @property
    def repair_wire_bytes(self) -> int:
        op = "StreamEncoder.repair_wire_bytes"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))

    @property
    def window_size(self) -> int:
        op = "StreamEncoder.window_size"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_window_size(ptr))

    @property
    def window_start(self) -> int:
        op = "StreamEncoder.window_start"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_window_start(ptr))

    @property
    def window_end_exclusive(self) -> int:
        op = "StreamEncoder.window_end_exclusive"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_window_end_exclusive(ptr))

    @property
    def active_window_count(self) -> int:
        op = "StreamEncoder.active_window_count"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_active_window_count(ptr))

    @property
    def next_repair_seq(self) -> int:
        op = "StreamEncoder.next_repair_seq"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_next_repair_seq(ptr))

    @property
    def num_threads(self) -> int:
        op = "StreamEncoder.num_threads"
        state = _senc_state(self, op)
        with state.lock:
            ptr = _senc_ptr_locked(self, op)
            return int(state.lib.serval_stream_encoder_num_threads(ptr))


# ============================================================================
# Mode 2: StreamDecoder (Poll-Based FIFO — Zero Callback Trampoline Hazards)
# ============================================================================


class StreamDecoder(NativeHandle):
    """Zero-delay causal sliding-window Mode 2 streaming decoder.

    Uses the C ABI's poll-based bounded recovery FIFO
    (``recovered_count`` / ``pending_recovered_count``, ``pop_recovered``,
    ``pop_recovered_into``, ``drain_recovered``) so Python never registers
    C->Python ``CFUNCTYPE`` callbacks across GIL-released native calls.
    """

    def __init__(self, config: StreamConfig, *, pool: Optional[ThreadPool] = None) -> None:
        self._begin_init()
        op = "StreamDecoder.__init__"
        if not isinstance(config, StreamConfig):
            raise TypeError(f"config must be a StreamConfig (not {type(config).__name__})")
        validate_pool_arg(pool, op)
        c_cfg = _stream_cfg_to_c(config)
        lib = get_library()
        # Wrapper-owned delivery state (guarded by state.lock): natively popped packets
        # not yet handed to the caller (see _settle_inflight_locked / _held), the record
        # published before an in-flight native pop, and one reusable spare record.
        self._held: deque[list[Any]] = deque()
        self._inflight: Optional[list[Any]] = None
        self._spare: Optional[list[Any]] = None
        self._recycle_candidate: Optional[list[Any]] = None

        def create_fn(out_ptr: ctypes.c_void_p) -> int:
            if pool is not None:
                with borrow_pool(pool, lib, op) as pool_ptr:
                    return int(
                        lib.serval_stream_decoder_create_with_pool(
                            ctypes.byref(c_cfg), None, None, pool_ptr, ctypes.byref(out_ptr)
                        )
                    )
            return int(
                lib.serval_stream_decoder_create(
                    ctypes.byref(c_cfg), None, None, ctypes.byref(out_ptr)
                )
            )

        self._create_handle(
            lib,
            lib.serval_stream_decoder_destroy,
            "StreamDecoder",
            op,
            create_fn,
            handle_kind=HANDLE_KIND_STREAM_DECODER,
        )

    def reset(self, config: Optional[StreamConfig] = None) -> None:
        """Transactionally reset the stream decoder (``config=None`` preserves existing config)."""
        op = "StreamDecoder.reset"
        state = _sdec_open(self, op)
        if config is not None and not isinstance(config, StreamConfig):
            raise TypeError(f"config must be StreamConfig or None (not {type(config).__name__})")
        c_cfg = _stream_cfg_to_c(config) if config is not None else None
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
            # Invalidate wrapper-held delivery state BEFORE the native reset: if the call is
            # interrupted (uncertain outcome), packets from the old stream/config can never
            # be delivered afterwards. Restore them only on a KNOWN rejected reset.
            fresh: deque[list[Any]] = deque()
            old_state = (self._held, self._inflight, self._spare, self._recycle_candidate)
            self._held, self._inflight, self._spare, self._recycle_candidate = fresh, None, None, None
            try:
                st = int(state.lib.serval_stream_decoder_reset(ptr, cfg_arg, None, None))
            except ctypes.ArgumentError:
                # Rejected during ctypes marshalling: C was never entered.
                self._held, self._inflight, self._spare, self._recycle_candidate = old_state
                raise
            if st != int(Status.OK):
                self._held, self._inflight, self._spare, self._recycle_candidate = old_state
                state.lib.check(st, op)

    def add_source_packet(self, seq: int, data: Any) -> None:
        """Ingest a received systematic source packet ``seq`` (exact ``packet_bytes`` bytes)."""
        op = "StreamDecoder.add_source_packet"
        state = _sdec_open(self, op)
        seq_val = check_uint64(seq, "seq")
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = _sdec_ptr_locked(self, op)
                st = state.lib.serval_stream_decoder_add_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes
                )
                state.lib.check(st, op)

    def add_repair_packet(self, header: RepairHeader, data: Any) -> None:
        """Ingest one received causal repair packet (exact ``repair_wire_bytes`` bytes)."""
        op = "StreamDecoder.add_repair_packet"
        state = _sdec_open(self, op)
        if not isinstance(header, RepairHeader):
            raise TypeError(f"header must be a RepairHeader (not {type(header).__name__})")
        c_hdr = header._to_c()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = _sdec_ptr_locked(self, op)
                st = state.lib.serval_stream_decoder_add_repair_packet(
                    ptr, ctypes.byref(c_hdr), pin.ptr, pin.nbytes
                )
                state.lib.check(st, op)

    def add_repair_batch(
        self,
        headers: Iterable[RepairHeader],
        packets: Iterable[Any],
    ) -> None:
        """Ingest a batch of causal repair packets (enabling shared V_4-coset cancellation).

        Note on partial-commit semantics (matching ``serval_stream_decoder_add_repair_batch``):
        if a native error occurs partway through the batch, earlier valid repairs may
        already have been ingested and queued recovered packets into the pull FIFO;
        callers should still inspect/drain :meth:`drain_recovered` after catching an error.
        """
        op = "StreamDecoder.add_repair_batch"
        state = _sdec_open(self, op)
        hdrs_tuple = tuple(headers)
        reject_bare_buffer_as_sequence(
            packets, "packets", "use add_repair_batch_flat() for a single contiguous buffer"
        )
        pkts_tuple = tuple(packets)
        if len(hdrs_tuple) != len(pkts_tuple):
            raise ServalInvalidArgumentError(
                f"headers length ({len(hdrs_tuple)}) != packets length ({len(pkts_tuple)})",
                status=Status.INVALID_ARGUMENT,
                operation=op,
            )
        cnt = check_uint32(len(hdrs_tuple), "len(headers)")
        c_hdrs_list: list[CStreamRepairHeader] = []
        for i, h in enumerate(hdrs_tuple):
            if not isinstance(h, RepairHeader):
                raise TypeError(f"headers[{i}] must be a RepairHeader (not {type(h).__name__})")
            c_hdrs_list.append(RepairHeader._to_c(h))  # Fresh, reference-free structs.
        with BufferPinSet() as pins:
            for i, pkt in enumerate(pkts_tuple):
                pins.add_readonly(pkt, name=f"packets[{i}]")
            with state.lock:
                ptr = _sdec_ptr_locked(self, op)
                if cnt == 0:
                    st = state.lib.serval_stream_decoder_add_repair_batch(
                        ptr, None, None, None, 0
                    )
                    state.lib.check(st, op)
                    return
                c_hdrs = scratch_array(state, "hdrs", CStreamRepairHeader, cnt, op)[0]
                c_hdrs[:cnt] = c_hdrs_list
                ptr_arr = scratch_array(state, "in_addrs", ctypes.c_void_p, cnt, op, U8_PTR_PTR)
                ptr_arr[0][:cnt] = [p.c_addr for p in pins.pins]
                len_arr = scratch_array(state, "in_lens", ctypes.c_size_t, cnt, op)[0]
                len_arr[:cnt] = [p.nbytes for p in pins.pins]
                st = state.lib.serval_stream_decoder_add_repair_batch(
                    ptr, c_hdrs, ptr_arr[1], len_arr, cnt
                )
                state.lib.check(st, op)

    def add_repair_batch_flat(
        self,
        headers: Iterable[RepairHeader],
        repairs_flat: Any,
        *,
        row_stride: int = 0,
    ) -> None:
        """Ingest a batch of repairs stored contiguously (zero pointer-table overhead).

        Note on partial-commit semantics (matching ``serval_stream_decoder_add_repair_batch_contiguous``):
        if a native error occurs partway through the batch, earlier valid repairs may
        already have been ingested and queued recovered packets into the pull FIFO;
        callers should still inspect/drain :meth:`drain_recovered` after catching an error.
        """
        op = "StreamDecoder.add_repair_batch_flat"
        state = _sdec_open(self, op)
        hdrs_tuple = tuple(headers)
        cnt = check_uint32(len(hdrs_tuple), "len(headers)")
        stride = check_size(row_stride, "row_stride")
        c_hdrs_list: list[CStreamRepairHeader] = []
        for i, h in enumerate(hdrs_tuple):
            if not isinstance(h, RepairHeader):
                raise TypeError(f"headers[{i}] must be a RepairHeader (not {type(h).__name__})")
            c_hdrs_list.append(RepairHeader._to_c(h))  # Fresh, reference-free structs.
        with BufferPinSet() as pins:
            pin = pins.add_readonly(repairs_flat, name="repairs_flat")
            with state.lock:
                ptr = _sdec_ptr_locked(self, op)
                if cnt == 0:
                    st = state.lib.serval_stream_decoder_add_repair_batch_contiguous(
                        ptr, None, None, 0, stride, 0
                    )
                    state.lib.check(st, op)
                    return
                c_hdrs = scratch_array(state, "hdrs", CStreamRepairHeader, cnt, op)[0]
                c_hdrs[:cnt] = c_hdrs_list
                st = state.lib.serval_stream_decoder_add_repair_batch_contiguous(
                    ptr, c_hdrs, pin.ptr, pin.nbytes, stride, cnt
                )
                state.lib.check(st, op)

    @property
    def recovered_count(self) -> int:
        """Return current depth of the recovered-packet pull FIFO (upper bound).

        Matches C ABI ``serval_stream_decoder_recovered_count()`` plus any packets
        already popped natively but held by the wrapper for redelivery. Un-popped
        packets evicted past the retention ring are skipped when popping, so fewer
        packets than this count may actually be returned.
        """
        op = "StreamDecoder.recovered_count"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            held = len(self._held)
            rec = self._inflight
            if rec is not None and rec[2].value > 0 and not (self._held and self._held[-1] is rec):
                held += 1
            return int(state.lib.serval_stream_decoder_recovered_count(ptr)) + held

    @property
    def pending_recovered_count(self) -> int:
        """Alias of :attr:`recovered_count` (upper bound on queued recovered packets)."""
        return self.recovered_count

    # ------------------------------------------------------------------------
    # Lossless wrapper-owned delivery records (all guarded by state.lock)
    #
    # Every native pop lands in a wrapper-owned record
    #   [c_uint64 seq, bytearray buf, c_size_t written, RecoveredPacket|None, c_uint8[] view]
    # that is published in ``self._inflight`` BEFORE the native call (with written = 0).
    # A committed pop is identified by ``written > 0`` and the record then occupies
    # exactly ONE position in ``self._held`` until a pop API hands it to the caller, so
    # neither a Python allocation failure nor an asynchronous interrupt at any point can
    # lose or duplicate a recovered packet.
    # ------------------------------------------------------------------------

    def _settle_recycle_locked(self) -> None:
        """Recycle the last handed-over record once its dequeue has demonstrably committed."""
        cand = self._recycle_candidate
        if cand is None:
            return
        if not (self._held and self._held[0] is cand):
            cand[3] = None
            if self._spare is None:
                self._spare = cand
        self._recycle_candidate = None

    def _settle_inflight_locked(self) -> None:
        self._settle_recycle_locked()
        rec = self._inflight
        if rec is None:
            return
        if rec[2].value > 0 and not (self._held and self._held[-1] is rec):
            self._held.append(rec)  # On MemoryError the record stays in-flight (retried later).
        self._inflight = None

    def _new_record(self, s: int, operation: str) -> list[Any]:
        rec_spare = self._spare
        if rec_spare is not None:
            self._spare = None  # Consumed, or discarded if sized for a previous config.
            if len(rec_spare[1]) == s:
                return rec_spare
        buf = alloc_bytearray(s, operation)
        view = (ctypes.c_uint8 * s).from_buffer(buf) if s > 0 else None
        # [seq, buf, written, RecoveredPacket|None, ctypes view, 1-D byte memoryview of buf]
        return [ctypes.c_uint64(0), buf, ctypes.c_size_t(0), None, view, memoryview(buf)]

    def _recycle_locked(self, rec: list[Any]) -> None:
        rec[3] = None
        if self._spare is None:
            self._spare = rec

    def _pop_native_record_locked(self, state: HandleState, ptr: Any, operation: str) -> bool:
        """Pop ONE native FIFO entry into a wrapper-owned record appended to ``_held``."""
        self._settle_inflight_locked()
        s = int(state.lib.serval_stream_decoder_packet_bytes(ptr))
        rec = self._new_record(s, operation)
        rec[2].value = 0
        rec[3] = None
        dst = ctypes.cast(ctypes.addressof(rec[4]), U8_PTR) if rec[4] is not None else None
        self._inflight = rec  # Published BEFORE native pop: a committed pop is never lost.
        st = int(
            state.lib.serval_stream_decoder_pop_recovered(
                ptr, ctypes.byref(rec[0]), dst, s, ctypes.byref(rec[2])
            )
        )
        if st == int(Status.OK):
            self._settle_inflight_locked()
            return True
        self._inflight = None
        self._recycle_locked(rec)
        if st == int(Status.NEED_MORE_PACKETS):
            return False
        state.lib.check(st, operation)
        return False

    def _ensure_head_locked(self, state: HandleState, ptr: Any, operation: str) -> bool:
        self._settle_inflight_locked()
        if self._held:
            return True
        return self._pop_native_record_locked(state, ptr, operation)

    def _materialize_locked(self, rec: list[Any]) -> RecoveredPacket:
        """Build (once) and cache the ``RecoveredPacket`` for ``rec`` without consuming it."""
        pkt = rec[3]
        if pkt is None:
            buf = rec[1]
            written = int(rec[2].value)
            data = bytes(buf) if written == len(buf) else bytes(memoryview(buf)[:written])
            pkt = RecoveredPacket(seq=int(rec[0].value), data=data)
            rec[3] = pkt
        return pkt

    def pop_recovered(self) -> Optional[RecoveredPacket]:
        """Pop and return the next causally recovered packet, or ``None`` if FIFO is empty.

        A natively popped packet stays owned by the wrapper until it is returned, so a
        failure (e.g. ``MemoryError`` or an interrupt) never loses it: it is returned
        first, in order, by the next ``pop_recovered`` / ``pop_recovered_into`` /
        ``drain_recovered`` call.
        """
        op = "StreamDecoder.pop_recovered"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            if not self._ensure_head_locked(state, ptr, op):
                return None
            rec = self._held[0]
            pkt = self._materialize_locked(rec)
            self._recycle_candidate = rec  # Recycled by the next call, after commit.
            self._held.popleft()  # COMMIT POINT: last mutation before returning.
            return pkt

    def _pop_direct_locked(
        self, state: HandleState, ptr: Any, pin: Any, src: memoryview, s: int, operation: str
    ) -> Optional[int]:
        """Pop ONE native FIFO entry straight into the caller's pinned ``out`` (lock held).

        Only used while the wrapper holds no packets (FIFO order preserved), with
        ``self._spare`` pre-reserved for exactly ``s`` bytes. The native ``seq`` and
        ``written`` out-parameters land in the spare record's own pre-owned ctypes storage,
        so if ANY exception interrupts this call after C has committed the pop (including
        ``MemoryError`` while boxing ``seq``), the packet is re-queued without boxing a
        single integer or calling ctypes: its ``s`` bytes are copied from ``src`` (a byte
        view of the still-pinned ``out``, created before entering C) into the spare's
        pre-created memoryview by slice assignment (a C-level ``memcpy``), and the spare is
        published as the head of ``_held`` for redelivery.
        """
        rec = self._spare
        rec[2].value = 0  # Committed native pop <=> written != 0 (packet_bytes >= 1).
        rec[3] = None
        seq_ref = ctypes.byref(rec[0])
        written_ref = ctypes.byref(rec[2])
        try:
            st = int(
                state.lib.serval_stream_decoder_pop_recovered(
                    ptr, seq_ref, pin.ptr, pin.nbytes, written_ref
                )
            )
            if st == _STATUS_OK:
                return rec[0].value
        except BaseException:
            if rec[2]:  # ctypes truthiness: no int boxing on the recovery path.
                # C writes exactly packet_bytes (== s) whenever out_data != NULL.
                rec[5][_FULL_SLICE] = src
                self._spare = None
                self._held.append(rec)  # _held is empty: an allocation-free first append.
            raise
        if st != _STATUS_NEED_MORE:
            state.lib.check(st, operation)
        return None

    def pop_recovered_into(self, out: Any) -> Optional[int]:
        """Pop the next recovered packet into writable ``out``; return its ``seq`` or ``None``.

        Direct payload delivery with reusable recovery storage (no intermediate payload
        buffer allocation): while the wrapper holds no packets, the native FIFO entry is
        popped directly into ``out`` (small transient Python buffer-pinning wrappers are
        still created per call). Packets already held by the wrapper (left by an earlier
        failed or interrupted ``pop_recovered`` / ``drain_recovered``) are delivered first,
        in order, by copying. If ``out`` is shorter than the packet (including an empty
        ``bytearray()``), raises :class:`ServalInvalidSizeError` BEFORE consuming anything.
        If a Python exception interrupts a committed direct pop while the handle lock is
        held, the packet is copied back into the pre-reserved spare record (without
        allocating or boxing integers) and redelivered first by the next pop or drain call.
        As for every pop API, an asynchronous exception after the commit, while releasing
        the lock / buffer export or returning, cannot be covered.
        """
        op = "StreamDecoder.pop_recovered_into"
        state = _sdec_open(self, op)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = _sdec_ptr_locked(self, op)
                s = int(state.lib.serval_stream_decoder_packet_bytes(ptr))
                if pin.nbytes < s:
                    raise ServalInvalidSizeError(
                        f"out buffer has capacity {pin.nbytes}, need at least {s}",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                self._settle_inflight_locked()
                if not self._held:
                    spare = self._spare
                    if spare is None or len(spare[1]) != s:
                        # Pre-reserve (steady state: reuse) the spare record BEFORE the native
                        # pop, so re-queuing an interrupted direct pop never allocates.
                        self._spare = self._new_record(s, op)
                    src = pin.byte_view(s)  # Prepared before C: recovery copy allocates nothing.
                    try:
                        return self._pop_direct_locked(state, ptr, pin, src, s, op)
                    finally:
                        src.release()  # Ends before the pin's own export is released.
                rec = self._held[0]
                pkt = rec[3]
                n = len(pkt.data) if pkt is not None else int(rec[2].value)
                if n > pin.nbytes:  # Actual held length (may predate a config change).
                    raise ServalInvalidSizeError(
                        f"out buffer has capacity {pin.nbytes}, held packet needs {n}",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                if n > 0:
                    if pkt is not None:
                        ctypes.memmove(pin.ptr, pkt.data, n)
                    else:
                        ctypes.memmove(pin.ptr, ctypes.addressof(rec[4]), n)
                seq_val = pkt.seq if pkt is not None else int(rec[0].value)
                self._recycle_candidate = rec  # Recycled by the next call, after commit.
                self._held.popleft()  # COMMIT POINT: last mutation before returning.
                return seq_val

    def drain_recovered(self) -> list[RecoveredPacket]:
        """Pop and return all currently available recovered packets in causal order.

        Every natively popped packet occupies exactly one wrapper-owned queue position
        until the result list is returned, so an allocation failure or interrupt
        mid-drain never loses or duplicates packets: they are delivered (in order) by
        the next pop or drain call.
        """
        op = "StreamDecoder.drain_recovered"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            self._settle_inflight_locked()
            while self._pop_native_record_locked(state, ptr, op):
                pass
            for rec in self._held:
                self._materialize_locked(rec)
            result = [rec[3] for rec in self._held]
            if self._held:
                self._recycle_candidate = self._held[0]
            self._held.clear()  # COMMIT POINT: last mutation before returning.
            return result

    def _on_closed_locked(self) -> None:
        # Native handle destroyed: release wrapper-held, now-undeliverable payloads.
        held = getattr(self, "_held", None)
        if held is not None:
            held.clear()
        self._inflight = None
        self._spare = None
        self._recycle_candidate = None

    def has_source_packet(self, seq: int) -> bool:
        """Return ``True`` iff packet ``seq`` is currently present in retained history."""
        op = "StreamDecoder.has_source_packet"
        state = _sdec_open(self, op)
        seq_val = check_uint64(seq, "seq")
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            return bool(state.lib.serval_stream_decoder_has_source_packet(ptr, seq_val))

    def copy_source_packet(self, seq: int) -> bytes:
        """Copy retained source packet ``seq``; raises :class:`ServalNeedMorePacketsError` if absent."""
        op = "StreamDecoder.copy_source_packet"
        state = _sdec_open(self, op)
        seq_val = check_uint64(seq, "seq")
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            s = int(state.lib.serval_stream_decoder_packet_bytes(ptr))
            out = alloc_bytearray(s, op)
            c_written = ctypes.c_size_t(0)
            with BufferPinSet() as pins:
                pin = pins.add_writable(out, name="out")
                st = state.lib.serval_stream_decoder_copy_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes, ctypes.byref(c_written)
                )
                state.lib.check(st, op)
            n_written = int(c_written.value)
            if n_written > len(out):
                raise ServalInternalError(
                    f"{op}: native written length {n_written} exceeds buffer size {len(out)}",
                    status=Status.INTERNAL_ERROR,
                    operation=op,
                )
            if n_written == len(out):
                return bytes(out)
            with memoryview(out) as mv:
                return bytes(mv[:n_written])

    def copy_source_packet_into(self, seq: int, out: Any) -> int:
        """Copy retained source packet ``seq`` zero-copy into ``out``; return bytes written."""
        op = "StreamDecoder.copy_source_packet_into"
        state = _sdec_open(self, op)
        seq_val = check_uint64(seq, "seq")
        c_written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = _sdec_ptr_locked(self, op)
                st = state.lib.serval_stream_decoder_copy_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes, ctypes.byref(c_written)
                )
                state.lib.check(st, op)
        return int(c_written.value)

    @property
    def packet_bytes(self) -> int:
        op = "StreamDecoder.packet_bytes"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            return int(state.lib.serval_stream_decoder_packet_bytes(ptr))

    @property
    def repair_wire_bytes(self) -> int:
        op = "StreamDecoder.repair_wire_bytes"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            return int(state.lib.serval_stream_decoder_repair_wire_bytes(ptr))

    @property
    def window_size(self) -> int:
        op = "StreamDecoder.window_size"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            return int(state.lib.serval_stream_decoder_window_size(ptr))

    @property
    def active_equation_count(self) -> int:
        op = "StreamDecoder.active_equation_count"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            return int(state.lib.serval_stream_decoder_active_equation_count(ptr))

    @property
    def unresolved_erasure_count(self) -> int:
        op = "StreamDecoder.unresolved_erasure_count"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            return int(state.lib.serval_stream_decoder_unresolved_erasure_count(ptr))

    @property
    def stats(self) -> StreamDecoderStats:
        op = "StreamDecoder.stats"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            c_st = CStreamDecoderStats()
            st = state.lib.serval_stream_decoder_stats(ptr, ctypes.byref(c_st))
            state.lib.check(st, op)
            return StreamDecoderStats._from_c(c_st)

    @property
    def num_threads(self) -> int:
        op = "StreamDecoder.num_threads"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            return int(state.lib.serval_stream_decoder_num_threads(ptr))

    @property
    def verify_wire_consistency(self) -> bool:
        """Return ``True`` iff strict algebraic wire-consistency verification is enabled.

        Default is ``False`` on 168-export Wave C-4.5 libraries (trust transport: redundant
        all-known repairs, retained duplicate sources, duplicate active repairs, and
        newly-deg-0 / linearly-dependent overdetermined equations retire in ``O(1)``).
        On legacy 166-export libraries that always verify, returns ``True``.
        """
        op = "StreamDecoder.verify_wire_consistency"
        state = _sdec_state(self, op)
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            get_fn = getattr(
                state.lib, "serval_stream_decoder_get_verify_wire_consistency", None
            )
            set_fn = getattr(
                state.lib, "serval_stream_decoder_set_verify_wire_consistency", None
            )
            if get_fn is None and set_fn is None:
                return True  # Legacy 166-export libserval always verifies wire consistency.
            if get_fn is None or set_fn is None:
                raise ServalLibraryError(
                    "loaded libserval exports an incomplete verify_wire_consistency extension",
                    operation=op,
                )
            return bool(get_fn(ptr))

    @verify_wire_consistency.setter
    def verify_wire_consistency(self, enable: bool) -> None:
        self.set_verify_wire_consistency(enable)

    def set_verify_wire_consistency(self, enable: bool) -> None:
        """Toggle opt-in strict algebraic wire-consistency verification.

        Default is ``False`` (trust transport: matching authenticated transports such as
        AEAD/DTLS/QUIC, redundant all-known repairs, retained duplicate sources, duplicate
        active repairs, and overdetermined newly-deg-0 / linearly-dependent equations are
        dropped/retired in ``O(1)``). Set to ``True`` on unauthenticated links or
        diagnostics (prospective when toggled mid-stream; persists across :meth:`reset`).
        Odd-``S`` zero-padding, empty-window zero payload, and header/bounds checks remain
        always fail-closed. Raises :exc:`ServalUnsupportedError` on legacy 166-export
        libraries.
        """
        op = "StreamDecoder.set_verify_wire_consistency"
        state = _sdec_open(self, op)
        c_flag = 1 if check_bool(enable, "enable") else 0
        with state.lock:
            ptr = _sdec_ptr_locked(self, op)
            set_fn = getattr(
                state.lib, "serval_stream_decoder_set_verify_wire_consistency", None
            )
            get_fn = getattr(
                state.lib, "serval_stream_decoder_get_verify_wire_consistency", None
            )
            if set_fn is None and get_fn is None:
                raise ServalUnsupportedError(
                    "loaded libserval does not export serval_stream_decoder_set_verify_wire_consistency",
                    status=Status.UNSUPPORTED,
                    operation=op,
                )
            if set_fn is None or get_fn is None:
                raise ServalLibraryError(
                    "loaded libserval exports an incomplete verify_wire_consistency extension",
                    operation=op,
                )
            st = set_fn(ptr, c_flag)
            state.lib.check(st, op)


__all__ = [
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
