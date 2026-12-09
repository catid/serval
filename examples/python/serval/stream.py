# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC (StreamEncoder / StreamDecoder)."""

from __future__ import annotations

import ctypes
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from ._ffi import (
    SERVAL_STREAM_REPAIR_FLAG_GF32,
    SERVAL_STREAM_REPAIR_HEADER_BYTES,
    U8_PTR,
    UINT64_MAX,
    BufferPinSet,
    CStreamConfig,
    CStreamDecoderStats,
    CStreamRepairHeader,
    NativeHandle,
    StreamChunkSchedule,
    StreamParityField,
    alloc_bytearray,
    alloc_ctypes_array,
    check_size,
    check_uint16,
    check_uint32,
    check_uint64,
    get_library,
    reject_bare_buffer_as_sequence,
)
from .errors import (
    ServalCapacityExceededError,
    ServalInvalidArgumentError,
    ServalInvalidSizeError,
    ServalNeedMorePacketsError,
    Status,
)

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
    """32-byte wire header carried with every Mode 2 causal repair packet."""

    win_start: int
    win_end_exclusive: int
    repair_seq: int
    repair_coord: int
    flags: int = 0
    reserved: int = 0

    ENCODED_BYTES = SERVAL_STREAM_REPAIR_HEADER_BYTES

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

    def to_bytes(self) -> bytes:
        """Serialize this repair header into 32 portable little-endian bytes."""
        lib = get_library()
        c_hdr = self._to_c()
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

    def __init__(self, config: StreamConfig) -> None:
        self._begin_init()
        if not isinstance(config, StreamConfig):
            raise TypeError(f"config must be a StreamConfig (not {type(config).__name__})")
        c_cfg = _stream_cfg_to_c(config)
        lib = get_library()
        # True once a repair with repair_seq == UINT64_MAX was emitted (native exhaustion);
        # lets the emit preflight distinguish exhaustion without any allocation or probe.
        self._seq_exhausted = False
        self._create_handle(
            lib,
            lib.serval_stream_encoder_destroy,
            "StreamEncoder",
            "StreamEncoder.__init__",
            lambda out_ptr: lib.serval_stream_encoder_create(
                ctypes.byref(c_cfg), ctypes.byref(out_ptr)
            ),
        )

    def reset(self, config: Optional[StreamConfig] = None) -> None:
        """Transactionally reset the stream encoder.

        Passing ``config=None`` restarts the stream while preserving the existing
        configuration (including ``num_threads``).
        """
        self._ensure_open("StreamEncoder.reset")
        if config is not None and not isinstance(config, StreamConfig):
            raise TypeError(f"config must be StreamConfig or None (not {type(config).__name__})")
        c_cfg = _stream_cfg_to_c(config) if config is not None else None
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.reset")
            cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
            prev_exhausted = self._seq_exhausted
            self._seq_exhausted = False  # A (possibly interrupted) native reset restarts the sequence.
            st = state.lib.serval_stream_encoder_reset(ptr, cfg_arg)
            if st != int(Status.OK):
                self._seq_exhausted = prev_exhausted
                state.lib.check(st, "StreamEncoder.reset")

    def add_source_packet(self, seq: int, data: Any) -> None:
        """Push the next causal source packet ``seq`` (exact ``packet_bytes`` bytes)."""
        self._ensure_open("StreamEncoder.add_source_packet")
        seq_val = check_uint64(seq, "seq")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = self._require_ptr_locked("StreamEncoder.add_source_packet")
                st = state.lib.serval_stream_encoder_add_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes
                )
                state.lib.check(st, "StreamEncoder.add_source_packet")

    def advance_window(self, new_win_start: int) -> None:
        """Advance ``window_start`` early (e.g., on receiver ACK), retiring packets ``< new_win_start``."""
        self._ensure_open("StreamEncoder.advance_window")
        new_start = check_uint64(new_win_start, "new_win_start")
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.advance_window")
            st = state.lib.serval_stream_encoder_advance_window(ptr, new_start)
            state.lib.check(st, "StreamEncoder.advance_window")

    def _preflight_emit_locked(self, ptr: Any, count: int, operation: str) -> None:
        """Report native-precedence emit errors BEFORE allocating outputs (lock held).

        Allocation-free mirror of ``StreamEncoder::emit_repair_batch``: repair-sequence
        exhaustion or overflow (CAPACITY_EXCEEDED) beats an empty window
        (NEED_MORE_PACKETS). Exhaustion is known exactly from ``self._seq_exhausted``,
        set whenever a repair with ``repair_seq == UINT64_MAX`` is emitted.
        """
        state = self._state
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
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.emit_repair")
            wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
            self._preflight_emit_locked(ptr, 1, "StreamEncoder.emit_repair")
            out = alloc_bytearray(wire_len, "StreamEncoder.emit_repair")
            c_hdr = CStreamRepairHeader()
            with BufferPinSet() as pins:
                pin = pins.add_writable(out, name="out")
                st = state.lib.serval_stream_encoder_emit_repair(
                    ptr, pin.ptr, pin.nbytes, ctypes.byref(c_hdr)
                )
                state.lib.check(st, "StreamEncoder.emit_repair")
                self._note_emitted_locked(c_hdr)
            return RepairHeader._from_c(c_hdr), bytes(out)

    def emit_repair_into(self, out: Any) -> tuple[RepairHeader, int]:
        """Emit one causal repair zero-copy into writable buffer ``out``; return ``(header, bytes_written)``."""
        self._ensure_open("StreamEncoder.emit_repair_into")
        state = self._state
        c_hdr = CStreamRepairHeader()
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked("StreamEncoder.emit_repair_into")
                wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
                st = state.lib.serval_stream_encoder_emit_repair(
                    ptr, pin.ptr, pin.nbytes, ctypes.byref(c_hdr)
                )
                state.lib.check(st, "StreamEncoder.emit_repair_into")
                self._note_emitted_locked(c_hdr)
        return RepairHeader._from_c(c_hdr), wire_len

    def emit_repair_batch(self, count: int) -> list[tuple[RepairHeader, bytes]]:
        """Emit ``count`` consecutive causal repair packets covering the active window."""
        self._ensure_open("StreamEncoder.emit_repair_batch")
        cnt = check_uint32(count, "count")
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.emit_repair_batch")
            if cnt == 0:
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, 0, None, 0, 0, None
                )
                state.lib.check(st, "StreamEncoder.emit_repair_batch")
                return []
            self._preflight_emit_locked(ptr, cnt, "StreamEncoder.emit_repair_batch")
            wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
            slab = alloc_bytearray(cnt * wire_len, "StreamEncoder.emit_repair_batch")
            c_hdrs = alloc_ctypes_array(
                CStreamRepairHeader, cnt, "StreamEncoder.emit_repair_batch"
            )
            with BufferPinSet() as pins:
                pin = pins.add_writable(slab, name="slab")
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, cnt, pin.ptr, pin.nbytes, wire_len, c_hdrs
                )
                state.lib.check(st, "StreamEncoder.emit_repair_batch")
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
        self._ensure_open("StreamEncoder.emit_repair_batch_into")
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use emit_repair_batch_flat_into() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        cnt = check_uint32(len(out_tuple), "len(outputs)")
        state = self._state
        with BufferPinSet() as pins:
            for i, buf in enumerate(out_tuple):
                pins.add_writable(buf, name=f"outputs[{i}]")
            pins.check_disjoint()
            with state.lock:
                ptr = self._require_ptr_locked("StreamEncoder.emit_repair_batch_into")
                if cnt == 0:
                    st = state.lib.serval_stream_encoder_emit_repair_batch(
                        ptr, 0, None, None, None
                    )
                    state.lib.check(st, "StreamEncoder.emit_repair_batch_into")
                    return []
                c_hdrs = alloc_ctypes_array(
                    CStreamRepairHeader, cnt, "StreamEncoder.emit_repair_batch_into"
                )
                ptr_arr = alloc_ctypes_array(
                    U8_PTR,
                    cnt,
                    "StreamEncoder.emit_repair_batch_into",
                    (p.ptr for p in pins.pins),
                )
                cap_arr = alloc_ctypes_array(
                    ctypes.c_size_t,
                    cnt,
                    "StreamEncoder.emit_repair_batch_into",
                    (p.nbytes for p in pins.pins),
                )
                st = state.lib.serval_stream_encoder_emit_repair_batch(
                    ptr, cnt, ptr_arr, cap_arr, c_hdrs
                )
                state.lib.check(st, "StreamEncoder.emit_repair_batch_into")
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
        self._ensure_open(op)
        cnt = check_uint32(count, "count")
        state = self._state
        if cnt == 0:
            # Native returns OK for count == 0 before inspecting any other argument.
            with state.lock:
                ptr = self._require_ptr_locked(op)
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, 0, None, 0, 0, None
                )
                state.lib.check(st, op)
            return []
        stride = check_size(row_stride, "row_stride")
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked(op)
                wire_len = int(state.lib.serval_stream_encoder_repair_wire_bytes(ptr))
                eff_stride = wire_len if stride == 0 else stride
                if eff_stride < wire_len or (cnt - 1) * eff_stride + wire_len > pin.nbytes:
                    raise ServalInvalidSizeError(
                        f"destination buffer too small ({pin.nbytes} B) for {cnt} repairs "
                        f"with stride {eff_stride} B and wire length {wire_len} B",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                self._preflight_emit_locked(ptr, cnt, op)
                c_hdrs = alloc_ctypes_array(CStreamRepairHeader, cnt, op)
                st = state.lib.serval_stream_encoder_emit_repair_batch_contiguous(
                    ptr, cnt, pin.ptr, pin.nbytes, stride, c_hdrs
                )
                state.lib.check(st, op)
                self._note_emitted_locked(c_hdrs[cnt - 1])
            return [RepairHeader._from_c(c_hdrs[i]) for i in range(cnt)]

    @property
    def packet_bytes(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.packet_bytes")
            return int(self._state.lib.serval_stream_encoder_packet_bytes(ptr))

    @property
    def repair_wire_bytes(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.repair_wire_bytes")
            return int(self._state.lib.serval_stream_encoder_repair_wire_bytes(ptr))

    @property
    def window_size(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.window_size")
            return int(self._state.lib.serval_stream_encoder_window_size(ptr))

    @property
    def window_start(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.window_start")
            return int(self._state.lib.serval_stream_encoder_window_start(ptr))

    @property
    def window_end_exclusive(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.window_end_exclusive")
            return int(self._state.lib.serval_stream_encoder_window_end_exclusive(ptr))

    @property
    def active_window_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.active_window_count")
            return int(self._state.lib.serval_stream_encoder_active_window_count(ptr))

    @property
    def next_repair_seq(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.next_repair_seq")
            return int(self._state.lib.serval_stream_encoder_next_repair_seq(ptr))

    @property
    def num_threads(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamEncoder.num_threads")
            return int(self._state.lib.serval_stream_encoder_num_threads(ptr))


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

    def __init__(self, config: StreamConfig) -> None:
        self._begin_init()
        if not isinstance(config, StreamConfig):
            raise TypeError(f"config must be a StreamConfig (not {type(config).__name__})")
        c_cfg = _stream_cfg_to_c(config)
        lib = get_library()
        # Wrapper-owned delivery state (guarded by state.lock): natively popped packets
        # not yet handed to the caller (see _settle_inflight_locked / _held), the record
        # published before an in-flight native pop, and one reusable spare record.
        self._held: deque[list[Any]] = deque()
        self._inflight: Optional[list[Any]] = None
        self._spare: Optional[list[Any]] = None
        self._recycle_candidate: Optional[list[Any]] = None
        self._create_handle(
            lib,
            lib.serval_stream_decoder_destroy,
            "StreamDecoder",
            "StreamDecoder.__init__",
            lambda out_ptr: lib.serval_stream_decoder_create(
                ctypes.byref(c_cfg), None, None, ctypes.byref(out_ptr)
            ),
        )

    def reset(self, config: Optional[StreamConfig] = None) -> None:
        """Transactionally reset the stream decoder (``config=None`` preserves existing config)."""
        self._ensure_open("StreamDecoder.reset")
        if config is not None and not isinstance(config, StreamConfig):
            raise TypeError(f"config must be StreamConfig or None (not {type(config).__name__})")
        c_cfg = _stream_cfg_to_c(config) if config is not None else None
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.reset")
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
                state.lib.check(st, "StreamDecoder.reset")

    def add_source_packet(self, seq: int, data: Any) -> None:
        """Ingest a received systematic source packet ``seq`` (exact ``packet_bytes`` bytes)."""
        self._ensure_open("StreamDecoder.add_source_packet")
        seq_val = check_uint64(seq, "seq")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = self._require_ptr_locked("StreamDecoder.add_source_packet")
                st = state.lib.serval_stream_decoder_add_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes
                )
                state.lib.check(st, "StreamDecoder.add_source_packet")

    def add_repair_packet(self, header: RepairHeader, data: Any) -> None:
        """Ingest one received causal repair packet (exact ``repair_wire_bytes`` bytes)."""
        self._ensure_open("StreamDecoder.add_repair_packet")
        if not isinstance(header, RepairHeader):
            raise TypeError(f"header must be a RepairHeader (not {type(header).__name__})")
        c_hdr = header._to_c()
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = self._require_ptr_locked("StreamDecoder.add_repair_packet")
                st = state.lib.serval_stream_decoder_add_repair_packet(
                    ptr, ctypes.byref(c_hdr), pin.ptr, pin.nbytes
                )
                state.lib.check(st, "StreamDecoder.add_repair_packet")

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
        self._ensure_open("StreamDecoder.add_repair_batch")
        hdrs_tuple = tuple(headers)
        reject_bare_buffer_as_sequence(
            packets, "packets", "use add_repair_batch_flat() for a single contiguous buffer"
        )
        pkts_tuple = tuple(packets)
        if len(hdrs_tuple) != len(pkts_tuple):
            raise ServalInvalidArgumentError(
                f"headers length ({len(hdrs_tuple)}) != packets length ({len(pkts_tuple)})",
                status=Status.INVALID_ARGUMENT,
                operation="StreamDecoder.add_repair_batch",
            )
        cnt = check_uint32(len(hdrs_tuple), "len(headers)")
        c_hdrs_list: list[CStreamRepairHeader] = []
        for i, h in enumerate(hdrs_tuple):
            if not isinstance(h, RepairHeader):
                raise TypeError(f"headers[{i}] must be a RepairHeader (not {type(h).__name__})")
            c_hdrs_list.append(h._to_c())
        state = self._state
        with BufferPinSet() as pins:
            for i, pkt in enumerate(pkts_tuple):
                pins.add_readonly(pkt, name=f"packets[{i}]")
            with state.lock:
                ptr = self._require_ptr_locked("StreamDecoder.add_repair_batch")
                if cnt == 0:
                    st = state.lib.serval_stream_decoder_add_repair_batch(
                        ptr, None, None, None, 0
                    )
                    state.lib.check(st, "StreamDecoder.add_repair_batch")
                    return
                c_hdrs = alloc_ctypes_array(
                    CStreamRepairHeader, cnt, "StreamDecoder.add_repair_batch", c_hdrs_list
                )
                ptr_arr = alloc_ctypes_array(
                    U8_PTR,
                    cnt,
                    "StreamDecoder.add_repair_batch",
                    (p.ptr for p in pins.pins),
                )
                len_arr = alloc_ctypes_array(
                    ctypes.c_size_t,
                    cnt,
                    "StreamDecoder.add_repair_batch",
                    (p.nbytes for p in pins.pins),
                )
                st = state.lib.serval_stream_decoder_add_repair_batch(
                    ptr, c_hdrs, ptr_arr, len_arr, cnt
                )
                state.lib.check(st, "StreamDecoder.add_repair_batch")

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
        self._ensure_open("StreamDecoder.add_repair_batch_flat")
        hdrs_tuple = tuple(headers)
        cnt = check_uint32(len(hdrs_tuple), "len(headers)")
        stride = check_size(row_stride, "row_stride")
        c_hdrs_list: list[CStreamRepairHeader] = []
        for i, h in enumerate(hdrs_tuple):
            if not isinstance(h, RepairHeader):
                raise TypeError(f"headers[{i}] must be a RepairHeader (not {type(h).__name__})")
            c_hdrs_list.append(h._to_c())
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_readonly(repairs_flat, name="repairs_flat")
            with state.lock:
                ptr = self._require_ptr_locked("StreamDecoder.add_repair_batch_flat")
                if cnt == 0:
                    st = state.lib.serval_stream_decoder_add_repair_batch_contiguous(
                        ptr, None, None, 0, stride, 0
                    )
                    state.lib.check(st, "StreamDecoder.add_repair_batch_flat")
                    return
                c_hdrs = alloc_ctypes_array(
                    CStreamRepairHeader, cnt, "StreamDecoder.add_repair_batch_flat", c_hdrs_list
                )
                st = state.lib.serval_stream_decoder_add_repair_batch_contiguous(
                    ptr, c_hdrs, pin.ptr, pin.nbytes, stride, cnt
                )
                state.lib.check(st, "StreamDecoder.add_repair_batch_flat")

    @property
    def recovered_count(self) -> int:
        """Return current depth of the recovered-packet pull FIFO (upper bound).

        Matches C ABI ``serval_stream_decoder_recovered_count()`` plus any packets
        already popped natively but held by the wrapper for redelivery. Un-popped
        packets evicted past the retention ring are skipped when popping, so fewer
        packets than this count may actually be returned.
        """
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.recovered_count")
            held = len(self._held)
            rec = self._inflight
            if rec is not None and rec[2].value > 0 and not (self._held and self._held[-1] is rec):
                held += 1
            return int(self._state.lib.serval_stream_decoder_recovered_count(ptr)) + held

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
        return [ctypes.c_uint64(0), buf, ctypes.c_size_t(0), None, view]

    def _recycle_locked(self, rec: list[Any]) -> None:
        rec[3] = None
        if self._spare is None:
            self._spare = rec

    def _pop_native_record_locked(self, ptr: Any, operation: str) -> bool:
        """Pop ONE native FIFO entry into a wrapper-owned record appended to ``_held``."""
        state = self._state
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

    def _ensure_head_locked(self, ptr: Any, operation: str) -> bool:
        self._settle_inflight_locked()
        if self._held:
            return True
        return self._pop_native_record_locked(ptr, operation)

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
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked(op)
            if not self._ensure_head_locked(ptr, op):
                return None
            rec = self._held[0]
            pkt = self._materialize_locked(rec)
            self._recycle_candidate = rec  # Recycled by the next call, after commit.
            self._held.popleft()  # COMMIT POINT: last mutation before returning.
            return pkt

    def pop_recovered_into(self, out: Any) -> Optional[int]:
        """Pop the next recovered packet into writable ``out``; return its ``seq`` or ``None``.

        Allocation-free in steady state (the packet is popped into a reused wrapper
        buffer, then copied into ``out``), and lossless: the packet is consumed only after
        its bytes are copied and its sequence number exists. If ``out`` is shorter than the
        packet (including an empty ``bytearray()``), raises
        :class:`ServalInvalidSizeError` BEFORE consuming anything.
        """
        op = "StreamDecoder.pop_recovered_into"
        self._ensure_open(op)
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked(op)
                s = int(state.lib.serval_stream_decoder_packet_bytes(ptr))
                if pin.nbytes < s:
                    raise ServalInvalidSizeError(
                        f"out buffer has capacity {pin.nbytes}, need at least {s}",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                if not self._ensure_head_locked(ptr, op):
                    return None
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
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked(op)
            self._settle_inflight_locked()
            while self._pop_native_record_locked(ptr, op):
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
        self._held.clear()
        self._inflight = None
        self._spare = None
        self._recycle_candidate = None

    def has_source_packet(self, seq: int) -> bool:
        """Return ``True`` iff packet ``seq`` is currently present in retained history."""
        self._ensure_open("StreamDecoder.has_source_packet")
        seq_val = check_uint64(seq, "seq")
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.has_source_packet")
            return bool(self._state.lib.serval_stream_decoder_has_source_packet(ptr, seq_val))

    def copy_source_packet(self, seq: int) -> bytes:
        """Copy retained source packet ``seq``; raises :class:`ServalNeedMorePacketsError` if absent."""
        self._ensure_open("StreamDecoder.copy_source_packet")
        seq_val = check_uint64(seq, "seq")
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.copy_source_packet")
            s = int(state.lib.serval_stream_decoder_packet_bytes(ptr))
            out = alloc_bytearray(s, "StreamDecoder.copy_source_packet")
            c_written = ctypes.c_size_t(0)
            with BufferPinSet() as pins:
                pin = pins.add_writable(out, name="out")
                st = state.lib.serval_stream_decoder_copy_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes, ctypes.byref(c_written)
                )
                state.lib.check(st, "StreamDecoder.copy_source_packet")
            return bytes(out[: int(c_written.value)])

    def copy_source_packet_into(self, seq: int, out: Any) -> int:
        """Copy retained source packet ``seq`` zero-copy into ``out``; return bytes written."""
        self._ensure_open("StreamDecoder.copy_source_packet_into")
        seq_val = check_uint64(seq, "seq")
        state = self._state
        c_written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked("StreamDecoder.copy_source_packet_into")
                st = state.lib.serval_stream_decoder_copy_source_packet(
                    ptr, seq_val, pin.ptr, pin.nbytes, ctypes.byref(c_written)
                )
                state.lib.check(st, "StreamDecoder.copy_source_packet_into")
        return int(c_written.value)

    @property
    def packet_bytes(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.packet_bytes")
            return int(self._state.lib.serval_stream_decoder_packet_bytes(ptr))

    @property
    def repair_wire_bytes(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.repair_wire_bytes")
            return int(self._state.lib.serval_stream_decoder_repair_wire_bytes(ptr))

    @property
    def window_size(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.window_size")
            return int(self._state.lib.serval_stream_decoder_window_size(ptr))

    @property
    def active_equation_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.active_equation_count")
            return int(self._state.lib.serval_stream_decoder_active_equation_count(ptr))

    @property
    def unresolved_erasure_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.unresolved_erasure_count")
            return int(self._state.lib.serval_stream_decoder_unresolved_erasure_count(ptr))

    @property
    def stats(self) -> StreamDecoderStats:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.stats")
            c_st = CStreamDecoderStats()
            st = self._state.lib.serval_stream_decoder_stats(ptr, ctypes.byref(c_st))
            self._state.lib.check(st, "StreamDecoder.stats")
            return StreamDecoderStats._from_c(c_st)

    @property
    def num_threads(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("StreamDecoder.num_threads")
            return int(self._state.lib.serval_stream_decoder_num_threads(ptr))


__all__ = [
    "StreamConfig",
    "RepairHeader",
    "RecoveredPacket",
    "StreamDecoderStats",
    "StreamEncoder",
    "StreamDecoder",
    "stream_repair_wire_bytes",
]
