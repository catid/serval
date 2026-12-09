# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Mode 1: Horizon-Free Exact-MDS Block Fountain Codec (FountainEncoder / FountainDecoder)."""

from __future__ import annotations

import ctypes
import heapq
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from ._ffi import (
    SERVAL_FOUNTAIN_AUTO_THRESHOLD,
    SERVAL_FOUNTAIN_HEADER_BYTES,
    SERVAL_FOUNTAIN_INVALID_COORD,
    SIZE_MAX,
    U8_PTR,
    BufferPinSet,
    CFountainConfig,
    CFountainDecodeStats,
    CFountainPacketHeader,
    FountainDecodeRegime,
    NativeHandle,
    ServalLib,
    Tier,
    alloc_bytearray,
    alloc_ctypes_array,
    check_bool,
    check_size,
    check_uint32,
    get_library,
    reject_bare_buffer_as_sequence,
)
from .errors import (
    ServalCapacityExceededError,
    ServalClosedError,
    ServalDuplicatePacketError,
    ServalInvalidArgumentError,
    ServalInvalidSizeError,
    ServalNeedMorePacketsError,
    Status,
)

_STATUS_OK = int(Status.OK)

# ============================================================================
# Value Dataclasses (Python >= 3.9 compatible)
# ============================================================================


@dataclass(frozen=True)
class FountainConfig:
    """Configuration for Mode 1 :class:`FountainEncoder` and :class:`FountainDecoder`.

    ``num_threads`` is strictly local to each encoder or decoder handle
    (``0`` or ``1`` = single-threaded default with zero background threads;
    ``2..128`` = private per-handle worker pool). Wire packets are bit-identical
    regardless of thread count (``T_enc != T_dec`` is always supported).
    """

    direct_cauchy_max_erasures: int = SERVAL_FOUNTAIN_AUTO_THRESHOLD
    residual_fastpath_max_erasures: int = SERVAL_FOUNTAIN_AUTO_THRESHOLD
    dense_block_min_packets: int = 0
    sparse_direct_max_count: int = 32
    single_emit_cache_rows: int = 16
    num_threads: int = 1

    @classmethod
    def default(cls) -> FountainConfig:
        """Query the library's canonical default Mode 1 configuration."""
        lib = get_library()
        c_cfg = CFountainConfig()
        lib.serval_fountain_config_default(ctypes.byref(c_cfg))
        return cls._from_c(c_cfg)

    @classmethod
    def _from_c(cls, c_cfg: CFountainConfig) -> FountainConfig:
        return cls(
            direct_cauchy_max_erasures=int(c_cfg.direct_cauchy_max_erasures),
            residual_fastpath_max_erasures=int(c_cfg.residual_fastpath_max_erasures),
            dense_block_min_packets=int(c_cfg.dense_block_min_packets),
            sparse_direct_max_count=int(c_cfg.sparse_direct_max_count),
            single_emit_cache_rows=int(c_cfg.single_emit_cache_rows),
            num_threads=int(c_cfg.num_threads),
        )

    def to_c(self) -> CFountainConfig:
        c_cfg = CFountainConfig()
        c_cfg.direct_cauchy_max_erasures = check_uint32(
            self.direct_cauchy_max_erasures, "direct_cauchy_max_erasures"
        )
        c_cfg.residual_fastpath_max_erasures = check_uint32(
            self.residual_fastpath_max_erasures, "residual_fastpath_max_erasures"
        )
        c_cfg.dense_block_min_packets = check_uint32(
            self.dense_block_min_packets, "dense_block_min_packets"
        )
        c_cfg.sparse_direct_max_count = check_uint32(
            self.sparse_direct_max_count, "sparse_direct_max_count"
        )
        c_cfg.single_emit_cache_rows = check_uint32(
            self.single_emit_cache_rows, "single_emit_cache_rows"
        )
        c_cfg.num_threads = check_uint32(self.num_threads, "num_threads")
        return c_cfg


@dataclass(frozen=True)
class FountainDecodeStats:
    """Diagnostic statistics from the most recent Mode 1 decode."""

    regime: FountainDecodeRegime
    active_tier: Tier
    k: int
    domain_t: int
    lost_source_count: int
    repair_used_count: int
    dense_block_count: int
    sparse_repair_count: int
    max_coord: int

    @classmethod
    def _from_c(cls, st: CFountainDecodeStats) -> FountainDecodeStats:
        return cls(
            regime=FountainDecodeRegime(int(st.regime)),
            active_tier=Tier(int(st.active_tier)),
            k=int(st.k),
            domain_t=int(st.domain_t),
            lost_source_count=int(st.lost_source_count),
            repair_used_count=int(st.repair_used_count),
            dense_block_count=int(st.dense_block_count),
            sparse_repair_count=int(st.sparse_repair_count),
            max_coord=int(st.max_coord),
        )


@dataclass(frozen=True)
class FountainPacketHeader:
    """Optional compact 16-byte little-endian Mode 1 wire packet header."""

    block_id: int
    packet_id: int
    k: int
    payload_bytes: int

    ENCODED_BYTES = SERVAL_FOUNTAIN_HEADER_BYTES

    def _to_c(self) -> CFountainPacketHeader:
        hdr = CFountainPacketHeader()
        hdr.block_id = check_uint32(self.block_id, "block_id")
        hdr.packet_id = check_uint32(self.packet_id, "packet_id")
        hdr.k = check_uint32(self.k, "k")
        hdr.payload_bytes = check_uint32(self.payload_bytes, "payload_bytes")
        return hdr

    def to_bytes(self) -> bytes:
        """Serialize this header into 16 little-endian bytes."""
        lib = get_library()
        c_hdr = self._to_c()
        out = bytearray(SERVAL_FOUNTAIN_HEADER_BYTES)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_fountain_header_serialize(ctypes.byref(c_hdr), pin.ptr, pin.nbytes)
            lib.check(st, "FountainPacketHeader.to_bytes")
        return bytes(out)

    @classmethod
    def from_bytes(cls, data: Any) -> FountainPacketHeader:
        """Deserialize a 16-byte little-endian Mode 1 packet header."""
        lib = get_library()
        c_hdr = CFountainPacketHeader()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_fountain_header_deserialize(pin.ptr, pin.nbytes, ctypes.byref(c_hdr))
            lib.check(st, "FountainPacketHeader.from_bytes")
        return cls(
            block_id=int(c_hdr.block_id),
            packet_id=int(c_hdr.packet_id),
            k=int(c_hdr.k),
            payload_bytes=int(c_hdr.payload_bytes),
        )


# ============================================================================
# Module-Level Pure Mode 1 Helpers (C-Backed Single Source of Truth)
# ============================================================================


def fountain_domain_size(k: int) -> int:
    """Return dyadic FFT domain size ``T = next_pow2(k)``, or ``0`` if ``k`` is invalid."""
    k_val = check_uint32(k, "k")
    return int(get_library().serval_fountain_domain_size(k_val))


def fountain_max_repair_count(k: int) -> int:
    """Return exact count of valid 0-based repair indices (``2^32 - T``), or ``0`` if invalid."""
    k_val = check_uint32(k, "k")
    return int(get_library().serval_fountain_max_repair_count(k_val))


def fountain_is_source_packet(k: int, packet_id: int) -> bool:
    """Return ``True`` iff ``packet_id`` is a valid source packet ID in ``[0, k)``."""
    k_val = check_uint32(k, "k")
    pid = check_uint32(packet_id, "packet_id")
    return bool(get_library().serval_fountain_is_source_packet(k_val, pid))


def fountain_is_valid_packet_id(k: int, packet_id: int) -> bool:
    """Return ``True`` iff ``packet_id`` is a valid source or repair packet ID for block size ``k``."""
    k_val = check_uint32(k, "k")
    pid = check_uint32(packet_id, "packet_id")
    return bool(get_library().serval_fountain_is_valid_packet_id(k_val, pid))


def fountain_repair_packet_id(k: int, repair_idx: int) -> int:
    """Return wire ``packet_id = k + repair_idx`` for valid ``(k, repair_idx)``.

    Raises :class:`ServalInvalidArgumentError` if ``k`` or ``repair_idx`` is out of domain.
    """
    k_val = check_uint32(k, "k")
    r_idx = check_uint32(repair_idx, "repair_idx")
    pid = int(get_library().serval_fountain_repair_packet_id(k_val, r_idx))
    if pid == 0:
        raise ServalInvalidArgumentError(
            f"invalid fountain repair index (k={k_val}, repair_idx={r_idx})",
            status=Status.INVALID_ARGUMENT,
            operation="fountain_repair_packet_id",
        )
    return pid


def fountain_repair_coord(k: int, repair_idx: int) -> int:
    """Return field evaluation coordinate ``T + repair_idx`` for valid ``(k, repair_idx)``.

    Raises :class:`ServalInvalidArgumentError` if ``k`` or ``repair_idx`` is out of domain.
    """
    k_val = check_uint32(k, "k")
    r_idx = check_uint32(repair_idx, "repair_idx")
    coord = int(get_library().serval_fountain_repair_coord(k_val, r_idx))
    if coord == 0:
        raise ServalInvalidArgumentError(
            f"invalid fountain repair coordinate (k={k_val}, repair_idx={r_idx})",
            status=Status.INVALID_ARGUMENT,
            operation="fountain_repair_coord",
        )
    return coord


def fountain_packet_id_to_coord(k: int, packet_id: int) -> Optional[int]:
    """Return domain coordinate in ``[0, 2^32 - 1]``, or ``None`` if ``(k, packet_id)`` is invalid."""
    k_val = check_uint32(k, "k")
    pid = check_uint32(packet_id, "packet_id")
    coord = int(get_library().serval_fountain_packet_id_to_coord(k_val, pid))
    if coord >= SERVAL_FOUNTAIN_INVALID_COORD:
        return None
    return coord


def fountain_packet_tier(k: int, packet_id: int) -> Optional[Tier]:
    """Return the Artin-Schreier :class:`Tier` for ``(k, packet_id)``, or ``None`` if invalid."""
    k_val = check_uint32(k, "k")
    pid = check_uint32(packet_id, "packet_id")
    raw = int(get_library().serval_fountain_packet_tier(k_val, pid))
    if raw == int(Tier.INVALID):
        return None
    return Tier(raw)


def fountain_max_repair_wire_bytes(packet_bytes: int) -> int:
    """Return maximum repair wire size ``align_up(packet_bytes, 4)``, or ``0`` on invalid/overflow."""
    s = check_size(packet_bytes, "packet_bytes")
    return int(get_library().serval_fountain_max_repair_wire_bytes(s))


def fountain_packet_wire_bytes(packet_bytes: int, k: int, packet_id: int) -> int:
    """Return exact wire payload size for ``packet_id``, or ``0`` on invalid/overflow."""
    s = check_size(packet_bytes, "packet_bytes")
    k_val = check_uint32(k, "k")
    pid = check_uint32(packet_id, "packet_id")
    return int(get_library().serval_fountain_packet_wire_bytes(s, k_val, pid))


def fountain_repair_wire_bytes_for_index(packet_bytes: int, k: int, repair_idx: int) -> int:
    """Return exact wire payload size for 0-based ``repair_idx``, or ``0`` on invalid/overflow."""
    s = check_size(packet_bytes, "packet_bytes")
    k_val = check_uint32(k, "k")
    r_idx = check_uint32(repair_idx, "repair_idx")
    return int(get_library().serval_fountain_repair_wire_bytes_for_index(s, k_val, r_idx))


# ============================================================================
# Shared Config Builder Helper
# ============================================================================


def _private_cfg_copy(src: Any) -> CFountainConfig:
    """Copy a (possibly user-subclassed) ``CFountainConfig`` into a private base instance.

    The handle only ever caches base ``CFountainConfig`` objects, so dropping an old
    cached config under the handle lock can never run caller ``__del__`` code.
    """
    if not issubclass(type(src), CFountainConfig):  # type() ignores a spoofed __class__.
        raise TypeError("FountainConfig.to_c() must return a CFountainConfig")
    return CFountainConfig.from_buffer_copy(src)  # Copy checks the source buffer extent.


def _resolve_fountain_create_cfg(
    lib: ServalLib,
    config: Optional[FountainConfig],
    num_threads: Optional[int],
) -> tuple[Optional[CFountainConfig], CFountainConfig]:
    """Return ``(c_cfg_to_pass_or_None, effective_c_cfg)`` for create()."""
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    if config is None and num_threads is None:
        eff = CFountainConfig()
        lib.serval_fountain_config_default(ctypes.byref(eff))
        return None, eff
    if config is None:
        eff = CFountainConfig()
        lib.serval_fountain_config_default(ctypes.byref(eff))
        eff.num_threads = check_uint32(num_threads, "num_threads")
        return eff, eff
    eff = _private_cfg_copy(config.to_c())
    if num_threads is not None:
        eff.num_threads = check_uint32(num_threads, "num_threads")
    return eff, eff


def _prepare_fountain_reset_override(
    config: Optional[FountainConfig],
    num_threads: Optional[int],
) -> tuple[Optional[CFountainConfig], Optional[int]]:
    """Convert caller-supplied reset overrides BEFORE acquiring the handle lock.

    Runs any user code (``FountainConfig.to_c()`` overrides, ``int.__index__``)
    outside the non-reentrant handle lock so subclasses may safely read handle
    properties without deadlocking.
    """
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_override = _private_cfg_copy(config.to_c()) if config is not None else None
    threads = check_uint32(num_threads, "num_threads") if num_threads is not None else None
    return c_override, threads


def _merge_fountain_reset_cfg_locked(
    current_cfg: Optional[CFountainConfig],
    c_override: Optional[CFountainConfig],
    threads: Optional[int],
    operation: str = "reset",
) -> tuple[Optional[CFountainConfig], Optional[CFountainConfig]]:
    """Merge pre-converted overrides with the current config (no user code; lock held).

    Returns ``(c_cfg_to_pass_or_None, next_effective_c_cfg)``.
    """
    if c_override is None and threads is None:
        # Pass NULL to preserve handle's existing config & num_threads in C.
        return None, current_cfg
    if c_override is None and current_cfg is None:
        raise ServalInvalidArgumentError(
            "the handle's cached configuration is unknown after an interrupted reset; "
            "pass a full config= together with num_threads",
            status=Status.INVALID_ARGUMENT,
            operation=operation,
        )
    eff = CFountainConfig()
    src = c_override if c_override is not None else current_cfg
    ctypes.memmove(ctypes.byref(eff), ctypes.byref(src), ctypes.sizeof(CFountainConfig))
    if threads is not None:
        eff.num_threads = threads
    return eff, eff


# ============================================================================
# Mode 1: FountainEncoder
# ============================================================================


class FountainEncoder(NativeHandle):
    """Horizon-free exact-MDS Mode 1 block fountain encoder.

    Supports context-manager cleanup (``with FountainEncoder(...) as enc:``),
    explicit idempotent ``close()``, streaming online ingestion
    (``add_source_packet`` + ``finalize_source``), bulk encoding
    (``encode_block`` / ``encode_block_flat``), and zero-shuffle Tier 1/2/3
    repair emission across the full ``2^32`` coordinate horizon.

    Thread safety:
      - Operations on the same handle are serialized by an internal lock so
        concurrent calls or ``close()`` from multiple Python threads never race.
      - Caller-controlled buffer exports are acquired and released outside the
        handle lock so Python 3.12+ ``__buffer__`` hooks can safely read handle
        properties without deadlocking.
      - Distinct handles execute in parallel with the GIL released.
      - Setting ``num_threads > 1`` uses an internal per-handle native worker
        pool independent of any decoder's ``num_threads``.
    """

    def __init__(
        self,
        k: int,
        packet_bytes: int,
        *,
        config: Optional[FountainConfig] = None,
        num_threads: Optional[int] = None,
    ) -> None:
        self._begin_init()
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        lib = get_library()
        pass_cfg, eff_cfg = _resolve_fountain_create_cfg(lib, config, num_threads)
        cfg_arg = ctypes.byref(pass_cfg) if pass_cfg is not None else None
        self._cfg: Optional[CFountainConfig] = eff_cfg
        self._create_handle(
            lib,
            lib.serval_fountain_encoder_destroy,
            "FountainEncoder",
            "FountainEncoder.__init__",
            lambda out_ptr: lib.serval_fountain_encoder_create(
                k_val, s_val, cfg_arg, ctypes.byref(out_ptr)
            ),
        )

    def reset(
        self,
        k: int,
        packet_bytes: int,
        *,
        config: Optional[FountainConfig] = None,
        num_threads: Optional[int] = None,
    ) -> None:
        """Transactionally reset the encoder for a new block ``(k, packet_bytes)``.

        When ``config`` and ``num_threads`` are omitted (``None``), the encoder's
        existing configuration (including ``num_threads``) is preserved without
        respawning its worker pool. On error, prior encoder state stays intact.
        """
        self._ensure_open("FountainEncoder.reset")
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        c_override, threads = _prepare_fountain_reset_override(config, num_threads)
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.reset")
            pass_cfg, next_cfg = _merge_fountain_reset_cfg_locked(
                self._cfg, c_override, threads, "FountainEncoder.reset"
            )
            cfg_arg = ctypes.byref(pass_cfg) if pass_cfg is not None else None
            prev_cfg = self._cfg
            if pass_cfg is not None:
                # Config-changing call: mark the cache uncertain across the native call so an
                # interrupt on return can never leave stale fields for a later partial merge.
                self._cfg = None
            st = state.lib.serval_fountain_encoder_reset(ptr, k_val, s_val, cfg_arg)
            if st != _STATUS_OK:
                self._cfg = prev_cfg  # Known rejection: C kept its prior configuration.
                state.lib.check(st, "FountainEncoder.reset")
            self._cfg = next_cfg

    def add_source_packet(self, source_idx: int, data: Any) -> None:
        """Ingest one streaming source packet ``source_idx`` in ``[0, source_count)`` (exact ``S`` bytes)."""
        self._ensure_open("FountainEncoder.add_source_packet")
        idx = check_uint32(source_idx, "source_idx")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = self._require_ptr_locked("FountainEncoder.add_source_packet")
                st = state.lib.serval_fountain_encoder_add_source_packet(
                    ptr, idx, pin.ptr, pin.nbytes
                )
                state.lib.check(st, "FountainEncoder.add_source_packet")

    def finalize_source(self) -> None:
        """Complete streaming source encoding after all ``K`` source packets are added."""
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.finalize_source")
            st = state.lib.serval_fountain_encoder_finalize_source(ptr)
            state.lib.check(st, "FountainEncoder.finalize_source")

    def encode_block(self, packets: Iterable[Any]) -> None:
        """Bulk-encode an iterable of ``K`` source packet buffers (each ``>= packet_bytes``)."""
        self._ensure_open("FountainEncoder.encode_block")
        reject_bare_buffer_as_sequence(
            packets, "packets", "use encode_block_flat() for a single contiguous buffer"
        )
        pkt_tuple = tuple(packets)
        state = self._state
        op = "FountainEncoder.encode_block"
        # Report a wrong packet count BEFORE exporting any item's buffer (rechecked below).
        with state.lock:
            ptr = self._require_ptr_locked(op)
            k_pre = int(state.lib.serval_fountain_encoder_source_count(ptr))
        if len(pkt_tuple) != k_pre:
            raise ServalInvalidSizeError(
                f"expected {k_pre} source packets, got {len(pkt_tuple)}",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        with BufferPinSet() as pins:
            for i, pkt in enumerate(pkt_tuple):
                pins.add_readonly(pkt, name=f"packets[{i}]")
            with state.lock:
                ptr = self._require_ptr_locked("FountainEncoder.encode_block")
                k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                if len(pkt_tuple) != k:
                    raise ServalInvalidSizeError(
                        f"expected {k} source packets, got {len(pkt_tuple)}",
                        status=Status.INVALID_SIZE,
                        operation="FountainEncoder.encode_block",
                    )
                for i, pin in enumerate(pins.pins):
                    if pin.nbytes < s:
                        raise ServalInvalidSizeError(
                            f"packets[{i}] has length {pin.nbytes}, need at least {s}",
                            status=Status.INVALID_SIZE,
                            operation="FountainEncoder.encode_block",
                        )
                ptr_arr = alloc_ctypes_array(
                    U8_PTR, k, "FountainEncoder.encode_block", (p.ptr for p in pins.pins)
                )
                st = state.lib.serval_fountain_encoder_encode_block(ptr, ptr_arr, k)
                state.lib.check(st, "FountainEncoder.encode_block")

    def encode_block_flat(self, data: Any, *, row_stride: int = 0) -> None:
        """Bulk-encode ``K`` source packets stored contiguously (zero pointer-table overhead)."""
        self._ensure_open("FountainEncoder.encode_block_flat")
        stride = check_size(row_stride, "row_stride")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = self._require_ptr_locked("FountainEncoder.encode_block_flat")
                st = state.lib.serval_fountain_encoder_encode_block_contiguous(
                    ptr, pin.ptr, pin.nbytes, stride
                )
                state.lib.check(st, "FountainEncoder.encode_block_flat")

    def emit_repair(self, repair_idx: int) -> bytes:
        """Emit one repair packet for 0-based ``repair_idx`` and return its exact wire bytes."""
        self._ensure_open("FountainEncoder.emit_repair")
        r_idx = check_uint32(repair_idx, "repair_idx")
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.emit_repair")
            if not state.lib.serval_fountain_encoder_finalized(ptr):
                raise ServalInvalidArgumentError(
                    "encoder must be finalized before emitting repairs",
                    status=Status.INVALID_ARGUMENT,
                    operation="FountainEncoder.emit_repair",
                )
            k = int(state.lib.serval_fountain_encoder_source_count(ptr))
            s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
            wire_len = int(state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, r_idx))
            if wire_len == 0:
                raise ServalCapacityExceededError(
                    f"repair_idx {r_idx} exceeds maximum repair count for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation="FountainEncoder.emit_repair",
                )
            written = ctypes.c_size_t(0)
            out = alloc_bytearray(wire_len, "FountainEncoder.emit_repair")
            with BufferPinSet() as pins:
                pin = pins.add_writable(out, name="out")
                st = state.lib.serval_fountain_encoder_emit_repair(
                    ptr, r_idx, pin.ptr, pin.nbytes, ctypes.byref(written)
                )
                state.lib.check(st, "FountainEncoder.emit_repair")
            return bytes(out[: int(written.value)])

    def emit_repair_into(self, repair_idx: int, out: Any) -> int:
        """Emit one repair packet zero-copy into writable buffer ``out``; return bytes written."""
        self._ensure_open("FountainEncoder.emit_repair_into")
        r_idx = check_uint32(repair_idx, "repair_idx")
        state = self._state
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked("FountainEncoder.emit_repair_into")
                st = state.lib.serval_fountain_encoder_emit_repair(
                    ptr, r_idx, pin.ptr, pin.nbytes, ctypes.byref(written)
                )
                state.lib.check(st, "FountainEncoder.emit_repair_into")
        return int(written.value)

    def emit_repair_batch(self, start_repair_idx: int, count: int) -> list[bytes]:
        """Emit ``count`` consecutive repairs starting at ``start_repair_idx``.

        Each returned ``bytes`` object is trimmed to its exact wire length
        (``S`` bytes in Tier 1, ``align_up(S, 4)`` bytes in Tier 2 / Tier 3).
        """
        self._ensure_open("FountainEncoder.emit_repair_batch")
        start = check_uint32(start_repair_idx, "start_repair_idx")
        cnt = check_uint32(count, "count")
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.emit_repair_batch")
            if cnt == 0:
                st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                    ptr, start, 0, None, 0, 0, None
                )
                state.lib.check(st, "FountainEncoder.emit_repair_batch")
                return []
            if not state.lib.serval_fountain_encoder_finalized(ptr):
                raise ServalInvalidArgumentError(
                    "encoder must be finalized before emitting repairs",
                    status=Status.INVALID_ARGUMENT,
                    operation="FountainEncoder.emit_repair_batch",
                )
            k = int(state.lib.serval_fountain_encoder_source_count(ptr))
            s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
            max_rep = int(state.lib.serval_fountain_max_repair_count(k))
            if start >= max_rep or cnt > max_rep - start:
                raise ServalCapacityExceededError(
                    f"repair batch [{start}, {start + cnt}) exceeds max_repair_count ({max_rep}) for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation="FountainEncoder.emit_repair_batch",
                )
            stride = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
            slab = alloc_bytearray(cnt * stride, "FountainEncoder.emit_repair_batch")
            written_arr = alloc_ctypes_array(
                ctypes.c_size_t, cnt, "FountainEncoder.emit_repair_batch"
            )
            with BufferPinSet() as pins:
                pin = pins.add_writable(slab, name="slab")
                st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                    ptr, start, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, "FountainEncoder.emit_repair_batch")
            mv = memoryview(slab)
            try:
                return [
                    bytes(mv[i * stride : i * stride + int(written_arr[i])]) for i in range(cnt)
                ]
            finally:
                mv.release()

    def emit_repair_batch_into(self, start_repair_idx: int, outputs: Iterable[Any]) -> list[int]:
        """Emit consecutive repairs zero-copy into ``outputs``; return exact byte lengths written."""
        self._ensure_open("FountainEncoder.emit_repair_batch_into")
        start = check_uint32(start_repair_idx, "start_repair_idx")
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
                ptr = self._require_ptr_locked("FountainEncoder.emit_repair_batch_into")
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_batch(
                        ptr, start, 0, None, None, None
                    )
                    state.lib.check(st, "FountainEncoder.emit_repair_batch_into")
                    return []
                written_arr = alloc_ctypes_array(
                    ctypes.c_size_t, cnt, "FountainEncoder.emit_repair_batch_into"
                )
                ptr_arr = alloc_ctypes_array(
                    U8_PTR,
                    cnt,
                    "FountainEncoder.emit_repair_batch_into",
                    (p.ptr for p in pins.pins),
                )
                cap_arr = alloc_ctypes_array(
                    ctypes.c_size_t,
                    cnt,
                    "FountainEncoder.emit_repair_batch_into",
                    (p.nbytes for p in pins.pins),
                )
                st = state.lib.serval_fountain_encoder_emit_repair_batch(
                    ptr, start, cnt, ptr_arr, cap_arr, written_arr
                )
                state.lib.check(st, "FountainEncoder.emit_repair_batch_into")
            return [int(written_arr[i]) for i in range(cnt)]

    def emit_repair_batch_flat_into(
        self,
        start_repair_idx: int,
        count: int,
        out: Any,
        *,
        row_stride: int = 0,
    ) -> list[int]:
        """Emit ``count`` consecutive repairs zero-copy into one contiguous buffer ``out``."""
        self._ensure_open("FountainEncoder.emit_repair_batch_flat_into")
        start = check_uint32(start_repair_idx, "start_repair_idx")
        cnt = check_uint32(count, "count")
        stride = check_size(row_stride, "row_stride")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked("FountainEncoder.emit_repair_batch_flat_into")
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                        ptr, start, 0, None, 0, stride, None
                    )
                    state.lib.check(st, "FountainEncoder.emit_repair_batch_flat_into")
                    return []
                if not state.lib.serval_fountain_encoder_finalized(ptr):
                    raise ServalInvalidArgumentError(
                        "encoder must be finalized before emitting repairs",
                        status=Status.INVALID_ARGUMENT,
                        operation="FountainEncoder.emit_repair_batch_flat_into",
                    )
                k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                max_rep = int(state.lib.serval_fountain_max_repair_count(k))
                if start >= max_rep or cnt > max_rep - start:
                    raise ServalCapacityExceededError(
                        f"repair batch [{start}, {start + cnt}) exceeds max_repair_count ({max_rep}) for k={k}",
                        status=Status.CAPACITY_EXCEEDED,
                        operation="FountainEncoder.emit_repair_batch_flat_into",
                    )
                max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
                eff_stride = max_wire if stride == 0 else stride
                last_wire = int(
                    state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, start + cnt - 1)
                )
                if eff_stride < last_wire or (cnt - 1) * eff_stride + last_wire > pin.nbytes:
                    raise ServalInvalidSizeError(
                        f"destination buffer too small ({pin.nbytes} B) for {cnt} repairs "
                        f"with stride {eff_stride} B and final wire length {last_wire} B",
                        status=Status.INVALID_SIZE,
                        operation="FountainEncoder.emit_repair_batch_flat_into",
                    )
                written_arr = alloc_ctypes_array(
                    ctypes.c_size_t, cnt, "FountainEncoder.emit_repair_batch_flat_into"
                )
                st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                    ptr, start, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, "FountainEncoder.emit_repair_batch_flat_into")
            return [int(written_arr[i]) for i in range(cnt)]

    def emit_repair_set(self, repair_indices: Iterable[int]) -> list[bytes]:
        """Emit repairs for an arbitrary sequence of 0-based ``repair_indices`` (sparse/cross-tier OK)."""
        self._ensure_open("FountainEncoder.emit_repair_set")
        idx_tuple = tuple(check_uint32(x, "repair_indices[i]") for x in repair_indices)
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.emit_repair_set")
            if cnt == 0:
                st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                    ptr, None, 0, None, 0, 0, None
                )
                state.lib.check(st, "FountainEncoder.emit_repair_set")
                return []
            if not state.lib.serval_fountain_encoder_finalized(ptr):
                raise ServalInvalidArgumentError(
                    "encoder must be finalized before emitting repairs",
                    status=Status.INVALID_ARGUMENT,
                    operation="FountainEncoder.emit_repair_set",
                )
            k = int(state.lib.serval_fountain_encoder_source_count(ptr))
            s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
            max_rep = int(state.lib.serval_fountain_max_repair_count(k))
            if any(x >= max_rep for x in idx_tuple):
                raise ServalCapacityExceededError(
                    f"repair index exceeds max_repair_count ({max_rep}) for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation="FountainEncoder.emit_repair_set",
                )
            idx_arr = alloc_ctypes_array(
                ctypes.c_uint32, cnt, "FountainEncoder.emit_repair_set", idx_tuple
            )
            stride = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
            slab = alloc_bytearray(cnt * stride, "FountainEncoder.emit_repair_set")
            written_arr = alloc_ctypes_array(
                ctypes.c_size_t, cnt, "FountainEncoder.emit_repair_set"
            )
            with BufferPinSet() as pins:
                pin = pins.add_writable(slab, name="slab")
                st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                    ptr, idx_arr, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, "FountainEncoder.emit_repair_set")
            mv = memoryview(slab)
            try:
                return [
                    bytes(mv[i * stride : i * stride + int(written_arr[i])]) for i in range(cnt)
                ]
            finally:
                mv.release()

    def emit_repair_set_into(
        self, repair_indices: Iterable[int], outputs: Iterable[Any]
    ) -> list[int]:
        """Emit an arbitrary set of repairs zero-copy into ``outputs``; return byte lengths written."""
        self._ensure_open("FountainEncoder.emit_repair_set_into")
        idx_tuple = tuple(check_uint32(x, "repair_indices[i]") for x in repair_indices)
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use emit_repair_set_flat_into() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        if len(idx_tuple) != len(out_tuple):
            raise ServalInvalidArgumentError(
                f"repair_indices length ({len(idx_tuple)}) != outputs length ({len(out_tuple)})",
                status=Status.INVALID_ARGUMENT,
                operation="FountainEncoder.emit_repair_set_into",
            )
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        state = self._state
        with BufferPinSet() as pins:
            for i, buf in enumerate(out_tuple):
                pins.add_writable(buf, name=f"outputs[{i}]")
            pins.check_disjoint()
            with state.lock:
                ptr = self._require_ptr_locked("FountainEncoder.emit_repair_set_into")
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_set(
                        ptr, None, 0, None, None, None
                    )
                    state.lib.check(st, "FountainEncoder.emit_repair_set_into")
                    return []
                idx_arr = alloc_ctypes_array(
                    ctypes.c_uint32, cnt, "FountainEncoder.emit_repair_set_into", idx_tuple
                )
                written_arr = alloc_ctypes_array(
                    ctypes.c_size_t, cnt, "FountainEncoder.emit_repair_set_into"
                )
                ptr_arr = alloc_ctypes_array(
                    U8_PTR,
                    cnt,
                    "FountainEncoder.emit_repair_set_into",
                    (p.ptr for p in pins.pins),
                )
                cap_arr = alloc_ctypes_array(
                    ctypes.c_size_t,
                    cnt,
                    "FountainEncoder.emit_repair_set_into",
                    (p.nbytes for p in pins.pins),
                )
                st = state.lib.serval_fountain_encoder_emit_repair_set(
                    ptr, idx_arr, cnt, ptr_arr, cap_arr, written_arr
                )
                state.lib.check(st, "FountainEncoder.emit_repair_set_into")
            return [int(written_arr[i]) for i in range(cnt)]

    def emit_repair_set_flat_into(
        self,
        repair_indices: Iterable[int],
        out: Any,
        *,
        row_stride: int = 0,
    ) -> list[int]:
        """Emit an arbitrary set of repairs zero-copy into one contiguous buffer ``out``."""
        self._ensure_open("FountainEncoder.emit_repair_set_flat_into")
        idx_tuple = tuple(check_uint32(x, "repair_indices[i]") for x in repair_indices)
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        stride = check_size(row_stride, "row_stride")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked("FountainEncoder.emit_repair_set_flat_into")
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                        ptr, None, 0, None, 0, stride, None
                    )
                    state.lib.check(st, "FountainEncoder.emit_repair_set_flat_into")
                    return []
                if not state.lib.serval_fountain_encoder_finalized(ptr):
                    raise ServalInvalidArgumentError(
                        "encoder must be finalized before emitting repairs",
                        status=Status.INVALID_ARGUMENT,
                        operation="FountainEncoder.emit_repair_set_flat_into",
                    )
                k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                max_rep = int(state.lib.serval_fountain_max_repair_count(k))
                max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
                eff_stride = max_wire if stride == 0 else stride
                max_req_wire = 0
                last_wire = 0
                for r_idx in idx_tuple:
                    if r_idx >= max_rep:
                        raise ServalCapacityExceededError(
                            f"repair index {r_idx} exceeds max_repair_count ({max_rep}) for k={k}",
                            status=Status.CAPACITY_EXCEEDED,
                            operation="FountainEncoder.emit_repair_set_flat_into",
                        )
                    w = int(state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, r_idx))
                    if w > max_req_wire:
                        max_req_wire = w
                    last_wire = w
                if eff_stride < max_req_wire or (cnt - 1) * eff_stride + last_wire > pin.nbytes:
                    raise ServalInvalidSizeError(
                        f"destination buffer too small ({pin.nbytes} B) for {cnt} repairs "
                        f"with stride {eff_stride} B (min row={max_req_wire} B, last={last_wire} B)",
                        status=Status.INVALID_SIZE,
                        operation="FountainEncoder.emit_repair_set_flat_into",
                    )
                idx_arr = alloc_ctypes_array(
                    ctypes.c_uint32, cnt, "FountainEncoder.emit_repair_set_flat_into", idx_tuple
                )
                written_arr = alloc_ctypes_array(
                    ctypes.c_size_t, cnt, "FountainEncoder.emit_repair_set_flat_into"
                )
                st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                    ptr, idx_arr, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, "FountainEncoder.emit_repair_set_flat_into")
            return [int(written_arr[i]) for i in range(cnt)]

    @property
    def finalized(self) -> bool:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.finalized")
            return bool(self._state.lib.serval_fountain_encoder_finalized(ptr))

    @property
    def source_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.source_count")
            return int(self._state.lib.serval_fountain_encoder_source_count(ptr))

    @property
    def domain_size(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.domain_size")
            return int(self._state.lib.serval_fountain_encoder_domain_size(ptr))

    @property
    def packet_bytes(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.packet_bytes")
            return int(self._state.lib.serval_fountain_encoder_packet_bytes(ptr))

    @property
    def added_source_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.added_source_count")
            return int(self._state.lib.serval_fountain_encoder_added_source_count(ptr))

    @property
    def base_tier(self) -> Tier:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.base_tier")
            return Tier(int(self._state.lib.serval_fountain_encoder_base_tier(ptr)))

    @property
    def active_tier(self) -> Tier:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.active_tier")
            return Tier(int(self._state.lib.serval_fountain_encoder_active_tier(ptr)))

    @property
    def emitted_repairs(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.emitted_repairs")
            return int(self._state.lib.serval_fountain_encoder_emitted_repairs(ptr))

    @property
    def num_threads(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainEncoder.num_threads")
            return int(self._state.lib.serval_fountain_encoder_num_threads(ptr))


# ============================================================================
# Mode 1: FountainDecoder
# ============================================================================


class FountainDecoder(NativeHandle):
    """Horizon-free exact-MDS Mode 1 block fountain decoder.

    Reconstructs all ``K`` source packets bit-for-bit from ANY ``K`` distinct
    valid packets (systematic or repair across Tier 1 / Tier 2 / Tier 3 out to
    coordinate ``2^32 - 1``) with 0.000% reception overhead.
    """

    def __init__(
        self,
        k: int,
        packet_bytes: int,
        *,
        config: Optional[FountainConfig] = None,
        num_threads: Optional[int] = None,
    ) -> None:
        self._begin_init()
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        lib = get_library()
        pass_cfg, eff_cfg = _resolve_fountain_create_cfg(lib, config, num_threads)
        cfg_arg = ctypes.byref(pass_cfg) if pass_cfg is not None else None
        self._cfg: Optional[CFountainConfig] = eff_cfg
        self._create_handle(
            lib,
            lib.serval_fountain_decoder_destroy,
            "FountainDecoder",
            "FountainDecoder.__init__",
            lambda out_ptr: lib.serval_fountain_decoder_create(
                k_val, s_val, cfg_arg, ctypes.byref(out_ptr)
            ),
        )

    def _clear_block_locked(self, ptr: Any) -> None:
        """Clear block state while ``state.lock`` is HELD, preserving config & ``num_threads``.

        Uses C's documented one-shot clean path: a zero-packet
        ``serval_fountain_decoder_decode_block`` resets the decoder to an empty
        initialized state in place (no reallocation) and reports
        ``NEED_MORE_PACKETS``. Any other status is surfaced with its actual code.
        """
        lib = self._state.lib
        clr_st = int(lib.serval_fountain_decoder_decode_block(ptr, None, None, None, 0, None, 0))
        if clr_st != int(Status.NEED_MORE_PACKETS):
            lib.check(clr_st, "FountainDecoder.clear_block")

    def _clear_block_if_open(self) -> None:
        """Acquire the lock and clear block state iff this decoder is still open."""
        state = self._state
        with state.lock:
            ptr = state.ptr
            if ptr is None:
                return
            self._clear_block_locked(ptr)

    def reset(
        self,
        k: int,
        packet_bytes: int,
        *,
        config: Optional[FountainConfig] = None,
        num_threads: Optional[int] = None,
    ) -> None:
        """Transactionally reset the decoder for a new block ``(k, packet_bytes)``.

        When ``config`` and ``num_threads`` are omitted (``None``), the decoder's
        existing configuration (including ``num_threads``) is preserved.
        """
        self._ensure_open("FountainDecoder.reset")
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        c_override, threads = _prepare_fountain_reset_override(config, num_threads)
        state = self._state
        with state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.reset")
            pass_cfg, next_cfg = _merge_fountain_reset_cfg_locked(
                self._cfg, c_override, threads, "FountainDecoder.reset"
            )
            cfg_arg = ctypes.byref(pass_cfg) if pass_cfg is not None else None
            prev_cfg = self._cfg
            if pass_cfg is not None:
                # Config-changing call: mark the cache uncertain across the native call so an
                # interrupt on return can never leave stale fields for a later partial merge.
                self._cfg = None
            st = state.lib.serval_fountain_decoder_reset(ptr, k_val, s_val, cfg_arg)
            if st != _STATUS_OK:
                self._cfg = prev_cfg  # Known rejection: C kept its prior configuration.
                state.lib.check(st, "FountainDecoder.reset")
            self._cfg = next_cfg

    def add_packet(
        self,
        packet_id: int,
        data: Any,
        *,
        allow_duplicate: bool = False,
    ) -> bool:
        """Ingest one received source or repair packet.

        Accepts exact ``S`` or padded ``align_up(S, 4)`` bytes for source packets
        and Tier-8 repairs, and exact ``align_up(S, 4)`` bytes for Tier-16 / Tier-32
        repairs (matching the native C/C++ contract).

        When ``allow_duplicate=False`` (default), a retained duplicate packet ID
        raises :class:`ServalDuplicatePacketError`. When ``allow_duplicate=True``,
        returns ``False`` on a retained duplicate and ``True`` when accepted (not
        a retained duplicate — including surplus repairs accepted as ``OK`` after
        the decoder already holds ``K`` packets).
        """
        self._ensure_open("FountainDecoder.add_packet")
        pid = check_uint32(packet_id, "packet_id")
        allow_dup = check_bool(allow_duplicate, "allow_duplicate")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.lock:
                ptr = self._require_ptr_locked("FountainDecoder.add_packet")
                st = int(
                    state.lib.serval_fountain_decoder_add_packet(ptr, pid, pin.ptr, pin.nbytes)
                )
        if st == int(Status.DUPLICATE_PACKET) and allow_dup:
            return False
        state.lib.check(st, "FountainDecoder.add_packet")
        return True

    @property
    def can_decode(self) -> bool:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.can_decode")
            return bool(self._state.lib.serval_fountain_decoder_can_decode(ptr))

    def _decode_flat_locked(self, operation: str) -> tuple[bytearray, int, int]:
        state = self._state
        ptr = self._require_ptr_locked(operation)
        if not state.lib.serval_fountain_decoder_can_decode(ptr):
            raise ServalNeedMorePacketsError(
                "need at least K distinct packets before decoding",
                status=Status.NEED_MORE_PACKETS,
                operation=operation,
            )
        k = int(state.lib.serval_fountain_decoder_source_count(ptr))
        s = int(state.lib.serval_fountain_decoder_packet_bytes(ptr))
        slab = alloc_bytearray(k * s, operation)
        with BufferPinSet() as pins:
            pin = pins.add_writable(slab, name="slab")
            st = state.lib.serval_fountain_decoder_decode_contiguous(ptr, pin.ptr, pin.nbytes, s)
            state.lib.check(st, operation)
        return slab, k, s

    def decode(self) -> list[bytes]:
        """Reconstruct and return all ``K`` source packets as a list of ``bytes``."""
        with self._state.lock:
            slab, k, s = self._decode_flat_locked("FountainDecoder.decode")
        mv = memoryview(slab)
        try:
            return [bytes(mv[i * s : (i + 1) * s]) for i in range(k)]
        finally:
            mv.release()

    def decode_flat(self) -> bytearray:
        """Reconstruct all ``K`` source packets into one contiguous ``K * S``-byte ``bytearray``."""
        with self._state.lock:
            slab, _, _ = self._decode_flat_locked("FountainDecoder.decode_flat")
        return slab

    def decode_flat_into(self, out: Any, *, row_stride: int = 0) -> None:
        """Reconstruct all ``K`` source packets zero-copy into one contiguous buffer ``out``."""
        self._ensure_open("FountainDecoder.decode_flat_into")
        stride = check_size(row_stride, "row_stride")
        state = self._state
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.lock:
                ptr = self._require_ptr_locked("FountainDecoder.decode_flat_into")
                st = state.lib.serval_fountain_decoder_decode_contiguous(
                    ptr, pin.ptr, pin.nbytes, stride
                )
                state.lib.check(st, "FountainDecoder.decode_flat_into")

    def decode_into(self, outputs: Iterable[Any]) -> None:
        """Reconstruct all ``K`` source packets zero-copy into ``outputs``.

        Entries for already-received surviving source packets may be ``None`` to
        skip copying; entries for lost source packets must be writable buffers of
        at least ``packet_bytes`` bytes and pairwise disjoint.
        """
        self._ensure_open("FountainDecoder.decode_into")
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use decode_flat_into() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        state = self._state
        with BufferPinSet() as pins:
            slot_pins: list[Any] = []
            for i, buf in enumerate(out_tuple):
                if buf is None:
                    slot_pins.append(None)
                else:
                    slot_pins.append(pins.add_writable(buf, name=f"outputs[{i}]"))
            pins.check_disjoint()
            with state.lock:
                ptr = self._require_ptr_locked("FountainDecoder.decode_into")
                k = int(state.lib.serval_fountain_decoder_source_count(ptr))
                s = int(state.lib.serval_fountain_decoder_packet_bytes(ptr))
                if len(out_tuple) != k:
                    raise ServalInvalidSizeError(
                        f"expected {k} output buffers, got {len(out_tuple)}",
                        status=Status.INVALID_SIZE,
                        operation="FountainDecoder.decode_into",
                    )
                raw_ptrs: list[Any] = []
                for i, pin in enumerate(slot_pins):
                    if pin is None:
                        raw_ptrs.append(None)
                    else:
                        if pin.nbytes < s:
                            raise ServalInvalidSizeError(
                                f"outputs[{i}] has capacity {pin.nbytes}, need at least {s}",
                                status=Status.INVALID_SIZE,
                                operation="FountainDecoder.decode_into",
                            )
                        raw_ptrs.append(pin.ptr)
                ptr_arr = alloc_ctypes_array(
                    U8_PTR, k, "FountainDecoder.decode_into", raw_ptrs
                )
                st = state.lib.serval_fountain_decoder_decode(ptr, ptr_arr, k)
                state.lib.check(st, "FountainDecoder.decode_into")

    # ------------------------------------------------------------------------
    # One-shot block decode (single commit/clear point per call)
    #
    # Cleanup contract for decode_block / decode_block_into / decode_block_flat_into:
    #   * Failures BEFORE the handle lock is taken (argument validation, iterator
    #     errors, buffer pinning) clear block state by atomically acquiring the lock.
    #   * Python validation failures WHILE the lock is held clear under that same
    #     lock before it is released (no window for other threads or buffer hooks).
    #   * Native one-shot errors are propagated directly: C already guarantees a
    #     clean empty decoder on ANY error, so Python never clears a second time
    #     (which could erase packets committed by another thread or release hook).
    #   * After native success, the decoder stays populated and reusable; any
    #     result-construction failure in decode_block() clears under the SAME lock
    #     hold, so no intervening mutation can be erased.
    # ------------------------------------------------------------------------

    def _validate_block_rows_locked(
        self,
        op: str,
        k: int,
        s: int,
        ids_tuple: tuple[int, ...],
        lens: list[int],
    ) -> None:
        """Validate IDs, admissible wire lengths, retained duplicates and ``cnt < K``.

        Mirrors native precedence: every row's ID then length is checked first (in
        row order), then duplicates of packets that must already be retained
        (within the first ``K`` distinct IDs), then insufficient packet count.
        """
        lib = self._state.lib
        cnt = len(ids_tuple)
        if cnt == 0:
            raise ServalNeedMorePacketsError(
                "need at least K distinct packets before decoding",
                status=Status.NEED_MORE_PACKETS,
                operation=op,
            )
        wire_aligned = int(lib.serval_fountain_max_repair_wire_bytes(s))
        for i, (pid, nbytes) in enumerate(zip(ids_tuple, lens)):
            if not lib.serval_fountain_is_valid_packet_id(k, pid):
                raise ServalCapacityExceededError(
                    f"packets[{i}] packet_id {pid} is out of valid range for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation=op,
                )
            if pid < k or lib.serval_fountain_packet_tier(k, pid) == int(Tier.TIER8):
                ok_len = nbytes == s or nbytes == wire_aligned
            else:
                ok_len = nbytes == wire_aligned
            if not ok_len:
                raise ServalInvalidSizeError(
                    f"packets[{i}] has length {nbytes}, which is not an admissible wire "
                    f"length for packet_id={pid} (S={s}, aligned={wire_aligned})",
                    status=Status.INVALID_SIZE,
                    operation=op,
                )
        # Mirror native retention exactly (fountain_decoder.cpp add_packet): sources are always
        # retained; a repair is ignored as surplus once >= K packets are held and its coord is
        # >= the highest retained repair coord; otherwise it is retained (evicting the
        # highest-coord retained repair once K repairs are held). Any retained duplicate
        # anywhere in the row sequence is DUPLICATE_PACKET -- detected before allocation.
        t_dom = int(lib.serval_fountain_domain_size(k))
        src_seen: set[int] = set()
        rep_coord_of: dict[int, int] = {}
        rep_heap: list[tuple[int, int]] = []  # Max-heap of (-coord, pid) with lazy deletion.
        max_rep_coord = 0
        for pid in ids_tuple:
            if pid < k:
                if pid in src_seen:
                    raise ServalDuplicatePacketError(
                        f"duplicate source packet_id {pid} in decode_block input",
                        status=Status.DUPLICATE_PACKET,
                        operation=op,
                    )
                src_seen.add(pid)
                continue
            if pid in rep_coord_of:
                raise ServalDuplicatePacketError(
                    f"duplicate retained repair packet_id {pid} in decode_block input",
                    status=Status.DUPLICATE_PACKET,
                    operation=op,
                )
            coord = t_dom + (pid - k)
            n_rep = len(rep_coord_of)
            if len(src_seen) + n_rep >= k and coord >= max_rep_coord:
                continue  # Surplus repair: ignored natively (not retained).
            if n_rep < k:
                rep_coord_of[pid] = coord
                heapq.heappush(rep_heap, (-coord, pid))
                if n_rep == 0 or coord > max_rep_coord:
                    max_rep_coord = coord
            else:
                while rep_heap and rep_coord_of.get(rep_heap[0][1]) != -rep_heap[0][0]:
                    heapq.heappop(rep_heap)
                _, evict_pid = heapq.heappop(rep_heap)
                del rep_coord_of[evict_pid]
                rep_coord_of[pid] = coord
                heapq.heappush(rep_heap, (-coord, pid))
                while rep_heap and rep_coord_of.get(rep_heap[0][1]) != -rep_heap[0][0]:
                    heapq.heappop(rep_heap)
                max_rep_coord = -rep_heap[0][0]
        if cnt < k:
            raise ServalNeedMorePacketsError(
                f"need at least {k} distinct packets before decoding (got {cnt})",
                status=Status.NEED_MORE_PACKETS,
                operation=op,
            )

    def _clear_block_locked_if_open(self) -> None:
        """Clear block state if the decoder is still open (``state.lock`` HELD)."""
        ptr = self._state.ptr
        if ptr is not None:
            self._clear_block_locked(ptr)

    # ------------------------------------------------------------------------
    # One-shot block decode (single commit/clear point per call)
    #
    # Each method keeps an allocation-free local ``lock_taken`` flag, set as the FIRST
    # statement inside the protected region that holds the handle lock:
    #   * failures before that point (argument validation, iterator errors, buffer
    #     pinning) clear by atomically acquiring the lock (``_clear_block_if_open``);
    #   * any Python exception inside the protected region (validation, allocation,
    #     ctypes marshalling, an interrupt on return from C, result construction) clears
    #     under the SAME lock hold;
    #   * a non-OK status RETURNED by C is carried out of the protected region as a plain
    #     integer and translated after unlocking, never clearing a second time (C already
    #     left a clean decoder).
    # ------------------------------------------------------------------------

    def decode_block(self, packet_ids: Iterable[int], packets: Iterable[Any]) -> list[bytes]:
        """One-shot block decode returning all ``K`` reconstructed source packets.

        On any failure the live decoder's block state is left cleanly empty
        (configuration and ``num_threads`` preserved). IDs, admissible wire lengths,
        retained duplicates and ``len(packets) < K`` are rejected BEFORE the
        ``K * S`` output slab is allocated.
        """
        op = "FountainDecoder.decode_block"
        self._ensure_open(op)
        state = self._state
        lock_taken = False
        try:
            ids_tuple = tuple(check_uint32(x, "packet_ids[i]") for x in packet_ids)
            reject_bare_buffer_as_sequence(
                packets, "packets", "use decode_block_flat_into() for a single contiguous buffer"
            )
            pkts_tuple = tuple(packets)
            if len(ids_tuple) != len(pkts_tuple):
                raise ServalInvalidArgumentError(
                    f"packet_ids length ({len(ids_tuple)}) != packets length ({len(pkts_tuple)})",
                    status=Status.INVALID_ARGUMENT,
                    operation=op,
                )
            cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
            result: list[bytes] = []
            with BufferPinSet() as in_pin_set:
                in_pins = [
                    in_pin_set.add_readonly(p, name=f"packets[{i}]")
                    for i, p in enumerate(pkts_tuple)
                ]
                with state.lock:
                    try:
                        lock_taken = True
                        ptr = self._require_ptr_locked(op)
                        out_pin_set = BufferPinSet()
                        try:
                            k = int(state.lib.serval_fountain_decoder_source_count(ptr))
                            s = int(state.lib.serval_fountain_decoder_packet_bytes(ptr))
                            self._validate_block_rows_locked(
                                op, k, s, ids_tuple, [p.nbytes for p in in_pins]
                            )
                            slab = alloc_bytearray(k * s, op)
                            slab_pin = out_pin_set.add_writable(slab, name="slab")
                            ids_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple)
                            in_ptrs = alloc_ctypes_array(U8_PTR, cnt, op, (p.ptr for p in in_pins))
                            in_lens = alloc_ctypes_array(
                                ctypes.c_size_t, cnt, op, (p.nbytes for p in in_pins)
                            )
                            base_addr = slab_pin.addr
                            out_ptrs = alloc_ctypes_array(
                                U8_PTR,
                                k,
                                op,
                                (ctypes.cast(base_addr + i * s, U8_PTR) for i in range(k)),
                            )
                            st = state.lib.serval_fountain_decoder_decode_block(
                                ptr, ids_arr, in_ptrs, in_lens, cnt, out_ptrs, k
                            )
                        finally:
                            out_pin_set.release_all()
                        if st == _STATUS_OK:
                            mv = memoryview(slab)
                            try:
                                result = [bytes(mv[i * s : (i + 1) * s]) for i in range(k)]
                            finally:
                                mv.release()
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open()
                        raise
            if st != _STATUS_OK:
                state.lib.check(st, op)  # C already left a clean decoder: no second clear.
            return result
        except BaseException:
            if not lock_taken:
                self._clear_block_if_open()
            raise

    def decode_block_into(
        self,
        packet_ids: Iterable[int],
        packets: Iterable[Any],
        outputs: Iterable[Any],
    ) -> None:
        """One-shot zero-copy block decode into caller-provided ``outputs``.

        On any failure the live decoder's block state is left cleanly empty
        (configuration and ``num_threads`` preserved). With zero packets, C's
        ``NEED_MORE_PACKETS`` is reported before ``outputs`` is inspected at all.
        """
        op = "FountainDecoder.decode_block_into"
        self._ensure_open(op)
        state = self._state
        lock_taken = False
        try:
            ids_tuple = tuple(check_uint32(x, "packet_ids[i]") for x in packet_ids)
            reject_bare_buffer_as_sequence(
                packets, "packets", "use decode_block_flat_into() for a single contiguous buffer"
            )
            pkts_tuple = tuple(packets)
            if len(ids_tuple) != len(pkts_tuple):
                raise ServalInvalidArgumentError(
                    f"packet_ids length ({len(ids_tuple)}) != packets length ({len(pkts_tuple)})",
                    status=Status.INVALID_ARGUMENT,
                    operation=op,
                )
            cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
            if cnt == 0:
                # Zero packets: C clears and reports NEED_MORE_PACKETS before inspecting
                # any other argument.
                with state.lock:
                    try:
                        lock_taken = True
                        ptr = self._require_ptr_locked(op)
                        st = state.lib.serval_fountain_decoder_decode_block(
                            ptr, None, None, None, 0, None, 0
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open()
                        raise
                state.lib.check(st, op)
                return
            reject_bare_buffer_as_sequence(
                outputs, "outputs", "use decode_block_flat_into() for a single contiguous buffer"
            )
            out_tuple = tuple(outputs)
            with BufferPinSet() as pins:
                in_pins = [
                    pins.add_readonly(p, name=f"packets[{i}]", need_provable_disjoint=True)
                    for i, p in enumerate(pkts_tuple)
                ]
                out_slot_pins: list[Any] = []
                for i, buf in enumerate(out_tuple):
                    if buf is None:
                        out_slot_pins.append(None)
                    else:
                        out_slot_pins.append(pins.add_writable(buf, name=f"outputs[{i}]"))
                pins.check_disjoint()
                with state.lock:
                    try:
                        lock_taken = True
                        ptr = self._require_ptr_locked(op)
                        k = int(state.lib.serval_fountain_decoder_source_count(ptr))
                        s = int(state.lib.serval_fountain_decoder_packet_bytes(ptr))
                        if len(out_tuple) != k:
                            raise ServalInvalidSizeError(
                                f"expected {k} output buffers, got {len(out_tuple)}",
                                status=Status.INVALID_SIZE,
                                operation=op,
                            )
                        raw_out_ptrs: list[Any] = []
                        for i, pin in enumerate(out_slot_pins):
                            if pin is None:
                                raw_out_ptrs.append(None)
                            else:
                                if pin.nbytes < s:
                                    raise ServalInvalidSizeError(
                                        f"outputs[{i}] has capacity {pin.nbytes}, need at least {s}",
                                        status=Status.INVALID_SIZE,
                                        operation=op,
                                    )
                                raw_out_ptrs.append(pin.ptr)
                        ids_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple)
                        in_ptrs = alloc_ctypes_array(U8_PTR, cnt, op, (p.ptr for p in in_pins))
                        in_lens = alloc_ctypes_array(
                            ctypes.c_size_t, cnt, op, (p.nbytes for p in in_pins)
                        )
                        out_ptrs = alloc_ctypes_array(U8_PTR, k, op, raw_out_ptrs)
                        st = state.lib.serval_fountain_decoder_decode_block(
                            ptr, ids_arr, in_ptrs, in_lens, cnt, out_ptrs, k
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open()
                        raise
            if st != _STATUS_OK:
                state.lib.check(st, op)  # C already left a clean decoder: no second clear.
        except BaseException:
            if not lock_taken:
                self._clear_block_if_open()
            raise

    def decode_block_flat_into(
        self,
        packet_ids: Iterable[int],
        packets_flat: Any,
        out_flat: Any,
        *,
        in_row_stride: int = 0,
        out_row_stride: int = 0,
        packet_lens: Optional[Iterable[int]] = None,
    ) -> None:
        """One-shot zero-copy block decode from one contiguous input slab into one contiguous output slab.

        ``in_row_stride == 0`` defaults to ``align_up(S, 4)``; ``out_row_stride == 0``
        defaults to ``S``. Matching native precedence, zero packets report
        ``NEED_MORE_PACKETS`` first (before any other argument is inspected); then strides,
        the output extent and every input row are validated, and only the USED
        input/output spans must be disjoint. The output extent is checked before the input
        is pinned (so a non-CPython read-only copy is never made for an undersized
        destination), and no ctypes metadata is allocated before validation passes. On any
        failure the decoder is left cleanly empty.
        """
        op = "FountainDecoder.decode_block_flat_into"
        self._ensure_open(op)
        state = self._state
        lock_taken = False
        try:
            ids_tuple = tuple(check_uint32(x, "packet_ids[i]") for x in packet_ids)
            cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
            if cnt == 0:
                # Zero packets: C clears and reports NEED_MORE_PACKETS before inspecting
                # any other argument.
                with state.lock:
                    try:
                        lock_taken = True
                        ptr = self._require_ptr_locked(op)
                        st = state.lib.serval_fountain_decoder_decode_block(
                            ptr, None, None, None, 0, None, 0
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open()
                        raise
                state.lib.check(st, op)
                return
            in_stride = check_size(in_row_stride, "in_row_stride")
            out_stride = check_size(out_row_stride, "out_row_stride")
            lens_tuple: Optional[tuple[int, ...]] = None
            if packet_lens is not None:
                lens_tuple = tuple(check_size(x, "packet_lens[i]") for x in packet_lens)
                if len(lens_tuple) != cnt:
                    raise ServalInvalidArgumentError(
                        f"packet_lens length ({len(lens_tuple)}) != packet_ids length ({cnt})",
                        status=Status.INVALID_ARGUMENT,
                        operation=op,
                    )
            with BufferPinSet() as pins:
                out_pin = pins.add_writable(out_flat, name="out_flat")
                # Allocation-free early preflight (repeated authoritatively below) BEFORE the
                # input is pinned, so an undersized destination never triggers an input copy.
                with state.lock:
                    try:
                        ptr = self._require_ptr_locked(op)
                        self._validate_flat_out_extent_locked(op, ptr, out_pin.nbytes, out_stride)
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open()
                        raise
                in_pin = pins.add_readonly(
                    packets_flat, name="packets_flat", need_provable_disjoint=True
                )
                with state.lock:
                    try:
                        lock_taken = True
                        ptr = self._require_ptr_locked(op)
                        in_used, out_used = self._validate_flat_extents_locked(
                            op, ptr, ids_tuple, lens_tuple, in_pin.nbytes, in_stride,
                            out_pin.nbytes, out_stride,
                        )
                        # Only the USED spans must be disjoint (read/read overlap is permitted).
                        if in_used > 0 and out_used > 0:
                            if not in_pin.disjoint_provable:
                                raise ValueError(
                                    "cannot verify disjointness of read-only input from writable "
                                    "output on this Python runtime"
                                )
                            if (
                                in_pin.addr < out_pin.addr + out_used
                                and out_pin.addr < in_pin.addr + in_used
                            ):
                                raise ValueError("input and output buffers must not overlap")
                        ids_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple)
                        lens_arr = (
                            alloc_ctypes_array(ctypes.c_size_t, cnt, op, lens_tuple)
                            if lens_tuple is not None
                            else None
                        )
                        st = state.lib.serval_fountain_decoder_decode_block_contiguous(
                            ptr,
                            ids_arr,
                            in_pin.ptr,
                            in_pin.nbytes,
                            in_stride,
                            lens_arr,
                            cnt,
                            out_pin.ptr,
                            out_pin.nbytes,
                            out_stride,
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open()
                        raise
            if st != _STATUS_OK:
                state.lib.check(st, op)  # C already left a clean decoder: no second clear.
        except BaseException:
            if not lock_taken:
                self._clear_block_if_open()
            raise

    def _validate_flat_out_extent_locked(
        self, op: str, ptr: Any, out_bytes: int, out_row_stride: int
    ) -> None:
        """Allocation-free output stride/extent check (lock held)."""
        lib = self._state.lib
        k = int(lib.serval_fountain_decoder_source_count(ptr))
        s = int(lib.serval_fountain_decoder_packet_bytes(ptr))
        out_stride = s if out_row_stride == 0 else out_row_stride
        out_required = (k - 1) * out_stride + s
        if out_stride < s or out_required > SIZE_MAX or out_bytes < out_required:
            raise ServalInvalidSizeError(
                f"out_flat too small or misstrided ({out_bytes} B) for {k} rows "
                f"with stride {out_stride} B (S={s})",
                status=Status.INVALID_SIZE,
                operation=op,
            )

    def _validate_flat_extents_locked(
        self,
        op: str,
        ptr: Any,
        ids_tuple: tuple[int, ...],
        lens_tuple: Optional[tuple[int, ...]],
        in_bytes: int,
        in_row_stride: int,
        out_bytes: int,
        out_row_stride: int,
    ) -> tuple[int, int]:
        """Validate strides, output extent and every input row (native order), allocation-free.

        Returns ``(in_used_bytes, out_required_bytes)``.
        """
        lib = self._state.lib
        k = int(lib.serval_fountain_decoder_source_count(ptr))
        s = int(lib.serval_fountain_decoder_packet_bytes(ptr))
        max_wire = int(lib.serval_fountain_max_repair_wire_bytes(s))
        in_stride = max_wire if in_row_stride == 0 else in_row_stride
        out_stride = s if out_row_stride == 0 else out_row_stride
        if out_stride < s or in_stride == 0:
            raise ServalInvalidSizeError(
                f"invalid row stride (in_stride={in_stride}, out_stride={out_stride}, S={s})",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        out_required = (k - 1) * out_stride + s
        if out_required > SIZE_MAX or out_bytes < out_required:
            raise ServalInvalidSizeError(
                f"out_flat too small ({out_bytes} B) for {k} rows with stride {out_stride} B",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        in_used = 0
        for i, pid in enumerate(ids_tuple):
            if not lib.serval_fountain_is_valid_packet_id(k, pid):
                raise ServalCapacityExceededError(
                    f"packet_ids[{i}] = {pid} is out of valid range for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation=op,
                )
            if lens_tuple is not None:
                ln = lens_tuple[i]
            else:
                ln = int(lib.serval_fountain_packet_wire_bytes(s, k, pid))
            if pid < k or lib.serval_fountain_packet_tier(k, pid) == int(Tier.TIER8):
                ok_len = ln == s or ln == max_wire
            else:
                ok_len = ln == max_wire
            end_off = i * in_stride + ln
            if not ok_len or ln > in_stride or end_off > SIZE_MAX or end_off > in_bytes:
                raise ServalInvalidSizeError(
                    f"packets_flat row {i} (packet_id={pid}, len={ln}) is invalid or exceeds "
                    f"the input slab ({in_bytes} B, stride {in_stride} B)",
                    status=Status.INVALID_SIZE,
                    operation=op,
                )
            if end_off > in_used:
                in_used = end_off
        return in_used, out_required

    @property
    def source_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.source_count")
            return int(self._state.lib.serval_fountain_decoder_source_count(ptr))

    @property
    def domain_size(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.domain_size")
            return int(self._state.lib.serval_fountain_decoder_domain_size(ptr))

    @property
    def packet_bytes(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.packet_bytes")
            return int(self._state.lib.serval_fountain_decoder_packet_bytes(ptr))

    @property
    def received_source_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.received_source_count")
            return int(self._state.lib.serval_fountain_decoder_received_source_count(ptr))

    @property
    def received_repair_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.received_repair_count")
            return int(self._state.lib.serval_fountain_decoder_received_repair_count(ptr))

    @property
    def received_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.received_count")
            return int(self._state.lib.serval_fountain_decoder_received_count(ptr))

    @property
    def missing_source_count(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.missing_source_count")
            return int(self._state.lib.serval_fountain_decoder_missing_source_count(ptr))

    @property
    def active_tier(self) -> Tier:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.active_tier")
            return Tier(int(self._state.lib.serval_fountain_decoder_active_tier(ptr)))

    @property
    def last_regime(self) -> FountainDecodeRegime:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.last_regime")
            return FountainDecodeRegime(
                int(self._state.lib.serval_fountain_decoder_last_regime(ptr))
            )

    @property
    def last_stats(self) -> FountainDecodeStats:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.last_stats")
            c_stats = CFountainDecodeStats()
            st = self._state.lib.serval_fountain_decoder_last_stats(ptr, ctypes.byref(c_stats))
            self._state.lib.check(st, "FountainDecoder.last_stats")
            return FountainDecodeStats._from_c(c_stats)

    @property
    def num_threads(self) -> int:
        with self._state.lock:
            ptr = self._require_ptr_locked("FountainDecoder.num_threads")
            return int(self._state.lib.serval_fountain_decoder_num_threads(ptr))


__all__ = [
    "FountainConfig",
    "FountainDecodeStats",
    "FountainPacketHeader",
    "FountainEncoder",
    "FountainDecoder",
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
]
