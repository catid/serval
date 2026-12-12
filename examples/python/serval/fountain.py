# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Mode 1: Horizon-Free Exact-MDS Block Fountain Codec (FountainEncoder / FountainDecoder)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Union, overload

from ._ffi import (
    _EXT_FOUNTAIN_DECODE_PLAN,
    _EXT_FOUNTAIN_INCREMENTAL_REBASE,
    _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX,
    _EXT_FOUNTAIN_VERIFY_EXTRA,
    HANDLE_KIND_FOUNTAIN_DECODE_PLAN,
    HANDLE_KIND_FOUNTAIN_DECODER,
    HANDLE_KIND_FOUNTAIN_ENCODER,
    HANDLE_KIND_FOUNTAIN_RANDOM_REPAIR_INDEX,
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
    SIZE_MAX,
    U8_PTR_PTR,
    BufferPinSet,
    CFountainConfig,
    CFountainDecodeStats,
    CFountainPacketHeader,
    FountainCachePolicy,
    FountainDecodeRegime,
    HandleState,
    NativeHandle,
    PinnedBuffer,
    RandomRepairIndexMode,
    ServalLib,
    ThreadPool,
    Tier,
    _release_borrowed_parent,
    _scratch_arg,
    alloc_bytearray,
    alloc_ctypes_array,
    borrow_pool,
    check_bool,
    check_size,
    check_size_tuple,
    check_uint8,
    check_uint32,
    check_uint32_tuple,
    get_library,
    has_extension_group,
    reject_bare_buffer_as_sequence,
    require_extension_group,
    scratch_array,
    validate_pool_arg,
)
from .errors import (
    ServalCapacityExceededError,
    ServalClosedError,
    ServalDuplicatePacketError,
    ServalInternalError,
    ServalInvalidArgumentError,
    ServalInvalidSizeError,
    ServalNeedMorePacketsError,
    Status,
)

_STATUS_OK = int(Status.OK)
_EMPTY_U32_SENTINEL = (ctypes.c_uint32 * 1)(0)


def _fenc_state(handle: FountainEncoder, op: str) -> HandleState:
    return NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)


def _fenc_require_unborrowed_locked(state: HandleState, op: str) -> None:
    n_borrows = state.active_borrow_count()
    if n_borrows > 0:
        raise ServalInvalidArgumentError(
            f"cannot mutate {state.type_name} ({op}) while {n_borrows} "
            "dependent FountainRandomRepairIndex handle(s) borrow it; close dependent index handle(s) first",
            status=Status.INVALID_ARGUMENT,
            operation=op,
        )


def _fenc_open(handle: FountainEncoder, op: str) -> HandleState:
    state = NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)
    with state.shared_lock():
        NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)
    return state


def _fenc_open_unborrowed(handle: FountainEncoder, op: str) -> HandleState:
    state = NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)
    with state.shared_lock():
        NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)
        _fenc_require_unborrowed_locked(state, op)
    return state


def _fenc_ptr_locked(handle: FountainEncoder, op: str) -> ctypes.c_void_p:
    return NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)


def _fenc_ptr_unborrowed_locked(handle: FountainEncoder, op: str) -> ctypes.c_void_p:
    state = NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)
    ptr = NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_ENCODER)
    _fenc_require_unborrowed_locked(state, op)
    return ptr


def _frri_state(handle: FountainRandomRepairIndex, op: str) -> HandleState:
    return NativeHandle._require_state(
        handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_RANDOM_REPAIR_INDEX
    )


def _frri_open(handle: FountainRandomRepairIndex, op: str) -> HandleState:
    state = NativeHandle._require_state(
        handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_RANDOM_REPAIR_INDEX
    )
    with state.shared_lock():
        NativeHandle._require_ptr_locked(
            handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_RANDOM_REPAIR_INDEX
        )
    return state


def _frri_ptr_locked(handle: FountainRandomRepairIndex, op: str) -> ctypes.c_void_p:
    return NativeHandle._require_ptr_locked(
        handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_RANDOM_REPAIR_INDEX
    )


def _fdec_state(handle: FountainDecoder, op: str) -> HandleState:
    return NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODER)


def _fdec_open(handle: FountainDecoder, op: str) -> HandleState:
    state = NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODER)
    with state.shared_lock():
        NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODER)
    return state


def _fdec_ptr_locked(handle: FountainDecoder, op: str) -> ctypes.c_void_p:
    return NativeHandle._require_ptr_locked(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODER)


def _fplan_state(handle: FountainDecodePlan, op: str) -> HandleState:
    return NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODE_PLAN)


def _fplan_open(handle: FountainDecodePlan, op: str) -> HandleState:
    state = NativeHandle._require_state(handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODE_PLAN)
    with state.shared_lock():
        NativeHandle._require_ptr_locked(
            handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODE_PLAN
        )
    return state


def _fplan_ptr_locked(handle: FountainDecodePlan, op: str) -> ctypes.c_void_p:
    return NativeHandle._require_ptr_locked(
        handle, op, expected_kind=HANDLE_KIND_FOUNTAIN_DECODE_PLAN
    )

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

    ``incremental_epoch_rebase`` (default ``False``) opts :class:`FountainEncoder`
    into double-buffered incremental GF(2^16) Tier-3 epoch rebase (Wave D F3-Alt),
    eliminating boundary stalls during sustained Tier-3 sequential repair emission
    while leaving the 24-byte C ABI ``serval_fountain_config_t`` struct unchanged
    (strictly ``bool``; routed via ``serval_fountain_encoder_*_ex``).
    """

    direct_cauchy_max_erasures: int = SERVAL_FOUNTAIN_AUTO_THRESHOLD
    residual_fastpath_max_erasures: int = SERVAL_FOUNTAIN_AUTO_THRESHOLD
    dense_block_min_packets: int = 0
    sparse_direct_max_count: int = 32
    single_emit_cache_rows: int = 16
    num_threads: int = 1
    incremental_epoch_rebase: bool = False

    @classmethod
    def default(cls) -> FountainConfig:
        """Query the library's canonical default Mode 1 configuration."""
        lib = get_library()
        c_cfg = CFountainConfig()
        lib.serval_fountain_config_default(ctypes.byref(c_cfg))
        return cls._from_c(c_cfg)

    @classmethod
    def _from_c(
        cls, c_cfg: CFountainConfig, *, incremental_epoch_rebase: bool = False
    ) -> FountainConfig:
        return cls(
            direct_cauchy_max_erasures=int(c_cfg.direct_cauchy_max_erasures),
            residual_fastpath_max_erasures=int(c_cfg.residual_fastpath_max_erasures),
            dense_block_min_packets=int(c_cfg.dense_block_min_packets),
            sparse_direct_max_count=int(c_cfg.sparse_direct_max_count),
            single_emit_cache_rows=int(c_cfg.single_emit_cache_rows),
            num_threads=int(c_cfg.num_threads),
            incremental_epoch_rebase=check_bool(
                incremental_epoch_rebase, "incremental_epoch_rebase"
            ),
        )

    def to_c(self) -> CFountainConfig:
        check_bool(self.incremental_epoch_rebase, "incremental_epoch_rebase")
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
    """Mode 1 wire packet header (fixed 16 B, M1-Var 4..16 B, and session 4/6/8 B profiles)."""

    block_id: int
    packet_id: int
    k: int
    payload_bytes: int

    ENCODED_BYTES = SERVAL_FOUNTAIN_HEADER_BYTES
    COMPACT_MIN_BYTES = SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES
    COMPACT_MAX_BYTES = SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES
    SESSION_ID4_BYTES = SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES
    SESSION_BLK16_ID4_BYTES = SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES
    SESSION_BLK32_ID4_BYTES = SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES

    def _to_c(self) -> CFountainPacketHeader:
        hdr = CFountainPacketHeader()
        hdr.block_id = check_uint32(self.block_id, "block_id")
        hdr.packet_id = check_uint32(self.packet_id, "packet_id")
        hdr.k = check_uint32(self.k, "k")
        hdr.payload_bytes = check_uint32(self.payload_bytes, "payload_bytes")
        return hdr

    @classmethod
    def _from_c(cls, c_hdr: CFountainPacketHeader) -> FountainPacketHeader:
        return cls(
            block_id=int(c_hdr.block_id),
            packet_id=int(c_hdr.packet_id),
            k=int(c_hdr.k),
            payload_bytes=int(c_hdr.payload_bytes),
        )

    def validate(self) -> bool:
        """Return ``True`` iff structural fields are valid (``1 <= k < 2^24``, ``S >= 1``, valid ``packet_id``)."""
        c_hdr = FountainPacketHeader._to_c(self)
        return bool(get_library().serval_fountain_header_validate(ctypes.byref(c_hdr)))

    @staticmethod
    def compact_size_from_tag(tag: int) -> int:
        """Return exact M1-Var wire size in ``[4, 16]`` from leading tag byte, or ``0`` if reserved."""
        t = check_uint8(tag, "tag")
        return int(get_library().serval_fountain_header_compact_size_from_tag(t))

    def compact_size(self) -> int:
        """Return exact M1-Var wire size in ``[4, 16]``, or ``0`` if this header is invalid."""
        c_hdr = FountainPacketHeader._to_c(self)
        return int(get_library().serval_fountain_header_compact_size(ctypes.byref(c_hdr)))

    def to_bytes(self) -> bytes:
        """Serialize this header into 16 little-endian bytes."""
        lib = get_library()
        c_hdr = FountainPacketHeader._to_c(self)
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
        return cls._from_c(c_hdr)

    def to_compact_into(self, out: Any) -> int:
        """Serialize this header in self-describing M1-Var form (4..16 B) into ``out``; return bytes written."""
        lib = get_library()
        c_hdr = FountainPacketHeader._to_c(self)
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_fountain_header_serialize_compact(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes, ctypes.byref(written)
            )
            lib.check(st, "FountainPacketHeader.to_compact_into")
        return int(written.value)

    def to_compact_bytes(self) -> bytes:
        """Serialize this header in self-describing M1-Var form (4..16 B)."""
        out = bytearray(SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES)
        n = self.to_compact_into(out)
        return bytes(out[:n])

    @classmethod
    def from_compact_bytes(cls, data: Any) -> tuple[FountainPacketHeader, int]:
        """Deserialize an M1-Var header (4..16 B); return ``(header, bytes_consumed)``."""
        lib = get_library()
        c_hdr = CFountainPacketHeader()
        consumed = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_fountain_header_deserialize_compact(
                pin.ptr, pin.nbytes, ctypes.byref(c_hdr), ctypes.byref(consumed)
            )
            lib.check(st, "FountainPacketHeader.from_compact_bytes")
        return cls._from_c(c_hdr), int(consumed.value)

    def to_session_id4_into(self, out: Any) -> int:
        """Serialize session-known-(block_id, k, S) M1-S4 header (4 B) into ``out``; return ``4``."""
        lib = get_library()
        c_hdr = FountainPacketHeader._to_c(self)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_fountain_header_serialize_session_id4(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes
            )
            lib.check(st, "FountainPacketHeader.to_session_id4_into")
        return SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES

    def to_session_id4_bytes(self) -> bytes:
        """Serialize session-known-(block_id, k, S) M1-S4 header (4 B)."""
        out = bytearray(SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES)
        self.to_session_id4_into(out)
        return bytes(out)

    @classmethod
    def from_session_id4_bytes(
        cls,
        data: Any,
        *,
        block_id: int,
        k: int,
        payload_bytes: int,
    ) -> FountainPacketHeader:
        """Deserialize a 4-byte M1-S4 header using session-known ``(block_id, k, payload_bytes)``."""
        blk = check_uint32(block_id, "block_id")
        k_val = check_uint32(k, "k")
        s_val = check_uint32(payload_bytes, "payload_bytes")
        lib = get_library()
        c_hdr = CFountainPacketHeader()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_fountain_header_deserialize_session_id4(
                pin.ptr, pin.nbytes, blk, k_val, s_val, ctypes.byref(c_hdr)
            )
            lib.check(st, "FountainPacketHeader.from_session_id4_bytes")
        return cls._from_c(c_hdr)

    def to_session_blk16_id4_into(self, out: Any) -> int:
        """Serialize session-known-(k, S) M1-B6 header (6 B, ``block_id <= 65535``) into ``out``."""
        lib = get_library()
        c_hdr = FountainPacketHeader._to_c(self)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_fountain_header_serialize_session_blk16_id4(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes
            )
            lib.check(st, "FountainPacketHeader.to_session_blk16_id4_into")
        return SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES

    def to_session_blk16_id4_bytes(self) -> bytes:
        """Serialize session-known-(k, S) M1-B6 header (6 B, ``block_id <= 65535``)."""
        out = bytearray(SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES)
        self.to_session_blk16_id4_into(out)
        return bytes(out)

    @classmethod
    def from_session_blk16_id4_bytes(
        cls,
        data: Any,
        *,
        k: int,
        payload_bytes: int,
    ) -> FountainPacketHeader:
        """Deserialize a 6-byte M1-B6 header using session-known ``(k, payload_bytes)``."""
        k_val = check_uint32(k, "k")
        s_val = check_uint32(payload_bytes, "payload_bytes")
        lib = get_library()
        c_hdr = CFountainPacketHeader()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_fountain_header_deserialize_session_blk16_id4(
                pin.ptr, pin.nbytes, k_val, s_val, ctypes.byref(c_hdr)
            )
            lib.check(st, "FountainPacketHeader.from_session_blk16_id4_bytes")
        return cls._from_c(c_hdr)

    def to_session_blk32_id4_into(self, out: Any) -> int:
        """Serialize session-known-(k, S) M1-B8 header (8 B) into ``out``; return ``8``."""
        lib = get_library()
        c_hdr = FountainPacketHeader._to_c(self)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            st = lib.serval_fountain_header_serialize_session_blk32_id4(
                ctypes.byref(c_hdr), pin.ptr, pin.nbytes
            )
            lib.check(st, "FountainPacketHeader.to_session_blk32_id4_into")
        return SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES

    def to_session_blk32_id4_bytes(self) -> bytes:
        """Serialize session-known-(k, S) M1-B8 header (8 B)."""
        out = bytearray(SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES)
        self.to_session_blk32_id4_into(out)
        return bytes(out)

    @classmethod
    def from_session_blk32_id4_bytes(
        cls,
        data: Any,
        *,
        k: int,
        payload_bytes: int,
    ) -> FountainPacketHeader:
        """Deserialize an 8-byte M1-B8 header using session-known ``(k, payload_bytes)``."""
        k_val = check_uint32(k, "k")
        s_val = check_uint32(payload_bytes, "payload_bytes")
        lib = get_library()
        c_hdr = CFountainPacketHeader()
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            st = lib.serval_fountain_header_deserialize_session_blk32_id4(
                pin.ptr, pin.nbytes, k_val, s_val, ctypes.byref(c_hdr)
            )
            lib.check(st, "FountainPacketHeader.from_session_blk32_id4_bytes")
        return cls._from_c(c_hdr)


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


def fountain_encoder_workspace_bytes(
    k: int,
    packet_bytes: int,
    *,
    config: Optional[FountainConfig] = None,
    cache_policy: Union[FountainCachePolicy, int] = FountainCachePolicy.FULL,
    incremental_epoch_rebase: Optional[bool] = None,
) -> int:
    """Return persistent Mode 1 encoder workspace bytes for ``(k, packet_bytes, config, cache_policy, incremental_epoch_rebase)``, or ``0`` if invalid."""
    op = "fountain_encoder_workspace_bytes"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    pol = check_uint32(cache_policy, "cache_policy")
    if incremental_epoch_rebase is not None:
        rebase = check_bool(incremental_epoch_rebase, "incremental_epoch_rebase")
    elif config is not None:
        rebase = check_bool(config.incremental_epoch_rebase, "incremental_epoch_rebase")
    else:
        rebase = False
    lib = get_library()
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    if rebase:
        require_extension_group(
            lib, "fountain_incremental_rebase", _EXT_FOUNTAIN_INCREMENTAL_REBASE, op
        )
        return int(
            lib.serval_fountain_encoder_workspace_bytes_ex(k_val, s_val, cfg_arg, pol, 1)
        )
    if has_extension_group(lib, _EXT_FOUNTAIN_INCREMENTAL_REBASE):
        return int(
            lib.serval_fountain_encoder_workspace_bytes_ex(k_val, s_val, cfg_arg, pol, 0)
        )
    return int(lib.serval_fountain_encoder_workspace_bytes_with_policy(k_val, s_val, cfg_arg, pol))


def random_repair_index_mode_name(mode: Union[RandomRepairIndexMode, int]) -> str:
    """Return the native C ABI name string for a :class:`RandomRepairIndexMode` value."""
    op = "random_repair_index_mode_name"
    m = check_uint32(mode, "mode")
    lib = get_library()
    require_extension_group(
        lib, "fountain_random_repair_index", _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX, op
    )
    raw = lib.serval_random_repair_index_mode_name(m)
    return raw.decode("utf-8", errors="replace") if raw else "Unknown"


def fountain_random_repair_index_workspace_bytes(
    k: int,
    packet_bytes: int,
    *,
    mode: Union[RandomRepairIndexMode, int] = RandomRepairIndexMode.BALANCED,
) -> int:
    """Return persistent workspace bytes for :class:`FountainRandomRepairIndex`, or ``0`` if invalid."""
    op = "fountain_random_repair_index_workspace_bytes"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    m = check_uint32(mode, "mode")
    lib = get_library()
    require_extension_group(
        lib, "fountain_random_repair_index", _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX, op
    )
    return int(lib.serval_fountain_random_repair_index_workspace_bytes(k_val, s_val, m))


def fountain_random_repair_index_init_scratch_bytes(
    k: int,
    packet_bytes: int,
    *,
    mode: Union[RandomRepairIndexMode, int] = RandomRepairIndexMode.BALANCED,
    max_threads: int = 1,
) -> int:
    """Return external init scratch bytes for :class:`FountainRandomRepairIndex`, or ``0`` if invalid."""
    op = "fountain_random_repair_index_init_scratch_bytes"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    m = check_uint32(mode, "mode")
    threads = check_uint32(max_threads, "max_threads")
    lib = get_library()
    require_extension_group(
        lib, "fountain_random_repair_index", _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX, op
    )
    return int(
        lib.serval_fountain_random_repair_index_init_scratch_bytes(k_val, s_val, m, threads)
    )


def fountain_random_repair_index_emit_scratch_bytes(
    k: int,
    packet_bytes: int,
    *,
    mode: Union[RandomRepairIndexMode, int] = RandomRepairIndexMode.BALANCED,
    max_threads: int = 1,
) -> int:
    """Return external emit scratch bytes for :meth:`FountainRandomRepairIndex.emit_repair`, or ``0`` if invalid."""
    op = "fountain_random_repair_index_emit_scratch_bytes"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    m = check_uint32(mode, "mode")
    threads = check_uint32(max_threads, "max_threads")
    lib = get_library()
    require_extension_group(
        lib, "fountain_random_repair_index", _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX, op
    )
    return int(
        lib.serval_fountain_random_repair_index_emit_scratch_bytes(k_val, s_val, m, threads)
    )


def fountain_decoder_verify_extra_scratch_bytes(
    k: int,
    packet_bytes: int,
    *,
    config: Optional[FountainConfig] = None,
    max_threads: int = 1,
) -> int:
    """Return caller scratch bytes sufficient for :meth:`FountainDecoder.verify_extra_packet`, or ``0`` if invalid."""
    op = "fountain_decoder_verify_extra_scratch_bytes"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    threads = check_uint32(max_threads, "max_threads")
    lib = get_library()
    require_extension_group(lib, "fountain_verify_extra", _EXT_FOUNTAIN_VERIFY_EXTRA, op)
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    return int(
        lib.serval_fountain_decoder_verify_extra_scratch_bytes(k_val, s_val, cfg_arg, threads)
    )


def fountain_decode_plan_workspace_bytes(
    k: int,
    packet_ids: Iterable[int],
    *,
    config: Optional[FountainConfig] = None,
) -> int:
    """Return persistent scalar plan workspace bytes for :class:`FountainDecodePlan`, or ``0`` if invalid."""
    op = "fountain_decode_plan_workspace_bytes"
    k_val = check_uint32(k, "k")
    ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
    cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    lib = get_library()
    require_extension_group(lib, "fountain_decode_plan", _EXT_FOUNTAIN_DECODE_PLAN, op)
    ids_arr = (
        alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple) if cnt > 0 else _EMPTY_U32_SENTINEL
    )
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    return int(lib.serval_fountain_decode_plan_workspace_bytes(k_val, ids_arr, cnt, cfg_arg))


def fountain_decode_plan_init_scratch_bytes(
    k: int,
    packet_ids: Iterable[int],
    *,
    config: Optional[FountainConfig] = None,
    max_threads: int = 1,
) -> int:
    """Return external init scratch bytes for :class:`FountainDecodePlan`, or ``0`` if invalid."""
    op = "fountain_decode_plan_init_scratch_bytes"
    k_val = check_uint32(k, "k")
    ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
    cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    threads = check_uint32(max_threads, "max_threads")
    lib = get_library()
    require_extension_group(lib, "fountain_decode_plan", _EXT_FOUNTAIN_DECODE_PLAN, op)
    ids_arr = (
        alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple) if cnt > 0 else _EMPTY_U32_SENTINEL
    )
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    return int(
        lib.serval_fountain_decode_plan_init_scratch_bytes(k_val, ids_arr, cnt, cfg_arg, threads)
    )


def fountain_decode_plan_stripe_scratch_bytes(
    k: int,
    packet_bytes: int,
    *,
    packet_count: int = 0,
    config: Optional[FountainConfig] = None,
    max_threads: int = 1,
) -> int:
    """Return conservative pre-create stripe scratch upper bound for :class:`FountainDecodePlan`, or ``0`` if invalid.

    Pass ``packet_count >= actual_packet_count`` whenever creating a plan with more than ``k``
    packet IDs (``packet_count < k`` clamps to ``k``).
    """
    op = "fountain_decode_plan_stripe_scratch_bytes"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    pkt_cnt = check_uint32(packet_count, "packet_count")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    threads = check_uint32(max_threads, "max_threads")
    lib = get_library()
    require_extension_group(lib, "fountain_decode_plan", _EXT_FOUNTAIN_DECODE_PLAN, op)
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    return int(
        lib.serval_fountain_decode_plan_stripe_scratch_bytes(
            k_val, s_val, pkt_cnt, cfg_arg, threads
        )
    )


def fountain_encoder_emit_scratch_bytes(
    k: int,
    packet_bytes: int,
    *,
    max_threads: int = 1,
    cache_policy: Union[FountainCachePolicy, int] = FountainCachePolicy.FULL,
) -> int:
    """Return temporary Mode 1 encoder emit scratch bytes for ``(k, packet_bytes, max_threads, cache_policy)``, or ``0`` if invalid."""
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    threads = check_uint32(max_threads, "max_threads")
    pol = check_uint32(cache_policy, "cache_policy")
    return int(
        get_library().serval_fountain_encoder_emit_scratch_bytes_with_policy(
            k_val, s_val, threads, pol
        )
    )


def fountain_encoder_const_emit_scratch_bytes(
    k: int,
    packet_bytes: int,
    *,
    max_threads: int = 1,
) -> int:
    """Return caller scratch bytes sufficient for :meth:`FountainEncoder.emit_repair_const` / ``emit_repair_into_const``."""
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    threads = check_uint32(max_threads, "max_threads")
    return int(get_library().serval_fountain_encoder_const_emit_scratch_bytes(k_val, s_val, threads))


def fountain_encoder_const_emit_batch_scratch_bytes(
    k: int,
    packet_bytes: int,
    count: int,
    *,
    max_threads: int = 1,
) -> int:
    """Return caller scratch bytes sufficient for :meth:`FountainEncoder.emit_repair_batch_const` and ``*_const`` batch methods."""
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    cnt = check_uint32(count, "count")
    threads = check_uint32(max_threads, "max_threads")
    return int(
        get_library().serval_fountain_encoder_const_emit_batch_scratch_bytes(
            k_val, s_val, cnt, threads
        )
    )


def fountain_encoder_const_emit_set_scratch_bytes(
    k: int,
    packet_bytes: int,
    count: int,
    *,
    max_threads: int = 1,
) -> int:
    """Return caller scratch bytes sufficient for :meth:`FountainEncoder.emit_repair_set_const` and ``*_const`` set methods (``0`` for ``count == 0``)."""
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    cnt = check_uint32(count, "count")
    threads = check_uint32(max_threads, "max_threads")
    return int(
        get_library().serval_fountain_encoder_const_emit_set_scratch_bytes(
            k_val, s_val, cnt, threads
        )
    )


def fountain_decode_block_scratch_bytes(
    k: int,
    packet_bytes: int,
    *,
    packet_count: int = 0,
    config: Optional[FountainConfig] = None,
    max_threads: int = 1,
) -> int:
    """Return caller scratch bytes sufficient for stateless :func:`fountain_decode_block` / ``*_into``.

    Pass ``packet_count=len(packet_ids)`` whenever supplying more than ``k`` packets
    (``packet_count=0`` defaults to ``k``; extra packets enlarge the native pointer table),
    ``config=config`` if a custom :class:`FountainConfig` is used, and
    ``max_threads=pool.num_threads`` when borrowing a :class:`ThreadPool`.
    """
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    pkt_cnt = check_uint32(packet_count, "packet_count")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    threads = check_uint32(max_threads, "max_threads")
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    return int(
        get_library().serval_fountain_decode_block_scratch_bytes(
            k_val, s_val, pkt_cnt, cfg_arg, threads
        )
    )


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
      - Mutating operations (``add_source_packet``, ``finalize_source``,
        ``encode_block*``, mutable ``emit_repair*``, ``reset``, ``close``) acquire
        an exclusive write lock so concurrent mutations or ``close()`` never race.
      - Once finalized, any number of Python threads may call ``emit_repair*_const``
        and read-only properties concurrently on the SAME handle (shared read lock,
        GIL released in C) with disjoint output and scratch buffers.
      - Caller-controlled buffer exports are acquired and released outside the
        handle lock so Python 3.12+ ``__buffer__`` hooks can safely read handle
        properties without deadlocking.
      - Distinct handles execute in parallel with the GIL released.
      - Setting ``num_threads > 1`` uses an internal per-handle native worker
        pool independent of any decoder's ``num_threads``; passing ``pool=``
        attaches to a shared :class:`ThreadPool` (spawning zero private threads).
    """

    def __init__(
        self,
        k: int,
        packet_bytes: int,
        *,
        config: Optional[FountainConfig] = None,
        num_threads: Optional[int] = None,
        cache_policy: Optional[Union[FountainCachePolicy, int]] = None,
        incremental_epoch_rebase: Optional[bool] = None,
        pool: Optional[ThreadPool] = None,
    ) -> None:
        self._begin_init()
        op = "FountainEncoder.__init__"
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        policy_val = (
            check_uint32(cache_policy, "cache_policy") if cache_policy is not None else None
        )
        rebase_arg = (
            check_bool(incremental_epoch_rebase, "incremental_epoch_rebase")
            if incremental_epoch_rebase is not None
            else None
        )
        validate_pool_arg(pool, op)
        lib = get_library()
        pass_cfg, eff_cfg = _resolve_fountain_create_cfg(lib, config, num_threads)
        if rebase_arg is not None:
            rebase = rebase_arg
        elif config is not None:
            rebase = check_bool(config.incremental_epoch_rebase, "incremental_epoch_rebase")
        else:
            rebase = False
        has_ex = has_extension_group(lib, _EXT_FOUNTAIN_INCREMENTAL_REBASE)
        if rebase and not has_ex:
            require_extension_group(
                lib, "fountain_incremental_rebase", _EXT_FOUNTAIN_INCREMENTAL_REBASE, op
            )
        cfg_arg = ctypes.byref(pass_cfg) if pass_cfg is not None else None
        self._cfg: Optional[CFountainConfig] = eff_cfg

        def create_fn(out_ptr: ctypes.c_void_p) -> int:
            if has_ex:
                pol = int(FountainCachePolicy.FULL) if policy_val is None else policy_val
                rebase_i = 1 if rebase else 0
                if pool is not None:
                    with borrow_pool(pool, lib, op) as pool_ptr:
                        return int(
                            lib.serval_fountain_encoder_create_ex(
                                k_val, s_val, cfg_arg, pol, rebase_i, pool_ptr, ctypes.byref(out_ptr)
                            )
                        )
                return int(
                    lib.serval_fountain_encoder_create_ex(
                        k_val, s_val, cfg_arg, pol, rebase_i, None, ctypes.byref(out_ptr)
                    )
                )
            if pool is not None:
                pol = int(FountainCachePolicy.FULL) if policy_val is None else policy_val
                with borrow_pool(pool, lib, op) as pool_ptr:
                    return int(
                        lib.serval_fountain_encoder_create_with_pool(
                            k_val, s_val, cfg_arg, pol, pool_ptr, ctypes.byref(out_ptr)
                        )
                    )
            if policy_val is not None:
                return int(
                    lib.serval_fountain_encoder_create_with_policy(
                        k_val, s_val, cfg_arg, policy_val, ctypes.byref(out_ptr)
                    )
                )
            return int(
                lib.serval_fountain_encoder_create(k_val, s_val, cfg_arg, ctypes.byref(out_ptr))
            )

        self._create_handle(
            lib,
            lib.serval_fountain_encoder_destroy,
            "FountainEncoder",
            op,
            create_fn,
            shared_lock=True,
            handle_kind=HANDLE_KIND_FOUNTAIN_ENCODER,
        )

    def reset(
        self,
        k: int,
        packet_bytes: int,
        *,
        config: Optional[FountainConfig] = None,
        num_threads: Optional[int] = None,
        cache_policy: Optional[Union[FountainCachePolicy, int]] = None,
        incremental_epoch_rebase: Optional[bool] = None,
    ) -> None:
        """Transactionally reset the encoder for a new block ``(k, packet_bytes)``.

        When ``config`` and ``num_threads`` are omitted (``None``), the encoder's
        existing configuration (including ``num_threads``) is preserved without
        respawning its worker pool. When ``cache_policy`` is omitted (``None``),
        the encoder's existing persistent cache policy is preserved; passing an
        explicit :class:`FountainCachePolicy` reallocates workspace/scratch for
        the new policy. When both ``config`` and ``incremental_epoch_rebase`` are
        omitted (``None``), the encoder's existing ``incremental_epoch_rebase``
        setting is preserved; otherwise ``incremental_epoch_rebase`` (or
        ``config.incremental_epoch_rebase``) selects the new rebase mode while
        preserving any unspecified cache policy. Refuses to reset while any
        dependent :class:`FountainRandomRepairIndex` borrows this encoder. On
        error, prior encoder state stays intact.
        """
        op = "FountainEncoder.reset"
        state = _fenc_open_unborrowed(self, op)
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        policy_val = (
            check_uint32(cache_policy, "cache_policy") if cache_policy is not None else None
        )
        rebase_arg = (
            check_bool(incremental_epoch_rebase, "incremental_epoch_rebase")
            if incremental_epoch_rebase is not None
            else None
        )
        c_override, threads = _prepare_fountain_reset_override(config, num_threads)
        if rebase_arg is not None:
            rebase_override: Optional[bool] = rebase_arg
        elif config is not None:
            rebase_override = check_bool(
                config.incremental_epoch_rebase, "incremental_epoch_rebase"
            )
        else:
            rebase_override = None
        with state.exclusive_lock():
            ptr = _fenc_ptr_unborrowed_locked(self, op)
            has_ex = has_extension_group(state.lib, _EXT_FOUNTAIN_INCREMENTAL_REBASE)
            if rebase_override is True and not has_ex:
                require_extension_group(
                    state.lib, "fountain_incremental_rebase", _EXT_FOUNTAIN_INCREMENTAL_REBASE, op
                )
            pass_cfg, next_cfg = _merge_fountain_reset_cfg_locked(
                self._cfg, c_override, threads, op
            )
            cfg_arg = ctypes.byref(pass_cfg) if pass_cfg is not None else None
            eff_pol: Optional[int] = policy_val
            if rebase_override is not None and has_ex and eff_pol is None:
                cur_pol = ctypes.c_uint32(0)
                st_pol = state.lib.serval_fountain_encoder_cache_policy(
                    ptr, ctypes.byref(cur_pol)
                )
                state.lib.check(st_pol, op)
                eff_pol = int(cur_pol.value)
            prev_cfg = self._cfg
            if pass_cfg is not None:
                # Config-changing call: mark the cache uncertain across the native call so an
                # interrupt on return can never leave stale fields for a later partial merge.
                self._cfg = None
            if rebase_override is not None and has_ex and eff_pol is not None:
                st = state.lib.serval_fountain_encoder_reset_ex(
                    ptr, k_val, s_val, cfg_arg, eff_pol, 1 if rebase_override else 0
                )
            elif policy_val is not None:
                st = state.lib.serval_fountain_encoder_reset_with_policy(
                    ptr, k_val, s_val, cfg_arg, policy_val
                )
            else:
                st = state.lib.serval_fountain_encoder_reset(ptr, k_val, s_val, cfg_arg)
            if st != _STATUS_OK:
                self._cfg = prev_cfg  # Known rejection: C kept its prior configuration.
                state.lib.check(st, op)
            self._cfg = next_cfg

    def add_source_packet(self, source_idx: int, data: Any) -> None:
        """Ingest one streaming source packet ``source_idx`` in ``[0, source_count)`` (exact ``S`` bytes)."""
        op = "FountainEncoder.add_source_packet"
        state = _fenc_open_unborrowed(self, op)
        idx = check_uint32(source_idx, "source_idx")
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                st = state.lib.serval_fountain_encoder_add_source_packet(
                    ptr, idx, pin.ptr, pin.nbytes
                )
                state.lib.check(st, op)

    def finalize_source(self) -> None:
        """Complete streaming source encoding after all ``K`` source packets are added."""
        op = "FountainEncoder.finalize_source"
        state = _fenc_state(self, op)
        with state.exclusive_lock():
            ptr = _fenc_ptr_unborrowed_locked(self, op)
            st = state.lib.serval_fountain_encoder_finalize_source(ptr)
            state.lib.check(st, op)

    def encode_block(self, packets: Iterable[Any]) -> None:
        """Bulk-encode an iterable of ``K`` source packet buffers (each ``>= packet_bytes``)."""
        op = "FountainEncoder.encode_block"
        state = _fenc_open_unborrowed(self, op)
        reject_bare_buffer_as_sequence(
            packets, "packets", "use encode_block_flat() for a single contiguous buffer"
        )
        pkt_tuple = tuple(packets)
        # Report a wrong packet count BEFORE exporting any item's buffer (rechecked below).
        with state.shared_lock():
            ptr = _fenc_ptr_unborrowed_locked(self, op)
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
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                if len(pkt_tuple) != k:
                    raise ServalInvalidSizeError(
                        f"expected {k} source packets, got {len(pkt_tuple)}",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                for i, pin in enumerate(pins.pins):
                    if pin.nbytes < s:
                        raise ServalInvalidSizeError(
                            f"packets[{i}] has length {pin.nbytes}, need at least {s}",
                            status=Status.INVALID_SIZE,
                            operation=op,
                        )
                ptr_arr = scratch_array(state, "in_addrs", ctypes.c_void_p, k, op, U8_PTR_PTR)
                ptr_arr[0][:k] = [p.c_addr for p in pins.pins]
                st = state.lib.serval_fountain_encoder_encode_block(ptr, ptr_arr[1], k)
                state.lib.check(st, op)

    def encode_block_flat(self, data: Any, *, row_stride: int = 0) -> None:
        """Bulk-encode ``K`` source packets stored contiguously (zero pointer-table overhead)."""
        op = "FountainEncoder.encode_block_flat"
        state = _fenc_open_unborrowed(self, op)
        stride = check_size(row_stride, "row_stride")
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                st = state.lib.serval_fountain_encoder_encode_block_contiguous(
                    ptr, pin.ptr, pin.nbytes, stride
                )
                state.lib.check(st, op)

    def emit_repair(self, repair_idx: int) -> bytes:
        """Emit one repair packet for 0-based ``repair_idx`` and return its exact wire bytes."""
        op = "FountainEncoder.emit_repair"
        state = _fenc_open_unborrowed(self, op)
        r_idx = check_uint32(repair_idx, "repair_idx")
        with state.exclusive_lock():
            ptr = _fenc_ptr_unborrowed_locked(self, op)
            if not state.lib.serval_fountain_encoder_finalized(ptr):
                raise ServalInvalidArgumentError(
                    "encoder must be finalized before emitting repairs",
                    status=Status.INVALID_ARGUMENT,
                    operation=op,
                )
            k = int(state.lib.serval_fountain_encoder_source_count(ptr))
            s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
            wire_len = int(state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, r_idx))
            if wire_len == 0:
                raise ServalCapacityExceededError(
                    f"repair_idx {r_idx} exceeds maximum repair count for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation=op,
                )
            written = ctypes.c_size_t(0)
            out = alloc_bytearray(wire_len, op)
            with BufferPinSet() as pins:
                pin = pins.add_writable(out, name="out")
                st = state.lib.serval_fountain_encoder_emit_repair(
                    ptr, r_idx, pin.ptr, pin.nbytes, ctypes.byref(written)
                )
                state.lib.check(st, op)
            n_written = int(written.value)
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

    def emit_repair_into(self, repair_idx: int, out: Any) -> int:
        """Emit one repair packet zero-copy into writable buffer ``out``; return bytes written."""
        op = "FountainEncoder.emit_repair_into"
        state = _fenc_open_unborrowed(self, op)
        r_idx = check_uint32(repair_idx, "repair_idx")
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                st = state.lib.serval_fountain_encoder_emit_repair(
                    ptr, r_idx, pin.ptr, pin.nbytes, ctypes.byref(written)
                )
                state.lib.check(st, op)
        return int(written.value)

    def emit_repair_batch(self, start_repair_idx: int, count: int) -> list[bytes]:
        """Emit ``count`` consecutive repairs starting at ``start_repair_idx``.

        Each returned ``bytes`` object is trimmed to its exact wire length
        (``S`` bytes in Tier 1, ``align_up(S, 4)`` bytes in Tier 2 / Tier 3).
        """
        op = "FountainEncoder.emit_repair_batch"
        state = _fenc_open_unborrowed(self, op)
        start = check_uint32(start_repair_idx, "start_repair_idx")
        cnt = check_uint32(count, "count")
        with state.exclusive_lock():
            ptr = _fenc_ptr_unborrowed_locked(self, op)
            if cnt == 0:
                st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                    ptr, start, 0, None, 0, 0, None
                )
                state.lib.check(st, op)
                return []
            if not state.lib.serval_fountain_encoder_finalized(ptr):
                raise ServalInvalidArgumentError(
                    "encoder must be finalized before emitting repairs",
                    status=Status.INVALID_ARGUMENT,
                    operation=op,
                )
            k = int(state.lib.serval_fountain_encoder_source_count(ptr))
            s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
            max_rep = int(state.lib.serval_fountain_max_repair_count(k))
            if start >= max_rep or cnt > max_rep - start:
                raise ServalCapacityExceededError(
                    f"repair batch [{start}, {start + cnt}) exceeds max_repair_count ({max_rep}) for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation=op,
                )
            stride = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
            slab = alloc_bytearray(cnt * stride, op)
            written_arr = scratch_array(state, "written", ctypes.c_size_t, cnt, op)[0]
            with BufferPinSet() as pins:
                pin = pins.add_writable(slab, name="slab")
                st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                    ptr, start, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, op)
            lens = written_arr[:cnt]
            mv = memoryview(slab)
            try:
                return [bytes(mv[i * stride : i * stride + lens[i]]) for i in range(cnt)]
            finally:
                mv.release()

    def emit_repair_batch_into(self, start_repair_idx: int, outputs: Iterable[Any]) -> list[int]:
        """Emit consecutive repairs zero-copy into ``outputs``; return exact byte lengths written."""
        op = "FountainEncoder.emit_repair_batch_into"
        state = _fenc_open_unborrowed(self, op)
        start = check_uint32(start_repair_idx, "start_repair_idx")
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use emit_repair_batch_flat_into() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        cnt = check_uint32(len(out_tuple), "len(outputs)")
        with BufferPinSet() as pins:
            for i, buf in enumerate(out_tuple):
                pins.add_writable(buf, name=f"outputs[{i}]")
            pins.check_disjoint()
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_batch(
                        ptr, start, 0, None, None, None
                    )
                    state.lib.check(st, op)
                    return []
                written_arr = scratch_array(state, "written", ctypes.c_size_t, cnt, op)[0]
                ptr_arr = scratch_array(state, "out_addrs", ctypes.c_void_p, cnt, op, U8_PTR_PTR)
                ptr_arr[0][:cnt] = [p.c_addr for p in pins.pins]
                cap_arr = scratch_array(state, "caps", ctypes.c_size_t, cnt, op)[0]
                cap_arr[:cnt] = [p.nbytes for p in pins.pins]
                st = state.lib.serval_fountain_encoder_emit_repair_batch(
                    ptr, start, cnt, ptr_arr[1], cap_arr, written_arr
                )
                state.lib.check(st, op)
                return written_arr[:cnt]

    def emit_repair_batch_flat_into(
        self,
        start_repair_idx: int,
        count: int,
        out: Any,
        *,
        row_stride: int = 0,
    ) -> list[int]:
        """Emit ``count`` consecutive repairs zero-copy into one contiguous buffer ``out``."""
        op = "FountainEncoder.emit_repair_batch_flat_into"
        state = _fenc_open_unborrowed(self, op)
        start = check_uint32(start_repair_idx, "start_repair_idx")
        cnt = check_uint32(count, "count")
        stride = check_size(row_stride, "row_stride")
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                        ptr, start, 0, None, 0, stride, None
                    )
                    state.lib.check(st, op)
                    return []
                if not state.lib.serval_fountain_encoder_finalized(ptr):
                    raise ServalInvalidArgumentError(
                        "encoder must be finalized before emitting repairs",
                        status=Status.INVALID_ARGUMENT,
                        operation=op,
                    )
                k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                max_rep = int(state.lib.serval_fountain_max_repair_count(k))
                if start >= max_rep or cnt > max_rep - start:
                    raise ServalCapacityExceededError(
                        f"repair batch [{start}, {start + cnt}) exceeds max_repair_count ({max_rep}) for k={k}",
                        status=Status.CAPACITY_EXCEEDED,
                        operation=op,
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
                        operation=op,
                    )
                written_arr = scratch_array(state, "written", ctypes.c_size_t, cnt, op)[0]
                st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous(
                    ptr, start, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, op)
                return written_arr[:cnt]

    def _check_repair_indices_locked(
        self, state: HandleState, ptr: Any, idx_tuple: tuple[int, ...], operation: str
    ) -> None:
        """Python-side ``finalized`` + max-repair checks (lock held, ``idx_tuple`` non-empty).

        O(1) FFI calls plus a C-level ``max()``: per-index wire sizes, strides and extents
        are validated by the C ABI itself (same ``ServalError`` types, native precedence).
        """
        lib = state.lib
        if not lib.serval_fountain_encoder_finalized(ptr):
            raise ServalInvalidArgumentError(
                "encoder must be finalized before emitting repairs",
                status=Status.INVALID_ARGUMENT,
                operation=operation,
            )
        k = int(lib.serval_fountain_encoder_source_count(ptr))
        max_rep = int(lib.serval_fountain_max_repair_count(k))
        if max(idx_tuple) >= max_rep:
            bad = next(x for x in idx_tuple if x >= max_rep)
            raise ServalCapacityExceededError(
                f"repair index {bad} exceeds max_repair_count ({max_rep}) for k={k}",
                status=Status.CAPACITY_EXCEEDED,
                operation=operation,
            )

    def _validate_repair_set_flat_locked(
        self,
        state: HandleState,
        ptr: Any,
        idx_tuple: tuple[int, ...],
        stride: int,
        out_bytes: int,
        operation: str,
    ) -> None:
        """Validate finalized, row-by-row repair indices/strides, and output extent in exact C order.

        Mirrors ``serval_fountain_encoder_emit_repair_set_contiguous[_const]`` before
        allocating any ctypes arrays so huge invalid counts fail without allocating while
        preserving exact native error precedence (e.g. row 0 ``INVALID_SIZE`` before a
        later row's ``CAPACITY_EXCEEDED``).
        """
        lib = state.lib
        if not lib.serval_fountain_encoder_finalized(ptr):
            raise ServalInvalidArgumentError(
                "encoder must be finalized before emitting repairs",
                status=Status.INVALID_ARGUMENT,
                operation=operation,
            )
        s = int(lib.serval_fountain_encoder_packet_bytes(ptr))
        max_wire = int(lib.serval_fountain_max_repair_wire_bytes(s))
        eff_stride = max_wire if stride == 0 else stride
        if eff_stride == 0:
            raise ServalInvalidSizeError(
                f"invalid row_stride ({eff_stride}) for S={s}",
                status=Status.INVALID_SIZE,
                operation=operation,
            )
        k = int(lib.serval_fountain_encoder_source_count(ptr))
        max_rep = int(lib.serval_fountain_max_repair_count(k))
        domain_t = int(lib.serval_fountain_domain_size(k))
        t1_limit = (256 - domain_t) if domain_t <= 256 else 0
        cnt = len(idx_tuple)
        if eff_stride >= max_wire:
            if max(idx_tuple) >= max_rep:
                bad = next(x for x in idx_tuple if x >= max_rep)
                raise ServalCapacityExceededError(
                    f"repair index {bad} exceeds max_repair_count ({max_rep}) for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation=operation,
                )
            last_wire = s if idx_tuple[-1] < t1_limit else max_wire
        elif eff_stride < s:
            if idx_tuple[0] >= max_rep:
                raise ServalCapacityExceededError(
                    f"repair index {idx_tuple[0]} exceeds max_repair_count ({max_rep}) for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation=operation,
                )
            raise ServalInvalidSizeError(
                f"row_stride ({eff_stride} B) is smaller than repair 0 wire length (S={s})",
                status=Status.INVALID_SIZE,
                operation=operation,
            )
        else:
            for i, r_idx in enumerate(idx_tuple):
                if r_idx >= max_rep:
                    raise ServalCapacityExceededError(
                        f"repair index {r_idx} exceeds max_repair_count ({max_rep}) for k={k}",
                        status=Status.CAPACITY_EXCEEDED,
                        operation=operation,
                    )
                wire_len = s if r_idx < t1_limit else max_wire
                if eff_stride < wire_len:
                    raise ServalInvalidSizeError(
                        f"row_stride ({eff_stride} B) is smaller than row {i} wire length ({wire_len} B)",
                        status=Status.INVALID_SIZE,
                        operation=operation,
                    )
            last_wire = s if idx_tuple[-1] < t1_limit else max_wire
        required_bytes = (cnt - 1) * eff_stride + last_wire
        if required_bytes > SIZE_MAX or out_bytes < required_bytes:
            raise ServalInvalidSizeError(
                f"destination buffer too small ({out_bytes} B) for {cnt} repairs "
                f"with stride {eff_stride} B (need {required_bytes} B)",
                status=Status.INVALID_SIZE,
                operation=operation,
            )

    def emit_repair_set(self, repair_indices: Iterable[int]) -> list[bytes]:
        """Emit repairs for an arbitrary sequence of 0-based ``repair_indices`` (sparse/cross-tier OK)."""
        op = "FountainEncoder.emit_repair_set"
        state = _fenc_open_unborrowed(self, op)
        idx_tuple = check_uint32_tuple(repair_indices, "repair_indices[i]")
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        with state.exclusive_lock():
            ptr = _fenc_ptr_unborrowed_locked(self, op)
            if cnt == 0:
                st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                    ptr, None, 0, None, 0, 0, None
                )
                state.lib.check(st, op)
                return []
            self._check_repair_indices_locked(state, ptr, idx_tuple, op)
            s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
            idx_arr = scratch_array(state, "ids", ctypes.c_uint32, cnt, op)[0]
            idx_arr[:cnt] = idx_tuple
            stride = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
            slab = alloc_bytearray(cnt * stride, op)
            written_arr = scratch_array(state, "written", ctypes.c_size_t, cnt, op)[0]
            with BufferPinSet() as pins:
                pin = pins.add_writable(slab, name="slab")
                st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                    ptr, idx_arr, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, op)
            lens = written_arr[:cnt]
            mv = memoryview(slab)
            try:
                return [bytes(mv[i * stride : i * stride + lens[i]]) for i in range(cnt)]
            finally:
                mv.release()

    def emit_repair_set_into(
        self, repair_indices: Iterable[int], outputs: Iterable[Any]
    ) -> list[int]:
        """Emit an arbitrary set of repairs zero-copy into ``outputs``; return byte lengths written."""
        op = "FountainEncoder.emit_repair_set_into"
        state = _fenc_open_unborrowed(self, op)
        idx_tuple = check_uint32_tuple(repair_indices, "repair_indices[i]")
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use emit_repair_set_flat_into() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        if len(idx_tuple) != len(out_tuple):
            raise ServalInvalidArgumentError(
                f"repair_indices length ({len(idx_tuple)}) != outputs length ({len(out_tuple)})",
                status=Status.INVALID_ARGUMENT,
                operation=op,
            )
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        with BufferPinSet() as pins:
            for i, buf in enumerate(out_tuple):
                pins.add_writable(buf, name=f"outputs[{i}]")
            pins.check_disjoint()
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_set(
                        ptr, None, 0, None, None, None
                    )
                    state.lib.check(st, op)
                    return []
                idx_arr = scratch_array(state, "ids", ctypes.c_uint32, cnt, op)[0]
                idx_arr[:cnt] = idx_tuple
                written_arr = scratch_array(state, "written", ctypes.c_size_t, cnt, op)[0]
                ptr_arr = scratch_array(state, "out_addrs", ctypes.c_void_p, cnt, op, U8_PTR_PTR)
                ptr_arr[0][:cnt] = [p.c_addr for p in pins.pins]
                cap_arr = scratch_array(state, "caps", ctypes.c_size_t, cnt, op)[0]
                cap_arr[:cnt] = [p.nbytes for p in pins.pins]
                st = state.lib.serval_fountain_encoder_emit_repair_set(
                    ptr, idx_arr, cnt, ptr_arr[1], cap_arr, written_arr
                )
                state.lib.check(st, op)
                return written_arr[:cnt]

    def emit_repair_set_flat_into(
        self,
        repair_indices: Iterable[int],
        out: Any,
        *,
        row_stride: int = 0,
    ) -> list[int]:
        """Emit an arbitrary set of repairs zero-copy into one contiguous buffer ``out``.

        Validates ``finalized``, per-row repair index bounds and wire-length/stride fits
        in exact native row order, and the total destination extent before allocating any
        ctypes metadata arrays.
        """
        op = "FountainEncoder.emit_repair_set_flat_into"
        state = _fenc_open_unborrowed(self, op)
        idx_tuple = check_uint32_tuple(repair_indices, "repair_indices[i]")
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        stride = check_size(row_stride, "row_stride")
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.exclusive_lock():
                ptr = _fenc_ptr_unborrowed_locked(self, op)
                if cnt == 0:
                    st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                        ptr, None, 0, None, 0, stride, None
                    )
                    state.lib.check(st, op)
                    return []
                self._validate_repair_set_flat_locked(state, ptr, idx_tuple, stride, pin.nbytes, op)
                idx_arr = scratch_array(state, "ids", ctypes.c_uint32, cnt, op)[0]
                idx_arr[:cnt] = idx_tuple
                written_arr = scratch_array(state, "written", ctypes.c_size_t, cnt, op)[0]
                st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous(
                    ptr, idx_arr, cnt, pin.ptr, pin.nbytes, stride, written_arr
                )
                state.lib.check(st, op)
                return written_arr[:cnt]

    # ------------------------------------------------------------------------
    # Concurrent Lock-Free `const` Repair Emission (shared read lock)
    #
    # Multiple threads may call these methods concurrently on the SAME finalized
    # encoder (GIL released in C), using ONLY call-local metadata arrays (never
    # touching `state.scratch`) and optional disjoint caller-owned `scratch`.
    # ------------------------------------------------------------------------

    def emit_repair_const(self, repair_idx: int, *, scratch: Any = None) -> bytes:
        """Concurrently emit one repair packet without mutating encoder state; return exact wire bytes."""
        op = "FountainEncoder.emit_repair_const"
        state = _fenc_open(self, op)
        r_idx = check_uint32(repair_idx, "repair_idx")
        with BufferPinSet() as sc_pins:
            sc_pin = sc_pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                if not state.lib.serval_fountain_encoder_finalized(ptr):
                    raise ServalInvalidArgumentError(
                        "encoder must be finalized before emitting repairs",
                        status=Status.INVALID_ARGUMENT,
                        operation=op,
                    )
                k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                wire_len = int(state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, r_idx))
                if wire_len == 0:
                    raise ServalCapacityExceededError(
                        f"repair_idx {r_idx} exceeds maximum repair count for k={k}",
                        status=Status.CAPACITY_EXCEEDED,
                        operation=op,
                    )
                written = ctypes.c_size_t(0)
                out = alloc_bytearray(wire_len, op)
                with BufferPinSet() as out_pins:
                    out_pin = out_pins.add_writable(out, name="out")
                    st = state.lib.serval_fountain_encoder_emit_repair_const(
                        ptr, r_idx, out_pin.ptr, out_pin.nbytes, ctypes.byref(written),
                        sc_ptr, sc_bytes,
                    )
                    state.lib.check(st, op)
                n_written = int(written.value)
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

    def emit_repair_into_const(self, repair_idx: int, out: Any, *, scratch: Any = None) -> int:
        """Concurrently emit one repair zero-copy into ``out`` without mutating encoder state."""
        op = "FountainEncoder.emit_repair_into_const"
        state = _fenc_open(self, op)
        r_idx = check_uint32(repair_idx, "repair_idx")
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            out_pin = pins.add_writable(out, name="out")
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                if not state.lib.serval_fountain_encoder_finalized(ptr):
                    raise ServalInvalidArgumentError(
                        "encoder must be finalized before emitting repairs",
                        status=Status.INVALID_ARGUMENT,
                        operation=op,
                    )
                k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                wire_len = int(state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, r_idx))
                if wire_len == 0:
                    raise ServalCapacityExceededError(
                        f"repair_idx {r_idx} exceeds maximum repair count for k={k}",
                        status=Status.CAPACITY_EXCEEDED,
                        operation=op,
                    )
                if out_pin.nbytes < wire_len:
                    raise ServalInvalidSizeError(
                        f"out has capacity {out_pin.nbytes} B, need at least {wire_len} B",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                pins.check_disjoint()
                st = state.lib.serval_fountain_encoder_emit_repair_const(
                    ptr, r_idx, out_pin.ptr, out_pin.nbytes, ctypes.byref(written),
                    sc_ptr, sc_bytes,
                )
                state.lib.check(st, op)
        return int(written.value)

    def emit_repair_batch_const(
        self,
        start_repair_idx: int,
        count: int,
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> list[bytes]:
        """Concurrently emit ``count`` consecutive repairs without mutating encoder state."""
        op = "FountainEncoder.emit_repair_batch_const"
        state = _fenc_open(self, op)
        start = check_uint32(start_repair_idx, "start_repair_idx")
        cnt = check_uint32(count, "count")
        validate_pool_arg(pool, op)
        with BufferPinSet() as sc_pins:
            sc_pin = sc_pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    if cnt == 0:
                        st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous_const(
                            ptr, start, 0, None, 0, 0, None, pool_ptr, sc_ptr, sc_bytes
                        )
                        state.lib.check(st, op)
                        return []
                    if not state.lib.serval_fountain_encoder_finalized(ptr):
                        raise ServalInvalidArgumentError(
                            "encoder must be finalized before emitting repairs",
                            status=Status.INVALID_ARGUMENT,
                            operation=op,
                        )
                    k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                    s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                    max_rep = int(state.lib.serval_fountain_max_repair_count(k))
                    if start >= max_rep or cnt > max_rep - start:
                        raise ServalCapacityExceededError(
                            f"repair batch [{start}, {start + cnt}) exceeds max_repair_count ({max_rep}) for k={k}",
                            status=Status.CAPACITY_EXCEEDED,
                            operation=op,
                        )
                    stride = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
                    slab = alloc_bytearray(cnt * stride, op)
                    written_arr = alloc_ctypes_array(ctypes.c_size_t, cnt, op)
                    with BufferPinSet() as out_pins:
                        out_pin = out_pins.add_writable(slab, name="slab")
                        st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous_const(
                            ptr, start, cnt, out_pin.ptr, out_pin.nbytes, stride, written_arr,
                            pool_ptr, sc_ptr, sc_bytes,
                        )
                        state.lib.check(st, op)
            lens = written_arr[:cnt]
            mv = memoryview(slab)
            try:
                return [bytes(mv[i * stride : i * stride + lens[i]]) for i in range(cnt)]
            finally:
                mv.release()

    def emit_repair_batch_into_const(
        self,
        start_repair_idx: int,
        outputs: Iterable[Any],
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> list[int]:
        """Concurrently emit consecutive repairs zero-copy into ``outputs`` without mutating encoder state."""
        op = "FountainEncoder.emit_repair_batch_into_const"
        state = _fenc_open(self, op)
        start = check_uint32(start_repair_idx, "start_repair_idx")
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use emit_repair_batch_flat_into_const() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        cnt = check_uint32(len(out_tuple), "len(outputs)")
        validate_pool_arg(pool, op)
        with BufferPinSet() as pins:
            out_pins = [pins.add_writable(buf, name=f"outputs[{i}]") for i, buf in enumerate(out_tuple)]
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    if cnt == 0:
                        st = state.lib.serval_fountain_encoder_emit_repair_batch_const(
                            ptr, start, 0, None, None, None, pool_ptr, sc_ptr, sc_bytes
                        )
                        state.lib.check(st, op)
                        return []
                    if not state.lib.serval_fountain_encoder_finalized(ptr):
                        raise ServalInvalidArgumentError(
                            "encoder must be finalized before emitting repairs",
                            status=Status.INVALID_ARGUMENT,
                            operation=op,
                        )
                    k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                    s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                    max_rep = int(state.lib.serval_fountain_max_repair_count(k))
                    if start >= max_rep or cnt > max_rep - start:
                        raise ServalCapacityExceededError(
                            f"repair batch [{start}, {start + cnt}) exceeds max_repair_count ({max_rep}) for k={k}",
                            status=Status.CAPACITY_EXCEEDED,
                            operation=op,
                        )
                    max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
                    domain_t = int(state.lib.serval_fountain_domain_size(k))
                    t1_limit = (256 - domain_t) if domain_t <= 256 else 0
                    for i, pin in enumerate(out_pins):
                        wire_len = s if (start + i) < t1_limit else max_wire
                        if pin.nbytes < wire_len:
                            raise ServalInvalidSizeError(
                                f"outputs[{i}] has capacity {pin.nbytes} B, need at least {wire_len} B",
                                status=Status.INVALID_SIZE,
                                operation=op,
                            )
                    pins.check_disjoint()
                    written_arr = alloc_ctypes_array(ctypes.c_size_t, cnt, op)
                    addr_arr = alloc_ctypes_array(
                        ctypes.c_void_p, cnt, op, [p.c_addr for p in out_pins]
                    )
                    ptr_arg = _scratch_arg(addr_arr, U8_PTR_PTR)
                    cap_arr = alloc_ctypes_array(
                        ctypes.c_size_t, cnt, op, [p.nbytes for p in out_pins]
                    )
                    st = state.lib.serval_fountain_encoder_emit_repair_batch_const(
                        ptr, start, cnt, ptr_arg, cap_arr, written_arr,
                        pool_ptr, sc_ptr, sc_bytes,
                    )
                    state.lib.check(st, op)
                    return written_arr[:cnt]

    def emit_repair_batch_flat_into_const(
        self,
        start_repair_idx: int,
        count: int,
        out: Any,
        *,
        row_stride: int = 0,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> list[int]:
        """Concurrently emit ``count`` consecutive repairs zero-copy into one contiguous buffer ``out``."""
        op = "FountainEncoder.emit_repair_batch_flat_into_const"
        state = _fenc_open(self, op)
        start = check_uint32(start_repair_idx, "start_repair_idx")
        cnt = check_uint32(count, "count")
        stride = check_size(row_stride, "row_stride")
        validate_pool_arg(pool, op)
        with BufferPinSet() as pins:
            out_pin = pins.add_writable(out, name="out")
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    if cnt == 0:
                        st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous_const(
                            ptr, start, 0, None, 0, stride, None, pool_ptr, sc_ptr, sc_bytes
                        )
                        state.lib.check(st, op)
                        return []
                    if not state.lib.serval_fountain_encoder_finalized(ptr):
                        raise ServalInvalidArgumentError(
                            "encoder must be finalized before emitting repairs",
                            status=Status.INVALID_ARGUMENT,
                            operation=op,
                        )
                    k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                    s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                    max_rep = int(state.lib.serval_fountain_max_repair_count(k))
                    if start >= max_rep or cnt > max_rep - start:
                        raise ServalCapacityExceededError(
                            f"repair batch [{start}, {start + cnt}) exceeds max_repair_count ({max_rep}) for k={k}",
                            status=Status.CAPACITY_EXCEEDED,
                            operation=op,
                        )
                    max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
                    eff_stride = max_wire if stride == 0 else stride
                    last_wire = int(
                        state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, start + cnt - 1)
                    )
                    if eff_stride < last_wire or (cnt - 1) * eff_stride + last_wire > out_pin.nbytes:
                        raise ServalInvalidSizeError(
                            f"destination buffer too small ({out_pin.nbytes} B) for {cnt} repairs "
                            f"with stride {eff_stride} B and final wire length {last_wire} B",
                            status=Status.INVALID_SIZE,
                            operation=op,
                        )
                    pins.check_disjoint()
                    written_arr = alloc_ctypes_array(ctypes.c_size_t, cnt, op)
                    st = state.lib.serval_fountain_encoder_emit_repair_batch_contiguous_const(
                        ptr, start, cnt, out_pin.ptr, out_pin.nbytes, stride, written_arr,
                        pool_ptr, sc_ptr, sc_bytes,
                    )
                    state.lib.check(st, op)
                    return written_arr[:cnt]

    def emit_repair_set_const(
        self,
        repair_indices: Iterable[int],
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> list[bytes]:
        """Concurrently emit an arbitrary set of repairs without mutating encoder state."""
        op = "FountainEncoder.emit_repair_set_const"
        state = _fenc_open(self, op)
        idx_tuple = check_uint32_tuple(repair_indices, "repair_indices[i]")
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        validate_pool_arg(pool, op)
        with BufferPinSet() as sc_pins:
            sc_pin = sc_pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    if cnt == 0:
                        st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous_const(
                            ptr, None, 0, None, 0, 0, None, pool_ptr, sc_ptr, sc_bytes
                        )
                        state.lib.check(st, op)
                        return []
                    self._check_repair_indices_locked(state, ptr, idx_tuple, op)
                    s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                    idx_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, idx_tuple)
                    stride = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
                    slab = alloc_bytearray(cnt * stride, op)
                    written_arr = alloc_ctypes_array(ctypes.c_size_t, cnt, op)
                    with BufferPinSet() as out_pins:
                        out_pin = out_pins.add_writable(slab, name="slab")
                        st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous_const(
                            ptr, idx_arr, cnt, out_pin.ptr, out_pin.nbytes, stride, written_arr,
                            pool_ptr, sc_ptr, sc_bytes,
                        )
                        state.lib.check(st, op)
            lens = written_arr[:cnt]
            mv = memoryview(slab)
            try:
                return [bytes(mv[i * stride : i * stride + lens[i]]) for i in range(cnt)]
            finally:
                mv.release()

    def emit_repair_set_into_const(
        self,
        repair_indices: Iterable[int],
        outputs: Iterable[Any],
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> list[int]:
        """Concurrently emit an arbitrary set of repairs zero-copy into ``outputs`` without mutating encoder state."""
        op = "FountainEncoder.emit_repair_set_into_const"
        state = _fenc_open(self, op)
        idx_tuple = check_uint32_tuple(repair_indices, "repair_indices[i]")
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use emit_repair_set_flat_into_const() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        if len(idx_tuple) != len(out_tuple):
            raise ServalInvalidArgumentError(
                f"repair_indices length ({len(idx_tuple)}) != outputs length ({len(out_tuple)})",
                status=Status.INVALID_ARGUMENT,
                operation=op,
            )
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        validate_pool_arg(pool, op)
        with BufferPinSet() as pins:
            out_pins = [pins.add_writable(buf, name=f"outputs[{i}]") for i, buf in enumerate(out_tuple)]
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    if cnt == 0:
                        st = state.lib.serval_fountain_encoder_emit_repair_set_const(
                            ptr, None, 0, None, None, None, pool_ptr, sc_ptr, sc_bytes
                        )
                        state.lib.check(st, op)
                        return []
                    if not state.lib.serval_fountain_encoder_finalized(ptr):
                        raise ServalInvalidArgumentError(
                            "encoder must be finalized before emitting repairs",
                            status=Status.INVALID_ARGUMENT,
                            operation=op,
                        )
                    k = int(state.lib.serval_fountain_encoder_source_count(ptr))
                    s = int(state.lib.serval_fountain_encoder_packet_bytes(ptr))
                    max_rep = int(state.lib.serval_fountain_max_repair_count(k))
                    max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s))
                    domain_t = int(state.lib.serval_fountain_domain_size(k))
                    t1_limit = (256 - domain_t) if domain_t <= 256 else 0
                    for i, r_idx in enumerate(idx_tuple):
                        if r_idx >= max_rep:
                            raise ServalCapacityExceededError(
                                f"repair index {r_idx} exceeds max_repair_count ({max_rep}) for k={k}",
                                status=Status.CAPACITY_EXCEEDED,
                                operation=op,
                            )
                        wire_len = s if r_idx < t1_limit else max_wire
                        if out_pins[i].nbytes < wire_len:
                            raise ServalInvalidSizeError(
                                f"outputs[{i}] has capacity {out_pins[i].nbytes} B, need at least {wire_len} B",
                                status=Status.INVALID_SIZE,
                                operation=op,
                            )
                    pins.check_disjoint()
                    idx_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, idx_tuple)
                    written_arr = alloc_ctypes_array(ctypes.c_size_t, cnt, op)
                    addr_arr = alloc_ctypes_array(
                        ctypes.c_void_p, cnt, op, [p.c_addr for p in out_pins]
                    )
                    ptr_arg = _scratch_arg(addr_arr, U8_PTR_PTR)
                    cap_arr = alloc_ctypes_array(
                        ctypes.c_size_t, cnt, op, [p.nbytes for p in out_pins]
                    )
                    st = state.lib.serval_fountain_encoder_emit_repair_set_const(
                        ptr, idx_arr, cnt, ptr_arg, cap_arr, written_arr,
                        pool_ptr, sc_ptr, sc_bytes,
                    )
                    state.lib.check(st, op)
                    return written_arr[:cnt]

    def emit_repair_set_flat_into_const(
        self,
        repair_indices: Iterable[int],
        out: Any,
        *,
        row_stride: int = 0,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> list[int]:
        """Concurrently emit an arbitrary set of repairs zero-copy into one contiguous buffer ``out``."""
        op = "FountainEncoder.emit_repair_set_flat_into_const"
        state = _fenc_open(self, op)
        idx_tuple = check_uint32_tuple(repair_indices, "repair_indices[i]")
        cnt = check_uint32(len(idx_tuple), "len(repair_indices)")
        stride = check_size(row_stride, "row_stride")
        validate_pool_arg(pool, op)
        with BufferPinSet() as pins:
            out_pin = pins.add_writable(out, name="out")
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fenc_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    if cnt == 0:
                        st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous_const(
                            ptr, None, 0, None, 0, stride, None, pool_ptr, sc_ptr, sc_bytes
                        )
                        state.lib.check(st, op)
                        return []
                    self._validate_repair_set_flat_locked(
                        state, ptr, idx_tuple, stride, out_pin.nbytes, op
                    )
                    pins.check_disjoint()
                    idx_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, idx_tuple)
                    written_arr = alloc_ctypes_array(ctypes.c_size_t, cnt, op)
                    st = state.lib.serval_fountain_encoder_emit_repair_set_contiguous_const(
                        ptr, idx_arr, cnt, out_pin.ptr, out_pin.nbytes, stride, written_arr,
                        pool_ptr, sc_ptr, sc_bytes,
                    )
                    state.lib.check(st, op)
                    return written_arr[:cnt]

    @property
    def finalized(self) -> bool:
        op = "FountainEncoder.finalized"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return bool(state.lib.serval_fountain_encoder_finalized(ptr))

    @property
    def source_count(self) -> int:
        op = "FountainEncoder.source_count"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return int(state.lib.serval_fountain_encoder_source_count(ptr))

    @property
    def domain_size(self) -> int:
        op = "FountainEncoder.domain_size"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return int(state.lib.serval_fountain_encoder_domain_size(ptr))

    @property
    def packet_bytes(self) -> int:
        op = "FountainEncoder.packet_bytes"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return int(state.lib.serval_fountain_encoder_packet_bytes(ptr))

    @property
    def added_source_count(self) -> int:
        op = "FountainEncoder.added_source_count"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return int(state.lib.serval_fountain_encoder_added_source_count(ptr))

    @property
    def base_tier(self) -> Tier:
        op = "FountainEncoder.base_tier"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return Tier(int(state.lib.serval_fountain_encoder_base_tier(ptr)))

    @property
    def active_tier(self) -> Tier:
        op = "FountainEncoder.active_tier"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return Tier(int(state.lib.serval_fountain_encoder_active_tier(ptr)))

    @property
    def emitted_repairs(self) -> int:
        op = "FountainEncoder.emitted_repairs"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return int(state.lib.serval_fountain_encoder_emitted_repairs(ptr))

    @property
    def num_threads(self) -> int:
        op = "FountainEncoder.num_threads"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            return int(state.lib.serval_fountain_encoder_num_threads(ptr))

    @property
    def cache_policy(self) -> FountainCachePolicy:
        """Return the encoder's active persistent :class:`FountainCachePolicy`."""
        op = "FountainEncoder.cache_policy"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            out_pol = ctypes.c_uint32(0)
            st = state.lib.serval_fountain_encoder_cache_policy(ptr, ctypes.byref(out_pol))
            state.lib.check(st, op)
            return FountainCachePolicy(int(out_pol.value))

    @property
    def incremental_epoch_rebase(self) -> bool:
        """Return ``True`` iff double-buffered incremental GF(2^16) Tier-3 epoch rebase is enabled."""
        op = "FountainEncoder.incremental_epoch_rebase"
        state = _fenc_state(self, op)
        with state.shared_lock():
            ptr = _fenc_ptr_locked(self, op)
            if not has_extension_group(state.lib, _EXT_FOUNTAIN_INCREMENTAL_REBASE):
                return False
            return bool(state.lib.serval_fountain_encoder_incremental_epoch_rebase(ptr))


# ============================================================================
# Mode 1: Opt-In Random-Repair Jet Index (Wave D F2-A)
# ============================================================================


class FountainRandomRepairIndex(NativeHandle):
    """Opt-in Padé-Hermite rational jet index for sublinear random-ID Mode 1 repair emission.

    Borrowed-encoder lifetime contract:
      - ``encoder`` must be a finalized :class:`FountainEncoder`.
      - This index holds a strong Python keepalive reference to ``encoder`` AND
        registers an active borrow token on ``encoder``'s handle state for the
        entire lifetime of the index (until :meth:`close` completes or GC finalizes
        the index).
      - While any index borrows ``encoder``, mutating operations on ``encoder``
        (``close``, ``reset``, ``add_source_packet``, ``finalize_source``,
        ``encode_block*``, and mutable ``emit_repair*``) raise
        :class:`ServalInvalidArgumentError`, whereas read-only ``encoder``
        properties, ``encoder.emit_repair*_const()``, and ``index.emit_repair*``
        execute concurrently without external locks (GIL released in C) provided
        each concurrent call's writable output and ``scratch`` buffers are disjoint
        from all peer writable buffers and active inputs.
      - Always close dependent indices before closing ``encoder`` (e.g., nested
        ``with FountainEncoder(...) as enc: with FountainRandomRepairIndex(enc) as idx:``).
    """

    def __init__(
        self,
        encoder: FountainEncoder,
        *,
        mode: Union[RandomRepairIndexMode, int] = RandomRepairIndexMode.BALANCED,
        pool: Optional[ThreadPool] = None,
        init_scratch: Any = None,
    ) -> None:
        self._begin_init()
        op = "FountainRandomRepairIndex.__init__"
        if not isinstance(encoder, FountainEncoder):
            raise TypeError(
                f"encoder must be a FountainEncoder (not {type(encoder).__name__})"
            )
        enc_state = _fenc_open(encoder, op)
        mode_val = check_uint32(mode, "mode")
        validate_pool_arg(pool, op)
        enc_lib = enc_state.lib
        require_extension_group(
            enc_lib, "fountain_random_repair_index", _EXT_FOUNTAIN_RANDOM_REPAIR_INDEX, op
        )
        self._parent_encoder: Optional[FountainEncoder] = None
        token = object()
        try:
            with BufferPinSet() as sc_pins:
                sc_pin = (
                    sc_pins.add_writable(init_scratch, name="init_scratch")
                    if init_scratch is not None
                    else None
                )
                sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
                sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
                with enc_state.shared_lock():
                    enc_ptr = _fenc_ptr_locked(encoder, op)
                    with enc_state.borrow_lock:
                        enc_state.active_borrows.add(token)

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    with borrow_pool(pool, enc_lib, op) as pool_ptr:
                        return int(
                            enc_lib.serval_fountain_random_repair_index_create(
                                enc_ptr,
                                mode_val,
                                pool_ptr,
                                sc_ptr,
                                sc_bytes,
                                ctypes.byref(out_ptr),
                            )
                        )

                self._parent_encoder = encoder
                self._create_handle(
                    enc_lib,
                    enc_lib.serval_fountain_random_repair_index_destroy,
                    "FountainRandomRepairIndex",
                    op,
                    create_fn,
                    shared_lock=True,
                    handle_kind=HANDLE_KIND_FOUNTAIN_RANDOM_REPAIR_INDEX,
                    borrowed_parent=enc_state,
                    borrow_token=token,
                )
        except BaseException:
            st = NativeHandle._state_or_none(self)
            if st is not None and st.slot is not None:
                # Eagerly destroy an installed (even unready/interrupted) child handle so a
                # retained exception traceback never strands the parent encoder borrow.
                self.close()
            else:
                self._parent_encoder = None
                _release_borrowed_parent(enc_state, token)
            raise

    def _on_closed_locked(self) -> None:
        self._parent_encoder = None

    @staticmethod
    def workspace_bytes(
        k: int,
        packet_bytes: int,
        *,
        mode: Union[RandomRepairIndexMode, int] = RandomRepairIndexMode.BALANCED,
    ) -> int:
        """Return persistent workspace bytes for :class:`FountainRandomRepairIndex`, or ``0`` if invalid."""
        return fountain_random_repair_index_workspace_bytes(k, packet_bytes, mode=mode)

    @staticmethod
    def init_scratch_bytes(
        k: int,
        packet_bytes: int,
        *,
        mode: Union[RandomRepairIndexMode, int] = RandomRepairIndexMode.BALANCED,
        max_threads: int = 1,
    ) -> int:
        """Return external init scratch bytes for :class:`FountainRandomRepairIndex`, or ``0`` if invalid."""
        return fountain_random_repair_index_init_scratch_bytes(
            k, packet_bytes, mode=mode, max_threads=max_threads
        )

    @staticmethod
    def emit_scratch_bytes(
        k: int,
        packet_bytes: int,
        *,
        mode: Union[RandomRepairIndexMode, int] = RandomRepairIndexMode.BALANCED,
        max_threads: int = 1,
    ) -> int:
        """Return external emit scratch bytes for :meth:`emit_repair`, or ``0`` if invalid."""
        return fountain_random_repair_index_emit_scratch_bytes(
            k, packet_bytes, mode=mode, max_threads=max_threads
        )

    def emit_repair(
        self,
        repair_idx: int,
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> bytes:
        """Concurrently emit one repair packet for 0-based ``repair_idx`` and return its exact wire bytes."""
        op = "FountainRandomRepairIndex.emit_repair"
        state = _frri_open(self, op)
        r_idx = check_uint32(repair_idx, "repair_idx")
        validate_pool_arg(pool, op)
        with BufferPinSet() as sc_pins:
            sc_pin = sc_pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _frri_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    k = int(state.lib.serval_fountain_random_repair_index_source_count(ptr))
                    s = int(state.lib.serval_fountain_random_repair_index_packet_bytes(ptr))
                    wire_len = int(
                        state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, r_idx)
                    )
                    if wire_len == 0:
                        raise ServalCapacityExceededError(
                            f"repair_idx {r_idx} exceeds maximum repair count for k={k}",
                            status=Status.CAPACITY_EXCEEDED,
                            operation=op,
                        )
                    written = ctypes.c_size_t(0)
                    out = alloc_bytearray(wire_len, op)
                    with BufferPinSet() as out_pins:
                        out_pin = out_pins.add_writable(out, name="out")
                        st = state.lib.serval_fountain_random_repair_index_emit_repair(
                            ptr,
                            r_idx,
                            out_pin.ptr,
                            out_pin.nbytes,
                            ctypes.byref(written),
                            pool_ptr,
                            sc_ptr,
                            sc_bytes,
                        )
                        state.lib.check(st, op)
                    n_written = int(written.value)
                    if n_written != wire_len:
                        raise ServalInternalError(
                            f"{op}: native written length {n_written} != expected wire length {wire_len}",
                            status=Status.INTERNAL_ERROR,
                            operation=op,
                        )
                    return bytes(out)

    def emit_repair_into(
        self,
        repair_idx: int,
        out: Any,
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> int:
        """Concurrently emit one repair packet zero-copy into writable buffer ``out``; return bytes written."""
        op = "FountainRandomRepairIndex.emit_repair_into"
        state = _frri_open(self, op)
        r_idx = check_uint32(repair_idx, "repair_idx")
        validate_pool_arg(pool, op)
        written = ctypes.c_size_t(0)
        with BufferPinSet() as pins:
            out_pin = pins.add_writable(out, name="out")
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _frri_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    k = int(state.lib.serval_fountain_random_repair_index_source_count(ptr))
                    s = int(state.lib.serval_fountain_random_repair_index_packet_bytes(ptr))
                    wire_len = int(
                        state.lib.serval_fountain_repair_wire_bytes_for_index(s, k, r_idx)
                    )
                    if wire_len == 0:
                        raise ServalCapacityExceededError(
                            f"repair_idx {r_idx} exceeds maximum repair count for k={k}",
                            status=Status.CAPACITY_EXCEEDED,
                            operation=op,
                        )
                    if out_pin.nbytes < wire_len:
                        raise ServalInvalidSizeError(
                            f"out has capacity {out_pin.nbytes} B, need at least {wire_len} B",
                            status=Status.INVALID_SIZE,
                            operation=op,
                        )
                    pins.check_disjoint()
                    st = state.lib.serval_fountain_random_repair_index_emit_repair(
                        ptr,
                        r_idx,
                        out_pin.ptr,
                        out_pin.nbytes,
                        ctypes.byref(written),
                        pool_ptr,
                        sc_ptr,
                        sc_bytes,
                    )
                    state.lib.check(st, op)
                    n_written = int(written.value)
                    if n_written != wire_len:
                        raise ServalInternalError(
                            f"{op}: native written length {n_written} != expected wire length {wire_len}",
                            status=Status.INTERNAL_ERROR,
                            operation=op,
                        )
        return n_written

    @property
    def source_count(self) -> int:
        op = "FountainRandomRepairIndex.source_count"
        state = _frri_state(self, op)
        with state.shared_lock():
            ptr = _frri_ptr_locked(self, op)
            return int(state.lib.serval_fountain_random_repair_index_source_count(ptr))

    @property
    def domain_size(self) -> int:
        op = "FountainRandomRepairIndex.domain_size"
        state = _frri_state(self, op)
        with state.shared_lock():
            ptr = _frri_ptr_locked(self, op)
            return int(state.lib.serval_fountain_random_repair_index_domain_size(ptr))

    @property
    def packet_bytes(self) -> int:
        op = "FountainRandomRepairIndex.packet_bytes"
        state = _frri_state(self, op)
        with state.shared_lock():
            ptr = _frri_ptr_locked(self, op)
            return int(state.lib.serval_fountain_random_repair_index_packet_bytes(ptr))

    @property
    def mode(self) -> RandomRepairIndexMode:
        op = "FountainRandomRepairIndex.mode"
        state = _frri_state(self, op)
        with state.shared_lock():
            ptr = _frri_ptr_locked(self, op)
            out_mode = ctypes.c_uint32(0)
            st = state.lib.serval_fountain_random_repair_index_mode(ptr, ctypes.byref(out_mode))
            state.lib.check(st, op)
            return RandomRepairIndexMode(int(out_mode.value))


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
        pool: Optional[ThreadPool] = None,
    ) -> None:
        self._begin_init()
        op = "FountainDecoder.__init__"
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        validate_pool_arg(pool, op)
        lib = get_library()
        pass_cfg, eff_cfg = _resolve_fountain_create_cfg(lib, config, num_threads)
        cfg_arg = ctypes.byref(pass_cfg) if pass_cfg is not None else None
        self._cfg: Optional[CFountainConfig] = eff_cfg

        def create_fn(out_ptr: ctypes.c_void_p) -> int:
            if pool is not None:
                with borrow_pool(pool, lib, op) as pool_ptr:
                    return int(
                        lib.serval_fountain_decoder_create_with_pool(
                            k_val, s_val, cfg_arg, pool_ptr, ctypes.byref(out_ptr)
                        )
                    )
            return int(
                lib.serval_fountain_decoder_create(k_val, s_val, cfg_arg, ctypes.byref(out_ptr))
            )

        self._create_handle(
            lib,
            lib.serval_fountain_decoder_destroy,
            "FountainDecoder",
            op,
            create_fn,
            shared_lock=True,
            handle_kind=HANDLE_KIND_FOUNTAIN_DECODER,
        )

    def _clear_block_locked(self, state: HandleState, ptr: Any) -> None:
        """Clear block state while ``state.lock`` is HELD exclusively, preserving config & ``num_threads``.

        Uses C's documented one-shot clean path: a zero-packet
        ``serval_fountain_decoder_decode_block`` resets the decoder to an empty
        initialized state in place (no reallocation) and reports
        ``NEED_MORE_PACKETS``. Any other status is surfaced with its actual code.
        """
        lib = state.lib
        clr_st = int(lib.serval_fountain_decoder_decode_block(ptr, None, None, None, 0, None, 0))
        if clr_st != int(Status.NEED_MORE_PACKETS):
            lib.check(clr_st, "FountainDecoder.clear_block")

    def _clear_block_if_open(self, state: HandleState) -> None:
        """Acquire the exclusive lock and clear block state iff this decoder is still open."""
        with state.exclusive_lock():
            ptr = state.ptr
            if ptr is None:
                return
            self._clear_block_locked(state, ptr)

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
        op = "FountainDecoder.reset"
        state = _fdec_open(self, op)
        k_val = check_uint32(k, "k")
        s_val = check_size(packet_bytes, "packet_bytes")
        c_override, threads = _prepare_fountain_reset_override(config, num_threads)
        with state.exclusive_lock():
            ptr = _fdec_ptr_locked(self, op)
            pass_cfg, next_cfg = _merge_fountain_reset_cfg_locked(
                self._cfg, c_override, threads, op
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
                state.lib.check(st, op)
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
        op = "FountainDecoder.add_packet"
        state = _fdec_open(self, op)
        pid = check_uint32(packet_id, "packet_id")
        allow_dup = check_bool(allow_duplicate, "allow_duplicate")
        with BufferPinSet() as pins:
            pin = pins.add_readonly(data, name="data")
            with state.exclusive_lock():
                ptr = _fdec_ptr_locked(self, op)
                st = int(
                    state.lib.serval_fountain_decoder_add_packet(ptr, pid, pin.ptr, pin.nbytes)
                )
        if st == int(Status.DUPLICATE_PACKET) and allow_dup:
            return False
        state.lib.check(st, op)
        return True

    @staticmethod
    def verify_extra_scratch_bytes(
        k: int,
        packet_bytes: int,
        *,
        config: Optional[FountainConfig] = None,
        max_threads: int = 1,
    ) -> int:
        """Return caller scratch bytes sufficient for :meth:`verify_extra_packet`, or ``0`` if invalid."""
        return fountain_decoder_verify_extra_scratch_bytes(
            k, packet_bytes, config=config, max_threads=max_threads
        )

    def verify_extra_packet(
        self,
        packet_id: int,
        data: Any,
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> bool:
        """Run an opt-in K+1 deterministic barycentric syndrome check against canonical resident packets.

        Returns ``True`` iff ``(packet_id, data)`` is consistent with the decoder's
        canonical ``K`` physically resident packets (syndrome == 0), or ``False`` when
        a non-zero syndrome detects wire corruption. Preflight errors (fewer than ``K``
        packets, out-of-horizon ``packet_id``, canonical duplicate ``packet_id``,
        invalid payload length, undersized ``scratch``) raise their typed
        :class:`ServalError` subclass rather than returning ``False``.

        Concurrency: acquires a shared read lock (safe for concurrent calls across
        threads on a quiescent decoder with an optional shared :class:`ThreadPool`,
        GIL released in C, provided each call's writable ``scratch`` buffer is
        disjoint from every peer call's writable ``scratch`` and active ``data`` inputs).
        """
        op = "FountainDecoder.verify_extra_packet"
        state = _fdec_open(self, op)
        require_extension_group(
            state.lib, "fountain_verify_extra", _EXT_FOUNTAIN_VERIFY_EXTRA, op
        )
        pid = check_uint32(packet_id, "packet_id")
        validate_pool_arg(pool, op)
        out_consistent = ctypes.c_int(-1)
        with BufferPinSet() as pins:
            need_disjoint = scratch is not None
            data_pin = pins.add_readonly(data, name="data", need_provable_disjoint=need_disjoint)
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            if sc_pin is not None:
                pins.check_disjoint()
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fdec_ptr_locked(self, op)
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    st = int(
                        state.lib.serval_fountain_decoder_verify_extra_packet(
                            ptr,
                            pid,
                            data_pin.ptr,
                            data_pin.nbytes,
                            ctypes.byref(out_consistent),
                            pool_ptr,
                            sc_ptr,
                            sc_bytes,
                        )
                    )
        if st == _STATUS_OK:
            if int(out_consistent.value) != 1:
                raise ServalInternalError(
                    f"{op}: native returned OK with unexpected out_consistent={out_consistent.value}",
                    status=Status.INTERNAL_ERROR,
                    operation=op,
                )
            return True
        if st == int(Status.INVALID_ARGUMENT) and int(out_consistent.value) == 0:
            return False
        state.lib.check(st, op)
        raise ServalInternalError(
            f"{op}: unexpected native status {st}",
            status=Status.INTERNAL_ERROR,
            operation=op,
        )

    @property
    def can_decode(self) -> bool:
        op = "FountainDecoder.can_decode"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return bool(state.lib.serval_fountain_decoder_can_decode(ptr))

    def _decode_flat_locked(self, state: HandleState, operation: str) -> tuple[bytearray, int, int]:
        ptr = _fdec_ptr_locked(self, operation)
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
        op = "FountainDecoder.decode"
        state = _fdec_state(self, op)
        with state.exclusive_lock():
            slab, k, s = self._decode_flat_locked(state, op)
        mv = memoryview(slab)
        try:
            return [bytes(mv[i * s : (i + 1) * s]) for i in range(k)]
        finally:
            mv.release()

    def decode_flat(self) -> bytearray:
        """Reconstruct all ``K`` source packets into one contiguous ``K * S``-byte ``bytearray``."""
        op = "FountainDecoder.decode_flat"
        state = _fdec_state(self, op)
        with state.exclusive_lock():
            slab, _, _ = self._decode_flat_locked(state, op)
        return slab

    def decode_flat_into(self, out: Any, *, row_stride: int = 0) -> None:
        """Reconstruct all ``K`` source packets zero-copy into one contiguous buffer ``out``."""
        op = "FountainDecoder.decode_flat_into"
        state = _fdec_open(self, op)
        stride = check_size(row_stride, "row_stride")
        with BufferPinSet() as pins:
            pin = pins.add_writable(out, name="out")
            with state.exclusive_lock():
                ptr = _fdec_ptr_locked(self, op)
                st = state.lib.serval_fountain_decoder_decode_contiguous(
                    ptr, pin.ptr, pin.nbytes, stride
                )
                state.lib.check(st, op)

    def decode_into(self, outputs: Iterable[Any]) -> None:
        """Reconstruct all ``K`` source packets zero-copy into ``outputs``.

        Entries for already-received surviving source packets may be ``None`` to
        skip copying; entries for lost source packets must be writable buffers of
        at least ``packet_bytes`` bytes and pairwise disjoint.
        """
        op = "FountainDecoder.decode_into"
        state = _fdec_open(self, op)
        reject_bare_buffer_as_sequence(
            outputs, "outputs", "use decode_flat_into() for a single contiguous buffer"
        )
        out_tuple = tuple(outputs)
        with BufferPinSet() as pins:
            slot_pins: list[Any] = []
            for i, buf in enumerate(out_tuple):
                if buf is None:
                    slot_pins.append(None)
                else:
                    slot_pins.append(pins.add_writable(buf, name=f"outputs[{i}]"))
            pins.check_disjoint()
            with state.exclusive_lock():
                ptr = _fdec_ptr_locked(self, op)
                k = int(state.lib.serval_fountain_decoder_source_count(ptr))
                s = int(state.lib.serval_fountain_decoder_packet_bytes(ptr))
                if len(out_tuple) != k:
                    raise ServalInvalidSizeError(
                        f"expected {k} output buffers, got {len(out_tuple)}",
                        status=Status.INVALID_SIZE,
                        operation=op,
                    )
                raw_ptrs: list[Optional[int]] = []
                for i, pin in enumerate(slot_pins):
                    if pin is None:
                        raw_ptrs.append(None)
                    else:
                        if pin.nbytes < s:
                            raise ServalInvalidSizeError(
                                f"outputs[{i}] has capacity {pin.nbytes}, need at least {s}",
                                status=Status.INVALID_SIZE,
                                operation=op,
                            )
                        raw_ptrs.append(pin.c_addr)
                ptr_arr = scratch_array(state, "out_addrs", ctypes.c_void_p, k, op, U8_PTR_PTR)
                ptr_arr[0][:k] = raw_ptrs
                st = state.lib.serval_fountain_decoder_decode(ptr, ptr_arr[1], k)
                state.lib.check(st, op)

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

    def _fill_block_rows_locked(
        self, state: HandleState, op: str, ids_tuple: tuple[int, ...], in_pins: list[Any]
    ) -> tuple[Any, tuple[Any, Any], Any]:
        """Fill the reusable ids / input-address / input-length arrays (``state.lock`` HELD).

        Per-row IDs, admissible wire lengths, retained duplicates and ``cnt < K`` are NOT
        re-validated in Python: the native one-shot call checks them all (in row order,
        before ingesting anything) and leaves a clean decoder on any error.
        """
        cnt = len(ids_tuple)
        ids_arr = scratch_array(state, "ids", ctypes.c_uint32, cnt, op)[0]
        ids_arr[:cnt] = ids_tuple
        in_ent = scratch_array(state, "in_addrs", ctypes.c_void_p, cnt, op, U8_PTR_PTR)
        in_ent[0][:cnt] = [p.c_addr for p in in_pins]
        lens_arr = scratch_array(state, "in_lens", ctypes.c_size_t, cnt, op)[0]
        lens_arr[:cnt] = [p.nbytes for p in in_pins]
        # Return the whole (array, pointer) entry: the typed pointer does NOT own the array
        # (uncached tables above the cache cap live only as long as the caller holds this).
        return ids_arr, in_ent, lens_arr

    def _clear_block_locked_if_open(self, state: HandleState) -> None:
        """Clear block state if the decoder is still open (``state.lock`` HELD)."""
        ptr = state.ptr
        if ptr is not None:
            self._clear_block_locked(state, ptr)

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
    # Packet IDs, wire lengths, duplicates and insufficient packet counts are validated by
    # the C ABI (exact same ``ServalError`` subclasses), not re-checked row by row here.
    # ------------------------------------------------------------------------

    def decode_block(self, packet_ids: Iterable[int], packets: Iterable[Any]) -> list[bytes]:
        """One-shot block decode returning all ``K`` reconstructed source packets.

        On any failure the live decoder's block state is left cleanly empty
        (configuration and ``num_threads`` preserved). With fewer than ``K`` packets the
        native call reports invalid IDs / lengths, duplicates or ``NEED_MORE_PACKETS``
        without the ``K * S`` output slab ever being allocated.
        """
        op = "FountainDecoder.decode_block"
        state = _fdec_open(self, op)
        lock_taken = False
        try:
            ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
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
            if cnt == 0:
                # Zero packets: C clears and reports NEED_MORE_PACKETS before inspecting
                # any other argument (no metadata needed).
                with state.exclusive_lock():
                    try:
                        lock_taken = True
                        ptr = _fdec_ptr_locked(self, op)
                        st = state.lib.serval_fountain_decoder_decode_block(
                            ptr, None, None, None, 0, None, 0
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open(state)
                        raise
                state.lib.check(st, op)
                return result
            with BufferPinSet() as in_pin_set:
                in_pins = [
                    in_pin_set.add_readonly(p, name=f"packets[{i}]")
                    for i, p in enumerate(pkts_tuple)
                ]
                with state.exclusive_lock():
                    try:
                        lock_taken = True
                        ptr = _fdec_ptr_locked(self, op)
                        out_pin_set = BufferPinSet()
                        slab: Optional[bytearray] = None
                        try:
                            k = int(state.lib.serval_fountain_decoder_source_count(ptr))
                            s = int(state.lib.serval_fountain_decoder_packet_bytes(ptr))
                            out_ent = scratch_array(
                                state, "out_addrs", ctypes.c_void_p, k, op, U8_PTR_PTR
                            )
                            out_addrs = out_ent[0]
                            if cnt < k:
                                # Cannot decode: all-NULL outputs let C report the exact
                                # row / duplicate / NEED_MORE_PACKETS error without a slab.
                                ctypes.memset(out_addrs, 0, k * ctypes.sizeof(ctypes.c_void_p))
                            else:
                                slab = alloc_bytearray(k * s, op)
                                base = out_pin_set.add_writable(slab, name="slab").c_addr
                                out_addrs[:k] = range(base, base + k * s, s) if s else [base] * k
                            ids_arr, in_ent, lens_arr = self._fill_block_rows_locked(
                                state, op, ids_tuple, in_pins
                            )
                            st = state.lib.serval_fountain_decoder_decode_block(
                                ptr, ids_arr, in_ent[1], lens_arr, cnt, out_ent[1], k
                            )
                        finally:
                            out_pin_set.release_all()
                        if st == _STATUS_OK:
                            if slab is None:  # Defensive: C cannot decode fewer than K packets.
                                raise ServalInvalidArgumentError(
                                    "native decode_block reported success without outputs",
                                    status=Status.INVALID_ARGUMENT,
                                    operation=op,
                                )
                            mv = memoryview(slab)
                            try:
                                result = [bytes(mv[i * s : (i + 1) * s]) for i in range(k)]
                            finally:
                                mv.release()
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open(state)
                        raise
            if st != _STATUS_OK:
                state.lib.check(st, op)  # C already left a clean decoder: no second clear.
            return result
        except BaseException:
            if not lock_taken:
                self._clear_block_if_open(state)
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
        state = _fdec_open(self, op)
        lock_taken = False
        try:
            ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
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
                with state.exclusive_lock():
                    try:
                        lock_taken = True
                        ptr = _fdec_ptr_locked(self, op)
                        st = state.lib.serval_fountain_decoder_decode_block(
                            ptr, None, None, None, 0, None, 0
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open(state)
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
                with state.exclusive_lock():
                    try:
                        lock_taken = True
                        ptr = _fdec_ptr_locked(self, op)
                        k = int(state.lib.serval_fountain_decoder_source_count(ptr))
                        s = int(state.lib.serval_fountain_decoder_packet_bytes(ptr))
                        if len(out_tuple) != k:
                            raise ServalInvalidSizeError(
                                f"expected {k} output buffers, got {len(out_tuple)}",
                                status=Status.INVALID_SIZE,
                                operation=op,
                            )
                        raw_out: list[Optional[int]] = []
                        for i, pin in enumerate(out_slot_pins):
                            if pin is None:
                                raw_out.append(None)
                            else:
                                if pin.nbytes < s:
                                    raise ServalInvalidSizeError(
                                        f"outputs[{i}] has capacity {pin.nbytes}, need at least {s}",
                                        status=Status.INVALID_SIZE,
                                        operation=op,
                                    )
                                raw_out.append(pin.c_addr)
                        out_ent = scratch_array(
                            state, "out_addrs", ctypes.c_void_p, k, op, U8_PTR_PTR
                        )
                        out_ent[0][:k] = raw_out
                        ids_arr, in_ent, lens_arr = self._fill_block_rows_locked(
                            state, op, ids_tuple, in_pins
                        )
                        st = state.lib.serval_fountain_decoder_decode_block(
                            ptr, ids_arr, in_ent[1], lens_arr, cnt, out_ent[1], k
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open(state)
                        raise
            if st != _STATUS_OK:
                state.lib.check(st, op)  # C already left a clean decoder: no second clear.
        except BaseException:
            if not lock_taken:
                self._clear_block_if_open(state)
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
        destination). Strides and extents are checked in O(1) Python; per-row IDs and
        lengths are validated by C (an overlap ``ValueError`` is only raised after rows
        are confirmed valid, preserving precedence). On any failure the decoder is left
        cleanly empty.
        """
        op = "FountainDecoder.decode_block_flat_into"
        state = _fdec_open(self, op)
        lock_taken = False
        try:
            ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
            cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
            if cnt == 0:
                # Zero packets: C clears and reports NEED_MORE_PACKETS before inspecting
                # any other argument.
                with state.exclusive_lock():
                    try:
                        lock_taken = True
                        ptr = _fdec_ptr_locked(self, op)
                        st = state.lib.serval_fountain_decoder_decode_block(
                            ptr, None, None, None, 0, None, 0
                        )
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open(state)
                        raise
                state.lib.check(st, op)
                return
            in_stride = check_size(in_row_stride, "in_row_stride")
            out_stride = check_size(out_row_stride, "out_row_stride")
            lens_tuple: Optional[tuple[int, ...]] = None
            if packet_lens is not None:
                lens_tuple = check_size_tuple(packet_lens, "packet_lens[i]")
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
                with state.exclusive_lock():
                    try:
                        ptr = _fdec_ptr_locked(self, op)
                        self._validate_flat_out_extent_locked(state, op, ptr, out_pin.nbytes, out_stride)
                    except BaseException:
                        lock_taken = True  # This failure's single clear point is here.
                        self._clear_block_locked_if_open(state)
                        raise
                in_pin = pins.add_readonly(
                    packets_flat, name="packets_flat", need_provable_disjoint=True
                )
                with state.exclusive_lock():
                    try:
                        lock_taken = True
                        ptr = _fdec_ptr_locked(self, op)
                        in_used, out_used = self._validate_flat_extents_locked(
                            state, op, ptr, ids_tuple, lens_tuple, out_pin.nbytes, in_stride, out_stride
                        )
                        # Only the USED spans must be disjoint (read/read overlap is permitted).
                        if in_used > 0 and out_used > 0:
                            unprovable = not in_pin.disjoint_provable
                            if unprovable or (
                                in_pin.addr < out_pin.addr + out_used
                                and out_pin.addr < in_pin.addr + in_used
                            ):
                                # Native precedence: invalid rows beat any overlap error.
                                self._validate_flat_rows_locked(
                                    state, op, ptr, ids_tuple, lens_tuple, in_pin.nbytes, in_stride
                                )
                                if unprovable:
                                    raise ValueError(
                                        "cannot verify disjointness of read-only input from "
                                        "writable output on this Python runtime"
                                    )
                                raise ValueError("input and output buffers must not overlap")
                        ids_arr = scratch_array(state, "ids", ctypes.c_uint32, cnt, op)[0]
                        ids_arr[:cnt] = ids_tuple
                        lens_arr = None
                        if lens_tuple is not None:
                            lens_arr = scratch_array(state, "in_lens", ctypes.c_size_t, cnt, op)[0]
                            lens_arr[:cnt] = lens_tuple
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
                        self._clear_block_locked_if_open(state)
                        raise
            if st != _STATUS_OK:
                state.lib.check(st, op)  # C already left a clean decoder: no second clear.
        except BaseException:
            if not lock_taken:
                self._clear_block_if_open(state)
            raise

    def _validate_flat_out_extent_locked(
        self, state: HandleState, op: str, ptr: Any, out_bytes: int, out_row_stride: int
    ) -> None:
        """Allocation-free output stride/extent check (lock held)."""
        lib = state.lib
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
        state: HandleState,
        op: str,
        ptr: Any,
        ids_tuple: tuple[int, ...],
        lens_tuple: Optional[tuple[int, ...]],
        out_bytes: int,
        in_row_stride: int,
        out_row_stride: int,
    ) -> tuple[int, int]:
        """O(1) stride and output-extent checks (native order), allocation-free.

        Returns ``(in_used_bytes, out_required_bytes)``. ``in_used_bytes`` is
        ``(cnt - 1) * in_stride + len(last row)``, which is exact whenever every row is
        valid (each valid row length is ``<= in_stride``). Per-row validity itself is
        left to C (or to :meth:`_validate_flat_rows_locked` before an overlap error).
        """
        lib = state.lib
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
        if lens_tuple is not None:
            last_len = lens_tuple[-1]
        else:
            last_len = int(lib.serval_fountain_packet_wire_bytes(s, k, ids_tuple[-1]))
        return (len(ids_tuple) - 1) * in_stride + last_len, out_required

    def _validate_flat_rows_locked(
        self,
        state: HandleState,
        op: str,
        ptr: Any,
        ids_tuple: tuple[int, ...],
        lens_tuple: Optional[tuple[int, ...]],
        in_bytes: int,
        in_row_stride: int,
    ) -> None:
        """Per-row ID / length / input-extent validation in native order (error path ONLY).

        Called only right before an overlap ``ValueError`` would be raised, so the exact
        ``ServalError`` C would report for an invalid row keeps precedence over it.
        """
        lib = state.lib
        k = int(lib.serval_fountain_decoder_source_count(ptr))
        s = int(lib.serval_fountain_decoder_packet_bytes(ptr))
        max_wire = int(lib.serval_fountain_max_repair_wire_bytes(s))
        in_stride = max_wire if in_row_stride == 0 else in_row_stride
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

    @property
    def source_count(self) -> int:
        op = "FountainDecoder.source_count"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_source_count(ptr))

    @property
    def domain_size(self) -> int:
        op = "FountainDecoder.domain_size"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_domain_size(ptr))

    @property
    def packet_bytes(self) -> int:
        op = "FountainDecoder.packet_bytes"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_packet_bytes(ptr))

    @property
    def received_source_count(self) -> int:
        op = "FountainDecoder.received_source_count"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_received_source_count(ptr))

    @property
    def received_repair_count(self) -> int:
        op = "FountainDecoder.received_repair_count"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_received_repair_count(ptr))

    @property
    def received_count(self) -> int:
        op = "FountainDecoder.received_count"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_received_count(ptr))

    @property
    def missing_source_count(self) -> int:
        op = "FountainDecoder.missing_source_count"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_missing_source_count(ptr))

    @property
    def active_tier(self) -> Tier:
        op = "FountainDecoder.active_tier"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return Tier(int(state.lib.serval_fountain_decoder_active_tier(ptr)))

    @property
    def last_regime(self) -> FountainDecodeRegime:
        op = "FountainDecoder.last_regime"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return FountainDecodeRegime(
                int(state.lib.serval_fountain_decoder_last_regime(ptr))
            )

    @property
    def last_stats(self) -> FountainDecodeStats:
        op = "FountainDecoder.last_stats"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            c_stats = CFountainDecodeStats()
            st = state.lib.serval_fountain_decoder_last_stats(ptr, ctypes.byref(c_stats))
            state.lib.check(st, op)
            return FountainDecodeStats._from_c(c_stats)

    @property
    def num_threads(self) -> int:
        op = "FountainDecoder.num_threads"
        state = _fdec_state(self, op)
        with state.shared_lock():
            ptr = _fdec_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decoder_num_threads(ptr))


# ============================================================================
# Stateless, Borrowed Zero-Copy, Thread-Safe Mode 1 Block Decode
# ============================================================================


def _validate_flat_rows_stateless(
    lib: ServalLib,
    op: str,
    k: int,
    s: int,
    ids_tuple: tuple[int, ...],
    lens_tuple: Optional[tuple[int, ...]],
    in_bytes: int,
    in_stride: int,
) -> None:
    """Per-row ID / length / input-extent check in native order (overlap error path ONLY)."""
    max_wire = int(lib.serval_fountain_max_repair_wire_bytes(s))
    for i, pid in enumerate(ids_tuple):
        if not lib.serval_fountain_is_valid_packet_id(k, pid):
            raise ServalCapacityExceededError(
                f"packet_ids[{i}] = {pid} is out of valid range for k={k}",
                status=Status.CAPACITY_EXCEEDED,
                operation=op,
            )
        ln = (
            lens_tuple[i]
            if lens_tuple is not None
            else int(lib.serval_fountain_packet_wire_bytes(s, k, pid))
        )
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


def _validate_packet_rows_stateless(
    lib: ServalLib,
    op: str,
    k: int,
    s: int,
    max_wire: int,
    ids_tuple: tuple[int, ...],
    in_pins: list[PinnedBuffer],
) -> None:
    """Validate stateless input packet IDs & wire lengths in exact native C row order.

    Runs before overlap checks and output-slab allocation so invalid IDs or lengths
    always raise the native ``ServalCapacityExceededError`` / ``ServalInvalidSizeError``
    rather than an overlap ``ValueError`` or a premature ``ServalOutOfMemoryError``.
    """
    max_rep = int(lib.serval_fountain_max_repair_count(k))
    domain_t = int(lib.serval_fountain_domain_size(k))
    t1_limit = (256 - domain_t) if domain_t <= 256 else 0
    for i, pid in enumerate(ids_tuple):
        ln = in_pins[i].nbytes
        if pid < k:
            if ln != s and ln != max_wire:
                raise ServalInvalidSizeError(
                    f"packets[{i}] (source id={pid}) has length {ln}, expected {s} or {max_wire}",
                    status=Status.INVALID_SIZE,
                    operation=op,
                )
        else:
            r_idx = pid - k
            if r_idx >= max_rep:
                raise ServalCapacityExceededError(
                    f"packet_ids[{i}] = {pid} is out of valid range for k={k}",
                    status=Status.CAPACITY_EXCEEDED,
                    operation=op,
                )
            if r_idx < t1_limit:
                ok_len = ln == s or ln == max_wire
            else:
                ok_len = ln == max_wire
            if not ok_len:
                raise ServalInvalidSizeError(
                    f"packets[{i}] (repair id={pid}) has length {ln}, expected "
                    f"{f'{s} or {max_wire}' if r_idx < t1_limit else max_wire}",
                    status=Status.INVALID_SIZE,
                    operation=op,
                )


def fountain_decode_block(
    k: int,
    packet_bytes: int,
    packet_ids: Iterable[int],
    packets: Iterable[Any],
    *,
    config: Optional[FountainConfig] = None,
    pool: Optional[ThreadPool] = None,
    scratch: Any = None,
) -> tuple[list[bytes], FountainDecodeStats]:
    """Stateless, borrowed zero-copy, thread-safe Mode 1 block decode (no decoder handle).

    Returns ``(source_packets, stats)``. Multiple threads may call this concurrently
    with disjoint ``scratch`` buffers (or ``scratch=None``) and an optional shared ``pool``.
    With fewer than ``k`` packets (or invalid ``k``, ``packet_bytes``, IDs, or wire lengths),
    no ``k * packet_bytes`` output slab is allocated.
    """
    op = "fountain_decode_block"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    validate_pool_arg(pool, op)
    ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
    reject_bare_buffer_as_sequence(
        packets, "packets", "use fountain_decode_block_flat_into() for a single contiguous buffer"
    )
    pkts_tuple = tuple(packets)
    if len(ids_tuple) != len(pkts_tuple):
        raise ServalInvalidArgumentError(
            f"packet_ids length ({len(ids_tuple)}) != packets length ({len(pkts_tuple)})",
            status=Status.INVALID_ARGUMENT,
            operation=op,
        )
    cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
    lib = get_library()
    c_stats = CFountainDecodeStats()
    with BufferPinSet() as pins:
        need_disjoint = scratch is not None
        in_pins = [
            pins.add_readonly(p, name=f"packets[{i}]", need_provable_disjoint=need_disjoint)
            for i, p in enumerate(pkts_tuple)
        ]
        sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
        sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
        sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
        with borrow_pool(pool, lib, op) as pool_ptr:
            max_wire = int(lib.serval_fountain_max_repair_wire_bytes(s_val)) if s_val > 0 else 0
            if (
                cnt == 0
                or k_val == 0
                or k_val > SERVAL_FOUNTAIN_MAX_K
                or s_val == 0
                or max_wire == 0
                or (c_cfg is not None and c_cfg.num_threads > SERVAL_MAX_THREADS)
            ):
                st = lib.serval_fountain_decode_block(
                    k_val, s_val, cfg_arg, None, None, None, 0, None, k_val,
                    pool_ptr, sc_ptr, sc_bytes, ctypes.byref(c_stats),
                )
                lib.check(st, op)
                raise ServalInvalidArgumentError(
                    "stateless decode reported success without packets",
                    status=Status.INVALID_ARGUMENT,
                    operation=op,
                )
            _validate_packet_rows_stateless(lib, op, k_val, s_val, max_wire, ids_tuple, in_pins)
            if sc_pin is not None:
                pins.check_disjoint()
            ids_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple)
            in_addrs = alloc_ctypes_array(ctypes.c_void_p, cnt, op, [p.c_addr for p in in_pins])
            in_arg = _scratch_arg(in_addrs, U8_PTR_PTR)
            in_lens = alloc_ctypes_array(ctypes.c_size_t, cnt, op, [p.nbytes for p in in_pins])
            slab: Optional[bytearray] = None
            with BufferPinSet() as out_pins:
                if cnt < k_val:
                    # Cannot decode: K NULL outputs let C report exact error without a K*S slab.
                    out_addrs = alloc_ctypes_array(ctypes.c_void_p, k_val, op)
                else:
                    slab = alloc_bytearray(k_val * s_val, op)
                    base = out_pins.add_writable(slab, name="slab").c_addr
                    out_addrs = alloc_ctypes_array(
                        ctypes.c_void_p,
                        k_val,
                        op,
                        range(base, base + k_val * s_val, s_val),
                    )
                out_arg = _scratch_arg(out_addrs, U8_PTR_PTR)
                st = lib.serval_fountain_decode_block(
                    k_val, s_val, cfg_arg, ids_arr, in_arg, in_lens, cnt, out_arg, k_val,
                    pool_ptr, sc_ptr, sc_bytes, ctypes.byref(c_stats),
                )
                lib.check(st, op)
            if slab is None:
                raise ServalInvalidArgumentError(
                    "stateless decode reported success without outputs",
                    status=Status.INVALID_ARGUMENT,
                    operation=op,
                )
            mv = memoryview(slab)
            try:
                rows = [bytes(mv[i * s_val : (i + 1) * s_val]) for i in range(k_val)]
            finally:
                mv.release()
            return rows, FountainDecodeStats._from_c(c_stats)


def fountain_decode_block_into(
    k: int,
    packet_bytes: int,
    packet_ids: Iterable[int],
    packets: Iterable[Any],
    outputs: Iterable[Any],
    *,
    config: Optional[FountainConfig] = None,
    pool: Optional[ThreadPool] = None,
    scratch: Any = None,
) -> FountainDecodeStats:
    """Stateless, borrowed zero-copy, thread-safe Mode 1 block decode into ``outputs``.

    Surviving source slots in ``outputs`` may be ``None`` to skip copying; lost source
    slots must be writable buffers of at least ``packet_bytes`` bytes, pairwise disjoint,
    and disjoint from all inputs and optional ``scratch``. Returns :class:`FountainDecodeStats`.
    """
    op = "fountain_decode_block_into"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    validate_pool_arg(pool, op)
    ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
    reject_bare_buffer_as_sequence(
        packets, "packets", "use fountain_decode_block_flat_into() for a single contiguous buffer"
    )
    pkts_tuple = tuple(packets)
    if len(ids_tuple) != len(pkts_tuple):
        raise ServalInvalidArgumentError(
            f"packet_ids length ({len(ids_tuple)}) != packets length ({len(pkts_tuple)})",
            status=Status.INVALID_ARGUMENT,
            operation=op,
        )
    cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
    reject_bare_buffer_as_sequence(
        outputs, "outputs", "use fountain_decode_block_flat_into() for a single contiguous buffer"
    )
    out_tuple = tuple(outputs)
    out_cnt = check_uint32(len(out_tuple), "len(outputs)")
    lib = get_library()
    c_stats = CFountainDecodeStats()
    with BufferPinSet() as pins:
        if cnt == 0:
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with borrow_pool(pool, lib, op) as pool_ptr:
                st = lib.serval_fountain_decode_block(
                    k_val, s_val, cfg_arg, None, None, None, 0, None, out_cnt,
                    pool_ptr, sc_ptr, sc_bytes, ctypes.byref(c_stats),
                )
                lib.check(st, op)
            return FountainDecodeStats._from_c(c_stats)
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
        sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
        sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
        sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
        with borrow_pool(pool, lib, op) as pool_ptr:
            max_wire = int(lib.serval_fountain_max_repair_wire_bytes(s_val)) if s_val > 0 else 0
            if (
                k_val == 0
                or k_val > SERVAL_FOUNTAIN_MAX_K
                or s_val == 0
                or max_wire == 0
                or (c_cfg is not None and c_cfg.num_threads > SERVAL_MAX_THREADS)
                or out_cnt != k_val
            ):
                st = lib.serval_fountain_decode_block(
                    k_val, s_val, cfg_arg, None, None, None, cnt, None, out_cnt,
                    pool_ptr, sc_ptr, sc_bytes, ctypes.byref(c_stats),
                )
                lib.check(st, op)
            _validate_packet_rows_stateless(lib, op, k_val, s_val, max_wire, ids_tuple, in_pins)
            raw_out: list[Optional[int]] = []
            for i, pin in enumerate(out_slot_pins):
                if pin is None:
                    raw_out.append(None)
                else:
                    if pin.nbytes < s_val:
                        raise ServalInvalidSizeError(
                            f"outputs[{i}] has capacity {pin.nbytes}, need at least {s_val}",
                            status=Status.INVALID_SIZE,
                            operation=op,
                        )
                    raw_out.append(pin.c_addr)
            pins.check_disjoint()
            ids_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple)
            in_addrs = alloc_ctypes_array(ctypes.c_void_p, cnt, op, [p.c_addr for p in in_pins])
            in_arg = _scratch_arg(in_addrs, U8_PTR_PTR)
            in_lens = alloc_ctypes_array(ctypes.c_size_t, cnt, op, [p.nbytes for p in in_pins])
            out_addrs = alloc_ctypes_array(ctypes.c_void_p, out_cnt, op, raw_out)
            out_arg = _scratch_arg(out_addrs, U8_PTR_PTR)
            st = lib.serval_fountain_decode_block(
                k_val, s_val, cfg_arg, ids_arr, in_arg, in_lens, cnt, out_arg, out_cnt,
                pool_ptr, sc_ptr, sc_bytes, ctypes.byref(c_stats),
            )
            lib.check(st, op)
    return FountainDecodeStats._from_c(c_stats)


def fountain_decode_block_flat_into(
    k: int,
    packet_bytes: int,
    packet_ids: Iterable[int],
    packets_flat: Any,
    out_flat: Any,
    *,
    in_row_stride: int = 0,
    out_row_stride: int = 0,
    packet_lens: Optional[Iterable[int]] = None,
    config: Optional[FountainConfig] = None,
    pool: Optional[ThreadPool] = None,
    scratch: Any = None,
) -> FountainDecodeStats:
    """Stateless, borrowed zero-copy, thread-safe contiguous Mode 1 block decode.

    Decodes from one contiguous input slab ``packets_flat`` into one contiguous output slab
    ``out_flat`` and returns :class:`FountainDecodeStats`. ``in_row_stride == 0`` defaults
    to ``align_up(packet_bytes, 4)``; ``out_row_stride == 0`` defaults to ``packet_bytes``.
    """
    op = "fountain_decode_block_flat_into"
    k_val = check_uint32(k, "k")
    s_val = check_size(packet_bytes, "packet_bytes")
    if config is not None and not isinstance(config, FountainConfig):
        raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
    c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
    cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
    validate_pool_arg(pool, op)
    ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
    cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
    in_stride = check_size(in_row_stride, "in_row_stride")
    out_stride = check_size(out_row_stride, "out_row_stride")
    lens_tuple: Optional[tuple[int, ...]] = None
    if packet_lens is not None:
        lens_tuple = check_size_tuple(packet_lens, "packet_lens[i]")
        if len(lens_tuple) != cnt:
            raise ServalInvalidArgumentError(
                f"packet_lens length ({len(lens_tuple)}) != packet_ids length ({cnt})",
                status=Status.INVALID_ARGUMENT,
                operation=op,
            )
    lib = get_library()
    c_stats = CFountainDecodeStats()
    with BufferPinSet() as pins:
        sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
        sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
        sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
        max_wire = int(lib.serval_fountain_max_repair_wire_bytes(s_val)) if s_val > 0 else 0
        if (
            cnt == 0
            or k_val == 0
            or k_val > SERVAL_FOUNTAIN_MAX_K
            or s_val == 0
            or max_wire == 0
            or (c_cfg is not None and c_cfg.num_threads > SERVAL_MAX_THREADS)
        ):
            with borrow_pool(pool, lib, op) as pool_ptr:
                st = lib.serval_fountain_decode_block_contiguous(
                    k_val, s_val, cfg_arg, None, None, 0, in_stride, None, 0,
                    None, 0, out_stride, pool_ptr, sc_ptr, sc_bytes, ctypes.byref(c_stats),
                )
                lib.check(st, op)
            return FountainDecodeStats._from_c(c_stats)
        eff_in_stride = max_wire if in_stride == 0 else in_stride
        eff_out_stride = s_val if out_stride == 0 else out_stride
        out_pin = pins.add_writable(out_flat, name="out_flat")
        out_required = (k_val - 1) * eff_out_stride + s_val
        if eff_out_stride < s_val or eff_in_stride == 0 or out_required > SIZE_MAX or out_pin.nbytes < out_required:
            raise ServalInvalidSizeError(
                f"out_flat too small or misstrided ({out_pin.nbytes} B) for {k_val} rows "
                f"with stride {eff_out_stride} B (S={s_val})",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        in_pin = pins.add_readonly(packets_flat, name="packets_flat", need_provable_disjoint=True)
        last_len = (
            lens_tuple[-1]
            if lens_tuple is not None
            else int(lib.serval_fountain_packet_wire_bytes(s_val, k_val, ids_tuple[-1]))
        )
        in_used = (cnt - 1) * eff_in_stride + last_len
        out_overlaps_sc = (
            sc_pin is not None
            and sc_bytes > 0
            and out_required > 0
            and out_pin.addr < sc_pin.addr + sc_bytes
            and sc_pin.addr < out_pin.addr + out_required
        )
        in_overlaps_out = (
            in_used > 0
            and out_required > 0
            and in_pin.addr < out_pin.addr + out_required
            and out_pin.addr < in_pin.addr + in_used
        )
        in_overlaps_sc = (
            sc_pin is not None
            and sc_bytes > 0
            and in_used > 0
            and in_pin.addr < sc_pin.addr + sc_bytes
            and sc_pin.addr < in_pin.addr + in_used
        )
        unprovable = in_used > 0 and (out_required > 0 or sc_bytes > 0) and not in_pin.disjoint_provable
        if out_overlaps_sc or in_overlaps_out or in_overlaps_sc or unprovable:
            _validate_flat_rows_stateless(
                lib, op, k_val, s_val, ids_tuple, lens_tuple, in_pin.nbytes, eff_in_stride
            )
            if unprovable:
                raise ValueError(
                    "cannot verify disjointness of read-only input from writable buffers "
                    "on this Python runtime"
                )
            raise ValueError("input, output, and scratch buffers must not overlap")
        ids_arr = alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple)
        lens_arr = (
            alloc_ctypes_array(ctypes.c_size_t, cnt, op, lens_tuple)
            if lens_tuple is not None
            else None
        )
        with borrow_pool(pool, lib, op) as pool_ptr:
            st = lib.serval_fountain_decode_block_contiguous(
                k_val, s_val, cfg_arg, ids_arr, in_pin.ptr, in_pin.nbytes, in_stride,
                lens_arr, cnt, out_pin.ptr, out_pin.nbytes, out_stride,
                pool_ptr, sc_ptr, sc_bytes, ctypes.byref(c_stats),
            )
            lib.check(st, op)
    return FountainDecodeStats._from_c(c_stats)


# ============================================================================
# Mode 1: Immutable Shared Multi-Stripe Decode Plan (Wave D 7.5a)
# ============================================================================


class FountainDecodePlan(NativeHandle):
    """Immutable S-independent scalar Mode 1 decode plan shared lock-free across stripes/threads.

    Precomputes the erasure geometry and scalar factors once for ``(k, packet_ids)``,
    then decodes any number of lockstep stripes (potentially with different ``packet_bytes``)
    concurrently across threads with zero external locks (shared read lock, GIL released in C),
    provided each concurrent call's writable output and ``scratch`` buffers are disjoint from
    every peer call's writable buffers and active inputs (optional shared :class:`ThreadPool`).
    """

    def __init__(
        self,
        k: int,
        packet_ids: Iterable[int],
        *,
        config: Optional[FountainConfig] = None,
        pool: Optional[ThreadPool] = None,
        init_scratch: Any = None,
    ) -> None:
        self._begin_init()
        op = "FountainDecodePlan.__init__"
        k_val = check_uint32(k, "k")
        ids_tuple = check_uint32_tuple(packet_ids, "packet_ids[i]")
        cnt = check_uint32(len(ids_tuple), "len(packet_ids)")
        if config is not None and not isinstance(config, FountainConfig):
            raise TypeError(f"config must be FountainConfig or None (not {type(config).__name__})")
        c_cfg = _private_cfg_copy(config.to_c()) if config is not None else None
        cfg_arg = ctypes.byref(c_cfg) if c_cfg is not None else None
        validate_pool_arg(pool, op)
        lib = get_library()
        require_extension_group(lib, "fountain_decode_plan", _EXT_FOUNTAIN_DECODE_PLAN, op)
        self._k: int = k_val
        self._input_packet_count: int = cnt
        self._packet_ids: tuple[int, ...] = ids_tuple
        self._src_present: frozenset[int] = frozenset(pid for pid in ids_tuple if pid < k_val)
        ids_arr = (
            alloc_ctypes_array(ctypes.c_uint32, cnt, op, ids_tuple)
            if cnt > 0
            else _EMPTY_U32_SENTINEL
        )
        try:
            with BufferPinSet() as sc_pins:
                sc_pin = (
                    sc_pins.add_writable(init_scratch, name="init_scratch")
                    if init_scratch is not None
                    else None
                )
                sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
                sc_bytes = sc_pin.nbytes if sc_pin is not None else 0

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    with borrow_pool(pool, lib, op) as pool_ptr:
                        return int(
                            lib.serval_fountain_decode_plan_create(
                                k_val,
                                ids_arr,
                                cnt,
                                cfg_arg,
                                pool_ptr,
                                sc_ptr,
                                sc_bytes,
                                ctypes.byref(out_ptr),
                            )
                        )

                self._create_handle(
                    lib,
                    lib.serval_fountain_decode_plan_destroy,
                    "FountainDecodePlan",
                    op,
                    create_fn,
                    shared_lock=True,
                    handle_kind=HANDLE_KIND_FOUNTAIN_DECODE_PLAN,
                )
        except BaseException:
            st = NativeHandle._state_or_none(self)
            if st is not None and st.slot is not None:
                # Eagerly close any native handle installed before an exception during
                # BufferPinSet teardown so a retained traceback cannot keep it alive.
                self.close()
            else:
                self._packet_ids = ()
                self._src_present = frozenset()
            raise

    def _on_closed_locked(self) -> None:
        self._packet_ids = ()
        self._src_present = frozenset()

    @staticmethod
    def workspace_bytes(
        k: int,
        packet_ids: Iterable[int],
        *,
        config: Optional[FountainConfig] = None,
    ) -> int:
        """Return persistent scalar plan workspace bytes, or ``0`` if invalid."""
        return fountain_decode_plan_workspace_bytes(k, packet_ids, config=config)

    @staticmethod
    def init_scratch_bytes(
        k: int,
        packet_ids: Iterable[int],
        *,
        config: Optional[FountainConfig] = None,
        max_threads: int = 1,
    ) -> int:
        """Return external init scratch bytes for :class:`FountainDecodePlan`, or ``0`` if invalid."""
        return fountain_decode_plan_init_scratch_bytes(
            k, packet_ids, config=config, max_threads=max_threads
        )

    @staticmethod
    def stripe_scratch_bytes(
        k: int,
        packet_bytes: int,
        *,
        packet_count: int = 0,
        config: Optional[FountainConfig] = None,
        max_threads: int = 1,
    ) -> int:
        """Return conservative pre-create stripe scratch upper bound (pass ``packet_count >= actual_packet_count`` when ``> k``), or ``0`` if invalid."""
        return fountain_decode_plan_stripe_scratch_bytes(
            k, packet_bytes, packet_count=packet_count, config=config, max_threads=max_threads
        )

    def plan_stripe_scratch_bytes(
        self,
        packet_bytes: int,
        *,
        max_threads: int = 1,
    ) -> int:
        """Return tight plan-specific stripe scratch bytes for this plan (``<= stripe_scratch_bytes``)."""
        op = "FountainDecodePlan.plan_stripe_scratch_bytes"
        s_val = check_size(packet_bytes, "packet_bytes")
        threads = check_uint32(max_threads, "max_threads")
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return int(
                state.lib.serval_fountain_decode_plan_plan_stripe_scratch_bytes(
                    ptr, s_val, threads
                )
            )

    @overload
    def decode_stripe(
        self,
        packet_bytes: int,
        packets: Iterable[Any],
        *,
        outputs: None = None,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> tuple[list[bytes], FountainDecodeStats]: ...

    @overload
    def decode_stripe(
        self,
        packet_bytes: int,
        packets: Iterable[Any],
        *,
        outputs: Iterable[Any],
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> FountainDecodeStats: ...

    def decode_stripe(
        self,
        packet_bytes: int,
        packets: Iterable[Any],
        *,
        outputs: Optional[Iterable[Any]] = None,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> Union[tuple[list[bytes], FountainDecodeStats], FountainDecodeStats]:
        """Concurrently decode one stripe using this precomputed plan.

        When ``outputs`` is ``None`` (default), allocates and returns
        ``(source_packets, stats)``. When ``outputs`` is provided, writes zero-copy
        into ``outputs`` (accepting ``None`` for surviving source slots) and returns
        :class:`FountainDecodeStats`.
        """
        if outputs is not None:
            return self.decode_stripe_into(
                packet_bytes, packets, outputs, pool=pool, scratch=scratch
            )
        op = "FountainDecodePlan.decode_stripe"
        state = _fplan_open(self, op)
        s_val = check_size(packet_bytes, "packet_bytes")
        validate_pool_arg(pool, op)
        reject_bare_buffer_as_sequence(
            packets,
            "packets",
            "use decode_stripe_contiguous() for a single contiguous buffer",
        )
        pkts_tuple = tuple(packets)
        cnt = check_uint32(len(pkts_tuple), "len(packets)")
        c_stats = CFountainDecodeStats()
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            in_cnt_pre = int(state.lib.serval_fountain_decode_plan_input_packet_count(ptr))
            max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s_val)) if s_val > 0 else 0
        if s_val == 0 or max_wire == 0:
            raise ServalInvalidSizeError(
                f"invalid packet_bytes ({s_val}) for stripe decode",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        if cnt != in_cnt_pre:
            raise ServalInvalidSizeError(
                f"expected {in_cnt_pre} packets matching plan, got {cnt}",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        with BufferPinSet() as pins:
            need_disjoint = scratch is not None
            in_pins = [
                pins.add_readonly(p, name=f"packets[{i}]", need_provable_disjoint=need_disjoint)
                for i, p in enumerate(pkts_tuple)
            ]
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fplan_ptr_locked(self, op)
                k = self._k
                ids_tuple = self._packet_ids
                _validate_packet_rows_stateless(
                    state.lib, op, k, s_val, max_wire, ids_tuple, in_pins
                )
                if sc_pin is not None:
                    pins.check_disjoint()
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    in_addrs = alloc_ctypes_array(
                        ctypes.c_void_p, cnt, op, [p.c_addr for p in in_pins]
                    )
                    in_arg = _scratch_arg(in_addrs, U8_PTR_PTR)
                    in_lens = alloc_ctypes_array(
                        ctypes.c_size_t, cnt, op, [p.nbytes for p in in_pins]
                    )
                    slab = alloc_bytearray(k * s_val, op)
                    with BufferPinSet() as out_pins:
                        base = out_pins.add_writable(slab, name="slab").c_addr
                        out_addrs = alloc_ctypes_array(
                            ctypes.c_void_p,
                            k,
                            op,
                            range(base, base + k * s_val, s_val),
                        )
                        out_arg = _scratch_arg(out_addrs, U8_PTR_PTR)
                        st = state.lib.serval_fountain_decode_plan_decode_stripe(
                            ptr,
                            s_val,
                            in_arg,
                            in_lens,
                            cnt,
                            out_arg,
                            k,
                            pool_ptr,
                            sc_ptr,
                            sc_bytes,
                            ctypes.byref(c_stats),
                        )
                        state.lib.check(st, op)
        mv = memoryview(slab)
        try:
            rows = [bytes(mv[i * s_val : (i + 1) * s_val]) for i in range(k)]
        finally:
            mv.release()
        return rows, FountainDecodeStats._from_c(c_stats)

    def decode_stripe_into(
        self,
        packet_bytes: int,
        packets: Iterable[Any],
        outputs: Iterable[Any],
        *,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> FountainDecodeStats:
        """Concurrently decode one stripe zero-copy into ``outputs`` (``None`` allowed for surviving sources)."""
        op = "FountainDecodePlan.decode_stripe_into"
        state = _fplan_open(self, op)
        s_val = check_size(packet_bytes, "packet_bytes")
        validate_pool_arg(pool, op)
        reject_bare_buffer_as_sequence(
            packets,
            "packets",
            "use decode_stripe_contiguous() for a single contiguous buffer",
        )
        pkts_tuple = tuple(packets)
        cnt = check_uint32(len(pkts_tuple), "len(packets)")
        reject_bare_buffer_as_sequence(
            outputs,
            "outputs",
            "use decode_stripe_contiguous() for a single contiguous buffer",
        )
        out_tuple = tuple(outputs)
        out_cnt = check_uint32(len(out_tuple), "len(outputs)")
        c_stats = CFountainDecodeStats()
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            k_pre = int(state.lib.serval_fountain_decode_plan_source_count(ptr))
            in_cnt_pre = int(state.lib.serval_fountain_decode_plan_input_packet_count(ptr))
            max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s_val)) if s_val > 0 else 0
        if s_val == 0 or max_wire == 0:
            raise ServalInvalidSizeError(
                f"invalid packet_bytes ({s_val}) for stripe decode",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        if cnt != in_cnt_pre:
            raise ServalInvalidSizeError(
                f"expected {in_cnt_pre} packets matching plan, got {cnt}",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        if out_cnt != k_pre:
            raise ServalInvalidSizeError(
                f"expected {k_pre} output buffers, got {out_cnt}",
                status=Status.INVALID_SIZE,
                operation=op,
            )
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
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            with state.shared_lock():
                ptr = _fplan_ptr_locked(self, op)
                k = self._k
                ids_tuple = self._packet_ids
                src_present = self._src_present
                _validate_packet_rows_stateless(
                    state.lib, op, k, s_val, max_wire, ids_tuple, in_pins
                )
                raw_out: list[Optional[int]] = []
                for i, pin in enumerate(out_slot_pins):
                    if pin is None:
                        if i not in src_present:
                            raise ServalInvalidArgumentError(
                                f"outputs[{i}] cannot be None for lost source packet {i}",
                                status=Status.INVALID_ARGUMENT,
                                operation=op,
                            )
                        raw_out.append(None)
                    else:
                        if pin.nbytes < s_val:
                            raise ServalInvalidSizeError(
                                f"outputs[{i}] has capacity {pin.nbytes}, need at least {s_val}",
                                status=Status.INVALID_SIZE,
                                operation=op,
                            )
                        raw_out.append(pin.c_addr)
                pins.check_disjoint()
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    in_addrs = alloc_ctypes_array(
                        ctypes.c_void_p, cnt, op, [p.c_addr for p in in_pins]
                    )
                    in_arg = _scratch_arg(in_addrs, U8_PTR_PTR)
                    in_lens = alloc_ctypes_array(
                        ctypes.c_size_t, cnt, op, [p.nbytes for p in in_pins]
                    )
                    out_addrs = alloc_ctypes_array(ctypes.c_void_p, out_cnt, op, raw_out)
                    out_arg = _scratch_arg(out_addrs, U8_PTR_PTR)
                    st = state.lib.serval_fountain_decode_plan_decode_stripe(
                        ptr,
                        s_val,
                        in_arg,
                        in_lens,
                        cnt,
                        out_arg,
                        out_cnt,
                        pool_ptr,
                        sc_ptr,
                        sc_bytes,
                        ctypes.byref(c_stats),
                    )
                    state.lib.check(st, op)
        return FountainDecodeStats._from_c(c_stats)

    def decode_stripe_contiguous(
        self,
        packet_bytes: int,
        packets_flat: Any,
        out_flat: Any,
        *,
        in_row_stride: int = 0,
        out_row_stride: int = 0,
        packet_lens: Optional[Iterable[int]] = None,
        packet_count: Optional[int] = None,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> FountainDecodeStats:
        """Concurrently decode one contiguous stripe zero-copy into contiguous ``out_flat``."""
        op = "FountainDecodePlan.decode_stripe_contiguous"
        state = _fplan_open(self, op)
        s_val = check_size(packet_bytes, "packet_bytes")
        in_stride = check_size(in_row_stride, "in_row_stride")
        out_stride = check_size(out_row_stride, "out_row_stride")
        pkt_cnt_arg = (
            check_uint32(packet_count, "packet_count") if packet_count is not None else None
        )
        lens_tuple: Optional[tuple[int, ...]] = (
            check_size_tuple(packet_lens, "packet_lens[i]") if packet_lens is not None else None
        )
        validate_pool_arg(pool, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            k_pre = int(state.lib.serval_fountain_decode_plan_source_count(ptr))
            in_cnt_pre = int(state.lib.serval_fountain_decode_plan_input_packet_count(ptr))
            max_wire = int(state.lib.serval_fountain_max_repair_wire_bytes(s_val)) if s_val > 0 else 0
        if s_val == 0 or max_wire == 0:
            raise ServalInvalidSizeError(
                f"invalid packet_bytes ({s_val}) for stripe decode",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        cnt = in_cnt_pre if pkt_cnt_arg is None else pkt_cnt_arg
        if cnt != in_cnt_pre:
            raise ServalInvalidSizeError(
                f"expected packet_count == {in_cnt_pre} matching plan, got {cnt}",
                status=Status.INVALID_SIZE,
                operation=op,
            )
        if lens_tuple is not None and len(lens_tuple) != cnt:
            raise ServalInvalidArgumentError(
                f"packet_lens length ({len(lens_tuple)}) != plan input_packet_count ({cnt})",
                status=Status.INVALID_ARGUMENT,
                operation=op,
            )
        eff_in_stride = max_wire if in_stride == 0 else in_stride
        eff_out_stride = s_val if out_stride == 0 else out_stride
        out_required = (k_pre - 1) * eff_out_stride + s_val
        c_stats = CFountainDecodeStats()
        with BufferPinSet() as pins:
            out_pin = pins.add_writable(out_flat, name="out_flat")
            if (
                eff_out_stride < s_val
                or eff_in_stride == 0
                or out_required > SIZE_MAX
                or out_pin.nbytes < out_required
            ):
                raise ServalInvalidSizeError(
                    f"out_flat too small or misstrided ({out_pin.nbytes} B) for {k_pre} rows "
                    f"with stride {eff_out_stride} B (S={s_val})",
                    status=Status.INVALID_SIZE,
                    operation=op,
                )
            sc_pin = pins.add_writable(scratch, name="scratch") if scratch is not None else None
            sc_ptr = ctypes.c_void_p(sc_pin.c_addr) if sc_pin is not None else None
            sc_bytes = sc_pin.nbytes if sc_pin is not None else 0
            in_pin = pins.add_readonly(
                packets_flat, name="packets_flat", need_provable_disjoint=True
            )
            with state.shared_lock():
                ptr = _fplan_ptr_locked(self, op)
                k = self._k
                ids_tuple = self._packet_ids
                last_len = (
                    lens_tuple[-1]
                    if lens_tuple is not None
                    else int(state.lib.serval_fountain_packet_wire_bytes(s_val, k, ids_tuple[-1]))
                )
                in_used = (cnt - 1) * eff_in_stride + last_len
                out_overlaps_sc = (
                    sc_pin is not None
                    and sc_bytes > 0
                    and out_required > 0
                    and out_pin.addr < sc_pin.addr + sc_bytes
                    and sc_pin.addr < out_pin.addr + out_required
                )
                in_overlaps_out = (
                    in_used > 0
                    and out_required > 0
                    and in_pin.addr < out_pin.addr + out_required
                    and out_pin.addr < in_pin.addr + in_used
                )
                in_overlaps_sc = (
                    sc_pin is not None
                    and sc_bytes > 0
                    and in_used > 0
                    and in_pin.addr < sc_pin.addr + sc_bytes
                    and sc_pin.addr < in_pin.addr + in_used
                )
                unprovable = (
                    in_used > 0
                    and (out_required > 0 or sc_bytes > 0)
                    and not in_pin.disjoint_provable
                )
                if out_overlaps_sc or in_overlaps_out or in_overlaps_sc or unprovable:
                    _validate_flat_rows_stateless(
                        state.lib,
                        op,
                        k,
                        s_val,
                        ids_tuple,
                        lens_tuple,
                        in_pin.nbytes,
                        eff_in_stride,
                    )
                    if unprovable:
                        raise ValueError(
                            "cannot verify disjointness of read-only input from writable buffers "
                            "on this Python runtime"
                        )
                    raise ValueError("input, output, and scratch buffers must not overlap")
                with borrow_pool(pool, state.lib, op) as pool_ptr:
                    lens_arr = (
                        alloc_ctypes_array(ctypes.c_size_t, cnt, op, lens_tuple)
                        if lens_tuple is not None
                        else None
                    )
                    st = state.lib.serval_fountain_decode_plan_decode_stripe_contiguous(
                        ptr,
                        s_val,
                        in_pin.ptr,
                        in_pin.nbytes,
                        in_stride,
                        lens_arr,
                        cnt,
                        out_pin.ptr,
                        out_pin.nbytes,
                        out_stride,
                        pool_ptr,
                        sc_ptr,
                        sc_bytes,
                        ctypes.byref(c_stats),
                    )
                    state.lib.check(st, op)
        return FountainDecodeStats._from_c(c_stats)

    def decode_stripe_flat_into(
        self,
        packet_bytes: int,
        packets_flat: Any,
        out_flat: Any,
        *,
        in_row_stride: int = 0,
        out_row_stride: int = 0,
        packet_lens: Optional[Iterable[int]] = None,
        packet_count: Optional[int] = None,
        pool: Optional[ThreadPool] = None,
        scratch: Any = None,
    ) -> FountainDecodeStats:
        """Alias for :meth:`decode_stripe_contiguous` (matching ``decode_block_flat_into``)."""
        return self.decode_stripe_contiguous(
            packet_bytes,
            packets_flat,
            out_flat,
            in_row_stride=in_row_stride,
            out_row_stride=out_row_stride,
            packet_lens=packet_lens,
            packet_count=packet_count,
            pool=pool,
            scratch=scratch,
        )

    @property
    def source_count(self) -> int:
        op = "FountainDecodePlan.source_count"
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decode_plan_source_count(ptr))

    @property
    def domain_size(self) -> int:
        op = "FountainDecodePlan.domain_size"
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decode_plan_domain_size(ptr))

    @property
    def input_packet_count(self) -> int:
        op = "FountainDecodePlan.input_packet_count"
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decode_plan_input_packet_count(ptr))

    @property
    def lost_source_count(self) -> int:
        op = "FountainDecodePlan.lost_source_count"
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decode_plan_lost_source_count(ptr))

    @property
    def dense_block_count(self) -> int:
        op = "FountainDecodePlan.dense_block_count"
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decode_plan_dense_block_count(ptr))

    @property
    def sparse_repair_count(self) -> int:
        op = "FountainDecodePlan.sparse_repair_count"
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return int(state.lib.serval_fountain_decode_plan_sparse_repair_count(ptr))

    @property
    def active_tier(self) -> Tier:
        op = "FountainDecodePlan.active_tier"
        state = _fplan_state(self, op)
        with state.shared_lock():
            ptr = _fplan_ptr_locked(self, op)
            return Tier(int(state.lib.serval_fountain_decode_plan_active_tier(ptr)))

    @property
    def packet_ids(self) -> tuple[int, ...]:
        op = "FountainDecodePlan.packet_ids"
        state = _fplan_state(self, op)
        with state.shared_lock():
            _fplan_ptr_locked(self, op)
            return self._packet_ids


__all__ = [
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
]
