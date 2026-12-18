"""Serval v2 streaming FEC API (R4, R4_D5, R6_ORTHO, M2-DEC, 67B T32, and STREAM_UEP)."""

from __future__ import annotations

import ctypes
import operator
import threading
from dataclasses import dataclass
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
from ._ffi import ServalUepDecoderStats, ServalV2Options


def _check_uint(val: int, max_val: int) -> int:
    if isinstance(val, bool):
        raise ServalError(Status.INVALID_ARGUMENT)
    try:
        ival = operator.index(val)
    except TypeError as exc:
        raise ServalError(Status.INVALID_ARGUMENT) from exc
    if ival < 0 or ival > max_val:
        raise ServalError(Status.INVALID_ARGUMENT)
    return ival


def _u8(val: int) -> int:
    return _check_uint(val, 0xFF)


def _u16(val: int) -> int:
    return _check_uint(val, 0xFFFF)


def _u32(val: int) -> int:
    return _check_uint(val, 0xFFFFFFFF)


def _u64(val: int) -> int:
    return _check_uint(val, 0xFFFFFFFFFFFFFFFF)


class WireProfile(IntEnum):
    V1 = 0
    V2_STREAM_R4 = 1
    V2_STREAM_T32 = 2
    V2_STREAM_T64 = 100
    V2_STREAM_UEP = 101


def wire_profile_name(profile: WireProfile) -> str:
    return _cstr(_LIB.serval_wire_profile_name(_u32(profile)), "unknown")


class V2CodingLaw(IntEnum):
    DEFAULT = 0
    R4_D5 = 2
    R6_ORTHO = 3
    UEP_2TIER_EGS = 10
    UEP_3TIER_EGS = 11
    UEP_GF8_NORM_CAUCHY = 12
    UEP_GF16_CAUCHY = 13
    UEP_GF8_SR_COHORT = 14


class V2Flags(IntFlag):
    NONE = 0
    LAZY_FULL_SCAN = 1 << 2
    REF_SHAKE128 = 1 << 3
    M2_LAZY_HORIZON = 1 << 5
    UEP_PREFIX_TIER = 1 << 6
    UEP_STRICT_KNOWN_CHECK = 1 << 7
    UEP_SEPARATE_TIER = 1 << 8


class UepTier(IntEnum):
    HIGH = 0
    MID = 1
    LOW = 2


class UepDirective(IntEnum):
    DEFAULT = 0
    HIGH_ONLY = 1
    HIGH_MID = 2
    FULL = 3
    LATEST_HIGH_RUN = 4
    SCOPED_HIGH = 5
    SCOPED_HIGH_MID = 6
    SCOPED_FULL = 7


@dataclass(frozen=True)
class UepDecoderStats:
    early_out_zero_unknown: int
    dependent_repairs: int
    inconsistent_rejected: int
    poisoned_pivots_evicted: int
    late_packets_dropped: int
    delivery_overflows: int
    projected_vars: int
    schur_h_early_recoveries: int
    total_recoveries: int
    active_vars: int
    active_pivots: int
    pending_deliveries: int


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
        attempt: Optional[int] = None,
        session_epoch: Optional[int] = None,
        code_seed: Optional[bytes] = None,
        _raw_init: Optional[ServalV2Options] = None,
    ) -> None:
        if _raw_init is not None:
            raw = _raw_init
        else:
            raw = ServalV2Options()
            _check(_LIB.serval_stream_v2_config_default(ctypes.byref(raw), _u32(profile)))
        if w is not None:
            raw.w = _u32(w)
        if packet_bytes is not None:
            raw.packet_bytes = _u32(packet_bytes)
        if coding_law is not None:
            raw.coding_law = _u32(coding_law)
        if flags is not None:
            raw.flags = _u32(flags)
        if u_cap is not None:
            raw.u_cap = _u32(u_cap)
        if v_max is not None:
            raw.v_max = _u32(v_max)
        if reorder_capacity is not None:
            raw.reorder_capacity = _u32(reorder_capacity)
        if pending_capacity is not None:
            raw.pending_capacity = _u32(pending_capacity)
        if attempt is not None:
            raw.attempt = _u32(attempt)
        if session_epoch is not None:
            raw.session_epoch = _u64(session_epoch)
        if code_seed is not None:
            if len(code_seed) != 32:
                raise ServalError(Status.INVALID_SIZE)
            for i, b in enumerate(code_seed):
                raw.code_seed[i] = b
        self._raw = raw

    @classmethod
    def uep_default(
        cls,
        coding_law: V2CodingLaw = V2CodingLaw.UEP_GF8_SR_COHORT,
        *,
        w: Optional[int] = None,
        packet_bytes: Optional[int] = None,
        flags: Optional[V2Flags | int] = None,
        u_cap: Optional[int] = None,
        v_max: Optional[int] = None,
        reorder_capacity: Optional[int] = None,
        pending_capacity: Optional[int] = None,
        attempt: Optional[int] = None,
        sr_degree: Optional[int] = None,
        session_epoch: Optional[int] = None,
        code_seed: Optional[bytes] = None,
    ) -> "V2Options":
        law_u32 = _u32(coding_law)
        raw = ServalV2Options()
        _check(_LIB.serval_stream_v2_uep_config_default(ctypes.byref(raw), law_u32))
        eff_flags: Optional[int] = None
        if flags is not None:
            fl_u32 = _u32(flags)
            # Preserve UEP_SEPARATE_TIER when caller passes additive flags (e.g. UEP_STRICT_KNOWN_CHECK),
            # unless caller explicitly selects UEP_PREFIX_TIER.
            if (fl_u32 & int(V2Flags.UEP_PREFIX_TIER)) == 0:
                eff_flags = int(raw.flags) | fl_u32
            else:
                eff_flags = fl_u32
        eff_attempt = attempt
        if sr_degree is not None:
            deg_i = _u32(sr_degree)
            if law_u32 != int(V2CodingLaw.UEP_GF8_SR_COHORT) or deg_i not in (4, 6):
                raise ServalError(Status.INVALID_ARGUMENT)
            if eff_attempt is not None and _u32(eff_attempt) != deg_i:
                raise ServalError(Status.INVALID_ARGUMENT)
            eff_attempt = deg_i
        return cls(
            WireProfile.V2_STREAM_UEP,
            w=w,
            packet_bytes=packet_bytes,
            flags=eff_flags,
            u_cap=u_cap,
            v_max=v_max,
            reorder_capacity=reorder_capacity,
            pending_capacity=pending_capacity,
            attempt=eff_attempt,
            session_epoch=session_epoch,
            code_seed=code_seed,
            _raw_init=raw,
        )

    @property
    def profile(self) -> WireProfile:
        return WireProfile(int(self._raw.profile))

    @property
    def w(self) -> int:
        return int(self._raw.w)

    @property
    def packet_bytes(self) -> int:
        return int(self._raw.packet_bytes)

    @property
    def coding_law(self) -> V2CodingLaw:
        return V2CodingLaw(int(self._raw.coding_law))

    @property
    def flags(self) -> V2Flags:
        return V2Flags(int(self._raw.flags))

    @property
    def attempt(self) -> int:
        return int(self._raw.attempt)


def uep_pack_repair_ord(
    ord31: int,
    directive: UepDirective = UepDirective.DEFAULT,
    custom_span: int = 0,
    qwire_cap: int = 0,
) -> int:
    ord_i = _u32(ord31)
    dir_i = _u32(directive)
    span_i = _u8(custom_span)
    qcap_i = _u16(qwire_cap)
    out = ctypes.c_uint64(0)
    _check(
        _LIB.serval_stream_v2_uep_pack_repair_ord(
            ord_i, dir_i, span_i, qcap_i, ctypes.byref(out)
        )
    )
    return int(out.value)


def uep_repair_max_wire_bytes(options: V2Options) -> int:
    out = ctypes.c_size_t(0)
    _check(_LIB.serval_stream_v2_uep_repair_max_wire_bytes(ctypes.byref(options._raw), ctypes.byref(out)))
    return int(out.value)


def _validate_separate_tier_uep_options(options: V2Options) -> None:
    if options.profile != WireProfile.V2_STREAM_UEP:
        raise ServalError(Status.INVALID_ARGUMENT)
    fl = int(options._raw.flags)
    if (fl & int(V2Flags.UEP_SEPARATE_TIER)) == 0 or (fl & int(V2Flags.UEP_PREFIX_TIER)) != 0:
        raise ServalError(Status.INVALID_ARGUMENT)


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
        ep_i = _u64(session_epoch)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_encoder_reset(raw_ptr, ep_i))

    def add_source(self, seq: int, data: bytes | bytearray | memoryview) -> None:
        seq_i = _u64(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_encoder_add_source(raw_ptr, seq_i, ptr, n))

    def emit_repair_into(self, repair_ord: int, out_buf: bytearray | memoryview) -> int:
        ord_i = _u64(repair_ord)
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
        ord_i = _u64(repair_ord)
        if self._opts.profile == WireProfile.V2_STREAM_UEP:
            cap = uep_repair_max_wire_bytes(self._opts)
        else:
            extra = 3 if self._opts.profile == WireProfile.V2_STREAM_T32 else 0
            cap = self._opts.packet_bytes + extra
        buf = bytearray(cap)
        n = self.emit_repair_into(ord_i, buf)
        return bytes(buf[:n])


class StreamV2Decoder(_NonCopyableHandle):
    """Serval v2 streaming decoder (M2-DEC / T32 / UEP) backed by a 64B-aligned native workspace."""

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
        ep_i = _u64(session_epoch)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_decoder_reset(raw_ptr, ep_i))

    def try_add_source(self, seq: int, data: bytes | bytearray | memoryview) -> Status:
        seq_i = _u64(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(_LIB.serval_stream_v2_decoder_add_source(raw_ptr, seq_i, ptr, n))

    def add_source(self, seq: int, data: bytes | bytearray | memoryview) -> None:
        seq_i = _u64(seq)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_decoder_add_source(raw_ptr, seq_i, ptr, n))

    def try_add_repair(self, repair_ord: int, newest_seq: int, wire: bytes | bytearray | memoryview) -> Status:
        ord_i = _u64(repair_ord)
        newest_i = _u64(newest_seq)
        ptr, n, _k = _as_readable_buffer(wire)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(
                _LIB.serval_stream_v2_decoder_add_repair(raw_ptr, ord_i, newest_i, ptr, n)
            )

    def add_repair(self, repair_ord: int, newest_seq: int, wire: bytes | bytearray | memoryview) -> None:
        ord_i = _u64(repair_ord)
        newest_i = _u64(newest_seq)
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


class StreamUepEncoder(StreamV2Encoder):
    """First-class zero-copy Unequal Error Protection (STREAM_UEP) streaming encoder."""

    def __init__(self, options: V2Options) -> None:
        _validate_separate_tier_uep_options(options)
        super().__init__(options)
        self._max_wire = uep_repair_max_wire_bytes(options)

    def add_source(  # type: ignore[override]
        self, seq: int, tier: UepTier | int, data: bytes | bytearray | memoryview
    ) -> None:
        seq_i = _u64(seq)
        tier_i = _u8(tier)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_uep_encoder_add_source(raw_ptr, seq_i, tier_i, ptr, n))

    def emit_repair_into(  # type: ignore[override]
        self,
        ord31: int,
        out_buf: bytearray | memoryview,
        *,
        directive: UepDirective | int = UepDirective.DEFAULT,
        custom_span: int = 0,
        qwire_cap: int = 0,
    ) -> int:
        ord_i = _u32(ord31)
        dir_i = _u32(directive)
        span_i = _u8(custom_span)
        qcap_i = _u16(qwire_cap)
        ptr, cap, _k = _as_writable_buffer(out_buf)
        wr = ctypes.c_size_t(0)
        with self._lock:
            raw_ptr = self._ptr()
            _check(
                _LIB.serval_stream_v2_uep_encoder_emit_repair(
                    raw_ptr, ord_i, dir_i, span_i, qcap_i, ptr, cap, ctypes.byref(wr)
                )
            )
        return int(wr.value)

    def emit_repair(  # type: ignore[override]
        self,
        ord31: int,
        *,
        directive: UepDirective | int = UepDirective.DEFAULT,
        custom_span: int = 0,
        qwire_cap: int = 0,
    ) -> bytes:
        buf = bytearray(self._max_wire)
        n = self.emit_repair_into(
            ord31, buf, directive=directive, custom_span=custom_span, qwire_cap=qwire_cap
        )
        return bytes(buf[:n])


class StreamUepDecoder(StreamV2Decoder):
    """First-class zero-copy Unequal Error Protection (STREAM_UEP) streaming decoder."""

    def __init__(self, options: V2Options) -> None:
        _validate_separate_tier_uep_options(options)
        super().__init__(options)

    def try_add_source(  # type: ignore[override]
        self, seq: int, tier: UepTier | int, data: bytes | bytearray | memoryview
    ) -> Status:
        seq_i = _u64(seq)
        tier_i = _u8(tier)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(
                _LIB.serval_stream_v2_uep_decoder_add_source(raw_ptr, seq_i, tier_i, ptr, n)
            )

    def add_source(  # type: ignore[override]
        self, seq: int, tier: UepTier | int, data: bytes | bytearray | memoryview
    ) -> None:
        seq_i = _u64(seq)
        tier_i = _u8(tier)
        ptr, n, _k = _as_readable_buffer(data)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_uep_decoder_add_source(raw_ptr, seq_i, tier_i, ptr, n))

    def try_add_repair(self, ord31: int, newest_seq: int, wire: bytes | bytearray | memoryview) -> Status:
        ord_i = _u32(ord31)
        newest_i = _u64(newest_seq)
        ptr, n, _k = _as_readable_buffer(wire)
        with self._lock:
            raw_ptr = self._ptr()
            return _check_ingest(
                _LIB.serval_stream_v2_uep_decoder_add_repair(raw_ptr, ord_i, newest_i, ptr, n)
            )

    def add_repair(self, ord31: int, newest_seq: int, wire: bytes | bytearray | memoryview) -> None:
        ord_i = _u32(ord31)
        newest_i = _u64(newest_seq)
        ptr, n, _k = _as_readable_buffer(wire)
        with self._lock:
            raw_ptr = self._ptr()
            _check(_LIB.serval_stream_v2_uep_decoder_add_repair(raw_ptr, ord_i, newest_i, ptr, n))

    def pop_recovered_into(  # type: ignore[override]
        self, out_buf: bytearray | memoryview
    ) -> Optional[tuple[int, UepTier, int]]:
        ptr, cap, _k = _as_writable_buffer(out_buf)
        seq = ctypes.c_uint64(0)
        tier = ctypes.c_uint8(0)
        wr = ctypes.c_size_t(0)
        with self._lock:
            rc = _LIB.serval_stream_v2_uep_decoder_pop_recovered(
                self._ptr(), ctypes.byref(seq), ctypes.byref(tier), ptr, cap, ctypes.byref(wr)
            )
        if rc == Status.NEED_MORE_PACKETS:
            return None
        _check(rc)
        return int(seq.value), UepTier(int(tier.value)), int(wr.value)

    def pop_recovered(self) -> Optional[tuple[int, UepTier, bytes]]:  # type: ignore[override]
        buf = bytearray(self._opts.packet_bytes)
        res = self.pop_recovered_into(buf)
        if res is None:
            return None
        seq, tier, n = res
        return seq, tier, bytes(buf[:n])

    def drain_recovered(self) -> list[tuple[int, UepTier, bytes]]:  # type: ignore[override]
        items: list[tuple[int, UepTier, bytes]] = []
        while True:
            item = self.pop_recovered()
            if item is None:
                break
            items.append(item)
        return items

    def stats(self) -> UepDecoderStats:
        st = ServalUepDecoderStats()
        with self._lock:
            _check(_LIB.serval_stream_v2_uep_decoder_stats(self._ptr(), ctypes.byref(st)))
        return UepDecoderStats(
            early_out_zero_unknown=int(st.early_out_zero_unknown),
            dependent_repairs=int(st.dependent_repairs),
            inconsistent_rejected=int(st.inconsistent_rejected),
            poisoned_pivots_evicted=int(st.poisoned_pivots_evicted),
            late_packets_dropped=int(st.late_packets_dropped),
            delivery_overflows=int(st.delivery_overflows),
            projected_vars=int(st.projected_vars),
            schur_h_early_recoveries=int(st.schur_h_early_recoveries),
            total_recoveries=int(st.total_recoveries),
            active_vars=int(st.active_vars),
            active_pivots=int(st.active_pivots),
            pending_deliveries=int(st.pending_deliveries),
        )
