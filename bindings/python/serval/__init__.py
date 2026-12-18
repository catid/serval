"""Python bindings for Serval (SERVAL_1.0, 107 C99 exports) pure streaming FEC.

Supports:
  - v1 Mode 2 causal sliding-window streaming (StreamEncoder, StreamDecoder, ThreadPool,
    32B / M2-Var / F1 Short / F2 Relative framing)
  - v2 streaming (StreamV2Encoder, StreamV2Decoder, StreamUepEncoder, StreamUepDecoder for R4, R4_D5, R6_ORTHO, M2-DEC, T32, STREAM_UEP)
"""

from __future__ import annotations

import ctypes
import threading
from enum import IntEnum
from typing import Optional

from ._ffi import (
    SERVAL_C_ABI_VERSION as ABI_VERSION,
    SERVAL_MAX_THREADS as MAX_THREADS,
    SERVAL_STREAM_MAX_WINDOW as STREAM_MAX_WINDOW,
    SERVAL_STREAM_MIN_WINDOW as STREAM_MIN_WINDOW,
    SERVAL_STREAM_REPAIR_FLAG_GF32 as STREAM_REPAIR_FLAG_GF32,
    SERVAL_STREAM_REPAIR_HEADER_BYTES as STREAM_REPAIR_HEADER_BYTES,
    SERVAL_V2_ISA_AUTO as V2_ISA_AUTO,
    load_library,
)

_LIB = load_library()


class Status(IntEnum):
    OK = 0
    NEED_MORE_PACKETS = 1
    DEPENDENT_REPAIR = 2
    NEED_DRAIN = 3
    INVALID_ARGUMENT = -1
    INVALID_SIZE = -2
    BAD_ALIGNMENT = -3
    WORKSPACE_TOO_SMALL = -4
    OUT_OF_MEMORY = -5
    CAPACITY_EXCEEDED = -6
    DUPLICATE_PACKET = -7
    UNSUPPORTED = -8
    INTERNAL_ERROR = -9
    INCONSISTENT_EQUATION = -10
    EXPIRED_UNRECOVERABLE = -11
    AUTH_REQUIRED = -12

    @property
    def is_informational(self) -> bool:
        return int(self) > 0


class Tier(IntEnum):
    INVALID = 0
    TIER_8 = 1
    TIER_16 = 2
    TIER_32 = 3


class Isa(IntEnum):
    SCALAR = 0
    NEON = 1
    SSSE3 = 2
    AVX128 = 3
    AVX2 = 4
    AVX2_GFNI = 5
    AVX512 = 6
    AVX512_GFNI = 7


def _cstr(raw: Optional[bytes], fallback: str = "") -> str:
    return raw.decode("ascii") if raw else fallback


def abi_version() -> int:
    return int(_LIB.serval_abi_version())


def version_string() -> str:
    return _cstr(_LIB.serval_version_string(), "unknown")


def status_string(code: int) -> str:
    return _cstr(_LIB.serval_status_string(int(code)), "UNKNOWN")


def tier_name(tier: Tier) -> str:
    return _cstr(_LIB.serval_tier_name(int(tier)), "invalid")


def isa_name(isa: Isa) -> str:
    return _cstr(_LIB.serval_isa_name(int(isa)), "unknown")


def active_isa() -> Isa:
    return Isa(int(_LIB.serval_active_isa()))


def host_max_isa() -> Isa:
    return Isa(int(_LIB.serval_host_max_isa()))


def active_isa_name() -> str:
    return _cstr(_LIB.serval_active_isa_name(), "unknown")


def host_max_isa_name() -> str:
    return _cstr(_LIB.serval_host_max_isa_name(), "unknown")


def isa_supported(isa: Isa) -> bool:
    return bool(_LIB.serval_isa_supported(int(isa)))


class ServalError(RuntimeError):
    """Exception raised for non-OK serval_status_t status codes."""

    def __init__(self, code: int) -> None:
        self.code = int(code)
        try:
            self.status: Optional[Status] = Status(self.code)
        except ValueError:
            self.status = None
        self.name = status_string(self.code)
        super().__init__(f"{self.name} ({self.code})")


def _check(rc: int) -> None:
    if rc != Status.OK:
        raise ServalError(rc)


def _check_ingest(rc: int) -> Status:
    if rc >= 0:
        return Status(rc)
    raise ServalError(rc)


def set_forced_isa(isa: Isa) -> None:
    _check(_LIB.serval_set_forced_isa(int(isa)))


def clear_forced_isa() -> None:
    _LIB.serval_clear_forced_isa()


def has_forced_isa() -> bool:
    return bool(_LIB.serval_has_forced_isa())


def _as_readable_buffer(data: bytes | bytearray | memoryview) -> tuple[ctypes.c_void_p, int, object]:
    mv = memoryview(data)
    if not mv.c_contiguous:
        b = mv.tobytes()
        buf = (ctypes.c_uint8 * len(b)).from_buffer_copy(b)
        return ctypes.c_void_p(ctypes.addressof(buf)), len(b), buf
    n = mv.nbytes
    if n == 0:
        return ctypes.c_void_p(0), 0, mv
    if isinstance(data, bytearray):
        arr = (ctypes.c_uint8 * n).from_buffer(data)
        return ctypes.c_void_p(ctypes.addressof(arr)), n, arr
    if isinstance(data, bytes):
        return ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p), n, data
    if not mv.readonly:
        arr = (ctypes.c_uint8 * n).from_buffer(mv)
        return ctypes.c_void_p(ctypes.addressof(arr)), n, arr
    b = mv.tobytes()
    return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p), n, b


def _as_writable_buffer(buf: bytearray | memoryview) -> tuple[ctypes.c_void_p, int, object]:
    mv = memoryview(buf)
    if mv.readonly or not mv.c_contiguous:
        raise TypeError("output buffer must be a writable C-contiguous buffer")
    n = mv.nbytes
    if n == 0:
        return ctypes.c_void_p(0), 0, mv
    arr = (ctypes.c_uint8 * n).from_buffer(mv)
    return ctypes.c_void_p(ctypes.addressof(arr)), n, arr


class _NonCopyableHandle:
    """Forbids shallow/deep copying and pickling of native handle wrappers."""

    def __copy__(self) -> "_NonCopyableHandle":
        raise TypeError(f"cannot copy {type(self).__name__}")

    def __deepcopy__(self, memo: object) -> "_NonCopyableHandle":
        raise TypeError(f"cannot deepcopy {type(self).__name__}")

    def __reduce__(self) -> object:
        raise TypeError(f"cannot pickle {type(self).__name__}")


class ThreadPool(_NonCopyableHandle):
    """Reusable, intrusively reference-counted thread pool (serval_thread_pool_t)."""

    def __init__(self, num_threads: int) -> None:
        self._lock = threading.RLock()
        self._raw: Optional[int] = None
        out = ctypes.c_void_p(0)
        _check(_LIB.serval_thread_pool_create(int(num_threads), ctypes.byref(out)))
        self._raw = int(out.value or 0)

    def close(self) -> None:
        with self._lock:
            if self._raw:
                rc = _LIB.serval_thread_pool_destroy(ctypes.c_void_p(self._raw))
                if rc == Status.OK:
                    self._raw = None
                else:
                    _check(rc)

    def __enter__(self) -> "ThreadPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def num_threads(self) -> int:
        with self._lock:
            if not self._raw:
                return 0
            return int(_LIB.serval_thread_pool_num_threads(ctypes.c_void_p(self._raw)))


from .v1 import (  # noqa: E402
    ChunkSchedule,
    CompactFrame,
    CompactFrameKind,
    ParityField,
    RepairHeader,
    StreamConfig,
    StreamDecoder,
    StreamDecoderStats,
    StreamEncoder,
    repair_wire_bytes,
)
from .v2 import (  # noqa: E402
    StreamUepDecoder,
    StreamUepEncoder,
    StreamV2Decoder,
    StreamV2Encoder,
    UepDecoderStats,
    UepDirective,
    UepTier,
    V2CodingLaw,
    V2Flags,
    V2Options,
    WireProfile,
    uep_pack_repair_ord,
    uep_repair_max_wire_bytes,
    wire_profile_name,
)

__all__ = [
    "ABI_VERSION",
    "MAX_THREADS",
    "STREAM_MIN_WINDOW",
    "STREAM_MAX_WINDOW",
    "STREAM_REPAIR_FLAG_GF32",
    "STREAM_REPAIR_HEADER_BYTES",
    "V2_ISA_AUTO",
    "Status",
    "Tier",
    "Isa",
    "ServalError",
    "abi_version",
    "version_string",
    "status_string",
    "tier_name",
    "isa_name",
    "active_isa",
    "host_max_isa",
    "active_isa_name",
    "host_max_isa_name",
    "isa_supported",
    "set_forced_isa",
    "clear_forced_isa",
    "has_forced_isa",
    "ThreadPool",
    "ParityField",
    "ChunkSchedule",
    "StreamConfig",
    "repair_wire_bytes",
    "RepairHeader",
    "CompactFrameKind",
    "CompactFrame",
    "StreamDecoderStats",
    "StreamEncoder",
    "StreamDecoder",
    "WireProfile",
    "wire_profile_name",
    "V2CodingLaw",
    "V2Flags",
    "V2Options",
    "StreamV2Encoder",
    "StreamV2Decoder",
    "UepTier",
    "UepDirective",
    "UepDecoderStats",
    "uep_pack_repair_ord",
    "uep_repair_max_wire_bytes",
    "StreamUepEncoder",
    "StreamUepDecoder",
]
