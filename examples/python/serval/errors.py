# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Status codes and exception hierarchy for the Serval Python bindings."""

from __future__ import annotations

from enum import IntEnum
from typing import Optional, Union


class Status(IntEnum):
    """Status codes matching ``serval_status_t`` in ``include/serval/serval_c.h``."""

    OK = 0
    NEED_MORE_PACKETS = 1
    INVALID_ARGUMENT = -1
    INVALID_SIZE = -2
    BAD_ALIGNMENT = -3
    WORKSPACE_TOO_SMALL = -4
    OUT_OF_MEMORY = -5
    CAPACITY_EXCEEDED = -6
    DUPLICATE_PACKET = -7
    UNSUPPORTED = -8
    INTERNAL_ERROR = -9


class ServalError(Exception):
    """Base exception for all Serval codec, lifecycle, and FFI library errors."""

    def __init__(
        self,
        message: str,
        *,
        status: Optional[Union[Status, int]] = None,
        operation: str = "",
    ) -> None:
        self.status: Optional[Union[Status, int]] = status
        self.operation: str = operation
        self.message: str = message

        parts: list[str] = []
        if operation:
            parts.append(operation)
        if status is not None:
            if isinstance(status, Status):
                parts.append(f"{status.name}({int(status)})")
            else:
                parts.append(f"status={int(status)}")
        prefix = ": ".join(parts)
        full = f"{prefix}: {message}" if (prefix and message) else (prefix or message)
        super().__init__(full)


class ServalNeedMorePacketsError(ServalError):
    """Raised when more packets are required before decoding or emitting."""


class ServalInvalidArgumentError(ServalError, ValueError):
    """Raised when an invalid argument or invalid handle state is supplied."""


class ServalInvalidSizeError(ServalError, ValueError):
    """Raised when a buffer, packet, or stride size violates the codec contract."""


class ServalBadAlignmentError(ServalError, ValueError):
    """Raised when an alignment precondition fails."""


class ServalWorkspaceTooSmallError(ServalError):
    """Raised when an internal workspace is too small for the operation."""


class ServalOutOfMemoryError(ServalError, MemoryError):
    """Raised when native memory allocation fails."""


class ServalCapacityExceededError(ServalError, OverflowError):
    """Raised when a coordinate, packet ID, sequence, or table limit is exceeded."""


class ServalDuplicatePacketError(ServalError):
    """Raised when a currently retained packet ID is added again to FountainDecoder."""


class ServalUnsupportedError(ServalError, NotImplementedError):
    """Raised when an operation or ISA level is not supported on this host."""


class ServalInternalError(ServalError, RuntimeError):
    """Raised on an unexpected native internal failure."""


class ServalClosedError(ServalError, ValueError):
    """Raised when operating on an encoder or decoder handle after ``close()``."""


class ServalLibraryError(ServalError, OSError):
    """Raised when ``libserval`` cannot be located, loaded, or fails ABI check."""


_STATUS_EXCEPTION_MAP: dict[int, type[ServalError]] = {
    int(Status.NEED_MORE_PACKETS): ServalNeedMorePacketsError,
    int(Status.INVALID_ARGUMENT): ServalInvalidArgumentError,
    int(Status.INVALID_SIZE): ServalInvalidSizeError,
    int(Status.BAD_ALIGNMENT): ServalBadAlignmentError,
    int(Status.WORKSPACE_TOO_SMALL): ServalWorkspaceTooSmallError,
    int(Status.OUT_OF_MEMORY): ServalOutOfMemoryError,
    int(Status.CAPACITY_EXCEEDED): ServalCapacityExceededError,
    int(Status.DUPLICATE_PACKET): ServalDuplicatePacketError,
    int(Status.UNSUPPORTED): ServalUnsupportedError,
    int(Status.INTERNAL_ERROR): ServalInternalError,
}


def raise_for_status(status_code: int, operation: str, detail: str = "") -> None:
    """Raise a typed :class:`ServalError` if ``status_code != Status.OK``."""
    code = int(status_code)
    if code == int(Status.OK):
        return
    try:
        parsed_status: Union[Status, int] = Status(code)
    except ValueError:
        parsed_status = code
    exc_cls = _STATUS_EXCEPTION_MAP.get(code, ServalError)
    raise exc_cls(detail or f"native call failed with status {code}", status=parsed_status, operation=operation)


__all__ = [
    "Status",
    "ServalError",
    "ServalNeedMorePacketsError",
    "ServalInvalidArgumentError",
    "ServalInvalidSizeError",
    "ServalBadAlignmentError",
    "ServalWorkspaceTooSmallError",
    "ServalOutOfMemoryError",
    "ServalCapacityExceededError",
    "ServalDuplicatePacketError",
    "ServalUnsupportedError",
    "ServalInternalError",
    "ServalClosedError",
    "ServalLibraryError",
    "raise_for_status",
]
