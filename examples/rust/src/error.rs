// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

use std::fmt;

use crate::sys;

/// Result alias returned by fallible Serval operations.
pub type Result<T> = std::result::Result<T, ServalError>;

/// Error type covering every non-`OK` `serval_status_t` and ABI mismatch condition.
///
/// `Display` is formatted purely in Rust (never invoking C FFI helpers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ServalError {
    /// Additional packets are required (e.g., `< K` packets received or empty recovery FIFO).
    NeedMorePackets,
    /// Invalid parameter, configuration field, handle state, or aliased buffer.
    InvalidArgument,
    /// Slice length, output capacity, stride, or payload size violates the wire contract.
    InvalidSize,
    /// Buffer alignment requirement was not satisfied.
    BadAlignment,
    /// Internal workspace was too small for the requested operation.
    WorkspaceTooSmall,
    /// Allocation failed: either inside the native library, or a fallible Rust-side reservation
    /// (`try_reserve_exact`) for owned results / pointer metadata failed in this crate.
    OutOfMemory,
    /// Coordinate horizon, repair count, sequence limit, or equation capacity exceeded.
    CapacityExceeded,
    /// Duplicate packet index/ID (e.g., encoder duplicate source index or decoder retained packet ID).
    DuplicatePacket,
    /// Requested feature or host ISA level is unsupported.
    Unsupported,
    /// Unexpected internal error: reported by the native library, or a Rust-side consistency
    /// check failed (e.g. a native static string was NULL / non-UTF-8, an unknown enum value was
    /// returned, or a native write count disagreed with the preallocated wire length).
    InternalError,
    /// Linked `libserval` ABI version does not match this crate's expected v1 ABI.
    AbiVersionMismatch {
        /// ABI version expected by this Rust crate.
        expected: u32,
        /// ABI version reported by `serval_abi_version()`.
        found: u32,
    },
    /// Unrecognized numeric `serval_status_t` returned by the native library.
    UnknownStatus(i32),
}

impl ServalError {
    /// Returns the corresponding numeric `serval_status_t` code (both for native errors
    /// and for equivalent Rust preflight validations), or `None` for [`Self::AbiVersionMismatch`].
    pub const fn code(&self) -> Option<i32> {
        match *self {
            Self::NeedMorePackets => Some(sys::SERVAL_STATUS_NEED_MORE_PACKETS),
            Self::InvalidArgument => Some(sys::SERVAL_STATUS_INVALID_ARGUMENT),
            Self::InvalidSize => Some(sys::SERVAL_STATUS_INVALID_SIZE),
            Self::BadAlignment => Some(sys::SERVAL_STATUS_BAD_ALIGNMENT),
            Self::WorkspaceTooSmall => Some(sys::SERVAL_STATUS_WORKSPACE_TOO_SMALL),
            Self::OutOfMemory => Some(sys::SERVAL_STATUS_OUT_OF_MEMORY),
            Self::CapacityExceeded => Some(sys::SERVAL_STATUS_CAPACITY_EXCEEDED),
            Self::DuplicatePacket => Some(sys::SERVAL_STATUS_DUPLICATE_PACKET),
            Self::Unsupported => Some(sys::SERVAL_STATUS_UNSUPPORTED),
            Self::InternalError => Some(sys::SERVAL_STATUS_INTERNAL_ERROR),
            Self::AbiVersionMismatch { .. } => None,
            Self::UnknownStatus(raw) => Some(raw),
        }
    }

    pub(crate) const fn from_status(status: sys::serval_status_t) -> Result<()> {
        match status {
            sys::SERVAL_STATUS_OK => Ok(()),
            sys::SERVAL_STATUS_NEED_MORE_PACKETS => Err(Self::NeedMorePackets),
            sys::SERVAL_STATUS_INVALID_ARGUMENT => Err(Self::InvalidArgument),
            sys::SERVAL_STATUS_INVALID_SIZE => Err(Self::InvalidSize),
            sys::SERVAL_STATUS_BAD_ALIGNMENT => Err(Self::BadAlignment),
            sys::SERVAL_STATUS_WORKSPACE_TOO_SMALL => Err(Self::WorkspaceTooSmall),
            sys::SERVAL_STATUS_OUT_OF_MEMORY => Err(Self::OutOfMemory),
            sys::SERVAL_STATUS_CAPACITY_EXCEEDED => Err(Self::CapacityExceeded),
            sys::SERVAL_STATUS_DUPLICATE_PACKET => Err(Self::DuplicatePacket),
            sys::SERVAL_STATUS_UNSUPPORTED => Err(Self::Unsupported),
            sys::SERVAL_STATUS_INTERNAL_ERROR => Err(Self::InternalError),
            other => Err(Self::UnknownStatus(other)),
        }
    }
}

impl fmt::Display for ServalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NeedMorePackets => f.write_str("serval: need more packets"),
            Self::InvalidArgument => f.write_str("serval: invalid argument"),
            Self::InvalidSize => f.write_str("serval: invalid size"),
            Self::BadAlignment => f.write_str("serval: bad alignment"),
            Self::WorkspaceTooSmall => f.write_str("serval: workspace too small"),
            Self::OutOfMemory => f.write_str("serval: out of memory"),
            Self::CapacityExceeded => f.write_str("serval: capacity exceeded"),
            Self::DuplicatePacket => f.write_str("serval: duplicate packet"),
            Self::Unsupported => f.write_str("serval: unsupported operation or ISA"),
            Self::InternalError => f.write_str("serval: internal error"),
            Self::AbiVersionMismatch { expected, found } => write!(
                f,
                "serval: C ABI version mismatch (expected {}, found {})",
                expected, found
            ),
            Self::UnknownStatus(code) => write!(f, "serval: unknown status code ({})", code),
        }
    }
}

impl std::error::Error for ServalError {}
