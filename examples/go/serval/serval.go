// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

// Package serval provides idiomatic, memory-safe Go (cgo) bindings for the
// Serval (cheetah-rateless) erasure coding library:
//
//   - Mode 1 (FountainEncoder / FountainDecoder): Horizon-free exact-MDS block
//     fountain coding across a 2^32 coordinate space with zero reception overhead.
//   - Mode 2 (StreamEncoder / StreamDecoder): Zero-delay causal sliding-window
//     streaming erasure coding with poll-based causal recovery.
//
// # Concurrency, Lifetime & Thread-Count Independence
//
// Each handle wraps a private heap-allocated state with an internal mutex so
// accidental concurrent calls or value-copied handles cannot cause data races,
// double-frees, or use-after-free bugs. Callers should still call Close()
// deterministically (for example via defer) rather than relying solely on the
// runtime.SetFinalizer safety net.
//
// For parallel throughput across goroutines, use separate encoder/decoder
// handles per goroutine and/or configure each handle's independent NumThreads
// option. Encoder and decoder thread counts are completely independent
// (T_enc != T_dec): wire packets are bit-identical regardless of thread count.
//
// # Build & Link Modes
//
// By default (no build tags), package serval links against the shared library
// in ../../../build-verify (with matching rpath on Linux/Darwin). Mutually
// exclusive build tags select a single repository link source:
//
//   - default (no tags):                  shared library in build-verify/
//   - -tags serval_build:                 shared library in build/
//   - -tags serval_static:                static archives in build-verify/
//   - -tags "serval_static serval_build": static archives in build/
//   - -tags serval_custom_cgo:            no repo flags; use CGO_CFLAGS/CGO_LDFLAGS
//
// Note that -tags serval_custom_cgo always takes precedence over serval_build
// and serval_static.
package serval

/*
#include <serval/serval_c.h>
#if SERVAL_C_ABI_VERSION != 1u
#error "serval Go bindings require SERVAL_C_ABI_VERSION == 1"
#endif
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"unsafe"
)

// Global ABI and codec constants matching include/serval/serval_c.h (ABI v1).
const (
	// ExpectedABIVersion is the C ABI version supported by this Go package.
	ExpectedABIVersion uint32 = 1

	VersionMajor uint32 = C.SERVAL_VERSION_MAJOR
	VersionMinor uint32 = C.SERVAL_VERSION_MINOR
	VersionPatch uint32 = C.SERVAL_VERSION_PATCH
	MaxThreads   uint32 = C.SERVAL_MAX_THREADS

	FountainMaxK                       uint32 = C.SERVAL_FOUNTAIN_MAX_K
	FountainAutoThreshold              uint32 = C.SERVAL_FOUNTAIN_AUTO_THRESHOLD
	FountainInvalidCoord               uint64 = C.SERVAL_FOUNTAIN_INVALID_COORD
	FountainHeaderBytes                int    = int(C.SERVAL_FOUNTAIN_HEADER_BYTES)
	FountainHeaderCompactMinBytes      int    = int(C.SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES)
	FountainHeaderCompactMaxBytes      int    = int(C.SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES)
	FountainHeaderSessionID4Bytes      int    = int(C.SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES)
	FountainHeaderSessionBlk16ID4Bytes int    = int(C.SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES)
	FountainHeaderSessionBlk32ID4Bytes int    = int(C.SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES)

	StreamMinWindow                  uint32 = C.SERVAL_STREAM_MIN_WINDOW
	StreamMaxWindow                  uint32 = C.SERVAL_STREAM_MAX_WINDOW
	StreamMinChunkSize               uint32 = C.SERVAL_STREAM_MIN_CHUNK_SIZE
	StreamMaxChunkSize               uint32 = C.SERVAL_STREAM_MAX_CHUNK_SIZE
	StreamMaxActiveRepairs           uint32 = C.SERVAL_STREAM_MAX_ACTIVE_REPAIRS
	StreamRepairFlagGF32             uint16 = C.SERVAL_STREAM_REPAIR_FLAG_GF32
	StreamRepairHeaderBytes          int    = int(C.SERVAL_STREAM_REPAIR_HEADER_BYTES)
	StreamHeaderCompactMinBytes      int    = int(C.SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES)
	StreamHeaderCompactMaxBytes      int    = int(C.SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES)
	StreamFrameCompactMinBytes       int    = int(C.SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES)
	StreamFrameCompactMaxBytes       int    = int(C.SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES)
	StreamHeaderRelativeGF16Bytes    int    = int(C.SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES)
	StreamHeaderRelativeGF32Bytes    int    = int(C.SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES)
	StreamHeaderRelativeMaxSpan      uint64 = C.SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN
	StreamFrameShortMinBytes         int    = int(C.SERVAL_STREAM_FRAME_SHORT_MIN_BYTES)
	StreamFrameShortMinRepairBytes   int    = int(C.SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES)
	StreamFrameShortMaxBytes         int    = int(C.SERVAL_STREAM_FRAME_SHORT_MAX_BYTES)
	StreamFrameShortMaxWindow        uint32 = C.SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW
	StreamFrameRelativeMinBytes      int    = int(C.SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES)
	StreamFrameRelativeSourceBytes   int    = int(C.SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES)
	StreamFrameRelativeTinyGF16Bytes int    = int(C.SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES)
	StreamFrameRelativeFullGF16Bytes int    = int(C.SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES)
	StreamFrameRelativeFullGF32Bytes int    = int(C.SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES)
	StreamFrameRelativeMaxBytes      int    = int(C.SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES)
	StreamFrameRelativeMaxSpan       uint64 = C.SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN

	// MaxBatchAllocBytes caps aggregate temporary/output allocations in
	// convenience batch methods (1 GiB on 64-bit, 512 MiB on 32-bit) so
	// unrepresentable or adversarial counts return ErrInvalidSize rather than
	// panicking inside Go's allocator.
	MaxBatchAllocBytes int64 = min(int64(1)<<30, int64(maxInt)/4)

	// MaxRetainedScratchBytes caps each reusable per-handle scratch buffer
	// (packed rows, C length/header tables) kept between calls so steady-state
	// convenience/scatter batches perform zero Go heap allocations. Larger
	// one-off requests still succeed (bounded by MaxBatchAllocBytes) but their
	// buffers are not retained. Retained scratch is zeroed and released on Close.
	MaxRetainedScratchBytes int64 = 64 << 20
)

const maxInt = int(^uint(0) >> 1)

// Status mirrors serval_status_t from serval_c.h.
type Status int32

const (
	StatusOk                Status = C.SERVAL_STATUS_OK
	StatusNeedMorePackets   Status = C.SERVAL_STATUS_NEED_MORE_PACKETS
	StatusInvalidArgument   Status = C.SERVAL_STATUS_INVALID_ARGUMENT
	StatusInvalidSize       Status = C.SERVAL_STATUS_INVALID_SIZE
	StatusBadAlignment      Status = C.SERVAL_STATUS_BAD_ALIGNMENT
	StatusWorkspaceTooSmall Status = C.SERVAL_STATUS_WORKSPACE_TOO_SMALL
	StatusOutOfMemory       Status = C.SERVAL_STATUS_OUT_OF_MEMORY
	StatusCapacityExceeded  Status = C.SERVAL_STATUS_CAPACITY_EXCEEDED
	StatusDuplicatePacket   Status = C.SERVAL_STATUS_DUPLICATE_PACKET
	StatusUnsupported       Status = C.SERVAL_STATUS_UNSUPPORTED
	StatusInternalError     Status = C.SERVAL_STATUS_INTERNAL_ERROR
)

// String returns a human-readable status name without invoking C.
func (s Status) String() string {
	switch s {
	case StatusOk:
		return "Ok"
	case StatusNeedMorePackets:
		return "NeedMorePackets"
	case StatusInvalidArgument:
		return "InvalidArgument"
	case StatusInvalidSize:
		return "InvalidSize"
	case StatusBadAlignment:
		return "BadAlignment"
	case StatusWorkspaceTooSmall:
		return "WorkspaceTooSmall"
	case StatusOutOfMemory:
		return "OutOfMemory"
	case StatusCapacityExceeded:
		return "CapacityExceeded"
	case StatusDuplicatePacket:
		return "DuplicatePacket"
	case StatusUnsupported:
		return "Unsupported"
	case StatusInternalError:
		return "InternalError"
	default:
		return fmt.Sprintf("UnknownStatus(%d)", int32(s))
	}
}

// Sentinel errors returned via *Error.Unwrap() for errors.Is matching.
var (
	ErrNeedMorePackets   = errors.New("serval: need more packets")
	ErrInvalidArgument   = errors.New("serval: invalid argument")
	ErrInvalidSize       = errors.New("serval: invalid size")
	ErrBadAlignment      = errors.New("serval: bad alignment")
	ErrWorkspaceTooSmall = errors.New("serval: workspace too small")
	ErrOutOfMemory       = errors.New("serval: out of memory")
	ErrCapacityExceeded  = errors.New("serval: capacity exceeded")
	ErrDuplicatePacket   = errors.New("serval: duplicate packet")
	ErrUnsupported       = errors.New("serval: unsupported")
	ErrInternalError     = errors.New("serval: internal error")

	// ErrClosed is returned when a method is called on a nil, zero-value, or closed handle.
	ErrClosed = errors.New("serval: handle is closed")

	// ErrABIVersionMismatch is returned when the loaded libserval ABI version does
	// not match ExpectedABIVersion.
	ErrABIVersionMismatch = errors.New("serval: C ABI version mismatch")
)

// Error preserves the native Serval status code and operation name while
// unwrapping to the corresponding sentinel error for errors.Is / errors.As.
type Error struct {
	Op     string
	Status Status
	Msg    string
	err    error
}

// Error implements the error interface without calling into C.
func (e *Error) Error() string {
	if e == nil {
		return "<nil>"
	}
	if e.Msg != "" {
		return fmt.Sprintf("serval %s: %s (%s)", e.Op, e.Status.String(), e.Msg)
	}
	return fmt.Sprintf("serval %s: %s", e.Op, e.Status.String())
}

// Unwrap returns the underlying sentinel error for errors.Is.
func (e *Error) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.err
}

func sentinelForStatus(s Status) error {
	switch s {
	case StatusNeedMorePackets:
		return ErrNeedMorePackets
	case StatusInvalidArgument:
		return ErrInvalidArgument
	case StatusInvalidSize:
		return ErrInvalidSize
	case StatusBadAlignment:
		return ErrBadAlignment
	case StatusWorkspaceTooSmall:
		return ErrWorkspaceTooSmall
	case StatusOutOfMemory:
		return ErrOutOfMemory
	case StatusCapacityExceeded:
		return ErrCapacityExceeded
	case StatusDuplicatePacket:
		return ErrDuplicatePacket
	case StatusUnsupported:
		return ErrUnsupported
	case StatusInternalError:
		return ErrInternalError
	default:
		return nil
	}
}

func statusToError(op string, st C.serval_status_t) error {
	s := Status(st)
	if s == StatusOk {
		return nil
	}
	return &Error{
		Op:     op,
		Status: s,
		err:    sentinelForStatus(s),
	}
}

func newError(op string, s Status, msg string) error {
	return &Error{
		Op:     op,
		Status: s,
		Msg:    msg,
		err:    sentinelForStatus(s),
	}
}

func closedError(op string) error {
	return &Error{
		Op:     op,
		Status: StatusInvalidArgument,
		Msg:    "handle is closed",
		err:    ErrClosed,
	}
}

// ============================================================================
// Runtime ABI Bootstrap & Version / ISA Introspection
// ============================================================================

type finalizeEvent struct {
	kind   string
	id     uint64
	status Status
}

var (
	abiOnce      sync.Once
	abiErr       error
	abiVer       uint32
	abiVersionFn = func() uint32 { return uint32(C.serval_abi_version()) }

	// batchAllocLimit defaults to MaxBatchAllocBytes and can be narrowed
	// strictly by sequential white-box unit tests via setBatchAllocLimitForTest.
	batchAllocLimit = MaxBatchAllocBytes

	// scratchRetainLimit caps the bytes of each reusable handle-owned scratch
	// buffer kept between calls (default MaxRetainedScratchBytes). Larger
	// requests are served by a one-off allocation that is not retained.
	// Narrowed only by sequential white-box unit tests.
	scratchRetainLimit = MaxRetainedScratchBytes
)

func setBatchAllocLimitForTest(limit int64) {
	batchAllocLimit = limit
}

func setScratchRetainLimitForTest(limit int64) {
	scratchRetainLimit = limit
}

func resetABIForTest(fn func() uint32) {
	abiOnce = sync.Once{}
	abiErr = nil
	abiVer = 0
	if fn != nil {
		abiVersionFn = fn
	} else {
		abiVersionFn = func() uint32 { return uint32(C.serval_abi_version()) }
	}
}

func ensureABI() error {
	abiOnce.Do(func() {
		abiVer = abiVersionFn()
		if abiVer != ExpectedABIVersion {
			abiErr = &Error{
				Op:     "CheckABI",
				Status: StatusUnsupported,
				Msg:    fmt.Sprintf("expected ABI v%d, loaded v%d", ExpectedABIVersion, abiVer),
				err:    ErrABIVersionMismatch,
			}
		}
	})
	return abiErr
}

// ABIVersion returns the C ABI version reported by the loaded libserval library.
func ABIVersion() uint32 {
	_ = ensureABI()
	return abiVer
}

// CheckABI verifies that the loaded libserval matches ExpectedABIVersion.
func CheckABI() error {
	return ensureABI()
}

// Version returns the Serval library version string (empty string if ABI mismatches).
func Version() string {
	if ensureABI() != nil {
		return ""
	}
	return C.GoString(C.serval_version_string())
}

// Tier identifies the Artin-Schreier field tier for Mode 1 coordinates.
type Tier uint32

const (
	TierInvalid Tier = C.SERVAL_TIER_INVALID
	Tier8       Tier = C.SERVAL_TIER_8
	Tier16      Tier = C.SERVAL_TIER_16
	Tier32      Tier = C.SERVAL_TIER_32
)

// String returns the human-readable name of the field tier.
func (t Tier) String() string {
	switch t {
	case TierInvalid:
		return "Invalid"
	case Tier8:
		return "Tier8(GF256)"
	case Tier16:
		return "Tier16(GF65536)"
	case Tier32:
		return "Tier32(GF2^32)"
	default:
		return fmt.Sprintf("UnknownTier(%d)", uint32(t))
	}
}

// ISALevel identifies the runtime SIMD ISA dispatch level.
type ISALevel uint32

const (
	ISAScalar     ISALevel = C.SERVAL_ISA_SCALAR
	ISANeon       ISALevel = C.SERVAL_ISA_NEON
	ISASSSE3      ISALevel = C.SERVAL_ISA_SSSE3
	ISAAVX128     ISALevel = C.SERVAL_ISA_AVX128
	ISAAVX2       ISALevel = C.SERVAL_ISA_AVX2
	ISAAVX2GFNI   ISALevel = C.SERVAL_ISA_AVX2_GFNI
	ISAAVX512     ISALevel = C.SERVAL_ISA_AVX512
	ISAAVX512GFNI ISALevel = C.SERVAL_ISA_AVX512_GFNI
)

// String returns the human-readable name of the ISA level.
func (isa ISALevel) String() string {
	switch isa {
	case ISAScalar:
		return "Scalar"
	case ISANeon:
		return "Neon"
	case ISASSSE3:
		return "Ssse3"
	case ISAAVX128:
		return "Avx128"
	case ISAAVX2:
		return "Avx2"
	case ISAAVX2GFNI:
		return "Avx2Gfni"
	case ISAAVX512:
		return "Avx512"
	case ISAAVX512GFNI:
		return "Avx512Gfni"
	default:
		return fmt.Sprintf("UnknownISA(%d)", uint32(isa))
	}
}

// ActiveISA returns the currently active runtime SIMD ISA dispatch level.
func ActiveISA() ISALevel {
	if ensureABI() != nil {
		return ISAScalar
	}
	return ISALevel(C.serval_active_isa())
}

// HostMaxISA returns the highest SIMD ISA level supported by the current host CPU and OS.
func HostMaxISA() ISALevel {
	if ensureABI() != nil {
		return ISAScalar
	}
	return ISALevel(C.serval_host_max_isa())
}

// ActiveISAName returns the name of the currently active SIMD ISA level.
func ActiveISAName() string {
	if ensureABI() != nil {
		return ""
	}
	return C.GoString(C.serval_active_isa_name())
}

// HostMaxISAName returns the name of the highest SIMD ISA level supported by this host.
func HostMaxISAName() string {
	if ensureABI() != nil {
		return ""
	}
	return C.GoString(C.serval_host_max_isa_name())
}

// ISASupported reports whether the host CPU and OS safely support level.
func ISASupported(level ISALevel) bool {
	if ensureABI() != nil {
		return false
	}
	return C.serval_isa_supported(C.serval_isa_t(level)) != 0
}

// SetForcedISA overrides the process-global active SIMD ISA level for testing
// or benchmarking.
//
// WARNING: This mutates process-global C++ dispatch state. Callers MUST ensure
// process-wide quiescence (no concurrent encode/decode operations on any
// goroutine or native thread). Note that `go test -race` cannot detect data
// races inside uninstrumented C++ dispatch code.
func SetForcedISA(level ISALevel) error {
	if err := ensureABI(); err != nil {
		return err
	}
	return statusToError("SetForcedISA", C.serval_set_forced_isa(C.serval_isa_t(level)))
}

// ClearForcedISA clears any process-global forced ISA override.
// Callers must ensure process-wide quiescence (see SetForcedISA).
func ClearForcedISA() {
	if ensureABI() != nil {
		return
	}
	C.serval_clear_forced_isa()
}

// HasForcedISA reports whether a process-global forced ISA override is active.
func HasForcedISA() bool {
	if ensureABI() != nil {
		return false
	}
	return C.serval_has_forced_isa() != 0
}

// ============================================================================
// Checked Numeric, Allocation Preflight & cgo Pointer Helpers
// ============================================================================

type allocPart struct {
	count    int
	elemSize uintptr
}

// preflightAlloc checks that every (count * elemSize) product and the sum across
// all parts fit without overflow within batchAllocLimit (MaxBatchAllocBytes)
// before any make().
func preflightAlloc(op string, parts ...allocPart) error {
	limit := batchAllocLimit
	var total int64
	for _, p := range parts {
		if p.count < 0 {
			return newError(op, StatusInvalidSize, "negative allocation count")
		}
		if p.count == 0 || p.elemSize == 0 {
			continue
		}
		if limit <= 0 || uint64(p.elemSize) > uint64(limit) {
			return newError(op, StatusInvalidSize, "element size exceeds MaxBatchAllocBytes")
		}
		elem := int64(p.elemSize)
		if int64(p.count) > limit/elem {
			return newError(op, StatusInvalidSize, "allocation exceeds MaxBatchAllocBytes")
		}
		bytes := int64(p.count) * elem
		if bytes > limit-total {
			return newError(op, StatusInvalidSize, "aggregate allocation exceeds MaxBatchAllocBytes")
		}
		total += bytes
	}
	return nil
}

func intToSize(n int) (C.size_t, bool) {
	if n < 0 {
		return 0, false
	}
	return C.size_t(n), true
}

func sizeToInt(n C.size_t) (int, bool) {
	if uint64(n) > uint64(maxInt) {
		return 0, false
	}
	return int(n), true
}

func intToUint32(n int) (C.uint32_t, bool) {
	if n < 0 || uint64(n) > math.MaxUint32 {
		return 0, false
	}
	return C.uint32_t(n), true
}

func uint32ToInt(n uint32) (int, bool) {
	if uint64(n) > uint64(maxInt) {
		return 0, false
	}
	return int(n), true
}

func checkedMulInt(a, b int) (int, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > maxInt/b {
		return 0, false
	}
	return a * b, true
}

// checkedExtent computes (count - 1)*stride + lastLen for count > 0 without overflow.
func checkedExtent(count, stride, lastLen int) (int, bool) {
	if count <= 0 || stride < 0 || lastLen < 0 {
		return 0, false
	}
	off, ok := checkedMulInt(count-1, stride)
	if !ok || off > maxInt-lastLen {
		return 0, false
	}
	return off + lastLen, true
}

// bytePtr returns nil for empty slices (avoiding non-nil empty slice pointers)
// and a pointer to the first element otherwise. The caller MUST keep b alive
// across any C call using runtime.KeepAlive(b).
func bytePtr(b []byte) *C.uint8_t {
	if len(b) == 0 {
		return nil
	}
	return (*C.uint8_t)(unsafe.Pointer(&b[0]))
}

// scratchVoidPtr returns nil for both nil and non-nil empty slices (len(b) == 0,
// e.g., make([]byte, 0)), which passes (NULL, 0) to C so native automatic
// call-scoped scratch allocation is selected. Non-empty slices pass their base
// pointer and exact len(b) for caller-supplied external scratch. The caller
// MUST keep b alive across any C call using runtime.KeepAlive(b).
func scratchVoidPtr(b []byte) unsafe.Pointer {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Pointer(&b[0])
}

// byteRangesOverlap reports whether [aPtr, aPtr+aLen) and [bPtr, bPtr+bLen)
// share at least one byte using overflow-free unsigned subtraction. Empty
// ranges never overlap.
func byteRangesOverlap(aPtr, aLen, bPtr, bLen uintptr) bool {
	if aLen == 0 || bLen == 0 {
		return false
	}
	if aPtr < bPtr {
		return bPtr-aPtr < aLen
	}
	return aPtr-bPtr < bLen
}

func bytesRange(b []byte) (uintptr, uintptr) {
	if len(b) == 0 {
		return 0, 0
	}
	return uintptr(unsafe.Pointer(&b[0])), uintptr(len(b))
}

func intsRange(s []int) (uintptr, uintptr) {
	if len(s) == 0 {
		return 0, 0
	}
	return uintptr(unsafe.Pointer(&s[0])), uintptr(len(s)) * unsafe.Sizeof(int(0))
}

func uint32sRange(s []uint32) (uintptr, uintptr) {
	if len(s) == 0 {
		return 0, 0
	}
	return uintptr(unsafe.Pointer(&s[0])), uintptr(len(s)) * unsafe.Sizeof(uint32(0))
}

func fountainConfigRange(cfg *FountainConfig) (uintptr, uintptr) {
	if cfg == nil {
		return 0, 0
	}
	return uintptr(unsafe.Pointer(cfg)), unsafe.Sizeof(FountainConfig{})
}

func nextPow2Uint64(k uint32) uint64 {
	if k <= 1 {
		return 1
	}
	v := uint64(k - 1)
	v |= v >> 1
	v |= v >> 2
	v |= v >> 4
	v |= v >> 8
	v |= v >> 16
	return v + 1
}

func uint32Ptr(s []uint32) *C.uint32_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.uint32_t)(unsafe.Pointer(&s[0]))
}

func sizePtr(s []C.size_t) *C.size_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.size_t)(unsafe.Pointer(&s[0]))
}

func headerPtr(s []C.serval_stream_repair_header_t) *C.serval_stream_repair_header_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.serval_stream_repair_header_t)(unsafe.Pointer(&s[0]))
}

// ============================================================================
// Reusable Handle-Owned Scratch (always accessed under the owning state's mutex)
// ============================================================================

// scratchRetainable reports whether n elements of elemSize bytes may be kept.
func scratchRetainable(n int, elemSize uintptr) bool {
	limit := scratchRetainLimit
	if n <= 0 || limit <= 0 || elemSize == 0 {
		return false
	}
	return int64(n) <= limit/int64(elemSize)
}

// reuseBytes returns a length-n view of *slot, growing it when needed. The
// contents are NOT cleared: callers must fully overwrite (or bound C reads via
// explicit lengths) every byte they pass to C. Buffers larger than
// scratchRetainLimit are returned without being retained.
func reuseBytes(slot *[]byte, n int) []byte {
	if cap(*slot) >= n {
		return (*slot)[:n]
	}
	b := make([]byte, n)
	if scratchRetainable(n, 1) {
		*slot = b
	}
	return b
}

func reuseSizes(slot *[]C.size_t, n int) []C.size_t {
	if cap(*slot) >= n {
		return (*slot)[:n]
	}
	b := make([]C.size_t, n)
	if scratchRetainable(n, unsafe.Sizeof(C.size_t(0))) {
		*slot = b
	}
	return b
}

func reuseHeaders(slot *[]C.serval_stream_repair_header_t, n int) []C.serval_stream_repair_header_t {
	if cap(*slot) >= n {
		return (*slot)[:n]
	}
	b := make([]C.serval_stream_repair_header_t, n)
	if scratchRetainable(n, unsafe.Sizeof(C.serval_stream_repair_header_t{})) {
		*slot = b
	}
	return b
}

// scrubBytes zeroes the full backing capacity (removing any retained payload
// copies) and releases the buffer for GC.
func scrubBytes(slot *[]byte) {
	clear((*slot)[:cap(*slot)])
	*slot = nil
}

func scrubSizes(slot *[]C.size_t) {
	clear((*slot)[:cap(*slot)])
	*slot = nil
}

func scrubHeaders(slot *[]C.serval_stream_repair_header_t) {
	clear((*slot)[:cap(*slot)])
	*slot = nil
}
