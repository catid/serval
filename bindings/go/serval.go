// Package serval provides safe, idiomatic Go cgo bindings for Serval (SERVAL_1.0, 101 C99 exports):
//   - v1 Mode 2: Zero-delay causal sliding-window streaming FEC (GF16/GF32, 1T/MT, compact framing)
//   - v2 Stream: Linear-window R4/R4_D5/R6_ORTHO (M2-DEC), 67-byte tiny burst T32, and STREAM_UEP streaming FEC
package serval

//go:generate ./build_native.sh

/*
#cgo CFLAGS: -I${SRCDIR}/native/include -I${SRCDIR}/../../include -I${SRCDIR}/native_src
#cgo linux LDFLAGS: ${SRCDIR}/native/libserval.a -lstdc++ -lm -lpthread
#cgo darwin LDFLAGS: ${SRCDIR}/native/libserval.a -lc++ -lm

#include "serval/serval_c.h"
#include "serval_go_bridge.h"
*/
import "C"

import (
	"runtime"
	"sync"
)

const (
	ABIVersion                uint32 = C.SERVAL_C_ABI_VERSION
	MaxThreads                uint32 = C.SERVAL_MAX_THREADS
	StreamMinWindow           uint32 = C.SERVAL_STREAM_MIN_WINDOW
	StreamMaxWindow           uint32 = C.SERVAL_STREAM_MAX_WINDOW
	StreamRepairHeaderBytes   int    = C.SERVAL_STREAM_REPAIR_HEADER_BYTES
	StreamCompactMaxBytes     int    = C.SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES
	StreamShortMaxBytes       int    = C.SERVAL_STREAM_FRAME_SHORT_MAX_BYTES
	StreamRelativeMaxBytes    int    = C.SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES
	StreamRepairFlagGF32      uint16 = C.SERVAL_STREAM_REPAIR_FLAG_GF32
	V2ISAAuto                 uint32 = C.SERVAL_V2_ISA_AUTO
)

// Error represents a non-OK serval_status_t code.
type Error int32

const (
	ErrNeedMorePackets      Error = C.SERVAL_STATUS_NEED_MORE_PACKETS
	ErrDependentRepair      Error = C.SERVAL_STATUS_DEPENDENT_REPAIR
	ErrNeedDrain            Error = C.SERVAL_STATUS_NEED_DRAIN
	ErrInvalidArgument      Error = C.SERVAL_STATUS_INVALID_ARGUMENT
	ErrInvalidSize          Error = C.SERVAL_STATUS_INVALID_SIZE
	ErrBadAlignment         Error = C.SERVAL_STATUS_BAD_ALIGNMENT
	ErrWorkspaceTooSmall    Error = C.SERVAL_STATUS_WORKSPACE_TOO_SMALL
	ErrOutOfMemory          Error = C.SERVAL_STATUS_OUT_OF_MEMORY
	ErrCapacityExceeded     Error = C.SERVAL_STATUS_CAPACITY_EXCEEDED
	ErrDuplicatePacket      Error = C.SERVAL_STATUS_DUPLICATE_PACKET
	ErrUnsupported          Error = C.SERVAL_STATUS_UNSUPPORTED
	ErrInternalError        Error = C.SERVAL_STATUS_INTERNAL_ERROR
	ErrInconsistentEquation Error = C.SERVAL_STATUS_INCONSISTENT_EQUATION
	ErrExpiredUnrecoverable Error = C.SERVAL_STATUS_EXPIRED_UNRECOVERABLE
	ErrAuthRequired         Error = C.SERVAL_STATUS_AUTH_REQUIRED
)

func (e Error) Error() string {
	return StatusString(int32(e))
}

func checkStatus(rc C.serval_status_t) error {
	if rc == C.SERVAL_STATUS_OK {
		return nil
	}
	return Error(rc)
}

// Tier identifies a Galois field tier.
type Tier uint32

const (
	TierInvalid Tier = C.SERVAL_TIER_INVALID
	Tier8       Tier = C.SERVAL_TIER_8
	Tier16      Tier = C.SERVAL_TIER_16
	Tier32      Tier = C.SERVAL_TIER_32
)

// ISA identifies a Serval runtime SIMD instruction set.
type ISA uint32

const (
	ISAScalar     ISA = C.SERVAL_ISA_SCALAR
	ISANEON       ISA = C.SERVAL_ISA_NEON
	ISASSSE3      ISA = C.SERVAL_ISA_SSSE3
	ISAAVX128     ISA = C.SERVAL_ISA_AVX128
	ISAAVX2       ISA = C.SERVAL_ISA_AVX2
	ISAAVX2GFNI   ISA = C.SERVAL_ISA_AVX2_GFNI
	ISAAVX512     ISA = C.SERVAL_ISA_AVX512
	ISAAVX512GFNI ISA = C.SERVAL_ISA_AVX512_GFNI
)

func ABIVersionRuntime() uint32       { return uint32(C.serval_abi_version()) }
func VersionString() string           { return C.GoString(C.serval_version_string()) }
func StatusString(code int32) string  { return C.GoString(C.serval_status_string(C.serval_status_t(code))) }
func TierName(t Tier) string          { return C.GoString(C.serval_tier_name(C.serval_tier_t(t))) }
func ISAName(i ISA) string            { return C.GoString(C.serval_isa_name(C.serval_isa_t(i))) }
func ActiveISA() ISA                  { return ISA(C.serval_active_isa()) }
func HostMaxISA() ISA                 { return ISA(C.serval_host_max_isa()) }
func ActiveISAName() string           { return C.GoString(C.serval_active_isa_name()) }
func HostMaxISAName() string          { return C.GoString(C.serval_host_max_isa_name()) }
func ISASupported(i ISA) bool         { return C.serval_isa_supported(C.serval_isa_t(i)) != 0 }
func SetForcedISA(i ISA) error        { return checkStatus(C.serval_set_forced_isa(C.serval_isa_t(i))) }
func ClearForcedISA()                 { C.serval_clear_forced_isa() }
func HasForcedISA() bool              { return C.serval_has_forced_isa() != 0 }

type threadPoolState struct {
	mu  sync.RWMutex
	raw *C.serval_thread_pool_t
}

func (st *threadPoolState) close() error {
	if st == nil {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return nil
	}
	rc := C.serval_thread_pool_destroy(st.raw)
	if rc == C.SERVAL_STATUS_OK {
		runtime.SetFinalizer(st, nil)
		st.raw = nil
	}
	return checkStatus(rc)
}

// ThreadPool is a reusable, intrusively reference-counted worker pool safe across goroutines.
// Native ownership, synchronization, and GC finalization live in a shared heap state so
// shallow value copies never double-free or race on Close.
type ThreadPool struct {
	st *threadPoolState
}

// NewThreadPool creates a shared thread pool (0/1 = 1T; 2..128 = MT).
func NewThreadPool(numThreads uint32) (*ThreadPool, error) {
	var raw *C.serval_thread_pool_t
	if err := checkStatus(C.serval_thread_pool_create(C.uint32_t(numThreads), &raw)); err != nil {
		return nil, err
	}
	st := &threadPoolState{raw: raw}
	runtime.SetFinalizer(st, (*threadPoolState).close)
	return &ThreadPool{st: st}, nil
}

// Close releases this reference to the thread pool. Attached handles retain their own reference.
func (p *ThreadPool) Close() error {
	if p == nil || p.st == nil {
		return nil
	}
	return p.st.close()
}

func (p *ThreadPool) NumThreads() uint32 {
	if p == nil || p.st == nil {
		return 0
	}
	st := p.st
	st.mu.RLock()
	defer st.mu.RUnlock()
	if st.raw == nil {
		return 0
	}
	n := uint32(C.serval_thread_pool_num_threads(st.raw))
	runtime.KeepAlive(st)
	return n
}
