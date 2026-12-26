// Package serval provides safe, zero-allocation Go cgo bindings for the unified
// Serval streaming erasure codec (SERVAL_1.0, exact 21 C99 exports).
package serval

//go:generate ./build_native.sh

/*
#cgo CFLAGS: -I${SRCDIR}/native/include -I${SRCDIR}/../../include -I${SRCDIR}/native_src
#cgo linux LDFLAGS: ${SRCDIR}/native/libserval.a -lstdc++ -lm -lpthread
#cgo darwin LDFLAGS: ${SRCDIR}/native/libserval.a -lc++ -lm

#include "serval/serval.h"
#include "serval_go_bridge.h"
*/
import "C"

import (
	"math"
	"unsafe"
)

const (
	NoneLimit      uint32 = C.SERVAL_NONE
	AlignmentBytes int    = C.SERVAL_ALIGNMENT_BYTES
)

// Error represents a negative serval_status_t code (< 0: not consumed or error).
type Error int32

const (
	ErrInvalid      Error = C.SERVAL_INVALID
	ErrSize         Error = C.SERVAL_SIZE
	ErrAlignment    Error = C.SERVAL_ALIGNMENT
	ErrCapacity     Error = C.SERVAL_CAPACITY
	ErrInconsistent Error = C.SERVAL_INCONSISTENT
	ErrUnsupported  Error = C.SERVAL_UNSUPPORTED
	ErrExhausted    Error = C.SERVAL_EXHAUSTED
	ErrNoMemory     Error = C.SERVAL_NO_MEMORY
	ErrEmpty        Error = C.SERVAL_EMPTY
	ErrDrain        Error = C.SERVAL_DRAIN
)

func (e Error) Error() string {
	return StatusString(int32(e))
}

var (
	errBoxedInvalid      error = ErrInvalid
	errBoxedSize         error = ErrSize
	errBoxedAlignment    error = ErrAlignment
	errBoxedCapacity     error = ErrCapacity
	errBoxedInconsistent error = ErrInconsistent
	errBoxedUnsupported  error = ErrUnsupported
	errBoxedExhausted    error = ErrExhausted
	errBoxedNoMemory     error = ErrNoMemory
	errBoxedEmpty        error = ErrEmpty
	errBoxedDrain        error = ErrDrain
)

func statusToError(rc C.serval_status_t) error {
	switch rc {
	case C.SERVAL_OK:
		return nil
	case C.SERVAL_INVALID:
		return errBoxedInvalid
	case C.SERVAL_SIZE:
		return errBoxedSize
	case C.SERVAL_ALIGNMENT:
		return errBoxedAlignment
	case C.SERVAL_CAPACITY:
		return errBoxedCapacity
	case C.SERVAL_INCONSISTENT:
		return errBoxedInconsistent
	case C.SERVAL_UNSUPPORTED:
		return errBoxedUnsupported
	case C.SERVAL_EXHAUSTED:
		return errBoxedExhausted
	case C.SERVAL_NO_MEMORY:
		return errBoxedNoMemory
	case C.SERVAL_EMPTY:
		return errBoxedEmpty
	case C.SERVAL_DRAIN:
		return errBoxedDrain
	default:
		return Error(rc)
	}
}

func checkStatus(rc C.serval_status_t) error {
	return statusToError(rc)
}

// ISA identifies a Serval runtime SIMD instruction set (0 = ISAAuto).
type ISA uint32

const (
	ISAAuto       ISA = C.SERVAL_AUTO
	ISAScalar     ISA = C.SERVAL_SCALAR
	ISANEON       ISA = C.SERVAL_NEON
	ISASSSE3      ISA = C.SERVAL_SSSE3
	ISAAVX128     ISA = C.SERVAL_AVX128
	ISAAVX2       ISA = C.SERVAL_AVX2
	ISAAVX2GFNI   ISA = C.SERVAL_AVX2_GFNI
	ISAAVX512     ISA = C.SERVAL_AVX512
	ISAAVX512GFNI  ISA = C.SERVAL_AVX512_GFNI
	ISAWASMSIMD128 ISA = C.SERVAL_WASM_SIMD128
)

// Mode selects the peer-shared wire coding mode (0 = ModeAuto).
type Mode uint32

const (
	ModeAuto       Mode = C.SERVAL_MODE_AUTO
	ModeGeneral    Mode = C.SERVAL_MODE_GENERAL
	ModeTiny       Mode = C.SERVAL_MODE_TINY
	ModePriority   Mode = C.SERVAL_MODE_PRIORITY
	ModePriority8  Mode = C.SERVAL_MODE_PRIORITY_8
	ModePriority16 Mode = C.SERVAL_MODE_PRIORITY_16
)

// Framing selects variable-length vs fixed-size source framing.
type Framing uint32

const (
	FramingVarlen    Framing = C.SERVAL_VARLEN
	FramingFixedSize Framing = C.SERVAL_FIXED_SIZE
)

// Priority identifies packet importance tier (0 = PriorityHigh).
type Priority uint32

const (
	PriorityHigh   Priority = C.SERVAL_HIGH
	PriorityMedium Priority = C.SERVAL_MED
	PriorityLow    Priority = C.SERVAL_LOW
)

// Scope selects repair emission scope or deterministic tail mode.
type Scope uint32

const (
	ScopeNormal     Scope = C.SERVAL_NORMAL
	ScopeHighOnly   Scope = C.SERVAL_HIGH_ONLY
	ScopeHighMedium Scope = C.SERVAL_HIGH_MED
	ScopeAll        Scope = C.SERVAL_ALL
	ScopeTail       Scope = C.SERVAL_TAIL
)

// Outcome describes a non-negative consumed decoder outcome (status >= 0: do not retry).
type Outcome int32

const (
	OutcomeAccepted  Outcome = C.SERVAL_OK
	OutcomeDeferred  Outcome = C.SERVAL_DEFERRED
	OutcomeDuplicate Outcome = C.SERVAL_DUPLICATE
	OutcomeDependent Outcome = C.SERVAL_DEPENDENT
	OutcomeExpired   Outcome = C.SERVAL_EXPIRED
)

func Version() string                { return C.GoString(C.serval_version()) }
func StatusString(code int32) string { return C.GoString(C.serval_status_string(C.serval_status_t(code))) }
func ActiveISA() ISA                 { return ISA(C.serval_active_isa()) }
func ISASupported(isa ISA) bool      { return C.serval_isa_supported(C.serval_isa_t(isa)) != 0 }

// StreamParams configures the peer-shared wire contract ({} defaults to W=128, S=1408, ModeAuto, FramingVarlen).
type StreamParams struct {
	Epoch          uint64
	WindowPackets  uint32
	MaxPacketBytes uint32
	Mode           Mode
	Framing        Framing
	CodeSeed       [32]byte
}

func DefaultStreamParams() StreamParams {
	return StreamParams{
		WindowPackets:  128,
		MaxPacketBytes: 1408,
		Mode:           ModeAuto,
		Framing:        FramingVarlen,
	}
}

func (p StreamParams) toC() C.serval_stream_params_t {
	var c C.serval_stream_params_t
	c.epoch = C.uint64_t(p.Epoch)
	c.window_packets = C.uint32_t(p.WindowPackets)
	c.max_packet_bytes = C.uint32_t(p.MaxPacketBytes)
	c.mode = C.serval_mode_t(p.Mode)
	c.framing = C.serval_framing_t(p.Framing)
	C.memcpy(unsafe.Pointer(&c.code_seed[0]), unsafe.Pointer(&p.CodeSeed[0]), 32)
	return c
}

// DecoderLimits configures receiver-local memory caps and SIMD override (0 = mode default; NoneLimit = explicit 0).
type DecoderLimits struct {
	MaxActiveErasures uint32
	ReorderPackets    uint32
	PendingRepairs    uint32
	ISA               ISA
}

func (l DecoderLimits) toC() C.serval_decoder_limits_t {
	var c C.serval_decoder_limits_t
	c.max_active_erasures = C.uint32_t(l.MaxActiveErasures)
	c.reorder_packets = C.uint32_t(l.ReorderPackets)
	c.pending_repairs = C.uint32_t(l.PendingRepairs)
	c.isa = C.serval_isa_t(l.ISA)
	return c
}

// Plan holds resolved parameters and exact 64-byte-aligned workspace sizes returned by MakePlan.
type Plan struct {
	EncoderWorkspaceBytes int
	DecoderWorkspaceBytes int
	MaxRepairBytes        int
	WindowPackets         uint32
	MaxPacketBytes        uint32
	ResolvedMode          Mode
	Framing               Framing
	MaxActiveErasures     uint32
	ReorderPackets        uint32
	PendingRepairs        uint32
	ResolvedISA           ISA
}

// MakePlan validates params and optional limits (nil for mode defaults) via serval_plan.
func MakePlan(params StreamParams, limits *DecoderLimits) (Plan, error) {
	cp := params.toC()
	var cl C.serval_decoder_limits_t
	var lptr *C.serval_decoder_limits_t
	if limits != nil {
		cl = limits.toC()
		lptr = &cl
	}
	var out C.serval_plan_t
	if err := checkStatus(C.serval_plan(&cp, lptr, &out)); err != nil {
		return Plan{}, err
	}
	if uint64(out.encoder_workspace_bytes) > uint64(math.MaxInt)-320 ||
		uint64(out.decoder_workspace_bytes) > uint64(math.MaxInt)-320 ||
		uint64(out.max_repair_bytes) > uint64(math.MaxInt)-64 {
		return Plan{}, errBoxedNoMemory
	}
	return Plan{
		EncoderWorkspaceBytes: int(out.encoder_workspace_bytes),
		DecoderWorkspaceBytes: int(out.decoder_workspace_bytes),
		MaxRepairBytes:        int(out.max_repair_bytes),
		WindowPackets:         uint32(out.window_packets),
		MaxPacketBytes:        uint32(out.max_packet_bytes),
		ResolvedMode:          Mode(out.resolved_mode),
		Framing:               Framing(out.framing),
		MaxActiveErasures:     uint32(out.max_active_erasures),
		ReorderPackets:        uint32(out.reorder_packets),
		PendingRepairs:        uint32(out.pending_repairs),
		ResolvedISA:           ISA(out.resolved_isa),
	}, nil
}

func (p StreamParams) Plan(limits *DecoderLimits) (Plan, error) {
	return MakePlan(p, limits)
}

func (p StreamParams) MaxRepairBytes() (int, error) {
	pl, err := MakePlan(p, nil)
	if err != nil {
		return 0, err
	}
	return pl.MaxRepairBytes, nil
}

type Request struct {
	Scope          Scope
	Span           uint32
	MaxSourceBytes uint32
}

func (r Request) toC() C.serval_request_t {
	return C.serval_request_t{
		scope:            C.serval_scope_t(r.Scope),
		span:             C.uint32_t(r.Span),
		max_source_bytes: C.uint32_t(r.MaxSourceBytes),
	}
}

type Frame struct {
	End   uint64
	Bytes int
	Flags uint32
}

type Packet struct {
	Seq      uint64
	Bytes    int
	Priority Priority
}

type Stats struct {
	Recovered    uint64
	Dependent    uint64
	Inconsistent uint64
	Expired      uint64
	Projected    uint64
	Pivots       uint32
	Variables    uint32
	Deferred     uint32
	Queued       uint32
}
