// Package serval provides safe, zero-allocation Go cgo bindings for the unified
// Serval streaming erasure codec (SERVAL_1.0, exact 22 C99 exports).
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

import "unsafe"

const (
	Auto           uint32 = C.SERVAL_AUTO
	AlignmentBytes int    = C.SERVAL_ALIGNMENT_BYTES
)

// Error represents a non-OK serval_status_t code.
type Error int32

const (
	ErrEmpty        Error = C.SERVAL_EMPTY
	ErrDrain        Error = C.SERVAL_DRAIN
	ErrInvalid      Error = C.SERVAL_INVALID
	ErrSize         Error = C.SERVAL_SIZE
	ErrAlignment    Error = C.SERVAL_ALIGNMENT
	ErrCapacity     Error = C.SERVAL_CAPACITY
	ErrInconsistent Error = C.SERVAL_INCONSISTENT
	ErrUnsupported  Error = C.SERVAL_UNSUPPORTED
	ErrExhausted    Error = C.SERVAL_EXHAUSTED
	ErrNoMemory     Error = C.SERVAL_NO_MEMORY
)

func (e Error) Error() string {
	return StatusString(int32(e))
}

func checkStatus(rc C.serval_status_t) error {
	if rc == C.SERVAL_OK {
		return nil
	}
	return Error(rc)
}

// ISA identifies a Serval runtime SIMD instruction set.
type ISA uint32

const (
	ISAScalar     ISA = C.SERVAL_SCALAR
	ISANEON       ISA = C.SERVAL_NEON
	ISASSSE3      ISA = C.SERVAL_SSSE3
	ISAAVX128     ISA = C.SERVAL_AVX128
	ISAAVX2       ISA = C.SERVAL_AVX2
	ISAAVX2GFNI   ISA = C.SERVAL_AVX2_GFNI
	ISAAVX512     ISA = C.SERVAL_AVX512
	ISAAVX512GFNI ISA = C.SERVAL_AVX512_GFNI
	ISAAuto       ISA = ISA(C.SERVAL_AUTO)
)

// Priority identifies packet importance when Options.EnablePriority is true.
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

// Outcome describes a non-error decoder ingestion or flush outcome.
type Outcome int32

const (
	OutcomeAccepted  Outcome = C.SERVAL_OK
	OutcomeEmpty     Outcome = C.SERVAL_EMPTY
	OutcomeDrain     Outcome = C.SERVAL_DRAIN
	OutcomeDeferred  Outcome = C.SERVAL_DEFERRED
	OutcomeDuplicate Outcome = C.SERVAL_DUPLICATE
	OutcomeDependent Outcome = C.SERVAL_DEPENDENT
	OutcomeExpired   Outcome = C.SERVAL_EXPIRED
)

func Version() string                 { return C.GoString(C.serval_version()) }
func StatusString(code int32) string  { return C.GoString(C.serval_status_string(C.serval_status_t(code))) }
func ActiveISA() ISA                  { return ISA(C.serval_active_isa()) }
func ISASupported(isa ISA) bool       { return C.serval_isa_supported(C.serval_isa_t(isa)) != 0 }

// Options configures a unified Serval Encoder or Decoder.
type Options struct {
	Epoch             uint64
	WindowPackets     uint32
	MaxPacketBytes    uint32
	MaxActiveErasures uint32
	ReorderPackets    uint32
	PendingRepairs    uint32
	ISA               ISA
	EnablePriority    bool
	FixedSize         bool
	CodeSeed          [32]byte
}

func DefaultOptions() Options {
	return Options{
		Epoch:          0,
		WindowPackets:  128,
		MaxPacketBytes: 1408,
		ReorderPackets: Auto,
		PendingRepairs: Auto,
		ISA:            ISAAuto,
	}
}

func (o Options) toC() C.serval_options_t {
	var c C.serval_options_t
	C.serval_options_default(&c)
	c.epoch = C.uint64_t(o.Epoch)
	c.window_packets = C.uint32_t(o.WindowPackets)
	c.max_packet_bytes = C.uint32_t(o.MaxPacketBytes)
	c.max_active_erasures = C.uint32_t(o.MaxActiveErasures)
	c.reorder_packets = C.uint32_t(o.ReorderPackets)
	c.pending_repairs = C.uint32_t(o.PendingRepairs)
	c.isa = C.serval_isa_t(o.ISA)
	if o.EnablePriority {
		c.enable_priority = 1
	} else {
		c.enable_priority = 0
	}
	if o.FixedSize {
		c.fixed_size = 1
	} else {
		c.fixed_size = 0
	}
	C.memcpy(unsafe.Pointer(&c.code_seed[0]), unsafe.Pointer(&o.CodeSeed[0]), 32)
	return c
}

func (o Options) RepairMaxBytes() (int, error) {
	co := o.toC()
	var n C.size_t
	if err := checkStatus(C.serval_repair_max_bytes(&co, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

func (o Options) EncoderWorkspaceBytes() (int, error) {
	co := o.toC()
	var n C.size_t
	if err := checkStatus(C.serval_encoder_workspace_bytes(&co, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

func (o Options) DecoderWorkspaceBytes() (int, error) {
	co := o.toC()
	var n C.size_t
	if err := checkStatus(C.serval_decoder_workspace_bytes(&co, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

type Request struct {
	Scope          Scope
	Span           uint32
	MaxSourceBytes uint32
}

func (r Request) toC() C.serval_request_t {
	return C.serval_request_t{
		scope:            C.uint32_t(r.Scope),
		span:             C.uint32_t(r.Span),
		max_source_bytes: C.uint32_t(r.MaxSourceBytes),
	}
}

// Frame matches C.serval_frame_t layout so slices pass zero-copy across cgo.
type Frame struct {
	End   uint64
	Bytes uintptr
}

var _ [unsafe.Sizeof(C.serval_frame_t{})]byte = [unsafe.Sizeof(Frame{})]byte{}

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
