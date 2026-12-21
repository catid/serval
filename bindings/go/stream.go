package serval

/*
#include "serval/serval.h"
#include "serval_go_bridge.h"
*/
import "C"

import (
	"runtime"
	"sync"
	"unsafe"
)

func alignUp64(n int) int {
	return (n + 63) &^ 63
}

type encoderInner struct {
	mu      sync.Mutex
	handle  *C.serval_encoder_t
	ws      unsafe.Pointer
	frScrat *C.serval_frame_t
	szScrat *C.size_t
}

func (in *encoderInner) close() {
	if in == nil {
		return
	}
	in.mu.Lock()
	if in.handle != nil {
		C.serval_encoder_destroy(in.handle)
		in.handle = nil
	}
	if in.ws != nil {
		C.serval_go_aligned_free(in.ws)
		in.ws = nil
	}
	in.frScrat = nil
	in.szScrat = nil
	runtime.SetFinalizer(in, nil)
	in.mu.Unlock()
}

// Encoder wraps a native serval_encoder_t with shared private ownership so shallow
// struct copies cannot trigger duplicate finalization or double-free.
type Encoder struct {
	inner *encoderInner
}

func NewEncoder(o Options) (*Encoder, error) {
	wsBytes, err := o.EncoderWorkspaceBytes()
	if err != nil {
		return nil, err
	}
	scOff := alignUp64(wsBytes)
	ws := C.serval_go_aligned_alloc(C.SERVAL_ALIGNMENT_BYTES, C.size_t(scOff+128))
	if ws == nil {
		return nil, ErrNoMemory
	}
	co := o.toC()
	var h *C.serval_encoder_t
	if st := C.serval_encoder_create(&co, ws, C.size_t(wsBytes), &h); st != C.SERVAL_OK {
		C.serval_go_aligned_free(ws)
		return nil, Error(st)
	}
	in := &encoderInner{
		handle:  h,
		ws:      ws,
		frScrat: (*C.serval_frame_t)(unsafe.Add(ws, scOff)),
		szScrat: (*C.size_t)(unsafe.Add(ws, scOff+64)),
	}
	runtime.SetFinalizer(in, (*encoderInner).close)
	return &Encoder{inner: in}, nil
}

func (e *Encoder) Close() {
	if e == nil || e.inner == nil {
		return
	}
	e.inner.close()
}

func (e *Encoder) Reset(epoch uint64) error {
	if e == nil || e.inner == nil {
		return ErrInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return ErrInvalid
	}
	err := checkStatus(C.serval_encoder_reset(in.handle, C.uint64_t(epoch)))
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return err
}

func (e *Encoder) AddSource(seq uint64, data []byte, priority Priority) error {
	if e == nil || e.inner == nil {
		return ErrInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return ErrInvalid
	}
	var ptr *C.uint8_t
	if len(data) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	err := checkStatus(C.serval_encoder_add_source(
		in.handle,
		C.uint64_t(seq),
		C.serval_priority_t(priority),
		ptr,
		C.size_t(len(data)),
	))
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return err
}

func (e *Encoder) EmitRepair(dst []byte, request Request) (Frame, error) {
	if e == nil || e.inner == nil {
		return Frame{}, ErrInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Frame{}, ErrInvalid
	}
	var ptr *C.uint8_t
	if len(dst) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&dst[0]))
	}
	st := C.serval_encoder_emit_repair(
		in.handle,
		request.toC(),
		ptr,
		C.size_t(len(dst)),
		in.frScrat,
	)
	out := Frame{End: uint64(in.frScrat.end), Bytes: uintptr(in.frScrat.bytes)}
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st != C.SERVAL_OK {
		return out, Error(st)
	}
	return out, nil
}

func (e *Encoder) EmitRepairBatch(dst []byte, stride int, frames []Frame, request Request) (int, error) {
	if e == nil || e.inner == nil {
		return 0, ErrInvalid
	}
	if stride < 0 {
		return 0, ErrInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, ErrInvalid
	}
	var ptr *C.uint8_t
	if len(dst) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&dst[0]))
	}
	var fptr *C.serval_frame_t
	if len(frames) > 0 {
		fptr = (*C.serval_frame_t)(unsafe.Pointer(&frames[0]))
	}
	*in.szScrat = 0
	st := C.serval_encoder_emit_repair_batch(
		in.handle,
		request.toC(),
		ptr,
		C.size_t(len(dst)),
		C.size_t(stride),
		fptr,
		C.size_t(len(frames)),
		in.szScrat,
	)
	done := int(*in.szScrat)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st != C.SERVAL_OK {
		return done, Error(st)
	}
	return done, nil
}

type decoderInner struct {
	mu       sync.Mutex
	handle   *C.serval_decoder_t
	ws       unsafe.Pointer
	pktScrat *C.serval_packet_t
	stScrat  *C.serval_stats_t
	szScrat  *C.size_t
	sentinel *C.uint8_t
}

func (in *decoderInner) close() {
	if in == nil {
		return
	}
	in.mu.Lock()
	if in.handle != nil {
		C.serval_decoder_destroy(in.handle)
		in.handle = nil
	}
	if in.ws != nil {
		C.serval_go_aligned_free(in.ws)
		in.ws = nil
	}
	in.pktScrat = nil
	in.stScrat = nil
	in.szScrat = nil
	in.sentinel = nil
	runtime.SetFinalizer(in, nil)
	in.mu.Unlock()
}

// Decoder wraps a native serval_decoder_t with shared private ownership so shallow
// struct copies cannot trigger duplicate finalization or double-free.
type Decoder struct {
	inner *decoderInner
}

func mapOutcome(st C.serval_status_t) (Outcome, error) {
	if st >= 0 {
		return Outcome(st), nil
	}
	return Outcome(0), Error(st)
}

func NewDecoder(o Options) (*Decoder, error) {
	wsBytes, err := o.DecoderWorkspaceBytes()
	if err != nil {
		return nil, err
	}
	scOff := alignUp64(wsBytes)
	ws := C.serval_go_aligned_alloc(C.SERVAL_ALIGNMENT_BYTES, C.size_t(scOff+192))
	if ws == nil {
		return nil, ErrNoMemory
	}
	co := o.toC()
	var h *C.serval_decoder_t
	if st := C.serval_decoder_create(&co, ws, C.size_t(wsBytes), &h); st != C.SERVAL_OK {
		C.serval_go_aligned_free(ws)
		return nil, Error(st)
	}
	in := &decoderInner{
		handle:   h,
		ws:       ws,
		pktScrat: (*C.serval_packet_t)(unsafe.Add(ws, scOff)),
		stScrat:  (*C.serval_stats_t)(unsafe.Add(ws, scOff+64)),
		szScrat:  (*C.size_t)(unsafe.Add(ws, scOff+128)),
		sentinel: (*C.uint8_t)(unsafe.Add(ws, scOff+160)),
	}
	runtime.SetFinalizer(in, (*decoderInner).close)
	return &Decoder{inner: in}, nil
}

func (d *Decoder) Close() {
	if d == nil || d.inner == nil {
		return
	}
	d.inner.close()
}

func (d *Decoder) Reset(epoch uint64) error {
	if d == nil || d.inner == nil {
		return ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return ErrInvalid
	}
	err := checkStatus(C.serval_decoder_reset(in.handle, C.uint64_t(epoch)))
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return err
}

func (d *Decoder) AddSource(seq uint64, data []byte, priority Priority) (Outcome, error) {
	if d == nil || d.inner == nil {
		return 0, ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, ErrInvalid
	}
	var ptr *C.uint8_t
	if len(data) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	st := C.serval_decoder_add_source(
		in.handle,
		C.uint64_t(seq),
		C.serval_priority_t(priority),
		ptr,
		C.size_t(len(data)),
	)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return mapOutcome(st)
}

func (d *Decoder) AddRepair(end uint64, wire []byte) (Outcome, error) {
	if d == nil || d.inner == nil {
		return 0, ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, ErrInvalid
	}
	var ptr *C.uint8_t
	if len(wire) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&wire[0]))
	}
	st := C.serval_decoder_add_repair(
		in.handle,
		C.uint64_t(end),
		ptr,
		C.size_t(len(wire)),
	)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return mapOutcome(st)
}

func (d *Decoder) AddRepairBatch(src []byte, stride int, frames []Frame) (int, Outcome, error) {
	if d == nil || d.inner == nil {
		return 0, 0, ErrInvalid
	}
	if stride < 0 {
		return 0, 0, ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, 0, ErrInvalid
	}
	var ptr *C.uint8_t
	if len(src) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&src[0]))
	}
	var fptr *C.serval_frame_t
	if len(frames) > 0 {
		fptr = (*C.serval_frame_t)(unsafe.Pointer(&frames[0]))
	}
	*in.szScrat = 0
	st := C.serval_decoder_add_repair_batch(
		in.handle,
		ptr,
		C.size_t(len(src)),
		C.size_t(stride),
		fptr,
		C.size_t(len(frames)),
		in.szScrat,
	)
	done := int(*in.szScrat)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	oc, err := mapOutcome(st)
	return done, oc, err
}

func (d *Decoder) PopRecovered(dst []byte) (Packet, bool, error) {
	if d == nil || d.inner == nil {
		return Packet{}, false, ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Packet{}, false, ErrInvalid
	}
	ptr := in.sentinel
	if len(dst) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&dst[0]))
	}
	st := C.serval_decoder_pop_recovered(
		in.handle,
		ptr,
		C.size_t(len(dst)),
		in.pktScrat,
	)
	pkt := Packet{
		Seq:      uint64(in.pktScrat.seq),
		Bytes:    int(in.pktScrat.bytes),
		Priority: Priority(in.pktScrat.priority),
	}
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st == C.SERVAL_OK {
		return pkt, true, nil
	}
	if st == C.SERVAL_EMPTY {
		return Packet{}, false, nil
	}
	return pkt, false, Error(st)
}

func (d *Decoder) PeekRecovered() (Packet, bool, error) {
	if d == nil || d.inner == nil {
		return Packet{}, false, ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Packet{}, false, ErrInvalid
	}
	st := C.serval_decoder_pop_recovered(in.handle, nil, 0, in.pktScrat)
	pkt := Packet{
		Seq:      uint64(in.pktScrat.seq),
		Bytes:    int(in.pktScrat.bytes),
		Priority: Priority(in.pktScrat.priority),
	}
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st == C.SERVAL_SIZE {
		return pkt, true, nil
	}
	if st == C.SERVAL_EMPTY {
		return Packet{}, false, nil
	}
	return Packet{}, false, Error(st)
}

func (d *Decoder) Flush() (Outcome, error) {
	if d == nil || d.inner == nil {
		return 0, ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, ErrInvalid
	}
	st := C.serval_decoder_flush(in.handle)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return mapOutcome(st)
}

func (d *Decoder) Stats() (Stats, error) {
	if d == nil || d.inner == nil {
		return Stats{}, ErrInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Stats{}, ErrInvalid
	}
	st := C.serval_decoder_stats(in.handle, in.stScrat)
	cs := *in.stScrat
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st != C.SERVAL_OK {
		return Stats{}, Error(st)
	}
	return Stats{
		Recovered:    uint64(cs.recovered),
		Dependent:    uint64(cs.dependent),
		Inconsistent: uint64(cs.inconsistent),
		Expired:      uint64(cs.expired),
		Projected:    uint64(cs.projected),
		Pivots:       uint32(cs.pivots),
		Variables:    uint32(cs.variables),
		Deferred:     uint32(cs.deferred),
		Queued:       uint32(cs.queued),
	}, nil
}
