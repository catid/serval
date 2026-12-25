package serval

/*
#include "serval/serval.h"
#include "serval_go_bridge.h"
*/
import "C"

import (
	"math"
	"runtime"
	"sync"
	"unsafe"
)

const (
	encBatchChunk      = 64
	decBatchChunkFast  = 256
	decBatchChunkLarge = 64
	decLargeSlotThresh = 2048
)

func alignUp64(n int) int {
	return (n + 63) &^ 63
}

func alignUp64Checked(n uint64) (uint64, bool) {
	if n > uint64(math.MaxInt)-63 {
		return 0, false
	}
	return (n + 63) &^ 63, true
}

func checkedBatchLayout(capN int, slot int, meta1Size uintptr, meta2Size uintptr) (int, int, int, bool) {
	if capN <= 0 || slot <= 0 {
		return 0, 0, 0, false
	}
	uCap := uint64(capN)
	uSlot := uint64(slot)
	m1 := uCap * uint64(meta1Size)
	off2, ok := alignUp64Checked(m1)
	if !ok {
		return 0, 0, 0, false
	}
	m2 := uCap * uint64(meta2Size)
	if off2 > uint64(math.MaxInt)-m2 {
		return 0, 0, 0, false
	}
	offPay, ok := alignUp64Checked(off2 + m2)
	if !ok {
		return 0, 0, 0, false
	}
	if uSlot > (uint64(math.MaxInt)-offPay)/uCap {
		return 0, 0, 0, false
	}
	total, ok := alignUp64Checked(offPay + uCap*uSlot)
	if !ok {
		return 0, 0, 0, false
	}
	return int(off2), int(offPay), int(total), true
}

type encoderInner struct {
	mu        sync.Mutex
	handle    *C.serval_encoder_t
	ws        unsafe.Pointer
	maxRepair int
	frScrat   *C.serval_frame_t
	reqScrat  *C.serval_request_t
	seqScrat  *C.uint64_t
	szScrat   *C.size_t

	batchMem  unsafe.Pointer
	batchCap  int
	batchSlot int
	cMutSpans *C.serval_mut_span_t
	cFrames   *C.serval_frame_t
	cPayloads *C.uint8_t
}

func (in *encoderInner) initBatchArena() bool {
	slot64, ok := alignUp64Checked(uint64(in.maxRepair))
	if !ok {
		return false
	}
	slot := int(slot64)
	if slot < 64 {
		slot = 64
	}
	capN := encBatchChunk
	offFrames, offPayloads, total, ok := checkedBatchLayout(
		capN,
		slot,
		unsafe.Sizeof(C.serval_mut_span_t{}),
		unsafe.Sizeof(C.serval_frame_t{}),
	)
	if !ok {
		return false
	}
	mem := C.serval_go_aligned_alloc(C.SERVAL_ALIGNMENT_BYTES, C.size_t(total))
	if mem == nil {
		return false
	}
	in.batchMem = mem
	in.batchCap = capN
	in.batchSlot = slot
	in.cMutSpans = (*C.serval_mut_span_t)(mem)
	in.cFrames = (*C.serval_frame_t)(unsafe.Add(mem, offFrames))
	in.cPayloads = (*C.uint8_t)(unsafe.Add(mem, offPayloads))
	return true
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
	if in.batchMem != nil {
		C.serval_go_aligned_free(in.batchMem)
		in.batchMem = nil
	}
	if in.ws != nil {
		C.serval_go_aligned_free(in.ws)
		in.ws = nil
	}
	in.batchCap = 0
	in.cMutSpans = nil
	in.cFrames = nil
	in.cPayloads = nil
	in.frScrat = nil
	in.reqScrat = nil
	in.seqScrat = nil
	in.szScrat = nil
	runtime.SetFinalizer(in, nil)
	in.mu.Unlock()
}

// Encoder wraps a native serval_encoder_t with shared private ownership so shallow
// struct copies cannot trigger duplicate finalization or double-free.
type Encoder struct {
	inner *encoderInner
}

func NewEncoder(params StreamParams) (*Encoder, error) {
	return NewEncoderWithISA(params, ISAAuto)
}

func NewEncoderWithISA(params StreamParams, isa ISA) (*Encoder, error) {
	lim := DecoderLimits{ISA: isa}
	pl, err := MakePlan(params, &lim)
	if err != nil {
		return nil, err
	}
	wsBytes := pl.EncoderWorkspaceBytes
	scOff := alignUp64(wsBytes)
	ws := C.serval_go_aligned_alloc(C.SERVAL_ALIGNMENT_BYTES, C.size_t(scOff+256))
	if ws == nil {
		return nil, errBoxedNoMemory
	}
	cp := params.toC()
	var h *C.serval_encoder_t
	if st := C.serval_encoder_create(&cp, C.serval_isa_t(isa), ws, C.size_t(wsBytes), &h); st != C.SERVAL_OK {
		C.serval_go_aligned_free(ws)
		return nil, statusToError(st)
	}
	in := &encoderInner{
		handle:    h,
		ws:        ws,
		maxRepair: pl.MaxRepairBytes,
		frScrat:   (*C.serval_frame_t)(unsafe.Add(ws, scOff)),
		reqScrat:  (*C.serval_request_t)(unsafe.Add(ws, scOff+64)),
		seqScrat:  (*C.uint64_t)(unsafe.Add(ws, scOff+128)),
		szScrat:   (*C.size_t)(unsafe.Add(ws, scOff+192)),
	}
	if !in.initBatchArena() {
		C.serval_encoder_destroy(h)
		C.serval_go_aligned_free(ws)
		return nil, errBoxedNoMemory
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
		return errBoxedInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return errBoxedInvalid
	}
	err := checkStatus(C.serval_encoder_reset(in.handle, C.uint64_t(epoch)))
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return err
}

func (e *Encoder) AddSource(data []byte, priority Priority) (uint64, error) {
	if e == nil || e.inner == nil {
		return 0, errBoxedInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, errBoxedInvalid
	}
	var ptr *C.uint8_t
	if len(data) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	*in.seqScrat = 0
	st := C.serval_encoder_add_source(
		in.handle,
		ptr,
		C.size_t(len(data)),
		C.serval_priority_t(priority),
		in.seqScrat,
	)
	seq := uint64(*in.seqScrat)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st != C.SERVAL_OK {
		return 0, statusToError(st)
	}
	return seq, nil
}

func (e *Encoder) EmitRepair(dst []byte, request Request) (Frame, error) {
	if e == nil || e.inner == nil {
		return Frame{}, errBoxedInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Frame{}, errBoxedInvalid
	}
	var ptr *C.uint8_t
	if len(dst) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&dst[0]))
	}
	var reqPtr *C.serval_request_t
	if request != (Request{}) {
		*in.reqScrat = request.toC()
		reqPtr = in.reqScrat
	}
	*in.frScrat = C.serval_frame_t{}
	st := C.serval_encoder_emit_repair(
		in.handle,
		reqPtr,
		ptr,
		C.size_t(len(dst)),
		in.frScrat,
	)
	out := Frame{
		End:   uint64(in.frScrat.end),
		Bytes: int(in.frScrat.bytes),
		Flags: uint32(in.frScrat.flags),
	}
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st != C.SERVAL_OK {
		return out, statusToError(st)
	}
	return out, nil
}

func dstSlicesOverlap(dsts [][]byte) bool {
	var prevHi uintptr
	monotonic := true
	for i := 0; i < len(dsts); i++ {
		di := dsts[i]
		if len(di) == 0 {
			continue
		}
		ai := uintptr(unsafe.Pointer(&di[0]))
		bi := ai + uintptr(len(di))
		if monotonic && ai >= prevHi {
			prevHi = bi
			continue
		}
		monotonic = false
		for j := 0; j < i; j++ {
			dj := dsts[j]
			if len(dj) == 0 {
				continue
			}
			aj := uintptr(unsafe.Pointer(&dj[0]))
			bj := aj + uintptr(len(dj))
			if ai < bj && aj < bi {
				return true
			}
		}
	}
	return false
}

// EmitRepairBatch emits len(dsts) self-describing repair frames via scatter-gather C batching
// (staged in C memory so GOEXPERIMENT=cgocheck2 passes with 0 Go heap allocations).
// frames may be nil if per-frame metadata is not needed; otherwise len(frames) must be >= len(dsts).
func (e *Encoder) EmitRepairBatch(dsts [][]byte, frames []Frame, request Request) (int, error) {
	if e == nil || e.inner == nil {
		return 0, errBoxedInvalid
	}
	if frames != nil && len(frames) < len(dsts) {
		return 0, errBoxedInvalid
	}
	if len(dsts) == 0 {
		return 0, nil
	}
	if dstSlicesOverlap(dsts) {
		return 0, errBoxedInvalid
	}
	in := e.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, errBoxedInvalid
	}
	if in.batchMem == nil || in.batchCap <= 0 {
		in.mu.Unlock()
		return 0, errBoxedInvalid
	}
	var reqPtr *C.serval_request_t
	if request != (Request{}) {
		*in.reqScrat = request.toC()
		reqPtr = in.reqScrat
	}
	spans := unsafe.Slice(in.cMutSpans, in.batchCap)
	cframes := unsafe.Slice(in.cFrames, in.batchCap)

	total := 0
	for base := 0; base < len(dsts); base += encBatchChunk {
		chunk := len(dsts) - base
		if chunk > encBatchChunk {
			chunk = encBatchChunk
		}
		for k := 0; k < chunk; k++ {
			d := dsts[base+k]
			if d == nil {
				spans[k] = C.serval_mut_span_t{data: nil, bytes: 0}
			} else {
				capK := len(d)
				if capK > in.batchSlot {
					capK = in.batchSlot
				}
				slotPtr := (*C.uint8_t)(unsafe.Add(unsafe.Pointer(in.cPayloads), k*in.batchSlot))
				spans[k] = C.serval_mut_span_t{data: slotPtr, bytes: C.size_t(capK)}
			}
			cframes[k] = C.serval_frame_t{}
		}
		*in.szScrat = 0
		st := C.serval_encoder_emit_repair_batch(
			in.handle,
			reqPtr,
			in.cMutSpans,
			C.size_t(chunk),
			in.cFrames,
			in.szScrat,
		)
		emitted := int(*in.szScrat)
		for k := 0; k < emitted; k++ {
			cf := cframes[k]
			fb := int(cf.bytes)
			slotPtr := (*byte)(unsafe.Add(unsafe.Pointer(in.cPayloads), k*in.batchSlot))
			copy(dsts[base+k][:fb], unsafe.Slice(slotPtr, fb))
			if len(frames) > 0 {
				frames[base+k] = Frame{
					End:   uint64(cf.end),
					Bytes: fb,
					Flags: uint32(cf.flags),
				}
			}
		}
		total += emitted
		if st != C.SERVAL_OK {
			if st == C.SERVAL_SIZE && frames != nil && emitted < chunk {
				cf := cframes[emitted]
				frames[base+emitted] = Frame{
					End:   uint64(cf.end),
					Bytes: int(cf.bytes),
					Flags: uint32(cf.flags),
				}
			}
			in.mu.Unlock()
			runtime.KeepAlive(in)
			return total, statusToError(st)
		}
	}
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return total, nil
}

type decoderInner struct {
	mu        sync.Mutex
	handle    *C.serval_decoder_t
	ws        unsafe.Pointer
	maxRepair int
	pktScrat  *C.serval_packet_t
	stScrat   *C.serval_stats_t
	szScrat   *C.size_t

	batchMem  unsafe.Pointer
	batchCap  int
	batchSlot int
	cSpans    *C.serval_span_t
	cStatuses *C.serval_status_t
	cPayloads *C.uint8_t
}

func (in *decoderInner) initBatchArena() bool {
	slot64, ok := alignUp64Checked(uint64(in.maxRepair))
	if !ok {
		return false
	}
	slot := int(slot64)
	if slot < 64 {
		slot = 64
	}
	capN := decBatchChunkFast
	if in.maxRepair > decLargeSlotThresh {
		capN = decBatchChunkLarge
	}
	offSts, offPayloads, total, ok := checkedBatchLayout(
		capN,
		slot,
		unsafe.Sizeof(C.serval_span_t{}),
		unsafe.Sizeof(C.serval_status_t(0)),
	)
	if !ok {
		return false
	}
	mem := C.serval_go_aligned_alloc(C.SERVAL_ALIGNMENT_BYTES, C.size_t(total))
	if mem == nil {
		return false
	}
	in.batchMem = mem
	in.batchCap = capN
	in.batchSlot = slot
	in.cSpans = (*C.serval_span_t)(mem)
	in.cStatuses = (*C.serval_status_t)(unsafe.Add(mem, offSts))
	in.cPayloads = (*C.uint8_t)(unsafe.Add(mem, offPayloads))
	return true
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
	if in.batchMem != nil {
		C.serval_go_aligned_free(in.batchMem)
		in.batchMem = nil
	}
	if in.ws != nil {
		C.serval_go_aligned_free(in.ws)
		in.ws = nil
	}
	in.batchCap = 0
	in.batchSlot = 0
	in.cSpans = nil
	in.cStatuses = nil
	in.cPayloads = nil
	in.pktScrat = nil
	in.stScrat = nil
	in.szScrat = nil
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
	return 0, statusToError(st)
}

func NewDecoder(params StreamParams, limits *DecoderLimits) (*Decoder, error) {
	pl, err := MakePlan(params, limits)
	if err != nil {
		return nil, err
	}
	wsBytes := pl.DecoderWorkspaceBytes
	scOff := alignUp64(wsBytes)
	ws := C.serval_go_aligned_alloc(C.SERVAL_ALIGNMENT_BYTES, C.size_t(scOff+192))
	if ws == nil {
		return nil, errBoxedNoMemory
	}
	cp := params.toC()
	var cl C.serval_decoder_limits_t
	var lptr *C.serval_decoder_limits_t
	if limits != nil {
		cl = limits.toC()
		lptr = &cl
	}
	var h *C.serval_decoder_t
	if st := C.serval_decoder_create(&cp, lptr, ws, C.size_t(wsBytes), &h); st != C.SERVAL_OK {
		C.serval_go_aligned_free(ws)
		return nil, statusToError(st)
	}
	in := &decoderInner{
		handle:    h,
		ws:        ws,
		maxRepair: pl.MaxRepairBytes,
		pktScrat:  (*C.serval_packet_t)(unsafe.Add(ws, scOff)),
		stScrat:   (*C.serval_stats_t)(unsafe.Add(ws, scOff+64)),
		szScrat:   (*C.size_t)(unsafe.Add(ws, scOff+128)),
	}
	if !in.initBatchArena() {
		C.serval_decoder_destroy(h)
		C.serval_go_aligned_free(ws)
		return nil, errBoxedNoMemory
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
		return errBoxedInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return errBoxedInvalid
	}
	err := checkStatus(C.serval_decoder_reset(in.handle, C.uint64_t(epoch)))
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return err
}

func (d *Decoder) AddSource(seq uint64, data []byte, priority Priority) (Outcome, error) {
	if d == nil || d.inner == nil {
		return 0, errBoxedInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, errBoxedInvalid
	}
	var ptr *C.uint8_t
	if len(data) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	st := C.serval_decoder_add_source(
		in.handle,
		C.uint64_t(seq),
		ptr,
		C.size_t(len(data)),
		C.serval_priority_t(priority),
	)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return mapOutcome(st)
}

func (d *Decoder) AddRepair(wire []byte) (Outcome, error) {
	if d == nil || d.inner == nil {
		return 0, errBoxedInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, errBoxedInvalid
	}
	var ptr *C.uint8_t
	if len(wire) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&wire[0]))
	}
	st := C.serval_decoder_add_repair(
		in.handle,
		ptr,
		C.size_t(len(wire)),
	)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return mapOutcome(st)
}

// AddRepairBatch ingests len(repairs) self-describing repair frames via scatter-gather C batching.
// outcomes may be nil; otherwise len(outcomes) must be >= len(repairs).
// Stops at the first negative status, returning the exact consumed prefix count alongside the Error.
func (d *Decoder) AddRepairBatch(repairs [][]byte, outcomes []Outcome) (int, error) {
	if d == nil || d.inner == nil {
		return 0, errBoxedInvalid
	}
	if len(outcomes) > 0 && len(outcomes) < len(repairs) {
		return 0, errBoxedInvalid
	}
	if len(repairs) == 0 {
		return 0, nil
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return 0, errBoxedInvalid
	}

	if in.batchMem == nil || in.batchCap <= 0 {
		in.mu.Unlock()
		return 0, errBoxedInvalid
	}
	spans := unsafe.Slice(in.cSpans, in.batchCap)
	sts := unsafe.Slice(in.cStatuses, in.batchCap)
	var stPtr *C.serval_status_t
	if len(outcomes) > 0 {
		stPtr = in.cStatuses
	}

	total := 0
	for base := 0; base < len(repairs); {
		chunk := len(repairs) - base
		if chunk > in.batchCap {
			chunk = in.batchCap
		}
		oversizedIdx := -1
		for k := 0; k < chunk; k++ {
			w := repairs[base+k]
			if len(w) > in.maxRepair {
				oversizedIdx = k
				chunk = k
				break
			}
			if len(w) == 0 {
				spans[k] = C.serval_span_t{data: nil, bytes: 0}
			} else {
				slotPtr := (*byte)(unsafe.Add(unsafe.Pointer(in.cPayloads), k*in.batchSlot))
				copy(unsafe.Slice(slotPtr, len(w)), w)
				spans[k] = C.serval_span_t{
					data:  (*C.uint8_t)(unsafe.Pointer(slotPtr)),
					bytes: C.size_t(len(w)),
				}
			}
			sts[k] = C.SERVAL_INVALID
		}
		if chunk > 0 {
			*in.szScrat = 0
			st := C.serval_decoder_add_repair_batch(
				in.handle,
				in.cSpans,
				C.size_t(chunk),
				stPtr,
				in.szScrat,
			)
			consumed := int(*in.szScrat)
			if len(outcomes) > 0 {
				for k := 0; k < consumed; k++ {
					outcomes[base+k] = Outcome(sts[k])
				}
			}
			total += consumed
			if st < 0 {
				in.mu.Unlock()
				runtime.KeepAlive(in)
				return total, statusToError(st)
			}
		}
		if oversizedIdx >= 0 {
			in.mu.Unlock()
			runtime.KeepAlive(in)
			return total, errBoxedSize
		}
		base += chunk
	}
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return total, nil
}

func (d *Decoder) PeekRecovered() (Packet, bool, error) {
	if d == nil || d.inner == nil {
		return Packet{}, false, errBoxedInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Packet{}, false, errBoxedInvalid
	}
	*in.pktScrat = C.serval_packet_t{}
	st := C.serval_decoder_peek_recovered(in.handle, in.pktScrat)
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
	return Packet{}, false, statusToError(st)
}

func (d *Decoder) PopRecovered(dst []byte) (Packet, bool, error) {
	if d == nil || d.inner == nil {
		return Packet{}, false, errBoxedInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Packet{}, false, errBoxedInvalid
	}
	var ptr *C.uint8_t
	if len(dst) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&dst[0]))
	}
	*in.pktScrat = C.serval_packet_t{}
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
	return pkt, false, statusToError(st)
}

func (d *Decoder) Flush() error {
	if d == nil || d.inner == nil {
		return errBoxedInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return errBoxedInvalid
	}
	st := C.serval_decoder_flush(in.handle)
	in.mu.Unlock()
	runtime.KeepAlive(in)
	return checkStatus(st)
}

func (d *Decoder) Stats() (Stats, error) {
	if d == nil || d.inner == nil {
		return Stats{}, errBoxedInvalid
	}
	in := d.inner
	in.mu.Lock()
	if in.handle == nil {
		in.mu.Unlock()
		return Stats{}, errBoxedInvalid
	}
	st := C.serval_decoder_stats(in.handle, in.stScrat)
	cs := *in.stScrat
	in.mu.Unlock()
	runtime.KeepAlive(in)
	if st != C.SERVAL_OK {
		return Stats{}, statusToError(st)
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
