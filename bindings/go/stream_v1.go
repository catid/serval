package serval

/*
#include "serval/serval_c.h"
#include "serval_go_bridge.h"
*/
import "C"

import (
	"runtime"
	"runtime/cgo"
	"sync"
	"sync/atomic"
)

const maxBatchAllocBytes = 64 << 20

type ParityField uint32

const (
	ParityGF16 ParityField = C.SERVAL_STREAM_PARITY_GF16
	ParityGF32 ParityField = C.SERVAL_STREAM_PARITY_GF32
)

type ChunkSchedule uint32

const (
	ChunkFlat256    ChunkSchedule = C.SERVAL_STREAM_CHUNK_FLAT256
	ChunkDyadicRamp ChunkSchedule = C.SERVAL_STREAM_CHUNK_DYADIC_RAMP
)

// StreamConfig configures v1 Mode 2 StreamEncoder and StreamDecoder.
type StreamConfig struct {
	PacketBytes             int
	WindowSize              uint32
	ParityField             ParityField
	ChunkSchedule           ChunkSchedule
	MaxChunkSize            uint32
	KeySeed                 uint32
	DecoderHistoryWindows   uint32
	DecoderMaxActiveRepairs uint32
	NumThreads              uint32
}

func DefaultStreamConfig() StreamConfig {
	var c C.serval_stream_config_t
	C.serval_stream_config_default(&c)
	return StreamConfig{
		PacketBytes:             int(c.packet_bytes),
		WindowSize:              uint32(c.window_size),
		ParityField:             ParityField(c.parity_field),
		ChunkSchedule:           ChunkSchedule(c.chunk_schedule),
		MaxChunkSize:            uint32(c.max_chunk_size),
		KeySeed:                 uint32(c.key_seed),
		DecoderHistoryWindows:   uint32(c.decoder_history_windows),
		DecoderMaxActiveRepairs: uint32(c.decoder_max_active_repairs),
		NumThreads:              uint32(c.num_threads),
	}
}

func (cfg StreamConfig) toC() C.serval_stream_config_t {
	return C.serval_stream_config_t{
		packet_bytes:               C.size_t(cfg.PacketBytes),
		window_size:                C.uint32_t(cfg.WindowSize),
		parity_field:               C.serval_stream_parity_field_t(cfg.ParityField),
		chunk_schedule:             C.serval_stream_chunk_schedule_t(cfg.ChunkSchedule),
		max_chunk_size:             C.uint32_t(cfg.MaxChunkSize),
		key_seed:                   C.uint32_t(cfg.KeySeed),
		decoder_history_windows:    C.uint32_t(cfg.DecoderHistoryWindows),
		decoder_max_active_repairs: C.uint32_t(cfg.DecoderMaxActiveRepairs),
		num_threads:                C.uint32_t(cfg.NumThreads),
	}
}

func RepairWireBytes(packetBytes int, field ParityField) int {
	if packetBytes < 0 {
		return 0
	}
	return int(C.serval_stream_repair_wire_bytes(C.size_t(packetBytes), C.serval_stream_parity_field_t(field)))
}

// StreamDecoderStats holds v1 streaming decoder counters.
type StreamDecoderStats struct {
	SourceReceived           uint64
	RepairsReceived          uint64
	PacketsRecovered         uint64
	Stage1ChunkCancellations uint64
	Stage2ChunkCancellations uint64
	Stage3Deg1Peels          uint64
	Stage3DenseCauchySolves  uint64
	Stage3StaircasePivots    uint64
	SingularHolds            uint64
}

type streamEncoderState struct {
	mu  sync.Mutex
	raw *C.serval_stream_encoder_t
}

func (st *streamEncoderState) close() error {
	if st == nil {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return nil
	}
	rc := C.serval_stream_encoder_destroy(st.raw)
	if rc == C.SERVAL_STATUS_OK {
		runtime.SetFinalizer(st, nil)
		st.raw = nil
	}
	return checkStatus(rc)
}

// StreamEncoder is a Serval v1 causal sliding-window encoder.
// Operations and Close are serialized by a shared internal state mutex so value copies never double-free.
type StreamEncoder struct {
	st *streamEncoderState
}

func NewStreamEncoder(cfg StreamConfig) (*StreamEncoder, error) {
	c := cfg.toC()
	var raw *C.serval_stream_encoder_t
	if err := checkStatus(C.serval_stream_encoder_create(&c, &raw)); err != nil {
		return nil, err
	}
	st := &streamEncoderState{raw: raw}
	runtime.SetFinalizer(st, (*streamEncoderState).close)
	return &StreamEncoder{st: st}, nil
}

func NewStreamEncoderWithPool(cfg StreamConfig, pool *ThreadPool) (*StreamEncoder, error) {
	c := cfg.toC()
	var rawPool *C.serval_thread_pool_t
	var poolSt *threadPoolState
	if pool != nil && pool.st != nil {
		poolSt = pool.st
		poolSt.mu.RLock()
		defer poolSt.mu.RUnlock()
		rawPool = poolSt.raw
	}
	var raw *C.serval_stream_encoder_t
	rc := C.serval_stream_encoder_create_with_pool(&c, rawPool, &raw)
	runtime.KeepAlive(poolSt)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	st := &streamEncoderState{raw: raw}
	runtime.SetFinalizer(st, (*streamEncoderState).close)
	return &StreamEncoder{st: st}, nil
}

func (e *StreamEncoder) Close() error {
	if e == nil || e.st == nil {
		return nil
	}
	return e.st.close()
}

func (e *StreamEncoder) Reset(cfg *StreamConfig) error {
	if e == nil || e.st == nil {
		return ErrInvalidArgument
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return ErrInvalidArgument
	}
	var cPtr *C.serval_stream_config_t
	if cfg != nil {
		c := cfg.toC()
		cPtr = &c
	}
	rc := C.serval_stream_encoder_reset(e.st.raw, cPtr)
	runtime.KeepAlive(e.st)
	return checkStatus(rc)
}

func (e *StreamEncoder) AddSourcePacket(seq uint64, data []byte) error {
	if e == nil || e.st == nil {
		return ErrInvalidArgument
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_encoder_add_source_packet(e.st.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(e.st)
	return checkStatus(rc)
}

func (e *StreamEncoder) AdvanceWindow(newWinStart uint64) error {
	if e == nil || e.st == nil {
		return ErrInvalidArgument
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_encoder_advance_window(e.st.raw, C.uint64_t(newWinStart))
	runtime.KeepAlive(e.st)
	return checkStatus(rc)
}

func (e *StreamEncoder) EmitRepairInto(dst []byte) (RepairHeader, error) {
	if e == nil || e.st == nil {
		return RepairHeader{}, ErrInvalidArgument
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return RepairHeader{}, ErrInvalidArgument
	}
	var cHdr C.serval_stream_repair_header_t
	rc := C.serval_stream_encoder_emit_repair(e.st.raw, bytesPtr(dst), C.size_t(len(dst)), &cHdr)
	runtime.KeepAlive(e.st)
	if err := checkStatus(rc); err != nil {
		return RepairHeader{}, err
	}
	return repairHeaderFromC(cHdr), nil
}

func (e *StreamEncoder) EmitRepair() (RepairHeader, []byte, error) {
	if e == nil || e.st == nil {
		return RepairHeader{}, nil, ErrInvalidArgument
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return RepairHeader{}, nil, ErrInvalidArgument
	}
	wireBytes := int(C.serval_stream_encoder_repair_wire_bytes(e.st.raw))
	buf := make([]byte, wireBytes)
	var cHdr C.serval_stream_repair_header_t
	rc := C.serval_stream_encoder_emit_repair(e.st.raw, bytesPtr(buf), C.size_t(len(buf)), &cHdr)
	runtime.KeepAlive(e.st)
	if err := checkStatus(rc); err != nil {
		return RepairHeader{}, nil, err
	}
	return repairHeaderFromC(cHdr), buf, nil
}

func (e *StreamEncoder) EmitRepairBatch(count uint32) ([]RepairHeader, [][]byte, error) {
	if e == nil || e.st == nil {
		return nil, nil, ErrInvalidArgument
	}
	if count == 0 {
		return nil, nil, nil
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return nil, nil, ErrInvalidArgument
	}
	stride := int(C.serval_stream_encoder_repair_wire_bytes(e.st.raw))
	if stride <= 0 || uint64(count) > uint64(maxBatchAllocBytes)/uint64(stride) {
		return nil, nil, ErrInvalidSize
	}
	flat := make([]byte, int(count)*stride)
	cHdrs := make([]C.serval_stream_repair_header_t, count)
	rc := C.serval_go_emit_repair_batch_flat(
		e.st.raw, C.uint32_t(count), bytesPtr(flat), C.size_t(stride), &cHdrs[0],
	)
	runtime.KeepAlive(e.st)
	if err := checkStatus(rc); err != nil {
		return nil, nil, err
	}
	hdrs := make([]RepairHeader, count)
	repairs := make([][]byte, count)
	for i := range hdrs {
		hdrs[i] = repairHeaderFromC(cHdrs[i])
		off := i * stride
		repairs[i] = flat[off : off+stride : off+stride]
	}
	return hdrs, repairs, nil
}

func (e *StreamEncoder) EmitRepairBatchContiguous(count uint32, outData []byte, rowStride int) ([]RepairHeader, error) {
	if e == nil || e.st == nil {
		return nil, ErrInvalidArgument
	}
	if count == 0 {
		return nil, nil
	}
	if rowStride < 0 {
		return nil, ErrInvalidSize
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return nil, ErrInvalidArgument
	}
	wireBytes := int(C.serval_stream_encoder_repair_wire_bytes(e.st.raw))
	effStride := rowStride
	if effStride == 0 {
		effStride = wireBytes
	}
	if effStride < wireBytes || effStride <= 0 || uint64(count) > uint64(len(outData))/uint64(effStride) {
		return nil, ErrInvalidSize
	}
	cHdrs := make([]C.serval_stream_repair_header_t, count)
	rc := C.serval_stream_encoder_emit_repair_batch_contiguous(
		e.st.raw, C.uint32_t(count), bytesPtr(outData), C.size_t(len(outData)), C.size_t(rowStride), &cHdrs[0],
	)
	runtime.KeepAlive(e.st)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	hdrs := make([]RepairHeader, count)
	for i := range hdrs {
		hdrs[i] = repairHeaderFromC(cHdrs[i])
	}
	return hdrs, nil
}

func (e *StreamEncoder) PacketBytes() int {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := int(C.serval_stream_encoder_packet_bytes(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}
func (e *StreamEncoder) RepairWireBytes() int {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := int(C.serval_stream_encoder_repair_wire_bytes(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}
func (e *StreamEncoder) WindowSize() uint32 {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_window_size(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}
func (e *StreamEncoder) WindowStart() uint64 {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_window_start(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}
func (e *StreamEncoder) WindowEndExclusive() uint64 {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_window_end_exclusive(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}
func (e *StreamEncoder) ActiveWindowCount() uint32 {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_active_window_count(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}
func (e *StreamEncoder) NextRepairSeq() uint64 {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_next_repair_seq(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}
func (e *StreamEncoder) NumThreads() uint32 {
	if e == nil || e.st == nil {
		return 0
	}
	e.st.mu.Lock()
	defer e.st.mu.Unlock()
	if e.st.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_num_threads(e.st.raw))
	runtime.KeepAlive(e.st)
	return v
}

// decoderState holds the native handle and exclusive operation mutex decoupled from *StreamDecoder,
// so a registered cgo.Handle pointing to *callbackEntry -> *decoderState never prevents GC finalization
// of *StreamDecoder when the user callback closure does not capture *StreamDecoder (L7 / P1-4).
type decoderState struct {
	opMu           sync.Mutex
	cbGID          atomic.Int64
	cbDepth        atomic.Int32
	raw            *C.serval_stream_decoder_t
	cbHandle       cgo.Handle
	retiredHandles []cgo.Handle
	destroyCount   atomic.Uint64
}

// StreamDecoder is a Serval v1 causal sliding-window decoder.
// All native operations, Reset, SetRecoverCallback, and Close are exclusively serialized across goroutines (P0-3),
// while synchronous reentrant calls from inside RecoverCallback on the owning goroutine remain deadlock-free.
type StreamDecoder struct {
	st *decoderState
}

func NewStreamDecoder(cfg StreamConfig) (*StreamDecoder, error) {
	c := cfg.toC()
	var raw *C.serval_stream_decoder_t
	if err := checkStatus(C.serval_stream_decoder_create(&c, nil, nil, &raw)); err != nil {
		return nil, err
	}
	d := &StreamDecoder{st: &decoderState{raw: raw}}
	runtime.SetFinalizer(d, (*StreamDecoder).Close)
	return d, nil
}

func NewStreamDecoderWithPool(cfg StreamConfig, pool *ThreadPool) (*StreamDecoder, error) {
	c := cfg.toC()
	var rawPool *C.serval_thread_pool_t
	var poolSt *threadPoolState
	if pool != nil && pool.st != nil {
		poolSt = pool.st
		poolSt.mu.RLock()
		defer poolSt.mu.RUnlock()
		rawPool = poolSt.raw
	}
	var raw *C.serval_stream_decoder_t
	rc := C.serval_stream_decoder_create_with_pool(&c, nil, nil, rawPool, &raw)
	runtime.KeepAlive(poolSt)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	d := &StreamDecoder{st: &decoderState{raw: raw}}
	runtime.SetFinalizer(d, (*StreamDecoder).Close)
	return d, nil
}

type callbackAccessKind uint8

const (
	cbAccessExternal  callbackAccessKind = iota // safe to acquire opMu.Lock()
	cbAccessOwner                               // current goroutine is verified callback owner
	cbAccessAmbiguous                           // callback active, but owner or current GID parse failed (<= 0)
)

// classifyCallbackAccess classifies caller callback ownership while sampling currentGoroutineID()
// AT MOST ONCE per operation (R44-P3-1), preventing any split-observation fallthrough into opMu.Lock()
// if a transient parse failure occurs while cbGID holds a positive owner ID.
func (st *decoderState) classifyCallbackAccess() callbackAccessKind {
	depth := st.cbDepth.Load()
	owner := st.cbGID.Load()
	if depth <= 0 && owner == 0 {
		return cbAccessExternal
	}
	if owner <= 0 {
		if depth > 0 {
			return cbAccessAmbiguous
		}
		return cbAccessExternal
	}
	gid := currentGoroutineID()
	if gid <= 0 {
		if depth > 0 || st.cbDepth.Load() > 0 || st.cbGID.Load() != 0 {
			return cbAccessAmbiguous
		}
		return cbAccessExternal
	}
	if gid == owner {
		return cbAccessOwner
	}
	return cbAccessExternal
}

func (st *decoderState) isCallbackOwner() bool {
	return st.classifyCallbackAccess() == cbAccessOwner
}

func (st *decoderState) enterCallback() int64 {
	gid := currentGoroutineID()
	prev := st.cbGID.Swap(gid)
	st.cbDepth.Add(1)
	return prev
}

func (st *decoderState) exitCallback(prev int64) {
	for {
		cur := st.cbDepth.Load()
		if cur <= 0 {
			break
		}
		if st.cbDepth.CompareAndSwap(cur, cur-1) {
			break
		}
	}
	st.cbGID.Store(prev)
}

func (st *decoderState) flushRetiredLocked() {
	if st.cbDepth.Load() == 0 && len(st.retiredHandles) > 0 {
		for _, h := range st.retiredHandles {
			if h != 0 {
				h.Delete()
			}
		}
		st.retiredHandles = st.retiredHandles[:0]
	}
}

func (st *decoderState) retireHandleLocked(h cgo.Handle) {
	if h == 0 {
		return
	}
	if st.cbDepth.Load() > 0 {
		st.retiredHandles = append(st.retiredHandles, h)
	} else {
		h.Delete()
	}
}

// beginExclusive acquires exclusive access across the ENTIRE native call.
// If allowInCallback is false and the current goroutine is reentrantly inside RecoverCallback,
// it refuses immediately with ErrInvalidArgument without deadlocking; concurrent goroutines block on opMu.
func (d *StreamDecoder) beginExclusive(allowInCallback bool) (*decoderState, *C.serval_stream_decoder_t, bool, bool) {
	if d == nil || d.st == nil {
		return nil, nil, false, false
	}
	st := d.st
	switch st.classifyCallbackAccess() {
	case cbAccessOwner:
		if !allowInCallback || st.raw == nil {
			return nil, nil, false, true
		}
		return st, st.raw, true, true
	case cbAccessAmbiguous:
		return nil, nil, false, true
	}
	st.opMu.Lock()
	if st.raw == nil {
		st.opMu.Unlock()
		return nil, nil, false, false
	}
	return st, st.raw, true, false
}

func endExclusive(st *decoderState, reentrant bool) {
	if !reentrant {
		st.flushRetiredLocked()
		st.opMu.Unlock()
	}
}

func (d *StreamDecoder) Close() error {
	if d == nil || d.st == nil {
		return nil
	}
	st := d.st
	if st.classifyCallbackAccess() != cbAccessExternal {
		return ErrInvalidArgument
	}
	st.opMu.Lock()
	defer st.opMu.Unlock()
	if st.raw == nil {
		return nil
	}
	if st.cbDepth.Load() > 0 {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_decoder_destroy(st.raw)
	if rc == C.SERVAL_STATUS_OK {
		runtime.SetFinalizer(d, nil)
		st.raw = nil
		st.destroyCount.Add(1)
		if st.cbHandle != 0 {
			st.cbHandle.Delete()
			st.cbHandle = 0
		}
		st.flushRetiredLocked()
	}
	return checkStatus(rc)
}

func (d *StreamDecoder) SetRecoverCallback(cb RecoverCallback) error {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	var newH cgo.Handle
	if cb != nil {
		newH = cgo.NewHandle(&callbackEntry{st: st, cb: cb})
	}
	rc := C.serval_go_set_recover_callback(raw, C.uintptr_t(newH))
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		if newH != 0 {
			newH.Delete()
		}
		return err
	}
	oldH := st.cbHandle
	st.cbHandle = newH
	st.retireHandleLocked(oldH)
	return nil
}

func (d *StreamDecoder) Reset(cfg *StreamConfig) error {
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	var cPtr *C.serval_stream_config_t
	if cfg != nil {
		c := cfg.toC()
		cPtr = &c
	}
	rc := C.serval_stream_decoder_reset(raw, cPtr, nil, nil)
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		return err
	}
	oldH := st.cbHandle
	st.cbHandle = 0
	st.retireHandleLocked(oldH)
	return nil
}

func (d *StreamDecoder) SetVerifyWireConsistency(enable bool) error {
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	var v C.uint8_t
	if enable {
		v = 1
	}
	rc := C.serval_stream_decoder_set_verify_wire_consistency(raw, v)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) VerifyWireConsistency() bool {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return false
	}
	defer endExclusive(st, reentrant)
	v := C.serval_stream_decoder_get_verify_wire_consistency(raw) != 0
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) AddSourcePacket(seq uint64, data []byte) error {
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	rc := C.serval_stream_decoder_add_source_packet(raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairPacket(hdr RepairHeader, repairData []byte) error {
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	cHdr := hdr.toC()
	rc := C.serval_stream_decoder_add_repair_packet(raw, &cHdr, bytesPtr(repairData), C.size_t(len(repairData)))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairBatch(hdrs []RepairHeader, repairs [][]byte) error {
	if len(hdrs) != len(repairs) {
		return ErrInvalidArgument
	}
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	if len(hdrs) == 0 {
		return nil
	}
	stride := int(C.serval_stream_decoder_repair_wire_bytes(raw))
	if stride <= 0 || uint64(len(hdrs)) > uint64(maxBatchAllocBytes)/uint64(stride) {
		return ErrInvalidSize
	}
	flat := make([]byte, len(hdrs)*stride)
	cHdrs := make([]C.serval_stream_repair_header_t, len(hdrs))
	for i := range hdrs {
		if len(repairs[i]) != stride {
			return ErrInvalidSize
		}
		cHdrs[i] = hdrs[i].toC()
		copy(flat[i*stride:(i+1)*stride], repairs[i])
	}
	rc := C.serval_go_add_repair_batch_flat(
		raw, &cHdrs[0], bytesPtr(flat), C.size_t(stride), C.uint32_t(len(hdrs)),
	)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairBatchContiguous(hdrs []RepairHeader, repairsData []byte, rowStride int) error {
	if rowStride < 0 {
		return ErrInvalidSize
	}
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	if len(hdrs) == 0 {
		return nil
	}
	wireBytes := int(C.serval_stream_decoder_repair_wire_bytes(raw))
	effStride := rowStride
	if effStride == 0 {
		effStride = wireBytes
	}
	if effStride < wireBytes || effStride <= 0 || uint64(len(hdrs)) > uint64(len(repairsData))/uint64(effStride) {
		return ErrInvalidSize
	}
	cHdrs := make([]C.serval_stream_repair_header_t, len(hdrs))
	for i := range hdrs {
		cHdrs[i] = hdrs[i].toC()
	}
	rc := C.serval_stream_decoder_add_repair_batch_contiguous(
		raw, &cHdrs[0], bytesPtr(repairsData), C.size_t(len(repairsData)), C.size_t(rowStride), C.uint32_t(len(hdrs)),
	)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) RecoveredCount() int {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return 0
	}
	defer endExclusive(st, reentrant)
	v := int(C.serval_stream_decoder_recovered_count(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) PopRecoveredInto(dst []byte) (uint64, int, bool, error) {
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return 0, 0, false, ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	var seq C.uint64_t
	var written C.size_t
	rc := C.serval_stream_decoder_pop_recovered(raw, &seq, bytesPtr(dst), C.size_t(len(dst)), &written)
	runtime.KeepAlive(d)
	if rc == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return 0, 0, false, nil
	}
	if err := checkStatus(rc); err != nil {
		return 0, 0, false, err
	}
	return uint64(seq), int(written), true, nil
}

func (d *StreamDecoder) PopRecovered() (uint64, []byte, bool, error) {
	st, raw, ok, reentrant := d.beginExclusive(false)
	if !ok {
		return 0, nil, false, ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	pktBytes := int(C.serval_stream_decoder_packet_bytes(raw))
	buf := make([]byte, pktBytes)
	var seq C.uint64_t
	var written C.size_t
	rc := C.serval_stream_decoder_pop_recovered(raw, &seq, bytesPtr(buf), C.size_t(len(buf)), &written)
	runtime.KeepAlive(d)
	if rc == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return 0, nil, false, nil
	}
	if err := checkStatus(rc); err != nil {
		return 0, nil, false, err
	}
	return uint64(seq), buf[:int(written)], true, nil
}

func (d *StreamDecoder) HasSourcePacket(seq uint64) bool {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return false
	}
	defer endExclusive(st, reentrant)
	v := C.serval_stream_decoder_has_source_packet(raw, C.uint64_t(seq)) != 0
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) CopySourcePacket(seq uint64) ([]byte, error) {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return nil, ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	buf := make([]byte, int(C.serval_stream_decoder_packet_bytes(raw)))
	var written C.size_t
	rc := C.serval_stream_decoder_copy_source_packet(
		raw, C.uint64_t(seq), bytesPtr(buf), C.size_t(len(buf)), &written,
	)
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return buf[:int(written)], nil
}

func (d *StreamDecoder) PacketBytes() int {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return 0
	}
	defer endExclusive(st, reentrant)
	v := int(C.serval_stream_decoder_packet_bytes(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) RepairWireBytes() int {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return 0
	}
	defer endExclusive(st, reentrant)
	v := int(C.serval_stream_decoder_repair_wire_bytes(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) WindowSize() uint32 {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return 0
	}
	defer endExclusive(st, reentrant)
	v := uint32(C.serval_stream_decoder_window_size(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) ActiveEquationCount() uint32 {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return 0
	}
	defer endExclusive(st, reentrant)
	v := uint32(C.serval_stream_decoder_active_equation_count(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) UnresolvedErasureCount() uint32 {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return 0
	}
	defer endExclusive(st, reentrant)
	v := uint32(C.serval_stream_decoder_unresolved_erasure_count(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) NumThreads() uint32 {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return 0
	}
	defer endExclusive(st, reentrant)
	v := uint32(C.serval_stream_decoder_num_threads(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) Stats() (StreamDecoderStats, error) {
	st, raw, ok, reentrant := d.beginExclusive(true)
	if !ok {
		return StreamDecoderStats{}, ErrInvalidArgument
	}
	defer endExclusive(st, reentrant)
	var c C.serval_stream_decoder_stats_t
	rc := C.serval_stream_decoder_stats(raw, &c)
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		return StreamDecoderStats{}, err
	}
	return StreamDecoderStats{
		SourceReceived:           uint64(c.source_received),
		RepairsReceived:          uint64(c.repairs_received),
		PacketsRecovered:         uint64(c.packets_recovered),
		Stage1ChunkCancellations: uint64(c.stage1_chunk_cancellations),
		Stage2ChunkCancellations: uint64(c.stage2_chunk_cancellations),
		Stage3Deg1Peels:          uint64(c.stage3_deg1_peels),
		Stage3DenseCauchySolves:  uint64(c.stage3_dense_cauchy_solves),
		Stage3StaircasePivots:    uint64(c.stage3_staircase_pivots),
		SingularHolds:            uint64(c.singular_holds),
	}, nil
}
