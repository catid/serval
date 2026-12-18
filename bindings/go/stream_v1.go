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

// StreamEncoder is a Serval v1 causal sliding-window encoder.
// Operations and Close are serialized by an internal mutex.
type StreamEncoder struct {
	mu  sync.Mutex
	raw *C.serval_stream_encoder_t
}

func NewStreamEncoder(cfg StreamConfig) (*StreamEncoder, error) {
	c := cfg.toC()
	var raw *C.serval_stream_encoder_t
	if err := checkStatus(C.serval_stream_encoder_create(&c, &raw)); err != nil {
		return nil, err
	}
	e := &StreamEncoder{raw: raw}
	runtime.SetFinalizer(e, (*StreamEncoder).Close)
	return e, nil
}

func NewStreamEncoderWithPool(cfg StreamConfig, pool *ThreadPool) (*StreamEncoder, error) {
	c := cfg.toC()
	var rawPool *C.serval_thread_pool_t
	if pool != nil {
		pool.mu.RLock()
		defer pool.mu.RUnlock()
		rawPool = pool.raw
	}
	var raw *C.serval_stream_encoder_t
	rc := C.serval_stream_encoder_create_with_pool(&c, rawPool, &raw)
	runtime.KeepAlive(pool)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	e := &StreamEncoder{raw: raw}
	runtime.SetFinalizer(e, (*StreamEncoder).Close)
	return e, nil
}

func (e *StreamEncoder) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return nil
	}
	rc := C.serval_stream_encoder_destroy(e.raw)
	if rc == C.SERVAL_STATUS_OK {
		runtime.SetFinalizer(e, nil)
		e.raw = nil
	}
	return checkStatus(rc)
}

func (e *StreamEncoder) Reset(cfg *StreamConfig) error {
	if e == nil {
		return ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return ErrInvalidArgument
	}
	var cPtr *C.serval_stream_config_t
	if cfg != nil {
		c := cfg.toC()
		cPtr = &c
	}
	rc := C.serval_stream_encoder_reset(e.raw, cPtr)
	runtime.KeepAlive(e)
	return checkStatus(rc)
}

func (e *StreamEncoder) AddSourcePacket(seq uint64, data []byte) error {
	if e == nil {
		return ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_encoder_add_source_packet(e.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(e)
	return checkStatus(rc)
}

func (e *StreamEncoder) AdvanceWindow(newWinStart uint64) error {
	if e == nil {
		return ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_encoder_advance_window(e.raw, C.uint64_t(newWinStart))
	runtime.KeepAlive(e)
	return checkStatus(rc)
}

func (e *StreamEncoder) EmitRepairInto(dst []byte) (RepairHeader, error) {
	if e == nil {
		return RepairHeader{}, ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return RepairHeader{}, ErrInvalidArgument
	}
	var cHdr C.serval_stream_repair_header_t
	rc := C.serval_stream_encoder_emit_repair(e.raw, bytesPtr(dst), C.size_t(len(dst)), &cHdr)
	runtime.KeepAlive(e)
	if err := checkStatus(rc); err != nil {
		return RepairHeader{}, err
	}
	return repairHeaderFromC(cHdr), nil
}

func (e *StreamEncoder) EmitRepair() (RepairHeader, []byte, error) {
	if e == nil {
		return RepairHeader{}, nil, ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return RepairHeader{}, nil, ErrInvalidArgument
	}
	wireBytes := int(C.serval_stream_encoder_repair_wire_bytes(e.raw))
	buf := make([]byte, wireBytes)
	var cHdr C.serval_stream_repair_header_t
	rc := C.serval_stream_encoder_emit_repair(e.raw, bytesPtr(buf), C.size_t(len(buf)), &cHdr)
	runtime.KeepAlive(e)
	if err := checkStatus(rc); err != nil {
		return RepairHeader{}, nil, err
	}
	return repairHeaderFromC(cHdr), buf, nil
}

func (e *StreamEncoder) EmitRepairBatch(count uint32) ([]RepairHeader, [][]byte, error) {
	if e == nil {
		return nil, nil, ErrInvalidArgument
	}
	if count == 0 {
		return nil, nil, nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return nil, nil, ErrInvalidArgument
	}
	stride := int(C.serval_stream_encoder_repair_wire_bytes(e.raw))
	if stride <= 0 || uint64(count) > uint64(maxBatchAllocBytes)/uint64(stride) {
		return nil, nil, ErrInvalidSize
	}
	flat := make([]byte, int(count)*stride)
	cHdrs := make([]C.serval_stream_repair_header_t, count)
	rc := C.serval_go_emit_repair_batch_flat(
		e.raw, C.uint32_t(count), bytesPtr(flat), C.size_t(stride), &cHdrs[0],
	)
	runtime.KeepAlive(e)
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
	if e == nil {
		return nil, ErrInvalidArgument
	}
	if count == 0 {
		return nil, nil
	}
	if rowStride < 0 {
		return nil, ErrInvalidSize
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return nil, ErrInvalidArgument
	}
	wireBytes := int(C.serval_stream_encoder_repair_wire_bytes(e.raw))
	effStride := rowStride
	if effStride == 0 {
		effStride = wireBytes
	}
	if effStride < wireBytes || effStride <= 0 || uint64(count) > uint64(len(outData))/uint64(effStride) {
		return nil, ErrInvalidSize
	}
	cHdrs := make([]C.serval_stream_repair_header_t, count)
	rc := C.serval_stream_encoder_emit_repair_batch_contiguous(
		e.raw, C.uint32_t(count), bytesPtr(outData), C.size_t(len(outData)), C.size_t(rowStride), &cHdrs[0],
	)
	runtime.KeepAlive(e)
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
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := int(C.serval_stream_encoder_packet_bytes(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) RepairWireBytes() int {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := int(C.serval_stream_encoder_repair_wire_bytes(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) WindowSize() uint32 {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_window_size(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) WindowStart() uint64 {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_window_start(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) WindowEndExclusive() uint64 {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_window_end_exclusive(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) ActiveWindowCount() uint32 {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_active_window_count(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) NextRepairSeq() uint64 {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_next_repair_seq(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) NumThreads() uint32 {
	if e == nil {
		return 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_num_threads(e.raw))
	runtime.KeepAlive(e)
	return v
}

// StreamDecoder is a Serval v1 causal sliding-window decoder.
// Close and state mutations are synchronized; reentrant calls from inside RecoverCallback are deadlock-free.
type StreamDecoder struct {
	mu             sync.Mutex
	raw            *C.serval_stream_decoder_t
	cbHandle       cgo.Handle
	inFlight       int
	cbDepth        int
	retiredHandles []cgo.Handle
}

func NewStreamDecoder(cfg StreamConfig) (*StreamDecoder, error) {
	c := cfg.toC()
	var raw *C.serval_stream_decoder_t
	if err := checkStatus(C.serval_stream_decoder_create(&c, nil, nil, &raw)); err != nil {
		return nil, err
	}
	d := &StreamDecoder{raw: raw}
	runtime.SetFinalizer(d, (*StreamDecoder).Close)
	return d, nil
}

func NewStreamDecoderWithPool(cfg StreamConfig, pool *ThreadPool) (*StreamDecoder, error) {
	c := cfg.toC()
	var rawPool *C.serval_thread_pool_t
	if pool != nil {
		pool.mu.RLock()
		defer pool.mu.RUnlock()
		rawPool = pool.raw
	}
	var raw *C.serval_stream_decoder_t
	rc := C.serval_stream_decoder_create_with_pool(&c, nil, nil, rawPool, &raw)
	runtime.KeepAlive(pool)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	d := &StreamDecoder{raw: raw}
	runtime.SetFinalizer(d, (*StreamDecoder).Close)
	return d, nil
}

func (d *StreamDecoder) flushRetiredLocked() {
	if d.inFlight == 0 && d.cbDepth == 0 && len(d.retiredHandles) > 0 {
		for _, h := range d.retiredHandles {
			if h != 0 {
				h.Delete()
			}
		}
		d.retiredHandles = d.retiredHandles[:0]
	}
}

func (d *StreamDecoder) retireHandleLocked(h cgo.Handle) {
	if h == 0 {
		return
	}
	if d.inFlight > 0 || d.cbDepth > 0 {
		d.retiredHandles = append(d.retiredHandles, h)
	} else {
		h.Delete()
	}
}

func (d *StreamDecoder) enterCallback() {
	d.mu.Lock()
	d.cbDepth++
	d.mu.Unlock()
}

func (d *StreamDecoder) exitCallback() {
	d.mu.Lock()
	if d.cbDepth > 0 {
		d.cbDepth--
	}
	d.flushRetiredLocked()
	d.mu.Unlock()
}

func (d *StreamDecoder) beginOp() (*C.serval_stream_decoder_t, bool) {
	if d == nil {
		return nil, false
	}
	d.mu.Lock()
	if d.raw == nil {
		d.mu.Unlock()
		return nil, false
	}
	d.inFlight++
	raw := d.raw
	d.mu.Unlock()
	return raw, true
}

func (d *StreamDecoder) endOp() {
	d.mu.Lock()
	if d.inFlight > 0 {
		d.inFlight--
	}
	d.flushRetiredLocked()
	d.mu.Unlock()
}

func (d *StreamDecoder) Close() error {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return nil
	}
	if d.cbDepth > 0 || d.inFlight > 0 {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_decoder_destroy(d.raw)
	if rc == C.SERVAL_STATUS_OK {
		runtime.SetFinalizer(d, nil)
		d.raw = nil
		if d.cbHandle != 0 {
			d.cbHandle.Delete()
			d.cbHandle = 0
		}
		d.flushRetiredLocked()
	}
	return checkStatus(rc)
}

func (d *StreamDecoder) SetRecoverCallback(cb RecoverCallback) error {
	if d == nil {
		return ErrInvalidArgument
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return ErrInvalidArgument
	}
	var newH cgo.Handle
	if cb != nil {
		newH = cgo.NewHandle(&callbackEntry{dec: d, cb: cb})
	}
	rc := C.serval_go_set_recover_callback(d.raw, C.uintptr_t(newH))
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		if newH != 0 {
			newH.Delete()
		}
		return err
	}
	oldH := d.cbHandle
	d.cbHandle = newH
	d.retireHandleLocked(oldH)
	return nil
}

func (d *StreamDecoder) Reset(cfg *StreamConfig) error {
	if d == nil {
		return ErrInvalidArgument
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return ErrInvalidArgument
	}
	var cPtr *C.serval_stream_config_t
	if cfg != nil {
		c := cfg.toC()
		cPtr = &c
	}
	rc := C.serval_stream_decoder_reset(d.raw, cPtr, nil, nil)
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		return err
	}
	oldH := d.cbHandle
	d.cbHandle = 0
	d.retireHandleLocked(oldH)
	return nil
}

func (d *StreamDecoder) SetVerifyWireConsistency(enable bool) error {
	raw, ok := d.beginOp()
	if !ok {
		return ErrInvalidArgument
	}
	defer d.endOp()
	var v C.uint8_t
	if enable {
		v = 1
	}
	rc := C.serval_stream_decoder_set_verify_wire_consistency(raw, v)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) VerifyWireConsistency() bool {
	raw, ok := d.beginOp()
	if !ok {
		return false
	}
	defer d.endOp()
	v := C.serval_stream_decoder_get_verify_wire_consistency(raw) != 0
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) AddSourcePacket(seq uint64, data []byte) error {
	raw, ok := d.beginOp()
	if !ok {
		return ErrInvalidArgument
	}
	defer d.endOp()
	rc := C.serval_stream_decoder_add_source_packet(raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairPacket(hdr RepairHeader, repairData []byte) error {
	raw, ok := d.beginOp()
	if !ok {
		return ErrInvalidArgument
	}
	defer d.endOp()
	cHdr := hdr.toC()
	rc := C.serval_stream_decoder_add_repair_packet(raw, &cHdr, bytesPtr(repairData), C.size_t(len(repairData)))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairBatch(hdrs []RepairHeader, repairs [][]byte) error {
	if len(hdrs) != len(repairs) {
		return ErrInvalidArgument
	}
	raw, ok := d.beginOp()
	if !ok {
		return ErrInvalidArgument
	}
	defer d.endOp()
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
	raw, ok := d.beginOp()
	if !ok {
		return ErrInvalidArgument
	}
	defer d.endOp()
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
	raw, ok := d.beginOp()
	if !ok {
		return 0
	}
	defer d.endOp()
	v := int(C.serval_stream_decoder_recovered_count(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) PopRecoveredInto(dst []byte) (uint64, int, bool, error) {
	raw, ok := d.beginOp()
	if !ok {
		return 0, 0, false, ErrInvalidArgument
	}
	defer d.endOp()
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
	raw, ok := d.beginOp()
	if !ok {
		return 0, nil, false, ErrInvalidArgument
	}
	pktBytes := int(C.serval_stream_decoder_packet_bytes(raw))
	d.endOp()
	buf := make([]byte, pktBytes)
	seq, n, okPop, err := d.PopRecoveredInto(buf)
	if !okPop || err != nil {
		return 0, nil, okPop, err
	}
	return seq, buf[:n], true, nil
}

func (d *StreamDecoder) HasSourcePacket(seq uint64) bool {
	raw, ok := d.beginOp()
	if !ok {
		return false
	}
	defer d.endOp()
	v := C.serval_stream_decoder_has_source_packet(raw, C.uint64_t(seq)) != 0
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) CopySourcePacket(seq uint64) ([]byte, error) {
	raw, ok := d.beginOp()
	if !ok {
		return nil, ErrInvalidArgument
	}
	defer d.endOp()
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
	raw, ok := d.beginOp()
	if !ok {
		return 0
	}
	defer d.endOp()
	v := int(C.serval_stream_decoder_packet_bytes(raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) RepairWireBytes() int {
	raw, ok := d.beginOp()
	if !ok {
		return 0
	}
	defer d.endOp()
	v := int(C.serval_stream_decoder_repair_wire_bytes(raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) WindowSize() uint32 {
	raw, ok := d.beginOp()
	if !ok {
		return 0
	}
	defer d.endOp()
	v := uint32(C.serval_stream_decoder_window_size(raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) ActiveEquationCount() uint32 {
	raw, ok := d.beginOp()
	if !ok {
		return 0
	}
	defer d.endOp()
	v := uint32(C.serval_stream_decoder_active_equation_count(raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) UnresolvedErasureCount() uint32 {
	raw, ok := d.beginOp()
	if !ok {
		return 0
	}
	defer d.endOp()
	v := uint32(C.serval_stream_decoder_unresolved_erasure_count(raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) NumThreads() uint32 {
	raw, ok := d.beginOp()
	if !ok {
		return 0
	}
	defer d.endOp()
	v := uint32(C.serval_stream_decoder_num_threads(raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) Stats() (StreamDecoderStats, error) {
	raw, ok := d.beginOp()
	if !ok {
		return StreamDecoderStats{}, ErrInvalidArgument
	}
	defer d.endOp()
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
