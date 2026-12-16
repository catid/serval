package serval

/*
#include "serval/serval_c.h"
#include "serval_go_bridge.h"
*/
import "C"

import (
	"runtime"
	"runtime/cgo"
)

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
type StreamEncoder struct {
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
	if e == nil || e.raw == nil {
		return nil
	}
	runtime.SetFinalizer(e, nil)
	rc := C.serval_stream_encoder_destroy(e.raw)
	e.raw = nil
	return checkStatus(rc)
}

func (e *StreamEncoder) Reset(cfg *StreamConfig) error {
	if e == nil || e.raw == nil {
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
	if e == nil || e.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_encoder_add_source_packet(e.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(e)
	return checkStatus(rc)
}

func (e *StreamEncoder) AdvanceWindow(newWinStart uint64) error {
	if e == nil || e.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_encoder_advance_window(e.raw, C.uint64_t(newWinStart))
	runtime.KeepAlive(e)
	return checkStatus(rc)
}

func (e *StreamEncoder) EmitRepairInto(dst []byte) (RepairHeader, error) {
	if e == nil || e.raw == nil {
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
	if e == nil || e.raw == nil {
		return RepairHeader{}, nil, ErrInvalidArgument
	}
	buf := make([]byte, e.RepairWireBytes())
	hdr, err := e.EmitRepairInto(buf)
	if err != nil {
		return RepairHeader{}, nil, err
	}
	return hdr, buf, nil
}

func (e *StreamEncoder) EmitRepairBatch(count uint32) ([]RepairHeader, [][]byte, error) {
	if e == nil || e.raw == nil {
		return nil, nil, ErrInvalidArgument
	}
	if count == 0 {
		return nil, nil, nil
	}
	stride := e.RepairWireBytes()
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
	if e == nil || e.raw == nil {
		return nil, ErrInvalidArgument
	}
	if count == 0 {
		return nil, nil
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
	if e == nil || e.raw == nil {
		return 0
	}
	v := int(C.serval_stream_encoder_packet_bytes(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) RepairWireBytes() int {
	if e == nil || e.raw == nil {
		return 0
	}
	v := int(C.serval_stream_encoder_repair_wire_bytes(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) WindowSize() uint32 {
	if e == nil || e.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_window_size(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) WindowStart() uint64 {
	if e == nil || e.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_window_start(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) WindowEndExclusive() uint64 {
	if e == nil || e.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_window_end_exclusive(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) ActiveWindowCount() uint32 {
	if e == nil || e.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_active_window_count(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) NextRepairSeq() uint64 {
	if e == nil || e.raw == nil {
		return 0
	}
	v := uint64(C.serval_stream_encoder_next_repair_seq(e.raw))
	runtime.KeepAlive(e)
	return v
}
func (e *StreamEncoder) NumThreads() uint32 {
	if e == nil || e.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_encoder_num_threads(e.raw))
	runtime.KeepAlive(e)
	return v
}

// StreamDecoder is a Serval v1 causal sliding-window decoder.
type StreamDecoder struct {
	raw      *C.serval_stream_decoder_t
	cbHandle cgo.Handle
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

func (d *StreamDecoder) Close() error {
	if d == nil || d.raw == nil {
		return nil
	}
	runtime.SetFinalizer(d, nil)
	rc := C.serval_stream_decoder_destroy(d.raw)
	if rc == C.SERVAL_STATUS_OK {
		d.raw = nil
		if d.cbHandle != 0 {
			d.cbHandle.Delete()
			d.cbHandle = 0
		}
	}
	return checkStatus(rc)
}

func (d *StreamDecoder) SetRecoverCallback(cb RecoverCallback) error {
	if d == nil || d.raw == nil {
		return ErrInvalidArgument
	}
	var newH cgo.Handle
	if cb != nil {
		newH = cgo.NewHandle(cb)
	}
	rc := C.serval_go_set_recover_callback(d.raw, C.uintptr_t(newH))
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		if newH != 0 {
			newH.Delete()
		}
		return err
	}
	if d.cbHandle != 0 {
		d.cbHandle.Delete()
	}
	d.cbHandle = newH
	return nil
}

func (d *StreamDecoder) Reset(cfg *StreamConfig) error {
	if d == nil || d.raw == nil {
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
	if d.cbHandle != 0 {
		d.cbHandle.Delete()
		d.cbHandle = 0
	}
	return nil
}

func (d *StreamDecoder) SetVerifyWireConsistency(enable bool) error {
	if d == nil || d.raw == nil {
		return ErrInvalidArgument
	}
	var v C.uint8_t
	if enable {
		v = 1
	}
	rc := C.serval_stream_decoder_set_verify_wire_consistency(d.raw, v)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) VerifyWireConsistency() bool {
	if d == nil || d.raw == nil {
		return false
	}
	v := C.serval_stream_decoder_get_verify_wire_consistency(d.raw) != 0
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) AddSourcePacket(seq uint64, data []byte) error {
	if d == nil || d.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_decoder_add_source_packet(d.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairPacket(hdr RepairHeader, repairData []byte) error {
	if d == nil || d.raw == nil {
		return ErrInvalidArgument
	}
	cHdr := hdr.toC()
	rc := C.serval_stream_decoder_add_repair_packet(d.raw, &cHdr, bytesPtr(repairData), C.size_t(len(repairData)))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairBatch(hdrs []RepairHeader, repairs [][]byte) error {
	if d == nil || d.raw == nil || len(hdrs) != len(repairs) {
		return ErrInvalidArgument
	}
	if len(hdrs) == 0 {
		return nil
	}
	stride := d.RepairWireBytes()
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
		d.raw, &cHdrs[0], bytesPtr(flat), C.size_t(stride), C.uint32_t(len(hdrs)),
	)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) AddRepairBatchContiguous(hdrs []RepairHeader, repairsData []byte, rowStride int) error {
	if d == nil || d.raw == nil {
		return ErrInvalidArgument
	}
	if len(hdrs) == 0 {
		return nil
	}
	cHdrs := make([]C.serval_stream_repair_header_t, len(hdrs))
	for i := range hdrs {
		cHdrs[i] = hdrs[i].toC()
	}
	rc := C.serval_stream_decoder_add_repair_batch_contiguous(
		d.raw, &cHdrs[0], bytesPtr(repairsData), C.size_t(len(repairsData)), C.size_t(rowStride), C.uint32_t(len(hdrs)),
	)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamDecoder) RecoveredCount() int {
	if d == nil || d.raw == nil {
		return 0
	}
	v := int(C.serval_stream_decoder_recovered_count(d.raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) PopRecoveredInto(dst []byte) (uint64, int, bool, error) {
	if d == nil || d.raw == nil {
		return 0, 0, false, ErrInvalidArgument
	}
	var seq C.uint64_t
	var written C.size_t
	rc := C.serval_stream_decoder_pop_recovered(d.raw, &seq, bytesPtr(dst), C.size_t(len(dst)), &written)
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
	if d == nil || d.raw == nil {
		return 0, nil, false, ErrInvalidArgument
	}
	buf := make([]byte, d.PacketBytes())
	seq, n, ok, err := d.PopRecoveredInto(buf)
	if !ok || err != nil {
		return 0, nil, ok, err
	}
	return seq, buf[:n], true, nil
}

func (d *StreamDecoder) HasSourcePacket(seq uint64) bool {
	if d == nil || d.raw == nil {
		return false
	}
	v := C.serval_stream_decoder_has_source_packet(d.raw, C.uint64_t(seq)) != 0
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) CopySourcePacket(seq uint64) ([]byte, error) {
	if d == nil || d.raw == nil {
		return nil, ErrInvalidArgument
	}
	buf := make([]byte, d.PacketBytes())
	var written C.size_t
	rc := C.serval_stream_decoder_copy_source_packet(
		d.raw, C.uint64_t(seq), bytesPtr(buf), C.size_t(len(buf)), &written,
	)
	runtime.KeepAlive(d)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return buf[:int(written)], nil
}

func (d *StreamDecoder) PacketBytes() int {
	if d == nil || d.raw == nil {
		return 0
	}
	v := int(C.serval_stream_decoder_packet_bytes(d.raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) RepairWireBytes() int {
	if d == nil || d.raw == nil {
		return 0
	}
	v := int(C.serval_stream_decoder_repair_wire_bytes(d.raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) WindowSize() uint32 {
	if d == nil || d.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_decoder_window_size(d.raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) ActiveEquationCount() uint32 {
	if d == nil || d.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_decoder_active_equation_count(d.raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) UnresolvedErasureCount() uint32 {
	if d == nil || d.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_decoder_unresolved_erasure_count(d.raw))
	runtime.KeepAlive(d)
	return v
}
func (d *StreamDecoder) NumThreads() uint32 {
	if d == nil || d.raw == nil {
		return 0
	}
	v := uint32(C.serval_stream_decoder_num_threads(d.raw))
	runtime.KeepAlive(d)
	return v
}

func (d *StreamDecoder) Stats() (StreamDecoderStats, error) {
	if d == nil || d.raw == nil {
		return StreamDecoderStats{}, ErrInvalidArgument
	}
	var c C.serval_stream_decoder_stats_t
	rc := C.serval_stream_decoder_stats(d.raw, &c)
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
