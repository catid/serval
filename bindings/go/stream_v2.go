package serval

/*
#include "serval/serval_c.h"
#include "serval_go_bridge.h"
*/
import "C"

import (
	"runtime"
	"sync"
	"unsafe"
)

type WireProfile uint32

const (
	WireV1          WireProfile = C.SERVAL_WIRE_V1
	WireV2StreamR4  WireProfile = C.SERVAL_WIRE_V2_STREAM_R4
	WireV2StreamT32 WireProfile = C.SERVAL_WIRE_V2_STREAM_T32
	WireV2StreamT64 WireProfile = C.SERVAL_WIRE_V2_STREAM_T64
)

func WireProfileName(p WireProfile) string {
	return C.GoString(C.serval_wire_profile_name(C.serval_wire_profile_t(p)))
}

type V2CodingLaw uint32

const (
	V2LawDefault V2CodingLaw = C.SERVAL_V2_LAW_DEFAULT
	V2LawR4D5    V2CodingLaw = C.SERVAL_V2_LAW_R4_D5
	V2LawR6Ortho V2CodingLaw = C.SERVAL_V2_LAW_R6_ORTHO
)

type V2Flags uint32

const (
	V2FlagLazyFullScan  V2Flags = C.SERVAL_V2_FLAG_LAZY_FULL_SCAN
	V2FlagRefShake128   V2Flags = C.SERVAL_V2_FLAG_REF_SHAKE128
	V2FlagM2LazyHorizon V2Flags = C.SERVAL_V2_FLAG_M2_LAZY_HORIZON
)

// V2Options wraps the 160-byte serval_v2_options_t record.
type V2Options struct {
	raw C.serval_v2_options_t
}

func DefaultV2Options(profile WireProfile) (V2Options, error) {
	var o V2Options
	rc := C.serval_stream_v2_config_default(&o.raw, C.serval_wire_profile_t(profile))
	if err := checkStatus(rc); err != nil {
		return V2Options{}, err
	}
	return o, nil
}

func (o *V2Options) SetWindow(w uint32)              { o.raw.w = C.uint32_t(w) }
func (o *V2Options) SetPacketBytes(s uint32)         { o.raw.packet_bytes = C.uint32_t(s) }
func (o *V2Options) SetCodingLaw(law V2CodingLaw)    { o.raw.coding_law = C.uint32_t(law) }
func (o *V2Options) SetFlags(flags V2Flags)          { o.raw.flags = C.uint32_t(flags) }
func (o *V2Options) SetUCap(u uint32)                { o.raw.u_cap = C.uint32_t(u) }
func (o *V2Options) SetVMax(v uint32)                { o.raw.v_max = C.uint32_t(v) }
func (o *V2Options) SetReorderCapacity(r uint32)     { o.raw.reorder_capacity = C.uint32_t(r) }
func (o *V2Options) SetPendingCapacity(p uint32)     { o.raw.pending_capacity = C.uint32_t(p) }
func (o *V2Options) SetSessionEpoch(epoch uint64)    { o.raw.session_epoch = C.uint64_t(epoch) }
func (o *V2Options) SetCodeSeed(seed [32]byte) {
	for i := 0; i < 32; i++ {
		o.raw.code_seed[i] = C.uint8_t(seed[i])
	}
}
func (o V2Options) PacketBytes() uint32 { return uint32(o.raw.packet_bytes) }
func (o V2Options) Window() uint32      { return uint32(o.raw.w) }
func (o V2Options) Profile() WireProfile { return WireProfile(o.raw.profile) }

func StreamV2EncoderWorkspaceBytes(opts V2Options) (int, error) {
	var n C.size_t
	if err := checkStatus(C.serval_stream_v2_encoder_workspace_bytes(&opts.raw, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

func StreamV2DecoderWorkspaceBytes(opts V2Options) (int, error) {
	var n C.size_t
	if err := checkStatus(C.serval_stream_v2_decoder_workspace_bytes(&opts.raw, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

// StreamV2Encoder is a Serval v2 streaming encoder (R4 / R4_D5 / R6_ORTHO / T32).
// Operations and Close are serialized by an internal mutex.
type StreamV2Encoder struct {
	mu        sync.Mutex
	raw       *C.serval_stream_v2_encoder_t
	workspace unsafe.Pointer
	opts      V2Options
}

func NewStreamV2Encoder(opts V2Options) (*StreamV2Encoder, error) {
	wsBytes, err := StreamV2EncoderWorkspaceBytes(opts)
	if err != nil {
		return nil, err
	}
	ws := C.serval_go_aligned_alloc(64, C.size_t(wsBytes))
	if ws == nil {
		return nil, ErrOutOfMemory
	}
	var raw *C.serval_stream_v2_encoder_t
	if err := checkStatus(C.serval_stream_v2_encoder_create(&opts.raw, ws, C.size_t(wsBytes), &raw)); err != nil {
		C.serval_go_aligned_free(ws)
		return nil, err
	}
	e := &StreamV2Encoder{raw: raw, workspace: ws, opts: opts}
	runtime.SetFinalizer(e, (*StreamV2Encoder).Close)
	return e, nil
}

func (e *StreamV2Encoder) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	runtime.SetFinalizer(e, nil)
	if e.raw != nil {
		C.serval_stream_v2_encoder_destroy(e.raw)
		e.raw = nil
	}
	if e.workspace != nil {
		C.serval_go_aligned_free(e.workspace)
		e.workspace = nil
	}
	return nil
}

func (e *StreamV2Encoder) Reset(sessionEpoch uint64) error {
	if e == nil {
		return ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_encoder_reset(e.raw, C.uint64_t(sessionEpoch))
	runtime.KeepAlive(e)
	return checkStatus(rc)
}

func (e *StreamV2Encoder) AddSource(seq uint64, data []byte) error {
	if e == nil {
		return ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_encoder_add_source(e.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(e)
	return checkStatus(rc)
}

func (e *StreamV2Encoder) EmitRepairInto(repairOrd uint64, dst []byte) (int, error) {
	if e == nil {
		return 0, ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.raw == nil {
		return 0, ErrInvalidArgument
	}
	var written C.size_t
	rc := C.serval_stream_v2_encoder_emit_repair(
		e.raw, C.uint64_t(repairOrd), bytesPtr(dst), C.size_t(len(dst)), &written,
	)
	runtime.KeepAlive(e)
	if err := checkStatus(rc); err != nil {
		return 0, err
	}
	return int(written), nil
}

func (e *StreamV2Encoder) EmitRepair(repairOrd uint64) ([]byte, error) {
	if e == nil {
		return nil, ErrInvalidArgument
	}
	capBytes := int(e.opts.PacketBytes())
	if e.opts.Profile() == WireV2StreamT32 {
		capBytes += 3
	}
	buf := make([]byte, capBytes)
	n, err := e.EmitRepairInto(repairOrd, buf)
	if err != nil {
		return nil, err
	}
	return buf[:n], nil
}

// StreamV2Decoder is a Serval v2 streaming decoder (M2-DEC for R4/R6 and T32).
// Operations and Close are serialized by an internal mutex.
type StreamV2Decoder struct {
	mu        sync.Mutex
	raw       *C.serval_stream_v2_decoder_t
	workspace unsafe.Pointer
	opts      V2Options
}

func NewStreamV2Decoder(opts V2Options) (*StreamV2Decoder, error) {
	wsBytes, err := StreamV2DecoderWorkspaceBytes(opts)
	if err != nil {
		return nil, err
	}
	ws := C.serval_go_aligned_alloc(64, C.size_t(wsBytes))
	if ws == nil {
		return nil, ErrOutOfMemory
	}
	var raw *C.serval_stream_v2_decoder_t
	if err := checkStatus(C.serval_stream_v2_decoder_create(&opts.raw, ws, C.size_t(wsBytes), &raw)); err != nil {
		C.serval_go_aligned_free(ws)
		return nil, err
	}
	d := &StreamV2Decoder{raw: raw, workspace: ws, opts: opts}
	runtime.SetFinalizer(d, (*StreamV2Decoder).Close)
	return d, nil
}

func (d *StreamV2Decoder) Close() error {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	runtime.SetFinalizer(d, nil)
	if d.raw != nil {
		C.serval_stream_v2_decoder_destroy(d.raw)
		d.raw = nil
	}
	if d.workspace != nil {
		C.serval_go_aligned_free(d.workspace)
		d.workspace = nil
	}
	return nil
}

func (d *StreamV2Decoder) Reset(sessionEpoch uint64) error {
	if d == nil {
		return ErrInvalidArgument
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_decoder_reset(d.raw, C.uint64_t(sessionEpoch))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamV2Decoder) AddSource(seq uint64, data []byte) error {
	if d == nil {
		return ErrInvalidArgument
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_decoder_add_source(d.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamV2Decoder) AddRepair(repairOrd, newestSeq uint64, wire []byte) error {
	if d == nil {
		return ErrInvalidArgument
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_decoder_add_repair(
		d.raw, C.uint64_t(repairOrd), C.uint64_t(newestSeq), bytesPtr(wire), C.size_t(len(wire)),
	)
	runtime.KeepAlive(d)
	return checkStatus(rc)
}

func (d *StreamV2Decoder) PopRecoveredInto(dst []byte) (uint64, int, bool, error) {
	if d == nil {
		return 0, 0, false, ErrInvalidArgument
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return 0, 0, false, ErrInvalidArgument
	}
	var seq C.uint64_t
	var written C.size_t
	rc := C.serval_stream_v2_decoder_pop_recovered(d.raw, &seq, bytesPtr(dst), C.size_t(len(dst)), &written)
	runtime.KeepAlive(d)
	if rc == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return 0, 0, false, nil
	}
	if err := checkStatus(rc); err != nil {
		return 0, 0, false, err
	}
	return uint64(seq), int(written), true, nil
}

func (d *StreamV2Decoder) PopRecovered() (uint64, []byte, bool, error) {
	if d == nil {
		return 0, nil, false, ErrInvalidArgument
	}
	buf := make([]byte, d.opts.PacketBytes())
	seq, n, ok, err := d.PopRecoveredInto(buf)
	if !ok || err != nil {
		return 0, nil, ok, err
	}
	return seq, buf[:n], true, nil
}
