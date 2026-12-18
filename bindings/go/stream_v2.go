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
	WireV2StreamUEP WireProfile = C.SERVAL_WIRE_V2_STREAM_UEP
)

func WireProfileName(p WireProfile) string {
	return C.GoString(C.serval_wire_profile_name(C.serval_wire_profile_t(p)))
}

type V2CodingLaw uint32

const (
	V2LawDefault          V2CodingLaw = C.SERVAL_V2_LAW_DEFAULT
	V2LawR4D5             V2CodingLaw = C.SERVAL_V2_LAW_R4_D5
	V2LawR6Ortho          V2CodingLaw = C.SERVAL_V2_LAW_R6_ORTHO
	V2LawUep2TierEgs      V2CodingLaw = C.SERVAL_V2_LAW_UEP_2TIER_EGS
	V2LawUep3TierEgs      V2CodingLaw = C.SERVAL_V2_LAW_UEP_3TIER_EGS
	V2LawUepGf8NormCauchy V2CodingLaw = C.SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY
	V2LawUepGf16Cauchy    V2CodingLaw = C.SERVAL_V2_LAW_UEP_GF16_CAUCHY
	V2LawUepGf8SrCohort   V2CodingLaw = C.SERVAL_V2_LAW_UEP_GF8_SR_COHORT
)

type V2Flags uint32

const (
	V2FlagLazyFullScan        V2Flags = C.SERVAL_V2_FLAG_LAZY_FULL_SCAN
	V2FlagRefShake128         V2Flags = C.SERVAL_V2_FLAG_REF_SHAKE128
	V2FlagM2LazyHorizon       V2Flags = C.SERVAL_V2_FLAG_M2_LAZY_HORIZON
	V2FlagUepPrefixTier       V2Flags = C.SERVAL_V2_FLAG_UEP_PREFIX_TIER
	V2FlagUepStrictKnownCheck V2Flags = C.SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK
	V2FlagUepSeparateTier     V2Flags = C.SERVAL_V2_FLAG_UEP_SEPARATE_TIER
)

type UepTier uint8

const (
	UepTierHigh UepTier = C.SERVAL_UEP_TIER_HIGH
	UepTierMid  UepTier = C.SERVAL_UEP_TIER_MID
	UepTierLow  UepTier = C.SERVAL_UEP_TIER_LOW
)

type UepDirective uint32

const (
	UepDirectiveDefault       UepDirective = C.SERVAL_UEP_DIRECTIVE_DEFAULT
	UepDirectiveHighOnly      UepDirective = C.SERVAL_UEP_DIRECTIVE_HIGH_ONLY
	UepDirectiveHighMid       UepDirective = C.SERVAL_UEP_DIRECTIVE_HIGH_MID
	UepDirectiveFull          UepDirective = C.SERVAL_UEP_DIRECTIVE_FULL
	UepDirectiveLatestHighRun UepDirective = C.SERVAL_UEP_DIRECTIVE_LATEST_HIGH_RUN
	UepDirectiveScopedHigh    UepDirective = C.SERVAL_UEP_DIRECTIVE_SCOPED_HIGH
	UepDirectiveScopedHighMid UepDirective = C.SERVAL_UEP_DIRECTIVE_SCOPED_HIGH_MID
	UepDirectiveScopedFull    UepDirective = C.SERVAL_UEP_DIRECTIVE_SCOPED_FULL
)

type UepDecoderStats struct {
	EarlyOutZeroUnknown   uint64
	DependentRepairs      uint64
	InconsistentRejected  uint64
	PoisonedPivotsEvicted uint64
	LatePacketsDropped    uint64
	DeliveryOverflows     uint64
	ProjectedVars         uint64
	SchurHEarlyRecoveries uint64
	TotalRecoveries       uint64
	ActiveVars            uint32
	ActivePivots          uint32
	PendingDeliveries     uint32
}

type UepRecoveredPacket struct {
	Seq     uint64
	Tier    UepTier
	Payload []byte
}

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

func DefaultUepOptions(law V2CodingLaw) (V2Options, error) {
	var o V2Options
	rc := C.serval_stream_v2_uep_config_default(&o.raw, C.serval_v2_coding_law_t(law))
	if err := checkStatus(rc); err != nil {
		return V2Options{}, err
	}
	return o, nil
}

func UepPackRepairOrd(ord31 uint32, directive UepDirective, customSpan uint8, qwireCap uint16) (uint64, error) {
	var out C.uint64_t
	rc := C.serval_stream_v2_uep_pack_repair_ord(
		C.uint32_t(ord31), C.serval_uep_directive_t(directive),
		C.uint8_t(customSpan), C.uint16_t(qwireCap), &out,
	)
	if err := checkStatus(rc); err != nil {
		return 0, err
	}
	return uint64(out), nil
}

func UepRepairMaxWireBytes(opts V2Options) (int, error) {
	var n C.size_t
	if err := checkStatus(C.serval_stream_v2_uep_repair_max_wire_bytes(&opts.raw, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

func (o *V2Options) SetWindow(w uint32)              { o.raw.w = C.uint32_t(w) }
func (o *V2Options) SetPacketBytes(s uint32)         { o.raw.packet_bytes = C.uint32_t(s) }
func (o *V2Options) SetCodingLaw(law V2CodingLaw)    { o.raw.coding_law = C.uint32_t(law) }
func (o *V2Options) SetFlags(flags V2Flags)          { o.raw.flags = C.uint32_t(flags) }
func (o *V2Options) AddFlags(flags V2Flags)          { o.raw.flags |= C.uint32_t(flags) }
func (o *V2Options) SetUCap(u uint32)                { o.raw.u_cap = C.uint32_t(u) }
func (o *V2Options) SetVMax(v uint32)                { o.raw.v_max = C.uint32_t(v) }
func (o *V2Options) SetReorderCapacity(r uint32)     { o.raw.reorder_capacity = C.uint32_t(r) }
func (o *V2Options) SetPendingCapacity(p uint32)     { o.raw.pending_capacity = C.uint32_t(p) }
func (o *V2Options) SetAttempt(attempt uint32)       { o.raw.attempt = C.uint32_t(attempt) }
func (o *V2Options) SetUepSrDegree(degree uint32) error {
	if o.CodingLaw() != V2LawUepGf8SrCohort || (degree != 4 && degree != 6) {
		return ErrInvalidArgument
	}
	o.raw.attempt = C.uint32_t(degree)
	return nil
}
func (o *V2Options) SetSessionEpoch(epoch uint64)    { o.raw.session_epoch = C.uint64_t(epoch) }
func (o *V2Options) SetCodeSeed(seed [32]byte) {
	for i := 0; i < 32; i++ {
		o.raw.code_seed[i] = C.uint8_t(seed[i])
	}
}
func (o V2Options) PacketBytes() uint32   { return uint32(o.raw.packet_bytes) }
func (o V2Options) Window() uint32        { return uint32(o.raw.w) }
func (o V2Options) Profile() WireProfile  { return WireProfile(o.raw.profile) }
func (o V2Options) CodingLaw() V2CodingLaw { return V2CodingLaw(o.raw.coding_law) }
func (o V2Options) Flags() V2Flags        { return V2Flags(o.raw.flags) }
func (o V2Options) Attempt() uint32       { return uint32(o.raw.attempt) }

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

type streamV2EncoderState struct {
	mu        sync.Mutex
	raw       *C.serval_stream_v2_encoder_t
	workspace unsafe.Pointer
	opts      V2Options
}

func (st *streamV2EncoderState) close() error {
	if st == nil {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil && st.workspace == nil {
		return nil
	}
	runtime.SetFinalizer(st, nil)
	if st.raw != nil {
		C.serval_stream_v2_encoder_destroy(st.raw)
		st.raw = nil
	}
	if st.workspace != nil {
		C.serval_go_aligned_free(st.workspace)
		st.workspace = nil
	}
	return nil
}

// StreamV2Encoder is a Serval v2 streaming encoder (R4 / R4_D5 / R6_ORTHO / T32 / STREAM_UEP).
// Native ownership, synchronization, and GC finalization live in a shared heap state so
// shallow value copies never double-free or race on Close.
type StreamV2Encoder struct {
	st *streamV2EncoderState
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
	st := &streamV2EncoderState{raw: raw, workspace: ws, opts: opts}
	runtime.SetFinalizer(st, (*streamV2EncoderState).close)
	return &StreamV2Encoder{st: st}, nil
}

func (e *StreamV2Encoder) Close() error {
	if e == nil || e.st == nil {
		return nil
	}
	return e.st.close()
}

func (e *StreamV2Encoder) Reset(sessionEpoch uint64) error {
	if e == nil || e.st == nil {
		return ErrInvalidArgument
	}
	st := e.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_encoder_reset(st.raw, C.uint64_t(sessionEpoch))
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (e *StreamV2Encoder) AddSource(seq uint64, data []byte) error {
	if e == nil || e.st == nil {
		return ErrInvalidArgument
	}
	st := e.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_encoder_add_source(st.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (e *StreamV2Encoder) EmitRepairInto(repairOrd uint64, dst []byte) (int, error) {
	if e == nil || e.st == nil {
		return 0, ErrInvalidArgument
	}
	st := e.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return 0, ErrInvalidArgument
	}
	var written C.size_t
	rc := C.serval_stream_v2_encoder_emit_repair(
		st.raw, C.uint64_t(repairOrd), bytesPtr(dst), C.size_t(len(dst)), &written,
	)
	runtime.KeepAlive(st)
	if err := checkStatus(rc); err != nil {
		return 0, err
	}
	return int(written), nil
}

func (e *StreamV2Encoder) EmitRepair(repairOrd uint64) ([]byte, error) {
	if e == nil || e.st == nil {
		return nil, ErrInvalidArgument
	}
	opts := e.st.opts
	capBytes := int(opts.PacketBytes())
	if opts.Profile() == WireV2StreamUEP {
		mw, err := UepRepairMaxWireBytes(opts)
		if err != nil {
			return nil, err
		}
		capBytes = mw
	} else if opts.Profile() == WireV2StreamT32 {
		capBytes += 3
	}
	buf := make([]byte, capBytes)
	n, err := e.EmitRepairInto(repairOrd, buf)
	if err != nil {
		return nil, err
	}
	return buf[:n], nil
}

type streamV2DecoderState struct {
	mu        sync.Mutex
	raw       *C.serval_stream_v2_decoder_t
	workspace unsafe.Pointer
	opts      V2Options
}

func (st *streamV2DecoderState) close() error {
	if st == nil {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil && st.workspace == nil {
		return nil
	}
	runtime.SetFinalizer(st, nil)
	if st.raw != nil {
		C.serval_stream_v2_decoder_destroy(st.raw)
		st.raw = nil
	}
	if st.workspace != nil {
		C.serval_go_aligned_free(st.workspace)
		st.workspace = nil
	}
	return nil
}

// StreamV2Decoder is a Serval v2 streaming decoder (M2-DEC for R4/R6, T32, and STREAM_UEP).
// Native ownership, synchronization, and GC finalization live in a shared heap state so
// shallow value copies never double-free or race on Close.
type StreamV2Decoder struct {
	st *streamV2DecoderState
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
	st := &streamV2DecoderState{raw: raw, workspace: ws, opts: opts}
	runtime.SetFinalizer(st, (*streamV2DecoderState).close)
	return &StreamV2Decoder{st: st}, nil
}

func (d *StreamV2Decoder) Close() error {
	if d == nil || d.st == nil {
		return nil
	}
	return d.st.close()
}

func (d *StreamV2Decoder) Reset(sessionEpoch uint64) error {
	if d == nil || d.st == nil {
		return ErrInvalidArgument
	}
	st := d.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_decoder_reset(st.raw, C.uint64_t(sessionEpoch))
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (d *StreamV2Decoder) AddSource(seq uint64, data []byte) error {
	if d == nil || d.st == nil {
		return ErrInvalidArgument
	}
	st := d.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_decoder_add_source(st.raw, C.uint64_t(seq), bytesPtr(data), C.size_t(len(data)))
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (d *StreamV2Decoder) AddRepair(repairOrd, newestSeq uint64, wire []byte) error {
	if d == nil || d.st == nil {
		return ErrInvalidArgument
	}
	st := d.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_decoder_add_repair(
		st.raw, C.uint64_t(repairOrd), C.uint64_t(newestSeq), bytesPtr(wire), C.size_t(len(wire)),
	)
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (d *StreamV2Decoder) PopRecoveredInto(dst []byte) (uint64, int, bool, error) {
	if d == nil || d.st == nil {
		return 0, 0, false, ErrInvalidArgument
	}
	st := d.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return 0, 0, false, ErrInvalidArgument
	}
	var seq C.uint64_t
	var written C.size_t
	rc := C.serval_stream_v2_decoder_pop_recovered(st.raw, &seq, bytesPtr(dst), C.size_t(len(dst)), &written)
	runtime.KeepAlive(st)
	if rc == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return 0, 0, false, nil
	}
	if err := checkStatus(rc); err != nil {
		return 0, 0, false, err
	}
	return uint64(seq), int(written), true, nil
}

func (d *StreamV2Decoder) PopRecovered() (uint64, []byte, bool, error) {
	if d == nil || d.st == nil {
		return 0, nil, false, ErrInvalidArgument
	}
	buf := make([]byte, d.st.opts.PacketBytes())
	seq, n, ok, err := d.PopRecoveredInto(buf)
	if !ok || err != nil {
		return 0, nil, ok, err
	}
	return seq, buf[:n], true, nil
}

func validateSeparateTierUepOptions(opts V2Options) error {
	if opts.Profile() != WireV2StreamUEP {
		return ErrInvalidArgument
	}
	flags := opts.Flags()
	if (flags&V2FlagUepSeparateTier) == 0 || (flags&V2FlagUepPrefixTier) != 0 {
		return ErrInvalidArgument
	}
	return nil
}

// StreamUepEncoder is a first-class zero-copy Unequal Error Protection (STREAM_UEP) encoder.
type StreamUepEncoder struct {
	inner   *StreamV2Encoder
	maxWire int
}

func NewStreamUepEncoder(opts V2Options) (*StreamUepEncoder, error) {
	if err := validateSeparateTierUepOptions(opts); err != nil {
		return nil, err
	}
	mw, err := UepRepairMaxWireBytes(opts)
	if err != nil {
		return nil, err
	}
	inner, err := NewStreamV2Encoder(opts)
	if err != nil {
		return nil, err
	}
	return &StreamUepEncoder{inner: inner, maxWire: mw}, nil
}

func (e *StreamUepEncoder) Close() error {
	if e == nil || e.inner == nil {
		return nil
	}
	return e.inner.Close()
}

func (e *StreamUepEncoder) Reset(sessionEpoch uint64) error {
	if e == nil || e.inner == nil {
		return ErrInvalidArgument
	}
	return e.inner.Reset(sessionEpoch)
}

func (e *StreamUepEncoder) AddSource(seq uint64, tier UepTier, data []byte) error {
	if e == nil || e.inner == nil || e.inner.st == nil {
		return ErrInvalidArgument
	}
	st := e.inner.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_uep_encoder_add_source(
		st.raw, C.uint64_t(seq), C.serval_uep_tier_t(tier), bytesPtr(data), C.size_t(len(data)),
	)
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (e *StreamUepEncoder) EmitRepairInto(
	ord31 uint32, directive UepDirective, customSpan uint8, qwireCap uint16, dst []byte,
) (int, error) {
	if e == nil || e.inner == nil || e.inner.st == nil {
		return 0, ErrInvalidArgument
	}
	st := e.inner.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return 0, ErrInvalidArgument
	}
	var written C.size_t
	rc := C.serval_stream_v2_uep_encoder_emit_repair(
		st.raw, C.uint32_t(ord31), C.serval_uep_directive_t(directive),
		C.uint8_t(customSpan), C.uint16_t(qwireCap),
		bytesPtr(dst), C.size_t(len(dst)), &written,
	)
	runtime.KeepAlive(st)
	if err := checkStatus(rc); err != nil {
		return 0, err
	}
	return int(written), nil
}

func (e *StreamUepEncoder) EmitRepair(
	ord31 uint32, directive UepDirective, customSpan uint8, qwireCap uint16,
) ([]byte, error) {
	if e == nil || e.inner == nil || e.inner.st == nil {
		return nil, ErrInvalidArgument
	}
	buf := make([]byte, e.maxWire)
	n, err := e.EmitRepairInto(ord31, directive, customSpan, qwireCap, buf)
	if err != nil {
		return nil, err
	}
	return buf[:n], nil
}

// StreamUepDecoder is a first-class zero-copy Unequal Error Protection (STREAM_UEP) decoder.
type StreamUepDecoder struct {
	inner *StreamV2Decoder
}

func NewStreamUepDecoder(opts V2Options) (*StreamUepDecoder, error) {
	if err := validateSeparateTierUepOptions(opts); err != nil {
		return nil, err
	}
	inner, err := NewStreamV2Decoder(opts)
	if err != nil {
		return nil, err
	}
	return &StreamUepDecoder{inner: inner}, nil
}

func (d *StreamUepDecoder) Close() error {
	if d == nil || d.inner == nil {
		return nil
	}
	return d.inner.Close()
}

func (d *StreamUepDecoder) Reset(sessionEpoch uint64) error {
	if d == nil || d.inner == nil {
		return ErrInvalidArgument
	}
	return d.inner.Reset(sessionEpoch)
}

func (d *StreamUepDecoder) AddSource(seq uint64, tier UepTier, data []byte) error {
	if d == nil || d.inner == nil || d.inner.st == nil {
		return ErrInvalidArgument
	}
	st := d.inner.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_uep_decoder_add_source(
		st.raw, C.uint64_t(seq), C.serval_uep_tier_t(tier), bytesPtr(data), C.size_t(len(data)),
	)
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (d *StreamUepDecoder) AddRepair(ord31 uint32, newestSeq uint64, wire []byte) error {
	if d == nil || d.inner == nil || d.inner.st == nil {
		return ErrInvalidArgument
	}
	st := d.inner.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return ErrInvalidArgument
	}
	rc := C.serval_stream_v2_uep_decoder_add_repair(
		st.raw, C.uint32_t(ord31), C.uint64_t(newestSeq), bytesPtr(wire), C.size_t(len(wire)),
	)
	runtime.KeepAlive(st)
	return checkStatus(rc)
}

func (d *StreamUepDecoder) PopRecoveredInto(dst []byte) (uint64, UepTier, int, bool, error) {
	if d == nil || d.inner == nil || d.inner.st == nil {
		return 0, 0, 0, false, ErrInvalidArgument
	}
	st := d.inner.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return 0, 0, 0, false, ErrInvalidArgument
	}
	var seq C.uint64_t
	var tier C.serval_uep_tier_t
	var written C.size_t
	rc := C.serval_stream_v2_uep_decoder_pop_recovered(
		st.raw, &seq, &tier, bytesPtr(dst), C.size_t(len(dst)), &written,
	)
	runtime.KeepAlive(st)
	if rc == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return 0, 0, 0, false, nil
	}
	if err := checkStatus(rc); err != nil {
		return 0, 0, 0, false, err
	}
	return uint64(seq), UepTier(tier), int(written), true, nil
}

func (d *StreamUepDecoder) PopRecovered() (UepRecoveredPacket, bool, error) {
	if d == nil || d.inner == nil || d.inner.st == nil {
		return UepRecoveredPacket{}, false, ErrInvalidArgument
	}
	buf := make([]byte, d.inner.st.opts.PacketBytes())
	seq, tier, n, ok, err := d.PopRecoveredInto(buf)
	if !ok || err != nil {
		return UepRecoveredPacket{}, ok, err
	}
	return UepRecoveredPacket{Seq: seq, Tier: tier, Payload: buf[:n]}, true, nil
}

func (d *StreamUepDecoder) DrainRecovered() ([]UepRecoveredPacket, error) {
	var out []UepRecoveredPacket
	for {
		pkt, ok, err := d.PopRecovered()
		if err != nil {
			return out, err
		}
		if !ok {
			return out, nil
		}
		out = append(out, pkt)
	}
}

func (d *StreamUepDecoder) Stats() (UepDecoderStats, error) {
	if d == nil || d.inner == nil || d.inner.st == nil {
		return UepDecoderStats{}, ErrInvalidArgument
	}
	st := d.inner.st
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.raw == nil {
		return UepDecoderStats{}, ErrInvalidArgument
	}
	var raw C.serval_uep_decoder_stats_t
	rc := C.serval_stream_v2_uep_decoder_stats(st.raw, &raw)
	runtime.KeepAlive(st)
	if err := checkStatus(rc); err != nil {
		return UepDecoderStats{}, err
	}
	return UepDecoderStats{
		EarlyOutZeroUnknown:   uint64(raw.early_out_zero_unknown),
		DependentRepairs:      uint64(raw.dependent_repairs),
		InconsistentRejected:  uint64(raw.inconsistent_rejected),
		PoisonedPivotsEvicted: uint64(raw.poisoned_pivots_evicted),
		LatePacketsDropped:    uint64(raw.late_packets_dropped),
		DeliveryOverflows:     uint64(raw.delivery_overflows),
		ProjectedVars:         uint64(raw.projected_vars),
		SchurHEarlyRecoveries: uint64(raw.schur_h_early_recoveries),
		TotalRecoveries:       uint64(raw.total_recoveries),
		ActiveVars:            uint32(raw.active_vars),
		ActivePivots:          uint32(raw.active_pivots),
		PendingDeliveries:     uint32(raw.pending_deliveries),
	}, nil
}
