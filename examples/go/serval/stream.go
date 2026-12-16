// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

/*
#include <serval/serval_c.h>
*/
import "C"

import (
	"encoding"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

var (
	_ encoding.BinaryMarshaler   = RepairHeader{}
	_ encoding.BinaryUnmarshaler = (*RepairHeader)(nil)
)

// StreamParityField selects the parity coset extension field for Mode 2 streaming.
type StreamParityField uint32

const (
	StreamParityGF16 StreamParityField = C.SERVAL_STREAM_PARITY_GF16
	StreamParityGF32 StreamParityField = C.SERVAL_STREAM_PARITY_GF32
)

// String returns the human-readable parity field name.
func (f StreamParityField) String() string {
	switch f {
	case StreamParityGF16:
		return "GF16"
	case StreamParityGF32:
		return "GF32"
	default:
		return fmt.Sprintf("UnknownParityField(%d)", uint32(f))
	}
}

// StreamChunkSchedule selects the Mode 2 source chunk promotion schedule.
type StreamChunkSchedule uint32

const (
	StreamChunkFlat256    StreamChunkSchedule = C.SERVAL_STREAM_CHUNK_FLAT256
	StreamChunkDyadicRamp StreamChunkSchedule = C.SERVAL_STREAM_CHUNK_DYADIC_RAMP
)

// String returns the human-readable chunk schedule name.
func (s StreamChunkSchedule) String() string {
	switch s {
	case StreamChunkFlat256:
		return "Flat256"
	case StreamChunkDyadicRamp:
		return "DyadicRamp"
	default:
		return fmt.Sprintf("UnknownChunkSchedule(%d)", uint32(s))
	}
}

// StreamConfig configures Mode 2 StreamEncoder and StreamDecoder handles.
//
// IMPORTANT: Always construct a StreamConfig starting from DefaultStreamConfig()
// or NewStreamConfig(windowSize, packetBytes). A partial struct literal leaves
// MaxChunkSize and DecoderHistoryWindows at 0, which is invalid.
//
// NumThreads is strictly local to each handle (0 or 1 = single-threaded with
// zero background threads; 2..MaxThreads = private pool). Encoder and decoder
// thread counts are completely independent (T_enc != T_dec).
type StreamConfig struct {
	PacketBytes             int
	WindowSize              uint32
	ParityField             StreamParityField
	ChunkSchedule           StreamChunkSchedule
	MaxChunkSize            uint32
	KeySeed                 uint32
	DecoderHistoryWindows   uint32
	DecoderMaxActiveRepairs uint32
	NumThreads              uint32
}

// DefaultStreamConfig returns the frozen v1 default Mode 2 configuration.
func DefaultStreamConfig() StreamConfig {
	return StreamConfig{
		PacketBytes:             1408,
		WindowSize:              1024,
		ParityField:             StreamParityGF16,
		ChunkSchedule:           StreamChunkFlat256,
		MaxChunkSize:            256,
		KeySeed:                 0,
		DecoderHistoryWindows:   2,
		DecoderMaxActiveRepairs: 0,
		NumThreads:              1,
	}
}

// NewStreamConfig returns DefaultStreamConfig() with WindowSize and PacketBytes set.
func NewStreamConfig(windowSize uint32, packetBytes int) StreamConfig {
	cfg := DefaultStreamConfig()
	cfg.WindowSize = windowSize
	cfg.PacketBytes = packetBytes
	return cfg
}

// WithParityField returns a copy of c with ParityField set.
func (c StreamConfig) WithParityField(f StreamParityField) StreamConfig {
	c.ParityField = f
	return c
}

// WithChunkSchedule returns a copy of c with ChunkSchedule set.
func (c StreamConfig) WithChunkSchedule(s StreamChunkSchedule) StreamConfig {
	c.ChunkSchedule = s
	return c
}

// WithMaxChunkSize returns a copy of c with MaxChunkSize set.
func (c StreamConfig) WithMaxChunkSize(n uint32) StreamConfig {
	c.MaxChunkSize = n
	return c
}

// WithKeySeed returns a copy of c with KeySeed set.
func (c StreamConfig) WithKeySeed(seed uint32) StreamConfig {
	c.KeySeed = seed
	return c
}

// WithDecoderHistoryWindows returns a copy of c with DecoderHistoryWindows set.
func (c StreamConfig) WithDecoderHistoryWindows(n uint32) StreamConfig {
	c.DecoderHistoryWindows = n
	return c
}

// WithDecoderMaxActiveRepairs returns a copy of c with DecoderMaxActiveRepairs set.
func (c StreamConfig) WithDecoderMaxActiveRepairs(n uint32) StreamConfig {
	c.DecoderMaxActiveRepairs = n
	return c
}

// WithNumThreads returns a copy of c with NumThreads set to n.
func (c StreamConfig) WithNumThreads(n uint32) StreamConfig {
	c.NumThreads = n
	return c
}

func (c StreamConfig) toC() (C.serval_stream_config_t, bool) {
	pb, ok := intToSize(c.PacketBytes)
	if !ok {
		return C.serval_stream_config_t{}, false
	}
	return C.serval_stream_config_t{
		packet_bytes:               pb,
		window_size:                C.uint32_t(c.WindowSize),
		parity_field:               C.serval_stream_parity_field_t(c.ParityField),
		chunk_schedule:             C.serval_stream_chunk_schedule_t(c.ChunkSchedule),
		max_chunk_size:             C.uint32_t(c.MaxChunkSize),
		key_seed:                   C.uint32_t(c.KeySeed),
		decoder_history_windows:    C.uint32_t(c.DecoderHistoryWindows),
		decoder_max_active_repairs: C.uint32_t(c.DecoderMaxActiveRepairs),
		num_threads:                C.uint32_t(c.NumThreads),
	}, true
}

// RepairHeader is the 32-byte wire metadata accompanying every Mode 2 causal
// repair packet.
type RepairHeader struct {
	WinStart        uint64
	WinEndExclusive uint64
	RepairSeq       uint64
	RepairCoord     uint32
	Flags           uint16
	Reserved        uint16
}

// ParityField returns the parity field indicated by h.Flags.
func (h RepairHeader) ParityField() StreamParityField {
	if (h.Flags & StreamRepairFlagGF32) != 0 {
		return StreamParityGF32
	}
	return StreamParityGF16
}

const (
	streamSourceDomainSize = 32768
	streamSourceCoordMask  = streamSourceDomainSize - 1
	streamMaxGF32Coord     = 1 << 24
)

func repairCoordCollidesWindow(coord uint32, winStart, winEnd uint64) bool {
	if coord >= streamSourceDomainSize {
		return false
	}
	if winEnd-winStart >= streamSourceDomainSize {
		return true
	}
	startMod := uint32(winStart & streamSourceCoordMask)
	endMod := uint32((winEnd - 1) & streamSourceCoordMask)
	if startMod <= endMod {
		return coord >= startMod && coord <= endMod
	}
	return coord >= startMod || coord <= endMod
}

// Validate checks all configuration-independent structural Mode 2 repair header
// invariants (matching serval_stream_repair_header_serialize / deserialize):
// known flags only, reserved == 0, win_end_exclusive >= win_start,
// win_end_exclusive - win_start < 32768, repair_coord in the header's parity
// field range (< 65536 for GF16; < 2^24 for GF32), and non-colliding with
// non-empty source window coordinates.
func (h RepairHeader) Validate() error {
	if (h.Flags&^StreamRepairFlagGF32) != 0 || h.Reserved != 0 {
		return newError("RepairHeader.Validate", StatusInvalidArgument, "unknown flags or non-zero reserved field")
	}
	if h.WinEndExclusive < h.WinStart {
		return newError("RepairHeader.Validate", StatusInvalidArgument, "win_end_exclusive < win_start")
	}
	winLen := h.WinEndExclusive - h.WinStart
	if winLen >= streamSourceDomainSize {
		return newError("RepairHeader.Validate", StatusInvalidArgument, "window span >= 32768")
	}
	if (h.Flags & StreamRepairFlagGF32) != 0 {
		if h.RepairCoord >= streamMaxGF32Coord {
			return newError("RepairHeader.Validate", StatusInvalidArgument, "GF32 repair_coord >= 2^24")
		}
	} else {
		if h.RepairCoord >= 65536 {
			return newError("RepairHeader.Validate", StatusInvalidArgument, "GF16 repair_coord >= 65536")
		}
	}
	if winLen > 0 && repairCoordCollidesWindow(h.RepairCoord, h.WinStart, h.WinEndExclusive) {
		return newError("RepairHeader.Validate", StatusInvalidArgument, "repair_coord collides with active source window")
	}
	return nil
}

// Encode encodes h into its canonical 32-byte little-endian fixed array (zero allocations).
func (h RepairHeader) Encode() [StreamRepairHeaderBytes]byte {
	var out [StreamRepairHeaderBytes]byte
	binary.LittleEndian.PutUint64(out[0:8], h.WinStart)
	binary.LittleEndian.PutUint64(out[8:16], h.WinEndExclusive)
	binary.LittleEndian.PutUint64(out[16:24], h.RepairSeq)
	binary.LittleEndian.PutUint32(out[24:28], h.RepairCoord)
	binary.LittleEndian.PutUint16(out[28:30], h.Flags)
	binary.LittleEndian.PutUint16(out[30:32], h.Reserved)
	return out
}

// MarshalBinary implements encoding.BinaryMarshaler, validating h and returning a 32-byte LE slice.
func (h RepairHeader) MarshalBinary() ([]byte, error) {
	if err := h.Validate(); err != nil {
		return nil, newError("RepairHeader.MarshalBinary", StatusInvalidArgument, err.Error())
	}
	out := h.Encode()
	return out[:], nil
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler, requiring an exact 32-byte LE slice
// with semantically valid repair header fields.
func (h *RepairHeader) UnmarshalBinary(data []byte) error {
	if h == nil {
		return newError("RepairHeader.UnmarshalBinary", StatusInvalidArgument, "nil receiver")
	}
	if len(data) != StreamRepairHeaderBytes {
		return newError("RepairHeader.UnmarshalBinary", StatusInvalidSize, "buffer must be exactly 32 bytes")
	}
	parsed, err := UnmarshalRepairHeader(data)
	if err != nil {
		return err
	}
	*h = parsed
	return nil
}

// UnmarshalRepairHeaderRaw decodes the first 32 bytes of b as a raw
// little-endian Mode 2 repair header WITHOUT semantic field validation.
// Prefer UnmarshalRepairHeader for untrusted wire inputs.
func UnmarshalRepairHeaderRaw(b []byte) (RepairHeader, error) {
	if len(b) < StreamRepairHeaderBytes {
		return RepairHeader{}, newError("UnmarshalRepairHeaderRaw", StatusInvalidSize, "buffer shorter than 32 bytes")
	}
	return RepairHeader{
		WinStart:        binary.LittleEndian.Uint64(b[0:8]),
		WinEndExclusive: binary.LittleEndian.Uint64(b[8:16]),
		RepairSeq:       binary.LittleEndian.Uint64(b[16:24]),
		RepairCoord:     binary.LittleEndian.Uint32(b[24:28]),
		Flags:           binary.LittleEndian.Uint16(b[28:30]),
		Reserved:        binary.LittleEndian.Uint16(b[30:32]),
	}, nil
}

// UnmarshalRepairHeader decodes and semantically validates the first 32 bytes
// of b as a little-endian Mode 2 repair header (accepts buffers >= 32 bytes for
// prefix framing; rejects non-zero Reserved, unknown flags, inverted/oversized
// windows, out-of-range coordinates, and source-window coordinate collisions
// with ErrInvalidArgument).
func UnmarshalRepairHeader(b []byte) (RepairHeader, error) {
	if len(b) < StreamRepairHeaderBytes {
		return RepairHeader{}, newError("UnmarshalRepairHeader", StatusInvalidSize, "buffer shorter than 32 bytes")
	}
	parsed := RepairHeader{
		WinStart:        binary.LittleEndian.Uint64(b[0:8]),
		WinEndExclusive: binary.LittleEndian.Uint64(b[8:16]),
		RepairSeq:       binary.LittleEndian.Uint64(b[16:24]),
		RepairCoord:     binary.LittleEndian.Uint32(b[24:28]),
		Flags:           binary.LittleEndian.Uint16(b[28:30]),
		Reserved:        binary.LittleEndian.Uint16(b[30:32]),
	}
	if err := parsed.Validate(); err != nil {
		return RepairHeader{}, newError("UnmarshalRepairHeader", StatusInvalidArgument, err.Error())
	}
	return parsed, nil
}

func (h RepairHeader) toC() C.serval_stream_repair_header_t {
	return C.serval_stream_repair_header_t{
		win_start:         C.uint64_t(h.WinStart),
		win_end_exclusive: C.uint64_t(h.WinEndExclusive),
		repair_seq:        C.uint64_t(h.RepairSeq),
		repair_coord:      C.uint32_t(h.RepairCoord),
		flags:             C.uint16_t(h.Flags),
		reserved:          C.uint16_t(h.Reserved),
	}
}

func repairHeaderFromC(c C.serval_stream_repair_header_t) RepairHeader {
	return RepairHeader{
		WinStart:        uint64(c.win_start),
		WinEndExclusive: uint64(c.win_end_exclusive),
		RepairSeq:       uint64(c.repair_seq),
		RepairCoord:     uint32(c.repair_coord),
		Flags:           uint16(c.flags),
		Reserved:        uint16(c.reserved),
	}
}

// RecoveredPacket represents one erased source packet recovered in causal order
// by StreamDecoder.
type RecoveredPacket struct {
	Seq  uint64
	Data []byte
}

// StreamDecoderStats holds cumulative counters for a StreamDecoder instance.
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

// StreamRepairWireBytes returns the exact repair packet wire size for Mode 2
// (align_up(packetBytes, 2) for GF16; align_up(packetBytes, 4) for GF32), or 0 on error.
func StreamRepairWireBytes(packetBytes int, field StreamParityField) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_repair_wire_bytes(s, C.serval_stream_parity_field_t(field)))
	if !ok {
		return 0
	}
	return n
}

// ============================================================================
// Mode 2: StreamEncoder
// ============================================================================

type streamEncoderState struct {
	mu              sync.Mutex
	ptr             *C.serval_stream_encoder_t
	id              uint64
	repairExhausted bool                            // mirrors native repair_exhausted (set after emitting repair_seq == UINT64_MAX)
	hdr             C.serval_stream_repair_header_t // mutex-protected cgo out-slot avoiding per-call heap escape

	// Reusable C header out-table for batch emits (mutex-protected; zeroed and
	// released on Close/finalize).
	hdrs []C.serval_stream_repair_header_t
}

func (st *streamEncoderState) scrubScratchLocked() {
	scrubHeaders(&st.hdrs)
}

// preflightStreamEmitLocked mirrors StreamEncoder::emit_repair_batch precedence
// before allocating outputs: sequence exhaustion / uint64 wrap
// (ErrCapacityExceeded) takes precedence over an empty active window
// (ErrNeedMorePackets).
func preflightStreamEmitLocked(st *streamEncoderState, count uint32, op string) error {
	nrs := uint64(C.serval_stream_encoder_next_repair_seq(st.ptr))
	if st.repairExhausted || uint64(count-1) > math.MaxUint64-nrs {
		return newError(op, StatusCapacityExceeded, "repair sequence space exhausted")
	}
	if C.serval_stream_encoder_active_window_count(st.ptr) == 0 {
		return newError(op, StatusNeedMorePackets, "active stream window is empty")
	}
	return nil
}

func (st *streamEncoderState) finalize() {
	st.mu.Lock()
	destroyed := false
	var status C.serval_status_t
	if st.ptr != nil {
		status = C.serval_stream_encoder_destroy(st.ptr)
		st.ptr = nil
		destroyed = true
	}
	st.repairExhausted = false
	st.scrubScratchLocked()
	id := st.id
	st.mu.Unlock()
	if destroyed {
		notifyFinalizedForTest("StreamEncoder", id, Status(status))
	}
}

// StreamEncoder implements Mode 2 zero-delay causal sliding-window FEC encoding.
//
// Methods are serialized via an internal mutex on a shared heap-allocated state
// so accidental value copies or concurrent Close() calls cannot double-free or
// use-after-free. Always call Close() when done.
type StreamEncoder struct {
	state *streamEncoderState
}

// NewStreamEncoder creates a Mode 2 causal sliding-window encoder.
func NewStreamEncoder(cfg StreamConfig) (*StreamEncoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	cCfg, ok := cfg.toC()
	if !ok {
		return nil, newError("NewStreamEncoder", StatusInvalidSize, "negative PacketBytes")
	}
	var raw *C.serval_stream_encoder_t
	status := cBridgeStreamEncoderCreate(&cCfg, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewStreamEncoder", status)
	}
	if raw == nil {
		return nil, newError("NewStreamEncoder", StatusInternalError, "C create returned nil handle")
	}
	st := &streamEncoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*streamEncoderState).finalize)
	return &StreamEncoder{state: st}, nil
}

// NewStreamEncoderWithPool creates a Mode 2 causal sliding-window encoder
// attached to an optional shared *ThreadPool. If pool is nil, behaves identically
// to NewStreamEncoder. If pool is non-nil and closed, returns ErrClosed.
func NewStreamEncoderWithPool(cfg StreamConfig, pool *ThreadPool) (*StreamEncoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	poolSt, poolPtr, err := acquirePool(pool, "NewStreamEncoderWithPool")
	if err != nil {
		return nil, err
	}
	defer releasePool(poolSt)
	cCfg, ok := cfg.toC()
	if !ok {
		return nil, newError("NewStreamEncoderWithPool", StatusInvalidSize, "negative PacketBytes")
	}

	var raw *C.serval_stream_encoder_t
	status := cBridgeStreamEncoderCreateWithPool(&cCfg, poolPtr, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewStreamEncoderWithPool", status)
	}
	if raw == nil {
		return nil, newError("NewStreamEncoderWithPool", StatusInternalError, "C create returned nil handle")
	}
	st := &streamEncoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*streamEncoderState).finalize)
	return &StreamEncoder{state: st}, nil
}

// Close releases the underlying C stream encoder and any private worker pool.
// Close is idempotent and safe on nil or zero-value handles.
func (e *StreamEncoder) Close() error {
	if e == nil || e.state == nil {
		return nil
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil
	}
	status := C.serval_stream_encoder_destroy(st.ptr)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("StreamEncoder.Close", status)
	}
	st.ptr = nil
	st.repairExhausted = false
	st.scrubScratchLocked()
	runtime.SetFinalizer(st, nil)
	return nil
}

// Reset transactionally restarts the stream encoder.
// If cfg is nil, the encoder preserves its existing configuration (including NumThreads).
// On error, the prior initialized state remains intact.
func (e *StreamEncoder) Reset(cfg *StreamConfig) error {
	if e == nil || e.state == nil {
		return closedError("StreamEncoder.Reset")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamEncoder.Reset")
	}
	var cCfgPtr *C.serval_stream_config_t
	var cCfg C.serval_stream_config_t
	if cfg != nil {
		var ok bool
		cCfg, ok = cfg.toC()
		if !ok {
			return newError("StreamEncoder.Reset", StatusInvalidSize, "negative PacketBytes")
		}
		cCfgPtr = &cCfg
	}
	status := cBridgeStreamEncoderReset(st.ptr, cCfgPtr)
	if status == C.SERVAL_STATUS_OK {
		st.repairExhausted = false
	}
	return statusToError("StreamEncoder.Reset", status)
}

// AddSourcePacket pushes the next causal source packet seq (exact PacketBytes length)
// without Go-side payload copying.
func (e *StreamEncoder) AddSourcePacket(seq uint64, data []byte) error {
	if e == nil || e.state == nil {
		return closedError("StreamEncoder.AddSourcePacket")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamEncoder.AddSourcePacket")
	}
	if len(data) == 0 {
		return newError("StreamEncoder.AddSourcePacket", StatusInvalidSize, "source packet cannot be empty")
	}
	status := C.serval_stream_encoder_add_source_packet(
		st.ptr, C.uint64_t(seq), bytePtr(data), C.size_t(len(data)))
	runtime.KeepAlive(data)
	return statusToError("StreamEncoder.AddSourcePacket", status)
}

// AdvanceWindow advances window start to newWinStart (e.g., on receiver ACK),
// retiring older packets cleanly.
func (e *StreamEncoder) AdvanceWindow(newWinStart uint64) error {
	if e == nil || e.state == nil {
		return closedError("StreamEncoder.AdvanceWindow")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamEncoder.AdvanceWindow")
	}
	return statusToError("StreamEncoder.AdvanceWindow",
		C.serval_stream_encoder_advance_window(st.ptr, C.uint64_t(newWinStart)))
}

// EmitRepairTo emits one causal repair packet covering the current window
// directly into dst (len(dst) >= RepairWireBytes(), 0 Go heap allocations on
// the preallocated happy path) and returns the wire header and exact byte count.
func (e *StreamEncoder) EmitRepairTo(dst []byte) (RepairHeader, int, error) {
	if e == nil || e.state == nil {
		return RepairHeader{}, 0, closedError("StreamEncoder.EmitRepairTo")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return RepairHeader{}, 0, closedError("StreamEncoder.EmitRepairTo")
	}
	wireInt, ok := sizeToInt(C.serval_stream_encoder_repair_wire_bytes(st.ptr))
	if !ok || wireInt == 0 || len(dst) < wireInt {
		return RepairHeader{}, 0, newError("StreamEncoder.EmitRepairTo", StatusInvalidSize, "destination buffer shorter than RepairWireBytes")
	}
	if st.repairExhausted {
		return RepairHeader{}, 0, newError("StreamEncoder.EmitRepairTo", StatusCapacityExceeded, "repair sequence space exhausted")
	}
	st.hdr = C.serval_stream_repair_header_t{}
	status := cBridgeStreamEncoderEmitRepair(st.ptr, bytePtr(dst), C.size_t(len(dst)), &st.hdr)
	runtime.KeepAlive(dst)
	if status != C.SERVAL_STATUS_OK {
		if status == C.SERVAL_STATUS_CAPACITY_EXCEEDED {
			st.repairExhausted = true
		}
		return RepairHeader{}, 0, statusToError("StreamEncoder.EmitRepairTo", status)
	}
	hdr := repairHeaderFromC(st.hdr)
	if hdr.RepairSeq == math.MaxUint64 {
		st.repairExhausted = true
	}
	return hdr, wireInt, nil
}

// EmitRepair emits one causal repair packet covering the current window into a
// freshly allocated slice of exact RepairWireBytes() length.
func (e *StreamEncoder) EmitRepair() (RepairHeader, []byte, error) {
	if e == nil || e.state == nil {
		return RepairHeader{}, nil, closedError("StreamEncoder.EmitRepair")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return RepairHeader{}, nil, closedError("StreamEncoder.EmitRepair")
	}
	if err := preflightStreamEmitLocked(st, 1, "StreamEncoder.EmitRepair"); err != nil {
		return RepairHeader{}, nil, err
	}
	wireInt, ok := sizeToInt(C.serval_stream_encoder_repair_wire_bytes(st.ptr))
	if !ok || wireInt == 0 {
		return RepairHeader{}, nil, newError("StreamEncoder.EmitRepair", StatusInvalidSize, "invalid repair wire size")
	}
	if err := preflightAlloc("StreamEncoder.EmitRepair", allocPart{wireInt, 1}); err != nil {
		return RepairHeader{}, nil, err
	}
	buf := make([]byte, wireInt)
	st.hdr = C.serval_stream_repair_header_t{}
	status := cBridgeStreamEncoderEmitRepair(st.ptr, bytePtr(buf), C.size_t(len(buf)), &st.hdr)
	runtime.KeepAlive(buf)
	if status != C.SERVAL_STATUS_OK {
		if status == C.SERVAL_STATUS_CAPACITY_EXCEEDED {
			st.repairExhausted = true
		}
		return RepairHeader{}, nil, statusToError("StreamEncoder.EmitRepair", status)
	}
	hdr := repairHeaderFromC(st.hdr)
	if hdr.RepairSeq == math.MaxUint64 {
		st.repairExhausted = true
	}
	return hdr, buf, nil
}

// EmitRepairBatchFlat emits count consecutive causal repair packets directly
// into contiguous caller buffer dst spaced by rowStride bytes (0 -> RepairWireBytes())
// with no Go-side payload copy. The C header table is a reusable handle-owned
// scratch buffer; only the returned []RepairHeader (length count) is allocated.
func (e *StreamEncoder) EmitRepairBatchFlat(count uint32, dst []byte, rowStride int) ([]RepairHeader, error) {
	if e == nil || e.state == nil {
		return nil, closedError("StreamEncoder.EmitRepairBatchFlat")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("StreamEncoder.EmitRepairBatchFlat")
	}
	strideC, okStride := intToSize(rowStride)
	if !okStride {
		return nil, newError("StreamEncoder.EmitRepairBatchFlat", StatusInvalidSize, "negative rowStride")
	}
	countInt, okCount := uint32ToInt(count)
	if !okCount {
		return nil, newError("StreamEncoder.EmitRepairBatchFlat", StatusInvalidSize, "count exceeds platform int")
	}
	if count == 0 {
		status := cBridgeStreamEncoderEmitRepairBatchContiguous(
			st.ptr, 0, nil, 0, strideC, nil)
		return nil, statusToError("StreamEncoder.EmitRepairBatchFlat", status)
	}
	wireInt, okWire := sizeToInt(C.serval_stream_encoder_repair_wire_bytes(st.ptr))
	if !okWire || wireInt == 0 {
		return nil, newError("StreamEncoder.EmitRepairBatchFlat", StatusInvalidSize, "invalid repair wire size")
	}
	effStride := rowStride
	if effStride == 0 {
		effStride = wireInt
	}
	if effStride < wireInt {
		return nil, newError("StreamEncoder.EmitRepairBatchFlat", StatusInvalidSize, "rowStride shorter than RepairWireBytes")
	}
	needBytes, okExt := checkedExtent(countInt, effStride, wireInt)
	if !okExt || len(dst) < needBytes {
		return nil, newError("StreamEncoder.EmitRepairBatchFlat", StatusInvalidSize, "destination buffer too small")
	}
	if err := preflightStreamEmitLocked(st, count, "StreamEncoder.EmitRepairBatchFlat"); err != nil {
		return nil, err
	}
	if err := preflightAlloc("StreamEncoder.EmitRepairBatchFlat",
		allocPart{countInt, unsafe.Sizeof(C.serval_stream_repair_header_t{})},
		allocPart{countInt, unsafe.Sizeof(RepairHeader{})},
	); err != nil {
		return nil, err
	}

	cHdrs := reuseHeaders(&st.hdrs, countInt)
	status := cBridgeStreamEncoderEmitRepairBatchContiguous(
		st.ptr,
		C.uint32_t(count),
		bytePtr(dst),
		C.size_t(len(dst)),
		strideC,
		headerPtr(cHdrs),
	)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(cHdrs)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("StreamEncoder.EmitRepairBatchFlat", status)
	}
	hdrs := make([]RepairHeader, countInt)
	for i, ch := range cHdrs {
		hdrs[i] = repairHeaderFromC(ch)
	}
	if hdrs[countInt-1].RepairSeq == math.MaxUint64 {
		st.repairExhausted = true
	}
	return hdrs, nil
}

// EmitRepairBatch emits count consecutive causal repair packets. Returned packet
// slices have exact length RepairWireBytes() and clamped capacity (cap == len).
func (e *StreamEncoder) EmitRepairBatch(count uint32) ([]RepairHeader, [][]byte, error) {
	if e == nil || e.state == nil {
		return nil, nil, closedError("StreamEncoder.EmitRepairBatch")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, nil, closedError("StreamEncoder.EmitRepairBatch")
	}
	countInt, okCount := uint32ToInt(count)
	if !okCount {
		return nil, nil, newError("StreamEncoder.EmitRepairBatch", StatusInvalidSize, "count exceeds platform int")
	}
	if count == 0 {
		status := cBridgeStreamEncoderEmitRepairBatchContiguous(st.ptr, 0, nil, 0, 0, nil)
		return nil, nil, statusToError("StreamEncoder.EmitRepairBatch", status)
	}
	if err := preflightStreamEmitLocked(st, count, "StreamEncoder.EmitRepairBatch"); err != nil {
		return nil, nil, err
	}
	wireInt, okWire := sizeToInt(C.serval_stream_encoder_repair_wire_bytes(st.ptr))
	if !okWire || wireInt == 0 {
		return nil, nil, newError("StreamEncoder.EmitRepairBatch", StatusInvalidSize, "invalid repair wire size")
	}
	if err := preflightAlloc("StreamEncoder.EmitRepairBatch",
		allocPart{countInt, uintptr(wireInt)},
		allocPart{countInt, unsafe.Sizeof(C.serval_stream_repair_header_t{})},
		allocPart{countInt, unsafe.Sizeof(RepairHeader{})},
		allocPart{countInt, unsafe.Sizeof([]byte(nil))},
	); err != nil {
		return nil, nil, err
	}

	flat := make([]byte, countInt*wireInt)
	cHdrs := reuseHeaders(&st.hdrs, countInt)
	status := cBridgeStreamEncoderEmitRepairBatchContiguous(
		st.ptr,
		C.uint32_t(count),
		bytePtr(flat),
		C.size_t(len(flat)),
		C.size_t(wireInt),
		headerPtr(cHdrs),
	)
	runtime.KeepAlive(flat)
	runtime.KeepAlive(cHdrs)
	if status != C.SERVAL_STATUS_OK {
		return nil, nil, statusToError("StreamEncoder.EmitRepairBatch", status)
	}
	hdrs := make([]RepairHeader, countInt)
	for i, ch := range cHdrs {
		hdrs[i] = repairHeaderFromC(ch)
	}
	if hdrs[countInt-1].RepairSeq == math.MaxUint64 {
		st.repairExhausted = true
	}
	return hdrs, sliceFixedSlab(flat, countInt, wireInt), nil
}

func sliceFixedSlab(flat []byte, count, elemLen int) [][]byte {
	res := make([][]byte, count)
	for i := 0; i < count; i++ {
		off := i * elemLen
		res[i] = flat[off : off+elemLen : off+elemLen]
	}
	return res
}

// PacketBytes returns the configured source packet size S in bytes (0 if closed).
func (e *StreamEncoder) PacketBytes() int {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_encoder_packet_bytes(st.ptr))
	if !ok {
		return 0
	}
	return n
}

// RepairWireBytes returns the exact wire length of emitted repair packets (0 if closed).
func (e *StreamEncoder) RepairWireBytes() int {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_encoder_repair_wire_bytes(st.ptr))
	if !ok {
		return 0
	}
	return n
}

// WindowSize returns the configured sliding window width W (0 if closed).
func (e *StreamEncoder) WindowSize() uint32 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_stream_encoder_window_size(st.ptr))
}

// WindowStart returns the inclusive oldest source sequence in the active window.
func (e *StreamEncoder) WindowStart() uint64 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint64(C.serval_stream_encoder_window_start(st.ptr))
}

// WindowEndExclusive returns the exclusive newest source sequence in the active window.
func (e *StreamEncoder) WindowEndExclusive() uint64 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint64(C.serval_stream_encoder_window_end_exclusive(st.ptr))
}

// ActiveWindowCount returns the number of source packets currently in the window.
func (e *StreamEncoder) ActiveWindowCount() uint32 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_stream_encoder_active_window_count(st.ptr))
}

// NextRepairSeq returns the next repair ordinal that EmitRepair will emit.
func (e *StreamEncoder) NextRepairSeq() uint64 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint64(C.serval_stream_encoder_next_repair_seq(st.ptr))
}

// NumThreads returns the effective local thread count owned by this encoder (0 if closed).
func (e *StreamEncoder) NumThreads() uint32 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_stream_encoder_num_threads(st.ptr))
}

// ============================================================================
// Mode 2: StreamDecoder (Poll-Based Causal Recovery — Zero cgo Callbacks)
// ============================================================================

type streamDecoderState struct {
	mu      sync.Mutex
	ptr     *C.serval_stream_decoder_t
	id      uint64
	seq     C.uint64_t // mutex-protected cgo out-slot avoiding per-call heap escape
	written C.size_t   // mutex-protected cgo out-slot avoiding per-call heap escape
	hdr     C.serval_stream_repair_header_t

	// Reusable batch-ingest scratch (mutex-protected; zeroed and released on
	// Close/finalize).
	stage []byte                            // packed repair rows for AddRepairBatch([][]byte)
	hdrs  []C.serval_stream_repair_header_t // converted C header tables
}

func (st *streamDecoderState) scrubScratchLocked() {
	scrubBytes(&st.stage)
	scrubHeaders(&st.hdrs)
}

func (st *streamDecoderState) finalize() {
	st.mu.Lock()
	destroyed := false
	var status C.serval_status_t
	if st.ptr != nil {
		status = C.serval_stream_decoder_destroy(st.ptr)
		st.ptr = nil
		destroyed = true
	}
	st.scrubScratchLocked()
	id := st.id
	st.mu.Unlock()
	if destroyed {
		notifyFinalizedForTest("StreamDecoder", id, Status(status))
	}
}

// StreamDecoder implements Mode 2 zero-delay causal sliding-window decoding.
//
// Newly recovered source packets are retrieved cleanly via poll-based
// PopRecovered / PopRecoveredTo / DrainRecovered without cgo callbacks.
// Methods are serialized via an internal mutex on a shared heap-allocated state
// so accidental value copies or concurrent Close() calls cannot double-free or
// use-after-free. Always call Close() when done.
type StreamDecoder struct {
	state *streamDecoderState
}

// NewStreamDecoder creates a Mode 2 causal sliding-window decoder in pure
// poll-based recovery mode (no C-to-Go callbacks).
func NewStreamDecoder(cfg StreamConfig) (*StreamDecoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	cCfg, ok := cfg.toC()
	if !ok {
		return nil, newError("NewStreamDecoder", StatusInvalidSize, "negative PacketBytes")
	}
	var raw *C.serval_stream_decoder_t
	status := cBridgeStreamDecoderCreate(&cCfg, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewStreamDecoder", status)
	}
	if raw == nil {
		return nil, newError("NewStreamDecoder", StatusInternalError, "C create returned nil handle")
	}
	st := &streamDecoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*streamDecoderState).finalize)
	return &StreamDecoder{state: st}, nil
}

// NewStreamDecoderWithPool creates a Mode 2 causal sliding-window decoder in
// pure poll-based recovery mode attached to an optional shared *ThreadPool.
// If pool is nil, behaves identically to NewStreamDecoder. If pool is non-nil
// and closed, returns ErrClosed.
func NewStreamDecoderWithPool(cfg StreamConfig, pool *ThreadPool) (*StreamDecoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	poolSt, poolPtr, err := acquirePool(pool, "NewStreamDecoderWithPool")
	if err != nil {
		return nil, err
	}
	defer releasePool(poolSt)
	cCfg, ok := cfg.toC()
	if !ok {
		return nil, newError("NewStreamDecoderWithPool", StatusInvalidSize, "negative PacketBytes")
	}

	var raw *C.serval_stream_decoder_t
	status := cBridgeStreamDecoderCreateWithPool(&cCfg, poolPtr, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewStreamDecoderWithPool", status)
	}
	if raw == nil {
		return nil, newError("NewStreamDecoderWithPool", StatusInternalError, "C create returned nil handle")
	}
	st := &streamDecoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*streamDecoderState).finalize)
	return &StreamDecoder{state: st}, nil
}

// Close releases the underlying C stream decoder and any private worker pool.
// Close is idempotent and safe on nil or zero-value handles.
func (d *StreamDecoder) Close() error {
	if d == nil || d.state == nil {
		return nil
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil
	}
	status := C.serval_stream_decoder_destroy(st.ptr)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("StreamDecoder.Close", status)
	}
	st.ptr = nil
	st.scrubScratchLocked()
	runtime.SetFinalizer(st, nil)
	return nil
}

// Reset transactionally restarts the stream decoder.
// If cfg is nil, the decoder preserves its existing configuration (including NumThreads).
// The handle's VerifyWireConsistency setting is preserved across both
// Reset(nil) and Reset(&cfg). On error, the prior initialized state remains intact.
func (d *StreamDecoder) Reset(cfg *StreamConfig) error {
	if d == nil || d.state == nil {
		return closedError("StreamDecoder.Reset")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamDecoder.Reset")
	}
	var cCfgPtr *C.serval_stream_config_t
	var cCfg C.serval_stream_config_t
	if cfg != nil {
		var ok bool
		cCfg, ok = cfg.toC()
		if !ok {
			return newError("StreamDecoder.Reset", StatusInvalidSize, "negative PacketBytes")
		}
		cCfgPtr = &cCfg
	}
	return statusToError("StreamDecoder.Reset",
		cBridgeStreamDecoderReset(st.ptr, cCfgPtr, nil, nil))
}

// SetVerifyWireConsistency toggles opt-in strict algebraic wire-consistency
// verification across redundant all-known repairs, retained duplicate sources,
// duplicate active repairs, and overdetermined newly-deg-0 / linearly-dependent
// equations (enable == true enables strict verification; enable == false
// restores the default trust-transport mode).
//
// Default is false (trust transport, matching standard authenticated transports
// such as AEAD/DTLS/QUIC). Enable (true) on unauthenticated links or
// diagnostics; toggling mid-stream is prospective only (it does not
// retroactively authenticate previously accepted packets). Odd-S zero-padding,
// empty-window zero payload, and header/bounds checks remain always fail-closed.
// Safe to toggle mid-stream; the setting persists across both Reset(nil) and
// Reset(&cfg). Returns ErrClosed on nil, zero-value, or closed handles, and
// preserves native C status mapping (e.g., ErrInvalidArgument if invoked while
// an active C recovery callback were running).
func (d *StreamDecoder) SetVerifyWireConsistency(enable bool) error {
	if d == nil || d.state == nil {
		return closedError("StreamDecoder.SetVerifyWireConsistency")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamDecoder.SetVerifyWireConsistency")
	}
	var cEnable C.uint8_t
	if enable {
		cEnable = 1
	}
	status := C.serval_stream_decoder_set_verify_wire_consistency(st.ptr, cEnable)
	return statusToError("StreamDecoder.SetVerifyWireConsistency", status)
}

// VerifyWireConsistency reports whether opt-in strict algebraic
// wire-consistency verification is currently enabled on this decoder (default
// false). Returns (false, ErrClosed) on nil, zero-value, or closed handles.
func (d *StreamDecoder) VerifyWireConsistency() (bool, error) {
	if d == nil || d.state == nil {
		return false, closedError("StreamDecoder.VerifyWireConsistency")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return false, closedError("StreamDecoder.VerifyWireConsistency")
	}
	return C.serval_stream_decoder_get_verify_wire_consistency(st.ptr) != 0, nil
}

// AddSourcePacket ingests a received systematic source packet (exact PacketBytes length)
// without Go-side payload copying. Any newly recovered erased packets are queued
// for PopRecovered / DrainRecovered.
func (d *StreamDecoder) AddSourcePacket(seq uint64, data []byte) error {
	if d == nil || d.state == nil {
		return closedError("StreamDecoder.AddSourcePacket")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamDecoder.AddSourcePacket")
	}
	if len(data) == 0 {
		return newError("StreamDecoder.AddSourcePacket", StatusInvalidSize, "source packet cannot be empty")
	}
	status := C.serval_stream_decoder_add_source_packet(
		st.ptr, C.uint64_t(seq), bytePtr(data), C.size_t(len(data)))
	runtime.KeepAlive(data)
	return statusToError("StreamDecoder.AddSourcePacket", status)
}

// AddRepairPacket ingests one received causal repair packet (exact RepairWireBytes length)
// without Go-side payload copying. Any newly recovered erased packets are queued
// for PopRecovered / DrainRecovered.
func (d *StreamDecoder) AddRepairPacket(hdr RepairHeader, data []byte) error {
	if d == nil || d.state == nil {
		return closedError("StreamDecoder.AddRepairPacket")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamDecoder.AddRepairPacket")
	}
	if len(data) == 0 {
		return newError("StreamDecoder.AddRepairPacket", StatusInvalidSize, "repair packet cannot be empty")
	}
	st.hdr = hdr.toC()
	status := cBridgeStreamDecoderAddRepairPacket(
		st.ptr, &st.hdr, bytePtr(data), C.size_t(len(data)))
	runtime.KeepAlive(data)
	return statusToError("StreamDecoder.AddRepairPacket", status)
}

// AddRepairBatchFlat ingests a batch of repair packets stored contiguously in
// repairs (spaced by rowStride bytes; 0 -> RepairWireBytes()) with zero payload
// copying (headers are converted fieldwise into a reusable handle-owned
// []C.serval_stream_repair_header_t table; 0 Go heap allocations in steady state).
//
// Partial commit on error: structurally malformed headers may be rejected
// before anything is ingested, but failures detected only while ingesting
// (e.g. a later repair that is inconsistent with already-recovered data) can
// leave earlier repairs in the batch committed, with their recovered packets
// already queued. After an error, drain PendingRecoveredCount() and do not
// blindly retry the whole batch.
func (d *StreamDecoder) AddRepairBatchFlat(hdrs []RepairHeader, repairs []byte, rowStride int) error {
	if d == nil || d.state == nil {
		return closedError("StreamDecoder.AddRepairBatchFlat")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamDecoder.AddRepairBatchFlat")
	}
	countC, okCount := intToUint32(len(hdrs))
	if !okCount {
		return newError("StreamDecoder.AddRepairBatchFlat", StatusInvalidSize, "header count exceeds uint32")
	}
	strideC, okStride := intToSize(rowStride)
	if !okStride {
		return newError("StreamDecoder.AddRepairBatchFlat", StatusInvalidSize, "negative rowStride")
	}
	if len(hdrs) == 0 {
		return statusToError("StreamDecoder.AddRepairBatchFlat",
			cBridgeStreamDecoderAddRepairBatchContiguous(st.ptr, nil, nil, 0, strideC, 0))
	}
	wireInt, okWire := sizeToInt(C.serval_stream_decoder_repair_wire_bytes(st.ptr))
	if !okWire || wireInt == 0 {
		return newError("StreamDecoder.AddRepairBatchFlat", StatusInvalidSize, "invalid repair wire size")
	}
	effStride := rowStride
	if effStride == 0 {
		effStride = wireInt
	}
	if effStride < wireInt {
		return newError("StreamDecoder.AddRepairBatchFlat", StatusInvalidSize, "rowStride shorter than RepairWireBytes")
	}
	needBytes, okExt := checkedExtent(len(hdrs), effStride, wireInt)
	if !okExt || len(repairs) < needBytes {
		return newError("StreamDecoder.AddRepairBatchFlat", StatusInvalidSize, "repairs buffer shorter than required extent")
	}
	if err := preflightAlloc("StreamDecoder.AddRepairBatchFlat",
		allocPart{len(hdrs), unsafe.Sizeof(C.serval_stream_repair_header_t{})},
	); err != nil {
		return err
	}

	cHdrs := reuseHeaders(&st.hdrs, len(hdrs))
	for i, h := range hdrs {
		cHdrs[i] = h.toC()
	}
	status := cBridgeStreamDecoderAddRepairBatchContiguous(
		st.ptr,
		headerPtr(cHdrs),
		bytePtr(repairs),
		C.size_t(len(repairs)),
		strideC,
		countC,
	)
	runtime.KeepAlive(cHdrs)
	runtime.KeepAlive(repairs)
	return statusToError("StreamDecoder.AddRepairBatchFlat", status)
}

// AddRepairBatch ingests a batch of repair packets given as slices of slices.
// To comply strictly with cgo pointer rules (GOEXPERIMENT=cgocheck2), this
// convenience wrapper copies packets into a reusable handle-owned contiguous
// staging buffer (0 Go heap allocations in steady state while the packed batch
// fits within MaxRetainedScratchBytes) before making a single cgo call. Use
// AddRepairBatchFlat for zero-copy payload ingestion.
//
// Partial commit on error: same semantics as AddRepairBatchFlat — earlier
// repairs may already be committed (and recovered packets queued) when a
// later item fails during ingestion. Drain recovered packets after an error
// and do not blindly retry the whole batch.
func (d *StreamDecoder) AddRepairBatch(hdrs []RepairHeader, packets [][]byte) error {
	if d == nil || d.state == nil {
		return closedError("StreamDecoder.AddRepairBatch")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamDecoder.AddRepairBatch")
	}
	if len(hdrs) != len(packets) {
		return newError("StreamDecoder.AddRepairBatch", StatusInvalidArgument, "len(hdrs) must equal len(packets)")
	}
	countC, okCount := intToUint32(len(hdrs))
	if !okCount {
		return newError("StreamDecoder.AddRepairBatch", StatusInvalidSize, "batch count exceeds uint32")
	}
	if len(hdrs) == 0 {
		return statusToError("StreamDecoder.AddRepairBatch",
			cBridgeStreamDecoderAddRepairBatchContiguous(st.ptr, nil, nil, 0, 0, 0))
	}
	wireInt, okWire := sizeToInt(C.serval_stream_decoder_repair_wire_bytes(st.ptr))
	if !okWire || wireInt == 0 {
		return newError("StreamDecoder.AddRepairBatch", StatusInvalidSize, "invalid repair wire size")
	}
	for i := range packets {
		if len(packets[i]) != wireInt {
			return newError("StreamDecoder.AddRepairBatch", StatusInvalidSize, "each repair packet must have length RepairWireBytes")
		}
	}
	if err := preflightAlloc("StreamDecoder.AddRepairBatch",
		allocPart{len(hdrs), unsafe.Sizeof(C.serval_stream_repair_header_t{})},
		allocPart{len(packets), uintptr(wireInt)},
	); err != nil {
		return err
	}

	cHdrs := reuseHeaders(&st.hdrs, len(hdrs))
	flat := reuseBytes(&st.stage, len(packets)*wireInt)
	for i, h := range hdrs {
		cHdrs[i] = h.toC()
		copy(flat[i*wireInt:(i+1)*wireInt], packets[i])
	}
	status := cBridgeStreamDecoderAddRepairBatchContiguous(
		st.ptr,
		headerPtr(cHdrs),
		bytePtr(flat),
		C.size_t(len(flat)),
		C.size_t(wireInt),
		countC,
	)
	runtime.KeepAlive(cHdrs)
	runtime.KeepAlive(flat)
	return statusToError("StreamDecoder.AddRepairBatch", status)
}

// PendingRecoveredCount returns the current depth of the bounded recovery FIFO
// (an upper bound, since un-popped entries evicted past history are skipped on pop).
func (d *StreamDecoder) PendingRecoveredCount() int {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_decoder_recovered_count(st.ptr))
	if !ok {
		return maxInt
	}
	return n
}

// PopRecoveredTo pops the next recovered source packet in causal order into dst
// (0 Go heap allocations on the preallocated happy path).
//
// Return semantics:
//   - (seq, true, nil):  popped one live recovered packet into dst[:PacketBytes()].
//   - (0, false, nil):   FIFO has no live recovered packets (empty).
//   - (0, false, ErrInvalidSize): len(dst) < PacketBytes() (checked BEFORE popping; packet is NOT lost).
//   - (0, false, ErrClosed): handle is nil, zero-value, or closed.
func (d *StreamDecoder) PopRecoveredTo(dst []byte) (uint64, bool, error) {
	if d == nil || d.state == nil {
		return 0, false, closedError("StreamDecoder.PopRecoveredTo")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0, false, closedError("StreamDecoder.PopRecoveredTo")
	}
	pktBytes, ok := sizeToInt(C.serval_stream_decoder_packet_bytes(st.ptr))
	if !ok || pktBytes == 0 || len(dst) < pktBytes {
		return 0, false, newError("StreamDecoder.PopRecoveredTo", StatusInvalidSize, "dst shorter than PacketBytes")
	}
	st.seq = 0
	status := C.serval_stream_decoder_pop_recovered(
		st.ptr, &st.seq, bytePtr(dst), C.size_t(len(dst)), nil)
	runtime.KeepAlive(dst)
	if status == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return 0, false, nil
	}
	if status != C.SERVAL_STATUS_OK {
		return 0, false, statusToError("StreamDecoder.PopRecoveredTo", status)
	}
	return uint64(st.seq), true, nil
}

// PopRecovered pops the next recovered source packet in causal order into a
// freshly allocated byte slice. Returns (RecoveredPacket{}, false, nil) when
// no live recovered packets are pending.
func (d *StreamDecoder) PopRecovered() (RecoveredPacket, bool, error) {
	if d == nil || d.state == nil {
		return RecoveredPacket{}, false, closedError("StreamDecoder.PopRecovered")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return RecoveredPacket{}, false, closedError("StreamDecoder.PopRecovered")
	}
	return popRecoveredLocked(st, "StreamDecoder.PopRecovered")
}

func popRecoveredLocked(st *streamDecoderState, op string) (RecoveredPacket, bool, error) {
	if C.serval_stream_decoder_recovered_count(st.ptr) == 0 {
		return RecoveredPacket{}, false, nil
	}
	pktBytes, ok := sizeToInt(C.serval_stream_decoder_packet_bytes(st.ptr))
	if !ok || pktBytes == 0 {
		return RecoveredPacket{}, false, newError(op, StatusInvalidSize, "invalid packet size")
	}
	if err := preflightAlloc(op, allocPart{pktBytes, 1}); err != nil {
		return RecoveredPacket{}, false, err
	}
	buf := make([]byte, pktBytes)
	st.seq = 0
	st.written = 0
	status := C.serval_stream_decoder_pop_recovered(
		st.ptr, &st.seq, bytePtr(buf), C.size_t(len(buf)), &st.written)
	runtime.KeepAlive(buf)
	if status == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return RecoveredPacket{}, false, nil
	}
	if status != C.SERVAL_STATUS_OK {
		return RecoveredPacket{}, false, statusToError(op, status)
	}
	n, ok := sizeToInt(st.written)
	if !ok || n > len(buf) {
		return RecoveredPacket{}, false, newError(op, StatusInternalError, "invalid written byte count")
	}
	return RecoveredPacket{
		Seq:  uint64(st.seq),
		Data: buf[:n:n],
	}, true, nil
}

// DrainRecovered pops all currently pending live recovered packets in causal order.
// Before allocating or popping any entry, it preflights the aggregate descriptor
// and payload allocation against MaxBatchAllocBytes; if the ceiling would be
// exceeded it returns ErrInvalidSize without modifying the recovery FIFO.
func (d *StreamDecoder) DrainRecovered() ([]RecoveredPacket, error) {
	if d == nil || d.state == nil {
		return nil, closedError("StreamDecoder.DrainRecovered")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("StreamDecoder.DrainRecovered")
	}
	pending := C.serval_stream_decoder_recovered_count(st.ptr)
	if pending == 0 {
		return nil, nil
	}
	pendingInt, okPend := sizeToInt(pending)
	pktBytes, okPkt := sizeToInt(C.serval_stream_decoder_packet_bytes(st.ptr))
	if !okPend || !okPkt || pktBytes == 0 {
		return nil, newError("StreamDecoder.DrainRecovered", StatusInvalidSize, "drain allocation exceeds limits")
	}
	if err := preflightAlloc("StreamDecoder.DrainRecovered",
		allocPart{pendingInt, unsafe.Sizeof(RecoveredPacket{})},
		allocPart{pendingInt, uintptr(pktBytes)},
	); err != nil {
		return nil, err
	}
	out := make([]RecoveredPacket, 0, pendingInt)
	for len(out) < pendingInt {
		pkt, ok, err := popRecoveredLocked(st, "StreamDecoder.DrainRecovered")
		if err != nil {
			return out, err
		}
		if !ok {
			break
		}
		out = append(out, pkt)
	}
	if len(out) == 0 {
		return nil, nil
	}
	return out, nil
}

// HasSourcePacket reports whether source packet seq is currently retained in history.
func (d *StreamDecoder) HasSourcePacket(seq uint64) bool {
	if d == nil || d.state == nil {
		return false
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return false
	}
	return C.serval_stream_decoder_has_source_packet(st.ptr, C.uint64_t(seq)) != 0
}

// CopySourcePacket copies retained source packet seq into dst (len(dst) >= PacketBytes(),
// 0 Go heap allocations on the preallocated happy path).
// Returns ErrInvalidSize if dst is shorter than PacketBytes(), ErrNeedMorePackets
// if seq is not present in retained history, or ErrClosed if closed.
func (d *StreamDecoder) CopySourcePacket(seq uint64, dst []byte) error {
	if d == nil || d.state == nil {
		return closedError("StreamDecoder.CopySourcePacket")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("StreamDecoder.CopySourcePacket")
	}
	pktBytes, ok := sizeToInt(C.serval_stream_decoder_packet_bytes(st.ptr))
	if !ok || pktBytes == 0 || len(dst) < pktBytes {
		return newError("StreamDecoder.CopySourcePacket", StatusInvalidSize, "dst shorter than PacketBytes")
	}
	status := C.serval_stream_decoder_copy_source_packet(
		st.ptr, C.uint64_t(seq), bytePtr(dst), C.size_t(len(dst)), nil)
	runtime.KeepAlive(dst)
	return statusToError("StreamDecoder.CopySourcePacket", status)
}

// SourcePacket returns a freshly allocated owned copy of retained source packet seq.
// Returns ErrNeedMorePackets if seq is not present in retained history.
func (d *StreamDecoder) SourcePacket(seq uint64) ([]byte, error) {
	if d == nil || d.state == nil {
		return nil, closedError("StreamDecoder.SourcePacket")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("StreamDecoder.SourcePacket")
	}
	if C.serval_stream_decoder_has_source_packet(st.ptr, C.uint64_t(seq)) == 0 {
		return nil, newError("StreamDecoder.SourcePacket", StatusNeedMorePackets, "source packet not in retained history")
	}
	pktBytes, ok := sizeToInt(C.serval_stream_decoder_packet_bytes(st.ptr))
	if !ok || pktBytes == 0 {
		return nil, newError("StreamDecoder.SourcePacket", StatusInvalidSize, "invalid packet size")
	}
	if err := preflightAlloc("StreamDecoder.SourcePacket", allocPart{pktBytes, 1}); err != nil {
		return nil, err
	}
	buf := make([]byte, pktBytes)
	st.written = 0
	status := C.serval_stream_decoder_copy_source_packet(
		st.ptr, C.uint64_t(seq), bytePtr(buf), C.size_t(len(buf)), &st.written)
	runtime.KeepAlive(buf)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("StreamDecoder.SourcePacket", status)
	}
	n, ok := sizeToInt(st.written)
	if !ok || n > len(buf) {
		return nil, newError("StreamDecoder.SourcePacket", StatusInternalError, "invalid written byte count")
	}
	return buf[:n:n], nil
}

// PacketBytes returns the configured source packet size S in bytes (0 if closed).
func (d *StreamDecoder) PacketBytes() int {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_decoder_packet_bytes(st.ptr))
	if !ok {
		return 0
	}
	return n
}

// RepairWireBytes returns the exact expected wire length of repair packets (0 if closed).
func (d *StreamDecoder) RepairWireBytes() int {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_decoder_repair_wire_bytes(st.ptr))
	if !ok {
		return 0
	}
	return n
}

// WindowSize returns the configured sliding window width W (0 if closed).
func (d *StreamDecoder) WindowSize() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_stream_decoder_window_size(st.ptr))
}

// ActiveEquationCount returns the number of currently active unresolved equations.
func (d *StreamDecoder) ActiveEquationCount() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_stream_decoder_active_equation_count(st.ptr))
}

// UnresolvedErasureCount returns the number of currently unresolved erased packets.
func (d *StreamDecoder) UnresolvedErasureCount() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_stream_decoder_unresolved_erasure_count(st.ptr))
}

// Stats returns cumulative diagnostic counters from the stream decoder.
func (d *StreamDecoder) Stats() (StreamDecoderStats, error) {
	if d == nil || d.state == nil {
		return StreamDecoderStats{}, closedError("StreamDecoder.Stats")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return StreamDecoderStats{}, closedError("StreamDecoder.Stats")
	}
	var cStats C.serval_stream_decoder_stats_t
	status := cBridgeStreamDecoderStats(st.ptr, &cStats)
	if status != C.SERVAL_STATUS_OK {
		return StreamDecoderStats{}, statusToError("StreamDecoder.Stats", status)
	}
	return StreamDecoderStats{
		SourceReceived:           uint64(cStats.source_received),
		RepairsReceived:          uint64(cStats.repairs_received),
		PacketsRecovered:         uint64(cStats.packets_recovered),
		Stage1ChunkCancellations: uint64(cStats.stage1_chunk_cancellations),
		Stage2ChunkCancellations: uint64(cStats.stage2_chunk_cancellations),
		Stage3Deg1Peels:          uint64(cStats.stage3_deg1_peels),
		Stage3DenseCauchySolves:  uint64(cStats.stage3_dense_cauchy_solves),
		Stage3StaircasePivots:    uint64(cStats.stage3_staircase_pivots),
		SingularHolds:            uint64(cStats.singular_holds),
	}, nil
}

// NumThreads returns the effective local thread count owned by this decoder (0 if closed).
func (d *StreamDecoder) NumThreads() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_stream_decoder_num_threads(st.ptr))
}

// Layout-dependent C bridge entry helpers. In production builds
// recordLayoutBridgeCall() compiles to an inline no-op (zero global atomic
// contention); with -tags serval_test_hooks it counts calls for ABI-gate tests.
func cBridgeStreamEncoderCreate(
	cfg *C.serval_stream_config_t,
	out **C.serval_stream_encoder_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_encoder_create(cfg, out)
}

func cBridgeStreamEncoderCreateWithPool(
	cfg *C.serval_stream_config_t,
	pool *C.serval_thread_pool_t,
	out **C.serval_stream_encoder_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_encoder_create_with_pool(cfg, pool, out)
}

func cBridgeStreamDecoderCreate(
	cfg *C.serval_stream_config_t,
	out **C.serval_stream_decoder_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_decoder_create(cfg, nil, nil, out)
}

func cBridgeStreamDecoderCreateWithPool(
	cfg *C.serval_stream_config_t,
	pool *C.serval_thread_pool_t,
	out **C.serval_stream_decoder_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_decoder_create_with_pool(cfg, nil, nil, pool, out)
}

func cBridgeStreamEncoderReset(ptr *C.serval_stream_encoder_t, cfg *C.serval_stream_config_t) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_encoder_reset(ptr, cfg)
}

func cBridgeStreamEncoderEmitRepair(
	ptr *C.serval_stream_encoder_t,
	out *C.uint8_t,
	outCap C.size_t,
	hdr *C.serval_stream_repair_header_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_encoder_emit_repair(ptr, out, outCap, hdr)
}

func cBridgeStreamEncoderEmitRepairBatchContiguous(
	ptr *C.serval_stream_encoder_t,
	count C.uint32_t,
	out *C.uint8_t,
	outBytes C.size_t,
	stride C.size_t,
	hdrs *C.serval_stream_repair_header_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_encoder_emit_repair_batch_contiguous(ptr, count, out, outBytes, stride, hdrs)
}

func cBridgeStreamDecoderReset(
	ptr *C.serval_stream_decoder_t,
	cfg *C.serval_stream_config_t,
	fn C.serval_stream_recover_fn,
	ctx unsafe.Pointer,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_decoder_reset(ptr, cfg, fn, ctx)
}

func cBridgeStreamDecoderAddRepairPacket(
	ptr *C.serval_stream_decoder_t,
	hdr *C.serval_stream_repair_header_t,
	data *C.uint8_t,
	n C.size_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_decoder_add_repair_packet(ptr, hdr, data, n)
}

func cBridgeStreamDecoderAddRepairBatchContiguous(
	ptr *C.serval_stream_decoder_t,
	hdrs *C.serval_stream_repair_header_t,
	data *C.uint8_t,
	dataBytes C.size_t,
	stride C.size_t,
	count C.uint32_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_decoder_add_repair_batch_contiguous(ptr, hdrs, data, dataBytes, stride, count)
}

func cBridgeStreamDecoderStats(ptr *C.serval_stream_decoder_t, out *C.serval_stream_decoder_stats_t) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_stream_decoder_stats(ptr, out)
}

func cBridgeStreamConfigDefault(dst *C.serval_stream_config_t) {
	recordLayoutBridgeCall()
	C.serval_stream_config_default(dst)
}

func cBridgeRepairHeaderSerialize(in *C.serval_stream_repair_header_t, dst []byte) C.serval_status_t {
	recordLayoutBridgeCall()
	st := C.serval_stream_repair_header_serialize(in, bytePtr(dst), C.size_t(len(dst)))
	runtime.KeepAlive(dst)
	return st
}

func cBridgeRepairHeaderDeserialize(src []byte, out *C.serval_stream_repair_header_t) C.serval_status_t {
	recordLayoutBridgeCall()
	st := C.serval_stream_repair_header_deserialize(bytePtr(src), C.size_t(len(src)), out)
	runtime.KeepAlive(src)
	return st
}

// Internal ABI-gated C-parity helpers used by serval_test.go to verify zero drift against serval_c.h.
func cDefaultStreamConfig() (StreamConfig, error) {
	if err := ensureABI(); err != nil {
		return StreamConfig{}, err
	}
	var cCfg C.serval_stream_config_t
	cBridgeStreamConfigDefault(&cCfg)
	pb, ok := sizeToInt(cCfg.packet_bytes)
	if !ok {
		return StreamConfig{}, newError("cDefaultStreamConfig", StatusInvalidSize, "default packet_bytes overflows int")
	}
	return StreamConfig{
		PacketBytes:             pb,
		WindowSize:              uint32(cCfg.window_size),
		ParityField:             StreamParityField(cCfg.parity_field),
		ChunkSchedule:           StreamChunkSchedule(cCfg.chunk_schedule),
		MaxChunkSize:            uint32(cCfg.max_chunk_size),
		KeySeed:                 uint32(cCfg.key_seed),
		DecoderHistoryWindows:   uint32(cCfg.decoder_history_windows),
		DecoderMaxActiveRepairs: uint32(cCfg.decoder_max_active_repairs),
		NumThreads:              uint32(cCfg.num_threads),
	}, nil
}

func cRoundTripRepairHeader(h RepairHeader) ([StreamRepairHeaderBytes]byte, RepairHeader, error) {
	var wire [StreamRepairHeaderBytes]byte
	if err := ensureABI(); err != nil {
		return wire, RepairHeader{}, err
	}
	cIn := h.toC()
	if st := cBridgeRepairHeaderSerialize(&cIn, wire[:]); st != C.SERVAL_STATUS_OK {
		return wire, RepairHeader{}, statusToError("cSerializeRepairHeader", st)
	}
	var cOut C.serval_stream_repair_header_t
	if st := cBridgeRepairHeaderDeserialize(wire[:], &cOut); st != C.SERVAL_STATUS_OK {
		return wire, RepairHeader{}, statusToError("cDeserializeRepairHeader", st)
	}
	return wire, repairHeaderFromC(cOut), nil
}
