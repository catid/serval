// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

/*
#include <serval/serval_c.h>
*/
import "C"

import (
	"fmt"
	"runtime"
)

// ============================================================================
// Mode 1: Compact (M1-Var 4..16 B) & Session Framing (M1-S4/B6/B8)
// ============================================================================

func (h FountainPacketHeader) toC() C.serval_fountain_packet_header_t {
	return C.serval_fountain_packet_header_t{
		block_id:      C.uint32_t(h.BlockID),
		packet_id:     C.uint32_t(h.PacketID),
		k:             C.uint32_t(h.K),
		payload_bytes: C.uint32_t(h.PayloadBytes),
	}
}

func fountainPacketHeaderFromC(c C.serval_fountain_packet_header_t) FountainPacketHeader {
	return FountainPacketHeader{
		BlockID:      uint32(c.block_id),
		PacketID:     uint32(c.packet_id),
		K:            uint32(c.k),
		PayloadBytes: uint32(c.payload_bytes),
	}
}

// FountainHeaderValidateNative invokes the native C header validator
// (serval_fountain_header_validate), returning false on ABI mismatch or invalid fields.
func FountainHeaderValidateNative(h FountainPacketHeader) bool {
	if ensureABI() != nil {
		return false
	}
	cHdr := h.toC()
	recordLayoutBridgeCall()
	return C.serval_fountain_header_validate(&cHdr) != 0
}

// FountainHeaderCompactSizeFromTag returns the exact M1-Var wire length in [4, 16]
// from the first tag byte, or 0 on ABI mismatch or reserved tag bits (k_code == 3).
func FountainHeaderCompactSizeFromTag(tag byte) int {
	if ensureABI() != nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_header_compact_size_from_tag(C.uint8_t(tag)))
	if !ok {
		return 0
	}
	return n
}

// CompactSize returns the exact M1-Var wire length in [4, 16] for h, or 0 on
// ABI mismatch or invalid header fields.
func (h FountainPacketHeader) CompactSize() int {
	if ensureABI() != nil {
		return 0
	}
	cHdr := h.toC()
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_fountain_header_compact_size(&cHdr))
	if !ok {
		return 0
	}
	return n
}

// MarshalCompactTo encodes h into dst using canonical minimal M1-Var framing (4..16 B)
// and returns the exact byte count written.
func (h FountainPacketHeader) MarshalCompactTo(dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := h.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_serialize_compact(&cHdr, outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainPacketHeader.MarshalCompactTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("FountainPacketHeader.MarshalCompactTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalCompact encodes h into a newly allocated canonical M1-Var byte slice (4..16 B).
func (h FountainPacketHeader) MarshalCompact() ([]byte, error) {
	var buf [FountainHeaderCompactMaxBytes]byte
	n, err := h.MarshalCompactTo(buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// UnmarshalFountainPacketHeaderCompact decodes a canonical M1-Var Mode 1 header
// from b, returning the validated header and exact bytes consumed in [4, 16].
func UnmarshalFountainPacketHeaderCompact(b []byte) (FountainPacketHeader, int, error) {
	if err := ensureABI(); err != nil {
		return FountainPacketHeader{}, 0, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cOut C.serval_fountain_packet_header_t
	var consumed C.size_t
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_deserialize_compact(inPtr, C.size_t(len(b)), &cOut, &consumed)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return FountainPacketHeader{}, 0, statusToError("UnmarshalFountainPacketHeaderCompact", st)
	}
	n, ok := sizeToInt(consumed)
	if !ok || n > len(b) {
		return FountainPacketHeader{}, 0, newError("UnmarshalFountainPacketHeaderCompact", StatusInternalError, "invalid consumed size")
	}
	return fountainPacketHeaderFromC(cOut), n, nil
}

// MarshalSessionID4To writes the 4-byte M1-S4 session header (packet_id only;
// block_id, K, and S are known from session context) into dst.
func (h FountainPacketHeader) MarshalSessionID4To(dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := h.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_serialize_session_id4(&cHdr, outPtr, C.size_t(len(dst)))
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainPacketHeader.MarshalSessionID4To", st)
	}
	return FountainHeaderSessionID4Bytes, nil
}

// MarshalSessionID4 encodes h into a 4-byte M1-S4 fixed array.
func (h FountainPacketHeader) MarshalSessionID4() ([FountainHeaderSessionID4Bytes]byte, error) {
	var out [FountainHeaderSessionID4Bytes]byte
	_, err := h.MarshalSessionID4To(out[:])
	if err != nil {
		return [FountainHeaderSessionID4Bytes]byte{}, err
	}
	return out, nil
}

// UnmarshalFountainPacketHeaderSessionID4 decodes a 4-byte M1-S4 session header
// using session-known (sessionBlockID, sessionK, sessionS).
func UnmarshalFountainPacketHeaderSessionID4(b []byte, sessionBlockID, sessionK, sessionS uint32) (FountainPacketHeader, error) {
	if err := ensureABI(); err != nil {
		return FountainPacketHeader{}, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cOut C.serval_fountain_packet_header_t
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_deserialize_session_id4(
		inPtr, C.size_t(len(b)),
		C.uint32_t(sessionBlockID), C.uint32_t(sessionK), C.uint32_t(sessionS),
		&cOut,
	)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return FountainPacketHeader{}, statusToError("UnmarshalFountainPacketHeaderSessionID4", st)
	}
	return fountainPacketHeaderFromC(cOut), nil
}

// MarshalSessionBlk16ID4To writes the 6-byte M1-B6 session header (16-bit block_id +
// 32-bit packet_id; K and S known from session context) into dst.
func (h FountainPacketHeader) MarshalSessionBlk16ID4To(dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := h.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_serialize_session_blk16_id4(&cHdr, outPtr, C.size_t(len(dst)))
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainPacketHeader.MarshalSessionBlk16ID4To", st)
	}
	return FountainHeaderSessionBlk16ID4Bytes, nil
}

// MarshalSessionBlk16ID4 encodes h into a 6-byte M1-B6 fixed array.
func (h FountainPacketHeader) MarshalSessionBlk16ID4() ([FountainHeaderSessionBlk16ID4Bytes]byte, error) {
	var out [FountainHeaderSessionBlk16ID4Bytes]byte
	_, err := h.MarshalSessionBlk16ID4To(out[:])
	if err != nil {
		return [FountainHeaderSessionBlk16ID4Bytes]byte{}, err
	}
	return out, nil
}

// UnmarshalFountainPacketHeaderSessionBlk16ID4 decodes a 6-byte M1-B6 session
// header using session-known (sessionK, sessionS).
func UnmarshalFountainPacketHeaderSessionBlk16ID4(b []byte, sessionK, sessionS uint32) (FountainPacketHeader, error) {
	if err := ensureABI(); err != nil {
		return FountainPacketHeader{}, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cOut C.serval_fountain_packet_header_t
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_deserialize_session_blk16_id4(
		inPtr, C.size_t(len(b)),
		C.uint32_t(sessionK), C.uint32_t(sessionS),
		&cOut,
	)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return FountainPacketHeader{}, statusToError("UnmarshalFountainPacketHeaderSessionBlk16ID4", st)
	}
	return fountainPacketHeaderFromC(cOut), nil
}

// MarshalSessionBlk32ID4To writes the 8-byte M1-B8 session header (32-bit block_id +
// 32-bit packet_id; K and S known from session context) into dst.
func (h FountainPacketHeader) MarshalSessionBlk32ID4To(dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := h.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_serialize_session_blk32_id4(&cHdr, outPtr, C.size_t(len(dst)))
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainPacketHeader.MarshalSessionBlk32ID4To", st)
	}
	return FountainHeaderSessionBlk32ID4Bytes, nil
}

// MarshalSessionBlk32ID4 encodes h into an 8-byte M1-B8 fixed array.
func (h FountainPacketHeader) MarshalSessionBlk32ID4() ([FountainHeaderSessionBlk32ID4Bytes]byte, error) {
	var out [FountainHeaderSessionBlk32ID4Bytes]byte
	_, err := h.MarshalSessionBlk32ID4To(out[:])
	if err != nil {
		return [FountainHeaderSessionBlk32ID4Bytes]byte{}, err
	}
	return out, nil
}

// UnmarshalFountainPacketHeaderSessionBlk32ID4 decodes an 8-byte M1-B8 session
// header using session-known (sessionK, sessionS).
func UnmarshalFountainPacketHeaderSessionBlk32ID4(b []byte, sessionK, sessionS uint32) (FountainPacketHeader, error) {
	if err := ensureABI(); err != nil {
		return FountainPacketHeader{}, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cOut C.serval_fountain_packet_header_t
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_deserialize_session_blk32_id4(
		inPtr, C.size_t(len(b)),
		C.uint32_t(sessionK), C.uint32_t(sessionS),
		&cOut,
	)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return FountainPacketHeader{}, statusToError("UnmarshalFountainPacketHeaderSessionBlk32ID4", st)
	}
	return fountainPacketHeaderFromC(cOut), nil
}

// ============================================================================
// Mode 2: Compact (M2-Var), Relative (M2-R), Short (F1) & Relative (F2) Framing
// ============================================================================

// StreamFrameKind identifies whether a multiplexed Mode 2 frame carries a
// source sequence number or a repair header.
type StreamFrameKind uint32

const (
	StreamFrameSource StreamFrameKind = C.SERVAL_STREAM_FRAME_SOURCE
	StreamFrameRepair StreamFrameKind = C.SERVAL_STREAM_FRAME_REPAIR
)

// String returns the human-readable frame kind name.
func (k StreamFrameKind) String() string {
	switch k {
	case StreamFrameSource:
		return "Source"
	case StreamFrameRepair:
		return "Repair"
	default:
		return fmt.Sprintf("UnknownFrameKind(%d)", uint32(k))
	}
}

// StreamCompactFrame holds a decoded Mode 2 multiplexed frame produced by
// StreamCompactFrame (M2-Var), StreamShortFrame (F1), or StreamRelativeFrame (F2).
// When Kind == StreamFrameSource, SourceSeq is valid and Repair is zero.
// When Kind == StreamFrameRepair, Repair is valid (with Repair.RepairSeq == 0)
// and SourceSeq is 0.
type StreamCompactFrame struct {
	Kind      StreamFrameKind
	SourceSeq uint64
	Repair    RepairHeader
}

func streamCompactFrameFromC(c C.serval_stream_compact_frame_t) StreamCompactFrame {
	return StreamCompactFrame{
		Kind:      StreamFrameKind(c.kind),
		SourceSeq: uint64(c.source_seq),
		Repair:    repairHeaderFromC(c.repair),
	}
}

// --- RepairHeader Compact (M2-Var 8..14 B) & Relative (M2-R 6/7 B) ---

// IsCanonicalAnchored reports whether h satisfies the canonical anchored repair
// constraints required by the relative wire profiles (M2-R RepairHeader.MarshalRelative*
// and F2 StreamRelativeFrame). Stateless M2-Var (StreamCompactFrame) and F1
// (StreamShortFrame) also accept valid non-anchored headers via the 0xC0 escape.
func (h RepairHeader) IsCanonicalAnchored() bool {
	if ensureABI() != nil {
		return false
	}
	cHdr := h.toC()
	recordLayoutBridgeCall()
	return C.serval_stream_repair_header_is_canonical_anchored(&cHdr) != 0
}

// CompactSize returns the exact M2-Var compact wire length in [8, 14] for h,
// or 0 on ABI mismatch or invalid header.
func (h RepairHeader) CompactSize() int {
	if ensureABI() != nil {
		return 0
	}
	cHdr := h.toC()
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_stream_repair_header_compact_size(&cHdr))
	if !ok {
		return 0
	}
	return n
}

// MarshalCompactTo encodes h into dst using canonical stateless M2-Var framing
// (8..14 B; RepairSeq is omitted and decodes as 0) and returns bytes written.
func (h RepairHeader) MarshalCompactTo(dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := h.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_repair_header_serialize_compact(&cHdr, outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("RepairHeader.MarshalCompactTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("RepairHeader.MarshalCompactTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalCompact encodes h into a newly allocated canonical M2-Var slice (8..14 B).
func (h RepairHeader) MarshalCompact() ([]byte, error) {
	var buf [StreamHeaderCompactMaxBytes]byte
	n, err := h.MarshalCompactTo(buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// UnmarshalRepairHeaderCompact decodes a canonical stateless M2-Var repair header
// from b, returning the validated header (with RepairSeq == 0) and bytes consumed.
func UnmarshalRepairHeaderCompact(b []byte) (RepairHeader, int, error) {
	if err := ensureABI(); err != nil {
		return RepairHeader{}, 0, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cOut C.serval_stream_repair_header_t
	var consumed C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_repair_header_deserialize_compact(inPtr, C.size_t(len(b)), &cOut, &consumed)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return RepairHeader{}, 0, statusToError("UnmarshalRepairHeaderCompact", st)
	}
	n, ok := sizeToInt(consumed)
	if !ok || n > len(b) {
		return RepairHeader{}, 0, newError("UnmarshalRepairHeaderCompact", StatusInternalError, "invalid consumed size")
	}
	return repairHeaderFromC(cOut), n, nil
}

// RelativeSize returns the exact M2-R relative repair wire length (6 B GF16, 7 B GF32),
// or 0 on ABI mismatch or if h is not canonical anchored.
func (h RepairHeader) RelativeSize() int {
	if ensureABI() != nil {
		return 0
	}
	cHdr := h.toC()
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_stream_repair_header_relative_size(&cHdr))
	if !ok {
		return 0
	}
	return n
}

// MarshalRelativeTo encodes h into dst using opt-in M2-R relative framing (6 B GF16 / 7 B GF32).
//
// SECURITY WARNING: Use M2-R ONLY under an enclosing AEAD/authenticated transport
// that authenticates [minWinStart, maxWinStart] with span < StreamHeaderRelativeMaxSpan (262,144).
// For bare UDP or data diodes, use MarshalCompact / StreamShortFrame instead.
func (h RepairHeader) MarshalRelativeTo(dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := h.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_repair_header_serialize_relative(&cHdr, outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("RepairHeader.MarshalRelativeTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("RepairHeader.MarshalRelativeTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalRelative encodes h into a newly allocated M2-R slice (6 or 7 B).
// See MarshalRelativeTo for transport-authentication security requirements.
func (h RepairHeader) MarshalRelative() ([]byte, error) {
	var buf [StreamHeaderRelativeGF32Bytes]byte
	n, err := h.MarshalRelativeTo(buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// UnmarshalRepairHeaderRelative decodes an M2-R relative repair header from b
// given transport-authenticated [minWinStart, maxWinStart] (maxWinStart - minWinStart < 262,144).
func UnmarshalRepairHeaderRelative(b []byte, minWinStart, maxWinStart uint64) (RepairHeader, int, error) {
	if err := ensureABI(); err != nil {
		return RepairHeader{}, 0, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cOut C.serval_stream_repair_header_t
	var consumed C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_repair_header_deserialize_relative(
		inPtr, C.size_t(len(b)),
		C.uint64_t(minWinStart), C.uint64_t(maxWinStart),
		&cOut, &consumed,
	)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return RepairHeader{}, 0, statusToError("UnmarshalRepairHeaderRelative", st)
	}
	n, ok := sizeToInt(consumed)
	if !ok || n > len(b) {
		return RepairHeader{}, 0, newError("UnmarshalRepairHeaderRelative", StatusInternalError, "invalid consumed size")
	}
	return repairHeaderFromC(cOut), n, nil
}

// --- StreamCompactFrame (M2-Var Multiplexed: 5/7/9 B Source, 8..14 B Repair) ---

// StreamCompactFrameSizeFromPrefix returns the exact M2-Var multiplexed frame
// length in [5, 14] from prefix, or 0 if prefix is too short, invalid, or ABI mismatches.
func StreamCompactFrameSizeFromPrefix(prefix []byte) int {
	if ensureABI() != nil || len(prefix) == 0 {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_compact_frame_size_from_prefix(bytePtr(prefix), C.size_t(len(prefix))))
	runtime.KeepAlive(prefix)
	if !ok {
		return 0
	}
	return n
}

// StreamCompactFrameSourceSize returns the exact M2-Var multiplexed source frame
// wire length (5, 7, or 9 B), or 0 if seq > kStreamMaxSequence or ABI mismatches.
func StreamCompactFrameSourceSize(seq uint64) int {
	if ensureABI() != nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_compact_frame_source_size(C.uint64_t(seq)))
	if !ok {
		return 0
	}
	return n
}

// MarshalStreamCompactSourceTo writes a canonical M2-Var source frame (5/7/9 B) into dst.
func MarshalStreamCompactSourceTo(seq uint64, dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	st := C.serval_stream_compact_frame_serialize_source(C.uint64_t(seq), outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("MarshalStreamCompactSourceTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("MarshalStreamCompactSourceTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalStreamCompactSource encodes a canonical M2-Var source frame (5/7/9 B).
func MarshalStreamCompactSource(seq uint64) ([]byte, error) {
	var buf [StreamFrameCompactMaxBytes]byte
	n, err := MarshalStreamCompactSourceTo(seq, buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// MarshalStreamCompactRepairTo writes a canonical M2-Var repair frame (8..14 B) into dst.
func MarshalStreamCompactRepairTo(hdr RepairHeader, dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := hdr.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_compact_frame_serialize_repair(&cHdr, outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("MarshalStreamCompactRepairTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("MarshalStreamCompactRepairTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalStreamCompactRepair encodes a canonical M2-Var repair frame (8..14 B).
func MarshalStreamCompactRepair(hdr RepairHeader) ([]byte, error) {
	var buf [StreamFrameCompactMaxBytes]byte
	n, err := MarshalStreamCompactRepairTo(hdr, buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// UnmarshalStreamCompactFrame decodes a canonical M2-Var multiplexed frame from b.
func UnmarshalStreamCompactFrame(b []byte) (StreamCompactFrame, int, error) {
	if err := ensureABI(); err != nil {
		return StreamCompactFrame{}, 0, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cFrame C.serval_stream_compact_frame_t
	var consumed C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_compact_frame_deserialize(inPtr, C.size_t(len(b)), &cFrame, &consumed)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return StreamCompactFrame{}, 0, statusToError("UnmarshalStreamCompactFrame", st)
	}
	n, ok := sizeToInt(consumed)
	if !ok || n > len(b) {
		return StreamCompactFrame{}, 0, newError("UnmarshalStreamCompactFrame", StatusInternalError, "invalid consumed size")
	}
	return streamCompactFrameFromC(cFrame), n, nil
}

// --- StreamShortFrame (F1 Stateless Absolute: 2..9 B Source, 6..14 B Repair) ---

// StreamShortFrameSizeFromPrefix returns the exact F1 short frame length in [2, 14]
// from prefix (1 byte suffices for all tags except 0xC0 which needs 11 bytes), or 0.
func StreamShortFrameSizeFromPrefix(prefix []byte) int {
	if ensureABI() != nil || len(prefix) == 0 {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_short_frame_size_from_prefix(bytePtr(prefix), C.size_t(len(prefix))))
	runtime.KeepAlive(prefix)
	if !ok {
		return 0
	}
	return n
}

// StreamShortFrameSourceSize returns the exact F1 source frame length (2/3/4/5/7/9 B),
// or 0 if seq > kStreamMaxSequence or ABI mismatches.
func StreamShortFrameSourceSize(seq uint64) int {
	if ensureABI() != nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_short_frame_source_size(C.uint64_t(seq)))
	if !ok {
		return 0
	}
	return n
}

// StreamShortFrameRepairSize returns the exact F1 repair frame length (6..14 B),
// or 0 on ABI mismatch or invalid header.
func StreamShortFrameRepairSize(hdr RepairHeader) int {
	if ensureABI() != nil {
		return 0
	}
	cHdr := hdr.toC()
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_stream_short_frame_repair_size(&cHdr))
	if !ok {
		return 0
	}
	return n
}

// MarshalStreamShortSourceTo writes a canonical stateless F1 source frame (2..9 B) into dst.
func MarshalStreamShortSourceTo(seq uint64, dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	st := C.serval_stream_short_frame_serialize_source(C.uint64_t(seq), outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("MarshalStreamShortSourceTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("MarshalStreamShortSourceTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalStreamShortSource encodes a canonical stateless F1 source frame (2..9 B).
func MarshalStreamShortSource(seq uint64) ([]byte, error) {
	var buf [StreamFrameShortMaxBytes]byte
	n, err := MarshalStreamShortSourceTo(seq, buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// MarshalStreamShortRepairTo writes a canonical stateless F1 repair frame (6..14 B) into dst.
func MarshalStreamShortRepairTo(hdr RepairHeader, dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := hdr.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_short_frame_serialize_repair(&cHdr, outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("MarshalStreamShortRepairTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("MarshalStreamShortRepairTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalStreamShortRepair encodes a canonical stateless F1 repair frame (6..14 B).
func MarshalStreamShortRepair(hdr RepairHeader) ([]byte, error) {
	var buf [StreamFrameShortMaxBytes]byte
	n, err := MarshalStreamShortRepairTo(hdr, buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// UnmarshalStreamShortFrame decodes a canonical stateless F1 short frame from b.
func UnmarshalStreamShortFrame(b []byte) (StreamCompactFrame, int, error) {
	if err := ensureABI(); err != nil {
		return StreamCompactFrame{}, 0, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cFrame C.serval_stream_compact_frame_t
	var consumed C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_short_frame_deserialize(inPtr, C.size_t(len(b)), &cFrame, &consumed)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return StreamCompactFrame{}, 0, statusToError("UnmarshalStreamShortFrame", st)
	}
	n, ok := sizeToInt(consumed)
	if !ok || n > len(b) {
		return StreamCompactFrame{}, 0, newError("UnmarshalStreamShortFrame", StatusInternalError, "invalid consumed size")
	}
	return streamCompactFrameFromC(cFrame), n, nil
}

// --- StreamRelativeFrame (F2 Big-Endian Bit-Packed Authenticated Relative: b=15, 2/5/6/7 B) ---

// StreamRelativeFrameSizeFromPrefix returns the exact F2 big-endian bit-packed
// relative frame length (2, 5, 6, or 7 B) from a 1-byte prefix, or 0 if
// reserved/empty/ABI mismatch.
func StreamRelativeFrameSizeFromPrefix(prefix []byte) int {
	if ensureABI() != nil || len(prefix) == 0 {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_relative_frame_size_from_prefix(bytePtr(prefix), C.size_t(len(prefix))))
	runtime.KeepAlive(prefix)
	if !ok {
		return 0
	}
	return n
}

// StreamRelativeFrameSourceSize returns 2 for valid seq <= kStreamMaxSequence,
// or 0 if out of range or ABI mismatches.
func StreamRelativeFrameSourceSize(seq uint64) int {
	if ensureABI() != nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_stream_relative_frame_source_size(C.uint64_t(seq)))
	if !ok {
		return 0
	}
	return n
}

// StreamRelativeFrameRepairSize returns 5 (tiny GF16, 1<=W<=256), 6 (full GF16,
// 257<=W<=16384), or 7 (GF32, 1<=W<=16384), or 0 if hdr is ineligible or ABI mismatches.
func StreamRelativeFrameRepairSize(hdr RepairHeader) int {
	if ensureABI() != nil {
		return 0
	}
	cHdr := hdr.toC()
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_stream_relative_frame_repair_size(&cHdr))
	if !ok {
		return 0
	}
	return n
}

// MarshalStreamRelativeSourceTo writes a 2-byte big-endian bit-packed F2
// relative source frame into dst.
//
// SECURITY WARNING: F2 provides NO authentication of its own — use it ONLY under
// an enclosing AEAD transport (SRTP/DTLS/QUIC) that provides authentication and
// bounds [minSeq, maxSeq] to maxSeq - minSeq < StreamFrameRelativeMaxSpan (32,768).
func MarshalStreamRelativeSourceTo(seq uint64, dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	st := C.serval_stream_relative_frame_serialize_source(C.uint64_t(seq), outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("MarshalStreamRelativeSourceTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("MarshalStreamRelativeSourceTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalStreamRelativeSource encodes a 2-byte F2 relative source frame.
func MarshalStreamRelativeSource(seq uint64) ([]byte, error) {
	var buf [StreamFrameRelativeSourceBytes]byte
	n, err := MarshalStreamRelativeSourceTo(seq, buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// MarshalStreamRelativeRepairTo writes a 5/6/7-byte F2 relative repair frame into dst.
// See MarshalStreamRelativeSourceTo for transport-authentication security requirements.
func MarshalStreamRelativeRepairTo(hdr RepairHeader, dst []byte) (int, error) {
	if err := ensureABI(); err != nil {
		return 0, err
	}
	cHdr := hdr.toC()
	var dummy [1]byte
	outPtr := bytePtr(dst)
	if len(dst) == 0 {
		outPtr = (*C.uint8_t)(&dummy[0])
	}
	var written C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_relative_frame_serialize_repair(&cHdr, outPtr, C.size_t(len(dst)), &written)
	runtime.KeepAlive(dst)
	if st != C.SERVAL_STATUS_OK {
		return 0, statusToError("MarshalStreamRelativeRepairTo", st)
	}
	n, ok := sizeToInt(written)
	if !ok || n > len(dst) {
		return 0, newError("MarshalStreamRelativeRepairTo", StatusInternalError, "invalid written size")
	}
	return n, nil
}

// MarshalStreamRelativeRepair encodes a 5/6/7-byte F2 relative repair frame.
func MarshalStreamRelativeRepair(hdr RepairHeader) ([]byte, error) {
	var buf [StreamFrameRelativeMaxBytes]byte
	n, err := MarshalStreamRelativeRepairTo(hdr, buf[:])
	if err != nil {
		return nil, err
	}
	return buf[:n:n], nil
}

// UnmarshalStreamRelativeFrame decodes an F2 relative multiplexed frame from b
// given transport-authenticated [minSeq, maxSeq] (maxSeq - minSeq < 32,768).
func UnmarshalStreamRelativeFrame(b []byte, minSeq, maxSeq uint64) (StreamCompactFrame, int, error) {
	if err := ensureABI(); err != nil {
		return StreamCompactFrame{}, 0, err
	}
	var dummy [1]byte
	inPtr := bytePtr(b)
	if len(b) == 0 {
		inPtr = (*C.uint8_t)(&dummy[0])
	}
	var cFrame C.serval_stream_compact_frame_t
	var consumed C.size_t
	recordLayoutBridgeCall()
	st := C.serval_stream_relative_frame_deserialize(
		inPtr, C.size_t(len(b)),
		C.uint64_t(minSeq), C.uint64_t(maxSeq),
		&cFrame, &consumed,
	)
	runtime.KeepAlive(b)
	if st != C.SERVAL_STATUS_OK {
		return StreamCompactFrame{}, 0, statusToError("UnmarshalStreamRelativeFrame", st)
	}
	n, ok := sizeToInt(consumed)
	if !ok || n > len(b) {
		return StreamCompactFrame{}, 0, newError("UnmarshalStreamRelativeFrame", StatusInternalError, "invalid consumed size")
	}
	return streamCompactFrameFromC(cFrame), n, nil
}
