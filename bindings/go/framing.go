package serval

/*
#include "serval/serval_c.h"
*/
import "C"

import "unsafe"

// RepairHeader is the Mode 2 causal repair header (32 bytes canonical, 6..14 bytes compact).
type RepairHeader struct {
	WinStart        uint64
	WinEndExclusive uint64
	RepairSeq       uint64
	RepairCoord     uint32
	Flags           uint16
	Reserved        uint16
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

func bytesPtr(b []byte) *C.uint8_t {
	if len(b) == 0 {
		return nil
	}
	return (*C.uint8_t)(unsafe.Pointer(&b[0]))
}

func (h RepairHeader) Serialize() ([32]byte, error) {
	c := h.toC()
	var out [32]byte
	rc := C.serval_stream_repair_header_serialize(&c, (*C.uint8_t)(unsafe.Pointer(&out[0])), C.size_t(len(out)))
	if err := checkStatus(rc); err != nil {
		return [32]byte{}, err
	}
	return out, nil
}

func DeserializeRepairHeader(in []byte) (RepairHeader, error) {
	var c C.serval_stream_repair_header_t
	rc := C.serval_stream_repair_header_deserialize(bytesPtr(in), C.size_t(len(in)), &c)
	if err := checkStatus(rc); err != nil {
		return RepairHeader{}, err
	}
	return repairHeaderFromC(c), nil
}

func (h RepairHeader) IsCanonicalAnchored() bool {
	c := h.toC()
	return C.serval_stream_repair_header_is_canonical_anchored(&c) != 0
}

func (h RepairHeader) CompactSize() int {
	c := h.toC()
	return int(C.serval_stream_repair_header_compact_size(&c))
}

func (h RepairHeader) SerializeCompact() ([]byte, error) {
	c := h.toC()
	var buf [C.SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_repair_header_serialize_compact(
		&c, (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	out := make([]byte, int(written))
	copy(out, buf[:int(written)])
	return out, nil
}

func DeserializeRepairHeaderCompact(in []byte) (RepairHeader, int, error) {
	var c C.serval_stream_repair_header_t
	var consumed C.size_t
	rc := C.serval_stream_repair_header_deserialize_compact(bytesPtr(in), C.size_t(len(in)), &c, &consumed)
	if err := checkStatus(rc); err != nil {
		return RepairHeader{}, 0, err
	}
	return repairHeaderFromC(c), int(consumed), nil
}

func (h RepairHeader) RelativeSize() int {
	c := h.toC()
	return int(C.serval_stream_repair_header_relative_size(&c))
}

func (h RepairHeader) SerializeRelative() ([]byte, error) {
	c := h.toC()
	var buf [C.SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_repair_header_serialize_relative(
		&c, (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	out := make([]byte, int(written))
	copy(out, buf[:int(written)])
	return out, nil
}

func DeserializeRepairHeaderRelative(in []byte, minWinStart, maxWinStart uint64) (RepairHeader, int, error) {
	var c C.serval_stream_repair_header_t
	var consumed C.size_t
	rc := C.serval_stream_repair_header_deserialize_relative(
		bytesPtr(in), C.size_t(len(in)), C.uint64_t(minWinStart), C.uint64_t(maxWinStart), &c, &consumed,
	)
	if err := checkStatus(rc); err != nil {
		return RepairHeader{}, 0, err
	}
	return repairHeaderFromC(c), int(consumed), nil
}

// CompactFrameKind distinguishes source vs repair multiplexed frames.
type CompactFrameKind uint32

const (
	FrameKindSource CompactFrameKind = C.SERVAL_STREAM_FRAME_SOURCE
	FrameKindRepair CompactFrameKind = C.SERVAL_STREAM_FRAME_REPAIR
)

// CompactFrame represents a multiplexed M2-Var, F1 Short, or F2 Relative wire frame.
type CompactFrame struct {
	Kind      CompactFrameKind
	SourceSeq uint64
	Repair    RepairHeader
}

func compactFrameFromC(c C.serval_stream_compact_frame_t) CompactFrame {
	return CompactFrame{
		Kind:      CompactFrameKind(c.kind),
		SourceSeq: uint64(c.source_seq),
		Repair:    repairHeaderFromC(c.repair),
	}
}

// M2-Var Compact Frame
func CompactFrameSizeFromPrefix(prefix []byte) int {
	return int(C.serval_stream_compact_frame_size_from_prefix(bytesPtr(prefix), C.size_t(len(prefix))))
}
func CompactFrameSourceSize(seq uint64) int {
	return int(C.serval_stream_compact_frame_source_size(C.uint64_t(seq)))
}
func SerializeCompactFrameSource(seq uint64) ([]byte, error) {
	var buf [C.SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_compact_frame_serialize_source(
		C.uint64_t(seq), (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return append([]byte(nil), buf[:int(written)]...), nil
}
func SerializeCompactFrameRepair(hdr RepairHeader) ([]byte, error) {
	c := hdr.toC()
	var buf [C.SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_compact_frame_serialize_repair(
		&c, (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return append([]byte(nil), buf[:int(written)]...), nil
}
func DeserializeCompactFrame(in []byte) (CompactFrame, int, error) {
	var c C.serval_stream_compact_frame_t
	var consumed C.size_t
	rc := C.serval_stream_compact_frame_deserialize(bytesPtr(in), C.size_t(len(in)), &c, &consumed)
	if err := checkStatus(rc); err != nil {
		return CompactFrame{}, 0, err
	}
	return compactFrameFromC(c), int(consumed), nil
}

// F1 Short Absolute Frame
func ShortFrameSizeFromPrefix(prefix []byte) int {
	return int(C.serval_stream_short_frame_size_from_prefix(bytesPtr(prefix), C.size_t(len(prefix))))
}
func ShortFrameSourceSize(seq uint64) int {
	return int(C.serval_stream_short_frame_source_size(C.uint64_t(seq)))
}
func ShortFrameRepairSize(hdr RepairHeader) int {
	c := hdr.toC()
	return int(C.serval_stream_short_frame_repair_size(&c))
}
func SerializeShortFrameSource(seq uint64) ([]byte, error) {
	var buf [C.SERVAL_STREAM_FRAME_SHORT_MAX_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_short_frame_serialize_source(
		C.uint64_t(seq), (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return append([]byte(nil), buf[:int(written)]...), nil
}
func SerializeShortFrameRepair(hdr RepairHeader) ([]byte, error) {
	c := hdr.toC()
	var buf [C.SERVAL_STREAM_FRAME_SHORT_MAX_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_short_frame_serialize_repair(
		&c, (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return append([]byte(nil), buf[:int(written)]...), nil
}
func DeserializeShortFrame(in []byte) (CompactFrame, int, error) {
	var c C.serval_stream_compact_frame_t
	var consumed C.size_t
	rc := C.serval_stream_short_frame_deserialize(bytesPtr(in), C.size_t(len(in)), &c, &consumed)
	if err := checkStatus(rc); err != nil {
		return CompactFrame{}, 0, err
	}
	return compactFrameFromC(c), int(consumed), nil
}

// F2 Relative Frame (transport-authenticated [minSeq, maxSeq], span < 32,768)
func RelativeFrameSizeFromPrefix(prefix []byte) int {
	return int(C.serval_stream_relative_frame_size_from_prefix(bytesPtr(prefix), C.size_t(len(prefix))))
}
func RelativeFrameSourceSize(seq uint64) int {
	return int(C.serval_stream_relative_frame_source_size(C.uint64_t(seq)))
}
func RelativeFrameRepairSize(hdr RepairHeader) int {
	c := hdr.toC()
	return int(C.serval_stream_relative_frame_repair_size(&c))
}
func SerializeRelativeFrameSource(seq uint64) ([]byte, error) {
	var buf [C.SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_relative_frame_serialize_source(
		C.uint64_t(seq), (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return append([]byte(nil), buf[:int(written)]...), nil
}
func SerializeRelativeFrameRepair(hdr RepairHeader) ([]byte, error) {
	c := hdr.toC()
	var buf [C.SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES]byte
	var written C.size_t
	rc := C.serval_stream_relative_frame_serialize_repair(
		&c, (*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written,
	)
	if err := checkStatus(rc); err != nil {
		return nil, err
	}
	return append([]byte(nil), buf[:int(written)]...), nil
}
func DeserializeRelativeFrame(in []byte, minSeq, maxSeq uint64) (CompactFrame, int, error) {
	var c C.serval_stream_compact_frame_t
	var consumed C.size_t
	rc := C.serval_stream_relative_frame_deserialize(
		bytesPtr(in), C.size_t(len(in)), C.uint64_t(minSeq), C.uint64_t(maxSeq), &c, &consumed,
	)
	if err := checkStatus(rc); err != nil {
		return CompactFrame{}, 0, err
	}
	return compactFrameFromC(c), int(consumed), nil
}
