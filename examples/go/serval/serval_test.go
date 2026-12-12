// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

import (
	"bytes"
	"encoding"
	"errors"
	"math"
	"runtime"
	"sync"
	"testing"
	"time"
	"unsafe"
)

// makePatternPacket derives payload bytes from the full 64-bit id (never repeating every 256 IDs).
func makePatternPacket(id uint64, size int) []byte {
	buf := make([]byte, size)
	for b := 0; b < size; b++ {
		z := id + 0x9e3779b97f4a7c15*(uint64(b)+1)
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		buf[b] = byte((z ^ (z >> 31)) & 0xFF)
	}
	return buf
}

func registerClose(t *testing.T, closer interface{ Close() error }) {
	t.Helper()
	t.Cleanup(func() {
		if err := closer.Close(); err != nil {
			t.Errorf("cleanup Close failed: %v", err)
		}
	})
}

func TestVersionABIAndISA(t *testing.T) {
	if err := CheckABI(); err != nil {
		t.Fatalf("CheckABI failed: %v", err)
	}
	if got := ABIVersion(); got != ExpectedABIVersion {
		t.Fatalf("ABIVersion() = %d, want %d", got, ExpectedABIVersion)
	}
	if ver := Version(); ver == "" {
		t.Fatal("Version() returned empty string")
	}
	if !ISASupported(ISAScalar) {
		t.Fatal("ISASupported(ISAScalar) = false, want true")
	}
	if ISASupported(ISALevel(256)) {
		t.Fatal("ISASupported(256) = true, want false (enum narrowing guard)")
	}
	if ActiveISAName() == "" || HostMaxISAName() == "" {
		t.Fatalf("ISA names empty: active=%q host=%q", ActiveISAName(), HostMaxISAName())
	}
	if ActiveISA().String() == "" || HostMaxISA().String() == "" {
		t.Fatal("ISALevel.String() empty")
	}

	// Quiescent process-global ISA override + Scalar <-> HostMaxISA cross-ISA parity (odd S=257).
	defer ClearForcedISA()
	if err := SetForcedISA(ISALevel(256)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("SetForcedISA(256) err = %v, want ErrInvalidArgument", err)
	}
	if err := SetForcedISA(ISAScalar); err != nil {
		t.Fatalf("SetForcedISA(ISAScalar) failed: %v", err)
	}
	if !HasForcedISA() || ActiveISA() != ISAScalar {
		t.Fatalf("forced ISA mismatch: has=%v active=%v", HasForcedISA(), ActiveISA())
	}

	const K uint32 = 12
	const S = 257
	src := make([][]byte, K)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+4200, S)
	}
	enc, err := NewFountainEncoder(K, S, nil)
	if err != nil {
		t.Fatalf("Scalar NewFountainEncoder: %v", err)
	}
	registerClose(t, enc)
	if err := enc.EncodeBlock(src); err != nil {
		t.Fatalf("Scalar EncodeBlock: %v", err)
	}
	rIndices := []uint32{0, 1, 240, 241, 65536, 100000}
	reps, err := enc.EmitRepairSet(rIndices)
	if err != nil {
		t.Fatalf("Scalar EmitRepairSet: %v", err)
	}

	// Switch to HostMaxISA() and decode Scalar-encoded packets bit-exact.
	ClearForcedISA()
	if HasForcedISA() || ActiveISA() != HostMaxISA() {
		t.Fatalf("ClearForcedISA did not restore HostMaxISA: has=%v active=%v max=%v",
			HasForcedISA(), ActiveISA(), HostMaxISA())
	}
	dec, err := NewFountainDecoder(K, S, nil)
	if err != nil {
		t.Fatalf("HostMaxISA NewFountainDecoder: %v", err)
	}
	registerClose(t, dec)
	for i := uint32(0); i < 6; i++ {
		if err := dec.AddPacket(i, src[i]); err != nil {
			t.Fatalf("AddPacket(src=%d): %v", i, err)
		}
	}
	for i, rIdx := range rIndices {
		pid, ok := FountainRepairPacketID(K, rIdx)
		if !ok {
			t.Fatalf("bad repair id for %d", rIdx)
		}
		if err := dec.AddPacket(pid, reps[i]); err != nil {
			t.Fatalf("AddPacket(rep=%d): %v", rIdx, err)
		}
	}
	rec, err := dec.Decode()
	if err != nil {
		t.Fatalf("HostMaxISA Decode of Scalar repairs failed: %v", err)
	}
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(rec[i], src[i]) {
			t.Fatalf("cross-ISA mismatch at packet %d", i)
		}
	}
}

func TestABIMismatchGate(t *testing.T) {
	// Sequential isolated test verifying that an ABI version mismatch caches
	// ErrABIVersionMismatch and blocks every constructor, helper, and parity bridge
	// BEFORE any layout-dependent C bridge entry occurs.
	defer resetABIForTest(nil)
	resetLayoutBridgeCallsForTest()
	var calls int
	resetABIForTest(func() uint32 {
		calls++
		return ExpectedABIVersion + 98
	})

	if err := CheckABI(); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("CheckABI err = %v, want ErrABIVersionMismatch", err)
	}
	if ABIVersion() != ExpectedABIVersion+98 {
		t.Fatalf("ABIVersion() = %d, want %d", ABIVersion(), ExpectedABIVersion+98)
	}
	// Cached sync.Once must not re-invoke abiVersionFn on subsequent calls.
	if err := CheckABI(); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("second CheckABI err = %v, want ErrABIVersionMismatch", err)
	}
	if calls != 1 {
		t.Fatalf("abiVersionFn called %d times, want 1", calls)
	}

	if _, err := NewFountainEncoder(4, 16, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewFountainEncoder err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewFountainDecoder(4, 16, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewFountainDecoder err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewStreamEncoder(DefaultStreamConfig()); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamEncoder err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewStreamDecoder(DefaultStreamConfig()); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamDecoder err = %v, want ErrABIVersionMismatch", err)
	}
	if err := SetForcedISA(ISAScalar); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("SetForcedISA err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := cDefaultFountainConfig(); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("cDefaultFountainConfig err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := cDefaultStreamConfig(); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("cDefaultStreamConfig err = %v, want ErrABIVersionMismatch", err)
	}
	if _, _, err := cRoundTripFountainHeader(FountainPacketHeader{}); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("cRoundTripFountainHeader err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewThreadPool(2); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewThreadPool err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewFountainEncoderWithPolicy(4, 16, nil, FountainCacheMinimal); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewFountainEncoderWithPolicy err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewFountainEncoderWithPool(4, 16, nil, FountainCacheFull, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewFountainEncoderWithPool err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewFountainDecoderWithPool(4, 16, nil, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewFountainDecoderWithPool err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewStreamEncoderWithPool(DefaultStreamConfig(), nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamEncoderWithPool err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewStreamDecoderWithPool(DefaultStreamConfig(), nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamDecoderWithPool err = %v, want ErrABIVersionMismatch", err)
	}
	if _, _, err := FountainDecodeBlock(4, 16, nil, nil, nil, nil, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("FountainDecodeBlock err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := FountainDecodeBlockFlat(4, 16, nil, nil, nil, nil, nil, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("FountainDecodeBlockFlat err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := FountainDecodeBlockContiguous(4, 16, nil, nil, nil, 0, nil, nil, 0, nil, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("FountainDecodeBlockContiguous err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewFountainRandomRepairIndex(nil, RandomRepairIndexModeBalanced, nil, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewFountainRandomRepairIndex err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewFountainDecodePlan(4, []uint32{0, 1, 2, 3}, nil, nil, nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewFountainDecodePlan err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := (FountainPacketHeader{K: 4, PayloadBytes: 16}).MarshalCompact(); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("FountainPacketHeader.MarshalCompact err = %v, want ErrABIVersionMismatch", err)
	}
	if _, _, err := UnmarshalFountainPacketHeaderCompact(make([]byte, 4)); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("UnmarshalFountainPacketHeaderCompact err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := (RepairHeader{WinEndExclusive: 4, RepairCoord: 32768}).MarshalCompact(); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("RepairHeader.MarshalCompact err = %v, want ErrABIVersionMismatch", err)
	}
	if _, _, err := UnmarshalRepairHeaderCompact(make([]byte, 8)); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("UnmarshalRepairHeaderCompact err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := MarshalStreamShortSource(0); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("MarshalStreamShortSource err = %v, want ErrABIVersionMismatch", err)
	}
	if _, _, err := UnmarshalStreamShortFrame(make([]byte, 2)); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("UnmarshalStreamShortFrame err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := MarshalStreamRelativeSource(0); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("MarshalStreamRelativeSource err = %v, want ErrABIVersionMismatch", err)
	}
	if _, _, err := UnmarshalStreamRelativeFrame(make([]byte, 2), 0, 10); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("UnmarshalStreamRelativeFrame err = %v, want ErrABIVersionMismatch", err)
	}
	if _, _, err := cRoundTripRepairHeader(RepairHeader{}); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("cRoundTripRepairHeader err = %v, want ErrABIVersionMismatch", err)
	}
	// Astra R2 P2-5: Observable check proving ZERO layout-dependent C bridges were entered!
	if got := layoutBridgeCallsForTest(); got != 0 {
		t.Fatalf("layout-dependent C bridge entered %d times under ABI mismatch, want 0", got)
	}

	// Non-error helpers must return safe zero/invalid sentinels without entering C.
	if Version() != "" || ActiveISAName() != "" || HostMaxISAName() != "" {
		t.Fatal("string helpers did not return empty on ABI mismatch")
	}
	if ISASupported(ISAScalar) || HasForcedISA() {
		t.Fatal("bool ISA helpers did not return false on ABI mismatch")
	}
	if FountainDomainSize(4) != 0 || FountainMaxRepairCount(4) != 0 || FountainPacketTier(4, 0) != TierInvalid {
		t.Fatal("fountain pure helpers did not return zero/invalid on ABI mismatch")
	}
	if StreamRepairWireBytes(16, StreamParityGF16) != 0 {
		t.Fatal("StreamRepairWireBytes did not return 0 on ABI mismatch")
	}
	validFH := FountainPacketHeader{K: 4, PayloadBytes: 16}
	validRH := RepairHeader{WinEndExclusive: 4, RepairCoord: 32768}
	if FountainHeaderValidateNative(validFH) || FountainHeaderCompactSizeFromTag(0) != 0 || validFH.CompactSize() != 0 {
		t.Fatal("fountain framing helpers did not return false/0 on ABI mismatch")
	}
	if FountainEncoderWorkspaceBytesWithPolicy(4, 16, nil, FountainCacheFull) != 0 ||
		FountainEncoderEmitScratchBytesWithPolicy(4, 16, 1, FountainCacheFull) != 0 ||
		FountainEncoderConstEmitScratchBytes(4, 16, 1) != 0 ||
		FountainEncoderConstEmitBatchScratchBytes(4, 16, 4, 1) != 0 ||
		FountainEncoderConstEmitSetScratchBytes(4, 16, 4, 1) != 0 ||
		FountainDecodeBlockScratchBytes(4, 16, 4, nil, 1) != 0 ||
		RandomRepairIndexModeName(RandomRepairIndexModeBalanced) != "" ||
		FountainRandomRepairIndexWorkspaceBytes(4, 16, RandomRepairIndexModeBalanced) != 0 ||
		FountainRandomRepairIndexInitScratchBytes(4, 16, RandomRepairIndexModeBalanced, 1) != 0 ||
		FountainRandomRepairIndexEmitScratchBytes(4, 16, RandomRepairIndexModeBalanced, 1) != 0 ||
		FountainDecoderVerifyExtraScratchBytes(4, 16, nil, 1) != 0 ||
		FountainDecodePlanWorkspaceBytes(4, []uint32{0, 1, 2, 3}, nil) != 0 ||
		FountainDecodePlanInitScratchBytes(4, []uint32{0, 1, 2, 3}, nil, 1) != 0 ||
		FountainDecodePlanStripeScratchBytes(4, 16, 4, nil, 1) != 0 {
		t.Fatal("Wave C-2.5 / Wave D sizing helpers did not return 0/empty on ABI mismatch")
	}
	if validRH.IsCanonicalAnchored() || validRH.CompactSize() != 0 || validRH.RelativeSize() != 0 ||
		StreamCompactFrameSourceSize(0) != 0 || StreamShortFrameSourceSize(0) != 0 ||
		StreamRelativeFrameSourceSize(0) != 0 || StreamShortFrameRepairSize(validRH) != 0 ||
		StreamRelativeFrameRepairSize(validRH) != 0 {
		t.Fatal("stream framing helpers did not return false/0 on ABI mismatch")
	}
	if got := layoutBridgeCallsForTest(); got != 0 {
		t.Fatalf("non-error helpers entered layout bridge %d times under ABI mismatch, want 0", got)
	}
}

func TestDefaultConfigsAndHeaderParity(t *testing.T) {
	// Positive control for Astra R2 P2-5 / a63-6 P2-7: verify layout-dependent C
	// bridges ARE counted under -tags serval_test_hooks (6 calls) and remain a
	// zero-overhead no-op (0) in default production builds.
	resetLayoutBridgeCallsForTest()

	cFntDef, err := cDefaultFountainConfig()
	if err != nil {
		t.Fatalf("cDefaultFountainConfig: %v", err)
	}
	if got := DefaultFountainConfig(); got != cFntDef {
		t.Fatalf("DefaultFountainConfig() = %+v, C default = %+v", got, cFntDef)
	}
	cStrDef, err := cDefaultStreamConfig()
	if err != nil {
		t.Fatalf("cDefaultStreamConfig: %v", err)
	}
	if got := DefaultStreamConfig(); got != cStrDef {
		t.Fatalf("DefaultStreamConfig() = %+v, C default = %+v", got, cStrDef)
	}

	fh, err := NewFountainPacketHeader(0x11223344, 105, 100, 1409)
	if err != nil {
		t.Fatalf("NewFountainPacketHeader failed: %v", err)
	}
	goWire := fh.Encode()
	cWire, cOut, err := cRoundTripFountainHeader(fh)
	if err != nil {
		t.Fatalf("cRoundTripFountainHeader failed: %v", err)
	}
	if goWire != cWire {
		t.Fatalf("FountainPacketHeader wire mismatch: go=%x c=%x", goWire, cWire)
	}
	goOut, err := UnmarshalFountainPacketHeader(goWire[:])
	if err != nil || goOut != fh || cOut != fh {
		t.Fatalf("FountainPacketHeader roundtrip mismatch: go=%+v c=%+v want=%+v err=%v", goOut, cOut, fh, err)
	}
	// Verify stdlib encoding.BinaryMarshaler / BinaryUnmarshaler interfaces.
	var bm encoding.BinaryMarshaler = fh
	marshaled, err := bm.MarshalBinary()
	if err != nil || !bytes.Equal(marshaled, goWire[:]) {
		t.Fatalf("FountainPacketHeader.MarshalBinary mismatch: err=%v", err)
	}
	var fhParsed FountainPacketHeader
	var bu encoding.BinaryUnmarshaler = &fhParsed
	if err := bu.UnmarshalBinary(marshaled); err != nil || fhParsed != fh {
		t.Fatalf("FountainPacketHeader.UnmarshalBinary mismatch: got=%+v err=%v", fhParsed, err)
	}
	if err := fhParsed.UnmarshalBinary(append(marshaled, 0)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("FountainPacketHeader.UnmarshalBinary(17B) err = %v, want ErrInvalidSize", err)
	}
	var nilFH *FountainPacketHeader
	if err := nilFH.UnmarshalBinary(marshaled); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nil FountainPacketHeader.UnmarshalBinary err = %v, want ErrInvalidArgument", err)
	}
	if _, err := UnmarshalFountainPacketHeader(goWire[:FountainHeaderBytes-1]); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("short FountainPacketHeader unmarshal err = %v, want ErrInvalidSize", err)
	}
	if _, err := NewFountainPacketHeader(0, 0, 0, 10); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewFountainPacketHeader(k=0) err = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewFountainPacketHeader(0, 0, 10, 0); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("NewFountainPacketHeader(S=0) err = %v, want ErrInvalidSize", err)
	}
	if _, err := NewFountainPacketHeader(0, 0xFFFFFFFF, 3, 10); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("NewFountainPacketHeader(invalid id) err = %v, want ErrCapacityExceeded", err)
	}

	rh := RepairHeader{
		WinStart:        0x0102030405060708,
		WinEndExclusive: 0x0102030405060808,
		RepairSeq:       0x0011223344556677,
		RepairCoord:     0x00800123,
		Flags:           StreamRepairFlagGF32,
		Reserved:        0,
	}
	if rh.ParityField() != StreamParityGF32 {
		t.Fatalf("RepairHeader.ParityField() = %v, want GF32", rh.ParityField())
	}
	goRWire := rh.Encode()
	cRWire, cROut, err := cRoundTripRepairHeader(rh)
	if err != nil {
		t.Fatalf("cRoundTripRepairHeader failed: %v", err)
	}
	if goRWire != cRWire {
		t.Fatalf("RepairHeader wire mismatch: go=%x c=%x", goRWire, cRWire)
	}
	goROut, err := UnmarshalRepairHeader(goRWire[:])
	if err != nil || goROut != rh || cROut != rh {
		t.Fatalf("RepairHeader roundtrip mismatch: go=%+v c=%+v want=%+v err=%v", goROut, cROut, rh, err)
	}
	rMarshaled, err := rh.MarshalBinary()
	if err != nil || !bytes.Equal(rMarshaled, goRWire[:]) {
		t.Fatalf("RepairHeader.MarshalBinary mismatch: err=%v", err)
	}
	var rhParsed RepairHeader
	if err := rhParsed.UnmarshalBinary(rMarshaled); err != nil || rhParsed != rh {
		t.Fatalf("RepairHeader.UnmarshalBinary mismatch: got=%+v err=%v", rhParsed, err)
	}
	if err := rhParsed.UnmarshalBinary(append(rMarshaled, 0)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("RepairHeader.UnmarshalBinary(33B) err = %v, want ErrInvalidSize", err)
	}
	var nilRH *RepairHeader
	if err := nilRH.UnmarshalBinary(rMarshaled); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nil RepairHeader.UnmarshalBinary err = %v, want ErrInvalidArgument", err)
	}
	if _, err := UnmarshalRepairHeader(goRWire[:StreamRepairHeaderBytes-1]); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("short RepairHeader unmarshal err = %v, want ErrInvalidSize", err)
	}
	wantBridgeCalls := int64(0)
	if layoutBridgeInstrumentationEnabled {
		wantBridgeCalls = 6
	}
	if got := layoutBridgeCallsForTest(); got != wantBridgeCalls {
		t.Fatalf("layout-dependent C bridge entries = %d, want %d (hooksEnabled=%v)",
			got, wantBridgeCalls, layoutBridgeInstrumentationEnabled)
	}
}

func TestFountainHelpersAndNumericBounds(t *testing.T) {
	if FountainDomainSize(0) != 0 || FountainDomainSize(100) != 128 {
		t.Fatalf("FountainDomainSize mismatch: (0)=%d (100)=%d", FountainDomainSize(0), FountainDomainSize(100))
	}
	if FountainMaxRepairCount(0) != 0 || FountainMaxRepairCount(3) != (1<<32)-4 {
		t.Fatalf("FountainMaxRepairCount(3) = %d, want %d", FountainMaxRepairCount(3), uint64(1<<32)-4)
	}
	// K=3, T=4 -> last valid repair_idx = 2^32 - 5 -> packet_id = 0xFFFFFFFE -> coord = 0xFFFFFFFF!
	maxIdx := FountainMaxRepairCount(3) - 1
	pid, ok := FountainRepairPacketID(3, maxIdx)
	if !ok || pid != 0xFFFFFFFE {
		t.Fatalf("FountainRepairPacketID(3, maxIdx) = (%#x, %v), want (0xFFFFFFFE, true)", pid, ok)
	}
	coord, ok := FountainRepairCoord(3, maxIdx)
	if !ok || coord != 0xFFFFFFFF {
		t.Fatalf("FountainRepairCoord(3, maxIdx) = (%#x, %v), want (0xFFFFFFFF, true)", coord, ok)
	}
	c2, ok := FountainPacketIDToCoord(3, 0xFFFFFFFE)
	if !ok || c2 != 0xFFFFFFFF {
		t.Fatalf("FountainPacketIDToCoord(3, 0xFFFFFFFE) = (%#x, %v), want (0xFFFFFFFF, true)", c2, ok)
	}
	if _, ok := FountainPacketIDToCoord(3, 0xFFFFFFFF); ok {
		t.Fatal("FountainPacketIDToCoord(3, 0xFFFFFFFF) unexpectedly succeeded")
	}
	if FountainIsValidPacketID(3, 0xFFFFFFFF) {
		t.Fatal("FountainIsValidPacketID(3, 0xFFFFFFFF) unexpectedly true")
	}
	if !FountainIsSourcePacket(3, 2) || FountainIsSourcePacket(3, 3) {
		t.Fatal("FountainIsSourcePacket mismatch")
	}
	if FountainPacketTier(3, 0xFFFFFFFF) != TierInvalid {
		t.Fatalf("FountainPacketTier(invalid) = %v, want TierInvalid", FountainPacketTier(3, 0xFFFFFFFF))
	}
	if FountainPacketTier(3, 0) != Tier8 || FountainPacketTier(3, 3+252) != Tier16 || FountainPacketTier(3, 0xFFFFFFFE) != Tier32 {
		t.Fatal("FountainPacketTier tier escalation mismatch")
	}
	if FountainMaxRepairWireBytes(-1) != 0 || FountainMaxRepairWireBytes(0) != 0 || FountainMaxRepairWireBytes(5) != 8 {
		t.Fatal("FountainMaxRepairWireBytes mismatch")
	}
	if FountainPacketWireBytes(5, 3, 0) != 5 || FountainRepairWireBytesForIndex(5, 3, 251) != 5 || FountainRepairWireBytesForIndex(5, 3, 252) != 8 {
		t.Fatal("odd-S Tier1/Tier2 wire size mismatch")
	}
	if StreamRepairWireBytes(-1, StreamParityGF16) != 0 || StreamRepairWireBytes(5, StreamParityGF16) != 6 || StreamRepairWireBytes(5, StreamParityGF32) != 8 {
		t.Fatal("StreamRepairWireBytes mismatch")
	}

	// Pure numeric & allocation-ceiling boundary tests (zero large allocations!).
	if _, ok := checkedMulInt(maxInt, 2); ok {
		t.Fatal("checkedMulInt(maxInt, 2) should fail")
	}
	if _, ok := checkedExtent(maxInt, 2, 1); ok {
		t.Fatal("checkedExtent overflow should fail")
	}
	if err := preflightAlloc("test", allocPart{1 << 27, 32}); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("preflightAlloc(1<<27 * 32B = 4GiB) err = %v, want ErrInvalidSize", err)
	}
	if err := preflightAlloc("test",
		allocPart{int(MaxBatchAllocBytes/2 + 1), 1},
		allocPart{int(MaxBatchAllocBytes/2 + 1), 1},
	); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("preflightAlloc(aggregate > MaxBatchAllocBytes) err = %v, want ErrInvalidSize", err)
	}
	if err := preflightAlloc("test", allocPart{-1, 8}); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("preflightAlloc(negative) err = %v, want ErrInvalidSize", err)
	}
	// Verify StreamEncoder.EmitRepairBatch rejects huge metadata count cleanly without panicking!
	se, err := NewStreamEncoder(NewStreamConfig(16, 1))
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, se)
	if err := se.AddSourcePacket(0, []byte{0x42}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := se.EmitRepairBatch(1 << 27); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("EmitRepairBatch(1<<27) err = %v, want ErrInvalidSize", err)
	}
	if _, err := se.EmitRepairBatchFlat(1<<27, make([]byte, 16), 2); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("EmitRepairBatchFlat(1<<27, short dst) err = %v, want ErrInvalidSize", err)
	}
}

func TestFountainExactKAcrossTiersOddSAnd2Pow32(t *testing.T) {
	oddSizes := []int{1, 3, 5, 7, 17, 63, 65, 1409}
	for _, S := range oddSizes {
		S := S
		t.Run("odd_S", func(t *testing.T) {
			const K uint32 = 10
			src := make([][]byte, K)
			flatSrc := make([]byte, int(K)*S)
			for i := uint32(0); i < K; i++ {
				src[i] = makePatternPacket(uint64(i)+uint64(S)*1000, S)
				copy(flatSrc[int(i)*S:(int(i)+1)*S], src[i])
			}

			enc, err := NewFountainEncoder(K, S, nil)
			if err != nil {
				t.Fatalf("S=%d NewFountainEncoder: %v", S, err)
			}
			registerClose(t, enc)

			if err := enc.EncodeBlockFlat(flatSrc); err != nil {
				t.Fatalf("S=%d EncodeBlockFlat: %v", S, err)
			}
			if !enc.Finalized() || enc.SourceCount() != K || enc.PacketBytes() != S {
				t.Fatalf("S=%d encoder accessors mismatch", S)
			}

			// Mix Tier 1, Tier 2, and extreme Tier 3 (2^32 - 1 horizon!) repairs.
			maxR := FountainMaxRepairCount(K)
			repairIndices := []uint32{0, 1, 240, 241, 65536, maxR - 1}
			repairs, err := enc.EmitRepairSet(repairIndices)
			if err != nil {
				t.Fatalf("S=%d EmitRepairSet: %v", S, err)
			}
			if len(repairs) != len(repairIndices) {
				t.Fatalf("S=%d len(repairs)=%d, want %d", S, len(repairs), len(repairIndices))
			}
			for i, r := range repairs {
				wantLen := FountainRepairWireBytesForIndex(S, K, repairIndices[i])
				if len(r) != wantLen || cap(r) != wantLen {
					t.Fatalf("S=%d repairs[%d] len=%d cap=%d, want %d", S, i, len(r), cap(r), wantLen)
				}
			}
			origNext := append([]byte(nil), repairs[1]...)
			_ = append(repairs[0], 0xEE, 0xFF)
			if !bytes.Equal(repairs[1], origNext) {
				t.Fatalf("S=%d append on repairs[0] corrupted repairs[1]", S)
			}

			dec, err := NewFountainDecoder(K, S, nil)
			if err != nil {
				t.Fatalf("S=%d NewFountainDecoder: %v", S, err)
			}
			registerClose(t, dec)

			for i := uint32(0); i < 4; i++ {
				if err := dec.AddPacket(i, src[i]); err != nil {
					t.Fatalf("S=%d AddPacket(src=%d): %v", S, i, err)
				}
			}
			for i, rIdx := range repairIndices {
				pid, ok := FountainRepairPacketID(K, rIdx)
				if !ok {
					t.Fatalf("S=%d bad repair packet ID for %d", S, rIdx)
				}
				if err := dec.AddPacket(pid, repairs[i]); err != nil {
					t.Fatalf("S=%d AddPacket(rep=%d): %v", S, rIdx, err)
				}
			}
			if !dec.CanDecode() || dec.ReceivedCount() != K || dec.MissingSourceCount() != 6 {
				t.Fatalf("S=%d decoder counts mismatch", S)
			}
			recovered, err := dec.Decode()
			if err != nil {
				t.Fatalf("S=%d Decode: %v", S, err)
			}
			for i := uint32(0); i < K; i++ {
				if len(recovered[i]) != S || cap(recovered[i]) != S {
					t.Fatalf("S=%d recovered[%d] len=%d cap=%d want %d", S, i, len(recovered[i]), cap(recovered[i]), S)
				}
				if !bytes.Equal(recovered[i], src[i]) {
					t.Fatalf("S=%d mismatch at source %d", S, i)
				}
			}
			stats, err := dec.LastStats()
			if err != nil || stats.LostSourceCount != 6 || stats.RepairUsedCount != 6 || stats.MaxCoord != 0xFFFFFFFF {
				t.Fatalf("S=%d stats mismatch: %+v err=%v", S, stats, err)
			}
		})
	}

	// Tier-2 base K=300 streaming online ingestion + EmitRepairBatch + DecodeFlat.
	t.Run("tier2_K300_streaming", func(t *testing.T) {
		const K2 uint32 = 300
		const S2 = 1409
		src2 := make([][]byte, K2)
		for i := uint32(0); i < K2; i++ {
			src2[i] = makePatternPacket(uint64(i)+1000, S2)
		}
		enc2, err := NewFountainEncoder(K2, S2, nil)
		if err != nil {
			t.Fatalf("NewFountainEncoder(300): %v", err)
		}
		registerClose(t, enc2)
		for i := uint32(0); i < K2; i++ {
			if err := enc2.AddSourcePacket(i, src2[i]); err != nil {
				t.Fatalf("AddSourcePacket(%d): %v", i, err)
			}
		}
		if enc2.AddedSourceCount() != K2 || enc2.Finalized() {
			t.Fatalf("unexpected pre-finalize state: added=%d finalized=%v", enc2.AddedSourceCount(), enc2.Finalized())
		}
		if err := enc2.FinalizeSource(); err != nil {
			t.Fatalf("FinalizeSource: %v", err)
		}
		if enc2.BaseTier() != Tier16 {
			t.Fatalf("BaseTier = %v, want Tier16", enc2.BaseTier())
		}
		reps2, err := enc2.EmitRepairBatch(0, 120)
		if err != nil {
			t.Fatalf("EmitRepairBatch(0, 120): %v", err)
		}
		if enc2.EmittedRepairs() != 120 {
			t.Fatalf("EmittedRepairs = %d, want 120", enc2.EmittedRepairs())
		}
		dec2, err := NewFountainDecoder(K2, S2, nil)
		if err != nil {
			t.Fatalf("NewFountainDecoder(300): %v", err)
		}
		registerClose(t, dec2)
		for i := uint32(0); i < K2-120; i++ {
			if err := dec2.AddPacket(i, src2[i]); err != nil {
				t.Fatalf("AddPacket(src=%d): %v", i, err)
			}
		}
		for r := uint32(0); r < 120; r++ {
			pid, _ := FountainRepairPacketID(K2, r)
			if err := dec2.AddPacket(pid, reps2[r]); err != nil {
				t.Fatalf("AddPacket(rep=%d): %v", r, err)
			}
		}
		flatOut := make([]byte, int(K2)*S2)
		if err := dec2.DecodeFlat(flatOut); err != nil {
			t.Fatalf("DecodeFlat: %v", err)
		}
		for i := uint32(0); i < K2; i++ {
			if !bytes.Equal(flatOut[int(i)*S2:(int(i)+1)*S2], src2[i]) {
				t.Fatalf("K=300 mismatch at source %d", i)
			}
		}
	})
}

func TestFountainK1S5BulkBoundariesAndPaddedShortTier(t *testing.T) {
	// 1. K = 1 (0-byte native scratch) across odd S and all 3 tiers.
	for _, S := range []int{1, 5, 1409} {
		S := S
		t.Run("K1_zero_scratch", func(t *testing.T) {
			src := makePatternPacket(42+uint64(S), S)
			enc, err := NewFountainEncoder(1, S, nil)
			if err != nil {
				t.Fatalf("K=1 S=%d NewFountainEncoder: %v", S, err)
			}
			registerClose(t, enc)
			if err := enc.EncodeBlock([][]byte{src}); err != nil {
				t.Fatalf("K=1 S=%d EncodeBlock: %v", S, err)
			}
			maxR := FountainMaxRepairCount(1)
			rIdxs := []uint32{0, 254, 255, 65535, maxR - 1}
			reps, err := enc.EmitRepairSet(rIdxs)
			if err != nil {
				t.Fatalf("K=1 S=%d EmitRepairSet: %v", S, err)
			}
			dec, err := NewFountainDecoder(1, S, nil)
			if err != nil {
				t.Fatalf("K=1 S=%d NewFountainDecoder: %v", S, err)
			}
			registerClose(t, dec)
			for i, rIdx := range rIdxs {
				pid, _ := FountainRepairPacketID(1, rIdx)
				rec, err := dec.DecodeBlock([]uint32{pid}, [][]byte{reps[i]})
				if err != nil {
					t.Fatalf("K=1 S=%d rIdx=%d DecodeBlock: %v", S, rIdx, err)
				}
				if !bytes.Equal(rec[0], src) {
					t.Fatalf("K=1 S=%d rIdx=%d payload mismatch", S, rIdx)
				}
			}
		})
	}

	// 2. K = 3, S = 5 exhaustive cross-tier batch/set/tight-extent/padded-short-tier matrix.
	t.Run("K3_S5_cross_tier_matrix", func(t *testing.T) {
		const K uint32 = 3
		const S = 5
		src := [][]byte{
			makePatternPacket(10, S),
			makePatternPacket(11, S),
			makePatternPacket(12, S),
		}
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatalf("NewFountainEncoder(3,5): %v", err)
		}
		registerClose(t, enc)
		if err := enc.EncodeBlock(src); err != nil {
			t.Fatalf("EncodeBlock(3,5): %v", err)
		}

		// Consecutive batch crossing Tier 1 (251 -> 5B) into Tier 2 (252 -> 8B)!
		consec, err := enc.EmitRepairBatch(251, 2)
		if err != nil {
			t.Fatalf("EmitRepairBatch(251, 2): %v", err)
		}
		if len(consec) != 2 || len(consec[0]) != 5 || cap(consec[0]) != 5 || len(consec[1]) != 8 || cap(consec[1]) != 8 {
			t.Fatalf("consec batch shape mismatch: (%d/%d, %d/%d)", len(consec[0]), cap(consec[0]), len(consec[1]), cap(consec[1]))
		}
		// Tight last-row extent, 1B-short, undersized stride on EmitRepairBatchTo:
		// Consecutive [251, 252] needs stride >= 8 and extent = 1*8 + 8 = 16; pure Tier 1 [250, 251] needs stride >= 5 and extent = 10.
		t1Tight := make([]byte, 10)
		t1Lens := make([]int, 2)
		if err := enc.EmitRepairBatchTo(250, 2, t1Tight, 5, t1Lens); err != nil {
			t.Fatalf("EmitRepairBatchTo(pure Tier1 tight): %v", err)
		}
		if t1Lens[0] != 5 || t1Lens[1] != 5 {
			t.Fatalf("t1Lens = %v, want [5 5]", t1Lens)
		}
		if err := enc.EmitRepairBatchTo(250, 2, t1Tight[:9], 5, t1Lens); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("EmitRepairBatchTo(1B short) err = %v, want ErrInvalidSize", err)
		}
		if err := enc.EmitRepairBatchTo(251, 2, make([]byte, 16), 5, t1Lens); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("EmitRepairBatchTo(undersized stride across Tier2) err = %v, want ErrInvalidSize", err)
		}
		if err := enc.EmitRepairBatchTo(251, 0, nil, 0, nil); err != nil {
			t.Fatalf("EmitRepairBatchTo(count=0): %v", err)
		}

		// Cross-tier set {251, 252, 65531, 65532} -> [5, 8, 8, 8], plus reversed tight last row {65532, 251} -> extent 8+5=13!
		indices := []uint32{251, 252, 65531, 65532}
		reps, err := enc.EmitRepairSet(indices)
		if err != nil {
			t.Fatalf("EmitRepairSet(K=3,S=5): %v", err)
		}
		wantLens := []int{5, 8, 8, 8}
		for i, w := range wantLens {
			if len(reps[i]) != w || cap(reps[i]) != w {
				t.Fatalf("reps[%d] len=%d cap=%d, want %d", i, len(reps[i]), cap(reps[i]), w)
			}
		}
		revTight := make([]byte, 8+5) // stride=8, last row is Tier-1 5B -> exact extent 13!
		revLens := make([]int, 2)
		if err := enc.EmitRepairSetTo([]uint32{65532, 251}, revTight, 8, revLens); err != nil {
			t.Fatalf("EmitRepairSetTo(tight last row 13B): %v", err)
		}
		if revLens[0] != 8 || revLens[1] != 5 {
			t.Fatalf("revLens = %v, want [8 5]", revLens)
		}
		if err := enc.EmitRepairSetTo([]uint32{65532, 251}, revTight[:12], 8, revLens); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("EmitRepairSetTo(1B short) err = %v, want ErrInvalidSize", err)
		}
		if err := enc.EmitRepairSetTo([]uint32{65532, 251}, make([]byte, 16), 7, revLens); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("EmitRepairSetTo(undersized stride) err = %v, want ErrInvalidSize", err)
		}

		// Padded short-tier admission (0xFF slack on Source 0 and Tier-8 Repair 251) across ALL 4 decode paths!
		paddedSrc0 := append(append([]byte(nil), src[0]...), 0xFF, 0xFF, 0xFF)
		paddedRep251 := append(append([]byte(nil), reps[0]...), 0xFF, 0xFF, 0xFF)
		pid251, _ := FountainRepairPacketID(K, 251)
		pid65532, _ := FountainRepairPacketID(K, 65532)
		ids := []uint32{0, pid251, pid65532}
		paddedPkts := [][]byte{paddedSrc0, paddedRep251, reps[3]}
		exactFlatSrc := append(append(append([]byte(nil), src[0]...), src[1]...), src[2]...)

		dec, err := NewFountainDecoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, dec)

		// Path A: Incremental AddPacket + Decode
		for i := range ids {
			if err := dec.AddPacket(ids[i], paddedPkts[i]); err != nil {
				t.Fatalf("AddPacket(padded %d): %v", ids[i], err)
			}
		}
		recA, err := dec.Decode()
		if err != nil {
			t.Fatalf("incremental Decode(padded): %v", err)
		}
		for i := 0; i < int(K); i++ {
			if len(recA[i]) != S || cap(recA[i]) != S || !bytes.Equal(recA[i], src[i]) {
				t.Fatalf("Path A mismatch at %d", i)
			}
		}

		// Path B: DecodeBlock
		recB, err := dec.DecodeBlock(ids, paddedPkts)
		if err != nil {
			t.Fatalf("DecodeBlock(padded): %v", err)
		}
		for i := 0; i < int(K); i++ {
			if len(recB[i]) != S || cap(recB[i]) != S || !bytes.Equal(recB[i], src[i]) {
				t.Fatalf("Path B mismatch at %d", i)
			}
		}

		// Path C: DecodeBlockFlat
		outC := make([]byte, int(K)*S)
		if err := dec.DecodeBlockFlat(ids, paddedPkts, outC); err != nil {
			t.Fatalf("DecodeBlockFlat(padded): %v", err)
		}
		if !bytes.Equal(outC, exactFlatSrc) {
			t.Fatal("Path C (DecodeBlockFlat) mismatch")
		}

		// Path D: DecodeBlockContiguous (explicit padded lengths + nil canonical lengths + tight last row + 1B short)
		inContigPadded := make([]byte, 3*8)
		copy(inContigPadded[0:8], paddedSrc0)
		copy(inContigPadded[8:16], paddedRep251)
		copy(inContigPadded[16:24], reps[3])
		outD := make([]byte, int(K)*S)
		if err := dec.DecodeBlockContiguous(ids, inContigPadded, 8, []int{8, 8, 8}, outD); err != nil {
			t.Fatalf("DecodeBlockContiguous(padded explicit lens): %v", err)
		}
		if !bytes.Equal(outD, exactFlatSrc) {
			t.Fatal("Path D1 mismatch")
		}
		// Canonical nil packetLens with tight last row: order [pid65532 (8B), pid251 (5B), 0 (5B)] -> extent 2*8 + 5 = 21!
		inTight := make([]byte, 2*8+5)
		copy(inTight[0:8], reps[3])
		copy(inTight[8:13], reps[0])
		copy(inTight[16:21], src[0])
		tightIDs := []uint32{pid65532, pid251, 0}
		if err := dec.DecodeBlockContiguous(tightIDs, inTight, 8, nil, outD); err != nil {
			t.Fatalf("DecodeBlockContiguous(nil lens tight 21B): %v", err)
		}
		if !bytes.Equal(outD, exactFlatSrc) {
			t.Fatal("Path D2 mismatch")
		}
		if err := dec.DecodeBlockContiguous(tightIDs, inTight[:20], 8, nil, outD); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("DecodeBlockContiguous(1B short) err = %v, want ErrInvalidSize", err)
		}
		if err := dec.DecodeBlockContiguous(tightIDs, inTight, 7, nil, outD); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("DecodeBlockContiguous(undersized stride) err = %v, want ErrInvalidSize", err)
		}
	})

	// 3. Invalid huge bulk input rejected BEFORE allocating packing buffer (K=1, S=65536, 65536 nil rows).
	t.Run("huge_invalid_bulk_no_oom", func(t *testing.T) {
		dec, err := NewFountainDecoder(1, 65536, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, dec)
		ids := make([]uint32, 65536)
		nilRows := make([][]byte, 65536)
		dst := make([]byte, 65536)
		if err := dec.DecodeBlockFlat(ids, nilRows, dst); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("DecodeBlockFlat(65536 nil rows) err = %v, want ErrInvalidSize", err)
		}
	})
}

func TestFountainDecodeBlockCleanOnErrorAndSeededReset(t *testing.T) {
	const K uint32 = 16
	const S = 137
	src := make([][]byte, K)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+77, S)
	}

	encCfg := DefaultFountainConfig().WithNumThreads(2)
	enc, err := NewFountainEncoder(K, S, &encCfg)
	if err != nil {
		t.Fatalf("NewFountainEncoder: %v", err)
	}
	registerClose(t, enc)
	if enc.NumThreads() != 2 {
		t.Fatalf("enc.NumThreads() = %d, want 2", enc.NumThreads())
	}
	if err := enc.EncodeBlock(src); err != nil {
		t.Fatalf("EncodeBlock: %v", err)
	}
	reps, err := enc.EmitRepairBatch(0, 8)
	if err != nil {
		t.Fatalf("EmitRepairBatch: %v", err)
	}

	// Failed Reset on seeded finalized encoder must preserve prior finalized block AND NumThreads!
	if err := enc.Reset(0, S, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Reset(k=0) err = %v, want ErrInvalidArgument", err)
	}
	if !enc.Finalized() || enc.SourceCount() != K || enc.NumThreads() != 2 {
		t.Fatalf("failed Reset corrupted encoder state")
	}
	// Verify preserved polynomial still emits identical repairs!
	repCheck, err := enc.EmitRepair(0)
	if err != nil || !bytes.Equal(repCheck, reps[0]) {
		t.Fatalf("failed Reset corrupted encoder polynomial: err=%v", err)
	}
	// Non-nil config change followed by Reset(nil) preserves the NEW NumThreads!
	encCfg3 := DefaultFountainConfig().WithNumThreads(3)
	if err := enc.Reset(K, S, &encCfg3); err != nil {
		t.Fatalf("Reset(non-nil 3T): %v", err)
	}
	if enc.NumThreads() != 3 || enc.Finalized() {
		t.Fatalf("post non-nil Reset state: threads=%d finalized=%v", enc.NumThreads(), enc.Finalized())
	}
	if err := enc.Reset(K, S, nil); err != nil {
		t.Fatalf("Reset(nil cfg): %v", err)
	}
	if enc.NumThreads() != 3 || enc.Finalized() {
		t.Fatalf("Reset(nil) numThreads=%d finalized=%v, want 3/false", enc.NumThreads(), enc.Finalized())
	}

	decCfg := DefaultFountainConfig().WithNumThreads(2)
	dec, err := NewFountainDecoder(K, S, &decCfg)
	if err != nil {
		t.Fatalf("NewFountainDecoder: %v", err)
	}
	registerClose(t, dec)

	ids := make([]uint32, 0, K)
	pkts := make([][]byte, 0, K)
	for i := uint32(0); i < 8; i++ {
		ids = append(ids, i)
		pkts = append(pkts, src[i])
	}
	for r := uint32(0); r < 8; r++ {
		pid, _ := FountainRepairPacketID(K, r)
		ids = append(ids, pid)
		pkts = append(pkts, reps[r])
	}

	seedPopulatedDecoder := func(t *testing.T) {
		t.Helper()
		rec, err := dec.DecodeBlock(ids, pkts)
		if err != nil {
			t.Fatalf("seed DecodeBlock: %v", err)
		}
		for i := uint32(0); i < K; i++ {
			if !bytes.Equal(rec[i], src[i]) {
				t.Fatalf("seed mismatch at %d", i)
			}
		}
		if !dec.CanDecode() || dec.ReceivedCount() != K {
			t.Fatalf("seed did not leave populated decoder: can=%v rec=%d", dec.CanDecode(), dec.ReceivedCount())
		}
	}

	// Carbon [GO-P1-1] + Astra P2-14: Seed populated decoder BEFORE Go-preflight AND C-level errors!
	seedPopulatedDecoder(t)
	if _, err := dec.DecodeBlock(ids[:2], pkts[:1]); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("DecodeBlock(len mismatch) err = %v, want ErrInvalidArgument", err)
	}
	if dec.CanDecode() || dec.ReceivedCount() != 0 {
		t.Fatalf("DecodeBlock Go-preflight mismatch left stale state: can=%v rec=%d", dec.CanDecode(), dec.ReceivedCount())
	}

	seedPopulatedDecoder(t)
	oversized := make([]byte, FountainMaxRepairWireBytes(S)+4)
	if err := dec.DecodeBlockFlat([]uint32{0}, [][]byte{oversized}, make([]byte, int(K)*S)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("DecodeBlockFlat(oversized row) err = %v, want ErrInvalidSize", err)
	}
	if dec.CanDecode() || dec.ReceivedCount() != 0 {
		t.Fatalf("DecodeBlockFlat Go-preflight oversized row left stale state")
	}

	seedPopulatedDecoder(t)
	if err := dec.DecodeBlockContiguous(ids, make([]byte, 16), -1, nil, make([]byte, int(K)*S)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("DecodeBlockContiguous(negative stride) err = %v, want ErrInvalidSize", err)
	}
	if dec.CanDecode() || dec.ReceivedCount() != 0 {
		t.Fatalf("DecodeBlockContiguous Go-preflight negative stride left stale state")
	}

	seedPopulatedDecoder(t)
	if _, err := dec.DecodeBlock(ids[:2], pkts[:2]); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("DecodeBlock(2 pkts) err = %v, want ErrNeedMorePackets", err)
	}
	if dec.CanDecode() || dec.ReceivedCount() != 0 {
		t.Fatalf("DecodeBlock(<K pkts) left stale state")
	}

	// Astra R2 P1-3: DecodeBlock & DecodeBlockFlat with 0 < len(packets) < K MUST
	// reject with ErrNeedMorePackets BEFORE allocating K*S output or packing buffers,
	// while preserving validation-error precedence (bad ID / bad row size still wins)!
	t.Run("insufficient_packets_no_output_alloc_and_validation_precedence", func(t *testing.T) {
		const bigK uint32 = 60 // T = 64, so packet ID 0xFFFFFFFF is outside [0, K + 2^32 - T)
		const bigS = 4096      // K*S = 245,760 B
		bigDec, err := NewFountainDecoder(bigK, bigS, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, bigDec)
		onePkt := makePatternPacket(1, bigS)
		badSizePkt := make([]byte, bigS-1)

		// Validation errors MUST still win over len(packets) < K!
		if _, err := bigDec.DecodeBlock([]uint32{0}, [][]byte{badSizePkt}); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("DecodeBlock(1 bad-size pkt) err = %v, want ErrInvalidSize", err)
		}
		if _, err := bigDec.DecodeBlock([]uint32{math.MaxUint32}, [][]byte{onePkt}); !errors.Is(err, ErrCapacityExceeded) {
			t.Fatalf("DecodeBlock(1 invalid-id pkt) err = %v, want ErrCapacityExceeded", err)
		}

		// Narrow batchAllocLimit strictly BELOW K*S (64 KiB < 256 KiB): if DecodeBlock
		// checked preflight/allocated K*S before len(packets) < K, this would return ErrInvalidSize!
		setBatchAllocLimitForTest(64 * 1024)
		defer setBatchAllocLimitForTest(MaxBatchAllocBytes)

		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		if _, err := bigDec.DecodeBlock([]uint32{0}, [][]byte{onePkt}); !errors.Is(err, ErrNeedMorePackets) {
			t.Fatalf("DecodeBlock(1 valid pkt, K=60) err = %v, want ErrNeedMorePackets", err)
		}
		runtime.ReadMemStats(&after)
		allocDelta := after.TotalAlloc - before.TotalAlloc
		if allocDelta >= uint64(bigK)*uint64(bigS) {
			t.Fatalf("DecodeBlock(1 pkt, K=%d, S=%d) allocated %d bytes (should not allocate K*S=%d)",
				bigK, bigS, allocDelta, uint64(bigK)*uint64(bigS))
		}
		if bigDec.CanDecode() || bigDec.ReceivedCount() != 0 {
			t.Fatalf("bigDec not clean after <K DecodeBlock")
		}

		// Same non-allocating <K guard on DecodeBlockFlat (limit 2 KiB < 1 packed packet 4 KiB).
		setBatchAllocLimitForTest(2 * 1024)
		bigOut := make([]byte, int(bigK)*bigS)
		if err := bigDec.DecodeBlockFlat([]uint32{0}, [][]byte{onePkt}, bigOut); !errors.Is(err, ErrNeedMorePackets) {
			t.Fatalf("DecodeBlockFlat(1 valid pkt, K=60) err = %v, want ErrNeedMorePackets", err)
		}
	})

	// Astra R3 P2-1: Duplicate packet IDs in an underfilled (< K) block MUST surface
	// ErrDuplicatePacket (matching DecodeBlockContiguous's native ingestion order)
	// rather than being masked as ErrNeedMorePackets, and MUST leave a seeded decoder clean.
	t.Run("short_block_duplicate_ids_parity", func(t *testing.T) {
		dupIDs := []uint32{ids[0], ids[0]}
		dupPkts := [][]byte{pkts[0], pkts[0]}
		checkClean := func(t *testing.T, name string, err error) {
			t.Helper()
			if !errors.Is(err, ErrDuplicatePacket) {
				t.Fatalf("%s(dup short block) err = %v, want ErrDuplicatePacket", name, err)
			}
			if dec.CanDecode() || dec.ReceivedCount() != 0 {
				t.Fatalf("%s(dup short block) left stale state: can=%v rec=%d", name, dec.CanDecode(), dec.ReceivedCount())
			}
		}

		seedPopulatedDecoder(t)
		_, err := dec.DecodeBlock(dupIDs, dupPkts)
		checkClean(t, "DecodeBlock", err)

		seedPopulatedDecoder(t)
		checkClean(t, "DecodeBlockFlat", dec.DecodeBlockFlat(dupIDs, dupPkts, make([]byte, int(K)*S)))

		seedPopulatedDecoder(t)
		stride := FountainMaxRepairWireBytes(S)
		contig := make([]byte, 2*stride)
		copy(contig, pkts[0])
		copy(contig[stride:], pkts[0])
		lens := []int{len(pkts[0]), len(pkts[0])}
		checkClean(t, "DecodeBlockContiguous", dec.DecodeBlockContiguous(dupIDs, contig, stride, lens, make([]byte, int(K)*S)))

		// Distinct short IDs still report ErrNeedMorePackets.
		seedPopulatedDecoder(t)
		if _, err := dec.DecodeBlock(ids[:2], pkts[:2]); !errors.Is(err, ErrNeedMorePackets) {
			t.Fatalf("DecodeBlock(distinct short) err = %v, want ErrNeedMorePackets", err)
		}
	})

	seedPopulatedDecoder(t)
	if _, err := dec.DecodeBlock(nil, nil); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("DecodeBlock(empty) err = %v, want ErrNeedMorePackets", err)
	}
	if dec.CanDecode() || dec.ReceivedCount() != 0 {
		t.Fatalf("DecodeBlock(empty) left stale state")
	}

	// Post-success reuse: repeated DecodeFlat directly after DecodeBlock, plus overlap check.
	seedPopulatedDecoder(t)
	flatAgain := make([]byte, int(K)*S)
	if err := dec.DecodeFlat(flatAgain); err != nil {
		t.Fatalf("DecodeFlat after DecodeBlock failed: %v", err)
	}
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(flatAgain[int(i)*S:(int(i)+1)*S], src[i]) {
			t.Fatalf("DecodeFlat repeat mismatch at %d", i)
		}
	}

	inStride := FountainMaxRepairWireBytes(S)
	inContig := make([]byte, int(K)*inStride)
	inLens := make([]int, K)
	for i := range pkts {
		copy(inContig[i*inStride:], pkts[i])
		inLens[i] = len(pkts[i])
	}
	contigOut := make([]byte, int(K)*S)
	if err := dec.DecodeBlockContiguous(ids, inContig, inStride, inLens, contigOut); err != nil {
		t.Fatalf("DecodeBlockContiguous: %v", err)
	}
	if !bytes.Equal(contigOut, flatAgain) {
		t.Fatal("DecodeBlockContiguous output mismatch")
	}
	if err := dec.DecodeBlockContiguous(ids, inContig, inStride, inLens, inContig[:int(K)*S]); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("DecodeBlockContiguous(overlap) err = %v, want ErrInvalidArgument", err)
	}
	if dec.CanDecode() || dec.ReceivedCount() != 0 {
		t.Fatalf("DecodeBlockContiguous(overlap) left stale state")
	}

	// Zero-alloc EmitRepairBatchTo parity check.
	if err := enc.EncodeBlock(src); err != nil {
		t.Fatalf("re-EncodeBlock: %v", err)
	}
	batchFlat := make([]byte, 8*inStride)
	batchLens := make([]int, 8)
	if err := enc.EmitRepairBatchTo(0, 8, batchFlat, inStride, batchLens); err != nil {
		t.Fatalf("EmitRepairBatchTo: %v", err)
	}
	for r := 0; r < 8; r++ {
		if batchLens[r] != len(reps[r]) || !bytes.Equal(batchFlat[r*inStride:r*inStride+batchLens[r]], reps[r]) {
			t.Fatalf("EmitRepairBatchTo[%d] mismatch", r)
		}
	}

	// Failed decoder Reset preserves populated state; non-nil Reset updates NumThreads -> Reset(nil) preserves!
	seedPopulatedDecoder(t)
	if err := dec.Reset(0, S, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("dec.Reset(k=0) err = %v, want ErrInvalidArgument", err)
	}
	if !dec.CanDecode() || dec.ReceivedCount() != K || dec.NumThreads() != 2 {
		t.Fatalf("failed dec.Reset corrupted populated state")
	}
	decCfg3 := DefaultFountainConfig().WithNumThreads(3)
	if err := dec.Reset(K, S, &decCfg3); err != nil {
		t.Fatalf("dec.Reset(3T): %v", err)
	}
	if dec.NumThreads() != 3 || dec.ReceivedCount() != 0 {
		t.Fatalf("dec.Reset(3T) state: threads=%d rec=%d", dec.NumThreads(), dec.ReceivedCount())
	}
	if err := dec.Reset(K, S, nil); err != nil {
		t.Fatalf("dec.Reset(nil): %v", err)
	}
	if dec.NumThreads() != 3 {
		t.Fatalf("dec.Reset(nil) lost NumThreads: got %d want 3", dec.NumThreads())
	}
	for i := range ids {
		if err := dec.AddPacket(ids[i], pkts[i]); err != nil {
			t.Fatalf("incremental AddPacket(%d): %v", ids[i], err)
		}
	}
	rec2, err := dec.Decode()
	if err != nil {
		t.Fatalf("incremental Decode: %v", err)
	}
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(rec2[i], src[i]) {
			t.Fatalf("incremental Decode mismatch at %d", i)
		}
	}
}

func TestStreamCausalBurstsRolloverEvictionAndMalformedHeaders(t *testing.T) {
	configs := []StreamConfig{
		NewStreamConfig(128, 1409).WithParityField(StreamParityGF16).WithChunkSchedule(StreamChunkFlat256).WithKeySeed(0x2026),
		NewStreamConfig(64, 17).WithParityField(StreamParityGF32).WithChunkSchedule(StreamChunkDyadicRamp).WithKeySeed(0xCAFE),
		NewStreamConfig(32, 1).WithParityField(StreamParityGF16).WithKeySeed(7),
	}

	for _, cfg := range configs {
		cfg := cfg
		t.Run("stream_config", func(t *testing.T) {
			S := cfg.PacketBytes
			wire := StreamRepairWireBytes(S, cfg.ParityField)
			enc, err := NewStreamEncoder(cfg)
			if err != nil {
				t.Fatalf("NewStreamEncoder(%+v): %v", cfg, err)
			}
			registerClose(t, enc)
			dec, err := NewStreamDecoder(cfg)
			if err != nil {
				t.Fatalf("NewStreamDecoder(%+v): %v", cfg, err)
			}
			registerClose(t, dec)
			if enc.RepairWireBytes() != wire || dec.RepairWireBytes() != wire || enc.WindowSize() != cfg.WindowSize {
				t.Fatalf("stream accessor mismatch")
			}

			// Start across 32,768 ring boundary to test sequence rollover!
			const startSeq uint64 = 32750
			const totalPkts uint64 = 120
			truth := make([][]byte, totalPkts)
			dropped := make(map[uint64]bool)
			for i := uint64(0); i < totalPkts; i++ {
				seq := startSeq + i
				truth[i] = makePatternPacket(seq, S)
				if (i >= 10 && i < 14) || (i >= 40 && i < 48) {
					dropped[seq] = true
				}
			}

			recovered := make(map[uint64][]byte)
			for i := uint64(0); i < totalPkts; i++ {
				seq := startSeq + i
				if err := enc.AddSourcePacket(seq, truth[i]); err != nil {
					t.Fatalf("enc.AddSourcePacket(%d): %v", seq, err)
				}
				if !dropped[seq] {
					if err := dec.AddSourcePacket(seq, truth[i]); err != nil {
						t.Fatalf("dec.AddSourcePacket(%d): %v", seq, err)
					}
				}

				if i == 18 {
					buf := make([]byte, wire)
					for r := 0; r < 4; r++ {
						hdr, n, err := enc.EmitRepairTo(buf)
						if err != nil || n != wire {
							t.Fatalf("EmitRepairTo: n=%d err=%v", n, err)
						}
						if err := dec.AddRepairPacket(hdr, buf[:n]); err != nil {
							t.Fatalf("AddRepairPacket: %v", err)
						}
					}
					if dec.PendingRecoveredCount() != 4 {
						t.Fatalf("PendingRecoveredCount = %d, want 4", dec.PendingRecoveredCount())
					}
					// Short destination returns ErrInvalidSize WITHOUT losing the packet!
					if _, ok, err := dec.PopRecoveredTo(nil); !errors.Is(err, ErrInvalidSize) || ok {
						t.Fatalf("PopRecoveredTo(nil) = (%v, %v), want (false, ErrInvalidSize)", ok, err)
					}
					if S > 1 {
						if _, ok, err := dec.PopRecoveredTo(make([]byte, S-1)); !errors.Is(err, ErrInvalidSize) || ok {
							t.Fatalf("PopRecoveredTo(short) = (%v, %v), want (false, ErrInvalidSize)", ok, err)
						}
					}
					if dec.PendingRecoveredCount() != 4 {
						t.Fatalf("short PopRecoveredTo consumed packet! pending=%d", dec.PendingRecoveredCount())
					}

					dst := make([]byte, S)
					for {
						rSeq, ok, err := dec.PopRecoveredTo(dst)
						if err != nil {
							t.Fatalf("PopRecoveredTo: %v", err)
						}
						if !ok {
							break
						}
						if _, dup := recovered[rSeq]; dup {
							t.Fatalf("duplicate recovery seq=%d", rSeq)
						}
						recovered[rSeq] = append([]byte(nil), dst...)
					}
					if err := enc.AdvanceWindow(startSeq + 19); err != nil {
						t.Fatalf("AdvanceWindow: %v", err)
					}
				}

				if i == 55 {
					hdrs, reps, err := enc.EmitRepairBatch(8)
					if err != nil {
						t.Fatalf("EmitRepairBatch(8): %v", err)
					}
					for idx, rp := range reps {
						if len(rp) != wire || cap(rp) != wire {
							t.Fatalf("Stream EmitRepairBatch[%d] len=%d cap=%d want %d", idx, len(rp), cap(rp), wire)
						}
					}
					if err := dec.AddRepairBatch(hdrs, reps); err != nil {
						t.Fatalf("AddRepairBatch: %v", err)
					}
					drained, err := dec.DrainRecovered()
					if err != nil {
						t.Fatalf("DrainRecovered: %v", err)
					}
					for _, rp := range drained {
						if _, dup := recovered[rp.Seq]; dup {
							t.Fatalf("duplicate recovery seq=%d", rp.Seq)
						}
						recovered[rp.Seq] = rp.Data
					}
				}
			}

			if len(recovered) != len(dropped) {
				t.Fatalf("recovered %d/%d", len(recovered), len(dropped))
			}
			for seq := range dropped {
				got, ok := recovered[seq]
				if !ok {
					t.Fatalf("seq %d not recovered", seq)
				}
				if !bytes.Equal(got, truth[seq-startSeq]) {
					t.Fatalf("seq %d payload mismatch", seq)
				}
			}

			lastSeq := startSeq + totalPkts - 1
			if !dec.HasSourcePacket(lastSeq) {
				t.Fatalf("HasSourcePacket(%d) = false", lastSeq)
			}
			owned, err := dec.SourcePacket(lastSeq)
			if err != nil || !bytes.Equal(owned, truth[totalPkts-1]) {
				t.Fatalf("SourcePacket(%d) mismatch: err=%v", lastSeq, err)
			}
			owned[0] ^= 0xFF
			bufCopy := make([]byte, S)
			if err := dec.CopySourcePacket(lastSeq, bufCopy); err != nil || !bytes.Equal(bufCopy, truth[totalPkts-1]) {
				t.Fatalf("CopySourcePacket(%d) mutated or failed: err=%v", lastSeq, err)
			}
			if err := dec.CopySourcePacket(lastSeq, nil); !errors.Is(err, ErrInvalidSize) {
				t.Fatalf("CopySourcePacket(nil) err = %v, want ErrInvalidSize", err)
			}
			if _, err := dec.SourcePacket(9999999); !errors.Is(err, ErrNeedMorePackets) {
				t.Fatalf("SourcePacket(absent) err = %v, want ErrNeedMorePackets", err)
			}
			stats, err := dec.Stats()
			if err != nil || stats.PacketsRecovered != uint64(len(dropped)) {
				t.Fatalf("StreamDecoder.Stats mismatch: %+v err=%v", stats, err)
			}
		})
	}

	// Bounded FIFO eviction without polling!
	t.Run("bounded_fifo_eviction", func(t *testing.T) {
		evCfg := NewStreamConfig(16, 16).WithDecoderHistoryWindows(1)
		evEnc, err := NewStreamEncoder(evCfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, evEnc)
		evDec, err := NewStreamDecoder(evCfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, evDec)

		for seq := uint64(0); seq < 8; seq++ {
			p := makePatternPacket(seq, 16)
			if err := evEnc.AddSourcePacket(seq, p); err != nil {
				t.Fatal(err)
			}
			if seq != 2 {
				if err := evDec.AddSourcePacket(seq, p); err != nil {
					t.Fatal(err)
				}
			}
		}
		hdr, rep, err := evEnc.EmitRepair()
		if err != nil {
			t.Fatal(err)
		}
		if err := evDec.AddRepairPacket(hdr, rep); err != nil {
			t.Fatal(err)
		}
		if evDec.PendingRecoveredCount() == 0 {
			t.Fatal("expected pending recovered packet before eviction")
		}
		for seq := uint64(8); seq < 320; seq++ {
			p := makePatternPacket(seq, 16)
			if err := evEnc.AddSourcePacket(seq, p); err != nil {
				t.Fatal(err)
			}
			if err := evDec.AddSourcePacket(seq, p); err != nil {
				t.Fatal(err)
			}
		}
		if evDec.HasSourcePacket(2) {
			t.Fatal("expected seq 2 to be evicted from source history after 320 packets")
		}
		if _, ok, err := evDec.PopRecovered(); err != nil || ok {
			t.Fatalf("PopRecovered after eviction = (%v, %v), want (false, nil)", ok, err)
		}
	})

	// Astra P2-8: Single-field-mutation malformed-header tests starting from a genuine
	// valid (validHdr, validRep) pair on fresh equivalent decoders!
	t.Run("malformed_headers_single_field_mutation", func(t *testing.T) {
		cfg := NewStreamConfig(16, 17).WithParityField(StreamParityGF16).WithKeySeed(0x1357)
		src := make([][]byte, 8)
		for seq := uint64(0); seq < 8; seq++ {
			src[seq] = makePatternPacket(seq+700, 17)
		}
		enc, err := NewStreamEncoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		for seq := uint64(0); seq < 8; seq++ {
			if err := enc.AddSourcePacket(seq, src[seq]); err != nil {
				t.Fatal(err)
			}
		}
		validHdr, validRep, err := enc.EmitRepair()
		if err != nil {
			t.Fatal(err)
		}

		newSeededDecoder := func(t *testing.T, dropSeq uint64) *StreamDecoder {
			t.Helper()
			d, err := NewStreamDecoder(cfg)
			if err != nil {
				t.Fatal(err)
			}
			registerClose(t, d)
			for seq := uint64(0); seq < 8; seq++ {
				if seq == dropSeq {
					continue
				}
				if err := d.AddSourcePacket(seq, src[seq]); err != nil {
					t.Fatal(err)
				}
			}
			return d
		}

		// Control: unmodified genuine pair succeeds and recovers erased seq 3!
		ctrl := newSeededDecoder(t, 3)
		if err := ctrl.AddRepairPacket(validHdr, validRep); err != nil {
			t.Fatalf("control valid repair rejected: %v", err)
		}
		rec, ok, err := ctrl.PopRecovered()
		if err != nil || !ok || rec.Seq != 3 || !bytes.Equal(rec.Data, src[3]) {
			t.Fatalf("control recovery mismatch: ok=%v seq=%d err=%v", ok, rec.Seq, err)
		}

		mutations := []struct {
			name    string
			mutate  func(h RepairHeader) (RepairHeader, []byte)
			wantErr error
		}{
			{
				name: "inverted_window",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					h.WinStart, h.WinEndExclusive = h.WinEndExclusive, h.WinStart
					return h, validRep
				},
				wantErr: ErrInvalidArgument,
			},
			{
				name: "span_exceeds_W",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					h.WinEndExclusive = h.WinStart + uint64(cfg.WindowSize) + 1
					return h, validRep
				},
				wantErr: ErrInvalidArgument,
			},
			{
				name: "coord_collides_with_source_seq3",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					h.RepairCoord = 3 // collides with seq 3 in [0, 8)
					return h, validRep
				},
				wantErr: ErrInvalidArgument,
			},
			{
				name: "coord_out_of_gf16_range",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					h.RepairCoord = 65536
					return h, validRep
				},
				wantErr: ErrInvalidArgument,
			},
			{
				name: "nonzero_reserved",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					h.Reserved = 1
					return h, validRep
				},
				wantErr: ErrInvalidArgument,
			},
			{
				name: "unknown_flag_bit",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					h.Flags |= 0x0002
					return h, validRep
				},
				wantErr: ErrInvalidArgument,
			},
			{
				name: "wrong_parity_field_flag",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					h.Flags |= StreamRepairFlagGF32
					return h, validRep
				},
				wantErr: ErrInvalidArgument,
			},
			{
				name: "short_wire_payload",
				mutate: func(h RepairHeader) (RepairHeader, []byte) {
					return h, validRep[:len(validRep)-1]
				},
				wantErr: ErrInvalidSize,
			},
		}
		for _, tc := range mutations {
			tc := tc
			t.Run(tc.name, func(t *testing.T) {
				d := newSeededDecoder(t, 3)
				h, rep := tc.mutate(validHdr)
				err := d.AddRepairPacket(h, rep)
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("mutation %s err = %v, want %v", tc.name, err, tc.wantErr)
				}
				if d.PendingRecoveredCount() != 0 {
					t.Fatalf("mutation %s unexpectedly recovered a packet", tc.name)
				}
			})
		}

		// Separate case: default trust-transport mode drops redundant all-known
		// repairs in O(1); opt-in SetVerifyWireConsistency(true) rejects corrupted
		// degree-0 payloads!
		t.Run("corrupted_degree0_payload", func(t *testing.T) {
			d := newSeededDecoder(t, 999) // all 8 source packets present (degree 0)
			corrupt := append([]byte(nil), validRep...)
			corrupt[0] ^= 0xFF
			if err := d.AddRepairPacket(validHdr, corrupt); err != nil {
				t.Fatalf("default trust-transport mode rejected redundant degree-0 repair: %v", err)
			}
			if err := d.SetVerifyWireConsistency(true); err != nil {
				t.Fatalf("SetVerifyWireConsistency(true): %v", err)
			}
			if err := d.AddRepairPacket(validHdr, corrupt); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("strict verify mode corrupted degree-0 err = %v, want ErrInvalidArgument", err)
			}
		})

		// Astra R2 P2-7: Verify documented partial-commit-on-error on AddRepairBatch
		// AND AddRepairBatchFlat. A valid 1st repair followed by a 2nd repair whose
		// failure is only detectable after ingesting the 1st (corrupted payload that
		// becomes a degree-0 consistency check once seq 3 is recovered) MUST return
		// an error while leaving the 1st repair committed (seq 3 recovered). A
		// structurally invalid 2nd header may instead be rejected up front; either
		// way the decoder must stay consistent (pending in {0, 1}, never corrupt).
		t.Run("add_repair_batch_partial_commit_on_error", func(t *testing.T) {
			corruptRep := append([]byte(nil), validRep...)
			corruptRep[0] ^= 0xFF
			wireLen := len(validRep)
			flatOf := func(a, b []byte) []byte {
				f := make([]byte, 2*wireLen)
				copy(f[0:wireLen], a)
				copy(f[wireLen:2*wireLen], b)
				return f
			}
			checkCommitted := func(t *testing.T, name string, d *StreamDecoder) {
				t.Helper()
				if got := d.PendingRecoveredCount(); got != 1 {
					t.Fatalf("%s partial commit pending = %d, want 1", name, got)
				}
				rec, err := d.DrainRecovered()
				if err != nil || len(rec) != 1 || rec[0].Seq != 3 || !bytes.Equal(rec[0].Data, src[3]) {
					t.Fatalf("%s partial-commit recovery mismatch: len=%d err=%v", name, len(rec), err)
				}
				if !d.HasSourcePacket(3) {
					t.Fatalf("%s: committed seq 3 missing from history", name)
				}
			}

			// 1) Genuine partial commit: AddRepairBatch ([][]byte) with strict wire-consistency verification.
			d1 := newSeededDecoder(t, 3)
			if err := d1.SetVerifyWireConsistency(true); err != nil {
				t.Fatal(err)
			}
			if err := d1.AddRepairBatch([]RepairHeader{validHdr, validHdr}, [][]byte{validRep, corruptRep}); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("AddRepairBatch(valid, corrupt) err = %v, want ErrInvalidArgument", err)
			}
			checkCommitted(t, "AddRepairBatch", d1)

			// 2) Genuine partial commit: AddRepairBatchFlat (contiguous) with strict wire-consistency verification.
			d2 := newSeededDecoder(t, 3)
			if err := d2.SetVerifyWireConsistency(true); err != nil {
				t.Fatal(err)
			}
			if err := d2.AddRepairBatchFlat([]RepairHeader{validHdr, validHdr}, flatOf(validRep, corruptRep), wireLen); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("AddRepairBatchFlat(valid, corrupt) err = %v, want ErrInvalidArgument", err)
			}
			checkCommitted(t, "AddRepairBatchFlat", d2)

			// 3) Structurally invalid 2nd header: must error; any committed prefix must be exact.
			badHdr := validHdr
			badHdr.Reserved = 1
			for _, flat := range []bool{false, true} {
				d3 := newSeededDecoder(t, 3)
				var err error
				if flat {
					err = d3.AddRepairBatchFlat([]RepairHeader{validHdr, badHdr}, flatOf(validRep, validRep), wireLen)
				} else {
					err = d3.AddRepairBatch([]RepairHeader{validHdr, badHdr}, [][]byte{validRep, validRep})
				}
				if !errors.Is(err, ErrInvalidArgument) {
					t.Fatalf("batch(valid, badHdr) flat=%v err = %v, want ErrInvalidArgument", flat, err)
				}
				switch d3.PendingRecoveredCount() {
				case 0:
					// Up-front structural rejection: retrying just the valid prefix must still recover seq 3.
					if err := d3.AddRepairPacket(validHdr, validRep); err != nil {
						t.Fatalf("retry valid prefix flat=%v: %v", flat, err)
					}
					checkCommitted(t, "retry-after-structural-reject", d3)
				case 1:
					checkCommitted(t, "structural-reject-partial", d3)
				default:
					t.Fatalf("batch(valid, badHdr) flat=%v left pending=%d", flat, d3.PendingRecoveredCount())
				}
			}
		})

		// Astra R2 P1-2: DrainRecovered must enforce aggregate descriptor + payload
		// allocation ceiling BEFORE allocating or popping, preserving the FIFO intact!
		t.Run("drain_recovered_aggregate_alloc_ceiling", func(t *testing.T) {
			dCfg := NewStreamConfig(32, 64)
			dEnc, err := NewStreamEncoder(dCfg)
			if err != nil {
				t.Fatal(err)
			}
			registerClose(t, dEnc)
			dDec, err := NewStreamDecoder(dCfg)
			if err != nil {
				t.Fatal(err)
			}
			registerClose(t, dDec)

			truth := make([][]byte, 8)
			for seq := uint64(0); seq < 8; seq++ {
				truth[seq] = makePatternPacket(seq+900, 64)
				if err := dEnc.AddSourcePacket(seq, truth[seq]); err != nil {
					t.Fatal(err)
				}
				// Drop seq 2, 3, 4, 5 (4 packets).
				if seq < 2 || seq > 5 {
					if err := dDec.AddSourcePacket(seq, truth[seq]); err != nil {
						t.Fatal(err)
					}
				}
			}
			for r := 0; r < 4; r++ {
				h, rep, err := dEnc.EmitRepair()
				if err != nil {
					t.Fatal(err)
				}
				if err := dDec.AddRepairPacket(h, rep); err != nil {
					t.Fatal(err)
				}
			}
			if got := dDec.PendingRecoveredCount(); got != 4 {
				t.Fatalf("PendingRecoveredCount = %d, want 4", got)
			}

			// Limit = 256 B: the 4 x 64 B payloads fit EXACTLY (256 B) and the descriptors
			// alone (4 x sizeof(RecoveredPacket) = 128 B on 64-bit, 80 B on 32-bit) fit too;
			// ONLY their sum (>= 336 B) exceeds the limit, so this fails if either term is dropped.
			if 4*int(unsafe.Sizeof(RecoveredPacket{})) > 256 {
				t.Fatalf("descriptor bytes %d unexpectedly exceed 256", 4*int(unsafe.Sizeof(RecoveredPacket{})))
			}
			setBatchAllocLimitForTest(256)
			defer setBatchAllocLimitForTest(MaxBatchAllocBytes)

			if pkts, err := dDec.DrainRecovered(); !errors.Is(err, ErrInvalidSize) || len(pkts) != 0 {
				t.Fatalf("DrainRecovered(over aggregate ceiling) = (len=%d, err=%v), want (0, ErrInvalidSize)", len(pkts), err)
			}
			// FIFO MUST be completely preserved after rejected drain!
			if got := dDec.PendingRecoveredCount(); got != 4 {
				t.Fatalf("FIFO lost entries on oversized DrainRecovered: pending=%d want 4", got)
			}

			setBatchAllocLimitForTest(MaxBatchAllocBytes)
			drained, err := dDec.DrainRecovered()
			if err != nil || len(drained) != 4 {
				t.Fatalf("DrainRecovered(restored limit) = (len=%d, err=%v), want (4, nil)", len(drained), err)
			}
			for _, pkt := range drained {
				if pkt.Seq < 2 || pkt.Seq > 5 || !bytes.Equal(pkt.Data, truth[pkt.Seq]) {
					t.Fatalf("drained packet seq=%d mismatch", pkt.Seq)
				}
			}
		})
	})

	// Astra P2-14 & P2-9: Seeded live state preserved on failed Stream Reset,
	// non-nil config update -> Reset(nil) preservation, plus flat batch uniqueness!
	t.Run("seeded_stream_reset_and_flat_batch", func(t *testing.T) {
		tCfg := NewStreamConfig(32, 65).WithNumThreads(2)
		tEnc, err := NewStreamEncoder(tCfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, tEnc)
		tDec, err := NewStreamDecoder(tCfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, tDec)

		// Seed active window + pending recovery BEFORE testing failed Reset!
		for seq := uint64(0); seq < 8; seq++ {
			p := makePatternPacket(seq+300, 65)
			if err := tEnc.AddSourcePacket(seq, p); err != nil {
				t.Fatal(err)
			}
			if seq != 4 {
				if err := tDec.AddSourcePacket(seq, p); err != nil {
					t.Fatal(err)
				}
			}
		}
		seedHdr, seedRep, err := tEnc.EmitRepair()
		if err != nil {
			t.Fatal(err)
		}
		if err := tDec.AddRepairPacket(seedHdr, seedRep); err != nil {
			t.Fatal(err)
		}
		if tEnc.ActiveWindowCount() != 8 || tDec.PendingRecoveredCount() != 1 {
			t.Fatalf("seeded stream state unexpected: active=%d pending=%d",
				tEnc.ActiveWindowCount(), tDec.PendingRecoveredCount())
		}

		badCfg := DefaultStreamConfig()
		badCfg.WindowSize = 4 // invalid (< 16)
		if err := tEnc.Reset(&badCfg); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("tEnc.Reset(invalid) err = %v", err)
		}
		if tEnc.ActiveWindowCount() != 8 || tEnc.WindowSize() != 32 || tEnc.NumThreads() != 2 {
			t.Fatalf("failed StreamEncoder.Reset corrupted seeded state")
		}
		if err := tDec.Reset(&badCfg); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("tDec.Reset(invalid) err = %v", err)
		}
		if tDec.PendingRecoveredCount() != 1 || tDec.WindowSize() != 32 || tDec.NumThreads() != 2 {
			t.Fatalf("failed StreamDecoder.Reset corrupted seeded pending recovery")
		}

		// Non-nil config update changes W & NumThreads and clears state; Reset(nil) preserves NEW config!
		newCfg := NewStreamConfig(64, 65).WithNumThreads(3)
		if err := tEnc.Reset(&newCfg); err != nil {
			t.Fatalf("tEnc.Reset(newCfg): %v", err)
		}
		if tEnc.WindowSize() != 64 || tEnc.NumThreads() != 3 || tEnc.ActiveWindowCount() != 0 {
			t.Fatalf("tEnc.Reset(newCfg) mismatch")
		}
		if err := tEnc.Reset(nil); err != nil {
			t.Fatalf("tEnc.Reset(nil): %v", err)
		}
		if tEnc.WindowSize() != 64 || tEnc.NumThreads() != 3 {
			t.Fatalf("tEnc.Reset(nil) lost updated config")
		}
		if err := tDec.Reset(&newCfg); err != nil {
			t.Fatalf("tDec.Reset(newCfg): %v", err)
		}
		if tDec.WindowSize() != 64 || tDec.NumThreads() != 3 || tDec.PendingRecoveredCount() != 0 {
			t.Fatalf("tDec.Reset(newCfg) mismatch")
		}
		if err := tDec.Reset(nil); err != nil {
			t.Fatalf("tDec.Reset(nil): %v", err)
		}
		if tDec.WindowSize() != 64 || tDec.NumThreads() != 3 {
			t.Fatalf("tDec.Reset(nil) lost updated config")
		}

		// Flat batch with explicit rowStride > wireLen + exact uniqueness check.
		for seq := uint64(0); seq < 16; seq++ {
			p := makePatternPacket(seq+300, 65)
			if err := tEnc.AddSourcePacket(seq, p); err != nil {
				t.Fatal(err)
			}
			if seq < 5 || seq >= 8 {
				if err := tDec.AddSourcePacket(seq, p); err != nil {
					t.Fatal(err)
				}
			}
		}
		const paddedStride = 80 // > 66B GF16 wire length
		flatRepBuf := make([]byte, 3*paddedStride)
		flatHdrs, err := tEnc.EmitRepairBatchFlat(3, flatRepBuf, paddedStride)
		if err != nil || len(flatHdrs) != 3 {
			t.Fatalf("EmitRepairBatchFlat: len=%d err=%v", len(flatHdrs), err)
		}
		if err := tDec.AddRepairBatchFlat(flatHdrs, flatRepBuf, paddedStride); err != nil {
			t.Fatalf("AddRepairBatchFlat: %v", err)
		}
		flatRec, err := tDec.DrainRecovered()
		if err != nil || len(flatRec) != 3 {
			t.Fatalf("DrainRecovered after AddRepairBatchFlat: len=%d err=%v", len(flatRec), err)
		}
		seen := make(map[uint64]bool, 3)
		for _, rp := range flatRec {
			if rp.Seq < 5 || rp.Seq >= 8 || seen[rp.Seq] {
				t.Fatalf("AddRepairBatchFlat unexpected or duplicate seq=%d", rp.Seq)
			}
			seen[rp.Seq] = true
			if !bytes.Equal(rp.Data, makePatternPacket(rp.Seq+300, 65)) {
				t.Fatalf("AddRepairBatchFlat recovery mismatch at seq=%d", rp.Seq)
			}
		}
	})
}

func TestAsymmetricThreadCountIndependence(t *testing.T) {
	// Workloads >= 256 KiB so C++ worker pools genuinely dispatch!
	pairs := [][2]uint32{{1, 4}, {4, 1}, {3, 2}, {1, 8}}

	// 1. Mode 1: K=512, S=1409 (721 KiB >= 256 KiB).
	const K uint32 = 512
	const S = 1409
	const lossCount uint32 = 128
	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		copy(flatSrc[int(i)*S:(int(i)+1)*S], makePatternPacket(uint64(i)+5000, S))
	}

	var refRepairs [][]byte
	for _, pair := range pairs {
		tEnc, tDec := pair[0], pair[1]
		t.Run("mode1_asymmetric", func(t *testing.T) {
			eCfg := DefaultFountainConfig().WithNumThreads(tEnc)
			dCfg := DefaultFountainConfig().WithNumThreads(tDec)

			enc, err := NewFountainEncoder(K, S, &eCfg)
			if err != nil {
				t.Fatalf("Mode1 (%d->%d) NewFountainEncoder: %v", tEnc, tDec, err)
			}
			registerClose(t, enc)
			dec, err := NewFountainDecoder(K, S, &dCfg)
			if err != nil {
				t.Fatalf("Mode1 (%d->%d) NewFountainDecoder: %v", tEnc, tDec, err)
			}
			registerClose(t, dec)

			if enc.NumThreads() != tEnc || dec.NumThreads() != tDec {
				t.Fatalf("Mode1 NumThreads mismatch: got (%d, %d), want (%d, %d)",
					enc.NumThreads(), dec.NumThreads(), tEnc, tDec)
			}
			if err := enc.EncodeBlockFlat(flatSrc); err != nil {
				t.Fatalf("Mode1 (%d->%d) EncodeBlockFlat: %v", tEnc, tDec, err)
			}
			reps, err := enc.EmitRepairBatch(0, lossCount)
			if err != nil {
				t.Fatalf("Mode1 (%d->%d) EmitRepairBatch: %v", tEnc, tDec, err)
			}
			if refRepairs == nil {
				refRepairs = reps
			} else {
				for r := uint32(0); r < lossCount; r++ {
					if !bytes.Equal(reps[r], refRepairs[r]) {
						t.Fatalf("Mode1 wire packet %d differs between 1T and %dT encoder", r, tEnc)
					}
				}
			}

			for i := uint32(0); i < K-lossCount; i++ {
				if err := dec.AddPacket(i, flatSrc[int(i)*S:(int(i)+1)*S]); err != nil {
					t.Fatalf("Mode1 (%d->%d) AddPacket(src=%d): %v", tEnc, tDec, i, err)
				}
			}
			for r := uint32(0); r < lossCount; r++ {
				pid, _ := FountainRepairPacketID(K, r)
				if err := dec.AddPacket(pid, reps[r]); err != nil {
					t.Fatalf("Mode1 (%d->%d) AddPacket(rep=%d): %v", tEnc, tDec, r, err)
				}
			}
			outFlat := make([]byte, int(K)*S)
			if err := dec.DecodeFlat(outFlat); err != nil {
				t.Fatalf("Mode1 (%d->%d) DecodeFlat: %v", tEnc, tDec, err)
			}
			if !bytes.Equal(outFlat, flatSrc) {
				t.Fatalf("Mode1 (%d->%d) reconstructed payload mismatch", tEnc, tDec)
			}
		})
	}

	// 2. Mode 2: W=256, S=4096 (1 MiB >= 256 KiB).
	const W uint32 = 256
	const S2 = 4096
	const burstStart uint64 = 100
	const burstLen uint64 = 24
	streamTruth := make([][]byte, W)
	for seq := uint64(0); seq < uint64(W); seq++ {
		streamTruth[seq] = makePatternPacket(seq+9000, S2)
	}

	var refStreamHdrs []RepairHeader
	var refStreamReps [][]byte
	for _, pair := range pairs {
		tEnc, tDec := pair[0], pair[1]
		t.Run("mode2_asymmetric", func(t *testing.T) {
			eCfg := NewStreamConfig(W, S2).WithKeySeed(0xABCD).WithNumThreads(tEnc)
			dCfg := NewStreamConfig(W, S2).WithKeySeed(0xABCD).WithNumThreads(tDec)

			enc, err := NewStreamEncoder(eCfg)
			if err != nil {
				t.Fatalf("Mode2 (%d->%d) NewStreamEncoder: %v", tEnc, tDec, err)
			}
			registerClose(t, enc)
			dec, err := NewStreamDecoder(dCfg)
			if err != nil {
				t.Fatalf("Mode2 (%d->%d) NewStreamDecoder: %v", tEnc, tDec, err)
			}
			registerClose(t, dec)

			if enc.NumThreads() != tEnc || dec.NumThreads() != tDec {
				t.Fatalf("Mode2 NumThreads mismatch: got (%d, %d), want (%d, %d)",
					enc.NumThreads(), dec.NumThreads(), tEnc, tDec)
			}

			for seq := uint64(0); seq < uint64(W); seq++ {
				if err := enc.AddSourcePacket(seq, streamTruth[seq]); err != nil {
					t.Fatalf("Mode2 (%d->%d) enc.AddSourcePacket: %v", tEnc, tDec, err)
				}
				if seq < burstStart || seq >= burstStart+burstLen {
					if err := dec.AddSourcePacket(seq, streamTruth[seq]); err != nil {
						t.Fatalf("Mode2 (%d->%d) dec.AddSourcePacket: %v", tEnc, tDec, err)
					}
				}
			}
			hdrs, reps, err := enc.EmitRepairBatch(uint32(burstLen))
			if err != nil {
				t.Fatalf("Mode2 (%d->%d) EmitRepairBatch: %v", tEnc, tDec, err)
			}
			if refStreamHdrs == nil {
				refStreamHdrs, refStreamReps = hdrs, reps
			} else {
				for r := 0; r < int(burstLen); r++ {
					if hdrs[r] != refStreamHdrs[r] || !bytes.Equal(reps[r], refStreamReps[r]) {
						t.Fatalf("Mode2 repair %d differs between 1T and %dT encoder", r, tEnc)
					}
				}
			}
			if err := dec.AddRepairBatch(hdrs, reps); err != nil {
				t.Fatalf("Mode2 (%d->%d) AddRepairBatch: %v", tEnc, tDec, err)
			}
			drained, err := dec.DrainRecovered()
			if err != nil || len(drained) != int(burstLen) {
				t.Fatalf("Mode2 (%d->%d) DrainRecovered len=%d err=%v", tEnc, tDec, len(drained), err)
			}
			seen := make(map[uint64]bool, burstLen)
			for _, pkt := range drained {
				if pkt.Seq < burstStart || pkt.Seq >= burstStart+burstLen {
					t.Fatalf("Mode2 (%d->%d) out-of-burst seq=%d", tEnc, tDec, pkt.Seq)
				}
				if seen[pkt.Seq] {
					t.Fatalf("Mode2 (%d->%d) duplicate recovered seq=%d", tEnc, tDec, pkt.Seq)
				}
				seen[pkt.Seq] = true
				if !bytes.Equal(pkt.Data, streamTruth[pkt.Seq]) {
					t.Fatalf("Mode2 (%d->%d) seq=%d mismatch", tEnc, tDec, pkt.Seq)
				}
			}
			if uint64(len(seen)) != burstLen {
				t.Fatalf("Mode2 (%d->%d) recovered %d unique seqs, want %d", tEnc, tDec, len(seen), burstLen)
			}
		})
	}
}

func TestZeroAllocHotPathMethods(t *testing.T) {
	// Skip under -race or cgocheck2 only if runtime instrumentation allocates; verify on standard builds.
	// Testing preallocated happy paths for EmitRepairTo, StreamEncoder.EmitRepairTo,
	// PopRecoveredTo, and CopySourcePacket (using unsafe.Sizeof check purely to keep import used).
	_ = unsafe.Sizeof(RepairHeader{})

	const K uint32 = 4
	const S = 32
	enc, err := NewFountainEncoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, enc)
	if err := enc.EncodeBlockFlat(make([]byte, int(K)*S)); err != nil {
		t.Fatal(err)
	}
	repDst := make([]byte, FountainMaxRepairWireBytes(S))
	allocsFnt := testing.AllocsPerRun(50, func() {
		n, err := enc.EmitRepairTo(0, repDst)
		if err != nil || n != S {
			t.Fatalf("EmitRepairTo: n=%d err=%v", n, err)
		}
	})
	if allocsFnt != 0 {
		t.Fatalf("FountainEncoder.EmitRepairTo allocated %.1f times/run, want 0", allocsFnt)
	}

	// Astra R2 P2-1: Measure small-batch EmitRepairBatchTo & EmitRepairSetTo (<= 64) with writtenLens!
	batchStride := FountainMaxRepairWireBytes(S)
	batchDst := make([]byte, 8*batchStride)
	batchLens := make([]int, 8)
	allocsBatch := testing.AllocsPerRun(50, func() {
		if err := enc.EmitRepairBatchTo(0, 8, batchDst, batchStride, batchLens); err != nil {
			t.Fatalf("EmitRepairBatchTo: %v", err)
		}
	})
	if allocsBatch != 0 {
		t.Fatalf("FountainEncoder.EmitRepairBatchTo(count=8) allocated %.1f times/run, want 0", allocsBatch)
	}

	setIDs := []uint32{0, 2, 7, 15}
	setLens := make([]int, len(setIDs))
	allocsSet := testing.AllocsPerRun(50, func() {
		if err := enc.EmitRepairSetTo(setIDs, batchDst, batchStride, setLens); err != nil {
			t.Fatalf("EmitRepairSetTo: %v", err)
		}
	})
	if allocsSet != 0 {
		t.Fatalf("FountainEncoder.EmitRepairSetTo(count=4) allocated %.1f times/run, want 0", allocsSet)
	}

	sCfg := NewStreamConfig(128, S)
	sEnc, err := NewStreamEncoder(sCfg)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, sEnc)
	sDec, err := NewStreamDecoder(sCfg)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, sDec)
	// Seed 64 dropped packets (0..63) + 1 surviving packet (64) and 64 repairs so
	// sDec has 64 LIVE pending recovered packets for non-empty PopRecoveredTo measurement!
	const liveRecCount = 64
	for seq := uint64(0); seq <= liveRecCount; seq++ {
		p := makePatternPacket(seq+1, S)
		if err := sEnc.AddSourcePacket(seq, p); err != nil {
			t.Fatal(err)
		}
		if seq == liveRecCount {
			if err := sDec.AddSourcePacket(seq, p); err != nil {
				t.Fatal(err)
			}
		}
	}
	sRepDst := make([]byte, sEnc.RepairWireBytes())
	for r := 0; r < liveRecCount; r++ {
		hdr, n, err := sEnc.EmitRepairTo(sRepDst)
		if err != nil || n != len(sRepDst) {
			t.Fatalf("seed EmitRepairTo: n=%d err=%v", n, err)
		}
		if err := sDec.AddRepairPacket(hdr, sRepDst[:n]); err != nil {
			t.Fatalf("seed AddRepairPacket: %v", err)
		}
	}
	if got := sDec.PendingRecoveredCount(); got != liveRecCount {
		t.Fatalf("seeded PendingRecoveredCount = %d, want %d", got, liveRecCount)
	}

	allocsSE := testing.AllocsPerRun(50, func() {
		_, n, err := sEnc.EmitRepairTo(sRepDst)
		if err != nil || n != len(sRepDst) {
			t.Fatalf("StreamEncoder.EmitRepairTo: n=%d err=%v", n, err)
		}
	})
	if allocsSE != 0 {
		t.Fatalf("StreamEncoder.EmitRepairTo allocated %.1f times/run, want 0", allocsSE)
	}

	copyDst := make([]byte, S)
	allocsCopy := testing.AllocsPerRun(50, func() {
		if err := sDec.CopySourcePacket(liveRecCount, copyDst); err != nil {
			t.Fatalf("CopySourcePacket: %v", err)
		}
	})
	if allocsCopy != 0 {
		t.Fatalf("StreamDecoder.CopySourcePacket allocated %.1f times/run, want 0", allocsCopy)
	}

	// Non-empty PopRecoveredTo measurement (50 runs + 1 warmup = 51 live pops <= 64 pending).
	allocsPopLive := testing.AllocsPerRun(50, func() {
		_, ok, err := sDec.PopRecoveredTo(copyDst)
		if err != nil || !ok {
			t.Fatalf("PopRecoveredTo(live): ok=%v err=%v", ok, err)
		}
	})
	if allocsPopLive != 0 {
		t.Fatalf("StreamDecoder.PopRecoveredTo(live) allocated %.1f times/run, want 0", allocsPopLive)
	}
	// Drain remaining entries, then verify empty-FIFO PopRecoveredTo is also 0-alloc.
	for {
		_, ok, err := sDec.PopRecoveredTo(copyDst)
		if err != nil {
			t.Fatalf("drain PopRecoveredTo: %v", err)
		}
		if !ok {
			break
		}
	}
	allocsPopEmpty := testing.AllocsPerRun(50, func() {
		_, ok, err := sDec.PopRecoveredTo(copyDst)
		if err != nil || ok {
			t.Fatalf("PopRecoveredTo(empty): ok=%v err=%v", ok, err)
		}
	})
	if allocsPopEmpty != 0 {
		t.Fatalf("StreamDecoder.PopRecoveredTo(empty) allocated %.1f times/run, want 0", allocsPopEmpty)
	}
}

func TestClosedHandlePrecedenceCopiedHandleRaceAndFinalizer(t *testing.T) {
	// Invalid creation arguments.
	if _, err := NewFountainEncoder(0, 64, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewFountainEncoder(K=0) err = %v", err)
	}
	if _, err := NewFountainEncoder(FountainMaxK+1, 64, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewFountainEncoder(K>MaxK) err = %v", err)
	}
	if _, err := NewFountainEncoder(4, 0, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("NewFountainEncoder(S=0) err = %v", err)
	}
	if _, err := NewFountainEncoder(4, -5, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("NewFountainEncoder(S<0) err = %v", err)
	}
	tooManyThreads := DefaultFountainConfig().WithNumThreads(MaxThreads + 1)
	if _, err := NewFountainEncoder(4, 64, &tooManyThreads); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewFountainEncoder(threads>128) err = %v", err)
	}
	if _, err := NewStreamEncoder(NewStreamConfig(8, 64)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewStreamEncoder(W=8) err = %v", err)
	}
	if _, err := NewStreamEncoder(NewStreamConfig(16, -1)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("NewStreamEncoder(S<0) err = %v", err)
	}

	// Nil and zero-value handles: Close is safe no-op; methods return ErrClosed.
	var nilFE *FountainEncoder
	var zeroFE FountainEncoder
	var nilFD *FountainDecoder
	var zeroFD FountainDecoder
	var nilSE *StreamEncoder
	var zeroSE StreamEncoder
	var nilSD *StreamDecoder
	var zeroSD StreamDecoder
	for _, c := range []interface{ Close() error }{nilFE, &zeroFE, nilFD, &zeroFD, nilSE, &zeroSE, nilSD, &zeroSD} {
		if err := c.Close(); err != nil {
			t.Fatalf("nil/zero Close failed: %v", err)
		}
	}

	// Astra P1-1: ALL 14 affected methods MUST return ErrClosed on a closed handle
	// EVEN when invalid arguments are passed!
	t.Run("closed_handle_precedence_over_invalid_args", func(t *testing.T) {
		fe, err := NewFountainEncoder(4, 17, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := fe.Close(); err != nil {
			t.Fatal(err)
		}
		if err := fe.Reset(0, -1, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fe.Reset(invalid) = %v, want ErrClosed", err)
		}
		if err := fe.EmitRepairBatchTo(0, 1, nil, -1, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fe.EmitRepairBatchTo(invalid) = %v, want ErrClosed", err)
		}
		if err := fe.EmitRepairSetTo([]uint32{0}, nil, -1, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fe.EmitRepairSetTo(invalid) = %v, want ErrClosed", err)
		}
		if _, err := fe.EmitRepairSet([]uint32{0}); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fe.EmitRepairSet = %v, want ErrClosed", err)
		}

		fd, err := NewFountainDecoder(4, 17, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := fd.Close(); err != nil {
			t.Fatal(err)
		}
		if err := fd.Reset(0, -1, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fd.Reset(invalid) = %v, want ErrClosed", err)
		}
		if err := fd.DecodeBlockFlat([]uint32{0}, nil, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fd.DecodeBlockFlat(invalid) = %v, want ErrClosed", err)
		}
		if err := fd.DecodeBlockContiguous([]uint32{0}, nil, -1, []int{-5}, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fd.DecodeBlockContiguous(invalid) = %v, want ErrClosed", err)
		}
		if _, err := fd.DecodeBlock([]uint32{0}, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed fd.DecodeBlock(invalid) = %v, want ErrClosed", err)
		}

		sCfg := NewStreamConfig(32, 32)
		badCfg := NewStreamConfig(32, -1)
		se, err := NewStreamEncoder(sCfg)
		if err != nil {
			t.Fatal(err)
		}
		if err := se.Close(); err != nil {
			t.Fatal(err)
		}
		if err := se.Reset(&badCfg); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed se.Reset(invalid) = %v, want ErrClosed", err)
		}
		if _, err := se.EmitRepairBatchFlat(1, nil, -1); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed se.EmitRepairBatchFlat(invalid) = %v, want ErrClosed", err)
		}
		if _, _, err := se.EmitRepairBatch(1); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed se.EmitRepairBatch = %v, want ErrClosed", err)
		}

		sd, err := NewStreamDecoder(sCfg)
		if err != nil {
			t.Fatal(err)
		}
		if err := sd.Close(); err != nil {
			t.Fatal(err)
		}
		if err := sd.Reset(&badCfg); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed sd.Reset(invalid) = %v, want ErrClosed", err)
		}
		if err := sd.AddRepairBatchFlat([]RepairHeader{{}}, nil, -1); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed sd.AddRepairBatchFlat(invalid) = %v, want ErrClosed", err)
		}
		if err := sd.AddRepairBatch([]RepairHeader{{}}, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed sd.AddRepairBatch(invalid) = %v, want ErrClosed", err)
		}
		if err := sd.SetVerifyWireConsistency(true); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed sd.SetVerifyWireConsistency = %v, want ErrClosed", err)
		}
		if got, err := sd.VerifyWireConsistency(); got || !errors.Is(err, ErrClosed) {
			t.Fatalf("closed sd.VerifyWireConsistency = (%v, %v), want (false, ErrClosed)", got, err)
		}
	})

	// Adversarial Mode 1 checks + copied-handle close via copy.
	t.Run("fountain_adversarial_and_copy_close", func(t *testing.T) {
		fe, err := NewFountainEncoder(4, 17, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, fe)
		if _, err := fe.EmitRepair(0); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("unfinalized EmitRepair err = %v, want ErrInvalidArgument", err)
		}
		if err := fe.AddSourcePacket(0, nil); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("AddSourcePacket(nil) err = %v, want ErrInvalidSize", err)
		}
		if err := fe.EncodeBlockFlat(make([]byte, 4*17)); err != nil {
			t.Fatal(err)
		}
		if _, err := fe.EmitRepairBatch(0, math.MaxUint32); !errors.Is(err, ErrCapacityExceeded) {
			t.Fatalf("EmitRepairBatch(MaxUint32) err = %v, want ErrCapacityExceeded", err)
		}
		if _, err := fe.EmitRepairSet([]uint32{FountainMaxRepairCount(4)}); !errors.Is(err, ErrCapacityExceeded) {
			t.Fatalf("EmitRepairSet(out-of-range) err = %v, want ErrCapacityExceeded", err)
		}
		if _, err := fe.EmitRepairTo(0, make([]byte, 16)); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("EmitRepairTo(short) err = %v, want ErrInvalidSize", err)
		}
		if reps, err := fe.EmitRepairBatch(0, 0); err != nil || len(reps) != 0 {
			t.Fatalf("EmitRepairBatch(count=0) = (%v, %v)", reps, err)
		}

		feCopy := *fe
		if err := feCopy.Close(); err != nil {
			t.Fatalf("feCopy.Close: %v", err)
		}
		if _, err := fe.EmitRepair(0); !errors.Is(err, ErrClosed) {
			t.Fatalf("fe.EmitRepair after feCopy.Close err = %v, want ErrClosed", err)
		}
		if err := fe.Close(); err != nil {
			t.Fatalf("fe.Close after feCopy.Close: %v", err)
		}
		if fe.SourceCount() != 0 || fe.BaseTier() != TierInvalid || feCopy.SourceCount() != 0 {
			t.Fatal("closed encoder accessors did not return zero/TierInvalid")
		}
	})

	// Astra P2-10: Copied-handle concurrent close stress collecting ALL worker errors!
	t.Run("copied_handle_concurrent_close_stress", func(t *testing.T) {
		fd, err := NewFountainDecoder(4, 17, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, fd)
		pkt := makePatternPacket(1, 17)
		if err := fd.AddPacket(0, pkt); err != nil {
			t.Fatal(err)
		}
		if err := fd.AddPacket(0, pkt); !errors.Is(err, ErrDuplicatePacket) {
			t.Fatalf("duplicate AddPacket err = %v, want ErrDuplicatePacket", err)
		}
		fdCopy := *fd

		sCfg := NewStreamConfig(32, 32)
		se, err := NewStreamEncoder(sCfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, se)
		seCopy := *se

		sd, err := NewStreamDecoder(sCfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, sd)
		sdCopy := *sd

		errCh := make(chan error, 64)
		var wg sync.WaitGroup
		for g := 0; g < 8; g++ {
			wg.Add(3)
			go func(id int) {
				defer wg.Done()
				h := fd
				if id%2 == 1 {
					h = &fdCopy
				}
				for iter := 0; iter < 30; iter++ {
					_ = h.CanDecode()
					if iter == 15 {
						if err := h.Close(); err != nil {
							errCh <- err
							return
						}
						if err := h.AddPacket(uint32(id%4), pkt); !errors.Is(err, ErrClosed) {
							errCh <- errors.New("expected ErrClosed after fd.Close")
							return
						}
					} else if iter < 15 {
						_ = h.AddPacket(uint32(id%4), pkt)
					}
				}
			}(g)
			go func(id int) {
				defer wg.Done()
				h := se
				if id%2 == 1 {
					h = &seCopy
				}
				_ = h.WindowSize()
				if err := h.Close(); err != nil {
					errCh <- err
					return
				}
				if _, _, err := h.EmitRepair(); !errors.Is(err, ErrClosed) {
					errCh <- errors.New("expected ErrClosed after se.Close")
				}
			}(g)
			go func(id int) {
				defer wg.Done()
				h := sd
				if id%2 == 1 {
					h = &sdCopy
				}
				_ = h.PendingRecoveredCount()
				if err := h.Close(); err != nil {
					errCh <- err
					return
				}
				if _, _, err := h.PopRecovered(); !errors.Is(err, ErrClosed) {
					errCh <- errors.New("expected ErrClosed after sd.Close")
				}
			}(g)
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent copied-handle stress error: %v", err)
		}
		// Verify closed state observed through BOTH original and copied handles.
		if _, err := fd.Decode(); !errors.Is(err, ErrClosed) {
			t.Fatalf("fd.Decode post-close = %v", err)
		}
		if _, err := fdCopy.Decode(); !errors.Is(err, ErrClosed) {
			t.Fatalf("fdCopy.Decode post-close = %v", err)
		}
		if _, _, err := se.EmitRepair(); !errors.Is(err, ErrClosed) {
			t.Fatalf("se.EmitRepair post-close = %v", err)
		}
		if _, _, err := seCopy.EmitRepair(); !errors.Is(err, ErrClosed) {
			t.Fatalf("seCopy.EmitRepair post-close = %v", err)
		}
		if _, err := sd.DrainRecovered(); !errors.Is(err, ErrClosed) {
			t.Fatalf("sd.DrainRecovered post-close = %v", err)
		}
		if _, err := sdCopy.DrainRecovered(); !errors.Is(err, ErrClosed) {
			t.Fatalf("sdCopy.DrainRecovered post-close = %v", err)
		}
	})

	// Astra R2 P2-4 & Pass-2 P1-GO4: Observable finalizer destruction recording
	// (kind, handleID, destroyStatus) runs when built with -tags serval_test_hooks;
	// surviving outer copy GC safety is verified in all builds.
	t.Run("observable_finalizer_and_surviving_copy", func(t *testing.T) {
		var evMu sync.Mutex
		eventsByID := make(map[uint64][]finalizeEvent)
		if finalizerInstrumentationEnabled {
			hook := func(ev finalizeEvent) {
				evMu.Lock()
				eventsByID[ev.id] = append(eventsByID[ev.id], ev)
				evMu.Unlock()
			}
			setTestOnFinalize(&hook)
			defer setTestOnFinalize(nil)
		}

		expected := make(map[uint64]string, 4)
		var survivingID uint64
		var survivingCopy FountainEncoder
		func() {
			e, err := NewFountainEncoder(4, 16, nil)
			if err != nil {
				t.Fatalf("finalizer NewFountainEncoder: %v", err)
			}
			expected[e.state.id] = "FountainEncoder"

			d, err := NewFountainDecoder(4, 16, nil)
			if err != nil {
				t.Fatalf("finalizer NewFountainDecoder: %v", err)
			}
			expected[d.state.id] = "FountainDecoder"

			se, err := NewStreamEncoder(NewStreamConfig(16, 16))
			if err != nil {
				t.Fatalf("finalizer NewStreamEncoder: %v", err)
			}
			expected[se.state.id] = "StreamEncoder"

			sd, err := NewStreamDecoder(NewStreamConfig(16, 16))
			if err != nil {
				t.Fatalf("finalizer NewStreamDecoder: %v", err)
			}
			expected[sd.state.id] = "StreamDecoder"

			liveOrig, err := NewFountainEncoder(4, 16, nil)
			if err != nil {
				t.Fatalf("surviving NewFountainEncoder: %v", err)
			}
			if err := liveOrig.EncodeBlockFlat(make([]byte, 4*16)); err != nil {
				t.Fatalf("surviving EncodeBlockFlat: %v", err)
			}
			survivingID = liveOrig.state.id
			survivingCopy = *liveOrig
		}()
		registerClose(t, &survivingCopy)

		if finalizerInstrumentationEnabled {
			allExpectedObserved := func() bool {
				evMu.Lock()
				defer evMu.Unlock()
				for id := range expected {
					if len(eventsByID[id]) == 0 {
						return false
					}
				}
				return true
			}

			deadline := time.Now().Add(3 * time.Second)
			for !allExpectedObserved() && time.Now().Before(deadline) {
				runtime.GC()
				time.Sleep(10 * time.Millisecond)
			}

			evMu.Lock()
			for id, wantKind := range expected {
				evs := eventsByID[id]
				if len(evs) != 1 {
					evMu.Unlock()
					t.Fatalf("handle %s (id=%d) finalized %d times, want exactly 1", wantKind, id, len(evs))
				}
				if evs[0].kind != wantKind || evs[0].status != StatusOk {
					evMu.Unlock()
					t.Fatalf("handle id=%d finalize event = %+v, want kind=%s status=Ok", id, evs[0], wantKind)
				}
			}
			if len(eventsByID[survivingID]) != 0 {
				evMu.Unlock()
				t.Fatalf("surviving handle (id=%d) was unexpectedly finalized: %+v", survivingID, eventsByID[survivingID])
			}
			evMu.Unlock()
		} else {
			runtime.GC()
			runtime.GC()
		}

		// Surviving outer copy MUST still be alive and usable after liveOrig was collected!
		rep, err := survivingCopy.EmitRepair(0)
		if err != nil || len(rep) != 16 {
			t.Fatalf("survivingCopy unusable after original GC: len=%d err=%v", len(rep), err)
		}
	})
}

func TestLayoutBridgeCoveragePerOperation(t *testing.T) {
	// Astra R3 P2-3 & a63-6 P2-7: Every struct-bearing (layout-dependent) C entry
	// point on live handles is routed through a counted cBridge* when built with
	// -tags serval_test_hooks, and compiles to a zero-contention no-op in
	// production builds.
	expect := func(t *testing.T, name string, want int64, op func() error) {
		t.Helper()
		before := layoutBridgeCallsForTest()
		if err := op(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !layoutBridgeInstrumentationEnabled {
			want = 0
		}
		if got := layoutBridgeCallsForTest() - before; got != want {
			t.Fatalf("%s: layout bridge delta = %d, want %d (hooksEnabled=%v)",
				name, got, want, layoutBridgeInstrumentationEnabled)
		}
	}

	const K uint32 = 4
	const S = 32
	var fe *FountainEncoder
	var fd *FountainDecoder
	expect(t, "NewFountainEncoder", 1, func() (err error) { fe, err = NewFountainEncoder(K, S, nil); return })
	registerClose(t, fe)
	expect(t, "FountainEncoder.Reset", 1, func() error { return fe.Reset(K, S, nil) })
	expect(t, "FountainEncoder.EncodeBlockFlat", 0, func() error { return fe.EncodeBlockFlat(make([]byte, int(K)*S)) })
	expect(t, "NewFountainDecoder", 1, func() (err error) { fd, err = NewFountainDecoder(K, S, nil); return })
	registerClose(t, fd)
	expect(t, "FountainDecoder.Reset", 1, func() error { return fd.Reset(K, S, nil) })
	expect(t, "FountainDecoder.LastStats", 1, func() error { _, err := fd.LastStats(); return err })

	cfg := NewStreamConfig(16, S)
	var se *StreamEncoder
	var sd *StreamDecoder
	expect(t, "NewStreamEncoder", 1, func() (err error) { se, err = NewStreamEncoder(cfg); return })
	registerClose(t, se)
	expect(t, "StreamEncoder.Reset", 1, func() error { return se.Reset(nil) })
	expect(t, "NewStreamDecoder", 1, func() (err error) { sd, err = NewStreamDecoder(cfg); return })
	registerClose(t, sd)
	expect(t, "StreamDecoder.Reset", 1, func() error { return sd.Reset(nil) })

	for seq := uint64(0); seq < 4; seq++ {
		p := makePatternPacket(seq+40, S)
		expect(t, "StreamEncoder.AddSourcePacket", 0, func() error { return se.AddSourcePacket(seq, p) })
		if seq != 1 {
			expect(t, "StreamDecoder.AddSourcePacket", 0, func() error { return sd.AddSourcePacket(seq, p) })
		}
	}
	wire := se.RepairWireBytes()
	dst := make([]byte, wire)
	var hdr RepairHeader
	expect(t, "StreamEncoder.EmitRepairTo", 1, func() (err error) { hdr, _, err = se.EmitRepairTo(dst); return })
	expect(t, "StreamDecoder.AddRepairPacket", 1, func() error { return sd.AddRepairPacket(hdr, dst) })
	var rep []byte
	expect(t, "StreamEncoder.EmitRepair", 1, func() (err error) { hdr, rep, err = se.EmitRepair(); return })
	_ = rep

	flat := make([]byte, 2*wire)
	var hdrs []RepairHeader
	expect(t, "StreamEncoder.EmitRepairBatchFlat", 1, func() (err error) { hdrs, err = se.EmitRepairBatchFlat(2, flat, wire); return })
	expect(t, "StreamDecoder.AddRepairBatchFlat", 1, func() error { return sd.AddRepairBatchFlat(hdrs, flat, wire) })
	var pkts [][]byte
	expect(t, "StreamEncoder.EmitRepairBatch", 1, func() (err error) { hdrs, pkts, err = se.EmitRepairBatch(2); return })
	expect(t, "StreamDecoder.AddRepairBatch", 1, func() error { return sd.AddRepairBatch(hdrs, pkts) })
	expect(t, "StreamDecoder.Stats", 1, func() error { _, err := sd.Stats(); return err })
	expect(t, "StreamDecoder.DrainRecovered", 0, func() error { _, err := sd.DrainRecovered(); return err })
	expect(t, "StreamDecoder.SetVerifyWireConsistency", 0, func() error {
		return sd.SetVerifyWireConsistency(true)
	})
	expect(t, "StreamDecoder.VerifyWireConsistency", 0, func() error {
		got, err := sd.VerifyWireConsistency()
		if err != nil {
			return err
		}
		if !got {
			return errors.New("expected verify_wire_consistency == true")
		}
		return nil
	})
	expect(t, "StreamDecoder.SetVerifyWireConsistency(false)", 0, func() error {
		return sd.SetVerifyWireConsistency(false)
	})

	// Wave C-2.5 struct-bearing & layout-free bridge coverage.
	var pool *ThreadPool
	expect(t, "NewThreadPool", 0, func() (err error) { pool, err = NewThreadPool(2); return })
	registerClose(t, pool)
	var fePol *FountainEncoder
	expect(t, "NewFountainEncoderWithPolicy", 1, func() (err error) {
		fePol, err = NewFountainEncoderWithPolicy(K, S, nil, FountainCacheMinimal)
		return
	})
	registerClose(t, fePol)
	expect(t, "FountainEncoder.ResetWithPolicy", 1, func() error {
		return fePol.ResetWithPolicy(K, S, nil, FountainCacheNoDFS)
	})
	expect(t, "FountainEncoder.CachePolicy", 0, func() error { _, err := fePol.CachePolicy(); return err })
	var fePool *FountainEncoder
	expect(t, "NewFountainEncoderWithPool", 1, func() (err error) {
		fePool, err = NewFountainEncoderWithPool(K, S, nil, FountainCacheFull, pool)
		return
	})
	registerClose(t, fePool)
	expect(t, "fePool.EncodeBlockFlat", 0, func() error { return fePool.EncodeBlockFlat(make([]byte, int(K)*S)) })
	expect(t, "fePool.EmitRepairConstTo", 0, func() error {
		_, err := fePool.EmitRepairConstTo(0, make([]byte, S), nil)
		return err
	})
	var fdPool *FountainDecoder
	expect(t, "NewFountainDecoderWithPool", 1, func() (err error) {
		fdPool, err = NewFountainDecoderWithPool(K, S, nil, pool)
		return
	})
	registerClose(t, fdPool)
	var sePool *StreamEncoder
	expect(t, "NewStreamEncoderWithPool", 1, func() (err error) {
		sePool, err = NewStreamEncoderWithPool(cfg, pool)
		return
	})
	registerClose(t, sePool)
	var sdPool *StreamDecoder
	expect(t, "NewStreamDecoderWithPool", 1, func() (err error) {
		sdPool, err = NewStreamDecoderWithPool(cfg, pool)
		return
	})
	registerClose(t, sdPool)
	expect(t, "FountainDecodeBlockScratchBytes", 1, func() error {
		if FountainDecodeBlockScratchBytes(K, S, K, nil, 1) == 0 {
			return errors.New("unexpected 0 scratch bytes")
		}
		return nil
	})
	expect(t, "FountainDecodeBlockContiguous", 1, func() error {
		ids := []uint32{0, 1, 2, 3}
		in := make([]byte, int(K)*S)
		out := make([]byte, int(K)*S)
		_, err := FountainDecodeBlockContiguous(K, S, nil, ids, in, S, nil, out, S, pool, nil)
		return err
	})
	// Wave D struct-bearing & layout-free bridge coverage.
	expect(t, "FountainEncoder.IncrementalEpochRebase", 0, func() error {
		_ = fePool.IncrementalEpochRebase()
		return nil
	})
	var rrIdx *FountainRandomRepairIndex
	expect(t, "NewFountainRandomRepairIndex", 0, func() (err error) {
		rrIdx, err = NewFountainRandomRepairIndex(fePool, RandomRepairIndexModeBalanced, pool, nil)
		return
	})
	expect(t, "FountainRandomRepairIndex.EmitRepairTo", 0, func() error {
		_, err := rrIdx.EmitRepairTo(0, make([]byte, S), pool, nil)
		return err
	})
	expect(t, "FountainRandomRepairIndex.Close", 0, func() error { return rrIdx.Close() })
	expect(t, "FountainDecoderVerifyExtraScratchBytes", 1, func() error {
		if FountainDecoderVerifyExtraScratchBytes(K, S, nil, 1) == 0 {
			return errors.New("unexpected 0 verify extra scratch bytes")
		}
		return nil
	})
	var dp *FountainDecodePlan
	expect(t, "NewFountainDecodePlan", 1, func() (err error) {
		dp, err = NewFountainDecodePlan(K, []uint32{0, 1, 2, 3}, nil, pool, nil)
		return
	})
	registerClose(t, dp)
	expect(t, "FountainDecodePlan.DecodeStripeContiguous", 1, func() error {
		in := make([]byte, int(K)*S)
		out := make([]byte, int(K)*S)
		_, err := dp.DecodeStripeContiguous(S, in, S, nil, out, S, pool, nil)
		return err
	})
	expect(t, "FountainDecodePlan.DecodeStripe", 1, func() error {
		inRows := [][]byte{make([]byte, S), make([]byte, S), make([]byte, S), make([]byte, S)}
		outRows := [][]byte{nil, nil, nil, nil}
		_, err := dp.DecodeStripe(S, inRows, outRows, pool, nil)
		return err
	})
	fhValid := FountainPacketHeader{BlockID: 1, PacketID: 0, K: K, PayloadBytes: S}
	expect(t, "FountainHeaderValidateNative", 1, func() error {
		if !FountainHeaderValidateNative(fhValid) {
			return errors.New("expected valid header")
		}
		return nil
	})
	expect(t, "FountainPacketHeader.MarshalCompact", 1, func() error {
		_, err := fhValid.MarshalCompact()
		return err
	})
	expect(t, "RepairHeader.MarshalCompact", 1, func() error {
		_, err := hdr.MarshalCompact()
		return err
	})
	expect(t, "MarshalStreamShortRepair", 1, func() error {
		_, err := MarshalStreamShortRepair(hdr)
		return err
	})
	expect(t, "MarshalStreamRelativeRepair", 1, func() error {
		_, err := MarshalStreamRelativeRepair(hdr)
		return err
	})
}

func TestScratchReuseSteadyStateRetentionAndScrub(t *testing.T) {
	// Wave B-3C: convenience / scatter batches reuse mutex-protected handle-owned
	// scratch (0 Go heap allocations in steady state), stay bit-exact when the
	// reused buffers hold stale bytes, honor the retention cap, and zero + release
	// retained scratch on Close.
	const K uint32 = 64
	const S = 257 // odd: max repair wire = 260, so padded rows leave stale slack
	src := make([][]byte, K)
	for i := range src {
		src[i] = makePatternPacket(uint64(i)+3000, S)
	}
	flatSrc := make([]byte, int(K)*S)
	for i, p := range src {
		copy(flatSrc[i*S:], p)
	}
	maxWire := FountainMaxRepairWireBytes(S)

	t.Run("fountain_encoder_stage_and_lens", func(t *testing.T) {
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		ref, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, ref)

		// Encode unrelated data first so the reused stage holds stale bytes.
		other := make([][]byte, K)
		for i := range other {
			other[i] = makePatternPacket(uint64(i)+9000, S)
		}
		if err := enc.EncodeBlock(other); err != nil {
			t.Fatal(err)
		}
		if err := enc.EncodeBlock(src); err != nil {
			t.Fatal(err)
		}
		if err := ref.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}
		got, err := enc.EmitRepairBatch(0, 100)
		if err != nil {
			t.Fatal(err)
		}
		want, err := ref.EmitRepairBatch(0, 100)
		if err != nil {
			t.Fatal(err)
		}
		for r := range want {
			if !bytes.Equal(got[r], want[r]) {
				t.Fatalf("reused-stage EncodeBlock repair %d mismatch", r)
			}
		}

		if a := testing.AllocsPerRun(20, func() {
			if err := enc.EncodeBlock(src); err != nil {
				t.Fatal(err)
			}
		}); a != 0 {
			t.Fatalf("EncodeBlock steady state allocated %.1f times/run, want 0", a)
		}

		const count = 100 // > 64 exercises the reusable lens table
		dst := make([]byte, count*maxWire)
		lens := make([]int, count)
		if a := testing.AllocsPerRun(20, func() {
			if err := enc.EmitRepairBatchTo(0, count, dst, maxWire, lens); err != nil {
				t.Fatal(err)
			}
		}); a != 0 {
			t.Fatalf("EmitRepairBatchTo(100) allocated %.1f times/run, want 0", a)
		}
		for r := 0; r < count; r++ {
			if lens[r] != len(want[r]) || !bytes.Equal(dst[r*maxWire:r*maxWire+lens[r]], want[r]) {
				t.Fatalf("EmitRepairBatchTo(100)[%d] mismatch", r)
			}
		}
		ids := make([]uint32, count)
		for i := range ids {
			ids[i] = uint32(count - 1 - i) // reversed order
		}
		if a := testing.AllocsPerRun(20, func() {
			if err := enc.EmitRepairSetTo(ids, dst, maxWire, lens); err != nil {
				t.Fatal(err)
			}
		}); a != 0 {
			t.Fatalf("EmitRepairSetTo(100) allocated %.1f times/run, want 0", a)
		}
		for i, id := range ids {
			if lens[i] != len(want[id]) || !bytes.Equal(dst[i*maxWire:i*maxWire+lens[i]], want[id]) {
				t.Fatalf("EmitRepairSetTo(100)[%d] mismatch", i)
			}
		}
		// Owned-result batches allocate only what they return (payload slab + slice table).
		if a := testing.AllocsPerRun(20, func() {
			if _, err := enc.EmitRepairBatch(0, count); err != nil {
				t.Fatal(err)
			}
		}); a != 2 {
			t.Fatalf("EmitRepairBatch(100) allocated %.1f times/run, want 2 (returned slab + slices)", a)
		}

		// Close zeroes and releases retained scratch.
		st := enc.state
		st.mu.Lock()
		stage := st.stage[:cap(st.stage)]
		lensBuf := st.lens[:cap(st.lens)]
		st.mu.Unlock()
		if len(stage) < int(K)*S || len(lensBuf) < count {
			t.Fatalf("expected retained scratch: stage=%d lens=%d", len(stage), len(lensBuf))
		}
		if err := enc.Close(); err != nil {
			t.Fatal(err)
		}
		if st.stage != nil || st.lens != nil {
			t.Fatal("Close did not release encoder scratch")
		}
		for i, b := range stage {
			if b != 0 {
				t.Fatalf("Close left stale staged payload byte at %d", i)
			}
		}
		for i, l := range lensBuf {
			if l != 0 {
				t.Fatalf("Close left stale length at %d", i)
			}
		}
	})

	t.Run("fountain_encoder_retention_cap", func(t *testing.T) {
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		setScratchRetainLimitForTest(int64(K)*S - 1)
		defer setScratchRetainLimitForTest(MaxRetainedScratchBytes)
		if err := enc.EncodeBlock(src); err != nil {
			t.Fatal(err)
		}
		if enc.state.stage != nil {
			t.Fatalf("stage above retention cap was retained (cap=%d)", cap(enc.state.stage))
		}
		setScratchRetainLimitForTest(int64(K) * S)
		if err := enc.EncodeBlock(src); err != nil {
			t.Fatal(err)
		}
		if cap(enc.state.stage) < int(K)*S {
			t.Fatalf("stage at retention cap not retained (cap=%d)", cap(enc.state.stage))
		}
	})

	t.Run("fountain_decoder_stale_stage_and_lens", func(t *testing.T) {
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		if err := enc.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}
		reps, err := enc.EmitRepairBatch(0, K)
		if err != nil {
			t.Fatal(err)
		}
		dec, err := NewFountainDecoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, dec)

		// Call 1: every source padded to max wire with 0xFF slack (fills stage with stale 0xFF).
		ids1 := make([]uint32, K)
		pkts1 := make([][]byte, K)
		for i := uint32(0); i < K; i++ {
			ids1[i] = i
			p := bytes.Repeat([]byte{0xFF}, maxWire)
			copy(p, src[i])
			pkts1[i] = p
		}
		out := make([]byte, int(K)*S)
		if err := dec.DecodeBlockFlat(ids1, pkts1, out); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(out, flatSrc) {
			t.Fatal("padded-row DecodeBlockFlat mismatch")
		}

		// Call 2: exact-S sources + repairs for lost rows over the stale stage.
		var ids2 []uint32
		var pkts2 [][]byte
		for i := uint32(0); i < K; i++ {
			if i%3 == 0 {
				continue
			}
			ids2 = append(ids2, i)
			pkts2 = append(pkts2, src[i])
		}
		for r := uint32(0); uint32(len(ids2)) < K; r++ {
			pid, ok := FountainRepairPacketID(K, r)
			if !ok {
				t.Fatal("FountainRepairPacketID failed")
			}
			ids2 = append(ids2, pid)
			pkts2 = append(pkts2, reps[r])
		}
		clear(out)
		if err := dec.DecodeBlockFlat(ids2, pkts2, out); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(out, flatSrc) {
			t.Fatal("stale-stage DecodeBlockFlat mismatch")
		}
		rows, err := dec.DecodeBlock(ids2, pkts2)
		if err != nil {
			t.Fatal(err)
		}
		for i := range rows {
			if !bytes.Equal(rows[i], src[i]) {
				t.Fatalf("stale-stage DecodeBlock row %d mismatch", i)
			}
		}
		if a := testing.AllocsPerRun(20, func() {
			if err := dec.DecodeBlockFlat(ids2, pkts2, out); err != nil {
				t.Fatal(err)
			}
		}); a != 0 {
			t.Fatalf("DecodeBlockFlat steady state allocated %.1f times/run, want 0", a)
		}

		contig := make([]byte, len(pkts2)*maxWire)
		lens := make([]int, len(pkts2))
		for i, p := range pkts2 {
			copy(contig[i*maxWire:], p)
			lens[i] = len(p)
		}
		if a := testing.AllocsPerRun(20, func() {
			if err := dec.DecodeBlockContiguous(ids2, contig, maxWire, lens, out); err != nil {
				t.Fatal(err)
			}
		}); a != 0 {
			t.Fatalf("DecodeBlockContiguous(lens) steady state allocated %.1f times/run, want 0", a)
		}
		if !bytes.Equal(out, flatSrc) {
			t.Fatal("DecodeBlockContiguous(lens) mismatch")
		}

		st := dec.state
		st.mu.Lock()
		stage := st.stage[:cap(st.stage)]
		st.mu.Unlock()
		if len(stage) == 0 {
			t.Fatal("expected retained decoder stage")
		}
		if err := dec.Close(); err != nil {
			t.Fatal(err)
		}
		if st.stage != nil || st.lens != nil {
			t.Fatal("Close did not release decoder scratch")
		}
		for i, b := range stage {
			if b != 0 {
				t.Fatalf("decoder Close left stale staged byte at %d", i)
			}
		}
	})

	t.Run("stream_batch_scratch", func(t *testing.T) {
		const W = 64
		const SS = 129
		cfg := NewStreamConfig(W, SS)
		enc, err := NewStreamEncoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		dec, err := NewStreamDecoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, dec)
		truth := make([][]byte, 48)
		lost := map[uint64]bool{3: true, 10: true, 40: true}
		for seq := uint64(0); seq < 32; seq++ {
			truth[seq] = makePatternPacket(seq+600, SS)
			if err := enc.AddSourcePacket(seq, truth[seq]); err != nil {
				t.Fatal(err)
			}
			if !lost[seq] {
				if err := dec.AddSourcePacket(seq, truth[seq]); err != nil {
					t.Fatal(err)
				}
			}
		}
		// Larger first batch (4 repairs) fills the decoder stage/header scratch.
		hdrs, reps, err := enc.EmitRepairBatch(4)
		if err != nil {
			t.Fatal(err)
		}
		if err := dec.AddRepairBatch(hdrs, reps); err != nil {
			t.Fatal(err)
		}
		// Smaller second batch over stale scratch must still recover exactly.
		for seq := uint64(32); seq < 48; seq++ {
			truth[seq] = makePatternPacket(seq+600, SS)
			if err := enc.AddSourcePacket(seq, truth[seq]); err != nil {
				t.Fatal(err)
			}
			if !lost[seq] {
				if err := dec.AddSourcePacket(seq, truth[seq]); err != nil {
					t.Fatal(err)
				}
			}
		}
		hdrs2, reps2, err := enc.EmitRepairBatch(1)
		if err != nil {
			t.Fatal(err)
		}
		if err := dec.AddRepairBatch(hdrs2, reps2); err != nil {
			t.Fatal(err)
		}
		rec, err := dec.DrainRecovered()
		if err != nil {
			t.Fatal(err)
		}
		seen := map[uint64]bool{}
		for _, p := range rec {
			if !lost[p.Seq] || seen[p.Seq] || !bytes.Equal(p.Data, truth[p.Seq]) {
				t.Fatalf("stale-scratch stream recovery mismatch at seq %d", p.Seq)
			}
			seen[p.Seq] = true
		}
		if len(seen) != len(lost) {
			t.Fatalf("recovered %d of %d lost packets", len(seen), len(lost))
		}

		// Steady state over a fully known window (degree-0 re-ingestion is valid).
		const count = 80
		wire := enc.RepairWireBytes()
		flat := make([]byte, count*wire)
		var bh []RepairHeader
		if a := testing.AllocsPerRun(20, func() {
			if bh, err = enc.EmitRepairBatchFlat(count, flat, wire); err != nil {
				t.Fatal(err)
			}
		}); a != 1 {
			t.Fatalf("EmitRepairBatchFlat(80) allocated %.1f times/run, want 1 (returned headers)", a)
		}
		rows := make([][]byte, count)
		for i := range rows {
			rows[i] = flat[i*wire : (i+1)*wire]
		}
		if a := testing.AllocsPerRun(20, func() {
			if err := dec.AddRepairBatchFlat(bh, flat, wire); err != nil {
				t.Fatal(err)
			}
		}); a != 0 {
			t.Fatalf("AddRepairBatchFlat(80) allocated %.1f times/run, want 0", a)
		}
		if a := testing.AllocsPerRun(20, func() {
			if err := dec.AddRepairBatch(bh, rows); err != nil {
				t.Fatal(err)
			}
		}); a != 0 {
			t.Fatalf("AddRepairBatch(80) allocated %.1f times/run, want 0", a)
		}

		est, dst := enc.state, dec.state
		est.mu.Lock()
		eh := est.hdrs[:cap(est.hdrs)]
		est.mu.Unlock()
		dst.mu.Lock()
		dh := dst.hdrs[:cap(dst.hdrs)]
		ds := dst.stage[:cap(dst.stage)]
		dst.mu.Unlock()
		if len(eh) < count || len(dh) < count || len(ds) < count*wire {
			t.Fatalf("expected retained stream scratch: eh=%d dh=%d ds=%d", len(eh), len(dh), len(ds))
		}
		if err := enc.Close(); err != nil {
			t.Fatal(err)
		}
		if err := dec.Close(); err != nil {
			t.Fatal(err)
		}
		if est.hdrs != nil || dst.hdrs != nil || dst.stage != nil {
			t.Fatal("Close did not release stream scratch")
		}
		zeroHdr := RepairHeader{}
		for i := range eh {
			if repairHeaderFromC(eh[i]) != zeroHdr || repairHeaderFromC(dh[i]) != zeroHdr {
				t.Fatalf("Close left stale header at %d", i)
			}
		}
		for i, b := range ds {
			if b != 0 {
				t.Fatalf("stream decoder Close left stale staged byte at %d", i)
			}
		}
	})

	t.Run("concurrent_shared_scratch_race", func(t *testing.T) {
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		encCopy := *enc
		var wg sync.WaitGroup
		errCh := make(chan error, 8)
		for g := 0; g < 4; g++ {
			wg.Add(1)
			go func(g int) {
				defer wg.Done()
				h := enc
				if g%2 == 1 {
					h = &encCopy
				}
				lens := make([]int, 100)
				dst := make([]byte, 100*maxWire)
				for i := 0; i < 20; i++ {
					if err := h.EncodeBlock(src); err != nil {
						errCh <- err
						return
					}
					if err := h.EmitRepairBatchTo(0, 100, dst, maxWire, lens); err != nil {
						errCh <- err
						return
					}
				}
			}(g)
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent scratch use: %v", err)
		}
		ref, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, ref)
		if err := ref.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}
		a, _ := enc.EmitRepair(7)
		b, _ := ref.EmitRepair(7)
		if !bytes.Equal(a, b) {
			t.Fatal("encoder state corrupted after concurrent scratch use")
		}
	})
}
