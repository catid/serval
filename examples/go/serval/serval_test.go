// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

import (
	"bytes"
	"encoding"
	"errors"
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

	const W uint32 = 32
	const S = 257
	const N = 16
	src := make([][]byte, N)
	for i := 0; i < N; i++ {
		src[i] = makePatternPacket(uint64(i)+4200, S)
	}
	cfg := NewStreamConfig(W, S).WithKeySeed(0x5A17)
	enc, err := NewStreamEncoder(cfg)
	if err != nil {
		t.Fatalf("Scalar NewStreamEncoder: %v", err)
	}
	registerClose(t, enc)
	for i := 0; i < N; i++ {
		if err := enc.AddSourcePacket(uint64(i), src[i]); err != nil {
			t.Fatalf("Scalar AddSourcePacket(%d): %v", i, err)
		}
	}
	hdrs, reps, err := enc.EmitRepairBatch(6)
	if err != nil {
		t.Fatalf("Scalar EmitRepairBatch: %v", err)
	}

	// Switch to HostMaxISA() and decode Scalar-encoded repairs bit-exact.
	ClearForcedISA()
	if HasForcedISA() || ActiveISA() != HostMaxISA() {
		t.Fatalf("ClearForcedISA did not restore HostMaxISA: has=%v active=%v max=%v",
			HasForcedISA(), ActiveISA(), HostMaxISA())
	}
	dec, err := NewStreamDecoder(cfg)
	if err != nil {
		t.Fatalf("HostMaxISA NewStreamDecoder: %v", err)
	}
	registerClose(t, dec)
	for i := 0; i < N; i++ {
		if i >= 4 && i < 10 {
			continue
		}
		if err := dec.AddSourcePacket(uint64(i), src[i]); err != nil {
			t.Fatalf("AddSourcePacket(%d): %v", i, err)
		}
	}
	if err := dec.AddRepairBatch(hdrs, reps); err != nil {
		t.Fatalf("HostMaxISA AddRepairBatch of Scalar repairs failed: %v", err)
	}
	rec, err := dec.DrainRecovered()
	if err != nil || len(rec) != 6 {
		t.Fatalf("HostMaxISA DrainRecovered len=%d err=%v, want 6", len(rec), err)
	}
	for _, pkt := range rec {
		if pkt.Seq < 4 || pkt.Seq >= 10 || !bytes.Equal(pkt.Data, src[pkt.Seq]) {
			t.Fatalf("cross-ISA mismatch at seq %d", pkt.Seq)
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

	if _, err := NewStreamEncoder(DefaultStreamConfig()); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamEncoder err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewStreamDecoder(DefaultStreamConfig()); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamDecoder err = %v, want ErrABIVersionMismatch", err)
	}
	if err := SetForcedISA(ISAScalar); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("SetForcedISA err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := cDefaultStreamConfig(); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("cDefaultStreamConfig err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewThreadPool(2); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewThreadPool err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewStreamEncoderWithPool(DefaultStreamConfig(), nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamEncoderWithPool err = %v, want ErrABIVersionMismatch", err)
	}
	if _, err := NewStreamDecoderWithPool(DefaultStreamConfig(), nil); !errors.Is(err, ErrABIVersionMismatch) {
		t.Fatalf("NewStreamDecoderWithPool err = %v, want ErrABIVersionMismatch", err)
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
	// Observable check proving ZERO layout-dependent C bridges were entered!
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
	if StreamRepairWireBytes(16, StreamParityGF16) != 0 {
		t.Fatal("StreamRepairWireBytes did not return 0 on ABI mismatch")
	}
	validRH := RepairHeader{WinEndExclusive: 4, RepairCoord: 32768}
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
	// Positive control: verify layout-dependent C bridges ARE counted under
	// -tags serval_test_hooks (3 calls) and remain a zero-overhead no-op (0)
	// in default production builds.
	resetLayoutBridgeCallsForTest()

	cStrDef, err := cDefaultStreamConfig()
	if err != nil {
		t.Fatalf("cDefaultStreamConfig: %v", err)
	}
	if got := DefaultStreamConfig(); got != cStrDef {
		t.Fatalf("DefaultStreamConfig() = %+v, C default = %+v", got, cStrDef)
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
	var bm encoding.BinaryMarshaler = rh
	rMarshaled, err := bm.MarshalBinary()
	if err != nil || !bytes.Equal(rMarshaled, goRWire[:]) {
		t.Fatalf("RepairHeader.MarshalBinary mismatch: err=%v", err)
	}
	var rhParsed RepairHeader
	var bu encoding.BinaryUnmarshaler = &rhParsed
	if err := bu.UnmarshalBinary(rMarshaled); err != nil || rhParsed != rh {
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
		wantBridgeCalls = 3
	}
	if got := layoutBridgeCallsForTest(); got != wantBridgeCalls {
		t.Fatalf("layout-dependent C bridge entries = %d, want %d (hooksEnabled=%v)",
			got, wantBridgeCalls, layoutBridgeInstrumentationEnabled)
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

	// Mode 2: W=256, S=4096 (1 MiB >= 256 KiB).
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
	// Testing preallocated happy paths for StreamEncoder.EmitRepairTo,
	// PopRecoveredTo, and CopySourcePacket (using unsafe.Sizeof check purely to keep import used).
	_ = unsafe.Sizeof(RepairHeader{})

	const S = 32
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
	if _, err := NewStreamEncoder(NewStreamConfig(8, 64)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewStreamEncoder(W=8) err = %v", err)
	}
	if _, err := NewStreamEncoder(NewStreamConfig(16, -1)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("NewStreamEncoder(S<0) err = %v", err)
	}
	if _, err := NewStreamEncoder(NewStreamConfig(16, 64).WithNumThreads(MaxThreads + 1)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewStreamEncoder(threads>128) err = %v", err)
	}

	// Nil and zero-value handles: Close is safe no-op; methods return ErrClosed.
	var nilSE *StreamEncoder
	var zeroSE StreamEncoder
	var nilSD *StreamDecoder
	var zeroSD StreamDecoder
	for _, c := range []interface{ Close() error }{nilSE, &zeroSE, nilSD, &zeroSD} {
		if err := c.Close(); err != nil {
			t.Fatalf("nil/zero Close failed: %v", err)
		}
	}

	// ALL affected methods MUST return ErrClosed on a closed handle EVEN when invalid arguments are passed!
	t.Run("closed_handle_precedence_over_invalid_args", func(t *testing.T) {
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

	// Copied-handle concurrent close stress collecting ALL worker errors!
	t.Run("copied_handle_concurrent_close_stress", func(t *testing.T) {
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
			wg.Add(2)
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

	// Observable finalizer destruction recording runs when built with
	// -tags serval_test_hooks; surviving outer copy GC safety is verified in all builds.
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

		expected := make(map[uint64]string, 2)
		var survivingID uint64
		var survivingCopy StreamEncoder
		func() {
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

			liveOrig, err := NewStreamEncoder(NewStreamConfig(16, 16))
			if err != nil {
				t.Fatalf("surviving NewStreamEncoder: %v", err)
			}
			if err := liveOrig.AddSourcePacket(0, make([]byte, 16)); err != nil {
				t.Fatalf("surviving AddSourcePacket: %v", err)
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
		_, rep, err := survivingCopy.EmitRepair()
		if err != nil || len(rep) != 16 {
			t.Fatalf("survivingCopy unusable after original GC: len=%d err=%v", len(rep), err)
		}
	})
}

func TestLayoutBridgeCoveragePerOperation(t *testing.T) {
	// Every struct-bearing (layout-dependent) C entry point on live handles is routed
	// through a counted cBridge* when built with -tags serval_test_hooks, and compiles
	// to a zero-contention no-op in production builds.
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

	const S = 32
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

	var pool *ThreadPool
	expect(t, "NewThreadPool", 0, func() (err error) { pool, err = NewThreadPool(2); return })
	registerClose(t, pool)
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
	// Convenience / scatter batches reuse mutex-protected handle-owned scratch
	// (0 Go heap allocations in steady state), stay bit-exact when reused buffers
	// hold stale bytes, honor the retention cap, and zero + release retained
	// scratch on Close.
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
		const W = 64
		const SS = 129
		cfg := NewStreamConfig(W, SS)
		enc, err := NewStreamEncoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		for seq := uint64(0); seq < 16; seq++ {
			if err := enc.AddSourcePacket(seq, makePatternPacket(seq+700, SS)); err != nil {
				t.Fatal(err)
			}
		}
		wire := enc.RepairWireBytes()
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
				dst := make([]byte, 80*wire)
				for i := 0; i < 10; i++ {
					if _, err := h.EmitRepairBatchFlat(80, dst, wire); err != nil {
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
	})
}
