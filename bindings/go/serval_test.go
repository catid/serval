package serval

import (
	"bytes"
	"errors"
	"encoding/binary"
	"runtime"
	"sync"
	"testing"
	"time"
)

func makePacket(seq uint64, n int, tag uint64) []byte {
	out := make([]byte, n)
	x := 0xD1B54A32D192ED03 ^ (seq * 0x9E3779B97F4A7C15) ^ tag
	for off := 0; off < n; off += 8 {
		x += 0x9E3779B97F4A7C15
		z := x
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
		z = (z ^ (z >> 27)) * 0x94D049BB133111EB
		z ^= z >> 31
		var tmp [8]byte
		binary.LittleEndian.PutUint64(tmp[:], z)
		copy(out[off:], tmp[:])
	}
	return out
}

func TestCommonIntrospectionAndPool(t *testing.T) {
	if ABIVersionRuntime() != ABIVersion {
		t.Fatalf("ABI version mismatch: got %d want %d", ABIVersionRuntime(), ABIVersion)
	}
	if VersionString() == "" || StatusString(0) == "" || TierName(Tier16) == "" || ISAName(ISAScalar) == "" {
		t.Fatal("empty introspection string")
	}
	if ActiveISAName() == "" || HostMaxISAName() == "" {
		t.Fatal("empty ISA name")
	}
	if !ISASupported(ISAScalar) || !ISASupported(HostMaxISA()) {
		t.Fatal("host max or scalar ISA unsupported")
	}
	if err := SetForcedISA(ISAScalar); err != nil {
		t.Fatalf("SetForcedISA: %v", err)
	}
	if !HasForcedISA() || ActiveISA() != ISAScalar {
		t.Fatal("forced ISA mismatch")
	}
	ClearForcedISA()
	if HasForcedISA() {
		t.Fatal("ClearForcedISA failed")
	}

	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatalf("NewThreadPool(4): %v", err)
	}
	defer pool.Close()
	if pool.NumThreads() != 4 {
		t.Fatalf("pool threads got %d want 4", pool.NumThreads())
	}
	if _, err := NewThreadPool(129); err != ErrInvalidArgument {
		t.Fatalf("expected ErrInvalidArgument for 129 threads, got %v", err)
	}
}

func TestV1StreamingGF16GF32MTBatchCallbackAndFraming(t *testing.T) {
	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatalf("NewThreadPool: %v", err)
	}
	defer pool.Close()

	cases := []struct {
		field ParityField
		sched ChunkSchedule
		mt    bool
	}{
		{ParityGF16, ChunkFlat256, false},
		{ParityGF32, ChunkDyadicRamp, false},
		{ParityGF16, ChunkFlat256, true},
	}

	for _, tc := range cases {
		cfg := DefaultStreamConfig()
		cfg.PacketBytes = 257
		cfg.WindowSize = 64
		cfg.ParityField = tc.field
		cfg.ChunkSchedule = tc.sched
		cfg.MaxChunkSize = 32
		cfg.KeySeed = 0x1234

		var enc *StreamEncoder
		var dec *StreamDecoder
		if tc.mt {
			enc, err = NewStreamEncoderWithPool(cfg, pool)
			if err != nil {
				t.Fatalf("NewStreamEncoderWithPool: %v", err)
			}
			dec, err = NewStreamDecoderWithPool(cfg, pool)
			if err != nil {
				enc.Close()
				t.Fatalf("NewStreamDecoderWithPool: %v", err)
			}
		} else {
			enc, err = NewStreamEncoder(cfg)
			if err != nil {
				t.Fatalf("NewStreamEncoder: %v", err)
			}
			dec, err = NewStreamDecoder(cfg)
			if err != nil {
				enc.Close()
				t.Fatalf("NewStreamDecoder: %v", err)
			}
		}

		if enc.RepairWireBytes() != RepairWireBytes(257, tc.field) {
			t.Fatalf("repair wire bytes mismatch")
		}
		if err := dec.SetVerifyWireConsistency(true); err != nil || !dec.VerifyWireConsistency() {
			t.Fatalf("SetVerifyWireConsistency failed: %v", err)
		}

		var cbSeqs []uint64
		if err := dec.SetRecoverCallback(func(seq uint64, payload []byte) {
			if len(payload) == 257 {
				cbSeqs = append(cbSeqs, seq)
			}
		}); err != nil {
			t.Fatalf("SetRecoverCallback: %v", err)
		}

		const total = uint64(48)
		dropped := map[uint64]bool{4: true, 5: true, 17: true, 29: true, 30: true, 31: true}
		pkts := make([][]byte, total)
		for seq := uint64(0); seq < total; seq++ {
			pkts[seq] = makePacket(seq, 257, 77)
			if err := enc.AddSourcePacket(seq, pkts[seq]); err != nil {
				t.Fatalf("enc.AddSourcePacket: %v", err)
			}
			if !dropped[seq] {
				if err := dec.AddSourcePacket(seq, pkts[seq]); err != nil {
					t.Fatalf("dec.AddSourcePacket: %v", err)
				}
			}
		}

		if enc.WindowStart() != 0 || enc.WindowEndExclusive() != total || enc.ActiveWindowCount() != uint32(total) {
			t.Fatalf("unexpected encoder window state")
		}
		if !dec.HasSourcePacket(0) || dec.HasSourcePacket(4) {
			t.Fatalf("HasSourcePacket mismatch")
		}
		if cp, err := dec.CopySourcePacket(0); err != nil || !bytes.Equal(cp, pkts[0]) {
			t.Fatalf("CopySourcePacket(0): err=%v", err)
		}

		h0, r0, err := enc.EmitRepair()
		if err != nil || enc.NextRepairSeq() != 1 {
			t.Fatalf("EmitRepair: err=%v next=%d", err, enc.NextRepairSeq())
		}

		// Exercise all framing profiles (32B, M2-Var compact, M2-R relative, F1 short, F2 relative).
		wire32, err := h0.Serialize()
		if err != nil {
			t.Fatalf("Serialize 32B: %v", err)
		}
		if h32, err := DeserializeRepairHeader(wire32[:]); err != nil || h32 != h0 {
			t.Fatalf("DeserializeRepairHeader: %v", err)
		}
		_ = h0.IsCanonicalAnchored()
		if h0.CompactSize() > 0 {
			cb, err := h0.SerializeCompact()
			if err != nil {
				t.Fatalf("SerializeCompact: %v", err)
			}
			if _, used, err := DeserializeRepairHeaderCompact(cb); err != nil || used != len(cb) {
				t.Fatalf("DeserializeRepairHeaderCompact: %v", err)
			}
		}
		if h0.RelativeSize() > 0 {
			rb, err := h0.SerializeRelative()
			if err != nil {
				t.Fatalf("SerializeRelative: %v", err)
			}
			if _, used, err := DeserializeRepairHeaderRelative(rb, 0, 100); err != nil || used != len(rb) {
				t.Fatalf("DeserializeRepairHeaderRelative: %v", err)
			}
		}
		for _, fn := range []func() error{
			func() error {
				b, err := SerializeCompactFrameSource(17)
				if err != nil || CompactFrameSourceSize(17) != len(b) || CompactFrameSizeFromPrefix(b) != len(b) {
					return ErrInvalidSize
				}
				f, _, err := DeserializeCompactFrame(b)
				if err != nil || f.Kind != FrameKindSource || f.SourceSeq != 17 {
					return ErrInvalidArgument
				}
				b2, err := SerializeCompactFrameRepair(h0)
				if err != nil {
					return err
				}
				f2, _, err := DeserializeCompactFrame(b2)
				if err != nil || f2.Kind != FrameKindRepair {
					return ErrInvalidArgument
				}
				return nil
			},
			func() error {
				b, err := SerializeShortFrameSource(17)
				if err != nil || ShortFrameSourceSize(17) != len(b) || ShortFrameSizeFromPrefix(b) != len(b) {
					return ErrInvalidSize
				}
				f, _, err := DeserializeShortFrame(b)
				if err != nil || f.Kind != FrameKindSource || f.SourceSeq != 17 {
					return ErrInvalidArgument
				}
				b2, err := SerializeShortFrameRepair(h0)
				if err != nil || ShortFrameRepairSize(h0) != len(b2) {
					return ErrInvalidSize
				}
				f2, _, err := DeserializeShortFrame(b2)
				if err != nil || f2.Kind != FrameKindRepair {
					return ErrInvalidArgument
				}
				return nil
			},
			func() error {
				b, err := SerializeRelativeFrameSource(17)
				if err != nil || RelativeFrameSourceSize(17) != len(b) || RelativeFrameSizeFromPrefix(b) != len(b) {
					return ErrInvalidSize
				}
				f, _, err := DeserializeRelativeFrame(b, 0, 100)
				if err != nil || f.Kind != FrameKindSource || f.SourceSeq != 17 {
					return ErrInvalidArgument
				}
				b2, err := SerializeRelativeFrameRepair(h0)
				if err != nil || RelativeFrameRepairSize(h0) != len(b2) {
					return ErrInvalidSize
				}
				f2, _, err := DeserializeRelativeFrame(b2, 0, 100)
				if err != nil || f2.Kind != FrameKindRepair {
					return ErrInvalidArgument
				}
				return nil
			},
		} {
			if err := fn(); err != nil {
				t.Fatalf("framing roundtrip failed: %v", err)
			}
		}

		// Ingest single + pointer batch (2) + contiguous batch (3) = 6 repairs.
		if err := dec.AddRepairPacket(h0, r0); err != nil {
			t.Fatalf("AddRepairPacket: %v", err)
		}
		if dec.ActiveEquationCount() == 0 || dec.UnresolvedErasureCount() == 0 {
			t.Fatal("expected active equations & erasures")
		}
		hb, rb, err := enc.EmitRepairBatch(2)
		if err != nil {
			t.Fatalf("EmitRepairBatch: %v", err)
		}
		if err := dec.AddRepairBatch(hb, rb); err != nil {
			t.Fatalf("AddRepairBatch: %v", err)
		}
		stride := enc.RepairWireBytes()
		flat := make([]byte, 3*stride)
		hc, err := enc.EmitRepairBatchContiguous(3, flat, stride)
		if err != nil {
			t.Fatalf("EmitRepairBatchContiguous: %v", err)
		}
		if err := dec.AddRepairBatchContiguous(hc, flat, stride); err != nil {
			t.Fatalf("AddRepairBatchContiguous: %v", err)
		}

		if dec.RecoveredCount() != len(dropped) || len(cbSeqs) != len(dropped) {
			t.Fatalf("recovered count mismatch: fifo=%d cb=%d want=%d", dec.RecoveredCount(), len(cbSeqs), len(dropped))
		}
		got := map[uint64][]byte{}
		for {
			seq, data, ok, err := dec.PopRecovered()
			if err != nil {
				t.Fatalf("PopRecovered: %v", err)
			}
			if !ok {
				break
			}
			got[seq] = data
		}
		for d := range dropped {
			if !bytes.Equal(got[d], pkts[d]) {
				t.Fatalf("recovered packet %d mismatch", d)
			}
		}
		st, err := dec.Stats()
		if err != nil || st.PacketsRecovered != uint64(len(dropped)) {
			t.Fatalf("Stats: %+v err=%v", st, err)
		}

		if err := enc.AdvanceWindow(20); err != nil || enc.WindowStart() != 20 {
			t.Fatalf("AdvanceWindow failed: %v", err)
		}
		if err := enc.Reset(nil); err != nil || dec.Reset(nil) != nil {
			t.Fatal("Reset failed")
		}
		_ = enc.Close()
		_ = dec.Close()
	}
}

func TestV2StreamingR4R6AndLazyHorizon(t *testing.T) {
	if WireProfileName(WireV2StreamR4) == "" || WireProfileName(WireV2StreamT32) == "" {
		t.Fatal("empty v2 profile name")
	}
	configs := []struct {
		law   V2CodingLaw
		flags V2Flags
	}{
		{V2LawDefault, 0},
		{V2LawR4D5, 0},
		{V2LawR6Ortho, 0},
		{V2LawDefault, V2FlagM2LazyHorizon},
	}

	for _, c := range configs {
		opts, err := DefaultV2Options(WireV2StreamR4)
		if err != nil {
			t.Fatalf("DefaultV2Options: %v", err)
		}
		opts.SetWindow(64)
		opts.SetPacketBytes(192)
		opts.SetUCap(32)
		opts.SetVMax(64)
		opts.SetCodingLaw(c.law)
		opts.SetFlags(c.flags)
		opts.SetSessionEpoch(1)
		var seed [32]byte
		for i := range seed {
			seed[i] = byte(i + 1)
		}
		opts.SetCodeSeed(seed)

		enc, err := NewStreamV2Encoder(opts)
		if err != nil {
			t.Fatalf("NewStreamV2Encoder: %v", err)
		}
		dec, err := NewStreamV2Decoder(opts)
		if err != nil {
			enc.Close()
			t.Fatalf("NewStreamV2Decoder: %v", err)
		}

		const n = uint64(40)
		dropped := map[uint64]bool{3: true, 4: true, 15: true, 22: true, 23: true}
		pkts := make([][]byte, n)
		got := map[uint64][]byte{}
		drain := func() {
			for {
				rec, ok, err := dec.PopRecovered()
				if err != nil {
					t.Fatalf("PopRecovered: %v", err)
				}
				if !ok {
					break
				}
				if rec.Tier != UepTierHigh {
					t.Fatalf("expected UepTierHigh on R4 recovery, got %d", rec.Tier)
				}
				got[rec.Seq] = rec.Payload
			}
		}

		rOrd := uint64(0)
		for seq := uint64(0); seq < n; seq++ {
			pkts[seq] = makePacket(seq, 192, 0xABCD)
			if err := enc.AddSource(seq, UepTierHigh, pkts[seq]); err != nil {
				t.Fatalf("enc.AddSource: %v", err)
			}
			if !dropped[seq] {
				for {
					err := dec.AddSource(seq, UepTierHigh, pkts[seq])
					if err == nil {
						break
					}
					if err == ErrNeedDrain {
						drain()
						continue
					}
					t.Fatalf("dec.AddSource: %v", err)
				}
			}
			if seq == 6 || seq == 16 || seq == 25 || seq == 39 {
				for k := 0; k < 2; k++ {
					wire, err := enc.EmitRepair(rOrd)
					if err != nil || len(wire) != 192 {
						t.Fatalf("EmitRepair: %v len=%d", err, len(wire))
					}
					for {
						err := dec.AddRepair(rOrd, seq, wire)
						if err == nil || err == ErrDependentRepair {
							break
						}
						if err == ErrNeedDrain {
							drain()
							continue
						}
						t.Fatalf("dec.AddRepair: %v", err)
					}
					drain()
					rOrd++
				}
			}
		}

		if c.flags&V2FlagM2LazyHorizon != 0 {
			wire, err := enc.EmitRepair(rOrd)
			if err != nil {
				t.Fatalf("EOS EmitRepair: %v", err)
			}
			for {
				err := dec.AddRepair(rOrd, n-1, wire)
				if err == nil || err == ErrDependentRepair {
					break
				}
				if err == ErrNeedDrain {
					drain()
					continue
				}
				t.Fatalf("EOS AddRepair: %v", err)
			}
			drain()
		}

		for d := range dropped {
			if !bytes.Equal(got[d], pkts[d]) {
				t.Fatalf("v2 recovered %d mismatch (law=%d flags=%d)", d, c.law, c.flags)
			}
		}

		if err := enc.Reset(2); err != nil || dec.Reset(2) != nil {
			t.Fatal("v2 Reset failed")
		}
		_ = enc.Close()
		_ = dec.Close()
	}
}

func TestV2StreamingT32VariableLength67B(t *testing.T) {
	opts, err := DefaultV2Options(WireV2StreamT32)
	if err != nil {
		t.Fatalf("DefaultV2Options(T32): %v", err)
	}
	opts.SetReorderCapacity(32)
	enc, err := NewStreamV2Encoder(opts)
	if err != nil {
		t.Fatalf("NewStreamV2Encoder(T32): %v", err)
	}
	defer enc.Close()
	dec, err := NewStreamV2Decoder(opts)
	if err != nil {
		t.Fatalf("NewStreamV2Decoder(T32): %v", err)
	}
	defer dec.Close()

	const n = uint64(36)
	dropped := map[uint64]bool{0: true, 7: true, 8: true, 21: true}
	pkts := make([][]byte, n)
	got := map[uint64][]byte{}
	rOrd := uint64(0)

	for seq := uint64(0); seq < n; seq++ {
		ln := int((seq * 13) % 65)
		switch seq {
		case 0:
			ln = 0
		case 7:
			ln = 1
		case 8:
			ln = 64
		case 21:
			ln = 37
		}
		pkts[seq] = makePacket(seq, ln, 0x732)
		if err := enc.AddSource(seq, UepTierHigh, pkts[seq]); err != nil {
			t.Fatalf("t32 enc.AddSource(%d): %v", seq, err)
		}
		if !dropped[seq] {
			if err := dec.AddSource(seq, UepTierHigh, pkts[seq]); err != nil {
				t.Fatalf("t32 dec.AddSource(%d): %v", seq, err)
			}
		}
		if seq == 2 || seq == 10 || seq == 24 || seq == n-1 {
			for k := 0; k < 2; k++ {
				wire, err := enc.EmitRepair(rOrd)
				if err != nil || len(wire) != 67 {
					t.Fatalf("t32 EmitRepair: err=%v len=%d", err, len(wire))
				}
				if err := dec.AddRepair(rOrd, seq, wire); err != nil && err != ErrDependentRepair {
					t.Fatalf("t32 AddRepair: %v", err)
				}
				for {
					rec, ok, err := dec.PopRecovered()
					if err != nil {
						t.Fatalf("t32 PopRecovered: %v", err)
					}
					if !ok {
						break
					}
					if rec.Tier != UepTierHigh {
						t.Fatalf("expected UepTierHigh on T32 recovery, got %d", rec.Tier)
					}
					got[rec.Seq] = rec.Payload
				}
				rOrd++
			}
		}
	}

	for d := range dropped {
		if !bytes.Equal(got[d], pkts[d]) {
			t.Fatalf("t32 recovered packet %d mismatch", d)
		}
	}

	// S2-P2-1: PopRecoveredInto with nil or empty slice consumes 0-byte T32 recovery cleanly (not NULL probe).
	e0, err := NewStreamV2Encoder(opts)
	if err != nil {
		t.Fatalf("NewStreamV2Encoder(T32 0B): %v", err)
	}
	defer e0.Close()
	d0, err := NewStreamV2Decoder(opts)
	if err != nil {
		t.Fatalf("NewStreamV2Decoder(T32 0B): %v", err)
	}
	defer d0.Close()
	if err := e0.AddSource(0, UepTierHigh, nil); err != nil {
		t.Fatalf("e0.AddSource(0B): %v", err)
	}
	w0, err := e0.EmitRepair(0)
	if err != nil {
		t.Fatalf("e0.EmitRepair(0B): %v", err)
	}
	if err := d0.AddRepair(0, 0, w0); err != nil {
		t.Fatalf("d0.AddRepair(0B): %v", err)
	}
	sq, tr, n0, ok, err := d0.PopRecoveredInto([]byte{})
	if err != nil || !ok || sq != 0 || tr != UepTierHigh || n0 != 0 {
		t.Fatalf("PopRecoveredInto(empty) = (%d, %d, %d, %v, %v), want (0, HIGH, 0, true, nil)", sq, tr, n0, ok, err)
	}
	if _, ok2, err2 := d0.PopRecovered(); err2 != nil || ok2 {
		t.Fatalf("expected empty queue after 0B PopRecoveredInto, got ok=%v err=%v", ok2, err2)
	}
}

func TestGoLifecycleHardeningConcurrencyCallbackAndBounds(t *testing.T) {
	// L8: Validate negative rowStride, short rowStride, and huge count without panic
	cfg := DefaultStreamConfig()
	cfg.PacketBytes = 128
	cfg.WindowSize = 32
	enc, err := NewStreamEncoder(cfg)
	if err != nil {
		t.Fatalf("NewStreamEncoder: %v", err)
	}
	defer enc.Close()
	dec, err := NewStreamDecoder(cfg)
	if err != nil {
		t.Fatalf("NewStreamDecoder: %v", err)
	}
	defer dec.Close()

	p0 := makePacket(0, 128, 11)
	p1 := makePacket(1, 128, 11)
	p2 := makePacket(2, 128, 11)
	if err := enc.AddSourcePacket(0, p0); err != nil {
		t.Fatal(err)
	}
	if _, err := enc.EmitRepairBatchContiguous(1, make([]byte, 256), -1); err != ErrInvalidSize {
		t.Fatalf("expected ErrInvalidSize for negative rowStride, got %v", err)
	}
	if _, err := enc.EmitRepairBatchContiguous(2, make([]byte, 256), 16); err != ErrInvalidSize {
		t.Fatalf("expected ErrInvalidSize for small rowStride, got %v", err)
	}
	if _, _, err := enc.EmitRepairBatch(1 << 28); err != ErrInvalidSize {
		t.Fatalf("expected ErrInvalidSize for huge count, got %v", err)
	}
	if err := dec.AddRepairBatchContiguous(make([]RepairHeader, 2), make([]byte, 64), -4); err != ErrInvalidSize {
		t.Fatalf("expected ErrInvalidSize for negative decoder rowStride, got %v", err)
	}

	// L7: In-callback Close() refused cleanly without dropping finalizer/handle; in-callback SetRecoverCallback
	// safely defers old handle deletion; callback panic surfaced via SetCallbackPanicHandler.
	var caughtPanic any
	SetCallbackPanicHandler(func(v any) { caughtPanic = v })
	defer SetCallbackPanicHandler(nil)

	_ = enc.AddSourcePacket(1, p1)
	_ = enc.AddSourcePacket(2, p2)
	_ = dec.AddSourcePacket(0, p0)
	hb, rb, err := enc.EmitRepairBatch(2)
	if err != nil {
		t.Fatal(err)
	}
	var inCbCloseErr error
	var secondSeqs []uint64
	err = dec.SetRecoverCallback(func(seq uint64, _ []byte) {
		inCbCloseErr = dec.Close()
		_ = dec.SetRecoverCallback(func(s2 uint64, _ []byte) {
			secondSeqs = append(secondSeqs, s2)
			panic("boom-in-cb")
		})
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := dec.AddRepairBatch(hb, rb); err != nil {
		t.Fatal(err)
	}
	if inCbCloseErr != ErrInvalidArgument {
		t.Fatalf("expected ErrInvalidArgument on in-callback Close, got %v", inCbCloseErr)
	}
	if len(secondSeqs) != 1 || secondSeqs[0] != 2 {
		t.Fatalf("expected second callback on seq 2, got %v", secondSeqs)
	}
	if caughtPanic != "boom-in-cb" {
		t.Fatalf("expected panic hook to receive boom-in-cb, got %v", caughtPanic)
	}

	// L6: Concurrent Close() across goroutines on ThreadPool, StreamEncoder, StreamV2Encoder, StreamV2Decoder
	opts, err := DefaultV2Options(WireV2StreamT32)
	if err != nil {
		t.Fatal(err)
	}
	v2e, err := NewStreamV2Encoder(opts)
	if err != nil {
		t.Fatal(err)
	}
	v2d, err := NewStreamV2Decoder(opts)
	if err != nil {
		v2e.Close()
		t.Fatal(err)
	}
	pool, err := NewThreadPool(2)
	if err != nil {
		v2e.Close()
		v2d.Close()
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			_ = pool.NumThreads()
			if id%2 == 0 {
				_ = v2e.Close()
				_ = v2d.Close()
				_ = pool.Close()
			} else {
				_ = v2e.AddSource(0, UepTierHigh, []byte{1, 2, 3})
				_, _, _ = v2d.PopRecovered()
			}
		}(g)
	}
	wg.Wait()
	_ = v2e.Close()
	_ = v2d.Close()
	_ = pool.Close()

	// P0-3: Multi-goroutine v1 StreamDecoder stress test concurrently hammering AddSourcePacket,
	// AddRepairPacket, AddRepairBatch, PopRecovered, Reset, SetRecoverCallback, and Close!
	for round := 0; round < 4; round++ {
		cdec, err := NewStreamDecoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		h0, r0, err := enc.EmitRepair()
		if err != nil {
			cdec.Close()
			t.Fatal(err)
		}
		var dwg sync.WaitGroup
		for g := 0; g < 12; g++ {
			dwg.Add(1)
			go func(id int) {
				defer dwg.Done()
				for it := 0; it < 40; it++ {
					switch (id + it) % 6 {
					case 0:
						_ = cdec.AddSourcePacket(uint64(it%4), p0)
					case 1:
						_ = cdec.AddRepairPacket(h0, r0)
					case 2:
						_ = cdec.AddRepairBatch(hb, rb)
					case 3:
						_ = cdec.Reset(&cfg)
					case 4:
						_ = cdec.SetRecoverCallback(func(_ uint64, _ []byte) {})
					case 5:
						_, _, _, _ = cdec.PopRecovered()
					}
				}
				if id == 11 {
					_ = cdec.Close()
				}
			}(g)
		}
		dwg.Wait()
		_ = cdec.Close()
	}

	// P1-4 (L7): Registering a non-capturing RecoverCallback must NOT root *StreamDecoder in cgo.Handle;
	// dropping *StreamDecoder without explicit Close() must allow GC finalization to destroy native state!
	var leakedState *decoderState
	func() {
		dgc, err := NewStreamDecoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		leakedState = dgc.st
		if err := dgc.SetRecoverCallback(func(_ uint64, _ []byte) {}); err != nil {
			t.Fatal(err)
		}
	}()
	finalized := false
	for attempt := 0; attempt < 40; attempt++ {
		runtime.GC()
		runtime.Gosched()
		if leakedState.destroyCount.Load() > 0 {
			finalized = true
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if !finalized {
		t.Fatal("StreamDecoder with non-capturing RecoverCallback was NOT finalized by GC (cgo.Handle cycle!)")
	}
}

func TestCallbackOwnerSentinelAndPanickingHookCleanup(t *testing.T) {
	cfg := DefaultStreamConfig()
	cfg.PacketBytes = 64
	cfg.WindowSize = 16

	enc, err := NewStreamEncoder(cfg)
	if err != nil {
		t.Fatalf("NewStreamEncoder: %v", err)
	}
	defer enc.Close()

	dec, err := NewStreamDecoder(cfg)
	if err != nil {
		t.Fatalf("NewStreamDecoder: %v", err)
	}
	defer dec.Close()

	// (1) R42-P1-4a: Negative/zero sentinel owner IDs (-1, 0) must NEVER match isCallbackOwner().
	dec.st.cbGID.Store(-1)
	if dec.st.isCallbackOwner() {
		t.Fatalf("isCallbackOwner matched -1 parse-failure sentinel")
	}
	// R43-P2-2: With opMu held on the current goroutine, cbDepth=1, and cbGID=-1,
	// reentrant Close / AddSourcePacket / Stats MUST return ErrInvalidArgument immediately instead of deadlocking!
	dec.st.opMu.Lock()
	dec.st.cbDepth.Store(1)
	if err := dec.Close(); err != ErrInvalidArgument {
		t.Fatalf("expected ErrInvalidArgument on Close() under failed-GID callback, got %v", err)
	}
	if err := dec.AddSourcePacket(0, make([]byte, cfg.PacketBytes)); err != ErrInvalidArgument {
		t.Fatalf("expected ErrInvalidArgument on AddSourcePacket() under failed-GID callback, got %v", err)
	}
	if _, err := dec.Stats(); err != ErrInvalidArgument {
		t.Fatalf("expected ErrInvalidArgument on Stats() under failed-GID callback, got %v", err)
	}
	dec.st.cbDepth.Store(0)
	dec.st.cbGID.Store(0)
	dec.st.opMu.Unlock()
	if dec.st.isCallbackOwner() {
		t.Fatalf("isCallbackOwner matched 0 idle sentinel")
	}

	// (1b) R44-P3-1: With a positive stored owner (cbGID == realGID), cbDepth == 1, and opMu held,
	//      a failed currentGoroutineID() parse (-1 on call 1, even if call 2 would have returned realGID)
	//      must sample currentGoroutineID() AT MOST ONCE per operation and refuse/fail-closed without deadlocking!
	realGID := currentGoroutineID()
	if realGID <= 0 {
		t.Fatalf("expected positive currentGoroutineID() in normal test goroutine, got %d", realGID)
	}
	dec.st.opMu.Lock()
	dec.st.cbGID.Store(realGID)
	dec.st.cbDepth.Store(1)
	var sampleCalls int
	flakyHook := func() int64 {
		sampleCalls++
		if sampleCalls == 1 {
			return -1
		}
		// Under old double-sampling, call 1 (-1) made isCallbackOwner()==false and call 2 (realGID > 0)
		// made hasAmbiguousActiveCallback()==false, falling through into opMu.Lock() deadlock!
		return realGID
	}
	testGoroutineIDHook.Store(&flakyHook)
	sampleCalls = 0
	if err := dec.Close(); err != ErrInvalidArgument || sampleCalls != 1 {
		testGoroutineIDHook.Store(nil)
		dec.st.cbDepth.Store(0)
		dec.st.cbGID.Store(0)
		dec.st.opMu.Unlock()
		t.Fatalf("Close() under transient failed currentGoroutineID: err=%v sampleCalls=%d (want ErrInvalidArgument, 1)", err, sampleCalls)
	}
	sampleCalls = 0
	if err := dec.AddSourcePacket(0, make([]byte, cfg.PacketBytes)); err != ErrInvalidArgument || sampleCalls != 1 {
		testGoroutineIDHook.Store(nil)
		dec.st.cbDepth.Store(0)
		dec.st.cbGID.Store(0)
		dec.st.opMu.Unlock()
		t.Fatalf("AddSourcePacket() under transient failed currentGoroutineID: err=%v sampleCalls=%d (want ErrInvalidArgument, 1)", err, sampleCalls)
	}
	sampleCalls = 0
	if _, err := dec.Stats(); err != ErrInvalidArgument || sampleCalls != 1 {
		testGoroutineIDHook.Store(nil)
		dec.st.cbDepth.Store(0)
		dec.st.cbGID.Store(0)
		dec.st.opMu.Unlock()
		t.Fatalf("Stats() under transient failed currentGoroutineID: err=%v sampleCalls=%d (want ErrInvalidArgument, 1)", err, sampleCalls)
	}
	testGoroutineIDHook.Store(nil)
	dec.st.cbDepth.Store(0)
	dec.st.cbGID.Store(0)
	dec.st.opMu.Unlock()

	// (2) R42-P1-4b: Even if SetCallbackPanicHandler hook itself panics, exitCallback MUST still run
	//     (restoring cbDepth == 0 and cbGID == 0) and the panic MUST NOT unwind across cgo!
	hookCalled := false
	SetCallbackPanicHandler(func(r any) {
		hookCalled = true
		panic("nested-panic-inside-hook")
	})
	defer SetCallbackPanicHandler(func(any) {})

	if err := dec.SetRecoverCallback(func(seq uint64, payload []byte) {
		panic("primary-callback-panic")
	}); err != nil {
		t.Fatalf("SetRecoverCallback: %v", err)
	}

	p0 := make([]byte, 64)
	p1 := make([]byte, 64)
	p0[0] = 0x11
	p1[0] = 0x22
	if err := enc.AddSourcePacket(0, p0); err != nil {
		t.Fatalf("enc.AddSourcePacket(0): %v", err)
	}
	if err := enc.AddSourcePacket(1, p1); err != nil {
		t.Fatalf("enc.AddSourcePacket(1): %v", err)
	}
	if err := dec.AddSourcePacket(0, p0); err != nil {
		t.Fatalf("dec.AddSourcePacket(0): %v", err)
	}
	hdr, rep, err := enc.EmitRepair()
	if err != nil {
		t.Fatalf("enc.EmitRepair: %v", err)
	}
	if err := dec.AddRepairPacket(hdr, rep); err != nil {
		t.Fatalf("dec.AddRepairPacket: %v", err)
	}
	if !hookCalled {
		t.Fatalf("expected callbackPanicHook to be invoked")
	}
	if dec.st.cbDepth.Load() != 0 || dec.st.cbGID.Load() != 0 {
		t.Fatalf("stale callback state after panicking hook: cbDepth=%d cbGID=%d", dec.st.cbDepth.Load(), dec.st.cbGID.Load())
	}
	// Subsequent normal operations on dec must still acquire opMu and succeed cleanly!
	if err := dec.Reset(&cfg); err != nil {
		t.Fatalf("dec.Reset after panicking hook failed: %v", err)
	}
}

func TestStreamUepPrioritizedDecodeAndErrors(t *testing.T) {
	if got := WireProfileName(WireV2StreamUEP); got != "V2_STREAM_UEP" {
		t.Fatalf("WireProfileName(WireV2StreamUEP) = %q, want V2_STREAM_UEP", got)
	}
	if _, err := PackUepRepairOrd(1, UepDirectiveHighOnly, 3, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("PackUepRepairOrd invalid customSpan err = %v, want ErrInvalidArgument", err)
	}
	r4Opts, err := DefaultV2Options(WireV2StreamR4)
	if err != nil {
		t.Fatalf("DefaultV2Options(R4): %v", err)
	}
	r4Opts.SetPacketBytes(192)
	if mw, err := StreamV2RepairMaxWireBytes(r4Opts); err != nil || mw != 192 {
		t.Fatalf("StreamV2RepairMaxWireBytes(R4) = (%d, %v), want (192, nil)", mw, err)
	}
	t32Opts, err := DefaultV2Options(WireV2StreamT32)
	if err != nil {
		t.Fatalf("DefaultV2Options(T32): %v", err)
	}
	if mw, err := StreamV2RepairMaxWireBytes(t32Opts); err != nil || mw != 67 {
		t.Fatalf("StreamV2RepairMaxWireBytes(T32) = (%d, %v), want (67, nil)", mw, err)
	}

	laws := []V2CodingLaw{V2LawDefault, V2LawUepGf8NormCauchy, V2LawUep3TierEgs, V2LawUepGf8SrCohort}
	for _, law := range laws {
		opts, err := DefaultV2Options(WireV2StreamUEP)
		if err != nil {
			t.Fatalf("DefaultV2Options(UEP): %v", err)
		}
		opts.SetCodingLaw(law)
		opts.SetWindow(24)
		opts.SetPacketBytes(192)
		opts.SetUCap(12)
		opts.SetVMax(24)
		opts.SetReorderCapacity(8)
		opts.SetSessionEpoch(0x21)

		enc, err := NewStreamV2Encoder(opts)
		if err != nil {
			t.Fatalf("NewStreamV2Encoder(%d): %v", law, err)
		}
		dec, err := NewStreamV2Decoder(opts)
		if err != nil {
			_ = enc.Close()
			t.Fatalf("NewStreamV2Decoder(%d): %v", law, err)
		}

		tiers := []UepTier{UepTierHigh, UepTierHigh, UepTierMid, UepTierLow, UepTierLow, UepTierLow}
		pkts := [][]byte{
			{},
			makePacket(1, 192, 0x61),
			makePacket(2, 111, 0x62),
			makePacket(3, 64, 0x63),
			makePacket(4, 15, 0x64),
			makePacket(5, 192, 0x65),
		}
		dropped := map[uint64]bool{0: true, 1: true, 3: true, 4: true}
		for s := uint64(0); s < 6; s++ {
			if err := enc.AddSource(s, tiers[s], pkts[s]); err != nil {
				t.Fatalf("enc.AddSource(%d): %v", s, err)
			}
			if !dropped[s] {
				if err := dec.AddSource(s, tiers[s], pkts[s]); err != nil {
					t.Fatalf("dec.AddSource(%d): %v", s, err)
				}
			}
		}

		if law != V2LawUepGf8SrCohort {
			for r := uint32(0); r < 2; r++ {
				ord, err := PackUepRepairOrd(r, UepDirectiveHighOnly, 0, 0)
				if err != nil {
					t.Fatalf("PackUepRepairOrd HIGH_ONLY(%d): %v", r, err)
				}
				w, err := enc.EmitRepair(ord)
				if err != nil {
					t.Fatalf("EmitRepair HIGH_ONLY(%d): %v", r, err)
				}
				if err := dec.AddRepair(uint64(r), 5, w); err != nil {
					t.Fatalf("AddRepair HIGH_ONLY(%d): %v", r, err)
				}
			}
			early, err := dec.DrainRecovered()
			if err != nil {
				t.Fatalf("DrainRecovered early: %v", err)
			}
			if len(early) != 2 {
				t.Fatalf("early len = %d, want 2", len(early))
			}
			for _, rec := range early {
				if rec.Seq != 0 && rec.Seq != 1 {
					t.Fatalf("unexpected early seq %d", rec.Seq)
				}
				if rec.Tier != UepTierHigh || !bytes.Equal(rec.Payload, pkts[rec.Seq]) {
					t.Fatalf("early payload mismatch on seq %d", rec.Seq)
				}
			}

			for r := uint32(2); r < 4; r++ {
				ord, err := PackUepRepairOrd(r, UepDirectiveFull, 0, 0)
				if err != nil {
					t.Fatalf("PackUepRepairOrd FULL(%d): %v", r, err)
				}
				w, err := enc.EmitRepair(ord)
				if err != nil {
					t.Fatalf("EmitRepair FULL(%d): %v", r, err)
				}
				if err := dec.AddRepair(uint64(r), 5, w); err != nil {
					t.Fatalf("AddRepair FULL(%d): %v", r, err)
				}
			}
			late, err := dec.DrainRecovered()
			if err != nil {
				t.Fatalf("DrainRecovered late: %v", err)
			}
			if len(late) != 2 {
				t.Fatalf("late len = %d, want 2", len(late))
			}
			for _, rec := range late {
				if rec.Seq != 3 && rec.Seq != 4 {
					t.Fatalf("unexpected late seq %d", rec.Seq)
				}
				if rec.Tier != UepTierLow || !bytes.Equal(rec.Payload, pkts[rec.Seq]) {
					t.Fatalf("late payload mismatch on seq %d", rec.Seq)
				}
			}
		} else {
			got := make(map[uint64]V2RecoveredPacket)
			for r := uint32(0); r < 4; r++ {
				ord, err := PackUepRepairOrd(r, UepDirectiveFull, 0, 0)
				if err != nil {
					t.Fatalf("SR4 PackUepRepairOrd(%d): %v", r, err)
				}
				w, err := enc.EmitRepair(ord)
				if err != nil {
					t.Fatalf("SR4 EmitRepair(%d): %v", r, err)
				}
				if err := dec.AddRepair(uint64(r), 5, w); err != nil {
					t.Fatalf("SR4 AddRepair(%d): %v", r, err)
				}
				items, err := dec.DrainRecovered()
				if err != nil {
					t.Fatalf("SR4 DrainRecovered: %v", err)
				}
				for _, item := range items {
					got[item.Seq] = item
				}
			}
			if len(got) != 4 {
				t.Fatalf("SR4 recovered %d packets, want 4", len(got))
			}
			for sq := range dropped {
				item, ok := got[sq]
				if !ok || item.Tier != tiers[sq] || !bytes.Equal(item.Payload, pkts[sq]) {
					t.Fatalf("SR4 mismatch on seq %d", sq)
				}
			}
		}

		st, err := dec.UepStats()
		if err != nil {
			t.Fatalf("dec.UepStats(): %v", err)
		}
		if st.TotalRecoveries != 4 {
			t.Fatalf("TotalRecoveries = %d, want 4", st.TotalRecoveries)
		}

		if err := enc.AddSource(6, UepTier(9), []byte("bad")); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("bad tier err = %v, want ErrInvalidArgument", err)
		}
		if err := enc.AddSource(6, UepTierHigh, make([]byte, 193)); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("oversized err = %v, want ErrInvalidSize", err)
		}

		_ = enc.Close()
		_ = dec.Close()
		if err := enc.AddSource(6, UepTierHigh, []byte("closed")); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("closed enc err = %v, want ErrInvalidArgument", err)
		}
	}
}

func TestHandleValueCopyConcurrentCloseAndFinalizer(t *testing.T) {
	// PUB-P1-1: Verify value copies of StreamV2Encoder, StreamV2Decoder, ThreadPool,
	// and StreamEncoder share inner ownership without double-free, race, or premature GC finalization.
	opts, err := DefaultV2Options(WireV2StreamR4)
	if err != nil {
		t.Fatalf("DefaultV2Options: %v", err)
	}
	opts.SetWindow(64)
	opts.SetPacketBytes(128)

	enc, err := NewStreamV2Encoder(opts)
	if err != nil {
		t.Fatalf("NewStreamV2Encoder: %v", err)
	}
	encCopy := *enc
	enc = nil
	runtime.GC()
	runtime.GC()
	// encCopy must still be live after original outer wrapper was collected.
	if err := encCopy.AddSource(0, UepTierHigh, make([]byte, 128)); err != nil {
		t.Fatalf("encCopy.AddSource after GC: %v", err)
	}
	encCopy2 := encCopy
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(2)
		go func() { defer wg.Done(); _ = encCopy.Close() }()
		go func() { defer wg.Done(); _ = encCopy2.Close() }()
	}
	wg.Wait()
	if err := encCopy.AddSource(1, UepTierHigh, make([]byte, 128)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("closed encCopy err = %v, want ErrInvalidArgument", err)
	}

	dec, err := NewStreamV2Decoder(opts)
	if err != nil {
		t.Fatalf("NewStreamV2Decoder: %v", err)
	}
	decCopy := *dec
	dec = nil
	runtime.GC()
	runtime.GC()
	if err := decCopy.AddSource(0, UepTierHigh, make([]byte, 128)); err != nil {
		t.Fatalf("decCopy.AddSource after GC: %v", err)
	}
	decCopy2 := decCopy
	for i := 0; i < 4; i++ {
		wg.Add(2)
		go func() { defer wg.Done(); _ = decCopy.Close() }()
		go func() { defer wg.Done(); _ = decCopy2.Close() }()
	}
	wg.Wait()
	if err := decCopy.AddSource(1, UepTierHigh, make([]byte, 128)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("closed decCopy err = %v, want ErrInvalidArgument", err)
	}

	pool, err := NewThreadPool(2)
	if err != nil {
		t.Fatalf("NewThreadPool: %v", err)
	}
	poolCopy := *pool
	pool = nil
	runtime.GC()
	runtime.GC()
	if got := poolCopy.NumThreads(); got != 2 {
		t.Fatalf("poolCopy.NumThreads() after GC = %d, want 2", got)
	}
	poolCopy2 := poolCopy
	for i := 0; i < 4; i++ {
		wg.Add(2)
		go func() { defer wg.Done(); _ = poolCopy.Close() }()
		go func() { defer wg.Done(); _ = poolCopy2.Close() }()
	}
	wg.Wait()
	if got := poolCopy.NumThreads(); got != 0 {
		t.Fatalf("closed poolCopy.NumThreads() = %d, want 0", got)
	}

	cfg := DefaultStreamConfig()
	cfg.WindowSize = 32
	cfg.PacketBytes = 128
	v1Enc, err := NewStreamEncoder(cfg)
	if err != nil {
		t.Fatalf("NewStreamEncoder: %v", err)
	}
	v1Copy := *v1Enc
	v1Enc = nil
	runtime.GC()
	runtime.GC()
	if err := v1Copy.AddSourcePacket(0, make([]byte, 128)); err != nil {
		t.Fatalf("v1Copy.AddSourcePacket after GC: %v", err)
	}
	v1Copy2 := v1Copy
	for i := 0; i < 4; i++ {
		wg.Add(2)
		go func() { defer wg.Done(); _ = v1Copy.Close() }()
		go func() { defer wg.Done(); _ = v1Copy2.Close() }()
	}
	wg.Wait()
}

func TestV2UepTierFlagsAndSr6Selector(t *testing.T) {
	// Option A: Non-UEP profiles fail closed when tier != UepTierHigh (0) and on UepStats().
	for _, prof := range []WireProfile{WireV2StreamR4, WireV2StreamT32} {
		o, err := DefaultV2Options(prof)
		if err != nil {
			t.Fatalf("DefaultV2Options(%d): %v", prof, err)
		}
		if prof == WireV2StreamR4 {
			o.SetPacketBytes(64)
		}
		pe, err := NewStreamV2Encoder(o)
		if err != nil {
			t.Fatalf("NewStreamV2Encoder(%d): %v", prof, err)
		}
		pd, err := NewStreamV2Decoder(o)
		if err != nil {
			_ = pe.Close()
			t.Fatalf("NewStreamV2Decoder(%d): %v", prof, err)
		}
		if err := pe.AddSource(0, UepTierLow, make([]byte, 64)); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("non-UEP enc non-zero tier err = %v, want ErrInvalidArgument", err)
		}
		if err := pd.AddSource(0, UepTierMid, make([]byte, 64)); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("non-UEP dec non-zero tier err = %v, want ErrInvalidArgument", err)
		}
		if _, err := pd.UepStats(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("non-UEP UepStats err = %v, want ErrInvalidArgument", err)
		}
		_ = pe.Close()
		_ = pd.Close()
	}

	// Option A: Legacy UEP flags (1<<6, 1<<8) are rejected fail-closed; STRICT_KNOWN_CHECK is accepted.
	for _, legacyFlag := range []V2Flags{V2Flags(1 << 6), V2Flags(1 << 8)} {
		bad, err := DefaultV2Options(WireV2StreamUEP)
		if err != nil {
			t.Fatalf("DefaultV2Options(UEP): %v", err)
		}
		bad.SetFlags(legacyFlag)
		if _, err := NewStreamV2Encoder(bad); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("legacy flag %x enc err = %v, want ErrInvalidArgument", legacyFlag, err)
		}
		if _, err := NewStreamV2Decoder(bad); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("legacy flag %x dec err = %v, want ErrInvalidArgument", legacyFlag, err)
		}
	}

	strict, err := DefaultV2Options(WireV2StreamUEP)
	if err != nil {
		t.Fatalf("DefaultV2Options(UEP): %v", err)
	}
	strict.AddFlags(V2FlagUepStrictKnownCheck)
	if strict.Flags() != V2FlagUepStrictKnownCheck {
		t.Fatalf("AddFlags unexpected bits: %v", strict.Flags())
	}
	if err := strict.SetUepSrDegree(6); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("SetUepSrDegree on default law err = %v, want ErrInvalidArgument", err)
	}
	eStrict, err := NewStreamV2Encoder(strict)
	if err != nil {
		t.Fatalf("strict NewStreamV2Encoder: %v", err)
	}
	_ = eStrict.Close()

	// Interop: V2LawDefault on WireV2StreamUEP is wire-identical to V2LawUepGf8NormCauchy.
	defOpts, _ := DefaultV2Options(WireV2StreamUEP)
	defOpts.SetWindow(24)
	defOpts.SetPacketBytes(160)
	ncOpts := defOpts
	ncOpts.SetCodingLaw(V2LawUepGf8NormCauchy)
	eDef, err := NewStreamV2Encoder(defOpts)
	if err != nil {
		t.Fatalf("NewStreamV2Encoder(DEFAULT): %v", err)
	}
	defer eDef.Close()
	dNc, err := NewStreamV2Decoder(ncOpts)
	if err != nil {
		t.Fatalf("NewStreamV2Decoder(NC): %v", err)
	}
	defer dNc.Close()
	p0 := makePacket(0, 77, 0xB1)
	p1 := makePacket(1, 123, 0xB2)
	_ = eDef.AddSource(0, UepTierHigh, p0)
	_ = eDef.AddSource(1, UepTierLow, p1)
	_ = dNc.AddSource(1, UepTierLow, p1)
	ordH, err := PackUepRepairOrd(0, UepDirectiveHighOnly, 0, 0)
	if err != nil {
		t.Fatalf("PackUepRepairOrd: %v", err)
	}
	w0, err := eDef.EmitRepair(ordH)
	if err != nil {
		t.Fatalf("EmitRepair: %v", err)
	}
	if err := dNc.AddRepair(0, 1, w0); err != nil {
		t.Fatalf("AddRepair: %v", err)
	}
	recs, err := dNc.DrainRecovered()
	if err != nil || len(recs) != 1 || recs[0].Seq != 0 || recs[0].Tier != UepTierHigh || !bytes.Equal(recs[0].Payload, p0) {
		t.Fatalf("LAW_DEFAULT <-> NORM_CAUCHY interop failed: recs=%+v err=%v", recs, err)
	}

	// PUB-P2-8: SR4 vs SR6 selection via SetUepSrDegree / attempt independent of u_cap.
	sr4Opts, err := DefaultV2Options(WireV2StreamUEP)
	if err != nil {
		t.Fatalf("DefaultV2Options(UEP): %v", err)
	}
	sr4Opts.SetCodingLaw(V2LawUepGf8SrCohort)
	sr4Opts.SetWindow(24)
	sr4Opts.SetPacketBytes(160)
	sr4Opts.SetUCap(64) // large u_cap, still SR4
	sr4Opts.SetVMax(64)
	if err := sr4Opts.SetUepSrDegree(5); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid SR degree err = %v, want ErrInvalidArgument", err)
	}
	if err := sr4Opts.SetUepSrDegree(4); err != nil {
		t.Fatalf("SetUepSrDegree(4): %v", err)
	}

	sr6Opts := sr4Opts
	sr6Opts.SetUCap(16) // small u_cap <= 32, explicitly SR6!
	sr6Opts.SetVMax(32)
	if err := sr6Opts.SetUepSrDegree(6); err != nil {
		t.Fatalf("SetUepSrDegree(6): %v", err)
	}
	if sr6Opts.Attempt() != 6 {
		t.Fatalf("sr6Opts.Attempt() = %d, want 6", sr6Opts.Attempt())
	}
	ws4, err := StreamV2EncoderWorkspaceBytes(sr4Opts)
	if err != nil {
		t.Fatalf("ws4: %v", err)
	}
	ws6, err := StreamV2EncoderWorkspaceBytes(sr6Opts)
	if err != nil {
		t.Fatalf("ws6: %v", err)
	}
	if ws6 <= ws4 {
		t.Fatalf("expected SR6 encoder workspace (%d) > SR4 (%d)", ws6, ws4)
	}

	enc6, err := NewStreamV2Encoder(sr6Opts)
	if err != nil {
		t.Fatalf("NewStreamV2Encoder(SR6): %v", err)
	}
	defer enc6.Close()
	dec6, err := NewStreamV2Decoder(sr6Opts)
	if err != nil {
		t.Fatalf("NewStreamV2Decoder(SR6): %v", err)
	}
	defer dec6.Close()

	const nSrc = 10
	dropped := map[uint64]bool{0: true, 1: true, 3: true, 4: true, 6: true, 8: true}
	orig := make([][]byte, nSrc)
	for s := uint64(0); s < nSrc; s++ {
		orig[s] = makePacket(s, 100+int(s)*5, 0xA0+s)
		tr := UepTierLow
		if s < 3 {
			tr = UepTierHigh
		}
		if err := enc6.AddSource(s, tr, orig[s]); err != nil {
			t.Fatalf("SR6 enc add %d: %v", s, err)
		}
		if !dropped[s] {
			if err := dec6.AddSource(s, tr, orig[s]); err != nil {
				t.Fatalf("SR6 dec add %d: %v", s, err)
			}
		}
	}
	got := map[uint64]V2RecoveredPacket{}
	for r := uint32(0); r < 6; r++ {
		ord, err := PackUepRepairOrd(r, UepDirectiveFull, 0, 0)
		if err != nil {
			t.Fatalf("SR6 pack %d: %v", r, err)
		}
		wire, err := enc6.EmitRepair(ord)
		if err != nil {
			t.Fatalf("SR6 emit %d: %v", r, err)
		}
		if err := dec6.AddRepair(uint64(r), nSrc-1, wire); err != nil {
			t.Fatalf("SR6 dec repair %d: %v", r, err)
		}
		recs, err := dec6.DrainRecovered()
		if err != nil {
			t.Fatalf("SR6 drain: %v", err)
		}
		for _, rec := range recs {
			got[rec.Seq] = rec
		}
	}
	if len(got) != 6 {
		t.Fatalf("SR6 recovered %d packets, want 6", len(got))
	}
	for sq := range dropped {
		rec, ok := got[sq]
		if !ok || !bytes.Equal(rec.Payload, orig[sq]) {
			t.Fatalf("SR6 mismatch on seq %d", sq)
		}
	}
}
