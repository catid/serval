// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

import (
	"bytes"
	"errors"
	"math"
	"runtime"
	"sync"
	"testing"
	"time"
)

const testStreamMaxSequence uint64 = math.MaxUint64 - 32

func TestHeaderSemanticValidationParity(t *testing.T) {
	// Differential boundary corpus for Mode 2 RepairHeader.
	t.Run("repair_header_validation_and_raw_escape_hatch", func(t *testing.T) {
		cases := []struct {
			name   string
			hdr    RepairHeader
			wantOK bool
		}{
			{"all_zeros_empty_window", RepairHeader{}, true},
			{"empty_window_coord_eq_start", RepairHeader{WinStart: 5, WinEndExclusive: 5, RepairCoord: 5}, true},
			{"valid_gf16_basic", RepairHeader{WinStart: 10, WinEndExclusive: 20, RepairSeq: 1, RepairCoord: 32768}, true},
			{"valid_gf16_max_coord", RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: 65535}, true},
			{"invalid_gf16_coord_65536", RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: 65536}, false},
			{"valid_gf32_max_coord", RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: (1 << 24) - 1, Flags: StreamRepairFlagGF32}, true},
			{"invalid_gf32_coord_1shl24", RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: 1 << 24, Flags: StreamRepairFlagGF32}, false},
			{"invalid_reserved_nonzero", RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: 32768, Reserved: 1}, false},
			{"invalid_unknown_flag", RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: 32768, Flags: 0x0002}, false},
			{"invalid_unknown_flag_with_gf32", RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: 32768, Flags: StreamRepairFlagGF32 | 0x0004}, false},
			{"invalid_inverted_window", RepairHeader{WinStart: 10, WinEndExclusive: 9, RepairCoord: 32768}, false},
			{"valid_max_span_32767", RepairHeader{WinStart: 100, WinEndExclusive: 100 + 32767, RepairCoord: 32768}, true},
			{"invalid_span_32768", RepairHeader{WinStart: 100, WinEndExclusive: 100 + 32768, RepairCoord: 32768}, false},
			{"valid_nonwrap_below_start", RepairHeader{WinStart: 10, WinEndExclusive: 20, RepairCoord: 9}, true},
			{"invalid_nonwrap_collide_start", RepairHeader{WinStart: 10, WinEndExclusive: 20, RepairCoord: 10}, false},
			{"invalid_nonwrap_collide_end", RepairHeader{WinStart: 10, WinEndExclusive: 20, RepairCoord: 19}, false},
			{"valid_nonwrap_above_end", RepairHeader{WinStart: 10, WinEndExclusive: 20, RepairCoord: 20}, true},
			{"invalid_wrap_collide_hi", RepairHeader{WinStart: 32760, WinEndExclusive: 32776, RepairCoord: 32760}, false},
			{"invalid_wrap_collide_32767", RepairHeader{WinStart: 32760, WinEndExclusive: 32776, RepairCoord: 32767}, false},
			{"invalid_wrap_collide_0", RepairHeader{WinStart: 32760, WinEndExclusive: 32776, RepairCoord: 0}, false},
			{"invalid_wrap_collide_7", RepairHeader{WinStart: 32760, WinEndExclusive: 32776, RepairCoord: 7}, false},
			{"valid_wrap_noncollide_8", RepairHeader{WinStart: 32760, WinEndExclusive: 32776, RepairCoord: 8}, true},
			{"valid_wrap_noncollide_32759", RepairHeader{WinStart: 32760, WinEndExclusive: 32776, RepairCoord: 32759}, true},
			{"valid_wrap_parity_half", RepairHeader{WinStart: 32760, WinEndExclusive: 32776, RepairCoord: 32768}, true},
		}
		for _, tc := range cases {
			tc := tc
			t.Run(tc.name, func(t *testing.T) {
				wire := tc.hdr.Encode()
				rawOut, err := UnmarshalRepairHeaderRaw(wire[:])
				if err != nil || rawOut != tc.hdr {
					t.Fatalf("UnmarshalRepairHeaderRaw = (%+v, %v), want (%+v, nil)", rawOut, err, tc.hdr)
				}

				valErr := tc.hdr.Validate()
				_, _, cErr := cRoundTripRepairHeader(tc.hdr)
				parsed, parseErr := UnmarshalRepairHeader(wire[:])
				binBytes, marshalErr := tc.hdr.MarshalBinary()

				sentinel := RepairHeader{WinStart: 1, WinEndExclusive: 2, RepairSeq: 3, RepairCoord: 32768}
				unmarshalTarget := sentinel
				unmarshalErr := unmarshalTarget.UnmarshalBinary(wire[:])

				if tc.wantOK {
					if valErr != nil || cErr != nil || parseErr != nil || marshalErr != nil || unmarshalErr != nil {
						t.Fatalf("valid case rejected: val=%v c=%v parse=%v marshal=%v unmarshal=%v",
							valErr, cErr, parseErr, marshalErr, unmarshalErr)
					}
					if parsed != tc.hdr || unmarshalTarget != tc.hdr || !bytes.Equal(binBytes, wire[:]) {
						t.Fatalf("round-trip mismatch: parsed=%+v bin=%+v want=%+v", parsed, unmarshalTarget, tc.hdr)
					}
				} else {
					if !errors.Is(valErr, ErrInvalidArgument) {
						t.Fatalf("Validate err = %v, want ErrInvalidArgument", valErr)
					}
					if cErr == nil {
						t.Fatalf("cRoundTripRepairHeader unexpectedly succeeded")
					}
					if !errors.Is(parseErr, ErrInvalidArgument) {
						t.Fatalf("UnmarshalRepairHeader err = %v, want ErrInvalidArgument", parseErr)
					}
					if !errors.Is(marshalErr, ErrInvalidArgument) {
						t.Fatalf("MarshalBinary err = %v, want ErrInvalidArgument", marshalErr)
					}
					if !errors.Is(unmarshalErr, ErrInvalidArgument) {
						t.Fatalf("UnmarshalBinary err = %v, want ErrInvalidArgument", unmarshalErr)
					}
					if unmarshalTarget != sentinel {
						t.Fatalf("failed UnmarshalBinary mutated receiver: got %+v, want %+v", unmarshalTarget, sentinel)
					}
				}
			})
		}

		if _, err := UnmarshalRepairHeaderRaw(make([]byte, StreamRepairHeaderBytes-1)); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("short Raw err = %v, want ErrInvalidSize", err)
		}
	})
}

func TestStreamEncoderExhaustionPrecedence(t *testing.T) {
	// a63-6 P2-8: ErrCapacityExceeded (after repair_seq exhaustion) MUST take
	// precedence over ErrNeedMorePackets (empty active window), matching native
	// C++ StreamEncoder::emit_repair / emit_repair_batch.
	cfg := NewStreamConfig(32, 65)
	enc, err := NewStreamEncoder(cfg)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, enc)

	for seq := uint64(0); seq < 4; seq++ {
		if err := enc.AddSourcePacket(seq, makePatternPacket(seq+10, 65)); err != nil {
			t.Fatal(err)
		}
	}
	if _, _, err := enc.EmitRepair(); err != nil {
		t.Fatal(err)
	}
	if err := enc.AdvanceWindow(4); err != nil {
		t.Fatal(err)
	}
	if enc.ActiveWindowCount() != 0 {
		t.Fatalf("ActiveWindowCount = %d, want 0", enc.ActiveWindowCount())
	}

	wire := enc.RepairWireBytes()
	dst := make([]byte, wire)

	// Baseline: not exhausted + empty window -> ErrNeedMorePackets.
	if _, _, err := enc.EmitRepair(); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("baseline EmitRepair err = %v, want ErrNeedMorePackets", err)
	}
	if _, _, err := enc.EmitRepairTo(dst); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("baseline EmitRepairTo err = %v, want ErrNeedMorePackets", err)
	}
	if _, _, err := enc.EmitRepairBatch(1); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("baseline EmitRepairBatch(1) err = %v, want ErrNeedMorePackets", err)
	}
	if _, err := enc.EmitRepairBatchFlat(1, dst, wire); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("baseline EmitRepairBatchFlat(1) err = %v, want ErrNeedMorePackets", err)
	}

	// Simulate post-UINT64_MAX exhaustion while window is empty.
	enc.state.mu.Lock()
	enc.state.repairExhausted = true
	enc.state.mu.Unlock()

	if _, _, err := enc.EmitRepair(); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("exhausted+empty EmitRepair err = %v, want ErrCapacityExceeded", err)
	}
	if _, _, err := enc.EmitRepairTo(dst); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("exhausted+empty EmitRepairTo err = %v, want ErrCapacityExceeded", err)
	}
	if _, _, err := enc.EmitRepairTo(dst[:wire-1]); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("exhausted EmitRepairTo(short dst) err = %v, want ErrInvalidSize", err)
	}
	if _, _, err := enc.EmitRepairBatch(1); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("exhausted+empty EmitRepairBatch(1) err = %v, want ErrCapacityExceeded", err)
	}
	if _, err := enc.EmitRepairBatchFlat(1, dst, wire); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("exhausted+empty EmitRepairBatchFlat(1) err = %v, want ErrCapacityExceeded", err)
	}
	if _, err := enc.EmitRepairBatchFlat(1, dst[:wire-1], wire); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("exhausted EmitRepairBatchFlat(short dst) err = %v, want ErrInvalidSize", err)
	}
	// count == 0 remains a valid no-op even when exhausted.
	if hdrs, pkts, err := enc.EmitRepairBatch(0); err != nil || hdrs != nil || pkts != nil {
		t.Fatalf("exhausted EmitRepairBatch(0) = (%v, %v, %v), want (nil, nil, nil)", hdrs, pkts, err)
	}
	if hdrs, err := enc.EmitRepairBatchFlat(0, nil, 0); err != nil || hdrs != nil {
		t.Fatalf("exhausted EmitRepairBatchFlat(0) = (%v, %v), want (nil, nil)", hdrs, err)
	}

	// Non-empty window when exhausted still returns ErrCapacityExceeded.
	if err := enc.AddSourcePacket(4, makePatternPacket(14, 65)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := enc.EmitRepair(); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("exhausted+nonempty EmitRepair err = %v, want ErrCapacityExceeded", err)
	}
	if err := enc.AdvanceWindow(5); err != nil {
		t.Fatal(err)
	}

	// Failed Reset preserves repairExhausted!
	badCfg := NewStreamConfig(4, 65) // W < 16
	if err := enc.Reset(&badCfg); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Reset(bad) err = %v, want ErrInvalidArgument", err)
	}
	if _, _, err := enc.EmitRepair(); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("after failed Reset EmitRepair err = %v, want ErrCapacityExceeded", err)
	}

	// Successful Reset clears repairExhausted!
	if err := enc.Reset(nil); err != nil {
		t.Fatalf("Reset(nil) failed: %v", err)
	}
	if _, _, err := enc.EmitRepair(); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("after successful Reset EmitRepair err = %v, want ErrNeedMorePackets", err)
	}
}

func TestSharedThreadPoolLifecycleAndConcurrency(t *testing.T) {
	// Creation bounds & nil/zero safety.
	if _, err := NewThreadPool(MaxThreads + 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewThreadPool(MaxThreads+1) err = %v, want ErrInvalidArgument", err)
	}
	p0, err := NewThreadPool(0)
	if err != nil {
		t.Fatalf("NewThreadPool(0): %v", err)
	}
	if p0.NumThreads() != 1 {
		t.Fatalf("NewThreadPool(0).NumThreads() = %d, want 1", p0.NumThreads())
	}
	if err := p0.Close(); err != nil {
		t.Fatal(err)
	}
	var nilPool *ThreadPool
	var zeroPool ThreadPool
	if err := nilPool.Close(); err != nil {
		t.Fatalf("nilPool.Close: %v", err)
	}
	if err := zeroPool.Close(); err != nil {
		t.Fatalf("zeroPool.Close: %v", err)
	}
	if nilPool.NumThreads() != 0 || zeroPool.NumThreads() != 0 {
		t.Fatal("nil/zero pool NumThreads != 0")
	}

	// Attach both stream handle types to a shared 4-thread pool, close the pool FIRST,
	// and verify attached handles keep operating bit-exact via C intrusive refcounting.
	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatalf("NewThreadPool(4): %v", err)
	}
	if pool.NumThreads() != 4 {
		t.Fatalf("pool.NumThreads() = %d, want 4", pool.NumThreads())
	}

	const S = 257
	sCfg := NewStreamConfig(32, S)
	se, err := NewStreamEncoderWithPool(sCfg, pool)
	if err != nil {
		t.Fatalf("NewStreamEncoderWithPool: %v", err)
	}
	registerClose(t, se)
	sd, err := NewStreamDecoderWithPool(sCfg, pool)
	if err != nil {
		t.Fatalf("NewStreamDecoderWithPool: %v", err)
	}
	registerClose(t, sd)

	if se.NumThreads() != 4 || sd.NumThreads() != 4 {
		t.Fatalf("attached NumThreads = (%d,%d), want (4,4)", se.NumThreads(), sd.NumThreads())
	}

	// Close pool while attached codecs remain alive!
	if err := pool.Close(); err != nil {
		t.Fatalf("pool.Close: %v", err)
	}
	if err := pool.Close(); err != nil {
		t.Fatalf("second pool.Close: %v", err)
	}
	if pool.NumThreads() != 0 {
		t.Fatalf("closed pool NumThreads = %d, want 0", pool.NumThreads())
	}

	// Closed or zero pool MUST return ErrClosed even when other arguments are invalid.
	for _, badPool := range []*ThreadPool{pool, &zeroPool} {
		if _, err := NewStreamEncoderWithPool(NewStreamConfig(4, -1), badPool); !errors.Is(err, ErrClosed) {
			t.Fatalf("NewStreamEncoderWithPool(closed) err = %v, want ErrClosed", err)
		}
		if _, err := NewStreamDecoderWithPool(NewStreamConfig(4, -1), badPool); !errors.Is(err, ErrClosed) {
			t.Fatalf("NewStreamDecoderWithPool(closed) err = %v, want ErrClosed", err)
		}
	}

	// Verify attached stream handles still run bit-exact AFTER pool.Close()!
	src := make([][]byte, 12)
	for seq := uint64(0); seq < 12; seq++ {
		src[seq] = makePatternPacket(seq+1100, S)
		if err := se.AddSourcePacket(seq, src[seq]); err != nil {
			t.Fatal(err)
		}
		if seq != 3 && seq != 7 {
			if err := sd.AddSourcePacket(seq, src[seq]); err != nil {
				t.Fatal(err)
			}
		}
	}
	sHdrs, sReps, err := se.EmitRepairBatch(2)
	if err != nil {
		t.Fatal(err)
	}
	if err := sd.AddRepairBatch(sHdrs, sReps); err != nil {
		t.Fatal(err)
	}
	drained, err := sd.DrainRecovered()
	if err != nil || len(drained) != 2 {
		t.Fatalf("post-pool-close stream DrainRecovered len=%d err=%v", len(drained), err)
	}
	for _, rp := range drained {
		if !bytes.Equal(rp.Data, src[rp.Seq]) {
			t.Fatalf("post-pool-close stream mismatch at seq=%d", rp.Seq)
		}
	}

	// Concurrent attachment + mid-flight pool.Close() race stress!
	t.Run("concurrent_borrow_vs_close_race", func(t *testing.T) {
		racePool, err := NewThreadPool(4)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, racePool)

		var wg sync.WaitGroup
		errCh := make(chan error, 32)
		start := make(chan struct{})
		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func(g int) {
				defer wg.Done()
				<-start
				for iter := 0; iter < 8; iter++ {
					if (g+iter)%2 == 0 {
						e2, err := NewStreamEncoderWithPool(NewStreamConfig(16, 32), racePool)
						if err != nil {
							if !errors.Is(err, ErrClosed) {
								errCh <- err
								return
							}
							continue
						}
						if err := e2.Close(); err != nil {
							errCh <- err
							return
						}
					} else {
						d2, err := NewStreamDecoderWithPool(NewStreamConfig(16, 32), racePool)
						if err != nil {
							if !errors.Is(err, ErrClosed) {
								errCh <- err
								return
							}
							continue
						}
						if err := d2.Close(); err != nil {
							errCh <- err
							return
						}
					}
				}
			}(g)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			runtime.Gosched()
			if err := racePool.Close(); err != nil {
				errCh <- err
			}
		}()
		close(start)
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent pool borrow/close error: %v", err)
		}
	})

	// Observable ThreadPool GC finalizer check (observation gated behind -tags serval_test_hooks;
	// surviving copy GC safety verified in all builds).
	t.Run("thread_pool_finalizer", func(t *testing.T) {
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

		var targetID uint64
		var survivingCopy ThreadPool
		var survivingID uint64
		func() {
			p, err := NewThreadPool(2)
			if err != nil {
				t.Fatal(err)
			}
			targetID = p.state.id

			pLive, err := NewThreadPool(2)
			if err != nil {
				t.Fatal(err)
			}
			survivingID = pLive.state.id
			survivingCopy = *pLive
		}()
		registerClose(t, &survivingCopy)

		if finalizerInstrumentationEnabled {
			deadline := time.Now().Add(3 * time.Second)
			for time.Now().Before(deadline) {
				evMu.Lock()
				done := len(eventsByID[targetID]) > 0
				evMu.Unlock()
				if done {
					break
				}
				runtime.GC()
				time.Sleep(10 * time.Millisecond)
			}
			evMu.Lock()
			evs := eventsByID[targetID]
			survEvs := eventsByID[survivingID]
			evMu.Unlock()
			if len(evs) != 1 || evs[0].kind != "ThreadPool" || evs[0].status != StatusOk {
				t.Fatalf("ThreadPool finalize events = %+v, want 1 Ok event", evs)
			}
			if len(survEvs) != 0 {
				t.Fatalf("surviving ThreadPool copy unexpectedly finalized: %+v", survEvs)
			}
		} else {
			runtime.GC()
			runtime.GC()
		}
		if survivingCopy.NumThreads() != 2 {
			t.Fatalf("survivingCopy.NumThreads() = %d, want 2", survivingCopy.NumThreads())
		}
	})
}

func TestMode2CompactShortAndRelativeFraming(t *testing.T) {
	if StreamFrameSource.String() != "Source" || StreamFrameRepair.String() != "Repair" ||
		StreamFrameKind(99).String() == "" {
		t.Fatal("StreamFrameKind.String mismatch")
	}

	// Helper to emit a genuine repair header & payload from StreamEncoder and
	// verify a decoded RepairHeader recovers the erased source packet on StreamDecoder.
	emitReal := func(t *testing.T, cfg StreamConfig, startSeq uint64, count uint64, dropIdx uint64) (RepairHeader, []byte, [][]byte) {
		t.Helper()
		enc, err := NewStreamEncoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		truth := make([][]byte, count)
		for i := uint64(0); i < count; i++ {
			truth[i] = makePatternPacket(startSeq+i+500, cfg.PacketBytes)
			if err := enc.AddSourcePacket(startSeq+i, truth[i]); err != nil {
				t.Fatal(err)
			}
		}
		hdr, rep, err := enc.EmitRepair()
		if err != nil {
			t.Fatal(err)
		}
		return hdr, rep, truth
	}

	verifyDecoderRecovers := func(t *testing.T, cfg StreamConfig, startSeq uint64, truth [][]byte, dropIdx uint64, hdr RepairHeader, rep []byte) {
		t.Helper()
		dec, err := NewStreamDecoder(cfg)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, dec)
		for i := uint64(0); i < uint64(len(truth)); i++ {
			if i == dropIdx {
				continue
			}
			if err := dec.AddSourcePacket(startSeq+i, truth[i]); err != nil {
				t.Fatal(err)
			}
		}
		if err := dec.AddRepairPacket(hdr, rep); err != nil {
			t.Fatalf("StreamDecoder rejected framed RepairHeader %+v: %v", hdr, err)
		}
		got, ok, err := dec.PopRecovered()
		if err != nil || !ok || got.Seq != startSeq+dropIdx || !bytes.Equal(got.Data, truth[dropIdx]) {
			t.Fatalf("recovery mismatch: ok=%v seq=%d wantSeq=%d err=%v", ok, got.Seq, startSeq+dropIdx, err)
		}
	}

	// Emit genuine headers across GF16 tiny (W=64), GF16 wide (W=257), GF32 (W=64),
	// and across the 32,768 sequence rollover!
	cfgGF16Small := NewStreamConfig(64, 137).WithParityField(StreamParityGF16).WithKeySeed(0x1111)
	hdrGF16Low, repGF16Low, truthGF16Low := emitReal(t, cfgGF16Small, 0, 16, 5)
	hdrGF16Roll, repGF16Roll, truthGF16Roll := emitReal(t, cfgGF16Small, 32760, 16, 10)

	cfgGF16Wide := NewStreamConfig(512, 65).WithParityField(StreamParityGF16).WithKeySeed(0x2222)
	hdrGF16Wide, repGF16Wide, truthGF16Wide := emitReal(t, cfgGF16Wide, 100, 257, 130)

	cfgGF32 := NewStreamConfig(64, 137).WithParityField(StreamParityGF32).WithKeySeed(0x3333)
	hdrGF32, repGF32, truthGF32 := emitReal(t, cfgGF32, 32762, 16, 7)

	for _, h := range []RepairHeader{hdrGF16Low, hdrGF16Roll, hdrGF16Wide, hdrGF32} {
		if !h.IsCanonicalAnchored() {
			t.Fatalf("emitted header %+v reported IsCanonicalAnchored() = false", h)
		}
	}
	// Non-anchored valid GF16 header (repair_coord = 100 < 32768, outside window [0, 16)):
	// IsCanonicalAnchored == false; rejected by M2-R and F2, accepted by M2-Var and F1 via 0xC0 escape!
	nonAnchored := RepairHeader{WinStart: 0, WinEndExclusive: 16, RepairCoord: 100}
	if nonAnchored.IsCanonicalAnchored() {
		t.Fatal("non-anchored header reported IsCanonicalAnchored() = true")
	}
	if nonAnchored.RelativeSize() != 0 || StreamRelativeFrameRepairSize(nonAnchored) != 0 {
		t.Fatal("non-anchored header must be rejected by M2-R / F2 relative sizing")
	}
	if _, err := nonAnchored.MarshalRelative(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("M2-R MarshalRelative(non-anchored) err = %v, want ErrInvalidArgument", err)
	}
	if _, err := MarshalStreamRelativeRepair(nonAnchored); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("F2 MarshalStreamRelativeRepair(non-anchored) err = %v, want ErrInvalidArgument", err)
	}
	if naCompact, err := nonAnchored.MarshalCompact(); err != nil {
		t.Fatalf("M2-Var MarshalCompact(non-anchored) failed: %v", err)
	} else if gotNA, nNA, err := UnmarshalRepairHeaderCompact(naCompact); err != nil || nNA != len(naCompact) || gotNA != nonAnchored {
		t.Fatalf("M2-Var UnmarshalCompact(non-anchored) = (%+v, %d, %v)", gotNA, nNA, err)
	}
	if naShort, err := MarshalStreamShortRepair(nonAnchored); err != nil {
		t.Fatalf("F1 MarshalStreamShortRepair(non-anchored) failed: %v", err)
	} else if gotFR, nFR, err := UnmarshalStreamShortFrame(naShort); err != nil || nFR != len(naShort) || gotFR.Kind != StreamFrameRepair || gotFR.Repair != nonAnchored {
		t.Fatalf("F1 UnmarshalStreamShortFrame(non-anchored) = (%+v, %d, %v)", gotFR, nFR, err)
	}

	// Short GF16 headers at 3-byte (0xC8 -> 7 B) and 4-byte (0xC9 -> 8 B) win_start widths.
	hdrGF16Seq70K, repGF16Seq70K, truthGF16Seq70K := emitReal(t, cfgGF16Small, 70000, 16, 4)
	hdrGF16Seq20M, repGF16Seq20M, truthGF16Seq20M := emitReal(t, cfgGF16Small, 1<<24, 16, 6)

	// 1. M2-Var RepairHeader Compact (8..14 B) & StreamCompactFrame (5/7/9 B src, 8..14 B rep).
	t.Run("m2_var_compact_header_and_frame", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			cfg   StreamConfig
			start uint64
			drop  uint64
			hdr   RepairHeader
			rep   []byte
			truth [][]byte
		}{
			{"gf16_low", cfgGF16Small, 0, 5, hdrGF16Low, repGF16Low, truthGF16Low},
			{"gf16_roll", cfgGF16Small, 32760, 10, hdrGF16Roll, repGF16Roll, truthGF16Roll},
			{"gf16_wide", cfgGF16Wide, 100, 130, hdrGF16Wide, repGF16Wide, truthGF16Wide},
			{"gf32", cfgGF32, 32762, 7, hdrGF32, repGF32, truthGF32},
		} {
			sz := tc.hdr.CompactSize()
			if sz < StreamHeaderCompactMinBytes || sz > StreamHeaderCompactMaxBytes {
				t.Fatalf("%s CompactSize = %d out of [%d,%d]", tc.name, sz, StreamHeaderCompactMinBytes, StreamHeaderCompactMaxBytes)
			}
			wire, err := tc.hdr.MarshalCompact()
			if err != nil || len(wire) != sz {
				t.Fatalf("%s MarshalCompact len=%d want=%d err=%v", tc.name, len(wire), sz, err)
			}
			got, consumed, err := UnmarshalRepairHeaderCompact(append(wire, 0xEE))
			if err != nil || consumed != sz {
				t.Fatalf("%s UnmarshalRepairHeaderCompact consumed=%d err=%v", tc.name, consumed, err)
			}
			want := tc.hdr
			want.RepairSeq = 0
			if got != want {
				t.Fatalf("%s compact mismatch: got=%+v want=%+v", tc.name, got, want)
			}
			verifyDecoderRecovers(t, tc.cfg, tc.start, tc.truth, tc.drop, got, tc.rep)

			// Multiplexed StreamCompactFrame repair.
			fWire, err := MarshalStreamCompactRepair(tc.hdr)
			if err != nil || len(fWire) != sz {
				t.Fatalf("%s MarshalStreamCompactRepair len=%d want=%d err=%v", tc.name, len(fWire), sz, err)
			}
			if pSz := StreamCompactFrameSizeFromPrefix(fWire); pSz != len(fWire) {
				t.Fatalf("%s StreamCompactFrameSizeFromPrefix = %d, want %d", tc.name, pSz, len(fWire))
			}
			frame, fConsumed, err := UnmarshalStreamCompactFrame(fWire)
			if err != nil || fConsumed != len(fWire) || frame.Kind != StreamFrameRepair || frame.Repair != want {
				t.Fatalf("%s UnmarshalStreamCompactFrame = (%+v, %d, %v)", tc.name, frame, fConsumed, err)
			}
		}

		// Multiplexed source sequence width boundaries (5/7/9 B) + rejection of > kStreamMaxSequence.
		srcSeqCases := []struct {
			seq     uint64
			wantLen int
		}{
			{0, 5},
			{0xFFFFFFFF, 5},
			{0x100000000, 7},
			{(1 << 48) - 1, 7},
			{1 << 48, 9},
			{testStreamMaxSequence, 9},
		}
		for _, tc := range srcSeqCases {
			if sz := StreamCompactFrameSourceSize(tc.seq); sz != tc.wantLen {
				t.Fatalf("StreamCompactFrameSourceSize(%#x) = %d, want %d", tc.seq, sz, tc.wantLen)
			}
			wire, err := MarshalStreamCompactSource(tc.seq)
			if err != nil || len(wire) != tc.wantLen {
				t.Fatalf("MarshalStreamCompactSource(%#x) len=%d err=%v", tc.seq, len(wire), err)
			}
			if pSz := StreamCompactFrameSizeFromPrefix(wire[:1]); pSz != tc.wantLen {
				t.Fatalf("StreamCompactFrameSizeFromPrefix(1B, %#x) = %d, want %d", tc.seq, pSz, tc.wantLen)
			}
			fr, consumed, err := UnmarshalStreamCompactFrame(wire)
			if err != nil || consumed != tc.wantLen || fr.Kind != StreamFrameSource || fr.SourceSeq != tc.seq {
				t.Fatalf("UnmarshalStreamCompactFrame(src %#x) = (%+v, %d, %v)", tc.seq, fr, consumed, err)
			}
		}
		if StreamCompactFrameSourceSize(math.MaxUint64) != 0 {
			t.Fatal("expected 0 compact source size for UINT64_MAX")
		}
		if _, err := MarshalStreamCompactSource(math.MaxUint64); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("MarshalStreamCompactSource(UINT64_MAX) err = %v, want ErrInvalidArgument", err)
		}
		if _, _, err := UnmarshalRepairHeaderCompact(nil); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("UnmarshalRepairHeaderCompact(nil) err = %v, want ErrInvalidSize", err)
		}
	})

	// 2. M2-R Relative RepairHeader (6 B GF16 / 7 B GF32).
	t.Run("m2_r_relative_header", func(t *testing.T) {
		if hdrGF16Roll.RelativeSize() != StreamHeaderRelativeGF16Bytes {
			t.Fatalf("GF16 RelativeSize = %d, want %d", hdrGF16Roll.RelativeSize(), StreamHeaderRelativeGF16Bytes)
		}
		if hdrGF32.RelativeSize() != StreamHeaderRelativeGF32Bytes {
			t.Fatalf("GF32 RelativeSize = %d, want %d", hdrGF32.RelativeSize(), StreamHeaderRelativeGF32Bytes)
		}
		w16, err := hdrGF16Roll.MarshalRelative()
		if err != nil || len(w16) != StreamHeaderRelativeGF16Bytes {
			t.Fatalf("GF16 MarshalRelative len=%d err=%v", len(w16), err)
		}
		got16, c16, err := UnmarshalRepairHeaderRelative(w16, 32700, 32900)
		want16 := hdrGF16Roll
		want16.RepairSeq = 0
		if err != nil || c16 != len(w16) || got16 != want16 {
			t.Fatalf("GF16 UnmarshalRelative = (%+v, %d, %v), want %+v", got16, c16, err, want16)
		}
		verifyDecoderRecovers(t, cfgGF16Small, 32760, truthGF16Roll, 10, got16, repGF16Roll)

		w32, err := hdrGF32.MarshalRelative()
		if err != nil || len(w32) != StreamHeaderRelativeGF32Bytes {
			t.Fatalf("GF32 MarshalRelative len=%d err=%v", len(w32), err)
		}
		got32, c32, err := UnmarshalRepairHeaderRelative(w32, 32700, 32900)
		want32 := hdrGF32
		want32.RepairSeq = 0
		if err != nil || c32 != len(w32) || got32 != want32 {
			t.Fatalf("GF32 UnmarshalRelative = (%+v, %d, %v), want %+v", got32, c32, err, want32)
		}
		verifyDecoderRecovers(t, cfgGF32, 32762, truthGF32, 7, got32, repGF32)

		// Span >= StreamHeaderRelativeMaxSpan (262,144) rejected!
		if _, _, err := UnmarshalRepairHeaderRelative(w16, 0, StreamHeaderRelativeMaxSpan); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("UnmarshalRelative(oversized span) err = %v, want ErrInvalidArgument", err)
		}
		if _, _, err := UnmarshalRepairHeaderRelative(w16[:5], 32700, 32900); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("UnmarshalRelative(short) err = %v, want ErrInvalidSize", err)
		}
	})

	// 3. F1 StreamShortFrame (stateless absolute: 2/3/4/5/7/9 B src, 6..14 B rep).
	t.Run("f1_short_frame", func(t *testing.T) {
		shortSrcCases := []struct {
			seq     uint64
			wantLen int
		}{
			{0, 2},
			{255, 2},
			{256, 3},
			{65535, 3},
			{65536, 4},
			{0xFFFFFF, 4},
			{0x1000000, 5},
			{0xFFFFFFFF, 5},
			{0x100000000, 7},
			{(1 << 48) - 1, 7},
			{1 << 48, 9},
			{testStreamMaxSequence, 9},
		}
		for _, tc := range shortSrcCases {
			if sz := StreamShortFrameSourceSize(tc.seq); sz != tc.wantLen {
				t.Fatalf("StreamShortFrameSourceSize(%#x) = %d, want %d", tc.seq, sz, tc.wantLen)
			}
			wire, err := MarshalStreamShortSource(tc.seq)
			if err != nil || len(wire) != tc.wantLen {
				t.Fatalf("MarshalStreamShortSource(%#x) len=%d err=%v", tc.seq, len(wire), err)
			}
			if pSz := StreamShortFrameSizeFromPrefix(wire[:1]); pSz != tc.wantLen {
				t.Fatalf("StreamShortFrameSizeFromPrefix(1B, %#x) = %d, want %d", tc.seq, pSz, tc.wantLen)
			}
			fr, consumed, err := UnmarshalStreamShortFrame(wire)
			if err != nil || consumed != tc.wantLen || fr.Kind != StreamFrameSource || fr.SourceSeq != tc.seq {
				t.Fatalf("UnmarshalStreamShortFrame(src %#x) = (%+v, %d, %v)", tc.seq, fr, consumed, err)
			}
		}

		// Short GF16 repairs across all 3 F1 width tags: 0xC7 (6 B, win_start <= 65535),
		// 0xC8 (7 B, <= 2^24-1), 0xC9 (8 B, <= 2^32-1), plus fallback M2-Var (W=257 GF16, GF32).
		if sz := StreamShortFrameRepairSize(hdrGF16Low); sz != StreamFrameShortMinRepairBytes {
			t.Fatalf("F1 low GF16 repair size = %d, want %d", sz, StreamFrameShortMinRepairBytes)
		}
		for _, tc := range []struct {
			name    string
			cfg     StreamConfig
			start   uint64
			drop    uint64
			hdr     RepairHeader
			rep     []byte
			truth   [][]byte
			wantLen int
		}{
			{"gf16_low_6B", cfgGF16Small, 0, 5, hdrGF16Low, repGF16Low, truthGF16Low, 6},
			{"gf16_roll_6B", cfgGF16Small, 32760, 10, hdrGF16Roll, repGF16Roll, truthGF16Roll, 6},
			{"gf16_70k_7B", cfgGF16Small, 70000, 4, hdrGF16Seq70K, repGF16Seq70K, truthGF16Seq70K, 7},
			{"gf16_16M_8B", cfgGF16Small, 1 << 24, 6, hdrGF16Seq20M, repGF16Seq20M, truthGF16Seq20M, 8},
			{"gf16_wide_fallback", cfgGF16Wide, 100, 130, hdrGF16Wide, repGF16Wide, truthGF16Wide, hdrGF16Wide.CompactSize()},
			{"gf32_fallback", cfgGF32, 32762, 7, hdrGF32, repGF32, truthGF32, hdrGF32.CompactSize()},
		} {
			sz := StreamShortFrameRepairSize(tc.hdr)
			if sz != tc.wantLen {
				t.Fatalf("%s StreamShortFrameRepairSize = %d, want %d", tc.name, sz, tc.wantLen)
			}
			wire, err := MarshalStreamShortRepair(tc.hdr)
			if err != nil || len(wire) != sz {
				t.Fatalf("%s MarshalStreamShortRepair len=%d want=%d err=%v", tc.name, len(wire), sz, err)
			}
			if pSz := StreamShortFrameSizeFromPrefix(wire); pSz != sz {
				t.Fatalf("%s StreamShortFrameSizeFromPrefix = %d, want %d", tc.name, pSz, sz)
			}
			fr, consumed, err := UnmarshalStreamShortFrame(wire)
			want := tc.hdr
			want.RepairSeq = 0
			if err != nil || consumed != sz || fr.Kind != StreamFrameRepair || fr.Repair != want {
				t.Fatalf("%s UnmarshalStreamShortFrame = (%+v, %d, %v)", tc.name, fr, consumed, err)
			}
			verifyDecoderRecovers(t, tc.cfg, tc.start, tc.truth, tc.drop, fr.Repair, tc.rep)
		}
	})

	// 4. F2 StreamRelativeFrame (authenticated relative: 2 B src, 5/6/7 B rep).
	t.Run("f2_relative_frame", func(t *testing.T) {
		if StreamRelativeFrameSourceSize(32767) != StreamFrameRelativeSourceBytes ||
			StreamRelativeFrameSourceSize(math.MaxUint64) != 0 {
			t.Fatal("StreamRelativeFrameSourceSize mismatch")
		}
		for _, seq := range []uint64{0, 32767, 32768, 32775} {
			wire, err := MarshalStreamRelativeSource(seq)
			if err != nil || len(wire) != StreamFrameRelativeSourceBytes {
				t.Fatalf("MarshalStreamRelativeSource(%d) len=%d err=%v", seq, len(wire), err)
			}
			if pSz := StreamRelativeFrameSizeFromPrefix(wire[:1]); pSz != StreamFrameRelativeSourceBytes {
				t.Fatalf("F2 1-byte source prefix = %d, want %d", pSz, StreamFrameRelativeSourceBytes)
			}
			minS := uint64(0)
			if seq > 100 {
				minS = seq - 100
			}
			fr, consumed, err := UnmarshalStreamRelativeFrame(wire, minS, seq+100)
			if err != nil || consumed != 2 || fr.Kind != StreamFrameSource || fr.SourceSeq != seq {
				t.Fatalf("UnmarshalStreamRelativeFrame(src %d) = (%+v, %d, %v)", seq, fr, consumed, err)
			}
		}

		for _, tc := range []struct {
			name    string
			cfg     StreamConfig
			start   uint64
			drop    uint64
			hdr     RepairHeader
			rep     []byte
			truth   [][]byte
			wantLen int
			minSeq  uint64
			maxSeq  uint64
		}{
			{"tiny_gf16_5B", cfgGF16Small, 32760, 10, hdrGF16Roll, repGF16Roll, truthGF16Roll, StreamFrameRelativeTinyGF16Bytes, 32700, 32900},
			{"full_gf16_6B", cfgGF16Wide, 100, 130, hdrGF16Wide, repGF16Wide, truthGF16Wide, StreamFrameRelativeFullGF16Bytes, 50, 500},
			{"full_gf32_7B", cfgGF32, 32762, 7, hdrGF32, repGF32, truthGF32, StreamFrameRelativeFullGF32Bytes, 32700, 32900},
		} {
			if sz := StreamRelativeFrameRepairSize(tc.hdr); sz != tc.wantLen {
				t.Fatalf("%s StreamRelativeFrameRepairSize = %d, want %d", tc.name, sz, tc.wantLen)
			}
			wire, err := MarshalStreamRelativeRepair(tc.hdr)
			if err != nil || len(wire) != tc.wantLen {
				t.Fatalf("%s MarshalStreamRelativeRepair len=%d want=%d err=%v", tc.name, len(wire), tc.wantLen, err)
			}
			if pSz := StreamRelativeFrameSizeFromPrefix(wire[:1]); pSz != tc.wantLen {
				t.Fatalf("%s F2 1-byte prefix size = %d, want %d", tc.name, pSz, tc.wantLen)
			}
			fr, consumed, err := UnmarshalStreamRelativeFrame(wire, tc.minSeq, tc.maxSeq)
			want := tc.hdr
			want.RepairSeq = 0
			if err != nil || consumed != tc.wantLen || fr.Kind != StreamFrameRepair || fr.Repair != want {
				t.Fatalf("%s UnmarshalStreamRelativeFrame = (%+v, %d, %v)", tc.name, fr, consumed, err)
			}
			verifyDecoderRecovers(t, tc.cfg, tc.start, tc.truth, tc.drop, fr.Repair, tc.rep)
		}

		// Span >= StreamFrameRelativeMaxSpan (32,768) or inverted interval rejected!
		srcWire, _ := MarshalStreamRelativeSource(100)
		if _, _, err := UnmarshalStreamRelativeFrame(srcWire, 0, StreamFrameRelativeMaxSpan); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("F2 oversized span err = %v, want ErrInvalidArgument", err)
		}
		if _, _, err := UnmarshalStreamRelativeFrame(srcWire, 200, 100); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("F2 inverted interval err = %v, want ErrInvalidArgument", err)
		}
		if _, _, err := UnmarshalStreamRelativeFrame(nil, 0, 100); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("F2 empty slice err = %v, want ErrInvalidSize", err)
		}
	})
}

func TestStreamDecoderVerifyWireConsistency(t *testing.T) {
	// Nil and zero-value handles MUST return ErrClosed cleanly.
	var nilSD *StreamDecoder
	var zeroSD StreamDecoder
	for _, tc := range []struct {
		name string
		dec  *StreamDecoder
	}{
		{"nil", nilSD},
		{"zero", &zeroSD},
	} {
		if err := tc.dec.SetVerifyWireConsistency(true); !errors.Is(err, ErrClosed) {
			t.Fatalf("%s SetVerifyWireConsistency(true) err = %v, want ErrClosed", tc.name, err)
		}
		if err := tc.dec.SetVerifyWireConsistency(false); !errors.Is(err, ErrClosed) {
			t.Fatalf("%s SetVerifyWireConsistency(false) err = %v, want ErrClosed", tc.name, err)
		}
		if enabled, err := tc.dec.VerifyWireConsistency(); enabled || !errors.Is(err, ErrClosed) {
			t.Fatalf("%s VerifyWireConsistency() = (%v, %v), want (false, ErrClosed)", tc.name, enabled, err)
		}
	}

	pool, err := NewThreadPool(2)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, pool)

	// Behavioral verification across GF16 & GF32 (both private and shared-pool decoders):
	// default false (trust-transport fast-path dropping redundant all-known repairs,
	// retained duplicate sources [1A], duplicate active repairs & same-coord dups [3A],
	// while keeping header/size & odd-S zero-padding checks fail-closed and bit-exact
	// recovery intact), opt-in true (strict algebraic rejection across all paths),
	// mid-stream toggle, and persistence across Reset(nil), Reset(&newCfg), and failed Reset(&badCfg).
	for _, tc := range []struct {
		name    string
		field   StreamParityField
		usePool bool
	}{
		{"gf16_private", StreamParityGF16, false},
		{"gf32_shared_pool", StreamParityGF32, true},
	} {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			const S = 65
			cfg := NewStreamConfig(32, S).WithParityField(tc.field).WithKeySeed(0x4242)
			enc, err := NewStreamEncoder(cfg)
			if err != nil {
				t.Fatal(err)
			}
			registerClose(t, enc)

			var dec *StreamDecoder
			if tc.usePool {
				dec, err = NewStreamDecoderWithPool(cfg, pool)
			} else {
				dec, err = NewStreamDecoder(cfg)
			}
			if err != nil {
				t.Fatal(err)
			}
			registerClose(t, dec)

			// Default MUST be false (trust transport).
			if enabled, err := dec.VerifyWireConsistency(); err != nil || enabled {
				t.Fatalf("default VerifyWireConsistency = (%v, %v), want (false, nil)", enabled, err)
			}

			src := make([][]byte, 8)
			for seq := uint64(0); seq < 8; seq++ {
				src[seq] = makePatternPacket(seq+900, S)
				if err := enc.AddSourcePacket(seq, src[seq]); err != nil {
					t.Fatal(err)
				}
				if err := dec.AddSourcePacket(seq, src[seq]); err != nil {
					t.Fatal(err)
				}
			}
			hdr, validRep, err := enc.EmitRepair()
			if err != nil {
				t.Fatal(err)
			}
			corruptRep := append([]byte(nil), validRep...)
			corruptRep[0] ^= 0xFF
			corruptSrc0 := append([]byte(nil), src[0]...)
			corruptSrc0[0] ^= 0xFF

			// 1. Default trust-transport mode:
			//    - Redundant all-known repair drops in O(1).
			//    - Retained duplicate source [1A] drops in O(1) without mutating stored data or stats.
			//    - Structurally invalid headers and wrong lengths are STILL rejected!
			if err := dec.AddRepairPacket(hdr, corruptRep); err != nil {
				t.Fatalf("default trust-transport corrupted degree-0 err = %v, want nil", err)
			}
			statsBefore, err := dec.Stats()
			if err != nil {
				t.Fatal(err)
			}
			if err := dec.AddSourcePacket(0, corruptSrc0); err != nil {
				t.Fatalf("default trust-transport conflicting dup source [1A] err = %v, want nil", err)
			}
			statsAfter, err := dec.Stats()
			if err != nil {
				t.Fatal(err)
			}
			if statsAfter.SourceReceived != statsBefore.SourceReceived {
				t.Fatalf("default dup source bumped SourceReceived %d -> %d",
					statsBefore.SourceReceived, statsAfter.SourceReceived)
			}
			gotSrc0, err := dec.SourcePacket(0)
			if err != nil || !bytes.Equal(gotSrc0, src[0]) {
				t.Fatalf("default dup source mutated retained seq 0: err=%v", err)
			}
			badHdr := hdr
			badHdr.Reserved = 1
			if err := dec.AddRepairPacket(badHdr, validRep); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("default mode malformed header err = %v, want ErrInvalidArgument", err)
			}
			if err := dec.AddRepairPacket(hdr, validRep[:len(validRep)-1]); !errors.Is(err, ErrInvalidSize) {
				t.Fatalf("default mode short payload err = %v, want ErrInvalidSize", err)
			}
			// Always-on empty-window zero-payload check EVEN in default false mode.
			emptyHdr := hdr
			emptyHdr.WinStart = 0
			emptyHdr.WinEndExclusive = 0
			emptyZeroRep := make([]byte, len(validRep))
			emptyNonZeroRep := make([]byte, len(validRep))
			emptyNonZeroRep[0] = 1
			if err := dec.AddRepairPacket(emptyHdr, emptyZeroRep); err != nil {
				t.Fatalf("default mode empty-window zero payload err = %v, want nil", err)
			}
			if err := dec.AddRepairPacket(emptyHdr, emptyNonZeroRep); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("default mode empty-window non-zero payload err = %v, want ErrInvalidArgument", err)
			}

			// 1b. Always-on odd-S zero-padding fail-closed check EVEN in default false mode,
			//     plus [3A] duplicate active repair O(1) drop on a 2-erasure window!
			for seq := uint64(8); seq < 12; seq++ {
				p := makePatternPacket(seq+900, S)
				if err := enc.AddSourcePacket(seq, p); err != nil {
					t.Fatal(err)
				}
				if seq != 9 {
					if err := dec.AddSourcePacket(seq, p); err != nil {
						t.Fatal(err)
					}
				}
			}
			padHdr, padRep, err := enc.EmitRepair()
			if err != nil {
				t.Fatal(err)
			}
			// Corrupt trailing symbol bytes on odd S=65 so recovered source fails padding-zero check.
			badPadRep := append([]byte(nil), padRep...)
			badPadRep[len(badPadRep)-1] ^= 0xFF
			if err := dec.AddRepairPacket(padHdr, badPadRep); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("default mode odd-S corrupted padding err = %v, want ErrInvalidArgument", err)
			}
			// Honest repair must still recover seq 9 bit-exact after the fail-closed rejection.
			if err := dec.AddRepairPacket(padHdr, padRep); err != nil {
				t.Fatalf("default mode honest recovery after padding reject: %v", err)
			}
			got9, ok9, err := dec.PopRecovered()
			if err != nil || !ok9 || got9.Seq != 9 || !bytes.Equal(got9.Data, makePatternPacket(909, S)) {
				t.Fatalf("default mode seq 9 recovery mismatch: ok=%v seq=%d err=%v", ok9, got9.Seq, err)
			}

			// [3A] Duplicate active repair (same header) in default false mode.
			for seq := uint64(12); seq < 16; seq++ {
				p := makePatternPacket(seq+900, S)
				if err := enc.AddSourcePacket(seq, p); err != nil {
					t.Fatal(err)
				}
				if seq != 13 && seq != 14 {
					if err := dec.AddSourcePacket(seq, p); err != nil {
						t.Fatal(err)
					}
				}
			}
			dupActHdr0, dupActRep0, err := enc.EmitRepair()
			if err != nil {
				t.Fatal(err)
			}
			dupActHdr1, dupActRep1, err := enc.EmitRepair()
			if err != nil {
				t.Fatal(err)
			}
			if err := dec.AddRepairPacket(dupActHdr0, dupActRep0); err != nil {
				t.Fatalf("default mode active repair 0: %v", err)
			}
			if dec.ActiveEquationCount() != 1 {
				t.Fatalf("expected 1 active equation, got %d", dec.ActiveEquationCount())
			}
			corruptDupAct0 := append([]byte(nil), dupActRep0...)
			corruptDupAct0[0] ^= 0xFF
			if err := dec.AddRepairPacket(dupActHdr0, corruptDupAct0); err != nil {
				t.Fatalf("default mode dup active repair [3A] err = %v, want nil", err)
			}
			if dec.ActiveEquationCount() != 1 {
				t.Fatalf("default dup active repair altered ActiveEquationCount = %d, want 1", dec.ActiveEquationCount())
			}
			if err := dec.AddRepairPacket(dupActHdr1, dupActRep1); err != nil {
				t.Fatalf("default mode active repair 1: %v", err)
			}
			recPair, err := dec.DrainRecovered()
			if err != nil || len(recPair) != 2 ||
				recPair[0].Seq != 13 || !bytes.Equal(recPair[0].Data, makePatternPacket(913, S)) ||
				recPair[1].Seq != 14 || !bytes.Equal(recPair[1].Data, makePatternPacket(914, S)) {
				t.Fatalf("default mode [3A] recovery mismatch: len=%d err=%v", len(recPair), err)
			}

			// 2. Enable opt-in strict verification: corrupted degree-0, conflicting dup source [1A],
			//    and corrupted dup active repair [3A] are all rejected with ErrInvalidArgument,
			//    while valid inputs & true erasure recovery succeed bit-exact!
			if err := dec.SetVerifyWireConsistency(true); err != nil {
				t.Fatalf("SetVerifyWireConsistency(true): %v", err)
			}
			if enabled, err := dec.VerifyWireConsistency(); err != nil || !enabled {
				t.Fatalf("VerifyWireConsistency after enable = (%v, %v), want (true, nil)", enabled, err)
			}
			if err := dec.AddRepairPacket(hdr, corruptRep); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("strict mode corrupted degree-0 repair err = %v, want ErrInvalidArgument", err)
			}
			if err := dec.AddRepairPacket(hdr, validRep); err != nil {
				t.Fatalf("strict mode valid degree-0 repair err = %v, want nil", err)
			}
			if err := dec.AddSourcePacket(0, corruptSrc0); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("strict mode conflicting dup source [1A] err = %v, want ErrInvalidArgument", err)
			}
			if err := dec.AddSourcePacket(0, src[0]); err != nil {
				t.Fatalf("strict mode identical dup source [1A] err = %v, want nil", err)
			}

			// 3. Real erasure recovery & strict [3A] duplicate active repair rejection!
			for seq := uint64(16); seq < 20; seq++ {
				p := makePatternPacket(seq+900, S)
				if err := enc.AddSourcePacket(seq, p); err != nil {
					t.Fatal(err)
				}
				if seq != 17 && seq != 18 {
					if err := dec.AddSourcePacket(seq, p); err != nil {
						t.Fatal(err)
					}
				}
			}
			strictHdr0, strictRep0, err := enc.EmitRepair()
			if err != nil {
				t.Fatal(err)
			}
			strictHdr1, strictRep1, err := enc.EmitRepair()
			if err != nil {
				t.Fatal(err)
			}
			if err := dec.AddRepairPacket(strictHdr0, strictRep0); err != nil {
				t.Fatalf("strict mode active repair 0: %v", err)
			}
			corruptStrict0 := append([]byte(nil), strictRep0...)
			corruptStrict0[0] ^= 0xFF
			if err := dec.AddRepairPacket(strictHdr0, corruptStrict0); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("strict mode dup active repair [3A] err = %v, want ErrInvalidArgument", err)
			}
			if err := dec.AddRepairPacket(strictHdr1, strictRep1); err != nil {
				t.Fatalf("strict-mode erasure repair 1 err = %v", err)
			}
			strictRec, err := dec.DrainRecovered()
			if err != nil || len(strictRec) != 2 ||
				strictRec[0].Seq != 17 || !bytes.Equal(strictRec[0].Data, makePatternPacket(917, S)) ||
				strictRec[1].Seq != 18 || !bytes.Equal(strictRec[1].Data, makePatternPacket(918, S)) {
				t.Fatalf("strict-mode recovery mismatch: len=%d err=%v", len(strictRec), err)
			}

			// 4. Mid-stream toggle back to false restores trust-transport drop immediately!
			if err := dec.SetVerifyWireConsistency(false); err != nil {
				t.Fatalf("SetVerifyWireConsistency(false): %v", err)
			}
			if enabled, err := dec.VerifyWireConsistency(); err != nil || enabled {
				t.Fatalf("VerifyWireConsistency after disable = (%v, %v), want (false, nil)", enabled, err)
			}
			if err := dec.AddRepairPacket(hdr, corruptRep); err != nil {
				t.Fatalf("restored default mode corrupted degree-0 err = %v, want nil", err)
			}
			if err := dec.AddSourcePacket(0, corruptSrc0); err != nil {
				t.Fatalf("restored default mode conflicting dup source err = %v, want nil", err)
			}

			// 5. Persistence of true across Reset(nil), failed Reset(&badCfg), and Reset(&newCfg)!
			if err := dec.SetVerifyWireConsistency(true); err != nil {
				t.Fatal(err)
			}
			if err := dec.Reset(nil); err != nil {
				t.Fatalf("Reset(nil): %v", err)
			}
			if enabled, err := dec.VerifyWireConsistency(); err != nil || !enabled {
				t.Fatalf("after Reset(nil): (%v, %v), want (true, nil)", enabled, err)
			}
			badCfg := NewStreamConfig(4, S) // W < 16
			if err := dec.Reset(&badCfg); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("Reset(badCfg) err = %v, want ErrInvalidArgument", err)
			}
			if enabled, err := dec.VerifyWireConsistency(); err != nil || !enabled {
				t.Fatalf("after failed Reset: (%v, %v), want (true, nil)", enabled, err)
			}
			newCfg := NewStreamConfig(64, S).WithParityField(tc.field).WithKeySeed(0x4242).WithNumThreads(2)
			if err := dec.Reset(&newCfg); err != nil {
				t.Fatalf("Reset(newCfg): %v", err)
			}
			if enabled, err := dec.VerifyWireConsistency(); err != nil || !enabled {
				t.Fatalf("after Reset(newCfg): (%v, %v), want (true, nil)", enabled, err)
			}
			// Verify behavioral persistence after Reset(&newCfg).
			for seq := uint64(0); seq < 8; seq++ {
				if err := dec.AddSourcePacket(seq, src[seq]); err != nil {
					t.Fatal(err)
				}
			}
			if err := dec.AddRepairPacket(hdr, corruptRep); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("post-Reset(newCfg) strict mode corrupted degree-0 err = %v, want ErrInvalidArgument", err)
			}
			if err := dec.AddSourcePacket(0, corruptSrc0); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("post-Reset(newCfg) strict mode conflicting dup source err = %v, want ErrInvalidArgument", err)
			}

			// Toggle false persists across Reset(nil).
			if err := dec.SetVerifyWireConsistency(false); err != nil {
				t.Fatal(err)
			}
			if err := dec.Reset(nil); err != nil {
				t.Fatal(err)
			}
			if enabled, err := dec.VerifyWireConsistency(); err != nil || enabled {
				t.Fatalf("after disable+Reset(nil): (%v, %v), want (false, nil)", enabled, err)
			}
		})
	}

	// Zero-alloc hot path & copied-handle concurrent close race stress.
	cfg := NewStreamConfig(32, 32)
	sd, err := NewStreamDecoder(cfg)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, sd)

	if a := testing.AllocsPerRun(50, func() {
		if err := sd.SetVerifyWireConsistency(true); err != nil {
			t.Fatal(err)
		}
		if got, err := sd.VerifyWireConsistency(); err != nil || !got {
			t.Fatalf("got=%v err=%v", got, err)
		}
	}); a != 0 {
		t.Fatalf("Set/VerifyWireConsistency allocated %.1f times/run, want 0", a)
	}

	sdCopy := *sd
	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			h := sd
			if id%2 == 1 {
				h = &sdCopy
			}
			for iter := 0; iter < 20; iter++ {
				if iter == 10 && id == 0 {
					if err := h.Close(); err != nil {
						errCh <- err
						return
					}
					continue
				}
				if err := h.SetVerifyWireConsistency(iter%2 == 0); err != nil && !errors.Is(err, ErrClosed) {
					errCh <- err
					return
				}
				if _, err := h.VerifyWireConsistency(); err != nil && !errors.Is(err, ErrClosed) {
					errCh <- err
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent verify-wire-consistency/close race error: %v", err)
	}
	if err := sd.SetVerifyWireConsistency(false); !errors.Is(err, ErrClosed) {
		t.Fatalf("post-close sd.SetVerifyWireConsistency err = %v, want ErrClosed", err)
	}
	if got, err := sdCopy.VerifyWireConsistency(); got || !errors.Is(err, ErrClosed) {
		t.Fatalf("post-close sdCopy.VerifyWireConsistency = (%v, %v), want (false, ErrClosed)", got, err)
	}
}
