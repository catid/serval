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
	"unsafe"
)

const testStreamMaxSequence uint64 = math.MaxUint64 - 32

func TestHeaderSemanticValidationParity(t *testing.T) {
	// Differential boundary corpus for Mode 1 FountainPacketHeader (a63-6 P2-6).
	t.Run("fountain_header_validation_and_raw_escape_hatch", func(t *testing.T) {
		cases := []struct {
			name    string
			hdr     FountainPacketHeader
			wantOK  bool
			comment string
		}{
			{"all_zeros", FountainPacketHeader{}, false, "K=0 and PayloadBytes=0"},
			{"k_zero", FountainPacketHeader{BlockID: 1, PacketID: 0, K: 0, PayloadBytes: 64}, false, "K=0"},
			{"k_above_max", FountainPacketHeader{BlockID: 1, PacketID: 0, K: FountainMaxK + 1, PayloadBytes: 64}, false, "K>FountainMaxK"},
			{"payload_zero", FountainPacketHeader{BlockID: 1, PacketID: 0, K: 4, PayloadBytes: 0}, false, "S=0"},
			{"k1_src0", FountainPacketHeader{BlockID: 0, PacketID: 0, K: 1, PayloadBytes: 1}, true, "minimum valid"},
			{"k1_max_pid_u32max", FountainPacketHeader{BlockID: 7, PacketID: math.MaxUint32, K: 1, PayloadBytes: 17}, true, "K=1 T=1 allows 0xFFFFFFFF"},
			{"k3_max_valid_pid", FountainPacketHeader{BlockID: 9, PacketID: 0xFFFFFFFE, K: 3, PayloadBytes: 5}, true, "K=3 T=4 last valid coord 0xFFFFFFFF"},
			{"k3_overflow_pid", FountainPacketHeader{BlockID: 9, PacketID: 0xFFFFFFFF, K: 3, PayloadBytes: 5}, false, "K=3 T=4 coord=2^32 overflows"},
			{"k_max_src", FountainPacketHeader{BlockID: 42, PacketID: FountainMaxK - 1, K: FountainMaxK, PayloadBytes: 1409}, true, "K=FountainMaxK source"},
			{"k_max_last_repair", FountainPacketHeader{BlockID: 42, PacketID: 0xFFFFFFFE, K: FountainMaxK, PayloadBytes: 1409}, true, "K=FountainMaxK T=K+1 last valid coord 0xFFFFFFFF"},
			{"k_max_overflow_repair", FountainPacketHeader{BlockID: 42, PacketID: math.MaxUint32, K: FountainMaxK, PayloadBytes: 1409}, false, "K=FountainMaxK T=K+1 0xFFFFFFFF overflows"},
			{"k_pow2_u32max", FountainPacketHeader{BlockID: 42, PacketID: math.MaxUint32, K: 1 << 20, PayloadBytes: 1409}, true, "power-of-two K=T allows 0xFFFFFFFF"},
			{"payload_large_valid", FountainPacketHeader{BlockID: 3, PacketID: 10, K: 16, PayloadBytes: 1 << 20}, true, "1 MiB payload"},
		}
		for _, tc := range cases {
			tc := tc
			t.Run(tc.name, func(t *testing.T) {
				wire := tc.hdr.Encode()
				// Raw unchecked escape hatch must ALWAYS recover exact bytes on >= 16 B buffers.
				rawOut, err := UnmarshalFountainPacketHeaderRaw(wire[:])
				if err != nil || rawOut != tc.hdr {
					t.Fatalf("UnmarshalFountainPacketHeaderRaw = (%+v, %v), want (%+v, nil)", rawOut, err, tc.hdr)
				}

				valErr := tc.hdr.Validate()
				nativeOK := FountainHeaderValidateNative(tc.hdr)
				_, _, cErr := cRoundTripFountainHeader(tc.hdr)
				parsed, parseErr := UnmarshalFountainPacketHeader(wire[:])
				binBytes, marshalErr := tc.hdr.MarshalBinary()

				sentinel := FountainPacketHeader{BlockID: 0xAA, PacketID: 1, K: 2, PayloadBytes: 3}
				unmarshalTarget := sentinel
				unmarshalErr := unmarshalTarget.UnmarshalBinary(wire[:])

				if tc.wantOK {
					if valErr != nil || !nativeOK || cErr != nil || parseErr != nil || marshalErr != nil || unmarshalErr != nil {
						t.Fatalf("valid case rejected (%s): val=%v native=%v c=%v parse=%v marshal=%v unmarshal=%v",
							tc.comment, valErr, nativeOK, cErr, parseErr, marshalErr, unmarshalErr)
					}
					if parsed != tc.hdr || unmarshalTarget != tc.hdr || !bytes.Equal(binBytes, wire[:]) {
						t.Fatalf("round-trip mismatch: parsed=%+v bin=%+v want=%+v", parsed, unmarshalTarget, tc.hdr)
					}
					// Prefix framing accepts > 16 B slice.
					withTrail := append(wire[:], 0xDE, 0xAD, 0xBE, 0xEF)
					pref, err := UnmarshalFountainPacketHeader(withTrail)
					if err != nil || pref != tc.hdr {
						t.Fatalf("prefix UnmarshalFountainPacketHeader = (%+v, %v)", pref, err)
					}
				} else {
					if !errors.Is(valErr, ErrInvalidArgument) {
						t.Fatalf("Validate err = %v, want ErrInvalidArgument", valErr)
					}
					if nativeOK {
						t.Fatalf("FountainHeaderValidateNative unexpectedly returned true")
					}
					if cErr == nil {
						t.Fatalf("cRoundTripFountainHeader unexpectedly succeeded")
					}
					if !errors.Is(parseErr, ErrInvalidArgument) {
						t.Fatalf("UnmarshalFountainPacketHeader err = %v, want ErrInvalidArgument", parseErr)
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

		// Short buffer checks on Raw and checked unmarshalers.
		if _, err := UnmarshalFountainPacketHeaderRaw(make([]byte, FountainHeaderBytes-1)); !errors.Is(err, ErrInvalidSize) {
			t.Fatalf("short Raw err = %v, want ErrInvalidSize", err)
		}
		var zero16 [FountainHeaderBytes]byte
		if _, err := UnmarshalFountainPacketHeader(zero16[:]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("16 zero bytes err = %v, want ErrInvalidArgument", err)
		}
	})

	// Differential boundary corpus for Mode 2 RepairHeader (a63-6 P2-6).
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

	// Attach all 4 handle types to a shared 4-thread pool, close the pool FIRST,
	// and verify attached handles keep operating bit-exact via C intrusive refcounting.
	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatalf("NewThreadPool(4): %v", err)
	}
	if pool.NumThreads() != 4 {
		t.Fatalf("pool.NumThreads() = %d, want 4", pool.NumThreads())
	}

	const K uint32 = 64
	const S = 257
	fe, err := NewFountainEncoderWithPool(K, S, nil, FountainCacheFull, pool)
	if err != nil {
		t.Fatalf("NewFountainEncoderWithPool: %v", err)
	}
	registerClose(t, fe)
	fd, err := NewFountainDecoderWithPool(K, S, nil, pool)
	if err != nil {
		t.Fatalf("NewFountainDecoderWithPool: %v", err)
	}
	registerClose(t, fd)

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

	if fe.NumThreads() != 4 || fd.NumThreads() != 4 || se.NumThreads() != 4 || sd.NumThreads() != 4 {
		t.Fatalf("attached NumThreads = (%d,%d,%d,%d), want (4,4,4,4)",
			fe.NumThreads(), fd.NumThreads(), se.NumThreads(), sd.NumThreads())
	}

	// Close pool while all 4 attached codecs remain alive!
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
		if _, err := NewFountainEncoderWithPool(0, -1, nil, FountainCacheFull, badPool); !errors.Is(err, ErrClosed) {
			t.Fatalf("NewFountainEncoderWithPool(closed) err = %v, want ErrClosed", err)
		}
		if _, err := NewFountainDecoderWithPool(0, -1, nil, badPool); !errors.Is(err, ErrClosed) {
			t.Fatalf("NewFountainDecoderWithPool(closed) err = %v, want ErrClosed", err)
		}
		if _, err := NewStreamEncoderWithPool(NewStreamConfig(4, -1), badPool); !errors.Is(err, ErrClosed) {
			t.Fatalf("NewStreamEncoderWithPool(closed) err = %v, want ErrClosed", err)
		}
		if _, err := NewStreamDecoderWithPool(NewStreamConfig(4, -1), badPool); !errors.Is(err, ErrClosed) {
			t.Fatalf("NewStreamDecoderWithPool(closed) err = %v, want ErrClosed", err)
		}
		if _, err := FountainDecodeBlockContiguous(0, -1, nil, nil, nil, 0, nil, nil, 0, badPool, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("FountainDecodeBlockContiguous(closed) err = %v, want ErrClosed", err)
		}
		if _, err := FountainDecodeBlockFlat(0, -1, nil, nil, nil, nil, badPool, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("FountainDecodeBlockFlat(closed) err = %v, want ErrClosed", err)
		}
		if _, _, err := FountainDecodeBlock(0, -1, nil, nil, nil, badPool, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("FountainDecodeBlock(closed) err = %v, want ErrClosed", err)
		}
	}

	// Verify all 4 attached handles still run bit-exact AFTER pool.Close()!
	src := make([][]byte, K)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+1100, S)
	}
	if err := fe.EncodeBlock(src); err != nil {
		t.Fatalf("post-pool-close fe.EncodeBlock: %v", err)
	}
	reps, err := fe.EmitRepairBatch(0, 16)
	if err != nil {
		t.Fatalf("post-pool-close fe.EmitRepairBatch: %v", err)
	}
	ids := make([]uint32, 0, K)
	pkts := make([][]byte, 0, K)
	for i := uint32(16); i < K; i++ {
		ids = append(ids, i)
		pkts = append(pkts, src[i])
	}
	for r := uint32(0); r < 16; r++ {
		pid, _ := FountainRepairPacketID(K, r)
		ids = append(ids, pid)
		pkts = append(pkts, reps[r])
	}
	rec, err := fd.DecodeBlock(ids, pkts)
	if err != nil {
		t.Fatalf("post-pool-close fd.DecodeBlock: %v", err)
	}
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(rec[i], src[i]) {
			t.Fatalf("post-pool-close fountain mismatch at %d", i)
		}
	}

	for seq := uint64(0); seq < 12; seq++ {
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

	// Concurrent borrowing + mid-flight pool.Close() race stress!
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
					switch (g + iter) % 3 {
					case 0:
						gotReps, err := fe.EmitRepairBatchConst(0, 4, racePool, nil)
						if err != nil {
							if !errors.Is(err, ErrClosed) {
								errCh <- err
								return
							}
							continue
						}
						if len(gotReps) != 4 || !bytes.Equal(gotReps[0], reps[0]) {
							errCh <- errors.New("concurrent const emit mismatch")
							return
						}
					case 1:
						gotSrc, _, err := FountainDecodeBlock(K, S, nil, ids, pkts, racePool, nil)
						if err != nil {
							if !errors.Is(err, ErrClosed) {
								errCh <- err
								return
							}
							continue
						}
						if !bytes.Equal(gotSrc[0], src[0]) {
							errCh <- errors.New("concurrent stateless decode mismatch")
							return
						}
					case 2:
						e2, err := NewFountainEncoderWithPool(8, 32, nil, FountainCacheMinimal, racePool)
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

func TestFountainCachePolicyWorkspaceAndParity(t *testing.T) {
	if FountainCacheFull.String() != "Full" ||
		FountainCacheNoDFS.String() != "NoDFS" ||
		FountainCacheMinimal.String() != "Minimal" ||
		FountainCachePolicy(99).String() == "" {
		t.Fatal("FountainCachePolicy.String mismatch")
	}

	wsFull := FountainEncoderWorkspaceBytesWithPolicy(256, 1409, nil, FountainCacheFull)
	wsNoDFS := FountainEncoderWorkspaceBytesWithPolicy(256, 1409, nil, FountainCacheNoDFS)
	wsMin := FountainEncoderWorkspaceBytesWithPolicy(256, 1409, nil, FountainCacheMinimal)
	if !(wsFull > wsNoDFS && wsNoDFS > wsMin && wsMin > 0) {
		t.Fatalf("expected workspace ordering Full > NoDFS > Minimal > 0, got (%d, %d, %d)",
			wsFull, wsNoDFS, wsMin)
	}
	if FountainEncoderWorkspaceBytesWithPolicy(256, 1409, nil, FountainCachePolicy(99)) != 0 {
		t.Fatal("expected 0 workspace bytes for invalid cache policy")
	}
	if FountainEncoderWorkspaceBytesWithPolicy(0, 1409, nil, FountainCacheFull) != 0 {
		t.Fatal("expected 0 workspace bytes for K=0")
	}

	for _, pol := range []FountainCachePolicy{FountainCacheFull, FountainCacheNoDFS, FountainCacheMinimal} {
		if sc := FountainEncoderEmitScratchBytesWithPolicy(256, 1409, 2, pol); sc == 0 {
			t.Fatalf("FountainEncoderEmitScratchBytesWithPolicy(%v) = 0", pol)
		}
	}
	if FountainEncoderEmitScratchBytesWithPolicy(256, 1409, 2, FountainCachePolicy(99)) != 0 {
		t.Fatal("expected 0 emit scratch bytes for invalid cache policy")
	}

	const K uint32 = 32
	const S = 257
	src := make([][]byte, K)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+2200, S)
	}
	maxR := FountainMaxRepairCount(K)
	probeIDs := []uint32{0, 1, 223, 224, 65503, 65504, maxR - 1}

	var ref [][]byte
	for _, pol := range []FountainCachePolicy{FountainCacheFull, FountainCacheNoDFS, FountainCacheMinimal} {
		enc, err := NewFountainEncoderWithPolicy(K, S, nil, pol)
		if err != nil {
			t.Fatalf("NewFountainEncoderWithPolicy(%v): %v", pol, err)
		}
		registerClose(t, enc)
		gotPol, err := enc.CachePolicy()
		if err != nil || gotPol != pol {
			t.Fatalf("CachePolicy = (%v, %v), want (%v, nil)", gotPol, err, pol)
		}
		if err := enc.EncodeBlock(src); err != nil {
			t.Fatalf("EncodeBlock(%v): %v", pol, err)
		}
		reps, err := enc.EmitRepairSet(probeIDs)
		if err != nil {
			t.Fatalf("EmitRepairSet(%v): %v", pol, err)
		}
		if ref == nil {
			ref = reps
		} else {
			for i := range ref {
				if !bytes.Equal(reps[i], ref[i]) {
					t.Fatalf("policy %v repair[%d] differs from Full", pol, i)
				}
			}
		}
	}

	// ResetWithPolicy switching + transactional failure preservation.
	enc, err := NewFountainEncoderWithPolicy(K, S, nil, FountainCacheFull)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, enc)
	if err := enc.EncodeBlock(src); err != nil {
		t.Fatal(err)
	}
	if err := enc.ResetWithPolicy(0, S, nil, FountainCacheMinimal); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("ResetWithPolicy(k=0) err = %v, want ErrInvalidArgument", err)
	}
	if gotPol, err := enc.CachePolicy(); err != nil || gotPol != FountainCacheFull || !enc.Finalized() {
		t.Fatalf("failed ResetWithPolicy corrupted state: pol=%v err=%v fin=%v", gotPol, err, enc.Finalized())
	}
	if rep, err := enc.EmitRepair(0); err != nil || !bytes.Equal(rep, ref[0]) {
		t.Fatalf("failed ResetWithPolicy corrupted block data: err=%v", err)
	}

	if err := enc.ResetWithPolicy(K, S, nil, FountainCacheMinimal); err != nil {
		t.Fatalf("ResetWithPolicy(Minimal): %v", err)
	}
	if gotPol, err := enc.CachePolicy(); err != nil || gotPol != FountainCacheMinimal || enc.Finalized() {
		t.Fatalf("post ResetWithPolicy(Minimal): pol=%v err=%v fin=%v", gotPol, err, enc.Finalized())
	}
	if err := enc.EncodeBlock(src); err != nil {
		t.Fatal(err)
	}
	if rep, err := enc.EmitRepair(probeIDs[len(probeIDs)-1]); err != nil || !bytes.Equal(rep, ref[len(ref)-1]) {
		t.Fatalf("post ResetWithPolicy(Minimal) max-horizon repair mismatch: err=%v", err)
	}

	// Invalid policy & closed handle checks.
	if _, err := NewFountainEncoderWithPolicy(K, S, nil, FountainCachePolicy(99)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewFountainEncoderWithPolicy(invalid) err = %v, want ErrInvalidArgument", err)
	}
	if err := enc.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := enc.CachePolicy(); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed CachePolicy err = %v, want ErrClosed", err)
	}
	if err := enc.ResetWithPolicy(K, S, nil, FountainCacheFull); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed ResetWithPolicy err = %v, want ErrClosed", err)
	}
}

func TestFountainConstEmitConcurrentAndZeroAlloc(t *testing.T) {
	const K uint32 = 64
	const S = 257
	src := make([][]byte, K)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+3300, S)
	}
	maxR := FountainMaxRepairCount(K)
	maxWire := FountainMaxRepairWireBytes(S)

	// Const scratch sizing helpers.
	scSingle := FountainEncoderConstEmitScratchBytes(K, S, 1)
	scBatch := FountainEncoderConstEmitBatchScratchBytes(K, S, 16, 4)
	scSet := FountainEncoderConstEmitSetScratchBytes(K, S, 6, 4)
	if scSingle == 0 || scBatch == 0 || scSet == 0 {
		t.Fatalf("const scratch sizes unexpectedly 0: single=%d batch=%d set=%d", scSingle, scBatch, scSet)
	}
	if FountainEncoderConstEmitScratchBytes(0, S, 1) != 0 ||
		FountainEncoderConstEmitBatchScratchBytes(0, S, 4, 1) != 0 ||
		FountainEncoderConstEmitSetScratchBytes(K, S, 0, 1) != 0 {
		t.Fatal("invalid const scratch sizing did not return 0")
	}

	enc, err := NewFountainEncoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, enc)
	// Unfinalized const emit must fail with ErrInvalidArgument.
	if _, err := enc.EmitRepairConst(0, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("unfinalized EmitRepairConst err = %v, want ErrInvalidArgument", err)
	}
	if _, err := enc.EmitRepairBatchConst(0, 2, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("unfinalized EmitRepairBatchConst err = %v, want ErrInvalidArgument", err)
	}
	if _, err := enc.EmitRepairSetConst([]uint32{0}, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("unfinalized EmitRepairSetConst err = %v, want ErrInvalidArgument", err)
	}

	if err := enc.EncodeBlock(src); err != nil {
		t.Fatal(err)
	}
	// Warm mutable caches before freezing for concurrent const reads!
	if _, err := enc.EmitRepairSet([]uint32{0, 200, 65500}); err != nil {
		t.Fatal(err)
	}
	emittedBefore := enc.EmittedRepairs()
	activeTierBefore := enc.ActiveTier()

	// Reference mutable encoder for bit-exact verification across all 3 tiers + 2^32-1.
	refEnc, err := NewFountainEncoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, refEnc)
	if err := refEnc.EncodeBlock(src); err != nil {
		t.Fatal(err)
	}
	batchStart := uint32(190) // crosses Tier 1 -> Tier 2 (T=64 -> Tier 1 ends at repair 191, Tier 2 starts at 192!)
	batchCount := uint32(16)
	refBatch, err := refEnc.EmitRepairBatch(batchStart, batchCount)
	if err != nil {
		t.Fatal(err)
	}
	setIDs := []uint32{0, 191, 192, 65471, 65472, maxR - 1}
	refSet, err := refEnc.EmitRepairSet(setIDs)
	if err != nil {
		t.Fatal(err)
	}

	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, pool)

	// 8 concurrent goroutines reading the SAME finalized encoder simultaneously under -race.
	var wg sync.WaitGroup
	errCh := make(chan error, 64)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			var localSingleScratch, localBatchScratch, localSetScratch []byte
			if g%2 == 0 {
				localSingleScratch = make([]byte, scSingle)
				localBatchScratch = make([]byte, scBatch)
				localSetScratch = make([]byte, scSet)
			}
			var usePool *ThreadPool
			if g%3 != 0 {
				usePool = pool
			}

			for iter := 0; iter < 5; iter++ {
				// 1. EmitRepairConst + EmitRepairConstTo
				rIdx := setIDs[(g+iter)%len(setIDs)]
				want := refSet[(g+iter)%len(setIDs)]
				got, err := enc.EmitRepairConst(rIdx, localSingleScratch)
				if err != nil {
					errCh <- err
					return
				}
				if !bytes.Equal(got, want) || cap(got) != len(got) {
					errCh <- errors.New("EmitRepairConst mismatch")
					return
				}
				dst := make([]byte, maxWire)
				n, err := enc.EmitRepairConstTo(rIdx, dst, localSingleScratch)
				if err != nil || n != len(want) || !bytes.Equal(dst[:n], want) {
					errCh <- errors.New("EmitRepairConstTo mismatch")
					return
				}

				// 2. EmitRepairBatchConst + EmitRepairBatchConstTo
				bGot, err := enc.EmitRepairBatchConst(batchStart, batchCount, usePool, localBatchScratch)
				if err != nil {
					errCh <- err
					return
				}
				if len(bGot) != len(refBatch) {
					errCh <- errors.New("EmitRepairBatchConst length mismatch")
					return
				}
				for i := range refBatch {
					if !bytes.Equal(bGot[i], refBatch[i]) || cap(bGot[i]) != len(bGot[i]) {
						errCh <- errors.New("EmitRepairBatchConst payload mismatch")
						return
					}
				}
				bDst := make([]byte, int(batchCount)*maxWire)
				bLens := make([]int, batchCount)
				if err := enc.EmitRepairBatchConstTo(batchStart, batchCount, bDst, maxWire, bLens, usePool, localBatchScratch); err != nil {
					errCh <- err
					return
				}
				for i := range refBatch {
					if bLens[i] != len(refBatch[i]) || !bytes.Equal(bDst[i*maxWire:i*maxWire+bLens[i]], refBatch[i]) {
						errCh <- errors.New("EmitRepairBatchConstTo mismatch")
						return
					}
				}

				// 3. EmitRepairSetConst + EmitRepairSetConstTo
				sGot, err := enc.EmitRepairSetConst(setIDs, usePool, localSetScratch)
				if err != nil {
					errCh <- err
					return
				}
				for i := range refSet {
					if !bytes.Equal(sGot[i], refSet[i]) || cap(sGot[i]) != len(sGot[i]) {
						errCh <- errors.New("EmitRepairSetConst payload mismatch")
						return
					}
				}
				sDst := make([]byte, len(setIDs)*maxWire)
				sLens := make([]int, len(setIDs))
				if err := enc.EmitRepairSetConstTo(setIDs, sDst, maxWire, sLens, usePool, localSetScratch); err != nil {
					errCh <- err
					return
				}
				for i := range refSet {
					if sLens[i] != len(refSet[i]) || !bytes.Equal(sDst[i*maxWire:i*maxWire+sLens[i]], refSet[i]) {
						errCh <- errors.New("EmitRepairSetConstTo mismatch")
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent const emit failed: %v", err)
	}

	// Const emit MUST NOT mutate EmittedRepairs or ActiveTier!
	if enc.EmittedRepairs() != emittedBefore || enc.ActiveTier() != activeTierBefore {
		t.Fatalf("const emit mutated encoder state: emitted %d->%d tier %v->%v",
			emittedBefore, enc.EmittedRepairs(), activeTierBefore, enc.ActiveTier())
	}

	// Error edge cases: tiny non-empty scratch, out-of-range index, count=0.
	tiny := make([]byte, 1)
	if _, err := enc.EmitRepairConst(maxR-1, tiny); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("EmitRepairConst(tiny scratch) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, err := enc.EmitRepairBatchConst(batchStart, batchCount, nil, tiny); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("EmitRepairBatchConst(tiny scratch) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, err := enc.EmitRepairSetConst(setIDs, nil, tiny); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("EmitRepairSetConst(tiny scratch) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, err := enc.EmitRepairConst(maxR, nil); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("EmitRepairConst(maxR) err = %v, want ErrCapacityExceeded", err)
	}
	if reps, err := enc.EmitRepairBatchConst(0, 0, nil, nil); err != nil || reps != nil {
		t.Fatalf("EmitRepairBatchConst(0) = (%v, %v)", reps, err)
	}
	if reps, err := enc.EmitRepairSetConst(nil, nil, nil); err != nil || reps != nil {
		t.Fatalf("EmitRepairSetConst(nil) = (%v, %v)", reps, err)
	}

	// Zero-alloc hot path on preallocated EmitRepairConstTo, EmitRepairBatchConstTo(writtenLens=nil),
	// and EmitRepairSetConstTo(writtenLens=nil), plus non-nil empty scratch == automatic native alloc.
	oneDst := make([]byte, maxWire)
	oneScratch := make([]byte, scSingle)
	emptyNonNilScratch := make([]byte, 0)
	if n, err := enc.EmitRepairConstTo(0, oneDst, emptyNonNilScratch); err != nil || n != len(refSet[0]) {
		t.Fatalf("EmitRepairConstTo(empty non-nil scratch) = (%d, %v)", n, err)
	}
	if a := testing.AllocsPerRun(30, func() {
		if _, err := enc.EmitRepairConstTo(0, oneDst, oneScratch); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Fatalf("EmitRepairConstTo allocated %.1f times/run, want 0", a)
	}
	batchDst := make([]byte, int(batchCount)*maxWire)
	batchScratch := make([]byte, scBatch)
	if a := testing.AllocsPerRun(20, func() {
		if err := enc.EmitRepairBatchConstTo(batchStart, batchCount, batchDst, maxWire, nil, nil, batchScratch); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Fatalf("EmitRepairBatchConstTo(writtenLens=nil) allocated %.1f times/run, want 0", a)
	}
	setDst := make([]byte, len(setIDs)*maxWire)
	setScratch := make([]byte, scSet)
	if a := testing.AllocsPerRun(20, func() {
		if err := enc.EmitRepairSetConstTo(setIDs, setDst, maxWire, nil, nil, setScratch); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Fatalf("EmitRepairSetConstTo(writtenLens=nil) allocated %.1f times/run, want 0", a)
	}

	// Aliasing writtenLens with dst or scratch via unsafe must return ErrInvalidArgument.
	aliasLens := unsafe.Slice((*int)(unsafe.Pointer(&batchDst[0])), int(batchCount))
	if err := enc.EmitRepairBatchTo(batchStart, batchCount, batchDst, maxWire, aliasLens); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("EmitRepairBatchTo(aliased writtenLens) err = %v, want ErrInvalidArgument", err)
	}
	if err := enc.EmitRepairBatchConstTo(batchStart, batchCount, batchDst, maxWire, aliasLens, nil, batchScratch); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("EmitRepairBatchConstTo(aliased writtenLens/dst) err = %v, want ErrInvalidArgument", err)
	}
	aliasScLens := unsafe.Slice((*int)(unsafe.Pointer(&batchScratch[0])), int(batchCount))
	if err := enc.EmitRepairBatchConstTo(batchStart, batchCount, batchDst, maxWire, aliasScLens, nil, batchScratch); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("EmitRepairBatchConstTo(aliased writtenLens/scratch) err = %v, want ErrInvalidArgument", err)
	}
	aliasSetLens := unsafe.Slice((*int)(unsafe.Pointer(&setDst[0])), len(setIDs))
	if err := enc.EmitRepairSetTo(setIDs, setDst, maxWire, aliasSetLens); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("EmitRepairSetTo(aliased writtenLens) err = %v, want ErrInvalidArgument", err)
	}
	if err := enc.EmitRepairSetConstTo(setIDs, setDst, maxWire, aliasSetLens, nil, setScratch); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("EmitRepairSetConstTo(aliased writtenLens/dst) err = %v, want ErrInvalidArgument", err)
	}

	// Pass-2 P1-GO1: Aliasing writtenLens with repairIndices must return ErrInvalidArgument
	// without overwriting repairIndices.
	{
		aliasLens := []int{0}
		aliasIDs := unsafe.Slice((*uint32)(unsafe.Pointer(&aliasLens[0])), 1)
		aliasOut := make([]byte, maxWire)
		if err := enc.EmitRepairSetTo(aliasIDs, aliasOut, maxWire, aliasLens); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("EmitRepairSetTo(writtenLens overlaps repairIndices) err = %v, want ErrInvalidArgument", err)
		}
		if aliasIDs[0] != 0 || aliasLens[0] != 0 {
			t.Fatalf("EmitRepairSetTo mutated aliased repairIndices/writtenLens: id=%d len=%d", aliasIDs[0], aliasLens[0])
		}
		scOneSet := FountainEncoderConstEmitSetScratchBytes(K, S, 1, 1)
		scOneBuf := make([]byte, scOneSet)
		if err := enc.EmitRepairSetConstTo(aliasIDs, aliasOut, maxWire, aliasLens, nil, scOneBuf); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("EmitRepairSetConstTo(writtenLens overlaps repairIndices) err = %v, want ErrInvalidArgument", err)
		}
		if aliasIDs[0] != 0 || aliasLens[0] != 0 {
			t.Fatalf("EmitRepairSetConstTo mutated aliased repairIndices/writtenLens: id=%d len=%d", aliasIDs[0], aliasLens[0])
		}
	}

	// Pass-2 P2-1: Race concurrent const emission (all 6 variants, goroutine-local scratch,
	// disjoint dst, value-copied handles) against FountainEncoder.Close() and Reset()+EncodeBlockFlat().
	t.Run("const_emit_vs_close_race", func(t *testing.T) {
		raceEnc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, raceEnc)
		if err := raceEnc.EncodeBlock(src); err != nil {
			t.Fatal(err)
		}
		raceCopy := *raceEnc
		var rwg sync.WaitGroup
		rErrCh := make(chan error, 16)
		start := make(chan struct{})
		for g := 0; g < 6; g++ {
			rwg.Add(1)
			go func(id int) {
				defer rwg.Done()
				h := raceEnc
				if id%2 == 1 {
					h = &raceCopy
				}
				localSingleSc := make([]byte, scSingle)
				localBatchSc := make([]byte, scBatch)
				localSetSc := make([]byte, scSet)
				localDst := make([]byte, maxWire)
				localBatchDst := make([]byte, int(batchCount)*maxWire)
				localSetDst := make([]byte, len(setIDs)*maxWire)
				<-start
				for iter := 0; iter < 15; iter++ {
					switch (id + iter) % 6 {
					case 0:
						got, err := h.EmitRepairConst(setIDs[0], localSingleSc)
						if err != nil && !errors.Is(err, ErrClosed) {
							rErrCh <- err
							return
						}
						if err == nil && !bytes.Equal(got, refSet[0]) {
							rErrCh <- errors.New("const/close EmitRepairConst mismatch")
							return
						}
					case 1:
						n, err := h.EmitRepairConstTo(setIDs[0], localDst, localSingleSc)
						if err != nil && !errors.Is(err, ErrClosed) {
							rErrCh <- err
							return
						}
						if err == nil && (n != len(refSet[0]) || !bytes.Equal(localDst[:n], refSet[0])) {
							rErrCh <- errors.New("const/close EmitRepairConstTo mismatch")
							return
						}
					case 2:
						got, err := h.EmitRepairBatchConst(batchStart, batchCount, pool, localBatchSc)
						if err != nil && !errors.Is(err, ErrClosed) {
							rErrCh <- err
							return
						}
						if err == nil && !bytes.Equal(got[0], refBatch[0]) {
							rErrCh <- errors.New("const/close EmitRepairBatchConst mismatch")
							return
						}
					case 3:
						err := h.EmitRepairBatchConstTo(batchStart, batchCount, localBatchDst, maxWire, nil, pool, localBatchSc)
						if err != nil && !errors.Is(err, ErrClosed) {
							rErrCh <- err
							return
						}
					case 4:
						got, err := h.EmitRepairSetConst(setIDs, pool, localSetSc)
						if err != nil && !errors.Is(err, ErrClosed) {
							rErrCh <- err
							return
						}
						if err == nil && !bytes.Equal(got[0], refSet[0]) {
							rErrCh <- errors.New("const/close EmitRepairSetConst mismatch")
							return
						}
					case 5:
						err := h.EmitRepairSetConstTo(setIDs, localSetDst, maxWire, nil, pool, localSetSc)
						if err != nil && !errors.Is(err, ErrClosed) {
							rErrCh <- err
							return
						}
					}
				}
			}(g)
		}
		rwg.Add(1)
		go func() {
			defer rwg.Done()
			<-start
			runtime.Gosched()
			if err := raceEnc.Close(); err != nil {
				rErrCh <- err
			}
		}()
		close(start)
		rwg.Wait()
		close(rErrCh)
		for err := range rErrCh {
			t.Fatalf("const emit vs Close race failed: %v", err)
		}
	})

	t.Run("const_emit_vs_reset_race", func(t *testing.T) {
		raceEnc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, raceEnc)
		if err := raceEnc.EncodeBlock(src); err != nil {
			t.Fatal(err)
		}
		raceCopy := *raceEnc
		var rwg sync.WaitGroup
		rErrCh := make(chan error, 16)
		start := make(chan struct{})
		for g := 0; g < 4; g++ {
			rwg.Add(1)
			go func(id int) {
				defer rwg.Done()
				h := raceEnc
				if id%2 == 1 {
					h = &raceCopy
				}
				localSingleSc := make([]byte, scSingle)
				localBatchSc := make([]byte, scBatch)
				localSetSc := make([]byte, scSet)
				localDst := make([]byte, maxWire)
				<-start
				for iter := 0; iter < 16; iter++ {
					switch (id + iter) % 3 {
					case 0:
						n, err := h.EmitRepairConstTo(setIDs[0], localDst, localSingleSc)
						if err != nil && !errors.Is(err, ErrInvalidArgument) {
							rErrCh <- err
							return
						}
						if err == nil && (n != len(refSet[0]) || !bytes.Equal(localDst[:n], refSet[0])) {
							rErrCh <- errors.New("const/reset EmitRepairConstTo mismatch")
							return
						}
					case 1:
						got, err := h.EmitRepairBatchConst(batchStart, batchCount, pool, localBatchSc)
						if err != nil && !errors.Is(err, ErrInvalidArgument) {
							rErrCh <- err
							return
						}
						if err == nil && !bytes.Equal(got[0], refBatch[0]) {
							rErrCh <- errors.New("const/reset EmitRepairBatchConst mismatch")
							return
						}
					case 2:
						got, err := h.EmitRepairSetConst(setIDs, pool, localSetSc)
						if err != nil && !errors.Is(err, ErrInvalidArgument) {
							rErrCh <- err
							return
						}
						if err == nil && !bytes.Equal(got[0], refSet[0]) {
							rErrCh <- errors.New("const/reset EmitRepairSetConst mismatch")
							return
						}
					}
				}
			}(g)
		}
		rwg.Add(1)
		go func() {
			defer rwg.Done()
			<-start
			for iter := 0; iter < 6; iter++ {
				if err := raceEnc.Reset(K, S, nil); err != nil {
					rErrCh <- err
					return
				}
				runtime.Gosched()
				if err := raceEnc.EncodeBlock(src); err != nil {
					rErrCh <- err
					return
				}
			}
		}()
		close(start)
		rwg.Wait()
		close(rErrCh)
		for err := range rErrCh {
			t.Fatalf("const emit vs Reset race failed: %v", err)
		}
	})
}

func TestStatelessFountainDecodeBlockAndConcurrency(t *testing.T) {
	const K uint32 = 32
	const S = 257
	maxWire := FountainMaxRepairWireBytes(S)

	src := make([][]byte, K)
	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+4400, S)
		copy(flatSrc[int(i)*S:(int(i)+1)*S], src[i])
	}

	enc, err := NewFountainEncoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, enc)
	if err := enc.EncodeBlockFlat(flatSrc); err != nil {
		t.Fatal(err)
	}
	maxR := FountainMaxRepairCount(K)
	repairIndices := []uint32{0, 1, 2, 223, 224, 65503, 65504, maxR - 1}
	reps, err := enc.EmitRepairSet(repairIndices)
	if err != nil {
		t.Fatal(err)
	}

	// Build exact K inputs: 24 surviving sources + 8 repairs spanning Tier 1/2/3 + 2^32-1.
	ids := make([]uint32, 0, K)
	pkts := make([][]byte, 0, K)
	for i := uint32(8); i < K; i++ {
		ids = append(ids, i)
		pkts = append(pkts, src[i])
	}
	for r, rIdx := range repairIndices {
		pid, ok := FountainRepairPacketID(K, rIdx)
		if !ok {
			t.Fatalf("FountainRepairPacketID(%d) failed", rIdx)
		}
		ids = append(ids, pid)
		pkts = append(pkts, reps[r])
	}

	scBytes := FountainDecodeBlockScratchBytes(K, S, K, nil, 4)
	if scBytes == 0 {
		t.Fatal("FountainDecodeBlockScratchBytes returned 0")
	}
	// Wave C-4.5 (#3.1): Disjoint stateless decode omits the K*S pool_plane[4]
	// staging buffer and overlap_stage; verify the large-block bound stays
	// strictly below K*S (fits 32-bit int as well: 4096*65536 = 256 MiB).
	if scLarge := FountainDecodeBlockScratchBytes(4096, 65536, 4096, nil, 1); scLarge == 0 || scLarge >= 4096*65536 {
		t.Fatalf("FountainDecodeBlockScratchBytes(4096, 65536, 4096, nil, 1) = %d, want in (0, %d)", scLarge, 4096*65536)
	}
	if FountainDecodeBlockScratchBytes(0, S, K, nil, 1) != 0 ||
		FountainDecodeBlockScratchBytes(K, 0, K, nil, 1) != 0 ||
		FountainDecodeBlockScratchBytes(K, S, K, nil, MaxThreads+1) != 0 {
		t.Fatal("invalid FountainDecodeBlockScratchBytes did not return 0")
	}

	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, pool)
	scratch := make([]byte, scBytes)
	// Exact-fit (scBytes) and unaligned (+1 byte offset, 63B alignment slack) must
	// both succeed, while scBytes-1 must fail with ErrWorkspaceTooSmall.
	unalignedScratch := make([]byte, scBytes+1)[1:]
	underScratch := make([]byte, scBytes-1)
	if _, _, err := FountainDecodeBlock(K, S, nil, ids, pkts, pool, underScratch); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("FountainDecodeBlock(scBytes-1) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, _, err := FountainDecodeBlock(K, S, nil, ids, pkts, pool, unalignedScratch); err != nil {
		t.Fatalf("FountainDecodeBlock(unaligned exact scBytes): %v", err)
	}

	// 1. FountainDecodeBlock (convenience [][]byte -> [][]byte)
	rows, stats, err := FountainDecodeBlock(K, S, nil, ids, pkts, pool, scratch)
	if err != nil {
		t.Fatalf("FountainDecodeBlock: %v", err)
	}
	if stats.LostSourceCount != 8 || stats.RepairUsedCount != 8 || stats.MaxCoord != math.MaxUint32 {
		t.Fatalf("FountainDecodeBlock stats mismatch: %+v", stats)
	}
	for i := uint32(0); i < K; i++ {
		if len(rows[i]) != S || cap(rows[i]) != S || !bytes.Equal(rows[i], src[i]) {
			t.Fatalf("FountainDecodeBlock row %d mismatch", i)
		}
	}

	// 2. FountainDecodeBlockFlat
	outFlat := make([]byte, int(K)*S)
	statsFlat, err := FountainDecodeBlockFlat(K, S, nil, ids, pkts, outFlat, nil, nil)
	if err != nil {
		t.Fatalf("FountainDecodeBlockFlat: %v", err)
	}
	if statsFlat != stats || !bytes.Equal(outFlat, flatSrc) {
		t.Fatalf("FountainDecodeBlockFlat mismatch: stats=%+v", statsFlat)
	}

	// 3. FountainDecodeBlockContiguous with custom strides AND padded short-tier explicit lens.
	inStride := maxWire + 8
	outStride := S + 7
	contigIn := bytes.Repeat([]byte{0xFF}, int(K)*inStride)
	inLens := make([]int, K)
	for i, p := range pkts {
		copy(contigIn[i*inStride:], p)
		// Pad first source packet to maxWire with 0xFF slack.
		if i == 0 {
			inLens[i] = maxWire
		} else {
			inLens[i] = len(p)
		}
	}
	contigOut := make([]byte, int(K)*outStride)
	statsContig, err := FountainDecodeBlockContiguous(
		K, S, nil, ids, contigIn, inStride, inLens, contigOut, outStride, pool, scratch)
	if err != nil {
		t.Fatalf("FountainDecodeBlockContiguous(explicit lens + custom strides): %v", err)
	}
	if statsContig != stats {
		t.Fatalf("FountainDecodeBlockContiguous stats mismatch: %+v", statsContig)
	}
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(contigOut[int(i)*outStride:int(i)*outStride+S], src[i]) {
			t.Fatalf("FountainDecodeBlockContiguous row %d mismatch", i)
		}
	}

	// Exact-fit scBytes-1 on contiguous stateless decode must also fail cleanly.
	if _, err := FountainDecodeBlockContiguous(
		K, S, nil, ids, contigIn, inStride, inLens, contigOut, outStride, pool, underScratch); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("FountainDecodeBlockContiguous(scBytes-1) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, err := FountainDecodeBlockContiguous(
		K, S, nil, ids, contigIn, inStride, inLens, contigOut, outStride, pool, unalignedScratch); err != nil {
		t.Fatalf("FountainDecodeBlockContiguous(unaligned exact scBytes): %v", err)
	}
	// Canonical nil packetLens path + TRUE 0-Go-heap-allocation proof (both cfg == nil and cfg != nil).
	clear(outFlat)
	if _, err := FountainDecodeBlockContiguous(K, S, nil, ids, contigIn, inStride, nil, outFlat, 0, nil, scratch); err != nil {
		t.Fatalf("FountainDecodeBlockContiguous(nil lens): %v", err)
	}
	if !bytes.Equal(outFlat, flatSrc) {
		t.Fatal("FountainDecodeBlockContiguous(nil lens) mismatch")
	}
	// Non-nil empty scratch selects automatic native allocation.
	clear(outFlat)
	if _, err := FountainDecodeBlockContiguous(K, S, nil, ids, contigIn, inStride, nil, outFlat, 0, nil, make([]byte, 0)); err != nil {
		t.Fatalf("FountainDecodeBlockContiguous(empty non-nil scratch): %v", err)
	}
	if !bytes.Equal(outFlat, flatSrc) {
		t.Fatal("FountainDecodeBlockContiguous(empty non-nil scratch) mismatch")
	}
	nonNilCfg := DefaultFountainConfig()
	if a := testing.AllocsPerRun(20, func() {
		if _, err := FountainDecodeBlockContiguous(K, S, nil, ids, contigIn, inStride, nil, outFlat, 0, nil, scratch); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Fatalf("FountainDecodeBlockContiguous(cfg=nil, lens=nil) allocated %.1f times/run, want 0", a)
	}
	if a := testing.AllocsPerRun(20, func() {
		if _, err := FountainDecodeBlockContiguous(K, S, &nonNilCfg, ids, contigIn, inStride, nil, outFlat, 0, nil, scratch); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Fatalf("FountainDecodeBlockContiguous(cfg!=nil, lens=nil) allocated %.1f times/run, want 0", a)
	}

	// Adversarial error cases & native C error-precedence parity across all 3 stateless APIs.
	if _, _, err := FountainDecodeBlock(K, S, nil, []uint32{0, 0}, [][]byte{src[0], src[0]}, nil, nil); !errors.Is(err, ErrDuplicatePacket) {
		t.Fatalf("short-block duplicate err = %v, want ErrDuplicatePacket", err)
	}
	if _, _, err := FountainDecodeBlock(K, S, nil, ids[:2], pkts[:2], nil, nil); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("short-block distinct err = %v, want ErrNeedMorePackets", err)
	}
	if _, _, err := FountainDecodeBlock(K, S, nil, nil, nil, nil, nil); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("empty input err = %v, want ErrNeedMorePackets", err)
	}
	if _, _, err := FountainDecodeBlock(K, S, nil, ids, pkts, nil, make([]byte, 1)); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("tiny scratch err = %v, want ErrWorkspaceTooSmall", err)
	}
	// Astra P1-2: nonempty short block (< K) with undersized non-empty scratch MUST return
	// ErrWorkspaceTooSmall (matching native C & FountainDecodeBlockContiguous), and scratch
	// overlapping dst/input MUST return ErrInvalidArgument BEFORE < K short-circuit!
	tinySc := make([]byte, 1)
	if _, err := FountainDecodeBlockContiguous(K, S, nil, ids[:2], contigIn[:2*inStride], inStride, nil, outFlat, 0, nil, tinySc); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("Contiguous(short block, tiny scratch) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, err := FountainDecodeBlockFlat(K, S, nil, ids[:2], pkts[:2], outFlat, nil, tinySc); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("Flat(short block, tiny scratch) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, _, err := FountainDecodeBlock(K, S, nil, ids[:2], pkts[:2], nil, tinySc); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("Rows(short block, tiny scratch) err = %v, want ErrWorkspaceTooSmall", err)
	}
	if _, err := FountainDecodeBlockFlat(K, S, nil, ids[:2], pkts[:2], outFlat, nil, outFlat[:16]); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Flat(short block, scratch overlaps dst) err = %v, want ErrInvalidArgument", err)
	}
	if _, _, err := FountainDecodeBlock(K, S, nil, ids[:2], pkts[:2], nil, pkts[0][:16]); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Rows(short block, scratch overlaps input) err = %v, want ErrInvalidArgument", err)
	}
	// Exact C validation precedence: packetBytes == 0 (ErrInvalidSize) beats NumThreads > 128 (ErrInvalidArgument).
	badCfg := DefaultFountainConfig().WithNumThreads(MaxThreads + 1)
	if _, err := FountainDecodeBlockContiguous(1, 0, &badCfg, ids[:1], contigIn, inStride, nil, outFlat, 0, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Contiguous(S=0, NumThreads=129) err = %v, want ErrInvalidSize", err)
	}
	if _, err := FountainDecodeBlockFlat(1, 0, &badCfg, ids[:1], pkts[:1], outFlat, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Flat(S=0, NumThreads=129) err = %v, want ErrInvalidSize", err)
	}
	if _, _, err := FountainDecodeBlock(1, 0, &badCfg, ids[:1], pkts[:1], nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Rows(S=0, NumThreads=129) err = %v, want ErrInvalidSize", err)
	}
	if _, err := FountainDecodeBlockContiguous(K, S, &badCfg, ids, contigIn, inStride, inLens, outFlat, 0, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("bad NumThreads err = %v, want ErrInvalidArgument", err)
	}

	// Pass-2 P1-GO3: Empty contiguous input with nonzero packet count must return
	// ErrInvalidSize consistently whether packetLens is nil or explicit; zero packets
	// still returns ErrNeedMorePackets.
	if _, err := FountainDecodeBlockContiguous(1, 4, nil, []uint32{0}, nil, 4, nil, make([]byte, 4), 4, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Contiguous(empty packetsData, nil lens) err = %v, want ErrInvalidSize", err)
	}
	if _, err := FountainDecodeBlockContiguous(1, 4, nil, []uint32{0}, make([]byte, 0), 4, nil, make([]byte, 4), 4, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Contiguous(non-nil empty packetsData, nil lens) err = %v, want ErrInvalidSize", err)
	}
	if _, err := FountainDecodeBlockContiguous(1, 4, nil, []uint32{0}, nil, 4, []int{4}, make([]byte, 4), 4, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Contiguous(empty packetsData, explicit lens) err = %v, want ErrInvalidSize", err)
	}
	if _, err := FountainDecodeBlockContiguous(1, 4, nil, nil, nil, 0, nil, nil, 0, nil, nil); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("Contiguous(0 packets) err = %v, want ErrNeedMorePackets", err)
	}

	// Pass-2 P1-GO2: Caller metadata copies (packetLens, cfg) must preserve native
	// disjointness against active output extent and scratch across stateful & stateless APIs,
	// including zero-work calls!
	t.Run("metadata_copy_disjointness", func(t *testing.T) {
		// 1) Stateful DecodeBlockContiguous: packetLens overlapping dst must reject with
		//    ErrInvalidArgument, leave lens untouched, AND reset the decoder cleanly.
		dec, err := NewFountainDecoder(4, 4, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, dec)
		if err := dec.AddPacket(0, []byte{1, 2, 3, 4}); err != nil {
			t.Fatal(err)
		}
		stIDs := []uint32{0, 1, 2, 3}
		stLens := []int{4, 4, 4, 4}
		stDst := unsafe.Slice((*byte)(unsafe.Pointer(&stLens[0])), 16)
		if err := dec.DecodeBlockContiguous(stIDs, make([]byte, 16), 4, stLens, stDst); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateful DecodeBlockContiguous(packetLens overlaps dst) err = %v, want ErrInvalidArgument", err)
		}
		if dec.ReceivedCount() != 0 {
			t.Fatalf("stateful DecodeBlockContiguous overlap left ReceivedCount=%d, want 0", dec.ReceivedCount())
		}
		for i, l := range stLens {
			if l != 4 {
				t.Fatalf("stateful overlap mutated stLens[%d]=%d", i, l)
			}
		}

		// 2) Stateless FountainDecodeBlockContiguous: packetLens/cfg vs dst/scratch + zero-work cfg vs scratch.
		if _, err := FountainDecodeBlockContiguous(4, 4, nil, stIDs, make([]byte, 16), 4, stLens, stDst, 4, nil, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless Contiguous(packetLens overlaps dst) err = %v, want ErrInvalidArgument", err)
		}
		lensSc := unsafe.Slice((*byte)(unsafe.Pointer(&stLens[0])), 1)
		if _, err := FountainDecodeBlockContiguous(4, 4, nil, stIDs, make([]byte, 16), 4, stLens, make([]byte, 16), 4, nil, lensSc); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless Contiguous(packetLens overlaps scratch) err = %v, want ErrInvalidArgument", err)
		}
		cfgAlias := DefaultFountainConfig()
		cfgBytes := unsafe.Slice((*byte)(unsafe.Pointer(&cfgAlias)), int(unsafe.Sizeof(cfgAlias)))
		if _, err := FountainDecodeBlockContiguous(4, 4, &cfgAlias, nil, nil, 0, nil, nil, 0, nil, cfgBytes[:1]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless Contiguous(zero-work cfg overlaps scratch) err = %v, want ErrInvalidArgument", err)
		}
		if _, err := FountainDecodeBlockContiguous(4, 4, &cfgAlias, stIDs, make([]byte, 16), 4, nil, cfgBytes[:16], 4, nil, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless Contiguous(cfg overlaps dst) err = %v, want ErrInvalidArgument", err)
		}
		if _, err := FountainDecodeBlockContiguous(4, 4, &cfgAlias, stIDs, make([]byte, 16), 4, nil, make([]byte, 16), 4, nil, cfgBytes[:1]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless Contiguous(cfg overlaps scratch) err = %v, want ErrInvalidArgument", err)
		}

		// 3) Stateless FountainDecodeBlockFlat & FountainDecodeBlock: zero-work & nonzero cfg overlap.
		if _, _, err := FountainDecodeBlock(4, 4, &cfgAlias, nil, nil, nil, cfgBytes[:1]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless FountainDecodeBlock(zero-work cfg overlaps scratch) err = %v, want ErrInvalidArgument", err)
		}
		if _, err := FountainDecodeBlockFlat(4, 4, &cfgAlias, nil, nil, make([]byte, 16), nil, cfgBytes[:1]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless FountainDecodeBlockFlat(zero-work cfg overlaps scratch) err = %v, want ErrInvalidArgument", err)
		}
		smallPkts := [][]byte{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}}
		if _, err := FountainDecodeBlockFlat(4, 4, &cfgAlias, stIDs, smallPkts, cfgBytes[:16], nil, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless FountainDecodeBlockFlat(cfg overlaps dst) err = %v, want ErrInvalidArgument", err)
		}
		if _, err := FountainDecodeBlockFlat(4, 4, &cfgAlias, stIDs, smallPkts, make([]byte, 16), nil, cfgBytes[:1]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless FountainDecodeBlockFlat(cfg overlaps scratch) err = %v, want ErrInvalidArgument", err)
		}
		if _, _, err := FountainDecodeBlock(4, 4, &cfgAlias, stIDs, smallPkts, nil, cfgBytes[:1]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("stateless FountainDecodeBlock(cfg overlaps scratch) err = %v, want ErrInvalidArgument", err)
		}
	})

	// 8-goroutine concurrent stateless decode sharing one *ThreadPool under -race.
	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			localScratch := make([]byte, scBytes)
			localOut := make([]byte, int(K)*S)
			for iter := 0; iter < 4; iter++ {
				switch (g + iter) % 3 {
				case 0:
					if _, err := FountainDecodeBlockContiguous(K, S, nil, ids, contigIn, inStride, nil, localOut, 0, pool, localScratch); err != nil {
						errCh <- err
						return
					}
					if !bytes.Equal(localOut, flatSrc) {
						errCh <- errors.New("concurrent contiguous decode mismatch")
						return
					}
				case 1:
					if _, err := FountainDecodeBlockFlat(K, S, nil, ids, pkts, localOut, pool, localScratch); err != nil {
						errCh <- err
						return
					}
					if !bytes.Equal(localOut, flatSrc) {
						errCh <- errors.New("concurrent flat decode mismatch")
						return
					}
				case 2:
					gotRows, _, err := FountainDecodeBlock(K, S, nil, ids, pkts, pool, nil)
					if err != nil {
						errCh <- err
						return
					}
					if !bytes.Equal(gotRows[0], src[0]) {
						errCh <- errors.New("concurrent row decode mismatch")
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent stateless decode failed: %v", err)
	}
}

func TestMode1CompactAndSessionFraming(t *testing.T) {
	// M1-Var compact framing across 4..16 B widths.
	headers := []struct {
		name    string
		hdr     FountainPacketHeader
		wantLen int
	}{
		{"min_4B", FountainPacketHeader{BlockID: 0, PacketID: 0, K: 1, PayloadBytes: 1}, FountainHeaderCompactMinBytes},
		{"medium_8B", FountainPacketHeader{BlockID: 0x1234, PacketID: 300, K: 100, PayloadBytes: 1409}, 8},
		{"wide_13B", FountainPacketHeader{BlockID: 0xDEADBEEF, PacketID: 0xFFFFFFFE, K: 3, PayloadBytes: 70000}, 13},
		{"max_16B", FountainPacketHeader{BlockID: 0xDEADBEEF, PacketID: 0xFFFF869F, K: 100000, PayloadBytes: (1 << 24) + 1}, FountainHeaderCompactMaxBytes},
	}
	for _, tc := range headers {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			if !FountainHeaderValidateNative(tc.hdr) {
				t.Fatalf("FountainHeaderValidateNative(%+v) = false", tc.hdr)
			}
			sz := tc.hdr.CompactSize()
			if sz != tc.wantLen {
				t.Fatalf("CompactSize = %d, want %d", sz, tc.wantLen)
			}
			wire, err := tc.hdr.MarshalCompact()
			if err != nil || len(wire) != sz {
				t.Fatalf("MarshalCompact = (len=%d, err=%v), want len=%d", len(wire), err, sz)
			}
			if gotTagSz := FountainHeaderCompactSizeFromTag(wire[0]); gotTagSz != sz {
				t.Fatalf("CompactSizeFromTag(0x%02x) = %d, want %d", wire[0], gotTagSz, sz)
			}
			// Round-trip including trailing payload bytes.
			framed := append(append([]byte(nil), wire...), 0xAA, 0xBB, 0xCC)
			got, consumed, err := UnmarshalFountainPacketHeaderCompact(framed)
			if err != nil || consumed != sz || got != tc.hdr {
				t.Fatalf("UnmarshalCompact = (%+v, %d, %v), want (%+v, %d, nil)", got, consumed, err, tc.hdr, sz)
			}
			// Short buffer -> ErrInvalidSize.
			if _, err := tc.hdr.MarshalCompactTo(make([]byte, sz-1)); !errors.Is(err, ErrInvalidSize) {
				t.Fatalf("MarshalCompactTo(short) err = %v, want ErrInvalidSize", err)
			}
			if _, _, err := UnmarshalFountainPacketHeaderCompact(wire[:sz-1]); !errors.Is(err, ErrInvalidSize) {
				t.Fatalf("UnmarshalCompact(short) err = %v, want ErrInvalidSize", err)
			}
		})
	}

	// Empty, invalid header, reserved tag (k_code == 3), and non-minimal encoding checks.
	if _, _, err := UnmarshalFountainPacketHeaderCompact(nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("UnmarshalCompact(nil) err = %v, want ErrInvalidSize", err)
	}
	if _, err := (FountainPacketHeader{K: 0, PayloadBytes: 16}).MarshalCompact(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("MarshalCompact(K=0) err = %v, want ErrInvalidArgument", err)
	}
	// Tag with k_code == 3 (bits 5:4 = 11 -> 0x30) is reserved.
	if FountainHeaderCompactSizeFromTag(0x30) != 0 {
		t.Fatal("expected 0 size for reserved tag 0x30")
	}
	// All-zero 4-byte compact header decodes cleanly to (block=0, pid=0, K=1, S=1) due to 1-based bias.
	if gotZero, nZero, err := UnmarshalFountainPacketHeaderCompact([]byte{0, 0, 0, 0}); err != nil || nZero != 4 ||
		gotZero != (FountainPacketHeader{BlockID: 0, PacketID: 0, K: 1, PayloadBytes: 1}) {
		t.Fatalf("all-zero compact header = (%+v, %d, %v)", gotZero, nZero, err)
	}
	// Out-of-domain K (k_code=2 -> 3B k-1 = 0xFFFFFF -> K = 1<<24 > FountainMaxK) MUST be rejected.
	invalidKWire := []byte{0x20, 0x00, 0xFF, 0xFF, 0xFF, 0x00} // blk=0B, pid=1B(0), k-1=3B(0xFFFFFF), s-1=1B(0)
	if _, _, err := UnmarshalFountainPacketHeaderCompact(invalidKWire); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("UnmarshalCompact(K=1<<24) err = %v, want ErrInvalidArgument", err)
	}
	reservedWire := make([]byte, 16)
	reservedWire[0] = 0x30
	if _, _, err := UnmarshalFountainPacketHeaderCompact(reservedWire); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("UnmarshalCompact(reserved tag) err = %v, want ErrInvalidArgument", err)
	}
	// Non-minimal encoding: tag requests 1B block_id (bits 1:0 = 01 -> 0x01) with block_id == 0
	// (0 must use blk_code=0 -> 0B).
	nonMinimal := []byte{0x01, 0x00, 0x00, 0x00, 0x00} // blk=1B(0), pid=1B(0), k-1=1B(0), s-1=1B(0)
	if _, _, err := UnmarshalFountainPacketHeaderCompact(nonMinimal); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("UnmarshalCompact(non-minimal) err = %v, want ErrInvalidArgument", err)
	}

	// Session framing: M1-S4 (4B), M1-B6 (6B), M1-B8 (8B).
	h16 := FountainPacketHeader{BlockID: 0xCAFE, PacketID: 123456, K: 64, PayloadBytes: 1409}
	s4, err := h16.MarshalSessionID4()
	if err != nil {
		t.Fatalf("MarshalSessionID4: %v", err)
	}
	gotS4, err := UnmarshalFountainPacketHeaderSessionID4(s4[:], h16.BlockID, h16.K, h16.PayloadBytes)
	if err != nil || gotS4 != h16 {
		t.Fatalf("M1-S4 round-trip mismatch: got=%+v err=%v", gotS4, err)
	}
	b6, err := h16.MarshalSessionBlk16ID4()
	if err != nil {
		t.Fatalf("MarshalSessionBlk16ID4: %v", err)
	}
	gotB6, err := UnmarshalFountainPacketHeaderSessionBlk16ID4(b6[:], h16.K, h16.PayloadBytes)
	if err != nil || gotB6 != h16 {
		t.Fatalf("M1-B6 round-trip mismatch: got=%+v err=%v", gotB6, err)
	}
	h32 := FountainPacketHeader{BlockID: 0x01020304, PacketID: 0xFFFFFFFE, K: 3, PayloadBytes: 5}
	if _, err := h32.MarshalSessionBlk16ID4(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("M1-B6(BlockID>65535) err = %v, want ErrInvalidArgument", err)
	}
	b8, err := h32.MarshalSessionBlk32ID4()
	if err != nil {
		t.Fatalf("MarshalSessionBlk32ID4: %v", err)
	}
	gotB8, err := UnmarshalFountainPacketHeaderSessionBlk32ID4(b8[:], h32.K, h32.PayloadBytes)
	if err != nil || gotB8 != h32 {
		t.Fatalf("M1-B8 round-trip mismatch: got=%+v err=%v", gotB8, err)
	}
	// Short destination/source checks for session framing.
	if _, err := h16.MarshalSessionID4To(make([]byte, 3)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("MarshalSessionID4To(3B) err = %v, want ErrInvalidSize", err)
	}
	if _, err := UnmarshalFountainPacketHeaderSessionID4(s4[:3], h16.BlockID, h16.K, h16.PayloadBytes); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("UnmarshalSessionID4(3B) err = %v, want ErrInvalidSize", err)
	}
	if _, err := UnmarshalFountainPacketHeaderSessionBlk16ID4(b6[:], 0, h16.PayloadBytes); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("UnmarshalSessionBlk16ID4(K=0) err = %v, want ErrInvalidArgument", err)
	}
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
