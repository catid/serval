// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"testing"
	"time"
	"unsafe"
)

func TestWaveDFountainIncrementalEpochRebase(t *testing.T) {
	const K uint32 = 32
	const S = 65 // odd size

	// Nil and zero-value encoders report false cleanly.
	var nilEnc *FountainEncoder
	var zeroEnc FountainEncoder
	if nilEnc.IncrementalEpochRebase() || zeroEnc.IncrementalEpochRebase() {
		t.Fatal("nil/zero FountainEncoder reported IncrementalEpochRebase == true")
	}

	// Workspace sizing: default (false) == nil cfg; true > 0 across all 3 policies.
	cfgOff := DefaultFountainConfig().WithIncrementalEpochRebase(false)
	cfgOn := DefaultFountainConfig().WithIncrementalEpochRebase(true)
	for _, pol := range []FountainCachePolicy{FountainCacheFull, FountainCacheNoDFS, FountainCacheMinimal} {
		wsNil := FountainEncoderWorkspaceBytesWithPolicy(K, S, nil, pol)
		wsOff := FountainEncoderWorkspaceBytesWithPolicy(K, S, &cfgOff, pol)
		wsOn := FountainEncoderWorkspaceBytesWithPolicy(K, S, &cfgOn, pol)
		if wsNil == 0 || wsNil != wsOff {
			t.Fatalf("policy %v workspace nil=%d off=%d mismatch", pol, wsNil, wsOff)
		}
		if wsOn == 0 || wsOn < wsOff {
			t.Fatalf("policy %v workspace on=%d < off=%d", pol, wsOn, wsOff)
		}
	}

	pool, err := NewThreadPool(2)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, pool)

	src := make([][]byte, K)
	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+7100, S)
		copy(flatSrc[int(i)*S:(int(i)+1)*S], src[i])
	}

	// Reference encoder with IncrementalEpochRebase = false.
	refEnc, err := NewFountainEncoder(K, S, &cfgOff)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, refEnc)
	if refEnc.IncrementalEpochRebase() {
		t.Fatal("default encoder unexpectedly has IncrementalEpochRebase == true")
	}
	if err := refEnc.EncodeBlockFlat(flatSrc); err != nil {
		t.Fatal(err)
	}

	// Multi-epoch indices spanning Tier 1, Tier 2, multiple GF(2^16) Tier-3 epochs, and 2^32-1 horizon.
	maxR := FountainMaxRepairCount(K)
	probeIDs := []uint32{
		0, 1, 15, 223, // Tier 1
		224, 225, 1000, 65503, // Tier 2
		65504, 65505, 65535, 65536, // Tier 3 epoch 1
		131040, 131041, 131072, // Tier 3 epoch 2
		262112, 262144, // Tier 3 epoch 4
		maxR - 1, // 2^32-1 horizon
	}
	refSet, err := refEnc.EmitRepairSet(probeIDs)
	if err != nil {
		t.Fatal(err)
	}
	// Sequential multi-epoch Tier-3 batch straddling the epoch-1 -> epoch-2 boundary (131040 = 65504 + 65536).
	refCrossBatch, err := refEnc.EmitRepairBatch(131008, 66)
	if err != nil {
		t.Fatal(err)
	}
	if len(refCrossBatch) != 66 {
		t.Fatalf("len(refCrossBatch) = %d, want 66", len(refCrossBatch))
	}

	// Verify all 3 constructors (New, WithPolicy, WithPool) with IncrementalEpochRebase = true.
	for _, tc := range []struct {
		name  string
		makeE func() (*FountainEncoder, error)
	}{
		{"NewFountainEncoder", func() (*FountainEncoder, error) {
			return NewFountainEncoder(K, S, &cfgOn)
		}},
		{"NewFountainEncoderWithPolicy", func() (*FountainEncoder, error) {
			return NewFountainEncoderWithPolicy(K, S, &cfgOn, FountainCacheNoDFS)
		}},
		{"NewFountainEncoderWithPool", func() (*FountainEncoder, error) {
			return NewFountainEncoderWithPool(K, S, &cfgOn, FountainCacheFull, pool)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			enc, err := tc.makeE()
			if err != nil {
				t.Fatal(err)
			}
			registerClose(t, enc)
			if !enc.IncrementalEpochRebase() {
				t.Fatal("expected IncrementalEpochRebase == true")
			}
			if err := enc.EncodeBlock(src); err != nil {
				t.Fatal(err)
			}
			// Cross-epoch sequential batch parity (straddles 131040 boundary).
			gotBatch, err := enc.EmitRepairBatch(131008, 66)
			if err != nil {
				t.Fatal(err)
			}
			if len(gotBatch) != len(refCrossBatch) {
				t.Fatalf("len(gotBatch) = %d, want %d", len(gotBatch), len(refCrossBatch))
			}
			for i := range refCrossBatch {
				if len(gotBatch[i]) == 0 || !bytes.Equal(gotBatch[i], refCrossBatch[i]) {
					t.Fatalf("cross-epoch batch[%d] mismatch", i)
				}
			}
			// Sparse multi-epoch + horizon parity (mutable & const).
			gotSet, err := enc.EmitRepairSet(probeIDs)
			if err != nil {
				t.Fatal(err)
			}
			for i := range refSet {
				if !bytes.Equal(gotSet[i], refSet[i]) {
					t.Fatalf("probeIDs[%d]=%d mismatch", i, probeIDs[i])
				}
				cGot, err := enc.EmitRepairConst(probeIDs[i], nil)
				if err != nil || !bytes.Equal(cGot, refSet[i]) {
					t.Fatalf("EmitRepairConst(%d) mismatch: err=%v", probeIDs[i], err)
				}
			}
		})
	}

	// Reset & ResetWithPolicy preservation and toggling semantics.
	enc, err := NewFountainEncoderWithPolicy(K, S, &cfgOn, FountainCacheFull)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, enc)
	if err := enc.EncodeBlockFlat(flatSrc); err != nil {
		t.Fatal(err)
	}
	// Reset(nil) preserves both policy and IncrementalEpochRebase.
	if err := enc.Reset(K, S, nil); err != nil {
		t.Fatalf("Reset(nil): %v", err)
	}
	if !enc.IncrementalEpochRebase() {
		t.Fatal("Reset(nil) lost IncrementalEpochRebase == true")
	}
	if pol, err := enc.CachePolicy(); err != nil || pol != FountainCacheFull {
		t.Fatalf("Reset(nil) policy = (%v, %v), want Full", pol, err)
	}
	// ResetWithPolicy(nil, NoDFS) updates policy while preserving IncrementalEpochRebase.
	if err := enc.ResetWithPolicy(K, S, nil, FountainCacheNoDFS); err != nil {
		t.Fatalf("ResetWithPolicy(nil, NoDFS): %v", err)
	}
	if !enc.IncrementalEpochRebase() {
		t.Fatal("ResetWithPolicy(nil) lost IncrementalEpochRebase == true")
	}
	if pol, err := enc.CachePolicy(); err != nil || pol != FountainCacheNoDFS {
		t.Fatalf("ResetWithPolicy(nil) policy = (%v, %v), want NoDFS", pol, err)
	}
	// Failed Reset preserves prior flag & state.
	if err := enc.Reset(0, S, &cfgOff); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Reset(k=0) err = %v, want ErrInvalidArgument", err)
	}
	if !enc.IncrementalEpochRebase() {
		t.Fatal("failed Reset altered IncrementalEpochRebase")
	}
	// Reset(&cfgOff) disables IncrementalEpochRebase while preserving NoDFS policy.
	if err := enc.Reset(K, S, &cfgOff); err != nil {
		t.Fatalf("Reset(&cfgOff): %v", err)
	}
	if enc.IncrementalEpochRebase() {
		t.Fatal("Reset(&cfgOff) did not disable IncrementalEpochRebase")
	}
	if pol, err := enc.CachePolicy(); err != nil || pol != FountainCacheNoDFS {
		t.Fatalf("Reset(&cfgOff) policy = (%v, %v), want NoDFS", pol, err)
	}
	// ResetWithPolicy(&cfgOn, Minimal) enables both.
	if err := enc.ResetWithPolicy(K, S, &cfgOn, FountainCacheMinimal); err != nil {
		t.Fatalf("ResetWithPolicy(&cfgOn, Minimal): %v", err)
	}
	if !enc.IncrementalEpochRebase() {
		t.Fatal("ResetWithPolicy(&cfgOn, Minimal) did not enable IncrementalEpochRebase")
	}
	if pol, err := enc.CachePolicy(); err != nil || pol != FountainCacheMinimal {
		t.Fatalf("ResetWithPolicy(&cfgOn, Minimal) policy = (%v, %v), want Minimal", pol, err)
	}
	if err := enc.Close(); err != nil {
		t.Fatal(err)
	}
	if enc.IncrementalEpochRebase() {
		t.Fatal("closed encoder reported IncrementalEpochRebase == true")
	}
}

func TestWaveDRandomRepairIndexAndBorrowSafety(t *testing.T) {
	// Enum string & C mode name helpers.
	if RandomRepairIndexModeBalanced.String() != "Balanced" ||
		RandomRepairIndexModeFast.String() != "Fast" ||
		RandomRepairIndexModeCompact.String() != "Compact" ||
		RandomRepairIndexMode(99).String() != "UnknownRandomRepairIndexMode(99)" {
		t.Fatal("RandomRepairIndexMode.String mismatch")
	}
	if RandomRepairIndexModeName(RandomRepairIndexModeBalanced) != "Balanced" ||
		RandomRepairIndexModeName(RandomRepairIndexModeFast) != "Fast" ||
		RandomRepairIndexModeName(RandomRepairIndexModeCompact) != "Compact" ||
		RandomRepairIndexModeName(RandomRepairIndexMode(99)) != "Unknown" {
		t.Fatal("RandomRepairIndexModeName mismatch")
	}

	const K uint32 = 32
	const S = 65 // odd payload size
	maxWire := FountainMaxRepairWireBytes(S)
	maxR := FountainMaxRepairCount(K)

	// Invalid sizing arguments return 0.
	if FountainRandomRepairIndexWorkspaceBytes(0, S, RandomRepairIndexModeBalanced) != 0 ||
		FountainRandomRepairIndexWorkspaceBytes(K, 0, RandomRepairIndexModeBalanced) != 0 ||
		FountainRandomRepairIndexWorkspaceBytes(K, S, RandomRepairIndexMode(99)) != 0 ||
		FountainRandomRepairIndexInitScratchBytes(K, S, RandomRepairIndexModeBalanced, MaxThreads+1) != 0 ||
		FountainRandomRepairIndexEmitScratchBytes(K, S, RandomRepairIndexMode(99), 1) != 0 {
		t.Fatal("invalid FountainRandomRepairIndex sizing did not return 0")
	}

	// Nil and zero-value index handles fail cleanly with ErrClosed / 0.
	var nilIdx *FountainRandomRepairIndex
	var zeroIdx FountainRandomRepairIndex
	for _, h := range []*FountainRandomRepairIndex{nilIdx, &zeroIdx} {
		if err := h.Close(); err != nil {
			t.Fatalf("nil/zero Close err = %v, want nil", err)
		}
		if h.SourceCount() != 0 || h.DomainSize() != 0 || h.PacketBytes() != 0 {
			t.Fatal("nil/zero accessors returned non-zero")
		}
		if _, err := h.Mode(); !errors.Is(err, ErrClosed) {
			t.Fatalf("nil/zero Mode err = %v, want ErrClosed", err)
		}
		if _, err := h.EmitRepair(0, nil, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("nil/zero EmitRepair err = %v, want ErrClosed", err)
		}
		if _, err := h.EmitRepairTo(0, make([]byte, maxWire), nil, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("nil/zero EmitRepairTo err = %v, want ErrClosed", err)
		}
	}

	// Nil/closed/unfinalized parent encoder validation (must NOT leak activeIndexes borrow!).
	if _, err := NewFountainRandomRepairIndex(nil, RandomRepairIndexModeBalanced, nil, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("NewFountainRandomRepairIndex(nil enc) err = %v, want ErrClosed", err)
	}
	unfinEnc, err := NewFountainEncoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewFountainRandomRepairIndex(unfinEnc, RandomRepairIndexModeBalanced, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewFountainRandomRepairIndex(unfinalized) err = %v, want ErrInvalidArgument", err)
	}
	// Borrow must have been released on failed create so Close() succeeds immediately.
	if err := unfinEnc.Close(); err != nil {
		t.Fatalf("Close after failed index create err = %v, want nil", err)
	}
	if _, err := NewFountainRandomRepairIndex(unfinEnc, RandomRepairIndexModeBalanced, nil, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("NewFountainRandomRepairIndex(closed enc) err = %v, want ErrClosed", err)
	}

	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, pool)

	src := make([][]byte, K)
	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+8200, S)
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

	probeIDs := []uint32{0, 1, 223, 224, 65503, 65504, 131072, 1000000, maxR - 1}
	ref := make([][]byte, len(probeIDs))
	for i, rIdx := range probeIDs {
		ref[i], err = enc.EmitRepairConst(rIdx, nil)
		if err != nil {
			t.Fatal(err)
		}
	}

	// Test all 3 modes: sizing, exact/unaligned/undersized scratch, bit-exact emit, zero allocs.
	for _, mode := range []RandomRepairIndexMode{
		RandomRepairIndexModeBalanced,
		RandomRepairIndexModeFast,
		RandomRepairIndexModeCompact,
	} {
		t.Run(mode.String(), func(t *testing.T) {
			wsBytes := FountainRandomRepairIndexWorkspaceBytes(K, S, mode)
			initSc := FountainRandomRepairIndexInitScratchBytes(K, S, mode, 4)
			emitSc := FountainRandomRepairIndexEmitScratchBytes(K, S, mode, 4)
			if wsBytes == 0 || initSc == 0 || emitSc == 0 {
				t.Fatalf("mode %v sizing returned 0: ws=%d init=%d emit=%d", mode, wsBytes, initSc, emitSc)
			}

			// Undersized init scratch fails cleanly & releases parent borrow.
			if _, err := NewFountainRandomRepairIndex(enc, mode, pool, make([]byte, initSc-1)); !errors.Is(err, ErrWorkspaceTooSmall) {
				t.Fatalf("initSc-1 err = %v, want ErrWorkspaceTooSmall", err)
			}

			// Unaligned (+1 byte) exact init scratch succeeds cleanly.
			unalignedInit := make([]byte, initSc+1)[1:]
			idx, err := NewFountainRandomRepairIndex(enc, mode, pool, unalignedInit)
			if err != nil {
				t.Fatalf("NewFountainRandomRepairIndex(%v): %v", mode, err)
			}
			defer func() {
				if cErr := idx.Close(); cErr != nil {
					t.Errorf("idx.Close(): %v", cErr)
				}
			}()

			if idx.SourceCount() != K || idx.DomainSize() != FountainDomainSize(K) || idx.PacketBytes() != S {
				t.Fatalf("accessors mismatch: K=%d T=%d S=%d", idx.SourceCount(), idx.DomainSize(), idx.PacketBytes())
			}
			gotMode, err := idx.Mode()
			if err != nil || gotMode != mode {
				t.Fatalf("Mode() = (%v, %v), want (%v, nil)", gotMode, err, mode)
			}

			unalignedEmit := make([]byte, emitSc+1)[1:]
			underEmit := make([]byte, emitSc-1)
			for i, rIdx := range probeIDs {
				got, err := idx.EmitRepair(rIdx, pool, unalignedEmit)
				if err != nil || len(got) != len(ref[i]) || cap(got) != len(got) || !bytes.Equal(got, ref[i]) {
					t.Fatalf("mode %v EmitRepair(%d) mismatch: err=%v", mode, rIdx, err)
				}
				dst := make([]byte, maxWire)
				n, err := idx.EmitRepairTo(rIdx, dst, pool, unalignedEmit)
				if err != nil || n != len(ref[i]) || !bytes.Equal(dst[:n], ref[i]) {
					t.Fatalf("mode %v EmitRepairTo(%d) mismatch: n=%d err=%v", mode, rIdx, n, err)
				}
			}

			// Error cases on EmitRepair / EmitRepairTo.
			if _, err := idx.EmitRepair(maxR, pool, unalignedEmit); !errors.Is(err, ErrCapacityExceeded) {
				t.Fatalf("EmitRepair(maxR) err = %v, want ErrCapacityExceeded", err)
			}
			if _, err := idx.EmitRepair(probeIDs[len(probeIDs)-1], pool, underEmit); !errors.Is(err, ErrWorkspaceTooSmall) {
				t.Fatalf("EmitRepair(underEmit) err = %v, want ErrWorkspaceTooSmall", err)
			}
			if _, err := idx.EmitRepairTo(probeIDs[len(probeIDs)-1], make([]byte, maxWire), pool, underEmit); !errors.Is(err, ErrWorkspaceTooSmall) {
				t.Fatalf("EmitRepairTo(underEmit) err = %v, want ErrWorkspaceTooSmall", err)
			}
			if _, err := idx.EmitRepairTo(0, make([]byte, S-1), nil, nil); !errors.Is(err, ErrInvalidSize) {
				t.Fatalf("EmitRepairTo(short dst) err = %v, want ErrInvalidSize", err)
			}
			// Overlapping dst and scratch must reject with ErrInvalidArgument.
			overlapBuf := make([]byte, emitSc+maxWire)
			if _, err := idx.EmitRepairTo(probeIDs[len(probeIDs)-1], overlapBuf[:maxWire], nil, overlapBuf[:emitSc]); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("EmitRepairTo(dst overlaps scratch) err = %v, want ErrInvalidArgument", err)
			}

			// Zero-alloc steady-state EmitRepairTo proof.
			sc1T := make([]byte, FountainRandomRepairIndexEmitScratchBytes(K, S, mode, 1))
			dst0 := make([]byte, maxWire)
			if a := testing.AllocsPerRun(20, func() {
				if _, err := idx.EmitRepairTo(probeIDs[len(probeIDs)-1], dst0, nil, sc1T); err != nil {
					t.Fatal(err)
				}
			}); a != 0 {
				t.Fatalf("mode %v EmitRepairTo allocated %.1f times/run, want 0", mode, a)
			}
		})
	}

	// Parent-encoder immutability & multi-index borrow protection (ALL 13 mutating methods blocked!).
	t.Run("parent_borrow_protection_and_concurrent_emit", func(t *testing.T) {
		pEnc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, pEnc)
		if err := pEnc.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}

		idx1, err := NewFountainRandomRepairIndex(pEnc, RandomRepairIndexModeBalanced, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = idx1.Close() })
		idx2, err := NewFountainRandomRepairIndex(pEnc, RandomRepairIndexModeCompact, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = idx2.Close() })

		// Every mutating method on pEnc MUST return ErrInvalidArgument while borrowed!
		if err := pEnc.Close(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed Close err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.Reset(K, S, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed Reset err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.ResetWithPolicy(K, S, nil, FountainCacheMinimal); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed ResetWithPolicy err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.AddSourcePacket(0, src[0]); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed AddSourcePacket err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.FinalizeSource(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed FinalizeSource err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.EncodeBlockFlat(flatSrc); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EncodeBlockFlat err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.EncodeBlock(src); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EncodeBlock err = %v, want ErrInvalidArgument", err)
		}
		if _, err := pEnc.EmitRepairTo(0, make([]byte, maxWire)); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EmitRepairTo err = %v, want ErrInvalidArgument", err)
		}
		if _, err := pEnc.EmitRepair(0); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EmitRepair err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.EmitRepairBatchTo(0, 2, make([]byte, 2*maxWire), maxWire, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EmitRepairBatchTo err = %v, want ErrInvalidArgument", err)
		}
		if _, err := pEnc.EmitRepairBatch(0, 2); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EmitRepairBatch err = %v, want ErrInvalidArgument", err)
		}
		if err := pEnc.EmitRepairSetTo([]uint32{0}, make([]byte, maxWire), maxWire, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EmitRepairSetTo err = %v, want ErrInvalidArgument", err)
		}
		if _, err := pEnc.EmitRepairSet([]uint32{0}); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("borrowed EmitRepairSet err = %v, want ErrInvalidArgument", err)
		}

		// Read-only const emit on parent encoder STILL works concurrently with 8-goroutine index emits!
		emitSc1 := FountainRandomRepairIndexEmitScratchBytes(K, S, RandomRepairIndexModeBalanced, 4)
		var wg sync.WaitGroup
		errCh := make(chan error, 32)
		startEmit := make(chan struct{})
		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				localSc := make([]byte, emitSc1)
				localDst := make([]byte, maxWire)
				<-startEmit
				for iter := 0; iter < 8; iter++ {
					pIdx := (id + iter) % len(probeIDs)
					rIdx := probeIDs[pIdx]
					var usePool *ThreadPool
					if id%2 == 0 {
						usePool = pool
					}
					n, err := idx1.EmitRepairTo(rIdx, localDst, usePool, localSc)
					if err != nil || n != len(ref[pIdx]) || !bytes.Equal(localDst[:n], ref[pIdx]) {
						errCh <- errors.New("concurrent idx1.EmitRepairTo mismatch")
						return
					}
					got2, err := idx2.EmitRepair(rIdx, usePool, nil)
					if err != nil || !bytes.Equal(got2, ref[pIdx]) {
						errCh <- errors.New("concurrent idx2.EmitRepair mismatch")
						return
					}
					gotC, err := pEnc.EmitRepairConst(rIdx, nil)
					if err != nil || !bytes.Equal(gotC, ref[pIdx]) {
						errCh <- errors.New("concurrent parent EmitRepairConst mismatch")
						return
					}
				}
			}(g)
		}
		close(startEmit)
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent index emit failed: %v", err)
		}

		// Idempotent double-Close on idx1 MUST NOT prematurely release idx2's borrow!
		if err := idx1.Close(); err != nil {
			t.Fatal(err)
		}
		if err := idx1.Close(); err != nil {
			t.Fatal(err)
		}
		if err := pEnc.Close(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("Close with idx2 still open err = %v, want ErrInvalidArgument", err)
		}

		// Copied-handle concurrent Close race on idx2.
		idx2Copy := *idx2
		var cwg sync.WaitGroup
		cErrCh := make(chan error, 16)
		start := make(chan struct{})
		for g := 0; g < 6; g++ {
			cwg.Add(1)
			go func(id int) {
				defer cwg.Done()
				h := idx2
				if id%2 == 1 {
					h = &idx2Copy
				}
				<-start
				for iter := 0; iter < 15; iter++ {
					if iter == 7 && id == 0 {
						if err := h.Close(); err != nil {
							cErrCh <- err
							return
						}
						continue
					}
					got, err := h.EmitRepair(probeIDs[iter%len(probeIDs)], nil, nil)
					if err != nil && !errors.Is(err, ErrClosed) {
						cErrCh <- err
						return
					}
					if err == nil && !bytes.Equal(got, ref[iter%len(probeIDs)]) {
						cErrCh <- errors.New("copied-handle idx2 EmitRepair mismatch")
						return
					}
				}
			}(g)
		}
		close(start)
		cwg.Wait()
		close(cErrCh)
		for err := range cErrCh {
			t.Fatalf("copied-handle idx2 close race error: %v", err)
		}
		if err := idx2.Close(); err != nil {
			t.Fatal(err)
		}

		// Now ALL indexes are closed: mutable EmitRepair, Reset, and Close MUST succeed!
		rep0, err := pEnc.EmitRepair(0)
		if err != nil || !bytes.Equal(rep0, ref[0]) {
			t.Fatalf("post-release mutable EmitRepair mismatch: err=%v", err)
		}
		if err := pEnc.Reset(K, S, nil); err != nil {
			t.Fatalf("post-release Reset: %v", err)
		}
		if err := pEnc.Close(); err != nil {
			t.Fatalf("post-release Close: %v", err)
		}
	})

	// Observable GC finalizer & parent-keepalive check.
	t.Run("random_repair_index_finalizer", func(t *testing.T) {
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

		fEnc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, fEnc)
		if err := fEnc.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}

		var targetID uint64
		var survivingIdx FountainRandomRepairIndex
		var survivingID uint64
		func() {
			abandoned, err := NewFountainRandomRepairIndex(fEnc, RandomRepairIndexModeBalanced, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			targetID = abandoned.state.id

			live, err := NewFountainRandomRepairIndex(fEnc, RandomRepairIndexModeFast, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			survivingID = live.state.id
			survivingIdx = *live
		}()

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
			if len(evs) != 1 || evs[0].kind != "FountainRandomRepairIndex" || evs[0].status != StatusOk {
				t.Fatalf("FountainRandomRepairIndex finalize events = %+v, want 1 Ok event", evs)
			}
			if len(survEvs) != 0 {
				t.Fatalf("surviving index copy unexpectedly finalized: %+v", survEvs)
			}
		} else {
			runtime.GC()
			runtime.GC()
		}

		// Surviving copy still emits bit-exact repairs!
		got, err := survivingIdx.EmitRepair(probeIDs[len(probeIDs)-1], nil, nil)
		if err != nil || !bytes.Equal(got, ref[len(probeIDs)-1]) {
			t.Fatalf("surviving index copy EmitRepair mismatch: err=%v", err)
		}
		if err := survivingIdx.Close(); err != nil {
			t.Fatalf("survivingIdx.Close(): %v", err)
		}
		// Wait briefly if default build hasn't finalized abandoned yet so registerClose(fEnc) succeeds cleanly.
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			if err := fEnc.Close(); err == nil {
				break
			}
			runtime.GC()
			time.Sleep(10 * time.Millisecond)
		}
		if err := fEnc.Close(); err != nil {
			t.Fatalf("fEnc.Close() after index GC/Close: %v", err)
		}
	})
}

// waitRWMutexWriterQueued deterministically waits until a writer goroutine has
// queued inside mu.Lock() while the caller holds mu.RLock(). Because Go's
// sync.RWMutex atomically marks readerCount negative upon Lock() entry,
// TryRLock() returns false the instant the writer parks — eliminating arbitrary
// sleeps.
func waitRWMutexWriterQueued(t *testing.T, mu *sync.RWMutex, label string) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		if !mu.TryRLock() {
			return
		}
		mu.RUnlock()
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for writer %s to queue on RWMutex", label)
		}
		runtime.Gosched()
	}
}

// TestWaveDRandomRepairIndexPoolCloseLockOrder is a deterministic whitebox +
// concurrent stress regression test proving NewFountainRandomRepairIndex upholds
// the package-wide lock DAG (index.mu -> enc.mu -> pool.mu) with zero AB-BA
// deadlocks against concurrent EmitRepairBatchConst + ThreadPool.Close().
func TestWaveDRandomRepairIndexPoolCloseLockOrder(t *testing.T) {
	const K uint32 = 32
	const S = 131
	maxWire := FountainMaxRepairWireBytes(S)

	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		copy(flatSrc[int(i)*S:(int(i)+1)*S], makePatternPacket(uint64(i+500), S))
	}

	t.Run("deterministic_whitebox_lock_order", func(t *testing.T) {
		// 1. Closed encoder + closed pool checks encoder closed FIRST and never leaks borrow.
		closedEnc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := closedEnc.Close(); err != nil {
			t.Fatal(err)
		}
		closedPool, err := NewThreadPool(2)
		if err != nil {
			t.Fatal(err)
		}
		if err := closedPool.Close(); err != nil {
			t.Fatal(err)
		}
		if _, err := NewFountainRandomRepairIndex(closedEnc, RandomRepairIndexModeBalanced, closedPool, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("closed enc + closed pool err = %v, want ErrClosed", err)
		}

		// 2. Open encoder + closed pool rolls back activeIndexes cleanly to 0.
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		if err := enc.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}
		if _, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexModeBalanced, closedPool, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("open enc + closed pool err = %v, want ErrClosed", err)
		}
		enc.state.mu.RLock()
		leaked := enc.state.activeIndexes
		enc.state.mu.RUnlock()
		if leaked != 0 {
			t.Fatalf("activeIndexes after closed pool = %d, want 0", leaked)
		}

		// 3. Error rollback with live pool (invalid mode & tiny scratch) leaves activeIndexes == 0.
		livePool, err := NewThreadPool(2)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, livePool)
		if _, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexMode(99), livePool, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("invalid mode with live pool err = %v, want ErrInvalidArgument", err)
		}
		if _, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexModeBalanced, livePool, make([]byte, 1)); !errors.Is(err, ErrWorkspaceTooSmall) {
			t.Fatalf("tiny scratch with live pool err = %v, want ErrWorkspaceTooSmall", err)
		}
		enc.state.mu.RLock()
		leaked = enc.state.activeIndexes
		enc.state.mu.RUnlock()
		if leaked != 0 {
			t.Fatalf("activeIndexes after live pool errors = %d, want 0", leaked)
		}

		// 4. Exact 3-goroutine deterministic lock-order interleaving:
		// G1 holds enc.state.mu.RLock() (like EmitRepairBatchConst before acquirePool).
		// G3 calls NewFountainRandomRepairIndex(enc, ..., pool, nil) -> MUST block on
		// enc.state.mu.Lock() WITHOUT holding pool.state.mu.RLock(), so G2's pool.Close()
		// succeeds immediately without deadlocking against G1!
		pool, err := NewThreadPool(2)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, pool)

		enc.state.mu.RLock()
		rlocked := true
		defer func() {
			if rlocked {
				enc.state.mu.RUnlock()
			}
		}()

		g3ErrCh := make(chan error, 1)
		go func() {
			idx, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexModeBalanced, pool, nil)
			if idx != nil {
				_ = idx.Close()
			}
			g3ErrCh <- err
		}()
		// Deterministically prove G3 has entered NewFountainRandomRepairIndex and
		// parked on enc.state.mu.Lock() before G2 calls pool.Close()!
		waitRWMutexWriterQueued(t, &enc.state.mu, "G3 NewFountainRandomRepairIndex enc.mu.Lock")

		g2ErrCh := make(chan error, 1)
		go func() {
			g2ErrCh <- pool.Close()
		}()

		// G2 MUST complete while G1 STILL holds enc.state.mu.RLock()!
		select {
		case err := <-g2ErrCh:
			if err != nil {
				t.Fatalf("G2 pool.Close() failed: %v", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("DEADLOCK: G2 pool.Close() blocked while G1 held enc.state.mu.RLock() and G3 called NewFountainRandomRepairIndex")
		}

		// G1 acquiring pool (while still holding enc.state.mu.RLock()) MUST return ErrClosed immediately!
		if _, _, err := acquirePool(pool, "test"); !errors.Is(err, ErrClosed) {
			t.Fatalf("G1 acquirePool after pool.Close() err = %v, want ErrClosed", err)
		}

		// Release G1's enc.state.mu.RLock() so G3 finishes and rolls back activeIndexes.
		enc.state.mu.RUnlock()
		rlocked = false

		select {
		case err := <-g3ErrCh:
			if !errors.Is(err, ErrClosed) {
				t.Fatalf("G3 NewFountainRandomRepairIndex err = %v, want ErrClosed", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("DEADLOCK: G3 NewFountainRandomRepairIndex hung after G1 released enc.state.mu.RLock()")
		}

		enc.state.mu.RLock()
		leaked = enc.state.activeIndexes
		enc.state.mu.RUnlock()
		if leaked != 0 {
			t.Fatalf("activeIndexes after G3 rollback = %d, want 0", leaked)
		}
		if err := enc.Close(); err != nil {
			t.Fatalf("enc.Close() after rollback failed: %v", err)
		}
	})

	t.Run("concurrent_emit_create_and_pool_close_stress", func(t *testing.T) {
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		if err := enc.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}

		batchSc := FountainEncoderConstEmitBatchScratchBytes(K, S, 4, 2)
		for round := 0; round < 16; round++ {
			pool, err := NewThreadPool(2)
			if err != nil {
				t.Fatal(err)
			}
			var wg sync.WaitGroup
			start := make(chan struct{})
			errCh := make(chan error, 16)

			// 2 concurrent EmitRepairBatchConstTo workers using pool.
			for w := 0; w < 2; w++ {
				wg.Add(1)
				go func(id int) {
					defer wg.Done()
					dst := make([]byte, 4*maxWire)
					sc := make([]byte, batchSc)
					<-start
					for i := 0; i < 6; i++ {
						err := enc.EmitRepairBatchConstTo(uint32(id*8+i), 4, dst, maxWire, nil, pool, sc)
						if err != nil && !errors.Is(err, ErrClosed) {
							errCh <- fmt.Errorf("EmitRepairBatchConstTo: %w", err)
							return
						}
					}
				}(w)
			}
			// 2 concurrent NewFountainRandomRepairIndex workers using pool.
			for w := 0; w < 2; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					<-start
					for i := 0; i < 4; i++ {
						idx, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexModeCompact, pool, nil)
						if err != nil {
							if !errors.Is(err, ErrClosed) {
								errCh <- fmt.Errorf("NewFountainRandomRepairIndex: %w", err)
								return
							}
							continue
						}
						if cerr := idx.Close(); cerr != nil {
							errCh <- fmt.Errorf("idx.Close: %w", cerr)
							return
						}
					}
				}()
			}
			// 1 concurrent error-path worker exercising rollback while pool closes.
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				for i := 0; i < 6; i++ {
					_, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexMode(99), pool, nil)
					if !errors.Is(err, ErrInvalidArgument) && !errors.Is(err, ErrClosed) {
						errCh <- fmt.Errorf("invalid-mode create: %w", err)
						return
					}
				}
			}()
			// 1 concurrent pool.Close() writer.
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				runtime.Gosched()
				if err := pool.Close(); err != nil {
					errCh <- fmt.Errorf("pool.Close: %w", err)
				}
			}()

			close(start)
			done := make(chan struct{})
			go func() {
				wg.Wait()
				close(done)
			}()
			select {
			case <-done:
			case <-time.After(5 * time.Second):
				t.Fatalf("DEADLOCK on stress round %d", round)
			}
			close(errCh)
			for err := range errCh {
				t.Fatalf("stress round %d failed: %v", round, err)
			}
			enc.state.mu.RLock()
			leaked := enc.state.activeIndexes
			enc.state.mu.RUnlock()
			if leaked != 0 {
				t.Fatalf("round %d leaked activeIndexes = %d", round, leaked)
			}
		}
	})
}

// TestWaveDRandomRepairIndexCloseLinearizable proves that concurrent Close()
// calls (including across copied handle aliases) never return nil before the
// parent encoder's activeIndexes borrow count has been decremented.
func TestWaveDRandomRepairIndexCloseLinearizable(t *testing.T) {
	const K uint32 = 32
	const S = 131

	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		copy(flatSrc[int(i)*S:(int(i)+1)*S], makePatternPacket(uint64(i+700), S))
	}

	t.Run("deterministic_whitebox_close_linearizability", func(t *testing.T) {
		enc, err := NewFountainEncoder(K, S, nil)
		if err != nil {
			t.Fatal(err)
		}
		registerClose(t, enc)
		if err := enc.EncodeBlockFlat(flatSrc); err != nil {
			t.Fatal(err)
		}
		idx, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexModeCompact, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = idx.Close() })
		idxCopy := *idx

		// Pause G1 inside idx.Close() right at parent.mu.Lock() by holding enc.state.mu.RLock().
		enc.state.mu.RLock()
		rlocked := true
		defer func() {
			if rlocked {
				enc.state.mu.RUnlock()
			}
		}()

		g1Done := make(chan error, 1)
		go func() {
			g1Done <- idx.Close()
		}()
		// Deterministically prove G1 is parked at parent.mu.Lock() inside idx.Close()!
		waitRWMutexWriterQueued(t, &enc.state.mu, "G1 idx.Close parent.mu.Lock")

		// At this exact point, G1 has destroyed st.ptr and is waiting to decrement
		// parent.activeIndexes. Directly assert st.mu is STILL locked (catching any
		// premature st.mu.Unlock() deterministically) and activeIndexes is still 1!
		if idx.state.mu.TryLock() {
			idx.state.mu.Unlock()
			t.Fatal("LINEARIZABILITY BUG: idx.state.mu was unlocked before parent.activeIndexes-- completed")
		}
		if enc.state.activeIndexes != 1 {
			t.Fatalf("enc.state.activeIndexes = %d while G1 parked at parent.mu.Lock(), want 1", enc.state.activeIndexes)
		}

		// Launch G2 calling idxCopy.Close(): G2 MUST block on st.mu.Lock() until G1
		// has decremented parent.activeIndexes (never returning early while enc is still borrowed!).
		g2Started := make(chan struct{})
		g2Done := make(chan error, 1)
		go func() {
			close(g2Started)
			g2Done <- idxCopy.Close()
		}()
		<-g2Started
		runtime.Gosched()
		select {
		case err := <-g2Done:
			t.Fatalf("LINEARIZABILITY BUG: concurrent idxCopy.Close() returned %v before parent.activeIndexes-- completed", err)
		default:
		}

		enc.state.mu.RUnlock()
		rlocked = false

		select {
		case err := <-g1Done:
			if err != nil {
				t.Fatalf("G1 idx.Close() err = %v", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("G1 idx.Close() timed out")
		}
		select {
		case err := <-g2Done:
			if err != nil {
				t.Fatalf("G2 idxCopy.Close() err = %v", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("G2 idxCopy.Close() timed out")
		}
		enc.state.mu.RLock()
		postActive := enc.state.activeIndexes
		enc.state.mu.RUnlock()
		if postActive != 0 {
			t.Fatalf("post-Close enc.state.activeIndexes = %d, want 0", postActive)
		}

		// Both aliases must report ErrClosed and parent Reset/Close must succeed immediately.
		if _, err := idx.EmitRepair(0, nil, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("post-Close idx.EmitRepair err = %v, want ErrClosed", err)
		}
		if _, err := idxCopy.EmitRepair(0, nil, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("post-Close idxCopy.EmitRepair err = %v, want ErrClosed", err)
		}
		if err := enc.Reset(K, S, nil); err != nil {
			t.Fatalf("immediate enc.Reset() after linearizable Close failed: %v", err)
		}
		if err := enc.Close(); err != nil {
			t.Fatalf("immediate enc.Close() after linearizable Close failed: %v", err)
		}
	})

	t.Run("concurrent_alias_close_then_immediate_parent_mutate", func(t *testing.T) {
		for round := 0; round < 32; round++ {
			enc, err := NewFountainEncoder(K, S, nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := enc.EncodeBlockFlat(flatSrc); err != nil {
				_ = enc.Close()
				t.Fatal(err)
			}
			idx, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexModeCompact, nil, nil)
			if err != nil {
				_ = enc.Close()
				t.Fatal(err)
			}
			idxCopy := *idx

			var wg sync.WaitGroup
			start := make(chan struct{})
			errCh := make(chan error, 8)
			for g := 0; g < 4; g++ {
				wg.Add(1)
				go func(id int) {
					defer wg.Done()
					h := idx
					if id%2 == 1 {
						h = &idxCopy
					}
					<-start
					if err := h.Close(); err != nil {
						errCh <- fmt.Errorf("alias Close: %w", err)
						return
					}
					// Immediately mutate/close parent the instant Close() returns nil!
					if round%2 == 0 {
						if err := enc.Close(); err != nil {
							errCh <- fmt.Errorf("immediate enc.Close() after Close(): %w", err)
							return
						}
					} else {
						if err := enc.Reset(K, S, nil); err != nil {
							errCh <- fmt.Errorf("immediate enc.Reset() after Close(): %w", err)
							return
						}
					}
				}(g)
			}
			close(start)
			wg.Wait()
			close(errCh)
			for err := range errCh {
				_ = enc.Close()
				t.Fatalf("round %d failed: %v", round, err)
			}
			if _, err := idx.EmitRepair(0, nil, nil); !errors.Is(err, ErrClosed) {
				_ = enc.Close()
				t.Fatalf("round %d post-Close idx.EmitRepair err = %v, want ErrClosed", round, err)
			}
			if _, err := idxCopy.EmitRepair(0, nil, nil); !errors.Is(err, ErrClosed) {
				_ = enc.Close()
				t.Fatalf("round %d post-Close idxCopy.EmitRepair err = %v, want ErrClosed", round, err)
			}
			if err := enc.Close(); err != nil {
				t.Fatalf("round %d cleanup enc.Close(): %v", round, err)
			}
		}
	})
}

func TestWaveDFountainDecoderVerifyExtraPacket(t *testing.T) {
	const K uint32 = 32
	const S = 65 // odd size
	maxR := FountainMaxRepairCount(K)

	// Sizing checks.
	sc1T := FountainDecoderVerifyExtraScratchBytes(K, S, nil, 1)
	sc4T := FountainDecoderVerifyExtraScratchBytes(K, S, nil, 4)
	if sc1T == 0 || sc4T == 0 {
		t.Fatalf("VerifyExtraScratchBytes returned 0: 1T=%d 4T=%d", sc1T, sc4T)
	}
	if FountainDecoderVerifyExtraScratchBytes(0, S, nil, 1) != 0 ||
		FountainDecoderVerifyExtraScratchBytes(K, 0, nil, 1) != 0 ||
		FountainDecoderVerifyExtraScratchBytes(K, S, nil, MaxThreads+1) != 0 {
		t.Fatal("invalid VerifyExtraScratchBytes did not return 0")
	}

	// Nil and zero-value decoders return (false, ErrClosed).
	var nilDec *FountainDecoder
	var zeroDec FountainDecoder
	for _, h := range []*FountainDecoder{nilDec, &zeroDec} {
		if ok, err := h.VerifyExtraPacket(0, make([]byte, S), nil, nil); ok || !errors.Is(err, ErrClosed) {
			t.Fatalf("nil/zero VerifyExtraPacket = (%v, %v), want (false, ErrClosed)", ok, err)
		}
	}

	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, pool)

	src := make([][]byte, K)
	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i)+9300, S)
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

	// Generate repairs spanning all 3 tiers + horizon.
	repairIndices := []uint32{0, 1, 2, 224, 65504, 65505, maxR - 2, maxR - 1}
	reps, err := enc.EmitRepairSet(repairIndices)
	if err != nil {
		t.Fatal(err)
	}
	repPIDs := make([]uint32, len(repairIndices))
	for i, rIdx := range repairIndices {
		pid, ok := FountainRepairPacketID(K, rIdx)
		if !ok {
			t.Fatalf("FountainRepairPacketID(%d) failed", rIdx)
		}
		repPIDs[i] = pid
	}

	dec, err := NewFountainDecoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, dec)

	// 1. Exact C99 preflight precedence: NeedMorePackets BEFORE out-of-horizon ID / empty data / tiny scratch!
	// Use K=30 (T=32) where math.MaxUint32 (0xFFFFFFFF) is genuinely out-of-horizon so NeedMorePackets > CapacityExceeded is proved.
	dec30, err := NewFountainDecoder(30, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, dec30)
	if ok, err := dec30.VerifyExtraPacket(math.MaxUint32, nil, nil, make([]byte, 1)); ok || !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("unready K=30 out-of-horizon VerifyExtraPacket = (%v, %v), want (false, ErrNeedMorePackets)", ok, err)
	}
	if ok, err := dec.VerifyExtraPacket(0, nil, nil, make([]byte, 1)); ok || !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("unready K=32 VerifyExtraPacket = (%v, %v), want (false, ErrNeedMorePackets)", ok, err)
	}

	// Feed 27 surviving sources (5..31) + 5 repairs (0, 1, 2, 224, 65505) so repPIDs[5] IS resident first!
	for i := uint32(5); i < K; i++ {
		if err := dec.AddPacket(i, src[i]); err != nil {
			t.Fatal(err)
		}
	}
	for _, r := range []int{0, 1, 2, 3, 5} {
		if err := dec.AddPacket(repPIDs[r], reps[r]); err != nil {
			t.Fatal(err)
		}
	}
	// Prove repPIDs[5] is physically resident (ErrDuplicatePacket) before displacing it with source 4!
	if ok, err := dec.VerifyExtraPacket(repPIDs[5], reps[5], nil, make([]byte, 1)); ok || !errors.Is(err, ErrDuplicatePacket) {
		t.Fatalf("resident 5th repair repPIDs[5] = (%v, %v), want (false, ErrDuplicatePacket)", ok, err)
	}
	// Feed 28th source (src[4]): displaces the surplus 5th repair repPIDs[5] from the canonical K-packet set!
	if err := dec.AddPacket(4, src[4]); err != nil {
		t.Fatal(err)
	}

	// 2. Preflight precedence on ready decoder: CapacityExceeded -> DuplicatePacket -> InvalidSize -> WorkspaceTooSmall.
	if ok, err := dec.VerifyExtraPacket(4, nil, nil, make([]byte, 1)); ok || !errors.Is(err, ErrDuplicatePacket) {
		t.Fatalf("duplicate canonical source = (%v, %v), want (false, ErrDuplicatePacket)", ok, err)
	}
	if ok, err := dec.VerifyExtraPacket(repPIDs[0], reps[0], nil, make([]byte, 1)); ok || !errors.Is(err, ErrDuplicatePacket) {
		t.Fatalf("duplicate canonical repair = (%v, %v), want (false, ErrDuplicatePacket)", ok, err)
	}
	if ok, err := dec.VerifyExtraPacket(repPIDs[4], nil, nil, make([]byte, 1)); ok || !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("empty extra packet = (%v, %v), want (false, ErrInvalidSize)", ok, err)
	}
	if ok, err := dec.VerifyExtraPacket(repPIDs[4], reps[4][:len(reps[4])-1], nil, make([]byte, 1)); ok || !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("short extra packet = (%v, %v), want (false, ErrInvalidSize)", ok, err)
	}
	if ok, err := dec.VerifyExtraPacket(repPIDs[4], reps[4], pool, make([]byte, sc4T-1)); ok || !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("sc4T-1 extra packet = (%v, %v), want (false, ErrWorkspaceTooSmall)", ok, err)
	}
	// Aliasing data with scratch MUST return (false, ErrInvalidArgument) — distinct from corruption (false, nil)!
	aliasBuf := make([]byte, sc1T+len(reps[4]))
	copy(aliasBuf[:len(reps[4])], reps[4])
	if ok, err := dec.VerifyExtraPacket(repPIDs[4], aliasBuf[:len(reps[4])], nil, aliasBuf[:sc1T]); ok || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("aliased data/scratch = (%v, %v), want (false, ErrInvalidArgument)", ok, err)
	}

	// CapacityExceeded on ready K=30 (T=32): max valid repair packetID is K + (2^32 - T) - 1 = 0xFFFFFFFD,
	// so math.MaxUint32 (0xFFFFFFFF) is out-of-horizon!
	for i := uint32(0); i < 30; i++ {
		if err := dec30.AddPacket(i, src[i]); err != nil {
			t.Fatal(err)
		}
	}
	if ok, err := dec30.VerifyExtraPacket(math.MaxUint32, nil, nil, make([]byte, 1)); ok || !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("out-of-horizon packetID=0xFFFFFFFF (K=30, T=32) = (%v, %v), want (false, ErrCapacityExceeded)", ok, err)
	}

	// 3. Honest extra packets (missing source 0, extra Tier-3 repair, displaced surplus repair repPIDs[5], horizon repair) -> (true, nil)!
	unalignedSc := make([]byte, sc4T+1)[1:]
	for _, tc := range []struct {
		name string
		pid  uint32
		pkt  []byte
	}{
		{"missing_source_0", 0, src[0]},
		{"extra_tier3_65504", repPIDs[4], reps[4]},
		{"displaced_surplus_65505", repPIDs[5], reps[5]},
		{"horizon_maxR_minus_1", repPIDs[7], reps[7]},
	} {
		if ok, err := dec.VerifyExtraPacket(tc.pid, tc.pkt, pool, unalignedSc); !ok || err != nil {
			t.Fatalf("honest %s = (%v, %v), want (true, nil)", tc.name, ok, err)
		}
		// Single-bit corruption catch at first, middle, and last byte -> (false, nil)!
		for _, pos := range []int{0, len(tc.pkt) / 2, len(tc.pkt) - 1} {
			bad := append([]byte(nil), tc.pkt...)
			bad[pos] ^= 0x01
			if ok, err := dec.VerifyExtraPacket(tc.pid, bad, pool, unalignedSc); ok || err != nil {
				t.Fatalf("corrupted %s byte[%d] = (%v, %v), want (false, nil)", tc.name, pos, ok, err)
			}
		}
	}

	// 4. Decode succeeds bit-exact after VerifyExtraPacket (zero mutation) AND VerifyExtraPacket still works post-Decode!
	decoded, err := dec.Decode()
	if err != nil {
		t.Fatal(err)
	}
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(decoded[i], src[i]) {
			t.Fatalf("post-VerifyExtraPacket Decode mismatch at %d", i)
		}
	}
	if ok, err := dec.VerifyExtraPacket(repPIDs[6], reps[6], nil, nil); !ok || err != nil {
		t.Fatalf("post-Decode VerifyExtraPacket = (%v, %v), want (true, nil)", ok, err)
	}

	// 5. Zero-alloc hot path on preallocated VerifyExtraPacket.
	sc1Buf := make([]byte, sc1T)
	if a := testing.AllocsPerRun(20, func() {
		if ok, err := dec.VerifyExtraPacket(repPIDs[4], reps[4], nil, sc1Buf); !ok || err != nil {
			t.Fatalf("VerifyExtraPacket = (%v, %v)", ok, err)
		}
	}); a != 0 {
		t.Fatalf("VerifyExtraPacket allocated %.1f times/run, want 0", a)
	}

	// 6. 8-goroutine quiescent concurrent VerifyExtraPacket under -race (barrier-synchronized)!
	badRep := append([]byte(nil), reps[4]...)
	badRep[17] ^= 0x80
	var wg sync.WaitGroup
	errCh := make(chan error, 32)
	startVerify := make(chan struct{})
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			localSc := make([]byte, sc4T)
			<-startVerify
			for iter := 0; iter < 10; iter++ {
				var usePool *ThreadPool
				if (id+iter)%2 == 0 {
					usePool = pool
				}
				if (id+iter)%3 == 0 {
					ok, err := dec.VerifyExtraPacket(repPIDs[4], badRep, usePool, localSc)
					if ok || err != nil {
						errCh <- errors.New("concurrent VerifyExtraPacket missed corruption")
						return
					}
				} else {
					ok, err := dec.VerifyExtraPacket(repPIDs[5], reps[5], usePool, localSc)
					if !ok || err != nil {
						errCh <- errors.New("concurrent VerifyExtraPacket rejected honest surplus")
						return
					}
				}
			}
		}(g)
	}
	close(startVerify)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent VerifyExtraPacket failed: %v", err)
	}
}

func TestWaveDFountainDecodePlan(t *testing.T) {
	const K uint32 = 32
	const S = 131 // odd payload size
	maxWire := FountainMaxRepairWireBytes(S)
	maxR := FountainMaxRepairCount(K)

	// Nil and zero-value plan handles fail cleanly with ErrClosed / 0.
	var nilPlan *FountainDecodePlan
	var zeroPlan FountainDecodePlan
	for _, h := range []*FountainDecodePlan{nilPlan, &zeroPlan} {
		if err := h.Close(); err != nil {
			t.Fatalf("nil/zero Close err = %v, want nil", err)
		}
		if h.SourceCount() != 0 || h.DomainSize() != 0 || h.InputPacketCount() != 0 ||
			h.LostSourceCount() != 0 || h.DenseBlockCount() != 0 || h.SparseRepairCount() != 0 ||
			h.ActiveTier() != TierInvalid || h.PlanStripeScratchBytes(S, 1) != 0 {
			t.Fatal("nil/zero FountainDecodePlan accessors returned non-zero")
		}
		if _, err := h.DecodeStripe(S, nil, nil, nil, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("nil/zero DecodeStripe err = %v, want ErrClosed", err)
		}
		if _, err := h.DecodeStripeContiguous(S, nil, 0, nil, nil, 0, nil, nil); !errors.Is(err, ErrClosed) {
			t.Fatalf("nil/zero DecodeStripeContiguous err = %v, want ErrClosed", err)
		}
	}

	// Build geometry: 24 surviving sources (8..31) + 8 mixed-tier repairs spanning Tier 1/2/3 + 2^32-1!
	repairIndices := []uint32{0, 1, 2, 223, 224, 65503, 65504, maxR - 1}
	ids := make([]uint32, 0, K)
	for i := uint32(8); i < K; i++ {
		ids = append(ids, i)
	}
	for _, rIdx := range repairIndices {
		pid, ok := FountainRepairPacketID(K, rIdx)
		if !ok {
			t.Fatalf("FountainRepairPacketID(%d) failed", rIdx)
		}
		ids = append(ids, pid)
	}

	// Sizing helpers & invalid args.
	wsBytes := FountainDecodePlanWorkspaceBytes(K, ids, nil)
	initSc := FountainDecodePlanInitScratchBytes(K, ids, nil, 4)
	consSc := FountainDecodePlanStripeScratchBytes(K, S, K, nil, 4)
	if wsBytes == 0 || initSc == 0 || consSc == 0 {
		t.Fatalf("plan sizing returned 0: ws=%d init=%d cons=%d", wsBytes, initSc, consSc)
	}
	if FountainDecodePlanWorkspaceBytes(0, ids, nil) != 0 ||
		FountainDecodePlanInitScratchBytes(K, nil, nil, 1) != 0 ||
		FountainDecodePlanStripeScratchBytes(K, 0, K, nil, 1) != 0 ||
		FountainDecodePlanStripeScratchBytes(K, S, K, nil, MaxThreads+1) != 0 {
		t.Fatal("invalid plan sizing did not return 0")
	}

	pool, err := NewThreadPool(4)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, pool)

	// NewFountainDecodePlan preflight & aliasing checks.
	if _, err := NewFountainDecodePlan(0, ids, nil, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("k=0 err = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewFountainDecodePlan(K, nil, nil, nil, nil); !errors.Is(err, ErrNeedMorePackets) {
		t.Fatalf("empty ids err = %v, want ErrNeedMorePackets", err)
	}
	if _, err := NewFountainDecodePlan(K, []uint32{0, 0}, nil, nil, nil); !errors.Is(err, ErrDuplicatePacket) {
		t.Fatalf("duplicate ids err = %v, want ErrDuplicatePacket", err)
	}
	if _, err := NewFountainDecodePlan(30, []uint32{math.MaxUint32}, nil, nil, nil); !errors.Is(err, ErrCapacityExceeded) {
		t.Fatalf("out-of-horizon id err = %v, want ErrCapacityExceeded", err)
	}
	if _, err := NewFountainDecodePlan(K, ids, nil, pool, make([]byte, initSc-1)); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("initSc-1 err = %v, want ErrWorkspaceTooSmall", err)
	}
	cfgAlias := DefaultFountainConfig()
	cfgBytes := unsafe.Slice((*byte)(unsafe.Pointer(&cfgAlias)), int(unsafe.Sizeof(cfgAlias)))
	if _, err := NewFountainDecodePlan(K, ids, &cfgAlias, nil, cfgBytes[:1]); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("cfg overlaps initScratch err = %v, want ErrInvalidArgument", err)
	}

	// Create plan using unaligned (+1 byte) exact initScratch and then mutate caller's ids copy!
	idsCopy := append([]uint32(nil), ids...)
	plan, err := NewFountainDecodePlan(K, idsCopy, nil, pool, make([]byte, initSc+1)[1:])
	if err != nil {
		t.Fatalf("NewFountainDecodePlan: %v", err)
	}
	registerClose(t, plan)
	for i := range idsCopy {
		idsCopy[i] = 0xDEADBEEF
	}

	// Verify all 7 plan accessors & tight stripe scratch bound <= conservative bound.
	if plan.SourceCount() != K ||
		plan.DomainSize() != FountainDomainSize(K) ||
		plan.InputPacketCount() != K ||
		plan.LostSourceCount() != 8 ||
		plan.ActiveTier() != Tier32 {
		t.Fatalf("plan accessors mismatch: K=%d T=%d in=%d lost=%d dense=%d sparse=%d tier=%v",
			plan.SourceCount(), plan.DomainSize(), plan.InputPacketCount(), plan.LostSourceCount(),
			plan.DenseBlockCount(), plan.SparseRepairCount(), plan.ActiveTier())
	}
	planSc4 := plan.PlanStripeScratchBytes(S, 4)
	planSc1 := plan.PlanStripeScratchBytes(S, 1)
	if planSc4 == 0 || planSc1 == 0 || planSc4 > consSc {
		t.Fatalf("PlanStripeScratchBytes invalid: 1T=%d 4T=%d cons=%d", planSc1, planSc4, consSc)
	}

	// Prepare 4 distinct stripes sharing the exact same erasure geometry!
	const numStripes = 4
	type stripeData struct {
		src      [][]byte
		flatSrc  []byte
		pkts     [][]byte
		contigIn []byte
		inStride int
		inLens   []int
	}
	stripes := make([]stripeData, numStripes)
	enc, err := NewFountainEncoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, enc)
	inStride := maxWire + 8
	for stIdx := 0; stIdx < numStripes; stIdx++ {
		sd := stripeData{
			src:      make([][]byte, K),
			flatSrc:  make([]byte, int(K)*S),
			pkts:     make([][]byte, 0, K),
			contigIn: bytes.Repeat([]byte{0xEE}, int(K)*inStride),
			inStride: inStride,
			inLens:   make([]int, K),
		}
		for i := uint32(0); i < K; i++ {
			sd.src[i] = makePatternPacket(uint64(stIdx*1000+int(i)+1), S)
			copy(sd.flatSrc[int(i)*S:(int(i)+1)*S], sd.src[i])
		}
		if err := enc.EncodeBlockFlat(sd.flatSrc); err != nil {
			t.Fatal(err)
		}
		reps, err := enc.EmitRepairSet(repairIndices)
		if err != nil {
			t.Fatal(err)
		}
		for i := uint32(8); i < K; i++ {
			sd.pkts = append(sd.pkts, sd.src[i])
		}
		sd.pkts = append(sd.pkts, reps...)
		for i, p := range sd.pkts {
			copy(sd.contigIn[i*inStride:], p)
			if i == 0 {
				sd.inLens[i] = maxWire // padded surviving source test
			} else {
				sd.inLens[i] = len(p)
			}
		}
		stripes[stIdx] = sd
	}

	// 1. DecodeStripe with nil surviving source slots (zero wasted copies!) + non-nil lost slots.
	unalignedStripeSc := make([]byte, planSc4+1)[1:]
	outNilSurv := make([][]byte, K)
	for i := uint32(0); i < 8; i++ {
		outNilSurv[i] = make([]byte, S+5) // verify >= S trailing slack is allowed & untouched
		for b := S; b < S+5; b++ {
			outNilSurv[i][b] = 0xAA
		}
	}
	statsNilSurv, err := plan.DecodeStripe(S, stripes[0].pkts, outNilSurv, pool, unalignedStripeSc)
	if err != nil {
		t.Fatalf("DecodeStripe(nil surviving): %v", err)
	}
	if statsNilSurv.Regime != RegimeADirect || statsNilSurv.LostSourceCount != 8 || statsNilSurv.RepairUsedCount != 8 ||
		statsNilSurv.MaxCoord != math.MaxUint32 ||
		plan.DenseBlockCount() != 0 || plan.SparseRepairCount() != 0 ||
		plan.DenseBlockCount() != statsNilSurv.DenseBlockCount ||
		plan.SparseRepairCount() != statsNilSurv.SparseRepairCount {
		t.Fatalf("DecodeStripe stats/plan mismatch: stats=%+v planDense=%d planSparse=%d",
			statsNilSurv, plan.DenseBlockCount(), plan.SparseRepairCount())
	}
	// Also verify Regime-B/C dense-block + sparse-repair split with DirectCauchyMaxErasures=0
	// and DenseBlockMinPackets=2 ({0,1,2} forms 1 dense block; remaining 5 repairs are sparse).
	cfgDense := DefaultFountainConfig().WithDirectCauchyMaxErasures(0).WithDenseBlockMinPackets(2)
	planDense, err := NewFountainDecodePlan(K, ids, &cfgDense, nil, nil)
	if err != nil {
		t.Fatalf("NewFountainDecodePlan(dense): %v", err)
	}
	registerClose(t, planDense)
	denseOut := make([]byte, int(K)*S)
	statsDense, err := planDense.DecodeStripeContiguous(S, stripes[0].contigIn, inStride, nil, denseOut, 0, nil, nil)
	if err != nil {
		t.Fatalf("planDense.DecodeStripeContiguous: %v", err)
	}
	if !bytes.Equal(denseOut, stripes[0].flatSrc) {
		t.Fatal("planDense.DecodeStripeContiguous payload mismatch")
	}
	if statsDense.Regime == RegimeADirect ||
		planDense.DenseBlockCount() != 1 || planDense.SparseRepairCount() != 5 ||
		planDense.DenseBlockCount() != statsDense.DenseBlockCount ||
		planDense.SparseRepairCount() != statsDense.SparseRepairCount {
		t.Fatalf("planDense split mismatch: regime=%v plan=(dense=%d, sparse=%d) stats=(dense=%d, sparse=%d), want non-RegimeA (1, 5)",
			statsDense.Regime, planDense.DenseBlockCount(), planDense.SparseRepairCount(),
			statsDense.DenseBlockCount, statsDense.SparseRepairCount)
	}
	for i := uint32(0); i < 8; i++ {
		if !bytes.Equal(outNilSurv[i][:S], stripes[0].src[i]) {
			t.Fatalf("DecodeStripe lost source %d mismatch", i)
		}
		for b := S; b < S+5; b++ {
			if outNilSurv[i][b] != 0xAA {
				t.Fatalf("DecodeStripe clobbered slack byte %d of source %d", b, i)
			}
		}
	}
	for i := uint32(8); i < K; i++ {
		if outNilSurv[i] != nil {
			t.Fatalf("surviving slot %d unexpectedly non-nil", i)
		}
	}

	// 2. DecodeStripe error cases: nil lost slot, short non-nil slot, wrong counts, overlap, undersized scratch.
	badLostOut := make([][]byte, K)
	for i := uint32(1); i < 8; i++ { // slot 0 (lost!) left nil!
		badLostOut[i] = make([]byte, S)
	}
	if _, err := plan.DecodeStripe(S, stripes[0].pkts, badLostOut, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("DecodeStripe(nil lost slot) err = %v, want ErrInvalidArgument", err)
	}
	// Prove nil lost slot (ErrInvalidArgument) precedes undersized scratch (ErrWorkspaceTooSmall).
	if _, err := plan.DecodeStripe(S, stripes[0].pkts, badLostOut, nil, make([]byte, 1)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("DecodeStripe(nil lost slot + tiny scratch) err = %v, want ErrInvalidArgument", err)
	}
	shortOut := make([][]byte, K)
	for i := uint32(0); i < 8; i++ {
		shortOut[i] = make([]byte, S)
	}
	shortOut[3] = make([]byte, S-1)
	if _, err := plan.DecodeStripe(S, stripes[0].pkts, shortOut, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("DecodeStripe(short out slot) err = %v, want ErrInvalidSize", err)
	}
	if _, err := plan.DecodeStripe(S, stripes[0].pkts[:2], outNilSurv, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("DecodeStripe(wrong packet count) err = %v, want ErrInvalidSize", err)
	}
	if _, err := plan.DecodeStripe(S, stripes[0].pkts, outNilSurv, pool, make([]byte, planSc4-1)); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("DecodeStripe(planSc4-1) err = %v, want ErrWorkspaceTooSmall", err)
	}
	// Pairwise overlapping outSources must be rejected with ErrInvalidArgument.
	dupOut := make([][]byte, K)
	sharedRow := make([]byte, S)
	for i := uint32(0); i < 8; i++ {
		dupOut[i] = make([]byte, S)
	}
	dupOut[0] = sharedRow
	dupOut[1] = sharedRow
	if _, err := plan.DecodeStripe(S, stripes[0].pkts, dupOut, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("DecodeStripe(overlapping outputs) err = %v, want ErrInvalidArgument", err)
	}

	// 3. DecodeStripeContiguous: custom strides + explicit lens + canonical nil lens + error checks + 0 allocs!
	outStride := S + 9
	contigOut := make([]byte, int(K)*outStride)
	statsContig, err := plan.DecodeStripeContiguous(
		S, stripes[1].contigIn, inStride, stripes[1].inLens, contigOut, outStride, pool, unalignedStripeSc)
	if err != nil {
		t.Fatalf("DecodeStripeContiguous(explicit lens): %v", err)
	}
	if statsContig != statsNilSurv {
		t.Fatalf("DecodeStripeContiguous stats mismatch: %+v vs %+v", statsContig, statsNilSurv)
	}
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(contigOut[int(i)*outStride:int(i)*outStride+S], stripes[1].src[i]) {
			t.Fatalf("DecodeStripeContiguous row %d mismatch", i)
		}
	}
	// Error precedence: empty packetsData (both nil & explicit lens -> ErrInvalidSize), packetLens overlap -> ErrInvalidArgument, planSc4-1 -> ErrWorkspaceTooSmall.
	if _, err := plan.DecodeStripeContiguous(S, nil, inStride, nil, contigOut, outStride, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("DecodeStripeContiguous(empty data, nil lens) err = %v, want ErrInvalidSize", err)
	}
	if _, err := plan.DecodeStripeContiguous(S, nil, inStride, stripes[1].inLens, contigOut, outStride, nil, nil); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("DecodeStripeContiguous(empty data, explicit lens) err = %v, want ErrInvalidSize", err)
	}
	if _, err := plan.DecodeStripeContiguous(S, stripes[1].contigIn, inStride, nil, contigOut, outStride, pool, make([]byte, planSc4-1)); !errors.Is(err, ErrWorkspaceTooSmall) {
		t.Fatalf("DecodeStripeContiguous(planSc4-1) err = %v, want ErrWorkspaceTooSmall", err)
	}
	aliasLens := unsafe.Slice((*int)(unsafe.Pointer(&contigOut[0])), int(K))
	for i := range aliasLens {
		aliasLens[i] = S
	}
	if _, err := plan.DecodeStripeContiguous(S, stripes[1].contigIn, inStride, aliasLens, contigOut, outStride, nil, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("DecodeStripeContiguous(packetLens overlaps dst) err = %v, want ErrInvalidArgument", err)
	}

	// Zero-alloc steady-state DecodeStripeContiguous(packetLens == nil).
	flatOut := make([]byte, int(K)*S)
	sc1Buf := make([]byte, planSc1)
	if a := testing.AllocsPerRun(20, func() {
		if _, err := plan.DecodeStripeContiguous(S, stripes[2].contigIn, inStride, nil, flatOut, 0, nil, sc1Buf); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Fatalf("DecodeStripeContiguous(nil lens) allocated %.1f times/run, want 0", a)
	}
	if !bytes.Equal(flatOut, stripes[2].flatSrc) {
		t.Fatal("DecodeStripeContiguous(nil lens) payload mismatch")
	}

	// 4. 8-goroutine concurrent DecodeStripe (with nil surviving slots) + DecodeStripeContiguous under -race (barrier-synchronized)!
	var wg sync.WaitGroup
	errCh := make(chan error, 32)
	startDecode := make(chan struct{})
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			localSc := make([]byte, planSc4)
			localFlat := make([]byte, int(K)*S)
			localOuts := make([][]byte, K)
			for i := uint32(0); i < 8; i++ {
				localOuts[i] = make([]byte, S)
			}
			<-startDecode
			for iter := 0; iter < 6; iter++ {
				st := stripes[(id+iter)%numStripes]
				var usePool *ThreadPool
				if (id+iter)%2 == 0 {
					usePool = pool
				}
				if (id+iter)%2 == 0 {
					if _, err := plan.DecodeStripe(S, st.pkts, localOuts, usePool, localSc); err != nil {
						errCh <- err
						return
					}
					for i := uint32(0); i < 8; i++ {
						if !bytes.Equal(localOuts[i], st.src[i]) {
							errCh <- errors.New("concurrent DecodeStripe mismatch")
							return
						}
					}
				} else {
					if _, err := plan.DecodeStripeContiguous(S, st.contigIn, inStride, nil, localFlat, 0, usePool, localSc); err != nil {
						errCh <- err
						return
					}
					if !bytes.Equal(localFlat, st.flatSrc) {
						errCh <- errors.New("concurrent DecodeStripeContiguous mismatch")
						return
					}
				}
			}
		}(g)
	}
	close(startDecode)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent FountainDecodePlan decode failed: %v", err)
	}

	// 5. Observable GC finalizer & copied-handle close safety.
	t.Run("decode_plan_finalizer_and_copy_close", func(t *testing.T) {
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
		var survivingPlan FountainDecodePlan
		var survivingID uint64
		func() {
			p1, err := NewFountainDecodePlan(K, ids, nil, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			targetID = p1.state.id

			p2, err := NewFountainDecodePlan(K, ids, nil, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			survivingID = p2.state.id
			survivingPlan = *p2
		}()
		registerClose(t, &survivingPlan)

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
			if len(evs) != 1 || evs[0].kind != "FountainDecodePlan" || evs[0].status != StatusOk {
				t.Fatalf("FountainDecodePlan finalize events = %+v, want 1 Ok event", evs)
			}
			if len(survEvs) != 0 {
				t.Fatalf("surviving plan copy unexpectedly finalized: %+v", survEvs)
			}
		} else {
			runtime.GC()
			runtime.GC()
		}

		if survivingPlan.SourceCount() != K {
			t.Fatalf("survivingPlan.SourceCount() = %d, want %d", survivingPlan.SourceCount(), K)
		}
	})
}

// TestWaveDEmbeddedStructBuffersCGOCheck proves that all Wave-D APIs (including
// FountainDecodePlan.DecodeStripe, DecodeStripeContiguous, VerifyExtraPacket,
// NewFountainRandomRepairIndex, idx.EmitRepair*, and NewFountainDecodePlan)
// succeed cleanly without panicking under BOTH default GODEBUG=cgocheck=1 AND
// GOEXPERIMENT=cgocheck2 even when caller payload and scratch byte slices are
// backed by pointer-bearing Go structs (e.g., sync.Pool / ring-buffer nodes).
func TestWaveDEmbeddedStructBuffersCGOCheck(t *testing.T) {
	type embeddedPktNode struct {
		next *embeddedPktNode
		data [2048]byte
	}
	type embeddedScratchNode struct {
		next *embeddedScratchNode
		buf  [4 * 1024 * 1024]byte
	}

	const K uint32 = 16
	const S = 131 // odd payload size
	maxWire := FountainMaxRepairWireBytes(S)

	// Build a linked chain of pointer-bearing Go structs (next != nil!) so every
	// slice passed to CGO sits inside a Go heap allocation holding an unpinned Go pointer.
	anchorPkt := &embeddedPktNode{}
	anchorSc := &embeddedScratchNode{}
	newEmbeddedSlice := func(n int) []byte {
		node := &embeddedPktNode{next: anchorPkt}
		anchorPkt = node
		return node.data[:n]
	}
	newEmbeddedScratch := func(n int) []byte {
		if n > len(anchorSc.buf) {
			t.Fatalf("scratch size %d exceeds embeddedScratchNode capacity %d", n, len(anchorSc.buf))
		}
		node := &embeddedScratchNode{next: anchorSc}
		anchorSc = node
		return node.buf[:n]
	}

	src := make([][]byte, K)
	flatSrc := make([]byte, int(K)*S)
	for i := uint32(0); i < K; i++ {
		src[i] = makePatternPacket(uint64(i+901), S)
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

	// 1. F2-A NewFountainRandomRepairIndex + EmitRepairTo + EmitRepair with embedded-struct scratch & dst!
	idxInitSc := newEmbeddedScratch(FountainRandomRepairIndexInitScratchBytes(K, S, RandomRepairIndexModeCompact, 1))
	idx, err := NewFountainRandomRepairIndex(enc, RandomRepairIndexModeCompact, nil, idxInitSc)
	if err != nil {
		t.Fatalf("NewFountainRandomRepairIndex(embedded scratch): %v", err)
	}
	registerClose(t, idx)

	idxEmitSc := newEmbeddedScratch(FountainRandomRepairIndexEmitScratchBytes(K, S, RandomRepairIndexModeCompact, 1))
	repIndices := []uint32{0, 1, 224, 65504, 65505}
	repWire := make([][]byte, len(repIndices))
	for i, rIdx := range repIndices {
		dst := newEmbeddedSlice(maxWire)
		n, err := idx.EmitRepairTo(rIdx, dst, nil, idxEmitSc)
		if err != nil {
			t.Fatalf("idx.EmitRepairTo(%d, embedded): %v", rIdx, err)
		}
		repWire[i] = dst[:n]
	}
	repOwned, err := idx.EmitRepair(repIndices[4], nil, idxEmitSc)
	if err != nil || !bytes.Equal(repOwned, repWire[4]) {
		t.Fatalf("idx.EmitRepair(embedded scratch) mismatch: err=%v", err)
	}

	// 2. 7.4a VerifyExtraPacket with embedded-struct data & scratch!
	dec, err := NewFountainDecoder(K, S, nil)
	if err != nil {
		t.Fatal(err)
	}
	registerClose(t, dec)
	for i := uint32(4); i < K; i++ {
		if err := dec.AddPacket(i, src[i]); err != nil {
			t.Fatal(err)
		}
	}
	for r := 0; r < 4; r++ {
		pid, ok := FountainRepairPacketID(K, repIndices[r])
		if !ok {
			t.Fatal("FountainRepairPacketID failed")
		}
		if err := dec.AddPacket(pid, repWire[r]); err != nil {
			t.Fatal(err)
		}
	}
	extraPID, ok := FountainRepairPacketID(K, repIndices[4])
	if !ok {
		t.Fatal("FountainRepairPacketID failed")
	}
	verifySc := newEmbeddedScratch(FountainDecoderVerifyExtraScratchBytes(K, S, nil, 1))
	if ok, err := dec.VerifyExtraPacket(extraPID, repWire[4], nil, verifySc); !ok || err != nil {
		t.Fatalf("VerifyExtraPacket(embedded data+scratch) = (%v, %v), want (true, nil)", ok, err)
	}

	// 3. 7.5a NewFountainDecodePlan + DecodeStripe (embedded packets, outSources & scratch, nil surviving slots!)
	// + DecodeStripeContiguous (embedded packetsData, dst & scratch)!
	ids := make([]uint32, 0, K)
	pktsEmbedded := make([][]byte, 0, K)
	for i := uint32(4); i < K; i++ {
		ids = append(ids, i)
		sBuf := newEmbeddedSlice(S)
		copy(sBuf, src[i])
		pktsEmbedded = append(pktsEmbedded, sBuf)
	}
	for r := 0; r < 4; r++ {
		pid, _ := FountainRepairPacketID(K, repIndices[r])
		ids = append(ids, pid)
		pktsEmbedded = append(pktsEmbedded, repWire[r])
	}

	planInitSc := newEmbeddedScratch(FountainDecodePlanInitScratchBytes(K, ids, nil, 1))
	plan, err := NewFountainDecodePlan(K, ids, nil, nil, planInitSc)
	if err != nil {
		t.Fatalf("NewFountainDecodePlan(embedded scratch): %v", err)
	}
	registerClose(t, plan)

	stripeSc := newEmbeddedScratch(plan.PlanStripeScratchBytes(S, 1))
	outEmbedded := make([][]byte, K)
	for i := uint32(0); i < 4; i++ {
		outEmbedded[i] = newEmbeddedSlice(S)
	}
	if _, err := plan.DecodeStripe(S, pktsEmbedded, outEmbedded, nil, stripeSc); err != nil {
		t.Fatalf("plan.DecodeStripe(embedded packets+out+scratch): %v", err)
	}
	for i := uint32(0); i < 4; i++ {
		if !bytes.Equal(outEmbedded[i], src[i]) {
			t.Fatalf("DecodeStripe(embedded) mismatch at lost source %d", i)
		}
	}

	inStride := maxWire
	contigIn := newEmbeddedScratch(int(K) * inStride)
	for i, pkt := range pktsEmbedded {
		copy(contigIn[i*inStride:], pkt)
	}
	contigOut := newEmbeddedScratch(int(K) * S)
	if _, err := plan.DecodeStripeContiguous(S, contigIn, inStride, nil, contigOut, 0, nil, stripeSc); err != nil {
		t.Fatalf("plan.DecodeStripeContiguous(embedded in+out+scratch): %v", err)
	}
	if !bytes.Equal(contigOut, flatSrc) {
		t.Fatal("DecodeStripeContiguous(embedded) payload mismatch")
	}

	runtime.KeepAlive(anchorPkt)
	runtime.KeepAlive(anchorSc)
}

// FuzzFountainWaveD exercises all 4 Wave D Mode 1 features end-to-end:
//   - F3-Alt: FountainConfig.IncrementalEpochRebase bit-exact parity vs default
//   - F2-A:   FountainRandomRepairIndex across Balanced/Fast/Compact + parent borrow guard
//   - 7.4a:   FountainDecoder.VerifyExtraPacket honest acceptance + single-bit corruption catch
//   - 7.5a:   FountainDecodePlan multi-stripe DecodeStripe (nil surviving slots) & DecodeStripeContiguous
func FuzzFountainWaveD(f *testing.F) {
	f.Add(uint8(8), uint16(17), uint8(0), uint8(0), uint8(1), uint32(0), uint8(0x01), uint16(3))
	f.Add(uint8(16), uint16(65), uint8(1), uint8(1), uint8(3), uint32(224), uint8(0x80), uint16(7))
	f.Add(uint8(32), uint16(131), uint8(2), uint8(2), uint8(5), uint32(65504), uint8(0x40), uint16(19))
	f.Add(uint8(1), uint16(1), uint8(0), uint8(0), uint8(1), uint32(0), uint8(0x01), uint16(1))
	f.Add(uint8(24), uint16(33), uint8(1), uint8(2), uint8(4), uint32(131072), uint8(0xFF), uint16(42))

	f.Fuzz(func(t *testing.T, rawK uint8, rawS uint16, rawPolicy uint8, rawMode uint8, rawLost uint8, rawBaseRep uint32, flipMask uint8, seed uint16) {
		K := uint32(rawK%48) + 1
		S := int(rawS%192) + 1
		policy := FountainCachePolicy(rawPolicy % 3)
		mode := RandomRepairIndexMode(rawMode % 3)
		lostCount := uint32(rawLost) % (K + 1)
		if lostCount == 0 {
			lostCount = 1
		}
		if flipMask == 0 {
			flipMask = 1
		}

		maxR := FountainMaxRepairCount(K)
		if maxR <= lostCount+2 {
			return
		}
		baseRep := rawBaseRep % (maxR - lostCount - 2)

		flatSrc1 := make([]byte, int(K)*S)
		flatSrc2 := make([]byte, int(K)*S)
		src1 := make([][]byte, K)
		src2 := make([][]byte, K)
		for i := uint32(0); i < K; i++ {
			src1[i] = makePatternPacket(uint64(seed)*100+uint64(i)+1, S)
			src2[i] = makePatternPacket(uint64(seed)*100+uint64(i)+5001, S)
			copy(flatSrc1[int(i)*S:(int(i)+1)*S], src1[i])
			copy(flatSrc2[int(i)*S:(int(i)+1)*S], src2[i])
		}

		// 1. F3-Alt: IncrementalEpochRebase=true vs false bit-exactness.
		cfgOn := DefaultFountainConfig().WithIncrementalEpochRebase(true)
		cfgOff := DefaultFountainConfig().WithIncrementalEpochRebase(false)
		encOn, err := NewFountainEncoderWithPolicy(K, S, &cfgOn, policy)
		if err != nil {
			t.Fatalf("NewFountainEncoderWithPolicy(on): %v", err)
		}
		defer encOn.Close()
		encOff, err := NewFountainEncoderWithPolicy(K, S, &cfgOff, policy)
		if err != nil {
			t.Fatalf("NewFountainEncoderWithPolicy(off): %v", err)
		}
		defer encOff.Close()

		if !encOn.IncrementalEpochRebase() || encOff.IncrementalEpochRebase() {
			t.Fatal("IncrementalEpochRebase flag mismatch")
		}
		if err := encOn.EncodeBlockFlat(flatSrc1); err != nil {
			t.Fatalf("encOn.EncodeBlockFlat: %v", err)
		}
		if err := encOff.EncodeBlockFlat(flatSrc1); err != nil {
			t.Fatalf("encOff.EncodeBlockFlat: %v", err)
		}

		repIndices := make([]uint32, lostCount+1)
		for r := uint32(0); r < lostCount+1; r++ {
			repIndices[r] = baseRep + r
		}
		repsOn, err := encOn.EmitRepairSet(repIndices)
		if err != nil {
			t.Fatalf("encOn.EmitRepairSet: %v", err)
		}
		repsOff, err := encOff.EmitRepairSet(repIndices)
		if err != nil {
			t.Fatalf("encOff.EmitRepairSet: %v", err)
		}
		if len(repsOn) != len(repIndices) || len(repsOff) != len(repIndices) {
			t.Fatalf("EmitRepairSet len mismatch: on=%d off=%d want=%d", len(repsOn), len(repsOff), len(repIndices))
		}
		for i := range repsOn {
			if len(repsOn[i]) == 0 || !bytes.Equal(repsOn[i], repsOff[i]) {
				t.Fatalf("F3-Alt repair[%d] mismatch for K=%d S=%d rIdx=%d", i, K, S, repIndices[i])
			}
		}

		// 2. F2-A: FountainRandomRepairIndex parity + parent borrow guard.
		idx, err := NewFountainRandomRepairIndex(encOn, mode, nil, nil)
		if err != nil {
			t.Fatalf("NewFountainRandomRepairIndex(mode=%v): %v", mode, err)
		}
		if err := encOn.Close(); !errors.Is(err, ErrInvalidArgument) {
			_ = idx.Close()
			t.Fatalf("borrowed encOn.Close() err = %v, want ErrInvalidArgument", err)
		}
		idxRep, err := idx.EmitRepair(repIndices[lostCount], nil, nil)
		if err != nil {
			_ = idx.Close()
			t.Fatalf("idx.EmitRepair: %v", err)
		}
		if !bytes.Equal(idxRep, repsOn[lostCount]) {
			_ = idx.Close()
			t.Fatalf("F2-A mismatch for K=%d S=%d mode=%v rIdx=%d", K, S, mode, repIndices[lostCount])
		}
		if err := idx.Close(); err != nil {
			t.Fatalf("idx.Close: %v", err)
		}

		// 3. 7.4a: FountainDecoder.VerifyExtraPacket honest + bit-flipped corruption catch.
		dec, err := NewFountainDecoder(K, S, nil)
		if err != nil {
			t.Fatalf("NewFountainDecoder: %v", err)
		}
		defer dec.Close()

		planIDs := make([]uint32, 0, K)
		stripe1Pkts := make([][]byte, 0, K)
		for i := lostCount; i < K; i++ {
			if err := dec.AddPacket(i, src1[i]); err != nil {
				t.Fatalf("dec.AddPacket(src %d): %v", i, err)
			}
			planIDs = append(planIDs, i)
			stripe1Pkts = append(stripe1Pkts, src1[i])
		}
		for r := uint32(0); r < lostCount; r++ {
			pid, ok := FountainRepairPacketID(K, repIndices[r])
			if !ok {
				t.Fatalf("FountainRepairPacketID(%d) failed", repIndices[r])
			}
			if err := dec.AddPacket(pid, repsOn[r]); err != nil {
				t.Fatalf("dec.AddPacket(rep %d): %v", pid, err)
			}
			planIDs = append(planIDs, pid)
			stripe1Pkts = append(stripe1Pkts, repsOn[r])
		}

		extraPID, ok := FountainRepairPacketID(K, repIndices[lostCount])
		if !ok {
			t.Fatalf("FountainRepairPacketID(extra) failed")
		}
		consistent, err := dec.VerifyExtraPacket(extraPID, repsOn[lostCount], nil, nil)
		if err != nil || !consistent {
			t.Fatalf("VerifyExtraPacket(honest) = (%v, %v), want (true, nil)", consistent, err)
		}
		corruptExtra := append([]byte(nil), repsOn[lostCount]...)
		corruptExtra[int(seed)%len(corruptExtra)] ^= flipMask
		consistentBad, err := dec.VerifyExtraPacket(extraPID, corruptExtra, nil, nil)
		if err != nil || consistentBad {
			t.Fatalf("VerifyExtraPacket(corrupt) = (%v, %v), want (false, nil)", consistentBad, err)
		}

		// 4. 7.5a: FountainDecodePlan multi-stripe DecodeStripe (nil surviving) & DecodeStripeContiguous.
		plan, err := NewFountainDecodePlan(K, planIDs, nil, nil, nil)
		if err != nil {
			t.Fatalf("NewFountainDecodePlan: %v", err)
		}
		defer plan.Close()

		// Stripe 1 via DecodeStripe with nil surviving slots.
		out1 := make([][]byte, K)
		for i := uint32(0); i < lostCount; i++ {
			out1[i] = make([]byte, S)
		}
		if _, err := plan.DecodeStripe(S, stripe1Pkts, out1, nil, nil); err != nil {
			t.Fatalf("plan.DecodeStripe(stripe1): %v", err)
		}
		for i := uint32(0); i < lostCount; i++ {
			if !bytes.Equal(out1[i], src1[i]) {
				t.Fatalf("DecodeStripe stripe1 mismatch at %d", i)
			}
		}

		// Stripe 2 via DecodeStripeContiguous.
		if err := encOff.EncodeBlockFlat(flatSrc2); err != nil {
			t.Fatalf("encOff.EncodeBlockFlat(stripe2): %v", err)
		}
		reps2, err := encOff.EmitRepairSet(repIndices[:lostCount])
		if err != nil {
			t.Fatalf("encOff.EmitRepairSet(stripe2): %v", err)
		}
		maxWire := FountainMaxRepairWireBytes(S)
		contigIn2 := make([]byte, int(K)*maxWire)
		row := 0
		for i := lostCount; i < K; i++ {
			copy(contigIn2[row*maxWire:], src2[i])
			row++
		}
		for r := uint32(0); r < lostCount; r++ {
			copy(contigIn2[row*maxWire:], reps2[r])
			row++
		}
		flatOut2 := make([]byte, int(K)*S)
		planSc := make([]byte, plan.PlanStripeScratchBytes(S, 1))
		if _, err := plan.DecodeStripeContiguous(S, contigIn2, maxWire, nil, flatOut2, 0, nil, planSc); err != nil {
			t.Fatalf("plan.DecodeStripeContiguous(stripe2): %v", err)
		}
		if !bytes.Equal(flatOut2, flatSrc2) {
			t.Fatalf("DecodeStripeContiguous stripe2 mismatch for K=%d S=%d", K, S)
		}
	})
}

// FuzzStreamRoundTrip exercises Mode 2 StreamEncoder / StreamDecoder,
// SetVerifyWireConsistency, burst erasure recovery, and compact wire framing.
func FuzzStreamRoundTrip(f *testing.F) {
	f.Add(uint8(0), uint8(0), uint8(0), uint16(33), uint32(0x000F0000), uint8(1), uint8(0))
	f.Add(uint8(1), uint8(1), uint8(1), uint16(65), uint32(0x00FF00F0), uint8(2), uint8(1))
	f.Add(uint8(2), uint8(0), uint8(1), uint16(17), uint32(0x0000003C), uint8(1), uint8(1))
	f.Add(uint8(0), uint8(1), uint8(0), uint16(1), uint32(0x00000005), uint8(0), uint8(0))

	f.Fuzz(func(t *testing.T, rawW uint8, rawField uint8, rawSched uint8, rawS uint16, dropMask uint32, rawExtra uint8, rawVerify uint8) {
		ws := []uint32{16, 32, 64}
		W := ws[int(rawW)%len(ws)]
		S := int(rawS%192) + 1
		field := StreamParityGF16
		if rawField%2 == 1 {
			field = StreamParityGF32
		}
		sched := StreamChunkFlat256
		if rawSched%2 == 1 {
			sched = StreamChunkDyadicRamp
		}
		strictVerify := rawVerify%2 == 1

		cfg := NewStreamConfig(W, S).
			WithParityField(field).
			WithChunkSchedule(sched).
			WithKeySeed(uint32(rawS) ^ 0xA5A5)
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

		if err := dec.SetVerifyWireConsistency(strictVerify); err != nil {
			t.Fatalf("SetVerifyWireConsistency: %v", err)
		}
		if got, err := dec.VerifyWireConsistency(); err != nil || got != strictVerify {
			t.Fatalf("VerifyWireConsistency = (%v, %v), want (%v, nil)", got, err, strictVerify)
		}

		// Stream totalPkts = int(W) packets so every erasure remains inside the
		// causal window W, delaying repairs until after bursts so multi-erasure
		// dense Cauchy / Stage 3 solves are thoroughly exercised.
		totalPkts := int(W)
		if totalPkts > 32 {
			totalPkts = 32
		}
		truth := make([][]byte, totalPkts)
		delivered := make([]bool, totalPkts)
		dropped := make([]bool, totalPkts)
		lostCount := 0
		for seq := 0; seq < totalPkts; seq++ {
			truth[seq] = makePatternPacket(uint64(seq)+uint64(rawS)*10+1, S)
		}

		maxDrops := totalPkts / 2
		if maxDrops > 12 {
			maxDrops = 12
		}
		popBuf := make([]byte, S)
		repairBuf := make([]byte, enc.RepairWireBytes())

		recoveredCount := 0
		drain := func() {
			for {
				seq, ok, err := dec.PopRecoveredTo(popBuf)
				if err != nil {
					t.Fatalf("PopRecoveredTo: %v", err)
				}
				if !ok {
					return
				}
				if seq >= uint64(totalPkts) {
					t.Fatalf("recovered out-of-range seq %d", seq)
				}
				if !dropped[seq] {
					t.Fatalf("recovered unexpected non-dropped seq %d", seq)
				}
				if delivered[seq] {
					t.Fatalf("duplicate recovered pop for seq %d", seq)
				}
				recoveredCount++
				if recoveredCount > lostCount {
					t.Fatalf("recovered pop count %d exceeded lostCount %d", recoveredCount, lostCount)
				}
				if !bytes.Equal(popBuf, truth[seq]) {
					t.Fatalf("recovered payload mismatch at seq %d", seq)
				}
				delivered[seq] = true
			}
		}

		submitCompactRepair := func(label string) {
			hdr, n, err := enc.EmitRepairTo(repairBuf)
			if err != nil || n != len(repairBuf) {
				t.Fatalf("%s EmitRepairTo: n=%d err=%v", label, n, err)
			}
			cWire, err := hdr.MarshalCompact()
			if err != nil {
				t.Fatalf("%s hdr.MarshalCompact: %v", label, err)
			}
			gotHdr, consumed, err := UnmarshalRepairHeaderCompact(cWire)
			if err != nil || consumed != len(cWire) ||
				gotHdr.WinStart != hdr.WinStart ||
				gotHdr.WinEndExclusive != hdr.WinEndExclusive ||
				gotHdr.RepairCoord != hdr.RepairCoord ||
				gotHdr.Flags != hdr.Flags {
				t.Fatalf("%s M2-Var roundtrip mismatch: got=%+v want=%+v err=%v", label, gotHdr, hdr, err)
			}
			if err := dec.AddRepairPacket(gotHdr, repairBuf); err != nil {
				t.Fatalf("%s dec.AddRepairPacket: %v", label, err)
			}
		}

		pendingBurstDrops := 0
		for seq := 0; seq < totalPkts; seq++ {
			if err := enc.AddSourcePacket(uint64(seq), truth[seq]); err != nil {
				t.Fatalf("enc.AddSourcePacket(%d): %v", seq, err)
			}
			drop := ((dropMask>>uint(seq))&1) == 1 && lostCount < maxDrops
			if drop {
				dropped[seq] = true
				lostCount++
				pendingBurstDrops++
			} else {
				if err := dec.AddSourcePacket(uint64(seq), truth[seq]); err != nil {
					t.Fatalf("dec.AddSourcePacket(%d): %v", seq, err)
				}
				delivered[seq] = true
				// Emit delayed repairs after a burst ends (exercises multi-erasure recovery).
				if pendingBurstDrops > 0 {
					for r := 0; r < pendingBurstDrops; r++ {
						submitCompactRepair("burst")
					}
					pendingBurstDrops = 0
				}
			}
			drain()
		}

		// Emit tail repairs covering any final burst plus extra redundant checks.
		extra := int(rawExtra%3) + 1
		for r := 0; r < pendingBurstDrops+extra; r++ {
			submitCompactRepair("tail")
			drain()
		}

		if recoveredCount != lostCount {
			t.Fatalf("recoveredCount = %d, want lostCount = %d (W=%d S=%d field=%v)", recoveredCount, lostCount, W, S, field)
		}
		for seq := 0; seq < totalPkts; seq++ {
			if !delivered[seq] {
				t.Fatalf("seq %d not recovered (W=%d S=%d field=%v lost=%d)", seq, W, S, field, lostCount)
			}
		}
	})
}
