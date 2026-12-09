// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

// Command fountain_demo demonstrates Serval Mode 1 (Exact-MDS Horizon-Free
// Block Fountain) in Go:
//  1. Streaming online source ingestion (AddSourcePacket + FinalizeSource)
//  2. Lazy zero-shuffle Tier 1 -> Tier 2 -> Tier 3 repair emission (including 2^32-1 horizon)
//  3. Odd payload size S = 1409 bytes wire framing
//  4. 60% systematic loss decoded with exact K packets (0.000% overhead)
//  5. Strict encoder/decoder thread-count independence (T_enc = 4 -> T_dec = 1)
package main

import (
	"bytes"
	"fmt"
	"os"

	"github.com/catid/serval/examples/go/serval"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "fountain_demo error: %v\n", err)
		os.Exit(1)
	}
}

func run() (retErr error) {
	const (
		K uint32 = 100  // Non-power-of-two source block (T = 128)
		S int    = 1409 // Arbitrary odd payload size in bytes
	)

	// 1. Generate deterministic source packets.
	src := make([][]byte, K)
	for i := uint32(0); i < K; i++ {
		pkt := make([]byte, S)
		for b := 0; b < S; b++ {
			pkt[b] = byte(((uint64(i) * 131) ^ (uint64(b) * 17) ^ 0x5A) & 0xFF)
		}
		src[i] = pkt
	}

	// 2. Create encoder (4 threads) and decoder (1 thread) to demonstrate T_enc != T_dec.
	encCfg := serval.DefaultFountainConfig().WithNumThreads(4)
	enc, err := serval.NewFountainEncoder(K, S, &encCfg)
	if err != nil {
		return err
	}
	defer func() {
		if cErr := enc.Close(); cErr != nil && retErr == nil {
			retErr = cErr
		}
	}()

	// 3. Stream source packets incrementally (online ctz(idx+1) tournament IFFT).
	for i := uint32(0); i < K; i++ {
		if err := enc.AddSourcePacket(i, src[i]); err != nil {
			return err
		}
	}
	if err := enc.FinalizeSource(); err != nil {
		return err
	}

	// 4. Lazily emit 60 repairs spanning ALL THREE Artin-Schreier field tiers
	//    without re-encoding, including the deep 2^32 - 1 coordinate horizon!
	type tierBatch struct {
		name         string
		indices      []uint32
		expectedTier serval.Tier
	}
	maxRepairIdx := serval.FountainMaxRepairCount(K) - 1
	batches := []tierBatch{
		{name: "Tier 1 (GF256)", indices: makeRange(0, 20), expectedTier: serval.Tier8},
		{name: "Tier 2 (GF65536)", indices: makeRange(128, 20), expectedTier: serval.Tier16},
		{name: "Tier 3 (GF2^32 + horizon)", indices: append(makeRange(100000, 19), maxRepairIdx), expectedTier: serval.Tier32},
	}

	type wirePacket struct {
		id   uint32
		data []byte
	}
	repairs := make([]wirePacket, 0, 60)
	for _, b := range batches {
		pkts, err := enc.EmitRepairSet(b.indices)
		if err != nil {
			return err
		}
		if enc.ActiveTier() != b.expectedTier {
			return fmt.Errorf("unexpected active tier %v (expected %v)", enc.ActiveTier(), b.expectedTier)
		}
		firstCoord, okFirst := serval.FountainRepairCoord(K, b.indices[0])
		lastCoord, okLast := serval.FountainRepairCoord(K, b.indices[len(b.indices)-1])
		if !okFirst || !okLast {
			return fmt.Errorf("invalid repair coordinate range for batch %q", b.name)
		}
		fmt.Printf("  emitted %2d repairs [%s]: coords %d..%d, wire=%d B\n",
			len(pkts), b.name, firstCoord, lastCoord, len(pkts[len(pkts)-1]))
		for j, rIdx := range b.indices {
			pid, ok := serval.FountainRepairPacketID(K, rIdx)
			if !ok {
				return fmt.Errorf("invalid repair index %d", rIdx)
			}
			repairs = append(repairs, wirePacket{id: pid, data: pkts[j]})
		}
	}

	// 5. Simulate 60% systematic loss: keep 40 source packets + 60 mixed-tier repairs
	//    (exact K = 100 received packets -> 0.000% reception overhead).
	decCfg := serval.DefaultFountainConfig().WithNumThreads(1)
	dec, err := serval.NewFountainDecoder(K, S, &decCfg)
	if err != nil {
		return err
	}
	defer func() {
		if cErr := dec.Close(); cErr != nil && retErr == nil {
			retErr = cErr
		}
	}()

	keptSources := uint32(0)
	for i := uint32(0); i < K; i++ {
		if (i % 5) < 2 {
			if err := dec.AddPacket(i, src[i]); err != nil {
				return err
			}
			keptSources++
		}
	}
	for _, rp := range repairs {
		if err := dec.AddPacket(rp.id, rp.data); err != nil {
			return err
		}
	}
	if !dec.CanDecode() {
		return fmt.Errorf("expected CanDecode() == true (received=%d/%d)", dec.ReceivedCount(), K)
	}

	recovered, err := dec.Decode()
	if err != nil {
		return err
	}

	// 6. Verify 100% bit-exact reconstruction.
	for i := uint32(0); i < K; i++ {
		if !bytes.Equal(src[i], recovered[i]) {
			return fmt.Errorf("verification mismatch at source packet %d", i)
		}
	}

	stats, err := dec.LastStats()
	if err != nil {
		return err
	}
	domainT := enc.DomainSize()
	tEnc := enc.NumThreads()
	tDec := dec.NumThreads()

	// Close handles cleanly BEFORE reporting PASS.
	if err := dec.Close(); err != nil {
		return err
	}
	if err := enc.Close(); err != nil {
		return err
	}

	fmt.Printf("fountain_demo: PASS — K=%d (T=%d) x %d B via %s (T_enc=%d -> T_dec=%d) | "+
		"kept %d src + %d mixed-tier repairs (max_coord=%#x, %s, regime=%s) | 100%% bit-exact verified!\n",
		K, domainT, S, serval.ActiveISAName(), tEnc, tDec,
		keptSources, stats.RepairUsedCount, stats.MaxCoord, stats.ActiveTier, stats.Regime)
	return nil
}

func makeRange(start, count uint32) []uint32 {
	out := make([]uint32, count)
	for i := uint32(0); i < count; i++ {
		out[i] = start + i
	}
	return out
}
