// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

// Command stream_demo demonstrates Serval Mode 2 (Zero-Delay Causal
// Sliding-Window Streaming FEC) in Go using poll-based recovery:
//  1. Zero-buffering-delay causal systematic ingestion & on-demand repairs
//  2. Mid-burst early causal recovery via PopRecoveredTo
//  3. Batched repair emission & ingestion (EmitRepairBatch / AddRepairBatch)
//  4. Receiver cumulative-prefix ACK window advancement (AdvanceWindow)
//  5. Asymmetric encoder/decoder thread counts (T_enc = 2 -> T_dec = 1)
package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"

	"github.com/catid/serval/examples/go/serval"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "stream_demo error: %v\n", err)
		os.Exit(1)
	}
}

func run() (retErr error) {
	const (
		totalPackets uint64 = 512
		S            int    = 1409 // Arbitrary odd payload size
	)
	baseCfg := serval.NewStreamConfig(256, S).
		WithParityField(serval.StreamParityGF16).
		WithChunkSchedule(serval.StreamChunkFlat256).
		WithKeySeed(0x2026)
	encCfg := baseCfg.WithNumThreads(2)
	decCfg := baseCfg.WithNumThreads(1)

	wireLen := serval.StreamRepairWireBytes(S, baseCfg.ParityField)

	// Prepare deterministic payloads and 3 erasure bursts:
	//   - Burst 1: [40..47]   (8 packets)
	//   - Burst 2: [56..67]   (12 packets, staggered with Burst 1)
	//   - Burst 3: [280..311] (32-packet contiguous burst)
	truth := make([][]byte, totalPackets)
	dropped := make([]bool, totalPackets)
	totalDropped := uint64(0)
	for seq := uint64(0); seq < totalPackets; seq++ {
		pkt := make([]byte, S)
		for b := 0; b < S; b++ {
			pkt[b] = byte(((seq * 97) ^ (uint64(b) * 31) ^ 0xA5) & 0xFF)
		}
		binary.LittleEndian.PutUint64(pkt[:8], seq)
		truth[seq] = pkt
		if (seq >= 40 && seq < 48) || (seq >= 56 && seq < 68) || (seq >= 280 && seq < 312) {
			dropped[seq] = true
			totalDropped++
		}
	}

	enc, err := serval.NewStreamEncoder(encCfg)
	if err != nil {
		return err
	}
	defer func() {
		if cErr := enc.Close(); cErr != nil && retErr == nil {
			retErr = cErr
		}
	}()

	dec, err := serval.NewStreamDecoder(decCfg)
	if err != nil {
		return err
	}
	defer func() {
		if cErr := dec.Close(); cErr != nil && retErr == nil {
			retErr = cErr
		}
	}()

	delivered := make([]bool, totalPackets)
	recoveredMask := make([]bool, totalPackets)
	ackedSeq := uint64(0)
	totalRecovered := uint64(0)
	earlyBurst1 := uint64(0)
	scratchPkt := make([]byte, S)
	repairBuf := make([]byte, wireLen)

	advanceContiguousAck := func() {
		for ackedSeq < totalPackets && delivered[ackedSeq] {
			ackedSeq++
		}
	}

	drainAndVerify := func() error {
		for {
			seq, ok, err := dec.PopRecoveredTo(scratchPkt)
			if err != nil {
				return err
			}
			if !ok {
				advanceContiguousAck()
				return nil
			}
			if seq >= totalPackets {
				return fmt.Errorf("recovered out-of-range seq %d", seq)
			}
			if delivered[seq] {
				return fmt.Errorf("duplicate delivery for seq=%d", seq)
			}
			if !bytes.Equal(scratchPkt, truth[seq]) {
				return fmt.Errorf("recovered payload mismatch at seq=%d", seq)
			}
			delivered[seq] = true
			recoveredMask[seq] = true
			totalRecovered++
		}
	}

	// Stream packets causally one-by-one with zero block-buffering latency.
	for seq := uint64(0); seq < totalPackets; seq++ {
		if err := enc.AddSourcePacket(seq, truth[seq]); err != nil {
			return err
		}
		if !dropped[seq] {
			delivered[seq] = true
			if err := dec.AddSourcePacket(seq, truth[seq]); err != nil {
				return err
			}
			if err := drainAndVerify(); err != nil {
				return err
			}
		}

		// At seq == 50 (after Burst 1, before Burst 2 even starts): emit 8 single repairs.
		if seq == 50 {
			for r := 0; r < 8; r++ {
				hdr, n, err := enc.EmitRepairTo(repairBuf)
				if err != nil {
					return err
				}
				if err := dec.AddRepairPacket(hdr, repairBuf[:n]); err != nil {
					return err
				}
				if err := drainAndVerify(); err != nil {
					return err
				}
			}
			earlyBurst1 = totalRecovered
		}

		// At seq == 72 (after Burst 2): emit batched 12 repairs, verify cumulative
		// delivery reaches 73, and advance the encoder's sliding window using the ACK.
		if seq == 72 {
			hdrs, reps, err := enc.EmitRepairBatch(12)
			if err != nil {
				return err
			}
			if err := dec.AddRepairBatch(hdrs, reps); err != nil {
				return err
			}
			if err := drainAndVerify(); err != nil {
				return err
			}
			if ackedSeq < 73 {
				return fmt.Errorf("expected contiguous ACK >= 73 after Burst 2, got %d", ackedSeq)
			}
			if err := enc.AdvanceWindow(ackedSeq); err != nil {
				return err
			}
		}

		// At seq == 320 (after 32-packet Burst 3): emit batched 32 repairs.
		if seq == 320 {
			hdrs, reps, err := enc.EmitRepairBatch(32)
			if err != nil {
				return err
			}
			if err := dec.AddRepairBatch(hdrs, reps); err != nil {
				return err
			}
			if err := drainAndVerify(); err != nil {
				return err
			}
		}
	}

	if totalRecovered != totalDropped || earlyBurst1 != 8 || ackedSeq != totalPackets {
		return fmt.Errorf("recovery verification failed: recovered=%d expected=%d earlyBurst1=%d acked=%d/%d",
			totalRecovered, totalDropped, earlyBurst1, ackedSeq, totalPackets)
	}
	for seq := uint64(0); seq < totalPackets; seq++ {
		if dropped[seq] && !recoveredMask[seq] {
			return fmt.Errorf("lost packet seq=%d was not recovered", seq)
		}
	}

	st, err := dec.Stats()
	if err != nil {
		return err
	}
	tEnc := enc.NumThreads()
	tDec := dec.NumThreads()

	// Close handles cleanly BEFORE reporting PASS.
	if err := dec.Close(); err != nil {
		return err
	}
	if err := enc.Close(); err != nil {
		return err
	}

	fmt.Printf("stream_demo: PASS — W=%d, %d pkts x %d B (GF16, repair=%d B) via %s (T_enc=%d -> T_dec=%d) | "+
		"recovered %d/%d lost pkts (early_burst1=%d, stage1=%d, dense_cauchy=%d, deg1_peels=%d) | 100%% bit-exact verified!\n",
		baseCfg.WindowSize, totalPackets, S, wireLen, serval.ActiveISAName(), tEnc, tDec,
		st.PacketsRecovered, totalDropped, earlyBurst1,
		st.Stage1ChunkCancellations, st.Stage3DenseCauchySolves, st.Stage3Deg1Peels)
	return nil
}
