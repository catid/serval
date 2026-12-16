// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

import "testing"

func BenchmarkAllocStreamEmitRepairBatchFlat128(b *testing.B) {
	cfg := NewStreamConfig(256, 1408)
	enc, err := NewStreamEncoder(cfg)
	if err != nil {
		b.Fatal(err)
	}
	defer enc.Close()
	for seq := uint64(0); seq < 256; seq++ {
		if err := enc.AddSourcePacket(seq, makePatternPacket(seq, 1408)); err != nil {
			b.Fatal(err)
		}
	}
	const count = 128
	wire := enc.RepairWireBytes()
	dst := make([]byte, count*wire)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := enc.EmitRepairBatchFlat(count, dst, wire); err != nil {
			b.Fatal(err)
		}
	}
}

// benchStreamRepairs returns a decoder config, all-present sources, and a
// batch of genuine repairs over a fully-known window (degree-0 consistency
// checks, so re-ingesting the same batch is valid every iteration).
func benchStreamRepairs(b *testing.B, count uint32) (StreamConfig, [][]byte, []RepairHeader, [][]byte) {
	b.Helper()
	cfg := NewStreamConfig(256, 1408)
	enc, err := NewStreamEncoder(cfg)
	if err != nil {
		b.Fatal(err)
	}
	defer enc.Close()
	src := make([][]byte, 256)
	for seq := range src {
		src[seq] = makePatternPacket(uint64(seq)+5, 1408)
		if err := enc.AddSourcePacket(uint64(seq), src[seq]); err != nil {
			b.Fatal(err)
		}
	}
	hdrs, reps, err := enc.EmitRepairBatch(count)
	if err != nil {
		b.Fatal(err)
	}
	return cfg, src, hdrs, reps
}

func newBenchStreamDecoder(b *testing.B, cfg StreamConfig, src [][]byte) *StreamDecoder {
	b.Helper()
	dec, err := NewStreamDecoder(cfg)
	if err != nil {
		b.Fatal(err)
	}
	for seq, p := range src {
		if err := dec.AddSourcePacket(uint64(seq), p); err != nil {
			b.Fatal(err)
		}
	}
	return dec
}

func BenchmarkAllocStreamAddRepairBatchRows128(b *testing.B) {
	cfg, src, hdrs, reps := benchStreamRepairs(b, 128)
	dec := newBenchStreamDecoder(b, cfg, src)
	defer dec.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := dec.AddRepairBatch(hdrs, reps); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkAllocStreamAddRepairBatchFlat128(b *testing.B) {
	cfg, src, hdrs, reps := benchStreamRepairs(b, 128)
	wire := len(reps[0])
	flat := make([]byte, len(reps)*wire)
	for i, r := range reps {
		copy(flat[i*wire:], r)
	}
	dec := newBenchStreamDecoder(b, cfg, src)
	defer dec.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := dec.AddRepairBatchFlat(hdrs, flat, wire); err != nil {
			b.Fatal(err)
		}
	}
}
