// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

import "testing"

// Per-call allocation benchmarks for the convenience / scatter batch paths that
// reuse handle-owned scratch buffers. Run with:
//
//	go test -run '^$' -bench 'Alloc' -benchmem ./serval
//
// K=4096, S=1408 matches the Wave B-3C sizing (K*S = 5.5 MiB staging).
const (
	benchK uint32 = 4096
	benchS        = 1408
)

func benchSourceRows(k uint32, s int) [][]byte {
	rows := make([][]byte, k)
	for i := range rows {
		rows[i] = makePatternPacket(uint64(i)+1, s)
	}
	return rows
}

func BenchmarkAllocFountainEncodeBlockRows(b *testing.B) {
	enc, err := NewFountainEncoder(benchK, benchS, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer enc.Close()
	rows := benchSourceRows(benchK, benchS)
	b.ReportAllocs()
	b.SetBytes(int64(benchK) * benchS)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := enc.EncodeBlock(rows); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkAllocFountainEmitRepairBatchTo256(b *testing.B) {
	const k uint32 = 256
	const s = 1408
	enc, err := NewFountainEncoder(k, s, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer enc.Close()
	if err := enc.EncodeBlockFlat(make([]byte, int(k)*s)); err != nil {
		b.Fatal(err)
	}
	const count = 256
	stride := FountainMaxRepairWireBytes(s)
	dst := make([]byte, count*stride)
	lens := make([]int, count)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := enc.EmitRepairBatchTo(0, count, dst, stride, lens); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkAllocFountainEmitRepairSetTo256(b *testing.B) {
	const k uint32 = 256
	const s = 1408
	enc, err := NewFountainEncoder(k, s, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer enc.Close()
	if err := enc.EncodeBlockFlat(make([]byte, int(k)*s)); err != nil {
		b.Fatal(err)
	}
	ids := make([]uint32, 256)
	for i := range ids {
		ids[i] = uint32(i * 3)
	}
	stride := FountainMaxRepairWireBytes(s)
	dst := make([]byte, len(ids)*stride)
	lens := make([]int, len(ids))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := enc.EmitRepairSetTo(ids, dst, stride, lens); err != nil {
			b.Fatal(err)
		}
	}
}

// benchDecodeInputs builds K mixed source + repair rows (half the sources lost).
func benchDecodeInputs(b *testing.B, k uint32, s int) ([]uint32, [][]byte) {
	b.Helper()
	enc, err := NewFountainEncoder(k, s, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer enc.Close()
	src := benchSourceRows(k, s)
	if err := enc.EncodeBlock(src); err != nil {
		b.Fatal(err)
	}
	lost := k / 2
	reps, err := enc.EmitRepairBatch(0, lost)
	if err != nil {
		b.Fatal(err)
	}
	ids := make([]uint32, 0, k)
	pkts := make([][]byte, 0, k)
	for i := lost; i < k; i++ {
		ids = append(ids, i)
		pkts = append(pkts, src[i])
	}
	for r := uint32(0); r < lost; r++ {
		pid, ok := FountainRepairPacketID(k, r)
		if !ok {
			b.Fatal("FountainRepairPacketID failed")
		}
		ids = append(ids, pid)
		pkts = append(pkts, reps[r])
	}
	return ids, pkts
}

func BenchmarkAllocFountainDecodeBlockFlatRows(b *testing.B) {
	const k uint32 = 1024
	const s = 1408
	ids, pkts := benchDecodeInputs(b, k, s)
	dec, err := NewFountainDecoder(k, s, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer dec.Close()
	dst := make([]byte, int(k)*s)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := dec.DecodeBlockFlat(ids, pkts, dst); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkAllocFountainDecodeBlockContiguousLens(b *testing.B) {
	const k uint32 = 1024
	const s = 1408
	ids, pkts := benchDecodeInputs(b, k, s)
	stride := FountainMaxRepairWireBytes(s)
	contig := make([]byte, len(pkts)*stride)
	lens := make([]int, len(pkts))
	for i, p := range pkts {
		copy(contig[i*stride:], p)
		lens[i] = len(p)
	}
	dec, err := NewFountainDecoder(k, s, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer dec.Close()
	dst := make([]byte, int(k)*s)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := dec.DecodeBlockContiguous(ids, contig, stride, lens, dst); err != nil {
			b.Fatal(err)
		}
	}
}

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
