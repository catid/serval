// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func TestFileTransferFramingEdgeCases(t *testing.T) {
	cases := []struct {
		name         string
		data         []byte
		packetBytes  int
		lossRate     float64
		forceDropSeq int64
	}{
		{name: "empty_file_drop_pkt0", data: []byte{}, packetBytes: 17, lossRate: 0.0, forceDropSeq: 0},
		{name: "one_zero_byte_drop_pkt0", data: []byte{0x00}, packetBytes: 17, lossRate: 0.0, forceDropSeq: 0},
		{name: "two_zero_bytes_drop_pkt0", data: []byte{0x00, 0x00}, packetBytes: 17, lossRate: 0.0, forceDropSeq: 0},
		{name: "trailing_zeros_odd_packet_drop_pkt0", data: []byte{0xDE, 0xAD, 0x00, 0x00, 0x00}, packetBytes: 3, lossRate: 0.15, forceDropSeq: 0},
		{name: "multi_packet_header_split_drop_pkt0", data: []byte("hello serval framed stream\x00\x00"), packetBytes: 5, lossRate: 0.10, forceDropSeq: 0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := runTransfer(transferConfig{
				sourceLabel:  tc.name,
				fileData:     tc.data,
				packetBytes:  tc.packetBytes,
				lossRate:     tc.lossRate,
				burstLen:     3,
				seed:         0x123456,
				forceDropSeq: tc.forceDropSeq,
			})
			if err != nil {
				t.Fatalf("runTransfer(%s) failed: %v", tc.name, err)
			}
			wantHash := sha256.Sum256(tc.data)
			if res.sha256Hex != hex.EncodeToString(wantHash[:]) {
				t.Fatalf("hash mismatch: got %s want %s", res.sha256Hex, hex.EncodeToString(wantHash[:]))
			}
			if tc.forceDropSeq >= 0 && res.srcLost == 0 {
				t.Fatal("expected forced packet-0 drop")
			}
		})
	}

	// Verify 1-byte zero and 2-byte zero produce distinct hashes (proving wire length framing).
	h1 := sha256.Sum256([]byte{0x00})
	h2 := sha256.Sum256([]byte{0x00, 0x00})
	if h1 == h2 {
		t.Fatal("unexpected hash collision")
	}
}

func TestFileTransferCLIValidationAndEmptyFileFlag(t *testing.T) {
	if err := run([]string{"-loss-rate", "NaN"}); err == nil {
		t.Fatal("expected NaN -loss-rate to fail")
	}
	if err := run([]string{"-loss-rate", "0.45"}); err == nil {
		t.Fatal("expected -loss-rate 0.45 (> 0.4) to fail")
	}
	if err := run([]string{"unexpected_positional.bin"}); err == nil {
		t.Fatal("expected positional arg to fail")
	}
	if err := run([]string{"-size", "0"}); err != nil {
		t.Fatalf("-size 0 failed: %v", err)
	}
	// Pass-2 P2-6: -h / --help prints usage and exits cleanly (nil error).
	if err := run([]string{"-h"}); err != nil {
		t.Fatalf("-h returned error %v, want nil", err)
	}
	// Pass-2 P2-5: Small packet size with huge payload MUST fail descriptor-budget
	// preflight cleanly BEFORE allocating multi-GiB receiver tables!
	if err := run([]string{"-size", strconv.Itoa(maxDemoPayloadBytes), "-packet-bytes", "1", "-loss-rate", "0"}); err == nil {
		t.Fatal("expected -size 128MiB -packet-bytes 1 to fail descriptor budget preflight")
	}

	// Empty file on disk via -file flag.
	emptyPath := filepath.Join(t.TempDir(), "empty.bin")
	if err := os.WriteFile(emptyPath, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-file", emptyPath}); err != nil {
		t.Fatalf("-file empty.bin failed: %v", err)
	}

	// Verify steady-state burst loss formula: r = B*p / (1 + (B-1)*p).
	const rate = 0.4
	const B = 8
	p := burstStartProb(rate, B)
	gotRate := (float64(B) * p) / (1.0 + float64(B-1)*p)
	if math.Abs(gotRate-rate) > 1e-12 {
		t.Fatalf("burstStartProb formula mismatch: got steady-state %.6f want %.6f", gotRate, rate)
	}

	// Astra R2 P1-5 & BUG-34: Huge -size values (including MaxInt64-8 = maxFramedPayloadBytes
	// and maxDemoPayloadBytes+1) MUST fail cleanly BEFORE allocating!
	if err := run([]string{"-size", strconv.Itoa(maxInt)}); err == nil {
		t.Fatal("expected -size maxInt to fail before allocation")
	}
	if err := run([]string{"-size", strconv.Itoa(maxFramedPayloadBytes)}); err == nil {
		t.Fatal("expected -size maxFramedPayloadBytes (MaxInt-8) to fail demo cap before allocation")
	}
	if err := run([]string{"-size", strconv.Itoa(maxFramedPayloadBytes + 1)}); err == nil {
		t.Fatal("expected -size maxFramedPayloadBytes+1 to fail before allocation")
	}
	if err := run([]string{"-size", strconv.Itoa(maxDemoPayloadBytes + 1)}); err == nil {
		t.Fatal("expected -size maxDemoPayloadBytes+1 to fail demo cap before allocation")
	}
	// Verify bounded file reading rejects files exceeding maxBytes cleanly.
	smallPath := filepath.Join(t.TempDir(), "oversize.bin")
	if err := os.WriteFile(smallPath, make([]byte, 32), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFile(smallPath, 16); err == nil {
		t.Fatal("expected readBoundedFile to reject file > maxBytes")
	}
	if got, err := readBoundedFile(smallPath, 32); err != nil || len(got) != 32 {
		t.Fatalf("readBoundedFile(exact limit) = (%d, %v), want (32, nil)", len(got), err)
	}
	// Non-regular stream (os.Pipe) bypasses Stat().Mode().IsRegular() and exercises
	// the io.LimitReader cap check directly.
	for _, tc := range []struct {
		name    string
		payload []byte
		wantErr bool
	}{
		{"pipe_exact_limit", make([]byte, 32), false},
		{"pipe_over_limit", make([]byte, 33), true},
	} {
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatalf("%s os.Pipe: %v", tc.name, err)
		}
		go func(payload []byte) {
			_, _ = w.Write(payload)
			_ = w.Close()
		}(tc.payload)
		got, err := readBoundedFromFile(r, 32)
		_ = r.Close()
		if tc.wantErr {
			if err == nil {
				t.Fatalf("%s: expected error for over-limit pipe stream", tc.name)
			}
		} else if err != nil || len(got) != len(tc.payload) {
			t.Fatalf("%s: got (%d, %v), want (%d, nil)", tc.name, len(got), err, len(tc.payload))
		}
	}

	// Astra R2 P2-2: Strict repair cap check (sent < budget) avoids off-by-one and MaxUint64 wrap.
	if canSendRepair(10, 10) || canSendRepair(math.MaxUint64, math.MaxUint64) {
		t.Fatal("canSendRepair must return false at or above budget")
	}
	if !canSendRepair(9, 10) || !canSendRepair(math.MaxUint64-1, math.MaxUint64) {
		t.Fatal("canSendRepair must return true below budget")
	}
}

func TestFileReceiverDecoupledWirePrefixAndFrontierValidation(t *testing.T) {
	// Astra R2 P1-4: Verify fileReceiver recovers exact byte length SOLELY from the
	// 8-byte LE wire prefix when identical 17-byte padded wire packets represent
	// 0-byte, 1-byte [0x00], and 2-byte [0x00, 0x00] payloads!
	for _, want := range [][]byte{{}, {0x00}, {0x00, 0x00}, {0xAB, 0x00, 0xCD}} {
		r, err := newFileReceiver(17)
		if err != nil {
			t.Fatal(err)
		}
		pkt := make([]byte, 17)
		binary.LittleEndian.PutUint64(pkt[:8], uint64(len(want)))
		copy(pkt[8:], want)
		// Fill trailing wire padding with non-zero bytes to prove trimming relies strictly on wire prefix.
		for i := 8 + len(want); i < len(pkt); i++ {
			pkt[i] = 0xEE
		}
		if err := r.acceptPacket(0, 0, pkt); err != nil {
			t.Fatalf("acceptPacket: %v", err)
		}
		got, err := r.reassemble(1)
		if err != nil {
			t.Fatalf("reassemble(%d): %v", len(want), err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("reassemble mismatch: got %x (len %d), want %x (len %d)", got, len(got), want, len(want))
		}
	}

	// Multi-packet wire prefix (S = 3 < 8 bytes) spans packets 0, 1, 2.
	{
		want := []byte{0x11, 0x22, 0x00, 0x33}
		framed := make([]byte, 8+len(want))
		binary.LittleEndian.PutUint64(framed[:8], uint64(len(want)))
		copy(framed[8:], want)
		r, err := newFileReceiver(3)
		if err != nil {
			t.Fatal(err)
		}
		for seq := uint64(0); seq < 4; seq++ {
			pkt := make([]byte, 3)
			copy(pkt, framed[seq*3:(seq+1)*3])
			if err := r.acceptPacket(seq, seq, pkt); err != nil {
				t.Fatalf("acceptPacket(%d): %v", seq, err)
			}
		}
		got, err := r.reassemble(4)
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("S=3 multi-packet prefix reassemble = (%x, %v), want %x", got, err, want)
		}
	}

	// Corrupt wire prefix exceeding wire packet capacity or inconsistent with FIN packet count must fail!
	{
		r, _ := newFileReceiver(17)
		pkt := make([]byte, 17)
		binary.LittleEndian.PutUint64(pkt[:8], 100) // implies > 1 packet
		if err := r.acceptPacket(0, 0, pkt); err != nil {
			t.Fatal(err)
		}
		if _, err := r.reassemble(1); err == nil {
			t.Fatal("expected oversized wire prefix to be rejected")
		}
	}
	{
		r, _ := newFileReceiver(17)
		pkt0 := make([]byte, 17)
		binary.LittleEndian.PutUint64(pkt0[:8], 0) // implies 1 packet, not 2
		pkt1 := make([]byte, 17)
		_ = r.acceptPacket(0, 0, pkt0)
		_ = r.acceptPacket(1, 1, pkt1)
		if _, err := r.reassemble(2); err == nil {
			t.Fatal("expected wire prefix inconsistent with packet count to be rejected")
		}
	}

	// Astra R2 P2-3: Reject any sequence beyond the latest submitted send frontier!
	{
		r, _ := newFileReceiver(17)
		pkt := make([]byte, 17)
		if err := r.acceptPacket(5, 3, pkt); err == nil {
			t.Fatal("expected future unsent seq 5 (maxSubmitted=3) to be rejected")
		}
		if err := r.acceptPacket(3, 3, pkt); err != nil {
			t.Fatalf("expected seq 3 at frontier 3 to succeed: %v", err)
		}
		if err := r.acceptPacket(3, 4, pkt); err == nil {
			t.Fatal("expected duplicate seq 3 to be rejected")
		}
	}

	// Astra R3 P2-2: Descriptor-table growth is bounded BEFORE make() (tested without allocating).
	{
		if _, err := receiverSlotCapacity(maxReceiverSlots, 0); err == nil {
			t.Fatal("receiverSlotCapacity(maxReceiverSlots) must fail")
		}
		if _, err := receiverSlotCapacity(-1, 0); err == nil {
			t.Fatal("receiverSlotCapacity(-1) must fail")
		}
		if c, err := receiverSlotCapacity(maxReceiverSlots-1, 0); err != nil || c != maxReceiverSlots {
			t.Fatalf("receiverSlotCapacity(max-1, 0) = (%d, %v), want (%d, nil)", c, err, maxReceiverSlots)
		}
		// Doubling from a large current capacity is clamped to the bound.
		if c, err := receiverSlotCapacity(maxReceiverSlots/2+1, maxReceiverSlots/2+1); err != nil || c != maxReceiverSlots {
			t.Fatalf("receiverSlotCapacity(clamp) = (%d, %v), want (%d, nil)", c, err, maxReceiverSlots)
		}
		if c, err := receiverSlotCapacity(9, 8); err != nil || c != 16 {
			t.Fatalf("receiverSlotCapacity(9, 8) = (%d, %v), want (16, nil)", c, err)
		}
		if uint64(maxReceiverSlots)*uint64(sliceHeaderBytes) > uint64(maxReceiverDescriptorBytes) {
			t.Fatalf("maxReceiverSlots table (%d x %d B) exceeds maxReceiverDescriptorBytes (%d)",
				maxReceiverSlots, sliceHeaderBytes, maxReceiverDescriptorBytes)
		}
		if uint64(maxReceiverSlots)*uint64(sliceHeaderBytes) > uint64(maxInt/4) {
			t.Fatalf("maxReceiverSlots table (%d x %d B) exceeds maxInt/4", maxReceiverSlots, sliceHeaderBytes)
		}
		// acceptPacket at the boundary must error (no allocation, no panic).
		r, _ := newFileReceiver(1)
		boundary := uint64(maxReceiverSlots)
		if err := r.acceptPacket(boundary, boundary, []byte{0}); err == nil {
			t.Fatal("acceptPacket(seq=maxReceiverSlots) must fail before allocating the descriptor table")
		}
		if len(r.packets) != 0 || cap(r.packets) != 0 {
			t.Fatalf("receiver allocated a table on rejected boundary seq: len=%d cap=%d", len(r.packets), cap(r.packets))
		}
	}
}
