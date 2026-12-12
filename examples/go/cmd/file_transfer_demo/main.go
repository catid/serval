// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

// Command file_transfer_demo demonstrates an end-to-end streaming file transfer
// over a simulated burst-loss channel using Serval Mode 2 causal sliding-window
// FEC (StreamEncoder / StreamDecoder) with:
//   - Optional CLI flags (-file, -size, -packet-bytes, -loss-rate, -burst-len, -seed)
//   - 8-byte little-endian original-length wire framing (handles 0-byte files,
//     trailing zero bytes, and packet-0 erasure without out-of-band length sharing)
//   - Odd payload size (default S = 1397 B) + arbitrary non-aligned tail length
//   - Asymmetric encoder/decoder thread counts (T_enc = 2 -> T_dec = 1)
//   - Feedback-driven causal repairs + receiver cumulative ACK window advancement
//   - Pure Go stdlib crypto/sha256 end-to-end integrity verification
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"time"
	"unsafe"

	"github.com/catid/serval/examples/go/serval"
)

const (
	lengthPrefixBytes     = 8
	maxLossRate           = 0.4
	maxInt                = int(^uint(0) >> 1)
	maxFramedPayloadBytes = maxInt - lengthPrefixBytes

	// maxDemoPayloadBytes caps in-memory demo payloads at 128 MiB so the
	// source buffer, framed copy, and receiver reassembly stay well within
	// ordinary host RAM and impossible -size values (e.g., MaxInt64 - 8)
	// return a clean CLI error instead of panicking inside make().
	maxDemoPayloadBytes = 128 << 20

	// maxReceiverDescriptorBytes caps the receiver's [][]byte descriptor table
	// at 64 MiB so small -packet-bytes (e.g., S=1 with 128 MiB payload) cannot
	// trigger multi-GiB descriptor allocations.
	maxReceiverDescriptorBytes = 64 << 20
)

func validatePayloadLen(n int) error {
	if n < 0 {
		return fmt.Errorf("payload size must be >= 0")
	}
	if n > maxDemoPayloadBytes {
		return fmt.Errorf("payload size %d exceeds in-memory demo limit %d bytes", n, maxDemoPayloadBytes)
	}
	if n > maxFramedPayloadBytes {
		return fmt.Errorf("payload size %d exceeds maximum framed length %d", n, maxFramedPayloadBytes)
	}
	return nil
}

func validateTransferPacketCount(payloadLen, packetBytes int) (int, error) {
	if packetBytes < 1 {
		return 0, fmt.Errorf("packetBytes must be >= 1")
	}
	if err := validatePayloadLen(payloadLen); err != nil {
		return 0, err
	}
	framedLen := lengthPrefixBytes + payloadLen
	numPacketsInt := 1 + (framedLen-1)/packetBytes
	if numPacketsInt > maxReceiverSlots {
		return 0, fmt.Errorf("framed transfer requires %d packets (S=%d), exceeding in-memory demo limit %d packets",
			numPacketsInt, packetBytes, maxReceiverSlots)
	}
	return numPacketsInt, nil
}

func readBoundedFromFile(f *os.File, maxBytes int) ([]byte, error) {
	if info, err := f.Stat(); err == nil && info.Mode().IsRegular() && info.Size() > int64(maxBytes) {
		return nil, fmt.Errorf("file size %d exceeds in-memory demo limit %d bytes", info.Size(), maxBytes)
	}
	data, err := io.ReadAll(io.LimitReader(f, int64(maxBytes)+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxBytes {
		return nil, fmt.Errorf("file size exceeds in-memory demo limit %d bytes", maxBytes)
	}
	return data, nil
}

func readBoundedFile(path string, maxBytes int) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return readBoundedFromFile(f, maxBytes)
}

func canSendRepair(sent, budget uint64) bool {
	return sent < budget
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "file_transfer_demo error: %v\n", err)
		os.Exit(1)
	}
}

type prng struct {
	state uint64
}

func (p *prng) next() uint64 {
	// SplitMix64 deterministic PRNG for reproducible burst simulation.
	p.state += 0x9e3779b97f4a7c15
	z := p.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func (p *prng) float64() float64 {
	return float64(p.next()>>11) / float64(uint64(1)<<53)
}

type transferConfig struct {
	sourceLabel  string
	fileData     []byte
	packetBytes  int
	lossRate     float64
	burstLen     int
	seed         uint64
	forceDropSeq int64 // >= 0 forces dropping that specific source packet (for testing packet-0 loss)
}

type transferResult struct {
	numPackets     uint64
	srcLost        uint64
	repairsSent    uint64
	repairsLost    uint64
	recoveredCount uint64
	elapsed        time.Duration
	sha256Hex      string
	tEnc           uint32
	tDec           uint32
	windowSize     uint32
}

// burstStartProb computes the per-non-burst-packet start probability p so that
// fixed-length bursts of B packets achieve steady-state loss rate r:
//
//	r = B*p / (1 + (B - 1)*p)  ==>  p = r / (B - r*(B - 1))
func burstStartProb(rate float64, burstLen int) float64 {
	if rate <= 0 || burstLen <= 0 {
		return 0
	}
	b := float64(burstLen)
	denom := b - rate*(b-1.0)
	if denom <= 0 {
		return 1.0
	}
	p := rate / denom
	if p > 1.0 {
		return 1.0
	}
	return p
}

func run(args []string) error {
	fs := flag.NewFlagSet("file_transfer_demo", flag.ContinueOnError)
	filePath := fs.String("file", "", "optional input file path (defaults to synthetic in-memory payload)")
	synthBytes := fs.Int("size", 1024*1024+317, "synthetic file size in bytes when -file is empty (0..134217728)")
	packetBytes := fs.Int("packet-bytes", 1397, "payload bytes per packet (odd size supported)")
	lossRate := fs.Float64("loss-rate", 0.08, "simulated source packet loss rate [0..0.4]")
	burstLen := fs.Int("burst-len", 8, "fixed burst length in packets (>= 1)")
	seed := fs.Uint64("seed", 0x20260401, "deterministic channel PRNG seed")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected positional arguments: %v (use -file <path>)", fs.Args())
	}
	if *packetBytes < 1 {
		return fmt.Errorf("-packet-bytes must be >= 1")
	}
	if math.IsNaN(*lossRate) || math.IsInf(*lossRate, 0) || *lossRate < 0 || *lossRate > maxLossRate {
		return fmt.Errorf("-loss-rate must be a finite number in [0, %.1f]", maxLossRate)
	}
	if *burstLen < 1 {
		return fmt.Errorf("-burst-len must be >= 1")
	}

	var fileData []byte
	var err error
	sourceLabel := "synthetic"
	if *filePath != "" {
		fileData, err = readBoundedFile(*filePath, maxDemoPayloadBytes)
		if err != nil {
			return fmt.Errorf("read -file %q: %w", *filePath, err)
		}
		if _, err := validateTransferPacketCount(len(fileData), *packetBytes); err != nil {
			return fmt.Errorf("-file %q: %w", *filePath, err)
		}
		sourceLabel = *filePath
	} else {
		if _, err := validateTransferPacketCount(*synthBytes, *packetBytes); err != nil {
			return fmt.Errorf("-size: %w", err)
		}
		fileData = make([]byte, *synthBytes)
		rng := prng{state: *seed ^ 0x55AA}
		for i := 0; i < len(fileData); {
			v := rng.next()
			n := len(fileData) - i
			if n > 8 {
				n = 8
			}
			for j := 0; j < n; j++ {
				fileData[i+j] = byte(v >> (8 * j))
			}
			i += n
		}
	}

	res, err := runTransfer(transferConfig{
		sourceLabel:  sourceLabel,
		fileData:     fileData,
		packetBytes:  *packetBytes,
		lossRate:     *lossRate,
		burstLen:     *burstLen,
		seed:         *seed,
		forceDropSeq: -1,
	})
	if err != nil {
		return err
	}

	mb := float64(len(fileData)) / (1024.0 * 1024.0)
	mbps := 0.0
	if secs := res.elapsed.Seconds(); secs > 0 {
		mbps = mb / secs
	}
	fmt.Printf("file_transfer_demo: PASS — %s (%d B = %.2f MiB, %d pkts x %d B, W=%d, via %s, T_enc=%d -> T_dec=%d)\n",
		sourceLabel, len(fileData), mb, res.numPackets, *packetBytes, res.windowSize,
		serval.ActiveISAName(), res.tEnc, res.tDec)
	fmt.Printf("  channel: lost %d src pkts (%.2f%%), sent %d repairs (%d lost), recovered %d pkts in %v (%.1f MiB/s)\n",
		res.srcLost, 100.0*float64(res.srcLost)/float64(res.numPackets),
		res.repairsSent, res.repairsLost, res.recoveredCount, res.elapsed.Round(time.Microsecond), mbps)
	fmt.Printf("  sha256 : %s (100%% verified)\n", res.sha256Hex)
	return nil
}

// fileReceiver reassembles a wire-framed file strictly from fixed-size S-byte
// wire packets (received directly or recovered by StreamDecoder) and transport
// completion packet count. It never sees the sender's exact byte length: the
// original file size is recovered solely from the 8-byte LE wire prefix.
type fileReceiver struct {
	packetBytes int
	packets     [][]byte
	nextInOrder uint64
}

func newFileReceiver(packetBytes int) (*fileReceiver, error) {
	if packetBytes < 1 {
		return nil, fmt.Errorf("receiver packetBytes must be >= 1")
	}
	return &fileReceiver{packetBytes: packetBytes}, nil
}

func (r *fileReceiver) has(seq uint64) bool {
	return seq < uint64(len(r.packets)) && r.packets[seq] != nil
}

// sliceHeaderBytes is the size of one []byte descriptor (24 B on 64-bit, 12 B on 32-bit).
const sliceHeaderBytes = int(unsafe.Sizeof([]byte(nil)))

// maxReceiverSlots bounds the receiver's [][]byte descriptor table so its
// allocation stays within maxReceiverDescriptorBytes (64 MiB, also <= maxInt/4).
// Exceeding it returns an error instead of exhausting host RAM or panicking in make().
const maxReceiverSlots = maxReceiverDescriptorBytes / sliceHeaderBytes

// receiverSlotCapacity returns the descriptor-table capacity needed to address
// idx: at least idx+1, doubled from curCap when possible, clamped to
// maxReceiverSlots. It is pure (allocates nothing) so boundaries are testable.
func receiverSlotCapacity(idx, curCap int) (int, error) {
	if idx < 0 || idx >= maxReceiverSlots {
		return 0, fmt.Errorf("packet index %d exceeds receiver descriptor table limit %d", idx, maxReceiverSlots)
	}
	need := idx + 1
	newCap := need
	if curCap > 0 {
		doubled := maxReceiverSlots
		if curCap <= maxReceiverSlots/2 {
			doubled = curCap * 2
		}
		if doubled > newCap {
			newCap = doubled
		}
	}
	if newCap > maxReceiverSlots {
		newCap = maxReceiverSlots
	}
	return newCap, nil
}

func (r *fileReceiver) acceptPacket(seq, maxSubmittedSeq uint64, pkt []byte) error {
	if seq > maxSubmittedSeq {
		return fmt.Errorf("received future unsent seq %d (latest submitted=%d)", seq, maxSubmittedSeq)
	}
	if len(pkt) != r.packetBytes {
		return fmt.Errorf("wire packet seq %d length %d != %d", seq, len(pkt), r.packetBytes)
	}
	if seq >= uint64(maxReceiverSlots) {
		return fmt.Errorf("packet seq %d exceeds receiver descriptor table limit %d", seq, maxReceiverSlots)
	}
	if r.has(seq) {
		return fmt.Errorf("duplicate delivery for already-received seq %d", seq)
	}
	idx := int(seq)
	if idx >= len(r.packets) {
		if cap(r.packets) >= idx+1 {
			r.packets = r.packets[:idx+1]
		} else {
			newCap, err := receiverSlotCapacity(idx, cap(r.packets))
			if err != nil {
				return err
			}
			grown := make([][]byte, idx+1, newCap)
			copy(grown, r.packets)
			r.packets = grown
		}
	}
	cp := make([]byte, r.packetBytes)
	copy(cp, pkt)
	r.packets[idx] = cp
	for r.has(r.nextInOrder) {
		r.nextInOrder++
	}
	return nil
}

func (r *fileReceiver) reassemble(totalPackets uint64) ([]byte, error) {
	if totalPackets == 0 {
		return nil, fmt.Errorf("transport completed with 0 wire packets (missing %d-byte length prefix)", lengthPrefixBytes)
	}
	if uint64(len(r.packets)) > totalPackets {
		return nil, fmt.Errorf("receiver holds packet beyond transport FIN (%d > %d)", len(r.packets), totalPackets)
	}
	if r.nextInOrder != totalPackets {
		return nil, fmt.Errorf("incomplete delivery: nextInOrder=%d / %d", r.nextInOrder, totalPackets)
	}

	// Recover the 8-byte LE wire length prefix strictly from the initial wire
	// packet(s) (handles small packet sizes S < 8 spanning multiple packets).
	var prefix [lengthPrefixBytes]byte
	copied := 0
	for seq := uint64(0); seq < totalPackets && copied < lengthPrefixBytes; seq++ {
		copied += copy(prefix[copied:], r.packets[seq])
	}
	if copied < lengthPrefixBytes {
		return nil, fmt.Errorf("wire stream shorter than %d-byte length prefix (got %d bytes)", lengthPrefixBytes, copied)
	}

	decodedLen := binary.LittleEndian.Uint64(prefix[:])
	if decodedLen > uint64(maxFramedPayloadBytes) {
		return nil, fmt.Errorf("wire length prefix %d exceeds maximum framed payload %d", decodedLen, maxFramedPayloadBytes)
	}
	framedBytes := uint64(lengthPrefixBytes) + decodedLen
	expectedPackets := 1 + (framedBytes-1)/uint64(r.packetBytes)
	if expectedPackets != totalPackets {
		return nil, fmt.Errorf("wire length prefix %d implies %d wire packets (S=%d), got %d",
			decodedLen, expectedPackets, r.packetBytes, totalPackets)
	}

	// Allocate exact output payload strictly from the validated wire prefix.
	out := make([]byte, int(decodedLen))
	outOff := 0
	wireSkip := lengthPrefixBytes
	for seq := uint64(0); seq < totalPackets && outOff < len(out); seq++ {
		pkt := r.packets[seq]
		if wireSkip >= len(pkt) {
			wireSkip -= len(pkt)
			continue
		}
		chunk := pkt[wireSkip:]
		wireSkip = 0
		outOff += copy(out[outOff:], chunk)
	}
	if outOff != len(out) {
		return nil, fmt.Errorf("reassembled %d bytes, wire prefix required %d", outOff, len(out))
	}
	return out, nil
}

func runTransfer(cfg transferConfig) (res transferResult, retErr error) {
	numPacketsInt, err := validateTransferPacketCount(len(cfg.fileData), cfg.packetBytes)
	if err != nil {
		return res, err
	}

	origHash := sha256.Sum256(cfg.fileData)
	S := cfg.packetBytes

	// Sender wire framing: [8-byte LE original file length] || fileData.
	// Framed length is always >= 8 bytes (even for 0-byte empty files).
	framedLen := lengthPrefixBytes + len(cfg.fileData)
	framedData := make([]byte, framedLen)
	binary.LittleEndian.PutUint64(framedData[0:lengthPrefixBytes], uint64(len(cfg.fileData)))
	copy(framedData[lengthPrefixBytes:], cfg.fileData)

	numPackets := uint64(numPacketsInt)

	// Checked repair safety budget (avoids uint64 wrap on huge packet counts).
	var maxRepairBudget uint64
	if numPackets > (math.MaxUint64-64)/2 {
		maxRepairBudget = math.MaxUint64
	} else {
		maxRepairBudget = numPackets*2 + 64
	}

	// Configure Mode 2 streaming encoder (T_enc = 2) and decoder (T_dec = 1).
	const windowSize uint32 = 256
	encCfg := serval.NewStreamConfig(windowSize, S).
		WithParityField(serval.StreamParityGF16).
		WithKeySeed(uint32(cfg.seed)).
		WithNumThreads(2)
	decCfg := serval.NewStreamConfig(windowSize, S).
		WithParityField(serval.StreamParityGF16).
		WithKeySeed(uint32(cfg.seed)).
		WithNumThreads(1)

	enc, err := serval.NewStreamEncoder(encCfg)
	if err != nil {
		return res, err
	}
	defer func() {
		if cErr := enc.Close(); cErr != nil && retErr == nil {
			retErr = cErr
		}
	}()

	dec, err := serval.NewStreamDecoder(decCfg)
	if err != nil {
		return res, err
	}
	defer func() {
		if cErr := dec.Close(); cErr != nil && retErr == nil {
			retErr = cErr
		}
	}()

	// Decoupled receiver state: given ONLY packetBytes, wire packets, and transport FIN count.
	recv, err := newFileReceiver(S)
	if err != nil {
		return res, err
	}
	scratchPkt := make([]byte, S)
	repairBuf := make([]byte, enc.RepairWireBytes())

	drainRecovered := func(maxSubmittedSeq uint64) (uint64, error) {
		count := uint64(0)
		for {
			rSeq, ok, err := dec.PopRecoveredTo(scratchPkt)
			if err != nil {
				return count, err
			}
			if !ok {
				break
			}
			if rSeq > maxSubmittedSeq {
				return count, fmt.Errorf("decoder emitted future unsent seq %d (latest submitted=%d)", rSeq, maxSubmittedSeq)
			}
			if rSeq >= numPackets {
				return count, fmt.Errorf("decoder emitted out-of-range seq %d (numPackets=%d)", rSeq, numPackets)
			}
			if err := recv.acceptPacket(rSeq, maxSubmittedSeq, scratchPkt); err != nil {
				return count, fmt.Errorf("recovered packet seq %d rejected: %w", rSeq, err)
			}
			count++
		}
		return count, nil
	}

	// Stream framed packets through the simulated burst-loss channel.
	// Feedback-driven (NACK-triggered) causal repairs are emitted every 16 packets
	// and at end-of-stream whenever unresolved gaps remain inside the active window,
	// followed by cumulative receiver ACK window advancement.
	chanRNG := prng{state: cfg.seed}
	startProb := burstStartProb(cfg.lossRate, cfg.burstLen)
	burstRemaining := 0
	srcLost := uint64(0)
	repairsSent := uint64(0)
	repairsLost := uint64(0)
	recoveredCount := uint64(0)
	srcPacket := make([]byte, S)

	sendRepair := func(maxSubmittedSeq uint64) error {
		hdr, n, err := enc.EmitRepairTo(repairBuf)
		if err != nil {
			return err
		}
		// Simulate canonical 32-byte wire header framing round-trip.
		wireHdr := hdr.Encode()
		parsedHdr, err := serval.UnmarshalRepairHeader(wireHdr[:])
		if err != nil {
			return err
		}
		repairsSent++
		// Repairs also experience light independent loss (~2%) when channel loss > 0.
		if cfg.lossRate > 0 && chanRNG.float64() < 0.02 {
			repairsLost++
			return nil
		}
		if err := dec.AddRepairPacket(parsedHdr, repairBuf[:n]); err != nil {
			return err
		}
		rec, err := drainRecovered(maxSubmittedSeq)
		recoveredCount += rec
		return err
	}

	t0 := time.Now()
	for seq := uint64(0); seq < numPackets; seq++ {
		off := int(seq) * S
		copyLen := framedLen - off
		if copyLen > S {
			copyLen = S
		}
		copy(srcPacket[:copyLen], framedData[off:off+copyLen])
		clear(srcPacket[copyLen:])

		if err := enc.AddSourcePacket(seq, srcPacket); err != nil {
			return res, err
		}

		drop := false
		if cfg.forceDropSeq >= 0 && seq == uint64(cfg.forceDropSeq) {
			drop = true
		} else if cfg.lossRate > 0 {
			if burstRemaining > 0 {
				drop = true
				burstRemaining--
			} else if chanRNG.float64() < startProb {
				drop = true
				burstRemaining = cfg.burstLen - 1
			}
		}

		if drop {
			srcLost++
		} else {
			if err := recv.acceptPacket(seq, seq, srcPacket); err != nil {
				return res, err
			}
			if err := dec.AddSourcePacket(seq, srcPacket); err != nil {
				return res, err
			}
			rec, err := drainRecovered(seq)
			if err != nil {
				return res, err
			}
			recoveredCount += rec
		}

		if (seq+1)%16 == 0 || seq == numPackets-1 {
			for recv.nextInOrder <= seq {
				if !canSendRepair(repairsSent, maxRepairBudget) {
					return res, fmt.Errorf("exceeded repair safety cap %d at seq=%d (nextInOrder=%d)",
						maxRepairBudget, seq, recv.nextInOrder)
				}
				if err := sendRepair(seq); err != nil {
					return res, err
				}
			}
			if recv.nextInOrder > enc.WindowStart() {
				if err := enc.AdvanceWindow(recv.nextInOrder); err != nil {
					return res, err
				}
			}
		}
	}
	elapsed := time.Since(t0)

	// Receiver reconstructs the exact payload strictly from received wire packets
	// and transport FIN packet count (never using sender's framedLen / len(fileData)).
	recvData, err := recv.reassemble(numPackets)
	if err != nil {
		return res, err
	}
	recvHash := sha256.Sum256(recvData)
	if origHash != recvHash {
		return res, fmt.Errorf("SHA-256 mismatch!\n  sent: %s\n  recv: %s",
			hex.EncodeToString(origHash[:]), hex.EncodeToString(recvHash[:]))
	}

	tEnc := enc.NumThreads()
	tDec := dec.NumThreads()
	if err := dec.Close(); err != nil {
		return res, err
	}
	if err := enc.Close(); err != nil {
		return res, err
	}

	return transferResult{
		numPackets:     numPackets,
		srcLost:        srcLost,
		repairsSent:    repairsSent,
		repairsLost:    repairsLost,
		recoveredCount: recoveredCount,
		elapsed:        elapsed,
		sha256Hex:      hex.EncodeToString(recvHash[:]),
		tEnc:           tEnc,
		tDec:           tDec,
		windowSize:     windowSize,
	}, nil
}
