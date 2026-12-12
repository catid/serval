#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Mode 2 Demo: Zero-Delay Causal Sliding-Window Streaming FEC in Python.

Demonstrates:
  1. Zero-buffering-delay causal systematic ingestion with odd payload S = 1409 bytes.
  2. Mid-burst early causal recovery via pop_recovered_into() (poll FIFO; pops each
     recovered packet zero-copy straight into the caller's reusable buffer, losslessly).
  3. 32-byte little-endian RepairHeader wire serialization/deserialization.
  4. Receiver ACK window advancement (advance_window), batched repairs, asymmetric
     thread counts (T_enc = 2, T_dec = 1), and 100% bit-exact verification.
"""

from __future__ import annotations

import struct
from typing import Dict, List, Set

import serval


def main() -> int:
    total_packets = 512
    packet_bytes = 1409  # Arbitrary odd payload size
    window_size = 256

    enc_cfg = serval.StreamConfig(
        window_size=window_size,
        packet_bytes=packet_bytes,
        parity_field=serval.StreamParityField.GF16,
        chunk_schedule=serval.StreamChunkSchedule.FLAT256,
        key_seed=0x2026,
        num_threads=2,  # Independent encoder worker pool (T_enc = 2)
    )
    dec_cfg = serval.StreamConfig(
        window_size=window_size,
        packet_bytes=packet_bytes,
        parity_field=serval.StreamParityField.GF16,
        chunk_schedule=serval.StreamChunkSchedule.FLAT256,
        key_seed=0x2026,
        num_threads=1,  # Independent single-threaded decoder (T_dec = 1)
    )

    repair_wire = serval.stream_repair_wire_bytes(packet_bytes, enc_cfg.parity_field)
    print(
        f"Serval v{serval.version()} (ABI v{serval.abi_version()}, ISA={serval.active_isa_name()})"
    )
    print(
        f"Mode 2 Stream Demo: W={window_size}, {total_packets} pkts x S={packet_bytes} B "
        f"(GF16, repair_wire={repair_wire} B, T_enc=2 -> T_dec=1)"
    )

    # Deterministic stream payloads and 3 erasure bursts:
    #   - Burst 1: [40..47]   (8 packets)
    #   - Burst 2: [56..67]   (12 staggered packets)
    #   - Burst 3: [280..311] (32-packet contiguous burst)
    truth: List[bytes] = [
        struct.pack("<Q", seq)
        + bytes(
            (((seq >> 8) * 131) ^ (seq * 97) ^ (b * 31) ^ 0xA5) & 0xFF
            for b in range(8, packet_bytes)
        )
        for seq in range(total_packets)
    ]
    if len(set(truth)) != total_packets:
        raise RuntimeError("stream_demo truth payloads must all be distinct")
    lost_seqs = set(range(40, 48)) | set(range(56, 68)) | set(range(280, 312))
    recovered: Dict[int, bytes] = {}
    # Receiver-side ledger filled only by successful systematic delivery or verified recovery.
    delivered: Set[int] = set()
    early_recovered_before_burst2 = 0

    repair_scratch = bytearray(repair_wire)
    pop_scratch = bytearray(packet_bytes)

    with serval.StreamEncoder(enc_cfg) as encoder, serval.StreamDecoder(dec_cfg) as decoder:

        def drain_zero_copy() -> None:
            while True:
                seq = decoder.pop_recovered_into(pop_scratch)
                if seq is None:
                    break
                pkt_bytes = bytes(pop_scratch)
                if pkt_bytes != truth[seq]:
                    raise RuntimeError(f"bit mismatch on recovered packet seq={seq}")
                if seq in delivered:
                    raise RuntimeError(f"duplicate recovery for seq={seq}")
                recovered[seq] = pkt_bytes
                delivered.add(seq)

        for seq in range(total_packets):
            pkt = truth[seq]
            encoder.add_source_packet(seq, pkt)
            if seq not in lost_seqs:
                decoder.add_source_packet(seq, pkt)
                delivered.add(seq)
                drain_zero_copy()

            # At seq == 50 (after Burst 1, before Burst 2 even starts): emit 8 single repairs
            # -> recovers all 8 Burst-1 packets immediately via causal sliding window!
            if seq == 50:
                for _ in range(8):
                    hdr, written = encoder.emit_repair_into(repair_scratch)
                    if written != repair_wire:
                        raise RuntimeError(f"unexpected repair wire length {written} != {repair_wire}")
                    # Round-trip 32B LE RepairHeader wire framing.
                    hdr_wire = hdr.to_bytes()
                    hdr_rt = serval.RepairHeader.from_bytes(hdr_wire)
                    decoder.add_repair_packet(hdr_rt, repair_scratch)
                    drain_zero_copy()
                early_recovered_before_burst2 = len(recovered)
                print(
                    f"  seq={seq}: early Burst 1 recovery = {early_recovered_before_burst2}/8 "
                    f"(before Burst 2 even started!)"
                )

            # At seq == 72 (after Burst 2): emit 12 batched repairs + ACK window advance.
            if seq == 72:
                batch = encoder.emit_repair_batch(12)
                hdrs = [serval.RepairHeader.from_bytes(h.to_bytes()) for h, _ in batch]
                payloads = [p for _, p in batch]
                decoder.add_repair_batch(hdrs, payloads)
                for rec in decoder.drain_recovered():
                    if rec.data != truth[rec.seq]:
                        raise RuntimeError(f"bit mismatch on batch-recovered seq={rec.seq}")
                    if rec.seq in delivered:
                        raise RuntimeError(f"duplicate recovery for seq={rec.seq}")
                    recovered[rec.seq] = rec.data
                    delivered.add(rec.seq)
                # Verify every packet in [0..72] is present before advancing window past 72:
                # the receiver's own delivered/recovered ledger AND the decoder's retained
                # history (which still holds the whole prefix at this point) must both agree.
                missing_prefix = [
                    i for i in range(73) if i not in delivered or not decoder.has_source_packet(i)
                ]
                if missing_prefix:
                    raise RuntimeError(f"cannot ACK through 72; missing {missing_prefix[:10]}")
                encoder.advance_window(73)
                print(
                    f"  seq={seq}: recovered Burst 2 (total={len(recovered)}), "
                    f"ACK advance_window -> win=[{encoder.window_start}, {encoder.window_end_exclusive})"
                )

            # At seq == 320 (after 32-packet Burst 3): batched Stage 1/2 + Stage 3b solve.
            if seq == 320:
                batch = encoder.emit_repair_batch(32)
                hdrs = [h for h, _ in batch]
                payloads = [p for _, p in batch]
                decoder.add_repair_batch(hdrs, payloads)
                drain_zero_copy()
                print(f"  seq={seq}: recovered 32-packet Burst 3 (total={len(recovered)})")

        stats = decoder.stats

    if early_recovered_before_burst2 != 8:
        raise RuntimeError(f"expected 8 early recoveries, got {early_recovered_before_burst2}")
    if set(recovered.keys()) != lost_seqs:
        missing = sorted(lost_seqs - set(recovered.keys()))
        raise RuntimeError(f"missing recovered packets: {missing[:10]}")

    print(
        f"stream_demo: PASS — W={window_size}, {total_packets} pkts x {packet_bytes} B "
        f"(GF16, repair={repair_wire} B) | recovered {len(recovered)}/{len(lost_seqs)} lost pkts "
        f"(early_burst1={early_recovered_before_burst2}, stage1={stats.stage1_chunk_cancellations}, "
        f"dense_cauchy={stats.stage3_dense_cauchy_solves}, deg1_peels={stats.stage3_deg1_peels}) | "
        "100% bit-exact verified!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
