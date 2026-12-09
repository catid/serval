#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Mode 1 Demo: Horizon-Free Exact-MDS Block Fountain in pure Python ctypes.

Demonstrates:
  1. Streaming online source encoding (add_source_packet + finalize_source)
     with odd payload length S = 1409 bytes and non-power-of-two K = 100 (T = 128).
  2. Zero-shuffle lazy Tier 1 -> Tier 2 -> Tier 3 repair emission out to the full
     2^32 coordinate horizon (coord = 4,294,967,295).
  3. Compact 16-byte little-endian FountainPacketHeader wire framing.
  4. Exact-MDS 0.000% overhead reconstruction under 60% systematic loss with
     asymmetric encoder/decoder thread counts (T_enc = 4, T_dec = 1).
"""

from __future__ import annotations

import serval


def make_source_packets(k: int, s: int) -> list[bytes]:
    return [
        bytes(((i * 131) ^ (b * 17) ^ 0x5A) & 0xFF for b in range(s))
        for i in range(k)
    ]


def main() -> int:
    k = 100   # Non-power-of-two block size (T = 128)
    s = 1409  # Arbitrary odd payload size in bytes
    block_id = 7
    max_wire = serval.fountain_max_repair_wire_bytes(s)
    max_rep = serval.fountain_max_repair_count(k)

    source_packets = make_source_packets(k, s)

    print(
        f"Serval v{serval.version()} (ABI v{serval.abi_version()}, ISA={serval.active_isa_name()})"
    )
    print(
        f"Mode 1 Fountain Demo: K={k} (T={serval.fountain_domain_size(k)}) x S={s} B "
        f"(max_wire={max_wire} B, max_repairs={max_rep:,})"
    )

    # 1. Encode with streaming online IFFT_0 using an independent 4-thread encoder pool.
    framed_repairs: list[bytes] = []
    tier_specs = (
        ("Tier 1 (GF8)", list(range(0, 20)), serval.Tier.TIER8),
        ("Tier 2 (GF16)", list(range(128, 148)), serval.Tier.TIER16),
        (
            "Tier 3 (GF32 + 2^32-1 horizon)",
            list(range(100_000, 100_019)) + [max_rep - 1],
            serval.Tier.TIER32,
        ),
    )

    with serval.FountainEncoder(k, s, num_threads=4) as encoder:
        for idx, pkt in enumerate(source_packets):
            encoder.add_source_packet(idx, pkt)
        encoder.finalize_source()

        # Emit 60 repairs spanning all 3 field tiers without re-encoding.
        scratch = bytearray(max_wire)
        scratch_view = memoryview(scratch)
        for label, indices, expected_tier in tier_specs:
            last_written = 0
            for r_idx in indices:
                written = encoder.emit_repair_into(r_idx, scratch_view)
                last_written = written
                pid = serval.fountain_repair_packet_id(k, r_idx)
                hdr = serval.FountainPacketHeader(
                    block_id=block_id,
                    packet_id=pid,
                    k=k,
                    payload_bytes=s,
                )
                framed_repairs.append(hdr.to_bytes() + bytes(scratch_view[:written]))

            if encoder.active_tier != expected_tier:
                raise RuntimeError(
                    f"unexpected active tier {encoder.active_tier.name} (expected {expected_tier.name})"
                )
            first_coord = serval.fountain_repair_coord(k, indices[0])
            last_coord = serval.fountain_repair_coord(k, indices[-1])
            print(
                f"  emitted {len(indices):2d} repairs [{label}]: "
                f"coords {first_coord:,}..{last_coord:,}, wire={last_written} B"
            )
        scratch_view.release()

    # 2. Simulate 60% systematic loss: keep 40 source packets + 60 mixed-tier repairs
    #    (exact K = 100 packets received -> 0.000% reception overhead!).
    #    Decode on a 1-thread decoder (T_enc = 4 != T_dec = 1).
    recovered_slab = bytearray(k * s)
    with serval.FountainDecoder(k, s, num_threads=1) as decoder:
        kept_sources = 0
        for idx, pkt in enumerate(source_packets):
            if (idx % 5) < 2:
                accepted = decoder.add_packet(idx, pkt)
                if not accepted:
                    raise RuntimeError(f"unexpected duplicate rejection for source packet {idx}")
                kept_sources += 1

        for wire_frame in framed_repairs:
            frame_view = memoryview(wire_frame)
            try:
                hdr = serval.FountainPacketHeader.from_bytes(frame_view[:16])
                if hdr.block_id != block_id or hdr.k != k or hdr.payload_bytes != s:
                    raise RuntimeError(f"unexpected header {hdr}")
                decoder.add_packet(hdr.packet_id, frame_view[16:])
            finally:
                frame_view.release()

        if not decoder.can_decode:
            raise RuntimeError(f"decoder not ready: {decoder.received_count}/{k}")

        # Zero-copy flat decode directly into pre-allocated bytearray.
        decoder.decode_flat_into(recovered_slab)
        stats = decoder.last_stats

    # 3. Verify 100% bit-exact reconstruction of all K source packets.
    expected_slab = b"".join(source_packets)
    if bytes(recovered_slab) != expected_slab:
        raise RuntimeError("bit-exact verification failed!")

    print(
        f"fountain_demo: PASS — K={k} (T={stats.domain_t}) x {s} B | "
        f"kept {kept_sources} src + {stats.repair_used_count} mixed-tier repairs "
        f"(max_coord={stats.max_coord:,}, tier={stats.active_tier.name}, "
        f"regime={stats.regime.name}, T_enc=4 -> T_dec=1) | 100% bit-exact verified!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
