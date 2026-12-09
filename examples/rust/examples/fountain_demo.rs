// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 1 Example: Horizon-Free Exact-MDS Block Fountain
//   Demonstrates:
//     1. Streaming online source ingestion (`add_source_packet` + `finalize_source`)
//     2. Zero-shuffle lazy Tier 1 -> Tier 2 -> Tier 3 repair emission (Theorem 1.1)
//     3. Odd payload length S = 1409 bytes + compact 16-byte FountainPacketHeader framing
//     4. Exact-MDS 0.000% overhead horizon-free decoding from mixed Tier 1/2/3 repairs

use serval::{
    active_isa_name, version, FountainConfig, FountainDecoder, FountainEncoder,
    FountainPacketHeader, ServalError, Tier,
};

fn run() -> Result<(), ServalError> {
    const K: u32 = 100; // Non-power-of-two source block (T = 128)
    const S: usize = 1409; // Arbitrary odd payload length in bytes
    const BLOCK_ID: u32 = 42;

    // 1. Prepare K deterministic source packets of S bytes each.
    let mut sources: Vec<Vec<u8>> = Vec::with_capacity(K as usize);
    for i in 0..K {
        let mut pkt = vec![0u8; S];
        for (b, slot) in pkt.iter_mut().enumerate() {
            *slot = (((i.wrapping_mul(131)) ^ ((b as u32).wrapping_mul(17)) ^ 0x5A) & 0xFF) as u8;
        }
        sources.push(pkt);
    }

    // 2. Create encoder (2 local threads) and decoder (1 local thread) — strict T_enc != T_dec.
    let enc_cfg = FountainConfig::default().with_threads(2);
    let dec_cfg = FountainConfig::default().with_threads(1);
    let mut encoder = FountainEncoder::with_config(K, S, &enc_cfg)?;

    // 3. Stream source packets incrementally (online ctz(idx + 1) tournament IFFT).
    for (i, pkt) in sources.iter().enumerate() {
        encoder.add_source_packet(i as u32, pkt)?;
    }
    encoder.finalize_source()?;

    // 4. Lazily emit 60 repairs spanning ALL THREE field tiers without re-encoding:
    //    - 20 Tier 1 repairs: repair_idx 0..=19          -> coords 128..=147         (wire = 1409 B)
    //    - 20 Tier 2 repairs: repair_idx 128..=147       -> coords 256..=275         (wire = 1412 B)
    //    - 20 Tier 3 repairs: repair_idx 100_000..=100_019 -> coords 100_128..=100_147 (wire = 1412 B)
    let specs = [
        (0u32, 20u32, Tier::Tier8),
        (128u32, 20u32, Tier::Tier16),
        (100_000u32, 20u32, Tier::Tier32),
    ];

    let mut framed_repairs: Vec<Vec<u8>> = Vec::with_capacity(60);
    for (start_idx, count, expected_tier) in specs {
        let batch = encoder.emit_repair_batch(start_idx, count)?;
        assert_eq!(
            encoder.active_tier(),
            Some(expected_tier),
            "unexpected active tier after emitting at repair_idx={start_idx}"
        );
        let wire_len = batch.last().map_or(0, Vec::len);
        let coord = FountainEncoder::repair_coord(K, start_idx).unwrap();
        println!(
            "  emitted {count} repairs starting at repair_idx={start_idx} (coord={coord}) -> {expected_tier}, wire={wire_len} B"
        );

        for (j, payload) in batch.into_iter().enumerate() {
            let r_idx = start_idx + (j as u32);
            let pid = FountainEncoder::repair_packet_id(K, r_idx).unwrap();
            let hdr = FountainPacketHeader::new(BLOCK_ID, pid, K, S)?;
            let mut wire_frame = vec![0u8; FountainPacketHeader::ENCODED_BYTES + payload.len()];
            let hdr_len = hdr.write_to(&mut wire_frame)?;
            wire_frame[hdr_len..].copy_from_slice(&payload);
            framed_repairs.push(wire_frame);
        }
    }

    // 5. Simulate 60% systematic packet loss: keep 40 source packets + 60 mixed-tier repairs
    //    (exact K = 100 received packets -> 0.000% reception overhead!).
    let mut decoder = FountainDecoder::with_config(K, S, &dec_cfg)?;
    let mut kept_sources = 0u32;
    for (i, pkt) in sources.iter().enumerate() {
        if (i % 5) < 2 {
            decoder.add_packet(i as u32, pkt)?;
            kept_sources += 1;
        }
    }
    for frame in &framed_repairs {
        let hdr = FountainPacketHeader::from_slice(frame)?;
        assert_eq!(hdr.block_id, BLOCK_ID);
        assert_eq!(hdr.k, K);
        assert_eq!(hdr.payload_bytes as usize, S);
        let payload = &frame[FountainPacketHeader::ENCODED_BYTES..];
        decoder.add_packet(hdr.packet_id, payload)?;
    }

    assert!(
        decoder.can_decode(),
        "expected decoder.can_decode() == true (received={}/{})",
        decoder.received_count(),
        K
    );

    let recovered = decoder.decode()?;

    // 6. Verify bit-exact reconstruction of all K source packets.
    assert_eq!(recovered.len(), sources.len());
    for (i, (orig, rec)) in sources.iter().zip(recovered.iter()).enumerate() {
        assert_eq!(orig, rec, "verification mismatch at source packet {i}");
    }

    let stats = decoder.last_stats();
    println!(
        "fountain_demo (serval {} via {}): PASS — K={} (T={}) x {} B (enc={}T -> dec={}T) | kept {} src + {} mixed-tier repairs (max_coord={}, tier={}, regime={}) | 100% bit-exact verified!",
        version()?,
        active_isa_name()?,
        K,
        encoder.domain_size(),
        S,
        encoder.num_threads(),
        decoder.num_threads(),
        kept_sources,
        stats.repair_used_count,
        stats.max_coord,
        stats.active_tier.map_or("None", Tier::name),
        stats.regime,
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("fountain_demo failed: {err}");
        std::process::exit(1);
    }
}
