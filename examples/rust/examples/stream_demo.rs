// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 2 Example: Zero-Delay Causal Sliding-Window Streaming FEC
//   Demonstrates:
//     1. Zero-buffering-delay causal systematic ingestion & on-demand repair emission
//     2. Strict encoder/decoder thread-count independence (enc=2T -> dec=1T)
//     3. Mid-burst early causal recovery via poll-based `drain_recovered()` (zero FFI callbacks)
//     4. Validated 32-byte little-endian `RepairHeader` framing & batched repair ingestion
//     5. Contiguous-prefix receiver ACK window advancement (`advance_window`) and bit-exact verify

use serval::{
    active_isa_name, version, RepairHeader, ServalError, StreamChunkSchedule, StreamConfig,
    StreamDecoder, StreamEncoder, StreamParityField,
};

fn drain_and_verify(
    dec: &mut StreamDecoder,
    truth: &[Vec<u8>],
    known_mask: &mut [bool],
    recovered_mask: &mut [bool],
    total_recovered: &mut u64,
    contiguous_ack: &mut u64,
) -> Result<(), ServalError> {
    let total_packets = truth.len() as u64;
    for item in dec.drain_recovered() {
        let pkt = item?;
        assert!(
            pkt.seq < total_packets,
            "recovered out-of-range seq {}",
            pkt.seq
        );
        assert_eq!(
            pkt.data, truth[pkt.seq as usize],
            "payload mismatch at recovered seq={}",
            pkt.seq
        );
        assert!(
            !recovered_mask[pkt.seq as usize],
            "duplicate recovery emitted for seq={}",
            pkt.seq
        );
        recovered_mask[pkt.seq as usize] = true;
        known_mask[pkt.seq as usize] = true;
        *total_recovered += 1;
    }
    while (*contiguous_ack as usize) < known_mask.len() && known_mask[*contiguous_ack as usize] {
        *contiguous_ack += 1;
    }
    Ok(())
}

fn run() -> Result<(), ServalError> {
    const TOTAL_PACKETS: u64 = 512;
    const W: u32 = 256;
    const S: usize = 1409; // Arbitrary odd payload length

    // Strict T_enc != T_dec: encoder uses 2 local worker threads, decoder uses 1 thread.
    let enc_cfg = StreamConfig::new(W, S)
        .with_parity_field(StreamParityField::Gf16)
        .with_chunk_schedule(StreamChunkSchedule::Flat256)
        .with_key_seed(0x2026)
        .with_threads(2);
    let dec_cfg = enc_cfg.with_threads(1);

    let mut encoder = StreamEncoder::new(&enc_cfg)?;
    let mut decoder = StreamDecoder::new(&dec_cfg)?;
    let repair_wire = encoder.repair_wire_bytes();

    // Prepare deterministic stream payloads and erasure schedule:
    //   - Burst 1: [40..=47]   (8 packets)
    //   - Burst 2: [56..=67]   (12 packets, staggered with Burst 1)
    //   - Burst 3: [280..=311] (32-packet contiguous burst)
    let mut truth: Vec<Vec<u8>> = Vec::with_capacity(TOTAL_PACKETS as usize);
    let mut dropped = vec![false; TOTAL_PACKETS as usize];
    let mut total_dropped = 0u64;

    for seq in 0..TOTAL_PACKETS {
        let mut pkt = vec![0u8; S];
        for (b, slot) in pkt.iter_mut().enumerate() {
            *slot = (((seq.wrapping_mul(97)) ^ ((b as u64).wrapping_mul(31)) ^ 0xA5) & 0xFF) as u8;
        }
        let is_lost =
            (40..48).contains(&seq) || (56..68).contains(&seq) || (280..312).contains(&seq);
        if is_lost {
            dropped[seq as usize] = true;
            total_dropped += 1;
        }
        truth.push(pkt);
    }

    let mut known_mask = vec![false; TOTAL_PACKETS as usize];
    let mut recovered_mask = vec![false; TOTAL_PACKETS as usize];
    let mut total_recovered = 0u64;
    let mut contiguous_ack = 0u64;
    let mut early_burst1_recovered = 0u64;

    for seq in 0..TOTAL_PACKETS {
        let pkt = &truth[seq as usize];
        encoder.add_source_packet(seq, pkt)?;
        if !dropped[seq as usize] {
            decoder.add_source_packet(seq, pkt)?;
            known_mask[seq as usize] = true;
            drain_and_verify(
                &mut decoder,
                &truth,
                &mut known_mask,
                &mut recovered_mask,
                &mut total_recovered,
                &mut contiguous_ack,
            )?;
        }

        // At seq == 50 (after Burst 1, before Burst 2 even starts): emit 8 single repairs
        // -> recovers all 8 packets of Burst 1 immediately in causal order!
        if seq == 50 {
            let mut rep_buf = vec![0u8; repair_wire];
            let mut hdr_wire = [0u8; RepairHeader::ENCODED_BYTES];
            for _ in 0..8 {
                let (hdr, written) = encoder.emit_repair_into(&mut rep_buf)?;
                assert_eq!(written, repair_wire);
                // Round-trip validated 32-byte portable LE wire header
                let n = hdr.write_to(&mut hdr_wire)?;
                assert_eq!(n, RepairHeader::ENCODED_BYTES);
                let parsed_hdr = RepairHeader::from_slice(&hdr_wire)?;
                assert_eq!(parsed_hdr, hdr);
                decoder.add_repair_packet(&parsed_hdr, &rep_buf[..written])?;
                drain_and_verify(
                    &mut decoder,
                    &truth,
                    &mut known_mask,
                    &mut recovered_mask,
                    &mut total_recovered,
                    &mut contiguous_ack,
                )?;
            }
            early_burst1_recovered = total_recovered;
            assert_eq!(early_burst1_recovered, 8);
        }

        // At seq == 72 (after Burst 2): emit batched 12 repairs -> recovers Burst 2,
        // then advance encoder window to the receiver's derived contiguous ACK prefix (73).
        if seq == 72 {
            let batch = encoder.emit_repair_batch(12)?;
            let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
            let payloads: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
            decoder.add_repair_batch(&hdrs, &payloads)?;
            drain_and_verify(
                &mut decoder,
                &truth,
                &mut known_mask,
                &mut recovered_mask,
                &mut total_recovered,
                &mut contiguous_ack,
            )?;
            assert_eq!(contiguous_ack, 73);
            encoder.advance_window(contiguous_ack)?;
        }

        // At seq == 320 (after 32-packet Burst 3): emit batched repairs -> Stage 1/2 + Stage 3b.
        if seq == 320 {
            let batch = encoder.emit_repair_batch(32)?;
            let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
            let payloads: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
            decoder.add_repair_batch(&hdrs, &payloads)?;
            drain_and_verify(
                &mut decoder,
                &truth,
                &mut known_mask,
                &mut recovered_mask,
                &mut total_recovered,
                &mut contiguous_ack,
            )?;
        }
    }

    assert_eq!(total_recovered, total_dropped);
    assert_eq!(contiguous_ack, TOTAL_PACKETS);
    for seq in 0..TOTAL_PACKETS {
        if dropped[seq as usize] {
            assert!(
                recovered_mask[seq as usize],
                "lost packet seq={seq} was not recovered"
            );
        }
    }

    let st = decoder.stats();
    println!(
        "stream_demo (serval {} via {}): PASS — W={}, {} pkts x {} B ({}, repair={} B, enc={}T -> dec={}T) | recovered {}/{} lost pkts (early_burst1={}, stage1={}, dense_cauchy={}, deg1_peels={}) | 100% bit-exact verified!",
        version()?,
        active_isa_name()?,
        W,
        TOTAL_PACKETS,
        S,
        StreamParityField::Gf16,
        repair_wire,
        encoder.num_threads(),
        decoder.num_threads(),
        st.packets_recovered,
        total_dropped,
        early_burst1_recovered,
        st.stage1_chunk_cancellations,
        st.stage3_dense_cauchy_solves,
        st.stage3_deg1_peels,
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("stream_demo failed: {err}");
        std::process::exit(1);
    }
}
