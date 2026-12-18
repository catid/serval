//! End-to-end Serval Rust demo covering v1 causal streaming (1T/4T) and v2 R4, R6, and T32.

use std::collections::BTreeMap;

use serval::{
    active_isa_name, Error, StreamConfig, StreamDecoder, StreamEncoder, StreamV2Decoder,
    StreamV2Encoder, ThreadPool, V2CodingLaw, UepTier, V2Options, WireProfile,
};

fn payload(seq: u64, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((seq.wrapping_mul(131) ^ (i as u64).wrapping_mul(17)) & 0xff) as u8)
        .collect()
}

fn demo_v1(threads: u32) -> serval::Result<()> {
    let cfg = StreamConfig {
        packet_bytes: 1408,
        window_size: 128,
        ..Default::default()
    };

    let pool = if threads > 1 {
        Some(ThreadPool::new(threads)?)
    } else {
        None
    };
    let mut enc = match pool.as_ref() {
        Some(p) => StreamEncoder::with_pool(&cfg, p)?,
        None => StreamEncoder::new(&cfg)?,
    };
    let mut dec = match pool.as_ref() {
        Some(p) => StreamDecoder::with_pool(&cfg, p)?,
        None => StreamDecoder::new(&cfg)?,
    };

    let dropped = [10u64, 11, 12, 42, 43];
    let mut truth = BTreeMap::new();
    for seq in 0..64u64 {
        let p = payload(seq, cfg.packet_bytes);
        enc.add_source_packet(seq, &p)?;
        if dropped.contains(&seq) {
            truth.insert(seq, p);
        } else {
            dec.add_source_packet(seq, &p)?;
        }
    }

    let (hdrs, reps) = enc.emit_repair_batch(dropped.len() as u32)?;
    let slices: Vec<&[u8]> = reps.iter().map(|v| v.as_slice()).collect();
    dec.add_repair_batch(&hdrs, &slices)?;

    let mut recovered = 0usize;
    while let Some((seq, data)) = dec.pop_recovered()? {
        assert_eq!(truth.get(&seq), Some(&data));
        recovered += 1;
    }
    assert_eq!(recovered, dropped.len());
    println!(
        "[Rust v1 {}T] W=128 S=1408B  dropped={} repairs={}  OK ({} packets recovered)",
        threads,
        dropped.len(),
        reps.len(),
        recovered
    );
    Ok(())
}

fn demo_v2_r(label: &str, law: V2CodingLaw) -> serval::Result<()> {
    let opts = V2Options::default_for(WireProfile::V2StreamR4)?
        .with_window(64)
        .with_packet_bytes(1408)
        .with_coding_law(law)
        .with_code_seed([0x2A; 32]);
    let mut enc = StreamV2Encoder::new(&opts)?;
    let mut dec = StreamV2Decoder::new(&opts)?;

    let dropped = [5u64, 6, 18, 19];
    let mut truth = BTreeMap::new();
    let mut got = BTreeMap::new();
    let mut r_ord = 0u64;

    for seq in 0..32u64 {
        let p = payload(seq, 1408);
        enc.add_source(seq, UepTier::High, &p)?;
        if dropped.contains(&seq) {
            truth.insert(seq, p);
        } else {
            dec.add_source(seq, UepTier::High, &p)?;
        }
        if seq == 8 || seq == 22 || seq == 31 {
            for _ in 0..2 {
                let wire = enc.emit_repair(r_ord)?;
                match dec.add_repair(r_ord, seq, &wire) {
                    Ok(()) | Err(Error::DependentRepair) => {}
                    Err(e) => return Err(e),
                }
                for (rs, _rt, rd) in dec.drain_recovered()? {
                    got.insert(rs, rd);
                }
                r_ord += 1;
            }
        }
    }
    for &d in &dropped {
        assert_eq!(got.get(&d), truth.get(&d));
    }
    println!(
        "[Rust v2 {:<3}] W=64  S=1408B  dropped={} repairs={}  OK ({} packets recovered)",
        label,
        dropped.len(),
        r_ord,
        dropped.len()
    );
    Ok(())
}

fn demo_v2_t32() -> serval::Result<()> {
    let opts = V2Options::default_for(WireProfile::V2StreamT32)?;
    let mut enc = StreamV2Encoder::new(&opts)?;
    let mut dec = StreamV2Decoder::new(&opts)?;

    let dropped = [2u64, 9, 10];
    let mut truth = BTreeMap::new();
    let mut got = BTreeMap::new();
    let mut r_ord = 0u64;

    for seq in 0..20u64 {
        let len = ((seq * 11) % 65) as usize;
        let p = payload(seq, len);
        enc.add_source(seq, UepTier::High, &p)?;
        if dropped.contains(&seq) {
            truth.insert(seq, p);
        } else {
            dec.add_source(seq, UepTier::High, &p)?;
        }
        if seq == 4 || seq == 12 || seq == 19 {
            let wire = enc.emit_repair(r_ord)?;
            assert_eq!(wire.len(), 67);
            match dec.add_repair(r_ord, seq, &wire) {
                Ok(()) | Err(Error::DependentRepair) => {}
                Err(e) => return Err(e),
            }
            for (rs, _rt, rd) in dec.drain_recovered()? {
                got.insert(rs, rd);
            }
            r_ord += 1;
        }
    }
    for &d in &dropped {
        assert_eq!(got.get(&d), truth.get(&d));
    }
    println!(
        "[Rust v2 T32] W=64  S=0..64B dropped={} repairs={} (67B wire) OK ({} packets recovered)",
        dropped.len(),
        r_ord,
        dropped.len()
    );
    Ok(())
}

fn main() -> serval::Result<()> {
    println!("Serval Rust demo (active ISA: {})", active_isa_name());
    demo_v1(1)?;
    demo_v1(4)?;
    demo_v2_r("R4", V2CodingLaw::Default)?;
    demo_v2_r("R6", V2CodingLaw::R6Ortho)?;
    demo_v2_t32()?;
    Ok(())
}
