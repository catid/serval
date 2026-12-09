// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Dedicated isolated integration-test binary (separate OS process with a single #[test])
// guaranteeing 100% process-wide quiescence while exercising `unsafe { set_forced_isa / clear_forced_isa }`.

use std::collections::BTreeMap;

use serval::{
    active_isa, clear_forced_isa, has_forced_isa, host_max_isa, isa_supported, set_forced_isa,
    FountainDecoder, FountainEncoder, IsaLevel, RepairHeader, ServalError, StreamConfig,
    StreamDecoder, StreamEncoder, StreamParityField,
};

struct ScopedIsaGuard {
    prev_forced: bool,
    prev_isa: IsaLevel,
}

impl ScopedIsaGuard {
    /// Forces `isa` for the lifetime of this guard and restores prior dispatch state on `Drop`.
    ///
    /// # Safety
    /// Caller must guarantee process-wide quiescence across all threads for the guard's lifetime.
    unsafe fn force(isa: IsaLevel) -> Result<Self, ServalError> {
        let prev_forced = has_forced_isa()?;
        let prev_isa = active_isa()?;
        // SAFETY: Upheld by caller (isolated single-test process).
        unsafe { set_forced_isa(isa)? };
        Ok(Self {
            prev_forced,
            prev_isa,
        })
    }
}

impl Drop for ScopedIsaGuard {
    fn drop(&mut self) {
        // SAFETY: Upheld by isolated single-test process.
        unsafe {
            if self.prev_forced {
                let _ = set_forced_isa(self.prev_isa);
            } else {
                let _ = clear_forced_isa();
            }
        }
    }
}

fn make_packet(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(17);
    for (i, slot) in out.iter_mut().enumerate() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *slot = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) ^ (i as u64)) as u8;
    }
    out
}

#[test]
fn cross_isa_scalar_and_host_max_parity_both_modes() {
    let max_isa = host_max_isa().expect("host_max_isa");

    // Verify unsupported ISA rejection if the host lacks any ISA level (e.g. Neon on x86-64)
    let all_isas = [
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    ];
    for &isa in &all_isas {
        if !isa_supported(isa).unwrap() {
            // SAFETY: Isolated single-test process with zero concurrent codec calls.
            assert_eq!(
                unsafe { set_forced_isa(isa) },
                Err(ServalError::Unsupported)
            );
        }
    }

    // --- Mode 1: Scalar encode <-> HostMax decode AND HostMax encode <-> Scalar decode ---
    let k = 48u32;
    let s = 317usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(100 + i as u64, s)).collect();
    let r_indices = [
        0u32, 1, 2, 3, 200, 201, 202, 203, 70_000, 70_001, 70_002, 70_003,
    ];

    let scalar_repairs = {
        // SAFETY: Isolated single-test process.
        let _guard = unsafe { ScopedIsaGuard::force(IsaLevel::Scalar).unwrap() };
        assert_eq!(active_isa().unwrap(), IsaLevel::Scalar);
        assert!(has_forced_isa().unwrap());
        let mut enc = FountainEncoder::new(k, s).unwrap();
        enc.encode_block(&srcs).unwrap();
        enc.emit_repair_set(&r_indices).unwrap()
    };
    assert!(!has_forced_isa().unwrap());

    let host_repairs = {
        // SAFETY: Isolated single-test process.
        let _guard = unsafe { ScopedIsaGuard::force(max_isa).unwrap() };
        assert_eq!(active_isa().unwrap(), max_isa);
        let mut enc = FountainEncoder::new(k, s).unwrap();
        enc.encode_block(&srcs).unwrap();
        let reps = enc.emit_repair_set(&r_indices).unwrap();

        // Decode Scalar-encoded repairs under HostMax ISA!
        let mut dec = FountainDecoder::new(k, s).unwrap();
        for i in 0..k {
            if (i % 4) != 0 {
                dec.add_packet(i, &srcs[i as usize]).unwrap();
            }
        }
        for (&r_idx, rep) in r_indices.iter().zip(scalar_repairs.iter()) {
            let pid = FountainEncoder::repair_packet_id(k, r_idx).unwrap();
            dec.add_packet(pid, rep).unwrap();
        }
        assert_eq!(dec.decode().unwrap(), srcs);
        reps
    };
    assert_eq!(scalar_repairs, host_repairs);

    // Decode HostMax-encoded repairs under Scalar ISA!
    {
        // SAFETY: Isolated single-test process.
        let _guard = unsafe { ScopedIsaGuard::force(IsaLevel::Scalar).unwrap() };
        let mut dec = FountainDecoder::new(k, s).unwrap();
        for i in 0..k {
            if (i % 4) != 0 {
                dec.add_packet(i, &srcs[i as usize]).unwrap();
            }
        }
        for (&r_idx, rep) in r_indices.iter().zip(host_repairs.iter()) {
            let pid = FountainEncoder::repair_packet_id(k, r_idx).unwrap();
            dec.add_packet(pid, rep).unwrap();
        }
        assert_eq!(dec.decode().unwrap(), srcs);
    }

    // --- Mode 2 (GF16 & GF32): Scalar <-> HostMax parity in both directions ---
    for &field in &[StreamParityField::Gf16, StreamParityField::Gf32] {
        let cfg = StreamConfig::new(64, 211)
            .with_parity_field(field)
            .with_key_seed(0xABCD);
        let pkts: Vec<Vec<u8>> = (0..64u64).map(|q| make_packet(500 + q, 211)).collect();

        let scalar_batch = {
            // SAFETY: Isolated single-test process.
            let _guard = unsafe { ScopedIsaGuard::force(IsaLevel::Scalar).unwrap() };
            let mut enc = StreamEncoder::new(&cfg).unwrap();
            for seq in 0..64u64 {
                enc.add_source_packet(seq, &pkts[seq as usize]).unwrap();
            }
            enc.emit_repair_batch(10).unwrap()
        };

        let host_batch = {
            // SAFETY: Isolated single-test process.
            let _guard = unsafe { ScopedIsaGuard::force(max_isa).unwrap() };
            let mut enc = StreamEncoder::new(&cfg).unwrap();
            let mut dec = StreamDecoder::new(&cfg).unwrap();
            for seq in 0..64u64 {
                enc.add_source_packet(seq, &pkts[seq as usize]).unwrap();
                if !(20..30).contains(&seq) {
                    dec.add_source_packet(seq, &pkts[seq as usize]).unwrap();
                }
            }
            // Decode Scalar repairs under HostMax ISA!
            let hdrs: Vec<RepairHeader> = scalar_batch.iter().map(|(h, _)| *h).collect();
            let reps: Vec<&[u8]> = scalar_batch.iter().map(|(_, p)| p.as_slice()).collect();
            dec.add_repair_batch(&hdrs, &reps).unwrap();
            let rec: BTreeMap<u64, Vec<u8>> = dec
                .drain_recovered()
                .map(|r| {
                    let p = r.unwrap();
                    (p.seq, p.data)
                })
                .collect();
            assert_eq!(rec.len(), 10);
            for seq in 20..30u64 {
                assert_eq!(rec[&seq], pkts[seq as usize]);
            }
            enc.emit_repair_batch(10).unwrap()
        };
        assert_eq!(scalar_batch, host_batch);

        // Decode HostMax repairs under Scalar ISA!
        {
            // SAFETY: Isolated single-test process.
            let _guard = unsafe { ScopedIsaGuard::force(IsaLevel::Scalar).unwrap() };
            let mut dec = StreamDecoder::new(&cfg).unwrap();
            for seq in 0..64u64 {
                if !(20..30).contains(&seq) {
                    dec.add_source_packet(seq, &pkts[seq as usize]).unwrap();
                }
            }
            let hdrs: Vec<RepairHeader> = host_batch.iter().map(|(h, _)| *h).collect();
            let reps: Vec<&[u8]> = host_batch.iter().map(|(_, p)| p.as_slice()).collect();
            dec.add_repair_batch(&hdrs, &reps).unwrap();
            let rec: BTreeMap<u64, Vec<u8>> = dec
                .drain_recovered()
                .map(|r| {
                    let p = r.unwrap();
                    (p.seq, p.data)
                })
                .collect();
            assert_eq!(rec.len(), 10);
            for seq in 20..30u64 {
                assert_eq!(rec[&seq], pkts[seq as usize]);
            }
        }
    }

    assert!(!has_forced_isa().unwrap());
    assert_eq!(active_isa().unwrap(), max_isa);
}
