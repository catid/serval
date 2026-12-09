// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::thread;

use serval::{
    abi_version, active_isa, active_isa_name, check_abi, has_forced_isa, host_max_isa,
    host_max_isa_name, isa_supported, stream_repair_wire_bytes, version, FountainConfig,
    FountainDecodeRegime, FountainDecoder, FountainEncoder, FountainPacketHeader, IsaLevel,
    RepairHeader, ServalError, StreamChunkSchedule, StreamConfig, StreamDecoder, StreamEncoder,
    StreamParityField, Tier, EXPECTED_C_ABI_VERSION, FOUNTAIN_MAX_K, MAX_THREADS,
    STREAM_MAX_WINDOW, STREAM_MIN_WINDOW, STREAM_REPAIR_FLAG_GF32,
};

// ----------------------------------------------------------------------------
// Compile-time Send + !Sync verification (stable Rust 1.75)
// ----------------------------------------------------------------------------

fn assert_send<T: Send>() {}

trait NotSyncFallback {
    const IS_SYNC: bool = false;
}
struct SyncProbe<T: ?Sized>(PhantomData<T>);
impl<T: ?Sized> NotSyncFallback for SyncProbe<T> {}
impl<T: Sync + ?Sized> SyncProbe<T> {
    const IS_SYNC: bool = true;
}

const CHECK_SYNC_TRAITS: () = {
    // Positive control: u32 implements Sync
    assert!(SyncProbe::<u32>::IS_SYNC);
    // All 4 Serval handles MUST NOT implement Sync
    assert!(!SyncProbe::<FountainEncoder>::IS_SYNC);
    assert!(!SyncProbe::<FountainDecoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamEncoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamDecoder>::IS_SYNC);
};

#[test]
fn compile_time_send_and_not_sync() {
    let () = CHECK_SYNC_TRAITS;
    assert!(SyncProbe::<u32>::IS_SYNC);
    assert!(!SyncProbe::<FountainEncoder>::IS_SYNC);
    assert!(!SyncProbe::<FountainDecoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamEncoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamDecoder>::IS_SYNC);
    assert_send::<FountainEncoder>();
    assert_send::<FountainDecoder>();
    assert_send::<StreamEncoder>();
    assert_send::<StreamDecoder>();
}

fn make_packet(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xD1B5_4A32_D192_ED03);
    for (i, slot) in out.iter_mut().enumerate() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *slot = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) ^ (i as u64)) as u8;
    }
    out
}

/// Safe interior-mutable `AsRef<[u8]>` probe that returns the real payload on the first call and
/// a distinct, FULL-SIZED alternate backing allocation on any subsequent call. A double-`as_ref()`
/// regression therefore never hands native code an undersized view (no invalid read before the
/// assertion) and is caught deterministically by the call counter (and by corrupted output).
struct SingleProjectionProbe {
    good: Vec<u8>,
    alt: Vec<u8>,
    calls: Cell<usize>,
}

impl SingleProjectionProbe {
    fn new(good: Vec<u8>) -> Self {
        let alt = vec![0xA5u8; good.len()];
        Self {
            good,
            alt,
            calls: Cell::new(0),
        }
    }
}

impl AsRef<[u8]> for SingleProjectionProbe {
    fn as_ref(&self) -> &[u8] {
        let prev = self.calls.get();
        self.calls.set(prev + 1);
        if prev == 0 {
            &self.good
        } else {
            &self.alt
        }
    }
}

#[test]
fn single_as_ref_projection_soundness_at_1_64_65_rows() {
    // 1. FountainEncoder::encode_block + FountainDecoder::decode_block{,_into} at K in {1, 64, 65}
    for &k in &[1u32, 64, 65] {
        let s = 37usize;
        let raw_srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(4000 + i as u64, s)).collect();
        let enc_probes: Vec<SingleProjectionProbe> = raw_srcs
            .iter()
            .cloned()
            .map(SingleProjectionProbe::new)
            .collect();

        let mut enc = FountainEncoder::new(k, s).unwrap();
        enc.encode_block(&enc_probes).unwrap();
        for (i, probe) in enc_probes.iter().enumerate() {
            assert_eq!(
                probe.calls.get(),
                1,
                "encode_block projected AsRef != 1 time at k={k}, row={i}"
            );
        }

        // Decode using k packets via decode_block_into AND decode_block
        let repairs = enc.emit_repair_batch(0, k).unwrap();
        let ids: Vec<u32> = (0..k)
            .map(|j| FountainEncoder::repair_packet_id(k, j).unwrap())
            .collect();

        let dec_probes_1: Vec<SingleProjectionProbe> = repairs
            .iter()
            .cloned()
            .map(SingleProjectionProbe::new)
            .collect();
        let mut dec = FountainDecoder::new(k, s).unwrap();
        let mut out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
        {
            let mut out_slices: Vec<&mut [u8]> =
                out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
            dec.decode_block_into(&ids, &dec_probes_1, &mut out_slices)
                .unwrap();
        }
        assert_eq!(out_vecs, raw_srcs);
        for (i, probe) in dec_probes_1.iter().enumerate() {
            assert_eq!(
                probe.calls.get(),
                1,
                "decode_block_into projected AsRef != 1 time at k={k}, row={i}"
            );
        }

        let dec_probes_2: Vec<SingleProjectionProbe> = repairs
            .into_iter()
            .map(SingleProjectionProbe::new)
            .collect();
        let out_alloc = dec.decode_block(&ids, &dec_probes_2).unwrap();
        assert_eq!(out_alloc, raw_srcs);
        for (i, probe) in dec_probes_2.iter().enumerate() {
            assert_eq!(
                probe.calls.get(),
                1,
                "decode_block projected AsRef != 1 time at k={k}, row={i}"
            );
        }
    }

    // 2. StreamDecoder::add_repair_batch at count = 64 (stack branch) and 65 (heap branch)
    for &count in &[64u32, 65u32] {
        let s = 29usize;
        let cfg = StreamConfig::new(256, s).with_key_seed(0x4242);
        let mut enc = StreamEncoder::new(&cfg).unwrap();
        let mut dec = StreamDecoder::new(&cfg).unwrap();
        let total = 150u64;
        let pkts: Vec<Vec<u8>> = (0..total).map(|q| make_packet(6000 + q, s)).collect();
        let drop_end = 20u64 + u64::from(count);
        for seq in 0..total {
            enc.add_source_packet(seq, &pkts[seq as usize]).unwrap();
            if !(20..drop_end).contains(&seq) {
                dec.add_source_packet(seq, &pkts[seq as usize]).unwrap();
            }
        }
        let batch = enc.emit_repair_batch(count).unwrap();
        let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
        let probes: Vec<SingleProjectionProbe> = batch
            .into_iter()
            .map(|(_, p)| SingleProjectionProbe::new(p))
            .collect();
        dec.add_repair_batch(&hdrs, &probes).unwrap();
        for (i, probe) in probes.iter().enumerate() {
            assert_eq!(
                probe.calls.get(),
                1,
                "add_repair_batch projected AsRef != 1 time at count={count}, row={i}"
            );
        }
        let recovered: BTreeMap<u64, Vec<u8>> = dec
            .drain_recovered()
            .map(|r| {
                let p = r.unwrap();
                (p.seq, p.data)
            })
            .collect();
        assert_eq!(recovered.len(), count as usize);
        for seq in 20..drop_end {
            assert_eq!(recovered[&seq], pkts[seq as usize]);
        }
    }
}

#[test]
fn abi_introspection_and_error_display() {
    assert_eq!(abi_version(), EXPECTED_C_ABI_VERSION);
    assert!(check_abi().is_ok());

    let ver = version().expect("version string");
    assert!(!ver.is_empty());

    let active = active_isa().expect("active_isa");
    let max_isa = host_max_isa().expect("host_max_isa");
    assert!(!active_isa_name().expect("active_isa_name").is_empty());
    assert!(!host_max_isa_name().expect("host_max_isa_name").is_empty());
    assert!(isa_supported(IsaLevel::Scalar).expect("scalar supported"));
    assert!(isa_supported(active).expect("active supported"));
    assert!(isa_supported(max_isa).expect("max supported"));
    let _ = has_forced_isa().expect("has_forced_isa");

    // Verify Display and Error impls work purely in Rust (no C calls)
    let mismatch = ServalError::AbiVersionMismatch {
        expected: 1,
        found: 99,
    };
    assert!(mismatch.to_string().contains("expected 1, found 99"));
    assert_eq!(mismatch.code(), None);
    let err_ref: &dyn std::error::Error = &mismatch;
    assert!(err_ref.source().is_none());

    let dup = ServalError::DuplicatePacket;
    assert_eq!(dup.code(), Some(-7));
    assert!(dup.to_string().contains("duplicate"));

    let unknown = ServalError::UnknownStatus(-12345);
    assert_eq!(unknown.code(), Some(-12345));
    assert!(unknown.to_string().contains("-12345"));
}

#[test]
fn header_structural_validation_and_boundaries() {
    // FountainPacketHeader validation
    let mut fbuf = [0xAAu8; 16];
    assert_eq!(
        FountainPacketHeader::default().validate(),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        FountainPacketHeader::default().write_to(&mut fbuf),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(fbuf, [0xAAu8; 16]); // untouched on error
    assert_eq!(
        FountainPacketHeader::from_slice(&[0u8; 16]),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        FountainPacketHeader::from_slice(&[0u8; 15]),
        Err(ServalError::InvalidSize)
    );
    let valid_fh = FountainPacketHeader::new(7, 0xFFFF_FFFE, 3, 1409).unwrap();
    assert_eq!(
        valid_fh.write_to(&mut [0u8; 15]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(valid_fh.write_to(&mut fbuf), Ok(16));
    assert_eq!(FountainPacketHeader::from_slice(&fbuf), Ok(valid_fh));

    // Out-of-horizon FountainPacketHeader (for K=3, T=4, id=u32::MAX -> coord 2^32 invalid)
    let bad_fh = FountainPacketHeader {
        block_id: 1,
        packet_id: u32::MAX,
        k: 3,
        payload_bytes: 64,
    };
    assert_eq!(bad_fh.validate(), Err(ServalError::InvalidArgument));
    assert_eq!(
        FountainPacketHeader::from_slice(&bad_fh.to_le_bytes()),
        Err(ServalError::InvalidArgument)
    );

    // RepairHeader structural validation: wraparound, empty window, GF16/GF32 coord bounds
    let mut rbuf = [0xBBu8; 32];
    let empty_ok = RepairHeader {
        win_start: 100,
        win_end_exclusive: 100,
        repair_seq: 0,
        repair_coord: 0x8000,
        flags: 0,
        reserved: 0,
    };
    assert_eq!(empty_ok.write_to(&mut rbuf), Ok(32));
    assert_eq!(RepairHeader::from_slice(&rbuf), Ok(empty_ok));
    assert_eq!(
        empty_ok.write_to(&mut [0u8; 31]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        RepairHeader::from_slice(&rbuf[..31]),
        Err(ServalError::InvalidSize)
    );

    // Window wrapping across 32767 -> 0: [32760..32775) has mod coords [32760..=32767] U [0..=6]
    let wrap_collide_lo = RepairHeader {
        win_start: 32_760,
        win_end_exclusive: 32_775,
        repair_seq: 1,
        repair_coord: 3,
        flags: 0,
        reserved: 0,
    };
    let wrap_collide_hi = RepairHeader {
        repair_coord: 32_765,
        ..wrap_collide_lo
    };
    let wrap_ok = RepairHeader {
        repair_coord: 7,
        ..wrap_collide_lo
    };
    assert_eq!(
        wrap_collide_lo.validate(),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        wrap_collide_hi.validate(),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(wrap_ok.write_to(&mut rbuf), Ok(32));
    assert_eq!(RepairHeader::from_slice(&rbuf), Ok(wrap_ok));

    let bad_stream_hdrs = [
        RepairHeader {
            reserved: 1,
            ..empty_ok
        },
        RepairHeader {
            flags: 0x0002,
            ..empty_ok
        },
        RepairHeader {
            win_start: 50,
            win_end_exclusive: 49,
            ..empty_ok
        },
        RepairHeader {
            win_start: 0,
            win_end_exclusive: 32_768,
            ..empty_ok
        },
        RepairHeader {
            repair_coord: 65_536,
            flags: 0,
            ..empty_ok
        },
        RepairHeader {
            repair_coord: 1u32 << 24,
            flags: STREAM_REPAIR_FLAG_GF32,
            ..empty_ok
        },
    ];
    for bh in &bad_stream_hdrs {
        let mut scratch = [0xCCu8; 32];
        assert_eq!(bh.write_to(&mut scratch), Err(ServalError::InvalidArgument));
        assert_eq!(scratch, [0xCCu8; 32]);
        assert_eq!(
            RepairHeader::from_slice(&bh.to_le_bytes()),
            Err(ServalError::InvalidArgument)
        );
    }
}

#[test]
fn send_handles_across_threads_mid_operation() {
    assert_send::<FountainEncoder>();
    assert_send::<FountainDecoder>();
    assert_send::<StreamEncoder>();
    assert_send::<StreamDecoder>();

    let k = 16u32;
    let s = 137usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(i as u64 + 1, s)).collect();

    let mut enc = FountainEncoder::with_config(k, s, &FountainConfig::default().with_threads(2))
        .expect("create enc");
    for i in 0..8 {
        enc.add_source_packet(i, &srcs[i as usize]).unwrap();
    }

    let srcs_t1 = srcs.clone();
    let repairs = thread::spawn(move || {
        for i in 8..k {
            enc.add_source_packet(i, &srcs_t1[i as usize]).unwrap();
        }
        enc.finalize_source().unwrap();
        let reps = enc.emit_repair_batch(0, 8).unwrap();
        drop(enc);
        reps
    })
    .join()
    .expect("thread 1 panicked");

    let mut dec = FountainDecoder::with_config(k, s, &FountainConfig::default().with_threads(3))
        .expect("create dec");
    for i in 0..8 {
        dec.add_packet(i, &srcs[i as usize]).unwrap();
    }

    let recovered = thread::spawn(move || {
        for (j, rep) in repairs.iter().enumerate() {
            let pid = FountainEncoder::repair_packet_id(k, j as u32).unwrap();
            dec.add_packet(pid, rep).unwrap();
        }
        assert!(dec.can_decode());
        let out = dec.decode().unwrap();
        drop(dec);
        out
    })
    .join()
    .expect("thread 2 panicked");
    assert_eq!(recovered, srcs);

    let cfg = StreamConfig::new(32, 113).with_key_seed(77).with_threads(2);
    let mut senc = StreamEncoder::new(&cfg).unwrap();
    let mut sdec = StreamDecoder::new(&cfg).unwrap();
    let pkts: Vec<Vec<u8>> = (0..24u64).map(|q| make_packet(1000 + q, 113)).collect();
    for seq in 0..12u64 {
        senc.add_source_packet(seq, &pkts[seq as usize]).unwrap();
        if !(4..8).contains(&seq) {
            sdec.add_source_packet(seq, &pkts[seq as usize]).unwrap();
        }
    }

    let pkts_clone = pkts.clone();
    thread::spawn(move || {
        for seq in 12..24u64 {
            senc.add_source_packet(seq, &pkts_clone[seq as usize])
                .unwrap();
            sdec.add_source_packet(seq, &pkts_clone[seq as usize])
                .unwrap();
        }
        let batch = senc.emit_repair_batch(4).unwrap();
        let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
        let reps: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
        sdec.add_repair_batch(&hdrs, &reps).unwrap();

        let mut got = BTreeMap::new();
        for item in sdec.drain_recovered() {
            let pkt = item.unwrap();
            got.insert(pkt.seq, pkt.data);
        }
        assert_eq!(got.len(), 4);
        for seq in 4..8u64 {
            assert_eq!(got[&seq], pkts_clone[seq as usize]);
        }
    })
    .join()
    .expect("stream thread panicked");
}

#[test]
fn mode1_k1_zero_scratch_and_odd_sizes() {
    for &s in &[1usize, 2, 3, 5, 17, 1409] {
        let src = make_packet(500 + s as u64, s);
        let mut enc = FountainEncoder::new(1, s).unwrap();
        enc.encode_block(&[&src]).unwrap();

        let max_r = FountainEncoder::max_repair_count(1);
        assert_eq!(max_r, u32::MAX);

        let indices = [0u32, 1, 254, 255, 65535, max_r - 1];
        let repairs = enc.emit_repair_set(&indices).unwrap();
        assert_eq!(repairs.len(), indices.len());
        let aligned = FountainEncoder::max_repair_wire_bytes(s);
        assert_eq!(repairs[0].len(), s);
        assert_eq!(repairs[2].len(), s);
        assert_eq!(repairs[3].len(), aligned);
        assert_eq!(repairs[4].len(), aligned);
        assert_eq!(repairs[5].len(), aligned);

        let mut dec = FountainDecoder::new(1, s).unwrap();
        for (&r_idx, rep) in indices.iter().zip(repairs.iter()) {
            dec.reset(1, s).unwrap();
            let pid = FountainEncoder::repair_packet_id(1, r_idx).unwrap();
            dec.add_packet(pid, rep).unwrap();
            assert!(dec.can_decode());
            let rec = dec.decode().unwrap();
            assert_eq!(rec.len(), 1);
            assert_eq!(rec[0], src);
        }
    }
}

#[test]
fn mode1_k3_s5_cross_tier_set_and_zero_alloc_into() {
    let k = 3u32;
    let s = 5usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(i as u64 + 90, s)).collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();

    let indices = [251u32, 252, 65531, 65532];
    let expected_lens = [5usize, 8, 8, 8];

    let set_alloc = enc.emit_repair_set(&indices).unwrap();
    let actual_lens: Vec<usize> = set_alloc.iter().map(Vec::len).collect();
    assert_eq!(actual_lens, expected_lens);

    let mut b0 = [0xCCu8; 5];
    let mut b1 = [0xCCu8; 8];
    let mut b2 = [0xCCu8; 8];
    let mut b3 = [0xCCu8; 8];
    let mut written = [0usize; 4];
    {
        let mut outs: [&mut [u8]; 4] = [&mut b0, &mut b1, &mut b2, &mut b3];
        enc.emit_repair_set_into(&indices, &mut outs, &mut written)
            .unwrap();
    }
    assert_eq!(written, expected_lens);
    assert_eq!(&b0[..], set_alloc[0].as_slice());
    assert_eq!(&b1[..], set_alloc[1].as_slice());
    assert_eq!(&b2[..], set_alloc[2].as_slice());
    assert_eq!(&b3[..], set_alloc[3].as_slice());

    let mut small_flat = [0u8; 20];
    let mut w_small = [0usize; 4];
    assert_eq!(
        enc.emit_repair_set_flat_into(&indices, &mut small_flat, 5, &mut w_small),
        Err(ServalError::InvalidSize)
    );
    let mut t1_flat = [0u8; 15];
    let mut w_t1 = [0usize; 3];
    enc.emit_repair_set_flat_into(&[0, 1, 251], &mut t1_flat, 5, &mut w_t1)
        .unwrap();
    assert_eq!(w_t1, [5, 5, 5]);
    assert_eq!(&t1_flat[10..15], &b0[..]);

    let dup_indices = [65532u32, 251, 65532, 252];
    let dup_out = enc.emit_repair_set(&dup_indices).unwrap();
    assert_eq!(dup_out[0], set_alloc[3]);
    assert_eq!(dup_out[1], set_alloc[0]);
    assert_eq!(dup_out[2], set_alloc[3]);
    assert_eq!(dup_out[3], set_alloc[1]);

    let mut dec = FountainDecoder::new(k, s).unwrap();
    for &pos in &[0usize, 1, 3] {
        let pid = FountainEncoder::repair_packet_id(k, indices[pos]).unwrap();
        dec.add_packet(pid, &set_alloc[pos]).unwrap();
    }
    assert!(dec.can_decode());
    assert_eq!(dec.decode().unwrap(), srcs);
}

#[test]
fn mode1_padded_short_tier_inputs_accepted_with_nonzero_slack() {
    let k = 10u32;
    let s = 5usize;
    let aligned = FountainEncoder::max_repair_wire_bytes(s);
    assert_eq!(aligned, 8);

    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(200 + i as u64, s)).collect();
    // Bulk encode_block accepts slices with len >= S (consuming first S bytes)
    let overlong_srcs: Vec<Vec<u8>> = srcs
        .iter()
        .map(|p| {
            let mut v = p.clone();
            v.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
            v
        })
        .collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&overlong_srcs).unwrap();

    let r_indices = [0u32, 1, 2, 240, 241, 65536, 100_000];
    let repairs = enc.emit_repair_set(&r_indices).unwrap();
    assert_eq!(repairs[0].len(), 5);
    assert_eq!(repairs[3].len(), 8);

    let mut ids = Vec::new();
    let mut pkts = Vec::new();
    for i in 0..3u32 {
        let mut padded = srcs[i as usize].clone();
        padded.extend_from_slice(&[0xFF, 0xEE, 0xDD]);
        ids.push(i);
        pkts.push(padded);
    }
    for (j, &r_idx) in r_indices.iter().enumerate() {
        let pid = FountainEncoder::repair_packet_id(k, r_idx).unwrap();
        let mut p = repairs[j].clone();
        if p.len() == s {
            p.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        }
        assert_eq!(p.len(), aligned);
        ids.push(pid);
        pkts.push(p);
    }

    let mut dec = FountainDecoder::new(k, s).unwrap();
    for (&pid, pkt) in ids.iter().zip(pkts.iter()) {
        dec.add_packet(pid, pkt).unwrap();
    }
    assert!(dec.can_decode());
    assert_eq!(dec.decode().unwrap(), srcs);

    let rec2 = dec.decode_block(&ids, &pkts).unwrap();
    assert_eq!(rec2, srcs);
}

#[test]
fn mode1_post_decode_block_reuse_and_preflight_cleanup_from_populated() {
    let k = 12u32;
    let s = 37usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(300 + i as u64, s)).collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();

    let repairs = enc.emit_repair_batch(0, 6).unwrap();
    let mut ids = Vec::new();
    let mut pkts = Vec::new();
    for i in 0..6u32 {
        ids.push(i);
        pkts.push(srcs[i as usize].clone());
    }
    for (j, rep) in repairs.into_iter().enumerate() {
        ids.push(FountainEncoder::repair_packet_id(k, j as u32).unwrap());
        pkts.push(rep);
    }

    let mut dec =
        FountainDecoder::with_config(k, s, &FountainConfig::default().with_threads(2)).unwrap();

    let reseed_and_assert_populated = |dec: &mut FountainDecoder| {
        let rec = dec.decode_block(&ids, &pkts).unwrap();
        assert_eq!(rec, srcs);
        assert!(dec.can_decode());
        assert_eq!(dec.received_count(), k);
        assert_ne!(dec.last_regime(), FountainDecodeRegime::None);
        assert_eq!(dec.num_threads(), 2);
    };

    let assert_clean_empty = |dec: &FountainDecoder| {
        assert!(!dec.can_decode());
        assert_eq!(dec.received_count(), 0);
        assert_eq!(dec.last_regime(), FountainDecodeRegime::None);
        assert_eq!(dec.num_threads(), 2);
    };

    // 1. Successful decode_block leaves reusable state & stats
    reseed_and_assert_populated(&mut dec);
    assert_eq!(dec.decode().unwrap(), srcs);

    // 2. Rust preflight error: mismatched ids/packets on decode_block_into clears populated state!
    reseed_and_assert_populated(&mut dec);
    let mut out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
    {
        let mut outs: Vec<&mut [u8]> = out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
        assert_eq!(
            dec.decode_block_into(&ids[..1], &pkts, &mut outs),
            Err(ServalError::InvalidArgument)
        );
    }
    assert_clean_empty(&dec);

    // 3. Rust preflight error: wrong output row count (InvalidSize) clears populated state!
    reseed_and_assert_populated(&mut dec);
    {
        let mut short_outs: Vec<&mut [u8]> = out_vecs
            .iter_mut()
            .take((k - 1) as usize)
            .map(|v| v.as_mut_slice())
            .collect();
        assert_eq!(
            dec.decode_block_into(&ids, &pkts, &mut short_outs),
            Err(ServalError::InvalidSize)
        );
    }
    assert_clean_empty(&dec);

    // 4. Rust preflight error: undersized output row clears populated state!
    reseed_and_assert_populated(&mut dec);
    let mut bad_row = vec![0u8; s - 1];
    {
        let mut outs: Vec<&mut [u8]> = out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
        outs[0] = &mut bad_row;
        assert_eq!(
            dec.decode_block_into(&ids, &pkts, &mut outs),
            Err(ServalError::InvalidSize)
        );
    }
    assert_clean_empty(&dec);

    // 5. Rust preflight error on decode_block_flat_into (bad lens len & short out_flat) clears populated state!
    reseed_and_assert_populated(&mut dec);
    let mut flat_out = vec![0u8; (k as usize) * s];
    assert_eq!(
        dec.decode_block_flat_into(&ids, &[], 0, Some(&[s]), &mut flat_out, 0),
        Err(ServalError::InvalidArgument)
    );
    assert_clean_empty(&dec);

    reseed_and_assert_populated(&mut dec);
    assert_eq!(
        dec.decode_block_flat_into(&ids, &[], 0, None, &mut flat_out[..(k as usize) * s - 1], 0),
        Err(ServalError::InvalidSize)
    );
    assert_clean_empty(&dec);

    // 6. Zero packets -> NeedMorePackets and clean state
    reseed_and_assert_populated(&mut dec);
    assert_eq!(
        dec.decode_block_flat_into(&[], &[], 0, None, &mut flat_out, 0),
        Err(ServalError::NeedMorePackets)
    );
    assert_clean_empty(&dec);

    reseed_and_assert_populated(&mut dec);
    assert_eq!(
        dec.decode_block(&[], &pkts[..0]),
        Err(ServalError::NeedMorePackets)
    );
    assert_clean_empty(&dec);

    // 7. C-side malformed packet length (full K-packet set) clears populated state and allows
    //    immediate incremental reuse!
    reseed_and_assert_populated(&mut dec);
    assert!(ids.len() >= k as usize);
    let mut bad_pkts = pkts.clone();
    bad_pkts[1] = vec![0u8; s - 1];
    assert_eq!(
        dec.decode_block(&ids, &bad_pkts),
        Err(ServalError::InvalidSize)
    );
    assert_clean_empty(&dec);

    // 8. Allocating decode_block validates in native C order BEFORE allocating K*S output:
    //    per row ID range (CapacityExceeded) then wire length (InvalidSize), then duplicate IDs
    //    (DuplicatePacket), then `0 < len < K` (NeedMorePackets) -- identical to the slice API.
    reseed_and_assert_populated(&mut dec);
    let few_ids = [0u32, 1];
    let few_bad_len = [vec![0u8; s], vec![0u8; s - 1]];
    assert_eq!(
        dec.decode_block(&few_ids, &few_bad_len),
        Err(ServalError::InvalidSize)
    );
    assert_clean_empty(&dec);

    reseed_and_assert_populated(&mut dec);
    let few_ok = [vec![0u8; s], vec![0u8; s]];
    assert_eq!(
        dec.decode_block(&few_ids, &few_ok),
        Err(ServalError::NeedMorePackets)
    );
    assert_clean_empty(&dec);

    // Row order: a bad length in row 0 wins over an invalid ID in row 1 (C row-order checks).
    reseed_and_assert_populated(&mut dec);
    let row_order_pkts = [vec![0u8; s - 1], vec![0u8; s]];
    assert_eq!(
        dec.decode_block(&[0u32, u32::MAX], &row_order_pkts),
        Err(ServalError::InvalidSize)
    );
    assert_clean_empty(&dec);

    // Empty packet slices: identical InvalidSize across allocating, slice, and flat APIs (an
    // empty slice is passed as a non-null dangling pointer, never NULL).
    let empty_pkt: [Vec<u8>; 1] = [Vec::new()];
    reseed_and_assert_populated(&mut dec);
    assert_eq!(
        dec.decode_block(&[0u32], &empty_pkt),
        Err(ServalError::InvalidSize)
    );
    assert_clean_empty(&dec);
    reseed_and_assert_populated(&mut dec);
    {
        let mut outs: Vec<&mut [u8]> = out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
        assert_eq!(
            dec.decode_block_into(&[0u32], &empty_pkt, &mut outs),
            Err(ServalError::InvalidSize)
        );
    }
    assert_clean_empty(&dec);
    reseed_and_assert_populated(&mut dec);
    assert_eq!(
        dec.decode_block_flat_into(&[0u32], &[], 0, Some(&[0usize]), &mut flat_out, 0),
        Err(ServalError::InvalidSize)
    );
    assert_clean_empty(&dec);

    reseed_and_assert_populated(&mut dec);
    let mut invalid_ids = ids.clone();
    invalid_ids[0] = u32::MAX;
    assert_eq!(
        dec.decode_block(&invalid_ids, &pkts),
        Err(ServalError::CapacityExceeded)
    );
    assert_clean_empty(&dec);

    // Same invalid ID through the slice API reaches native C validation with identical status.
    reseed_and_assert_populated(&mut dec);
    {
        let mut outs: Vec<&mut [u8]> = out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
        assert_eq!(
            dec.decode_block_into(&invalid_ids, &pkts, &mut outs),
            Err(ServalError::CapacityExceeded)
        );
    }
    assert_clean_empty(&dec);

    // 9. Zero packets with EMPTY outputs: C clears and reports NeedMorePackets before looking at
    //    output pointers/count/stride; both caller-buffer APIs mirror that precedence.
    reseed_and_assert_populated(&mut dec);
    assert_eq!(
        dec.decode_block_into(&[], &pkts[..0], &mut []),
        Err(ServalError::NeedMorePackets)
    );
    assert_clean_empty(&dec);
    reseed_and_assert_populated(&mut dec);
    assert_eq!(
        dec.decode_block_flat_into(&[], &[], 0, None, &mut [], 0),
        Err(ServalError::NeedMorePackets)
    );
    assert_clean_empty(&dec);

    // 10. Underfilled duplicate IDs [0, 0] at K = 3 -> DuplicatePacket (matches C), both APIs.
    {
        let k3 = 3u32;
        let s3 = 5usize;
        let mut d3 =
            FountainDecoder::with_config(k3, s3, &FountainConfig::default().with_threads(2))
                .unwrap();
        let dup_ids = [0u32, 0];
        let dup_pkts = [vec![1u8; s3], vec![1u8; s3]];
        assert_eq!(
            d3.decode_block(&dup_ids, &dup_pkts),
            Err(ServalError::DuplicatePacket)
        );
        assert!(!d3.can_decode());
        assert_eq!(d3.received_count(), 0);
        let mut rows3: Vec<Vec<u8>> = (0..k3).map(|_| vec![0u8; s3]).collect();
        let mut outs3: Vec<&mut [u8]> = rows3.iter_mut().map(|v| v.as_mut_slice()).collect();
        assert_eq!(
            d3.decode_block_into(&dup_ids, &dup_pkts, &mut outs3),
            Err(ServalError::DuplicatePacket)
        );
        assert_eq!(d3.received_count(), 0);
        assert_eq!(d3.num_threads(), 2);
    }

    for (&pid, pkt) in ids.iter().zip(pkts.iter()) {
        dec.add_packet(pid, pkt).unwrap();
    }
    assert!(dec.can_decode());
    assert_eq!(dec.decode().unwrap(), srcs);
}

#[test]
fn mode1_nonempty_decode_block_flat_into_and_decode_missing_into() {
    let k = 10u32;
    let s = 17usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(11_000 + i as u64, s)).collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();

    // Mix surviving sources (17B) + Tier-2 repair (20B) + Tier-1 repair (17B, last row tight!)
    let mut ids = Vec::new();
    let mut pkts = Vec::new();
    for i in 0..6u32 {
        ids.push(i);
        pkts.push(srcs[i as usize].clone());
    }
    let rep_indices = [240u32, 241, 65536, 0]; // last repair is Tier-1 (17B)
    let reps = enc.emit_repair_set(&rep_indices).unwrap();
    assert_eq!(reps[0].len(), 20);
    assert_eq!(reps[3].len(), 17);
    for (&r_idx, rep) in rep_indices.iter().zip(reps.into_iter()) {
        ids.push(FountainEncoder::repair_packet_id(k, r_idx).unwrap());
        pkts.push(rep);
    }

    // Independent strides + exact final-row size (no trailing padding after final 17-byte row!)
    let in_stride = 32usize;
    let out_stride = 40usize;
    let lens: Vec<usize> = pkts.iter().map(Vec::len).collect();
    let tight_in_len = (pkts.len() - 1) * in_stride + *lens.last().unwrap();
    let mut flat_in = vec![0xEEu8; tight_in_len];
    for (i, p) in pkts.iter().enumerate() {
        let off = i * in_stride;
        flat_in[off..off + p.len()].copy_from_slice(p);
    }
    let tight_out_len = ((k as usize) - 1) * out_stride + s;
    let mut flat_out = vec![0x77u8; tight_out_len];

    let mut dec = FountainDecoder::new(k, s).unwrap();
    dec.decode_block_flat_into(
        &ids,
        &flat_in,
        in_stride,
        Some(&lens),
        &mut flat_out,
        out_stride,
    )
    .unwrap();
    for i in 0..k {
        let off = (i as usize) * out_stride;
        assert_eq!(&flat_out[off..off + s], srcs[i as usize].as_slice());
    }

    // Test decode_missing_into: pass None for surviving rows [0..6] and Some for lost rows [6..10]!
    let mut lost_bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; s]).collect();
    {
        let mut opt_rows: Vec<Option<&mut [u8]>> = Vec::with_capacity(k as usize);
        for _ in 0..6 {
            opt_rows.push(None);
        }
        for b in &mut lost_bufs {
            opt_rows.push(Some(b.as_mut_slice()));
        }
        dec.decode_missing_into(&mut opt_rows).unwrap();
    }
    for (j, buf) in lost_bufs.iter().enumerate() {
        assert_eq!(buf, &srcs[6 + j]);
    }

    // Passing None for a LOST source slot is rejected with InvalidArgument
    {
        let mut bad_opts: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
        assert_eq!(
            dec.decode_missing_into(&mut bad_opts),
            Err(ServalError::InvalidArgument)
        );
    }
}

#[test]
fn mode1_tiers_horizon_and_adversarial_inputs() {
    assert_eq!(
        FountainEncoder::new(0, 64).unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        FountainEncoder::new(FOUNTAIN_MAX_K + 1, 64).unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        FountainEncoder::new(4, 0).unwrap_err(),
        ServalError::InvalidSize
    );
    assert_eq!(
        FountainEncoder::with_config(
            4,
            64,
            &FountainConfig::default().with_threads(MAX_THREADS + 1)
        )
        .unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        FountainDecoder::new(0, 64).unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        FountainDecoder::new(4, 0).unwrap_err(),
        ServalError::InvalidSize
    );

    let cfg = FountainConfig::default().with_threads(2);
    let mut enc = FountainEncoder::with_config(8, 19, &cfg).unwrap();
    assert_eq!(enc.num_threads(), 2);
    assert!(!enc.finalized());
    assert_eq!(enc.finalize_source(), Err(ServalError::NeedMorePackets));
    assert_eq!(enc.emit_repair(0), Err(ServalError::InvalidArgument));
    assert_eq!(
        enc.emit_repair_batch(0, 0),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(enc.emit_repair_set(&[]), Err(ServalError::InvalidArgument));
    assert_eq!(enc.add_source_packet(0, &[]), Err(ServalError::InvalidSize));
    assert_eq!(
        enc.add_source_packet(0, &[0u8; 18]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        enc.add_source_packet(8, &[0u8; 19]),
        Err(ServalError::InvalidArgument)
    );
    // Wrong row count in encode_block returns InvalidSize (matching C)
    assert_eq!(
        enc.encode_block(&[&[0u8; 19][..]]),
        Err(ServalError::InvalidSize)
    );

    let srcs: Vec<Vec<u8>> = (0..8u32).map(|i| make_packet(700 + i as u64, 19)).collect();
    enc.add_source_packet(0, &srcs[0]).unwrap();
    assert_eq!(
        enc.add_source_packet(0, &srcs[0]),
        Err(ServalError::DuplicatePacket)
    );
    for i in 1..8u32 {
        enc.add_source_packet(i, &srcs[i as usize]).unwrap();
    }
    enc.finalize_source().unwrap();
    assert!(enc.finalized());

    // Failed transactional reset leaves finalized state and num_threads intact
    assert_eq!(enc.reset(0, 19), Err(ServalError::InvalidArgument));
    assert_eq!(enc.reset(8, 0), Err(ServalError::InvalidSize));
    assert_eq!(
        enc.reset_with_config(
            8,
            19,
            &FountainConfig::default().with_threads(MAX_THREADS + 1)
        ),
        Err(ServalError::InvalidArgument)
    );
    assert!(enc.finalized());
    assert_eq!(enc.source_count(), 8);
    assert_eq!(enc.packet_bytes(), 19);
    assert_eq!(enc.num_threads(), 2);

    let max_r = FountainEncoder::max_repair_count(8);
    assert_eq!(enc.emit_repair(max_r), Err(ServalError::CapacityExceeded));
    assert_eq!(
        enc.emit_repair_batch(max_r - 2, 3),
        Err(ServalError::CapacityExceeded)
    );
    let mut short_out = [0u8; 18];
    assert_eq!(
        enc.emit_repair_into(0, &mut short_out),
        Err(ServalError::InvalidSize)
    );
    assert!(enc.emit_repair_batch(0, 0).unwrap().is_empty());
    assert!(enc.emit_repair_set(&[]).unwrap().is_empty());

    let r_last = enc.emit_repair(max_r - 1).unwrap();
    assert_eq!(r_last.len(), 20);
    assert_eq!(enc.active_tier(), Some(Tier::Tier32));

    let mut dec = FountainDecoder::with_config(8, 19, &cfg).unwrap();
    assert_eq!(dec.decode(), Err(ServalError::NeedMorePackets));
    assert_eq!(dec.add_packet(0, &[]), Err(ServalError::InvalidSize));
    assert_eq!(dec.add_packet(0, &[0u8; 18]), Err(ServalError::InvalidSize));
    assert_eq!(dec.add_packet(0, &[0u8; 21]), Err(ServalError::InvalidSize));
    // Wrong row count in decode_into returns InvalidSize (matching C)
    let mut one_row = [0u8; 19];
    assert_eq!(
        dec.decode_into(&mut [&mut one_row[..]]),
        Err(ServalError::InvalidSize)
    );

    dec.reset(6, 19).unwrap();
    assert_eq!(dec.num_threads(), 2);
    assert_eq!(
        dec.add_packet(u32::MAX, &[0u8; 20]),
        Err(ServalError::CapacityExceeded)
    );

    dec.reset(8, 19).unwrap();
    for i in 0..7u32 {
        dec.add_packet(i, &srcs[i as usize]).unwrap();
    }
    assert_eq!(
        dec.add_packet(0, &srcs[0]),
        Err(ServalError::DuplicatePacket)
    );
    assert!(!dec.can_decode());
    assert_eq!(dec.decode(), Err(ServalError::NeedMorePackets));

    let pid_last = FountainEncoder::repair_packet_id(8, max_r - 1).unwrap();
    dec.add_packet(pid_last, &r_last).unwrap();
    assert!(dec.can_decode());

    let mut flat_short = vec![0u8; 8 * 19 - 1];
    assert_eq!(
        dec.decode_flat_into(&mut flat_short),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(dec.decode().unwrap(), srcs);

    enc.reset(4, 17).unwrap();
    assert_eq!(enc.num_threads(), 2);
    assert_eq!(enc.source_count(), 4);
    assert_eq!(enc.packet_bytes(), 17);
}

#[test]
fn mode2_gf16_gf32_schedules_rollover_fifo_eviction_partial_commit_and_adversarial() {
    assert_eq!(
        StreamEncoder::new(&StreamConfig::new(STREAM_MIN_WINDOW - 1, 64)).unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        StreamEncoder::new(&StreamConfig::new(STREAM_MAX_WINDOW + 1, 64)).unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        StreamEncoder::new(&StreamConfig::new(32, 0)).unwrap_err(),
        ServalError::InvalidSize
    );
    assert_eq!(
        StreamEncoder::new(&StreamConfig::new(32, 64).with_max_chunk_size(48)).unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        StreamEncoder::new(&StreamConfig::new(32, 64).with_decoder_history_windows(5)).unwrap_err(),
        ServalError::InvalidArgument
    );
    assert_eq!(
        StreamDecoder::new(&StreamConfig::new(32, 64).with_threads(MAX_THREADS + 1)).unwrap_err(),
        ServalError::InvalidArgument
    );

    let configs = [
        (
            StreamParityField::Gf16,
            StreamChunkSchedule::Flat256,
            19usize,
        ),
        (
            StreamParityField::Gf32,
            StreamChunkSchedule::DyadicRamp,
            17usize,
        ),
        (
            StreamParityField::Gf16,
            StreamChunkSchedule::DyadicRamp,
            1usize,
        ),
        (
            StreamParityField::Gf32,
            StreamChunkSchedule::Flat256,
            3usize,
        ),
    ];

    for (field, sched, s) in configs {
        let cfg = StreamConfig::new(64, s)
            .with_parity_field(field)
            .with_chunk_schedule(sched)
            .with_key_seed(0xBEEF);
        let mut enc = StreamEncoder::new(&cfg).unwrap();
        let mut dec = StreamDecoder::new(&cfg).unwrap();
        let wire = stream_repair_wire_bytes(s, field);
        assert_eq!(enc.repair_wire_bytes(), wire);
        assert_eq!(dec.repair_wire_bytes(), wire);
        assert_eq!(enc.emit_repair(), Err(ServalError::NeedMorePackets));

        let start_seq = 32_740u64;
        let count = 80u64;
        let mut truth = BTreeMap::new();
        let mut lost = Vec::new();
        for i in 0..count {
            let seq = start_seq + i;
            let pkt = make_packet(seq + (s as u64) * 17, s);
            enc.add_source_packet(seq, &pkt).unwrap();
            let drop_it = (20..28).contains(&i) || (44..50).contains(&i);
            if drop_it {
                lost.push(seq);
            } else {
                dec.add_source_packet(seq, &pkt).unwrap();
            }
            truth.insert(seq, pkt);
        }

        let n_rep = lost.len() as u32;
        let mut rep_flat = vec![0u8; (n_rep as usize) * wire];
        let mut hdrs = vec![RepairHeader::default(); n_rep as usize];
        enc.emit_repair_batch_flat_into(n_rep, &mut rep_flat, wire, &mut hdrs)
            .unwrap();
        assert_eq!(hdrs[0].parity_field(), field);
        dec.add_repair_batch_flat(&hdrs, &rep_flat, wire).unwrap();

        if s > 1 {
            let before = dec.pending_recovered_count();
            assert!(before > 0);
            let mut too_short = vec![0u8; s - 1];
            assert_eq!(
                dec.pop_recovered_into(&mut too_short),
                Err(ServalError::InvalidSize)
            );
            assert_eq!(dec.pending_recovered_count(), before);
        }

        let mut recovered = BTreeMap::new();
        for item in dec.drain_recovered() {
            let pkt = item.unwrap();
            recovered.insert(pkt.seq, pkt.data);
        }
        assert_eq!(recovered.len(), lost.len());
        for &seq in &lost {
            assert_eq!(recovered[&seq], truth[&seq]);
            assert!(dec.has_source_packet(seq));
            let mut copy = vec![0u8; s];
            assert_eq!(dec.copy_source_packet(seq, &mut copy).unwrap(), s);
            assert_eq!(copy, truth[&seq]);
        }
        assert_eq!(
            dec.copy_source_packet(999_999, &mut vec![0u8; s]),
            Err(ServalError::NeedMorePackets)
        );
    }

    // Partial commit on add_repair_batch + sequence-only pop_recovered_seq!
    {
        let pcfg = StreamConfig::new(16, 23).with_key_seed(0x123);
        let mut penc = StreamEncoder::new(&pcfg).unwrap();
        let mut pdec = StreamDecoder::new(&pcfg).unwrap();
        let p0 = make_packet(1, 23);
        let p1 = make_packet(2, 23);
        penc.add_source_packet(0, &p0).unwrap();
        penc.add_source_packet(1, &p1).unwrap();
        // Drop seq 0; deliver seq 1
        pdec.add_source_packet(1, &p1).unwrap();

        let (good_hdr, good_rep) = penc.emit_repair().unwrap();
        let mut forged_rep = good_rep.clone();
        forged_rep[0] ^= 0xFF; // Contradictory repair after seq 0 is already recovered!
        let err = pdec.add_repair_batch(&[good_hdr, good_hdr], &[&good_rep, &forged_rep]);
        assert!(
            err.is_err(),
            "second contradictory repair in batch must return error"
        );
        // First valid repair committed & recovered seq 0 into FIFO -> pop via pop_recovered_seq!
        assert_eq!(pdec.pop_recovered_seq().unwrap(), Some(0));
        assert_eq!(pdec.pop_recovered_seq().unwrap(), None);
        let mut recovered_p0 = vec![0u8; 23];
        assert_eq!(pdec.copy_source_packet(0, &mut recovered_p0).unwrap(), 23);
        assert_eq!(recovered_p0, p0);
    }

    // Bounded FIFO eviction without polling
    let evict_cfg = StreamConfig::new(16, 23)
        .with_decoder_history_windows(1)
        .with_key_seed(9);
    let mut enc = StreamEncoder::new(&evict_cfg).unwrap();
    let mut dec = StreamDecoder::new(&evict_cfg).unwrap();
    for seq in 0..16u64 {
        let pkt = make_packet(seq + 10, 23);
        enc.add_source_packet(seq, &pkt).unwrap();
        if !(2..6).contains(&seq) {
            dec.add_source_packet(seq, &pkt).unwrap();
        }
    }
    let reps = enc.emit_repair_batch(4).unwrap();
    for (h, p) in &reps {
        dec.add_repair_packet(h, p).unwrap();
    }
    assert_eq!(dec.pending_recovered_count(), 4);

    for seq in 16..320u64 {
        let pkt = make_packet(seq + 10, 23);
        enc.add_source_packet(seq, &pkt).unwrap();
        dec.add_source_packet(seq, &pkt).unwrap();
    }
    assert!(!dec.has_source_packet(2));
    let drained_old: Vec<_> = dec
        .drain_recovered()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(drained_old.is_empty());

    let pkt320 = make_packet(330, 23);
    let pkt321 = make_packet(331, 23);
    enc.add_source_packet(320, &pkt320).unwrap();
    enc.add_source_packet(321, &pkt321).unwrap();
    dec.add_source_packet(321, &pkt321).unwrap();
    let (h_new, p_new) = enc.emit_repair().unwrap();
    dec.add_repair_packet(&h_new, &p_new).unwrap();
    let fresh = dec.pop_recovered().unwrap().expect("recovered seq 320");
    assert_eq!(fresh.seq, 320);
    assert_eq!(fresh.data, pkt320);
    assert_eq!(dec.pop_recovered().unwrap(), None);

    // Malicious / forged RepairHeaders & payloads rejected cleanly
    let wire = dec.repair_wire_bytes();
    let zeros = vec![0u8; wire];
    let ones = vec![0x5Au8; wire];
    let bad_headers = [
        RepairHeader {
            win_start: 320,
            win_end_exclusive: 310,
            repair_seq: 99,
            repair_coord: 0x8000,
            flags: 0,
            reserved: 0,
        },
        RepairHeader {
            win_start: 300,
            win_end_exclusive: 322,
            repair_seq: 101,
            repair_coord: 0x8000,
            flags: 0,
            reserved: 0,
        },
        RepairHeader {
            win_start: 310,
            win_end_exclusive: 322,
            repair_seq: 102,
            repair_coord: 315,
            flags: 0,
            reserved: 0,
        },
        RepairHeader {
            win_start: 310,
            win_end_exclusive: 322,
            repair_seq: 103,
            repair_coord: 0x1_0000,
            flags: 0,
            reserved: 0,
        },
        RepairHeader {
            win_start: 310,
            win_end_exclusive: 322,
            repair_seq: 104,
            repair_coord: 0x80_0000,
            flags: STREAM_REPAIR_FLAG_GF32,
            reserved: 0,
        },
        RepairHeader {
            win_start: 310,
            win_end_exclusive: 322,
            repair_seq: 105,
            repair_coord: 0x8000,
            flags: 0x0002,
            reserved: 0,
        },
        RepairHeader {
            win_start: 310,
            win_end_exclusive: 322,
            repair_seq: 106,
            repair_coord: 0x8000,
            flags: 0,
            reserved: 1,
        },
    ];
    for (idx, bh) in bad_headers.iter().enumerate() {
        assert!(
            dec.add_repair_packet(bh, &zeros).is_err(),
            "expected bad_headers[{idx}] to be rejected: {bh:?}"
        );
    }

    let mut forged = p_new.clone();
    forged[0] ^= 0xFF;
    assert!(
        dec.add_repair_packet(&h_new, &forged).is_err(),
        "forged contradictory repair payload should be rejected"
    );

    // Non-zero repair payload on empty window MUST return InvalidArgument & preserve decoder state!
    let empty_win = RepairHeader {
        win_start: 320,
        win_end_exclusive: 320,
        repair_seq: 107,
        repair_coord: 0x8000,
        flags: 0,
        reserved: 0,
    };
    assert_eq!(
        dec.add_repair_packet(&empty_win, &ones),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(dec.pending_recovered_count(), 0);
    assert!(dec.has_source_packet(320));
    let mut check320 = vec![0u8; 23];
    assert_eq!(dec.copy_source_packet(320, &mut check320).unwrap(), 23);
    assert_eq!(check320, pkt320);

    assert_eq!(
        dec.add_repair_packet(&h_new, &[]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        dec.add_repair_packet(&h_new, &zeros[..wire - 1]),
        Err(ServalError::InvalidSize)
    );

    let t_cfg = StreamConfig::new(32, 41).with_threads(2);
    let mut senc = StreamEncoder::new(&t_cfg).unwrap();
    let mut sdec = StreamDecoder::new(&t_cfg).unwrap();
    senc.add_source_packet(0, &make_packet(1, 41)).unwrap();
    assert_eq!(
        senc.reset_with_config(&StreamConfig::new(8, 41)),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(senc.active_window_count(), 1);
    assert_eq!(senc.num_threads(), 2);
    senc.reset().unwrap();
    assert_eq!(senc.active_window_count(), 0);
    assert_eq!(senc.num_threads(), 2);

    assert_eq!(
        sdec.reset_with_config(&StreamConfig::new(32, 0)),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(sdec.num_threads(), 2);
    sdec.reset().unwrap();
    assert_eq!(sdec.num_threads(), 2);
}

#[test]
fn config_changing_reset_with_config_all_four_handles() {
    // Mode 1: reconfigure K, S, and num_threads on live handles
    let mut fenc = FountainEncoder::new(8, 17).unwrap();
    let mut fdec = FountainDecoder::new(8, 17).unwrap();
    let new_enc_cfg = FountainConfig::default()
        .with_threads(3)
        .with_single_emit_cache_rows(8);
    let new_dec_cfg = FountainConfig::default()
        .with_threads(2)
        .with_direct_cauchy_max_erasures(4);
    fenc.reset_with_config(20, 45, &new_enc_cfg).unwrap();
    fdec.reset_with_config(20, 45, &new_dec_cfg).unwrap();
    assert_eq!(fenc.source_count(), 20);
    assert_eq!(fenc.packet_bytes(), 45);
    assert_eq!(fenc.num_threads(), 3);
    assert_eq!(fdec.source_count(), 20);
    assert_eq!(fdec.packet_bytes(), 45);
    assert_eq!(fdec.num_threads(), 2);

    let srcs: Vec<Vec<u8>> = (0..20u32)
        .map(|i| make_packet(15_000 + i as u64, 45))
        .collect();
    fenc.encode_block(&srcs).unwrap();
    let reps = fenc.emit_repair_batch(0, 10).unwrap();
    for i in 0..10u32 {
        fdec.add_packet(i, &srcs[i as usize]).unwrap();
    }
    for (j, rep) in reps.iter().enumerate() {
        let pid = FountainEncoder::repair_packet_id(20, j as u32).unwrap();
        fdec.add_packet(pid, rep).unwrap();
    }
    assert_eq!(fdec.decode().unwrap(), srcs);

    // Mode 2: reconfigure window_size, packet_bytes, parity_field, chunk_schedule, num_threads
    let mut senc = StreamEncoder::new(&StreamConfig::new(16, 19)).unwrap();
    let mut sdec = StreamDecoder::new(&StreamConfig::new(16, 19)).unwrap();
    let new_scfg_enc = StreamConfig::new(64, 53)
        .with_parity_field(StreamParityField::Gf32)
        .with_chunk_schedule(StreamChunkSchedule::DyadicRamp)
        .with_key_seed(0x999)
        .with_threads(3);
    let new_scfg_dec = new_scfg_enc.with_threads(2);
    senc.reset_with_config(&new_scfg_enc).unwrap();
    sdec.reset_with_config(&new_scfg_dec).unwrap();
    assert_eq!(senc.window_size(), 64);
    assert_eq!(senc.packet_bytes(), 53);
    assert_eq!(senc.repair_wire_bytes(), 56);
    assert_eq!(senc.num_threads(), 3);
    assert_eq!(sdec.window_size(), 64);
    assert_eq!(sdec.packet_bytes(), 53);
    assert_eq!(sdec.repair_wire_bytes(), 56);
    assert_eq!(sdec.num_threads(), 2);

    let pkts: Vec<Vec<u8>> = (0..32u64).map(|q| make_packet(16_000 + q, 53)).collect();
    for seq in 0..32u64 {
        senc.add_source_packet(seq, &pkts[seq as usize]).unwrap();
        if !(10..15).contains(&seq) {
            sdec.add_source_packet(seq, &pkts[seq as usize]).unwrap();
        }
    }
    let batch = senc.emit_repair_batch(5).unwrap();
    let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
    let reps: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
    sdec.add_repair_batch(&hdrs, &reps).unwrap();
    let rec: BTreeMap<u64, Vec<u8>> = sdec
        .drain_recovered()
        .map(|r| {
            let p = r.unwrap();
            (p.seq, p.data)
        })
        .collect();
    assert_eq!(rec.len(), 5);
    for seq in 10..15u64 {
        assert_eq!(rec[&seq], pkts[seq as usize]);
    }
}

#[test]
fn asymmetric_thread_count_independence_ge_256kib() {
    let pairs = [(1u32, 4u32), (4, 1), (3, 7), (7, 3)];

    // --- Mode 1 aggregate >= 256 KiB: K = 512, S = 1409 -> 721,408 B ---
    let k = 512u32;
    let s = 1409usize;
    let mut flat_src = vec![0u8; (k as usize) * s];
    for i in 0..k {
        let p = make_packet(50_000 + i as u64, s);
        let off = (i as usize) * s;
        flat_src[off..off + s].copy_from_slice(&p);
    }

    let mut repair_indices = Vec::with_capacity(128);
    for j in 0..64u32 {
        repair_indices.push(j);
    }
    for j in 0..64u32 {
        repair_indices.push(70_000 + j);
    }

    let mut canonical_repairs: Option<Vec<Vec<u8>>> = None;
    for &(t_enc, t_dec) in &pairs {
        let mut enc =
            FountainEncoder::with_config(k, s, &FountainConfig::default().with_threads(t_enc))
                .unwrap();
        assert_eq!(enc.num_threads(), t_enc);
        enc.encode_block_flat(&flat_src).unwrap();
        let reps = enc.emit_repair_set(&repair_indices).unwrap();

        match &canonical_repairs {
            None => canonical_repairs = Some(reps.clone()),
            Some(expected) => assert_eq!(
                &reps, expected,
                "Mode 1 wire output differed for T_enc={t_enc}"
            ),
        }

        let mut dec =
            FountainDecoder::with_config(k, s, &FountainConfig::default().with_threads(t_dec))
                .unwrap();
        assert_eq!(dec.num_threads(), t_dec);
        for i in 0..k {
            if (i % 4) != 0 {
                let off = (i as usize) * s;
                dec.add_packet(i, &flat_src[off..off + s]).unwrap();
            }
        }
        for (&r_idx, rep) in repair_indices.iter().zip(reps.iter()) {
            let pid = FountainEncoder::repair_packet_id(k, r_idx).unwrap();
            dec.add_packet(pid, rep).unwrap();
        }
        assert!(dec.can_decode());
        let mut recovered_flat = vec![0u8; (k as usize) * s];
        dec.decode_flat_into(&mut recovered_flat).unwrap();
        assert_eq!(
            recovered_flat, flat_src,
            "Mode 1 mismatch for T_enc={t_enc} -> T_dec={t_dec}"
        );
    }

    // --- Mode 2 aggregate >= 256 KiB: W = 256, S = 4096 -> 1,048,576 B ---
    let w = 256u32;
    let s2 = 4096usize;
    let total_pkts = 320u64;
    let pkts: Vec<Vec<u8>> = (0..total_pkts)
        .map(|seq| make_packet(80_000 + seq, s2))
        .collect();

    let mut canonical_stream_repairs: Option<Vec<(RepairHeader, Vec<u8>)>> = None;
    for &(t_enc, t_dec) in &pairs {
        let enc_cfg = StreamConfig::new(w, s2)
            .with_key_seed(0xC0DE)
            .with_threads(t_enc);
        let dec_cfg = StreamConfig::new(w, s2)
            .with_key_seed(0xC0DE)
            .with_threads(t_dec);

        let mut enc = StreamEncoder::new(&enc_cfg).unwrap();
        let mut dec = StreamDecoder::new(&dec_cfg).unwrap();
        assert_eq!(enc.num_threads(), t_enc);
        assert_eq!(dec.num_threads(), t_dec);

        for seq in 0..total_pkts {
            enc.add_source_packet(seq, &pkts[seq as usize]).unwrap();
            if !(140..172).contains(&seq) {
                dec.add_source_packet(seq, &pkts[seq as usize]).unwrap();
            }
        }

        let batch = enc.emit_repair_batch(32).unwrap();
        match &canonical_stream_repairs {
            None => canonical_stream_repairs = Some(batch.clone()),
            Some(expected) => assert_eq!(
                &batch, expected,
                "Mode 2 wire output differed for T_enc={t_enc}"
            ),
        }

        let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
        let payloads: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
        dec.add_repair_batch(&hdrs, &payloads).unwrap();

        let mut recovered = BTreeMap::new();
        for item in dec.drain_recovered() {
            let pkt = item.unwrap();
            recovered.insert(pkt.seq, pkt.data);
        }
        assert_eq!(
            recovered.len(),
            32,
            "Mode 2 incomplete recovery for T_enc={t_enc} -> T_dec={t_dec}"
        );
        for seq in 140..172u64 {
            assert_eq!(
                recovered[&seq], pkts[seq as usize],
                "Mode 2 mismatch at seq={seq} for T_enc={t_enc} -> T_dec={t_dec}"
            );
        }
    }

    // --- Single-packet S = 262,145 (> 256 KiB, odd padding!) across asymmetric T_enc != T_dec ---
    let big_s = 262_145usize;
    let big_pairs = [(2u32, 1u32), (1, 3)];

    let big_m1_srcs: Vec<Vec<u8>> = (0..4u32)
        .map(|i| make_packet(200_000 + i as u64, big_s))
        .collect();
    let mut big_m1_canon: Option<Vec<Vec<u8>>> = None;
    for &(t_enc, t_dec) in &big_pairs {
        let mut enc =
            FountainEncoder::with_config(4, big_s, &FountainConfig::default().with_threads(t_enc))
                .unwrap();
        enc.encode_block(&big_m1_srcs).unwrap();
        // Cross-tier: Tier-1 (262,145 B) + Tier-2 (262,148 B)
        let reps = enc.emit_repair_set(&[0, 260]).unwrap();
        assert_eq!(reps[0].len(), big_s);
        assert_eq!(reps[1].len(), FountainEncoder::max_repair_wire_bytes(big_s));
        match &big_m1_canon {
            None => big_m1_canon = Some(reps.clone()),
            Some(exp) => assert_eq!(&reps, exp),
        }
        let mut dec =
            FountainDecoder::with_config(4, big_s, &FountainConfig::default().with_threads(t_dec))
                .unwrap();
        dec.add_packet(0, &big_m1_srcs[0]).unwrap();
        dec.add_packet(2, &big_m1_srcs[2]).unwrap();
        dec.add_packet(FountainEncoder::repair_packet_id(4, 0).unwrap(), &reps[0])
            .unwrap();
        dec.add_packet(FountainEncoder::repair_packet_id(4, 260).unwrap(), &reps[1])
            .unwrap();
        assert_eq!(dec.decode().unwrap(), big_m1_srcs);
    }

    let big_m2_pkts: Vec<Vec<u8>> = (0..16u64)
        .map(|q| make_packet(300_000 + q, big_s))
        .collect();
    let mut big_m2_canon: Option<Vec<(RepairHeader, Vec<u8>)>> = None;
    for &(t_enc, t_dec) in &big_pairs {
        let enc_cfg = StreamConfig::new(16, big_s)
            .with_key_seed(0x55AA)
            .with_threads(t_enc);
        let dec_cfg = enc_cfg.with_threads(t_dec);
        let mut enc = StreamEncoder::new(&enc_cfg).unwrap();
        let mut dec = StreamDecoder::new(&dec_cfg).unwrap();
        for seq in 0..16u64 {
            enc.add_source_packet(seq, &big_m2_pkts[seq as usize])
                .unwrap();
            if seq != 5 && seq != 6 {
                dec.add_source_packet(seq, &big_m2_pkts[seq as usize])
                    .unwrap();
            }
        }
        let batch = enc.emit_repair_batch(2).unwrap();
        assert_eq!(batch[0].1.len(), big_s + 1); // GF16 align_up(262145, 2) = 262146
        match &big_m2_canon {
            None => big_m2_canon = Some(batch.clone()),
            Some(exp) => assert_eq!(&batch, exp),
        }
        let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
        let reps: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
        dec.add_repair_batch(&hdrs, &reps).unwrap();
        let rec: BTreeMap<u64, Vec<u8>> = dec
            .drain_recovered()
            .map(|r| {
                let p = r.unwrap();
                (p.seq, p.data)
            })
            .collect();
        assert_eq!(rec.len(), 2);
        assert_eq!(rec[&5], big_m2_pkts[5]);
        assert_eq!(rec[&6], big_m2_pkts[6]);
    }
}

#[test]
fn large_batch_gt_64_heap_paths_and_strided_apis() {
    let k = 80u32;
    let s = 37usize;
    let in_stride = 48usize;
    let out_stride = 64usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(90_000 + i as u64, s)).collect();

    let mut strided_src = vec![0xAAu8; (k as usize) * in_stride];
    for i in 0..k {
        let off = (i as usize) * in_stride;
        strided_src[off..off + s].copy_from_slice(&srcs[i as usize]);
    }

    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block_strided(&strided_src, in_stride).unwrap();

    let wire_max = FountainEncoder::max_repair_wire_bytes(s);
    let mut batch_storage: Vec<Vec<u8>> = (0..70).map(|_| vec![0u8; wire_max]).collect();
    let mut batch_written = vec![0usize; 70];
    {
        let mut slices: Vec<&mut [u8]> =
            batch_storage.iter_mut().map(|v| v.as_mut_slice()).collect();
        enc.emit_repair_batch_into(100, &mut slices, &mut batch_written)
            .unwrap();
    }
    assert_eq!(batch_written[0], 37);
    assert_eq!(batch_written[27], 37);
    assert_eq!(batch_written[28], 40);
    assert_eq!(batch_written[69], 40);

    let set_indices: Vec<u32> = (0..70u32).map(|i| 100 + (69 - i)).collect();
    let mut set_storage: Vec<Vec<u8>> = (0..70).map(|_| vec![0u8; wire_max]).collect();
    let mut set_written = vec![0usize; 70];
    {
        let mut slices: Vec<&mut [u8]> = set_storage.iter_mut().map(|v| v.as_mut_slice()).collect();
        enc.emit_repair_set_into(&set_indices, &mut slices, &mut set_written)
            .unwrap();
    }
    for i in 0..70 {
        assert_eq!(set_written[i], batch_written[69 - i]);
        assert_eq!(
            &set_storage[i][..set_written[i]],
            &batch_storage[69 - i][..batch_written[69 - i]]
        );
    }

    let mut dec = FountainDecoder::new(k, s).unwrap();
    let mut all_ids = Vec::with_capacity(k as usize);
    let mut all_pkts = Vec::with_capacity(k as usize);
    for i in 0..10u32 {
        dec.add_packet(i, &srcs[i as usize]).unwrap();
        all_ids.push(i);
        all_pkts.push(srcs[i as usize].clone());
    }
    for j in 0..70u32 {
        let pid = FountainEncoder::repair_packet_id(k, 100 + j).unwrap();
        let pkt = batch_storage[j as usize][..batch_written[j as usize]].to_vec();
        dec.add_packet(pid, &pkt).unwrap();
        all_ids.push(pid);
        all_pkts.push(pkt);
    }
    assert!(dec.can_decode());

    let mut out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
    {
        let mut out_slices: Vec<&mut [u8]> =
            out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
        dec.decode_into(&mut out_slices).unwrap();
    }
    assert_eq!(out_vecs, srcs);

    // Also cover > 64 heap branch of decode_block_into (k = 80)
    let mut out_vecs2: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
    {
        let mut out_slices: Vec<&mut [u8]> =
            out_vecs2.iter_mut().map(|v| v.as_mut_slice()).collect();
        dec.decode_block_into(&all_ids, &all_pkts, &mut out_slices)
            .unwrap();
    }
    assert_eq!(out_vecs2, srcs);

    let mut out_strided = vec![0x55u8; (k as usize) * out_stride];
    dec.decode_strided_into(&mut out_strided, out_stride)
        .unwrap();
    for i in 0..k {
        let off = (i as usize) * out_stride;
        assert_eq!(&out_strided[off..off + s], srcs[i as usize].as_slice());
    }

    let scfg = StreamConfig::new(256, 29).with_key_seed(0x777);
    let mut senc = StreamEncoder::new(&scfg).unwrap();
    let mut sdec1 = StreamDecoder::new(&scfg).unwrap();
    let mut sdec2 = StreamDecoder::new(&scfg).unwrap();
    let spkts: Vec<Vec<u8>> = (0..160u64).map(|q| make_packet(120_000 + q, 29)).collect();
    for seq in 0..160u64 {
        senc.add_source_packet(seq, &spkts[seq as usize]).unwrap();
        if !(30..100).contains(&seq) {
            sdec1.add_source_packet(seq, &spkts[seq as usize]).unwrap();
            sdec2.add_source_packet(seq, &spkts[seq as usize]).unwrap();
        }
    }

    let swire = senc.repair_wire_bytes();
    let mut srep_vecs: Vec<Vec<u8>> = (0..70).map(|_| vec![0u8; swire]).collect();
    let mut shdrs = vec![RepairHeader::default(); 70];
    {
        let mut out_slices: Vec<&mut [u8]> =
            srep_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
        senc.emit_repair_batch_into(&mut out_slices, &mut shdrs)
            .unwrap();
    }
    sdec1.add_repair_batch(&shdrs, &srep_vecs).unwrap();
    let rec1: BTreeMap<u64, Vec<u8>> = sdec1
        .drain_recovered()
        .map(|r| {
            let p = r.unwrap();
            (p.seq, p.data)
        })
        .collect();
    assert_eq!(rec1.len(), 70);
    for seq in 30..100u64 {
        assert_eq!(rec1[&seq], spkts[seq as usize]);
    }

    let sstride = swire + 16;
    let mut srep_flat = vec![0u8; 70 * sstride];
    let mut shdrs2 = vec![RepairHeader::default(); 70];
    senc.emit_repair_batch_flat_into(70, &mut srep_flat, sstride, &mut shdrs2)
        .unwrap();
    sdec2
        .add_repair_batch_flat(&shdrs2, &srep_flat, sstride)
        .unwrap();
    let rec2: BTreeMap<u64, Vec<u8>> = sdec2
        .drain_recovered()
        .map(|r| {
            let p = r.unwrap();
            (p.seq, p.data)
        })
        .collect();
    assert_eq!(rec2.len(), 70);
    for seq in 30..100u64 {
        assert_eq!(rec2[&seq], spkts[seq as usize]);
    }
}

#[test]
fn native_status_precedence_parity_round3() {
    // A-P1-1: full/overfilled one-shot blocks use native ingestion semantics.
    let k = 3u32;
    let s = 5usize;
    let srcs: Vec<Vec<u8>> = (0..k)
        .map(|i| make_packet(77_000 + u64::from(i), s))
        .collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();
    let rep0 = enc.emit_repair_batch(0, 1).unwrap().remove(0);
    let rep_id = FountainEncoder::repair_packet_id(k, 0).unwrap();
    let mut dec =
        FountainDecoder::with_config(k, s, &FountainConfig::default().with_threads(2)).unwrap();

    // Full-count block with a duplicate -> DuplicatePacket (native), clean state.
    let dup = [srcs[0].clone(), srcs[0].clone(), srcs[1].clone()];
    assert_eq!(
        dec.decode_block(&[0u32, 0, 1], &dup),
        Err(ServalError::DuplicatePacket)
    );
    assert!(!dec.can_decode());
    assert_eq!(dec.received_count(), 0);
    {
        let mut rows: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
        let mut outs: Vec<&mut [u8]> = rows.iter_mut().map(|v| v.as_mut_slice()).collect();
        assert_eq!(
            dec.decode_block_into(&[0u32, 0, 1], &dup, &mut outs),
            Err(ServalError::DuplicatePacket)
        );
    }
    assert_eq!(dec.received_count(), 0);

    // Valid surplus repeats after K distinct packets are accepted natively ([0,1,2,3,3]).
    let surplus_ids = [0u32, 1, 2, rep_id, rep_id];
    let surplus = [
        srcs[0].clone(),
        srcs[1].clone(),
        srcs[2].clone(),
        rep0.clone(),
        rep0.clone(),
    ];
    assert_eq!(dec.decode_block(&surplus_ids, &surplus).unwrap(), srcs);
    {
        let mut rows: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
        {
            let mut outs: Vec<&mut [u8]> = rows.iter_mut().map(|v| v.as_mut_slice()).collect();
            dec.decode_block_into(&surplus_ids, &surplus, &mut outs)
                .unwrap();
        }
        assert_eq!(rows, srcs);
    }

    // A-P1-2: add_packet ID bounds precede length checks, also for empty slices.
    let mut inc = FountainDecoder::new(k, s).unwrap();
    assert_eq!(
        inc.add_packet(u32::MAX, &[]),
        Err(ServalError::CapacityExceeded)
    );
    assert_eq!(inc.add_packet(0, &[]), Err(ServalError::InvalidSize));
    assert_eq!(inc.received_count(), 0);

    // A-P2-6: K = 65 heap-branch empty scatter input -> InvalidSize + clean state.
    let k65 = 65u32;
    let mut d65 = FountainDecoder::new(k65, s).unwrap();
    {
        let mut rows: Vec<Vec<u8>> = (0..k65).map(|_| vec![0u8; s]).collect();
        let mut outs: Vec<&mut [u8]> = rows.iter_mut().map(|v| v.as_mut_slice()).collect();
        let empties: Vec<Vec<u8>> = vec![Vec::new()];
        assert_eq!(
            d65.decode_block_into(&[0u32], &empties, &mut outs),
            Err(ServalError::InvalidSize)
        );
    }
    assert!(!d65.can_decode());
    assert_eq!(d65.received_count(), 0);

    // A-P2-6: non-empty IDs + empty `packets_flat` + canonical lengths (None) -> InvalidSize.
    let mut flat_out = vec![0u8; (k as usize) * s];
    assert_eq!(
        dec.decode_block_flat_into(&[0u32, 1, 2], &[], 0, None, &mut flat_out, 0),
        Err(ServalError::InvalidSize)
    );
    assert!(!dec.can_decode());

    // A-P1-3: Stream owned emits on an empty window -> NeedMorePackets, no state consumed.
    let cfg = StreamConfig::new(32, 19);
    let mut senc = StreamEncoder::new(&cfg).unwrap();
    assert_eq!(senc.emit_repair().err(), Some(ServalError::NeedMorePackets));
    assert_eq!(
        senc.emit_repair_batch(3).err(),
        Some(ServalError::NeedMorePackets)
    );
    assert_eq!(senc.next_repair_seq(), 0);

    // A-P2-6: Stream single-projection at batch count 1.
    let mut sdec = StreamDecoder::new(&cfg).unwrap();
    let spkts: Vec<Vec<u8>> = (0..8u64).map(|q| make_packet(88_000 + q, 19)).collect();
    for (seq, p) in spkts.iter().enumerate() {
        senc.add_source_packet(seq as u64, p).unwrap();
        if seq != 3 {
            sdec.add_source_packet(seq as u64, p).unwrap();
        }
    }
    let batch = senc.emit_repair_batch(1).unwrap();
    let hdrs: Vec<RepairHeader> = batch.iter().map(|(h, _)| *h).collect();
    let probes: Vec<SingleProjectionProbe> = batch
        .into_iter()
        .map(|(_, p)| SingleProjectionProbe::new(p))
        .collect();
    sdec.add_repair_batch(&hdrs, &probes).unwrap();
    assert_eq!(probes[0].calls.get(), 1);
    let rec: Vec<_> = sdec.drain_recovered().map(|r| r.unwrap()).collect();
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].seq, 3);
    assert_eq!(rec[0].data, spkts[3]);
}
