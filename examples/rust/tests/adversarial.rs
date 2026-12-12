// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::{Arc, Barrier};
use std::thread;

use serval::{
    abi_version, active_isa, active_isa_name, check_abi, has_forced_isa, host_max_isa,
    host_max_isa_name, isa_supported, stream_repair_wire_bytes, version, FountainCachePolicy,
    FountainConfig, FountainDecodePlan, FountainDecodeRegime, FountainDecoder, FountainEncoder,
    FountainPacketHeader, FountainRandomRepairIndex, IsaLevel, RandomRepairIndexMode, RepairHeader,
    ServalError, SharedFountainEncoder, StreamChunkSchedule, StreamCompactFrame, StreamConfig,
    StreamDecoder, StreamEncoder, StreamFrame, StreamParityField, StreamRelativeFrame,
    StreamShortFrame, ThreadPool, Tier, EXPECTED_C_ABI_VERSION, FOUNTAIN_MAX_K, MAX_THREADS,
    STREAM_FRAME_COMPACT_MAX_BYTES, STREAM_FRAME_COMPACT_MIN_BYTES,
    STREAM_FRAME_RELATIVE_FULL_GF16_BYTES, STREAM_FRAME_RELATIVE_FULL_GF32_BYTES,
    STREAM_FRAME_RELATIVE_MAX_SPAN, STREAM_FRAME_RELATIVE_SOURCE_BYTES,
    STREAM_FRAME_RELATIVE_TINY_GF16_BYTES, STREAM_FRAME_SHORT_MAX_BYTES,
    STREAM_FRAME_SHORT_MIN_BYTES, STREAM_FRAME_SHORT_MIN_REPAIR_BYTES,
    STREAM_HEADER_RELATIVE_GF16_BYTES, STREAM_HEADER_RELATIVE_GF32_BYTES,
    STREAM_HEADER_RELATIVE_MAX_SPAN, STREAM_MAX_WINDOW, STREAM_MIN_WINDOW, STREAM_REPAIR_FLAG_GF32,
};

// ----------------------------------------------------------------------------
// Compile-time Send / Sync / !Sync verification (stable Rust 1.75)
// ----------------------------------------------------------------------------

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}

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
    // All 4 mutable Serval handles MUST NOT implement Sync
    assert!(!SyncProbe::<FountainEncoder>::IS_SYNC);
    assert!(!SyncProbe::<FountainDecoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamEncoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamDecoder>::IS_SYNC);
    // Truly thread-safe pool, finalized const-emit, random-repair index, and decode-plan handles MUST implement Sync
    assert!(SyncProbe::<ThreadPool>::IS_SYNC);
    assert!(SyncProbe::<SharedFountainEncoder>::IS_SYNC);
    assert!(SyncProbe::<FountainRandomRepairIndex<'_>>::IS_SYNC);
    assert!(SyncProbe::<FountainDecodePlan>::IS_SYNC);
};

#[test]
fn compile_time_send_and_not_sync() {
    let () = CHECK_SYNC_TRAITS;
    assert!(SyncProbe::<u32>::IS_SYNC);
    assert!(!SyncProbe::<FountainEncoder>::IS_SYNC);
    assert!(!SyncProbe::<FountainDecoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamEncoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamDecoder>::IS_SYNC);
    assert!(SyncProbe::<ThreadPool>::IS_SYNC);
    assert!(SyncProbe::<SharedFountainEncoder>::IS_SYNC);
    assert!(SyncProbe::<FountainRandomRepairIndex<'_>>::IS_SYNC);
    assert!(SyncProbe::<FountainDecodePlan>::IS_SYNC);
    assert_send::<FountainEncoder>();
    assert_send::<FountainDecoder>();
    assert_send::<StreamEncoder>();
    assert_send::<StreamDecoder>();
    assert_send::<ThreadPool>();
    assert_sync::<ThreadPool>();
    assert_send::<SharedFountainEncoder>();
    assert_sync::<SharedFountainEncoder>();
    assert_send::<FountainRandomRepairIndex<'_>>();
    assert_sync::<FountainRandomRepairIndex<'_>>();
    assert_send::<FountainDecodePlan>();
    assert_sync::<FountainDecodePlan>();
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
        // Opt into strict wire-consistency verification so the second contradictory repair
        // (after the first recovers seq 0) deterministically fails mid-batch with InvalidArgument.
        pdec.set_verify_wire_consistency(true).unwrap();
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
        assert_eq!(
            err,
            Err(ServalError::InvalidArgument),
            "second contradictory repair in batch must return InvalidArgument"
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
    // Default trust-transport policy drops redundant repairs over an already-known window;
    // enabling strict wire-consistency verification rejects forged contradictory payloads.
    assert!(!dec.verify_wire_consistency());
    dec.add_repair_packet(&h_new, &forged).unwrap();
    dec.set_verify_wire_consistency(true).unwrap();
    assert_eq!(
        dec.add_repair_packet(&h_new, &forged),
        Err(ServalError::InvalidArgument),
        "forged contradictory repair payload should be rejected under strict verification"
    );
    dec.set_verify_wire_consistency(false).unwrap();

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

#[test]
fn shared_thread_pool_lifecycle_drop_order_and_concurrent_sharing() {
    // Pool creation bounds & zero/one normalization
    assert_eq!(ThreadPool::new(0).unwrap().num_threads(), 1);
    assert_eq!(ThreadPool::new(1).unwrap().num_threads(), 1);
    let pool = ThreadPool::new(4).unwrap();
    assert_eq!(pool.num_threads(), 4);
    assert!(format!("{pool:?}").contains("num_threads: 4"));
    assert_eq!(
        ThreadPool::new(MAX_THREADS + 1).err(),
        Some(ServalError::InvalidArgument)
    );

    // Invalid cfg.num_threads (> MAX_THREADS) is still rejected even when pool is supplied.
    let bad_fcfg = FountainConfig::default().with_threads(MAX_THREADS + 1);
    assert_eq!(
        FountainEncoder::with_pool(16, 64, &bad_fcfg, FountainCachePolicy::Full, &pool).err(),
        Some(ServalError::InvalidArgument)
    );
    assert_eq!(
        FountainDecoder::with_pool(16, 64, &bad_fcfg, &pool).err(),
        Some(ServalError::InvalidArgument)
    );
    let bad_scfg = StreamConfig::new(32, 64).with_threads(MAX_THREADS + 1);
    assert_eq!(
        StreamEncoder::with_pool(&bad_scfg, &pool).err(),
        Some(ServalError::InvalidArgument)
    );
    assert_eq!(
        StreamDecoder::with_pool(&bad_scfg, &pool).err(),
        Some(ServalError::InvalidArgument)
    );

    // Attach all 4 handle types to `pool` with cfg.num_threads = 1; pool's 4 threads override.
    let fcfg = FountainConfig::default().with_threads(1);
    let scfg = StreamConfig::new(64, 97).with_threads(1);
    let mut fenc =
        FountainEncoder::with_pool(32, 97, &fcfg, FountainCachePolicy::NoDfs, &pool).unwrap();
    let mut fdec = FountainDecoder::with_pool(32, 97, &fcfg, &pool).unwrap();
    let mut senc = StreamEncoder::with_pool(&scfg, &pool).unwrap();
    let mut sdec = StreamDecoder::with_pool(&scfg, &pool).unwrap();
    assert_eq!(fenc.num_threads(), 4);
    assert_eq!(fdec.num_threads(), 4);
    assert_eq!(senc.num_threads(), 4);
    assert_eq!(sdec.num_threads(), 4);
    assert_eq!(fenc.cache_policy().unwrap(), FountainCachePolicy::NoDfs);

    // Drop caller's `pool` handle while all 4 attached codec handles remain live!
    drop(pool);

    // Attached handles retain intrusive atomic references and keep num_threads == 4 across resets.
    let srcs: Vec<Vec<u8>> = (0..32u32)
        .map(|i| make_packet(10_000 + u64::from(i), 97))
        .collect();
    fenc.encode_block(&srcs).unwrap();
    let reps = fenc.emit_repair_batch(0, 32).unwrap();
    let ids: Vec<u32> = (0..32u32)
        .map(|j| FountainEncoder::repair_packet_id(32, j).unwrap())
        .collect();
    assert_eq!(fdec.decode_block(&ids, &reps).unwrap(), srcs);

    fenc.reset_with_policy(16, 97, None, FountainCachePolicy::Minimal)
        .unwrap();
    assert_eq!(fenc.num_threads(), 4);
    assert_eq!(fenc.cache_policy().unwrap(), FountainCachePolicy::Minimal);
    fdec.reset(16, 97).unwrap();
    assert_eq!(fdec.num_threads(), 4);

    let spkts: Vec<Vec<u8>> = (0..40u64).map(|q| make_packet(11_000 + q, 97)).collect();
    for (seq, p) in spkts.iter().enumerate() {
        senc.add_source_packet(seq as u64, p).unwrap();
        if !(10..20).contains(&seq) {
            sdec.add_source_packet(seq as u64, p).unwrap();
        }
    }
    let sbatch = senc.emit_repair_batch(14).unwrap();
    let shdrs: Vec<RepairHeader> = sbatch.iter().map(|(h, _)| *h).collect();
    let sbytes: Vec<&[u8]> = sbatch.iter().map(|(_, d)| d.as_slice()).collect();
    sdec.add_repair_batch(&shdrs, &sbytes).unwrap();
    let srec: Vec<_> = sdec.drain_recovered().map(|r| r.unwrap()).collect();
    assert_eq!(srec.len(), 10);
    for pkt in &srec {
        assert_eq!(pkt.data, spkts[pkt.seq as usize]);
    }
    senc.reset().unwrap();
    sdec.reset().unwrap();
    assert_eq!(senc.num_threads(), 4);
    assert_eq!(sdec.num_threads(), 4);

    // Concurrent sharing of one Arc<ThreadPool> across 4 OS threads (Mode 1 + Mode 2 + stateless)
    let shared_pool = Arc::new(ThreadPool::new(4).unwrap());
    let mut joins = Vec::new();
    for tid in 0..4u64 {
        let p = Arc::clone(&shared_pool);
        joins.push(thread::spawn(move || {
            let k = 24u32;
            let s = 128usize;
            let data: Vec<Vec<u8>> = (0..k)
                .map(|i| make_packet(20_000 + tid * 1000 + u64::from(i), s))
                .collect();
            let mut enc = FountainEncoder::with_pool(
                k,
                s,
                &FountainConfig::default(),
                FountainCachePolicy::Full,
                &p,
            )
            .unwrap();
            enc.encode_block(&data).unwrap();
            let sh = enc.into_shared().unwrap();
            let repairs = sh.emit_repair_batch_const(0, k, Some(&p), None).unwrap();
            let ids: Vec<u32> = (0..k)
                .map(|j| FountainEncoder::repair_packet_id(k, j).unwrap())
                .collect();
            let (decoded, stats) = FountainDecoder::decode_block_stateless(
                k,
                s,
                &FountainConfig::default(),
                &ids,
                &repairs,
                Some(&p),
                None,
            )
            .unwrap();
            assert_eq!(decoded, data);
            assert_eq!(stats.lost_source_count, k);

            // Also run independent Mode 2 StreamEncoder + StreamDecoder concurrently on the same shared pool!
            let sc = StreamConfig::new(64, 64).with_key_seed(tid as u32 + 1);
            let mut se = StreamEncoder::with_pool(&sc, &p).unwrap();
            let mut sd = StreamDecoder::with_pool(&sc, &p).unwrap();
            let sp: Vec<Vec<u8>> = (0..24u64)
                .map(|q| make_packet(25_000 + tid * 1000 + q, 64))
                .collect();
            for (seq, pkt) in sp.iter().enumerate() {
                se.add_source_packet(seq as u64, pkt).unwrap();
                if !(6..12).contains(&seq) {
                    sd.add_source_packet(seq as u64, pkt).unwrap();
                }
            }
            let sb = se.emit_repair_batch(8).unwrap();
            for (h, r) in &sb {
                sd.add_repair_packet(h, r).unwrap();
            }
            let rec: Vec<_> = sd.drain_recovered().map(|r| r.unwrap()).collect();
            assert_eq!(rec.len(), 6);
            for pkt in &rec {
                assert_eq!(pkt.data, sp[pkt.seq as usize]);
            }
        }));
    }
    for j in joins {
        j.join().unwrap();
    }
}

#[test]
fn mode1_cache_policies_sizing_reset_and_parity() {
    assert_eq!(FountainCachePolicy::default(), FountainCachePolicy::Full);
    assert_eq!(FountainCachePolicy::Full.to_string(), "Full");
    assert_eq!(FountainCachePolicy::NoDfs.to_string(), "NoDfs");
    assert_eq!(FountainCachePolicy::Minimal.to_string(), "Minimal");

    let cfg = FountainConfig::default();
    let k = 256u32;
    let s = 1408usize;
    let ws_full =
        FountainEncoder::workspace_bytes_with_policy(k, s, &cfg, FountainCachePolicy::Full)
            .unwrap();
    let ws_nodfs =
        FountainEncoder::workspace_bytes_with_policy(k, s, &cfg, FountainCachePolicy::NoDfs)
            .unwrap();
    let ws_min =
        FountainEncoder::workspace_bytes_with_policy(k, s, &cfg, FountainCachePolicy::Minimal)
            .unwrap();
    assert!(
        ws_full > ws_nodfs && ws_nodfs > ws_min && ws_min > 0,
        "expected Full ({ws_full}) > NoDfs ({ws_nodfs}) > Minimal ({ws_min}) > 0"
    );
    for &pol in &[
        FountainCachePolicy::Full,
        FountainCachePolicy::NoDfs,
        FountainCachePolicy::Minimal,
    ] {
        assert!(FountainEncoder::emit_scratch_bytes_with_policy(k, s, 0, pol).unwrap() > 0);
        assert!(FountainEncoder::emit_scratch_bytes_with_policy(k, s, 4, pol).unwrap() > 0);
        assert_eq!(
            FountainEncoder::workspace_bytes_with_policy(0, s, &cfg, pol).unwrap(),
            0
        );
        assert_eq!(
            FountainEncoder::emit_scratch_bytes_with_policy(k, 0, 1, pol).unwrap(),
            0
        );
    }

    // Bit-exact wire parity across Full, NoDfs, and Minimal across Tier 1, Tier 2, and Tier 3
    let ks = 12u32;
    let ss = 45usize;
    let srcs: Vec<Vec<u8>> = (0..ks)
        .map(|i| make_packet(30_000 + u64::from(i), ss))
        .collect();
    let set_indices = [0u32, 7, 239, 240, 500, 65_520, 70_000, 1_000_000];

    let mut enc_full =
        FountainEncoder::with_policy(ks, ss, &cfg, FountainCachePolicy::Full).unwrap();
    let mut enc_nodfs =
        FountainEncoder::with_policy(ks, ss, &cfg, FountainCachePolicy::NoDfs).unwrap();
    let mut enc_min =
        FountainEncoder::with_policy(ks, ss, &cfg, FountainCachePolicy::Minimal).unwrap();
    assert_eq!(enc_full.cache_policy().unwrap(), FountainCachePolicy::Full);
    assert_eq!(
        enc_nodfs.cache_policy().unwrap(),
        FountainCachePolicy::NoDfs
    );
    assert_eq!(
        enc_min.cache_policy().unwrap(),
        FountainCachePolicy::Minimal
    );
    assert!(format!("{enc_nodfs:?}").contains("NoDfs"));

    enc_full.encode_block(&srcs).unwrap();
    enc_nodfs.encode_block(&srcs).unwrap();
    enc_min.encode_block(&srcs).unwrap();

    for &r in &set_indices {
        let p_full = enc_full.emit_repair(r).unwrap();
        assert_eq!(enc_nodfs.emit_repair(r).unwrap(), p_full);
        assert_eq!(enc_min.emit_repair(r).unwrap(), p_full);
    }
    let b_full = enc_full.emit_repair_batch(0, 20).unwrap();
    assert_eq!(enc_nodfs.emit_repair_batch(0, 20).unwrap(), b_full);
    assert_eq!(enc_min.emit_repair_batch(0, 20).unwrap(), b_full);

    let s_full = enc_full.emit_repair_set(&set_indices).unwrap();
    assert_eq!(enc_nodfs.emit_repair_set(&set_indices).unwrap(), s_full);
    assert_eq!(enc_min.emit_repair_set(&set_indices).unwrap(), s_full);

    // Transactional reset_with_policy: invalid reset leaves prior policy & state intact
    assert_eq!(
        enc_nodfs.reset_with_policy(0, ss, None, FountainCachePolicy::Minimal),
        Err(ServalError::InvalidArgument)
    );
    assert!(enc_nodfs.finalized());
    assert_eq!(
        enc_nodfs.cache_policy().unwrap(),
        FountainCachePolicy::NoDfs
    );
    assert_eq!(enc_nodfs.emit_repair(0).unwrap(), b_full[0]);

    // Valid policy transitions preserve or update config as requested
    enc_nodfs
        .reset_with_policy(ks, ss, None, FountainCachePolicy::Minimal)
        .unwrap();
    assert_eq!(
        enc_nodfs.cache_policy().unwrap(),
        FountainCachePolicy::Minimal
    );
    assert!(!enc_nodfs.finalized());
    let cfg2 = FountainConfig::default().with_threads(2);
    enc_nodfs
        .reset_with_policy(ks, ss, Some(&cfg2), FountainCachePolicy::Full)
        .unwrap();
    assert_eq!(enc_nodfs.cache_policy().unwrap(), FountainCachePolicy::Full);
    assert_eq!(enc_nodfs.num_threads(), 2);
}

#[test]
fn shared_fountain_encoder_concurrent_const_emit_and_nodfs_resume() {
    let k = 65u32; // > 64 exercises both stack and >64 scatter/flat paths
    let s = 53usize;
    let wire_max = FountainEncoder::max_repair_wire_bytes(s);
    let srcs: Vec<Vec<u8>> = (0..k)
        .map(|i| make_packet(40_000 + u64::from(i), s))
        .collect();
    let cfg = FountainConfig::default();

    // Unfinalized encoder rejects into_shared() and const emits without mutation.
    let unfin = FountainEncoder::with_policy(k, s, &cfg, FountainCachePolicy::NoDfs).unwrap();
    let mut tmp = vec![0u8; wire_max];
    assert_eq!(
        unfin.emit_repair_const_into(0, &mut tmp, None),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        unfin.emit_repair_const(0, None),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        unfin.emit_repair_batch_const(0, 0, None, None),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        unfin.emit_repair_set_const(&[], None, None),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        unfin.into_shared().err(),
        Some(ServalError::InvalidArgument)
    );

    // Reference encoder for bit-exact comparison
    let mut enc_ref = FountainEncoder::with_policy(k, s, &cfg, FountainCachePolicy::Full).unwrap();
    enc_ref.encode_block(&srcs).unwrap();

    // 1. Warm mutable Tier 2 traversal on NoDfs encoder (a63-6 §C.8 protocol)
    let mut enc = FountainEncoder::with_policy(k, s, &cfg, FountainCachePolicy::NoDfs).unwrap();
    enc.encode_block(&srcs).unwrap();
    let pre_tier2 = enc.emit_repair_batch(200, 12).unwrap();
    assert_eq!(pre_tier2, enc_ref.emit_repair_batch(200, 12).unwrap());
    let emitted_before = enc.emitted_repairs();
    let tier_before = enc.active_tier();
    assert_eq!(emitted_before, 12);
    assert_eq!(tier_before, Some(Tier::Tier16));

    // Verify zero-count const calls succeed even with empty external scratch, while non-zero
    // work with undersized external scratch returns WorkspaceTooSmall.
    assert_eq!(
        enc.emit_repair_const_into(0, &mut tmp, Some(&mut [])),
        Err(ServalError::WorkspaceTooSmall)
    );
    let mut tiny = [0u8; 16];
    assert_eq!(
        enc.emit_repair_const(0, Some(&mut tiny)),
        Err(ServalError::WorkspaceTooSmall)
    );
    assert_eq!(
        enc.emit_repair_batch_const(0, 0, None, Some(&mut []))
            .unwrap(),
        Vec::<Vec<u8>>::new()
    );
    assert_eq!(
        enc.emit_repair_set_const(&[], None, Some(&mut [])).unwrap(),
        Vec::<Vec<u8>>::new()
    );
    assert_eq!(enc.emitted_repairs(), emitted_before);
    assert_eq!(enc.active_tier(), tier_before);

    // Precompute reference outputs for mixed Tier 1 / Tier 2 / Tier 3 requests
    let batch_start = 120u32; // crosses Tier 1 -> Tier 2 boundary (T=128)
    let batch_count = 68u32; // > 64 rows
    let ref_batch = enc_ref.emit_repair_batch(batch_start, batch_count).unwrap();
    let set_ids: Vec<u32> = (0..68u32)
        .map(|i| match i % 3 {
            0 => i,
            1 => 300 + i * 17,
            _ => 70_000 + i * 257,
        })
        .collect();
    let ref_set = enc_ref.emit_repair_set(&set_ids).unwrap();
    let ref_single_t3 = enc_ref.emit_repair(100_000).unwrap();

    // 2. Publish as SharedFountainEncoder (`Send + Sync`) to 6 scoped reader threads
    let shared: SharedFountainEncoder = enc.try_into().unwrap();
    assert!(shared.finalized());
    assert_eq!(shared.source_count(), k);
    assert_eq!(shared.packet_bytes(), s);
    assert_eq!(shared.cache_policy().unwrap(), FountainCachePolicy::NoDfs);
    assert!(format!("{shared:?}").contains("SharedFountainEncoder"));

    let pool = ThreadPool::new(3).unwrap();
    let single_sc_bytes = FountainEncoder::const_emit_scratch_bytes(k, s, 1).unwrap();
    let batch_sc_bytes =
        FountainEncoder::const_emit_batch_scratch_bytes(k, s, batch_count, 3).unwrap();
    let set_sc_bytes =
        FountainEncoder::const_emit_set_scratch_bytes(k, s, set_ids.len() as u32, 3).unwrap();
    assert!(single_sc_bytes >= 64);
    assert!(batch_sc_bytes >= 64);
    assert!(set_sc_bytes > 0);
    assert_eq!(
        FountainEncoder::const_emit_set_scratch_bytes(k, s, 0, 1).unwrap(),
        0
    );

    thread::scope(|scope| {
        for tid in 0..6usize {
            let sh = &shared;
            let pl = &pool;
            let rb = &ref_batch;
            let rs = &ref_set;
            let r3 = &ref_single_t3;
            let sids = &set_ids;
            scope.spawn(move || {
                let use_pool = if tid % 2 == 0 { Some(pl) } else { None };

                // Single Tier-3 const emit (with unaligned +1 external scratch)
                let mut sc1 = vec![0u8; single_sc_bytes + 3];
                let mut out1 = vec![0u8; wire_max];
                let w = sh
                    .emit_repair_const_into(100_000, &mut out1, Some(&mut sc1[1..]))
                    .unwrap();
                assert_eq!(&out1[..w], r3.as_slice());
                assert_eq!(sh.emit_repair_const(100_000, None).unwrap(), *r3);

                // Batch (> 64 rows): owned, scatter_into, flat_into
                let mut sc_b = vec![0u8; batch_sc_bytes + 5];
                let owned_b = sh
                    .emit_repair_batch_const(
                        batch_start,
                        batch_count,
                        use_pool,
                        Some(&mut sc_b[3..]),
                    )
                    .unwrap();
                assert_eq!(owned_b, *rb);

                let mut flat = vec![0u8; (batch_count as usize) * (wire_max + 8)];
                let mut wlens = vec![0usize; batch_count as usize];
                sh.emit_repair_batch_flat_const_into(
                    batch_start,
                    batch_count,
                    &mut flat,
                    wire_max + 8,
                    &mut wlens,
                    use_pool,
                    Some(&mut sc_b[1..]),
                )
                .unwrap();
                for i in 0..(batch_count as usize) {
                    let off = i * (wire_max + 8);
                    assert_eq!(&flat[off..off + wlens[i]], rb[i].as_slice());
                }

                let mut row_bufs: Vec<Vec<u8>> =
                    (0..batch_count).map(|_| vec![0u8; wire_max]).collect();
                {
                    let mut outs: Vec<&mut [u8]> =
                        row_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    sh.emit_repair_batch_const_into(
                        batch_start,
                        &mut outs,
                        &mut wlens,
                        use_pool,
                        None,
                    )
                    .unwrap();
                }
                for i in 0..(batch_count as usize) {
                    assert_eq!(&row_bufs[i][..wlens[i]], rb[i].as_slice());
                }

                // Set (> 64 rows, unsorted cross-tier): owned, scatter_into, flat_into
                let mut sc_s = vec![0u8; set_sc_bytes + 7];
                let owned_s = sh
                    .emit_repair_set_const(sids, use_pool, Some(&mut sc_s[5..]))
                    .unwrap();
                assert_eq!(owned_s, *rs);

                let mut sflat = vec![0u8; sids.len() * wire_max];
                sh.emit_repair_set_flat_const_into(
                    sids,
                    &mut sflat,
                    0,
                    &mut wlens,
                    use_pool,
                    Some(&mut sc_s[2..]),
                )
                .unwrap();
                for i in 0..sids.len() {
                    let off = i * wire_max;
                    assert_eq!(&sflat[off..off + wlens[i]], rs[i].as_slice());
                }

                {
                    let mut outs: Vec<&mut [u8]> =
                        row_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    sh.emit_repair_set_const_into(sids, &mut outs, &mut wlens, use_pool, None)
                        .unwrap();
                }
                for i in 0..sids.len() {
                    assert_eq!(&row_bufs[i][..wlens[i]], rs[i].as_slice());
                }
            });
        }
    });

    // 3. Counters and active_tier MUST be completely unchanged by all concurrent const Tier 3 emits!
    assert_eq!(shared.emitted_repairs(), emitted_before);
    assert_eq!(shared.active_tier(), tier_before);

    // 4. Also verify `Arc<SharedFountainEncoder>` across 'static threads, then unwrap & reclaim!
    let arc_shared = Arc::new(shared);
    let mut static_joins = Vec::new();
    for _ in 0..4 {
        let a = Arc::clone(&arc_shared);
        let expected = ref_single_t3.clone();
        static_joins.push(thread::spawn(move || {
            assert_eq!(a.emit_repair_const(100_000, None).unwrap(), expected);
        }));
    }
    for j in static_joins {
        j.join().unwrap();
    }
    let shared = Arc::try_unwrap(arc_shared).unwrap();
    assert_eq!(shared.emitted_repairs(), emitted_before);
    assert_eq!(shared.active_tier(), tier_before);

    // 5. Reclaim mutable FountainEncoder and resume mutable Tier 2 traversal bit-identically!
    let mut enc: FountainEncoder = shared.into();
    assert_eq!(enc.emitted_repairs(), emitted_before);
    assert_eq!(enc.active_tier(), tier_before);
    let post_tier2 = enc.emit_repair_batch(212, 16).unwrap();
    assert_eq!(post_tier2, enc_ref.emit_repair_batch(212, 16).unwrap());
    assert_eq!(enc.emitted_repairs(), emitted_before + 16);

    // 6. Genuine persistent Tier-2 Pair6 DFS warm -> concurrent const -> mutable resume
    //    (a63-6 §C.8 / fountain_encoder.cpp Path B requires log_t_ >= 9 i.e. K >= 257 and ep_span >= 16).
    let k_dfs = 512u32;
    let s_dfs = 64usize;
    let srcs_dfs: Vec<Vec<u8>> = (0..k_dfs)
        .map(|i| make_packet(45_000 + u64::from(i), s_dfs))
        .collect();
    let mut ref_dfs =
        FountainEncoder::with_policy(k_dfs, s_dfs, &cfg, FountainCachePolicy::Full).unwrap();
    ref_dfs.encode_block(&srcs_dfs).unwrap();
    let mut nodfs =
        FountainEncoder::with_policy(k_dfs, s_dfs, &cfg, FountainCachePolicy::NoDfs).unwrap();
    nodfs.encode_block(&srcs_dfs).unwrap();

    // Warm Tier-2 persistent Pair6 DFS (T=512 -> repair_idx=0 has coord=512 in Tier 2; count=24 >= 16)
    let warm = nodfs.emit_repair_batch(0, 24).unwrap();
    assert_eq!(warm, ref_dfs.emit_repair_batch(0, 24).unwrap());
    let dfs_emitted_before = nodfs.emitted_repairs();
    let dfs_tier_before = nodfs.active_tier();
    assert_eq!(dfs_emitted_before, 24);
    assert_eq!(dfs_tier_before, Some(Tier::Tier16));

    let ref_t2_const = ref_dfs.emit_repair_batch(64, 20).unwrap();
    let ref_t3_const = ref_dfs
        .emit_repair_set(&[70_000, 120_000, 200_000])
        .unwrap();
    let shared_dfs = nodfs.into_shared().unwrap();
    thread::scope(|scope| {
        for tid in 0..6usize {
            let sh = &shared_dfs;
            let pl = &pool;
            let rt2 = &ref_t2_const;
            let rt3 = &ref_t3_const;
            scope.spawn(move || {
                let p = if tid % 2 == 0 { Some(pl) } else { None };
                assert_eq!(sh.emit_repair_batch_const(64, 20, p, None).unwrap(), *rt2);
                assert_eq!(
                    sh.emit_repair_set_const(&[70_000, 120_000, 200_000], p, None)
                        .unwrap(),
                    *rt3
                );
                assert_eq!(sh.emit_repair_const(70_000, None).unwrap(), rt3[0]);
            });
        }
    });
    assert_eq!(shared_dfs.emitted_repairs(), dfs_emitted_before);
    assert_eq!(shared_dfs.active_tier(), dfs_tier_before);

    // Reclaim mutable encoder and verify continued sequential Tier-2 emission is bit-exact!
    let mut nodfs = shared_dfs.into_encoder();
    assert_eq!(nodfs.emitted_repairs(), dfs_emitted_before);
    assert_eq!(nodfs.active_tier(), dfs_tier_before);
    assert_eq!(
        nodfs.emit_repair_batch(24, 32).unwrap(),
        ref_dfs.emit_repair_batch(24, 32).unwrap()
    );
    for idx in 56..64u32 {
        assert_eq!(
            nodfs.emit_repair(idx).unwrap(),
            ref_dfs.emit_repair(idx).unwrap()
        );
    }
    assert_eq!(nodfs.emitted_repairs(), dfs_emitted_before + 40);
}

#[test]
fn mode1_stateless_decode_borrowed_zero_copy_concurrent_and_adversarial() {
    let cfg = FountainConfig::default();
    let pool = ThreadPool::new(3).unwrap();

    // Error precedence & boundary checks (validate_fountain_k_s precedes parse_fountain_config:
    // k = 1, packet_bytes = 0, num_threads = 129 must return InvalidSize across all 4 entrypoints!)
    let bad_threads_cfg = FountainConfig::default().with_threads(MAX_THREADS + 1);
    let mut dummy_row = [0u8; 16];
    let mut flat_dummy = [0u8; 64];
    {
        let mut outs: [&mut [u8]; 1] = [&mut dummy_row];
        assert_eq!(
            FountainDecoder::decode_block_stateless_into(
                1,
                0,
                &bad_threads_cfg,
                &[],
                &[] as &[&[u8]],
                &mut outs,
                None,
                None,
            )
            .err(),
            Some(ServalError::InvalidSize)
        );
    }
    {
        let mut opts: [Option<&mut [u8]>; 1] = [None];
        assert_eq!(
            FountainDecoder::decode_block_stateless_missing_into(
                1,
                0,
                &bad_threads_cfg,
                &[],
                &[] as &[&[u8]],
                &mut opts,
                None,
                None,
            )
            .err(),
            Some(ServalError::InvalidSize)
        );
    }
    assert_eq!(
        FountainDecoder::decode_block_stateless_flat_into(
            1,
            0,
            &bad_threads_cfg,
            &[],
            &[],
            0,
            None,
            &mut flat_dummy,
            0,
            None,
            None,
        )
        .err(),
        Some(ServalError::InvalidSize)
    );
    assert_eq!(
        FountainDecoder::decode_block_stateless(
            1,
            0,
            &bad_threads_cfg,
            &[],
            &[] as &[&[u8]],
            None,
            None,
        )
        .err(),
        Some(ServalError::InvalidSize)
    );
    assert_eq!(
        FountainDecoder::decode_block_stateless_scratch_bytes(0, 32, 0, &cfg, 1).unwrap(),
        0
    );
    assert_eq!(
        FountainDecoder::decode_block_stateless_scratch_bytes(4, 0, 0, &cfg, 1).unwrap(),
        0
    );
    {
        let mut outs: [&mut [u8]; 1] = [&mut dummy_row];
        assert_eq!(
            FountainDecoder::decode_block_stateless_into(
                0,
                16,
                &cfg,
                &[],
                &[] as &[&[u8]],
                &mut outs,
                None,
                None,
            )
            .err(),
            Some(ServalError::InvalidArgument)
        );
        assert_eq!(
            FountainDecoder::decode_block_stateless_into(
                4,
                16,
                &cfg,
                &[],
                &[] as &[&[u8]],
                &mut outs, // out_count = 1 != k = 4 checked before packet_count == 0
                None,
                None,
            )
            .err(),
            Some(ServalError::InvalidSize)
        );
    }
    assert_eq!(
        FountainDecoder::decode_block_stateless(4, 16, &cfg, &[], &[] as &[&[u8]], None, None)
            .err(),
        Some(ServalError::NeedMorePackets)
    );
    assert_eq!(
        FountainDecoder::decode_block_stateless_flat_into(
            4,
            16,
            &cfg,
            &[],
            &[],
            0,
            None,
            &mut flat_dummy,
            0,
            None,
            None,
        )
        .err(),
        Some(ServalError::NeedMorePackets)
    );

    // Exercise K in {1, 16, 65} with mixed surviving sources + Tier 1/2/3 repairs + surplus packets
    for &k in &[1u32, 16, 65] {
        let s = 37usize;
        let wire_max = FountainEncoder::max_repair_wire_bytes(s);
        let srcs: Vec<Vec<u8>> = (0..k)
            .map(|i| make_packet(50_000 + u64::from(k) * 100 + u64::from(i), s))
            .collect();
        let mut enc = FountainEncoder::new(k, s).unwrap();
        enc.encode_block(&srcs).unwrap();

        // Drop half the sources (or index 0 for K=1), supply repairs including Tier 3 + 2 surplus
        let mut ids = Vec::new();
        let mut pkts = Vec::new();
        for i in 0..k {
            if i % 2 == 1 {
                ids.push(i);
                pkts.push(srcs[i as usize].clone());
            }
        }
        let lost = (k as usize) - ids.len();
        let repair_indices: Vec<u32> = (0..(lost + 2) as u32)
            .map(|j| if j == 0 { 70_000 } else { j * 5 })
            .collect();
        let reps = enc.emit_repair_set(&repair_indices).unwrap();
        for (&r_idx, rep) in repair_indices.iter().zip(reps) {
            ids.push(FountainEncoder::repair_packet_id(k, r_idx).unwrap());
            pkts.push(rep);
        }

        let sc_bytes =
            FountainDecoder::decode_block_stateless_scratch_bytes(k, s, pkts.len() as u32, &cfg, 3)
                .unwrap();
        assert!(sc_bytes >= 64);

        // Undersized scratch (empty and exact sc_bytes - 1) -> WorkspaceTooSmall
        assert_eq!(
            FountainDecoder::decode_block_stateless(
                k,
                s,
                &cfg,
                &ids,
                &pkts,
                Some(&pool),
                Some(&mut []),
            )
            .err(),
            Some(ServalError::WorkspaceTooSmall)
        );
        let mut short_scratch = vec![0u8; sc_bytes - 1];
        assert_eq!(
            FountainDecoder::decode_block_stateless(
                k,
                s,
                &cfg,
                &ids,
                &pkts,
                Some(&pool),
                Some(&mut short_scratch),
            )
            .err(),
            Some(ServalError::WorkspaceTooSmall)
        );

        // Owned stateless decode with SingleProjectionProbe & exact-fit / unaligned external scratch
        let probes: Vec<SingleProjectionProbe> = pkts
            .iter()
            .cloned()
            .map(SingleProjectionProbe::new)
            .collect();
        let mut scratch = vec![0u8; sc_bytes + 5];
        let (decoded, stats) = FountainDecoder::decode_block_stateless(
            k,
            s,
            &cfg,
            &ids,
            &probes,
            Some(&pool),
            Some(&mut scratch[3..3 + sc_bytes]),
        )
        .unwrap();
        assert_eq!(decoded, srcs);
        assert_eq!(stats.k, k);
        assert_eq!(stats.lost_source_count, lost as u32);
        assert_eq!(stats.repair_used_count, lost as u32);
        for p in &probes {
            assert_eq!(p.calls.get(), 1);
        }

        // Scatter `_into` with SingleProjectionProbe
        let probes2: Vec<SingleProjectionProbe> = pkts
            .iter()
            .cloned()
            .map(SingleProjectionProbe::new)
            .collect();
        let mut rows: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
        {
            let mut outs: Vec<&mut [u8]> = rows.iter_mut().map(|r| r.as_mut_slice()).collect();
            let st2 = FountainDecoder::decode_block_stateless_into(
                k,
                s,
                &cfg,
                &ids,
                &probes2,
                &mut outs,
                None,
                Some(&mut scratch[1..]),
            )
            .unwrap();
            assert_eq!(st2, stats);
        }
        assert_eq!(rows, srcs);
        for p in &probes2 {
            assert_eq!(p.calls.get(), 1);
        }

        // Scatter `_missing_into`: skip surviving sources (odd indices) via None!
        let mut missing_rows: Vec<Vec<u8>> = (0..k).map(|_| vec![0xAAu8; s]).collect();
        {
            let mut opts: Vec<Option<&mut [u8]>> = missing_rows
                .iter_mut()
                .enumerate()
                .map(|(i, r)| {
                    if i % 2 == 1 {
                        None
                    } else {
                        Some(r.as_mut_slice())
                    }
                })
                .collect();
            FountainDecoder::decode_block_stateless_missing_into(
                k,
                s,
                &cfg,
                &ids,
                &pkts,
                &mut opts,
                Some(&pool),
                None,
            )
            .unwrap();
        }
        for i in 0..(k as usize) {
            if i % 2 == 1 {
                assert!(missing_rows[i].iter().all(|&b| b == 0xAA));
            } else {
                assert_eq!(missing_rows[i], srcs[i]);
            }
        }
        // Lost slot passed as None -> InvalidArgument
        {
            let mut bad_opts: Vec<Option<&mut [u8]>> = (0..k).map(|_| None).collect();
            assert_eq!(
                FountainDecoder::decode_block_stateless_missing_into(
                    k,
                    s,
                    &cfg,
                    &ids,
                    &pkts,
                    &mut bad_opts,
                    None,
                    None,
                )
                .err(),
                Some(ServalError::InvalidArgument)
            );
        }

        // Contiguous `_flat_into` (both implicit canonical lens and explicit strided lens)
        let in_stride = wire_max + 4;
        let out_stride = s + 5;
        let mut in_flat = vec![0u8; pkts.len() * in_stride];
        let mut lens = Vec::with_capacity(pkts.len());
        for (i, p) in pkts.iter().enumerate() {
            in_flat[i * in_stride..i * in_stride + p.len()].copy_from_slice(p);
            lens.push(p.len());
        }
        let mut out_flat = vec![0u8; (k as usize) * out_stride];
        let st_flat = FountainDecoder::decode_block_stateless_flat_into(
            k,
            s,
            &cfg,
            &ids,
            &in_flat,
            in_stride,
            Some(&lens),
            &mut out_flat,
            out_stride,
            Some(&pool),
            Some(&mut scratch[2..]),
        )
        .unwrap();
        assert_eq!(st_flat, stats);
        for i in 0..(k as usize) {
            assert_eq!(
                &out_flat[i * out_stride..i * out_stride + s],
                srcs[i].as_slice()
            );
        }

        // Duplicate ID -> DuplicatePacket; for non-power-of-two K > 1 (where T > K so u32::MAX
        // exceeds the 2^32 - T repair horizon), invalid ID precedes empty slice -> CapacityExceeded;
        // valid ID with empty slice -> InvalidSize.
        if !FountainEncoder::is_valid_packet_id(k, u32::MAX) {
            assert_eq!(
                FountainDecoder::decode_block_stateless(
                    k,
                    s,
                    &cfg,
                    &[u32::MAX],
                    &[&[] as &[u8]],
                    None,
                    None,
                )
                .err(),
                Some(ServalError::CapacityExceeded)
            );
        } else {
            assert_eq!(
                FountainDecoder::decode_block_stateless(
                    k,
                    s,
                    &cfg,
                    &[u32::MAX],
                    &[&[] as &[u8]],
                    None,
                    None,
                )
                .err(),
                Some(ServalError::InvalidSize)
            );
        }
        assert_eq!(
            FountainDecoder::decode_block_stateless(
                k,
                s,
                &cfg,
                &[0u32],
                &[&[] as &[u8]],
                None,
                None,
            )
            .err(),
            Some(ServalError::InvalidSize)
        );
        if k >= 2 {
            assert_eq!(
                FountainDecoder::decode_block_stateless(
                    k,
                    s,
                    &cfg,
                    &[0u32, 0u32],
                    &[srcs[0].as_slice(), srcs[0].as_slice()],
                    None,
                    None,
                )
                .err(),
                Some(ServalError::DuplicatePacket)
            );
        }
    }

    // 6-thread concurrent stateless decode sharing one &ThreadPool
    let k = 20u32;
    let s = 128usize;
    let srcs: Vec<Vec<u8>> = (0..k)
        .map(|i| make_packet(55_000 + u64::from(i), s))
        .collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();
    let reps = enc.emit_repair_batch(0, k).unwrap();
    let ids: Vec<u32> = (0..k)
        .map(|j| FountainEncoder::repair_packet_id(k, j).unwrap())
        .collect();
    thread::scope(|scope| {
        for _ in 0..6 {
            let ids_ref = &ids;
            let reps_ref = &reps;
            let srcs_ref = &srcs;
            let pl = &pool;
            scope.spawn(move || {
                let (dec, stats) = FountainDecoder::decode_block_stateless(
                    k,
                    s,
                    &cfg,
                    ids_ref,
                    reps_ref,
                    Some(pl),
                    None,
                )
                .unwrap();
                assert_eq!(dec, *srcs_ref);
                assert_eq!(stats.lost_source_count, k);
            });
        }
    });

    // Wave C-4.5 #3.1: disjoint stateless decode scratch omits K*S staged planes & overlap stage.
    // At K = 16384, S = 65536 (1 GiB block), stateless scratch stays well under K*S / 4 (~109 MiB).
    let sc_jumbo =
        FountainDecoder::decode_block_stateless_scratch_bytes(16_384, 65_536, 16_384, &cfg, 1)
            .unwrap();
    assert!(sc_jumbo >= 64);
    assert!(
        sc_jumbo < (16_384usize * 65_536usize) / 4,
        "expected reduced disjoint stateless scratch (< K*S/4), got {sc_jumbo}"
    );
    // Live exact-fit + unaligned + (exact - 1) check at K = 64, S = 1408 (mixed-tier repairs).
    {
        let k = 64u32;
        let s = 1408usize;
        let srcs: Vec<Vec<u8>> = (0..k)
            .map(|i| make_packet(62_000 + u64::from(i), s))
            .collect();
        let mut enc = FountainEncoder::new(k, s).unwrap();
        enc.encode_block(&srcs).unwrap();
        let mut ids = Vec::with_capacity(k as usize);
        let mut pkts = Vec::with_capacity(k as usize);
        for i in 0..32u32 {
            ids.push(i * 2 + 1);
            pkts.push(srcs[(i * 2 + 1) as usize].clone());
        }
        let r_indices: Vec<u32> = (0..32u32)
            .map(|j| if j == 0 { 70_000 } else { j * 3 })
            .collect();
        for (&r_idx, rep) in r_indices
            .iter()
            .zip(enc.emit_repair_set(&r_indices).unwrap())
        {
            ids.push(FountainEncoder::repair_packet_id(k, r_idx).unwrap());
            pkts.push(rep);
        }
        let sc_64 =
            FountainDecoder::decode_block_stateless_scratch_bytes(k, s, k, &cfg, 1).unwrap();
        assert!(sc_64 >= 64);
        let mut scratch = vec![0u8; sc_64 + 7];
        assert_eq!(
            FountainDecoder::decode_block_stateless(
                k,
                s,
                &cfg,
                &ids,
                &pkts,
                None,
                Some(&mut scratch[3..3 + sc_64 - 1]),
            )
            .err(),
            Some(ServalError::WorkspaceTooSmall)
        );
        let (decoded, stats) = FountainDecoder::decode_block_stateless(
            k,
            s,
            &cfg,
            &ids,
            &pkts,
            None,
            Some(&mut scratch[3..3 + sc_64]),
        )
        .unwrap();
        assert_eq!(decoded, srcs);
        assert_eq!(stats.lost_source_count, 32);
    }
}

#[test]
fn mode1_compact_and_session_header_framing_profiles() {
    // 1. M1-Var tag sizing: all 256 tag bytes; reserved k_code == 3 returns 0, others in [4, 16].
    for tag in 0u8..=255u8 {
        let sz = FountainPacketHeader::compact_size_from_tag(tag).unwrap();
        let k_code = (tag >> 4) & 0x03;
        if k_code == 3 {
            assert_eq!(sz, 0, "reserved tag {tag:#x} must yield 0");
        } else {
            assert!(
                (FountainPacketHeader::COMPACT_MIN_BYTES..=FountainPacketHeader::COMPACT_MAX_BYTES)
                    .contains(&sz),
                "tag {tag:#x} yielded invalid compact size {sz}"
            );
        }
    }

    // 2. M1-Var compact round-trips spanning minimal (4 B) through maximal (16 B)
    let cases = [
        (0u32, 0u32, 1u32, 1usize, 4usize), // minimal 1B tag + 1B id + 1B k + 1B s = 4 B
        (0, 255, 256, 256, 4),              // 1B each (k-1=255, s-1=255)
        (0, 256, 257, 1408, 7),             // 2B id, 2B k, 2B s
        (0xFFFF, 70_000, 1024, 65_536, 10), // 1B tag + 2B blk + 3B id + 2B k + 2B s = 10 B
        (0xFFFF, 1 << 24, 1024, 65_536, 11), // 1B tag + 2B blk + 4B id + 2B k + 2B s = 11 B
        (0x1234_5678, 1_000_000, FOUNTAIN_MAX_K, 100_000, 14), // 1B tag + 4B blk + 3B id + 3B k + 3B s
        (0x1234_5678, 1 << 24, FOUNTAIN_MAX_K, (1 << 24) + 1, 16), // max: 1B tag + 4B blk + 4B id + 3B k + 4B s
    ];
    for (block_id, packet_id, k, s, expect_len) in cases {
        let hdr = FountainPacketHeader::new(block_id, packet_id, k, s).unwrap();
        let sz = hdr.compact_size().unwrap();
        assert_eq!(sz, expect_len, "compact size for {hdr:?}");
        let mut buf = [0xCCu8; 20];
        let written = hdr.write_compact_to(&mut buf).unwrap();
        assert_eq!(written, expect_len);
        assert_eq!(
            FountainPacketHeader::compact_size_from_tag(buf[0]).unwrap(),
            expect_len
        );
        let (parsed, consumed) = FountainPacketHeader::from_compact_slice(&buf).unwrap();
        assert_eq!(parsed, hdr);
        assert_eq!(consumed, expect_len);

        // Truncated input & undersized output rejected without mutating output
        assert_eq!(
            FountainPacketHeader::from_compact_slice(&buf[..expect_len - 1]),
            Err(ServalError::InvalidSize)
        );
        let mut short_out = vec![0x55u8; expect_len - 1];
        assert_eq!(
            hdr.write_compact_to(&mut short_out),
            Err(ServalError::InvalidSize)
        );
        assert!(short_out.iter().all(|&b| b == 0x55));
    }

    // Invalid header compact_size() == 0, write_compact_to -> InvalidArgument; empty slice -> InvalidSize
    let invalid = FountainPacketHeader {
        block_id: 0,
        packet_id: 0,
        k: 0,
        payload_bytes: 16,
    };
    assert_eq!(invalid.compact_size().unwrap(), 0);
    let mut buf = [0u8; 16];
    assert_eq!(
        invalid.write_compact_to(&mut buf),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        FountainPacketHeader::from_compact_slice(&[]),
        Err(ServalError::InvalidSize)
    );
    // Reserved tag (k_code == 3, e.g. 0x30) -> InvalidArgument
    assert_eq!(
        FountainPacketHeader::from_compact_slice(&[0x30, 0, 0, 0]),
        Err(ServalError::InvalidArgument)
    );

    // 3. M1-S4 (4 B), M1-B6 (6 B), M1-B8 (8 B) session profiles
    let h16 = FountainPacketHeader::new(0xABCD, 12_345, 1024, 1408).unwrap();
    let h32 = FountainPacketHeader::new(0x89AB_CDEF, 999_999, 1024, 1408).unwrap();

    // M1-S4
    let mut b4 = [0u8; 4];
    assert_eq!(
        h32.write_session_id4_to(&mut b4).unwrap(),
        FountainPacketHeader::SESSION_ID4_BYTES
    );
    assert_eq!(
        FountainPacketHeader::from_session_id4_slice(&b4, h32.block_id, h32.k, h32.payload_bytes)
            .unwrap(),
        h32
    );
    assert_eq!(
        h32.write_session_id4_to(&mut [0u8; 3]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        FountainPacketHeader::from_session_id4_slice(
            &b4[..3],
            h32.block_id,
            h32.k,
            h32.payload_bytes
        ),
        Err(ServalError::InvalidSize)
    );

    // M1-B6 (rejects block_id > u16::MAX)
    let mut b6 = [0u8; 6];
    assert_eq!(
        h16.write_session_blk16_id4_to(&mut b6).unwrap(),
        FountainPacketHeader::SESSION_BLK16_ID4_BYTES
    );
    assert_eq!(
        FountainPacketHeader::from_session_blk16_id4_slice(&b6, h16.k, h16.payload_bytes).unwrap(),
        h16
    );
    assert_eq!(
        h32.write_session_blk16_id4_to(&mut b6),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        h16.write_session_blk16_id4_to(&mut [0u8; 5]),
        Err(ServalError::InvalidSize)
    );

    // M1-B8
    let mut b8 = [0u8; 8];
    assert_eq!(
        h32.write_session_blk32_id4_to(&mut b8).unwrap(),
        FountainPacketHeader::SESSION_BLK32_ID4_BYTES
    );
    assert_eq!(
        FountainPacketHeader::from_session_blk32_id4_slice(&b8, h32.k, h32.payload_bytes).unwrap(),
        h32
    );
    assert_eq!(
        h32.write_session_blk32_id4_to(&mut [0u8; 7]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        FountainPacketHeader::from_session_blk32_id4_slice(&b8[..7], h32.k, h32.payload_bytes),
        Err(ServalError::InvalidSize)
    );
}

#[test]
fn mode2_compact_short_and_relative_framing_profiles_and_roundtrip() {
    const STREAM_MAX_SEQUENCE: u64 = u64::MAX - 32;

    // 1. Source sequence boundary matrix (a63-6 §C.3) across Compact (M2-Var), Short (F1), Relative (F2)
    let seq_cases: [(u64, usize, usize, usize); 10] = [
        (0, 5, 2, 2),
        (255, 5, 2, 2),
        (256, 5, 3, 2),
        (65_535, 5, 3, 2),
        (65_536, 5, 4, 2),
        ((1u64 << 24) - 1, 5, 4, 2),
        (1u64 << 24, 5, 5, 2),
        ((1u64 << 32) - 1, 5, 5, 2),
        (1u64 << 32, 7, 7, 2),
        (STREAM_MAX_SEQUENCE, 9, 9, 2),
    ];
    for (seq, exp_c, exp_s, exp_r) in seq_cases {
        assert_eq!(StreamCompactFrame::source_size(seq).unwrap(), exp_c);
        assert_eq!(StreamShortFrame::source_size(seq).unwrap(), exp_s);
        assert_eq!(StreamRelativeFrame::source_size(seq).unwrap(), exp_r);

        // Compact round-trip
        let mut buf = [0u8; 16];
        let wc = StreamCompactFrame::write_source_to(seq, &mut buf).unwrap();
        assert_eq!(wc, exp_c);
        assert_eq!(
            StreamCompactFrame::size_from_prefix(&buf[..1]).unwrap(),
            exp_c
        );
        assert_eq!(
            StreamCompactFrame::from_slice(&buf).unwrap(),
            (StreamFrame::Source(seq), exp_c)
        );

        // Short (F1) round-trip
        let ws = StreamShortFrame::write_source_to(seq, &mut buf).unwrap();
        assert_eq!(ws, exp_s);
        assert_eq!(
            StreamShortFrame::size_from_prefix(&buf[..1]).unwrap(),
            exp_s
        );
        assert_eq!(
            StreamShortFrame::from_slice(&buf).unwrap(),
            (StreamFrame::Source(seq), exp_s)
        );

        // Relative (F2) round-trip with valid authenticated interval [min_seq, max_seq]
        let wr = StreamRelativeFrame::write_source_to(seq, &mut buf).unwrap();
        assert_eq!(wr, exp_r);
        assert_eq!(
            StreamRelativeFrame::size_from_prefix(&buf[..1]).unwrap(),
            exp_r
        );
        let min_seq = seq.saturating_sub(100);
        let max_seq = seq.min(STREAM_MAX_SEQUENCE);
        assert_eq!(
            StreamRelativeFrame::from_slice(&buf, min_seq, max_seq).unwrap(),
            (StreamFrame::Source(seq), exp_r)
        );
    }

    // u64::MAX rejected across all 3 source profiles
    let mut buf = [0u8; 16];
    assert_eq!(StreamCompactFrame::source_size(u64::MAX).unwrap(), 0);
    assert_eq!(StreamShortFrame::source_size(u64::MAX).unwrap(), 0);
    assert_eq!(StreamRelativeFrame::source_size(u64::MAX).unwrap(), 0);
    assert_eq!(
        StreamCompactFrame::write_source_to(u64::MAX, &mut buf),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        StreamShortFrame::write_source_to(u64::MAX, &mut buf),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        StreamRelativeFrame::write_source_to(u64::MAX, &mut buf),
        Err(ServalError::InvalidArgument)
    );

    // 2. Repair window-length boundary matrix (a63-6 §C.3) for anchored GF16 (win_start < 65536)
    let len_cases: [(u64, bool, usize, usize, usize); 8] = [
        // (win_len, canonical_anchored, f1_size, f2_size, m2r_size)
        (0, false, 13, 0, 0),
        (1, true, 6, 5, 6),
        (256, true, 6, 5, 6),
        (257, true, 8, 6, 6),
        (16_384, true, 8, 6, 6),
        (16_385, false, 13, 0, 0),
        (32_767, false, 13, 0, 0),
        (32_768, false, 0, 0, 0),
    ];
    for (wlen, anchored, exp_f1, exp_f2, exp_m2r) in len_cases {
        let hdr = RepairHeader {
            win_start: 100,
            win_end_exclusive: 100 + wlen,
            repair_seq: 987_654, // omitted on wire (decoded as 0)
            repair_coord: 0x8007,
            flags: 0,
            reserved: 0,
        };
        assert_eq!(
            hdr.is_canonical_anchored().unwrap(),
            anchored,
            "wlen={wlen}"
        );
        assert_eq!(
            StreamShortFrame::repair_size(&hdr).unwrap(),
            exp_f1,
            "F1 wlen={wlen}"
        );
        assert_eq!(
            StreamRelativeFrame::repair_size(&hdr).unwrap(),
            exp_f2,
            "F2 wlen={wlen}"
        );
        assert_eq!(hdr.relative_size().unwrap(), exp_m2r, "M2-R wlen={wlen}");

        let mut expected = hdr;
        expected.repair_seq = 0;

        if exp_f1 > 0 {
            let wf1 = StreamShortFrame::write_repair_to(&hdr, &mut buf).unwrap();
            assert_eq!(wf1, exp_f1);
            assert_eq!(
                StreamShortFrame::from_slice(&buf).unwrap(),
                (StreamFrame::Repair(expected), exp_f1)
            );
            let wc = hdr.write_compact_to(&mut buf).unwrap();
            assert_eq!(wc, hdr.compact_size().unwrap());
            assert_eq!(
                RepairHeader::from_compact_slice(&buf).unwrap(),
                (expected, wc)
            );
            let wcf = StreamCompactFrame::write_repair_to(&hdr, &mut buf).unwrap();
            assert_eq!(wcf, wc);
            assert_eq!(
                StreamCompactFrame::from_slice(&buf).unwrap(),
                (StreamFrame::Repair(expected), wcf)
            );
        }
        if exp_f2 > 0 {
            let wf2 = StreamRelativeFrame::write_repair_to(&hdr, &mut buf).unwrap();
            assert_eq!(wf2, exp_f2);
            assert_eq!(
                StreamRelativeFrame::from_slice(&buf, 0, 32_767).unwrap(),
                (StreamFrame::Repair(expected), exp_f2)
            );
        }
        if exp_m2r > 0 {
            let wm2r = hdr.write_relative_to(&mut buf).unwrap();
            assert_eq!(wm2r, exp_m2r);
            assert_eq!(
                RepairHeader::from_relative_slice(&buf, 0, 200_000).unwrap(),
                (expected, wm2r)
            );
        }
    }

    // 3. GF32 anchored repair (M2-R = 7 B, F2 = 7 B, F1 = M2-Var 9/11/13 B) + F1 7B/8B win_start tiers
    let gf32_hdr = RepairHeader {
        win_start: 100_000,
        win_end_exclusive: 100_064,
        repair_seq: 42,
        repair_coord: 0x0080_1234,
        flags: STREAM_REPAIR_FLAG_GF32,
        reserved: 0,
    };
    let mut gf32_exp = gf32_hdr;
    gf32_exp.repair_seq = 0;
    assert_eq!(
        gf32_hdr.relative_size().unwrap(),
        STREAM_HEADER_RELATIVE_GF32_BYTES
    );
    assert_eq!(
        StreamRelativeFrame::repair_size(&gf32_hdr).unwrap(),
        STREAM_FRAME_RELATIVE_FULL_GF32_BYTES
    );
    assert_eq!(StreamShortFrame::repair_size(&gf32_hdr).unwrap(), 9);
    let w_gf32_r = gf32_hdr.write_relative_to(&mut buf).unwrap();
    assert_eq!(w_gf32_r, STREAM_HEADER_RELATIVE_GF32_BYTES);
    assert_eq!(
        RepairHeader::from_relative_slice(
            &buf,
            100_000,
            100_000 + STREAM_HEADER_RELATIVE_MAX_SPAN - 1
        )
        .unwrap(),
        (gf32_exp, STREAM_HEADER_RELATIVE_GF32_BYTES)
    );
    // Span >= STREAM_HEADER_RELATIVE_MAX_SPAN rejected
    assert_eq!(
        RepairHeader::from_relative_slice(&buf, 100_000, 100_000 + STREAM_HEADER_RELATIVE_MAX_SPAN),
        Err(ServalError::InvalidArgument)
    );

    let w_gf32_f2 = StreamRelativeFrame::write_repair_to(&gf32_hdr, &mut buf).unwrap();
    assert_eq!(w_gf32_f2, STREAM_FRAME_RELATIVE_FULL_GF32_BYTES);
    assert_eq!(
        StreamRelativeFrame::from_slice(
            &buf,
            100_000,
            100_000 + STREAM_FRAME_RELATIVE_MAX_SPAN - 1,
        )
        .unwrap(),
        (
            StreamFrame::Repair(gf32_exp),
            STREAM_FRAME_RELATIVE_FULL_GF32_BYTES
        )
    );
    // F2 span >= STREAM_FRAME_RELATIVE_MAX_SPAN rejected
    assert_eq!(
        StreamRelativeFrame::from_slice(&buf, 100_000, 100_000 + STREAM_FRAME_RELATIVE_MAX_SPAN),
        Err(ServalError::InvalidArgument)
    );

    // F1 short GF16 win_start widths: 2B (6B total), 3B (7B total), 4B (8B total), >2^32 fallback (10B)
    for (ws, exp_sz) in [
        (0xFFFFu64, 6usize),
        (0x1_0000, 7),
        (0x100_0000, 8),
        (1u64 << 32, 10),
    ] {
        let h = RepairHeader {
            win_start: ws,
            win_end_exclusive: ws + 32,
            repair_seq: 7,
            repair_coord: 0x8001,
            flags: 0,
            reserved: 0,
        };
        assert_eq!(StreamShortFrame::repair_size(&h).unwrap(), exp_sz);
        let w = StreamShortFrame::write_repair_to(&h, &mut buf).unwrap();
        assert_eq!(w, exp_sz);
        let mut exp = h;
        exp.repair_seq = 0;
        assert_eq!(
            StreamShortFrame::from_slice(&buf).unwrap(),
            (StreamFrame::Repair(exp), exp_sz)
        );
    }

    // 4. Empty slices, reserved tags, and constant checks
    assert_eq!(STREAM_FRAME_COMPACT_MIN_BYTES, 5);
    assert_eq!(STREAM_FRAME_COMPACT_MAX_BYTES, 14);
    assert_eq!(STREAM_FRAME_SHORT_MIN_BYTES, 2);
    assert_eq!(STREAM_FRAME_SHORT_MIN_REPAIR_BYTES, 6);
    assert_eq!(STREAM_FRAME_SHORT_MAX_BYTES, 14);
    assert_eq!(STREAM_FRAME_RELATIVE_SOURCE_BYTES, 2);
    assert_eq!(STREAM_FRAME_RELATIVE_TINY_GF16_BYTES, 5);
    assert_eq!(STREAM_FRAME_RELATIVE_FULL_GF16_BYTES, 6);
    assert_eq!(STREAM_HEADER_RELATIVE_GF16_BYTES, 6);

    assert_eq!(StreamCompactFrame::size_from_prefix(&[]).unwrap(), 0);
    assert_eq!(StreamShortFrame::size_from_prefix(&[]).unwrap(), 0);
    assert_eq!(StreamRelativeFrame::size_from_prefix(&[]).unwrap(), 0);
    assert_eq!(
        StreamCompactFrame::from_slice(&[]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        StreamShortFrame::from_slice(&[]),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        StreamRelativeFrame::from_slice(&[], 0, 10),
        Err(ServalError::InvalidSize)
    );
    // Reserved tags: F1 0xCA, F2 0x90 & 0xB0
    assert_eq!(StreamShortFrame::size_from_prefix(&[0xCA]).unwrap(), 0);
    assert_eq!(
        StreamShortFrame::from_slice(&[0xCA, 0, 0, 0, 0, 0]),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(StreamRelativeFrame::size_from_prefix(&[0x90]).unwrap(), 0);
    assert_eq!(StreamRelativeFrame::size_from_prefix(&[0xB0]).unwrap(), 0);
    assert_eq!(
        StreamRelativeFrame::from_slice(&[0x90, 0, 0, 0, 0, 0, 0], 0, 100),
        Err(ServalError::InvalidArgument)
    );
    // 0xC0 escape needs 11 prefix bytes before size_from_prefix can determine 13 vs 14
    assert_eq!(StreamShortFrame::size_from_prefix(&[0xC0; 10]).unwrap(), 0);

    // 5. End-to-end StreamEncoder -> Wire Frames (Compact, Short, Relative) -> StreamDecoder!
    for profile in 0..3u8 {
        let cfg = StreamConfig::new(64, 59).with_key_seed(0xBEEF);
        let mut enc = StreamEncoder::new(&cfg).unwrap();
        let mut dec = StreamDecoder::new(&cfg).unwrap();
        let pkts: Vec<Vec<u8>> = (0..48u64).map(|q| make_packet(60_000 + q, 59)).collect();
        let mut wire = [0u8; 32];

        for (seq_usize, p) in pkts.iter().enumerate() {
            let seq = seq_usize as u64;
            enc.add_source_packet(seq, p).unwrap();
            // Drop sequences 8..16
            if !(8..16).contains(&seq) {
                let n = match profile {
                    0 => StreamCompactFrame::write_source_to(seq, &mut wire).unwrap(),
                    1 => StreamShortFrame::write_source_to(seq, &mut wire).unwrap(),
                    _ => StreamRelativeFrame::write_source_to(seq, &mut wire).unwrap(),
                };
                let (frame, consumed) = match profile {
                    0 => StreamCompactFrame::from_slice(&wire[..n]).unwrap(),
                    1 => StreamShortFrame::from_slice(&wire[..n]).unwrap(),
                    _ => StreamRelativeFrame::from_slice(&wire[..n], 0, 100).unwrap(),
                };
                assert_eq!(consumed, n);
                assert_eq!(frame, StreamFrame::Source(seq));
                if let StreamFrame::Source(rx_seq) = frame {
                    dec.add_source_packet(rx_seq, p).unwrap();
                }
            }
            if seq == 20 {
                for _ in 0..10 {
                    let (hdr, rep) = enc.emit_repair().unwrap();
                    let n = match profile {
                        0 => StreamCompactFrame::write_repair_to(&hdr, &mut wire).unwrap(),
                        1 => StreamShortFrame::write_repair_to(&hdr, &mut wire).unwrap(),
                        _ => StreamRelativeFrame::write_repair_to(&hdr, &mut wire).unwrap(),
                    };
                    let (frame, consumed) = match profile {
                        0 => StreamCompactFrame::from_slice(&wire[..n]).unwrap(),
                        1 => StreamShortFrame::from_slice(&wire[..n]).unwrap(),
                        _ => StreamRelativeFrame::from_slice(&wire[..n], 0, 100).unwrap(),
                    };
                    assert_eq!(consumed, n);
                    match frame {
                        StreamFrame::Repair(rx_hdr) => {
                            assert_eq!(rx_hdr.repair_seq, 0);
                            dec.add_repair_packet(&rx_hdr, &rep).unwrap();
                        }
                        StreamFrame::Source(_) => panic!("expected repair frame"),
                    }
                }
            }
        }
        let rec: Vec<_> = dec.drain_recovered().map(|r| r.unwrap()).collect();
        assert_eq!(rec.len(), 8, "profile {profile}");
        for pkt in &rec {
            assert_eq!(pkt.data, pkts[pkt.seq as usize], "profile {profile}");
        }
    }
}

#[test]
fn mode2_stream_decoder_verify_wire_consistency_policy() {
    let cfg = StreamConfig::new(32, 43).with_key_seed(0x4242);
    let mut enc = StreamEncoder::new(&cfg).unwrap();
    let mut dec = StreamDecoder::new(&cfg).unwrap();
    assert!(!dec.verify_wire_consistency());
    assert!(format!("{dec:?}").contains("verify_wire_consistency: false"));

    let pkts: Vec<Vec<u8>> = (0..16u64).map(|q| make_packet(75_000 + q, 43)).collect();
    for (seq, p) in pkts.iter().enumerate() {
        enc.add_source_packet(seq as u64, p).unwrap();
        dec.add_source_packet(seq as u64, p).unwrap();
    }
    let (hdr, valid_rep) = enc.emit_repair().unwrap();
    let (hdr2, valid_rep2) = enc.emit_repair().unwrap();
    let mut corrupted_rep = valid_rep.clone();
    corrupted_rep[0] ^= 0xFF;
    let mut corrupted_src = pkts[0].clone();
    corrupted_src[0] ^= 0xFF;

    // 1. Default trust-transport mode (`false`):
    //    - redundant all-known repair drops in O(1)
    //    - retained duplicate source (`1A`) returns Ok without corrupting retained data
    dec.add_repair_packet(&hdr, &corrupted_rep).unwrap();
    dec.add_source_packet(0, &corrupted_src).unwrap();
    let mut copy0 = vec![0u8; 43];
    assert_eq!(dec.copy_source_packet(0, &mut copy0).unwrap(), 43);
    assert_eq!(copy0, pkts[0]);

    //    - duplicate active repair (`3A`) and overdetermined deg-0 repair (`1B`) retire cleanly
    //      under default trust-transport mode while recovering erased packets bit-exact.
    dec.reset().unwrap();
    assert!(!dec.verify_wire_consistency());
    for (seq, p) in pkts.iter().enumerate().skip(2) {
        dec.add_source_packet(seq as u64, p).unwrap();
    }
    dec.add_repair_packet(&hdr, &valid_rep).unwrap();
    dec.add_repair_packet(&hdr, &corrupted_rep).unwrap(); // 3A: duplicate active repair -> Ok
    dec.add_repair_packet(&hdr2, &valid_rep2).unwrap(); // recovers seq 0 & 1
    let mut rec: Vec<_> = dec
        .drain_recovered()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    rec.sort_by_key(|p| p.seq);
    assert_eq!(rec.len(), 2);
    assert_eq!(rec[0].seq, 0);
    assert_eq!(rec[0].data, pkts[0]);
    assert_eq!(rec[1].seq, 1);
    assert_eq!(rec[1].data, pkts[1]);

    // 2. Opt-in strict mode (`true`): verifies all-known repairs, duplicate retained sources (1A),
    //    and duplicate active repairs (3A).
    dec.set_verify_wire_consistency(true).unwrap();
    assert!(dec.verify_wire_consistency());
    assert!(format!("{dec:?}").contains("verify_wire_consistency: true"));
    assert_eq!(
        dec.add_repair_packet(&hdr, &corrupted_rep),
        Err(ServalError::InvalidArgument)
    );
    dec.add_repair_packet(&hdr, &valid_rep).unwrap();
    assert_eq!(
        dec.add_source_packet(0, &corrupted_src),
        Err(ServalError::InvalidArgument)
    );
    dec.add_source_packet(0, &pkts[0]).unwrap();

    // 3. Flag persists across both reset() and reset_with_config(&cfg).
    dec.reset().unwrap();
    assert!(dec.verify_wire_consistency());
    for (seq, p) in pkts.iter().enumerate().skip(2) {
        dec.add_source_packet(seq as u64, p).unwrap();
    }
    dec.add_repair_packet(&hdr, &valid_rep).unwrap();
    assert_eq!(
        dec.add_repair_packet(&hdr, &corrupted_rep),
        Err(ServalError::InvalidArgument)
    );

    dec.reset_with_config(&cfg).unwrap();
    assert!(dec.verify_wire_consistency());
    for (seq, p) in pkts.iter().enumerate() {
        dec.add_source_packet(seq as u64, p).unwrap();
    }
    assert_eq!(
        dec.add_source_packet(0, &corrupted_src),
        Err(ServalError::InvalidArgument)
    );
    assert_eq!(
        dec.add_repair_packet(&hdr, &corrupted_rep),
        Err(ServalError::InvalidArgument)
    );
    dec.add_repair_packet(&hdr, &valid_rep).unwrap();

    // 4. Disabling restores default trust-transport mode mid-stream, while odd-S zero-padding
    //    and non-zero empty-window payloads remain always fail-closed.
    dec.set_verify_wire_consistency(false).unwrap();
    assert!(!dec.verify_wire_consistency());
    dec.add_source_packet(0, &corrupted_src).unwrap();
    dec.add_repair_packet(&hdr, &corrupted_rep).unwrap();

    let empty_hdr = RepairHeader {
        win_start: 0,
        win_end_exclusive: 0,
        repair_seq: 99,
        repair_coord: 0x8000,
        flags: 0,
        reserved: 0,
    };
    let nonzero_empty = vec![0x5Au8; dec.repair_wire_bytes()];
    assert_eq!(
        dec.add_repair_packet(&empty_hdr, &nonzero_empty),
        Err(ServalError::InvalidArgument)
    );

    // Odd S = 43 (GF16 wire = 44 B): corrupting trailing pad byte on an active erasure MUST fail
    // closed with InvalidArgument even when verify_wire_consistency == false.
    dec.reset().unwrap();
    assert!(!dec.verify_wire_consistency());
    for (seq, p) in pkts.iter().enumerate().skip(1) {
        dec.add_source_packet(seq as u64, p).unwrap();
    }
    let mut bad_pad_rep = valid_rep.clone();
    assert_eq!(bad_pad_rep.len(), 44);
    bad_pad_rep[43] ^= 0x01;
    assert_eq!(
        dec.add_repair_packet(&hdr, &bad_pad_rep),
        Err(ServalError::InvalidArgument)
    );
    dec.add_repair_packet(&hdr, &valid_rep).unwrap();
    let rec0 = dec.pop_recovered().unwrap().expect("recovered seq 0");
    assert_eq!(rec0.seq, 0);
    assert_eq!(rec0.data, pkts[0]);
}

#[test]
fn mode1_f3_alt_incremental_epoch_rebase_parity_and_reset() {
    let cfg_off = FountainConfig::default();
    assert!(!cfg_off.incremental_epoch_rebase);
    let cfg_on = FountainConfig::default().with_incremental_epoch_rebase(true);
    assert!(cfg_on.incremental_epoch_rebase);

    let pool = ThreadPool::new(2).unwrap();

    // Workspace sizing honors `incremental_epoch_rebase` across policies
    for &(k, s) in &[(64u32, 37usize), (300u32, 41usize)] {
        let ws_full_off =
            FountainEncoder::workspace_bytes_with_policy(k, s, &cfg_off, FountainCachePolicy::Full)
                .unwrap();
        let ws_full_on =
            FountainEncoder::workspace_bytes_with_policy(k, s, &cfg_on, FountainCachePolicy::Full)
                .unwrap();
        let ws_min_off = FountainEncoder::workspace_bytes_with_policy(
            k,
            s,
            &cfg_off,
            FountainCachePolicy::Minimal,
        )
        .unwrap();
        let ws_min_on = FountainEncoder::workspace_bytes_with_policy(
            k,
            s,
            &cfg_on,
            FountainCachePolicy::Minimal,
        )
        .unwrap();
        assert!(ws_full_on > ws_full_off);
        assert!(ws_min_on >= ws_min_off);

        let srcs: Vec<Vec<u8>> = (0..k)
            .map(|i| make_packet(70_000 + u64::from(k) * 10 + u64::from(i), s))
            .collect();
        let t = FountainEncoder::domain_size_for(k);

        for &policy in &[
            FountainCachePolicy::Full,
            FountainCachePolicy::NoDfs,
            FountainCachePolicy::Minimal,
        ] {
            let mut enc_off = FountainEncoder::with_policy(k, s, &cfg_off, policy).unwrap();
            let mut enc_on = FountainEncoder::with_policy(k, s, &cfg_on, policy).unwrap();
            let mut enc_pool = FountainEncoder::with_pool(k, s, &cfg_on, policy, &pool).unwrap();
            assert!(!enc_off.incremental_epoch_rebase());
            assert!(enc_on.incremental_epoch_rebase());
            assert!(enc_pool.incremental_epoch_rebase());
            assert!(format!("{enc_on:?}").contains("incremental_epoch_rebase: true"));
            assert!(format!("{enc_off:?}").contains("incremental_epoch_rebase: false"));

            enc_off.encode_block(&srcs).unwrap();
            enc_on.encode_block(&srcs).unwrap();
            enc_pool.encode_block(&srcs).unwrap();

            // Cross Tier 1 -> Tier 2 -> Tier 3 epoch 1 -> Tier 3 epoch 2 -> Tier 3 epoch 3
            // with both single sequential emit_repair and batch emission.
            let t3_e1_start = 65_536 - t;
            let t3_e2_start = 2 * 65_536 - t;
            let t3_e3_start = 3 * 65_536 - t;
            for r_idx in (0..24u32)
                .chain((t3_e1_start - 4)..(t3_e1_start + 20))
                .chain((t3_e2_start - 4)..(t3_e2_start + 20))
                .chain((t3_e3_start - 2)..(t3_e3_start + 6))
            {
                let a = enc_off.emit_repair(r_idx).unwrap();
                let b = enc_on.emit_repair(r_idx).unwrap();
                let c = enc_pool.emit_repair(r_idx).unwrap();
                assert_eq!(a, b, "k={k} policy={policy} r_idx={r_idx}");
                assert_eq!(a, c, "k={k} policy={policy} pool r_idx={r_idx}");
            }
            // Epoch-straddling batch (starts 8 packets before Tier-3 epoch 2 boundary)
            let b_off = enc_off.emit_repair_batch(t3_e2_start - 8, 24).unwrap();
            let b_on = enc_on.emit_repair_batch(t3_e2_start - 8, 24).unwrap();
            assert_eq!(b_off, b_on);

            // Flag persists cleanly across into_shared() -> SharedFountainEncoder -> into_encoder()
            let shared = enc_on.into_shared().unwrap();
            assert!(shared.incremental_epoch_rebase());
            assert!(format!("{shared:?}").contains("incremental_epoch_rebase: true"));
            assert_eq!(
                shared.emit_repair_const(t3_e3_start + 10, None).unwrap(),
                enc_off.emit_repair(t3_e3_start + 10).unwrap()
            );
            let enc_back = shared.into_encoder();
            assert!(enc_back.incremental_epoch_rebase());
        }
    }

    // Full 65,536-packet Tier-3 epoch sweep in 256-packet batches at (K=64, S=37) exercising
    // real background incremental epoch rebase completion & buffer swap end-to-end.
    {
        let k_sw = 64u32;
        let s_sw = 37usize;
        let wire_sw = FountainEncoder::max_repair_wire_bytes(s_sw);
        let srcs_sw: Vec<Vec<u8>> = (0..k_sw)
            .map(|i| make_packet(72_000 + u64::from(i), s_sw))
            .collect();
        let mut ref_sw = FountainEncoder::with_config(k_sw, s_sw, &cfg_off).unwrap();
        let mut inc_sw = FountainEncoder::with_config(k_sw, s_sw, &cfg_on).unwrap();
        ref_sw.encode_block(&srcs_sw).unwrap();
        inc_sw.encode_block(&srcs_sw).unwrap();

        let batch = 256u32;
        let start = 65_536 - k_sw; // Tier-3 epoch 1 start
        let mut flat_ref = vec![0u8; (batch as usize) * wire_sw];
        let mut flat_inc = vec![0u8; (batch as usize) * wire_sw];
        let mut w_ref = vec![0usize; batch as usize];
        let mut w_inc = vec![0usize; batch as usize];
        for off in (0..65_536u32).step_by(batch as usize) {
            let idx = start + off;
            ref_sw
                .emit_repair_batch_flat_into(idx, batch, &mut flat_ref, 0, &mut w_ref)
                .unwrap();
            inc_sw
                .emit_repair_batch_flat_into(idx, batch, &mut flat_inc, 0, &mut w_inc)
                .unwrap();
            assert_eq!(w_ref, w_inc, "epoch sweep lengths at idx={idx}");
            assert_eq!(flat_ref, flat_inc, "epoch sweep payload at idx={idx}");
        }
        // Verify first 16 packets of Tier-3 epoch 2 immediately after swap
        let e2_start = start + 65_536;
        assert_eq!(
            ref_sw.emit_repair_batch(e2_start, 16).unwrap(),
            inc_sw.emit_repair_batch(e2_start, 16).unwrap()
        );
    }

    // Reset preservation & toggling matrix (both true-state and false-state preservation!)
    let mut enc = FountainEncoder::with_config(32, 40, &cfg_on).unwrap();
    assert!(enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::Full));

    // Failed reset (k = 0) preserves prior state & flag
    assert_eq!(enc.reset(0, 40), Err(ServalError::InvalidArgument));
    assert!(enc.incremental_epoch_rebase());
    assert_eq!(enc.source_count(), 32);

    // reset() preserves incremental_epoch_rebase == true and policy
    enc.reset(48, 36).unwrap();
    assert!(enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::Full));

    // reset_with_policy(None, NoDfs) preserves incremental_epoch_rebase == true while changing policy
    enc.reset_with_policy(48, 36, None, FountainCachePolicy::NoDfs)
        .unwrap();
    assert!(enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::NoDfs));

    // reset_with_config(&cfg_off) disables incremental_epoch_rebase while preserving NoDfs
    enc.reset_with_config(48, 36, &cfg_off).unwrap();
    assert!(!enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::NoDfs));

    // Legacy reset() and reset_with_policy(None, Full) also preserve incremental_epoch_rebase == false
    enc.reset(40, 36).unwrap();
    assert!(!enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::NoDfs));
    enc.reset_with_policy(40, 36, None, FountainCachePolicy::Full)
        .unwrap();
    assert!(!enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::Full));

    // reset_with_config(&cfg_on) re-enables incremental_epoch_rebase while preserving Full
    enc.reset_with_config(48, 36, &cfg_on).unwrap();
    assert!(enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::Full));

    // reset_with_policy(Some(&cfg_off), Minimal) updates both flag and policy atomically
    enc.reset_with_policy(48, 36, Some(&cfg_off), FountainCachePolicy::Minimal)
        .unwrap();
    assert!(!enc.incremental_epoch_rebase());
    assert_eq!(enc.cache_policy(), Ok(FountainCachePolicy::Minimal));
}

#[test]
fn mode1_f2a_random_repair_index_modes_lifetime_and_concurrent() {
    let pool = ThreadPool::new(4).unwrap();

    // Sizing helpers: invalid args return Ok(0)
    assert_eq!(
        FountainRandomRepairIndex::workspace_bytes(0, 32, RandomRepairIndexMode::Balanced).unwrap(),
        0
    );
    assert_eq!(
        FountainRandomRepairIndex::workspace_bytes(16, 0, RandomRepairIndexMode::Balanced).unwrap(),
        0
    );
    assert_eq!(
        FountainRandomRepairIndex::init_scratch_bytes(
            16,
            32,
            RandomRepairIndexMode::Balanced,
            MAX_THREADS + 1,
        )
        .unwrap(),
        0
    );
    assert_eq!(
        FountainRandomRepairIndex::emit_scratch_bytes(
            16,
            32,
            RandomRepairIndexMode::Balanced,
            MAX_THREADS + 1,
        )
        .unwrap(),
        0
    );
    assert_eq!(
        RandomRepairIndexMode::default(),
        RandomRepairIndexMode::Balanced
    );

    // Unfinalized encoder is rejected cleanly
    let unfin = FountainEncoder::new(16, 37).unwrap();
    assert_eq!(
        FountainRandomRepairIndex::new(&unfin, RandomRepairIndexMode::Balanced, None, None).err(),
        Some(ServalError::InvalidArgument)
    );

    for &k in &[16u32, 512u32] {
        let s = 37usize;
        let wire = FountainEncoder::max_repair_wire_bytes(s);
        let srcs: Vec<Vec<u8>> = (0..k)
            .map(|i| make_packet(75_000 + u64::from(k) * 100 + u64::from(i), s))
            .collect();
        let mut enc = FountainEncoder::new(k, s).unwrap();
        enc.encode_block(&srcs).unwrap();

        let probe_indices = [0u32, 17, 250, 1_000, 70_000, 500_000, 10_000_000];
        let refs: Vec<Vec<u8>> = probe_indices
            .iter()
            .map(|&r| enc.emit_repair_const(r, None).unwrap())
            .collect();

        for &mode in &[
            RandomRepairIndexMode::Balanced,
            RandomRepairIndexMode::Fast,
            RandomRepairIndexMode::Compact,
        ] {
            let ws_len = FountainRandomRepairIndex::workspace_bytes(k, s, mode).unwrap();
            let init_len = FountainRandomRepairIndex::init_scratch_bytes(k, s, mode, 1).unwrap();
            let emit_len = FountainRandomRepairIndex::emit_scratch_bytes(k, s, mode, 1).unwrap();
            let emit_mt_len =
                FountainRandomRepairIndex::emit_scratch_bytes(k, s, mode, pool.num_threads())
                    .unwrap();
            assert!(ws_len > 0 && init_len > 0 && emit_len > 0 && emit_mt_len >= emit_len);

            // Undersized init scratch (0 B and exact - 1) -> WorkspaceTooSmall
            let mut short_init = vec![0u8; init_len - 1];
            assert_eq!(
                FountainRandomRepairIndex::new(&enc, mode, None, Some(&mut [])).err(),
                Some(ServalError::WorkspaceTooSmall)
            );
            assert_eq!(
                FountainRandomRepairIndex::new(&enc, mode, None, Some(&mut short_init)).err(),
                Some(ServalError::WorkspaceTooSmall)
            );

            // Exact-fit init scratch succeeds; getters & Debug match
            let mut init_sc = vec![0u8; init_len];
            let idx = FountainRandomRepairIndex::new(&enc, mode, None, Some(&mut init_sc)).unwrap();
            assert_eq!(idx.source_count(), k);
            assert_eq!(idx.domain_size(), FountainEncoder::domain_size_for(k));
            assert_eq!(idx.packet_bytes(), s);
            assert_eq!(idx.mode(), Ok(mode));
            assert!(format!("{idx:?}").contains(mode.name()));

            // Error checks on emit_repair_into / emit_repair
            let mut out = vec![0u8; wire];
            let max_r = FountainEncoder::max_repair_count(k);
            assert_eq!(
                idx.emit_repair_into(max_r, &mut out, None, None),
                Err(ServalError::CapacityExceeded)
            );
            assert_eq!(
                idx.emit_repair(max_r, None, None),
                Err(ServalError::CapacityExceeded)
            );
            let mut too_small = vec![0u8; s - 1];
            assert_eq!(
                idx.emit_repair_into(0, &mut too_small, None, None),
                Err(ServalError::InvalidSize)
            );
            let mut short_emit = vec![0u8; emit_len - 1];
            assert_eq!(
                idx.emit_repair_into(0, &mut out, None, Some(&mut [])),
                Err(ServalError::WorkspaceTooSmall)
            );
            assert_eq!(
                idx.emit_repair_into(0, &mut out, None, Some(&mut short_emit)),
                Err(ServalError::WorkspaceTooSmall)
            );

            // Exact-fit scratch & auto scratch match enc.emit_repair_const bit-exact across all tiers!
            let mut emit_sc = vec![0u8; emit_len];
            for (&r_idx, expected) in probe_indices.iter().zip(refs.iter()) {
                let w = idx
                    .emit_repair_into(r_idx, &mut out, None, Some(&mut emit_sc))
                    .unwrap();
                assert_eq!(w, expected.len());
                assert_eq!(&out[..w], expected.as_slice());
                let owned = idx.emit_repair(r_idx, None, None).unwrap();
                assert_eq!(owned, *expected);
            }

            // Barrier-synchronized concurrent 8-thread read-only emission via Sync `&idx` while
            // `&enc` stays immutably borrowed on the parent thread.
            let barrier = Barrier::new(9);
            thread::scope(|scope| {
                for tid in 0..8usize {
                    let idx_ref = &idx;
                    let pl = &pool;
                    let refs_ref = &refs;
                    let bar = &barrier;
                    scope.spawn(move || {
                        let use_pool = if tid % 2 == 0 { Some(pl) } else { None };
                        let sc_cap = if use_pool.is_some() {
                            emit_mt_len
                        } else {
                            emit_len
                        };
                        let mut local_sc = vec![0u8; sc_cap];
                        let mut local_out = vec![0u8; wire];
                        bar.wait();
                        for (j, (&r_idx, expected)) in
                            probe_indices.iter().zip(refs_ref.iter()).enumerate()
                        {
                            if (tid + j) % 2 == 0 {
                                let w = idx_ref
                                    .emit_repair_into(
                                        r_idx,
                                        &mut local_out,
                                        use_pool,
                                        Some(&mut local_sc),
                                    )
                                    .unwrap();
                                assert_eq!(&local_out[..w], expected.as_slice());
                            } else {
                                let got = idx_ref.emit_repair(r_idx, use_pool, None).unwrap();
                                assert_eq!(got, *expected);
                            }
                        }
                    });
                }
                // Release all 8 workers and parent simultaneously so const reads overlap!
                barrier.wait();
                assert_eq!(enc.source_count(), k);
                assert_eq!(
                    enc.emit_repair_const(probe_indices[0], None).unwrap(),
                    refs[0]
                );
            });
            drop(idx);
        }

        // After all indices are dropped, mutable operations on `enc` resume cleanly!
        assert_eq!(enc.emit_repair(0).unwrap(), refs[0]);

        // Also construct via from_shared(&SharedFountainEncoder) and verify barrier-synced emits
        let shared = enc.into_shared().unwrap();
        let sh_idx = FountainRandomRepairIndex::from_shared(
            &shared,
            RandomRepairIndexMode::Fast,
            Some(&pool),
            None,
        )
        .unwrap();
        assert_eq!(sh_idx.mode(), Ok(RandomRepairIndexMode::Fast));
        let sh_bar = Barrier::new(4);
        thread::scope(|scope| {
            for tid in 0..4usize {
                let r = &sh_idx;
                let expected = &refs[tid % refs.len()];
                let r_idx = probe_indices[tid % probe_indices.len()];
                let bar = &sh_bar;
                scope.spawn(move || {
                    bar.wait();
                    assert_eq!(r.emit_repair(r_idx, None, None).unwrap(), *expected);
                });
            }
        });
        drop(sh_idx);
        let mut enc_again = shared.into_encoder();
        enc_again.reset(8, 32).unwrap();
        assert_eq!(enc_again.source_count(), 8);
    }
}

#[test]
fn mode1_74a_verify_extra_packet_consistency_corruption_and_precedence() {
    let cfg = FountainConfig::default();
    let pool = ThreadPool::new(3).unwrap();

    // Scratch sizing boundary checks
    assert_eq!(
        FountainDecoder::verify_extra_scratch_bytes(0, 32, &cfg, 1).unwrap(),
        0
    );
    assert_eq!(
        FountainDecoder::verify_extra_scratch_bytes(16, 0, &cfg, 1).unwrap(),
        0
    );
    assert_eq!(
        FountainDecoder::verify_extra_scratch_bytes(16, 32, &cfg, MAX_THREADS + 1).unwrap(),
        0
    );
    let bad_cfg = FountainConfig::default().with_threads(MAX_THREADS + 1);
    assert_eq!(
        FountainDecoder::verify_extra_scratch_bytes(16, 32, &bad_cfg, 1).unwrap(),
        0
    );

    // Non-power-of-two K = 15 (T = 16) so u32::MAX is strictly out of range (CapacityExceeded)!
    let k = 15u32;
    let s = 37usize;
    let srcs: Vec<Vec<u8>> = (0..k)
        .map(|i| make_packet(80_000 + u64::from(i), s))
        .collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();

    let sc_1t_len = FountainDecoder::verify_extra_scratch_bytes(k, s, &cfg, 1).unwrap();
    let sc_mt_len =
        FountainDecoder::verify_extra_scratch_bytes(k, s, &cfg, pool.num_threads()).unwrap();
    assert!(sc_1t_len > 0 && sc_mt_len >= sc_1t_len);

    // 1. Strict native preflight error precedence:
    //    NeedMorePackets -> CapacityExceeded -> DuplicatePacket -> InvalidSize -> WorkspaceTooSmall
    let mut dec = FountainDecoder::new(k, s).unwrap();
    for i in 0..10u32 {
        dec.add_packet(i, &srcs[i as usize]).unwrap();
    }
    assert!(!dec.can_decode());
    // NeedMorePackets precedes BOTH CapacityExceeded and DuplicatePacket
    assert_eq!(
        dec.verify_extra_packet(u32::MAX, &[], None, Some(&mut [])),
        Err(ServalError::NeedMorePackets)
    );
    assert_eq!(
        dec.verify_extra_packet(0, &[], None, Some(&mut [])),
        Err(ServalError::NeedMorePackets)
    );

    // Fill remaining 5 slots with repairs 0..5 so can_decode() becomes true
    for r in 0..5u32 {
        let pid = FountainEncoder::repair_packet_id(k, r).unwrap();
        let pkt = enc.emit_repair(r).unwrap();
        dec.add_packet(pid, &pkt).unwrap();
    }
    assert!(dec.can_decode());
    let rx_before = dec.received_count();
    let src_before = dec.received_source_count();
    let rep_before = dec.received_repair_count();

    // Out-of-range packet_id -> CapacityExceeded (before empty data / empty scratch!)
    assert_eq!(
        dec.verify_extra_packet(u32::MAX, &[], None, Some(&mut [])),
        Err(ServalError::CapacityExceeded)
    );
    // Already-present canonical source & retained repair -> DuplicatePacket (before empty data/scratch!)
    assert_eq!(
        dec.verify_extra_packet(0, &[], None, Some(&mut [])),
        Err(ServalError::DuplicatePacket)
    );
    assert_eq!(
        dec.verify_extra_packet(
            FountainEncoder::repair_packet_id(k, 0).unwrap(),
            &[],
            None,
            Some(&mut []),
        ),
        Err(ServalError::DuplicatePacket)
    );
    // Distinct valid packet_id with invalid length -> InvalidSize (before empty scratch!)
    let extra_t1_pid = FountainEncoder::repair_packet_id(k, 10).unwrap();
    let extra_t2_pid = FountainEncoder::repair_packet_id(k, 300).unwrap();
    let extra_t3_pid = FountainEncoder::repair_packet_id(k, 80_000).unwrap();
    assert_eq!(
        dec.verify_extra_packet(extra_t1_pid, &[], None, Some(&mut [])),
        Err(ServalError::InvalidSize)
    );
    assert_eq!(
        dec.verify_extra_packet(extra_t1_pid, &vec![0u8; s - 1], None, Some(&mut [])),
        Err(ServalError::InvalidSize)
    );
    // Odd S = 37: Tier-2 repair requires align_up(37, 4) = 40 B, so 37 B -> InvalidSize
    assert_eq!(
        dec.verify_extra_packet(extra_t2_pid, &vec![0u8; s], None, Some(&mut [])),
        Err(ServalError::InvalidSize)
    );

    // Undersized external scratch (0 B and exact - 1) -> WorkspaceTooSmall
    let extra_t1 = enc.emit_repair(10).unwrap();
    let extra_t2 = enc.emit_repair(300).unwrap();
    let extra_t3 = enc.emit_repair(80_000).unwrap();
    let mut short_sc = vec![0u8; sc_1t_len - 1];
    assert_eq!(
        dec.verify_extra_packet(extra_t1_pid, &extra_t1, None, Some(&mut [])),
        Err(ServalError::WorkspaceTooSmall)
    );
    assert_eq!(
        dec.verify_extra_packet(extra_t1_pid, &extra_t1, None, Some(&mut short_sc)),
        Err(ServalError::WorkspaceTooSmall)
    );

    // 2. Consistent Ok(true) and deterministic 1-bit flip Ok(false) across missing source + T1/T2/T3
    let mut exact_1t = vec![0u8; sc_1t_len];
    let mut exact_mt = vec![0u8; sc_mt_len];
    for &(pid, ref pkt) in &[
        (12u32, srcs[12].clone()), // missing systematic source packet
        (extra_t1_pid, extra_t1),
        (extra_t2_pid, extra_t2),
        (extra_t3_pid, extra_t3),
    ] {
        assert_eq!(
            dec.verify_extra_packet(pid, pkt, None, Some(&mut exact_1t)),
            Ok(true)
        );
        assert_eq!(
            dec.verify_extra_packet(pid, pkt, Some(&pool), Some(&mut exact_mt)),
            Ok(true)
        );
        for &(byte_pos, bit_mask) in &[(0usize, 0x01u8), (s / 2, 0x08u8), (s - 1, 0x80u8)] {
            let mut corrupted = pkt.clone();
            corrupted[byte_pos] ^= bit_mask;
            assert_eq!(
                dec.verify_extra_packet(pid, &corrupted, None, Some(&mut exact_1t)),
                Ok(false),
                "pid={pid} byte_pos={byte_pos} mask={bit_mask:#x}"
            );
        }
    }

    // Decoder state is completely untouched by verify_extra_packet and still decodes bit-exact
    assert_eq!(dec.received_count(), rx_before);
    assert_eq!(dec.received_source_count(), src_before);
    assert_eq!(dec.received_repair_count(), rep_before);
    assert_eq!(dec.decode().unwrap(), srcs);

    // 3. Canonical physical-K displaced surplus repair arrival-order invariance:
    //    Compare BOTH arrival orders:
    //      Order A: K repairs 0..K -> src 0 (displaces highest-coord repair K-1)
    //      Order B: src 0 -> K repairs 0..K (repairs 0..K-1 fill basis, repair K-1 is surplus)
    //    In BOTH orders, repair K-1 MUST be accepted as a distinct (K+1)-th verification point
    //    (Ok(true) on valid, Ok(false) on 1-bit flip) while resident repair 0 -> DuplicatePacket!
    let repairs: Vec<(u32, Vec<u8>)> = (0..k)
        .map(|r| {
            (
                FountainEncoder::repair_packet_id(k, r).unwrap(),
                enc.emit_repair(r).unwrap(),
            )
        })
        .collect();
    let (displaced_pid, ref displaced_pkt) = repairs[(k - 1) as usize];
    let mut bad_displaced = displaced_pkt.clone();
    bad_displaced[0] ^= 0x01;

    for order in 0..2 {
        dec.reset(k, s).unwrap();
        if order == 0 {
            for (pid, pkt) in &repairs {
                dec.add_packet(*pid, pkt).unwrap();
            }
            dec.add_packet(0, &srcs[0]).unwrap();
        } else {
            dec.add_packet(0, &srcs[0]).unwrap();
            for (pid, pkt) in &repairs {
                dec.add_packet(*pid, pkt).unwrap();
            }
        }
        assert_eq!(
            dec.verify_extra_packet(displaced_pid, displaced_pkt, None, None),
            Ok(true),
            "order {order}: valid displaced surplus repair"
        );
        assert_eq!(
            dec.verify_extra_packet(displaced_pid, &bad_displaced, None, None),
            Ok(false),
            "order {order}: corrupted displaced surplus repair"
        );
        assert_eq!(
            dec.verify_extra_packet(repairs[0].0, &repairs[0].1, None, None),
            Err(ServalError::DuplicatePacket),
            "order {order}: resident repair 0 must remain DuplicatePacket"
        );
    }

    // 4. Post-decode_block & post-decode_block_flat_into verify_extra_packet contract, plus
    //    clean-empty NeedMorePackets after a failed one-shot decode_block!
    let mut blk_ids = Vec::new();
    let mut blk_pkts = Vec::new();
    for i in 0..10u32 {
        blk_ids.push(i);
        blk_pkts.push(srcs[i as usize].clone());
    }
    for &(pid, ref pkt) in repairs.iter().take(5) {
        blk_ids.push(pid);
        blk_pkts.push(pkt.clone());
    }
    let decoded_blk = dec.decode_block(&blk_ids, &blk_pkts).unwrap();
    assert_eq!(decoded_blk, srcs);
    assert_eq!(
        dec.verify_extra_packet(displaced_pid, displaced_pkt, None, None),
        Ok(true)
    );
    assert_eq!(
        dec.verify_extra_packet(displaced_pid, &bad_displaced, None, None),
        Ok(false)
    );

    let wire = FountainEncoder::max_repair_wire_bytes(s);
    let mut flat_in = vec![0u8; blk_pkts.len() * wire];
    let mut flat_lens = vec![0usize; blk_pkts.len()];
    for (i, p) in blk_pkts.iter().enumerate() {
        flat_in[i * wire..i * wire + p.len()].copy_from_slice(p);
        flat_lens[i] = p.len();
    }
    let mut flat_out = vec![0u8; (k as usize) * s];
    dec.decode_block_flat_into(&blk_ids, &flat_in, 0, Some(&flat_lens), &mut flat_out, 0)
        .unwrap();
    assert_eq!(
        dec.verify_extra_packet(displaced_pid, displaced_pkt, None, None),
        Ok(true)
    );
    assert_eq!(
        dec.verify_extra_packet(displaced_pid, &bad_displaced, None, None),
        Ok(false)
    );

    // Failed one-shot decode_block resets decoder cleanly to empty -> verify_extra_packet returns NeedMorePackets
    assert_eq!(
        dec.decode_block(&blk_ids[..3], &blk_pkts[..3]),
        Err(ServalError::NeedMorePackets)
    );
    assert_eq!(
        dec.verify_extra_packet(displaced_pid, displaced_pkt, None, None),
        Err(ServalError::NeedMorePackets)
    );
}

#[test]
fn mode1_75a_decode_plan_multi_stripe_nullable_and_concurrent() {
    let cfg = FountainConfig::default();
    let pool = ThreadPool::new(4).unwrap();

    // Sizing helpers: invalid args return Ok(0)
    assert_eq!(
        FountainDecodePlan::workspace_bytes(0, &[0], &cfg).unwrap(),
        0
    );
    assert_eq!(
        FountainDecodePlan::workspace_bytes(4, &[], &cfg).unwrap(),
        0
    );
    assert_eq!(
        FountainDecodePlan::workspace_bytes(4, &[0, 1, 2, 2], &cfg).unwrap(),
        0
    );
    assert_eq!(
        FountainDecodePlan::init_scratch_bytes(4, &[0, 1, 2, 3], &cfg, MAX_THREADS + 1).unwrap(),
        0
    );
    assert_eq!(
        FountainDecodePlan::stripe_scratch_bytes(0, 32, 4, &cfg, 1).unwrap(),
        0
    );
    assert_eq!(
        FountainDecodePlan::stripe_scratch_bytes(4, 0, 4, &cfg, 1).unwrap(),
        0
    );
    assert_eq!(
        FountainDecodePlan::stripe_scratch_bytes(4, 32, 4, &cfg, MAX_THREADS + 1).unwrap(),
        0
    );

    // Constructor error precedence
    assert_eq!(
        FountainDecodePlan::new(0, &[0], &cfg, None, None).err(),
        Some(ServalError::InvalidArgument)
    );
    assert_eq!(
        FountainDecodePlan::new(4, &[], &cfg, None, None).err(),
        Some(ServalError::NeedMorePackets)
    );
    assert_eq!(
        FountainDecodePlan::new(4, &[0, 1, 2, 2], &cfg, None, None).err(),
        Some(ServalError::DuplicatePacket)
    );
    // K = 3 (T = 4): u32::MAX exceeds max valid packet_id (u32::MAX - 1) -> CapacityExceeded
    assert_eq!(
        FountainDecodePlan::new(3, &[0, 1, u32::MAX], &cfg, None, None).err(),
        Some(ServalError::CapacityExceeded)
    );

    // Zero-loss plan check
    let zero_ids: Vec<u32> = (0..8).collect();
    let zero_ws = FountainDecodePlan::workspace_bytes(8, &zero_ids, &cfg).unwrap();
    let zero_init = FountainDecodePlan::init_scratch_bytes(8, &zero_ids, &cfg, 1).unwrap();
    assert!(zero_ws > 0 && zero_init > 0);
    let mut short_init = vec![0u8; zero_init - 1];
    assert_eq!(
        FountainDecodePlan::new(8, &zero_ids, &cfg, None, Some(&mut [])).err(),
        Some(ServalError::WorkspaceTooSmall)
    );
    assert_eq!(
        FountainDecodePlan::new(8, &zero_ids, &cfg, None, Some(&mut short_init)).err(),
        Some(ServalError::WorkspaceTooSmall)
    );
    let mut exact_init = vec![0u8; zero_init];
    let zero_plan =
        FountainDecodePlan::new(8, &zero_ids, &cfg, None, Some(&mut exact_init)).unwrap();
    assert_eq!(zero_plan.source_count(), 8);
    assert_eq!(zero_plan.domain_size(), 8);
    assert_eq!(zero_plan.input_packet_count(), 8);
    assert_eq!(zero_plan.lost_source_count(), 0);
    assert_eq!(zero_plan.active_tier(), Some(Tier::Tier8));
    assert_eq!(zero_plan.plan_stripe_scratch_bytes(0, 1), 0);
    assert_eq!(zero_plan.plan_stripe_scratch_bytes(32, MAX_THREADS + 1), 0);

    // Multi-tier, multi-stripe plan at K = 65 (> 64 exercises heap scatter + Tier 1/2/3 + surplus!)
    let k = 65u32;
    let mut ids = Vec::new();
    let mut surviving = vec![false; k as usize];
    for i in 0..k {
        if i % 3 != 0 {
            ids.push(i);
            surviving[i as usize] = true;
        }
    }
    let lost_count = surviving.iter().filter(|&&present| !present).count();
    let mut repair_indices = Vec::new();
    // Mix dense Tier-1/2 repairs + sparse Tier-3 repairs + 2 surplus packets
    for j in 0..(lost_count as u32) {
        repair_indices.push(j);
    }
    repair_indices[lost_count - 1] = 80_000; // Tier 3 sparse
    repair_indices.push(80_001); // surplus 1
    repair_indices.push(80_002); // surplus 2
    for &r_idx in &repair_indices {
        ids.push(FountainEncoder::repair_packet_id(k, r_idx).unwrap());
    }

    let plan = FountainDecodePlan::new(k, &ids, &cfg, Some(&pool), None).unwrap();
    assert_eq!(plan.source_count(), k);
    assert_eq!(plan.domain_size(), 128);
    assert_eq!(plan.input_packet_count() as usize, ids.len());
    assert_eq!(plan.lost_source_count() as usize, lost_count);
    assert_eq!(plan.active_tier(), Some(Tier::Tier32));
    assert!(format!("{plan:?}").contains("FountainDecodePlan"));

    // Also verify Regime B/C hybrid plan reports non-zero dense AND sparse decomposition counts
    // matching FountainDecodeStats exactly when Regime A is disabled (dense_block_min_packets = 4).
    let cfg_bc = FountainConfig::default()
        .with_direct_cauchy_max_erasures(0)
        .with_residual_fastpath_max_erasures(0)
        .with_dense_block_min_packets(4);
    let plan_bc = FountainDecodePlan::new(k, &ids, &cfg_bc, None, None).unwrap();
    assert!(plan_bc.dense_block_count() > 0);
    assert!(plan_bc.sparse_repair_count() > 0);

    let make_stripe = |seed_base: u64, s: usize| -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let srcs: Vec<Vec<u8>> = (0..k)
            .map(|i| make_packet(seed_base + u64::from(i), s))
            .collect();
        let mut enc = FountainEncoder::new(k, s).unwrap();
        enc.encode_block(&srcs).unwrap();
        let mut pkts = Vec::with_capacity(ids.len());
        for &pid in &ids {
            if pid < k {
                pkts.push(srcs[pid as usize].clone());
            } else {
                pkts.push(enc.emit_repair(pid - k).unwrap());
            }
        }
        (srcs, pkts)
    };

    // Validate sizing bound, error checks, SingleProjectionProbe, nullable surviving outputs,
    // and flat strided decode on S = 37
    let s = 37usize;
    let wire_max = FountainEncoder::max_repair_wire_bytes(s);
    let generic_sc =
        FountainDecodePlan::stripe_scratch_bytes(k, s, ids.len() as u32, &cfg, 1).unwrap();
    let tight_sc = plan.plan_stripe_scratch_bytes(s, 1);
    assert!(tight_sc > 0 && tight_sc <= generic_sc);

    let (srcs, pkts) = make_stripe(85_000, s);
    let mut short_sc = vec![0u8; tight_sc - 1];
    assert_eq!(
        plan.decode_stripe(s, &pkts, None, Some(&mut [])).err(),
        Some(ServalError::WorkspaceTooSmall)
    );
    assert_eq!(
        plan.decode_stripe(s, &pkts, None, Some(&mut short_sc))
            .err(),
        Some(ServalError::WorkspaceTooSmall)
    );
    assert_eq!(
        plan.decode_stripe(0, &pkts, None, None).err(),
        Some(ServalError::InvalidSize)
    );
    assert_eq!(
        plan.decode_stripe(s, &pkts[..pkts.len() - 1], None, None)
            .err(),
        Some(ServalError::InvalidSize)
    );
    // Odd S = 37: Tier-3 repair requires align_up(37, 4) = 40 B, so truncating it to 37 B -> InvalidSize
    // BEFORE scratch validation (both scratch=None and undersized Some(&mut []) must return InvalidSize!).
    let mut bad_tier3_pkts = pkts.clone();
    let last_idx = bad_tier3_pkts.len() - 1;
    assert_eq!(bad_tier3_pkts[last_idx].len(), wire_max);
    bad_tier3_pkts[last_idx].truncate(s);
    assert_eq!(
        plan.decode_stripe(s, &bad_tier3_pkts, None, None).err(),
        Some(ServalError::InvalidSize)
    );
    assert_eq!(
        plan.decode_stripe(s, &bad_tier3_pkts, None, Some(&mut []))
            .err(),
        Some(ServalError::InvalidSize)
    );
    // Also verify Regime B/C hybrid plan decodes bit-exact and matches plan getters == decode stats!
    let (bc_rows, bc_stats) = plan_bc.decode_stripe(s, &pkts, None, None).unwrap();
    assert_eq!(bc_rows, srcs);
    assert_eq!(plan_bc.dense_block_count(), bc_stats.dense_block_count);
    assert_eq!(plan_bc.sparse_repair_count(), bc_stats.sparse_repair_count);

    // SingleProjectionProbe across decode_stripe, decode_stripe_into, decode_stripe_missing_into
    let mut exact_sc = vec![0u8; tight_sc];
    {
        let probes: Vec<SingleProjectionProbe> = pkts
            .iter()
            .cloned()
            .map(SingleProjectionProbe::new)
            .collect();
        let (decoded, st) = plan
            .decode_stripe(s, &probes, None, Some(&mut exact_sc))
            .unwrap();
        assert_eq!(decoded, srcs);
        assert_eq!(st.lost_source_count as usize, lost_count);
        for p in &probes {
            assert_eq!(p.calls.get(), 1);
        }
    }
    {
        let probes: Vec<SingleProjectionProbe> = pkts
            .iter()
            .cloned()
            .map(SingleProjectionProbe::new)
            .collect();
        let mut out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0xEEu8; s]).collect();
        let mut out_refs: Vec<&mut [u8]> = out_vecs.iter_mut().map(Vec::as_mut_slice).collect();
        plan.decode_stripe_into(s, &probes, &mut out_refs, None, Some(&mut exact_sc))
            .unwrap();
        assert_eq!(out_vecs, srcs);
        for p in &probes {
            assert_eq!(p.calls.get(), 1);
        }
    }
    {
        // Nullable surviving slots: pass None for surviving sources, verify sentinel untouched!
        let probes: Vec<SingleProjectionProbe> = pkts
            .iter()
            .cloned()
            .map(SingleProjectionProbe::new)
            .collect();
        let mut out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0xAAu8; s]).collect();
        {
            let mut opts: Vec<Option<&mut [u8]>> = out_vecs
                .iter_mut()
                .enumerate()
                .map(|(i, v)| {
                    if surviving[i] {
                        None
                    } else {
                        Some(v.as_mut_slice())
                    }
                })
                .collect();
            plan.decode_stripe_missing_into(s, &probes, &mut opts, None, Some(&mut exact_sc))
                .unwrap();
        }
        for (i, row) in out_vecs.iter().enumerate() {
            if surviving[i] {
                assert!(row.iter().all(|&b| b == 0xAA), "surviving slot {i} mutated");
            } else {
                assert_eq!(*row, srcs[i], "lost slot {i} mismatch");
            }
        }
        for p in &probes {
            assert_eq!(p.calls.get(), 1);
        }

        // Setting a LOST slot (slot 0) to None MUST return Err(InvalidArgument) BEFORE scratch
        // validation (both with scratch=None and undersized Some(&mut []) / short_sc!).
        let mut bad_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
        for sc_opt in [None, Some(&mut [][..]), Some(short_sc.as_mut_slice())] {
            let mut bad_opts: Vec<Option<&mut [u8]>> = bad_vecs
                .iter_mut()
                .enumerate()
                .map(|(i, v)| if i == 0 { None } else { Some(v.as_mut_slice()) })
                .collect();
            assert_eq!(
                plan.decode_stripe_missing_into(s, &pkts, &mut bad_opts, None, sc_opt)
                    .err(),
                Some(ServalError::InvalidArgument)
            );
        }
    }

    // Flat strided decode (both explicit packet_lens and canonical packet_lens = None)
    let in_stride = wire_max + 17;
    let out_stride = s + 13;
    let mut flat_in = vec![0xCCu8; pkts.len() * in_stride];
    let mut flat_lens = vec![0usize; pkts.len()];
    for (i, p) in pkts.iter().enumerate() {
        flat_in[i * in_stride..i * in_stride + p.len()].copy_from_slice(p);
        flat_lens[i] = p.len();
    }
    let mut flat_out = vec![0xDDu8; (k as usize) * out_stride];
    assert_eq!(
        plan.decode_stripe_flat_into(
            s,
            &flat_in,
            in_stride,
            Some(&flat_lens[..flat_lens.len() - 1]),
            &mut flat_out,
            out_stride,
            None,
            None,
        )
        .err(),
        Some(ServalError::InvalidArgument)
    );
    assert_eq!(
        plan.decode_stripe_flat_into(
            s,
            &flat_in,
            in_stride,
            Some(&flat_lens),
            &mut vec![0u8; s],
            out_stride,
            None,
            None,
        )
        .err(),
        Some(ServalError::InvalidSize)
    );
    for lens_opt in [Some(flat_lens.as_slice()), None] {
        flat_out.fill(0xDD);
        let st = plan
            .decode_stripe_flat_into(
                s,
                &flat_in,
                in_stride,
                lens_opt,
                &mut flat_out,
                out_stride,
                None,
                Some(&mut exact_sc),
            )
            .unwrap();
        assert_eq!(st.lost_source_count as usize, lost_count);
        for i in 0..(k as usize) {
            assert_eq!(
                &flat_out[i * out_stride..i * out_stride + s],
                srcs[i].as_slice()
            );
            // Stride padding untouched
            assert!(flat_out[i * out_stride + s..(i + 1) * out_stride]
                .iter()
                .all(|&b| b == 0xDD));
        }
    }

    // Barrier-synchronized concurrent 8-thread multi-stripe decode across 8 DISTINCT packet sizes
    // sharing ONE immutable FountainDecodePlan!
    let sizes = [19usize, 37, 64, 129, 256, 333, 512, 1025];
    let stripes: Vec<(usize, Vec<Vec<u8>>, Vec<Vec<u8>>)> = sizes
        .iter()
        .enumerate()
        .map(|(t, &sz)| {
            let (st_srcs, st_pkts) = make_stripe(90_000 + (t as u64) * 1000, sz);
            (sz, st_srcs, st_pkts)
        })
        .collect();

    let bar = Barrier::new(8);
    thread::scope(|scope| {
        for (tid, (sz, st_srcs, st_pkts)) in stripes.iter().enumerate() {
            let plan_ref = &plan;
            let pl = &pool;
            let surv = &surviving;
            let bar_ref = &bar;
            scope.spawn(move || {
                let sz = *sz;
                let use_pool = if tid % 2 == 0 { Some(pl) } else { None };
                let t_budget = use_pool.map_or(1, ThreadPool::num_threads);
                let mut sc = vec![0u8; plan_ref.plan_stripe_scratch_bytes(sz, t_budget)];
                match tid % 4 {
                    0 => {
                        bar_ref.wait();
                        let (dec, st) = plan_ref
                            .decode_stripe(sz, st_pkts, use_pool, Some(&mut sc))
                            .unwrap();
                        assert_eq!(dec, *st_srcs);
                        assert_eq!(st.lost_source_count as usize, lost_count);
                    }
                    1 => {
                        let mut out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; sz]).collect();
                        let mut out_refs: Vec<&mut [u8]> =
                            out_vecs.iter_mut().map(Vec::as_mut_slice).collect();
                        bar_ref.wait();
                        plan_ref
                            .decode_stripe_into(sz, st_pkts, &mut out_refs, use_pool, Some(&mut sc))
                            .unwrap();
                        assert_eq!(out_vecs, *st_srcs);
                    }
                    2 => {
                        let mut out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0xBBu8; sz]).collect();
                        {
                            let mut opts: Vec<Option<&mut [u8]>> = out_vecs
                                .iter_mut()
                                .enumerate()
                                .map(|(i, v)| {
                                    if surv[i] {
                                        None
                                    } else {
                                        Some(v.as_mut_slice())
                                    }
                                })
                                .collect();
                            bar_ref.wait();
                            plan_ref
                                .decode_stripe_missing_into(sz, st_pkts, &mut opts, use_pool, None)
                                .unwrap();
                        }
                        for (i, row) in out_vecs.iter().enumerate() {
                            if surv[i] {
                                assert!(row.iter().all(|&b| b == 0xBB));
                            } else {
                                assert_eq!(*row, st_srcs[i]);
                            }
                        }
                    }
                    _ => {
                        let wm = FountainEncoder::max_repair_wire_bytes(sz);
                        let mut fin = vec![0u8; st_pkts.len() * wm];
                        for (i, p) in st_pkts.iter().enumerate() {
                            fin[i * wm..i * wm + p.len()].copy_from_slice(p);
                        }
                        let mut fout = vec![0u8; (k as usize) * sz];
                        bar_ref.wait();
                        plan_ref
                            .decode_stripe_flat_into(
                                sz,
                                &fin,
                                0,
                                None,
                                &mut fout,
                                0,
                                use_pool,
                                Some(&mut sc),
                            )
                            .unwrap();
                        for i in 0..(k as usize) {
                            assert_eq!(&fout[i * sz..(i + 1) * sz], st_srcs[i].as_slice());
                        }
                    }
                }
            });
        }
    });

    // Mixed plan with > 1,024 input packets (PlanWireMask::Heap): verify valid decode AND
    // exact InvalidSize-before-WorkspaceTooSmall precedence on odd S = 37 unpadded Tier-3 repair!
    let k_heap = 1025u32;
    let s_heap = 37usize;
    let srcs_heap: Vec<Vec<u8>> = (0..k_heap)
        .map(|i| make_packet(99_000 + u64::from(i), s_heap))
        .collect();
    let mut enc_heap = FountainEncoder::new(k_heap, s_heap).unwrap();
    enc_heap.encode_block(&srcs_heap).unwrap();
    let mut heap_ids: Vec<u32> = (1..k_heap).collect();
    heap_ids.push(FountainEncoder::repair_packet_id(k_heap, 80_000).unwrap());
    let mut heap_pkts: Vec<Vec<u8>> = (1..k_heap).map(|i| srcs_heap[i as usize].clone()).collect();
    heap_pkts.push(enc_heap.emit_repair(80_000).unwrap());

    let heap_plan = FountainDecodePlan::new(k_heap, &heap_ids, &cfg, None, None).unwrap();
    let (heap_dec, heap_st) = heap_plan
        .decode_stripe(s_heap, &heap_pkts, None, None)
        .unwrap();
    assert_eq!(heap_dec, srcs_heap);
    assert_eq!(heap_st.lost_source_count, 1);

    let mut bad_heap_pkts = heap_pkts;
    bad_heap_pkts.last_mut().unwrap().truncate(s_heap);
    assert_eq!(
        heap_plan
            .decode_stripe(s_heap, &bad_heap_pkts, None, Some(&mut []))
            .err(),
        Some(ServalError::InvalidSize)
    );
}
