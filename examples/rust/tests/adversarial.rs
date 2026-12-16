// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::Arc;
use std::thread;

use serval::{
    abi_version, active_isa, active_isa_name, check_abi, has_forced_isa, host_max_isa,
    host_max_isa_name, isa_supported, stream_repair_wire_bytes, version, IsaLevel, RepairHeader,
    ServalError, StreamChunkSchedule, StreamCompactFrame, StreamConfig, StreamDecoder,
    StreamEncoder, StreamFrame, StreamParityField, StreamRelativeFrame, StreamShortFrame,
    ThreadPool, EXPECTED_C_ABI_VERSION, MAX_THREADS, STREAM_FRAME_COMPACT_MAX_BYTES,
    STREAM_FRAME_COMPACT_MIN_BYTES, STREAM_FRAME_RELATIVE_FULL_GF16_BYTES,
    STREAM_FRAME_RELATIVE_FULL_GF32_BYTES, STREAM_FRAME_RELATIVE_MAX_SPAN,
    STREAM_FRAME_RELATIVE_SOURCE_BYTES, STREAM_FRAME_RELATIVE_TINY_GF16_BYTES,
    STREAM_FRAME_SHORT_MAX_BYTES, STREAM_FRAME_SHORT_MIN_BYTES,
    STREAM_FRAME_SHORT_MIN_REPAIR_BYTES, STREAM_HEADER_RELATIVE_GF16_BYTES,
    STREAM_HEADER_RELATIVE_GF32_BYTES, STREAM_HEADER_RELATIVE_MAX_SPAN, STREAM_MAX_WINDOW,
    STREAM_MIN_WINDOW, STREAM_REPAIR_FLAG_GF32,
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
    // Mutable Serval streaming handles MUST NOT implement Sync
    assert!(!SyncProbe::<StreamEncoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamDecoder>::IS_SYNC);
    // Shared thread pool handle MUST implement Sync
    assert!(SyncProbe::<ThreadPool>::IS_SYNC);
};

#[test]
fn compile_time_send_and_not_sync() {
    let () = CHECK_SYNC_TRAITS;
    assert!(SyncProbe::<u32>::IS_SYNC);
    assert!(!SyncProbe::<StreamEncoder>::IS_SYNC);
    assert!(!SyncProbe::<StreamDecoder>::IS_SYNC);
    assert!(SyncProbe::<ThreadPool>::IS_SYNC);
    assert_send::<StreamEncoder>();
    assert_send::<StreamDecoder>();
    assert_send::<ThreadPool>();
    assert_sync::<ThreadPool>();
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
    // StreamDecoder::add_repair_batch at count = 1, 64 (stack branch) and 65 (heap branch)
    for &count in &[1u32, 64u32, 65u32] {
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
    assert_send::<StreamEncoder>();
    assert_send::<StreamDecoder>();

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
fn config_changing_reset_with_config_stream_handles() {
    // Reconfigure window_size, packet_bytes, parity_field, chunk_schedule, num_threads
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
    // Stream owned emits on an empty window -> NeedMorePackets, no state consumed.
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
    let bad_scfg = StreamConfig::new(32, 64).with_threads(MAX_THREADS + 1);
    assert_eq!(
        StreamEncoder::with_pool(&bad_scfg, &pool).err(),
        Some(ServalError::InvalidArgument)
    );
    assert_eq!(
        StreamDecoder::with_pool(&bad_scfg, &pool).err(),
        Some(ServalError::InvalidArgument)
    );

    // Attach both stream handle types to `pool` with cfg.num_threads = 1; pool's 4 threads override.
    let scfg = StreamConfig::new(64, 97).with_threads(1);
    let mut senc = StreamEncoder::with_pool(&scfg, &pool).unwrap();
    let mut sdec = StreamDecoder::with_pool(&scfg, &pool).unwrap();
    assert_eq!(senc.num_threads(), 4);
    assert_eq!(sdec.num_threads(), 4);

    // Drop caller's `pool` handle while attached stream handles remain live!
    drop(pool);

    // Attached handles retain intrusive atomic references and keep num_threads == 4 across resets.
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

    // Concurrent sharing of one Arc<ThreadPool> across 4 OS threads (StreamEncoder + StreamDecoder)
    let shared_pool = Arc::new(ThreadPool::new(4).unwrap());
    let mut joins = Vec::new();
    for tid in 0..4u64 {
        let p = Arc::clone(&shared_pool);
        joins.push(thread::spawn(move || {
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
