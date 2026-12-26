use purrfec_serval::{
    Decoder, DecoderLimits, Encoder, Error, ErrorKind, Frame, Framing, Mode, Outcome, Priority,
    Request, Scope, StreamParams,
};

#[test]
fn round6_empty_packets_limits_cauchy_batch_and_concurrent_streams() {
    // Unknown status formatting calls serval_status_string safely for extreme i32 codes
    assert!(!Error::new(ErrorKind::Unknown(i32::MIN), None)
        .to_string()
        .is_empty());
    assert!(!Error::new(ErrorKind::Unknown(i32::MAX), None)
        .to_string()
        .is_empty());

    // Extreme invalid params & SERVAL_NONE / Some(0) limit checks
    let bad_p = StreamParams {
        window_packets: 16_385,
        ..StreamParams::default()
    };
    assert!(bad_p.plan().is_err());

    let bad_lim = DecoderLimits {
        pending_repairs: Some(u32::MAX),
        ..DecoderLimits::default()
    };
    assert!(StreamParams::default().plan_with_limits(&bad_lim).is_err());

    let params = StreamParams {
        window_packets: 64,
        max_packet_bytes: 64,
        mode: Mode::General,
        framing: Framing::Varlen,
        ..StreamParams::default()
    };
    let lim = DecoderLimits {
        pending_repairs: Some(0), // maps to SERVAL_NONE -> explicit 0 pending_repairs
        ..DecoderLimits::default()
    };
    let plan = params.plan_with_limits(&lim).unwrap();
    assert_eq!(plan.pending_repairs, 0);

    // 0-byte empty slice + 32-repair Schechter Cauchy batch recovery
    let mut enc = Encoder::new(&params).unwrap();
    let mut dec = Decoder::with_limits(&params, Some(&lim)).unwrap();
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(36);
    for i in 0..36usize {
        let p: Vec<u8> = if i == 0 {
            Vec::new()
        } else {
            (0..(i % 43)).map(|j| ((i * 7 + j) & 0xFF) as u8).collect()
        };
        enc.add_source(&p, Priority::High).unwrap();
        if i >= 32 {
            dec.add_source(i as u64, &p, Priority::High).unwrap();
        }
        payloads.push(p);
    }

    let mut bufs: Vec<Vec<u8>> = (0..32).map(|_| vec![0u8; plan.max_repair_bytes]).collect();
    let mut dst_slices: Vec<&mut [u8]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
    let mut frames = [Frame::default(); 32];
    let emitted = enc
        .emit_repair_batch(
            &mut dst_slices,
            Some(&mut frames),
            Request {
                scope: Scope::Tail,
                ..Request::default()
            },
        )
        .unwrap();
    assert_eq!(emitted, 32);

    let wires: Vec<&[u8]> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| &b[..frames[i].bytes as usize])
        .collect();
    let mut outcomes = [Outcome::Deferred; 32];
    let consumed = dec.add_repair_batch(&wires, Some(&mut outcomes)).unwrap();
    assert_eq!(consumed, 32);

    // 0-byte recovered packet into 0-byte &mut [] slice
    let pkt0 = dec.pop_recovered_into(&mut []).unwrap().unwrap();
    assert_eq!(pkt0.seq, 0);
    assert_eq!(pkt0.bytes, 0);

    let mut out = [0u8; 64];
    for (i, expected) in payloads.iter().enumerate().take(32).skip(1) {
        let pkt = dec.pop_recovered_into(&mut out).unwrap().unwrap();
        assert_eq!(pkt.seq, i as u64);
        assert_eq!(&out[..pkt.bytes], expected.as_slice());
    }

    // Concurrent independent threads across General, Tiny, Priority8, and Priority16
    std::thread::scope(|s| {
        for tid in 0..4u32 {
            s.spawn(move || {
                let tp = StreamParams {
                    epoch: 500 + u64::from(tid),
                    window_packets: 32,
                    max_packet_bytes: 64,
                    mode: match tid {
                        0 => Mode::General,
                        1 => Mode::Tiny,
                        2 => Mode::Priority8,
                        _ => Mode::Priority16,
                    },
                    ..StreamParams::default()
                };
                let tpl = tp.plan().unwrap();
                let mut tenc = Encoder::new(&tp).unwrap();
                let mut tdec = Decoder::new(&tp).unwrap();
                let msg = [0xA5u8 ^ (tid as u8); 29];
                tenc.add_source(&msg, Priority::High).unwrap();
                let mut twire = vec![0u8; tpl.max_repair_bytes];
                let tfr = tenc
                    .emit_repair_into(
                        &mut twire,
                        Request {
                            scope: Scope::Tail,
                            ..Request::default()
                        },
                    )
                    .unwrap()
                    .unwrap();
                tdec.add_repair(&twire[..tfr.bytes as usize]).unwrap();
                let mut tout = [0u8; 64];
                let tpkt = tdec.pop_recovered_into(&mut tout).unwrap().unwrap();
                assert_eq!(&tout[..tpkt.bytes], &msg);
            });
        }
    });
}
