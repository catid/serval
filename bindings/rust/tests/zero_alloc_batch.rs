use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use purrfec_serval::{
    Decoder, DecoderLimits, Encoder, ErrorKind, Framing, Outcome, Packet, Priority, Request, Scope,
    StreamParams,
};

struct CountingAlloc;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn batch_emit_and_add_zero_allocs_up_to_257_and_partial_drain() {
    let params = StreamParams {
        window_packets: 512,
        max_packet_bytes: 128,
        framing: Framing::FixedSize,
        ..StreamParams::default()
    };
    let limits = DecoderLimits {
        max_active_erasures: Some(512),
        ..DecoderLimits::default()
    };
    let plan = params.plan_with_limits(&limits).unwrap();
    let max_rep = plan.max_repair_bytes;

    let mut enc = Encoder::new(&params).unwrap();
    let mut dec = Decoder::with_limits(&params, Some(&limits)).unwrap();

    // Preallocate all buffers outside the measured hot-path section.
    let mut wire_storage = vec![vec![0u8; max_rep]; 257];
    let mut frames = vec![purrfec_serval::Frame::default(); 257];
    let mut outcomes = vec![Outcome::Accepted; 257];
    let mut out_pkt = [0u8; 128];

    for &batch_n in &[1usize, 64, 65, 256, 257] {
        enc.reset(batch_n as u64).unwrap();
        dec.reset(batch_n as u64).unwrap();
        for s in 0..(batch_n as u32 + 16) {
            let mut pkt = [0u8; 128];
            pkt[..4].copy_from_slice(&s.to_le_bytes());
            enc.add_source(&pkt, Priority::High).unwrap();
            if (s as usize) >= batch_n {
                dec.add_source(s as u64, &pkt, Priority::High).unwrap();
            }
        }

        let mut tx_refs: Vec<&mut [u8]> = wire_storage[..batch_n]
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect();

        // Measure emit_repair_batch: must perform 0 heap allocations even for 65, 256, 257!
        let before_emit = ALLOC_CALLS.load(Ordering::SeqCst);
        let emitted = enc
            .emit_repair_batch(
                &mut tx_refs,
                Some(&mut frames[..batch_n]),
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .unwrap();
        let after_emit = ALLOC_CALLS.load(Ordering::SeqCst);
        assert_eq!(emitted, batch_n);
        assert_eq!(
            after_emit, before_emit,
            "emit_repair_batch allocated for batch_n={batch_n}"
        );

        drop(tx_refs);
        let rx_refs: Vec<&[u8]> = wire_storage[..batch_n]
            .iter()
            .enumerate()
            .map(|(i, v)| &v[..frames[i].bytes as usize])
            .collect();

        // Measure add_repair_batch: must perform 0 heap allocations even for 65, 256, 257!
        let before_add = ALLOC_CALLS.load(Ordering::SeqCst);
        let mut offset = 0usize;
        let mut recovered = 0usize;
        while offset < batch_n {
            match dec.add_repair_batch(
                &rx_refs[offset..],
                Some(&mut outcomes[offset..batch_n]),
            ) {
                Ok(done) => {
                    offset += done;
                }
                Err(e) if e.kind() == ErrorKind::Drain => {
                    let done = e.batch_done().unwrap();
                    offset += done;
                    while let Some(Packet { bytes, .. }) = dec.pop_recovered_into(&mut out_pkt).unwrap() {
                        assert_eq!(bytes, 128);
                        recovered += 1;
                    }
                }
                Err(e) => panic!("unexpected batch error at batch_n={batch_n}: {e}"),
            }
        }
        while let Some(Packet { bytes, .. }) = dec.pop_recovered_into(&mut out_pkt).unwrap() {
            assert_eq!(bytes, 128);
            recovered += 1;
        }
        let after_add = ALLOC_CALLS.load(Ordering::SeqCst);
        assert_eq!(recovered, batch_n);
        assert_eq!(
            after_add, before_add,
            "add_repair_batch allocated for batch_n={batch_n}"
        );
    }

    // Explicit partial emit_repair_batch ErrorKind::Size { required } + done check across chunk boundary (idx 64)
    enc.reset(999).unwrap();
    enc.add_source(&[0x33u8; 128], Priority::High).unwrap();
    let mut mixed_storage = vec![vec![0u8; max_rep]; 66];
    mixed_storage[64].truncate(4);
    let mut mixed_refs: Vec<&mut [u8]> = mixed_storage.iter_mut().map(|v| v.as_mut_slice()).collect();
    let err = enc
        .emit_repair_batch(
            &mut mixed_refs,
            None,
            Request {
                scope: Scope::Tail,
                ..Request::default()
            },
        )
        .unwrap_err();
    assert_eq!(
        err.kind(),
        ErrorKind::Size {
            required: Some(max_rep)
        }
    );
    assert_eq!(err.batch_done(), Some(64));

    // R2-C1 P2: Deterministic forced ErrorKind::Drain backpressure + resume on General u_cap=8 (deliv_cap=9 < 24)
    let dparams = StreamParams {
        window_packets: 64,
        max_packet_bytes: 128,
        framing: Framing::Varlen,
        ..StreamParams::default()
    };
    let dlimits = DecoderLimits {
        max_active_erasures: Some(8),
        ..DecoderLimits::default()
    };
    let dplan = dparams.plan_with_limits(&dlimits).unwrap();
    let mut denc = Encoder::new(&dparams).unwrap();
    let mut ddec = Decoder::with_limits(&dparams, Some(&dlimits)).unwrap();

    let mut drain_wires = vec![vec![0u8; dplan.max_repair_bytes]; 24];
    for (s, w) in drain_wires.iter_mut().enumerate() {
        let msg = [s as u8, 0xAB, 0xCD];
        denc.add_source(&msg, Priority::High).unwrap();
        let fr = denc
            .emit_repair_into(
                w,
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .unwrap()
            .unwrap();
        w.truncate(fr.bytes as usize);
    }
    let drain_refs: Vec<&[u8]> = drain_wires.iter().map(Vec::as_slice).collect();
    let mut drain_outcomes = [Outcome::Accepted; 24];

    let before_drain = ALLOC_CALLS.load(Ordering::SeqCst);
    let mut toff = 0usize;
    let mut drained = 0usize;
    let mut drain_hits = 0usize;
    while toff < drain_refs.len() {
        match ddec.add_repair_batch(&drain_refs[toff..], Some(&mut drain_outcomes[toff..])) {
            Ok(done) => {
                toff += done;
            }
            Err(e) if e.kind() == ErrorKind::Drain => {
                let done = e.batch_done().unwrap();
                assert!(done > 0, "expected forward progress before ErrorKind::Drain");
                toff += done;
                drain_hits += 1;
                while let Some(Packet { seq, bytes, .. }) = ddec.pop_recovered_into(&mut out_pkt).unwrap() {
                    assert_eq!(bytes, 3);
                    assert_eq!(&out_pkt[..3], &[seq as u8, 0xAB, 0xCD]);
                    drained += 1;
                }
            }
            Err(e) => panic!("unexpected ErrorKind::Drain fixture error at toff={toff}: {e}"),
        }
    }
    while let Some(Packet { seq, bytes, .. }) = ddec.pop_recovered_into(&mut out_pkt).unwrap() {
        assert_eq!(bytes, 3);
        assert_eq!(&out_pkt[..3], &[seq as u8, 0xAB, 0xCD]);
        drained += 1;
    }
    let after_drain = ALLOC_CALLS.load(Ordering::SeqCst);
    assert!(
        drain_hits >= 2,
        "expected >=2 deterministic ErrorKind::Drain hits, got {drain_hits}"
    );
    assert_eq!(drained, 24);
    assert_eq!(
        after_drain, before_drain,
        "forced ErrorKind::Drain backpressure-and-resume allocated on the heap"
    );
}
