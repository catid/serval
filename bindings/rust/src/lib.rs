//! Safe, zero-allocation Rust bindings for Serval (`SERVAL_1.0`) unified streaming FEC.

mod stream;

pub use stream::{
    active_isa, isa_supported, make_plan, version, Decoder, DecoderLimits, Encoder, Error,
    ErrorKind, Frame, Framing, Isa, Mode, Outcome, Packet, Plan, Priority, Request, Result, Scope,
    Stats, StreamParams,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct CountingAlloc;
    static DENY_ALLOC: AtomicBool = AtomicBool::new(false);
    static ALLOC_VIOLATIONS: AtomicUsize = AtomicUsize::new(0);

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if DENY_ALLOC.load(Ordering::Relaxed) {
                ALLOC_VIOLATIONS.fetch_add(1, Ordering::Relaxed);
            }
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

    #[test]
    fn test_general_tiny_priority_and_zero_alloc_hotpath() {
        assert!(!version().is_empty());
        assert!(isa_supported(Isa::Scalar));
        assert!(isa_supported(active_isa()));
        assert!(Isa::try_from_raw(99).is_err());
        assert!(Priority::try_from_raw(99).is_err());

        // 1. General variable-length + scatter-gather batch + zero-alloc hot path
        let params = StreamParams {
            window_packets: 256, // Exercises new S-15 W=256 Rolling R4 profile!
            max_packet_bytes: 256,
            framing: Framing::Varlen,
            ..StreamParams::default()
        };
        let plan = params.plan().unwrap();
        assert_eq!(plan.resolved_mode, Mode::General);
        let max_rep = plan.max_repair_bytes;

        let mut enc = Encoder::new(&params).unwrap();
        let mut dec = Decoder::new(&params).unwrap();
        let mut w0 = vec![0u8; max_rep];
        let mut w1 = vec![0u8; max_rep];
        let mut w2 = vec![0u8; max_rep];
        let mut frames = [Frame::default(); 3];
        let mut outcomes = [Outcome::Accepted; 3];
        let mut out_buf = [0u8; 256];

        let before = ALLOC_VIOLATIONS.load(Ordering::SeqCst);
        DENY_ALLOC.store(true, Ordering::SeqCst);

        enc.reset(7).unwrap();
        dec.reset(7).unwrap();
        assert_eq!(enc.emit_repair_into(&mut w0, Request::default()).unwrap(), None);

        for s in 0..12u64 {
            let len = if s == 3 { 0 } else { 15 + (s as usize) * 7 };
            let mut src = [0u8; 256];
            for (i, b) in src[..len].iter_mut().enumerate() {
                *b = ((s as usize * 31 + i * 11) & 0xFF) as u8;
            }
            let assigned = enc.add_source(&src[..len], Priority::High).unwrap();
            assert_eq!(assigned, s);
            if s != 3 && s != 6 && s != 10 {
                let oc = dec.add_source(s, &src[..len], Priority::High).unwrap();
                assert_eq!(oc, Outcome::Accepted);
            }
        }

        let emitted = {
            let mut tx_slices: [&mut [u8]; 3] = [&mut w0, &mut w1, &mut w2];
            enc.emit_repair_batch(
                &mut tx_slices,
                Some(&mut frames),
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .unwrap()
        };
        assert_eq!(emitted, 3);

        let rx_slices: [&[u8]; 3] = [
            &w0[..frames[0].bytes as usize],
            &w1[..frames[1].bytes as usize],
            &w2[..frames[2].bytes as usize],
        ];
        let consumed = dec.add_repair_batch(&rx_slices, Some(&mut outcomes)).unwrap();
        assert_eq!(consumed, 3);
        assert_eq!(outcomes, [Outcome::Accepted; 3]);

        // Peek + pop 0-byte packet seq=3 with empty slice!
        let peek3 = dec.peek_recovered().unwrap().unwrap();
        assert_eq!(peek3.seq, 3);
        assert_eq!(peek3.bytes, 0);
        let p3 = dec.pop_recovered_into(&mut []).unwrap().unwrap();
        assert_eq!(p3.seq, 3);
        assert_eq!(p3.bytes, 0);

        let p6 = dec.pop_recovered_into(&mut out_buf).unwrap().unwrap();
        assert_eq!(p6.seq, 6);
        assert_eq!(p6.bytes, 15 + 6 * 7);
        let p10 = dec.pop_recovered_into(&mut out_buf).unwrap().unwrap();
        assert_eq!(p10.seq, 10);
        assert_eq!(p10.bytes, 15 + 10 * 7);
        assert!(dec.pop_recovered_into(&mut out_buf).unwrap().is_none());

        let st = dec.stats().unwrap();
        assert_eq!(st.recovered, 3);
        dec.flush().unwrap();

        DENY_ALLOC.store(false, Ordering::SeqCst);
        assert_eq!(ALLOC_VIOLATIONS.load(Ordering::SeqCst), before);

        // 2. Tiny <= 64 B automatic 67 B self-describing framing + explicit 0 reorder/pending limits
        let tparams = StreamParams {
            window_packets: 64,
            max_packet_bytes: 64,
            ..StreamParams::default()
        };
        let tlim = DecoderLimits {
            reorder_packets: Some(0),
            pending_repairs: Some(0),
            ..DecoderLimits::default()
        };
        let tplan = tparams.plan_with_limits(&tlim).unwrap();
        assert_eq!(tplan.resolved_mode, Mode::Tiny);
        assert_eq!(tplan.max_repair_bytes, 67);
        assert_eq!(tplan.reorder_packets, 0);
        assert_eq!(tplan.pending_repairs, 0);
        let mut tenc = Encoder::new(&tparams).unwrap();
        let mut tdec = Decoder::with_limits(&tparams, Some(&tlim)).unwrap();
        let msg = b"tiny-rust-67-byte-repair";
        assert_eq!(tenc.add_source(msg, Priority::High).unwrap(), 0);
        let mut twire = [0u8; 67];
        let tf = tenc
            .emit_repair_into(&mut twire, Request::default())
            .unwrap()
            .unwrap();
        assert_eq!(tf.bytes, 67);
        assert_eq!(tdec.add_repair(&twire).unwrap(), Outcome::Accepted);
        let mut tout = [0u8; 64];
        let tp = tdec.pop_recovered_into(&mut tout).unwrap().unwrap();
        assert_eq!(tp.seq, 0);
        assert_eq!(&tout[..tp.bytes], msg);

        // 3. Priority UEP HIGH_ONLY early recovery + partial batch progress on malformed wire
        let pparams = StreamParams {
            window_packets: 64,
            max_packet_bytes: 256,
            mode: Mode::Priority,
            ..StreamParams::default()
        };
        let pplan = pparams.plan().unwrap();
        assert_eq!(pplan.resolved_mode, Mode::Priority8);
        let pmax = pplan.max_repair_bytes;
        let mut penc = Encoder::new(&pparams).unwrap();
        let mut pdec = Decoder::new(&pparams).unwrap();
        let hi = [0xA5u8; 90];
        let lo = [0x5Au8; 140];
        assert_eq!(penc.add_source(&hi, Priority::High).unwrap(), 0);
        assert_eq!(penc.add_source(&lo, Priority::Low).unwrap(), 1);
        let mut pwire = vec![0u8; pmax];
        let pf = penc
            .emit_repair_into(
                &mut pwire,
                Request {
                    scope: Scope::HighOnly,
                    ..Request::default()
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            pdec.add_repair(&pwire[..pf.bytes as usize]).unwrap(),
            Outcome::Accepted
        );
        let pp = pdec.pop_recovered_into(&mut out_buf).unwrap().unwrap();
        assert_eq!(pp.seq, 0);
        assert_eq!(pp.priority, Priority::High);
        assert_eq!(&out_buf[..pp.bytes], &hi);

        let mut pwire_tail = vec![0u8; pmax];
        let pf_tail = penc
            .emit_repair_into(
                &mut pwire_tail,
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            pdec.add_repair(&pwire_tail[..pf_tail.bytes as usize]).unwrap(),
            Outcome::Accepted
        );
        let peek_lo = pdec.peek_recovered().unwrap().unwrap();
        assert_eq!(peek_lo.seq, 1);
        assert_eq!(peek_lo.priority, Priority::Low);

        let bad_wire = [0u8; 5]; // truncated 2nd repair after 1st accepted
        let batch_in: [&[u8]; 2] = [&pwire_tail[..pf_tail.bytes as usize], &bad_wire];
        let mut pdec2 = Decoder::new(&pparams).unwrap();
        let berr = pdec2.add_repair_batch(&batch_in, None).unwrap_err();
        assert_eq!(berr.kind(), ErrorKind::Size { required: None });
        assert_eq!(berr.batch_done(), Some(1));
    }
}
