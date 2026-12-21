//! Safe, zero-allocation Rust bindings for Serval (`SERVAL_1.0`) unified streaming FEC.

mod stream;

pub use stream::{
    active_isa, isa_supported, version, Decoder, Encoder, Error, ErrorKind, Frame, Isa, Options, Outcome,
    Packet, Priority, Request, Result, Scope, Stats,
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

        // 1. General variable-length + batch + zero-alloc hot path
        let opts = Options {
            window_packets: 128,
            max_packet_bytes: 256,
            fixed_size: false,
            ..Options::default()
        };
        let max_rep = opts.repair_max_bytes().unwrap();
        let mut enc = Encoder::new(&opts).unwrap();
        let mut dec = Decoder::new(&opts).unwrap();
        let mut wire_batch = vec![0u8; 4 * max_rep];
        let mut frames = [Frame::default(); 3];
        let mut out_buf = [0u8; 256];

        let before = ALLOC_VIOLATIONS.load(Ordering::SeqCst);
        DENY_ALLOC.store(true, Ordering::SeqCst);

        enc.reset(7).unwrap();
        dec.reset(7).unwrap();

        for s in 0..12u64 {
            let len = if s == 3 { 0 } else { 15 + (s as usize) * 7 };
            let mut src = [0u8; 256];
            for (i, b) in src[..len].iter_mut().enumerate() {
                *b = ((s as usize * 31 + i * 11) & 0xFF) as u8;
            }
            enc.add_source(s, &src[..len], Priority::High).unwrap();
            if s != 3 && s != 6 && s != 10 {
                let oc = dec.add_source(s, &src[..len], Priority::High).unwrap();
                assert_eq!(oc, Outcome::Accepted);
            }
        }

        let done = enc
            .emit_repair_batch_into(
                &mut wire_batch,
                max_rep,
                &mut frames,
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .unwrap();
        assert_eq!(done, 3);

        let (dec_done, oc) = dec.add_repair_batch(&wire_batch, max_rep, &frames).unwrap();
        assert_eq!(dec_done, 3);
        assert_eq!(oc, Outcome::Accepted);

        // Peek + pop 0-byte packet seq=3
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
        let _ = dec.flush().unwrap();

        DENY_ALLOC.store(false, Ordering::SeqCst);
        assert_eq!(ALLOC_VIOLATIONS.load(Ordering::SeqCst), before);

        // 2. Tiny <= 64 B automatic 67 B framing
        let topts = Options {
            window_packets: 64,
            max_packet_bytes: 64,
            ..Options::default()
        };
        assert_eq!(topts.repair_max_bytes().unwrap(), 67);
        let mut tenc = Encoder::new(&topts).unwrap();
        let mut tdec = Decoder::new(&topts).unwrap();
        let msg = b"tiny-rust-67-byte-repair";
        tenc.add_source(0, msg, Priority::High).unwrap();
        let mut twire = [0u8; 67];
        let tf = tenc.emit_repair_into(&mut twire, Request::default()).unwrap();
        assert_eq!(tf.bytes, 67);
        assert_eq!(tdec.add_repair(tf.end, &twire).unwrap(), Outcome::Accepted);
        let mut tout = [0u8; 64];
        let tp = tdec.pop_recovered_into(&mut tout).unwrap().unwrap();
        assert_eq!(tp.seq, 0);
        assert_eq!(&tout[..tp.bytes], msg);

        // 3. Priority UEP HIGH_ONLY early recovery
        let popts = Options {
            window_packets: 64,
            max_packet_bytes: 256,
            enable_priority: true,
            ..Options::default()
        };
        let pmax = popts.repair_max_bytes().unwrap();
        let mut penc = Encoder::new(&popts).unwrap();
        let mut pdec = Decoder::new(&popts).unwrap();
        let hi = [0xA5u8; 90];
        let lo = [0x5Au8; 140];
        penc.add_source(0, &hi, Priority::High).unwrap();
        penc.add_source(1, &lo, Priority::Low).unwrap();
        let mut pwire = vec![0u8; pmax];
        let pf = penc
            .emit_repair_into(
                &mut pwire,
                Request {
                    scope: Scope::HighOnly,
                    ..Request::default()
                },
            )
            .unwrap();
        assert_eq!(
            pdec.add_repair(pf.end, &pwire[..pf.bytes]).unwrap(),
            Outcome::Accepted
        );
        let pp = pdec.pop_recovered_into(&mut out_buf).unwrap().unwrap();
        assert_eq!(pp.seq, 0);
        assert_eq!(pp.priority, Priority::High);
        assert_eq!(&out_buf[..pp.bytes], &hi);

        // 4. P1-04 (priority peek reports LOW) & P1-05 (partial batch progress on error)
        let pf_tail = penc
            .emit_repair_into(
                &mut pwire,
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .unwrap();
        assert_eq!(
            pdec.add_repair(pf_tail.end, &pwire[..pf_tail.bytes]).unwrap(),
            Outcome::Accepted
        );
        let peek_lo = pdec.peek_recovered().unwrap().unwrap();
        assert_eq!(peek_lo.seq, 1);
        assert_eq!(peek_lo.priority, Priority::Low);

        let bframes = [
            Frame { end: pf_tail.end, bytes: pf_tail.bytes },
            Frame { end: 0, bytes: pf_tail.bytes }, // invalid 2nd entry after 1st accepted
        ];
        let mut bbuf = vec![0u8; 2 * pmax];
        bbuf[..pf_tail.bytes].copy_from_slice(&pwire[..pf_tail.bytes]);
        let mut pdec2 = Decoder::new(&popts).unwrap();
        let berr = pdec2.add_repair_batch(&bbuf, pmax, &bframes).unwrap_err();
        assert_eq!(berr.kind(), ErrorKind::Invalid);
        assert_eq!(berr.batch_done(), Some(1));
    }
}
