// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Dedicated isolated integration-test binary (separate OS process with a thread-local
// fault-injecting Rust global allocator). Native C allocations use `malloc` and are not
// affected. The tests in this binary verify:
//   * For each preallocating owned-result streaming API, failing the 0th, 1st, 2nd, ... Rust heap
//     allocation returns `Err(ServalError::OutOfMemory)` (never aborts), leaves native state
//     unchanged, and yields a bit-identical retry on success.
//   * Steady-state scatter `*_into`, flat batch, and streaming framing calls perform zero Rust
//     heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use serval::{
    RepairHeader, ServalError, StreamCompactFrame, StreamConfig, StreamDecoder, StreamEncoder,
    StreamRelativeFrame, StreamShortFrame,
};

struct FaultInjectingAlloc;

thread_local! {
    /// `< 0`: disarmed. `n >= 0`: the allocation that observes `0` fails; counts down per call.
    static FAIL_AFTER: Cell<isize> = const { Cell::new(-1) };
    static TRACK: Cell<bool> = const { Cell::new(false) };
    /// Number of Rust allocations / reallocations observed while tracking is enabled.
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn should_fail() -> bool {
    let _ = TRACK.try_with(|t| {
        if t.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
        }
    });
    FAIL_AFTER
        .try_with(|f| {
            let v = f.get();
            if v < 0 {
                false
            } else {
                f.set(v - 1);
                v == 0
            }
        })
        .unwrap_or(false)
}

unsafe impl GlobalAlloc for FaultInjectingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_fail() {
            std::ptr::null_mut()
        } else {
            // SAFETY: Forwarded verbatim to the system allocator.
            unsafe { System.alloc(layout) }
        }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_fail() {
            std::ptr::null_mut()
        } else {
            // SAFETY: Forwarded verbatim to the system allocator.
            unsafe { System.alloc_zeroed(layout) }
        }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_fail() {
            std::ptr::null_mut()
        } else {
            // SAFETY: Forwarded verbatim to the system allocator.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded verbatim to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: FaultInjectingAlloc = FaultInjectingAlloc;

/// Runs `f` with the `n`-th Rust allocation (0-based) failing; returns the result.
fn with_failure_at<T>(n: usize, f: impl FnOnce() -> T) -> T {
    FAIL_AFTER.with(|c| c.set(n as isize));
    let r = f();
    FAIL_AFTER.with(|c| c.set(-1));
    r
}

/// Runs `f` while counting Rust allocations; returns `(result, allocation_count)`.
fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK.with(|t| t.set(true));
    let r = f();
    TRACK.with(|t| t.set(false));
    (r, ALLOC_COUNT.with(Cell::get))
}

fn make_packet(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    (0..len)
        .map(|i| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) ^ (i as u64)) as u8
        })
        .collect()
}

const MAX_INJECTIONS: usize = 100_000;

#[test]
fn owned_result_apis_survive_every_rust_allocation_failure() {
    let cfg = StreamConfig::new(128, 41).with_key_seed(0x00C0_FFEE);

    // 0. Owned emits on an empty window preflight WITHOUT allocating: even with the very first
    //    Rust allocation failing, the status is NeedMorePackets (never OutOfMemory).
    let mut empty = StreamEncoder::new(&cfg).unwrap();
    assert_eq!(
        with_failure_at(0, || empty.emit_repair()).err(),
        Some(ServalError::NeedMorePackets)
    );
    assert_eq!(
        with_failure_at(0, || empty.emit_repair_batch(5)).err(),
        Some(ServalError::NeedMorePackets)
    );
    assert_eq!(empty.next_repair_seq(), 0);
    let spkts: Vec<Vec<u8>> = (0..100u64).map(|q| make_packet(5000 + q, 41)).collect();
    let mut senc_ref = StreamEncoder::new(&cfg).unwrap();
    for (seq, p) in spkts.iter().enumerate() {
        senc_ref.add_source_packet(seq as u64, p).unwrap();
    }

    // 1. StreamEncoder::emit_repair_batch: fresh cold handle per failure index so every
    //    allocation (out vec, 70 rows, scratch ptrs, scratch lens, native hdrs) is fault-injected
    //    without retained-capacity masking, and OOM never consumes next_repair_seq.
    let reference: Vec<(RepairHeader, Vec<u8>)> = senc_ref.emit_repair_batch(70).unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        let mut cold = StreamEncoder::new(&cfg).unwrap();
        for (seq, p) in spkts.iter().enumerate() {
            cold.add_source_packet(seq as u64, p).unwrap();
        }
        let before = cold.next_repair_seq();
        match with_failure_at(n, || cold.emit_repair_batch(70)) {
            Ok(batch) => {
                assert_eq!(batch, reference, "stream emit_repair_batch retry differs");
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(
                    cold.next_repair_seq(),
                    before,
                    "OOM consumed next_repair_seq"
                );
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "stream emit_repair_batch OOM sweep did not terminate"
    );
    assert!(
        injected >= 74,
        "expected >= 74 injectable allocations (incl. native hdrs table), saw {injected}"
    );

    // 2. StreamEncoder::emit_repair (single owned).
    let mut senc = StreamEncoder::new(&cfg).unwrap();
    for (seq, p) in spkts.iter().enumerate() {
        senc.add_source_packet(seq as u64, p).unwrap();
    }
    assert_eq!(senc.emit_repair_batch(70).unwrap(), reference);
    let reference = senc_ref.emit_repair().unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        let before = senc.next_repair_seq();
        match with_failure_at(n, || senc.emit_repair()) {
            Ok(one) => {
                assert_eq!(one, reference);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(senc.next_repair_seq(), before);
                injected += 1;
            }
        }
    }
    assert!(succeeded, "stream emit_repair OOM sweep did not terminate");
    assert!(injected >= 1);

    // 3. StreamDecoder::pop_recovered (owned FIFO pop): OOM leaves the pending recovery intact
    //    so the subsequent retry pops the exact same sequence number and payload.
    let mut sdec_oom = StreamDecoder::new(&cfg).unwrap();
    for (seq, p) in spkts.iter().enumerate().skip(1) {
        sdec_oom.add_source_packet(seq as u64, p).unwrap();
    }
    sdec_oom
        .add_repair_packet(&reference.0, &reference.1)
        .unwrap();
    assert_eq!(sdec_oom.pending_recovered_count(), 1);
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || sdec_oom.pop_recovered()) {
            Ok(Some(rec)) => {
                assert_eq!(rec.seq, 0);
                assert_eq!(rec.data, spkts[0]);
                assert_eq!(sdec_oom.pending_recovered_count(), 0);
                succeeded = true;
                break;
            }
            Ok(None) => panic!("expected pending recovered packet seq 0"),
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(
                    sdec_oom.pending_recovered_count(),
                    1,
                    "OOM popped or lost pending recovery FIFO entry"
                );
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "stream pop_recovered OOM sweep did not terminate"
    );
    assert!(injected >= 1);
}

/// Scatter `*_into` / batch APIs above the 64-entry on-stack fast path reuse per-handle FFI
/// scratch: after one warm-up call, a second identical-size call performs ZERO Rust heap
/// allocations. Error paths clear the scratch and leave the handle reusable.
#[test]
fn large_scatter_batches_and_framing_are_allocation_free_in_steady_state() {
    let cfg = StreamConfig::new(256, 29).with_key_seed(0x5151);
    let mut senc = StreamEncoder::new(&cfg).unwrap();
    let mut sdec = StreamDecoder::new(&cfg).unwrap();
    let spkts: Vec<Vec<u8>> = (0..200u64).map(|q| make_packet(7000 + q, 29)).collect();
    for (seq, p) in spkts.iter().enumerate() {
        senc.add_source_packet(seq as u64, p).unwrap();
        if !(20..140).contains(&seq) {
            sdec.add_source_packet(seq as u64, p).unwrap();
        }
    }
    let swire = senc.repair_wire_bytes();
    let n_rep = 70usize;
    let mut sbufs: Vec<Vec<u8>> = (0..n_rep).map(|_| vec![0u8; swire]).collect();
    let mut hdrs = vec![RepairHeader::default(); n_rep];
    let mut flat = vec![0u8; n_rep * swire];
    let mut flat_hdrs = vec![RepairHeader::default(); n_rep];
    for round in 0..2 {
        {
            let mut outs: Vec<&mut [u8]> = sbufs.iter_mut().map(|b| b.as_mut_slice()).collect();
            let (r, n) = count_allocs(|| senc.emit_repair_batch_into(&mut outs, &mut hdrs));
            r.unwrap();
            if round == 1 {
                assert_eq!(n, 0, "stream emit_repair_batch_into allocated {n} times");
            }
        }
        let (r, n) = count_allocs(|| {
            senc.emit_repair_batch_flat_into(n_rep as u32, &mut flat, 0, &mut flat_hdrs)
        });
        r.unwrap();
        if round == 1 {
            assert_eq!(
                n, 0,
                "stream emit_repair_batch_flat_into allocated {n} times"
            );
        }
        let (r, n) = count_allocs(|| sdec.add_repair_batch(&hdrs, &sbufs));
        r.unwrap();
        if round == 1 {
            assert_eq!(n, 0, "stream add_repair_batch allocated {n} times");
        }
        let (r, n) = count_allocs(|| sdec.add_repair_batch_flat(&flat_hdrs, &flat, 0));
        r.unwrap();
        if round == 1 {
            assert_eq!(n, 0, "stream add_repair_batch_flat allocated {n} times");
        }
    }
    // All 120 erasures recovered bit-exactly through the large batches.
    let recovered: Vec<_> = sdec.drain_recovered().map(|r| r.unwrap()).collect();
    assert_eq!(recovered.len(), 120);
    for pkt in &recovered {
        assert_eq!(pkt.data, spkts[pkt.seq as usize]);
    }
    // Stream error path above the fast path: bad length, scratch cleared, handle reusable.
    let mut bad_bufs = sbufs.clone();
    bad_bufs[69].push(0);
    assert_eq!(
        sdec.add_repair_batch(&hdrs, &bad_bufs),
        Err(ServalError::InvalidSize)
    );
    sdec.add_repair_batch(&hdrs, &sbufs).unwrap();

    // Streaming compact/short/relative framing: strictly 0 Rust allocations!
    let rh = RepairHeader {
        win_start: 100,
        win_end_exclusive: 164,
        repair_seq: 0,
        repair_coord: 0x8003,
        flags: 0,
        reserved: 0,
    };
    let mut fbuf = [0u8; 32];
    let (r, n) = count_allocs(|| -> serval::Result<()> {
        let w = rh.write_compact_to(&mut fbuf)?;
        let (r2, _) = RepairHeader::from_compact_slice(&fbuf[..w])?;
        assert_eq!(r2, rh);
        let w = rh.write_relative_to(&mut fbuf)?;
        let (r3, _) = RepairHeader::from_relative_slice(&fbuf[..w], 0, 1000)?;
        assert_eq!(r3, rh);

        let w = StreamCompactFrame::write_source_to(123, &mut fbuf)?;
        let _ = StreamCompactFrame::from_slice(&fbuf[..w])?;
        let w = StreamShortFrame::write_repair_to(&rh, &mut fbuf)?;
        let _ = StreamShortFrame::from_slice(&fbuf[..w])?;
        let w = StreamRelativeFrame::write_repair_to(&rh, &mut fbuf)?;
        let _ = StreamRelativeFrame::from_slice(&fbuf[..w], 0, 1000)?;
        Ok(())
    });
    r.unwrap();
    assert_eq!(n, 0, "framing helpers allocated {n} times");
}
