// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Dedicated isolated integration-test binary (separate OS process with a single #[test]) that
// installs a fault-injecting Rust global allocator. Native C allocations use `malloc` and are not
// affected. For each preallocating owned-result API, it fails the 0th, 1st, 2nd, ... Rust heap
// allocation made by the call until the call succeeds, asserting after every injected failure:
//   * the call returns `Err(ServalError::OutOfMemory)` (never aborts),
//   * native state is unchanged / cleanly reset as documented, and
//   * the eventual successful retry is bit-identical to an uninjected reference.
// It also proves the allocating `decode_block` never allocates `K * S` output storage for an
// input that native ingestion rejects (duplicate IDs in a full-count block).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use serval::{
    FountainDecoder, FountainEncoder, RepairHeader, ServalError, StreamConfig, StreamEncoder,
};

struct FaultInjectingAlloc;

thread_local! {
    /// `< 0`: disarmed. `n >= 0`: the allocation that observes `0` fails; counts down per call.
    static FAIL_AFTER: Cell<isize> = const { Cell::new(-1) };
    /// Largest single allocation (bytes) observed while tracking is enabled.
    static MAX_ALLOC: Cell<usize> = const { Cell::new(0) };
    static TRACK: Cell<bool> = const { Cell::new(false) };
}

fn should_fail(size: usize) -> bool {
    let _ = TRACK.try_with(|t| {
        if t.get() {
            let _ = MAX_ALLOC.try_with(|m| m.set(m.get().max(size)));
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
        if should_fail(layout.size()) {
            std::ptr::null_mut()
        } else {
            // SAFETY: Forwarded verbatim to the system allocator.
            unsafe { System.alloc(layout) }
        }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_fail(layout.size()) {
            std::ptr::null_mut()
        } else {
            // SAFETY: Forwarded verbatim to the system allocator.
            unsafe { System.alloc_zeroed(layout) }
        }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_fail(new_size) {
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

/// Runs `f` while recording the largest single Rust allocation; returns `(result, max_bytes)`.
fn with_alloc_tracking<T>(f: impl FnOnce() -> T) -> (T, usize) {
    MAX_ALLOC.with(|m| m.set(0));
    TRACK.with(|t| t.set(true));
    let r = f();
    TRACK.with(|t| t.set(false));
    (r, MAX_ALLOC.with(Cell::get))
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
    // ---------------- Fountain fixtures (K = 70 exercises the > 64 heap metadata paths) -------
    let k = 70u32;
    let s = 33usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(100 + u64::from(i), s)).collect();
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();
    let mut enc_ref = FountainEncoder::new(k, s).unwrap();
    enc_ref.encode_block(&srcs).unwrap();

    // 1. FountainEncoder::emit_repair_batch: OOM never advances emitted_repairs.
    let reference = enc_ref.emit_repair_batch(0, k).unwrap();
    let mut injected = 0usize;
    for n in 0..MAX_INJECTIONS {
        let before = enc.emitted_repairs();
        match with_failure_at(n, || enc.emit_repair_batch(0, k)) {
            Ok(rows) => {
                assert_eq!(rows, reference, "emit_repair_batch retry output differs");
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(
                    enc.emitted_repairs(),
                    before,
                    "OOM advanced emitted_repairs"
                );
                injected += 1;
            }
        }
    }
    assert!(
        injected >= 3,
        "expected several injectable allocations, saw {injected}"
    );

    // 2. FountainEncoder::emit_repair_set (unsorted, cross-tier, duplicate indices).
    let set: Vec<u32> = (0..k)
        .map(|i| (i * 7919) % 300 + if i % 9 == 0 { 70_000 } else { 0 })
        .collect();
    let reference = enc_ref.emit_repair_set(&set).unwrap();
    for n in 0..MAX_INJECTIONS {
        let before = enc.emitted_repairs();
        match with_failure_at(n, || enc.emit_repair_set(&set)) {
            Ok(rows) => {
                assert_eq!(rows, reference, "emit_repair_set retry output differs");
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(enc.emitted_repairs(), before);
            }
        }
    }

    // 3. FountainDecoder::decode_block: OOM always leaves a clean empty decoder.
    let repairs = enc_ref.emit_repair_batch(0, k).unwrap();
    let ids: Vec<u32> = (0..k)
        .map(|j| FountainEncoder::repair_packet_id(k, j).unwrap())
        .collect();
    let mut dec = FountainDecoder::new(k, s).unwrap();
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || dec.decode_block(&ids, &repairs)) {
            Ok(rows) => {
                assert_eq!(rows, srcs, "decode_block retry output differs");
                assert!(dec.can_decode());
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert!(!dec.can_decode(), "OOM left a populated decoder");
                assert_eq!(dec.received_count(), 0);
            }
        }
    }

    // 4. FountainDecoder::decode (incremental): OOM leaves the populated state untouched.
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || dec.decode()) {
            Ok(rows) => {
                assert_eq!(rows, srcs);
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert!(dec.can_decode(), "OOM disturbed incremental decoder state");
                assert_eq!(dec.received_count(), k);
            }
        }
    }

    // ---------------- Stream fixtures --------------------------------------------------------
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
    let mut senc = StreamEncoder::new(&cfg).unwrap();
    let mut senc_ref = StreamEncoder::new(&cfg).unwrap();
    for seq in 0..100u64 {
        let p = make_packet(5000 + seq, 41);
        senc.add_source_packet(seq, &p).unwrap();
        senc_ref.add_source_packet(seq, &p).unwrap();
    }

    // 5. StreamEncoder::emit_repair_batch: OOM never consumes next_repair_seq; retry identical.
    let reference: Vec<(RepairHeader, Vec<u8>)> = senc_ref.emit_repair_batch(70).unwrap();
    for n in 0..MAX_INJECTIONS {
        let before = senc.next_repair_seq();
        match with_failure_at(n, || senc.emit_repair_batch(70)) {
            Ok(batch) => {
                assert_eq!(batch, reference, "stream emit_repair_batch retry differs");
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(
                    senc.next_repair_seq(),
                    before,
                    "OOM consumed next_repair_seq"
                );
            }
        }
    }

    // 6. StreamEncoder::emit_repair (single owned).
    let reference = senc_ref.emit_repair().unwrap();
    for n in 0..MAX_INJECTIONS {
        let before = senc.next_repair_seq();
        match with_failure_at(n, || senc.emit_repair()) {
            Ok(one) => {
                assert_eq!(one, reference);
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(senc.next_repair_seq(), before);
            }
        }
    }

    // 7. decode_block never allocates K*S output storage for input native ingestion rejects:
    //    full-count block (n == K) containing a duplicate ID -> DuplicatePacket.
    let big_k = 3u32;
    let big_s = 1 << 20; // 1 MiB rows: any output-row allocation is unmistakable.
    let mut big_dec = FountainDecoder::new(big_k, big_s).unwrap();
    let dup_pkts = vec![vec![7u8; big_s]; 3];
    let (r, max_alloc) = with_alloc_tracking(|| big_dec.decode_block(&[0u32, 0, 1], &dup_pkts));
    assert_eq!(r, Err(ServalError::DuplicatePacket));
    assert!(
        max_alloc < big_s,
        "decode_block allocated {max_alloc} bytes (>= one {big_s}-byte output row) before native rejected the duplicate"
    );
    assert!(!big_dec.can_decode());
    assert_eq!(big_dec.received_count(), 0);
}
