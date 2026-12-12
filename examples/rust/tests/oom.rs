// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Dedicated isolated integration-test binary (separate OS process with a thread-local
// fault-injecting Rust global allocator). Native C allocations use `malloc` and are not
// affected. The three tests in this binary verify:
//   * For each preallocating owned-result API, failing the 0th, 1st, 2nd, ... Rust heap
//     allocation returns `Err(ServalError::OutOfMemory)` (never aborts), leaves native state
//     unchanged / cleanly reset as documented, and yields a bit-identical retry on success.
//   * Allocating `decode_block` and owned `const` / stateless APIs reject invalid inputs and
//     undersized external scratch BEFORE allocating large `K * S` output rows.
//   * Steady-state scatter `*_into`, flat `const` emit, stateless flat decode, and framing calls
//     perform zero Rust heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use serval::{
    FountainConfig, FountainDecodePlan, FountainDecoder, FountainEncoder, FountainPacketHeader,
    FountainRandomRepairIndex, RandomRepairIndexMode, RepairHeader, ServalError,
    StreamCompactFrame, StreamConfig, StreamDecoder, StreamEncoder, StreamRelativeFrame,
    StreamShortFrame,
};

struct FaultInjectingAlloc;

thread_local! {
    /// `< 0`: disarmed. `n >= 0`: the allocation that observes `0` fails; counts down per call.
    static FAIL_AFTER: Cell<isize> = const { Cell::new(-1) };
    /// Largest single allocation (bytes) observed while tracking is enabled.
    static MAX_ALLOC: Cell<usize> = const { Cell::new(0) };
    static TRACK: Cell<bool> = const { Cell::new(false) };
    /// Number of Rust allocations / reallocations observed while tracking is enabled.
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn should_fail(size: usize) -> bool {
    let _ = TRACK.try_with(|t| {
        if t.get() {
            let _ = MAX_ALLOC.try_with(|m| m.set(m.get().max(size)));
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
/// Runs `f` while counting Rust allocations; returns `(result, allocation_count)`.
fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK.with(|t| t.set(true));
    let r = f();
    TRACK.with(|t| t.set(false));
    (r, ALLOC_COUNT.with(Cell::get))
}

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
    //    Use a fresh cold handle per failure index so retained scratch capacity never masks
    //    later metadata allocations (`ptrs`, `lens`).
    let reference = enc_ref.emit_repair_batch(0, k).unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        let mut cold = FountainEncoder::new(k, s).unwrap();
        cold.encode_block(&srcs).unwrap();
        let before = cold.emitted_repairs();
        match with_failure_at(n, || cold.emit_repair_batch(0, k)) {
            Ok(rows) => {
                assert_eq!(rows, reference, "emit_repair_batch retry output differs");
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(
                    cold.emitted_repairs(),
                    before,
                    "OOM advanced emitted_repairs"
                );
                // Retrying on the same handle after OOM must succeed bit-identically.
                assert_eq!(cold.emit_repair_batch(0, k).unwrap(), reference);
                injected += 1;
            }
        }
    }
    assert!(succeeded, "emit_repair_batch OOM sweep did not terminate");
    assert!(
        injected >= (k as usize) + 3,
        "expected >= {} injectable allocations (rows + written + ptrs + lens), saw {injected}",
        (k as usize) + 3
    );

    // 2. FountainEncoder::emit_repair_set (unsorted, cross-tier, duplicate indices).
    let set: Vec<u32> = (0..k)
        .map(|i| (i * 7919) % 300 + if i % 9 == 0 { 70_000 } else { 0 })
        .collect();
    let reference = enc_ref.emit_repair_set(&set).unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        let mut cold = FountainEncoder::new(k, s).unwrap();
        cold.encode_block(&srcs).unwrap();
        let before = cold.emitted_repairs();
        match with_failure_at(n, || cold.emit_repair_set(&set)) {
            Ok(rows) => {
                assert_eq!(rows, reference, "emit_repair_set retry output differs");
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(cold.emitted_repairs(), before);
                injected += 1;
            }
        }
    }
    assert!(succeeded, "emit_repair_set OOM sweep did not terminate");
    assert!(injected >= (k as usize) + 3);

    // 3. FountainDecoder::decode_block: OOM always leaves a clean empty decoder.
    let repairs = enc_ref.emit_repair_batch(0, k).unwrap();
    let ids: Vec<u32> = (0..k)
        .map(|j| FountainEncoder::repair_packet_id(k, j).unwrap())
        .collect();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        let mut cold = FountainDecoder::new(k, s).unwrap();
        match with_failure_at(n, || cold.decode_block(&ids, &repairs)) {
            Ok(rows) => {
                assert_eq!(rows, srcs, "decode_block retry output differs");
                assert!(cold.can_decode());
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert!(!cold.can_decode(), "OOM left a populated decoder");
                assert_eq!(cold.received_count(), 0);
                injected += 1;
            }
        }
    }
    assert!(succeeded, "decode_block OOM sweep did not terminate");
    assert!(injected >= (k as usize) + 3);

    // 4. FountainDecoder::decode (incremental): OOM leaves the populated state untouched.
    let mut dec = FountainDecoder::new(k, s).unwrap();
    assert_eq!(dec.decode_block(&ids, &repairs).unwrap(), srcs);
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        let mut cold = FountainDecoder::new(k, s).unwrap();
        for (&id, rep) in ids.iter().zip(repairs.iter()) {
            cold.add_packet(id, rep).unwrap();
        }
        match with_failure_at(n, || cold.decode()) {
            Ok(rows) => {
                assert_eq!(rows, srcs);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert!(cold.can_decode(), "OOM disturbed incremental decoder state");
                assert_eq!(cold.received_count(), k);
                injected += 1;
            }
        }
    }
    assert!(succeeded, "decode OOM sweep did not terminate");
    assert!(injected >= (k as usize) + 2);
    assert!(dec.can_decode());

    // 4b. FountainEncoder::emit_repair (mutable single owned): OOM leaves emitted_repairs intact.
    let ref_single = enc.emit_repair(99).unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        let before = enc.emitted_repairs();
        match with_failure_at(n, || enc.emit_repair(99)) {
            Ok(pkt) => {
                assert_eq!(pkt, ref_single);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert_eq!(
                    enc.emitted_repairs(),
                    before,
                    "OOM mutated FountainEncoder::emitted_repairs"
                );
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "fountain emit_repair OOM sweep did not terminate"
    );
    assert!(injected >= 1);

    // 4c. FountainDecoder::decode_flat (owned flat): OOM leaves populated state intact.
    let expected_flat: Vec<u8> = srcs.iter().flat_map(|r| r.iter().copied()).collect();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || dec.decode_flat()) {
            Ok(flat) => {
                assert_eq!(flat, expected_flat);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory, "injection #{n}");
                assert!(dec.can_decode(), "OOM disturbed decode_flat state");
                assert_eq!(dec.received_count(), k);
                injected += 1;
            }
        }
    }
    assert!(succeeded, "decode_flat OOM sweep did not terminate");
    assert!(injected >= 1);
    drop(enc);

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
    let spkts: Vec<Vec<u8>> = (0..100u64).map(|q| make_packet(5000 + q, 41)).collect();
    let mut senc_ref = StreamEncoder::new(&cfg).unwrap();
    for (seq, p) in spkts.iter().enumerate() {
        senc_ref.add_source_packet(seq as u64, p).unwrap();
    }

    // 5. StreamEncoder::emit_repair_batch: fresh cold handle per failure index so every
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
    // Expect: out vec (1) + 70 rows (70) + ptrs (1) + lens (1) + native hdrs (1) = 74
    // (headers are deposited directly into `out[i].0` with zero separate Vec<RepairHeader>).
    assert!(
        injected >= 74,
        "expected >= 74 injectable allocations (incl. native hdrs table), saw {injected}"
    );

    // 6. StreamEncoder::emit_repair (single owned).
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

    // 6b. StreamDecoder::pop_recovered (owned FIFO pop): OOM leaves the pending recovery intact
    //     so the subsequent retry pops the exact same sequence number and payload.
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

/// Scatter `*_into` / batch APIs above the 64-entry on-stack fast path reuse per-handle FFI
/// scratch: after one warm-up call, a second identical-size call performs ZERO Rust heap
/// allocations. Error paths clear the scratch and leave the handle reusable.
#[test]
fn large_scatter_batches_are_allocation_free_in_steady_state() {
    let k = 70u32;
    let s = 33usize;
    let srcs: Vec<Vec<u8>> = (0..k).map(|i| make_packet(900 + u64::from(i), s)).collect();

    // encode_block (> 64 source pointers).
    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();
    enc.reset(k, s).unwrap();
    let (r, n) = count_allocs(|| enc.encode_block(&srcs));
    r.unwrap();
    assert_eq!(n, 0, "encode_block allocated {n} times in steady state");

    // emit_repair_batch_into / emit_repair_set_into (> 64 rows).
    let wire = FountainEncoder::max_repair_wire_bytes(s);
    let mut bufs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; wire]).collect();
    let mut written = vec![0usize; k as usize];
    let set: Vec<u32> = (0..k).map(|i| (i * 37) % 500).collect();
    for round in 0..2 {
        let mut outs: Vec<&mut [u8]> = bufs.iter_mut().map(|b| b.as_mut_slice()).collect();
        let (r, n) = count_allocs(|| enc.emit_repair_batch_into(0, &mut outs, &mut written));
        r.unwrap();
        if round == 1 {
            assert_eq!(
                n, 0,
                "emit_repair_batch_into allocated {n} times in steady state"
            );
        }
        let (r, n) = count_allocs(|| enc.emit_repair_set_into(&set, &mut outs, &mut written));
        r.unwrap();
        if round == 1 {
            assert_eq!(
                n, 0,
                "emit_repair_set_into allocated {n} times in steady state"
            );
        }
    }

    // decode_block_into / decode_into / decode_missing_into (> 64 rows).
    let repairs = enc.emit_repair_batch(0, k).unwrap();
    let ids: Vec<u32> = (0..k)
        .map(|j| FountainEncoder::repair_packet_id(k, j).unwrap())
        .collect();
    let mut dec = FountainDecoder::new(k, s).unwrap();
    let mut rows: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
    for round in 0..2 {
        {
            let mut outs: Vec<&mut [u8]> = rows.iter_mut().map(|v| v.as_mut_slice()).collect();
            let (r, n) = count_allocs(|| dec.decode_block_into(&ids, &repairs, &mut outs));
            r.unwrap();
            if round == 1 {
                assert_eq!(
                    n, 0,
                    "decode_block_into allocated {n} times in steady state"
                );
            }
            let (r, n) = count_allocs(|| dec.decode_into(&mut outs));
            r.unwrap();
            if round == 1 {
                assert_eq!(n, 0, "decode_into allocated {n} times in steady state");
            }
        }
        assert_eq!(rows, srcs);
        let mut opts: Vec<Option<&mut [u8]>> =
            rows.iter_mut().map(|v| Some(v.as_mut_slice())).collect();
        let (r, n) = count_allocs(|| dec.decode_missing_into(&mut opts));
        r.unwrap();
        if round == 1 {
            assert_eq!(
                n, 0,
                "decode_missing_into allocated {n} times in steady state"
            );
        }
    }
    // Error path above the fast path: scratch is cleared and the handle stays reusable.
    let mut bad = repairs.clone();
    bad[69] = vec![0u8; wire + 1];
    {
        let mut outs: Vec<&mut [u8]> = rows.iter_mut().map(|v| v.as_mut_slice()).collect();
        assert_eq!(
            dec.decode_block_into(&ids, &bad, &mut outs),
            Err(ServalError::InvalidSize)
        );
        assert!(!dec.can_decode());
        dec.decode_block_into(&ids, &repairs, &mut outs).unwrap();
    }
    assert_eq!(rows, srcs);

    // Stream: emit_repair_batch_into / emit_repair_batch_flat_into / add_repair_batch{,_flat}.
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
}

/// Const emit and stateless decode owned APIs survive every Rust allocation failure without
/// aborting or mutating encoder state; flat/external-scratch const emit, stateless decode, and
/// all Mode 1/2 framing profiles perform ZERO Rust heap allocations.
#[test]
fn const_emit_stateless_decode_and_framing_oom_and_zero_alloc() {
    let k = 70u32; // > 64 exercises heap pointer-table fallbacks as well as flat zero-alloc paths
    let s = 33usize;
    let wire = FountainEncoder::max_repair_wire_bytes(s);
    let srcs: Vec<Vec<u8>> = (0..k)
        .map(|i| make_packet(8000 + u64::from(i), s))
        .collect();
    let cfg = FountainConfig::default();

    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();
    let shared = enc.into_shared().unwrap();

    // 1. OOM sweep on SharedFountainEncoder const owned APIs (single, batch > 64, set > 64)
    let ref_one = shared.emit_repair_const(5, None).unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || shared.emit_repair_const(5, None)) {
            Ok(pkt) => {
                assert_eq!(pkt, ref_one);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                assert_eq!(shared.emitted_repairs(), 0);
                injected += 1;
            }
        }
    }
    assert!(succeeded, "emit_repair_const OOM sweep did not terminate");
    assert!(injected >= 1);

    let ref_batch = shared.emit_repair_batch_const(0, k, None, None).unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || shared.emit_repair_batch_const(0, k, None, None)) {
            Ok(rows) => {
                assert_eq!(rows, ref_batch);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                assert_eq!(shared.emitted_repairs(), 0);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "emit_repair_batch_const OOM sweep did not terminate"
    );
    assert!(injected >= (k as usize) + 3);

    let set: Vec<u32> = (0..k).map(|i| (i * 41) % 300).collect();
    let ref_set = shared.emit_repair_set_const(&set, None, None).unwrap();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || shared.emit_repair_set_const(&set, None, None)) {
            Ok(rows) => {
                assert_eq!(rows, ref_set);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                assert_eq!(shared.emitted_repairs(), 0);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "emit_repair_set_const OOM sweep did not terminate"
    );
    assert!(injected >= (k as usize) + 3);

    // 2. OOM sweep on owned FountainDecoder::decode_block_stateless (> 64 rows)
    let ids: Vec<u32> = (0..k)
        .map(|j| FountainEncoder::repair_packet_id(k, j).unwrap())
        .collect();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || {
            FountainDecoder::decode_block_stateless(k, s, &cfg, &ids, &ref_batch, None, None)
        }) {
            Ok((rows, stats)) => {
                assert_eq!(rows, srcs);
                assert_eq!(stats.lost_source_count, k);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "decode_block_stateless OOM sweep did not terminate"
    );
    assert!(injected >= (k as usize) + 3);

    // 2b. Any undersized external scratch (0 B, 64 B, and exact req - 1) fails BEFORE allocating
    //     large output rows across all 4 owned const / stateless APIs.
    let big_k = 3u32;
    let big_s = 1 << 20;
    let big_srcs = vec![vec![0x3Cu8; big_s]; big_k as usize];
    let mut big_enc = FountainEncoder::new(big_k, big_s).unwrap();
    big_enc.encode_block(&big_srcs).unwrap();
    let big_shared = big_enc.into_shared().unwrap();
    let mut scratch64 = [0u8; 64];
    for sc in [&mut [][..], &mut scratch64[..]] {
        let (r, max_alloc) = with_alloc_tracking(|| big_shared.emit_repair_const(0, Some(sc)));
        assert_eq!(r, Err(ServalError::WorkspaceTooSmall));
        assert!(max_alloc < big_s);
        let (r, max_alloc) =
            with_alloc_tracking(|| big_shared.emit_repair_batch_const(0, big_k, None, Some(sc)));
        assert_eq!(r, Err(ServalError::WorkspaceTooSmall));
        assert!(max_alloc < big_s);
        let (r, max_alloc) =
            with_alloc_tracking(|| big_shared.emit_repair_set_const(&[0, 1], None, Some(sc)));
        assert_eq!(r, Err(ServalError::WorkspaceTooSmall));
        assert!(max_alloc < big_s);
        let (r, max_alloc) = with_alloc_tracking(|| {
            FountainDecoder::decode_block_stateless(
                big_k,
                big_s,
                &cfg,
                &[0, 1, 2],
                &big_srcs,
                None,
                Some(sc),
            )
        });
        assert_eq!(r, Err(ServalError::WorkspaceTooSmall));
        assert!(max_alloc < big_s);
    }

    // 3. Zero Rust heap allocations for external-scratch const flat emits, stateless flat decode
    //    (> 64 rows!), and all Mode 1 / Mode 2 framing helpers.
    let sc1_len = FountainEncoder::const_emit_scratch_bytes(k, s, 1).unwrap();
    let scb_len = FountainEncoder::const_emit_batch_scratch_bytes(k, s, k, 1).unwrap();
    let scs_len = FountainEncoder::const_emit_set_scratch_bytes(k, s, k, 1).unwrap();
    let scd_len = FountainDecoder::decode_block_stateless_scratch_bytes(k, s, k, &cfg, 1).unwrap();
    let mut sc1 = vec![0u8; sc1_len];
    let mut scb = vec![0u8; scb_len];
    let mut scs = vec![0u8; scs_len];
    let mut scd = vec![0u8; scd_len];

    let mut one_buf = vec![0u8; wire];
    let (r, n) = count_allocs(|| shared.emit_repair_const_into(5, &mut one_buf, Some(&mut sc1)));
    let w = r.unwrap();
    assert_eq!(n, 0, "emit_repair_const_into allocated {n} times");
    assert_eq!(&one_buf[..w], ref_one.as_slice());

    let mut flat_b = vec![0u8; (k as usize) * wire];
    let mut wlens_batch = vec![0usize; k as usize];
    let (r, n) = count_allocs(|| {
        shared.emit_repair_batch_flat_const_into(
            0,
            k,
            &mut flat_b,
            0,
            &mut wlens_batch,
            None,
            Some(&mut scb),
        )
    });
    r.unwrap();
    assert_eq!(
        n, 0,
        "emit_repair_batch_flat_const_into allocated {n} times"
    );
    for i in 0..(k as usize) {
        assert_eq!(wlens_batch[i], ref_batch[i].len());
        assert_eq!(
            &flat_b[i * wire..i * wire + wlens_batch[i]],
            ref_batch[i].as_slice()
        );
    }

    let mut flat_s = vec![0u8; (k as usize) * wire];
    let mut wlens_set = vec![0usize; k as usize];
    let (r, n) = count_allocs(|| {
        shared.emit_repair_set_flat_const_into(
            &set,
            &mut flat_s,
            0,
            &mut wlens_set,
            None,
            Some(&mut scs),
        )
    });
    r.unwrap();
    assert_eq!(n, 0, "emit_repair_set_flat_const_into allocated {n} times");
    for i in 0..(k as usize) {
        assert_eq!(wlens_set[i], ref_set[i].len());
        assert_eq!(
            &flat_s[i * wire..i * wire + wlens_set[i]],
            ref_set[i].as_slice()
        );
    }

    let mut decoded_flat = vec![0u8; (k as usize) * s];
    let (r, n) = count_allocs(|| {
        FountainDecoder::decode_block_stateless_flat_into(
            k,
            s,
            &cfg,
            &ids,
            &flat_b,
            0,
            Some(&wlens_batch),
            &mut decoded_flat,
            0,
            None,
            Some(&mut scd),
        )
    });
    let st = r.unwrap();
    assert_eq!(n, 0, "decode_block_stateless_flat_into allocated {n} times");
    assert_eq!(st.lost_source_count, k);
    for i in 0..(k as usize) {
        assert_eq!(&decoded_flat[i * s..(i + 1) * s], srcs[i].as_slice());
    }

    // Mode 1 & Mode 2 compact/session/short/relative framing: strictly 0 Rust allocations!
    let fh = FountainPacketHeader::new(42, 7, k, s).unwrap();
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
        let w = fh.write_compact_to(&mut fbuf)?;
        let (h2, _) = FountainPacketHeader::from_compact_slice(&fbuf[..w])?;
        assert_eq!(h2, fh);
        let w = fh.write_session_id4_to(&mut fbuf)?;
        assert_eq!(
            FountainPacketHeader::from_session_id4_slice(&fbuf[..w], 42, k, s as u32)?,
            fh
        );
        let w = fh.write_session_blk16_id4_to(&mut fbuf)?;
        assert_eq!(
            FountainPacketHeader::from_session_blk16_id4_slice(&fbuf[..w], k, s as u32)?,
            fh
        );
        let w = fh.write_session_blk32_id4_to(&mut fbuf)?;
        assert_eq!(
            FountainPacketHeader::from_session_blk32_id4_slice(&fbuf[..w], k, s as u32)?,
            fh
        );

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

/// Wave-D OOM resilience, pre-allocation scratch preflight, and zero-Rust-allocation proofs for
/// `FountainRandomRepairIndex` (`F2-A`), `FountainDecoder::verify_extra_packet` (`7.4a`), and
/// `FountainDecodePlan` (`7.5a`).
#[test]
fn wave_d_oom_and_zero_alloc() {
    let k = 70u32; // > 64 exercises heap pointer-table fallbacks as well as flat zero-alloc paths
    let s = 37usize;
    let wire = FountainEncoder::max_repair_wire_bytes(s);
    let srcs: Vec<Vec<u8>> = (0..k)
        .map(|i| make_packet(9000 + u64::from(i), s))
        .collect();
    let cfg = FountainConfig::default();

    let mut enc = FountainEncoder::new(k, s).unwrap();
    enc.encode_block(&srcs).unwrap();

    // 1. FountainRandomRepairIndex: 0 Rust allocs on new + emit_repair_into; OOM sweep on emit_repair
    let idx_init_len =
        FountainRandomRepairIndex::init_scratch_bytes(k, s, RandomRepairIndexMode::Balanced, 1)
            .unwrap();
    let idx_emit_len =
        FountainRandomRepairIndex::emit_scratch_bytes(k, s, RandomRepairIndexMode::Balanced, 1)
            .unwrap();
    let mut idx_init_sc = vec![0u8; idx_init_len];
    let mut idx_emit_sc = vec![0u8; idx_emit_len];

    let (idx_res, n_alloc) = count_allocs(|| {
        FountainRandomRepairIndex::new(
            &enc,
            RandomRepairIndexMode::Balanced,
            None,
            Some(&mut idx_init_sc),
        )
    });
    let idx = idx_res.unwrap();
    assert_eq!(
        n_alloc, 0,
        "FountainRandomRepairIndex::new allocated {n_alloc} times"
    );

    let ref_rep = enc.emit_repair_const(70_005, None).unwrap();
    let mut out_rep = vec![0u8; wire];
    let (r, n_alloc) =
        count_allocs(|| idx.emit_repair_into(70_005, &mut out_rep, None, Some(&mut idx_emit_sc)));
    let w = r.unwrap();
    assert_eq!(
        n_alloc, 0,
        "FountainRandomRepairIndex::emit_repair_into allocated {n_alloc} times"
    );
    assert_eq!(&out_rep[..w], ref_rep.as_slice());

    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || idx.emit_repair(70_005, None, Some(&mut idx_emit_sc))) {
            Ok(pkt) => {
                assert_eq!(pkt, ref_rep);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "FountainRandomRepairIndex::emit_repair OOM sweep did not terminate"
    );
    assert!(injected >= 1);

    // 2. FountainDecoder::verify_extra_packet: strictly 0 Rust allocations on Ok(true) and Ok(false)
    let mut dec = FountainDecoder::new(k, s).unwrap();
    for i in 0..(k - 4) {
        dec.add_packet(i, &srcs[i as usize]).unwrap();
    }
    for j in 0..4u32 {
        let r = enc.emit_repair_const(j, None).unwrap();
        let pid = FountainEncoder::repair_packet_id(k, j).unwrap();
        dec.add_packet(pid, &r).unwrap();
    }
    let extra_pid = FountainEncoder::repair_packet_id(k, 10).unwrap();
    let extra_good = enc.emit_repair_const(10, None).unwrap();
    let mut extra_bad = extra_good.clone();
    extra_bad[s / 2] ^= 0x04;
    let ver_sc_len = FountainDecoder::verify_extra_scratch_bytes(k, s, &cfg, 1).unwrap();
    let mut ver_sc = vec![0u8; ver_sc_len];

    let (r_ok, n_ok) =
        count_allocs(|| dec.verify_extra_packet(extra_pid, &extra_good, None, Some(&mut ver_sc)));
    assert_eq!(r_ok, Ok(true));
    assert_eq!(
        n_ok, 0,
        "verify_extra_packet Ok(true) allocated {n_ok} times"
    );

    let (r_bad, n_bad) =
        count_allocs(|| dec.verify_extra_packet(extra_pid, &extra_bad, None, Some(&mut ver_sc)));
    assert_eq!(r_bad, Ok(false));
    assert_eq!(
        n_bad, 0,
        "verify_extra_packet Ok(false) allocated {n_bad} times"
    );

    // 3. FountainDecodePlan: 0 Rust allocs on new + decode_stripe_flat_into (> 64!) + small-K scatter,
    //    and full OOM sweep on owned decode_stripe (> 64 rows).
    let mut plan_ids = Vec::new();
    let mut plan_pkts = Vec::new();
    for i in 0..k {
        if i % 5 != 0 {
            plan_ids.push(i);
            plan_pkts.push(srcs[i as usize].clone());
        }
    }
    let lost = (k as usize) - plan_ids.len();
    for j in 0..(lost as u32) {
        plan_ids.push(FountainEncoder::repair_packet_id(k, j).unwrap());
        plan_pkts.push(enc.emit_repair_const(j, None).unwrap());
    }
    let plan_init_len = FountainDecodePlan::init_scratch_bytes(k, &plan_ids, &cfg, 1).unwrap();
    let mut plan_init_sc = vec![0u8; plan_init_len];
    let (plan_res, n_alloc) =
        count_allocs(|| FountainDecodePlan::new(k, &plan_ids, &cfg, None, Some(&mut plan_init_sc)));
    let plan = plan_res.unwrap();
    assert_eq!(
        n_alloc, 0,
        "FountainDecodePlan::new allocated {n_alloc} times"
    );

    let plan_sc_len = plan.plan_stripe_scratch_bytes(s, 1);
    let mut plan_sc = vec![0u8; plan_sc_len];

    // Contiguous multi-stripe decode at K = 70 (> 64): strictly 0 Rust heap allocations!
    let mut flat_in = vec![0u8; plan_pkts.len() * wire];
    let mut flat_lens = vec![0usize; plan_pkts.len()];
    for (i, p) in plan_pkts.iter().enumerate() {
        flat_in[i * wire..i * wire + p.len()].copy_from_slice(p);
        flat_lens[i] = p.len();
    }
    let mut flat_out = vec![0u8; (k as usize) * s];
    let (r_flat, n_flat) = count_allocs(|| {
        plan.decode_stripe_flat_into(
            s,
            &flat_in,
            0,
            Some(&flat_lens),
            &mut flat_out,
            0,
            None,
            Some(&mut plan_sc),
        )
    });
    let st_flat = r_flat.unwrap();
    assert_eq!(
        n_flat, 0,
        "FountainDecodePlan::decode_stripe_flat_into allocated {n_flat} times"
    );
    assert_eq!(st_flat.lost_source_count as usize, lost);
    for i in 0..(k as usize) {
        assert_eq!(&flat_out[i * s..(i + 1) * s], srcs[i].as_slice());
    }

    // Small-K (<= 64) scatter decode_stripe_into AND decode_stripe_missing_into: 0 Rust allocs!
    let sk = 16u32;
    let s_srcs: Vec<Vec<u8>> = (0..sk)
        .map(|i| make_packet(9500 + u64::from(i), s))
        .collect();
    let mut s_enc = FountainEncoder::new(sk, s).unwrap();
    s_enc.encode_block(&s_srcs).unwrap();
    let mut s_ids = Vec::new();
    let mut s_pkts = Vec::new();
    for i in 2..sk {
        s_ids.push(i);
        s_pkts.push(s_srcs[i as usize].clone());
    }
    for j in 0..2u32 {
        s_ids.push(FountainEncoder::repair_packet_id(sk, j).unwrap());
        s_pkts.push(s_enc.emit_repair_const(j, None).unwrap());
    }
    let s_plan = FountainDecodePlan::new(sk, &s_ids, &cfg, None, None).unwrap();
    let mut s_plan_sc = vec![0u8; s_plan.plan_stripe_scratch_bytes(s, 1)];
    let mut s_out_vecs: Vec<Vec<u8>> = (0..sk).map(|_| vec![0u8; s]).collect();
    let mut s_out_refs: Vec<&mut [u8]> = s_out_vecs.iter_mut().map(Vec::as_mut_slice).collect();
    let (r_sc, n_sc) = count_allocs(|| {
        s_plan.decode_stripe_into(s, &s_pkts, &mut s_out_refs, None, Some(&mut s_plan_sc))
    });
    r_sc.unwrap();
    assert_eq!(
        n_sc, 0,
        "FountainDecodePlan::decode_stripe_into (K<=64) allocated {n_sc} times"
    );
    assert_eq!(s_out_vecs, s_srcs);

    let mut s_miss_vecs: Vec<Vec<u8>> = (0..sk).map(|_| vec![0xAAu8; s]).collect();
    {
        let mut s_miss_opts: Vec<Option<&mut [u8]>> = s_miss_vecs
            .iter_mut()
            .enumerate()
            .map(|(i, v)| if i < 2 { Some(v.as_mut_slice()) } else { None })
            .collect();
        let (r_ms, n_ms) = count_allocs(|| {
            s_plan.decode_stripe_missing_into(
                s,
                &s_pkts,
                &mut s_miss_opts,
                None,
                Some(&mut s_plan_sc),
            )
        });
        r_ms.unwrap();
        assert_eq!(
            n_ms, 0,
            "FountainDecodePlan::decode_stripe_missing_into (K<=64) allocated {n_ms} times"
        );
    }
    for (i, row) in s_miss_vecs.iter().enumerate() {
        if i < 2 {
            assert_eq!(*row, s_srcs[i]);
        } else {
            assert!(row.iter().all(|&b| b == 0xAA), "surviving slot {i} mutated");
        }
    }

    // OOM sweeps on K = 70 (> 64) scatter fallback paths: decode_stripe_into & decode_stripe_missing_into
    let mut k_out_vecs: Vec<Vec<u8>> = (0..k).map(|_| vec![0u8; s]).collect();
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        for v in &mut k_out_vecs {
            v.fill(0xEE);
        }
        let mut k_out_refs: Vec<&mut [u8]> = k_out_vecs.iter_mut().map(Vec::as_mut_slice).collect();
        match with_failure_at(n, || {
            plan.decode_stripe_into(s, &plan_pkts, &mut k_out_refs, None, Some(&mut plan_sc))
        }) {
            Ok(st) => {
                assert_eq!(st.lost_source_count as usize, lost);
                assert_eq!(k_out_vecs, srcs);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "FountainDecodePlan::decode_stripe_into (K>64) OOM sweep did not terminate"
    );
    assert!(injected >= 3);

    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        for v in &mut k_out_vecs {
            v.fill(0xAA);
        }
        let res = {
            let mut k_miss_opts: Vec<Option<&mut [u8]>> = k_out_vecs
                .iter_mut()
                .enumerate()
                .map(|(i, v)| {
                    if i % 5 != 0 {
                        None
                    } else {
                        Some(v.as_mut_slice())
                    }
                })
                .collect();
            with_failure_at(n, || {
                plan.decode_stripe_missing_into(
                    s,
                    &plan_pkts,
                    &mut k_miss_opts,
                    None,
                    Some(&mut plan_sc),
                )
            })
        };
        match res {
            Ok(st) => {
                assert_eq!(st.lost_source_count as usize, lost);
                for (i, row) in k_out_vecs.iter().enumerate() {
                    if i % 5 != 0 {
                        assert!(row.iter().all(|&b| b == 0xAA), "surviving slot {i} mutated");
                    } else {
                        assert_eq!(*row, srcs[i]);
                    }
                }
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "FountainDecodePlan::decode_stripe_missing_into (K>64) OOM sweep did not terminate"
    );
    assert!(injected >= 3);

    // OOM sweep on owned FountainDecodePlan::decode_stripe (K = 70 > 64)
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || plan.decode_stripe(s, &plan_pkts, None, None)) {
            Ok((rows, st)) => {
                assert_eq!(rows, srcs);
                assert_eq!(st.lost_source_count as usize, lost);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "FountainDecodePlan::decode_stripe OOM sweep did not terminate"
    );
    assert!(injected >= (k as usize) + 3);

    // OOM sweep on FountainDecodePlan::new with > 1,024 mixed input packets (PlanWireMask::Heap)
    // proves fallible heap-mask allocation returns OutOfMemory cleanly without leaking native handles.
    let heap_k = 1025u32;
    let mut heap_ids: Vec<u32> = (1..heap_k).collect();
    heap_ids.push(FountainEncoder::repair_packet_id(heap_k, 80_000).unwrap());
    let heap_init_len = FountainDecodePlan::init_scratch_bytes(heap_k, &heap_ids, &cfg, 1).unwrap();
    let mut heap_init_sc = vec![0u8; heap_init_len];
    let mut injected = 0usize;
    let mut succeeded = false;
    for n in 0..MAX_INJECTIONS {
        match with_failure_at(n, || {
            FountainDecodePlan::new(heap_k, &heap_ids, &cfg, None, Some(&mut heap_init_sc))
        }) {
            Ok(hp) => {
                assert_eq!(hp.source_count(), heap_k);
                succeeded = true;
                break;
            }
            Err(e) => {
                assert_eq!(e, ServalError::OutOfMemory);
                injected += 1;
            }
        }
    }
    assert!(
        succeeded,
        "FountainDecodePlan::new (>1024 mixed) OOM sweep did not terminate"
    );
    assert!(injected >= 1);

    // 4. Undersized external scratch (0 B, 64 B, and exact - 1) AND unpadded odd-S Tier-16/32
    //    repairs fail BEFORE allocating large output rows on BOTH
    //    FountainRandomRepairIndex::emit_repair and FountainDecodePlan::decode_stripe!
    let big_k = 3u32;
    let big_s = 1 << 20;
    let big_srcs = vec![vec![0x5Au8; big_s]; big_k as usize];
    let mut big_enc = FountainEncoder::new(big_k, big_s).unwrap();
    big_enc.encode_block(&big_srcs).unwrap();
    let big_idx =
        FountainRandomRepairIndex::new(&big_enc, RandomRepairIndexMode::Compact, None, None)
            .unwrap();
    let idx_req = FountainRandomRepairIndex::emit_scratch_bytes(
        big_k,
        big_s,
        RandomRepairIndexMode::Compact,
        1,
    )
    .unwrap();
    let mut idx_short = vec![0u8; idx_req - 1];
    let mut scratch64 = [0u8; 64];
    for sc in [&mut [][..], &mut scratch64[..], &mut idx_short[..]] {
        let (r, max_alloc) = with_alloc_tracking(|| big_idx.emit_repair(0, None, Some(sc)));
        assert_eq!(r, Err(ServalError::WorkspaceTooSmall));
        assert_eq!(
            max_alloc, 0,
            "emit_repair allocated {max_alloc} B before rejecting undersized scratch"
        );
    }

    let big_plan = FountainDecodePlan::new(big_k, &[0, 1, 2], &cfg, None, None).unwrap();
    let plan_req = big_plan.plan_stripe_scratch_bytes(big_s, 1);
    let mut plan_short = vec![0u8; plan_req - 1];
    for sc in [&mut [][..], &mut scratch64[..], &mut plan_short[..]] {
        let (r, max_alloc) =
            with_alloc_tracking(|| big_plan.decode_stripe(big_s, &big_srcs, None, Some(sc)));
        assert_eq!(r, Err(ServalError::WorkspaceTooSmall));
        assert_eq!(
            max_alloc, 0,
            "decode_stripe (K<=64) allocated {max_alloc} B before rejecting undersized scratch"
        );
    }

    // Odd big_s = (1 MiB + 1): an unpadded big_s-byte Tier-3 repair MUST be rejected with
    // InvalidSize BEFORE allocating K * big_s output rows (both with scratch=None and Some(&mut [])).
    let big_s_odd = (1 << 20) + 1;
    let t3_pid = FountainEncoder::repair_packet_id(big_k, 70_000).unwrap();
    let big_t3_plan = FountainDecodePlan::new(big_k, &[0, 1, t3_pid], &cfg, None, None).unwrap();
    let unpadded_pkts = vec![vec![0x5Au8; big_s_odd]; big_k as usize];
    for sc_opt in [None, Some(&mut [][..])] {
        let (r, max_alloc) = with_alloc_tracking(|| {
            big_t3_plan.decode_stripe(big_s_odd, &unpadded_pkts, None, sc_opt)
        });
        assert_eq!(r, Err(ServalError::InvalidSize));
        assert_eq!(
            max_alloc, 0,
            "decode_stripe allocated {max_alloc} B before rejecting unpadded Tier-3 repair"
        );
    }
}
