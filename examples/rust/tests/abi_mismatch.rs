// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Dedicated isolated integration-test binary (separate OS process with a single #[test]). It is
// compiled to an empty test binary unless the crate is built with the test-only rustc cfg (NOT a
// Cargo feature, so `--all-features` / feature unification can never enable it):
//
//     RUSTFLAGS="--cfg serval_abi_mismatch_test" cargo test --test abi_mismatch
//
// The cfg makes the bootstrap version fed to the PRODUCTION `check_abi()` initializer report a
// mismatch (the `OnceLock` starts uninitialized in this process). The test proves every directly
// reachable ABI-dependent free function and constructor is gated by it (the 4 `with_pool`
// constructors also call `check_abi()?`, and are unreachable without a `ThreadPool`, whose own
// constructor is rejected here).

#![allow(unknown_lints, unexpected_cfgs)]
#![cfg(serval_abi_mismatch_test)]

use serval::{
    abi_version, active_isa, active_isa_name, check_abi, clear_forced_isa, has_forced_isa,
    host_max_isa, host_max_isa_name, isa_supported, set_forced_isa, version, IsaLevel,
    RepairHeader, ServalError, StreamCompactFrame, StreamConfig, StreamDecoder, StreamEncoder,
    StreamRelativeFrame, StreamShortFrame, ThreadPool, EXPECTED_C_ABI_VERSION,
};

#[test]
fn production_abi_gate_blocks_every_entrypoint_on_mismatch() {
    let expected_err = ServalError::AbiVersionMismatch {
        expected: EXPECTED_C_ABI_VERSION,
        found: EXPECTED_C_ABI_VERSION ^ 0xDEAD_0000,
    };

    // The public bootstrap query remains callable and reports the real linked version.
    assert_eq!(abi_version(), EXPECTED_C_ABI_VERSION);

    // First call runs the production initializer; the second must hit the cached result.
    assert_eq!(check_abi(), Err(expected_err));
    assert_eq!(check_abi(), Err(expected_err));

    assert_eq!(version().err(), Some(expected_err));
    assert_eq!(active_isa().err(), Some(expected_err));
    assert_eq!(host_max_isa().err(), Some(expected_err));
    assert_eq!(active_isa_name().err(), Some(expected_err));
    assert_eq!(host_max_isa_name().err(), Some(expected_err));
    assert_eq!(isa_supported(IsaLevel::Scalar).err(), Some(expected_err));
    assert_eq!(has_forced_isa().err(), Some(expected_err));
    // SAFETY: Isolated single-test process; the gate rejects before any global state mutation.
    unsafe {
        assert_eq!(set_forced_isa(IsaLevel::Scalar).err(), Some(expected_err));
        assert_eq!(clear_forced_isa().err(), Some(expected_err));
    }

    assert_eq!(ThreadPool::new(1).err(), Some(expected_err));

    // Mode 2 handles and compact / short / relative framing entrypoints
    let mut buf = [0u8; 32];
    let scfg = StreamConfig::new(32, 16);
    assert_eq!(StreamEncoder::new(&scfg).err(), Some(expected_err));
    assert_eq!(StreamDecoder::new(&scfg).err(), Some(expected_err));

    let rh = RepairHeader {
        win_start: 0,
        win_end_exclusive: 16,
        repair_seq: 0,
        repair_coord: 0x8000,
        flags: 0,
        reserved: 0,
    };
    assert_eq!(rh.is_canonical_anchored().err(), Some(expected_err));
    assert_eq!(rh.compact_size().err(), Some(expected_err));
    assert_eq!(rh.write_compact_to(&mut buf).err(), Some(expected_err));
    assert_eq!(
        RepairHeader::from_compact_slice(&buf).err(),
        Some(expected_err)
    );
    assert_eq!(rh.relative_size().err(), Some(expected_err));
    assert_eq!(rh.write_relative_to(&mut buf).err(), Some(expected_err));
    assert_eq!(
        RepairHeader::from_relative_slice(&buf, 0, 16).err(),
        Some(expected_err)
    );

    assert_eq!(
        StreamCompactFrame::size_from_prefix(&buf).err(),
        Some(expected_err)
    );
    assert_eq!(StreamCompactFrame::source_size(0).err(), Some(expected_err));
    assert_eq!(
        StreamCompactFrame::repair_size(&rh).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamCompactFrame::write_source_to(0, &mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamCompactFrame::write_repair_to(&rh, &mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamCompactFrame::from_slice(&buf).err(),
        Some(expected_err)
    );

    assert_eq!(
        StreamShortFrame::size_from_prefix(&buf).err(),
        Some(expected_err)
    );
    assert_eq!(StreamShortFrame::source_size(0).err(), Some(expected_err));
    assert_eq!(StreamShortFrame::repair_size(&rh).err(), Some(expected_err));
    assert_eq!(
        StreamShortFrame::write_source_to(0, &mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamShortFrame::write_repair_to(&rh, &mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(StreamShortFrame::from_slice(&buf).err(), Some(expected_err));

    assert_eq!(
        StreamRelativeFrame::size_from_prefix(&buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamRelativeFrame::source_size(0).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamRelativeFrame::repair_size(&rh).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamRelativeFrame::write_source_to(0, &mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamRelativeFrame::write_repair_to(&rh, &mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        StreamRelativeFrame::from_slice(&buf, 0, 16).err(),
        Some(expected_err)
    );
}
