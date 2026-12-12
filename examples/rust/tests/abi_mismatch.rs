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
    host_max_isa, host_max_isa_name, isa_supported, set_forced_isa, version, FountainCachePolicy,
    FountainConfig, FountainDecodePlan, FountainDecoder, FountainEncoder, FountainPacketHeader,
    FountainRandomRepairIndex, IsaLevel, RandomRepairIndexMode, RepairHeader, ServalError,
    StreamCompactFrame, StreamConfig, StreamDecoder, StreamEncoder, StreamRelativeFrame,
    StreamShortFrame, ThreadPool, EXPECTED_C_ABI_VERSION,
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

    let fcfg = FountainConfig::default();
    assert_eq!(ThreadPool::new(1).err(), Some(expected_err));
    assert_eq!(FountainEncoder::new(4, 16).err(), Some(expected_err));
    assert_eq!(
        FountainEncoder::with_config(4, 16, &fcfg).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainEncoder::with_policy(4, 16, &fcfg, FountainCachePolicy::NoDfs).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainEncoder::workspace_bytes_with_policy(4, 16, &fcfg, FountainCachePolicy::NoDfs)
            .err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainEncoder::workspace_bytes_with_policy(
            4,
            16,
            &fcfg.with_incremental_epoch_rebase(true),
            FountainCachePolicy::NoDfs,
        )
        .err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainEncoder::emit_scratch_bytes_with_policy(4, 16, 1, FountainCachePolicy::NoDfs).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainEncoder::const_emit_scratch_bytes(4, 16, 1).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainEncoder::const_emit_batch_scratch_bytes(4, 16, 2, 1).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainEncoder::const_emit_set_scratch_bytes(4, 16, 2, 1).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainRandomRepairIndex::workspace_bytes(4, 16, RandomRepairIndexMode::Balanced).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainRandomRepairIndex::init_scratch_bytes(4, 16, RandomRepairIndexMode::Balanced, 1)
            .err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainRandomRepairIndex::emit_scratch_bytes(4, 16, RandomRepairIndexMode::Balanced, 1)
            .err(),
        Some(expected_err)
    );
    assert_eq!(FountainDecoder::new(4, 16).err(), Some(expected_err));
    assert_eq!(
        FountainDecoder::with_config(4, 16, &fcfg).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainDecoder::verify_extra_scratch_bytes(4, 16, &fcfg, 1).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainDecodePlan::workspace_bytes(4, &[0, 1, 2, 3], &fcfg).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainDecodePlan::init_scratch_bytes(4, &[0, 1, 2, 3], &fcfg, 1).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainDecodePlan::stripe_scratch_bytes(4, 16, 4, &fcfg, 1).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainDecodePlan::new(4, &[0, 1, 2, 3], &fcfg, None, None).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainDecoder::decode_block_stateless_scratch_bytes(4, 16, 4, &fcfg, 1).err(),
        Some(expected_err)
    );
    let mut out_flat = [0u8; 64];
    let mut r0 = [0u8; 16];
    let mut r1 = [0u8; 16];
    let mut r2 = [0u8; 16];
    let mut r3 = [0u8; 16];
    {
        let mut outs: [&mut [u8]; 4] = [&mut r0, &mut r1, &mut r2, &mut r3];
        assert_eq!(
            FountainDecoder::decode_block_stateless_into(
                4,
                16,
                &fcfg,
                &[],
                &[] as &[&[u8]],
                &mut outs,
                None,
                None,
            )
            .err(),
            Some(expected_err)
        );
    }
    {
        let mut opts: [Option<&mut [u8]>; 4] = [None, None, None, None];
        assert_eq!(
            FountainDecoder::decode_block_stateless_missing_into(
                4,
                16,
                &fcfg,
                &[],
                &[] as &[&[u8]],
                &mut opts,
                None,
                None,
            )
            .err(),
            Some(expected_err)
        );
    }
    assert_eq!(
        FountainDecoder::decode_block_stateless_flat_into(
            4,
            16,
            &fcfg,
            &[],
            &[],
            0,
            None,
            &mut out_flat,
            0,
            None,
            None,
        )
        .err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainDecoder::decode_block_stateless(4, 16, &fcfg, &[], &[] as &[&[u8]], None, None,)
            .err(),
        Some(expected_err)
    );

    // Mode 1 compact & session framing entrypoints
    let fh = FountainPacketHeader::new(1, 0, 4, 16).unwrap();
    let mut buf = [0u8; 32];
    assert_eq!(
        FountainPacketHeader::compact_size_from_tag(0).err(),
        Some(expected_err)
    );
    assert_eq!(fh.compact_size().err(), Some(expected_err));
    assert_eq!(fh.write_compact_to(&mut buf).err(), Some(expected_err));
    assert_eq!(
        FountainPacketHeader::from_compact_slice(&buf).err(),
        Some(expected_err)
    );
    assert_eq!(fh.write_session_id4_to(&mut buf).err(), Some(expected_err));
    assert_eq!(
        FountainPacketHeader::from_session_id4_slice(&buf, 1, 4, 16).err(),
        Some(expected_err)
    );
    assert_eq!(
        fh.write_session_blk16_id4_to(&mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainPacketHeader::from_session_blk16_id4_slice(&buf, 4, 16).err(),
        Some(expected_err)
    );
    assert_eq!(
        fh.write_session_blk32_id4_to(&mut buf).err(),
        Some(expected_err)
    );
    assert_eq!(
        FountainPacketHeader::from_session_blk32_id4_slice(&buf, 4, 16).err(),
        Some(expected_err)
    );

    // Mode 2 handles and compact / short / relative framing entrypoints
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
