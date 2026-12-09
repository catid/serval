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
// mismatch (the `OnceLock` starts uninitialized in this process). The test proves every
// ABI-dependent free function and every handle constructor is gated by it: removing
// `check_abi()` from any of them, or making the initializer accept every version, fails this test.

#![allow(unknown_lints, unexpected_cfgs)]
#![cfg(serval_abi_mismatch_test)]

use serval::{
    abi_version, active_isa, active_isa_name, check_abi, clear_forced_isa, has_forced_isa,
    host_max_isa, host_max_isa_name, isa_supported, set_forced_isa, version, FountainConfig,
    FountainDecoder, FountainEncoder, IsaLevel, ServalError, StreamConfig, StreamDecoder,
    StreamEncoder, EXPECTED_C_ABI_VERSION,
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
    assert_eq!(FountainEncoder::new(4, 16).err(), Some(expected_err));
    assert_eq!(
        FountainEncoder::with_config(4, 16, &fcfg).err(),
        Some(expected_err)
    );
    assert_eq!(FountainDecoder::new(4, 16).err(), Some(expected_err));
    assert_eq!(
        FountainDecoder::with_config(4, 16, &fcfg).err(),
        Some(expected_err)
    );
    let scfg = StreamConfig::new(32, 16);
    assert_eq!(StreamEncoder::new(&scfg).err(), Some(expected_err));
    assert_eq!(StreamDecoder::new(&scfg).err(), Some(expected_err));
}
