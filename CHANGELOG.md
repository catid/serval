# Changelog

All notable changes to Serval (`cheetah-rateless`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and public ABI compatibility tracks `SERVAL_C_ABI_VERSION` in [include/serval/serval_c.h](include/serval/serval_c.h).

## [Unreleased]

### Added
- **Automated CI, ELF ISA Audit & Release Governance:**
  - Zero-dependency Python 3.9+ ELF x86-64 ISA purity, COMDAT/static-constructor, Hooks-OFF symbol hygiene, and C99 ABI export auditor (`tests/audit_isa.py`).
  - GitHub Actions CI workflow (`.github/workflows/ci.yml`) covering GCC and Clang Release builds (`-DSERVAL_NO_CHEETAH_ALIAS=1 -Wpedantic -Werror`), Hooks-OFF ELF ISA purity audits, relocated pure-C installed consumers (`-fshort-enums`), GCC `_GLIBCXX_DEBUG` + ASan/UBSan/LSan, Clang ASan/UBSan/LSan and TSan, Clang `libFuzzer` smoke runs, and Python (`3.9`/`3.12`/`3.13`, NumPy-off & NumPy-on), Rust (`1.75` MSRV + stable, shared/static + ABI-mismatch gate), and Go (`-race`, `cgocheck2`, static) bindings.
  - Vulnerability disclosure and integrator security policy (`SECURITY.md`) and changelog (`CHANGELOG.md`).
- **Mode 1 Exact-MDS Block-Fountain Upgrades:**
  - Opt-in double-buffered piecewise-linear incremental Tier-3 epoch rebasing (`FountainConfig::incremental_epoch_rebase`, default `false`, `+0 B` workspace when off or under `Minimal`; LP64 `sizeof(FountainConfig) == 48 B` unchanged, ILP32 `32 -> 36 B`; additive C99 `serval_fountain_encoder_*_ex` APIs).
  - Optional bivariate rational Hermite jet index (`FountainRandomRepairIndex` with `RandomRepairIndexMode::{Balanced, Fast, Compact}`) for sublinear isolated random-repair evaluation across the full `2^32` coordinate horizon on `2^9 <= T <= 2^16`.
  - Drop-in Regime C sparse-decoding optimizations: Radix-4 spectral supernodes and ragged dyadic top partitioning for non-power-of-two `K` in `(T/2, 7T/8]` (`+0 B` workspace, v1 wire-exact).
  - Blocked `+0 B` in-place Taylor/Lucas-Zeta novel-to-monomial and monomial-to-novel basis conversion (`-50.77%` element XORs at `N = 65,536`, `-36.84%` at `N = 256`, SWAR 16-lane leaf kernels and `>= 64 B` SIMD `xor_buf`) alongside zero-scratch recursive SIMD scalar novel-basis differentiation (`+0 B` workspace, `0` ABI/wire changes).
  - On-grid squared-adjoint `GF(2^32)` interpolation weights on Block 0's natural grid `V_t` (`sigma = 0`, `constexpr` 4 KiB `.rodata` Frobenius square-root table with zero `.init_array`, 4 KiB stack `s_t` lookup table, frequency-mode half-0/quarter-0 inverse-transform elision, and full 14-range aliasing validation across all 13 tree backing arrays plus descriptor) integrated into ragged dyadic and midpoint two-way Regime C setup (`+0 B` workspace, `0` ABI/wire changes).
  - Subspace-fiber quotient interpolation for aligned `V_j`-coset Mode 1 burst losses (`b = 2^j` in `[4, 256]` dividing `K`, supporting all three tower tiers, power-of-two and shortened `K < T`, shared degree-`K/b` direct Cauchy / midpoint two-way solver, L3-hot `16 MiB` `Q_all` horizontal strip tiling, progressive `b -> b/2` step-down, and `+0 B` workspace fallback; `0` ABI/wire changes).
  - Opt-in exact `(K+1)`-packet shortened barycentric syndrome verification (`FountainDecoder::verify_extra_packet const`, `required_verify_extra_scratch_bytes`) providing deterministic `d_min = 2` single-packet corruption detection with arrival-order invariance on the canonical physical-`K` set.
  - Reusable, `S`-independent multi-stripe decode plans (`FountainDecodePlan`) with zero-heap `<= 15 KiB` stack Monotonic-`M` left-to-right admission scanning, amortizing scalar setup across lockstep payload stripes.
- **Mode 2 Causal Sliding-Window Streaming Upgrades:**
  - `s_4`-quotiented 4,096-point log-domain FWHT burst weight setup (`GF(2^16)`, `E > 1,024`) with 2-pass 65,536-point fallback (`+0 B` workspace).
  - Three-route Stage-3b burst solver combining adaptive `V_b`-coset compression (`b` in `[4, 14]` for `GF(2^16)`, `[4, 13]` for `GF(2^32)`) with zero-multiply pure-XOR shared-coset derivatives, `s_4`-quotient sparse payload trees with conditional `s_4`-factored `GF(2^32)` weights, and `GF(2^16)` factored `V_15 = V_8(GF16) x V_7(GF8)` transforms (`+0 B` scratch).
  - Global rolling 16-row survivor polynomial banks `Q_gamma(X)` (`W >= 1,024`, moderate strides `<= 8,192 B`) replacing per-chunk transform caches with incremental bitset leaf reconciliation (`EvictionTx`-safe).
  - Single-thread encoder tail-latency upgrades (`+0 B` workspace/scratch; 64-bit layout assertions `sizeof(Impl) == 768 B`, `sizeof(CosetBank) == 176 B`): zero-extra-FFT `V_4` polynomial-domain super-block partial pacing, ring-contiguous multi-leaf super-block fusion and characteristic-2 deferred straddling-front cancellation for `W <= 128`, terminal-slot direct singleton right-delta folding, and 1-leaf lazy right-frontier deferral on `W` in `[513, 1024]`.
  - Mode 2 `StreamDecoder` hot/cold working-set and transient-scratch optimizations (`+0 B` scratch HWM, `0` ABI/wire changes): contiguous `kHotEqCap = 64` / `kHotPrrefCap = 64` (up to `16 KiB` `GF(2^16)` / `32 KiB` `GF(2^32)` hot augmented `[A | T]` persistent RREF) hot prefix with untouched demand-paged cold tail, priority hot-slot reclamation, lossless hot-to-cold persistent RREF promotion on verified cache hits (re-binding hot on invalidation), bounded `hot_outer` / `kHotUnkCap = 128` transient scratch with rewind fallback, cache-bounded (`1 MiB < ring_bytes <= 4 MiB`) L1d-hot exiting-leaf RAW reversion, and multi-step `skipped_cosets` (`k` in `[2..8]`) modular coset-stride EMA protection.
- **200-Export Additive C99 ABI v1, 5-Language Parity, Fuzzing & Real-UDP Showcases:**
  - Expanded [include/serval/serval_c.h](include/serval/serval_c.h) and `cmake/c_api.cmake` from `168` to **`200`** exported `serval_*` symbols (`32` additive exports; `SERVAL_C_ABI_VERSION == 1`, `sizeof(serval_fountain_config_t) == 24 B` unchanged across all platforms), with full `200/200` C99 ABI parity in Python (`3.9`–`3.13`, stdlib `ctypes`-only) and Rust (MSRV `1.75.0`+, shared & static), plus full `32/32` Wave-D coverage across Go's documented `cgo`-safe subset (`181` exports; Go `1.21`+, `-race`, `GOEXPERIMENT=cgocheck2`, static & shared).
  - Expanded Clang `libFuzzer` targets (`fuzz_fountain`, `fuzz_stream`, and `fuzz_c_api` covering all `200/200` C99 ABI exports), and added real-UDP loopback showcases in `simulations/` (`diode_epoch_rebase_f3alt`, `file_verify_extra_74a`, `video_blackout_e2048`).

## [1.0.0] - Unreleased (Pre-Wave-D Release Baseline)

### Added
- **Mode 1 — Horizon-Free Exact-MDS Block Fountain (`FountainEncoder` / `FountainDecoder`):**
  - Exact recovery from any `K` distinct packets (`0` extra packets, `K` up to `16,777,215`, up to `max_repair_count(K) = 2^32 - next_pow2(K)` distinct repair IDs per block) across lazy Artin-Schreier tower tiers `GF(2^8)`, `GF(2^16)`, and `GF(2^32)` with zero-shuffle quarter-plane escalation.
  - Streaming-friendly incremental `add_source_packet()` / `finalize_source()`, batched and sequential repair emission (`emit_repair`, `emit_repair_batch`, `emit_repair_set`), concurrent `const` repair emission, one-shot `decode_block()` and stateless `decode_block_stateless()`, and configurable cache policies (`Full`, `NoDfs`, `Minimal`).
  - Compact wire headers via `FountainPacketHeader` (16 B fixed, 4–16 B compact varint, and 4/6/8 B session headers).
- **Mode 2 — Zero-Delay Causal Sliding-Window Streaming FEC (`StreamEncoder` / `StreamDecoder`):**
  - Causal sliding windows `W` in `[16, 16384]` over `GF(2^16)` and `GF(2^32)` with 64-bit sequence numbers, immediate mid-burst recovery callbacks, `Flat256` and `DyadicRamp` repair policies, persistent SIMD RREF, and two-window Hankel acceleration.
  - Wire framing options spanning stateless 32 B `RepairHeader`, compact `M2-Var` (`StreamCompactFrame`), low-overhead `M2-Short` (`StreamShortFrame`: 2–9 B source, 6–8 B repair when eligible or 8–14 B general), and transport-authenticated relative framing (`M2-R` with 18-bit residue and `F2` `StreamRelativeFrame` with 15-bit residue).
  - **Trust-Transport Mode & Live Wire Verification Toggle:** `StreamDecoder` defaults to `verify_wire_consistency = false` for authenticated transports (DTLS, QUIC, WireGuard, SRTP) and exposes a live runtime toggle (`set_verify_wire_consistency(bool)` / `verify_wire_consistency()`) with component-scoped transactional rollback on detected wire contradictions.
- **8-Backend Runtime SIMD Dispatch & Zero-`SIGILL` ELF Isolation:**
  - Single-binary runtime dispatch across the target-appropriate subset of 8 backends (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`, `ARM64 NEON`, and portable C++20 `Scalar`), with bit-identical wire output verified across all x86-64 backends and arbitrary asymmetric encoder/decoder thread counts (`T_enc != T_dec`).
  - Strict SSE2-only x86-64 baseline purity across all `13/13` baseline translation units (literal `0 tzcnt` / `0 f3 0f bc`, `0` VEX/EVEX/BMI/SSSE3/SSE4/AVX leakage, `0` `.init_array`, and `0` SIMD leaf `.text` COMDAT/weak leaks).
- **Zero-Dependency C99/C11 ABI (`SERVAL_C_ABI_VERSION == 1`) & Language Bindings:**
  - Fixed-width C99/C11 public ABI ([include/serval/serval_c.h](include/serval/serval_c.h)) exporting exact `serval_*` symbols (`168` in the pre-Wave-D baseline) with `-fshort-enums` safety, zero C++ exceptions/RTTI, and CMake `find_package(serval CONFIG)` + `pkg-config` (`serval_c.pc` / `serval.pc`) installation.
  - First-class zero-dependency bindings under [examples/python/](examples/python/) (Python `3.9`–`3.13`), [examples/rust/](examples/rust/) (Rust MSRV `1.75.0`+, shared & static), and [examples/go/](examples/go/) (Go `1.21`+, `-race`, `GOEXPERIMENT=cgocheck2`, static & shared, zero production hook symbols).
- **OSS-Fuzz-Ready `libFuzzer` Suite & Real-UDP Simulations:**
  - Four Clang `libFuzzer` targets (`fuzz_headers`, `fuzz_fountain`, `fuzz_stream`, `fuzz_c_api`) under [fuzz/](fuzz/) with CTest `*_smoke` integration.
  - Real Linux loopback `AF_INET`/`SOCK_DGRAM` UDP simulation harness under `simulations/` covering WAN file transfer, one-way data diodes, live 60/120 fps video, VoIP, and 128 Hz FPS gaming against Wirehair, RaptorQ, Siamese, and CauchyCaterpillar.

## [0.1.0-beta.1] - 2026-12-09

### Added
- Initial tagged beta release of Serval (`cheetah-rateless`) featuring Mode 1 block fountain, Mode 2 causal sliding-window streaming FEC, 8-ISA dispatch, C99 ABI v1, Python/Rust bindings, verification test suites, and benchmark suite.
