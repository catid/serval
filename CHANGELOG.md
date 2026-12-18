# Changelog

All notable changes to Serval (`cheetah-rateless`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and public ABI compatibility tracks `SERVAL_C_ABI_VERSION` in [include/serval/serval_c.h](include/serval/serval_c.h).

## [Unreleased]

### Changed (Pre-Release `0.1.0` Pure-Streaming Refactor & ABI Reset)
- **First-Class Default-ON `STREAM_UEP` & Unified v2 API (`98 -> 101` `SERVAL_1.0` Exports):**
  - Promoted always-tiered `SERVAL_WIRE_V2_STREAM_UEP` (`101`, variable `0..16,383 B`, `SERVAL_V2_LAW_DEFAULT -> SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY`) into the unconditional default-ON core library (`SERVAL_ENABLE_EXPERIMENTAL_V2` remains `OFF` by default strictly for experimental `T64`) and folded `tier` / `out_tier` directly into the unified `serval_stream_v2_*` C99/C++20/Python/Go/Rust API (`101` total `@@SERVAL_1.0` symbols: `16` common/ISA/pool + `67` v1 streaming + `18` unified v2 streaming), eliminating legacy UEP mode toggles and duplicate wrapper types alongside isolated UEP GFNI kernels (`v2_stream_uep_avx{512,2}_gfni.cpp`), Jeff Reid self-reciprocal `SR4`/`SR6` RS cohort kernels, and two-stage H-first Schur decoding.
- **Pure-Streaming Architecture & Intentional Pre-1.0 ABI Reset (`219 -> 98` Exports):**
  - Removed all block-fountain modes — legacy Mode 1 (`FountainEncoder`/`FountainDecoder`, `fountain.hpp`, `serval_c_fountain.cpp`, `fuzz_fountain`, Mode 1 UDP file/diode simulations, and Mode 1 bindings/demos) and Serval v2 block fountain (`BLOCK_PC`, `BLOCK_P32`, `B32_HEAVY`, `CAUCHY_SMALL`, `CAUCHY32_EXACT`, `S-5`) — so `catid/serval` is **100% pure causal streaming FEC**. Full pre-strip history is preserved on the `archive/mode1-fountain` branch.
  - Because `0.1.0` has not been formally released/distributed, `SERVAL_C_ABI_VERSION` (`1`) and `SOVERSION` (`1`) were intentionally reset in place to **`98`** pure-streaming C99 ABI exports (`16` common/ISA/pool + `67` v1 Mode 2 streaming + `15` v2 streaming symbols), enforced 1:1 across [include/serval/serval_c.h](include/serval/serval_c.h), `cmake/c_api.cmake`, and `tests/audit_isa.py`. `SERVAL_STREAM_ONLY` remains as a harmless `ON` compatibility option.
- **Primitive Reed–Solomon `0x11D` Base-Field Migration:**
  - Migrated the default `GF(2^8)` tower base polynomial across v1 Mode 2 and Serval v2 streaming from AES `0x11B` to primitive Reed–Solomon **`0x11D`** ($`x^8 + x^4 + x^3 + x^2 + 1`$, generator `0x02`, Cantor-8 basis `{0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA}`, tower constants `alpha = 0x20`, `beta = 0x2000`, `gamma = 0x20000000`), using direct `VGF2P8AFFINEQB` planar GFNI products with self-inverse Pascal involution conjugation (`T = 0xFFAACC88F0A0C080`) and 2-step `0x1D` `PMULL.P8` ARM64 NEON reduction (audited for portable `ARMv8.0-A`, `neoverse-v2`, and `apple-m3`).

### Added
- **Serval v2 Low-Latency Causal Streaming (`M2-DEC`, `R4`/`R6`, `T32`, Experimental `T64`):**
  - `SERVAL_WIRE_V2_STREAM_R4` (`1`): Rolling odd-order multiplicative DFT (`L in {15, 85, 255}`) + moving-origin Horner polynomial moments (`R4`/`R6`, `W in {64, 128, 1024, 4096, 8192, 16384}`, `4 <= S <= 65,536`, `S % 4 == 0`) paired with the **`M2-DEC`** rectangular `GF(2^32)` RREF decoder (`A`-scaled folding hysteresis, amortized `O(1)` `known_contig_end` frontier, opt-in `+0 B` `SERVAL_V2_FLAG_M2_LAZY_HORIZON` replay, and existential expiration projection).
  - `SERVAL_WIRE_V2_STREAM_T32` (`2`) and opt-in experimental `SERVAL_WIRE_V2_STREAM_T64` (`100`, `-DSERVAL_ENABLE_EXPERIMENTAL_V2=ON`, `OFF` by default): 67-byte variable-length `0..64 B` shifted-Cauchy burst codecs over `GF(2^32)` / tower `GF(2^64)` with factored zero-inversion fastpaths and 1-byte `GF(2^8)`-inv flag markers, certified for trace-mismatch staircase nonsingularity by `ShiftedCauchy.lean` in [proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md).
  - Initial `15` v2 streaming C99 ABI functions (`serval_stream_v2_*` + `serval_wire_profile_name`, expanded to `18` unified v2 exports with `STREAM_UEP` above) and `namespace serval::v2` aliases in [include/serval.hpp](include/serval.hpp).
  - Dedicated `fuzz_v2_stream` Clang `libFuzzer` harness alongside `fuzz_headers`, `fuzz_stream`, and `fuzz_c_api`.
- **v1 Mode 2 Causal Sliding-Window Streaming Upgrades:**
  - `s_4`-quotiented 4,096-point log-domain FWHT burst weight setup (`GF(2^16)`, `E > 1,024`) with 2-pass 65,536-point fallback (`+0 B` workspace).
  - Three-route Stage-3b burst solver combining adaptive `V_b`-coset compression (`b` in `[4, 14]` for `GF(2^16)`, `[4, 13]` for `GF(2^32)`) with zero-multiply pure-XOR shared-coset derivatives, `s_4`-quotient sparse payload trees, and `GF(2^16)` factored `V_15 = V_8(GF16) x V_7(GF8)` transforms (`+0 B` scratch).
  - Global rolling 16-row survivor polynomial banks `Q_gamma(X)` (`W >= 1,024`, moderate strides `<= 8,192 B`) replacing per-chunk transform caches with incremental bitset leaf reconciliation (`EvictionTx`-safe).
  - Single-thread encoder tail-latency upgrades (`+0 B` workspace/scratch): zero-extra-FFT `V_4` polynomial-domain super-block partial pacing, ring-contiguous multi-leaf super-block fusion and characteristic-2 deferred straddling-front cancellation for `W <= 128`, terminal-slot direct singleton right-delta folding, and 1-leaf lazy right-frontier deferral on `W` in `[513, 1024]`.
  - Mode 2 `StreamDecoder` hot/cold working-set and transient-scratch optimizations (`+0 B` scratch HWM): contiguous `kHotEqCap = 64` / `kHotPrrefCap = 64` hot persistent RREF prefix with untouched demand-paged cold tail (`2.37x–6.07x` hot RSS cut), bounded `hot_outer` / `kHotUnkCap = 128` transient scratch, L1d-hot exiting-leaf RAW reversion, and multi-step modular coset-stride EMA protection.
  - Blocked `+0 B` in-place Taylor/Lucas-Zeta novel-to-monomial and monomial-to-novel basis conversion (`-50.77%` element XORs at `N = 65,536`, `-36.84%` at `N = 256`) and zero-scratch recursive scalar novel-basis differentiation.
- **Automated CI, ELF/ARM64 ISA Audit & Bindings:**
  - Zero-dependency Python 3.9+ ELF x86-64 + ARM64 NEON ISA purity, COMDAT/static-constructor, Hooks-OFF symbol hygiene, and `101`-symbol C99 ABI export auditor (`tests/audit_isa.py`).
  - GitHub Actions CI workflow (`.github/workflows/ci.yml`) covering GCC and Clang Release builds (`-DSERVAL_NO_CHEETAH_ALIAS=1 -Wpedantic -Werror`), Hooks-OFF ELF ISA purity audits, relocated pure-C installed consumers (`-fshort-enums`), GCC `_GLIBCXX_DEBUG` + ASan/UBSan/LSan, Clang ASan/UBSan/LSan and TSan, Clang `libFuzzer` smoke runs (`4` streaming targets), and Python (`3.9`/`3.12`/`3.13`), Rust (`1.75` MSRV + stable), and Go (`-race`, `cgocheck2`, static) v1 Mode 2 bindings.
  - Real Linux loopback `AF_INET`/`SOCK_DGRAM` UDP streaming simulation harness under `simulations/` (`udp_live_video`, `udp_voip_gaming`, 9 scenarios including `video_blackout_e2048`).

## [0.1.0-beta.1] - 2026-12-09

### Added
- Initial tagged beta release of Serval (`cheetah-rateless`) featuring Mode 1 block fountain (subsequently archived on `archive/mode1-fountain`), Mode 2 causal sliding-window streaming FEC, 8-ISA dispatch, C99 ABI v1, Python/Rust bindings, verification test suites, and benchmark suite.
