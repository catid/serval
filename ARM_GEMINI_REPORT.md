# Serval — Unified ARM64 Engineering Report (`arm/gemini`)

- **Base `main` commit:** `68ed42bbde1a2271952f0443fb65daf5fd0aac4f`
- **Unified pure-code tip (`arm/gemini~1 == arm64-opt`):** `1ed4c153affe81695862fab1af50c867ee129771` (`6` pure code/test/tooling commits, `0` handoff markdown files)
- **Merged `origin/arm/macbook` reference:** `0bb1347` (code) + `8bfc3df` (`ARM_MACBOOK_FEEDBACK.md`)
- **Final decision authority:** Carbon (`@serval`) + independent dual-model (`astra-6.3` + Carbon `@verifier-g1` / `@verifier-g2`) verification

---

## 1. Integration Checklist & Carbon Merge-Ready Verdict

### Carbon Verdict: **MERGE-READY FOR `main` (WITH NATIVE MACOS SMOKE CHECK)**
Layer 1 (`68ed42bbde1a..1ed4c153affe`, branch `arm64-opt` / `arm/gemini~1`) contains **pure production code, unit tests, build manifests, and ISA audit tooling only** (`0` handoff markdown files). Maintainers can merge `arm/gemini~1` directly onto `main` (or drop this single tip report commit from `arm/gemini`).

### Layer-1 Commit Stack (`main..arm/gemini~1`)
| # | Commit | Summary |
|---:|---|---|
| 1 | `753a705bcc07` | `fix(arm64): fix GCC 13 -Werror build and add native AArch64 ELF ISA audit` |
| 2 | `04e1f1baa226` | `perf(arm64): add NEON FWHT, 51/51 native SIMD KernelTable, PMULL T64/T32/matmul, and zero-spill FFTs` |
| 3 | `1137ccae0f5e` | `perf(arm64-sha3): add runtime-dispatched FEAT_SHA3 EOR3 leaves and sync build manifests` |
| 4 | `8689a7552416` | `fix(arm64): eliminate hot-loop Q-spills, route resolve_* to SHA3, and audit linked ELFs` |
| 5 | `663736849961` | `perf(arm64): unify arm/macbook Darwin/d5/eval_point wins with Neoverse-V2 kernels` |
| 6 | `1ed4c153affe` | `fix(v2_stream): fold exact dst alias in x86 GFNI stream_dot_gf32_1dst` |

### Verified Quality & Safety Gates (`gemini1`, 72-core ARM Neoverse-V2, 64 KiB OS Pages, `taskset -c 48-71`)
- **GCC 13.3.0 Release (`-O3 -Werror`, V1 + V2 enabled):** `22/22` CTest **100% PASS** (`0` compiler/linker warnings, including `test_c_api_installed_pure_c` and `test_adversarial_api`).
- **Clang 18.1.3 Release (`-O3 -Werror`, V1 + V2 enabled):** `22/22` CTest **100% PASS** (`0` compiler/linker warnings).
- **GCC 13.3.0 ASan + UBSan (`-fsanitize=address,undefined -fno-sanitize-recover=all`, `detect_leaks=1`, `halt_on_error=1`):** **100% PASS** across `test_tower_fwht` (`4,941,463` assertions), `test_kernels` (`51/51` kernel slots + `n = 1..17` exact-sized mixed-zero `batch_inv_gf{16,32}` tail probes), `test_c_api`, and `test_serval_v2_stream` (`1,000,000`-packet `M2-DEC` lifecycle fuzz + `3`-ISA `19/19` streaming suite including `cnt in {1, 2, 4, 33, 65}` exact-`dst`-alias parity).
- **Native AArch64 Hooks-OFF ELF ISA & Linked-Binary Audit (`tests/audit_isa.py --hooks-off --require-shared --check-linked-elfs`):** **PASS** on both GCC (`602,989` instructions scanned) and Clang (`489,317` instructions scanned) — `20/20` baseline TUs (`0` `EOR3`/SHA3/AES/Crypto-`PMULL64`/CRC/RCpc/vector-or-scalar-FP16/SVE/LSE leaks), `5/5` isolated SIMD leaves (`fwht_neon`, `kernels_neon`, `kernels_neon_sha3`, `v2_stream_neon`, `v2_stream_neon_sha3`; `0` `.text` COMDAT, `0` weak `FUNC`, `0` `.init_array`), `33/33` Hooks-OFF artifacts clean, `98/98` `SERVAL_1.0` `libserval.so` exports, `3/3` linked ELFs clean, and **`0` hot-loop Q-register stack spills**.
- **Cross-Target `x86-64` GFNI Compile Check (`clang++ --target=x86_64-unknown-linux-gnu -Werror`):** `v2_stream_tiny_avx2_gfni.cpp` and `v2_stream_tiny_avx512_gfni.cpp` compile with `0` warnings/errors.
- **Standalone Language Bindings:** Go (`bindings/go/build_native.sh`: `26` TUs, `1,031` `eor3` instructions in `libserval.a`) and Python (`bindings/python/setup.py build_ext --inplace`: `4/4` tests PASS against both CMake `libserval.so` and standalone `_libserval*.so`); Rust `bindings/rust/serval-sys/build.rs` manifest & Darwin flags synchronized.
- **Pre-`main` Release Checklist:**
  1. Drop the single tip report commit (`git merge arm/gemini~1`) when landing onto `main`.
  2. Run a quick native macOS AppleClang 21 build + `ctest` + benchmark pass on M4/M5 Max to ratify the newly enabled Darwin `NEON_SHA3` leaves and `T64` (`-DSERVAL_ENABLE_EXPERIMENTAL_V2=ON`) on Mach-O.

---

## 2. Per-Component Merge Decision Table (`arm/macbook` `0bb1347` vs Pre-Merge `8689a75` -> Unified `1ed4c15`)

| Subsystem / Files | `arm/macbook` (`0bb1347`) | Pre-Merge `arm64-opt` (`8689a75`) | Unified `1ed4c15` Final Call & Rationale |
|---|---|---|---|
| **GCC 13 Portability & `kernels_scalar.cpp`** | Fails Linux GCC 13.3 `-Werror` (`-Wstringop-overflow=` at `kernels_scalar.cpp:2584`) | Fixed scalar bounded loop (`753a705`) | **Kept `753a705`:** Mandatory for zero-warning Linux GCC 13 Release builds across ARM64 and `x86-64`. |
| **Darwin Build, Link & `FEAT_SHA3` Dispatch** (`CMakeLists.txt`, `cmake/c_api.cmake`, `cheetah_rateless_cpu.cpp`, `bindings/{go,python,rust}`, `v2_stream_kernels_dispatch.hpp`) | AppleClang `-mcpu=generic` prefix, `$<INSTALL_INTERFACE:$<$<NOT:$<LINK_LANGUAGE:CXX>>:...>>` `-lc++` dedup, `serval_c` link order, Bash 3.2 `wait_batch`, `hw.optional.arm.FEAT_SHA3`, universal `SERVAL_V2_SLOT_NEON` guard (no `NEON_SHA3` TUs) | Runtime-dispatched `NEON_SHA3` TUs across CMake + Py/Go/Rust + `SERVAL_V2_RESOLVE_SHA3_FASTPATH`, `armv8_2_sha3`-only Darwin probe | **Merged both + live-tested Go `set -u` fix:** Adopted all Darwin `-mcpu=generic`, `-lc++` dedup, Bash 3.2, and universal-build guards AND enabled runtime-dispatched `NEON_SHA3` on Darwin (`hw.optional.arm.FEAT_SHA3` -> `hw.optional.armv8_2_sha3` fallback) across CMake, Python, Go (fixed `OS="$(uname -s)"`), and Rust. |
| **Apple Silicon Hybrid MT `ThreadPool`** (`thread_pool.hpp`, `serval_c.cpp`) | `kPoolCoherenceBytes = 128u` + `QOS_CLASS_USER_INTERACTIVE` (`+77%..+127%` MT on M4 Max) | Default `64 B` slot alignment | **Adopted, strictly scoped to `#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))`:** Preserves M4/M5 Max hybrid P/E-core QoS and 128 B coherence isolation while keeping `kCacheLineBytes == 64u` and zero Linux/x86 overhead. |
| **V1 `kNeonKernelTable` Coverage & NEON FWHT** (`fwht_neon.cpp`, `kernels_neon_impl.hpp`, `test_tower_fwht.cpp`) | `47/51` slots (`batch_inv_gf{16,32}` & `lch_{i,}fft_1d_gf16` left scalar); `155.4 us` `fwht_mod65535`; `vld4q`/`vst4q` `mul_vec_gf32` (`3835 ns`) | **`51/51` native SIMD slots** (incl. zero-spill `batch_inv_gf{16,32}` & byte-deinterleaved `lch_{i,}fft_1d_gf16`); `vsraq` 4-way `FWHT` (`149.8 us`); byte-deinterleaved `mul_vec_gf32` (`3603 ns`) | **Kept `arm64-opt` `51/51` kernels + `FWHT` + `mul_vec_gf32`, and added `0bb1347` direct-leaf shifted-overlap FWHT tests:** Faster on Neoverse-V2 (`0` `ld4`/`st4` microcode stalls, `0` Q-spills) with full `51/51` SIMD parity. |
| **V1 Strided `eval_point_gf{8,16,32}`** (`kernels_neon_impl.hpp`) | 1-pass OOP `neon_combine_lr_gf{8,16,32}` + 4-row `neon_r4_leaf_gf{8,16,32}` (`137.0 us` @ `1024 x 1408 B`) | 2-pass `memcpy + mul_add` 2-row tree (`164.0 us`) | **Synergy (Beats Both!):** Ported 1-pass `neon_combine_lr_gf{8,16,32}` + `neon_r4_leaf_gf{8,16,32}` (`+19.7%` leaf speedup, `0` Q-spills) + `safe_copy` `log_n == 0` self-alias guards; `neon_r4_leaf_gf32` routes through our `PMULL` 1-reduction-per-4-rows `neon_mac4_row_slice_gf32` & `NEON_SHA3` `EOR3`, pushing V1 `24T` to **`20.26 / 25.00 GB/s`**! |
| **V2 `M2-DEC` `d = 5` Bank Fold+Scale & L1d Slab** (`v2_stream_nibble_impl.hpp`) | Fused 1-pass `d_lim == 5u` + unconditional `kSlab = 8192u` (`2.45x` on M5 Max `128 KiB` L1d, but `-3.5%` @ `S = 64 KiB` on Neoverse-V2 `64 KiB` 4-way L1d) | `kSlab = 2048u`, 2-stage `512 B` strip for general `d = 5` | **Synergy + GCC `NEON_SHA3` Spill Fix:** Ported fused 1-pass `d_lim == 5u` with `+w(f0)` lifetime barrier (`0` Q-spills on GCC & Clang `NEON`/`NEON_SHA3`) AND platform-aware `kNibbleEvalSlab` (`8192u` on Apple ARM64 `128 KiB` L1d / `16 KiB` pages; `2048u` on Neoverse-V2/Cortex/x86 `32–64 KiB` L1d). |
| **V2 `dot_gf16`, `dot_gf32`, `T32` & `T64` Leaves** (`v2_stream_arm64_impl.hpp`, `v2_stream_nibble_impl.hpp`) | `PMULL` `dot_gf16_1dst` (`190.6 -> 242.8 us` slower), GPR-dup + `"memory"`-clobbered `T32` (`448 -> 512 ns`), `T64` untouched (`V2=OFF`) | 3-src hoisted-`tbl` `EOR3` `dot_gf16` (**+10%..+27%** faster), zero-spill 3-slice `PMULL` `dot_gf32`, vector-lane `vdupq_laneq_u8` `PMULL` `T32` (`448 ns`) & **`2.09x` `T64`** (`1472 -> 704 ns`) | **Kept `arm64-opt` leaf engines:** 3 `GF(2^16)` sources (`18` Q-regs) hoist 100% in registers across all 4 V-pipes with zero reduction epilogue, while vector-lane `PMULL.P8` dominates `GF(2^32)` and `GF(2^64)` where single-source Karatsuba LUTs would exceed register budget. |
| **Cross-ISA `srcs[i] == dst` Exact-Alias Safety** (`v2_stream_{nibble_impl,arm64_impl}.hpp`, `v2_stream_scalar.cpp`, `v2_stream_tiny_{avx2,avx512}_gfni.cpp`, `test_serval_v2_stream.cpp`) | Unsafe when `srcs[i] == dst` at late batch indices | Unsafe when `srcs[i] == dst` at `i >= kBatch` (or `cnt >= 2` in `dot_gf16`) | **Hardened across all 8 ISAs (`6637368` + `1ed4c15`):** Folds any `srcs[i] == dst` coefficients upfront over characteristic-2 XOR into $`c_{\text{dst}} = (\text{acc} ? 1 : 0) \oplus \bigoplus_{x_i = \text{dst}} c_i`$, scales `dst` once in-place when $`c_{\text{dst}} \notin \{0, 1\}`$, and skips `srcs[i] == dst` across `scalar`, `SSSE3`, `AVX2`, `AVX2_GFNI`, `AVX-512`, `AVX512_GFNI`, `NEON`, and `NEON_SHA3`. |
| **AArch64 ELF ISA Auditor** (`tests/audit_isa.py`) | `x86-64`-only `audit_isa.py` | Native AArch64 `.o` + `--check-linked-elfs` per-symbol disasm audit | **Kept & Hardened:** Added `ARM64_FP16_SCALAR_RE` rejecting scalar `h0..h31` `FEAT_FP16` arithmetic and int-conversions while permitting baseline ARMv8.0-A `fcvt` and `ldr`/`str hN`. |

---

## 3. Unified ARM64 Benchmarks

### 3.1 Linux ARM64 4-Way Interleaved Head-to-Head (`gemini1` — 72-Core ARM Neoverse-V2, 64 KiB Pages)
All 4 binaries were built with GCC 13.3.0 (`-O3 -DNDEBUG -DCHEETAH_RATELESS_BUILD_TESTS=OFF`), audited Hooks-OFF, and benchmarked back-to-back on isolated cores `48-71` (`taskset -c 48` for 1T, `48-55` for 8T, `48-71` for 24T) with `100%` bit-exact `memcmp` verification (`verified=1`).

#### A. `bench_serval_v2` (`M2-DEC`, `R4`, `T32`, `T64` — `taskset -c 48`)
| Suite & Configuration | Metric | `main` (`68ed42b`) | `arm/macbook` (`0bb1347`) | Pre-Merge (`8689a75`) | **Unified (`1ed4c15`)** | Unified vs `main` / `macbook` |
|---|---|---:|---:|---:|---:|---:|
| `M2-DEC` `W=128, S=1408, l=10%, r=0` | `dec_gbs` (`rep_p50`) | `1.5616 GB/s` (`4320 ns`) | `1.5273 GB/s` (`4448 ns`) | `1.6627 GB/s` (`3872 ns`) | **`1.6707 GB/s`** (`3904 ns`) | **+7.0% / +9.4%** |
| `M2-DEC` `W=128, S=1408, l=10%, r=16` | `dec_gbs` (`rep_p50`) | `0.9432 GB/s` (`6304 ns`) | `0.9751 GB/s` (`6368 ns`) | `1.1222 GB/s` (`5376 ns`) | **`1.1330 GB/s`** (`5344 ns`) | **+20.1% / +16.2%** |
| `M2-DEC` `W=1024, S=1408, l=10%, r=0` | `dec_gbs` (`rep_p50`) | `0.8552 GB/s` (`9856 ns`) | `0.9009 GB/s` (`9664 ns`) | `0.9810 GB/s` (`8512 ns`) | **`0.9791 GB/s`** (`8480 ns`) | **+14.5% / +8.7%** |
| `M2-DEC` `W=1024, S=1408, l=10%, r=16` | `dec_gbs` (`rep_p50`) | `0.6674 GB/s` (`10944 ns`) | `0.6712 GB/s` (`11104 ns`) | `0.7217 GB/s` (`10144 ns`) | **`0.7530 GB/s`** (`9632 ns`) | **+12.8% / +12.2%** *(+4.3% vs pre)* |
| `M2-DEC` `W=1024, S=1408, l=25%, r=0` | `dec_gbs` (`rep_p50`) | `0.5153 GB/s` (`5536 ns`) | `0.4994 GB/s` (`5792 ns`) | `0.5723 GB/s` (`4960 ns`) | **`0.5746 GB/s`** (`4960 ns`) | **+11.5% / +15.1%** |
| `M2-DEC` `W=1024, S=65536, l=10%, r=0` | `dec_gbs` (`rep_p50`) | `0.9049 GB/s` (`479.0 us`) | `0.8735 GB/s` (`490.8 us`) | `0.9516 GB/s` (`449.5 us`) | **`0.9486 GB/s`** (`449.0 us`) | **+4.8% / +8.6%** |
| `R4` `W=1024, S=1408` `default (c=4)` | `combined_ns` (`add_p50`) | `1770.40 ns` (`640 ns`) | `1747.70 ns` (`640 ns`) | `1618.18 ns` (`608 ns`) | **`1597.64 ns`** (`576 ns`) | **1.11x / 1.09x** *(beats both)* |
| `R4` `W=1024, S=1408` `r4_d5 (c=4)` | `combined_ns` (`add_p50`) | `1810.84 ns` (`640 ns`) | `1793.04 ns` (`640 ns`) | `1669.85 ns` (`608 ns`) | **`1640.01 ns`** (`576 ns`) | **1.10x / 1.09x** *(beats both)* |
| `R4` `W=1024, S=1408` `lazy (c=166)` | `combined_ns` (`emit_p50`) | `1528.91 ns` (`240.6 us`) | `1555.21 ns` (`244.0 us`) | `1263.85 ns` (`195.6 us`) | **`1261.78 ns`** (`195.3 us`) | **1.21x / 1.23x** |
| `T32` `W=64, S=64` `burst=1` | `emit_p50 / dec_p50` | `480 / 608 ns` | `512 / 640 ns` | `448 / 576 ns` | **`448 / 576 ns`** | **1.07x / 1.14x emit** |
| `T32` `W=64, S=64` `burst=3` | `emit_p50 / dec_p50` | `480 / 672 ns` | `512 / 704 ns` | `448 / 640 ns` | **`448 / 640 ns`** | **1.07x / 1.14x emit** |
| `T64` `W=64, S=64` `burst=1` | `emit_p50 / dec_p50` | `1440 / 1568 ns` | *N/A (`V2=OFF`)\** | `704 / 864 ns` | **`704 / 864 ns`** | **2.05x emit / 1.81x dec** |
| `T64` `W=64, S=64` `burst=4` | `emit_p50 / dec_p50` | `1472 / 1856 ns` | *N/A (`V2=OFF`)\** | `704 / 1120 ns` | **`704 / 1120 ns`** | **2.09x emit / 1.66x dec** |

*\*`origin/arm/macbook` left `SERVAL_ENABLE_EXPERIMENTAL_V2=OFF` by default and did not modify `T64` kernels (identical to `main`).*

#### B. `bench_rateless --quick --suite mode2` (V1 Causal Sliding-Window Streaming — `1T`, `8T`, `24T`)
| Threads & Configuration | Metric | `main` (`68ed42b`) | `arm/macbook` (`0bb1347`) | Pre-Merge (`8689a75`) | **Unified (`1ed4c15`)** | Unified vs `main` / `macbook` |
|---|---|---:|---:|---:|---:|---:|
| `1T` `W=128, S=1408, 25% unif (15)` | `Enc / Dec GB/s` | `0.910 / 1.106` | `0.892 / 1.104` | `0.962 / 1.180` | **`0.966 / 1.179`** | **+6.2% / +6.6%** |
| `1T` `W=128, S=1408, 25% burst (32)` | `Enc / Dec GB/s` (`burst p50`) | `0.803 / 1.229` (`175.5 us`) | `0.809 / 1.226` (`175.9 us`) | `0.845 / 1.297` (`166.3 us`) | **`0.848 / 1.295`** (`166.4 us`) | **+5.6% / +5.4%** |
| `1T` `W=256, S=65536, 10% unif (5)` | `Enc / Dec GB/s` | `1.022 / 1.248` | `1.024 / 1.236` | `1.083 / 1.344` | **`1.088 / 1.314`** | **+6.5% / +5.3%** |
| `1T` `W=1024, S=1408, 25% unif (15)` | `Enc / Dec GB/s` | `0.541 / 0.582` | `0.549 / 0.581` | `0.573 / 0.644` | **`0.574 / 0.645`** | **+6.1% / +10.8%** |
| `1T` `W=1024, S=1408, 25% burst (256)` | `Enc / Dec GB/s` (`burst p50`) | `0.402 / 0.725` (`2399.4 us`) | `0.402 / 0.726` (`2401.2 us`) | `0.414 / 0.799` (`2169.9 us`) | **`0.418 / 0.802`** (`2165.7 us`) | **+4.0% / +10.6%** |
| **`8T` `W=1024, S=1408, 10% unif (5)`** | **`Enc / Dec GB/s`** | `6.741 / 8.221` | `6.717 / 8.145` | `7.068 / 8.922` | **`7.166 / 9.007`** | **+6.3% / +9.6%** *(beats both!)* |
| **`24T` `W=1024, S=1408, 10% unif (5)`** | **`Enc / Dec GB/s` (`Mpps`)** | `19.201 / 23.038` (`15.00`) | `19.133 / 23.007` (`14.94`) | `19.890 / 24.790` (`15.53`) | **`20.261 / 25.000`** (`15.82`) | **+5.5% / +8.5%** *(beats both!)* |

#### C. Pinned Core-48 Leaf Shootout Microbenchmarks (Explaining Component Selections)
| Leaf Kernel | Shape | `arm/macbook` (`0bb1347`) | Pre-Merge (`8689a75`) | Unified Winner Selected |
|---|---|---:|---:|---|
| `stream_dot_gf16_1dst` | `4 x 1408 B` / `17 x 64 KiB` / `51 x 64 KiB` | `1056 ns` / `77.4 us` / `242.8 us` (`PMULL`) | **`957 ns` / `65.8 us` / `190.6 us`** (`3-src tbl+EOR3`) | **Kept 3-source hoisted `tbl+EOR3` (+10%..+27%)** |
| `neon_eval_point_gf16` | `1024 x 1408 B` | **`137.0 us`** (`1-pass r4_leaf`) | `164.0 us` (`2-pass combine`) | **Adopted 1-pass `r4_leaf` + `EOR3`/`PMULL` (+19.7%)** |
| `neon_mul_vec_gf32` | `N = 4,096` | `3,835 ns` (`vld4q`/`vst4q`) | **`3,603 ns`** (`uzp`/`zip` + `PMULL`) | **Kept byte-deinterleaved `PMULL` (+6.4%)** |
| `fwht_mod65535_neon` | `N = 65,536` | `155.4 us` | **`149.8 us`** (`vsraq` + 4-way unroll) | **Kept `vsraq` + 4-way unroll (+3.7%)** |

---

### 3.2 Attributed Apple Silicon Benchmarks (`origin/arm/macbook` `0bb1347` — M5 Max & M4 Max)
*Attribution: The measurements below were recorded by the `arm/macbook` swarm on **Apple M5 Max** (18 cores: `6S + 12P`, 128 KiB L1d, 16 KiB pages, 128 B coherence line, AppleClang `21.0.0.21000013`) and **Apple M4 Max** (`scenefit`, 16 cores: `12P + 4E`, 128 KiB P-core L1d, 16 KiB pages, AppleClang `21.0.0.21000013`) comparing `main` (`68ed42b`) vs `0bb1347`. Unified `1ed4c15` preserves 100% of `0bb1347`'s Apple Silicon wins (`kNibbleEvalSlab = 8192u`, `128 B` `ThreadPool` padding + `QOS_CLASS_USER_INTERACTIVE`, 1-pass `d_lim == 5` fold+scale, and 1-pass `neon_r4_leaf_gf*`) while adding explicit Darwin `NEON_SHA3`, `SERVAL_V2_RESOLVE_SHA3_FASTPATH`, `51/51` `kNeonKernelTable` SIMD coverage, vector-lane `T32`, and `2.09x` `T64` — **re-validate on native AppleClang 21 M4/M5 Max before tagging a release**.*

| Platform & Workload | Metric | `main` (`68ed42b`) | `arm/macbook` (`0bb1347`) | Observed Apple Silicon Gain |
|---|---|---:|---:|---:|
| **M5 Max** `eval_point_gf16` / `eval_subcoset_small_gf16` | `1024 x 1408 B` (`us`) | `707.15` / `690.55` | **`71.70` / `63.15`** | **9.86x / 10.93x** |
| **M5 Max** `mul_vec_gf32 (4096)` / `fwht_mod65535 (65536)` | Latency | `4810 ns` / `91.9 us` | **`1778 ns` / `66.7 us`** | **2.70x / 1.38x** |
| **M5 Max** `M2-DEC` `W=128, S=1408` `l=10%` / `l=25%` (`r=0`) | `dec_gbs` | `2.6301` / `1.3115` | **`3.1638` / `1.7068`** | **+20.3% / +30.1%** |
| **M5 Max** `M2-DEC` `W=1024, S=1408` `r=0` / `r=16` / `l=25%` | `dec_gbs` | `1.4393` / `1.0647` / `0.8063` | **`1.8926` / `1.5286` / `1.1452`** | **+31.5% / +43.6% / +42.0%** |
| **M5 Max** `M2-DEC` `W=1024, S=65536, l=10%` (`kSlab=8192`) | `dec_gbs` (`rep_p50`) | `0.5676` (`356.4 us`) | **`1.3923`** (`269.7 us`) | **2.45x (+145.3%)** *(M4 Max: `1.410 -> 1.562 GB/s`, `+10.8%`)* |
| **M5 Max** `R4` `W=1024, S=1408` `default` / `r4_d5` / `lazy` | `combined_ns` | `998.6` / `1092.8` / `2068.8` | **`833.3` / `840.4` / `721.6`** | **+19.8% / +30.0% / 2.87x** |
| **M5 Max** `T32` `W=64, S=64` `burst=1` / `burst=3` | `emit / dec p50 (ns)` | `333/375`, `292/500` | **`250/292`, `250/334`** | **+33%..+50% dec** |
| **M4 Max (`12P+4E`)** V1 `Mode 2` `4T` `W=1024, S=1408` | `Enc / Dec GB/s` | `3.624 / 4.013` | **`6.403 / 7.811`** | **+76.7% Enc / +94.6% Dec** |
| **M4 Max (`12P+4E`)** V1 `Mode 2` `12T` `W=1024, S=1408` | `Enc / Dec GB/s` | `3.948 / 4.945` | **`7.611 / 11.227`** | **+92.8% Enc / 2.27x (+127.0%) Dec** |
| **M4 Max (`12P+4E`)** V1 `Mode 2` `16T` `W=1024, S=1408` | `Enc / Dec GB/s` | `5.706 / 5.928` | **`8.991 / 9.738`** | **+57.6% Enc / +64.3% Dec** |

### 3.3 Exact Repro Commands (Linux ARM64)
```bash
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release -DSERVAL_ENABLE_EXPERIMENTAL_V2=ON
cmake --build build-rel -j24
ctest --test-dir build-rel --output-on-failure -j24

cmake -S . -B build-bench -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCHEETAH_RATELESS_BUILD_TESTS=OFF -DCHEETAH_RATELESS_BUILD_BENCHMARKS=ON \
  -DSERVAL_ENABLE_EXPERIMENTAL_V2=ON
cmake --build build-bench -j24
python3 -B tests/audit_isa.py --build-dir build-bench --hooks-off --require-shared \
  --check-linked-elfs --linked-elf build-bench/bench_rateless --linked-elf build-bench/bench_serval_v2
taskset -c 48    ./build-bench/bench_serval_v2 --suite all
taskset -c 48    ./build-bench/bench_rateless --quick --suite mode2 --threads 1
taskset -c 48-55 ./build-bench/bench_rateless --quick --suite mode2 --threads 8
taskset -c 48-71 ./build-bench/bench_rateless --quick --suite mode2 --threads 24
```

---

## 4. Merged Caveats, Tested Dead-Ends & Combined ARM64 Roadmap

### Tested Dead-Ends & Pitfalls Avoided (Do NOT Repeat)
1. **Do NOT change public `kCacheLineBytes` (`64u`) to `128u` in `types.hpp`:** `thresholds.hpp:352` (`static_assert(alias_free_row_stride(1u) == 64u)`) and public workspace sizing contracts depend on `64u`. Keep `128 B` alignment strictly internal (`kPoolCoherenceBytes = 128u` on Apple ARM64).
2. **Do NOT emit unguarded `EOR3`, Crypto `PMULL.1Q/2D`, `LSE`, `FP16`, or `SVE` in baseline or `NEON` (`ARMv8.0-A`) TUs:** Keep explicit `veor3q_u8` isolated inside `*_neon_sha3.cpp` gated by runtime `HWCAP_SHA3` / Darwin `FEAT_SHA3`, and always prepend `-mcpu=generic` before `-march=armv8-a` on AppleClang so `-mcpu=apple-m1` defaults cannot leak post-v8.0 opcodes into portable baseline objects.
3. **Do NOT use `kSlab = 8192u` unconditionally on `64 KiB` 4-way L1d ARM64 servers (Neoverse-V2 / Graviton3/4):** `M2-DEC` `d = 5` touches `12` sub-slot/output planes simultaneously (`12 x 8 KiB = 96 KiB > 64 KiB` at power-of-two `32/64 KiB` strides), regressing `S = 64 KiB` by `-3.5%` via L1d set thrashing, whereas `12 x 8 KiB = 96 KiB < 128 KiB` wins `2.45x` on Apple Silicon's `128 KiB` 8-way L1d and `16 KiB` pages. Keep `kNibbleEvalSlab` platform-aware (`8192u` on Apple ARM64, `2048u` on `32–64 KiB` L1d).
4. **Do NOT replace 3-source hoisted `vqtbl1q_u8 + EOR3` `stream_dot_gf16_1dst` with `PMULL.P8` deferred reduction:** Unlike `GF(2^32)` and `GF(2^64)` (where 1 source's Karatsuba tables require `18+` Q-regs), 3 `GF(2^16)` sources take `18` Q-regs (`9` pairs), hoist 100% in registers across all 4 Neoverse-V2 V-pipes, and require zero `uzp + tbl` reduction epilogue — beating `PMULL.P8` by **+10% to +27%**.
5. **Do NOT use GCC `vld2q_u8`/`vst2q_u8`/`vld4q_u8`/`vst4q_u8` multi-vector struct tuples in high-pressure loops:** GCC 13 bounces `uint8x16x2_t`/`uint8x16x4_t` through `[sp]` and emits 8-uop `ld4`/`st4` microcode; byte-addressed `vld1q_u8`/`vst1q_u8` + `vuzp1q/vuzp2q`/`vzip1q/vzip2q` eliminates both stack bounces and microcode stalls.
6. **128-bit `SVE2` (`VL = 128` on Neoverse-V2) offers no gain over `AdvSIMD + EOR3 + PMULL.P8`:** Tested and confirmed `128-bit` `SVE2` executes on the exact same 4x128-bit V-pipes without widening `tbl` or polynomial multiply throughput, while requiring extra predicate live state.
7. **Do NOT strip `_serval_c_cmake_runtime_libs` unconditionally from `serval_c` or edit `bench/*` ratchet files:** Pure-C consumers (`project(... LANGUAGES C)`) require `$<INSTALL_INTERFACE:$<$<NOT:$<LINK_LANGUAGE:CXX>>:...>>`.

### Prioritized Combined ARM64 Roadmap (Apple Silicon M4/M5 Max + Linux Server ARM64)
1. **[P1 — Native macOS AppleClang 21 Re-Verification & Mach-O `tests/audit_isa.py`]:** Run `22/22` CTest + `bench_serval_v2` (`M2-DEC`, `R4`, `T32`, `T64`) + `bench_rateless` on M5 Max and M4 Max to measure the compound uplift of newly enabled Darwin `NEON_SHA3`, `SERVAL_V2_RESOLVE_SHA3_FASTPATH`, `51/51` `kNeonKernelTable`, and `2.09x` `T64`; extend `tests/audit_isa.py` to parse thin/universal Mach-O `.o`/`.dylib`/executables via `llvm-objdump` and `nm -gU` (failing closed on non-`arm64` Mach-O headers).
2. **[P2 — Hybrid `P + E` Dynamic Atomic Tile Stealing & `hw.perflevel0` Sizing in `ThreadPool`]:** On M4 Max (`12P + 4E`), `12T` Mode 2 decode hits `11.23 GB/s` while `16T` drops to `9.74 GB/s` due to static `total / active` barrier partitioning waiting on E-cores. Partition `total >= 4 * active` into `4 * active` cache-line chunks with an `alignas(128)` atomic cursor after each worker finishes its initial slice, and query `hw.perflevel0.physicalcpu` on macOS when `num_threads == 0`.
3. **[P3 — Apple M4/M5 `FEAT_SME2` (`+sme2`, `SVL = 512-bit`) Streaming Outer-Product Leaf TU]:** Gate `LUTI4` multi-vector table lookups and `ZA` outer-product accumulation via `sysctlbyname("hw.optional.arm.FEAT_SME2", ...)` on `coded_bytes >= 4096` or Cauchy panels `num_dst >= 8 && len >= 512` to amortize `smstart sm` / `smstop sm`.
4. **[P4 — `PMULL.P8` Multi-Class Deferred Reduction for `M2-DEC` & `R4` Cache Evaluators]:** Accumulate batches of `32` `A`-classes into 8 widened `vmull_p8` Q-registers before reducing mod `0x11D` (`4` reductions instead of `128`, cutting `dst` L1d RMW traffic by `32x`).
5. **[P5 — Strip-Interleaved `M2-DEC` Folded Cache Layout for `S >= 16 KiB`]:** Interleave the `5` sub-slots at `1–4 KiB` strip granularity (`[class a][strip][k = 0..4][lo/hi]`) in `m2_dec.cpp` so `40 MiB` (`W = 1024, S = 65536`) class evaluation streams sequentially instead of across `10` `32/64 KiB`-strided pointers.
6. **[P6 — Packed `uint16x8_t` `fwht_mod255_neon`, `neon_deriv_16block` Q-Array Cleanup & BSD/Windows `FEAT_SHA3` Probes]:** Double `fwht_mod255_neon` lane density (`[0, 254]` sums `<= 508` fit in `uint16x8_t`), replace `uint8x16_t acc[4]` stack-indexed arrays in `neon_deriv_16block`, and add FreeBSD `elf_aux_info(AT_HWCAP, ...)` + Windows ARM64 `IsProcessorFeaturePresent` `SHA3` detection in `cheetah_rateless_cpu.cpp`.

---

## 5. Combined Intel / `x86-64` Cross-Port Findings

### Already Active Cross-Platform on `x86-64` in Unified `1ed4c15`
- **All-ISA `srcs[i] == dst` Exact-Alias Safety (`6637368` + `1ed4c15`):** `stream_dot_gf16_1dst` and `stream_dot_gf32_1dst` are now 100% exact-alias safe across `scalar`, `SSSE3`, `AVX2`, `AVX2_GFNI`, `AVX-512`, and `AVX512_GFNI` at arbitrary `cnt` (`> 32` / `> 64`), verified by `test_serval_v2_stream`.
- **GCC 13 `-Werror` & Pure-C / Linker Hygiene (`753a705` + `6637368`):** `kernels_scalar.cpp` `-Wstringop-overflow=` fix, `$<INSTALL_INTERFACE:$<$<NOT:$<LINK_LANGUAGE:CXX>>:...>>` C++ runtime library propagation, and `test_adversarial_api` archive link ordering apply cleanly to Linux/macOS `x86-64`.

### Prioritized Follow-Up Roadmap for Intel / `x86-64`
1. **[P1 — Default `-mtune=generic` Instead of Hardcoded AMD `-mtune=znver5` Cascade (`CMakeLists.txt:319-326`)]:** `foreach(_tune znver5 znver4 znver3 generic)` currently applies AMD Zen 5 cost/unroll models unconditionally to all Intel Xeon and Core builds. Default `CHEETAH_RATELESS_TUNE_FLAG` to `-mtune=generic` and expose an opt-in `-DCHEETAH_RATELESS_X86_TUNE=<arch>` option.
2. **[P1 — Port Unreduced `PCLMULQDQ` / `VPCLMULQDQ` Deferred-`0x11D`-Reduction & Fill Non-GFNI Scalar Data-Plane Slots]:**
   - Our `2.09x` `T64` and zero-spill `T32` / `stream_dot_gf32_1dst` / `mac4_row_slice_gf32` speedup comes from accumulating unreduced degree-14 carryless products in `GF(2)[x]` and reducing mod `0x11D` once via split-nibble `pshufb`. Porting 64-bit masked `pclmulqdq`/`vpclmulqdq` (`0x0F`/`0xF0` even/odd byte masking, 4-lane or 16/32-lane parallel) will substantially accelerate non-GFNI `SSSE3`/`AVX2` CPUs (Intel Haswell–Skylake, AMD Zen 1–3).
   - Vectorize `mul_vec_gf32` in `kernels_avx2.cpp:10541` and `kernels_avx512.cpp:9231` (currently bound to `&detail::scalar_mul_vec_gf32`), plus the `7` scalar data-plane slots (`eval_point_gf{8,16,32}`, `eval_subcoset_small_gf{8,16,32}`, `mul_vec_gf32`) in `kernels_{ssse3,avx128}.cpp`.
3. **[P1 — Port 1-Pass `r4_leaf_gf{8,16,32}` & Fused `d_lim == 5` Bank Fold+Scale to `x86-64` `AVX-512` (With ZMM Spill Audit)]:** Extend `v2_stream_nibble_impl.hpp`'s 1-pass `d_lim == 5u` bank fold+scale (`kSlab = 2048u` for `32–48 KiB` L1d) and `kernels_avx512.cpp`'s `eval_point` leaves to `x86-64` `AVX-512`, and audit `kernels_avx512*.cpp` / `v2_stream_avx512.cpp` under GCC 13+ and Clang 18+ to ensure `0` hot-loop `[rsp]` ZMM stack spills.
4. **[P2 — Extend `tests/audit_isa.py --check-linked-elfs` Per-Symbol Disassembly Audit to `x86-64`]:** Currently `--check-linked-elfs` audits per-symbol ISA purity across linked AArch64 shared libraries and executables (catching header/template inline ISA leaks outside leaf TUs); mirror the exact per-symbol disassembly check for `x86-64` ELF (`SSE2` baseline vs `SSSE3`/`AVX2`/`AVX2_GFNI`/`AVX512`/`AVX512_GFNI` leaf symbol sets).
5. **[P2 — Intel Hybrid `P + E` Core Topology & Short-Burst `AVX-512` Frequency-Licensing Sizing]:**
   - Teach `ThreadPool::select_cpu_list` (`thread_pool.hpp`) and `CThreadPool` (`serval_c.cpp`) to order Intel 12th–15th Gen (Alder/Raptor/Arrow Lake) P-cores ahead of E-cores (`/sys/devices/cpu_core/cpus` / `CPUID 0x1A` / Windows `EfficiencyClass`) paired with dynamic `4 * active` tile stealing.
   - Benchmark short 64-byte `T32`/`T64` bursts on Skylake-X/Cascade Lake/Ice Lake Xeons; if 512-bit ZMM transitions trigger AVX-512 frequency licensing downclocks, prefer 256-bit `AVX512VL` EVEX (`YMM0..YMM31` `vpternlogd` + `vgf2p8affineqb` with zero upper-ZMM dirtying) or `Avx2Gfni` for tiny-packet calls.
