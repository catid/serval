# Serval — Apple Silicon (`arm/macbook`) Optimizations, Benchmarks & Next-Swarm Roadmap

Base commit: `68ed42b` (`main`)
Code commit on `arm/macbook`: `0bb1347`

---

## 1. Hardware, OS, Toolchain & Verified Runtime SIMD/ISA Dispatch

### Tested Machines
| Role | Machine | SoC & Core Topology | Memory & Cache Granule | OS & Toolchain |
|---|---|---|---|---|
| Local | MacBook Pro (M5 Max) | **Apple M5 Max** — 18 cores (`6` Super + `12` Performance, `0` Efficiency) | 128 GB unified RAM, **128 B** L1d/L2 coherence line, **16 KiB** VM page, 128 KiB P/S-core L1d | macOS `27.2.1` (Darwin `26.2.0`), AppleClang `21.0.0.21000013`, CMake `4.3.0`, Ninja `1.13.2` |
| Remote (`scenefit`) | MacBook Pro / Mac Studio (M4 Max) | **Apple M4 Max** — 16 cores (`12` Performance + `4` Efficiency) | 64 GB unified RAM, **128 B** L1d/L2 coherence line, **16 KiB** VM page, 128 KiB P-core L1d | macOS `26.5.2` (Darwin `25.5.0`), AppleClang `21.0.0.21000013`, CMake `4.5.1`, Ninja `1.13.2` |

### Verified Runtime SIMD / ISA Path
- **Active runtime ISA:** `serval_active_isa()` / `serval::active_isa()` returns **`SERVAL_ISA_NEON` (`1`, `IsaLevel::Neon`)** across C++, C99 static/shared libraries, Rust, Go, and Python bindings on **both M5 Max and M4 Max**.
- **Darwin `sysctl` feature flags observed on macOS 26 / 27:**
  - `hw.optional.arm.AdvSIMD = 1`, `hw.optional.neon = 1` *(note: unqualified `hw.optional.AdvSIMD` is absent on macOS 26/27; `cheetah_rateless_cpu.cpp` compiles ARM64 unconditionally with baseline ASIMD)*
  - `hw.optional.arm.FEAT_PMULL = 1`, `hw.optional.arm.FEAT_AES = 1`, `hw.optional.arm.FEAT_SHA3 = 1`, `hw.optional.arm.FEAT_DotProd = 1`, `hw.optional.arm.FEAT_I8MM = 1`, `hw.optional.arm.FEAT_SME2 = 1` (plus `FEAT_SME2p1 = 1` on M5 Max)
  - `hw.cachelinesize = 128`, `hw.pagesize = 16384`
- **Instructions executed on macOS arm64 (`-mcpu=apple-m1` universal macOS baseline) vs. portable Linux (`-march=armv8-a`):**
  - On macOS arm64, every supported Mac is Apple M1 (`ARMv8.5-A + SHA3 + Crypto`) or newer; AppleClang automatically emits hardware `tbl.16b` (split-nibble GF8 LUTs), `pmull.8h` / `pmull2.8h` (polynomial carryless multiplies with deferred mod-`0x11D` reduction), and `eor3.16b` (`FEAT_SHA3` 3-way XOR).
  - Under strict portable Linux ARMv8.0-A (`-mcpu=generic -march=armv8-a+nosha3+nocrypto+nolse+nodotprod+nofp16`), all three ARM64 SIMD leaves (`fwht_neon.cpp`, `kernels_neon.cpp`, `v2_stream_neon.cpp`) compile cleanly with **`0` `eor3`**, **`0` 64-bit Crypto `pmull 1q/2d`**, **`0` LSE atomics**, and **`0` SVE/SME instructions**.
- **Unintended ARM64 scalar fallbacks & dispatch bottlenecks found and fixed in `0bb1347`:**
  1. `fwht_mod255`, `fwht_mod65535`, `mul_mod255_array`, and `mul_mod65535_array` (`src/internal/core/fwht_scalar.cpp`) previously dispatched only to AVX2/AVX-512 and executed **100% scalar** on ARM64.
  2. Seven data-plane slots in `kNeonKernelTable` (`eval_point_gf{8,16,32}`, `eval_subcoset_small_gf{8,16,32}`, and `mul_vec_gf32` in `src/internal/kernels/kernels_neon.cpp`) previously pointed to `&detail::scalar_*` (whereas `kAvx2KernelTable` had SIMD Section 10 evaluators and GFNI TUs had SIMD `mul_vec_gf32`). *(The remaining 4 scalar slots `batch_inv_gf{16,32}` and `lch_{i,}fft_1d_gf16` are 1D `O(E)` control-plane helpers that are also scalar in `kAvx2KernelTable`.)*
  3. `SERVAL_V2_DISPATCH_CALL` (`src/internal/v2_stream/v2_stream_kernels_dispatch.hpp`) previously had direct tail-call fastpaths only for `Avx512Gfni` and `Avx2Gfni`, forcing every ARM64 `v2_stream` leaf call through an indirect `kTable[isa]` lookup + `blr`.

---

## 2. Summary of Commit 1 (`0bb1347`) Fixes, Optimizations & Verification

1. **Zero-Warning macOS Build & CMake Linker Fixes (`cmake/c_api.cmake`, `CMakeLists.txt`):**
   - Scoped automatic C++ runtime library propagation on static `serval_c` to `$<INSTALL_INTERFACE:$<$<NOT:$<LINK_LANGUAGE:CXX>>:...>>` (when `SERVAL_C_CXX_RUNTIME_LIBS` is not manually overridden), eliminating duplicate `-lc++` warnings on Apple `ld` while preserving installed standalone pure-C (`project(... LANGUAGES C)`) static linking (`test_c_api_installed_pure_c`).
   - Prepended `serval_c` ahead of `cheetah_rateless` on `test_adversarial_api` so CMake resolves `libserval.a libcheetah_rateless.a` once without duplicate-archive warnings.
2. **macOS Bash 3.2 `set -u` Fix in Go Native Build (`bindings/go/build_native.sh`):**
   - Guarded `wait_batch()` when `RUNNING == 0` so TU counts divisible by `MAX_JOBS=12` (`24` TUs on ARM64 after adding `fwht_neon.cpp`) do not trigger `PIDS[@]: unbound variable` on macOS `/bin/bash` 3.2.
3. **Isolated ARM64 NEON End-Around-Carry FWHT (`src/internal/core/fwht_neon.cpp`, `fwht_scalar.cpp`, `tower.hpp`, `CMakeLists.txt`, `bindings/{rust,go,python}`, `tests/test_tower_fwht.cpp`):**
   - Added L1d-tiled (`4096 × uint32_t = 16 KiB`) fused Radix-16 `uint32x4_t` `fwht_mod255_neon` and `fwht_mod65535_neon` (using three order-3 `vuzp1q_u32`/`vuzp2q_u32` lane rotations for in-register `dist = 1, 2` stages) plus overlap/alias-safe `mul_mod{255,65535}_array_neon`.
4. **Native ARM64 NEON `mul_vec_gf32` & Section 10 Polynomial Evaluators (`src/internal/kernels/kernels_neon.cpp`):**
   - Implemented `neon_mul_vec_gf32` across 16 `GF(2^32)` lanes/iter via `vld4q_u8`/`vst4q_u8` + `vmull_p8` tower Karatsuba with 4-way deferred mod-`0x11D` `vqtbl1q_u8` reduction (**2.70×** over scalar, LE/BE clean, alias-safe).
   - Implemented 64B-strip L1d-resident `neon_eval_point_gf{8,16,32}` and `neon_eval_subcoset_small_gf{8,16,32}` (**9.86×–10.93×** over scalar, stack frames `<= 8,064 B`).
5. **ARMv8.0-A `PMULL.P8` Deferred-Reduction `v2_stream` Kernels, Direct NEON Dispatch, Fused `d = 5` Bank Fold & 16 KiB Page-Aligned L1d Slabs (`v2_stream_neon.cpp`, `v2_stream_nibble_impl.hpp`, `v2_stream_kernels_dispatch.hpp`):**
   - Replaced per-packet 18-Q-reg (288 B) nibble-LUT loads in `tiny_dot_gf32_64b_neon`, `tiny_dot_gf32_64b_indexed_neon`, `tiny_scale_gf32_64b_neon`, `stream_dot_gf32_1dst_neon` (`cnt >= 2`), and `stream_dot_gf16_1dst_neon` (`cnt >= 4`) with 8-accumulator `vmull_p8`/`vmull_high_p8` loops that reduce mod `0x11D` **once** per batch.
   - Added 1-pass in-register `d_lim == 5` bank fold+scale for 32-register ISAs (`r4_d5` profile).
   - Increased NEON L1d slab size in `v2_stream_nibble_impl.hpp` from `2 KiB` to `8 KiB`/plane (`16 KiB` destination = 1 macOS arm64 VM page, leaving AVX-512 unchanged at `2 KiB`), eliminating 16 KiB dTLB thrashing across the 40 MiB cache at `W = 1024, S = 65536`.
6. **Apple Silicon 128-Byte Coherence Padding & Worker Thread QoS (`include/cheetah_rateless/thread_pool.hpp`, `src/serval_c.cpp`):**
   - Padded `ThreadPool::WorkerSlot`, `CThreadPool::Slot`, and `dispatch_active_` / `stop_` atomics to `128 B` (`kPoolCoherenceBytes`) on `__APPLE__ && __aarch64__` while keeping public `kCacheLineBytes == 64u` intact.
   - Set `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)` on macOS worker threads so hybrid Apple Silicon (e.g. M4 Max `12P + 4E`) schedules helpers onto Performance/Super cores instead of bottlenecking synchronous `parallel_for` barriers on Efficiency cores.

### Verification Status
- **CMake + Ninja Release builds (`-j4`):** `0` compiler warnings, `0` linker warnings on both M5 Max and `scenefit` M4 Max.
- **Full CTest (`22/22` on both machines):** `100%` PASS (`31.18 s` M5 Max, `32.01 s` M4 Max; independently re-verified by `repo-scout`).
- **ABI / Symbol / Spill / Portable ARMv8.0-A Audit:**
  - `nm -gU build/libserval.dylib`: exact **`98`** `_serval_*` `SERVAL_1.0` C99 exports.
  - SIMD leaf `.o` globals: `fwht_neon.cpp.o = 4`, `kernels_neon.cpp.o = 1`, `v2_stream_neon.cpp.o = 19`; `0` weak/COMDAT, `0` `__mod_init_func`/`.init_array`, `0` inner-loop Q-register stack spills, `0` post-ARMv8.0-A leaks under `-mcpu=generic -march=armv8-a+nosha3+nocrypto+nolse+nodotprod+nofp16`.
- **Bindings (Local M5 Max):** Rust (`4/4` unit + `1/1` doctest + demo), Go (`4/4` + demo), Python (`4/4` + demo) — all PASS (`active ISA: Neon`).

---

## 3. Locked Before vs. After Benchmark Results (`/tmp/purrfec_bench.lock`)

All runs executed under exclusive `/tmp/purrfec_bench.lock` with `100%` bit-exact `memcmp` verification (`verified=1`).

### 3.1 Back-to-Back Kernel Microbenchmarks (Local M5 Max, Same Process)
| Kernel | Shape | Scalar (Before on ARM64) | Native ARM64 NEON (After) | Speedup |
|---|---|---:|---:|---:|
| `fwht_mod65535` | `N = 65,536` | `91.9 us` | **`66.7 us`** | **1.38×** |
| `mul_vec_gf32` | `N = 4,096` | `4,810 ns` | **`1,778 ns`** | **2.70×** |
| `eval_point_gf16` | `1024 × 1408 B` | `707.15 us` | **`71.70 us`** | **9.86×** |
| `eval_subcoset_small_gf16` | `1024 -> 16 × 1408 B` | `690.55 us` | **`63.15 us`** | **10.93×** |

### 3.2 `bench_serval_v2` (`M2-DEC`, `R4`, `T32`) — M5 Max & `scenefit` M4 Max
| Suite & Config | Metric | M5 Max Before | M5 Max After | M5 Gain | M4 Max Before | M4 Max After | M4 Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| `m2 W=128 S=1408 loss=10 r=0` | `dec_gbs` (`add_rep_p50`) | `2.6301 GB/s` (`2709 ns`) | **`3.1638 GB/s`** (`2166 ns`) | **+20.3%** | `1.1960`\* | `0.5545`\* | *(SSH E-core <50ms)* |
| `m2 W=128 S=1408 loss=25 r=0` | `dec_gbs` (`add_rep_p50`) | `1.3115 GB/s` (`2083 ns`) | **`1.7068 GB/s`** (`1583 ns`) | **+30.1%** | `0.5921`\* | `0.4879`\* | *(SSH E-core <50ms)* |
| `m2 W=1024 S=1408 loss=10 r=0` | `dec_gbs` (`add_rep_p50`) | `1.4393 GB/s` (`6000 ns`) | **`1.8926 GB/s`** (`4333 ns`) | **+31.5%** | `0.8973 GB/s` | `0.8915 GB/s` | ~0% |
| `m2 W=1024 S=1408 loss=10 r=16` | `dec_gbs` (`add_rep_p50`) | `1.0647 GB/s` (`6708 ns`) | **`1.5286 GB/s`** (`4916 ns`) | **+43.6%** | `1.3826 GB/s` | `0.8999`\* | *(SSH E-core ramp)* |
| `m2 W=1024 S=1408 loss=25 r=0` | `dec_gbs` (`add_rep_p50`) | `0.8063 GB/s` (`3500 ns`) | **`1.1452 GB/s`** (`2500 ns`) | **+42.0%** | `1.0588 GB/s` | `0.8206`\* | *(SSH E-core ramp)* |
| `m2 W=1024 S=65536 loss=10` | `dec_gbs` (`add_rep_p50`) | `0.5676 GB/s` (`356.4 us`) | **`1.3923 GB/s`** (`269.7 us`) | **+145.3% (2.45×)** | `1.4101 GB/s` (`272.2 us`) | **`1.5624 GB/s`** (`242.4 us`) | **+10.8%** |
| `r4 W=128 S=1408 default c=4` | `combined_ns` (`add/emit p50`) | `695.97 ns` (`375/1125`) | **`531.07 ns`** (`250/1041`) | **+31.0%** | `571.41 ns` | `576.16 ns` (`291/1166`) | ~0% |
| `r4 W=1024 S=1408 default c=4` | `combined_ns` (`add/emit p50`) | `998.58 ns` (`334/2416`) | **`833.34 ns`** (`250/2084`) | **+19.8%** | `880.71 ns` (`292/2333`) | **`861.88 ns`** (`292/2250`) | **+2.2%** |
| `r4 W=1024 S=1408 default c=16` | `combined_ns` (`add/emit p50`) | `582.88 ns` (`417/2416`) | **`487.33 ns`** (`375/2084`) | **+19.6%** | `545.11 ns` (`375/2333`) | **`513.12 ns`** (`375/2250`) | **+6.2%** |
| `r4 W=1024 S=1408 r4_d5 c=4` | `combined_ns` (`emit_p50`) | `1092.79 ns` (`2875 ns`) | **`840.37 ns`** (`2167 ns`) | **+30.0%** | `903.09 ns` (`2500 ns`) | **`858.08 ns`** (`2291 ns`) | **+5.2% (+9.1% emit)** |
| `r4 W=1024 S=1408 lazy c=166` | `combined_ns` (`emit_p50`) | `2068.83 ns` (`147.9 us`) | **`721.55 ns`** (`113.0 us`) | **+186.7% (2.87×)** | `746.03 ns` (`120.5 us`) | **`697.95 ns`** (`112.9 us`) | **+6.9%** |
| `t32 W=64 S=64 burst=1` | `emit_p50 / dec_rep_p50` | `333 / 375 ns` | **`250 / 292 ns`** | **+33.2% / +28.4%** | `250 / 292 ns` | **`250 / 292 ns`** | *(24 MHz tick floor)* |
| `t32 W=64 S=64 burst=3` | `emit_p50 / dec_rep_p50` | `292 / 500 ns` | **`250 / 334 ns`** | **+16.8% / +49.7%** | `250 / 375 ns` | **`250 / 334 ns`** | **+12.3% dec (`p10` 125->83ns)** |

*\*Over non-interactive `ssh scenefit`, XNU spawns short `<50 ms` single-threaded CLI child processes on M4 Max's 4 E-cores until ~100 ms of sustained CPU promotes the process to P-cores (diagnosable via `add_src_p50 = 84–167 ns` on E-core vs `41 ns` on P-core).*

### 3.3 `bench_rateless --quick --suite all_extended` (v1 Mode 2 Streaming)
| Config (`mode2`) | M5 Max Before (`load~1`) | M5 Max After (`load~7–13`)\*\* | `scenefit` M4 Max Before | `scenefit` M4 Max After | `scenefit` M4 Gain |
|---|---:|---:|---:|---:|---:|
| `1T W=128 S=1408 25% burst(32)` Enc / Dec | `1.715 / 2.504 GB/s` | `1.721 / 2.511 GB/s` (`84.3 us`) | `1.542 / 2.257 GB/s` | `0.711`\* / `2.003 GB/s` (prog) | ~parity (1T P-core) |
| `1T W=256 S=65536 10% unif` Enc / Dec | `2.064 / 2.506 GB/s` | `1.905 / 2.348 GB/s` | `2.074 / 2.530 GB/s` | **`2.069 / 2.532 GB/s`** | parity (`p99` `1043->908 us`) |
| `1T W=1024 S=1408 25% unif` Enc / Dec | `1.051 / 1.156 GB/s` | `1.008 / 1.073 GB/s` | `0.995 / 1.100 GB/s` | **`0.996 / 1.097 GB/s`** | parity |
| `1T W=1024 S=1408 25% burst(256)` Enc / Dec | `0.781 / 1.479 GB/s` | `0.739 / 1.415 GB/s` | `0.719 / 1.311 GB/s` | **`0.720 / 1.315 GB/s`** | parity (`1326->1322 us`) |
| **`4T W=1024 S=1408 10% unif` Enc / Dec** | `5.962 / 7.363 GB/s` | `5.149 / 6.268 GB/s` | `3.624 / 4.013 GB/s` | **`6.403 / 7.811 GB/s`** | **+76.7% Enc / +94.6% Dec** |
| **`12T W=1024 S=1408 10% unif` Enc / Dec** | `14.953 / 16.750 GB/s` | `14.616 / 16.478 GB/s` | `3.948 / 4.945 GB/s` | **`7.611 / 11.227 GB/s`** | **+92.8% Enc / +127.0% (2.27×) Dec** |
| **`16T/18T W=1024 S=1408 10%` Enc / Dec** | `11.677 / 13.837 GB/s` (18T) | `11.664 / 13.238 GB/s` (18T) | `5.706 / 5.928 GB/s` (16T) | **`8.991 / 9.738 GB/s`** (16T) | **+57.6% Enc / +64.3% Dec** |

*\*\*M5 Max `bench_rateless` After ran while sibling repo builds held host `loadavg 7.1–13.1` (the untouched `O(W)` Cauchy baseline column shifted by the same ~5–8% background DRAM contention); `scenefit` M4 Max at `loadavg 1.9` confirms exact 1T parity and +58% to +127% MT scaling.*

---

## 4. Dead Ends & Pitfalls Evaluated / Avoided (Do NOT Repeat)

1. **Do NOT change `kCacheLineBytes` from `64u` to `128u` in `include/cheetah_rateless/types.hpp`:**
   - `src/internal/core/thresholds.hpp:352` enforces `static_assert(alias_free_row_stride(1u) == 64u)`, and public workspace sizing contracts depend on `64u`. Always keep 128B coherence alignment localized to internal worker/control structures (`kPoolCoherenceBytes = 128u`).
2. **Do NOT emit unguarded `veor3q_u8` (`EOR3`) or Crypto 64-bit `vmull_p64` in baseline `NEON` TUs (`fwht_neon.cpp`, `kernels_neon.cpp`, `v2_stream_neon.cpp`):**
   - On Linux ARM64, `cheetah_rateless_cpu.cpp` selects `IsaLevel::Neon` on `HWCAP_ASIMD` alone, and `tests/audit_isa.py --arm64-obj` rejects any `eor3`, `pmull v*.1q`, `aese`, LSE, or SVE/SME opcode in baseline `NEON` objects. Use mandatory ARMv8.0-A 8-bit `vmull_p8`/`vmull_high_p8` + `veorq_u8` (which AppleClang automatically fuses into `eor3.16b` on macOS `-mcpu=apple-m1` while compiling to clean `eor.16b` on Linux `-march=armv8-a`), or add a separate runtime-probed `NeonSha3` TU.
3. **Do NOT unconditionally remove `_serval_c_cmake_runtime_libs` from `target_link_libraries(serval_c ...)` in `cmake/c_api.cmake`:**
   - `test_c_api_installed_pure_c` tests an external consumer with `project(serval_pure_c_consumer LANGUAGES C)` (no `CXX` language enabled in CMake), which relies on `$<INSTALL_INTERFACE:$<$<NOT:$<LINK_LANGUAGE:CXX>>:...>>` to receive `-lc++` / `-lstdc++`.
4. **Do NOT use `PMULL.P8` deferred reduction for `cnt == 1` in `stream_dot_gf32_1dst_neon` (or `cnt < 4` in `stream_dot_gf16_1dst_neon`):**
   - For a single source across a large buffer (`S = 1408..65536`), hoisting the 9 split-nibble LUT pairs (18 Q-regs) once before the loop executes `18` `tbl.16b` without a 4-plane mod-`0x11D` `uzp1/uzp2 + tbl` reduction epilogue (`18 pmull + 8 uzp + 8 tbl`). `PMULL.P8` deferred reduction wins as soon as `cnt >= 2` (GF32) or `cnt >= 4` (GF16) because the reduction epilogue and `dst` RMW traffic are amortized `cnt` ways.
5. **Do NOT edit `bench/bench_rateless.cpp` (e.g. its Linux-only `#if defined(__linux__)` `mkdir_p` helper):**
   - `AGENTS.md` §3.4 designates `bench/*` as a ratchet-only harness; pre-create `--csv-dir` directories externally before invoking `bench_rateless`.

---

## 5. Prioritized Algorithmic & Apple Silicon Roadmap for the Next Swarm

### P1. Runtime-Gated `Arm64Sha3` (`+sha3+aes`) & `Arm64Sme2` (`+sme2`) Sub-Tiers + Mach-O `tests/audit_isa.py`
- **Opportunity:** Add runtime detection via `sysctlbyname("hw.optional.arm.FEAT_SHA3", ...)` / Linux `HWCAP_SHA3` and `sysctlbyname("hw.optional.arm.FEAT_SME2", ...)` (preserving the frozen 8-value `serval_isa_t` C99 enum via internal kernel sub-dispatch or an opt-in tier if ABI stays frozen):
  - **`+sha3` TU:** Unlocks explicit `veor3q_u8` (`EOR3`) on Linux ARMv8.2+/Graviton3+ as well as `-mcpu=generic` Darwin builds.
  - **`+sme2` TU (M4 / M5):** `FEAT_SME2` (`SVL = 512-bit`) provides multi-vector `LUTI4` table lookups and `ZA` outer-product accumulation. Gate entry on `coded_bytes >= 4096` or Cauchy panel `num_dst >= 8 && len >= 512` so `smstart sm` / `smstop sm` transition latency is amortized.
- **Tooling gap to close simultaneously:** Extend `tests/audit_isa.py` to parse thin `arm64` Mach-O objects, archives, and `.dylib` export tries via `llvm-objdump` / `nm -gU` alongside Linux ELF `readelf`/`objdump` (and add `-mcpu=generic` ahead of `-march=armv8-a` on Darwin when testing portable baseline codegen).

### P2. Dynamic Tile Stealing in `ThreadPool` & `CThreadPool` for Hybrid `P + E` Cores
- **Evidence:** On `scenefit` M4 Max (`12P + 4E`), `12T` Mode 2 decode reaches **`11.23 GB/s`**, whereas `16T` drops to **`9.74 GB/s`** (and on M5 Max `6S + 12P`, `12T` reaches `16.48 GB/s` vs `18T` `13.24 GB/s`) because `dispatch_range()` partitions `[begin, end)` statically as `total / active`, forcing fast Super/P-cores to spin waiting for slower P/E-cores or OS-preempted threads at the synchronous barrier.
- **Fix:** When `total >= 4 * active`, partition `[begin, end)` into `4 * active` cache-line-aligned chunks with an `alignas(128) std::atomic<size_t> next_chunk_` cursor after each worker finishes an initial static slice. Also consider a helper querying `sysctlbyname("hw.perflevel0.physicalcpu", ...)` + `perflevel1` on macOS when `num_threads == 0` so default pool sizing avoids E-cores by default.

### P3. `PMULL.P8` Multi-Class Deferred Reduction for `M2-DEC` & `R4` Cache Evaluators
- **Where:** `stream_m2_eval_cache_cm_d5_neon` and `stream_m2_eval_cache_neon` (`src/internal/v2_stream/v2_stream_neon.cpp` / `v2_stream_nibble_impl.hpp`).
- **Why:** Currently `M2-DEC` `add_repair` (`A = 128` classes) folds `d = 5` sub-slots per class, scales by `w16_vec[a]` via 6 split-nibble `tbl.16b`, and reads+writes `dst` **`A = 128` times** per L1d slab. Holding 8 widened `vmull_p8` accumulators across batches of `32` classes in registers (32B strip per plane) eliminates `100%` of per-class `w16` LUT loads, reduces mod `0x11D` `4` times instead of `128` times, and cuts `dst` L1d RMW traffic by **32×**.

### P4. Strip-Interleaved `M2-DEC` Folded Cache Layout for Large Payloads (`S >= 16 KiB`)
- **Where:** `src/internal/v2_stream/m2_dec.cpp` (`cache_data` indexing).
- **Why:** For `W = 1024, S = 65536`, `cache_data` is `40 MiB` (`128` classes × `5` sub-slots × `64 KiB`). Even with our `8 KiB`/plane (`16 KiB` page) NEON slab fix (**2.45× speedup** on M5 Max), evaluating one class touches `10` pointers separated by `32 KiB`/`64 KiB` strides. Interleaving the `5` sub-slots at `1 KiB` or `4 KiB` strip granularity (`[class a][strip][k = 0..4][lo/hi]`) turns 10 strided streams per class into **1 sequential hardware-prefetched burst**, improving both L2 prefetcher efficiency and dTLB locality without changing any wire format or public ABI.

### P5. 16-Bit Packed `uint16x8_t` `fwht_mod255_neon` & Remaining 4 `kNeonKernelTable` Control-Plane Slots
- **Where:** `src/internal/core/fwht_neon.cpp` and `src/internal/kernels/kernels_neon.cpp`.
- **Why:**
  - In `fwht_mod255_neon`, canonical inputs lie in `[0, 254]`, so `a + b <= 508` and `(s + 1) >> 8` fit natively in unsigned `uint16x8_t` lanes without 32-bit widening — doubling NEON throughput (`8` lanes/Q-reg instead of `4`) for `GF(2^8)` Walsh-domain locators.
  - Vectorizing `lch_fft_1d_gf16`, `lch_ifft_1d_gf16`, `batch_inv_gf16`, and `batch_inv_gf32` in `kernels_neon.cpp` will bring `kNeonKernelTable` from `47/51` to `51/51` native SIMD slots and accelerate control-plane polynomial setup at small `S` / high `E`.

---

## 6. Intel / x86_64 Follow-Up Findings (Cross-Repo Audit)

*(Note: Serval already has clean x86_64 MSVC/CPUID/XCR0 hygiene in `CMakeLists.txt:310-313` and `src/cheetah_rateless_cpu.cpp:89-188` — including `Avx2Gfni` on Intel 12th–15th Gen client CPUs and `Avx512` without requiring `VPCLMULQDQ` on Skylake-X/Cascade Lake — and `tests/audit_isa.py` was not modified on `arm/macbook`, so there is zero Intel macOS/Linux ISA-audit regression risk.)*

1. **Default `-mtune=generic` Instead of Hardcoded AMD `-mtune=znver5` (`CMakeLists.txt:319-326`):**
   - `foreach(_tune znver5 znver4 znver3 generic)` (`CMakeLists.txt:320`) unconditionally applies AMD Zen 5 instruction cost models and loop unrolling to every non-MSVC `x86_64` build, including Intel Xeon and Core hosts.
   - **Action:** Default `CHEETAH_RATELESS_TUNE_FLAG` to `-mtune=generic` and expose an opt-in `-DCHEETAH_RATELESS_X86_TUNE=<arch>` cache variable.
2. **Vectorize Remaining Scalar Data-Plane Slots on Non-GFNI Intel Tiers (`src/internal/kernels/kernels_{avx2,avx512,ssse3,avx128}.cpp`):**
   - **Haswell–Comet Lake (`Avx2`) & Skylake-X/Cascade Lake (`Avx512`):** `src/internal/kernels/kernels_avx2.cpp:10541` and `src/internal/kernels/kernels_avx512.cpp:9231` still bind `mul_vec_gf32` to `&detail::scalar_mul_vec_gf32`, even though `AVX2` already compiles with `-mpclmul` and `AVX512` has 512-bit `vpshufb` (while `Avx2Gfni` and `Avx512Gfni` have `0` scalar data-plane slots). Port the 4-way deferred mod-`0x11D` `pclmulqdq` + `vpshufb` tower Karatsuba pattern from `neon_mul_vec_gf32`.
   - **Legacy 128-Bit x86 (`Ssse3` & `Avx128`):** `src/internal/kernels/kernels_ssse3.cpp:7617-7623` and `src/internal/kernels/kernels_avx128.cpp:7889-7895` still bind `7` data-plane slots (`eval_point_gf{8,16,32}`, `eval_subcoset_small_gf{8,16,32}`, `mul_vec_gf32`) to scalar fallbacks despite `-mssse3 -mpclmul`.
3. **Verify `0` ZMM Register Spills on `x86_64` AVX-512 for Fused `d_lim == 5` Bank Fold+Scale (`src/internal/v2_stream/v2_stream_nibble_impl.hpp:1549-1625`, `src/internal/v2_stream/v2_stream_avx512.cpp`):**
   - Commit `0bb1347`'s 1-pass `d_lim == 5` bank fold+scale sits inside `if constexpr (Ops::kLargeRegFile)` and is already active on Intel `AVX-512` (`kSlab = 2048` for 64-byte ZMMs at `v2_stream_nibble_impl.hpp:1563`), eliminating stack round-trips on Skylake-X/Cascade Lake too.
   - **Action:** Run `tests/audit_isa.py` on Linux `x86_64` GCC 13+ and Clang builds to verify the `14` hoisted ZMM split-nibble LUTs + accumulators compile with `0` ZMM stack spills.
4. **Intel Hybrid `P + E` Core Topology & Dynamic Work-Stealing (`include/cheetah_rateless/thread_pool.hpp:208-323`, `src/serval_c.cpp:113-680`):**
   - `ThreadPool::select_cpu_list` (`thread_pool.hpp:208-323`) sorts Linux `PhysicalFirst` threads by `physical_package_id`/`core_id` without distinguishing Intel 12th–15th Gen (Alder/Raptor/Arrow Lake) P-cores from E-cores (`/sys/devices/cpu_core/cpus` vs `/sys/devices/cpu_atom/cpus` or `CPUID 0x1A`), and `CThreadPool` (`src/serval_c.cpp:113-680`) has no Windows `GetLogicalProcessorInformationEx` `EfficiencyClass` preference. Combined with static equal-range barrier splits, E-core stragglers stall P-cores just as observed on M4 Max (`12P + 4E`).
   - **Action:** Pair the P2 dynamic `4 * active` atomic tile-stealing queue with P-core-first ordering on Linux and Windows.
5. **Intel AVX-512 Frequency Licensing on Short 64-Byte `T32` Bursts (`src/cheetah_rateless_cpu.cpp:259-275`, `src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp:1-220`):**
   - `supported_isa()` (`src/cheetah_rateless_cpu.cpp:261-266`) ranks `Avx512Gfni > Avx512 > Avx2Gfni`, and `v2_stream_tiny_avx512_gfni.cpp` executes 512-bit ZMM vectors on single 64-byte `T32` packets. On Skylake-X, Cascade Lake, and Ice Lake Xeons, short 512-bit ZMM bursts can trigger L2 AVX-512 frequency licensing transitions.
   - **Action:** Benchmark 64B–1408B `T32` latency/frequency on Cascade Lake and Ice Lake; if ZMM licensing downclocks short bursts, prefer 256-bit `AVX512VL` EVEX (`YMM0..YMM31` `vpternlogd` + `vgf2p8affineqb` with zero ZMM upper-half dirtying) or `Avx2Gfni` for tiny-packet calls.
