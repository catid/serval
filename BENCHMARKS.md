# Serval (`cheetah-rateless`) Benchmark Report

Comprehensive, reproducible head-to-head performance evaluation of **Serval** (Mode 1 Exact-MDS Block Fountain, Mode 2 Causal Sliding-Window Streaming FEC, and Serval v2 Compact-RAM Fountain & Sub-Microsecond Streaming profiles) across **all 6 x86-64 SIMD CPU ISAs plus portable C++ `scalar`**, **1 to 64 physical cores** on an AMD Ryzen Threadripper 9980X, and **8 reference competitor & fixed-rate MDS libraries** (`wirehair` V1 & V2, `cberner/raptorq`, `fecal`, `siamese`, `CauchyCaterpillar`, `swif-codec`, `catid/cheetah`, and `catid/leopard`, plus auto-detected absent `libisal`).

Every single number in this document and its **8 charts** comes directly from measured CSV and JSON artifacts under [`results/`](results/) and [`results/competitors/`](results/competitors/): the idle-host Serval v2 & fresh competitor benchmark sweep (`2026-12-15`, `results/serval_v2_benchmarks.csv`, `results/competitors/wirehair_fresh.csv`, and `results/competitors/siamese_progressive_fresh.csv`; §9), the refreshed Phase-IV idle-host benchmark sweep (`2026-12-13T14:10:20Z`, Release build, test hooks compiled out, all 6 x86-64 SIMD ISAs running uniform `--full` across every multi-ISA suite), carried-forward `2026-12-12` idle-host suites (`fixed_rate_mds.csv` and `wave_d_r2_highlights.{json,csv}`; §1.1), and historical pre-optimization baselines (`results/baseline_pre_opt/` in §7.3). Across all **26 archived CSV files**, **5,669 verified executed rows** (`verified = 1`, including **160/160** Serval v2 rows across all 6 x86-64 ISAs + `scalar` in `results/serval_v2_benchmarks.csv`, **70** fresh Wirehair rows alongside `24` `unsupported_K` rows in `results/competitors/wirehair_fresh.csv`, **16** fresh Siamese rows alongside `2` `unsupported_W` rows in `results/competitors/siamese_progressive_fresh.csv`, **784 mirror-export rows** under `results/competitors/serval_*.csv`, **13** portable `scalar` rows in `results/serval_scalar_portability.csv`, **87** feature rows in `results/wave_d_r2_highlights.csv`, and **236** rows in `results/next_wave_highlights.csv`) plus **10 verified Monte Carlo summary rows** (**80,000** parallel trials, **5,679** verified rows / **786** mirror-export rows total) passed bit-exact verification with **0 failures** (see §1.3 for per-suite verification rules and `SWiF-Codec` encode-only `verified = 0` probes).

### Headline Results (AMD Ryzen Threadripper 9980X, 64 Physical Cores, `AVX-512+GFNI`)

| Workload | Operating Point | 1-Core Result | 64-Core Result *(or 8T)* | Notes / Comparison |
|---|---|---:|---:|---|
| **Optical-Diode Sender (`id ≈ 4B`)** | `K = 128`, `S = 1,408 B` | **22.85 GB/s** (full-epoch) | **756.61 GB/s** | `19.63 / 17.37 / 22.85 GB/s` at `256 / 1M / 4B+333`; complete 256-batch Tier-3 epochs |
| **Optical-Diode Sender (`id ≈ 4B`)** | `K = 1,024`, `S = 1,408 B` | **16.68 GB/s** (full-epoch) | **446.61 GB/s** (`AVX-512`: **456.28**; all 6 ISAs: `164.35–456.28`) | `14.06 → 16.69 → 16.68 GB/s` across `coord = 1K → 1M → 4B`; `K = 256` 64T: `680.14` (`AVX-512`: `702.24 GB/s`) |
| **Optical-Diode Receiver (`id ≈ 4B`)** | `K = 1,024`, `S = 1,408 B`, 50% LJ | **4.32 GB/s** (2-ep: **3.19**) | **60.11 GB/s** (2-ep: **56.14**) | `203.93 GB/s` at `K = 256`; RaptorQ caps at `2^24` |
| **Mode 1 Block Fountain (5% Loss)** | `K = 1,024`, `S = 1,408 B` | **15.13 / 10.85 GB/s** (Enc/Dec) | — | **3.5× / 6.3×** Wirehair V1; **3.5× / 8.2×** RaptorQ |
| **Mode 1 Block Fountain (50% Loss)** | `K = 1,024`, `S = 1,408 B` | **9.35 / 5.25 GB/s** (Enc/Dec) | 80.34 / **72.15 GB/s** (`AVX2+GFNI`: `90.19 / 80.34`) | **2.51× / 3.25×** Wirehair V1; **2.91× / 4.25×** RaptorQ; 64T dec **2.5×–2.7×** Wirehair V1/V2 |
| **Mode 1 Large Block (`K = 262,144`)** | `S = 64 KiB` (16 GiB block), 50% | **2.09 / 1.00 GB/s** (Enc/Dec) | — | Both Wirehair (`≤ 64K`) and RaptorQ (`≤ 56.4K`) unsupported |
| **Mode 1 Exact-MDS Overhead** | `K = 64, 1,024`, 50% loss | — *(parallel cohorts)* | **0 / 10,000** failures (`0.000%`, 64T) | Wirehair V1: `1.56–1.94%` (max `+109` pkts); Wirehair V2: `0.36–0.40%`; RaptorQ: `0.43–0.51%` |
| **Mode 2 Causal Sliding Window** | `W = 1,024`, `10%` rep, `1,408 B` | **5.65 / 6.14 GB/s** (`3.83 us` p99) | **162.93** / 86.11 GB/s (`compact` canonical) | Beats Siamese on 1T enc, dec & p99 (`4.10 / 5.70`, `3.94 us`); `8T ccd_spread` **44.84 / 45.53 GB/s** |
| **Mode 2 Wide Burst Recovery** | `W = 4,096`, `E = 1,024` burst | **2.81 ms** burst recovery* (`1.71 / 2.36 GB/s`) | — | *Includes `1,024` tail repairs (timer from 1st covering repair); `W = 16K, E = 16,384` blackout in **89.58 ms** (§7.4) |
| **Wave-D Epoch-Cliff Elimination (`F3-Alt`)** | `K = 16K..262K`, `1,408 B` & `64 KiB` | **33.1×–165.7×** lower max-batch cliff | — | `K = 262K, 64 KiB`: `4,720 ms → 28.48 ms` max batch, sustained `0.80 → 0.88 GB/s` (§7.4) |
| **Next-Wave `v1` Mode 2 Hot RSS & Scaling (`NW-1`)** | `W = 1K..16K`, `1,200` / `1,408 B` | **2.79 / 11.65 MiB** (`4.17×` RSS cut; `GF32`: **6.07×**) | **220.98 / 176.52 GB/s** (`W=1K, 10%`); `W=4K, 25%`: **28.74 / 27.30** | Demand-paged cold tail (`+0 B` scratch HWM; `~16–32 KiB` `hot_prref` in `dec_ws`); `W=4K, 25%` 64T **4.97× / 3.35×** Siamese; `ptr_only` `W=1K`: **246.52 / 206.41 GB/s** (§7.5) |
| **Next-Wave `v1` Subspace-Fiber & Basis (`NW-4`)** | `K = 4,096`, `S = 1,408 B`, `b = 256` | **3.75 GB/s** (`100%` loss; `50%`: **5.48 GB/s**) | **16.48 GB/s** *(8T CCD 1; `50%`: **20.88 GB/s**)* | `V_j`-aligned bursts (`K=16K, b=256`: **7.10 GB/s** 8T) + `EXP-7` `c2m` up to **2,254 M elems/s** (§7.5) |
| **Serval v2 Compact Fountain (`BLOCK_PC` / `P32`)** | `K = 1K..16K`, `S = 1,408 B`, `5%..99%` loss | **6.19 GB/s** enc (`P32`); **4.20 / 4.03 GB/s** (`PC`, `1K, 99%`) | — *(1T focus)* | **`1.087×–1.107×` RAM** (`B32_HEAVY`: **`1.051×`**); **`1.96×–2.20×`** faster `99%` decode than fresh Wirehair V2 (**`2.79×–3.34×`** vs V1); non-GFNI `AVX2` `2.22–2.34 GB/s` beats `AVX-512+GFNI` Wirehair (§9.1) |
| **Serval v2 Sliding-Window (`M2-DEC` & `R4`)** | `W = 128..16,384`, `S = 1,408 B` | **6.97 / 5.75 GB/s** `M2-DEC` (`AVX2+GFNI`: **6.67**; `AVX-512`: **6.44**); **380–691 ns** `R4` emit `p50` | — *(1T focus)* | `R4` emit **`2.71×–11.19×` faster** than fresh Siamese (`1.03–13.12 us`), **`37.68×` tighter `p99`** at `W = 4K` (`1.30` vs `49.05 us`), reaches `W = 8,192` in **`1.60 us`** & `W = 16,384` in **`2.94 us`** (§9.2) |
| **Serval v2 Tiny-Packet (`T32` & `T64`)** | `W = 64`, `S = 64 B`, `burst = 1..4` | **120 ns** (`T32`) / **141–160 ns** (`T64`) emit `p50` | — *(1T focus)* | Burst decode **`170–260 ns`** (`T32`, `29.4 KiB` RAM) and **`200–461 ns`** (exact-MDS `GF(2^64)` `T64`, `37.7 KiB` RAM) across 6 backends (`AVX-512+GFNI` → `Scalar`) (§9.2) |

### Contents

1. [Test Environment, Methodology & Reproducibility](#1-test-environment-methodology--reproducibility)
2. [Headline: Optical-Diode Steady-State (`symbol_id > 2^16` & `4B`)](#2-headline-optical-diode-steady-state-symbol_id--216--4b)
3. [File-Over-Time Streaming Delivery & Progressive Mode 2 ("CauchyCaterpillar Mode")](#3-file-over-time-streaming-delivery--progressive-mode-2-cauchycaterpillar-mode)
4. [Mode 1 Block Fountain vs. Competitors (`Wirehair`, `RaptorQ`, `Fecal`)](#4-mode-1-block-fountain-vs-competitors-wirehair-raptorq-fecal)
5. [Mode 2 Causal Sliding-Window Streaming vs. Competitors (`Siamese`, `CauchyCaterpillar`, `SWiF-Codec`)](#5-mode-2-causal-sliding-window-streaming-vs-competitors-siamese-cauchycaterpillar-swif-codec)
6. ["Rateless Tax" Sanity Check vs. Fixed-Rate MDS (`Cheetah`, `Leopard2`, `ISA-L`)](#6-rateless-tax-sanity-check-vs-fixed-rate-mds-cheetah-leopard2-isa-l)
7. [Multi-ISA Scaling, 1–64-Core Threadripper Scaling, Optimization Gains, Wave-D & Next-Wave `v1` Features](#7-multi-isa-scaling-164-core-threadripper-scaling-optimization-gains-wave-d--next-wave-v1-features)
8. [Candid Engineering Tradeoffs: When to Choose Another Library](#8-candid-engineering-tradeoffs-when-to-choose-another-library)
9. [Serval v2 Compact-RAM Fountain & Sub-Microsecond Streaming](#9-serval-v2-compact-ram-fountain--sub-microsecond-streaming)

---

## 1. Test Environment, Methodology & Reproducibility

### 1.1 Host Hardware & Software Provenance

Host metadata and external commit SHAs are recorded in [`results/competitors/environment.txt`](results/competitors/environment.txt) (captured `2026-12-13T14:10:20Z` on the same idle host for both Serval and the refreshed competitor sweeps), [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md) (CPU core/CCD/L3 cache topology), and direct host inspection (`~503 GiB` usable RAM, Ubuntu 24.04 LTS):

| Component | Specification |
|---|---|
| **CPU** | AMD Ryzen Threadripper 9980X (64 physical Zen 5 cores / 128 threads; 8 CCDs × 8 cores; 32 MiB L3 per CCD = 256 MiB L3) |
| **Memory** | ~503 GiB usable RAM (host inspection) |
| **OS / Kernel** | Ubuntu 24.04 LTS (`g++` toolchain banner), Linux `6.8.0-151-generic` `x86_64` |
| **C/C++ Compiler** | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` (`-O3 -DNDEBUG -march=native` for fountain/streaming competitors; per-ISA leaf flags with baseline wrappers for fixed-rate `cheetah`/`leopard` per `bench/competitors/fixed/CMakeLists.txt`; Serval multi-ISA per-TU dispatch) |
| **Rust Compiler** | `rustc 1.93.0 (254b59607 2026-01-19)` with `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"` (enables `raptorq` v2.0.2 AVX-512 + GFNI `octets_gfni.rs`) |
| **Max Host x86 ISA** | `AVX-512F/BW/VL/VBMI` + `GFNI` (`Avx512Gfni`) |
| **Sweep Timestamp** | `2026-12-15` (`results/serval_v2_benchmarks.csv`, `results/competitors/wirehair_fresh.csv`, `results/competitors/siamese_progressive_fresh.csv`) + `2026-12-13T14:10:20Z` (idle host, Release build, hooks OFF; Serval v1 canonical and Mode 1/2 competitor CSVs; `fixed_rate_mds.csv` and `wave_d_r2_highlights.{json,csv}` carried forward unchanged from `2026-12-12`) |

### 1.2 Competitor Commit Provenance & Capability Limits

| Library | Role | Git Commit | Built ISA / Backend | Architectural Limits Observed |
|---|---|---:|---|---|
| **Serval** (`cheetah-rateless`) | Mode 1, Mode 2 & v2 | `f357118` *(v2 `0x11D`: `70152fc`)* | 6 x86-64 SIMD ISAs (`AVX-512+GFNI` → `SSSE3`, `VGF2P8AFFINEQB` planar GFNI + Pascal involution `0xFFAACC88F0A0C080`) + portable C++ `scalar` (plus cross-compiled ARM64 NEON `0x1D` `PMULL.P8` audited for `ARMv8.0-A`, `neoverse-v2` GB300, and `apple-m3`); **`219` C99 ABI exports** (`200` v1 + `19` v2; **`102`** in `-DSERVAL_STREAM_ONLY=ON`) | Default `GF(2^8)` base polynomial `0x11D` (keeping `GF(2^64)` `0x1B` in `BLOCK_PC`/`P32`); Mode 1 v1: `K ≤ 16,777,215`, `2^32 − next_pow2(K)` repairs + unsplit aligned-grid `h=1/2` fastpaths; Mode 2 v1: `16 ≤ W ≤ 16,384`; v2 `BLOCK_PC`/`P32` (`1.09×–1.11×` RAM), `R4`/`M2-DEC` (`W ≤ 16,384`), `T32`/`T64` (`W = 64, S = 64 B`) |
| [`catid/wirehair`](https://github.com/catid/wirehair) | Mode 1 Fountain | `c9f3d49` | `-O3 -march=native` (`AVX-512+GFNI` XOR/GF256) | `K ≤ 64,000`; probabilistic exact-`K` overhead; both V1 (`reuse`) & V2 (`borrowed`) tested |
| [`cberner/raptorq`](https://github.com/cberner/raptorq) | Mode 1 RFC 6330 | `3bec775` | Rust 1.93 `target-cpu=native` (`AVX-512+GFNI`) | `K ≤ 56,403`; 16-bit symbol size `T ≤ 65,528 B` **for `Al = 8`** (RFC 6330 §4.2); 24-bit ESI (`< 16,777,216`) |
| [`catid/fecal`](https://github.com/catid/fecal) | Mode 1 Block GF(256) | `8327cce` | `-O3 -march=native` (`AVX2` GF256) | Dense `O(E^3)` Gaussian elimination; harness safety skip at `E ≥ ~60,000` (32-bit matrix bound) |
| [`catid/siamese`](https://github.com/catid/siamese) | Mode 2 Streaming | `e19e75d` | `-O3 -march=native` (`AVX2` GF256) | `W ≤ 16,000`; max simultaneous recovery count `E ≤ 255` (`kMaximumLossRecoveryCount`) |
| [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) | Mode 2 Streaming | `14b506a` | `-O3 -march=native` (`AVX2` GF256) | Hard cap `W ≤ 192` (`CCAT_MAX_WINDOW_PACKETS = 192`) |
| [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec) | Mode 2 RFC 8681 | `5d86635` | `-O3 -march=native` (scalar C reference) | `O(W^3)` Gaussian elimination; decode skipped (`encode-only`, `verified = 0`) at `W = 16,384`, `W = 4,096` bursts, and `64 KiB W ≥ 1,024` |
| [`catid/cheetah`](https://github.com/catid/cheetah) | Fixed-Rate MDS | `38dd215` *(fixed CSV at `d17904d`)* | Per-ISA (`auto_avx512_gfni`, `avx2_gfni`, `avx2`) | Fixed `(K, R)` known at encode time; `K + R ≤ 2^24` |
| [`catid/leopard`](https://github.com/catid/leopard) | Fixed-Rate MDS | `1f9ef77` | Per-ISA (`leo2_gfni`, `leo2_avx512`, `leo2_auto`) | Fixed `(K, R)` with `K + R ≤ 65,536` (`unsupported_KR` at `K ≥ 50K, R = K`) |
| **Intel `libisal`** | Fixed-Rate MDS | `not_installed` | `SERVAL_HAS_ISAL = 0` | Not installed on host (`libisal-dev` absent); cleanly skipped & logged in CSV |

### 1.3 Strict Fair-Benchmarking Rules (No Strawmans)

- **Native ISA Parity:** Fountain and streaming competitors are compiled in `Release` mode with `-O3 -DNDEBUG -march=native` (and `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"` for Rust `raptorq`); fixed-rate `cheetah` and `leopard` use baseline C++ harness wrappers with their own per-ISA SIMD leaf compilation flags (`bench/competitors/fixed/CMakeLists.txt`) so multi-ISA dispatch tests remain strictly isolated.
- **Identical Hot-Loop Conditions:** One-time lookup tables and reusable plans/contexts (`wirehair_init()`, `fecal_init()`, `siamese_init()`, `leo2_context_create()` / `leo2_codec_create()` / `leo2_decode_plan_create()`, `raptorq` `SourceBlockEncodingPlan::generate(K)`, `cheetah` plans) are pre-initialized outside steady-state timed loops, and reusable contexts/workspaces are reused wherever the API allows. Setup / plan-generation latency is measured and reported separately.
- **Uniform `--full` Coverage & Explicit Workload Disclosures:** Payloads and loss traces use 64-byte-aligned deterministic seeded PRNGs (`bench/competitors/common_traces.hpp`), and threads pin to distinct physical cores (`sched_setaffinity` on CPUs `0..63`, avoiding SMT sibling contention; note that `232` of `1,056` archived 64T diode rows in `results/serval_diode.csv` used `cpus=0-55,57-63,120`, where CPU `120` is CPU `56`'s SMT sibling — still `64` distinct physical cores with zero sibling contention). All 6 x86-64 SIMD ISAs ran uniform `--full` across every multi-ISA suite (`mode1` at `1/8/32/64T compact`, `mode2` at `1/8/32/64T compact` + `8T/32T ccd_spread`, `ttfr` and `horizon` at `1T`, and `diode` at `1/64T compact`), while `streaming_file`, `mc`, and paired Mode 2 `ptr_only` ran on `avx512_gfni` — eliminating earlier `--quick` `AVX-128` Mode 2, 8-batch `AVX2`/`SSSE3` 64T diode, `204`-vs-`205` burst erasure (`e_0 = 205` matched across all codecs), and unmatched Mode 2 progressive recovery discrepancies. Remaining workload differences are disclosed inline:
  1. `SWiF-Codec` uses bounded shorter traces on **uniform-loss** runs (`512 / 1,536 / 4,608` sources at `1,408 B`; `256` at `64 KiB, W = 128`) and encode-only `skipped_slow` probes (at `W = 16,384`, `W = 4,096` bursts, and `64 KiB W ≥ 1,024` across both 10% and 25% repair) to keep runtime tractable, whereas all of its verified burst runs (`160 / 304` sources at `W = 128` [`1,408 B` & `64 KiB`] and `1,280 / 2,112 / 2,160` sources at `W = 1,024` [`1,408 B`]) match Serval's exact burst trace lengths (§5.1).
  2. Mode 2 default timed callbacks stage recovered packets into caller-owned buffers (`output_copy_mode = copy_staged`) to match `Siamese` and `CauchyCaterpillar` copy semantics; zero-copy `ptr_only` reference rows are archived alongside on `AVX-512+GFNI` (§5.1, §7.2). Multi-stream Mode 2 records both `compact` (contiguous CPUs `0..T-1`) and `ccd_spread` (round-robin across CCDs at `8T` and `32T`) placements (§7.2).
  3. Fixed-rate `R = 0.1K / K` rows erase exact `R` originals whereas paired rateless traces erase stochastic `5% / 50%` subsets (§6.1).
  4. **Mode 2 `verify_wire_consistency` Default:** In Wave C-4.5 / Wave D, `StreamConfig::verify_wire_consistency` defaults to `false` (trusting authenticated transports, skipping redundant payload re-verification for known/duplicate/overdetermined packets while retaining fail-closed structural and bounds checks, matching Siamese's and CauchyCaterpillar's trust model with opt-in `true` verification).
- **Consistent Throughput Units (`SI GB/s = 10^9 B/s`):**
  - *Mode 1 & Fixed-Rate Block Goodput:* `K × S / elapsed_s` (effective recovered/protected source payload bytes per second).
  - *Mode 2 Trace Goodput:* total source payload bytes transmitted across the timed window trace divided by elapsed encode or decode time.
  - *Pure Repair-Emission & Diode-Sender Goodput:* emitted repair payload bytes divided by full-run wall time (`epoch_payload_gbps == sustained_gbps == steady_gbps` in `serval_diode.csv`, covering `256` batches / `65,536` packets including `1` rebase in Tier 3, and `255/255/252/240/192` batches / `0` rebases in Tier 2 for `K = 128..16,384`, eliminating cache-served median and worker-0 extrapolation artifacts; per-batch `batch_p50 / p95 / p99 / p999 / max` latencies are recorded separately).
  - *Single-Stream Multi-Core vs. Multi-Stream:* `single_stream` parallelizes **one** large block across `T` physical cores; `multi_stream` runs `T` independent codec streams concurrently across `T` physical cores and reports aggregate throughput.
- **RaptorQ `64 KiB` Exception:** RFC 6330 §4.2 specifies a 16-bit symbol size field `T` required to be a multiple of alignment `Al`; **for this benchmark's chosen `Al = 8`**, the maximum representable `T` is **`65,528 B`** (`8 B` shy of `65,536 B`). All `S = 64 KiB` RaptorQ rows run at `T = 65,528 B` and compute exact `K × 65,528 / elapsed_s` goodput; Serval and all other codecs run exact `65,536 B`.
- **Mandatory Verification Gate:** Every timed decode configuration verifies reconstructed source bytes bit-for-bit via `memcmp` on pre-poisoned output buffers (`verified = 1`; Mode 2 `copy_staged` verifies calibration + post-timer `memcmp` on every timed run, while zero-copy `ptr_only` reference runs verify during calibration/warmup rather than timed copy-out; Diode sender runs sampled calibration + post-timer first/mid/last batch decode per timed epoch; `bench_wirehair.cpp` verifies inside every timed repetition loop). For setup-only rows, `verified = 1` indicates Serval bulk setup verified a reference repair packet against expected bytes, Wirehair warm setup / RaptorQ `with_plan` verified encoder creation/reuse status, and RaptorQ `plan_gen` verified plan generation. `SWiF-Codec` `skipped_slow` rows record encode-only probes (`verified = 0`).

### 1.4 Reproducibility Commands

```bash
# 1. Build Serval in Release mode with test hooks compiled out (GCC 13.3):
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=OFF -DCHEETAH_RATELESS_BUILD_TESTS=OFF \
      -DCHEETAH_RATELESS_BUILD_BENCHMARKS=ON
cmake --build build-verify -j --target bench_rateless

# 2a. Multi-ISA sweeps across all 6 x86-64 SIMD ISAs (matching locked results/*.csv):
#     mode1 (1/8/32/64T compact), mode2 (1/8/32/64T compact + 8T/32T ccd_spread),
#     ttfr & horizon (1T), and diode (1/64T compact):
./build-verify/bench_rateless --full --isa all_simd --threads 1,8,32,64 \
      --placement both --suite mode1,ttfr,horizon,mode2 \
      --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa all_simd --threads 1,64 \
      --placement compact --suite diode --csv-dir results

# 2b. AVX-512+GFNI streaming_file, 10,000-trial Monte Carlo, and paired Mode 2 ptr_only rows:
./build-verify/bench_rateless --full --isa avx512_gfni --threads 1,8,32,64 \
      --placement both --suite mc,streaming_file \
      --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa avx512_gfni --threads 1,8,32,64 \
      --placement both --m2-copy-mode ptr_only --suite mode2 --append-csv \
      --csv-dir results --competitor-csv-dir results/competitors

# 2c. Portable C++ scalar verification sweep (write to a separate temp CSV dir;
#     results/serval_scalar_portability.csv, results/wave_d_r2_highlights.{json,csv}, and
#     results/next_wave_highlights.{json,csv} are archived directly under results/ from
#     dedicated Phase-IV Release hooks-OFF drivers):
./build-verify/bench_rateless --quick --isa scalar --threads 1 \
      --suite mode1,mode2 --csv-dir /tmp/serval_scalar_out

# 2d. Serval v2 compact-RAM fountain (pc, p32, s5) & low-latency streaming (m2, r4, t32, t64):
cmake -S . -B build-v2 -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=OFF -DCHEETAH_RATELESS_BUILD_TESTS=OFF \
      -DCHEETAH_RATELESS_BUILD_BENCHMARKS=ON -DSERVAL_ENABLE_EXPERIMENTAL_V2=ON
cmake --build build-v2 -j --target bench_serval_v2
./build-v2/bench_serval_v2 --suite all --isa avx512_gfni
./build-v2/bench_serval_v2 --suite t64 --isa avx512_gfni
./build-v2/bench_serval_v2 --suite s5  --isa avx512_gfni

# 3. Fetch, build, verify, and run all 8 external competitors (isolated in build-competitors/):
./bench/competitors/scripts/run_all.sh

# Or pin all 8 exact §1.2 commits (6 fetched deps + local cheetah/leopard) and run benchmarks:
./bench/competitors/scripts/fetch_deps.sh
for pair in wirehair:c9f3d49 raptorq:3bec775 fecal:8327cce \
            siamese:e19e75d CauchyCaterpillar:14b506a swif-codec:5d86635; do
  repo="${pair%%:*}"; sha="${pair##*:}"
  git -C "build-competitors/deps/${repo}" fetch --depth 1 origin "${sha}" 2>/dev/null \
    || git -C "build-competitors/deps/${repo}" fetch --unshallow
  git -C "build-competitors/deps/${repo}" checkout "${sha}"
done
# Ensure your cheetah and leopard checkouts match d17904d and 1f9ef77, then configure, build & run:
cmake -S bench/competitors -B build-competitors -DCMAKE_BUILD_TYPE=Release \
      -DCHEETAH_SOURCE_DIR=/path/to/cheetah -DLEOPARD_SOURCE_DIR=/path/to/leopard
cmake --build build-competitors -j
./bench/competitors/scripts/run_all.sh --skip-build

# 4. Regenerate all 8 publication PNG charts in docs/charts/ directly from measured CSVs:
python3 -B -O -W error::UserWarning bench/scripts/plot_benchmarks.py
```

---

## 2. Headline: Optical-Diode Steady-State (`symbol_id > 2^16` & `4B`)

In unidirectional optical diodes, satellite carousels, and multicast object broadcast, a sender encodes one source block and continuously streams unique repair symbols — up to `max_repair_count(K) = 2^32 − next_pow2(K)` distinct repairs (e.g., `4,294,966,272` at `K = 1,024`, ~13 hours at 1 Gbit/s or ~6.0 min at 16.68 GB/s with `1,408 B` packets), pushing coordinates across `[T, 2^32)` past `65,536` (`2^16`), `1,000,000`, and `16,777,215` (RaptorQ's 24-bit ESI ceiling) with wire IDs `[K, 2^32 − (T − K))` before returning `Status::CapacityExceeded`. Late-joining receivers tune in at arbitrary coordinates — including across Tier boundaries (`255→256`, `65,535→65,536`) or straddling 65,536-symbol Tier-3 epoch boundaries (such as `0xFFFF0000` and `0xEE6B0000 = 3,999,989,760`, just below `4,000,000,000`) — and recover the exact source block from any `K` distinct packets with zero extra overhead. *(Wire-framing note: for unaligned/odd payload sizes `S`, Mode 1 Tier 2/3 repair payloads occupy `align_up(S, 4)` bytes — adding 1–3 bytes of padding — whereas source packets and Tier 1 repairs use exact `S` bytes; both benchmark payload sizes `1,408 B` and `64 KiB` are 4-byte aligned.)*

![Serval Optical-Diode Steady-State Across All 6 CPU ISAs](docs/charts/diode_isa_throughput.png)

![Throughput Across Packet-ID Horizons up to 4 Billion](docs/charts/horizon_isa_independence.png)

### 2.1 Optical-Diode Sender Complete-Epoch Throughput & Batch Latency Distribution (1 Core, `id = 4B + 333`)

Every sender throughput rate in [`results/serval_diode.csv`](results/serval_diode.csv) reports the **full-run sustained payload rate** (`epoch_payload_gbps == sustained_gbps == steady_gbps`): Tier 3 scenarios (`id_1m`, `id_4b_333`) run a complete `256`-batch epoch (`65,536` packets, including `1` once-per-65,536-symbol epoch rebase), whereas Tier 2 (`tier2_lt65k`) sweeps the Tier-2 coordinate range (`255 / 255 / 252 / 240 / 192` batches for `K = 128 / 256 / 1,024 / 4,096 / 16,384` with `0` rebases). Reporting the full-epoch rate rather than intra-epoch cache-served medians gives an honest capacity-planning ceiling, while per-batch latency distributions (`batch_p50 / batch_p99 / batch_max`) expose the periodic epoch-rebase spike explicitly (and Wave-D `F3-Alt` `incremental_epoch_rebase` in [§7.4](#74-wave-d--round-2-r2-2a-enc-surgical-feature-benchmarks) cuts that `batch_max` cliff by **33.1×–165.7×**; note `rebase_us == cold_first_batch_us` measures the cold first 256-packet batch including initial rebase). At `K = 1,024`, full-run throughput scales cleanly from `14.06 GB/s` at coordinate `1,024` (Tier 2, `252` batches, `0` rebases) to `16.69 → 16.68 GB/s` at `1M` and `4,000,000,333` (`256` batches, `1` rebase, `AVX-512+GFNI`). At `K = 128`, starts `256 / 1M / 4B+333` measure `19.63 / 17.37 / 22.85 GB/s`:

**Horizon Sweep at `K = 1,024`, `S = 1,408 B`, 1 Core (Full-Run Sustained Sender GB/s; `tier2_lt65k` runs `252` batches / `0` rebases, Tier 3 runs `256` batches / `1` rebase):**

| Starting Coordinate | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|
| `tier2_lt65k` (`coord = 1,024`) | **14.06** | 11.48 | 11.50 | 7.52 | 3.87 | 3.42 |
| `id_1m` (`coord = 1,000,000`) | **16.69** | 12.81 | 11.90 | 7.65 | 3.97 | 3.56 |
| `id_4b_333` (`coord = 4,000,000,333`) | **16.68** | 12.80 | 11.90 | 7.64 | 3.97 | 3.56 |

**Diode Sender `id_4b_333` Across `K = 128..16,384` (1 Core, Complete-Epoch `epoch_payload_gbps` & 256-Packet Batch Latency):**

| `K` | `AVX-512+GFNI` (`1,408 B`) | `AVX-512` (`1,408 B`) | `AVX2+GFNI` (`1,408 B`) | `AVX2` (`1,408 B`) | `AVX-128` (`1,408 B`) | `SSSE3` (`1,408 B`) | `AVX-512+GFNI` Setup / Cold 1st Batch (`rebase_us`) | `AVX-512+GFNI` Batch `p50 / p99 / max` | `AVX-512+GFNI` (`64 KiB`) | `AVX2` (`64 KiB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | **22.85** | 17.73 | 15.29 | 10.72 | 5.24 | 4.67 | `5.8 / 34.2 us` | `15.8 / 18.7 / 27.0 us` | **18.41** | 9.90 |
| 256 | **20.12** | 15.68 | 15.28 | 9.78 | 4.56 | 4.06 | `12.5 / 60.8 us` | `18.1 / 20.6 / 41.5 us` | **10.76** | 5.85 |
| 1,024 | **16.68** | 12.80 | 11.90 | 7.64 | 3.97 | 3.56 | `76.8 / 173.4 us` | `15.4 / 39.1 / 159.4 us` | **6.43** | 4.59 |
| 4,096 | **12.75** | 10.68 | 9.17 | 6.10 | 3.35 | 3.00 | `419.5 / 801.0 us` | `5.8 / 135.8 / 826.1 us` | **5.13** | 3.77 |
| 16,384 | **5.86** | 5.27 | 4.41 | 3.37 | 2.31 | 2.11 | `5,590 / 5,131 us` | `5.0 / 1,270 / 5,294 us` | **4.12** | 2.61 |

### 2.2 Optical-Diode Receiver Corner-Case Matrix (1 Core, `S = 1,408 B`, `AVX-512+GFNI`)

All 13 verified boundary and late-join scenarios from [`results/serval_diode.csv`](results/serval_diode.csv) — including **non-power-of-two `K = 1,000`**, Tier 1→2 (`255/256`), Tier 2→3 (`65,535/65,536`), intra-epoch late-join (`0% / 5% / 50%` drop & mixed source+repair), mid-epoch (`+32K`), 2-epoch boundary straddles (`0xFFFF0000`), and 1-packet clipped 2-epoch straddles (`clip1_two_ep_4b`):

| Receiver Scenario | Description | `K = 128` | `K = 256` | `K = 1,000` (non-pow2) | `K = 1,024` | `K = 4,096` | `K = 16,384` |
|---|---|---:|---:|---:|---:|---:|---:|
| `t1_t2_255_256` | Straddles Tier 1/2 (`255→256`) | **6.13** | — | — | — | — | — |
| `t2_t3_65536` | Straddles Tier 2/3 (`65,535→65,536`) | **5.31** | **5.11** | **4.07** | **4.14** | **2.59** | **1.90** |
| `intra_ep_1m_lj0` | Late-join @ `1M`, contiguous (`0%` drop) | **9.67** | **9.14** | **6.07** | **7.48** | **6.33** | **3.08** |
| `intra_ep_1m_lj5` | Late-join @ `1M`, `5%` random drop | **6.15** | **5.92** | **4.69** | **4.91** | **3.17** | **2.13** |
| `intra_ep_1m_lj50` | Late-join @ `1M`, `50%` random drop | **5.64** | **5.24** | **4.14** | **3.89** | **2.73** | **1.86** |
| `intra_ep_1m_mix50` | 50% sources + 50% repairs @ `1M` | **4.55** | **5.15** | **4.20** | **4.18** | **2.67** | **1.49** |
| `intra_ep_4b_lj0` | Late-join @ `4B`, contiguous (`0%` drop) | **10.08** | **9.65** | **6.13** | **7.80** | **4.27** | **2.47** |
| `intra_ep_4b_lj5` | Late-join @ `4B`, `5%` random drop | **5.82** | **5.70** | **4.73** | **4.93** | **3.28** | **2.09** |
| `intra_ep_4b_lj50` | Late-join @ `4B`, `50%` random drop | **4.93** | **5.17** | **4.14** | **4.32** | **2.53** | **1.78** |
| `intra_ep_4b_mix50` | 50% sources + 50% repairs @ `4B` | **4.36** | **5.20** | **4.20** | **4.21** | **2.29** | **1.61** |
| `mid_ep_32k_4b` | Mid-epoch (`+32K` offset) @ `4B` | **4.84** | **4.63** | **3.93** | **3.53** | **2.70** | **1.86** |
| `two_ep_ffff0000` | Bernoulli 50% straddle across `0xFFFF0000` (`501/523` at `K = 1K`) | **4.56** | **3.82** | **3.66** | **3.19** | **2.33** | **1.61** |
| `clip1_two_ep_4b` | `1` packet before `0xFFFF0000`, `K−1` after @ `4B` | **4.00** | **4.40** | **3.61** | **3.44** | **3.01** | **1.69** |

**Multi-ISA Diode Receiver Throughput (`K = 1,024`, `S = 1,408 B`, 1 Core, GB/s):**

| Receiver Scenario | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|
| `t2_t3_65536` | **4.14** | 3.06 | 3.24 | 1.97 | 1.16 | 1.03 |
| `intra_ep_4b_lj50` | **4.32** | 2.87 | 2.97 | 1.79 | 1.04 | 0.92 |
| `mid_ep_32k_4b` | **3.53** | 2.41 | 2.51 | 1.52 | 0.88 | 0.77 |
| `two_ep_ffff0000` | **3.19** | 2.26 | 2.35 | 1.51 | 0.91 | 0.80 |
| `clip1_two_ep_4b` | **3.44** | 2.40 | 2.46 | 1.53 | 0.91 | 0.79 |

### 2.3 64-Core Threadripper Optical-Diode Aggregate Throughput (`multi_stream`, `id ≈ 4B`, All 6 ISAs Full-Epoch)

All 6 x86-64 ISAs ran uniform `--full` 64-core sweeps (`256` batches / `65,536` packets per worker = `16,384` aggregate batches per timed epoch, `cpus=0-63`, with `232` of `1,056` archived 64T rows using `cpus=0-55,57-63,120` where CPU `120` is CPU `56`'s SMT sibling — still `64` distinct physical cores), reporting honest all-worker complete-epoch sustained throughput (`epoch_payload_gbps`):

| `K` | Sender `4B` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Sender `4B` (`1,408 B`) `AVX2 / AVX-128 / SSSE3` | Receiver `4B LJ50` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Receiver `2-Ep 0xFFFF0000` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Sender `4B` (`64 KiB`, `512+GFNI`) | Receiver `LJ50 / 2-Ep` (`64 KiB`, `512+GFNI`) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **756.61** / 728.26 / 695.95 | 506.75 / 223.31 / 195.79 | **163.41** / 139.84 / 157.51 | **166.79** / 132.18 / 137.44 | **27.23** | **43.05 / 43.95** |
| 256 | 680.14 / **702.24** / 543.05 | 450.56 / 197.49 / 204.43 | **203.93** / 151.88 / 161.28 | **162.52** / 118.14 / 127.02 | **26.89** | **35.30 / 34.59** |
| 1,024 | 446.61 / **456.28** / 397.56 | 304.18 / 192.98 / 164.35 | **60.11** / 54.78 / 55.29 | **56.14** / 45.95 / 49.75 | **19.47** | **24.16 / 23.16** |
| 4,096 | 31.78 / 32.30 / **32.60** | 31.71 / 28.94 / 26.20 | **6.84** / 6.70 / 6.37 | **6.87** / 6.73 / 6.12 | **14.40** | **8.68 / 8.83** |
| 16,384 | 16.75 / 16.54 / **16.80** | 16.71 / 15.46 / 14.94 | **4.24** / 4.22 / 3.85 | **4.21** / **4.21** / 3.57 | **11.51*** | **4.93 / 4.97*** |

*At `K = 16,384, S = 64 KiB` (1 GiB/block), the 64T diode benchmark shares a read-only input buffer (`shared_src`) across worker streams (`sustained = 11.51 GB/s`).*

At `K = 1,024` (`S = 1,408 B`, 64T), complete-epoch aggregate diode sender throughput spans **`164.35–456.28 GB/s`** across **all 6 x86-64 ISAs**: **446.61 GB/s** (`AVX-512+GFNI`), **456.28 GB/s** (`AVX-512`), **397.56 GB/s** (`AVX2+GFNI`), **304.18 GB/s** (`AVX2`), **192.98 GB/s** (`AVX-128`), and **164.35 GB/s** (`SSSE3`), with peak small-block aggregate rates reaching **756.61 GB/s** at `K = 128` (`AVX-512+GFNI`) and **702.24 GB/s** at `K = 256` (`AVX-512`; `AVX-512+GFNI` `680.14 GB/s`). On the receiver side (`K = 1,024, 1,408 B`, 64T), `LJ50` reaches **60.11 / 54.78 / 55.29 / 38.40 / 36.23 / 34.55 GB/s** (`203.93 GB/s` at `K = 256`, `AVX-512+GFNI`) and `2-Ep 0xFFFF0000` reaches **56.14 / 45.95 / 49.75 / 41.02 / 32.34 / 30.71 GB/s** across the 6 ISAs. At `K = 4,096..16,384`, 64 concurrent streams exceed total L3 capacity (256 MiB) and converge across ISAs at host memory-bandwidth limits (`26.20–32.60 GB/s` at `K = 4,096`, `14.94–16.80 GB/s` at `K = 16,384`).

### 2.4 Sequential `emit_repair_batch` vs. Single-Packet `emit_repair` & Random-ID Emission Guidance

> **Critical API Usage Guidance:** Under the default `FountainCachePolicy::Full` policy, Serval's Mode 1 encoder automatically promotes sequential single-packet **`emit_repair(0, 1, 2, ...)`** into its persistent `dfs_dual_` right-sibling DFS leaf cache (`min(256, T)` rows per leaf: `256` rows for `K ≥ 256`, `64` rows for `K = 64`) across Tier 2 and Tier 3 (`T ≥ 32`, `single_emit_cache_rows > 0`; under `FountainCachePolicy::NoDfs`, epoch 0 borrows `epoch_dual_` for `512 ≤ T ≤ 32,768`), matching advancing **`emit_repair_batch(256)`** across **every `K`, `S`, and horizon** — including `K = 16,384, S = 64 KiB, 1B` (**`8.425 us/sym` / `7.78 GB/s`** `seq_single` vs. **`8.373 us/sym` / `7.83 GB/s`** `seq_batch`, **`99.4%` parity**; Tier 2 `9.09` vs. `8.77 GB/s`, **`103.6%`**). In [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv) (1 core `AVX-512+GFNI`, zero cross-window same-leaf hits; all 26/26 rows `verified = 1`), sequential single-packet `emit_repair()` achieves **`94.9%–111.7%` parity** with advancing `emit_repair_batch(256)` across all Tier 2/3 `1,408 B` rows — **`13.46–16.48 GB/s`** (`0.085–0.105 us/sym`) at `K = 1,024`, **`10.15–10.91 GB/s`** (`0.129–0.139 us/sym`) at `K = 4,096`, and **`11.68–11.88 GB/s`** (`0.118–0.121 us/sym`) at `K = 16,384` — and **`96.9%–116.1%` parity** across all Tier 2/3 `64 KiB` rows (`6.26–9.09 GB/s` at `K = 1,024..16,384`, `14.61–14.87 GB/s` at `K = 64`).
>
> Conversely, **isolated scattered random-ID `emit_repair()`** calls (`rand_single_*`, executed on a cleanly reset encoder with `dfs_valid_ == false` so both `cache_plane_` and `dfs_dual_` miss on every call) pay a full per-call subcoset evaluation: **`16.34–17.49 us/sym`** (`0.081–0.086 GB/s`) at `K = 1,024`, **`57.16–87.28 us/sym`** (`0.016–0.025 GB/s`) at `K = 4,096`, and **`202.1–386.3 us/sym`** (`0.0036–0.0070 GB/s`) at `K = 16,384` for `S = 1,408 B` (`2.46–37.68 ms/sym` for `S = 64 KiB`). For workloads that require frequent isolated random-ID queries, opt-in **`FountainRandomRepairIndex` (`F2-A`, §7.4)** in **`Fast` mode** accelerates single-core random lookups over its canonical cold/warm baseline by **`5.2×–46.8×` cold** (`49.0 / 112.2 / 259.5 us` at `K = 4K / 16K / 64K`) and **`4.4×–49.8×` warm** (`35.7 / 80.2 / 222.2 us`).
> - **Optical diodes / multicast carousels / bulk transfer:** Generate monotonically increasing `repair_id` values (`0, 1, 2, ...`) using **either `emit_repair_batch` (`count >= 16`, ideally `256`) or sequential `emit_repair()`** — prefer **`emit_repair_batch`** for multi-threaded single-block emission or peak Tier-1 (`K ≤ 128`: `25.42` vs. `13.14 GB/s` at `K = 64, 1,408 B`; `20.12` vs. `12.20 GB/s` at `64 KiB`) throughput, and enable `FountainConfig::incremental_epoch_rebase = true` (`F3-Alt`, §7.4) when strict worst-batch pacing across epoch boundaries matters.
> - **Selective-NACK retransmission of arbitrary non-contiguous ID lists:** Use **`emit_repair_set`** so the encoder groups targets into shared `w^1` micro-cosets and automatically switches to transposed sparse evaluation when targets are scattered.
> - **Why `repair_gen` 16-leaf windows differ from `diode` full-run rates:** In [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv), each timed sample sums **`16` consecutive fresh leaves** (`4,096` packets at `1,408 B`: `13.84 / 10.61 / 11.28 GB/s` `seq_batch` Tier 2 at `K = 1,024 / 4,096 / 16,384`) inside one epoch (no epoch rebase). In [`results/serval_diode.csv`](results/serval_diode.csv), `epoch_payload_gbps` measures a full `65,536`-packet epoch (`256` batches) **including `1` epoch rebase** in Tier 3 (`16.68`, `12.75`, and `5.86 GB/s` at `id_4b_333`) and `252 / 240 / 192` batches (`0` rebases) in Tier 2 (`14.06`, `12.51`, and `7.30 GB/s` at `tier2_lt65k`), while `batch_p50 / p99 / max` isolates intra-epoch leaf/cache batch latency from the once-per-epoch rebase (`5.0 us` `p50` vs. `5,294 us` `max` at `K = 16,384`).

---

## 3. File-Over-Time Streaming Delivery & Progressive Mode 2 ("CauchyCaterpillar Mode")

Real protocols rarely hold an entire file in RAM and encode/decode it in a single synchronous call. This section separates **encoder setup & online `ctz` IFFT latency**, **pure per-symbol repair emission ceiling**, **realistic file-recovery loss patterns**, and **progressive Mode 2 per-operation latency (`p50 / p99 / p99.9 us`)** against `Wirehair`, `RaptorQ`, `CauchyCaterpillar`, and `Siamese`.

### 3.1 Mode 1 Encoder Setup Latency & Online `ctz` IFFT Time-to-First-Repair (TTFR, 1 Core)

With Serval's online streaming API (`add_source_packet` + `finalize_source`), incremental `ctz`-butterfly `IFFT_0` work overlaps with packet arrival, cutting **post-last-source Time-to-First-Repair (TTFR)** by **`2.24×–6.37×`** (`1,408 B`) and **`1.56×–2.45×`** (`64 KiB`) compared to bulk time-through-first-repair (`serval_ttfr.csv` & `serval_stream_m1_setup.csv`):

**`S = 1,408 B` (1 Core, `AVX-512+GFNI` vs. `Wirehair` & `RaptorQ`):**

| `K` (File Size) | Serval Bulk Setup `p50` (GB/s) | Serval Online `add_src` `p50 / p99` | Serval Post-Last TTFR `p50` vs. Bulk TTFR (`Speedup`) | Wirehair V1 Reuse `p50` (GB/s) | Wirehair V2 Borrowed `p50` (GB/s) | RaptorQ `with_plan` `p50` (GB/s) | RaptorQ `plan_gen` (one-time) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 (90 KB) | **2.6 us** (34.74) | `0.06 / 0.76 us` | **2.0 us** (post-last TTFR; no bulk-TTFR row; `14.73 GB/s` tot) | 18.9 us (4.78) | 36.3 us (2.48) | 15.6 us (5.78) | 31.3 us |
| 256 (360 KB) | **13.2 us** (27.23) | `0.07 / 1.10 us` | **6.8 us** vs. `16.4 us` (**2.39×**) | — | — | — | — |
| 1,024 (1.44 MB) | **77.3 us** (18.65) | `0.06 / 1.24 us` | **44.7 us** vs. `100.9 us` (**2.26×**) | 325.3 us (4.43) | 535.0 us (2.70) | 313.0 us (4.61) | 662.6 us |
| 4,096 (5.77 MB) | **417.6 us** (13.81) | `0.06 / 1.30 us` | **227.8 us** vs. `511.0 us` (**2.24×**) | 1,743 us (3.31) | 2,161 us (2.67) | 1,391 us (4.15) | 2,830 us |
| 16,384 (23.1 MB) | **5,502 us** (4.19) | `0.07 / 1.35 us` | **989.9 us** vs. `6,303 us` (**6.37×**) | 15,069 us (1.53) | 14,081 us (1.64) | 10,237 us (2.25) | 14,431 us |
| 65,536 (92.3 MB) | **38,624 us** (2.39) | `0.07 / 1.25 us` | **15,626 us** (post-last TTFR; no bulk-TTFR row; `2.57 GB/s` tot) | `unsupported_K` | `unsupported_K` | `unsupported_K` | — |

**`S = 64 KiB` Bulk Files (1 Core & 64-Core Single-File Setup, `AVX-512+GFNI` vs. Competitors):**

| `K` (File Size) | Serval Bulk 1T `p50` (GB/s) | Serval Post-Last TTFR 1T `p50` vs. Bulk TTFR (`Speedup`) | Serval Bulk 64T `p50` (GB/s) | Wirehair V1 Reuse 1T `p50` (GB/s) | Wirehair V2 Borrowed 1T `p50` (GB/s) | RaptorQ `with_plan` 1T* `p50` (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 (4 MiB) | **111 us** (37.78) | **143 us** (post-last TTFR; no bulk-TTFR row) | — | 920 us (4.56) | 1,464 us (2.87) | 1,356 us (3.09) |
| 1,024 (64 MiB) | **8.46 ms** (7.93) | **7.16 ms** vs. `11.15 ms` (**1.56×**) | **1.61 ms** (41.62) | 24.99 ms (2.69) | 33.61 ms (2.00) | 64.93 ms (1.03) |
| 4,096 (256 MiB) | **42.03 ms** (6.39) | **30.12 ms** vs. `52.92 ms` (**1.76×**) | **6.53 ms** (41.11) | 114.72 ms (2.34) | 140.72 ms (1.91) | 305.60 ms (0.88) |
| 16,384 (1 GiB) | **241.82 ms** (4.44) | **132.03 ms** vs. `282.38 ms` (**2.14×**) | **61.09 ms** (17.58) | 526.76 ms (2.04) | 550.75 ms (1.95) | 1,342.2 ms (0.80) |
| 65,536 (4 GiB) | **1,232.2 ms** (3.49) | **651.89 ms** (post-last TTFR; no bulk-TTFR row) | **373.11 ms** (11.51) | `unsupported_K` | `unsupported_K` | `unsupported_K` |

*Methodology note: Column 2 (`serval_stream_m1_setup.csv`) times `encode_block` setup alone, whereas TTFR speedups (`serval_ttfr.csv`, `K = 256..16,384`) include emitting the first repair packet `emit_repair(0)` on both the online post-last path and the bulk path (`bulk_ttfr_p50` shown alongside). RaptorQ `S = 64 KiB` uses `T = 65,528 B` (`Al = 8`). On `AVX2` (1T), Serval online TTFR speedup is `2.66×–3.82×` (`1,408 B`) and `1.95×–3.25×` (`64 KiB`).*

### 3.2 Pure Per-Symbol Repair Emission Ceiling (1 Core, `AVX-512+GFNI`)

Once setup finishes, how fast can each codec emit fresh repair symbols across Tier 1, Tier 2, Tier 3, and the `1B` horizon? Below we compare all three Serval advancing/scattered modes from [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv) (1 core `AVX-512+GFNI`, zero cross-window same-leaf hits; clean-reset `rand_single`) directly against `Wirehair V1/V2` and `RaptorQ` (`results/competitors/competitor_streaming_file.csv`):

| `K` | `S` | Horizon / Tier | Serval Advancing Seq `emit_repair_batch` (`us/sym` / `Mpps` / `GB/s`) | Serval Advancing Seq Single `emit_repair` (1 call/pkt, `us/sym` / `Mpps` / `GB/s`) | Serval Isolated Random `emit_repair` (`us/sym` / `GB/s`) | Wirehair V1 Consecutive* (`us/sym` / `Mpps` / `GB/s`) | Wirehair V2 Consecutive* (`us/sym` / `Mpps` / `GB/s`) | RaptorQ Consecutive* (`us/sym` / `Mpps` / `GB/s`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | Tier 1 (`GF(2^8)`) | **0.055 us** / **18.05** / **25.42** | 0.107 us / 9.33 / 13.14 | 1.22 us / 1.155 | 0.088 us / 11.40 / 16.05 | 0.110 us / 9.14 / 12.86 | 0.152 us / 6.58 / 9.26 |
| 1,024 | 1,408 B | Tier 2 (`GF(2^16)`) | **0.102 us** / **9.83** / **13.84** | 0.105 us / 9.56 / 13.46 | 17.49 us / 0.081 | 0.114 us / 8.79 / 12.37 | 0.132 us / 7.56 / 10.64 | 0.189 us / 5.29 / 7.45 |
| 1,024 | 1,408 B | Tier 3 (`131K`*) | **0.083 us** / **12.06** / **16.99** | 0.085 us / 11.70 / 16.48 | 16.34 us / 0.086 | 0.103 us / 9.75 / 13.72 | 0.127 us / 7.91 / 11.13 | 0.174 us / 5.73 / 8.07 |
| 1,024 | 1,408 B | Horizon `1B` | **0.083 us** / **12.04** / **16.95** | 0.086 us / 11.69 / 16.46 | 16.51 us / 0.085 | 0.109 us / 9.15 / 12.88 | 0.128 us / 7.83 / 11.02 | `unsupported_horizon` |
| 4,096 | 1,408 B | Tier 2 (`GF(2^16)`) | 0.133 us / 7.53 / 10.61 | 0.139 us / 7.21 / 10.15 | 87.28 us / 0.016 | **0.131 us** / **7.61** / **10.72** | 0.141 us / 7.09 / 9.98 | 0.202 us / 4.95 / 6.98 |
| 16,384 | 1,408 B | Tier 2 (`GF(2^16)`) | 0.125 us / 8.01 / 11.28 | **0.119 us** / **8.41** / **11.84** | 386.28 us / 0.0036 | 0.155 us / 6.46 / 9.10 | 0.157 us / 6.36 / 8.95 | 0.231 us / 4.33 / 6.09 |
| 1,024 | 64 KiB | Tier 2 (`GF(2^16)`) | 10.52 us / 0.095 / 6.23 | 10.46 us / 0.096 / 6.26 | 2,458 us / 0.027 | **8.98 us** / **0.111** / **7.30** | 10.28 us / 0.097 / 6.37 | 11.88 us / 0.084 / 5.52 |
| 1,024 | 64 KiB | Horizon `1B` | 10.13 us / 0.099 / 6.47 | 10.01 us / 0.100 / 6.55 | 2,717 us / 0.024 | **7.96 us** / **0.126** / **8.23** | 9.35 us / 0.107 / 7.01 | `unsupported_horizon` |
| 4,096 | 64 KiB | Tier 2 (`GF(2^16)`) | 8.79 us / 0.114 / 7.45 | **8.78 us** / **0.114** / **7.46** | 9,047 us / 0.0072 | 11.65 us / 0.086 / 5.63 | 12.23 us / 0.082 / 5.36 | 14.73 us / 0.068 / 4.45 |

*\*Starting-offset, window-advance & random-ID note: Serval `serval_stream_m1_repair_gen.csv` measures windows of `fresh_count = 4,096` packets (`16` leaves of `256` for `K ≥ 256`; `64` leaves of `64` for `K = 64` Tier 2/3) at `1,408 B`, `fresh_count = 1,024` packets (`4` leaves of `256` for `K ≥ 256`; `16` leaves of `64` for `K = 64` Tier 2/3) at `64 KiB`, and `fresh_count = 192` packets (`3` blocks of `64`) for `K = 64` Tier 1 (`[64..255]`). Recorded `start_coord` is each row's exact initial sequential window start (`64` for Tier 1; `512 / 1,280 / 4,352 / 16,640` for Tier 2 `K = 64 / 1K / 4K / 16K`; `131,328` inside Tier 3 epoch `2`; `1,000,000,000` inside epoch `15,258`), and Tier 2/3 warmups and timed samples advance by `fresh_count` across `[stream_lo, stream_hi)` (wrapping to `stream_lo` inside the same epoch; zero same-leaf hits carried across windows). For `rand_single_*` (`M_rand = 64` at `1,408 B`, `16` at `64 KiB`), the encoder is reset cleanly (`dfs_valid_ == false`) and adjacent draws always land in distinct `T`-blocks. All `26/26` rows pass full-window `memcmp` plus uncached single-packet leaf cross-checks (`verified = 1`). Competitor columns replay fixed starting IDs (`64`, `T`, `131,072`, `1,000,000,000`) on every repetition (`emit_symbol`); `competitor_streaming_file.csv` also archives `25` scattered-ID `emit_symbol_random` rows where Wirehair V1/V2 measure `0.085–0.153 us/sym` (`9.18–16.66 GB/s`) and RaptorQ measures `0.23–0.35 us/sym` (`4.03–6.07 GB/s`) at `1,408 B, K = 1,024..16,384`.*

**Takeaway:** Under the default `Full` cache policy (and on epoch 0 under `NoDfs` for `512 ≤ T ≤ 32,768`), automatic sequential `dfs_dual_` promotion lets Serval's **single-packet `emit_repair()` (1 call/pkt)** match advancing `emit_repair_batch(256)` across all Tier 2 and Tier 3 sizes (`94.9%–111.7%` parity at `1,408 B`, `96.9%–116.1%` at `64 KiB`, including `K = 16,384, 64 KiB, 1B` at **`7.78 GB/s`** `seq_single` vs. `7.83 GB/s` `seq_batch` and Tier 2 **`9.09 GB/s`** vs. `8.77 GB/s`). At **`1,408 B, K = 1,024`**, `seq_single` (`13.46–16.48 GB/s`) beats Wirehair V1/V2 (`10.64–13.72 GB/s`) by **`1.09×–1.49×`** and RaptorQ (`7.45–8.07 GB/s`) by **`1.81×–2.04×`**, while `seq_batch` (`13.84–16.99 GB/s`) beats Wirehair V1/V2 by **`1.12×–1.54×`** and RaptorQ by **`1.86×–2.10×`**, holding `16.46 / 16.95 GB/s` out to `1B`. At **`1,408 B, K = 4,096`**, Wirehair V1 (`10.72 GB/s`) edges out Serval Tier 2 `seq_batch` (`10.61 GB/s`, while Serval Tier 3 reaches `11.26–11.34 GB/s`), and at **`K = 16,384`** Serval leads cleanly (`11.28 / 11.84` vs. Wirehair `9.10 / 8.95` and RaptorQ `6.09 GB/s`). At **`64 KiB`**, Wirehair V1 (`7.30 / 8.23 GB/s`) leads consecutive repair emission at `K = 1,024` (vs. Serval `6.23–6.55 GB/s`), while Serval leads at **`K = 4,096`** (`7.45 / 7.46` vs. Wirehair `5.63 / 5.36 GB/s`, RaptorQ `4.45 GB/s`) and holds `7.29–9.09 GB/s` at `K = 16,384`. For Tier 1 (`K = 64`), use `emit_repair_batch` (`25.42 GB/s` at `1,408 B`, `20.12 GB/s` at `64 KiB`) rather than `seq_single` (`13.14 / 12.20 GB/s`). For **isolated scattered random-ID** emission, Wirehair V1/V2 stay at `0.085–0.153 us/sym` (`emit_symbol_random`) whereas Serval's canonical `emit_repair()` pays `16.3–386 us/sym` (`F2-A` `FountainRandomRepairIndex` in `Fast` mode cuts this to `35.7–112.2 us/sym` at `K = 4K..16K` and `222.2–259.5 us/sym` vs. `11.1–12.2 ms` canonical at `K = 64K`, §7.4); pass NACK lists to `emit_repair_set` whenever batching is possible.

### 3.3 Real-World Loss-Pattern File Recovery (1 Core, `S = 1,408 B` & `64 KiB`)

Effective payload decode goodput (`GB/s`, higher is better) across 6 realistic network loss patterns (`serval_stream_m1_recovery.csv` vs. `competitor_streaming_file.csv`; all erasure counts matched exactly across codecs, including `e_0 = 205` on `Burst 20%` at `K = 1,024`):

| `K`, `S` | Loss Pattern | Serval (`AVX-512+GFNI`) | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ (`cberner`) | Winner |
|---|---|---:|---:|---:|---:|---|
| `1,024`, `1,408 B` | Random `1%` | **15.17 GB/s** (`95.0 us`) | 1.73 (`833.3 us`) | 2.53 (`570.4 us`) | 1.36 (`1,060 us`) | **Serval (6.0×–11.2×)** |
| `1,024`, `1,408 B` | Random `5%` | **10.85 GB/s** (`132.9 us`) | 1.73 (`835.1 us`) | 2.51 (`574.0 us`) | 1.35 (`1,070 us`) | **Serval (4.3×–8.0×)** |
| `1,024`, `1,408 B` | Burst `20%` | **7.09 GB/s** (`203.5 us`) | 1.69 (`853.0 us`) | 2.45 (`588.0 us`) | 1.35 (`1,068 us`) | **Serval (2.9×–5.2×)** |
| `1,024`, `1,408 B` | Random `50%` | **5.19 GB/s** (`277.7 us`) | 1.63 (`885.6 us`) | 2.35 (`613.5 us`) | 1.25 (`1,149 us`) | **Serval (2.2×–4.1×)** |
| `1,024`, `1,408 B` | Random `99%` | 1.39 (`1,036 us`) | 1.57 (`921.0 us`) | **2.06 GB/s** (`698.3 us`) | 1.19 (`1,207 us`) | **Wirehair V2 (1.5×)** |
| `1,024`, `1,408 B` | Late-Join `100% @ 1B` | **5.14 GB/s** (`280.5 us`) | 1.55 (`931.2 us`) | 2.02 (`712.7 us`) | `unsupported_horizon` | **Serval (2.5×–3.3×)** |
| `4,096`, `1,408 B` | Random `1%` | **10.02 GB/s** (`575.6 us`) | 1.49 (`3,861 us`) | 2.20 (`2,625 us`) | 1.16 (`4,969 us`) | **Serval (4.6×–8.6×)** |
| `4,096`, `1,408 B` | Random `5%` | **6.81 GB/s** (`846.9 us`) | 1.44 (`4,015 us`) | 2.29 (`2,519 us`) | 1.16 (`4,973 us`) | **Serval (3.0×–5.9×)** |
| `4,096`, `1,408 B` | Burst `20%` | **5.85 GB/s** (`986.7 us`) | 1.41 (`4,082 us`) | 2.23 (`2,588 us`) | 1.14 (`5,057 us`) | **Serval (2.6×–5.1×)** |
| `4,096`, `1,408 B` | Random `50%` | **3.74 GB/s** (`1,544 us`) | 1.36 (`4,239 us`) | 2.02 (`2,854 us`) | 1.09 (`5,276 us`) | **Serval (1.8×–3.4×)** |
| `4,096`, `1,408 B` | Random `99%` | 0.97 (`5.92 ms`) | 1.32 (`4.37 ms`) | **1.82 GB/s** (`3.17 ms`) | 1.00 (`5.77 ms`) | **Wirehair V2 (1.9×)** |
| `4,096`, `1,408 B` | Late-Join `100% @ 1B` | **3.80 GB/s** (`1,516 us`) | 1.35 (`4,273 us`) | 1.87 (`3,081 us`) | `unsupported_horizon` | **Serval (2.0×–2.8×)** |
| `16,384`, `1,408 B` | Random `1%` | **3.94 GB/s** (`5.86 ms`) | 0.92 (`25.01 ms`) | 1.18 (`19.58 ms`) | 0.67 (`34.50 ms`) | **Serval (3.3×–5.9×)** |
| `16,384`, `1,408 B` | Random `50%` | **2.10 GB/s** (`11.01 ms`) | 0.76 (`30.53 ms`) | 1.14 (`20.31 ms`) | 0.61 (`38.01 ms`) | **Serval (1.8×–3.5×)** |
| `16,384`, `1,408 B` | Random `99%` | 0.58 (`39.92 ms`) | 0.79 (`29.15 ms`) | **1.14 GB/s** (`20.21 ms`) | 0.57 (`40.82 ms`) | **Wirehair V2 (2.0×)** |
| `16,384`, `1,408 B` | Late-Join `100% @ 1B` | **2.20 GB/s** (`10.50 ms`) | 0.80 (`28.98 ms`) | 1.12 (`20.50 ms`) | `unsupported_horizon` | **Serval (2.0×–2.8×)** |
| `1,024`, `64 KiB` | Random `5%` | **6.57 GB/s** (`10.21 ms`) | 1.29 (`52.22 ms`) | 1.23 (`54.51 ms`) | 0.90 (`74.91 ms`) | **Serval (5.1×–7.3×)** |
| `1,024`, `64 KiB` | Random `50%` | **4.07 GB/s** (`16.49 ms`) | 1.19 (`56.37 ms`) | 1.09 (`61.55 ms`) | 0.83 (`80.77 ms`) | **Serval (3.4×–4.9×)** |
| `1,024`, `64 KiB` | Late-Join `100% @ 1B` | **4.77 GB/s** (`14.08 ms`) | 1.13 (`59.64 ms`) | 1.06 (`63.16 ms`) | `unsupported_horizon` | **Serval (4.2×–4.5×)** |
| `4,096`, `64 KiB` | Random `50%` | **3.01 GB/s** (`89.08 ms`) | 1.08 (`247.6 ms`) | 1.12 (`239.3 ms`) | 0.79 (`338.5 ms`) | **Serval (2.7×–3.8×)** |
| `4,096`, `64 KiB` | Late-Join `100% @ 1B` | **3.67 GB/s** (`73.08 ms`) | 0.97 (`276.4 ms`) | 0.99 (`271.4 ms`) | `unsupported_horizon` | **Serval (3.7×–3.8×)** |

**Why Serval Mode 1 v1 shines at `1%–50%` and `late_join_1B`, while Wirehair wins vs. Mode 1 v1 at `99%` scattered random loss (`1,408 B`) — and how Serval v2 `BLOCK_PC` closes that gap:**
Serval's `RegimeA_Direct`/`RegimeA_Residual` scales linearly with actual erasures (`e_0`), and `RegimeB_Dense` solves contiguous late-join blocks at `1B` with a single shifted-`GF(2^16)` FFT block (`5.14 GB/s` at `K = 1,024`). Under **99% uniformly scattered random loss** (`1,024` distinct received packets scattered over `~105,000` packet-ID positions with only ~1% density), Mode 1 v1 (`SERVAL_WIRE_V1`) switches to `RegimeC_Sparse` binary/radix-4 subproduct trees (`O(K log^2 K)` scalar + `GF(2^32)` field work), whereas Wirehair's binary XOR LDPC graph stays roughly loss-rate invariant. Wave D (`F1-A2` radix-4 supernodes and `F1-A1` ragged dyadic top partition) plus Next-Wave `NW-4` (`R2-1A` 2A on-grid squared-adjoint weights, §7.5) lift Mode 1 v1's 1-core `99%` file-recovery throughput to `1.39 / 0.97 / 0.58 GB/s` at `K = 1,024 / 4,096 / 16,384` (narrowing Wirehair V2's lead at `1,408 B` to `1.5×–2.0×`), while at `64 KiB` (archived in the same CSVs) Mode 1 v1 beats **both** Wirehair versions and RaptorQ at `K = 1,024` (**`1.55`** vs. Wirehair V1 `1.13`, V2 `1.07`, RaptorQ `0.80 GB/s`) and `K = 4,096` (**`1.05`** vs. `1.01`, `1.02`, `0.74 GB/s`). Furthermore, for blocks up to `K = 16,384` where compact **`1.09×–1.11×`** total RAM and high `99%`-loss speed take priority over `2^32` diode horizons, opt-in **Serval v2 `BLOCK_PC`** ([§9.1](#91-block-fountain-block_pc--block_p32-vs-fresh-wirehair-v1--v2)) decodes `99%` loss at **`4.01 / 3.68 / 2.63 GB/s`** on 1 core — overtaking fresh Wirehair V2 (`2.06 / 1.66 / 1.18 GB/s`) by **`1.95×–2.23×`** and Wirehair V1 (`1.44 / 1.23 / 0.78 GB/s`) by **`2.78×–3.38×`**. For `V_j`-aligned bursts under 50%–100% Tier-3 loss, Next-Wave `NW-4` Subspace-Fiber Quotient interpolation (§7.5) reaches up to `3.75 / 16.48 GB/s` (1T / 8T) at `K = 4,096, 100%` loss (`5.48 / 20.88 GB/s` at `50%`). Wirehair V2 also hit `+1` extra-packet overhead on `late_join_1m` (`K = 1,024`), whereas Serval needed `0` extra packets across every single test.

### 3.4 Progressive Mode 2 Streaming ("CauchyCaterpillar Mode", 1 Core)

For interactive real-time media, games, and QUIC datagrams, what matters is per-packet `add_source_packet` ingestion latency, per-packet `emit_repair` tail latency (`p50 / p99 / p99.9 us`), and **matched first-recovery latency** on both **single-erasure (`e = 1`)** and **three-burst (`3 × e`)** loss traces (`serval_stream_m2_progressive.csv` vs. `competitor_progressive_m2.csv`, both `output_copy_mode = copy_staged`):

*Protocol notes:*
- *`add_src` and `emit_repair` `p50 / p99 / p99.9 us` are per-call latency distributions; `emit_repair` `Mpps / GB/s` uses the **same 128-repair stationary batch formula** across Serval, `CauchyCaterpillar`, and `Siamese`.*
- *Both recovery columns are **matched head-to-head across all codecs**: `e = 1` times recovery of one isolated lost packet from one covering repair; `3-Burst` times first recovery on the identical three-burst trace (`3×8` at `W = 128`, `3×16` at `W ≥ 256`).*

| Codec | `W` | `S` | `add_src` `p50 / p99 / p99.9` (`GB/s`) | `emit_repair` `p50 / p99 / p99.9` (128-Repair Batch Rate) | Matched `e = 1` Recov `p50` | Matched `3-Burst` Recov `p50` |
|---|---:|---:|---:|---:|---:|---:|
| **Serval** (`AVX-512+GFNI`, 25%) | 128 | 1,408 B | **0.03 / 0.06 / 0.07 us** (`66.39`) | **0.95 / 1.18 / 3.04 us** (batch: `2.71 Mpps / 3.82 GB/s`) | **1.77 us** | 14.09 us *(3×8)* |
| **CauchyCaterpillar** (`AVX2`) | 128 | 1,408 B | 0.06 / 0.08 / 0.24 us (`28.99`) | 2.74 / 2.79 / 3.40 us (batch: `0.38 Mpps / 0.54 GB/s`) | 2.63 us | 22.86 us *(3×8)* |
| **Siamese** (`AVX2`) | 128 | 1,408 B | 0.06 / 0.09 / 0.46 us (`14.01`) | **0.95** / 1.23 / 4.70 us (batch: `1.56 Mpps / 2.20 GB/s`) | 5.77 us | **11.90 us** *(3×8)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 256 | 1,408 B | **0.03 / 0.06 / 0.07 us** (`66.19`) | **1.08** / 1.91 / **4.21 us** (batch: `2.85 Mpps / 4.01 GB/s`) | **3.02 us** | 36.22 us *(3×16)* |
| **CauchyCaterpillar** (`AVX2`) | 256 | 1,408 B | `unsupported_W` (`max 192`) | `unsupported_W` | `unsupported_W` | `unsupported_W` |
| **Siamese** (`AVX2`) | 256 | 1,408 B | 0.06 / 0.09 / 0.46 us (`25.94`) | 1.18 / **1.52** / 7.59 us (batch: `1.18 Mpps / 1.67 GB/s`) | 11.26 us | **30.88 us** *(3×16)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 1,024 | 1,408 B | **0.04 / 0.07 / 0.12 us** (`60.59`) | **1.17 / 3.31 / 3.42 us** (batch: `0.85 Mpps / 1.19 GB/s`) | **15.35 us** | **75.75 us** *(3×16)* |
| **Siamese** (`AVX2`) | 1,024 | 1,408 B | 0.06 / 0.09 / 0.53 us (`26.21`) | 2.87 / 3.53 / 31.52 us (batch: `0.41 Mpps / 0.57 GB/s`) | 49.39 us | 86.72 us *(3×16)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 4,096 | 1,408 B | **0.04 / 0.07 / 0.08 us** (`60.21`) | **2.54 / 7.20 / 9.63 us** (batch: `0.33 Mpps / 0.46 GB/s`) | 329.13 us | **327.69 us** *(3×16)* |
| **Siamese** (`AVX2`) | 4,096 | 1,408 B | 0.16 / 0.37 / 0.71 us (`25.40`) | 11.63 / 13.53 / 159.74 us (batch: `0.09 Mpps / 0.13 GB/s`) | **223.32 us** | 353.38 us *(3×16)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 16,384 | 1,408 B | **0.07 / 0.36 / 0.39 us** (`18.22`) | **7.70 / 16.38 / 17.50 us** (batch: `0.07 Mpps / 0.10 GB/s`) | **2,130.5 us** | **1,796.3 us** *(3×16)* |
| **Siamese** (`AVX2`) | 16,384 | 1,408 B | `unsupported_W` (`max 16,000`) | `unsupported_W` | `unsupported_W` | `unsupported_W` |
| **Serval** (`AVX-512+GFNI`, 25%) | 128 | 64 KiB | **1.65 / 2.54 / 5.88 us** (`39.14`) | 54.49 / 140.51 / **146.53 us** (batch: `0.04 Mpps / 2.74 GB/s`) | **90.98 us** | **791.65 us** *(3×8)* |
| **CauchyCaterpillar** (`AVX2`) | 128 | 64 KiB | 2.44 / 13.37 / 14.45 us (`16.95`) | 104.37 / 117.89 / 178.99 us (batch: `0.009 Mpps / 0.59 GB/s`) | 267.93 us | 1,285.4 us *(3×8)* |
| **Siamese** (`AVX2`) | 128 | 64 KiB | 2.40 / 14.27 / 15.31 us (`4.63`) | **40.81 / 106.58** / 463.55 us (batch: `0.03 Mpps / 2.05 GB/s`) | 617.97 us | 951.32 us *(3×8)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 4,096 | 64 KiB | 3.14 / **3.68 / 5.57 us** (`20.61`) | **173.12 / 932.09 / 947.31 us** (batch: `0.17 GB/s`) | 22,523 us | 34,731 us *(3×16)* |
| **Siamese** (`AVX2`) | 4,096 | 64 KiB | **2.76** / 21.66 / 23.49 us (`5.77`) | 1,075.3 / 6,307.6 / 19,701 us (batch: `0.064 GB/s`) | **21,790 us** | **32,982 us** *(3×16)* |

**Key Takeaway (Like-for-Like Percentiles & Matched Recovery):** Round-2 polynomial-domain pacing + Wave-D `4B.1`/`4B.4` + Next-Wave `NW-1` hot/cold RREF prefix give Serval Mode 2 v1 the lowest `emit_repair` `p50`, `p99`, AND `p99.9` at `W = 128`, `W = 1,024`, and `W = 4,096` (`1,408 B`) — with `emit_repair` `p99.9` **`1.54×–16.59×` tighter** than Siamese across `W = 128..4,096` (`1.54×` at `W = 128`, `1.80×` at `W = 256`, `9.23×` at `W = 1,024`, `16.59×` at `W = 4,096`; at `W = 256` Siamese keeps a tighter `p99`: `1.52` vs. `1.91 us`). On matched **single-packet (`e = 1`)** recovery at `1,408 B`, Serval Mode 2 v1 is **`3.2×–3.7×` faster** than Siamese at `W = 128..1,024` (`1.77 / 3.02 / 15.35 us` vs. `5.77 / 11.26 / 49.39 us`) and `1.49×` faster than `CauchyCaterpillar` at `W = 128` (`1.77` vs. `2.63 us`), and wins **`3-Burst` (`3×16`)** first-recovery at both `W = 1,024` (`75.75` vs. `86.72 us`) and `W = 4,096` (`327.69` vs. `353.38 us`), while Siamese edges out Mode 2 v1 on `3-Burst` at `W = 128..256` (`11.90 / 30.88 us` vs. `14.09 / 36.22 us`) and on `e = 1` at `W = 4,096` (`223.32` vs. `329.13 us`). At `W = 128, 64 KiB`, Mode 2 v1 wins both recovery traces (`90.98` vs. `267.93 / 617.97 us` on `e = 1`; `791.65` vs. `951.32 / 1,285.4 us` on `3-Burst`) and `emit p99.9` (`146.5` vs. `463.5 us`), while Siamese keeps lower `emit p50 / p99` (`40.81 / 106.58` vs. `54.49 / 140.51 us`). Opt-in **Serval v2 `STREAM_R4`** ([§9.2](#92-causal-streaming-m2-dec-r4-vs-fresh-siamese-and-t32--t64-tiny-packet)) pushes `1,408 B` repair emission down to **`390 / 681 / 1,132 / 3,054 ns`** `p50` across `W = 128 / 1,024 / 4,096 / 16,384` (**`2.64×–11.21×` faster** than fresh Siamese `1.03–12.69 us`, with **`37.68×` tighter `p99`** at `W = 4,096` `10%` rate).

---

## 4. Mode 1 Block Fountain vs. Competitors (`Wirehair`, `RaptorQ`, `Fecal`)

![Serval Mode 1 Multi-ISA CPU Throughput Scaling](docs/charts/mode1_isa_scaling.png)

![Mode 1 Block Fountain: Serval vs. Wirehair, RaptorQ & Fecal](docs/charts/mode1_vs_competitors.png)

### 4.1 Full Mode 1 Sweep: `K = 64..262,144`, `S = 1,408 B` & `64 KiB` (1 Core, `Enc / Dec GB/s`)

**`S = 1,408 B` (QUIC / UDP MTU Payload):**

| Loss | `K` | Serval `AVX-512+GFNI` | Serval `AVX2` | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ (`cberner`) | Fecal (`AVX2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **5%** | 64 | **26.16 / 37.96** | 14.19 / 21.89 | 4.16 / 1.78 | 2.70 / 2.38 | 5.71 / 1.81 | 25.85 / 21.84 |
| **5%** | 1,024 | **15.13 / 10.85** | 7.98 / 5.38 | 4.35 / 1.71 | 2.66 / 2.42 | 4.29 / 1.33 | 10.12 / 5.69 |
| **5%** | 4,096 | **11.06 / 6.80** | 5.61 / 2.97 | 3.17 / 1.42 | 2.56 / 2.37 | 3.87 / 1.14 | 3.34 / 1.78 |
| **5%** | 16,384 | **3.61 / 2.79** | 2.33 / 1.61 | 1.50 / 0.85 | 1.66 / 1.26 | 2.20 / 0.66 | 0.68 / 0.38 |
| **5%** | 50,000 | **2.01 / 1.64** | 1.13 / 1.00 | 0.84 / 0.59 | 0.90 / 0.69 | 0.68 / 0.38 | 0.07 / 0.05 |
| **5%** | 65,536 | **2.14 / 1.97** | 1.44 / 1.17 | `unsupported_K` | `unsupported_K` | `unsupported_K` | 0.05 / 0.04 |
| **5%** | 262,144 | **2.51 / 1.22** | 1.29 / 0.83 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 64 | **19.14 / 7.83** | 8.24 / 2.92 | 4.26 / 1.71 | 2.42 / 2.03 | 4.13 / 1.61 | 7.01 / 2.58 |
| **50%** | 1,024 | **9.35 / 5.25** | 4.64 / 2.60 | 3.72 / 1.62 | 2.37 / 2.27 | 3.22 / 1.24 | 1.56 / 0.17 |
| **50%** | 4,096 | **6.25 / 3.71** | 3.05 / 1.96 | 2.78 / 1.32 | 2.44 / 2.20 | 2.77 / 1.07 | 0.36 / 0.03 |
| **50%** | 16,384 | **2.22 / 2.09** | 1.27 / 1.20 | 1.29 / 0.74 | 1.46 / 1.18 | 1.66 / 0.60 | 0.08 / 0.002 |
| **50%** | 50,000 | **1.44 / 1.10** | 0.80 / 0.62 | 0.73 / 0.53 | 0.78 / 0.64 | 0.57 / 0.37 | `skipped_slow` |
| **50%** | 65,536 | **1.56 / 1.25** | 1.00 / 0.67 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 262,144 | **1.62 / 0.84** | 0.87 / 0.51 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 64 | 2.45 / **2.48** | 1.16 / 1.25 | 3.72 / 1.67 | 2.07 / 2.03 | 3.55 / 1.57 | **4.03** / 0.83 |
| **99%** | 1,024 | 0.94 / 1.39 | 0.41 / 0.53 | **3.27** / 1.56 | 2.10 / **2.20** | 2.43 / 1.19 | 0.80 / 0.05 |
| **99%** | 4,096 | 0.68 / 0.93 | 0.29 / 0.35 | **2.49** / 1.32 | 2.15 / **1.91** | 2.04 / 1.02 | 0.18 / 0.008 |
| **99%** | 16,384 | 0.45 / 0.58 | 0.21 / 0.23 | 1.15 / 0.81 | **1.32 / 1.22** | 1.25 / 0.58 | `skipped_slow` |
| **99%** | 50,000 | 0.28 / 0.46 | 0.13 / 0.19 | 0.64 / 0.51 | **0.70 / 0.59** | 0.45 / 0.34 | `skipped_slow` |
| **99%** | 65,536 | **0.35 / 0.42** | 0.17 / 0.18 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 262,144 | **0.21 / 0.29** | 0.10 / 0.15 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |

**`S = 64 KiB` (Bulk Storage / Tensor Chunk; RaptorQ at `65,528 B`):**

| Loss | `K` | Serval `AVX-512+GFNI` | Serval `AVX2` | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ* (`cberner`) | Fecal (`AVX2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **5%** | 64 | 20.42 / **47.51** | 9.86 / 36.19 | 4.48 / 1.83 | 2.88 / 2.47 | 3.00 / 2.60 | **22.99** / 23.94 |
| **5%** | 1,024 | **6.27 / 6.55** | 4.72 / 3.82 | 2.61 / 1.29 | 1.95 / 1.24 | 0.98 / 0.94 | 4.58 / 3.01 |
| **5%** | 4,096 | **5.28 / 4.89** | 3.13 / 2.62 | 2.26 / 1.19 | 1.87 / 1.23 | 0.84 / 0.75 | 1.52 / 1.13 |
| **5%** | 16,384 | **3.61 / 3.44** | 1.53 / 1.85 | 1.90 / 1.10 | 1.91 / 1.29 | 0.78 / 0.77 | 0.37 / 0.26 |
| **5%** | 50,000 | **2.32 / 2.04** | 0.99 / 1.06 | 1.61 / 0.97 | 1.54 / 1.10 | 0.71 / 0.71 | `skipped_slow` |
| **5%** | 65,536 | **3.05 / 2.20** | 1.14 / 1.21 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **5%** | 262,144 | **3.62 / 1.31** | 0.96 / 0.84 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 64 | **19.73 / 8.37** | 8.09 / 2.92 | 3.95 / 1.74 | 2.55 / 2.28 | 2.51 / 2.22 | 5.20 / 2.71 |
| **50%** | 1,024 | **4.48 / 4.05** | 3.04 / 2.23 | 2.13 / 1.19 | 1.68 / 1.14 | 0.89 / 0.87 | 0.68 / 0.20 |
| **50%** | 4,096 | **3.41 / 3.01** | 1.96 / 1.72 | 1.84 / 1.09 | 1.56 / 1.14 | 0.78 / 0.70 | 0.16 / 0.02 |
| **50%** | 16,384 | **2.27 / 2.63** | 1.04 / 1.37 | 1.66 / 0.97 | 1.59 / 1.17 | 0.73 / 0.73 | `skipped_slow` |
| **50%** | 50,000 | **1.68 / 1.33** | 0.72 / 0.68 | 1.36 / 0.89 | 1.31 / 1.04 | 0.66 / 0.65 | `skipped_slow` |
| **50%** | 65,536 | **2.14 / 1.44** | 0.85 / 0.75 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 262,144 | **2.09 / 1.00** | 0.70 / 0.55 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 64 | 3.31 / **3.90** | 1.37 / 1.56 | **3.35** / 1.63 | 2.37 / 2.06 | 2.30 / 2.12 | 2.77 / 0.95 |
| **99%** | 1,024 | 1.03 / **1.54** | 0.45 / 0.54 | **1.83** / 1.13 | 1.47 / 1.08 | 0.82 / 0.81 | 0.34 / 0.03 |
| **99%** | 4,096 | 0.77 / **1.05** | 0.31 / 0.36 | **1.55** / 1.01 | 1.33 / 1.03 | 0.71 / 0.65 | `skipped_slow` |
| **99%** | 16,384 | 0.56 / 0.72 | 0.24 / 0.26 | **1.40** / 0.93 | 1.35 / **1.06** | 0.66 / 0.67 | `skipped_slow` |
| **99%** | 50,000 | `skipped_slow` | `skipped_slow` | **1.16** / 0.81 | 1.12 / **0.95** | 0.60 / 0.61 | `skipped_slow` |
| **99%** | 65,536 | `skipped_slow` | `skipped_slow` | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 262,144 | `skipped_slow` | `skipped_slow` | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |

*Notes: (1) With the `RegimeA_Direct` cache-tiled stride upgrade, `K = 64, S = 64 KiB, 5%` loss decode reaches **`47.51 GB/s`** (`AVX-512+GFNI`) and **`36.19 GB/s`** (`AVX2`), surpassing `Fecal` (`23.94 GB/s`); `Fecal` edges out encode slightly on that single row (`22.99` vs. `20.42 GB/s`). (2) With Wave-D `F1-A1` ragged dyadic top partitioning and Next-Wave `NW-4` on-grid squared-adjoint weights, non-power-of-two `K = 50,000, S = 1,408 B, 99%` decode reaches **`0.46 GB/s`**, faster than power-of-two `K = 65,536` (`0.42 GB/s`). At `5%` and `50%` loss, `K = 65,536` remains faster than `K = 50,000` because dense shortening operates over the `T = 65,536` transform domain while delivering `0.76×` as many source bytes.*

### 4.2 Horizon Sweep (`max_packet_id` up to `4,000,000,000`, `K = 1,024`, `S = 1,408 B`, 1T)

From [`results/serval_horizon.csv`](results/serval_horizon.csv), Serval's workspace memory is independent of `max_packet_id` across 6 orders of magnitude (`2,048` → `4,000,000,000`) across **all 6 x86-64 ISAs**: sparse scattered decode stays essentially flat from `524K → 4B` (`1.429 → 1.361 GB/s` on `AVX-512+GFNI`; `0.411 → 0.401 GB/s` on `AVX-128`; `0.376 → 0.367 GB/s` on `SSSE3`), while dense 50%-loss decode steps smoothly from `5.176 GB/s` (`2,048`) and `7.042 GB/s` (`10,000`, single Tier-2 block) to `4.749 GB/s` at `4,000,000,000` on `AVX-512+GFNI`:

| Sweep | `max_packet_id` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `horizon_dense` (50% loss) | `2,048` | **5.176** | 3.821 | 3.820 | 2.499 | 1.467 | 1.369 |
| `horizon_dense` (50% loss) | `10,000` | **7.042** | 5.667 | 5.352 | 3.712 | 2.202 | 2.038 |
| `horizon_dense` (50% loss) | `100,000` (Tier 3) | **5.048** | 3.971 | 4.058 | 2.685 | 1.692 | 1.521 |
| `horizon_dense` (50% loss) | `1,000,000` | **5.122** | 3.934 | 3.926 | 2.600 | 1.625 | 1.454 |
| `horizon_dense` (50% loss) | `5,000,000` | **4.636** | 3.345 | 3.268 | 2.502 | 1.282 | 1.141 |
| `horizon_dense` (50% loss) | `1,000,000,000` | **5.043** | 3.683 | 3.536 | 2.335 | 1.427 | 1.276 |
| `horizon_dense` (50% loss) | `4,000,000,000` | **4.749** | 3.425 | 3.470 | 2.250 | 1.382 | 1.232 |
| `horizon_sparse` (scattered) | `524,288` | **1.429** | 0.905 | 1.046 | 0.608 | 0.411 | 0.376 |
| `horizon_sparse` (scattered) | `1,000,000` | **1.424** | 0.902 | 1.043 | 0.604 | 0.406 | 0.372 |
| `horizon_sparse` (scattered) | `5,000,000` | **1.421** | 0.903 | 1.042 | 0.606 | 0.406 | 0.372 |
| `horizon_sparse` (scattered) | `1,000,000,000` | **1.371** | 0.880 | 1.010 | 0.591 | 0.402 | 0.368 |
| `horizon_sparse` (scattered) | `4,000,000,000` | **1.361** | 0.877 | 0.944 | 0.589 | 0.401 | 0.367 |

Across the full `1% → 99.9%` loss sweep (`K = 1,024, S = 1,408 B, AVX-512+GFNI`), Serval smoothly degrades from **15.30 GB/s** (`1%` loss, `RegimeA_Direct`) → **10.85 GB/s** (`5%`) → **7.62 GB/s** (`10%`) → **6.25 GB/s** (`25%`) → **5.34 GB/s** (`50%`) → **2.63 GB/s** (`75%`) → **1.31 GB/s** (`90%`) → **1.40 GB/s** (`99%`) → **1.33 GB/s** (`99.9%`, `max_id = 1,013,433`).

### 4.3 10,000-Trial Exact-MDS Monte Carlo Audit (80,000 Total Verified Parallel Trials)

Probabilistic fountain codes occasionally fail to invert at exact `K` received packets and require `K+1`, `K+2`, or more packets. Serval is algebraically **exact-MDS** over `GF(2^8) ⊂ GF(2^16) ⊂ GF(2^32)`: every `K × K` subset of distinct valid symbols across `[0, K) ∪ [T, 2^32)` is guaranteed invertible (`serval_montecarlo.csv` [64 threads] + `mode1_montecarlo.csv` [parallel], `50%` loss, `S = 1,408 B`):

| Codec | `K` | Trials | Fail at Exact `K` | Fail at `K + 1` | Fail at `K + 2` | Max Extra Packets | Mean Extra Packets | Verified Trials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Serval** (`AVX-512+GFNI`) | 64 | 10,000 | **0 (0.000%)** | **0 (0.000%)** | **0 (0.000%)** | **0** | **0.00000** | 10,000 / 10,000 |
| **Wirehair V1** (`reuse`) | 64 | 10,000 | 156 (1.560%) | 5 (0.050%) | 2 (0.020%) | 6 | 0.01660 | 10,000 / 10,000 |
| **Wirehair V2** (`borrowed`) | 64 | 10,000 | 40 (0.400%) | 0 (0.000%) | 0 (0.000%) | 1 | 0.00400 | 10,000 / 10,000 |
| **RaptorQ** (`cberner`) | 64 | 10,000 | 43 (0.430%) | 0 (0.000%) | 0 (0.000%) | 1 | 0.00430 | 10,000 / 10,000 |
| **Serval** (`AVX-512+GFNI`) | 1,024 | 10,000 | **0 (0.000%)** | **0 (0.000%)** | **0 (0.000%)** | **0** | **0.00000** | 10,000 / 10,000 |
| **Wirehair V1** (`reuse`) | 1,024 | 10,000 | 194 (1.940%) | 5 (0.050%) | 1 (0.010%) | **109** | 0.03060 | 10,000 / 10,000 |
| **Wirehair V2** (`borrowed`) | 1,024 | 10,000 | 36 (0.360%) | 0 (0.000%) | 0 (0.000%) | 1 | 0.00360 | 10,000 / 10,000 |
| **RaptorQ** (`cberner`) | 1,024 | 10,000 | 51 (0.510%) | 0 (0.000%) | 0 (0.000%) | 1 | 0.00510 | 10,000 / 10,000 |

Notice Wirehair V1's rare rank-deficiency tail: one trial out of 10,000 at `K = 1,024` required **+109 extra packets** (`10.6%` overhead) before achieving full rank, while Wirehair V2 and RaptorQ both cut failure at exact `K` to `0.36%–0.51%` (max `+1`), and Serval achieves **0 / 20,000 (`0.000%`)**.

---

## 5. Mode 2 Causal Sliding-Window Streaming vs. Competitors (`Siamese`, `CauchyCaterpillar`, `SWiF-Codec`)

![Mode 2 Causal Sliding-Window Streaming: Multi-ISA Scaling & Competitors](docs/charts/mode2_isa_and_competitors.png)

### 5.1 Uniform-Loss Streaming Throughput & `p99` Emission Jitter (1 Core)

Comparing Serval (`AVX-512+GFNI` & `AVX2`, default `output_copy_mode = copy_staged` and `verify_wire_consistency = false`) against `Siamese`, `CauchyCaterpillar`, `SWiF-Codec` (RFC 8681), and Serval's own `Direct O(W) SIMD Cauchy` encoder reference (`serval_mode2_vs_cauchy.csv` vs. `mode2_streaming.csv`):

In the three tables below, bold marks the fastest complete codec in each row, separately for encode and decode. The Direct SIMD Cauchy column is Serval's own encode-only reference baseline and is never bolded, even where it leads at `W = 128` (`8.49 GB/s` at `1,408 B`, `7.35 GB/s` at `64 KiB`). Zero-copy `ptr_only` reference rates on `AVX-512+GFNI` (`1,408 B`, 10% rep) are **`8.79 / 8.05`** (`1.48 us` p99) at `W = 128`, **`5.39 / 6.16`** (`3.73 us`) at `W = 1,024`, **`3.83 / 4.88`** (`10.61 us`) at `W = 4,096`, and `1.62 / 1.60` (`20.97 us`) at `W = 16,384`.

**`S = 1,408 B`, 10% Repair / 5% Uniform Loss (`Enc / Dec GB/s`, `Emit p99 us`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct SIMD Cauchy Enc (Serval Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **8.12** / 7.98 (`1.60 us`) | 3.78 / 4.02 (`3.67 us`) | 8.49 GB/s (`0.96×`) | 6.64 / **9.57** (`1.86 us`) | 5.29 / 9.09 (`2.38 us`) | 0.43 / 0.036 (`37.27 us`) |
| 256 | **7.21 / 5.91** (`3.17 us`) | 2.95 / 2.97 (`8.54 us`) | 4.67 GB/s (**1.54×**) | — | `unsupported_W` | — |
| 1,024 | **5.65 / 6.14** (`3.83 us`) | 2.43 / 2.83 (`9.51 us`) | 1.10 GB/s (**5.13×**) | 4.10 / 5.70 (`3.94 us`) | `unsupported_W` | 0.074 / 0.0088 (`287.48 us`) |
| 4,096 | **3.88 / 4.71** (`10.10 us`) | 1.17 / 1.83 (`38.80 us`) | 0.32 GB/s (**12.14×**) | 1.44 / 2.44 (`13.66 us`) | `unsupported_W` | 0.022 / 0.0020 (`1,144 us`) |
| 16,384 | **1.72 / 1.65** (`19.33 us`) | 0.46 / 0.64 (`79.64 us`) | 0.056 GB/s* (**24.53×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0030` enc-only, `ver=0`) |

**`S = 1,408 B`, 25% Repair / 15% Uniform Loss (`Enc / Dec GB/s`, `Emit p99 us`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct SIMD Cauchy Enc (Serval Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **5.62** / 3.98 (`1.15 us`) | 2.38 / 2.03 (`3.25 us`) | 3.65 GB/s (**1.54×**) | 5.23 / **6.04** (`1.13 us`) | 2.32 / 3.64 (`2.41 us`) | 0.18 / 0.029 (`36.53 us`) |
| 256 | **5.56 / 3.26** (`1.91 us`) | 2.25 / 1.79 (`4.42 us`) | 1.95 GB/s (**2.85×**) | — | `unsupported_W` | — |
| 1,024 | **3.52 / 3.12** (`3.29 us`) | 1.55 / 1.52 (`7.71 us`) | 0.45 GB/s (**7.76×**) | 2.08 / 2.58 (`3.31 us`) | `unsupported_W` | 0.030 / 0.0057 (`286.67 us`) |
| 4,096 | **2.35 / 2.16** (`7.22 us`) | 0.64 / 0.88 (`32.16 us`) | 0.13 GB/s (**18.39×**) | 0.61 / 0.92 (`13.47 us`) | `unsupported_W` | 0.0087 / 0.0012 (`1,147 us`) |
| 16,384 | **0.81 / 0.82** (`16.97 us`) | 0.21 / 0.29 (`71.04 us`) | 0.024 GB/s* (**27.62×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |

**`S = 64 KiB` Bulk Streaming, 10% Repair / 5% Uniform Loss (`Enc / Dec GB/s`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct Cauchy Enc (Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **6.99 / 8.18** | 3.69 / 5.29 | 7.35 (`0.95×`) | 5.33 / 7.04 | 4.42 / 6.33 | 0.55 / 0.15 |
| 1,024 | **3.20** / 2.62 | 1.97 / 1.97 | 0.42 (**7.61×**) | 2.31 / **3.21** | `unsupported_W` | `skipped_slow` (`0.0473` enc-only, `ver=0`) |
| 4,096 | **2.02 / 1.40** | 1.04 / 1.06 | 0.064* (**19.10×***) | 0.78 / 1.32 | `unsupported_W` | `skipped_slow` (`0.0119` enc-only, `ver=0`) |
| 16,384 | **0.70 / 0.43** | 0.34 / 0.33 | 0.016* (**16.19×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0030` enc-only, `ver=0`) |

At `25%` repair (`S = 64 KiB`), Serval's encode speedup over Direct `O(W)` SIMD Cauchy grows to **`35.20×`** at `W = 16,384` (archived ratio on an identical full-window `cauchy_steady_slice = 256` against `0.0068 GB/s` Direct Cauchy; full-trace `encode_gbps` including ramp-up is `0.32 GB/s`), and Serval outperforms Siamese encode by **`3.04×`** at `W = 4,096` (`1.07` vs. `0.35 GB/s`).

**Major Phase-IV Mode 2 Inflection:** Combining Round-2 polynomial-domain pacing (`R2-2A-Enc-Surgical`), Wave-D `4B.1`/`4B.4` global rolling `Q_gamma`, Next-Wave `NW-1` hot/cold working-set compaction, and the `verify_wire_consistency = false` default gives Serval (`AVX-512+GFNI`, `1,408 B`) the win on **encode, decode, AND emit `p99`** at **`W = 1,024`** (`5.65 / 6.14 GB/s`, `3.83 us` vs. Siamese `4.10 / 5.70 GB/s`, `3.94 us` at 10%; `3.52 / 3.12 GB/s`, `3.29 us` vs. `2.08 / 2.58 GB/s`, `3.31 us` at 25%) and at **`W = 4,096`** (`3.88 / 4.71 GB/s`, `10.10 us` vs. `1.44 / 2.44 GB/s`, `13.66 us` at 10%; `2.35 / 2.16 GB/s`, `7.22 us` vs. `0.61 / 0.92 GB/s`, `13.47 us` at 25%). At `W = 128` (`1,408 B`), Serval leads encode (`8.12` vs. Siamese `6.64` and CCat `5.29 GB/s`) and 10% emit `p99` (`1.60` vs. `1.86` and `2.38 us`; at 25%, Siamese `1.13 us` edges out Serval `1.15 us`), while Siamese (`9.57 GB/s` at 10%, `6.04 GB/s` at 25%) and CauchyCaterpillar (`9.09 GB/s` at 10%) still lead uniform-loss decode. On non-GFNI `AVX2`, Siamese retains the lead at `W = 1,024` (`4.10 / 5.70` vs. Serval `AVX2` `2.43 / 2.83 GB/s`).

*\*Methodology notes:*
- *`cauchy_steady_slice = 256` (marked `*` above): for `S = 1,408 B` at `W = 16,384` and `S = 64 KiB` at `W ≥ 4,096`, both Direct Cauchy `cauchy_enc_gbps` and `enc_speedup_vs_cauchy` compare Serval and Direct Cauchy over an identical full-window 256-source steady-state slice (`notes = cauchy_steady_slice=256`), whereas Serval's `encode_gbps` column reports full-trace goodput.*
- *Trace lengths across windows & payload sizes:* All 6 Serval ISAs (including `AVX-128`), `Siamese`, and `CauchyCaterpillar` run **identical** full uniform-loss trace lengths: `2,048 / 2,048 / 4,096 / 8,192 / 32,768` sources for `W = 128 / 256 / 1,024 / 4,096 / 16,384` at `1,408 B`, and `1,024 / 2,048 / 2,048 / 6,144 / 32,768` sources at `64 KiB`. Only `SWiF-Codec` uses bounded shorter traces on **uniform-loss** runs (`512 / 1,536 / 4,608` sources at `1,408 B`; `256` sources at `64 KiB, W = 128`) and encode-only `skipped_slow` probes (`250`/`100`-source 10%/25% probes at `1,408 B` `W = 16,384` and `W = 4,096` bursts; `250 / 110 / 50`-source 10% and `100 / 44 / 20`-source 25% probes at `64 KiB W = 1,024 / 4,096 / 16,384`), whereas all verified `SWiF-Codec` burst runs (`160 / 304` sources at `W = 128` [`1,408 B` & `64 KiB`] and `1,280 / 2,112 / 2,160` sources at `W = 1,024` [`1,408 B`]) match Serval's exact burst trace lengths.

### 5.2 Contiguous Burst Recovery (`E = 32, 256, 1,024`, `S = 1,408 B`, 25% Repair, 1 Core)

Contiguous link fades (Wi-Fi roaming, LEO satellite handover, micro-bursts in datacenter fabrics) drop `E` consecutive packets at once (canonical burst table sourced from `results/serval_mode2_vs_cauchy.csv` vs. `results/competitors/mode2_streaming.csv`; additional `E = 16` burst rows are archived in `results/serval_stream_m2_bursts.csv`, and extreme blackouts up to `W = 16,384, E = 16,384` are measured in [§7.4](#74-wave-d--round-2-r2-2a-enc-surgical-feature-benchmarks)). `CauchyCaterpillar` stops at `W = 192` and `Siamese` has a hard compile-time cap of `E ≤ 255` simultaneous erasures (`kMaximumLossRecoveryCount = 255`):

| Burst `E` | `W` | Serval `AVX-512+GFNI` (`Enc/Dec`, `Burst Rec p50`) | Serval `AVX2` (`Enc/Dec`, `Burst Rec p50`) | Siamese (`AVX2`) (`Enc/Dec`, `Burst Rec p50`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| **32** | 128 | **6.53 / 6.22** (**31 us***) | 2.70 / 3.27 (`63 us*`) | 3.74 / 3.82 (`55 us*`) | 1.63 / 2.67 (`81 us*`) | 0.11 / 0.046 (`2,710 us*`) |
| **32** | 1,024 | **4.06 / 13.97** (**113 us**) | 1.79 / 7.61 (`289 us`) | 2.31 / 11.00 (`198 us`) | `unsupported_W` | 0.026 / 0.0046 (`53,829 us`) |
| **32** | 4,096 | **2.35 / 12.31** (**403 us**) | 0.64 / 6.02 (`1,393 us`) | 0.62 / 10.41 (`783 us`) | `unsupported_W` | `skipped_slow` (`0.0049` enc-only, `ver=0`) |
| **32** | 16,384 | **0.86 / 5.53** (**2,522 us**) | 0.21 / 3.15 (`8,610 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |
| **256** | 1,024 | **3.03 / 4.72** (**331 us***) | 1.35 / 2.18 (`776 us*`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | 0.014 / 0.0039 (`294,814 us*`) |
| **256** | 4,096 | **2.33 / 7.67** (**1,074 us**) | 0.63 / 3.49 (`2,939 us`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | `skipped_slow` (`0.0049` enc-only, `ver=0`) |
| **256** | 16,384 | **0.84 / 5.04** (**3,655 us**) | 0.21 / 2.82 (`10,719 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |
| **1,024** | 4,096 | **1.71 / 2.36** (**2,808 us***) | 0.43 / 0.96 (`7,303 us*`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | `skipped_slow` (`0.0049` enc-only, `ver=0`) |
| **1,024** | 16,384 | **0.87 / 2.94** (**10,859 us**) | 0.22 / 1.33 (`30,199 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |

*\*Burst-trace & timer disclosure: At `25%` repair, the three capacity-boundary pairs marked `*` — `(W = 128, E = 32)`, `(W = 1,024, E = 256)`, and `(W = 4,096, E = 1,024)` (`notes = burst_tail_repairs_at_window_W`) — append `E` surviving tail repairs after source transmission. The other six rows run ordinary `25%` cadence with no repair-only tail. On all rows, the burst-recovery timer starts at arrival of the first surviving covering repair. With `verify_wire_consistency = false` (default) and Wave-D `4B.1`/`4B.4`, Serval beats Siamese on **encode, full-trace stream decode goodput, AND median burst recovery latency** across all shared tested `E = 32` windows at `S = 1,408 B` (`W = 128, 1,024, 4,096`: `31 / 113 / 403 us` vs. `55 / 198 / 783 us`, **`1.75×–1.94×` faster** than Siamese and **`2.62×` faster** than CauchyCaterpillar at `W = 128`; stream decode `6.22 / 13.97 / 12.31 GB/s` vs. `3.82 / 11.00 / 10.41 GB/s`; note Siamese still edges out repair emit `p99` at `W = 128, E = 32`: `1.032` vs. `1.272 us`), and is the only fast codec surviving `E = 256` (`331 us` at `W = 1,024`) and `E = 1,024` (`2,808 us` at `W = 4,096`).*

---

## 6. "Rateless Tax" Sanity Check vs. Fixed-Rate MDS (`Cheetah`, `Leopard2`, `ISA-L`)

To put rateless throughput in context against fixed-rate Reed–Solomon ceilings where `(K, R)` are frozen before encoding, we benchmarked [`catid/cheetah`](https://github.com/catid/cheetah) (the fixed-rate sister library using the same `GF(2^8) ⊂ GF(2^16) ⊂ GF(2^32)` tower) and [`catid/leopard`](https://github.com/catid/leopard) (`leo2_gfni`). Intel **`libisal`** (`isa-l`) was auto-probed at CMake configure time and is **not installed** on this host (`SERVAL_HAS_ISAL = 0`, logged as `not_installed` in [`results/competitors/fixed_rate_mds.csv`](results/competitors/fixed_rate_mds.csv)).

> **Workload-Matching Disclosure:** Fixed-rate rows (`fixed_rate_mds.csv`) encode exact `R` parity shards (`R = round(0.1K)` or `R = K`) and erase **exact `R` original shards** while keeping **all `R` parity shards** (e.g., `e_0 = 102` or `e_0 = 1,024` at `K = 1,024`). Serval's paired stochastic loss traces (`5%` and `50%` loss) erase fewer originals on average (e.g., `e_0 = 57` at `5%` and `e_0 = 507` at `50%` for `K = 1,024`, keeping the surviving originals plus `e_0` repairs). Accordingly, the side-by-side tables below serve as **operating-point reference ceilings**, not a matched-erasure-count causal attribution of pure "rateless tax."

### 6.1 Single-Core Fixed-Rate Operating Points vs. Serval Rateless (`Enc / Dec GB/s`)

In both tables below, bold compares Serval with Cheetah on the same ISA, separately for encode and decode. Leopard2 (`GFNI`) is shown for reference and is never bolded (Cheetah beats Leopard2 on every displayed §6.1 row; across the full `fixed_rate_mds.csv`, Leopard2 `leo2_gfni` leads Cheetah encode on 5 `K = 4,096` rows: `R = 410, 64 KiB` 1T `9.49` vs. `8.00 GB/s`, `R = 410, 1,408 B` 8T/32T/64T `58.20 / 184.91 / 226.04` vs. `47.21 / 152.39 / 210.55 GB/s`, and `R = 4,096, 1,408 B` 64T `29.61` vs. `20.00 GB/s`).

**`S = 1,408 B` (1 Core, `AVX-512+GFNI` & `AVX2`):**

| `K` | Fixed `(R = e_0)` vs. Serval `(Loss%, e_0)` | Serval `AVX-512+GFNI` | Cheetah `AVX-512+GFNI` | Serval / Cheetah Ratio | Leopard2 (`GFNI`) | Serval `AVX2` | Cheetah `AVX2` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | `R = 6` vs. `5% (e_0 = 1)` | 26.16 / **37.96** | **84.85** / 36.13 | `0.31×` / **`1.05×`** | 52.30 / 21.73 | 14.19 / **21.89** | **24.32** / 15.52 |
| 64 | `R = 64` vs. `50% (e_0 = 32)` | 19.14 / 7.83 | **25.49 / 23.01** | `0.75×` / `0.34×` | 18.48 / 11.86 | 8.24 / 2.92 | **9.27 / 7.93** |
| 1,024 | `R = 102` vs. `5% (e_0 = 57)` | 15.13 / 10.85 | **28.00 / 14.74** | `0.54×` / `0.74×` | 18.12 / 7.23 | 7.98 / 5.38 | **12.28 / 5.86** |
| 1,024 | `R = 1,024` vs. `50% (e_0 = 507)` | 9.35 / 5.25 | **11.08 / 10.82** | `0.84×` / `0.49×` | 8.04 / 6.08 | 4.64 / 2.60 | **5.67 / 4.92** |
| 4,096 | `R = 410` vs. `5% (e_0 = 198)` | 11.06 / 6.80 | **17.86 / 9.21** | `0.62×` / `0.74×` | 14.75 / 5.60 | 5.61 / 2.97 | **9.04 / 3.85** |
| 4,096 | `R = 4,096` vs. `50% (e_0 = 2,044)` | 6.25 / 3.71 | **10.88 / 10.74** | `0.57×` / `0.35×` | 6.82 / 5.08 | 3.05 / 1.96 | **4.54 / 3.98** |
| 16,384 | `R = 1,638` vs. `5% (e_0 = 816)` | 3.61 / 2.79 | **13.96 / 6.54** | `0.26×` / `0.43×` | 9.40 / 4.07 | 2.33 / 1.61 | **6.94 / 2.92** |
| 16,384 | `R = 16,384` vs. `50% (e_0 = 8,078)` | 2.22 / 2.09 | **6.14 / 5.29** | `0.36×` / `0.40×` | 3.62 / 2.23 | 1.27 / 1.20 | **3.18 / 2.76** |
| 50,000 | `R = 5,000` vs. `5% (e_0 = 2,453)` | 2.01 / 1.64 | **6.75 / 4.08** | `0.30×` / `0.40×` | 6.59 / 2.62 | 1.13 / 1.00 | **4.78 / 2.36** |
| 50,000 | `R = 50,000` vs. `50% (e_0 = 24,858)` | 1.44 / **1.10** | **2.75** / 1.00 | `0.52×` / **`1.11×`** | `unsupported_KR` | 0.80 / 0.62 | **1.42 / 0.85** |
| 65,536 | `R = 65,536` vs. `50% (e_0 = 32,671)` | 1.56 / 1.25 | **4.22 / 3.10** | `0.37×` / `0.40×` | `unsupported_KR` | 1.00 / 0.67 | **1.46 / 1.46** |
| 262,144 | `R = 262,144` vs. `50% (e_0 = 130,896)` | 1.62 / 0.84 | **3.46 / 3.43** | `0.47×` / `0.25×` | `unsupported_KR` | 0.87 / 0.51 | **1.01 / 1.01** |

**`S = 64 KiB` (1 Core, `AVX-512+GFNI`):**

| `K` | Fixed `(R = e_0)` vs. Serval `(Loss%, e_0)` | Serval `AVX-512+GFNI` | Cheetah `AVX-512+GFNI` | Serval / Cheetah Ratio | Leopard2 (`GFNI`) |
|---:|---|---:|---:|---:|---:|
| 64 | `R = 64` vs. `50% (e_0 = 32)` | 19.73 / 8.37 | **25.11 / 20.97** | `0.79×` / `0.40×` | 17.71 / 12.76 |
| 1,024 | `R = 102` vs. `5% (e_0 = 57)` | 6.27 / 6.55 | **13.35 / 9.46** | `0.47×` / `0.69×` | 12.88 / 7.57 |
| 1,024 | `R = 1,024` vs. `50% (e_0 = 507)` | 4.48 / 4.05 | **6.90 / 6.19** | `0.65×` / `0.65×` | 5.15 / 4.50 |
| 4,096 | `R = 4,096` vs. `50% (e_0 = 2,044)` | 3.41 / 3.01 | **7.64 / 7.21** | `0.45×` / `0.42×` | 3.88 / 3.62 |
| 16,384 | `R = 16,384` vs. `50% (e_0 = 8,078)` | 2.27 / 2.63 | **5.03 / 4.79** | `0.45×` / `0.55×` | 1.67 / 2.42 |
| 65,536 | `R = 65,536` vs. `50% (e_0 = 32,671)` | 2.14 / 1.44 | **2.70 / 2.17** | `0.79×` / `0.66×` | `unsupported_KR` |
| 262,144 | `R = 262,144` vs. `50% (e_0 = 130,896)` | **2.09** / 1.00 | 1.86 / **1.83** | **`1.12×`** / `0.55×` | `unsupported_KR` |

**Operating-Point Summary:**
- At **1:1 parity (`R = K`, vs. Serval `50%` loss)** on 1 core (`S = 1,408 B`, `K = 64, 1,024, 4,096`), Serval reaches **`57.4%–84.3%`** of Cheetah's fixed-rate encode throughput and **`34.0%–48.5%`** of Cheetah's decode throughput (`1.11×` at non-pow2 `K = 50,000`), and exceeds Cheetah on bulk `64 KiB` encode at `K = 262,144` (`2.09` vs. `1.86 GB/s`, `1.12×`).
- At **low parity (`R = 0.1K`, vs. `5%` loss)**, Cheetah leads on encode everywhere (`1.61×–3.86×` faster across `K = 64..50K`, `1,408 B`) and on decode for `K = 1,024..50,000` (`1.35×–2.50×` faster, reaching `2.83×` at `K = 262,144` in `fixed_rate_mds.csv`; at `K = 64, 1,408 B`, Serval's `e_0`-adaptive decode hits `37.96 GB/s` vs. Cheetah `36.13 GB/s` on `e_0 = 6`).
- On **64 cores** (`K = 1,024, R = K`), Cheetah achieves **`4.66× / 4.20×`** Serval's `multi_stream` `1,408 B` throughput (`374.09 / 302.86` vs. `80.34 / 72.15 GB/s`; Leopard2 `303.33 / 92.41 GB/s`) and **`5.13× / 1.21×`** Serval's `single_stream` `64 KiB` throughput (`144.29 / 51.09` vs. `28.11 / 42.24 GB/s`). If your loss ceiling `R` is fixed up front, use `catid/cheetah`.

---

## 7. Multi-ISA Scaling, 1–64-Core Threadripper Scaling, Optimization Gains, Wave-D & Next-Wave `v1` Features

![64-Core AMD Threadripper 9980X Scaling Across Operating Points, ISAs & Competitors](docs/charts/multicore_64t_scaling.png)

### 7.1 Complete 6-ISA SIMD Matrix + Portable C++ `scalar` Backend (1 Core, `Enc / Dec GB/s`)

Runtime CPUID dispatch automatically picks the highest-priority supported x86-64 backend per host (`serval_mode1_scaling.csv`, `serval_mode2_vs_cauchy.csv`, and `serval_scalar_portability.csv`; note that on some 64-core memory-bound points such as `64T` Mode 1 `multi_stream` `90.19 / 80.34` vs. `80.34 / 72.15 GB/s`, `64T` Mode 2 decode `86.51` vs. `86.11 GB/s`, or `64T` diode sender at `K = 4,096` `32.60` vs. `31.78 GB/s`, `AVX2+GFNI` exceeds `AVX-512+GFNI`, and `AVX-512` edges out `AVX-512+GFNI` on `64T` diode sender at `K = 1,024` `456.28` vs. `446.61 GB/s`). All 6 x86-64 SIMD backends ran uniform `--full` sweeps across every window and loss level — including full **128-bit (`AVX-128` / `SSSE3`) SIMD coverage at `99%` scattered loss** (`0.18 / 0.22 GB/s` and `0.16 / 0.20 GB/s` at `K = 4,096`) and complete 5-window `AVX-128` Mode 2 coverage.

**Mode 1 Block Fountain — 50% Loss (`S = 1,408 B` & `64 KiB`, 1 Core):**

| `K` | `S` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | **19.14 / 7.83** | 13.33 / 4.26 | 12.97 / 5.76 | 8.24 / 2.92 | 4.87 / 1.77 | 4.70 / 1.70 | `4.1× / 4.6×` |
| 1,024 | 1,408 B | **9.35 / 5.25** | 7.41 / 4.14 | 7.66 / 4.03 | 4.64 / 2.60 | 2.71 / 1.53 | 2.53 / 1.42 | `3.7× / 3.7×` |
| 4,096 | 1,408 B | **6.25 / 3.71** | 4.93 / 3.06 | 4.74 / 2.94 | 3.05 / 1.96 | 1.95 / 1.13 | 1.80 / 1.03 | `3.5× / 3.6×` |
| 16,384 | 1,408 B | **2.22 / 2.09** | 1.95 / 1.73 | 1.84 / 1.71 | 1.27 / 1.20 | 1.17 / 0.75 | 1.05 / 0.70 | `2.1× / 3.0×` |
| 65,536 | 1,408 B | **1.56 / 1.25** | 1.37 / 1.10 | 1.33 / 0.99 | 1.00 / 0.67 | 0.90 / 0.52 | 0.84 / 0.42 | `1.9× / 2.9×` |
| 262,144 | 1,408 B | **1.62 / 0.84** | 1.37 / 0.74 | 1.17 / 0.70 | 0.87 / 0.51 | 0.81 / 0.42 | 0.76 / 0.35 | `2.1× / 2.4×` |
| 64 | 64 KiB | **19.73 / 8.37** | 14.54 / 4.81 | 13.11 / 6.12 | 8.09 / 2.92 | 4.94 / 1.78 | 4.73 / 1.71 | `4.2× / 4.9×` |
| 1,024 | 64 KiB | **4.48 / 4.05** | 4.06 / 3.47 | 4.08 / 3.26 | 3.04 / 2.23 | 2.04 / 1.46 | 1.93 / 1.26 | `2.3× / 3.2×` |
| 4,096 | 64 KiB | **3.41 / 3.01** | 3.00 / 2.61 | 2.52 / 2.54 | 1.96 / 1.72 | 1.02 / 1.05 | 0.98 / 0.93 | `3.5× / 3.2×` |
| 16,384 | 64 KiB | **2.27 / 2.63** | 2.13 / 2.22 | 1.43 / 2.16 | 1.04 / 1.37 | 1.04 / 0.79 | 0.97 / 0.72 | `2.3× / 3.6×` |
| 65,536 | 64 KiB | **2.14 / 1.44** | 1.73 / 1.33 | 1.18 / 1.16 | 0.85 / 0.75 | 0.76 / 0.58 | 0.70 / 0.50 | `3.1× / 2.9×` |
| 262,144 | 64 KiB | **2.09 / 1.00** | 1.67 / 0.91 | 0.96 / 0.81 | 0.70 / 0.55 | 0.91 / 0.45 | 0.83 / 0.39 | `2.5× / 2.6×` |

**Mode 1 Block Fountain — 99% Scattered Loss (`S = 1,408 B` & `64 KiB`, 1 Core, 128-bit Restored):**

| `K` | `S` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | **2.45 / 2.48** | 1.76 / 1.74 | 1.82 / 1.98 | 1.16 / 1.25 | 0.71 / 0.82 | 0.68 / 0.77 | `3.6× / 3.2×` |
| 1,024 | 1,408 B | **0.94 / 1.39** | 0.62 / 0.84 | 0.68 / 0.94 | 0.41 / 0.53 | 0.27 / 0.33 | 0.24 / 0.30 | `3.9× / 4.7×` |
| 4,096 | 1,408 B | **0.68 / 0.93** | 0.44 / 0.58 | 0.49 / 0.67 | 0.29 / 0.35 | 0.18 / 0.22 | 0.16 / 0.20 | `4.2× / 4.7×` |
| 16,384 | 1,408 B | **0.45 / 0.58** | 0.31 / 0.34 | 0.34 / 0.42 | 0.21 / 0.23 | 0.13 / 0.15 | 0.12 / 0.14 | `3.8× / 4.2×` |
| 50,000 | 1,408 B | **0.28 / 0.46** | 0.20 / 0.28 | 0.22 / 0.34 | 0.13 / 0.19 | 0.08 / 0.12 | 0.07 / 0.11 | `3.8× / 4.0×` |
| 65,536 | 1,408 B | **0.35 / 0.42** | 0.24 / 0.26 | 0.28 / 0.33 | 0.17 / 0.18 | 0.10 / 0.12 | 0.09 / 0.11 | `3.7× / 3.9×` |
| 262,144 | 1,408 B | **0.21 / 0.29** | 0.16 / 0.20 | 0.15 / 0.25 | 0.10 / 0.15 | 0.08 / 0.09 | 0.07 / 0.08 | `3.2× / 3.5×` |
| 64 | 64 KiB | **3.31 / 3.90** | 2.36 / 2.70 | 2.21 / 2.61 | 1.37 / 1.56 | 0.80 / 0.93 | 0.75 / 0.87 | `4.4× / 4.5×` |
| 1,024 | 64 KiB | **1.03 / 1.54** | 0.74 / 1.04 | 0.72 / 0.91 | 0.45 / 0.54 | 0.28 / 0.33 | 0.25 / 0.30 | `4.1× / 5.1×` |
| 4,096 | 64 KiB | **0.77 / 1.05** | 0.55 / 0.72 | 0.52 / 0.64 | 0.31 / 0.36 | 0.19 / 0.21 | 0.17 / 0.19 | `4.5× / 5.4×` |
| 16,384 | 64 KiB | **0.56 / 0.72** | 0.41 / 0.50 | 0.39 / 0.45 | 0.24 / 0.26 | 0.14 / 0.15 | 0.13 / 0.14 | `4.4× / 5.2×` |

**Mode 2 Sliding-Window Streaming — 25% Repair / 15% Uniform Loss (`S = 1,408 B`, 1 Core, Uniform `--full` Across All 6 ISAs):**

| `W` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | **5.62 / 3.98** | 3.97 / 3.10 | 4.05 / 3.10 | 2.38 / 2.03 | 1.19 / 1.14 | 1.07 / 1.03 | `5.2× / 3.8×` |
| 256 | **5.56 / 3.26** | 3.87 / 2.61 | 3.86 / 2.64 | 2.25 / 1.79 | 1.12 / 0.99 | 1.00 / 0.88 | `5.6× / 3.7×` |
| 1,024 | **3.52 / 3.12** | 2.67 / 2.17 | 2.66 / 2.32 | 1.55 / 1.52 | 0.75 / 0.73 | 0.68 / 0.70 | `5.2× / 4.5×` |
| 4,096 | **2.35 / 2.16** | 1.15 / 1.22 | 1.31 / 1.34 | 0.64 / 0.88 | 0.29 / 0.37 | 0.29 / 0.36 | `8.2× / 5.9×` |
| 16,384 | **0.81 / 0.82** | 0.38 / 0.40 | 0.46 / 0.44 | 0.21 / 0.29 | 0.09 / 0.11 | 0.10 / 0.11 | `8.4× / 7.1×` |

**Portable C++ `scalar` Backend (`results/serval_scalar_portability.csv`, 1 Core, 13/13 `verified = 1`):**

| Suite | Size | `S` | Operating Point | Encode (GB/s) | Decode (GB/s) | Verified |
|---|---|---:|---|---:|---:|---:|
| Mode 1 | `K = 64` | 1,408 B | `loss=5.0%_hor=0` | 0.4928 | 2.7341 | 1 |
| Mode 1 | `K = 64` | 1,408 B | `loss=50.0%_hor=0` | 0.2790 | 0.1105 | 1 |
| Mode 1 | `K = 64` | 1,408 B | `loss=99.0%_hor=0` | 0.0568 | 0.0697 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=5.0%_hor=0` | 0.3552 | 0.1984 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=50.0%_hor=0` | 0.1847 | 0.1122 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=99.0%_hor=0` | 0.0165 | 0.0174 | 1 |
| Mode 1 | `K = 64` | 64 KiB | `loss=50.0%_hor=0` | 0.2828 | 0.1104 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=50.0%_hor=1000000` | 0.0517 | 0.0616 | 1 |
| Mode 2 | `W = 128` | 1,408 B | `r=25.0%_uniform_15` | 0.1146 | 0.1301 | 1 |
| Mode 2 | `W = 128` | 1,408 B | `r=25.0%_burst_32` | 0.1055 | 0.1517 | 1 |
| Mode 2 | `W = 256` | 64 KiB | `r=10.0%_uniform_5` | 0.1373 | 0.1520 | 1 |
| Mode 2 | `W = 1,024` | 1,408 B | `r=25.0%_uniform_15` | 0.0610 | 0.0636 | 1 |
| Mode 2 | `W = 1,024` | 1,408 B | `r=25.0%_burst_256` | 0.0434 | 0.0772 | 1 |

> **ARM64 NEON Note:** Serval includes a complete `ARM64 NEON` backend (`CHEETAH_RATELESS_HAS_NEON=1`, compiled to a portable ARMv8.0-A base ASIMD + `vmull_p8` baseline by default, with `-DCHEETAH_RATELESS_NEON_TARGET_SPECIFIC=ON` available for host-specific extensions such as `+sha3`). This benchmark host is `x86_64`, so ARM64 NEON is cross-compile-verified only (no native ARM64 runtime benchmark record is included here).

### 7.2 1 → 8 → 32 → 64-Core Threadripper Scaling (`AVX-512+GFNI` vs. Competitors)

Multi-stream Mode 2 reports both `compact` (contiguous CPUs `0..T-1`) and `ccd_spread` (round-robin across CCDs at `8T` and `32T`, isolating L3-capacity effects across the 8 Zen 5 CCDs) alongside paired zero-copy `ptr_only` reference points (`*` marks `ccd_spread` at `8T`/`32T`):

| Workload / Codec | Scale Mode | Parameters | 1 Core (`Enc / Dec`) | 8 Cores (`Enc / Dec`) | 32 Cores (`Enc / Dec`) | 64 Cores (`Enc / Dec`) |
|---|---|---|---:|---:|---:|---:|
| **Serval Mode 1** (`512+GFNI`) | `multi_stream` | `K = 1K, 1,408 B, 50% (e_0 = 507)` | 8.86 / 4.90 | 26.33 / 21.63 | 75.86 / 68.93 | 80.34 / **72.15** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 1K, 64 KiB, 50%` | 4.48 / 4.05 | 9.95 / 14.88 | 43.72 / 31.51 | **28.11 / 42.24** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 4K, 64 KiB, 50%` | 3.41 / 3.01 | 6.88 / 10.27 | 15.59 / 26.61 | **16.49 / 36.04** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 16K, 64 KiB, 50%` | 2.27 / 2.63 | 5.60 / 8.37 | 11.91 / 21.41 | **12.20 / 20.02** |
| **Serval Mode 2** (`512+GFNI`, `copy_staged`) | `multi_stream` (`compact`) | `W = 1K, 1,408 B, 10%` | 5.65 / 6.14 | 33.05 / 24.17 | 112.08 / 71.67 | **162.93** / 86.11 |
| **Serval Mode 2** (`512+GFNI`, `copy_staged`) | `multi_stream` (`ccd_spread`) | `W = 1K, 1,408 B, 10%` | *(1T compact)* | **44.84 / 45.53** | 119.89 / 103.59 | *(64T compact)* |
| **Serval Mode 2** (`512+GFNI`, `ptr_only`) | `multi_stream` (`compact` / `ccd_spread`*) | `W = 1K, 1,408 B, 10%` | 5.39 / 6.16 | 44.93 / 46.83* | 84.46 / 82.99* | 152.15 / 85.77 |
| **Siamese** (`AVX2`, `copy_staged`) | `multi_stream` (`compact`) | `W = 1K, 1,408 B, 10%` | 4.10 / 5.70 | 23.41 / 31.32 | 78.90 / 101.59 | 127.83 / **132.87** |
| **Siamese** (`AVX2`, `copy_staged`) | `multi_stream` (`ccd_spread`) | `W = 1K, 1,408 B, 10%` | *(1T compact)* | 30.14 / 40.98 | 90.58 / 126.16 | *(64T compact)* |
| **Wirehair V1** (`reuse`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 3.69 / 1.63 | 23.83 / 7.87 | 82.10 / 22.45 | **132.18** / 28.87 |
| **Wirehair V2** (`borrowed`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 2.56 / 2.21 | 16.37 / 7.60 | 53.27 / 21.68 | 88.30 / 27.18 |
| **RaptorQ** (`cberner`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 3.37 / 1.23 | 17.27 / 4.32 | 51.66 / 11.92 | 56.14 / 14.89 |
| **Fecal** (`AVX2`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 1.54 / 0.17 | 12.05 / 1.29 | 39.13 / 4.43 | 53.57 / 7.10 |
| **Cheetah Fixed RS** (`R = K`) | `multi_stream` | `K = 1K, 1,408 B (e_0 = 1,024)` | 10.22 / 10.44 | 66.60 / 60.12 | 235.13 / 201.20 | **374.09 / 302.86** |
| **Leopard2 Fixed RS** (`R = K`) | `multi_stream` | `K = 1K, 1,408 B (e_0 = 1,024)` | 7.57 / 6.18 | 59.43 / 31.45 | 199.99 / 91.17 | 303.33 / 92.41 |

**Scaling Observations:**
- **Mode 1 `multi_stream` decode (`K = 1,024, 1,408 B, 50%`, 64 cores):** Serval hits **72.15 GB/s** on `AVX-512+GFNI` (`80.34 GB/s` on `AVX2+GFNI`) — **2.50× faster** than Wirehair V1 (`28.87 GB/s`), **2.65× faster** than Wirehair V2 (`27.18 GB/s`), **4.84× faster** than RaptorQ (`14.89 GB/s`), and **10.17× faster** than Fecal (`7.10 GB/s`).
- **Mode 1 `multi_stream` encode (`K = 1,024, 1,408 B, 50%`, 64 cores):** Both Wirehair V1 (`132.18 GB/s`) and Wirehair V2 (`88.30 GB/s`) surpass Serval `AVX-512+GFNI` block-fountain 64T encode (`80.34 GB/s`; `AVX2+GFNI` reaches `90.19 GB/s`) due to their smaller per-stream working set inside each CCD's 32 MiB L3 slice (whereas in Optical-Diode streaming at `K = 1,024`, Serval reaches **446.61 GB/s** on `AVX-512+GFNI` / **456.28 GB/s** on `AVX-512` across 64 cores, and **756.61 GB/s** at `K = 128`).
- **Mode 2 `multi_stream` (`W = 1,024, 1,408 B, 10%`):** In the canonical `bench_rateless` sweep, Serval's 64T compact multi-stream reaches **`162.93 / 86.11 GB/s`** (`152.15 / 85.77 GB/s` `ptr_only`, `141.65 / 86.51 GB/s` `AVX2+GFNI`) vs. Siamese `127.83 / 132.87 GB/s` (Serval leads 64T encode by `1.27×`, while Siamese leads 64T compact decode by **`1.54×`**). Spread across all 8 CCDs (`8T ccd_spread`), Serval reaches **`44.84 / 45.53 GB/s`** (`44.93 / 46.83 GB/s` `ptr_only`), beating Siamese (`30.14 / 40.98 GB/s`) on **both** encode and decode; at `32T ccd_spread`, Serval reaches **`119.89 / 103.59 GB/s`** vs. Siamese `90.58 / 126.16 GB/s`. (On bulk `64 KiB`, `8T ccd_spread` reaches `18.48 / 13.75 GB/s` vs. `4.53 / 3.75 GB/s` `compact`, directly exposing single-CCD L3/DRAM saturation. See §7.5 for the dedicated Next-Wave `NW-1` paired `1T / 8T / 64T` sweep across `W = 1,024..16,384` where Serval reaches `220.98 / 176.52 GB/s` at `W = 1,024` and **`3.74×–4.97×`** encode / **`2.07×–3.35×`** decode over Siamese at `W = 4,096`.)
- **Mode 1 `single_stream` (`K = 4,096, S = 64 KiB`, 256 MiB per block):** Serval's internal stripe parallelism scales decode from `3.01 → 26.61 → 36.04 GB/s` at `1 → 32 → 64` cores (**12.0×** on one block), while encode flattens between 32 and 64 cores (`15.59 → 16.49 GB/s`, consistent with memory-bandwidth saturation). At `K = 1,024, S = 64 KiB`, `single_stream` encode peaks at 32 cores (`43.72` vs. `28.11 GB/s` at 64 cores).

### 7.3 Before vs. After Optimization Gains (`results/baseline_pre_opt/` vs. Final `results/`)

During development, the pre-optimization baseline was archived in [`results/baseline_pre_opt/`](results/baseline_pre_opt/) (captured when `AVX2+GFNI` was the top ISA, prior to shifted-`GF(2^16)` FWHT Tier-3 locators, slab-fused Swap-Ratio, Stage 3b three-route burst compression, global rolling `Q_gamma`, polynomial-domain Mode 2 pacing, Next-Wave `NW-1` hot/cold working-set compaction, `NW-4` basis/adjoint/fiber upgrades, and native `AVX-512+GFNI` leaf kernels). Both **same-ISA algorithmic gains** (`AVX2+GFNI` → `AVX2+GFNI`) and **combined + `AVX-512+GFNI` gains** are shown below (`1 Core, S = 1,408 B`):

**Mode 1 Decode (50% Loss, `S = 1,408 B`, 1 Core):**

| `K` | Pre-Opt (`AVX2+GFNI`) | Final (`AVX2+GFNI`) | Same-ISA Speedup | Final (`AVX-512+GFNI`) | Total Speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 3.684 GB/s | 5.761 GB/s | **1.56×** | **7.831 GB/s** | **2.13×** |
| 1,024 | 2.377 GB/s | 4.025 GB/s | **1.69×** | **5.251 GB/s** | **2.21×** |
| 4,096 | 1.083 GB/s | 2.944 GB/s | **2.72×** | **3.713 GB/s** | **3.43×** |
| 16,384 | 0.914 GB/s | 1.707 GB/s | **1.87×** | **2.093 GB/s** | **2.29×** |
| 50,000 | 0.115 GB/s | 0.878 GB/s | **7.66×** | **1.104 GB/s** | **9.63×** |
| 65,536 | 0.152 GB/s | 0.993 GB/s | **6.52×** | **1.251 GB/s** | **8.22×** |
| 262,144 | 0.087 GB/s | 0.698 GB/s | **8.00×** | **0.845 GB/s** | **9.67×** |

**Mode 2 Decode (Uniform & Contiguous Bursts, `S = 1,408 B`, 1 Core):**

| Operating Point | Pre-Opt (`AVX2+GFNI`) | Final (`AVX2+GFNI`) | Same-ISA Speedup | Final (`AVX-512+GFNI`) | Total Speedup |
|---|---:|---:|---:|---:|---:|
| `W = 1,024`, 10% rep, `uniform (5%)` | 1.175 GB/s | 4.570 GB/s | **3.89×** | **6.138 GB/s** | **5.22×** |
| `W = 1,024`, 10% rep, `burst (E = 256)` | 0.381 GB/s | 3.548 GB/s | **9.31×** | **4.868 GB/s** | **12.78×** |
| `W = 4,096`, 10% rep, `burst (E = 1,024)` | 0.104 GB/s | 1.617 GB/s | **15.52×** | **2.385 GB/s** | **22.89×** |
| `W = 4,096`, 25% rep, `burst (E = 1,024)` | 0.097 GB/s | 1.595 GB/s | **16.49×** | **2.365 GB/s** | **24.45×** |
| `W = 16,384`, 10% rep, `uniform (5%)` | 0.191 GB/s | 0.982 GB/s | **5.15×** | **1.652 GB/s** | **8.66×** |
| `W = 16,384`, 25% rep, `uniform (15%)` | 0.078 GB/s | 0.445 GB/s | **5.73×** | **0.818 GB/s** | **10.54×** |

### 7.4 Wave-D & Round-2 (`R2-2A-Enc-Surgical`) Feature Benchmarks

The tables below summarize **69 of the 87 verified rows** from the locked Phase-IV artifacts `results/wave_d_r2_highlights.json` and `results/wave_d_r2_highlights.csv` under [`results/`](results/) (Release build, hooks OFF, `AVX-512+GFNI`, `100%` `memcmp`-verified; the remaining `18` `R2-2A-Enc-Surgical` rows — `12` at `S = 1,200 B` and `6` at `W = 512` — are archived in the same JSON/CSV files).

#### `F3-Alt`: Incremental Tier-3 Epoch Rebase (`FountainConfig::incremental_epoch_rebase = true`)

Measures 8 consecutive Tier-3 epochs (`start_coord = 1,048,576`, `batch = 256` packets, 1 core) comparing default single-shot rebase against opt-in `incremental_epoch_rebase = true`:

| `K` | `S` | Default Max Batch (`p99`) | `F3-Alt` Max Batch (`p99`) | Max-Cliff Reduction | Sustained Throughput (`Default → F3-Alt`) |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 1,408 B | 5,539.8 us (`p99` 1,297.6 us) | **167.4 us** (`p99` 119.9 us) | **33.1×** | 6.16 → 4.49 GB/s (`0.73×`) |
| 65,536 | 1,408 B | 29.06 ms (`p99` 973.6 us) | **273.9 us** (`p99` 225.8 us) | **106.1×** | 2.48 → 2.35 GB/s (`0.95×`) |
| 262,144 | 1,408 B | 49.92 ms (`p99` 979.1 us) | **459.3 us** (`p99` 322.5 us) | **108.7×** | 1.56 → 1.49 GB/s (`0.96×`) |
| 16,384 | 64 KiB | 440.26 ms (`p99` 69.41 ms) | **11.61 ms** (`p99` 6,675.4 us) | **37.9×** | 3.78 → 3.56 GB/s (`0.94×`) |
| 65,536 | 64 KiB | 2,397.83 ms (`p99` 42.53 ms) | **29.50 ms** (`p99` 15.92 ms) | **81.3×** | 1.43 → 1.33 GB/s (`0.92×`) |
| 262,144 | 64 KiB | 4,719.55 ms (`p99` 42.89 ms) | **28.48 ms** (`p99` 25.21 ms) | **165.7×** | 0.80 → 0.88 GB/s (`1.11×`) |

`F3-Alt` slashes worst-case epoch-crossing batch stalls by **`33.1×–165.7×`** (dropping `max/p50` ratios from `294×–10,386×` down to `1.58×–2.48×`) while preserving `92%–111%` of sustained throughput at `K ≥ 65,536` (`73%` at `K = 16K, 1,408 B`).

#### `F2-A`: Bivariate Rational Hermite Jet Index (`FountainRandomRepairIndex`, `S = 1,408 B`, 1 Core Query)

Accelerates isolated scattered random-ID `emit_repair()` lookups across `Balanced`, `Fast`, and `Compact` index modes (cold and warm L3; init timed at 1T and 8T):

| `K` | Mode | Index RAM | Init (`1T / 8T`) | Canonical Random `p50` (`Cold / Warm`) | Indexed `p50` (`Cold / Warm`) | Speedup (`Cold / Warm`) | Break-Even Queries (`1T / 8T`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | `Balanced` | 43.7 MiB | 4.20 / 2.02 ms | 255.1 / 157.3 us | **62.6 / 45.5 us** | **4.08× / 3.46×** | 21.8 / 10.5 |
| 4,096 | `Fast` | 65.6 MiB | 6.30 / 2.94 ms | 255.1 / 157.3 us | **49.0 / 35.7 us** | **5.21× / 4.41×** | 30.6 / 14.3 |
| 4,096 | `Compact` | 32.6 MiB | 5.12 / 2.79 ms | 255.1 / 157.3 us | **142.5 / 71.5 us** | **1.79× / 2.20×** | 45.4 / 24.8 |
| 16,384 | `Balanced` | 131.6 MiB | 17.75 / 9.15 ms | 1,737.0 / 1,514.2 us | **147.0 / 114.3 us** | **11.82× / 13.25×** | 11.2 / 5.8 |
| 16,384 | `Fast` | 173.9 MiB | 22.64 / 11.46 ms | 1,737.0 / 1,514.2 us | **112.2 / 80.2 us** | **15.48× / 18.88×** | 13.9 / 7.1 |
| 16,384 | `Compact` | 88.3 MiB | 9.05 / 4.62 ms | 1,737.0 / 1,514.2 us | **652.1 / 186.8 us** | **2.66× / 8.11×** | 8.3 / 4.3 |
| 65,536 | `Balanced` | 440.7 MiB | 84.44 / 32.25 ms | 12,151.9 / 11,075.2 us | **364.9 / 321.0 us** | **33.30× / 34.50×** | 7.2 / 2.7 |
| 65,536 | `Fast` | 524.9 MiB | 89.86 / 38.08 ms | 12,151.9 / 11,075.2 us | **259.5 / 222.2 us** | **46.83× / 49.83×** | 7.6 / 3.2 |
| 65,536 | `Compact` | 265.0 MiB | 45.35 / 22.01 ms | 12,151.9 / 11,075.2 us | **3,028.6 / 2,405.1 us** | **4.01× / 4.60×** | 5.0 / 2.4 |

#### `F1-A1 / F1-A2`: Ragged Dyadic & Radix-4 Sparse 99%-Loss Decode (`S = 1,408 B`, 1T vs. 8T)

Shows both power-of-two and non-power-of-two (`32,769`, `49,152`, `50,000`) 99%-loss blocks alongside disjoint-scratch vs. full workspace sizing:

| `K` | 1-Core Decode (`p50`) | 8-Core Decode (`p50`) | 8T Speedup | Workspace (`Disjoint / Full`) |
|---:|---:|---:|---:|---:|
| 1,024 | 1.357 GB/s (`1.06 ms`) | **3.527 GB/s** (`0.41 ms`) | **2.60×** | 7.3 / 8.8 MiB (1T) |
| 4,096 | 0.919 GB/s (`6.27 ms`) | **2.849 GB/s** (`2.02 ms`) | **3.10×** | 27.5 / 33.5 MiB (1T) |
| 16,384 | 0.553 GB/s (`41.69 ms`) | **1.484 GB/s** (`15.54 ms`) | **2.68×** | 109.1 / 133.0 MiB (1T) |
| 32,769 | 0.439 GB/s (`105.11 ms`) | **0.981 GB/s** (`47.05 ms`) | **2.23×** | 373.2 / 421.0 MiB (1T) |
| 49,152 | 0.464 GB/s (`149.25 ms`) | **1.033 GB/s** (`66.98 ms`) | **2.23×** | 405.8 / 477.4 MiB (1T) |
| 50,000 | 0.424 GB/s (`165.94 ms`) | **0.988 GB/s** (`71.29 ms`) | **2.33×** | 407.5 / 480.4 MiB (1T) |

#### `7.4a`: Exact `(K+1)` Barycentric Syndrome Check (`FountainDecoder::verify_extra_packet`, `S = 1,408 B`, 50% Loss, 1T)

| `K` | Decode `p50` | Extra-Packet Verify `p50 / p99` | Verify Overhead vs. Decode | 1-Bit Corrupt-Packet Rejection |
|---:|---:|---:|---:|---:|
| 64 | 15.34 us | **5.55 / 8.81 us** | 36.2% | **100%** (rejected) |
| 1,024 | 275.38 us | **49.36 / 52.57 us** | 17.9% | **100%** (rejected) |
| 4,096 | 941.15 us | **131.67 / 142.17 us** | 14.0% | **100%** (rejected) |

#### `7.5a`: Immutable Multi-Stripe Decode Plan (`FountainDecodePlan`, `S = 1,408 B`, 50% Loss)

| `K` | Plan Init | Shared Plan RAM | Per-Stripe Scratch vs. Stateless | 1T Stripe Decode (`Speedup`) | 8T Shared Stripes (`Speedup`) |
|---:|---:|---:|---:|---:|---:|
| 256 | 2.06 us | 78.6 KiB | **569.9 KiB** vs. 2,356.4 KiB (**4.1×** smaller) | 50.7 vs. 52.6 us (**1.04×**) | 22.25 vs. 22.13 GB/s (**1.01×**) |
| 1,024 | 8.72 us | 306.5 KiB | **1,495.6 KiB** vs. 7,473.6 KiB (**5.0×** smaller) | 236.1 vs. 242.6 us (**1.03×**) | 31.82 vs. 29.90 GB/s (**1.06×**) |
| 4,096 | 33.52 us | 1174.8 KiB | **4,847.5 KiB** vs. 28,158.6 KiB (**5.8×** smaller) | 1248.0 vs. 1333.3 us (**1.07×**) | 8.34 vs. 8.02 GB/s (**1.04×**) |

#### `4B.1 / 4B.2 / 4B.4`: Mode 2 Wide & Full-Window Blackout Recovery (`S = 1,408 B`, `verify_wire_consistency = false`, 1T)

| `W` | Burst `E` | Burst Recovery `p50` | Burst Recovery `p99` | Burst Payload Rate | Stream Decode Goodput |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 32 | **63.5 us** | 133.9 us | 0.71 GB/s | **16.33 GB/s** |
| 1,024 | 256 | **283.4 us** | 394.5 us | 1.27 GB/s | **4.76 GB/s** |
| 4,096 | 1,024 | **2.39 ms** | 2.77 ms | 0.60 GB/s | **2.34 GB/s** |
| 4,096 | 2,048 | **4.46 ms** | 5.01 ms | 0.65 GB/s | **1.28 GB/s** |
| 16,384 | 4,096 | **27.69 ms** | 30.31 ms | 0.21 GB/s | **0.80 GB/s** |
| 16,384 | 16,384 | **89.58 ms** | 96.21 ms | 0.26 GB/s | **0.26 GB/s** |

Serval recovers an entire **`W = 16,384, E = 16,384`** (`23.1 MB`) contiguous blackout in **`89.58 ms`** (`p50`, bit-exact `verified = 1`).

#### `R2-2A-Enc-Surgical`: Mode 2 Encoder Per-Operation Latency Across Small, MTU & Bulk Payloads (1 Core)

Selected operating points (`30` of `48` rows) from the `R2-2A-Enc-Surgical` sweep (`W = 64..4,096`, `S = 64 B / 1,200 B / 1,408 B / 64 KiB`, `10%` & `25%` repair; the remaining `18` rows at `S = 1,200 B` and `W = 512` are archived in `results/wave_d_r2_highlights.{json,csv}`):

| `S` | `W` | `add_src` Goodput (10%) | 10% Repair `emit p50 / p99` (`Enc GB/s`) | 25% Repair `emit p50 / p99` (`Enc GB/s`) |
|---:|---:|---:|---:|---:|
| 64 B | 64 | 2.72 GB/s | 0.10 / 0.11 us (`1.15 GB/s`) | 0.10 / 0.11 us (`0.88 GB/s`) |
| 64 B | 128 | 2.72 GB/s | 0.15 / 0.17 us (`1.05 GB/s`) | 0.15 / 0.16 us (`0.74 GB/s`) |
| 64 B | 256 | 2.54 GB/s | 0.56 / 0.84 us (`0.65 GB/s`) | 0.33 / 0.56 us (`0.52 GB/s`) |
| 64 B | 1,024 | 2.57 GB/s | 0.55 / 0.83 us (`0.64 GB/s`) | 0.34 / 0.66 us (`0.48 GB/s`) |
| 64 B | 4,096 | 2.64 GB/s | 0.84 / 1.70 us (`0.50 GB/s`) | 0.54 / 1.06 us (`0.36 GB/s`) |
| 1,408 B | 64 | 38.85 GB/s | 0.69 / 0.73 us (`11.03 GB/s`) | 0.79 / 1.91 us (`6.22 GB/s`) |
| 1,408 B | 128 | 38.96 GB/s | 1.33 / 1.39 us (`7.42 GB/s`) | 0.89 / 1.07 us (`4.97 GB/s`) |
| 1,408 B | 256 | 34.56 GB/s | 1.87 / 3.10 us (`6.09 GB/s`) | 0.92 / 1.74 us (`4.79 GB/s`) |
| 1,408 B | 1,024 | 33.91 GB/s | 1.93 / 3.62 us (`5.17 GB/s`) | 0.99 / 3.04 us (`3.40 GB/s`) |
| 1,408 B | 4,096 | 15.49 GB/s | 3.18 / 11.69 us (`2.63 GB/s`) | 1.93 / 9.35 us (`1.64 GB/s`) |
| 64 KiB | 64 | 41.42 GB/s | 34.69 / 36.82 us (`13.38 GB/s`) | 9.73 / 93.52 us (`6.28 GB/s`) |
| 64 KiB | 128 | 40.85 GB/s | 68.38 / 70.84 us (`8.51 GB/s`) | 49.62 / 131.38 us (`4.56 GB/s`) |
| 64 KiB | 256 | 29.39 GB/s | 60.87 / 250.46 us (`6.42 GB/s`) | 50.39 / 134.64 us (`4.76 GB/s`) |
| 64 KiB | 1,024 | 24.04 GB/s | 72.85 / 639.05 us (`3.05 GB/s`) | 52.59 / 505.25 us (`1.69 GB/s`) |
| 64 KiB | 4,096 | 23.31 GB/s | 180.51 / 1,090 us (`1.69 GB/s`) | 132.32 / 979.94 us (`0.88 GB/s`) |

### 7.5 Next-Wave `v1` Feature Benchmarks (`NW-1` & `NW-4`)

The locked Phase-IV artifacts `results/next_wave_highlights.json` and `results/next_wave_highlights.csv` under [`results/`](results/) archive **244 rows** (**212 verified Serval `AVX-512+GFNI` rows** + **24 verified Siamese `AVX2` rows** = **236 verified `ok` rows**, plus **8** `unsupported_W` Siamese `AVX2` rows at `W = 16,384` with `verified = 0`; GCC 13.3 `-O3 -DNDEBUG` Release, hooks OFF, `100%` `memcmp`-verified; pinning: `1T = CPU 8 [CCD 1]`, `8T compact = CPUs 8..15`, `8T ccd_spread = 1/CCD` with Core 0 free, `64T = CPUs 0..63`). Every Next-Wave `v1` upgrade ships with **`+0 B` Mode 1 persistent/scratch workspace, `+0 B` Mode 2 `required_scratch_bytes` HWM, and `0` ABI/wire changes** (`NW-1a` adds `~16–32 KiB` of `hot_prref` alongside `cold_prref` in Mode 2 `dec_ws` per `code_math.md` while cutting steady-state resident RSS `2.37×–6.07×`).

#### `NW-1` (Part 1): Mode 2 `StreamDecoder` Hot Resident RSS (`mmap` + `mincore()`, `11/11` Verified)

Contiguous `kHotEqCap = 64` / `kHotPrrefCap = 64` hot persistent-RREF prefixes and bounded `hot_outer` / `kHotUnkCap = 128` transient scratch keep steady-state streaming inside a compact hot working set while leaving the full worst-case blackout cold tail untouched and demand-paged (`+0 B` Mode 2 scratch HWM; `~16–32 KiB` `hot_prref` in `dec_ws`):

| `W` | `S` | Parity Field & Loss | Workspace (`Res / Virt MiB`) | Scratch (`Res / Virt MiB`) | Total (`Res / Virt MiB`) | `% Resident` | RSS Reduction |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1,024 | 1,200 B | `GF16`, 10% rep / 5% drop | 2.74 / 6.36 | 0.05 / 5.29 | **2.79** / 11.65 | 23.97% | **4.17×** |
| 1,024 | 1,200 B | `GF16`, 25% rep / 15% drop | 2.75 / 6.36 | 0.05 / 5.29 | **2.80** / 11.65 | 24.00% | **4.17×** |
| 1,024 | 1,200 B | `GF32`, 10% rep / 5% drop | 2.77 / 7.38 | 0.05 / 9.72 | **2.82** / 17.10 | 16.47% | **6.07×** |
| 1,024 | 1,408 B | `GF16`, 10% rep / 5% drop | 3.01 / 6.88 | 0.05 / 5.32 | **3.06** / 12.19 | 25.12% | **3.98×** |
| 1,024 | 1,408 B | `GF16`, 25% rep / 15% drop | 3.01 / 6.88 | 0.05 / 5.32 | **3.07** / 12.19 | 25.15% | **3.98×** |
| 1,024 | 1,408 B | `GF32`, 10% rep / 5% drop | 3.30 / 8.41 | 0.06 / 9.77 | **3.36** / 18.18 | 18.46% | **5.42×** |
| 1,024 | 1,408 B | `GF32`, 25% rep / 15% drop | 3.30 / 8.41 | 0.05 / 9.77 | **3.36** / 18.18 | 18.46% | **5.42×** |
| 4,096 | 1,200 B | `GF16`, 10% rep / 5% drop | 10.54 / 22.01 | 0.09 / 7.03 | **10.63** / 29.05 | 36.59% | **2.73×** |
| 4,096 | 1,408 B | `GF16`, 10% rep / 5% drop | 11.57 / 24.05 | 0.09 / 7.06 | **11.67** / 31.10 | 37.52% | **2.67×** |
| 4,096 | 1,408 B | `GF16`, 25% rep / 15% drop | 11.57 / 24.05 | 0.10 / 7.06 | **11.68** / 31.10 | 37.54% | **2.66×** |
| 16,384 | 1,408 B | `GF16`, 10% rep / 5% drop | 45.36 / 92.33 | 0.25 / 15.82 | **45.61** / 108.15 | 42.17% | **2.37×** |

#### `NW-1` (Part 2): Paired Mode 2 Multi-Core Scaling Across `W = 1,024..16,384` (Serval vs. Siamese, `Enc / Dec GB/s`)

Dedicated paired multi-core harness (`NW-1_M2_Scale`, `copy_staged` default plus `64T` zero-copy `ptr_only`, `59` `ok` + `8` `unsupported_W` rows; both codecs run identical isolated traces under identical pinning, explaining why both reach higher `64T` throughput than in the general multi-suite `bench_rateless` runner of §7.2):

| `W` | `S` | Repair / Loss | Codec (`Mode`) | `1T` (`CPU 8`) | `8T` (`compact`) | `8T` (`ccd_spread`) | `64T` (`compact`) |
|---:|---:|---|---|---:|---:|---:|---:|
| 1,024 | 1,408 B | 10% / 5% | **Serval** (`copy_staged`) | **5.71 / 6.24** | **44.61** / 34.63 | **42.75 / 45.85** | **220.98** / 176.52 |
| 1,024 | 1,408 B | 10% / 5% | **Serval** (`ptr_only`) | — | — | — | **246.52** / 206.41 |
| 1,024 | 1,408 B | 10% / 5% | Siamese (`copy_staged`) | 3.89 / 5.51 | 29.98 / **39.48** | 30.32 / 42.56 | 135.09 / **235.87** |
| 1,024 | 1,408 B | 25% / 15% | **Serval** (`copy_staged`) | **2.79 / 2.55** | **25.49 / 17.48** | **26.70 / 23.95** | **149.56** / 84.70 |
| 1,024 | 1,408 B | 25% / 15% | Siamese (`copy_staged`) | 1.70 / 2.22 | 14.40 / 16.93 | 15.53 / 19.36 | 87.27 / **102.77** |
| 1,024 | 1,200 B | 10% / 5% | **Serval** (`copy_staged`) | **4.82 / 5.21** | **39.91** / 35.20 | **38.39** / 39.46 | **222.27** / 201.79 |
| 1,024 | 1,200 B | 10% / 5% | Siamese (`copy_staged`) | 3.54 / 5.06 | 27.87 / **39.57** | 28.27 / **40.35** | 168.51 / **237.84** |
| 4,096 | 1,408 B | 10% / 5% | **Serval** (`copy_staged`) | **3.35 / 4.24** | **12.82 / 12.71** | **27.93 / 37.65** | **45.32 / 40.25** |
| 4,096 | 1,408 B | 10% / 5% | **Serval** (`ptr_only`) | — | — | — | **45.60 / 41.34** |
| 4,096 | 1,408 B | 10% / 5% | Siamese (`copy_staged`) | 1.30 / 2.27 | 3.37 / 5.71 | 11.07 / 18.61 | 12.11 / 19.40 |
| 4,096 | 1,408 B | 25% / 15% | **Serval** (`copy_staged`) | **2.33 / 2.16** | **7.20 / 7.37** | **19.05 / 17.01** | **28.74 / 27.30** |
| 4,096 | 1,408 B | 25% / 15% | Siamese (`copy_staged`) | 0.58 / 0.86 | 1.56 / 2.28 | 4.93 / 7.04 | 5.79 / 8.14 |
| 4,096 | 1,200 B | 10% / 5% | **Serval** (`copy_staged`) | **2.93 / 3.56** | **12.04 / 12.95** | **26.53 / 33.09** | **47.35 / 39.17** |
| 4,096 | 1,200 B | 10% / 5% | Siamese (`copy_staged`) | 1.21 / 2.10 | 3.97 / 6.42 | 9.64 / 17.81 | 18.06 / 27.02 |
| 16,384 | 1,408 B | 10% / 5% | **Serval** (`copy_staged` / `ptr_only` 64T) | **2.55 / 2.39** | **4.00 / 9.04** | **19.05 / 18.27** | **10.95 / 29.82** (`11.47 / 31.14`) |
| 16,384 | 1,408 B | 25% / 15% | **Serval** (`copy_staged`) | **1.32 / 1.16** | **1.81 / 3.27** | **9.90 / 8.57** | **5.34 / 14.12** |

At `W = 4,096` (`S = 1,408 B`), Serval sweeps every thread count and placement, beating Siamese on `64T` by **`3.74× / 2.07×`** at `10%` repair (`45.32 / 40.25` vs. `12.11 / 19.40 GB/s`) and **`4.97× / 3.35×`** at `25%` repair (`28.74 / 27.30` vs. `5.79 / 8.14 GB/s`); at `W = 16,384`, Siamese is `unsupported_W` while Serval scales to **`19.05 / 18.27 GB/s`** on `8T ccd_spread` and **`10.95 / 29.82 GB/s`** (`31.14 GB/s` `ptr_only`) on `64T`. At `W = 1,024`, Serval leads encode everywhere (`1.41×–1.77×` on `1,408 B`, peaking at **`220.98 GB/s`** `copy_staged` / **`246.52 GB/s`** `ptr_only` on `64T`) and `8T ccd_spread` decode on `1,408 B` (`45.85` vs. `42.56` at 10%, `23.95` vs. `19.36` at 25%), while Siamese retains the `64T compact` decode lead (`235.87` vs. `176.52 GB/s` at 10%; `102.77` vs. `84.70 GB/s` at 25%).

#### `NW-4` (`EXP-7`): Blocked `+0 B` In-Place Taylor / Lucas-Zeta Basis Conversion (`22/22` Verified, 1 Core)

Blocked in-place `c2m` (novel-to-monomial) and `m2c` (monomial-to-novel) basis transforms cut element XORs by `36.84%` at `N = 256` and `50.77%` at `N = 65,536` with SWAR 16-lane leaf kernels and `≥ 64 B` SIMD `xor_buf`:

| Field | `N` | `c2m` `p50` (`M elems/s`) | `m2c` `p50` (`M elems/s`) |
|---|---:|---:|---:|
| `GF(2^8)` | 256 | **0.114 us** (`2,254.2`) | **0.141 us** (`1,816.8`) |
| `GF(2^16)` | 256 | **0.150 us** (`1,711.0`) | **0.164 us** (`1,562.5`) |
| `GF(2^16)` | 1,024 | **0.652 us** (`1,570.5`) | **0.710 us** (`1,441.9`) |
| `GF(2^16)` | 4,096 | **2.786 us** (`1,470.4`) | **3.147 us** (`1,301.6`) |
| `GF(2^16)` | 16,384 | **11.561 us** (`1,417.2`) | **12.785 us** (`1,281.5`) |
| `GF(2^16)` | 65,536 | **52.324 us** (`1,252.5`) | **56.714 us** (`1,155.5`) |
| `GF(2^32)` | 256 | **0.179 us** (`1,432.4`) | **0.194 us** (`1,321.1`) |
| `GF(2^32)` | 1,024 | **0.773 us** (`1,324.7`) | **0.881 us** (`1,162.2`) |
| `GF(2^32)` | 4,096 | **3.394 us** (`1,206.8`) | **3.538 us** (`1,157.6`) |
| `GF(2^32)` | 16,384 | **14.214 us** (`1,152.7`) | **15.590 us** (`1,050.9`) |
| `GF(2^32)` | 65,536 | **68.091 us** (`962.5`) | **72.948 us** (`898.4`) |

#### `NW-4` (`R2-1A` 2A): On-Grid Squared-Adjoint `99%` Scattered Decode (`36/36` Verified, 1T vs. 8T)

Uses Block 0's natural grid `V_t` (`sigma = 0`) with a `constexpr` 4 KiB `.rodata` Frobenius square-root table and half-0/quarter-0 frequency-mode inverse-transform elision across both `FountainDecodePlan` (`plan_init` + `plan_stripe`) and one-shot `decode_block`:

| `K` | `S` | `plan_init` `p50` (`1T / 8T`) | `plan_stripe` (`1T / 8T`) | `oneshot_decode` (`1T / 8T`) | `oneshot_decode` `p50` (`1T / 8T`) |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1,408 B | 177.0 / **68.3 us** | 1.637 / **4.592 GB/s** | 1.414 / **3.837 GB/s** | 1.02 / **0.38 ms** |
| 4,096 | 1,408 B | 759.8 / **201.0 us** | 1.131 / **3.496 GB/s** | 0.958 / **2.881 GB/s** | 6.02 / **2.00 ms** |
| 16,384 | 1,408 B | 3,239.1 / **748.7 us** | 0.652 / **1.676 GB/s** | 0.590 / **1.496 GB/s** | 39.09 / **15.42 ms** |
| 50,000 | 1,408 B | 11,961.6 / **2,966.5 us** | 0.499 / **1.141 GB/s** | 0.456 / **1.127 GB/s** | 154.33 / **62.45 ms** |
| 1,024 | 64 KiB | 176.1 / **73.6 us** | 1.444 / **5.943 GB/s** | 1.480 / **6.211 GB/s** | 45.35 / **10.81 ms** |
| 4,096 | 64 KiB | 758.2 / **201.1 us** | 1.011 / **3.237 GB/s** | 1.035 / **3.560 GB/s** | 259.43 / **75.41 ms** |

#### `NW-4` (`R2-1A` 2B): Subspace-Fiber Quotient Aligned `V_j`-Coset Burst Decode (`108/108` Verified, `S = 1,408 B`, 1T vs. 8T)

When a Mode 1 loss set aligns into `V_j`-coset bursts of size `b = 2^j` (`b ∈ [4, 256]` dividing `K`), Serval collapses the `K`-point sparse solve into a shared degree-`K/b` quotient problem with L3-hot `16 MiB` horizontal strip tiling (selected highlights below; Subspace-Fiber Quotient executes on one-shot `FountainDecoder::decode` [`oneshot_decode`, `36` rows; `ps == nullptr` at `fountain_decoder.cpp:10895`], whereas the `72` archived `plan_init`/`plan_stripe` rows under `NW-4_2B` exercise `FountainDecodePlan`'s general sparse plan path on the same aligned-burst traces in `results/next_wave_highlights.{json,csv}`):

| `K` | Loss Pattern | Burst Alignment `b` | `oneshot_decode` `1T` (`p50`) | `oneshot_decode` `8T` (`p50`) | `8T` Speedup vs. `1T` |
|---:|---|---:|---:|---:|---:|
| 4,096 | `100%` loss (aligned) | `b = 4` | 1.273 GB/s (`4.53 ms`) | **3.763 GB/s** (`1.53 ms`) | `2.96×` |
| 4,096 | `100%` loss (aligned) | `b = 16` | 1.866 GB/s (`3.09 ms`) | **9.526 GB/s** (`0.61 ms`) | `5.10×` |
| 4,096 | `100%` loss (aligned) | `b = 64` | 2.582 GB/s (`2.23 ms`) | **14.433 GB/s** (`0.40 ms`) | `5.59×` |
| 4,096 | `100%` loss (aligned) | `b = 256` | **3.751 GB/s** (`1.54 ms`) | **16.480 GB/s** (`0.35 ms`) | `4.39×` |
| 4,096 | `50%` loss (aligned) | `b = 16` | 2.144 GB/s (`2.69 ms`) | **10.876 GB/s** (`0.53 ms`) | `5.07×` |
| 4,096 | `50%` loss (aligned) | `b = 64` | 2.956 GB/s (`1.95 ms`) | **16.444 GB/s** (`0.35 ms`) | `5.56×` |
| 4,096 | `50%` loss (aligned) | `b = 256` | **5.484 GB/s** (`1.05 ms`) | **20.877 GB/s** (`0.28 ms`) | `3.81×` |
| 16,384 | `100%` loss (aligned) | `b = 4` | 0.662 GB/s (`34.82 ms`) | **1.459 GB/s** (`15.81 ms`) | `2.20×` |
| 16,384 | `100%` loss (aligned) | `b = 16` | 0.906 GB/s (`25.45 ms`) | **3.267 GB/s** (`7.06 ms`) | `3.60×` |
| 16,384 | `100%` loss (aligned) | `b = 64` | 1.146 GB/s (`20.13 ms`) | **5.774 GB/s** (`4.00 ms`) | `5.04×` |
| 16,384 | `100%` loss (aligned) | `b = 256` | **1.490 GB/s** (`15.48 ms`) | **7.097 GB/s** (`3.25 ms`) | `4.76×` |
| 50,000 | `100%` loss (shortened) | `b = 16` | 0.543 GB/s (`129.60 ms`) | **1.760 GB/s** (`39.99 ms`) | `3.24×` |

At `K = 4,096, S = 1,408 B`, aligned `b = 256` `V_j`-coset bursts accelerate `oneshot_decode` to **`3.751 GB/s`** on 1 core and **`16.480 GB/s`** on 8 cores at `100%` loss (**`3.91×` / `5.72×`** faster than `99%` scattered `0.958 / 2.881 GB/s` in `R2-1A` 2A above), and **`5.484 / 20.877 GB/s`** at `50%` loss. At `K = 16,384`, `b = 256` reaches **`1.490 / 7.097 GB/s`** (`2.53× / 4.75×` faster than `99%` scattered `0.590 / 1.496 GB/s`), and shortened non-power-of-two `K = 50,000` (`b = 16`) scales from `0.543` to **`1.760 GB/s`** on 8 cores.

---

## 8. Candid Engineering Tradeoffs: When to Choose Another Library

No single erasure code dominates every point in the `(K/W, S, loss, horizon, latency, standard)` design space. Anchored strictly to the measured Phase-IV results above, here is a candid guide on **when Serval is the right tool — and when a competing library is objectively better**:

### Where Serval Excels

- **Optical Diodes, Satellite Carousels & Long-Horizon Multicast:** Horizon-free `2^32 − next_pow2(K)` repair space (≥ `4.27B` distinct repairs even at `K = 2^24 − 1`) with `AVX-512+GFNI` `16.68 GB/s` 1T (`K = 1,024`) / `446.61–756.61 GB/s` 64T (`K = 128..1,024`; `AVX-512` `456.28 GB/s` at `K = 1,024`, full-epoch across all 6 ISAs) sender throughput, `3.19–10.08 GB/s` 1T (`K = 128..1,024`) late-join & boundary-straddle decode where RaptorQ hard-stops at `2^24` (`16.78M`), and opt-in `F3-Alt` cutting worst-batch epoch cliffs by **`33.1×–165.7×`**. *(Note: for odd/non-4B-aligned `S`, Mode 1 Tier 2/3 repair payloads pad to `align_up(S, 4)` bytes.)*
- **Exact-MDS Zero-Overhead Protocols (`ε = 0`) + `(K+1)` Integrity Verification:** Guaranteed `0 / 10,000` (`0.000%`) failure at exact `K` packets (`K = 64, 1,024`, 50% loss) plus opt-in `7.4a` `verify_extra_packet` (`5.55–131.7 us`, `100%` 1-bit flip rejection) and `7.5a` `FountainDecodePlan` (`4.1×–5.8×` smaller per-stripe scratch).
- **Large Fountain Blocks (`K > 64,000`, up to `16,777,215`):** Both `Wirehair` (`≤ 64,000`) and `RaptorQ` (`≤ 56,403`) cannot encode single blocks above `64K` packets; Serval encodes `K = 262,144` (`S = 64 KiB`, 16 GiB block) at `2.09 GB/s` and decodes at `1.00 GB/s` on 1 core.
- **Fast Low-to-Moderate Loss (`1%–50%`) Block Recovery, Online Setup & Aligned Coset Bursts:** **`1.84×–11.2×`** faster file-recovery decode than Wirehair V1/V2 and RaptorQ across `1%–50%` loss (`1,408 B`, `K = 1K..16K`), **`1.86×–13.99×`** faster warm bulk setup (`1,408 B`, `K = 64..16K`), **`2.24×–6.37×`** (`1,408 B`) / **`1.56×–2.45×`** (`64 KiB`) lower post-last-packet TTFR via online `ctz` IFFT, and Next-Wave `NW-4` Subspace-Fiber Quotient decoding up to **`3.75 / 16.48 GB/s`** (1T/8T, `100%` loss) and **`5.48 / 20.88 GB/s`** (`50%` loss) on aligned `V_j`-coset bursts (`K = 4,096, b = 256`).
- **Medium-to-Wide Causal Sliding Windows (`W = 256..16,384`), Low Hot RSS & Large Contiguous Bursts (`E > 255`):** `CauchyCaterpillar` caps at `W ≤ 192` and `Siamese` caps at `E ≤ 255` (`W ≤ 16,000`). On `AVX-512+GFNI` at `S = 1,408 B`, Serval beats Siamese on **encode, decode, AND emit `p99`** across shared tested windows `W = 1,024` (`5.65 / 6.14 GB/s`, `3.83 us`) and `W = 4,096` (`3.88 / 4.71 GB/s`, `10.10 us`), beats Siamese on `E = 32` bursts on **encode, stream decode goodput, AND median burst recovery latency** (`31 / 113 / 403 us` at `W = 128, 1,024, 4,096`, `1.75×–1.94×` faster recovery; Siamese keeps emit `p99` at `W = 128, E = 32`: `1.032` vs. `1.272 us` [`1.23×`] at `25%` repair and `1.280` vs. `4.274 us` [`3.34×`] at `10%` repair), survives `E = 256` (`331 us`), `E = 1,024` (`2.81 ms`), and full-window `W = 16,384, E = 16,384` blackouts (`89.58 ms`), cuts steady-state decoder hot resident RSS **`2.37×–6.07×`** (`2.79 / 11.65 MiB` at `W = 1,024, 1,200 B` `GF16`, `NW-1`), leads `64T` `W = 4,096` by **`3.74×–4.97×`** encode / **`2.07×–3.35×`** decode (`NW-1` §7.5), and runs up to **`35.20×`** faster than Direct `O(W)` SIMD Cauchy at `W = 16,384, 64 KiB`.
- **Compact-RAM `99%`-Loss Block Fountain (`BLOCK_PC` / `BLOCK_P32`) & Sub-Microsecond Causal Streaming (`R4` / `M2-DEC` / `T32` / `T64`):** Opt-in Serval v2 profiles ([§9](#9-serval-v2-compact-ram-fountain--sub-microsecond-streaming), refreshed under primitive RS `0x11D` with `0.997×` overall median parity vs. `0x11B`) deliver **`4.91 / 4.61 GB/s`** (`5%` loss) and **`4.20 / 4.03 GB/s`** (`99%` loss) at `K = 1,024` (`BLOCK_PC`, `1.087×–1.107×` RAM, beating fresh Wirehair V2 by **`1.96×–2.20×`** and Wirehair V1 by **`2.79×–3.34×`** on `99%`-loss decode across `K = 1,024..16,384`, even outperforming `AVX-512+GFNI` Wirehair when `BLOCK_PC` runs on non-GFNI `AVX2` at `2.22–2.34 GB/s`), **`6.19 GB/s`** peak encode on `BLOCK_P32` (`1.101×` RAM), **`1.051×` RAM** on `B32_HEAVY`, **`380–691 ns`** `R4` sliding-window repair emit (`2.71×–11.19×` faster than fresh Siamese across `W = 128..4,096`, `1.60 us` at `W = 8,192`, `2.94 us` at `W = 16,384`), **`6.97 / 5.75 / 4.13 / 2.99 GB/s`** `M2-DEC` decode (`W = 128 / 1,024 / 4,096 / 8,192`; `6.67 GB/s` on `AVX2+GFNI` and `6.44 GB/s` on non-GFNI `AVX-512`), and **`120–160 ns`** emit / **`170–461 ns`** burst decode on `64 B` VoIP/telemetry tiny packets (`T32` / exact-MDS `GF(2^64)` `T64`) in **`29.4–37.7 KiB`** total RAM.
- **Zero-Dependency C++20 Single Library + 219-Symbol C99 ABI (`102` Stream-Only):** Ships Mode 1 + Mode 2 + Serval v2 profiles, 8 ISA backends, zero third-party deps, `-fno-exceptions -fno-rtti`, zero hot-path heap allocations, machine-checked Lean 4 `PC6/PC5` rank-bound proofs (`proofs/serval_v2_bounds/`), and Python / Rust / Go bindings over **`219`** C99 ABI functions (`200` v1 + `19` additive v2 exports, or **`102`** exports under `-DSERVAL_STREAM_ONLY=ON`).

### When to Choose Another Library Instead

| Use Case | Better Choice | Why (Measured Evidence) |
|---|---|---|
| **Fixed-rate storage / RAID / known max loss `R`** | **`catid/cheetah`** (or `catid/leopard` for `K+R ≤ 65K`, or `libisal` for `K+R ≤ 255`) | At 1 core (`1,408 B`), `catid/cheetah` (`R = 0.1K`) encodes **1.61×–3.86× faster** than Serval (`5%` loss) across `K = 64..50K` and decodes **1.35×–2.50× faster** for `K = 1,024..50,000` (reaching `2.83×` at `K = 262,144`; `K = 64` exception: Serval `37.96` vs. Cheetah `36.13 GB/s`); at 64T `K = 1K, R = K`, Cheetah reaches **4.66× / 4.20×** multi-stream (`374.09 / 302.86` vs. `80.34 / 72.15 GB/s`) and **5.13× / 1.21×** single-block `64 KiB` (`144.29 / 51.09` vs. `28.11 / 42.24 GB/s`). *(See §6 erasure-count disclosure.)* |
| **Extreme scattered random loss (`99%`, `1,408 B`) for `16,384 < K ≤ 64,000`, or vs. exact-MDS Mode 1 v1 on 1 core** | **`catid/wirehair` (V2 or V1)** *(or Serval v2 `BLOCK_PC` for `K ∈ {1K, 4K, 16K}`)* | If you require **exact-MDS** Mode 1 v1 (`SERVAL_WIRE_V1`, `2^32` repair horizon) on 1 core under 99% uniform random loss at `1,408 B` (`K = 1K..50K`), `RegimeC_Sparse` decodes at `0.46–1.39 GB/s` vs. Wirehair V2 `0.57–2.20 GB/s`. However, for `K ∈ {1,024, 4,096, 16,384}`, Serval v2 **`BLOCK_PC`** ([§9.1](#91-block-fountain-block_pc--block_p32-vs-fresh-wirehair-v1--v2)) decodes `99%` loss at **`4.03 / 3.64 / 2.60 GB/s`** (`1.09×–1.11×` RAM, `0` extra packets), beating fresh Wirehair V2 (`2.06 / 1.66 / 1.18 GB/s`) by **`1.96×–2.20×`**. Choose Wirehair V2 when `16,384 < K ≤ 64,000` under 1-core `99%` random loss (`K = 50,000`: fresh Wirehair V2 `0.68 / 0.57 GB/s` vs. Mode 1 v1 `0.28 / 0.46 GB/s`; 8-core Mode 1 v1 reaches `1.13 GB/s`). |
| **Isolated random-ID single-packet `emit_repair()` calls (`K ≥ 1,024`)** | **`catid/wirehair`** | If your protocol must emit widely scattered non-sequential repair IDs one at a time without batching, Wirehair's `O(1)` sparse XOR combiner runs at **`0.085–0.153 us/sym` (`9.18–16.66 GB/s`)** on measured scattered IDs (`emit_symbol_random`, `1,408 B`, `K = 1K..16K`), whereas Serval's canonical `emit_repair()` costs `16.3–386 us/sym` (`0.0036–0.086 GB/s`). Wave-D `F2-A` `FountainRandomRepairIndex` (`Fast` mode, §7.4) narrows the gap dramatically (`35.7–112.2 us/sym` at `K = 4K..16K`, `222–260 us/sym` vs. `11.1–12.2 ms` canonical at `K = 64K`), still far slower than Wirehair's `O(1)` sparse XOR. By contrast, under the default `Full` policy (and epoch 0 under `NoDfs` for `512 ≤ T ≤ 32,768`), **sequential** single-packet `emit_repair(0, 1, 2, ...)` automatically promotes into `dfs_dual_` and matches `emit_repair_batch` at `0.085–0.139 us/sym` (`10.15–16.48 GB/s`) at `1,408 B`; for arbitrary NACK lists, pass the list to `emit_repair_set`. |
| **64-core `multi_stream` small-block (`K = 1K`) fountain *encode* ceiling & tighter block RAM** | **`catid/wirehair` V1 / V2** | At `T = 64` independent `K = 1,024, 1,408 B` streams, Wirehair V1 (`132.18 GB/s`) and V2 (`88.30 GB/s`) encode faster than Serval `AVX-512+GFNI` (`80.34 GB/s`; `AVX2+GFNI` reaches `90.19 GB/s`) due to smaller per-stream working sets inside L3 (though Serval beats Wirehair V1/V2 by **2.50×–2.65×** on 64T decode: `72.15` vs. `28.87 / 27.18 GB/s`, and reaches `446.61 GB/s` / `AVX-512` `456.28 GB/s` full-epoch in 64T diode streaming). Also note Wirehair V1 leads consecutive `64 KiB` repair emission at `K = 1,024` (`7.30–8.23` vs. `6.23–6.55 GB/s`). |
| **Strict IETF RFC 6330 wire standard / pure Rust** | **`cberner/raptorq`** | Standards compliance for 3GPP MBMS / ATSC 3.0 / DVB-H or native Rust without C++ FFI (`K ≤ 56,403`, `T ≤ 65,528 B` for `Al = 8`, `ESI < 2^24`). |
| **Small-window (`W ≤ 192`) uniform-loss decode & tiny footprint** | **`catid/CauchyCaterpillar`** | At `W = 128, S = 1,408 B`, CauchyCaterpillar delivers **`9.09 GB/s`** 10%-repair uniform decode (vs. Serval `7.98 GB/s`, `8.05` `ptr_only`) with a minimal footprint (`W ≤ 192`; Serval leads encode `8.12` vs. `5.29 GB/s` and emit `p99` `1.60` vs. `2.38 us`). |
| **Small-window (`W = 128`), `64 KiB W = 1,024`, or non-GFNI `W = 1,024` uniform decode/jitter, 64T `W = 1,024` compact decode ceiling, or smaller Mode 2 virtual reservation** | **`catid/siamese`** | Siamese leads `W = 128` uniform decode (`9.57 / 6.04 GB/s` vs. Serval `7.98 / 3.98 GB/s` and 25% emit `p99` `1.13` vs. `1.15 us`), `64 KiB, W = 1,024` uniform decode (`3.21` vs. `2.62 GB/s` @ 10%, `1.75` vs. `1.56 GB/s` @ 25%) and emit `p99` (`328.2` vs. `595.8 us` @ 10%, `297.7` vs. `487.2 us` @ 25%), non-GFNI `AVX2` `W = 1,024` (`4.10 / 5.70` vs. Serval `AVX2` `2.43 / 2.83 GB/s`), and 64T compact `W = 1,024` Mode 2 decode (`132.87` vs. `86.11 GB/s`, `1.54×` canonical; `235.87` vs. `176.52 GB/s` paired §7.5 — though Serval leads 64T encode `162.93` vs. `127.83 GB/s` canonical / `220.98` vs. `135.09 GB/s` paired, `8T ccd_spread` encode & decode `44.84 / 45.53` vs. `30.14 / 40.98 GB/s`, `AVX-512+GFNI` 1T `S = 1,408 B` at shared tested `W = 1,024, 4,096` on encode, decode, AND emit `p99`, and `64T` `W = 4,096` by `3.74×–4.97×` enc / `2.07×–3.35×` dec), provided bursts never exceed `E = 255`. *(Note: `NW-1` cuts Serval's steady-state hot resident RSS to `2.79 MiB` out of `11.65 MiB` virtual at `W = 1,024, 1,200 B` `GF16`, §7.5.)* |


### Notes on Recent Additions

The refreshed `2026-12-13` Phase-IV sweeps behind §1–§7.3 and §7.5 were run on the Wave-D + Round-2 + Next-Wave `v1` working tree (Release, hooks OFF), while §7.4 Wave-D / Round-2 highlights (`wave_d_r2_highlights.{json,csv}`) and fixed-rate `fixed_rate_mds.csv` are carried forward unchanged from the locked `2026-12-12` idle-host sweep (§1.1) and §7.3 compares against the archived historical `results/baseline_pre_opt/` baseline:

- **Next-Wave `v1` Mode 1 & Mode 2 Upgrades (§7.5, `+0 B` Mode 1 workspace/scratch and Mode 2 scratch HWM, `0` ABI/wire changes):**
  - `NW-1` (Mode 2 `StreamDecoder` hot/cold working-set & scratch compaction): contiguous `kHotEqCap = 64` / `kHotPrrefCap = 64` hot persistent-RREF prefix (`~16–32 KiB` in `dec_ws`) + bounded `hot_outer` / `kHotUnkCap = 128` transient scratch with untouched demand-paged cold tail cuts steady-state hot resident RSS **`2.37×–6.07×`** (`2.79 / 11.65 MiB` at `W = 1,024, 1,200 B` `GF16`; `2.82 / 17.10 MiB` `GF32`), while scaling paired `64T` Mode 2 throughput to `220.98 / 176.52 GB/s` (`246.52 / 206.41 GB/s` `ptr_only`) at `W = 1,024` and **`3.74×–4.97×` / `2.07×–3.35×`** over Siamese at `W = 4,096`.
  - `NW-4` (`EXP-7` + `R2-1A` 2A/2B): blocked `+0 B` in-place Taylor/Lucas-Zeta `c2m`/`m2c` basis conversion (`-34.78%` to `-50.77%` element XORs across measured `N = 256..65,536`: `-36.84%` at `N = 256`, `-50.77%` at `N = 65,536`, up to `2,254.2 M elems/s`), on-grid squared-adjoint `GF(2^32)` `V_t` interpolation weights (`constexpr` 4 KiB `.rodata` Frobenius square-root table, zero `.init_array`, `99%` `K = 1K..50K` 8T decode `1.13–3.84 GB/s`), and Subspace-Fiber Quotient aligned `V_j`-coset burst decoding (`b ∈ [4, 256]`) reaching **`3.75 / 16.48 GB/s`** (1T/8T, `100%` loss) and **`5.48 / 20.88 GB/s`** (`50%` loss) at `K = 4,096, b = 256`.
- **Wave-D Mode 1 & Mode 2 Algorithms (§7.4):**
  - `F3-Alt` (`FountainConfig::incremental_epoch_rebase`): piecewise-linear incremental Tier-3 epoch rebase cutting worst-batch epoch cliffs by `33.1×–165.7×` (`0 B` extra workspace when disabled).
  - `F2-A` (`FountainRandomRepairIndex`): opt-in `Balanced` / `Fast` / `Compact` bivariate rational Hermite jet index (`Fast` mode cuts isolated random-ID `emit_repair()` latency over its cold/warm canonical baseline by `5.2×–46.8×` cold / `4.4×–49.8×` warm across `K = 4,096..65,536`).
  - `F1-A1 / F1-A2`: radix-4 spectral supernodes and ragged dyadic top partitioning for non-power-of-two `99%`-loss `RegimeC_Sparse` decode, plus full 128-bit (`AVX-128` / `SSSE3`) sparse SIMD paths (`0.18 / 0.22 GB/s` and `0.16 / 0.20 GB/s` at `K = 4,096`).
  - `7.4a` (`FountainDecoder::verify_extra_packet`): exact `(K+1)` barycentric syndrome verification (`5.55–131.7 us`, `100%` 1-bit corruption rejection).
  - `7.5a` (`FountainDecodePlan`): immutable multi-stripe decode plan cutting per-stripe scratch by `4.1×–5.8×` with lock-free concurrent stripe decoding.
  - `4B.1 / 4B.2 / 4B.4` + `R2-2A-Enc-Surgical`: Mode 2 three-route accelerated burst solver, `s_4`-quotiented FWHT weights, global rolling `Q_gamma` survivor polynomials (retiring the older `A1_fast_GO` cache and reducing eligible `W ≥ 1,024` decoder workspace RAM), polynomial-domain encoder super-block pacing, and `verify_wire_consistency = false` default.
- **Smaller Mode 1 decoder memory & opt-in encoder cache policies:**
  - Worst-case 1-thread `FountainDecoder::required_workspace_bytes`: `1.11 GiB` for a 1 GiB block (`K = 16,384, S = 64 KiB`), `8.79 MiB` (`7.30 MiB` via `required_disjoint_decode_block_workspace_bytes` for one-shot `decode_block`) for `K = 1,024, S = 1,408 B`.
  - Opt-in `FountainCachePolicy`: at `K = 16,384, S = 64 KiB`, persistent encoder workspace scales from `3.01×` block size (`Full`, default) to `2.01×` (`NoDfs`, `-33.3%`, borrowing `epoch_dual_` on epoch 0 for `512 ≤ T ≤ 32,768`) and `1.004×` (`Minimal`, `-66.6%`). Repair bytes are identical under all three.
- **Compact wire framing (additive):**
  - Mode 1 headers shrink from 16 B to 4–16 B self-describing (`M1-Var`: 6–9 B at `K = 1,024, S = 1,408 B` for packet IDs `< 65,536` and block IDs `≤ 65,535`) or 4/6/8 B session profiles (`M1-S4`/`M1-B6`/`M1-B8`).
  - Mode 2 repair headers shrink from 32 B to 8–14 B (`M2-Var`: 8 B GF16 / 9 B GF32 while `win_start < 2^32`), `StreamShortFrame` (2–9 B source, 6–8 B short GF16 repair for active span `≤ 256` and `win_start < 2^32`), and authenticated-transport-only `6/7 B` `M2-R` and `2 B / 5–7 B` `StreamRelativeFrame`. All goodput figures above count payload bytes only.
- **Repair padding & GF16 frozen-window period:** Choosing `S` as a multiple of 4 (or even, for Mode 2 GF16) gives 0-byte repair padding. A frozen GF16 window yields up to `32,768` distinct repairs before repeating (`StreamParityField::GF32` allows `8,388,608`).
- **Primitive RS `0x11D` Base-Field Migration & Mode 1 Unsplit Aligned-Grid Fastpaths (`70152fc`, `+0 B` workspace, `0` ABI changes):**
  - Switched the default `GF(2^8)` tower base polynomial across Mode 1, Mode 2, and Serval v2 (`R4`/`M2-DEC`/`T32`/`T64`/`B32_HEAVY`) from AES `0x11B` to standard primitive Reed–Solomon **`0x11D`** ($`x^8 + x^4 + x^3 + x^2 + 1`$, generator `0x02`, Cantor-8 basis `{0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA}`, tower constants `alpha = 0x20`, `beta = 0x2000`, `gamma = 0x20000000`; standalone `GF(2^64)` `0x1B` in `BLOCK_PC`/`BLOCK_P32` preserved). Planar GFNI constant products use `VGF2P8AFFINEQB` directly over `0x11D` while dynamic GFNI products/inversions conjugate via the self-inverse Pascal involution `T = 0xFFAACC88F0A0C080`, maintaining `0.997×` median parity across all `160/160` verified Serval v2 rows (`M2-DEC` up `+6.5%..+12.2%` at `W = 128 / 4,096`; `BLOCK_PC` up `+6.2%` at `K = 16K, 99%`). ARM64 NEON uses deferred 2-step `0x1D` `PMULL.P8` reduction (cross-compiled and audited for `ARMv8.0-A`, `neoverse-v2` GB300, and `apple-m3`).
  - Added a `+0 B`-workspace Mode 1 unsplit narrow-`q` single-run (`h = 1`) and closed-form equal-2-run (`h = 2`) aligned repair-grid fastpath with partial-coverage residual Cauchy multiply (`K ∈ [256, 65,536]`, `e ∈ [8, 128]`, 4-byte-aligned payloads, stateful `64 KiB` gated OFF), eliminating multi-block split overhead on contiguous and two-run repair distributions.
- **219-Export C99 ABI (`v1` + `v2`; `102` in `SERVAL_STREAM_ONLY=ON`) & Fuzzing / Sanitizer Verification:** [`include/serval/serval_c.h`](include/serval/serval_c.h) exposes **`219`** `SERVAL_C_API` functions (`200` ABI-v1 exports preserved unchanged + `19` additive Serval v2 exports across `SERVAL_WIRE_V2_STREAM_R4`, `STREAM_T32`, `BLOCK_PC`, `BLOCK_P32`, and experimental `STREAM_T64`, `BLOCK_CAUCHY_SMALL`, `BLOCK_B32_HEAVY`, `BLOCK_CAUCHY32_EXACT`; `-DSERVAL_STREAM_ONLY=ON` omits fountain translation units and exports **`102`** streaming symbols) wrapped by Python 3.9+, Rust 1.75+, and Go 1.21+ bindings; `tests/audit_isa.py` verifies the exported symbol manifest, baseline ISA purity, and Hooks-OFF symbol isolation. Four Clang-20 `libFuzzer` targets (`fuzz_headers`, `fuzz_fountain`, `fuzz_stream`, `fuzz_c_api`; see [fuzz/README.md](fuzz/README.md)) completed **1.14 billion** ASan+UBSan+LSan executions plus **27,000** TSan corpus replays and **12.75 million** Go fuzz executions with **0 crashes, 0 data races, and 0 leaks**.

---

## 9. Serval v2 Compact-RAM Fountain & Sub-Microsecond Streaming

The opt-in **Serval v2** wire profiles in [`include/serval/serval_c.h`](include/serval/serval_c.h) (`SERVAL_WIRE_V1 == 0` remains the default unchanged) target two high-priority production operating envelopes:
1. **Borrowed-Slot Compact-RAM Block Fountain (`BLOCK_PC` & `BLOCK_P32`, plus experimental `B32_HEAVY`, `CAUCHY_SMALL`, `CAUCHY32_EXACT`):** Eliminates multi-slab FFT workspaces by solving structured `PC6` (`K = 1,024`) and `PC5` (`K = 4,096, 16,384`) peeling + dense `GF(2^8)` / `GF(2^32)` core systems in-place over `K + 2` borrowed packet slots plus a `70–2,412 KiB` workspace (**`1.051×–1.107×` total logical RAM / payload**, with rank-failure upper bounds machine-checked in Lean 4 under [`proofs/serval_v2_bounds/`](proofs/serval_v2_bounds/)).
2. **Sub-Microsecond Rolling Causal Streaming (`STREAM_R4` / `M2-DEC` & `64 B` Tiny-Packet `STREAM_T32` / `STREAM_T64`):** Uses rolling periodic `R4` parity banks (`L ∈ {15, 85, 255}` for `W ∈ {64..16,384}`) and register-resident `64 B` `GF(2^32)` / exact-MDS `GF(2^64)` tiny-packet kernels (`T32` / `T64`) for real-time media, VoIP, gaming, and telemetry.

Every number in §9.1–§9.2 and Charts 7–8 comes directly from [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`160 / 160` rows `verified = 1`), [`results/competitors/wirehair_fresh.csv`](results/competitors/wirehair_fresh.csv) (`70` verified rows + `24` `unsupported_K` rows at `K ≥ 65,536`), and [`results/competitors/siamese_progressive_fresh.csv`](results/competitors/siamese_progressive_fresh.csv) (`16` verified rows + `2` `unsupported_W` rows at `W = 16,384`), captured on the same idle Threadripper 9980X (`S = 1,408 B`, 1 physical core unless noted).

### 9.1 Block Fountain (`BLOCK_PC` & `BLOCK_P32`) vs. Fresh Wirehair V1 & V2

![Serval v2 Compact-RAM Block Fountain vs Fresh Wirehair V1 & V2](docs/charts/v2_fountain_pc_p32_vs_wirehair.png)

**Single-Core Encode & Decode Goodput (`S = 1,408 B`, `ovh = 0` / Exact `K` Received Packets, `AVX-512+GFNI`):**

| `K` | Loss | `BLOCK_P32` (`Enc / Dec GB/s`) | `BLOCK_PC` (`Enc / Dec GB/s`) | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | `BLOCK_PC` Decode Lead (`vs V2 / vs V1`) | `BLOCK_PC` Workspace (`Total RAM Ratio`) |
|---:|---:|---:|---:|---:|---:|---|---:|
| 1,024 | **5%** | **6.19** / 2.78 | 4.91 / **4.61** | 4.03 / 1.59 | 2.47 / 2.27 | **`2.03×` / `2.90×`** (`P32` enc: **`2.51×` V2**) | 145.3 KiB (`1.105×`) |
| 1,024 | **50%** | **5.53** / 2.16 | 4.55 / **4.32** | 3.42 / 1.50 | 2.21 / 2.10 | **`2.06×` / `2.87×`** (`P32` enc: **`2.51×` V2**) | 145.3 KiB (`1.105×`) |
| 1,024 | **99%** | **5.17** / 3.31 | 4.20 / **4.03** | 3.03 / 1.44 | 1.96 / 2.06 | **`1.96×` / `2.79×`** (`P32` dec: **`1.61×` V2**) | 145.3 KiB (`1.105×`) |
| 4,096 | **5%** | **5.63** / 2.26 | 4.47 / **4.35** | 3.00 / 1.31 | 2.52 / 2.12 | **`2.05×` / `3.31×`** (`P32` enc: **`2.23×` V2**) | 488.5 KiB (`1.087×`) |
| 4,096 | **50%** | **5.23** / 1.70 | 4.19 / **3.98** | 2.57 / 1.22 | 2.27 / 2.08 | **`1.91×` / `3.25×`** (`P32` enc: **`2.30×` V2**) | 488.5 KiB (`1.087×`) |
| 4,096 | **99%** | **4.79** / 2.80 | 3.89 / **3.64** | 2.25 / 1.23 | 2.00 / 1.66 | **`2.20×` / `2.97×`** (`P32` dec: **`1.69×` V2**) | 488.5 KiB (`1.087×`) |
| 16,384 | **5%** | — | **2.92 / 2.85** | 1.43 / 0.81 | 1.55 / 1.22 | **`2.33×` / `3.52×`** (enc: **`1.89×` V2**) | 2,412.4 KiB (`1.107×`) |
| 16,384 | **50%** | — | **2.65 / 2.74** | 1.27 / 0.70 | 1.41 / 1.16 | **`2.35×` / `3.91×`** (enc: **`1.88×` V2**) | 2,412.4 KiB (`1.107×`) |
| 16,384 | **99%** | — | **2.40 / 2.60** | 1.13 / 0.78 | 1.26 / 1.18 | **`2.20×` / `3.34×`** (enc: **`1.90×` V2**) | 2,412.4 KiB (`1.107×`) |

*(Note: `BLOCK_P32` workspaces at `K = 1,024` and `K = 4,096` are `142,976 B` [`139.6 KiB`, `1.101×` RAM] and `506,944 B` [`495.1 KiB`, `1.088×` RAM]. In the same fresh `wirehair_fresh.csv` sweep, `K = 64, 1,408 B` Wirehair V1/V2 measure `3.94 / 1.59` and `2.21 / 1.93 GB/s` at `50%` loss [`3.42 / 1.54` and `1.94 / 1.89 GB/s` at `99%`]; `K = 50,000, 1,408 B` measure `0.70 / 0.51` and `0.77 / 0.62 GB/s` at `50%` [`0.62 / 0.49` and `0.68 / 0.57 GB/s` at `99%`]; `K = 1,024, 1,408 B, 50%` at `horizon = 1,000,000` measure `2.96 / 1.45` and `1.94 / 1.99 GB/s`; and `K ≥ 65,536` reports `unsupported_K`.)*

**7-Backend Portability (`99%` Loss, `S = 1,408 B`, 1 Core, `Enc / Dec GB/s`) & Experimental Block Profiles:**

| Profile (`K`, `S`, Loss, RAM Ratio) | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `Scalar` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BLOCK_PC`** (`K = 1,024`, `1,408 B`, `99%`, `1.105×`) | **4.20 / 4.03** | 3.45 / 3.31 | 2.86 / 2.80 | 2.34 / 2.22 | 0.34 / 0.31 | 0.34 / 0.31 | 0.34 / 0.31 |
| **`BLOCK_PC`** (`K = 4,096`, `1,408 B`, `99%`, `1.087×`) | **3.89 / 3.64** | 3.40 / 3.24 | 3.12 / 2.82 | 2.54 / 2.34 | 0.33 / 0.33 | 0.33 / 0.33 | 0.33 / 0.33 |
| **`BLOCK_P32`** (`K = 4,096`, `1,408 B`, `99%`, `1.088×`) | **4.79 / 2.80** | 3.40 / 2.25 | 3.18 / 2.10 | 1.96 / 1.65 | — | — | 0.17 / 0.21 |
| **`B32_HEAVY`** (`K = 1,024`, `1,408 B`, `50%`, **`1.051×`**) | **3.72 / 1.83** | — | 2.43 / 1.32 | — | — | — | 0.95 / 0.51 |
| **`CAUCHY_SMALL`** (`K = 256`, `64 B`, `50%`, `1.125×`) | **0.0535 / 0.0318** | — | 0.0512 / 0.0304 | — | — | — | 0.0122 / 0.0105 |
| **`CAUCHY32`** (`K = 4,096`, `64 B`, `2%`, `1.129×`) | 0.0411 / 0.0399 | — | **0.0447 / 0.0432** | — | — | — | 0.0123 / 0.0122 |

Notice the non-GFNI portability highlight on **`BLOCK_PC`**: running purely on **`AVX2` without GFNI**, `BLOCK_PC` encodes and decodes `99%` loss at **`2.34 / 2.22 GB/s`** (`K = 1,024`) and **`2.54 / 2.34 GB/s`** (`K = 4,096`) — outperforming fresh **`AVX-512+GFNI` Wirehair V2** (`1.96 / 2.06 GB/s` at `K = 1,024`; `2.00 / 1.66 GB/s` at `K = 4,096`) and **`AVX-512+GFNI` Wirehair V1** (`3.03 / 1.44` and `2.25 / 1.23 GB/s` on decode)! Meanwhile, experimental `B32_HEAVY` trims workspace to **`70,464 B` (`68.8 KiB`, `1.05083×` total RAM)** while maintaining `3.72 / 1.83 GB/s` (`0.95 / 0.51 GB/s` in pure portable `Scalar` C++).

### 9.2 Causal Streaming: `M2-DEC`, `R4` vs. Fresh Siamese, and `T32` / `T64` Tiny-Packet

![Serval v2 Low-Latency Causal Streaming: M2-DEC, R4, T32 & T64](docs/charts/v2_streaming_m2_r4_tiny.png)

#### `M2-DEC` Sliding-Window Decode Goodput (`S = 1,408 B`, 1 Core, `STREAM_R4` Wire Profile)

Fixed workspaces span `W = 128` (`240.2 KiB` enc / `1.46 MiB` dec), `W = 1,024` (`1.64 MiB` enc / `2.77 MiB` dec), `W = 4,096` (`6.24 MiB` enc / `7.17 MiB` dec), and `W = 8,192` (`11.77 MiB` enc / `12.74 MiB` dec):

| Window & Reorder Depth | `Loss = 5%` | `Loss = 10%` | `Loss = 15%` | `Loss = 25%` | Decoder Workspace |
|---|---:|---:|---:|---:|---:|
| **`W = 128`, In-Order (`R = 0`)** | **6.97 GB/s** | **6.20 GB/s** | **4.85 GB/s** | **3.32 GB/s** | 1.46 MiB (`1,531,008 B`) |
| **`W = 128`, Reorder `R = 16`** | 4.25 GB/s | 3.10 GB/s | 2.45 GB/s | 1.74 GB/s | 1.46 MiB (`1,531,008 B`) |
| **`W = 1,024`, In-Order (`R = 0`)** | **5.75 GB/s** | **4.27 GB/s** | **3.32 GB/s** | **2.37 GB/s** | 2.77 MiB (`2,905,856 B`) |
| **`W = 1,024`, Reorder `R = 16`** | 3.66 GB/s | 2.60 GB/s | 2.06 GB/s | 1.41 GB/s | 2.77 MiB (`2,905,856 B`) |
| **`W = 4,096`, In-Order (`R = 0`)** | **4.13 GB/s** | **3.13 GB/s** | **2.51 GB/s** | **1.85 GB/s** | 7.17 MiB (`7,521,280 B`) |
| **`W = 4,096`, Reorder `R = 16`** | 2.87 GB/s | 2.08 GB/s | 1.67 GB/s | 1.18 GB/s | 7.17 MiB (`7,521,280 B`) |
| **`W = 8,192`, In-Order (`R = 0`)** | **2.99 GB/s** | **2.27 GB/s** | **1.78 GB/s** | **1.28 GB/s** | 12.74 MiB (`13,356,032 B`) |
| **`W = 8,192`, Reorder `R = 16`** | 2.22 GB/s | 1.64 GB/s | 1.30 GB/s | 0.91 GB/s | 12.74 MiB (`13,356,032 B`) |

**`M2-DEC` 7-Backend Portability (`S = 1,408 B`, 1 Core, Decode `GB/s`):**

| Operating Point | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `Scalar` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W = 128`, `L = 5%`, `R = 0` | **6.97** | 6.44 | 6.67 | 5.29 | 3.04 | 3.07 | 0.567 |
| `W = 1,024`, `L = 5%`, `R = 0` | **5.75** | 5.03 | 5.11 | 3.62 | 1.84 | 1.87 | 0.318 |
| `W = 4,096`, `L = 5%`, `R = 0` | **4.13** | 3.68 | 3.47 | 2.69 | 1.46 | 1.46 | 0.262 |
| `W = 1,024`, `L = 10%`, `R = 16` | **2.60** | 2.28 | 2.26 | 1.71 | 0.97 | 0.97 | 0.187 |
| `W = 4,096`, `L = 10%`, `R = 16` | **2.08** | 1.83 | 1.78 | 1.40 | 0.81 | 0.81 | 0.160 |

Notice the hoisted-LUT plain **`AVX-512`** (`non-GFNI`) streaming kernels: `M2-DEC` reaches **`6.44 / 5.03 / 3.68 GB/s`** across `W = 128 / 1,024 / 4,096` (`87%–92%` of `AVX-512+GFNI` without `GFNI`, and beating `AVX2+GFNI` at `W = 4,096`), while pure `Scalar` C++ reaches `0.567 GB/s` at `W = 128`.

#### `R4` Sliding-Window Repair Emit Latency vs. Fresh Siamese (`S = 1,408 B`, 1 Core)

`R4` `cadence = 4` (1 repair per 4 sources = `25%` repair rate) and `cadence = 10` (`10%` repair rate) compared directly against fresh same-day [`results/competitors/siamese_progressive_fresh.csv`](results/competitors/siamese_progressive_fresh.csv) (`copy_staged`, `AVX2`):

| `W` | Rate (`Cadence`) | Serval v2 `R4` Emit `p50 / p99` | `R4` Amortized Combined / Pkt | Fresh Siamese Emit `p50 / p99 / p99.9` | `R4` Emit Speedup (`p50 / p99`) |
|---:|---|---:|---:|---:|---|
| 128 | 25% (`cad = 4`) | **380 ns / 440 ns** | 294.4 ns (`240.2 KiB` ws) | 1,031 ns / 1,291 ns / 4.52 us | **`2.71×` / `2.93×`** |
| 128 | 10% (`cad = 10`) | **381 ns / 460 ns** | 251.0 ns (`240.2 KiB` ws) | 1,412 ns / 2,680 ns / 5.59 us | **`3.71×` / `5.83×`** |
| 256 | 25% / 10% | *(interpolated by `128..1K`)* | — | 1,262 / 1,563 ns (`25%`); 1,652 / 4,289 ns (`10%`) | — |
| 1,024 | 25% (`cad = 4`) | **691 ns / 792 ns** | 305.5 ns (`1.64 MiB` ws) | 3,085 ns / 3,763 ns / 33.37 us | **`4.46×` / `4.75×`** |
| 1,024 | 10% (`cad = 10`) | **701 ns / 781 ns** | 223.6 ns (`1.64 MiB` ws) | 3,535 ns / 11,843 ns / 43.48 us | **`5.04×` / `15.16×`** |
| 4,096 | 25% (`cad = 4`) | **1,152 ns / 1,242 ns** | 468.9 ns (`6.24 MiB` ws) | 12.69 us / 15.78 us / 172.68 us | **`11.01×` / `12.71×`** |
| 4,096 | 10% (`cad = 10`) | **1,172 ns / 1,302 ns** | 325.2 ns (`6.24 MiB` ws) | 13.12 us / 49.05 us / 217.88 us | **`11.19×` / `37.68×`** |
| 8,192 | 25% (`cad = 4`) | **1,602 ns / 1,993 ns** | 577.4 ns (`11.77 MiB` ws) | *(not swept in Siamese table)* | **`1.60 us` (`11.77 MiB` ws)** |
| 8,192 | 10% (`cad = 10`) | **1,603 ns / 3,295 ns** | 369.3 ns (`11.77 MiB` ws) | *(not swept in Siamese table)* | **`1.60 us` (`11.77 MiB` ws)** |
| 16,384 | 25% (`cad = 4`) | **2,944 ns / 5,077 ns** | 920.8 ns (`22.83 MiB` ws) | `unsupported_W` (`max 16,000`) | **Serval-only (`2.94 us`)** |
| 16,384 | 10% (`cad = 10`) | **3,125 ns / 4,507 ns** | 524.7 ns (`22.83 MiB` ws) | `unsupported_W` (`max 16,000`) | **Serval-only (`3.13 us`)** |

**`R4` 7-Backend Portability (`W = 1,024, S = 1,408 B, cadence = 4`, 1 Core):**

| Metric | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `Scalar` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Emit `p50` (`ns`)** | **691** | 941 | 862 | 1,282 | 2,774 | 2,784 | 14,782 (`14.78 us`) |
| **Emit `p99` (`ns`)** | **792** | 1,062 | 1,232 | 1,392 | 3,034 | 3,025 | 16,695 (`16.70 us`) |
| **Amortized Combined / Pkt (`ns`)** | **305.5** | 384.5 | 480.8 | 531.5 | 1,160.3 | 1,163.0 | 6,692.0 (`6.69 us`) |

Even when restricted to matched **non-GFNI `AVX2`** (`1,282 ns` `p50`, `1,392 ns` `p99`) — or **`SSSE3` 128-bit SIMD** (`2,784 ns` `p50`, `3,025 ns` `p99`) — Serval v2 `R4` at `W = 1,024` emits repairs faster than fresh **`AVX2` Siamese** (`3,085 ns` `p50`, `3,763 ns` `p99`) by **`2.41×`** on `AVX2` (`2.70×` tighter `p99`), and plain **`AVX-512` (non-GFNI)** emits in **`941 ns` `p50` / `1,062 ns` `p99`** (**`3.28×` / `3.54×`** faster than Siamese)!

#### `T32` & `T64` 64-Byte Tiny-Packet Streaming (`W = 64, S = 64 B`, 1 Core)

Designed for sub-microsecond VoIP frames, haptics, and industrial/robotic telemetry (`enc_ws = 5,440 B` [`5.31 KiB`]; `dec_ws = 24,704 B` [`24.13 KiB`, `29.44 KiB` total] for `GF(2^32)` `T32` and `33,152 B` [`32.38 KiB`, `37.69 KiB` total] for zero-failure exact-MDS `GF(2^64)` `T64`). Every cell reports `Emit p50/p99 · Dec p50` in nanoseconds (`ns`):

| Profile | Burst | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `SSSE3` | `Scalar` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`T32`** (`GF(2^32)`) | `1` | **120/240 · 170** | 250/380 · 321 | 150/211 · 200 | 300/390 · 361 | 330/401 · 381 | 1,362/1,593 · 1,432 |
| **`T32`** (`GF(2^32)`) | `2` | **120/170 · 230** | 250/331 · 410 | 150/200 · 261 | 300/361 · 441 | 331/391 · 451 | 1,372/1,562 · 1,532 |
| **`T32`** (`GF(2^32)`) | `3` | **120/181 · 260** | 250/330 · 431 | 150/220 · 300 | 300/381 · 510 | 340/411 · 481 | 1,362/1,493 · 1,542 |
| **`T64`** (`GF(2^64)`) | `1` | **141/230 · 200** | 621/711 · 711 | 221/400 · 270 | 691/761 · 771 | 922/1,001 · 971 | 2,614/2,794 · 2,674 |
| **`T64`** (`GF(2^64)`) | `2` | **150/221 · 300** | 621/691 · 832 | 230/301 · 391 | 711/801 · 842 | 931/1,042 · 1,062 | 2,624/2,804 · 2,764 |
| **`T64`** (`GF(2^64)`) | `3` | **160/230 · 401** | 621/691 · 901 | 230/281 · 490 | 711/781 · 951 | 931/1,052 · 1,112 | 2,634/2,744 · 2,764 |
| **`T64`** (`GF(2^64)`) | `4` | **160/190 · 461** | 631/702 · 961 | 230/261 · 531 | 721/742 · 1,011 | 942/992 · 1,202 | 2,614/2,744 · 2,884 |

---

*All source CSVs (`results/*.csv` and `results/competitors/*.csv`), Wave-D/Round-2 highlights (`results/wave_d_r2_highlights.{json,csv}`), Next-Wave `v1` highlights (`results/next_wave_highlights.{json,csv}`), Serval v2 & fresh competitor sweeps (`results/serval_v2_benchmarks.csv`, `results/competitors/wirehair_fresh.csv`, `results/competitors/siamese_progressive_fresh.csv`), the isolated competitor harness (`bench/competitors/`), and the 8-chart generator (`bench/scripts/plot_benchmarks.py`) are archived in this repository for full independent reproduction.*
