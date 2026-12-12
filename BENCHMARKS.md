# Serval (`cheetah-rateless`) Benchmark Report

Comprehensive, reproducible head-to-head performance evaluation of **Serval** (Mode 1 Exact-MDS Block Fountain and Mode 2 Causal Sliding-Window Streaming FEC) across **all 6 x86-64 SIMD CPU ISAs plus portable C++ `scalar`**, **1 to 64 physical cores** on an AMD Ryzen Threadripper 9980X, and **8 reference competitor & fixed-rate MDS libraries** (`wirehair` V1 & V2, `cberner/raptorq`, `fecal`, `siamese`, `CauchyCaterpillar`, `swif-codec`, `catid/cheetah`, and `catid/leopard`, plus auto-detected absent `libisal`).

Every single number in this document and its 6 charts comes directly from measured CSV and JSON artifacts under [`results/`](results/) and [`results/competitors/`](results/competitors/), captured in the locked Phase-IV idle-host benchmark sweep (`2026-12-12T16:33:04Z`, Release build, test hooks compiled out, all 6 x86-64 SIMD ISAs running uniform `--full` across every multi-ISA suite). Across all 22 archived CSV files, **5,187 verified executed rows** (`verified = 1`, including **784 mirror-export rows** under `results/competitors/serval_*.csv`, **13** portable `scalar` rows in `results/serval_scalar_portability.csv`, and **87** Wave-D / Round-2 rows in `results/wave_d_r2_highlights.csv`) plus **10 verified Monte Carlo summary rows** (**80,000** parallel trials, **5,197** verified rows / **786** mirror-export rows total) passed bit-exact verification with **0 failures** (see §1.3 for per-suite verification rules and `SWiF-Codec` encode-only `verified = 0` probes).

### Headline Results (AMD Ryzen Threadripper 9980X, 64 Physical Cores, `AVX-512+GFNI`)

| Workload | Operating Point | 1-Core Result | 64-Core Result | Notes / Comparison |
|---|---|---:|---:|---|
| **Optical-Diode Sender (`id ≈ 4B`)** | `K = 128`, `S = 1,408 B` | **22.66 GB/s** (full-epoch) | **815.32 GB/s** | `20.22 / 17.12 / 22.66 GB/s` at `256 / 1M / 4B+333`; complete 256-batch Tier-3 epochs |
| **Optical-Diode Sender (`id ≈ 4B`)** | `K = 1,024`, `S = 1,408 B` | **17.75 GB/s** (full-epoch) | **405.68 GB/s** (all 6 ISAs: `173.87–405.68`) | `14.83 → 17.76 → 17.75 GB/s` across `coord = 1K → 1M → 4B`; `K = 256` 64T: `768.48 GB/s` |
| **Optical-Diode Receiver (`id ≈ 4B`)** | `K = 1,024`, `S = 1,408 B`, 50% LJ | **4.53 GB/s** (2-ep: **3.35**) | **62.85 GB/s** (2-ep: **52.94**; AVX-512 `54.26`) | `180.15 GB/s` at `K = 256`; RaptorQ caps at `2^24` |
| **Mode 1 Block Fountain (5% Loss)** | `K = 1,024`, `S = 1,408 B` | **15.31 / 11.38 GB/s** (Enc/Dec) | — | **3.5× / 6.7×** Wirehair V1; **3.5× / 8.6×** RaptorQ |
| **Mode 1 Block Fountain (50% Loss)** | `K = 1,024`, `S = 1,408 B` | **9.89 / 5.54 GB/s** (Enc/Dec) | 69.45 / **80.94 GB/s** (multi-stream) | **2.7× / 3.4×** Wirehair V1; **3.0× / 4.5×** RaptorQ; 64T dec **2.8×–3.0×** Wirehair V1/V2 |
| **Mode 1 Large Block (`K = 262,144`)** | `S = 64 KiB` (16 GiB block), 50% | **2.14 / 1.01 GB/s** (Enc/Dec) | — | Both Wirehair (`≤ 64K`) and RaptorQ (`≤ 56.4K`) unsupported |
| **Mode 1 Exact-MDS Overhead** | `K = 64, 1,024`, 50% loss | — *(parallel cohorts)* | **0 / 10,000** failures (`0.000%`, 64T) | Wirehair V1: `1.56–1.94%` (max `+109` pkts); Wirehair V2: `0.36–0.40%`; RaptorQ: `0.43–0.51%` |
| **Mode 2 Causal Sliding Window** | `W = 1,024`, `10%` rep, `1,408 B` | **6.11 / 6.17 GB/s** (`3.55 us` p99) | **154.14** / 82.34 GB/s (`compact`) | Beats Siamese on 1T enc, dec & p99 (`4.13 / 5.69`, `3.86 us`); `8T ccd_spread` **45.94 / 43.96 GB/s** |
| **Mode 2 Wide Burst Recovery** | `W = 4,096`, `E = 1,024` burst | **2.60 ms** burst recovery* (`1.54 / 2.54 GB/s`) | — | *Includes `1,024` tail repairs (timer from 1st covering repair); `W = 16K, E = 16,384` blackout in **89.58 ms** (§7.4) |
| **Wave-D Epoch-Cliff Elimination (`F3-Alt`)** | `K = 16K..262K`, `1,408 B` & `64 KiB` | **33.1×–165.7×** lower max-batch cliff | — | `K = 262K, 64 KiB`: `4,720 ms → 28.48 ms` max batch, sustained `0.80 → 0.88 GB/s` (§7.4) |

### Contents

1. [Test Environment, Methodology & Reproducibility](#1-test-environment-methodology--reproducibility)
2. [Headline: Optical-Diode Steady-State (`symbol_id > 2^16` & `4B`)](#2-headline-optical-diode-steady-state-symbol_id--216--4b)
3. [File-Over-Time Streaming Delivery & Progressive Mode 2 ("CauchyCaterpillar Mode")](#3-file-over-time-streaming-delivery--progressive-mode-2-cauchycaterpillar-mode)
4. [Mode 1 Block Fountain vs. Competitors (`Wirehair`, `RaptorQ`, `Fecal`)](#4-mode-1-block-fountain-vs-competitors-wirehair-raptorq-fecal)
5. [Mode 2 Causal Sliding-Window Streaming vs. Competitors (`Siamese`, `CauchyCaterpillar`, `SWiF-Codec`)](#5-mode-2-causal-sliding-window-streaming-vs-competitors-siamese-cauchycaterpillar-swif-codec)
6. ["Rateless Tax" Sanity Check vs. Fixed-Rate MDS (`Cheetah`, `Leopard2`, `ISA-L`)](#6-rateless-tax-sanity-check-vs-fixed-rate-mds-cheetah-leopard2-isa-l)
7. [Multi-ISA Scaling, 1–64-Core Threadripper Scaling, Optimization Gains & Wave-D Features](#7-multi-isa-scaling-164-core-threadripper-scaling-optimization-gains--wave-d-features)
8. [Candid Engineering Tradeoffs: When to Choose Another Library](#8-candid-engineering-tradeoffs-when-to-choose-another-library)

---

## 1. Test Environment, Methodology & Reproducibility

### 1.1 Host Hardware & Software Provenance

Host metadata and external commit SHAs are recorded in [`results/competitors/environment.txt`](results/competitors/environment.txt) (captured `2026-12-12T16:33:04Z` on the same idle host for both Serval and all 8 competitor libraries), [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md) (CPU core/CCD/L3 cache topology), and direct host inspection (`~503 GiB` usable RAM, Ubuntu 24.04 LTS):

| Component | Specification |
|---|---|
| **CPU** | AMD Ryzen Threadripper 9980X (64 physical Zen 5 cores / 128 threads; 8 CCDs × 8 cores; 32 MiB L3 per CCD = 256 MiB L3) |
| **Memory** | ~503 GiB usable RAM (host inspection) |
| **OS / Kernel** | Ubuntu 24.04 LTS (`g++` toolchain banner), Linux `6.8.0-151-generic` `x86_64` |
| **C/C++ Compiler** | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` (`-O3 -DNDEBUG -march=native` for fountain/streaming competitors; per-ISA leaf flags with baseline wrappers for fixed-rate `cheetah`/`leopard` per `bench/competitors/fixed/CMakeLists.txt`; Serval multi-ISA per-TU dispatch) |
| **Rust Compiler** | `rustc 1.93.0 (254b59607 2026-01-19)` with `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"` (enables `raptorq` v2.0.2 AVX-512 + GFNI `octets_gfni.rs`) |
| **Max Host x86 ISA** | `AVX-512F/BW/VL/VBMI` + `GFNI` (`Avx512Gfni`) |
| **Sweep Timestamp** | `2026-12-12T16:33:04Z` (idle host, Release build, hooks OFF; all Serval and competitor CSVs refreshed together) |

### 1.2 Competitor Commit Provenance & Capability Limits

| Library | Role | Git Commit | Built ISA / Backend | Architectural Limits Observed |
|---|---|---:|---|---|
| **Serval** (`cheetah-rateless`) | Mode 1 & Mode 2 | `c1c04e1` *(+ Wave D & Round-2 tree)* | 6 x86-64 SIMD ISAs (`AVX-512+GFNI` → `SSSE3`) + portable C++ `scalar` (plus cross-compiled ARM64 NEON); `200` C99 ABI v1 exports | Mode 1: `K ≤ 16,777,215`, `2^32 − next_pow2(K)` repairs, Tier 2/3 odd-`S` pads to `align_up(S, 4)`; Mode 2: `16 ≤ W ≤ 16,384` |
| [`catid/wirehair`](https://github.com/catid/wirehair) | Mode 1 Fountain | `c9f3d49` | `-O3 -march=native` (`AVX-512+GFNI` XOR/GF256) | `K ≤ 64,000`; probabilistic exact-`K` overhead; both V1 (`reuse`) & V2 (`borrowed`) tested |
| [`cberner/raptorq`](https://github.com/cberner/raptorq) | Mode 1 RFC 6330 | `3bec775` | Rust 1.93 `target-cpu=native` (`AVX-512+GFNI`) | `K ≤ 56,403`; 16-bit symbol size `T ≤ 65,528 B` **for `Al = 8`** (RFC 6330 §4.2); 24-bit ESI (`< 16,777,216`) |
| [`catid/fecal`](https://github.com/catid/fecal) | Mode 1 Block GF(256) | `8327cce` | `-O3 -march=native` (`AVX2` GF256) | Dense `O(E^3)` Gaussian elimination; harness safety skip at `E ≥ ~60,000` (32-bit matrix bound) |
| [`catid/siamese`](https://github.com/catid/siamese) | Mode 2 Streaming | `e19e75d` | `-O3 -march=native` (`AVX2` GF256) | `W ≤ 16,000`; max simultaneous recovery count `E ≤ 255` (`kMaximumLossRecoveryCount`) |
| [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) | Mode 2 Streaming | `14b506a` | `-O3 -march=native` (`AVX2` GF256) | Hard cap `W ≤ 192` (`CCAT_MAX_WINDOW_PACKETS = 192`) |
| [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec) | Mode 2 RFC 8681 | `5d86635` | `-O3 -march=native` (scalar C reference) | `O(W^3)` Gaussian elimination; decode skipped (`encode-only`, `verified = 0`) at `W = 16,384`, `W = 4,096` bursts, and `64 KiB W ≥ 1,024` |
| [`catid/cheetah`](https://github.com/catid/cheetah) | Fixed-Rate MDS | `d17904d` | Per-ISA (`auto_avx512_gfni`, `avx2_gfni`, `avx2`) | Fixed `(K, R)` known at encode time; `K + R ≤ 2^24` |
| [`catid/leopard`](https://github.com/catid/leopard) | Fixed-Rate MDS | `1f9ef77` | Per-ISA (`leo2_gfni`, `leo2_avx512`, `leo2_auto`) | Fixed `(K, R)` with `K + R ≤ 65,536` (`unsupported_KR` at `K ≥ 50K, R = K`) |
| **Intel `libisal`** | Fixed-Rate MDS | `not_installed` | `SERVAL_HAS_ISAL = 0` | Not installed on host (`libisal-dev` absent); cleanly skipped & logged in CSV |

### 1.3 Strict Fair-Benchmarking Rules (No Strawmans)

- **Native ISA Parity:** Fountain and streaming competitors are compiled in `Release` mode with `-O3 -DNDEBUG -march=native` (and `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"` for Rust `raptorq`); fixed-rate `cheetah` and `leopard` use baseline C++ harness wrappers with their own per-ISA SIMD leaf compilation flags (`bench/competitors/fixed/CMakeLists.txt`) so multi-ISA dispatch tests remain strictly isolated.
- **Identical Hot-Loop Conditions:** One-time lookup tables and reusable plans/contexts (`wirehair_init()`, `fecal_init()`, `siamese_init()`, `leo2_context_create()` / `leo2_codec_create()` / `leo2_decode_plan_create()`, `raptorq` `SourceBlockEncodingPlan::generate(K)`, `cheetah` plans) are pre-initialized outside steady-state timed loops, and reusable contexts/workspaces are reused wherever the API allows. Setup / plan-generation latency is measured and reported separately.
- **Uniform `--full` Coverage & Explicit Workload Disclosures:** Payloads and loss traces use 64-byte-aligned deterministic seeded PRNGs (`bench/competitors/common_traces.hpp`), and threads pin to distinct physical cores (`sched_setaffinity` on CPUs `0..63`, avoiding SMT sibling contention). All 6 x86-64 SIMD ISAs ran uniform `--full` across every multi-ISA suite (`mode1` at `1/8/32/64T compact`, `mode2` at `1/8/32/64T compact` + `8T/32T ccd_spread`, `ttfr` and `horizon` at `1T`, and `diode` at `1/64T compact`), while `streaming_file`, `mc`, and paired Mode 2 `ptr_only` ran on `avx512_gfni` — eliminating earlier `--quick` `AVX-128` Mode 2, 8-batch `AVX2`/`SSSE3` 64T diode, `204`-vs-`205` burst erasure (`e_0 = 205` matched across all codecs), and unmatched Mode 2 progressive recovery discrepancies. Remaining workload differences are disclosed inline:
  1. `SWiF-Codec` runs bounded shorter traces (`512–4,608` sources at `1,408 B`; encode-only probes at `W = 16,384`, `W = 4,096` bursts, and `64 KiB W ≥ 1,024` across both 10% and 25% repair) to keep runtime tractable (§5.1).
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
#     results/serval_scalar_portability.csv and results/wave_d_r2_highlights.{json,csv}
#     are archived directly under results/ from dedicated Phase-IV Release hooks-OFF drivers):
./build-verify/bench_rateless --quick --isa scalar --threads 1 \
      --suite mode1,mode2 --csv-dir /tmp/serval_scalar_out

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

# 4. Regenerate all 6 publication PNG charts in docs/charts/ directly from measured CSVs:
python3 -B -O -W error::UserWarning bench/scripts/plot_benchmarks.py
```

---

## 2. Headline: Optical-Diode Steady-State (`symbol_id > 2^16` & `4B`)

In unidirectional optical diodes, satellite carousels, and multicast object broadcast, a sender encodes one source block and continuously streams unique repair symbols — up to `max_repair_count(K) = 2^32 − next_pow2(K)` distinct repairs (e.g., `4,294,966,272` at `K = 1,024`, ~13 hours at 1 Gbit/s or ~5.7 min at 17.75 GB/s with `1,408 B` packets), pushing coordinates across `[T, 2^32)` past `65,536` (`2^16`), `1,000,000`, and `16,777,215` (RaptorQ's 24-bit ESI ceiling) with wire IDs `[K, 2^32 − (T − K))` before returning `Status::CapacityExceeded`. Late-joining receivers tune in at arbitrary coordinates — including across Tier boundaries (`255→256`, `65,535→65,536`) or straddling 65,536-symbol Tier-3 epoch boundaries (such as `0xFFFF0000` and `0xEE6B0000 = 3,999,989,760`, just below `4,000,000,000`) — and recover the exact source block from any `K` distinct packets with zero extra overhead. *(Wire-framing note: for unaligned/odd payload sizes `S`, Mode 1 Tier 2/3 repair payloads occupy `align_up(S, 4)` bytes — adding 1–3 bytes of padding — whereas source packets and Tier 1 repairs use exact `S` bytes; both benchmark payload sizes `1,408 B` and `64 KiB` are 4-byte aligned.)*

![Serval Optical-Diode Steady-State Across All 6 CPU ISAs](docs/charts/diode_isa_throughput.png)

![Throughput Across Packet-ID Horizons up to 4 Billion](docs/charts/horizon_isa_independence.png)

### 2.1 Optical-Diode Sender Complete-Epoch Throughput & Batch Latency Distribution (1 Core, `id = 4B + 333`)

Every sender throughput rate in [`results/serval_diode.csv`](results/serval_diode.csv) reports the **full-run sustained payload rate** (`epoch_payload_gbps == sustained_gbps == steady_gbps`): Tier 3 scenarios (`id_1m`, `id_4b_333`) run a complete `256`-batch epoch (`65,536` packets, including `1` once-per-65,536-symbol epoch rebase), whereas Tier 2 (`tier2_lt65k`) sweeps the Tier-2 coordinate range (`255 / 255 / 252 / 240 / 192` batches for `K = 128 / 256 / 1,024 / 4,096 / 16,384` with `0` rebases). Reporting the full-epoch rate rather than intra-epoch cache-served medians gives an honest capacity-planning ceiling, while per-batch latency distributions (`batch_p50 / batch_p99 / batch_max`) expose the periodic epoch-rebase spike explicitly (and Wave-D `F3-Alt` `incremental_epoch_rebase` in [§7.4](#74-wave-d--round-2-r2-2a-enc-surgical-feature-benchmarks) cuts that `batch_max` cliff by **33.1×–165.7×**; note `rebase_us == cold_first_batch_us` measures the cold first 256-packet batch including initial rebase). At `K = 1,024`, full-run throughput scales cleanly from `14.83 GB/s` at coordinate `1,024` (Tier 2, `252` batches, `0` rebases) to `17.76 → 17.75 GB/s` at `1M` and `4,000,000,333` (`256` batches, `1` rebase, `AVX-512+GFNI`). At `K = 128`, starts `256 / 1M / 4B+333` measure `20.22 / 17.12 / 22.66 GB/s`:

**Horizon Sweep at `K = 1,024`, `S = 1,408 B`, 1 Core (Full-Run Sustained Sender GB/s; `tier2_lt65k` runs `252` batches / `0` rebases, Tier 3 runs `256` batches / `1` rebase):**

| Starting Coordinate | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|
| `tier2_lt65k` (`coord = 1,024`) | **14.83** | 11.91 | 12.20 | 8.12 | 4.18 | 3.68 |
| `id_1m` (`coord = 1,000,000`) | **17.76** | 13.51 | 12.58 | 8.09 | 4.27 | 3.82 |
| `id_4b_333` (`coord = 4,000,000,333`) | **17.75** | 13.52 | 12.58 | 8.09 | 4.27 | 3.82 |

**Diode Sender `id_4b_333` Across `K = 128..16,384` (1 Core, Complete-Epoch `epoch_payload_gbps` & 256-Packet Batch Latency):**

| `K` | `AVX-512+GFNI` (`1,408 B`) | `AVX-512` (`1,408 B`) | `AVX2+GFNI` (`1,408 B`) | `AVX2` (`1,408 B`) | `AVX-128` (`1,408 B`) | `SSSE3` (`1,408 B`) | `AVX-512+GFNI` Setup / Cold 1st Batch (`rebase_us`) | `AVX-512+GFNI` Batch `p50 / p99 / max` | `AVX-512+GFNI` (`64 KiB`) | `AVX2` (`64 KiB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | **22.66** | 18.55 | 16.15 | 11.31 | 5.62 | 5.03 | `5.4 / 35.2 us` | `16.0 / 17.4 / 26.5 us` | **19.23** | 10.52 |
| 256 | **21.61** | 16.62 | 15.79 | 10.30 | 4.89 | 4.40 | `12.8 / 56.9 us` | `16.8 / 18.7 / 38.2 us` | **10.74** | 6.12 |
| 1,024 | **17.75** | 13.52 | 12.58 | 8.09 | 4.27 | 3.82 | `80.7 / 165.2 us` | `14.6 / 36.3 / 149.5 us` | **6.43** | 4.74 |
| 4,096 | **14.41** | 11.23 | 9.69 | 6.44 | 3.60 | 3.24 | `400.7 / 725.0 us` | `4.9 / 111.0 / 687.3 us` | **5.26** | 3.86 |
| 16,384 | **5.91** | 5.35 | 4.52 | 3.50 | 2.47 | 2.26 | `5,379 / 4,923 us` | `4.7 / 1,207 / 5,242 us` | **4.19** | 2.60 |

### 2.2 Optical-Diode Receiver Corner-Case Matrix (1 Core, `S = 1,408 B`, `AVX-512+GFNI`)

All 13 verified boundary and late-join scenarios from [`results/serval_diode.csv`](results/serval_diode.csv) — including **non-power-of-two `K = 1,000`**, Tier 1→2 (`255/256`), Tier 2→3 (`65,535/65,536`), intra-epoch late-join (`0% / 5% / 50%` drop & mixed source+repair), mid-epoch (`+32K`), 2-epoch boundary straddles (`0xFFFF0000`), and 1-packet clipped 2-epoch straddles (`clip1_two_ep_4b`):

| Receiver Scenario | Description | `K = 128` | `K = 256` | `K = 1,000` (non-pow2) | `K = 1,024` | `K = 4,096` | `K = 16,384` |
|---|---|---:|---:|---:|---:|---:|---:|
| `t1_t2_255_256` | Straddles Tier 1/2 (`255→256`) | **6.12** | — | — | — | — | — |
| `t2_t3_65536` | Straddles Tier 2/3 (`65,535→65,536`) | **5.71** | **5.41** | **4.19** | **4.37** | **2.68** | **1.96** |
| `intra_ep_1m_lj0` | Late-join @ `1M`, contiguous (`0%` drop) | **9.97** | **9.70** | **6.26** | **7.86** | **6.69** | **3.17** |
| `intra_ep_1m_lj5` | Late-join @ `1M`, `5%` random drop | **5.97** | **5.98** | **4.80** | **5.16** | **3.32** | **2.20** |
| `intra_ep_1m_lj50` | Late-join @ `1M`, `50%` random drop | **5.49** | **5.53** | **4.22** | **3.81** | **2.93** | **1.91** |
| `intra_ep_1m_mix50` | 50% sources + 50% repairs @ `1M` | **4.63** | **5.46** | **4.31** | **4.42** | **2.83** | **1.53** |
| `intra_ep_4b_lj0` | Late-join @ `4B`, contiguous (`0%` drop) | **10.05** | **10.15** | **6.41** | **8.13** | **4.57** | **2.54** |
| `intra_ep_4b_lj5` | Late-join @ `4B`, `5%` random drop | **5.84** | **5.92** | **4.84** | **5.17** | **3.52** | **2.16** |
| `intra_ep_4b_lj50` | Late-join @ `4B`, `50%` random drop | **4.76** | **5.44** | **4.26** | **4.53** | **2.64** | **1.83** |
| `intra_ep_4b_mix50` | 50% sources + 50% repairs @ `4B` | **4.22** | **5.49** | **4.34** | **4.45** | **2.43** | **1.70** |
| `mid_ep_32k_4b` | Mid-epoch (`+32K` offset) @ `4B` | **5.21** | **4.98** | **3.99** | **3.73** | **2.83** | **1.92** |
| `two_ep_ffff0000` | Bernoulli 50% straddle across `0xFFFF0000` (`501/523` at `K = 1K`) | **4.92** | **4.05** | **3.79** | **3.35** | **2.53** | **1.68** |
| `clip1_two_ep_4b` | `1` packet before `0xFFFF0000`, `K−1` after @ `4B` | **4.30** | **4.58** | **3.73** | **3.37** | **3.18** | **1.75** |

**Multi-ISA Diode Receiver Throughput (`K = 1,024`, `S = 1,408 B`, 1 Core, GB/s):**

| Receiver Scenario | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|
| `t2_t3_65536` | **4.37** | 3.25 | 3.38 | 2.12 | 1.24 | 1.11 |
| `intra_ep_4b_lj50` | **4.53** | 3.06 | 3.10 | 1.91 | 1.12 | 0.99 |
| `mid_ep_32k_4b` | **3.73** | 2.58 | 2.62 | 1.63 | 0.94 | 0.83 |
| `two_ep_ffff0000` | **3.35** | 2.41 | 2.45 | 1.62 | 0.98 | 0.86 |
| `clip1_two_ep_4b` | **3.37** | 2.54 | 2.57 | 1.63 | 0.97 | 0.86 |

### 2.3 64-Core Threadripper Optical-Diode Aggregate Throughput (`multi_stream`, `id ≈ 4B`, All 6 ISAs Full-Epoch)

All 6 x86-64 ISAs ran uniform `--full` 64-core sweeps (`256` batches / `65,536` packets per worker = `16,384` aggregate batches per timed epoch, `cpus=0-63`), reporting honest all-worker complete-epoch sustained throughput (`epoch_payload_gbps`):

| `K` | Sender `4B` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Sender `4B` (`1,408 B`) `AVX2 / AVX-128 / SSSE3` | Receiver `4B LJ50` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Receiver `2-Ep 0xFFFF0000` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Sender `4B` (`64 KiB`, `512+GFNI`) | Receiver `LJ50 / 2-Ep` (`64 KiB`, `512+GFNI`) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **815.32** / 543.64 / 565.85 | 382.43 / 225.02 / 204.94 | **153.91** / 118.06 / 118.05 | **162.14** / 129.03 / 129.48 | **27.24** | **44.99 / 43.40** |
| 256 | **768.48** / 636.80 / 597.91 | 413.98 / 229.63 / 206.11 | **180.15** / 150.84 / 153.78 | **158.42** / 118.76 / 127.61 | **26.96** | **35.69 / 35.15** |
| 1,024 | **405.68** / 381.42 / 362.12 | 282.10 / 192.81 / 173.87 | **62.85** / 60.12 / 55.63 | 52.94 / **54.26** / 50.91 | **19.47** | **23.04 / 22.10** |
| 4,096 | 32.23 / 32.87 / **33.50** | 32.94 / 31.61 / 29.40 | **6.93** / 6.80 / 6.56 | **6.93** / 6.75 / 6.33 | **14.38** | **8.62 / 8.45** |
| 16,384 | 16.74 / 16.60 / **17.29** | 17.26 / 16.19 / 16.16 | **4.25** / 4.23 / 3.80 | 4.20 / **4.25** / 3.53 | **11.60*** | **4.97 / 5.01*** |

*At `K = 16,384, S = 64 KiB` (1 GiB/block), the 64T diode benchmark shares a read-only input buffer (`shared_src`) across worker streams (`sustained = 11.60 GB/s`).*

At `K = 1,024` (`S = 1,408 B`, 64T), complete-epoch aggregate diode sender throughput scales monotonically across **all 6 x86-64 ISAs**: **405.68 GB/s** (`AVX-512+GFNI`), **381.42 GB/s** (`AVX-512`), **362.12 GB/s** (`AVX2+GFNI`), **282.10 GB/s** (`AVX2`), **192.81 GB/s** (`AVX-128`), and **173.87 GB/s** (`SSSE3`), with peak small-block aggregate rates reaching **815.32 GB/s** at `K = 128` and **768.48 GB/s** at `K = 256` (`AVX-512+GFNI`). On the receiver side (`K = 1,024, 1,408 B`, 64T), `LJ50` reaches **62.85 / 60.12 / 55.63 / 47.57 / 35.85 / 34.82 GB/s** and `2-Ep 0xFFFF0000` reaches **52.94 / 54.26 / 50.91 / 43.09 / 31.99 / 31.27 GB/s** across the 6 ISAs. At `K = 4,096..16,384`, 64 concurrent streams exceed total L3 capacity (256 MiB) and converge across ISAs at host memory-bandwidth limits (`29.40–33.50 GB/s` at `K = 4,096`, `16.16–17.29 GB/s` at `K = 16,384`).

### 2.4 Sequential `emit_repair_batch` vs. Single-Packet `emit_repair` & Random-ID Emission Guidance

> **Critical API Usage Guidance:** Under the default `FountainCachePolicy::Full` policy, Serval's Mode 1 encoder automatically promotes sequential single-packet **`emit_repair(0, 1, 2, ...)`** into its persistent `dfs_dual_` right-sibling DFS leaf cache (`min(256, T)` rows per leaf: `256` rows for `K ≥ 256`, `64` rows for `K = 64`) across Tier 2 and Tier 3 (`T ≥ 32`, `single_emit_cache_rows > 0`; under `FountainCachePolicy::NoDfs`, epoch 0 borrows `epoch_dual_` for `512 ≤ T ≤ 32,768`), matching advancing **`emit_repair_batch(256)`** across **every `K`, `S`, and horizon** — including `K = 16,384, S = 64 KiB, 1B` (**`6.180 us/sym` / `10.60 GB/s`** `seq_single` vs. **`6.435 us/sym` / `10.18 GB/s`** `seq_batch`, **`104.1%` parity**). In [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv) (1 core `AVX-512+GFNI`, zero cross-window same-leaf hits; all 26/26 rows `verified = 1`), sequential single-packet `emit_repair()` achieves **`93.0%–110.9%` parity** with advancing `emit_repair_batch(256)` across all Tier 2/3 `1,408 B` rows — **`14.33–17.45 GB/s`** (`0.081–0.098 us/sym`) at `K = 1,024`, **`10.54–11.42 GB/s`** (`0.123–0.134 us/sym`) at `K = 4,096`, and **`11.96–12.10 GB/s`** (`0.116–0.118 us/sym`) at `K = 16,384` — and **`87.7%–113.1%` parity** across all Tier 2/3 `64 KiB` rows (`6.33–10.60 GB/s` at `K = 1,024..16,384`, `15.13–15.38 GB/s` at `K = 64`).
>
> Conversely, **isolated scattered random-ID `emit_repair()`** calls (`rand_single_*`, executed on a cleanly reset encoder with `dfs_valid_ == false` so both `cache_plane_` and `dfs_dual_` miss on every call) pay a full per-call subcoset evaluation: **`15.30–16.25 us/sym`** (`0.087–0.092 GB/s`) at `K = 1,024`, **`68.73–81.08 us/sym`** (`0.017–0.021 GB/s`) at `K = 4,096`, and **`198.5–368.3 us/sym`** (`0.0038–0.0071 GB/s`) at `K = 16,384` for `S = 1,408 B` (`2.37–38.66 ms/sym` for `S = 64 KiB`). For workloads that require frequent isolated random-ID queries, opt-in **`FountainRandomRepairIndex` (`F2-A`, §7.4)** in **`Fast` mode** accelerates single-core random lookups over its canonical cold/warm baseline by **`5.2×–46.8×` cold** (`49.0 / 112.2 / 259.5 us` at `K = 4K / 16K / 64K`) and **`4.4×–49.8×` warm** (`35.7 / 80.2 / 222.2 us`).
> - **Optical diodes / multicast carousels / bulk transfer:** Generate monotonically increasing `repair_id` values (`0, 1, 2, ...`) using **either `emit_repair_batch` (`count >= 16`, ideally `256`) or sequential `emit_repair()`** — prefer **`emit_repair_batch`** for multi-threaded single-block emission or peak Tier-1 (`K ≤ 128`: `25.51` vs. `13.10 GB/s` at `K = 64, 1,408 B`; `20.53` vs. `12.89 GB/s` at `64 KiB`) throughput, and enable `FountainConfig::incremental_epoch_rebase = true` (`F3-Alt`, §7.4) when strict worst-batch pacing across epoch boundaries matters.
> - **Selective-NACK retransmission of arbitrary non-contiguous ID lists:** Use **`emit_repair_set`** so the encoder groups targets into shared `w^1` micro-cosets and automatically switches to transposed sparse evaluation when targets are scattered.
> - **Why `repair_gen` 16-leaf windows differ from `diode` full-run rates:** In [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv), each timed sample sums **`16` consecutive fresh leaves** (`4,096` packets at `1,408 B`: `14.65 / 10.75 / 11.10 GB/s` `seq_batch` Tier 2 at `K = 1,024 / 4,096 / 16,384`) inside one epoch (no epoch rebase). In [`results/serval_diode.csv`](results/serval_diode.csv), `epoch_payload_gbps` measures a full `65,536`-packet epoch (`256` batches) **including `1` epoch rebase** in Tier 3 (`17.75`, `14.41`, and `5.91 GB/s` at `id_4b_333`) and `252 / 240 / 192` batches (`0` rebases) in Tier 2 (`14.83`, `13.18`, and `7.47 GB/s` at `tier2_lt65k`), while `batch_p50 / p99 / max` isolates intra-epoch leaf/cache batch latency from the once-per-epoch rebase (`4.7 us` `p50` vs. `5,242 us` `max` at `K = 16,384`).

---

## 3. File-Over-Time Streaming Delivery & Progressive Mode 2 ("CauchyCaterpillar Mode")

Real protocols rarely hold an entire file in RAM and encode/decode it in a single synchronous call. This section separates **encoder setup & online `ctz` IFFT latency**, **pure per-symbol repair emission ceiling**, **realistic file-recovery loss patterns**, and **progressive Mode 2 per-operation latency (`p50 / p99 / p99.9 us`)** against `Wirehair`, `RaptorQ`, `CauchyCaterpillar`, and `Siamese`.

### 3.1 Mode 1 Encoder Setup Latency & Online `ctz` IFFT Time-to-First-Repair (TTFR, 1 Core)

With Serval's online streaming API (`add_source_packet` + `finalize_source`), incremental `ctz`-butterfly `IFFT_0` work overlaps with packet arrival, cutting **post-last-source Time-to-First-Repair (TTFR)** by **`2.22×–6.83×`** (`1,408 B`) and **`1.56×–2.56×`** (`64 KiB`) compared to bulk time-through-first-repair (`serval_ttfr.csv` & `serval_stream_m1_setup.csv`):

**`S = 1,408 B` (1 Core, `AVX-512+GFNI` vs. `Wirehair` & `RaptorQ`):**

| `K` (File Size) | Serval Bulk Setup `p50` (GB/s) | Serval Online `add_src` `p50 / p99` | Serval Post-Last TTFR `p50` vs. Bulk TTFR (`Speedup`) | Wirehair V1 Reuse `p50` (GB/s) | Wirehair V2 Borrowed `p50` (GB/s) | RaptorQ `with_plan` `p50` (GB/s) | RaptorQ `plan_gen` (one-time) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 (90 KB) | **2.6 us** (35.30) | `0.06 / 0.75 us` | **2.0 us** (post-last TTFR; no bulk-TTFR row; `15.07 GB/s` tot) | 18.7 us (4.82) | 37.1 us (2.43) | 15.5 us (5.82) | 31.8 us |
| 256 (360 KB) | **12.8 us** (28.05) | `0.06 / 1.06 us` | **6.8 us** vs. `16.0 us` (**2.37×**) | — | — | — | — |
| 1,024 (1.44 MB) | **76.0 us** (18.97) | `0.05 / 1.20 us` | **43.7 us** vs. `100.1 us` (**2.29×**) | 325.5 us (4.43) | 538.8 us (2.68) | 313.4 us (4.60) | 664.6 us |
| 4,096 (5.77 MB) | **396.2 us** (14.56) | `0.06 / 1.22 us` | **218.3 us** vs. `483.6 us` (**2.22×**) | 1,751 us (3.29) | 2,156 us (2.68) | 1,416 us (4.07) | 2,844 us |
| 16,384 (23.1 MB) | **5,480 us** (4.21) | `0.06 / 1.30 us` | **925.1 us** vs. `6,319 us` (**6.83×**) | 15,284 us (1.51) | 14,204 us (1.62) | 10,123 us (2.28) | 14,553 us |
| 65,536 (92.3 MB) | **38,439 us** (2.40) | `0.07 / 1.16 us` | **16,020 us** (post-last TTFR; no bulk-TTFR row; `2.64 GB/s` tot) | `unsupported_K` | `unsupported_K` | `unsupported_K` | — |

**`S = 64 KiB` Bulk Files (1 Core & 64-Core Single-File Setup, `AVX-512+GFNI` vs. Competitors):**

| `K` (File Size) | Serval Bulk 1T `p50` (GB/s) | Serval Post-Last TTFR 1T `p50` vs. Bulk TTFR (`Speedup`) | Serval Bulk 64T `p50` (GB/s) | Wirehair V1 Reuse 1T `p50` (GB/s) | Wirehair V2 Borrowed 1T `p50` (GB/s) | RaptorQ `with_plan` 1T* `p50` (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 (4 MiB) | **106 us** (39.41) | **136 us** (post-last TTFR; no bulk-TTFR row) | — | 942 us (4.45) | 1,507 us (2.78) | 1,359 us (3.09) |
| 1,024 (64 MiB) | **8.09 ms** (8.29) | **6.98 ms** vs. `10.86 ms` (**1.56×**) | **1.62 ms** (41.52) | 25.56 ms (2.63) | 33.41 ms (2.01) | 62.37 ms (1.08) |
| 4,096 (256 MiB) | **40.96 ms** (6.55) | **31.25 ms** vs. `51.46 ms` (**1.65×**) | **6.63 ms** (40.47) | 115.19 ms (2.33) | 141.11 ms (1.90) | 293.34 ms (0.92) |
| 16,384 (1 GiB) | **233.24 ms** (4.60) | **130.71 ms** vs. `273.45 ms` (**2.09×**) | **61.46 ms** (17.47) | 528.46 ms (2.03) | 550.56 ms (1.95) | 1,315.1 ms (0.82) |
| 65,536 (4 GiB) | **1,202.1 ms** (3.57) | **626.91 ms** (post-last TTFR; no bulk-TTFR row) | **369.49 ms** (11.62) | `unsupported_K` | `unsupported_K` | `unsupported_K` |

*Methodology note: Column 2 (`serval_stream_m1_setup.csv`) times `encode_block` setup alone, whereas TTFR speedups (`serval_ttfr.csv`, `K = 256..16,384`) include emitting the first repair packet `emit_repair(0)` on both the online post-last path and the bulk path (`bulk_ttfr_p50` shown alongside). RaptorQ `S = 64 KiB` uses `T = 65,528 B` (`Al = 8`). On `AVX2` (1T), Serval online TTFR speedup is `2.71×–3.76×` (`1,408 B`) and `1.92×–3.24×` (`64 KiB`).*

### 3.2 Pure Per-Symbol Repair Emission Ceiling (1 Core, `AVX-512+GFNI`)

Once setup finishes, how fast can each codec emit fresh repair symbols across Tier 1, Tier 2, Tier 3, and the `1B` horizon? Below we compare all three Serval advancing/scattered modes from [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv) (1 core `AVX-512+GFNI`, zero cross-window same-leaf hits; clean-reset `rand_single`) directly against `Wirehair V1/V2` and `RaptorQ` (`results/competitors/competitor_streaming_file.csv`):

| `K` | `S` | Horizon / Tier | Serval Advancing Seq `emit_repair_batch` (`us/sym` / `Mpps` / `GB/s`) | Serval Advancing Seq Single `emit_repair` (1 call/pkt, `us/sym` / `Mpps` / `GB/s`) | Serval Isolated Random `emit_repair` (`us/sym` / `GB/s`) | Wirehair V1 Consecutive* (`us/sym` / `Mpps` / `GB/s`) | Wirehair V2 Consecutive* (`us/sym` / `Mpps` / `GB/s`) | RaptorQ Consecutive* (`us/sym` / `Mpps` / `GB/s`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | Tier 1 (`GF(2^8)`) | **0.055 us** / **18.12** / **25.51** | 0.107 us / 9.30 / 13.10 | 1.15 us / 1.221 | 0.088 us / 11.39 / 16.04 | 0.109 us / 9.16 / 12.89 | 0.159 us / 6.31 / 8.88 |
| 1,024 | 1,408 B | Tier 2 (`GF(2^16)`) | **0.096 us** / **10.41** / **14.65** | 0.098 us / 10.18 / 14.33 | 16.25 us / 0.087 | 0.113 us / 8.84 / 12.44 | 0.133 us / 7.50 / 10.55 | 0.198 us / 5.06 / 7.12 |
| 1,024 | 1,408 B | Tier 3 (`131K`*) | **0.078 us** / **12.82** / **18.05** | 0.081 us / 12.39 / 17.45 | 15.30 us / 0.092 | 0.103 us / 9.66 / 13.61 | 0.126 us / 7.91 / 11.14 | 0.183 us / 5.47 / 7.70 |
| 1,024 | 1,408 B | Horizon `1B` | **0.078 us** / **12.83** / **18.07** | 0.081 us / 12.38 / 17.44 | 15.70 us / 0.090 | 0.108 us / 9.25 / 13.03 | 0.128 us / 7.84 / 11.04 | `unsupported_horizon` |
| 4,096 | 1,408 B | Tier 2 (`GF(2^16)`) | **0.131 us** / **7.64** / **10.75** | 0.134 us / 7.49 / 10.54 | 81.08 us / 0.017 | 0.132 us / 7.57 / 10.66 | 0.136 us / 7.36 / 10.37 | 0.207 us / 4.83 / 6.80 |
| 16,384 | 1,408 B | Tier 2 (`GF(2^16)`) | 0.127 us / 7.88 / 11.10 | **0.118 us** / **8.50** / **11.96** | 368.28 us / 0.0038 | 0.154 us / 6.48 / 9.12 | 0.158 us / 6.35 / 8.94 | 0.247 us / 4.05 / 5.70 |
| 1,024 | 64 KiB | Tier 2 (`GF(2^16)`) | 10.38 us / 0.096 / 6.31 | 10.35 us / 0.097 / 6.33 | 2,374 us / 0.028 | **9.12 us** / **0.110** / **7.19** | 10.43 us / 0.096 / 6.28 | 12.60 us / 0.079 / 5.20 |
| 1,024 | 64 KiB | Horizon `1B` | 9.90 us / 0.101 / 6.62 | 10.03 us / 0.100 / 6.53 | 2,766 us / 0.024 | **8.06 us** / **0.124** / **8.13** | 9.37 us / 0.107 / 6.99 | `unsupported_horizon` |
| 4,096 | 64 KiB | Tier 2 (`GF(2^16)`) | **8.71 us** / **0.115** / **7.52** | 9.30 us / 0.107 / 7.05 | 9,163 us / 0.0072 | 12.47 us / 0.080 / 5.25 | 12.53 us / 0.080 / 5.23 | 13.70 us / 0.073 / 4.78 |

*\*Starting-offset, window-advance & random-ID note: Serval `serval_stream_m1_repair_gen.csv` measures windows of `fresh_count = 4,096` packets (`16` leaves of `256` for `K ≥ 256`; `64` leaves of `64` for `K = 64` Tier 2/3) at `1,408 B`, `fresh_count = 1,024` packets (`4` leaves of `256` for `K ≥ 256`; `16` leaves of `64` for `K = 64` Tier 2/3) at `64 KiB`, and `fresh_count = 192` packets (`3` blocks of `64`) for `K = 64` Tier 1 (`[64..255]`). Recorded `start_coord` is each row's exact initial sequential window start (`64` for Tier 1; `512 / 1,280 / 4,352 / 16,640` for Tier 2 `K = 64 / 1K / 4K / 16K`; `131,328` inside Tier 3 epoch `2`; `1,000,000,000` inside epoch `15,258`), and Tier 2/3 warmups and timed samples advance by `fresh_count` across `[stream_lo, stream_hi)` (wrapping to `stream_lo` inside the same epoch; zero same-leaf hits carried across windows). For `rand_single_*` (`M_rand = 64` at `1,408 B`, `16` at `64 KiB`), the encoder is reset cleanly (`dfs_valid_ == false`) and adjacent draws always land in distinct `T`-blocks. All `26/26` rows pass full-window `memcmp` plus uncached single-packet leaf cross-checks (`verified = 1`). Competitor columns replay fixed starting IDs (`64`, `T`, `131,072`, `1,000,000,000`) on every repetition (`emit_symbol`); `competitor_streaming_file.csv` also archives `25` scattered-ID `emit_symbol_random` rows where Wirehair V1/V2 measure `0.085–0.149 us/sym` (`9.43–16.60 GB/s`) and RaptorQ measures `0.25–0.39 us/sym` (`3.57–5.60 GB/s`) at `1,408 B, K = 1,024..16,384`.*

**Takeaway:** Under the default `Full` cache policy (and on epoch 0 under `NoDfs` for `512 ≤ T ≤ 32,768`), automatic sequential `dfs_dual_` promotion lets Serval's **single-packet `emit_repair()` (1 call/pkt)** match advancing `emit_repair_batch(256)` across all Tier 2 and Tier 3 sizes (`93.0%–110.9%` parity at `1,408 B`, `87.7%–113.1%` at `64 KiB`, including `K = 16,384, 64 KiB, 1B` at **`10.60 GB/s`** `seq_single` vs. `10.18 GB/s` `seq_batch`). At **`1,408 B, K = 1,024`**, `seq_single` (`14.33–17.45 GB/s`) beats Wirehair V1/V2 (`10.55–13.61 GB/s`) by **`1.15×–1.58×`** and RaptorQ (`7.12–7.70 GB/s`) by **`2.01×–2.27×`**, while `seq_batch` (`14.65–18.07 GB/s`) beats Wirehair V1/V2 by **`1.18×–1.64×`** and RaptorQ by **`2.06×–2.34×`**, holding `17.44 / 18.07 GB/s` out to `1B`. At **`1,408 B, K = 4,096..16,384`**, `seq_batch` (`10.75–11.10 GB/s`) beats Wirehair V1/V2 (`8.94–10.66 GB/s`) and RaptorQ (`5.70–6.80 GB/s`), and at `K = 16,384` `seq_single` reaches `11.96 GB/s`. At **`64 KiB`**, Wirehair V1 (`7.19 / 8.13 GB/s`) leads consecutive repair emission at `K = 1,024` (vs. Serval `6.31–6.62 GB/s`), while Serval leads at **`K = 4,096`** (`7.52 / 7.05` vs. Wirehair `5.25 / 5.23 GB/s`, RaptorQ `4.78 GB/s`) and holds `7.65–10.60 GB/s` at `K = 16,384`. For Tier 1 (`K = 64`), use `emit_repair_batch` (`25.51 GB/s` at `1,408 B`, `20.53 GB/s` at `64 KiB`) rather than `seq_single` (`13.10 / 12.89 GB/s`). For **isolated scattered random-ID** emission, Wirehair V1/V2 stay at `0.085–0.149 us/sym` (`emit_symbol_random`) whereas Serval's canonical `emit_repair()` pays `15.3–368 us/sym` (`F2-A` `FountainRandomRepairIndex` in `Fast` mode cuts this to `35.7–112.2 us/sym` at `K = 4K..16K` and `222.2–259.5 us/sym` vs. `11.1–12.2 ms` canonical at `K = 64K`, §7.4); pass NACK lists to `emit_repair_set` whenever batching is possible.

### 3.3 Real-World Loss-Pattern File Recovery (1 Core, `S = 1,408 B` & `64 KiB`)

Effective payload decode goodput (`GB/s`, higher is better) across 6 realistic network loss patterns (`serval_stream_m1_recovery.csv` vs. `competitor_streaming_file.csv`; all erasure counts matched exactly across codecs, including `e_0 = 205` on `Burst 20%` at `K = 1,024`):

| `K`, `S` | Loss Pattern | Serval (`AVX-512+GFNI`) | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ (`cberner`) | Winner |
|---|---|---:|---:|---:|---:|---|
| `1,024`, `1,408 B` | Random `1%` | **17.16 GB/s** (`84.0 us`) | 1.73 (`833.6 us`) | 2.52 (`571.3 us`) | 1.36 (`1,061 us`) | **Serval (6.8×–12.6×)** |
| `1,024`, `1,408 B` | Random `5%` | **10.94 GB/s** (`131.8 us`) | 1.71 (`841.1 us`) | 2.51 (`575.0 us`) | 1.35 (`1,070 us`) | **Serval (4.4×–8.1×)** |
| `1,024`, `1,408 B` | Burst `20%` | **7.44 GB/s** (`193.7 us`) | 1.67 (`861.1 us`) | 2.39 (`602.7 us`) | 1.33 (`1,083 us`) | **Serval (3.1×–5.6×)** |
| `1,024`, `1,408 B` | Random `50%` | **5.52 GB/s** (`261.4 us`) | 1.62 (`889.0 us`) | 2.32 (`621.4 us`) | 1.24 (`1,164 us`) | **Serval (2.4×–4.5×)** |
| `1,024`, `1,408 B` | Random `99%` | 1.38 (`1,043 us`) | 1.57 (`917.4 us`) | **2.04 GB/s** (`708.3 us`) | 1.19 (`1,208 us`) | **Wirehair V2 (1.5×)** |
| `1,024`, `1,408 B` | Late-Join `100% @ 1B` | **5.40 GB/s** (`266.8 us`) | 1.55 (`929.7 us`) | 1.98 (`729.2 us`) | `unsupported_horizon` | **Serval (2.7×–3.5×)** |
| `4,096`, `1,408 B` | Random `1%` | **10.57 GB/s** (`545.7 us`) | 1.50 (`3,836 us`) | 2.30 (`2,508 us`) | 1.18 (`4,888 us`) | **Serval (4.6×–9.0×)** |
| `4,096`, `1,408 B` | Random `5%` | **7.19 GB/s** (`802.0 us`) | 1.45 (`3,964 us`) | 2.27 (`2,543 us`) | 1.17 (`4,925 us`) | **Serval (3.2×–6.1×)** |
| `4,096`, `1,408 B` | Burst `20%` | **6.19 GB/s** (`931.3 us`) | 1.43 (`4,038 us`) | 2.28 (`2,533 us`) | 1.16 (`4,952 us`) | **Serval (2.7×–5.3×)** |
| `4,096`, `1,408 B` | Random `50%` | **3.96 GB/s** (`1,457 us`) | 1.37 (`4,214 us`) | 2.13 (`2,703 us`) | 1.10 (`5,246 us`) | **Serval (1.9×–3.6×)** |
| `4,096`, `1,408 B` | Random `99%` | 0.94 (`6.16 ms`) | 1.32 (`4.36 ms`) | **1.91 GB/s** (`3.01 ms`) | 1.01 (`5.73 ms`) | **Wirehair V2 (2.0×)** |
| `4,096`, `1,408 B` | Late-Join `100% @ 1B` | **4.02 GB/s** (`1,434 us`) | 1.32 (`4,382 us`) | 1.91 (`3,026 us`) | `unsupported_horizon` | **Serval (2.1×–3.1×)** |
| `16,384`, `1,408 B` | Random `1%` | **4.04 GB/s** (`5.71 ms`) | 0.92 (`25.02 ms`) | 1.18 (`19.59 ms`) | 0.69 (`33.42 ms`) | **Serval (3.4×–5.9×)** |
| `16,384`, `1,408 B` | Random `50%` | **2.18 GB/s** (`10.60 ms`) | 0.76 (`30.40 ms`) | 1.14 (`20.28 ms`) | 0.63 (`36.81 ms`) | **Serval (1.9×–3.5×)** |
| `16,384`, `1,408 B` | Random `99%` | 0.57 (`40.82 ms`) | 0.79 (`29.33 ms`) | **1.11 GB/s** (`20.79 ms`) | 0.58 (`39.83 ms`) | **Wirehair V2 (2.0×)** |
| `16,384`, `1,408 B` | Late-Join `100% @ 1B` | **2.23 GB/s** (`10.35 ms`) | 0.79 (`29.18 ms`) | 1.12 (`20.51 ms`) | `unsupported_horizon` | **Serval (2.0×–2.8×)** |
| `1,024`, `64 KiB` | Random `5%` | **6.39 GB/s** (`10.51 ms`) | 1.29 (`52.16 ms`) | 1.26 (`53.43 ms`) | 0.94 (`71.30 ms`) | **Serval (5.0×–6.8×)** |
| `1,024`, `64 KiB` | Random `50%` | **4.17 GB/s** (`16.08 ms`) | 1.19 (`56.57 ms`) | 1.09 (`61.30 ms`) | 0.87 (`77.31 ms`) | **Serval (3.5×–4.8×)** |
| `1,024`, `64 KiB` | Late-Join `100% @ 1B` | **5.02 GB/s** (`13.36 ms`) | 1.13 (`59.59 ms`) | 1.06 (`63.40 ms`) | `unsupported_horizon` | **Serval (4.5×–4.7×)** |
| `4,096`, `64 KiB` | Random `50%` | **3.15 GB/s** (`85.26 ms`) | 1.08 (`248.0 ms`) | 1.13 (`237.8 ms`) | 0.79 (`338.3 ms`) | **Serval (2.8×–4.0×)** |
| `4,096`, `64 KiB` | Late-Join `100% @ 1B` | **3.80 GB/s** (`70.61 ms`) | 1.01 (`266.8 ms`) | 1.03 (`261.5 ms`) | `unsupported_horizon` | **Serval (3.7×–3.8×)** |

**Why Serval shines at `1%–50%` and `late_join_1B`, while Wirehair wins at `99%` scattered random loss (`1,408 B`):**
Serval's `RegimeA_Direct`/`RegimeA_Residual` scales linearly with actual erasures (`e_0`), and `RegimeB_Dense` solves contiguous late-join blocks at `1B` with a single shifted-`GF(2^16)` FFT block (`5.40 GB/s` at `K = 1,024`). Under **99% uniformly scattered random loss** (`1,024` distinct received packets scattered over `~105,000` packet-ID positions with only ~1% density), Serval switches to `RegimeC_Sparse` binary/radix-4 subproduct trees (`O(K log^2 K)` scalar + `GF(2^32)` field work), whereas Wirehair's binary XOR LDPC graph stays roughly loss-rate invariant. Wave D (`F1-A2` radix-4 supernodes and `F1-A1` ragged dyadic top partition) boosted Serval's 1-core `99%` file-recovery throughput further (`1.38 / 0.94 / 0.57 GB/s` at `K = 1,024 / 4,096 / 16,384`, narrowing Wirehair V2's lead at `1,408 B` to `1.5×–2.0×`), while at `64 KiB` (archived in the same CSVs) Serval beats **both** Wirehair versions and RaptorQ at `K = 1,024` (**`1.63`** vs. Wirehair V1 `1.13`, V2 `1.08`, RaptorQ `0.81 GB/s`) and `K = 4,096` (**`1.09`** vs. `1.01`, `1.03`, `0.74 GB/s`). Wirehair V2 also hit `+1` extra-packet overhead on `late_join_1m` (`K = 1,024`), whereas Serval needed `0` extra packets across every single test.

### 3.4 Progressive Mode 2 Streaming ("CauchyCaterpillar Mode", 1 Core)

For interactive real-time media, games, and QUIC datagrams, what matters is per-packet `add_source_packet` ingestion latency, per-packet `emit_repair` tail latency (`p50 / p99 / p99.9 us`), and **matched first-recovery latency** on both **single-erasure (`e = 1`)** and **three-burst (`3 × e`)** loss traces (`serval_stream_m2_progressive.csv` vs. `competitor_progressive_m2.csv`, both `output_copy_mode = copy_staged`):

*Protocol notes:*
- *`add_src` and `emit_repair` `p50 / p99 / p99.9 us` are per-call latency distributions; `emit_repair` `Mpps / GB/s` uses the **same 128-repair stationary batch formula** across Serval, `CauchyCaterpillar`, and `Siamese`.*
- *Both recovery columns are **matched head-to-head across all codecs**: `e = 1` times recovery of one isolated lost packet from one covering repair; `3-Burst` times first recovery on the identical three-burst trace (`3×8` at `W = 128`, `3×16` at `W ≥ 256`).*

| Codec | `W` | `S` | `add_src` `p50 / p99 / p99.9` (`GB/s`) | `emit_repair` `p50 / p99 / p99.9` (128-Repair Batch Rate) | Matched `e = 1` Recov `p50` | Matched `3-Burst` Recov `p50` |
|---|---:|---:|---:|---:|---:|---:|
| **Serval** (`AVX-512+GFNI`, 25%) | 128 | 1,408 B | **0.03** / 0.15 / 0.19 us (`73.13`) | **0.91 / 1.11 / 2.33 us** (batch: `2.77 Mpps / 3.90 GB/s`) | **1.85 us** | 14.83 us *(3×8)* |
| **CauchyCaterpillar** (`AVX2`) | 128 | 1,408 B | 0.06 / 0.09 / **0.16 us** (`28.97`) | 2.63 / 2.66 / 4.52 us (batch: `0.38 Mpps / 0.54 GB/s`) | 2.70 us | 22.81 us *(3×8)* |
| **Siamese** (`AVX2`) | 128 | 1,408 B | 0.06 / **0.09** / 0.47 us (`14.07`) | 0.95 / 1.22 / 6.78 us (batch: `1.59 Mpps / 2.24 GB/s`) | 5.78 us | **11.97 us** *(3×8)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 256 | 1,408 B | **0.03 / 0.05 / 0.07 us** (`68.97`) | **1.03** / 1.76 / **2.17 us** (batch: `2.97 Mpps / 4.18 GB/s`) | **2.92 us** | 34.02 us *(3×16)* |
| **CauchyCaterpillar** (`AVX2`) | 256 | 1,408 B | `unsupported_W` (`max 192`) | `unsupported_W` | `unsupported_W` | `unsupported_W` |
| **Siamese** (`AVX2`) | 256 | 1,408 B | 0.06 / 0.11 / 0.55 us (`25.67`) | 1.33 / **1.65** / 8.62 us (batch: `1.17 Mpps / 1.65 GB/s`) | 11.33 us | **30.99 us** *(3×16)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 1,024 | 1,408 B | **0.03 / 0.07 / 0.09 us** (`63.03`) | **1.08 / 3.06 / 3.15 us** (batch: `0.88 Mpps / 1.24 GB/s`) | **14.93 us** | 92.56 us *(3×16)* |
| **Siamese** (`AVX2`) | 1,024 | 1,408 B | 0.06 / 0.09 / 0.54 us (`26.18`) | 2.86 / 3.49 / 31.25 us (batch: `0.40 Mpps / 0.57 GB/s`) | 48.70 us | **87.18 us** *(3×16)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 4,096 | 1,408 B | **0.04 / 0.06 / 0.08 us** (`63.11`) | **2.36 / 6.69 / 7.85 us** (batch: `0.34 Mpps / 0.48 GB/s`) | 311.04 us | **312.14 us** *(3×16)* |
| **Siamese** (`AVX2`) | 4,096 | 1,408 B | 0.16 / 0.37 / 0.65 us (`26.61`) | 12.17 / 14.06 / 165.21 us (batch: `0.09 Mpps / 0.12 GB/s`) | **230.93 us** | 358.69 us *(3×16)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 16,384 | 1,408 B | **0.12 / 0.36 / 0.39 us** (`18.69`) | **8.82 / 16.44 / 19.93 us** (batch: `0.08 Mpps / 0.11 GB/s`) | **2,062.8 us** | **1,771.5 us** *(3×16)* |
| **Siamese** (`AVX2`) | 16,384 | 1,408 B | `unsupported_W` (`max 16,000`) | `unsupported_W` | `unsupported_W` | `unsupported_W` |
| **Serval** (`AVX-512+GFNI`, 25%) | 128 | 64 KiB | **1.67 / 2.61 / 4.13 us** (`39.85`) | 57.58 / 138.29 / **139.31 us** (batch: `0.04 Mpps / 2.84 GB/s`) | **70.04 us** | **754.35 us** *(3×8)* |
| **CauchyCaterpillar** (`AVX2`) | 128 | 64 KiB | 2.50 / 13.42 / 14.28 us (`17.08`) | 105.06 / 121.75 / 188.45 us (batch: `0.009 Mpps / 0.59 GB/s`) | 263.23 us | 1,207.9 us *(3×8)* |
| **Siamese** (`AVX2`) | 128 | 64 KiB | 2.03 / 13.75 / 15.88 us (`4.64`) | **40.21** / **108.38** / 452.32 us (batch: `0.03 Mpps / 2.05 GB/s`) | 609.18 us | 948.95 us *(3×8)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 4,096 | 64 KiB | 3.12 / **3.64** / **4.57 us** (`20.72`) | **163.33 / 923.33 / 960.88 us** (batch: `0.17 GB/s`) | 22,276 us | 33,598 us *(3×16)* |
| **Siamese** (`AVX2`) | 4,096 | 64 KiB | **2.76** / 13.75 / 19.79 us (`5.76`) | 1,065.8 / 6,385.0 / 19,485 us (batch: `0.064 GB/s`) | **21,571 us** | **32,914 us** *(3×16)* |

**Key Takeaway (Like-for-Like Percentiles & Matched Recovery):** Round-2 polynomial-domain pacing + Wave-D `4B.1`/`4B.4` give Serval the lowest `emit_repair` `p50`, `p99`, AND `p99.9` at `W = 128`, `W = 1,024`, and `W = 4,096` (`1,408 B`) — with `emit_repair` `p99.9` **`2.91×–21.0×` tighter** than Siamese across `W = 128..4,096` (`2.91×` at `W = 128`, `3.96×` at `W = 256`, `9.91×` at `W = 1,024`, `21.04×` at `W = 4,096`; only at `W = 256` is Siamese's `p99` slightly tighter: `1.65` vs. `1.76 us`). On matched **single-packet (`e = 1`)** recovery at `1,408 B`, Serval is **`3.1×–3.9×` faster** than Siamese at `W = 128..1,024` (`1.85 / 2.92 / 14.93 us` vs. `5.78 / 11.33 / 48.70 us`) and `1.46×` faster than `CauchyCaterpillar` at `W = 128` (`1.85` vs. `2.70 us`), while Siamese edges out Serval on `3-Burst` first-recovery at `W = 128..1,024` (`11.97 / 30.99 / 87.18 us` vs. `14.83 / 34.02 / 92.56 us`) and on `e = 1` at `W = 4,096` (`230.93` vs. `311.04 us`, where Serval wins `3-Burst` `312.14` vs. `358.69 us`). At `W = 128, 64 KiB`, Serval wins both recovery traces (`70.04` vs. `263.23 / 609.18 us` on `e = 1`; `754.35` vs. `948.95 / 1,207.9 us` on `3-Burst`) and `emit p99.9` (`139.3` vs. `452.3 us`), while Siamese keeps lower `emit p50 / p99` (`40.21 / 108.38` vs. `57.58 / 138.29 us`).

---

## 4. Mode 1 Block Fountain vs. Competitors (`Wirehair`, `RaptorQ`, `Fecal`)

![Serval Mode 1 Multi-ISA CPU Throughput Scaling](docs/charts/mode1_isa_scaling.png)

![Mode 1 Block Fountain: Serval vs. Wirehair, RaptorQ & Fecal](docs/charts/mode1_vs_competitors.png)

### 4.1 Full Mode 1 Sweep: `K = 64..262,144`, `S = 1,408 B` & `64 KiB` (1 Core, `Enc / Dec GB/s`)

**`S = 1,408 B` (QUIC / UDP MTU Payload):**

| Loss | `K` | Serval `AVX-512+GFNI` | Serval `AVX2` | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ (`cberner`) | Fecal (`AVX2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **5%** | 64 | **27.78 / 39.47** | 14.95 / 23.68 | 4.16 / 1.58 | 2.70 / 2.40 | 5.66 / 1.81 | 26.00 / 22.27 |
| **5%** | 1,024 | **15.31 / 11.38** | 8.20 / 5.60 | 4.35 / 1.71 | 2.64 / 2.37 | 4.34 / 1.32 | 10.12 / 5.63 |
| **5%** | 4,096 | **11.67 / 7.03** | 5.90 / 3.12 | 3.25 / 1.42 | 2.53 / 2.31 | 3.88 / 1.17 | 3.34 / 1.79 |
| **5%** | 16,384 | **3.60 / 3.01** | 2.38 / 1.66 | 1.50 / 0.86 | 1.65 / 1.26 | 2.27 / 0.67 | 0.68 / 0.38 |
| **5%** | 50,000 | **2.06 / 1.65** | 1.16 / 1.05 | 0.84 / 0.59 | 0.90 / 0.69 | 0.68 / 0.39 | 0.07 / 0.05 |
| **5%** | 65,536 | **2.16 / 1.99** | 1.47 / 1.25 | `unsupported_K` | `unsupported_K` | `unsupported_K` | 0.05 / 0.04 |
| **5%** | 262,144 | **2.53 / 1.24** | 1.32 / 0.90 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 64 | **20.27 / 8.11** | 8.58 / 3.08 | 4.27 / 1.71 | 2.39 / 2.03 | 4.12 / 1.59 | 7.20 / 2.59 |
| **50%** | 1,024 | **9.89 / 5.54** | 4.88 / 2.76 | 3.69 / 1.62 | 2.38 / 2.28 | 3.29 / 1.23 | 1.57 / 0.17 |
| **50%** | 4,096 | **6.59 / 3.95** | 3.21 / 2.07 | 2.80 / 1.33 | 2.21 / 2.05 | 2.89 / 1.08 | 0.36 / 0.03 |
| **50%** | 16,384 | **2.27 / 2.18** | 1.29 / 1.25 | 1.33 / 0.75 | 1.49 / 1.17 | 1.65 / 0.60 | 0.08 / 0.002 |
| **50%** | 50,000 | **1.47 / 1.13** | 0.83 / 0.64 | 0.73 / 0.53 | 0.78 / 0.63 | 0.59 / 0.37 | `skipped_slow` |
| **50%** | 65,536 | **1.61 / 1.29** | 1.03 / 0.70 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 262,144 | **1.64 / 0.87** | 0.90 / 0.53 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 64 | 2.62 / **2.57** | 1.25 / 1.34 | 3.71 / 1.66 | 2.08 / 2.06 | 3.46 / 1.57 | **3.94** / 0.83 |
| **99%** | 1,024 | 0.99 / 1.38 | 0.43 / 0.53 | **3.20** / 1.56 | 2.10 / **2.18** | 2.44 / 1.19 | 0.80 / 0.05 |
| **99%** | 4,096 | 0.73 / 0.93 | 0.30 / 0.35 | **2.41** / 1.29 | 2.19 / **1.83** | 2.05 / 1.02 | 0.18 / 0.008 |
| **99%** | 16,384 | 0.48 / 0.57 | 0.22 / 0.23 | 1.15 / 0.81 | **1.30 / 1.21** | 1.24 / 0.58 | `skipped_slow` |
| **99%** | 50,000 | 0.29 / 0.45 | 0.14 / 0.20 | 0.63 / 0.50 | **0.69 / 0.58** | 0.49 / 0.35 | `skipped_slow` |
| **99%** | 65,536 | **0.36 / 0.42** | 0.18 / 0.18 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 262,144 | **0.22 / 0.29** | 0.11 / 0.15 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |

**`S = 64 KiB` (Bulk Storage / Tensor Chunk; RaptorQ at `65,528 B`):**

| Loss | `K` | Serval `AVX-512+GFNI` | Serval `AVX2` | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ* (`cberner`) | Fecal (`AVX2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **5%** | 64 | 21.85 / **50.59** | 10.73 / 39.63 | 4.47 / 1.84 | 2.90 / 2.49 | 3.06 / 2.67 | **22.92** / 23.96 |
| **5%** | 1,024 | **6.55 / 6.40** | 4.88 / 4.00 | 2.62 / 1.29 | 1.95 / 1.24 | 0.98 / 0.94 | 4.61 / 3.05 |
| **5%** | 4,096 | **5.36 / 5.01** | 3.35 / 2.74 | 2.28 / 1.19 | 1.87 / 1.20 | 0.85 / 0.78 | 1.52 / 1.12 |
| **5%** | 16,384 | **3.75 / 3.55** | 1.59 / 1.94 | 1.99 / 1.10 | 1.87 / 1.26 | 0.78 / 0.78 | 0.37 / 0.26 |
| **5%** | 50,000 | **2.38 / 2.09** | 1.02 / 1.15 | 1.63 / 0.97 | 1.54 / 1.09 | 0.72 / 0.71 | `skipped_slow` |
| **5%** | 65,536 | **3.12 / 2.32** | 1.19 / 1.32 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **5%** | 262,144 | **3.69 / 1.33** | 0.98 / 0.85 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 64 | **19.82 / 8.95** | 8.72 / 3.17 | 3.96 / 1.74 | 2.55 / 2.28 | 2.56 / 2.28 | 4.85 / 2.69 |
| **50%** | 1,024 | **4.63 / 4.17** | 3.23 / 2.37 | 2.14 / 1.19 | 1.67 / 1.14 | 0.89 / 0.87 | 0.68 / 0.20 |
| **50%** | 4,096 | **3.50 / 3.13** | 2.04 / 1.80 | 1.84 / 1.09 | 1.57 / 1.11 | 0.78 / 0.72 | 0.16 / 0.02 |
| **50%** | 16,384 | **2.37 / 2.71** | 1.07 / 1.43 | 1.65 / 1.01 | 1.58 / 1.16 | 0.72 / 0.73 | `skipped_slow` |
| **50%** | 50,000 | **1.74 / 1.39** | 0.74 / 0.71 | 1.35 / 0.89 | 1.31 / 1.04 | 0.66 / 0.66 | `skipped_slow` |
| **50%** | 65,536 | **2.18 / 1.51** | 0.88 / 0.78 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 262,144 | **2.14 / 1.01** | 0.72 / 0.57 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 64 | **3.39 / 4.11** | 1.47 / 1.72 | 3.35 / 1.63 | 2.37 / 2.14 | 2.36 / 2.17 | 2.77 / 0.94 |
| **99%** | 1,024 | 1.09 / **1.62** | 0.48 / 0.58 | **1.82** / 1.12 | 1.48 / 1.07 | 0.82 / 0.81 | 0.34 / 0.03 |
| **99%** | 4,096 | 0.82 / **1.11** | 0.33 / 0.38 | **1.55** / 1.01 | 1.33 / 1.02 | 0.72 / 0.67 | `skipped_slow` |
| **99%** | 16,384 | 0.59 / 0.75 | 0.25 / 0.27 | **1.40** / 0.94 | 1.35 / **1.06** | 0.67 / 0.68 | `skipped_slow` |
| **99%** | 50,000 | `skipped_slow` | `skipped_slow` | **1.16** / 0.81 | 1.12 / **0.94** | 0.60 / 0.61 | `skipped_slow` |
| **99%** | 65,536 | `skipped_slow` | `skipped_slow` | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 262,144 | `skipped_slow` | `skipped_slow` | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |

*Notes: (1) With the `RegimeA_Direct` cache-tiled stride upgrade, `K = 64, S = 64 KiB, 5%` loss decode reaches **`50.59 GB/s`** (`AVX-512+GFNI`) and **`39.63 GB/s`** (`AVX2`), surpassing `Fecal` (`23.96 GB/s`); `Fecal` edges out encode slightly on that single row (`22.92` vs. `21.85 GB/s`). (2) With Wave-D `F1-A1` ragged dyadic top partitioning, non-power-of-two `K = 50,000, S = 1,408 B, 99%` decode reaches **`0.45 GB/s`**, faster than power-of-two `K = 65,536` (`0.42 GB/s`). At `5%` and `50%` loss, `K = 65,536` remains faster than `K = 50,000` because dense shortening operates over the `T = 65,536` transform domain while delivering `0.76×` as many source bytes.*

### 4.2 Horizon Sweep (`max_packet_id` up to `4,000,000,000`, `K = 1,024`, `S = 1,408 B`, 1T)

From [`results/serval_horizon.csv`](results/serval_horizon.csv), Serval's workspace memory is independent of `max_packet_id` across 6 orders of magnitude (`2,048` → `4,000,000,000`) across **all 6 x86-64 ISAs**: sparse scattered decode stays essentially flat from `524K → 4B` (`1.504 → 1.439 GB/s` on `AVX-512+GFNI`; `0.437 → 0.429 GB/s` on `AVX-128`; `0.404 → 0.395 GB/s` on `SSSE3`), while dense 50%-loss decode steps smoothly from `5.473 GB/s` (`2,048`) and `7.399 GB/s` (`10,000`, single Tier-2 block) to `4.999 GB/s` at `4,000,000,000` on `AVX-512+GFNI`:

| Sweep | `max_packet_id` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `horizon_dense` (50% loss) | `2,048` | **5.473** | 4.173 | 4.024 | 2.647 | 1.585 | 1.473 |
| `horizon_dense` (50% loss) | `10,000` | **7.399** | 5.679 | 5.449 | 3.958 | 2.379 | 2.191 |
| `horizon_dense` (50% loss) | `100,000` (Tier 3) | **5.351** | 4.104 | 4.219 | 2.861 | 1.812 | 1.640 |
| `horizon_dense` (50% loss) | `1,000,000` | **5.425** | 4.094 | 4.110 | 2.761 | 1.744 | 1.566 |
| `horizon_dense` (50% loss) | `5,000,000` | **4.920** | 3.509 | 3.480 | 2.654 | 1.374 | 1.229 |
| `horizon_dense` (50% loss) | `1,000,000,000` | **5.343** | 3.853 | 3.745 | 2.482 | 1.525 | 1.378 |
| `horizon_dense` (50% loss) | `4,000,000,000` | **4.999** | 3.587 | 3.637 | 2.394 | 1.479 | 1.330 |
| `horizon_sparse` (scattered) | `524,288` | **1.504** | 0.940 | 1.102 | 0.650 | 0.437 | 0.404 |
| `horizon_sparse` (scattered) | `1,000,000` | **1.501** | 0.939 | 1.098 | 0.649 | 0.434 | 0.400 |
| `horizon_sparse` (scattered) | `5,000,000` | **1.500** | 0.939 | 1.095 | 0.648 | 0.436 | 0.400 |
| `horizon_sparse` (scattered) | `1,000,000,000` | **1.449** | 0.929 | 1.066 | 0.637 | 0.430 | 0.397 |
| `horizon_sparse` (scattered) | `4,000,000,000` | **1.439** | 0.914 | 1.060 | 0.635 | 0.429 | 0.395 |

Across the full `1% → 99.9%` loss sweep (`K = 1,024, S = 1,408 B, AVX-512+GFNI`), Serval smoothly degrades from **17.28 GB/s** (`1%` loss, `RegimeA_Direct`) → **10.72 GB/s** (`5%`) → **7.94 GB/s** (`10%`) → **6.59 GB/s** (`25%`) → **5.61 GB/s** (`50%`) → **2.74 GB/s** (`75%`) → **1.37 GB/s** (`90%`) → **1.38 GB/s** (`99%`) → **1.31 GB/s** (`99.9%`, `max_id = 1,013,433`).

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

In the three tables below, bold marks the fastest complete codec in each row, separately for encode and decode. The Direct SIMD Cauchy column is Serval's own encode-only reference baseline and is never bolded, even where it leads at `W = 128` (`8.79 GB/s` at `1,408 B`). Zero-copy `ptr_only` reference rates on `AVX-512+GFNI` (`1,408 B`, 10% rep) are **`9.24 / 8.43`** (`1.35 us` p99) at `W = 128`, **`6.13 / 6.20`** (`3.51 us`) at `W = 1,024`, **`3.88 / 5.12`** (`10.88 us`) at `W = 4,096`, and `1.37 / 1.73` (`26.70 us`) at `W = 16,384`.

**`S = 1,408 B`, 10% Repair / 5% Uniform Loss (`Enc / Dec GB/s`, `Emit p99 us`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct SIMD Cauchy Enc (Serval Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **8.39** / 8.31 (`1.56 us`) | 4.08 / 4.36 (`3.41 us`) | 8.79 GB/s (`0.95×`) | 6.68 / **9.67** (`1.63 us`) | 5.36 / 9.07 (`2.39 us`) | 0.42 / 0.036 (`38.39 us`) |
| 256 | **7.74 / 6.23** (`3.00 us`) | 3.21 / 3.20 (`7.88 us`) | 4.90 GB/s (**1.6×**) | — | `unsupported_W` | — |
| 1,024 | **6.11 / 6.17** (`3.55 us`) | 2.63 / 3.01 (`8.78 us`) | 1.16 GB/s (**5.25×**) | 4.13 / 5.69 (`3.86 us`) | `unsupported_W` | 0.074 / 0.0088 (`288.32 us`) |
| 4,096 | **3.82 / 4.95** (`10.88 us`) | 1.22 / 1.95 (`41.64 us`) | 0.34 GB/s (**11.2×**) | 1.41 / 2.39 (`13.69 us`) | `unsupported_W` | 0.022 / 0.0020 (`1,317 us`) |
| 16,384 | **1.77 / 1.74** (`18.61 us`) | 0.49 / 0.67 (`73.90 us`) | 0.060 GB/s* (**22.4×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0031` enc-only, `ver=0`) |

**`S = 1,408 B`, 25% Repair / 15% Uniform Loss (`Enc / Dec GB/s`, `Emit p99 us`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct SIMD Cauchy Enc (Serval Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **6.00** / 4.16 (`1.07 us`) | 2.56 / 2.21 (`3.02 us`) | 3.85 GB/s (**1.6×**) | 5.18 / **6.05** (`1.17 us`) | 2.34 / 3.64 (`2.39 us`) | 0.18 / 0.029 (`36.53 us`) |
| 256 | **6.10 / 3.40** (`1.73 us`) | 2.44 / 1.94 (`4.12 us`) | 2.06 GB/s (**3.0×**) | — | `unsupported_W` | — |
| 1,024 | **3.81 / 3.23** (`3.03 us`) | 1.67 / 1.62 (`7.19 us`) | 0.49 GB/s (**7.8×**) | 2.03 / 2.62 (`3.31 us`) | `unsupported_W` | 0.029 / 0.0057 (`287.29 us`) |
| 4,096 | **2.27 / 2.28** (`8.44 us`) | 0.69 / 0.93 (`29.14 us`) | 0.14 GB/s (**16.7×**) | 0.62 / 0.91 (`13.36 us`) | `unsupported_W` | 0.0089 / 0.0011 (`1,145 us`) |
| 16,384 | **0.89 / 0.86** (`15.12 us`) | 0.23 / 0.31 (`64.65 us`) | 0.025 GB/s* (**27.0×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |

**`S = 64 KiB` Bulk Streaming, 10% Repair / 5% Uniform Loss (`Enc / Dec GB/s`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct Cauchy Enc (Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **7.83 / 8.45** | 3.66 / 5.59 | 7.83 (**1.0×**) | 5.47 / 6.94 | 4.47 / 6.31 | 0.55 / 0.15 |
| 1,024 | **3.25** / 2.67 | 2.07 / 2.04 | 0.42 (**7.8×**) | 2.34 / **3.21** | `unsupported_W` | `skipped_slow` (`0.0491` enc-only, `ver=0`) |
| 4,096 | **2.10 / 1.42** | 1.10 / 1.10 | 0.070* (**18.1×***) | 0.78 / 1.37 | `unsupported_W` | `skipped_slow` (`0.0123` enc-only, `ver=0`) |
| 16,384 | **0.74 / 0.43** | 0.36 / 0.33 | 0.018* (**15.6×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0031` enc-only, `ver=0`) |

At `25%` repair (`S = 64 KiB`), Serval's encode speedup over Direct `O(W)` SIMD Cauchy grows to **`37.83×`** at `W = 16,384` (archived ratio on an identical full-window `cauchy_steady_slice = 256` against `0.0067 GB/s` Direct Cauchy; full-trace `encode_gbps` including ramp-up is `0.33 GB/s`), and Serval outperforms Siamese encode by **`3.16×`** at `W = 4,096` (`1.12` vs. `0.35 GB/s`).

**Major Phase-IV Mode 2 Inflection:** Combining Round-2 polynomial-domain pacing (`R2-2A-Enc-Surgical`), Wave-D `4B.1`/`4B.4` global rolling `Q_gamma`, and the `verify_wire_consistency = false` default gives Serval (`AVX-512+GFNI`, `1,408 B`) the win on **encode, decode, AND emit `p99`** at **`W = 1,024`** (`6.11 / 6.17 GB/s`, `3.55 us` vs. Siamese `4.13 / 5.69 GB/s`, `3.86 us` at 10%; `3.81 / 3.23 GB/s`, `3.03 us` vs. `2.03 / 2.62 GB/s`, `3.31 us` at 25%) and at **`W = 4,096`** (`3.82 / 4.95 GB/s`, `10.88 us` vs. `1.41 / 2.39 GB/s`, `13.69 us` at 10%). At `W = 128` (`1,408 B`), Serval now leads encode and emit `p99` (`8.39 GB/s`, `1.56 us` vs. Siamese `6.68 GB/s`, `1.63 us` and CCat `5.36 GB/s`, `2.39 us`), while Siamese (`9.67 GB/s` at 10%, `6.05 GB/s` at 25%) and CauchyCaterpillar (`9.07 GB/s` at 10%) still lead uniform-loss decode. On non-GFNI `AVX2`, Siamese retains the lead at `W = 1,024` (`4.13 / 5.69` vs. Serval `AVX2` `2.63 / 3.01 GB/s`).

*\*Methodology notes:*
- *`cauchy_steady_slice = 256` (marked `*` above): for `S = 1,408 B` at `W = 16,384` and `S = 64 KiB` at `W ≥ 4,096`, both Direct Cauchy `cauchy_enc_gbps` and `enc_speedup_vs_cauchy` compare Serval and Direct Cauchy over an identical full-window 256-source steady-state slice (`notes = cauchy_steady_slice=256`), whereas Serval's `encode_gbps` column reports full-trace goodput.*
- *Trace lengths across windows & payload sizes:* All 6 Serval ISAs (including `AVX-128`), `Siamese`, and `CauchyCaterpillar` run **identical** full trace lengths: `2,048 / 2,048 / 4,096 / 8,192 / 32,768` sources for `W = 128 / 256 / 1,024 / 4,096 / 16,384` at `1,408 B`, and `1,024 / 2,048 / 2,048 / 6,144 / 32,768` sources at `64 KiB`. Only `SWiF-Codec` uses bounded shorter traces (`512 / 1,536 / 4,608` sources at `1,408 B` plus `250`/`100`-source encode-only probes at `W = 16,384` and `W = 4,096` bursts; `256` sources at `64 KiB, W = 128` plus `250 / 110 / 50`-source 10% and `100 / 44 / 20`-source 25% encode-only probes at `W = 1,024..16,384`).

### 5.2 Contiguous Burst Recovery (`E = 32, 256, 1,024`, `S = 1,408 B`, 25% Repair, 1 Core)

Contiguous link fades (Wi-Fi roaming, LEO satellite handover, micro-bursts in datacenter fabrics) drop `E` consecutive packets at once (`E = 16` burst rows are also archived in `results/serval_stream_m2_bursts.csv`, and extreme blackouts up to `W = 16,384, E = 16,384` are measured in [§7.4](#74-wave-d--round-2-r2-2a-enc-surgical-feature-benchmarks)). `CauchyCaterpillar` stops at `W = 192` and `Siamese` has a hard compile-time cap of `E ≤ 255` simultaneous erasures (`kMaximumLossRecoveryCount = 255`):

| Burst `E` | `W` | Serval `AVX-512+GFNI` (`Enc/Dec`, `Burst Rec p50`) | Serval `AVX2` (`Enc/Dec`, `Burst Rec p50`) | Siamese (`AVX2`) (`Enc/Dec`, `Burst Rec p50`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| **32** | 128 | **7.01 / 6.63** (**29 us***) | 2.93 / 3.58 (`58 us*`) | 3.71 / 3.77 (`55 us*`) | 1.63 / 2.67 (`81 us*`) | 0.11 / 0.046 (`2,690 us*`) |
| **32** | 1,024 | **4.42 / 14.53** (**108 us**) | 1.92 / 8.16 (`272 us`) | 2.26 / 10.95 (`199 us`) | `unsupported_W` | 0.026 / 0.0046 (`53,474 us`) |
| **32** | 4,096 | **2.31 / 12.89** (**381 us**) | 0.69 / 6.39 (`1,306 us`) | 0.62 / 10.52 (`776 us`) | `unsupported_W` | `skipped_slow` (`0.0047` enc-only, `ver=0`) |
| **32** | 16,384 | **0.85 / 5.61** (**2,431 us**) | 0.23 / 3.38 (`8,030 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |
| **256** | 1,024 | **3.26 / 5.13** (**303 us***) | 1.45 / 2.36 (`715 us*`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | 0.014 / 0.0039 (`291,966 us*`) |
| **256** | 4,096 | **2.28 / 8.07** (**1,012 us**) | 0.69 / 3.71 (`2,747 us`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | `skipped_slow` (`0.0047` enc-only, `ver=0`) |
| **256** | 16,384 | **0.80 / 5.07** (**3,465 us**) | 0.23 / 2.99 (`10,046 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |
| **1,024** | 4,096 | **1.54 / 2.54** (**2,597 us***) | 0.46 / 1.01 (`6,903 us*`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | `skipped_slow` (`0.0047` enc-only, `ver=0`) |
| **1,024** | 16,384 | **0.89 / 2.91** (**11,104 us**) | 0.23 / 1.42 (`28,317 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0012` enc-only, `ver=0`) |

*\*Burst-trace & timer disclosure: At `25%` repair, the three capacity-boundary pairs marked `*` — `(W = 128, E = 32)`, `(W = 1,024, E = 256)`, and `(W = 4,096, E = 1,024)` (`notes = burst_tail_repairs_at_window_W`) — append `E` surviving tail repairs after source transmission. The other six rows run ordinary `25%` cadence with no repair-only tail. On all rows, the burst-recovery timer starts at arrival of the first surviving covering repair. With `verify_wire_consistency = false` (default) and Wave-D `4B.1`/`4B.4`, Serval beats Siamese on **encode, full-trace stream decode goodput, AND median burst recovery latency** across all shared tested `E = 32` windows at `S = 1,408 B` (`W = 128, 1,024, 4,096`: `29 / 108 / 381 us` vs. `55 / 199 / 776 us`, **`1.84×–2.04×` faster** than Siamese and **`2.82×` faster** than CauchyCaterpillar at `W = 128`; stream decode `6.63 / 14.53 / 12.89 GB/s` vs. `3.77 / 10.95 / 10.52 GB/s`; note Siamese still edges out repair emit `p99` at `W = 128, E = 32`: `1.042` vs. `1.202 us`), and is the only fast codec surviving `E = 256` (`303 us` at `W = 1,024`) and `E = 1,024` (`2,597 us` at `W = 4,096`).*

---

## 6. "Rateless Tax" Sanity Check vs. Fixed-Rate MDS (`Cheetah`, `Leopard2`, `ISA-L`)

To put rateless throughput in context against fixed-rate Reed–Solomon ceilings where `(K, R)` are frozen before encoding, we benchmarked [`catid/cheetah`](https://github.com/catid/cheetah) (the fixed-rate sister library using the same `GF(2^8) ⊂ GF(2^16) ⊂ GF(2^32)` tower) and [`catid/leopard`](https://github.com/catid/leopard) (`leo2_gfni`). Intel **`libisal`** (`isa-l`) was auto-probed at CMake configure time and is **not installed** on this host (`SERVAL_HAS_ISAL = 0`, logged as `not_installed` in [`results/competitors/fixed_rate_mds.csv`](results/competitors/fixed_rate_mds.csv)).

> **Workload-Matching Disclosure:** Fixed-rate rows (`fixed_rate_mds.csv`) encode exact `R` parity shards (`R = round(0.1K)` or `R = K`) and erase **exact `R` original shards** while keeping **all `R` parity shards** (e.g., `e_0 = 102` or `e_0 = 1,024` at `K = 1,024`). Serval's paired stochastic loss traces (`5%` and `50%` loss) erase fewer originals on average (e.g., `e_0 = 57` at `5%` and `e_0 = 507` at `50%` for `K = 1,024`, keeping the surviving originals plus `e_0` repairs). Accordingly, the side-by-side tables below serve as **operating-point reference ceilings**, not a matched-erasure-count causal attribution of pure "rateless tax."

### 6.1 Single-Core Fixed-Rate Operating Points vs. Serval Rateless (`Enc / Dec GB/s`)

In both tables below, bold compares Serval with Cheetah on the same ISA, separately for encode and decode. Leopard2 (`GFNI`) is shown for reference and is never bolded (Cheetah beats Leopard2 on every displayed §6.1 row; across the full `fixed_rate_mds.csv`, Leopard2 `leo2_gfni` leads Cheetah encode on 5 `K = 4,096` rows: `R = 410, 64 KiB` 1T `9.49` vs. `8.00 GB/s`, `R = 410, 1,408 B` 8T/32T/64T `58.20 / 184.91 / 226.04` vs. `47.21 / 152.39 / 210.55 GB/s`, and `R = 4,096, 1,408 B` 64T `29.61` vs. `20.00 GB/s`).

**`S = 1,408 B` (1 Core, `AVX-512+GFNI` & `AVX2`):**

| `K` | Fixed `(R = e_0)` vs. Serval `(Loss%, e_0)` | Serval `AVX-512+GFNI` | Cheetah `AVX-512+GFNI` | Serval / Cheetah Ratio | Leopard2 (`GFNI`) | Serval `AVX2` | Cheetah `AVX2` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | `R = 6` vs. `5% (e_0 = 1)` | 27.78 / **39.47** | **84.85** / 36.13 | `0.33×` / **`1.09×`** | 52.30 / 21.73 | 14.95 / **23.68** | **24.32** / 15.52 |
| 64 | `R = 64` vs. `50% (e_0 = 32)` | 20.27 / 8.11 | **25.49 / 23.01** | `0.80×` / `0.35×` | 18.48 / 11.86 | 8.58 / 3.08 | **9.27 / 7.93** |
| 1,024 | `R = 102` vs. `5% (e_0 = 57)` | 15.31 / 11.38 | **28.00 / 14.74** | `0.55×` / `0.77×` | 18.12 / 7.23 | 8.20 / 5.60 | **12.28 / 5.86** |
| 1,024 | `R = 1,024` vs. `50% (e_0 = 507)` | 9.89 / 5.54 | **11.08 / 10.82** | `0.89×` / `0.51×` | 8.04 / 6.08 | 4.88 / 2.76 | **5.67 / 4.92** |
| 4,096 | `R = 410` vs. `5% (e_0 = 198)` | 11.67 / 7.03 | **17.86 / 9.21** | `0.65×` / `0.76×` | 14.75 / 5.60 | 5.90 / 3.12 | **9.04 / 3.85** |
| 4,096 | `R = 4,096` vs. `50% (e_0 = 2,044)` | 6.59 / 3.95 | **10.88 / 10.74** | `0.61×` / `0.37×` | 6.82 / 5.08 | 3.21 / 2.07 | **4.54 / 3.98** |
| 16,384 | `R = 1,638` vs. `5% (e_0 = 816)` | 3.60 / 3.01 | **13.96 / 6.54** | `0.26×` / `0.46×` | 9.40 / 4.07 | 2.38 / 1.66 | **6.94 / 2.92** |
| 16,384 | `R = 16,384` vs. `50% (e_0 = 8,078)` | 2.27 / 2.18 | **6.14 / 5.29** | `0.37×` / `0.41×` | 3.62 / 2.23 | 1.29 / 1.25 | **3.18 / 2.76** |
| 50,000 | `R = 5,000` vs. `5% (e_0 = 2,453)` | 2.06 / 1.65 | **6.75 / 4.08** | `0.31×` / `0.40×` | 6.59 / 2.62 | 1.16 / 1.05 | **4.78 / 2.36** |
| 50,000 | `R = 50,000` vs. `50% (e_0 = 24,858)` | 1.47 / **1.13** | **2.75** / 1.00 | `0.53×` / **`1.13×`** | `unsupported_KR` | 0.83 / 0.64 | **1.42 / 0.85** |
| 65,536 | `R = 65,536` vs. `50% (e_0 = 32,671)` | 1.61 / 1.29 | **4.22 / 3.10** | `0.38×` / `0.41×` | `unsupported_KR` | 1.03 / 0.70 | **1.46 / 1.46** |
| 262,144 | `R = 262,144` vs. `50% (e_0 = 130,896)` | 1.64 / 0.87 | **3.46 / 3.43** | `0.47×` / `0.25×` | `unsupported_KR` | 0.90 / 0.53 | **1.01 / 1.01** |

**`S = 64 KiB` (1 Core, `AVX-512+GFNI`):**

| `K` | Fixed `(R = e_0)` vs. Serval `(Loss%, e_0)` | Serval `AVX-512+GFNI` | Cheetah `AVX-512+GFNI` | Serval / Cheetah Ratio | Leopard2 (`GFNI`) |
|---:|---|---:|---:|---:|---:|
| 64 | `R = 64` vs. `50% (e_0 = 32)` | 19.82 / 8.95 | **25.11 / 20.97** | `0.79×` / `0.43×` | 17.71 / 12.76 |
| 1,024 | `R = 102` vs. `5% (e_0 = 57)` | 6.55 / 6.40 | **13.35 / 9.46** | `0.49×` / `0.68×` | 12.88 / 7.57 |
| 1,024 | `R = 1,024` vs. `50% (e_0 = 507)` | 4.63 / 4.17 | **6.90 / 6.19** | `0.67×` / `0.67×` | 5.15 / 4.50 |
| 4,096 | `R = 4,096` vs. `50% (e_0 = 2,044)` | 3.50 / 3.13 | **7.64 / 7.21** | `0.46×` / `0.43×` | 3.88 / 3.62 |
| 16,384 | `R = 16,384` vs. `50% (e_0 = 8,078)` | 2.37 / 2.71 | **5.03 / 4.79** | `0.47×` / `0.57×` | 1.67 / 2.42 |
| 65,536 | `R = 65,536` vs. `50% (e_0 = 32,671)` | 2.18 / 1.51 | **2.70 / 2.17** | `0.81×` / `0.70×` | `unsupported_KR` |
| 262,144 | `R = 262,144` vs. `50% (e_0 = 130,896)` | **2.14** / 1.01 | 1.86 / **1.83** | **`1.15×`** / `0.55×` | `unsupported_KR` |

**Operating-Point Summary:**
- At **1:1 parity (`R = K`, vs. Serval `50%` loss)** on 1 core (`S = 1,408 B`, `K = 64, 1,024, 4,096`), Serval reaches **`60.5%–89.3%`** of Cheetah's fixed-rate encode throughput and **`35.2%–51.2%`** of Cheetah's decode throughput (`1.13×` at non-pow2 `K = 50,000`), and exceeds Cheetah on bulk `64 KiB` encode at `K = 262,144` (`2.14` vs. `1.86 GB/s`, `1.15×`).
- At **low parity (`R = 0.1K`, vs. `5%` loss)**, Cheetah leads on encode everywhere (`1.53×–3.88×` faster across `K = 64..50K`, `1,408 B`) and on decode for `K ≥ 1,024` (`1.29×–2.47×` faster; at `K = 64, 1,408 B`, Serval's `e_0`-adaptive decode hits `39.47 GB/s` vs. Cheetah `36.13 GB/s` on `e_0 = 6`).
- On **64 cores** (`K = 1,024, R = K`), Cheetah achieves **`5.39× / 3.74×`** Serval's `multi_stream` `1,408 B` throughput (`374.09 / 302.86` vs. `69.45 / 80.94 GB/s`; Leopard2 `303.33 / 92.41 GB/s`) and **`5.14× / 1.24×`** Serval's `single_stream` `64 KiB` throughput (`144.29 / 51.09` vs. `28.05 / 41.22 GB/s`). If your loss ceiling `R` is fixed up front, use `catid/cheetah`.

---

## 7. Multi-ISA Scaling, 1–64-Core Threadripper Scaling, Optimization Gains & Wave-D Features

![64-Core AMD Threadripper 9980X Scaling Across Operating Points, ISAs & Competitors](docs/charts/multicore_64t_scaling.png)

### 7.1 Complete 6-ISA SIMD Matrix + Portable C++ `scalar` Backend (1 Core, `Enc / Dec GB/s`)

Runtime CPUID dispatch automatically picks the highest-priority supported x86-64 backend per host (`serval_mode1_scaling.csv`, `serval_mode2_vs_cauchy.csv`, and `serval_scalar_portability.csv`; note that on some 64-core memory-bound points such as `64T` Mode 2 decode `89.95` vs. `82.34 GB/s` or `64T` diode sender at `K = 4,096` `33.50` vs. `32.23 GB/s`, `AVX2+GFNI` slightly exceeds `AVX-512+GFNI`). All 6 x86-64 SIMD backends ran uniform `--full` sweeps across every window and loss level — including full **128-bit (`AVX-128` / `SSSE3`) SIMD coverage at `99%` scattered loss** (`0.22 / 0.20 GB/s` at `K = 4,096`) and complete 5-window `AVX-128` Mode 2 coverage.

**Mode 1 Block Fountain — 50% Loss (`S = 1,408 B` & `64 KiB`, 1 Core):**

| `K` | `S` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | **20.27 / 8.11** | 14.28 / 4.56 | 13.93 / 6.03 | 8.58 / 3.08 | 5.22 / 1.90 | 5.01 / 1.82 | `4.0× / 4.5×` |
| 1,024 | 1,408 B | **9.89 / 5.54** | 7.77 / 4.34 | 8.11 / 4.25 | 4.88 / 2.76 | 2.91 / 1.65 | 2.72 / 1.53 | `3.6× / 3.6×` |
| 4,096 | 1,408 B | **6.59 / 3.95** | 5.20 / 3.22 | 5.01 / 3.10 | 3.21 / 2.07 | 2.09 / 1.16 | 1.92 / 1.11 | `3.4× / 3.5×` |
| 16,384 | 1,408 B | **2.27 / 2.18** | 1.98 / 1.83 | 1.93 / 1.78 | 1.29 / 1.25 | 1.21 / 0.80 | 1.12 / 0.74 | `2.0× / 3.0×` |
| 65,536 | 1,408 B | **1.61 / 1.29** | 1.40 / 1.12 | 1.36 / 1.02 | 1.03 / 0.70 | 0.93 / 0.55 | 0.88 / 0.45 | `1.8× / 2.9×` |
| 262,144 | 1,408 B | **1.64 / 0.87** | 1.43 / 0.77 | 1.20 / 0.70 | 0.90 / 0.53 | 0.86 / 0.44 | 0.81 / 0.36 | `2.0× / 2.4×` |
| 64 | 64 KiB | **19.82 / 8.95** | 14.69 / 4.97 | 13.69 / 6.50 | 8.72 / 3.17 | 5.31 / 1.92 | 5.13 / 1.84 | `3.9× / 4.9×` |
| 1,024 | 64 KiB | **4.63 / 4.17** | 4.20 / 3.64 | 4.23 / 3.44 | 3.23 / 2.37 | 2.16 / 1.53 | 2.02 / 1.33 | `2.3× / 3.1×` |
| 4,096 | 64 KiB | **3.50 / 3.13** | 3.07 / 2.75 | 2.62 / 2.66 | 2.04 / 1.80 | 1.07 / 1.12 | 1.02 / 0.98 | `3.4× / 3.2×` |
| 16,384 | 64 KiB | **2.37 / 2.71** | 2.22 / 2.32 | 1.48 / 2.25 | 1.07 / 1.43 | 1.10 / 0.84 | 1.01 / 0.77 | `2.3× / 3.5×` |
| 65,536 | 64 KiB | **2.18 / 1.51** | 1.84 / 1.40 | 1.20 / 1.21 | 0.88 / 0.78 | 0.79 / 0.62 | 0.74 / 0.53 | `3.0× / 2.9×` |
| 262,144 | 64 KiB | **2.14 / 1.01** | 1.81 / 0.92 | 0.98 / 0.82 | 0.72 / 0.57 | 0.96 / 0.47 | 0.88 / 0.41 | `2.4× / 2.4×` |

**Mode 1 Block Fountain — 99% Scattered Loss (`S = 1,408 B` & `64 KiB`, 1 Core, 128-bit Restored):**

| `K` | `S` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | **2.62 / 2.57** | 1.85 / 1.83 | 1.95 / 2.08 | 1.25 / 1.34 | 0.76 / 0.87 | 0.72 / 0.83 | `3.6× / 3.1×` |
| 1,024 | 1,408 B | **0.99 / 1.38** | 0.66 / 0.82 | 0.72 / 0.95 | 0.43 / 0.53 | 0.29 / 0.34 | 0.26 / 0.31 | `3.8× / 4.5×` |
| 4,096 | 1,408 B | **0.73 / 0.93** | 0.47 / 0.55 | 0.51 / 0.66 | 0.30 / 0.35 | 0.20 / 0.22 | 0.18 / 0.20 | `4.1× / 4.6×` |
| 16,384 | 1,408 B | **0.48 / 0.57** | 0.33 / 0.33 | 0.37 / 0.42 | 0.22 / 0.23 | 0.14 / 0.15 | 0.13 / 0.14 | `3.7× / 4.0×` |
| 50,000 | 1,408 B | **0.29 / 0.45** | 0.21 / 0.29 | 0.23 / 0.34 | 0.14 / 0.20 | 0.09 / 0.13 | 0.08 / 0.12 | `3.6× / 3.8×` |
| 65,536 | 1,408 B | **0.36 / 0.42** | 0.26 / 0.26 | 0.29 / 0.33 | 0.18 / 0.18 | 0.11 / 0.12 | 0.10 / 0.11 | `3.6× / 3.7×` |
| 262,144 | 1,408 B | **0.22 / 0.29** | 0.16 / 0.19 | 0.16 / 0.25 | 0.11 / 0.15 | 0.08 / 0.09 | 0.07 / 0.08 | `3.1× / 3.4×` |
| 64 | 64 KiB | **3.39 / 4.11** | 2.47 / 2.84 | 2.35 / 2.75 | 1.47 / 1.72 | 0.86 / 1.01 | 0.81 / 0.94 | `4.2× / 4.4×` |
| 1,024 | 64 KiB | **1.09 / 1.62** | 0.78 / 1.10 | 0.77 / 0.97 | 0.48 / 0.58 | 0.30 / 0.35 | 0.27 / 0.32 | `4.1× / 5.0×` |
| 4,096 | 64 KiB | **0.82 / 1.11** | 0.58 / 0.76 | 0.54 / 0.67 | 0.33 / 0.38 | 0.21 / 0.23 | 0.19 / 0.21 | `4.4× / 5.4×` |
| 16,384 | 64 KiB | **0.59 / 0.75** | 0.43 / 0.52 | 0.41 / 0.47 | 0.25 / 0.27 | 0.15 / 0.17 | 0.14 / 0.15 | `4.3× / 5.0×` |

**Mode 2 Sliding-Window Streaming — 25% Repair / 15% Uniform Loss (`S = 1,408 B`, 1 Core, Uniform `--full` Across All 6 ISAs):**

| `W` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | **6.00 / 4.16** | 4.18 / 3.25 | 4.30 / 3.30 | 2.56 / 2.21 | 1.29 / 1.22 | 1.16 / 1.11 | `5.2× / 3.7×` |
| 256 | **6.10 / 3.40** | 3.98 / 2.73 | 4.12 / 2.83 | 2.44 / 1.94 | 1.19 / 1.06 | 1.08 / 0.95 | `5.7× / 3.6×` |
| 1,024 | **3.81 / 3.23** | 2.81 / 2.25 | 2.79 / 2.44 | 1.67 / 1.62 | 0.84 / 0.77 | 0.74 / 0.74 | `5.2× / 4.4×` |
| 4,096 | **2.27 / 2.28** | 1.18 / 1.31 | 1.30 / 1.43 | 0.69 / 0.93 | 0.31 / 0.39 | 0.31 / 0.39 | `7.4× / 5.9×` |
| 16,384 | **0.89 / 0.86** | 0.40 / 0.43 | 0.48 / 0.45 | 0.23 / 0.31 | 0.10 / 0.12 | 0.10 / 0.12 | `8.7× / 7.1×` |

**Portable C++ `scalar` Backend (`results/serval_scalar_portability.csv`, 1 Core, 13/13 `verified = 1`):**

| Suite | Size | `S` | Operating Point | Encode (GB/s) | Decode (GB/s) | Verified |
|---|---|---:|---|---:|---:|---:|
| Mode 1 | `K = 64` | 1,408 B | `loss=5.0%_hor=0` | 0.4638 | 2.5908 | 1 |
| Mode 1 | `K = 64` | 1,408 B | `loss=50.0%_hor=0` | 0.2608 | 0.1057 | 1 |
| Mode 1 | `K = 64` | 1,408 B | `loss=99.0%_hor=0` | 0.0535 | 0.0749 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=5.0%_hor=0` | 0.3786 | 0.2125 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=50.0%_hor=0` | 0.1985 | 0.1205 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=99.0%_hor=0` | 0.0179 | 0.0187 | 1 |
| Mode 1 | `K = 64` | 64 KiB | `loss=50.0%_hor=0` | 0.3042 | 0.1188 | 1 |
| Mode 1 | `K = 1,024` | 1,408 B | `loss=50.0%_hor=1000000` | 0.0562 | 0.0665 | 1 |
| Mode 2 | `W = 128` | 1,408 B | `r=25.0%_uniform_15` | 0.1235 | 0.1399 | 1 |
| Mode 2 | `W = 128` | 1,408 B | `r=25.0%_burst_32` | 0.1136 | 0.1634 | 1 |
| Mode 2 | `W = 256` | 64 KiB | `r=10.0%_uniform_5` | 0.1478 | 0.1639 | 1 |
| Mode 2 | `W = 1,024` | 1,408 B | `r=25.0%_uniform_15` | 0.0657 | 0.0688 | 1 |
| Mode 2 | `W = 1,024` | 1,408 B | `r=25.0%_burst_256` | 0.0467 | 0.0832 | 1 |

> **ARM64 NEON Note:** Serval includes a complete `ARM64 NEON` backend (`CHEETAH_RATELESS_HAS_NEON=1`, compiled to a portable ARMv8.0-A base ASIMD + `vmull_p8` baseline by default, with `-DCHEETAH_RATELESS_NEON_TARGET_SPECIFIC=ON` available for host-specific extensions such as `+sha3`). This benchmark host is `x86_64`, so ARM64 NEON is cross-compile-verified only (no native ARM64 runtime benchmark record is included here).

### 7.2 1 → 8 → 32 → 64-Core Threadripper Scaling (`AVX-512+GFNI` vs. Competitors)

Multi-stream Mode 2 reports both `compact` (contiguous CPUs `0..T-1`) and `ccd_spread` (round-robin across CCDs at `8T` and `32T`, isolating L3-capacity effects across the 8 Zen 5 CCDs) alongside paired zero-copy `ptr_only` reference points (`*` marks `ccd_spread` at `8T`/`32T`):

| Workload / Codec | Scale Mode | Parameters | 1 Core (`Enc / Dec`) | 8 Cores (`Enc / Dec`) | 32 Cores (`Enc / Dec`) | 64 Cores (`Enc / Dec`) |
|---|---|---|---:|---:|---:|---:|
| **Serval Mode 1** (`512+GFNI`) | `multi_stream` | `K = 1K, 1,408 B, 50% (e_0 = 507)` | 8.96 / 4.97 | 26.65 / 21.39 | 56.37 / 55.67 | 69.45 / **80.94** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 1K, 64 KiB, 50%` | 4.63 / 4.17 | 9.86 / 14.62 | 39.04 / 31.72 | **28.05 / 41.22** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 4K, 64 KiB, 50%` | 3.50 / 3.13 | 6.81 / 10.27 | 15.55 / 26.58 | **16.44 / 36.14** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 16K, 64 KiB, 50%` | 2.37 / 2.71 | 5.59 / 8.36 | 11.99 / 21.48 | **12.39 / 23.00** |
| **Serval Mode 2** (`512+GFNI`, `copy_staged`) | `multi_stream` (`compact`) | `W = 1K, 1,408 B, 10%` | 6.11 / 6.17 | 34.85 / 23.68 | 113.03 / 72.93 | **154.14** / 82.34 |
| **Serval Mode 2** (`512+GFNI`, `copy_staged`) | `multi_stream` (`ccd_spread`) | `W = 1K, 1,408 B, 10%` | *(1T compact)* | **45.94 / 43.96** | 95.44 / 97.32 | *(64T compact)* |
| **Serval Mode 2** (`512+GFNI`, `ptr_only`) | `multi_stream` (`compact` / `ccd_spread`*) | `W = 1K, 1,408 B, 10%` | 6.13 / 6.20 | 46.49 / 44.47* | 93.51 / 103.98* | 147.87 / 85.93 |
| **Siamese** (`AVX2`, `copy_staged`) | `multi_stream` (`compact`) | `W = 1K, 1,408 B, 10%` | 4.13 / 5.69 | 23.76 / 31.13 | 79.87 / 102.20 | 124.65 / **134.10** |
| **Siamese** (`AVX2`, `copy_staged`) | `multi_stream` (`ccd_spread`) | `W = 1K, 1,408 B, 10%` | *(1T compact)* | 30.38 / 41.21 | 91.84 / 127.19 | *(64T compact)* |
| **Wirehair V1** (`reuse`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 3.69 / 1.63 | 23.06 / 7.84 | 80.55 / 22.48 | **130.29** / 28.91 |
| **Wirehair V2** (`borrowed`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 2.55 / 2.14 | 15.90 / 7.74 | 53.79 / 21.70 | 89.02 / 26.92 |
| **RaptorQ** (`cberner`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 3.31 / 1.23 | 16.87 / 4.31 | 51.43 / 11.87 | 55.97 / 14.82 |
| **Fecal** (`AVX2`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 1.55 / 0.17 | 11.99 / 1.28 | 38.99 / 4.45 | 50.18 / 6.74 |
| **Cheetah Fixed RS** (`R = K`) | `multi_stream` | `K = 1K, 1,408 B (e_0 = 1,024)` | 10.22 / 10.44 | 66.60 / 60.12 | 235.13 / 201.20 | **374.09 / 302.86** |
| **Leopard2 Fixed RS** (`R = K`) | `multi_stream` | `K = 1K, 1,408 B (e_0 = 1,024)` | 7.57 / 6.18 | 59.43 / 31.45 | 199.99 / 91.17 | 303.33 / 92.41 |

**Scaling Observations:**
- **Mode 1 `multi_stream` decode (`K = 1,024, 1,408 B, 50%`, 64 cores):** Serval hits **80.94 GB/s** — **2.8× faster** than Wirehair V1 (`28.91 GB/s`), **3.0× faster** than Wirehair V2 (`26.92 GB/s`), **5.5× faster** than RaptorQ (`14.82 GB/s`), and **12.0× faster** than Fecal (`6.74 GB/s`).
- **Mode 1 `multi_stream` encode (`K = 1,024, 1,408 B, 50%`, 64 cores):** Both Wirehair V1 (`130.29 GB/s`) and Wirehair V2 (`89.02 GB/s`) surpass Serval's block-fountain 64T encode (`69.45 GB/s`) due to their smaller per-stream working set inside each CCD's 32 MiB L3 slice (whereas in Optical-Diode streaming at `K = 1,024`, Serval reaches **405.68 GB/s** all-worker full-epoch across 64 cores, and **815.32 GB/s** at `K = 128`).
- **Mode 2 `multi_stream` (`W = 1,024, 1,408 B, 10%`):** With `verify_wire_consistency = false` and `4B.4`, Serval's 64T compact multi-stream reaches **`154.14 / 82.34 GB/s`** (`147.87 / 85.93 GB/s` `ptr_only`) vs. Siamese `124.65 / 134.10 GB/s` (Serval leads 64T encode by `1.24×`, while Siamese leads 64T compact decode by **`1.63×`**). Spread across all 8 CCDs (`8T ccd_spread`), Serval reaches **`45.94 / 43.96 GB/s`** (`46.49 / 44.47 GB/s` `ptr_only`), beating Siamese (`30.38 / 41.21 GB/s`) on **both** encode and decode; at `32T ccd_spread`, Serval reaches **`95.44 / 97.32 GB/s`** (`103.98 GB/s` dec `ptr_only`) vs. Siamese `91.84 / 127.19 GB/s`. (On bulk `64 KiB`, `8T ccd_spread` reaches `18.45 / 13.85 GB/s` vs. `4.55 / 3.76 GB/s` `compact`, directly exposing single-CCD L3/DRAM saturation.)
- **Mode 1 `single_stream` (`K = 4,096, S = 64 KiB`, 256 MiB per block):** Serval's internal stripe parallelism scales decode from `3.13 → 26.58 → 36.14 GB/s` at `1 → 32 → 64` cores (**11.5×** on one block), while encode flattens between 32 and 64 cores (`15.55 → 16.44 GB/s`, consistent with memory-bandwidth saturation). At `K = 1,024, S = 64 KiB`, `single_stream` encode peaks at 32 cores (`39.04` vs. `28.05 GB/s` at 64 cores).

### 7.3 Before vs. After Optimization Gains (`results/baseline_pre_opt/` vs. Final `results/`)

During development, the pre-optimization baseline was archived in [`results/baseline_pre_opt/`](results/baseline_pre_opt/) (captured when `AVX2+GFNI` was the top ISA, prior to shifted-`GF(2^16)` FWHT Tier-3 locators, slab-fused Swap-Ratio, Stage 3b three-route burst compression, global rolling `Q_gamma`, polynomial-domain Mode 2 pacing, and native `AVX-512+GFNI` leaf kernels). Both **same-ISA algorithmic gains** (`AVX2+GFNI` → `AVX2+GFNI`) and **combined + `AVX-512+GFNI` gains** are shown below (`1 Core, S = 1,408 B`):

**Mode 1 Decode (50% Loss, `S = 1,408 B`, 1 Core):**

| `K` | Pre-Opt (`AVX2+GFNI`) | Final (`AVX2+GFNI`) | Same-ISA Speedup | Final (`AVX-512+GFNI`) | Total Speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 3.684 GB/s | 6.035 GB/s | **1.64×** | **8.107 GB/s** | **2.20×** |
| 1,024 | 2.377 GB/s | 4.247 GB/s | **1.79×** | **5.543 GB/s** | **2.33×** |
| 4,096 | 1.083 GB/s | 3.104 GB/s | **2.86×** | **3.947 GB/s** | **3.64×** |
| 16,384 | 0.914 GB/s | 1.784 GB/s | **1.95×** | **2.179 GB/s** | **2.38×** |
| 50,000 | 0.115 GB/s | 0.900 GB/s | **7.84×** | **1.126 GB/s** | **9.82×** |
| 65,536 | 0.152 GB/s | 1.022 GB/s | **6.71×** | **1.288 GB/s** | **8.46×** |
| 262,144 | 0.087 GB/s | 0.701 GB/s | **8.03×** | **0.869 GB/s** | **9.96×** |

**Mode 2 Decode (Uniform & Contiguous Bursts, `S = 1,408 B`, 1 Core):**

| Operating Point | Pre-Opt (`AVX2+GFNI`) | Final (`AVX2+GFNI`) | Same-ISA Speedup | Final (`AVX-512+GFNI`) | Total Speedup |
|---|---:|---:|---:|---:|---:|
| `W = 1,024`, 10% rep, `uniform (5%)` | 1.175 GB/s | 4.695 GB/s | **4.00×** | **6.173 GB/s** | **5.25×** |
| `W = 1,024`, 10% rep, `burst (E = 256)` | 0.381 GB/s | 3.857 GB/s | **10.12×** | **4.934 GB/s** | **12.95×** |
| `W = 4,096`, 10% rep, `burst (E = 1,024)` | 0.104 GB/s | 1.731 GB/s | **16.61×** | **2.581 GB/s** | **24.77×** |
| `W = 4,096`, 25% rep, `burst (E = 1,024)` | 0.097 GB/s | 1.723 GB/s | **17.82×** | **2.542 GB/s** | **26.29×** |
| `W = 16,384`, 10% rep, `uniform (5%)` | 0.191 GB/s | 1.045 GB/s | **5.48×** | **1.736 GB/s** | **9.10×** |
| `W = 16,384`, 25% rep, `uniform (15%)` | 0.078 GB/s | 0.455 GB/s | **5.86×** | **0.861 GB/s** | **11.09×** |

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

---

## 8. Candid Engineering Tradeoffs: When to Choose Another Library

No single erasure code dominates every point in the `(K/W, S, loss, horizon, latency, standard)` design space. Anchored strictly to the measured Phase-IV results above, here is a candid guide on **when Serval is the right tool — and when a competing library is objectively better**:

### Where Serval Excels

- **Optical Diodes, Satellite Carousels & Long-Horizon Multicast:** Horizon-free `2^32 − next_pow2(K)` repair space (≥ `4.27B` distinct repairs even at `K = 2^24 − 1`) with `AVX-512+GFNI` `17.75 GB/s` 1T (`K = 1,024`) / `405.68–815.32 GB/s` 64T (`K = 128..1,024`, full-epoch across all 6 ISAs) sender throughput, `3.35–10.15 GB/s` 1T (`K = 128..1,024`) late-join & boundary-straddle decode where RaptorQ hard-stops at `2^24` (`16.78M`), and opt-in `F3-Alt` cutting worst-batch epoch cliffs by **`33.1×–165.7×`**. *(Note: for odd/non-4B-aligned `S`, Mode 1 Tier 2/3 repair payloads pad to `align_up(S, 4)` bytes.)*
- **Exact-MDS Zero-Overhead Protocols (`ε = 0`) + `(K+1)` Integrity Verification:** Guaranteed `0 / 10,000` (`0.000%`) failure at exact `K` packets (`K = 64, 1,024`, 50% loss) plus opt-in `7.4a` `verify_extra_packet` (`5.55–131.7 us`, `100%` 1-bit flip rejection) and `7.5a` `FountainDecodePlan` (`4.1×–5.8×` smaller per-stripe scratch).
- **Large Fountain Blocks (`K > 64,000`, up to `16,777,215`):** Both `Wirehair` (`≤ 64,000`) and `RaptorQ` (`≤ 56,403`) cannot encode single blocks above `64K` packets; Serval encodes `K = 262,144` (`S = 64 KiB`, 16 GiB block) at `2.14 GB/s` and decodes at `1.01 GB/s` on 1 core.
- **Fast Low-to-Moderate Loss (`1%–50%`) Block Recovery & Online Setup:** **`1.85×–12.6×`** faster file-recovery decode than Wirehair V1/V2 and RaptorQ across `1%–50%` loss (`1,408 B`, `K = 1K..16K`), plus **`1.85×–14.5×`** faster warm bulk setup (`1,408 B`, `K = 64..16K`) and **`2.22×–6.83×`** (`1,408 B`) / **`1.56×–2.56×`** (`64 KiB`) lower post-last-packet TTFR via online `ctz` IFFT.
- **Medium-to-Wide Causal Sliding Windows (`W = 256..16,384`) & Large Contiguous Bursts (`E > 255`):** `CauchyCaterpillar` caps at `W ≤ 192` and `Siamese` caps at `E ≤ 255` (`W ≤ 16,000`). On `AVX-512+GFNI` at `S = 1,408 B`, Serval beats Siamese on **encode, decode, AND emit `p99`** across shared tested windows `W = 1,024` (`6.11 / 6.17 GB/s`, `3.55 us`) and `W = 4,096` (`3.82 / 4.95 GB/s`, `10.88 us`), beats Siamese on `E = 32` bursts on **encode, stream decode goodput, AND median burst recovery latency** (`29 / 108 / 381 us` at `W = 128, 1,024, 4,096`, `1.84×–2.04×` faster recovery; Siamese keeps emit `p99` at `W = 128, E = 32`: `1.042` vs. `1.202 us`), survives `E = 256` (`303 us`), `E = 1,024` (`2.60 ms`), and full-window `W = 16,384, E = 16,384` blackouts (`89.58 ms`), and runs up to **`37.83×`** faster than Direct `O(W)` SIMD Cauchy at `W = 16,384, 64 KiB`.
- **Zero-Dependency C++20 Single Library + 200-Symbol C99 ABI:** Ships Mode 1 + Mode 2, 8 ISA backends, zero third-party deps, `-fno-exceptions -fno-rtti`, zero hot-path heap allocations, and Python / Rust / Go bindings over `200` C99 ABI v1 functions.

### When to Choose Another Library Instead

| Use Case | Better Choice | Why (Measured Evidence) |
|---|---|---|
| **Fixed-rate storage / RAID / known max loss `R`** | **`catid/cheetah`** (or `catid/leopard` for `K+R ≤ 65K`, or `libisal` for `K+R ≤ 255`) | At 1 core (`1,408 B`), `catid/cheetah` (`R = 0.1K`) encodes **1.53×–3.88× faster** than Serval (`5%` loss) across `K = 64..50K` and decodes **1.29×–2.47× faster** for `K ≥ 1,024` (`K = 64` exception: Serval `39.47` vs. Cheetah `36.13 GB/s`); at 64T `K = 1K, R = K`, Cheetah reaches **5.39× / 3.74×** multi-stream (`374.09 / 302.86` vs. `69.45 / 80.94 GB/s`) and **5.14× / 1.24×** single-block `64 KiB` (`144.29 / 51.09` vs. `28.05 / 41.22 GB/s`). *(See §6 erasure-count disclosure.)* |
| **Extreme scattered random loss (measured at `99%`, `1,408 B`) with `K ≤ 64,000`** | **`catid/wirehair` (V2 or V1)** | Under 99% uniform random loss at `1,408 B` (`K = 1K..50K`), Serval's 1-core `RegimeC_Sparse` decodes at `0.45–1.38 GB/s`, whereas Wirehair V2 decodes at **`0.58–2.18 GB/s` (`1.29×–2.14×` faster)** (and `0.94–1.06 GB/s` at `64 KiB, K = 16K..50K`, vs. Serval `0.75 GB/s` at `K = 16K` and `skipped_slow` at `K = 50K`; at `64 KiB, K = 1K..4K`, Serval wins instead: `1.62 / 1.11` vs. Wirehair V2 `1.07 / 1.02 GB/s`). Serval's 8-thread sparse decode (`0.98–3.53 GB/s` across `K = 1K..50K`, §7.4) overtakes Wirehair V2's 1-core rate, but uses 8 cores. Choose Wirehair if its `0.36%–0.40%` (`+1` pkt at `50%` loss) overhead is acceptable. |
| **Isolated random-ID single-packet `emit_repair()` calls (`K ≥ 1,024`)** | **`catid/wirehair`** | If your protocol must emit widely scattered non-sequential repair IDs one at a time without batching, Wirehair's `O(1)` sparse XOR combiner runs at **`0.085–0.149 us/sym` (`9.43–16.60 GB/s`)** on measured scattered IDs (`emit_symbol_random`, `1,408 B`, `K = 1K..16K`), whereas Serval's canonical `emit_repair()` costs `15.3–368 us/sym` (`0.0038–0.092 GB/s`). Wave-D `F2-A` `FountainRandomRepairIndex` (`Fast` mode, §7.4) narrows the gap dramatically (`35.7–112.2 us/sym` at `K = 4K..16K`, `222–260 us/sym` vs. `11.1–12.2 ms` canonical at `K = 64K`), still far slower than Wirehair's `O(1)` sparse XOR. By contrast, under the default `Full` policy (and epoch 0 under `NoDfs` for `512 ≤ T ≤ 32,768`), **sequential** single-packet `emit_repair(0, 1, 2, ...)` automatically promotes into `dfs_dual_` and matches `emit_repair_batch` at `0.081–0.134 us/sym` (`10.54–17.45 GB/s`) at `1,408 B`; for arbitrary NACK lists, pass the list to `emit_repair_set`. |
| **64-core `multi_stream` small-block (`K = 1K`) fountain *encode* ceiling & tighter block RAM** | **`catid/wirehair` V1 / V2** | At `T = 64` independent `K = 1,024, 1,408 B` streams, Wirehair V1 (`130.29 GB/s`) and V2 (`89.02 GB/s`) encode faster than Serval (`69.45 GB/s`) due to smaller per-stream working sets inside L3 (though Serval beats Wirehair V1/V2 by **2.8×–3.0×** on 64T decode: `80.94` vs. `28.91 / 26.92 GB/s`, and reaches `405.68 GB/s` full-epoch in 64T diode streaming). Also note Wirehair V1 leads consecutive `64 KiB` repair emission at `K = 1,024` (`7.19–8.13` vs. `6.31–6.62 GB/s`). |
| **Strict IETF RFC 6330 wire standard / pure Rust** | **`cberner/raptorq`** | Standards compliance for 3GPP MBMS / ATSC 3.0 / DVB-H or native Rust without C++ FFI (`K ≤ 56,403`, `T ≤ 65,528 B` for `Al = 8`, `ESI < 2^24`). |
| **Small-window (`W ≤ 192`) uniform-loss decode & tiny footprint** | **`catid/CauchyCaterpillar`** | At `W = 128, S = 1,408 B`, CauchyCaterpillar delivers **`9.07 GB/s`** 10%-repair uniform decode (vs. Serval `8.31 GB/s`, `8.43` `ptr_only`) with a minimal footprint (`W ≤ 192`; Serval now leads encode `8.39` vs. `5.36 GB/s` and emit `p99` `1.56` vs. `2.39 us`). |
| **Small-window (`W = 128`), `64 KiB W = 1,024`, or non-GFNI `W = 1,024` uniform decode/jitter, 64T compact decode ceiling, or smaller Mode 2 decoder RAM** | **`catid/siamese`** | Siamese leads `W = 128` uniform decode (`9.67 / 6.05 GB/s` vs. Serval `8.31 / 4.16 GB/s`), `64 KiB, W = 1,024` uniform decode (`3.21` vs. `2.67 GB/s` @ 10%, `1.76` vs. `1.60 GB/s` @ 25%) and emit `p99` (`309.4` vs. `601.0 us` @ 10%, `264.7` vs. `456.3 us` @ 25%), non-GFNI `AVX2` `W = 1,024` (`4.13 / 5.69` vs. Serval `AVX2` `2.63 / 3.01 GB/s`), and 64T compact Mode 2 decode (`134.10` vs. `82.34 GB/s`, `1.63×` — though Serval leads 64T encode `154.14` vs. `124.65 GB/s`, `8T ccd_spread` encode & decode `45.94 / 43.96` vs. `30.38 / 41.21 GB/s`, and `AVX-512+GFNI` 1T `S = 1,408 B` at shared tested `W = 1,024, 4,096` on encode, decode, AND emit `p99`), provided bursts never exceed `E = 255`. |


### Notes on Recent Additions

The locked Phase-IV sweep behind §1–§7.4 was run on the Wave-D + Round-2 working tree (Release, hooks OFF), so every CSV/JSON-backed Serval number above reflects all changes below:

- **Wave-D Mode 1 & Mode 2 Algorithms (§7.4):**
  - `F3-Alt` (`FountainConfig::incremental_epoch_rebase`): piecewise-linear incremental Tier-3 epoch rebase cutting worst-batch epoch cliffs by `33.1×–165.7×` (`0 B` extra workspace when disabled).
  - `F2-A` (`FountainRandomRepairIndex`): opt-in `Balanced` / `Fast` / `Compact` bivariate rational Hermite jet index (`Fast` mode cuts isolated random-ID `emit_repair()` latency over its cold/warm canonical baseline by `5.2×–46.8×` cold / `4.4×–49.8×` warm across `K = 4,096..65,536`).
  - `F1-A1 / F1-A2`: radix-4 spectral supernodes and ragged dyadic top partitioning for non-power-of-two `99%`-loss `RegimeC_Sparse` decode, plus full 128-bit (`AVX-128` / `SSSE3`) sparse SIMD paths (`0.22 / 0.20 GB/s` at `K = 4,096`).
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
- **200-Export C99 ABI v1 & Fuzzing / Sanitizer Verification:** [`include/serval/serval_c.h`](include/serval/serval_c.h) exposes **`200`** additive ABI-v1 `SERVAL_C_API` functions wrapped by Python 3.9+, Rust 1.75+, and Go 1.21+ bindings; `tests/audit_isa.py` verifies the `200/200` exported symbol manifest, baseline ISA purity, and Hooks-OFF symbol isolation. Four Clang-20 `libFuzzer` targets (`fuzz_headers`, `fuzz_fountain`, `fuzz_stream`, `fuzz_c_api`; see [fuzz/README.md](fuzz/README.md)) completed **1.14 billion** ASan+UBSan+LSan executions plus **27,000** TSan corpus replays and **12.75 million** Go fuzz executions with **0 crashes, 0 data races, and 0 leaks**.

---

*All source CSVs (`results/*.csv` and `results/competitors/*.csv`), Wave-D/Round-2 highlights (`results/wave_d_r2_highlights.{json,csv}`), the isolated competitor harness (`bench/competitors/`), and the chart generator (`bench/scripts/plot_benchmarks.py`) are archived in this repository for full independent reproduction.*
