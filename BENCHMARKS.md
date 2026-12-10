# Serval (`cheetah-rateless`) Benchmark Report

Comprehensive, reproducible head-to-head performance evaluation of **Serval** (Mode 1 Exact-MDS Block Fountain and Mode 2 Causal Sliding-Window Streaming FEC) across **all 6 x86-64 CPU ISAs**, **1 to 64 physical cores** on an AMD Ryzen Threadripper 9980X, and **8 reference competitor & fixed-rate MDS libraries** (`wirehair` V1 & V2, `cberner/raptorq`, `fecal`, `siamese`, `CauchyCaterpillar`, `swif-codec`, `catid/cheetah`, and `catid/leopard`, plus auto-detected absent `libisal`).

Every single number in this document and its 6 charts comes directly from measured CSV artifacts under [`results/`](results/) and [`results/competitors/`](results/competitors/). Across all **4,031 verified executed CSV rows** (including **579 mirror-export rows** under `results/competitors/serval_*.csv`) and **80,000 Monte Carlo trials**, verification passed with **0 failures** (see §1.3 for exact per-suite verification rules and `SWiF-Codec` encode-only `verified = 0` probes).

### Headline Results (AMD Ryzen Threadripper 9980X, 64 Physical Cores, `AVX-512+GFNI`)

| Workload | Operating Point | 1-Core Result | 64-Core Result | Notes / Comparison |
|---|---|---:|---:|---|
| **Optical-Diode Sender (`id ≈ 4B`)** | `K = 128`, `S = 1,408 B` | **24.39 GB/s** (sustained) | **751.25 GB/s** | `19.75 / 17.68 / 24.39 GB/s` at `256 / 1M / 4B+333`; `20.76 GB/s` steady (`K = 1K`) |
| **Optical-Diode Sender (`id ≈ 4B`)** | `K = 1,024`, `S = 1,408 B` | **15.25 GB/s** (sustained) | **339.37 GB/s** (`350.41` AVX-512) | Steady across `coord = 1K → 1M → 4B` (`14.91 → 15.22 → 15.25 GB/s`) |
| **Optical-Diode Receiver (`id ≈ 4B`)** | `K = 1,024`, `S = 1,408 B`, 50% LJ | **3.85 GB/s** (2-ep: **2.86**) | **44.84 GB/s** (2-ep: **40.15**) | `152.62 GB/s` at `K = 256`; RaptorQ caps at `2^24` |
| **Mode 1 Block Fountain (5% Loss)** | `K = 1,024`, `S = 1,408 B` | **15.58 / 11.22 GB/s** (Enc/Dec) | — | **3.7× / 6.6×** Wirehair V1; **3.6× / 11.3×** RaptorQ |
| **Mode 1 Block Fountain (50% Loss)** | `K = 1,024`, `S = 1,408 B` | **9.59 / 5.43 GB/s** (Enc/Dec) | **62.91 / 69.22 GB/s** (multi-stream) | **2.7× / 3.5×** Wirehair V1; **3.1× / 6.3×** RaptorQ |
| **Mode 1 Large Block (`K = 262,144`)** | `S = 64 KiB` (16 GiB block), 50% | **2.00 / 0.93 GB/s** (Enc/Dec) | — | Both Wirehair (`≤64K`) and RaptorQ (`≤56.4K`) unsupported |
| **Mode 1 Exact-MDS Overhead** | `K = 64, 1,024`, 50% loss | — *(parallel cohorts)* | **0 / 10,000** failures (`0.000%`, 64T) | Wirehair V1: `1.56–1.94%` (max `+109` pkts); RaptorQ: `0.43–0.51%` |
| **Mode 2 Causal Sliding Window** | `W = 1,024`, `10%` rep, `1,408 B` | **3.76 / 2.97 GB/s** (Enc/Dec) | **84.79 / 27.36 GB/s** (multi-stream) | **3.2×** faster enc than Direct Cauchy (`29.8×` on 256-src steady slice at `W = 16K`) |
| **Mode 2 Wide Burst Recovery** | `W = 4,096`, `E = 1,024` burst | **4.29 ms** burst recovery* (`1.16 / 0.90 GB/s`) | — | *Includes `1,024` tail repairs (timer starts at 1st covering repair); CCat `W ≤ 192`, Siamese `E ≤ 255` |

### Contents

1. [Test Environment, Methodology & Reproducibility](#1-test-environment-methodology--reproducibility)
2. [Headline: Optical-Diode Steady-State (`symbol_id > 2^16` & `4B`)](#2-headline-optical-diode-steady-state-symbol_id--216--4b)
3. [File-Over-Time Streaming Delivery & Progressive Mode 2 ("CauchyCaterpillar Mode")](#3-file-over-time-streaming-delivery--progressive-mode-2-cauchycaterpillar-mode)
4. [Mode 1 Block Fountain vs. Competitors (`Wirehair`, `RaptorQ`, `Fecal`)](#4-mode-1-block-fountain-vs-competitors-wirehair-raptorq-fecal)
5. [Mode 2 Causal Sliding-Window Streaming vs. Competitors (`Siamese`, `CauchyCaterpillar`, `SWiF-Codec`)](#5-mode-2-causal-sliding-window-streaming-vs-competitors-siamese-cauchycaterpillar-swif-codec)
6. ["Rateless Tax" Sanity Check vs. Fixed-Rate MDS (`Cheetah`, `Leopard2`, `ISA-L`)](#6-rateless-tax-sanity-check-vs-fixed-rate-mds-cheetah-leopard2-isa-l)
7. [Multi-ISA Scaling, 1–64-Core Threadripper Scaling & Optimization Gains](#7-multi-isa-scaling-164-core-threadripper-scaling--optimization-gains)
8. [Candid Engineering Tradeoffs: When to Choose Another Library](#8-candid-engineering-tradeoffs-when-to-choose-another-library)

---

## 1. Test Environment, Methodology & Reproducibility

### 1.1 Host Hardware & Software Provenance

Host metadata is recorded in [`results/competitors/environment.txt`](results/competitors/environment.txt) (CPU model, logical threads, kernel, `g++` Ubuntu 24.04 toolchain banner, `rustc`, and external commits), [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md) (CPU core/CCD/L3 cache topology), and direct host inspection (`~503 GiB` usable RAM, Ubuntu 24.04 LTS):

| Component | Specification |
|---|---|
| **CPU** | AMD Ryzen Threadripper 9980X (64 physical Zen 5 cores / 128 threads; 8 CCDs × 8 cores; 32 MiB L3 per CCD = 256 MiB L3) |
| **Memory** | ~503 GiB usable RAM (host inspection) |
| **OS / Kernel** | Ubuntu 24.04 LTS (`g++` toolchain banner), Linux `6.8.0-151-generic` `x86_64` |
| **C/C++ Compiler** | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` (`-O3 -DNDEBUG -march=native` for fountain/streaming competitors; per-ISA leaf flags with baseline wrappers for fixed-rate `cheetah`/`leopard` per `bench/competitors/fixed/CMakeLists.txt`; Serval multi-ISA per-TU dispatch) |
| **Rust Compiler** | `rustc 1.93.0 (254b59607 2026-01-19)` with `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"` (enables `raptorq` v2.0.2 AVX-512 + GFNI `octets_gfni.rs`) |
| **Max Host x86 ISA** | `AVX-512F/BW/VL/VBMI` + `GFNI` (`Avx512Gfni`) |

### 1.2 Competitor Commit Provenance & Capability Limits

| Library | Role | Git Commit | Built ISA / Backend | Architectural Limits Observed |
|---|---|---:|---|---|
| **Serval** (`cheetah-rateless`) | Mode 1 & Mode 2 | `c81baed` *(working tree)* | 6 x86-64 ISAs (`AVX-512+GFNI` → `SSSE3`) | Mode 1: `K ≤ 16,777,215`, `2^32 − next_pow2(K)` repairs, Tier 2/3 odd-`S` pads to `align_up(S, 4)`; Mode 2: `16 ≤ W ≤ 16,384` |
| [`catid/wirehair`](https://github.com/catid/wirehair) | Mode 1 Fountain | `c9f3d49` | `-O3 -march=native` (`AVX-512+GFNI` XOR/GF256) | `K ≤ 64,000`; probabilistic exact-`K` overhead; both V1 (`reuse`) & V2 (`borrowed`) tested |
| [`cberner/raptorq`](https://github.com/cberner/raptorq) | Mode 1 RFC 6330 | `3bec775` | Rust 1.93 `target-cpu=native` (`AVX-512+GFNI`) | `K ≤ 56,403`; 16-bit symbol size `T ≤ 65,528 B` **for `Al = 8`** (RFC 6330 §4.2); 24-bit ESI (`< 16,777,216`) |
| [`catid/fecal`](https://github.com/catid/fecal) | Mode 1 Block GF(256) | `8327cce` | `-O3 -march=native` (`AVX2` GF256) | Dense `O(E^3)` Gaussian elimination; harness safety skip at `E ≥ ~60,000` (32-bit matrix bound) |
| [`catid/siamese`](https://github.com/catid/siamese) | Mode 2 Streaming | `e19e75d` | `-O3 -march=native` (`AVX2` GF256) | `W ≤ 16,000`; max simultaneous recovery count `E ≤ 255` (`kMaximumLossRecoveryCount`) |
| [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) | Mode 2 Streaming | `14b506a` | `-O3 -march=native` (`AVX2` GF256) | Hard cap `W ≤ 192` (`CCAT_MAX_WINDOW_PACKETS = 192`) |
| [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec) | Mode 2 RFC 8681 | `5d86635` | `-O3 -march=native` (scalar C reference) | `O(W^3)` Gaussian elimination; decode skipped (`encode-only`, `verified = 0`) at `W = 16,384` |
| [`catid/cheetah`](https://github.com/catid/cheetah) | Fixed-Rate MDS | `d17904d` | Per-ISA (`auto_avx512_gfni`, `avx2_gfni`, `avx2`) | Fixed `(K, R)` known at encode time; `K + R ≤ 2^24` |
| [`catid/leopard`](https://github.com/catid/leopard) | Fixed-Rate MDS | `1f9ef77` | Per-ISA (`leo2_gfni`, `leo2_avx512`) | Fixed `(K, R)` with `K + R ≤ 65,536` (`unsupported_KR` at `K ≥ 50K, R = K`) |
| **Intel `libisal`** | Fixed-Rate MDS | `not_installed` | `SERVAL_HAS_ISAL = 0` | Not installed on host (`libisal-dev` absent); cleanly skipped & logged in CSV |

### 1.3 Strict Fair-Benchmarking Rules (No Strawmans)

- **Native ISA Parity:** Fountain and streaming competitors are compiled in `Release` mode with `-O3 -DNDEBUG -march=native` (and `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"` for Rust `raptorq`); fixed-rate `cheetah` and `leopard` use baseline C++ harness wrappers with their own per-ISA SIMD leaf compilation flags (`bench/competitors/fixed/CMakeLists.txt`) so multi-ISA dispatch tests remain strictly isolated.
- **Identical Hot-Loop Conditions:** One-time lookup tables (`wirehair_init()`, `fecal_init()`, `siamese_init()`, `leo_init()`, `raptorq` `SourceBlockEncodingPlan::generate(K)`, `cheetah` plans) are pre-initialized outside steady-state timed loops, and reusable contexts/workspaces are reused wherever the API allows. Setup / plan-generation latency is measured and reported separately.
- **Deterministic Traces & Core Pinning (with Explicit Workload Exceptions):** Payloads and loss traces use 64-byte-aligned deterministic seeded PRNGs (`bench/competitors/common_traces.hpp`), and threads pin to distinct physical cores (`sched_setaffinity` on CPUs `0..63`, avoiding SMT sibling contention). Where archived runs differ in trace length or erasure count, those differences are disclosed inline in each section: (a) Mode 2 uniform trace lengths differ between full Serval/Siamese, `--quick` `AVX-128`, and `SWiF-Codec` across windows and payload sizes (§5.1); (b) Mode 1 file-recovery `20%` burst at `K = 1,024` erases `204` sources for Serval vs. `205` for competitors; (c) 64T diode sender runs `65,536` packets (`--full`) for the top 3 ISAs vs. `2,048` (`--quick`) for `AVX2`/`SSSE3`; and (d) fixed-rate `R = 0.1K / K` rows erase exact `R` originals whereas paired rateless traces erase stochastic `5% / 50%` subsets (§6.1).
- **Consistent Throughput Units (`SI GB/s = 10^9 B/s`):**
  - *Mode 1 & Fixed-Rate Block Goodput:* `K × S / elapsed_s` (effective recovered/protected source payload bytes per second).
  - *Mode 2 Trace Goodput:* total source payload bytes transmitted across the timed window trace divided by elapsed encode or decode time.
  - *Pure Repair-Emission & Diode-Sender Goodput:* emitted repair payload bytes divided by emission time (used by diode sender and pure repair-generation benchmarks).
  - *Single-Stream Multi-Core vs. Multi-Stream:* `single_stream` parallelizes **one** large block across `T` physical cores; `multi_stream` runs `T` independent codec streams concurrently across `T` physical cores and reports aggregate throughput.
- **RaptorQ `64 KiB` Exception:** RFC 6330 §4.2 specifies a 16-bit symbol size field `T` required to be a multiple of alignment `Al`; **for this benchmark's chosen `Al = 8`**, the maximum representable `T` is **`65,528 B`** (`8 B` shy of `65,536 B`). All `S = 64 KiB` RaptorQ rows run at `T = 65,528 B` and compute exact `K × 65,528 / elapsed_s` goodput; Serval and all other codecs run exact `65,536 B`.
- **Mandatory Verification Gate:** Every timed decode configuration verifies reconstructed source bytes bit-for-bit via `memcmp` (`verified = 1`; Wirehair V1 verifies after the timed repetition loop). For setup-only rows, `verified = 1` indicates: Serval bulk setup verifies a reference repair packet against expected bytes (`bench_rateless.cpp:3171`); Wirehair warm setup (`bench_wirehair.cpp:1171`) and RaptorQ `with_plan` (`bench_raptorq.cpp:800`) verify encoder creation/reuse status without a reference-repair byte comparison; and RaptorQ `plan_gen` (`bench_raptorq.cpp:799`) verifies successful plan generation prior to encoder creation. `SWiF-Codec` `skipped_slow` rows record encode-only probes with decode skipped (`verified = 0`).

### 1.4 Reproducibility Commands

```bash
# 1. Build Serval with Release benchmarks enabled (measured on HEAD c81baed + Stage 2 suite,
#    with serval_stream_m1_repair_gen.csv refreshed after the sequential single-packet DFS promotion
#    encoder update and Section 6B harness rewrite)
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release \
      -DCHEETAH_RATELESS_BUILD_BENCHMARKS=ON
cmake --build build-verify -j --target bench_rateless

# 2a. Clean full sweep across all 6 x86-64 ISAs (uniform --full on every ISA):
./build-verify/bench_rateless --full --isa all_simd \
      --suite all,streaming_file,diode \
      --csv-dir results --competitor-csv-dir results/competitors

# 2b. Exact non-overlapping command sequence matching the archived per-ISA/thread grid
#     (zero duplicate rows; matches archived ISA/thread grouping in results/*.csv;
#      note: the archived SSSE3 Mode 2 run stopped after W = 16,384, 64 KiB, E = 32
#      [426/345 archived rows vs. 428/347 under current --full, which adds E = 256, 1,024]):
./build-verify/bench_rateless --full --isa avx512_gfni --threads 1,8,32,64 \
      --suite all,streaming_file --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa avx512_gfni --threads 1,64 \
      --suite diode --append-csv --csv-dir results
./build-verify/bench_rateless --full --isa avx512 --threads 1,64 \
      --suite mode1,ttfr,horizon,mode2,diode --append-csv --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa avx2_gfni --threads 1,64 \
      --suite mode1,ttfr,horizon,mode2,diode --append-csv --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa avx2 --threads 1,64 \
      --suite mode1,ttfr,horizon,mode2 --append-csv --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa avx2 --threads 1 \
      --suite diode --append-csv --csv-dir results
./build-verify/bench_rateless --full --isa ssse3 --threads 1,64 \
      --suite mode1,ttfr,horizon --append-csv --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa ssse3 --threads 1 \
      --suite mode2,diode --append-csv --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --full --isa avx128 --threads 1 \
      --suite mode1,ttfr,horizon,diode --append-csv --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --quick --isa avx128 --threads 1,4 \
      --suite mode2 --append-csv --csv-dir results --competitor-csv-dir results/competitors
./build-verify/bench_rateless --quick --isa avx2 --threads 64 \
      --suite diode --append-csv --csv-dir results
./build-verify/bench_rateless --quick --isa ssse3 --threads 64 \
      --suite diode --append-csv --csv-dir results
# Optional standalone Section 6B refresh of results/serval_stream_m1_repair_gen.csv only (CPU 40):
# ./build-verify/bench_rateless --suite repair_gen --isa avx512_gfni --full --csv-dir results --pin-cpu0 40

# 3. Fetch, build, verify, and run all 8 external competitors (isolated in build-competitors/)
# Default runner (fetches branch heads; expects read-only /home/catid/{cheetah,leopard}):
./bench/competitors/scripts/run_all.sh

# Or build with exact pinned §1.2 commits and custom Cheetah/Leopard paths via CMake directly
# (run_all.sh does not accept extra -D flags; fetch_deps.sh shallow-clones branch heads, so
# fetch/checkout the exact §1.2 commits before configuring):
./bench/competitors/scripts/fetch_deps.sh
for pair in wirehair:c9f3d49 raptorq:3bec775 fecal:8327cce \
            siamese:e19e75d CauchyCaterpillar:14b506a swif-codec:5d86635; do
  repo="${pair%%:*}"; sha="${pair##*:}"
  git -C "build-competitors/deps/${repo}" fetch --depth 1 origin "${sha}" 2>/dev/null \
    || git -C "build-competitors/deps/${repo}" fetch --unshallow
  git -C "build-competitors/deps/${repo}" checkout "${sha}"
done
cmake -S bench/competitors -B build-competitors -DCMAKE_BUILD_TYPE=Release \
      -DCHEETAH_SOURCE_DIR=/path/to/cheetah -DLEOPARD_SOURCE_DIR=/path/to/leopard
cmake --build build-competitors -j

# 4. Regenerate all 6 publication PNG charts in docs/charts/ directly from measured CSVs
python3 bench/scripts/plot_benchmarks.py
```

---

## 2. Headline: Optical-Diode Steady-State (`symbol_id > 2^16` & `4B`)

In unidirectional optical diodes, satellite carousels, and multicast object broadcast, a sender encodes one source block and continuously streams unique repair symbols — up to `max_repair_count(K) = 2^32 − next_pow2(K)` distinct repairs (e.g., `4,294,966,272` at `K = 1,024`, ~13 hours at 1 Gbit/s or ~6.6 min at 15.25 GB/s with `1,408 B` packets), pushing coordinates across `[T, 2^32)` past `65,536` (`2^16`), `1,000,000`, and `16,777,215` (RaptorQ's 24-bit ESI ceiling) with wire IDs `[K, 2^32 − (T − K))` before returning `Status::CapacityExceeded`. Late-joining receivers tune in at arbitrary coordinates — including across Tier boundaries (`255→256`, `65,535→65,536`) or straddling 65,536-symbol Tier-3 epoch boundaries (such as `0xFFFF0000` and `0xEE6B0000 = 3,999,989,760`, just below `4,000,000,000`) — and recover the exact source block from any `K` distinct packets with zero extra overhead. *(Wire-framing note: for unaligned/odd payload sizes `S`, Mode 1 Tier 2/3 repair payloads occupy `align_up(S, 4)` bytes — adding 1–3 bytes of padding — whereas source packets and Tier 1 repairs use exact `S` bytes; both benchmark payload sizes `1,408 B` and `64 KiB` are 4-byte aligned.)*

![Serval Optical-Diode Steady-State Across All 6 CPU ISAs](docs/charts/diode_isa_throughput.png)

![Throughput Across Packet-ID Horizons up to 4 Billion](docs/charts/horizon_isa_independence.png)

### 2.1 Optical-Diode Sender Steady-State & Sustained Full-Epoch Throughput (1 Core, `id = 4B + 333`)

At `symbol_id ≈ 4,000,000,333` (`Tier 3`, `GF(2^32)`), Serval uses its epoch-rebased quarter-plane cache so sequential 256-packet batch emission (`steady_gbps`) runs at `19.52–24.08 GB/s` across `K = 128..16,384` (`S = 1,408 B`, `AVX-512+GFNI`). At `K = 1,024`, even when amortizing the once-per-65,536-symbol epoch rebase (`sustained_gbps`), throughput stays steady from coordinate `1,024` to `4,000,000,333` (`14.91 → 15.22 → 15.25 GB/s`; at `K = 128`, starts `256 / 1M / 4B+333` measure `19.75 / 17.68 / 24.39 GB/s`):

**Horizon Sweep at `K = 1,024`, `S = 1,408 B`, 1 Core (Sustained Sender GB/s; `tier2_lt65k` runs 252 batches `[1,024..65,535]` with no epoch boundary crossing, while `id_1m` and `id_4b_333` run 256 batches across a 65,536-symbol epoch rebase):**

| Starting Coordinate | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|
| `tier2_lt65k` (`coord = 1,024`) | **14.91** | 12.01 | 9.92 | 7.24 | 4.19 | 3.67 |
| `id_1m` (`coord = 1,000,000`) | **15.22** | 12.07 | 9.34 | 7.18 | 4.16 | 3.66 |
| `id_4b_333` (`coord = 4,000,000,333`) | **15.25** | 12.05 | 9.79 | 7.17 | 4.15 | 3.66 |

**Diode Sender `id_4b_333` Across `K = 128..16,384` (1 Core, `S = 1,408 B` & `64 KiB`, `Steady / Sustained GB/s`):**

| `K` | `AVX-512+GFNI` (`1,408 B`) | `AVX-512` (`1,408 B`) | `AVX2+GFNI` (`1,408 B`) | `AVX2` (`1,408 B`) | `AVX-128` (`1,408 B`) | `SSSE3` (`1,408 B`) | `AVX-512+GFNI` Setup / Rebase | `AVX-512+GFNI` (`64 KiB`) | `AVX2` (`64 KiB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | **24.08 / 24.39** | 18.21 / 18.17 | 15.80 / 16.03 | 9.78 / 9.84 | 5.49 / 5.58 | 4.90 / 4.97 | `5.8 / 36.7 us` | **16.53 / 14.98** | 8.02 / 7.95 |
| 256 | **21.08 / 21.24** | 16.32 / 16.49 | 13.59 / 13.46 | 8.96 / 9.01 | 4.56 / 4.85 | 4.09 / 4.35 | `12.1 / 114.9 us` | **10.75 / 9.75** | 5.51 / 5.32 |
| 1,024 | **20.76 / 15.25** | 15.61 / 12.05 | 13.32 / 9.79 | 8.56 / 7.17 | 4.68 / 4.15 | 4.15 / 3.66 | `73.1 / 207.7 us` | **6.92 / 5.38** | 5.12 / 4.08 |
| 4,096 | **21.13 / 11.48** | 15.50 / 9.50 | 12.89 / 7.38 | 8.50 / 5.98 | 4.46 / 2.61 | 4.13 / 3.08 | `405.2 / 724.7 us` | **6.86 / 3.84** | 5.18 / 3.18 |
| 16,384 | **19.52 / 4.79** | 14.32 / 3.29 | 14.37 / 3.68 | 8.14 / 3.08 | 4.42 / 1.77 | 4.14 / 1.76 | `5,994 / 5,606 us` | **7.37 / 2.67** | 5.31 / 2.19 |

### 2.2 Optical-Diode Receiver Corner-Case Matrix (1 Core, `S = 1,408 B`, `AVX-512+GFNI`)

All 13 verified boundary and late-join scenarios from [`results/serval_diode.csv`](results/serval_diode.csv) — including **non-power-of-two `K = 1,000`**, Tier 1→2 (`255/256`), Tier 2→3 (`65,535/65,536`), intra-epoch late-join (`0% / 5% / 50%` drop & mixed source+repair), mid-epoch (`+32K`), 2-epoch boundary straddles (`0xFFFF0000`), and 1-packet clipped 2-epoch straddles (`clip1_two_ep_4b`):

| Receiver Scenario | Description | `K = 128` | `K = 256` | `K = 1,000` (non-pow2) | `K = 1,024` | `K = 4,096` | `K = 16,384` |
|---|---|---:|---:|---:|---:|---:|---:|
| `t1_t2_255_256` | Straddles Tier 1/2 (`255→256`) | **5.76** | — | — | — | — | — |
| `t2_t3_65536` | Straddles Tier 2/3 (`65,535→65,536`) | **4.80** | **4.59** | **3.60** | **3.76** | **1.54** | **1.69** |
| `intra_ep_1m_lj0` | Late-join @ `1M`, contiguous (`0%` drop) | **10.18** | **9.08** | **5.65** | **7.23** | **4.61** | **2.24** |
| `intra_ep_1m_lj5` | Late-join @ `1M`, `5%` random drop | **5.89** | **5.41** | **4.24** | **4.37** | **2.18** | **1.83** |
| `intra_ep_1m_lj50` | Late-join @ `1M`, `50%` random drop | **5.24** | **4.83** | **3.76** | **3.40** | **2.15** | **1.50** |
| `intra_ep_1m_mix50` | 50% sources + 50% repairs @ `1M` | **4.03** | **4.90** | **3.99** | **3.64** | **2.09** | **1.24** |
| `intra_ep_4b_lj0` | Late-join @ `4B`, contiguous (`0%` drop) | **9.11** | **9.50** | **5.78** | **6.97** | **4.14** | **1.86** |
| `intra_ep_4b_lj5` | Late-join @ `4B`, `5%` random drop | **4.57** | **5.25** | **4.13** | **4.30** | **2.94** | **1.84** |
| `intra_ep_4b_lj50` | Late-join @ `4B`, `50%` random drop | **4.54** | **4.74** | **3.79** | **3.85** | **2.12** | **1.57** |
| `intra_ep_4b_mix50` | 50% sources + 50% repairs @ `4B` | **4.12** | **4.95** | **3.99** | **4.10** | **1.62** | **1.54** |
| `mid_ep_32k_4b` | Mid-epoch (`+32K` offset) @ `4B` | **4.67** | **4.54** | **3.63** | **3.19** | **1.72** | **1.56** |
| `two_ep_ffff0000` | Bernoulli 50% straddle across `0xFFFF0000` (`501/523` at `K = 1K`) | **4.33** | **3.55** | **3.32** | **2.86** | **1.46** | **1.34** |
| `clip1_two_ep_4b` | `1` packet before `0xFFFF0000`, `K−1` after @ `4B` | **3.43** | **3.78** | **3.15** | **2.86** | **1.79** | **1.24** |

**Multi-ISA Diode Receiver Throughput (`K = 1,024`, `S = 1,408 B`, 1 Core, GB/s):**

| Receiver Scenario | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|
| `t2_t3_65536` | **3.76** | 2.92 | 2.90 | 1.92 | 1.19 | 1.07 |
| `intra_ep_4b_lj50` | **3.85** | 2.81 | 2.79 | 1.84 | 1.10 | 0.97 |
| `mid_ep_32k_4b` | **3.19** | 2.37 | 2.30 | 1.54 | 0.92 | 0.81 |
| `two_ep_ffff0000` | **2.86** | 2.21 | 2.20 | 1.52 | 0.94 | 0.84 |
| `clip1_two_ep_4b` | **2.86** | 2.23 | 2.19 | 1.51 | 0.93 | 0.82 |

### 2.3 64-Core Threadripper Optical-Diode Aggregate Throughput (`multi_stream`, `id ≈ 4B`)

| `K` | Sender `4B` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Receiver `4B LJ50` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Receiver `2-Ep 0xFFFF0000` (`1,408 B`) `512+GFNI / 512 / 2+GFNI` | Sender `4B` (`64 KiB`, `512+GFNI`) | Receiver `LJ50 / 2-Ep` (`64 KiB`, `512+GFNI`) |
|---:|---:|---:|---:|---:|---:|
| 128 | **751.25** / 661.51 / 556.43 | **112.45** / 103.37 / 110.56 | **129.89** / 92.95 / 109.02 | **26.63** | **39.97 / 39.91** |
| 256 | **687.00** / 597.07 / 433.90 | **152.62** / 98.04 / 124.23 | **109.71** / 78.94 / 95.84 | **26.47** | **33.39 / 33.27** |
| 1,024 | **339.37** / **350.41** / 338.19 | **44.84** / 42.56 / 43.17 | **40.15** / 40.56 / 37.61 | **16.59** | **22.73 / 21.16** |
| 4,096 | **29.29** / 28.54 / 28.68 | **6.52** / 6.29 / 6.28 | **6.76** / 6.52 / 6.09 | **10.74** | **8.63 / 8.56** |
| 16,384 | **12.16** / 12.14 / 12.25 | **4.09** / 4.08 / 3.53 | **4.09** / 4.12 / 3.34 | **6.78*** | **4.87 / 4.95*** |

*At `K = 16,384, S = 64 KiB` (1 GiB/block), the 64T diode benchmark shares a read-only input buffer (`shared_src`/`shared_in`) across worker streams (`steady = 26.45 GB/s`, `sustained = 6.78 GB/s`).*

At `K = 1,024` (`S = 1,408 B`, 64T), the **worker-0 extrapolated steady** diode sender rate (`steady_gbps = 64 × batch_bytes / worker_0_median_batch_time`, `bench_rateless.cpp:4737, 4803`, excluding once-per-epoch rebase) across all 5 measured 64T ISAs is **774.66 GB/s** (`AVX-512+GFNI`), **641.36 GB/s** (`AVX-512`), **679.47 GB/s** (`AVX2+GFNI`), **355.69 GB/s** (`AVX2`), and **221.39 GB/s** (`SSSE3`). *(Sample-population note: the top 3 ISAs ran 256 batches / `65,536` packets per worker in `--full` mode — yielding all-worker wall-clock `sustained_gbps` of `339.37 / 350.41 / 338.19 GB/s` — whereas `AVX2` and `SSSE3` 64T diode rows ran 8 batches / `2,048` packets in `--quick` mode, amortizing the epoch rebase over 32× fewer packets so their raw `sustained_gbps` of `54.83` and `47.10 GB/s` are not comparable to the full-epoch figures; Chart 6 Bottom-Right labels the worker-0 steady extrapolation explicitly.)* Receiver 64T rows are unaffected and apples-to-apples across all 5 ISAs: `LJ50` reaches **30.45 GB/s** (`AVX2`) and **20.77 GB/s** (`SSSE3`); `2-Ep 0xFFFF0000` reaches **25.92 GB/s** (`AVX2`) and **18.55 GB/s** (`SSSE3`). At `K = 4,096..16,384`, 64 concurrent streams appear to exceed total L3 capacity (256 MiB) and converge across ISAs (likely host memory-bandwidth bound).

### 2.4 Sequential `emit_repair_batch` vs. Single-Packet `emit_repair` & Random-ID Emission Guidance

> **Critical API Usage Guidance:** Serval's Mode 1 encoder automatically promotes sequential single-packet **`emit_repair(0, 1, 2, ...)`** into its persistent `dfs_dual_` right-sibling DFS leaf cache (`min(256, T)` rows per leaf: `256` rows for `K ≥ 256`, `64` rows for `K = 64`) across Tier 2 and Tier 3 (`T ≥ 32`, `single_emit_cache_rows > 0`), matching advancing **`emit_repair_batch(256)`** (which also traverses `dfs_dual_` on Tier-3 epoch-rebase paths and on Tier 2 for `T ≥ 512`, while `K = 64` Tier 2 and low-epoch Tier 3 batches use the direct Path-C planner). In [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv) (1 core `AVX-512+GFNI`, pinned CPU 40, **zero same-leaf hits carried across sequential windows**; *within* a timed `seq_single` window each promoted leaf supplies `leaf_size − 1` hits — `255` for `K ≥ 256`, `63` for `K = 64` — and Tier 1 supplies `180` 16-row micro-cache hits per `192` calls), sequential single-packet `emit_repair()` achieves **`95.1%–111.4%` parity** with advancing `emit_repair_batch(256)` at `S = 1,408 B` across `4,096` fresh advancing repairs (`16` leaves) — **`13.73–14.96 GB/s`** (`0.094–0.103 us/sym`) at `K = 1,024`, **`7.52–9.18 GB/s`** (`0.153–0.187 us/sym`) at `K = 4,096`, and **`6.31–6.49 GB/s`** (`0.217–0.223 us/sym`) at `K = 16,384` — and **`98.3%–106.8%` parity** at `S = 64 KiB` across `1,024` fresh advancing repairs (`4` leaves: **`5.24–6.10 GB/s`** across `K = 1,024..16,384`; at `K = 64`, `seq_single` reaches `24.79–24.91 GB/s` at `1,408 B` and `14.41–14.84 GB/s` at `64 KiB` in Tier 2/3, up to `115.5%` of Path-C `seq_batch`).
>
> Conversely, **isolated scattered random-ID `emit_repair()`** calls (`rand_single_*`, executed on a cleanly reset encoder with `dfs_valid_ == false` so both `cache_plane_` and `dfs_dual_` miss on every call) pay a full per-call subcoset evaluation: **`16.54–17.81 us/sym`** (`0.079–0.085 GB/s`) at `K = 1,024`, **`72.54–95.83 us/sym`** (`0.015–0.019 GB/s`) at `K = 4,096`, and **`270.2–389.4 us/sym`** (`0.0036–0.0052 GB/s`) at `K = 16,384` for `S = 1,408 B` (`2.37–41.5 ms/sym` / `0.0016–0.028 GB/s` for `S = 64 KiB`).
> - **Optical diodes / multicast carousels / bulk transfer:** Generate monotonically increasing `repair_id` values (`0, 1, 2, ...`) using **either `emit_repair_batch` (`count >= 16`, ideally `256`) or sequential `emit_repair()`** — prefer **`emit_repair_batch`** when you want multi-threaded single-block emission or peak Tier-1 (`K ≤ 128`: `26.54` vs. `13.75 GB/s` at `K = 64, 1,408 B`; `19.38` vs. `12.00 GB/s` at `64 KiB`) throughput.
> - **Selective-NACK retransmission of arbitrary non-contiguous ID lists:** Use **`emit_repair_set`** so the encoder groups targets into shared `w^1` micro-cosets and automatically switches to transposed sparse evaluation when targets are scattered.
> - **Why `repair_gen` 16-leaf window rates differ from `diode` `steady_gbps` & `sustained_gbps`:** In [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv), each timed sample sums **`16` consecutive fresh leaves** (`4,096` packets at `1,408 B`: `14.44` / `8.25` / `6.21 GB/s` `seq_batch` Tier 2 at `K = 1,024 / 4,096 / 16,384`), amortizing upper DFS interior-node transitions across the `T`-block. In [`results/serval_diode.csv`](results/serval_diode.csv), `steady_gbps` (`20.23` / `20.34` / `18.77 GB/s` Tier 2; `20.76` / `21.13` / `19.52 GB/s` `4B+333`) reports the **median 256-packet batch** time (note that `4B+333` starts `77` rows into a leaf and spans two leaves per batch). For full-run wall-clock `sustained_gbps`, Tier 2 runs cover `64,512 / 61,440 / 49,152` packets (`K = 1,024 / 4,096 / 16,384`) with **no epoch crossing** (`14.91 / 12.26 / 7.28 GB/s`), whereas full Tier 3 (`1M` and `4B+333`) runs cover `65,536` packets (`256` batches) including `1` epoch rebase (`15.22–15.25`, `11.43–11.48`, and `4.72–4.79 GB/s`).

---

## 3. File-Over-Time Streaming Delivery & Progressive Mode 2 ("CauchyCaterpillar Mode")

Real protocols rarely hold an entire file in RAM and encode/decode it in a single synchronous call. This section separates **encoder setup & online `ctz` IFFT latency**, **pure per-symbol repair emission ceiling**, **realistic file-recovery loss patterns**, and **progressive Mode 2 per-operation latency (`p50 / p99 / p99.9 us`)** against `Wirehair`, `RaptorQ`, `CauchyCaterpillar`, and `Siamese`.

### 3.1 Mode 1 Encoder Setup Latency & Online `ctz` IFFT Time-to-First-Repair (TTFR, 1 Core)

With Serval's online streaming API (`add_source_packet` + `finalize_source`), incremental `ctz`-butterfly `IFFT_0` work overlaps with packet arrival, cutting **post-last-source Time-to-First-Repair (TTFR)** by **`2.14×–5.58×`** (`1,408 B`) and **`1.48×–2.76×`** (`64 KiB`) compared to bulk time-through-first-repair (`serval_ttfr.csv` & `serval_stream_m1_setup.csv`):

**`S = 1,408 B` (1 Core, `AVX-512+GFNI` vs. `Wirehair` & `RaptorQ`):**

| `K` (File Size) | Serval Bulk Setup `p50` (GB/s) | Serval Online `add_src` `p50 / p99` | Serval Post-Last TTFR `p50` vs. Bulk TTFR (`Speedup`) | Wirehair V1 Reuse `p50` (GB/s) | Wirehair V2 Borrowed `p50` (GB/s) | RaptorQ `with_plan` `p50` (GB/s) | RaptorQ `plan_gen` (one-time) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 (90 KB) | **2.6 us** (35.15) | `0.06 / 0.68 us` | **1.7 us** (`finalize` only; `15.17 GB/s` tot) | 19.0 us (4.73) | 37.9 us (2.38) | 15.6 us (5.77) | 35.4 us |
| 256 (360 KB) | **12.9 us** (27.86) | `0.07 / 1.10 us` | **6.4 us** vs. `15.4 us` (**2.43×**) | — | — | — | — |
| 1,024 (1.44 MB) | **79.0 us** (18.26) | `0.06 / 1.35 us` | **38.2 us** vs. `91.6 us` (**2.40×**) | 331.5 us (4.35) | 536.7 us (2.69) | 322.5 us (4.47) | 681.3 us |
| 4,096 (5.77 MB) | **403.8 us** (14.28) | `0.06 / 1.31 us` | **223.3 us** vs. `479.0 us` (**2.14×**) | 2,532.9 us (2.28) | 2,578.2 us (2.24) | 2,339.5 us (2.47) | 3,158.3 us |
| 16,384 (23.1 MB) | **6,420 us** (3.59) | `0.10 / 1.36 us` | **1,330 us** vs. `7,425 us` (**5.58×**) | 22,248 us (1.04) | 16,842 us (1.37) | 11,705 us (1.97) | 15,572 us |
| 65,536 (92.3 MB) | **45,148 us** (2.04) | `0.09 / 1.36 us` | **12,826 us** (`finalize` only; `2.71 GB/s` tot) | `unsupported_K` | `unsupported_K` | `unsupported_K` | — |

**`S = 64 KiB` Bulk Files (1 Core & 64-Core Single-File Setup, `AVX-512+GFNI` vs. Competitors):**

| `K` (File Size) | Serval Bulk 1T `p50` (GB/s) | Serval Post-Last TTFR 1T `p50` vs. Bulk TTFR (`Speedup`) | Serval Bulk 64T `p50` (GB/s) | Wirehair V1 Reuse 1T `p50` (GB/s) | Wirehair V2 Borrowed 1T `p50` (GB/s) | RaptorQ `with_plan` 1T* `p50` (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 (4 MiB) | **114 us** (36.69) | **96 us** (`finalize` only) | — | 941 us (4.46) | 1,516 us (2.77) | 1,400 us (2.99) |
| 1,024 (64 MiB) | **8.97 ms** (7.48) | **7.25 ms** vs. `10.75 ms` (**1.48×**) | **1.81 ms** (37.11) | 30.96 ms (2.17) | 36.57 ms (1.84) | 70.84 ms (0.95) |
| 4,096 (256 MiB) | **46.32 ms** (5.80) | **30.73 ms** vs. `51.40 ms` (**1.67×**) | **6.94 ms** (38.66) | 137.31 ms (1.95) | 159.65 ms (1.68) | 340.55 ms (0.79) |
| 16,384 (1 GiB) | **250.31 ms** (4.29) | **134.71 ms** vs. `282.14 ms` (**2.09×**) | **61.78 ms** (17.38) | 661.31 ms (1.62) | 674.58 ms (1.59) | 1,527.41 ms (0.70) |
| 65,536 (4 GiB) | **1,464.4 ms** (2.93) | **773.1 ms** (`finalize` only) | **382.6 ms** (11.23) | `unsupported_K` | `unsupported_K` | `unsupported_K` |

*Methodology note: Column 2 (`serval_stream_m1_setup.csv`) times `encode_block` setup alone, whereas TTFR speedups (`serval_ttfr.csv`, `K = 256..16,384`) include emitting the first repair packet `emit_repair(0)` on both the online post-last path and the bulk path (`bulk_ttfr_p50` shown alongside). RaptorQ `S = 64 KiB` uses `T = 65,528 B` (`Al = 8`). On `AVX2` (1T), Serval online TTFR speedup is `2.66×–3.33×` (`1,408 B`) and `1.73×–3.06×` (`64 KiB`).*

### 3.2 Pure Per-Symbol Repair Emission Ceiling (1 Core, `AVX-512+GFNI`)

Once setup finishes, how fast can each codec emit fresh repair symbols across Tier 1, Tier 2, Tier 3, and the `1B` horizon? Below we compare all three advancing/scattered modes from [`results/serval_stream_m1_repair_gen.csv`](results/serval_stream_m1_repair_gen.csv) (1 core `AVX-512+GFNI`, pinned CPU 40, zero cross-window same-leaf hits; clean-reset `rand_single`) directly against `Wirehair V1/V2` and `RaptorQ` (`results/competitors/competitor_streaming_file.csv`):

| `K` | `S` | Horizon / Tier | Serval Advancing Seq `emit_repair_batch` (`us/sym` / `Mpps` / `GB/s`) | Serval Advancing Seq Single `emit_repair` (1 call/pkt, `us/sym` / `Mpps` / `GB/s`) | Serval Isolated Random `emit_repair` (`us/sym` / `GB/s`) | Wirehair V1 Consecutive* (`us/sym` / `Mpps` / `GB/s`) | Wirehair V2 Consecutive* (`us/sym` / `Mpps` / `GB/s`) | RaptorQ Consecutive* (`us/sym` / `Mpps` / `GB/s`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | Tier 1 (`GF(2^8)`) | **0.053 us** / **18.85** / **26.54** | 0.102 us / 9.77 / 13.75 | 1.26 us / 1.114 | 0.087 us / 11.46 / 16.14 | 0.109 us / 9.21 / 12.97 | 0.152 us / 6.58 / 9.27 |
| 1,024 | 1,408 B | Tier 2 (`GF(2^16)`) | **0.098 us** / **10.25** / **14.44** | **0.103 us** / **9.75** / **13.73** | 17.81 us / 0.079 | 0.119 us / 8.44 / 11.88 | 0.137 us / 7.32 / 10.30 | 0.193 us / 5.18 / 7.29 |
| 1,024 | 1,408 B | Tier 3 (`100K–131K`*) | **0.097 us** / **10.26** / **14.45** | **0.094 us** / **10.63** / **14.96** | 16.76 us / 0.084 | 0.120 us / 8.31 / 11.69 | 0.116 us / 8.65 / 12.18 | 0.179 us / 5.58 / 7.86 |
| 1,024 | 1,408 B | Horizon `1B` | **0.093 us** / **10.79** / **15.19** | **0.096 us** / **10.43** / **14.69** | 16.54 us / 0.085 | 0.112 us / 8.96 / 12.61 | 0.111 us / 8.97 / 12.63 | `unsupported_horizon` |
| 4,096 | 1,408 B | Tier 2 (`GF(2^16)`) | 0.171 us / 5.86 / 8.25 | 0.153 us / 6.52 / 9.18 | 95.83 us / 0.015 | 0.137 us / 7.32 / 10.30 | **0.124 us** / **8.07** / **11.37** | 0.205 us / 4.87 / 6.86 |
| 16,384 | 1,408 B | Tier 2 (`GF(2^16)`) | 0.227 us / 4.41 / 6.21 | 0.223 us / 4.48 / 6.31 | 389.36 us / 0.0036 | **0.161 us** / **6.22** / **8.76** | 0.162 us / 6.17 / 8.69 | 0.236 us / 4.24 / 5.97 |
| 1,024 | 64 KiB | Tier 2 (`GF(2^16)`) | 12.27 us / 0.081 / 5.34 | **11.71 us** / **0.085** / **5.60** | 2,526 us / 0.026 | 12.02 us / 0.083 / 5.45 | 14.13 us / 0.071 / 4.64 | 17.17 us / 0.058 / 3.82 |
| 1,024 | 64 KiB | Horizon `1B` | 11.48 us / 0.087 / 5.71 | **10.74 us** / **0.093** / **6.10** | 2,372 us / 0.028 | 13.45 us / 0.074 / 4.87 | 12.16 us / 0.082 / 5.39 | `unsupported_horizon` |
| 4,096 | 64 KiB | Tier 2 (`GF(2^16)`) | 11.91 us / 0.084 / 5.50 | **11.86 us** / **0.084** / **5.52** | 9,569 us / 0.0068 | 16.27 us / 0.061 / 4.03 | 17.35 us / 0.058 / 3.78 | 21.55 us / 0.046 / 3.04 |

*\*Starting-offset, window-advance & random-ID note: Serval `serval_stream_m1_repair_gen.csv` measures windows of `fresh_count = 4,096` packets (`16` leaves of `256` for `K ≥ 256`; `64` leaves of `64` for `K = 64` Tier 2/3) at `1,408 B`, `fresh_count = 1,024` packets (`4` leaves of `256` for `K ≥ 256`; `16` leaves of `64` for `K = 64` Tier 2/3) at `64 KiB`, and `fresh_count = 192` packets (`3` blocks of `64`) for `K = 64` Tier 1 (`[64..255]`). Recorded `start_coord` is each row's exact initial sequential window start (`64` for Tier 1; `512 / 1,280 / 4,352 / 16,640` for Tier 2 `K = 64 / 1K / 4K / 16K`; `131,328` inside Tier 3 epoch `2`; `1,000,000,000` inside epoch `15,258`), and Tier 2/3 warmups and timed samples advance by `fresh_count` across `[stream_lo, stream_hi)` (wrapping to `stream_lo` inside the same epoch; zero same-leaf hits carried across windows). For `rand_single_*` (`M_rand = 64` at `1,408 B`, `16` at `64 KiB`), the encoder is reset cleanly (`dfs_valid_ == false`) and adjacent draws (including wraparound) always land in distinct `T`-blocks with `(coord & 15) != 0`; outside Tier 1 all `M_rand` draws also occupy pairwise distinct `256`-row regions, while Tier 1 (`K = 64`) cycles across the `3` 64-row blocks (`11` non-eviction 16-row subcosets in `[64..239]`). All `26/26` rows pass full-window `memcmp` plus uncached single-packet leaf cross-checks (`verified = 1`, including `K = 64` Tier 2/3 and `K = 16,384, 64 KiB` archived in the CSV). Competitor columns replay fixed starting IDs (`64`, `T`, `100,000`, `1,000,000,000`) on every repetition: Wirehair loops over `512` (`1,408 B` with `K ≥ 1,024`) or `128` (`K = 64` at `1,408 B`, and all `64 KiB` rows) individual `wirehair_encode()` / `wirehair_v2_encode()` calls (`bench_wirehair.cpp:1250`), while RaptorQ coalesces those `512` or `128` consecutive IDs into **one** `repair_packets()` call (`bench_raptorq.cpp:872`, `raptorq_ffi/src/lib.rs:60`).*

**Takeaway:** With automatic sequential `dfs_dual_` promotion, Serval's **single-packet `emit_repair()` (1 call/pkt)** matches advancing `emit_repair_batch(256)` across Tier 2 and Tier 3 (`95.1%–111.4%` parity at `1,408 B`, `98.3%–106.8%` at `64 KiB` for `K ≥ 1,024`). At **`K = 1,024` (`1,408 B`)**, `seq_single` (`13.73–14.96 GB/s`) beats Wirehair V1/V2 (`10.30–12.63 GB/s`) by **`1.16×–1.33×`** and RaptorQ (`7.29–7.86 GB/s`) by **`1.88×–1.90×`**, while `seq_batch` (`14.44–15.19 GB/s`) beats Wirehair V1/V2 by **`1.19×–1.40×`** and RaptorQ by **`1.84×–1.98×`**, with flat throughput out to `1B` (`14.69 / 15.19 GB/s`). At **`K = 4,096..16,384` (`1,408 B`)** over `16` advancing fresh leaves, Serval (`6.31–9.18 GB/s` `seq_single` and `6.21–8.25 GB/s` `seq_batch`; still **`1.06×–1.34×`** single and **`1.04×–1.20×`** batch faster than RaptorQ's `5.97–6.86 GB/s`) trails Wirehair V1/V2's `O(1)` sparse XOR combiner (`8.69–11.37 GB/s`), whereas at **`64 KiB` (`K = 1,024..4,096`)** Serval `seq_single` (`5.52–6.10 GB/s`) beats Wirehair V1/V2 (`3.78–5.45 GB/s`) by **`1.03×–1.46×`** and RaptorQ (`3.04–3.82 GB/s`) by **`1.47×–1.82×`** across every row (while `seq_batch` runs `5.34–5.71 GB/s`, **`0.98×–1.46×`** Wirehair and **`1.40×–1.81×`** RaptorQ — and both hold `5.37–5.73 GB/s` at `K = 16,384, 64 KiB`). Only **isolated scattered random-ID** `emit_repair()` calls (`16.5–389 us/sym` at `1,408 B`) incur per-call `O(T)` subcoset misses; pass NACK lists to `emit_repair_set` instead.

### 3.3 Real-World Loss-Pattern File Recovery (1 Core, `S = 1,408 B` & `64 KiB`)

Effective payload decode goodput (`GB/s`, higher is better) across 6 realistic network loss patterns (`serval_stream_m1_recovery.csv` vs. `competitor_streaming_file.csv`; note: `Burst 20%` at `K = 1,024` erases `204` sources for Serval vs. `205` for competitors):

| `K`, `S` | Loss Pattern | Serval (`AVX-512+GFNI`) | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ (`cberner`) | Winner |
|---|---|---:|---:|---:|---:|---|
| `1,024`, `1,408 B` | Random `1%` | **14.75 GB/s** (`97.7 us`) | 1.67 (`860.8 us`) | 2.43 (`592.3 us`) | 1.30 (`1,106 us`) | **Serval (6.1×–11.3×)** |
| `1,024`, `1,408 B` | Random `5%` | **10.11 GB/s** (`142.6 us`) | 1.67 (`862.1 us`) | 2.42 (`596.8 us`) | 1.28 (`1,125 us`) | **Serval (4.2×–7.9×)** |
| `1,024`, `1,408 B` | Burst `20%` | **7.02 GB/s** (`205.3 us`) | 1.65 (`874.4 us`) | 2.40 (`600.8 us`) | 1.30 (`1,110 us`) | **Serval (2.9×–5.4×)** |
| `1,024`, `1,408 B` | Random `50%` | **5.31 GB/s** (`271.4 us`) | 1.61 (`892.9 us`) | 2.31 (`624.8 us`) | 1.07 (`1,343 us`) | **Serval (2.3×–4.9×)** |
| `1,024`, `1,408 B` | Random `99%` | 0.55 (`2,639 us`) | 1.55 (`929.1 us`) | **2.06 GB/s** (`700.6 us`) | 1.17 (`1,236 us`) | **Wirehair V2 (3.8×)** |
| `1,024`, `1,408 B` | Late-Join `100% @ 1B` | **4.28 GB/s** (`337.0 us`) | 1.53 (`942.9 us`) | 1.95 (`741.3 us`) | `unsupported_horizon` | **Serval (2.2×–2.8×)** |
| `4,096`, `1,408 B` | Random `1%` | **10.23 GB/s** (`563.5 us`) | 1.19 (`4,840 us`) | 1.85 (`3,112 us`) | 0.88 (`6,575 us`) | **Serval (5.5×–11.7×)** |
| `4,096`, `1,408 B` | Random `5%` | **5.25 GB/s** (`1,099 us`) | 1.17 (`4,931 us`) | 1.97 (`2,930 us`) | 0.89 (`6,499 us`) | **Serval (2.7×–5.9×)** |
| `4,096`, `1,408 B` | Burst `20%` | **4.95 GB/s** (`1,166 us`) | 1.37 (`4,203 us`) | 1.76 (`3,285 us`) | 0.82 (`7,005 us`) | **Serval (2.8×–6.0×)** |
| `4,096`, `1,408 B` | Random `50%` | **3.63 GB/s** (`1,588 us`) | 0.99 (`5,800 us`) | 1.50 (`3,852 us`) | 0.79 (`7,292 us`) | **Serval (2.4×–4.6×)** |
| `4,096`, `1,408 B` | Random `99%` | 0.32 (`17.86 ms`) | 1.13 (`5.09 ms`) | **1.79 GB/s** (`3.22 ms`) | 0.90 (`6.41 ms`) | **Wirehair V2 (5.6×)** |
| `4,096`, `1,408 B` | Late-Join `100% @ 1B` | **2.18 GB/s** (`2,641 us`) | 1.09 (`5,314 us`) | 1.29 (`4,485 us`) | `unsupported_horizon` | **Serval (1.7×–2.0×)** |
| `16,384`, `1,408 B` | Random `1%` | **3.29 GB/s** (`7.01 ms`) | 0.85 (`27.12 ms`) | 0.94 (`24.63 ms`) | 0.54 (`42.94 ms`) | **Serval (3.5×–6.1×)** |
| `16,384`, `1,408 B` | Random `50%` | **1.52 GB/s** (`15.13 ms`) | 0.61 (`37.67 ms`) | 1.14 (`20.23 ms`) | 0.53 (`43.77 ms`) | **Serval (1.3×–2.9×)** |
| `16,384`, `1,408 B` | Random `99%` | 0.23 (`100.9 ms`) | 0.60 (`38.42 ms`) | **0.88 GB/s** (`26.21 ms`) | 0.39 (`58.66 ms`) | **Wirehair V2 (3.9×)** |
| `16,384`, `1,408 B` | Late-Join `100% @ 1B` | **2.01 GB/s** (`11.48 ms`) | 0.66 (`34.86 ms`) | 0.97 (`23.70 ms`) | `unsupported_horizon` | **Serval (2.1×–3.0×)** |
| `1,024`, `64 KiB` | Random `5%` | **4.70 GB/s** (`14.27 ms`) | 1.12 (`60.16 ms`) | 1.06 (`63.53 ms`) | 0.86 (`77.92 ms`) | **Serval (4.2×–5.5×)** |
| `1,024`, `64 KiB` | Random `50%` | **3.65 GB/s** (`18.39 ms`) | 1.13 (`59.16 ms`) | 1.01 (`66.60 ms`) | 0.79 (`85.48 ms`) | **Serval (3.2×–4.6×)** |
| `1,024`, `64 KiB` | Late-Join `100% @ 1B` | **4.06 GB/s** (`16.55 ms`) | 1.01 (`66.27 ms`) | 0.94 (`71.50 ms`) | `unsupported_horizon` | **Serval (4.0×–4.3×)** |
| `4,096`, `64 KiB` | Random `50%` | **3.04 GB/s** (`88.33 ms`) | 0.98 (`272.6 ms`) | 1.09 (`247.2 ms`) | 0.67 (`401.8 ms`) | **Serval (2.8×–4.5×)** |
| `4,096`, `64 KiB` | Late-Join `100% @ 1B` | **3.35 GB/s** (`80.20 ms`) | 0.88 (`304.3 ms`) | 0.80 (`334.3 ms`) | `unsupported_horizon` | **Serval (3.8×–4.2×)** |

**Why Serval shines at `1%–50%` and `late_join_1B`, while Wirehair wins at `99%` scattered random loss:**
Serval's `RegimeA_Direct`/`RegimeA_Residual` scales linearly with actual erasures (`e_0`), and `RegimeB_Dense` solves contiguous late-join blocks at `1B` with a single shifted-`GF(2^16)` FFT block (`4.28 GB/s`). Under **99% uniformly scattered random loss** (`K = 1,024` spread across `105,000` distinct packet IDs with only ~1% density), Serval switches to `RegimeC_Sparse` binary subproduct trees (`O(K log^2 K)` scalar + `GF(2^32)` field work), whereas Wirehair's binary XOR LDPC graph stays roughly loss-rate invariant. Note also that Wirehair V2 hit `+1` extra-packet overhead on `late_join_1m` (`K = 1,024`), whereas Serval needed `0` extra packets across every single test.

### 3.4 Progressive Mode 2 Streaming ("CauchyCaterpillar Mode", 1 Core)

For interactive real-time media, games, and QUIC datagrams, what matters is per-packet `add_source_packet` ingestion latency, per-packet `emit_repair` tail latency (`p50 / p99 / p99.9 us`), and recovery latency (`serval_stream_m2_progressive.csv` vs. `competitor_progressive_m2.csv`).

*Cross-protocol disclosure (read before comparing columns):*
- *`add_src` `p50 / p99 / p99.9 us` & `emit_repair` `p50 / p99 / p99.9 us` are per-call latency distributions (note on `add_src` `GB/s`: Serval times the full ingestion loop at `bench_rateless.cpp:3899`, whereas `Siamese` times `add + remove_before` using mean per-call latency at `bench_siamese.cpp:649`).*
- *`emit_repair` `Mpps / GB/s` uses **different bases**: Serval times a stationary full-window 128-repair batch (`bench_rateless.cpp:3942`), whereas `CauchyCaterpillar` and `Siamese` derive `Mpps / GB/s` from median single-emit latency on an advancing window (`bench_siamese.cpp:721`).*
- *First-recovery `p50` also uses **different loss traces**: Serval's `staggered_first_rec_p50_us` (`bench_rateless.cpp:4036`) times recovery on a trace containing **three multi-packet bursts** (e.g., three `8`-erasure bursts at `W = 128`), whereas `CauchyCaterpillar` (`bench_ccat.cpp:700`) and `Siamese` (`bench_siamese.cpp:689`) time recovery of **one single missing packet from one covering repair**. They are reported for per-codec reference only — not as a matched head-to-head ranking.*

| Codec | `W` | `S` | `add_src` `p50 / p99 / p99.9` (`GB/s`) | `emit_repair` `p50 / p99 / p99.9` (Basis: *see note*) | First-Recovery `p50` (*distinct loss traces*) |
|---|---:|---:|---:|---:|---:|
| **Serval** (`AVX-512+GFNI`, 25%) | 128 | 1,408 B | **0.03 / 0.06 / 0.19 us** (`72.93`) | **0.77** / 4.83 / **5.18 us** (batch: `3.26 Mpps / 4.59 GB/s`) | 14.33 us *(3×8-pkt bursts)* |
| **CauchyCaterpillar** (`AVX2`) | 128 | 1,408 B | 0.06 / 0.36 / 0.93 us (`12.25`) | 2.32 / 5.84 / 22.94 us (med-1: `0.43 Mpps / 0.61 GB/s`) | 2.34 us *(1 missing pkt)* |
| **Siamese** (`AVX2`) | 128 | 1,408 B | 0.07 / 0.40 / 11.09 us (`9.82`) | 0.99 / **1.94** / 18.95 us (med-1: `1.01 Mpps / 1.42 GB/s`) | 5.85 us *(1 missing pkt)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 256 | 1,408 B | **0.03 / 0.05 / 0.07 us** (`68.64`) | **0.93** / 14.78 / **15.29 us** (batch: `3.92 Mpps / 5.52 GB/s`) | 42.85 us *(3×16-pkt bursts)* |
| **CauchyCaterpillar** (`AVX2`) | 256 | 1,408 B | `unsupported_W` (`max 192`) | `unsupported_W` | `unsupported_W` |
| **Siamese** (`AVX2`) | 256 | 1,408 B | 0.06 / 0.39 / 8.37 us (`12.82`) | 1.19 / **1.68** / 17.86 us (med-1: `0.84 Mpps / 1.18 GB/s`) | 11.88 us *(1 missing pkt)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 1,024 | 1,408 B | **0.03 / 0.06 / 0.08 us** (`62.84`) | **1.08** / 14.36 / **15.19 us** (batch: `0.83 Mpps / 1.16 GB/s`) | 69.80 us *(3×16-pkt bursts)* |
| **Siamese** (`AVX2`) | 1,024 | 1,408 B | 0.07 / 0.38 / 10.55 us (`9.90`) | 2.87 / **4.79** / 60.30 us (med-1: `0.35 Mpps / 0.49 GB/s`) | 49.55 us *(1 missing pkt)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 4,096 | 1,408 B | **0.03 / 0.06 / 0.13 us** (`64.66`) | **2.44 / 18.00 / 25.56 us** (batch: `0.27 Mpps / 0.38 GB/s`) | 193.29 us *(3×16-pkt bursts)* |
| **Siamese** (`AVX2`) | 4,096 | 1,408 B | 0.19 / 0.87 / 10.81 us (`5.92`) | 11.97 / 19.79 / 332.98 us (med-1: `0.08 Mpps / 0.12 GB/s`) | 229.85 us *(1 missing pkt)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 16,384 | 1,408 B | **0.03 / 0.33 / 0.39 us** (`17.84`) | **20.17 / 40.09 / 47.69 us** (batch: `0.05 Mpps / 0.07 GB/s`) | 756.05 us *(3×16-pkt bursts)* |
| **Siamese** (`AVX2`) | 16,384 | 1,408 B | `unsupported_W` (`max 16,000`) | `unsupported_W` | `unsupported_W` |
| **Serval** (`AVX-512+GFNI`, 25%) | 128 | 64 KiB | **1.82 / 3.17 / 3.98 us** (`39.49`) | 48.02 / 391.81 / 429.93 us (batch: `0.05 Mpps / 3.05 GB/s`) | 883.2 us *(3×8-pkt bursts)* |
| **CauchyCaterpillar** (`AVX2`) | 128 | 64 KiB | 2.62 / 13.72 / 15.72 us (`20.55`) | 131.32 / 292.17 / 359.01 us (med-1: `0.008 Mpps / 0.50 GB/s`) | 352.7 us *(1 missing pkt)* |
| **Siamese** (`AVX2`) | 128 | 64 KiB | 2.31 / 14.48 / 18.11 us (`16.46`) | **43.54 / 77.76 / 341.08 us** (med-1: `0.023 Mpps / 1.51 GB/s`) | 783.9 us *(1 missing pkt)* |
| **Serval** (`AVX-512+GFNI`, 25%) | 4,096 | 64 KiB | **3.38 / 4.13 / 6.47 us** (`17.23`) | **149.18 / 2,397 / 2,876 us** (batch: `0.12 GB/s`) | 36,869 us *(3×16-pkt bursts)* |
| **Siamese** (`AVX2`) | 4,096 | 64 KiB | 4.56 / 28.88 / 57.33 us (`7.56`) | 1,489 / 8,953 / 26,375 us (med-1: `0.044 GB/s`) | 26,658 us *(1 missing pkt)* |

**Key Tradeoff (Like-for-Like Percentiles):** Serval's chunked `Flat256` + `V_4` micro-coset amortization keeps `add_source_packet` median at `0.030 us` (`2.0×–2.3×` faster than `CauchyCaterpillar`'s `0.060 us` and `Siamese`'s `0.070 us` at `W = 128`, with `6.0×–6.6×` tighter `p99`) and keeps `emit_repair` `p99.9` **`1.17×–13.03×` tighter** than Siamese across `W = 128..4,096` (`1,408 B`: `1.17×` at `W = 256`, `3.65×` at `W = 128`, `3.97×` at `W = 1,024`, `13.03×` at `W = 4,096`). At `W = 128..1,024`, however, Siamese's unbatched single-emit `p99` (`1.68–4.79 us`) avoids Serval's periodic `14–15 us` micro-coset refill spikes. At `W = 4,096` (`1,408 B`), Serval delivers lower latency across every single `add_src` and `emit_repair` percentile (`p50`, `p99`, and `p99.9`).

---

## 4. Mode 1 Block Fountain vs. Competitors (`Wirehair`, `RaptorQ`, `Fecal`)

![Serval Mode 1 Multi-ISA CPU Throughput Scaling](docs/charts/mode1_isa_scaling.png)

![Mode 1 Block Fountain: Serval vs. Wirehair, RaptorQ & Fecal](docs/charts/mode1_vs_competitors.png)

### 4.1 Full Mode 1 Sweep: `K = 64..262,144`, `S = 1,408 B` & `64 KiB` (1 Core, `Enc / Dec GB/s`)

**`S = 1,408 B` (QUIC / UDP MTU Payload):**

| Loss | `K` | Serval `AVX-512+GFNI` | Serval `AVX2` | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ (`cberner`) | Fecal (`AVX2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **5%** | 64 | **29.79 / 40.34** | 14.97 / 29.21 | 4.17 / 1.57 | 2.63 / 2.32 | 5.59 / 1.81 | 22.89 / 18.94 |
| **5%** | 1,024 | **15.58 / 11.22** | 8.37 / 4.93 | 4.26 / 1.70 | 2.60 / 2.35 | 4.28 / 0.99 | 9.63 / 5.59 |
| **5%** | 4,096 | **11.43 / 5.42** | 5.65 / 2.31 | 3.05 / 1.17 | 2.51 / 2.14 | 1.18 / 0.46 | 3.18 / 1.58 |
| **5%** | 16,384 | **3.26 / 2.70** | 1.61 / 1.10 | 1.27 / 0.77 | 1.39 / 1.09 | 0.58 / 0.57 | 0.66 / 0.38 |
| **5%** | 50,000 | **1.61 / 1.50** | 1.04 / 0.64 | 0.75 / 0.54 | 0.83 / 0.61 | 0.59 / 0.35 | 0.06 / 0.05 |
| **5%** | 65,536 | **1.85 / 1.61** | 1.28 / 0.81 | `unsupported_K` | `unsupported_K` | `unsupported_K` | 0.04 / 0.03 |
| **5%** | 262,144 | **2.10 / 1.08** | 1.18 / 0.67 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 64 | **19.39 / 8.16** | 8.55 / 3.07 | 4.18 / 1.71 | 2.36 / 2.04 | 4.07 / 1.61 | 6.31 / 2.37 |
| **50%** | 1,024 | **9.59 / 5.43** | 4.74 / 2.72 | 3.60 / 1.57 | 2.32 / 2.28 | 3.11 / 0.86 | 1.52 / 0.17 |
| **50%** | 4,096 | **4.97 / 3.58** | 2.32 / 1.62 | 2.56 / 1.19 | 2.32 / 1.95 | 0.99 / 0.36 | 0.35 / 0.03 |
| **50%** | 16,384 | **2.05 / 1.49** | 1.22 / 0.81 | 1.17 / 0.68 | 1.28 / 1.10 | 0.78 / 0.49 | 0.07 / 0.002 |
| **50%** | 50,000 | **1.18 / 0.98** | 0.76 / 0.50 | 0.66 / 0.50 | 0.75 / 0.61 | 0.51 / 0.29 | `skipped_slow` |
| **50%** | 65,536 | **1.43 / 1.11** | 0.95 / 0.53 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 262,144 | **1.38 / 0.75** | 0.82 / 0.44 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 64 | 1.68 / 1.71 | 0.94 / 1.02 | 3.64 / 1.66 | 2.01 / **2.02** | **3.72** / 1.14 | **3.79** / 0.74 |
| **99%** | 1,024 | 0.57 / 0.57 | 0.33 / 0.29 | **3.15** / 1.55 | 2.08 / **2.23** | 2.45 / 0.81 | 0.75 / 0.05 |
| **99%** | 4,096 | 0.36 / 0.31 | 0.21 / 0.20 | **2.22** / 1.23 | 1.80 / **1.67** | 0.72 / 0.36 | 0.17 / 0.007 |
| **99%** | 16,384 | 0.26 / 0.24 | 0.15 / 0.14 | 0.92 / 0.72 | 0.97 / **1.06** | **0.99** / 0.42 | `skipped_slow` |
| **99%** | 50,000 | 0.14 / 0.12 | 0.09 / 0.08 | 0.60 / 0.45 | **0.64 / 0.56** | 0.42 / 0.26 | `skipped_slow` |
| **99%** | 65,536 | **0.17 / 0.16** | 0.12 / 0.10 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 262,144 | **0.11 / 0.10** | 0.07 / 0.07 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |

**`S = 64 KiB` (Bulk Storage / Tensor Chunk; RaptorQ at `65,528 B`):**

| Loss | `K` | Serval `AVX-512+GFNI` | Serval `AVX2` | Wirehair V1 (`reuse`) | Wirehair V2 (`borrowed`) | RaptorQ* (`cberner`) | Fecal (`AVX2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **5%** | 64 | **29.77** / 6.08 | 14.76 / 1.29 | 4.45 / 1.81 | 2.73 / 2.33 | 2.77 / 2.34 | 22.36 / **23.85** |
| **5%** | 1,024 | **5.42 / 4.50** | 4.73 / 2.42 | 2.48 / 1.18 | 1.57 / 1.17 | 0.76 / 0.82 | 3.97 / 2.91 |
| **5%** | 4,096 | **4.93 / 3.47** | 3.11 / 1.59 | 1.90 / 1.10 | 1.61 / 1.07 | 0.74 / 0.65 | 1.27 / 0.88 |
| **5%** | 16,384 | **3.69 / 2.45** | 1.34 / 1.27 | 1.56 / 0.96 | 1.62 / 1.18 | 0.63 / 0.63 | 0.32 / 0.22 |
| **5%** | 50,000 | **2.07 / 1.51** | 0.84 / 0.85 | 1.41 / 0.87 | 1.29 / 0.94 | 0.60 / 0.55 | `skipped_slow` |
| **5%** | 65,536 | **2.88 / 1.96** | 1.00 / 0.99 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **5%** | 262,144 | **3.45 / 1.28** | 0.91 / 0.83 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 64 | **20.46 / 11.40** | 8.59 / 3.46 | 3.89 / 1.71 | 2.44 / 2.17 | 2.51 / 1.94 | 4.86 / 2.65 |
| **50%** | 1,024 | **4.35 / 4.19** | 2.89 / 2.24 | 1.91 / 1.05 | 1.63 / 1.05 | 0.78 / 0.82 | 0.60 / 0.14 |
| **50%** | 4,096 | **3.22 / 2.95** | 1.76 / 1.55 | 1.44 / 0.97 | 1.31 / 1.06 | 0.67 / 0.65 | 0.12 / 0.02 |
| **50%** | 16,384 | **2.19 / 1.68** | 0.93 / 0.94 | 1.35 / 0.93 | 1.34 / 1.01 | 0.58 / 0.59 | `skipped_slow` |
| **50%** | 50,000 | **1.56 / 1.20** | 0.66 / 0.53 | 1.18 / 0.80 | 1.08 / 0.89 | 0.54 / 0.54 | `skipped_slow` |
| **50%** | 65,536 | **2.05 / 1.38** | 0.79 / 0.60 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `skipped_slow` |
| **50%** | 262,144 | **2.00 / 0.93** | 0.69 / 0.54 | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 64 | 2.26 / **2.32** | 1.07 / 1.24 | **3.22** / 1.60 | 2.25 / 2.04 | 1.81 / 1.41 | 2.70 / 0.94 |
| **99%** | 1,024 | 0.70 / 0.40 | 0.36 / 0.29 | **1.67 / 1.08** | 1.11 / 0.99 | 0.72 / 0.72 | 0.33 / 0.03 |
| **99%** | 4,096 | 0.47 / 0.27 | 0.24 / 0.19 | **1.23** / 0.89 | 1.07 / **0.90** | 0.59 / 0.63 | `skipped_slow` |
| **99%** | 16,384 | 0.33 / 0.18 | 0.17 / 0.11 | **1.15** / 0.85 | 1.14 / **1.03** | 0.54 / 0.53 | `skipped_slow` |
| **99%** | 50,000 | `skipped_slow` | `skipped_slow` | **0.96** / 0.72 | 0.93 / **0.81** | 0.51 / 0.49 | `skipped_slow` |
| **99%** | 65,536 | `skipped_slow` | `skipped_slow` | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |
| **99%** | 262,144 | `skipped_slow` | `skipped_slow` | `unsupported_K` | `unsupported_K` | `unsupported_K` | `unsupported_K` |

*Note on `K = 64, S = 64 KiB, 5%` loss (`6.08 GB/s` decode vs. `11.40 GB/s` at `50%`): the seeded `5%` trace erases `e_0 = 1` packet (vs. `e_0 = 32` at `50%`); `RegimeA_Direct` evaluates `1 × 64` direct Cauchy row across a 4 MiB working set with unbatched `64 KiB` stride streaming, whereas at `50%`, `RegimeA_Residual` switches to cache-blocked FFT evaluation (`1.88×` faster). Also at `K = 50,000, S = 64 KiB` vs. `K = 65,536`, power-of-two `K = 65,536` runs faster because shortened non-pow2 `K = 50,000` still operates on the `T = 65,536` transform domain while delivering `0.76×` the payload bytes.*

### 4.2 Horizon Sweep (`max_packet_id` up to `4,000,000,000`, `K = 1,024`, `S = 1,408 B`, 1T)

From [`results/serval_horizon.csv`](results/serval_horizon.csv), Serval's workspace memory is independent of `max_packet_id` across 6 orders of magnitude (`2,048` → `4,000,000,000`): sparse scattered decode stays nearly constant (`1.06–1.10 GB/s` `AVX-512+GFNI` across `524K → 4B`), while dense 50%-loss decode steps down moderately at Tier 3 (`65,536`) and across high coordinates (`5.46 → 3.71 GB/s` on `AVX-512+GFNI`; `4.29 → 2.43 GB/s`, `-43%`, on pure `AVX-512`):

| Sweep | `max_packet_id` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `horizon_dense` (50% loss) | `2,048` | **5.184** | 4.130 | 3.911 | 2.585 | 1.564 | 1.457 |
| `horizon_dense` (50% loss) | `10,000` | **5.459** | 4.289 | 4.129 | 2.659 | 1.587 | 1.448 |
| `horizon_dense` (50% loss) | `100,000` (Tier 3) | **4.214** | 3.379 | 3.395 | 2.228 | 1.407 | 1.269 |
| `horizon_dense` (50% loss) | `1,000,000` | **4.433** | 3.420 | 3.317 | 2.141 | 1.282 | 1.157 |
| `horizon_dense` (50% loss) | `5,000,000` | **4.235** | 3.198 | 3.095 | 1.974 | 1.214 | 1.074 |
| `horizon_dense` (50% loss) | `1,000,000,000` | **4.263** | 3.066 | 2.882 | 1.906 | 1.137 | 0.978 |
| `horizon_dense` (50% loss) | `4,000,000,000` | **3.708** | 2.433 | 2.564 | 1.749 | 0.970 | 0.941 |
| `horizon_sparse` (scattered) | `524,288` | **1.096** | 0.893 | 0.844 | 0.586 | 0.414 | 0.315 |
| `horizon_sparse` (scattered) | `1,000,000` | **1.055** | 0.889 | 0.882 | 0.611 | 0.398 | 0.352 |
| `horizon_sparse` (scattered) | `5,000,000` | **1.096** | 0.890 | 0.809 | 0.616 | 0.362 | 0.321 |
| `horizon_sparse` (scattered) | `1,000,000,000` | **1.064** | 0.871 | 0.849 | 0.600 | 0.405 | 0.366 |
| `horizon_sparse` (scattered) | `4,000,000,000` | **1.060** | 0.860 | 0.865 | 0.599 | 0.365 | 0.319 |

Across the full `1% → 99.9%` loss sweep (`K = 1,024, S = 1,408 B, AVX-512+GFNI`), Serval smoothly degrades from **14.77 GB/s** (`1%` loss, `RegimeA_Direct`) → **10.80 GB/s** (`5%`) → **7.93 GB/s** (`10%`) → **5.70 GB/s** (`25%`) → **5.19 GB/s** (`50%`) → **2.06 GB/s** (`75%`) → **1.00 GB/s** (`90%`) → **0.56 GB/s** (`99%`) → **0.52 GB/s** (`99.9%`, `max_id = 1,013,433`).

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

Comparing Serval (`AVX-512+GFNI` & `AVX2`) against `Siamese`, `CauchyCaterpillar`, `SWiF-Codec` (RFC 8681), and Serval's own `Direct O(W) SIMD Cauchy` encoder reference (`serval_mode2_vs_cauchy.csv` vs. `mode2_streaming.csv`):

**`S = 1,408 B`, 10% Repair / 5% Uniform Loss (`Enc / Dec GB/s`, `Emit p99 us`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct SIMD Cauchy Enc (Serval Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 7.16 / 5.59 (`5.1 us`) | 3.12 / 2.71 (`13.8 us`) | 8.18 GB/s (`0.9×`) | **7.54 / 9.64** (`1.7 us`) | 5.25 / 9.36 (`2.4 us`) | 0.45 / 0.04 (`39.5 us`) |
| 256 | **6.05 / 4.32** (`10.4 us`) | 2.34 / 2.00 (`31.1 us`) | 4.70 GB/s (**1.3×**) | — | `unsupported_W` | — |
| 1,024 | 3.76 / 2.97 (`15.2 us`) | 1.51 / 1.32 (`34.0 us`) | 1.17 GB/s (**3.2×**) | **4.15 / 5.51** (`3.9 us`) | `unsupported_W` | 0.07 / 0.01 (`288.8 us`) |
| 4,096 | **2.79** / 1.85 (`19.4 us`) | 0.85 / 0.96 (`64.1 us`) | 0.33 GB/s (**8.5×**) | 1.24 / **1.90** (`15.4 us`) | `unsupported_W` | 0.015 / 0.0018 (`4,324 us`) |
| 16,384 | **1.04 / 0.63** (`34.7 us`) | 0.36 / 0.36 (`98.3 us`) | 0.023 GB/s* (**29.8×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0021` enc-only, `ver=0`) |

**`S = 1,408 B`, 25% Repair / 15% Uniform Loss (`Enc / Dec GB/s`, `Emit p99 us`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct SIMD Cauchy Enc (Serval Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **5.99** / 3.11 (`4.7 us`) | 2.29 / 1.51 (`13.9 us`) | 3.70 GB/s (**1.6×**) | 5.17 / **6.06** (`1.1 us`) | 2.32 / 3.62 (`2.4 us`) | 0.18 / 0.028 (`37.5 us`) |
| 256 | **4.11 / 2.47** (`14.0 us`) | 1.60 / 1.16 (`36.3 us`) | 2.00 GB/s (**2.1×**) | — | `unsupported_W` | — |
| 1,024 | **2.30** / 1.50 (`14.0 us`) | 0.91 / 0.82 (`28.2 us`) | 0.46 GB/s (**5.0×**) | 2.02 / **2.37** (`3.3 us`) | `unsupported_W` | 0.029 / 0.0058 (`292.1 us`) |
| 4,096 | **1.62 / 1.01** (`16.7 us`) | 0.45 / 0.52 (`60.6 us`) | 0.13 GB/s (**12.1×**) | 0.58 / 0.83 (`13.3 us`) | `unsupported_W` | 0.0088 / 0.0011 (`1,164 us`) |
| 16,384 | **0.54 / 0.33** (`30.0 us`) | 0.16 / 0.16 (`89.9 us`) | 0.015 GB/s* (**25.0×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0007` enc-only, `ver=0`) |

**`S = 64 KiB` Bulk Streaming, 10% Repair / 5% Uniform Loss (`Enc / Dec GB/s`):**

| `W` | Serval `AVX-512+GFNI` | Serval `AVX2` | Direct Cauchy Enc (Speedup) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | **5.78** / 4.38 | 3.08 / 2.63 | 7.72 (`0.7×`) | 4.98 / **5.57** | 4.31 / 4.98 | 0.51 / 0.15 |
| 1,024 | **2.05** / 1.34 | 1.17 / 1.04 | 0.26 (**7.9×**) | 2.00 / **2.47** | `unsupported_W` | `skipped_slow` (`0.0477` enc-only, `ver=0`) |
| 4,096 | **1.49** / 0.75 | 0.88 / 0.49 | 0.048* (**19.4×***) | 0.32 / **1.10** | `unsupported_W` | `skipped_slow` (`0.0116` enc-only, `ver=0`) |
| 16,384 | **0.46 / 0.16** | 0.29 / 0.11 | 0.011* (**32.0×***) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0029` enc-only, `ver=0`) |

At `25%` repair (`S = 64 KiB`), Serval's encode speedup over Direct `O(W)` SIMD Cauchy grows to **`34.75×`** (archived ratio in `serval_mode2_vs_cauchy.csv`) at `W = 16,384` (implying `~0.153 GB/s` vs. archived `0.0044 GB/s` Direct Cauchy on an identical full-window `cauchy_steady_slice = 256`, where the raw Serval slice rate is omitted from the CSV; full-trace `encode_gbps` including the initial `[0, W)` ramp-up is `0.21 GB/s`), and Serval outperforms Siamese encode by **`2.5×`** at `W = 4,096` (`0.73` vs. `0.29 GB/s`).

*\*Methodology notes:*
- *`cauchy_steady_slice = 256` (marked `*` above): for `S = 1,408 B` at `W = 16,384` and `S = 64 KiB` at `W ≥ 4,096`, both Direct Cauchy `cauchy_enc_gbps` and `enc_speedup_vs_cauchy` compare Serval and Direct Cauchy over an identical full-window 256-source steady-state slice (`notes = cauchy_steady_slice=256`), whereas Serval's `encode_gbps` column reports full-trace goodput.*
- *Trace lengths across windows & payload sizes:*
  - *`1,408 B`, 25% repair:* Serval full (`W = 128 / 256 / 1,024 / 4,096 / 16,384`) = `2,048 / 2,048 / 4,096 / 8,192 / 32,768` sources; `Siamese` (`W = 128 / 1,024 / 4,096`) = `2,048 / 4,096 / 8,192` sources; `CauchyCaterpillar` (`W = 128`) = `2,048` sources; `AVX-128` (`--quick`, `W = 128 / 1,024`) = `256 / 2,048` sources; `SWiF-Codec` (`W = 128 / 1,024 / 4,096`) = `512 / 1,536 / 4,608` sources plus a `100`-source encode-only probe at `W = 16,384` (`0.0007 GB/s`, `ver = 0`; `250` sources at 10% repair, `0.0021 GB/s`, `ver = 0`).
  - *`64 KiB`, 10% repair:* Serval full (`W = 128 / 256 / 1,024 / 4,096 / 16,384`) = `1,024 / 2,048 / 2,048 / 6,144 / 32,768` sources; `AVX-128` (`--quick`, `W = 256`, archived in `serval_mode2_vs_cauchy.csv`) = `512` sources; `Siamese` (`W = 128 / 1,024 / 4,096`) = `1,024 / 2,048 / 6,144` sources; `CauchyCaterpillar` (`W = 128`) = `1,024` sources; `SWiF-Codec` (`W = 128 / 1,024 / 4,096 / 16,384`) = `256 / 250 / 110 / 50` sources (`W = 1,024..16,384` encode-only, decode skipped, `verified = 0`).

### 5.2 Contiguous Burst Recovery (`E = 32, 256, 1,024`, `S = 1,408 B`, 25% Repair, 1 Core)

Contiguous link fades (Wi-Fi roaming, LEO satellite handover, micro-bursts in datacenter fabrics) drop `E` consecutive packets at once (`E = 16` burst rows are also archived in `results/serval_stream_m2_bursts.csv`). `CauchyCaterpillar` stops at `W = 192` and `Siamese` has a hard compile-time cap of `E ≤ 255` simultaneous erasures (`kMaximumLossRecoveryCount = 255`):

| Burst `E` | `W` | Serval `AVX-512+GFNI` (`Enc/Dec`, `Burst Rec p50`) | Serval `AVX2` (`Enc/Dec`, `Burst Rec p50`) | Siamese (`AVX2`) (`Enc/Dec`, `Burst Rec p50`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|---:|---:|
| **32** | 128 | **6.93 / 3.93 GB/s** (**28 us***) | 2.39 / 1.86 (`55 us*`) | 3.68 / 3.84 (`54 us*`) | 1.61 / 2.63 (`82 us*`) | 0.11 / 0.045 (`2,734 us*`) |
| **32** | 1,024 | **2.60** / 2.54 (**118 us**) | 1.07 / 1.16 (`249 us`) | 2.22 / **10.68** (`204 us`) | `unsupported_W` | 0.026 / 0.0046 (`53,763 us`) |
| **32** | 4,096 | **1.53** / 1.13 (**301 us**) | 0.45 / 0.54 (`594 us`) | 0.61 / **10.04** (`819 us`) | `unsupported_W` | `skipped_slow` (`0.0049` enc-only, `ver=0`) |
| **32** | 16,384 | **0.54 / 0.31** (**1,261 us**) | 0.16 / 0.19 (`1,831 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0007` enc-only, `ver=0`) |
| **256** | 1,024 | **2.29 / 2.55 GB/s** (**284 us***) | 0.95 / 1.17 (`642 us*`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | 0.014 / 0.0039 (`292,139 us*`) |
| **256** | 4,096 | **1.61 / 1.13** (**1,762 us**) | 0.46 / 0.58 (`3,440 us`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | `skipped_slow` (`0.0049` enc-only, `ver=0`) |
| **256** | 16,384 | **0.50 / 0.31** (**6,748 us**) | 0.17 / 0.19 (`10,449 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0007` enc-only, `ver=0`) |
| **1,024** | 4,096 | **1.16 / 0.90 GB/s** (**4,288 us***) | 0.32 / 0.44 (`9,237 us*`) | `unsupported_burst` (`E > 255`) | `unsupported_W` | `skipped_slow` (`0.0049` enc-only, `ver=0`) |
| **1,024** | 16,384 | **0.62 / 0.38** (**21,202 us**) | 0.16 / 0.17 (`45,242 us`) | `unsupported_W` | `unsupported_W` | `skipped_slow` (`0.0007` enc-only, `ver=0`) |

*\*Burst-trace & timer disclosure: At `25%` repair, the **three** capacity-boundary pairs marked `*` — `(W = 128, E = 32)`, `(W = 1,024, E = 256)`, and `(W = 4,096, E = 1,024)` (`notes = burst_tail_repairs_at_window_W`, `bench_rateless.cpp:2260`) — append `E` surviving tail repairs after source transmission (e.g., `W = 4,096, E = 1,024` has `5,120` sources and `2,304` repairs; `W = 1,024, E = 256` has `1,280` sources and `576` repairs; `W = 128, E = 32` has `160` sources and `72` repairs). The other six rows (`(1,024, 32)`, `(4,096, 32)`, `(4,096, 256)`, `(16,384, 32)`, `(16,384, 256)`, `(16,384, 1,024)`) run ordinary `25%` cadence with no repair-only tail. On all rows, the burst-recovery timer starts at arrival of the first surviving covering repair (`bench_rateless.cpp:2561`). Note also on Siamese's high trace `decode_gbps` (`10.0–10.7 GB/s`) at `E = 32, W = 1,024..4,096`: Siamese skips decoding when no loss is active across the burst-free portion of the trace, whereas Serval's burst recovery latency (`118 us` vs. `204 us` at `W = 1,024`; `301 us` vs. `819 us` at `W = 4,096`; `28 us` vs. `54 us` at `W = 128`) is **1.7×–2.7× faster** than Siamese and **2.9× faster** than CauchyCaterpillar — and Serval is the only fast codec here that survives `E = 256` and `E = 1,024` bursts (`283.7 us` and `4,287.6 us`).*

---

## 6. "Rateless Tax" Sanity Check vs. Fixed-Rate MDS (`Cheetah`, `Leopard2`, `ISA-L`)

To put rateless throughput in context against fixed-rate Reed–Solomon ceilings where `(K, R)` are frozen before encoding, we benchmarked [`catid/cheetah`](https://github.com/catid/cheetah) (the fixed-rate sister library using the same `GF(2^8) ⊂ GF(2^16) ⊂ GF(2^32)` tower) and [`catid/leopard`](https://github.com/catid/leopard) (`leo2_gfni`). Intel **`libisal`** (`isa-l`) was auto-probed at CMake configure time and is **not installed** on this host (`SERVAL_HAS_ISAL = 0`, logged as `not_installed` in [`results/competitors/fixed_rate_mds.csv`](results/competitors/fixed_rate_mds.csv)).

> **Workload-Matching Disclosure:** Fixed-rate rows (`fixed_rate_mds.csv`) encode exact `R` parity shards (`R = round(0.1K)` or `R = K`) and erase **exact `R` original shards** while keeping **all `R` parity shards** (e.g., `e_0 = 102` or `e_0 = 1,024` at `K = 1,024`). Serval's paired stochastic loss traces (`5%` and `50%` loss) erase fewer originals on average (e.g., `e_0 = 57` at `5%` and `e_0 = 507` at `50%` for `K = 1,024`, keeping the surviving originals plus `e_0` repairs). Accordingly, the side-by-side tables below serve as **operating-point reference ceilings**, not a matched-erasure-count causal attribution of pure "rateless tax."

### 6.1 Single-Core Fixed-Rate Operating Points vs. Serval Rateless (`Enc / Dec GB/s`)

**`S = 1,408 B` (1 Core, `AVX-512+GFNI` & `AVX2`):**

| `K` | Fixed `(R = e_0)` vs. Serval `(Loss%, e_0)` | Serval `AVX-512+GFNI` | Cheetah `AVX-512+GFNI` | Serval / Cheetah Ratio | Leopard2 (`GFNI`) | Serval `AVX2` | Cheetah `AVX2` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | `R = 6` vs. `5% (e_0 = 1)` | 29.79 / **40.34** | **85.74** / 35.84 | `0.35×` / `1.13×` | 49.46 / 22.05 | 14.97 / **29.21** | **24.32** / 15.60 |
| 64 | `R = 64` vs. `50% (e_0 = 32)` | 19.39 / 8.16 | **25.28 / 22.78** | `0.77×` / `0.36×` | 16.79 / 11.48 | 8.55 / 3.07 | **9.28 / 7.98** |
| 1,024 | `R = 102` vs. `5% (e_0 = 57)` | 15.58 / 11.22 | **25.89 / 14.38** | `0.60×` / `0.78×` | 18.22 / 7.30 | 8.37 / 4.93 | **11.94 / 5.65** |
| 1,024 | `R = 1,024` vs. `50% (e_0 = 507)` | **9.59** / 5.43 | 9.54 / **9.85** | **`1.01×`** / `0.55×` | 7.81 / 6.03 | 4.74 / 2.72 | **5.02 / 4.31** |
| 4,096 | `R = 410` vs. `5% (e_0 = 198)` | 11.43 / 5.42 | **15.18 / 8.68** | `0.75×` / `0.62×` | 13.86 / 5.56 | 5.65 / 2.31 | **8.80 / 3.30** |
| 4,096 | `R = 4,096` vs. `50% (e_0 = 2,044)` | 4.97 / 3.58 | **6.62 / 7.66** | `0.75×` / `0.47×` | 6.21 / 4.08 | 2.32 / 1.62 | **3.61 / 3.34** |
| 16,384 | `R = 1,638` vs. `5% (e_0 = 816)` | 3.26 / 2.70 | **10.27 / 5.23** | `0.32×` / `0.52×` | 7.66 / 4.31 | 1.61 / 1.10 | **5.21 / 2.59** |
| 16,384 | `R = 16,384` vs. `50% (e_0 = 8,078)` | 2.05 / 1.49 | **4.54 / 4.41** | `0.45×` / `0.34×` | 2.08 / 1.70 | 1.22 / 0.81 | **2.97 / 2.16** |
| 50,000 | `R = 5,000` vs. `5% (e_0 = 2,453)` | 1.61 / 1.50 | **5.97 / 3.65** | `0.27×` / `0.41×` | 6.22 / 1.94 | 1.04 / 0.64 | **4.74 / 2.20** |
| 50,000 | `R = 50,000` vs. `50% (e_0 = 24,858)` | 1.18 / **0.98** | **2.54** / 0.94 | `0.47×` / **`1.05×`** | `unsupported_KR` | 0.76 / 0.50 | **1.34 / 0.81** |
| 65,536 | `R = 65,536` vs. `50% (e_0 = 32,671)` | 1.43 / 1.11 | **3.93 / 2.77** | `0.37×` / `0.40×` | `unsupported_KR` | 0.95 / 0.53 | **1.44 / 1.39** |
| 262,144 | `R = 262,144` vs. `50% (e_0 = 130,896)` | 1.38 / 0.75 | **3.18 / 2.90** | `0.44×` / `0.26×` | `unsupported_KR` | 0.82 / 0.44 | **0.89 / 0.72** |

**`S = 64 KiB` (1 Core, `AVX-512+GFNI`):**

| `K` | Fixed `(R = e_0)` vs. Serval `(Loss%, e_0)` | Serval `AVX-512+GFNI` | Cheetah `AVX-512+GFNI` | Serval / Cheetah Ratio | Leopard2 (`GFNI`) |
|---:|---|---:|---:|---:|---:|
| 64 | `R = 64` vs. `50% (e_0 = 32)` | 20.46 / 11.40 | **25.11 / 23.63** | `0.81×` / `0.48×` | 16.98 / 12.57 |
| 1,024 | `R = 102` vs. `5% (e_0 = 57)` | 5.42 / 4.50 | **11.78 / 8.38** | `0.46×` / `0.54×` | 12.58 / 7.06 |
| 1,024 | `R = 1,024` vs. `50% (e_0 = 507)` | 4.35 / 4.19 | **6.32 / 5.90** | `0.69×` / `0.71×` | 4.93 / 4.48 |
| 4,096 | `R = 4,096` vs. `50% (e_0 = 2,044)` | 3.22 / 2.95 | **5.29 / 6.48** | `0.61×` / `0.45×` | 3.27 / 3.37 |
| 16,384 | `R = 16,384` vs. `50% (e_0 = 8,078)` | 2.19 / 1.68 | **3.93 / 4.14** | `0.56×` / `0.41×` | 1.16 / 1.85 |
| 65,536 | `R = 65,536` vs. `50% (e_0 = 32,671)` | **2.05** / 1.38 | 1.99 / **1.73** | **`1.03×`** / `0.79×` | `unsupported_KR` |
| 262,144 | `R = 262,144` vs. `50% (e_0 = 130,896)` | **2.00** / 0.93 | 1.61 / **1.47** | **`1.24×`** / `0.63×` | `unsupported_KR` |

**Operating-Point Summary:**
- At **1:1 parity (`R = K`, vs. Serval `50%` loss)** on 1 core (`S = 1,408 B`, `K = 64, 1,024, 4,096`), Serval reaches **`75.0%–100.5%`** of Cheetah's fixed-rate encode throughput and **`35.8%–55.2%`** of Cheetah's decode throughput (`1.05×` at non-pow2 `K = 50,000`), and exceeds Cheetah on bulk `64 KiB` encode at `K = 65,536..262,144` (`2.00–2.05` vs. `1.61–1.99 GB/s`).
- At **low parity (`R = 0.1K`, vs. `5%` loss)**, Cheetah leads on encode everywhere (`1.33×–3.70×` faster across `K = 64..50K`, `1,408 B`) and on decode for `K ≥ 1,024` (`1.28×–2.44×` faster; at `K = 64, 1,408 B`, Serval's `e_0`-adaptive decode hits `40.34 GB/s` vs. Cheetah `35.84 GB/s` on `e_0 = 6`).
- On **64 cores** (`K = 1,024, R = K`), Cheetah achieves **`4.50× / 3.83×`** Serval's `multi_stream` `1,408 B` throughput (`283.24 / 264.79` vs. `62.91 / 69.22 GB/s`; Leopard2 `209.37 / 135.18 GB/s`) and **`4.93× / 3.02×`** Serval's `single_stream` `64 KiB` throughput (`136.69 / 124.77` vs. `27.75 / 41.36 GB/s`). If your loss ceiling `R` is fixed up front, use `catid/cheetah`.

---

## 7. Multi-ISA Scaling, 1–64-Core Threadripper Scaling & Optimization Gains

![64-Core AMD Threadripper 9980X Scaling Across Operating Points, ISAs & Competitors](docs/charts/multicore_64t_scaling.png)

### 7.1 Complete 6-ISA CPU Matrix (1 Core, `Enc / Dec GB/s`)

Runtime CPUID dispatch automatically picks the fastest supported x86-64 backend per host (`serval_mode1_scaling.csv` & `serval_mode2_vs_cauchy.csv`).

**Mode 1 Block Fountain (50% Loss, `S = 1,408 B` & `64 KiB`, 1 Core):**

| `K` | `S` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1,408 B | **19.39 / 8.16** | 12.43 / 4.14 | 12.09 / 5.58 | 8.55 / 3.07 | 4.57 / 1.91 | 3.52 / 1.22 | `5.5× / 6.7×` |
| 1,024 | 1,408 B | **9.59 / 5.43** | 7.51 / 4.19 | 7.92 / 4.08 | 4.74 / 2.72 | 2.88 / 1.64 | 2.68 / 1.53 | `3.6× / 3.6×` |
| 4,096 | 1,408 B | **4.97 / 3.58** | 4.42 / 2.76 | 4.65 / 2.19 | 2.32 / 1.62 | 1.65 / 0.92 | 1.80 / 0.71 | `2.8× / 5.0×` |
| 16,384 | 1,408 B | **2.05 / 1.49** | 1.75 / 1.32 | 1.57 / 1.32 | 1.22 / 0.81 | 1.12 / 0.57 | 1.02 / 0.39 | `2.0× / 3.8×` |
| 65,536 | 1,408 B | **1.43 / 1.11** | 1.24 / 1.03 | 1.20 / 0.84 | 0.95 / 0.53 | 0.90 / 0.51 | 0.62 / 0.31 | `2.3× / 3.5×` |
| 262,144 | 1,408 B | **1.38 / 0.75** | 1.34 / 0.71 | 1.03 / 0.64 | 0.82 / 0.44 | 0.76 / 0.41 | 0.72 / 0.35 | `1.9× / 2.2×` |
| 64 | 64 KiB | **20.46 / 11.40** | 14.43 / 6.06 | 13.14 / 7.69 | 8.59 / 3.46 | 5.25 / 1.98 | 4.96 / 1.91 | `4.1× / 6.0×` |
| 1,024 | 64 KiB | **4.35 / 4.19** | 3.78 / 3.28 | 4.09 / 3.15 | 2.89 / 2.24 | 2.12 / 1.41 | 1.91 / 1.33 | `2.3× / 3.1×` |
| 4,096 | 64 KiB | **3.22 / 2.95** | 3.02 / 2.61 | 2.32 / 2.46 | 1.76 / 1.55 | 0.98 / 0.95 | 0.94 / 0.87 | `3.4× / 3.4×` |
| 16,384 | 64 KiB | **2.19 / 1.68** | 2.01 / 1.48 | 1.31 / 1.42 | 0.93 / 0.94 | 0.95 / 0.64 | 0.89 / 0.61 | `2.5× / 2.8×` |
| 65,536 | 64 KiB | **2.05 / 1.38** | 1.52 / 1.20 | 1.06 / 0.94 | 0.79 / 0.60 | 0.70 / 0.52 | 0.65 / 0.45 | `3.2× / 3.0×` |
| 262,144 | 64 KiB | **2.00 / 0.93** | 1.70 / 0.85 | 0.85 / 0.70 | 0.69 / 0.54 | 0.86 / 0.44 | 0.82 / 0.39 | `2.5× / 2.4×` |

**Mode 2 Sliding-Window Streaming (25% Repair / 15% Uniform Loss, `S = 1,408 B`, 1 Core; `AVX-128` ran `--quick` 256-src trace at `W = 128`):**

| `W` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | **5.99 / 3.11** | 4.27 / 2.48 | 4.37 / 2.43 | 2.29 / 1.51 | 1.65 / 1.18 | 1.13 / 0.78 | `5.3× / 4.0×` |
| 256 | **4.11 / 2.47** | 2.92 / 1.96 | 2.89 / 1.91 | 1.60 / 1.16 | — | 0.81 / 0.61 | `5.1× / 4.0×` |
| 1,024 | **2.30 / 1.50** | 1.72 / 1.40 | 1.53 / 1.29 | 0.91 / 0.82 | 0.60 / 0.58 | 0.46 / 0.43 | `5.0× / 3.5×` |
| 4,096 | **1.62 / 1.01** | 0.93 / 0.83 | 1.01 / 0.79 | 0.45 / 0.52 | — | 0.24 / 0.26 | `6.8× / 3.9×` |
| 16,384 | **0.54 / 0.33** | 0.36 / 0.32 | 0.30 / 0.25 | 0.16 / 0.16 | — | 0.08 / 0.08 | `6.6× / 4.2×` |

> **ARM64 NEON Note:** Serval includes a complete `ARM64 NEON` backend (`CHEETAH_RATELESS_HAS_NEON=1`, compiled to a portable ARMv8.0-A base ASIMD + `vmull_p8` baseline by default, with `-DCHEETAH_RATELESS_NEON_TARGET_SPECIFIC=ON` available for host-specific extensions such as `+sha3`). This benchmark host is `x86_64`, so ARM64 NEON is cross-compile-verified only (no native ARM64 runtime benchmark record is included here).

### 7.2 1 → 8 → 32 → 64-Core Threadripper Scaling (`AVX-512+GFNI` vs. Competitors)

| Workload / Codec | Scale Mode | Parameters | 1 Core (`Enc / Dec`) | 8 Cores (`Enc / Dec`) | 32 Cores (`Enc / Dec`) | 64 Cores (`Enc / Dec`) |
|---|---|---|---:|---:|---:|---:|
| **Serval Mode 1** (`512+GFNI`) | `multi_stream` | `K = 1K, 1,408 B, 50% (e_0 = 507)` | 8.84 / 4.94 | 16.15 / 13.10 | 48.69 / 48.18 | **62.91 / 69.22** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 1K, 64 KiB, 50%` | 4.35 / 4.19 | 9.21 / 11.83 | 35.97 / 31.93 | **27.75 / 41.36** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 4K, 64 KiB, 50%` | 3.22 / 2.95 | 5.70 / 7.52 | 14.72 / 24.49 | **15.97 / 33.23** |
| **Serval Mode 1** (`512+GFNI`) | `single_stream` | `K = 16K, 64 KiB, 50%` | 2.19 / 1.68 | 4.64 / 6.42 | 11.65 / 18.96 | **11.60 / 18.63** |
| **Serval Mode 2** (`512+GFNI`) | `multi_stream` | `W = 1K, 1,408 B, 10%` | 3.76 / 2.97 | 16.19 / 7.47 | 56.70 / 22.67 | **84.79 / 27.36** |
| **Wirehair V1** (`reuse`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 3.54 / 1.60 | 12.77 / 5.74 | 54.23 / 22.20 | **100.13** / 34.58 |
| **Wirehair V2** (`borrowed`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 2.50 / 2.11 | 9.70 / 6.04 | 37.51 / 22.30 | 65.69 / 30.58 |
| **RaptorQ** (`cberner`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 3.18 / 1.13 | 11.23 / 3.51 | 39.07 / 11.38 | 49.41 / 16.40 |
| **Fecal** (`AVX2`) | `multi_stream` | `K = 1K, 1,408 B, 50%` | 1.52 / 0.17 | 7.62 / 0.89 | 26.83 / 3.56 | 34.49 / 3.63 |
| **Cheetah Fixed RS** (`R = K`) | `multi_stream` | `K = 1K, 1,408 B (e_0 = 1,024)` | 6.83 / 7.05 | 42.06 / 45.63 | 179.16 / 167.48 | **283.24 / 264.79** |
| **Leopard2 Fixed RS** (`R = K`) | `multi_stream` | `K = 1K, 1,408 B (e_0 = 1,024)` | 7.27 / 5.98 | 44.99 / 30.03 | 155.60 / 88.82 | 209.37 / 135.18 |

**Scaling Observations:**
- On 64-core `multi_stream` decode (`K = 1,024, 1,408 B, 50%`), Serval hits **69.22 GB/s** — **2.0× faster** than Wirehair V1 (`34.58 GB/s`), **2.3× faster** than Wirehair V2 (`30.58 GB/s`), **4.2× faster** than RaptorQ (`16.40 GB/s`), and **19.1× faster** than Fecal (`3.63 GB/s`).
- Wirehair V1's 64T `multi_stream` **encode** (`100.13 GB/s`) surpasses Serval's block-fountain 64T `multi_stream` encode (`62.91 GB/s`), likely due to Wirehair's smaller per-stream working set inside each CCD's L3 slice at `K = 1,024` (whereas in Optical-Diode streaming at `K = 1,024`, Serval's sender reaches **338–350 GB/s** all-worker sustained / **775 GB/s** worker-0 extrapolated steady across 64 cores).
- On `single_stream` (`K = 4,096, S = 64 KiB`, 256 MiB per block), Serval's internal stripe parallelism scales from `2.95 → 33.23 GB/s` (**11.3×** speedup on one block) before flattening between 32 and 64 cores (consistent with host memory-bandwidth saturation).

### 7.3 Before vs. After Optimization Gains (`results/baseline_pre_opt/` vs. Final `results/`)

During development, the pre-optimization baseline was archived in [`results/baseline_pre_opt/`](results/baseline_pre_opt/) (captured when `AVX2+GFNI` was the top ISA, prior to shifted-`GF(2^16)` FWHT Tier-3 locators, slab-fused Swap-Ratio, Stage 3b two-sided `V_4`-coset burst compression, and native `AVX-512+GFNI` leaf kernels). Both **same-ISA algorithmic gains** (`AVX2+GFNI` → `AVX2+GFNI`) and **combined + `AVX-512+GFNI` gains** are shown below (`1 Core, S = 1,408 B`):

**Mode 1 Decode (50% Loss, `S = 1,408 B`, 1 Core):**

| `K` | Pre-Opt (`AVX2+GFNI`) | Final (`AVX2+GFNI`) | Same-ISA Speedup | Final (`AVX-512+GFNI`) | Total Speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 3.684 GB/s | 5.578 GB/s | **1.51×** | **8.158 GB/s** | **2.21×** |
| 1,024 | 2.377 GB/s | 4.081 GB/s | **1.72×** | **5.434 GB/s** | **2.29×** |
| 4,096 | 1.083 GB/s | 2.187 GB/s | **2.02×** | **3.579 GB/s** | **3.30×** |
| 16,384 | 0.914 GB/s | 1.320 GB/s | **1.44×** | **1.489 GB/s** | **1.63×** |
| 50,000 | 0.115 GB/s | 0.696 GB/s | **6.06×** | **0.980 GB/s** | **8.54×** |
| 65,536 | 0.152 GB/s | 0.838 GB/s | **5.51×** | **1.114 GB/s** | **7.32×** |
| 262,144 | 0.087 GB/s | 0.640 GB/s | **7.33×** | **0.750 GB/s** | **8.59×** |

**Mode 2 Decode (Uniform & Contiguous Bursts, `S = 1,408 B`, 1 Core):**

| Operating Point | Pre-Opt (`AVX2+GFNI`) | Final (`AVX2+GFNI`) | Same-ISA Speedup | Final (`AVX-512+GFNI`) | Total Speedup |
|---|---:|---:|---:|---:|---:|
| `W = 1,024`, 10% rep, `uniform (5%)` | 1.175 GB/s | 1.994 GB/s | **1.70×** | **2.966 GB/s** | **2.52×** |
| `W = 1,024`, 10% rep, `burst (E = 256)` | 0.381 GB/s | 2.321 GB/s | **6.09×** | **3.227 GB/s** | **8.47×** |
| `W = 4,096`, 10% rep, `burst (E = 1,024)` | 0.104 GB/s | 0.872 GB/s | **8.37×** | **1.075 GB/s** | **10.32×** |
| `W = 4,096`, 25% rep, `burst (E = 1,024)` | 0.097 GB/s | 0.677 GB/s | **7.00×** | **0.898 GB/s** | **9.29×** |
| `W = 16,384`, 10% rep, `uniform (5%)` | 0.191 GB/s | 0.606 GB/s | **3.18×** | **0.628 GB/s** | **3.29×** |
| `W = 16,384`, 25% rep, `uniform (15%)` | 0.078 GB/s | 0.248 GB/s | **3.20×** | **0.334 GB/s** | **4.31×** |

---

## 8. Candid Engineering Tradeoffs: When to Choose Another Library

No single erasure code dominates every point in the `(K/W, S, loss, horizon, latency, standard)` design space. Anchored strictly to the measured results above, here is a candid guide on **when Serval is the right tool — and when a competing library is objectively better**:

### Where Serval Excels

- **Optical Diodes, Satellite Carousels & Long-Horizon Multicast:** Horizon-free `2^32 − next_pow2(K)` repair space (≥ `4.27B` distinct repairs even at `K = 2^24 − 1`) with `AVX-512+GFNI` `15.25 GB/s` 1T (`K = 1,024`) / `339–751 GB/s` 64T (`K = 128..1,024`; `12.16 GB/s` at `K = 16,384`) sender throughput and `2.86–10.18 GB/s` 1T (`K = 128..1,024`; `1.24–2.24 GB/s` at `K = 16,384`) late-join & boundary-straddle decode where RaptorQ hard-stops at `2^24` (`16,777,216`, `16.78M`). *(Note: for odd/non-4B-aligned payload sizes `S`, Mode 1 Tier 2/3 repair payloads pad up to `align_up(S, 4)` bytes.)*
- **Exact-MDS Zero-Overhead Protocols (`ε = 0`):** Guaranteed `0 / 10,000` (`0.000%`) failure at exact `K` packets (`K = 64, 1,024`, 50% loss) — critical for hard-deadline protocols, small-`K` blocks, or deterministic storage/network framing where even a `0.4%–1.9%` chance of needing extra packets (or a `+109`-packet tail) adds an entire RTT.
- **Large Fountain Blocks (`K > 64,000`, up to `16,777,215`):** Both `Wirehair` (`≤ 64,000`) and `RaptorQ` (`≤ 56,403`) cannot encode single blocks above `64K` packets; Serval encodes `K = 262,144` (`S = 64 KiB`, 16 GiB block) at `2.00 GB/s` and decodes at `0.93 GB/s` on 1 core.
- **Fast Low-to-Moderate Loss (`1%–50%`) Block Recovery & Online Setup:** **`1.34×–11.7×`** faster file-recovery decode than Wirehair V1/V2 and RaptorQ across `1%–50%` loss (`1,408 B`, `K = 1K..16K`; minimum `1.34×` vs. Wirehair V2 at `K = 16K, 50%`), plus **`1.82×–14.8×`** faster warm bulk setup (`1,408 B`, `K = 64..16K`) and **`2.14×–5.58×`** (`1,408 B`) / **`1.48×–2.76×`** (`64 KiB`) lower post-last-packet TTFR via online `ctz` IFFT.
- **Wide Causal Sliding Windows (`W = 256..16,384`) & Large Contiguous Bursts (`E > 255`):** `CauchyCaterpillar` caps at `W ≤ 192` and `Siamese` caps at `E ≤ 255` (`W ≤ 16,000`). Serval Mode 2 sustains `2.79 / 1.85 GB/s` at `W = 4,096` (`10%` rep, `1,408 B`), recovers `E = 256` bursts in `283.7 us` (`W = 1,024`, with `256` tail repairs) and `E = 1,024` bursts in `4,287.6 us` (`W = 4,096`, with `1,024` tail repairs; timer from 1st covering repair), and runs up to **`34.75×`** (archived ratio in `serval_mode2_vs_cauchy.csv`) faster than Direct `O(W)` SIMD Cauchy on the `W = 16,384, 64 KiB` 256-source steady slice.
- **Zero-Dependency C++20 Single Library:** Ships Mode 1 + Mode 2, 8 ISA backends, zero third-party deps, `-fno-exceptions -fno-rtti`, and zero hot-path heap allocations.

### When to Choose Another Library Instead

| Use Case | Better Choice | Why (Measured Evidence) |
|---|---|---|
| **Fixed-rate storage / RAID / known max loss `R`** | **`catid/cheetah`** (or `catid/leopard` for `K+R ≤ 65K`, or `libisal` for `K+R ≤ 255`) | At 1 core (`1,408 B`), `catid/cheetah` (`R = 0.1K`) encodes **1.33×–3.70× faster** than Serval (`5%` loss) across `K = 64..50K` and decodes **1.28×–2.44× faster** for `K ≥ 1,024` (`K = 64` exception: Serval `40.34` vs. Cheetah `35.84 GB/s`); at 64T `K = 1K, R = K`, Cheetah reaches **4.50× / 3.83×** multi-stream (`283 / 265` vs. `63 / 69 GB/s`) and **4.93× / 3.02×** single-block `64 KiB` (`137 / 125` vs. `28 / 41 GB/s`). *(See §6 erasure-count disclosure.)* |
| **Extreme scattered random loss (`90%–99%`) with `K ≤ 64,000`** | **`catid/wirehair` (V2 or V1)** | When 99% of packets are dropped uniformly at random (`1,408 B`, `K = 1K..50K`), Serval's `RegimeC_Sparse` subproduct tree runs at `0.12–0.57 GB/s`, whereas Wirehair V2 decodes at **`0.56–2.23 GB/s` (`3.94×–5.32×` faster)** in the block-fountain sweep (and `0.81–1.03 GB/s` at `64 KiB, K = 16K..50K`, where Serval `K = 50K` is `skipped_slow`), if Wirehair V2's `0.36%–0.40%` (`+1` pkt, measured at `50%` loss, `K = 64, 1K`) overhead is acceptable. |
| **Isolated random-ID single-packet `emit_repair()` calls (`K ≥ 1,024`)** | **`catid/wirehair`** | If your protocol must emit widely scattered non-sequential repair IDs one at a time without batching, Wirehair's `O(1)` sparse XOR combiner runs at `0.11–0.16 us/sym` (`8.69–12.63 GB/s`, measured on consecutive IDs at `1,408 B`; no scattered-ID Wirehair run is archived), whereas Serval's isolated scattered random `emit_repair()` costs `16.5–389 us/sym` (`0.0036–0.085 GB/s`) across `K = 1,024..16,384` (`16.5–17.8 us` at `K = 1,024`; `72.5–95.8 us` at `K = 4,096`; `270–389 us` at `K = 16,384`). By contrast, **sequential** single-packet `emit_repair(0, 1, 2, ...)` now automatically promotes into `dfs_dual_` and matches `emit_repair_batch` at `0.094–0.223 us/sym` (`6.31–14.96 GB/s`); for arbitrary non-contiguous NACK lists in Serval, pass the list to `emit_repair_set`. |
| **64-core `multi_stream` small-block (`K = 1K`) fountain *encode* ceiling** | **`catid/wirehair` V1** | At `T = 64` independent `K = 1,024, 1,408 B` streams, Wirehair V1 hits `100.1 GB/s` encode vs. Serval's `62.9 GB/s` (though Serval still beats Wirehair V1 by **2.0×** on 64T decode: `69.2` vs. `34.6 GB/s`, and reaches `338–350 GB/s` all-worker sustained / `775 GB/s` worker-0 extrapolated steady in diode streaming). |
| **Strict IETF RFC 6330 wire standard / pure Rust** | **`cberner/raptorq`** | Standards compliance for 3GPP MBMS / ATSC 3.0 / DVB-H or native Rust without C++ FFI (`K ≤ 56,403`, `T ≤ 65,528 B` for `Al = 8`, `ESI < 2^24`). |
| **Small-window (`W ≤ 192`) uniform-loss real-time FEC** | **`catid/CauchyCaterpillar`** | At `W = 128, S = 1,408 B`, CauchyCaterpillar delivers **`9.36 GB/s`** 10%-repair uniform decode (vs. Serval's `5.59 GB/s`) and `2.4 us` uniform-trace `emit_repair` `p99` (vs. Serval's `5.1 us`) with a minimal footprint (`W ≤ 192`). |
| **Small/medium window (`W ≤ 1,024`), bounded bursts (`E ≤ 255`), minimal single-emit `p99`** | **`catid/siamese`** | At `W = 128..1,024` (`1,408 B`), Siamese achieves lower uniform-trace `emit_repair` `p99` jitter (`1.13–3.86 us` vs. Serval's `4.7–15.2 us`; `1.68–4.79 us` in the separate progressive test) and higher uniform-loss decode (`5.5–9.6 GB/s` at 10% repair), provided bursts never exceed `255` packets and `W ≤ 4,096`. |


### Changes Since This Campaign (Not Re-Benchmarked)

The following later additions do not alter any archived number above. Throughput was not re-measured after them.

- **Smaller decoder memory (automatic).** The Regime C sparse merge now processes each worker's columns in strips of at most 256 bytes. One-thread worst-case decoder workspace:
  - `K = 16,384`, `S = 64 KiB`: 8.05 GiB → 4.11 GiB (−48.9%).
  - `K = 1,024`, `S = 64 KiB`: 515 MiB → 266 MiB.

  The rows above that reach Regime C, such as 99% scattered loss and `horizon_sparse`, were measured before this change.
- **Opt-in encoder cache policy.** At `K = 16,384`, `S = 64 KiB`, persistent encoder memory is:
  - `Full` (the default): 3.01× the block size.
  - `FountainCachePolicy::NoDfs`: 2.01× (−33.3%).
  - `FountainCachePolicy::Minimal`: 1.004× (−66.6%).

  Repair bytes are identical under all three. Every emission and diode row above uses `Full`; the other two policies are not benchmarked.
- **Compact wire framing (additive).**
  - Mode 1 headers shrink from 16 B to 4–16 B self-describing. At `K = 1,024`, `S = 1,408 B` with block IDs up to 65,535, that is 6–9 B for packet IDs below 65,536.
  - Mode 1 can also use 4/6/8 B session profiles when `K` and `S` (and, for the 4 B form, the block ID) are agreed per session.
  - Mode 2 repair headers shrink from 32 B to 8–14 B. Encoder repairs take 8 B (GF16) or 9 B (GF32) while `win_start` is below 2^32.
  - Opt-in 6/7 B relative headers are safe only inside a transport that authenticates, for each specific datagram, a window-start interval with `0 <= max_win_start - min_win_start < 262,144`.
  - All goodput figures above count payload bytes only, so none of them change.
- **Repair padding.** Choosing `S` as a multiple of 4 (or even, for Mode 2 GF16) gives 0-byte repair padding. Every Serval `S` measured here, 1,408 B and 64 KiB, already satisfies this.
- **Mode 2 GF16 frozen-window period.** A GF16 window whose start and end both stay fixed yields at most 32,768 distinct repairs. `StreamParityField::GF32` allows 8,388,608. The traces here stay far below that limit.
- **Fuzzing.** There are four `libFuzzer` targets: header parsers, Mode 1, Mode 2 and the C API. A pre-release local campaign ran over 146 million executions under ASan, UBSan and LSan with 0 crashes; its logs are not stored in this repository. See [fuzz/README.md](fuzz/README.md).

---

*All source CSVs (`results/*.csv` and `results/competitors/*.csv`), the isolated competitor harness (`bench/competitors/`), and the chart generator (`bench/scripts/plot_benchmarks.py`) are archived in this repository for full independent reproduction.*
