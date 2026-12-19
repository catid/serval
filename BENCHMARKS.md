# Serval (`cheetah-rateless`) Streaming Benchmark Report

Comprehensive, reproducible head-to-head performance evaluation of **Serval** — pure streaming forward error correction (**Serval v1** Causal Sliding-Window Streaming FEC and **Serval v2** Low-Latency & UEP Streaming profiles `M2-DEC`, `R4`, `STREAM_UEP`, `T32`, and `T64`) — across **all 6 x86-64 SIMD CPU ISAs plus portable C++ `scalar`**, **1 to 64 physical cores** on an AMD Ryzen Threadripper 9980X, and **3 reference streaming competitor libraries** (`catid/siamese`, `catid/CauchyCaterpillar`, and `irtf-nwcrg/swif-codec`).

All benchmark performance figures in this document and its **4 publication charts** come directly from measured CSV and JSON artifacts under [`results/`](results/), [`results/competitors/`](results/competitors/), and [`simulations/uep_eval/results/`](simulations/uep_eval/results/) (while hardware specifications come from [`results/competitors/environment.txt`](results/competitors/environment.txt), and API limits, workspace sizes, and theoretical operation counts come from the public headers and source implementation): the idle-host **primitive RS `0x11D`** Serval v2 streaming sweep (`2026-12-15`, commit `70152fc`, [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv); [§5](#5-serval-v2-sub-microsecond-causal-streaming-m2-dec-r4-t32--t64)), paired with the carried-forward idle-host fresh Siamese progressive baseline (`2026-12-15`, commit `78a878d`, [`results/competitors/siamese_progressive_fresh.csv`](results/competitors/siamese_progressive_fresh.csv)), the archived idle-host **pre-migration `0x11B`** v1 streaming & competitor sweeps (`2026-12-13T14:10:20Z`, commits `4718188` / `f357118`, Release build, test hooks compiled out, all 6 x86-64 SIMD ISAs running uniform `--full` across every multi-ISA streaming suite: [`results/serval_mode2_vs_cauchy.csv`](results/serval_mode2_vs_cauchy.csv), [`results/serval_stream_m2_progressive.csv`](results/serval_stream_m2_progressive.csv), [`results/serval_stream_m2_bursts.csv`](results/serval_stream_m2_bursts.csv), [`results/serval_scalar_portability.csv`](results/serval_scalar_portability.csv), the [multi-core scaling & resident-memory CSV](results/next_wave_highlights.csv), [`results/competitors/mode2_streaming.csv`](results/competitors/mode2_streaming.csv), and [`results/competitors/competitor_progressive_m2.csv`](results/competitors/competitor_progressive_m2.csv)), plus carried-forward `2026-12-12` idle-host streaming feature benchmarks ([wide-blackout & per-operation latency CSV](results/wave_d_r2_highlights.csv)). Every timed Serval streaming row (`504/504` executed rows in `serval_mode2_vs_cauchy.csv`, `20/20` progressive rows, `76/76` burst rows, `120/120` Serval v2 streaming rows across `M2-DEC`/`R4`/`T32`/`T64`, `5/5` scalar v1 streaming rows, plus the wide-blackout, per-operation latency, multi-core scaling, and resident-memory rows) passed bit-exact `memcmp` verification with **0 failures** (see [§1.3](#13-strict-fair-benchmarking-rules-no-strawmans) for per-suite verification rules and `SWiF-Codec` encode-only `verified = 0` probes). *(Tower provenance note: Serval v2 streaming benchmarks in §5–§6 were measured directly on the current primitive RS `0x11D` tower [`70152fc` for §5, `483d87d95b01` for §6.1 video simulation, `dd8aced3c216` for §6.2 SFU/throughput]; archived v1 streaming CSVs in §2–§4 come from the pre-migration `0x11B` sweeps [`4718188`/`f357118`].)*

### Headline Results (AMD Ryzen Threadripper 9980X, 64 Physical Cores, `AVX-512+GFNI`)

| Workload | Operating Point | 1-Core Result | 64-Core Result *(or 8T)* | Notes / Comparison |
|---|---|---:|---:|---|
| **Serval v1 Sliding Window (10% rep)** | `W = 1,024`, `S = 1,408 B` | **5.65 / 6.14 GB/s** (`3.83 us` p99) | **162.93** / 86.11 GB/s (`compact` canonical) | Beats Siamese on 1T enc, dec & emit p99 (`4.10 / 5.70`, `3.94 us`); `8T ccd_spread` **44.84 / 45.53 GB/s** |
| **Serval v1 Wide Window (10% rep)** | `W = 4,096`, `S = 1,408 B` | **3.88 / 4.71 GB/s** (`10.10 us` p99) | **45.32 / 40.25 GB/s** (paired sweep) | Beats Siamese **`2.70×` / `1.93×`** (1T) and **`3.74×` / `2.07×`** (64T); `25%` rep 64T **`4.97×` / `3.35×`** |
| **Serval v1 Wide Burst Recovery** | `W = 4,096`, `E = 1,024` burst | **2.81 ms** burst recovery* (`1.71 / 2.36 GB/s`) | — | *Includes `1,024` tail repairs (timer from 1st covering repair); `W = 16K, E = 16,384` full blackout in **89.58 ms** ([§4.3](#43-wide-blackout-per-op-latency--hot-working-set-benchmarks)) |
| **Serval v1 Hot Resident RSS & 64T** | `W = 1K..16K`, `1,200` / `1,408 B` | **2.79 / 11.65 MiB** (resident vs. virtual; `GF32`: **2.82 / 17.10 MiB**) | **220.98 / 176.52 GB/s** (`W = 1K, 10%`); `ptr_only`: **246.52 / 206.41** | Demand-paged cold tail (`+0 B` scratch HWM; `~16–32 KiB` `hot_prref` in `dec_ws`); `W = 16K` scales to `19.05 / 18.27 GB/s` (8T spread) |
| **Serval v2 Sliding-Window (`M2-DEC` & `R4`)** | `W = 128..16,384`, `S = 1,408 B` | **6.97 / 5.75 GB/s** `M2-DEC` (`AVX2+GFNI`: **6.67**; `AVX-512`: **6.44**); **380–691 ns** `R4` emit `p50` (`W = 128..1K`, `25%`) | — *(1T focus)* | `R4` emit **`380–1,172 ns`** across `W = 128..4K` (`10%–25%`), **`2.71×–11.19×` faster** than fresh Siamese (`1.03–13.12 us`), **`37.68×` tighter `p99`** at `W = 4K` (`1.30` vs `49.05 us`), `W = 8,192` in **`1.60 us`** & `W = 16,384` in **`2.94 us`** ([§5](#5-serval-v2-sub-microsecond-causal-streaming-m2-dec-r4-t32--t64)) |
| **Serval v2 Tiny-Packet (`T32` & Experimental `T64`)** | `W = 64`, `S = 64 B`, `burst = 1..4` | **120 ns** (`T32`) / **141–160 ns** (`T64`) emit `p50` | — *(1T focus)* | Median per-repair decode processing (`dec_rep_p50_ns`) **`170–260 ns`** (`T32`, `1–3`-pkt bursts, `29.4 KiB` RAM) and **`200–461 ns`** (exact-MDS `GF(2^64)` `T64`, `1–4`-pkt bursts, `37.7 KiB` RAM) on `AVX-512+GFNI` (`Scalar` `1.43–2.88 us`; [§5.3](#53-t32--t64-64-byte-tiny-packet-streaming-w--64-s--64-b-1-core)) |
| **Serval v2 Multi-Tier UEP (`STREAM_UEP`)** | `W = 128`, `1,200 B` SFU/tput; `1080p60` video sim (`1.25×` cap, `W = 160` @ `100 ms`) | **12.23 GB/s** `SR4` enc · **9.38 GB/s** `Norm-Cauchy` enc | **189.08 GB/s** enc (`16T`) · **30.32 GB/s** SFU relay (`16T`) | Cuts closed-loop video freeze duration **up to `37%`** vs equal-protection `R4` (`13.52 -> 8.55 s/min` on `100 ms / 60 ms RTT`; [§6](#6-serval-v2-unequal-error-protection-stream_uep-for-live-video--sfu-relays)) |

### Contents

1. [Test Environment, Methodology & Reproducibility](#1-test-environment-methodology--reproducibility)
2. [Progressive Causal Streaming ("CauchyCaterpillar Mode", 1 Core)](#2-progressive-causal-streaming-cauchycaterpillar-mode-1-core)
3. [Causal Sliding-Window Streaming vs. Competitors (`Siamese`, `CauchyCaterpillar`, `SWiF-Codec`)](#3-causal-sliding-window-streaming-vs-competitors-siamese-cauchycaterpillar-swif-codec)
4. [Multi-ISA Scaling, 1–64-Core Threadripper Scaling & Deep-Window Benchmarks](#4-multi-isa-scaling-164-core-threadripper-scaling--deep-window-benchmarks)
5. [Serval v2 Sub-Microsecond Causal Streaming (`M2-DEC`, `R4`, `T32` & `T64`)](#5-serval-v2-sub-microsecond-causal-streaming-m2-dec-r4-t32--t64)
6. [Serval v2 Unequal Error Protection (`STREAM_UEP`) for Live Video & SFU Relays](#6-serval-v2-unequal-error-protection-stream_uep-for-live-video--sfu-relays)
7. [Candid Engineering Tradeoffs: When to Choose Another Library](#7-candid-engineering-tradeoffs-when-to-choose-another-library)

---

## 1. Test Environment, Methodology & Reproducibility

### 1.1 Host Hardware & Software Provenance

Host metadata and external commit SHAs are recorded in [`results/competitors/environment.txt`](results/competitors/environment.txt) (captured `2026-12-13T14:10:20Z` on the same idle host for both Serval and the refreshed streaming competitor sweeps), [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md) (CPU core/CCD/L3 cache topology), and direct host inspection (`~503 GiB` usable RAM, Ubuntu 24.04 LTS):

| Component | Specification |
|---|---|
| **CPU** | AMD Ryzen Threadripper 9980X (64 physical Zen 5 cores / 128 threads; 8 CCDs × 8 cores; 32 MiB L3 per CCD = 256 MiB L3) |
| **Memory** | ~503 GiB usable RAM (host inspection) |
| **OS / Kernel** | Ubuntu 24.04 LTS (`g++` toolchain banner), Linux `6.8.0-151-generic` `x86_64` |
| **C/C++ Compiler** | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` (`-O3 -DNDEBUG -march=native` for streaming competitors; Serval multi-ISA per-TU dispatch with `-fno-exceptions -fno-rtti -fno-lto`) |
| **Max Host x86 ISA** | `AVX-512F/BW/VL/VBMI` + `GFNI` (`Avx512Gfni`) |
| **Sweep Timestamp & Provenance** | **Primitive RS `0x11D`**: `2026-12-15` (`70152fc`: `results/serval_v2_benchmarks.csv`) & `STREAM_UEP` (`483d87d95b01` §6.1 video playout; `dd8aced3c216` §6.2 SFU/throughput) + carried-forward `2026-12-15` fresh Siamese comparator baseline (`78a878d`: `results/competitors/siamese_progressive_fresh.csv`) + `2026-12-13T14:10:20Z` **pre-migration `0x11B`** (`4718188`/`f357118`, idle host, Release build, hooks OFF: archived v1 streaming and competitor CSVs; [wide-blackout & per-operation latency artifacts](results/wave_d_r2_highlights.csv) carried forward unchanged from `2026-12-12`) |

### 1.2 Competitor Commit Provenance & Capability Limits

| Library | Role | Git Commit | Built ISA / Backend | Architectural Limits Observed |
|---|---|---:|---|---|
| **Serval** (`cheetah-rateless`) | v1 & v2 Streaming | v1 `0x11B`: `4718188` / `f357118`; v2 `0x11D`: `70152fc` / `483d87d95b01` / `dd8aced3c216` | 6 x86-64 SIMD ISAs (`AVX-512+GFNI` → `SSSE3`, `VGF2P8AFFINEQB` planar GFNI + Pascal involution `0xFFAACC88F0A0C080`) + portable C++ `scalar` (plus cross-compiled ARM64 NEON `0x1D` `PMULL.P8` audited for `ARMv8.0-A`, `neoverse-v2` GB300, and `apple-m3`); current tree exports **`101` C99 ABI symbols** | Current tree uses primitive RS `GF(2^8)` polynomial `0x11D` (archived v1 CSVs in §2–§4 predate the `0x11B -> 0x11D` base-field migration; v2 CSVs in §5–§6 were measured on `0x11D`); Serval v1: `16 ≤ W ≤ 16,384` (full-window `E ≤ W` bursts); v2 `R4`/`M2-DEC` (`W ∈ {64, 128, 1,024, 4,096, 8,192, 16,384}`, `L ∈ {15, 85, 255}`, `4 ≤ S ≤ 65,536`, `S % 4 == 0`), `STREAM_UEP` (`W ≤ 240` `GF(2^8)` / `W ≤ 256` `GF(2^16)` & `GF(2^32)`, always-tiered variable `0..16,383 B`), `T32` (`W ∈ {64, 128}, 0..64 B`) & experimental `T64` (`W = 64, 0..64 B`) |
| [`catid/siamese`](https://github.com/catid/siamese) | Causal Streaming | `e19e75d` | `-O3 -march=native` (`AVX2` GF256) | `W ≤ 16,000`; max simultaneous recovery count `E ≤ 255` (`kMaximumLossRecoveryCount`) |
| [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) | Causal Streaming | `14b506a` | `-O3 -march=native` (`AVX2` GF256) | Hard cap `W ≤ 192` (`CCAT_MAX_WINDOW_PACKETS = 192`) |
| [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec) | RFC 8681 Streaming | `5d86635` | `-O3 -march=native` (scalar C reference) | `O(W^3)` Gaussian elimination; decode skipped (`encode-only`, `verified = 0`) at `W = 16,384`, `W = 4,096` bursts, and `64 KiB W ≥ 1,024` |

### 1.3 Strict Fair-Benchmarking Rules (No Strawmans)

- **Native ISA Parity:** Streaming competitors are compiled in `Release` mode with `-O3 -DNDEBUG -march=native`, while Serval compiles every SIMD leaf translation unit with its exact target ISA and selects the best backend dynamically via CPUID.
- **Identical Hot-Loop Conditions:** One-time lookup tables and reusable contexts/workspaces (`siamese_init()`, `StreamEncoder`/`StreamDecoder` workspaces) are pre-initialized outside steady-state timed loops and reused across runs.
- **Uniform `--full` Coverage & Explicit Workload Disclosures:** Payloads and loss traces use 64-byte-aligned deterministic seeded PRNGs (`bench/competitors/common_traces.hpp`), and threads pin to distinct physical cores (`sched_setaffinity` on CPUs `0..63`, avoiding SMT sibling contention). All 6 x86-64 SIMD ISAs ran uniform `--full` across every multi-ISA streaming suite (`1/8/32/64T compact` + `8T/32T ccd_spread`), while progressive streaming, extra burst sweeps, and paired v1 `ptr_only` reference runs executed on `avx512_gfni`. Remaining workload differences are disclosed inline:
  1. `SWiF-Codec` uses bounded shorter traces on **uniform-loss** runs (`512 / 1,536 / 4,608` sources at `1,408 B`; `256` at `64 KiB, W = 128`) and encode-only `skipped_slow` probes (at `W = 16,384`, `W = 4,096` bursts, and `64 KiB W ≥ 1,024` across both 10% and 25% repair) to keep runtime tractable, whereas all of its verified burst runs (`160 / 304` sources at `W = 128` [`1,408 B` & `64 KiB`] and `1,280 / 2,112 / 2,160` sources at `W = 1,024` [`1,408 B`]) match Serval's exact burst trace lengths ([§3.1](#31-uniform-loss-streaming-throughput--p99-emission-jitter-1-core)).
  2. v1 streaming default timed callbacks stage recovered packets into caller-owned buffers (`output_copy_mode = copy_staged`) to match `Siamese` and `CauchyCaterpillar` copy semantics; zero-copy `ptr_only` reference rows are archived alongside on `AVX-512+GFNI` ([§3.1](#31-uniform-loss-streaming-throughput--p99-emission-jitter-1-core), [§4.2](#42-1--8--32--64-core-threadripper-scaling-avx-512gfni-vs-siamese)). Multi-stream v1 benchmarks record both `compact` (contiguous CPUs `0..T-1`) and `ccd_spread` (round-robin across CCDs at `8T` and `32T`) placements ([§4.2](#42-1--8--32--64-core-threadripper-scaling-avx-512gfni-vs-siamese)).
  3. **v1 `verify_wire_consistency` Default:** `StreamConfig::verify_wire_consistency` defaults to `false` (trusting authenticated transports, skipping redundant payload re-verification for known/duplicate/overdetermined packets while retaining fail-closed structural and bounds checks, matching Siamese's and CauchyCaterpillar's trust model with opt-in `true` verification).
- **Consistent Throughput Units (`SI GB/s = 10^9 B/s`):**
  - *Streaming Trace Goodput:* total source payload bytes transmitted across the timed window trace divided by elapsed encode or decode time.
  - *Multi-Stream Scaling:* runs `T` independent codec streams concurrently across `T` pinned physical cores and reports aggregate throughput.
- **Mandatory Verification Gate:** Every timed `copy_staged` decode configuration verifies reconstructed source bytes bit-for-bit via `memcmp` on pre-poisoned output buffers (`verified = 1`; zero-copy `ptr_only` reference runs verify during calibration/warmup rather than timed copy-out). `SWiF-Codec` `skipped_slow` rows record encode-only probes (`verified = 0`).

### 1.4 Reproducibility Commands

```bash
# 1. From a clean Git checkout (required so UEP provenance stamps a clean 12-hex SHA without '-dirty'
#    before Steps 2a-2b rewrite tracked results/*.csv files), build all benchmark & UEP binaries in
#    Release mode with test hooks compiled out (GCC 13.3):
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=OFF -DCHEETAH_RATELESS_BUILD_TESTS=OFF \
      -DCHEETAH_RATELESS_BUILD_BENCHMARKS=ON \
      -DSERVAL_ENABLE_EXPERIMENTAL_V2=ON
cmake --build build-verify -j --target \
      bench_rateless bench_serval_v2 \
      serval_uep_eval_runner serval_uep_m2_tournaments serval_uep_sfu_bench

# 2a. Multi-ISA v1 streaming sweeps across all 6 x86-64 SIMD ISAs (matching results/*.csv):
./build-verify/bench_rateless --full --isa all_simd --threads 1,8,32,64 \
      --placement both --suite mode2 \
      --csv-dir results --competitor-csv-dir results/competitors

# 2b. AVX-512+GFNI progressive/burst streaming_file suite and paired v1 ptr_only rows:
./build-verify/bench_rateless --full --isa avx512_gfni --threads 1 \
      --suite streaming_file --csv-dir results
./build-verify/bench_rateless --full --isa avx512_gfni --threads 1,8,32,64 \
      --placement both --m2-copy-mode ptr_only --suite mode2 --append-csv \
      --csv-dir results --competitor-csv-dir results/competitors

# 2c. Portable C++ scalar v1 streaming verification sweep (writes /tmp/serval_scalar_out/serval_mode2_vs_cauchy.csv,
#     from which the 5 verified rows in results/serval_scalar_portability.csv are extracted):
./build-verify/bench_rateless --quick --isa scalar --threads 1 \
      --suite mode2 --csv-dir /tmp/serval_scalar_out

# 2d. Serval v2 low-latency streaming (m2, r4, t32, t64):
#     Individual suite examples (single suites print 1 verified line; --suite all prints 3 lines across m2, r4, and t32):
taskset -c 48 ./build-verify/bench_serval_v2 --suite r4 --isa avx512_gfni --w 4096 --s 1408 --cadence 10
taskset -c 48 ./build-verify/bench_serval_v2 --suite all --isa avx512_gfni
taskset -c 48 ./build-verify/bench_serval_v2 --suite t64 --isa avx512_gfni
#     Complete 120-row streaming sweep archived in results/serval_v2_benchmarks.csv (62 m2 + 16 r4 + 18 t32 + 24 t64;
#     scripts/run_serval_microscope.py also drives m2/r4/t32 under fail-closed quiet-host checks):
for w in 128 1024 4096 8192; do
  for loss in 5 10 15 25; do
    for ro in 0 16; do
      taskset -c 48 ./build-verify/bench_serval_v2 --suite m2 --isa avx512_gfni --w "$w" --s 1408 --loss "$loss" --reorder "$ro"
    done
  done
done
for isa in avx512 avx2_gfni avx2 avx128 ssse3 scalar; do
  for w in 128 1024 4096; do
    taskset -c 48 ./build-verify/bench_serval_v2 --suite m2 --isa "$isa" --w "$w" --s 1408 --loss 5 --reorder 0
  done
  for w in 1024 4096; do
    taskset -c 48 ./build-verify/bench_serval_v2 --suite m2 --isa "$isa" --w "$w" --s 1408 --loss 10 --reorder 16
  done
done
for w in 128 1024 4096 8192 16384; do
  for cad in 4 10; do
    taskset -c 48 ./build-verify/bench_serval_v2 --suite r4 --isa avx512_gfni --w "$w" --s 1408 --cadence "$cad"
  done
done
for isa in avx512 avx2_gfni avx2 avx128 ssse3 scalar; do
  taskset -c 48 ./build-verify/bench_serval_v2 --suite r4 --isa "$isa" --w 1024 --s 1408 --cadence 4
done
for isa in avx512_gfni avx512 avx2_gfni avx2 ssse3 scalar; do
  for b in 1 2 3; do
    taskset -c 48 ./build-verify/bench_serval_v2 --suite t32 --isa "$isa" --w 64 --s 64 --burst "$b"
  done
  for b in 1 2 3 4; do
    taskset -c 48 ./build-verify/bench_serval_v2 --suite t64 --isa "$isa" --w 64 --s 64 --burst "$b"
  done
done

# 2e. Serval v2 STREAM_UEP 1080p60 live-video shootout & multi-ISA / 16-core SFU relay CSVs (§6;
#     uses the clean-SHA binaries built in Step 1):
python3 -B simulations/uep_eval/run_r4_stage1_eval.py --build-dir build-verify --threads 16 --seeds 8
python3 -B simulations/uep_eval/run_r4_stage2_shootout.py --build-dir build-verify --threads 16 --seeds 8
./build-verify/serval_uep_sfu_bench --out-csv simulations/uep_eval/results/r4_stage1_sfu_multistream.csv
./build-verify/serval_uep_sfu_bench --multi-isa-sr-ab simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv

# 3. Fetch, build, verify, and run all 3 external streaming competitors (isolated in build-competitors/):
./bench/competitors/scripts/run_all.sh
#    (Fresh Siamese progressive sweep archived in results/competitors/siamese_progressive_fresh.csv
#     comes from: ./build-competitors/mode2/bench_siamese --progressive-only --progressive-out results/competitors/siamese_progressive_fresh.csv)

# Or pin exact §1.2 commits and run benchmarks:
./bench/competitors/scripts/fetch_deps.sh
for pair in siamese:e19e75d CauchyCaterpillar:14b506a swif-codec:5d86635; do
  repo="${pair%%:*}"; sha="${pair##*:}"
  git -C "build-competitors/deps/${repo}" fetch --depth 1 origin "${sha}" 2>/dev/null \
    || git -C "build-competitors/deps/${repo}" fetch --unshallow
  git -C "build-competitors/deps/${repo}" checkout "${sha}"
done
cmake -S bench/competitors -B build-competitors -DCMAKE_BUILD_TYPE=Release
cmake --build build-competitors -j
./bench/competitors/scripts/run_all.sh --skip-build

# 4. Regenerate all four publication PNG charts in docs/charts/ directly from measured CSVs:
python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py
python3 -B -W error::UserWarning bench/scripts/plot_uep_benchmarks.py
```

---

## 2. Progressive Causal Streaming ("CauchyCaterpillar Mode", 1 Core)

For interactive real-time media, games, and QUIC datagrams, what matters is per-packet `add_source_packet` ingestion latency, per-packet `emit_repair` tail latency (`p50 / p99 / p99.9 us`), and **matched first-recovery latency** on both **single-erasure (`e = 1`)** and **three-burst (`3 × e`)** loss traces ([`results/serval_stream_m2_progressive.csv`](results/serval_stream_m2_progressive.csv) vs. [`results/competitors/competitor_progressive_m2.csv`](results/competitors/competitor_progressive_m2.csv), both `output_copy_mode = copy_staged`):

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

**Key Takeaway (Like-for-Like Percentiles & Matched Recovery):** Polynomial-domain encoder super-block pacing, global rolling `Q_gamma` survivor polynomials, and hot/cold persistent RREF prefixes give Serval v1 the lowest `emit_repair` `p50`, `p99`, AND `p99.9` at `W = 128`, `W = 1,024`, and `W = 4,096` (`1,408 B`) — with `emit_repair` `p99.9` **`1.54×–16.59×` tighter** than Siamese across `W = 128..4,096` (`1.54×` at `W = 128`, `1.80×` at `W = 256`, `9.23×` at `W = 1,024`, `16.59×` at `W = 4,096`; at `W = 256` Siamese keeps a tighter `p99`: `1.52` vs. `1.91 us`). On matched **single-packet (`e = 1`)** recovery at `1,408 B`, Serval v1 is **`3.2×–3.7×` faster** than Siamese at `W = 128..1,024` (`1.77 / 3.02 / 15.35 us` vs. `5.77 / 11.26 / 49.39 us`) and `1.49×` faster than `CauchyCaterpillar` at `W = 128` (`1.77` vs. `2.63 us`), and wins **`3-Burst` (`3×16`)** first-recovery at both `W = 1,024` (`75.75` vs. `86.72 us`) and `W = 4,096` (`327.69` vs. `353.38 us`), while Siamese edges out Serval v1 on `3-Burst` at `W = 128..256` (`11.90 / 30.88 us` vs. `14.09 / 36.22 us`) and on `e = 1` at `W = 4,096` (`223.32` vs. `329.13 us`). At `W = 128, 64 KiB`, Serval v1 wins both recovery traces (`90.98` vs. `267.93 / 617.97 us` on `e = 1`; `791.65` vs. `951.32 / 1,285.4 us` on `3-Burst`) and `emit p99.9` (`146.5` vs. `463.5 us`), while Siamese keeps lower `emit p50 / p99` (`40.81 / 106.58` vs. `54.49 / 140.51 us`). Opt-in **Serval v2 `STREAM_R4`** ([§5.2](#52-r4-sliding-window-repair-emit-latency-vs-fresh-siamese-s--1408-b-1-core)) pushes `1,408 B` repair emission down to **`380 / 691 / 1,152 / 2,944 ns`** `p50` at `25%` repair (`381 / 701 / 1,172 / 3,125 ns` at `10%` repair) across `W = 128 / 1,024 / 4,096 / 16,384` (**`2.71×–11.01×` faster** at `25%` and **`2.71×–11.19×` faster** across `10%–25%` than fresh Siamese `1.03–13.12 us` over `W = 128..4,096`, with **`37.68×` tighter `p99`** at `W = 4,096` `10%` rate).

---

## 3. Causal Sliding-Window Streaming vs. Competitors (`Siamese`, `CauchyCaterpillar`, `SWiF-Codec`)

![Causal Sliding-Window Streaming: Multi-ISA Scaling & Competitors](docs/charts/mode2_isa_and_competitors.png)

### 3.1 Uniform-Loss Streaming Throughput & `p99` Emission Jitter (1 Core)

Comparing Serval (`AVX-512+GFNI` & `AVX2`, default `output_copy_mode = copy_staged` and `verify_wire_consistency = false`) against `Siamese`, `CauchyCaterpillar`, `SWiF-Codec` (RFC 8681), and Serval's own `Direct O(W) SIMD Cauchy` encoder reference ([`results/serval_mode2_vs_cauchy.csv`](results/serval_mode2_vs_cauchy.csv) vs. [`results/competitors/mode2_streaming.csv`](results/competitors/mode2_streaming.csv)):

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

**Streaming Performance Inflection:** Combining polynomial-domain encoder super-block pacing, global rolling `Q_gamma` survivor polynomials, hot/cold working-set compaction, and the `verify_wire_consistency = false` default gives Serval (`AVX-512+GFNI`, `1,408 B`) the win on **encode, decode, AND emit `p99`** at **`W = 1,024`** (`5.65 / 6.14 GB/s`, `3.83 us` vs. Siamese `4.10 / 5.70 GB/s`, `3.94 us` at 10%; `3.52 / 3.12 GB/s`, `3.29 us` vs. `2.08 / 2.58 GB/s`, `3.31 us` at 25%) and at **`W = 4,096`** (`3.88 / 4.71 GB/s`, `10.10 us` vs. `1.44 / 2.44 GB/s`, `13.66 us` at 10%; `2.35 / 2.16 GB/s`, `7.22 us` vs. `0.61 / 0.92 GB/s`, `13.47 us` at 25%). At `W = 128` (`1,408 B`), Serval leads encode (`8.12` vs. Siamese `6.64` and CCat `5.29 GB/s`) and 10% emit `p99` (`1.60` vs. `1.86` and `2.38 us`; at 25%, Siamese `1.13 us` edges out Serval `1.15 us`), while Siamese (`9.57 GB/s` at 10%, `6.04 GB/s` at 25%) and CauchyCaterpillar (`9.09 GB/s` at 10%) still lead uniform-loss decode. On non-GFNI `AVX2`, Siamese retains the lead at `W = 1,024` (`4.10 / 5.70` vs. Serval `AVX2` `2.43 / 2.83 GB/s`).

*\*Methodology notes:*
- *`cauchy_steady_slice = 256` (marked `*` above): for `S = 1,408 B` at `W = 16,384` and `S = 64 KiB` at `W ≥ 4,096`, both Direct Cauchy `cauchy_enc_gbps` and `enc_speedup_vs_cauchy` compare Serval and Direct Cauchy over an identical full-window 256-source steady-state slice (`notes = cauchy_steady_slice=256`), whereas Serval's `encode_gbps` column reports full-trace goodput.*
- *Trace lengths across windows & payload sizes:* All 6 Serval ISAs (including `AVX-128`), `Siamese`, and `CauchyCaterpillar` run **identical** full uniform-loss trace lengths: `2,048 / 2,048 / 4,096 / 8,192 / 32,768` sources for `W = 128 / 256 / 1,024 / 4,096 / 16,384` at `1,408 B`, and `1,024 / 2,048 / 2,048 / 6,144 / 32,768` sources at `64 KiB`. Only `SWiF-Codec` uses bounded shorter traces on **uniform-loss** runs (`512 / 1,536 / 4,608` sources at `1,408 B`; `256` sources at `64 KiB, W = 128`) and encode-only `skipped_slow` probes, whereas all verified `SWiF-Codec` burst runs (`160 / 304` sources at `W = 128` [`1,408 B` & `64 KiB`] and `1,280 / 2,112 / 2,160` sources at `W = 1,024` [`1,408 B`]) match Serval's exact burst trace lengths.

### 3.2 Contiguous Burst Recovery (`E = 32, 256, 1,024`, `S = 1,408 B`, 25% Repair, 1 Core)

Contiguous link fades (Wi-Fi roaming, LEO satellite handover, micro-bursts in datacenter fabrics) drop `E` consecutive packets at once (canonical burst table sourced from [`results/serval_mode2_vs_cauchy.csv`](results/serval_mode2_vs_cauchy.csv) vs. [`results/competitors/mode2_streaming.csv`](results/competitors/mode2_streaming.csv); additional `E = 16` burst rows are archived in [`results/serval_stream_m2_bursts.csv`](results/serval_stream_m2_bursts.csv), and extreme blackouts up to `W = 16,384, E = 16,384` are measured in [§4.3](#43-wide-blackout-per-op-latency--hot-working-set-benchmarks)). `CauchyCaterpillar` stops at `W = 192` and `Siamese` has a hard compile-time cap of `E ≤ 255` simultaneous erasures (`kMaximumLossRecoveryCount = 255`):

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

*\*Burst-trace & timer disclosure: At `25%` repair, the three capacity-boundary pairs marked `*` — `(W = 128, E = 32)`, `(W = 1,024, E = 256)`, and `(W = 4,096, E = 1,024)` (`notes = burst_tail_repairs_at_window_W`) — append `E` surviving tail repairs after source transmission. The other six rows run ordinary `25%` cadence with no repair-only tail. On all rows, the burst-recovery timer starts at arrival of the first surviving covering repair. Serval beats Siamese on **encode, full-trace stream decode goodput, AND median burst recovery latency** across all shared tested `E = 32` windows at `S = 1,408 B` (`W = 128, 1,024, 4,096`: `31 / 113 / 403 us` vs. `55 / 198 / 783 us`, **`1.75×–1.94×` faster** than Siamese and **`2.62×` faster** than CauchyCaterpillar at `W = 128`; stream decode `6.22 / 13.97 / 12.31 GB/s` vs. `3.82 / 11.00 / 10.41 GB/s`; note Siamese still edges out repair emit `p99` at `W = 128, E = 32`: `1.032` vs. `1.272 us`), and is the only fast codec surviving `E = 256` (`331 us` at `W = 1,024`) and `E = 1,024` (`2,808 us` at `W = 4,096`).*

---

## 4. Multi-ISA Scaling, 1–64-Core Threadripper Scaling & Deep-Window Benchmarks

### 4.1 Complete 6-ISA SIMD Matrix + Portable C++ `scalar` Backend (1 Core, `Enc / Dec GB/s`)

Runtime CPUID dispatch automatically picks the highest-priority supported x86-64 backend per host ([`results/serval_mode2_vs_cauchy.csv`](results/serval_mode2_vs_cauchy.csv) and [`results/serval_scalar_portability.csv`](results/serval_scalar_portability.csv); note that on 64-core memory-bound decode points such as `64T` v1 canonical decode, `AVX2+GFNI` `86.51 GB/s` slightly exceeds `AVX-512+GFNI` `86.11 GB/s`). All 6 x86-64 SIMD backends ran uniform `--full` sweeps across all 5 windows (`W = 128..16,384`):

**Serval v1 Sliding-Window Streaming — 25% Repair / 15% Uniform Loss (`S = 1,408 B`, 1 Core, Uniform `--full` Across All 6 ISAs):**

| `W` | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `AVX-128` | `SSSE3` | `512+GFNI / SSSE3` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | **5.62 / 3.98** | 3.97 / 3.10 | 4.05 / 3.10 | 2.38 / 2.03 | 1.19 / 1.14 | 1.07 / 1.03 | `5.2× / 3.8×` |
| 256 | **5.56 / 3.26** | 3.87 / 2.61 | 3.86 / 2.64 | 2.25 / 1.79 | 1.12 / 0.99 | 1.00 / 0.88 | `5.6× / 3.7×` |
| 1,024 | **3.52 / 3.12** | 2.67 / 2.17 | 2.66 / 2.32 | 1.55 / 1.52 | 0.75 / 0.73 | 0.68 / 0.70 | `5.2× / 4.5×` |
| 4,096 | **2.35 / 2.16** | 1.15 / 1.22 | 1.31 / 1.34 | 0.64 / 0.88 | 0.29 / 0.37 | 0.29 / 0.36 | `8.2× / 5.9×` |
| 16,384 | **0.81 / 0.82** | 0.38 / 0.40 | 0.46 / 0.44 | 0.21 / 0.29 | 0.09 / 0.11 | 0.10 / 0.11 | `8.4× / 7.1×` |

**Portable C++ `scalar` v1 Streaming Backend ([`results/serval_scalar_portability.csv`](results/serval_scalar_portability.csv), 1 Core, 5/5 `verified = 1`):**

| Window `W` | `S` | Operating Point | Encode (GB/s) | Decode (GB/s) | Verified |
|---:|---:|---|---:|---:|---:|
| 128 | 1,408 B | `r=25.0%_uniform_15` | 0.1146 | 0.1301 | 1 |
| 128 | 1,408 B | `r=25.0%_burst_32` | 0.1055 | 0.1517 | 1 |
| 256 | 64 KiB | `r=10.0%_uniform_5` | 0.1373 | 0.1520 | 1 |
| 1,024 | 1,408 B | `r=25.0%_uniform_15` | 0.0610 | 0.0636 | 1 |
| 1,024 | 1,408 B | `r=25.0%_burst_256` | 0.0434 | 0.0772 | 1 |

> **ARM64 NEON & Runtime `FEAT_SHA3` Note:** Serval ships a complete `51/51`-slot native `ARM64 NEON` SIMD streaming backend (`CHEETAH_RATELESS_HAS_NEON=1`): baseline translation units compile strictly to portable `ARMv8.0-A` Advanced SIMD + `vmull_p8` `0x1D` (`0` `PMULL64`, `SHA3`, or SVE leaks), while isolated `+sha3` kernel leaves (`EOR3` 3-way XOR) dispatch dynamically at runtime when `FEAT_SHA3` is detected (unified across Apple Silicon, AWS Graviton, and NVIDIA GB300 `neoverse-v2`). This benchmark host is `x86_64`, so ARM64 builds are cross-compiled and statically ELF/instruction-audited via `tests/audit_isa.py` (with `qemu-aarch64` user-mode test execution run as a separate runtime verification step; no native ARM64 timing table is included in this `x86_64` report).

### 4.2 1 → 8 → 32 → 64-Core Threadripper Scaling (`AVX-512+GFNI` vs. Siamese)

Multi-stream v1 streaming reports both `compact` (contiguous CPUs `0..T-1`) and `ccd_spread` (round-robin across CCDs at `8T` and `32T`, isolating L3-capacity effects across the 8 Zen 5 CCDs) alongside paired zero-copy `ptr_only` reference points (`*` marks `ccd_spread` at `8T`/`32T`):

**Canonical `bench_rateless` Multi-Stream Sweep (`W = 1,024, S = 1,408 B, 10%` Repair / `5%` Loss, `Enc / Dec GB/s`):**

| Codec (`Output Copy Mode`) | Placement | 1 Core (`Enc / Dec`) | 8 Cores (`Enc / Dec`) | 32 Cores (`Enc / Dec`) | 64 Cores (`Enc / Dec`) |
|---|---|---:|---:|---:|---:|
| **Serval v1** (`512+GFNI`, `copy_staged`) | `compact` | **5.65 / 6.14** | **33.05** / 24.17 | **112.08** / 71.67 | **162.93** / 86.11 |
| **Serval v1** (`512+GFNI`, `copy_staged`) | `ccd_spread` | *(1T compact)* | **44.84 / 45.53** | **119.89** / 103.59 | *(64T compact)* |
| **Serval v1** (`512+GFNI`, `ptr_only`) | `compact` / `ccd_spread`* | 5.39 / 6.16 | 44.93 / 46.83* | 84.46 / 82.99* | 152.15 / 85.77 |
| **Siamese** (`AVX2`, `copy_staged`) | `compact` | 4.10 / 5.70 | 23.41 / **31.32** | 78.90 / **101.59** | 127.83 / **132.87** |
| **Siamese** (`AVX2`, `copy_staged`) | `ccd_spread` | *(1T compact)* | 30.14 / 40.98 | 90.58 / **126.16** | *(64T compact)* |

**Dedicated Paired Multi-Core Sweep Across `W = 1,024..16,384` ([multi-core scaling & resident-memory CSV](results/next_wave_highlights.csv), `Enc / Dec GB/s`):**

Both codecs run identical isolated traces under identical pinning (`1T = CPU 8 [CCD 1]`, `8T compact = CPUs 8..15`, `8T ccd_spread = 1/CCD` with Core 0 free, `64T = CPUs 0..63`), with `copy_staged` default plus `64T` zero-copy `ptr_only`:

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

At `W = 4,096` (`S = 1,408 B`), Serval sweeps every thread count and placement, beating Siamese on `64T` by **`3.74× / 2.07×`** at `10%` repair (`45.32 / 40.25` vs. `12.11 / 19.40 GB/s`) and **`4.97× / 3.35×`** at `25%` repair (`28.74 / 27.30` vs. `5.79 / 8.14 GB/s`); at `W = 16,384`, Siamese is `unsupported_W` while Serval scales to **`19.05 / 18.27 GB/s`** on `8T ccd_spread` and **`10.95 / 29.82 GB/s`** (`31.14 GB/s` `ptr_only`) on `64T`. At `W = 1,024`, Serval leads encode everywhere (`1.41×–1.77×` on `1,408 B`, peaking at **`220.98 GB/s`** `copy_staged` / **`246.52 GB/s`** `ptr_only` on `64T`) and `8T ccd_spread` decode on `1,408 B` (`45.85` vs. `42.56` at 10%, `23.95` vs. `19.36` at 25%), while Siamese retains the `64T compact` decode lead (`235.87` vs. `176.52 GB/s` at 10%; `102.77` vs. `84.70 GB/s` at 25%). On bulk `64 KiB` (`bench_rateless`), `8T ccd_spread` reaches `18.48 / 13.75 GB/s` vs. `4.53 / 3.75 GB/s` `compact`, directly exposing single-CCD L3/DRAM saturation.

<a id="44-wide-blackout-per-op-latency--hot-working-set-benchmarks"></a>
### 4.3 Wide Blackout, Per-Op Latency & Hot Working-Set Benchmarks

Archived from the [wide-blackout & per-operation latency CSV](results/wave_d_r2_highlights.csv) and [multi-core scaling & resident-memory CSV](results/next_wave_highlights.csv) (Release build, hooks OFF, `AVX-512+GFNI`, `100%` `memcmp`-verified):

#### Wide & Full-Window Blackout Recovery (`S = 1,408 B`, `verify_wire_consistency = false`, 1T)

| `W` | Burst `E` | Burst Recovery `p50` | Burst Recovery `p99` | Burst Payload Rate | Stream Decode Goodput |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 32 | **63.5 us** | 133.9 us | 0.71 GB/s | **16.33 GB/s** |
| 1,024 | 256 | **283.4 us** | 394.5 us | 1.27 GB/s | **4.76 GB/s** |
| 4,096 | 1,024 | **2.39 ms** | 2.77 ms | 0.60 GB/s | **2.34 GB/s** |
| 4,096 | 2,048 | **4.46 ms** | 5.01 ms | 0.65 GB/s | **1.28 GB/s** |
| 16,384 | 4,096 | **27.69 ms** | 30.31 ms | 0.21 GB/s | **0.80 GB/s** |
| 16,384 | 16,384 | **89.58 ms** | 96.21 ms | 0.26 GB/s | **0.26 GB/s** |

Serval recovers an entire **`W = 16,384, E = 16,384`** (`23.1 MB`) contiguous blackout in **`89.58 ms`** (`p50`, bit-exact `verified = 1`).

#### v1 Streaming Encoder Per-Operation Latency Across Small, MTU & Bulk Payloads (1 Core)

Selected operating points (`30` of `48` rows; the remaining `18` rows at `S = 1,200 B` and `W = 512` are archived in the [wide-blackout & per-operation latency CSV](results/wave_d_r2_highlights.csv) and [JSON](results/wave_d_r2_highlights.json)):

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

#### v1 `StreamDecoder` Hot Resident RSS (`mmap` + `mincore()`, `11/11` Verified)

Contiguous `kHotEqCap = 64` / `kHotPrrefCap = 64` hot persistent-RREF prefixes and bounded `hot_outer` / `kHotUnkCap = 128` transient scratch keep steady-state streaming inside a compact hot working set while leaving the full worst-case blackout cold tail untouched and demand-paged (`+0 B` v1 scratch HWM; `~16–32 KiB` `hot_prref` in `dec_ws`):

| `W` | `S` | Parity Field & Loss | Workspace (`Res / Virt MiB`) | Scratch (`Res / Virt MiB`) | Total (`Res / Virt MiB`) | `% Resident` | Virt / Res Ratio |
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

#### Blocked `+0 B` In-Place Taylor / Lucas-Zeta Basis Conversion (`22/22` Verified, 1 Core)

Shared across the tower polynomial primitives, blocked in-place `c2m` (novel-to-monomial) and `m2c` (monomial-to-novel) basis transforms use `36.84%` fewer element XORs than unblocked recursive sweeps at `N = 256` (`50.77%` fewer at `N = 65,536`) with SWAR 16-lane leaf kernels and `≥ 64 B` SIMD `xor_buf`:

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

---

## 5. Serval v2 Sub-Microsecond Causal Streaming (`M2-DEC`, `R4`, `T32` & `T64`)

The opt-in **Serval v2** streaming wire profiles in [`include/serval/serval_c.h`](include/serval/serval_c.h) (`SERVAL_WIRE_V1 == 0` remains the v1 streaming default) target sub-microsecond causal streaming for live video, cloud gaming, VoIP, haptics, and telemetry using rolling periodic `R4` parity banks (`L ∈ {15, 85, 255}` for `W ∈ {64, 128, 1,024, 4,096, 8,192, 16,384}`) and register-resident `64 B` `GF(2^32)` (`T32`, `W ∈ {64, 128}`) / exact-MDS `GF(2^64)` (`T64`, `W = 64`) tiny-packet kernels.

Every number in §5.1–§5.3 and the chart below comes directly from [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`120 / 120` streaming rows `verified = 1`) and [`results/competitors/siamese_progressive_fresh.csv`](results/competitors/siamese_progressive_fresh.csv) (`16` verified rows + `2` `unsupported_W` rows at `W = 16,384`), captured on the same idle Threadripper 9980X (`S = 1,408 B` unless noted, 1 physical core).

![Serval v2 Low-Latency Causal Streaming: M2-DEC, R4, T32 & T64](docs/charts/v2_streaming_m2_r4_tiny.png)

### 5.1 `M2-DEC` Sliding-Window Decode Goodput (`S = 1,408 B`, 1 Core, `STREAM_R4` Wire Profile)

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

### 5.2 `R4` Sliding-Window Repair Emit Latency vs. Fresh Siamese (`S = 1,408 B`, 1 Core)

`R4` `cadence = 4` (1 repair per 4 sources = `25%` repair rate) and `cadence = 10` (`10%` repair rate) compared directly against fresh same-day [`results/competitors/siamese_progressive_fresh.csv`](results/competitors/siamese_progressive_fresh.csv) (`copy_staged`, `AVX2`):

| `W` | Rate (`Cadence`) | Serval v2 `R4` Emit `p50 / p99` | `R4` Amortized Combined / Pkt | Fresh Siamese Emit `p50 / p99 / p99.9` | `R4` Emit Speedup (`p50 / p99`) |
|---:|---|---:|---:|---:|---|
| 128 | 25% (`cad = 4`) | **380 ns / 440 ns** | 294.4 ns (`240.2 KiB` ws) | 1,031 ns / 1,291 ns / 4.52 us | **`2.71×` / `2.93×`** |
| 128 | 10% (`cad = 10`) | **381 ns / 460 ns** | 251.0 ns (`240.2 KiB` ws) | 1,412 ns / 2,680 ns / 5.59 us | **`3.71×` / `5.83×`** |
| 256 | 25% / 10% | `unsupported_W` (`R4` `W ∈ {64, 128, 1K..16K}`) | — | 1,262 / 1,563 ns (`25%`); 1,652 / 4,289 ns (`10%`) | — |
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

### 5.3 `T32` & `T64` 64-Byte Tiny-Packet Streaming (`W = 64, S = 64 B`, 1 Core)

Designed for sub-microsecond VoIP frames, haptics, and industrial/robotic telemetry (`T32` supports `W ∈ {64, 128}` and experimental `T64` supports `W = 64`, benchmarked here at `W = 64`, max payload `S = 64 B` with rotating `0, 17, 32, 63, 64 B` source lengths; `enc_ws = 5,440 B` [`5.31 KiB`]; `dec_ws = 24,704 B` [`24.13 KiB`, `29.44 KiB` total] for `GF(2^32)` `T32` and `33,152 B` [`32.38 KiB`, `37.69 KiB` total] for zero-failure exact-MDS `GF(2^64)` `T64`). Every cell reports `Emit p50/p99 · Per-Repair Dec p50` in nanoseconds (`ns`), where `Per-Repair Dec p50` (`dec_rep_p50_ns`, also plotted in the right panel of the §5 chart above) is the **median processing time per incoming `serval_stream_v2_decoder_add_repair()` call** during `1..3`-packet (`T32`) or `1..4`-packet (`T64`) erasure bursts (recovered-packet extraction is timed separately, so `dec_rep_p50_ns` measures per-repair decode work rather than cumulative multi-repair burst elapsed time):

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

## 6. Serval v2 Unequal Error Protection (`STREAM_UEP`) for Live Video & SFU Relays

Throughput and SFU rows in §6.2 were measured on the same idle **64-core AMD Ryzen Threadripper 9980X** (`Zen 5`, `AVX-512+GFNI`, primitive RS `0x11D`, commit `dd8aced3c216`, `100%` `memcmp`-verified on all `Decode` and `SFU_Relay` recovery rows; CSV artifacts under [`simulations/uep_eval/results/`](simulations/uep_eval/results/), plotted via `python3 -B -W error::UserWarning bench/scripts/plot_uep_benchmarks.py`). Deterministic discrete-event live-video playout metrics in §6.1 ([`r4_stage2_full_shootout_summary.csv`](simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv), commit `483d87d95b01`) are hardware-independent channel simulations verified `100%` bit-exact.

![Serval v2 UEP Live Video Protection](docs/charts/serval_uep_video_protection.png)

![Serval v2 UEP Streaming Throughput](docs/charts/serval_uep_throughput.png)

### 6.1 1080p60 3-Layer Live Video Playout Under Strict `1.25×` Chronological Wire Cap

Evaluated across `144` open-loop channel/bitrate cells × `8` seeds (`1,152` seeded runs per arm in `OPEN_tau50`) and `96` closed-loop cells × `8` seeds (`768` seeded runs per arm in `CLOSED_*`; [`r4_stage2_full_shootout_summary.csv`](simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv), `TL3_0B` 3-layer temporal hierarchy) under a strictly monotonic wall-clock wire budget ($`4 W(t_k) \le 5 M(t_k)`$, charging all source packets, FEC parity, paid `16 B` `RTCP NACK`s, paid retransmissions, and paid `16 B` reference-frame `RTCP PLI`s with `0` chronological overshoots and `0` backdated events):

| Suite (`TL3_0B`, `1,152` Open / `768` Closed Runs/Arm) | `Serval v2 R4` Equal Prot. (`L0` / `All` / Freeze) | `Serval v1 + NACK` (`L0` / `All` / Freeze) | `Expanding-Window RS` (`L0` / `All` / Freeze) | `Time-Paced EW-RS` (`L0` / `All` / Freeze) | **`STREAM_UEP` `GF(2^8)` Schur** (`L0` / `All` / Freeze) | **`STREAM_UEP` `GF(2^32)` Cauchy** (`L0` / `All` / Freeze) |
|---|---:|---:|---:|---:|---:|---:|
| **`OPEN_tau50`** *(50 ms open-loop)* | 31.07% / 29.35% / 42.02 s | *(28.21% / 26.78% / 43.61 s\*)* | 44.08% / 41.82% / 34.43 s | **47.62% / 44.87% / 32.42 s** | 46.87% / 44.03% / 32.81 s | 46.66% / 43.83% / 32.94 s |
| **`CLOSED_tau33_rtt60`** *(33 ms, 60 ms RTT)* | 85.14% / 80.37% / 10.82 s | 84.86% / 79.68% / 10.85 s | 89.88% / 84.98% / **7.61 s** | 89.75% / 85.05% / 7.97 s | **89.93% / 85.21%** / 7.71 s | **89.93%** / 85.21% / 7.72 s |
| **`CLOSED_tau50_rtt20`** *(50 ms, 20 ms RTT)* | 85.66% / 81.58% / 10.15 s | 86.60% / 82.21% / 9.68 s | 89.86% / 85.94% / 7.62 s | **90.77% / 86.35%** / 7.13 s | 90.68% / 85.52% / 7.10 s | 90.72% / 85.55% / **7.09 s** |
| **`CLOSED_tau50_rtt60`** *(50 ms, 60 ms RTT)* | 78.10% / 74.43% / 14.54 s | 76.83% / 73.40% / 15.20 s | 84.70% / 80.99% / 10.64 s | **86.09% / 81.88%** / 9.86 s | 85.91% / 81.62% / **9.85 s** | 85.95% / 81.59% / 9.86 s |
| **`CLOSED_tau50_rtt120`** *(50 ms, 120 ms RTT)* | 77.44% / 73.81% / 14.92 s | 76.22% / 72.82% / 15.55 s | 84.19% / 80.49% / 10.95 s | **85.60% / 81.42%** / 10.15 s | 85.52% / 81.27% / **10.09 s** | 85.55% / 81.23% / **10.09 s** |
| **`CLOSED_tau100_rtt60`** *(100 ms, 60 ms RTT)* | 79.53% / 76.43% / 13.52 s | 81.49% / 77.51% / 12.70 s | 86.61% / 82.85% / 9.52 s | 87.04% / 83.10% / 9.34 s | **87.75% / 83.48% / 8.55 s** | 87.59% / 83.32% / 8.65 s |

*\*In `OPEN_tau50` (no ARQ backchannel), `Serval v1` runs open-loop mid-frame repair emission; Freeze column reports `freeze_ms_per_min / 1,000` in seconds of frozen video per minute.*

**Transparent Open-Loop vs. Closed-Loop Takeaways:**
- **Vs. Equal-Protection Streaming (`Serval v2 R4` and `Serval v1 + NACK`):** Prioritizing `HIGH`/`MID` reference tiers via `STREAM_UEP` raises playable base-layer `L0` delivery by **`+4.79` to `+15.80 pp`** over equal-protection `Serval v2 R4` and cuts interactive freeze duration by **`28%–37%`** (e.g., **`13.52 -> 8.55 s/min`** at `100 ms` playout / `60 ms` RTT, and **`15.55 -> 10.09 s/min`** vs `Serval v1 + NACK` at `50 ms` playout / `120 ms` RTT).
- **Where Time-Paced Expanding-Window RS Leads vs. Where `STREAM_UEP` Leads:** In pure open-loop `TL3_0B` without feedback, spacing mini-GOP parity across inter-frame gaps gives `Time-Paced EW-RS` a genuine **`+0.75` to `+0.96 pp`** `L0` lead on `OPEN_tau50` (`47.62%` vs `46.87%`) and `+2.70` to `+3.51 pp` across held-out `18–45 ms` open-loop outages. Conversely, on **`CLOSED_tau100_rtt60`** (where NACKs and UEP repairs coordinate within budget) `STREAM_UEP` leads both `Time-Paced EW-RS` (`87.75%` vs `87.04%`, `-0.79 s/min` freeze) and `EW-RS + NACK` (`87.75%` vs `87.29%`, `-1.18 s/min` freeze), and on **`OPEN_tau50` `IPPP` deep P-frame chains** `STREAM_UEP` leads `Time-Paced EW-RS` by **`+9.74 pp`** (`30.80%` vs `21.05%` playable all-frames).

### 6.2 Multi-ISA `1T` Portability & `1–16` Core SFU Relay Throughput (`W = 128`, `1,200 B` Payload / `1,201 B` Internal Slot)

Measured through the public `libserval.so` C99 ABI (`W = 128`, public `packet_bytes = 1,200` [`1,201 B` internal working slot = `1,200 B` payload + `1 B` internal tier metadata, which is what the existing chart footer's `packet_bytes = 1201` denotes], `U = 32, V = 128, reorder = 16`; `24` source + `4` repair cohorts with `3` packets dropped [`12.5%` packet / `~15.13%` weighted media-byte loss] for `SR4`, `Norm-Cauchy`, `GF16`, and `GF32`, and `16` source + `6` repair cohorts with `4` packets dropped for `SR6`; `100%` `memcmp`-verified on all `Decode` and `SFU_Relay` rows, while `Encode`-only rows time pure encoding with `verified_pkts = 0`; [`r4_stage3_multi_isa_sr_ab.csv`](simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv) and [`r4_stage1_sfu_multistream.csv`](simulations/uep_eval/results/r4_stage1_sfu_multistream.csv)). Self-reciprocal `SR4`/`SR6` polynomial constant-sharing and paired-vector SIMD recurrence scheduling are credited to **Correspondence with Jeff Reid `<jeffareid@jeffareid.net>`**.

**1-Core Multi-ISA UEP Encode Offered Media Throughput (`GB/s`, Mean ± 95% CI, `L1_L2_warm`):**

| UEP Profile / Law (`SERVAL_WIRE_V2_STREAM_UEP`) | `AVX-512+GFNI` | `AVX-512` | `AVX2+GFNI` | `AVX2` | `SSSE3` | `Scalar` | Workspace (`Enc / Dec`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`GF8_SR_COHORT` (`SR4`, 4-parity)** | **12.23 ± 0.11** | **9.77 ± 0.07** | **9.69 ± 0.05** | **6.03 ± 0.02** | **3.67 ± 0.01** | **0.960 ± 0.001** | `162.8 / 382.9 KiB` |
| **`GF8_NORM_CAUCHY` (H-First Schur)** | 9.38 ± 0.07 | 7.68 ± 0.04 | 8.29 ± 0.05 | 5.49 ± 0.02 | 3.66 ± 0.01 | 0.791 ± 0.001 | `158.1 / 382.9 KiB` |
| **`GF16_CAUCHY` (`GF(2^16)` Cauchy)** | 8.77 ± 0.08 | 7.46 ± 0.05 | 7.59 ± 0.04 | 5.30 ± 0.03 | 2.95 ± 0.01 | 0.663 ± 0.000 | `166.1 / 401.0 KiB` |
| **`GF8_SR_COHORT` (`SR6`, 6-parity)** | 7.50 ± 0.05 | 6.10 ± 0.04 | 6.21 ± 0.04 | 4.77 ± 0.02 | 3.31 ± 0.01 | 0.724 ± 0.023 | `165.2 / 382.9 KiB` |
| **`UEP_2TIER_EGS` (`GF(2^32)` Cauchy)** | 5.90 ± 0.03 | 4.39 ± 0.04 | 4.69 ± 0.03 | 3.25 ± 0.02 | 1.92 ± 0.00 | 0.416 ± 0.000 | `166.1 / 401.0 KiB` |

**1–16 Core Multi-Stream Encode, Decode & True Decode-to-Re-Encode SFU Relay (`AVX-512+GFNI`, Mean `GB/s`):**

| Engine / Operation | Cache Regime (`Streams/Core`) | `1T` | `2T` | `4T` | `8T` | `16T` (`Wire GB/s`) | `16T` `p50 / p99` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`GF8_SR_COHORT` (`SR4`) Encode** | `L1_L2_warm` (`1×`) | **12.38** | **24.63** | **48.46** | **96.66** | **189.08 ± 3.87** (`241.07`) | `1.68 / 1.82 us` |
| **`GF8_NORM_CAUCHY` Encode** | `L1_L2_warm` (`1×`) | 9.36 | 18.75 | 37.65 | 73.95 | **145.99 ± 1.64** (`184.75`) | `2.19 / 2.33 us` |
| **`GF16_CAUCHY` Encode** | `L1_L2_warm` (`1×`) | 8.71 | 17.36 | 33.72 | 68.31 | **135.27 ± 1.80** (`171.15`) | `2.33 / 2.48 us` |
| **`UEP_2TIER_EGS` (`GF32`) Encode** | `L1_L2_warm` (`1×`) | 5.87 | 11.75 | 23.24 | 46.34 | **91.80 ± 2.44** (`116.42`) | `3.41 / 3.60 us` |
| **`GF8_NORM_CAUCHY` Encode** | `Cold_SFU_32x` (`32×` = `512` streams) | 6.44 | 9.72 | 15.84 | 20.81 | **34.69 ± 0.26** (`43.55`) | `4.41 / 10.00 us` |
| **`GF8_SR_COHORT` (`SR4`) Encode** | `Cold_SFU_32x` (`32×` = `512` streams) | 7.59 | 10.99 | 15.62 | 19.02 | **37.47 ± 10.74** (`37.76`) | `4.29 / 10.28 us` |
| **`GF8_NORM_CAUCHY` Decode** *(3/24 pkts, ~15.1% byte loss)* | `Cold_SFU_32x` (`32×` = `512` streams) | 3.10 | — | — | — | **27.22 ± 1.78** (`29.13`) | `10.82 / 14.54 us` |
| **`GF8_SR_COHORT` (`SR4_HFirst`) SFU Relay** *(Dec→Enc)* | `L1_L2_warm` (`1×`) | **2.14** | **4.23** | **8.23** | **15.14** | **30.32 ± 0.34** (`37.90`) | `9.80 / 11.14 us` |
| **`GF8_NORM_CAUCHY` SFU Relay** *(Dec→Enc)* | `L1_L2_warm` (`1×`) | 2.05 | 4.12 | 7.89 | 14.30 | **29.34 ± 0.46** (`36.34`) | `10.37 / 12.23 us` |
| **`GF8_NORM_CAUCHY` SFU Relay** *(Dec→Enc)* | `Cold_SFU_32x` (`32×` = `512` streams) | 1.87 | 3.37 | 5.72 | 9.01 | **15.27 ± 0.18** (`19.33`) | `19.53 / 24.78 us` |
| **`GF8_SR_COHORT` (`SR4`) SFU Relay** *(Dec→Enc)* | `Cold_SFU_32x` (`32×` = `512` streams) | 1.91 | 3.42 | 5.78 | 8.37 | **14.00 ± 0.18** (`17.73`) | `19.50 / 24.32 us` |

---

## 7. Candid Engineering Tradeoffs: When to Choose Another Library

No single erasure code dominates every point in the `(W, S, loss, latency, standard)` design space. Anchored strictly to the measured results above, here is a candid guide on **when Serval is the right tool — and when a competing library is objectively better**:

### Where Serval Excels

- **Medium-to-Wide Causal Sliding Windows (`W = 256..16,384`), Low Hot RSS & Large Contiguous Bursts (`E > 255`):** `CauchyCaterpillar` caps at `W ≤ 192` and `Siamese` caps at `E ≤ 255` (`W ≤ 16,000`). On `AVX-512+GFNI` at `S = 1,408 B`, Serval v1 beats Siamese on **encode, decode, AND emit `p99`** across shared tested windows `W = 1,024` (`5.65 / 6.14 GB/s`, `3.83 us`) and `W = 4,096` (`3.88 / 4.71 GB/s`, `10.10 us`), beats Siamese on `E = 32` bursts on **encode, stream decode goodput, AND median burst recovery latency** (`31 / 113 / 403 us` at `W = 128, 1,024, 4,096`, `1.75×–1.94×` faster recovery; Siamese keeps emit `p99` at `W = 128, E = 32`: `1.032` vs. `1.272 us` [`1.23×`] at `25%` repair and `1.280` vs. `4.274 us` [`3.34×`] at `10%` repair), survives `E = 256` (`331 us`), `E = 1,024` (`2.81 ms`), and full-window `W = 16,384, E = 16,384` blackouts (`89.58 ms`), holds steady-state decoder hot resident RSS at **`16.5%–42.2%`** of virtual reservation (`2.79 / 11.65 MiB` at `W = 1,024, 1,200 B` `GF16`), leads `64T` `W = 4,096` by **`3.74×–4.97×`** encode / **`2.07×–3.35×`** decode ([§4.2](#42-1--8--32--64-core-threadripper-scaling-avx-512gfni-vs-siamese)), and runs up to **`35.20×`** faster than Direct `O(W)` SIMD Cauchy at `W = 16,384, 64 KiB`.
- **Sub-Microsecond Causal Streaming (`R4` / `M2-DEC` / `T32` / Experimental `T64`):** Opt-in Serval v2 profiles ([§5](#5-serval-v2-sub-microsecond-causal-streaming-m2-dec-r4-t32--t64), measured directly on primitive RS `0x11D`) deliver **`380–691 ns`** `R4` sliding-window repair emit `p50` at `W = 128..1,024` (`25%` repair) and **`380–1,172 ns`** across `W = 128..4,096` (`10%–25%` repair; **`2.71×–11.19×` faster** on `AVX-512+GFNI` than fresh `AVX2` Siamese, **`2.41×`** faster on matched non-GFNI `AVX2` at `W = 1,024`, `1.60 us` at `W = 8,192`, `2.94 us` at `W = 16,384`), **`6.97 / 5.75 / 4.13 / 2.99 GB/s`** `M2-DEC` decode (`W = 128 / 1,024 / 4,096 / 8,192`; `6.67 GB/s` on `AVX2+GFNI` and `6.44 GB/s` on non-GFNI `AVX-512`), and **`120–160 ns`** emit / **`170–461 ns`** median per-repair decode processing (`dec_rep_p50_ns`) during `1–3` / `1–4` packet bursts on `AVX-512+GFNI` for `0..64 B` VoIP/telemetry tiny packets (`T32` / experimental exact-MDS `GF(2^64)` `T64`) in **`29.4–37.7 KiB`** total RAM.
- **Multi-Tier Live-Video UEP & High-Density SFU Relays (`STREAM_UEP`):** Protects unpadded, always-tiered variable-length media packets (`0..16,383 B`; pass `HIGH` for uniform protection) in `158–166 KiB` encoder and `383–401 KiB` decoder workspaces (`W = 128`), scaling `SR4` UEP encoding to **`12.38 GB/s` (`1T`) / `189.08 GB/s` (`16T`)** and true decode-to-re-encode SFU relaying to **`30.32 GB/s` (`16T` warm) / `15.27 GB/s` (`16T` cold 512-stream)** while cutting interactive closed-loop video freeze duration by up to **`37%`** vs equal-protection `R4` ([§6](#6-serval-v2-unequal-error-protection-stream_uep-for-live-video--sfu-relays)).
- **Zero-Dependency C++20 Single Library + `101`-Symbol Pure-Streaming C99 ABI:** Ships Serval v1 + Serval v2 streaming profiles, 8 ISA backends (`AVX-512+GFNI` through `SSSE3`, `ARM64 NEON`, and portable `Scalar`), zero third-party deps, `-fno-exceptions -fno-rtti -fno-lto`, zero hot-path heap allocations, compact wire framings (`2–9 B` source headers and `5–14 B` repair headers across `StreamShortFrame`, `StreamRelativeFrame`, `M2-Var`, and `M2-R`, plus `16 B` `CRC-16` `STREAM_UEP` repair headers), machine-checked Lean 4 theorems (`proofs/serval_v2_bounds/`), **`101`** C99 ABI exports (`16` common + `67` v1 streaming + `18` unified v2 streaming), and Python / Rust / Go bindings covering both v1 and v2 (`R4`/`R6`/`T32`/`STREAM_UEP`).

### When to Choose Another Library Instead

| Use Case | Better Choice | Why (Measured Evidence) |
|---|---|---|
| **Fixed-rate block / RAID storage (`K, R` known upfront)** | **`catid/cheetah`** (or `catid/leopard` / `libisal`) | Serval is a pure causal sliding-window **streaming** library. If you protect static files or RAID stripes with fixed `(K, R)`, use a dedicated fixed-rate Reed–Solomon block codec such as `catid/cheetah`. |
| **Rateless block fountain / file broadcast / RFC 6330 RaptorQ** | **`catid/wirehair`** (general fountain) or **`cberner/raptorq`** (RFC 6330) | Serval is strictly a streaming codec. Use `catid/wirehair` for general-purpose block fountain coding, or `cberner/raptorq` when strict IETF RFC 6330 RaptorQ compliance is required. |
| **Small-window (`W ≤ 192`) uniform-loss decode & tiny footprint** | **`catid/CauchyCaterpillar`** | At `W = 128, S = 1,408 B`, CauchyCaterpillar delivers **`9.09 GB/s`** 10%-repair uniform decode (vs. Serval v1 `7.98 GB/s`, `8.05` `ptr_only`) with a minimal footprint (`W ≤ 192`; Serval leads encode `8.12` vs. `5.29 GB/s` and emit `p99` `1.60` vs. `2.38 us`). |
| **Small-window (`W = 128`), `64 KiB W = 1,024`, or non-GFNI `W = 1,024` uniform decode/jitter, 64T `W = 1,024` compact decode ceiling, or smaller v1 virtual reservation** | **`catid/siamese`** | Siamese leads `W = 128` uniform decode (`9.57 / 6.04 GB/s` vs. Serval v1 `7.98 / 3.98 GB/s` and 25% emit `p99` `1.13` vs. `1.15 us`), `64 KiB, W = 1,024` uniform decode (`3.21` vs. `2.62 GB/s` @ 10%, `1.75` vs. `1.56 GB/s` @ 25%) and emit `p99` (`328.2` vs. `595.8 us` @ 10%, `297.7` vs. `487.2 us` @ 25%), non-GFNI `AVX2` v1 `W = 1,024` (`4.10 / 5.70` vs. Serval v1 `AVX2` `2.43 / 2.83 GB/s`), and 64T compact `W = 1,024` v1 decode (`132.87` vs. `86.11 GB/s`, `1.54×` canonical; `235.87` vs. `176.52 GB/s` paired [§4.2](#42-1--8--32--64-core-threadripper-scaling-avx-512gfni-vs-siamese) — though Serval leads 64T encode `162.93` vs. `127.83 GB/s` canonical / `220.98` vs. `135.09 GB/s` paired, `8T ccd_spread` encode & decode `44.84 / 45.53` vs. `30.14 / 40.98 GB/s`, `AVX-512+GFNI` 1T `S = 1,408 B` at shared tested `W = 1,024, 4,096` on encode, decode, AND emit `p99`, `64T` `W = 4,096` by `3.74×–4.97×` enc / `2.07×–3.35×` dec, and Serval v2 `R4` beats fresh `AVX2` Siamese emit by `2.71×–11.19×` on `AVX-512+GFNI` and `2.41×` on matched non-GFNI `AVX2` at `W = 1,024`), provided bursts never exceed `E = 255`. *(Note: demand-paged hot/cold layout holds Serval v1's steady-state hot resident RSS at `2.79 MiB` out of `11.65 MiB` virtual at `W = 1,024, 1,200 B` `GF16`, [§4.3](#43-wide-blackout-per-op-latency--hot-working-set-benchmarks).)* |
| **Pure open-loop 3-layer temporal video without ARQ backchannel** | **Time-paced mini-GOP Expanding-Window RS** | When ARQ/NACK feedback is completely absent on `TL3` hierarchical video (`OPEN_tau50`), spacing mini-GOP EW-RS parities across inter-frame gaps edges causal `STREAM_UEP` by `+0.75..+0.96 pp` `L0` (`47.62%` vs `46.87%`, and `+2.70..+3.51 pp` across held-out `18–45 ms` outages), whereas `STREAM_UEP` leads interactive `100 ms / 60 ms RTT` closed-loop video and `+9.74 pp` deep `IPPP` P-chains ([§6.1](#61-1080p60-3-layer-live-video-playout-under-strict-125-chronological-wire-cap)). |
| **IETF RFC 8681 sliding-window RLC reference schemes** | **`irtf-nwcrg/swif-codec`** (or a certified RFC 8681 stack) | RFC 8681 specifies PRNG-driven RLC coding equations over `GF(2^8)` / `GF(2)` (implemented as reference C coding routines in `irtf-nwcrg/swif-codec`; our benchmark measures coding operations rather than external wire-conformance certification). Serval's Cantor-tower Cauchy and rolling-periodic `R4`/`T32`/`T64`/`STREAM_UEP` equations use a different wire format. |

### Architecture & Implementation Notes

- **Primitive RS `0x11D` Base-Field Tower & Provenance:** The current repository uses the standard primitive Reed–Solomon **`0x11D`** ($`x^8 + x^4 + x^3 + x^2 + 1`$, generator `0x02`, Cantor-8 basis `{0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA}`, tower constants `alpha = 0x20`, `beta = 0x2000`, `gamma = 0x20000000`) across Serval v1 and Serval v2 (`R4`/`M2-DEC`/`STREAM_UEP`/`T32`/`T64`). Planar GFNI constant products use `VGF2P8AFFINEQB` directly over `0x11D` while dynamic GFNI products/inversions conjugate via the self-inverse Pascal involution `T = 0xFFAACC88F0A0C080`. ARM64 NEON uses deferred 2-step `0x1D` `PMULL.P8` reduction (cross-compiled and audited for `ARMv8.0-A`, `neoverse-v2` GB300, and `apple-m3`). Serval v2 streaming sweeps (§5–§6) were measured directly on `0x11D` (`70152fc` for §5, `483d87d95b01` for §6.1 video simulation, `dd8aced3c216` for §6.2 SFU/throughput), while archived v1 streaming CSVs (§2–§4) come from the pre-migration `0x11B` idle-host sweeps (`4718188`/`f357118`).
- **Compact v1 Streaming Wire Framing (Additive):** v1 repair headers shrink from 32 B to 8–14 B (`M2-Var`: 8 B GF16 / 9 B GF32 while `win_start < 2^32`), `StreamShortFrame` (2–9 B source, 6–8 B short GF16 repair for active span `≤ 256` and `win_start < 2^32`), and authenticated-transport-only `6/7 B` `M2-R` and `2 B / 5–7 B` `StreamRelativeFrame`. All goodput figures above count payload bytes only.
- **Repair Padding & Frozen-Window Period:** Choosing `S` as a multiple of 4 (or even, for v1 GF16) gives 0-byte repair padding. A frozen GF16 window yields up to `32,768` distinct repairs before repeating (`StreamParityField::GF32` allows `8,388,608`).
- **`101`-Export Pure-Streaming C99 ABI & Fuzzing / Sanitizer Verification:** [`include/serval/serval_c.h`](include/serval/serval_c.h) exposes **`101`** `SERVAL_C_API` functions (`16` common/ISA/thread-pool + `67` v1 streaming + `18` unified v2 streaming exports across `SERVAL_WIRE_V2_STREAM_R4`, `STREAM_T32`, `STREAM_UEP`, and experimental `STREAM_T64`); self-contained Python 3.9+, Rust 1.77+, and Go 1.22+ bindings under `bindings/{python,rust,go}/` wrap both v1 streaming and v2 `R4`/`R6`/`T32`/`STREAM_UEP`, while C99/C++20 callers invoke all `101` exports directly. `tests/audit_isa.py` statically audits the exact `101`-symbol `@@SERVAL_1.0` export manifest, baseline ISA purity, cross-compiled ARM64 NEON object instructions, and Hooks-OFF symbol isolation (while dynamic runtime tests execute separately via `ctest`, sanitizers, and `qemu-aarch64`). Four Clang-20 `libFuzzer` targets (`fuzz_headers`, `fuzz_stream`, `fuzz_v2_stream`, `fuzz_c_api`; see [fuzz/README.md](fuzz/README.md)) plus GCC/Clang Release, ASan+UBSan+LSan, and TSan suites verify memory safety and zero data races.

---

*All source CSVs (`results/*.csv` and `results/competitors/*.csv`), the [wide-blackout & per-operation latency artifacts](results/wave_d_r2_highlights.csv) ([JSON](results/wave_d_r2_highlights.json)) and [multi-core scaling & resident-memory artifacts](results/next_wave_highlights.csv) ([JSON](results/next_wave_highlights.json)), Serval v2 & fresh Siamese sweeps (`results/serval_v2_benchmarks.csv`, `results/competitors/siamese_progressive_fresh.csv`), the live-video UEP & SFU relay artifacts (`simulations/uep_eval/results/*.csv`), the isolated streaming competitor harness (`bench/competitors/`), and the publication chart generators (`bench/scripts/plot_benchmarks.py` and `bench/scripts/plot_uep_benchmarks.py`) are archived in this repository for full independent reproduction.*
