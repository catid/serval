# Serval Streaming Erasure-Coding Benchmark Report

Reproducible performance evaluation of **Serval** — unified sliding-window streaming forward error correction combining sub-microsecond rolling `R4` repair emission (`W = 128, 1,024`), deterministic `GF(2^32)` Cauchy overflow, incremental `M2-DEC` rectangular RREF decoding, built-in 3-tier priority media streaming, and automatic `67`-byte tiny-packet framing — across **all 6 x86-64 SIMD instruction sets plus portable C++ `Scalar`**, **1 to 16 physical Zen 5 cores (`16` warm streams to `512` cold concurrent streams)** on an AMD Ryzen Threadripper 9980X, and **3 open-source streaming FEC libraries** ([`catid/siamese`](https://github.com/catid/siamese), [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar), and [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec)).

Every measured throughput, latency, freeze, and workspace figure in this report and in [`README.md`](README.md) is derived from the committed CSV artifacts under [`results/`](results/) and [`simulations/uep_eval/results/`](simulations/uep_eval/results/) (supplemented by static struct/arena layout calculations where explicitly labeled).

### Headline Summary (`AMD Ryzen Threadripper 9980X`, `AVX-512+GFNI`)

| Workload | Measured Performance | Key Comparison & Workspace Footprint |
|:---|:---|:---|
| **Rolling `R4` Repair Emission (`S = 1,408 B` fixed, `1T`)** | **`361–371 ns` (`W = 128`) · `640–651 ns` (`W = 1,024`) · `1.06–1.08 us` (`W = 4,096`)** | **`4.99–6.83 GB/s`** offered throughput at `W = 1,024` (**`4.82x–5.43x` faster** `p50` than `Siamese`; **`12.13x` faster `p50` & `41.9x` tighter `p99` at `10%` cadence, `11.96x` `p50` at `25%` cadence** at `W = 4,096`); scales to `W = 16,384` (`2.80–2.94 us`) |
| **Incremental `M2-DEC` Decode (`S = 1,408 B`)** | **`8.30 GB/s` (`W = 128, 5%`) · `6.36 GB/s` (`W = 1,024, 5%`) `1T` · `45.52 GB/s` (`8T`, `10%`)** | **`4.99 GB/s`** (`W = 128`) and **`4.01 GB/s`** (`W = 1,024`) under `16`-packet reordering in **`1.42–2.73 MiB`** (`R = 16`, `reorder_packets = 32`; `1.46–2.77 MiB` at `R = 0`) caller workspace; **`2.18 GB/s` `1T` / `17.49 GB/s` `8T`** (`W = 128`) under `99%` independent source loss + catch-up repairs |
| **3-Tier Priority Media & `16`-Core SFU Relays (`W = 128`)** | **`12.65–13.52 GB/s` mean (`12.69–13.61` median) `1T` · `198.9 GB/s` mean / `199.4` median (`16T`, `16` warm streams)** | **`249.1 GB/s`** `16T` warm wire encode (`1.66 us` `p50`) & **`34.6 GB/s`** `16T` warm SFU relay (`16` streams); **`32.8 GB/s` encode & `17.5 GB/s` SFU relay** across **`512` cold concurrent streams** (`16T`) in **`159.0 + 401.2 KiB`** CSV-recorded per-stream workspace (`165.31 + 401.25 KiB` current LP64 `serval_plan()`) |
| **`1080p60` 3-Layer Live Video (`<= 1.25x` Wire Cap, `24` Held-Out `TL3_0B` Traces)** | **`8.55 s/min` ref-chain freeze / `9.91 s/min` display-tick freeze (`87.75%` playable `L0`, `100 ms` / `60 ms` RTT)** | Priority FEC + paid RTCP NACK (`HIGH`/`MED` resends) inside `1.25x` beats pure-FEC time-paced EW-RS (`9.34 / 10.14 s/min`; `9.73 / 10.72` with paid NACK), tuned EW-RS (`9.52 / 10.29 s/min`), pure-FEC equal protection (`13.52 / 14.14 s/min`), and historical `v1` equal protection + NACK (`12.67 / 13.41`) |
| **Tiny `67`-Byte Variable-Length Framing (`W = 64, 0..64 B`)** | **`110 ns` emit `p50` (`120–121 ns` `p99`) · `160–270 ns` per-repair ingest `p50` (`1T`)** | Recovers `1`–`3` packet bursts (`140 ns` emit / `190–291 ns` per-repair ingest `p50` on `AVX2+GFNI`) in **`30.56 KiB`** CSV-recorded caller workspace at `W = 64` (current LP64 `serval_plan()`: **`30.625 KiB`** at `W = 64`, **`42.125 KiB`** at `W = 128`) |

### Contents
1. [Test Environment, Fair-Benchmarking Methodology & Reproducibility](#1-test-environment-fair-benchmarking-methodology--reproducibility)
2. [Rolling Repair Emission & Sliding-Window Encode vs. Competitors](#2-rolling-repair-emission--sliding-window-encode-vs-competitors)
3. [Incremental `M2-DEC` Sliding-Window Decode, Reordering & Heavy Loss](#3-incremental-m2-dec-sliding-window-decode-reordering--heavy-loss)
4. [Automatic `67`-Byte Tiny-Packet Variable-Length Framing](#4-automatic-67-byte-tiny-packet-variable-length-framing)
5. [Built-In 3-Tier Priority Media Streaming & 1–16 Core SFU Relays](#5-built-in-3-tier-priority-media-streaming--116-core-sfu-relays)
6. [Candid Engineering Tradeoffs: When to Choose Another Library](#6-candid-engineering-tradeoffs-when-to-choose-another-library)

---

## 1. Test Environment, Fair-Benchmarking Methodology & Reproducibility

### 1.1 Host Hardware & Software Provenance
- **CPU Benchmark Host (`results/serval_v2_benchmarks.csv`, `r4_stage1_sfu_multistream.csv`, `r4_stage3_multi_isa_sr_ab.csv`):** Idle **AMD Ryzen Threadripper 9980X** (`64` physical Zen 5 cores / `128` hardware threads; `AVX-512F/BW/VL + GFNI + VPCLMULQDQ`), Ubuntu 24.04 (`Linux 6.8.0-151-generic x86_64`), `GCC 13.3.0` (`-O3 -DNDEBUG -fno-exceptions -fno-rtti -fno-lto`). All three datasets were measured on unified Serval commit `f57a6a784314` (embedded in the `git_sha` column of `r4_stage1_sfu_multistream.csv` and `r4_stage3_multi_isa_sr_ab.csv`; `results/serval_v2_benchmarks.csv` omits a `git_sha` column).
- **Historical Video Trace Simulation (`simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv`, `git_sha = 483d87d95b01`):** Deterministic, hardware-independent `1080p60` packet-schedule and playout simulations recorded on an AMD Ryzen Threadripper PRO 9985WX using real packet byte lengths and frame dependency graphs extracted from the committed `81`-trace `x264`/`x265`/`SVT-AV1` suite (`24` held-out `TL3_0B` traces = `8` held-out clips $`\times`$ `3` encoders in §5.1) with deterministic generated packet payloads (`16 B` historical priority header in `483d87d95b01`; current unified runtime uses `20 B`, `kUepWireHeaderBytes = 20`).

### 1.2 External Competitor Provenance & Architectural Ceilings

External competitor revisions recorded in [`results/competitors/environment.txt`](results/competitors/environment.txt), alongside the reported unified Serval revision `f57a6a784314`:

| Library | Commit | Active ISA on 9980X | Protocol Scope & Architectural Limits |
|:---|:---:|:---:|:---|
| **Serval (this library)** | `f57a6a784314` | `AVX-512+GFNI` .. `Scalar` (runtime dispatch) | Sliding-window `W = 1..16,384`, `max_packet_bytes = 1..65,536` (`0..S_max` payloads), configurable `max_active_erasures <= 16,384`, 3-tier `0..16,383 B` priority media (`W = 16..256`), automatic `67 B` tiny framing (`W <= 128, S_max <= 64 B`) |
| [`catid/siamese`](https://github.com/catid/siamese) | `e19e75d` | `AVX2` (`GF(2^8)` `PSHUFB`) | Sliding-window streaming up to `SIAMESE_MAX_PACKETS = 16,000`; maximum `255` recovery packets per burst (`GF(2^8)` row cap) |
| [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) | `14b506a` | `AVX2` (`GF(2^8)` Cauchy) | Short sliding-window streaming capped at `W <= 192` packets |
| [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec) | `5d86635` | Portable C (`Scalar`) | IETF RFC 8681 sliding-window RLC over `GF(2^8)` reference implementation |

### 1.3 Fair-Benchmarking Rules
1. **Payload Verification Accounting:** Every decode and SFU-relay cell initializes deterministic PRNG payloads and `memcmp`-verifies reconstructed bytes against ground truth (`verified == 1` across all `115` rows of `serval_v2_benchmarks.csv`; `verified_pkts > 0` on every `Decode` and `SFU_Relay` row of `r4_stage1_sfu_multistream.csv` and `r4_stage3_multi_isa_sr_ab.csv`, while pure `Encode` rows measure sender throughput with `verified_pkts == 0`; in `r4_stage2_full_shootout_summary.csv`, Serval arms verify recovered packets via `libserval_verified_pkts` while baseline EW-RS recovery is verified via `sim_verified_pkts`).
2. **Exact Throughput Denominators (`GB/s = 10^9 B/s`):**
   - `R4` (`serval_v2_benchmarks.csv`, `suite = r4`): `1,408 B / combined_ns` (fixed-size `1,408 B` packets).
   - `M2-DEC` (`suite = m2`): `total_timed_source_packets * 1,408 B / decoder_ns` across all timed source packets (`4W` sources per warm pass, `W + 128` sources per stream per cold pass; multithreaded runs sum the maximum worker decoder time per synchronized pass).
   - `serval_uep_sfu_bench` (`r4_stage1_sfu_multistream.csv`, `r4_stage3_multi_isa_sr_ab.csv`): Priority media workloads divide the `20,570 B` of original media per `24`-packet VBR cohort (**mean `857.08 B`**, max `1,200 B`) by elapsed seconds (`wire_GBps` is reported separately). The `General 1,204 B Slot` (`FullSlot1204`) baseline rows measure **`1,204 B` coded-slot throughput** (`fixed_size = 1`, including 4-byte length/padding).
3. **Warm (`1` Stream/Core) vs. Cold (`32` Streams/Core) Working Sets:** `L1_L2_warm` measures steady-state `1`-stream/core throughput (`16` streams at `16` cores); `Cold_SFU_32x` rotates `32` independent stream workspaces per physical thread (`512` concurrent streams at `16` cores) to measure L3/DRAM multi-room SFU capacity.
4. **Equal Chronological Wire Cap for Video (`<= 1.25x`):** In `1080p60` video evaluations, every codec arm operates under the identical cumulative chronological wire ceiling `1.25x`, charging every source framing byte, repair header byte, `16 B` reverse-path RTCP `NACK` and `PLI` control packets, and retransmission packet against the budget.

### 1.4 Reproducibility Commands

```bash
# A. Regenerate all four publication PNG charts directly from the committed CSV artifacts (0 warnings):
python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py
python3 -B -W error::UserWarning bench/scripts/plot_uep_benchmarks.py

# B. Build & re-run Serval R4, M2-DEC, T32, and Priority/SFU benchmarks on pinned cores:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSERVAL_BUILD_BENCHMARKS=ON -DSERVAL_BUILD_UEP_EVAL=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure

taskset -c 0 ./build/bench_serval --suite all --isa avx512_gfni
taskset -c 0 ./build/bench_serval --suite r4  --isa avx512_gfni --w 1024 --s 1408 --cadence 4
taskset -c 0 ./build/bench_serval --suite m2  --isa avx512_gfni --w 128  --s 1408 --loss 5 --reorder 0
taskset -c 0 ./build/bench_serval --suite t32 --isa avx512_gfni --w 64   --s 64   --burst 3

# 1..16-core multi-stream SFU scaling CSV & 1T and 8T multi-ISA priority sweep CSV:
./build/serval_uep_sfu_bench --out-csv build/r4_stage1_sfu_multistream.csv
./build/serval_uep_sfu_bench --multi-isa-sr-ab build/r4_stage3_multi_isa_sr_ab.csv

# Baseline 1080p60 video evaluation runner (writes simulations/uep_eval/results/m1_baselines_raw.csv,
# routing legacy baseline IDs via serval_uep_eval_runner.cpp's unified fallback; §5.1 summarizes
# the committed historical 483d87d95b01 artifact simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv):
python3 -B simulations/uep_eval/run_uep_eval.py --build-dir build --threads 16 --seeds 8

# C. Optional fresh external competitor runs (isolated under build-competitors/; note that fetch_deps.sh
# clones current upstream HEAD unless checked out to the revisions in results/competitors/environment.txt,
# and bench_siamese --progressive-only --progressive-out writes a standalone progressive Siamese CSV):
bash bench/competitors/scripts/fetch_deps.sh
bash bench/competitors/scripts/run_all.sh
./build-competitors/bench_siamese --progressive-only --progressive-out build-competitors/siamese_progressive_fresh.csv
```

---

## 2. Rolling Repair Emission & Sliding-Window Encode vs. Competitors

![Serval Causal Sliding-Window Streaming Multi-ISA Portability & External Competitors](docs/charts/mode2_isa_and_competitors.png)

### 2.1 Sliding-Window Repair Emission Latency & Offered Throughput vs. Fresh Siamese (`S = 1,408 B`, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`suite = r4`, `AVX-512+GFNI`, `fixed_size = 1`) vs. [`results/competitors/siamese_progressive_fresh.csv`](results/competitors/siamese_progressive_fresh.csv) (`AVX2`). `Combined (ns/pkt)` measures the amortized sender cost of `add_source` plus periodic `emit_repair` at the stated cadence (`Offered GB/s = 1,408 / combined_ns`).

| Window `W` | Cadence | Serval Combined (`ns/pkt`) | Serval Offered (`GB/s`) | Serval Emit `p50 / p99` (`ns`) | Siamese Emit `p50 / p99` (`ns`) | Speedup (`p50` / `p99`) | Enc Workspace |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` | `10%` (`1:10`) | `223.45` | **`6.30`** | **`361 / 401`** | `1,412 / 2,680` | **`3.91x` / `6.7x`** | `0.23 MiB` |
| `128` | `25%` (`1:4`) | `267.12` | **`5.27`** | **`371 / 411`** | `1,031 / 1,291` | **`2.78x` / `3.1x`** | `0.23 MiB` |
| `1,024` | `10%` (`1:10`) | `206.06` | **`6.83`** | **`651 / 831`** | `3,535 / 11,843` | **`5.43x` / `14.3x`** | `1.64 MiB` |
| `1,024` | `25%` (`1:4`) | `281.89` | **`4.99`** | **`640 / 711`** | `3,085 / 3,763` | **`4.82x` / `5.3x`** | `1.64 MiB` |
| `4,096` | `10%` (`1:10`) | `299.16` | **`4.71`** | **`1,082 / 1,172`** | `13,120 / 49,053` | **`12.13x` / `41.9x`** | `6.24 MiB` |
| `4,096` | `25%` (`1:4`) | `431.21` | **`3.27`** | **`1,061 / 1,142`** | `12,689 / 15,781` | **`11.96x` / `13.8x`** | `6.24 MiB` |
| `8,192` | `10%` (`1:10`) | `342.69` | **`4.11`** | **`1,493 / 2,153`** | — | — | `11.77 MiB` |
| `8,192` | `25%` (`1:4`) | `524.94` | **`2.68`** | **`1,462 / 1,582`** | — | — | `11.77 MiB` |
| `16,384` | `10%` (`1:10`) | `491.22` | **`2.87`** | **`2,944 / 4,026`** | Unsupported (`W <= 16,000`) | — | `22.84 MiB` |
| `16,384` | `25%` (`1:4`) | `866.04` | **`1.63`** | **`2,804 / 3,895`** | Unsupported (`W <= 16,000`) | — | `22.84 MiB` |

### 2.2 Rolling `R4` Portability Across All 7 CPU Backends (`W = 1,024`, `S = 1,408 B`, `25%` Cadence, 1 Core)

| CPU Backend | Combined (`ns/pkt`) | Offered Encode (`GB/s`) | Repair Emit `p50` (`ns`) | Repair Emit `p99` (`ns`) | vs. `AVX2` Siamese Emit `p50` (`3,085 ns`) |
|:---|---:|---:|---:|---:|---:|
| `AVX-512+GFNI` | `281.89` | **`4.99`** | **`640`** | `711` | **`4.82x` faster** |
| `AVX-512` | `363.37` | **`3.87`** | **`901`** | `1,012` | **`3.42x` faster** |
| `AVX2+GFNI` | `358.52` | **`3.93`** | **`831`** | `912` | **`3.71x` faster** |
| `AVX2` | `500.29` | **`2.81`** | **`1,222`** | `1,322` | **`2.52x` faster** |
| `AVX-128` | `1069.13` | **`1.32`** | **`2,584`** | `2,694` | **`1.19x` faster** |
| `SSSE3` | `1065.37` | **`1.32`** | **`2,574`** | `2,684` | **`1.20x` faster** |
| `Scalar` | `6545.59` | **`0.22`** | **`14,142`** | `27,081` | `4.58x` slower (portable C++) |

- **Matched-`AVX2` Advantage:** Comparing both libraries restricted to `AVX2` (without `AVX-512` or `GFNI`) at `W = 1,024` (`25%` cadence), Serval emits repairs in **`1,222 ns` `p50`** (`2.81 GB/s` offered throughput) vs. **`3,085 ns` `p50`** (`2.08 GB/s`) for `Siamese` (**`2.52x` faster** `p50`, **`2.85x` tighter `p99`**). Even `SSSE3` (`2,574 ns`) beats `AVX2` `Siamese` at `W = 1,024`.

### 2.3 Sliding-Window Encode & Decode vs. External Streaming Libraries (`S = 1,408 B`, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) and [`results/competitors/mode2_streaming.csv`](results/competitors/mode2_streaming.csv). *(Protocol note: `bench_serval` `M2-DEC` decode rows weave nominal `1:12` [`5%` loss] / `1:5` [`15%` loss] inline repairs plus an additional inline repair whenever four losses accumulate since the preceding emission and a trailing repair flush, whereas `mode2_streaming.csv` runs fixed `10%` [`5%` loss] and `25%` [`15%` loss] repair rates.)*

| Window `W` | Workload (`S = 1,408 B`, 1 Core) | Serval (`AVX-512+GFNI`) | Serval (`AVX2`) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (`RFC 8681`, `Scalar`) |
|---:|:---|---:|---:|---:|---:|---:|
| `128` | Encode (`25%` repair) | **`5.27 GB/s`** | — | `5.23 GB/s` | `2.32 GB/s` | `0.1808 GB/s` |
| `128` | Decode (`5%` uniform loss) | **`8.30 GB/s`** | `6.17 GB/s` | `9.57 GB/s` | `9.09 GB/s` | `0.0360 GB/s` |
| `128` | Decode (`15%` uniform loss) | **`5.85 GB/s`** | — | `6.04 GB/s` | `3.64 GB/s` | `0.0291 GB/s` |
| `1,024` | Encode (`25%` repair) | **`4.99 GB/s`** | `2.81 GB/s` | `2.08 GB/s` | Cap (`W <= 192`) | `0.0295 GB/s` |
| `1,024` | Decode (`5%` uniform loss) | **`6.36 GB/s`** | `3.97 GB/s` | `5.70 GB/s` | Cap (`W <= 192`) | `0.0088 GB/s` |
| `1,024` | Decode (`15%` uniform loss) | **`3.70 GB/s`** | — | `2.58 GB/s` | Cap (`W <= 192`) | `0.0057 GB/s` |
| `4,096` | Encode (`25%` repair) | **`3.27 GB/s`** | — | `0.61 GB/s` | Cap (`W <= 192`) | `0.0087 GB/s` |
| `4,096` | Decode (`5%` uniform loss) | **`4.53 GB/s`** | `3.04 GB/s` | `2.44 GB/s` | Cap (`W <= 192`) | `0.0020 GB/s` |
| `4,096` | Decode (`15%` uniform loss) | **`2.74 GB/s`** | — | `0.92 GB/s` | Cap (`W <= 192`) | `0.0012 GB/s` |

---

## 3. Incremental `M2-DEC` Sliding-Window Decode, Reordering & Heavy Loss

![Serval Low-Latency Causal Streaming: M2-DEC, R4 vs Fresh Siamese, and Tiny 67-Byte Variable-Length Framing](docs/charts/v2_streaming_m2_r4_tiny.png)

### 3.1 Decode Goodput Across Loss Rates & Out-of-Order Arrival (`AVX-512+GFNI`, `S = 1,408 B`, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`suite = m2`). `R = 0` delivers packets in sequence order (default `reorder_packets = 64`); `R = 16` permutes arrivals across a `16`-packet reorder window with configured `reorder_packets = 32`. Median in-order `add_source` runs in **`30 ns` `p50`** across all window sizes `W = 128..8,192`.

| Window `W` | Uniform Loss | In-Order (`R = 0`) Goodput | In-Order Source / Repair `p50` (`ns`) | Reordered (`R = 16`) Goodput | Reordered Source / Repair `p50` (`ns`) | Dec Caller Workspace (`R = 0` / `R = 16`) |
|---:|---:|---:|---:|---:|---:|---:|
| `128` | `5%` | **`8.30 GB/s`** | `30 / 1,282` | **`4.99 GB/s`** | `80 / 1,883` | `1.46 MiB / 1.42 MiB` |
| `128` | `10%` | **`7.11 GB/s`** | `30 / 912` | **`3.64 GB/s`** | `110 / 1,543` | `1.46 MiB / 1.42 MiB` |
| `128` | `15%` | **`5.85 GB/s`** | `30 / 812` | **`2.90 GB/s`** | `140 / 1,432` | `1.46 MiB / 1.42 MiB` |
| `128` | `25%` | **`4.16 GB/s`** | `30 / 721` | **`2.03 GB/s`** | `210 / 1,302` | `1.46 MiB / 1.42 MiB` |
| `1,024` | `5%` | **`6.36 GB/s`** | `30 / 1,873` | **`4.01 GB/s`** | `80 / 2,644` | `2.77 MiB / 2.73 MiB` |
| `1,024` | `10%` | **`4.59 GB/s`** | `30 / 1,632` | **`2.80 GB/s`** | `110 / 2,284` | `2.77 MiB / 2.73 MiB` |
| `1,024` | `15%` | **`3.70 GB/s`** | `30 / 1,352` | **`2.27 GB/s`** | `131 / 1,892` | `2.77 MiB / 2.73 MiB` |
| `1,024` | `25%` | **`2.85 GB/s`** | `30 / 1,031` | **`1.64 GB/s`** | `211 / 1,613` | `2.77 MiB / 2.73 MiB` |
| `4,096` | `5%` | **`4.53 GB/s`** | `30 / 2,875` | **`3.35 GB/s`** | `80 / 3,415` | `7.17 MiB / 7.13 MiB` |
| `4,096` | `10%` | **`3.50 GB/s`** | `30 / 2,143` | **`2.35 GB/s`** | `110 / 2,754` | `7.17 MiB / 7.13 MiB` |
| `4,096` | `15%` | **`2.74 GB/s`** | `30 / 1,883` | **`1.85 GB/s`** | `140 / 2,464` | `7.17 MiB / 7.13 MiB` |
| `4,096` | `25%` | **`2.04 GB/s`** | `30 / 1,542` | **`1.32 GB/s`** | `220 / 2,143` | `7.17 MiB / 7.13 MiB` |
| `8,192` | `5%` | **`3.32 GB/s`** | `30 / 3,395` | **`2.42 GB/s`** | `81 / 4,306` | `12.74 MiB / 12.69 MiB` |
| `8,192` | `10%` | **`2.32 GB/s`** | `30 / 2,574` | **`1.76 GB/s`** | `111 / 3,105` | `12.74 MiB / 12.69 MiB` |
| `8,192` | `15%` | **`1.92 GB/s`** | `30 / 2,153` | **`1.37 GB/s`** | `140 / 2,764` | `12.74 MiB / 12.69 MiB` |
| `8,192` | `25%` | **`1.34 GB/s`** | `30 / 1,743` | **`0.98 GB/s`** | `220 / 2,333` | `12.74 MiB / 12.69 MiB` |

### 3.2 `M2-DEC` Portability Across All 7 CPU Backends (`S = 1,408 B`, 1 Core)

| CPU Backend | `W = 128, L = 5%, R = 0` | `W = 1,024, L = 5%, R = 0` | `W = 4,096, L = 5%, R = 0` | `W = 1,024, L = 10%, R = 16` | `W = 4,096, L = 10%, R = 16` |
|:---|---:|---:|---:|---:|---:|
| `AVX-512+GFNI` | **`8.30 GB/s`** | **`6.36 GB/s`** | `4.53 GB/s` | `2.80 GB/s` | `2.35 GB/s` |
| `AVX-512` | **`8.07 GB/s`** | **`5.56 GB/s`** | `4.01 GB/s` | `2.50 GB/s` | `2.06 GB/s` |
| `AVX2+GFNI` | **`8.15 GB/s`** | **`5.65 GB/s`** | `3.92 GB/s` | `2.48 GB/s` | `1.97 GB/s` |
| `AVX2` | **`6.17 GB/s`** | **`3.97 GB/s`** | `3.04 GB/s` | `1.86 GB/s` | `1.52 GB/s` |
| `AVX-128` | **`3.26 GB/s`** | **`2.04 GB/s`** | `1.63 GB/s` | `1.05 GB/s` | `0.87 GB/s` |
| `SSSE3` | **`3.31 GB/s`** | **`2.04 GB/s`** | `1.60 GB/s` | `1.05 GB/s` | `0.88 GB/s` |
| `Scalar` | **`0.65 GB/s`** | **`0.34 GB/s`** | `0.28 GB/s` | `0.20 GB/s` | `0.17 GB/s` |

### 3.3 `99%` Independent Source Loss + Catch-Up Repairs, 32-Stream Cold Cache & 8-Core Scaling (`AVX-512+GFNI`, `S = 1,408 B`)

*Metric interpretation (`L99` `add_rep_p50_ns` vs. end-to-end goodput):* `add_rep_p50_ns` measures the median wall time of a **single** `add_repair` call, whereas `Goodput` (`total_timed_source_packets * 1,408 B / decoder_ns`) divides total original source payload bytes by cumulative decoder time across all ingested sources and repairs. Under `5%` loss, the benchmark emits baseline rolling repairs on a 12-source cadence (bursting 2 repairs whenever `lost_since_repair >= 4`, plus a final deficit flush), so each repair arrival typically patches newly arrived/recovered sources across ~12 sequence steps into the rolling cache (`1,282 ns` `p50` at `W = 128`) while typically ~`95%` of source packets (with the final 16 sources exempted from loss draws) traverse the `30 ns` systematic fastpath (`8.30 GB/s`). Under `99%` independent source loss (`L99`), almost all systematic packets are dropped before `add_source` and the harness emits loss-triggered repairs immediately whenever `lost_since_repair > 0` — adding one extra repair on qualifying `16`-source boundaries (`(seq + 1) % 16 == 0`) plus a trailing deficit flush at pass end. Because each dropped packet immediately triggers a repair (often leaving a single unresolved unknown with `active_pivots == 0` that resolves via `M2-DEC`'s direct single-erasure fastpath, with multi-row RREF handling overlapping/reordered deficits), individual `add_repair` calls typically advance the rolling window by one source position (aside from periodic cache bank rebuilds; `521 ns` `p50` at `W = 128`), while end-to-end goodput (`2.18 GB/s`) reflects ingesting and solving ~`1` repair frame per original source packet rather than `1` per `12` sources.

| Suite & Workload (`AVX-512+GFNI`, `S = 1,408 B`) | Window `W` | Threads | Cache Regime | Goodput | Source / Repair `p50` (`ns`) | Dec Caller Workspace |
|:---|---:|---:|:---|---:|---:|---:|
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `128` | `1T` | `L1_L2_warm` | **`2.18 GB/s`** | `30 / 521` | `0.88 MiB` |
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `1,024` | `1T` | `L1_L2_warm` | **`1.45 GB/s`** | `30 / 731` | `11.85 MiB` |
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `4,096` | `1T` | `L1_L2_warm` | **`0.84 GB/s`** | `30 / 1,342` | `148.19 MiB` |
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `8,192` | `1T` | `L1_L2_warm` | **`0.48 GB/s`** | `30 / 1,632` | `567.67 MiB` |
| `M2-DEC` `10%` Loss (`1T` Cold_SFU_32x) | `128` | `1T` | `Cold_SFU_32x` | **`5.57 GB/s`** | `40 / 1,062` | `1.46 MiB` |
| `M2-DEC` `99%` Independent Loss (`1T` Cold_SFU_32x) | `128` | `1T` | `Cold_SFU_32x` | **`1.61 GB/s`** | `30 / 741` | `0.88 MiB` |
| `M2-DEC` `10%` Loss (`1T` Cold_SFU_32x) | `1,024` | `1T` | `Cold_SFU_32x` | **`3.18 GB/s`** | `70 / 1,582` | `2.77 MiB` |
| `M2-DEC` `10%` Loss (`8T` L1_L2_warm) | `128` | `8T` | `L1_L2_warm` | **`45.52 GB/s`** | `40 / 931` | `1.46 MiB` |
| `M2-DEC` `99%` Independent Loss (`8T` L1_L2_warm) | `128` | `8T` | `L1_L2_warm` | **`17.49 GB/s`** | `40 / 491` | `0.88 MiB` |
| `M2-DEC` `10%` Loss (`8T` L1_L2_warm) | `1,024` | `8T` | `L1_L2_warm` | **`19.09 GB/s`** | `230 / 1,923` | `2.77 MiB` |
| `M2-DEC` `10%` Loss (`8T` Cold_SFU_32x) | `128` | `8T` | `Cold_SFU_32x` | **`13.57 GB/s`** | `190 / 3,174` | `1.46 MiB` |
| `M2-DEC` `99%` Independent Loss (`8T` Cold_SFU_32x) | `128` | `8T` | `Cold_SFU_32x` | **`4.89 GB/s`** | `110 / 1,383` | `0.88 MiB` |
| `M2-DEC` `10%` Loss (`8T` Cold_SFU_32x) | `1,024` | `8T` | `Cold_SFU_32x` | **`6.48 GB/s`** | `240 / 8,462` | `2.77 MiB` |

---

## 4. Automatic `67`-Byte Tiny-Packet Variable-Length Framing

In `SERVAL_MODE_TINY` (auto-selected under `SERVAL_MODE_AUTO` when `1 <= max_packet_bytes <= 64` and `1 <= window_packets <= 128`), Serval routes automatically to self-describing `67`-byte shifted-Cauchy framing (`2 B` header + `64 B` `GF(2^32)` body + `1 B` `0x11D` `GF(2^8)` length-flag marker, restoring exact `0..64 B` unpadded lengths) with continuous per-endpoint label renewal.

### 4.1 6-Backend Tiny-Packet Emit & Per-Repair Burst-Ingestion Latency (`W = 64`, `0..64 B` Variable Payloads, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`suite = t32`, `dec_rep_p50_ns` = median per-repair `add_repair` ingestion latency across `1`-, `2`-, and `3`-packet loss bursts; the table column reports the `30.56 KiB` = `5,568 + 25,728 B` workspace recorded in the `f57a6a784314` CSV, whereas current LP64 `serval_plan()` sizing with the `256 B` decoder wrapper is `30.625 KiB` = `5,568 + 25,792 B` at `W = 64`).

| CPU Backend | `1`-Pkt Burst Emit `p50 / p99` · Per-Repair Ingest `p50` (`ns`) | `2`-Pkt Burst Emit `p50 / p99` · Per-Repair Ingest `p50` (`ns`) | `3`-Pkt Burst Emit `p50 / p99` · Per-Repair Ingest `p50` (`ns`) | Enc + Dec Caller Workspace (`W = 64`) |
|:---|---:|---:|---:|---:|
| `AVX-512+GFNI` | **`110`** / `120` · **`160`** | **`110`** / `121` · **`230`** | **`110`** / `121` · **`270`** | `30.56 KiB` (`5.44 KiB` + `25.125 KiB`) |
| `AVX-512` | **`250`** / `261` · **`301`** | **`231`** / `261` · **`381`** | **`240`** / `261` · **`420`** | `30.56 KiB` (`5.44 KiB` + `25.125 KiB`) |
| `AVX2+GFNI` | **`140`** / `151` · **`190`** | **`140`** / `160` · **`260`** | **`140`** / `160` · **`291`** | `30.56 KiB` (`5.44 KiB` + `25.125 KiB`) |
| `AVX2` | **`280`** / `291` · **`360`** | **`280`** / `300` · **`430`** | **`281`** / `310` · **`460`** | `30.56 KiB` (`5.44 KiB` + `25.125 KiB`) |
| `SSSE3` | **`320`** / `331` · **`371`** | **`310`** / `340` · **`441`** | **`311`** / `331` · **`471`** | `30.56 KiB` (`5.44 KiB` + `25.125 KiB`) |
| `Scalar` | **`1262`** / `1352` · **`1322`** | **`1252`** / `1292` · **`1392`** | **`1262`** / `1302` · **`1422`** | `30.56 KiB` (`5.44 KiB` + `25.125 KiB`) |

- **Multi-Stream Cold, `8`-Core Stability & `W = 128` Workspace (`AVX-512+GFNI`, `3`-Packet Bursts):** Under `Cold_SFU_32x` (`32` concurrent streams/core), `1T` latency holds at **`110 ns` emit `p50` (`130 ns` `p99`)** and **`260 ns` per-repair ingest `p50`**; across `8` concurrent cores (`256` streams), `Cold_SFU_32x` measures **`120 ns` emit `p50` (`140 ns` `p99`)** and **`281 ns` per-repair ingest `p50`**. Current LP64 `serval_plan()` caller workspace (default capacities `U = 32, V = 64, J = 16, Q = 16`) is **`30.625 KiB` (`5,568 B` + `25,792 B` = `31,360 B`)** at `W = 64` and layout-calculated **`42.125 KiB` (`10,688 B` + `32,448 B` = `43,136 B`)** at `W = 128`.

---

## 5. Built-In 3-Tier Priority Media Streaming & 1–16 Core SFU Relays

![Serval Priority UEP — 1080p60 3-Layer Live Video Protection Under Strict 1.25x Chronological Wire Cap](docs/charts/serval_uep_video_protection.png)

![Serval Priority UEP & SFU Streaming Throughput — Multi-ISA 1-Core Portability & 1–16 Core Scaling](docs/charts/serval_uep_throughput.png)

### 5.1 `1080p60` 3-Layer Live Video Playout Under Strict `1.25x` Chronological Wire Cap

Source: [`simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv`](simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv) (`git_sha = 483d87d95b01`, `gop_mode = TL3_0B`: `24` held-out real `1080p60` H.264/HEVC/AV1 traces [`8` held-out clips $`\times`$ `3` encoders from the `81`-trace suite] across bursty Gilbert–Elliott + outage channels; `144` open-loop cells $`\times`$ `8` seeds = `1,152` runs/arm and `96` closed-loop cells $`\times`$ `8` seeds = `768` runs/arm; `0` chronological wire-cap overshoots, `0` decoder errors). Each cell reports **`Playable L0%` / `Ref-Chain Freeze` (`freeze_ms_per_min`) / `Display-Tick Freeze` (`dag_freeze_ms_per_min`)**:
- *Feedback disclosure:* In closed-loop regimes where `RTT <= deadline` (`50 ms / 20 ms RTT` and `100 ms / 60 ms RTT`), the Serval Priority arms (`E11_R4_GF8_M1_Schur_Champion` and `E11_R4_Unified_Champion` [`Priority GF(2^32) Cauchy`]) spend part of their `1.25x` wire budget on paid `16 B` RTCP NACKs and `SERVAL_HIGH`/`SERVAL_MED`-eligible retransmissions, whereas the three baseline columns below (`B3_Serval_v2_R4` via `run_trial_serval_v2_r4`, `B4_EW_RS_Tuned`, `B4_EW_RS_Paced_Tau`) use pure FEC (`0` NACKs). In the same `483d87d95b01` CSV at `100 ms / 60 ms RTT`, `EW-RS + NACK` (`B4_EW_RS_NACK`) achieves `87.29% / 9.73 / 10.72 s/min`, and a separate historical `v1` equal-protection + NACK implementation (`B5_NACK_FEC_Hybrid` via `run_trial_serval_v1`) achieves `81.39% / 12.67 / 13.41 s/min`.

| Playout Regime (`1080p60` `TL3_0B`, `<= 1.25x` Wire Cap) | Serval Equal Prot. (`L0%` / Ref / Disp) | Tuned EW-RS (`L0%` / Ref / Disp) | Time-Paced EW-RS (`L0%` / Ref / Disp) | Serval Priority `GF(2^8)` Schur (`L0%` / Ref / Disp) | Serval Priority `GF(2^32)` Cauchy (`L0%` / Ref / Disp) |
|:---|---:|---:|---:|---:|---:|
| Open-Loop (`50 ms` deadline, no backchannel) | `31.07%` / `42.02` / `42.39 s/min` | `44.08%` / `34.43` / `34.91 s/min` | `47.62%` / `32.42` / `33.08 s/min` | **`46.87%` / `32.81` / `33.58 s/min`** | **`46.66%` / `32.94` / `33.70 s/min`** |
| Closed-Loop (`33.3 ms` deadline, `60 ms` RTT) | `85.14%` / `10.82` / `11.78 s/min` | `89.88%` / `7.61` / `9.01 s/min` | `89.75%` / `7.97` / `8.97 s/min` | **`89.93%` / `7.71` / `8.87 s/min`** | **`89.93%` / `7.72` / `8.88 s/min`** |
| Closed-Loop (`50 ms` deadline, `20 ms` RTT) | `85.66%` / `10.15` / `11.05 s/min` | `89.86%` / `7.62` / `8.44 s/min` | `90.77%` / `7.13` / `8.19 s/min` | **`90.68%` / `7.10` / `8.69 s/min`** | **`90.72%` / `7.09` / `8.67 s/min`** |
| Closed-Loop (`50 ms` deadline, `60 ms` RTT) | `78.10%` / `14.54` / `15.34 s/min` | `84.70%` / `10.64` / `11.41 s/min` | `86.09%` / `9.86` / `10.87 s/min` | **`85.91%` / `9.85` / `11.02 s/min`** | **`85.95%` / `9.86` / `11.04 s/min`** |
| Closed-Loop (`50 ms` deadline, `120 ms` RTT) | `77.44%` / `14.92` / `15.71 s/min` | `84.19%` / `10.95` / `11.71 s/min` | `85.60%` / `10.15` / `11.15 s/min` | **`85.52%` / `10.09` / `11.24 s/min`** | **`85.55%` / `10.09` / `11.26 s/min`** |
| Closed-Loop (`100 ms` deadline, `60 ms` RTT) | `79.53%` / `13.52` / `14.14 s/min` | `86.61%` / `9.52` / `10.29 s/min` | `87.04%` / `9.34` / `10.14 s/min` | **`87.75%` / `8.55` / `9.91 s/min`** | **`87.59%` / `8.65` / `10.01 s/min`** |

### 5.2 1-Core Multi-ISA Priority Media & SFU Relay Median Throughput (`W = 128`, `1,200 B` Max Payload)

Source: [`simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv`](simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv) (`offered_media_GBps` **medians** across `24` source + `4` repair packet cohorts with `3` dropped packets/cohort, `857.08 B` mean original media payload; `AVX-512+GFNI` warm `1T` Priority `GF(2^8)` encode mean is `13.52 GB/s`; `General 1,204 B Slot` measures `1,204 B` coded-slot throughput; `Cold_SFU_32x` rotates `32` concurrent stream pairs on `1` physical core).

| CPU Backend (`W = 128`, `1T` Median `GB/s`) | Priority `GF(2^8)` Encode (Warm / Cold) | Priority `GF(2^16)` Encode (Warm / Cold) | Priority `GF(2^8)` Decode (Warm / Cold) | Priority `GF(2^8)` SFU Relay (Warm / Cold) | General `1,204 B` Slot Encode / Decode (Warm) |
|:---|---:|---:|---:|---:|---:|
| `AVX-512+GFNI` | **`13.61`** / `5.79` | `12.04` / `4.36` | **`3.14`** / `3.08` | **`2.39`** / `2.03` | `4.44` / `5.65` |
| `AVX-512` | **`10.55`** / `5.13` | `9.49` / `4.06` | **`3.05`** / `3.01` | **`2.22`** / `1.92` | `4.45` / `4.71` |
| `AVX2+GFNI` | **`11.54`** / `5.38` | `9.61` / `3.94` | **`3.08`** / `3.02` | **`2.28`** / `1.95` | `4.20` / `4.06` |
| `AVX2` | **`8.07`** / `4.65` | `6.51` / `3.41` | **`2.89`** / `2.92` | **`2.03`** / `1.76` | `2.42` / `2.24` |
| `SSSE3` | **`5.18`** / `3.53` | `3.45` / `2.39` | **`2.52`** / `2.52` | **`1.64`** / `1.48` | `1.69` / `1.75` |
| `Scalar` | **`1.91`** / `1.58` | `0.72` / `0.65` | **`1.73`** / `1.63` | **`0.88`** / `0.80` | `0.35` / `0.41` |

### 5.3 1 to 16 Physical Core Multi-Stream & SFU Media-Router Scaling (`AVX-512+GFNI`, `W = 128`)

Source: [`simulations/uep_eval/results/r4_stage1_sfu_multistream.csv`](simulations/uep_eval/results/r4_stage1_sfu_multistream.csv) (`1T..8T` columns report **`mean_offered_GBps`** [`1T` warm Priority `GF(2^8)` median is `12.69 GB/s`]; `16T` reports both mean and median). Configured with `reorder_packets = 16`, `max_active_erasures = 32` (`64` on General `R4`), and `pending_repairs = 0` (`GF(2^8)` Priority), `64` (`GF(2^16)` Priority), or `16` (General `R4`), recorded Priority `GF(2^8)` per-stream caller workspaces in the `f57a6a784314` CSV occupy **`159.0 KiB` (`162,816 B`) encoder** and **`401.2 KiB` (`410,816 B`) decoder** (`165.8 KiB` + `401.2 KiB` for `GF(2^16)`; current LP64 `serval_plan()` sizing for the same `GF(2^8)` `U = 32, J = 16, Q = 0` configuration is `165.31 KiB` / `169,280 B` encoder and `401.25 KiB` / `410,880 B` decoder). At `16` cores in `Cold_SFU_32x`, `512` independent streams run concurrently (`280.1 MiB` across `512` encoder/decoder pairs; `359.6 MiB` including the `512` SFU egress encoder arenas).

| Workload (`AVX-512+GFNI`, `W = 128`) | Cache Regime (`Streams/Core`) | `1T` Mean (`GB/s`) | `2T` Mean (`GB/s`) | `4T` Mean (`GB/s`) | `8T` Mean (`GB/s`) | `16T` Mean / Median (`GB/s`) | `16T` `p50 / p99` (`us`) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Priority `GF(2^8)` Norm-Cauchy Encode | Warm (`1`, `16` @ `16T`) | `12.65` | `25.14` | `49.19` | `97.95` | **`198.9`** / `199.4` | `1.66 / 1.81` |
| Priority `GF(2^16)` Cauchy Encode | Warm (`1`, `16` @ `16T`) | `11.23` | `21.81` | `43.81` | `86.94` | **`177.4`** / `179.5` | `1.81 / 1.94` |
| Priority `GF(2^8)` Norm-Cauchy Encode | Cold (`32`, `512` @ `16T`) | `10.69` | `12.87` | `18.35` | `22.25` | **`32.8`** / `33.7` | `3.36 / 5.24` |
| General Rolling `R4` Encode (`1,204 B` Coded Slot) | Warm (`1`, `16` @ `16T`) | `4.13` | `8.25` | `16.30` | `30.88` | **`64.4`** / `65.7` | `6.66 / 9.98` |
| Priority `GF(2^8)` H-First Schur Decode | Warm (`1`, `16` @ `16T`) | `2.98` | — | — | — | **`47.6`** / `48.5` | `7.31 / 8.26` |
| Priority `GF(2^8)` H-First Schur Decode | Cold (`32`, `512` @ `16T`) | `3.90` | — | — | — | **`37.5`** / `36.8` | `10.10 / 12.06` |
| Priority `GF(2^8)` `Decode -> Re-Encode` SFU Relay | Warm (`1`, `16` @ `16T`) | `2.33` | `4.69` | `9.27` | `17.69` | **`34.6`** / `34.9` | `8.92 / 10.31` |
| Priority `GF(2^8)` `Decode -> Re-Encode` SFU Relay | Cold (`32`, `512` @ `16T`) | `2.32` | `3.85` | `6.70` | `10.50` | **`17.5`** / `17.4` | `17.90 / 22.37` |

---

## 6. Candid Engineering Tradeoffs: When to Choose Another Library

### Where Serval Excels
- **Low-latency sliding-window repair emission (`W = 128..16,384`):** Sub-microsecond at `W = 128` (`361–371 ns`) and `W = 1,024` (`640–651 ns`), `1.06–1.08 us` at `W = 4,096`, and `2.80–2.94 us` at `W = 16,384` on fixed `1,408 B` payloads — outpacing `Siamese` across `W = 128..4,096` by **`2.78x–12.13x`** on `p50` emission latency and up to **`41.9x`** on `p99` tail jitter.
- **Wide windows & heavy loss (`W > 192`, bursts `> 255`):** On `AVX-512+GFNI`, leads all measured external competitor comparisons at `W = 1,024` and `W = 4,096`, supports `W = 16,384` past `CauchyCaterpillar`'s `192`-packet window limit and `Siamese`'s `16,000`-packet window / `255`-packet burst ceilings, sustains `2.18 GB/s` (`1T`) and `17.49 GB/s` (`8T`) at `W = 128` under `99%` independent source loss with catch-up repairs, and supports configurable `max_active_erasures <= 16,384` via sticky `SERVAL_TAIL` Cauchy overflow.
- **Interactive `100 ms`-deadline live video & high-density SFU media relays:** Unpadded `0..16,383 B` 3-tier priority protection + paid RTCP NACK cuts `1080p60` `100 ms / 60 ms RTT` freeze time to **`8.55 s/min` ref-chain / `9.91 s/min` display-tick** (`87.75%` playable `L0`) vs. `9.34 / 10.14 s/min` (time-paced EW-RS; `9.73 / 10.72` with paid NACK) and `13.52 / 14.14 s/min` (equal protection), while scaling to **`198.9 GB/s` mean (`199.4` median)** encode and **`34.6 GB/s`** SFU relay across `16` warm streams on `16` cores (`32.8` / `17.5 GB/s` across `512` cold concurrent streams).
- **Ultra-low-RAM `0..64 B` VoIP, gaming & telemetry:** Automatic `67`-byte framing delivers `110 ns` emit and `160–270 ns` per-repair burst ingest at `W = 64` inside **`30.625 KiB`** current LP64 caller workspace (`30.56 KiB` recorded in the `f57a6a784314` benchmark CSV; layout-calculated **`42.125 KiB`** at `W = 128`).

### When to Choose Another Library Instead
- **Fixed-rate `(K, R)` block Reed–Solomon & silent-corruption healing ([`catid/cheetah`](https://github.com/catid/cheetah)):** When data already arrives in fixed blocks or storage stripes (or requires bounded-distance unknown-corruption location and healing), use `Cheetah`.
- **Rateless block fountain delivery ([`catid/wirehair`](https://github.com/catid/wirehair)):** When delivering a finite file, keyframe object, or firmware blob of `K` packets over an unknown-loss link rather than a continuous sliding window, use `Wirehair`.
- **Short-window (`W = 128`) in-order uniform-loss decode (`Siamese` / `CauchyCaterpillar`):** On short `128`-packet windows where bursts never exceed `255` packets (`Siamese`) or `W <= 192` (`CauchyCaterpillar`), `Siamese` (`9.57 GB/s` at `5%` loss; `6.04 GB/s` at `15%` loss) and `CauchyCaterpillar` (`9.09 GB/s` at `5%` loss) achieve higher `1T` in-order uniform-loss decode goodput than `M2-DEC` (`8.30 GB/s` at `5%` loss; `5.85 GB/s` at `15%` loss), and under matched `AVX2` (without `AVX-512`/`GFNI`) at `W = 1,024, 5%` loss `Siamese` decodes at `5.70 GB/s` vs. `3.97 GB/s` for `AVX2` `M2-DEC` (`AVX2` Serval leads `W = 1,024` encode `2.81` vs. `2.08 GB/s` and `W = 4,096, 5%` decode `3.04` vs. `2.44 GB/s`). On `AVX-512+GFNI`, Serval emits repairs `2.78x–3.91x` faster than `Siamese` at `W = 128` (`~7.35x–7.40x` faster than `CauchyCaterpillar` in `competitor_progressive_m2.csv`), leads all measured external comparisons at `W = 1,024` and `W = 4,096`, and scales to `W = 16,384`.
- **Tight-deadline or pure open-loop `50 ms` video (`Tuned / Time-Paced EW-RS`):** Under pure open-loop `50 ms` playout, Time-Paced EW-RS leads (`47.62%` playable `L0`, `32.42 / 33.08 s/min` ref/display freeze vs. `46.87%`, `32.81 / 33.58 s/min`). At `33.3 ms / 60 ms RTT` (where `RTT > deadline` precludes NACK round trips), Tuned EW-RS achieves the lowest reference-chain freeze (`7.61` vs. `7.71 s/min`, while Serval edges playable `L0%` `89.93%` vs. `89.88%` and display-tick freeze `8.87` vs. `8.97–9.01 s/min`). At `50 ms / 20 ms` and `50 ms / 120 ms` RTT, Serval achieves slightly lower reference-chain freeze (`7.09–7.10` vs. `7.13 s/min` and `10.09` vs. `10.15 s/min`), while Time-Paced EW-RS achieves slightly higher playable `L0%` (`90.77%` vs. `90.68–90.72%` and `85.60%` vs. `85.52–85.55%`) and lower display-tick freeze (`8.19` vs. `8.67–8.69 s/min` and `11.15` vs. `11.24–11.26 s/min`); Serval leads across all three metrics at `100 ms / 60 ms RTT` (`87.75%`, `8.55 / 9.91 s/min`).
- **Mandatory IETF RFC 8681 wire interoperability ([`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec)):** When standards-mandated RFC 8681 packet headers are required, use [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec).
