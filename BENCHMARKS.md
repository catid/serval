# Serval Streaming Erasure-Coding Benchmark Report

Reproducible performance evaluation of **Serval** — unified sliding-window streaming forward error correction combining sub-microsecond rolling `R4` repair emission (`W = 128, 1,024`), deterministic `GF(2^32)` Cauchy overflow, incremental `M2-DEC` rectangular RREF decoding, built-in 3-tier priority media streaming, and automatic `67`-byte tiny-packet framing — across **all 6 x86-64 SIMD instruction sets plus portable C++ `Scalar`**, **1 to 16 physical Zen 5 cores (`16` warm streams to `512` cold concurrent streams)** on an AMD Ryzen Threadripper 9980X, and **3 open-source streaming FEC libraries** ([`catid/siamese`](https://github.com/catid/siamese), [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar), and [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec)).

Every measured throughput, latency, freeze, and workspace figure in this report and in [`README.md`](README.md) is derived directly from the committed CSV artifacts under [`results/`](results/) and [`simulations/uep_eval/results/`](simulations/uep_eval/results/).

### Headline Summary (`AMD Ryzen Threadripper 9980X`, `AVX-512+GFNI`)

| Workload | Stream Goodput & Latency | Actual Output Throughput, Comparisons & Workspace |
|:---|:---|:---|
| **Rolling `R4` Repair Emission (`S = 1,408 B` fixed, `1T`)** | **`351–360 ns` (`W = 128`) · `631–651 ns` (`W = 1,024`) · `1.05–1.08 us` (`W = 4,096`)** · **`4.99–6.87 GB/s`** offered stream (`W = 1,024`; **`37.12 GB/s`** at `8T` `25%`) | **`3.91–4.01 GB/s`** (`W = 128`) · **`2.16–2.23 GB/s`** (`W = 1,024`) standalone repair output (`1,408 B / emit_p50`; **`0.69–1.25 GB/s`** amortized at `1T`, **`9.28 GB/s`** at `8T` `25%`); **`4.89x–5.43x` faster** `p50` than `Siamese` at `W = 1,024` (**`12.06x–12.13x`** at `W = 4,096`); scales to `W = 16,384` (`3.00–3.06 us`, `0.46–0.47 GB/s` standalone emit) |
| **Incremental `M2-DEC` Decode (`S = 1,408 B`)** | **`10.10 GB/s`** (`W = 128, 5%`) · **`6.56 GB/s`** (`W = 1,024, 5%`) `1T` · **`48.63 GB/s`** (`8T`, `W = 128, 10%`) **stream goodput** | **`0.49 GB/s`** (`1T`, `W = 128, 5%`), **`0.73 GB/s`** (`1T`, `10%`), **`0.33 GB/s`** (`1T`, `W = 1,024, 5%`), and **`4.69 GB/s`** (`8T`, `W = 128, 10%`) **rebuilt lost-byte output**; under `99%` loss **`2.19 GB/s` `1T` (`2.28` stream) / `18.73 GB/s` `8T` (`19.53` stream)** rebuilt output (`1.19–2.78 MiB` caller workspace across `W = 128..1,024` at `5%–25%` loss) |
| **3-Tier Priority Media & `16`-Core SFU Relays (`W = 128`)** | **`13.00–13.91 GB/s`** mean (`13.08–14.02` median) `1T` · **`203.4` / `209.3 GB/s`** (`GF(2^16)`) & **`198.7` / `204.1 GB/s`** (`GF(2^8)`) `16T` warm **stream encode** | **`261.4 GB/s`** `16T` warm encode wire output (`1.52 us` `p50`), **`8.40 GB/s`** `16T` decode rebuilt lost-byte output (`55.5 GB/s` stream), & **`6.23 GB/s` rebuilt lost-byte output + `51.4 GB/s` relayed wire** (`39.4` mean / `41.1 GB/s` median stream) on `16T` warm SFU relay (**`2.71 GB/s` rebuilt + `22.3 GB/s` wire** across `512` cold streams in `165.50 + 401.19 KiB`/stream) |
| **`1080p60` 3-Layer Live Video (`<= 1.25x` Wire Cap, `24` Held-Out `TL3_0B` Traces)** | **`8.55 s/min` ref-chain freeze / `9.91 s/min` display-tick freeze (`87.75%` playable `L0`, `100 ms` / `60 ms` RTT)** | Priority FEC + paid RTCP NACK (`HIGH`/`MED` resends) inside `1.25x` beats pure-FEC time-paced EW-RS (`9.34 / 10.14 s/min`; `9.73 / 10.72` with paid NACK), tuned EW-RS (`9.52 / 10.29 s/min`), pure-FEC equal protection (`13.52 / 14.14 s/min`), and equal protection + paid NACK (`12.67 / 13.41 s/min`) |
| **Tiny `67`-Byte Variable-Length Framing (`W = 64, 0..64 B`)** | **`100–110 ns` emit `p50` (`111–121 ns` `p99`) · `160–221 ns` per-repair ingest `p50` (`1T`)** | Recovers `1`–`3` packet bursts (`130 ns` emit / `200–251 ns` per-repair ingest `p50` on `AVX2+GFNI`) in **`29.56 KiB`** (`4,544 + 25,728 B`) `serval_plan()` caller workspace at `W = 64` (**`40.06 KiB`** at `W = 128`) |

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
- **CPU Benchmark Host (`results/serval_v2_benchmarks.csv`, `results/serval_symmetric_loss.csv`, `r4_stage1_sfu_multistream.csv`, `r4_stage3_multi_isa_sr_ab.csv`):** Idle **AMD Ryzen Threadripper 9980X** (`64` physical Zen 5 cores / `128` hardware threads; `AVX-512F/BW/VL + GFNI + VPCLMULQDQ`), Ubuntu 24.04 (`Linux 6.8.0-151-generic x86_64`), `GCC 13.3.0` (`-O3 -DNDEBUG -fno-exceptions -fno-rtti -fno-lto`). All core streaming, symmetric-loss, SFU, and multi-ISA datasets were captured on this idle `9980X` host pinned to physical cores (`CPU 2` for `1T`, `CPUs 0–7` for `8T`, `CPUs 0–15` for `16T`).
- **`1080p60` Video Trace Playout Simulation (`simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv`):** Deterministic, hardware-independent `1080p60` packet-schedule and playout simulations recorded on an AMD Ryzen Threadripper PRO 9985WX using real packet byte lengths and frame dependency graphs extracted from the committed `81`-trace `x264`/`x265`/`SVT-AV1` suite (`24` held-out `TL3_0B` traces = `8` held-out clips $`\times`$ `3` encoders in §5.1) with deterministic generated packet payloads (`16 B` priority header in the recorded shootout CSV; unified `Serval 3.0.0` uses `20 B`, `kUepWireHeaderBytes = 20`).

### 1.2 External Competitor Provenance & Architectural Ceilings

External competitor revisions recorded in [`results/competitors/environment.txt`](results/competitors/environment.txt):

| Library | Commit / Version | Active ISA on 9980X | Protocol Scope & Architectural Limits |
|:---|:---:|:---:|:---|
| **Serval (this library)** | `3.0.0` | `AVX-512+GFNI` .. `Scalar` (runtime dispatch) | Sliding-window `W = 1..16,384`, `max_packet_bytes = 1..65,536` (`0..S_max` payloads), configurable `max_active_erasures <= 16,384`, 3-tier `0..16,383 B` priority media (`W = 16..256`), automatic `67 B` tiny framing (`W <= 128, S_max <= 64 B`) |
| [`catid/siamese`](https://github.com/catid/siamese) | `e19e75d` | `AVX2` (`GF(2^8)` `PSHUFB`) | Sliding-window streaming up to `SIAMESE_MAX_PACKETS = 16,000`; maximum `255` recovery packets per burst (`GF(2^8)` row cap) |
| [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) | `14b506a` | `AVX2` (`GF(2^8)` Cauchy) | Short sliding-window streaming capped at `W <= 192` packets |
| [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec) | `5d86635` | Portable C (`Scalar`) | IETF RFC 8681 sliding-window RLC over `GF(2^8)` reference implementation |

### 1.3 Fair-Benchmarking Rules
1. **Payload Verification Accounting:** Every decode and SFU-relay cell initializes deterministic PRNG payloads and `memcmp`-verifies reconstructed bytes against ground truth (`verified == 1` across all `115` rows of `serval_v2_benchmarks.csv` and all `8` rows of `serval_symmetric_loss.csv`; `verified_pkts > 0` on every `Decode` and `SFU_Relay` row of `r4_stage1_sfu_multistream.csv` and `r4_stage3_multi_isa_sr_ab.csv`, while pure `Encode` rows measure sender throughput with `verified_pkts == 0`; in `r4_stage2_full_shootout_summary.csv`, Serval arms verify recovered packets via `libserval_verified_pkts` while baseline EW-RS recovery is verified via `sim_verified_pkts`).
2. **Stream Goodput vs. Actual Output Throughput Denominators (`GB/s = 10^9 B/s`):**
   Systematic streaming FEC benchmarks report two distinct quantities — **stream goodput** (the total protected source stream traversing the encoder or decoder per second, matching the denominator used by `Siamese`, `CauchyCaterpillar`, and `SWiF-Codec`) and **output throughput** (newly synthesized repair bytes on encode or newly solved lost bytes on decode per second). Both are surfaced side-by-side throughout this report and via [`bench/scripts/report_output_throughput.py`](bench/scripts/report_output_throughput.py):
   - `R4` Encode (`serval_v2_benchmarks.csv`, `suite = r4`): **Offered stream goodput** = `threads * 1,408 B / combined_ns` (`enc_gbs`, aggregate across threads); **amortized repair output** = `(threads * 1,408 B / cadence) / combined_ns = enc_gbs / cadence`; **standalone repair-emit output** = `1,408 B / emit_p50_ns` (pure per-repair emission rate when `emit_repair` is called).
   - `M2-DEC` Decode (`suite = m2`): **Stream goodput** = `total_timed_source_packets * 1,408 B / decoder_ns` (`dec_gbs`, across `4W` sources per warm pass or `W + 128` sources per stream per cold pass; multithreaded runs sum the maximum worker decoder time per synchronized pass); **reconstructed lost-byte output** = `erased_recovered_bytes / decoder_ns = dec_gbs * (lost / total_srcs)` from `bench_serval`'s deterministic SplitMix64 loss draws (`seed = 0x53455256414C3030`, `warmup = 2`, `reps = 15`, where the final `16` packets per pass are exempted from loss draws so trailing bursts resolve cleanly).
   - Symmetric Channel Loss (`suite = sym`, `results/serval_symmetric_loss.csv`): Drops **both** source packets and blind open-loop sender repair frames (`SERVAL_NORMAL` + end-of-pass `SERVAL_TAIL`) at the same independent SplitMix64 loss rate and reports `enc_stream_gbs`, `emitted_repair_gbs` (`emitted_repair_bytes / enc_ns`), `stream_goodput_gbs`, and `rebuilt_output_gbs` (`erased_recovered_bytes / dec_ns`) directly.
   - `serval_uep_sfu_bench` (`r4_stage1_sfu_multistream.csv`, `r4_stage3_multi_isa_sr_ab.csv`): **Stream goodput** (`offered_media_GBps` median / `mean_offered_GBps` mean) divides `20,570 B` of original media per `24`-packet VBR cohort (**mean `857.08 B`**, max `1,200 B`) by elapsed seconds; **wire output** (`wire_GBps`) measures total emitted/relayed wire bytes per second (`24` sources + `4` repairs); **reconstructed lost-byte output** (`recovered_media_GBps`) measures actual solved erased media bytes per second (`3` dropped packets per `24`-packet cohort). `General 1,204 B Slot` (`FullSlot1204`) baseline rows measure **`1,204 B` coded-slot throughput** (`fixed_size = 1`, including 4-byte length/padding).
3. **Warm (`1` Stream/Core) vs. Cold (`32` Streams/Core) Working Sets:** `L1_L2_warm` measures steady-state `1`-stream/core throughput (`16` streams at `16` cores); `Cold_SFU_32x` rotates `32` independent stream workspaces per physical thread (`512` concurrent streams at `16` cores) to measure L3/DRAM multi-room SFU capacity.
4. **Equal Chronological Wire Cap for Video (`<= 1.25x`):** In `1080p60` video evaluations, every codec arm operates under the identical cumulative chronological wire ceiling `1.25x`, charging every source framing byte, repair header byte, `16 B` reverse-path RTCP `NACK` and `PLI` control packets, and retransmission packet against the budget.

### 1.4 Reproducibility Commands

```bash
# A. Regenerate publication PNG charts and print stream-goodput vs. output-throughput tables from committed CSVs:
python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py
python3 -B -W error::UserWarning bench/scripts/plot_uep_benchmarks.py
python3 -B bench/scripts/report_output_throughput.py

# B. Build & re-run Serval R4, M2-DEC, T32, Symmetric-Loss, and Priority/SFU benchmarks on pinned cores:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSERVAL_BUILD_BENCHMARKS=ON -DSERVAL_BUILD_UEP_EVAL=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure

taskset -c 2 ./build/bench_serval --suite all --isa avx512_gfni
taskset -c 2 ./build/bench_serval --suite r4  --isa avx512_gfni --w 1024 --s 1408 --cadence 4
taskset -c 2 ./build/bench_serval --suite m2  --isa avx512_gfni --w 128  --s 1408 --loss 5 --reorder 0
taskset -c 2 ./build/bench_serval --suite t32 --isa avx512_gfni --w 64   --s 64   --burst 3

# Opt-in symmetric channel-loss sweep (sources + repairs both dropped at 5% and 10%, 1T & 8T on CCD 0):
taskset -c 2   ./build/bench_serval --suite sym --isa avx512_gfni --threads 1 --csv-out    results/serval_symmetric_loss.csv
taskset -c 0-7 ./build/bench_serval --suite sym --isa avx512_gfni --threads 8 --csv-append results/serval_symmetric_loss.csv

# 1..16-core multi-stream SFU scaling CSV & 1T and 8T multi-ISA priority sweep CSV:
./build/serval_uep_sfu_bench --out-csv build/r4_stage1_sfu_multistream.csv
./build/serval_uep_sfu_bench --multi-isa-sr-ab build/r4_stage3_multi_isa_sr_ab.csv

# 1080p60 video trace evaluation runner (summarized in §5.1 from
# simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv):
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

### 2.1 Sliding-Window Repair Emission Latency, Stream Goodput & Repair Output vs. Fresh Siamese (`S = 1,408 B`, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`suite = r4`, `AVX-512+GFNI`, `fixed_size = 1`) vs. [`results/competitors/siamese_progressive_fresh.csv`](results/competitors/siamese_progressive_fresh.csv) (`AVX2`). `Offered Stream` (`1,408 / combined_ns`) measures protected source goodput including `add_source` and periodic `emit_repair`; `Amortized Repair Out` (`Offered / cadence`) measures continuous repair-byte generation at that cadence; `Standalone Emit Out` (`1,408 / emit_p50`) measures pure per-repair byte output speed.

| Window `W` | Cadence | Combined (`ns/pkt`) | Offered Stream (`GB/s`) | Amortized Repair Out (`GB/s`) | Standalone Emit Out (`GB/s`) | Serval Emit `p50 / p99` (`ns`) | Siamese Emit `p50 / p99` (`ns`) | Speedup (`p50` / `p99`) | Enc Workspace |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` | `10%` (`1:10`) | `234.30` | **`6.01`** | **`0.60`** | **`4.01`** | **`351 / 401`** | `1,412 / 2,680` | **`4.02x` / `6.7x`** | `0.23 MiB` |
| `128` | `25%` (`1:4`) | `273.70` | **`5.14`** | **`1.29`** | **`3.91`** | **`360 / 391`** | `1,031 / 1,291` | **`2.86x` / `3.3x`** | `0.23 MiB` |
| `1,024` | `10%` (`1:10`) | `204.85` | **`6.87`** | **`0.69`** | **`2.16`** | **`651 / 721`** | `3,535 / 11,843` | **`5.43x` / `16.4x`** | `1.64 MiB` |
| `1,024` | `25%` (`1:4`) | `282.03` | **`4.99`** | **`1.25`** | **`2.23`** | **`631 / 701`** | `3,085 / 3,763` | **`4.89x` / `5.4x`** | `1.64 MiB` |
| `4,096` | `10%` (`1:10`) | `300.25` | **`4.69`** | **`0.47`** | **`1.30`** | **`1,082 / 1,523`** | `13,120 / 49,053` | **`12.13x` / `32.2x`** | `6.24 MiB` |
| `4,096` | `25%` (`1:4`) | `431.40` | **`3.26`** | **`0.82`** | **`1.34`** | **`1,052 / 1,141`** | `12,689 / 15,781` | **`12.06x` / `13.8x`** | `6.24 MiB` |
| `8,192` | `10%` (`1:10`) | `351.10` | **`4.01`** | **`0.40`** | **`0.94`** | **`1,493 / 3,014`** | — | — | `11.77 MiB` |
| `8,192` | `25%` (`1:4`) | `549.02` | **`2.56`** | **`0.64`** | **`0.94`** | **`1,503 / 2,644`** | — | — | `11.77 MiB` |
| `16,384` | `10%` (`1:10`) | `515.77` | **`2.73`** | **`0.27`** | **`0.46`** | **`3,064 / 6,610`** | Unsupported (`W <= 16,000`) | — | `22.84 MiB` |
| `16,384` | `25%` (`1:4`) | `940.97` | **`1.50`** | **`0.37`** | **`0.47`** | **`3,004 / 6,420`** | Unsupported (`W <= 16,000`) | — | `22.84 MiB` |

- **8-Core & Cold-Cache Rolling `R4` (`W = 1,024`, `S = 1,408 B`, `25%` Cadence, `AVX-512+GFNI`):** Across `8` warm cores (`8` streams), rolling `R4` reaches **`37.12 GB/s` offered stream goodput** and **`9.28 GB/s` amortized repair output** (`emit_p50 = 681 ns`, `2.07 GB/s`/core standalone emit). Under `Cold_SFU_32x` (`32` rotating streams/core), `1T` sustains **`2.28 GB/s` stream goodput** (`0.57 GB/s` amortized repair output, `0.95 GB/s` standalone emit at `1,482 ns` `p50`) and `8T` (`256` streams) sustains **`3.15 GB/s` stream goodput** (`0.79 GB/s` amortized repair output).

### 2.2 Rolling `R4` Portability Across All 7 CPU Backends (`W = 1,024`, `S = 1,408 B`, `25%` Cadence, 1 Core)

| CPU Backend | Combined (`ns/pkt`) | Offered Encode (`GB/s`) | Repair Emit `p50` (`ns`) | Repair Emit `p99` (`ns`) | vs. `AVX2` Siamese Emit `p50` (`3,085 ns`) |
|:---|---:|---:|---:|---:|---:|
| `AVX-512+GFNI` | `282.03` | **`4.99`** | **`631`** | `701` | **`4.89x` faster** |
| `AVX-512` | `367.08` | **`3.84`** | **`911`** | `1,001` | **`3.39x` faster** |
| `AVX2+GFNI` | `359.40` | **`3.92`** | **`841`** | `911` | **`3.67x` faster** |
| `AVX2` | `500.27` | **`2.81`** | **`1,222`** | `1,312` | **`2.52x` faster** |
| `AVX-128` | `831.29` | **`1.69`** | **`2,003`** | `2,103` | **`1.54x` faster** |
| `SSSE3` | `1068.93` | **`1.32`** | **`2,604`** | `2,714` | **`1.18x` faster** |
| `Scalar` | `6302.25` | **`0.22`** | **`14,131`** | `16,355` | `4.58x` slower (portable C++) |

- **Matched-`AVX2` Advantage:** Comparing both libraries restricted to `AVX2` (without `AVX-512` or `GFNI`) at `W = 1,024` (`25%` cadence), Serval emits repairs in **`1,222 ns` `p50`** (`2.81 GB/s` offered throughput) vs. **`3,085 ns` `p50`** (`2.08 GB/s`) for `Siamese` (**`2.52x` faster** `p50`, **`2.87x` tighter `p99`**). Even `AVX-128` (`2,003 ns`) and `SSSE3` (`2,604 ns`) beat `AVX2` `Siamese` at `W = 1,024`.

### 2.3 Sliding-Window Encode & Decode vs. External Streaming Libraries (`S = 1,408 B`, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) and [`results/competitors/mode2_streaming.csv`](results/competitors/mode2_streaming.csv). *(Protocol note: `bench_serval` `M2-DEC` decode rows weave nominal `1:12` [`5%` loss] / `1:5` [`15%` loss] inline repairs plus an additional inline repair whenever four losses accumulate since the preceding emission and a trailing repair flush, whereas `mode2_streaming.csv` runs fixed `10%` [`5%` loss] and `25%` [`15%` loss] repair rates.)*

| Window `W` | Workload (`S = 1,408 B`, 1 Core) | Serval (`AVX-512+GFNI`) | Serval (`AVX2`) | Siamese (`AVX2`) | CauchyCaterpillar (`AVX2`) | SWiF-Codec (`RFC 8681`, `Scalar`) |
|---:|:---|---:|---:|---:|---:|---:|
| `128` | Encode (`25%` repair) | **`5.14 GB/s`** | — | `5.23 GB/s` | `2.32 GB/s` | `0.1808 GB/s` |
| `128` | Decode (`5%` uniform loss) | **`10.10 GB/s`** | `6.33 GB/s` | `9.57 GB/s` | `9.09 GB/s` | `0.0360 GB/s` |
| `128` | Decode (`15%` uniform loss) | **`6.24 GB/s`** | — | `6.04 GB/s` | `3.64 GB/s` | `0.0291 GB/s` |
| `1,024` | Encode (`25%` repair) | **`4.99 GB/s`** | `2.81 GB/s` | `2.08 GB/s` | Cap (`W <= 192`) | `0.0295 GB/s` |
| `1,024` | Decode (`5%` uniform loss) | **`6.56 GB/s`** | `4.03 GB/s` | `5.70 GB/s` | Cap (`W <= 192`) | `0.0088 GB/s` |
| `1,024` | Decode (`15%` uniform loss) | **`3.83 GB/s`** | — | `2.58 GB/s` | Cap (`W <= 192`) | `0.0057 GB/s` |
| `4,096` | Encode (`25%` repair) | **`3.26 GB/s`** | — | `0.61 GB/s` | Cap (`W <= 192`) | `0.0087 GB/s` |
| `4,096` | Decode (`5%` uniform loss) | **`4.81 GB/s`** | `3.10 GB/s` | `2.44 GB/s` | Cap (`W <= 192`) | `0.0020 GB/s` |
| `4,096` | Decode (`15%` uniform loss) | **`2.89 GB/s`** | — | `0.92 GB/s` | Cap (`W <= 192`) | `0.0012 GB/s` |

---

## 3. Incremental `M2-DEC` Sliding-Window Decode, Reordering & Heavy Loss

![Serval Low-Latency Causal Streaming: M2-DEC, R4 vs Fresh Siamese, and Tiny 67-Byte Variable-Length Framing](docs/charts/v2_streaming_m2_r4_tiny.png)

### 3.1 Decode Stream Goodput & Reconstructed Lost-Byte Output Across Loss Rates (`AVX-512+GFNI`, `S = 1,408 B`, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`suite = m2`). `R = 0` delivers packets in sequence order (default `reorder_packets = 64`); `R = 16` permutes arrivals across a `16`-packet reorder window (`reorder_packets = 32`). `Stream Goodput` divides all timed source bytes by total decoder time (`30 ns` `p50` in-order `add_source`), while `Rebuilt Output` (`dec_gbs * lost / total_srcs`) reports newly reconstructed erased bytes per second.

| Window `W` | Uniform Loss | In-Order (`R = 0`) Stream Goodput | In-Order Rebuilt Output | In-Order Source / Repair `p50` (`ns`) | Reordered (`R = 16`) Stream Goodput | Reordered Rebuilt Output | Reordered Source / Repair `p50` (`ns`) | Dec Caller Workspace (`R = 0` / `R = 16`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` | `5%` | **`10.10 GB/s`** | **`0.49 GB/s`** | `30 / 1,021` | **`5.60 GB/s`** | **`0.27 GB/s`** | `70 / 1,772` | `1.27 MiB / 1.19 MiB` |
| `128` | `10%` | **`7.68 GB/s`** | **`0.73 GB/s`** | `30 / 811` | **`4.02 GB/s`** | **`0.38 GB/s`** | `100 / 1,422` | `1.27 MiB / 1.19 MiB` |
| `128` | `15%` | **`6.24 GB/s`** | **`0.87 GB/s`** | `30 / 722` | **`3.33 GB/s`** | **`0.47 GB/s`** | `120 / 1,272` | `1.27 MiB / 1.19 MiB` |
| `128` | `25%` | **`4.54 GB/s`** | **`1.08 GB/s`** | `30 / 641` | **`2.35 GB/s`** | **`0.56 GB/s`** | `190 / 1,141` | `1.27 MiB / 1.19 MiB` |
| `1,024` | `5%` | **`6.56 GB/s`** | **`0.33 GB/s`** | `30 / 1,773` | **`4.26 GB/s`** | **`0.21 GB/s`** | `70 / 2,554` | `2.78 MiB / 2.74 MiB` |
| `1,024` | `10%` | **`4.79 GB/s`** | **`0.48 GB/s`** | `30 / 1,552` | **`3.01 GB/s`** | **`0.30 GB/s`** | `100 / 2,203` | `2.78 MiB / 2.74 MiB` |
| `1,024` | `15%` | **`3.83 GB/s`** | **`0.58 GB/s`** | `30 / 1,292` | **`2.48 GB/s`** | **`0.37 GB/s`** | `120 / 1,793` | `2.78 MiB / 2.74 MiB` |
| `1,024` | `25%` | **`2.94 GB/s`** | **`0.74 GB/s`** | `30 / 991` | **`1.84 GB/s`** | **`0.46 GB/s`** | `190 / 1,482` | `2.78 MiB / 2.74 MiB` |
| `4,096` | `5%` | **`4.81 GB/s`** | **`0.24 GB/s`** | `30 / 2,734` | **`3.50 GB/s`** | **`0.18 GB/s`** | `80 / 3,345` | `7.18 MiB / 7.14 MiB` |
| `4,096` | `10%` | **`3.61 GB/s`** | **`0.36 GB/s`** | `30 / 2,063` | **`2.34 GB/s`** | **`0.24 GB/s`** | `100 / 2,845` | `7.18 MiB / 7.14 MiB` |
| `4,096` | `15%` | **`2.89 GB/s`** | **`0.43 GB/s`** | `30 / 1,813` | **`2.01 GB/s`** | **`0.30 GB/s`** | `121 / 2,324` | `7.18 MiB / 7.14 MiB` |
| `4,096` | `25%` | **`2.12 GB/s`** | **`0.53 GB/s`** | `30 / 1,482` | **`1.42 GB/s`** | **`0.36 GB/s`** | `190 / 2,013` | `7.18 MiB / 7.14 MiB` |
| `8,192` | `5%` | **`3.48 GB/s`** | **`0.17 GB/s`** | `30 / 3,195` | **`2.44 GB/s`** | **`0.12 GB/s`** | `80 / 4,296` | `12.75 MiB / 12.71 MiB` |
| `8,192` | `10%` | **`2.60 GB/s`** | **`0.26 GB/s`** | `30 / 2,263` | **`1.74 GB/s`** | **`0.17 GB/s`** | `110 / 3,004` | `12.75 MiB / 12.71 MiB` |
| `8,192` | `15%` | **`2.00 GB/s`** | **`0.30 GB/s`** | `30 / 2,053` | **`1.53 GB/s`** | **`0.23 GB/s`** | `130 / 2,564` | `12.75 MiB / 12.71 MiB` |
| `8,192` | `25%` | **`1.39 GB/s`** | **`0.35 GB/s`** | `30 / 1,652` | **`1.05 GB/s`** | **`0.26 GB/s`** | `191 / 2,193` | `12.75 MiB / 12.71 MiB` |

### 3.2 `M2-DEC` Portability Across All 7 CPU Backends (`S = 1,408 B`, 1 Core)

| CPU Backend | `W = 128, L = 5%, R = 0` | `W = 1,024, L = 5%, R = 0` | `W = 4,096, L = 5%, R = 0` | `W = 1,024, L = 10%, R = 16` | `W = 4,096, L = 10%, R = 16` |
|:---|---:|---:|---:|---:|---:|
| `AVX-512+GFNI` | **`10.10 GB/s`** | **`6.56 GB/s`** | `4.81 GB/s` | `3.01 GB/s` | `2.34 GB/s` |
| `AVX-512` | **`8.40 GB/s`** | **`5.72 GB/s`** | `4.16 GB/s` | `2.68 GB/s` | `1.87 GB/s` |
| `AVX2+GFNI` | **`8.40 GB/s`** | **`5.75 GB/s`** | `4.08 GB/s` | `2.62 GB/s` | `1.92 GB/s` |
| `AVX2` | **`6.33 GB/s`** | **`4.03 GB/s`** | `3.10 GB/s` | `1.96 GB/s` | `1.58 GB/s` |
| `AVX-128` | **`4.13 GB/s`** | **`2.47 GB/s`** | `1.95 GB/s` | `1.26 GB/s` | `1.05 GB/s` |
| `SSSE3` | **`3.36 GB/s`** | **`2.04 GB/s`** | `1.62 GB/s` | `1.08 GB/s` | `0.89 GB/s` |
| `Scalar` | **`0.65 GB/s`** | **`0.34 GB/s`** | `0.28 GB/s` | `0.20 GB/s` | `0.17 GB/s` |

### 3.3 `99%` Independent Source Loss + Catch-Up Repairs, 32-Stream Cold Cache & 8-Core Scaling (`AVX-512+GFNI`, `S = 1,408 B`)

*Metric interpretation (`L99` `add_rep_p50_ns` vs. end-to-end goodput):* `add_rep_p50_ns` measures the median wall time of a **single** `add_repair` call, whereas `Stream Goodput` (`total_timed_source_packets * 1,408 B / decoder_ns`) divides total original source payload bytes by cumulative decoder time across all ingested sources and repairs. Under `5%` loss, the benchmark emits baseline rolling repairs every `12` sources (bursting `2` repairs whenever `lost_since_repair >= 4`, plus a trailing deficit flush), so ~`95%` of packets take the `30 ns` in-order `add_source` fastpath (`10.10 GB/s`) while each repair patches ~`12` newly arrived sources into the rolling cache (`1,021 ns` `p50` at `W = 128`).

Under `99%` independent source loss (`L99`), almost every systematic packet is dropped and the harness emits a catch-up repair whenever `lost_since_repair > 0` (plus an extra repair every `16` sources and a trailing flush). Individual `add_repair` calls therefore advance the window by ~`1` step (`491 ns` `p50` at `W = 128`, often solving immediately via `M2-DEC`'s `1`-erasure fastpath), while end-to-end goodput (`2.28 GB/s` stream / `2.19 GB/s` rebuilt at `1T`; `19.53` / `18.73 GB/s` at `8T`) reflects solving ~`1` repair equation for every source packet.

| Suite & Workload (`AVX-512+GFNI`, `S = 1,408 B`) | Window `W` | Threads | Cache Regime | Stream Goodput | Rebuilt Lost-Byte Output | Source / Repair `p50` (`ns`) | Dec Caller Workspace |
|:---|---:|---:|:---|---:|---:|---:|---:|
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `128` | `1T` | `L1_L2_warm` | **`2.28 GB/s`** | **`2.19 GB/s`** | `30 / 491` | `0.88 MiB` |
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `1,024` | `1T` | `L1_L2_warm` | **`1.57 GB/s`** | **`1.55 GB/s`** | `30 / 651` | `8.42 MiB` |
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `4,096` | `1T` | `L1_L2_warm` | **`0.94 GB/s`** | **`0.93 GB/s`** | `30 / 1,152` | `83.44 MiB` |
| `M2-DEC` `99%` Independent Loss + Catch-Up Repairs | `8,192` | `1T` | `L1_L2_warm` | **`0.56 GB/s`** | **`0.55 GB/s`** | `30 / 1,292` | `302.17 MiB` |
| `M2-DEC` `10%` Loss (`1T` Cold_SFU_32x) | `128` | `1T` | `Cold_SFU_32x` | **`6.92 GB/s`** | **`0.65 GB/s`** | `30 / 871` | `1.27 MiB` |
| `M2-DEC` `99%` Independent Loss (`1T` Cold_SFU_32x) | `128` | `1T` | `Cold_SFU_32x` | **`1.77 GB/s`** | **`1.64 GB/s`** | `30 / 631` | `0.88 MiB` |
| `M2-DEC` `10%` Loss (`1T` Cold_SFU_32x) | `1,024` | `1T` | `Cold_SFU_32x` | **`3.19 GB/s`** | **`0.31 GB/s`** | `70 / 1,562` | `2.78 MiB` |
| `M2-DEC` `10%` Loss (`8T` L1_L2_warm) | `128` | `8T` | `L1_L2_warm` | **`48.63 GB/s`** | **`4.69 GB/s`** | `40 / 802` | `1.27 MiB` |
| `M2-DEC` `99%` Independent Loss (`8T` L1_L2_warm) | `128` | `8T` | `L1_L2_warm` | **`19.53 GB/s`** | **`18.73 GB/s`** | `40 / 431` | `0.88 MiB` |
| `M2-DEC` `10%` Loss (`8T` L1_L2_warm) | `1,024` | `8T` | `L1_L2_warm` | **`19.88 GB/s`** | **`1.98 GB/s`** | `230 / 1,812` | `2.78 MiB` |
| `M2-DEC` `10%` Loss (`8T` Cold_SFU_32x) | `128` | `8T` | `Cold_SFU_32x` | **`13.73 GB/s`** | **`1.29 GB/s`** | `181 / 3,165` | `1.27 MiB` |
| `M2-DEC` `99%` Independent Loss (`8T` Cold_SFU_32x) | `128` | `8T` | `Cold_SFU_32x` | **`5.05 GB/s`** | **`4.69 GB/s`** | `130 / 1,161` | `0.88 MiB` |
| `M2-DEC` `10%` Loss (`8T` Cold_SFU_32x) | `1,024` | `8T` | `Cold_SFU_32x` | **`6.44 GB/s`** | **`0.63 GB/s`** | `231 / 8,433` | `2.78 MiB` |

### 3.4 Symmetric Channel Loss: Source + Repair Packets Both Dropped (`bench_serval --suite sym`, `S = 1,408 B`)

In §3.1–§3.3, only source packets are dropped so decode numbers remain directly comparable to external competitor harnesses (`results/competitors/mode2_streaming.csv`). On a real network link, **both** systematic source packets and repair packets traverse the same lossy channel. `bench_serval --suite sym` (also invokable via `--symmetric-loss` or `--repair-loss-pct N`) models a **100% blind open-loop sender** emitting periodic `SERVAL_NORMAL` rolling repairs (`10%` inline repair + `8` end-of-pass `SERVAL_TAIL` frames at `5%` loss; `20%` inline repair + `12` `SERVAL_TAIL` frames at `10%` loss) where independent SplitMix64 draws drop **both** source packets (across the entire `4W` pass with zero tail exemption) and emitted repair frames at the same rate, requiring **`100%` byte-exact recovery** (`sources_recovered == sources_dropped`, `verified == 1`).

Source: [`results/serval_symmetric_loss.csv`](results/serval_symmetric_loss.csv) (`AVX-512+GFNI`, `S = 1,408 B`, `L1_L2_warm`, pinned to `9980X` CCD 0 `CPU 2` for `1T` and `CPUs 0–7` for `8T`; `100%` recovery, `verified == 1`, and `0` rank collisions across all `8` rows):

- **Column Definitions (`results/serval_symmetric_loss.csv`):**
  - `enc_stream_gbs` / `emitted_repair_gbs`: Sender protected source goodput (`sources_total * S / enc_ns`) and actual emitted repair-byte output throughput (`emitted_repair_bytes / enc_ns`).
  - `stream_goodput_gbs` / `rebuilt_output_gbs`: Decoder protected source goodput (`sources_total * S / dec_ns`) and actual reconstructed lost-byte output throughput (`erased_recovered_bytes / dec_ns`).
  - `dependent_repairs` vs. `rank_collisions`: `dependent_repairs` counts total `SERVAL_DEPENDENT` returns (surplus open-loop headroom repairs arriving when `[win_lo .. seq]` already has zero unresolved erasures, so `repairs_received = sources_recovered + dependent_repairs`), whereas `rank_collisions` counts `SERVAL_DEPENDENT` returns while at least one in-window erasure remains open (`0` across all `8` deterministic cells).
- **Reproducibility Commands (`9980X` CCD 0, ~`3 s` wall time):**

```bash
taskset -c 2   ./build/bench_serval --suite sym --isa avx512_gfni --threads 1 --csv-out    results/serval_symmetric_loss.csv
taskset -c 0-7 ./build/bench_serval --suite sym --isa avx512_gfni --threads 8 --csv-append results/serval_symmetric_loss.csv
python3 -B bench/scripts/report_output_throughput.py --sym-csv results/serval_symmetric_loss.csv
```

| Window `W` | Symmetric Loss (`Src / Rep`) | Open-Loop Repair Rate | Threads | Enc Stream (`GB/s`) | Emitted Repair Out (`GB/s`) | Dec Stream Goodput (`GB/s`) | Rebuilt Lost-Byte Out (`GB/s`) | Sources Dropped / Recovered | Repairs Drop / Recv / Dep | Rank Collisions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` | `5% / 5%` | `10%` (`+8` tail) | `1T` | `4.23` | **`0.49`** | **`5.95`** | **`0.29`** | `370 / 370` (`100%`) | `47 / 838 / 468` | `0` |
| `128` | `10% / 10%` | `20%` (`+12` tail) | `1T` | `3.82` | **`0.85`** | **`4.46`** | **`0.45`** | `769 / 769` (`100%`) | `175 / 1,535 / 766` | `0` |
| `1,024` | `5% / 5%` | `10%` (`+8` tail) | `1T` | `5.28` | **`0.54`** | **`4.59`** | **`0.22`** | `2,962 / 2,962` (`100%`) | `344 / 5,911 / 2,949` | `0` |
| `1,024` | `10% / 10%` | `20%` (`+12` tail) | `1T` | `4.33` | **`0.88`** | **`3.38`** | **`0.33`** | `6,045 / 6,045` (`100%`) | `1,241 / 11,224 / 5,179` | `0` |
| `128` | `5% / 5%` | `10%` (`+8` tail) | `8T` | `38.66` | **`4.46`** | **`51.15`** | **`2.52`** | `3,031 / 3,031` (`100%`) | `335 / 6,745 / 3,714` | `0` |
| `128` | `10% / 10%` | `20%` (`+12` tail) | `8T` | `33.11` | **`7.37`** | **`37.34`** | **`3.73`** | `6,133 / 6,133` (`100%`) | `1,322 / 12,358 / 6,225` | `0` |
| `1,024` | `5% / 5%` | `10%` (`+8` tail) | `8T` | `20.70` | **`2.11`** | **`19.02`** | **`0.95`** | `24,473 / 24,473` (`100%`) | `2,527 / 47,513 / 23,040` | `0` |
| `1,024` | `10% / 10%` | `20%` (`+12` tail) | `8T` | `17.83` | **`3.62`** | **`15.16`** | **`1.52`** | `49,139 / 49,139` (`100%`) | `9,948 / 89,772 / 40,633` | `0` |

---

## 4. Automatic `67`-Byte Tiny-Packet Variable-Length Framing

In `SERVAL_MODE_TINY` (auto-selected under `SERVAL_MODE_AUTO` when `1 <= max_packet_bytes <= 64` and `1 <= window_packets <= 128`), Serval routes automatically to self-describing `67`-byte shifted-Cauchy framing (`2 B` header + `64 B` `GF(2^32)` body + `1 B` `0x11D` `GF(2^8)` length-flag marker, restoring exact `0..64 B` unpadded lengths) with continuous per-endpoint label renewal.

### 4.1 6-Backend Tiny-Packet Emit & Per-Repair Burst-Ingestion Latency (`W = 64`, `0..64 B` Variable Payloads, 1 Core)

Source: [`results/serval_v2_benchmarks.csv`](results/serval_v2_benchmarks.csv) (`suite = t32`, `dec_rep_p50_ns` = median per-repair `add_repair` ingestion latency across `1`-, `2`-, and `3`-packet loss bursts; current `serval_plan()` LP64 caller workspace is **`29.56 KiB` = `4,544 + 25,728 B`** at `W = 64` [`5,568 B` in the pinned CSV reflects pre-trim `T32Encoder`]).

| CPU Backend | `1`-Pkt Burst Emit `p50 / p99` · Per-Repair Ingest `p50` (`ns`) | `2`-Pkt Burst Emit `p50 / p99` · Per-Repair Ingest `p50` (`ns`) | `3`-Pkt Burst Emit `p50 / p99` · Per-Repair Ingest `p50` (`ns`) | Enc + Dec Caller Workspace (`W = 64`) |
|:---|---:|---:|---:|---:|
| `AVX-512+GFNI` | **`100`** / `111` · **`160`** | **`110`** / `121` · **`201`** | **`110`** / `121` · **`221`** | `29.56 KiB` (`4.44 KiB` + `25.125 KiB`) |
| `AVX-512` | **`230`** / `241` · **`320`** | **`231`** / `251` · **`360`** | **`231`** / `260` · **`390`** | `29.56 KiB` (`4.44 KiB` + `25.125 KiB`) |
| `AVX2+GFNI` | **`130`** / `141` · **`200`** | **`130`** / `141` · **`230`** | **`130`** / `150` · **`251`** | `29.56 KiB` (`4.44 KiB` + `25.125 KiB`) |
| `AVX2` | **`230`** / `241` · **`300`** | **`230`** / `251` · **`340`** | **`230`** / `251` · **`380`** | `29.56 KiB` (`4.44 KiB` + `25.125 KiB`) |
| `SSSE3` | **`310`** / `321` · **`371`** | **`310`** / `331` · **`420`** | **`310`** / `340` · **`441`** | `29.56 KiB` (`4.44 KiB` + `25.125 KiB`) |
| `Scalar` | **`1,262`** / `1,312` · **`1,322`** | **`1,262`** / `1,312` · **`1,382`** | **`1,252`** / `1,322` · **`1,392`** | `29.56 KiB` (`4.44 KiB` + `25.125 KiB`) |

- **Multi-Stream Cold, `8`-Core Stability & `W = 128` Workspace (`AVX-512+GFNI`, `3`-Packet Bursts):** Under `Cold_SFU_32x` (`32` concurrent streams/core), `1T` latency holds at **`110 ns` emit `p50` (`121 ns` `p99`)** and **`220 ns` per-repair ingest `p50`**; across `8` concurrent cores (`256` streams), `Cold_SFU_32x` measures **`120 ns` emit `p50` (`131 ns` `p99`)** and **`240 ns` per-repair ingest `p50`**. LP64 `serval_plan()` caller workspace (default capacities `U = 32, V = 64, J = 16, Q = 16`) is **`29.56 KiB` (`4,544 B` + `25,728 B` = `30,272 B`)** at `W = 64` and **`40.06 KiB` (`8,640 B` + `32,384 B` = `41,024 B`)** at `W = 128`.

---

## 5. Built-In 3-Tier Priority Media Streaming & 1–16 Core SFU Relays

![Serval Priority UEP — 1080p60 3-Layer Live Video Protection Under Strict 1.25x Chronological Wire Cap](docs/charts/serval_uep_video_protection.png)

![Serval Priority UEP & SFU Streaming Throughput — Multi-ISA 1-Core Portability & 1–16 Core Scaling](docs/charts/serval_uep_throughput.png)

### 5.1 `1080p60` 3-Layer Live Video Playout Under Strict `1.25x` Chronological Wire Cap

Source: [`simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv`](simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv) (`gop_mode = TL3_0B`: `24` held-out real `1080p60` H.264/HEVC/AV1 traces [`8` held-out clips $`\times`$ `3` encoders from the `81`-trace suite] across bursty Gilbert–Elliott + outage channels; `144` open-loop cells $`\times`$ `8` seeds = `1,152` runs/arm and `96` closed-loop cells $`\times`$ `8` seeds = `768` runs/arm; `0` chronological wire-cap overshoots, `0` decoder errors). Each cell reports **`Playable L0%` / `Ref-Chain Freeze` (`freeze_ms_per_min`) / `Display-Tick Freeze` (`dag_freeze_ms_per_min`)**:
- *Feedback disclosure:* In closed-loop regimes where `RTT <= deadline` (`50 ms / 20 ms RTT` and `100 ms / 60 ms RTT`), the Serval Priority columns spend part of their `1.25x` wire budget on paid `16 B` RTCP NACKs and `SERVAL_HIGH`/`SERVAL_MED`-eligible retransmissions, whereas the three pure-FEC baseline columns below (`Serval Equal Prot.`, `Tuned EW-RS`, `Time-Paced EW-RS`) send `0` NACKs. In the same CSV at `100 ms / 60 ms RTT`, `EW-RS + Paid NACK` achieves `87.29% / 9.73 / 10.72 s/min` and `Equal Protection + Paid NACK` achieves `81.39% / 12.67 / 13.41 s/min`.

| Playout Regime (`1080p60` `TL3_0B`, `<= 1.25x` Wire Cap) | Serval Equal Prot. (`L0%` / Ref / Disp) | Tuned EW-RS (`L0%` / Ref / Disp) | Time-Paced EW-RS (`L0%` / Ref / Disp) | Serval Priority `GF(2^8)` Schur (`L0%` / Ref / Disp) | Serval Priority `GF(2^32)` Cauchy (`L0%` / Ref / Disp) |
|:---|---:|---:|---:|---:|---:|
| Open-Loop (`50 ms` deadline, no backchannel) | `31.07%` / `42.02` / `42.39 s/min` | `44.08%` / `34.43` / `34.91 s/min` | `47.62%` / `32.42` / `33.08 s/min` | **`46.87%` / `32.81` / `33.58 s/min`** | **`46.66%` / `32.94` / `33.70 s/min`** |
| Closed-Loop (`33.3 ms` deadline, `60 ms` RTT) | `85.14%` / `10.82` / `11.78 s/min` | `89.88%` / `7.61` / `9.01 s/min` | `89.75%` / `7.97` / `8.97 s/min` | **`89.93%` / `7.71` / `8.87 s/min`** | **`89.93%` / `7.72` / `8.88 s/min`** |
| Closed-Loop (`50 ms` deadline, `20 ms` RTT) | `85.66%` / `10.15` / `11.05 s/min` | `89.86%` / `7.62` / `8.44 s/min` | `90.77%` / `7.13` / `8.19 s/min` | **`90.68%` / `7.10` / `8.69 s/min`** | **`90.72%` / `7.09` / `8.67 s/min`** |
| Closed-Loop (`50 ms` deadline, `60 ms` RTT) | `78.10%` / `14.54` / `15.34 s/min` | `84.70%` / `10.64` / `11.41 s/min` | `86.09%` / `9.86` / `10.87 s/min` | **`85.91%` / `9.85` / `11.02 s/min`** | **`85.95%` / `9.86` / `11.04 s/min`** |
| Closed-Loop (`50 ms` deadline, `120 ms` RTT) | `77.44%` / `14.92` / `15.71 s/min` | `84.19%` / `10.95` / `11.71 s/min` | `85.60%` / `10.15` / `11.15 s/min` | **`85.52%` / `10.09` / `11.24 s/min`** | **`85.55%` / `10.09` / `11.26 s/min`** |
| Closed-Loop (`100 ms` deadline, `60 ms` RTT) | `79.53%` / `13.52` / `14.14 s/min` | `86.61%` / `9.52` / `10.29 s/min` | `87.04%` / `9.34` / `10.14 s/min` | **`87.75%` / `8.55` / `9.91 s/min`** | **`87.59%` / `8.65` / `10.01 s/min`** |

### 5.2 1-Core Multi-ISA Priority Media & SFU Relay Median Throughput (`W = 128`, `1,200 B` Max Payload)

Source: [`simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv`](simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv) (`offered_media_GBps` **stream-goodput medians** across `24` source + `4` repair packet cohorts with `3` dropped packets/cohort, `857.08 B` mean original media payload; on `AVX-512+GFNI` `1T` warm, actual wire/rebuilt outputs are `17.51 GB/s` `GF(2^8)` & `17.84 GB/s` `GF(2^16)` encode `wire_GBps`, `0.59 GB/s` decode `recovered_media_GBps` [`0.65 GB/s` cold], and `0.43 GB/s` SFU relay `recovered_media_GBps` + `3.57 GB/s` `wire_GBps`; `General 1,204 B Slot` measures `1,204 B` coded-slot throughput).

| CPU Backend (`W = 128`, `1T` Median `GB/s`) | Priority `GF(2^8)` Encode (Warm / Cold) | Priority `GF(2^16)` Encode (Warm / Cold) | Priority `GF(2^8)` Decode (Warm / Cold) | Priority `GF(2^8)` SFU Relay (Warm / Cold) | General `1,204 B` Slot Encode / Decode (Warm) |
|:---|---:|---:|---:|---:|---:|
| `AVX-512+GFNI` | **`14.02`** / `5.90` | `14.28` / `4.90` | **`3.89`** / `4.27` | **`2.86`** / `2.44` | `4.39` / `5.87` |
| `AVX-512` | **`10.87`** / `5.44` | `10.78` / `4.61` | **`3.76`** / `4.00` | **`2.63`** / `2.25` | `4.49` / `4.82` |
| `AVX2+GFNI` | **`13.20`** / `5.82` | `10.95` / `4.32` | **`3.90`** / `3.95` | **`2.76`** / `2.38` | `4.61` / `4.94` |
| `AVX2` | **`10.45`** / `5.13` | `7.05` / `3.68` | **`3.68`** / `3.85` | **`2.57`** / `2.17` | `2.39` / `2.26` |
| `AVX-128` | **`6.35`** / `3.95` | `4.25` / `2.70` | **`3.23`** / `3.22` | **`2.03`** / `1.80` | `2.21` / `2.03` |
| `SSSE3` | **`6.12`** / `3.82` | `3.53` / `2.42` | **`3.14`** / `3.22` | **`2.00`** / `1.77` | `1.80` / `1.78` |
| `Scalar` | **`1.92`** / `1.59` | `0.73` / `0.66` | **`1.96`** / `1.82` | **`0.93`** / `0.85` | `0.35` / `0.41` |

### 5.3 1 to 16 Physical Core Multi-Stream & SFU Media-Router Scaling (`AVX-512+GFNI`, `W = 128`)

Source: [`simulations/uep_eval/results/r4_stage1_sfu_multistream.csv`](simulations/uep_eval/results/r4_stage1_sfu_multistream.csv) (`1T..8T` columns report **`mean_offered_GBps`** [`1T` warm Priority `GF(2^8)` median is `13.08 GB/s` and `GF(2^16)` median is `13.44 GB/s`]; `16T` reports both mean and median). Configured with `reorder_packets = 16`, `max_active_erasures = 32` (`64` on General `R4`), and `pending_repairs = 0` (`GF(2^8)` Priority), `64` (`GF(2^16)` Priority), or `16` (General `R4`), Priority `GF(2^8)` per-stream caller workspaces in the committed CSV occupy **`165.50 KiB` (`169,472 B`) encoder** and **`401.19 KiB` (`410,816 B`) decoder** (`164.81 KiB` [`168,768 B`] encoder + `401.25 KiB` [`410,880 B`] decoder under current `serval_plan()`; `168.38 KiB` + `401.19 KiB` for `GF(2^16)`). At `16` cores in `Cold_SFU_32x`, `512` independent streams run concurrently (`283.3 MiB` across `512` encoder/decoder pairs; `366.1 MiB` including the `512` SFU egress encoder arenas).

| Workload (`AVX-512+GFNI`, `W = 128`) | Cache Regime (`Streams/Core`) | `1T` Mean (`GB/s`) | `2T` Mean (`GB/s`) | `4T` Mean (`GB/s`) | `8T` Mean (`GB/s`) | `16T` Stream Mean / Median (`GB/s`) | `16T` Wire / Rebuilt Out (`GB/s`) | `16T` `p50 / p99` (`us`) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Priority `GF(2^8)` Norm-Cauchy Encode | Warm (`1`, `16` @ `16T`) | `13.00` | `26.06` | `51.52` | `100.63` | **`198.7`** / `204.1` | **`254.9`** wire (`—` rebuilt) | `1.58 / 1.70` |
| Priority `GF(2^16)` Cauchy Encode | Warm (`1`, `16` @ `16T`) | `13.41` | `26.34` | `52.38` | `104.42` | **`203.4`** / `209.3` | **`261.4`** wire (`—` rebuilt) | `1.52 / 1.65` |
| Priority `GF(2^8)` Norm-Cauchy Encode | Cold (`32`, `512` @ `16T`) | `12.02` | `14.29` | `19.31` | `23.25` | **`36.4`** / `35.6` | **`44.4`** wire (`—` rebuilt) | `3.35 / 5.21` |
| General Rolling `R4` Encode (`1,204 B` Coded Slot) | Warm (`1`, `16` @ `16T`) | `4.10` | `8.03` | `16.24` | `30.90` | **`62.3`** / `62.8` | **`73.9`** wire (`—` rebuilt) | `6.68 / 10.06` |
| Priority `GF(2^8)` H-First Schur Decode | Warm (`1`, `16` @ `16T`) | `3.75` | — | — | — | **`55.5`** / `55.5` | `60.9` wire / **`8.40` rebuilt** | `6.00 / 6.79` |
| Priority `GF(2^8)` H-First Schur Decode | Cold (`32`, `512` @ `16T`) | `5.97` | — | — | — | **`40.8`** / `38.8` | `42.5` wire / **`5.87` rebuilt** | `9.55 / 11.58` |
| Priority `GF(2^8)` `Decode -> Re-Encode` SFU Relay | Warm (`1`, `16` @ `16T`) | `2.83` | `5.65` | `10.82` | `20.87` | **`39.4`** / `41.1` | **`51.4` wire / `6.23` rebuilt** | `7.62 / 8.41` |
| Priority `GF(2^8)` `Decode -> Re-Encode` SFU Relay | Cold (`32`, `512` @ `16T`) | `2.94` | `4.53` | `7.32` | `10.81` | **`18.0`** / `17.9` | **`22.3` wire / `2.71` rebuilt** | `18.65 / 23.30` |

---

## 6. Candid Engineering Tradeoffs: When to Choose Another Library

### Where Serval Excels
- **Low-latency sliding-window repair emission (`W = 128..16,384`):** Sub-microsecond at `W = 128` (`351–360 ns`) and `W = 1,024` (`631–651 ns`), `1.05–1.08 us` at `W = 4,096`, and `3.00–3.06 us` at `W = 16,384` on fixed `1,408 B` payloads — outpacing `Siamese` across `W = 128..4,096` by **`2.86x–12.13x`** on `p50` emission latency and up to **`32.2x`** on `p99` tail jitter.
- **Wide windows & heavy loss (`W > 192`, bursts `> 255`):** On `AVX-512+GFNI`, leads all measured external decode comparisons across `W = 128..4,096` (`10.10 GB/s` at `W = 128, 5%` loss; `6.56 GB/s` at `W = 1,024`; `4.81 GB/s` at `W = 4,096`), scales to `W = 16,384` past `CauchyCaterpillar`'s `192`-packet window limit and `Siamese`'s `16,000`-packet window / `255`-packet burst ceilings, sustains `2.28 GB/s` (`1T`) and `19.53 GB/s` (`8T`) at `W = 128` under `99%` independent source loss with catch-up repairs, and supports configurable `max_active_erasures <= 16,384` via sticky `SERVAL_TAIL` Cauchy overflow.
- **Interactive `100 ms`-deadline live video & high-density SFU media relays:** Unpadded `0..16,383 B` 3-tier priority protection + paid RTCP NACK cuts `1080p60` `100 ms / 60 ms RTT` freeze time to **`8.55 s/min` ref-chain / `9.91 s/min` display-tick** (`87.75%` playable `L0`) vs. `9.34 / 10.14 s/min` (time-paced EW-RS; `9.73 / 10.72` with paid NACK) and `13.52 / 14.14 s/min` (equal protection), while scaling to **`203.4 GB/s` mean (`209.3` median)** `GF(2^16)` encode, **`198.7 GB/s` mean (`204.1` median)** `GF(2^8)` encode, and **`39.4 GB/s` mean (`41.1` median)** SFU relay across `16` warm streams on `16` cores (`36.4` / `18.0 GB/s` across `512` cold concurrent streams).
- **Ultra-low-RAM `0..64 B` VoIP, gaming & telemetry:** Automatic `67`-byte framing delivers `100–110 ns` emit and `160–221 ns` per-repair burst ingest at `W = 64` inside **`29.56 KiB`** caller workspace (**`40.06 KiB`** at `W = 128`).

### Per-Operation Complexity & When Rolling Summaries Do Not Beat Direct Coding
- **Asymptotic & cache profile (`S`-byte coded slot, window `W`, active erasures `e`):** In General mode (`64 <= W <= 16,384`), `SlideExact` updates `3` pure-XOR CRT buckets and `4` global odd moments in $`O(S)`$ per source packet (`4` byte-muls/B on Tier 0, `6` on Tiers 1–2; `0` background scans) so routine `emit_repair` reads only `10` (`W <= 255`), `22` (`256 <= W <= 2,048`), or `28` (`W >= 2,049`) summary slots — **$`O(T_{\mathrm{tier}} \cdot S)`$ independent of `W`** — while `SERVAL_TAIL` Cauchy overflow scans `w_r <= W` slots at `2.25` byte-muls/B (`M2-DEC` solves `1`-holes in $`O(S)`$, multi-row RREF in $`O(e^2 + e S)`$/row, and `e >= 32` pure-Cauchy bursts via Schechter's $`O(e^2 + e^2 S)`$ inverse; full table in **[code_details.md §7](code_details.md#7-per-operation-complexity-crossovers--library-selection-guide)**).
- **Narrow windows (`W < 64`) & ultra-low repair cadences (`< 1–2%` on small windows):** Maintaining rolling summaries on every `add_source` does not pay off when `W < 64` (where Serval automatically disables rolling summaries and emits direct `GF(2^32)` Cauchy with `0` `add_source` multiplies) or when a link emits fewer than ~`1` repair per `100..200` source packets across a small window (`W = 64..128`), where on-demand direct Cauchy (`SERVAL_TAIL`) avoids per-source moment updates.

### When to Choose Another Library Instead
- **Fixed-rate `(K, R)` block Reed–Solomon & silent-corruption healing ([`catid/cheetah`](https://github.com/catid/cheetah)):** When data already arrives in fixed blocks or storage stripes (or requires bounded-distance unknown-corruption location and healing), use `Cheetah`.
- **Rateless block fountain delivery ([`catid/wirehair`](https://github.com/catid/wirehair)):** When delivering a finite file, keyframe object, or firmware blob of `K` packets over an unknown-loss link rather than a continuous sliding window, use `Wirehair`.
- **Matched-`AVX2` (non-GFNI) short-window decode (`Siamese` / `CauchyCaterpillar`):** On CPUs restricted strictly to `AVX2` without `AVX-512` or `GFNI` where windows stay small (`W <= 192` for `CauchyCaterpillar`, `W <= 1,024` with bursts `<= 255` for `Siamese`), `Siamese` (`9.57 GB/s` at `W = 128, 5%` loss; `5.70 GB/s` at `W = 1,024, 5%`) and `CauchyCaterpillar` (`9.09 GB/s` at `W = 128, 5%`) achieve higher `1T` in-order uniform-loss decode goodput than `AVX2`-only `M2-DEC` (`6.33 GB/s` at `W = 128`; `4.03 GB/s` at `W = 1,024`), whereas matched-`AVX2` Serval leads `W = 1,024` encode (`2.81` vs. `2.08 GB/s`) and `W = 4,096, 5%` decode (`3.10` vs. `2.44 GB/s`). On `AVX-512+GFNI`, Serval leads all measured decode benchmarks across `W = 128..4,096`, emits repairs `2.86x–4.02x` faster than `Siamese` at `W = 128` (`~7.4x` faster than `CauchyCaterpillar` in `competitor_progressive_m2.csv`), and scales to `W = 16,384`.
- **Tight-deadline or pure open-loop `50 ms` video (`Tuned / Time-Paced EW-RS`):** Under pure open-loop `50 ms` playout, Time-Paced EW-RS leads (`47.62%` playable `L0`, `32.42 / 33.08 s/min` ref/display freeze vs. `46.87%`, `32.81 / 33.58 s/min`). At `33.3 ms / 60 ms RTT` (where `RTT > deadline` precludes NACK round trips), Tuned EW-RS achieves the lowest reference-chain freeze (`7.61` vs. `7.71 s/min`, while Serval edges playable `L0%` `89.93%` vs. `89.88%` and display-tick freeze `8.87` vs. `8.97–9.01 s/min`). At `50 ms / 20 ms` and `50 ms / 120 ms` RTT, Serval achieves slightly lower reference-chain freeze (`7.09–7.10` vs. `7.13 s/min` and `10.09` vs. `10.15 s/min`), while Time-Paced EW-RS achieves slightly higher playable `L0%` (`90.77%` vs. `90.68–90.72%` and `85.60%` vs. `85.52–85.55%`) and lower display-tick freeze (`8.19` vs. `8.67–8.69 s/min` and `11.15` vs. `11.24–11.26 s/min`); Serval leads across all three metrics at `100 ms / 60 ms RTT` (`87.75%`, `8.55 / 9.91 s/min`).
- **Mandatory IETF RFC 8681 wire interoperability ([`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec)):** When standards-mandated RFC 8681 packet headers are required, use [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec).
