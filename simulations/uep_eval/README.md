# Reproducible `1080p60` Live-Video Priority & SFU Relay Suite (`simulations/uep_eval/`)

This directory contains the live-video trace evaluation harness and the `1` to `16` physical core (`16` warm streams to `512` cold concurrent streams) priority/SFU benchmark driver exercising compiled `libserval.so`.

## 1. Real Video Bitstream Suite (`traces/video_traces_suite.json`)

- **Encoders:** `libx264` (`H.264/AVC`), `libx265` (`H.265/HEVC`), and `libsvtav1` (`SVT-AV1`).
- **Clips (`1` Tune + `8` Held-Out = `9` Clips, `81` Total Trace Files):**
  - **Tune split (`tune_01_moonwalk` ONLY):** Rate-split parameters are tuned exclusively on `tune_01_moonwalk` and frozen before evaluating `eval_01..eval_08`.
  - **Held-out split (`eval_01..eval_08`):** 8 diverse `1080p60` clips spanning live motion, physics rollouts, geometric grids, dense particle flows, fur/motion, camera pans, and UI telemetry (`31.18–36.73 dB` Y-PSNR, `1.11–24.91 Mb/s`). In [`BENCHMARKS.md` §5.1](../../BENCHMARKS.md#51-1080p60-3-layer-live-video-playout-under-strict-125x-chronological-wire-cap), `gop_mode = TL3_0B` evaluates the `24` held-out `TL3_0B` traces (`8` held-out clips $`\times`$ `3` encoders) using exact trace packet byte lengths and frame dependency graphs with deterministic generated payloads (`96` closed-loop cells $`\times`$ `8` seeds = `768` runs/arm; `144` open-loop cells $`\times`$ `8` seeds = `1,152` runs/arm).
- **Temporal Hierarchies:**
  1. **`TL3_0B` (Zero-B-Frame 3-Layer Causal Temporal Hierarchy):** `0` lookahead frames; `IDR`/`L0` ($`t \bmod 4 = 0`$, `SERVAL_HIGH`) forms the causal base reference chain, `L1` ($`t \bmod 4 = 2`$, `SERVAL_MED`) references $`t - 2`$, and `L2` ($`t \bmod 2 = 1`$, `SERVAL_LOW`) is a disposable leaf never referenced by future frames.
  2. **`IPPP` (Single-Chain Causal `0`-B-Frame):** Every `P`-frame references $`t - 1`$.
  3. **`IBBP` (`2`-Frame Reorder-Lookahead GOP):** Models a `2`-frame (`33.33 ms`) reorder lookahead charged against playout deadline $`\tau`$, with `I`/`P` anchor frames (`SERVAL_HIGH`) plus non-reference `B`-frames (`SERVAL_LOW`) where present (`libx264`/`libx265`; `SVT-AV1` traces use `IDR` + `P` frames under the same `2`-frame lookahead charge).

## 2. Strict Chronological Equal-Wire-Byte Accounting

- **Identical Chronological Wire Ceiling:** Every arm is bounded at every emission timestamp $`t`$ by

```math
B_{\mathrm{src}}(t) + B_{\mathrm{rep}}(t) + B_{\mathrm{rtcp\_nack}}(t) + B_{\mathrm{rtcp\_pli}}(t) + B_{\mathrm{retx}}(t) \;\le\; B_{\mathrm{wire,max}}(t) = (1 + \rho_{\mathrm{fec}}) \sum_{i \le t} L_{\mathrm{media}}(i),
```

  deducting every systematic framing byte, length prefix, `CRC-16/CCITT`-protected priority repair header (`20 B` `kUepWireHeaderBytes` in the current unified runtime; `16 B` in the historical `483d87d95b01` trace-shootout artifact `results/r4_stage2_full_shootout_summary.csv`, plus runner repair framing in `serval_uep_eval_runner.cpp`), `16`-byte reverse-path RTCP `NACK` feedback packet ($`B_{\mathrm{rtcp\_nack}}(t)`$), `16`-byte reverse-path RTCP `PLI` keyframe-recovery request ($`B_{\mathrm{rtcp\_pli}}(t)`$), and `NACK` retransmission packet from $`B_{\mathrm{wire,max}}(t)`$ (`wire_ratio <= 1.250000`, `0` overshoots).
- **Payload Verification:** Serval arms verify every reconstructed packet via `memcmp == 0` against ground truth (`libserval_verified_pkts`), while baseline expanding-window Reed–Solomon arms verify recovery in the simulator (`sim_verified_pkts`).

## 3. Reproduction Commands

```bash
# 1. Build library and evaluation binaries from the repository root:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSERVAL_BUILD_UEP_EVAL=ON
cmake --build build --parallel

# 2. Run 1..16-core multi-stream SFU scaling and the 1T and 8T multi-ISA priority sweep:
./build/serval_uep_sfu_bench --out-csv build/r4_stage1_sfu_multistream.csv
./build/serval_uep_sfu_bench --multi-isa-sr-ab build/r4_stage3_multi_isa_sr_ab.csv

# 3. Run the baseline 1080p60 video evaluation driver (writes simulations/uep_eval/results/m1_baselines_raw.csv,
#    routing legacy baseline IDs via serval_uep_eval_runner.cpp's unified fallback;
#    results/r4_stage2_full_shootout_summary.csv is the committed 483d87d95b01 shootout artifact):
python3 -B simulations/uep_eval/run_uep_eval.py --build-dir build --threads 16 --seeds 8

# 4. Regenerate the 2 publication UEP PNG charts in docs/charts/ from committed CSVs (0 warnings):
python3 -B -W error::UserWarning bench/scripts/plot_uep_benchmarks.py
```
