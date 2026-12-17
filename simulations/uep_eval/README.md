# Reproducible Live-Video UEP & `SERVAL_1.0` Evaluation Harness (`simulations/uep_eval/`)

This directory contains the committed, bit-exact live-video evaluation suite exercising compiled `libserval.so` (`98/98` `SERVAL_1.0` exports) and all Round-3 experimental UEP tracks on real `1920x1080@60fps` bitstreams.

## 1. Real Video Bitstream Suite (`traces/video_traces_suite.json`)

- **Encoders:** `libx264` (`H.264/AVC`), `libx265` (`H.265/HEVC`), and `libsvtav1` (`SVT-AV1 v1.7.0`).
- **Clips (`1` Tune + `8` Held-Out = `9` Clips, `81` Total Streams):**
  - **Tune split (`tune_01_moonwalk` ONLY):** All rate-split parameters ($`\alpha_{\mathrm{mid}}`$, $`\alpha_H`$) are selected strictly on `tune_01_moonwalk` and frozen before touching `eval_01..eval_08`.
  - **Held-out split (`eval_01..eval_08`):** 8 diverse clips spanning live motion, physics rollouts, geometric high-frequency grids, dense particle flows, fur/motion, camera pans, and `60 fps` UI telemetry (`31.18 - 36.73 dB` Y-PSNR, `1.11 - 24.91 Mb/s`).
- **Prediction / Layer Structures:**
  1. **`TL3_0B` (Zero-B-Frame 3-Layer Causal Temporal Hierarchy):** `0` lookahead frames; `IDR`/`L0` ($`t \bmod 4 = 0`$, tier `H`) forms the causal base reference chain, `L1` ($`t \bmod 4 = 2`$, tier `M`) references $`t - 2`$, and `L2` ($`t \bmod 2 = 1`$, tier `L`) is a disposable leaf never referenced by any future frame.
  2. **`IPPP` (Legacy Single-Chain Causal `0`-B-Frame):** Every `P`-frame references $`t - 1`$.
  3. **`IBBP` (Legacy `2`-B-Frame Lookahead GOP):** `I`/`P` anchor frames (`H`) + non-ref `B`-frames (`L`), charged with honest `2`-frame (`33.33 ms`) reorder lookahead latency against playout budget $`\tau`$.

## 2. Strict Equal-Wire-Byte & Honest Metric Accounting

- **Strict Equal Total Wire Ceiling:** Every arm is bounded by the identical total wire byte ceiling
```math
B_{\mathrm{wire,max}} = (1 + \rho_{\mathrm{fec}}) \sum_{i} L_{\mathrm{media}}(i),
```
  with every systematic framing header (`5-10 B`), length prefix, repair header (`12-16 B` + `CRC16`), `16 B` RTCP `NACK` feedback packet, and `NACK` retransmission packet deducted from $`B_{\mathrm{wire,max}}`$.
- **Bit-Exact Payload Verification:** Every recovered packet is verified via `memcmp == 0` against its deterministic source payload (`> 13,500,000` verified recoveries).
- **Unconditional Deadline-Miss & Conjunctive `Gate G`:** Reports unconditional $`\Pr(\text{unrecovered at } \tau)`$ (`mean`, `p95`, `p99`), playable `L0` and `All` frame rates, freeze duration (`ms/min`), and `PLIs/min`.

## 3. Reproduction Commands

```bash
# 1. Re-encode 81 real 1080p60 x264/x265/SVT-AV1 traces (optional; traces are committed)
python3 -B simulations/uep_eval/encode_video_traces.py --workers 9

# 2. Run Milestone-1 compiled-libserval.so baseline suite (B0..B5)
python3 -B simulations/uep_eval/run_uep_eval.py --threads 48 --seeds 8

# 3. Run Milestone-2 full Round-3 experimental tournaments (Tracks M2-A, M2-B, M2-C, M2-D)
python3 -B simulations/uep_eval/run_m2_shootout.py --threads 48 --seeds 8
python3 -B simulations/uep_eval/generate_m2_report.py
```
