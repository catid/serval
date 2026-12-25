# Serval Streaming Competitor Benchmark Baseline Report

Reproducible apples-to-apples streaming competitor measurements captured alongside `serval`.
All payload throughput numbers report effective payload GB/s (`payload_bytes / elapsed_sec`, SI `10^9 B/s`) using median (`p50`) latency across pinned physical cores. Bit-exact `memcmp` verification is enforced per configuration (calibration + post-timer `memcmp` on every timed `copy_staged` decode run for Streaming (`encode_only` rows are non-`ok` `skipped_slow` probes with `verified=0`)).

## 1. Environment & Provenance

| Key | Value |
|---|---|
| `timestamp_utc` | `2026-12-13T14:10:20Z` |
| `hostname` | `work` |
| `cpu_model` | `AMD Ryzen Threadripper 9980X 64-Cores` |
| `cpu_cores` | `128` |
| `kernel` | `Linux 6.8.0-151-generic x86_64` |
| `gxx` | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` |
| `rustc` | `rustc 1.93.0 (254b59607 2026-01-19)` |
| `commit_wirehair` | `c9f3d49` |
| `commit_raptorq` | `3bec775` |
| `commit_fecal` | `8327cce` |
| `commit_siamese` | `e19e75d` |
| `commit_CauchyCaterpillar` | `14b506a` |
| `commit_swif-codec` | `5d86635` |
| `commit_cheetah` | `38dd215` |
| `commit_leopard` | `1f9ef77` |

- **Certification gate (`memcmp` + schema + arithmetic):** PASS (`69` competitor Streaming `ok` rows verified; 0 duplicates; 0 arithmetic mismatches)
- **Row counts:** Streaming = `157` (`69` ok)

## 2. Causal Sliding-Window Streaming

### 1-Core Streaming Throughput, Repair-Emission Jitter & Burst Recovery

| Codec | Copy Mode | W | S | Repair % | Pattern | Param | Status | Enc Mpps | Enc GB/s | Repair p50 / p99 | Dec GB/s | Burst Recov p50 / p99 | Notes |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | burst | 32 | ok | 1.980 | **2.144** | 2.3 us / 2.4 us | **2.672** | 80.7 us / 83.8 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | burst | 32 | ok | 4.569 | **4.948** | 0.6 us / 1.3 us | **3.845** | 54.6 us / 56.9 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | burst | 32 | ok | 0.140 | **0.151** | 35.4 us / 36.4 us | **0.054** | 2674.1 us / 2704.3 us | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | uniform | 5 | ok | 4.134 | **5.293** | 2.4 us / 2.4 us | **9.095** | - |  |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | uniform | 5 | ok | 5.186 | **6.641** | 1.4 us / 1.9 us | **9.568** | - |  |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | uniform | 5 | ok | 0.339 | **0.434** | 36.1 us / 37.3 us | **0.036** | - |  |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 16 | ok | 2.486 | **2.800** | 2.4 us / 2.4 us | **8.603** | 42.3 us / 44.1 us |  |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 16 | ok | 4.766 | **5.369** | 0.9 us / 1.1 us | **10.47** | 31.0 us / 32.6 us |  |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 16 | ok | 0.177 | **0.200** | 35.4 us / 36.5 us | **0.043** | 2826.0 us / 2840.5 us |  |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 32 | ok | 1.678 | **1.629** | 2.3 us / 2.4 us | **2.673** | 80.5 us / 82.5 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 32 | ok | 3.856 | **3.744** | 0.6 us / 1.0 us | **3.824** | 54.6 us / 56.6 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 32 | ok | 0.116 | **0.113** | 35.4 us / 36.4 us | **0.046** | 2709.7 us / 2736.0 us | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | uniform | 15 | ok | 2.062 | **2.322** | 2.4 us / 2.4 us | **3.643** | - |  |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | uniform | 15 | ok | 4.644 | **5.231** | 0.9 us / 1.1 us | **6.042** | - |  |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | uniform | 15 | ok | 0.161 | **0.181** | 35.5 us / 36.5 us | **0.029** | - |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 32 | ok | 3.469 | **4.440** | 3.2 us / 4.0 us | **10.59** | 221.0 us / 225.5 us |  |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 32 | ok | 0.050 | **0.065** | 284.9 us / 286.4 us | **0.007** | 89.53 ms / 89.54 ms |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 256 | ok | 0.018 | **0.019** | 285.2 us / 287.0 us | **0.004** | 293.36 ms / 294.28 ms | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 1024 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | uniform | 5 | ok | 3.200 | **4.096** | 3.2 us / 3.9 us | **5.697** | - |  |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | uniform | 5 | ok | 0.058 | **0.074** | 284.9 us / 287.5 us | **0.009** | - |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 32 | ok | 2.055 | **2.315** | 2.8 us / 3.3 us | **11.00** | 197.7 us / 202.6 us |  |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 32 | ok | 0.023 | **0.026** | 285.2 us / 331.3 us | **0.005** | 53.83 ms / 54.08 ms |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 256 | ok | 0.015 | **0.014** | 285.1 us / 287.0 us | **0.004** | 294.81 ms / 295.10 ms | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | uniform | 15 | ok | 1.842 | **2.075** | 2.8 us / 3.3 us | **2.582** | - |  |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | uniform | 15 | ok | 0.026 | **0.029** | 285.0 us / 286.7 us | **0.006** | - |  |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | burst | 32 | ok | 1.139 | **1.458** | 12.2 us / 13.6 us | **10.81** | 785.7 us / 803.8 us |  |
| `swif` | `encode_only` | 4096 | 1408 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0122,enc_mpps=0.0095,rep_p50_us=1142.9) |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0122,enc_mpps=0.0095,rep_p50_us=1142.9) |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_reference_decoder_timeout_8s;encode_only_measured(enc_gbps=0.0122,enc_mpps=0.0095,rep_p50_us=1142.9) |
| `ccat` | `copy_staged` | 4096 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | uniform | 5 | ok | 1.123 | **1.438** | 12.1 us / 13.7 us | **2.439** | - |  |
| `swif` | `copy_staged` | 4096 | 1408 | 10.0 | uniform | 5 | ok | 0.017 | **0.022** | 1141.5 us / 1144.2 us | **0.002** | - |  |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | burst | 32 | ok | 0.552 | **0.622** | 12.2 us / 16.1 us | **10.41** | 783.2 us / 833.6 us |  |
| `swif` | `encode_only` | 4096 | 1408 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0044,rep_p50_us=1144.5) |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0044,rep_p50_us=1144.5) |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_reference_decoder_timeout_8s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0044,rep_p50_us=1144.5) |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | uniform | 15 | ok | 0.541 | **0.610** | 11.9 us / 13.5 us | **0.917** | - |  |
| `swif` | `copy_staged` | 4096 | 1408 | 25.0 | uniform | 15 | ok | 0.008 | **0.009** | 1143.3 us / 1147.1 us | **0.001** | - |  |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0024,rep_p50_us=4580.8) |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0024,rep_p50_us=4580.8) |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0024,rep_p50_us=4580.8) |
| `ccat` | `copy_staged` | 16384 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 16384 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | SIAMESE_MAX_PACKETS=16000 |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0024,rep_p50_us=4580.8) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4579.3) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4579.3) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4579.3) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4579.3) |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.030 | **1.503** | 110.8 us / 119.8 us | **1.887** | 3919.6 us / 7045.9 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.051 | **2.546** | 32.1 us / 58.3 us | **2.321** | 3011.3 us / 3164.5 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.003 | **0.156** | 1594.6 us / 1600.3 us | **0.106** | 67.97 ms / 68.23 ms | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.074 | **4.424** | 106.4 us / 118.5 us | **6.325** | - |  |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.089 | **5.327** | 52.7 us / 67.8 us | **7.041** | - |  |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.009 | **0.550** | 1598.0 us / 1823.4 us | **0.153** | - |  |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.041 | **2.128** | 109.4 us / 118.6 us | **3.677** | 2736.0 us / 5785.2 us |  |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.053 | **2.786** | 41.2 us / 50.6 us | **3.806** | 2518.4 us / 2570.6 us |  |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.004 | **0.206** | 1593.8 us / 1601.0 us | **0.094** | 58.18 ms / 60.95 ms |  |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.029 | **1.299** | 107.9 us / 111.6 us | **1.955** | 3888.2 us / 6937.0 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.049 | **2.208** | 32.4 us / 48.2 us | **2.359** | 2990.6 us / 3062.9 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.003 | **0.113** | 1594.9 us / 4385.7 us | **0.086** | 70.97 ms / 71.58 ms | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.041 | **2.140** | 110.0 us / 112.5 us | **2.843** | - |  |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.082 | **4.286** | 40.1 us / 47.9 us | **4.762** | - |  |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.004 | **0.217** | 1595.0 us / 1598.2 us | **0.103** | - |  |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 32 | ok | 0.037 | **2.215** | 265.0 us / 294.2 us | **4.194** | 19.51 ms / 22.62 ms |  |
| `swif` | `encode_only` | 1024 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0473,enc_mpps=0.0008,rep_p50_us=13370.5) |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 1024 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0473,enc_mpps=0.0008,rep_p50_us=13370.5) |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 1024 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | uniform | 5 | ok | 0.039 | **2.307** | 275.3 us / 328.2 us | **3.212** | - |  |
| `swif` | `encode_only` | 1024 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0473,enc_mpps=0.0008,rep_p50_us=13370.5) |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 32 | ok | 0.023 | **1.199** | 242.4 us / 260.1 us | **4.395** | 16.69 ms / 18.27 ms |  |
| `swif` | `encode_only` | 1024 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0188,enc_mpps=0.0004,rep_p50_us=13425.2) |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 1024 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0188,enc_mpps=0.0004,rep_p50_us=13425.2) |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | uniform | 15 | ok | 0.023 | **1.193** | 261.2 us / 297.7 us | **1.752** | - |  |
| `swif` | `encode_only` | 1024 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0188,enc_mpps=0.0004,rep_p50_us=13425.2) |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | burst | 32 | ok | 0.012 | **0.714** | 1117.4 us / 1149.6 us | **4.172** | 71.80 ms / 73.30 ms |  |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0119,enc_mpps=0.0002,rep_p50_us=56155.6) |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0119,enc_mpps=0.0002,rep_p50_us=56155.6) |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0119,enc_mpps=0.0002,rep_p50_us=56155.6) |
| `ccat` | `copy_staged` | 4096 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | uniform | 5 | ok | 0.013 | **0.777** | 1118.7 us / 1171.4 us | **1.320** | - |  |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0119,enc_mpps=0.0002,rep_p50_us=56155.6) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | burst | 32 | ok | 0.006 | **0.314** | 1064.7 us / 1113.2 us | **4.264** | 68.71 ms / 73.52 ms |  |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0048,enc_mpps=0.0001,rep_p50_us=56169.2) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0048,enc_mpps=0.0001,rep_p50_us=56169.2) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0048,enc_mpps=0.0001,rep_p50_us=56169.2) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | uniform | 15 | ok | 0.007 | **0.351** | 1062.4 us / 1112.5 us | **0.583** | - |  |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0048,enc_mpps=0.0001,rep_p50_us=56169.2) |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0000,rep_p50_us=219107.1) |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0000,rep_p50_us=219107.1) |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0000,rep_p50_us=219107.1) |
| `ccat` | `copy_staged` | 16384 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 16384 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | SIAMESE_MAX_PACKETS=16000 |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0030,enc_mpps=0.0000,rep_p50_us=219107.1) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221694.2) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221694.2) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221694.2) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221694.2) |

### Streaming Multi-Core Scaling (Multi-Stream across Physical Cores)

| Codec | Threads | Placement | Copy Mode | W | S | Repair % | Aggregate Enc Mpps | Aggregate Enc GB/s | Aggregate Dec GB/s |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `ccat` | 8 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 29.237 | **37.44** | **72.58** |
| `ccat` | 8 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 25.782 | **33.01** | **65.74** |
| `ccat` | 32 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 56.201 | **71.96** | **145.92** |
| `ccat` | 32 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 102.033 | **130.65** | **246.02** |
| `ccat` | 64 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 71.554 | **91.62** | **179.32** |
| `siamese` | 8 | `ccd_spread` | `copy_staged` | 1024 | 1408 | 10.0 | 23.547 | **30.14** | **40.98** |
| `siamese` | 8 | `compact` | `copy_staged` | 1024 | 1408 | 10.0 | 18.287 | **23.41** | **31.32** |
| `siamese` | 32 | `ccd_spread` | `copy_staged` | 1024 | 1408 | 10.0 | 70.760 | **90.58** | **126.16** |
| `siamese` | 32 | `compact` | `copy_staged` | 1024 | 1408 | 10.0 | 61.629 | **78.90** | **101.59** |
| `siamese` | 64 | `compact` | `copy_staged` | 1024 | 1408 | 10.0 | 99.856 | **127.83** | **132.87** |
| `swif` | 8 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 2.516 | **3.221** | **0.178** |
| `swif` | 8 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 2.668 | **3.417** | **0.190** |
| `swif` | 32 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 9.282 | **11.89** | **0.656** |
| `swif` | 32 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 9.265 | **11.86** | **0.658** |
| `swif` | 64 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 17.264 | **22.11** | **1.252** |

