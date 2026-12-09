# Serval Competitor Benchmark Baseline Report

Reproducible apples-to-apples competitor measurements captured before integrating `serval` (`cheetah-rateless`).
All payload throughput numbers report effective payload GB/s (`K * S / elapsed_sec`, SI `10^9 B/s`) using median (`p50`) latency across pinned physical cores, with bit-exact `memcmp` verification on every timed run.

## 1. Environment & Provenance

| Key | Value |
|---|---|
| `timestamp_utc` | `2026-12-09T00:18:40Z` |
| `hostname` | `work` |
| `cpu_model` | `AMD Ryzen Threadripper 9980X 64-Cores` |
| `cpu_cores` | `128` |
| `kernel` | `Linux 6.8.0-151-generic x86_64` |
| `gxx` | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` |
| `rustc` | `rustc 1.93.0 (254b59607 2026-01-19)` |
| `commit_wirehair` | `c9f3d49` |
| `commit_raptorq` | `3bec775` |
| `commit_fecal` | `8327cce` |
| `commit_siamese` | `e19e75d` |
| `commit_CauchyCaterpillar` | `14b506a` |
| `commit_swif-codec` | `5d86635` |
| `commit_cheetah` | `d17904d` |
| `commit_leopard` | `1f9ef77` |

- **Correctness gate (`memcmp` bit-exact):** PASS (100% of executed rows & MC trials verified)
- **Row counts:** Mode 1 = `236` (`178` ok), Monte Carlo = `6`, Mode 2 = `151` (`63` ok), Fixed-Rate = `409` (`378` ok)

## 2. Mode 1 (Block Fountain) — 1-Core Throughput & Capability Limits

### Payload Size S = 1408 B (1 pinned physical core, amortized steady-state)

| Codec | Variant | ISA | K | Loss % | Status | Setup p50 | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Overhead | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 5.0 | ok | 3.6 us | 3.9 us / 4.0 us | **22.89** | 4.8 us / 4.9 us | **18.94** | +0 | E=1 erasures; repairs=1 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 5.0 | ok | 31.1 us | 16.1 us / 20.8 us | **5.589** | 49.9 us / 3088.3 us | **1.806** | +0 | cached SourceBlockEncodingPlan; repairs=1 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 5.0 | ok | 22.3 us | 21.6 us / 23.5 us | **4.173** | 57.6 us / 59.5 us | **1.565** | +0 | reuseOpt steady-state; repairs=1 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 5.0 | ok | 42.7 us | 34.3 us / 38.8 us | **2.629** | 38.9 us / 41.4 us | **2.317** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 50.0 | ok | 3.7 us | 14.3 us / 16.3 us | **6.314** | 38.0 us / 41.0 us | **2.370** | +0 | E=32 erasures; repairs=32 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 50.0 | ok | 31.1 us | 22.2 us / 27.9 us | **4.066** | 55.9 us / 3091.1 us | **1.613** | +0 | cached SourceBlockEncodingPlan; repairs=32 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 50.0 | ok | 19.9 us | 21.5 us / 22.7 us | **4.185** | 52.8 us / 54.1 us | **1.707** | +0 | reuseOpt steady-state; repairs=32 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 50.0 | ok | 34.4 us | 38.1 us / 39.4 us | **2.362** | 44.1 us / 45.4 us | **2.041** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=32 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 99.0 | ok | 3.7 us | 23.8 us / 29.0 us | **3.785** | 121.8 us / 131.0 us | **0.740** | +0 | E=64 erasures; repairs=64 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 99.0 | ok | 31.1 us | 24.2 us / 28.6 us | **3.720** | 78.7 us / 3138.1 us | **1.145** | +0 | cached SourceBlockEncodingPlan; repairs=64 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 99.0 | ok | 19.9 us | 24.7 us / 26.3 us | **3.641** | 54.2 us / 55.6 us | **1.661** | +0 | reuseOpt steady-state; repairs=64 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 99.0 | ok | 35.6 us | 44.8 us / 46.4 us | **2.013** | 44.7 us / 46.2 us | **2.016** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=64 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 5.0 | ok | 53.3 us | 149.7 us / 166.7 us | **9.630** | 258.0 us / 291.2 us | **5.589** | +0 | E=57 erasures; repairs=57 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 5.0 | ok | 684.4 us | 337.1 us / 3506.3 us | **4.277** | 1453.2 us / 5484.9 us | **0.992** | +0 | cached SourceBlockEncodingPlan; repairs=57 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 5.0 | ok | 339.0 us | 338.7 us / 348.0 us | **4.256** | 849.4 us / 888.3 us | **1.697** | +0 | reuseOpt steady-state; repairs=57 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 5.0 | ok | 560.9 us | 555.6 us / 581.2 us | **2.595** | 614.5 us / 667.3 us | **2.346** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=57 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 48.8 us | 946.3 us / 1055.5 us | **1.524** | 8687.2 us / 9048.3 us | **0.166** | +0 | E=507 erasures; repairs=507 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 0.0 us | 951.6 us / 989.6 us | **1.515** | 8679.3 us / 8742.4 us | **0.166** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 684.4 us | 463.4 us / 3718.4 us | **3.111** | 1673.1 us / 5194.4 us | **0.862** | +0 | cached SourceBlockEncodingPlan; repairs=507 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 684.4 us | 453.9 us / 473.5 us | **3.177** | 1275.2 us / 1802.6 us | **1.131** | +0 | aggregate across 1 pinned physical cores |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 342.0 us | 400.0 us / 411.5 us | **3.604** | 920.7 us / 1159.6 us | **1.566** | +0 | reuseOpt steady-state; repairs=507 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 407.6 us / 425.9 us | **3.537** | 899.3 us / 961.5 us | **1.603** | +0 | aggregate across 1 pinned physical cores |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 554.2 us | 621.5 us / 645.9 us | **2.320** | 631.0 us / 666.2 us | **2.285** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=507 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 576.5 us / 621.1 us | **2.501** | 682.5 us / 977.3 us | **2.112** | +0 | aggregate across 1 pinned physical cores |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 99.0 | ok | 48.4 us | 1926.4 us / 2053.7 us | **0.748** | 30.27 ms / 33.12 ms | **0.048** | +0 | E=1018 erasures; repairs=1018 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 99.0 | ok | 684.4 us | 588.4 us / 4109.8 us | **2.450** | 1787.3 us / 5367.5 us | **0.807** | +0 | cached SourceBlockEncodingPlan; repairs=1018 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 99.0 | ok | 343.4 us | 458.0 us / 474.4 us | **3.148** | 930.7 us / 963.2 us | **1.549** | +0 | reuseOpt steady-state; repairs=1018 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 99.0 | ok | 565.6 us | 691.8 us / 721.0 us | **2.084** | 647.3 us / 698.1 us | **2.227** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1018 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 5.0 | ok | 198.1 us | 1813.9 us / 1955.8 us | **3.179** | 3651.5 us / 4144.8 us | **1.579** | +0 | E=198 erasures; repairs=198 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 5.0 | ok | 6118.8 us | 4902.0 us / 6316.6 us | **1.177** | 12.44 ms / 17.29 ms | **0.464** | +0 | cached SourceBlockEncodingPlan; repairs=198 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 5.0 | ok | 1858.6 us | 1893.3 us / 4334.6 us | **3.046** | 4923.5 us / 7378.4 us | **1.171** | +0 | reuseOpt steady-state; repairs=198 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 5.0 | ok | 2275.6 us | 2298.6 us / 2405.4 us | **2.509** | 2691.9 us / 2947.2 us | **2.142** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=198 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 211.9 us | 16.65 ms / 17.54 ms | **0.346** | 177.81 ms / 183.00 ms | **0.032** | +0 | E=2044 erasures; repairs=2044 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 0.0 us | 16.73 ms / 17.03 ms | **0.345** | 179.85 ms / 181.43 ms | **0.032** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 6118.8 us | 5839.1 us / 9273.9 us | **0.988** | 16.14 ms / 18.45 ms | **0.357** | +0 | cached SourceBlockEncodingPlan; repairs=2044 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 6118.8 us | 2035.8 us / 2386.7 us | **2.833** | 6138.2 us / 7324.8 us | **0.940** | +0 | aggregate across 1 pinned physical cores |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 1871.0 us | 2251.3 us / 2410.4 us | **2.562** | 4832.6 us / 7424.0 us | **1.193** | +0 | reuseOpt steady-state; repairs=2044 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 3425.6 us / 7059.4 us | **1.683** | 6680.8 us / 8625.5 us | **0.863** | +0 | aggregate across 1 pinned physical cores |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 2502.3 us | 2489.5 us / 2597.3 us | **2.317** | 2963.2 us / 3219.0 us | **1.946** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2044 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 2957.8 us / 3015.2 us | **1.950** | 3183.8 us / 3416.8 us | **1.811** | +0 | aggregate across 1 pinned physical cores |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 99.0 | ok | 196.7 us | 33.47 ms / 34.72 ms | **0.172** | 777.55 ms / 788.12 ms | **0.007** | +0 | E=4056 erasures; repairs=4056 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 99.0 | ok | 6118.8 us | 8028.5 us / 16.10 ms | **0.718** | 15.86 ms / 21.47 ms | **0.364** | +0 | cached SourceBlockEncodingPlan; repairs=4056 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 99.0 | ok | 1840.0 us | 2595.4 us / 3419.7 us | **2.222** | 4688.9 us / 5602.7 us | **1.230** | +0 | reuseOpt steady-state; repairs=4056 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 99.0 | ok | 2468.3 us | 3211.4 us / 5383.1 us | **1.796** | 3463.7 us / 4534.8 us | **1.665** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=4056 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 5.0 | ok | 833.3 us | 35.08 ms / 74.30 ms | **0.658** | 60.08 ms / 72.08 ms | **0.384** | +0 | E=816 erasures; repairs=816 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 5.0 | ok | 39.48 ms | 39.61 ms / 47.85 ms | **0.583** | 40.78 ms / 125.19 ms | **0.566** | +0 | cached SourceBlockEncodingPlan; repairs=816 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 5.0 | ok | 18.01 ms | 18.17 ms / 29.91 ms | **1.270** | 30.08 ms / 40.68 ms | **0.767** | +0 | reuseOpt steady-state; repairs=816 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 5.0 | ok | 15.09 ms | 16.57 ms / 20.00 ms | **1.392** | 21.11 ms / 27.78 ms | **1.093** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=816 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 50.0 | ok | 894.1 us | 324.52 ms / 420.14 ms | **0.071** | 11685.51 ms / 11685.63 ms | **0.002** | +0 | E=8078 erasures; repairs=8078 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 50.0 | ok | 39.48 ms | 29.49 ms / 43.24 ms | **0.782** | 47.53 ms / 62.23 ms | **0.485** | +0 | cached SourceBlockEncodingPlan; repairs=8078 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 50.0 | ok | 17.27 ms | 19.65 ms / 20.16 ms | **1.174** | 34.05 ms / 38.35 ms | **0.677** | +0 | reuseOpt steady-state; repairs=8078 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 50.0 | ok | 17.13 ms | 17.96 ms / 18.41 ms | **1.284** | 20.94 ms / 21.53 ms | **1.101** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=8078 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=16229 est_work=1842GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 99.0 | ok | 39.48 ms | 23.23 ms / 31.66 ms | **0.993** | 54.38 ms / 60.84 ms | **0.424** | +0 | cached SourceBlockEncodingPlan; repairs=16229 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 99.0 | ok | 17.84 ms | 25.20 ms / 31.91 ms | **0.915** | 32.06 ms / 33.42 ms | **0.720** | +0 | reuseOpt steady-state; repairs=16229 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 99.0 | ok | 15.18 ms | 23.85 ms / 26.62 ms | **0.967** | 21.73 ms / 22.30 ms | **1.062** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=16229 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 5.0 | ok | 8209.2 us | 1215.88 ms / 1239.16 ms | **0.058** | 1530.78 ms / 1537.86 ms | **0.046** | +0 | E=2453 erasures; repairs=2453 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 5.0 | ok | 94.19 ms | 118.88 ms / 136.52 ms | **0.592** | 198.72 ms / 243.71 ms | **0.354** | +0 | cached SourceBlockEncodingPlan; repairs=2453 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 5.0 | ok | 101.81 ms | 93.31 ms / 108.17 ms | **0.754** | 130.98 ms / 142.28 ms | **0.537** | +0 | reuseOpt steady-state; repairs=2453 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 5.0 | ok | 88.63 ms | 84.40 ms / 114.97 ms | **0.834** | 114.79 ms / 145.76 ms | **0.613** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2453 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=24858 est_work=6209GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 50.0 | ok | 94.19 ms | 137.18 ms / 159.08 ms | **0.513** | 238.94 ms / 255.07 ms | **0.295** | +0 | cached SourceBlockEncodingPlan; repairs=24858 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 50.0 | ok | 102.79 ms | 106.89 ms / 112.11 ms | **0.659** | 141.23 ms / 156.02 ms | **0.498** | +0 | reuseOpt steady-state; repairs=24858 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 50.0 | ok | 83.17 ms | 93.36 ms / 112.97 ms | **0.754** | 114.74 ms / 124.69 ms | **0.614** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=24858 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=49498 est_work=44309GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 99.0 | ok | 94.19 ms | 167.98 ms / 179.46 ms | **0.419** | 269.23 ms / 284.59 ms | **0.262** | +0 | cached SourceBlockEncodingPlan; repairs=49498 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 99.0 | ok | 99.58 ms | 116.99 ms / 129.53 ms | **0.602** | 154.90 ms / 161.24 ms | **0.455** | +0 | reuseOpt steady-state; repairs=49498 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 99.0 | ok | 85.55 ms | 109.52 ms / 119.61 ms | **0.643** | 125.57 ms / 135.44 ms | **0.561** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=49498 |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 5.0 | ok | 10.95 ms | 2144.47 ms / 2153.69 ms | **0.043** | 2864.25 ms / 2919.63 ms | **0.032** | +0 | E=3218 erasures; repairs=3218 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 65536 | 5.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 65536 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 65536 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=32671 est_work=13504GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 65536 | 50.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 65536 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 65536 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Fecal 32-bit matrix allocation overflow at E=64889 erasures (AllocatedRows*AllocatedColumns >= 2^32) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 262144 | 5.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=13259 est_work=1636GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 262144 | 5.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 262144 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 262144 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Fecal 32-bit matrix allocation overflow at E=130896 erasures (AllocatedRows*AllocatedColumns >= 2^32) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Fecal 32-bit matrix allocation overflow at E=259521 erasures (AllocatedRows*AllocatedColumns >= 2^32) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |

### Payload Size S = 65536 B (1 pinned physical core, amortized steady-state)

| Codec | Variant | ISA | K | Loss % | Status | Setup p50 | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Overhead | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 5.0 | ok | 183.0 us | 187.5 us / 206.4 us | **22.36** | 175.9 us / 184.6 us | **23.85** | +0 | E=1 erasures; repairs=1 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 5.0 | ok | 31.1 us | 1512.2 us / 1965.8 us | **2.773** | 1790.5 us / 2666.1 us | **2.342** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=1 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 5.0 | ok | 974.9 us | 942.2 us / 955.6 us | **4.452** | 2320.5 us / 2830.9 us | **1.808** | +0 | reuseOpt steady-state; repairs=1 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 5.0 | ok | 1447.7 us | 1533.7 us / 1548.7 us | **2.735** | 1798.7 us / 1823.3 us | **2.332** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 50.0 | ok | 171.0 us | 863.0 us / 898.6 us | **4.860** | 1580.8 us / 1633.9 us | **2.653** | +0 | E=32 erasures; repairs=32 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 50.0 | ok | 31.1 us | 1672.2 us / 1920.1 us | **2.508** | 2163.0 us / 2775.5 us | **1.939** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=32 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 50.0 | ok | 990.9 us | 1077.0 us / 1180.7 us | **3.894** | 2451.4 us / 2495.5 us | **1.711** | +0 | reuseOpt steady-state; repairs=32 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 50.0 | ok | 1434.8 us | 1717.3 us / 1895.2 us | **2.442** | 1935.2 us / 2539.8 us | **2.167** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=32 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 99.0 | ok | 183.3 us | 1552.4 us / 1691.5 us | **2.702** | 4472.2 us / 4491.0 us | **0.938** | +0 | E=64 erasures; repairs=64 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 99.0 | ok | 31.1 us | 2314.3 us / 3057.3 us | **1.812** | 2967.0 us / 3931.2 us | **1.413** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=64 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 99.0 | ok | 964.6 us | 1300.6 us / 1313.1 us | **3.225** | 2613.9 us / 2660.9 us | **1.605** | +0 | reuseOpt steady-state; repairs=64 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 99.0 | ok | 1477.9 us | 1867.9 us / 1884.6 us | **2.245** | 2056.9 us / 2083.1 us | **2.039** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=64 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 5.0 | ok | 4222.2 us | 16.91 ms / 21.98 ms | **3.969** | 23.06 ms / 25.35 ms | **2.910** | +0 | E=57 erasures; repairs=57 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 5.0 | ok | 684.4 us | 88.17 ms / 104.54 ms | **0.761** | 81.85 ms / 86.39 ms | **0.820** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=57 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 5.0 | ok | 35.30 ms | 27.05 ms / 27.59 ms | **2.481** | 56.89 ms / 70.90 ms | **1.180** | +0 | reuseOpt steady-state; repairs=57 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 5.0 | ok | 36.70 ms | 42.79 ms / 54.87 ms | **1.568** | 57.54 ms / 69.06 ms | **1.166** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=57 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 4010.0 us | 111.61 ms / 125.02 ms | **0.601** | 477.64 ms / 497.14 ms | **0.141** | +0 | E=507 erasures; repairs=507 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 0.0 us | 107.73 ms / 127.35 ms | **0.623** | 474.24 ms / 515.92 ms | **0.141** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 684.4 us | 85.75 ms / 98.42 ms | **0.783** | 81.37 ms / 91.65 ms | **0.825** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=507 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 684.4 us | 80.96 ms / 119.38 ms | **0.829** | 84.90 ms / 94.41 ms | **0.790** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); aggregate across 1 cores |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 36.27 ms | 35.17 ms / 39.89 ms | **1.908** | 64.12 ms / 69.57 ms | **1.047** | +0 | reuseOpt steady-state; repairs=507 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 33.97 ms / 38.72 ms | **1.976** | 65.56 ms / 76.14 ms | **1.024** | +0 | aggregate across 1 pinned physical cores |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 40.62 ms | 41.23 ms / 52.77 ms | **1.628** | 63.76 ms / 64.40 ms | **1.052** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=507 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 49.65 ms / 66.49 ms | **1.352** | 60.73 ms / 64.13 ms | **1.105** | +0 | aggregate across 1 pinned physical cores |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 99.0 | ok | 4918.8 us | 201.12 ms / 238.82 ms | **0.334** | 2492.28 ms / 2634.81 ms | **0.027** | +0 | E=1018 erasures; repairs=1018 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 99.0 | ok | 684.4 us | 93.23 ms / 109.34 ms | **0.720** | 92.97 ms / 108.25 ms | **0.722** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=1018 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 99.0 | ok | 36.03 ms | 40.29 ms / 40.69 ms | **1.666** | 62.20 ms / 63.11 ms | **1.079** | +0 | reuseOpt steady-state; repairs=1018 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 99.0 | ok | 34.58 ms | 60.69 ms / 69.70 ms | **1.106** | 67.73 ms / 75.42 ms | **0.991** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1018 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 5.0 | ok | 19.85 ms | 212.06 ms / 233.25 ms | **1.266** | 304.79 ms / 323.07 ms | **0.881** | +0 | E=198 erasures; repairs=198 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 5.0 | ok | 6118.8 us | 364.40 ms / 394.29 ms | **0.737** | 410.94 ms / 437.24 ms | **0.653** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=198 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 5.0 | ok | 164.81 ms | 141.22 ms / 171.45 ms | **1.901** | 244.47 ms / 272.34 ms | **1.098** | +0 | reuseOpt steady-state; repairs=198 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 5.0 | ok | 161.94 ms | 166.65 ms / 219.84 ms | **1.611** | 251.96 ms / 262.06 ms | **1.065** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=198 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 18.26 ms | 2201.13 ms / 2209.59 ms | **0.122** | 13022.52 ms / 13087.59 ms | **0.021** | +0 | E=2044 erasures; repairs=2044 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 0.0 us | 1964.40 ms / 2022.86 ms | **0.137** | 13021.78 ms / 13139.76 ms | **0.021** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 6118.8 us | 400.28 ms / 415.87 ms | **0.670** | 411.64 ms / 434.40 ms | **0.652** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=2044 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 6118.8 us | 381.82 ms / 425.36 ms | **0.703** | 409.71 ms / 442.89 ms | **0.655** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); aggregate across 1 cores |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 183.24 ms | 187.05 ms / 243.01 ms | **1.435** | 277.81 ms / 326.80 ms | **0.966** | +0 | reuseOpt steady-state; repairs=2044 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 360.58 ms / 399.61 ms | **0.745** | 559.72 ms / 582.01 ms | **0.480** | +0 | aggregate across 1 pinned physical cores |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 168.14 ms | 204.18 ms / 221.32 ms | **1.315** | 254.16 ms / 315.99 ms | **1.056** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2044 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 394.03 ms / 448.77 ms | **0.681** | 528.67 ms / 564.34 ms | **0.508** | +0 | aggregate across 1 pinned physical cores |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=4056 est_work=1236GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 99.0 | ok | 6118.8 us | 451.39 ms / 455.90 ms | **0.595** | 422.75 ms / 430.63 ms | **0.635** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=4056 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 99.0 | ok | 157.30 ms | 218.02 ms / 232.85 ms | **1.231** | 301.25 ms / 320.30 ms | **0.891** | +0 | reuseOpt steady-state; repairs=4056 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 99.0 | ok | 151.04 ms | 251.95 ms / 267.74 ms | **1.065** | 298.52 ms / 313.11 ms | **0.899** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=4056 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 5.0 | ok | 76.53 ms | 3392.18 ms / 3461.26 ms | **0.317** | 4900.70 ms / 4978.13 ms | **0.219** | +0 | E=816 erasures; repairs=816 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 5.0 | ok | 39.48 ms | 1716.47 ms / 1756.77 ms | **0.625** | 1709.52 ms / 1769.16 ms | **0.628** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=816 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 5.0 | ok | 750.27 ms | 690.18 ms / 728.27 ms | **1.556** | 1118.25 ms / 1118.63 ms | **0.960** | +0 | reuseOpt steady-state; repairs=816 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 5.0 | ok | 627.57 ms | 661.41 ms / 720.75 ms | **1.623** | 907.86 ms / 996.83 ms | **1.183** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=816 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=8078 est_work=5536GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 50.0 | ok | 39.48 ms | 1861.46 ms / 1869.07 ms | **0.577** | 1820.93 ms / 1890.35 ms | **0.590** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=8078 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 50.0 | ok | 751.41 ms | 795.88 ms / 830.83 ms | **1.349** | 1149.00 ms / 1259.51 ms | **0.934** | +0 | reuseOpt steady-state; repairs=8078 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 50.0 | ok | 620.05 ms | 798.35 ms / 824.13 ms | **1.345** | 1063.33 ms / 1092.54 ms | **1.010** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=8078 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=16229 est_work=20864GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 99.0 | ok | 39.48 ms | 1997.82 ms / 2021.25 ms | **0.537** | 2010.03 ms / 2068.55 ms | **0.534** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=16229 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 99.0 | ok | 762.03 ms | 929.77 ms / 964.31 ms | **1.155** | 1258.28 ms / 1281.33 ms | **0.853** | +0 | reuseOpt steady-state; repairs=16229 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 99.0 | ok | 632.52 ms | 942.99 ms / 961.18 ms | **1.139** | 1040.00 ms / 1176.37 ms | **1.032** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=16229 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 5.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=2453 est_work=1404GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 5.0 | ok | 94.19 ms | 5447.71 ms / 5595.05 ms | **0.601** | 5911.93 ms / 5963.57 ms | **0.554** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=2453 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 5.0 | ok | 2660.57 ms | 2318.74 ms / 2395.72 ms | **1.413** | 3777.91 ms / 3800.69 ms | **0.867** | +0 | reuseOpt steady-state; repairs=2453 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 5.0 | ok | 2506.72 ms | 2534.84 ms / 2535.27 ms | **1.293** | 3490.52 ms / 3580.22 ms | **0.939** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2453 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=24858 est_work=55798GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 50.0 | ok | 94.19 ms | 6122.71 ms / 6156.99 ms | **0.535** | 6062.58 ms / 6219.91 ms | **0.540** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=24858 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 50.0 | ok | 2723.17 ms | 2766.94 ms / 2808.43 ms | **1.184** | 4110.51 ms / 4156.69 ms | **0.797** | +0 | reuseOpt steady-state; repairs=24858 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 50.0 | ok | 2516.67 ms | 3024.04 ms / 3027.18 ms | **1.084** | 3695.55 ms / 3792.65 ms | **0.887** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=24858 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=49498 est_work=221265GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 99.0 | ok | 94.19 ms | 6437.72 ms / 6481.27 ms | **0.509** | 6703.46 ms / 6820.00 ms | **0.489** | +0 | RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=49498 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 99.0 | ok | 2707.11 ms | 3400.04 ms / 3401.23 ms | **0.964** | 4527.82 ms / 4588.08 ms | **0.724** | +0 | reuseOpt steady-state; repairs=49498 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 99.0 | ok | 2387.20 ms | 3534.31 ms / 3580.40 ms | **0.927** | 4049.40 ms / 4130.06 ms | **0.809** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=49498 |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 5.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=3218 est_work=2417GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 65536 | 5.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 65536 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 65536 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=32671 est_work=99117GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 65536 | 50.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 65536 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 65536 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Fecal 32-bit matrix allocation overflow at E=64889 erasures (AllocatedRows*AllocatedColumns >= 2^32) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 65536 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 262144 | 5.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=13259 est_work=40772GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 262144 | 5.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 262144 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 262144 | 5.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Fecal 32-bit matrix allocation overflow at E=130896 erasures (AllocatedRows*AllocatedColumns >= 2^32) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 262144 | 50.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `fecal` | `fecal_siamese_block` | `avx2` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Fecal 32-bit matrix allocation overflow at E=259521 erasures (AllocatedRows*AllocatedColumns >= 2^32) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | RFC 6330 / cberner/raptorq max K = 56403 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V1 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 262144 | 99.0 | `unsupported_K` | - | - | - | - | - | - | Wirehair V2 supports 2 <= K <= 64000 (CAT_WIREHAIR_MAX_N) |

### Horizon-Free Check (`max_packet_id > 1,000,000`)

| Codec | Variant | K | S | Start ID | Status | Enc GB/s | Dec GB/s | Overhead | Notes |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `wirehair` | `wirehair_v1_reuse` | 1024 | 1408 | 1000000 | `ok` | 3.097 | 1.540 | +0 | reuseOpt steady-state; repairs=1024 |
| `wirehair` | `wirehair_v2_borrowed` | 1024 | 1408 | 1000000 | `ok` | 2.046 | 2.142 | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1024 |
| `raptorq` | `cberner_raptorq_plan` | 1024 | 1408 | 1000000 | `ok` | 2.706 | 1.139 | +0 | cached SourceBlockEncodingPlan; repairs=1024 |
| `fecal` | `fecal_siamese_block` | 1024 | 1408 | 1000000 | `ok` | 0.783 | 0.048 | +0 | E=1024 erasures; repairs=1024 |

### Mode 1 Multi-Core Scaling (Multi-Stream across Physical Cores)

| Codec | Variant | Threads | K | S | Loss % | Aggregate Enc GB/s | Aggregate Dec GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `fecal` | `fecal_siamese_block` | 1 | 1024 | 1408 | 50.0 | **1.515** | **0.166** |
| `fecal` | `fecal_siamese_block` | 8 | 1024 | 1408 | 50.0 | **7.619** | **0.885** |
| `fecal` | `fecal_siamese_block` | 32 | 1024 | 1408 | 50.0 | **26.83** | **3.561** |
| `fecal` | `fecal_siamese_block` | 64 | 1024 | 1408 | 50.0 | **34.49** | **3.629** |
| `fecal` | `fecal_siamese_block` | 1 | 1024 | 65536 | 50.0 | **0.623** | **0.141** |
| `fecal` | `fecal_siamese_block` | 8 | 1024 | 65536 | 50.0 | **0.685** | **0.127** |
| `fecal` | `fecal_siamese_block` | 32 | 1024 | 65536 | 50.0 | **1.974** | **0.300** |
| `fecal` | `fecal_siamese_block` | 64 | 1024 | 65536 | 50.0 | **2.127** | **0.298** |
| `fecal` | `fecal_siamese_block` | 1 | 4096 | 1408 | 50.0 | **0.345** | **0.032** |
| `fecal` | `fecal_siamese_block` | 8 | 4096 | 1408 | 50.0 | **0.622** | **0.174** |
| `fecal` | `fecal_siamese_block` | 32 | 4096 | 1408 | 50.0 | **1.761** | **0.626** |
| `fecal` | `fecal_siamese_block` | 64 | 4096 | 1408 | 50.0 | **2.536** | **0.706** |
| `fecal` | `fecal_siamese_block` | 1 | 4096 | 65536 | 50.0 | **0.137** | **0.021** |
| `fecal` | `fecal_siamese_block` | 8 | 4096 | 65536 | 50.0 | **0.176** | **0.026** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 1024 | 1408 | 50.0 | **3.177** | **1.131** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 1024 | 1408 | 50.0 | **11.23** | **3.515** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 1024 | 1408 | 50.0 | **39.07** | **11.38** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 1024 | 1408 | 50.0 | **49.41** | **16.40** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 1024 | 65536 | 50.0 | **0.829** | **0.790** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 1024 | 65536 | 50.0 | **1.280** | **1.260** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 1024 | 65536 | 50.0 | **2.573** | **2.635** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 1024 | 65536 | 50.0 | **2.844** | **2.826** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 4096 | 1408 | 50.0 | **2.833** | **0.940** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 4096 | 1408 | 50.0 | **2.672** | **1.662** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 4096 | 1408 | 50.0 | **7.567** | **4.279** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 4096 | 1408 | 50.0 | **9.540** | **5.146** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 4096 | 65536 | 50.0 | **0.703** | **0.655** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 4096 | 65536 | 50.0 | **1.027** | **1.016** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 4096 | 65536 | 50.0 | **2.376** | **2.321** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 4096 | 65536 | 50.0 | **2.677** | **2.414** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 1024 | 1408 | 50.0 | **3.537** | **1.603** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 1024 | 1408 | 50.0 | **12.77** | **5.741** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 1024 | 1408 | 50.0 | **54.23** | **22.20** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 1024 | 1408 | 50.0 | **100.13** | **34.58** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 1024 | 65536 | 50.0 | **1.976** | **1.024** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 1024 | 65536 | 50.0 | **2.152** | **1.789** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 1024 | 65536 | 50.0 | **5.504** | **4.735** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 1024 | 65536 | 50.0 | **5.451** | **4.846** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 4096 | 1408 | 50.0 | **1.683** | **0.863** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 4096 | 1408 | 50.0 | **4.218** | **2.812** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 4096 | 1408 | 50.0 | **11.82** | **7.870** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 4096 | 1408 | 50.0 | **12.88** | **8.246** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 4096 | 65536 | 50.0 | **0.745** | **0.480** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 4096 | 65536 | 50.0 | **1.571** | **1.421** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 4096 | 65536 | 50.0 | **4.398** | **3.746** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 4096 | 65536 | 50.0 | **4.832** | **4.201** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 1024 | 1408 | 50.0 | **2.501** | **2.112** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 1024 | 1408 | 50.0 | **9.705** | **6.035** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 1024 | 1408 | 50.0 | **37.51** | **22.30** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 1024 | 1408 | 50.0 | **65.69** | **30.58** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 1024 | 65536 | 50.0 | **1.352** | **1.105** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 1024 | 65536 | 50.0 | **1.813** | **1.618** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 1024 | 65536 | 50.0 | **4.895** | **3.898** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 1024 | 65536 | 50.0 | **5.552** | **4.236** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 4096 | 1408 | 50.0 | **1.950** | **1.811** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 4096 | 1408 | 50.0 | **3.525** | **2.545** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 4096 | 1408 | 50.0 | **9.982** | **6.881** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 4096 | 1408 | 50.0 | **11.54** | **7.752** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 4096 | 65536 | 50.0 | **0.681** | **0.508** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 4096 | 65536 | 50.0 | **1.533** | **1.348** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 4096 | 65536 | 50.0 | **3.910** | **3.598** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 4096 | 65536 | 50.0 | **4.934** | **4.059** |

## 3. Mode 1 — 10,000-Trial Monte Carlo Reception Overhead (vs Exact MDS `0.000%`)

| Codec | Variant | K | S | Loss % | Trials | Fail @ K | Fail @ K+1 | Fail @ K+2 | Max Overhead | Mean Overhead | Verified |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wirehair` | `wirehair_v1_reuse` | 64 | 1408 | 50.0 | 10000 | 156 (1.5600%) | 5 (0.0500%) | 2 (0.0200%) | +6 | +0.01660 | 10000/10000 |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 1408 | 50.0 | 10000 | 40 (0.4000%) | 0 (0.0000%) | 0 (0.0000%) | +1 | +0.00400 | 10000/10000 |
| `wirehair` | `wirehair_v1_reuse` | 1024 | 1408 | 50.0 | 10000 | 194 (1.9400%) | 5 (0.0500%) | 1 (0.0100%) | +109 | +0.03060 | 10000/10000 |
| `wirehair` | `wirehair_v2_borrowed` | 1024 | 1408 | 50.0 | 10000 | 36 (0.3600%) | 0 (0.0000%) | 0 (0.0000%) | +1 | +0.00360 | 10000/10000 |
| `raptorq` | `cberner_raptorq_plan` | 64 | 1408 | 50.0 | 10000 | 43 (0.4300%) | 0 (0.0000%) | 0 (0.0000%) | +1 | +0.00430 | 10000/10000 |
| `raptorq` | `cberner_raptorq_plan` | 1024 | 1408 | 50.0 | 10000 | 51 (0.5100%) | 0 (0.0000%) | 0 (0.0000%) | +1 | +0.00510 | 10000/10000 |

## 4. Mode 2 (Causal Sliding-Window Streaming)

### 1-Core Streaming Throughput, Repair-Emission Jitter & Burst Recovery

| Codec | W | S | Repair % | Pattern | Param | Status | Enc Mpps | Enc GB/s | Repair p50 / p99 | Dec GB/s | Burst Recov p50 / p99 | Notes |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| `ccat` | 128 | 1408 | 10.0 | burst | 32 | ok | 1.948 | **2.110** | 2.4 us / 2.4 us | **2.660** | 80.9 us / 82.2 us | burst_tail_repairs_at_window_W |
| `siamese` | 128 | 1408 | 10.0 | burst | 32 | ok | 4.520 | **4.895** | 0.6 us / 1.3 us | **3.695** | 57.0 us / 60.9 us | burst_tail_repairs_at_window_W |
| `swif` | 128 | 1408 | 10.0 | burst | 32 | ok | 0.139 | **0.150** | 35.6 us / 36.7 us | **0.052** | 2755.3 us / 2772.5 us | burst_tail_repairs_at_window_W |
| `ccat` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 1408 | 10.0 | uniform | 5 | ok | 4.102 | **5.253** | 2.4 us / 2.4 us | **9.364** | - |  |
| `siamese` | 128 | 1408 | 10.0 | uniform | 5 | ok | 5.888 | **7.540** | 1.3 us / 1.7 us | **9.640** | - |  |
| `swif` | 128 | 1408 | 10.0 | uniform | 5 | ok | 0.349 | **0.446** | 35.7 us / 39.5 us | **0.035** | - |  |
| `ccat` | 128 | 1408 | 25.0 | burst | 16 | ok | 2.345 | **2.642** | 2.5 us / 2.5 us | **8.563** | 42.4 us / 43.6 us |  |
| `siamese` | 128 | 1408 | 25.0 | burst | 16 | ok | 4.716 | **5.312** | 0.9 us / 1.1 us | **10.43** | 31.0 us / 32.4 us |  |
| `swif` | 128 | 1408 | 25.0 | burst | 16 | ok | 0.176 | **0.198** | 35.6 us / 37.1 us | **0.042** | 2876.7 us / 2911.2 us |  |
| `ccat` | 128 | 1408 | 25.0 | burst | 32 | ok | 1.655 | **1.607** | 2.4 us / 2.4 us | **2.627** | 81.7 us / 83.0 us | burst_tail_repairs_at_window_W |
| `siamese` | 128 | 1408 | 25.0 | burst | 32 | ok | 3.791 | **3.681** | 0.6 us / 1.1 us | **3.840** | 54.4 us / 56.6 us | burst_tail_repairs_at_window_W |
| `swif` | 128 | 1408 | 25.0 | burst | 32 | ok | 0.115 | **0.112** | 35.6 us / 37.7 us | **0.045** | 2734.3 us / 3122.8 us | burst_tail_repairs_at_window_W |
| `ccat` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 1408 | 25.0 | uniform | 15 | ok | 2.063 | **2.323** | 2.4 us / 2.4 us | **3.621** | - |  |
| `siamese` | 128 | 1408 | 25.0 | uniform | 15 | ok | 4.592 | **5.173** | 0.9 us / 1.1 us | **6.056** | - |  |
| `swif` | 128 | 1408 | 25.0 | uniform | 15 | ok | 0.159 | **0.179** | 35.6 us / 37.5 us | **0.028** | - |  |
| `siamese` | 1024 | 1408 | 10.0 | burst | 32 | ok | 3.409 | **4.363** | 3.3 us / 4.0 us | **10.30** | 228.4 us / 239.7 us |  |
| `swif` | 1024 | 1408 | 10.0 | burst | 32 | ok | 0.050 | **0.064** | 285.7 us / 289.5 us | **0.006** | 90.06 ms / 90.79 ms |  |
| `siamese` | 1024 | 1408 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 1024 | 1408 | 10.0 | burst | 256 | ok | 0.017 | **0.019** | 286.6 us / 289.8 us | **0.004** | 292.60 ms / 295.08 ms | burst_tail_repairs_at_window_W |
| `siamese` | 1024 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 1024 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 1024 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | 1024 | 1408 | 10.0 | uniform | 5 | ok | 3.244 | **4.153** | 3.2 us / 3.9 us | **5.513** | - |  |
| `swif` | 1024 | 1408 | 10.0 | uniform | 5 | ok | 0.058 | **0.074** | 286.4 us / 288.8 us | **0.009** | - |  |
| `siamese` | 1024 | 1408 | 25.0 | burst | 32 | ok | 1.968 | **2.216** | 2.9 us / 3.3 us | **10.68** | 203.7 us / 209.2 us |  |
| `swif` | 1024 | 1408 | 25.0 | burst | 32 | ok | 0.023 | **0.026** | 285.8 us / 289.5 us | **0.005** | 53.76 ms / 54.13 ms |  |
| `siamese` | 1024 | 1408 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 1024 | 1408 | 25.0 | burst | 256 | ok | 0.014 | **0.014** | 285.6 us / 292.7 us | **0.004** | 292.14 ms / 300.77 ms | burst_tail_repairs_at_window_W |
| `siamese` | 1024 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 1024 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 1024 | 1408 | 25.0 | uniform | 15 | ok | 1.790 | **2.017** | 2.8 us / 3.3 us | **2.375** | - |  |
| `swif` | 1024 | 1408 | 25.0 | uniform | 15 | ok | 0.026 | **0.029** | 286.4 us / 292.1 us | **0.006** | - |  |
| `siamese` | 4096 | 1408 | 10.0 | burst | 32 | ok | 0.969 | **1.240** | 13.5 us / 15.8 us | **6.904** | 861.1 us / 980.8 us |  |
| `swif` | 4096 | 1408 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0118,enc_mpps=0.0093,rep_p50_us=1184.3) |
| `siamese` | 4096 | 1408 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 1408 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0118,enc_mpps=0.0093,rep_p50_us=1184.3) |
| `siamese` | 4096 | 1408 | 10.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 1408 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_reference_decoder_timeout_8s;encode_only_measured(enc_gbps=0.0118,enc_mpps=0.0093,rep_p50_us=1184.3) |
| `ccat` | 4096 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | 4096 | 1408 | 10.0 | uniform | 5 | ok | 0.965 | **1.235** | 12.4 us / 15.4 us | **1.901** | - |  |
| `swif` | 4096 | 1408 | 10.0 | uniform | 5 | ok | 0.011 | **0.015** | 1157.9 us / 4324.4 us | **0.002** | - |  |
| `siamese` | 4096 | 1408 | 25.0 | burst | 32 | ok | 0.543 | **0.612** | 11.7 us / 13.0 us | **10.04** | 819.4 us / 837.7 us |  |
| `swif` | 4096 | 1408 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0043,rep_p50_us=1149.1) |
| `siamese` | 4096 | 1408 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 1408 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0043,rep_p50_us=1149.1) |
| `siamese` | 4096 | 1408 | 25.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 1408 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_reference_decoder_timeout_8s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0043,rep_p50_us=1149.1) |
| `siamese` | 4096 | 1408 | 25.0 | uniform | 15 | ok | 0.511 | **0.576** | 11.8 us / 13.3 us | **0.827** | - |  |
| `swif` | 4096 | 1408 | 25.0 | uniform | 15 | ok | 0.008 | **0.009** | 1149.4 us / 1163.9 us | **0.001** | - |  |
| `swif` | 16384 | 1408 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0021,enc_mpps=0.0017,rep_p50_us=6416.0) |
| `swif` | 16384 | 1408 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0021,enc_mpps=0.0017,rep_p50_us=6416.0) |
| `swif` | 16384 | 1408 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0021,enc_mpps=0.0017,rep_p50_us=6416.0) |
| `ccat` | 16384 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | 16384 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | SIAMESE_MAX_PACKETS=16000 |
| `swif` | 16384 | 1408 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0021,enc_mpps=0.0017,rep_p50_us=6416.0) |
| `swif` | 16384 | 1408 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0007,enc_mpps=0.0006,rep_p50_us=7782.6) |
| `swif` | 16384 | 1408 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0007,enc_mpps=0.0006,rep_p50_us=7782.6) |
| `swif` | 16384 | 1408 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0007,enc_mpps=0.0006,rep_p50_us=7782.6) |
| `swif` | 16384 | 1408 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0007,enc_mpps=0.0006,rep_p50_us=7782.6) |
| `ccat` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.027 | **1.367** | 112.9 us / 144.5 us | **1.754** | 4059.7 us / 4453.7 us | burst_tail_repairs_at_window_W |
| `siamese` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.043 | **2.169** | 32.8 us / 64.1 us | **1.816** | 3582.0 us / 3928.3 us | burst_tail_repairs_at_window_W |
| `swif` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.003 | **0.146** | 1610.8 us / 1635.4 us | **0.098** | 75.58 ms / 83.70 ms | burst_tail_repairs_at_window_W |
| `ccat` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.072 | **4.312** | 114.8 us / 130.1 us | **4.984** | - |  |
| `siamese` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.084 | **4.981** | 63.1 us / 90.2 us | **5.574** | - |  |
| `swif` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.009 | **0.512** | 2172.1 us / 2748.7 us | **0.145** | - |  |
| `ccat` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.036 | **1.865** | 113.9 us / 140.8 us | **3.106** | 3103.5 us / 3230.8 us |  |
| `siamese` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.046 | **2.430** | 44.2 us / 53.6 us | **3.073** | 3051.2 us / 3862.5 us |  |
| `swif` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.004 | **0.189** | 1709.8 us / 1897.1 us | **0.067** | 79.22 ms / 89.64 ms |  |
| `ccat` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.025 | **1.126** | 114.6 us / 138.8 us | **1.701** | 4170.1 us / 5084.0 us | burst_tail_repairs_at_window_W |
| `siamese` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.042 | **1.875** | 35.3 us / 55.4 us | **1.918** | 3444.5 us / 3803.0 us | burst_tail_repairs_at_window_W |
| `swif` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.002 | **0.110** | 1737.8 us / 1996.2 us | **0.080** | 77.01 ms / 80.44 ms | burst_tail_repairs_at_window_W |
| `ccat` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.039 | **2.039** | 113.8 us / 141.8 us | **2.216** | - |  |
| `siamese` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.065 | **3.386** | 48.2 us / 62.1 us | **3.957** | - |  |
| `swif` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.004 | **0.212** | 1723.1 us / 1987.0 us | **0.090** | - |  |
| `siamese` | 1024 | 65536 | 10.0 | burst | 32 | ok | 0.031 | **1.869** | 313.2 us / 370.1 us | **3.298** | 24.02 ms / 27.91 ms |  |
| `swif` | 1024 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0477,enc_mpps=0.0008,rep_p50_us=13602.2) |
| `siamese` | 1024 | 65536 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 1024 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0477,enc_mpps=0.0008,rep_p50_us=13602.2) |
| `siamese` | 1024 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 1024 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | 1024 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | 1024 | 65536 | 10.0 | uniform | 5 | ok | 0.034 | **1.996** | 345.8 us / 454.5 us | **2.470** | - |  |
| `swif` | 1024 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0477,enc_mpps=0.0008,rep_p50_us=13602.2) |
| `siamese` | 1024 | 65536 | 25.0 | burst | 32 | ok | 0.018 | **0.940** | 328.4 us / 395.2 us | **3.338** | 23.34 ms / 31.34 ms |  |
| `swif` | 1024 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0186,enc_mpps=0.0004,rep_p50_us=13827.4) |
| `siamese` | 1024 | 65536 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 1024 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0186,enc_mpps=0.0004,rep_p50_us=13827.4) |
| `siamese` | 1024 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | 1024 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | 1024 | 65536 | 25.0 | uniform | 15 | ok | 0.020 | **1.048** | 253.0 us / 284.7 us | **1.401** | - |  |
| `swif` | 1024 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0186,enc_mpps=0.0004,rep_p50_us=13827.4) |
| `siamese` | 4096 | 65536 | 10.0 | burst | 32 | ok | 0.008 | **0.460** | 1748.6 us / 2009.2 us | **2.757** | 110.10 ms / 144.89 ms |  |
| `swif` | 4096 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0116,enc_mpps=0.0002,rep_p50_us=56201.8) |
| `siamese` | 4096 | 65536 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0116,enc_mpps=0.0002,rep_p50_us=56201.8) |
| `siamese` | 4096 | 65536 | 10.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 65536 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0116,enc_mpps=0.0002,rep_p50_us=56201.8) |
| `ccat` | 4096 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | 4096 | 65536 | 10.0 | uniform | 5 | ok | 0.005 | **0.324** | 1406.8 us / 1723.6 us | **1.100** | - |  |
| `swif` | 4096 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0116,enc_mpps=0.0002,rep_p50_us=56201.8) |
| `siamese` | 4096 | 65536 | 25.0 | burst | 32 | ok | 0.004 | **0.219** | 1142.2 us / 1238.3 us | **4.087** | 70.68 ms / 95.80 ms |  |
| `swif` | 4096 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0047,enc_mpps=0.0001,rep_p50_us=56278.8) |
| `siamese` | 4096 | 65536 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0047,enc_mpps=0.0001,rep_p50_us=56278.8) |
| `siamese` | 4096 | 65536 | 25.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | 4096 | 65536 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0047,enc_mpps=0.0001,rep_p50_us=56278.8) |
| `siamese` | 4096 | 65536 | 25.0 | uniform | 15 | ok | 0.005 | **0.287** | 1737.4 us / 3421.9 us | **0.411** | - |  |
| `swif` | 4096 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0047,enc_mpps=0.0001,rep_p50_us=56278.8) |
| `swif` | 16384 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0029,enc_mpps=0.0000,rep_p50_us=223406.6) |
| `swif` | 16384 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0029,enc_mpps=0.0000,rep_p50_us=223406.6) |
| `swif` | 16384 | 65536 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0029,enc_mpps=0.0000,rep_p50_us=223406.6) |
| `ccat` | 16384 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | 16384 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | SIAMESE_MAX_PACKETS=16000 |
| `swif` | 16384 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0029,enc_mpps=0.0000,rep_p50_us=223406.6) |
| `swif` | 16384 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221246.8) |
| `swif` | 16384 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221246.8) |
| `swif` | 16384 | 65536 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221246.8) |
| `swif` | 16384 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=221246.8) |

### Mode 2 Multi-Core Scaling (Multi-Stream across Physical Cores)

| Codec | Threads | W | S | Repair % | Aggregate Enc Mpps | Aggregate Enc GB/s | Aggregate Dec GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ccat` | 8 | 128 | 1408 | 10.0 | 9.672 | **12.38** | **15.38** |
| `ccat` | 32 | 128 | 1408 | 10.0 | 7.267 | **9.305** | **80.87** |
| `ccat` | 64 | 128 | 1408 | 10.0 | 110.864 | **141.96** | **298.57** |
| `siamese` | 8 | 1024 | 1408 | 10.0 | 3.272 | **4.189** | **21.18** |
| `siamese` | 32 | 1024 | 1408 | 10.0 | 50.910 | **65.17** | **80.91** |
| `siamese` | 64 | 1024 | 1408 | 10.0 | 92.314 | **118.18** | **130.07** |
| `swif` | 8 | 128 | 1408 | 10.0 | 1.398 | **1.790** | **0.125** |
| `swif` | 32 | 128 | 1408 | 10.0 | 5.550 | **7.107** | **0.446** |
| `swif` | 64 | 128 | 1408 | 10.0 | 10.032 | **12.85** | **0.826** |

## 5. Fixed-Rate MDS Ceiling Baselines ("Rateless Tax" Sanity Check)

### 1-Core Fixed-Rate MDS Ceiling — S = 1408 B

| Codec | Variant | ISA | K | R | Status | Setup | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 6 | ok | 274.6 us | 1.1 us / 1.1 us | **85.74** | 2.5 us / 2.7 us | **35.84** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=24000;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 6 | ok | 487.7 us | 1.0 us / 1.1 us | **91.22** | 2.2 us / 2.3 us | **40.11** | engine=Regime1_LCH_GF256;ws_bytes=24000;enc_inner_reps=512;dec_inner_reps=288;enc_samples=494;dec_samples=387;orig=private |
| `cheetah` | `avx2` | `AVX2` | 64 | 6 | ok | 2.3 us | 3.7 us / 4.2 us | **24.32** | 5.8 us / 6.6 us | **15.60** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=27328;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 275.7 us | 1.5 us / 2.0 us | **62.06** | 3.5 us / 4.0 us | **25.78** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=24000;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 618.0 us | 1.3 us / 1.5 us | **69.34** | 3.2 us / 3.2 us | **28.48** | engine=Regime1_LCH_GF256;ws_bytes=24000;enc_inner_reps=512;dec_inner_reps=260;enc_samples=370;dec_samples=304;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 3.5 us | 2.3 us / 2.3 us | **39.28** | 4.8 us / 4.9 us | **18.75** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.90;plan_setup_us=2.62;oneshot_dec_p50_us=7.04;scratch_bytes=34368;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 20.0 us | 2.3 us / 2.4 us | **39.06** | 4.8 us / 4.9 us | **18.62** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=34368;enc_inner_reps=512;dec_inner_reps=117;enc_samples=212;dec_samples=442;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 6 | ok | 2.2 us | 2.2 us / 2.2 us | **41.66** | 4.7 us / 4.8 us | **19.31** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.34;plan_setup_us=1.90;oneshot_dec_p50_us=6.98;scratch_bytes=34368;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 2.3 us | 1.8 us / 1.9 us | **49.46** | 4.1 us / 4.2 us | **22.05** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.35;plan_setup_us=1.92;oneshot_dec_p50_us=6.37;scratch_bytes=34368;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 15.4 us | 1.8 us / 2.1 us | **48.86** | 4.1 us / 4.6 us | **22.03** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=34368;enc_inner_reps=512;dec_inner_reps=189;enc_samples=262;dec_samples=312;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 64 | ok | 292.5 us | 3.6 us / 3.7 us | **25.28** | 4.0 us / 4.8 us | **22.78** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=182784;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 64 | ok | 487.6 us | 3.3 us / 3.6 us | **27.33** | 3.6 us / 3.7 us | **24.72** | engine=Regime1_LCH_GF256;ws_bytes=182784;enc_inner_reps=501;dec_inner_reps=189;enc_samples=150;dec_samples=363;orig=private |
| `cheetah` | `avx2` | `AVX2` | 64 | 64 | ok | 1.6 us | 9.7 us / 10.6 us | **9.276** | 11.3 us / 13.6 us | **7.977** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=185472;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 285.5 us | 4.6 us / 5.1 us | **19.61** | 5.1 us / 5.2 us | **17.64** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=182784;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 859.0 us | 4.4 us / 5.2 us | **20.25** | 4.5 us / 4.6 us | **19.87** | engine=Regime1_LCH_GF256;ws_bytes=182784;enc_inner_reps=210;dec_inner_reps=184;enc_samples=264;dec_samples=301;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 8.6 us | 7.1 us / 7.2 us | **12.76** | 10.5 us / 10.8 us | **8.594** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=7.75;plan_setup_us=0.84;oneshot_dec_p50_us=11.48;scratch_bytes=185344;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 22.4 us | 7.3 us / 8.2 us | **12.37** | 9.8 us / 10.9 us | **9.200** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=185344;enc_inner_reps=229;dec_inner_reps=121;enc_samples=148;dec_samples=209;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 64 | ok | 1.1 us | 6.5 us / 6.6 us | **13.84** | 10.2 us / 10.7 us | **8.813** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.16;plan_setup_us=0.92;oneshot_dec_p50_us=10.96;scratch_bytes=185344;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 1.3 us | 5.4 us / 5.5 us | **16.79** | 7.9 us / 8.9 us | **11.48** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.41;plan_setup_us=0.93;oneshot_dec_p50_us=9.07;scratch_bytes=185344;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 13.1 us | 4.5 us / 5.2 us | **20.11** | 6.4 us / 6.5 us | **14.17** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=185344;enc_inner_reps=360;dec_inner_reps=128;enc_samples=153;dec_samples=308;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 351.1 us | 55.7 us / 85.2 us | **25.89** | 100.3 us / 112.2 us | **14.38** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=380416;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 503.3 us | 54.0 us / 62.2 us | **26.68** | 98.8 us / 102.2 us | **14.60** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=380416;enc_inner_reps=25;dec_inner_reps=15;enc_samples=183;dec_samples=169;orig=private |
| `cheetah` | `avx2` | `AVX2` | 1024 | 102 | ok | 33.3 us | 120.8 us / 151.8 us | **11.94** | 255.0 us / 435.5 us | **5.654** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=384960;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 285.2 us | 66.4 us / 78.0 us | **21.70** | 124.7 us / 134.9 us | **11.57** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=380416;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 549.9 us | 70.3 us / 82.3 us | **20.52** | 121.8 us / 122.7 us | **11.84** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=380416;enc_inner_reps=23;dec_inner_reps=14;enc_samples=153;dec_samples=147;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 83.3 us | 143.5 us / 161.7 us | **10.05** | 298.2 us / 303.0 us | **4.835** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.38;plan_setup_us=79.97;oneshot_dec_p50_us=378.73;scratch_bytes=557760;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 155.8 us | 155.3 us / 185.5 us | **9.283** | 283.5 us / 342.8 us | **5.085** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=557760;enc_inner_reps=11;dec_inner_reps=6;enc_samples=144;dec_samples=145;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 102 | ok | 92.5 us | 121.6 us / 126.6 us | **11.86** | 264.8 us / 269.9 us | **5.446** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.42;plan_setup_us=89.04;oneshot_dec_p50_us=354.07;scratch_bytes=557760;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 91.9 us | 79.1 us / 81.9 us | **18.22** | 197.6 us / 207.3 us | **7.296** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.40;plan_setup_us=88.47;oneshot_dec_p50_us=287.99;scratch_bytes=557760;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 171.1 us | 84.1 us / 99.0 us | **17.15** | 184.7 us / 187.7 us | **7.808** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=557760;enc_inner_reps=15;dec_inner_reps=9;enc_samples=196;dec_samples=151;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 313.5 us | 151.1 us / 337.0 us | **9.542** | 146.4 us / 182.7 us | **9.846** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 718.0 us | 211.1 us / 331.3 us | **6.831** | 204.5 us / 222.6 us | **7.049** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=708672;enc_inner_reps=9;dec_inner_reps=7;enc_samples=133;dec_samples=178;orig=private |
| `cheetah` | `avx2` | `AVX2` | 1024 | 1024 | ok | 39.4 us | 287.2 us / 494.0 us | **5.019** | 334.3 us / 604.6 us | **4.313** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1081344;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 283.6 us | 176.3 us / 190.1 us | **8.177** | 175.2 us / 196.3 us | **8.231** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 767.6 us | 191.2 us / 223.4 us | **7.541** | 177.9 us / 183.3 us | **8.104** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=708672;enc_inner_reps=9;dec_inner_reps=8;enc_samples=144;dec_samples=176;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 14.8 us | 340.7 us / 361.0 us | **4.232** | 387.6 us / 414.0 us | **3.720** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.41;plan_setup_us=12.42;oneshot_dec_p50_us=400.72;scratch_bytes=2965504;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 31.8 us | 360.5 us / 418.7 us | **3.999** | 388.3 us / 405.5 us | **3.713** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=2965504;enc_inner_reps=5;dec_inner_reps=4;enc_samples=137;dec_samples=161;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 1024 | ok | 23.6 us | 290.2 us / 293.8 us | **4.968** | 340.3 us / 343.4 us | **4.237** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.41;plan_setup_us=21.20;oneshot_dec_p50_us=361.99;scratch_bytes=2965504;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 23.4 us | 184.7 us / 192.1 us | **7.806** | 239.2 us / 247.9 us | **6.028** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.43;plan_setup_us=21.01;oneshot_dec_p50_us=261.76;scratch_bytes=2965504;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 44.2 us | 198.4 us / 234.4 us | **7.266** | 241.1 us / 299.1 us | **5.981** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=2965504;enc_inner_reps=8;dec_inner_reps=5;enc_samples=156;dec_samples=205;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 360.5 us | 380.0 us / 459.5 us | **15.18** | 664.7 us / 1444.3 us | **8.677** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=501;dec_samples=354 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 813.5 us | 358.7 us / 398.7 us | **16.08** | 656.1 us / 699.5 us | **8.791** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=734016;enc_inner_reps=4;dec_inner_reps=3;enc_samples=173;dec_samples=127;orig=private |
| `cheetah` | `avx2` | `AVX2` | 4096 | 410 | ok | 190.2 us | 655.7 us / 705.7 us | **8.795** | 1746.1 us / 2236.1 us | **3.303** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1146560;enc_samples=379;dec_samples=142 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 307.5 us | 446.2 us / 485.5 us | **12.92** | 779.3 us / 855.9 us | **7.401** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=501;dec_samples=319 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 899.6 us | 652.1 us / 885.2 us | **8.844** | 1314.5 us / 2777.6 us | **4.387** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=734016;enc_inner_reps=3;dec_inner_reps=2;enc_samples=126;dec_samples=94;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 398.8 us | 743.6 us / 1158.8 us | **7.755** | 1832.7 us / 2570.0 us | **3.147** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.91;plan_setup_us=384.87;oneshot_dec_p50_us=2074.12;scratch_bytes=2233728;enc_samples=328;dec_samples=133 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 671.5 us | 815.0 us / 1051.9 us | **7.076** | 1547.3 us / 1903.7 us | **3.727** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=2233728;enc_inner_reps=2;dec_inner_reps=2;enc_samples=153;dec_samples=79;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 410 | ok | 430.1 us | 644.4 us / 809.8 us | **8.950** | 1608.2 us / 2459.0 us | **3.586** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.76;plan_setup_us=416.32;oneshot_dec_p50_us=2034.87;scratch_bytes=2233728;enc_samples=383;dec_samples=151 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 424.7 us | 416.1 us / 588.0 us | **13.86** | 1037.4 us / 1186.0 us | **5.559** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.75;plan_setup_us=410.92;oneshot_dec_p50_us=1551.23;scratch_bytes=2233728;enc_samples=501;dec_samples=239 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 592.2 us | 442.8 us / 503.5 us | **13.02** | 970.5 us / 1304.0 us | **5.942** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=2233728;enc_inner_reps=3;dec_inner_reps=2;enc_samples=187;dec_samples=127;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 304.6 us | 870.8 us / 1640.3 us | **6.623** | 753.4 us / 1517.5 us | **7.655** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=5980224;enc_samples=278;dec_samples=303 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 566.4 us | 833.5 us / 1525.7 us | **6.919** | 745.5 us / 1224.5 us | **7.736** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=5980224;enc_inner_reps=2;dec_inner_reps=2;enc_samples=142;dec_samples=162;orig=private |
| `cheetah` | `avx2` | `AVX2` | 4096 | 4096 | ok | 181.7 us | 1599.0 us / 2101.9 us | **3.607** | 1725.8 us / 1776.4 us | **3.342** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=11665408;enc_samples=154;dec_samples=147 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 308.5 us | 740.7 us / 838.2 us | **7.786** | 892.1 us / 1553.5 us | **6.465** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=5980224;enc_samples=334;dec_samples=266 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 622.7 us | 747.6 us / 1052.5 us | **7.714** | 717.4 us / 745.5 us | **8.039** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=5980224;enc_inner_reps=2;dec_inner_reps=3;enc_samples=156;dec_samples=116;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 57.6 us | 1615.7 us / 1996.3 us | **3.569** | 1817.8 us / 1941.4 us | **3.172** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.47;plan_setup_us=48.13;oneshot_dec_p50_us=1846.56;scratch_bytes=11862016;enc_samples=151;dec_samples=137 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 89.9 us | 1717.4 us / 1998.1 us | **3.358** | 2271.0 us / 3081.5 us | **2.539** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=11862016;enc_inner_reps=1;dec_inner_reps=1;enc_samples=144;dec_samples=109;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 4096 | ok | 92.2 us | 1552.7 us / 2502.3 us | **3.714** | 1614.5 us / 2166.5 us | **3.572** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.57;plan_setup_us=82.64;oneshot_dec_p50_us=2171.15;scratch_bytes=11862016;enc_samples=155;dec_samples=149 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 92.5 us | 928.8 us / 1110.7 us | **6.209** | 1414.5 us / 2401.3 us | **4.077** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.54;plan_setup_us=82.97;oneshot_dec_p50_us=1465.36;scratch_bytes=11862016;enc_samples=269;dec_samples=168 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 117.9 us | 885.0 us / 993.3 us | **6.516** | 1107.8 us / 1180.5 us | **5.206** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=11862016;enc_inner_reps=2;dec_inner_reps=2;enc_samples=139;dec_samples=112;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 1638 | ok | 439.5 us | 2245.3 us / 2440.9 us | **10.27** | 4411.0 us / 5400.1 us | **5.230** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=6080512;enc_samples=111;dec_samples=57 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 1638 | ok | 895.3 us | 4429.5 us / 5324.8 us | **5.208** | 8917.8 us / 9213.2 us | **2.587** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1440192;enc_samples=56;dec_samples=29 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 515.0 us | 2688.0 us / 3597.8 us | **8.582** | 5110.1 us / 6143.7 us | **4.514** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=6080512;enc_samples=91;dec_samples=49 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 1949.6 us | 4698.8 us / 5931.5 us | **4.909** | 10.68 ms / 14.26 ms | **2.159** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=54.54;plan_setup_us=1895.05;oneshot_dec_p50_us=12326.66;scratch_bytes=8932032;enc_samples=54;dec_samples=23 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 2230.6 us | 4196.0 us / 4674.6 us | **5.498** | 9045.7 us / 9975.9 us | **2.550** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=8932032;enc_inner_reps=1;dec_inner_reps=1;enc_samples=60;dec_samples=28;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 1638 | ok | 2037.4 us | 4240.2 us / 5682.7 us | **5.441** | 10.24 ms / 11.76 ms | **2.253** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=54.06;plan_setup_us=1983.33;oneshot_dec_p50_us=11959.79;scratch_bytes=8932032;enc_samples=58;dec_samples=25 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 2066.4 us | 3011.3 us / 3481.8 us | **7.661** | 5347.7 us / 5725.1 us | **4.314** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=53.71;plan_setup_us=2012.73;oneshot_dec_p50_us=8591.07;scratch_bytes=8932032;enc_samples=83;dec_samples=47 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 3373.2 us | 4152.7 us / 7368.8 us | **5.555** | 9210.5 us / 10.50 ms | **2.505** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=8932032;enc_inner_reps=1;dec_inner_reps=1;enc_samples=59;dec_samples=28;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 16384 | ok | 436.1 us | 5077.3 us / 7848.0 us | **4.543** | 5235.3 us / 5950.9 us | **4.406** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=47;dec_samples=47 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 16384 | ok | 886.0 us | 7758.7 us / 10.18 ms | **2.973** | 10.68 ms / 15.55 ms | **2.161** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17301504;enc_samples=32;dec_samples=23 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 485.1 us | 5629.2 us / 7558.7 us | **4.098** | 5521.8 us / 6119.1 us | **4.178** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=43;dec_samples=45 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 233.1 us | 11.10 ms / 17.30 ms | **2.078** | 18.60 ms / 25.03 ms | **1.240** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=37.00;plan_setup_us=196.10;oneshot_dec_p50_us=19322.33;scratch_bytes=47448064;enc_samples=22;dec_samples=14 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 289.4 us | 15.71 ms / 25.30 ms | **1.468** | 14.36 ms / 16.79 ms | **1.606** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=47448064;enc_inner_reps=1;dec_inner_reps=1;enc_samples=15;dec_samples=18;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 16384 | ok | 369.5 us | 10.31 ms / 13.94 ms | **2.238** | 18.58 ms / 24.08 ms | **1.242** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.95;plan_setup_us=332.60;oneshot_dec_p50_us=21479.31;scratch_bytes=47448064;enc_samples=24;dec_samples=13 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 369.9 us | 11.11 ms / 21.12 ms | **2.076** | 13.55 ms / 16.46 ms | **1.702** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.91;plan_setup_us=333.00;oneshot_dec_p50_us=9396.94;scratch_bytes=47448064;enc_samples=21;dec_samples=20 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 437.8 us | 6725.5 us / 8278.1 us | **3.430** | 11.22 ms / 30.21 ms | **2.056** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=47448064;enc_inner_reps=1;dec_inner_reps=1;enc_samples=37;dec_samples=18;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 5000 | ok | 748.6 us | 11.80 ms / 16.73 ms | **5.967** | 19.26 ms / 23.54 ms | **3.655** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=20;dec_samples=13 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 5000 | ok | 1919.6 us | 14.85 ms / 16.09 ms | **4.740** | 31.99 ms / 33.08 ms | **2.201** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17731008;enc_samples=17;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 640.8 us | 13.63 ms / 13.94 ms | **5.167** | 21.20 ms / 23.41 ms | **3.321** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=19;dec_samples=12 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 5000 | ok | 7278.1 us | 19.32 ms / 21.17 ms | **3.644** | 49.45 ms / 54.73 ms | **1.424** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=103.55;plan_setup_us=7174.54;oneshot_dec_p50_us=57766.95;scratch_bytes=32484032;enc_samples=13;dec_samples=11 |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 5000 | ok | 7403.2 us | 16.87 ms / 18.88 ms | **4.172** | 48.45 ms / 54.70 ms | **1.453** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=103.38;plan_setup_us=7299.86;oneshot_dec_p50_us=50740.87;scratch_bytes=32484032;enc_samples=15;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 7323.2 us | 11.31 ms / 12.57 ms | **6.225** | 36.29 ms / 39.84 ms | **1.940** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=103.09;plan_setup_us=7220.11;oneshot_dec_p50_us=43352.44;scratch_bytes=32484032;enc_samples=22;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 50000 | ok | 6.2 us | 27.71 ms / 28.93 ms | **2.541** | 75.11 ms / 79.01 ms | **0.937** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 50000 | ok | 6.1 us | 52.62 ms / 54.21 ms | **1.338** | 87.11 ms / 99.21 ms | **0.808** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 50000 | ok | 6.3 us | 26.24 ms / 29.53 ms | **2.683** | 57.13 ms / 69.76 ms | **1.232** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 6554 | ok | 6.2 us | 11.72 ms / 12.90 ms | **7.870** | 22.19 ms / 24.06 ms | **4.158** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=21;dec_samples=12 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 6554 | ok | 6.3 us | 21.98 ms / 28.25 ms | **4.199** | 57.42 ms / 66.62 ms | **1.607** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 6554 | ok | 6.2 us | 16.68 ms / 19.86 ms | **5.533** | 27.69 ms / 31.55 ms | **3.332** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=15;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 65536 | ok | 6.3 us | 23.49 ms / 24.17 ms | **3.929** | 33.27 ms / 36.71 ms | **2.773** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 65536 | ok | 6.2 us | 63.96 ms / 69.66 ms | **1.443** | 66.20 ms / 70.37 ms | **1.394** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 65536 | ok | 6.2 us | 27.17 ms / 28.62 ms | **3.396** | 28.52 ms / 29.43 ms | **3.236** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 26214 | ok | 7.3 us | 65.35 ms / 76.13 ms | **5.648** | 118.44 ms / 126.16 ms | **3.116** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 26214 | ok | 6.9 us | 160.60 ms / 183.92 ms | **2.298** | 353.79 ms / 363.75 ms | **1.043** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=11;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 26214 | ok | 7.1 us | 64.55 ms / 79.90 ms | **5.718** | 158.95 ms / 178.22 ms | **2.322** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 262144 | ok | 7.3 us | 116.18 ms / 137.49 ms | **3.177** | 127.38 ms / 164.54 ms | **2.898** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 262144 | ok | 7.2 us | 416.46 ms / 427.55 ms | **0.886** | 511.73 ms / 696.89 ms | **0.721** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 262144 | ok | 7.4 us | 143.93 ms / 157.34 ms | **2.564** | 129.78 ms / 161.76 ms | **2.844** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |

### 1-Core Fixed-Rate MDS Ceiling — S = 65536 B

| Codec | Variant | ISA | K | R | Status | Setup | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 6 | ok | 249.3 us | 54.1 us / 3070.1 us | **77.57** | 85.2 us / 3469.8 us | **49.22** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=67008;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2` | `AVX2` | 64 | 6 | ok | 1.7 us | 174.6 us / 3317.5 us | **24.03** | 231.5 us / 3256.1 us | **18.12** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=70336;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 290.4 us | 72.7 us / 3083.7 us | **57.70** | 129.6 us / 3271.2 us | **32.37** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=67008;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 3.2 us | 120.6 us / 133.6 us | **34.78** | 218.0 us / 224.9 us | **19.24** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.92;plan_setup_us=2.31;oneshot_dec_p50_us=221.00;scratch_bytes=1445184;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 20.7 us | 125.3 us / 141.6 us | **33.46** | 222.6 us / 248.2 us | **18.84** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=1445184;enc_inner_reps=11;dec_inner_reps=8;enc_samples=177;dec_samples=140;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 6 | ok | 2.3 us | 118.6 us / 121.7 us | **35.36** | 213.0 us / 225.2 us | **19.69** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.36;plan_setup_us=1.97;oneshot_dec_p50_us=216.25;scratch_bytes=1445184;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 2.4 us | 111.2 us / 113.6 us | **37.73** | 196.4 us / 200.4 us | **21.35** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.45;plan_setup_us=1.99;oneshot_dec_p50_us=198.97;scratch_bytes=1445184;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 16.1 us | 125.7 us / 128.9 us | **33.38** | 201.5 us / 212.6 us | **20.82** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=1445184;enc_inner_reps=10;dec_inner_reps=9;enc_samples=205;dec_samples=138;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 64 | ok | 259.1 us | 167.0 us / 3319.5 us | **25.11** | 177.5 us / 3358.0 us | **23.63** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=526848;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2` | `AVX2` | 64 | 64 | ok | 1.7 us | 401.0 us / 3598.9 us | **10.46** | 434.9 us / 485.6 us | **9.645** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=529536;enc_samples=454;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 258.7 us | 215.2 us / 3491.9 us | **19.49** | 233.3 us / 3392.6 us | **17.98** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=526848;enc_samples=483;dec_samples=494 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 8.8 us | 352.7 us / 411.4 us | **11.89** | 466.6 us / 667.4 us | **8.989** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=7.98;plan_setup_us=0.84;oneshot_dec_p50_us=507.34;scratch_bytes=8393728;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 17.9 us | 356.9 us / 395.3 us | **11.75** | 456.5 us / 498.1 us | **9.188** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=8393728;enc_inner_reps=5;dec_inner_reps=3;enc_samples=138;dec_samples=179;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 64 | ok | 1.2 us | 310.3 us / 315.6 us | **13.52** | 418.9 us / 505.1 us | **10.01** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.17;plan_setup_us=1.01;oneshot_dec_p50_us=422.53;scratch_bytes=8393728;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 1.4 us | 247.0 us / 260.3 us | **16.98** | 333.7 us / 347.2 us | **12.57** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.40;plan_setup_us=0.95;oneshot_dec_p50_us=333.86;scratch_bytes=8393728;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 9.7 us | 246.8 us / 293.6 us | **17.00** | 336.5 us / 346.0 us | **12.47** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=8393728;enc_inner_reps=7;dec_inner_reps=4;enc_samples=141;dec_samples=186;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 284.2 us | 5696.4 us / 7559.8 us | **11.78** | 8005.3 us / 9085.1 us | **8.383** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=44;dec_samples=31 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 273.6 us | 6307.8 us / 7673.1 us | **10.64** | 7950.7 us / 9518.9 us | **8.441** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=40;dec_samples=31 |
| `cheetah` | `avx2` | `AVX2` | 1024 | 102 | ok | 32.6 us | 8410.0 us / 9978.2 us | **7.980** | 14.04 ms / 15.41 ms | **4.780** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1073088;enc_samples=30;dec_samples=18 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 278.4 us | 6242.7 us / 8127.6 us | **10.75** | 8660.2 us / 9037.7 us | **7.749** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=39;dec_samples=29 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 975.3 us | 6549.4 us / 7317.0 us | **10.25** | 8965.3 us / 9139.9 us | **7.485** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=38;dec_samples=28 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 89.8 us | 9335.8 us / 11.02 ms | **7.188** | 16.43 ms / 22.56 ms | **4.085** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.44;plan_setup_us=86.35;oneshot_dec_p50_us=14223.14;scratch_bytes=23515584;enc_samples=27;dec_samples=15 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 232.0 us | 8575.8 us / 8837.7 us | **7.825** | 13.55 ms / 17.73 ms | **4.954** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=23515584;enc_inner_reps=1;dec_inner_reps=1;enc_samples=30;dec_samples=18;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 102 | ok | 93.8 us | 9128.8 us / 12.87 ms | **7.351** | 13.48 ms / 17.60 ms | **4.979** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.40;plan_setup_us=90.44;oneshot_dec_p50_us=13803.16;scratch_bytes=23515584;enc_samples=27;dec_samples=18 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 94.2 us | 5334.2 us / 5901.3 us | **12.58** | 9500.1 us / 11.49 ms | **7.064** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.35;plan_setup_us=90.89;oneshot_dec_p50_us=12421.70;scratch_bytes=23515584;enc_samples=47;dec_samples=26 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 138.1 us | 5721.5 us / 7044.1 us | **11.73** | 9350.2 us / 10.90 ms | **7.177** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=23515584;enc_inner_reps=1;dec_inner_reps=1;enc_samples=44;dec_samples=27;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 291.2 us | 10.61 ms / 12.06 ms | **6.324** | 11.37 ms / 11.98 ms | **5.904** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=24;dec_samples=22 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 364.6 us | 10.87 ms / 12.31 ms | **6.171** | 11.84 ms / 12.64 ms | **5.670** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=23;dec_samples=22 |
| `cheetah` | `avx2` | `AVX2` | 1024 | 1024 | ok | 31.4 us | 16.88 ms / 19.95 ms | **3.976** | 16.44 ms / 17.35 ms | **4.083** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1081344;enc_samples=15;dec_samples=16 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 285.3 us | 13.40 ms / 15.36 ms | **5.007** | 14.12 ms / 17.16 ms | **4.752** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=19;dec_samples=18 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 491.5 us | 15.69 ms / 19.24 ms | **4.277** | 17.19 ms / 19.53 ms | **3.904** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=16;dec_samples=15 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 14.9 us | 21.53 ms / 22.73 ms | **3.117** | 26.81 ms / 28.06 ms | **2.503** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.43;plan_setup_us=12.42;oneshot_dec_p50_us=25883.58;scratch_bytes=134299648;enc_samples=12;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 26.6 us | 21.39 ms / 23.43 ms | **3.138** | 23.68 ms / 34.29 ms | **2.834** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=16859136;enc_inner_reps=1;dec_inner_reps=1;enc_samples=12;dec_samples=11;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 1024 | ok | 23.4 us | 34.14 ms / 44.85 ms | **1.966** | 33.38 ms / 36.94 ms | **2.011** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.40;plan_setup_us=20.95;oneshot_dec_p50_us=37173.95;scratch_bytes=134299648;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 23.1 us | 13.61 ms / 16.42 ms | **4.929** | 14.99 ms / 17.50 ms | **4.476** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.39;plan_setup_us=20.73;oneshot_dec_p50_us=15244.26;scratch_bytes=134299648;enc_samples=18;dec_samples=17 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 35.6 us | 14.06 ms / 14.13 ms | **4.772** | 15.35 ms / 16.05 ms | **4.372** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=16859136;enc_inner_reps=1;dec_inner_reps=1;enc_samples=18;dec_samples=17;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 310.2 us | 40.82 ms / 42.15 ms | **6.576** | 51.18 ms / 58.97 ms | **5.245** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 299.0 us | 37.86 ms / 40.51 ms | **7.090** | 52.55 ms / 61.04 ms | **5.108** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 4096 | 410 | ok | 183.3 us | 42.51 ms / 42.81 ms | **6.314** | 74.20 ms / 77.78 ms | **3.618** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1146560;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 310.5 us | 40.29 ms / 43.07 ms | **6.663** | 58.83 ms / 66.13 ms | **4.563** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 355.8 us | 51.75 ms / 55.17 ms | **5.187** | 63.32 ms / 92.03 ms | **4.239** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 394.5 us | 43.29 ms / 50.33 ms | **6.201** | 84.26 ms / 96.98 ms | **3.186** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.65;plan_setup_us=380.85;oneshot_dec_p50_us=84749.56;scratch_bytes=23709312;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 520.0 us | 45.37 ms / 46.03 ms | **5.917** | 79.43 ms / 88.77 ms | **3.379** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=23709312;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 410 | ok | 432.3 us | 67.20 ms / 75.89 ms | **3.995** | 116.11 ms / 150.08 ms | **2.312** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.85;plan_setup_us=418.45;oneshot_dec_p50_us=98539.65;scratch_bytes=94193280;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 425.5 us | 30.70 ms / 39.68 ms | **8.745** | 50.68 ms / 70.33 ms | **5.297** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.70;plan_setup_us=411.81;oneshot_dec_p50_us=67711.85;scratch_bytes=23709312;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 559.3 us | 30.17 ms / 35.74 ms | **8.897** | 52.89 ms / 60.36 ms | **5.075** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=23709312;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 300.5 us | 50.77 ms / 68.59 ms | **5.287** | 41.40 ms / 60.86 ms | **6.483** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 358.0 us | 47.53 ms / 71.42 ms | **5.647** | 58.70 ms / 68.42 ms | **4.573** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 4096 | 4096 | ok | 210.6 us | 80.40 ms / 89.15 ms | **3.339** | 105.68 ms / 116.54 ms | **2.540** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=16908288;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 310.4 us | 48.65 ms / 50.48 ms | **5.517** | 58.86 ms / 73.90 ms | **4.561** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 373.8 us | 61.23 ms / 69.55 ms | **4.384** | 50.73 ms / 69.85 ms | **5.292** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 56.5 us | 126.66 ms / 167.12 ms | **2.119** | 135.20 ms / 156.67 ms | **1.986** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.36;plan_setup_us=47.12;oneshot_dec_p50_us=126701.85;scratch_bytes=537198592;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 76.1 us | 125.08 ms / 127.00 ms | **2.146** | 118.43 ms / 128.19 ms | **2.267** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=17104896;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 4096 | ok | 89.4 us | 163.06 ms / 210.79 ms | **1.646** | 201.10 ms / 221.39 ms | **1.335** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.31;plan_setup_us=80.04;oneshot_dec_p50_us=200537.44;scratch_bytes=537198592;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 89.5 us | 82.19 ms / 93.49 ms | **3.266** | 79.76 ms / 103.59 ms | **3.365** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.42;plan_setup_us=80.05;oneshot_dec_p50_us=90767.69;scratch_bytes=537198592;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 117.0 us | 77.38 ms / 91.13 ms | **3.469** | 77.31 ms / 77.91 ms | **3.472** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=17104896;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 1638 | ok | 483.0 us | 125.33 ms / 164.53 ms | **8.567** | 209.36 ms / 251.95 ms | **5.129** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=11;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 1638 | ok | 453.7 us | 141.16 ms / 178.31 ms | **7.607** | 226.34 ms / 258.42 ms | **4.744** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 1638 | ok | 899.5 us | 213.82 ms / 226.00 ms | **5.022** | 367.27 ms / 382.80 ms | **2.924** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1440192;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 429.6 us | 141.25 ms / 187.27 ms | **7.602** | 257.74 ms / 273.33 ms | **4.166** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=11;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 608.6 us | 161.13 ms / 175.07 ms | **6.664** | 236.70 ms / 285.35 ms | **4.536** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 1894.9 us | 318.26 ms / 323.36 ms | **3.374** | 456.43 ms / 486.70 ms | **2.353** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=53.44;plan_setup_us=1841.45;oneshot_dec_p50_us=466741.03;scratch_bytes=24345024;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 1975.4 us | 256.31 ms / 257.13 ms | **4.189** | 412.09 ms / 428.88 ms | **2.606** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=17372480;enc_inner_reps=1;dec_inner_reps=1;enc_samples=5;dec_samples=5;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 1638 | ok | 2051.1 us | 424.89 ms / 472.89 ms | **2.527** | 666.00 ms / 691.40 ms | **1.612** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=53.60;plan_setup_us=1997.49;oneshot_dec_p50_us=642580.37;scratch_bytes=376641984;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 2061.8 us | 198.13 ms / 238.95 ms | **5.420** | 287.16 ms / 324.08 ms | **3.739** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=53.90;plan_setup_us=2007.93;oneshot_dec_p50_us=317827.85;scratch_bytes=24345024;enc_samples=11;dec_samples=5 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 2648.5 us | 170.54 ms / 178.51 ms | **6.296** | 276.43 ms / 276.54 ms | **3.884** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=17372480;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=5;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 16384 | ok | 455.8 us | 273.37 ms / 334.52 ms | **3.928** | 259.47 ms / 303.99 ms | **4.138** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 16384 | ok | 482.4 us | 276.99 ms / 331.04 ms | **3.877** | 300.04 ms / 366.51 ms | **3.579** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 16384 | ok | 874.2 us | 406.87 ms / 425.56 ms | **2.639** | 464.70 ms / 525.64 ms | **2.311** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17301504;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 438.3 us | 343.89 ms / 415.94 ms | **3.122** | 367.48 ms / 436.21 ms | **2.922** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 427.1 us | 297.51 ms / 392.02 ms | **3.609** | 333.26 ms / 417.11 ms | **3.222** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 229.0 us | 1484.23 ms / 1609.95 ms | **0.723** | 979.22 ms / 1061.50 ms | **1.097** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=37.12;plan_setup_us=191.86;oneshot_dec_p50_us=910752.94;scratch_bytes=2148794368;enc_samples=3;dec_samples=4 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 278.6 us | 1320.60 ms / 1336.21 ms | **0.813** | 787.84 ms / 796.69 ms | **1.363** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=18087936;enc_inner_reps=1;dec_inner_reps=1;enc_samples=3;dec_samples=4;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 16384 | ok | 369.1 us | 808.88 ms / 826.46 ms | **1.327** | 890.63 ms / 917.33 ms | **1.206** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.80;plan_setup_us=332.33;oneshot_dec_p50_us=843338.15;scratch_bytes=2148794368;enc_samples=4;dec_samples=4 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 367.8 us | 925.26 ms / 973.80 ms | **1.161** | 579.51 ms / 650.44 ms | **1.853** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.98;plan_setup_us=330.79;oneshot_dec_p50_us=493294.44;scratch_bytes=2148794368;enc_samples=4;dec_samples=5 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 436.1 us | 847.92 ms / 852.05 ms | **1.266** | 550.47 ms / 569.07 ms | **1.951** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=18087936;enc_inner_reps=1;dec_inner_reps=1;enc_samples=4;dec_samples=5;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 5000 | ok | 654.6 us | 606.55 ms / 644.74 ms | **5.402** | 958.57 ms / 1003.15 ms | **3.418** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=5;dec_samples=4 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 5000 | ok | 1874.3 us | 751.18 ms / 784.21 ms | **4.362** | 1499.76 ms / 1543.64 ms | **2.185** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17731008;enc_samples=4;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 704.4 us | 797.15 ms / 838.60 ms | **4.111** | 1132.44 ms / 1235.96 ms | **2.894** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=4;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 5000 | ok | 7203.9 us | 1543.62 ms / 1601.64 ms | **2.123** | 2543.61 ms / 2545.56 ms | **1.288** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=103.41;plan_setup_us=7100.54;oneshot_dec_p50_us=2525191.98;scratch_bytes=24272576;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 5000 | ok | 7356.4 us | 1508.23 ms / 1594.55 ms | **2.173** | 2510.73 ms / 2572.59 ms | **1.305** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=102.75;plan_setup_us=7253.67;oneshot_dec_p50_us=2525549.71;scratch_bytes=1403797184;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 7422.6 us | 1114.61 ms / 1135.30 ms | **2.940** | 1512.50 ms / 1574.35 ms | **2.167** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=103.69;plan_setup_us=7318.93;oneshot_dec_p50_us=1443830.41;scratch_bytes=24272576;enc_samples=3;dec_samples=3 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 50000 | ok | 7.2 us | 1878.65 ms / 1925.25 ms | **1.744** | 3672.61 ms / 3719.56 ms | **0.892** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 50000 | ok | 6.2 us | 2897.69 ms / 2957.70 ms | **1.131** | 3963.33 ms / 3975.87 ms | **0.827** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 50000 | ok | 6.3 us | 1915.95 ms / 1989.34 ms | **1.710** | 2730.93 ms / 2758.35 ms | **1.200** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 6554 | ok | 6.2 us | 772.27 ms / 837.82 ms | **5.561** | 1164.81 ms / 1283.90 ms | **3.687** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=4;dec_samples=3 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 6554 | ok | 6.1 us | 755.62 ms / 816.53 ms | **5.684** | 1202.53 ms / 1207.82 ms | **3.572** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=5;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 6554 | ok | 10.9 us | 1666.27 ms / 1736.63 ms | **2.578** | 2517.87 ms / 2684.12 ms | **1.706** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 6554 | ok | 6.3 us | 856.44 ms / 908.51 ms | **5.015** | 1402.85 ms / 1429.89 ms | **3.062** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=4;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 6554 | ok | 6.6 us | 859.76 ms / 916.16 ms | **4.995** | 1436.70 ms / 1444.93 ms | **2.990** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=4;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 65536 | ok | 10.7 us | 2158.32 ms / 2161.14 ms | **1.990** | 2480.30 ms / 2507.95 ms | **1.732** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 65536 | ok | 7.2 us | 2064.01 ms / 2070.74 ms | **2.081** | 2405.36 ms / 2409.56 ms | **1.786** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 65536 | ok | 6.2 us | 3830.63 ms / 3910.14 ms | **1.121** | 3885.22 ms / 3892.20 ms | **1.105** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 65536 | ok | 9.3 us | 2427.88 ms / 2521.41 ms | **1.769** | 2367.08 ms / 2437.07 ms | **1.815** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 65536 | ok | 6.3 us | 2261.56 ms / 2268.78 ms | **1.899** | 2207.92 ms / 2321.06 ms | **1.945** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 26214 | ok | 7.3 us | 3837.96 ms / 3919.96 ms | **4.476** | 6702.46 ms / 6713.00 ms | **2.563** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 26214 | ok | 7.2 us | 8423.83 ms / 8627.14 ms | **2.039** | 14566.43 ms / 14608.89 ms | **1.179** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 26214 | ok | 7.2 us | 5131.09 ms / 5220.09 ms | **3.348** | 8127.13 ms / 8182.95 ms | **2.114** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 262144 | ok | 8.2 us | 10639.43 ms / 10709.45 ms | **1.615** | 11691.80 ms / 12229.41 ms | **1.469** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 262144 | ok | 7.0 us | 22731.15 ms / 23244.18 ms | **0.756** | 22351.74 ms / 23266.43 ms | **0.769** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 262144 | ok | 7.1 us | 11245.71 ms / 11311.41 ms | **1.528** | 11239.05 ms / 11276.41 ms | **1.529** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |

### Fixed-Rate MDS Multi-Core Scaling (8 / 32 / 64 Physical Cores)

| Codec | Variant | Scale Mode | Threads | K | R | S | Enc GB/s | Dec GB/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 64 | 6 | 1408 | **487.75** | **185.04** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 64 | 6 | 1408 | **1791.44** | **686.83** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 64 | 6 | 1408 | **897.06** | **1220.86** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 64 | 64 | 1408 | **161.82** | **147.27** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 64 | 64 | 1408 | **551.98** | **503.85** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 64 | 64 | 1408 | **365.61** | **719.55** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 1024 | 102 | 1408 | **149.27** | **80.22** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 1024 | 102 | 1408 | **523.70** | **289.96** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 1024 | 102 | 1408 | **667.96** | **438.28** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **42.06** | **45.63** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **179.16** | **167.48** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **283.24** | **264.79** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 4096 | 410 | 1408 | **32.89** | **21.53** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 4096 | 410 | 1408 | **103.64** | **75.27** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 4096 | 410 | 1408 | **171.57** | **130.86** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **7.192** | **6.761** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **14.06** | **17.84** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **18.76** | **18.68** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 1024 | 102 | 65536 | **38.68** | **32.97** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 1024 | 102 | 65536 | **265.12** | **112.46** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 1024 | 102 | 65536 | **375.63** | **284.67** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 1024 | 1024 | 65536 | **11.19** | **11.19** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 1024 | 1024 | 65536 | **61.44** | **62.49** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 1024 | 1024 | 65536 | **136.69** | **124.77** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 4096 | 410 | 65536 | **28.02** | **23.12** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 4096 | 410 | 65536 | **50.91** | **49.79** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 4096 | 410 | 65536 | **171.15** | **125.83** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 4096 | 4096 | 65536 | **16.80** | **15.08** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 4096 | 4096 | 65536 | **51.37** | **48.74** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 4096 | 4096 | 65536 | **71.64** | **73.18** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 16384 | 1638 | 65536 | **26.17** | **19.89** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 16384 | 1638 | 65536 | **68.78** | **56.89** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 16384 | 1638 | 65536 | **109.79** | **80.60** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 16384 | 16384 | 65536 | **7.303** | **8.756** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 16384 | 16384 | 65536 | **24.56** | **24.27** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 16384 | 16384 | 65536 | **34.22** | **34.46** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 65536 | 6554 | 65536 | **9.197** | **6.496** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 65536 | 6554 | 65536 | **45.30** | **29.51** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 65536 | 6554 | 65536 | **46.08** | **33.35** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 65536 | 65536 | 65536 | **9.331** | **7.799** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 65536 | 65536 | 65536 | **30.72** | **26.74** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 65536 | 65536 | 65536 | **41.27** | **32.95** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 64 | 6 | 1408 | **338.01** | **127.62** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 64 | 6 | 1408 | **1237.93** | **478.49** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 64 | 6 | 1408 | **2057.55** | **819.51** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 64 | 64 | 1408 | **120.62** | **115.28** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 64 | 64 | 1408 | **463.58** | **429.27** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 64 | 64 | 1408 | **536.00** | **609.25** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 1024 | 102 | 1408 | **98.09** | **64.52** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 1024 | 102 | 1408 | **326.59** | **247.43** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 1024 | 102 | 1408 | **451.78** | **368.96** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **35.58** | **32.15** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **121.05** | **133.72** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **230.82** | **240.89** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 4096 | 410 | 1408 | **31.91** | **22.29** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 4096 | 410 | 1408 | **101.06** | **82.43** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 4096 | 410 | 1408 | **139.73** | **113.10** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **7.199** | **6.316** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **14.88** | **15.80** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **18.40** | **18.09** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 1024 | 102 | 65536 | **15.52** | **26.78** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 1024 | 102 | 65536 | **192.59** | **132.70** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 1024 | 102 | 65536 | **298.89** | **239.72** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 1024 | 1024 | 65536 | **19.44** | **18.07** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 1024 | 1024 | 65536 | **38.32** | **45.05** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 1024 | 1024 | 65536 | **29.79** | **68.45** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 4096 | 410 | 65536 | **17.91** | **17.74** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 4096 | 410 | 65536 | **78.74** | **60.58** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 4096 | 410 | 65536 | **144.33** | **102.73** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 4096 | 4096 | 65536 | **10.44** | **10.79** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 4096 | 4096 | 65536 | **36.15** | **31.71** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 4096 | 4096 | 65536 | **50.64** | **57.47** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 16384 | 1638 | 65536 | **13.51** | **12.09** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 16384 | 1638 | 65536 | **54.37** | **38.76** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 16384 | 1638 | 65536 | **58.35** | **47.55** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 16384 | 16384 | 65536 | **11.59** | **9.981** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 16384 | 16384 | 65536 | **22.07** | **26.95** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 16384 | 16384 | 65536 | **36.37** | **41.27** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 65536 | 6554 | 65536 | **8.032** | **5.878** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 65536 | 6554 | 65536 | **49.16** | **37.22** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 65536 | 6554 | 65536 | **58.33** | **44.59** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 65536 | 65536 | 65536 | **9.040** | **8.590** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 65536 | 65536 | 65536 | **29.53** | **27.74** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 65536 | 65536 | 65536 | **35.95** | **39.19** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 6 | 1408 | **208.07** | **95.24** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 6 | 1408 | **710.19** | **354.12** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 6 | 1408 | **518.35** | **575.29** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 64 | 1408 | **77.44** | **45.35** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 64 | 1408 | **258.16** | **165.71** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 64 | 1408 | **335.70** | **294.72** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 102 | 1408 | **55.13** | **28.62** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 102 | 1408 | **187.97** | **95.05** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 102 | 1408 | **280.02** | **160.17** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **21.65** | **17.09** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **83.23** | **63.90** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **110.91** | **97.00** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 410 | 1408 | **33.02** | **14.78** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 410 | 1408 | **101.19** | **50.78** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 410 | 1408 | **144.84** | **89.01** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **4.978** | **3.294** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **12.69** | **9.063** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **22.99** | **14.42** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 1638 | 1408 | **12.03** | **6.962** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 1638 | 1408 | **26.57** | **16.77** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 1638 | 1408 | **32.38** | **23.08** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 16384 | 1408 | **1.489** | **1.513** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 16384 | 1408 | **3.595** | **3.480** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 16384 | 1408 | **3.759** | **3.694** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 6 | 65536 | **124.11** | **70.08** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 6 | 65536 | **424.46** | **232.53** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 6 | 65536 | **562.56** | **309.21** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 64 | 65536 | **13.26** | **8.680** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 64 | 65536 | **36.98** | **23.14** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 64 | 65536 | **45.66** | **25.64** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 102 | 65536 | **5.339** | **3.500** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 102 | 65536 | **12.97** | **8.677** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 102 | 65536 | **13.74** | **9.066** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 1024 | 65536 | **2.733** | **3.151** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 1024 | 65536 | **6.838** | **7.626** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 1024 | 65536 | **8.486** | **8.701** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 410 | 65536 | **8.751** | **3.269** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 410 | 65536 | **23.13** | **8.000** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 410 | 65536 | **25.45** | **8.521** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 4096 | 65536 | **2.019** | **2.897** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 4096 | 65536 | **5.340** | **6.896** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 4096 | 65536 | **5.741** | **7.527** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 1638 | 65536 | **4.001** | **4.023** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 1638 | 65536 | **9.896** | **10.68** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 1638 | 65536 | **10.30** | **11.27** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 16384 | 65536 | **1.253** | **2.505** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 16384 | 65536 | **3.002** | **5.957** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 16384 | 65536 | **2.861** | **6.828** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 6 | 1408 | **250.14** | **121.92** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 6 | 1408 | **919.08** | **451.67** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 6 | 1408 | **1407.92** | **720.28** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 64 | 1408 | **111.78** | **70.99** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 64 | 1408 | **354.59** | **272.98** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 64 | 1408 | **556.47** | **430.09** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 102 | 1408 | **103.75** | **40.86** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 102 | 1408 | **334.08** | **151.87** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 102 | 1408 | **499.10** | **271.26** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **44.99** | **30.03** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **155.60** | **88.82** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **209.37** | **135.18** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 410 | 1408 | **41.63** | **20.31** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 410 | 1408 | **143.32** | **66.49** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 410 | 1408 | **169.32** | **110.50** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **6.606** | **5.393** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **20.12** | **13.78** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **29.51** | **16.18** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 1638 | 1408 | **11.27** | **8.135** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 1638 | 1408 | **34.39** | **22.27** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 1638 | 1408 | **34.49** | **23.78** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 16384 | 1408 | **2.200** | **1.877** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 16384 | 1408 | **5.049** | **4.274** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 16384 | 1408 | **4.956** | **4.210** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 6 | 65536 | **118.70** | **72.40** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 6 | 65536 | **409.16** | **233.99** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 6 | 65536 | **519.56** | **288.39** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 64 | 65536 | **15.12** | **9.025** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 64 | 65536 | **40.20** | **23.34** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 64 | 65536 | **45.06** | **25.15** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 102 | 65536 | **6.346** | **3.567** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 102 | 65536 | **15.05** | **8.532** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 102 | 65536 | **15.63** | **8.995** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 1024 | 65536 | **3.759** | **3.455** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 1024 | 65536 | **9.056** | **8.379** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 1024 | 65536 | **9.907** | **9.127** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 410 | 65536 | **9.565** | **3.397** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 410 | 65536 | **24.32** | **8.213** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 410 | 65536 | **26.12** | **8.623** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 4096 | 65536 | **2.610** | **2.886** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 4096 | 65536 | **5.916** | **6.620** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 4096 | 65536 | **6.821** | **7.580** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 1638 | 65536 | **4.643** | **4.242** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 1638 | 65536 | **11.02** | **10.59** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 1638 | 65536 | **11.62** | **11.58** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 16384 | 65536 | **1.726** | **2.557** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 16384 | 65536 | **3.933** | **6.146** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 16384 | 65536 | **3.621** | **6.456** |

### Optional System `libisal` Status

- `isa-l`: status=`not_installed` — libisal not detected at CMake configure time (SERVAL_HAS_ISAL=0); install libisal-dev to enable GF(2^8) K+R<=255 baseline

