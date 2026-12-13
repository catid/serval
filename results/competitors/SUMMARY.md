# Serval Competitor Benchmark Baseline Report

Reproducible apples-to-apples competitor measurements captured alongside `serval` (`cheetah-rateless`).
All payload throughput numbers report effective payload GB/s (`payload_bytes / elapsed_sec`, SI `10^9 B/s`) using median (`p50`) latency across pinned physical cores. Bit-exact `memcmp` verification is enforced per configuration (calibration pass + every timed Mode 1 / Fixed-Rate decode sample on pre-poisoned output buffers; calibration + post-timer `memcmp` on every timed `copy_staged` decode run for Mode 2 (`encode_only` rows are non-`ok` `skipped_slow` probes with `verified=0`); 100% `memcmp` on every decoded Monte Carlo trial).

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

- **Certification gate (`memcmp` + schema + arithmetic):** PASS (`178` Mode 1 + `69` Mode 2 + `378` Fixed-Rate `ok` rows verified; `60000/60000` MC trials verified; 0 duplicates; 0 arithmetic mismatches)
- **Row counts:** Mode 1 = `236` (`178` ok), Monte Carlo = `6`, Mode 2 = `157` (`69` ok), Fixed-Rate = `409` (`378` ok)

## 2. Mode 1 (Block Fountain) — 1-Core Throughput & Capability Limits

### Payload Size S = 1408 B (1 pinned physical core, amortized steady-state)

| Codec | Variant | ISA | K | Loss % | Status | Setup p50 | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Overhead | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 5.0 | ok | 3.2 us | 3.5 us / 3.5 us | **25.85** | 4.1 us / 4.3 us | **21.84** | +0 | E=1 erasures; repairs=1 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 5.0 | ok | 31.2 us | 15.8 us / 18.0 us | **5.709** | 49.9 us / 54.5 us | **1.807** | +0 | cached SourceBlockEncodingPlan; repairs=1;enc_samples=501;dec_samples=501;enc_max_us=19.379;dec_max_us=63.244 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 5.0 | ok | 22.3 us | 21.7 us / 24.4 us | **4.162** | 50.5 us / 58.1 us | **1.784** | +0 | reuseOpt steady-state; repairs=1;enc_samples=501;dec_samples=501;enc_max_us=26.249;dec_max_us=61.592 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 5.0 | ok | 36.5 us | 33.4 us / 34.7 us | **2.699** | 37.9 us / 39.9 us | **2.375** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1;enc_samples=501;dec_samples=501;enc_max_us=36.584;dec_max_us=43.094 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 50.0 | ok | 3.5 us | 12.8 us / 14.3 us | **7.013** | 35.0 us / 37.3 us | **2.575** | +0 | E=32 erasures; repairs=32 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 50.0 | ok | 31.2 us | 21.8 us / 23.6 us | **4.129** | 55.9 us / 60.0 us | **1.611** | +0 | cached SourceBlockEncodingPlan; repairs=32;enc_samples=501;dec_samples=501;enc_max_us=25.428;dec_max_us=61.251 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 50.0 | ok | 19.4 us | 21.2 us / 22.1 us | **4.260** | 52.8 us / 54.9 us | **1.708** | +0 | reuseOpt steady-state; repairs=32;enc_samples=501;dec_samples=501;enc_max_us=22.583;dec_max_us=59.408 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 50.0 | ok | 33.9 us | 37.2 us / 39.3 us | **2.419** | 44.4 us / 46.5 us | **2.029** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=32;enc_samples=501;dec_samples=501;enc_max_us=40.330;dec_max_us=47.170 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 99.0 | ok | 3.7 us | 22.3 us / 23.9 us | **4.035** | 108.4 us / 112.1 us | **0.831** | +0 | E=64 erasures; repairs=64 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 99.0 | ok | 31.2 us | 25.4 us / 27.4 us | **3.548** | 57.5 us / 60.7 us | **1.568** | +0 | cached SourceBlockEncodingPlan; repairs=64;enc_samples=501;dec_samples=501;enc_max_us=29.304;dec_max_us=68.362 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 99.0 | ok | 19.4 us | 24.2 us / 25.5 us | **3.723** | 53.9 us / 55.8 us | **1.672** | +0 | reuseOpt steady-state; repairs=64;enc_samples=501;dec_samples=501;enc_max_us=34.231;dec_max_us=57.506 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 99.0 | ok | 34.1 us | 43.6 us / 45.0 us | **2.066** | 44.5 us / 46.0 us | **2.026** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=64;enc_samples=501;dec_samples=501;enc_max_us=45.909;dec_max_us=47.611 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 5.0 | ok | 47.6 us | 142.5 us / 145.7 us | **10.12** | 253.6 us / 257.0 us | **5.686** | +0 | E=57 erasures; repairs=57 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 5.0 | ok | 659.3 us | 335.9 us / 378.4 us | **4.292** | 1088.0 us / 1102.4 us | **1.325** | +0 | cached SourceBlockEncodingPlan; repairs=57;enc_samples=501;dec_samples=230;enc_max_us=383.122;dec_max_us=1285.720 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 5.0 | ok | 332.7 us | 331.6 us / 337.1 us | **4.348** | 841.1 us / 866.1 us | **1.714** | +0 | reuseOpt steady-state; repairs=57;enc_samples=501;dec_samples=297;enc_max_us=350.292;dec_max_us=880.384 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 5.0 | ok | 545.6 us | 543.0 us / 563.0 us | **2.655** | 596.2 us / 611.5 us | **2.418** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=57;enc_samples=460;dec_samples=419;enc_max_us=571.212;dec_max_us=624.852 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 48.2 us | 926.2 us / 937.1 us | **1.557** | 8659.2 us / 8694.0 us | **0.167** | +0 | E=507 erasures; repairs=507 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 0.0 us | 938.2 us / 1057.1 us | **1.537** | 8655.2 us / 8676.7 us | **0.167** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.3 us | 448.0 us / 461.8 us | **3.218** | 1165.9 us / 1236.3 us | **1.237** | +0 | cached SourceBlockEncodingPlan; repairs=507;enc_samples=501;dec_samples=215;enc_max_us=613.656;dec_max_us=1516.004 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.3 us | 428.4 us / 431.4 us | **3.366** | 1174.2 us / 1183.5 us | **1.228** | +0 | aggregate across 1 pinned physical cores;enc_samples=303;dec_samples=154;enc_max_us=441.939;dec_max_us=1184.158 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 335.2 us | 387.3 us / 393.4 us | **3.723** | 891.5 us / 922.6 us | **1.617** | +0 | reuseOpt steady-state; repairs=507;enc_samples=501;dec_samples=281;enc_max_us=413.077;dec_max_us=933.904 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 390.6 us / 421.2 us | **3.691** | 887.0 us / 935.6 us | **1.625** | +0 | aggregate across 1 pinned physical cores;enc_samples=486;dec_samples=173;enc_max_us=555.750;dec_max_us=950.999 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 549.9 us | 607.4 us / 632.7 us | **2.374** | 634.9 us / 661.5 us | **2.271** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=507;enc_samples=412;dec_samples=393;enc_max_us=640.657;dec_max_us=672.954 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 563.8 us / 606.9 us | **2.557** | 653.9 us / 688.4 us | **2.205** | +0 | aggregate across 1 pinned physical cores;enc_samples=381;dec_samples=341;enc_max_us=629.900;dec_max_us=709.879 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 99.0 | ok | 48.0 us | 1801.2 us / 1849.0 us | **0.800** | 29.42 ms / 29.65 ms | **0.049** | +0 | E=1018 erasures; repairs=1018 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 99.0 | ok | 659.3 us | 592.8 us / 604.2 us | **2.432** | 1212.3 us / 1240.3 us | **1.189** | +0 | cached SourceBlockEncodingPlan; repairs=1018;enc_samples=422;dec_samples=208;enc_max_us=609.219;dec_max_us=1242.475 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 99.0 | ok | 332.6 us | 441.0 us / 453.9 us | **3.270** | 923.0 us / 1059.2 us | **1.562** | +0 | reuseOpt steady-state; repairs=1018;enc_samples=501;dec_samples=269;enc_max_us=471.083;dec_max_us=1069.606 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 99.0 | ok | 614.0 us | 685.3 us / 701.2 us | **2.104** | 654.5 us / 701.8 us | **2.203** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1018;enc_samples=365;dec_samples=380;enc_max_us=708.657;dec_max_us=754.306 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 5.0 | ok | 193.1 us | 1726.8 us / 1734.4 us | **3.340** | 3232.9 us / 3269.8 us | **1.784** | +0 | E=198 erasures; repairs=198 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 5.0 | ok | 2862.8 us | 1489.5 us / 1526.5 us | **3.872** | 5038.8 us / 5187.8 us | **1.145** | +0 | cached SourceBlockEncodingPlan; repairs=198;enc_samples=169;dec_samples=50;enc_max_us=1538.367;dec_max_us=5188.108 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 5.0 | ok | 1794.0 us | 1818.3 us / 1999.1 us | **3.172** | 4070.0 us / 9692.3 us | **1.417** | +0 | reuseOpt steady-state; repairs=198;enc_samples=137;dec_samples=58;enc_max_us=2078.072;dec_max_us=10305.201 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 5.0 | ok | 2216.6 us | 2252.9 us / 2259.9 us | **2.560** | 2437.2 us / 2459.9 us | **2.366** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=198;enc_samples=111;dec_samples=103;enc_max_us=2263.528;dec_max_us=2460.462 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 198.9 us | 15.97 ms / 15.99 ms | **0.361** | 176.09 ms / 178.14 ms | **0.033** | +0 | E=2044 erasures; repairs=2044 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 0.0 us | 16.22 ms / 18.15 ms | **0.355** | 177.22 ms / 177.94 ms | **0.033** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2862.8 us | 2078.5 us / 2090.9 us | **2.775** | 5372.5 us / 5499.1 us | **1.073** | +0 | cached SourceBlockEncodingPlan; repairs=2044;enc_samples=121;dec_samples=47;enc_max_us=2100.467;dec_max_us=5539.392 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2862.8 us | 2027.0 us / 2399.4 us | **2.845** | 5423.5 us / 5744.1 us | **1.063** | +0 | aggregate across 1 pinned physical cores;enc_samples=59;dec_samples=33;enc_max_us=2471.900;dec_max_us=5850.245 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 1795.1 us | 2072.0 us / 2108.2 us | **2.783** | 4359.3 us / 4376.3 us | **1.323** | +0 | reuseOpt steady-state; repairs=2044;enc_samples=121;dec_samples=58;enc_max_us=2123.219;dec_max_us=4381.109 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 2059.6 us / 2418.2 us | **2.800** | 4259.8 us / 5157.3 us | **1.354** | +0 | aggregate across 1 pinned physical cores;enc_samples=99;dec_samples=38;enc_max_us=2458.249;dec_max_us=5227.101 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 2210.2 us | 2363.5 us / 2375.3 us | **2.440** | 2622.3 us / 2647.0 us | **2.199** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2044;enc_samples=106;dec_samples=96;enc_max_us=2390.398;dec_max_us=2663.135 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 2515.6 us / 2891.1 us | **2.292** | 2592.9 us / 2697.8 us | **2.224** | +0 | aggregate across 1 pinned physical cores;enc_samples=81;dec_samples=88;enc_max_us=2893.128;dec_max_us=2718.648 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 99.0 | ok | 192.8 us | 31.70 ms / 31.83 ms | **0.182** | 769.82 ms / 774.02 ms | **0.007** | +0 | E=4056 erasures; repairs=4056 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 99.0 | ok | 2862.8 us | 2821.8 us / 2885.1 us | **2.044** | 5677.0 us / 6308.5 us | **1.016** | +0 | cached SourceBlockEncodingPlan; repairs=4056;enc_samples=89;dec_samples=44;enc_max_us=2888.954;dec_max_us=6624.673 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 99.0 | ok | 1780.4 us | 2315.4 us / 2332.8 us | **2.491** | 4355.3 us / 4555.1 us | **1.324** | +0 | reuseOpt steady-state; repairs=4056;enc_samples=108;dec_samples=58;enc_max_us=2342.847;dec_max_us=4749.419 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 99.0 | ok | 2215.1 us | 2677.3 us / 2742.2 us | **2.154** | 3023.7 us / 3285.2 us | **1.907** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=4056;enc_samples=94;dec_samples=83;enc_max_us=2822.452;dec_max_us=3388.017 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 5.0 | ok | 936.0 us | 33.68 ms / 34.06 ms | **0.685** | 60.49 ms / 61.98 ms | **0.381** | +0 | E=816 erasures; repairs=816 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 5.0 | ok | 14.59 ms | 10.47 ms / 10.89 ms | **2.202** | 34.86 ms / 42.05 ms | **0.662** | +0 | cached SourceBlockEncodingPlan; repairs=816;enc_samples=24;dec_samples=11;enc_max_us=10940.247;dec_max_us=42363.974 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 5.0 | ok | 15.24 ms | 15.34 ms / 15.45 ms | **1.504** | 27.10 ms / 27.91 ms | **0.851** | +0 | reuseOpt steady-state; repairs=816;enc_samples=17;dec_samples=11;enc_max_us=15457.752;dec_max_us=27922.726 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 5.0 | ok | 13.48 ms | 13.94 ms / 14.11 ms | **1.655** | 18.25 ms / 18.52 ms | **1.264** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=816;enc_samples=18;dec_samples=14;enc_max_us=14110.821;dec_max_us=18529.056 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 50.0 | ok | 845.6 us | 291.30 ms / 310.92 ms | **0.079** | 9865.27 ms / 10011.75 ms | **0.002** | +0 | E=8078 erasures; repairs=8078 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 50.0 | ok | 14.59 ms | 13.93 ms / 14.38 ms | **1.656** | 38.25 ms / 50.05 ms | **0.603** | +0 | cached SourceBlockEncodingPlan; repairs=8078;enc_samples=18;dec_samples=11;enc_max_us=14434.075;dec_max_us=50852.010 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 50.0 | ok | 15.48 ms | 17.86 ms / 17.95 ms | **1.291** | 31.28 ms / 31.74 ms | **0.738** | +0 | reuseOpt steady-state; repairs=8078;enc_samples=14;dec_samples=11;enc_max_us=17954.288;dec_max_us=31761.366 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 50.0 | ok | 13.40 ms | 15.76 ms / 16.00 ms | **1.464** | 19.62 ms / 19.87 ms | **1.176** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=8078;enc_samples=16;dec_samples=13;enc_max_us=16023.926;dec_max_us=19873.252 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=16229 est_work=1842GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 99.0 | ok | 14.59 ms | 18.46 ms / 18.98 ms | **1.250** | 40.06 ms / 40.90 ms | **0.576** | +0 | cached SourceBlockEncodingPlan; repairs=16229;enc_samples=14;dec_samples=11;enc_max_us=18992.663;dec_max_us=40928.160 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 99.0 | ok | 15.47 ms | 20.12 ms / 20.48 ms | **1.147** | 28.62 ms / 32.78 ms | **0.806** | +0 | reuseOpt steady-state; repairs=16229;enc_samples=13;dec_samples=11;enc_max_us=20491.455;dec_max_us=33128.246 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 99.0 | ok | 13.22 ms | 17.49 ms / 17.54 ms | **1.319** | 18.96 ms / 19.14 ms | **1.216** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=16229;enc_samples=15;dec_samples=14;enc_max_us=17547.150;dec_max_us=19143.452 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 5.0 | ok | 7159.2 us | 996.10 ms / 1002.56 ms | **0.071** | 1326.67 ms / 1329.03 ms | **0.053** | +0 | E=2453 erasures; repairs=2453 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 5.0 | ok | 60.49 ms | 104.21 ms / 110.35 ms | **0.675** | 185.21 ms / 195.98 ms | **0.380** | +0 | cached SourceBlockEncodingPlan; repairs=2453;enc_samples=11;dec_samples=11;enc_max_us=110824.609;dec_max_us=196372.250 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 5.0 | ok | 95.51 ms | 83.61 ms / 83.88 ms | **0.842** | 120.06 ms / 120.53 ms | **0.586** | +0 | reuseOpt steady-state; repairs=2453;enc_samples=11;dec_samples=11;enc_max_us=83905.144;dec_max_us=120532.653 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 5.0 | ok | 76.89 ms | 78.30 ms / 78.74 ms | **0.899** | 101.36 ms / 101.54 ms | **0.695** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2453;enc_samples=11;dec_samples=11;enc_max_us=78767.125;dec_max_us=101544.582 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=24858 est_work=6209GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 50.0 | ok | 60.49 ms | 122.52 ms / 125.02 ms | **0.575** | 188.09 ms / 189.61 ms | **0.374** | +0 | cached SourceBlockEncodingPlan; repairs=24858;enc_samples=11;dec_samples=11;enc_max_us=125222.979;dec_max_us=189650.771 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 50.0 | ok | 95.93 ms | 96.39 ms / 97.16 ms | **0.730** | 133.16 ms / 134.19 ms | **0.529** | +0 | reuseOpt steady-state; repairs=24858;enc_samples=11;dec_samples=11;enc_max_us=97185.275;dec_max_us=134253.513 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 50.0 | ok | 77.52 ms | 89.81 ms / 91.59 ms | **0.784** | 109.24 ms / 121.15 ms | **0.644** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=24858;enc_samples=11;dec_samples=11;enc_max_us=91747.329;dec_max_us=122428.072 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=49498 est_work=44309GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 99.0 | ok | 60.49 ms | 154.99 ms / 158.15 ms | **0.454** | 208.53 ms / 217.31 ms | **0.338** | +0 | cached SourceBlockEncodingPlan; repairs=49498;enc_samples=11;dec_samples=5;enc_max_us=158381.155;dec_max_us=217371.525;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 99.0 | ok | 94.05 ms | 109.82 ms / 114.56 ms | **0.641** | 138.82 ms / 142.62 ms | **0.507** | +0 | reuseOpt steady-state; repairs=49498;enc_samples=11;dec_samples=11;enc_max_us=114591.695;dec_max_us=142953.698 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 99.0 | ok | 77.13 ms | 101.10 ms / 104.00 ms | **0.696** | 119.81 ms / 121.46 ms | **0.588** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=49498;enc_samples=11;dec_samples=11;enc_max_us=104217.011;dec_max_us=121608.158 |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 5.0 | ok | 9328.0 us | 1879.83 ms / 1887.33 ms | **0.049** | 2564.48 ms / 2590.00 ms | **0.036** | +0 | E=3218 erasures; repairs=3218 |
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
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 5.0 | ok | 175.9 us | 182.4 us / 185.4 us | **22.99** | 175.2 us / 195.9 us | **23.94** | +0 | E=1 erasures; repairs=1 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 5.0 | ok | 31.2 us | 1398.3 us / 1413.6 us | **2.999** | 1610.2 us / 1646.0 us | **2.605** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=1;enc_samples=179;dec_samples=156;enc_max_us=1690.034;dec_max_us=1649.263 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 5.0 | ok | 961.9 us | 936.0 us / 949.1 us | **4.481** | 2289.9 us / 2301.5 us | **1.832** | +0 | reuseOpt steady-state; repairs=1;enc_samples=267;dec_samples=110;enc_max_us=1247.602;dec_max_us=2305.411 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 5.0 | ok | 1443.8 us | 1454.3 us / 1526.5 us | **2.884** | 1698.1 us / 1719.1 us | **2.470** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1;enc_samples=172;dec_samples=147;enc_max_us=1565.236;dec_max_us=2040.015 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 50.0 | ok | 163.7 us | 806.2 us / 819.2 us | **5.203** | 1549.8 us / 1558.5 us | **2.706** | +0 | E=32 erasures; repairs=32 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 50.0 | ok | 31.2 us | 1673.1 us / 1687.9 us | **2.507** | 1885.8 us / 2010.4 us | **2.224** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=32;enc_samples=150;dec_samples=133;enc_max_us=1703.364;dec_max_us=2046.857 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 50.0 | ok | 957.6 us | 1060.8 us / 1064.0 us | **3.954** | 2415.4 us / 2428.0 us | **1.736** | +0 | reuseOpt steady-state; repairs=32;enc_samples=236;dec_samples=104;enc_max_us=1064.158;dec_max_us=2446.752 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 50.0 | ok | 1425.2 us | 1643.3 us / 1657.9 us | **2.552** | 1838.8 us / 1848.7 us | **2.281** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=32;enc_samples=152;dec_samples=136;enc_max_us=1973.175;dec_max_us=1862.199 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 99.0 | ok | 181.3 us | 1515.3 us / 1719.7 us | **2.768** | 4425.3 us / 4568.2 us | **0.948** | +0 | E=64 erasures; repairs=64 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 99.0 | ok | 31.2 us | 1823.3 us / 1846.0 us | **2.300** | 1977.0 us / 1993.0 us | **2.121** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=64;enc_samples=138;dec_samples=127;enc_max_us=2311.082;dec_max_us=2018.834 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 99.0 | ok | 957.9 us | 1251.1 us / 1268.3 us | **3.352** | 2573.4 us / 2995.6 us | **1.630** | +0 | reuseOpt steady-state; repairs=64;enc_samples=200;dec_samples=94;enc_max_us=1290.666;dec_max_us=2996.873 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 99.0 | ok | 1454.4 us | 1768.9 us / 1787.4 us | **2.371** | 2039.9 us / 2228.3 us | **2.056** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=64;enc_samples=142;dec_samples=123;enc_max_us=1931.253;dec_max_us=2303.798 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 5.0 | ok | 3904.8 us | 14.64 ms / 14.79 ms | **4.583** | 22.28 ms / 23.12 ms | **3.012** | +0 | E=57 erasures; repairs=57 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 5.0 | ok | 659.3 us | 68.80 ms / 69.38 ms | **0.975** | 71.62 ms / 73.49 ms | **0.937** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=57;enc_samples=11;dec_samples=11;enc_max_us=69411.433;dec_max_us=73530.705 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 5.0 | ok | 34.19 ms | 25.69 ms / 25.85 ms | **2.612** | 52.06 ms / 52.25 ms | **1.289** | +0 | reuseOpt steady-state; repairs=57;enc_samples=11;dec_samples=11;enc_max_us=25868.180;dec_max_us=52264.619 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 5.0 | ok | 32.71 ms | 34.37 ms / 34.80 ms | **1.952** | 54.03 ms / 54.62 ms | **1.242** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=57;enc_samples=11;dec_samples=11;enc_max_us=34809.405;dec_max_us=54667.535 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 3923.8 us | 99.13 ms / 101.91 ms | **0.677** | 342.03 ms / 346.62 ms | **0.196** | +0 | E=507 erasures; repairs=507 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 0.0 us | 93.91 ms / 95.85 ms | **0.715** | 342.64 ms / 379.06 ms | **0.196** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.3 us | 75.27 ms / 76.06 ms | **0.891** | 77.37 ms / 77.78 ms | **0.867** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=507;enc_samples=11;dec_samples=11;enc_max_us=76062.295;dec_max_us=77798.557 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.3 us | 74.04 ms / 74.32 ms | **0.906** | 77.06 ms / 77.70 ms | **0.871** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); aggregate across 1 cores;enc_samples=11;dec_samples=11;enc_max_us=74328.964;dec_max_us=77742.190 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 34.26 ms | 31.44 ms / 31.70 ms | **2.135** | 56.35 ms / 56.73 ms | **1.191** | +0 | reuseOpt steady-state; repairs=507;enc_samples=11;dec_samples=11;enc_max_us=31715.097;dec_max_us=56742.943 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 31.49 ms / 33.80 ms | **2.131** | 56.40 ms / 56.97 ms | **1.190** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=34049.239;dec_max_us=56990.531 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 33.57 ms | 40.01 ms / 40.25 ms | **1.677** | 58.84 ms / 59.82 ms | **1.141** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=507;enc_samples=11;dec_samples=11;enc_max_us=40264.257;dec_max_us=59831.772 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 40.93 ms / 41.34 ms | **1.640** | 57.19 ms / 58.67 ms | **1.173** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=41340.442;dec_max_us=58702.856 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 99.0 | ok | 3897.9 us | 196.47 ms / 200.57 ms | **0.342** | 2138.88 ms / 2146.00 ms | **0.031** | +0 | E=1018 erasures; repairs=1018 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 99.0 | ok | 659.3 us | 82.12 ms / 84.16 ms | **0.817** | 82.55 ms / 83.34 ms | **0.813** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=1018;enc_samples=11;dec_samples=11;enc_max_us=84276.531;dec_max_us=83384.328 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 99.0 | ok | 34.16 ms | 36.76 ms / 37.02 ms | **1.826** | 59.56 ms / 65.18 ms | **1.127** | +0 | reuseOpt steady-state; repairs=1018;enc_samples=11;dec_samples=11;enc_max_us=37024.010;dec_max_us=65580.062 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 99.0 | ok | 33.74 ms | 45.61 ms / 46.14 ms | **1.471** | 62.15 ms / 62.96 ms | **1.080** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1018;enc_samples=11;dec_samples=11;enc_max_us=46174.388;dec_max_us=63020.092 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 5.0 | ok | 16.48 ms | 176.84 ms / 183.95 ms | **1.518** | 237.86 ms / 251.39 ms | **1.129** | +0 | E=198 erasures; repairs=198 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 5.0 | ok | 2862.8 us | 318.07 ms / 322.03 ms | **0.844** | 357.98 ms / 374.67 ms | **0.750** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=198;enc_samples=5;dec_samples=5;enc_max_us=322131.800;dec_max_us=375337.551;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 5.0 | ok | 150.54 ms | 118.62 ms / 121.11 ms | **2.263** | 226.07 ms / 227.04 ms | **1.187** | +0 | reuseOpt steady-state; repairs=198;enc_samples=11;dec_samples=5;enc_max_us=121160.139;dec_max_us=227066.732;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 5.0 | ok | 140.24 ms | 143.85 ms / 146.10 ms | **1.866** | 217.78 ms / 220.36 ms | **1.233** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=198;enc_samples=11;dec_samples=5;enc_max_us=146283.087;dec_max_us=220440.341;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 16.38 ms | 1667.94 ms / 1673.87 ms | **0.161** | 11238.39 ms / 11307.94 ms | **0.024** | +0 | E=2044 erasures; repairs=2044 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 0.0 us | 1661.74 ms / 1671.62 ms | **0.162** | 11386.43 ms / 11448.89 ms | **0.024** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2862.8 us | 344.85 ms / 348.23 ms | **0.778** | 385.76 ms / 390.65 ms | **0.696** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=2044;enc_samples=5;dec_samples=5;enc_max_us=348244.822;dec_max_us=390838.665;low_sample_p99 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2862.8 us | 343.49 ms / 346.58 ms | **0.781** | 345.55 ms / 350.16 ms | **0.777** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); aggregate across 1 cores;enc_samples=11;dec_samples=11;enc_max_us=346679.093;dec_max_us=350595.719 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 150.72 ms | 145.98 ms / 158.02 ms | **1.839** | 247.02 ms / 254.49 ms | **1.087** | +0 | reuseOpt steady-state; repairs=2044;enc_samples=11;dec_samples=5;enc_max_us=159278.483;dec_max_us=254717.952;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 148.22 ms / 149.06 ms | **1.811** | 248.45 ms / 251.28 ms | **1.081** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=149069.001;dec_max_us=251344.371 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 140.24 ms | 172.29 ms / 179.15 ms | **1.558** | 236.32 ms / 236.48 ms | **1.136** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2044;enc_samples=11;dec_samples=5;enc_max_us=179734.785;dec_max_us=236483.146;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 170.83 ms / 172.88 ms | **1.571** | 230.17 ms / 242.57 ms | **1.166** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=173021.661;dec_max_us=243772.689 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=4056 est_work=1236GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 99.0 | ok | 2862.8 us | 376.53 ms / 378.30 ms | **0.713** | 413.25 ms / 430.36 ms | **0.649** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=4056;enc_samples=5;dec_samples=5;enc_max_us=378327.841;dec_max_us=430937.059;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 99.0 | ok | 150.65 ms | 172.89 ms / 174.02 ms | **1.553** | 264.81 ms / 267.58 ms | **1.014** | +0 | reuseOpt steady-state; repairs=4056;enc_samples=11;dec_samples=5;enc_max_us=174104.251;dec_max_us=267598.056;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 99.0 | ok | 140.38 ms | 202.26 ms / 202.65 ms | **1.327** | 259.79 ms / 264.90 ms | **1.033** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=4056;enc_samples=5;dec_samples=5;enc_max_us=202661.635;dec_max_us=265078.976;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 5.0 | ok | 73.58 ms | 2891.84 ms / 2899.53 ms | **0.371** | 4169.32 ms / 4182.77 ms | **0.258** | +0 | E=816 erasures; repairs=816 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 5.0 | ok | 14.59 ms | 1383.67 ms / 1392.33 ms | **0.776** | 1389.00 ms / 1404.78 ms | **0.773** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=816;enc_samples=3;dec_samples=3;enc_max_us=1392504.898;dec_max_us=1405102.710;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 5.0 | ok | 656.60 ms | 566.61 ms / 571.00 ms | **1.895** | 980.42 ms / 981.88 ms | **1.095** | +0 | reuseOpt steady-state; repairs=816;enc_samples=5;dec_samples=4;enc_max_us=571097.918;dec_max_us=981909.147;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 5.0 | ok | 548.29 ms | 562.85 ms / 564.41 ms | **1.908** | 831.87 ms / 835.59 ms | **1.291** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=816;enc_samples=5;dec_samples=4;enc_max_us=564415.252;dec_max_us=835707.011;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=8078 est_work=5536GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 50.0 | ok | 14.59 ms | 1468.10 ms / 1510.85 ms | **0.731** | 1471.36 ms / 1474.42 ms | **0.730** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=8078;enc_samples=3;dec_samples=3;enc_max_us=1511718.767;dec_max_us=1474485.199;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 50.0 | ok | 660.40 ms | 648.76 ms / 650.67 ms | **1.655** | 1106.20 ms / 1111.78 ms | **0.971** | +0 | reuseOpt steady-state; repairs=8078;enc_samples=5;dec_samples=3;enc_max_us=650702.000;dec_max_us=1111889.879;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 50.0 | ok | 549.95 ms | 673.50 ms / 679.91 ms | **1.594** | 915.91 ms / 919.25 ms | **1.172** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=8078;enc_samples=5;dec_samples=4;enc_max_us=680136.301;dec_max_us=919328.789;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=16229 est_work=20864GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 99.0 | ok | 14.59 ms | 1620.68 ms / 1641.99 ms | **0.662** | 1599.95 ms / 1604.04 ms | **0.671** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=16229;enc_samples=3;dec_samples=3;enc_max_us=1642423.566;dec_max_us=1604125.441;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 99.0 | ok | 663.89 ms | 768.78 ms / 771.36 ms | **1.397** | 1148.91 ms / 1154.33 ms | **0.935** | +0 | reuseOpt steady-state; repairs=16229;enc_samples=4;dec_samples=3;enc_max_us=771427.537;dec_max_us=1154441.136;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 99.0 | ok | 548.78 ms | 792.78 ms / 792.98 ms | **1.354** | 1008.28 ms / 1013.19 ms | **1.065** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=16229;enc_samples=4;dec_samples=3;enc_max_us=792983.471;dec_max_us=1013290.480;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 5.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=2453 est_work=1404GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 5.0 | ok | 60.49 ms | 4617.43 ms / 4654.76 ms | **0.710** | 4627.31 ms / 4638.93 ms | **0.708** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=2453;enc_samples=3;dec_samples=3;enc_max_us=4655522.715;dec_max_us=4639168.384;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 5.0 | ok | 2336.21 ms | 2029.50 ms / 2032.16 ms | **1.615** | 3366.52 ms / 3402.83 ms | **0.973** | +0 | reuseOpt steady-state; repairs=2453;enc_samples=3;dec_samples=3;enc_max_us=2032211.551;dec_max_us=3403568.771;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 5.0 | ok | 2068.99 ms | 2121.86 ms / 2134.46 ms | **1.544** | 2983.11 ms / 2996.19 ms | **1.099** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2453;enc_samples=3;dec_samples=3;enc_max_us=2134715.788;dec_max_us=2996457.579;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=24858 est_work=55798GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 50.0 | ok | 60.49 ms | 4993.37 ms / 5017.72 ms | **0.656** | 5005.93 ms / 5014.43 ms | **0.654** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=24858;enc_samples=3;dec_samples=3;enc_max_us=5018215.834;dec_max_us=5014600.765;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 50.0 | ok | 2324.94 ms | 2414.04 ms / 2419.92 ms | **1.357** | 3693.54 ms / 3731.57 ms | **0.887** | +0 | reuseOpt steady-state; repairs=24858;enc_samples=3;dec_samples=3;enc_max_us=2420043.738;dec_max_us=3732346.919;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 50.0 | ok | 2099.91 ms | 2499.82 ms / 2500.10 ms | **1.311** | 3149.16 ms / 3149.63 ms | **1.040** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=24858;enc_samples=3;dec_samples=3;enc_max_us=2500105.448;dec_max_us=3149640.476;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=49498 est_work=221265GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 99.0 | ok | 60.49 ms | 5438.16 ms / 5444.90 ms | **0.603** | 5410.09 ms / 5467.84 ms | **0.606** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=49498;enc_samples=3;dec_samples=3;enc_max_us=5445041.096;dec_max_us=5469022.835;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 99.0 | ok | 2351.18 ms | 2824.82 ms / 2840.38 ms | **1.160** | 4026.33 ms / 4038.31 ms | **0.814** | +0 | reuseOpt steady-state; repairs=49498;enc_samples=3;dec_samples=3;enc_max_us=2840697.081;dec_max_us=4038558.356;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 99.0 | ok | 2075.46 ms | 2922.61 ms / 2938.82 ms | **1.121** | 3441.38 ms / 3453.50 ms | **0.952** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=49498;enc_samples=3;dec_samples=3;enc_max_us=2939151.231;dec_max_us=3453749.608;low_sample_p99 |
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
| `wirehair` | `wirehair_v1_reuse` | 1024 | 1408 | 1000000 | `ok` | 3.216 | 1.538 | +0 | reuseOpt steady-state; repairs=1024;enc_samples=501;dec_samples=267;enc_max_us=615.108;dec_max_us=967.624 |
| `wirehair` | `wirehair_v2_borrowed` | 1024 | 1408 | 1000000 | `ok` | 2.096 | 2.150 | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1024;enc_samples=363;dec_samples=372;enc_max_us=726.204;dec_max_us=704.602 |
| `raptorq` | `cberner_raptorq_plan` | 1024 | 1408 | 1000000 | `ok` | 2.617 | 1.219 | +0 | cached SourceBlockEncodingPlan; repairs=1024;enc_samples=453;dec_samples=212;enc_max_us=583.301;dec_max_us=1205.320 |
| `fecal` | `fecal_siamese_block` | 1024 | 1408 | 1000000 | `ok` | 0.799 | 0.049 | +0 | E=1024 erasures; repairs=1024 |

### Mode 1 Multi-Core Scaling (Multi-Stream across Physical Cores)

| Codec | Variant | Threads | K | S | Loss % | Aggregate Enc GB/s | Aggregate Dec GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `fecal` | `fecal_siamese_block` | 1 | 1024 | 1408 | 50.0 | **1.537** | **0.167** |
| `fecal` | `fecal_siamese_block` | 8 | 1024 | 1408 | 50.0 | **12.05** | **1.286** |
| `fecal` | `fecal_siamese_block` | 32 | 1024 | 1408 | 50.0 | **39.13** | **4.427** |
| `fecal` | `fecal_siamese_block` | 64 | 1024 | 1408 | 50.0 | **53.57** | **7.098** |
| `fecal` | `fecal_siamese_block` | 1 | 1024 | 65536 | 50.0 | **0.715** | **0.196** |
| `fecal` | `fecal_siamese_block` | 8 | 1024 | 65536 | 50.0 | **0.761** | **0.145** |
| `fecal` | `fecal_siamese_block` | 32 | 1024 | 65536 | 50.0 | **2.187** | **0.339** |
| `fecal` | `fecal_siamese_block` | 64 | 1024 | 65536 | 50.0 | **2.297** | **0.334** |
| `fecal` | `fecal_siamese_block` | 1 | 4096 | 1408 | 50.0 | **0.355** | **0.033** |
| `fecal` | `fecal_siamese_block` | 8 | 4096 | 1408 | 50.0 | **0.754** | **0.230** |
| `fecal` | `fecal_siamese_block` | 32 | 4096 | 1408 | 50.0 | **2.185** | **0.799** |
| `fecal` | `fecal_siamese_block` | 64 | 4096 | 1408 | 50.0 | **3.418** | **1.244** |
| `fecal` | `fecal_siamese_block` | 1 | 4096 | 65536 | 50.0 | **0.162** | **0.024** |
| `fecal` | `fecal_siamese_block` | 8 | 4096 | 65536 | 50.0 | **0.189** | **0.028** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 1024 | 1408 | 50.0 | **3.366** | **1.228** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 1024 | 1408 | 50.0 | **17.27** | **4.323** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 1024 | 1408 | 50.0 | **51.66** | **11.92** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 1024 | 1408 | 50.0 | **56.14** | **14.89** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 1024 | 65536 | 50.0 | **0.906** | **0.871** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 1024 | 65536 | 50.0 | **1.409** | **1.387** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 1024 | 65536 | 50.0 | **3.098** | **3.018** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 1024 | 65536 | 50.0 | **3.178** | **3.093** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 4096 | 1408 | 50.0 | **2.845** | **1.063** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 4096 | 1408 | 50.0 | **3.887** | **1.999** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 4096 | 1408 | 50.0 | **9.481** | **4.933** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 4096 | 1408 | 50.0 | **10.79** | **5.512** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 4096 | 65536 | 50.0 | **0.781** | **0.777** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 4096 | 65536 | 50.0 | **1.208** | **1.215** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 4096 | 65536 | 50.0 | **2.690** | **2.695** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 4096 | 65536 | 50.0 | **2.764** | **2.736** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 1024 | 1408 | 50.0 | **3.691** | **1.625** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 1024 | 1408 | 50.0 | **23.83** | **7.874** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 1024 | 1408 | 50.0 | **82.10** | **22.45** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 1024 | 1408 | 50.0 | **132.18** | **28.87** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 1024 | 65536 | 50.0 | **2.131** | **1.190** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 1024 | 65536 | 50.0 | **2.357** | **2.010** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 1024 | 65536 | 50.0 | **5.870** | **5.081** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 1024 | 65536 | 50.0 | **6.080** | **5.314** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 4096 | 1408 | 50.0 | **2.800** | **1.354** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 4096 | 1408 | 50.0 | **4.956** | **3.120** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 4096 | 1408 | 50.0 | **12.77** | **7.880** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 4096 | 1408 | 50.0 | **14.60** | **8.631** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 4096 | 65536 | 50.0 | **1.811** | **1.081** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 4096 | 65536 | 50.0 | **2.041** | **1.753** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 4096 | 65536 | 50.0 | **5.057** | **4.355** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 4096 | 65536 | 50.0 | **5.207** | **4.505** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 1024 | 1408 | 50.0 | **2.557** | **2.205** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 1024 | 1408 | 50.0 | **16.37** | **7.603** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 1024 | 1408 | 50.0 | **53.27** | **21.68** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 1024 | 1408 | 50.0 | **88.30** | **27.18** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 1024 | 65536 | 50.0 | **1.640** | **1.173** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 1024 | 65536 | 50.0 | **2.096** | **1.695** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 1024 | 65536 | 50.0 | **5.586** | **4.156** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 1024 | 65536 | 50.0 | **6.095** | **4.573** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 4096 | 1408 | 50.0 | **2.292** | **2.224** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 4096 | 1408 | 50.0 | **3.833** | **3.011** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 4096 | 1408 | 50.0 | **10.81** | **7.398** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 4096 | 1408 | 50.0 | **13.36** | **8.171** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 4096 | 65536 | 50.0 | **1.571** | **1.166** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 4096 | 65536 | 50.0 | **1.881** | **1.622** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 4096 | 65536 | 50.0 | **5.014** | **4.044** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 4096 | 65536 | 50.0 | **5.445** | **4.364** |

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

### Mode 2 Multi-Core Scaling (Multi-Stream across Physical Cores)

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

## 5. Fixed-Rate MDS Ceiling Baselines ("Rateless Tax" Sanity Check)

### 1-Core Fixed-Rate MDS Ceiling — S = 1408 B

| Codec | Variant | ISA | K | R | Status | Setup | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 6 | ok | 283.4 us | 1.1 us / 1.1 us | **84.85** | 2.5 us / 2.7 us | **36.13** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=24000;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 6 | ok | 719.0 us | 0.9 us / 1.0 us | **99.83** | 2.2 us / 2.5 us | **40.98** | engine=Regime1_LCH_GF256;ws_bytes=24000;enc_inner_reps=512;dec_inner_reps=512;enc_samples=501;dec_samples=219;orig=private |
| `cheetah` | `avx2` | `AVX2` | 64 | 6 | ok | 1.8 us | 3.7 us / 4.1 us | **24.32** | 5.8 us / 5.9 us | **15.52** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=27328;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 280.5 us | 1.4 us / 1.5 us | **62.49** | 3.5 us / 3.6 us | **25.42** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=24000;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 610.6 us | 1.3 us / 1.4 us | **69.29** | 3.1 us / 3.1 us | **29.17** | engine=Regime1_LCH_GF256;ws_bytes=24000;enc_inner_reps=512;dec_inner_reps=485;enc_samples=370;dec_samples=167;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 3.4 us | 2.3 us / 2.3 us | **39.13** | 4.8 us / 4.9 us | **18.94** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.91;plan_setup_us=2.50;oneshot_dec_p50_us=6.98;scratch_bytes=34368;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 19.3 us | 2.3 us / 2.3 us | **38.93** | 4.8 us / 4.9 us | **18.91** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=34368;enc_inner_reps=512;dec_inner_reps=314;enc_samples=212;dec_samples=167;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 6 | ok | 2.2 us | 2.1 us / 2.2 us | **42.05** | 4.7 us / 4.8 us | **19.18** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.34;plan_setup_us=1.88;oneshot_dec_p50_us=6.88;scratch_bytes=34368;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 2.3 us | 1.7 us / 1.8 us | **52.30** | 4.1 us / 4.2 us | **21.73** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.36;plan_setup_us=1.93;oneshot_dec_p50_us=6.29;scratch_bytes=34368;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 7.4 us | 1.8 us / 2.0 us | **50.95** | 4.1 us / 4.2 us | **22.16** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=34368;enc_inner_reps=512;dec_inner_reps=358;enc_samples=273;dec_samples=172;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 64 | ok | 280.1 us | 3.5 us / 3.6 us | **25.49** | 3.9 us / 4.1 us | **23.01** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=182784;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 64 | ok | 331.2 us | 3.3 us / 3.6 us | **27.33** | 3.5 us / 3.6 us | **25.45** | engine=Regime1_LCH_GF256;ws_bytes=182784;enc_inner_reps=512;dec_inner_reps=442;enc_samples=145;dec_samples=160;orig=private |
| `cheetah` | `avx2` | `AVX2` | 64 | 64 | ok | 1.7 us | 9.7 us / 9.9 us | **9.267** | 11.4 us / 11.6 us | **7.934** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=185472;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 279.8 us | 4.5 us / 4.6 us | **20.04** | 5.1 us / 5.2 us | **17.82** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=182784;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 554.1 us | 4.4 us / 5.1 us | **20.56** | 4.5 us / 4.8 us | **20.23** | engine=Regime1_LCH_GF256;ws_bytes=182784;enc_inner_reps=358;dec_inner_reps=368;enc_samples=157;dec_samples=153;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 8.5 us | 7.0 us / 7.0 us | **12.95** | 10.0 us / 10.2 us | **8.989** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=7.69;plan_setup_us=0.82;oneshot_dec_p50_us=11.00;scratch_bytes=185344;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 15.0 us | 7.2 us / 8.2 us | **12.50** | 9.7 us / 9.9 us | **9.306** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=185344;enc_inner_reps=234;dec_inner_reps=184;enc_samples=147;dec_samples=141;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 64 | ok | 1.1 us | 6.2 us / 6.3 us | **14.49** | 9.8 us / 10.0 us | **9.209** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.16;plan_setup_us=0.94;oneshot_dec_p50_us=10.95;scratch_bytes=185344;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 1.3 us | 4.9 us / 5.0 us | **18.48** | 7.6 us / 8.5 us | **11.86** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.39;plan_setup_us=0.94;oneshot_dec_p50_us=8.84;scratch_bytes=185344;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 6.7 us | 4.5 us / 5.3 us | **20.06** | 6.3 us / 6.3 us | **14.32** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=185344;enc_inner_reps=358;dec_inner_reps=221;enc_samples=154;dec_samples=180;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 307.0 us | 51.5 us / 57.8 us | **28.00** | 97.8 us / 109.5 us | **14.74** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=380416;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 620.2 us | 51.4 us / 56.5 us | **28.06** | 97.6 us / 101.5 us | **14.77** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=380416;enc_inner_reps=26;dec_inner_reps=19;enc_samples=185;dec_samples=135;orig=private |
| `cheetah` | `avx2` | `AVX2` | 1024 | 102 | ok | 32.2 us | 117.4 us / 120.6 us | **12.28** | 246.2 us / 249.1 us | **5.857** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=384960;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 270.4 us | 65.3 us / 67.2 us | **22.08** | 120.8 us / 123.1 us | **11.93** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=380416;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 704.1 us | 69.5 us / 75.4 us | **20.76** | 122.0 us / 136.3 us | **11.82** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=380416;enc_inner_reps=24;dec_inner_reps=14;enc_samples=149;dec_samples=146;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 82.4 us | 142.0 us / 149.7 us | **10.16** | 296.4 us / 299.3 us | **4.864** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.52;plan_setup_us=78.84;oneshot_dec_p50_us=375.06;scratch_bytes=557760;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 157.5 us | 154.2 us / 187.0 us | **9.352** | 281.1 us / 286.0 us | **5.128** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=557760;enc_inner_reps=11;dec_inner_reps=7;enc_samples=145;dec_samples=127;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 102 | ok | 91.5 us | 122.7 us / 125.5 us | **11.75** | 264.2 us / 267.0 us | **5.458** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.50;plan_setup_us=87.98;oneshot_dec_p50_us=352.50;scratch_bytes=557760;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 90.1 us | 79.5 us / 91.3 us | **18.12** | 199.4 us / 201.8 us | **7.232** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.50;plan_setup_us=86.61;oneshot_dec_p50_us=287.43;scratch_bytes=557760;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 174.3 us | 83.0 us / 98.2 us | **17.37** | 182.4 us / 183.1 us | **7.903** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=557760;enc_inner_reps=20;dec_inner_reps=11;enc_samples=149;dec_samples=125;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 264.0 us | 130.1 us / 133.2 us | **11.08** | 133.3 us / 135.8 us | **10.82** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=501;dec_samples=501 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 684.4 us | 141.1 us / 168.5 us | **10.22** | 138.1 us / 138.7 us | **10.44** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=708672;enc_inner_reps=12;dec_inner_reps=15;enc_samples=145;dec_samples=121;orig=private |
| `cheetah` | `avx2` | `AVX2` | 1024 | 1024 | ok | 31.6 us | 254.2 us / 257.5 us | **5.671** | 292.9 us / 313.3 us | **4.923** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1081344;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 274.9 us | 166.3 us / 187.9 us | **8.671** | 169.7 us / 173.5 us | **8.498** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 551.7 us | 179.8 us / 201.5 us | **8.021** | 174.7 us / 176.9 us | **8.254** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=708672;enc_inner_reps=10;dec_inner_reps=12;enc_samples=137;dec_samples=120;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 14.7 us | 333.5 us / 336.2 us | **4.324** | 380.9 us / 384.2 us | **3.785** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.41;plan_setup_us=12.30;oneshot_dec_p50_us=394.00;scratch_bytes=2965504;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 27.9 us | 353.6 us / 414.6 us | **4.078** | 378.8 us / 380.6 us | **3.806** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=2965504;enc_inner_reps=5;dec_inner_reps=6;enc_samples=140;dec_samples=110;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 1024 | ok | 23.1 us | 287.1 us / 290.0 us | **5.022** | 336.8 us / 339.5 us | **4.280** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.39;plan_setup_us=20.75;oneshot_dec_p50_us=358.31;scratch_bytes=2965504;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 23.2 us | 179.2 us / 181.4 us | **8.045** | 237.1 us / 241.0 us | **6.081** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.49;plan_setup_us=20.71;oneshot_dec_p50_us=258.37;scratch_bytes=2965504;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 43.6 us | 190.4 us / 219.0 us | **7.571** | 233.4 us / 235.3 us | **6.176** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=2965504;enc_inner_reps=9;dec_inner_reps=9;enc_samples=144;dec_samples=119;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 296.4 us | 323.0 us / 333.9 us | **17.86** | 626.4 us / 634.2 us | **9.207** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=501;dec_samples=399 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 600.4 us | 342.0 us / 381.5 us | **16.86** | 626.6 us / 637.3 us | **9.203** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=734016;enc_inner_reps=5;dec_inner_reps=3;enc_samples=145;dec_samples=133;orig=private |
| `cheetah` | `avx2` | `AVX2` | 4096 | 410 | ok | 187.4 us | 638.2 us / 640.0 us | **9.037** | 1498.7 us / 1514.2 us | **3.848** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1146560;enc_samples=392;dec_samples=167 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 301.4 us | 428.0 us / 432.5 us | **13.47** | 757.1 us / 762.8 us | **7.617** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=501;dec_samples=331 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 648.9 us | 422.1 us / 478.7 us | **13.66** | 775.0 us / 778.2 us | **7.441** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=734016;enc_inner_reps=5;dec_inner_reps=3;enc_samples=117;dec_samples=108;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 397.1 us | 725.7 us / 733.4 us | **7.947** | 1557.6 us / 1564.4 us | **3.703** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.85;plan_setup_us=383.25;oneshot_dec_p50_us=1966.56;scratch_bytes=2233728;enc_samples=345;dec_samples=161 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 633.4 us | 809.6 us / 858.1 us | **7.123** | 1484.0 us / 1488.0 us | **3.886** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=2233728;enc_inner_reps=3;dec_inner_reps=2;enc_samples=104;dec_samples=85;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 410 | ok | 423.1 us | 630.4 us / 710.8 us | **9.149** | 1392.3 us / 1422.3 us | **4.142** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.73;plan_setup_us=409.32;oneshot_dec_p50_us=1831.52;scratch_bytes=2233728;enc_samples=388;dec_samples=180 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 421.2 us | 390.9 us / 409.3 us | **14.75** | 1029.5 us / 1033.3 us | **5.602** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.73;plan_setup_us=407.47;oneshot_dec_p50_us=1472.33;scratch_bytes=2233728;enc_samples=501;dec_samples=243 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 687.2 us | 413.8 us / 494.6 us | **13.94** | 953.2 us / 957.2 us | **6.050** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=2233728;enc_inner_reps=4;dec_inner_reps=2;enc_samples=149;dec_samples=132;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 294.7 us | 530.0 us / 1010.1 us | **10.88** | 536.9 us / 540.5 us | **10.74** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=5980224;enc_samples=449;dec_samples=466 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 849.7 us | 538.6 us / 598.5 us | **10.71** | 562.9 us / 568.1 us | **10.24** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=5980224;enc_inner_reps=3;dec_inner_reps=4;enc_samples=154;dec_samples=111;orig=private |
| `cheetah` | `avx2` | `AVX2` | 4096 | 4096 | ok | 181.3 us | 1269.0 us / 1287.8 us | **4.545** | 1449.6 us / 1466.6 us | **3.978** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=11665408;enc_samples=197;dec_samples=173 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 306.6 us | 679.6 us / 682.4 us | **8.486** | 693.0 us / 697.8 us | **8.322** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=5980224;enc_samples=368;dec_samples=360 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 534.0 us | 685.1 us / 777.3 us | **8.418** | 710.0 us / 720.6 us | **8.122** | engine=Regime2B_TowerLCH_GF65536;ws_bytes=5980224;enc_inner_reps=3;dec_inner_reps=3;enc_samples=119;dec_samples=118;orig=private |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 56.5 us | 1561.3 us / 1566.9 us | **3.694** | 1828.8 us / 1851.5 us | **3.154** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.36;plan_setup_us=47.10;oneshot_dec_p50_us=1876.37;scratch_bytes=11862016;enc_samples=161;dec_samples=137 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 83.1 us | 1671.4 us / 1887.4 us | **3.450** | 1830.0 us / 1844.2 us | **3.151** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=11862016;enc_inner_reps=1;dec_inner_reps=1;enc_samples=148;dec_samples=137;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 4096 | ok | 90.7 us | 1369.1 us / 1409.6 us | **4.212** | 1603.3 us / 1622.8 us | **3.597** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.41;plan_setup_us=81.29;oneshot_dec_p50_us=1688.17;scratch_bytes=11862016;enc_samples=183;dec_samples=156 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 90.6 us | 845.2 us / 943.0 us | **6.823** | 1136.0 us / 1147.9 us | **5.077** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.41;plan_setup_us=81.18;oneshot_dec_p50_us=1185.54;scratch_bytes=11862016;enc_samples=297;dec_samples=221 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 113.7 us | 879.3 us / 996.9 us | **6.559** | 1101.4 us / 1178.3 us | **5.236** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=11862016;enc_inner_reps=2;dec_inner_reps=2;enc_samples=139;dec_samples=114;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 1638 | ok | 394.5 us | 1652.3 us / 1871.3 us | **13.96** | 3525.7 us / 3634.0 us | **6.543** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=6080512;enc_samples=150;dec_samples=71 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 1638 | ok | 888.1 us | 3325.9 us / 3408.5 us | **6.936** | 7905.2 us / 7971.5 us | **2.918** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1440192;enc_samples=76;dec_samples=32 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 447.4 us | 1955.0 us / 2366.7 us | **11.80** | 4021.2 us / 4265.7 us | **5.737** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=6080512;enc_samples=127;dec_samples=62 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 1875.4 us | 3742.2 us / 3784.1 us | **6.165** | 8603.9 us / 14.07 ms | **2.681** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=54.27;plan_setup_us=1821.11;oneshot_dec_p50_us=10478.35;scratch_bytes=8932032;enc_samples=67;dec_samples=28 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 2738.5 us | 3764.4 us / 4307.7 us | **6.128** | 8228.4 us / 8401.6 us | **2.804** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=8932032;enc_inner_reps=1;dec_inner_reps=1;enc_samples=65;dec_samples=31;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 1638 | ok | 2028.8 us | 3588.6 us / 3734.2 us | **6.428** | 7886.0 us / 7981.9 us | **2.925** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=54.00;plan_setup_us=1974.85;oneshot_dec_p50_us=9932.35;scratch_bytes=8932032;enc_samples=70;dec_samples=32 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 2023.2 us | 2454.1 us / 2578.2 us | **9.400** | 5671.9 us / 5931.5 us | **4.067** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=54.04;plan_setup_us=1969.18;oneshot_dec_p50_us=7606.95;scratch_bytes=8932032;enc_samples=102;dec_samples=44 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 2387.9 us | 2424.0 us / 2839.3 us | **9.517** | 5154.9 us / 5212.8 us | **4.475** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=8932032;enc_inner_reps=1;dec_inner_reps=1;enc_samples=102;dec_samples=49;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 16384 | ok | 414.0 us | 3755.3 us / 3826.6 us | **6.143** | 4357.1 us / 4443.2 us | **5.295** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=67;dec_samples=58 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 16384 | ok | 871.0 us | 7259.4 us / 7330.2 us | **3.178** | 8359.4 us / 8848.4 us | **2.760** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17301504;enc_samples=35;dec_samples=30 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 432.8 us | 4828.4 us / 4940.9 us | **4.778** | 5669.4 us / 5753.9 us | **4.069** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=52;dec_samples=45 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 234.7 us | 10.63 ms / 10.73 ms | **2.169** | 14.05 ms / 14.44 ms | **1.641** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=37.27;plan_setup_us=197.42;oneshot_dec_p50_us=14338.53;scratch_bytes=47448064;enc_samples=24;dec_samples=18 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 279.6 us | 10.10 ms / 10.41 ms | **2.284** | 14.09 ms / 15.31 ms | **1.638** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=47448064;enc_inner_reps=1;dec_inner_reps=1;enc_samples=25;dec_samples=18;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 16384 | ok | 366.0 us | 9183.9 us / 9307.5 us | **2.512** | 12.81 ms / 12.92 ms | **1.800** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.70;plan_setup_us=329.30;oneshot_dec_p50_us=13515.83;scratch_bytes=47448064;enc_samples=28;dec_samples=20 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 364.2 us | 6365.2 us / 6504.3 us | **3.624** | 10.35 ms / 11.26 ms | **2.229** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.73;plan_setup_us=327.45;oneshot_dec_p50_us=10725.52;scratch_bytes=47448064;enc_samples=40;dec_samples=24 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 433.4 us | 5979.2 us / 6116.1 us | **3.858** | 9643.3 us / 10.19 ms | **2.392** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=47448064;enc_inner_reps=1;dec_inner_reps=1;enc_samples=42;dec_samples=26;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 5000 | ok | 530.4 us | 10.43 ms / 10.49 ms | **6.752** | 17.25 ms / 17.40 ms | **4.080** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=24;dec_samples=15 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 5000 | ok | 1877.0 us | 14.72 ms / 17.24 ms | **4.784** | 29.85 ms / 30.15 ms | **2.358** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17731008;enc_samples=17;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 641.8 us | 12.79 ms / 13.08 ms | **5.505** | 20.25 ms / 20.36 ms | **3.476** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=20;dec_samples=13 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 5000 | ok | 7060.9 us | 17.65 ms / 17.82 ms | **3.990** | 40.96 ms / 41.15 ms | **1.719** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=102.91;plan_setup_us=6957.98;oneshot_dec_p50_us=49195.74;scratch_bytes=32484032;enc_samples=15;dec_samples=11 |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 5000 | ok | 7280.0 us | 15.84 ms / 17.63 ms | **4.445** | 38.03 ms / 38.21 ms | **1.851** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=103.25;plan_setup_us=7176.70;oneshot_dec_p50_us=46765.88;scratch_bytes=32484032;enc_samples=16;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 7263.1 us | 10.68 ms / 10.89 ms | **6.593** | 26.89 ms / 27.14 ms | **2.618** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=102.96;plan_setup_us=7160.10;oneshot_dec_p50_us=35206.23;scratch_bytes=32484032;enc_samples=24;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 50000 | ok | 6.2 us | 25.65 ms / 25.94 ms | **2.745** | 70.68 ms / 70.88 ms | **0.996** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 50000 | ok | 6.2 us | 49.46 ms / 49.56 ms | **1.423** | 82.95 ms / 92.92 ms | **0.849** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 50000 | ok | 6.8 us | 24.21 ms / 24.59 ms | **2.908** | 46.53 ms / 46.80 ms | **1.513** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 6554 | ok | 6.1 us | 10.60 ms / 10.88 ms | **8.707** | 21.01 ms / 21.23 ms | **4.391** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=24;dec_samples=12 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 6554 | ok | 6.1 us | 20.45 ms / 21.67 ms | **4.511** | 43.14 ms / 43.30 ms | **2.139** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=13;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 6554 | ok | 6.1 us | 12.15 ms / 12.26 ms | **7.592** | 24.34 ms / 24.40 ms | **3.791** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=21;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 65536 | ok | 6.1 us | 21.86 ms / 22.50 ms | **4.222** | 29.72 ms / 29.85 ms | **3.105** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=12;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 65536 | ok | 6.1 us | 63.13 ms / 68.43 ms | **1.462** | 63.17 ms / 63.76 ms | **1.461** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 65536 | ok | 6.0 us | 25.08 ms / 25.75 ms | **3.679** | 27.74 ms / 27.95 ms | **3.326** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 26214 | ok | 7.1 us | 42.63 ms / 43.91 ms | **8.657** | 107.16 ms / 107.96 ms | **3.445** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 26214 | ok | 7.1 us | 136.47 ms / 136.64 ms | **2.705** | 294.15 ms / 298.33 ms | **1.255** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=11;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 26214 | ok | 7.3 us | 56.11 ms / 56.37 ms | **6.578** | 127.75 ms / 128.64 ms | **2.889** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 262144 | ok | 7.3 us | 106.83 ms / 108.66 ms | **3.455** | 107.62 ms / 108.12 ms | **3.430** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 262144 | ok | 7.1 us | 367.07 ms / 367.53 ms | **1.006** | 365.59 ms / 365.77 ms | **1.010** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 262144 | ok | 7.1 us | 118.49 ms / 118.85 ms | **3.115** | 120.49 ms / 122.75 ms | **3.063** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |

### 1-Core Fixed-Rate MDS Ceiling — S = 65536 B

| Codec | Variant | ISA | K | R | Status | Setup | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 6 | ok | 251.2 us | 77.8 us / 81.8 us | **53.88** | 86.6 us / 115.1 us | **48.42** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=67008;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2` | `AVX2` | 64 | 6 | ok | 1.6 us | 172.4 us / 177.7 us | **24.33** | 227.7 us / 255.1 us | **18.42** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=70336;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 248.0 us | 65.3 us / 67.1 us | **64.23** | 132.9 us / 136.1 us | **31.55** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=67008;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 4.0 us | 136.1 us / 145.0 us | **30.81** | 223.0 us / 235.6 us | **18.81** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=1.03;plan_setup_us=2.96;oneshot_dec_p50_us=225.61;scratch_bytes=1445184;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 6 | ok | 24.8 us | 125.8 us / 141.0 us | **33.33** | 226.8 us / 228.7 us | **18.49** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=1445184;enc_inner_reps=11;dec_inner_reps=9;enc_samples=177;dec_samples=123;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 6 | ok | 2.6 us | 120.4 us / 122.8 us | **34.84** | 217.6 us / 221.9 us | **19.28** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.58;plan_setup_us=2.01;oneshot_dec_p50_us=220.57;scratch_bytes=1445184;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 2.5 us | 111.5 us / 114.3 us | **37.60** | 201.0 us / 205.0 us | **20.87** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.38;plan_setup_us=2.08;oneshot_dec_p50_us=203.81;scratch_bytes=1445184;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 6 | ok | 22.7 us | 117.5 us / 130.1 us | **35.71** | 201.0 us / 202.0 us | **20.87** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=1445184;enc_inner_reps=10;dec_inner_reps=10;enc_samples=209;dec_samples=125;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 64 | 64 | ok | 247.7 us | 167.1 us / 183.2 us | **25.11** | 200.1 us / 206.5 us | **20.97** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=526848;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2` | `AVX2` | 64 | 64 | ok | 1.5 us | 392.8 us / 395.4 us | **10.68** | 426.3 us / 429.9 us | **9.839** | engine=Portable_LCH_GF256;plan_threads=1;ws_bytes=529536;enc_samples=501;dec_samples=501 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 256.5 us | 216.0 us / 238.6 us | **19.41** | 253.3 us / 257.1 us | **16.56** | engine=Regime1_LCH_GF256;plan_threads=1;ws_bytes=526848;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 8.7 us | 342.6 us / 346.3 us | **12.24** | 439.6 us / 445.9 us | **9.542** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=7.85;plan_setup_us=0.80;oneshot_dec_p50_us=441.76;scratch_bytes=8393728;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 64 | 64 | ok | 23.8 us | 352.0 us / 395.7 us | **11.92** | 441.2 us / 471.4 us | **9.506** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=8393728;enc_inner_reps=5;dec_inner_reps=4;enc_samples=140;dec_samples=141;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 64 | 64 | ok | 1.1 us | 306.1 us / 310.6 us | **13.70** | 413.9 us / 418.0 us | **10.13** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.17;plan_setup_us=0.97;oneshot_dec_p50_us=414.72;scratch_bytes=8393728;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 1.4 us | 236.8 us / 249.4 us | **17.71** | 328.6 us / 332.6 us | **12.76** | profile=LEGACY_HIGH_V1;field=GF8;N=128;codec_setup_us=0.41;plan_setup_us=0.96;oneshot_dec_p50_us=330.07;scratch_bytes=8393728;enc_samples=501;dec_samples=501 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 64 | 64 | ok | 9.4 us | 241.2 us / 274.2 us | **17.39** | 330.3 us / 343.6 us | **12.70** | profile=LEGACY_HIGH_V1;field=GF8;N=128;scratch_bytes=8393728;enc_inner_reps=7;dec_inner_reps=4;enc_samples=145;dec_samples=189;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 268.7 us | 5028.7 us / 5062.2 us | **13.35** | 7097.1 us / 7155.8 us | **9.456** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=50;dec_samples=36 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 102 | ok | 268.9 us | 5017.5 us / 5057.2 us | **13.38** | 7051.5 us / 7113.9 us | **9.517** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=50;dec_samples=36 |
| `cheetah` | `avx2` | `AVX2` | 1024 | 102 | ok | 32.2 us | 8111.7 us / 8442.4 us | **8.273** | 12.92 ms / 13.15 ms | **5.193** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1073088;enc_samples=31;dec_samples=20 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 271.8 us | 5809.5 us / 5850.3 us | **11.55** | 8404.0 us / 8755.7 us | **7.985** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=44;dec_samples=30 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 320.1 us | 5796.6 us / 6338.3 us | **11.58** | 8383.0 us / 8459.4 us | **8.005** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=675328;enc_samples=43;dec_samples=30 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 84.6 us | 7996.7 us / 9010.7 us | **8.392** | 12.76 ms / 12.87 ms | **5.260** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.54;plan_setup_us=81.06;oneshot_dec_p50_us=12871.26;scratch_bytes=23515584;enc_samples=31;dec_samples=20 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 102 | ok | 240.2 us | 7941.9 us / 7982.6 us | **8.450** | 12.85 ms / 12.95 ms | **5.224** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=23515584;enc_inner_reps=1;dec_inner_reps=1;enc_samples=32;dec_samples=20;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 102 | ok | 92.9 us | 6953.4 us / 7007.2 us | **9.651** | 11.50 ms / 11.67 ms | **5.835** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.56;plan_setup_us=89.37;oneshot_dec_p50_us=11622.12;scratch_bytes=23515584;enc_samples=36;dec_samples=22 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 92.4 us | 5210.5 us / 5266.9 us | **12.88** | 8862.9 us / 9540.8 us | **7.572** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=3.56;plan_setup_us=88.80;oneshot_dec_p50_us=9064.68;scratch_bytes=23515584;enc_samples=48;dec_samples=29 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 102 | ok | 254.3 us | 5141.8 us / 5268.9 us | **13.05** | 8931.7 us / 8998.9 us | **7.514** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=23515584;enc_inner_reps=1;dec_inner_reps=1;enc_samples=49;dec_samples=29;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 270.5 us | 9725.4 us / 10.28 ms | **6.900** | 10.85 ms / 10.92 ms | **6.186** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=26;dec_samples=24 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 1024 | 1024 | ok | 320.8 us | 9762.3 us / 9804.4 us | **6.874** | 10.82 ms / 10.90 ms | **6.204** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=26;dec_samples=24 |
| `cheetah` | `avx2` | `AVX2` | 1024 | 1024 | ok | 30.3 us | 16.61 ms / 18.03 ms | **4.040** | 16.94 ms / 17.03 ms | **3.961** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1081344;enc_samples=15;dec_samples=15 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 273.8 us | 11.47 ms / 11.64 ms | **5.851** | 12.69 ms / 13.07 ms | **5.289** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=22;dec_samples=20 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 328.1 us | 11.44 ms / 11.68 ms | **5.864** | 12.69 ms / 12.79 ms | **5.288** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=708672;enc_samples=22;dec_samples=20 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 15.0 us | 20.59 ms / 21.39 ms | **3.259** | 23.23 ms / 23.60 ms | **2.889** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.40;plan_setup_us=12.56;oneshot_dec_p50_us=23160.63;scratch_bytes=134299648;enc_samples=13;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 1024 | 1024 | ok | 29.7 us | 19.98 ms / 20.07 ms | **3.358** | 23.02 ms / 23.19 ms | **2.915** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=16859136;enc_inner_reps=1;dec_inner_reps=1;enc_samples=13;dec_samples=11;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 1024 | 1024 | ok | 22.7 us | 24.24 ms / 24.64 ms | **2.769** | 29.95 ms / 30.99 ms | **2.241** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.35;plan_setup_us=20.38;oneshot_dec_p50_us=30062.47;scratch_bytes=134299648;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 22.8 us | 13.04 ms / 13.29 ms | **5.148** | 14.92 ms / 15.21 ms | **4.497** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;codec_setup_us=2.35;plan_setup_us=20.48;oneshot_dec_p50_us=14945.02;scratch_bytes=134299648;enc_samples=20;dec_samples=17 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 1024 | 1024 | ok | 40.7 us | 13.31 ms / 13.35 ms | **5.042** | 15.03 ms / 15.23 ms | **4.465** | profile=LEGACY_HIGH_V1;field=GF16;N=2048;scratch_bytes=16859136;enc_inner_reps=1;dec_inner_reps=1;enc_samples=19;dec_samples=17;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 294.8 us | 33.56 ms / 33.61 ms | **7.999** | 46.27 ms / 47.23 ms | **5.802** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 410 | ok | 304.5 us | 33.60 ms / 34.15 ms | **7.989** | 46.50 ms / 46.57 ms | **5.773** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 4096 | 410 | ok | 179.5 us | 41.19 ms / 48.83 ms | **6.517** | 72.02 ms / 72.27 ms | **3.727** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1146560;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 297.1 us | 38.67 ms / 38.90 ms | **6.942** | 54.32 ms / 54.53 ms | **4.942** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 352.6 us | 38.73 ms / 39.00 ms | **6.931** | 54.43 ms / 54.62 ms | **4.932** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=734016;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 392.0 us | 41.48 ms / 41.59 ms | **6.471** | 71.13 ms / 71.81 ms | **3.774** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.50;plan_setup_us=378.49;oneshot_dec_p50_us=71455.59;scratch_bytes=23709312;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 410 | ok | 449.5 us | 41.86 ms / 41.97 ms | **6.412** | 71.13 ms / 71.76 ms | **3.774** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=23709312;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 410 | ok | 428.8 us | 53.17 ms / 53.47 ms | **5.049** | 92.78 ms / 95.89 ms | **2.893** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.79;plan_setup_us=414.97;oneshot_dec_p50_us=93178.66;scratch_bytes=94193280;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 423.0 us | 28.30 ms / 29.23 ms | **9.487** | 48.69 ms / 49.53 ms | **5.513** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=13.67;plan_setup_us=409.34;oneshot_dec_p50_us=50896.88;scratch_bytes=23709312;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 410 | ok | 559.3 us | 28.61 ms / 28.94 ms | **9.383** | 48.13 ms / 48.42 ms | **5.577** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=23709312;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 293.2 us | 35.13 ms / 35.97 ms | **7.640** | 37.25 ms / 37.39 ms | **7.206** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 4096 | 4096 | ok | 350.3 us | 36.84 ms / 37.09 ms | **7.287** | 38.63 ms / 38.84 ms | **6.949** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 4096 | 4096 | ok | 178.6 us | 74.33 ms / 74.53 ms | **3.611** | 80.80 ms / 82.90 ms | **3.322** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=16908288;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 294.7 us | 41.87 ms / 42.25 ms | **6.410** | 44.92 ms / 45.01 ms | **5.976** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 347.0 us | 44.04 ms / 47.21 ms | **6.095** | 46.52 ms / 46.79 ms | **5.770** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=16990272;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 56.3 us | 112.17 ms / 112.65 ms | **2.393** | 112.71 ms / 113.81 ms | **2.382** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.22;plan_setup_us=47.10;oneshot_dec_p50_us=112709.61;scratch_bytes=537198592;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 4096 | 4096 | ok | 76.6 us | 112.51 ms / 113.10 ms | **2.386** | 113.29 ms / 120.31 ms | **2.369** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=17104896;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 4096 | 4096 | ok | 88.9 us | 143.88 ms / 146.22 ms | **1.866** | 160.70 ms / 161.26 ms | **1.670** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.24;plan_setup_us=79.62;oneshot_dec_p50_us=160541.15;scratch_bytes=537198592;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 88.9 us | 69.12 ms / 71.05 ms | **3.884** | 74.22 ms / 75.61 ms | **3.617** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;codec_setup_us=9.25;plan_setup_us=79.62;oneshot_dec_p50_us=74696.91;scratch_bytes=537198592;enc_samples=11;dec_samples=11 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 4096 | 4096 | ok | 115.1 us | 69.61 ms / 70.59 ms | **3.856** | 74.48 ms / 76.38 ms | **3.604** | profile=LEGACY_HIGH_V1;field=GF16;N=8192;scratch_bytes=17104896;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=11;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 1638 | ok | 393.6 us | 104.92 ms / 105.58 ms | **10.23** | 178.20 ms / 179.74 ms | **6.025** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=11;dec_samples=11 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 1638 | ok | 420.6 us | 109.46 ms / 110.16 ms | **9.809** | 183.60 ms / 184.08 ms | **5.848** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=11;dec_samples=11 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 1638 | ok | 879.1 us | 206.92 ms / 214.09 ms | **5.189** | 356.68 ms / 356.93 ms | **3.010** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=1440192;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 426.9 us | 124.89 ms / 136.19 ms | **8.598** | 206.45 ms / 207.28 ms | **5.201** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=11;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 498.2 us | 128.30 ms / 130.82 ms | **8.369** | 209.11 ms / 209.91 ms | **5.135** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17090560;enc_samples=11;dec_samples=5 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 1857.2 us | 215.01 ms / 218.39 ms | **4.994** | 374.31 ms / 383.25 ms | **2.869** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=53.30;plan_setup_us=1803.88;oneshot_dec_p50_us=377074.44;scratch_bytes=24345024;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 1638 | ok | 1942.0 us | 217.61 ms / 217.78 ms | **4.934** | 378.32 ms / 379.00 ms | **2.838** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=17372480;enc_inner_reps=1;dec_inner_reps=1;enc_samples=5;dec_samples=5;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 1638 | ok | 2009.8 us | 337.32 ms / 340.50 ms | **3.183** | 542.54 ms / 543.07 ms | **1.979** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=53.37;plan_setup_us=1956.40;oneshot_dec_p50_us=546273.82;scratch_bytes=376641984;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 2003.5 us | 141.12 ms / 145.80 ms | **7.609** | 249.95 ms / 252.63 ms | **4.296** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=53.20;plan_setup_us=1950.34;oneshot_dec_p50_us=252480.04;scratch_bytes=24345024;enc_samples=11;dec_samples=5 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 1638 | ok | 2360.2 us | 142.41 ms / 146.07 ms | **7.540** | 253.11 ms / 254.88 ms | **4.242** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=17372480;enc_inner_reps=1;dec_inner_reps=1;enc_samples=11;dec_samples=5;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 16384 | ok | 435.6 us | 213.28 ms / 213.58 ms | **5.034** | 224.35 ms / 253.31 ms | **4.786** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 16384 | 16384 | ok | 484.2 us | 220.93 ms / 221.61 ms | **4.860** | 231.01 ms / 232.26 ms | **4.648** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2` | `AVX2` | 16384 | 16384 | ok | 867.4 us | 348.29 ms / 350.21 ms | **3.083** | 372.84 ms / 374.29 ms | **2.880** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17301504;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 428.0 us | 258.02 ms / 294.26 ms | **4.162** | 276.92 ms / 280.53 ms | **3.877** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 412.6 us | 266.30 ms / 266.65 ms | **4.032** | 282.71 ms / 285.32 ms | **3.798** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17629248;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 228.8 us | 1064.07 ms / 1064.21 ms | **1.009** | 629.64 ms / 631.35 ms | **1.705** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.84;plan_setup_us=191.92;oneshot_dec_p50_us=610067.82;scratch_bytes=2148794368;enc_samples=3;dec_samples=5 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 16384 | 16384 | ok | 278.6 us | 1055.89 ms / 1065.64 ms | **1.017** | 632.22 ms / 635.54 ms | **1.698** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=18087936;enc_inner_reps=1;dec_inner_reps=1;enc_samples=3;dec_samples=5;orig=private |
| `leopard2` | `leo2_avx512` | `AVX512` | 16384 | 16384 | ok | 365.9 us | 687.15 ms / 691.37 ms | **1.563** | 751.74 ms / 754.85 ms | **1.428** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.83;plan_setup_us=329.05;oneshot_dec_p50_us=752912.65;scratch_bytes=2148794368;enc_samples=5;dec_samples=4 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 370.2 us | 644.26 ms / 650.86 ms | **1.667** | 443.04 ms / 445.76 ms | **2.424** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;codec_setup_us=36.94;plan_setup_us=333.24;oneshot_dec_p50_us=444192.89;scratch_bytes=2148794368;enc_samples=5;dec_samples=5 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 16384 | 16384 | ok | 395.0 us | 668.94 ms / 677.21 ms | **1.605** | 443.79 ms / 445.01 ms | **2.420** | profile=LEGACY_HIGH_V1;field=GF16;N=32768;scratch_bytes=18087936;enc_inner_reps=1;dec_inner_reps=1;enc_samples=5;dec_samples=5;orig=private |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 5000 | ok | 530.8 us | 505.37 ms / 516.87 ms | **6.484** | 799.57 ms / 799.96 ms | **4.098** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=5;dec_samples=4 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 5000 | ok | 1855.0 us | 735.09 ms / 735.61 ms | **4.458** | 1306.90 ms / 1313.05 ms | **2.507** | engine=Portable_TowerLCH_GF65536;plan_threads=1;ws_bytes=17731008;enc_samples=5;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 556.2 us | 658.93 ms / 669.00 ms | **4.973** | 965.24 ms / 966.08 ms | **3.395** | engine=Regime2B_TowerLCH_GF65536;plan_threads=1;ws_bytes=17660160;enc_samples=5;dec_samples=4 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 5000 | ok | 7026.9 us | 1262.13 ms / 1264.59 ms | **2.596** | 1921.29 ms / 1944.73 ms | **1.706** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=102.94;plan_setup_us=6923.98;oneshot_dec_p50_us=1953882.29;scratch_bytes=24272576;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 5000 | ok | 7307.0 us | 1305.88 ms / 1306.92 ms | **2.509** | 2160.92 ms / 2165.51 ms | **1.516** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=102.80;plan_setup_us=7204.18;oneshot_dec_p50_us=2161232.91;scratch_bytes=1403797184;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 5000 | ok | 7265.9 us | 865.52 ms / 865.85 ms | **3.786** | 1143.57 ms / 1150.50 ms | **2.865** | profile=LEGACY_HIGH_V1;field=GF16;N=65536;codec_setup_us=102.82;plan_setup_us=7163.10;oneshot_dec_p50_us=1149661.87;scratch_bytes=24272576;enc_samples=4;dec_samples=3 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 50000 | 50000 | ok | 6.2 us | 1635.78 ms / 1640.90 ms | **2.003** | 3179.90 ms / 3180.71 ms | **1.030** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 50000 | 50000 | ok | 6.2 us | 2554.21 ms / 2561.04 ms | **1.283** | 3523.38 ms / 3532.75 ms | **0.930** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 50000 | 50000 | ok | 6.2 us | 1500.51 ms / 1511.84 ms | **2.184** | 2334.72 ms / 2334.95 ms | **1.403** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20037248;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 50000 | 50000 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 6554 | ok | 7.0 us | 577.49 ms / 578.12 ms | **7.437** | 980.01 ms / 989.11 ms | **4.383** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=5;dec_samples=4 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 6554 | ok | 13.4 us | 612.81 ms / 619.28 ms | **7.009** | 1013.27 ms / 1015.41 ms | **4.239** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=5;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 6554 | ok | 6.3 us | 1000.87 ms / 1009.13 ms | **4.291** | 1780.57 ms / 1789.89 ms | **2.412** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 6554 | ok | 6.3 us | 704.81 ms / 705.31 ms | **6.094** | 1153.28 ms / 1154.42 ms | **3.724** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=5;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 6554 | ok | 15.3 us | 730.29 ms / 732.00 ms | **5.881** | 1169.07 ms / 1180.68 ms | **3.674** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=17721728;enc_samples=5;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 6554 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 65536 | ok | 6.4 us | 1592.67 ms / 1597.66 ms | **2.697** | 1978.55 ms / 1998.49 ms | **2.171** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 65536 | 65536 | ok | 7.2 us | 1618.99 ms / 1625.39 ms | **2.653** | 1986.14 ms / 1991.70 ms | **2.163** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 65536 | 65536 | ok | 6.3 us | 3289.83 ms / 3296.90 ms | **1.306** | 3317.87 ms / 3321.35 ms | **1.294** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 65536 | ok | 6.2 us | 1722.59 ms / 1723.01 ms | **2.493** | 1828.90 ms / 1842.11 ms | **2.348** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 65536 | 65536 | ok | 13.3 us | 1755.20 ms / 1762.77 ms | **2.447** | 1877.98 ms / 1899.57 ms | **2.287** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20316864;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 65536 | 65536 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 26214 | ok | 7.2 us | 3320.42 ms / 3336.28 ms | **5.174** | 5728.50 ms / 5738.72 ms | **2.999** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 26214 | ok | 7.2 us | 7395.94 ms / 7397.51 ms | **2.323** | 13115.91 ms / 13124.48 ms | **1.310** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 26214 | ok | 7.1 us | 4353.41 ms / 4356.78 ms | **3.946** | 6951.15 ms / 6970.13 ms | **2.471** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=20552832;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 26214 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `cheetah` | `auto_avx512_gfni` | `AVX512_GFNI` | 262144 | 262144 | ok | 7.0 us | 9232.92 ms / 9239.36 ms | **1.861** | 9395.83 ms / 9439.82 ms | **1.829** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2` | `AVX2` | 262144 | 262144 | ok | 7.3 us | 20243.49 ms / 20254.32 ms | **0.849** | 20207.55 ms / 20251.38 ms | **0.850** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=3;dec_samples=3 |
| `cheetah` | `avx2_gfni` | `AVX2_GFNI` | 262144 | 262144 | ok | 7.2 us | 9812.99 ms / 9818.69 ms | **1.751** | 9924.49 ms / 9926.12 ms | **1.731** | engine=Regime2B_PhiLCH32_GF2p32;plan_threads=1;ws_bytes=81265344;enc_samples=3;dec_samples=3 |
| `leopard2` | `leo2_auto` | `AUTO_AVX2` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_avx512` | `AVX512` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |
| `leopard2` | `leo2_gfni` | `AVX2_GFNI` | 262144 | 262144 | `unsupported_KR` | - | - | - | - | - | leo2_codec_create: Invalid or unsupported shard counts |

### Fixed-Rate MDS Multi-Core Scaling (8 / 32 / 64 Physical Cores)

| Codec | Variant | Scale Mode | Threads | K | R | S | Enc GB/s | Dec GB/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 64 | 6 | 1408 | **745.91** | **314.84** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 64 | 6 | 1408 | **2545.39** | **1090.73** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 64 | 6 | 1408 | **4008.24** | **1772.23** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 64 | 64 | 1408 | **214.68** | **196.02** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 64 | 64 | 1408 | **745.05** | **692.83** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 64 | 64 | 1408 | **1080.32** | **1071.19** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 1024 | 102 | 1408 | **217.06** | **113.68** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 1024 | 102 | 1408 | **736.52** | **386.62** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 1024 | 102 | 1408 | **1072.93** | **601.68** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **66.60** | **60.12** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **235.13** | **201.20** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **374.09** | **302.86** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 4096 | 410 | 1408 | **47.21** | **33.99** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 4096 | 410 | 1408 | **152.39** | **112.19** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 4096 | 410 | 1408 | **210.55** | **141.78** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **8.761** | **7.151** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **20.00** | **16.38** |
| `cheetah` | `auto_avx512_gfni` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **20.00** | **16.43** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 1024 | 102 | 65536 | **56.16** | **42.67** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 1024 | 102 | 65536 | **341.67** | **173.68** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 1024 | 102 | 65536 | **384.75** | **259.63** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 1024 | 1024 | 65536 | **24.38** | **14.02** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 1024 | 1024 | 65536 | **80.41** | **38.56** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 1024 | 1024 | 65536 | **144.29** | **51.09** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 4096 | 410 | 65536 | **37.97** | **20.56** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 4096 | 410 | 65536 | **74.34** | **45.06** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 4096 | 410 | 65536 | **196.64** | **72.67** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 4096 | 4096 | 65536 | **22.00** | **16.17** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 4096 | 4096 | 65536 | **45.42** | **40.12** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 4096 | 4096 | 65536 | **86.54** | **51.84** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 16384 | 1638 | 65536 | **29.26** | **17.97** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 16384 | 1638 | 65536 | **102.85** | **78.94** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 16384 | 1638 | 65536 | **123.10** | **93.98** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 16384 | 16384 | 65536 | **7.348** | **7.224** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 16384 | 16384 | 65536 | **32.61** | **31.03** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 16384 | 16384 | 65536 | **47.18** | **45.33** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 65536 | 6554 | 65536 | **10.09** | **7.052** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 65536 | 6554 | 65536 | **56.28** | **40.22** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 65536 | 6554 | 65536 | **62.64** | **51.52** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 8 | 65536 | 65536 | 65536 | **11.29** | **9.969** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 32 | 65536 | 65536 | 65536 | **36.93** | **34.36** |
| `cheetah` | `auto_avx512_gfni` | `native_mt` | 64 | 65536 | 65536 | 65536 | **40.71** | **39.24** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 64 | 6 | 1408 | **543.75** | **225.61** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 64 | 6 | 1408 | **1882.60** | **785.83** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 64 | 6 | 1408 | **3010.85** | **1276.63** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 64 | 64 | 1408 | **172.37** | **155.53** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 64 | 64 | 1408 | **588.48** | **536.30** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 64 | 64 | 1408 | **919.99** | **850.74** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 1024 | 102 | 1408 | **169.12** | **91.62** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 1024 | 102 | 1408 | **572.22** | **313.82** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 1024 | 102 | 1408 | **812.83** | **479.07** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **52.62** | **47.65** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **185.94** | **165.35** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **293.59** | **258.35** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 4096 | 410 | 1408 | **42.01** | **31.01** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 4096 | 410 | 1408 | **135.57** | **102.41** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 4096 | 410 | 1408 | **194.79** | **132.94** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **8.384** | **7.189** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **19.69** | **16.35** |
| `cheetah` | `avx2_gfni` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **20.01** | **16.32** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 1024 | 102 | 65536 | **50.44** | **37.42** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 1024 | 102 | 65536 | **191.55** | **133.01** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 1024 | 102 | 65536 | **240.23** | **187.55** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 1024 | 1024 | 65536 | **22.65** | **13.41** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 1024 | 1024 | 65536 | **67.22** | **37.51** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 1024 | 1024 | 65536 | **89.92** | **46.72** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 4096 | 410 | 65536 | **32.99** | **16.39** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 4096 | 410 | 65536 | **58.42** | **42.84** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 4096 | 410 | 65536 | **147.67** | **96.78** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 4096 | 4096 | 65536 | **13.19** | **11.43** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 4096 | 4096 | 65536 | **49.95** | **43.92** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 4096 | 4096 | 65536 | **67.14** | **55.24** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 16384 | 1638 | 65536 | **22.12** | **10.76** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 16384 | 1638 | 65536 | **61.55** | **51.09** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 16384 | 1638 | 65536 | **74.45** | **61.09** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 16384 | 16384 | 65536 | **10.46** | **10.73** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 16384 | 16384 | 65536 | **41.24** | **39.89** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 16384 | 16384 | 65536 | **52.91** | **50.49** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 65536 | 6554 | 65536 | **10.15** | **6.772** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 65536 | 6554 | 65536 | **58.96** | **44.62** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 65536 | 6554 | 65536 | **62.49** | **50.01** |
| `cheetah` | `avx2_gfni` | `native_mt` | 8 | 65536 | 65536 | 65536 | **10.99** | **9.708** |
| `cheetah` | `avx2_gfni` | `native_mt` | 32 | 65536 | 65536 | 65536 | **36.35** | **34.56** |
| `cheetah` | `avx2_gfni` | `native_mt` | 64 | 65536 | 65536 | 65536 | **39.87** | **39.89** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 6 | 1408 | **301.58** | **138.77** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 6 | 1408 | **1040.78** | **494.10** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 6 | 1408 | **1682.98** | **811.56** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 64 | 1408 | **101.56** | **72.01** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 64 | 1408 | **341.21** | **249.23** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 64 | 1408 | **501.44** | **397.43** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 102 | 1408 | **78.72** | **39.90** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 102 | 1408 | **267.39** | **137.35** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 102 | 1408 | **408.97** | **221.17** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **32.92** | **22.73** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **107.41** | **68.40** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **151.84** | **74.93** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 410 | 1408 | **42.64** | **19.69** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 410 | 1408 | **130.92** | **63.37** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 410 | 1408 | **180.58** | **89.94** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **7.725** | **3.894** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **20.31** | **9.556** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **25.99** | **11.77** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 1638 | 1408 | **13.23** | **7.624** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 1638 | 1408 | **33.94** | **20.73** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 1638 | 1408 | **37.86** | **24.19** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 16384 | 1408 | **1.706** | **1.697** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 16384 | 1408 | **3.862** | **3.826** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 16384 | 1408 | **3.835** | **3.744** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 6 | 65536 | **148.89** | **93.67** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 6 | 65536 | **499.09** | **289.59** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 6 | 65536 | **661.85** | **350.12** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 64 | 64 | 65536 | **19.43** | **7.792** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 64 | 64 | 65536 | **46.01** | **18.15** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 64 | 64 | 65536 | **44.77** | **18.29** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 102 | 65536 | **5.953** | **3.857** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 102 | 65536 | **13.75** | **8.989** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 102 | 65536 | **13.72** | **9.348** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 1024 | 1024 | 65536 | **3.173** | **3.471** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 1024 | 1024 | 65536 | **7.481** | **8.277** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 1024 | 1024 | 65536 | **8.976** | **8.620** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 410 | 65536 | **10.41** | **3.687** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 410 | 65536 | **25.82** | **8.396** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 410 | 65536 | **26.87** | **8.601** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 4096 | 4096 | 65536 | **2.302** | **3.218** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 4096 | 4096 | 65536 | **5.658** | **7.307** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 4096 | 4096 | 65536 | **5.809** | **7.473** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 1638 | 65536 | **4.397** | **4.814** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 1638 | 65536 | **10.27** | **11.60** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 1638 | 65536 | **10.58** | **11.93** |
| `leopard2` | `leo2_auto` | `multi_stream` | 8 | 16384 | 16384 | 65536 | **1.458** | **2.871** |
| `leopard2` | `leo2_auto` | `multi_stream` | 32 | 16384 | 16384 | 65536 | **3.173** | **6.807** |
| `leopard2` | `leo2_auto` | `multi_stream` | 64 | 16384 | 16384 | 65536 | **2.968** | **7.069** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 6 | 1408 | **395.23** | **164.20** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 6 | 1408 | **1339.14** | **616.28** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 6 | 1408 | **2003.52** | **949.13** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 64 | 1408 | **164.24** | **110.41** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 64 | 1408 | **549.87** | **378.27** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 64 | 1408 | **736.19** | **590.57** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 102 | 1408 | **142.95** | **60.65** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 102 | 1408 | **474.50** | **209.91** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 102 | 1408 | **648.19** | **332.07** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 1024 | 1408 | **59.43** | **31.45** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 1024 | 1408 | **199.99** | **91.17** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 1024 | 1408 | **303.33** | **92.41** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 410 | 1408 | **58.20** | **27.53** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 410 | 1408 | **184.91** | **85.22** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 410 | 1408 | **226.04** | **114.90** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 4096 | 1408 | **7.669** | **4.387** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 4096 | 1408 | **19.70** | **10.09** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 4096 | 1408 | **29.61** | **12.84** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 1638 | 1408 | **15.62** | **8.876** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 1638 | 1408 | **38.07** | **23.31** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 1638 | 1408 | **39.90** | **25.92** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 16384 | 1408 | **2.324** | **1.942** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 16384 | 1408 | **5.214** | **4.357** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 16384 | 1408 | **5.027** | **4.251** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 6 | 65536 | **153.26** | **100.17** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 6 | 65536 | **513.68** | **303.22** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 6 | 65536 | **631.93** | **334.22** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 64 | 64 | 65536 | **21.23** | **7.854** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 64 | 64 | 65536 | **49.12** | **18.04** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 64 | 64 | 65536 | **46.15** | **18.44** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 102 | 65536 | **7.048** | **3.854** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 102 | 65536 | **15.95** | **8.893** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 102 | 65536 | **15.84** | **9.356** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 1024 | 1024 | 65536 | **4.135** | **3.784** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 1024 | 1024 | 65536 | **9.633** | **8.602** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 1024 | 1024 | 65536 | **10.46** | **9.271** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 410 | 65536 | **10.83** | **3.679** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 410 | 65536 | **25.96** | **8.591** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 410 | 65536 | **26.87** | **8.777** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 4096 | 4096 | 65536 | **2.933** | **3.171** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 4096 | 4096 | 65536 | **6.554** | **7.313** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 4096 | 4096 | 65536 | **6.822** | **7.462** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 1638 | 65536 | **4.933** | **4.872** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 1638 | 65536 | **11.48** | **11.61** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 1638 | 65536 | **11.71** | **12.12** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 8 | 16384 | 16384 | 65536 | **1.858** | **2.799** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 32 | 16384 | 16384 | 65536 | **4.062** | **6.583** |
| `leopard2` | `leo2_gfni` | `multi_stream` | 64 | 16384 | 16384 | 65536 | **3.640** | **6.534** |

### Optional System `libisal` Status

- `isa-l`: status=`not_installed` — libisal not detected at CMake configure time (SERVAL_HAS_ISAL=0); install libisal-dev to enable GF(2^8) K+R<=255 baseline

