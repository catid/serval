# Serval Competitor Benchmark Baseline Report

Reproducible apples-to-apples competitor measurements captured alongside `serval` (`cheetah-rateless`).
All payload throughput numbers report effective payload GB/s (`payload_bytes / elapsed_sec`, SI `10^9 B/s`) using median (`p50`) latency across pinned physical cores. Bit-exact `memcmp` verification is enforced per configuration (calibration pass + every timed Mode 1 / Fixed-Rate decode sample on pre-poisoned output buffers; calibration + post-timer `memcmp` on every timed `copy_staged` decode run for Mode 2 (`encode_only` rows are non-`ok` `skipped_slow` probes with `verified=0`); 100% `memcmp` on every decoded Monte Carlo trial).

## 1. Environment & Provenance

| Key | Value |
|---|---|
| `timestamp_utc` | `2026-12-12T16:33:04Z` |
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

- **Certification gate (`memcmp` + schema + arithmetic):** PASS (`178` Mode 1 + `69` Mode 2 + `378` Fixed-Rate `ok` rows verified; `60000/60000` MC trials verified; 0 duplicates; 0 arithmetic mismatches)
- **Row counts:** Mode 1 = `236` (`178` ok), Monte Carlo = `6`, Mode 2 = `157` (`69` ok), Fixed-Rate = `409` (`378` ok)

## 2. Mode 1 (Block Fountain) — 1-Core Throughput & Capability Limits

### Payload Size S = 1408 B (1 pinned physical core, amortized steady-state)

| Codec | Variant | ISA | K | Loss % | Status | Setup p50 | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Overhead | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 5.0 | ok | 3.2 us | 3.5 us / 3.5 us | **26.00** | 4.0 us / 4.3 us | **22.27** | +0 | E=1 erasures; repairs=1 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 5.0 | ok | 31.4 us | 15.9 us / 18.4 us | **5.655** | 49.9 us / 54.6 us | **1.808** | +0 | cached SourceBlockEncodingPlan; repairs=1;enc_samples=501;dec_samples=501;enc_max_us=20.171;dec_max_us=62.754 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 5.0 | ok | 22.2 us | 21.7 us / 24.2 us | **4.156** | 57.1 us / 59.9 us | **1.577** | +0 | reuseOpt steady-state; repairs=1;enc_samples=501;dec_samples=501;enc_max_us=44.236;dec_max_us=68.362 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 5.0 | ok | 36.2 us | 33.4 us / 35.1 us | **2.698** | 37.6 us / 38.9 us | **2.396** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1;enc_samples=501;dec_samples=501;enc_max_us=36.604;dec_max_us=40.170 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 50.0 | ok | 3.3 us | 12.5 us / 14.9 us | **7.198** | 34.8 us / 36.8 us | **2.589** | +0 | E=32 erasures; repairs=32 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 50.0 | ok | 31.4 us | 21.9 us / 23.8 us | **4.120** | 56.7 us / 59.1 us | **1.590** | +0 | cached SourceBlockEncodingPlan; repairs=32;enc_samples=501;dec_samples=501;enc_max_us=25.007;dec_max_us=86.810 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 50.0 | ok | 19.4 us | 21.1 us / 23.7 us | **4.271** | 52.6 us / 54.8 us | **1.712** | +0 | reuseOpt steady-state; repairs=32;enc_samples=501;dec_samples=501;enc_max_us=24.386;dec_max_us=60.471 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 50.0 | ok | 33.5 us | 37.8 us / 39.8 us | **2.385** | 44.5 us / 46.3 us | **2.025** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=32;enc_samples=501;dec_samples=501;enc_max_us=41.402;dec_max_us=47.291 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 99.0 | ok | 3.8 us | 22.9 us / 24.7 us | **3.938** | 109.0 us / 112.1 us | **0.827** | +0 | E=64 erasures; repairs=64 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 99.0 | ok | 31.4 us | 26.1 us / 27.2 us | **3.455** | 57.6 us / 59.5 us | **1.565** | +0 | cached SourceBlockEncodingPlan; repairs=64;enc_samples=501;dec_samples=501;enc_max_us=29.034;dec_max_us=64.636 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 99.0 | ok | 19.5 us | 24.3 us / 25.5 us | **3.712** | 54.4 us / 57.1 us | **1.656** | +0 | reuseOpt steady-state; repairs=64;enc_samples=501;dec_samples=501;enc_max_us=27.861;dec_max_us=80.310 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 99.0 | ok | 36.9 us | 43.3 us / 45.1 us | **2.081** | 43.8 us / 45.5 us | **2.058** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=64;enc_samples=501;dec_samples=501;enc_max_us=51.206;dec_max_us=66.619 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 5.0 | ok | 47.4 us | 142.5 us / 145.1 us | **10.12** | 256.0 us / 393.5 us | **5.633** | +0 | E=57 erasures; repairs=57 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 5.0 | ok | 659.0 us | 332.3 us / 342.0 us | **4.338** | 1089.3 us / 1095.2 us | **1.324** | +0 | cached SourceBlockEncodingPlan; repairs=57;enc_samples=501;dec_samples=230;enc_max_us=343.694;dec_max_us=1279.641 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 5.0 | ok | 333.4 us | 331.2 us / 379.7 us | **4.353** | 844.9 us / 869.7 us | **1.706** | +0 | reuseOpt steady-state; repairs=57;enc_samples=501;dec_samples=296;enc_max_us=382.762;dec_max_us=882.358 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 5.0 | ok | 553.9 us | 546.8 us / 571.6 us | **2.637** | 608.6 us / 620.0 us | **2.369** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=57;enc_samples=456;dec_samples=411;enc_max_us=579.465;dec_max_us=635.789 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 52.9 us | 920.4 us / 1039.2 us | **1.567** | 8659.2 us / 8726.1 us | **0.167** | +0 | E=507 erasures; repairs=507 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 0.0 us | 930.1 us / 973.9 us | **1.550** | 8703.5 us / 8737.3 us | **0.166** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.0 us | 438.5 us / 495.7 us | **3.288** | 1168.1 us / 1205.0 us | **1.234** | +0 | cached SourceBlockEncodingPlan; repairs=507;enc_samples=501;dec_samples=214;enc_max_us=507.368;dec_max_us=1516.214 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.0 us | 435.8 us / 442.8 us | **3.308** | 1174.1 us / 1219.1 us | **1.228** | +0 | aggregate across 1 pinned physical cores;enc_samples=292;dec_samples=152;enc_max_us=463.452;dec_max_us=1348.413 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 334.4 us | 390.8 us / 399.3 us | **3.689** | 891.4 us / 921.3 us | **1.617** | +0 | reuseOpt steady-state; repairs=507;enc_samples=501;dec_samples=281;enc_max_us=413.858;dec_max_us=932.082 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 391.3 us / 412.3 us | **3.685** | 884.2 us / 935.6 us | **1.631** | +0 | aggregate across 1 pinned physical cores;enc_samples=501;dec_samples=176;enc_max_us=437.864;dec_max_us=949.007 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 544.8 us | 605.1 us / 628.1 us | **2.383** | 632.9 us / 661.1 us | **2.278** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=507;enc_samples=413;dec_samples=394;enc_max_us=636.480;dec_max_us=675.739 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 565.9 us / 609.0 us | **2.548** | 672.9 us / 701.8 us | **2.143** | +0 | aggregate across 1 pinned physical cores;enc_samples=386;dec_samples=341;enc_max_us=690.131;dec_max_us=727.216 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 99.0 | ok | 48.0 us | 1802.8 us / 1835.5 us | **0.800** | 29.47 ms / 29.55 ms | **0.049** | +0 | E=1018 erasures; repairs=1018 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 99.0 | ok | 659.0 us | 590.8 us / 597.2 us | **2.441** | 1207.6 us / 1242.5 us | **1.194** | +0 | cached SourceBlockEncodingPlan; repairs=1018;enc_samples=424;dec_samples=207;enc_max_us=616.721;dec_max_us=1350.356 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 99.0 | ok | 333.9 us | 449.9 us / 461.5 us | **3.205** | 922.3 us / 943.9 us | **1.563** | +0 | reuseOpt steady-state; repairs=1018;enc_samples=501;dec_samples=271;enc_max_us=477.474;dec_max_us=958.411 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 99.0 | ok | 554.2 us | 687.5 us / 712.3 us | **2.097** | 662.0 us / 736.8 us | **2.178** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1018;enc_samples=362;dec_samples=377;enc_max_us=722.689;dec_max_us=979.433 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 5.0 | ok | 194.9 us | 1725.6 us / 1743.2 us | **3.342** | 3230.1 us / 3248.3 us | **1.786** | +0 | E=198 erasures; repairs=198 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 5.0 | ok | 2876.7 us | 1487.7 us / 1550.0 us | **3.877** | 4948.4 us / 5545.2 us | **1.165** | +0 | cached SourceBlockEncodingPlan; repairs=198;enc_samples=170;dec_samples=51;enc_max_us=1570.555;dec_max_us=5783.216 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 5.0 | ok | 1780.5 us | 1772.7 us / 1796.4 us | **3.253** | 4060.4 us / 5139.9 us | **1.420** | +0 | reuseOpt steady-state; repairs=198;enc_samples=141;dec_samples=61;enc_max_us=1796.913;dec_max_us=5207.578 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 5.0 | ok | 2244.8 us | 2275.2 us / 2737.2 us | **2.535** | 2494.9 us / 3460.0 us | **2.312** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=198;enc_samples=109;dec_samples=98;enc_max_us=2993.230;dec_max_us=3486.357 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 197.7 us | 15.89 ms / 15.95 ms | **0.363** | 176.07 ms / 177.28 ms | **0.033** | +0 | E=2044 erasures; repairs=2044 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 0.0 us | 16.09 ms / 16.45 ms | **0.358** | 176.60 ms / 178.29 ms | **0.033** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2876.7 us | 1994.5 us / 2010.4 us | **2.892** | 5349.8 us / 5446.2 us | **1.078** | +0 | cached SourceBlockEncodingPlan; repairs=2044;enc_samples=126;dec_samples=47;enc_max_us=2012.836;dec_max_us=5448.966 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2876.7 us | 1984.6 us / 2368.1 us | **2.906** | 5311.9 us / 5379.4 us | **1.086** | +0 | aggregate across 1 pinned physical cores;enc_samples=57;dec_samples=33;enc_max_us=2387.114;dec_max_us=5386.203 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 1807.4 us | 2061.7 us / 2082.5 us | **2.797** | 4329.0 us / 4367.5 us | **1.332** | +0 | reuseOpt steady-state; repairs=2044;enc_samples=122;dec_samples=58;enc_max_us=2091.083;dec_max_us=4374.564 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 2051.3 us / 2367.9 us | **2.812** | 4263.3 us / 4340.4 us | **1.353** | +0 | aggregate across 1 pinned physical cores;enc_samples=98;dec_samples=38;enc_max_us=2477.980;dec_max_us=4344.788 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 2245.5 us | 2604.2 us / 2889.6 us | **2.215** | 2815.4 us / 3526.1 us | **2.048** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2044;enc_samples=96;dec_samples=88;enc_max_us=3311.706;dec_max_us=3647.318 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 2519.7 us / 2563.5 us | **2.289** | 2679.4 us / 3474.2 us | **2.152** | +0 | aggregate across 1 pinned physical cores;enc_samples=79;dec_samples=87;enc_max_us=2662.186;dec_max_us=3484.113 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 99.0 | ok | 194.2 us | 31.25 ms / 31.26 ms | **0.185** | 762.72 ms / 772.78 ms | **0.008** | +0 | E=4056 erasures; repairs=4056 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 99.0 | ok | 2876.7 us | 2816.3 us / 5285.0 us | **2.048** | 5639.2 us / 5820.0 us | **1.023** | +0 | cached SourceBlockEncodingPlan; repairs=4056;enc_samples=85;dec_samples=45;enc_max_us=5547.504;dec_max_us=5859.470 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 99.0 | ok | 1814.7 us | 2392.2 us / 2813.1 us | **2.411** | 4480.3 us / 4859.2 us | **1.287** | +0 | reuseOpt steady-state; repairs=4056;enc_samples=105;dec_samples=56;enc_max_us=2839.762;dec_max_us=4878.888 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 99.0 | ok | 2073.1 us | 2637.2 us / 3237.1 us | **2.187** | 3158.1 us / 3369.2 us | **1.826** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=4056;enc_samples=94;dec_samples=79;enc_max_us=3322.273;dec_max_us=3435.552 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 5.0 | ok | 933.5 us | 33.83 ms / 34.06 ms | **0.682** | 60.95 ms / 61.13 ms | **0.379** | +0 | E=816 erasures; repairs=816 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 5.0 | ok | 14.52 ms | 10.14 ms / 10.30 ms | **2.274** | 34.66 ms / 41.30 ms | **0.665** | +0 | cached SourceBlockEncodingPlan; repairs=816;enc_samples=25;dec_samples=11;enc_max_us=10307.191;dec_max_us=41422.934 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 5.0 | ok | 15.26 ms | 15.37 ms / 16.33 ms | **1.501** | 26.93 ms / 28.03 ms | **0.857** | +0 | reuseOpt steady-state; repairs=816;enc_samples=17;dec_samples=11;enc_max_us=16501.045;dec_max_us=28142.994 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 5.0 | ok | 13.39 ms | 14.01 ms / 14.19 ms | **1.647** | 18.32 ms / 18.65 ms | **1.259** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=816;enc_samples=18;dec_samples=14;enc_max_us=14197.024;dec_max_us=18658.168 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 50.0 | ok | 830.1 us | 298.90 ms / 303.36 ms | **0.077** | 9803.48 ms / 9902.82 ms | **0.002** | +0 | E=8078 erasures; repairs=8078 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 50.0 | ok | 14.52 ms | 14.02 ms / 14.33 ms | **1.646** | 38.18 ms / 42.45 ms | **0.604** | +0 | cached SourceBlockEncodingPlan; repairs=8078;enc_samples=18;dec_samples=11;enc_max_us=14342.987;dec_max_us=42754.292 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 50.0 | ok | 15.24 ms | 17.30 ms / 19.92 ms | **1.334** | 30.88 ms / 31.49 ms | **0.747** | +0 | reuseOpt steady-state; repairs=8078;enc_samples=15;dec_samples=11;enc_max_us=20097.117;dec_max_us=31489.602 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 50.0 | ok | 13.30 ms | 15.52 ms / 15.69 ms | **1.486** | 19.75 ms / 19.94 ms | **1.168** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=8078;enc_samples=17;dec_samples=13;enc_max_us=15713.119;dec_max_us=19942.195 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=16229 est_work=1842GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 99.0 | ok | 14.52 ms | 18.56 ms / 18.92 ms | **1.243** | 39.68 ms / 40.16 ms | **0.581** | +0 | cached SourceBlockEncodingPlan; repairs=16229;enc_samples=14;dec_samples=11;enc_max_us=18926.312;dec_max_us=40183.333 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 99.0 | ok | 15.39 ms | 19.98 ms / 21.50 ms | **1.155** | 28.52 ms / 29.33 ms | **0.809** | +0 | reuseOpt steady-state; repairs=16229;enc_samples=13;dec_samples=11;enc_max_us=21692.329;dec_max_us=29388.715 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 99.0 | ok | 13.33 ms | 17.71 ms / 18.05 ms | **1.303** | 19.10 ms / 20.70 ms | **1.208** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=16229;enc_samples=15;dec_samples=13;enc_max_us=18080.505;dec_max_us=20869.240 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 5.0 | ok | 7050.8 us | 991.28 ms / 992.77 ms | **0.071** | 1328.44 ms / 1329.84 ms | **0.053** | +0 | E=2453 erasures; repairs=2453 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 5.0 | ok | 61.20 ms | 103.53 ms / 103.88 ms | **0.680** | 178.51 ms / 186.36 ms | **0.394** | +0 | cached SourceBlockEncodingPlan; repairs=2453;enc_samples=11;dec_samples=11;enc_max_us=103890.393;dec_max_us=186995.018 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 5.0 | ok | 94.61 ms | 83.34 ms / 83.64 ms | **0.845** | 119.36 ms / 120.31 ms | **0.590** | +0 | reuseOpt steady-state; repairs=2453;enc_samples=11;dec_samples=11;enc_max_us=83639.723;dec_max_us=120333.206 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 5.0 | ok | 77.39 ms | 78.52 ms / 79.23 ms | **0.897** | 101.65 ms / 112.31 ms | **0.693** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2453;enc_samples=11;dec_samples=11;enc_max_us=79249.074;dec_max_us=113416.977 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=24858 est_work=6209GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 50.0 | ok | 61.20 ms | 120.29 ms / 121.28 ms | **0.585** | 188.63 ms / 193.62 ms | **0.373** | +0 | cached SourceBlockEncodingPlan; repairs=24858;enc_samples=11;dec_samples=11;enc_max_us=121357.305;dec_max_us=193879.117 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 50.0 | ok | 94.07 ms | 96.28 ms / 97.02 ms | **0.731** | 133.16 ms / 134.30 ms | **0.529** | +0 | reuseOpt steady-state; repairs=24858;enc_samples=11;dec_samples=11;enc_max_us=97073.827;dec_max_us=134361.638 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 50.0 | ok | 77.16 ms | 90.12 ms / 92.30 ms | **0.781** | 111.39 ms / 112.42 ms | **0.632** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=24858;enc_samples=11;dec_samples=11;enc_max_us=92516.830;dec_max_us=112511.624 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=49498 est_work=44309GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 99.0 | ok | 61.20 ms | 142.28 ms / 155.17 ms | **0.495** | 202.42 ms / 204.59 ms | **0.348** | +0 | cached SourceBlockEncodingPlan; repairs=49498;enc_samples=11;dec_samples=5;enc_max_us=156533.811;dec_max_us=204675.549;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 99.0 | ok | 96.12 ms | 112.17 ms / 114.57 ms | **0.628** | 141.73 ms / 143.68 ms | **0.497** | +0 | reuseOpt steady-state; repairs=49498;enc_samples=11;dec_samples=11;enc_max_us=114799.541;dec_max_us=143837.330 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 99.0 | ok | 77.10 ms | 101.64 ms / 102.09 ms | **0.693** | 121.36 ms / 121.98 ms | **0.580** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=49498;enc_samples=11;dec_samples=11;enc_max_us=102112.901;dec_max_us=122008.306 |
| `fecal` | `fecal_siamese_block` | `avx2` | 65536 | 5.0 | ok | 9439.7 us | 1863.41 ms / 1864.48 ms | **0.050** | 2551.55 ms / 2561.73 ms | **0.036** | +0 | E=3218 erasures; repairs=3218 |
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
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 5.0 | ok | 181.5 us | 183.0 us / 203.7 us | **22.92** | 175.0 us / 177.8 us | **23.96** | +0 | E=1 erasures; repairs=1 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 5.0 | ok | 31.4 us | 1368.8 us / 1445.2 us | **3.064** | 1568.1 us / 1624.1 us | **2.675** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=1;enc_samples=183;dec_samples=160;enc_max_us=1656.584;dec_max_us=1722.122 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 5.0 | ok | 961.7 us | 938.1 us / 948.8 us | **4.471** | 2283.0 us / 2293.3 us | **1.837** | +0 | reuseOpt steady-state; repairs=1;enc_samples=267;dec_samples=110;enc_max_us=976.028;dec_max_us=2297.321 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 5.0 | ok | 1434.8 us | 1447.4 us / 1458.5 us | **2.898** | 1687.1 us / 1709.7 us | **2.486** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1;enc_samples=173;dec_samples=149;enc_max_us=1476.786;dec_max_us=1709.823 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 50.0 | ok | 181.5 us | 864.4 us / 868.4 us | **4.852** | 1558.2 us / 1578.0 us | **2.692** | +0 | E=32 erasures; repairs=32 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 50.0 | ok | 31.4 us | 1635.8 us / 1641.4 us | **2.564** | 1838.3 us / 1849.4 us | **2.281** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=32;enc_samples=153;dec_samples=136;enc_max_us=1643.995;dec_max_us=1850.423 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 50.0 | ok | 955.8 us | 1059.9 us / 1071.0 us | **3.957** | 2411.5 us / 2437.5 us | **1.739** | +0 | reuseOpt steady-state; repairs=32;enc_samples=236;dec_samples=104;enc_max_us=1376.736;dec_max_us=2439.523 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 50.0 | ok | 1429.1 us | 1643.9 us / 1660.7 us | **2.551** | 1837.4 us / 1848.8 us | **2.283** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=32;enc_samples=152;dec_samples=137;enc_max_us=1665.949;dec_max_us=1851.535 |
| `fecal` | `fecal_siamese_block` | `avx2` | 64 | 99.0 | ok | 164.4 us | 1515.4 us / 1526.5 us | **2.768** | 4448.9 us / 4619.7 us | **0.943** | +0 | E=64 erasures; repairs=64 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 64 | 99.0 | ok | 31.4 us | 1778.9 us / 1880.6 us | **2.358** | 1928.3 us / 1939.0 us | **2.175** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=64;enc_samples=140;dec_samples=130;enc_max_us=2489.027;dec_max_us=1944.204 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 64 | 99.0 | ok | 959.6 us | 1252.9 us / 1264.2 us | **3.348** | 2569.2 us / 2577.7 us | **1.633** | +0 | reuseOpt steady-state; repairs=64;enc_samples=200;dec_samples=98;enc_max_us=1279.451;dec_max_us=2578.631 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 64 | 99.0 | ok | 1433.8 us | 1767.0 us / 1776.3 us | **2.374** | 1963.0 us / 1978.1 us | **2.137** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=64;enc_samples=142;dec_samples=128;enc_max_us=2116.601;dec_max_us=1978.885 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 5.0 | ok | 3872.8 us | 14.56 ms / 14.76 ms | **4.609** | 21.98 ms / 22.70 ms | **3.053** | +0 | E=57 erasures; repairs=57 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 5.0 | ok | 659.0 us | 68.46 ms / 69.00 ms | **0.980** | 71.52 ms / 72.44 ms | **0.938** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=57;enc_samples=11;dec_samples=11;enc_max_us=69005.952;dec_max_us=72501.442 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 5.0 | ok | 34.42 ms | 25.64 ms / 25.87 ms | **2.618** | 52.09 ms / 55.65 ms | **1.288** | +0 | reuseOpt steady-state; repairs=57;enc_samples=11;dec_samples=11;enc_max_us=25878.130;dec_max_us=55777.637 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 5.0 | ok | 33.57 ms | 34.45 ms / 34.75 ms | **1.948** | 54.03 ms / 63.94 ms | **1.242** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=57;enc_samples=11;dec_samples=11;enc_max_us=34767.427;dec_max_us=64937.828 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 3863.3 us | 99.07 ms / 99.85 ms | **0.677** | 336.21 ms / 338.21 ms | **0.200** | +0 | E=507 erasures; repairs=507 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 50.0 | ok | 0.0 us | 93.28 ms / 94.47 ms | **0.719** | 344.79 ms / 360.07 ms | **0.195** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.0 us | 74.99 ms / 76.56 ms | **0.895** | 77.48 ms / 78.94 ms | **0.866** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=507;enc_samples=11;dec_samples=11;enc_max_us=76658.629;dec_max_us=79021.588 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 50.0 | ok | 659.0 us | 73.24 ms / 73.41 ms | **0.916** | 77.01 ms / 79.08 ms | **0.871** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); aggregate across 1 cores;enc_samples=11;dec_samples=11;enc_max_us=73419.499;dec_max_us=79231.477 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 34.41 ms | 31.41 ms / 31.99 ms | **2.136** | 56.44 ms / 56.68 ms | **1.189** | +0 | reuseOpt steady-state; repairs=507;enc_samples=11;dec_samples=11;enc_max_us=32039.142;dec_max_us=56687.035 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 31.40 ms / 31.58 ms | **2.137** | 56.32 ms / 58.02 ms | **1.192** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=31587.490;dec_max_us=58190.386 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 33.62 ms | 40.15 ms / 40.44 ms | **1.671** | 59.03 ms / 59.59 ms | **1.137** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=507;enc_samples=11;dec_samples=11;enc_max_us=40452.367;dec_max_us=59595.308 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 50.0 | ok | 0.0 us | 41.17 ms / 42.59 ms | **1.630** | 56.66 ms / 57.20 ms | **1.184** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=42732.112;dec_max_us=57210.593 |
| `fecal` | `fecal_siamese_block` | `avx2` | 1024 | 99.0 | ok | 3865.3 us | 194.57 ms / 197.09 ms | **0.345** | 2129.79 ms / 2136.02 ms | **0.032** | +0 | E=1018 erasures; repairs=1018 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 1024 | 99.0 | ok | 659.0 us | 81.60 ms / 84.88 ms | **0.822** | 83.13 ms / 83.44 ms | **0.807** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=1018;enc_samples=11;dec_samples=11;enc_max_us=85134.916;dec_max_us=83457.351 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 1024 | 99.0 | ok | 34.93 ms | 36.84 ms / 37.31 ms | **1.822** | 59.68 ms / 59.81 ms | **1.125** | +0 | reuseOpt steady-state; repairs=1018;enc_samples=11;dec_samples=11;enc_max_us=37316.584;dec_max_us=59820.564 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 1024 | 99.0 | ok | 33.49 ms | 45.22 ms / 45.69 ms | **1.484** | 62.61 ms / 66.31 ms | **1.072** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1018;enc_samples=11;dec_samples=11;enc_max_us=45717.471;dec_max_us=66308.545 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 5.0 | ok | 17.14 ms | 176.16 ms / 187.87 ms | **1.524** | 239.34 ms / 253.43 ms | **1.122** | +0 | E=198 erasures; repairs=198 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 5.0 | ok | 2876.7 us | 317.18 ms / 319.81 ms | **0.846** | 345.84 ms / 350.16 ms | **0.776** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=198;enc_samples=5;dec_samples=5;enc_max_us=319863.100;dec_max_us=350339.718;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 5.0 | ok | 151.78 ms | 117.71 ms / 118.63 ms | **2.280** | 225.22 ms / 225.94 ms | **1.192** | +0 | reuseOpt steady-state; repairs=198;enc_samples=11;dec_samples=5;enc_max_us=118669.889;dec_max_us=225949.274;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 5.0 | ok | 141.26 ms | 143.77 ms / 146.62 ms | **1.867** | 222.95 ms / 224.88 ms | **1.204** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=198;enc_samples=11;dec_samples=5;enc_max_us=146771.789;dec_max_us=224888.318;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 17.45 ms | 1666.23 ms / 1668.08 ms | **0.161** | 11308.55 ms / 11309.47 ms | **0.024** | +0 | E=2044 erasures; repairs=2044 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 50.0 | ok | 0.0 us | 1681.67 ms / 1693.38 ms | **0.160** | 11306.57 ms / 11313.45 ms | **0.024** | +0 | aggregate across 1 pinned physical cores |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2876.7 us | 344.85 ms / 349.35 ms | **0.778** | 372.32 ms / 373.38 ms | **0.721** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=2044;enc_samples=5;dec_samples=5;enc_max_us=349461.387;dec_max_us=373410.197;low_sample_p99 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 50.0 | ok | 2876.7 us | 343.24 ms / 345.52 ms | **0.782** | 343.77 ms / 354.57 ms | **0.781** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); aggregate across 1 cores;enc_samples=11;dec_samples=11;enc_max_us=345615.506;dec_max_us=355555.788 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 151.86 ms | 145.69 ms / 147.27 ms | **1.843** | 246.76 ms / 248.66 ms | **1.088** | +0 | reuseOpt steady-state; repairs=2044;enc_samples=11;dec_samples=5;enc_max_us=147382.380;dec_max_us=248729.485;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 148.08 ms / 151.19 ms | **1.813** | 249.18 ms / 249.77 ms | **1.077** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=151473.663;dec_max_us=249790.778 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 141.04 ms | 171.22 ms / 173.64 ms | **1.568** | 241.31 ms / 242.97 ms | **1.112** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2044;enc_samples=11;dec_samples=5;enc_max_us=173842.287;dec_max_us=243007.307;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 50.0 | ok | 0.0 us | 170.93 ms / 177.79 ms | **1.570** | 227.95 ms / 228.61 ms | **1.178** | +0 | aggregate across 1 pinned physical cores;enc_samples=11;dec_samples=11;enc_max_us=178466.470;dec_max_us=228613.765 |
| `fecal` | `fecal_siamese_block` | `avx2` | 4096 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=4056 est_work=1236GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 4096 | 99.0 | ok | 2876.7 us | 372.94 ms / 382.22 ms | **0.720** | 399.24 ms / 401.40 ms | **0.672** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=4056;enc_samples=5;dec_samples=5;enc_max_us=382551.937;dec_max_us=401486.110;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 4096 | 99.0 | ok | 152.01 ms | 173.08 ms / 178.39 ms | **1.551** | 266.76 ms / 274.20 ms | **1.006** | +0 | reuseOpt steady-state; repairs=4056;enc_samples=11;dec_samples=5;enc_max_us=178609.647;dec_max_us=274507.932;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 4096 | 99.0 | ok | 141.51 ms | 202.51 ms / 203.23 ms | **1.326** | 262.30 ms / 262.68 ms | **1.023** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=4056;enc_samples=5;dec_samples=5;enc_max_us=203247.152;dec_max_us=262691.463;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 5.0 | ok | 73.70 ms | 2899.09 ms / 2906.19 ms | **0.370** | 4166.95 ms / 4179.01 ms | **0.258** | +0 | E=816 erasures; repairs=816 |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 5.0 | ok | 14.52 ms | 1375.11 ms / 1386.32 ms | **0.781** | 1377.95 ms / 1380.54 ms | **0.779** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=816;enc_samples=3;dec_samples=3;enc_max_us=1386543.823;dec_max_us=1380588.848;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 5.0 | ok | 664.49 ms | 540.88 ms / 543.02 ms | **1.985** | 974.51 ms / 979.18 ms | **1.102** | +0 | reuseOpt steady-state; repairs=816;enc_samples=5;dec_samples=4;enc_max_us=543100.313;dec_max_us=979227.399;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 5.0 | ok | 547.95 ms | 574.13 ms / 595.86 ms | **1.870** | 854.62 ms / 863.44 ms | **1.256** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=816;enc_samples=5;dec_samples=4;enc_max_us=596276.986;dec_max_us=863517.326;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=8078 est_work=5536GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 50.0 | ok | 14.52 ms | 1497.68 ms / 1501.70 ms | **0.717** | 1465.27 ms / 1476.74 ms | **0.733** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=8078;enc_samples=3;dec_samples=3;enc_max_us=1501783.016;dec_max_us=1476972.996;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 50.0 | ok | 663.54 ms | 650.11 ms / 651.78 ms | **1.652** | 1062.91 ms / 1070.48 ms | **1.010** | +0 | reuseOpt steady-state; repairs=8078;enc_samples=5;dec_samples=3;enc_max_us=651833.011;dec_max_us=1070636.594;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 50.0 | ok | 550.62 ms | 679.71 ms / 684.90 ms | **1.580** | 924.86 ms / 939.03 ms | **1.161** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=8078;enc_samples=5;dec_samples=4;enc_max_us=685047.309;dec_max_us=939424.670;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 16384 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=16229 est_work=20864GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 16384 | 99.0 | ok | 14.52 ms | 1603.09 ms / 1606.70 ms | **0.670** | 1588.19 ms / 1600.69 ms | **0.676** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=16229;enc_samples=3;dec_samples=3;enc_max_us=1606774.444;dec_max_us=1600947.881;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 16384 | 99.0 | ok | 661.71 ms | 768.37 ms / 771.15 ms | **1.397** | 1147.43 ms / 1165.62 ms | **0.936** | +0 | reuseOpt steady-state; repairs=16229;enc_samples=4;dec_samples=3;enc_max_us=771219.084;dec_max_us=1165993.502;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 16384 | 99.0 | ok | 548.81 ms | 795.95 ms / 814.76 ms | **1.349** | 1009.97 ms / 1010.00 ms | **1.063** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=16229;enc_samples=4;dec_samples=3;enc_max_us=815290.375;dec_max_us=1010004.398;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 5.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=2453 est_work=1404GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 5.0 | ok | 61.20 ms | 4578.10 ms / 4592.68 ms | **0.716** | 4619.57 ms / 4638.98 ms | **0.709** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=2453;enc_samples=3;dec_samples=3;enc_max_us=4592975.987;dec_max_us=4639371.799;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 5.0 | ok | 2363.72 ms | 2012.00 ms / 2026.38 ms | **1.629** | 3374.50 ms / 3381.42 ms | **0.971** | +0 | reuseOpt steady-state; repairs=2453;enc_samples=3;dec_samples=3;enc_max_us=2026678.404;dec_max_us=3381565.619;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 5.0 | ok | 2084.13 ms | 2129.82 ms / 2133.40 ms | **1.538** | 3015.22 ms / 3018.86 ms | **1.087** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=2453;enc_samples=3;dec_samples=3;enc_max_us=2133473.913;dec_max_us=3018931.334;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 50.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=24858 est_work=55798GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 50.0 | ok | 61.20 ms | 4936.26 ms / 5024.95 ms | **0.664** | 4968.74 ms / 4988.91 ms | **0.659** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=24858;enc_samples=3;dec_samples=3;enc_max_us=5026756.312;dec_max_us=4989324.194;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 50.0 | ok | 2353.52 ms | 2424.30 ms / 2427.07 ms | **1.352** | 3690.81 ms / 3800.02 ms | **0.888** | +0 | reuseOpt steady-state; repairs=24858;enc_samples=3;dec_samples=3;enc_max_us=2427125.910;dec_max_us=3802250.179;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 50.0 | ok | 2081.26 ms | 2495.07 ms / 2495.98 ms | **1.313** | 3159.00 ms / 3165.74 ms | **1.037** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=24858;enc_samples=3;dec_samples=3;enc_max_us=2495994.883;dec_max_us=3165875.037;low_sample_p99 |
| `fecal` | `fecal_siamese_block` | `avx2` | 50000 | 99.0 | `skipped_slow` | - | - | - | - | - | - | O(E^3)+O(E^2*S) dense GF(256) solver infeasible: E=49498 est_work=221265GB (>60s/iter) |
| `raptorq` | `cberner_raptorq_plan` | `avx512_gfni` | 50000 | 99.0 | ok | 61.20 ms | 5429.17 ms / 5435.87 ms | **0.604** | 5411.15 ms / 5413.86 ms | **0.606** | +0 | effective_S=65528;RFC6330 u16 symbol_size cap: benchmarked at T=65528 (Al=8); repairs=49498;enc_samples=3;dec_samples=3;enc_max_us=5436006.419;dec_max_us=5413913.791;low_sample_p99 |
| `wirehair` | `wirehair_v1_reuse` | `avx512_gfni` | 50000 | 99.0 | ok | 2372.60 ms | 2830.81 ms / 2833.81 ms | **1.157** | 4027.62 ms / 4032.09 ms | **0.814** | +0 | reuseOpt steady-state; repairs=49498;enc_samples=3;dec_samples=3;enc_max_us=2833871.981;dec_max_us=4032177.006;low_sample_p99 |
| `wirehair` | `wirehair_v2_borrowed` | `avx512_gfni` | 50000 | 99.0 | ok | 2079.56 ms | 2920.15 ms / 2925.11 ms | **1.122** | 3475.83 ms / 3487.58 ms | **0.943** | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=49498;enc_samples=3;dec_samples=3;enc_max_us=2925208.861;dec_max_us=3487821.356;low_sample_p99 |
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
| `wirehair` | `wirehair_v1_reuse` | 1024 | 1408 | 1000000 | `ok` | 3.201 | 1.549 | +0 | reuseOpt steady-state; repairs=1024;enc_samples=501;dec_samples=269;enc_max_us=526.626;dec_max_us=961.877 |
| `wirehair` | `wirehair_v2_borrowed` | 1024 | 1408 | 1000000 | `ok` | 2.096 | 2.119 | +0 | V2 BorrowedImmutable cached profile (no reuseOpt); repairs=1024;enc_samples=363;dec_samples=367;enc_max_us=807.676;dec_max_us=712.143 |
| `raptorq` | `cberner_raptorq_plan` | 1024 | 1408 | 1000000 | `ok` | 2.695 | 1.225 | +0 | cached SourceBlockEncodingPlan; repairs=1024;enc_samples=467;dec_samples=213;enc_max_us=689.579;dec_max_us=1206.251 |
| `fecal` | `fecal_siamese_block` | 1024 | 1408 | 1000000 | `ok` | 0.793 | 0.049 | +0 | E=1024 erasures; repairs=1024 |

### Mode 1 Multi-Core Scaling (Multi-Stream across Physical Cores)

| Codec | Variant | Threads | K | S | Loss % | Aggregate Enc GB/s | Aggregate Dec GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `fecal` | `fecal_siamese_block` | 1 | 1024 | 1408 | 50.0 | **1.550** | **0.166** |
| `fecal` | `fecal_siamese_block` | 8 | 1024 | 1408 | 50.0 | **11.99** | **1.279** |
| `fecal` | `fecal_siamese_block` | 32 | 1024 | 1408 | 50.0 | **38.99** | **4.447** |
| `fecal` | `fecal_siamese_block` | 64 | 1024 | 1408 | 50.0 | **50.18** | **6.744** |
| `fecal` | `fecal_siamese_block` | 1 | 1024 | 65536 | 50.0 | **0.719** | **0.195** |
| `fecal` | `fecal_siamese_block` | 8 | 1024 | 65536 | 50.0 | **0.764** | **0.144** |
| `fecal` | `fecal_siamese_block` | 32 | 1024 | 65536 | 50.0 | **2.181** | **0.340** |
| `fecal` | `fecal_siamese_block` | 64 | 1024 | 65536 | 50.0 | **2.278** | **0.337** |
| `fecal` | `fecal_siamese_block` | 1 | 4096 | 1408 | 50.0 | **0.358** | **0.033** |
| `fecal` | `fecal_siamese_block` | 8 | 4096 | 1408 | 50.0 | **0.754** | **0.229** |
| `fecal` | `fecal_siamese_block` | 32 | 4096 | 1408 | 50.0 | **2.192** | **0.796** |
| `fecal` | `fecal_siamese_block` | 64 | 4096 | 1408 | 50.0 | **3.495** | **1.240** |
| `fecal` | `fecal_siamese_block` | 1 | 4096 | 65536 | 50.0 | **0.160** | **0.024** |
| `fecal` | `fecal_siamese_block` | 8 | 4096 | 65536 | 50.0 | **0.189** | **0.029** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 1024 | 1408 | 50.0 | **3.308** | **1.228** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 1024 | 1408 | 50.0 | **16.87** | **4.306** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 1024 | 1408 | 50.0 | **51.43** | **11.87** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 1024 | 1408 | 50.0 | **55.97** | **14.82** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 1024 | 65536 | 50.0 | **0.916** | **0.871** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 1024 | 65536 | 50.0 | **1.410** | **1.392** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 1024 | 65536 | 50.0 | **3.085** | **3.030** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 1024 | 65536 | 50.0 | **3.184** | **3.094** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 4096 | 1408 | 50.0 | **2.906** | **1.086** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 4096 | 1408 | 50.0 | **3.942** | **2.002** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 4096 | 1408 | 50.0 | **9.530** | **4.941** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 4096 | 1408 | 50.0 | **10.70** | **5.505** |
| `raptorq` | `cberner_raptorq_plan` | 1 | 4096 | 65536 | 50.0 | **0.782** | **0.781** |
| `raptorq` | `cberner_raptorq_plan` | 8 | 4096 | 65536 | 50.0 | **1.206** | **1.207** |
| `raptorq` | `cberner_raptorq_plan` | 32 | 4096 | 65536 | 50.0 | **2.685** | **2.711** |
| `raptorq` | `cberner_raptorq_plan` | 64 | 4096 | 65536 | 50.0 | **2.763** | **2.739** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 1024 | 1408 | 50.0 | **3.685** | **1.631** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 1024 | 1408 | 50.0 | **23.06** | **7.838** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 1024 | 1408 | 50.0 | **80.55** | **22.48** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 1024 | 1408 | 50.0 | **130.29** | **28.91** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 1024 | 65536 | 50.0 | **2.137** | **1.192** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 1024 | 65536 | 50.0 | **2.353** | **2.003** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 1024 | 65536 | 50.0 | **5.866** | **5.076** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 1024 | 65536 | 50.0 | **6.113** | **5.330** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 4096 | 1408 | 50.0 | **2.812** | **1.353** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 4096 | 1408 | 50.0 | **4.986** | **3.117** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 4096 | 1408 | 50.0 | **12.80** | **7.898** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 4096 | 1408 | 50.0 | **14.68** | **8.593** |
| `wirehair` | `wirehair_v1_reuse` | 1 | 4096 | 65536 | 50.0 | **1.813** | **1.077** |
| `wirehair` | `wirehair_v1_reuse` | 8 | 4096 | 65536 | 50.0 | **2.045** | **1.756** |
| `wirehair` | `wirehair_v1_reuse` | 32 | 4096 | 65536 | 50.0 | **5.053** | **4.377** |
| `wirehair` | `wirehair_v1_reuse` | 64 | 4096 | 65536 | 50.0 | **5.222** | **4.530** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 1024 | 1408 | 50.0 | **2.548** | **2.143** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 1024 | 1408 | 50.0 | **15.90** | **7.743** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 1024 | 1408 | 50.0 | **53.79** | **21.70** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 1024 | 1408 | 50.0 | **89.02** | **26.92** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 1024 | 65536 | 50.0 | **1.630** | **1.184** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 1024 | 65536 | 50.0 | **2.098** | **1.701** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 1024 | 65536 | 50.0 | **5.596** | **4.190** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 1024 | 65536 | 50.0 | **6.086** | **4.548** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 4096 | 1408 | 50.0 | **2.289** | **2.152** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 4096 | 1408 | 50.0 | **4.205** | **2.994** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 4096 | 1408 | 50.0 | **10.78** | **7.394** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 4096 | 1408 | 50.0 | **13.64** | **8.187** |
| `wirehair` | `wirehair_v2_borrowed` | 1 | 4096 | 65536 | 50.0 | **1.570** | **1.178** |
| `wirehair` | `wirehair_v2_borrowed` | 8 | 4096 | 65536 | 50.0 | **1.887** | **1.625** |
| `wirehair` | `wirehair_v2_borrowed` | 32 | 4096 | 65536 | 50.0 | **5.022** | **4.043** |
| `wirehair` | `wirehair_v2_borrowed` | 64 | 4096 | 65536 | 50.0 | **5.443** | **4.399** |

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
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | burst | 32 | ok | 1.980 | **2.144** | 2.3 us / 2.4 us | **2.655** | 81.2 us / 82.6 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | burst | 32 | ok | 4.538 | **4.915** | 0.6 us / 1.3 us | **3.833** | 54.7 us / 59.2 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | burst | 32 | ok | 0.139 | **0.151** | 35.4 us / 37.4 us | **0.054** | 2666.6 us / 2696.3 us | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 10.0 | uniform | 5 | ok | 4.188 | **5.362** | 2.4 us / 2.4 us | **9.071** | - |  |
| `siamese` | `copy_staged` | 128 | 1408 | 10.0 | uniform | 5 | ok | 5.214 | **6.676** | 1.3 us / 1.6 us | **9.665** | - |  |
| `swif` | `copy_staged` | 128 | 1408 | 10.0 | uniform | 5 | ok | 0.327 | **0.418** | 37.4 us / 38.4 us | **0.036** | - |  |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 16 | ok | 2.483 | **2.797** | 2.4 us / 2.4 us | **8.555** | 42.5 us / 44.4 us |  |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 16 | ok | 4.716 | **5.312** | 0.9 us / 1.1 us | **10.39** | 31.2 us / 32.6 us |  |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 16 | ok | 0.177 | **0.200** | 35.4 us / 36.4 us | **0.043** | 2816.2 us / 3212.7 us |  |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 32 | ok | 1.675 | **1.627** | 2.3 us / 2.4 us | **2.669** | 80.7 us / 82.0 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 32 | ok | 3.822 | **3.711** | 0.6 us / 1.0 us | **3.773** | 55.3 us / 57.9 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 32 | ok | 0.116 | **0.113** | 35.4 us / 36.3 us | **0.046** | 2690.2 us / 2706.9 us | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 1408 | 25.0 | uniform | 15 | ok | 2.079 | **2.342** | 2.4 us / 2.4 us | **3.643** | - |  |
| `siamese` | `copy_staged` | 128 | 1408 | 25.0 | uniform | 15 | ok | 4.596 | **5.177** | 0.9 us / 1.2 us | **6.053** | - |  |
| `swif` | `copy_staged` | 128 | 1408 | 25.0 | uniform | 15 | ok | 0.160 | **0.181** | 35.5 us / 36.5 us | **0.029** | - |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 32 | ok | 3.428 | **4.387** | 3.2 us / 4.0 us | **10.60** | 221.2 us / 227.7 us |  |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 32 | ok | 0.050 | **0.065** | 284.9 us / 286.6 us | **0.007** | 89.35 ms / 89.37 ms |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 256 | ok | 0.018 | **0.019** | 285.2 us / 286.8 us | **0.004** | 291.12 ms / 291.56 ms | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 1024 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 1024 | 1408 | 10.0 | uniform | 5 | ok | 3.224 | **4.127** | 3.2 us / 3.9 us | **5.691** | - |  |
| `swif` | `copy_staged` | 1024 | 1408 | 10.0 | uniform | 5 | ok | 0.058 | **0.074** | 284.9 us / 288.3 us | **0.009** | - |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 32 | ok | 2.005 | **2.258** | 2.8 us / 3.6 us | **10.95** | 199.4 us / 202.1 us |  |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 32 | ok | 0.023 | **0.026** | 285.1 us / 287.6 us | **0.005** | 53.47 ms / 53.64 ms |  |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 256 | ok | 0.015 | **0.014** | 285.1 us / 287.8 us | **0.004** | 291.97 ms / 292.64 ms | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 1024 | 1408 | 25.0 | uniform | 15 | ok | 1.802 | **2.030** | 2.9 us / 3.3 us | **2.620** | - |  |
| `swif` | `copy_staged` | 1024 | 1408 | 25.0 | uniform | 15 | ok | 0.026 | **0.029** | 285.2 us / 287.3 us | **0.006** | - |  |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | burst | 32 | ok | 1.114 | **1.426** | 12.1 us / 13.5 us | **10.68** | 787.8 us / 801.9 us |  |
| `swif` | `encode_only` | 4096 | 1408 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0118,enc_mpps=0.0092,rep_p50_us=1183.0) |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0118,enc_mpps=0.0092,rep_p50_us=1183.0) |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_reference_decoder_timeout_8s;encode_only_measured(enc_gbps=0.0118,enc_mpps=0.0092,rep_p50_us=1183.0) |
| `ccat` | `copy_staged` | 4096 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 4096 | 1408 | 10.0 | uniform | 5 | ok | 1.104 | **1.413** | 12.2 us / 13.7 us | **2.390** | - |  |
| `swif` | `copy_staged` | 4096 | 1408 | 10.0 | uniform | 5 | ok | 0.017 | **0.022** | 1142.4 us / 1316.6 us | **0.002** | - |  |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | burst | 32 | ok | 0.549 | **0.618** | 11.6 us / 12.9 us | **10.52** | 775.5 us / 812.0 us |  |
| `swif` | `encode_only` | 4096 | 1408 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0047,enc_mpps=0.0042,rep_p50_us=1184.1) |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0047,enc_mpps=0.0042,rep_p50_us=1184.1) |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 1408 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_reference_decoder_timeout_8s;encode_only_measured(enc_gbps=0.0047,enc_mpps=0.0042,rep_p50_us=1184.1) |
| `siamese` | `copy_staged` | 4096 | 1408 | 25.0 | uniform | 15 | ok | 0.548 | **0.617** | 12.0 us / 13.4 us | **0.914** | - |  |
| `swif` | `copy_staged` | 4096 | 1408 | 25.0 | uniform | 15 | ok | 0.008 | **0.009** | 1142.4 us / 1145.4 us | **0.001** | - |  |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0024,rep_p50_us=4571.8) |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0024,rep_p50_us=4571.8) |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0024,rep_p50_us=4571.8) |
| `ccat` | `copy_staged` | 16384 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 16384 | 1408 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | SIAMESE_MAX_PACKETS=16000 |
| `swif` | `encode_only` | 16384 | 1408 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0024,rep_p50_us=4571.8) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4571.7) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4571.7) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4571.7) |
| `swif` | `encode_only` | 16384 | 1408 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0011,rep_p50_us=4571.7) |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.030 | **1.501** | 110.9 us / 120.1 us | **1.886** | 3930.7 us / 4346.7 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.049 | **2.456** | 34.9 us / 67.8 us | **2.304** | 3060.7 us / 3189.2 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | burst | 32 | ok | 0.003 | **0.156** | 1592.5 us / 1614.6 us | **0.106** | 68.00 ms / 68.10 ms | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.075 | **4.470** | 110.8 us / 115.7 us | **6.313** | - |  |
| `siamese` | `copy_staged` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.092 | **5.465** | 52.6 us / 68.7 us | **6.942** | - |  |
| `swif` | `copy_staged` | 128 | 65536 | 10.0 | uniform | 5 | ok | 0.009 | **0.551** | 1592.8 us / 1602.3 us | **0.153** | - |  |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.041 | **2.131** | 108.9 us / 113.5 us | **3.721** | 2717.9 us / 2790.8 us |  |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.055 | **2.865** | 41.2 us / 50.4 us | **3.829** | 2499.4 us / 2716.6 us |  |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 16 | ok | 0.004 | **0.207** | 1593.2 us / 1596.1 us | **0.095** | 58.13 ms / 58.31 ms |  |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.029 | **1.314** | 107.6 us / 110.9 us | **1.964** | 3884.1 us / 3955.0 us | burst_tail_repairs_at_window_W |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.049 | **2.227** | 32.5 us / 48.3 us | **2.346** | 3015.1 us / 4951.4 us | burst_tail_repairs_at_window_W |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 32 | ok | 0.003 | **0.117** | 1593.4 us / 1599.2 us | **0.089** | 68.09 ms / 68.35 ms | burst_tail_repairs_at_window_W |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 256 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.041 | **2.142** | 109.8 us / 111.5 us | **2.879** | - |  |
| `siamese` | `copy_staged` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.081 | **4.263** | 40.2 us / 48.4 us | **4.742** | - |  |
| `swif` | `copy_staged` | 128 | 65536 | 25.0 | uniform | 15 | ok | 0.004 | **0.217** | 1593.4 us / 1595.3 us | **0.102** | - |  |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 32 | ok | 0.038 | **2.285** | 268.5 us / 295.9 us | **4.197** | 19.40 ms / 19.76 ms |  |
| `swif` | `encode_only` | 1024 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0491,enc_mpps=0.0008,rep_p50_us=13343.3) |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 1024 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0491,enc_mpps=0.0008,rep_p50_us=13343.3) |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 65536 | 10.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `ccat` | `copy_staged` | 1024 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 1024 | 65536 | 10.0 | uniform | 5 | ok | 0.039 | **2.344** | 272.8 us / 309.4 us | **3.214** | - |  |
| `swif` | `encode_only` | 1024 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0491,enc_mpps=0.0008,rep_p50_us=13343.3) |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 32 | ok | 0.023 | **1.214** | 244.3 us / 279.6 us | **4.377** | 16.98 ms / 26.61 ms |  |
| `swif` | `encode_only` | 1024 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0196,enc_mpps=0.0004,rep_p50_us=13385.9) |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 1024 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0196,enc_mpps=0.0004,rep_p50_us=13385.9) |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `swif` | `copy_staged` | 1024 | 65536 | 25.0 | burst | 1024 | `infeasible_window` | - | - | - | - | - | E>=W |
| `siamese` | `copy_staged` | 1024 | 65536 | 25.0 | uniform | 15 | ok | 0.024 | **1.236** | 245.1 us / 264.7 us | **1.764** | - |  |
| `swif` | `encode_only` | 1024 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0196,enc_mpps=0.0004,rep_p50_us=13385.9) |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | burst | 32 | ok | 0.012 | **0.718** | 1128.5 us / 1262.6 us | **4.169** | 72.60 ms / 84.09 ms |  |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0123,enc_mpps=0.0002,rep_p50_us=53169.7) |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0123,enc_mpps=0.0002,rep_p50_us=53169.7) |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0123,enc_mpps=0.0002,rep_p50_us=53169.7) |
| `ccat` | `copy_staged` | 4096 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 4096 | 65536 | 10.0 | uniform | 5 | ok | 0.013 | **0.779** | 1143.2 us / 1198.1 us | **1.375** | - |  |
| `swif` | `encode_only` | 4096 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0123,enc_mpps=0.0002,rep_p50_us=53169.7) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | burst | 32 | ok | 0.006 | **0.311** | 1056.2 us / 1102.4 us | **4.253** | 68.82 ms / 68.95 ms |  |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0001,rep_p50_us=53177.7) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | burst | 256 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0001,rep_p50_us=53177.7) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | burst | 1024 | `unsupported_burst` | - | - | - | - | - | SIAMESE_kMaximumLossRecoveryCount=255 |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0001,rep_p50_us=53177.7) |
| `siamese` | `copy_staged` | 4096 | 65536 | 25.0 | uniform | 15 | ok | 0.007 | **0.354** | 1078.8 us / 1231.8 us | **0.589** | - |  |
| `swif` | `encode_only` | 4096 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0049,enc_mpps=0.0001,rep_p50_us=53177.7) |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0001,rep_p50_us=212572.0) |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0001,rep_p50_us=212572.0) |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0001,rep_p50_us=212572.0) |
| `ccat` | `copy_staged` | 16384 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | CCAT_MAX_WINDOW_PACKETS=192 |
| `siamese` | `copy_staged` | 16384 | 65536 | 10.0 | uniform | 5 | `unsupported_W` | - | - | - | - | - | SIAMESE_MAX_PACKETS=16000 |
| `swif` | `encode_only` | 16384 | 65536 | 10.0 | uniform | 5 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0031,enc_mpps=0.0001,rep_p50_us=212572.0) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | burst | 32 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=212654.2) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | burst | 256 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=212654.2) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | burst | 1024 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=212654.2) |
| `swif` | `encode_only` | 16384 | 65536 | 25.0 | uniform | 15 | `skipped_slow` | - | - | - | - | - | swif_O(W^3)+O(N^2*S)_no_eviction_decoder_exceeds_10s;encode_only_measured(enc_gbps=0.0012,enc_mpps=0.0000,rep_p50_us=212654.2) |

### Mode 2 Multi-Core Scaling (Multi-Stream across Physical Cores)

| Codec | Threads | Placement | Copy Mode | W | S | Repair % | Aggregate Enc Mpps | Aggregate Enc GB/s | Aggregate Dec GB/s |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `ccat` | 8 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 31.199 | **39.95** | **77.33** |
| `ccat` | 8 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 28.143 | **36.04** | **68.89** |
| `ccat` | 32 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 53.215 | **68.14** | **138.71** |
| `ccat` | 32 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 94.135 | **120.54** | **248.38** |
| `ccat` | 64 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 73.992 | **94.74** | **186.31** |
| `siamese` | 8 | `ccd_spread` | `copy_staged` | 1024 | 1408 | 10.0 | 23.728 | **30.38** | **41.21** |
| `siamese` | 8 | `compact` | `copy_staged` | 1024 | 1408 | 10.0 | 18.558 | **23.76** | **31.13** |
| `siamese` | 32 | `ccd_spread` | `copy_staged` | 1024 | 1408 | 10.0 | 71.740 | **91.84** | **127.19** |
| `siamese` | 32 | `compact` | `copy_staged` | 1024 | 1408 | 10.0 | 62.389 | **79.87** | **102.20** |
| `siamese` | 64 | `compact` | `copy_staged` | 1024 | 1408 | 10.0 | 97.370 | **124.65** | **134.10** |
| `swif` | 8 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 2.514 | **3.220** | **0.177** |
| `swif` | 8 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 2.685 | **3.438** | **0.190** |
| `swif` | 32 | `ccd_spread` | `copy_staged` | 128 | 1408 | 10.0 | 9.168 | **11.74** | **0.655** |
| `swif` | 32 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 9.280 | **11.88** | **0.650** |
| `swif` | 64 | `compact` | `copy_staged` | 128 | 1408 | 10.0 | 17.236 | **22.07** | **1.244** |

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

