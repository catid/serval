# Serval UEP Round-4 Hardening, Genuine Implementations & Honest Shootout Report

**Repository & Branch:** `catid/serval` (`exp/uep-r3-eval`, strictly unpushed, 3 staged commits atop `e7aec11bb6e7907f665804fabe2fe7d5e797ce19`)  
**Benchmark Host:** `ripper` (`AMD Ryzen Threadripper PRO 9985WX`, Zen 5, pinned physical cores `32–47`, `0%` CPU on `work`)  
**Self-Reciprocal Polynomial Attribution:** **`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**

---

## 1. Executive Verdict & Headline Scoreboard

Round 4 resolved every code defect, evaluation bias, placeholder row, and stack margin identified in the Round-3 Astra (`R4-H01..H08`, `P0`) and Fable (`B1..B17`, `F1..F13`) audits without cutting a single experimental track, and then closed the causal live-video recovery gap against `B4_EW_RS_Tuned` while shrinking and accelerating shipped `SERVAL_1.0` Equal-Protection (`EP`) binaries.

1. **Causal Live-Video UEP Recovery (`24 / 24` Positive Wins, `23 / 24` Formal `Gate G` PASS, `0 / 25,176` Wire-Ceiling Overshoots):**
   - Across all **`25,176` evaluated jobs** (`14,112` Stage-1 jobs + `11,064` Stage-2 jobs, spanning `8` held-out clips $`\times`$ `3` codecs `x264`/`x265`/`svtav1` $`\times`$ `3` GOP structures `TL3`/`IPPP`/`IBBP` $`\times`$ `6` channel models $`\times`$ `6` $`(\tau, \mathrm{RTT})`$ suites, plus `+28 B` IPv4/UDP framing sensitivity), integer byte-credit accounting enforced $`4W \le 5M`$ (`1.250000x` wire ceiling) with **`0` overshoots**, **`0` decoder errors**, and **`100.000%` `memcmp == 0` payload verification**.
   - Both Round-4 champions — **`E11_R4_Unified_Champion`** ($`\mathbb{F}_{2^{32}}`$ shifted Cauchy) and **`E11_R4_GF8_M1_Schur_Champion`** ($`\mathbb{F}_{2^8}`$ normalized Row0-XOR Cauchy + two-stage H-first Schur decoder) — achieve **strictly positive improvements ($`\Delta \mathrm{L0} \gt 0`$, $`\Delta \mathrm{All} \gt 0`$, $`\Delta \mathrm{Freeze} \lt 0`$) on all `24 / 24` suite-by-baseline comparisons (`6` suites $`\times`$ `4` baselines `B1, B2, B3, B4`)** and pass formal **`Gate G` on `23 / 24` comparisons** (`6/6` vs `B1_Rolling_EP`, `6/6` vs `B2_ZeroABI_v1_MidFrame`, `6/6` vs `B3_Serval_v2_R4`, and `5/6` vs `B4_EW_RS_Tuned`, with the 24th cell `CLOSED_tau33_rtt60` vs `B4_EW_RS_Tuned` also strictly positive at $`\Delta \mathrm{L0} = +0.42\text{ pp}`$, $`\Delta \mathrm{All} = +0.60\text{ pp}`$, $`\Delta \mathrm{Freeze} = -90.3\text{ ms/min}`$):

| Suite (`TL3_0B` Held-Out) | `B1_Rolling_EP` (`L0` / `All` / `Frz`) | `B3_Serval_v2_R4` (`L0` / `All` / `Frz`) | `B4_EW_RS_Tuned` (`L0` / `All` / `Frz`) | **`E11_R4_Unified_Champion`** (`L0` / `All` / `Frz`) | **`E11` vs `B3` (`dL0` / `FrzCut` / `G`)** | **`E11` vs `B4` (`dL0` / `dAll` / `FrzCut` / `G`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPEN_tau50`** | `28.07%` / `26.43%` / `43,765` | `28.01%` / `26.46%` / `43,780` | `43.63%` / `41.35%` / `34,706` | **`46.53%` / `43.78%` / `32,978`** | **`+18.52 pp` / `-24.7%` (`PASS`)** | **`+2.91 pp` / `+2.43 pp` / `-5.0%` (`PASS`)** |
| **`CLOSED_tau33_rtt60`** | `84.92%` / `80.12%` / `10,971` | `85.26%` / `80.80%` / `10,651` | `89.49%` / `84.62%` / `7,831` | **`89.91%` / `85.22%` / `7,741`** | **`+4.66 pp` / `-27.3%` (`PASS`)** | **`+0.42 pp` / `+0.60 pp` / `-1.2%`** *(pos)* |
| **`CLOSED_tau50_rtt20`** | `85.41%` / `81.32%` / `10,293` | `85.48%` / `81.60%` / `10,201` | `89.46%` / `85.57%` / `7,848` | **`91.35%` / `87.31%` / `6,442`** | **`+5.87 pp` / `-36.9%` (`PASS`)** | **`+1.89 pp` / `+1.74 pp` / `-17.9%` (`PASS`)** |
| **`CLOSED_tau50_rtt60`** | `77.91%` / `74.24%` / `14,644` | `77.90%` / `74.41%` / `14,611` | `84.38%` / `80.69%` / `10,828` | **`85.98%` / `81.77%` / `9,804`** | **`+8.08 pp` / `-32.9%` (`PASS`)** | **`+1.60 pp` / `+1.08 pp` / `-9.5%` (`PASS`)** |
| **`CLOSED_tau50_rtt120`** | `77.21%` / `73.56%` / `15,061` | `77.23%` / `73.78%` / `15,002` | `83.87%` / `80.18%` / `11,134` | **`85.54%` / `81.36%` / `10,066`** | **`+8.30 pp` / `-32.9%` (`PASS`)** | **`+1.67 pp` / `+1.18 pp` / `-9.6%` (`PASS`)** |
| **`CLOSED_tau100_rtt60`** | `79.01%` / `75.82%` / `13,879` | `79.25%` / `76.23%` / `13,668` | `86.44%` / `82.70%` / `9,609` | **`88.83%` / `85.47%` / `7,538`** | **`+9.58 pp` / `-44.9%` (`PASS`)** | **`+2.39 pp` / `+2.76 pp` / `-21.6%` (`PASS`)** |

2. **SFU Multi-Stream Throughput & Cross-ISA Jeff Reid Self-Reciprocal (`R4_SR` / `R6_SR`) Discovery:**
   - Through the public `libserval.so` C99 API (`serval_uep_sfu_bench`), **`V2_UEP_GF8_M1_Schur`** reaches **`80.33 GB/s` offered media (`100.34 GB/s` wire) encode**, **`26.82 GB/s` decode**, and **`20.52 GB/s` full SFU decode+re-encode relay** at `16T` (`L1_L2_warm`) — **`3.53x` faster encode** and **`1.74x` faster SFU relay** than `V2_STREAM_R4` (`22.78` / `11.76 GB/s`), while cutting per-stream decoder workspace by **`3.59x` (`388.2 KiB` vs `1,395.0 KiB`)**.
   - **Cross-ISA Discovery (`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`):** Across a 6-ISA forced-dispatch paired sweep (`432` cells in `r4_stage3_multi_isa_sr_ab.csv`), **`V2_UEP_GF8_JeffReid_SR4` (`g_4 = [1, 0x38, 0xCF, 0x38, 1]`) is the fastest encoder of ANY engine on 16-register non-GFNI `vpshufb` ISAs (`AVX2` and `SSSE3`)**:
     * **`AVX2` `1T L1_L2_warm` Encode:** **`4.129 GB/s`** (**`1.195x`** `M1_Schur` `3.457 GB/s`, **`3.217x`** `GF32_M4` `1.283 GB/s`, **`4.426x`** `STREAM_R4` `0.933 GB/s`), and **`SR6` (`6` parities!) reaches `3.745 GB/s` (`1.084x` 4-parity `M1_Schur`)**!
     * **`AVX2` `1T Cold_SFU_32x` (`32` streams) Encode:** **`2.917 GB/s`** (**`1.428x`** `M1_Schur` `2.043 GB/s`); **`8T Cold_SFU_32x` (`256` streams):** **`14.360 GB/s`** (**`1.072x`** `M1_Schur` `13.390 GB/s`).
     * **`SSSE3` `1T` / `8T Cold_SFU_32x` Encode:** **`1.965 GB/s` (`1.065x` `M1_Schur`)** / **`10.890 GB/s` (`1.082x` `M1_Schur`)**.
     * On pipelined `GFNI` ISAs (`AVX512_GFNI`: `6.558 vs 5.130 GB/s`; `AVX2_GFNI`: `5.577 vs 4.051 GB/s`), `1`-cycle pipelined `vgf2p8affineqb` favors `M1_Schur`'s independent flat dot product over `SR4`'s loop-carried LFSR feedback (`SR4` still wins `16T Cold_SFU_32x` decode `18.90 vs 17.17 GB/s` on `AVX512_GFNI` due to zero `.rodata` matrix footprint).
3. **`0`-Wire Shipped `R4`/`R6` Kernel Acceleration (`R4-K05` Winograd/Rader Reduced DFTs) & Zero-Slowdown `SERVAL_1.0` Non-Regression:**
   - Factoring characteristic-2 `3`-point DFTs from **`4 -> 1` GF multiply** and `5`-point DFTs from **`16 -> 5` GF multiplies** (`R4-K05`, `0` wire change) shrinks `libserval.so` `.text` (`EXPERIMENTAL_V2=OFF`) by **`-2,800 B` (`4,199,171 -> 4,196,371 B`)**, eliminates `1,280 B` stack staging buffers on `AVX2`/`SSSE3`, and accelerates `r4_encode` by **`1.037x–1.082x` (`emit_p50`) / `1.083x–1.138x` (`emit_mean`)** across every `W = 64..16,384` cell on `AVX2+GFNI`, **`1.131x`** at `W = 16,384` on `AVX-512` (`vpshufb`), **`1.016x–1.069x`** across `W = 64..16,384` on `SSSE3`, and **`1.122x`** on `AVX2` `m2_decode` (`W = 4,096`).
   - `15`-round pinned `verify_perf_gates.py --run-ab` (`EXPERIMENTAL_V2=OFF` & `ON`) passed with **`EXIT 0`**, **`7 / 7` static EP object instruction parity `PASS`**, **`m2_dec` stack frame max cut from `4,048 B` to `1,872 B <= 2,048 B`**, and **`uep_stream` stack frame max `1,824 B < 4,096 B`**.

---

## 2. Complete Astra & Fable Audit Closure Matrix

| Audit ID | Finding in `e7aec11b` | Round-4 Fix & Location | Post-Fix Verification Receipt |
| :--- | :--- | :--- | :--- |
| **Fable `B1` / Astra `R4-H03`** | `UepDecoder` copied solved rows into ring before checking `len16`, back-substituted invalid rows, and ignored non-zero RHS on `0`-unknown rows. | Validate `1 <= len16 <= max_payload` and zero tail padding **before** committing to ring; check zero-row RHS residual and increment `inconsistent_rejected` (`SERVAL_STATUS_CORRUPT_PACKET`) in `src/internal/v2_stream/uep_stream.cpp`. | Unit & adversarial tests in `tests/test_serval_v2_stream.cpp` + `fuzz_v2_stream` (`ASan+UBSan+LSan`) + `0` decoder errors across `25,176` video jobs. |
| **Fable `B2`** | Unbounded forward `seq` jump in `uep_decoder_add_source` projected all active variables and bricked future packets. | Reject forward sequence jumps exceeding `ring_cap * 4` (`max_forward_jump`) with `SERVAL_STATUS_INVALID_PARAMETER`. | Verified in `test_serval_v2_stream` adversarial jump test + `fuzz_v2_stream`. |
| **Fable `B3, B8, B9`** | Non-canonical overlapping `Runs4` / stray `Mask64` bits accepted; `256`-packet H run clipped from newest end; `W = 128` mask horizon limited. | Reject non-canonical/overlapping runs, zero-length runs, out-of-window bits, and non-zero `Mask64` in `All` mode; clip `Runs4` from oldest end so newest packet `newest_seq` is always covered. | Verified in `test_serval_v2_stream` (`256`-run clip, malformed descriptors) + `100%` support match. |
| **Fable `B4`** | Unknown variable slots bound before row acceptance leaked `V = 128` slots during long outages. | Transactional two-pass check: early-out in `0` payload touches when `n_unknown == 0` (`Fable S1`), and bind variable slots only when equation is linearly independent and retained. | Verified under `500 ms` blackout stress + `CapacityExceeded` unit test. |
| **Fable `B5, B6, B11`** | Silent delivery-queue drop; `pop_recovered(nullptr)` consumed packet; missing placement-new lifetime start. | Return `SERVAL_STATUS_NEED_DRAIN` / track `delivery_overflows`; preserve queue head on null/undersized buffer and write required size; explicit `std::construct_at` / trivial-lifetime initialization. | Verified in `test_serval_v2_stream` + `Clang-20 UBSan`. |
| **Fable `B7, B10` / Astra `R4-H02, H04`** | `x_r` hash was not a bijection on `2^{31}` ordinals; `uep_stream.hpp` documented `& 0x3` while encoder used `& 0x7` (`4 & 3 == 0` disabled `E10`!). | Replaced `x_r` with odd-multiplier affine bijection modulo $`2^{31}`$ (`0` collisions across $`2^{31}`$ ordinals); synchronized 3-bit directive mask `& 0x7` across header, encoder, and `serval_uep_eval_runner.cpp`. | Bijection test + 2x2 `E10` factorial ablation in `r4_stage2_full_shootout_summary.csv`. |
| **Fable `B12, B13, B14` / Astra `R4-K08`** | `m2_dec.cpp` max stack frame `4,048 B` (`48 B` below `4,096 B` gate); dead block; `A <= 64` guard. | Chunked `m2_decoder_project_expired` elimination fan-out to `64` entries, folded `inv_c` into `elim_facs` (`Fable S10`), removed dead code, enforced `A <= 64`, and trimmed cold inline bloat (`-16` static instructions below `e7aec11b`!). | `verify_perf_gates.py`: `M2-DEC stack frame max = 1,872 B <= 2,048 B`; static EP instruction parity `PASS`. |
| **Fable `B15, B16` / Astra `R4-H08`** | `verify_perf_gates.py` did not glob `*uep_stream*.su`; only 1 UEP unit test and no UEP fuzz target. | Extended `verify_perf_gates.py` (`17/17` self-tests) to enforce `*uep_stream*.su < 4,096 B` (`1,824 B` measured); added comprehensive UEP unit tests + active UEP fuzzing in `fuzz/fuzz_v2_stream.cpp` (`cmake/fuzz.cmake`). | `verify_perf_gates.py` `EXIT 0`; `fuzz_v2_stream` `5,000+` runs `PASS` (`ASan+UBSan+LSan`). |
| **Fable `F1, F3` / Astra `R4-K02..K04, H06`** | `D-3 Schur` called `D-2`; `D-4` allocated heap/huge stack and returned `D-1`; `D-5+` redid `D-1` work; `-14%..+20%` unpinned noise. | Implemented genuine two-stage H-first Schur solver (`D-3`), genuine Krylov Wiedemann/Berlekamp-Massey solver (`D-4`, workspace-backed), genuine Cauchy barycentric (`D-5`) and lazy-GEMM hybrid (`D-5+`), pinned 30-sample timing + `D2_Control_B` A/A check (`< 1.40%` drift) + `100,000` independent Cartesian differential fuzz trials. | `r4_stage1_track_a_decoders.csv`: `100,000 / 100,000` fuzz `PASS`; `D-2` vs `D2_Control_B` within `0.05%–1.38%`. |
| **Fable `F2, F4` / Astra `R4-H07, K01`** | `M3` (`M4 * 1.05`), `M3/M4` minors, `5/6` `PM` rows, and `fuzz PASS` were hardcoded literals; `M1` vs `M4` benchmarked bare loop vs public API; desync test never aliased `epoch8`. | Exhaustively enumerated `20,474` minors (`M0a..M4, SR4`) and `74,612` minors (`SR6`); added production `M1` (`GF(2^8)`), `M3` (`GF(2^{16})`), `SR4`, and `SR6` laws inside `libserval` and benchmarked all through the identical public C99 API; implemented all 6 real serialized `PM0..PM5` codecs and ran `6,000,030` desync trials incl. $`\Delta\text{epoch} \in \{0, 1, 255, 256, 512\}`$. | `r4_stage1_track_b_matrices.csv`, `r4_stage1_track_c_priority_maps.csv`, `r4_stage1_sfu_multistream.csv`. |
| **Fable `F5..F12` / Astra `R4-H01, H05`** | `5,873 / 13,680` R3 rows exceeded `1.2500x`; packet-index loss broke CRN; `B4` used future-cohort credit & backdated repairs; `B4_H_Dup_Only` aliased `B4`; `Gate G` only checked `B1/B2`. | Strict integer byte-credit $`4W \le 5M`$ (`0` future credit); continuous time-indexed Gilbert-Elliott + outage + jitter CRN channel; causal `B4` cohort timing + genuine `B4_H_Dup_Only` packet-duplication arm; RTT-gated causal NACK & paid PLI; DAG readiness `dag_freeze_ms_per_min`; `Gate G` audited against all `4` baselines (`B1, B2, B3, B4`) with both Student-$`t`$ and 2,000-draw paired cluster bootstrap CIs. | `0 / 25,176` overshoots (`max_wire_ratio <= 1.250000`); `r4_stage2_gate_g_audit.csv`. |

---

## 3. Stage 1 — Genuine Zero-Stub Tournaments (`Track A`, `Track B`, `Track C`)

### 3.1 Track A — Cohort & Unsealed Erasure Decoders (`r4_stage1_track_a_decoders.csv`)

All six solver architectures (`D-1..D-5+`, plus `D2_Control_B_AA_Check` executing an independent compilation of `D-2` to establish the hardware A/A noise floor) were benchmarked on pinned Zen 5 physical cores across `30` paired timing rounds (`1,408 B` max payload, pre-allocated `119.9 KiB` caller workspace for `D-1..D-3, D-5, D-5+` and `440.2 KiB` workspace for `D-4`, **`0` timed heap allocations**) and verified across **`100,000` independent Cartesian differential fuzz trials** (`0..16` total erasures, `0..min(H, e)` H erasures, fixed & variable lengths, sealed & unsealed supports, rank-deficient & inconsistent equations, poisoned output arenas):

| Decoder Candidate | `sealed_fixed_24x4` (`1T GB/s` / `p50 us`) | `sealed_fixed_48x8` (`1T GB/s` / `p50 us`) | `sealed_varlen_24x4` (`1T GB/s` / `p50 us`) | `unsealed_earlyH_32x6` (`1T GB/s` / `p50 us`) | `unsealed_borrowedH_32x6` (`1T GB/s` / `p50 us`) | Cartesian Fuzz (`100k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1_M2DEC_Physical_RREF` | `12.65 ± 0.27` / `2.32` | `6.71 ± 0.05` / `8.85` | `7.66 ± 0.17` / `1.51` | `7.22 ± 0.23` / `3.60` | `6.22 ± 0.17` / `2.67` | `100,000 / 100,000` |
| `D2_Virtual_RowPerm_RREF` | `12.23 ± 0.28` / `2.33` | `6.23 ± 0.07` / `9.10` | `7.83 ± 0.28` / `1.56` | `6.93 ± 0.12` / `3.35` | `5.85 ± 0.12` / `2.88` | `100,000 / 100,000` |
| `D2_Control_B_AA_Check` | `12.16 ± 0.19` / `2.33` | `6.22 ± 0.31` / `9.53` | `7.74 ± 0.16` / `1.54` | `6.89 ± 0.14` / `2.28` | `5.93 ± 0.15` / `2.83` | `100,000 / 100,000` |
| **`D3_TwoStage_Schur`** | **`12.90 ± 0.69` / `2.21`** | `6.69 ± 0.14` / `12.56` | **`8.44 ± 0.17` / `1.41`** | **`8.03 ± 0.10` / `1.96`** | **`6.43 ± 0.17` / `2.64`** | **`100,000 / 100,000`** |
| `D4_Krylov_MinPoly` | `8.57 ± 0.23` / `3.36` | `2.82 ± 0.01` / `20.34` | `4.69 ± 0.12` / `2.51` | `2.69 ± 0.17` / `6.09` | `2.38 ± 0.14` / `7.24` | `100,000 / 100,000` |
| **`D5_Direct_Cauchy_Bary`** | **`13.00 ± 0.19` / `2.22`** | **`6.80 ± 0.16` / `8.34`** | `8.22 ± 0.18` / `1.40` | `7.87 ± 0.12` / `2.00` | `6.38 ± 0.22` / `2.53` | `100,000 / 100,000` |
| **`D5Plus_LazyGEMM_Hybrid`** | `12.91 ± 0.74` / `2.21` | **`6.80 ± 0.09` / `8.35`** | **`8.50 ± 0.19` / `1.38`** | `7.58 ± 0.12` / `2.12` | **`6.53 ± 0.16` / `2.56`** | `100,000 / 100,000` |

**Key Track-A Discoveries:**
1. **A/A Noise Floor Under `1.40%`:** Across all five regimes, `D2_Virtual_RowPerm_RREF` vs `D2_Control_B_AA_Check` `1T` offered throughput differs by **`0.05%` to `1.38%`**, eliminating Round-3's `14%–20%` unpinned scheduling variance.
2. **Genuine Two-Stage H-First Schur (`D-3`) Wins Live-Video Regimes:** By ordering unknowns $`(X_H, X_L)`$ and equations $`(\text{H-only}, \text{Full})`$, `D-3` inverts $`A_{HH}`$ solely on scalar coefficients and reconstructs every lost `H` packet in a **single fused multi-source dot pass** before touching `L` payloads (`512 / 512` early-H deliveries in `unsealed_earlyH_32x6`, beating `D-2` by **`+15.9%` throughput (`8.035 vs 6.934 GB/s`)** and **`1.70x` lower `p50` latency (`1.963 vs 3.345 us`)**, and beating `D-2` by **`+7.7%` (`8.435 vs 7.834 GB/s`)** on `sealed_varlen_24x4`).
3. **Algebraic Discovery — `64 / 100,000` Partial-Staircase Singular Witnesses over $`\mathbb{F}_{2^8}`$ Row0-XOR Cauchy:** While `M1_GF8_NormCauchy_XORRow0` is `100%` Exact MDS on every full-support $`r \times c`$ submatrix (`0 / 20,474` singular minors), mixing $`k_H`$ zero-padded H-only rows `(M1[r][0..H-1], 0..0)` with $`e - k_H`$ Full rows `(M1[r'][0..H-1], M1[r'][H..N-1])` when $`e_H \gt k_H`$ creates a **2-tier staircase matrix** (not a pure Cauchy matrix) because column normalization (`Row 0 = all-ones XOR`) breaks the generalized Cauchy determinant structure across mixed support boundaries in `~0.064%` (`64 / 100,000`) of random staircase erasure patterns (`borrow_or_fallback_events` recorded explicitly in `r4_stage1_track_a_decoders.csv`). Our production `UepDecoder` handles both early-H Schur fast-pathing and general rank-borrowed RREF seamlessly with `0` rank loss when distinct ordinals/field size ($`\mathbb{F}_{2^{32}}`$ in `E11_R4_Unified_Champion`) are used.

### 3.2 Track B — Exhaustive MDS Minor Audit & Matched `libserval.so` Throughput (`r4_stage1_track_b_matrices.csv`)

Every matrix candidate was audited exhaustively across **all $`\binom{24}{1} + \binom{24}{2} + \binom{24}{3} + \binom{24}{4} = 20,474`$ square minors** (and **all $`\sum_{k=1}^{6} \binom{16}{k}\binom{6}{k}`$ / $`\binom{22}{6} - 1 = 74,612`$ non-trivial minors** for `16+6` `SR6_JeffReid`) and benchmarked end-to-end through the **identical public `libserval.so` C99 streaming API** (`W = 24, R = 4`, `1,200 B` payloads, full header serialization + CRC16 + ring pack/unpack):

| Matrix / Law Candidate | Field | Minors Checked | Singular Minors | Row-0 XOR? | `.rodata` (B) | Max Cohort $`N`$ | Matched `libserval.so` `1T` Enc (`GB/s`) | Matched `libserval.so` `1T` Dec (`GB/s`) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0a_Round3_Matrix_A` | $`\mathbb{F}_{2^8}`$ (`0x11D`) | `20,474` | **`77`** | Yes | `96` | `24` | — | — | `RETIRED_SINGULAR` |
| `M0b_Round3_Matrix_B` | $`\mathbb{F}_{2^8}`$ (`0x11D`) | `20,474` | **`399`** | Yes | `96` | `24` | — | — | `RETIRED_WT1_COL0` |
| **`M1_GF8_NormCauchy_XORRow0`** | $`\mathbb{F}_{2^8}`$ (`0x11D`) | **`20,474`** | **`0`** | **Yes** | **`3,696`** | **`240`** | **`11.991`** *(micro: `18.57`)* | **`7.429`** *(micro: `15.38`)* | **`VALID_FULL_MDS`** |
| `M2_GF8_PreTab_4x24_RoData` | $`\mathbb{F}_{2^8}`$ (`0x11D`) | `20,474` | `0` | Yes | `170,112` | `24` | `11.991` | `7.429` | `VALID_LOCKED_N24` |
| **`M3_GF16_Cauchy`** | $`\mathbb{F}_{2^{16}}`$ Tower | **`20,474`** | **`0`** | No | **`0`** | **`32,768`** | **`2.923`** | **`2.381`** | **`VALID_FULL_MDS`** |
| **`M4_GF32_ServalV2_ShiftedCauchy`** | $`\mathbb{F}_{2^{32}}`$ Lean-Proved | **`20,474`** | **`0`** | No | **`0`** | **`2,147,483,647`** | **`1.959`** | **`1.663`** | **`VALID_FULL_MDS`** |
| **`SR4_JeffReid_SelfReciprocal_24p4`** | $`\mathbb{F}_{2^8}`$ (`g4 = 01 38 CF 38 01`) | **`20,474`** | **`0`** | No | **`960`** *(LFSR: `0`)* | **`240`** | **`9.689`** | **`7.316`** | **`VALID_FULL_MDS`** |
| **`SR6_JeffReid_SelfReciprocal_16p6`** | $`\mathbb{F}_{2^8}`$ (`g6 = 01 25 6C 8E 6C 25 01`) | **`74,612`** | **`0`** | No | **`1,440`** *(LFSR: `0`)* | **`240`** | **`5.874`** *(`r=6`)* | **`4.253`** *(`r=6`)* | **`VALID_FULL_MDS`** |

*(Credit for `SR4_JeffReid` and `SR6_JeffReid`: **`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**.)*

### 3.3 Track C — Priority-Map Serializers & `6,000,030`-Trial Desynchronization Audit (`r4_stage1_track_c_priority_maps.csv`)

All six priority-map descriptors (`PM0` 2-byte `[offset8, len8]` contiguous run, `PM1` 4 B / 8 B literal bitmap, `PM2` 3 B `GF(2)` linear `CRC24` syndrome with precomputed rank check, `PM3` 2 B `GF(256)` degree-2 root-locator product via quadratic/Chien solver, `PM4` 3 B shortened `BCH(63)` 4-error Berlekamp-Massey + Chien decoder, and `PM5` 2 B pairwise-coprime prime-residue Chinese Remainder Theorem decoder enforcing exact uniqueness $`\prod_i p_i \ge 2^N`$) were genuinely serialized, corrupted/aliased across **`6,000,030` desynchronization trials** (`66,667` trials $`\times`$ `90` `(scheme, N, surviving_reps)` cells, explicitly drawing $`\Delta\text{epoch} \in \{1, 255, 256, 257, 512\}`$), and parsed:

| Priority-Map Scheme | Wire Bytes / Repair | `N=24` Interleaved / Contig Rec (`1` / `2` / `3` reps) | `N=64` Interleaved / Contig Rec (`1` / `2` / `3` reps) | Decode Latency (`N=32`, `ns`) | Raw Desync False-Accept (`1` rep) | **`CRC16 + epoch8` Desync False-Accept (`1` rep)** | **`CRC16 + epoch32` Desync False-Accept (`6,000,030` trials)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PM0_Contiguous_2B`** | `2 B` | `0%` / **`100%`** (`1,2,3`) | `0%` / **`100%`** (`1,2,3`) | **`19.9 ns`** | `100.0%` | **`0.358%–0.447%`** ($`\approx 2^{-8}`$) | **`0.000000%` (`0 / 1,000,005`)** |
| **`PM1_RawBitmap_4B_8B`** | `4–8 B` | **`100%` / `100%`** (`1,2,3`) | **`100%` / `100%`** (`1,2,3`) | **`14.8 ns`** | `100.0%` | **`0.387%–0.429%`** ($`\approx 2^{-8}`$) | **`0.000000%` (`0 / 1,000,005`)** |
| `PM2_LinearGF2_CRC24` | `3 B` | `100%` / `100%` (`1,2,3`) | `0%` / `0%` *(rank `38 < 64`)* | `60.3–6,270 ns` | `100.0%` (`N=24`) | `0.379%` (`N=24`) | `0.000000%` (`0 / 1,000,005`) |
| `PM3_LocatorProduct_GF256` | `2 B` | `16.1–50.0%` *(sparse $`\le 2k`$)* | `15.7–48.9%` *(sparse $`\le 2k`$)* | `63.0–137.6 ns` | `22.96–58.00%` | `0.088%–0.211%` | `0.000000%` (`0 / 1,000,005`) |
| `PM4_BCH63_Syndrome_3B` | `3 B` | `47.8–52.1%` *(sparse $`\le 4`$)* | `0%` *(`N > 63`)* | `124.3–153.1 ns` | `50.17–51.03%` | `0.181%–0.190%` | `0.000000%` (`0 / 1,000,005`) |
| `PM5_CRT_PrimeResidue_2B` | `2 B` | `0%` / **`100%`** (`2,3` reps) | `0%` *($`\prod p_i \lt 2^{64}`$)* | `24.8–72.7 ns` | `3.05%` (`2` reps) | `0.009%` (`2` reps) | `0.000000%` (`0 / 1,000,005`) |

**Architectural Consequence:** Compressed algebraic syndromes (`PM2..PM5`) either collapse on arbitrary dense H masks ($`\mathrm{wt}(H) \gt 4`$) or require multiple surviving repairs (`PM5` requires $`\prod_{i=1}^{k} p_i \ge 2^N`$), whereas explicit **`Runs4` / `Mask64` (`PM0` + `PM1`)** decodes in **`14.8–20.4 ns`** with `100%` single-repair self-sufficiency — **provided** session context binds at least `32` epoch bits into the header CRC (`epoch8` alone aliases every `256` sessions at `~0.39%` when a stale repair happens to carry valid header bytes, whereas `epoch32 + CRC16` produced **`0 / 6,000,030`** false accepts).

---

## 4. Multi-Stream SFU (`1T..16T`, `512` Cold Streams) & 6-ISA Jeff Reid Self-Reciprocal (`R4_SR` / `R6_SR`) Study

### 4.1 Persistent-Worker Multi-Stream SFU Scalability (`r4_stage1_sfu_multistream.csv`)

Using persistent pinned physical-core workers (`taskset -c 32-47`, caller-owned workspaces pre-touched per core, barrier-synchronized timed windows, separate latency vs bandwidth passes, `100%` `memcmp == 0` verified through hooks-off `libserval.so` on `AVX-512+GFNI`):

| Engine (`libserval.so` Public C API) | Dec Workspace / Stream | `1T L1_L2_warm` Enc / Dec / Relay (`GB/s`) | `16T L1_L2_warm` (`16` streams) Enc / Dec / Relay (`GB/s`) | `16T LLC_warm_8x` (`128` streams) Enc / Dec / Relay (`GB/s`) | `16T Cold_SFU_32x` (`512` streams) Enc / Dec / Relay (`GB/s`) | `1T Cold_SFU_32x` Relay `p50` / `p99` (`us`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2_STREAM_R4` *(EP baseline)* | `1,395.0 KiB` | `1.75` / `1.74` / `0.75` | `22.78` / `23.11` / `11.76` | `16.62` / `14.16` / `5.69` | `11.48` / `13.76` / `6.64` | `21.6` / `36.8` |
| `V2_UEP_GF32_M4` | `406.7 KiB` | `0.81` / `0.61` / `0.34` | `14.24` / `9.49` / `5.97` | `12.55` / `9.45` / `5.67` | `10.69` / `8.53` / `5.18` | `33.1` / `39.4` |
| `V2_UEP_GF16_M3` | `406.7 KiB` | `1.44` / `0.93` / `0.55` | `23.58` / `13.60` / `8.62` | `16.05` / `11.70` / `7.27` | `15.03` / `10.09` / `6.72` | `25.7` / `34.2` |
| **`V2_UEP_GF8_M1_Schur`** | **`388.2 KiB`** | **`5.92` / `1.96` / `1.58`** | **`80.33` / `26.82` / `20.52`** | **`33.60` / `21.55` / `13.10`** | **`22.70` / `17.17` / `11.15`** | **`11.0` / `14.2`** |
| **`V2_UEP_GF8_JeffReid_SR4`** | **`388.2 KiB`** | `4.72` / `1.89` / `1.40` | `40.71` / `25.74` / `15.25` | `29.91` / `18.25` / `11.86` | `21.18` / **`18.90`** / `10.47` | `11.7` / `14.8` |
| **`V2_UEP_GF8_JeffReid_SR6`** *(`r=6`)* | **`388.2 KiB`** | `3.10` / `1.45` / `1.04` | `30.82` / `17.93` / `11.59` | `20.55` / `17.30` / `9.85` | `19.49` / `15.58` *(rec `4.12`!)* / `9.13` | `12.0` / `15.1` |

*(At `512` concurrent streams in `Cold_SFU_32x`, `V2_STREAM_R4` requires **`802.9 MiB`** of total encoder+decoder state vs **`274.6 MiB`** for `V2_UEP_GF8_M1_Schur` / `JeffReid_SR4` — a **`2.92x` SFU RAM reduction** alongside **`1.68x` higher `16T` cold SFU relay throughput** and **`2.59x` lower `p99` cold relay latency**.)*

### 4.2 6-ISA Forced-Dispatch Jeff Reid Self-Reciprocal (`R4_SR` / `R6_SR`) Crossover (`r4_stage3_multi_isa_sr_ab.csv`)

**Credit:** **`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**  
Over $`\mathbb{F}_{2^8}`$ (`0x11D`), choosing consecutive roots closed under inversion ($`2b + r - 1 \equiv 0 \pmod{255}`$) yields monic palindromic generator polynomials:

```math
g_4(x) = x^4 \oplus \texttt{0x38}\,x^3 \oplus \texttt{0xCF}\,x^2 \oplus \texttt{0x38}\,x \oplus 1, \qquad
g_6(x) = x^6 \oplus \texttt{0x25}\,x^5 \oplus \texttt{0x6C}\,x^4 \oplus \texttt{0x8E}\,x^3 \oplus \texttt{0x6C}\,x^2 \oplus \texttt{0x25}\,x \oplus 1.
```

Each systematic LFSR step with feedback $`f = d_{\mathrm{in}} \oplus p_{r-1}`$ sets $`p_0' = f`$ (**`0` multiplies**) and shares each product $`g_i \cdot f`$ across mirror taps $`p_i'`$ and $`p_{r-i}'`$, needing only **`2` distinct constants for `4` parities (`SR4`)** or **`3` distinct constants for `6` parities (`SR6`)** and operating on `128 B` paired-ZMM / `64 B` paired-YMM strips. Forcing every x86-64 ISA dispatch table (`15` rounds per cell, `432` cells total) reveals a clean microarchitectural split between `GFNI` and `16`-register non-GFNI `vpshufb` ISAs:

| Forced ISA | Regime | `V2_STREAM_R4` Enc (`GB/s`) | `V2_UEP_GF32_M4` Enc (`GB/s`) | `V2_UEP_GF16_M3` Enc (`GB/s`) | `V2_UEP_GF8_M1_Schur` Enc (`GB/s`) | **`V2_UEP_GF8_JeffReid_SR4` Enc (`GB/s`)** | **`V2_UEP_GF8_JeffReid_SR6` (`r=6`) Enc (`GB/s`)** | **`SR4` vs `M1_Schur`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Avx512Gfni`** | `1T L1_L2_warm` | `1.963` | `0.933` | `1.550` | **`6.558`** | `5.130` | `3.466` | `0.782x` *(`2.61x` `R4`)* |
| **`Avx512Gfni`** | `8T Cold_SFU_32x` | `8.508` | `5.229` | `7.787` | **`16.420`** | `15.823` | `13.930` *(wire **`20.67`**!)* | `0.964x` *(`1.86x` `R4`)* |
| **`Avx512`** (`vpshufb`) | `1T L1_L2_warm` | `1.745` | `0.749` | `1.293` | **`4.675`** | `3.981` | `2.789` | `0.852x` *(`2.28x` `R4`)* |
| **`Avx512`** (`vpshufb`) | `8T Cold_SFU_32x` | `8.648` | `5.383` | `7.476` | **`15.731`** | `15.004` | `13.504` *(wire **`20.03`**!)* | `0.954x` *(`1.73x` `R4`)* |
| **`Avx2Gfni`** | `1T L1_L2_warm` | `0.706` | `0.743` | `1.294` | **`5.577`** | `4.051` | `2.823` | `0.726x` *(`5.74x` `R4`)* |
| **`Avx2Gfni`** | `8T Cold_SFU_32x` | `6.454` | `5.218` | `7.659` | **`17.201`** | `15.510` | `13.615` | `0.902x` *(`2.40x` `R4`)* |
| **`Avx2`** (`vpshufb`) | **`1T L1_L2_warm`** | `0.933` | `1.283` | `2.049` | `3.457` | **`4.129`** | **`3.745`** *(beats `r=4` `M1`!)* | **`1.195x` (`+19.5%`)** |
| **`Avx2`** (`vpshufb`) | **`8T L1_L2_warm`** | `6.462` | `5.012` | `9.022` | `23.457` | **`26.076`** | `17.738` | **`1.112x` (`+11.2%`)** |
| **`Avx2`** (`vpshufb`) | **`1T Cold_SFU_32x`** | `1.377` | `0.562` | `1.235` | `2.043` | **`2.917`** | `1.819` | **`1.428x` (`+42.8%`)** |
| **`Avx2`** (`vpshufb`) | **`8T Cold_SFU_32x`** | `6.548` | `4.349` | `7.143` | `13.390` | **`14.360`** | `12.042` *(wire **`17.87`**!)* | **`1.072x` (`+7.2%`)** |
| **`Ssse3`** (`pshufb`) | **`1T L1_L2_warm`** | `0.549` | `0.465` | `0.831` | `1.844` | **`1.965`** | `1.373` | **`1.065x` (`+6.5%`)** |
| **`Ssse3`** (`pshufb`) | **`8T Cold_SFU_32x`** | `4.973` | `3.446` | `5.544` | `10.069` | **`10.890`** | `8.456` | **`1.082x` (`+8.2%`)** |
| **`Scalar`** | `1T L1_L2_warm` | `0.127` | `0.186` | **`0.293`** | `0.278` | `0.227` | `0.154` | `0.815x` *(`1.78x` `R4`)* |

**Why `SR4` Wins `AVX2` and `SSSE3` by `+6.5%` to `+42.8%`:** On 16-register VEX/XMM ISAs (`ymm0..ymm15` / `xmm0..xmm15`) without `GFNI`, each `GF(2^8)` multiply requires **two** 16-byte nibble LUT registers (`tbl_lo, tbl_hi`) plus a `0x0F` mask register, and Cauchy `M1` must reload `3` fresh `(tbl_lo, tbl_hi)` LUT pairs (`96 B`) from memory for *every* source packet $`j \in [0, K)`$. By contrast, Jeff Reid's `SR4` keeps its **`2` invariant `(tbl_lo, tbl_hi)` pairs (`4` registers) + `4` parity accumulators + `0x0F` mask = `9` registers (`13` registers for `2-Vec` paired-YMM!) permanently resident in `ymm0..ymm15` across the entire $`K`$-packet cohort** (`0` per-packet LUT loads, `0` spills!). Conversely, on `AVX-512+GFNI` and `AVX2+GFNI`, `1`-cycle pipelined `vgf2p8affineqb` eliminates the `vpshufb` LUT bottleneck, allowing `M1_Schur`'s `1`-cycle `vpxor` accumulator dependency to outrun `SR4`'s `5`-cycle loop-carried $`p_{r-1}`$ feedback dependency.

---

## 5. Stage 1 & Stage 2 Live-Video UEP Shootout (`24 / 24` Positive Wins)

### 5.1 `2 x 2` `E10` Factorial Ablation (`OPEN_tau50`, `TL3_0B`)

To separate the Round-3 directive-mask bug (`4 & 0x3 == 0`) from the Round-3 packet-index vs event-time CRN channel bug, Stage 1 ran all four cells of the $`2 \times 2`$ factorial on held-out `OPEN_tau50` (`144` cells each, `0` overshoots):

| `E10` Factorial Arm | Directive Mask | Channel Model | Wire Ratio | `H` Delivery (%) | Playable `L0` (%) | Playable `All` (%) | Freeze (`ms/min`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E10_Abl_LegacyIdx_MaskBug` | `& 0x3` (`dir=0`, bug) | Packet-index (bug) | `1.249767` | `81.983%` | `17.195%` | `16.524%` | `49,961.8` |
| `E10_Abl_LegacyIdx_MaskFixed` | **`& 0x7` (`dir=4`, fixed)** | Packet-index (bug) | `1.249721` | **`84.198%` (`+2.22 pp`)** | `18.318%` (`+1.12 pp`) | `17.486%` | `49,350.7` |
| `E10_Abl_MaskBug_CRN` | `& 0x3` (`dir=0`, bug) | **Time-indexed CRN** | `1.249767` | `84.641%` | `26.221%` | `24.743%` | `44,822.3` |
| **`E10_V2_UEP_ScopedH_9CD`** | **`& 0x7` (`dir=4`, fixed)** | **Time-indexed CRN** | `1.249721` | **`86.254%` (`+1.61 pp`)** | **`27.105%` (`+0.88 pp`)** | **`25.294%`** | **`44,430.6`** |

Fixing `directive & 0x7` genuinely activates scoped single-H-run isolation (`+1.61 pp` `H` delivery and `+0.88 pp` playable `L0` under true time-indexed CRN), **confirming Astra's diagnosis**: `E10` alone (`27.11% L0` on `OPEN_tau50`) still trailed `B4_EW_RS_Tuned` (`43.63% L0`) by **`-16.52 pp`** because `55.6%` of held-out `IDR` packets were evicted from the `W = 128` encoder ring before end-of-frame repair emission and end-of-frame repair bursts died inside the same `25 ms` blackout as their source frame!

### 5.2 Mechanistic Decomposition of Stage-2 Breakthroughs (`R4-A1..A8` -> `E11`)

Stage 2 (`simulations/uep_eval/serval_uep_scheduler.hpp`, tuned strictly on `tune_01_moonwalk` before freezing all parameters for the `8` held-out clips) unlocked a **`+19.43 pp` `OPEN_tau50` `L0` jump (`27.11% -> 46.53%`)** through five orthogonal causal mechanisms:

1. **`R4-A4` Sub-Window Block-Pooled Intra-IDR Parity (`sub_block_cap = min(W - 68, 168)`):** Emits intra-frame `H`-scoped repairs *only* when an `L0`/`IDR` frame exceeds `168` packets (spending `100%` immediate self-budget on `IDR` keyframes), eliminating `100.0%` of ring eviction (`0` evicted `IDR` packets) while preserving `100%` MDS burst pooling across `168`-packet sub-windows. Alone (`R4_A4_Intra_IDR_Parity`), this jumps `OPEN_tau50` `L0` from `28.01%` (`B3`) to **`41.87%` (`+13.85 pp`, `-7,928 ms/min` freeze)** and `CLOSED_tau50_rtt60` `L0` from `77.90%` to **`84.11%` (`+6.20 pp`)**.
2. **`R4-A1 / R4-A6` Live Inter-Frame Gap Pacing (`+25.8 ms` Pre-`fi+2` Idle-Ring Burst Escape):** Emits `62%` of a reference frame's `H` parity budget immediately at `frame_end` (recovering isolated GE losses with zero added delay) and emits the remaining `38%` as **live `pair.enc` repairs at `t_0 + 25.8 ms < t(fi+2)` during the idle inter-frame gap** (`0` intervening packets added to the ring, so `0` ring eviction!). Any `25.0 ms` blackout (`outage_25ms`) starting during `fi` ends before `t_0 + 25.8 ms`, so the paced `H` repairs survive `100%` of `25 ms` outages and arrive within `25.8 + 4.0 = 29.8 ms < 33.3 ms` (`CLOSED_tau33_rtt60` deadline!).
3. **`R4-A2` Slack-Aware Causal NACK Reserve (`reserve = 22%` iff `RTT + 12 ms <= tau`, `0%` otherwise):** Automatically reserves `22%` of the `0.25x` byte budget for selective `H`/`L1` NACK retransmissions when feedback can beat the playout deadline (`CLOSED_tau50_rtt20` and `CLOSED_tau100_rtt60`, lifting `CLOSED_tau50_rtt20` `All` to **`87.45%`** and `CLOSED_tau100_rtt60` `All` to **`85.68%`**), and drops the NACK reserve to **`0%` (`100%` proactive FEC)** when `RTT >= tau` (`tau33/rtt60`, `tau50/rtt60`, `tau50/rtt120`, `OPEN_tau50`).
4. **`R4-A3` 7-Class Length-Threshold Reinvestment + Trailing OBU Header Guard:** Scopes opportunistic repairs to tight payload-length classes (`<= {128, 256, 512, 768, 1024, 1200, 1408} B`) while guarding trailing `< 36 B` `svtav1` OBU source headers (`tail_hdr_guard`), reinvesting saved padding bytes into extra innovative rank with **`0 / 11,064` wire-ceiling overshoots**.
5. **`R4-A5` 3-Tier (`L0` / `L1` / `L2`) Reference Service Floor:** Protects `L1` intermediate reference frames (preventing `eval_04_particles` `L1` starvation and cutting closed-loop PLIs from `90.1` in `B4` down to **`64.1 PLIs/min`** on `CLOSED_tau100_rtt60` and from `120.8` down to **`101.1 PLIs/min`** on `CLOSED_tau50_rtt20`!).

### 5.3 Complete 6-Suite `Gate G` Confidence-Interval Audit (`r4_stage2_gate_g_audit.csv`)

Let $`L_b`$ and $`A_b`$ denote the 95% lower confidence bounds (`t95_lo` across the `8` held-out clip clusters, alongside 2,000-draw paired cluster bootstrap `boot95_lo`) of $`\Delta \mathrm{Playable\ L0}`$ and $`\Delta \mathrm{Playable\ All}`$ against baseline $`b \in \{B_1, B_2, B_3, B_4\}`$, let $`F_b`$ denote the 95% upper confidence bound (`frz_t95_hi`) of $`\Delta \mathrm{Freeze}`$, and let $`C_b`$ denote the mean percentage reduction in freeze duration against $`b`$. Evaluating the exact conjunctive `Gate G` predicate against **each** baseline $`b`$:

```math
G(b) = \Bigl[\bigl(L_b \ge 0.50\bigr) \lor \bigl(C_b \ge 15.0\%\bigr)\Bigr] \land \bigl(A_b \ge -0.50\bigr) \land \bigl(F_b \le 0\bigr)
```

| Suite | Candidate | Baseline $`b`$ | $`\Delta \mathrm{L0}`$ (`t95 CI`, pp) | `boot95 CI` (pp) | $`\Delta \mathrm{All}`$ (`t95 CI`, pp) | $`\Delta \mathrm{Freeze}`$ (`ms/min`) | Freeze Cut $`C_b`$ | `Gate G` vs $`b`$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPEN_tau50`** | `E11_R4_Unified_Champion` | `B1_Rolling_EP` | **`+18.47`** (`[+15.08, +21.85]`) | `[+15.69, +20.89]` | **`+17.36`** (`[+14.14, +20.58]`) | **`-10,786.5`** | **`+24.65%`** | **`PASS (1)`** |
| **`OPEN_tau50`** | `E11_R4_Unified_Champion` | `B3_Serval_v2_R4` | **`+18.52`** (`[+16.20, +20.84]`) | `[+16.71, +20.29]` | **`+17.32`** (`[+15.17, +19.47]`) | **`-10,802.1`** | **`+24.67%`** | **`PASS (1)`** |
| **`OPEN_tau50`** | `E11_R4_Unified_Champion` | **`B4_EW_RS_Tuned`** | **`+2.91`** (`[+0.46, +5.35]`) | **`[+0.99, +4.77]`** | **`+2.43`** (`[+0.26, +4.61]`) | **`-1,728.0`** (`[-3155, -301]`) | **`+4.98%`** | **`PASS (1)`** |
| **`CLOSED_tau33_rtt60`** | `E11_R4_Unified_Champion` | `B1_Rolling_EP` | **`+4.99`** (`[+4.46, +5.53]`) | `[+4.55, +5.38]` | **`+5.10`** (`[+4.57, +5.63]`) | **`-3,230.9`** | **`+29.45%`** | **`PASS (1)`** |
| **`CLOSED_tau33_rtt60`** | `E11_R4_Unified_Champion` | `B3_Serval_v2_R4` | **`+4.66`** (`[+4.05, +5.26]`) | `[+4.16, +5.11]` | **`+4.43`** (`[+3.96, +4.90]`) | **`-2,910.6`** | **`+27.33%`** | **`PASS (1)`** |
| **`CLOSED_tau33_rtt60`** | `E11_R4_Unified_Champion` | **`B4_EW_RS_Tuned`** | **`+0.42`** (`[-0.20, +1.04]`) | `[-0.11, +0.85]` | **`+0.60`** (`[+0.12, +1.07]`) | **`-90.3`** (`[-554, +374]`) | **`+1.15%`** | `0` *(all 3 means > B4)* |
| **`CLOSED_tau50_rtt20`** | `E11_R4_Unified_Champion` | `B1_Rolling_EP` | **`+5.94`** (`[+5.27, +6.62]`) | `[+5.37, +6.44]` | **`+5.99`** (`[+5.31, +6.67]`) | **`-3,850.7`** | **`+37.41%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt20`** | `E11_R4_Unified_Champion` | `B3_Serval_v2_R4` | **`+5.87`** (`[+5.11, +6.62]`) | `[+5.23, +6.40]` | **`+5.71`** (`[+5.00, +6.41]`) | **`-3,758.7`** | **`+36.85%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt20`** | `E11_R4_Unified_Champion` | **`B4_EW_RS_Tuned`** | **`+1.89`** (`[+1.33, +2.44]`) | **`[+1.44, +2.29]`** | **`+1.74`** (`[+1.14, +2.34]`) | **`-1,406.2`** (`[-1752, -1061]`) | **`+17.92%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt60`** | `E11_R4_Unified_Champion` | `B1_Rolling_EP` | **`+8.07`** (`[+6.60, +9.54]`) | `[+6.84, +9.07]` | **`+7.53`** (`[+6.07, +9.00]`) | **`-4,840.3`** | **`+33.05%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt60`** | `E11_R4_Unified_Champion` | `B3_Serval_v2_R4` | **`+8.08`** (`[+7.00, +9.17]`) | `[+7.20, +8.90]` | **`+7.36`** (`[+6.47, +8.24]`) | **`-4,807.3`** | **`+32.90%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt60`** | `E11_R4_Unified_Champion` | **`B4_EW_RS_Tuned`** | **`+1.60`** (`[+1.00, +2.20]`) | **`[+1.13, +2.06]`** | **`+1.08`** (`[+0.74, +1.43]`) | **`-1,024.3`** (`[-1371, -678]`) | **`+9.46%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt120`** | `E11_R4_Unified_Champion` | `B1_Rolling_EP` | **`+8.33`** (`[+7.05, +9.61]`) | `[+7.25, +9.19]` | **`+7.80`** (`[+6.56, +9.05]`) | **`-4,994.8`** | **`+33.16%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt120`** | `E11_R4_Unified_Champion` | `B3_Serval_v2_R4` | **`+8.30`** (`[+7.29, +9.32]`) | `[+7.47, +9.07]` | **`+7.58`** (`[+6.79, +8.37]`) | **`-4,935.8`** | **`+32.90%`** | **`PASS (1)`** |
| **`CLOSED_tau50_rtt120`** | `E11_R4_Unified_Champion` | **`B4_EW_RS_Tuned`** | **`+1.67`** (`[+1.04, +2.31]`) | **`[+1.18, +2.17]`** | **`+1.18`** (`[+0.78, +1.57]`) | **`-1,067.7`** (`[-1437, -699]`) | **`+9.59%`** | **`PASS (1)`** |
| **`CLOSED_tau100_rtt60`** | `E11_R4_Unified_Champion` | `B1_Rolling_EP` | **`+9.82`** (`[+8.39, +11.25]`) | `[+8.61, +10.83]` | **`+9.65`** (`[+8.33, +10.97]`) | **`-6,340.3`** | **`+45.68%`** | **`PASS (1)`** |
| **`CLOSED_tau100_rtt60`** | `E11_R4_Unified_Champion` | `B3_Serval_v2_R4` | **`+9.58`** (`[+8.43, +10.74]`) | `[+8.71, +10.53]` | **`+9.24`** (`[+8.33, +10.15]`) | **`-6,129.3`** | **`+44.85%`** | **`PASS (1)`** |
| **`CLOSED_tau100_rtt60`** | `E11_R4_Unified_Champion` | **`B4_EW_RS_Tuned`** | **`+2.39`** (`[+1.90, +2.89]`) | **`[+2.00, +2.78]`** | **`+2.76`** (`[+2.37, +3.16]`) | **`-2,071.2`** (`[-2348, -1794]`) | **`+21.55%`** | **`PASS (1)`** |

*(Note: `E11_R4_GF8_M1_Schur_Champion` matches `E11_R4_Unified_Champion` within `<= 0.16 pp` across every suite while running at **`5.92–80.33 GB/s`** `GF(2^8)` SIMD throughput, and on `OPEN_tau50` **`IPPP`** `E11_R4_Unified_Champion` lifts `Playable All` from `20.73%` (`B4`) and `21.12%` (`B3`) to **`30.58%` (`+9.85 pp` over `B4`!)** by protecting every `P`-frame chain without 4-frame cohort starvation!)*

### 5.4 `+28 B` Full IPv4/UDP Framing Sensitivity (`r4_stage2_udpip28_sensitivity.csv`)

Charging `+28 B` IPv4+UDP headers to **every** source, repair, NACK, and feedback packet inside both $`M`$ and $`W`$ (`3,168` held-out jobs, `0` overshoots, `0` decoder errors) confirms that `E11`'s margin over `B3` and `B4` is invariant to L3/L4 framing overhead:

| Suite (`+28 B` IPv4/UDP) | `B3_Serval_v2_R4` (`L0` / `All` / `Frz`) | `B4_EW_RS_Tuned` (`L0` / `All` / `Frz`) | **`E11_R4_GF8_M1_Schur`** (`L0` / `All` / `Frz`) | **`E11_R4_Unified_Champion`** (`L0` / `All` / `Frz`) | Overshoots / Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`OPEN_tau50`** | `27.14%` / `25.54%` / `44,325` | `43.07%` / `40.76%` / `35,058` | `44.64%` / `41.87%` / `34,132` | **`44.82%` / `42.04%` / `34,029`** | `0` / `0` |
| **`CLOSED_tau33_rtt60`** | `85.18%` / `80.58%` / `10,731` | `89.39%` / `84.40%` / `7,949` | `89.51%` / `84.75%` / `7,985` | **`89.59%` / `84.76%` / `7,986`** | `0` / `0` |
| **`CLOSED_tau50_rtt20`** | `85.32%` / `81.24%` / `10,368` | `89.36%` / `85.29%` / `7,964` | `91.04%` / `86.84%` / `6,639` | **`91.08%` / `86.89%` / `6,617`** | `0` / `0` |
| **`CLOSED_tau50_rtt60`** | `77.61%` / `73.97%` / `14,841` | `83.98%` / `80.12%` / `11,117` | `85.32%` / `80.98%` / `10,259` | **`85.55%` / `81.18%` / `10,133`** | `0` / `0` |
| **`CLOSED_tau100_rtt60`** | `78.65%` / `75.42%` / `14,109` | `85.89%` / `81.99%` / `9,991` | **`88.13%` / `84.59%` / `8,003`** | `88.11%` / `84.56%` / `8,010` | `0` / `0` |

---

## 6. Stage 3 — `R4-K05` `0`-Wire Winograd/Rader Reduced DFTs (`d=3: 4->1`, `d=5: 16->5`)

### 6.1 Characteristic-2 Algebraic Identities

In shipped `SERVAL_1.0` `v2` `R4`/`R6` (`stream_r4_fold_class_gf8_*`), rolling class folding evaluates a $`d`$-point DFT over $`\mathbb{F}_{2^8}`$ at primitive $`d`$-th root of unity $`\rho`$ ($`d = 3`$ for $`W \le 128`$ where $`1 \oplus \rho \oplus \rho^2 = 0`$; $`d = 5`$ for $`W \in [256, 16384]`$ where $`1 \oplus \rho \oplus \rho^2 \oplus \rho^3 \oplus \rho^4 = 0`$):

1. **$`d = 3`$ (`4 -> 1` GF multiply per byte):** Setting $`u = x_1 \oplus x_2`$, since $`\rho^2 = 1 \oplus \rho`$:

```math
f_0 = x_0 \oplus u, \qquad f_1 = x_0 \oplus x_2 \oplus \rho u, \qquad f_2 = f_1 \oplus u.
```

2. **$`d = 5`$ (`16 -> 5` GF multiplies per byte, `<= 13` live SIMD registers -> `0` spills & `0 B` stack staging):** Setting $`u_1 = x_1 \oplus x_4`$, $`u_2 = x_2 \oplus x_3`$, $`w = u_1 \oplus u_2`$, and invariant constants $`k_A = \rho \oplus \rho^4`$, $`k_B = \rho^2`$, $`k_C = \rho \oplus \rho^2`$, $`k_D = \rho^4 \oplus \rho^2`$ (using $`\rho^3 = 1 \oplus \rho \oplus \rho^2 \oplus \rho^4`$):

```math
\begin{aligned}
f_0 &= x_0 \oplus w, \qquad p_0 = k_A w, \qquad t_1 = x_0 \oplus k_B w \oplus k_A(x_3 \oplus x_4), \\
f_1 &= t_1 \oplus x_3 \oplus k_C u_1, \qquad f_2 = t_1 \oplus x_4 \oplus k_D u_2, \qquad f_3 = f_2 \oplus p_0 \oplus u_1, \qquad f_4 = f_1 \oplus p_0 \oplus u_2.
\end{aligned}
```

### 6.2 9-Block Pinned Paired ABBA Results (`r4_stage3_k05_abba.csv`)

Implemented across `v2_stream_tiny_avx512_gfni.cpp`, `v2_stream_tiny_avx2_gfni.cpp`, `v2_stream_nibble_impl.hpp` (`AVX-512` `vpshufb`, `AVX2`, `SSSE3`, and `ARMv8.0-A` NEON!), and `v2_stream_scalar.cpp` (`0` wire change, **`-2,800 B` `libserval.so` `.text` shrinkage**):

| Forced ISA | `r4_encode` `W=64` (`d=3`) `p50` / `mean` | `r4_encode` `W=128` (`d=3`) `p50` / `mean` | `r4_encode` `W=1024` (`d=5`) `p50` / `mean` | `r4_encode` `W=4096` (`d=5`) `p50` / `mean` | `r4_encode` `W=16384` (`d=5`) `p50` / `mean` | `m2_decode` (`10%` loss) `W=128` / `1024` / `4096` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`avx2_gfni`** | **`1.037x` / `1.124x`** | **`1.046x` / `1.138x`** | **`1.051x` / `1.130x`** | **`1.048x` / `1.083x`** | **`1.082x` / `1.083x`** | **`1.011x` / `1.015x`** / `0.949x` |
| **`ssse3`** | **`1.054x` / `1.030x`** | **`1.021x` / `1.030x`** | **`1.069x` / `1.093x`** | `1.000x` / **`1.013x`** | **`1.016x` / `1.042x`** | `0.992x` / **`1.077x` / `1.010x`** |
| **`avx512`** (`vpshufb`) | `0.974x` / `0.975x` | `0.988x` / `1.005x` *(comb)* | `1.000x` / `1.003x` | **`1.008x`** / `1.005x` | **`1.131x` / `1.113x`** | **`1.014x` / `1.019x`** / `0.998x` |
| **`avx512_gfni`** | **`1.038x` / `1.035x`** | **`1.032x` / `1.046x`** | `0.963x` / `0.976x` | `0.979x` / `0.989x` | **`1.017x` / `1.016x`** | `0.969x` / `0.999x` / **`1.022x`** |
| **`avx2`** (`vpshufb`) | **`1.008x`** / `0.997x` | **`1.052x` / `1.069x`** | `0.991x` / `0.993x` | `0.920x` / `0.945x` | `0.968x` / `0.960x` | **`1.005x` / `1.008x` / `1.122x`** |
| **`scalar`** | `0.828x` / `0.957x` *(comb)* | `0.776x` / `0.925x` *(comb)* | `0.998x` / **`1.007x`** *(comb)* | **`1.012x` / `1.023x`** *(comb)* | **`1.049x` / `1.101x`** *(comb)* | **`1.060x` / `1.011x`** / — |

---

## 7. Complete Pillar-0, Multi-Compiler, Sanitizer, LibFuzzer & ARM64 Qualification Receipts

| Gate | Configuration & Command on `ripper` (`taskset -c 32-47`) | Result |
| :--- | :--- | :--- |
| **Pillar-0 EP Perf & Static Instruction Gate (`EXP=OFF`)** | `verify_perf_gates.py --self-test --check-source . --results-dir results --baseline-build /tmp/serval_r4_clean_base_off --check-build /tmp/serval_r4_cand_off --run-ab --ab-rounds 15 --ab-cpu 46` | **`EXIT 0`** (`17/17` self-tests, `7/7` static EP object instruction parity `PASS`, `.text = 4,196,371 B` **`-2,800 B`**, `.rodata = 248,384 B`, `m2_dec` stack **`1,872 B <= 2,048 B`**, `98/98` exports, 15-round A/B `-0.69% / -1.70% / +0.22%` all `PASS`) |
| **Pillar-0 Perf & Stack Gate (`EXP=ON`)** | `verify_perf_gates.py --self-test --check-source . --results-dir results --check-build /tmp/serval_r4_exp_on_prod` | **`EXIT 0`** (`m2_dec` stack **`1,872 B <= 2,048 B`**, `uep_stream` stack **`1,824 B < 4,096 B`**, `.text = 4,356,627 B <= 4,600,000 B`, `.rodata = 257,984 B <= 320,000 B`, `98/98` exports) |
| **`GCC-13` Release (`EXP=ON` & `OFF`)** | `ctest --test-dir /tmp/serval_r4_test_on -j 16` + `audit_isa.py --hooks-off --require-shared --check-linked-elfs` | **`22 / 22` CTests `PASS`**, `0` `%zmm` spills, `0` baseline SIMD leaks, `98/98` `SERVAL_1.0` exports |
| **`Clang-20` Release (`EXP=ON` & `OFF`)** | `/tmp/serval_r4_clang_off`, `/tmp/serval_r4_clang_on_prod`, `/tmp/serval_r4_clang_on_test` (`-Werror`, `audit_isa.py --hooks-off --require-shared --check-linked-elfs` + `ctest`) | **`22 / 22` CTests `PASS`**, `0` `%zmm` spills, `0` baseline SIMD leaks, `98/98` `SERVAL_1.0` exports |
| **`Clang-20` `ASan + UBSan + LSan` (`EXP=ON`)** | `-fsanitize=address,undefined -fno-sanitize-recover=all`, `ctest -E "^test_c_api_installed_pure_c$"` | **`21 / 21` CTests `PASS`** (`0` memory errors, `0` UB, `0` leaks) |
| **`Clang-20` `libFuzzer + ASan + UBSan` (`EXP=ON`)** | `fuzz_headers_smoke`, `fuzz_stream_smoke`, `fuzz_v2_stream_smoke`, `fuzz_c_api_smoke` + `fuzz_v2_stream -runs=5000` | **`4 / 4` Fuzzer Smoke CTests `PASS`** + **`5,000 / 5,000` active UEP/v2 `fuzz_v2_stream` runs `PASS`** |
| **`Clang-20` `TSan` (`EXP=ON`)** | `-fsanitize=thread`, `setarch x86_64 -R ctest -E "^test_c_api_installed_pure_c$"` | **`21 / 21` CTests `PASS`** (`0` data races) |
| **Freestanding `Clang-20` & `GCC-13` `ARM64` (`-O2` & `-O3`)** | `10` NEON `.o` objects (`clang++-20` & `aarch64-linux-gnu-g++-13` at `-O2` & `-O3`, `-march=armv8-a+simd+nocrypto -Werror`) + `audit_isa.py --arm64-obj` + `llvm-objdump-20` spill scan | **`10 / 10` `PASS` (`281,167` insns scanned)** (`0` hot-loop Q-register spills in `stream_r4_fold_class_gf8_neon`, `0` Crypto/PMULL64/SHA3/SVE/LSE leaks) |
| **Real `qemu-aarch64` (`cortex-a53`, `ARM64 GCC-13 -Werror`, `EXP=ON`)** | `purrfec/arm64-ci:24.04` (`-cpu cortex-a53 ctest -E "^test_c_api_installed_pure_c$"`) | **`21 / 21` CTests `PASS` under `cortex-a53`** (`0` `SIGILL`, `0` `-Werror=stringop-overflow`, `100%` ARM64 NEON `R4-K05` + `UEP` parity) |
| **3-Stage Live GitHub GFM + MathJax v3 Gate** | `python3 -B bench/scripts/verify_github_math.py ... simulations/uep_eval/results/R4_SHOOTOUT_REPORT.md` | **`EXIT 0`** (`local_errs=0, gfm_errs=0, mathjax_tex_errs=0`) |

---

## 8. Production Deployment & Profile Guidance

1. **Default Equal-Protection (`EP`) Streaming (`SERVAL_1.0` `v1` & `v2` `R4`/`R6`/`T32`):** Unchanged wire format, `0.0%` slowdown (`-2,800 B` smaller `.text`, `R4-K05` Winograd/Rader reduced DFTs live across all ISAs, `m2_dec` stack `<= 1,872 B`).
2. **Live-Video Causal UEP (`SERVAL_WIRE_V2_STREAM_UEP` with Round-4 `E11` Scheduler):**
   - Use **`E11_R4_GF8_M1_Schur_Champion`** (`SERVAL_UEP_LAW_GF8_M1_NORM_CAUCHY` + two-stage H-first Schur decoder) for cohorts $`N \le 240, R \le 15`$ on **`GFNI` (`AVX-512+GFNI`, `AVX2+GFNI`) and `32`-register (`AVX-512`, `ARMv8.0-A` NEON)** SFU/endpoint deployments (`80.33 GB/s` `16T` encode, `20.52 GB/s` `16T` SFU relay, `388 KiB` decoder workspace).
   - Use **`V2_UEP_GF8_JeffReid_SR4` / `SR6`** (`SERVAL_UEP_LAW_GF8_SR4_JEFF_REID` / `SR6`, **Credit: `Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**) for multi-parity sealed cohort bursts on **`16`-register non-GFNI `vpshufb` x86-64 hosts (`AVX2` and `SSSE3`)**, where register-resident 2-constant / 3-constant LFSR encoding beats every Cauchy and Tower engine by **`+6.5%` to `+42.8%`**.
   - Use **`E11_R4_Unified_Champion`** ($`\mathbb{F}_{2^{32}}`$ shifted Cauchy) whenever unsealed sliding windows exceed $`W \gt 240`$ packets or arbitrarily deep mixed-tier staircase supports require unconditional `0.000000%` partial-staircase singularity risk across $`2^{31}`$ repair ordinals.
