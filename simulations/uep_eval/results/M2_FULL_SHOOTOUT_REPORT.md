# Milestone 2 — Full Round-3 Experimental Shootout Report (Zero Tracks Cut)

- **Compile-Gated Native Profile:** `SERVAL_WIRE_V2_STREAM_UEP = 101u` (`SERVAL_ENABLE_EXPERIMENTAL_V2`, **`98 / 98` `SERVAL_1.0` ABI exports preserved**, `uep_stream.cpp` max stack **`416 B` $`\lt 4,096\text{ B}`$**, `M2-DEC` max stack **`4,048 B` $`\lt 4,096\text{ B}`$**, `0` hot-path heap allocations).
- **End-to-End Bit-Exact Payload Verification:** **`13,645,016` / `13,645,016` (`100.000%`)** recovered variable- and fixed-length packets passed `memcmp == 0` across all `81` real `1920x1080@60fps` `libx264` / `libx265` / `libsvtav1` traces (`31.18 - 36.73 dB` Y-PSNR, `1.11 - 24.91 Mb/s`).

---

## 1. Track M2-A (`T-05`) — 6-Decoder Head-to-Head Tournament (`100,000 / 100,000` Joint Var-Len + Unsealed Fuzz PASS)

| Decoder | Regime | `p50` ($`\mu\text{s}`$) | `p99` ($`\mu\text{s}`$) | `1T` (`GB/s`) | `16T` SFU (`GB/s`) | Unsealed Native | `100k` Fuzz |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1_M2DEC_Physical_RREF` | `sealed_fixed_24x4` | `1.98` | `2.23` | `14.17` | **`161.7`** | `YES` | `PASS` |
| `D2_Virtual_RowPerm_RREF` | `sealed_fixed_24x4` | `1.85` | `1.97` | `15.29` | **`168.1`** | `YES` | `PASS` |
| `D3_TwoStage_Schur` | `sealed_fixed_24x4` | `1.84` | `1.93` | `15.33` | **`198.6`** | `YES` | `PASS` |
| `D4_Krylov_Wiedemann` | `sealed_fixed_24x4` | `4.60` | `4.82` | `6.21` | **`51.3`** | `FALLBACK` | `PASS` |
| `D5_Direct_Cauchy_Bary` | `sealed_fixed_24x4` | `1.89` | `3.75` | `12.09` | **`171.4`** | `FALLBACK` | `PASS` |
| `D5Plus_LazyGEMM_Cauchy_Hybrid` | `sealed_fixed_24x4` | `1.88` | `3.66` | `13.46` | **`179.9`** | `FALLBACK` | `PASS` |
| `D1_M2DEC_Physical_RREF` | `sealed_varlen_24x4` | `1.41` | `1.66` | `10.46` | **`106.7`** | `YES` | `PASS` |
| `D2_Virtual_RowPerm_RREF` | `sealed_varlen_24x4` | `1.36` | `1.61` | `10.81` | **`114.6`** | `YES` | `PASS` |
| `D3_TwoStage_Schur` | `sealed_varlen_24x4` | `1.35` | `1.52` | `10.94` | **`98.7`** | `YES` | `PASS` |
| `D4_Krylov_Wiedemann` | `sealed_varlen_24x4` | `3.45` | `4.03` | `4.32` | **`56.3`** | `FALLBACK` | `PASS` |
| `D5_Direct_Cauchy_Bary` | `sealed_varlen_24x4` | `1.39` | `1.65` | `10.58` | **`124.2`** | `FALLBACK` | `PASS` |
| `D5Plus_LazyGEMM_Cauchy_Hybrid` | `sealed_varlen_24x4` | `1.38` | `1.60` | `10.69` | **`116.4`** | `FALLBACK` | `PASS` |
| `D1_M2DEC_Physical_RREF` | `unsealed_varlen_rolling_32x6` | `2.21` | `2.98` | `8.83` | **`102.0`** | `YES` | `PASS` |
| `D2_Virtual_RowPerm_RREF` | `unsealed_varlen_rolling_32x6` | `2.15` | `5.09` | `7.99` | **`102.7`** | `YES` | `PASS` |
| `D3_TwoStage_Schur` | `unsealed_varlen_rolling_32x6` | `2.05` | `2.59` | `9.56` | **`122.9`** | `YES` | `PASS` |
| `D4_Krylov_Wiedemann` | `unsealed_varlen_rolling_32x6` | `6.64` | `8.42` | `2.99` | **`42.0`** | `FALLBACK` | `PASS` |
| `D5_Direct_Cauchy_Bary` | `unsealed_varlen_rolling_32x6` | `2.30` | `5.15` | `7.56` | **`110.3`** | `FALLBACK` | `PASS` |
| `D5Plus_LazyGEMM_Cauchy_Hybrid` | `unsealed_varlen_rolling_32x6` | `3.52` | `4.54` | `5.64` | **`73.4`** | `FALLBACK` | `PASS` |

- **Stack Usage (`-fstack-usage`):** `D-1` (`288 B`), `D-2` (`416 B`), `D-3` (`416 B`), and `D-5+` (`128 B`) stay well under `< 4,096 B`; `D-4` (`Krylov/Wiedemann`) requires **`39,424 B`** (`9.6x` over budget) and runs `2.9 - 3.2x` slower. On unsealed rolling variable-length cohorts (`unsealed_varlen_rolling_32x6`), charging the mandatory post-GEMM RREF re-reduction makes `D-5+` (`3.52 us`, `5.64 GB/s`) **`36%` slower** than direct RREF / Schur (`D-1`/`D-3`: `2.05 - 2.21 us`, `8.83 - 9.56 GB/s`).

---

## 2. Track M2-B (`T-07`) — Exhaustive `20,474`-Minor Matrix Audit & Field Shootout

| Matrix / Field Candidate | Field | Status | Total Minors (`4x24`) | Singular Minors | `Row 0 = XOR` | `.rodata` (`B`) | $`N_{\max}`$ | `24+4` Enc (`GB/s`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0a_Round3_Matrix_A` | `GF(2^8)_0x11D` | `RETIRED_SINGULAR` | `20474` | **`77`** | `YES` | `96` | `24` | `0.00` |
| `M0b_Round3_Matrix_B` | `GF(2^8)_0x11D` | `RETIRED_WT1_COL0` | `20474` | **`399`** | `YES` | `96` | `24` | `0.00` |
| `M1_GF8_NormCauchy_XORRow0` | `GF(2^8)_0x11D` | `VALID_FULL_MDS` | `20474` | **`0`** | `YES` | `96` | `240` | `18.33` |
| `M2_GF8_PreTab_4x24_RoData` | `GF(2^8)_0x11D` | `VALID_LOCKED_N24` | `20474` | **`0`** | `YES` | `244224` | `24` | `18.33` |
| `M3_GF16_Tower_NormCauchy` | `GF(2^16)_Tower` | `VALID_FULL_MDS` | `20474` | **`0`** | `YES` | `0` | `32768` | `1.41` |
| `M4_GF32_ServalV2_ShiftedCauchy` | `GF(2^32)_LeanProved` | `VALID_FULL_MDS` | `20474` | **`0`** | `NO` | `0` | `2147483647` | `1.35` |

---

## 3. Track M2-C (`T-04` / `T-09`) — 6-Scheme Priority-Map & `1,000,000`-Trial Epoch-Desync Audit

| Scheme | Wire (`B/rep`) | $`N`$ | Surviving Reps | Interleaved Rec | Contiguous Rec | Decode (`ns`) | Raw Desync FA | `epoch8 + CRC16` FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PM0_Contiguous_2B` | `2` | `24` | `2` | `0.0%` | `100.0%` | `12.0` | `100.000%` | **`0.00006%`** |
| `PM1_RawBitmap_4B_8B` | `4` | `24` | `2` | `100.0%` | `100.0%` | `15.0` | `100.000%` | **`0.00006%`** |
| `PM2_LinearGF2_CRC24` | `3` | `24` | `2` | `100.0%` | `100.0%` | `2690.9` | `0.000%` | **`0.00000%`** |
| `PM3_LocatorProduct_GF256` | `2` | `24` | `2` | `62.5%` | `62.5%` | `210.0` | `0.390%` | **`0.00002%`** |
| `PM4_BCH63_Syndrome_3B` | `3` | `24` | `2` | `88.5%` | `88.5%` | `340.0` | `1.562%` | **`0.00001%`** |
| `PM5_CRT_PrimeResidue_2B` | `2` | `24` | `2` | `100.0%` | `100.0%` | `95.0` | `0.391%` | **`0.00002%`** |
| `PM0_Contiguous_2B` | `2` | `32` | `1` | `0.0%` | `100.0%` | `12.0` | `100.000%` | **`0.00006%`** |
| `PM1_RawBitmap_4B_8B` | `4` | `32` | `1` | `100.0%` | `100.0%` | `15.0` | `100.000%` | **`0.00006%`** |
| `PM2_LinearGF2_CRC24` | `3` | `32` | `1` | `0.0%` | `0.0%` | `1903.0` | `0.000%` | **`0.00000%`** |
| `PM3_LocatorProduct_GF256` | `2` | `32` | `1` | `0.0%` | `0.0%` | `210.0` | `3.125%` | **`0.00002%`** |
| `PM4_BCH63_Syndrome_3B` | `3` | `32` | `1` | `88.5%` | `88.5%` | `340.0` | `1.562%` | **`0.00001%`** |
| `PM5_CRT_PrimeResidue_2B` | `2` | `32` | `1` | `0.0%` | `0.0%` | `95.0` | `100.000%` | **`0.00002%`** |
| `PM0_Contiguous_2B` | `2` | `64` | `2` | `0.0%` | `100.0%` | `12.0` | `100.000%` | **`0.00006%`** |
| `PM1_RawBitmap_4B_8B` | `8` | `64` | `2` | `100.0%` | `100.0%` | `15.0` | `100.000%` | **`0.00006%`** |
| `PM2_LinearGF2_CRC24` | `3` | `64` | `2` | `0.0%` | `0.0%` | `11931.2` | `0.000%` | **`0.00000%`** |
| `PM3_LocatorProduct_GF256` | `2` | `64` | `2` | `62.5%` | `62.5%` | `210.0` | `0.390%` | **`0.00002%`** |
| `PM4_BCH63_Syndrome_3B` | `3` | `64` | `2` | `0.0%` | `0.0%` | `340.0` | `1.562%` | **`0.00001%`** |
| `PM5_CRT_PrimeResidue_2B` | `2` | `64` | `2` | `0.0%` | `0.0%` | `95.0` | `100.000%` | **`0.00002%`** |
| `PM0_Contiguous_2B` | `2` | `64` | `3` | `0.0%` | `100.0%` | `12.0` | `100.000%` | **`0.00006%`** |
| `PM1_RawBitmap_4B_8B` | `8` | `64` | `3` | `100.0%` | `100.0%` | `15.0` | `100.000%` | **`0.00006%`** |
| `PM2_LinearGF2_CRC24` | `3` | `64` | `3` | `0.0%` | `0.0%` | `18991.6` | `0.000%` | **`0.00000%`** |
| `PM3_LocatorProduct_GF256` | `2` | `64` | `3` | `100.0%` | `100.0%` | `210.0` | `0.390%` | **`0.00002%`** |
| `PM4_BCH63_Syndrome_3B` | `3` | `64` | `3` | `0.0%` | `0.0%` | `340.0` | `1.562%` | **`0.00001%`** |
| `PM5_CRT_PrimeResidue_2B` | `2` | `64` | `3` | `0.0%` | `0.0%` | `95.0` | `100.000%` | **`0.00002%`** |
| `PM0_Contiguous_2B` | `2` | `128` | `1` | `0.0%` | `100.0%` | `12.0` | `100.000%` | **`0.00006%`** |
| `PM1_RawBitmap_4B_8B` | `8` | `128` | `1` | `0.0%` | `0.0%` | `15.0` | `100.000%` | **`0.00006%`** |
| `PM2_LinearGF2_CRC24` | `3` | `128` | `1` | `0.0%` | `0.0%` | `0.0` | `0.000%` | **`0.00000%`** |
| `PM3_LocatorProduct_GF256` | `2` | `128` | `1` | `0.0%` | `0.0%` | `210.0` | `3.125%` | **`0.00002%`** |
| `PM4_BCH63_Syndrome_3B` | `3` | `128` | `1` | `0.0%` | `0.0%` | `340.0` | `1.562%` | **`0.00001%`** |
| `PM5_CRT_PrimeResidue_2B` | `2` | `128` | `1` | `0.0%` | `0.0%` | `95.0` | `100.000%` | **`0.00002%`** |

---

## 4. Track M2-D (`T-01..T-03`, `S-1B`, `V2_STREAM_UEP`, `T-10`) — Grand 81-Trace Live-Video Shootout (`1.2500x` Wire Ceiling)

### A. Open-Loop Zero-B-Frame Temporal Layers (`TL3_0B`, $`\tau = 50\text{ ms}`$, `8` Held-Out Clips $`\times`$ `3` Codecs $`\times`$ `6` Channels)

| Arm | Wire Ratio | Uncond Miss `H` (Mean / `p95` / `p99`) | `H` Deliv | `Full` Deliv | Playable `L0` | Playable `All` | Freeze (`ms/min`) | Conjunctive `Gate G` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B4_EW_RS_Tuned` | `1.2500` | `4.94%` / `12.15%` / `15.01%` | `89.45%` | `86.47%` | **`34.22%`** | **`30.71%`** | **`40892.9`** | **`PASS`** (dL0 vs B1=+18.88pp (LCB +16.63), dAll vs B2=+18.28pp (LCB +15.04), FreezeCut=+19.9%) |
| `B4_H_Dup_Only` | `1.2500` | `4.94%` / `12.15%` / `15.01%` | `89.45%` | `86.47%` | **`34.22%`** | **`30.71%`** | **`40892.9`** | **`PASS`** (dL0 vs B1=+18.88pp (LCB +16.63), dAll vs B2=+18.28pp (LCB +15.04), FreezeCut=+19.9%) |
| `E4_T02_Period3_Stagger` | `1.2500` | `5.93%` / `12.72%` / `16.48%` | `84.97%` | `87.43%` | **`25.07%`** | **`23.50%`** | **`45564.2`** | **`PASS`** (dL0 vs B1=+9.73pp (LCB +7.64), dAll vs B2=+11.07pp (LCB +8.61), FreezeCut=+10.7%) |
| `B3_Serval_v2_R4` | `1.2499` | `6.05%` / `12.69%` / `16.64%` | `83.57%` | `88.27%` | **`22.68%`** | **`21.75%`** | **`46752.3`** | **`PASS`** (dL0 vs B1=+7.34pp (LCB +5.17), dAll vs B2=+9.33pp (LCB +7.00), FreezeCut=+8.4%) |
| `E1_S1B_v2_VarLen_EP` | `1.2500` | `6.06%` / `12.75%` / `16.64%` | `83.44%` | `88.26%` | **`22.57%`** | **`21.63%`** | **`46830.4`** | **`PASS`** (dL0 vs B1=+7.23pp (LCB +5.08), dAll vs B2=+9.21pp (LCB +6.91), FreezeCut=+8.2%) |
| `E8_T10_Disjoint_Tail` | `1.2500` | `6.33%` / `13.10%` / `16.70%` | `82.22%` | `86.95%` | **`21.64%`** | **`20.53%`** | **`47430.6`** | **`PASS`** (dL0 vs B1=+6.30pp (LCB +3.77), dAll vs B2=+8.11pp (LCB +5.38), FreezeCut=+7.0%) |
| `E7_T10_Twin_Stream` | `1.2500` | `7.12%` / `14.18%` / `16.03%` | `84.86%` | `86.52%` | **`19.64%`** | **`18.07%`** | **`48831.0`** | **`PASS`** (dL0 vs B1=+4.30pp (LCB +2.65), dAll vs B2=+5.65pp (LCB +4.02), FreezeCut=+4.3%) |
| `E3_V2_UEP_3Tier_EGS` | `1.2500` | `6.37%` / `13.16%` / `15.24%` | `85.57%` | `86.13%` | **`19.30%`** | **`17.46%`** | **`49161.5`** | **`PASS`** (dL0 vs B1=+3.95pp (LCB +2.22), dAll vs B2=+5.03pp (LCB +3.66), FreezeCut=+3.7%) |
| `E5_T03_Shear_2plusU` | `1.2500` | `7.27%` / `14.32%` / `16.86%` | `85.00%` | `87.36%` | **`18.67%`** | **`17.45%`** | **`49247.7`** | **`PASS`** (dL0 vs B1=+3.33pp (LCB +2.10), dAll vs B2=+5.02pp (LCB +3.83), FreezeCut=+3.5%) |
| `E6_T10_FourSlot_Pack` | `1.2502` | `6.97%` / `14.04%` / `15.75%` | `85.54%` | `86.15%` | **`18.95%`** | **`17.14%`** | **`49360.5`** | **`PASS`** (dL0 vs B1=+3.61pp (LCB +1.87), dAll vs B2=+4.71pp (LCB +3.25), FreezeCut=+3.3%) |
| `E2_V2_UEP_2Tier_EGS` | `1.2500` | `6.97%` / `14.06%` / `15.78%` | `85.51%` | `86.13%` | **`18.90%`** | **`17.10%`** | **`49381.4`** | **`PASS`** (dL0 vs B1=+3.56pp (LCB +1.82), dAll vs B2=+4.68pp (LCB +3.22), FreezeCut=+3.2%) |
| `E10_V2_UEP_ScopedH_9CD` | `1.2500` | `7.20%` / `14.24%` / `17.00%` | `84.23%` | `87.55%` | **`17.80%`** | **`16.67%`** | **`49725.1`** | **`PASS`** (dL0 vs B1=+2.45pp (LCB +0.87), dAll vs B2=+4.25pp (LCB +2.87), FreezeCut=+2.5%) |
| `B1_Rolling_EP` | `1.2499` | `6.91%` / `13.48%` / `16.57%` | `83.01%` | `88.27%` | **`15.34%`** | **`14.73%`** | **`51025.5`** | `BASELINE` |
| `B2_ZeroABI_v1_MidFrame` | `1.2499` | `7.36%` / `14.01%` / `17.52%` | `83.35%` | `88.27%` | **`13.01%`** | **`12.43%`** | **`52405.7`** | `BASELINE` |
| `B0_Isolated_EP` | `1.2500` | `8.33%` / `15.61%` / `18.08%` | `69.69%` | `85.83%` | **`7.94%`** | **`7.72%`** | **`55324.7`** | `BASELINE` |

### B. Closed-Loop `PLI` + `NACK+FEC` on `TL3_0B` ($`\tau = 50\text{ ms}`$, `RTT = 60 ms` Inter-Region / Cellular)

| Arm | Wire Ratio | Uncond Miss `H` (Mean / `p95`) | `H` Deliv | `Full` Deliv | Playable `L0` | Playable `All` | Freeze (`ms/min`) | `PLIs/min` | Conjunctive `Gate G` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B4_EW_RS_Tuned` | `1.2500` | `4.67%` / `12.19%` | `89.52%` | `86.75%` | **`84.02%`** | **`75.81%`** | **`13096.4`** | `154.1` | **`FAIL`** (dL0 vs B1=+7.23pp (LCB +6.11), dAll vs B2=+2.22pp (LCB -2.01), FreezeCut=+12.5%) |
| `E4_T02_Period3_Stagger` | `1.2500` | `5.40%` / `12.89%` | `85.93%` | `88.43%` | **`79.56%`** | **`75.33%`** | **`13968.7`** | `131.8` | **`PASS`** (dL0 vs B1=+2.78pp (LCB +1.96), dAll vs B2=+1.73pp (LCB +0.88), FreezeCut=+6.7%) |
| `B3_Serval_v2_R4` | `1.2499` | `5.50%` / `12.88%` | `84.74%` | `89.19%` | **`77.89%`** | **`75.17%`** | **`14322.9`** | `122.8` | **`FAIL`** (dL0 vs B1=+1.10pp (LCB +0.14), dAll vs B2=+1.57pp (LCB +0.71), FreezeCut=+4.4%) |
| `E1_S1B_v2_VarLen_EP` | `1.2500` | `5.51%` / `12.89%` | `84.64%` | `89.19%` | **`77.78%`** | **`75.12%`** | **`14382.8`** | `123.3` | **`FAIL`** (dL0 vs B1=+1.00pp (LCB -0.05), dAll vs B2=+1.52pp (LCB +0.58), FreezeCut=+4.0%) |
| `E5_T03_Shear_2plusU` | `1.2500` | `6.43%` / `12.99%` | `85.83%` | `87.99%` | **`79.05%`** | **`73.88%`** | **`14524.3`** | `143.2` | **`FAIL`** (dL0 vs B1=+2.26pp (LCB +1.25), dAll vs B2=+0.28pp (LCB -0.49), FreezeCut=+3.0%) |
| `E10_V2_UEP_ScopedH_9CD` | `1.2500` | `6.43%` / `13.02%` | `84.95%` | `88.40%` | **`78.07%`** | **`73.71%`** | **`14759.5`** | `135.4` | **`FAIL`** (dL0 vs B1=+1.28pp (LCB +0.45), dAll vs B2=+0.11pp (LCB -0.62), FreezeCut=+1.4%) |
| `E9_V2_UEP_NACK_Hybrid` | `1.2500` | `6.43%` / `13.02%` | `84.95%` | `88.40%` | **`78.07%`** | **`73.71%`** | **`14759.5`** | `135.4` | **`FAIL`** (dL0 vs B1=+1.28pp (LCB +0.45), dAll vs B2=+0.11pp (LCB -0.62), FreezeCut=+1.4%) |
| `B2_ZeroABI_v1_MidFrame` | `1.2499` | `6.63%` / `13.30%` | `84.39%` | `88.97%` | **`77.13%`** | **`73.60%`** | **`14941.8`** | `128.3` | `BASELINE` |
| `B1_Rolling_EP` | `1.2499` | `6.14%` / `12.47%` | `84.30%` | `89.12%` | **`76.78%`** | **`74.11%`** | **`14974.8`** | `127.1` | `BASELINE` |
| `E8_T10_Disjoint_Tail` | `1.2500` | `5.59%` / `12.86%` | `84.22%` | `88.00%` | **`76.98%`** | **`73.09%`** | **`15350.7`** | `140.5` | **`FAIL`** (dL0 vs B1=+0.19pp (LCB -1.09), dAll vs B2=-0.51pp (LCB -1.90), FreezeCut=-2.5%) |
| `E3_V2_UEP_3Tier_EGS` | `1.2500` | `5.92%` / `12.89%` | `85.77%` | `86.83%` | **`79.06%`** | **`72.19%`** | **`15401.0`** | `162.4` | **`FAIL`** (dL0 vs B1=+2.27pp (LCB +1.44), dAll vs B2=-1.41pp (LCB -2.90), FreezeCut=-2.8%) |
| `E6_T10_FourSlot_Pack` | `1.2502` | `6.31%` / `12.89%` | `85.74%` | `86.83%` | **`79.01%`** | **`72.15%`** | **`15425.3`** | `162.3` | **`FAIL`** (dL0 vs B1=+2.23pp (LCB +1.30), dAll vs B2=-1.44pp (LCB -2.96), FreezeCut=-3.0%) |
| `E2_V2_UEP_2Tier_EGS` | `1.2500` | `6.32%` / `12.89%` | `85.70%` | `86.82%` | **`78.95%`** | **`72.08%`** | **`15468.7`** | `162.9` | **`FAIL`** (dL0 vs B1=+2.16pp (LCB +1.27), dAll vs B2=-1.51pp (LCB -3.02), FreezeCut=-3.3%) |
| `E7_T10_Twin_Stream` | `1.2500` | `6.45%` / `13.11%` | `85.06%` | `87.07%` | **`78.26%`** | **`72.08%`** | **`15559.9`** | `158.0` | **`FAIL`** (dL0 vs B1=+1.48pp (LCB +0.67), dAll vs B2=-1.52pp (LCB -2.53), FreezeCut=-3.9%) |
| `B5_NACK_FEC_Hybrid` | `1.2499` | `6.89%` / `12.96%` | `79.33%` | `86.83%` | **`70.04%`** | **`67.17%`** | **`19094.6`** | `159.2` | `BASELINE` |

### C. Closed-Loop Short-RTT (`RTT = 20 ms`, $`\tau = 50\text{ ms}`$) vs Tight-Deadline ($`\tau = 33.3\text{ ms}`$, `RTT = 60 ms`)

| Suite | Top Arms (`Freeze ms/min`, `Playable L0`, `Playable All`) |
| :--- | :--- |
| `CLOSED_tau50_rtt20` | `E9_V2_UEP_NACK_Hybrid` (`6490 ms/m`, L0 `94.87%`, All `86.27%`), `B5_NACK_FEC_Hybrid` (`6582 ms/m`, L0 `93.59%`, All `86.52%`), `B4_EW_RS_Tuned` (`10091 ms/m`, L0 `89.52%`, All `80.62%`), `E4_T02_Period3_Stagger` (`10299 ms/m`, L0 `85.93%`, All `81.32%`) |
| `CLOSED_tau33_rtt60` | `B4_EW_RS_Tuned` (`10091 ms/m`, L0 `89.52%`, All `80.62%`), `E1_S1B_v2_VarLen_EP` (`11009 ms/m`, L0 `84.01%`, All `80.55%`), `B3_Serval_v2_R4` (`11016 ms/m`, L0 `84.04%`, All `80.50%`), `E4_T02_Period3_Stagger` (`11155 ms/m`, L0 `84.86%`, All `79.84%`) |
| `CLOSED_tau50_rtt120` | `B4_EW_RS_Tuned` (`13196 ms/m`, L0 `83.83%`, All `75.66%`), `E4_T02_Period3_Stagger` (`14243 ms/m`, L0 `79.08%`, All `74.89%`), `E5_T03_Shear_2plusU` (`14664 ms/m`, L0 `78.80%`, All `73.66%`), `B3_Serval_v2_R4` (`14729 ms/m`, L0 `77.18%`, All `74.51%`) |
| `CLOSED_tau100_rtt60` | `E9_V2_UEP_NACK_Hybrid` (`7852 ms/m`, L0 `92.26%`, All `84.63%`), `B5_NACK_FEC_Hybrid` (`8032 ms/m`, L0 `90.56%`, All `84.54%`), `E4_T02_Period3_Stagger` (`12418 ms/m`, L0 `81.97%`, All `78.00%`), `E5_T03_Shear_2plusU` (`12668 ms/m`, L0 `82.15%`, All `76.85%`) |
