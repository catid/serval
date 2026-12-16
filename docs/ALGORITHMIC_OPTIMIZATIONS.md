# `serval` (`cheetah-rateless`) Algorithmic Subproblem Optimization Roadmap

**Authors:** `alg-optimizer` in collaboration with **Carbon** (`carbon-reviewer-2`, `#164`) and **Astra-6.2** (`astra-reviewer-3`, `gpt-6.2-astra` xhigh, `#165`)  
**Scope:** Strictly read-only algebraic, algorithmic, and microarchitectural audit of `src/` and `include/` (zero library edits; all algebraic identities independently verified via Python oracles against the exact 32-dim `tower.hpp` Artin–Schreier Cantor tower up to `omega32(0xFFFFFFFF) = 0x93939393`).  
**Baseline Anchor:** Pre-optimization `results/baseline_pre_opt/serval_mode1_scaling.csv`, `bench/experiments/RESULTS.md`, and on-disk kernel state after `#162` (`kernels_avx2_gfni.cpp`), `#163` (`kernels_avx2.cpp`), and in-flight `kernels_avx512_gfni.cpp`.

> [!NOTE]
> **Historical Design Record:** This document is the pre-optimization subproblem roadmap (`#162`–`#165`), originally evaluated against the historical AES `0x11B` base polynomial (`omega32(0xFFFFFFFF) = 0x93939393`); the production tower subsequently migrated to primitive Reed–Solomon `0x11D` (`omega32(0xFFFFFFFF) = 0xECECECEC`, retaining all subfield-collapse and coset-compression identities verbatim). The Mode 1 baseline figures cited below are archived under [`../results/baseline_pre_opt/serval_mode1_scaling.csv`](../results/baseline_pre_opt/serval_mode1_scaling.csv) (`AVX2+GFNI`), and the Mode 2 baseline figures came from historical `bench/experiments/RESULTS.md`. Ranks #1–#6 shipped across Waves A–D, while Rank #7 shipped in simplified form as a disposable mutable RREF capped at `512` columns with pre-commit verification (`src/internal/stream/stream_decoder.cpp`, rather than the zero-mutation read-only proportionality scheme proposed below). Subsequent Next-Wave `v1` algorithmic upgrades — blocked `+0 B` in-place Taylor/Lucas-Zeta basis conversion (`EXP-7`), on-grid squared-adjoint interpolation weights (`R2-1A` Mechanism 2A) and subspace-fiber quotient interpolation (`R2-1A` Mechanism 2B) for Mode 1, plus hot/cold demand-paged persistent working-set partitioning, bounded hot transient scratch, cache-bounded exiting-leaf RAW reversion, and multi-step modular coset-stride EMA learning (`NW-1` / `R2-2A-Dec`) for Mode 2 — are documented in the [`../math_details.md`](../math_details.md) chapter suite (`docs/math/01..10`, 5-minute overview in [`../math.md`](../math.md)) and mapped line-by-line in [`../code_math.md`](../code_math.md). Current locked measurements live in [`../BENCHMARKS.md`](../BENCHMARKS.md) and [`../results/serval_mode1_scaling.csv`](../results/serval_mode1_scaling.csv), and earlier wave derivations live in [`FUNDAMENTAL_ALGORITHMS.md`](FUNDAMENTAL_ALGORITHMS.md).

---

## Executive Summary & Unified ROI Ranking

Three independent mathematical audits (`alg-optimizer`, Carbon `#164`, Astra-6.2 `#165`) converged on a single overarching conclusion: **the library's largest remaining end-to-end speedups (`10×`–`65×`) are pure algorithmic subproblem fixes — NOT low-level SIMD micro-tuning.** Specifically:

1. **At `S = 1408 B`, `K = 50,000..262,144`, `50%` loss:** `67%`–`95.7%` of single-thread Mode 1 decode wall time (`580 ms` of `606 ms` at `K = 65,536`; `3.19 s` of `4.23 s` at `K = 262,144`) is spent in scalar `GF(2^32)` `SubproductTree` locator construction and multipoint evaluation — which collapses **58×–230×** via shifted `GF(2^16)` FWHT + `GF(2^16)` IFFT + subfield-collapsed hoisted-twiddle `GF(2^32)` FFT.
2. **At `99%` loss (`K = 4,096..65,536`):** `fountain_decoder.cpp:3036` sets `tau_dense = max(4, log_t/2) = 7..8`, misclassifying all ~100 sparse blocks (`~1%` occupancy) as dense and running 100 full-width Tier-3 IFFTs (`> 60 s` single-thread at `S = 64 KiB`, forcing `skipped_slow`). Replacing `tau_dense` with a mask-geometry cost selector + `SparsePayloadTree` `max_leaf = 8` + pure-sparse `r_tree` reuse cuts payload work **`2.2×`–`10×`**, eliminates **`27.7 GB`** of XOR traffic at `K = 65,536`, and delivers **`6×`–`65×`** wall-clock speedups on `99%` loss.
3. **In Mode 2 Stage 3b (`solve_dense_cauchy_block`, `E = 64..1024`):** Two-sided `V_4`-coset compression collapses the `O(E^2)` Cauchy apply **`16×`** in payload MACs and **`256×`** in scalar inversions (**`3.5×`–`15.1×`** speedup at `E = 64..1024`) using **100% existing `matmul_gf{16,32}` and `fft/ifft` kernels**, while full-coset `s_4`-compression cuts `CauchyBurstWeights` **`>100×`**.
4. **In Mode 2 `StreamEncoder` / `StreamDecoder` (`W = 4096..16384`):** Replacing `fft_subcoset` with a **single-read weighted `Flat256` fold** + outer L1d column-slab tiling cuts upper-fold row traffic **`2.65×`** (`720 -> 272` row transfers/chunk, `-38.5 MiB`/rebuild at `W = 16,384`) with **zero wire changes**.
5. **In Mode 1 `emit_repair_set` & Pure-B Column-Slab + `post_scale` Fusion:** `emit_repair_set` cuts `K = 4,096, 99%` packed rows **`95.2×`** (`-538 MB`) and transform work **`1.80×`** for selective-retransmission / NACK workloads; compact pure-B column-slab + `post_scale` fusion fixes Zen 5 L2-DTLB thrashing at `S = 64 KiB` (`1.8×`–`2.6×` on large-packet Regime B).

### Master Ranked Roadmap (`Projected Speedup × Safety / Cleanliness`)

| Rank | Optimization | Owning Files & Role | Target Workload | Projected Speedup | Est. LOC & Risk | Wire Compat |
|---:|---|---|---|---|---|---|
| **#1** | **Tier-3 Shifted-`GF16` FWHT + Subfield-Collapsed `GF32` FFT Locators (1A + 1B `C=2,4` + 1C `27->13` FWHT + 3-log `gf32_mul_log`)** | `locators.cpp`, `poly_trees.cpp`, `tower.hpp` (`arch-tower` / `mode1-decoder`) | Mode 1 `K = 50K..262K`, `5%`–`50%`, `S = 1408 B` | **58×–230×** locators (**17×–24×** end-to-end `65K/1408B` decode: `606 ms -> ~25 ms` 1T) | ~180 LOC, **Very Safe** (bit-exact oracle, cost-gated) | **100% identical** |
| **#2** | **Mode 1 Mask-Geometry `tau_dense` Cost Selector + `SparsePayloadTree` `max_leaf = 8` & Pure-Sparse `r_tree` Reuse** | `fountain_decoder.cpp`, `poly_trees.{hpp,cpp}` (`mode1-decoder`) | Mode 1 `K = 4K..65K`, `99%` loss (unblocks `64 KiB` `skipped_slow`) | **2.2×–10×** ops + `-27.7 GB` XOR (**6×–65×** wall clock on `50K/64K` `99%`) | ~110 LOC, **Very Safe** (preserves `dense_block_min_packets` override) | **100% identical** |
| **#3** | **Mode 2 Stage 3b Two-Sided `V_4`-Coset Cauchy Apply + Full-Coset `s_4`-Compressed Weights & Scale Absorption** | `stream_decoder.cpp`, `locators.cpp` (`mode2-decoder`) | Mode 2 bursts `E = 48..1024+` (`GF16` & `GF32`) | **3.5×–15.1×** burst payload apply (**>100×** full-coset weights); `~24 ms -> ~1.65 ms` at `E=1024` | ~140 LOC, **Safe** (mandatory `a_m != b_c` fallback guard!) | **100% identical** |
| **#4** | **Mode 2 Single-Read Weighted `Flat256` Fold + Outer `512 B` L1d Slab Tiling** | `stream_encoder.cpp`, `stream_decoder.cpp` (`mode2-encoder`, `mode2-decoder`) | Mode 2 streaming `W = 4096..16384` encode & Stage 1/2 decode | **2.1×–2.65×** chunk-fold traffic (`720 -> 272` row transfers; `-38.5 MiB`/rebuild at `W=16384`) | ~90 LOC, **Very Safe** (zero wire change; reuses existing matmul/FFT) | **100% identical** |
| **#5** | **Mode 1 `emit_repair_set` API (`fft_targets`) + Pure-B Bounded Column-Slab & `post_scale` Fusion + 256-bit GFNI Partial-Mask Leaf Fusion / Cross-Slab Panel Hoisting** | `fountain_encoder.cpp`, `fountain_decoder.cpp`, `kernels_avx2_gfni.cpp` (`mode1-encoder`, `mode1-decoder`, `simd-kernels`) | Selective NACK `99%` encode; `S = 64 KiB` Regime B decode (DTLB fix) | **95.2×** less packing / **1.80×** `99%` encode; **1.8×–2.6×** `S = 64 KiB` Regime B; **1.10×** `64 KiB` matmul | ~200 LOC across 3 independent PRs, **Safe** | **100% identical** (additive API) |
| **#6** | **Mode 2 Stage 3b-Fast-B `V_11` Quotient Payload Tree (`E >= 512..4096`)** | `stream_decoder.cpp`, `poly_trees.cpp` (`mode2-decoder`) | Huge Mode 2 bursts `E = 512..16384` | **23×–94×** payload ops vs direct `O(E^2)` | ~130 LOC, **Moderate** (workspace-budgeted fallback to Fast-A) | **100% identical** |
| **#7** | **Mode 2 Stage 3c Bounded Disposable Incremental RREF + Read-Only Tentative Proportionality Check** | `stream_decoder.cpp` (`mode2-decoder`) | Long staggered single-arrival bursts (`m = 1..E`) | **21×–340×** scalar RREF (`O(E^4) -> E^3/6`) on stable staggered components | ~240 LOC, **Higher Risk** (strict expiry/rollback invariants) | **100% identical** |

> **Recommended Immediate Execution Order (right after `#138` finishes):** Land **#1, #2, #3, #4, and #5** in parallel across owning agents (`arch-tower`/`mode1-decoder`, `mode2-decoder`, `mode2-encoder`, `mode1-encoder`, `simd-kernels`). They touch disjoint files, preserve 100% wire compatibility, and attack every empirically verified bottleneck in the suite.

---

## Subproblem 1 — Tier-3 `GF(2^32)` Dense-Block Scalar Locator Collapse

### 1.1 Empirical Bottleneck Diagnosis

Measured single-stream medians from `results/baseline_pre_opt/serval_mode1_scaling.csv` (`AVX2+GFNI`):

| `K` | `T` | Loss | `e_0` | `S = 1408 B` Decode (1T / 64T) | `S = 65536 B` Decode (1T) | Inferred Scalar Locator Time |
|---:|---:|---:|---:|---:|---:|---:|
| 50,000 | 65,536 | 50% | 24,858 | `613.7 ms` (`0.115 GB/s`) | `9,366.8 ms` (`0.350 GB/s`) | **~412 ms (~67% of 1T)** |
| 65,536 | 65,536 | 50% | 32,671 | `606.3 ms` / `586.6 ms` | `8,905.9 ms` | **~580 ms (95.7% of 1T!)** |
| 262,144 | 262,144 | 50% | 130,896 | `4,229.6 ms` (`0.087 GB/s`) | `52,698.5 ms` | **~3,190 ms (~75% of 1T)** |
| 1,024 | 1,024 | 50% (`horizon=1M`) | 1,024 | `3.71 ms` vs `0.52 ms` enc | — | **~3.1 ms (~83% of 1T)** |

At `K = 65,536, S = 1408 B, 50%`, scaling from 1 thread to 64 threads barely moves decode time (`606.3 ms -> 586.6 ms`) because `compute_swap_ratio_locators_gf32` (`src/internal/poly/locators.cpp:640-815`) unconditionally constructs full scalar `GF(2^32)` `SubproductTree`s (`O(e_0 log^2 e_0)`) and executes `constexpr` `gf32_mul` (`tower.hpp:671`), which invokes 4× `gf16_mul` (~9 variable `gf8_mul`s = ~27 dependent table lookups per multiply). Furthermore, all six measured `5%` and `50%` traces at `K = 50,000, 65,536, 262,144` occupy **exactly one** aligned repair block (`B = 1`).

### 1.2 Exact Cantor Stage-Tier Collapse Theorem (Crucial Multiplier!)

Let the Cantor basis be $`v_0, \dots, v_{31}`$ (`tower.hpp:889`), where $`s_0(x) = x`$, $`s_{r+1}(x) = s_r(x)^2 \oplus s_r(x)`$, and $`s_1(v_k) \in v_{k-1} \oplus V_{k-1}`$ for $`k \ge 1`$ ($`s_1(v_0) = 0`$, [Ch 1 §2.4](math/01-paradigms-and-tower.md#24-theorem-21-transform-subspace-full-horizon-and-triple-subfield-collapse)).

> **Theorem 1.0 (Exact Stage-Tier Collapse of Shifted LCH FFT):**  
> For any shift $`\text{shift} = \omega_{32}(\text{idx})`$ with highest set bit $`h = \lfloor \log_2(\text{idx}) \rfloor \ge 16`$ and transform dimension $`t \le 16`$ (stages $`0 \le r \lt t`$):
> - Stages $`0 \le r \le \min(t - 1,\, h - 16)`$: $`s_r(\text{shift}) \in \mathbb{F}_{2^{32}} \setminus \mathbb{F}_{2^{16}}`$ (**only $`\min(t,\, h - 15)`$ stages are `Tier32`!**).
> - Stages $`h - 15 \le r \le \min(t - 1,\, h - 8)`$ (intersected with $`0 \le r \lt t`$): $`s_r(\text{shift}) \in \mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$ (**up to 8 stages are `Tier16`**).
> - Stages $`h - 7 \le r \lt t`$ (when $`h - 7 \lt t`$): $`s_r(\text{shift}) \in \mathbb{F}_{2^8}`$ (**remaining top stages are `Tier8`**).
>
> **Consequence for Forward Scalar `lch_fft_scalar_gf32(Q_b, T, shift)` starting from $`Q_b \in \mathbb{F}_{2^{16}}[y]`$:**  
> Forward LCH runs **top-down** ($`r = t-1`$ down to $`0`$). Therefore, for **every stage $`r \gt h - 16`$**, all twiddles AND all intermediate values remain **100% inside $`\mathbb{F}_{2^{16}}`$** (`uint16_t`)!  
> - For **`blk = 1`** ($`h = 16`$, `T = 65536` — covering `K = 50,000` and `K = 65,536` at `5%` & `50%` loss): **7 stages are `GF8` × `GF16`, 8 stages are `GF16` × `GF16`, and ONLY the single final stage `r = 0` widens `GF16` -> `GF32` via `GF32 × GF16` (2 `gf16_mul_log`s — ZERO full `gf32_mul`s!!)** Total time in pure portable scalar C++: **`~0.43 ms`** per `65,536`-pt FFT!
> - For **`blk = 2, 3`** ($`h = 17`$): 6 `GF8` stages + 8 `GF16` stages + 1 widening `GF32 × GF16` stage (`r = 1`) + 1 full `GF32` stage (`r = 0`) = **`~0.65 ms`**!

*(Python-oracle verified bit-exact across `sh_idx in {1<<16, 2<<16, 3<<16, 17<<16, 255<<16, 256<<16, 1000<<10, 65535<<16}`.)*

### 1.3 Theorem 1A: 1-Block & 2-Block Shifted-Subfield Locator Collapse (`T <= 65536`)

For `T = 2^t <= 65536`, let block $`b \in \{0, 1\}`$ have aligned coordinate shift $`h_b = \omega_{32}(\text{blk}_b \cdot T)`$ and local occupied offset set $`U_b \subseteq [0, T)`$ ($`c_b = |U_b|`$). Define the translated local polynomial:

```math
Q_b(y) = \prod_{u \in U_b} (y \oplus \omega_{16}(u)) \in \mathbb{F}_{2^{16}}[y], \qquad R_b(x) = Q_b(x \oplus h_b).
```

Because $`(h_b \oplus \omega_u) \oplus (h_b \oplus \omega_v) = \omega_u \oplus \omega_v \in \mathbb{F}_{2^{16}}`$:
1. **Self Evaluation ($`R'_b`$ on $`U_b`$, $`Q_b`$ off $`U_b`$):**  
   - If $`c_b == 0`$: $`Q_b \equiv 1`$ (skip).
   - If $`c_b == T`$ (**Full-Coset Edge Case**): $`Q_b(y) = s_t(y)`$, so $`R'_b(h_b \oplus \omega_u) \equiv 1`$, and for any other block shift $`d \notin V_t`$, $`Q_b(d \oplus \omega_m) = s_t(d)`$ (**computed in `GF32` via `eval_s_gf32(t, d)`**, NEVER `eval_s_gf16`, which returns `0` when $`t = 16`$!). Zero FWHTs, zero IFFTs, zero FFTs!
   - If $`0 \lt c_b \lt T`$: Run **one** zero-shift `eval_locator_gf16_fwht(mask_b, T, /*shift=*/0)` reusing a single shared normalized zero-shift kernel $`\widehat{K}_0`$.
     - For $`u \in U_b`$, output holds $`Q'_b(\omega_u) = R'_b(h_b \oplus \omega_u) \in \mathbb{F}_{2^{16}}`$. **Save derivatives immediately.**
     - For $`u \notin U_b`$, output holds $`Q_b(\omega_u) \in \mathbb{F}_{2^{16}}`$.
2. **Interpolation in $`\mathbb{F}_{2^{16}}`$:**  
   - **MANDATORY TRAP GUARD #1:** **Zero every occupied slot $`u \in U_b`$** before running `lch_ifft_scalar_gf16(q_poly16, T, 0)`! The raw FWHT holds derivatives on roots; forgetting to zero $`U_b`$ interpolates the wrong polynomial.
   - Because $`\deg Q_b = c_b \lt T`$, `lch_ifft_scalar_gf16` recovers the exact novel-basis coefficients of $`Q_b(y)`$ in $`\mathbb{F}_{2^{16}}`$.
3. **Cross-Block Evaluation in $`\mathbb{F}_{2^{32}}`$:**  
   - **MANDATORY TRAP GUARD #2:** NEVER narrow $`h_a \oplus h_b`$ to 16 bits! Always pass the full 32-bit `uint32_t rel_shift = h_a ^ h_b` to `lch_fft_scalar_gf32_from_gf16(q_poly16, out32, T, rel_shift)`:
     - `R_b` on Block 0 ($`\omega_m \in V_t`$): evaluate $`Q_b`$ at `rel_shift = h_b`.
     - `L` on Block $`b`$ ($`h_b \oplus \omega_u`$): evaluate $`Q_L`$ at `rel_shift = h_b`.
     - For $`B = 2`$ repair blocks: evaluate $`Q_0`$ at `rel_shift = h_0 ^ h_1` to get $`R_0(h_1 \oplus \omega_u)`$, and $`Q_1`$ at `rel_shift = h_0 ^ h_1` to get $`R_1(h_0 \oplus \omega_u)`$. Multiply into derivatives:
       $`\displaystyle R'(h_0 \oplus \omega_u) = Q'_0(\omega_u) \cdot Q_1(h_0 \oplus h_1 \oplus \omega_u), \qquad R'(h_1 \oplus \omega_u) = Q'_1(\omega_u) \cdot Q_0(h_0 \oplus h_1 \oplus \omega_u).`$
     - For `R_sys`: $`R(\omega_m) = R_0(\omega_m) \cdot R_1(\omega_m)`$.
4. **Cost Gate (Small $`e_0`$ Guard):**  
   - Dispatch before building `r_tree` using **all selected repairs** to check $`B \in \{1, 2\}`$.
   - At $`T = 65,536, e_0 = 32,671`$ (`50%`, `B = 1`): 2 shifted subfield-collapsed FFTs take `~0.9 ms` (`1.05M` mostly `GF8`/`GF16` muls) vs `4.97M` `GF32` muls for `r_tree` build alone (`~580 ms` total with deriv + 3 multipoint evals!).
   - For very tiny $`e_0`$ (e.g. $`e_0 \le 256`$ or $`e_0 \lt T / 64`$ when $`B = 2`$ with high `h`), keep the `SubproductTree` fallback via a direct mul-cost comparison: `enable_1a = (B <= 2) && (e_0 >= std::max<uint32_t>(64u, T >> 6u))` (even at `5%` loss `e_0 = 3218`, `3218 > 1024`, so 1A fires and still beats `SubproductTree` by **>4×** once subfield-collapse is active!).
   - Retain the existing complete-single-block shortcut (`fountain_decoder.cpp:3084`) and duplicate-coordinate rejection before building binary masks.

### 1.4 Theorem 1B: `T = 131,072 .. 262,144` (`C = 2, 4` `V_16`-Coset Decomposition)

For $`T = C \cdot 65536`$ with $`C \in \{2, 4\}`$ (`T = 131,072` or `262,144`), split each aligned $`T`$-block (source block 0 and each repair block $`b \in [0, B)`$) into $`C`$ `V_16`-cosets $`\eta_c \oplus V_{16}`$ where $`\eta_c = \omega_{32}(c \ll 16)`$.
- **CRITICAL TRAP (Carbon `#164`):** $`\eta_d \oplus \eta_c = \omega_{32}((d \oplus c) \ll 16) \notin \mathbb{F}_{2^{16}}`$ for $`c \ne d`$, so cross-coset evaluations MUST use `lch_fft_scalar_gf32_from_gf16(Q_c, 65536, eta_c ^ eta_d)` — NEVER `eval_locator_gf16_fwht`!
- **Full local factor shortcut:** If a `V_16`-coset is full ($`|U_c| = 65536`$), its derivative at home is `1` and its value on any other coset at offset $`d`$ is the constant $`s_{16}(d) = d \gg 16`$ (`eval_s_gf32(16, d)`).
- **Direct vs Grouped Schedule (`C = 4`):**
  - Let $`G = B + 1`$ occupied $`T`$-blocks ($`D = G C`$ local cosets).
  - **Direct (`B = 1, C = 4`, i.e., `K = 262,144, 50%`):** `17` length-65536 FWHTs + `8` `GF16` IFFTs + `56` subfield-collapsed length-65536 `GF32` FFTs (`31.72M` GF32-equiv muls — of which >50% collapse to `GF8`/`GF16`! — vs `51.69M` tree builds + `4.19M` source FFTs + 3 multipoint evals!). Projected time: **`~45–55 ms` 1T / `~8–12 ms` parallel** vs **`3,190 ms`** (**58×–300×** speedup!).
  - **Grouped (`C = 4, B = 2`):** Assemble each $`T`$-block's mixed self values via $`C(C-1) = 12`$ intra-block short cross-FFTs (`36` short FFTs total), zero roots, run `3` length-$`T`$ `GF32` IFFTs + `6` length-$`T`$ cross-block `GF32` FFTs (`36` short + `9` length-$`T`$ vs `132` short cross-FFTs!).
  - **Mandatory Guard:** Cost-gate on $`e_0`$ (at `T = 262,144, 5%`, `e_0 = 13,259` has only `4.21M` tree-build muls — prefer `SubproductTree` with 3-log `gf32_mul_log` when `e_0 < T / 12`) AND restrict to `C <= 4` (avoid quadratic $`D(D-1)`$ blowup at $`C = 8, 16`$).

### 1.5 Theorem 1C: 2-Block `GF8`/`GF16` FWHT Collapse (`27 -> 13` Transforms, `9` if `e_0 == T`)

In `src/internal/poly/locators.cpp:359-429`, the 2-block `GF8`/`GF16` path currently runs 9 separate `eval_locator_fwht` calls = **27 FWHTs** (`18` when $`e_0 == T`$). Because `blk0, blk1 >= 1`, `h0`, `h1`, and `d = h0 ^ h1` all lie strictly outside $`V_t`$ (guaranteed zero-root safe on cross evaluations!).

Let $`H`$ be the XOR Walsh transform mod $`M \in \{255, 65535\}`$, and recall **`build_locator_fwht_kernel_*` (`fwht_scalar.cpp:255`) ALREADY bakes in $`T^{-1}`$**: $`\widehat{K}_\delta = T^{-1} H K_\delta`$.
Compute **3 mask FWHTs** ($`A = H \mathbf{1}_L`$, $`B_0 = H \mathbf{1}_{U_0}`$, $`B_1 = H \mathbf{1}_{U_1}`$) and **4 kernel spectra** ($`\widehat{K}_0`$, $`\widehat{K}_{h_0}`$, $`\widehat{K}_{h_1}`$, $`\widehat{K}_{h_0 \oplus h_1}`$), then exploit **log-domain linearity** to run only **6 inverse-direction plain `fwht_mod*` calls** (ZERO `gf_mul` combines!):

| Output | Modular Spectrum (`mod M`) | Notes |
|---|---|---|
| `L_sys` (`L'` on $`L`$, `L` off $`L`$) | $`A \cdot \widehat{K}_0`$ | Skip if $`e_0 == T`$ (`L_sys = 1`) |
| `L_rep` on `blk0`, `blk1` | $`A \cdot \widehat{K}_{h_0}`$, $`\;A \cdot \widehat{K}_{h_1}`$ | Skip if $`e_0 == T`$ (`s_t(h_b)`) |
| `R_sys` on block 0 | $`B_0 \cdot \widehat{K}_{h_0} + B_1 \cdot \widehat{K}_{h_1}`$ | Single IFWHT! |
| `R'_rep` on `blk0` | $`B_0 \cdot \widehat{K}_0 + B_1 \cdot \widehat{K}_{h_0 \oplus h_1}`$ | Single IFWHT! ($`B_0 \widehat{K}_0`$ omits $`v=u`$ on $`U_0`$; $`B_1 \widehat{K}_d`$ includes ALL $`U_1`$ even at overlapping offsets!) |
| `R'_rep` on `blk1` | $`B_0 \cdot \widehat{K}_{h_0 \oplus h_1} + B_1 \cdot \widehat{K}_0`$ | Single IFWHT! |

**Total:** `3 + 4 + 6 = 13` FWHTs (down from 27, **2.08×**; `2 + 4 + 3 = 9` when $`e_0 == T`$, down from 18; 1-block drops `12 -> 8`).
- **Mandatory Traps (Astra `#165`):**
  1. Do **NOT** multiply by $`T^{-1}`$ again on the inverse pass (`build_locator_fwht_kernel_*` already includes $`T^{-1}`$!).
  2. Reduce each modular product **before** adding: for $`M = 65535`$, two raw products $`(65534)^2`$ overflow `uint32_t`! Use `add_mod65535(mul_mod65535(b0, k0), mul_mod65535(b1, k1))` (with inputs canonicalized `< M`).
  3. Explicitly write `0` for ordinary polynomial samples at roots (not `exp(0) = 1`), and update the checked scratch estimator (`3 + 4 + 1 = 8` buffers of $`T`$ `uint32_t`s) with fallback if caller scratch is smaller.

### 1.6 Theorem 1D: Runtime 3-Log `gf32_mul_log` + Hoisted-Twiddle Subfield Scalar LCH

Keep `constexpr gf32_mul` in `tower.hpp:671` untouched for compile-time tables, and add a runtime helper for scalar polynomial traits (`src/internal/poly/poly_trees.cpp`):

```cpp
// Exact 3-log GF(2^32) multiply with folded log(beta = 0x2000).
// Guard: log(a1) + log(b1) + log(0x2000) can reach 136,513 > 131,070 (exp_table size).
[[nodiscard]] inline uint32_t gf32_mul_log(uint32_t a, uint32_t b,
                                           const Gf16LogExpTables& tbl) noexcept {
    const uint16_t a0 = gf32_lo16(a), a1 = gf32_hi16(a);
    const uint16_t b0 = gf32_lo16(b), b1 = gf32_hi16(b);
    const uint16_t p = (a0 == 0u || b0 == 0u) ? uint16_t{0u}
        : tbl.exp_table[uint32_t{tbl.log_table[a0]} + uint32_t{tbl.log_table[b0]}];
    uint16_t q = 0u;
    if (a1 != 0u && b1 != 0u) {
        uint32_t s = uint32_t{tbl.log_table[a1]} + uint32_t{tbl.log_table[b1]} +
                     uint32_t{tbl.log_table[kGf32Beta]};
        if (s >= 131070u) s -= 65535u;
        q = tbl.exp_table[s];
    }
    const uint16_t sa = static_cast<uint16_t>(a0 ^ a1);
    const uint16_t sb = static_cast<uint16_t>(b0 ^ b1);
    const uint16_t r = (sa == 0u || sb == 0u) ? uint16_t{0u}
        : tbl.exp_table[uint32_t{tbl.log_table[sa]} + uint32_t{tbl.log_table[sb]}];
    return gf32_pack16(static_cast<uint16_t>(p ^ q), static_cast<uint16_t>(p ^ r));
}
```

**Hoisted-Twiddle Group Specialization (`lch_fft_scalar_gf32`):** Outside `for (i = 0; i < half; ++i)`, hoist `tw` once per group `g`:
- If `tw == 0u`: `a[g+i+half] ^= a[g+i]` (pure XOR!).
- If `tw == 1u`: `a[g+i] ^= a[g+i+half]; a[g+i+half] ^= a[g+i]` (pure XOR!).
- If `(tw >> 8u) == 0u` (`GF8`): hoist `log8 = kGf8Tables.log_table[tw]`, scale 4 bytes (or 2 bytes while `in_gf16`) using L1d-resident `kGf8Tables` (768 B!).
- If `(tw >> 16u) == 0u` (`GF16`): hoist `log16 = tbl.log_table[tw]`, scale 2 limbs (or 1 limb while `in_gf16`: only 2 lookups/butterfly!).
- Otherwise (`GF32`): pre-reduce `uint32_t log_tw1_beta = tbl.log_table[tw1] + tbl.log_table[kGf32Beta]; if (log_tw1_beta >= 65535u) log_tw1_beta -= 65535u;` ONCE per group! Then inside the inner loop, `tbl.log_table[v1] + log_tw1_beta <= 130,068 < 131,070` — **ZERO modulo/subtract inside the inner loop**, only 6 lookups/butterfly (or 3 lookups at the `in_gf16 -> GF32` transition stage!).
- **Parallelism:** First parallelize across independent local factors / destination cosets (`1A`/`1B`) using private scratch and `parallel_for`.

---

## Subproblem 2 — Mode 1 `emit_repair_set` & Pure-B Column-Slab + `post_scale` Fusion

### 2.1 `FountainEncoder::emit_repair_set` via `fft_targets`

**Exact Trace Replay (Astra `#165` on `bench/competitors/common/common_traces.hpp:125`):**

| `K`, Loss | Occupied Blocks | Current → Targeted Row-Pair Units | Current → Required Packed Rows | Logical Packing Saved (`S = 1408 B`) |
|---|---:|---:|---:|---:|
| `4,096`, `50%` | 1 | `28,992 -> 28,992` (`1.00×`) | `4,190 -> 2,044` (`2.05×`) | `3.0 MB` |
| `4,096`, `99%` | 100 | `2,446,336 -> 1,356,762` (**`1.80×`**) | `386,257 -> 4,056` (**`95.2×`**) | **`538 MB`** |
| `16,384`, `50%` | 1 | `114,688 -> 114,688` (`1.00×`) | `16,272 -> 8,078` (`2.01×`) | `11.5 MB` |
| `65,536`, `50%` | 1 | `524,288 -> 524,288` (`1.00×`) | `65,120 -> 32,671` (`1.99×`) | `45.7 MB` |

**Clean Additive API Spec (`src/internal/fountain/fountain_encoder.cpp:1114`):**
```cpp
// Emits exactly `count` repairs at caller-specified `repair_indices[0..count-1]`
// directly from polynomial_planes() using fft_targets_gf{8,16,32}.
Status emit_repair_set(const uint32_t* repair_indices,
                       uint32_t count,
                       uint8_t* const* out_packets, // preserves caller order!
                       Workspace& scratch,
                       ParallelForFn parallel_for = {}) const noexcept;
```
- **Algorithm:**
  1. Validate every `repair_idx` against the exact 32-bit coordinate capacity (`coord = uint64_t{T} + repair_idx`). Handle `K == 1`, odd `S`, and duplicate requests (dedup unique offsets per block, fan-out copy to duplicate output slots).
  2. Group `(blk = coord >> log_t, local_off = coord & (T - 1), out_slot)` by `blk` and sort unique `local_off` per block.
  3. For each block `blk`, determine per-block wire tier (`Tier8`/`Tier16`/`Tier32`), allocate **one** reusable $`T`$-row transform workspace per active worker (falling back to half-block / existing batch path if `scratch` is smaller), and invoke `kt.fft_targets_gf*(work, polynomial_planes(), log_t, shift_blk, unique_offs, n_unique, temp_out_ptrs, b0, b1)`.
  4. Pack ONLY the `n_unique` requested rows directly into `out_packets[out_slot]`.
- **`fft_targets` Density Switch Nuance:** Current kernels (`kernels_avx2_gfni.cpp:3543`, `kernels_avx512_gfni.cpp:4528`) switch from recursive pruning to full fused FFT at `cnt >= n/4` (`25%`).
  - On `K = 4,096, 99%` (`1%` density), disabling the cutoff saves only `184` pair units — so shipping `emit_repair_set` with the existing switch is safe and immediately captures the full **`1.80×` / `95.2×`** gain.
  - On `5%–10%` uniform target density (such as **Mode 1 decoder `5%` loss** `K = 16,384, e_0 = 816`), our cost model shows unfused top R2 stages can lag fused R8/R4 (`0.79×–0.87×`). Tune `cnt >= ((n + 15u) >> 4u)` (`6.25%`) vs `n/4` empirically on real hardware after `#138` completes!
- **Benchmark Integrity Rule (Carbon `#164`):** `emit_repair_set` is a genuine production primitive for selective-retransmission / NACK / multi-receiver rateless schedules. In **blind fountain sender** benchmarks, keep `emit_repair_batch` separate — never pre-filter unknown future network drops inside a blind sender benchmark!

### 2.2 Mode 1 Pure-B Compact Column-Slab & `post_scale` Fusion

**Why `S = 64 KiB` Drops `2.02×` (`K = 1024, 50%`: `2.38 GB/s` at `1408 B` → `1.18 GB/s` at `64 KiB`):**
1. **L2-DTLB Thrashing (Carbon `#164`):** On `1T`, `fountain_decoder.cpp:2031` sets `target_slabs = 1` and passes `[0, simd_bytes)` to the pipeline. At `S = 65,536 B`, `row_stride = 32,832 B > 4 KiB` — so touching `T = 4,096..16,384` rows across `g_slab` and `y_slab` touches **`16,384–65,536` distinct 4 KiB pages >> Zen 5's 3,072-entry L2 DTLB!**
2. **Cold-Boundary Traffic & Separate `post_scale` Pass (`fountain_decoder.cpp:2175, 2520`):** Across pre-scale, `IFFT_0`, `deriv_novel` (`T log_2 T / 2` row XORs), dense block `IFFT + XOR`, `FFT_0`, and separate `post_scale`, the cold-boundary envelope reaches **`11H`** (`2.75 GiB` at `T=4096, S=64KB`; `44 GiB` at `T=65536, S=64KB`).
3. **Cache-Size Reality Check (Astra `#165`):** Because `g_slab` + `y_slab` require `>= 2 * p * T * w` bytes (`p = 1, 2, 4` planes), at `T = 65,536, p = 4, w = 64 B`, the pair is `32 MiB >> 1 MiB` Zen 5 L2. Therefore `w = 64..256 B` achieves **100% L2 + L2-DTLB residency for `T <= 4,096` (Tier 1/2)** AND **eliminates L2-DTLB thrashing + maximizes LLC residency + eliminates the cold `post_scale` pass** for `T = 16,384..65,536`!

**Safe First Implementation Scope (`fountain_decoder.cpp:2030-2550`):**
- Restrict to **Pure Regime B (`k_s == 0`)**, **immutable masks** (`D <= 16 && D * T <= 1 MiB`), and **no parallel block wave** (retain block-wave path when `S` is small and `num_threads > num_col_slabs`).
- Choose compact slab width `W_slab` aligned to 64 B from `2 * p * T * W_slab <= 512 KiB` clamped to `[64, 512]` bytes (or `1024` for `T <= 256`).
- Allocate **compact per-worker `local_g` / `local_y` slabs with `local_stride = W_slab`** (at `T = 4096, W_slab = 64 B`, each slab is only `64..256` contiguous 4K pages — **100% L2-DTLB hit!**).
- Inside each column slab `[b0, b1)`:
  1. `pre-scale` survivors `S_0` -> `local_g`, `ifft_pruned`, `deriv_novel`.
  2. For each dense block `b`: `pre-scale` -> `local_y`, `ifft_pruned`, XOR into `local_g` (or directly into `local_g` if no survivors).
  3. `fft_targets(work = local_g, src = local_g)` writing lost rows `L_0` into `src_planes` (safe: `S_0` and `L_0` are strictly disjoint!).
  4. **Fused `post_scale`:** Immediately scale each recovered row `m in L_0` on `[b0, b1)` by `inv_R_sys[m]` while those `e_0 * W_slab` bytes are L1/L2-hot!
- **Projected Gain:** **`1.8×`–`2.6×`** on `K >= 1,024, S = 64 KiB` Regime B (zero aliasing risk; preserves `K < T` zero-tail semantics, `T = 1`, zero-loss, and complete-block shortcuts).

---

## Subproblem 3 — Mode 2 Stage 3b Fast Two-Sided `V_4`-Coset Cauchy Apply & `V_11` Quotient Tree

### 3.1 Exact Algebraic Foundation (Python-Verified in Both `GF16` and `GF32`)

In Mode 2 (`stream_decoder.cpp:1948-2091`), `solve_dense_cauchy_block` recovers $`E`$ erased source packets $`\{y_b = \delta_c \oplus \omega_u\}`$ from $`E`$ repair packets $`\{x_a = \gamma_m \oplus \omega_q\}`$ via the inverse Cauchy formula:

```math
D_b = r_{y_b} \sum_{a=0}^{E-1} \frac{d_{x_a} R_a}{y_b \oplus x_a}, \qquad r_y = \frac{A(y)}{B'(y)}, \qquad d_x = \frac{B(x)}{A'(x)}.
```

Currently, Stage 3b computes $`r_y, d_x`$ in $`O(E \log^2 E)`$ (`CauchyBurstWeights`) and STILL executes the matrix apply as a dense $`E \times E`$ `matmul` ($`1,048,576`$ field muls and $`1,048,576`$ inversions at $`E = 1024`$!).

Because Mode 2 emits repairs in **$`B_p = 16`$ keyed $`V_4`$-cosets** and burst losses remove contiguous source runs inside $`V_{15}`$, group the $`E`$ repairs into $`K_x`$ occupied $`V_4`$-cosets $`C_m = \gamma_m \oplus V_4`$ (using Cantor coordinate with low 4 bits cleared: `gamma_m = omega(coord & ~15u)` — **NEVER clear bits of the packed field element!**) and the $`E`$ erased sources into $`K_y`$ occupied $`V_4`$-cosets $`\tilde{C}_c = \delta_c \oplus V_4`$.

> **Theorem 3A (Two-Sided $`V_4`$-Coset Compressed Cauchy Apply — Full & Partial Cosets):**  
> In our Cantor tower, $`s_4(z) = z^{16} \oplus z`$ is additive with $`\ker(s_4) = V_4`$ and formal derivative $`s'_4(z) \equiv 1`$. Therefore, for every coset $`C_m = \gamma_m \oplus V_4`$, its vanishing polynomial is $`L_m(z) = \prod_{q=0}^{15}(z \oplus \gamma_m \oplus \omega_q) = s_4(z) \oplus s_4(\gamma_m)`$ with $`L'_m \equiv 1`$.  
> Let $`W_m[q] = d_{\gamma_m \oplus \omega_q} R_{\gamma_m \oplus \omega_q}`$ if present in $`C_m`$, and $`0`$ if absent. Define the degree-$`\le 15`$ polynomial $`Q_m(z) = \sum_{q=0}^{15} W_m[q] \frac{L_m(z)}{z \oplus \gamma_m \oplus \omega_q} = \sum_{j=0}^{15} C_{m,j} \bar{X}_j(z)`$ in the **global** novel basis. Since $`Q_m(\gamma_m \oplus \omega_q) = W_m[q] L'_m(\gamma_m \oplus \omega_q) = W_m[q]`$, **`C_m[0..15] = LCH-IFFT_{16}(W_m, shift = gamma_m)`** (MUST use `shift = gamma_m` to obtain global novel coefficients!).  
> Let $`a_m = s_4(\gamma_m)`$ and $`b_c = s_4(\delta_c)`$. Whenever **$`a_m \ne b_c`$ for all $`(m, c)`$**:
> $`\displaystyle \sum_{a=0}^{E-1} \frac{w_a}{(\delta_c \oplus \omega_u) \oplus x_a} = \sum_{m=0}^{K_x - 1} \frac{Q_m(\delta_c \oplus \omega_u)}{b_c \oplus a_m} = \operatorname{LCH-FFT}_{16,\;\text{shift}=\delta_c}\!\left[\left(\sum_{m=0}^{K_x - 1} \frac{C_{m,j}}{b_c \oplus a_m}\right)_{j=0}^{15}\right]_u.`$

### 3.2 Stage 3b-Fast-A: $`V_4`$-Compressed MatMul (`16×` Fewer MACs, `256×` Fewer Inversions!)

1. **Step 1 (`K_x` shifted 16-pt IFFTs):** Pack each occupied repair coset $`m`$ into $`W_m[0..15]`$ (pre-scaled by $`d_x`$ if mixed occupancy, zero-filled for absent slots) and run `kt.ifft_gf{16,32}(W_m, log_n = 4, shift = gamma_m)` → `C_m[0..15]` (`2E` butterflies).
2. **Step 2 (ONE $`K_y \times K_x`$ Cauchy MatMul across ALL 16 channels simultaneously!):**  
   Pack the 16 novel-basis rows of coset $`m`$ as a single contiguous super-row of length `16 * plane_stride` bytes (or 16 calls sharing one `batch_inv` matrix $`H_{c,m} = (b_c \oplus a_m)^{-1}`$):
   $`\displaystyle U_c[0..15] = \sum_{m=0}^{K_x - 1} H_{c,m} \cdot C_m[0..15].`$
   Executes via **100% existing `kt.matmul_gf{16,32}`**! Cuts payload MACs from $`E^2 \to 16 K_x K_y`$ (**`16×`** for full cosets!) and scalar inversions from $`E^2 \to K_x K_y`$ (**`256×`**: `1,048,576 -> 4,096` at `E = 1024`!).
3. **Step 3 (`K_y` shifted 16-pt FFTs):** Run `kt.fft_gf{16,32}(U_c, log_n = 4, shift = delta_c)` (`2E` butterflies) and post-scale each erased source $`y = \delta_c \oplus \omega_u`$ by $`r_y`$ (if not absorbed).

### 3.3 Full-Coset `CauchyBurstWeights` Collapse & Scale Absorption (**>100×** Scalar Weights!)

> **Theorem 3B (Exact Full-Coset Locator & Scale Collapse):**  
> Split repair roots into full $`V_4`$-cosets with $`F_A(t) = \prod_{m\text{ full}}(t \oplus a_m)`$ and individual partial-coset roots $`H_A(z)`$. Then:
> $`\displaystyle A(z) = F_A(s_4(z)) H_A(z), \qquad A'(z) = F'_A(s_4(z)) H_A(z) \oplus F_A(s_4(z)) H'_A(z).`$
> Apply identically to $`B(z) = F_B(s_4(z)) H_B(z)`$.  
> **When BOTH sides consist of full $`V_4`$-cosets ($`H_A = H_B = 1`$):**
> - $`A(y) = F_A(b_c)`$, $`B'(y) = F'_B(b_c)`$, $`B(x) = F_B(a_m)`$, $`A'(x) = F'_A(a_m)`$ are **constant on every $`V_4`$-coset!**
> - Degree-$`1024`$ `SubproductTree`s collapse to degree-$`64`$ polynomials in $`t = s_4(z)`$ (**>100× faster scalar weights!**).
> - **Scale Absorption (Astra `#165`):** Absorb $`r_c = F_A(b_c)/F'_B(b_c)`$ and $`d_m = F_B(a_m)/F'_A(a_m)`$ directly into the $`K_y \times K_x`$ matrix:
>   $`\displaystyle H_{c,m} = \frac{r_c \, d_m}{b_c \oplus a_m},`$
>   eliminating **ALL $`2E`$ payload pre-scale and post-scale passes!**
> - **Trap:** If ANY coset is partial ($`H \ne 1`$), $`A'(x)`$ varies even on other full cosets — use individual $`d_x, r_y`$ scales (never pad locators with phantom roots!).

### 3.4 Mandatory Correctness Guard & Dispatch Gate

- **CRITICAL SECURITY / CORRECTNESS TRAP (Astra `#165`):** Encoder-generated coordinates ALWAYS satisfy $`a_m \ne b_c`$ (bit 15 set in `GF16`, bit 23 set in `GF32`, whereas sources lie in $`V_{15}`$). **HOWEVER**, a legal custom `RepairHeader` can pass `validate_repair_header` (`stream_decoder.cpp:4292`, which only checks point-level collisions) while sharing a $`V_4`$-coset with an erased source! That produces a removable **$`0/0`$** singularity in the compressed formula even though the direct Cauchy matrix is nonsingular (`1/(omega_3 ^ omega_4) = 0x0d`).
  - **Mandatory Guard:** Before `batch_inv`, check that $`\{a_m\}`$ and $`\{b_c\}`$ are disjoint ($`O(K_x K_y)`$ or sorted merge). If ANY $`a_m == b_c`$, **fall back cleanly to the direct $`E \times E`$ solver** (NEVER reject as singular!).
- **Occupancy-Aware Dispatch Gate (NEVER gate on $`E`$ alone!):** If repairs fill $`K_x = E/16`$ cosets but erased sources are scattered across $`K_y = E`$ distinct cosets, $`16 K_x K_y = E^2`$ saves nothing! Gate on `(K_x, K_y, E)`:
  ```cpp
  const uint64_t comp_ops = 16ull * K_x * K_y + 64ull * (K_x + K_y) + (full_both ? 0ull : 2ull * E);
  const bool use_fast_a = (E >= 48u) && (comp_ops * 4ull < 3ull * uint64_t{E} * E) && cosets_disjoint;
  ```
  *(Re-calibrate `E_min` and factor `3/4` per ISA/plane-width once Mode 2 benchmarks run.)*

### 3.5 Exact Arithmetic Speedup & Phase-2 Extension (`Stage 3b-Fast-B`, `V_11` Quotient Tree)

> **Theorem 3C (Universal Flag Isomorphism — Python-Verified for ALL $`r = 1..28`$):**  
> Although $`s_4(v_{4+k}) \ne v_k`$ elementwise (e.g. $`s_4(v_8) = \text{0x4f} \ne v_4 = \text{0xae}`$), `omega32_index(s_4(v_{4+k}))` is **unit upper-triangular with bit $`k`$ as MSB**, proving **$`s_4(V_{4+r}) = V_r`$ identically for every $`r \in [1, 28]`$!**
>
> Consequently, **$`s_4(V_{15}) = V_{11}`$ (size `2,048`)** in **BOTH `GF16` and `GF32`**, and every Mode 2 source coset key $`b_c = s_4(\delta_c)`$ lies on a fixed `2,048`-point `V_11` quotient grid (`omega16_index(b_c) < 2048`)!

For massive bursts ($`E \ge 512..4096`$, $`K_x \ge 32..256`$), replace Step 2's $`K_y \times K_x`$ matmul with **`SparsePayloadTree`** (`poly_trees.cpp:1586`) on the $`K_x`$ quotient roots $`\{a_m\}`$ (reusing 1 scalar tree across all 16 channels!), evaluate each degree-$`\lt K_x`$ numerator $`N_j(t)`$ on $`V_{11}`$ via `fft_targets` / size-2048 FFT, and notice **`F_A(b_c)` in $`r_c`$ CANCELS `1/F_A(b_c)` from the rational sum identically** when repair cosets are full!

| $`E`$ (Full Cosets) | Direct $`E^2`$ MACs | Fast-A Separate Scales | Fast-A Absorbed Scales (**Speedup**) | Fast-B `V_11` Quotient Tree (**Speedup**) |
|---:|---:|---:|---:|---:|
| 64 (`4×4`) | `4,096` | `640` | `512` (**`8.0×`**; ~`3.5×` wall) | — (Fast-A wins) |
| 256 (`16×16`) | `65,536` | `5,632` | `5,120` (**`12.8×`**; ~`9.6×` wall) | `4,224` (**`15.5×`**) |
| 1,024 (`64×64`) | `1,048,576` | `71,680` | `69,632` (**`15.1×`**; ~`14×` wall: `24 ms -> 1.65 ms`) | `29,376` (**`35.7×`**) |
| 4,096 (`256×256`) | `16,777,216` | `1,073,152` | `1,064,960` (**`15.8×`**) | `178,000` (**`94.2×`**) |

*(Ship **Fast-A + Full-Coset Scale Collapse** immediately as Rank #3; add **Fast-B** as Rank #6 with workspace-budgeted fallback to Fast-A.)*

---

## Subproblem 4 — Mode 2 `StreamEncoder` `W = 16384` Bottleneck & Stage 3c Incremental RREF

### 4.1 Why `StreamEncoder` Drops to `0.16 GB/s` at `W = 16384` — Single-Read Weighted `Flat256` Fold

In Experiment 5 (`bench/experiments/RESULTS.md:146`), Flat256 AVX2+GFNI throughput drops from **`1.07 GB/s`** (`W = 1024`) → **`0.55 GB/s`** (`W = 4096`) → **`0.16 GB/s`** (`W = 16384`, `add_source` p99 is only `0.42 us` while anchor rebuild p99.9 hits `807 us`!).
- At `W = 16,384, S = 1408 B`, every 16 repairs `rebuild_coset_accum` (`stream_encoder.cpp:349`) walks all `64` committed `256`-chunks (`22 MiB` of `xform_planes`), calling `toggle_chunk_in_coset_slab` (`stream_encoder.cpp:244`).
- Each `256`-chunk currently runs `fft_subcoset` (`256 -> 128 -> 64 -> 32 -> 16`) + separate `inv_sg` scaling = **`720` logical row reads/writes per chunk** (`256+128` + `3*(64+32+16)`). *(Cantor trap verified by Carbon `#164`: $`s_r(v_k) = 0`$ for $`k \lt r`$, NOT $`r \lt k`$, so $`h_i = \gamma \oplus \omega_{256i}`$ DOES vary across chunks.)*

> **Theorem 4A (Single-Read Weighted `Flat256` Fold — Astra `#165`, Python-Verified for $`G \in \{16, 32, 64, 128, 256\}`$ in Both `GF16` & `GF32`):**  
> Let a chunk of size $`G = 2^g`$ ($`4 \le g \le 8`$) have existing unshifted IFFT coefficients $`d_0, \dots, d_{G-1}`$ and shift $`h = \gamma \oplus \omega_{\text{base}}`$. Because $`s_i(h \oplus \omega_u) = s_i(h)`$ is constant across $`u \in [0, 16)`$ for all $`i \ge 4`$, factoring $`\bar{X}_{16t+j}(h \oplus \omega_u) = \bar{X}_j(h \oplus \omega_u) \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}}`$ collapses all $`g - 4`$ upper folding stages AND the final $`s_g(h)^{-1}`$ division into **one single-read linear combination**:
> $`\displaystyle \lambda_t = s_g(h)^{-1} \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}} \quad (t = 0 \dots G/16 - 1), \qquad p_j = \sum_{t=0}^{G/16 - 1} \lambda_t \, d_{16t + j} \quad (j = 0 \dots 15),`$
> followed by **one** 16-point `kt.fft_gf{16,32}(p, log_n = 4, shift = h)` XORed into `coset_planes`!

**Combined Zero-Wire-Change Speedup (`~2.1×–2.65×` at `W = 4096..16384`):**
1. **Single-Read Weighted Fold:** Reads `256` rows **ONCE**, writes `16` folded rows = **`272` logical row transfers vs `720` (`2.65×` reduction, `-38.5 MiB` logical traffic per rebuild at `W = 16,384`!)** — and eliminates `dst_p` intermediate scratch + separate `scale_row`! Keep existing fast path for $`G = 16`$ (just 16-pt FFT + `inv_sg` scale).
2. **Outer `512 B` L1d Column-Slab Loop (Carbon `#164`):** Wrap `rebuild_coset_accum`'s loop over the `64` chunks inside an outer column slab `sb += 512` so the `16`-row `coset_planes` slice (`16 KiB` in `GF16`) stays **100% L1d-pinned** across all 64 chunks even on 1 thread!
3. **Reuse in `StreamDecoder::eval_chunk_coset_into` (`stream_decoder.cpp:1040`):** Drop the EXACT same single-read weighted fold + `inv_sg` fusion right after `ifft_gf8` / `ifft_pruned_gf8`, eliminating the `dst_p` scratch allocation and `scale_row` pass. Also batch `cancel_batch_known_from_equations` (`stream_decoder.cpp:1629`) across all `m_hit` equations referencing a recovered burst into one multi-row `matmul` instead of `num_dst = 1` per equation.

### 4.2 Stage 3c Bounded Disposable Incremental RREF + Read-Only Tentative Proportionality Check

Currently, `run_staircase_rref` (`stream_decoder.cpp:2098`) re-eliminates $`A_{m \times E}`$ from scratch on every repair arrival in a staggered burst ($`O(E^4)`$ scalar ops across $`E`$ arrivals).

**CRITICAL CORRECTNESS TRAPS (Both Caught & Resolved!):**
1. **Horizon-Expiry Witness (Astra `#165`):** Suppose committed equations are $`x + b = 0`$ and $`x + c = 0`$; RREF derives $`b + c = 0`$. If unknown $`x`$ expires, `advance_horizon` (`stream_decoder.cpp:906`) retires **both** originals! Keeping $`b + c = 0`$ would silently alter horizon-expiry semantics. **Rule:** Original equations MUST stay authoritative; the RREF pivot table MUST be **disposable** and invalidated on any horizon advance, membership change, or ring/slot generation change.
2. **REF Backward-Taint Counterexample (Caught by `alg-optimizer`):** Naive backward-taint on non-reduced REF misses singletons created by free-variable cancellation (`[1, 1, 1]` + `[0, 1, 1]` → `[1, 0, 0]`). **Rule:** Maintain true **RREF** (`A_piv[rank * E]`), where every pivot row $`r`$ has `1` at `p_r` and nonzeros ONLY on the $`f = E - \text{rank}`$ free columns!
3. **Zero-Mutation Read-Only Tentative Check (`b = 1` hot path, verified across 25 random trials + exact cancellation edge case):**
   - Instead of copying/shadowing all backward-eliminated old pivot rows on every single tentative repair arrival (`stream_decoder.cpp:4492`), reduce the tentative row **read-only** against committed `A_piv` in $`O(\text{rank} \cdot f)`$ → residual vector $`u`$ supported ONLY on free columns `FreeCols`.
   - If $`u = 0`$: dependent row — check transformed RHS == 0 (else `InvalidArgument`, 0 mutations!).
   - If $`u \ne 0`$ with leading nonzero $`u_{c^*}`$: normalize $`\tilde{u} = u_{c^*}^{-1} u`$. Then **predict EVERY newly created singleton WITHOUT mutating `A_piv`:**
     - Column $`c^*`$ becomes a singleton iff $`\tilde{u}`$ has support $`\{c^*\}`$.
     - Existing pivot row $`r`$ becomes a singleton iff its free-column row $`A_{\text{piv}}[r, \text{FreeCols}]`$ is an exact scalar multiple of $`\tilde{u}`$ (namely $`A_{\text{piv}}[r, c^*] \cdot \tilde{u}`$), checked in $`O(\text{rank} \cdot f)`$!
   - Run `verify_candidates_before_commit` on predicted singletons BEFORE mutating `A_piv` — giving **`O(1)` rollback** on `InvalidArgument`, and total burst scalar work $`\sum_{r=1}^{E} r(E - r) = \mathbf{E^3 / 6}`$ (`21.7×` / `85.7×` / `341.7×` reduction at $`E = 64 / 256 / 1024`$)! (For multi-row tentative batches $`b \gt 1`$, use Astra's preflighted scratch shadow of `A_piv`.)
   - **Late known source $`z_j = v`$:** Substitute into RHS and delete col $`j`$ in $`O(\text{rank})`$; if $`j`$ was a pivot column, remove its pivot row and reinsert the residual in $`O(\text{rank} \cdot f)`$.
   - **Strict Linear Memory Cap (`Workspace`-carved, zero heap):** Budget $`c \cdot W`$ cells ($`c = 64 \implies B = \min(1024, \lfloor \sqrt{cW} \rfloor) = 256`$ at $`W = 1024`$, $`1024`$ at $`W = 16384`$); larger components fall back cleanly to existing `run_staircase_rref`.

---

## Subproblem 5 — Mode 1 `99%` Loss Mask-Geometry `tau_dense` Replacement, `SparsePayloadTree` Tuning & Non-Pow2 `K = 50,000`

### 5.1 Smoking Gun: `tau_dense = max(4, log_t / 2)` Destroys `99%` Loss

At `src/internal/fountain/fountain_decoder.cpp:3036`, `tau_dense` equals **`7`** (`K = 16,384`) and **`8`** (`K = 65,536`). At `99%` loss, ~100 repair blocks arrive with `~163` (`K=16K`) or `~650` (`K=65K`) scattered repairs each — so **ALL ~100 blocks** are routed to `Regime B`, triggering 100 full `T`-row IFFTs + 100 `T`-row XOR accumulations (`> 60 s` single-core at `K = 50K/64K, S = 64 KiB`!).

### 5.2 Exact Mask-Geometry Cost Selector (Beats Any Fixed `tau_dense`)

Astra `#165` proved a crucial structural fact: at `T = 65,536, m = 650`, `650` **uniformly scattered** repairs cost **`349,486` pair units/block**, whereas `650` **prefix-packed** repairs cost **`68,299` pair units/block** (**`5.1×` difference** at identical `(T, m, work_tier)`!). Therefore, no closed-form scalar `tau_dense(T, k_s, tier)` is globally optimal across bursty vs random loss.

**Exact O(e_0) Cost Selector (preserving `dense_block_min_packets` as explicit override):**
1. For each occupied repair block $`b`$ with sorted local offset list $`U_b`$ ($`m_b = |U_b|`$):
   - Count occupied aligned radix-2 subtrees $`a_j(U_b)`$ at level $`j = 1 \dots t`$ in one $`O(m_b)`$ linear scan (adjacent `xor` bit-length between consecutive offsets $`u_i, u_{i+1}`$!).
   - Exact radix-2 stage pair count: $`W_D(U_b) = \sum_{j=1}^{t} 2^{j-1} a_j(U_b)`$, weighted by the exact stage tier from Theorem 1.0 ($`r = \lfloor \log_2(b \cdot T) \rfloor`$: stages $`0 \dots r-16`$ are `Tier32` weight `4`, next 8 are `Tier16` weight `2`, rest are `Tier8` weight `1`) PLUS `T` rows of XOR accumulation (`+T` weight when `blk > first_dense` or survivors present).
   - *(Note exact algebra preservation: routing block $`b`$ sparse simply uses sparse weight $`c_b^{-1}`$ instead of dense weight $`c_b^{-2}`$ where $`c_b = s_t(h_b)`$, yielding identical outputs.)*
2. Sort candidate blocks by descending **dense savings per repair** $`D_b / m_b`$ and evaluate the partition objective:
   $`\displaystyle \min_{S_{\text{dense}}} \left[ \sum_{b \in S_{\text{dense}}} D_b(U_b) \;+\; C_{\text{sparse}}\!\left(\sum_{b \notin S_{\text{dense}}} m_b\right) \;+\; \mathrm{finish\_cost} \right],`$
   where $`C_{\text{sparse}}(k)`$ prices the cheaper eligible direct (`C1`) or `SparsePayloadTree` (`C2`, $`N = \text{nextpow2}(k)`$ tree merge + `2N` pointwise `GF32` muls + final eval + workspace check) path.
3. **Homogeneous Sanity Benchmark:** On uniformly scattered blocks, the exact cost model crosses over at **`2.42%–3.125%` of $`T`$** (`423–520` at `T = 16,384`; `1,588–2,048` at `T = 65,536` — matching Carbon's clean sanity bound `T >> 5 = 3.125%`). This keeps 100% of `5%` and `50%` loss in `Regime B` (`K = 50,000, 5%` has `2,453 > 2,048`!), while routing **100% of `99%` loss (`~1%`) to pure `Regime C2`**!

| Metric (`99%` Loss) | `K = 16,384` (100 Scattered Blks) | `K = 65,536` (100 Scattered Blks) |
|---|---:|---:|
| Dense Regime B pair units (100 blocks) | `7.105 M` | `34.949 M` |
| Pure Regime C2 merge + pointwise + final eval | `3.153 M` (**`2.25×` fewer ops**) | `15.986 M` (**`2.19×` fewer ops**) |
| Dense 100-block XOR accumulation traffic (`S = 1408 B`) | **`6.92 GB` eliminated!** | **`27.68 GB` eliminated!** |
| Projected wall-clock speedup (`S = 1408 B` / `S = 64 KiB`) | **~`3×–6×`** / **~`10×`** | **~`3×–8×`** / **~`20×–65×`** (unblocks `64 KiB`!) |

### 5.3 Three `SparsePayloadTree` Multipliers (`src/internal/poly/poly_trees.cpp:1212, 1675`)

1. **Raise `max_leaf` from `1u` → `8u` (Recommended over `16u`!):**
   - For a leaf $`I`$ of $`d \le 8`$ roots, precompute the novel coefficients of $`B_i = A_I / (x \oplus r_i)`$ (monic of degree $`d - 1`$, so top coefficient is just $`\bigoplus_i w_i`$!) and emit $`N_j = \sum_i ([X_j] B_i) w_i`$ directly (`<= d(d-1)` row muls).
   - Cuts internal merge nodes **`8×`** (`16,228 -> 2,047` at `K=16K`; `64,888 -> 8,191` at `K=65K`, eliminating the bottom 3 recursion/memset levels = **~30%–35% faster**). By contrast, `max_leaf = 16` doubles direct `GF32` leaf muls (`449k -> 964k`).
   - **Mandatory Guard (Astra `#165`):** Update `SparsePayloadTree::valid()` (`poly_trees.hpp:313`) so a multi-root tree consisting of a single leaf (`k_s <= 8`) with `freq_pool == nullptr` is accepted as valid!
2. **Pure-Sparse `r_tree` Reuse (`locators.cpp:691`, `fountain_decoder.cpp:2297`):**
   - When `num_dense_blocks == 0` AND leaf cutoffs match (`8`), transfer/reuse the caller-owned `r_tree` built by `SwapRatioLocators` directly inside `SparsePayloadTree` instead of constructing an identical `GF32` tree twice! *(NEVER reuse in Hybrid B+C mode where `r_tree` contains dense roots not in `A_sp`.)*
3. **Zero-Upper-Half Merge Trap Warning (Astra `#165`):**
   - In `merge_sparse_rec`, zero-padded children `[P, 0]` produce two copies of `P` after the top forward butterfly, whose lower transforms run at **distinct shifts `0` and `omega_{N/2}`** — **NEVER copy the first half's final FFT evaluations into the second half!** Specializing the zero-fill / top stage saves only top-stage XOR/zero-fill traffic (`0` nontrivial muls); evaluate separately as low-priority traffic polish.

### 5.4 Non-Power-of-Two `K = 50,000` (`T = 65,536`)

- **Wire-Compatible Mode 1:** Keep the current prefix-pruned `T = 65,536` transform (`ifft_pruned(..., K, nullptr)`): exact prefix count is `429,520` vs `524,288` (`-18.08%` pairs before unary savings; high novel coefficients are genuinely nonzero and cannot be dropped without changing the wire code). Note `#162` already landed `MaskState` full-subtree R8/R4 dispatch in `kernels_avx2_gfni.cpp`, fixing the earlier slowdown where `K = 50,000` (`9.37 s`) lagged `K = 65,536` (`8.91 s`)! And Rank #1 (`1A` Tier-3 locator collapse) cuts `K = 50,000, S = 1408 B, 50%` decode from **`613.7 ms -> ~35–45 ms`**!

---

## Subproblem 6 — 512-bit & 256-bit Kernel Algorithmic Co-Design (Updated to On-Disk State)

### 6.1 Already Landed on Disk (Do NOT Duplicate!)

- **`#162` (`kernels_avx2_gfni.cpp`):** `MaskState` (`Empty`/`Partial`/`Full`) subtree classifier in `gfni_ifft_pruned_gf{8,16,32}`, 1-pass `gfni_copy_and_scale_gf{8,16,32}`, 2-col unrolled `gf8` matmul, `kL2Target = 512 KiB`, `ctz(g)` carry tables.
- **`#163` (`kernels_avx2.cpp`):** `kMatSrcBatch = 32` pre-packed L1d column tiling (`Mat16Entry` / `Mat32Col`) + hoisted twiddle prep + 1-pass `zero_hi` + `kL2Target = 512 KiB` (**zero remaining gain** from the `#154` `kSrcBatch = 32` proposal!).
- **`kernels_avx512_gfni.cpp` (in-flight by `simd-avx512`):** Already contains `gf32_r4_fwd_group` and `gf32_r4_inv_group` (staged `16 data + 9 LinTw32 + 5 temp = 30` ZMM schedule!).

### 6.2 Remaining High-ROI 256-bit Kernel Wins (`kernels_avx2_gfni.cpp`)

1. **GFNI Partial-Mask R8/R4 Leaf Fusion (`kernels_avx2_gfni.cpp:3221`):**  
   `#162` handles `Full` and `Empty` subtrees, leaving `Partial` 8-row (`GF8`) and 4-row (`GF16`) leaves to run 3 or 2 separate R2 passes (`6P` traffic). Loading only active rows, synthesizing zero registers for absent rows, and running the fused R8/R4 inverse butterfly cuts mixed-leaf traffic from **`6P -> <= 2P`** (exhaustively Python-verified by Astra across all `256` 8-row and `16` 4-row masks!).
2. **GFNI Cross-Slab Coefficient Panel Hoisting (`kernels_avx2_gfni.cpp:1513, 1724`):**  
   Currently `loc_make_tw16` / `loc_make_lin_tw32` panel packing sits inside the `sb` (`2048`/`1024 B`) plane-slab loop. Hoisting coefficient panel packing outside the `sb` loop eliminates **`15/16`** of prep overhead at `S = 65,536 B` (**~`1.10×`** on large-packet matmul; `0` change at `S = 1408 B`).

### 6.3 AVX-512 Verdict (Zen 5: 32 ZMMs, 48 KiB 12-Way 64-Set L1d, 1 MiB L2)

- **AVX-512 `PhiLCH32` Radix-4 (Already written in `kernels_avx512_gfni.cpp`):** Fits cleanly in `30/32` ZMMs (`16` data + `9` active `LinTw32` + `5` temps, `4 <= 12` L1d ways) with `2×` pass-bandwidth ratio on Tier-3 stages. **Important Stage-Tier Caveat (Theorem 1.0):** `blk = 1` (`h = 16`) has ONLY **1** genuine `Tier32` stage (`st = 0`), so R4 does not trigger on `blk = 1`; its benefit lands on **`blk >= 2`** (`50%` 2-block / `horizon = 1M` high-block Tier-3 streams where `2..16` stages are `Tier32`!). Keep it as landed, gated on `>= 2` adjacent `Tier32` stages.
- **AVX-512 `GF8` Radix-16 — SKIP / DO NOT IMPLEMENT (Low/Negative ROI):** Although 1 stripe mathematically fits in `16 data + 15 twiddles + 1 temp = 32` ZMMs (`tmp = gf_mul(y, w); x ^= tmp; y ^= x`), it (i) sacrifices Cheetah's 2-stripe R8 unrolling (starving dual 512-bit GFNI pipes), and (ii) accesses **16 simultaneous rows**, causing conflict misses in Zen 5's **12-way, 64-set L1d** whenever row stride separation hits 4 KiB (`64 / gcd(64, d*s/64)` = 1 set!).

---

## Deferred / Negative-ROI / Future Wire-Protocol Options

| Proposal | Verdict | Exact Reason |
|---|---|---|
| **AVX-512 `GF8` Radix-16** | **SKIP** | Sacrifices 2-stripe R8 ILP and triggers 16-row vs 12-way Zen 5 L1d conflict misses; `T = 256` is already L2-resident under 2-stripe R8. |
| **Bostan–Lecerf–Schost (BLS) Transposed Multipoint Eval** | **DEFER** | Novel-basis reversal $`\ne`$ monomial reversal; requires monomial conversion for only ~`1.2–1.5×` paper speedup. Revisit only if scattered scalar locators remain >10% of wall time *after* Ranks #1 & #2 land. |
| **Naive REF Backward-Taint Singleton Detection** | **REJECTED** | Disproved by `[1,1,1] + [0,1,1] -> [1,0,0]` cancellation counterexample. Use true committed RREF + read-only proportionality check (Rank #7). |
| **Unconditional `C >= 8` (`T >= 524K`) Cross-Coset Locators** | **REJECTED** | Quadratic $`D(D-1)`$ cross-FFTs (`240` at `C=8`, `992` at `C=16`) lose to `SubproductTree` with 3-log `gf32_mul_log`. Cap 1B at `C <= 4` and cost-gate on $`e_0`$. |
| **Future Wire-Protocol Option A: Theorem 5B In-Domain `[K, T)` Systematic RS for Non-Pow2 `K`** | **OPT-IN / v2 ONLY** | **Changes wire format** (not drop-in!). Emitting true degree-$`\lt K`$ systematic RS repairs on the $`T - K`$ unused `GF16` coordinates `[K, T)` (`15,536` slots at `K = 50,000`!) keeps `K = 50,000` **100% in single-block `GF(2^16)` Tier-2** up to **`31.1%` loss** (`4×–12×` faster!) with exact Swap-Ratio spillover ($`\lvert L_0\rvert  - \lvert R_{\text{out}}\rvert  = T - K`$) beyond `31.1%` (Python-verified bit-exact at `K=50, T=64`). |
| **Future Wire-Protocol Option B: `V_8` Super-Coset `StreamEncoder` Schedule (Carbon `#164`)** | **RESEARCH / OPT-IN** | Stepping 16 consecutive `batch_id`s across the 16 $`V_4`$-subcosets of a keyed $`V_8`$-coset reduces `StreamEncoder` rebuilds **`8×–10×`** at `W = 16,384` (zero decoder changes, same `RepairHeader`), **provided** Exp 1 confirms `+0` overhead stall rate remains acceptable with `B_p = 256` spans. |

---

## Independent Python Algebraic Verification Ledger

Every proposed identity and trap guard in this document was independently checked against the exact `tower.hpp` Artin–Schreier field (`0x11B`, `0x20`, `0x2000`, `kCantor8`, 32-bit `omega32`) with zero mismatches:

- **1A / 1B / Theorem 1.0:** Shifted `GF16` FWHT + `GF16` IFFT + top-down subfield-collapsed `GF32` FFT verified bit-exact for `blk = 1..0x00FFFFFF`, `omega32(0xFFFFFFFF) = 0x93939393`, `|U_b| < T` and `|U_b| == T`, and `C = 4` coset decomposition (`T = 262,144` model).
- **1C:** 2-block `27 -> 13` log-domain FWHT verified bit-exact for overlapping local offsets, `e_0 < T` and `e_0 == T`, mod `255` and `65535`.
- **1D:** 3-log `gf32_mul_log` verified across 2,000 random pairs + boundary pairs (`0, 1, 0xFFFF, 0x10000, 0xFFFFFFFF`), confirming `max_3log = 136,513 > 131,070` guard requirement.
- **3A / 3B / 3C:** Universal Flag Isomorphism `s_4(V_{4+r}) = V_r` verified for all $`r = 1..28`$; two-sided `V_4`-coset compressed Cauchy apply + full-coset scale absorption + `V_11` quotient tree + `A_comp(b_c)` exact cancellation verified bit-exact in both `GF16` and `GF32` on full & punctured cosets (`E = 19, 32, 128`), plus `0/0` shared-coset custom-header witness (`1/(omega_3 ^ omega_4) = 0x0d`).
- **4A / 4B:** Single-read weighted `Flat256` fold verified bit-exact across all chunk sizes $`G \in \{16, 32, 64, 128, 256\}`$ in both `GF16` and `GF32`; committed RREF + read-only tentative proportionality check + late-source pivot/nonpivot substitution verified across 25 random trials + exact cancellation & expiry witnesses.
- **5 / 6:** All 4 dense/sparse partition combos verified bit-exact; all `256` 8-row and `16` 4-row masked IFFT leaves verified exhaustively; Theorem 5B in-domain `[K, T)` + Swap-Ratio spillover verified bit-exact at `K = 50, T = 64`.
