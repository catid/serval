# Chapter 4: Machine-Checked Lean 4 Formalization (`29` Proved Theorems)

[← Ch. 3: Multi-Tier Priority Streaming](11-serval-v2-uep-streaming.md) · [**Chapter Index**](../../math_details.md) · [Visual Walkthrough](../../code_details.md) · [5-Min Overview & Guarantee Matrix](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Calibration, Limits & Bibliography →](08-calibration-references-and-map.md)

> [!NOTE]
> **What you'll learn in this chapter:** The complete **`29`-theorem** Lean 4 + Mathlib (`leanprover/lean4:v4.35.0-rc2`) formalization in **[`proofs/serval_v2_bounds/`](../../proofs/serval_v2_bounds/README.md)** — spanning constant-read rateless MDS impossibility (`8` theorems), masked shifted-Cauchy trace-mismatch nonsingularity for `T32` and historical `T64` (`8` theorems), historical `R4`/`R6` rolling-window structural rank ceilings & sticky-tail Cauchy overflow restoration (`4` theorems), sharp width-`128` 3-row byte priority coding, $`n \le 2^{m - 1}`$ projective involution optimality & promoted $`\mathbb{F}_{2^{32}}`$ scoped tail rank increments (`3` theorems), and `Serval 3.0.0` tiered pure-XOR CRT-bucket, odd-moment & $`\mathbb{F}_{2^{32}}`$ Cauchy bounds (`6` theorems), verified at compile time by `AxiomAudit.lean` (`0` `sorry` in the `Solution` proof closure, `29` statement-only stubs in `914`-line `Challenge.lean` per Palomar convention, `0` custom axioms, `0` `native_decide`).

---

## 4.1 Pillar 1 — Constant-Read Low-RAM Rateless MDS Impossibility (`8` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/RatelessMdsBound.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/RatelessMdsBound.lean).

For any encoder storing $`M`$ packet-sized state cells ($`1 \le K`$, $`K - 1 \le M`$) where each of $`R`$ repair symbols reads a fixed, non-adaptive cell subset `supp r` of size at most $`d`$ and every $`(K + t)`$-element subset of received repairs is injective on the $`K`$-symbol source message, double-counting proves:

```math
R \cdot \binom{K - 1}{d} \le (K + t - 1) \cdot \binom{M}{d}.
```

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 1–2 | `rateless_constant_read_mds_bound`, `..._div_bound` | Arbitrary-field linear double-counting inequality and explicit natural-number floor-division ceiling on $`R`$ ($`1 \le K, K - 1 \le M, d \le K - 1`$). |
| 3 | `rateless_constant_read_nonlinear_mds_bound` | Information-theoretic generalization to arbitrary (possibly nonlinear) encoders and repair maps over any finite alphabet $`\alpha`$ with $`\lvert\alpha\rvert \gt 1`$. |
| 4–7 | `rateless_mds_ceiling_k1024_m1144_d6`, `..._k4096_m4499_d5`, `..._k16384_m18054_d5`, `..._k65536_m74434_d5` | Exact $`+0`$-overhead ($`t = 0`$) integer ceilings (`2,003`, `6,556`, `26,626`, `123,871`) on four anchor stored-cell tuples. |
| 8 | `rateless_constant_read_mds_tight_witness` | Non-identity invertible $`\mathbb{F}_2`$ shear encoder $`\mathrm{enc}(x) = (x_0 + x_1, x_1) \ne \mathrm{id}`$ at $`(K, M, R, d, t) = (2, 2, 4, 1, 1)`$ attaining exact equality. |

---

## 4.2 Pillar 2 — Masked Shifted-Cauchy Trace-Mismatch Nonsingularity (`8` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean).

For an $`e \times e`$ masked shifted-Cauchy matrix $`G_{i, j} = M_{i, j}(T + x_i + y_j)^{-1}`$ over $`[K(T) : K] = D \ge 2`$ with separately injective row and column label families `hx_inj`, `hy_inj` inside an additive subgroup $`W \subsetneq K`$ avoiding $`[X^{D - 1}]\mathrm{minpoly}_K(T)`$, clearing denominators yields $`P_M \in K[X]`$ with $`\det G \ne 0 \iff P_M(T) \ne 0`$, establishing nonsingularity whenever $`P_M \ne 0`$ with $`\deg P_M \lt D`$ or at critical degree $`\deg P_M = D`$ under trace mismatch:

```math
\deg P_M = D \;\land\; [X^{D - 1}] P_M \neq \big([X^D] P_M\big) \cdot \big([X^{D - 1}] \mathrm{minpoly}_K(T)\big) \;\implies\; \det G \neq 0.
```

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 9–11 | `masked_shifted_cauchy_clearing_identity`, `..._of_lt_natDegree`, `..._of_trace_mismatch` | Denominator-clearing determinant identity, sub-degree ($`P_M \ne 0, \deg P_M \lt D`$) criterion, and critical-degree ($`\deg P_M = D`$) trace-mismatch criterion. |
| 12–13 | `t32_band_three_hole_cleared_poly`, `t32_causal_staircase_nonsingular` | Characteristic-2 monic degree-4 polynomial with cubic trace $`x_0 + x_2 + y_0 + y_2`$ on the tridiagonal 3-hole staircase, proving $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity across **all `30` monotone Hall-feasible causal staircase masks of shipped `T32`** ($`1 \le e \le 3, D = 4`$) under separately injective labels in $`W`$. |
| 14–15 | `t64_four_hole_critical_deg8_cleared_polys`, `..._nonsingular` | Exact $`([X^8]P, [X^7]P)`$ coefficient pairs proving nonsingularity across all `3` critical degree-8 four-hole masks of the historical `T64` ($`e = 4, D = 8`$) design model. |
| 16 | `nonvacuous_t32_and_t64_trace_mismatch` | Normal-basis $`\mathbb{F}_{2^8}`$ ($`\lvert K \rvert = 256`$) witnesses instantiating both $`D = 4`$ (`T32`) and $`D = 8`$ (historical `T64`). |

---

## 4.3 Pillar 3 — Specified `R4`/`R6` Rolling Rank Ceilings & Sticky-Tail Cauchy Overflow (`4` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/R4RollingBounds.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/R4RollingBounds.lean).

Formalizes the historical `v2` folded-DFT `r4_coeff` rolling-window law (`src/internal/v2_common/v2_primitives.cpp`) and the shared sticky-tail `topBitCauchyMatrix` overflow state machine ([Ch. 2 §2.2](09-serval-v2-streaming.md#22-crt-stopping-set--rank-bounds-top-bit-gf232-cauchy-overflow--sticky-serval_tail)):

```math
c_{r, s} = g^{(f_r \cdot (s \bmod 65535)) \bmod 65535} + \sum_{i \lt m} a_{r, i}\,\bigl(\mathrm{coord}(s \bmod W)\bigr)^i, \qquad f_r = f_{\mathrm{bank}}(\lfloor r / L \rfloor) + (r \bmod L)\cdot \frac{65535}{L},
```

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 17 | `r4_single_bank_equal_residue_rank_le` | Whenever $`L \mid 65535`$ and $`g^{65535} = 1`$, every single-bank ($`\lfloor r_i / L \rfloor = q`$) rolling submatrix on stride-$`L`$ erasures $`s_u = s_0 + u L`$ factors through an $`(m + 1)`$-column basis and satisfies $`\mathrm{rank}(M) \le m + 1`$ for every $`f_{\mathrm{bank}}`$ and $`a`$. |
| 18 | `r4_single_bank_admissible_schedule_singular` | On an explicit admissible causal streaming schedule of $`m + 2`$ in-window stride-$`L`$ erasures $`s_u = s_0 + u L \lt W`$ followed by $`m + 2`$ sequential non-tail `hybridEmitStep` emissions from bank $`q`$, `r4RollingMatrix` has $`\mathrm{rank}(M) \le m + 1`$, $`\det(M) = 0`$, and a nonzero right-nullvector $`M v = 0`$ for every $`a`$. |
| 19 | `r4_w2048_global_rolling_rank_lt_window` | At $`W = 2{,}048`$ ($`L = 85`$, `base_scale = 1`, $`B_{\mathrm{period}} = 24`$), global rolling rank across arbitrary repair ordinals $`r \in \mathbb{N}`$ is bounded by $`2040 + m`$ ($`\le 2044 \lt 2048`$ for `R4`, $`\le 2046 \lt 2048`$ for `R6`, forcing $`\det = 0`$ on every $`2048 \times 2048`$ rolling matrix for $`m \le 7`$). |
| 20 | `r4_cauchy_overflow_restores_full_rank` | Separates (a) `hybridStickyTailBurst` state-machine properties (`tail_mode = true` latched, `rolling_next` frozen, `cauchy_next` advanced by $`m + 2`$, `hybridAddSourceStep` preserving `rolling_next` while resetting `endpoint_rolling_emits = 0`, `cauchy_next = 0`, and `tail_mode = false`) from (b) full-rank Cauchy invertibility of $`(m + 2) \times (m + 2)`$ `topBitCauchyMatrix` ($`\tau \notin \mathrm{range}(\mathrm{algebraMap}\,K\,L_{\mathrm{ext}})`$, $`\det \ne 0`$, $`\mathrm{rank} = m + 2`$), paired with an $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ witness. |

---

## 4.4 Pillar 4 — Sharp Width-`128` Byte Priority Code, Involution Optimality & Promoted Scoped `GF(2^32)` Tail (`3` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/PriorityWidth128.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/PriorityWidth128.lean).

Provides purely symbolic (`0` `native_decide`) constructive, impossibility, and extension-field promotion theorems for 3-row (`2 ALL + 1 SCOPED`) priority erasure coding ([Ch. 3 §3.2](11-serval-v2-uep-streaming.md#32-finite-field-generator-families--lossless-gf28---gf232-promotion)):

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 21 | `priority_gf256_width128_admissible_minors_nonsingular` | Over any characteristic-2 field $`F`$ with additive subgroup $`H \le F`$, coset shift $`\tau \notin H`$, and injective $`y_j \in H`$ ($`z_j = (\tau + y_j)^{-1}`$; `HIGH` $`\mapsto (1, z_j, z_j^2)^{\mathsf{T}}`$, `LOW` $`\mapsto (1, z_j, 0)^{\mathsf{T}}`$), every $`k \times k`$ minor ($`k \le 3`$) satisfies $`\det \ne 0 \iff \mathtt{IsPriorityHallAdmissible}`$, instantiated over $`\mathbb{F}_{2^8}`$ ($`\lvert H \rvert = 128`$) across all $`2^{128}`$ priority masks in `PriorityWidth128Table`. |
| 22 | `priority_two_all_one_scoped_width_le_half_card` | Fixed-point-free projective-line involution on `Fin (2^(m - 1) + 1)` proving that over **any** finite field $`F`$ of cardinality $`2^m`$ ($`m \ge 2`$), **every** 3-row (`2 ALL + 1 SCOPED`) fixed-position generator satisfying Hall-admissible minor nonsingularity across dynamic priority masks satisfies $`n \le 2^{m - 1}`$ (width `128` over $`\mathbb{F}_{2^8}`$ is sharp). |
| 23 | `promoted_gf32_scoped_tail_row_rank_increment` | For any base-field ($`\mathbb{F}_{2^8}`$) repair matrix $`M_{\mathrm{prev}}`$, extension element $`\tau \in L`$ with $`\deg\mathrm{minpoly}_K(\tau) \ge 4`$, and nonzero base-field nullvector $`w`$ supported on $`\le 4`$ scoped unknowns with distinct coordinates, clearing denominators yields $`0 \ne P_w \in K[X]`$ of degree $`\le 3 \lt 4`$, proving $`r_{\mathrm{prom}} \cdot w_L \ne 0`$ and strict rank increment $`\mathrm{rank}(M_{\mathrm{aug}}) = \mathrm{rank}(M_L) + 1`$. |

---

## 4.5 Pillar 5 — Tiered Pure-XOR CRT-Bucket, Odd-Moment & `GF(2^32)` Cauchy Bounds (`6` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/CrtBucketBounds.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/CrtBucketBounds.lean).

Formalizes `Serval 3.0.0`'s shipped tiered pure-XOR Chinese Remainder Theorem (CRT) rolling-bucket + 4 odd-moment + $`\mathbb{F}_{2^{32}}`$ Cauchy overflow architecture ([Ch. 2 §2.1–§2.2](09-serval-v2-streaming.md#21-tiered-coprime-pure-xor-crt--4-odd-gf216-moments)):

```math
c_{r, s} = w_{r, 0}(s \bmod m_0) + w_{r, 1}(s \bmod m_1) + w_{r, 2}(s \bmod m_2) + \sum_{j=0}^{3} a_{r, j}\, y_s^{2j + 1}, \qquad (m_0, m_1, m_2) = (2k - 1, 2k, 2k + 1).
```

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 24 | `crt_tiered_triple_coprime_and_bijective` | Every centered triple $`(2k - 1, 2k, 2k + 1)`$ ($`k \ge 1`$, covering $`(7,8,9)`$, $`(15,16,17)`$, $`(63,64,65)`$, and $`(127,128,129)`$) is pairwise coprime and induces a CRT bijection on $`\mathrm{Fin}(m_0 m_1 m_2)`$ (`504`, `4,080`, `262,080`, `2,097,024` slots). |
| 25 | `crt_three_bank_rank_le_and_parity_fold` | Over any characteristic-2 field $`F`$, two cross-bank parity relations restrict every three-bank incidence matrix $`H`$ and weighted repair matrix $`W_{\mathrm{rep}} H`$ to $`\mathrm{rank} \le m_0 + m_1 + m_2 - 2`$, and folding terminal slots $`m_1 - 1, m_2 - 1`$ into Bank `0` preserves `crtBareCoeff` bit-identically across all $`s`$. |
| 26 | `crt_best4_kernel_singular_without_moments` | For every $`k \ge 1`$, the strictly increasing 4-packet configuration $`T_4(2k) = (0, k(2k - 1), k(2k + 1), 4k^2)`$ satisfies $`H \cdot (1, 1, 1, 1)^{\mathsf{T}} = 0`$ in characteristic `2`, forcing $`\det = 0`$ on every $`4 \times 4`$ bare-CRT matrix. |
| 27 | `crt_odd_functional_three_bank_nonzero_guard` | Any additive homomorphism $`\varphi : V \to K`$ into a nontrivial characteristic-2 ring $`K`$ satisfying $`\varphi(w_b(s \bmod m_b)) = 1`$ on all 3 banks yields $`\varphi(c) = 1 + 1 + 1 = 1 \ne 0`$ and hence $`c \ne 0`$. |
| 28 | `odd_power_moments_frobenius_trap_and_best4_cure` | Over characteristic `2`, every $`2^r`$-th even moment vanishes whenever $`\sum_{i \in S} y_i = 0`$, whereas for `4` distinct coordinates with $`y_0 + y_1 + y_2 + y_3 = 0`$, $`y_0^3 + y_1^3 + y_2^3 + y_3^3 = (y_0 + y_1)(y_0 + y_2)(y_1 + y_2) \ne 0`$. |
| 29 | `crt_odd_moments_cure_best4_and_gf32_cauchy_witness` | Combining three-bank CRT buckets with $`\{y_s^1, y_s^3, y_s^5, y_s^7\}`$ (`crtOddMom4Coeff`) restores $`\det \ne 0`$ and $`\mathrm{rank} = 4`$ on $`T_4(2k)`$ ($`k \ge 2`$), instantiated over $`\lvert K \rvert = 65536, \lvert L_{\mathrm{ext}} \rvert = 2^{32}`$ with `4,096` distinct nonzero $`\mathbb{F}_{2^{16}}`$ coordinates solving $`T_4(16)`$ on $`(15,16,17)`$ plus $`\det \ne 0`$ on every $`64 \times 64`$ $`\mathbb{F}_{2^{32}}`$ top-bit Cauchy submatrix. |

---

## 4.6 Audit Architecture & Explicit Scope Boundaries

- **Compile-Time Meta-Level Audit (`AxiomAudit.lean`):** Verifies `29/29` definitional equality (`isDefEq`) between the statement-only stubs in `Challenge.lean` (`914` lines $`\le 950`$) and the completed proofs in `Solution.lean`, `50` domain definitions `isDefEq`, manifest alignment with `comparator.json` and `formalization.yaml`, full theorem-body scan (`417` bodies across `7` project modules), transitive axioms $`\subseteq \{\mathtt{propext}, \mathtt{Quot.sound}, \mathtt{Classical.choice}\}`$, `0` `sorryAx` / `Lean.ofReduceBool` / `Lean.trustCompiler`, and `5/5` pillar witness validations.
- **Explicit Scope Boundaries:**
  1. Pillar 1 (`RatelessMdsBound.lean`), Theorems 14–15 (`T64` critical degree-8 4-hole masks), and Theorems 17–19 (historical `v2` folded-DFT `r4_coeff` ceilings) formalize standalone algebraic bounds and historical design models; `Wirehair V3` handles block fountain coding, while `Serval 3.0.0` ships Pillar 5's tiered pure-XOR CRT + 4 odd-moment law paired with Theorem 20's sticky-tail top-bit Cauchy overflow state machine.
  2. Pillar 2 (`T32` Theorems 12–13) proves $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity across all `30` monotone Hall-feasible causal $`e \le 3`$ staircases under separately injective labels inside the trace-avoiding subgroup; binary $`\mathbb{F}_2`$ flag-marker rank and sentinel framing are enforced jointly at runtime by `T32Decoder`'s preflight RREF ([Ch. 2 §2.4](09-serval-v2-streaming.md#24-automatic-67-byte-shifted-cauchy-tiny-framing-t32)).
  3. Pillars 4–5 (`PriorityWidth128.lean`, `CrtBucketBounds.lean`) and Theorem 20 formalize shipped `PriorityWidth128Table`, scoped $`\mathbb{F}_{2^{32}}`$ tail promotion, tiered CRT + odd-moment rolling generators (`v3_crt_tier_for_w`, `v3_eval_coeff16`), and top-bit Cauchy overflow (`cauchy_coeff_gf32`), subject to explicit finite-window boundaries: Theorem 20 and Theorem 29 model top-bit Cauchy overflow via subfield-disjoint shift $`\tau \notin \mathrm{range}(\mathrm{algebraMap}\,K\,L_{\mathrm{ext}})`$ over $`K = \mathbb{F}_{2^{16}}`$ ($`s \lt 65{,}536`$), whereas runtime `cauchy_coeff_gf32` separates 31-bit source coordinates $`y_s = s \mathbin{\&} \mathtt{0x7FFFFFFF}`$ from top-bit row coordinates $`\mathtt{0x80000000} \mid k`$ across any $`2^{31}`$-packet cycle (and shipped `serval_c.cpp` persists `cauchy_cursor` modulo $`2^{31}`$ across `add_source`, resetting per-endpoint `endpoint_cauchy_emits = 0`); in `CrtBucketBounds.lean`, Theorem 25 certifies lossless $`(M - 2)`$-slot parity folding algebraically while runtime stores un-folded `24, 48, 192, 384` cache-aligned slots for `O(1)` direct indexing, and Theorem 27 certifies the 3-bank odd-functional nonzero guard whenever all three strided taps hit ($`\varphi(c_{\mathrm{CRT}}) = 1`$).

---

[← Ch. 3: Multi-Tier Priority Streaming](11-serval-v2-uep-streaming.md) · [**Chapter Index**](../../math_details.md) · [Visual Walkthrough](../../code_details.md) · [5-Min Overview & Guarantee Matrix](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Calibration, Limits & Bibliography →](08-calibration-references-and-map.md)
