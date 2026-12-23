# Chapter 4: Machine-Checked Lean 4 Formalization (`29` Proved Theorems)

[← Ch. 3: Multi-Tier Priority Streaming](11-serval-v2-uep-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Calibration, Limits & Bibliography →](08-calibration-references-and-map.md)

> [!NOTE]
> **What you'll learn in this chapter:** The complete **`29`-theorem** Lean 4 + Mathlib (`leanprover/lean4:v4.35.0-rc2`) formalization in **[`proofs/serval_v2_bounds/`](../../proofs/serval_v2_bounds/README.md)** — spanning constant-read rateless MDS impossibility (`8` theorems), degree-$`D`$ matrix-pencil rank lifting (`6` theorems), masked shifted-Cauchy trace-mismatch nonsingularity for `T32` and historical `T64` (`8` theorems), specified `R4`/`R6` rolling-window structural rank ceilings & sticky-tail Cauchy overflow restoration (`4` theorems), and sharp width-`128` 3-row byte priority coding, unconditional $`n \le 2^{m - 1}`$ projective involution optimality & promoted $`\mathbb{F}_{2^{32}}`$ scoped tail rank increments (`3` theorems), verified at compile time by `AxiomAudit.lean` (`0` `sorry` in the `Solution` proof closure, `29` statement-only theorem stubs in `832`-line `Challenge.lean` per Palomar convention, `0` custom axioms, `0` `native_decide`).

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

## 4.2 Pillar 2 — Degree-$`D`$ Matrix Pencils & Binary Degree-`64` Specialization (`6` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/MatrixPencil.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/MatrixPencil.lean).

Evaluating an $`m \times m`$ matrix pencil $`A + X B`$ over $`F`$ at an element $`\theta \in L`$ of minimal-polynomial degree $`D \gt m`$ in a field extension $`L / F`$ (or at a root $`\theta`$ in any nontrivial commutative $`F`$-algebra $`L`$ of an irreducible polynomial $`p \in F[X]`$ with $`m \lt \deg p`$) satisfies:

```math
m \lt D \implies \big(\det(A + \theta B) = 0 \iff \det(A + X B) = 0 \text{ in } F[X]\big), \qquad
f \lt \deg p \implies \det(\theta I_f + T) \neq 0 \;\; \forall T \in F^{f \times f}.
```

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 9–10 | `matrix_pencil_det_eq_zero_iff`, `..._of_irreducible` | Square pencil determinant non-vanishing equivalence over field extensions and nontrivial commutative $`F`$-algebras ($`m \lt D`$). |
| 11 | `rectangular_matrix_pencil_full_col_rank_iff` | Rectangular $`r \times f`$ column injectivity equivalence to a nonzero $`f \times f`$ polynomial minor in $`F[X]`$ ($`f \lt \deg\mathrm{minpoly}_F(\theta)`$). |
| 12 | `krylov_reduced_pencil_det_ne_zero` | Unconditional nonsingularity of every Krylov companion core $`\theta I_f + T`$ when $`\theta`$ is a root of irreducible $`p \in F[X]`$ with $`f \lt \deg p`$. |
| 13–14 | `pc6_binary_pencil_48_deg64_nonsingular_iff`, `nonvacuous_pc6_binary_pencil_48_deg64` | Binary $`\mathbb{F}_2`$ specialization ($`f \le 48, D = 64`$) and explicit finite $`\mathbb{F}_{2^{64}}`$ ($`\lvert L \rvert = 2^{64}`$) primitive-element witness. |

---

## 4.3 Pillar 3 — Masked Shifted-Cauchy Trace-Mismatch Nonsingularity (`8` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean).

For an $`e \times e`$ masked shifted-Cauchy matrix $`G_{i, j} = M_{i, j}(T + x_i + y_j)^{-1}`$ over $`[K(T) : K] = D \ge 2`$ with separately injective row and column label families `hx_inj`, `hy_inj` inside an additive subgroup $`W \subsetneq K`$ avoiding $`[X^{D - 1}]\mathrm{minpoly}_K(T)`$, clearing denominators yields $`P_M \in K[X]`$ with $`\det G \ne 0 \iff P_M(T) \ne 0`$, establishing nonsingularity whenever $`P_M \ne 0`$ with $`\deg P_M \lt D`$ or at critical degree $`\deg P_M = D`$ under trace mismatch:

```math
\deg P_M = D \;\land\; [X^{D - 1}] P_M \neq \big([X^D] P_M\big) \cdot \big([X^{D - 1}] \mathrm{minpoly}_K(T)\big) \;\implies\; \det G \neq 0.
```

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 15–17 | `masked_shifted_cauchy_clearing_identity`, `..._of_lt_natDegree`, `..._of_trace_mismatch` | Denominator-clearing determinant identity, sub-degree ($`P_M \ne 0, \deg P_M \lt D`$) criterion, and critical-degree ($`\deg P_M = D`$) trace-mismatch criterion. |
| 18–19 | `t32_band_three_hole_cleared_poly`, `t32_causal_staircase_nonsingular` | Characteristic-2 monic degree-4 polynomial with cubic trace $`x_0 + x_2 + y_0 + y_2`$ on the tridiagonal 3-hole staircase, proving $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity across **all `30` monotone Hall-feasible causal staircase masks of shipped `T32`** ($`1 \le e \le 3, D = 4`$) under separately injective labels in $`W`$. |
| 20–21 | `t64_four_hole_critical_deg8_cleared_polys`, `..._nonsingular` | Exact $`([X^8]P, [X^7]P)`$ coefficient pairs proving nonsingularity across all `3` critical degree-8 four-hole masks of the historical `T64` ($`e = 4, D = 8`$) design model. |
| 22 | `nonvacuous_t32_and_t64_trace_mismatch` | Normal-basis $`\mathbb{F}_{2^8}`$ ($`\lvert K \rvert = 256`$) witnesses instantiating both $`D = 4`$ (`T32`) and $`D = 8`$ (historical `T64`). |

---

## 4.4 Pillar 4 — Specified `R4`/`R6` Rolling Rank Ceilings & Sticky-Tail Cauchy Overflow (`4` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/R4RollingBounds.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/R4RollingBounds.lean).

Directly formalizes Serval's specified `R4`/`R6` rolling-window coefficient rule (`src/internal/v2_common/v2_primitives.cpp:411-496`, [Ch. 2 §2.1–§2.2](09-serval-v2-streaming.md#21-rolling-r4-folded-odd-dft--horner-shifted-moments)):

```math
c_{r, s} = g^{(f_r \cdot (s \bmod 65535)) \bmod 65535} + \sum_{i \lt m} a_{r, i}\,\bigl(\mathrm{coord}(s \bmod W)\bigr)^i, \qquad f_r = f_{\mathrm{bank}}(\lfloor r / L \rfloor) + (r \bmod L)\cdot \frac{65535}{L},
```

proving structural rank ceilings that hold universally for **every** PRF seed, bank base-frequency map $`f_{\mathrm{bank}}`$, and moment matrix $`a_{r, i}`$:

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 23 | `r4_single_bank_equal_residue_rank_le` | Whenever $`L \mid 65535`$ and $`g^{65535} = 1`$, every single-bank ($`\lfloor r_i / L \rfloor = q`$) rolling submatrix on stride-$`L`$ erasures $`s_u = s_0 + u L`$ factors through an $`(m + 1)`$-column basis and satisfies $`\mathrm{rank}(M) \le m + 1`$ for every $`f_{\mathrm{bank}}`$ and $`a`$. |
| 24 | `r4_single_bank_admissible_schedule_singular` | On an explicit admissible causal streaming schedule of $`m + 2`$ in-window stride-$`L`$ erasures $`s_u = s_0 + u L \lt W`$ followed by $`m + 2`$ sequential non-tail `hybridEmitStep` emissions from bank $`q`$, `r4RollingMatrix` has $`\mathrm{rank}(M) \le m + 1`$, $`\det(M) = 0`$, and a nonzero right-nullvector $`M v = 0`$ for every $`a`$. |
| 25 | `r4_w2048_global_rolling_rank_lt_window` | At $`W = 2{,}048`$ ($`L = 85`$, `base_scale = 1`, $`B_{\mathrm{period}} = 24`$), global rolling rank across arbitrary repair ordinals $`r \in \mathbb{N}`$ is bounded by $`2040 + m`$ ($`\le 2044 \lt 2048`$ for `R4`, $`\le 2046 \lt 2048`$ for `R6`, forcing $`\det = 0`$ on every $`2048 \times 2048`$ rolling matrix for $`m \le 7`$). |
| 26 | `r4_cauchy_overflow_restores_full_rank` | Latching `hybridStickyTailBurst` freezes `rolling_next`, advances `cauchy_next`, and for $`\tau \notin \mathrm{range}(\mathrm{algebraMap}\,K\,L_{\mathrm{ext}})`$ produces an $`(m + 2) \times (m + 2)`$ `topBitCauchyMatrix` with nonzero denominators, $`\det \ne 0`$, and full $`\mathrm{rank} = m + 2`$, paired with a concrete $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ witness at $`W = 2048, L = 85, m = 4`$. |

---

## 4.5 Pillar 5 — Sharp Width-`128` Byte Priority Code, Involution Optimality & Promoted Scoped `GF(2^32)` Tail (`3` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/PriorityWidth128.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/PriorityWidth128.lean).

Provides purely symbolic (`0` `native_decide`) constructive, impossibility, and extension-field promotion theorems for 3-row (`2 ALL + 1 SCOPED`) priority erasure coding ([Ch. 3 §3.2](11-serval-v2-uep-streaming.md#32-finite-field-generator-families--lossless-gf28---gf232-promotion)):

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 27 | `priority_gf256_width128_admissible_minors_nonsingular` | Over any characteristic-2 field $`F`$ with additive subgroup $`H \le F`$, coset shift $`\tau \notin H`$, and injective $`y_j \in H`$ ($`z_j = (\tau + y_j)^{-1}`$; `HIGH` $`\mapsto (1, z_j, z_j^2)^{\mathsf{T}}`$, `LOW` $`\mapsto (1, z_j, 0)^{\mathsf{T}}`$), every $`k \times k`$ minor ($`k \le 3`$) satisfies $`\det \ne 0 \iff \mathtt{IsPriorityHallAdmissible}`$, instantiated over $`\mathbb{F}_{2^8}`$ ($`\lvert H \rvert = 128`$) across all $`2^{128}`$ priority masks. |
| 28 | `priority_two_all_one_scoped_width_le_half_card` | Fixed-point-free projective-line involution on `Fin (2^(m - 1) + 1)` proving that over **any** finite field $`F`$ of cardinality $`2^m`$ ($`m \ge 2`$), **every** 3-row (`2 ALL + 1 SCOPED`) fixed-position generator satisfying Hall-admissible minor nonsingularity across dynamic priority masks satisfies $`n \le 2^{m - 1}`$ (making width `128` over $`\mathbb{F}_{2^8}`$ unconditionally sharp). |
| 29 | `promoted_gf32_scoped_tail_row_rank_increment` | For any base-field ($`\mathbb{F}_{2^8}`$) repair matrix $`M_{\mathrm{prev}}`$, extension element $`\tau \in L`$ with $`\deg\mathrm{minpoly}_K(\tau) \ge 4`$, and nonzero base-field nullvector $`w`$ supported on $`\le 4`$ scoped unknowns with distinct coordinates, clearing denominators yields $`0 \ne P_w \in K[X]`$ of degree $`\le 3 \lt 4`$, proving $`r_{\mathrm{prom}} \cdot w_L \ne 0`$ and strict rank increment $`\mathrm{rank}(M_{\mathrm{aug}}) = \mathrm{rank}(M_L) + 1`$. |

---

## 4.6 Audit Architecture & Explicit Scope Boundaries

- **Compile-Time Meta-Level Audit (`AxiomAudit.lean`):** Verifies `29/29` definitional equality (`isDefEq`) between the statement-only stubs in `Challenge.lean` (`832` lines $`\le 950`$) and the completed proofs in `Solution.lean`, `45` domain definitions `isDefEq`, manifest alignment with `comparator.json` and `formalization.yaml`, full theorem-body scan (`359` bodies), transitive axioms $`\subseteq \{\mathtt{propext}, \mathtt{Quot.sound}, \mathtt{Classical.choice}\}`$, `0` `sorryAx` / `Lean.ofReduceBool` / `Lean.trustCompiler`, and `5/5` pillar witness validations.
- **Explicit Scope Boundaries:**
  1. Pillars 1–2 (`RatelessMdsBound.lean`, `MatrixPencil.lean`) and Theorems 20–21 (`T64` critical degree-8 4-hole masks) formalize standalone algebraic bounds and historical design models absent from the active unified C++ runtime (`Wirehair V3` handles block fountain coding).
  2. Pillar 3 (`T32` Theorems 18–19) proves $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity across all `30` monotone Hall-feasible causal $`e \le 3`$ staircases under separately injective labels inside the trace-avoiding subgroup; binary $`\mathbb{F}_2`$ flag-marker rank and sentinel framing are enforced jointly at runtime by `T32Decoder`'s preflight RREF ([Ch. 2 §2.4](09-serval-v2-streaming.md#24-automatic-67-byte-shifted-cauchy-tiny-framing-t32)).
  3. Pillars 4–5 (`R4RollingBounds.lean`, `PriorityWidth128.lean`) formalize Serval's specified `r4_coeff` rolling generator, sticky-tail Cauchy overflow rank restoration, sharp 3-row byte priority width bound ($`n \le 128`$), and scoped $`\mathbb{F}_{2^{32}}`$ tail promotion (`uep_stream.cpp`), subject to explicit finite-window modeling boundaries: in `R4RollingBounds.lean`, Theorem 24 certifies the single-bank stride-$`L`$ singularity on $`s_0 + u L \lt W`$ (`hybridAddSourceStep` abstracts one frozen-to-advancing endpoint transition) and Theorem 26 models top-bit Cauchy overflow via subfield-disjoint shift $`\tau \notin \mathrm{range}(\mathrm{algebraMap}\,K\,L_{\mathrm{ext}})`$ with source coordinates in $`K = \mathbb{F}_{2^{16}}`$ ($`s \lt 65{,}536`$), whereas runtime `cauchy_coeff_gf32` separates 31-bit source coordinates $`y_s = s \mathbin{\&} \mathtt{0x7FFFFFFF}`$ from top-bit row coordinates $`X_r = \mathtt{0x80000000} \mid \dots`$ across any $`2^{31}`$-packet cycle; in `PriorityWidth128.lean`, Theorem 29 proves unconditional zero-collision rank increment when active scoped unknowns share upper sequence prefix `s >> 8` (base-field coordinates $`y_j \in \mathbb{F}_{2^8} \hookrightarrow \mathbb{F}_{2^{32}}`$, $`\deg P_w \le 3 \lt 4 = \deg\mathrm{minpoly}_K(\tau)`$), while across `256`-packet boundaries ($`y_s \notin \mathbb{F}_{2^8}`$) $`0 \ne P_w \in \mathbb{F}_{2^{32}}[X]`$ of degree $`\le 3`$ vanishes on at most `3` of $`2^{31}`$ top-bit ordinals ($`\le 3 / 2^{31} \approx 1.4 \times 10^{-9}`$).

---

[← Ch. 3: Multi-Tier Priority Streaming](11-serval-v2-uep-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Calibration, Limits & Bibliography →](08-calibration-references-and-map.md)
