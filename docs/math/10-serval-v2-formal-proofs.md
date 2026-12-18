# Chapter 10: Serval v2 Machine-Checked Lean 4 Formalization (27 Theorems)

[← Ch. 9: Serval v2 Streaming](09-serval-v2-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 11: Serval v2 UEP Streaming →](11-serval-v2-uep-streaming.md)

> [!NOTE]
> **What you'll learn in this chapter (§10.1–§10.4):** The complete 27-theorem Lean 4 formalization in **[proofs/serval_v2_bounds/](../../proofs/serval_v2_bounds/README.md)** (Lean + Mathlib `v4.35.0-rc2`, zero solution `sorry`s, standard axioms `propext`, `Quot.sound`, `Classical.choice`). Section **§10.3** (`ShiftedCauchy.lean`, 8 theorems) verifies the shifted-Cauchy trace-mismatch nonsingularity algebra behind `T32` ($`e \le 3`$) and critical `T64` ($`e = 4`$) staircase masks under explicit hypotheses (see §10.4 scope boundaries; `R4`/`M2-DEC` are not covered by Lean); Sections **§10.1–§10.2** (`RatelessMdsBound.lean` & `MatrixPencil.lean`, 19 theorems) are retained verbatim inside the standalone formal proof package.

---

## 10.1 Constant-Read Low-RAM Rateless MDS Impossibility (8 Theorems)

File: `proofs/serval_v2_bounds/ServalV2Bounds/RatelessMdsBound.lean`.

Why cannot constant-read low-RAM fountain profiles like `BLOCK_PC` / `BLOCK_P32` provide v1 Mode 1's unconditional billion-repair exact-MDS guarantee? Double-counting $`d`$-subsets of $`M`$ stored packet-sized cells against $`K`$-symbol recovery proves an exact combinatorial ceiling:

**Theorem 10.1 (Constant-Read Rateless MDS Impossibility).** *Any encoder (linear over an arbitrary field $`\mathbb{F}`$, or arbitrary/nonlinear over any finite alphabet $`\mathcal{A}`$ with $`\lvert\mathcal{A}\rvert \gt 1`$) storing $`M`$ packet-sized cells ($`1 \le K`$, $`K - 1 \le M`$) whose $`R`$ repair maps each read at most $`d`$ predetermined cells and guarantee exact $`K`$-symbol recovery from every $`(K + t)`$-subset of repairs must satisfy:*

```math
R \binom{K - 1}{d} \le (K + t - 1) \binom{M}{d}.
```

| # | Lean Declaration (`ServalV2Bounds.*`) | Result |
|---:|---|---|
| 1–2 | `rateless_constant_read_mds_bound`, `..._div_bound` | Arbitrary-field linear bound and integer floor-division ceiling ($`d \le K - 1`$). |
| 3 | `rateless_constant_read_nonlinear_mds_bound` | Information-theoretic finite-alphabet nonlinear generalization ($`\lvert\alpha\rvert \gt 1`$). |
| 4 | `rateless_mds_ceiling_k1024_m1144_d6` | Exact `+0` ($`t = 0`$) linear ceiling: $`K = 1024, M = 1144, d = 6 \implies R \le \mathbf{2{,}003}`$. |
| 5 | `rateless_mds_ceiling_k4096_m4499_d5` | Exact `+0` linear ceiling: $`K = 4096, M = 4499, d = 5 \implies R \le \mathbf{6{,}556}`$. |
| 6 | `rateless_mds_ceiling_k16384_m18054_d5` | Exact `+0` linear ceiling: $`K = 16384, M = 18054, d = 5 \implies R \le \mathbf{26{,}626}`$. |
| 7 | `rateless_mds_ceiling_k65536_m74434_d5` | Exact `+0` linear ceiling: $`K = 65536, M = 74434, d = 5 \implies R \le \mathbf{123{,}871}`$. |
| 8 | `rateless_constant_read_mds_tight_witness` | Equality-attaining binary $`\mathbb{F}_2`$ witness at $`(K, M, R, d, t) = (2, 2, 4, 1, 1)`$. |

---

## 10.2 Matrix-Pencil Rank & `PC6`/`PC5` Recovery (11 Theorems)

File: `proofs/serval_v2_bounds/ServalV2Bounds/MatrixPencil.lean`.

Whenever an $`m \times m`$ linear matrix pencil $`A + X B`$ over a base field $`F`$ is evaluated at an extension element $`\theta \in L`$ whose minimal polynomial has degree $`D \gt m`$, the degree-$`\le m`$ polynomial $`\det(A + X B) \in F[X]`$ cannot vanish at $`\theta`$ unless it is identically zero in $`F[X]`$:

```math
m \lt \deg(\mathrm{minpoly}_F(\theta)) \implies \Big(\det(A + \theta B) = 0 \iff \det(A + X B) = 0 \text{ in } F[X]\Big), \qquad f \lt \deg(\mathrm{minpoly}_F(\theta)) \implies \det(\theta I_f + T) \neq 0 \;\; \forall T \in F^{f \times f}.
```

| # | Lean Declaration (`ServalV2Bounds.*`) | Result |
|---:|---|---|
| 9–10 | `matrix_pencil_det_eq_zero_iff`, `..._of_irreducible` | Square pencil determinant equivalence over field extensions and nontrivial commutative $`F`$-algebras ($`m \lt D`$). |
| 11 | `rectangular_matrix_pencil_full_col_rank_iff` | Rectangular $`r \times f`$ full-column-rank preservation via maximal polynomial minors ($`f \lt D`$). |
| 12 | `krylov_reduced_pencil_det_ne_zero` | Unconditional nonsingularity $`\det(\theta I_f + T) \ne 0`$ for every $`T \in F^{f \times f}`$ when $`f \lt D`$. |
| 13–14 | `pc6_binary_pencil_48_deg64_nonsingular_iff`, `nonvacuous_pc6_...` | Binary $`\mathbb{F}_2`$ specialization ($`f \le 48, D = 64`$) and finite $`\mathbb{F}_{2^{64}}`$ ($`\lvert L \rvert = 2^{64}`$) non-vacuity witness. |
| 15 | `pc_two_stage_unique_recovery_iff` | Scalar-extension lifting of any binary Stage-1 nullspace basis $`G_{\mathrm{free}}`$ ($`f \le 48`$): triviality of the joint $`(H_{\mathrm{pre}}, P_{\mathrm{rx}}, A + \theta B)`$ kernel over $`L`$ iff $`(A G_{\mathrm{free}}) + X(B G_{\mathrm{free}})`$ has full column rank over $`\mathbb{F}_2[X]`$. |
| 16 | `pc_singular_b_krylov_schedule_rank_and_recovery` | Proves that any block-upper-triangular recursive singular-$`B'`$ + Krylov-core reduction certificate (`num_rec <= f`) guarantees full pencil rank and unique block recovery. |
| 17 | `pc6_k1024_latin67_repair_pencil_rank_and_recovery` | Explicit deterministic 3-bucket `Latin-67` (`PC6`, $`K=1024, s=72, h=48`$): unique systematic encoding + nonzero polynomial determinant & unique `+0` recovery across all 49 prefix-replacement schedules ($`0 \le r \le 48`$; both $`A G_{\mathrm{free}}`$ and $`B G_{\mathrm{free}}`$ individually singular at $`r = 48`$). |
| 18 | `pc5_k4096_latin87_repair_pencil_rank_and_recovery` | Explicit deterministic 3-bucket `Latin-87` (`PC5`, $`K=4096, s=355, h=48`$), same 49 prefix-replacement schedules. |
| 19 | `pc5_k16384_triple80_repair_pencil_rank_and_recovery` | Explicit deterministic 3-bucket `Triple-80` (`PC5`, $`K=16384, s=1622, h=48`$), same 49 prefix-replacement schedules. |

---

## 10.3 Shifted-Cauchy Trace Mismatch (8 Theorems)

File: `proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean`.

For an $`e \times e`$ masked shifted-Cauchy matrix $`G_{i, j} = M_{i, j} (T \oplus x_i \oplus y_j)^{-1}`$ over $`L / K`$ with $`[K(T) : K] = D \ge 2`$ and separately injective label families $`x, y`$ inside an additive subgroup $`W \lt K`$, clearing denominators produces the polynomial

```math
P_M(X) := \det\!\left[\frac{M_{i, j}}{X \oplus x_i \oplus y_j}\right] \prod_{M_{i, j} = 1} (X \oplus x_i \oplus y_j) \in K[X].
```

Whenever $`P_M \ne 0`$ and $`\deg P_M \lt D`$, $`P_M(T) \ne 0`$ immediately; at critical degree $`\deg P_M = D`$, $`P_M(T) \ne 0`$ holds whenever the sub-leading trace coefficient mismatches the minimal polynomial:

```math
[X^{D - 1}] P_M \neq \big([X^D] P_M\big) \cdot \big([X^{D - 1}] \mathrm{minpoly}_K(T)\big).
```

| # | Lean Declaration (`ServalV2Bounds.*`) | Result |
|---:|---|---|
| 20–22 | `masked_shifted_cauchy_clearing_identity`, `..._of_lt_natDegree`, `..._of_trace_mismatch` | Exact denominator-clearing identity, sub-degree nonsingularity, and critical-degree trace-mismatch nonsingularity. |
| 23–24 | `t32_band_three_hole_cleared_poly`, `t32_causal_staircase_nonsingular` | Char-2 monic degree-4 polynomial with cubic trace $`x_0 \oplus x_2 \oplus y_0 \oplus y_2`$ on the tridiagonal 3-hole staircase, proving nonsingularity across **all 30 `T32` causal staircase masks** ($`1 \le e \le 3`$, $`D = 4`$, $`[X^3]\mu_T \notin W`$). |
| 25–26 | `t64_four_hole_critical_deg8_cleared_polys`, `..._nonsingular` | Exact $`([X^8] P, [X^7] P)`$ pairs $`(1,\, x_0 \oplus x_2 \oplus y_1 \oplus y_3)`$, $`((x_1 \oplus x_2)(y_1 \oplus y_2),\, 0)`$, and $`(1,\, x_1 \oplus x_3 \oplus y_0 \oplus y_2)`$ proving nonsingularity for **all 3 critical degree-8 `T64` 4-hole masks** ($`e = 4`$, $`D = 8`$, $`[X^7]\mu_T \notin W`$). |
| 27 | `nonvacuous_t32_and_t64_trace_mismatch` | Normal-basis $`\mathbb{F}_{2^8}`$ ($`\lvert K \rvert = 256`$) non-vacuity witnesses for both $`D = 4`$ (`T32`) and $`D = 8`$ (`T64`). |

---

## 10.4 Verification Metadata & Explicit Scope Boundaries

- **Manifest & Trusted Core:** [`formalization.yaml`](../../proofs/serval_v2_bounds/formalization.yaml), [`Challenge.lean`](../../proofs/serval_v2_bounds/Challenge.lean), [`Solution.lean`](../../proofs/serval_v2_bounds/Solution.lean), and [`comparator.json`](../../proofs/serval_v2_bounds/comparator.json) match all **27** advertised theorems (`definition_names: []`, zero solution `sorry`s, standard axioms `propext`, `Quot.sound`, `Classical.choice`).
- **Explicit Scope Boundaries:**
  1. Theorems 17–19 prove total systematic encoding and 49 prescribed prefix-replacement schedules ($`0 \le r \le 48`$, erasing `0..r-1` and receiving `K..K+r-1`) for the explicit deterministic `Latin-67`/`Latin-87`/`Triple-80` constructions; they do **not** claim arbitrary-erasure MDS guarantees, production SipHash-2-4 PRF ensemble failure probabilities, or full C++ `BLOCK_P32` verification.
  2. Theorems 25–26 cover the **3 critical degree-8 `T64` four-hole masks**; the remaining 193 four-hole staircase masks (all of generic cleared degree $`\le 7`$) and concrete hexadecimal C++ constants lie outside the Lean enumeration.
  3. Body-equation nonsingularity does not imply binary flag-equation nonsingularity in `T32`/`T64` (§9.4).

---

[← Ch. 9: Serval v2 Streaming](09-serval-v2-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 11: Serval v2 UEP Streaming →](11-serval-v2-uep-streaming.md)
