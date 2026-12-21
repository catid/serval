# Chapter 4: Machine-Checked Lean 4 Formalization (`31` Proved Theorems)

[← Ch. 3: Multi-Tier Priority Streaming](11-serval-v2-uep-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Calibration, Limits & Bibliography →](08-calibration-references-and-map.md)

> [!NOTE]
> **What you'll learn in this chapter:** The complete **`31`-theorem** Lean 4 + Mathlib (`leanprover/lean4:v4.35.0-rc2`) formalization in **[`proofs/serval_v2_bounds/`](../../proofs/serval_v2_bounds/README.md)** — spanning constant-read rateless MDS impossibility (`8` theorems), degree-$`D`$ matrix-pencil rank lifting (`11` theorems), masked shifted-Cauchy trace-mismatch nonsingularity for `T32` and historical `T64` (`8` theorems), and unified Serval's **hybrid rolling + sticky-tail `GF(2^32)` Cauchy overflow** singularity & recovery theorems (`4` theorems), verified at compile time by `AxiomAudit.lean` (`0` `sorry` in the `Solution` proof closure, `31` statement-only theorem stubs in `Challenge.lean` per Palomar convention, `0` custom axioms, `0` `native_decide`).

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
| 4–7 | `rateless_mds_ceiling_k1024_m1144_d6`, `..._k4096_m4499_d5`, `..._k16384_m18054_d5`, `..._k65536_m74434_d5` | Exact $`+0`$-overhead ($`t = 0`$) integer ceilings (`2,003`, `6,556`, `26,626`, `123,871`) on four historical `PC6`/`PC5` stored-cell tuples. |
| 8 | `rateless_constant_read_mds_tight_witness` | Non-identity invertible $`\mathbb{F}_2`$ shear encoder $`\mathrm{enc}(x) = (x_0 + x_1, x_1) \ne \mathrm{id}`$ at $`(K, M, R, d, t) = (2, 2, 4, 1, 1)`$ attaining exact equality. |

---

## 4.2 Pillar 2 — Degree-$`D`$ Matrix Pencils & Historical `PC6`/`PC5` Block Models (`11` Theorems)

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
| 13–14 | `pc6_binary_pencil_48_deg64_nonsingular_iff`, `nonvacuous_pc6_...` | Binary $`\mathbb{F}_2`$ specialization ($`f \le 48, D = 64`$) and finite $`\mathbb{F}_{2^{64}}`$ ($`\lvert L \rvert = 2^{64}`$) witness. |
| 15–16 | `pc_two_stage_unique_recovery_iff`, `pc_singular_b_krylov_schedule_rank_and_recovery` | Two-stage $`\mathbb{F}_2`$ nullspace lifting (`IsPcBinaryNullspaceBasis`) and recursive block-upper-triangular `IsPcSingularBKrylovSchedule` rank/uniqueness certificates for historical `PC6`/`PC5` design models. |
| 17–19 | `pc6_k1024_latin67_...`, `pc5_k4096_latin87_...`, `pc5_k16384_triple80_...` | Total unique systematic encoding ($`\forall \mathrm{src}, \exists! D`$) and unique $`+0`$-overhead recovery across all `49` prefix-replacement schedules ($`0 \le r \le 48`$) for deterministic 3-bucket `Latin-67`, `Latin-87`, and `Triple-80` models. |

---

## 4.3 Pillar 3 — Masked Shifted-Cauchy Trace-Mismatch Nonsingularity (`8` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean).

For an $`e \times e`$ masked shifted-Cauchy matrix $`G_{i, j} = M_{i, j}(T + x_i + y_j)^{-1}`$ over $`[K(T) : K] = D \ge 2`$ with separately injective row and column label families `hx_inj`, `hy_inj` inside an additive subgroup $`W \subsetneq K`$ avoiding $`[X^{D - 1}]\mathrm{minpoly}_K(T)`$, clearing denominators yields $`P_M \in K[X]`$ with $`\det G \ne 0 \iff P_M(T) \ne 0`$, establishing nonsingularity whenever $`P_M \ne 0`$ with $`\deg P_M \lt D`$ or at critical degree $`\deg P_M = D`$ under trace mismatch:

```math
\deg P_M = D \;\land\; [X^{D - 1}] P_M \neq \big([X^D] P_M\big) \cdot \big([X^{D - 1}] \mathrm{minpoly}_K(T)\big) \;\implies\; \det G \neq 0.
```

| # | Lean Theorem (`ServalV2Bounds.*`) | Machine-Checked Statement |
|---:|:---|:---|
| 20–22 | `masked_shifted_cauchy_clearing_identity`, `..._of_lt_natDegree`, `..._of_trace_mismatch` | Denominator-clearing determinant identity, sub-degree ($`P_M \ne 0, \deg P_M \lt D`$) criterion, and critical-degree ($`\deg P_M = D`$) trace-mismatch criterion. |
| 23–24 | `t32_band_three_hole_cleared_poly`, `t32_causal_staircase_nonsingular` | Characteristic-2 monic degree-4 polynomial with cubic trace $`x_0 + x_2 + y_0 + y_2`$ on the tridiagonal 3-hole staircase, proving $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity across **all `30` monotone Hall-feasible causal staircase masks of shipped `T32`** ($`1 \le e \le 3, D = 4`$) under separately injective labels in $`W`$. |
| 25–26 | `t64_four_hole_critical_deg8_cleared_polys`, `..._nonsingular` | Exact $`([X^8]P, [X^7]P)`$ coefficient pairs proving nonsingularity across all `3` critical degree-8 four-hole masks of the historical `T64` ($`e = 4, D = 8`$) design model. |
| 27 | `nonvacuous_t32_and_t64_trace_mismatch` | Normal-basis $`\mathbb{F}_{2^8}`$ ($`\lvert K \rvert = 256`$) witnesses instantiating both $`D = 4`$ (`T32`) and $`D = 8`$ (historical `T64`). |

---

## 4.4 Pillar 4 — Hybrid Rolling + Sticky-Tail Cauchy Overflow (`4` Theorems)

File: [`proofs/serval_v2_bounds/ServalV2Bounds/HybridRollingCauchy.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/HybridRollingCauchy.lean).

Formalizes the algebraic design of unified Serval's General streaming engine ([Ch. 2 §2.2](09-serval-v2-streaming.md#22-equal-residue-r4-rank-bound-top-bit-gf232-cauchy-overflow--sticky-serval_tail)):

1. **Naive Mixed Rolling+Cauchy 2-Erasure Singularity (`naive_mixed_rolling_cauchy_two_erasure_singularity`, Theorem 28):** In characteristic 2 with $`x + y_0 \ne 0`$ and $`x + y_1 \ne 0`$, combining one rolling row $`(a, b)`$ with one Cauchy overflow row $`((x + y_0)^{-1}, (x + y_1)^{-1})`$ produces a singular $`2 \times 2`$ matrix if and only if the Möbius pole equation

```math
(a + b)\,x = a\,y_0 + b\,y_1
```

   holds. For any proper additive subgroup $`H \subsetneq L`$, coset shift $`\tau \notin H`$, $`r \in H`$, and distinct missing coordinates $`y_0 \ne y_1 \in H`$ ($`x = \tau + r`$), there exist nonzero distinct rolling weights $`a \ne b \in L^\times`$ and distinct 2-packet erasures $`d_1 \ne d_2`$ yielding identical mixed syndromes — together with pure kernel definitional reduction (`rfl`, `0` `native_decide`) of the concrete `0x11D` / `u^2 + u + 0x20` / `v^2 + v + 0x2000` $`\mathbb{F}_{2^{32}}`$ counterexample at $`s_0 = 4121`$, $`s_1 = 12791`$, $`x_{60} = \mathtt{0x8000003c}`$, $`a = \mathtt{0xc7d49780}`$, $`b = \mathtt{0x8ecb4d74}`$ (inverses $`c = \mathtt{0xc398e5b6}`$, $`d = \mathtt{0x9af17028}`$).
2. **Cleared-Denominator Nullvector Annihilation Ceiling (`mixed_rolling_nullvector_cauchy_bad_label_bound`, Theorem 29):** For any fixed nonzero right-nullvector $`z \in L^e`$ ($`z \ne 0`$) of prior rows and injective missing coordinates $`y_0, \dots, y_{e - 1} \in L`$, the cleared orthogonality polynomial

```math
P_z(X) = \sum_{j=0}^{e-1} z_j \prod_{k \ne j} (X + y_k) \in L[X]
```

   is nonzero of degree at most $`e - 1`$, proving that among Cauchy row labels $`x \in L`$ satisfying $`\forall j,\; x + y_j \ne 0`$ (such as the $`2^{31}`$ top-bit labels), at most $`e - 1`$ labels can fail to eliminate $`z`$.
3. **Sticky-Tail Transition Invariants & Conditional Window Uniqueness (`sticky_tail_frozen_cursor_cauchy_mds_recovery`, Theorem 30):** Proves (i) on `HybridStickyState`, an explicit $`m`$-step requested-tail burst (`hybridStickyTailBurst`) freezes `rolling_next`, advances `cauchy_next` by $`m`$, latches `tail_mode = true` when $`m \ge 1`$ so the next non-explicit `hybridEmitStep` emission also draws from Cauchy (and remains latched), and resets `tail_mode = false` on `hybridAddSourceStep`; (ii) every square $`e \times e`$ top-bit Cauchy matrix ($`\tau \notin H`$, injective `rowOff` and `srcCoord` in $`H`$) has nonzero denominators and $`\det \ne 0`$; and (iii) under injective `rowOff` and `srcCoord` in $`H`$, any two candidate windows $`u_1, u_2`$ of width $`w`$ that agree outside an erasure set $`\lvert E \rvert \le m`$ and produce matching Cauchy repair observations satisfy $`u_1 = u_2`$.
4. **Non-Vacuous $`\mathbb{F}_{2^{32}}`$ Witness (`nonvacuous_gf32_hybrid_rolling_cauchy_and_sticky_tail`, Theorem 31):** Constructs $`L = \mathbb{F}_{2^{32}}`$ ($`\lvert L \rvert = 2^{32}`$) with index-2 hyperplane $`H`$ ($`\lvert H \rvert = 2^{31}`$), $`\tau \notin H`$, `16` injective overflow row offsets, and `16,384` injective window coordinates simultaneously instantiating the 2-erasure mixed singularity ($`s_0 = 4121, s_1 = 12791`$) and conditional 16-erasure sticky-tail recovery.

---

## 4.5 Audit Architecture & Explicit Scope Boundaries

- **Compile-Time Meta-Level Audit (`AxiomAudit.lean`):** Verifies `31/31` definitional equality (`isDefEq`) between the statement-only stubs in `Challenge.lean` and the completed proofs in `Solution.lean`, manifest alignment with `comparator.json` and `formalization.yaml`, transitive axioms $`\subseteq \{\mathtt{propext}, \mathtt{Quot.sound}, \mathtt{Classical.choice}\}`$, and `0` `sorryAx` / `Lean.ofReduceBool` / `Lean.trustCompiler` anywhere in the `Solution` proof closure.
- **Explicit Scope Boundaries:**
  1. Pillars 1–2 (`RatelessMdsBound.lean`, `MatrixPencil.lean`) and Theorems 25–26 (`T64` critical degree-8 4-hole masks) formalize standalone algebraic bounds (which motivate dense $`\mathbb{F}_{2^{32}}`$ Cauchy overflow) and historical design models absent from the active unified C++ runtime (`Wirehair V3` handles block fountain coding).
  2. Pillar 3 (`T32` Theorems 23–24) proves $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity across all 30 monotone Hall-feasible causal $`e \le 3`$ staircases whenever the selected row and source labels are separately injective inside the trace-avoiding subgroup; binary $`\mathbb{F}_2`$ flag-marker rank and sentinel framing are enforced separately at runtime by `T32Decoder`'s joint preflight RREF ([Ch. 2 §2.4](09-serval-v2-streaming.md#24-automatic-67-byte-shifted-cauchy-tiny-framing-t32)).
  3. Pillar 4 (`HybridRollingCauchy.lean`) models the algebraic field equations and sticky-latch state transitions (`HybridStickyState`), complementing C++ differential fuzzing and CTest suites (`tests/test_frozen_window.cpp`, `tests/test_algebraic_theorems.cpp`).

---

[← Ch. 3: Multi-Tier Priority Streaming](11-serval-v2-uep-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Calibration, Limits & Bibliography →](08-calibration-references-and-map.md)
