# Serval Streaming Erasure-Coding Bounds & Nonsingularity Proofs (`ServalV2Bounds`)

Machine-checked **Lean 4** (`leanprover/lean4:v4.35.0-rc2` + **Mathlib**) formalization of **`31` machine-checked theorems** across four algebraic and combinatorial pillars developed alongside [**Serval (`catid/serval`)**](https://github.com/catid/serval), a unified causal sliding-window streaming erasure-coding library, and prepared for submission to the [Palomar Registry](https://palomar-registry.org/) via [https://submit.palomar-registry.org/](https://submit.palomar-registry.org/).

## Mathematical Scope, Hypotheses & Design-Model Correspondence

### Pillar 1 — Constant-Read Low-RAM Rateless MDS Impossibility (`ServalV2Bounds/RatelessMdsBound.lean`, `8` theorems)

For any code storing $`M`$ packet-sized state cells ($`1 \le K`$, $`K - 1 \le M`$) where each of $`R`$ emitted repair symbols reads a **fixed, non-adaptive** cell subset `supp r` of cardinality at most $`d`$ and **every $`(K + t)`$-element subset** of received repair symbols is injective on the $`K`$-symbol source message, double-counting proves

```math
R \cdot \binom{K - 1}{d} \le (K + t - 1) \cdot \binom{M}{d}
```

for both linear encoders/repair functionals over arbitrary fields $`F`$ (`rateless_constant_read_mds_bound`) and arbitrary (possibly nonlinear) encoders/repair maps over any finite alphabet $`\alpha`$ with $`\lvert\alpha\rvert \gt 1`$ (`rateless_constant_read_nonlinear_mds_bound`). For linear codes with $`d \le K - 1`$, `rateless_constant_read_mds_div_bound` derives the explicit natural-number floor-division ceiling on $`R`$ (the same integer division bound follows arithmetically from the nonlinear inequality whenever $`d \le K - 1`$), yielding exact $`+0`$-overhead ($`t = 0`$) integer ceilings (`2003`, `6556`, `26626`, `123871`) on four historical `PC6`/`PC5` stored-cell anchor parameter tuples, while `rateless_constant_read_mds_tight_witness` exhibits a **non-identity** invertible $`\mathbb{F}_2`$ shear encoder ($`\mathrm{enc}(x) = (x_0 + x_1, x_1) \ne \mathrm{id}`$) with $`K = 2, M = 2, R = 4 \gt M, d = 1, t = 1`$ attaining exact equality.

### Pillar 2 — Degree-$`D`$ Matrix-Pencil Non-Vanishing & Historical `PC6`/`PC5` Block-Pencil Models (`ServalV2Bounds/MatrixPencil.lean`, `11` theorems)

Evaluating an $`m \times m`$ matrix pencil $`A + X B`$ over $`F`$ at an algebraic element $`\theta \in L`$ of minimal-polynomial degree $`D \gt m`$ in a field extension $`L / F`$ (`matrix_pencil_det_eq_zero_iff`), or at a root $`\theta`$ in any nontrivial commutative $`F`$-algebra $`L`$ of an irreducible polynomial $`p \in F[X]`$ with $`m \lt \deg p`$ (`matrix_pencil_det_eq_zero_iff_of_irreducible`), satisfies

```math
\det(A + \theta B) = 0 \iff \det(A + X B) = 0 \quad \text{in } F[X].
```

Over field extensions $`L / F`$, rectangular $`r \times f`$ column injectivity of $`A' + \theta B'`$ is equivalent to existence of a nonzero $`f \times f`$ polynomial minor in $`F[X]`$ whenever $`f \lt \deg \mathrm{minpoly}_F(\theta)`$ (`rectangular_matrix_pencil_full_col_rank_iff`), and every Krylov companion core $`\theta I_f + T`$ is nonsingular when $`\theta`$ is a root of an irreducible $`p \in F[X]`$ with $`f \lt \deg p`$ (`krylov_reduced_pencil_det_ne_zero`). Specializing to historical `PC6`/`PC5` binary block-pencil design models (absent from the active unified streaming C++ runtime), given a genuine Stage-1 $`\mathbb{F}_2`$ sparse-nullspace basis $`G_{\mathrm{free}} \in \mathbb{F}_2^{n \times f}`$ (`IsPcBinaryNullspaceBasis`, $`f \le 48`$) and a root $`\theta \in L`$ of an irreducible degree-`64` polynomial $`p \in \mathbb{F}_2[X]`$, `pc_two_stage_unique_recovery_iff` proves equivalence between triviality of the joint homogeneous kernel over $`L`$ and full $`\mathbb{F}_2[X]`$ column rank of $`(A G_{\mathrm{free}}) + X (B G_{\mathrm{free}})`$ (implying conditional pairwise codeword and source uniqueness $`D_1 = D_2 \land \mathrm{src}_1 = \mathrm{src}_2`$ on consistent observations), while `pc_singular_b_krylov_schedule_rank_and_recovery` certifies that nonzero maximal $`\mathbb{F}_2[X]`$ minor and conditional pairwise uniqueness under `IsPcBinaryNullspaceBasis` from any invertible block-upper-triangular reduction certificate `IsPcSingularBKrylovSchedule` (`L_sel`, $`R_{\mathrm{col}} \in \mathrm{GL}_f(\mathbb{F}_2)`$, $`\mathrm{num\_rec} \le f`$ degree-0 $`A`$-pivots above invertible $`B_{\mathrm{core}}`$, modeling the historical `compile_pencil_schedule` output shape). Complementing those conditional theorems, three explicit deterministic 3-bucket constructions — 2D Latin-67 (`PC6`, $`K = 1024`$), 2D Latin-87 (`PC5`, $`K = 4096`$), and 3D Triple-80 (`PC5`, $`K = 16384`$) — prove **total unique systematic encoding** ($`\forall \mathrm{src}, \exists! D`$) and nonzero repair-pencil determinant with unique $`+0`$-overhead recovery across all `49` prescribed prefix-replacement schedules ($`0 \le r \le 48`$).

### Pillar 3 — Masked Shifted-Cauchy Cleared-Determinant & Trace-Mismatch Nonsingularity (`ServalV2Bounds/ShiftedCauchy.lean`, `8` theorems)

Clears denominators in masked shifted-Cauchy matrices $`G_{i,j} = (T + x_i + y_j)^{-1}`$ ($`M_{i,j} = \mathrm{true}`$) over field extensions $`[K(T) : K] = D \ge 2`$ to obtain $`P_M \in K[X]`$ with $`\det G \ne 0 \iff P_M(T) \ne 0`$, establishes both the sub-degree ($`P_M \ne 0`$, $`\deg P_M \lt D`$) and critical-degree ($`\deg P_M = D`$) trace-mismatch criteria, and proves characteristic-2 body-matrix nonsingularity across all `30` causal sliding-window staircase masks of shipped streaming mode `T32` ($`1 \le e \le 3`$, $`D = 4`$) and all `3` critical degree-8 four-hole causal masks of the historical `T64` ($`e = 4`$, $`D = 8`$) design model whenever **separately injective** row and column label families $`x, y`$ lie in an additive subgroup $`W \subsetneq K`$ avoiding $`(\mathrm{minpoly}_K T).\mathrm{coeff}(D - 1)`$, backed by normal-basis finite-field witnesses over $`\mathbb{F}_{2^8}`$.

### Pillar 4 — Hybrid Rolling + Sticky-Tail Cauchy Overflow Singularity & Conditional Window Recovery (`ServalV2Bounds/HybridRollingCauchy.lean`, `4` theorems)

Formalizes the hybrid rolling-window + top-bit-separated $`\mathbb{F}_{2^{32}}`$ Cauchy overflow mathematics of unified streaming Serval:

#### 4.1 Naive Mixed Rolling+Cauchy 2-Erasure Singularity (`naive_mixed_rolling_cauchy_two_erasure_singularity`)

In characteristic 2, whenever both Cauchy denominators are nonzero ($`x + y_0 \ne 0`$ and $`x + y_1 \ne 0`$), combining one rolling parity row $`(a, b)`$ with one Cauchy overflow row $`((x + y_0)^{-1}, (x + y_1)^{-1})`$ yields a singular $`2 \times 2`$ matrix if and only if the Möbius pole relation

```math
(a + b)\,x = a\,y_0 + b\,y_1
```

holds. Moreover, for any additive subgroup $`H \subsetneq L`$, coset shift $`\tau \notin H`$, $`r \in H`$, and **distinct** missing source coordinates $`y_0 \ne y_1`$ in $`H`$ ($`x = \tau + r`$), there **exist** nonzero distinct rolling weights $`a, b \in L`$ ($`a \ne 0, b \ne 0, a \ne b`$) and distinct 2-packet erasures $`d_1 \ne d_2`$ producing identical mixed parity syndromes — proving that top-bit domain separation alone does not prevent mixed $`2 \times 2`$ rank collapse — together with pure kernel definitional reduction (`rfl`, zero `native_decide`) of the concrete $`\mathbb{F}_{2^{32}}`$ (`0x11D` / `u^2 + u + 0x20` / `v^2 + v + 0x2000`) witness at $`s_0 = 4121`$, $`s_1 = 12791`$, $`x_{60} = \mathtt{0x8000003c}`$, $`a = \mathtt{0xc7d49780}`$, $`b = \mathtt{0x8ecb4d74}`$ (inverses $`c = \mathtt{0xc398e5b6}`$, $`d = \mathtt{0x9af17028}`$).

#### 4.2 Cleared-Denominator Annihilation Ceiling (`mixed_rolling_nullvector_cauchy_bad_label_bound`)

For any fixed nonzero vector $`z \in L^e`$ ($`z \ne 0`$) and injective missing-source coordinates $`y_0, \dots, y_{e-1}`$ over a characteristic-2 field $`L`$, the cleared orthogonality polynomial

```math
P_z(X) = \sum_{j=0}^{e-1} z_j \prod_{k \ne j} (X + y_k) \in L[X]
```

is nonzero of degree at most $`e - 1`$, proving that at most $`e - 1`$ Cauchy row labels $`x \in L`$ with $`\forall j,\; x + y_j \ne 0`$ can annihilate $`z`$ ($`\sum_j z_j (x + y_j)^{-1} = 0`$). When $`z`$ is a nonzero right-nullvector of prior rolling rows, bounding labels that fail to advance row-space rank follows as an immediate linear-algebraic corollary.

#### 4.3 Sticky-Tail Transition Invariants & Conditional Full-Window Uniqueness (`sticky_tail_frozen_cursor_cauchy_mds_recovery`)

Separates the sticky-latch transition model from the algebraic Cauchy recovery guarantee: (i) on `HybridStickyState`, an explicit $`m`$-step requested-tail burst (`hybridStickyTailBurst`) freezes `rolling_next`, advances `cauchy_next` by $`m`$, and for $`m \ge 1`$ sets `tail_mode = true`, makes one subsequent non-explicit `hybridEmitStep` emit Cauchy ordinal `cauchy_next + m` without advancing `rolling_next`, and resets `tail_mode = false` on `hybridAddSourceStep` (modeling the sticky-latch transitions rather than arbitrary C++ event-trace refinement or ordinary budget-exhaustion latch entry); (ii) every square $`e \times e`$ top-bit Cauchy matrix ($`\tau \notin H`$, injective row offsets and source coordinates in $`H`$) has nonzero denominators and $`\det \ne 0`$; and (iii) for any active window of size $`w`$, erasure set $`\lvert E \rvert \le m`$, and injective `rowOff : Fin m → L` and `srcCoord : Fin w → L` in $`H`$, any two candidate windows $`u_1, u_2`$ that **agree on all surviving source symbols outside $`E`$** ($`\forall j \notin E,\; u_1(j) = u_2(j)`$) and produce **matching Cauchy repair observations** satisfy $`u_1 = u_2`$ (injectivity on consistent observations).

#### 4.4 Symbolic $`\mathbb{F}_{2^{32}}`$ Witness (`nonvacuous_gf32_hybrid_rolling_cauchy_and_sticky_tail`)

Constructs $`L = \mathbb{F}_{2^{32}}`$ ($`\lvert L \rvert = 2^{32}`$) with an index-2 additive hyperplane $`H`$ ($`\lvert H \rvert = 2^{31}`$), $`\tau \notin H`$, `16` injective overflow row offsets, and `16384` injective window coordinates simultaneously instantiating the 2-erasure mixed singularity ($`s_0 = 4121, s_1 = 12791`$) and conditional 16-erasure sticky-tail window uniqueness.

---

## Repository Layout & Palomar Verification Architecture

| File | Role |
| :--- | :--- |
| `Challenge.lean` | Self-contained statement surface (`<= 1,000` lines, `<= 102,400` B, `0` definition `sorry`s, `31` theorem stubs) importing only `Mathlib.*` |
| `Solution.lean` | Re-export module supplying complete symbolic proofs for all `31` declarations in `Challenge.lean` |
| `AxiomAudit.lean` | Compile-time meta-level verifier checking `31/31` `Challenge == Solution` `isDefEq`, JSON/YAML alignment, full theorem-body scan via `ci.value? (allowOpaque := true)`, transitive axioms $`\subseteq \{\mathtt{propext}, \mathtt{Quot.sound}, \mathtt{Classical.choice}\}`$, `0` `sorryAx` / `Lean.ofReduceBool` / `Lean.trustCompiler`, and witness declaration/symbol structure validation |
| `comparator.json` | Machine-readable specification listing all `31` theorem names and permitted standard Lean axioms |
| `formalization.yaml` | Palomar `v0.4` metadata manifest (`Apache-2.0`, `31` aligned theorem entries) |
| `ServalV2Bounds/RatelessMdsBound.lean` | Section 1 proofs (`8` theorems: linear & nonlinear constant-read rateless MDS ceilings + non-identity $`\mathbb{F}_2`$ witness) |
| `ServalV2Bounds/MatrixPencil.lean` | Section 2 proofs (`11` theorems: degree-$`D`$ matrix pencils, Krylov cores, two-stage lifting, and historical `PC6`/`PC5` Latin-67 / Latin-87 / Triple-80 models) |
| `ServalV2Bounds/ShiftedCauchy.lean` | Section 3 proofs (`8` theorems: masked shifted-Cauchy clearing, `T32` 30-mask & historical `T64` critical 4-hole trace-mismatch nonsingularity + $`\mathbb{F}_{2^8}`$ witness) |
| `ServalV2Bounds/HybridRollingCauchy.lean` | Section 4 proofs (`4` theorems: mixed rolling+Cauchy 2-erasure singularity & `0x11D`/`0x20`/`0x2000` $`\mathbb{F}_{2^{32}}`$ counterexample, degree-$`(e - 1)`$ annihilation bound, sticky-tail transition & conditional window uniqueness + $`\mathbb{F}_{2^{32}}`$ witness) |

---

## Building & Multi-Kernel Verification

```bash
# 1. Non-executing Palomar source & header hygiene check
python3 -B scripts/check-lean-sources.py

# 2. Run Palomar template validator (Apache-2.0, required sections & zero TEMPLATE sentinels; subset of full v0.4 schema)
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb

# 3. Full strict build (-DwarningAsError=true across ServalV2Bounds, Solution, and AxiomAudit)
lake build Challenge ServalV2Bounds Solution AxiomAudit

# 4. Fresh Lean kernel replay via leanchecker
lake env leanchecker ServalV2Bounds
lake env leanchecker Solution
lake env leanchecker AxiomAudit

# 5. Three-kernel comparator replay (Lean default kernel + nanoda + con-ron)
./scripts/verify-comparator.sh
```
