# Serval Streaming Erasure-Coding Bounds & Nonsingularity Proofs (`ServalV2Bounds`)

Machine-checked **Lean 4** (`leanprover/lean4:v4.35.0-rc2` + **Mathlib**) formalization of **`29` machine-checked theorems** across five algebraic and combinatorial pillars developed alongside [**Serval (`catid/serval`)**](https://github.com/catid/serval), a causal sliding-window streaming erasure-coding library, and prepared for submission to the [Palomar Registry](https://palomar-registry.org/) via [https://submit.palomar-registry.org/](https://submit.palomar-registry.org/).

## Mathematical Scope, Hypotheses & Design-Model Correspondence

### Pillar 1 — Constant-Read Low-RAM Rateless MDS Impossibility (`ServalV2Bounds/RatelessMdsBound.lean`, `8` theorems)

For any code storing $`M`$ packet-sized state cells ($`1 \le K`$, $`K - 1 \le M`$) where each of $`R`$ emitted repair symbols reads a **fixed, non-adaptive** cell subset `supp r` of cardinality at most $`d`$ and **every $`(K + t)`$-element subset** of received repair symbols is injective on the $`K`$-symbol source message, double-counting proves

```math
R \cdot \binom{K - 1}{d} \le (K + t - 1) \cdot \binom{M}{d}
```

for both linear encoders/repair functionals over arbitrary fields $`F`$ (`rateless_constant_read_mds_bound`) and arbitrary (possibly nonlinear) encoders/repair maps over any finite alphabet $`\alpha`$ with $`\lvert\alpha\rvert \gt 1`$ (`rateless_constant_read_nonlinear_mds_bound`). For linear codes with $`d \le K - 1`$, `rateless_constant_read_mds_div_bound` derives the explicit natural-number floor-division ceiling on $`R`$, yielding exact $`+0`$-overhead ($`t = 0`$) integer ceilings (`2003`, `6556`, `26626`, `123871`) on four anchor parameter tuples, while `rateless_constant_read_mds_tight_witness` exhibits a **non-identity** invertible $`\mathbb{F}_2`$ shear encoder ($`\mathrm{enc}(x) = (x_0 + x_1, x_1) \ne \mathrm{id}`$) with $`K = 2, M = 2, R = 4 \gt M, d = 1, t = 1`$ attaining exact equality.

### Pillar 2 — Masked Shifted-Cauchy Cleared-Determinant & Trace-Mismatch Nonsingularity (`ServalV2Bounds/ShiftedCauchy.lean`, `8` theorems)

Clears denominators in masked shifted-Cauchy matrices $`G_{i,j} = (T + x_i + y_j)^{-1}`$ ($`M_{i,j} = \mathrm{true}`$) over field extensions $`[K(T) : K] = D \ge 2`$ to obtain $`P_M \in K[X]`$ with $`\det G \ne 0 \iff P_M(T) \ne 0`$, establishes both the sub-degree ($`P_M \ne 0`$, $`\deg P_M \lt D`$) and critical-degree ($`\deg P_M = D`$) trace-mismatch criteria, and proves characteristic-2 body-matrix nonsingularity across all `30` causal sliding-window staircase masks of shipped streaming mode `T32` ($`1 \le e \le 3`$, $`D = 4`$) and all `3` critical degree-8 four-hole causal masks of the historical `T64` ($`e = 4`$, $`D = 8`$) design model whenever **separately injective** row and column label families $`x, y`$ lie in an additive subgroup $`W \subsetneq K`$ avoiding $`(\mathrm{minpoly}_K T).\mathrm{coeff}(D - 1)`$, backed by normal-basis finite-field witnesses over $`\mathbb{F}_{2^8}`$.

### Pillar 3 — Specified `R4`/`R6` Rolling-Window Rank Ceilings & Sticky-Tail Cauchy Overflow (`ServalV2Bounds/R4RollingBounds.lean`, `4` theorems)

Formalizes the historical `v2` folded cyclic-exponential `R4`/`R6` rolling-window design model alongside Serval's shipped sticky-tail `HybridStickyState` top-bit `GF(2^32)` Cauchy overflow state machine (shipped `Serval 3.0.0` General rolling coefficients use Pillar 5's tiered pure-XOR CRT + 4 odd-moment law in `src/internal/v2_common/v2_primitives.hpp` and `src/internal/v2_stream/r4_stream.cpp`):

```math
c_{r, s} = g^{(f_r \cdot (s \bmod 65535)) \bmod 65535} + \sum_{i \lt m} a_{r, i}\,\bigl(\mathrm{coord}(s \bmod W)\bigr)^i, \qquad f_r = f_{\mathrm{bank}}(\lfloor r / L \rfloor) + (r \bmod L)\cdot \frac{65535}{L},
```

and proves structural rank ceilings and overflow recovery guarantees derived purely from the coefficient rule's algebraic structure (holding universally for **every** PRF seed and moment matrix $`a_{r, i}`$):

1. **Single-Bank Stride-$`L`$ Rank Ceiling (`r4_single_bank_equal_residue_rank_le`):** Whenever $`L \mid 65535`$ and $`g^{65535} = 1`$, for **any** bank base-frequency map $`f_{\mathrm{bank}}`$ and **any** moment matrix $`a`$, every single-bank ($`\lfloor r_i / L \rfloor = q`$) rolling submatrix evaluated on a stride-$`L`$ erasure sequence $`s_u = s_0 + u L`$ factors through an $`(m + 1)`$-column basis and satisfies $`\mathrm{rank}(M) \le m + 1`$.
2. **Admissible Causal Schedule Singularity (`r4_single_bank_admissible_schedule_singular`):** On an explicit admissible causal streaming schedule of $`m + 2`$ in-window stride-$`L`$ erasures $`s_u = s_0 + u L \lt W`$ followed by $`m + 2`$ sequential non-tail `hybridEmitStep` emissions from bank $`q`$, the emitted $`(m + 2) \times (m + 2)`$ `r4RollingMatrix` has $`\mathrm{rank}(M) \le m + 1`$, $`\det(M) = 0`$, and a nonzero right-nullvector $`M v = 0`$ for **every** moment matrix $`a`$.
3. **Global $`W = 2048`$ Rolling Rank Ceiling (`r4_w2048_global_rolling_rank_lt_window`):** Under Serval's production $`W = 2048`$ parameters ($`L = 85`$, $`\mathrm{base\_scale} = 1`$, $`B_{\mathrm{period}} = 24`$), across **all** rolling repair ordinals $`r \in \mathbb{N}`$ (spanning only $`24 \times 85 = 2040`$ distinct cyclic frequencies), global rolling rank is bounded by $`2040 + m`$ — forcing $`\mathrm{rank} \le 2044 \lt 2048`$ for `R4` ($`m = 4`$), $`\mathrm{rank} \le 2046 \lt 2048`$ for `R6` ($`m = 6`$), and $`\det = 0`$ on every $`2048 \times 2048`$ full-window rolling matrix for $`m \le 7`$.
4. **Top-Bit Sticky-Tail Cauchy Overflow Full-Rank Restoration (`r4_cauchy_overflow_restores_full_rank`):** Establishes two distinct properties on the same admissible in-window stride-$`L`$ erasure schedule: (a) for the state-machine burst (`hybridStickyTailBurst`), latching sticky tail mode freezes `rolling_next`, keeps `tail_latched = true`, and advances `cauchy_next` by $`m + 2`$ emitted tail repairs; and (b) for the specified $`(m + 2) \times (m + 2)`$ `topBitCauchyMatrix`, full-rank Cauchy invertibility (nonzero denominators, $`\det(C) \ne 0`$, and $`\mathrm{rank}(C) = m + 2`$) holds for any top-bit coset shift $`\tau \in L_{\mathrm{ext}} \setminus \mathrm{range}(\mathrm{algebraMap}\,K\,L_{\mathrm{ext}})`$ under its separately injective $`K`$-valued row-offset and window-coordinate hypotheses, paired with an explicit $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ ($`\lvert K \rvert = 65536`$, $`\lvert L_{\mathrm{ext}} \rvert = 2^{32}`$, $`g \ne 1`$, $`g^{65535} = 1`$) witness at $`W = 2048, L = 85, m = 4`$.

### Pillar 4 — Sharp Width-`128` 3-Row Byte Priority Code, Involution Optimality & Promoted $`\mathbb{F}_{2^{32}}`$ Scoped Tail Row (`ServalV2Bounds/PriorityWidth128.lean`, `3` theorems)

Provides purely symbolic (`0` `native_decide`) constructive, impossibility, and extension-field promotion proofs for Serval's 3-row (`2 ALL + 1 SCOPED`) priority erasure-coding architecture:

1. **Constructive Width-`128` Byte Priority Nonsingularity (`priority_gf256_width128_admissible_minors_nonsingular`):** Over any characteristic-2 field $`F`$ with an additive subgroup $`H \le F`$, coset shift $`\tau \notin H`$, and injective coordinates $`y_j \in H`$ ($`z_j = (\tau + y_j)^{-1}`$, assigning column $`(1, z_j, z_j^2)^{\mathsf{T}}`$ to `HIGH` packets and $`(1, z_j, 0)^{\mathsf{T}}`$ to `LOW` packets), **every** square $`k \times k`$ minor ($`k \in \{0, 1, 2, 3\}`$) is nonsingular ($`\det \ne 0`$) **if and only if** it satisfies Hall-marriage matching admissibility (`IsPriorityHallAdmissible`), instantiated explicitly over $`\mathbb{F}_{2^8}`$ ($`\lvert F \rvert = 256`$, $`\lvert H \rvert = 128`$) across all $`2^{128}`$ priority masks.
2. **Unconditional $`n \le 2^{m - 1}`$ Involution Upper Bound (`priority_two_all_one_scoped_width_le_half_card`):** Over **any** finite field $`F`$ of cardinality $`2^m`$ ($`m \ge 2`$), **every** 3-row (`2 ALL + 1 SCOPED`) fixed-position linear generator $`G \in F^{3 \times n}`$ (`scopedThreeRowMatrix`) satisfying full Hall-admissible minor nonsingularity across dynamic priority assignments satisfies

```math
n \le 2^{m - 1},
```

proved by constructing a fixed-point-free involution $`\pi`$ on `Fin (2^(m - 1) + 1)` via projective-line complements in $`\mathbb{P}^1(F)`$ — establishing that width `128` over $`\mathbb{F}_{2^8}`$ ($`m = 8`$) is unconditionally sharp.
3. **Promoted $`\mathbb{F}_{2^{32}}`$ Scoped Tail Row Strict Rank Increment (`promoted_gf32_scoped_tail_row_rank_increment`):** For any $`R \times U`$ base-field ($`\mathbb{F}_{2^8}`$) repair matrix $`M_{\mathrm{prev}}`$, extension-field shift $`\tau \in L`$ with $`\deg \mathrm{minpoly}_K(\tau) \ge 4`$, and base-field right-nullvector $`w`$ ($`M_{\mathrm{prev}} w = 0`$) supported on a set $`S`$ of at most `4` scoped unknowns ($`\lvert S \rvert \le 4`$) containing at least one nonzero entry with distinct coordinates on $`S`$, clearing denominators yields a nonzero polynomial $`P_w \in K[X]`$ of degree $`\le 3 \lt 4 \le \deg \mathrm{minpoly}_K(\tau)`$, proving nonzero denominators, $`r_{\mathrm{prom}} \cdot w_L \ne 0`$, and strict matrix-rank increment $`\mathrm{rank}(M_{\mathrm{aug}}) = \mathrm{rank}(M_L) + 1`$.

### Pillar 5 — Tiered Pure-XOR CRT-Bucket, Odd-Moment & $`\mathbb{F}_{2^{32}}`$ Cauchy Bounds (`ServalV2Bounds/CrtBucketBounds.lean`, `6` theorems)

Formalizes the algebraic architecture of `Serval v3`'s tiered pure-XOR Chinese Remainder Theorem (CRT) rolling-bucket generator paired with four odd-power $`\mathbb{F}_{2^{16}}`$ moments and top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy overflow:

```math
c_{r, s} = w_{r, 0}(s \bmod m_0) + w_{r, 1}(s \bmod m_1) + w_{r, 2}(s \bmod m_2) + \sum_{j=0}^{3} a_{r, j}\, y_s^{2j + 1}, \qquad (m_0, m_1, m_2) = (2k - 1, 2k, 2k + 1),
```

1. **Universal $`(2k - 1, 2k, 2k + 1)`$ Coprimality & CRT Bijection (`crt_tiered_triple_coprime_and_bijective`):** Every centered triple $`(2k - 1, 2k, 2k + 1)`$ ($`k \ge 1`$, covering Tier 0a $`(7, 8, 9)`$ at $`k = 4`$, Tier 0b $`(15, 16, 17)`$ at $`k = 8`$, Tier 1 $`(63, 64, 65)`$ at $`k = 32`$, and Tier 2 $`(127, 128, 129)`$ at $`k = 64`$) is pairwise coprime and induces a bijection $`s \mapsto (s \bmod m_0, s \bmod m_1, s \bmod m_2)`$ on $`\mathrm{Fin}(m_0 m_1 m_2)`$ (`504`, `4,080`, `262,080`, and `2,097,024` non-repeating slots).
2. **Characteristic-2 Three-Bank $`M - 2`$ Rank Ceiling & Lossless $`(M - 2)`$-Slot Parity Fold (`crt_three_bank_rank_le_and_parity_fold`):** Over any characteristic-2 field $`F`$, two independent cross-bank parity relations restrict every bare three-bank incidence matrix $`H`$ and weighted repair matrix $`W_{\mathrm{rep}} H`$ to $`\mathrm{rank} \le m_0 + m_1 + m_2 - 2`$, and folding terminal slots $`m_1 - 1`$ and $`m_2 - 1`$ into Bank `0` zeroes $`w_1'(m_1 - 1) = w_2'(m_2 - 1) = 0`$ while preserving `crtBareCoeff` bit-identically across all sequence numbers $`s`$.
3. **Bare-CRT Stopping-Set Singularity on $`T_4(2k)`$ (`crt_best4_kernel_singular_without_moments`):** For every $`k \ge 1`$, the strictly increasing 4-packet configuration $`T_4(2k) = (0, k(2k - 1), k(2k + 1), 4k^2)`$ (yielding $`(0, 120, 136, 256)`$ at $`k = 8`$ on $`(15, 16, 17)`$) satisfies $`H \cdot (1, 1, 1, 1)^{\mathsf{T}} = 0`$ in characteristic `2` and forces $`\det = 0`$ on every $`4 \times 4`$ bare-CRT repair matrix regardless of bucket weights.
4. **Rotating Odd-Functional Three-Bank $`u = 1`$ Nonzero Guard (`crt_odd_functional_three_bank_nonzero_guard`):** For any additive homomorphism $`\varphi : V \to_+ K`$ into a nontrivial characteristic-2 ring $`K`$ (e.g. $`\mathbb{F}_2`$) satisfying $`\varphi(w_b(s \bmod m_b)) = 1`$ on all three banks $`b \in \{0, 1, 2\}`$, linearity yields $`\varphi(c) = 1 + 1 + 1 = 1 \ne 0`$ in $`K`$ and hence $`c \ne 0`$, eliminating single-erasure zero coefficients.
5. **Characteristic-2 Frobenius Even-Power Trap & Cubic Odd-Moment Cure (`odd_power_moments_frobenius_trap_and_best4_cure`):** Over any characteristic-2 field $`K`$, every $`2^r`$-th even-power moment vanishes whenever $`\sum_{i \in S} y_i = 0`$ ($`\sum y_i^{2^r} = (\sum y_i)^{2^r} = 0`$), whereas for any `4` distinct coordinates $`y_0, y_1, y_2, y_3 \in K`$ with $`y_0 + y_1 + y_2 + y_3 = 0`$, $`y_0^3 + y_1^3 + y_2^3 + y_3^3 = (y_0 + y_1)(y_0 + y_2)(y_1 + y_2) \ne 0`$, so $`\{y^1, y^3\}`$ never simultaneously vanishes on $`(1, 1, 1, 1)`$.
6. **Odd-Moment $`T_4(2k)`$ Rank-4 Restoration & $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ CRT + Cauchy Witness (`crt_odd_moments_cure_best4_and_gf32_cauchy_witness`):** Combining three-bank CRT buckets with $`\{y_s^1, y_s^3, y_s^5, y_s^7\}`$ (`crtOddMom4Coeff`) restores $`\det \ne 0`$ and $`\mathrm{rank} = 4`$ on $`T_4(2k)`$ ($`k \ge 2`$) for any distinct coordinates, instantiated constructively over $`\lvert K \rvert = 65536`$, $`\lvert L_{\mathrm{ext}} \rvert = 2^{32}`$ with `4,096` distinct nonzero $`\mathbb{F}_{2^{16}}`$ coordinates solving $`T_4(16)`$ on $`(15, 16, 17)`$ while guaranteeing $`\det \ne 0`$ on every $`64 \times 64`$ $`\mathbb{F}_{2^{32}}`$ top-bit Cauchy overflow submatrix across $`s \lt 4096`$.

---

## Repository Layout & Palomar Verification Architecture

| File | Role |
| :--- | :--- |
| `Challenge.lean` | Self-contained statement surface (`914` lines $`\le 950 \lt 1{,}000`$ cap, `0` definition `sorry`s, `29` theorem stubs) importing only `Mathlib.*` |
| `Solution.lean` | Re-export module supplying complete symbolic proofs for all `29` declarations in `Challenge.lean` |
| `AxiomAudit.lean` | Compile-time meta-level verifier checking `29/29` `Challenge == Solution` `isDefEq`, `50` domain definitions `isDefEq`, JSON/YAML alignment, full theorem-body scan (`417` bodies) via `ci.value? (allowOpaque := true)`, transitive axioms $`\subseteq \{\mathtt{propext}, \mathtt{Quot.sound}, \mathtt{Classical.choice}\}`$, `0` `sorryAx` / `Lean.ofReduceBool` / `Lean.trustCompiler`, and `5/5` pillar witness validations |
| `comparator.json` | Machine-readable specification listing all `29` theorem names and permitted standard Lean axioms |
| `formalization.yaml` | Palomar `v0.4` metadata manifest (`Apache-2.0`, `29` aligned theorem entries) |
| `ServalV2Bounds/RatelessMdsBound.lean` | Pillar 1 proofs (`8` theorems: linear & nonlinear constant-read rateless MDS ceilings + non-identity $`\mathbb{F}_2`$ witness) |
| `ServalV2Bounds/ShiftedCauchy.lean` | Pillar 2 proofs (`8` theorems: masked shifted-Cauchy clearing, `T32` 30-mask & historical `T64` critical 4-hole trace-mismatch nonsingularity + $`\mathbb{F}_{2^8}`$ witness) |
| `ServalV2Bounds/R4RollingBounds.lean` | Pillar 3 proofs (`4` theorems: specified `r4_coeff` single-bank stride-$`L`$ rank $`\le m + 1`$, admissible causal schedule singularity, global $`W = 2048`$ rank $`\le 2040 + m \lt 2048`$, and sticky-tail Cauchy overflow rank restoration + $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ witness) |
| `ServalV2Bounds/PriorityWidth128.lean` | Pillar 4 proofs (`3` theorems: sharp width-`128` 3-row byte priority code minor nonsingularity + $`\mathbb{F}_{2^8}`$ witness, unconditional $`n \le 2^{m - 1}`$ projective involution bound, and promoted $`\mathbb{F}_{2^{32}}`$ scoped tail `+1` rank increment) |
| `ServalV2Bounds/CrtBucketBounds.lean` | Pillar 5 proofs (`6` theorems: $`(2k - 1, 2k, 2k + 1)`$ CRT bijection, $`M - 2`$ rank & parity fold, $`T_4(2k)`$ bare-CRT singularity, odd-functional $`u = 1`$ nonzero guard, Frobenius trap vs cubic odd-moment cure, and `crtOddMom4Coeff` rank-`4` + $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ Cauchy witness) |

---

## Building & Multi-Kernel Verification

```bash
# 1. Non-executing Palomar source & header hygiene check
python3 -B scripts/check-lean-sources.py

# 2. Run Palomar template validator (Apache-2.0, required sections & zero TEMPLATE sentinels)
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb

# 3. Full strict build (warningAsError = true across ServalV2Bounds, Solution, and AxiomAudit)
lake build Challenge ServalV2Bounds Solution AxiomAudit

# 4. Fresh Lean kernel replay via leanchecker
lake env leanchecker ServalV2Bounds
lake env leanchecker Solution
lake env leanchecker AxiomAudit

# 5. Three-kernel comparator replay (Lean default kernel + nanoda + con-ron)
./scripts/verify-comparator.sh
```
