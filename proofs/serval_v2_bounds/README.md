# ServalV2Bounds — Lean 4 Formalization of Serval v2 Erasure-Coding Bounds & Nonsingularity Theorems

Machine-checked Lean 4 (`leanprover/lean4:v4.35.0-rc2` + Mathlib) formalization of three foundational algebraic and combinatorial theorem families governing the `Serval v2` fountain and sliding-window erasure-coding design draft (building on the public [`Serval`](https://github.com/catid/serval) v1 repository), structured for the [Palomar](https://palomar-registry.org/) formalization registry ([submission form](https://submit.palomar-registry.org/)).

## Principal Results (`27` Advertised Theorems, `0` `sorry`s Outside `Challenge.lean`, `0` Definition Holes)

1. **Constant-Read Low-RAM Rateless MDS Impossibility (`ServalV2Bounds/RatelessMdsBound.lean`, `8` theorems):**
   - `rateless_constant_read_mds_bound` & `rateless_constant_read_mds_div_bound`: Any linear encoder over an arbitrary field `F` storing `M` packet-sized cells (`1 ≤ K`, `K - 1 ≤ M`) whose `R` repair linear functionals each read at most `d` predetermined cells and allow exact `K`-symbol recovery from every `(K + t)`-subset of repairs satisfies (giving a finite upper bound on `R` whenever `d ≤ K - 1`):

```math
R \binom{K - 1}{d} \le (K + t - 1) \binom{M}{d}.
```

   - `rateless_constant_read_nonlinear_mds_bound`: Information-theoretic generalization to arbitrary (possibly nonlinear) encoders and repair maps over any finite alphabet `α` with `|α| > 1`.
   - `rateless_mds_ceiling_k1024_m1144_d6`, `rateless_mds_ceiling_k4096_m4499_d5`, `rateless_mds_ceiling_k16384_m18054_d5`, `rateless_mds_ceiling_k65536_m74434_d5`: Exact integer `+0` (`t = 0`) linear-code upper bounds **`R ≤ 2003`**, **`R ≤ 6556`**, **`R ≤ 26626`**, and **`R ≤ 123871`**, plus `rateless_constant_read_mds_tight_witness` (`GF(2)` equality-attaining witness).

2. **Degree-`D` Matrix-Pencil Non-Vanishing & `PC6`/`PC5` Repair-Pencil Recovery (`ServalV2Bounds/MatrixPencil.lean`, `11` theorems):**
   - `matrix_pencil_det_eq_zero_iff` & `matrix_pencil_det_eq_zero_iff_of_irreducible`: Evaluating an `m × m` matrix pencil `A + X B` over a field `F` at `θ ∈ L` in a field extension `L/F` with `m < deg minpoly_F(θ)`—or in any nontrivial commutative `F`-algebra `L` at a root `θ ∈ L` of an irreducible polynomial `p ∈ F[X]` with `m < deg p`—satisfies `det(A + θ B) = 0 ↔ det(A + X B) = 0`.
   - `rectangular_matrix_pencil_full_col_rank_iff`: Maximal-minor full-column-rank preservation for `r × f` rectangular pencils over field extensions `L/F` when `f < deg minpoly_F(θ)`.
   - `krylov_reduced_pencil_det_ne_zero`: Unconditional nonsingularity `det(θ I_f + T) ≠ 0` over any nontrivial commutative `F`-algebra `L` for a root `θ ∈ L` of an irreducible polynomial `p ∈ F[X]` and every `T ∈ F^{f × f}` whenever `f < deg p`.
   - `pc6_binary_pencil_48_deg64_nonsingular_iff` & `nonvacuous_pc6_binary_pencil_48_deg64`: Binary `GF(2)` specialization (`f ≤ 48`, `D = 64`) and explicit finite-field `GF(2^64)` (`|L| = 2^64`) witness.
   - `pc_two_stage_unique_recovery_iff` & `pc_singular_b_krylov_schedule_rank_and_recovery`: Scalar-extension lifting of any Stage-1 `GF(2)` sparse-nullspace basis `G_free ∈ GF(2)^{(K + s + 48) × f}` (`f ≤ 48`) to `L^{K + s + 48}`, proving exact equivalence between triviality of the joint homogeneous `(H_pre, pkt, A + θ B)` kernel over `L` and full `GF(2)[X]` column rank of the `48 × f` repair pencil `(A G_free) + X (B G_free)` (implying conditional pairwise uniqueness `D₁ = D₂ ∧ src₁ = src₂` of valid intermediate codewords and `K`-symbol source blocks), and proving that any sufficient `GF(2)` block-upper-triangular recursive singular-`B'` + Krylov-core reduction certificate (`num_rec ≤ f`, matching the output shape of `compile_pencil_schedule`) certifies that rank condition and conditional pairwise recovery.
   - `pc6_k1024_latin67_repair_pencil_rank_and_recovery`, `pc5_k4096_latin87_repair_pencil_rank_and_recovery`, & `pc5_k16384_triple80_repair_pencil_rank_and_recovery`: Explicit deterministic 3-bucket 2D Latin-67 (`PC6`, `K = 1024, s = 72, h = 48`), 2D Latin-87 (`PC5`, `K = 4096, s = 355, h = 48`), and 3D Triple-80 (`PC5`, `K = 16384, s = 1622, h = 48`) code constructions (with pairwise distinct `K + 48` systematic and repair packet rows) proving total unique systematic encoding (`∀ src, ∃! D`) and—for each prescribed `+0`-overhead prefix-replacement schedule (`0 ≤ r ≤ 48`, erasing systematic packet IDs `0 .. r - 1` and receiving repair packet IDs `K .. K + r - 1`)—nonzero polynomial determinant `det((A G_free) + X (B G_free)) ≠ 0` in `GF(2)[X]` (with both `A G_free` and `B G_free` individually singular at `r = 48`) and unique `+0`-overhead recovery (`D₁ = D₂ ∧ src₁ = src₂`).

3. **Masked Shifted-Cauchy Cleared-Determinant & Trace-Mismatch Nonsingularity (`ServalV2Bounds/ShiftedCauchy.lean`, `8` theorems):**
   - `masked_shifted_cauchy_clearing_identity`, `masked_shifted_cauchy_det_ne_zero_of_lt_natDegree`, `masked_shifted_cauchy_det_ne_zero_of_trace_mismatch`: Exact denominator clearing for `G_{i,j} = (T + x_i + y_j)⁻¹` (`M_{i,j} = true`) over field extensions `L/K` with `[K(T) : K] = D ≥ 2`, proving nonsingularity both when `P_M ≠ 0` and `deg P_M < D` and at critical degree `deg P_M = D` under trace mismatch `P_M.coeff (D - 1) ≠ P_M.coeff D * (minpoly K T).coeff (D - 1)`.
   - `t32_band_three_hole_cleared_poly` & `t32_causal_staircase_nonsingular`: In characteristic `2`, proves the monic degree-`4` cubic-trace formula `x_0 + x_2 + y_0 + y_2` on the tridiagonal 3-hole staircase and nonsingularity across all `30` causal staircase masks (`e ∈ {1, 2, 3}`, `[K(T) : K] = 4`) whenever the separately injective row and column label families `x, y : Fin e → K` lie in an additive subgroup `W < K` with `(minpoly K T).coeff 3 ∉ W`.
   - `t64_four_hole_critical_deg8_cleared_polys`, `t64_four_hole_critical_deg8_nonsingular`, & `nonvacuous_t32_and_t64_trace_mismatch`: In characteristic `2`, proves exact symbolic leading/sub-leading polynomial formulas and nonsingularity for all three critical degree-`8` four-hole `T64` masks (`e = 4`, `[K(T) : K] = 8`, separately injective `x, y : Fin 4 → K` in `W < K` with `(minpoly K T).coeff 7 ∉ W`), plus normal-basis `GF(2^8)` (`|K| = 256`) non-vacuity witnesses for both `D = 4` and `D = 8`.

## Repository Layout & Local Verification

- `Challenge.lean`: Self-contained statement surface importing only `Mathlib.*`.
- `Solution.lean`: Re-exports the completed zero-`sorry` proofs in `ServalV2Bounds/`.
- `comparator.json`: Lists all `27` advertised theorems (`definition_names: []`, standard axioms `["propext", "Quot.sound", "Classical.choice"]`).
- `formalization.yaml`: Palomar `v0.4` formalization metadata.

Run all local source, metadata, build, documentation, and multi-kernel (`con-ron`, `NanoDa`, and Lean default kernel, complementing Palomar's server-side verifier) verification gates:

```bash
python3 scripts/check-lean-sources.py
ruby test/validate_formalization_test.rb
ruby scripts/validate-formalization.rb
ulimit -n 65536 && lake exe cache get
ulimit -n 65536 && lake build
ulimit -n 65536 && (cd docbuild && lake build ServalV2Bounds:docs)
ulimit -n 65536 && ./scripts/verify-comparator.sh
```
