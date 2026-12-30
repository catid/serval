module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Algebra.Group.Subgroup.Basic
public import Mathlib.Algebra.Polynomial.AlgebraMap
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Data.Finset.Powerset
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.FieldTheory.Minpoly.Field
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Rank

public section

/-!
# Serval Streaming Erasure-Coding Bounds and Algebraic Nonsingularity Theorems

Human-auditable statement surface (`Challenge.lean`, `29` theorems across five
pillars) for the `Serval` causal sliding-window streaming erasure-coding
architecture:

1. **Constant-Read Low-RAM Rateless MDS Impossibility (`RatelessMdsBound`, `8` theorems):**
   Double-counting ceiling `R * C(K - 1, d) ≤ (K + t - 1) * C(M, d)` for linear
   and finite-alphabet nonlinear constant-read packet-cell codes, linear floor
   division, four `+0`-overhead numerical anchor ceilings, and a non-identity
   `GF(2)` shear-encoder tightness witness.
2. **Masked Shifted-Cauchy Trace-Mismatch Nonsingularity (`ShiftedCauchy`, `8` theorems):**
   Cleared-denominator polynomial `P_M ∈ K[X]`, sub-degree (`deg P_M < D`) and
   critical-degree (`deg P_M = D`) trace-mismatch criteria, nonsingularity across
   all `30` causal staircase masks of shipped `T32` (`1 ≤ e ≤ 3`, `D = 4`) and
   all `3` critical degree-`8` four-hole masks of historical `T64` (`e = 4`,
   `D = 8`), and `GF(2^8)` normal-basis witnesses.
3. **Specified `R4`/`R6` Rolling Rank Ceilings & Cauchy Overflow (`R4RollingBounds`, `4` theorems):**
   Exact formalization of Serval's `r4_coeff` rule (`c_{r,s} = g^((f_r * s) % 65535)
   + ∑_{i < m} a_{r,i} y_s^i`, `f_r = f_bank(r / L) + (r % L) * (65535 / L)`),
   proving seed-independent rank `≤ m + 1` on single-bank stride-`L` erasures,
   `det = 0` on an explicit admissible causal `(m + 2)`-packet schedule for every
   moment matrix, global rolling rank `≤ 2040 + m < 2048` at `W = 2048, L = 85,
   B_period = 24`, and full-rank `m + 2` restoration via sticky-tail top-bit
   Cauchy overflow (with an explicit `GF(2^16) ↪ GF(2^32)` `W = 2048` witness).
4. **Sharp Width-`128` Byte Priority Code & Promoted `GF(2^32)` Tail Row (`PriorityWidth128`, `3` theorems):**
   Purely symbolic characteristic-`2` hyperplane proof that `(1, z_j, z_j^2)` /
   `(1, z_j, 0)` (`z_j = (τ + y_j)⁻¹`, `τ ∉ H`) has every `k × k` minor (`k ≤ 3`)
   nonsingular iff Hall-admissible (instantiated at `|F| = 256, |H| = 128`), a
   fixed-point-free involution proof on `Fin (2^(m - 1) + 1)` that **no** 3-row
   `(2 ALL + 1 SCOPED)` linear code over a field of size `2^m` (`m ≥ 2`) exceeds
   width `2^(m - 1)` (making width `128` over `GF(256)` sharp), and strict `+1`
   rank increment of one promoted `GF(2^32)` scoped tail row on any `GF(2^8)`
   nullvector supported on `≤ 4` scoped unknowns.
5. **Tiered Pure-XOR CRT-Bucket, Odd-Moment & `GF(2^32)` Cauchy Bounds (`CrtBucketBounds`, `6` theorems):**
   Pairwise coprimality and CRT bijection for `(2k - 1, 2k, 2k + 1)` (`k ≥ 1`),
   three-bank characteristic-`2` rank ceiling `≤ m0 + m1 + m2 - 2` and lossless
   `(M - 2)`-slot parity fold, bare-CRT singularity on `T_4(2k) = (0, k(2k - 1),
   k(2k + 1), 4k^2)`, odd-functional `u = 1` nonzero guard (`1 + 1 + 1 = 1 ≠ 0`),
   Frobenius even-power zero-sum trap vs cubic `y_0^3 + y_1^3 + y_2^3 + y_3^3 =
   (y_0 + y_1)(y_0 + y_2)(y_1 + y_2) ≠ 0` cure, and `crtOddMom4Coeff` rank-`4`
   restoration with a concrete `GF(2^16) ↪ GF(2^32)` `(15, 16, 17)` + `64 × 64`
   top-bit Cauchy overflow witness.
-/

open scoped BigOperators Matrix Polynomial

namespace ServalV2Bounds

/-! ## 1. Constant-Read Low-RAM Rateless MDS Impossibility -/

/-- **Constant-Read Low-RAM Rateless Linear MDS Impossibility Bound:**
If a linear encoder over a field `F` stores `M` cells (`K - 1 ≤ M`, `1 ≤ K`),
each of `R` repair linear functionals reads at most `d` predetermined stored
cells, and every `(K + t)`-element subset of repair packets uniquely determines
the `K` source symbols, then `R * (K - 1).choose d ≤ (K + t - 1) * M.choose d`. -/
theorem rateless_constant_read_mds_bound
    {F : Type*} [Field F]
    {K M R d t : ℕ} (hK : 1 ≤ K) (hKM : K - 1 ≤ M)
    (enc : (Fin K → F) →ₗ[F] (Fin M → F))
    (supp : Fin R → Finset (Fin M))
    (hsupp : ∀ r, (supp r).card ≤ d)
    (readMap : Fin R → ((Fin M → F) →ₗ[F] F))
    (hsupp_zero : ∀ r (u : Fin M → F), (∀ m ∈ supp r, u m = 0) → readMap r u = 0)
    (hmds : ∀ I : Finset (Fin R), I.card = K + t →
      Function.Injective (fun (x : Fin K → F) (r : I) => readMap r.1 (enc x))) :
    R * Nat.choose (K - 1) d ≤ (K + t - 1) * Nat.choose M d := by
  sorry

/-- Floor-division form of `rateless_constant_read_mds_bound` when `d ≤ K - 1`. -/
theorem rateless_constant_read_mds_div_bound
    {F : Type*} [Field F]
    {K M R d t : ℕ} (hK : 1 ≤ K) (hKM : K - 1 ≤ M) (hd : d ≤ K - 1)
    (enc : (Fin K → F) →ₗ[F] (Fin M → F))
    (supp : Fin R → Finset (Fin M))
    (hsupp : ∀ r, (supp r).card ≤ d)
    (readMap : Fin R → ((Fin M → F) →ₗ[F] F))
    (hsupp_zero : ∀ r (u : Fin M → F), (∀ m ∈ supp r, u m = 0) → readMap r u = 0)
    (hmds : ∀ I : Finset (Fin R), I.card = K + t →
      Function.Injective (fun (x : Fin K → F) (r : I) => readMap r.1 (enc x))) :
    R ≤ ((K + t - 1) * Nat.choose M d) / Nat.choose (K - 1) d := by
  sorry

/-- **Information-Theoretic Nonlinear Generalization:**
The same `R * (K - 1).choose d ≤ (K + t - 1) * M.choose d` bound holds for
arbitrary (possibly nonlinear) encoders and repair maps over any finite packet
alphabet `α` with `1 < Fintype.card α`. -/
theorem rateless_constant_read_nonlinear_mds_bound
    {α : Type*} [Fintype α] (hα : 1 < Fintype.card α)
    {K M R d t : ℕ} (hK : 1 ≤ K) (hKM : K - 1 ≤ M)
    (enc : (Fin K → α) → (Fin M → α))
    (supp : Fin R → Finset (Fin M))
    (hsupp : ∀ r, (supp r).card ≤ d)
    (readFn : Fin R → (Fin M → α) → α)
    (hread : ∀ r (u v : Fin M → α), (∀ m ∈ supp r, u m = v m) → readFn r u = readFn r v)
    (hmds : ∀ I : Finset (Fin R), I.card = K + t →
      Function.Injective (fun (x : Fin K → α) (r : I) => readFn r.1 (enc x))) :
    R * Nat.choose (K - 1) d ≤ (K + t - 1) * Nat.choose M d := by
  sorry

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the constant-read low-RAM linear
anchor `(K = 1024, M = 1144, d = 6)`: at most `2003` repair IDs can exist. -/
theorem rateless_mds_ceiling_k1024_m1144_d6
    {F : Type*} [Field F] {R : ℕ}
    (enc : (Fin 1024 → F) →ₗ[F] (Fin 1144 → F))
    (supp : Fin R → Finset (Fin 1144))
    (hsupp : ∀ r, (supp r).card ≤ 6)
    (readMap : Fin R → ((Fin 1144 → F) →ₗ[F] F))
    (hsupp_zero : ∀ r (u : Fin 1144 → F), (∀ m ∈ supp r, u m = 0) → readMap r u = 0)
    (hmds : ∀ I : Finset (Fin R), I.card = 1024 →
      Function.Injective (fun (x : Fin 1024 → F) (r : I) => readMap r.1 (enc x))) :
    R ≤ 2003 := by
  sorry

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the constant-read low-RAM linear
anchor `(K = 4096, M = 4499, d = 5)`: at most `6556` repair IDs can exist. -/
theorem rateless_mds_ceiling_k4096_m4499_d5
    {F : Type*} [Field F] {R : ℕ}
    (enc : (Fin 4096 → F) →ₗ[F] (Fin 4499 → F))
    (supp : Fin R → Finset (Fin 4499))
    (hsupp : ∀ r, (supp r).card ≤ 5)
    (readMap : Fin R → ((Fin 4499 → F) →ₗ[F] F))
    (hsupp_zero : ∀ r (u : Fin 4499 → F), (∀ m ∈ supp r, u m = 0) → readMap r u = 0)
    (hmds : ∀ I : Finset (Fin R), I.card = 4096 →
      Function.Injective (fun (x : Fin 4096 → F) (r : I) => readMap r.1 (enc x))) :
    R ≤ 6556 := by
  sorry

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the constant-read low-RAM linear
anchor `(K = 16384, M = 18054, d = 5)`: at most `26626` repair IDs can exist. -/
theorem rateless_mds_ceiling_k16384_m18054_d5
    {F : Type*} [Field F] {R : ℕ}
    (enc : (Fin 16384 → F) →ₗ[F] (Fin 18054 → F))
    (supp : Fin R → Finset (Fin 18054))
    (hsupp : ∀ r, (supp r).card ≤ 5)
    (readMap : Fin R → ((Fin 18054 → F) →ₗ[F] F))
    (hsupp_zero : ∀ r (u : Fin 18054 → F), (∀ m ∈ supp r, u m = 0) → readMap r u = 0)
    (hmds : ∀ I : Finset (Fin R), I.card = 16384 →
      Function.Injective (fun (x : Fin 16384 → F) (r : I) => readMap r.1 (enc x))) :
    R ≤ 26626 := by
  sorry

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the constant-read low-RAM linear
anchor `(K = 65536, M = 74434, d = 5)`: at most `123871` repair IDs can exist. -/
theorem rateless_mds_ceiling_k65536_m74434_d5
    {F : Type*} [Field F] {R : ℕ}
    (enc : (Fin 65536 → F) →ₗ[F] (Fin 74434 → F))
    (supp : Fin R → Finset (Fin 74434))
    (hsupp : ∀ r, (supp r).card ≤ 5)
    (readMap : Fin R → ((Fin 74434 → F) →ₗ[F] F))
    (hsupp_zero : ∀ r (u : Fin 74434 → F), (∀ m ∈ supp r, u m = 0) → readMap r u = 0)
    (hmds : ∀ I : Finset (Fin R), I.card = 65536 →
      Function.Injective (fun (x : Fin 65536 → F) (r : I) => readMap r.1 (enc x))) :
    R ≤ 123871 := by
  sorry

/-- **Non-Vacuity and Tightness Witness:**
There exists an explicit linear code over `GF(2)` (`ZMod 2`) with `K = 2`,
`M = 2`, `R = 4 > M`, `d = 1`, `t = 1` satisfying every hypothesis of
`rateless_constant_read_mds_bound` and attaining the bound with exact equality. -/
theorem rateless_constant_read_mds_tight_witness :
    ∃ (enc : (Fin 2 → ZMod 2) →ₗ[ZMod 2] (Fin 2 → ZMod 2))
      (supp : Fin 4 → Finset (Fin 2))
      (readMap : Fin 4 → ((Fin 2 → ZMod 2) →ₗ[ZMod 2] ZMod 2)),
      enc ≠ LinearMap.id ∧
      (∀ r, (supp r).card ≤ 1) ∧
      (∀ r (u : Fin 2 → ZMod 2), (∀ m ∈ supp r, u m = 0) → readMap r u = 0) ∧
      (∀ I : Finset (Fin 4), I.card = 2 + 1 →
        Function.Injective (fun (x : Fin 2 → ZMod 2) (r : I) => readMap r.1 (enc x))) ∧
      4 * Nat.choose (2 - 1) 1 = (2 + 1 - 1) * Nat.choose 2 1 := by
  sorry

/-! ## 2. Masked Shifted-Cauchy Cleared-Determinant & Trace-Mismatch Nonsingularity -/

/-- Set of visible edges `(i, j)` enabled by a boolean visibility mask `M`. -/
@[expose] def shiftedCauchyVisibleEdges {e : ℕ} (M : Fin e → Fin e → Bool) :
    Finset (Fin e × Fin e) :=
  Finset.univ.filter fun p => M p.1 p.2 = true

/-- Masked shifted-Cauchy matrix `G_{i,j} = (T + x_i + y_j)⁻¹` on visible entries
(`M i j = true`) and `0` on masked entries (`M i j = false`). -/
@[expose] noncomputable def shiftedCauchyMatrix
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {e : ℕ} (M : Fin e → Fin e → Bool) (T : L) (x y : Fin e → K) :
    Matrix (Fin e) (Fin e) L :=
  Matrix.of fun i j =>
    if M i j = true then (T + algebraMap K L (x i + y j))⁻¹ else 0

/-- Formal cleared-determinant polynomial `P_M(X) ∈ K[X]` obtained by clearing all
visible denominators `∏_{(i,j) ∈ E} (X + x_i + y_j)` in the Leibniz expansion of
`shiftedCauchyMatrix M T x y`. -/
@[expose] noncomputable def shiftedCauchyClearedPoly
    {K : Type*} [CommRing K]
    {e : ℕ} (M : Fin e → Fin e → Bool) (x y : Fin e → K) : K[X] :=
  ∑ σ ∈ Finset.univ.filter (fun σ : Equiv.Perm (Fin e) => ∀ i, M i (σ i) = true),
    (Equiv.Perm.sign σ : ℤ) •
      ∏ p ∈ shiftedCauchyVisibleEdges M \ Finset.univ.image (fun i : Fin e => (i, σ i)),
        (Polynomial.X + Polynomial.C (x p.1 + y p.2))

/-- Monotone Hall-feasible causal sliding-window visibility staircase `(L_idx, R_idx)`. -/
@[expose] def IsCausalStaircase {e : ℕ} (L_idx R_idx : Fin e → Fin e) : Prop :=
  Monotone L_idx ∧ Monotone R_idx ∧ ∀ i, L_idx i ≤ i ∧ i ≤ R_idx i

/-- Boolean interval-visibility mask induced by `(L_idx, R_idx)`. -/
@[expose] def causalStaircaseMask {e : ℕ} (L_idx R_idx : Fin e → Fin e) (i j : Fin e) : Bool :=
  decide (L_idx i ≤ j ∧ j ≤ R_idx i)

/-- **Fundamental Masked Shifted-Cauchy Clearing Identity:**
When `[K(T) : K] ≥ 2`, every denominator `T + x_i + y_j` is nonzero in `L`,
multiplying `det G` by all visible denominators yields `aeval T (P_M)`, and
`det G ≠ 0 ↔ aeval T P_M ≠ 0`. -/
theorem masked_shifted_cauchy_clearing_identity
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {e : ℕ} (M : Fin e → Fin e → Bool) (T : L) (x y : Fin e → K)
    (hT : 2 ≤ (minpoly K T).natDegree) :
    (∀ c : K, T + algebraMap K L c ≠ 0) ∧
    (∏ p ∈ shiftedCauchyVisibleEdges M, (T + algebraMap K L (x p.1 + y p.2))) *
        (shiftedCauchyMatrix M T x y).det =
      Polynomial.aeval T (shiftedCauchyClearedPoly M x y) ∧
    ((shiftedCauchyMatrix M T x y).det ≠ 0 ↔
      Polynomial.aeval T (shiftedCauchyClearedPoly M x y) ≠ 0) := by
  sorry

/-- **Sub-Degree Nonsingularity Criterion (`deg P_M < [K(T) : K]`):**
If `P_M ≠ 0` and `P_M.natDegree < (minpoly K T).natDegree` (with `[K(T) : K] ≥ 2`),
then `shiftedCauchyMatrix M T x y` is nonsingular over `L`. -/
theorem masked_shifted_cauchy_det_ne_zero_of_lt_natDegree
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {e : ℕ} (M : Fin e → Fin e → Bool) (T : L) (x y : Fin e → K)
    (hT : 2 ≤ (minpoly K T).natDegree)
    (hP_ne : shiftedCauchyClearedPoly M x y ≠ 0)
    (hP_deg : (shiftedCauchyClearedPoly M x y).natDegree < (minpoly K T).natDegree) :
    (shiftedCauchyMatrix M T x y).det ≠ 0 := by
  sorry

/-- **Critical-Degree Trace-Mismatch Nonsingularity Theorem (`deg P_M = [K(T) : K]`):**
At critical degree `P_M.natDegree = D = (minpoly K T).natDegree ≥ 2`, if the
sub-leading (`X^(D - 1)`) trace ratio of `P_M` differs from that of `minpoly K T`,
i.e., `P_M.coeff (D - 1) ≠ P_M.coeff D * (minpoly K T).coeff (D - 1)`, then
`aeval T P_M ≠ 0` and `shiftedCauchyMatrix M T x y` is nonsingular over `L`. -/
theorem masked_shifted_cauchy_det_ne_zero_of_trace_mismatch
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {e : ℕ} (M : Fin e → Fin e → Bool) (T : L) (x y : Fin e → K)
    (hT : 2 ≤ (minpoly K T).natDegree)
    (hP_deg : (shiftedCauchyClearedPoly M x y).natDegree = (minpoly K T).natDegree)
    (htrace :
      (shiftedCauchyClearedPoly M x y).coeff ((minpoly K T).natDegree - 1) ≠
        (shiftedCauchyClearedPoly M x y).coeff (minpoly K T).natDegree *
          (minpoly K T).coeff ((minpoly K T).natDegree - 1)) :
    Polynomial.aeval T (shiftedCauchyClearedPoly M x y) ≠ 0 ∧
      (shiftedCauchyMatrix M T x y).det ≠ 0 := by
  sorry

/-- **Exact Symbolic Polynomial Characterization of the `T32` Critical 3-Hole Mask:**
In characteristic 2, for the unique degree-4 tridiagonal 3-hole causal staircase
`L_idx = ![0, 0, 1]`, `R_idx = ![1, 2, 2]`, the cleared determinant polynomial
`P_M(X)` is monic of degree `4` with cubic trace coefficient `x 0 + x 2 + y 0 + y 2`
-/
theorem t32_band_three_hole_cleared_poly
    {K : Type*} [Field K] [CharP K 2]
    (x y : Fin 3 → K) :
    let P := shiftedCauchyClearedPoly
      (causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3)) x y
    P.Monic ∧ P.natDegree = 4 ∧ P.coeff 3 = x 0 + x 2 + y 0 + y 2 := by
  sorry

/-- **Complete `T32` (`D = 4`) Causal Sliding-Window Nonsingularity (`e ∈ {1, 2, 3}`):**
In characteristic 2, if `[K(T) : K] = 4`, the separately injective row and column
label families `x` and `y` lie in an additive subgroup `W < K` (such as the 7-bit
`MSB = 0` hyperplane in `GF(256)`), and `(minpoly K T).coeff 3 ∉ W` (such as trace
`0x80`), then *every* causal sliding-window staircase mask across `1 ≤ e ≤ 3` (`30`
total masks: `1` for `e = 1`, `4` for `e = 2`, `25` for `e = 3`; note reducible
masks also factor across independent diagonal blocks) yields a nonsingular repair
matrix over `L`. -/
theorem t32_causal_staircase_nonsingular
    {K L : Type*} [Field K] [CharP K 2] [Field L] [Algebra K L]
    (T : L) (hdeg : (minpoly K T).natDegree = 4)
    (W : AddSubgroup K) (htrace : (minpoly K T).coeff 3 ∉ W)
    {e : ℕ} (he_lo : 1 ≤ e) (he_hi : e ≤ 3)
    (x y : Fin e → K) (hx_inj : Function.Injective x) (hy_inj : Function.Injective y)
    (hxW : ∀ i, x i ∈ W) (hyW : ∀ j, y j ∈ W)
    (L_idx R_idx : Fin e → Fin e) (hcausal : IsCausalStaircase L_idx R_idx) :
    (shiftedCauchyMatrix (causalStaircaseMask L_idx R_idx) T x y).det ≠ 0 := by
  sorry

/-- **Exact Symbolic Polynomial Characterization of the Three `T64` Critical
Degree-8 Four-Hole Masks:**
In characteristic 2, for separately injective row and column label families
`x, y : Fin 4 → K`, the three critical degree-8 four-hole causal staircase masks
have degree-8 cleared determinant polynomials whose leading (`X^8`) and
sub-leading (`X^7`) coefficients satisfy:
- `P₁` (`L = ![0,0,0,1], R = ![1,2,3,3]`): monic of degree `8` with
  `P₁.coeff 7 = x 0 + x 2 + y 1 + y 3`;
- `P₂` (`L = ![0,0,0,1], R = ![2,3,3,3]`): degree `8` with nonzero leading
  coefficient `P₂.coeff 8 = (x 1 + x 2) * (y 1 + y 2) ≠ 0` and `P₂.coeff 7 = 0`;
- `P₃` (`L = ![0,0,1,2], R = ![2,3,3,3]`): monic of degree `8` with
  `P₃.coeff 7 = x 1 + x 3 + y 0 + y 2`. -/
theorem t64_four_hole_critical_deg8_cleared_polys
    {K : Type*} [Field K] [CharP K 2]
    (x y : Fin 4 → K) (hx_inj : Function.Injective x) (hy_inj : Function.Injective y) :
    let P₁ := shiftedCauchyClearedPoly
      (causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![1, 2, 3, 3] : Fin 4 → Fin 4)) x y
    let P₂ := shiftedCauchyClearedPoly
      (causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)) x y
    let P₃ := shiftedCauchyClearedPoly
      (causalStaircaseMask (![0, 0, 1, 2] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)) x y
    (P₁.Monic ∧ P₁.natDegree = 8 ∧ P₁.coeff 7 = x 0 + x 2 + y 1 + y 3) ∧
    (P₂.natDegree = 8 ∧ P₂.coeff 8 = (x 1 + x 2) * (y 1 + y 2) ∧
      P₂.coeff 8 ≠ 0 ∧ P₂.coeff 7 = 0) ∧
    (P₃.Monic ∧ P₃.natDegree = 8 ∧ P₃.coeff 7 = x 1 + x 3 + y 0 + y 2) := by
  sorry

/-- **Complete `T64` (`D = 8`) Four-Hole Critical Degree-8 Nonsingularity (`e = 4`):**
In characteristic 2, if `[K(T) : K] = 8`, separately injective row and column
label families `x, y : Fin 4 → K` lie in an additive subgroup `W < K`, and
`(minpoly K T).coeff 7 ∉ W`, then all three critical degree-8 four-hole causal
staircase masks yield nonsingular `4 × 4`
masked shifted-Cauchy matrices over `L`. -/
theorem t64_four_hole_critical_deg8_nonsingular
    {K L : Type*} [Field K] [CharP K 2] [Field L] [Algebra K L]
    (T : L) (hdeg : (minpoly K T).natDegree = 8)
    (W : AddSubgroup K) (htrace : (minpoly K T).coeff 7 ∉ W)
    (x y : Fin 4 → K) (hx_inj : Function.Injective x) (hy_inj : Function.Injective y)
    (hxW : ∀ i, x i ∈ W) (hyW : ∀ j, y j ∈ W) :
    let M₁ := causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![1, 2, 3, 3] : Fin 4 → Fin 4)
    let M₂ := causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)
    let M₃ := causalStaircaseMask (![0, 0, 1, 2] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)
    (shiftedCauchyMatrix M₁ T x y).det ≠ 0 ∧
    (shiftedCauchyMatrix M₂ T x y).det ≠ 0 ∧
    (shiftedCauchyMatrix M₃ T x y).det ≠ 0 := by
  sorry

/-- **Non-Vacuity Witness for `GF(256)`-Base `T32` (`D = 4`) and `T64` (`D = 8`)
Trace-Mismatch Regimes:**
There exist a characteristic-2 finite field `K` of order `256`, field extensions
`L₃₂/K` and `L₆₄/K` with elements `T₃₂ ∈ L₃₂` (`[K(T₃₂) : K] = 4`) and
`T₆₄ ∈ L₆₄` (`[K(T₆₄) : K] = 8`), an additive subgroup `W < K` avoiding both
`(minpoly K T₃₂).coeff 3` and `(minpoly K T₆₄).coeff 7`, and separately injective
row and column label families `x, y : Fin 4 → K` inside `W` simultaneously
realizing the hypotheses of `t32_causal_staircase_nonsingular` and
`t64_four_hole_critical_deg8_nonsingular`. -/
theorem nonvacuous_t32_and_t64_trace_mismatch :
    ∃ (K L₃₂ L₆₄ : Type) (_ : Field K) (_ : CharP K 2) (_ : Fintype K)
      (_ : Field L₃₂) (_ : Algebra K L₃₂) (_ : Field L₆₄) (_ : Algebra K L₆₄)
      (T₃₂ : L₃₂) (T₆₄ : L₆₄) (W : AddSubgroup K) (x y : Fin 4 → K),
      Fintype.card K = 256 ∧
      (minpoly K T₃₂).natDegree = 4 ∧
      (minpoly K T₆₄).natDegree = 8 ∧
      (minpoly K T₃₂).coeff 3 ∉ W ∧
      (minpoly K T₆₄).coeff 7 ∉ W ∧
      Function.Injective x ∧ Function.Injective y ∧
      (∀ i, x i ∈ W) ∧ (∀ j, y j ∈ W) := by
  sorry

/-! ## 3. Specified `R4` / `R6` Rolling Coefficient Rank Ceilings & Sticky-Tail Cauchy Overflow -/

/-- General single-bank / multi-bank rolling frequency rule
`f_r = f_bank(r / L) + (r % L) * (65535 / L)` (`v2_primitives.cpp:416-420`). -/
@[expose] def r4FreqGeneral (L : ℕ) (f_bank : ℕ → ℕ) (repair_ord : ℕ) : ℕ :=
  f_bank (repair_ord / L) + (repair_ord % L) * (65535 / L)

/-- Production bank base-frequency schedule `base_scale * (1 + q_bank % B_period)`
(`v2_primitives.cpp:411-414`). -/
@[expose] def r4BankBaseFreq (base_scale B_period q_bank : ℕ) : ℕ :=
  base_scale * (1 + q_bank % B_period)

/-- Production `R4`/`R6` rolling frequency `r4_freq(p, repair_ord)` (`v2_primitives.cpp:416-420`). -/
@[expose] def r4Freq (L base_scale B_period repair_ord : ℕ) : ℕ :=
  r4FreqGeneral L (r4BankBaseFreq base_scale B_period) repair_ord

/-- General `R4`/`R6` rolling repair coefficient `c_{r, s} ∈ L_ext` (`GF(2^32)`) combining the
cyclic `GF(2^16)` exponential `g^((f_r * (s % 65535)) % 65535)` with the `m`-term moving-window
polynomial moment sum `∑_{i < m} a_{r, i} * (coord (s % W))^i` (`v2_primitives.cpp:473-496`). -/
@[expose] def r4CoeffGeneral
    {K L_ext : Type*} [CommSemiring K] [CommRing L_ext] [Algebra K L_ext]
    (L W m : ℕ) (f_bank : ℕ → ℕ) (g : K) (coord : ℕ → K)
    (a : ℕ → Fin m → L_ext) (r s : ℕ) : L_ext :=
  algebraMap K L_ext (g ^ ((r4FreqGeneral L f_bank r * (s % 65535)) % 65535)) +
    ∑ i : Fin m, a r i * algebraMap K L_ext ((coord (s % W)) ^ (i : ℕ))

/-- Production `R4`/`R6` rolling repair coefficient `r4_coeff` (`v2_primitives.cpp:473-496`). -/
@[expose] def r4Coeff
    {K L_ext : Type*} [CommSemiring K] [CommRing L_ext] [Algebra K L_ext]
    (L base_scale B_period W m : ℕ) (g : K) (coord : ℕ → K)
    (a : ℕ → Fin m → L_ext) (r s : ℕ) : L_ext :=
  r4CoeffGeneral L W m (r4BankBaseFreq base_scale B_period) g coord a r s

/-- `R × E` rolling repair submatrix evaluated on repair ordinals `rOrd` and source sequence
numbers `sSeq` for an arbitrary bank-frequency schedule `f_bank`. -/
@[expose] def r4RollingMatrixGeneral
    {K L_ext : Type*} [CommSemiring K] [CommRing L_ext] [Algebra K L_ext]
    {R E : ℕ} (L W m : ℕ) (f_bank : ℕ → ℕ) (g : K) (coord : ℕ → K)
    (a : ℕ → Fin m → L_ext) (rOrd : Fin R → ℕ) (sSeq : Fin E → ℕ) :
    Matrix (Fin R) (Fin E) L_ext :=
  Matrix.of fun i u => r4CoeffGeneral L W m f_bank g coord a (rOrd i) (sSeq u)

/-- `R × E` production `R4`/`R6` rolling repair submatrix on repair ordinals `rOrd` and source
sequence numbers `sSeq`. -/
@[expose] def r4RollingMatrix
    {K L_ext : Type*} [CommSemiring K] [CommRing L_ext] [Algebra K L_ext]
    {R E : ℕ} (L base_scale B_period W m : ℕ) (g : K) (coord : ℕ → K)
    (a : ℕ → Fin m → L_ext) (rOrd : Fin R → ℕ) (sSeq : Fin E → ℕ) :
    Matrix (Fin R) (Fin E) L_ext :=
  r4RollingMatrixGeneral L W m (r4BankBaseFreq base_scale B_period) g coord a rOrd sSeq

/-- Top-bit-separated `m × w` Cauchy overflow matrix `C_{i,j} = ((τ + rowOff i) + srcCoord j)⁻¹`,
modeling `x_k = 0x80000000 | k = τ + rowOff_i` and `y_s = srcCoord_j` (`v2_primitives.hpp:235-242`). -/
@[expose] noncomputable def topBitCauchyMatrix
    {L : Type*} [Field L] {m w : ℕ}
    (τ : L) (rowOff : Fin m → L) (srcCoord : Fin w → L) : Matrix (Fin m) (Fin w) L :=
  Matrix.of fun i j => ((τ + rowOff i) + srcCoord j)⁻¹

/-- Encoder scheduling state for Serval's hybrid rolling + sticky-tail Cauchy overflow emitter. -/
structure HybridStickyState where
  rolling_next : ℕ
  endpoint_rolling_emits : ℕ
  cauchy_next : ℕ
  tail_mode : Bool

/-- Source-insertion state transition: resets per-endpoint rolling count, Cauchy ordinal, and
sticky `tail_mode` while preserving the global `rolling_next` bank cursor. -/
@[expose] def hybridAddSourceStep (st : HybridStickyState) : HybridStickyState :=
  { st with endpoint_rolling_emits := 0, cauchy_next := 0, tail_mode := false }

/-- Single repair-emission state transition: emits a rolling repair (`Sum.inl rolling_next`) only
when `!tail_mode`, `!req_tail`, and `endpoint_rolling_emits < rolling_budget`; otherwise freezes
`rolling_next`, latches `tail_mode` on `req_tail`, and emits Cauchy ordinal `Sum.inr cauchy_next`. -/
@[expose] def hybridEmitStep
    (rolling_budget : ℕ) (req_tail : Bool) (st : HybridStickyState) :
    HybridStickyState × (ℕ ⊕ ℕ) :=
  if !st.tail_mode && !req_tail && decide (st.endpoint_rolling_emits < rolling_budget) then
    ({ st with
        rolling_next := st.rolling_next + 1
        endpoint_rolling_emits := st.endpoint_rolling_emits + 1 },
     Sum.inl st.rolling_next)
  else
    ({ st with
        cauchy_next := st.cauchy_next + 1
        tail_mode := st.tail_mode || req_tail },
     Sum.inr st.cauchy_next)

/-- State after executing `k` sequential non-tail repair emissions (`req_tail = false`). -/
@[expose] def hybridRollingStepState (rolling_budget : ℕ) :
    HybridStickyState → ℕ → HybridStickyState
  | st, 0 => st
  | st, k + 1 =>
      (hybridEmitStep rolling_budget false (hybridRollingStepState rolling_budget st k)).1

/-- Execute a burst of `m` sticky-tail repair emissions (`req_tail = true`) at a fixed endpoint. -/
@[expose] def hybridStickyTailBurst (rolling_budget : ℕ) :
    HybridStickyState → ℕ → HybridStickyState
  | st, 0 => st
  | st, m + 1 =>
      hybridStickyTailBurst rolling_budget (hybridEmitStep rolling_budget true st).1 m

/-- **Seed-Independent Single-Bank Stride-`L` Rolling Rank Ceiling (`rank ≤ m + 1`):**
For *every* bank base-frequency function `f_bank` and *every* polynomial-moment matrix `a_{r,i}`
(independently of PRF `code_seed` and `session_epoch`), whenever `L ∣ 65535`, `g ^ 65535 = 1`, and
all selected rolling repair ordinals `rOrd i` belong to a single bank `q` (`rOrd i / L = q`), the
rolling submatrix evaluated on any stride-`L` erasure sequence `s_u = s₀ + u * L` factors through
an `(m + 1)`-dimensional intermediate space (`1` shared bank exponential vector plus `m` polynomial
moment vectors) and therefore has rank at most `m + 1` (`≤ 5` in `R4`, `≤ 7` in `R6`). -/
theorem r4_single_bank_equal_residue_rank_le
    {K L_ext : Type*} [CommRing K] [Field L_ext] [Algebra K L_ext]
    {R E : ℕ} (L W m q s₀ : ℕ) (hL : L ∣ 65535)
    (f_bank : ℕ → ℕ) (g : K) (hg : g ^ 65535 = 1)
    (coord : ℕ → K) (a : ℕ → Fin m → L_ext)
    (rOrd : Fin R → ℕ) (hbank : ∀ i : Fin R, rOrd i / L = q) :
    (r4RollingMatrixGeneral L W m f_bank g coord a rOrd
      (fun u : Fin E => s₀ + u.1 * L)).rank ≤ m + 1 := by
  sorry

/-- **Specified `R4`/`R6` Encoder Singularity on an Admissible Stride-`L` Streaming Schedule:**
On an explicit admissible causal schedule — `m + 2` in-window stride-`L` erasures
`s_u = s₀ + u * L < W` (`0 < L`, `L ∣ 65535`) followed by `m + 2` sequential non-tail rolling
emissions from bank `q` (`st.rolling_next = q * L + j₀`, `j₀ + (m + 2) ≤ L`, within
`rolling_budget`) — `hybridEmitStep` emits `m + 2` distinct bank-`q` rolling ordinals `rOrd`, and
the resulting `(m + 2) × (m + 2)` repair submatrix generated by `r4RollingMatrix` has
`rank ≤ m + 1`, `det = 0`, and a nonzero right-nullvector `M *ᵥ v = 0` for *every* `base_scale`,
`B_period`, `coord`, and PRF moment matrix `a`. -/
theorem r4_single_bank_admissible_schedule_singular
    {K L_ext : Type*} [CommRing K] [Field L_ext] [Algebra K L_ext]
    (L base_scale B_period W m q j₀ s₀ rolling_budget : ℕ)
    (hL_pos : 0 < L) (hL : L ∣ 65535)
    (hj : j₀ + (m + 2) ≤ L)
    (hs_win : ∀ u : Fin (m + 2), s₀ + u.1 * L < W)
    (st : HybridStickyState)
    (htail : st.tail_mode = false)
    (hstart : st.rolling_next = q * L + j₀)
    (hbud : st.endpoint_rolling_emits + (m + 2) ≤ rolling_budget)
    (g : K) (hg : g ^ 65535 = 1)
    (coord : ℕ → K) (a : ℕ → Fin m → L_ext) :
    let rOrd : Fin (m + 2) → ℕ := fun i => q * L + j₀ + i.1
    let sSeq : Fin (m + 2) → ℕ := fun u => s₀ + u.1 * L
    let M := r4RollingMatrix L base_scale B_period W m g coord a rOrd sSeq
    Function.Injective rOrd ∧
    Function.Injective sSeq ∧
    (∀ u : Fin (m + 2), sSeq u < W) ∧
    (∀ i : Fin (m + 2),
      (hybridEmitStep rolling_budget false
        (hybridRollingStepState rolling_budget st i.1)).2 = Sum.inl (rOrd i) ∧
      rOrd i / L = q) ∧
    M.rank ≤ m + 1 ∧
    M.det = 0 ∧
    (∃ v : Fin (m + 2) → L_ext, v ≠ 0 ∧ M *ᵥ v = 0) := by
  sorry

/-- **Global Multi-Bank Rolling Rank Ceiling at `W = 2048` (`L = 85, B_period = 24`):**
At Serval's `W = 2048` profile (`L = 85`, `base_scale = 1`, `B_period = 24`,
`v2_primitives.cpp:381-389`), across *all* rolling repair ordinals `r ∈ ℕ` (spanning arbitrarily
many banks), `r4Freq 85 1 24 r` takes at most `24 * 85 = 2040` distinct values, bounding total
rolling rank by `2040 + m` (`≤ 2044 < 2048` for `R4`, `≤ 2046 < 2048` for `R6`) and forcing every
`2048 × 2048` full-window rolling matrix (`m ≤ 7`) to have `det = 0`. -/
theorem r4_w2048_global_rolling_rank_lt_window
    {K L_ext : Type*} [CommRing K] [Field L_ext] [Algebra K L_ext]
    (g : K) (coord : ℕ → K) :
    (∀ {R E : ℕ} (m : ℕ) (a : ℕ → Fin m → L_ext)
      (rOrd : Fin R → ℕ) (sSeq : Fin E → ℕ),
      (r4RollingMatrix 85 1 24 2048 m g coord a rOrd sSeq).rank ≤ 2040 + m) ∧
    (∀ {R : ℕ} (a4 : ℕ → Fin 4 → L_ext) (rOrd : Fin R → ℕ) (sBase : ℕ),
      let M4 := r4RollingMatrix 85 1 24 2048 4 g coord a4 rOrd (fun u : Fin 2048 => sBase + u.1)
      M4.rank ≤ 2044 ∧ M4.rank < 2048) ∧
    (∀ {R : ℕ} (a6 : ℕ → Fin 6 → L_ext) (rOrd : Fin R → ℕ) (sBase : ℕ),
      let M6 := r4RollingMatrix 85 1 24 2048 6 g coord a6 rOrd (fun u : Fin 2048 => sBase + u.1)
      M6.rank ≤ 2046 ∧ M6.rank < 2048) ∧
    (∀ {m : ℕ} (_hm : m ≤ 7) (a : ℕ → Fin m → L_ext)
      (rOrd : Fin 2048 → ℕ) (sBase : ℕ),
      (r4RollingMatrix 85 1 24 2048 m g coord a rOrd
        (fun u : Fin 2048 => sBase + u.1)).det = 0) := by
  sorry

/-- **Top-Bit Cauchy Overflow Restores Full Rank (`m + 2`) on Admissible Stride-`L` Schedules
(With Concrete `GF(2^16) ↪ GF(2^32)` `W = 2048, L = 85` `R4` Witness):**
1. *(General Symbolic Restoration)* On the exact same admissible in-window stride-`L` erasure
   schedule `s_u = s₀ + u * L < W` (`0 < L`) where single-bank `R4`/`R6` rolling parity is
   deterministically singular (`rank ≤ m + 1`), latching sticky-tail Cauchy overflow
   (`hybridStickyTailBurst`) freezes `rolling_next`, advances `cauchy_next` by `m + 2`, and — for
   any top-bit coset shift `τ ∈ L_ext` outside `Set.range (algebraMap K L_ext)` with injective
   `K`-valued row offsets and window coordinates — produces an `(m + 2) × (m + 2)` Cauchy overflow
   matrix with all denominators nonzero, `det ≠ 0`, and full rank `m + 2`.
2. *(Concrete `GF(2^16) ↪ GF(2^32)` Witness)* There exist finite fields `K` of order `65536`
   (`GF(2^16)`) and `L_ext` of order `4294967296` (`GF(2^32)`), a nontrivial root `g ∈ K` with
   `g ≠ 1` and `g ^ 65535 = 1`, a coset shift `τ ∉ Set.range (algebraMap K L_ext)`, and injective
   row/window coordinates such that on the `6`-packet stride-`85` erasure set `s_u = u * 85 < 2048`,
   single-bank `R4` rolling (`m = 4`) has `det = 0` for **every** moment matrix `a`, whereas top-bit
   Cauchy overflow on the same `6` erasures has `det ≠ 0` and full `rank = 6`. -/
theorem r4_cauchy_overflow_restores_full_rank :
    (∀ {K L_ext : Type} [Field K] [Field L_ext] [CharP L_ext 2] [Algebra K L_ext]
      (L W m s₀ rolling_budget : ℕ),
      0 < L →
      (∀ u : Fin (m + 2), s₀ + u.1 * L < W) →
      ∀ (st : HybridStickyState)
        (τ : L_ext), τ ∉ Set.range (algebraMap K L_ext) →
      ∀ (rowOff : Fin (m + 2) → K), Function.Injective rowOff →
      ∀ (coord : ℕ → K),
        (∀ {x y : ℕ}, x < W → y < W → coord x = coord y → x = y) →
        let st' := hybridStickyTailBurst rolling_budget st (m + 2)
        let rowOffL : Fin (m + 2) → L_ext := fun i => algebraMap K L_ext (rowOff i)
        let srcCoordL : Fin (m + 2) → L_ext :=
          fun u => algebraMap K L_ext (coord ((s₀ + u.1 * L) % W))
        let C := topBitCauchyMatrix τ rowOffL srcCoordL
        st'.rolling_next = st.rolling_next ∧
        st'.cauchy_next = st.cauchy_next + (m + 2) ∧
        st'.tail_mode = true ∧
        (∀ i u : Fin (m + 2), (τ + rowOffL i) + srcCoordL u ≠ 0) ∧
        C.det ≠ 0 ∧
        C.rank = m + 2) ∧
    (∃ (K L_ext : Type) (_ : Field K) (_ : Fintype K)
      (_ : Field L_ext) (_ : Fintype L_ext) (_ : CharP L_ext 2) (_ : Algebra K L_ext)
      (g : K) (τ : L_ext) (rowOff : Fin 6 → K) (coord : ℕ → K),
      Fintype.card K = 65536 ∧
      Fintype.card L_ext = 4294967296 ∧
      g ≠ 1 ∧
      g ^ 65535 = 1 ∧
      τ ∉ Set.range (algebraMap K L_ext) ∧
      Function.Injective rowOff ∧
      (∀ {x y : ℕ}, x < 2048 → y < 2048 → coord x = coord y → x = y) ∧
      (∀ a : ℕ → Fin 4 → L_ext,
        (r4RollingMatrix 85 1 24 2048 4 g coord a
          (fun i : Fin 6 => i.1) (fun u : Fin 6 => u.1 * 85)).det = 0) ∧
      (topBitCauchyMatrix τ
        (fun i : Fin 6 => algebraMap K L_ext (rowOff i))
        (fun u : Fin 6 => algebraMap K L_ext (coord ((u.1 * 85) % 2048)))).det ≠ 0) := by
  sorry

/-! ## 4. Sharp Width-`128` 3-Row Byte Priority Code, Involution Bound & Promoted `GF(2^32)` Row -/

/-- Reciprocal node `z_j = (τ + y_j)⁻¹` for a packet coordinate `y_j ∈ H` shifted by a coset
offset `τ ∉ H`. -/
@[expose] noncomputable def priorityReciprocalNode {F : Type*} [Field F] (τ y : F) : F :=
  (τ + y)⁻¹

/-- `3 × n` generator matrix of the sharp width-`128` 3-row byte priority code
(`2 ALL + 1 SCOPED`): rows `0` and `1` (`ALL`) carry `(1, z_j)` for every packet `j`, while row `2`
(`SCOPED` / `HIGH_ONLY`) carries `z_j ^ 2` when `isHigh j = true` and `0` when
`isHigh j = false`, where `z_j = (τ + y_j)⁻¹`. -/
@[expose] noncomputable def priorityWidth128Generator {F : Type*} [Field F] {n : ℕ}
    (τ : F) (y : Fin n → F) (isHigh : Fin n → Bool) : Matrix (Fin 3) (Fin n) F :=
  Matrix.of fun r j =>
    let z := priorityReciprocalNode τ (y j)
    match r with
    | ⟨0, _⟩ => 1
    | ⟨1, _⟩ => z
    | ⟨2, _⟩ => if isHigh j then z ^ 2 else 0

/-- Arbitrary 3-row `(2 ALL + 1 SCOPED)` fixed-position generator matrix on `n` packet slots:
given per-slot column coefficients `G : Matrix (Fin 3) (Fin n) F` and a dynamic priority mask
`isHigh : Fin n → Bool`, rows `0` and `1` (`ALL`) apply `(G 0 j, G 1 j)` to every packet while
row `2` (`SCOPED`) applies `G 2 j` on `HIGH` packets (`isHigh j = true`) and `0` on `LOW` packets
(`isHigh j = false`). -/
@[expose] def scopedThreeRowMatrix {F : Type*} [Zero F] {n : ℕ}
    (G : Matrix (Fin 3) (Fin n) F) (isHigh : Fin n → Bool) : Matrix (Fin 3) (Fin n) F :=
  Matrix.of fun r j =>
    match r with
    | ⟨0, _⟩ => G 0 j
    | ⟨1, _⟩ => G 1 j
    | ⟨2, _⟩ => if isHigh j then G 2 j else 0

/-- Bipartite-matching (Hall-marriage) admissibility for a `k × k` repair-row vs erased-column
minor of a 3-row `(2 ALL + 1 SCOPED)` priority code: rows `0` and `1` cover all packets, while
row `2` covers only `HIGH` packets (`isHigh j = true`), so there exists a bijective row-to-column
matching `σ : Equiv.Perm (Fin k)` placing every selected scoped row on a `HIGH` column. -/
@[expose] def IsPriorityHallAdmissible {n k : ℕ}
    (isHigh : Fin n → Bool) (rowSel : Fin k → Fin 3) (colSel : Fin k → Fin n) : Prop :=
  ∃ σ : Equiv.Perm (Fin k), ∀ i : Fin k,
    rowSel i = ⟨2, by decide⟩ → isHigh (colSel (σ i)) = true

/-- Promoted extension-field (`GF(2^32)`) scoped tail row over base-field (`GF(2^8)`) packet
coordinates `y : Fin U → K`: assigns `(τ + algebraMap K L (y u))⁻¹` on scoped unknowns
(`isScoped u = true`) and `0` on unscoped unknowns (`isScoped u = false`). -/
@[expose] noncomputable def promotedScopedRow
    {K L : Type*} [Field K] [Field L] [Algebra K L] {U : ℕ}
    (τ : L) (y : Fin U → K) (isScoped : Fin U → Bool) : Fin U → L :=
  fun u => if isScoped u then (τ + algebraMap K L (y u))⁻¹ else 0

/-- Vertical augmentation of an `R × U` base-field (`GF(2^8)`) repair matrix `M_prev` (lifted to
`L`) by a single promoted extension-field (`GF(2^32)`) scoped tail row at row index `Sum.inr ()`. -/
@[expose] noncomputable def augmentScopedRowMatrix
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {R U : ℕ} (M_prev : Matrix (Fin R) (Fin U) K)
    (τ : L) (y : Fin U → K) (isScoped : Fin U → Bool) :
    Matrix (Fin R ⊕ Unit) (Fin U) L :=
  Matrix.of fun r u =>
    match r with
    | Sum.inl i => algebraMap K L (M_prev i u)
    | Sum.inr () => promotedScopedRow τ y isScoped u

/-- **Sharp Width-`128` 3-Row Byte Priority Code Nonsingularity (`2 ALL + 1 SCOPED`):**
1. *(Symbolic Char-`2` Hyperplane Theorem)* Over any characteristic-`2` field `F` with an additive
   subgroup `H ≤ F`, coset shift `τ ∉ H`, and injective coordinates `y : Fin n → F` landing in `H`,
   every square `k × k` minor (`1 ≤ k ≤ 3`, and `k = 0`) of `priorityWidth128Generator τ y isHigh`
   selected by injective `rowSel : Fin k → Fin 3` and `colSel : Fin k → Fin n` is nonsingular
   (`det ≠ 0`) **if and only if** `IsPriorityHallAdmissible isHigh rowSel colSel` holds.
2. *(Concrete `GF(256)` Width-`128` Instantiation)* There exists a characteristic-`2` finite field
   `F` of order `256` (`GF(2^8)`), an index-`2` additive hyperplane `H ≤ F` of order `128`, a coset
   shift `τ ∉ H`, and `128` distinct coordinates `y : Fin 128 → F` in `H` satisfying full
   Hall-admissible `1×1`, `2×2`, and `3×3` minor nonsingularity across all `2^128` priority masks. -/
theorem priority_gf256_width128_admissible_minors_nonsingular :
    (∀ {F : Type} [Field F] [CharP F 2] {n : ℕ}
      (H : AddSubgroup F) (τ : F), τ ∉ H →
      ∀ (y : Fin n → F), Function.Injective y → (∀ j : Fin n, y j ∈ H) →
      ∀ (isHigh : Fin n → Bool) (k : ℕ)
        (rowSel : Fin k → Fin 3) (colSel : Fin k → Fin n),
        Function.Injective rowSel → Function.Injective colSel →
        (((priorityWidth128Generator τ y isHigh).submatrix rowSel colSel).det ≠ 0 ↔
          IsPriorityHallAdmissible isHigh rowSel colSel)) ∧
    (∃ (F : Type) (_ : Field F) (_ : Fintype F) (_ : CharP F 2)
      (H : AddSubgroup F) (τ : F) (y : Fin 128 → F),
      Fintype.card F = 256 ∧
      Nat.card H = 128 ∧
      τ ∉ H ∧
      Function.Injective y ∧
      (∀ j : Fin 128, y j ∈ H) ∧
      ∀ (isHigh : Fin 128 → Bool) (k : ℕ)
        (rowSel : Fin k → Fin 3) (colSel : Fin k → Fin 128),
        Function.Injective rowSel → Function.Injective colSel →
        (((priorityWidth128Generator τ y isHigh).submatrix rowSel colSel).det ≠ 0 ↔
          IsPriorityHallAdmissible isHigh rowSel colSel)) := by
  sorry

/-- **Unconditional Width `≤ 2^(m - 1)` Impossibility Bound for 3-Row `(2 ALL + 1 SCOPED)` Codes:**
Over **any** finite field `F` of cardinality `2^m` (`m ≥ 2`), if an arbitrary 3-row
`(2 ALL + 1 SCOPED)` fixed-position generator `G : Matrix (Fin 3) (Fin n) F` satisfies nonsingular
recovery on every Hall-admissible `1×1`, `2×2`, and `3×3` minor across dynamic priority assignments
`isHigh : Fin n → Bool`, then `n ≤ 2^(m - 1)`. In particular, over `GF(256)` (`m = 8`), no 3-row
`(2 ALL + 1 SCOPED)` byte code can exceed width `128`, proving `priorityWidth128Generator` is
strictly sharp. -/
theorem priority_two_all_one_scoped_width_le_half_card
    {F : Type*} [Field F] [Fintype F]
    (m n : ℕ) (hm : 2 ≤ m) (hcard : Fintype.card F = 2 ^ m)
    (G : Matrix (Fin 3) (Fin n) F)
    (hHall : ∀ (isHigh : Fin n → Bool) (k : ℕ)
      (rowSel : Fin k → Fin 3) (colSel : Fin k → Fin n),
      Function.Injective rowSel →
      Function.Injective colSel →
      IsPriorityHallAdmissible isHigh rowSel colSel →
      ((scopedThreeRowMatrix G isHigh).submatrix rowSel colSel).det ≠ 0) :
    n ≤ 2 ^ (m - 1) := by
  sorry

/-- **Promoted `GF(2^32)` Scoped Tail Row Strict Rank Increment (`deg ≤ 3 < 4 ≤ deg minpoly_K τ`):**
Let `M_prev : Matrix (Fin R) (Fin U) K` be an `R × U` base-field (`GF(2^8)`) repair matrix, let
`τ : L` be an extension-field shift (`τ = x_tail + B ∈ GF(2^32)`) whose minimal polynomial over `K`
has degree at least `4`, and let `w : Fin U → K` be a base-field right-nullvector (`M_prev *ᵥ w = 0`)
supported on a set `S` of at most `4` scoped unknowns (`S.card ≤ 4`, `∀ u ∈ S, isScoped u = true`,
`∀ u ∉ S, w u = 0`) containing at least one nonzero entry (`u₀ ∈ S`, `w u₀ ≠ 0`) with distinct
intra-block coordinates (`Set.InjOn y S`). Then:
1. Every promoted denominator `τ + algebraMap K L (y u)` is nonzero (`u : Fin U`);
2. The promoted scoped tail row `promotedScopedRow τ y isScoped` pairs to a nonzero scalar against
   the lifted nullvector `w_L u = algebraMap K L (w u)`; and
3. Augmenting `M_prev` by that single promoted scoped tail row strictly increases matrix rank over
   `L`: `(augmentScopedRowMatrix M_prev τ y isScoped).rank = (M_prev.map (algebraMap K L)).rank + 1`. -/
theorem promoted_gf32_scoped_tail_row_rank_increment
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {R U : ℕ} (M_prev : Matrix (Fin R) (Fin U) K)
    (τ : L) (hτ_deg : 4 ≤ (minpoly K τ).natDegree)
    (y : Fin U → K) (isScoped : Fin U → Bool)
    (w : Fin U → K) (hw_null : M_prev *ᵥ w = 0)
    (S : Finset (Fin U)) (hS_card : S.card ≤ 4)
    (hS_scoped : ∀ u ∈ S, isScoped u = true)
    (hw_supp : ∀ u : Fin U, u ∉ S → w u = 0)
    (hy_inj : Set.InjOn y (S : Set (Fin U)))
    (u₀ : Fin U) (hu₀_mem : u₀ ∈ S) (hw_u₀ : w u₀ ≠ 0) :
    let w_L : Fin U → L := fun u => algebraMap K L (w u)
    let r_prom : Fin U → L := promotedScopedRow τ y isScoped
    (∀ u : Fin U, τ + algebraMap K L (y u) ≠ 0) ∧
    dotProduct r_prom w_L ≠ 0 ∧
    (augmentScopedRowMatrix M_prev τ y isScoped).rank =
      (M_prev.map (algebraMap K L)).rank + 1 := by
  sorry

/-! ## 5. Tiered Pure-XOR CRT-Bucket, Odd-Power Moment & `GF(2^32)` Cauchy Bounds -/

/-- Three-bank CRT residue map `s ↦ (s % m0, s % m1, s % m2)` for positive bank sizes. -/
@[expose] def crtResidueTriple (m0 m1 m2 : ℕ) (hm0 : 0 < m0) (hm1 : 0 < m1) (hm2 : 0 < m2)
    (s : ℕ) : Fin m0 × Fin m1 × Fin m2 :=
  (⟨s % m0, Nat.mod_lt s hm0⟩,
   ⟨s % m1, Nat.mod_lt s hm1⟩,
   ⟨s % m2, Nat.mod_lt s hm2⟩)

/-- Three-bank pure-XOR CRT bucket-incidence matrix `H ∈ R^((m0 + m1 + m2) × E)` placing `1` at
`s % m0` in Bank 0, `m0 + (s % m1)` in Bank 1, and `m0 + m1 + (s % m2)` in Bank 2. -/
@[expose] def crtIncidenceMatrix {R : Type*} [Semiring R]
    (m0 m1 m2 : ℕ) {E : ℕ} (sSeq : Fin E → ℕ) :
    Matrix (Fin (m0 + m1 + m2)) (Fin E) R :=
  Matrix.of fun row u =>
    let s := sSeq u
    if row.1 < m0 then
      if row.1 = s % m0 then 1 else 0
    else if row.1 < m0 + m1 then
      if row.1 - m0 = s % m1 then 1 else 0
    else
      if row.1 - (m0 + m1) = s % m2 then 1 else 0

/-- Bare three-bank CRT repair coefficient `w0 (s % m0) + w1 (s % m1) + w2 (s % m2)`. -/
@[expose] def crtBareCoeff {R : Type*} [AddCommMonoid R]
    (m0 m1 m2 : ℕ) (w0 w1 w2 : ℕ → R) (s : ℕ) : R :=
  w0 (s % m0) + w1 (s % m1) + w2 (s % m2)

/-- `Serval v3` rolling repair coefficient combining three-bank CRT bucket parity with the four
odd-power moments `{y_s^1, y_s^3, y_s^5, y_s^7}` (`y_s ≠ 0`). -/
@[expose] def crtOddMom4Coeff {K : Type*} [CommRing K]
    (m0 m1 m2 : ℕ) (w0 w1 w2 : ℕ → K) (wm : Fin 4 → K) (y : ℕ → K) (s : ℕ) : K :=
  crtBareCoeff m0 m1 m2 w0 w1 w2 s +
    wm 0 * (y s) ^ 1 + wm 1 * (y s) ^ 3 + wm 2 * (y s) ^ 5 + wm 3 * (y s) ^ 7

/-- Canonical 4-packet bare-CRT stopping set `T_4(2k) = (0, k(2k - 1), k(2k + 1), 4k^2)` for
`(2k - 1, 2k, 2k + 1)` (yielding `(0, 120, 136, 256)` at `k = 8` for `(15, 16, 17)`). -/
@[expose] def crtBest4Seq (k : ℕ) : Fin 4 → ℕ :=
  ![0, k * (2 * k - 1), k * (2 * k + 1), 4 * k * k]

/-- **Universal `(2k - 1, 2k, 2k + 1)` Coprimality & CRT Bijection (`k ≥ 1`):**
Every consecutive centered triple `(2k - 1, 2k, 2k + 1)` — including Tier 0 `(15, 16, 17)` (`k = 8`),
Tier 1 `(63, 64, 65)` (`k = 32`), and Tier 2 `(127, 128, 129)` (`k = 64`) — is pairwise coprime and
maps `Fin ((2k - 1)(2k)(2k + 1))` bijectively onto `Fin (2k - 1) × Fin (2k) × Fin (2k + 1)`. -/
theorem crt_tiered_triple_coprime_and_bijective (k : ℕ) (hk : 1 ≤ k) :
    let m0 := 2 * k - 1
    let m1 := 2 * k
    let m2 := 2 * k + 1
    Nat.Coprime m0 m1 ∧
    Nat.Coprime m1 m2 ∧
    Nat.Coprime m0 m2 ∧
    Function.Bijective
      (fun s : Fin (m0 * m1 * m2) =>
        crtResidueTriple m0 m1 m2
          (Nat.sub_pos_of_lt (Nat.mul_le_mul_left 2 hk))
          (Nat.mul_pos Nat.zero_lt_two hk)
          (Nat.succ_pos (2 * k)) s.1) := by
  sorry

/-- **Three-Bank Characteristic-2 `M - 2` Rank Ceiling & Lossless `(M - 2)`-Slot Parity Fold:**
Over any characteristic-2 field `F`, two independent cross-bank parity relations bound the rank of
every bare CRT incidence matrix `H` and weighted repair matrix `W_rep * H` by `m0 + m1 + m2 - 2`,
and folding the redundant terminal buckets `m1 - 1` and `m2 - 1` into Bank 0 preserves every repair
coefficient `crtBareCoeff` bit-identically with `w1' (m1 - 1) = 0` and `w2' (m2 - 1) = 0`. -/
theorem crt_three_bank_rank_le_and_parity_fold
    {F : Type*} [Field F] [CharP F 2]
    (m0 m1 m2 : ℕ) (hm0 : 1 ≤ m0) (hm1 : 1 ≤ m1) (hm2 : 1 ≤ m2) :
    (∀ {R E : ℕ} (sSeq : Fin E → ℕ)
      (W_rep : Matrix (Fin R) (Fin (m0 + m1 + m2)) F),
      (crtIncidenceMatrix (R := F) m0 m1 m2 sSeq).rank ≤ m0 + m1 + m2 - 2 ∧
      (W_rep * crtIncidenceMatrix (R := F) m0 m1 m2 sSeq).rank ≤ m0 + m1 + m2 - 2) ∧
    (∀ (w0 w1 w2 : ℕ → F) (s : ℕ),
      let w0' : ℕ → F := fun i => w0 i + w1 (m1 - 1) + w2 (m2 - 1)
      let w1' : ℕ → F := fun j => if j = m1 - 1 then 0 else w1 j + w1 (m1 - 1)
      let w2' : ℕ → F := fun k => if k = m2 - 1 then 0 else w2 k + w2 (m2 - 1)
      w1' (m1 - 1) = 0 ∧
      w2' (m2 - 1) = 0 ∧
      crtBareCoeff m0 m1 m2 w0' w1' w2' s = crtBareCoeff m0 m1 m2 w0 w1 w2 s) := by
  sorry

/-- **Bare-CRT Stopping-Set Singularity on `T_4(2k) = (0, k(2k - 1), k(2k + 1), 4k^2)`:**
For every `k ≥ 1`, `crtBest4Seq k` is strictly increasing, lies in the characteristic-2 right kernel
of `crtIncidenceMatrix (2k - 1) (2k) (2k + 1)` against `(1, 1, 1, 1)`, and forces `det = 0` on every
`4 × 4` bare-CRT repair matrix regardless of per-bucket weights `(w0, w1, w2)`. -/
theorem crt_best4_kernel_singular_without_moments
    {F : Type*} [Field F] [CharP F 2] (k : ℕ) (hk : 1 ≤ k) :
    let m0 := 2 * k - 1
    let m1 := 2 * k
    let m2 := 2 * k + 1
    crtBest4Seq k 0 < crtBest4Seq k 1 ∧
    crtBest4Seq k 1 < crtBest4Seq k 2 ∧
    crtBest4Seq k 2 < crtBest4Seq k 3 ∧
    (crtIncidenceMatrix (R := F) m0 m1 m2 (crtBest4Seq k)).mulVec (fun _ => 1) = 0 ∧
    (∀ (w0 w1 w2 : Fin 4 → ℕ → F),
      (Matrix.of fun r u => crtBareCoeff m0 m1 m2 (w0 r) (w1 r) (w2 r) (crtBest4Seq k u)).det = 0) := by
  sorry

/-- **Rotating Odd-Functional Three-Bank `u = 1` Nonzero Guard (`1 + 1 + 1 = 1 ≠ 0`):**
Whenever an additive functional `φ : V →+ K` into a nontrivial characteristic-2 ring `K` (e.g. `GF(2)`)
evaluates to `1` on each active bank weight `w_b (s % m_b)`, `φ(c) = 1 + 1 + 1 = 1 ≠ 0` in `K`
and therefore `crtBareCoeff m0 m1 m2 w0 w1 w2 s ≠ 0`, eliminating single-erasure zero coefficients. -/
theorem crt_odd_functional_three_bank_nonzero_guard
    {V K : Type*} [AddCommMonoid V] [Ring K] [CharP K 2] [Nontrivial K]
    (φ : V →+ K)
    (m0 m1 m2 : ℕ) (w0 w1 w2 : ℕ → V) (s : ℕ)
    (h0 : φ (w0 (s % m0)) = 1)
    (h1 : φ (w1 (s % m1)) = 1)
    (h2 : φ (w2 (s % m2)) = 1) :
    φ (crtBareCoeff m0 m1 m2 w0 w1 w2 s) = 1 ∧
    crtBareCoeff m0 m1 m2 w0 w1 w2 s ≠ 0 := by
  sorry

/-- **Characteristic-2 Frobenius Even-Power Trap & Cubic Odd-Moment Cure on 4-Tuples:**
Over any characteristic-2 field `K`, every `2^r`-th power moment vanishes identically whenever
`∑_{i ∈ S} y_i = 0`, whereas for any `4` distinct coordinates `y : Fin 4 → K` with
`y_0 + y_1 + y_2 + y_3 = 0`, `y_0^3 + y_1^3 + y_2^3 + y_3^3 = (y_0 + y_1)(y_0 + y_2)(y_1 + y_2) ≠ 0`,
so `{y^1, y^3}` never simultaneously vanishes on `(1, 1, 1, 1)`. -/
theorem odd_power_moments_frobenius_trap_and_best4_cure
    {K : Type*} [Field K] [CharP K 2] :
    (∀ {ι : Type} (S : Finset ι) (y : ι → K) (r : ℕ),
      (∑ i ∈ S, y i) = 0 → (∑ i ∈ S, (y i) ^ (2 ^ r)) = 0) ∧
    (∀ (y : Fin 4 → K), Function.Injective y →
      ((y 0 + y 1 + y 2 + y 3 = 0 →
        y 0 ^ 3 + y 1 ^ 3 + y 2 ^ 3 + y 3 ^ 3 =
          (y 0 + y 1) * (y 0 + y 2) * (y 1 + y 2) ∧
        y 0 ^ 3 + y 1 ^ 3 + y 2 ^ 3 + y 3 ^ 3 ≠ 0) ∧
       ((∑ i : Fin 4, (y i) ^ 1) ≠ 0 ∨ (∑ i : Fin 4, (y i) ^ 3) ≠ 0))) := by
  sorry

/-- **Odd-Moment `T_4(2k)` Rank-4 Restoration & `GF(2^16) ↪ GF(2^32)` CRT + Cauchy Overflow Witness:**
Combining three-bank CRT buckets with `{y_s^1, y_s^3, y_s^5, y_s^7}` (`crtOddMom4Coeff`) restores
full rank `4` (`det ≠ 0`) on `T_4(2k)` (`k ≥ 2`) for any distinct coordinates `y`, instantiated over
`|K| = 65536`, `|L_ext| = 2^32` with `4096` distinct nonzero `GF(2^16)` coordinates solving
`T_4(16) = (0, 120, 136, 256)` on `(15, 16, 17)` while guaranteeing `det ≠ 0` on every `64 × 64`
`GF(2^32)` top-bit Cauchy overflow submatrix across `s < 4096`. -/
theorem crt_odd_moments_cure_best4_and_gf32_cauchy_witness :
    (∀ {K : Type} [Field K] [CharP K 2] (k : ℕ), 2 ≤ k →
      ∀ (y : ℕ → K), Function.Injective (fun u : Fin 4 => y (crtBest4Seq k u)) →
      ∃ (w0 w1 w2 : Fin 4 → ℕ → K) (wm : Fin 4 → Fin 4 → K),
        let M : Matrix (Fin 4) (Fin 4) K := Matrix.of fun r u =>
          crtOddMom4Coeff (2 * k - 1) (2 * k) (2 * k + 1)
            (w0 r) (w1 r) (w2 r) (wm r) y (crtBest4Seq k u)
        M.det ≠ 0 ∧ M.rank = 4) ∧
    (∃ (K L_ext : Type) (_ : Field K) (_ : Fintype K) (_ : CharP K 2)
      (_ : Field L_ext) (_ : Fintype L_ext) (_ : CharP L_ext 2) (_ : Algebra K L_ext)
      (τ : L_ext) (y : ℕ → K)
      (w0 w1 w2 : Fin 4 → ℕ → K) (wm : Fin 4 → Fin 4 → K)
      (rowOff : Fin 64 → K),
      Fintype.card K = 65536 ∧
      Fintype.card L_ext = 4294967296 ∧
      τ ∉ Set.range (algebraMap K L_ext) ∧
      (∀ s < 4096, y s ≠ 0) ∧
      (∀ {a b : ℕ}, a < 4096 → b < 4096 → y a = y b → a = b) ∧
      (∀ (bw0 bw1 bw2 : Fin 4 → ℕ → K),
        (Matrix.of fun r u =>
          crtBareCoeff 15 16 17 (bw0 r) (bw1 r) (bw2 r) (crtBest4Seq 8 u)).det = 0) ∧
      (Matrix.of fun r u =>
        crtOddMom4Coeff 15 16 17 (w0 r) (w1 r) (w2 r) (wm r) y (crtBest4Seq 8 u)).det ≠ 0 ∧
      Function.Injective rowOff ∧
      (∀ (sSeq : Fin 64 → ℕ), Function.Injective sSeq → (∀ u : Fin 64, sSeq u < 4096) →
        (topBitCauchyMatrix τ
          (fun i : Fin 64 => algebraMap K L_ext (rowOff i))
          (fun u : Fin 64 => algebraMap K L_ext (y (sSeq u)))).det ≠ 0)) := by
  sorry

end ServalV2Bounds
