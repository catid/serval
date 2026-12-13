module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Algebra.Group.Subgroup.Basic
public import Mathlib.Algebra.Polynomial.AlgebraMap
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Div
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.FieldTheory.Finite.Extension
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.FieldTheory.Galois.NormalBasis
public import Mathlib.FieldTheory.IntermediateField.Adjoin.Basic
public import Mathlib.FieldTheory.Minpoly.Field
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Dimension.Finite
public import Mathlib.LinearAlgebra.FiniteDimensional.Basic
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

public section

/-!
# Masked Shifted-Cauchy Cleared-Determinant & Trace-Mismatch Nonsingularity Proofs

Formal proofs of all eight theorems in Section 3 of `Challenge.lean`:
- `masked_shifted_cauchy_clearing_identity`
- `masked_shifted_cauchy_det_ne_zero_of_lt_natDegree`
- `masked_shifted_cauchy_det_ne_zero_of_trace_mismatch`
- `t32_band_three_hole_cleared_poly`
- `t32_causal_staircase_nonsingular`
- `t64_four_hole_critical_deg8_cleared_polys`
- `t64_four_hole_critical_deg8_nonsingular`
- `nonvacuous_t32_and_t64_trace_mismatch`
-/

open scoped BigOperators Matrix Polynomial

namespace ServalV2Bounds

/-! ### Public Exposed Definitions (Identical to `Challenge.lean`) -/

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
`shiftedCauchyMatrix M T x y` (`report.md` §7.1 Eq. 907–910). -/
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

/-! ### 1. Fundamental Clearing Identity & General Nonsingularity Criteria -/

private lemma isIntegral_of_two_le_minpoly_natDegree
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {T : L} (hT : 2 ≤ (minpoly K T).natDegree) : IsIntegral K T := by
  by_contra hnot
  have h0 := minpoly.eq_zero hnot
  rw [h0, Polynomial.natDegree_zero] at hT
  omega

private lemma shift_add_algebraMap_ne_zero
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {T : L} (hT : 2 ≤ (minpoly K T).natDegree) (c : K) :
    T + algebraMap K L c ≠ 0 := by
  intro hzero
  have heval : Polynomial.aeval T (Polynomial.X + Polynomial.C c) = 0 := by
    simpa using hzero
  have hdvd : minpoly K T ∣ (Polynomial.X + Polynomial.C c) :=
    minpoly.dvd K T heval
  have hmonic : (Polynomial.X + Polynomial.C c).Monic := Polynomial.monic_X_add_C c
  have hle := Polynomial.natDegree_le_of_dvd hdvd hmonic.ne_zero
  rw [Polynomial.natDegree_X_add_C] at hle
  omega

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
  have hdenom : ∀ c : K, T + algebraMap K L c ≠ 0 := shift_add_algebraMap_ne_zero hT
  set E := shiftedCauchyVisibleEdges M
  let d : Fin e × Fin e → L := fun p => T + algebraMap K L (x p.1 + y p.2)
  have hprod_ne : (∏ p ∈ E, d p) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun p _ => hdenom (x p.1 + y p.2)
  have hid :
      (∏ p ∈ E, d p) * (shiftedCauchyMatrix M T x y).det =
        Polynomial.aeval T (shiftedCauchyClearedPoly M x y) := by
    rw [← Matrix.det_transpose, Matrix.det_apply]
    simp_rw [Units.smul_def]
    set V := Finset.univ.filter (fun σ : Equiv.Perm (Fin e) => ∀ i, M i (σ i) = true)
    have hfilter :
        (∑ σ : Equiv.Perm (Fin e),
          (Equiv.Perm.sign σ : ℤ) • ∏ i : Fin e, (shiftedCauchyMatrix M T x y)ᵀ (σ i) i) =
        ∑ σ ∈ V,
          (Equiv.Perm.sign σ : ℤ) • ∏ i : Fin e, (d (i, σ i))⁻¹ := by
      rw [← Finset.sum_filter_add_sum_filter_not Finset.univ
        (fun σ : Equiv.Perm (Fin e) => ∀ i, M i (σ i) = true)]
      have hbad :
          (∑ σ ∈ Finset.univ.filter (fun σ : Equiv.Perm (Fin e) => ¬ ∀ i, M i (σ i) = true),
            (Equiv.Perm.sign σ : ℤ) • ∏ i : Fin e, (shiftedCauchyMatrix M T x y)ᵀ (σ i) i) = 0 := by
        apply Finset.sum_eq_zero
        intro σ hσ
        rw [Finset.mem_filter] at hσ
        have hex : ∃ i, M i (σ i) ≠ true := by
          by_contra hall
          push Not at hall
          exact hσ.2 hall
        rcases hex with ⟨i₀, hi₀⟩
        have h0 : (∏ i : Fin e, (shiftedCauchyMatrix M T x y)ᵀ (σ i) i) = 0 := by
          refine Finset.prod_eq_zero (Finset.mem_univ i₀) ?_
          simp [shiftedCauchyMatrix, hi₀]
        rw [h0, smul_zero]
      rw [hbad, add_zero]
      refine Finset.sum_congr rfl fun σ hσ => ?_
      rw [Finset.mem_filter] at hσ
      congr 1
      refine Finset.prod_congr rfl fun i _ => ?_
      simp [shiftedCauchyMatrix, hσ.2 i, d]
    rw [hfilter, Finset.mul_sum]
    unfold shiftedCauchyClearedPoly
    rw [map_sum]
    refine Finset.sum_congr rfl fun σ hσ => ?_
    have hσ_vis : ∀ i, M i (σ i) = true := (Finset.mem_filter.mp hσ).2
    set S_σ := Finset.univ.image (fun i : Fin e => (i, σ i))
    have hS_sub : S_σ ⊆ E := by
      intro p hp
      rcases Finset.mem_image.mp hp with ⟨i, _, rfl⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hσ_vis i⟩
    have hsplit : (∏ p ∈ E, d p) = (∏ p ∈ E \ S_σ, d p) * (∏ p ∈ S_σ, d p) :=
      (Finset.prod_sdiff hS_sub).symm
    have himg : (∏ p ∈ S_σ, d p) = ∏ i : Fin e, d (i, σ i) := by
      refine Finset.prod_image ?_
      intro i₁ _ i₂ _ hEq
      exact (Prod.mk.inj hEq).1
    have hcancel : (∏ i : Fin e, d (i, σ i)) * (∏ i : Fin e, (d (i, σ i))⁻¹) = 1 := by
      rw [← Finset.prod_mul_distrib]
      refine Finset.prod_eq_one fun i _ => mul_inv_cancel₀ (hdenom (x i + y (σ i)))
    have hcore : (∏ p ∈ E, d p) * (∏ i : Fin e, (d (i, σ i))⁻¹) = ∏ p ∈ E \ S_σ, d p := by
      rw [hsplit, himg, mul_assoc, hcancel, mul_one]
    have haeval_prod :
        Polynomial.aeval T (∏ p ∈ E \ S_σ, (Polynomial.X + Polynomial.C (x p.1 + y p.2))) =
          ∏ p ∈ E \ S_σ, d p := by
      rw [map_prod]
      refine Finset.prod_congr rfl fun p _ => ?_
      simp [d]
    change (∏ p ∈ E, d p) * ((Equiv.Perm.sign σ : ℤ) • ∏ i : Fin e, (d (i, σ i))⁻¹) =
      Polynomial.aeval T ((Equiv.Perm.sign σ : ℤ) •
        ∏ p ∈ E \ S_σ, (Polynomial.X + Polynomial.C (x p.1 + y p.2)))
    rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with hs | hs
    · rw [hs, Units.val_one, one_zsmul, one_zsmul, hcore, haeval_prod]
    · rw [hs, Units.val_neg, Units.val_one, neg_one_zsmul, neg_one_zsmul,
        mul_neg, hcore, map_neg, haeval_prod]
  refine ⟨hdenom, hid, ?_⟩
  rw [← hid]
  exact ⟨fun hdet => mul_ne_zero hprod_ne hdet, fun hmul hdet0 => hmul (by rw [hdet0, mul_zero])⟩

theorem masked_shifted_cauchy_det_ne_zero_of_lt_natDegree
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {e : ℕ} (M : Fin e → Fin e → Bool) (T : L) (x y : Fin e → K)
    (hT : 2 ≤ (minpoly K T).natDegree)
    (hP_ne : shiftedCauchyClearedPoly M x y ≠ 0)
    (hP_deg : (shiftedCauchyClearedPoly M x y).natDegree < (minpoly K T).natDegree) :
    (shiftedCauchyMatrix M T x y).det ≠ 0 := by
  rw [(masked_shifted_cauchy_clearing_identity M T x y hT).2.2]
  intro heval
  have hdvd := minpoly.dvd K T heval
  have hle := Polynomial.natDegree_le_of_dvd hdvd hP_ne
  omega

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
  have haeval_ne : Polynomial.aeval T (shiftedCauchyClearedPoly M x y) ≠ 0 := by
    intro heval
    set P := shiftedCauchyClearedPoly M x y
    set μ := minpoly K T
    set D := μ.natDegree
    have hint : IsIntegral K T := isIntegral_of_two_le_minpoly_natDegree hT
    have hmonic : μ.Monic := minpoly.monic hint
    let Q : K[X] := P - Polynomial.C (P.coeff D) * μ
    have hQ_coeff_sub : Q.coeff (D - 1) ≠ 0 := by
      intro h0
      apply htrace
      have hsub : P.coeff (D - 1) - P.coeff D * μ.coeff (D - 1) = 0 := by
        simpa [Q, Polynomial.coeff_C_mul] using h0
      exact sub_eq_zero.mp hsub
    have hQ_ne : Q ≠ 0 := by
      intro hQ0
      apply hQ_coeff_sub
      simp [hQ0]
    have hQ_deg : Q.natDegree ≤ D - 1 := by
      rw [Polynomial.natDegree_le_iff_coeff_eq_zero]
      intro N hN
      by_cases hND : N = D
      · subst hND
        have hμD : μ.coeff D = 1 := by
          rw [← Polynomial.leadingCoeff, hmonic.leadingCoeff]
        simp [Q, Polynomial.coeff_C_mul, hμD]
      · have hgt : D < N := by omega
        have hP0 : P.coeff N = 0 := Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)
        have hμ0 : μ.coeff N = 0 := Polynomial.coeff_eq_zero_of_natDegree_lt hgt
        simp [Q, Polynomial.coeff_C_mul, hP0, hμ0]
    have hμ_eval : Polynomial.aeval T μ = 0 := minpoly.aeval K T
    have hP_eval : Polynomial.aeval T P = 0 := heval
    have hQ_eval : Polynomial.aeval T Q = 0 := by
      dsimp [Q]
      rw [map_sub, map_mul, hP_eval, hμ_eval, mul_zero, sub_zero]
    have hdvd : μ ∣ Q := minpoly.dvd K T hQ_eval
    have hle := Polynomial.natDegree_le_of_dvd hdvd hQ_ne
    omega
  exact ⟨haeval_ne, (masked_shifted_cauchy_clearing_identity M T x y hT).2.2.mpr haeval_ne⟩

/-! ### 2. Truncated Reciprocal Ring `Trunc4 K` (`K[Y] / (Y^4)`) -/

@[ext]
private structure Trunc4 (K : Type*) where
  a0 : K
  a1 : K
  a2 : K
  a3 : K

namespace Trunc4

section Ops
variable {K : Type*} [CommRing K]

private instance : Zero (Trunc4 K) := ⟨⟨0, 0, 0, 0⟩⟩
private instance : One (Trunc4 K) := ⟨⟨1, 0, 0, 0⟩⟩
private instance : Add (Trunc4 K) :=
  ⟨fun u v => ⟨u.a0 + v.a0, u.a1 + v.a1, u.a2 + v.a2, u.a3 + v.a3⟩⟩
private instance : Neg (Trunc4 K) :=
  ⟨fun u => ⟨-u.a0, -u.a1, -u.a2, -u.a3⟩⟩
private instance : Sub (Trunc4 K) :=
  ⟨fun u v => ⟨u.a0 - v.a0, u.a1 - v.a1, u.a2 - v.a2, u.a3 - v.a3⟩⟩
private instance : Mul (Trunc4 K) :=
  ⟨fun u v =>
    ⟨u.a0 * v.a0,
     u.a0 * v.a1 + u.a1 * v.a0,
     u.a0 * v.a2 + u.a1 * v.a1 + u.a2 * v.a0,
     u.a0 * v.a3 + u.a1 * v.a2 + u.a2 * v.a1 + u.a3 * v.a0⟩⟩
private instance : SMul ℕ (Trunc4 K) :=
  ⟨fun n u => ⟨n • u.a0, n • u.a1, n • u.a2, n • u.a3⟩⟩
private instance : SMul ℤ (Trunc4 K) :=
  ⟨fun z u => ⟨z • u.a0, z • u.a1, z • u.a2, z • u.a3⟩⟩
private instance : NatCast (Trunc4 K) := ⟨fun n => ⟨n, 0, 0, 0⟩⟩
private instance : IntCast (Trunc4 K) := ⟨fun z => ⟨z, 0, 0, 0⟩⟩

@[simp] private lemma zero_a0 : (0 : Trunc4 K).a0 = 0 := rfl
@[simp] private lemma zero_a1 : (0 : Trunc4 K).a1 = 0 := rfl
@[simp] private lemma zero_a2 : (0 : Trunc4 K).a2 = 0 := rfl
@[simp] private lemma zero_a3 : (0 : Trunc4 K).a3 = 0 := rfl

@[simp] private lemma one_a0 : (1 : Trunc4 K).a0 = 1 := rfl
@[simp] private lemma one_a1 : (1 : Trunc4 K).a1 = 0 := rfl
@[simp] private lemma one_a2 : (1 : Trunc4 K).a2 = 0 := rfl
@[simp] private lemma one_a3 : (1 : Trunc4 K).a3 = 0 := rfl

@[simp] private lemma add_a0 (u v : Trunc4 K) : (u + v).a0 = u.a0 + v.a0 := rfl
@[simp] private lemma add_a1 (u v : Trunc4 K) : (u + v).a1 = u.a1 + v.a1 := rfl
@[simp] private lemma add_a2 (u v : Trunc4 K) : (u + v).a2 = u.a2 + v.a2 := rfl
@[simp] private lemma add_a3 (u v : Trunc4 K) : (u + v).a3 = u.a3 + v.a3 := rfl

@[simp] private lemma neg_a0 (u : Trunc4 K) : (-u).a0 = -u.a0 := rfl
@[simp] private lemma neg_a1 (u : Trunc4 K) : (-u).a1 = -u.a1 := rfl
@[simp] private lemma neg_a2 (u : Trunc4 K) : (-u).a2 = -u.a2 := rfl
@[simp] private lemma neg_a3 (u : Trunc4 K) : (-u).a3 = -u.a3 := rfl

@[simp] private lemma sub_a0 (u v : Trunc4 K) : (u - v).a0 = u.a0 - v.a0 := rfl
@[simp] private lemma sub_a1 (u v : Trunc4 K) : (u - v).a1 = u.a1 - v.a1 := rfl
@[simp] private lemma sub_a2 (u v : Trunc4 K) : (u - v).a2 = u.a2 - v.a2 := rfl
@[simp] private lemma sub_a3 (u v : Trunc4 K) : (u - v).a3 = u.a3 - v.a3 := rfl

@[simp] private lemma mul_a0 (u v : Trunc4 K) : (u * v).a0 = u.a0 * v.a0 := rfl
@[simp] private lemma mul_a1 (u v : Trunc4 K) : (u * v).a1 = u.a0 * v.a1 + u.a1 * v.a0 := rfl
@[simp] private lemma mul_a2 (u v : Trunc4 K) :
    (u * v).a2 = u.a0 * v.a2 + u.a1 * v.a1 + u.a2 * v.a0 := rfl
@[simp] private lemma mul_a3 (u v : Trunc4 K) :
    (u * v).a3 = u.a0 * v.a3 + u.a1 * v.a2 + u.a2 * v.a1 + u.a3 * v.a0 := rfl

@[simp] private lemma nsmul_a0 (n : ℕ) (u : Trunc4 K) : (n • u).a0 = n • u.a0 := rfl
@[simp] private lemma nsmul_a1 (n : ℕ) (u : Trunc4 K) : (n • u).a1 = n • u.a1 := rfl
@[simp] private lemma nsmul_a2 (n : ℕ) (u : Trunc4 K) : (n • u).a2 = n • u.a2 := rfl
@[simp] private lemma nsmul_a3 (n : ℕ) (u : Trunc4 K) : (n • u).a3 = n • u.a3 := rfl

@[simp] private lemma zsmul_a0 (z : ℤ) (u : Trunc4 K) : (z • u).a0 = z • u.a0 := rfl
@[simp] private lemma zsmul_a1 (z : ℤ) (u : Trunc4 K) : (z • u).a1 = z • u.a1 := rfl
@[simp] private lemma zsmul_a2 (z : ℤ) (u : Trunc4 K) : (z • u).a2 = z • u.a2 := rfl
@[simp] private lemma zsmul_a3 (z : ℤ) (u : Trunc4 K) : (z • u).a3 = z • u.a3 := rfl

@[simp] private lemma natCast_a0 (n : ℕ) : (n : Trunc4 K).a0 = n := rfl
@[simp] private lemma natCast_a1 (n : ℕ) : (n : Trunc4 K).a1 = 0 := rfl
@[simp] private lemma natCast_a2 (n : ℕ) : (n : Trunc4 K).a2 = 0 := rfl
@[simp] private lemma natCast_a3 (n : ℕ) : (n : Trunc4 K).a3 = 0 := rfl

@[simp] private lemma intCast_a0 (z : ℤ) : (z : Trunc4 K).a0 = z := rfl
@[simp] private lemma intCast_a1 (z : ℤ) : (z : Trunc4 K).a1 = 0 := rfl
@[simp] private lemma intCast_a2 (z : ℤ) : (z : Trunc4 K).a2 = 0 := rfl
@[simp] private lemma intCast_a3 (z : ℤ) : (z : Trunc4 K).a3 = 0 := rfl

private instance : CommRing (Trunc4 K) where
  nsmul n u := n • u
  zsmul z u := z • u
  natCast n := n
  intCast z := z
  add_assoc u v w := by ext <;> simp <;> ring
  zero_add u := by ext <;> simp
  add_zero u := by ext <;> simp
  add_comm u v := by ext <;> simp <;> ring
  neg_add_cancel u := by ext <;> simp
  sub_eq_add_neg u v := by ext <;> simp <;> ring
  nsmul_zero u := by ext <;> simp
  nsmul_succ n u := by ext <;> simp <;> ring
  zsmul_zero' u := by ext <;> simp
  zsmul_succ' n u := by ext <;> simp [Nat.succ_eq_add_one] <;> ring
  zsmul_neg' n u := by ext <;> simp [Int.negSucc_eq] <;> ring
  mul_assoc u v w := by ext <;> simp <;> ring
  one_mul u := by ext <;> simp
  mul_one u := by ext <;> simp
  left_distrib u v w := by ext <;> simp <;> ring
  right_distrib u v w := by ext <;> simp <;> ring
  zero_mul u := by ext <;> simp
  mul_zero u := by ext <;> simp
  mul_comm u v := by ext <;> simp <;> ring
  natCast_zero := by ext <;> simp
  natCast_succ n := by ext <;> simp
  intCast_ofNat n := by ext <;> simp
  intCast_negSucc n := by ext <;> simp [Int.negSucc_eq]

end Ops

end Trunc4

private def toTrunc4 {K : Type*} [CommRing K] : K[X] →+* Trunc4 K where
  toFun p := ⟨p.coeff 0, p.coeff 1, p.coeff 2, p.coeff 3⟩
  map_zero' := by ext <;> simp
  map_one' := by
    ext
    · change (1 : K[X]).coeff 0 = 1; simp
    · change (1 : K[X]).coeff 1 = 0; rw [Polynomial.coeff_one]; simp
    · change (1 : K[X]).coeff 2 = 0; rw [Polynomial.coeff_one]; simp
    · change (1 : K[X]).coeff 3 = 0; rw [Polynomial.coeff_one]; simp
  map_add' p q := by ext <;> simp
  map_mul' p q := by
    have ha0 : Finset.antidiagonal 0 = {(0, 0)} := by decide
    have ha1 : Finset.antidiagonal 1 = {(0, 1), (1, 0)} := by decide
    have ha2 : Finset.antidiagonal 2 = {(0, 2), (1, 1), (2, 0)} := by decide
    have ha3 : Finset.antidiagonal 3 = {(0, 3), (1, 2), (2, 1), (3, 0)} := by decide
    ext
    · change (p * q).coeff 0 = p.coeff 0 * q.coeff 0
      rw [Polynomial.coeff_mul, ha0]; simp
    · change (p * q).coeff 1 = p.coeff 0 * q.coeff 1 + p.coeff 1 * q.coeff 0
      rw [Polynomial.coeff_mul, ha1]; simp
    · change (p * q).coeff 2 = p.coeff 0 * q.coeff 2 + p.coeff 1 * q.coeff 1 + p.coeff 2 * q.coeff 0
      rw [Polynomial.coeff_mul, ha2]; simp; ring
    · change (p * q).coeff 3 =
        p.coeff 0 * q.coeff 3 + p.coeff 1 * q.coeff 2 + p.coeff 2 * q.coeff 1 + p.coeff 3 * q.coeff 0
      rw [Polynomial.coeff_mul, ha3]; simp; ring

private noncomputable def shiftedCauchyRecipPoly
    {K : Type*} [CommRing K]
    {e : ℕ} (M : Fin e → Fin e → Bool) (x y : Fin e → K) : K[X] :=
  ∑ σ ∈ Finset.univ.filter (fun σ : Equiv.Perm (Fin e) => ∀ i, M i (σ i) = true),
    (Equiv.Perm.sign σ : ℤ) •
      ∏ p ∈ shiftedCauchyVisibleEdges M \ Finset.univ.image (fun i : Fin e => (i, σ i)),
        (1 + Polynomial.C (x p.1 + y p.2) * Polynomial.X)

private lemma prod_X_add_C_natDegree_and_recip
    {K : Type*} [CommRing K] {α : Type*} [DecidableEq α]
    (S : Finset α) (c : α → K) :
    (∏ a ∈ S, (Polynomial.X + Polynomial.C (c a))).natDegree ≤ S.card ∧
    (∏ a ∈ S, (1 + Polynomial.C (c a) * Polynomial.X)).natDegree ≤ S.card ∧
    ∀ r ≤ S.card,
      (∏ a ∈ S, (Polynomial.X + Polynomial.C (c a))).coeff (S.card - r) =
        (∏ a ∈ S, (1 + Polynomial.C (c a) * Polynomial.X)).coeff r := by
  induction S using Finset.induction_on with
  | empty =>
      refine ⟨by simp, by simp, ?_⟩
      intro r hr
      simp at hr
      subst hr
      simp
  | @insert a S ha ih =>
      rcases ih with ⟨hdegP, hdegQ, hcoeff⟩
      set P := ∏ b ∈ S, (Polynomial.X + Polynomial.C (c b))
      set Q := ∏ b ∈ S, (1 + Polynomial.C (c b) * Polynomial.X)
      have hcard : (insert a S).card = S.card + 1 := Finset.card_insert_of_notMem ha
      have hlinP : (Polynomial.X + Polynomial.C (c a)).natDegree ≤ 1 := by
        refine (Polynomial.natDegree_add_le _ _).trans ?_
        simp [Polynomial.natDegree_X_le]
      have hlinQ : (1 + Polynomial.C (c a) * Polynomial.X).natDegree ≤ 1 := by
        refine (Polynomial.natDegree_add_le _ _).trans ?_
        rw [Polynomial.natDegree_one, max_le_iff]
        refine ⟨Nat.zero_le 1, ?_⟩
        refine (Polynomial.natDegree_mul_le).trans ?_
        simpa using Polynomial.natDegree_X_le
      refine ⟨?_, ?_, ?_⟩
      · rw [Finset.prod_insert ha, hcard]
        change ((Polynomial.X + Polynomial.C (c a)) * P).natDegree ≤ S.card + 1
        refine (Polynomial.natDegree_mul_le).trans ?_
        omega
      · rw [Finset.prod_insert ha, hcard]
        change ((1 + Polynomial.C (c a) * Polynomial.X) * Q).natDegree ≤ S.card + 1
        refine (Polynomial.natDegree_mul_le).trans ?_
        omega
      · intro r hr
        rw [Finset.prod_insert ha, Finset.prod_insert ha, hcard]
        change ((Polynomial.X + Polynomial.C (c a)) * P).coeff (S.card + 1 - r) =
          ((1 + Polynomial.C (c a) * Polynomial.X) * Q).coeff r
        rcases r with _ | r'
        · have hPm1 : P.coeff (S.card + 1) = 0 :=
            Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)
          calc
            ((Polynomial.X + Polynomial.C (c a)) * P).coeff (S.card + 1 - 0)
                = (Polynomial.X * P).coeff (S.card + 1) + (Polynomial.C (c a) * P).coeff (S.card + 1) := by
                    simp [add_mul]
            _ = P.coeff S.card + c a * P.coeff (S.card + 1) := by
                    rw [mul_comm Polynomial.X P, Polynomial.coeff_mul_X, Polynomial.coeff_C_mul]
            _ = Q.coeff 0 := by rw [hPm1, mul_zero, add_zero]; exact hcoeff 0 (Nat.zero_le _)
            _ = ((1 + Polynomial.C (c a) * Polynomial.X) * Q).coeff 0 := by
                    rw [add_mul, one_mul, mul_assoc, mul_comm Polynomial.X Q, ← mul_assoc,
                      Polynomial.coeff_add, Polynomial.coeff_mul_X_zero, add_zero]
        · by_cases hr_top : r' = S.card
          · subst hr_top
            have hQm1 : Q.coeff (S.card + 1) = 0 :=
              Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)
            calc
              ((Polynomial.X + Polynomial.C (c a)) * P).coeff (S.card + 1 - (S.card + 1))
                  = ((Polynomial.X + Polynomial.C (c a)) * P).coeff 0 := by simp
              _ = c a * P.coeff 0 := by
                  rw [add_mul, mul_comm Polynomial.X P, Polynomial.coeff_add,
                    Polynomial.coeff_mul_X_zero, zero_add, Polynomial.coeff_C_mul]
              _ = c a * Q.coeff S.card := by
                  have hS := hcoeff S.card (le_refl _)
                  simpa using congrArg (c a * ·) hS
              _ = ((1 + Polynomial.C (c a) * Polynomial.X) * Q).coeff (S.card + 1) := by
                  rw [add_mul, one_mul, mul_assoc, mul_comm Polynomial.X Q, ← mul_assoc,
                    Polynomial.coeff_add, hQm1, zero_add, Polynomial.coeff_mul_X,
                    Polynomial.coeff_C_mul]
          · rw [hcard] at hr
            have hr_lt : r' < S.card := by omega
            have hidx : S.card + 1 - (r' + 1) = (S.card - (r' + 1)) + 1 := by omega
            have hidx2 : (S.card - (r' + 1)) + 1 = S.card - r' := by omega
            calc
              ((Polynomial.X + Polynomial.C (c a)) * P).coeff (S.card + 1 - (r' + 1))
                  = ((Polynomial.X + Polynomial.C (c a)) * P).coeff ((S.card - (r' + 1)) + 1) := by
                      rw [hidx]
              _ = P.coeff (S.card - (r' + 1)) + c a * P.coeff ((S.card - (r' + 1)) + 1) := by
                      rw [add_mul, mul_comm Polynomial.X P, Polynomial.coeff_add,
                        Polynomial.coeff_mul_X, Polynomial.coeff_C_mul]
              _ = Q.coeff (r' + 1) + c a * Q.coeff r' := by
                      rw [hidx2, hcoeff (r' + 1) (by omega), hcoeff r' (by omega)]
              _ = ((1 + Polynomial.C (c a) * Polynomial.X) * Q).coeff (r' + 1) := by
                      rw [add_mul, one_mul, mul_assoc, mul_comm Polynomial.X Q, ← mul_assoc,
                        Polynomial.coeff_add, Polynomial.coeff_mul_X, Polynomial.coeff_C_mul]

private lemma clearedPoly_deg_and_recip_coeff
    {K : Type*} [CommRing K]
    {e : ℕ} (M : Fin e → Fin e → Bool) (x y : Fin e → K)
    (_he_le : e ≤ (shiftedCauchyVisibleEdges M).card) :
    let m := (shiftedCauchyVisibleEdges M).card - e
    (shiftedCauchyClearedPoly M x y).natDegree ≤ m ∧
    ∀ r ≤ m,
      (shiftedCauchyClearedPoly M x y).coeff (m - r) =
        (shiftedCauchyRecipPoly M x y).coeff r := by
  intro m
  set V := Finset.univ.filter (fun σ : Equiv.Perm (Fin e) => ∀ i, M i (σ i) = true)
  have hcard_sdiff : ∀ σ ∈ V,
      (shiftedCauchyVisibleEdges M \ Finset.univ.image (fun i : Fin e => (i, σ i))).card = m := by
    intro σ hσ
    have hvis : ∀ i, M i (σ i) = true := (Finset.mem_filter.mp hσ).2
    have hsub : Finset.univ.image (fun i : Fin e => (i, σ i)) ⊆ shiftedCauchyVisibleEdges M := by
      intro p hp
      rcases Finset.mem_image.mp hp with ⟨i, _, rfl⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hvis i⟩
    have himg_card : (Finset.univ.image (fun i : Fin e => (i, σ i))).card = e := by
      rw [Finset.card_image_of_injective _ (fun i₁ i₂ h => (Prod.mk.inj h).1),
        Finset.card_univ, Fintype.card_fin]
    rw [Finset.card_sdiff_of_subset hsub, himg_card]
  refine ⟨?_, ?_⟩
  · unfold shiftedCauchyClearedPoly
    refine (Polynomial.natDegree_sum_le _ _).trans ?_
    rw [Finset.fold_max_le]
    refine ⟨Nat.zero_le _, fun σ hσ => ?_⟩
    have hz : ∀ (u : ℤˣ) (q : K[X]), ((u : ℤ) • q).natDegree ≤ q.natDegree := by
      intro u q
      rcases Int.units_eq_one_or u with rfl | rfl <;> simp
    refine (hz (Equiv.Perm.sign σ) _).trans ?_
    have hdeg := (prod_X_add_C_natDegree_and_recip
      (shiftedCauchyVisibleEdges M \ Finset.univ.image (fun i : Fin e => (i, σ i)))
      (fun p => x p.1 + y p.2)).1
    rwa [hcard_sdiff σ hσ] at hdeg
  · intro r hr
    unfold shiftedCauchyClearedPoly shiftedCauchyRecipPoly
    rw [Polynomial.finsetSum_coeff, Polynomial.finsetSum_coeff]
    refine Finset.sum_congr rfl fun σ hσ => ?_
    have hcs := hcard_sdiff σ hσ
    have hc := (prod_X_add_C_natDegree_and_recip
      (shiftedCauchyVisibleEdges M \ Finset.univ.image (fun i : Fin e => (i, σ i)))
      (fun p => x p.1 + y p.2)).2.2 r (by omega)
    rw [hcs] at hc
    rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with hs | hs
    · rw [hs, Units.val_one, one_zsmul, one_zsmul, hc]
    · rw [hs, Units.val_neg, Units.val_one, neg_one_zsmul, neg_one_zsmul,
        Polynomial.coeff_neg, Polynomial.coeff_neg, hc]

private def trunc4RowMatrix
    {K : Type*} [CommRing K]
    {e : ℕ} (M : Fin e → Fin e → Bool) (x y : Fin e → K) :
    Matrix (Fin e) (Fin e) (Trunc4 K) :=
  Matrix.of fun i j =>
    if M i j = true then
      ∏ k ∈ Finset.univ.filter (fun k : Fin e => M i k = true ∧ k ≠ j),
        (⟨1, x i + y k, 0, 0⟩ : Trunc4 K)
    else 0

private lemma toTrunc4_recipPoly_eq_det
    {K : Type*} [CommRing K]
    {e : ℕ} (M : Fin e → Fin e → Bool) (x y : Fin e → K) :
    toTrunc4 (shiftedCauchyRecipPoly M x y) = (trunc4RowMatrix M x y).det := by
  let recipMat : Matrix (Fin e) (Fin e) K[X] :=
    Matrix.of fun i j =>
      if M i j = true then
        ∏ k ∈ Finset.univ.filter (fun k : Fin e => M i k = true ∧ k ≠ j),
          (1 + Polynomial.C (x i + y k) * Polynomial.X)
      else 0
  have hdet_eq : recipMat.det = shiftedCauchyRecipPoly M x y := by
    rw [← Matrix.det_transpose, Matrix.det_apply]
    simp_rw [Units.smul_def]
    unfold shiftedCauchyRecipPoly
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ
      (fun σ : Equiv.Perm (Fin e) => ∀ i, M i (σ i) = true)]
    have hbad :
        (∑ σ ∈ Finset.univ.filter (fun σ : Equiv.Perm (Fin e) => ¬ ∀ i, M i (σ i) = true),
          (Equiv.Perm.sign σ : ℤ) • ∏ i : Fin e, recipMatᵀ (σ i) i) = 0 := by
      apply Finset.sum_eq_zero
      intro σ hσ
      rw [Finset.mem_filter] at hσ
      have hex : ∃ i, M i (σ i) ≠ true := by
        by_contra hall
        push Not at hall
        exact hσ.2 hall
      rcases hex with ⟨i₀, hi₀⟩
      have h0 : (∏ i : Fin e, recipMatᵀ (σ i) i) = 0 := by
        refine Finset.prod_eq_zero (Finset.mem_univ i₀) ?_
        simp [recipMat, hi₀]
      rw [h0, smul_zero]
    rw [hbad, add_zero]
    refine Finset.sum_congr rfl fun σ hσ => ?_
    have hvis : ∀ i, M i (σ i) = true := (Finset.mem_filter.mp hσ).2
    congr 1
    have hrow :
        (∏ i : Fin e, recipMatᵀ (σ i) i) =
          ∏ i : Fin e, ∏ k ∈ Finset.univ.filter (fun k : Fin e => M i k = true ∧ k ≠ σ i),
            (1 + Polynomial.C (x i + y k) * Polynomial.X) := by
      refine Finset.prod_congr rfl fun i _ => ?_
      simp [recipMat, hvis i]
    rw [hrow, Finset.prod_sigma']
    refine Finset.prod_bij (fun s _ => (s.1, s.2)) ?_ ?_ ?_ (fun _ _ => rfl)
    · intro s hs
      rw [Finset.mem_sigma] at hs
      rcases Finset.mem_filter.mp hs.2 with ⟨_, hMk, hne⟩
      rw [Finset.mem_sdiff, shiftedCauchyVisibleEdges, Finset.mem_filter]
      refine ⟨⟨Finset.mem_univ _, hMk⟩, ?_⟩
      intro himg
      rcases Finset.mem_image.mp himg with ⟨i, _, hEq⟩
      rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩
      exact hne hEq2.symm
    · intro s₁ _ s₂ _ hEq
      rcases Prod.mk.inj hEq with ⟨h1, h2⟩
      cases s₁; cases s₂
      dsimp at h1 h2
      subst h1; subst h2; rfl
    · intro p hp
      rcases p with ⟨p1, p2⟩
      rw [Finset.mem_sdiff, shiftedCauchyVisibleEdges, Finset.mem_filter] at hp
      refine ⟨⟨p1, p2⟩, ?_, rfl⟩
      rw [Finset.mem_sigma, Finset.mem_filter]
      refine ⟨Finset.mem_univ _, Finset.mem_univ _, hp.1.2, ?_⟩
      intro hEq
      dsimp at hEq
      apply hp.2
      exact Finset.mem_image.mpr ⟨p1, Finset.mem_univ _, by rw [hEq]⟩
  rw [← hdet_eq, RingHom.map_det]
  congr 1
  apply Matrix.ext
  intro i j
  simp only [recipMat, trunc4RowMatrix, RingHom.mapMatrix_apply, Matrix.map_apply, Matrix.of_apply]
  split_ifs with hM
  · rw [map_prod]
    have hterm : ∀ k : Fin e,
        toTrunc4 (1 + Polynomial.C (x i + y k) * Polynomial.X) = ⟨1, x i + y k, 0, 0⟩ := by
      intro k
      ext
      · change (1 + Polynomial.C (x i + y k) * Polynomial.X).coeff 0 = 1
        simp
      · change (1 + Polynomial.C (x i + y k) * Polynomial.X).coeff 1 = x i + y k
        rw [Polynomial.coeff_add, Polynomial.coeff_one, ite_eq_right (by omega), zero_add,
          Polynomial.coeff_C_mul, Polynomial.coeff_X_one, mul_one]
      · change (1 + Polynomial.C (x i + y k) * Polynomial.X).coeff 2 = 0
        rw [Polynomial.coeff_add, Polynomial.coeff_one, ite_eq_right (by omega), zero_add,
          Polynomial.coeff_C_mul, Polynomial.coeff_X_of_ne_one (by omega), mul_zero]
      · change (1 + Polynomial.C (x i + y k) * Polynomial.X).coeff 3 = 0
        rw [Polynomial.coeff_add, Polynomial.coeff_one, ite_eq_right (by omega), zero_add,
          Polynomial.coeff_C_mul, Polynomial.coeff_X_of_ne_one (by omega), mul_zero]
    simp_rw [hterm]
  · exact toTrunc4.map_zero

/-! ### 3. Symbolic `T32` (`e ≤ 3`) Proofs -/

private lemma trunc4RowMatrix_fin3_apply
    {K : Type*} [CommRing K] (M : Fin 3 → Fin 3 → Bool) (x y : Fin 3 → K) (i j : Fin 3) :
    trunc4RowMatrix M x y i j =
      if M i j = true then
        (if M i 0 = true ∧ (0 : Fin 3) ≠ j then ⟨1, x i + y 0, 0, 0⟩ else 1) *
        (if M i 1 = true ∧ (1 : Fin 3) ≠ j then ⟨1, x i + y 1, 0, 0⟩ else 1) *
        (if M i 2 = true ∧ (2 : Fin 3) ≠ j then ⟨1, x i + y 2, 0, 0⟩ else 1)
      else 0 := by
  dsimp only [trunc4RowMatrix, Matrix.of_apply]
  have h :
      (∏ k ∈ Finset.univ.filter (fun k : Fin 3 => M i k = true ∧ k ≠ j),
        (⟨1, x i + y k, 0, 0⟩ : Trunc4 K)) =
      (if M i 0 = true ∧ (0 : Fin 3) ≠ j then ⟨1, x i + y 0, 0, 0⟩ else 1) *
      (if M i 1 = true ∧ (1 : Fin 3) ≠ j then ⟨1, x i + y 1, 0, 0⟩ else 1) *
      (if M i 2 = true ∧ (2 : Fin 3) ≠ j then ⟨1, x i + y 2, 0, 0⟩ else 1) := by
    rw [Finset.prod_filter, Fin.prod_univ_three]
  rw [h]

private lemma trunc4RowMatrix_fin4_apply
    {K : Type*} [CommRing K] (M : Fin 4 → Fin 4 → Bool) (x y : Fin 4 → K) (i j : Fin 4) :
    trunc4RowMatrix M x y i j =
      if M i j = true then
        (if M i 0 = true ∧ (0 : Fin 4) ≠ j then ⟨1, x i + y 0, 0, 0⟩ else 1) *
        (if M i 1 = true ∧ (1 : Fin 4) ≠ j then ⟨1, x i + y 1, 0, 0⟩ else 1) *
        (if M i 2 = true ∧ (2 : Fin 4) ≠ j then ⟨1, x i + y 2, 0, 0⟩ else 1) *
        (if M i 3 = true ∧ (3 : Fin 4) ≠ j then ⟨1, x i + y 3, 0, 0⟩ else 1)
      else 0 := by
  dsimp only [trunc4RowMatrix, Matrix.of_apply]
  have h :
      (∏ k ∈ Finset.univ.filter (fun k : Fin 4 => M i k = true ∧ k ≠ j),
        (⟨1, x i + y k, 0, 0⟩ : Trunc4 K)) =
      (if M i 0 = true ∧ (0 : Fin 4) ≠ j then ⟨1, x i + y 0, 0, 0⟩ else 1) *
      (if M i 1 = true ∧ (1 : Fin 4) ≠ j then ⟨1, x i + y 1, 0, 0⟩ else 1) *
      (if M i 2 = true ∧ (2 : Fin 4) ≠ j then ⟨1, x i + y 2, 0, 0⟩ else 1) *
      (if M i 3 = true ∧ (3 : Fin 4) ≠ j then ⟨1, x i + y 3, 0, 0⟩ else 1) := by
    rw [Finset.prod_filter, Fin.prod_univ_four]
  rw [h]

private lemma trunc4_mul2 {K : Type*} [CommRing K] (a b : K) :
    (⟨1, a, 0, 0⟩ : Trunc4 K) * ⟨1, b, 0, 0⟩ = ⟨1, a + b, a * b, 0⟩ := by
  (ext <;> simp); ring

private lemma trunc4_mul3 {K : Type*} [CommRing K] (a b c : K) :
    (⟨1, a, 0, 0⟩ : Trunc4 K) * ⟨1, b, 0, 0⟩ * ⟨1, c, 0, 0⟩ =
      ⟨1, a + b + c, a * b + (a + b) * c, a * b * c⟩ := by
  ext <;> simp <;> ring

private lemma char2_eq_of_sub_eq_two_mul
    {K : Type*} [CommRing K] [CharP K 2] {a b q : K} (h : a - b = 2 * q) : a = b := by
  have h2 : (2 : K) = 0 := CharTwo.two_eq_zero
  rw [h2, zero_mul, sub_eq_zero] at h
  exact h

theorem t32_band_three_hole_cleared_poly
    {K : Type*} [Field K] [CharP K 2]
    (x y : Fin 3 → K) :
    let P := shiftedCauchyClearedPoly
      (causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3)) x y
    P.Monic ∧ P.natDegree = 4 ∧ P.coeff 3 = x 0 + x 2 + y 0 + y 2 := by
  set M := causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3)
  have hcardE : (shiftedCauchyVisibleEdges M).card = 7 := by decide
  have ⟨hdeg_le, hcoeff⟩ :=
    clearedPoly_deg_and_recip_coeff M x y (by rw [hcardE]; omega)
  rw [hcardE] at hdeg_le hcoeff
  have htrunc := toTrunc4_recipPoly_eq_det M x y
  have hm00 : M 0 0 = true := by decide
  have hm01 : M 0 1 = true := by decide
  have hm02 : M 0 2 = false := by decide
  have hm10 : M 1 0 = true := by decide
  have hm11 : M 1 1 = true := by decide
  have hm12 : M 1 2 = true := by decide
  have hm20 : M 2 0 = false := by decide
  have hm21 : M 2 1 = true := by decide
  have hm22 : M 2 2 = true := by decide
  have hc4 : (shiftedCauchyClearedPoly M x y).coeff 4 = 1 := by
    have h0 := hcoeff 0 (by omega)
    have ha0 : (shiftedCauchyRecipPoly M x y).coeff 0 = (trunc4RowMatrix M x y).det.a0 :=
      congrArg Trunc4.a0 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (7 - 3 - 0) = 1
    rw [h0, ha0, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a0, Trunc4.sub_a0, Trunc4.mul_a0,
      Trunc4.one_a0, Trunc4.zero_a0]
    exact char2_eq_of_sub_eq_two_mul (q := -1) (by ring)
  have hc3 : (shiftedCauchyClearedPoly M x y).coeff 3 = x 0 + x 2 + y 0 + y 2 := by
    have h1 := hcoeff 1 (by omega)
    have ha1 : (shiftedCauchyRecipPoly M x y).coeff 1 = (trunc4RowMatrix M x y).det.a1 :=
      congrArg Trunc4.a1 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (7 - 3 - 1) = x 0 + x 2 + y 0 + y 2
    rw [h1, ha1, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a1, Trunc4.sub_a1, Trunc4.mul_a0, Trunc4.mul_a1,
      Trunc4.one_a0, Trunc4.one_a1, Trunc4.zero_a0, Trunc4.zero_a1]
    exact char2_eq_of_sub_eq_two_mul (q := -x 0 - x 1 - x 2 - y 0 - y 1 - y 2) (by ring)
  have hdeg : (shiftedCauchyClearedPoly M x y).natDegree = 4 :=
    le_antisymm hdeg_le (Polynomial.le_natDegree_of_ne_zero (by rw [hc4]; exact one_ne_zero))
  have hmonic : (shiftedCauchyClearedPoly M x y).Monic := by
    rw [Polynomial.Monic, Polynomial.leadingCoeff, hdeg, hc4]
  exact ⟨hmonic, hdeg, hc3⟩

private lemma shiftedCauchy_fin2_diag_det_ne_zero
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    (M : Fin 2 → Fin 2 → Bool) (T : L) (x y : Fin 2 → K)
    (hT : 2 ≤ (minpoly K T).natDegree)
    (hx_ne : x 0 ≠ x 1) (hy_ne : y 0 ≠ y 1)
    (h00 : M 0 0 = true) (h11 : M 1 1 = true) :
    (shiftedCauchyMatrix M T x y).det ≠ 0 := by
  have hdenom := shift_add_algebraMap_ne_zero hT
  rw [Matrix.det_fin_two]
  by_cases h01 : M 0 1 = true
  · by_cases h10 : M 1 0 = true
    · simp only [shiftedCauchyMatrix, Matrix.of_apply, h00, h11, h01, h10, ↓reduceIte]
      set d00 := T + algebraMap K L (x 0 + y 0)
      set d01 := T + algebraMap K L (x 0 + y 1)
      set d10 := T + algebraMap K L (x 1 + y 0)
      set d11 := T + algebraMap K L (x 1 + y 1)
      have hd00 : d00 ≠ 0 := hdenom _
      have hd01 : d01 ≠ 0 := hdenom _
      have hd10 : d10 ≠ 0 := hdenom _
      have hd11 : d11 ≠ 0 := hdenom _
      intro hzero
      have hmul : (d00 * d01 * d10 * d11) * (d00⁻¹ * d11⁻¹ - d01⁻¹ * d10⁻¹) = 0 := by
        rw [hzero, mul_zero]
      have hclear :
          (d00 * d01 * d10 * d11) * (d00⁻¹ * d11⁻¹ - d01⁻¹ * d10⁻¹) =
            d01 * d10 - d00 * d11 := by
        calc
          (d00 * d01 * d10 * d11) * (d00⁻¹ * d11⁻¹ - d01⁻¹ * d10⁻¹)
              = (d00 * d00⁻¹) * (d11 * d11⁻¹) * (d01 * d10) -
                  (d01 * d01⁻¹) * (d10 * d10⁻¹) * (d00 * d11) := by ring
          _ = d01 * d10 - d00 * d11 := by
              rw [mul_inv_cancel₀ hd00, mul_inv_cancel₀ hd11,
                mul_inv_cancel₀ hd01, mul_inv_cancel₀ hd10]
              ring
      rw [hclear] at hmul
      have hfac : d01 * d10 - d00 * d11 =
          algebraMap K L (x 0 - x 1) * algebraMap K L (y 0 - y 1) := by
        simp only [d00, d01, d10, d11, map_add, map_sub]
        ring
      rw [hfac, mul_eq_zero] at hmul
      rcases hmul with hx0 | hy0
      · exact hx_ne (sub_eq_zero.mp ((algebraMap K L).injective (by simpa using hx0)))
      · exact hy_ne (sub_eq_zero.mp ((algebraMap K L).injective (by simpa using hy0)))
    · have h10f : M 1 0 = false := Bool.eq_false_iff.mpr h10
      simp only [shiftedCauchyMatrix, Matrix.of_apply, h00, h11, h01, h10f,
        Bool.false_eq_true, ↓reduceIte, mul_zero, sub_zero]
      exact mul_ne_zero (inv_ne_zero (hdenom _)) (inv_ne_zero (hdenom _))
  · have h01f : M 0 1 = false := Bool.eq_false_iff.mpr h01
    simp only [shiftedCauchyMatrix, Matrix.of_apply, h00, h11, h01f,
      Bool.false_eq_true, ↓reduceIte, zero_mul, sub_zero]
    exact mul_ne_zero (inv_ne_zero (hdenom _)) (inv_ne_zero (hdenom _))

private lemma shiftedCauchy_fin3_no02_det_ne_zero
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    (T : L) (hT : 4 ≤ (minpoly K T).natDegree)
    (x y : Fin 3 → K) (hx_inj : Function.Injective x) (hy_inj : Function.Injective y) :
    (shiftedCauchyMatrix
      (causalStaircaseMask (![0, 0, 0] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3))
      T x y).det ≠ 0 := by
  set M := causalStaircaseMask (![0, 0, 0] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3)
  have hcardE : (shiftedCauchyVisibleEdges M).card = 8 := by decide
  have ⟨hdeg_le, hcoeff⟩ :=
    clearedPoly_deg_and_recip_coeff M x y (by rw [hcardE]; omega)
  rw [hcardE] at hdeg_le hcoeff
  have htrunc := toTrunc4_recipPoly_eq_det M x y
  have hm00 : M 0 0 = true := by decide
  have hm01 : M 0 1 = true := by decide
  have hm02 : M 0 2 = false := by decide
  have hm10 : M 1 0 = true := by decide
  have hm11 : M 1 1 = true := by decide
  have hm12 : M 1 2 = true := by decide
  have hm20 : M 2 0 = true := by decide
  have hm21 : M 2 1 = true := by decide
  have hm22 : M 2 2 = true := by decide
  have hc5 : (shiftedCauchyClearedPoly M x y).coeff 5 = 0 := by
    have h0 := hcoeff 0 (by omega)
    have ha0 : (shiftedCauchyRecipPoly M x y).coeff 0 = (trunc4RowMatrix M x y).det.a0 :=
      congrArg Trunc4.a0 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (8 - 3 - 0) = 0
    rw [h0, ha0, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a0, Trunc4.sub_a0, Trunc4.mul_a0,
      Trunc4.one_a0, Trunc4.zero_a0]
    ring
  have hc4 : (shiftedCauchyClearedPoly M x y).coeff 4 = 0 := by
    have h1 := hcoeff 1 (by omega)
    have ha1 : (shiftedCauchyRecipPoly M x y).coeff 1 = (trunc4RowMatrix M x y).det.a1 :=
      congrArg Trunc4.a1 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (8 - 3 - 1) = 0
    rw [h1, ha1, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a1, Trunc4.sub_a1, Trunc4.mul_a0, Trunc4.mul_a1,
      Trunc4.one_a0, Trunc4.one_a1, Trunc4.zero_a0, Trunc4.zero_a1]
    ring
  have hc3 : (shiftedCauchyClearedPoly M x y).coeff 3 = -(x 1 - x 2) * (y 0 - y 1) := by
    have h2 := hcoeff 2 (by omega)
    have ha2 : (shiftedCauchyRecipPoly M x y).coeff 2 = (trunc4RowMatrix M x y).det.a2 :=
      congrArg Trunc4.a2 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (8 - 3 - 2) = -(x 1 - x 2) * (y 0 - y 1)
    rw [h2, ha2, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a2, Trunc4.sub_a2, Trunc4.mul_a0, Trunc4.mul_a1,
      Trunc4.mul_a2, Trunc4.one_a0, Trunc4.one_a1, Trunc4.one_a2, Trunc4.zero_a0, Trunc4.zero_a1,
      Trunc4.zero_a2]
    ring
  have hc3_ne : (shiftedCauchyClearedPoly M x y).coeff 3 ≠ 0 := by
    rw [hc3]
    refine mul_ne_zero (neg_ne_zero.mpr (sub_ne_zero.mpr fun h => ?_)) (sub_ne_zero.mpr fun h => ?_)
    · exact absurd (hx_inj h) (by decide)
    · exact absurd (hy_inj h) (by decide)
  have hP_ne : shiftedCauchyClearedPoly M x y ≠ 0 := fun h0 => hc3_ne (by simp [h0])
  have hP_deg : (shiftedCauchyClearedPoly M x y).natDegree ≤ 3 := by
    rw [Polynomial.natDegree_le_iff_coeff_eq_zero]
    intro N hN
    by_cases h4 : N = 4
    · subst h4; exact hc4
    · by_cases h5 : N = 5
      · subst h5; exact hc5
      · exact Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)
  exact masked_shifted_cauchy_det_ne_zero_of_lt_natDegree M T x y (by omega) hP_ne (by omega)

private lemma shiftedCauchy_fin3_no20_det_ne_zero
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    (T : L) (hT : 4 ≤ (minpoly K T).natDegree)
    (x y : Fin 3 → K) (hx_inj : Function.Injective x) (hy_inj : Function.Injective y) :
    (shiftedCauchyMatrix
      (causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![2, 2, 2] : Fin 3 → Fin 3))
      T x y).det ≠ 0 := by
  set M := causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![2, 2, 2] : Fin 3 → Fin 3)
  have hcardE : (shiftedCauchyVisibleEdges M).card = 8 := by decide
  have ⟨hdeg_le, hcoeff⟩ :=
    clearedPoly_deg_and_recip_coeff M x y (by rw [hcardE]; omega)
  rw [hcardE] at hdeg_le hcoeff
  have htrunc := toTrunc4_recipPoly_eq_det M x y
  have hm00 : M 0 0 = true := by decide
  have hm01 : M 0 1 = true := by decide
  have hm02 : M 0 2 = true := by decide
  have hm10 : M 1 0 = true := by decide
  have hm11 : M 1 1 = true := by decide
  have hm12 : M 1 2 = true := by decide
  have hm20 : M 2 0 = false := by decide
  have hm21 : M 2 1 = true := by decide
  have hm22 : M 2 2 = true := by decide
  have hc5 : (shiftedCauchyClearedPoly M x y).coeff 5 = 0 := by
    have h0 := hcoeff 0 (by omega)
    have ha0 : (shiftedCauchyRecipPoly M x y).coeff 0 = (trunc4RowMatrix M x y).det.a0 :=
      congrArg Trunc4.a0 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (8 - 3 - 0) = 0
    rw [h0, ha0, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a0, Trunc4.sub_a0, Trunc4.mul_a0,
      Trunc4.one_a0, Trunc4.zero_a0]
    ring
  have hc4 : (shiftedCauchyClearedPoly M x y).coeff 4 = 0 := by
    have h1 := hcoeff 1 (by omega)
    have ha1 : (shiftedCauchyRecipPoly M x y).coeff 1 = (trunc4RowMatrix M x y).det.a1 :=
      congrArg Trunc4.a1 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (8 - 3 - 1) = 0
    rw [h1, ha1, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a1, Trunc4.sub_a1, Trunc4.mul_a0, Trunc4.mul_a1,
      Trunc4.one_a0, Trunc4.one_a1, Trunc4.zero_a0, Trunc4.zero_a1]
    ring
  have hc3 : (shiftedCauchyClearedPoly M x y).coeff 3 = -(x 0 - x 1) * (y 1 - y 2) := by
    have h2 := hcoeff 2 (by omega)
    have ha2 : (shiftedCauchyRecipPoly M x y).coeff 2 = (trunc4RowMatrix M x y).det.a2 :=
      congrArg Trunc4.a2 htrunc
    change (shiftedCauchyClearedPoly M x y).coeff (8 - 3 - 2) = -(x 0 - x 1) * (y 1 - y 2)
    rw [h2, ha2, Matrix.det_fin_three]
    simp only [trunc4RowMatrix_fin3_apply, hm00, hm01, hm02, hm10, hm11, hm12, hm20, hm21, hm22,
      ne_eq, Fin.reduceEq, not_true_eq_false, not_false_eq_true, and_self, and_false, false_and,
      ↓reduceIte, Bool.false_eq_true, Trunc4.add_a2, Trunc4.sub_a2, Trunc4.mul_a0, Trunc4.mul_a1,
      Trunc4.mul_a2, Trunc4.one_a0, Trunc4.one_a1, Trunc4.one_a2, Trunc4.zero_a0, Trunc4.zero_a1,
      Trunc4.zero_a2]
    ring
  have hc3_ne : (shiftedCauchyClearedPoly M x y).coeff 3 ≠ 0 := by
    rw [hc3]
    refine mul_ne_zero (neg_ne_zero.mpr (sub_ne_zero.mpr fun h => ?_)) (sub_ne_zero.mpr fun h => ?_)
    · exact absurd (hx_inj h) (by decide)
    · exact absurd (hy_inj h) (by decide)
  have hP_ne : shiftedCauchyClearedPoly M x y ≠ 0 := fun h0 => hc3_ne (by simp [h0])
  have hP_deg : (shiftedCauchyClearedPoly M x y).natDegree ≤ 3 := by
    rw [Polynomial.natDegree_le_iff_coeff_eq_zero]
    intro N hN
    by_cases h4 : N = 4
    · subst h4; exact hc4
    · by_cases h5 : N = 5
      · subst h5; exact hc5
      · exact Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)
  exact masked_shifted_cauchy_det_ne_zero_of_lt_natDegree M T x y (by omega) hP_ne (by omega)

private lemma shiftedCauchy_fin3_full_det_ne_zero
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    (T : L) (hT : 2 ≤ (minpoly K T).natDegree)
    (x y : Fin 3 → K) (hx_inj : Function.Injective x) (hy_inj : Function.Injective y) :
    (shiftedCauchyMatrix
      (causalStaircaseMask (![0, 0, 0] : Fin 3 → Fin 3) (![2, 2, 2] : Fin 3 → Fin 3))
      T x y).det ≠ 0 := by
  set M := causalStaircaseMask (![0, 0, 0] : Fin 3 → Fin 3) (![2, 2, 2] : Fin 3 → Fin 3)
  have hM_all : ∀ i j : Fin 3, M i j = true := by decide
  have hdenom := shift_add_algebraMap_ne_zero hT
  let z : Fin 3 → L := fun i => T + algebraMap K L (x i)
  let w : Fin 3 → L := fun j => algebraMap K L (y j)
  have hd : ∀ i j : Fin 3, z i + w j ≠ 0 := by
    intro i j
    simpa [z, w, add_assoc] using hdenom (x i + y j)
  let rowProd : Fin 3 → L := fun i => (z i + w 0) * (z i + w 1) * (z i + w 2)
  let D : Matrix (Fin 3) (Fin 3) L := Matrix.diagonal rowProd
  let H : Matrix (Fin 3) (Fin 3) L :=
    Matrix.of fun i j =>
      match j with
      | 0 => (z i + w 1) * (z i + w 2)
      | 1 => (z i + w 0) * (z i + w 2)
      | 2 => (z i + w 0) * (z i + w 1)
  have hzw : ∀ i j : Fin 3, T + algebraMap K L (x i + y j) = z i + w j := by
    intro i j
    simp [z, w, add_assoc]
  have hmul : D * shiftedCauchyMatrix M T x y = H := by
    ext i j
    rw [Matrix.diagonal_mul]
    have hMij : M i j = true := hM_all i j
    simp only [shiftedCauchyMatrix, Matrix.of_apply, hMij, ↓reduceIte, rowProd, hzw]
    rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨j', rfl⟩
    · dsimp [H]
      calc
        (z i + w 0) * (z i + w 1) * (z i + w 2) * (z i + w 0)⁻¹
            = ((z i + w 0) * (z i + w 0)⁻¹) * ((z i + w 1) * (z i + w 2)) := by ring
        _ = (z i + w 1) * (z i + w 2) := by rw [mul_inv_cancel₀ (hd i 0), one_mul]
    · rcases Fin.eq_zero_or_eq_succ j' with rfl | ⟨j'', rfl⟩
      · rw [Fin.succ_zero_eq_one]
        dsimp [H]
        calc
          (z i + w 0) * (z i + w 1) * (z i + w 2) * (z i + w 1)⁻¹
              = ((z i + w 1) * (z i + w 1)⁻¹) * ((z i + w 0) * (z i + w 2)) := by ring
          _ = (z i + w 0) * (z i + w 2) := by rw [mul_inv_cancel₀ (hd i 1), one_mul]
      · have hj'' : j'' = 0 := Subsingleton.elim _ _
        subst hj''
        rw [Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
        dsimp [H]
        calc
          (z i + w 0) * (z i + w 1) * (z i + w 2) * (z i + w 2)⁻¹
              = ((z i + w 2) * (z i + w 2)⁻¹) * ((z i + w 0) * (z i + w 1)) := by ring
          _ = (z i + w 0) * (z i + w 1) := by rw [mul_inv_cancel₀ (hd i 2), one_mul]
  have hH_det : H.det =
      (z 0 - z 1) * (z 0 - z 2) * (z 1 - z 2) * (w 0 - w 1) * (w 0 - w 2) * (w 1 - w 2) := by
    rw [Matrix.det_fin_three]
    simp only [H, Matrix.of_apply, Fin.isValue]
    ring
  have hz_ne : ∀ {i j : Fin 3}, i ≠ j → z i - z j ≠ 0 := by
    intro i j hij h0
    have hEq : algebraMap K L (x i) = algebraMap K L (x j) := by
      dsimp [z] at h0
      exact add_left_cancel (sub_eq_zero.mp h0)
    exact hij (hx_inj ((algebraMap K L).injective hEq))
  have hw_ne : ∀ {i j : Fin 3}, i ≠ j → w i - w j ≠ 0 := by
    intro i j hij h0
    exact hij (hy_inj ((algebraMap K L).injective (sub_eq_zero.mp h0)))
  have hH_ne : H.det ≠ 0 := by
    rw [hH_det]
    refine mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero ?_ ?_) ?_) ?_) ?_) ?_
    · exact hz_ne (by decide)
    · exact hz_ne (by decide)
    · exact hz_ne (by decide)
    · exact hw_ne (by decide)
    · exact hw_ne (by decide)
    · exact hw_ne (by decide)
  intro hG0
  apply hH_ne
  rw [← hmul, Matrix.det_mul, hG0, mul_zero]

theorem t32_causal_staircase_nonsingular
    {K L : Type*} [Field K] [CharP K 2] [Field L] [Algebra K L]
    (T : L) (hdeg : (minpoly K T).natDegree = 4)
    (W : AddSubgroup K) (htrace : (minpoly K T).coeff 3 ∉ W)
    {e : ℕ} (he_lo : 1 ≤ e) (he_hi : e ≤ 3)
    (x y : Fin e → K) (hx_inj : Function.Injective x) (hy_inj : Function.Injective y)
    (hxW : ∀ i, x i ∈ W) (hyW : ∀ j, y j ∈ W)
    (L_idx R_idx : Fin e → Fin e) (hcausal : IsCausalStaircase L_idx R_idx) :
    (shiftedCauchyMatrix (causalStaircaseMask L_idx R_idx) T x y).det ≠ 0 := by
  have hT2 : 2 ≤ (minpoly K T).natDegree := by omega
  have hdenom := shift_add_algebraMap_ne_zero hT2
  obtain rfl | rfl | rfl : e = 1 ∨ e = 2 ∨ e = 3 := by omega
  · -- e = 1
    rw [Matrix.det_unique]
    have hdiag : causalStaircaseMask L_idx R_idx 0 0 = true := by
      dsimp [causalStaircaseMask]
      rw [Subsingleton.elim (L_idx 0) 0, Subsingleton.elim (R_idx 0) 0]
      decide
    dsimp [shiftedCauchyMatrix]
    rw [ite_eq_left_iff.mpr fun h => absurd hdiag h]
    exact inv_ne_zero (hdenom _)
  · -- e = 2
    have h00 : causalStaircaseMask L_idx R_idx 0 0 = true := by
      simp [causalStaircaseMask, (hcausal.2.2 0).1, (hcausal.2.2 0).2]
    have h11 : causalStaircaseMask L_idx R_idx 1 1 = true := by
      simp [causalStaircaseMask, (hcausal.2.2 1).1, (hcausal.2.2 1).2]
    exact shiftedCauchy_fin2_diag_det_ne_zero _ T x y hT2
      (fun h => absurd (hx_inj h) (by decide))
      (fun h => absurd (hy_inj h) (by decide)) h00 h11
  · -- e = 3 (`25` masks: `21` reducible + `4` irreducible)
    set M := causalStaircaseMask L_idx R_idx
    have hL0 : L_idx 0 = 0 := by
      have h := (hcausal.2.2 0).1
      omega
    have hR2 : R_idx 2 = 2 := by
      have h := (hcausal.2.2 2).2
      omega
    have hdiag : ∀ i : Fin 3, M i i = true := fun i => by
      simp [M, causalStaircaseMask, (hcausal.2.2 i).1, (hcausal.2.2 i).2]
    by_cases hR0 : R_idx 0 = 0
    · have hm01 : M 0 1 = false := by simp [M, causalStaircaseMask, hR0]
      have hm02 : M 0 2 = false := by simp [M, causalStaircaseMask, hR0]
      let M_sub : Fin 2 → Fin 2 → Bool := fun i j => M i.succ j.succ
      have hsub_ne := shiftedCauchy_fin2_diag_det_ne_zero M_sub T
        (fun i => x i.succ) (fun j => y j.succ) hT2
        (fun h => absurd (hx_inj h) (by decide))
        (fun h => absurd (hy_inj h) (by decide))
        (hdiag 1) (hdiag 2)
      have hdet_fac :
          (shiftedCauchyMatrix M T x y).det =
            (shiftedCauchyMatrix M T x y 0 0) *
              (shiftedCauchyMatrix M_sub T (fun i => x i.succ) (fun j => y j.succ)).det := by
        rw [Matrix.det_fin_three, Matrix.det_fin_two]
        simp only [shiftedCauchyMatrix, Matrix.of_apply, hm01, hm02, Bool.false_eq_true,
          ↓reduceIte, M_sub, Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
        ring
      rw [hdet_fac]
      refine mul_ne_zero ?_ hsub_ne
      have hd0 := hdiag 0
      simp only [shiftedCauchyMatrix, Matrix.of_apply, hd0, ↓reduceIte]
      exact inv_ne_zero (hdenom _)
    · by_cases hL1 : L_idx 1 = 1
      · have hL2_ge : (1 : Fin 3) ≤ L_idx 2 := hL1 ▸ hcausal.1 (by decide : (1 : Fin 3) ≤ 2)
        have hm10 : M 1 0 = false := by simp [M, causalStaircaseMask, hL1]
        have hm20 : M 2 0 = false := by
          simp only [M, causalStaircaseMask, decide_eq_false_iff_not, not_and]
          intro hle
          omega
        let M_sub : Fin 2 → Fin 2 → Bool := fun i j => M i.succ j.succ
        have hsub_ne := shiftedCauchy_fin2_diag_det_ne_zero M_sub T
          (fun i => x i.succ) (fun j => y j.succ) hT2
          (fun h => absurd (hx_inj h) (by decide))
          (fun h => absurd (hy_inj h) (by decide))
          (hdiag 1) (hdiag 2)
        have hdet_fac :
            (shiftedCauchyMatrix M T x y).det =
              (shiftedCauchyMatrix M T x y 0 0) *
                (shiftedCauchyMatrix M_sub T (fun i => x i.succ) (fun j => y j.succ)).det := by
          rw [Matrix.det_fin_three, Matrix.det_fin_two]
          simp only [shiftedCauchyMatrix, Matrix.of_apply, hm10, hm20, Bool.false_eq_true,
            ↓reduceIte, M_sub, Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
          ring
        rw [hdet_fac]
        refine mul_ne_zero ?_ hsub_ne
        have hd0 := hdiag 0
        simp only [shiftedCauchyMatrix, Matrix.of_apply, hd0, ↓reduceIte]
        exact inv_ne_zero (hdenom _)
      · by_cases hL2 : L_idx 2 = 2
        · have hm20 : M 2 0 = false := by simp [M, causalStaircaseMask, hL2]
          have hm21 : M 2 1 = false := by simp [M, causalStaircaseMask, hL2]
          let M_sub : Fin 2 → Fin 2 → Bool := fun i j => M i.castSucc j.castSucc
          have hsub_ne := shiftedCauchy_fin2_diag_det_ne_zero M_sub T
            (fun i => x i.castSucc) (fun j => y j.castSucc) hT2
            (fun h => absurd (hx_inj h) (by decide))
            (fun h => absurd (hy_inj h) (by decide))
            (hdiag 0) (hdiag 1)
          have hdet_fac :
              (shiftedCauchyMatrix M T x y).det =
                (shiftedCauchyMatrix M_sub T (fun i => x i.castSucc) (fun j => y j.castSucc)).det *
                  (shiftedCauchyMatrix M T x y 2 2) := by
            rw [Matrix.det_fin_three, Matrix.det_fin_two]
            simp only [shiftedCauchyMatrix, Matrix.of_apply, hm20, hm21, Bool.false_eq_true,
              ↓reduceIte, M_sub, Fin.castSucc_zero, Fin.castSucc_one]
            ring
          rw [hdet_fac]
          refine mul_ne_zero hsub_ne ?_
          have hd2 := hdiag 2
          simp only [shiftedCauchyMatrix, Matrix.of_apply, hd2, ↓reduceIte]
          exact inv_ne_zero (hdenom _)
        · by_cases hR1 : R_idx 1 = 1
          · have hR0_le : R_idx 0 ≤ (1 : Fin 3) := hR1 ▸ hcausal.2.1 (by decide : (0 : Fin 3) ≤ 1)
            have hm02 : M 0 2 = false := by
              simp only [M, causalStaircaseMask, decide_eq_false_iff_not, not_and]
              intro _ hle
              omega
            have hm12 : M 1 2 = false := by simp [M, causalStaircaseMask, hR1]
            let M_sub : Fin 2 → Fin 2 → Bool := fun i j => M i.castSucc j.castSucc
            have hsub_ne := shiftedCauchy_fin2_diag_det_ne_zero M_sub T
              (fun i => x i.castSucc) (fun j => y j.castSucc) hT2
              (fun h => absurd (hx_inj h) (by decide))
              (fun h => absurd (hy_inj h) (by decide))
              (hdiag 0) (hdiag 1)
            have hdet_fac :
                (shiftedCauchyMatrix M T x y).det =
                  (shiftedCauchyMatrix M_sub T (fun i => x i.castSucc) (fun j => y j.castSucc)).det *
                    (shiftedCauchyMatrix M T x y 2 2) := by
              rw [Matrix.det_fin_three, Matrix.det_fin_two]
              simp only [shiftedCauchyMatrix, Matrix.of_apply, hm02, hm12, Bool.false_eq_true,
                ↓reduceIte, M_sub, Fin.castSucc_zero, Fin.castSucc_one]
              ring
            rw [hdet_fac]
            refine mul_ne_zero hsub_ne ?_
            have hd2 := hdiag 2
            simp only [shiftedCauchyMatrix, Matrix.of_apply, hd2, ↓reduceIte]
            exact inv_ne_zero (hdenom _)
          · have hL1_zero : L_idx 1 = 0 := by
              have h := (hcausal.2.2 1).1
              omega
            have hR1_two : R_idx 1 = 2 := by
              have h := (hcausal.2.2 1).2
              omega
            have hL2_cases : L_idx 2 = 0 ∨ L_idx 2 = 1 := by
              have h := (hcausal.2.2 2).1
              omega
            have hR0_cases : R_idx 0 = 1 ∨ R_idx 0 = 2 := by
              omega
            rcases hL2_cases with hL2_0 | hL2_1 <;> rcases hR0_cases with hR0_1 | hR0_2
            · have hLR : L_idx = ![0, 0, 0] ∧ R_idx = ![1, 2, 2] := by
                constructor <;> (ext i; fin_cases i <;> simp_all)
              rw [show M = causalStaircaseMask (![0, 0, 0] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3)
                by simp [M, hLR.1, hLR.2]]
              exact shiftedCauchy_fin3_no02_det_ne_zero T (by omega) x y hx_inj hy_inj
            · have hLR : L_idx = ![0, 0, 0] ∧ R_idx = ![2, 2, 2] := by
                constructor <;> (ext i; fin_cases i <;> simp_all)
              rw [show M = causalStaircaseMask (![0, 0, 0] : Fin 3 → Fin 3) (![2, 2, 2] : Fin 3 → Fin 3)
                by simp [M, hLR.1, hLR.2]]
              exact shiftedCauchy_fin3_full_det_ne_zero T hT2 x y hx_inj hy_inj
            · have hLR : L_idx = ![0, 0, 1] ∧ R_idx = ![1, 2, 2] := by
                constructor <;> (ext i; fin_cases i <;> simp_all)
              have hM_eq : M = causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3) := by
                simp [M, hLR.1, hLR.2]
              rw [hM_eq]
              have ⟨hmonic, hP_deg, hP_c3⟩ := t32_band_three_hole_cleared_poly x y
              have hP_c4 : (shiftedCauchyClearedPoly
                  (causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![1, 2, 2] : Fin 3 → Fin 3)) x y).coeff 4 = 1 := by
                rw [← hP_deg, ← Polynomial.leadingCoeff, hmonic.leadingCoeff]
              have hc3_mem : x 0 + x 2 + y 0 + y 2 ∈ W :=
                W.add_mem (W.add_mem (W.add_mem (hxW 0) (hxW 2)) (hyW 0)) (hyW 2)
              refine (masked_shifted_cauchy_det_ne_zero_of_trace_mismatch _ T x y hT2
                (by rw [hP_deg, hdeg]) ?_).2
              rw [hdeg, show 4 - 1 = 3 from rfl, hP_c3, hP_c4, one_mul]
              intro hEq
              exact htrace (hEq ▸ hc3_mem)
            · have hLR : L_idx = ![0, 0, 1] ∧ R_idx = ![2, 2, 2] := by
                constructor <;> (ext i; fin_cases i <;> simp_all)
              rw [show M = causalStaircaseMask (![0, 0, 1] : Fin 3 → Fin 3) (![2, 2, 2] : Fin 3 → Fin 3)
                by simp [M, hLR.1, hLR.2]]
              exact shiftedCauchy_fin3_no20_det_ne_zero T (by omega) x y hx_inj hy_inj

/-! ### 4. Symbolic `T64` (`D = 8`) Four-Hole Critical Degree-8 Theorems -/

private lemma det_fin4_explicit {R : Type*} [CommRing R] (A : Matrix (Fin 4) (Fin 4) R) :
    A.det =
      A 0 0 * (A 1 1 * A 2 2 * A 3 3 + A 1 2 * A 2 3 * A 3 1 + A 1 3 * A 2 1 * A 3 2 -
               A 1 3 * A 2 2 * A 3 1 - A 1 1 * A 2 3 * A 3 2 - A 1 2 * A 2 1 * A 3 3) -
      A 0 1 * (A 1 0 * A 2 2 * A 3 3 + A 1 2 * A 2 3 * A 3 0 + A 1 3 * A 2 0 * A 3 2 -
               A 1 3 * A 2 2 * A 3 0 - A 1 0 * A 2 3 * A 3 2 - A 1 2 * A 2 0 * A 3 3) +
      A 0 2 * (A 1 0 * A 2 1 * A 3 3 + A 1 1 * A 2 3 * A 3 0 + A 1 3 * A 2 0 * A 3 1 -
               A 1 3 * A 2 1 * A 3 0 - A 1 0 * A 2 3 * A 3 1 - A 1 1 * A 2 0 * A 3 3) -
      A 0 3 * (A 1 0 * A 2 1 * A 3 2 + A 1 1 * A 2 2 * A 3 0 + A 1 2 * A 2 0 * A 3 1 -
               A 1 2 * A 2 1 * A 3 0 - A 1 0 * A 2 2 * A 3 1 - A 1 1 * A 2 0 * A 3 2) := by
  rw [Matrix.det_succ_row_zero, Fin.sum_univ_four]
  simp only [Matrix.det_fin_three, Matrix.submatrix_apply, Fin.val_zero, Fin.val_one,
    Fin.val_two, pow_zero, pow_one, one_mul, neg_one_mul]
  have hs :
      Fin.succ (0 : Fin 3) = (1 : Fin 4) ∧
      Fin.succ (1 : Fin 3) = (2 : Fin 4) ∧
      Fin.succ (2 : Fin 3) = (3 : Fin 4) ∧
      Fin.succAbove (0 : Fin 4) (0 : Fin 3) = 1 ∧
      Fin.succAbove (0 : Fin 4) (1 : Fin 3) = 2 ∧
      Fin.succAbove (0 : Fin 4) (2 : Fin 3) = 3 ∧
      Fin.succAbove (1 : Fin 4) (0 : Fin 3) = 0 ∧
      Fin.succAbove (1 : Fin 4) (1 : Fin 3) = 2 ∧
      Fin.succAbove (1 : Fin 4) (2 : Fin 3) = 3 ∧
      Fin.succAbove (2 : Fin 4) (0 : Fin 3) = 0 ∧
      Fin.succAbove (2 : Fin 4) (1 : Fin 3) = 1 ∧
      Fin.succAbove (2 : Fin 4) (2 : Fin 3) = 3 ∧
      Fin.succAbove (3 : Fin 4) (0 : Fin 3) = 0 ∧
      Fin.succAbove (3 : Fin 4) (1 : Fin 3) = 1 ∧
      Fin.succAbove (3 : Fin 4) (2 : Fin 3) = 2 ∧
      ((3 : Fin 4) : ℕ) = 3 := by decide
  rcases hs with ⟨h1, h2, h3, a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32, hv3⟩
  rw [h1, h2, h3, a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32, hv3]
  ring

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
  set M₁ := causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![1, 2, 3, 3] : Fin 4 → Fin 4)
  set M₂ := causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)
  set M₃ := causalStaircaseMask (![0, 0, 1, 2] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)
  have h1 : (shiftedCauchyClearedPoly M₁ x y).Monic ∧
      (shiftedCauchyClearedPoly M₁ x y).natDegree = 8 ∧
      (shiftedCauchyClearedPoly M₁ x y).coeff 7 = x 0 + x 2 + y 1 + y 3 := by
    have hcardE : (shiftedCauchyVisibleEdges M₁).card = 12 := by decide
    have ⟨hdeg_le, hcoeff⟩ := clearedPoly_deg_and_recip_coeff M₁ x y (by rw [hcardE]; omega)
    rw [hcardE] at hdeg_le hcoeff
    have htrunc := toTrunc4_recipPoly_eq_det M₁ x y
    have hm :
        M₁ 0 0 = true ∧ M₁ 0 1 = true ∧ M₁ 0 2 = false ∧ M₁ 0 3 = false ∧
        M₁ 1 0 = true ∧ M₁ 1 1 = true ∧ M₁ 1 2 = true ∧ M₁ 1 3 = false ∧
        M₁ 2 0 = true ∧ M₁ 2 1 = true ∧ M₁ 2 2 = true ∧ M₁ 2 3 = true ∧
        M₁ 3 0 = false ∧ M₁ 3 1 = true ∧ M₁ 3 2 = true ∧ M₁ 3 3 = true := by decide
    rcases hm with ⟨m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23, m30, m31, m32, m33⟩
    set A := trunc4RowMatrix M₁ x y
    have e02 : A 0 2 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m02]
    have e03 : A 0 3 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m03]
    have e13 : A 1 3 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m13]
    have e30 : A 3 0 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m30]
    have e00 : A 0 0 = ⟨1, x 0 + y 1, 0, 0⟩ := by simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03]
    have e01 : A 0 1 = ⟨1, x 0 + y 0, 0, 0⟩ := by simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03]
    have e10 : A 1 0 = ⟨1, (x 1 + y 1) + (x 1 + y 2), (x 1 + y 1) * (x 1 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul2]
    have e11 : A 1 1 = ⟨1, (x 1 + y 0) + (x 1 + y 2), (x 1 + y 0) * (x 1 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul2]
    have e12 : A 1 2 = ⟨1, (x 1 + y 0) + (x 1 + y 1), (x 1 + y 0) * (x 1 + y 1), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul2]
    have e20 : A 2 0 = ⟨1, (x 2 + y 1) + (x 2 + y 2) + (x 2 + y 3),
        (x 2 + y 1) * (x 2 + y 2) + ((x 2 + y 1) + (x 2 + y 2)) * (x 2 + y 3),
        (x 2 + y 1) * (x 2 + y 2) * (x 2 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e21 : A 2 1 = ⟨1, (x 2 + y 0) + (x 2 + y 2) + (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 2) + ((x 2 + y 0) + (x 2 + y 2)) * (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 2) * (x 2 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e22 : A 2 2 = ⟨1, (x 2 + y 0) + (x 2 + y 1) + (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 1) + ((x 2 + y 0) + (x 2 + y 1)) * (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 1) * (x 2 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e23 : A 2 3 = ⟨1, (x 2 + y 0) + (x 2 + y 1) + (x 2 + y 2),
        (x 2 + y 0) * (x 2 + y 1) + ((x 2 + y 0) + (x 2 + y 1)) * (x 2 + y 2),
        (x 2 + y 0) * (x 2 + y 1) * (x 2 + y 2)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e31 : A 3 1 = ⟨1, (x 3 + y 2) + (x 3 + y 3), (x 3 + y 2) * (x 3 + y 3), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33, trunc4_mul2]
    have e32 : A 3 2 = ⟨1, (x 3 + y 1) + (x 3 + y 3), (x 3 + y 1) * (x 3 + y 3), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33, trunc4_mul2]
    have e33 : A 3 3 = ⟨1, (x 3 + y 1) + (x 3 + y 2), (x 3 + y 1) * (x 3 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33, trunc4_mul2]
    have hc8 : (shiftedCauchyClearedPoly M₁ x y).coeff 8 = 1 := by
      have h0 := hcoeff 0 (by omega)
      have ha0 : (shiftedCauchyRecipPoly M₁ x y).coeff 0 = A.det.a0 := congrArg Trunc4.a0 htrunc
      change (shiftedCauchyClearedPoly M₁ x y).coeff (12 - 4 - 0) = 1
      rw [h0, ha0, det_fin4_explicit, e00, e01, e02, e03, e10, e11, e12, e13,
        e20, e21, e22, e23, e30, e31, e32, e33]
      simp
    have hc7 : (shiftedCauchyClearedPoly M₁ x y).coeff 7 = x 0 + x 2 + y 1 + y 3 := by
      have h1' := hcoeff 1 (by omega)
      have ha1 : (shiftedCauchyRecipPoly M₁ x y).coeff 1 = A.det.a1 := congrArg Trunc4.a1 htrunc
      change (shiftedCauchyClearedPoly M₁ x y).coeff (12 - 4 - 1) = x 0 + x 2 + y 1 + y 3
      rw [h1', ha1, det_fin4_explicit, e00, e01, e02, e03, e10, e11, e12, e13,
        e20, e21, e22, e23, e30, e31, e32, e33]
      simp only [Trunc4.add_a0, Trunc4.add_a1, Trunc4.sub_a0, Trunc4.sub_a1,
        Trunc4.mul_a0, Trunc4.mul_a1, Trunc4.zero_a0, Trunc4.zero_a1]
      exact char2_eq_of_sub_eq_two_mul (q := x 1 + x 2 + x 3 + y 0 + y 1 + y 2) (by ring)
    have hdeg : (shiftedCauchyClearedPoly M₁ x y).natDegree = 8 :=
      le_antisymm hdeg_le (Polynomial.le_natDegree_of_ne_zero (by rw [hc8]; exact one_ne_zero))
    exact ⟨by rw [Polynomial.Monic, Polynomial.leadingCoeff, hdeg, hc8], hdeg, hc7⟩
  have h2 : (shiftedCauchyClearedPoly M₂ x y).natDegree = 8 ∧
      (shiftedCauchyClearedPoly M₂ x y).coeff 8 = (x 1 + x 2) * (y 1 + y 2) ∧
      (shiftedCauchyClearedPoly M₂ x y).coeff 8 ≠ 0 ∧
      (shiftedCauchyClearedPoly M₂ x y).coeff 7 = 0 := by
    have hcardE : (shiftedCauchyVisibleEdges M₂).card = 14 := by decide
    have ⟨hdeg_le, hcoeff⟩ := clearedPoly_deg_and_recip_coeff M₂ x y (by rw [hcardE]; omega)
    rw [hcardE] at hdeg_le hcoeff
    have htrunc := toTrunc4_recipPoly_eq_det M₂ x y
    have hm :
        M₂ 0 0 = true ∧ M₂ 0 1 = true ∧ M₂ 0 2 = true ∧ M₂ 0 3 = false ∧
        M₂ 1 0 = true ∧ M₂ 1 1 = true ∧ M₂ 1 2 = true ∧ M₂ 1 3 = true ∧
        M₂ 2 0 = true ∧ M₂ 2 1 = true ∧ M₂ 2 2 = true ∧ M₂ 2 3 = true ∧
        M₂ 3 0 = false ∧ M₂ 3 1 = true ∧ M₂ 3 2 = true ∧ M₂ 3 3 = true := by decide
    rcases hm with ⟨m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23, m30, m31, m32, m33⟩
    set A := trunc4RowMatrix M₂ x y
    have e03 : A 0 3 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m03]
    have e30 : A 3 0 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m30]
    have e00 : A 0 0 = ⟨1, (x 0 + y 1) + (x 0 + y 2), (x 0 + y 1) * (x 0 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03, trunc4_mul2]
    have e01 : A 0 1 = ⟨1, (x 0 + y 0) + (x 0 + y 2), (x 0 + y 0) * (x 0 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03, trunc4_mul2]
    have e02 : A 0 2 = ⟨1, (x 0 + y 0) + (x 0 + y 1), (x 0 + y 0) * (x 0 + y 1), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03, trunc4_mul2]
    have e10 : A 1 0 = ⟨1, (x 1 + y 1) + (x 1 + y 2) + (x 1 + y 3),
        (x 1 + y 1) * (x 1 + y 2) + ((x 1 + y 1) + (x 1 + y 2)) * (x 1 + y 3),
        (x 1 + y 1) * (x 1 + y 2) * (x 1 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e11 : A 1 1 = ⟨1, (x 1 + y 0) + (x 1 + y 2) + (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 2) + ((x 1 + y 0) + (x 1 + y 2)) * (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 2) * (x 1 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e12 : A 1 2 = ⟨1, (x 1 + y 0) + (x 1 + y 1) + (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 1) + ((x 1 + y 0) + (x 1 + y 1)) * (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 1) * (x 1 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e13 : A 1 3 = ⟨1, (x 1 + y 0) + (x 1 + y 1) + (x 1 + y 2),
        (x 1 + y 0) * (x 1 + y 1) + ((x 1 + y 0) + (x 1 + y 1)) * (x 1 + y 2),
        (x 1 + y 0) * (x 1 + y 1) * (x 1 + y 2)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e20 : A 2 0 = ⟨1, (x 2 + y 1) + (x 2 + y 2) + (x 2 + y 3),
        (x 2 + y 1) * (x 2 + y 2) + ((x 2 + y 1) + (x 2 + y 2)) * (x 2 + y 3),
        (x 2 + y 1) * (x 2 + y 2) * (x 2 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e21 : A 2 1 = ⟨1, (x 2 + y 0) + (x 2 + y 2) + (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 2) + ((x 2 + y 0) + (x 2 + y 2)) * (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 2) * (x 2 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e22 : A 2 2 = ⟨1, (x 2 + y 0) + (x 2 + y 1) + (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 1) + ((x 2 + y 0) + (x 2 + y 1)) * (x 2 + y 3),
        (x 2 + y 0) * (x 2 + y 1) * (x 2 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e23 : A 2 3 = ⟨1, (x 2 + y 0) + (x 2 + y 1) + (x 2 + y 2),
        (x 2 + y 0) * (x 2 + y 1) + ((x 2 + y 0) + (x 2 + y 1)) * (x 2 + y 2),
        (x 2 + y 0) * (x 2 + y 1) * (x 2 + y 2)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul3]
    have e31 : A 3 1 = ⟨1, (x 3 + y 2) + (x 3 + y 3), (x 3 + y 2) * (x 3 + y 3), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33, trunc4_mul2]
    have e32 : A 3 2 = ⟨1, (x 3 + y 1) + (x 3 + y 3), (x 3 + y 1) * (x 3 + y 3), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33, trunc4_mul2]
    have e33 : A 3 3 = ⟨1, (x 3 + y 1) + (x 3 + y 2), (x 3 + y 1) * (x 3 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33, trunc4_mul2]
    have hdetA : A.det =
        A 0 0 * (A 1 1 * A 2 2 * A 3 3 + A 1 2 * A 2 3 * A 3 1 + A 1 3 * A 2 1 * A 3 2 -
                 A 1 3 * A 2 2 * A 3 1 - A 1 1 * A 2 3 * A 3 2 - A 1 2 * A 2 1 * A 3 3) -
        A 0 1 * (A 1 0 * A 2 2 * A 3 3 + A 1 3 * A 2 0 * A 3 2 -
                 A 1 0 * A 2 3 * A 3 2 - A 1 2 * A 2 0 * A 3 3) +
        A 0 2 * (A 1 0 * A 2 1 * A 3 3 + A 1 3 * A 2 0 * A 3 1 -
                 A 1 0 * A 2 3 * A 3 1 - A 1 1 * A 2 0 * A 3 3) := by
      rw [det_fin4_explicit, e03, e30]
      ring
    have hc10 : (shiftedCauchyClearedPoly M₂ x y).coeff 10 = 0 := by
      have h0 := hcoeff 0 (by omega)
      have ha0 : (shiftedCauchyRecipPoly M₂ x y).coeff 0 = A.det.a0 := congrArg Trunc4.a0 htrunc
      change (shiftedCauchyClearedPoly M₂ x y).coeff (14 - 4 - 0) = 0
      rw [h0, ha0, hdetA, e00, e01, e02, e10, e11, e12, e13, e20, e21, e22, e23, e31, e32, e33]
      simp
    have hc9 : (shiftedCauchyClearedPoly M₂ x y).coeff 9 = 0 := by
      have h1' := hcoeff 1 (by omega)
      have ha1 : (shiftedCauchyRecipPoly M₂ x y).coeff 1 = A.det.a1 := congrArg Trunc4.a1 htrunc
      change (shiftedCauchyClearedPoly M₂ x y).coeff (14 - 4 - 1) = 0
      rw [h1', ha1, hdetA, e00, e01, e02, e10, e11, e12, e13, e20, e21, e22, e23, e31, e32, e33]
      simp only [Trunc4.add_a0, Trunc4.add_a1, Trunc4.sub_a0, Trunc4.sub_a1,
        Trunc4.mul_a0, Trunc4.mul_a1]
      ring
    have hc8 : (shiftedCauchyClearedPoly M₂ x y).coeff 8 = (x 1 + x 2) * (y 1 + y 2) := by
      have h2' := hcoeff 2 (by omega)
      have ha2 : (shiftedCauchyRecipPoly M₂ x y).coeff 2 = A.det.a2 := congrArg Trunc4.a2 htrunc
      change (shiftedCauchyClearedPoly M₂ x y).coeff (14 - 4 - 2) = (x 1 + x 2) * (y 1 + y 2)
      rw [h2', ha2, hdetA, e00, e01, e02, e10, e11, e12, e13, e20, e21, e22, e23, e31, e32, e33]
      simp only [Trunc4.add_a0, Trunc4.add_a1, Trunc4.add_a2,
        Trunc4.sub_a0, Trunc4.sub_a1, Trunc4.sub_a2,
        Trunc4.mul_a0, Trunc4.mul_a1, Trunc4.mul_a2]
      exact char2_eq_of_sub_eq_two_mul (q := -x 1 * y 1 - x 2 * y 2) (by ring)
    have hc7 : (shiftedCauchyClearedPoly M₂ x y).coeff 7 = 0 := by
      have h3' := hcoeff 3 (by omega)
      have ha3 : (shiftedCauchyRecipPoly M₂ x y).coeff 3 = A.det.a3 := congrArg Trunc4.a3 htrunc
      change (shiftedCauchyClearedPoly M₂ x y).coeff (14 - 4 - 3) = 0
      rw [h3', ha3, hdetA, e00, e01, e02, e10, e11, e12, e13, e20, e21, e22, e23, e31, e32, e33]
      simp only [Trunc4.add_a0, Trunc4.add_a1, Trunc4.add_a2, Trunc4.add_a3,
        Trunc4.sub_a0, Trunc4.sub_a1, Trunc4.sub_a2, Trunc4.sub_a3,
        Trunc4.mul_a0, Trunc4.mul_a1, Trunc4.mul_a2, Trunc4.mul_a3]
      exact char2_eq_of_sub_eq_two_mul
        (q := -(x 1 - x 2) * (y 1 - y 2) * (x 0 + x 1 + x 2 + x 3 + y 0 + y 1 + y 2 + y 3))
        (by ring)
    have hc8_ne : (shiftedCauchyClearedPoly M₂ x y).coeff 8 ≠ 0 := by
      rw [hc8]
      have hx12 : x 1 + x 2 ≠ 0 := by
        rw [← CharTwo.sub_eq_add]
        exact sub_ne_zero.mpr fun h => absurd (hx_inj h) (by decide)
      have hy12 : y 1 + y 2 ≠ 0 := by
        rw [← CharTwo.sub_eq_add]
        exact sub_ne_zero.mpr fun h => absurd (hy_inj h) (by decide)
      exact mul_ne_zero hx12 hy12
    have hdeg_le8 : (shiftedCauchyClearedPoly M₂ x y).natDegree ≤ 8 := by
      rw [Polynomial.natDegree_le_iff_coeff_eq_zero]
      intro N hN
      by_cases h9 : N = 9
      · subst h9; exact hc9
      · by_cases h10 : N = 10
        · subst h10; exact hc10
        · exact Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)
    have hdeg : (shiftedCauchyClearedPoly M₂ x y).natDegree = 8 :=
      le_antisymm hdeg_le8 (Polynomial.le_natDegree_of_ne_zero hc8_ne)
    exact ⟨hdeg, hc8, hc8_ne, hc7⟩
  have h3 : (shiftedCauchyClearedPoly M₃ x y).Monic ∧
      (shiftedCauchyClearedPoly M₃ x y).natDegree = 8 ∧
      (shiftedCauchyClearedPoly M₃ x y).coeff 7 = x 1 + x 3 + y 0 + y 2 := by
    have hcardE : (shiftedCauchyVisibleEdges M₃).card = 12 := by decide
    have ⟨hdeg_le, hcoeff⟩ := clearedPoly_deg_and_recip_coeff M₃ x y (by rw [hcardE]; omega)
    rw [hcardE] at hdeg_le hcoeff
    have htrunc := toTrunc4_recipPoly_eq_det M₃ x y
    have hm :
        M₃ 0 0 = true ∧ M₃ 0 1 = true ∧ M₃ 0 2 = true ∧ M₃ 0 3 = false ∧
        M₃ 1 0 = true ∧ M₃ 1 1 = true ∧ M₃ 1 2 = true ∧ M₃ 1 3 = true ∧
        M₃ 2 0 = false ∧ M₃ 2 1 = true ∧ M₃ 2 2 = true ∧ M₃ 2 3 = true ∧
        M₃ 3 0 = false ∧ M₃ 3 1 = false ∧ M₃ 3 2 = true ∧ M₃ 3 3 = true := by decide
    rcases hm with ⟨m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23, m30, m31, m32, m33⟩
    set A := trunc4RowMatrix M₃ x y
    have e03 : A 0 3 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m03]
    have e20 : A 2 0 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m20]
    have e30 : A 3 0 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m30]
    have e31 : A 3 1 = 0 := by simp [A, trunc4RowMatrix_fin4_apply, m31]
    have e00 : A 0 0 = ⟨1, (x 0 + y 1) + (x 0 + y 2), (x 0 + y 1) * (x 0 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03, trunc4_mul2]
    have e01 : A 0 1 = ⟨1, (x 0 + y 0) + (x 0 + y 2), (x 0 + y 0) * (x 0 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03, trunc4_mul2]
    have e02 : A 0 2 = ⟨1, (x 0 + y 0) + (x 0 + y 1), (x 0 + y 0) * (x 0 + y 1), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m00, m01, m02, m03, trunc4_mul2]
    have e10 : A 1 0 = ⟨1, (x 1 + y 1) + (x 1 + y 2) + (x 1 + y 3),
        (x 1 + y 1) * (x 1 + y 2) + ((x 1 + y 1) + (x 1 + y 2)) * (x 1 + y 3),
        (x 1 + y 1) * (x 1 + y 2) * (x 1 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e11 : A 1 1 = ⟨1, (x 1 + y 0) + (x 1 + y 2) + (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 2) + ((x 1 + y 0) + (x 1 + y 2)) * (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 2) * (x 1 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e12 : A 1 2 = ⟨1, (x 1 + y 0) + (x 1 + y 1) + (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 1) + ((x 1 + y 0) + (x 1 + y 1)) * (x 1 + y 3),
        (x 1 + y 0) * (x 1 + y 1) * (x 1 + y 3)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e13 : A 1 3 = ⟨1, (x 1 + y 0) + (x 1 + y 1) + (x 1 + y 2),
        (x 1 + y 0) * (x 1 + y 1) + ((x 1 + y 0) + (x 1 + y 1)) * (x 1 + y 2),
        (x 1 + y 0) * (x 1 + y 1) * (x 1 + y 2)⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m10, m11, m12, m13, trunc4_mul3]
    have e21 : A 2 1 = ⟨1, (x 2 + y 2) + (x 2 + y 3), (x 2 + y 2) * (x 2 + y 3), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul2]
    have e22 : A 2 2 = ⟨1, (x 2 + y 1) + (x 2 + y 3), (x 2 + y 1) * (x 2 + y 3), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul2]
    have e23 : A 2 3 = ⟨1, (x 2 + y 1) + (x 2 + y 2), (x 2 + y 1) * (x 2 + y 2), 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m20, m21, m22, m23, trunc4_mul2]
    have e32 : A 3 2 = ⟨1, x 3 + y 3, 0, 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33]
    have e33 : A 3 3 = ⟨1, x 3 + y 2, 0, 0⟩ := by
      simp [A, trunc4RowMatrix_fin4_apply, m30, m31, m32, m33]
    have hc8 : (shiftedCauchyClearedPoly M₃ x y).coeff 8 = 1 := by
      have h0 := hcoeff 0 (by omega)
      have ha0 : (shiftedCauchyRecipPoly M₃ x y).coeff 0 = A.det.a0 := congrArg Trunc4.a0 htrunc
      change (shiftedCauchyClearedPoly M₃ x y).coeff (12 - 4 - 0) = 1
      rw [h0, ha0, det_fin4_explicit, e00, e01, e02, e03, e10, e11, e12, e13,
        e20, e21, e22, e23, e30, e31, e32, e33]
      simp
    have hc7 : (shiftedCauchyClearedPoly M₃ x y).coeff 7 = x 1 + x 3 + y 0 + y 2 := by
      have h1' := hcoeff 1 (by omega)
      have ha1 : (shiftedCauchyRecipPoly M₃ x y).coeff 1 = A.det.a1 := congrArg Trunc4.a1 htrunc
      change (shiftedCauchyClearedPoly M₃ x y).coeff (12 - 4 - 1) = x 1 + x 3 + y 0 + y 2
      rw [h1', ha1, det_fin4_explicit, e00, e01, e02, e03, e10, e11, e12, e13,
        e20, e21, e22, e23, e30, e31, e32, e33]
      simp only [Trunc4.add_a0, Trunc4.add_a1, Trunc4.sub_a0, Trunc4.sub_a1,
        Trunc4.mul_a0, Trunc4.mul_a1, Trunc4.zero_a0, Trunc4.zero_a1]
      exact char2_eq_of_sub_eq_two_mul (q := x 0 + x 1 + x 2 + y 1 + y 2 + y 3) (by ring)
    have hdeg : (shiftedCauchyClearedPoly M₃ x y).natDegree = 8 :=
      le_antisymm hdeg_le (Polynomial.le_natDegree_of_ne_zero (by rw [hc8]; exact one_ne_zero))
    exact ⟨by rw [Polynomial.Monic, Polynomial.leadingCoeff, hdeg, hc8], hdeg, hc7⟩
  exact ⟨h1, h2, h3⟩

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
  set M₁ := causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![1, 2, 3, 3] : Fin 4 → Fin 4)
  set M₂ := causalStaircaseMask (![0, 0, 0, 1] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)
  set M₃ := causalStaircaseMask (![0, 0, 1, 2] : Fin 4 → Fin 4) (![2, 3, 3, 3] : Fin 4 → Fin 4)
  have hT2 : 2 ≤ (minpoly K T).natDegree := by omega
  rcases t64_four_hole_critical_deg8_cleared_polys x y hx_inj hy_inj with
    ⟨⟨hP1_mon, hP1_deg, hP1_c7⟩, ⟨hP2_deg, _, hP2_c8_ne, hP2_c7⟩, ⟨hP3_mon, hP3_deg, hP3_c7⟩⟩
  refine ⟨?_, ?_, ?_⟩
  · have hc8 : (shiftedCauchyClearedPoly M₁ x y).coeff 8 = 1 := by
      rw [← hP1_deg, ← Polynomial.leadingCoeff, hP1_mon.leadingCoeff]
    have hmem : x 0 + x 2 + y 1 + y 3 ∈ W :=
      W.add_mem (W.add_mem (W.add_mem (hxW 0) (hxW 2)) (hyW 1)) (hyW 3)
    refine (masked_shifted_cauchy_det_ne_zero_of_trace_mismatch M₁ T x y hT2
      (by rw [hP1_deg, hdeg]) ?_).2
    rw [hdeg, show 8 - 1 = 7 from rfl, hP1_c7, hc8, one_mul]
    exact fun hEq => htrace (hEq ▸ hmem)
  · have htr_ne_zero : (minpoly K T).coeff 7 ≠ 0 :=
      fun h0 => htrace (h0 ▸ W.zero_mem)
    refine (masked_shifted_cauchy_det_ne_zero_of_trace_mismatch M₂ T x y hT2
      (by rw [hP2_deg, hdeg]) ?_).2
    rw [hdeg, show 8 - 1 = 7 from rfl, hP2_c7]
    exact Ne.symm (mul_ne_zero hP2_c8_ne htr_ne_zero)
  · have hc8 : (shiftedCauchyClearedPoly M₃ x y).coeff 8 = 1 := by
      rw [← hP3_deg, ← Polynomial.leadingCoeff, hP3_mon.leadingCoeff]
    have hmem : x 1 + x 3 + y 0 + y 2 ∈ W :=
      W.add_mem (W.add_mem (W.add_mem (hxW 1) (hxW 3)) (hyW 0)) (hyW 2)
    refine (masked_shifted_cauchy_det_ne_zero_of_trace_mismatch M₃ T x y hT2
      (by rw [hP3_deg, hdeg]) ?_).2
    rw [hdeg, show 8 - 1 = 7 from rfl, hP3_c7, hc8, one_mul]
    exact fun hEq => htrace (hEq ▸ hmem)

/-! ### 5. Symbolic Non-Vacuity Witness Over `GaloisField 2 8` (`|K| = 256`, `D = 4`, `D = 8`) -/

private lemma prod_X_sub_C_monic_deg_and_subleading
    {L : Type*} [Field L] {ι : Type*} [DecidableEq ι]
    (S : Finset ι) (r : ι → L) :
    (∏ s ∈ S, (Polynomial.X - Polynomial.C (r s))).Monic ∧
    (∏ s ∈ S, (Polynomial.X - Polynomial.C (r s))).natDegree = S.card ∧
    (0 < S.card →
      (∏ s ∈ S, (Polynomial.X - Polynomial.C (r s))).coeff (S.card - 1) = - ∑ s ∈ S, r s) := by
  induction S using Finset.induction_on with
  | empty =>
      refine ⟨Polynomial.monic_one, Polynomial.natDegree_one, fun h => by simp at h⟩
  | @insert a S ha ih =>
      rcases ih with ⟨hmon, hdeg, hsub⟩
      set Q := ∏ s ∈ S, (Polynomial.X - Polynomial.C (r s))
      have hcard : (insert a S).card = S.card + 1 := Finset.card_insert_of_notMem ha
      have hmon_lin : (Polynomial.X - Polynomial.C (r a)).Monic := Polynomial.monic_X_sub_C (r a)
      have hmon_ins : (∏ s ∈ insert a S, (Polynomial.X - Polynomial.C (r s))).Monic := by
        rw [Finset.prod_insert ha]
        exact hmon_lin.mul hmon
      have hdeg_ins : (∏ s ∈ insert a S, (Polynomial.X - Polynomial.C (r s))).natDegree =
          (insert a S).card := by
        rw [Finset.prod_insert ha, hcard, hmon_lin.natDegree_mul hmon,
          Polynomial.natDegree_X_sub_C, hdeg, add_comm]
      refine ⟨hmon_ins, hdeg_ins, fun _ => ?_⟩
      rw [Finset.prod_insert ha, Finset.sum_insert ha, hcard, Nat.add_sub_cancel]
      by_cases hS0 : S.card = 0
      · have hS_emp : S = ∅ := Finset.card_eq_zero.mp hS0
        subst hS_emp
        dsimp [Q]
        simp
      · have hS_pos : 0 < S.card := Nat.pos_of_ne_zero hS0
        have hidx : S.card = (S.card - 1) + 1 := by omega
        have hQ_lead : Q.coeff S.card = 1 := by
          rw [← hdeg, ← Polynomial.leadingCoeff, hmon.leadingCoeff]
        calc
          ((Polynomial.X - Polynomial.C (r a)) * Q).coeff S.card
              = (Polynomial.X * Q).coeff ((S.card - 1) + 1) -
                  (Polynomial.C (r a) * Q).coeff S.card := by
                    rw [sub_mul, Polynomial.coeff_sub, ← hidx]
          _ = Q.coeff (S.card - 1) - r a * Q.coeff S.card := by
                rw [mul_comm Polynomial.X Q, Polynomial.coeff_mul_X, Polynomial.coeff_C_mul]
          _ = - (r a + ∑ s ∈ S, r s) := by
                rw [hsub hS_pos, hQ_lead, mul_one]
                ring

private lemma prod_X_sub_C_dvd_of_injective_roots
    {L : Type*} [Field L] {ι : Type*} [DecidableEq ι]
    (S : Finset ι) (r : ι → L) (hr_inj : Function.Injective r)
    (q : L[X]) (hroots : ∀ s ∈ S, q.eval (r s) = 0) :
    (∏ s ∈ S, (Polynomial.X - Polynomial.C (r s))) ∣ q := by
  induction S using Finset.induction_on with
  | empty => simp
  | @insert a S ha ih =>
      rw [Finset.prod_insert ha]
      have hdvdS : (∏ s ∈ S, (Polynomial.X - Polynomial.C (r s))) ∣ q :=
        ih (fun s hs => hroots s (Finset.mem_insert_of_mem hs))
      rcases hdvdS with ⟨u, rfl⟩
      have heval_a : ((∏ s ∈ S, (Polynomial.X - Polynomial.C (r s))) * u).eval (r a) = 0 :=
        hroots a (Finset.mem_insert_self a S)
      rw [Polynomial.eval_mul, Polynomial.eval_prod] at heval_a
      have hprod_ne : (∏ s ∈ S, (Polynomial.X - Polynomial.C (r s)).eval (r a)) ≠ 0 := by
        refine Finset.prod_ne_zero_iff.mpr fun s hs => ?_
        simp only [Polynomial.eval_sub, Polynomial.eval_X, Polynomial.eval_C, sub_ne_zero]
        intro hEq
        exact ha (hr_inj hEq ▸ hs)
      have hu0 : u.eval (r a) = 0 := (mul_eq_zero.mp heval_a).resolve_left hprod_ne
      rcases Polynomial.dvd_iff_isRoot.mpr hu0 with ⟨w, rfl⟩
      refine ⟨w, by ring⟩

private lemma minpoly_natDegree_and_trace_of_galois_orbit_injective
    {K L : Type*} [Field K] [Field L] [Algebra K L] [FiniteDimensional K L] [IsGalois K L]
    (β : L) (hinj : Function.Injective (fun g : Gal(L/K) => g β))
    (hpos : 0 < Module.finrank K L) :
    (minpoly K β).natDegree = Module.finrank K L ∧
    algebraMap K L ((minpoly K β).coeff (Module.finrank K L - 1)) =
      - ∑ g : Gal(L/K), g β := by
  classical
  let d := Module.finrank K L
  have hcard_gal : Fintype.card Gal(L/K) = d :=
    Fintype.card_eq_nat_card.trans (IsGalois.card_aut_eq_finrank K L)
  have hint : IsIntegral K β := Algebra.IsIntegral.isIntegral β
  set μ := minpoly K β
  have hμ_monic : μ.Monic := minpoly.monic hint
  let q : L[X] := μ.map (algebraMap K L)
  have hq_monic : q.Monic := hμ_monic.map (algebraMap K L)
  have hq_deg : q.natDegree = μ.natDegree := hμ_monic.natDegree_map (algebraMap K L)
  have hμ_le_d : μ.natDegree ≤ d := by
    have hadj : Module.finrank K (IntermediateField.adjoin K ({β} : Set L)) = μ.natDegree :=
      IntermediateField.adjoin.finrank hint
    let valHom := IntermediateField.val (IntermediateField.adjoin K ({β} : Set L))
    have hval_le : Module.finrank K (IntermediateField.adjoin K ({β} : Set L)) ≤ d :=
      LinearMap.finrank_le_finrank_of_injective (f := valHom.toLinearMap) valHom.injective
    omega
  have hroots : ∀ g ∈ (Finset.univ : Finset Gal(L/K)), q.eval (g β) = 0 := by
    intro g _
    rw [Polynomial.eval_map, ← Polynomial.aeval_def,
      show g β = g.toAlgHom β from rfl, Polynomial.aeval_algHom_apply,
      minpoly.aeval K β, map_zero]
  have hdvd : (∏ g : Gal(L/K), (Polynomial.X - Polynomial.C (g β))) ∣ q :=
    prod_X_sub_C_dvd_of_injective_roots Finset.univ (fun g : Gal(L/K) => g β) hinj q hroots
  have ⟨hR_monic, hR_deg_raw, hR_sub⟩ :=
    prod_X_sub_C_monic_deg_and_subleading (Finset.univ : Finset Gal(L/K)) (fun g => g β)
  have hR_deg : (∏ g : Gal(L/K), (Polynomial.X - Polynomial.C (g β))).natDegree = d := by
    simp [hR_deg_raw, hcard_gal]
  have hd_le_q : d ≤ q.natDegree := by
    have hle := Polynomial.natDegree_le_of_dvd hdvd hq_monic.ne_zero
    omega
  have hμ_deg : μ.natDegree = d := by omega
  rcases hdvd with ⟨w, hw_eq⟩
  have hw_ne : w ≠ 0 := by
    intro hw0
    rw [hw0, mul_zero] at hw_eq
    exact hq_monic.ne_zero hw_eq
  have hw_deg : w.natDegree = 0 := by
    have hmul_deg := Polynomial.natDegree_mul hR_monic.ne_zero hw_ne
    rw [← hw_eq, hq_deg, hμ_deg, hR_deg] at hmul_deg
    omega
  have hw_lead : w.leadingCoeff = 1 := by
    have hlead : q.leadingCoeff =
        (∏ g : Gal(L/K), (Polynomial.X - Polynomial.C (g β))).leadingCoeff * w.leadingCoeff := by
      rw [hw_eq, Polynomial.leadingCoeff_mul]
    rw [hq_monic.leadingCoeff, hR_monic.leadingCoeff, one_mul] at hlead
    exact hlead.symm
  have hw_one : w = 1 := by
    rw [Polynomial.eq_C_of_natDegree_eq_zero hw_deg]
    rw [Polynomial.leadingCoeff, hw_deg] at hw_lead
    rw [hw_lead, map_one]
  rw [hw_one, mul_one] at hw_eq
  refine ⟨hμ_deg, ?_⟩
  have hq_coeff : q.coeff (d - 1) = algebraMap K L (μ.coeff (d - 1)) :=
    Polynomial.coeff_map (algebraMap K L) (d - 1)
  rw [← hq_coeff, hw_eq]
  have hsub_univ := hR_sub (by simpa [hcard_gal] using hpos)
  simpa [hcard_gal] using hsub_univ

private lemma exists_shift_with_minpoly_deg_and_trace_one
    (K : Type) [Field K] [Finite K] [CharP K 2]
    (d : ℕ) [NeZero d] (hd_pos : 0 < d) :
    ∃ (L : Type) (_ : Field L) (_ : Algebra K L) (T : L),
      (minpoly K T).natDegree = d ∧ (minpoly K T).coeff (d - 1) = 1 := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let L := FiniteField.Extension K 2 d
  have hfinrank : Module.finrank K L = d := FiniteField.finrank_extension K 2 d
  let b := IsGalois.normalBasis K L
  let α : L := b 1
  have hα_orbit : ∀ g : Gal(L/K), g α = b g :=
    fun g => (IsGalois.normalBasis_apply g).symm
  have hα_inj : Function.Injective (fun g : Gal(L/K) => g α) := by
    intro g₁ g₂ hEq
    dsimp at hEq
    rw [hα_orbit, hα_orbit] at hEq
    exact b.injective hEq
  have hsum_ne : (∑ g : Gal(L/K), g α) ≠ 0 := by
    intro hsum0
    have hlin : ∑ g : Gal(L/K), (1 : K) • b g = 0 := by
      simpa [hα_orbit] using hsum0
    have h10 : (1 : K) = 0 :=
      Fintype.linearIndependent_iff.mp b.linearIndependent (fun _ => (1 : K)) hlin 1
    exact one_ne_zero h10
  have ⟨_, hα_tr⟩ :=
    minpoly_natDegree_and_trace_of_galois_orbit_injective (K := K) (L := L) α hα_inj
      (by rw [hfinrank]; exact hd_pos)
  rw [hfinrank] at hα_tr
  set c : K := (minpoly K α).coeff (d - 1)
  have hc_ne : c ≠ 0 := by
    intro hc0
    apply hsum_ne
    have h0 : algebraMap K L c = 0 := by rw [hc0, map_zero]
    rw [hα_tr, neg_eq_zero] at h0
    exact h0
  let T : L := algebraMap K L c⁻¹ * α
  have hT_orbit : ∀ g : Gal(L/K), g T = algebraMap K L c⁻¹ * g α := by
    intro g
    have hm := map_mul g (algebraMap K L c⁻¹) α
    have hc_fix : g (algebraMap K L c⁻¹) = algebraMap K L c⁻¹ := g.commutes c⁻¹
    dsimp [T]
    rw [hm, hc_fix]
  have hT_inj : Function.Injective (fun g : Gal(L/K) => g T) := by
    intro g₁ g₂ hEq
    dsimp at hEq
    rw [hT_orbit, hT_orbit] at hEq
    have hfac_ne : algebraMap K L c⁻¹ ≠ 0 := fun h0 =>
      inv_ne_zero hc_ne ((algebraMap K L).injective (by rw [h0, map_zero]))
    exact hα_inj (mul_left_cancel₀ hfac_ne hEq)
  have ⟨hT_deg, hT_tr⟩ :=
    minpoly_natDegree_and_trace_of_galois_orbit_injective (K := K) (L := L) T hT_inj
      (by rw [hfinrank]; exact hd_pos)
  rw [hfinrank] at hT_deg hT_tr
  have hT_c1 : (minpoly K T).coeff (d - 1) = 1 := by
    apply (algebraMap K L).injective
    rw [hT_tr, map_one]
    have hpull : (∑ g : Gal(L/K), g T) = algebraMap K L c⁻¹ * ∑ g : Gal(L/K), g α := by
      simp_rw [hT_orbit, ← Finset.mul_sum]
    have hneg_sum : - ∑ g : Gal(L/K), g α = algebraMap K L c := hα_tr.symm
    calc
      - ∑ g : Gal(L/K), g T
          = algebraMap K L c⁻¹ * (- ∑ g : Gal(L/K), g α) := by rw [hpull]; ring
      _ = algebraMap K L c⁻¹ * algebraMap K L c := by rw [hneg_sum]
      _ = 1 := by rw [← map_mul, inv_mul_cancel₀ hc_ne, map_one]
  exact ⟨L, inferInstance, inferInstance, T, hT_deg, hT_c1⟩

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
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let K : Type := GaloisField 2 8
  let _ : Fintype K := Fintype.ofFinite K
  have hcardK : Fintype.card K = 256 := by
    rw [Fintype.card_eq_nat_card, GaloisField.card 2 8 (by norm_num)]
    norm_num
  obtain ⟨L₃₂, hF32, hA32, T₃₂, hdeg32, htr32⟩ :=
    exists_shift_with_minpoly_deg_and_trace_one K 4 (by omega)
  obtain ⟨L₆₄, hF64, hA64, T₆₄, hdeg64, htr64⟩ :=
    exists_shift_with_minpoly_deg_and_trace_one K 8 (by omega)
  let U : Submodule (ZMod 2) K := Submodule.span (ZMod 2) ({(1 : K)} : Set K)
  obtain ⟨V, hCompl⟩ := Submodule.exists_isCompl U
  let W : AddSubgroup K := V.toAddSubgroup
  have h1_not_mem : (1 : K) ∉ W := by
    intro h1V
    have h1U : (1 : K) ∈ U := Submodule.subset_span (Set.mem_singleton (1 : K))
    have h1_bot : (1 : K) ∈ U ⊓ V := ⟨h1U, h1V⟩
    rw [hCompl.inf_eq_bot, Submodule.mem_bot] at h1_bot
    exact one_ne_zero h1_bot
  have hfinK : Module.finrank (ZMod 2) K = 8 := GaloisField.finrank 2 (by norm_num)
  have hfinU : Module.finrank (ZMod 2) U = 1 :=
    finrank_span_singleton (one_ne_zero : (1 : K) ≠ 0)
  have hfin_add : Module.finrank (ZMod 2) U + Module.finrank (ZMod 2) V = 8 := by
    rw [Submodule.finrank_add_eq_of_isCompl hCompl, hfinK]
  have hfinV : 7 ≤ Module.finrank (ZMod 2) V := by omega
  let _ : Fintype V := Fintype.ofFinite V
  have hcardV : 4 ≤ Fintype.card V := by
    rw [Fintype.card_eq_nat_card, Module.natCard_eq_pow_finrank (K := ZMod 2) (V := V),
      Nat.card_zmod 2]
    have hpow : 2 ^ 7 ≤ 2 ^ Module.finrank (ZMod 2) V :=
      Nat.pow_le_pow_right (by omega) hfinV
    omega
  let eV : Fin (Fintype.card V) ≃ V := (Fintype.equivFin V).symm
  let x : Fin 4 → K := fun i => (eV ⟨i.1, by omega⟩).1
  have hx_inj : Function.Injective x := by
    intro i j hij
    have heV_eq : eV ⟨i.1, by omega⟩ = eV ⟨j.1, by omega⟩ := Subtype.ext hij
    have hfin_eq := eV.injective heV_eq
    exact Fin.ext (Fin.mk.inj hfin_eq)
  have hxW : ∀ i, x i ∈ W := fun i => (eV ⟨i.1, by omega⟩).2
  refine ⟨K, L₃₂, L₆₄, inferInstance, inferInstance, inferInstance,
    hF32, hA32, hF64, hA64, T₃₂, T₆₄, W, x, x,
    hcardK, hdeg32, hdeg64, ?_, ?_, hx_inj, hx_inj, hxW, hxW⟩
  · simpa [htr32] using h1_not_mem
  · simpa [htr64] using h1_not_mem

end ServalV2Bounds
