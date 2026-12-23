module

public import Mathlib.Algebra.Polynomial.AlgebraMap
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Data.ZMod.Basic
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.FieldTheory.Minpoly.Field
public import Mathlib.FieldTheory.PrimitiveElement
public import Mathlib.LinearAlgebra.Basis.Basic
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Dual.Lemmas
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

/-!
# Degree-`D` Matrix-Pencil Non-Vanishing & `PC6`/`PC5` Repair-Pencil Proofs (`A + θ B`)

Formal proofs of all six theorems in Section 2 of `Challenge.lean`:
- `matrix_pencil_det_eq_zero_iff`
- `matrix_pencil_det_eq_zero_iff_of_irreducible`
- `rectangular_matrix_pencil_full_col_rank_iff`
- `krylov_reduced_pencil_det_ne_zero`
- `pc6_binary_pencil_48_deg64_nonsingular_iff`
- `nonvacuous_pc6_binary_pencil_48_deg64`
-/

open scoped BigOperators Matrix Polynomial

namespace ServalV2Bounds

/-! ### Evaluation and Degree Lemmas for Formal Matrix Pencils -/

private lemma aeval_det_pencil
    {F L : Type*} [CommRing F] [CommRing L] [Algebra F L]
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι F) (θ : L) :
    Polynomial.aeval θ (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C).det =
      (A.map (algebraMap F L) + θ • B.map (algebraMap F L)).det := by
  have hmap := RingHom.map_det (Polynomial.aeval θ).toRingHom
    (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C)
  convert hmap using 2
  ext i j
  simp [RingHom.mapMatrix_apply, Matrix.map_apply, smul_eq_mul, Algebra.algebraMap_eq_smul_one]

private lemma natDegree_zsmul_unit_le
    {F : Type*} [CommRing F] (u : ℤˣ) (q : F[X]) :
    ((u : ℤ) • q).natDegree ≤ q.natDegree := by
  rcases Int.units_eq_one_or u with rfl | rfl <;> simp

private lemma natDegree_det_pencil_le
    {F : Type*} [CommRing F]
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι F) :
    (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C).det.natDegree ≤
      Fintype.card ι := by
  set M := A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C
  have hentry : ∀ i j : ι, (M i j).natDegree ≤ 1 := by
    intro i j
    dsimp [M]
    refine (Polynomial.natDegree_add_le _ _).trans ?_
    rw [Polynomial.natDegree_C, max_le_iff]
    refine ⟨Nat.zero_le 1, ?_⟩
    simpa [smul_eq_mul] using
      (Polynomial.natDegree_mul_le (p := (Polynomial.X : F[X])) (q := Polynomial.C (B i j))).trans
        (by simpa using Polynomial.natDegree_X_le)
  rw [Matrix.det_apply]
  refine (Polynomial.natDegree_sum_le _ _).trans ?_
  rw [Finset.fold_max_le]
  refine ⟨Nat.zero_le _, fun σ _ => ?_⟩
  refine (natDegree_zsmul_unit_le (Equiv.Perm.sign σ) _).trans ?_
  refine (Polynomial.natDegree_prod_le _ _).trans ?_
  calc
    (∑ i : ι, (M (σ i) i).natDegree) ≤ ∑ _i : ι, 1 :=
      Finset.sum_le_sum fun i _ => hentry (σ i) i
    _ = Fintype.card ι := by simp

/-! ### Square Pencil Non-Vanishing Theorems -/

theorem matrix_pencil_det_eq_zero_iff_of_irreducible
    {F L : Type*} [Field F] [CommRing L] [Nontrivial L] [Algebra F L]
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι F) {p : F[X]} (hp : Irreducible p)
    (θ : L) (hθ : Polynomial.aeval θ p = 0)
    (hdeg : Fintype.card ι < p.natDegree) :
    (A.map (algebraMap F L) + θ • B.map (algebraMap F L)).det = 0 ↔
      (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C).det = 0 := by
  set P := (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C).det
  rw [← aeval_det_pencil A B θ]
  constructor
  · intro heval
    have hevalP : Polynomial.aeval θ P = 0 := heval
    by_contra hP
    have hnot_dvd : ¬ (p ∣ P) := by
      intro hdvd
      have hle := Polynomial.natDegree_le_of_dvd hdvd hP
      have hP_le : P.natDegree ≤ Fintype.card ι := natDegree_det_pencil_le A B
      omega
    have hcop : IsCoprime p P := hp.coprime_iff_not_dvd.mpr hnot_dvd
    rcases hcop with ⟨u, v, huv⟩
    have h1 : Polynomial.aeval θ (u * p + v * P) = Polynomial.aeval θ (1 : F[X]) :=
      congrArg (Polynomial.aeval θ) huv
    simp [hθ, hevalP] at h1
  · intro hP
    change (Polynomial.aeval θ) P = 0
    rw [hP, map_zero]

theorem matrix_pencil_det_eq_zero_iff
    {F L : Type*} [Field F] [Field L] [Algebra F L]
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι F) (θ : L)
    (hdeg : Fintype.card ι < (minpoly F θ).natDegree) :
    (A.map (algebraMap F L) + θ • B.map (algebraMap F L)).det = 0 ↔
      (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C).det = 0 := by
  have hne : minpoly F θ ≠ 0 := by
    intro h0
    rw [h0, Polynomial.natDegree_zero] at hdeg
    omega
  have hint : IsIntegral F θ := by
    by_contra hnot
    exact hne (minpoly.eq_zero hnot)
  exact matrix_pencil_det_eq_zero_iff_of_irreducible A B
    (minpoly.irreducible hint) θ (minpoly.aeval F θ) hdeg

/-! ### Rectangular `r × f` Full-Column-Rank Minor Equivalence -/

private lemma mulVec_injective_iff_exists_minor_ne_zero
    {L : Type*} [Field L] {r f : ℕ} (M : Matrix (Fin r) (Fin f) L) :
    (∀ v : Fin f → L, M.mulVec v = 0 → v = 0) ↔
      ∃ g : Fin f → Fin r, (M.submatrix g id).det ≠ 0 := by
  constructor
  · intro hinj
    let W : Submodule L (Fin f → L) := Submodule.span L (Set.range fun i : Fin r => M i)
    let Φ : (Fin f → L) →ₗ[L] Module.Dual L W :=
      { toFun := fun v =>
          { toFun := fun w => dotProduct w.1 v
            map_add' := fun w₁ w₂ => add_dotProduct w₁.1 w₂.1 v
            map_smul' := fun c w => smul_dotProduct c w.1 v }
        map_add' := fun v₁ v₂ => by ext w; exact dotProduct_add w.1 v₁ v₂
        map_smul' := fun c v => by ext w; exact dotProduct_smul c w.1 v }
    have hΦ_inj : Function.Injective Φ := by
      rw [← LinearMap.ker_eq_bot, Submodule.eq_bot_iff]
      intro v hv
      apply hinj v
      ext i
      have hi : M i ∈ W := Submodule.subset_span ⟨i, rfl⟩
      have h0 : Φ v ⟨M i, hi⟩ = 0 := by
        rw [LinearMap.mem_ker.mp hv]
        rfl
      simpa [Matrix.mulVec, Φ] using h0
    have hle1 : Module.finrank L (Fin f → L) ≤ Module.finrank L (Module.Dual L W) :=
      LinearMap.finrank_le_finrank_of_injective hΦ_inj
    rw [Subspace.dual_finrank_eq, Module.finrank_pi, Fintype.card_fin] at hle1
    have hle2 : Module.finrank L W ≤ f := by
      simpa [Module.finrank_pi, Fintype.card_fin] using W.finrank_le
    have hW_top : W = ⊤ := by
      apply Submodule.eq_top_of_finrank_eq
      rw [Module.finrank_pi, Fintype.card_fin]
      omega
    obtain ⟨s, hs_sub, hs_span, hs_lin⟩ := exists_linearIndependent L (Set.range fun i : Fin r => M i)
    have hs_top : Submodule.span L s = ⊤ := hs_span.trans hW_top
    let b : Module.Basis s L (Fin f → L) :=
      Module.Basis.mk hs_lin (by rw [Subtype.range_coe, hs_top])
    let _ : Fintype s := ((Set.finite_range fun i : Fin r => M i).subset hs_sub).fintype
    have hcard_s : Fintype.card s = f := by
      have hfr := Module.finrank_eq_card_basis b
      rw [Module.finrank_pi, Fintype.card_fin] at hfr
      exact hfr.symm
    let e : Fin f ≃ s := Fintype.equivOfCardEq (by simp [hcard_s])
    have hex_g : ∀ k : Fin f, ∃ i : Fin r, M i = (e k).1 :=
      fun k => hs_sub (e k).2
    choose g hg using hex_g
    refine ⟨g, ?_⟩
    have hlin_g : LinearIndependent L (fun k : Fin f => M (g k)) := by
      have hcomp : (fun k : Fin f => M (g k)) = (fun x : s => (x : Fin f → L)) ∘ e := by
        funext k
        exact hg k
      rw [hcomp]
      exact hs_lin.comp e e.injective
    intro hdet0
    have hdetT : (M.submatrix g id)ᵀ.det = 0 := by rw [Matrix.det_transpose, hdet0]
    obtain ⟨c, hc_ne, hc_mul⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdetT
    have hsum0 : ∑ k : Fin f, c k • M (g k) = 0 := by
      ext j
      have hj := congrFun hc_mul j
      simp [Matrix.mulVec, dotProduct, mul_comm] at hj ⊢
      exact hj
    exact hc_ne (Fintype.linearIndependent_iff.mp hlin_g c hsum0 |> fun h => funext h)
  · rintro ⟨g, hdet⟩ v hv
    have hsub_v : (M.submatrix g id).mulVec v = 0 := by
      ext k
      simpa [Matrix.mulVec, dotProduct] using congrFun hv (g k)
    have hunit : IsUnit (M.submatrix g id).det := isUnit_iff_ne_zero.mpr hdet
    have hinv := congrArg ((M.submatrix g id)⁻¹.mulVec) hsub_v
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hunit, Matrix.one_mulVec,
      Matrix.mulVec_zero] at hinv
    exact hinv

theorem rectangular_matrix_pencil_full_col_rank_iff
    {F L : Type*} [Field F] [Field L] [Algebra F L]
    {r f : ℕ} (A' B' : Matrix (Fin r) (Fin f) F) (θ : L)
    (hdeg : f < (minpoly F θ).natDegree) :
    (∀ v : Fin f → L,
      (A'.map (algebraMap F L) + θ • B'.map (algebraMap F L)).mulVec v = 0 → v = 0) ↔
      ∃ g : Fin f → Fin r,
        (((A'.map Polynomial.C + (Polynomial.X : F[X]) • B'.map Polynomial.C).submatrix g id).det) ≠ 0 := by
  rw [mulVec_injective_iff_exists_minor_ne_zero]
  refine ⟨?_, ?_⟩ <;> rintro ⟨g, hg⟩ <;> refine ⟨g, ?_⟩
  · have hsubL :
        (A'.map (algebraMap F L) + θ • B'.map (algebraMap F L)).submatrix g id =
          (A'.submatrix g id).map (algebraMap F L) + θ • (B'.submatrix g id).map (algebraMap F L) := by
      ext i j; simp
    have hsubX :
        (A'.map Polynomial.C + (Polynomial.X : F[X]) • B'.map Polynomial.C).submatrix g id =
          (A'.submatrix g id).map Polynomial.C +
            (Polynomial.X : F[X]) • (B'.submatrix g id).map Polynomial.C := by
      ext i j; simp
    rw [hsubL] at hg
    rw [hsubX]
    exact (matrix_pencil_det_eq_zero_iff (A'.submatrix g id) (B'.submatrix g id) θ
      (by simpa using hdeg)).not.mp hg
  · have hsubL :
        (A'.map (algebraMap F L) + θ • B'.map (algebraMap F L)).submatrix g id =
          (A'.submatrix g id).map (algebraMap F L) + θ • (B'.submatrix g id).map (algebraMap F L) := by
      ext i j; simp
    have hsubX :
        (A'.map Polynomial.C + (Polynomial.X : F[X]) • B'.map Polynomial.C).submatrix g id =
          (A'.submatrix g id).map Polynomial.C +
            (Polynomial.X : F[X]) • (B'.submatrix g id).map Polynomial.C := by
      ext i j; simp
    rw [hsubX] at hg
    rw [hsubL]
    exact (matrix_pencil_det_eq_zero_iff (A'.submatrix g id) (B'.submatrix g id) θ
      (by simpa using hdeg)).not.mpr hg

/-! ### Krylov Companion Pencil & Binary Degree-64 `PC6`/`PC5` Corollaries -/

theorem krylov_reduced_pencil_det_ne_zero
    {F L : Type*} [Field F] [CommRing L] [Nontrivial L] [Algebra F L]
    {f : ℕ} (T : Matrix (Fin f) (Fin f) F)
    {p : F[X]} (hp : Irreducible p) (θ : L) (hθ : Polynomial.aeval θ p = 0)
    (hdeg : f < p.natDegree) :
    (θ • (1 : Matrix (Fin f) (Fin f) L) + T.map (algebraMap F L)).det ≠ 0 := by
  have hrw :
      θ • (1 : Matrix (Fin f) (Fin f) L) + T.map (algebraMap F L) =
        T.map (algebraMap F L) + θ • (1 : Matrix (Fin f) (Fin f) F).map (algebraMap F L) := by
    ext i j
    by_cases hij : i = j <;> simp [hij, add_comm]
  rw [hrw]
  intro hzero
  have hpoly0 := (matrix_pencil_det_eq_zero_iff_of_irreducible T 1 hp θ hθ
    (by simpa using hdeg)).mp hzero
  have hchar :
      T.map Polynomial.C + (Polynomial.X : F[X]) • (1 : Matrix (Fin f) (Fin f) F).map Polynomial.C =
        Matrix.charmatrix (-T) := by
    ext i j
    by_cases hij : i = j <;> simp [Matrix.charmatrix, hij, sub_neg_eq_add, add_comm]
  rw [hchar] at hpoly0
  exact (Matrix.charpoly_monic (-T)).ne_zero hpoly0

section ZModCommRingAlignment
attribute [-instance] Nat.fact_prime_two

theorem pc6_binary_pencil_48_deg64_nonsingular_iff
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {f : ℕ} (hf : f ≤ 48)
    (A B : Matrix (Fin f) (Fin f) (ZMod 2))
    {p : (ZMod 2)[X]} (hp : Irreducible p) (hp_deg : p.natDegree = 64)
    (θ : L) (hθ : Polynomial.aeval θ p = 0) :
    (A.map (algebraMap (ZMod 2) L) + θ • B.map (algebraMap (ZMod 2) L)).det ≠ 0 ↔
      (A.map Polynomial.C + (Polynomial.X : (ZMod 2)[X]) • B.map Polynomial.C).det ≠ 0 := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  exact (matrix_pencil_det_eq_zero_iff_of_irreducible A B hp θ hθ
    (by rw [Fintype.card_fin, hp_deg]; omega)).not

theorem nonvacuous_pc6_binary_pencil_48_deg64 :
    ∃ (L : Type) (_ : Field L) (_ : Fintype L) (_ : Algebra (ZMod 2) L)
      (p : (ZMod 2)[X]) (θ : L),
      Fintype.card L = 2 ^ 64 ∧
      Irreducible p ∧ p.natDegree = 64 ∧ Polynomial.aeval θ p = 0 ∧
      ∀ T : Matrix (Fin 48) (Fin 48) (ZMod 2),
        (θ • (1 : Matrix (Fin 48) (Fin 48) L) + T.map (algebraMap (ZMod 2) L)).det ≠ 0 := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let _ : Fintype (GaloisField 2 64) := Fintype.ofFinite (GaloisField 2 64)
  obtain ⟨θ, hθ_prim⟩ := Field.exists_primitive_element (ZMod 2) (GaloisField 2 64)
  let p : (ZMod 2)[X] := minpoly (ZMod 2) θ
  have hint : IsIntegral (ZMod 2) θ := Algebra.IsIntegral.isIntegral θ
  have hp_irr : Irreducible p := minpoly.irreducible hint
  have hp_deg : p.natDegree = 64 := by
    have hadj := IntermediateField.adjoin.finrank hint
    rw [hθ_prim, IntermediateField.finrank_top', GaloisField.finrank 2 (by norm_num)] at hadj
    exact hadj.symm
  have hp_eval : Polynomial.aeval θ p = 0 := minpoly.aeval (ZMod 2) θ
  have hcard : Fintype.card (GaloisField 2 64) = 2 ^ 64 :=
    Fintype.card_eq_nat_card.trans (GaloisField.card 2 64 (by norm_num))
  refine ⟨GaloisField 2 64, inferInstance, inferInstance, inferInstance,
    p, θ, hcard, hp_irr, hp_deg, hp_eval, ?_⟩
  intro T
  exact krylov_reduced_pencil_det_ne_zero T hp_irr θ hp_eval (by omega)


end ZModCommRingAlignment

end ServalV2Bounds
