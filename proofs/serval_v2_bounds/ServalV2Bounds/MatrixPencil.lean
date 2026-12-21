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

Formal proofs of all eleven theorems in Section 2 of `Challenge.lean`:
- `matrix_pencil_det_eq_zero_iff`
- `matrix_pencil_det_eq_zero_iff_of_irreducible`
- `rectangular_matrix_pencil_full_col_rank_iff`
- `krylov_reduced_pencil_det_ne_zero`
- `pc6_binary_pencil_48_deg64_nonsingular_iff`
- `nonvacuous_pc6_binary_pencil_48_deg64`
- `pc_two_stage_unique_recovery_iff`
- `pc_singular_b_krylov_schedule_rank_and_recovery`
- `pc6_k1024_latin67_repair_pencil_rank_and_recovery`
- `pc5_k4096_latin87_repair_pencil_rank_and_recovery`
- `pc5_k16384_triple80_repair_pencil_rank_and_recovery`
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

/-! ### Public Exposed `PC6`/`PC5` Fountain Definitions (Identical to `Challenge.lean`) -/

/-- Sparse binary inner-product evaluation emitting a `PC6`/`PC5` systematic or
repair packet symbol `∑ c, row_c · D_c` over an extension `L` of `GF(2)`. -/
@[expose] def pcPacketEval
    {L : Type*} [CommRing L] [Algebra (ZMod 2) L]
    {n : ℕ} (row : Fin n → ZMod 2) (D : Fin n → L) : L :=
  ∑ c : Fin n, algebraMap (ZMod 2) L (row c) * D c

/-- Hamming support weight (number of nonzero entries) of a binary row `Fin n → ZMod 2`. -/
@[expose] def pcRowSupportCard {n : ℕ} (row : Fin n → ZMod 2) : ℕ :=
  (Finset.univ.filter fun c : Fin n => row c ≠ 0).card

/-- Validity predicate for an `n = K + s + h` intermediate codeword `D` of a
`(K, s, h)` binary-pencil precode fountain block code (`PC6`/`PC5`) representing
source block `src : Fin K → L`:
1. all `s` sparse binary precode parity checks `H_pre · D = 0` hold;
2. all `h` heavy binary-pencil parity checks `(A + θ B) · D = 0` hold at `θ ∈ L`;
3. the first `K` packet rows `0 .. K - 1` evaluate to `src 0 .. src (K - 1)`. -/
@[expose] def IsPcValidIntermediate
    {L : Type*} [CommRing L] [Algebra (ZMod 2) L]
    {K s h : ℕ}
    (H_pre : Matrix (Fin s) (Fin (K + s + h)) (ZMod 2))
    (A B : Matrix (Fin h) (Fin (K + s + h)) (ZMod 2))
    (pktRow : ℕ → Fin (K + s + h) → ZMod 2)
    (θ : L) (src : Fin K → L) (D : Fin (K + s + h) → L) : Prop :=
  (H_pre.map (algebraMap (ZMod 2) L)).mulVec D = 0 ∧
  (A.map (algebraMap (ZMod 2) L) + θ • B.map (algebraMap (ZMod 2) L)).mulVec D = 0 ∧
  ∀ i : Fin K, pcPacketEval (pktRow i.1) D = src i

/-- Binary sparse-stage kernel membership (`Stage 1` of `PC6`/`PC5` decoding):
`w ∈ GF(2)^n` satisfies all `s` binary precode checks `H_pre · w = 0` and all
`M_rx` received binary packet equations `(pktRow (pktId j)) · w = 0`. -/
@[expose] def IsPcSparseKernelVec
    {n s M_rx : ℕ}
    (H_pre : Matrix (Fin s) (Fin n) (ZMod 2))
    (pktRow : ℕ → Fin n → ZMod 2)
    (pktId : Fin M_rx → ℕ)
    (w : Fin n → ZMod 2) : Prop :=
  H_pre.mulVec w = 0 ∧
  ∀ j : Fin M_rx, (∑ c : Fin n, pktRow (pktId j) c * w c) = 0

/-- `G_free ∈ GF(2)^{n × f}` is a binary basis matrix for the Stage-1 sparse
right nullspace (as produced by inactivation peeling + M4RI RREF leaving `f`
free columns): its columns lie in `IsPcSparseKernelVec`, span `IsPcSparseKernelVec`
over `GF(2)`, and are `GF(2)`-linearly independent. -/
@[expose] def IsPcBinaryNullspaceBasis
    {n s M_rx f : ℕ}
    (H_pre : Matrix (Fin s) (Fin n) (ZMod 2))
    (pktRow : ℕ → Fin n → ZMod 2)
    (pktId : Fin M_rx → ℕ)
    (G_free : Matrix (Fin n) (Fin f) (ZMod 2)) : Prop :=
  (∀ u : Fin f → ZMod 2, IsPcSparseKernelVec H_pre pktRow pktId (G_free.mulVec u)) ∧
  (∀ w : Fin n → ZMod 2, IsPcSparseKernelVec H_pre pktRow pktId w →
    ∃ u : Fin f → ZMod 2, G_free.mulVec u = w) ∧
  (∀ u : Fin f → ZMod 2, G_free.mulVec u = 0 → u = 0)

/-- Sufficient `GF(2)` block-upper-triangular recursive singular-`B'` + Krylov-core
reduction certificate (matching the output shape of the historical `PC6`/`PC5` block-pencil
`compile_pencil_schedule` design model): `L_sel ∈ GF(2)^{f × h}` and invertible `R_col ∈ GL_f(GF(2))` reduce
`(A', B')` to `(A_red, B_red) = (L_sel A' R_col, L_sel B' R_col)` with
`num_rec ≤ f` degree-0 `A`-pivots in the active `B`-kernel above an invertible
`(f - num_rec) × (f - num_rec)` `B_core` block (allowing arbitrary
upper-triangular `GF(2)` entries above the `num_rec` pivots). -/
@[expose] def IsPcSingularBKrylovSchedule
    {h f : ℕ} (A' B' : Matrix (Fin h) (Fin f) (ZMod 2))
    (num_rec : ℕ)
    (L_sel : Matrix (Fin f) (Fin h) (ZMod 2))
    (R_col : Matrix (Fin f) (Fin f) (ZMod 2)) : Prop :=
  let A_red := L_sel * A' * R_col
  let B_red := L_sel * B' * R_col
  num_rec ≤ f ∧
  R_col.det ≠ 0 ∧
  (∀ k : Fin f, k.1 < num_rec →
    A_red k k = 1 ∧
    (∀ i : Fin f, k.1 < i.1 → A_red i k = 0) ∧
    (∀ i : Fin f, k.1 ≤ i.1 → B_red i k = 0)) ∧
  (B_red.submatrix (Subtype.val : {i : Fin f // num_rec ≤ i.1} → Fin f) Subtype.val).det ≠ 0

/-- 3-bucket 2D Latin heavy-tag matrix (`PC6` at `K = 1024, m = 67` and `PC5` at
`K = 4096, m = 87`, `tag_dim = 2`): column `c` with 2D Latin coordinates
`(r₀ c, r₁ c) ∈ Fin m × Fin m` (coordinate injectivity enforced separately by
callers) and third coordinate `r₂ c = (r₀ c + r₁ c) mod m` receives the 3-bucket
XOR `R₀ (r₀ c) + R₁ (r₁ c) + R₂ (r₂ c)`. -/
@[expose] def pcLatinHeavyMatrix
    {h n m : ℕ} [NeZero m]
    (R₀ R₁ R₂ : Matrix (Fin h) (Fin m) (ZMod 2))
    (r₀ r₁ : Fin n → Fin m) : Matrix (Fin h) (Fin n) (ZMod 2) :=
  Matrix.of fun r c =>
    R₀ r (r₀ c) + R₁ r (r₁ c) +
      R₂ r ⟨((r₀ c).1 + (r₁ c).1) % m, Nat.mod_lt _ (NeZero.pos m)⟩

/-- 3-bucket 3D Triple heavy-tag matrix (`PC5` at `K = 16384, m = 80`,
`tag_dim = 3`): column `c` with 3D coordinates `(r₀ c, r₁ c, r₂ c) ∈ Fin m × Fin m × Fin m`
(coordinate injectivity enforced separately by callers) receives the 3-bucket XOR
`R₀ (r₀ c) + R₁ (r₁ c) + R₂ (r₂ c)`. -/
@[expose] def pcTripleHeavyMatrix
    {h n m : ℕ}
    (R₀ R₁ R₂ : Matrix (Fin h) (Fin m) (ZMod 2))
    (r₀ r₁ r₂ : Fin n → Fin m) : Matrix (Fin h) (Fin n) (ZMod 2) :=
  Matrix.of fun r c =>
    R₀ r (r₀ c) + R₁ r (r₁ c) + R₂ r (r₂ c)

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

/-! ### Two-Stage `PC6`/`PC5` Scalar-Extension Nullspace Lifting & Recovery Equivalence -/

private lemma minpoly_natDegree_eq_of_irreducible_zmod2
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {p : (ZMod 2)[X]} (hp : Irreducible p) (θ : L) (hθ : Polynomial.aeval θ p = 0) :
    haveI : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
    (minpoly (ZMod 2) θ).natDegree = p.natDegree := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have hp_ne : p ≠ 0 := hp.ne_zero
  have hint : IsIntegral (ZMod 2) θ := by
    refine ⟨Polynomial.C (p.leadingCoeff⁻¹) * p, ?_, ?_⟩
    · rw [Polynomial.Monic, Polynomial.leadingCoeff_mul, Polynomial.leadingCoeff_C,
        inv_mul_cancel₀ (Polynomial.leadingCoeff_ne_zero.mpr hp_ne)]
    · rw [← Polynomial.aeval_def, map_mul, hθ, mul_zero]
  have hdvd : minpoly (ZMod 2) θ ∣ p := minpoly.dvd (ZMod 2) θ hθ
  have hirr_m : Irreducible (minpoly (ZMod 2) θ) := minpoly.irreducible hint
  rcases hdvd with ⟨q, hq⟩
  have hunit_q : IsUnit q := by
    rcases hp.isUnit_or_isUnit hq with hu | hu
    · exact (hirr_m.1 hu).elim
    · exact hu
  rw [hq, Polynomial.natDegree_mul hirr_m.ne_zero hunit_q.ne_zero,
    Polynomial.natDegree_eq_zero_of_isUnit hunit_q, add_zero]

private lemma map_zmod2_mulVec_injective
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {n f : ℕ} (G : Matrix (Fin n) (Fin f) (ZMod 2))
    (hinj : ∀ u : Fin f → ZMod 2, G.mulVec u = 0 → u = 0) :
    ∀ v : Fin f → L, (G.map (algebraMap (ZMod 2) L)).mulVec v = 0 → v = 0 := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  obtain ⟨g, hg⟩ := (mulVec_injective_iff_exists_minor_ne_zero G).mp hinj
  apply (mulVec_injective_iff_exists_minor_ne_zero (G.map (algebraMap (ZMod 2) L))).mpr
  refine ⟨g, ?_⟩
  have hsub :
      (G.map (algebraMap (ZMod 2) L)).submatrix g id =
        (G.submatrix g id).map (algebraMap (ZMod 2) L) := by
    ext i j; rfl
  rw [hsub, ← RingHom.mapMatrix_apply, ← RingHom.map_det]
  simpa using (RingHom.injective (algebraMap (ZMod 2) L)).ne hg

private lemma pc_sparse_kernel_iff_exists_free_vec
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {n s M_rx f : ℕ}
    (H_pre : Matrix (Fin s) (Fin n) (ZMod 2))
    (pktRow : ℕ → Fin n → ZMod 2)
    (pktId : Fin M_rx → ℕ)
    (G_free : Matrix (Fin n) (Fin f) (ZMod 2))
    (hbasis : IsPcBinaryNullspaceBasis H_pre pktRow pktId G_free)
    (D : Fin n → L) :
    ((H_pre.map (algebraMap (ZMod 2) L)).mulVec D = 0 ∧
      ∀ j : Fin M_rx, pcPacketEval (pktRow (pktId j)) D = 0) ↔
      ∃ v : Fin f → L, (G_free.map (algebraMap (ZMod 2) L)).mulVec v = D := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let φ := algebraMap (ZMod 2) L
  constructor
  · rintro ⟨hH, hpkt⟩
    let W : Submodule (ZMod 2) L := Submodule.span (ZMod 2) (Set.range D)
    obtain ⟨s_set, hs_sub, hs_span, hs_lin⟩ :=
      exists_linearIndependent (ZMod 2) (Set.range D)
    let _ : Fintype s_set := ((Set.finite_range D).subset hs_sub).fintype
    let eW : s_set → W := fun x => ⟨x.1, Submodule.subset_span (hs_sub x.2)⟩
    have hlinW : LinearIndependent (ZMod 2) eW := by
      have hcomp : ((↑) : W → L) ∘ eW = ((↑) : s_set → L) := rfl
      exact LinearIndependent.of_comp W.subtype (by simpa [hcomp] using hs_lin)
    have hspanW : ⊤ ≤ Submodule.span (ZMod 2) (Set.range eW) := by
      intro y _
      have hy : (y : L) ∈ Submodule.span (ZMod 2) s_set := by
        rw [hs_span]; exact y.2
      have hmap :
          Submodule.map W.subtype (Submodule.span (ZMod 2) (Set.range eW)) =
            Submodule.span (ZMod 2) s_set := by
        rw [Submodule.map_span]
        congr 1
        ext z
        simp only [Set.mem_image, Set.mem_range, Submodule.coe_subtype]
        constructor
        · rintro ⟨_, ⟨x, rfl⟩, rfl⟩; exact x.2
        · intro hz; exact ⟨eW ⟨z, hz⟩, ⟨⟨z, hz⟩, rfl⟩, rfl⟩
      rw [← hmap] at hy
      rcases hy with ⟨y', hy', hy_eq⟩
      have hyeq : y' = y := Subtype.ext hy_eq
      exact hyeq ▸ hy'
    let b : Module.Basis s_set (ZMod 2) W := Module.Basis.mk hlinW hspanW
    let Dc : Fin n → W := fun c => ⟨D c, Submodule.subset_span ⟨c, rfl⟩⟩
    have hw_ker : ∀ α : s_set,
        IsPcSparseKernelVec H_pre pktRow pktId (fun c => b.repr (Dc c) α) := by
      intro α
      constructor
      · ext r
        have hsumW : ∑ c : Fin n, H_pre r c • Dc c = 0 := by
          apply Subtype.ext
          have hr := congrFun hH r
          simpa [Matrix.mulVec, dotProduct, Algebra.smul_def, φ] using hr
        have hrepr := congrArg (fun x : W => b.repr x α) hsumW
        simpa [Matrix.mulVec, dotProduct, map_sum, map_smul, smul_eq_mul] using hrepr
      · intro j
        have hsumW : ∑ c : Fin n, pktRow (pktId j) c • Dc c = 0 := by
          apply Subtype.ext
          have hj := hpkt j
          simpa [pcPacketEval, Algebra.smul_def, φ] using hj
        have hrepr := congrArg (fun x : W => b.repr x α) hsumW
        simpa [map_sum, map_smul, smul_eq_mul] using hrepr
    choose u hu using fun α : s_set => hbasis.2.1 _ (hw_ker α)
    refine ⟨fun k => ∑ α : s_set, φ (u α k) * (α : L), ?_⟩
    ext c
    have hD_repr : D c = ∑ α : s_set, φ (b.repr (Dc c) α) * (α : L) := by
      have hsum := congrArg (Subtype.val : W → L) (b.sum_repr (Dc c))
      simpa [b, eW, Algebra.smul_def, φ] using hsum.symm
    rw [hD_repr]
    calc
      ((G_free.map φ).mulVec (fun k => ∑ α : s_set, φ (u α k) * (α : L))) c
          = ∑ k : Fin f, φ (G_free c k) * ∑ α : s_set, φ (u α k) * (α : L) := by
            simp [Matrix.mulVec, dotProduct]
      _ = ∑ k : Fin f, ∑ α : s_set, (φ (G_free c k) * φ (u α k)) * (α : L) := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun α _ => by ring
      _ = ∑ α : s_set, (∑ k : Fin f, φ (G_free c k * u α k)) * (α : L) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun α _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun k _ => by rw [map_mul]
      _ = ∑ α : s_set, φ (b.repr (Dc c) α) * (α : L) := by
            refine Finset.sum_congr rfl fun α _ => ?_
            rw [← map_sum]
            have huc := congrFun (hu α) c
            simpa [Matrix.mulVec, dotProduct] using congrArg (fun z => φ z * (α : L)) huc
  · rintro ⟨v, rfl⟩
    have hHG : H_pre * G_free = 0 := by
      ext r k
      have hk := congrFun (hbasis.1 (Pi.single k 1)).1 r
      simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, Pi.single_apply] using hk
    constructor
    · have hHG_map : (H_pre.map φ) * (G_free.map φ) = (H_pre * G_free).map φ := by
        ext r k; simp [Matrix.mul_apply]
      rw [Matrix.mulVec_mulVec, hHG_map, hHG]
      ext r
      simp [Matrix.mulVec, dotProduct]
    · intro j
      have hrow0 : ∀ k : Fin f, ∑ c : Fin n, pktRow (pktId j) c * G_free c k = 0 := by
        intro k
        have hk := (hbasis.1 (Pi.single k 1)).2 j
        simpa [Matrix.mulVec, dotProduct, Pi.single_apply] using hk
      calc
        pcPacketEval (pktRow (pktId j)) ((G_free.map φ).mulVec v)
            = ∑ c : Fin n, φ (pktRow (pktId j) c) * ∑ k : Fin f, φ (G_free c k) * v k := by
              simp [pcPacketEval, Matrix.mulVec, dotProduct, φ]
        _ = ∑ c : Fin n, ∑ k : Fin f, φ (pktRow (pktId j) c * G_free c k) * v k := by
              refine Finset.sum_congr rfl fun c _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun k _ => by rw [map_mul, mul_assoc]
        _ = ∑ k : Fin f, φ (∑ c : Fin n, pktRow (pktId j) c * G_free c k) * v k := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [map_sum, Finset.sum_mul]
        _ = 0 := by
              simp [hrow0]

theorem pc_two_stage_unique_recovery_iff
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {K s M_rx f : ℕ} (hf : f ≤ 48)
    (H_pre : Matrix (Fin s) (Fin (K + s + 48)) (ZMod 2))
    (A B : Matrix (Fin 48) (Fin (K + s + 48)) (ZMod 2))
    (pktRow : ℕ → Fin (K + s + 48) → ZMod 2)
    (pktId : Fin M_rx → ℕ)
    (G_free : Matrix (Fin (K + s + 48)) (Fin f) (ZMod 2))
    (hbasis : IsPcBinaryNullspaceBasis H_pre pktRow pktId G_free)
    {p : (ZMod 2)[X]} (hp : Irreducible p) (hp_deg : p.natDegree = 64)
    (θ : L) (hθ : Polynomial.aeval θ p = 0) :
    ((∀ D : Fin (K + s + 48) → L,
        (H_pre.map (algebraMap (ZMod 2) L)).mulVec D = 0 →
        (∀ j : Fin M_rx, pcPacketEval (pktRow (pktId j)) D = 0) →
        (A.map (algebraMap (ZMod 2) L) + θ • B.map (algebraMap (ZMod 2) L)).mulVec D = 0 →
        D = 0) ↔
      ∃ g : Fin f → Fin 48,
        ((((A * G_free).map Polynomial.C +
          (Polynomial.X : (ZMod 2)[X]) • (B * G_free).map Polynomial.C).submatrix g id).det) ≠ 0) ∧
    ((∃ g : Fin f → Fin 48,
        ((((A * G_free).map Polynomial.C +
          (Polynomial.X : (ZMod 2)[X]) • (B * G_free).map Polynomial.C).submatrix g id).det) ≠ 0) →
      ∀ (src₁ src₂ : Fin K → L) (D₁ D₂ : Fin (K + s + 48) → L),
        IsPcValidIntermediate H_pre A B pktRow θ src₁ D₁ →
        IsPcValidIntermediate H_pre A B pktRow θ src₂ D₂ →
        (∀ j : Fin M_rx,
          pcPacketEval (pktRow (pktId j)) D₁ = pcPacketEval (pktRow (pktId j)) D₂) →
        D₁ = D₂ ∧ src₁ = src₂) := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let φ := algebraMap (ZMod 2) L
  have hmin_deg : f < (minpoly (ZMod 2) θ).natDegree := by
    rw [minpoly_natDegree_eq_of_irreducible_zmod2 hp θ hθ, hp_deg]; omega
  have hG_inj : ∀ v : Fin f → L, (G_free.map φ).mulVec v = 0 → v = 0 :=
    map_zmod2_mulVec_injective G_free hbasis.2.2
  have hpencil_mul : ∀ v : Fin f → L,
      (A.map φ + θ • B.map φ).mulVec ((G_free.map φ).mulVec v) =
        ((A * G_free).map φ + θ • (B * G_free).map φ).mulVec v := by
    intro v
    have hAG : (A.map φ) * (G_free.map φ) = (A * G_free).map φ := by
      ext r k; simp [Matrix.mul_apply]
    have hBG : (B.map φ) * (G_free.map φ) = (B * G_free).map φ := by
      ext r k; simp [Matrix.mul_apply]
    rw [Matrix.mulVec_mulVec, Matrix.add_mul, Matrix.smul_mul, hAG, hBG]
  have hiff :
      (∀ D : Fin (K + s + 48) → L,
        (H_pre.map φ).mulVec D = 0 →
        (∀ j : Fin M_rx, pcPacketEval (pktRow (pktId j)) D = 0) →
        (A.map φ + θ • B.map φ).mulVec D = 0 → D = 0) ↔
      ∃ g : Fin f → Fin 48,
        ((((A * G_free).map Polynomial.C +
          (Polynomial.X : (ZMod 2)[X]) • (B * G_free).map Polynomial.C).submatrix g id).det) ≠ 0 := by
    rw [← rectangular_matrix_pencil_full_col_rank_iff (A * G_free) (B * G_free) θ hmin_deg]
    constructor
    · intro huniq v hv
      have hker := (pc_sparse_kernel_iff_exists_free_vec H_pre pktRow pktId G_free hbasis
        ((G_free.map φ).mulVec v)).mpr ⟨v, rfl⟩
      have hD0 := huniq ((G_free.map φ).mulVec v) hker.1 hker.2 (by rw [hpencil_mul]; exact hv)
      exact hG_inj v hD0
    · intro hinj D hH hpkt hAB
      obtain ⟨v, rfl⟩ := (pc_sparse_kernel_iff_exists_free_vec H_pre pktRow pktId G_free hbasis D).mp
        ⟨hH, hpkt⟩
      rw [hpencil_mul] at hAB
      rw [hinj v hAB, Matrix.mulVec_zero]
  refine ⟨hiff, ?_⟩
  intro hminor src₁ src₂ D₁ D₂ hv₁ hv₂ hrx
  have hhom := hiff.mpr hminor (D₁ - D₂)
  have hH_sub : (H_pre.map φ).mulVec (D₁ - D₂) = 0 := by
    rw [Matrix.mulVec_sub, hv₁.1, hv₂.1, sub_self]
  have hpkt_sub : ∀ j : Fin M_rx, pcPacketEval (pktRow (pktId j)) (D₁ - D₂) = 0 := by
    intro j
    have hdiff :
        pcPacketEval (pktRow (pktId j)) (D₁ - D₂) =
          pcPacketEval (pktRow (pktId j)) D₁ - pcPacketEval (pktRow (pktId j)) D₂ := by
      simp [pcPacketEval, mul_sub, Finset.sum_sub_distrib]
    rw [hdiff, hrx j, sub_self]
  have hAB_sub : (A.map φ + θ • B.map φ).mulVec (D₁ - D₂) = 0 := by
    rw [Matrix.mulVec_sub, hv₁.2.1, hv₂.2.1, sub_self]
  have hDeq : D₁ = D₂ := sub_eq_zero.mp (hhom hH_sub hpkt_sub hAB_sub)
  refine ⟨hDeq, ?_⟩
  ext i
  rw [← hv₁.2.2 i, ← hv₂.2.2 i, hDeq]

/-! ### Recursive Singular-`B'` + Krylov-Core Schedule Rank & Recovery -/

private lemma zmod2_poly_units_smul (u : ℤˣ) (q : (ZMod 2)[X]) :
    u • q = q := by
  rw [Units.smul_def]
  rcases Int.units_eq_one_or u with rfl | rfl
  · simp
  · simp only [Units.val_neg, Units.val_one, neg_smul, one_smul]
    ext d
    rw [Polynomial.coeff_neg]
    have h2 : (q.coeff d) + (q.coeff d) = 0 := by
      have : (2 : ZMod 2) = 0 := rfl
      calc q.coeff d + q.coeff d = (2 : ZMod 2) * q.coeff d := by ring
        _ = 0 := by rw [this, zero_mul]
    exact neg_eq_iff_add_eq_zero.mpr h2

private lemma det_pencil_ne_zero_of_singular_b_krylov_schedule
    {h f : ℕ} (A' B' : Matrix (Fin h) (Fin f) (ZMod 2))
    (num_rec : ℕ)
    (L_sel : Matrix (Fin f) (Fin h) (ZMod 2))
    (R_col : Matrix (Fin f) (Fin f) (ZMod 2))
    (hsched : IsPcSingularBKrylovSchedule A' B' num_rec L_sel R_col) :
    ((L_sel * A' * R_col).map Polynomial.C +
      (Polynomial.X : (ZMod 2)[X]) • (L_sel * B' * R_col).map Polynomial.C).det ≠ 0 := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  set A_red := L_sel * A' * R_col
  set B_red := L_sel * B' * R_col
  set M : Matrix (Fin f) (Fin f) (ZMod 2)[X] :=
    A_red.map Polynomial.C + (Polynomial.X : (ZMod 2)[X]) • B_red.map Polynomial.C
  rcases hsched with ⟨_, _, hrec, hcore_det⟩
  let Core := {i : Fin f // num_rec ≤ i.1}
  set A_core : Matrix Core Core (ZMod 2) := A_red.submatrix Subtype.val Subtype.val
  set B_core : Matrix Core Core (ZMod 2) := B_red.submatrix Subtype.val Subtype.val
  have hM_core_det : (M.submatrix (Subtype.val : Core → Fin f) Subtype.val).det ≠ 0 := by
    have hunitB : IsUnit B_core.det := isUnit_iff_ne_zero.mpr hcore_det
    let T : Matrix Core Core (ZMod 2) := B_core⁻¹ * A_core
    have hmul :
        (B_core⁻¹.map Polynomial.C) * (M.submatrix (Subtype.val : Core → Fin f) Subtype.val) =
          Matrix.charmatrix (-T) := by
      have hsubM :
          M.submatrix (Subtype.val : Core → Fin f) Subtype.val =
            A_core.map Polynomial.C + (Polynomial.X : (ZMod 2)[X]) • B_core.map Polynomial.C :=
        Matrix.ext fun i j => by simp [M, A_core, B_core]
      rw [hsubM, Matrix.mul_add, Matrix.mul_smul]
      have hBA : B_core⁻¹.map Polynomial.C * A_core.map Polynomial.C = T.map Polynomial.C :=
        Matrix.ext fun i j => by simp [T, Matrix.mul_apply]
      have hBB : B_core⁻¹.map Polynomial.C * B_core.map Polynomial.C =
          (1 : Matrix Core Core (ZMod 2)).map Polynomial.C := by
        have hmulB : B_core⁻¹.map Polynomial.C * B_core.map Polynomial.C =
            (B_core⁻¹ * B_core).map Polynomial.C :=
          Matrix.ext fun i j => by simp [Matrix.mul_apply]
        rw [hmulB, Matrix.nonsing_inv_mul _ hunitB]
      have hneg_poly : ∀ z : ZMod 2, -Polynomial.C z = Polynomial.C z := fun z => by
        rw [← Polynomial.C_neg]
        congr 1
        fin_cases z <;> rfl
      rw [hBA, hBB]
      exact Matrix.ext fun i j => by
        by_cases hij : i = j
        · subst hij
          simp [Matrix.charmatrix, sub_eq_add_neg, hneg_poly, add_comm]
        · simp [Matrix.charmatrix, hij, hneg_poly]
    intro hzero
    have hdet0 : ((B_core⁻¹.map Polynomial.C) *
        (M.submatrix (Subtype.val : Core → Fin f) Subtype.val)).det = 0 := by
      rw [Matrix.det_mul, hzero, mul_zero]
    rw [hmul] at hdet0
    exact (Matrix.charpoly_monic (-T)).ne_zero hdet0
  have hfix_of_prod_ne_zero :
      ∀ σ : Equiv.Perm (Fin f), (∏ k : Fin f, M (σ k) k) ≠ 0 →
        ∀ k : Fin f, k.1 < num_rec → σ k = k := by
    intro σ hprod k hk
    induction hstrong : k.1 using Nat.strong_induction_on generalizing k with
    | h n ih =>
      subst hstrong
      have hle : k.1 ≤ (σ k).1 := by
        by_contra hlt
        rw [not_le] at hlt
        have hprev : σ (σ k) = σ k := ih (σ k).1 hlt (σ k) (lt_trans hlt hk) rfl
        have heq : σ k = k := σ.injective hprev
        omega
      have hnot_gt : ¬ (k.1 < (σ k).1) := by
        intro hgt
        rcases hrec k hk with ⟨_, hA0, hB0⟩
        have hA0k : A_red (σ k) k = 0 := hA0 (σ k) hgt
        have hB0k : B_red (σ k) k = 0 := hB0 (σ k) (le_of_lt hgt)
        have hMk0 : M (σ k) k = 0 := by
          simp [M, hA0k, hB0k]
        exact hprod (Finset.prod_eq_zero (Finset.mem_univ k) hMk0)
      exact Fin.ext (by omega)
  have hdet_eq : M.det = (M.submatrix (Subtype.val : Core → Fin f) Subtype.val).det := by
    rw [Matrix.det_apply, Matrix.det_apply]
    have hL_z :
        (∑ σ : Equiv.Perm (Fin f), Equiv.Perm.sign σ • ∏ k : Fin f, M (σ k) k) =
          ∑ σ : Equiv.Perm (Fin f), ∏ k : Fin f, M (σ k) k :=
      Finset.sum_congr rfl fun σ _ => zmod2_poly_units_smul (Equiv.Perm.sign σ) _
    have hR_z :
        (∑ τ : Equiv.Perm Core,
          Equiv.Perm.sign τ •
            ∏ i : Core, (M.submatrix (Subtype.val : Core → Fin f) Subtype.val) (τ i) i) =
          ∑ τ : Equiv.Perm Core,
            ∏ i : Core, (M.submatrix (Subtype.val : Core → Fin f) Subtype.val) (τ i) i :=
      Finset.sum_congr rfl fun τ _ => zmod2_poly_units_smul (Equiv.Perm.sign τ) _
    rw [hL_z, hR_z]
    set S_fix := Finset.univ.filter
      (fun σ : Equiv.Perm (Fin f) => ∀ k : Fin f, k.1 < num_rec → σ k = k)
    have hsum_filter :
        (∑ σ : Equiv.Perm (Fin f), ∏ k : Fin f, M (σ k) k) =
          ∑ σ ∈ S_fix, ∏ k : Fin f, M (σ k) k := by
      symm
      refine Finset.sum_subset (Finset.filter_subset _ _) ?_
      intro σ _ hnot
      rw [Finset.mem_filter] at hnot
      by_contra hne
      exact hnot ⟨Finset.mem_univ _, hfix_of_prod_ne_zero σ hne⟩
    rw [hsum_filter]
    symm
    refine Finset.sum_bij (fun (τ : Equiv.Perm Core) _ => Equiv.Perm.ofSubtype τ) ?_ ?_ ?_ ?_
    · intro τ _
      rw [Finset.mem_filter]
      refine ⟨Finset.mem_univ _, fun k hk => ?_⟩
      exact Equiv.Perm.ofSubtype_apply_of_not_mem τ (by simpa [Core] using hk)
    · intro τ₁ _ τ₂ _ hEq
      exact Equiv.Perm.ofSubtype_injective hEq
    · intro σ hσ
      rw [Finset.mem_filter] at hσ
      let τ : Equiv.Perm Core := σ.subtypePerm fun i => by
        constructor <;> intro hi
        · by_contra hlt
          rw [not_le] at hlt
          have : σ i = i := hσ.2 i hlt
          omega
        · by_contra hlt
          rw [not_le] at hlt
          have heq : σ (σ i) = σ i := hσ.2 (σ i) hlt
          have : σ i = i := σ.injective heq
          omega
      refine ⟨τ, Finset.mem_univ _, ?_⟩
      apply Equiv.ext
      intro k
      by_cases hk : num_rec ≤ k.1
      · have hm : k ∈ {i : Fin f | num_rec ≤ i.1} := hk
        simpa [τ] using Equiv.Perm.ofSubtype_apply_of_mem τ hm
      · have hnm : k ∉ {i : Fin f | num_rec ≤ i.1} := hk
        rw [Equiv.Perm.ofSubtype_apply_of_not_mem τ hnm, hσ.2 k (by omega)]
    · intro τ _
      have hsplit :
          (∏ k : Fin f, M (Equiv.Perm.ofSubtype τ k) k) =
            (∏ k ∈ Finset.univ.filter (fun k : Fin f => num_rec ≤ k.1),
              M (Equiv.Perm.ofSubtype τ k) k) *
            (∏ k ∈ Finset.univ.filter (fun k : Fin f => ¬ (num_rec ≤ k.1)),
              M (Equiv.Perm.ofSubtype τ k) k) :=
        (Finset.prod_filter_mul_prod_filter_not Finset.univ (fun k : Fin f => num_rec ≤ k.1) _).symm
      rw [hsplit]
      have hrec_one :
          (∏ k ∈ Finset.univ.filter (fun k : Fin f => ¬ (num_rec ≤ k.1)),
            M (Equiv.Perm.ofSubtype τ k) k) = 1 := by
        refine Finset.prod_eq_one fun k hk => ?_
        rw [Finset.mem_filter] at hk
        have hlt : k.1 < num_rec := by omega
        have hfixk : Equiv.Perm.ofSubtype τ k = k :=
          Equiv.Perm.ofSubtype_apply_of_not_mem τ hk.2
        rcases hrec k hlt with ⟨hA1, _, hB0⟩
        have hA1k : A_red k k = 1 := hA1
        have hB0k : B_red k k = 0 := hB0 k (le_refl _)
        simp [M, hfixk, hA1k, hB0k]
      rw [hrec_one, mul_one]
      refine Finset.prod_bij (fun (i : Core) _ => i.1) ?_ ?_ ?_ ?_
      · intro i _; rw [Finset.mem_filter]; exact ⟨Finset.mem_univ _, i.2⟩
      · intro i₁ _ i₂ _ h; exact Subtype.ext h
      · intro k hk
        rw [Finset.mem_filter] at hk
        exact ⟨⟨k, hk.2⟩, Finset.mem_univ _, rfl⟩
      · intro i _
        have hmem : Equiv.Perm.ofSubtype τ i.1 = (τ i).1 :=
          Equiv.Perm.ofSubtype_apply_of_mem τ i.2
        simp [hmem]
  rw [hdet_eq]
  exact hM_core_det

theorem pc_singular_b_krylov_schedule_rank_and_recovery
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {K s M_rx f : ℕ} (hf : f ≤ 48)
    (H_pre : Matrix (Fin s) (Fin (K + s + 48)) (ZMod 2))
    (A B : Matrix (Fin 48) (Fin (K + s + 48)) (ZMod 2))
    (pktRow : ℕ → Fin (K + s + 48) → ZMod 2)
    (pktId : Fin M_rx → ℕ)
    (G_free : Matrix (Fin (K + s + 48)) (Fin f) (ZMod 2))
    (hbasis : IsPcBinaryNullspaceBasis H_pre pktRow pktId G_free)
    (num_rec : ℕ)
    (L_sel : Matrix (Fin f) (Fin 48) (ZMod 2))
    (R_col : Matrix (Fin f) (Fin f) (ZMod 2))
    (hsched : IsPcSingularBKrylovSchedule (A * G_free) (B * G_free) num_rec L_sel R_col)
    {p : (ZMod 2)[X]} (hp : Irreducible p) (hp_deg : p.natDegree = 64)
    (θ : L) (hθ : Polynomial.aeval θ p = 0) :
    (∃ g : Fin f → Fin 48,
      ((((A * G_free).map Polynomial.C +
        (Polynomial.X : (ZMod 2)[X]) • (B * G_free).map Polynomial.C).submatrix g id).det) ≠ 0) ∧
    (∀ (src₁ src₂ : Fin K → L) (D₁ D₂ : Fin (K + s + 48) → L),
      IsPcValidIntermediate H_pre A B pktRow θ src₁ D₁ →
      IsPcValidIntermediate H_pre A B pktRow θ src₂ D₂ →
      (∀ j : Fin M_rx,
        pcPacketEval (pktRow (pktId j)) D₁ = pcPacketEval (pktRow (pktId j)) D₂) →
      D₁ = D₂ ∧ src₁ = src₂) := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let φ := algebraMap (ZMod 2) L
  set A' := A * G_free
  set B' := B * G_free
  set A_red := L_sel * A' * R_col
  set B_red := L_sel * B' * R_col
  have hpoly_det :
      (A_red.map Polynomial.C + (Polynomial.X : (ZMod 2)[X]) • B_red.map Polynomial.C).det ≠ 0 :=
    det_pencil_ne_zero_of_singular_b_krylov_schedule A' B' num_rec L_sel R_col hsched
  have heval_det : (A_red.map φ + θ • B_red.map φ).det ≠ 0 :=
    (pc6_binary_pencil_48_deg64_nonsingular_iff hf A_red B_red hp hp_deg θ hθ).mpr hpoly_det
  have hR_det : (R_col.map φ).det ≠ 0 := by
    rw [← RingHom.mapMatrix_apply, ← RingHom.map_det]
    simpa using (RingHom.injective φ).ne hsched.2.1
  have hinjL : ∀ v : Fin f → L, (A'.map φ + θ • B'.map φ).mulVec v = 0 → v = 0 := by
    intro v hv
    have hunitR : IsUnit (R_col.map φ).det := isUnit_iff_ne_zero.mpr hR_det
    set w : Fin f → L := (R_col.map φ)⁻¹.mulVec v
    have hRw : (R_col.map φ).mulVec w = v := by
      dsimp [w]
      rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hunitR, Matrix.one_mulVec]
    have hred_eq :
        A_red.map φ + θ • B_red.map φ =
          (L_sel.map φ) * (A'.map φ + θ • B'.map φ) * (R_col.map φ) := by
      have hLA : A_red.map φ = (L_sel.map φ) * (A'.map φ) * (R_col.map φ) := by
        ext i j; simp [A_red, Matrix.mul_apply, Finset.sum_mul, mul_assoc]
      have hLB : B_red.map φ = (L_sel.map φ) * (B'.map φ) * (R_col.map φ) := by
        ext i j; simp [B_red, Matrix.mul_apply, Finset.sum_mul, mul_assoc]
      rw [hLA, hLB, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
    have hred_w : (A_red.map φ + θ • B_red.map φ).mulVec w = 0 := by
      rw [hred_eq, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hRw, hv, Matrix.mulVec_zero]
    have hunitM : IsUnit (A_red.map φ + θ • B_red.map φ).det :=
      isUnit_iff_ne_zero.mpr heval_det
    have hw0 := congrArg ((A_red.map φ + θ • B_red.map φ)⁻¹.mulVec) hred_w
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hunitM,
      Matrix.one_mulVec, Matrix.mulVec_zero] at hw0
    rw [← hRw, hw0, Matrix.mulVec_zero]
  have hmin_deg : f < (minpoly (ZMod 2) θ).natDegree := by
    rw [minpoly_natDegree_eq_of_irreducible_zmod2 hp θ hθ, hp_deg]; omega
  have hminor :
      ∃ g : Fin f → Fin 48,
        (((A'.map Polynomial.C +
          (Polynomial.X : (ZMod 2)[X]) • B'.map Polynomial.C).submatrix g id).det) ≠ 0 :=
    (rectangular_matrix_pencil_full_col_rank_iff A' B' θ hmin_deg).mp hinjL
  exact ⟨hminor,
    (pc_two_stage_unique_recovery_iff hf H_pre A B pktRow pktId G_free hbasis hp hp_deg θ hθ).2
      hminor⟩

/-! ### Explicit Structured `PC6` & `PC5` 3-Bucket Heavy-Tag Repair Pencils & Fountain Codes -/

private lemma zmod2_one_ne_zero : (1 : ZMod 2) ≠ 0 := by decide

private lemma zmod2_add_self (z : ZMod 2) : z + z = 0 := by
  rcases z with ⟨v, hv⟩
  interval_cases v <;> rfl

private lemma zmod2_eq_of_add_eq_zero {a b : ZMod 2} (h : a + b = 0) : a = b := by
  calc
    a = a + (b + b) := by rw [zmod2_add_self, add_zero]
    _ = (a + b) + b := by ring
    _ = b := by rw [h, zero_add]

private lemma pcRowSupportCard_of_finset
    {n : ℕ} (S : Finset (Fin n)) :
    pcRowSupportCard (fun c : Fin n => if c ∈ S then (1 : ZMod 2) else 0) = S.card := by
  dsimp [pcRowSupportCard]
  congr 1
  ext c
  by_cases hc : c ∈ S <;> simp [hc, zmod2_one_ne_zero]

private lemma nodup_of_val_pairwise_lt
    {n : ℕ} {l : List (Fin n)}
    (h : (l.map (fun x : Fin n => x.1)).Pairwise (· < ·)) :
    l.Nodup :=
  List.Nodup.of_map (fun x : Fin n => x.1)
    (List.Pairwise.imp (fun hab => Nat.ne_of_lt hab) h)

private lemma sum_indicator_finset_mul
    {L : Type*} [CommRing L] [Algebra (ZMod 2) L]
    {n : ℕ} (S : Finset (Fin n)) (D : Fin n → L) :
    pcPacketEval (fun c : Fin n => if c ∈ S then (1 : ZMod 2) else 0) D =
      ∑ c ∈ S, D c := by
  dsimp [pcPacketEval]
  calc
    (∑ c : Fin n, algebraMap (ZMod 2) L (if c ∈ S then (1 : ZMod 2) else 0) * D c)
        = ∑ c : Fin n, (if c ∈ S then D c else 0) := by
          refine Finset.sum_congr rfl fun c _ => ?_
          by_cases hc : c ∈ S <;> simp [hc]
    _ = ∑ c ∈ S, D c := by
          simp [Finset.sum_ite_mem]

private lemma sum_indicator_finset_zmod2
    {n : ℕ} (S : Finset (Fin n)) (w : Fin n → ZMod 2) :
    (∑ c : Fin n, (if c ∈ S then (1 : ZMod 2) else 0) * w c) = ∑ c ∈ S, w c := by
  calc
    (∑ c : Fin n, (if c ∈ S then (1 : ZMod 2) else 0) * w c)
        = ∑ c : Fin n, (if c ∈ S then w c else 0) := by
          refine Finset.sum_congr rfl fun c _ => ?_
          by_cases hc : c ∈ S <;> simp [hc]
    _ = ∑ c ∈ S, w c := by
          simp [Finset.sum_ite_mem]

private lemma charTwo_add_self_zmod2_alg
    {L : Type*} [CommRing L] [Algebra (ZMod 2) L] (x : L) :
    x + x = 0 := by
  have h2 : algebraMap (ZMod 2) L (2 : ZMod 2) = 0 := by
    have : (2 : ZMod 2) = 0 := rfl
    rw [this, map_zero]
  calc
    x + x = (algebraMap (ZMod 2) L 1 + algebraMap (ZMod 2) L 1) * x := by simp [add_mul]
    _ = algebraMap (ZMod 2) L (1 + 1) * x := by rw [← map_add]
    _ = 0 := by
      have : (1 + 1 : ZMod 2) = 2 := rfl
      rw [this, h2, zero_mul]

private lemma charTwo_neg_eq_self_zmod2_alg
    {L : Type*} [CommRing L] [Algebra (ZMod 2) L] (x : L) :
    -x = x :=
  neg_eq_iff_add_eq_zero.mpr (charTwo_add_self_zmod2_alg x)

private def pcExplicitTailFinset {K s : ℕ} (hK : 54 ≤ K) : Finset (Fin (K + s + 48)) :=
  ([⟨K - 6, by omega⟩, ⟨K - 5, by omega⟩, ⟨K - 4, by omega⟩,
    ⟨K - 3, by omega⟩, ⟨K - 2, by omega⟩, ⟨K - 1, by omega⟩] :
      List (Fin (K + s + 48))).toFinset

private lemma pcExplicitTailFinset_nodup {K s : ℕ} (hK : 54 ≤ K) :
    ([⟨K - 6, by omega⟩, ⟨K - 5, by omega⟩, ⟨K - 4, by omega⟩,
      ⟨K - 3, by omega⟩, ⟨K - 2, by omega⟩, ⟨K - 1, by omega⟩] :
        List (Fin (K + s + 48))).Nodup := by
  apply nodup_of_val_pairwise_lt
  simp; omega

private lemma mem_pcExplicitTailFinset_iff {K s : ℕ} (hK : 54 ≤ K) (c : Fin (K + s + 48)) :
    c ∈ pcExplicitTailFinset (s := s) hK ↔ K - 6 ≤ c.1 ∧ c.1 < K := by
  simp only [pcExplicitTailFinset, List.mem_toFinset, List.mem_cons, List.not_mem_nil,
    or_false, Fin.ext_iff]
  omega

private def pcExplicitPreRowList {K s : ℕ} (hsK : s + 49 ≤ K) (p : Fin s) :
    List (Fin (K + s + 48)) :=
  [⟨48 + p.1, by omega⟩, ⟨49 + p.1, by omega⟩, ⟨K + p.1, by omega⟩]

private lemma pcExplicitPreRowList_nodup {K s : ℕ} (hsK : s + 49 ≤ K) (p : Fin s) :
    (pcExplicitPreRowList hsK p).Nodup := by
  have hp := p.2
  apply nodup_of_val_pairwise_lt
  simp [pcExplicitPreRowList]; omega

private def pcExplicitPrecode {K s : ℕ} (hsK : s + 49 ≤ K) :
    Matrix (Fin s) (Fin (K + s + 48)) (ZMod 2) :=
  Matrix.of fun p c => if c ∈ (pcExplicitPreRowList hsK p).toFinset then 1 else 0

private lemma pcExplicitPrecode_row_weight {K s : ℕ} (hsK : s + 49 ≤ K) (p : Fin s) :
    pcRowSupportCard (pcExplicitPrecode hsK p) = 3 := by
  change pcRowSupportCard (fun c => if c ∈ (pcExplicitPreRowList hsK p).toFinset then 1 else 0) = 3
  rw [pcRowSupportCard_of_finset, List.toFinset_card_of_nodup (pcExplicitPreRowList_nodup hsK p)]
  rfl

private lemma pcExplicitPrecode_col_weight {K s : ℕ} (hsK : s + 49 ≤ K)
    (c : Fin (K + s + 48)) :
    pcRowSupportCard (fun p : Fin s => pcExplicitPrecode hsK p c) ≤ 2 := by
  dsimp [pcRowSupportCard, pcExplicitPrecode]
  by_cases hc1 : c.1 < 48
  · suffices (Finset.univ.filter fun p : Fin s =>
        (if c ∈ (pcExplicitPreRowList hsK p).toFinset then (1 : ZMod 2) else 0) ≠ 0) = ∅ by
      rw [this]; simp
    rw [Finset.filter_eq_empty_iff]
    intro p _
    have hnot : c ∉ (pcExplicitPreRowList hsK p).toFinset := by
      simp only [pcExplicitPreRowList, List.mem_toFinset, List.mem_cons,
        List.not_mem_nil, or_false, Fin.ext_iff]
      omega
    simp [hnot]
  · by_cases hc2 : c.1 < K
    · set S_cand : Finset (Fin s) :=
        (if h0 : c.1 - 48 < s then {⟨c.1 - 48, h0⟩} else ∅) ∪
        (if h1 : 49 ≤ c.1 ∧ c.1 - 49 < s then {⟨c.1 - 49, h1.2⟩} else ∅)
      have hsub : (Finset.univ.filter fun p : Fin s =>
          (if c ∈ (pcExplicitPreRowList hsK p).toFinset then (1 : ZMod 2) else 0) ≠ 0) ⊆ S_cand := by
        intro p hp
        rw [Finset.mem_filter] at hp
        have hmem : c ∈ (pcExplicitPreRowList hsK p).toFinset := by
          by_contra hnot; exact hp.2 (by simp [hnot])
        simp only [pcExplicitPreRowList, List.mem_toFinset, List.mem_cons,
          List.not_mem_nil, or_false, Fin.ext_iff] at hmem
        rcases hmem with h0 | h1 | h2
        · have hp_eq : p.1 = c.1 - 48 := by omega
          have hlt : c.1 - 48 < s := by omega
          have : p = ⟨c.1 - 48, hlt⟩ := Fin.ext hp_eq
          simp [S_cand, hlt, this]
        · have hp_eq : p.1 = c.1 - 49 := by omega
          have hcond : 49 ≤ c.1 ∧ c.1 - 49 < s := by omega
          have : p = ⟨c.1 - 49, hcond.2⟩ := Fin.ext hp_eq
          simp [S_cand, hcond, this]
        · omega
      refine (Finset.card_le_card hsub).trans ?_
      refine (Finset.card_union_le _ _).trans ?_
      have hc_a : (if h0 : c.1 - 48 < s then ({⟨c.1 - 48, h0⟩} : Finset (Fin s)) else ∅).card ≤ 1 := by
        split_ifs <;> simp
      have hc_b : (if h1 : 49 ≤ c.1 ∧ c.1 - 49 < s then
          ({⟨c.1 - 49, h1.2⟩} : Finset (Fin s)) else ∅).card ≤ 1 := by
        split_ifs <;> simp
      omega
    · by_cases hc3 : c.1 < K + s
      · have hlt : c.1 - K < s := by omega
        have hsub : (Finset.univ.filter fun p : Fin s =>
            (if c ∈ (pcExplicitPreRowList hsK p).toFinset then (1 : ZMod 2) else 0) ≠ 0) ⊆
            {⟨c.1 - K, hlt⟩} := by
          intro p hp
          rw [Finset.mem_filter] at hp
          have hmem : c ∈ (pcExplicitPreRowList hsK p).toFinset := by
            by_contra hnot; exact hp.2 (by simp [hnot])
          simp only [pcExplicitPreRowList, List.mem_toFinset, List.mem_cons,
            List.not_mem_nil, or_false, Fin.ext_iff] at hmem
          rw [Finset.mem_singleton]
          exact Fin.ext (by dsimp; omega)
        exact (Finset.card_le_card hsub).trans (by simp)
      · suffices (Finset.univ.filter fun p : Fin s =>
            (if c ∈ (pcExplicitPreRowList hsK p).toFinset then (1 : ZMod 2) else 0) ≠ 0) = ∅ by
          rw [this]; simp
        rw [Finset.filter_eq_empty_iff]
        intro p _
        have hnot : c ∉ (pcExplicitPreRowList hsK p).toFinset := by
          simp only [pcExplicitPreRowList, List.mem_toFinset, List.mem_cons,
            List.not_mem_nil, or_false, Fin.ext_iff]
          omega
        simp [hnot]

private def pcExplicitPktFinset {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) (id : ℕ) : Finset (Fin (K + s + 48)) :=
  if hid48 : id < 48 then
    if extra6 then
      ([⟨id, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩,
        ⟨K + 3, by omega⟩, ⟨K + s + id, by omega⟩] : List (Fin (K + s + 48))).toFinset
    else
      ([⟨id, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩,
        ⟨K + s + id, by omega⟩] : List (Fin (K + s + 48))).toFinset
  else if hidB : id < K - 6 then
    ([⟨id, by omega⟩, ⟨K - 6, by omega⟩, ⟨K - 5, by omega⟩,
      ⟨K - 4, by omega⟩, ⟨K - 3, by omega⟩] : List (Fin (K + s + 48))).toFinset
  else if hidT : id < K then
    (pcExplicitTailFinset (s := s) hK).erase ⟨id, by omega⟩
  else if hidR : id < K + 48 then
    let m := id - K
    if extra6 then
      ([⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩, ⟨K + 3, by omega⟩,
        ⟨K + 4, by omega⟩, ⟨K + s + m, by omega⟩] : List (Fin (K + s + 48))).toFinset
    else
      ([⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩, ⟨K + 3, by omega⟩,
        ⟨K + s + m, by omega⟩] : List (Fin (K + s + 48))).toFinset
  else
    ([⟨0, by omega⟩, ⟨1, by omega⟩, ⟨2, by omega⟩, ⟨3, by omega⟩, ⟨4, by omega⟩] :
      List (Fin (K + s + 48))).toFinset

private def pcExplicitPktRow {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) (id : ℕ) : Fin (K + s + 48) → ZMod 2 :=
  fun c => if c ∈ pcExplicitPktFinset hK hs extra6 id then 1 else 0

private lemma pcExplicitPktRow_card {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) (id : ℕ) :
    pcRowSupportCard (pcExplicitPktRow hK hs extra6 id) =
      if id < 48 then (if extra6 then 6 else 5)
      else if id < K then 5
      else if id < K + 48 then (if extra6 then 6 else 5)
      else 5 := by
  change pcRowSupportCard (fun c => if c ∈ pcExplicitPktFinset hK hs extra6 id then 1 else 0) = _
  rw [pcRowSupportCard_of_finset]
  dsimp [pcExplicitPktFinset]
  by_cases h1 : id < 48
  · have hltK : id < K := by omega
    have hltKR : id < K + 48 := by omega
    simp only [h1, ↓reduceDIte, ↓reduceIte]
    cases extra6
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply List.toFinset_card_of_nodup; apply nodup_of_val_pairwise_lt; simp; omega
    · simp only [↓reduceIte]
      apply List.toFinset_card_of_nodup; apply nodup_of_val_pairwise_lt; simp; omega
  · simp only [h1, ↓reduceDIte, ↓reduceIte]
    by_cases h2 : id < K - 6
    · have hltK : id < K := by omega
      simp only [h2, hltK, ↓reduceDIte, ↓reduceIte]
      apply List.toFinset_card_of_nodup; apply nodup_of_val_pairwise_lt; simp; omega
    · simp only [h2, ↓reduceDIte]
      by_cases h3 : id < K
      · simp only [h3, ↓reduceDIte, ↓reduceIte]
        have hmem : (⟨id, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitTailFinset (s := s) hK :=
          (mem_pcExplicitTailFinset_iff hK _).mpr ⟨by dsimp; omega, h3⟩
        rw [Finset.card_erase_of_mem hmem]
        have hcard6 : (pcExplicitTailFinset (s := s) hK).card = 6 :=
          List.toFinset_card_of_nodup (pcExplicitTailFinset_nodup hK)
        omega
      · simp only [h3, ↓reduceDIte, ↓reduceIte]
        by_cases h4 : id < K + 48
        · simp only [h4, ↓reduceDIte, ↓reduceIte]
          cases extra6
          · simp only [Bool.false_eq_true, ↓reduceIte]
            apply List.toFinset_card_of_nodup; apply nodup_of_val_pairwise_lt; simp; omega
          · simp only [↓reduceIte]
            apply List.toFinset_card_of_nodup; apply nodup_of_val_pairwise_lt; simp; omega
        · simp only [h4, ↓reduceDIte, ↓reduceIte]
          apply List.toFinset_card_of_nodup; apply nodup_of_val_pairwise_lt; simp

private lemma pcExplicitPktFinset_eq_of_row_eq {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) {id₁ id₂ : ℕ}
    (hEq : pcExplicitPktRow hK hs extra6 id₁ = pcExplicitPktRow hK hs extra6 id₂) :
    pcExplicitPktFinset hK hs extra6 id₁ = pcExplicitPktFinset hK hs extra6 id₂ := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  ext c
  have hc := congrFun hEq c
  dsimp [pcExplicitPktRow] at hc
  by_cases h1 : c ∈ pcExplicitPktFinset hK hs extra6 id₁ <;>
    by_cases h2 : c ∈ pcExplicitPktFinset hK hs extra6 id₂ <;>
    simp [h1, h2] at hc ⊢

private lemma mem_pcExplicitPktFinset_lt_K_sub_six {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) {id x : ℕ} (hid : id < K + 48) (hx : x < K - 6) :
    (⟨x, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitPktFinset hK hs extra6 id ↔ id = x := by
  dsimp [pcExplicitPktFinset]
  by_cases h1 : id < 48
  · cases extra6 <;> simp [h1, Fin.ext_iff] <;> omega
  · by_cases h2 : id < K - 6
    · simp [h1, h2, Fin.ext_iff]; omega
    · by_cases h3 : id < K
      · simp [h1, h2, h3, Fin.ext_iff, mem_pcExplicitTailFinset_iff]; omega
      · cases extra6 <;> simp [h1, h2, h3, hid, Fin.ext_iff] <;> omega

private lemma mem_pcExplicitPktFinset_K_of_ge {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) {id : ℕ} (hlo : K - 6 ≤ id) (hid : id < K + 48) :
    (⟨K, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitPktFinset hK hs extra6 id ↔ K ≤ id := by
  dsimp [pcExplicitPktFinset]
  have h1 : ¬ (id < 48) := by omega
  have h2 : ¬ (id < K - 6) := by omega
  by_cases h3 : id < K
  · simp [h1, h2, h3, Fin.ext_iff, mem_pcExplicitTailFinset_iff]
  · cases extra6 <;> simp [h1, h2, h3, hid, Fin.ext_iff] <;> omega

private lemma mem_pcExplicitPktFinset_heavy_of_ge_K {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) {id m : ℕ} (hlo : K ≤ id) (hid : id < K + 48) (hm : m < 48) :
    (⟨K + s + m, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitPktFinset hK hs extra6 id ↔
      id - K = m := by
  dsimp [pcExplicitPktFinset]
  have h1 : ¬ (id < 48) := by omega
  have h2 : ¬ (id < K - 6) := by omega
  have h3 : ¬ (id < K) := by omega
  cases extra6 <;> simp [h1, h2, h3, hid, Fin.ext_iff] <;> omega

private lemma pcExplicitPktRow_injective {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s)
    (extra6 : Bool) :
    Function.Injective (fun id : Fin (K + 48) => pcExplicitPktRow hK hs extra6 id.1) := by
  intro id₁ id₂ hEq
  have hS := pcExplicitPktFinset_eq_of_row_eq hK hs extra6 hEq
  by_cases h1 : id₁.1 < K - 6
  · have hm : (⟨id₁.1, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitPktFinset hK hs extra6 id₁.1 :=
      (mem_pcExplicitPktFinset_lt_K_sub_six hK hs extra6 id₁.2 h1).mpr rfl
    rw [hS] at hm
    have heq := (mem_pcExplicitPktFinset_lt_K_sub_six hK hs extra6 id₂.2 h1).mp hm
    exact Fin.ext heq.symm
  · by_cases h2 : id₂.1 < K - 6
    · have hm : (⟨id₂.1, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitPktFinset hK hs extra6 id₂.1 :=
        (mem_pcExplicitPktFinset_lt_K_sub_six hK hs extra6 id₂.2 h2).mpr rfl
      rw [← hS] at hm
      have heq := (mem_pcExplicitPktFinset_lt_K_sub_six hK hs extra6 id₁.2 h2).mp hm
      exact Fin.ext heq
    · have hlo1 : K - 6 ≤ id₁.1 := by omega
      have hlo2 : K - 6 ≤ id₂.1 := by omega
      have hK_iff : K ≤ id₁.1 ↔ K ≤ id₂.1 := by
        rw [← mem_pcExplicitPktFinset_K_of_ge hK hs extra6 hlo1 id₁.2, hS,
          mem_pcExplicitPktFinset_K_of_ge hK hs extra6 hlo2 id₂.2]
      by_cases hge1 : K ≤ id₁.1
      · have hge2 : K ≤ id₂.1 := hK_iff.mp hge1
        have hm1 : id₁.1 - K < 48 := by omega
        have hm : (⟨K + s + (id₁.1 - K), by omega⟩ : Fin (K + s + 48)) ∈
            pcExplicitPktFinset hK hs extra6 id₁.1 :=
          (mem_pcExplicitPktFinset_heavy_of_ge_K hK hs extra6 hge1 id₁.2 hm1).mpr rfl
        rw [hS] at hm
        have heq := (mem_pcExplicitPktFinset_heavy_of_ge_K hK hs extra6 hge2 id₂.2 hm1).mp hm
        exact Fin.ext (by omega)
      · have hlt1 : id₁.1 < K := by omega
        have hlt2 : id₂.1 < K := by
          have : ¬ (K ≤ id₂.1) := fun h => hge1 (hK_iff.mpr h)
          omega
        have hnot1 : (⟨id₁.1, by omega⟩ : Fin (K + s + 48)) ∉
            pcExplicitPktFinset hK hs extra6 id₁.1 := by
          dsimp [pcExplicitPktFinset]
          have ha : ¬ (id₁.1 < 48) := by omega
          simp [ha, h1, hlt1]
        rw [hS] at hnot1
        dsimp [pcExplicitPktFinset] at hnot1
        have hb : ¬ (id₂.1 < 48) := by omega
        simp [hb, h2, hlt2, Fin.ext_iff, mem_pcExplicitTailFinset_iff] at hnot1
        exact Fin.ext (by omega)

private def pcExplicitSchedule (K f : ℕ) (i : Fin K) : ℕ :=
  if i.1 < f then K + i.1 else i.1

private lemma pcExplicitSchedule_injective (K f : ℕ) :
    Function.Injective (pcExplicitSchedule K f) := by
  intro i₁ i₂ hEq
  dsimp [pcExplicitSchedule] at hEq
  by_cases h1 : i₁.1 < f <;> by_cases h2 : i₂.1 < f <;> simp [h1, h2] at hEq <;>
    exact Fin.ext (by omega)

private def pcExplicitFreeBasis {K s : ℕ} (f : ℕ) :
    Matrix (Fin (K + s + 48)) (Fin 48) (ZMod 2) :=
  Matrix.of fun c j =>
    if c.1 = j.1 then 1
    else if f ≤ j.1 ∧ c.1 = K + s + j.1 then 1
    else 0

private lemma pcExplicitFreeBasis_mulVec {K s : ℕ} (hK : 48 ≤ K) (f : ℕ)
    (u : Fin 48 → ZMod 2) (c : Fin (K + s + 48)) :
    ((pcExplicitFreeBasis (K := K) (s := s) f).mulVec u) c =
      if hc : c.1 < 48 then u ⟨c.1, hc⟩
      else if hcH : K + s ≤ c.1 ∧ f ≤ c.1 - (K + s) then
        u ⟨c.1 - (K + s), by omega⟩
      else 0 := by
  dsimp [Matrix.mulVec, dotProduct, pcExplicitFreeBasis]
  by_cases hc : c.1 < 48
  · simp only [hc, ↓reduceDIte]
    rw [Finset.sum_eq_single ⟨c.1, hc⟩]
    · simp
    · intro j _ hne
      have h1 : c.1 ≠ j.1 := fun h => hne (Fin.ext h.symm)
      have h2 : ¬ (f ≤ j.1 ∧ c.1 = K + s + j.1) := by omega
      simp [h1, h2]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  · simp only [hc, ↓reduceDIte]
    by_cases hcH : K + s ≤ c.1 ∧ f ≤ c.1 - (K + s)
    · simp only [hcH, and_self, ↓reduceDIte]
      let j₀ : Fin 48 := ⟨c.1 - (K + s), by omega⟩
      rw [Finset.sum_eq_single j₀]
      · have h1 : c.1 ≠ j₀.1 := by dsimp [j₀]; omega
        have h2 : f ≤ j₀.1 ∧ c.1 = K + s + j₀.1 := by dsimp [j₀]; omega
        simp [h2]
      · intro j _ hne
        have h1 : c.1 ≠ j.1 := by omega
        have h2 : ¬ (f ≤ j.1 ∧ c.1 = K + s + j.1) := by
          rintro ⟨_, hEq⟩
          apply hne
          exact Fin.ext (by dsimp [j₀]; omega)
        simp [h1, h2]
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    · simp only [hcH, ↓reduceDIte]
      refine Finset.sum_eq_zero fun j _ => ?_
      have h1 : c.1 ≠ j.1 := by omega
      have h2 : ¬ (f ≤ j.1 ∧ c.1 = K + s + j.1) := by omega
      simp [h1, h2]

private lemma pcExplicitFreeBasis_mulVec_A {K s : ℕ} (hK : 48 ≤ K) (f : ℕ)
    (u : Fin 48 → ZMod 2) (j : ℕ) (hj : j < 48) :
    ((pcExplicitFreeBasis (K := K) (s := s) f).mulVec u) ⟨j, by omega⟩ = u ⟨j, hj⟩ := by
  rw [pcExplicitFreeBasis_mulVec hK]
  simp [hj]

private lemma pcExplicitFreeBasis_mulVec_H {K s : ℕ} (hK : 48 ≤ K) (f : ℕ)
    (u : Fin 48 → ZMod 2) (j : ℕ) (hj : j < 48) :
    ((pcExplicitFreeBasis (K := K) (s := s) f).mulVec u) ⟨K + s + j, by omega⟩ =
      if f ≤ j then u ⟨j, hj⟩ else 0 := by
  dsimp [Matrix.mulVec, dotProduct, pcExplicitFreeBasis]
  by_cases hfj : f ≤ j
  · simp only [hfj, ↓reduceIte]
    rw [Finset.sum_eq_single ⟨j, hj⟩]
    · have h1 : K + s + j ≠ j := by omega
      simp only [h1, hfj, true_and, ↓reduceIte, one_mul]
    · intro k _ hne
      have h1 : K + s + j ≠ k.1 := by omega
      have hjk : j ≠ k.1 := fun h => hne (Fin.ext h.symm)
      simp [h1, hjk]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  · simp only [hfj, ↓reduceIte]
    refine Finset.sum_eq_zero fun k _ => ?_
    have h1 : K + s + j ≠ k.1 := by omega
    by_cases hjk : j = k.1
    · subst hjk; simp only [h1, hfj, false_and, ↓reduceIte, zero_mul]
    · simp [h1, hjk]

private lemma pcExplicitFreeBasis_isBasis
    {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s) (hsK : s + 49 ≤ K)
    (extra6 : Bool) (f : ℕ) (hf : f ≤ 48) :
    IsPcBinaryNullspaceBasis
      (pcExplicitPrecode hsK)
      (pcExplicitPktRow hK hs extra6)
      (pcExplicitSchedule K f)
      (pcExplicitFreeBasis (K := K) (s := s) f) := by
  have hK48 : 48 ≤ K := by omega
  set H_pre := pcExplicitPrecode hsK
  set pktRow := pcExplicitPktRow hK hs extra6
  set pktId := pcExplicitSchedule K f
  set G := pcExplicitFreeBasis (K := K) (s := s) f
  have hwB_zero : ∀ (x : ℕ) (hx : x < K + s + 48), 48 ≤ x → x < K + s →
      ∀ u : Fin 48 → ZMod 2, (G.mulVec u) ⟨x, hx⟩ = 0 := by
    intro x hx hclo hchi u
    rw [pcExplicitFreeBasis_mulVec hK48]
    have h1 : ¬ (x < 48) := by omega
    have h2 : ¬ (K + s ≤ x ∧ f ≤ x - (K + s)) := by omega
    simp [h1, h2]
  refine ⟨?_, ?_, ?_⟩
  · intro u
    constructor
    · ext p
      change (∑ c : Fin (K + s + 48),
        (if c ∈ (pcExplicitPreRowList hsK p).toFinset then (1 : ZMod 2) else 0) * (G.mulVec u) c) = 0
      rw [sum_indicator_finset_zmod2, List.sum_toFinset _ (pcExplicitPreRowList_nodup hsK p)]
      simp only [pcExplicitPreRowList, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
        add_zero]
      rw [hwB_zero (48 + p.1) _ (by omega) (by omega),
        hwB_zero (49 + p.1) _ (by omega) (by omega),
        hwB_zero (K + p.1) _ (by omega) (by omega)]
      rfl
    · intro j
      change (∑ c : Fin (K + s + 48),
        (if c ∈ pcExplicitPktFinset hK hs extra6 (pktId j) then (1 : ZMod 2) else 0) *
          (G.mulVec u) c) = 0
      rw [sum_indicator_finset_zmod2]
      by_cases hjf : j.1 < f
      · have hid : pktId j = K + j.1 := by simp [pktId, pcExplicitSchedule, hjf]
        rw [hid]
        dsimp [pcExplicitPktFinset]
        have h1 : ¬ (K + j.1 < 48) := by omega
        have h2 : ¬ (K + j.1 < K - 6) := by omega
        have h3 : ¬ (K + j.1 < K) := by omega
        have h4 : K + j.1 < K + 48 := by omega
        simp only [h1, h2, h3, h4, ↓reduceDIte, Nat.add_sub_cancel_left]
        have hGuH : (G.mulVec u) ⟨K + s + j.1, by omega⟩ = 0 := by
          rw [pcExplicitFreeBasis_mulVec_H hK48 f u j.1 (by omega)]
          have hnot_le : ¬ (f ≤ j.1) := by omega
          simp [hnot_le]
        cases extra6
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hnd : ([⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩,
              ⟨K + 3, by omega⟩, ⟨K + s + j.1, by omega⟩] : List (Fin (K + s + 48))).Nodup := by
            apply nodup_of_val_pairwise_lt; simp; omega
          rw [List.sum_toFinset _ hnd]
          simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
          rw [hwB_zero K _ (by omega) (by omega), hwB_zero (K + 1) _ (by omega) (by omega),
            hwB_zero (K + 2) _ (by omega) (by omega), hwB_zero (K + 3) _ (by omega) (by omega),
            hGuH]
          rfl
        · simp only [↓reduceIte]
          have hnd : ([⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩,
              ⟨K + 3, by omega⟩, ⟨K + 4, by omega⟩, ⟨K + s + j.1, by omega⟩] :
                List (Fin (K + s + 48))).Nodup := by
            apply nodup_of_val_pairwise_lt; simp; omega
          rw [List.sum_toFinset _ hnd]
          simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
          rw [hwB_zero K _ (by omega) (by omega), hwB_zero (K + 1) _ (by omega) (by omega),
            hwB_zero (K + 2) _ (by omega) (by omega), hwB_zero (K + 3) _ (by omega) (by omega),
            hwB_zero (K + 4) _ (by omega) (by omega), hGuH]
          rfl
      · have hid : pktId j = j.1 := by simp [pktId, pcExplicitSchedule, hjf]
        rw [hid]
        dsimp [pcExplicitPktFinset]
        by_cases hj48 : j.1 < 48
        · simp only [hj48, ↓reduceDIte]
          have hGuA : (G.mulVec u) ⟨j.1, by omega⟩ = u ⟨j.1, hj48⟩ :=
            pcExplicitFreeBasis_mulVec_A hK48 f u j.1 hj48
          have hGuH : (G.mulVec u) ⟨K + s + j.1, by omega⟩ = u ⟨j.1, hj48⟩ := by
            rw [pcExplicitFreeBasis_mulVec_H hK48 f u j.1 hj48]
            have hle : f ≤ j.1 := by omega
            simp [hle]
          cases extra6
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hnd : ([⟨j.1, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩,
                ⟨K + 2, by omega⟩, ⟨K + s + j.1, by omega⟩] : List (Fin (K + s + 48))).Nodup := by
              apply nodup_of_val_pairwise_lt; simp; omega
            rw [List.sum_toFinset _ hnd]
            simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
            rw [hGuA, hGuH, hwB_zero K _ (by omega) (by omega),
              hwB_zero (K + 1) _ (by omega) (by omega), hwB_zero (K + 2) _ (by omega) (by omega)]
            simp [zmod2_add_self]
          · simp only [↓reduceIte]
            have hnd : ([⟨j.1, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩,
                ⟨K + 2, by omega⟩, ⟨K + 3, by omega⟩, ⟨K + s + j.1, by omega⟩] :
                  List (Fin (K + s + 48))).Nodup := by
              apply nodup_of_val_pairwise_lt; simp; omega
            rw [List.sum_toFinset _ hnd]
            simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
            rw [hGuA, hGuH, hwB_zero K _ (by omega) (by omega),
              hwB_zero (K + 1) _ (by omega) (by omega),
              hwB_zero (K + 2) _ (by omega) (by omega),
              hwB_zero (K + 3) _ (by omega) (by omega)]
            simp [zmod2_add_self]
        · simp only [hj48, ↓reduceDIte]
          by_cases hjB : j.1 < K - 6
          · simp only [hjB, ↓reduceDIte]
            refine Finset.sum_eq_zero fun c hc => ?_
            simp only [List.mem_toFinset, List.mem_cons, List.not_mem_nil, or_false] at hc
            rcases hc with rfl | rfl | rfl | rfl | rfl <;>
              exact hwB_zero _ _ (by omega) (by omega) u
          · have hjT : j.1 < K := j.2
            simp only [hjB, hjT, ↓reduceDIte]
            refine Finset.sum_eq_zero fun c hc => ?_
            have hmem := (mem_pcExplicitTailFinset_iff hK c).mp (Finset.mem_of_mem_erase hc)
            exact hwB_zero c.1 c.2 (by omega) (by omega) u
  · rintro w ⟨hH, hpkt⟩
    -- 1. Tail 6 columns K - 6 .. K - 1 vanish via involutory (1 + J_6)
    have htail_eq : ∀ t : Fin 6,
        (∑ c ∈ pcExplicitTailFinset (s := s) hK, w c) - w ⟨K - 6 + t.1, by omega⟩ = 0 := by
      intro t
      let j : Fin K := ⟨K - 6 + t.1, by omega⟩
      have hj := hpkt j
      have hjf : ¬ (j.1 < f) := by dsimp [j]; omega
      have hid : pktId j = j.1 := by simp [pktId, pcExplicitSchedule, hjf]
      change (∑ c : Fin (K + s + 48),
        (if c ∈ pcExplicitPktFinset hK hs extra6 (pktId j) then (1 : ZMod 2) else 0) * w c) = 0 at hj
      rw [sum_indicator_finset_zmod2, hid] at hj
      dsimp [pcExplicitPktFinset] at hj
      have h1 : ¬ (j.1 < 48) := by dsimp [j]; omega
      have h2 : ¬ (j.1 < K - 6) := by dsimp [j]; omega
      have h3 : j.1 < K := j.2
      simp only [h1, h2, h3, ↓reduceDIte] at hj
      have hmem : (⟨j.1, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitTailFinset (s := s) hK :=
        (mem_pcExplicitTailFinset_iff hK _).mpr ⟨by dsimp [j]; omega, j.2⟩
      rw [Finset.sum_erase_eq_sub hmem] at hj
      exact hj
    have htail_sum : ∑ c ∈ pcExplicitTailFinset (s := s) hK, w c = 0 := by
      set S_val := ∑ c ∈ pcExplicitTailFinset (s := s) hK, w c
      have hexpand : S_val =
          w ⟨K - 6, by omega⟩ + w ⟨K - 6 + 1, by omega⟩ + w ⟨K - 6 + 2, by omega⟩ +
          w ⟨K - 6 + 3, by omega⟩ + w ⟨K - 6 + 4, by omega⟩ + w ⟨K - 6 + 5, by omega⟩ := by
        dsimp [S_val, pcExplicitTailFinset]
        rw [List.sum_toFinset _ (pcExplicitTailFinset_nodup hK)]
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
        have e1 : (⟨K - 5, by omega⟩ : Fin (K + s + 48)) = ⟨K - 6 + 1, by omega⟩ := Fin.ext (by dsimp; omega)
        have e2 : (⟨K - 4, by omega⟩ : Fin (K + s + 48)) = ⟨K - 6 + 2, by omega⟩ := Fin.ext (by dsimp; omega)
        have e3 : (⟨K - 3, by omega⟩ : Fin (K + s + 48)) = ⟨K - 6 + 3, by omega⟩ := Fin.ext (by dsimp; omega)
        have e4 : (⟨K - 2, by omega⟩ : Fin (K + s + 48)) = ⟨K - 6 + 4, by omega⟩ := Fin.ext (by dsimp; omega)
        have e5 : (⟨K - 1, by omega⟩ : Fin (K + s + 48)) = ⟨K - 6 + 5, by omega⟩ := Fin.ext (by dsimp; omega)
        rw [e1, e2, e3, e4, e5]
        ring
      have hw_eq : ∀ t : Fin 6, w ⟨K - 6 + t.1, by omega⟩ = S_val :=
        fun t => (sub_eq_zero.mp (htail_eq t)).symm
      have h0 : w ⟨K - 6, by omega⟩ = S_val := by simpa using hw_eq ⟨0, by decide⟩
      have h1 : w ⟨K - 6 + 1, by omega⟩ = S_val := hw_eq ⟨1, by decide⟩
      have h2 : w ⟨K - 6 + 2, by omega⟩ = S_val := hw_eq ⟨2, by decide⟩
      have h3 : w ⟨K - 6 + 3, by omega⟩ = S_val := hw_eq ⟨3, by decide⟩
      have h4 : w ⟨K - 6 + 4, by omega⟩ = S_val := hw_eq ⟨4, by decide⟩
      have h5 : w ⟨K - 6 + 5, by omega⟩ = S_val := hw_eq ⟨5, by decide⟩
      rw [h0, h1, h2, h3, h4, h5] at hexpand
      have h60 : S_val + S_val + S_val + S_val + S_val + S_val = 0 := by
        calc S_val + S_val + S_val + S_val + S_val + S_val
            = (S_val + S_val) + (S_val + S_val) + (S_val + S_val) := by ring
          _ = 0 := by simp [zmod2_add_self]
      rw [h60] at hexpand
      exact hexpand
    have htail_zero : ∀ (x : ℕ) (hx : x < K + s + 48), K - 6 ≤ x → x < K → w ⟨x, hx⟩ = 0 := by
      intro x hx hlo hhi
      let t : Fin 6 := ⟨x - (K - 6), by omega⟩
      have hc_eq : (⟨x, hx⟩ : Fin (K + s + 48)) = ⟨K - 6 + t.1, by omega⟩ :=
        Fin.ext (by dsimp [t]; omega)
      rw [hc_eq]
      have ht := htail_eq t
      rw [htail_sum, zero_sub, neg_eq_zero] at ht
      exact ht
    -- 2. All Block B columns 48 .. K - 1 vanish directly in one step
    have hB_zero : ∀ (x : ℕ) (hx : x < K + s + 48), 48 ≤ x → x < K → w ⟨x, hx⟩ = 0 := by
      intro x hx hlo hhi
      by_cases hlt6 : x < K - 6
      · let j : Fin K := ⟨x, hhi⟩
        have hj := hpkt j
        have hjf : ¬ (j.1 < f) := by dsimp [j]; omega
        have hid : pktId j = x := by simp [pktId, pcExplicitSchedule, hjf, j]
        change (∑ c : Fin (K + s + 48),
          (if c ∈ pcExplicitPktFinset hK hs extra6 (pktId j) then (1 : ZMod 2) else 0) * w c) = 0 at hj
        rw [sum_indicator_finset_zmod2, hid] at hj
        dsimp [pcExplicitPktFinset] at hj
        have h1 : ¬ (x < 48) := by omega
        simp only [h1, hlt6, ↓reduceDIte] at hj
        have hnd : ([⟨x, by omega⟩, ⟨K - 6, by omega⟩, ⟨K - 5, by omega⟩,
            ⟨K - 4, by omega⟩, ⟨K - 3, by omega⟩] : List (Fin (K + s + 48))).Nodup := by
          apply nodup_of_val_pairwise_lt; simp; omega
        rw [List.sum_toFinset _ hnd] at hj
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at hj
        rw [htail_zero (K - 6) _ (by omega) (by omega),
          htail_zero (K - 5) _ (by omega) (by omega),
          htail_zero (K - 4) _ (by omega) (by omega),
          htail_zero (K - 3) _ (by omega) (by omega)] at hj
        simpa using hj
      · exact htail_zero x hx (by omega) hhi
    -- 3. All Block P columns K .. K + s - 1 vanish from H_pre w = 0
    have hP_zero : ∀ (x : ℕ) (hx : x < K + s + 48), K ≤ x → x < K + s → w ⟨x, hx⟩ = 0 := by
      intro x hx hlo hhi
      let p : Fin s := ⟨x - K, by omega⟩
      have hp := congrFun hH p
      change (∑ c : Fin (K + s + 48),
        (if c ∈ (pcExplicitPreRowList hsK p).toFinset then (1 : ZMod 2) else 0) * w c) = 0 at hp
      rw [sum_indicator_finset_zmod2, List.sum_toFinset _ (pcExplicitPreRowList_nodup hsK p)] at hp
      simp only [pcExplicitPreRowList, List.map_cons, List.map_nil, List.sum_cons,
        List.sum_nil, add_zero] at hp
      rw [hB_zero (48 + p.1) _ (by dsimp [p]; omega) (by dsimp [p]; omega),
        hB_zero (49 + p.1) _ (by dsimp [p]; omega) (by dsimp [p]; omega)] at hp
      have hc_eq : (⟨K + p.1, by omega⟩ : Fin (K + s + 48)) = ⟨x, hx⟩ :=
        Fin.ext (by dsimp [p]; omega)
      rw [hc_eq] at hp
      simpa using hp
    -- 4. Block H columns K + s .. K + s + 47 match pcExplicitFreeBasis
    refine ⟨fun j => w ⟨j.1, by omega⟩, ?_⟩
    ext c
    rw [pcExplicitFreeBasis_mulVec hK48]
    by_cases hc48 : c.1 < 48
    · simp [hc48]
    · simp only [hc48, ↓reduceDIte]
      by_cases hcKS : c.1 < K + s
      · have hnotH : ¬ (K + s ≤ c.1 ∧ f ≤ c.1 - (K + s)) := by omega
        simp only [hnotH, ↓reduceDIte]
        by_cases hcK : c.1 < K
        · exact (hB_zero c.1 c.2 (by omega) hcK).symm
        · exact (hP_zero c.1 c.2 (by omega) hcKS).symm
      · let m : ℕ := c.1 - (K + s)
        have hm48 : m < 48 := by dsimp [m]; omega
        let j : Fin K := ⟨m, by omega⟩
        have hj := hpkt j
        change (∑ x : Fin (K + s + 48),
          (if x ∈ pcExplicitPktFinset hK hs extra6 (pktId j) then (1 : ZMod 2) else 0) * w x) = 0 at hj
        have hc_eq : c = ⟨K + s + m, by omega⟩ := Fin.ext (by dsimp [m]; omega)
        by_cases hmf : m < f
        · have hnotH : ¬ (K + s ≤ c.1 ∧ f ≤ c.1 - (K + s)) := by dsimp [m] at hmf; omega
          simp only [hnotH, ↓reduceDIte]
          have hid : pktId j = K + m := by simp [pktId, pcExplicitSchedule, j, hmf]
          rw [sum_indicator_finset_zmod2, hid] at hj
          dsimp [pcExplicitPktFinset] at hj
          have h1 : ¬ (K + m < 48) := by omega
          have h2 : ¬ (K + m < K - 6) := by omega
          have h3 : ¬ (K + m < K) := by omega
          have h4 : K + m < K + 48 := by omega
          simp only [h1, h2, h3, h4, ↓reduceDIte, Nat.add_sub_cancel_left] at hj
          cases extra6
          · simp only [Bool.false_eq_true, ↓reduceIte] at hj
            have hnd : ([⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩,
                ⟨K + 3, by omega⟩, ⟨K + s + m, by omega⟩] : List (Fin (K + s + 48))).Nodup := by
              apply nodup_of_val_pairwise_lt; simp; omega
            rw [List.sum_toFinset _ hnd] at hj
            simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at hj
            rw [hP_zero K _ (by omega) (by omega), hP_zero (K + 1) _ (by omega) (by omega),
              hP_zero (K + 2) _ (by omega) (by omega), hP_zero (K + 3) _ (by omega) (by omega),
              ← hc_eq] at hj
            simpa using hj.symm
          · simp only [↓reduceIte] at hj
            have hnd : ([⟨K, by omega⟩, ⟨K + 1, by omega⟩, ⟨K + 2, by omega⟩,
                ⟨K + 3, by omega⟩, ⟨K + 4, by omega⟩, ⟨K + s + m, by omega⟩] :
                  List (Fin (K + s + 48))).Nodup := by
              apply nodup_of_val_pairwise_lt; simp; omega
            rw [List.sum_toFinset _ hnd] at hj
            simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at hj
            rw [hP_zero K _ (by omega) (by omega), hP_zero (K + 1) _ (by omega) (by omega),
              hP_zero (K + 2) _ (by omega) (by omega), hP_zero (K + 3) _ (by omega) (by omega),
              hP_zero (K + 4) _ (by omega) (by omega), ← hc_eq] at hj
            simpa using hj.symm
        · have hcondH : K + s ≤ c.1 ∧ f ≤ c.1 - (K + s) := by dsimp [m] at hmf; omega
          simp only [hcondH, and_self, ↓reduceDIte]
          have hid : pktId j = m := by simp [pktId, pcExplicitSchedule, j, hmf]
          rw [sum_indicator_finset_zmod2, hid] at hj
          dsimp [pcExplicitPktFinset] at hj
          simp only [hm48, ↓reduceDIte] at hj
          cases extra6
          · simp only [Bool.false_eq_true, ↓reduceIte] at hj
            have hnd : ([⟨m, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩,
                ⟨K + 2, by omega⟩, ⟨K + s + m, by omega⟩] : List (Fin (K + s + 48))).Nodup := by
              apply nodup_of_val_pairwise_lt; simp; omega
            rw [List.sum_toFinset _ hnd] at hj
            simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at hj
            rw [hP_zero K _ (by omega) (by omega), hP_zero (K + 1) _ (by omega) (by omega),
              hP_zero (K + 2) _ (by omega) (by omega), ← hc_eq] at hj
            have hsum0 : w ⟨m, by omega⟩ + w c = 0 := by simpa using hj
            exact zmod2_eq_of_add_eq_zero hsum0
          · simp only [↓reduceIte] at hj
            have hnd : ([⟨m, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩,
                ⟨K + 2, by omega⟩, ⟨K + 3, by omega⟩, ⟨K + s + m, by omega⟩] :
                  List (Fin (K + s + 48))).Nodup := by
              apply nodup_of_val_pairwise_lt; simp; omega
            rw [List.sum_toFinset _ hnd] at hj
            simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at hj
            rw [hP_zero K _ (by omega) (by omega), hP_zero (K + 1) _ (by omega) (by omega),
              hP_zero (K + 2) _ (by omega) (by omega), hP_zero (K + 3) _ (by omega) (by omega),
              ← hc_eq] at hj
            have hsum0 : w ⟨m, by omega⟩ + w c = 0 := by simpa using hj
            exact zmod2_eq_of_add_eq_zero hsum0
  · intro u hu
    ext j
    have hj := congrFun hu ⟨j.1, by omega⟩
    rw [pcExplicitFreeBasis_mulVec hK48] at hj
    simpa [j.2] using hj

/-! ### Explicit 6-Table 3-Bucket Heavy Tags (Shared Across Latin-67, Latin-87, Triple-80) -/

private def pcExplicitRA0 (m : ℕ) : Matrix (Fin 48) (Fin m) (ZMod 2) :=
  Matrix.of fun r b => if r.1 = 0 ∧ b.1 = 2 then 1 else 0

private def pcExplicitRA1 (m : ℕ) : Matrix (Fin 48) (Fin m) (ZMod 2) :=
  Matrix.of fun r b => if b.1 = r.1 ∧ r.1 < 47 then 1 else 0

private def pcExplicitRA2 (m : ℕ) : Matrix (Fin 48) (Fin m) (ZMod 2) :=
  Matrix.of fun r b => if r.1 = 0 ∧ b.1 = 49 then 1 else 0

private def pcExplicitRB0 (m : ℕ) : Matrix (Fin 48) (Fin m) (ZMod 2) :=
  Matrix.of fun r b => if r.1 = 0 ∧ b.1 = 2 then 1 else 0

private def pcExplicitRB2 (m : ℕ) : Matrix (Fin 48) (Fin m) (ZMod 2) :=
  Matrix.of fun r b => if r.1 < b.1 ∧ b.1 ≤ 48 then 1 else 0

private def pcExplicitRB1 (m : ℕ) : Matrix (Fin 48) (Fin m) (ZMod 2) :=
  Matrix.of fun r b =>
    pcExplicitRB2 m r b + (if b.1 = r.1 ∧ 0 < r.1 then 1 else 0)

private lemma pcExplicitBuckets_ne_zero {m : ℕ} (hm : 50 ≤ m) :
    pcExplicitRA0 m ≠ 0 ∧ pcExplicitRA1 m ≠ 0 ∧ pcExplicitRA2 m ≠ 0 ∧
    pcExplicitRB0 m ≠ 0 ∧ pcExplicitRB1 m ≠ 0 ∧ pcExplicitRB2 m ≠ 0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; have := congrFun (congrFun h ⟨0, by decide⟩) ⟨2, by omega⟩
    simp [pcExplicitRA0] at this; exact zmod2_one_ne_zero this
  · intro h; have := congrFun (congrFun h ⟨0, by decide⟩) ⟨0, by omega⟩
    simp [pcExplicitRA1] at this; exact zmod2_one_ne_zero this
  · intro h; have := congrFun (congrFun h ⟨0, by decide⟩) ⟨49, by omega⟩
    simp [pcExplicitRA2] at this; exact zmod2_one_ne_zero this
  · intro h; have := congrFun (congrFun h ⟨0, by decide⟩) ⟨2, by omega⟩
    simp [pcExplicitRB0] at this; exact zmod2_one_ne_zero this
  · intro h; have := congrFun (congrFun h ⟨0, by decide⟩) ⟨2, by omega⟩
    simp [pcExplicitRB1, pcExplicitRB2] at this; exact zmod2_one_ne_zero this
  · intro h; have := congrFun (congrFun h ⟨0, by decide⟩) ⟨1, by omega⟩
    simp [pcExplicitRB2] at this; exact zmod2_one_ne_zero this

private def pcExplicitLatinCoords {K s m : ℕ} (hm : 50 ≤ m)
    (hcap : K - 48 + s ≤ (m - 2) * m) (c : Fin (K + s + 48)) : Fin m × Fin m :=
  if hcA : c.1 < 48 then
    (⟨0, by omega⟩, ⟨c.1, by omega⟩)
  else if hcH : K + s ≤ c.1 then
    (⟨1, by omega⟩, ⟨c.1 - (K + s), by omega⟩)
  else
    let idx := c.1 - 48
    have hidx : idx < (m - 2) * m := by dsimp [idx]; omega
    have hdiv : idx / m < m - 2 := Nat.div_lt_of_lt_mul (by
      calc idx < (m - 2) * m := hidx
        _ = m * (m - 2) := Nat.mul_comm _ _)
    (⟨2 + idx / m, by omega⟩, ⟨idx % m, Nat.mod_lt _ (by omega)⟩)

private lemma pcExplicitLatinCoords_injective {K s m : ℕ} (hm : 50 ≤ m)
    (hcap : K - 48 + s ≤ (m - 2) * m) :
    Function.Injective (pcExplicitLatinCoords (K := K) (s := s) hm hcap) := by
  intro c₁ c₂ hEq
  dsimp [pcExplicitLatinCoords] at hEq
  have h0 := congrArg (fun p : Fin m × Fin m => p.1.1) hEq
  have h1 := congrArg (fun p : Fin m × Fin m => p.2.1) hEq
  by_cases ha1 : c₁.1 < 48 <;> by_cases ha2 : c₂.1 < 48
  · simp [ha1, ha2] at h1; exact Fin.ext h1
  · by_cases hh2 : K + s ≤ c₂.1
    · simp [ha1, ha2, hh2] at h0
    · simp [ha1, ha2, hh2] at h0
      have hge : 2 ≤ 2 + (c₂.1 - 48) / m := Nat.le_add_right 2 _
      rw [← h0] at hge; omega
  · by_cases hh1 : K + s ≤ c₁.1
    · simp [ha1, ha2, hh1] at h0
    · simp [ha1, ha2, hh1] at h0
  · by_cases hh1 : K + s ≤ c₁.1 <;> by_cases hh2 : K + s ≤ c₂.1
    · simp [ha1, ha2, hh1, hh2] at h1; exact Fin.ext (by omega)
    · simp [ha1, ha2, hh1, hh2] at h0
      exfalso
      have hge : 2 ≤ 2 + (c₂.1 - 48) / m := Nat.le_add_right 2 _
      rw [← h0] at hge; omega
    · simp [ha1, ha2, hh1, hh2] at h0
      exfalso
      have hge : 2 ≤ 2 + (c₁.1 - 48) / m := Nat.le_add_right 2 _
      rw [h0] at hge; omega
    · simp [ha1, ha2, hh1, hh2] at h0 h1
      set idx1 := c₁.1 - 48
      set idx2 := c₂.1 - 48
      have hdiv1 := Nat.div_add_mod idx1 m
      have hdiv2 := Nat.div_add_mod idx2 m
      rw [h0, h1] at hdiv1
      have hidx_eq : idx1 = idx2 := by omega
      exact Fin.ext (by dsimp [idx1, idx2] at hidx_eq; omega)

private def pcExplicitTripleCoords {K s m : ℕ} (hm : 50 ≤ m)
    (hcap : K - 48 + s ≤ (m - 2) * (m * m)) (c : Fin (K + s + 48)) :
    Fin m × Fin m × Fin m :=
  if hcA : c.1 < 48 then
    (⟨0, by omega⟩, ⟨c.1, by omega⟩, ⟨c.1, by omega⟩)
  else if hcH : K + s ≤ c.1 then
    (⟨1, by omega⟩, ⟨c.1 - (K + s), by omega⟩, ⟨c.1 - (K + s) + 1, by omega⟩)
  else
    let idx := c.1 - 48
    have hidx : idx < (m - 2) * (m * m) := by dsimp [idx]; omega
    have hdiv : idx / (m * m) < m - 2 := Nat.div_lt_of_lt_mul (by
      calc idx < (m - 2) * (m * m) := hidx
        _ = (m * m) * (m - 2) := Nat.mul_comm _ _)
    (⟨2 + idx / (m * m), by omega⟩,
      ⟨(idx / m) % m, Nat.mod_lt _ (by omega)⟩,
      ⟨idx % m, Nat.mod_lt _ (by omega)⟩)

private lemma pcExplicitTripleCoords_injective {K s m : ℕ} (hm : 50 ≤ m)
    (hcap : K - 48 + s ≤ (m - 2) * (m * m)) :
    Function.Injective (pcExplicitTripleCoords (K := K) (s := s) hm hcap) := by
  intro c₁ c₂ hEq
  dsimp [pcExplicitTripleCoords] at hEq
  have h0 := congrArg (fun p : Fin m × Fin m × Fin m => p.1.1) hEq
  have h1 := congrArg (fun p : Fin m × Fin m × Fin m => p.2.1.1) hEq
  have h2 := congrArg (fun p : Fin m × Fin m × Fin m => p.2.2.1) hEq
  by_cases ha1 : c₁.1 < 48 <;> by_cases ha2 : c₂.1 < 48
  · simp [ha1, ha2] at h1; exact Fin.ext h1
  · by_cases hh2 : K + s ≤ c₂.1
    · simp [ha1, ha2, hh2] at h0
    · simp [ha1, ha2, hh2] at h0
      have hge : 2 ≤ 2 + (c₂.1 - 48) / (m * m) := Nat.le_add_right 2 _
      rw [← h0] at hge; omega
  · by_cases hh1 : K + s ≤ c₁.1
    · simp [ha1, ha2, hh1] at h0
    · simp [ha1, ha2, hh1] at h0
  · by_cases hh1 : K + s ≤ c₁.1 <;> by_cases hh2 : K + s ≤ c₂.1
    · simp [ha1, ha2, hh1, hh2] at h1; exact Fin.ext (by omega)
    · simp [ha1, ha2, hh1, hh2] at h0
      exfalso
      have hge : 2 ≤ 2 + (c₂.1 - 48) / (m * m) := Nat.le_add_right 2 _
      rw [← h0] at hge; omega
    · simp [ha1, ha2, hh1, hh2] at h0
      exfalso
      have hge : 2 ≤ 2 + (c₁.1 - 48) / (m * m) := Nat.le_add_right 2 _
      rw [h0] at hge; omega
    · simp [ha1, ha2, hh1, hh2] at h0 h1 h2
      set idx1 := c₁.1 - 48
      set idx2 := c₂.1 - 48
      have hq : idx1 / (m * m) = idx2 / (m * m) := h0
      have hdiv_q1 : (idx1 / m) / m = idx1 / (m * m) := Nat.div_div_eq_div_mul idx1 m m
      have hdiv_q2 : (idx2 / m) / m = idx2 / (m * m) := Nat.div_div_eq_div_mul idx2 m m
      have hdm1 : idx1 / m = idx2 / m := by
        have a1 := Nat.div_add_mod (idx1 / m) m
        have a2 := Nat.div_add_mod (idx2 / m) m
        rw [hdiv_q1, hq, ← hdiv_q2, h1] at a1
        omega
      have b1 := Nat.div_add_mod idx1 m
      have b2 := Nat.div_add_mod idx2 m
      rw [hdm1, h2] at b1
      have hidx_eq : idx1 = idx2 := by omega
      exact Fin.ext (by dsimp [idx1, idx2] at hidx_eq; omega)

/-- Shared structural condition on `(A, B)` satisfied identically by both our 2D Latin
(`m = 67`, `m = 87`) and 3D Triple (`m = 80`) heavy-tag matrices on `Block A` (`0 .. 47`)
and `Block H` (`K + s .. K + s + 47`). -/
private def IsPcExplicitHeavyPair {K s : ℕ} (hK : 54 ≤ K)
    (A B : Matrix (Fin 48) (Fin (K + s + 48)) (ZMod 2)) : Prop :=
  (∀ r j : Fin 48,
    A r ⟨j.1, by omega⟩ = (if r = j ∧ r.1 < 47 then 1 else 0) ∧
    B r ⟨j.1, by omega⟩ = (if r = j ∧ 0 < r.1 then 1 else 0) ∧
    A r ⟨K + s + j.1, by omega⟩ = A r ⟨j.1, by omega⟩ ∧
    B r ⟨j.1, by omega⟩ + B r ⟨K + s + j.1, by omega⟩ = (if r = j then 1 else 0))

private lemma pcExplicitTriple_isHeavyPair_aux {K s m : ℕ}
    (hK : 54 ≤ K) (_hm : 50 ≤ m)
    (r₀ r₁ r₂ : Fin (K + s + 48) → Fin m)
    (hA_blk : ∀ j : Fin 48,
      (r₀ ⟨j.1, by omega⟩).1 = 0 ∧
      (r₁ ⟨j.1, by omega⟩).1 = j.1 ∧
      (r₂ ⟨j.1, by omega⟩).1 = j.1)
    (hH_blk : ∀ j : Fin 48,
      (r₀ ⟨K + s + j.1, by omega⟩).1 = 1 ∧
      (r₁ ⟨K + s + j.1, by omega⟩).1 = j.1 ∧
      (r₂ ⟨K + s + j.1, by omega⟩).1 = j.1 + 1) :
    IsPcExplicitHeavyPair hK
      (pcTripleHeavyMatrix (pcExplicitRA0 m) (pcExplicitRA1 m) (pcExplicitRA2 m) r₀ r₁ r₂)
      (pcTripleHeavyMatrix (pcExplicitRB0 m) (pcExplicitRB1 m) (pcExplicitRB2 m) r₀ r₁ r₂) := by
  intro r j
  rcases hA_blk j with ⟨hA0, hA1, hA2⟩
  rcases hH_blk j with ⟨hH0, hH1, hH2⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp [pcTripleHeavyMatrix, pcExplicitRA0, pcExplicitRA1, pcExplicitRA2]
    rw [hA0, hA1, hA2]
    have h2 : ¬ (r.1 = 0 ∧ (0 : ℕ) = 2) := by omega
    have h49 : ¬ (r.1 = 0 ∧ j.1 = 49) := by omega
    simp only [h2, h49, ↓reduceIte, zero_add, add_zero]
    by_cases hrj : j.1 = r.1
    · have heq : r = j := Fin.ext hrj.symm; simp [hrj, heq]
    · have hne : r ≠ j := fun h => hrj (congrArg Fin.val h).symm; simp [hrj, hne]
  · dsimp [pcTripleHeavyMatrix, pcExplicitRB0, pcExplicitRB1, pcExplicitRB2]
    rw [hA0, hA1, hA2]
    have h2 : ¬ (r.1 = 0 ∧ (0 : ℕ) = 2) := by omega
    simp only [h2, ↓reduceIte, zero_add]
    set x2 : ZMod 2 := if r.1 < j.1 ∧ j.1 ≤ 48 then 1 else 0
    set d1 : ZMod 2 := if j.1 = r.1 ∧ 0 < r.1 then 1 else 0
    have hcancel : (x2 + d1) + x2 = d1 := by
      calc (x2 + d1) + x2 = (x2 + x2) + d1 := by ring
        _ = d1 := by rw [zmod2_add_self, zero_add]
    rw [hcancel]
    dsimp [d1]
    by_cases hrj : j.1 = r.1
    · have heq : r = j := Fin.ext hrj.symm; simp [hrj, heq]
    · have hne : r ≠ j := fun h => hrj (congrArg Fin.val h).symm; simp [hrj, hne]
  · dsimp [pcTripleHeavyMatrix, pcExplicitRA0, pcExplicitRA1, pcExplicitRA2]
    rw [hA0, hA1, hA2, hH0, hH1, hH2]
    have h12 : ¬ ((1 : ℕ) = 2) := by decide
    have h02 : ¬ ((0 : ℕ) = 2) := by decide
    have hj48 : j.1 + 1 ≠ 49 := by omega
    have hj49 : j.1 ≠ 49 := by omega
    simp [h12, h02, hj48, hj49]
  · dsimp [pcTripleHeavyMatrix, pcExplicitRB0, pcExplicitRB1, pcExplicitRB2]
    rw [hA0, hA1, hA2, hH0, hH1, hH2]
    have ha0 : ¬ (r.1 = 0 ∧ (0 : ℕ) = 2) := by omega
    have hb0 : ¬ (r.1 = 0 ∧ (1 : ℕ) = 2) := by omega
    simp only [ha0, hb0, ↓reduceIte, zero_add]
    set x2 : ZMod 2 := if r.1 < j.1 ∧ j.1 ≤ 48 then 1 else 0
    set y2 : ZMod 2 := if r.1 < j.1 + 1 ∧ j.1 + 1 ≤ 48 then 1 else 0
    set d1 : ZMod 2 := if j.1 = r.1 ∧ 0 < r.1 then 1 else 0
    have hsimp : ((x2 + d1) + x2) + ((x2 + d1) + y2) = x2 + y2 := by
      calc ((x2 + d1) + x2) + ((x2 + d1) + y2)
          = (x2 + x2) + (d1 + d1) + (x2 + y2) := by ring
        _ = x2 + y2 := by rw [zmod2_add_self, zmod2_add_self, zero_add, zero_add]
    rw [hsimp]
    dsimp [x2, y2]
    have hj_le : j.1 ≤ 48 := by omega
    have hj1_le : j.1 + 1 ≤ 48 := by omega
    simp only [hj_le, hj1_le, and_true]
    by_cases hlt : r.1 < j.1
    · have hlt1 : r.1 < j.1 + 1 := by omega
      have hne : r ≠ j := fun h => by rw [h] at hlt; exact Nat.lt_irrefl _ hlt
      simp [hlt, hlt1, hne, zmod2_add_self]
    · by_cases heq_val : r.1 = j.1
      · have heq : r = j := Fin.ext heq_val
        simp [heq]
      · have hnot1 : ¬ (r.1 < j.1 + 1) := by omega
        have hne : r ≠ j := fun h => heq_val (congrArg Fin.val h)
        simp [hlt, hnot1, hne]

private lemma pcExplicitLatin_isHeavyPair {K s m : ℕ} [NeZero m]
    (hK : 54 ≤ K) (hm : 50 ≤ m) (hcap : K - 48 + s ≤ (m - 2) * m) :
    let coords := pcExplicitLatinCoords (K := K) (s := s) hm hcap
    IsPcExplicitHeavyPair hK
      (pcLatinHeavyMatrix (pcExplicitRA0 m) (pcExplicitRA1 m) (pcExplicitRA2 m)
        (fun c => (coords c).1) (fun c => (coords c).2))
      (pcLatinHeavyMatrix (pcExplicitRB0 m) (pcExplicitRB1 m) (pcExplicitRB2 m)
        (fun c => (coords c).1) (fun c => (coords c).2)) := by
  intro coords
  apply pcExplicitTriple_isHeavyPair_aux hK hm (fun c => (coords c).1) (fun c => (coords c).2)
    (fun c => ⟨(((coords c).1).1 + ((coords c).2).1) % m, Nat.mod_lt _ (NeZero.pos m)⟩)
  · intro j
    have hj48 : j.1 < 48 := j.2
    have hmod : j.1 % m = j.1 := Nat.mod_eq_of_lt (by omega)
    simp [coords, pcExplicitLatinCoords, hj48, hmod]
  · intro j
    have hnot48 : ¬ (K + s + j.1 < 48) := by omega
    have hge : K + s ≤ K + s + j.1 := by omega
    have hmod : (1 + j.1) % m = j.1 + 1 := by
      rw [Nat.add_comm 1 j.1]; exact Nat.mod_eq_of_lt (by omega)
    simp [coords, pcExplicitLatinCoords, hnot48, hge, hmod]

private lemma pcExplicitTriple_isHeavyPair {K s m : ℕ}
    (hK : 54 ≤ K) (hm : 50 ≤ m) (hcap : K - 48 + s ≤ (m - 2) * (m * m)) :
    let coords := pcExplicitTripleCoords (K := K) (s := s) hm hcap
    IsPcExplicitHeavyPair hK
      (pcTripleHeavyMatrix (pcExplicitRA0 m) (pcExplicitRA1 m) (pcExplicitRA2 m)
        (fun c => (coords c).1) (fun c => (coords c).2.1) (fun c => (coords c).2.2))
      (pcTripleHeavyMatrix (pcExplicitRB0 m) (pcExplicitRB1 m) (pcExplicitRB2 m)
        (fun c => (coords c).1) (fun c => (coords c).2.1) (fun c => (coords c).2.2)) := by
  apply pcExplicitTriple_isHeavyPair_aux hK hm
  · intro j
    have hj48 : j.1 < 48 := j.2
    simp [pcExplicitTripleCoords, hj48]
  · intro j
    have hnot48 : ¬ (K + s + j.1 < 48) := by omega
    have hge : K + s ≤ K + s + j.1 := by omega
    simp [pcExplicitTripleCoords, hnot48, hge]

private lemma pcExplicitHeavy_mul_freeBasis {K s : ℕ} (hK : 54 ≤ K)
    {A B : Matrix (Fin 48) (Fin (K + s + 48)) (ZMod 2)}
    (hAB : IsPcExplicitHeavyPair hK A B) (f : ℕ) :
    let G := pcExplicitFreeBasis (K := K) (s := s) f
    (∀ r j : Fin 48,
      (A * G) r j = (if j.1 < f ∧ r = j ∧ r.1 < 47 then 1 else 0) ∧
      (B * G) r j = (if j.1 < f then (if r = j ∧ 0 < r.1 then 1 else 0)
                     else (if r = j then 1 else 0))) := by
  intro G r j
  rcases hAB r j with ⟨hArj, hBrj, hAH, hBH⟩
  let cA : Fin (K + s + 48) := ⟨j.1, by omega⟩
  let cH : Fin (K + s + 48) := ⟨K + s + j.1, by omega⟩
  have hne_AH : cA ≠ cH := fun h => by
    have := congrArg Fin.val h; dsimp [cA, cH] at this; omega
  have hmul_col : ∀ M : Matrix (Fin 48) (Fin (K + s + 48)) (ZMod 2),
      (M * G) r j = if j.1 < f then M r cA else M r cA + M r cH := by
    intro M
    dsimp [Matrix.mul_apply, G, pcExplicitFreeBasis]
    by_cases hjf : j.1 < f
    · have hnot_le : ¬ (f ≤ j.1) := by omega
      simp only [hjf, hnot_le, false_and, ↓reduceIte]
      rw [Finset.sum_eq_single cA]
      · simp [cA]
      · intro c _ hne
        have : c.1 ≠ j.1 := fun h => hne (Fin.ext h)
        simp [this]
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    · have hle : f ≤ j.1 := by omega
      simp only [hjf, hle, true_and, ↓reduceIte]
      have hpair : ({cA, cH} : Finset (Fin (K + s + 48))) ⊆ Finset.univ := Finset.subset_univ _
      rw [← Finset.sum_subset hpair]
      · rw [Finset.sum_pair hne_AH]
        have h1 : cA.1 = j.1 := rfl
        have h2 : cH.1 ≠ j.1 := by dsimp [cH]; omega
        have h3 : cH.1 = K + s + j.1 := rfl
        simp [h1, h3]
      · intro c _ hnot_mem
        rw [Finset.mem_insert, Finset.mem_singleton, not_or] at hnot_mem
        have h1 : c.1 ≠ j.1 := fun h => hnot_mem.1 (Fin.ext h)
        have h2 : c.1 ≠ K + s + j.1 := fun h => hnot_mem.2 (Fin.ext h)
        simp [h1, h2]
  rw [hmul_col A, hmul_col B]
  by_cases hjf : j.1 < f
  · simp [hjf, cA, hArj, hBrj]
  · simp only [hjf, ↓reduceIte, cA, cH]
    rw [hAH, zmod2_add_self, hBH]
    simp

private lemma pcExplicitHeavy_pencil_det_and_coupling {K s : ℕ} (hK : 54 ≤ K)
    {A B : Matrix (Fin 48) (Fin (K + s + 48)) (ZMod 2)}
    (hAB : IsPcExplicitHeavyPair hK A B) (f : ℕ) :
    let G := pcExplicitFreeBasis (K := K) (s := s) f
    (((A * G).map Polynomial.C +
      (Polynomial.X : (ZMod 2)[X]) • (B * G).map Polynomial.C).det ≠ 0) ∧
    (f = 48 →
      (∃ u : Fin 48 → ZMod 2, u ≠ 0 ∧ (A * G).mulVec u = 0) ∧
      (∃ v : Fin 48 → ZMod 2, v ≠ 0 ∧ (B * G).mulVec v = 0)) ∧
    (f = 0 → A * G = 0 ∧ B * G = 1) := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  intro G
  have hmul := pcExplicitHeavy_mul_freeBasis hK hAB f
  set AG := A * G
  set BG := B * G
  have hmul' : ∀ r j : Fin 48,
      AG r j = (if j.1 < f ∧ r = j ∧ r.1 < 47 then 1 else 0) ∧
      BG r j = (if j.1 < f then (if r = j ∧ 0 < r.1 then 1 else 0)
                else (if r = j then 1 else 0)) := hmul
  refine ⟨?_, ?_, ?_⟩
  · let d : Fin 48 → (ZMod 2)[X] := fun j =>
      Polynomial.C (AG j j) + (Polynomial.X : (ZMod 2)[X]) * Polynomial.C (BG j j)
    have hdiag :
        AG.map Polynomial.C + (Polynomial.X : (ZMod 2)[X]) • BG.map Polynomial.C =
          Matrix.diagonal d := by
      refine Matrix.ext fun r j => ?_
      by_cases hrj : r = j
      · subst hrj; simp [Matrix.diagonal, d, smul_eq_mul]
      · rcases hmul' r j with ⟨hA0, hB0⟩
        have hA0' : AG r j = 0 := by rw [hA0]; simp [hrj]
        have hB0' : BG r j = 0 := by rw [hB0]; simp [hrj]
        simp [Matrix.diagonal, hrj, hA0', hB0']
    rw [hdiag, Matrix.det_diagonal]
    rw [Finset.prod_ne_zero_iff]
    intro j _
    dsimp [d]
    rcases hmul' j j with ⟨hAj, hBj⟩
    rw [hAj, hBj]
    by_cases hjf : j.1 < f
    · by_cases hj0 : j.1 = 0
      · have hnot0 : ¬ (0 < j.1) := by omega
        have hlt47 : j.1 < 47 := by omega
        simp [hjf, hnot0, hlt47]
      · have hpos : 0 < j.1 := by omega
        by_cases hj47 : j.1 < 47
        · simp only [hjf, hj47, hpos, and_self, ↓reduceIte, map_one, mul_one]
          intro h0
          have h1 := congrArg (fun q : (ZMod 2)[X] => q.coeff 1) h0
          simp [Polynomial.coeff_one] at h1
        · simp only [hjf, hj47, hpos, and_false, and_self, ↓reduceIte, map_zero, map_one,
            zero_add, mul_one]
          exact Polynomial.X_ne_zero
    · simp only [hjf, false_and, ↓reduceIte, map_zero, map_one, zero_add, mul_one]
      exact Polynomial.X_ne_zero
  · intro hf48
    subst hf48
    constructor
    · let j47 : Fin 48 := ⟨47, by decide⟩
      refine ⟨Pi.single j47 1, ?_, ?_⟩
      · intro h0
        have := congrFun h0 j47
        simp [j47] at this
      · ext r
        have hcol : (AG.mulVec (Pi.single j47 1)) r = AG r j47 := by
          simp [Matrix.mulVec, dotProduct, Pi.single_apply]
        rw [hcol, (hmul' r j47).1]
        split_ifs with h
        · rcases h with ⟨_, rfl, hlt⟩
          exact absurd hlt (by decide)
        · rfl
    · let j0 : Fin 48 := ⟨0, by decide⟩
      refine ⟨Pi.single j0 1, ?_, ?_⟩
      · intro h0
        have := congrFun h0 j0
        simp [j0] at this
      · ext r
        simp only [Pi.zero_apply]
        have hcol : (BG.mulVec (Pi.single j0 1)) r = BG r j0 := by
          simp [Matrix.mulVec, dotProduct, Pi.single_apply]
        rw [hcol, (hmul' r j0).2]
        simp only [j0.2, ↓reduceIte]
        split_ifs with h
        · rcases h with ⟨rfl, hlt⟩
          exact absurd hlt (by decide)
        · rfl
  · intro hf0
    subst hf0
    constructor
    · ext r j; rw [(hmul' r j).1]; simp
    · ext r j; rw [(hmul' r j).2]; by_cases hrj : r = j <;> simp [hrj, Matrix.one_apply]

private lemma theta_ne_zero_of_irreducible_deg64
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {p : (ZMod 2)[X]} (hp : Irreducible p) (hp_deg : p.natDegree = 64)
    (θ : L) (hθ : Polynomial.aeval θ p = 0) :
    θ ≠ 0 := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  intro hθ0
  subst hθ0
  have hc0 : p.coeff 0 = 0 := by
    have hev : Polynomial.aeval (0 : L) p = algebraMap (ZMod 2) L (p.coeff 0) := by
      rw [Polynomial.aeval_def, Polynomial.eval₂_at_zero]
    rw [hθ] at hev
    exact (RingHom.injective (algebraMap (ZMod 2) L)) (by simpa using hev.symm)
  have hdvd : (Polynomial.X : (ZMod 2)[X]) ∣ p := Polynomial.X_dvd_iff.mpr hc0
  rcases hdvd with ⟨q, hq⟩
  rcases hp.isUnit_or_isUnit hq with hu | hu
  · have := Polynomial.natDegree_eq_zero_of_isUnit hu
    rw [Polynomial.natDegree_X] at this
    omega
  · have hq0 := Polynomial.natDegree_eq_zero_of_isUnit hu
    have hdeg_mul := Polynomial.natDegree_mul Polynomial.X_ne_zero hu.ne_zero
    rw [← hq, hp_deg, Polynomial.natDegree_X, hq0] at hdeg_mul
    omega

private lemma pcExplicit_existsUnique_encode
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {K s : ℕ} (hK : 54 ≤ K) (hs : 5 ≤ s) (hsK : s + 49 ≤ K)
    (extra6 : Bool)
    {A B : Matrix (Fin 48) (Fin (K + s + 48)) (ZMod 2)}
    (hAB : IsPcExplicitHeavyPair hK A B)
    {p : (ZMod 2)[X]} (hp : Irreducible p) (hp_deg : p.natDegree = 64)
    (θ : L) (hθ : Polynomial.aeval θ p = 0)
    (src : Fin K → L) :
    ∃! D : Fin (K + s + 48) → L,
      IsPcValidIntermediate (pcExplicitPrecode hsK) A B (pcExplicitPktRow hK hs extra6) θ src D := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let φ := algebraMap (ZMod 2) L
  set H_pre := pcExplicitPrecode hsK
  set pktRow := pcExplicitPktRow hK hs extra6
  set G₀ := pcExplicitFreeBasis (K := K) (s := s) 0
  have hbasis0 := pcExplicitFreeBasis_isBasis hK hs hsK extra6 0 (by omega)
  rcases pcExplicitHeavy_pencil_det_and_coupling hK hAB 0 with ⟨hdet0, _, hAG0_eq⟩
  rcases hAG0_eq rfl with ⟨hAG0, hBG0⟩
  -- Construct explicit non-recursive particular sparse solution D₀ (with Block H = 0)
  let S_tail : L := ∑ t : Fin 6, src ⟨K - 6 + t.1, by omega⟩
  let bVal : ℕ → L := fun i =>
    if hi : K - 6 ≤ i ∧ i < K then
      S_tail + src ⟨i, hi.2⟩
    else if hiB : 48 ≤ i ∧ i < K - 6 then
      src ⟨i, by omega⟩ +
        (S_tail + src ⟨K - 6, by omega⟩) +
        (S_tail + src ⟨K - 5, by omega⟩) +
        (S_tail + src ⟨K - 4, by omega⟩) +
        (S_tail + src ⟨K - 3, by omega⟩)
    else 0
  let pVal : ℕ → L := fun q => bVal (48 + q) + bVal (49 + q)
  let D₀ : Fin (K + s + 48) → L := fun c =>
    if hcA : c.1 < 48 then
      if extra6 then
        src ⟨c.1, by omega⟩ + pVal 0 + pVal 1 + pVal 2 + pVal 3
      else
        src ⟨c.1, by omega⟩ + pVal 0 + pVal 1 + pVal 2
    else if c.1 < K then
      bVal c.1
    else if c.1 < K + s then
      pVal (c.1 - K)
    else 0
  have hD0_B : ∀ i : ℕ, (hi : 48 ≤ i ∧ i < K) → D₀ ⟨i, by omega⟩ = bVal i := by
    intro i hi
    dsimp [D₀]
    have h1 : ¬ (i < 48) := by omega
    simp [h1, hi.2]
  have hD0_P : ∀ q : ℕ, (hq : q < s) → D₀ ⟨K + q, by omega⟩ = pVal q := by
    intro q hq
    dsimp [D₀]
    have h1 : ¬ (K + q < 48) := by omega
    have h2 : ¬ (K + q < K) := by omega
    have h3 : K + q < K + s := by omega
    simp [h1, h2, h3]
  have hD0_H : ∀ j : ℕ, (hj : j < 48) → D₀ ⟨K + s + j, by omega⟩ = 0 := by
    intro j hj
    dsimp [D₀]
    have h1 : ¬ (K + s + j < 48) := by omega
    have h2 : ¬ (K + s + j < K) := by omega
    have h3 : ¬ (K + s + j < K + s) := by omega
    simp [h1, h2, h3]
  have hD0_pre : (H_pre.map φ).mulVec D₀ = 0 := by
    ext p
    have hsum :
        ((H_pre.map φ).mulVec D₀) p =
          pcPacketEval (fun c => if c ∈ (pcExplicitPreRowList hsK p).toFinset then 1 else 0) D₀ := by
      simp [pcPacketEval, Matrix.mulVec, dotProduct, H_pre, pcExplicitPrecode, φ]
    rw [hsum, sum_indicator_finset_mul, List.sum_toFinset _ (pcExplicitPreRowList_nodup hsK p)]
    simp only [pcExplicitPreRowList, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      add_zero]
    rw [hD0_B (48 + p.1) ⟨by omega, by omega⟩, hD0_B (49 + p.1) ⟨by omega, by omega⟩,
      hD0_P p.1 p.2]
    dsimp [pVal]
    set x := bVal (48 + p.1) + bVal (49 + p.1)
    calc
      bVal (48 + p.1) + (bVal (49 + p.1) + (bVal (48 + p.1) + bVal (49 + p.1)))
          = x + x := by dsimp [x]; ring
      _ = 0 := charTwo_add_self_zmod2_alg x
  have hD0_sys : ∀ i : Fin K, pcPacketEval (pktRow i.1) D₀ = src i := by
    intro i
    change pcPacketEval (fun c => if c ∈ pcExplicitPktFinset hK hs extra6 i.1 then 1 else 0) D₀ = src i
    rw [sum_indicator_finset_mul]
    dsimp [pcExplicitPktFinset]
    by_cases hi48 : i.1 < 48
    · simp only [hi48, ↓reduceDIte]
      have hDA : D₀ ⟨i.1, by omega⟩ =
          if extra6 then src i + pVal 0 + pVal 1 + pVal 2 + pVal 3
          else src i + pVal 0 + pVal 1 + pVal 2 := by
        dsimp [D₀]; simp [hi48]
      cases extra6
      · simp only [Bool.false_eq_true, ↓reduceIte] at hDA ⊢
        have hnd : ([⟨i.1, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩,
            ⟨K + 2, by omega⟩, ⟨K + s + i.1, by omega⟩] : List (Fin (K + s + 48))).Nodup := by
          apply nodup_of_val_pairwise_lt; simp; omega
        rw [List.sum_toFinset _ hnd]
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
        have hP0 : D₀ ⟨K, by omega⟩ = pVal 0 := by simpa using hD0_P 0 (by omega)
        rw [hDA, hP0, hD0_P 1 (by omega), hD0_P 2 (by omega), hD0_H i.1 hi48]
        calc
          (src i + pVal 0 + pVal 1 + pVal 2) +
              (pVal 0 + (pVal 1 + (pVal 2 + 0)))
              = src i + ((pVal 0 + pVal 1 + pVal 2) + (pVal 0 + pVal 1 + pVal 2)) := by ring
          _ = src i := by rw [charTwo_add_self_zmod2_alg, add_zero]
      · simp only [↓reduceIte] at hDA ⊢
        have hnd : ([⟨i.1, by omega⟩, ⟨K, by omega⟩, ⟨K + 1, by omega⟩,
            ⟨K + 2, by omega⟩, ⟨K + 3, by omega⟩, ⟨K + s + i.1, by omega⟩] :
              List (Fin (K + s + 48))).Nodup := by
          apply nodup_of_val_pairwise_lt; simp; omega
        rw [List.sum_toFinset _ hnd]
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
        have hP0 : D₀ ⟨K, by omega⟩ = pVal 0 := by simpa using hD0_P 0 (by omega)
        rw [hDA, hP0, hD0_P 1 (by omega), hD0_P 2 (by omega),
          hD0_P 3 (by omega), hD0_H i.1 hi48]
        calc
          (src i + pVal 0 + pVal 1 + pVal 2 + pVal 3) +
              (pVal 0 + (pVal 1 + (pVal 2 + (pVal 3 + 0))))
              = src i + ((pVal 0 + pVal 1 + pVal 2 + pVal 3) +
                (pVal 0 + pVal 1 + pVal 2 + pVal 3)) := by ring
          _ = src i := by rw [charTwo_add_self_zmod2_alg, add_zero]
    · simp only [hi48, ↓reduceDIte]
      by_cases hiB : i.1 < K - 6
      · simp only [hiB, ↓reduceDIte]
        have hnd : ([⟨i.1, by omega⟩, ⟨K - 6, by omega⟩, ⟨K - 5, by omega⟩,
            ⟨K - 4, by omega⟩, ⟨K - 3, by omega⟩] : List (Fin (K + s + 48))).Nodup := by
          apply nodup_of_val_pairwise_lt; simp; omega
        rw [List.sum_toFinset _ hnd]
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
        rw [hD0_B i.1 ⟨by omega, i.2⟩, hD0_B (K - 6) ⟨by omega, by omega⟩,
          hD0_B (K - 5) ⟨by omega, by omega⟩, hD0_B (K - 4) ⟨by omega, by omega⟩,
          hD0_B (K - 3) ⟨by omega, by omega⟩]
        have hbi : bVal i.1 = src i +
            (S_tail + src ⟨K - 6, by omega⟩) + (S_tail + src ⟨K - 5, by omega⟩) +
            (S_tail + src ⟨K - 4, by omega⟩) + (S_tail + src ⟨K - 3, by omega⟩) := by
          have hnotT : ¬ (K - 6 ≤ i.1 ∧ i.1 < K) := by omega
          have hcondB : 48 ≤ i.1 ∧ i.1 < K - 6 := ⟨by omega, hiB⟩
          simp only [bVal, hnotT, hcondB, and_self, ↓reduceDIte]
        have hb6 : bVal (K - 6) = S_tail + src ⟨K - 6, by omega⟩ := by
          have h : K - 6 ≤ K - 6 ∧ K - 6 < K := by omega
          simp only [bVal, h, and_self, ↓reduceDIte]
        have hb5 : bVal (K - 5) = S_tail + src ⟨K - 5, by omega⟩ := by
          have h : K - 6 ≤ K - 5 ∧ K - 5 < K := by omega
          simp only [bVal, h, and_self, ↓reduceDIte]
        have hb4 : bVal (K - 4) = S_tail + src ⟨K - 4, by omega⟩ := by
          have h : K - 6 ≤ K - 4 ∧ K - 4 < K := by omega
          simp only [bVal, h, and_self, ↓reduceDIte]
        have hb3 : bVal (K - 3) = S_tail + src ⟨K - 3, by omega⟩ := by
          have h : K - 6 ≤ K - 3 ∧ K - 3 < K := by omega
          simp only [bVal, h, and_self, ↓reduceDIte]
        rw [hbi, hb6, hb5, hb4, hb3]
        set tail4 := (S_tail + src ⟨K - 6, by omega⟩) + (S_tail + src ⟨K - 5, by omega⟩) +
          (S_tail + src ⟨K - 4, by omega⟩) + (S_tail + src ⟨K - 3, by omega⟩)
        calc
          src i + (S_tail + src ⟨K - 6, by omega⟩) + (S_tail + src ⟨K - 5, by omega⟩) +
              (S_tail + src ⟨K - 4, by omega⟩) + (S_tail + src ⟨K - 3, by omega⟩) +
              ((S_tail + src ⟨K - 6, by omega⟩) +
                ((S_tail + src ⟨K - 5, by omega⟩) +
                  ((S_tail + src ⟨K - 4, by omega⟩) + (S_tail + src ⟨K - 3, by omega⟩))))
              = src i + (tail4 + tail4) := by dsimp [tail4]; ring
          _ = src i := by rw [charTwo_add_self_zmod2_alg, add_zero]
      · have hiK : i.1 < K := i.2
        simp only [hiB, hiK, ↓reduceDIte]
        have hmem : (⟨i.1, by omega⟩ : Fin (K + s + 48)) ∈ pcExplicitTailFinset (s := s) hK :=
          (mem_pcExplicitTailFinset_iff hK _).mpr ⟨by dsimp; omega, i.2⟩
        rw [Finset.sum_erase_eq_sub hmem]
        have hsum6 :
            (∑ c ∈ pcExplicitTailFinset (s := s) hK, D₀ c) = S_tail := by
          dsimp [pcExplicitTailFinset]
          rw [List.sum_toFinset _ (pcExplicitTailFinset_nodup hK)]
          simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
          have hb_t : ∀ q : ℕ, (hq : K - 6 ≤ q ∧ q < K) →
              D₀ ⟨q, by omega⟩ = S_tail + src ⟨q, hq.2⟩ := by
            intro q hq
            rw [hD0_B q ⟨by omega, hq.2⟩]
            simp only [bVal, hq, and_self, ↓reduceDIte]
          rw [hb_t (K - 6) ⟨by omega, by omega⟩, hb_t (K - 5) ⟨by omega, by omega⟩,
            hb_t (K - 4) ⟨by omega, by omega⟩, hb_t (K - 3) ⟨by omega, by omega⟩,
            hb_t (K - 2) ⟨by omega, by omega⟩, hb_t (K - 1) ⟨by omega, by omega⟩]
          have hS_exp : S_tail =
              src ⟨K - 6, by omega⟩ + src ⟨K - 5, by omega⟩ + src ⟨K - 4, by omega⟩ +
              src ⟨K - 3, by omega⟩ + src ⟨K - 2, by omega⟩ + src ⟨K - 1, by omega⟩ := by
            dsimp [S_tail]
            rw [Fin.sum_univ_six]
            dsimp
            have e1 : (⟨K - 6 + 1, by omega⟩ : Fin K) = ⟨K - 5, by omega⟩ := Fin.ext (by dsimp; omega)
            have e2 : (⟨K - 6 + 2, by omega⟩ : Fin K) = ⟨K - 4, by omega⟩ := Fin.ext (by dsimp; omega)
            have e3 : (⟨K - 6 + 3, by omega⟩ : Fin K) = ⟨K - 3, by omega⟩ := Fin.ext (by dsimp; omega)
            have e4 : (⟨K - 6 + 4, by omega⟩ : Fin K) = ⟨K - 2, by omega⟩ := Fin.ext (by dsimp; omega)
            have e5 : (⟨K - 6 + 5, by omega⟩ : Fin K) = ⟨K - 1, by omega⟩ := Fin.ext (by dsimp; omega)
            rw [e1, e2, e3, e4, e5]
          calc
            (S_tail + src ⟨K - 6, by omega⟩) +
              ((S_tail + src ⟨K - 5, by omega⟩) +
                ((S_tail + src ⟨K - 4, by omega⟩) +
                  ((S_tail + src ⟨K - 3, by omega⟩) +
                    ((S_tail + src ⟨K - 2, by omega⟩) + (S_tail + src ⟨K - 1, by omega⟩)))))
                = (S_tail + S_tail) + (S_tail + S_tail) + (S_tail + S_tail) +
                  (src ⟨K - 6, by omega⟩ + src ⟨K - 5, by omega⟩ + src ⟨K - 4, by omega⟩ +
                    src ⟨K - 3, by omega⟩ + src ⟨K - 2, by omega⟩ + src ⟨K - 1, by omega⟩) := by ring
            _ = S_tail := by
              simp [charTwo_add_self_zmod2_alg, ← hS_exp]
        have hDi : D₀ ⟨i.1, by omega⟩ = S_tail + src i := by
          rw [hD0_B i.1 ⟨by omega, i.2⟩]
          dsimp [bVal]
          have hcond : K - 6 ≤ i.1 ∧ i.1 < K := ⟨by omega, i.2⟩
          simp [hcond]
        rw [hsum6, hDi, sub_eq_add_neg, charTwo_neg_eq_self_zmod2_alg]
        calc
          S_tail + (S_tail + src i) = (S_tail + S_tail) + src i := by ring
          _ = src i := by rw [charTwo_add_self_zmod2_alg, zero_add]
  -- Solve heavy pencil (A + θ B) (D₀ + G₀ v) = 0 via (A * G₀, B * G₀) = (0, 1) and θ ≠ 0
  have hθ_ne : θ ≠ 0 := theta_ne_zero_of_irreducible_deg64 hp hp_deg θ hθ
  set v : Fin 48 → L := -(θ⁻¹ • (A.map φ + θ • B.map φ).mulVec D₀)
  set D : Fin (K + s + 48) → L := D₀ + (G₀.map φ).mulVec v
  have hker_v :=
    (pc_sparse_kernel_iff_exists_free_vec H_pre pktRow (pcExplicitSchedule K 0) G₀ hbasis0
      ((G₀.map φ).mulVec v)).mpr ⟨v, rfl⟩
  have hD_valid : IsPcValidIntermediate H_pre A B pktRow θ src D := by
    refine ⟨?_, ?_, ?_⟩
    · rw [Matrix.mulVec_add, hD0_pre, hker_v.1, add_zero]
    · rw [Matrix.mulVec_add]
      have hmulG :
          (A.map φ + θ • B.map φ).mulVec ((G₀.map φ).mulVec v) =
            θ • v := by
        have hAG_map : (A.map φ) * (G₀.map φ) = (A * G₀).map φ := by
          ext r k; simp [Matrix.mul_apply]
        have hBG_map : (B.map φ) * (G₀.map φ) = (B * G₀).map φ := by
          ext r k; simp [Matrix.mul_apply]
        rw [Matrix.mulVec_mulVec, Matrix.add_mul, Matrix.smul_mul,
          hAG_map, hBG_map, hAG0, hBG0]
        ext r
        simp [Matrix.mulVec, dotProduct, Matrix.one_apply]
      rw [hmulG]
      dsimp [v]
      rw [smul_neg, smul_smul, mul_inv_cancel₀ hθ_ne, one_smul, add_neg_cancel]
    · intro i
      have hlin :
          pcPacketEval (pktRow i.1) D =
            pcPacketEval (pktRow i.1) D₀ + pcPacketEval (pktRow i.1) ((G₀.map φ).mulVec v) := by
        simp [D, pcPacketEval, mul_add, Finset.sum_add_distrib]
      have hsched0 : pcExplicitSchedule K 0 i = i.1 := by simp [pcExplicitSchedule]
      have hv0 := hker_v.2 i
      rw [hsched0] at hv0
      rw [hlin, hD0_sys i, hv0, add_zero]
  refine ⟨D, hD_valid, ?_⟩
  intro D' hD'_valid
  have hminor0 :
      ∃ g : Fin 48 → Fin 48,
        ((((A * G₀).map Polynomial.C +
          (Polynomial.X : (ZMod 2)[X]) • (B * G₀).map Polynomial.C).submatrix g id).det) ≠ 0 :=
    ⟨id, by simpa using hdet0⟩
  have hrec0 :=
    (pc_two_stage_unique_recovery_iff (le_refl 48) H_pre A B pktRow (pcExplicitSchedule K 0)
      G₀ hbasis0 hp hp_deg θ hθ).2 hminor0 src src D' D hD'_valid hD_valid
      (fun j => by
        have hj0 : pcExplicitSchedule K 0 j = j.1 := by simp [pcExplicitSchedule]
        rw [hj0, hD'_valid.2.2 j, hD_valid.2.2 j])
  exact hrec0.1

/-! ### Three Concrete Compared `PC6` & `PC5` Repair-Pencil Rank & Block-Recovery Theorems -/

theorem pc6_k1024_latin67_repair_pencil_rank_and_recovery :
    ∃ (H_pre : Matrix (Fin 72) (Fin (1024 + 72 + 48)) (ZMod 2))
      (R_A₀ R_A₁ R_A₂ R_B₀ R_B₁ R_B₂ : Matrix (Fin 48) (Fin 67) (ZMod 2))
      (r₀ r₁ : Fin (1024 + 72 + 48) → Fin 67)
      (pktRow : ℕ → Fin (1024 + 72 + 48) → ZMod 2),
      let A := pcLatinHeavyMatrix R_A₀ R_A₁ R_A₂ r₀ r₁
      let B := pcLatinHeavyMatrix R_B₀ R_B₁ R_B₂ r₀ r₁
      Function.Injective (fun c => (r₀ c, r₁ c)) ∧
      (R_A₀ ≠ 0 ∧ R_A₁ ≠ 0 ∧ R_A₂ ≠ 0 ∧ R_B₀ ≠ 0 ∧ R_B₁ ≠ 0 ∧ R_B₂ ≠ 0) ∧
      (∀ p : Fin 72, pcRowSupportCard (H_pre p) = 3) ∧
      (∀ c : Fin (1024 + 72 + 48), pcRowSupportCard (fun p : Fin 72 => H_pre p c) ≤ 2) ∧
      Function.Injective (fun id : Fin (1024 + 48) => pktRow id.1) ∧
      (∀ id < 1024 + 48, 5 ≤ pcRowSupportCard (pktRow id) ∧ pcRowSupportCard (pktRow id) ≤ 6) ∧
      (∃ id < 1024, pcRowSupportCard (pktRow id) = 6) ∧
      (∃ id < 1024, pcRowSupportCard (pktRow id) = 5) ∧
      (∀ r ≤ 48,
        let pktId : Fin 1024 → ℕ := fun i => if i.1 < r then 1024 + i.1 else i.1
        Function.Injective pktId ∧
        ∃ G_free : Matrix (Fin (1024 + 72 + 48)) (Fin 48) (ZMod 2),
          IsPcBinaryNullspaceBasis H_pre pktRow pktId G_free ∧
          ((A * G_free).map Polynomial.C +
            (Polynomial.X : (ZMod 2)[X]) • (B * G_free).map Polynomial.C).det ≠ 0 ∧
          (r = 48 →
            (∃ u : Fin 48 → ZMod 2, u ≠ 0 ∧ (A * G_free).mulVec u = 0) ∧
            (∃ v : Fin 48 → ZMod 2, v ≠ 0 ∧ (B * G_free).mulVec v = 0))) ∧
      (∀ {L : Type*} [Field L] [Algebra (ZMod 2) L]
        {p : (ZMod 2)[X]} (_ : Irreducible p) (_ : p.natDegree = 64)
        (θ : L) (_ : Polynomial.aeval θ p = 0),
        (∀ src : Fin 1024 → L, ∃! D : Fin (1024 + 72 + 48) → L,
          IsPcValidIntermediate H_pre A B pktRow θ src D) ∧
        (∀ r ≤ 48,
          let pktId : Fin 1024 → ℕ := fun i => if i.1 < r then 1024 + i.1 else i.1
          ∀ (src₁ src₂ : Fin 1024 → L) (D₁ D₂ : Fin (1024 + 72 + 48) → L),
            IsPcValidIntermediate H_pre A B pktRow θ src₁ D₁ →
            IsPcValidIntermediate H_pre A B pktRow θ src₂ D₂ →
            (∀ j : Fin 1024,
              pcPacketEval (pktRow (pktId j)) D₁ = pcPacketEval (pktRow (pktId j)) D₂) →
            D₁ = D₂ ∧ src₁ = src₂)) := by
  have hK : 54 ≤ 1024 := by decide
  have hs : 5 ≤ 72 := by decide
  have hsK : 72 + 49 ≤ 1024 := by decide
  have hm : 50 ≤ 67 := by decide
  have hcap : 1024 - 48 + 72 ≤ (67 - 2) * 67 := by decide
  let coords := pcExplicitLatinCoords (K := 1024) (s := 72) hm hcap
  have hAB := pcExplicitLatin_isHeavyPair (K := 1024) (s := 72) hK hm hcap
  refine ⟨pcExplicitPrecode hsK,
    pcExplicitRA0 67, pcExplicitRA1 67, pcExplicitRA2 67,
    pcExplicitRB0 67, pcExplicitRB1 67, pcExplicitRB2 67,
    fun c => (coords c).1, fun c => (coords c).2,
    pcExplicitPktRow hK hs true, ?_⟩
  refine ⟨pcExplicitLatinCoords_injective hm hcap,
    pcExplicitBuckets_ne_zero hm,
    pcExplicitPrecode_row_weight hsK,
    pcExplicitPrecode_col_weight hsK,
    pcExplicitPktRow_injective hK hs true,
    ?_, ?_, ?_, ?_, ?_⟩
  · intro id hid
    rw [pcExplicitPktRow_card]
    split_ifs <;> omega
  · refine ⟨0, by decide, ?_⟩
    rw [pcExplicitPktRow_card]; decide
  · refine ⟨48, by decide, ?_⟩
    rw [pcExplicitPktRow_card]; decide
  · intro r hr
    refine ⟨pcExplicitSchedule_injective 1024 r, pcExplicitFreeBasis r,
      pcExplicitFreeBasis_isBasis hK hs hsK true r hr, ?_⟩
    rcases pcExplicitHeavy_pencil_det_and_coupling hK hAB r with ⟨hdet, hcoup, _⟩
    exact ⟨hdet, hcoup⟩
  · intro L _ _ p hp hp_deg θ hθ
    refine ⟨pcExplicit_existsUnique_encode hK hs hsK true hAB hp hp_deg θ hθ, ?_⟩
    intro r hr
    have hbasis := pcExplicitFreeBasis_isBasis hK hs hsK true r hr
    rcases pcExplicitHeavy_pencil_det_and_coupling hK hAB r with ⟨hdet, _, _⟩
    have hminor :
        ∃ g : Fin 48 → Fin 48,
          (((((pcLatinHeavyMatrix (pcExplicitRA0 67) (pcExplicitRA1 67) (pcExplicitRA2 67)
                (fun c => (coords c).1) (fun c => (coords c).2)) *
              pcExplicitFreeBasis r).map Polynomial.C +
            (Polynomial.X : (ZMod 2)[X]) •
              ((pcLatinHeavyMatrix (pcExplicitRB0 67) (pcExplicitRB1 67) (pcExplicitRB2 67)
                (fun c => (coords c).1) (fun c => (coords c).2)) *
              pcExplicitFreeBasis r).map Polynomial.C).submatrix g id).det) ≠ 0 :=
      ⟨id, by simpa using hdet⟩
    exact (pc_two_stage_unique_recovery_iff (le_refl 48) _ _ _ _
      (pcExplicitSchedule 1024 r) (pcExplicitFreeBasis r) hbasis hp hp_deg θ hθ).2 hminor

theorem pc5_k4096_latin87_repair_pencil_rank_and_recovery :
    ∃ (H_pre : Matrix (Fin 355) (Fin (4096 + 355 + 48)) (ZMod 2))
      (R_A₀ R_A₁ R_A₂ R_B₀ R_B₁ R_B₂ : Matrix (Fin 48) (Fin 87) (ZMod 2))
      (r₀ r₁ : Fin (4096 + 355 + 48) → Fin 87)
      (pktRow : ℕ → Fin (4096 + 355 + 48) → ZMod 2),
      let A := pcLatinHeavyMatrix R_A₀ R_A₁ R_A₂ r₀ r₁
      let B := pcLatinHeavyMatrix R_B₀ R_B₁ R_B₂ r₀ r₁
      Function.Injective (fun c => (r₀ c, r₁ c)) ∧
      (R_A₀ ≠ 0 ∧ R_A₁ ≠ 0 ∧ R_A₂ ≠ 0 ∧ R_B₀ ≠ 0 ∧ R_B₁ ≠ 0 ∧ R_B₂ ≠ 0) ∧
      (∀ p : Fin 355, pcRowSupportCard (H_pre p) = 3) ∧
      (∀ c : Fin (4096 + 355 + 48), pcRowSupportCard (fun p : Fin 355 => H_pre p c) ≤ 2) ∧
      Function.Injective (fun id : Fin (4096 + 48) => pktRow id.1) ∧
      (∀ id < 4096 + 48, pcRowSupportCard (pktRow id) = 5) ∧
      (∀ r ≤ 48,
        let pktId : Fin 4096 → ℕ := fun i => if i.1 < r then 4096 + i.1 else i.1
        Function.Injective pktId ∧
        ∃ G_free : Matrix (Fin (4096 + 355 + 48)) (Fin 48) (ZMod 2),
          IsPcBinaryNullspaceBasis H_pre pktRow pktId G_free ∧
          ((A * G_free).map Polynomial.C +
            (Polynomial.X : (ZMod 2)[X]) • (B * G_free).map Polynomial.C).det ≠ 0 ∧
          (r = 48 →
            (∃ u : Fin 48 → ZMod 2, u ≠ 0 ∧ (A * G_free).mulVec u = 0) ∧
            (∃ v : Fin 48 → ZMod 2, v ≠ 0 ∧ (B * G_free).mulVec v = 0))) ∧
      (∀ {L : Type*} [Field L] [Algebra (ZMod 2) L]
        {p : (ZMod 2)[X]} (_ : Irreducible p) (_ : p.natDegree = 64)
        (θ : L) (_ : Polynomial.aeval θ p = 0),
        (∀ src : Fin 4096 → L, ∃! D : Fin (4096 + 355 + 48) → L,
          IsPcValidIntermediate H_pre A B pktRow θ src D) ∧
        (∀ r ≤ 48,
          let pktId : Fin 4096 → ℕ := fun i => if i.1 < r then 4096 + i.1 else i.1
          ∀ (src₁ src₂ : Fin 4096 → L) (D₁ D₂ : Fin (4096 + 355 + 48) → L),
            IsPcValidIntermediate H_pre A B pktRow θ src₁ D₁ →
            IsPcValidIntermediate H_pre A B pktRow θ src₂ D₂ →
            (∀ j : Fin 4096,
              pcPacketEval (pktRow (pktId j)) D₁ = pcPacketEval (pktRow (pktId j)) D₂) →
            D₁ = D₂ ∧ src₁ = src₂)) := by
  have hK : 54 ≤ 4096 := by decide
  have hs : 5 ≤ 355 := by decide
  have hsK : 355 + 49 ≤ 4096 := by decide
  have hm : 50 ≤ 87 := by decide
  have hcap : 4096 - 48 + 355 ≤ (87 - 2) * 87 := by decide
  let coords := pcExplicitLatinCoords (K := 4096) (s := 355) hm hcap
  have hAB := pcExplicitLatin_isHeavyPair (K := 4096) (s := 355) hK hm hcap
  refine ⟨pcExplicitPrecode hsK,
    pcExplicitRA0 87, pcExplicitRA1 87, pcExplicitRA2 87,
    pcExplicitRB0 87, pcExplicitRB1 87, pcExplicitRB2 87,
    fun c => (coords c).1, fun c => (coords c).2,
    pcExplicitPktRow hK hs false, ?_⟩
  refine ⟨pcExplicitLatinCoords_injective hm hcap,
    pcExplicitBuckets_ne_zero hm,
    pcExplicitPrecode_row_weight hsK,
    pcExplicitPrecode_col_weight hsK,
    pcExplicitPktRow_injective hK hs false,
    ?_, ?_, ?_⟩
  · intro id _
    rw [pcExplicitPktRow_card]
    simp only [Bool.false_eq_true, ↓reduceIte]
    split_ifs <;> rfl
  · intro r hr
    refine ⟨pcExplicitSchedule_injective 4096 r, pcExplicitFreeBasis r,
      pcExplicitFreeBasis_isBasis hK hs hsK false r hr, ?_⟩
    rcases pcExplicitHeavy_pencil_det_and_coupling hK hAB r with ⟨hdet, hcoup, _⟩
    exact ⟨hdet, hcoup⟩
  · intro L _ _ p hp hp_deg θ hθ
    refine ⟨pcExplicit_existsUnique_encode hK hs hsK false hAB hp hp_deg θ hθ, ?_⟩
    intro r hr
    have hbasis := pcExplicitFreeBasis_isBasis hK hs hsK false r hr
    rcases pcExplicitHeavy_pencil_det_and_coupling hK hAB r with ⟨hdet, _, _⟩
    have hminor :
        ∃ g : Fin 48 → Fin 48,
          (((((pcLatinHeavyMatrix (pcExplicitRA0 87) (pcExplicitRA1 87) (pcExplicitRA2 87)
                (fun c => (coords c).1) (fun c => (coords c).2)) *
              pcExplicitFreeBasis r).map Polynomial.C +
            (Polynomial.X : (ZMod 2)[X]) •
              ((pcLatinHeavyMatrix (pcExplicitRB0 87) (pcExplicitRB1 87) (pcExplicitRB2 87)
                (fun c => (coords c).1) (fun c => (coords c).2)) *
              pcExplicitFreeBasis r).map Polynomial.C).submatrix g id).det) ≠ 0 :=
      ⟨id, by simpa using hdet⟩
    exact (pc_two_stage_unique_recovery_iff (le_refl 48) _ _ _ _
      (pcExplicitSchedule 4096 r) (pcExplicitFreeBasis r) hbasis hp hp_deg θ hθ).2 hminor

theorem pc5_k16384_triple80_repair_pencil_rank_and_recovery :
    ∃ (H_pre : Matrix (Fin 1622) (Fin (16384 + 1622 + 48)) (ZMod 2))
      (R_A₀ R_A₁ R_A₂ R_B₀ R_B₁ R_B₂ : Matrix (Fin 48) (Fin 80) (ZMod 2))
      (r₀ r₁ r₂ : Fin (16384 + 1622 + 48) → Fin 80)
      (pktRow : ℕ → Fin (16384 + 1622 + 48) → ZMod 2),
      let A := pcTripleHeavyMatrix R_A₀ R_A₁ R_A₂ r₀ r₁ r₂
      let B := pcTripleHeavyMatrix R_B₀ R_B₁ R_B₂ r₀ r₁ r₂
      Function.Injective (fun c => (r₀ c, r₁ c, r₂ c)) ∧
      (R_A₀ ≠ 0 ∧ R_A₁ ≠ 0 ∧ R_A₂ ≠ 0 ∧ R_B₀ ≠ 0 ∧ R_B₁ ≠ 0 ∧ R_B₂ ≠ 0) ∧
      (∀ p : Fin 1622, pcRowSupportCard (H_pre p) = 3) ∧
      (∀ c : Fin (16384 + 1622 + 48), pcRowSupportCard (fun p : Fin 1622 => H_pre p c) ≤ 2) ∧
      Function.Injective (fun id : Fin (16384 + 48) => pktRow id.1) ∧
      (∀ id < 16384 + 48, pcRowSupportCard (pktRow id) = 5) ∧
      (∀ r ≤ 48,
        let pktId : Fin 16384 → ℕ := fun i => if i.1 < r then 16384 + i.1 else i.1
        Function.Injective pktId ∧
        ∃ G_free : Matrix (Fin (16384 + 1622 + 48)) (Fin 48) (ZMod 2),
          IsPcBinaryNullspaceBasis H_pre pktRow pktId G_free ∧
          ((A * G_free).map Polynomial.C +
            (Polynomial.X : (ZMod 2)[X]) • (B * G_free).map Polynomial.C).det ≠ 0 ∧
          (r = 48 →
            (∃ u : Fin 48 → ZMod 2, u ≠ 0 ∧ (A * G_free).mulVec u = 0) ∧
            (∃ v : Fin 48 → ZMod 2, v ≠ 0 ∧ (B * G_free).mulVec v = 0))) ∧
      (∀ {L : Type*} [Field L] [Algebra (ZMod 2) L]
        {p : (ZMod 2)[X]} (_ : Irreducible p) (_ : p.natDegree = 64)
        (θ : L) (_ : Polynomial.aeval θ p = 0),
        (∀ src : Fin 16384 → L, ∃! D : Fin (16384 + 1622 + 48) → L,
          IsPcValidIntermediate H_pre A B pktRow θ src D) ∧
        (∀ r ≤ 48,
          let pktId : Fin 16384 → ℕ := fun i => if i.1 < r then 16384 + i.1 else i.1
          ∀ (src₁ src₂ : Fin 16384 → L) (D₁ D₂ : Fin (16384 + 1622 + 48) → L),
            IsPcValidIntermediate H_pre A B pktRow θ src₁ D₁ →
            IsPcValidIntermediate H_pre A B pktRow θ src₂ D₂ →
            (∀ j : Fin 16384,
              pcPacketEval (pktRow (pktId j)) D₁ = pcPacketEval (pktRow (pktId j)) D₂) →
            D₁ = D₂ ∧ src₁ = src₂)) := by
  have hK : 54 ≤ 16384 := by decide
  have hs : 5 ≤ 1622 := by decide
  have hsK : 1622 + 49 ≤ 16384 := by decide
  have hm : 50 ≤ 80 := by decide
  have hcap : 16384 - 48 + 1622 ≤ (80 - 2) * (80 * 80) := by decide
  let coords := pcExplicitTripleCoords (K := 16384) (s := 1622) hm hcap
  have hAB := pcExplicitTriple_isHeavyPair (K := 16384) (s := 1622) hK hm hcap
  refine ⟨pcExplicitPrecode hsK,
    pcExplicitRA0 80, pcExplicitRA1 80, pcExplicitRA2 80,
    pcExplicitRB0 80, pcExplicitRB1 80, pcExplicitRB2 80,
    fun c => (coords c).1, fun c => (coords c).2.1, fun c => (coords c).2.2,
    pcExplicitPktRow hK hs false, ?_⟩
  refine ⟨pcExplicitTripleCoords_injective hm hcap,
    pcExplicitBuckets_ne_zero hm,
    pcExplicitPrecode_row_weight hsK,
    pcExplicitPrecode_col_weight hsK,
    pcExplicitPktRow_injective hK hs false,
    ?_, ?_, ?_⟩
  · intro id _
    rw [pcExplicitPktRow_card]
    simp only [Bool.false_eq_true, ↓reduceIte]
    split_ifs <;> rfl
  · intro r hr
    refine ⟨pcExplicitSchedule_injective 16384 r, pcExplicitFreeBasis r,
      pcExplicitFreeBasis_isBasis hK hs hsK false r hr, ?_⟩
    rcases pcExplicitHeavy_pencil_det_and_coupling hK hAB r with ⟨hdet, hcoup, _⟩
    exact ⟨hdet, hcoup⟩
  · intro L _ _ p hp hp_deg θ hθ
    refine ⟨pcExplicit_existsUnique_encode hK hs hsK false hAB hp hp_deg θ hθ, ?_⟩
    intro r hr
    have hbasis := pcExplicitFreeBasis_isBasis hK hs hsK false r hr
    rcases pcExplicitHeavy_pencil_det_and_coupling hK hAB r with ⟨hdet, _, _⟩
    have hminor :
        ∃ g : Fin 48 → Fin 48,
          (((((pcTripleHeavyMatrix (pcExplicitRA0 80) (pcExplicitRA1 80) (pcExplicitRA2 80)
                (fun c => (coords c).1) (fun c => (coords c).2.1) (fun c => (coords c).2.2)) *
              pcExplicitFreeBasis r).map Polynomial.C +
            (Polynomial.X : (ZMod 2)[X]) •
              ((pcTripleHeavyMatrix (pcExplicitRB0 80) (pcExplicitRB1 80) (pcExplicitRB2 80)
                (fun c => (coords c).1) (fun c => (coords c).2.1) (fun c => (coords c).2.2)) *
              pcExplicitFreeBasis r).map Polynomial.C).submatrix g id).det) ≠ 0 :=
      ⟨id, by simpa using hdet⟩
    exact (pc_two_stage_unique_recovery_iff (le_refl 48) _ _ _ _
      (pcExplicitSchedule 16384 r) (pcExplicitFreeBasis r) hbasis hp hp_deg θ hθ).2 hminor

end ZModCommRingAlignment

end ServalV2Bounds
