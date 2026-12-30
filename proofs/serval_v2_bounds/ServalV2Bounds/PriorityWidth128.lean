module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Algebra.Group.Subgroup.Basic
public import Mathlib.Algebra.Polynomial.AlgebraMap
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Eval.Defs
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Option
public import Mathlib.Data.Fintype.Sum
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.FieldTheory.Finite.Basic
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.FieldTheory.Minpoly.Field
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Dimension.Finite
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.IntervalCases

public section

/-!
# Sharp Width-`128` 3-Row Byte Priority Code, Involution Upper Bound & Promoted `GF(2^32)` Tail Row

Formal zero-`sorry`, zero-`native_decide` proofs for Serval's 3-row `(2 ALL + 1 SCOPED)` priority
erasure coding architecture:
1. `priority_gf256_width128_admissible_minors_nonsingular`:
   Over any characteristic-`2` field `F` with additive subgroup `H ≤ F` and coset shift `τ ∉ H`
   (`z_j = (τ + y_j)⁻¹`, `HIGH = (1, z_j, z_j^2)`, `LOW = (1, z_j, 0)`), **every** square `k × k`
   repair-row vs erased-column minor (`k ∈ {0, 1, 2, 3}`) is nonsingular if and only if it is
   Hall-admissible (`IsPriorityHallAdmissible`), together with an explicit finite-field
   instantiation at `|F| = 256`, `|H| = 128` (`GF(256)` width `128`).
2. `priority_two_all_one_scoped_width_le_half_card`:
   Over **any** finite field `F` of cardinality `2^m` (`m ≥ 2`), **every** 3-row
   `(2 ALL + 1 SCOPED)` fixed-position linear code (`scopedThreeRowMatrix G isHigh`) with full
   Hall-admissible recovery across dynamic priority masks satisfies `n ≤ 2^(m - 1)` (proved via a
   fixed-point-free involution on `Fin (2^(m - 1) + 1)` over projective lines, making width `128`
   over `GF(256)` unconditionally sharp).
3. `promoted_gf32_scoped_tail_row_rank_increment`:
   Cleared-denominator degree bound (`deg P_w ≤ 3 < 4 ≤ deg minpoly_K τ`) proving that augmenting
   any base-field (`GF(2^8)`) repair matrix `M_prev` with a single promoted extension-field
   (`GF(2^32)`) scoped tail row (`promotedScopedRow`) has all denominators nonzero, pairs to a
   nonzero scalar against any base-field nullvector supported on `≤ 4` scoped unknowns with
   distinct coordinates, and strictly increments matrix rank (`M_aug.rank = M_L.rank + 1`).
-/

open scoped BigOperators Matrix Polynomial

namespace ServalV2Bounds

/-! ### Public Exposed Definitions (Identical to `Challenge.lean`) -/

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

/-! ### 1. Constructive Nonsingularity of the Width-`128` 3-Row Byte Priority Code -/

private lemma isPriorityHallAdmissible_iff {n k : ℕ}
    (isHigh : Fin n → Bool) (rowSel : Fin k → Fin 3) (colSel : Fin k → Fin n)
    (hrow_inj : Function.Injective rowSel) :
    IsPriorityHallAdmissible isHigh rowSel colSel ↔
      ((∃ i : Fin k, rowSel i = ⟨2, by decide⟩) → ∃ u : Fin k, isHigh (colSel u) = true) := by
  constructor
  · rintro ⟨σ, hσ⟩ ⟨i, hi⟩
    exact ⟨σ i, hσ i hi⟩
  · intro himp
    by_cases hex : ∃ i : Fin k, rowSel i = ⟨2, by decide⟩
    · rcases hex with ⟨i₀, hi₀⟩
      rcases himp ⟨i₀, hi₀⟩ with ⟨u₀, hu₀⟩
      refine ⟨Equiv.swap i₀ u₀, ?_⟩
      intro i hi
      have hii : i = i₀ := hrow_inj (hi.trans hi₀.symm)
      subst hii
      simpa using hu₀
    · refine ⟨Equiv.refl (Fin k), ?_⟩
      intro i hi
      exact False.elim (hex ⟨i, hi⟩)

private lemma charTwo_add_ne_zero_of_ne {F : Type*} [Field F] [CharP F 2] {a b : F}
    (hne : a ≠ b) : a + b ≠ 0 := by
  intro hsum
  apply hne
  have h2 : a + b + b = 0 + b := congrArg (· + b) hsum
  simpa [add_assoc, CharTwo.add_self_eq_zero] using h2

private lemma charTwo_sq_add_sq_ne_zero {F : Type*} [Field F] [CharP F 2] {a b : F}
    (hne : a ≠ b) : a ^ 2 + b ^ 2 ≠ 0 := by
  have h2 : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have hsq : (a + b) ^ 2 = a ^ 2 + b ^ 2 := by
    calc (a + b) ^ 2 = a ^ 2 + 2 * a * b + b ^ 2 := by ring
      _ = a ^ 2 + b ^ 2 := by rw [h2, zero_mul, zero_mul, add_zero]
  rw [← hsq]
  exact pow_ne_zero 2 (charTwo_add_ne_zero_of_ne hne)

private lemma coset_shift_add_ne_zero {F : Type*} [Field F] [CharP F 2]
    (H : AddSubgroup F) {τ y : F} (hτ : τ ∉ H) (hy : y ∈ H) :
    τ + y ≠ 0 := by
  intro hzero
  have hτ_eq : τ = y := by
    have h2 : τ + y + y = 0 + y := congrArg (· + y) hzero
    simpa [add_assoc, CharTwo.add_self_eq_zero] using h2
  exact hτ (hτ_eq ▸ hy)

private lemma priority_two_high_one_low_factor_ne_zero
    {F : Type*} [Field F] [CharP F 2]
    (H : AddSubgroup F) {τ : F} (hτ : τ ∉ H)
    {y₀ y₁ y₂ : F} (hy₀ : y₀ ∈ H) (hy₁ : y₁ ∈ H) (hy₂ : y₂ ∈ H) :
    let z₀ := priorityReciprocalNode τ y₀
    let z₁ := priorityReciprocalNode τ y₁
    let z₂ := priorityReciprocalNode τ y₂
    z₀ * z₁ + (z₀ + z₁) * z₂ ≠ 0 := by
  dsimp only [priorityReciprocalNode]
  set d₀ : F := τ + y₀
  set d₁ : F := τ + y₁
  set d₂ : F := τ + y₂
  have hd₀ : d₀ ≠ 0 := coset_shift_add_ne_zero H hτ hy₀
  have hd₁ : d₁ ≠ 0 := coset_shift_add_ne_zero H hτ hy₁
  have hd₂ : d₂ ≠ 0 := coset_shift_add_ne_zero H hτ hy₂
  intro hzero
  have hmul : (d₀ * d₁ * d₂) * (d₀⁻¹ * d₁⁻¹ + (d₀⁻¹ + d₁⁻¹) * d₂⁻¹) = 0 := by
    rw [hzero, mul_zero]
  have hclear : (d₀ * d₁ * d₂) * (d₀⁻¹ * d₁⁻¹ + (d₀⁻¹ + d₁⁻¹) * d₂⁻¹) = d₂ + d₁ + d₀ := by
    calc (d₀ * d₁ * d₂) * (d₀⁻¹ * d₁⁻¹ + (d₀⁻¹ + d₁⁻¹) * d₂⁻¹)
        = (d₀ * d₀⁻¹) * (d₁ * d₁⁻¹) * d₂ +
            (d₀ * d₀⁻¹) * d₁ * (d₂ * d₂⁻¹) +
            d₀ * (d₁ * d₁⁻¹) * (d₂ * d₂⁻¹) := by ring
      _ = d₂ + d₁ + d₀ := by
          rw [mul_inv_cancel₀ hd₀, mul_inv_cancel₀ hd₁, mul_inv_cancel₀ hd₂]
          ring
  rw [hclear] at hmul
  have hsum : d₂ + d₁ + d₀ = τ + (y₂ + y₁ + y₀) := by
    dsimp only [d₀, d₁, d₂]
    calc (τ + y₂) + (τ + y₁) + (τ + y₀)
        = (τ + τ) + τ + (y₂ + y₁ + y₀) := by ring
      _ = τ + (y₂ + y₁ + y₀) := by rw [CharTwo.add_self_eq_zero, zero_add]
  rw [hsum] at hmul
  exact coset_shift_add_ne_zero H hτ (H.add_mem (H.add_mem hy₂ hy₁) hy₀) hmul

private lemma fin2_exists_high_or {n : ℕ} (isHigh : Fin n → Bool) (colSel : Fin 2 → Fin n)
    (h : ∃ u : Fin 2, isHigh (colSel u) = true) :
    isHigh (colSel 0) = true ∨ isHigh (colSel 1) = true := by
  rcases h with ⟨⟨uv, huv⟩, hu⟩
  interval_cases uv
  · exact Or.inl hu
  · exact Or.inr hu

private lemma priority_general_admissible_minors_iff
    {F : Type*} [Field F] [CharP F 2] {n : ℕ}
    (H : AddSubgroup F) (τ : F) (hτ : τ ∉ H)
    (y : Fin n → F) (hy_inj : Function.Injective y) (hy_mem : ∀ j : Fin n, y j ∈ H)
    (isHigh : Fin n → Bool) (k : ℕ)
    (rowSel : Fin k → Fin 3) (colSel : Fin k → Fin n)
    (hrow_inj : Function.Injective rowSel) (hcol_inj : Function.Injective colSel) :
    ((priorityWidth128Generator τ y isHigh).submatrix rowSel colSel).det ≠ 0 ↔
      IsPriorityHallAdmissible isHigh rowSel colSel := by
  rw [isPriorityHallAdmissible_iff isHigh rowSel colSel hrow_inj]
  set G := priorityWidth128Generator τ y isHigh
  have hz_ne : ∀ j : Fin n, priorityReciprocalNode τ (y j) ≠ 0 :=
    fun j => inv_ne_zero (coset_shift_add_ne_zero H hτ (hy_mem j))
  have hz_inj : Function.Injective (fun j : Fin n => priorityReciprocalNode τ (y j)) := by
    intro j₁ j₂ heq
    dsimp only [priorityReciprocalNode] at heq
    have hd_eq : τ + y j₁ = τ + y j₂ := inv_inj.mp heq
    exact hy_inj (add_left_cancel hd_eq)
  constructor
  · intro hdet ⟨i₀, hi₀⟩
    by_contra hnone
    push Not at hnone
    have hrow_zero : ∀ u : Fin k, (G.submatrix rowSel colSel) i₀ u = 0 := by
      intro u
      have hfls : isHigh (colSel u) = false := by
        cases h : isHigh (colSel u)
        · rfl
        · exact False.elim (hnone u h)
      simp [G, priorityWidth128Generator, Matrix.submatrix_apply, hi₀, hfls]
    exact hdet (Matrix.det_eq_zero_of_row_eq_zero i₀ hrow_zero)
  · intro hHall
    have hk_le : k ≤ 3 := by
      have hcard := Fintype.card_le_of_injective rowSel hrow_inj
      simpa using hcard
    have h2zero : (2 : F) = 0 := CharP.cast_eq_zero F 2
    interval_cases k
    · simp
    · rw [Matrix.det_fin_one]
      rcases h0 : rowSel 0 with ⟨r0, hr0_lt⟩
      interval_cases r0
      · simp [G, priorityWidth128Generator, h0]
      · simpa [G, priorityWidth128Generator, h0] using hz_ne (colSel 0)
      · obtain ⟨u, hu⟩ := hHall ⟨0, h0⟩
        have hu0 : u = 0 := Fin.eq_zero u
        subst hu0
        simpa [G, priorityWidth128Generator, h0, hu] using pow_ne_zero 2 (hz_ne (colSel 0))
    · rw [Matrix.det_fin_two]
      have hc01 : colSel 0 ≠ colSel 1 := fun h =>
        (by norm_num : (0 : Fin 2) ≠ 1) (hcol_inj h)
      set z₀ := priorityReciprocalNode τ (y (colSel 0))
      set z₁ := priorityReciprocalNode τ (y (colSel 1))
      have hz0_ne : z₀ ≠ 0 := hz_ne (colSel 0)
      have hz1_ne : z₁ ≠ 0 := hz_ne (colSel 1)
      have hz01_ne : z₀ ≠ z₁ := fun h => hc01 (hz_inj h)
      have hsub10 : z₁ - z₀ ≠ 0 := sub_ne_zero.mpr hz01_ne.symm
      have hsub01 : z₀ - z₁ ≠ 0 := sub_ne_zero.mpr hz01_ne
      have hsq10 : z₁ ^ 2 - z₀ ^ 2 ≠ 0 := by
        simpa [CharTwo.sub_eq_add] using charTwo_sq_add_sq_ne_zero hz01_ne.symm
      have hsq01 : z₀ ^ 2 - z₁ ^ 2 ≠ 0 := by
        simpa [CharTwo.sub_eq_add] using charTwo_sq_add_sq_ne_zero hz01_ne
      rcases hr0 : rowSel 0 with ⟨r0, hr0_lt⟩
      rcases hr1 : rowSel 1 with ⟨r1, hr1_lt⟩
      interval_cases r0 <;> interval_cases r1
      · exact False.elim ((by norm_num : (0 : Fin 2) ≠ 1) (hrow_inj (hr0.trans hr1.symm)))
      · simpa [G, priorityWidth128Generator, hr0, hr1, z₀, z₁] using hsub10
      · have hor := fin2_exists_high_or isHigh colSel (hHall ⟨1, hr1⟩)
        cases h0 : isHigh (colSel 0) <;> cases h1 : isHigh (colSel 1)
        · rcases hor with h | h <;> simp [h0, h1] at h
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₁, pow_ne_zero 2 hz1_ne]
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, pow_ne_zero 2 hz0_ne]
        · simpa [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁] using hsq10
      · simpa [G, priorityWidth128Generator, hr0, hr1, z₀, z₁] using hsub01
      · exact False.elim ((by norm_num : (0 : Fin 2) ≠ 1) (hrow_inj (hr0.trans hr1.symm)))
      · have hor := fin2_exists_high_or isHigh colSel (hHall ⟨1, hr1⟩)
        cases h0 : isHigh (colSel 0) <;> cases h1 : isHigh (colSel 1)
        · rcases hor with h | h <;> simp [h0, h1] at h
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁,
            mul_ne_zero hz0_ne (pow_ne_zero 2 hz1_ne)]
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁,
            mul_ne_zero hz1_ne (pow_ne_zero 2 hz0_ne)]
        · have hfac : z₀ * z₁ ^ 2 - z₁ * z₀ ^ 2 = z₀ * z₁ * (z₁ - z₀) := by ring
          simpa [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁, hfac] using
            mul_ne_zero (mul_ne_zero hz0_ne hz1_ne) hsub10
      · have hor := fin2_exists_high_or isHigh colSel (hHall ⟨0, hr0⟩)
        cases h0 : isHigh (colSel 0) <;> cases h1 : isHigh (colSel 1)
        · rcases hor with h | h <;> simp [h0, h1] at h
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₁, pow_ne_zero 2 hz1_ne]
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, pow_ne_zero 2 hz0_ne]
        · simpa [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁] using hsq01
      · have hor := fin2_exists_high_or isHigh colSel (hHall ⟨0, hr0⟩)
        cases h0 : isHigh (colSel 0) <;> cases h1 : isHigh (colSel 1)
        · rcases hor with h | h <;> simp [h0, h1] at h
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁,
            mul_ne_zero (pow_ne_zero 2 hz1_ne) hz0_ne]
        · simp [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁,
            mul_ne_zero (pow_ne_zero 2 hz0_ne) hz1_ne]
        · have hfac : z₀ ^ 2 * z₁ - z₁ ^ 2 * z₀ = z₀ * z₁ * (z₀ - z₁) := by ring
          simpa [G, priorityWidth128Generator, hr0, hr1, h0, h1, z₀, z₁, hfac] using
            mul_ne_zero (mul_ne_zero hz0_ne hz1_ne) hsub01
      · exact False.elim ((by norm_num : (0 : Fin 2) ≠ 1) (hrow_inj (hr0.trans hr1.symm)))
    · let eRow : Equiv.Perm (Fin 3) :=
        Equiv.ofBijective rowSel (Finite.injective_iff_bijective.mp hrow_inj)
      have hsub_eq : G.submatrix rowSel colSel = (G.submatrix id colSel).submatrix eRow id := by
        ext i u
        rfl
      rw [hsub_eq, Matrix.det_permute]
      have hsign_ne : ∀ x : F, x ≠ 0 → ((Equiv.Perm.sign eRow : ℤ) : F) * x ≠ 0 := by
        intro x hx
        rcases Int.units_eq_one_or (Equiv.Perm.sign eRow) with hs | hs <;> simp [hs, hx]
      apply hsign_ne
      have hex2 : ∃ i : Fin 3, rowSel i = ⟨2, by decide⟩ :=
        ⟨eRow.symm ⟨2, by decide⟩, Equiv.apply_symm_apply eRow ⟨2, by decide⟩⟩
      obtain ⟨u_hi, hu_hi⟩ := hHall hex2
      set z₀ := priorityReciprocalNode τ (y (colSel 0))
      set z₁ := priorityReciprocalNode τ (y (colSel 1))
      set z₂ := priorityReciprocalNode τ (y (colSel 2))
      have hc01 : colSel 0 ≠ colSel 1 := fun h => (by norm_num : (0 : Fin 3) ≠ 1) (hcol_inj h)
      have hc02 : colSel 0 ≠ colSel 2 := fun h => (by norm_num : (0 : Fin 3) ≠ 2) (hcol_inj h)
      have hc12 : colSel 1 ≠ colSel 2 := fun h => (by norm_num : (1 : Fin 3) ≠ 2) (hcol_inj h)
      have hz0_ne : z₀ ≠ 0 := hz_ne (colSel 0)
      have hz1_ne : z₁ ≠ 0 := hz_ne (colSel 1)
      have hz2_ne : z₂ ≠ 0 := hz_ne (colSel 2)
      have hz01 : z₀ ≠ z₁ := fun h => hc01 (hz_inj h)
      have hz02 : z₀ ≠ z₂ := fun h => hc02 (hz_inj h)
      have hz12 : z₁ ≠ z₂ := fun h => hc12 (hz_inj h)
      cases hb0 : isHigh (colSel 0) <;>
        cases hb1 : isHigh (colSel 1) <;>
        cases hb2 : isHigh (colSel 2)
      · exfalso
        fin_cases u_hi
        · simp [hb0] at hu_hi
        · simp [hb1] at hu_hi
        · simp [hb2] at hu_hi
      · have hval : (G.submatrix id colSel).det = z₂ ^ 2 * (z₁ - z₀) := by
          rw [Matrix.det_fin_three]
          dsimp only [G, priorityWidth128Generator, Matrix.submatrix_apply, id_eq, Matrix.of_apply]
          simp only [hb0, hb1, hb2, Bool.false_eq_true, ↓reduceIte, z₀, z₁, z₂]
          ring
        rw [hval]
        exact mul_ne_zero (pow_ne_zero 2 hz2_ne) (sub_ne_zero.mpr hz01.symm)
      · have hval : (G.submatrix id colSel).det = z₁ ^ 2 * (z₀ - z₂) := by
          rw [Matrix.det_fin_three]
          dsimp only [G, priorityWidth128Generator, Matrix.submatrix_apply, id_eq, Matrix.of_apply]
          simp only [hb0, hb1, hb2, Bool.false_eq_true, ↓reduceIte, z₀, z₁, z₂]
          ring
        rw [hval]
        exact mul_ne_zero (pow_ne_zero 2 hz1_ne) (sub_ne_zero.mpr hz02)
      · have hval : (G.submatrix id colSel).det =
            (z₁ + z₂) * (z₁ * z₂ + (z₁ + z₂) * z₀) := by
          rw [Matrix.det_fin_three]
          dsimp only [G, priorityWidth128Generator, Matrix.submatrix_apply, id_eq, Matrix.of_apply]
          simp only [hb0, hb1, hb2, Bool.false_eq_true, ↓reduceIte, z₀, z₁, z₂, CharTwo.sub_eq_add]
          calc 1 * z₁ * z₂ ^ 2 + 1 * z₂ * z₁ ^ 2 + 1 * z₀ * z₂ ^ 2 + 1 * z₂ * 0 +
              1 * z₀ * z₁ ^ 2 + 1 * z₁ * 0
              = (z₁ + z₂) * (z₁ * z₂ + (z₁ + z₂) * z₀) - 2 * z₀ * z₁ * z₂ := by ring
            _ = (z₁ + z₂) * (z₁ * z₂ + (z₁ + z₂) * z₀) := by
                rw [h2zero, zero_mul, zero_mul, zero_mul, sub_zero]
        rw [hval]
        exact mul_ne_zero (charTwo_add_ne_zero_of_ne hz12)
          (priority_two_high_one_low_factor_ne_zero H hτ
            (hy_mem (colSel 1)) (hy_mem (colSel 2)) (hy_mem (colSel 0)))
      · have hval : (G.submatrix id colSel).det = z₀ ^ 2 * (z₂ - z₁) := by
          rw [Matrix.det_fin_three]
          dsimp only [G, priorityWidth128Generator, Matrix.submatrix_apply, id_eq, Matrix.of_apply]
          simp only [hb0, hb1, hb2, Bool.false_eq_true, ↓reduceIte, z₀, z₁, z₂]
          ring
        rw [hval]
        exact mul_ne_zero (pow_ne_zero 2 hz0_ne) (sub_ne_zero.mpr hz12.symm)
      · have hval : (G.submatrix id colSel).det =
            (z₀ + z₂) * (z₀ * z₂ + (z₀ + z₂) * z₁) := by
          rw [Matrix.det_fin_three]
          dsimp only [G, priorityWidth128Generator, Matrix.submatrix_apply, id_eq, Matrix.of_apply]
          simp only [hb0, hb1, hb2, Bool.false_eq_true, ↓reduceIte, z₀, z₁, z₂, CharTwo.sub_eq_add]
          calc 1 * z₁ * z₂ ^ 2 + 1 * z₂ * 0 + 1 * z₀ * z₂ ^ 2 + 1 * z₂ * z₀ ^ 2 +
              1 * z₀ * 0 + 1 * z₁ * z₀ ^ 2
              = (z₀ + z₂) * (z₀ * z₂ + (z₀ + z₂) * z₁) - 2 * z₀ * z₁ * z₂ := by ring
            _ = (z₀ + z₂) * (z₀ * z₂ + (z₀ + z₂) * z₁) := by
                rw [h2zero, zero_mul, zero_mul, zero_mul, sub_zero]
        rw [hval]
        exact mul_ne_zero (charTwo_add_ne_zero_of_ne hz02)
          (priority_two_high_one_low_factor_ne_zero H hτ
            (hy_mem (colSel 0)) (hy_mem (colSel 2)) (hy_mem (colSel 1)))
      · have hval : (G.submatrix id colSel).det =
            (z₀ + z₁) * (z₀ * z₁ + (z₀ + z₁) * z₂) := by
          rw [Matrix.det_fin_three]
          dsimp only [G, priorityWidth128Generator, Matrix.submatrix_apply, id_eq, Matrix.of_apply]
          simp only [hb0, hb1, hb2, Bool.false_eq_true, ↓reduceIte, z₀, z₁, z₂, CharTwo.sub_eq_add]
          calc 1 * z₁ * 0 + 1 * z₂ * z₁ ^ 2 + 1 * z₀ * 0 + 1 * z₂ * z₀ ^ 2 +
              1 * z₀ * z₁ ^ 2 + 1 * z₁ * z₀ ^ 2
              = (z₀ + z₁) * (z₀ * z₁ + (z₀ + z₁) * z₂) - 2 * z₀ * z₁ * z₂ := by ring
            _ = (z₀ + z₁) * (z₀ * z₁ + (z₀ + z₁) * z₂) := by
                rw [h2zero, zero_mul, zero_mul, zero_mul, sub_zero]
        rw [hval]
        exact mul_ne_zero (charTwo_add_ne_zero_of_ne hz01)
          (priority_two_high_one_low_factor_ne_zero H hτ
            (hy_mem (colSel 0)) (hy_mem (colSel 1)) (hy_mem (colSel 2)))
      · have hval : (G.submatrix id colSel).det =
            (z₁ - z₀) * (z₂ - z₀) * (z₂ - z₁) := by
          rw [Matrix.det_fin_three]
          dsimp only [G, priorityWidth128Generator, Matrix.submatrix_apply, id_eq, Matrix.of_apply]
          simp only [hb0, hb1, hb2, ↓reduceIte, z₀, z₁, z₂]
          ring
        rw [hval]
        exact mul_ne_zero
          (mul_ne_zero (sub_ne_zero.mpr hz01.symm) (sub_ne_zero.mpr hz02.symm))
          (sub_ne_zero.mpr hz12.symm)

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
  refine ⟨fun H τ hτ y hy_inj hy_mem isHigh k rowSel colSel hrow hcol =>
    priority_general_admissible_minors_iff H τ hτ y hy_inj hy_mem isHigh k rowSel colSel hrow hcol,
    ?_⟩
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let K : Type := GaloisField 2 8
  let _ : Fintype K := Fintype.ofFinite K
  have hcardK : Fintype.card K = 256 := by
    rw [Fintype.card_eq_nat_card, GaloisField.card 2 8 (by norm_num)]
    norm_num
  let U : Submodule (ZMod 2) K := Submodule.span (ZMod 2) ({(1 : K)} : Set K)
  obtain ⟨V, hCompl⟩ := Submodule.exists_isCompl U
  let H : AddSubgroup K := V.toAddSubgroup
  have h1_not_mem : (1 : K) ∉ H := by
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
  have hfinV : Module.finrank (ZMod 2) V = 7 := by omega
  let _ : Fintype V := Fintype.ofFinite V
  have hcardV : Fintype.card V = 128 := by
    rw [Fintype.card_eq_nat_card, Module.natCard_eq_pow_finrank (K := ZMod 2) (V := V),
      Nat.card_zmod 2, hfinV]
    norm_num
  have hcardH : Nat.card H = 128 := by
    change Nat.card V = 128
    rwa [← Fintype.card_eq_nat_card]
  let eV : Fin (Fintype.card V) ≃ V := (Fintype.equivFin V).symm
  let y : Fin 128 → K := fun j => (eV ⟨j.1, by omega⟩).1
  have hy_inj : Function.Injective y := by
    intro i j hij
    have heV_eq : eV ⟨i.1, by omega⟩ = eV ⟨j.1, by omega⟩ := Subtype.ext hij
    have hfin_eq := eV.injective heV_eq
    exact Fin.ext (Fin.mk.inj hfin_eq)
  have hyH : ∀ j : Fin 128, y j ∈ H := fun j => (eV ⟨j.1, by omega⟩).2
  refine ⟨K, inferInstance, inferInstance, inferInstance, H, 1, y,
    hcardK, hcardH, h1_not_mem, hy_inj, hyH, ?_⟩
  intro isHigh k rowSel colSel hrow hcol
  exact priority_general_admissible_minors_iff H 1 h1_not_mem y hy_inj hyH
    isHigh k rowSel colSel hrow hcol

/-! ### 2. Unconditional Width `≤ 2^(m - 1)` Upper Bound via Fixed-Point-Free Involution -/

private def detTwo {F : Type*} [Ring F] (u v : F × F) : F :=
  u.1 * v.2 - u.2 * v.1

private noncomputable def projLineOf {F : Type*} [Field F] [DecidableEq F]
    (v : F × F) : Option F :=
  if v.1 = 0 then none else some (v.2 / v.1)

private lemma projLineOf_eq_iff_detTwo_eq_zero
    {F : Type*} [Field F] [DecidableEq F] {u v : F × F}
    (hu : u ≠ (0, 0)) (hv : v ≠ (0, 0)) :
    projLineOf u = projLineOf v ↔ detTwo u v = 0 := by
  rcases u with ⟨a, b⟩
  rcases v with ⟨c, d⟩
  unfold projLineOf detTwo
  dsimp only
  by_cases ha : a = 0 <;> by_cases hc : c = 0
  · simp [ha, hc]
  · have hb : b ≠ 0 := fun hb0 => hu (Prod.ext ha hb0)
    simp [ha, hc, mul_ne_zero hb hc]
  · have hd : d ≠ 0 := fun hd0 => hv (Prod.ext hc hd0)
    simp [ha, hc, mul_ne_zero ha hd]
  · simp only [ha, hc, ↓reduceIte, Option.some.injEq]
    rw [div_eq_div_iff ha hc]
    constructor
    · intro h
      linear_combination -h
    · intro h
      linear_combination -h

private lemma even_card_of_fixed_point_free_involution
    {α : Type*} [DecidableEq α] (π : α → α)
    (hinv : ∀ x, π (π x) = x) (hne : ∀ x, π x ≠ x) :
    ∀ (k : ℕ) (s : Finset α), s.card = k → (∀ x ∈ s, π x ∈ s) → Even k := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro s hcard hclosed
    rcases s.eq_empty_or_nonempty with rfl | ⟨x, hx⟩
    · simp at hcard
      subst hcard
      exact ⟨0, rfl⟩
    · have hπx : π x ∈ s := hclosed x hx
      have hx_ne : x ≠ π x := (hne x).symm
      let s₁ := s.erase (π x)
      have hx_s₁ : x ∈ s₁ := Finset.mem_erase.mpr ⟨hx_ne, hx⟩
      let s₂ := s₁.erase x
      have hc₁ : s₁.card + 1 = s.card := Finset.card_erase_add_one hπx
      have hc₂ : s₂.card + 1 = s₁.card := Finset.card_erase_add_one hx_s₁
      have hlt : s₂.card < k := by omega
      have hclosed₂ : ∀ y ∈ s₂, π y ∈ s₂ := by
        intro y hy
        rcases Finset.mem_erase.mp hy with ⟨hy_ne_x, hy₁⟩
        rcases Finset.mem_erase.mp hy₁ with ⟨hy_ne_πx, hy_s⟩
        refine Finset.mem_erase.mpr ⟨?_, Finset.mem_erase.mpr ⟨?_, hclosed y hy_s⟩⟩
        · intro hπy_eq_x
          have : y = π x := by
            calc y = π (π y) := (hinv y).symm
              _ = π x := congrArg π hπy_eq_x
          exact hy_ne_πx this
        · intro hπy_eq_πx
          have : y = x := by
            calc y = π (π y) := (hinv y).symm
              _ = π (π x) := congrArg π hπy_eq_πx
              _ = x := hinv x
          exact hy_ne_x this
      have hev₂ : Even s₂.card := ih s₂.card hlt s₂ rfl hclosed₂
      have hk_eq : k = s₂.card + 2 := by omega
      rw [hk_eq]
      exact hev₂.add ⟨1, rfl⟩

private lemma charP_two_of_card_eq_two_pow
    {F : Type*} [Field F] [Fintype F] {m : ℕ} (hcard : Fintype.card F = 2 ^ m) :
    CharP F 2 := by
  let p := ringChar F
  have hchar_prime_or_zero := CharP.char_is_prime_or_zero F p
  have hp_ne_zero : p ≠ 0 := by
    intro hp0
    have hchar0 : CharP F 0 := hp0 ▸ inferInstanceAs (CharP F p)
    have : CharZero F := CharP.charP_to_charZero F
    let f : Fin (2 ^ m + 1) → F := fun i => (i.1 : F)
    have hf_inj : Function.Injective f := fun i j hij =>
      Fin.ext (Nat.cast_injective hij)
    have hle := Fintype.card_le_of_injective f hf_inj
    rw [Fintype.card_fin, hcard] at hle
    omega
  have hp_prime : Nat.Prime p := hchar_prime_or_zero.resolve_right hp_ne_zero
  have hsmul0 : p • (1 : F) = 0 := by
    rw [nsmul_one]
    exact CharP.cast_eq_zero F p
  have hdvd_p : addOrderOf (1 : F) ∣ p := addOrderOf_dvd_of_nsmul_eq_zero hsmul0
  have hord_ne_one : addOrderOf (1 : F) ≠ 1 := by
    intro h1
    have h1_dvd : addOrderOf (1 : F) ∣ 1 := by rw [h1]
    have h1_zero : (1 : ℕ) • (1 : F) = 0 := addOrderOf_dvd_iff_nsmul_eq_zero.mp h1_dvd
    rw [one_nsmul] at h1_zero
    exact one_ne_zero h1_zero
  have hord_eq_p : addOrderOf (1 : F) = p :=
    (Nat.dvd_prime hp_prime).mp hdvd_p |>.resolve_left hord_ne_one
  have hdvd_card : addOrderOf (1 : F) ∣ Fintype.card F := addOrderOf_dvd_card (x := (1 : F))
  rw [hord_eq_p, hcard] at hdvd_card
  have hp_dvd_two : p ∣ 2 := hp_prime.dvd_of_dvd_pow hdvd_card
  have hp_eq_two : p = 2 :=
    (Nat.dvd_prime Nat.prime_two).mp hp_dvd_two |>.resolve_left hp_prime.ne_one
  exact hp_eq_two ▸ inferInstanceAs (CharP F p)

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
  classical
  have hchar2 : CharP F 2 := charP_two_of_card_eq_two_pow hcard
  by_contra hgt
  push Not at hgt
  let n₀ : ℕ := 2 ^ (m - 1) + 1
  have hn₀_le : n₀ ≤ n := hgt
  have hn₀_ge3 : 3 ≤ n₀ := by
    have : 2 ≤ 2 ^ (m - 1) := by
      calc 2 = 2 ^ 1 := by norm_num
        _ ≤ 2 ^ (m - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
    omega
  let emb : Fin n₀ → Fin n := Fin.castLE hn₀_le
  have hemb_inj : Function.Injective emb := Fin.castLE_injective hn₀_le
  -- Step 1: Scoped row entries `c j = G 2 (emb j)` are all nonzero (`1 × 1` HIGH minor).
  have hc_ne : ∀ j : Fin n₀, G ⟨2, by decide⟩ (emb j) ≠ 0 := by
    intro j
    let rowSel : Fin 1 → Fin 3 := fun _ => ⟨2, by decide⟩
    let colSel : Fin 1 → Fin n := fun _ => emb j
    have hrow_inj : Function.Injective rowSel := fun a b _ => Subsingleton.elim a b
    have hcol_inj : Function.Injective colSel := fun a b _ => Subsingleton.elim a b
    have hadm : IsPriorityHallAdmissible (fun _ => true) rowSel colSel :=
      ⟨Equiv.refl (Fin 1), fun _ _ => rfl⟩
    have hdet := hHall (fun _ => true) 1 rowSel colSel hrow_inj hcol_inj hadm
    simpa [Matrix.det_fin_one, scopedThreeRowMatrix, rowSel, colSel] using hdet
  -- Normalize each column by `(G 2 (emb j))⁻¹` so row 2 becomes `1` on HIGH slots.
  let u : Fin n₀ → F × F := fun j =>
    let cinv := (G ⟨2, by decide⟩ (emb j))⁻¹
    (cinv * G ⟨0, by decide⟩ (emb j), cinv * G ⟨1, by decide⟩ (emb j))
  -- Step 2: `detTwo (u j) (u k) ≠ 0` for all `j ≠ k` (`2 × 2` ALL minor).
  have hdet2_ne : ∀ {j k : Fin n₀}, j ≠ k → detTwo (u j) (u k) ≠ 0 := by
    intro j k hjk
    let rowSel : Fin 2 → Fin 3 := fun t => if t.1 = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩
    let colSel : Fin 2 → Fin n := fun t => if t.1 = 0 then emb j else emb k
    have hrow_inj : Function.Injective rowSel := by
      intro a b hab
      fin_cases a <;> fin_cases b <;> simp [rowSel] at hab ⊢
    have hcol_inj : Function.Injective colSel := by
      intro a b hab
      fin_cases a <;> fin_cases b
      · rfl
      · exact False.elim (hjk (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hjk.symm (hemb_inj (by simpa [colSel] using hab)))
      · rfl
    have hadm : IsPriorityHallAdmissible (fun _ => false) rowSel colSel := by
      refine ⟨Equiv.refl (Fin 2), ?_⟩
      intro i hi
      fin_cases i <;> simp [rowSel] at hi
    have hdet := hHall (fun _ => false) 2 rowSel colSel hrow_inj hcol_inj hadm
    have hrel : detTwo (u j) (u k) =
        (G ⟨2, by decide⟩ (emb j))⁻¹ * (G ⟨2, by decide⟩ (emb k))⁻¹ *
          ((scopedThreeRowMatrix G (fun _ => false)).submatrix rowSel colSel).det := by
      rw [Matrix.det_fin_two]
      simp [scopedThreeRowMatrix, rowSel, colSel, detTwo, u]
      ring
    rw [hrel]
    exact mul_ne_zero (mul_ne_zero (inv_ne_zero (hc_ne j)) (inv_ne_zero (hc_ne k))) hdet
  have hu_ne : ∀ j : Fin n₀, u j ≠ (0, 0) := by
    intro j hj0
    let k : Fin n₀ := if j.1 = 0 then ⟨1, by omega⟩ else ⟨0, by omega⟩
    have hjk : j ≠ k := by
      intro h
      by_cases hjz : j.1 = 0
      · have : j.1 = 1 := by simpa [k, hjz] using congrArg Fin.val h
        omega
      · have : j.1 = 0 := by simpa [k, hjz] using congrArg Fin.val h
        exact hjz this
    apply hdet2_ne hjk
    simp [detTwo, hj0]
  have hu_sum_ne : ∀ {j k : Fin n₀}, j ≠ k → u j + u k ≠ (0, 0) := by
    intro j k hjk hsum
    have heq : u j = u k := by
      rcases h : u j with ⟨a, b⟩
      rcases hk : u k with ⟨c, d⟩
      rw [h, hk] at hsum
      have h1 : a + c = 0 := congrArg Prod.fst hsum
      have h2 : b + d = 0 := congrArg Prod.snd hsum
      refine Prod.ext ?_ ?_
      · by_contra hne1; exact charTwo_add_ne_zero_of_ne hne1 h1
      · by_contra hne2; exact charTwo_add_ne_zero_of_ne hne2 h2
    apply hdet2_ne hjk
    rw [heq]
    dsimp [detTwo]
    ring
  -- Step 3 (`2 HIGH + 1 LOW` `3 × 3` minor): `detTwo (u j + u k) (u l) ≠ 0` for distinct `j, k, l`.
  have h2hi1lo : ∀ {j k l : Fin n₀}, j ≠ k → j ≠ l → k ≠ l →
      detTwo (u j + u k) (u l) ≠ 0 := by
    intro j k l hjk hjl hkl
    let isHigh : Fin n → Bool := fun x => decide (x = emb j ∨ x = emb k)
    let rowSel : Fin 3 → Fin 3 := id
    let colSel : Fin 3 → Fin n := fun t =>
      if t.1 = 0 then emb j else if t.1 = 1 then emb k else emb l
    have hcol_inj : Function.Injective colSel := by
      intro a b hab
      fin_cases a <;> fin_cases b
      · rfl
      · exact False.elim (hjk (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hjl (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hjk.symm (hemb_inj (by simpa [colSel] using hab)))
      · rfl
      · exact False.elim (hkl (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hjl.symm (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hkl.symm (hemb_inj (by simpa [colSel] using hab)))
      · rfl
    have hj_hi : isHigh (emb j) = true := by simp [isHigh]
    have hk_hi : isHigh (emb k) = true := by simp [isHigh]
    have hl_lo : isHigh (emb l) = false := by
      simp only [isHigh, decide_eq_false_iff_not, not_or]
      exact ⟨fun h => hjl (hemb_inj h.symm), fun h => hkl (hemb_inj h.symm)⟩
    have hadm : IsPriorityHallAdmissible isHigh rowSel colSel := by
      refine ⟨Equiv.swap 0 2, ?_⟩
      intro i hi
      have hi2 : i = 2 := hi
      subst hi2
      simpa [colSel] using hj_hi
    have hdet := hHall isHigh 3 rowSel colSel Function.injective_id hcol_inj hadm
    have hrel : detTwo (u j + u k) (u l) =
        (G ⟨2, by decide⟩ (emb j))⁻¹ * (G ⟨2, by decide⟩ (emb k))⁻¹ *
          (G ⟨2, by decide⟩ (emb l))⁻¹ *
          ((scopedThreeRowMatrix G isHigh).submatrix rowSel colSel).det := by
      rw [Matrix.det_fin_three]
      simp only [scopedThreeRowMatrix, Matrix.submatrix_apply, rowSel, colSel, id_eq,
        Matrix.of_apply, detTwo, u, Prod.fst_add, Prod.snd_add,
        Fin.val_zero, Fin.val_one, Fin.val_two, OfNat.ofNat_ne_zero,
        Nat.one_ne_zero, Nat.reduceEqDiff, ↓reduceIte, hj_hi, hk_hi, hl_lo,
        Bool.false_eq_true, CharTwo.sub_eq_add]
      set cj := G ⟨2, by decide⟩ (emb j)
      set ck := G ⟨2, by decide⟩ (emb k)
      set cl := G ⟨2, by decide⟩ (emb l)
      set xj := G ⟨0, by decide⟩ (emb j)
      set yj := G ⟨1, by decide⟩ (emb j)
      set xk := G ⟨0, by decide⟩ (emb k)
      set yk := G ⟨1, by decide⟩ (emb k)
      set xl := G ⟨0, by decide⟩ (emb l)
      set yl := G ⟨1, by decide⟩ (emb l)
      have hcj : cj * cj⁻¹ = 1 := mul_inv_cancel₀ (hc_ne j)
      have hck : ck * ck⁻¹ = 1 := mul_inv_cancel₀ (hc_ne k)
      calc (cj⁻¹ * xj + ck⁻¹ * xk) * (cl⁻¹ * yl) + (cj⁻¹ * yj + ck⁻¹ * yk) * (cl⁻¹ * xl)
          = cj⁻¹ * (ck * ck⁻¹) * cl⁻¹ * (xj * yl + yj * xl) +
              (cj * cj⁻¹) * ck⁻¹ * cl⁻¹ * (xk * yl + yk * xl) := by
              rw [hcj, hck]; ring
        _ = cj⁻¹ * ck⁻¹ * cl⁻¹ *
              (xj * yk * 0 + xj * yl * ck + xk * yj * 0 +
                xk * yl * cj + xl * yj * ck + xl * yk * cj) := by ring
    rw [hrel]
    exact mul_ne_zero
      (mul_ne_zero (mul_ne_zero (inv_ne_zero (hc_ne j)) (inv_ne_zero (hc_ne k)))
        (inv_ne_zero (hc_ne l)))
      hdet
  -- Step 4 (`3 HIGH` `3 × 3` minor): `detTwo (u j + u k₁) (u j + u k₂) ≠ 0` for distinct `j, k₁, k₂`.
  have h3hi : ∀ {j k₁ k₂ : Fin n₀}, j ≠ k₁ → j ≠ k₂ → k₁ ≠ k₂ →
      detTwo (u j + u k₁) (u j + u k₂) ≠ 0 := by
    intro j k₁ k₂ hjk1 hjk2 hk12
    let rowSel : Fin 3 → Fin 3 := id
    let colSel : Fin 3 → Fin n := fun t =>
      if t.1 = 0 then emb j else if t.1 = 1 then emb k₁ else emb k₂
    have hcol_inj : Function.Injective colSel := by
      intro a b hab
      fin_cases a <;> fin_cases b
      · rfl
      · exact False.elim (hjk1 (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hjk2 (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hjk1.symm (hemb_inj (by simpa [colSel] using hab)))
      · rfl
      · exact False.elim (hk12 (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hjk2.symm (hemb_inj (by simpa [colSel] using hab)))
      · exact False.elim (hk12.symm (hemb_inj (by simpa [colSel] using hab)))
      · rfl
    have hadm : IsPriorityHallAdmissible (fun _ => true) rowSel colSel :=
      ⟨Equiv.refl (Fin 3), fun _ _ => rfl⟩
    have hdet := hHall (fun _ => true) 3 rowSel colSel Function.injective_id hcol_inj hadm
    have hrel : detTwo (u j + u k₁) (u j + u k₂) =
        (G ⟨2, by decide⟩ (emb j))⁻¹ * (G ⟨2, by decide⟩ (emb k₁))⁻¹ *
          (G ⟨2, by decide⟩ (emb k₂))⁻¹ *
          ((scopedThreeRowMatrix G (fun _ => true)).submatrix rowSel colSel).det := by
      rw [Matrix.det_fin_three]
      simp only [scopedThreeRowMatrix, Matrix.submatrix_apply, rowSel, colSel, id_eq,
        Matrix.of_apply, detTwo, u, Prod.fst_add, Prod.snd_add,
        Fin.val_zero, Fin.val_one, Fin.val_two, OfNat.ofNat_ne_zero,
        Nat.one_ne_zero, Nat.reduceEqDiff, ↓reduceIte, CharTwo.sub_eq_add]
      set cj := G ⟨2, by decide⟩ (emb j)
      set c1 := G ⟨2, by decide⟩ (emb k₁)
      set c2 := G ⟨2, by decide⟩ (emb k₂)
      set xj := G ⟨0, by decide⟩ (emb j)
      set yj := G ⟨1, by decide⟩ (emb j)
      set x1 := G ⟨0, by decide⟩ (emb k₁)
      set y1 := G ⟨1, by decide⟩ (emb k₁)
      set x2 := G ⟨0, by decide⟩ (emb k₂)
      set y2 := G ⟨1, by decide⟩ (emb k₂)
      have hcj : cj * cj⁻¹ = 1 := mul_inv_cancel₀ (hc_ne j)
      have hc1 : c1 * c1⁻¹ = 1 := mul_inv_cancel₀ (hc_ne k₁)
      have hc2 : c2 * c2⁻¹ = 1 := mul_inv_cancel₀ (hc_ne k₂)
      have h2xj : cj⁻¹ * xj * (cj⁻¹ * yj) + cj⁻¹ * yj * (cj⁻¹ * xj) = 0 := by
        have hcomm : cj⁻¹ * yj * (cj⁻¹ * xj) = cj⁻¹ * xj * (cj⁻¹ * yj) := by ring
        rw [hcomm, CharTwo.add_self_eq_zero]
      calc (cj⁻¹ * xj + c1⁻¹ * x1) * (cj⁻¹ * yj + c2⁻¹ * y2) +
            (cj⁻¹ * yj + c1⁻¹ * y1) * (cj⁻¹ * xj + c2⁻¹ * x2)
          = (cj⁻¹ * xj * (cj⁻¹ * yj) + cj⁻¹ * yj * (cj⁻¹ * xj)) +
              cj⁻¹ * c2⁻¹ * (c1 * c1⁻¹) * (xj * y2 + yj * x2) +
              cj⁻¹ * c1⁻¹ * (c2 * c2⁻¹) * (x1 * yj + y1 * xj) +
              (cj * cj⁻¹) * c1⁻¹ * c2⁻¹ * (x1 * y2 + y1 * x2) := by
              rw [hcj, hc1, hc2]; ring
        _ = cj⁻¹ * c1⁻¹ * c2⁻¹ *
              (xj * y1 * c2 + xj * y2 * c1 + x1 * yj * c2 +
                x1 * y2 * cj + x2 * yj * c1 + x2 * y1 * cj) := by
              rw [h2xj, zero_add]; ring
    rw [hrel]
    exact mul_ne_zero
      (mul_ne_zero (mul_ne_zero (inv_ne_zero (hc_ne j)) (inv_ne_zero (hc_ne k₁)))
        (inv_ne_zero (hc_ne k₂)))
      hdet
  -- Step 5: Projective-line partition `Option F = S ⊔ T` (`|S| = 2^(m-1) + 1`, `|T| = 2^(m-1)`).
  let α : Fin n₀ → Option F := fun j => projLineOf (u j)
  have hα_inj : Function.Injective α := by
    intro j k hjk_eq
    by_contra hne
    have h0 := (projLineOf_eq_iff_detTwo_eq_zero (hu_ne j) (hu_ne k)).mp hjk_eq
    exact hdet2_ne hne h0
  let S : Finset (Option F) := Finset.univ.image α
  let T : Finset (Option F) := Finset.univ \ S
  have hcard_opt : Fintype.card (Option F) = 2 ^ m + 1 := by
    rw [Fintype.card_option, hcard]
  have hcard_S : S.card = n₀ := by
    rw [Finset.card_image_of_injective _ hα_inj, Finset.card_univ, Fintype.card_fin]
  have hpow_split : 2 ^ m = 2 ^ (m - 1) + 2 ^ (m - 1) := by
    have hm1 : m = (m - 1) + 1 := by omega
    conv_lhs => rw [hm1, pow_succ]
    omega
  have hcard_T : T.card = 2 ^ (m - 1) := by
    have hsub : S ⊆ (Finset.univ : Finset (Option F)) := Finset.subset_univ S
    rw [Finset.card_sdiff_of_subset hsub, Finset.card_univ, hcard_opt, hcard_S]
    dsimp only [n₀]
    omega
  -- Every sum `projLineOf (u j + u k)` (`j ≠ k`) lands in `T`.
  have hsum_mem_T : ∀ {j k : Fin n₀}, j ≠ k → projLineOf (u j + u k) ∈ T := by
    intro j k hjk
    rw [Finset.mem_sdiff]
    refine ⟨Finset.mem_univ _, ?_⟩
    intro hmemS
    rcases Finset.mem_image.mp hmemS with ⟨l, _, hl_eq⟩
    have hdet0 : detTwo (u j + u k) (u l) = 0 :=
      (projLineOf_eq_iff_detTwo_eq_zero (hu_sum_ne hjk) (hu_ne l)).mp hl_eq.symm
    by_cases hlj : l = j
    · subst hlj
      have hlin : detTwo (u l + u k) (u l) = detTwo (u k) (u l) := by
        dsimp only [detTwo, Prod.fst_add, Prod.snd_add]
        ring
      rw [hlin] at hdet0
      exact hdet2_ne hjk.symm hdet0
    · by_cases hlk : l = k
      · subst hlk
        have hlin : detTwo (u j + u l) (u l) = detTwo (u j) (u l) := by
          dsimp only [detTwo, Prod.fst_add, Prod.snd_add]
          ring
        rw [hlin] at hdet0
        exact hdet2_ne hjk hdet0
      · exact h2hi1lo hjk (Ne.symm hlj) (Ne.symm hlk) hdet0
  -- For each `j`, `k ↦ projLineOf (u j + u k)` maps `{k // k ≠ j}` bijectively onto `T`.
  have hT_nonempty : T.Nonempty := by
    rw [← Finset.card_pos, hcard_T]
    exact Nat.pos_of_ne_zero (by positivity)
  obtain ⟨t₀, ht₀⟩ := hT_nonempty
  have hex_partner : ∀ j : Fin n₀,
      ∃ k : Fin n₀, k ≠ j ∧ projLineOf (u j + u k) = t₀ := by
    intro j
    let f : {k : Fin n₀ // k ≠ j} → {t : Option F // t ∈ T} :=
      fun k => ⟨projLineOf (u j + u k.1), hsum_mem_T k.2.symm⟩
    have hf_inj : Function.Injective f := by
      intro k₁ k₂ hfeq
      by_contra hkne
      have hval_ne : k₁.1 ≠ k₂.1 := fun h => hkne (Subtype.ext h)
      have hline_eq : projLineOf (u j + u k₁.1) = projLineOf (u j + u k₂.1) :=
        congrArg Subtype.val hfeq
      have hdet0 : detTwo (u j + u k₁.1) (u j + u k₂.1) = 0 :=
        (projLineOf_eq_iff_detTwo_eq_zero
          (hu_sum_ne k₁.2.symm) (hu_sum_ne k₂.2.symm)).mp hline_eq
      exact h3hi k₁.2.symm k₂.2.symm hval_ne hdet0
    have hcard_dom : Fintype.card {k : Fin n₀ // k ≠ j} = Fintype.card {t : Option F // t ∈ T} := by
      rw [Fintype.card_coe, hcard_T]
      have hc : Fintype.card {k : Fin n₀ // k ≠ j} =
          ((Finset.univ : Finset (Fin n₀)).erase j).card :=
        Fintype.card_of_subtype ((Finset.univ : Finset (Fin n₀)).erase j) (by
          intro x
          simp [Finset.mem_erase])
      rw [hc, Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin]
      dsimp only [n₀]
      omega
    have hf_surj : Function.Surjective f :=
      (Fintype.bijective_iff_injective_and_card f).mpr ⟨hf_inj, hcard_dom⟩ |>.2
    obtain ⟨⟨k, hkj⟩, hk_eq⟩ := hf_surj ⟨t₀, ht₀⟩
    exact ⟨k, hkj, congrArg Subtype.val hk_eq⟩
  -- Step 6: Fixed-point-free involution `π` on `Fin n₀` contradicts `n₀ = 2^(m-1) + 1` odd!
  let π : Fin n₀ → Fin n₀ := fun j => Classical.choose (hex_partner j)
  have hπ_ne : ∀ j : Fin n₀, π j ≠ j :=
    fun j => (Classical.choose_spec (hex_partner j)).1
  have hπ_line : ∀ j : Fin n₀, projLineOf (u j + u (π j)) = t₀ :=
    fun j => (Classical.choose_spec (hex_partner j)).2
  have hπ_inv : ∀ j : Fin n₀, π (π j) = j := by
    intro j
    let k := π j
    have hkj : k ≠ j := hπ_ne j
    have hline1 : projLineOf (u k + u (π k)) = t₀ := hπ_line k
    have hline2 : projLineOf (u k + u j) = t₀ := by
      rw [add_comm]
      exact hπ_line j
    by_contra hne
    have hdet0 : detTwo (u k + u (π k)) (u k + u j) = 0 :=
      (projLineOf_eq_iff_detTwo_eq_zero
        (hu_sum_ne (hπ_ne k).symm) (hu_sum_ne hkj)).mp (hline1.trans hline2.symm)
    exact h3hi (hπ_ne k).symm hkj hne hdet0
  have heven : Even n₀ := by
    have hcard_univ : (Finset.univ : Finset (Fin n₀)).card = n₀ := by simp
    exact even_card_of_fixed_point_free_involution π hπ_inv hπ_ne n₀ Finset.univ
      hcard_univ (fun _ _ => Finset.mem_univ _)
  rcases heven with ⟨r, hr⟩
  have hpow_even : 2 ∣ 2 ^ (m - 1) := by
    have hm1 : m - 1 = (m - 2) + 1 := by omega
    rw [hm1, pow_succ]
    exact dvd_mul_left 2 (2 ^ (m - 2))
  rcases hpow_even with ⟨s, hs⟩
  dsimp only [n₀] at hr
  omega

/-! ### 3. Single Promoted `GF(2^32)` Scoped Tail Row Strict Rank Increment -/

private lemma isIntegral_of_four_le_minpoly_natDegree
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {τ : L} (hτ : 4 ≤ (minpoly K τ).natDegree) : IsIntegral K τ := by
  by_contra hnot
  have h0 := minpoly.eq_zero hnot
  rw [h0, Polynomial.natDegree_zero] at hτ
  omega

private lemma shift_add_coord_ne_zero
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    {τ : L} (hτ : 4 ≤ (minpoly K τ).natDegree) (c : K) :
    τ + algebraMap K L c ≠ 0 := by
  intro hzero
  have hInt : IsIntegral K τ := isIntegral_of_four_le_minpoly_natDegree hτ
  have heval : Polynomial.aeval τ (Polynomial.X + Polynomial.C c) = 0 := by
    simpa using hzero
  have hdvd : minpoly K τ ∣ (Polynomial.X + Polynomial.C c) := minpoly.dvd K τ heval
  have hne0 : (Polynomial.X + Polynomial.C c : K[X]) ≠ 0 := Polynomial.X_add_C_ne_zero c
  have hdeg_le : (minpoly K τ).natDegree ≤ (Polynomial.X + Polynomial.C c).natDegree :=
    Polynomial.natDegree_le_of_dvd hdvd hne0
  rw [Polynomial.natDegree_X_add_C] at hdeg_le
  omega

private lemma prod_X_add_C_natDegree_le
    {K : Type*} [CommRing K] [Nontrivial K] {α : Type*} (s : Finset α) (f : α → K) :
    (∏ a ∈ s, (Polynomial.X + Polynomial.C (f a))).natDegree ≤ s.card := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.card_insert_of_notMem ha]
    refine (Polynomial.natDegree_mul_le).trans ?_
    rw [Polynomial.natDegree_X_add_C]
    omega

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
  classical
  dsimp only
  have hInt : IsIntegral K τ := isIntegral_of_four_le_minpoly_natDegree hτ_deg
  have hden_ne : ∀ u : Fin U, τ + algebraMap K L (y u) ≠ 0 :=
    fun u => shift_add_coord_ne_zero hτ_deg (y u)
  let w_L : Fin U → L := fun u => algebraMap K L (w u)
  let r_prom : Fin U → L := promotedScopedRow τ y isScoped
  -- Step 1: Clear denominators of `dotProduct r_prom w_L` on `S` to obtain `P_w ∈ K[X]` of deg ≤ 3.
  let P_w : K[X] :=
    ∑ u ∈ S, Polynomial.C (w u) *
      ∏ v ∈ S.erase u, (Polynomial.X + Polynomial.C (y v))
  let D : L := ∏ v ∈ S, (τ + algebraMap K L (y v))
  have hD_ne : D ≠ 0 := Finset.prod_ne_zero_iff.mpr (fun v _ => hden_ne v)
  have hdot_S : dotProduct r_prom w_L =
      ∑ u ∈ S, (τ + algebraMap K L (y u))⁻¹ * algebraMap K L (w u) := by
    unfold dotProduct
    rw [← Finset.sum_subset (Finset.subset_univ S)]
    · refine Finset.sum_congr rfl fun u hu => ?_
      simp [r_prom, promotedScopedRow, w_L, hS_scoped u hu]
    · intro u _ hu_not
      simp [w_L, hw_supp u hu_not]
  have hclear : D * dotProduct r_prom w_L = Polynomial.aeval τ P_w := by
    rw [hdot_S, Finset.mul_sum]
    simp only [P_w, map_sum, map_mul, Polynomial.aeval_C, map_prod, map_add, Polynomial.aeval_X]
    refine Finset.sum_congr rfl fun u hu => ?_
    have hprod_split :
        D = (τ + algebraMap K L (y u)) * ∏ v ∈ S.erase u, (τ + algebraMap K L (y v)) :=
      (Finset.mul_prod_erase S (fun v => τ + algebraMap K L (y v)) hu).symm
    calc D * ((τ + algebraMap K L (y u))⁻¹ * algebraMap K L (w u))
        = ((τ + algebraMap K L (y u)) * (τ + algebraMap K L (y u))⁻¹) *
            algebraMap K L (w u) *
            ∏ v ∈ S.erase u, (τ + algebraMap K L (y v)) := by
            conv_lhs => rw [hprod_split]
            ring
      _ = algebraMap K L (w u) * ∏ v ∈ S.erase u, (τ + algebraMap K L (y v)) := by
            rw [mul_inv_cancel₀ (hden_ne u), one_mul]
  -- Evaluate `P_w` at `- y u₀` to prove `P_w ≠ 0`.
  have hPw_eval : P_w.eval (- y u₀) = w u₀ * ∏ v ∈ S.erase u₀, (- y u₀ + y v) := by
    simp only [P_w, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C,
      Polynomial.eval_prod, Polynomial.eval_add, Polynomial.eval_X]
    rw [Finset.sum_eq_single u₀]
    · intro u hu hne
      have hu₀_in : u₀ ∈ S.erase u := Finset.mem_erase.mpr ⟨hne.symm, hu₀_mem⟩
      have hzero_fac : ∏ v ∈ S.erase u, (- y u₀ + y v) = 0 :=
        Finset.prod_eq_zero hu₀_in (by ring)
      rw [hzero_fac, mul_zero]
    · intro hnot
      exact False.elim (hnot hu₀_mem)
  have hPw_ne : P_w ≠ 0 := by
    intro h0
    have hev0 : P_w.eval (- y u₀) = 0 := by simp [h0]
    rw [hPw_eval] at hev0
    have hprod_ne : ∏ v ∈ S.erase u₀, (- y u₀ + y v) ≠ 0 := by
      rw [Finset.prod_ne_zero_iff]
      intro v hv
      rcases Finset.mem_erase.mp hv with ⟨hv_ne, hv_mem⟩
      intro hsum0
      have hy_eq : y v = y u₀ := by linear_combination hsum0
      exact hv_ne (hy_inj hv_mem hu₀_mem hy_eq)
    exact mul_ne_zero hw_u₀ hprod_ne hev0
  have hPw_deg : P_w.natDegree ≤ 3 := by
    refine (Polynomial.natDegree_sum_le S _).trans ?_
    rw [Finset.fold_max_le]
    refine ⟨Nat.zero_le _, fun u hu => ?_⟩
    refine (Polynomial.natDegree_C_mul_le (w u) _).trans ?_
    have hcard_er : (S.erase u).card ≤ 3 := by
      have hc := Finset.card_erase_add_one hu
      omega
    exact (prod_X_add_C_natDegree_le (S.erase u) y).trans hcard_er
  have haeval_ne : Polynomial.aeval τ P_w ≠ 0 := by
    intro ha0
    have hdvd : minpoly K τ ∣ P_w := minpoly.dvd K τ ha0
    have hle : (minpoly K τ).natDegree ≤ P_w.natDegree :=
      Polynomial.natDegree_le_of_dvd hdvd hPw_ne
    omega
  have hdot_ne : dotProduct r_prom w_L ≠ 0 := by
    intro h0
    rw [h0, mul_zero] at hclear
    exact haeval_ne hclear.symm
  -- Step 2: Deduce strict row-space rank increment `M_aug.rank = M_L.rank + 1`.
  let M_L : Matrix (Fin R) (Fin U) L := M_prev.map (algebraMap K L)
  let M_aug : Matrix (Fin R ⊕ Unit) (Fin U) L := augmentScopedRowMatrix M_prev τ y isScoped
  have hML_null : M_L *ᵥ w_L = 0 := by
    ext i
    simp only [M_L, w_L, Matrix.mulVec, dotProduct, Matrix.map_apply, Pi.zero_apply]
    have hi0 : (M_prev *ᵥ w) i = 0 := by rw [hw_null]; rfl
    simp only [Matrix.mulVec, dotProduct] at hi0
    calc ∑ u : Fin U, algebraMap K L (M_prev i u) * algebraMap K L (w u)
        = algebraMap K L (∑ u : Fin U, M_prev i u * w u) := by
            simp [map_sum, map_mul]
      _ = 0 := by rw [hi0, map_zero]
  let V_prev : Submodule L (Fin U → L) := LinearMap.range M_Lᵀ.mulVecLin
  let V_aug  : Submodule L (Fin U → L) := LinearMap.range M_augᵀ.mulVecLin
  let W_span : Submodule L (Fin U → L) := Submodule.span L ({r_prom} : Set (Fin U → L))
  have hV_orth : ∀ v ∈ V_prev, dotProduct v w_L = 0 := by
    rintro v ⟨c, rfl⟩
    change ∑ u : Fin U, (∑ i : Fin R, M_L i u * c i) * w_L u = 0
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    have hrow0 : ∀ i : Fin R, ∑ u : Fin U, M_L i u * c i * w_L u =
        c i * (M_L *ᵥ w_L) i := by
      intro i
      change ∑ u : Fin U, M_L i u * c i * w_L u = c i * ∑ u : Fin U, M_L i u * w_L u
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun u _ => ?_
      ring
    simp_rw [hrow0, hML_null, Pi.zero_apply, mul_zero, Finset.sum_const_zero]
  have hr_not_mem : r_prom ∉ V_prev := fun hmem => hdot_ne (hV_orth r_prom hmem)
  have hr_ne_zero : r_prom ≠ 0 := by
    intro h0
    apply hdot_ne
    simp [h0]
  have hunit_sum : ∀ f : Unit → L, (∑ a : Unit, f a) = f () := fun f => by
    rw [Fintype.sum_unique, PUnit.default_eq_unit]
  have hV_aug_eq : V_aug = V_prev ⊔ W_span := by
    ext v
    simp only [V_aug, V_prev, W_span, LinearMap.mem_range]
    constructor
    · rintro ⟨c, rfl⟩
      have hsplit : M_augᵀ.mulVecLin c =
          M_Lᵀ.mulVecLin (fun i => c (Sum.inl i)) + c (Sum.inr ()) • r_prom := by
        ext u
        change (∑ r : Fin R ⊕ Unit, M_aug r u * c r) =
          (∑ i : Fin R, M_L i u * c (Sum.inl i)) + c (Sum.inr ()) * r_prom u
        rw [Fintype.sum_sum_type, hunit_sum]
        dsimp only [M_aug, augmentScopedRowMatrix, M_L, r_prom, Matrix.of_apply, Matrix.map_apply]
        ring
      rw [hsplit]
      exact Submodule.add_mem_sup ⟨fun i => c (Sum.inl i), rfl⟩
        (Submodule.mem_span_singleton.mpr ⟨c (Sum.inr ()), rfl⟩)
    · intro hv
      rcases Submodule.mem_sup.mp hv with ⟨v₁, ⟨c₁, rfl⟩, v₂, hv₂, rfl⟩
      rcases Submodule.mem_span_singleton.mp hv₂ with ⟨α, rfl⟩
      refine ⟨fun s => Sum.casesOn s c₁ (fun _ => α), ?_⟩
      ext u
      change (∑ r : Fin R ⊕ Unit, M_aug r u * (Sum.casesOn r c₁ (fun _ => α))) =
        (∑ i : Fin R, M_L i u * c₁ i) + α * r_prom u
      rw [Fintype.sum_sum_type, hunit_sum]
      dsimp only [M_aug, augmentScopedRowMatrix, M_L, r_prom, Matrix.of_apply, Matrix.map_apply]
      ring
  have hinf_bot : V_prev ⊓ W_span = ⊥ := by
    rw [eq_bot_iff]
    intro v hv
    rcases hv with ⟨hv_prev, hv_span⟩
    rcases Submodule.mem_span_singleton.mp hv_span with ⟨α, rfl⟩
    by_cases hα : α = 0
    · simp [hα]
    · exfalso
      have : r_prom = α⁻¹ • (α • r_prom) := by rw [inv_smul_smul₀ hα]
      exact hr_not_mem (this ▸ V_prev.smul_mem α⁻¹ hv_prev)
  have hfin_sup :
      Module.finrank L ↥(V_prev ⊔ W_span) = Module.finrank L ↥V_prev + 1 := by
    have hadd := Submodule.finrank_sup_add_finrank_inf_eq V_prev W_span
    have hbot : Module.finrank L ↥(V_prev ⊓ W_span) = 0 := by
      rw [hinf_bot]
      exact finrank_bot L (Fin U → L)
    have hspan : Module.finrank L ↥W_span = 1 :=
      finrank_span_singleton hr_ne_zero
    omega
  have hrank_aug : M_aug.rank = Module.finrank L ↥V_aug := by
    rw [← Matrix.rank_transpose M_aug]
    rfl
  have hrank_prev : M_L.rank = Module.finrank L ↥V_prev := by
    rw [← Matrix.rank_transpose M_L]
    rfl
  have hrank_inc : M_aug.rank = M_L.rank + 1 := by
    rw [hrank_aug, hV_aug_eq, hfin_sup, ← hrank_prev]
  exact ⟨hden_ne, hdot_ne, hrank_inc⟩

end ServalV2Bounds
