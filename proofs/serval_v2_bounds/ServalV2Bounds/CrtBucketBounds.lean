module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Data.Fintype.Sum
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Nat.ChineseRemainder
public import Mathlib.Data.Nat.ModEq
public import Mathlib.Data.ZMod.Basic
public import Mathlib.FieldTheory.Finite.Extension
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Zify
public import ServalV2Bounds.R4RollingBounds

public section

/-!
# `Serval v3` Tiered Pure-XOR CRT-Bucket, Odd-Power Moment & `GF(2^32)` Cauchy Bounds

Formal proofs of all six Pillar-5 theorems in `Challenge.lean`:
- `crt_tiered_triple_coprime_and_bijective`
- `crt_three_bank_rank_le_and_parity_fold`
- `crt_best4_kernel_singular_without_moments`
- `crt_odd_functional_three_bank_nonzero_guard`
- `odd_power_moments_frobenius_trap_and_best4_cure`
- `crt_odd_moments_cure_best4_and_gf32_cauchy_witness`
-/

open scoped BigOperators Matrix Polynomial

namespace ServalV2Bounds

/-! ### Public Exposed `Serval v3` CRT-Bucket & Odd-Moment Definitions -/

/-- Three-bank CRT residue map `s ↦ (s % m0, s % m1, s % m2)` for positive bank sizes. -/
@[expose] def crtResidueTriple (m0 m1 m2 : ℕ) (hm0 : 0 < m0) (hm1 : 0 < m1) (hm2 : 0 < m2)
    (s : ℕ) : Fin m0 × Fin m1 × Fin m2 :=
  (⟨s % m0, Nat.mod_lt s hm0⟩,
   ⟨s % m1, Nat.mod_lt s hm1⟩,
   ⟨s % m2, Nat.mod_lt s hm2⟩)

/-- Three-bank pure-XOR CRT bucket-incidence matrix `H ∈ R^((m0 + m1 + m2) × E)` placing `1` at
`s % m0` in Bank 0 (`[0, m0)`), `m0 + (s % m1)` in Bank 1 (`[m0, m0 + m1)`), and
`m0 + m1 + (s % m2)` in Bank 2 (`[m0 + m1, m0 + m1 + m2)`). -/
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

/-- `Serval v3` rolling repair coefficient combining the three-bank `GF(2^8)` CRT bucket sum with
the four odd-power `GF(2^16)` moments `{y_s^1, y_s^3, y_s^5, y_s^7}` (`y_s ≠ 0`). -/
@[expose] def crtOddMom4Coeff {K : Type*} [CommRing K]
    (m0 m1 m2 : ℕ) (w0 w1 w2 : ℕ → K) (wm : Fin 4 → K) (y : ℕ → K) (s : ℕ) : K :=
  crtBareCoeff m0 m1 m2 w0 w1 w2 s +
    wm 0 * (y s) ^ 1 + wm 1 * (y s) ^ 3 + wm 2 * (y s) ^ 5 + wm 3 * (y s) ^ 7

/-- Canonical 4-packet bare-CRT stopping set `T_4(2k) = (0, k(2k - 1), k(2k + 1), 4k^2)` for
`(2k - 1, 2k, 2k + 1)` (yielding `(0, 120, 136, 256)` at `k = 8` for `(15, 16, 17)`). -/
@[expose] def crtBest4Seq (k : ℕ) : Fin 4 → ℕ :=
  ![0, k * (2 * k - 1), k * (2 * k + 1), 4 * k * k]

private lemma char2_eq_of_add_eq_zero {F : Type*} [Ring F] [CharP F 2] {a b : F}
    (h : a + b = 0) : a = b := by
  have h2 : a + b + b = 0 + b := congrArg (· + b) h
  rw [add_assoc, CharTwo.add_self_eq_zero, add_zero, zero_add] at h2
  exact h2

/-! ### Theorem 1: Universal `(2k - 1, 2k, 2k + 1)` Coprimality & CRT Bijection -/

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
  dsimp only
  have hc01 : Nat.Coprime (2 * k - 1) (2 * k) := by
    have h1 : 2 * k = (2 * k - 1) + 1 := by omega
    rw [h1]
    exact Nat.coprime_self_add_right.mpr (Nat.coprime_one_right _)
  have hc12 : Nat.Coprime (2 * k) (2 * k + 1) :=
    Nat.coprime_self_add_right.mpr (Nat.coprime_one_right _)
  have hc02 : Nat.Coprime (2 * k - 1) (2 * k + 1) := by
    have h2 : 2 * k + 1 = (2 * k - 1) + 2 := by omega
    rw [h2]
    refine Nat.coprime_self_add_right.mpr ?_
    rw [Nat.coprime_two_right]
    refine ⟨k - 1, ?_⟩
    omega
  refine ⟨hc01, hc12, hc02, ?_⟩
  rw [Fintype.bijective_iff_injective_and_card]
  refine ⟨?_, ?_⟩
  · intro a b hab
    simp only [crtResidueTriple, Prod.mk.injEq, Fin.mk.injEq] at hab
    have h0 : a.1 ≡ b.1 [MOD (2 * k - 1)] := hab.1
    have h1 : a.1 ≡ b.1 [MOD (2 * k)] := hab.2.1
    have h2 : a.1 ≡ b.1 [MOD (2 * k + 1)] := hab.2.2
    have h01 : a.1 ≡ b.1 [MOD ((2 * k - 1) * (2 * k))] :=
      (Nat.modEq_and_modEq_iff_modEq_mul hc01).mp ⟨h0, h1⟩
    have hc01_2 : Nat.Coprime ((2 * k - 1) * (2 * k)) (2 * k + 1) :=
      Nat.Coprime.mul_left hc02 hc12
    have h012 : a.1 ≡ b.1 [MOD ((2 * k - 1) * (2 * k) * (2 * k + 1))] :=
      (Nat.modEq_and_modEq_iff_modEq_mul hc01_2).mp ⟨h01, h2⟩
    have ha : a.1 % ((2 * k - 1) * (2 * k) * (2 * k + 1)) = a.1 := Nat.mod_eq_of_lt a.2
    have hb : b.1 % ((2 * k - 1) * (2 * k) * (2 * k + 1)) = b.1 := Nat.mod_eq_of_lt b.2
    unfold Nat.ModEq at h012
    rw [ha, hb] at h012
    exact Fin.ext h012
  · simp [Fintype.card_prod, Fintype.card_fin, Nat.mul_assoc]

/-! ### Theorem 2: Three-Bank `M - 2` Rank Ceiling & Lossless `(M - 2)`-Slot Parity Fold -/

private lemma sum_indicator_fin {F : Type*} [Semiring F] (m r : ℕ) (hr : r < m) :
    (∑ i : Fin m, (if i.1 = r then (1 : F) else 0)) = 1 := by
  let rFin : Fin m := ⟨r, hr⟩
  have hconv : (∑ i : Fin m, (if i.1 = r then (1 : F) else 0)) =
      ∑ i : Fin m, (if i = rFin then (1 : F) else 0) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : i = rFin
    · subst h; simp [rFin]
    · have hval : i.1 ≠ r := fun hv => h (Fin.ext hv)
      simp [h, hval]
  rw [hconv, Finset.sum_ite_eq' Finset.univ rFin]
  simp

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
  refine ⟨?_, ?_⟩
  · intro R E sSeq W_rep
    let Idx := Fin m0 ⊕ Fin (m1 - 1) ⊕ Fin (m2 - 1)
    let B_red : Matrix Idx (Fin E) F := Matrix.of fun idx u =>
      match idx with
      | Sum.inl i => if i.1 = sSeq u % m0 then 1 else 0
      | Sum.inr (Sum.inl j) => if j.1 = sSeq u % m1 then 1 else 0
      | Sum.inr (Sum.inr k) => if k.1 = sSeq u % m2 then 1 else 0
    let L_mat : Matrix (Fin (m0 + m1 + m2)) Idx F := Matrix.of fun r idx =>
      if hr0 : r.1 < m0 then
        match idx with
        | Sum.inl i => if i.1 = r.1 then 1 else 0
        | Sum.inr _ => 0
      else if hr1 : r.1 < m0 + m1 then
        if r.1 - m0 < m1 - 1 then
          match idx with
          | Sum.inr (Sum.inl j) => if j.1 = r.1 - m0 then 1 else 0
          | _ => 0
        else
          match idx with
          | Sum.inl _ => 1
          | Sum.inr (Sum.inl _) => 1
          | Sum.inr (Sum.inr _) => 0
      else
        if r.1 - (m0 + m1) < m2 - 1 then
          match idx with
          | Sum.inr (Sum.inr k) => if k.1 = r.1 - (m0 + m1) then 1 else 0
          | _ => 0
        else
          match idx with
          | Sum.inl _ => 1
          | Sum.inr (Sum.inl _) => 0
          | Sum.inr (Sum.inr _) => 1
    have hfac : crtIncidenceMatrix (R := F) m0 m1 m2 sSeq = L_mat * B_red := by
      ext r u
      simp only [crtIncidenceMatrix, L_mat, B_red, Matrix.of_apply, Matrix.mul_apply]
      rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
      have hs0 : sSeq u % m0 < m0 := Nat.mod_lt _ (by omega)
      by_cases hr0 : r.1 < m0
      · simp only [hr0, ↓reduceDIte, ↓reduceIte, zero_mul, Finset.sum_const_zero, add_zero]
        let r0 : Fin m0 := ⟨r.1, hr0⟩
        have hc : ∀ i : Fin m0, (i.1 = r.1) ↔ (i = r0) := fun i =>
          ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
        simp_rw [hc, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq' Finset.univ r0]
        simp [r0]
      · by_cases hr1 : r.1 < m0 + m1
        · simp only [hr0, hr1, ↓reduceDIte, ↓reduceIte]
          by_cases hr1_lt : r.1 - m0 < m1 - 1
          · simp only [hr1_lt, ↓reduceIte, zero_mul, Finset.sum_const_zero, zero_add, add_zero]
            let r1 : Fin (m1 - 1) := ⟨r.1 - m0, hr1_lt⟩
            have hc : ∀ j : Fin (m1 - 1), (j.1 = r.1 - m0) ↔ (j = r1) := fun j =>
              ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
            simp_rw [hc, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq' Finset.univ r1]
            simp [r1]
          · have hr1_eq : r.1 - m0 = m1 - 1 := by omega
            simp only [hr1_lt, ↓reduceIte, one_mul, zero_mul, Finset.sum_const_zero, add_zero]
            rw [hr1_eq, sum_indicator_fin m0 (sSeq u % m0) hs0]
            by_cases hm1_last : m1 - 1 = sSeq u % m1
            · simp only [hm1_last, ↓reduceIte]
              have hz : (∑ j : Fin (m1 - 1), (if j.1 = sSeq u % m1 then (1 : F) else 0)) = 0 := by
                refine Finset.sum_eq_zero fun j _ => ?_
                have : j.1 ≠ sSeq u % m1 := by omega
                simp [this]
              rw [hz, add_zero]
            · simp only [hm1_last, ↓reduceIte]
              have hs1 : sSeq u % m1 < m1 - 1 := by
                have := Nat.mod_lt (sSeq u) (show 0 < m1 by omega)
                omega
              rw [sum_indicator_fin (m1 - 1) (sSeq u % m1) hs1, CharTwo.add_self_eq_zero]
        · simp only [hr0, hr1, ↓reduceDIte, ↓reduceIte]
          by_cases hr2_lt : r.1 - (m0 + m1) < m2 - 1
          · simp only [hr2_lt, ↓reduceIte, zero_mul, Finset.sum_const_zero, zero_add]
            let r2 : Fin (m2 - 1) := ⟨r.1 - (m0 + m1), hr2_lt⟩
            have hc : ∀ k : Fin (m2 - 1), (k.1 = r.1 - (m0 + m1)) ↔ (k = r2) := fun k =>
              ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
            simp_rw [hc, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq' Finset.univ r2]
            simp [r2]
          · have hr2_eq : r.1 - (m0 + m1) = m2 - 1 := by omega
            simp only [hr2_lt, ↓reduceIte, one_mul, zero_mul, Finset.sum_const_zero, zero_add]
            rw [hr2_eq, sum_indicator_fin m0 (sSeq u % m0) hs0]
            by_cases hm2_last : m2 - 1 = sSeq u % m2
            · simp only [hm2_last, ↓reduceIte]
              have hz : (∑ k : Fin (m2 - 1), (if k.1 = sSeq u % m2 then (1 : F) else 0)) = 0 := by
                refine Finset.sum_eq_zero fun k _ => ?_
                have : k.1 ≠ sSeq u % m2 := by omega
                simp [this]
              rw [hz, add_zero]
            · simp only [hm2_last, ↓reduceIte]
              have hs2 : sSeq u % m2 < m2 - 1 := by
                have := Nat.mod_lt (sSeq u) (show 0 < m2 by omega)
                omega
              rw [sum_indicator_fin (m2 - 1) (sSeq u % m2) hs2, CharTwo.add_self_eq_zero]
    have hcardIdx : Fintype.card Idx = m0 + m1 + m2 - 2 := by
      dsimp [Idx]
      simp only [Fintype.card_sum, Fintype.card_fin]
      omega
    have hrkH : (crtIncidenceMatrix (R := F) m0 m1 m2 sSeq).rank ≤ m0 + m1 + m2 - 2 := by
      rw [hfac, ← hcardIdx]
      calc (L_mat * B_red).rank ≤ B_red.rank := Matrix.rank_mul_le_right L_mat B_red
        _ ≤ Fintype.card Idx := Matrix.rank_le_card_height B_red
    refine ⟨hrkH, ?_⟩
    calc (W_rep * crtIncidenceMatrix (R := F) m0 m1 m2 sSeq).rank
        ≤ (crtIncidenceMatrix (R := F) m0 m1 m2 sSeq).rank := Matrix.rank_mul_le_right W_rep _
      _ ≤ m0 + m1 + m2 - 2 := hrkH
  · intro w0 w1 w2 s
    dsimp only
    refine ⟨by simp, by simp, ?_⟩
    unfold crtBareCoeff
    by_cases h1 : s % m1 = m1 - 1 <;> by_cases h2 : s % m2 = m2 - 1
    · simp only [h1, h2, ↓reduceIte, add_zero]
    · simp only [h1, h2, ↓reduceIte, add_zero]
      calc w0 (s % m0) + w1 (m1 - 1) + w2 (m2 - 1) + (w2 (s % m2) + w2 (m2 - 1))
          = w0 (s % m0) + w1 (m1 - 1) + w2 (s % m2) + (w2 (m2 - 1) + w2 (m2 - 1)) := by ring
        _ = w0 (s % m0) + w1 (m1 - 1) + w2 (s % m2) := by
            rw [CharTwo.add_self_eq_zero, add_zero]
    · simp only [h1, h2, ↓reduceIte, add_zero]
      calc w0 (s % m0) + w1 (m1 - 1) + w2 (m2 - 1) + (w1 (s % m1) + w1 (m1 - 1))
          = w0 (s % m0) + w1 (s % m1) + w2 (m2 - 1) + (w1 (m1 - 1) + w1 (m1 - 1)) := by ring
        _ = w0 (s % m0) + w1 (s % m1) + w2 (m2 - 1) := by
            rw [CharTwo.add_self_eq_zero, add_zero]
    · simp only [h1, h2, ↓reduceIte]
      calc w0 (s % m0) + w1 (m1 - 1) + w2 (m2 - 1) + (w1 (s % m1) + w1 (m1 - 1)) +
              (w2 (s % m2) + w2 (m2 - 1))
          = w0 (s % m0) + w1 (s % m1) + w2 (s % m2) +
              (w1 (m1 - 1) + w1 (m1 - 1)) + (w2 (m2 - 1) + w2 (m2 - 1)) := by ring
        _ = w0 (s % m0) + w1 (s % m1) + w2 (s % m2) := by
            rw [CharTwo.add_self_eq_zero, CharTwo.add_self_eq_zero, add_zero, add_zero]

/-! ### Theorem 3: `T_4(2k)` 4-Packet Bare-CRT Stopping Set Singularity -/

private lemma best4_vals (k : ℕ) :
    crtBest4Seq k 0 = 0 ∧
    crtBest4Seq k 1 = k * (2 * k - 1) ∧
    crtBest4Seq k 2 = k * (2 * k + 1) ∧
    crtBest4Seq k 3 = 4 * k * k :=
  ⟨rfl, rfl, rfl, rfl⟩

private lemma best4_mod_m0 (k : ℕ) (hk : 1 ≤ k) :
    (crtBest4Seq k 0) % (2 * k - 1) = (crtBest4Seq k 1) % (2 * k - 1) ∧
    (crtBest4Seq k 2) % (2 * k - 1) = (crtBest4Seq k 3) % (2 * k - 1) := by
  rcases best4_vals k with ⟨v0, v1, v2, v3⟩
  rw [v0, v1, v2, v3]
  refine ⟨by rw [Nat.zero_mod, Nat.mul_mod_left], ?_⟩
  have hsum : 4 * k * k = k * (2 * k + 1) + k * (2 * k - 1) := by
    zify [show 1 ≤ 2 * k by omega]
    ring
  rw [hsum, Nat.add_mul_mod_self_right]

private lemma best4_mod_m1 (k : ℕ) (hk : 1 ≤ k) :
    (crtBest4Seq k 0) % (2 * k) = (crtBest4Seq k 3) % (2 * k) ∧
    (crtBest4Seq k 1) % (2 * k) = (crtBest4Seq k 2) % (2 * k) := by
  rcases best4_vals k with ⟨v0, v1, v2, v3⟩
  rw [v0, v1, v2, v3]
  refine ⟨?_, ?_⟩
  · have h4 : 4 * k * k = (2 * k) * (2 * k) := by ring
    rw [Nat.zero_mod, h4, Nat.mul_mod_right]
  · have hdiff : k * (2 * k + 1) = k * (2 * k - 1) + 1 * (2 * k) := by
      zify [show 1 ≤ 2 * k by omega]
      ring
    rw [hdiff, Nat.add_mul_mod_self_right]

private lemma best4_mod_m2 (k : ℕ) (hk : 1 ≤ k) :
    (crtBest4Seq k 0) % (2 * k + 1) = (crtBest4Seq k 2) % (2 * k + 1) ∧
    (crtBest4Seq k 1) % (2 * k + 1) = (crtBest4Seq k 3) % (2 * k + 1) := by
  rcases best4_vals k with ⟨v0, v1, v2, v3⟩
  rw [v0, v1, v2, v3]
  refine ⟨by rw [Nat.zero_mod, Nat.mul_mod_left], ?_⟩
  have hsum : 4 * k * k = k * (2 * k - 1) + k * (2 * k + 1) := by
    zify [show 1 ≤ 2 * k by omega]
    ring
  rw [hsum, Nat.add_mul_mod_self_right]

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
  dsimp only
  rcases best4_vals k with ⟨v0, v1, v2, v3⟩
  have hlt01 : crtBest4Seq k 0 < crtBest4Seq k 1 := by
    rw [v0, v1]; exact Nat.mul_pos (by omega) (by omega)
  have hlt12 : crtBest4Seq k 1 < crtBest4Seq k 2 := by
    rw [v1, v2]; exact Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  have hlt23 : crtBest4Seq k 2 < crtBest4Seq k 3 := by
    rw [v2, v3]
    have h4 : 4 * k * k = k * (4 * k) := by ring
    rw [h4]
    exact Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  obtain ⟨hm0a, hm0b⟩ := best4_mod_m0 k hk
  obtain ⟨hm1a, hm1b⟩ := best4_mod_m1 k hk
  obtain ⟨hm2a, hm2b⟩ := best4_mod_m2 k hk
  have hker : (crtIncidenceMatrix (R := F) (2 * k - 1) (2 * k) (2 * k + 1) (crtBest4Seq k)).mulVec
      (fun _ => 1) = 0 := by
    ext row
    simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_four, mul_one, crtIncidenceMatrix,
      Matrix.of_apply, Pi.zero_apply]
    by_cases hr0 : row.1 < 2 * k - 1
    · simp only [hr0, ↓reduceIte, ← hm0a, ← hm0b]
      rw [CharTwo.add_self_eq_zero, zero_add, CharTwo.add_self_eq_zero]
    · by_cases hr1 : row.1 < (2 * k - 1) + 2 * k
      · simp only [hr0, hr1, ↓reduceIte, ← hm1a, ← hm1b]
        have rearrange (a b : F) : a + b + b + a = (a + a) + (b + b) := by ring
        rw [rearrange, CharTwo.add_self_eq_zero, CharTwo.add_self_eq_zero, add_zero]
      · simp only [hr0, hr1, ↓reduceIte, ← hm2a, ← hm2b]
        have rearrange (a b : F) : a + b + a + b = (a + a) + (b + b) := by ring
        rw [rearrange, CharTwo.add_self_eq_zero, CharTwo.add_self_eq_zero, add_zero]
  refine ⟨hlt01, hlt12, hlt23, hker, ?_⟩
  intro w0 w1 w2
  let M : Matrix (Fin 4) (Fin 4) F :=
    Matrix.of fun r u => crtBareCoeff (2 * k - 1) (2 * k) (2 * k + 1) (w0 r) (w1 r) (w2 r) (crtBest4Seq k u)
  have hM_null : M.mulVec (fun _ => (1 : F)) = 0 := by
    ext r
    simp only [M, Matrix.mulVec, dotProduct, Fin.sum_univ_four, mul_one, Matrix.of_apply,
      crtBareCoeff, Pi.zero_apply, ← hm0a, ← hm0b, ← hm1a, ← hm1b, ← hm2a, ← hm2b]
    have cancel6 (a0 a2 b0 b1 c0 c1 : F) :
        (a0 + b0 + c0) + (a0 + b1 + c1) + (a2 + b1 + c0) + (a2 + b0 + c1) =
        (a0 + a0) + (a2 + a2) + (b0 + b0) + (b1 + b1) + (c0 + c0) + (c1 + c1) := by ring
    rw [cancel6]
    simp only [CharTwo.add_self_eq_zero]
  have hones_ne : (fun _ : Fin 4 => (1 : F)) ≠ 0 := by
    intro h
    have := congrFun h 0
    exact one_ne_zero this
  exact Matrix.exists_mulVec_eq_zero_iff.mp ⟨fun _ => 1, hones_ne, hM_null⟩

/-! ### Theorem 4: Rotating Odd-Functional `u = 1` Nonzero Guard (`1 + 1 + 1 = 1 ≠ 0`) -/

theorem crt_odd_functional_three_bank_nonzero_guard
    {V K : Type*} [AddCommMonoid V] [Ring K] [CharP K 2] [Nontrivial K]
    (φ : V →+ K)
    (m0 m1 m2 : ℕ) (w0 w1 w2 : ℕ → V) (s : ℕ)
    (h0 : φ (w0 (s % m0)) = 1)
    (h1 : φ (w1 (s % m1)) = 1)
    (h2 : φ (w2 (s % m2)) = 1) :
    φ (crtBareCoeff m0 m1 m2 w0 w1 w2 s) = 1 ∧
    crtBareCoeff m0 m1 m2 w0 w1 w2 s ≠ 0 := by
  have hval : φ (crtBareCoeff m0 m1 m2 w0 w1 w2 s) = 1 := by
    unfold crtBareCoeff
    rw [map_add, map_add, h0, h1, h2, CharTwo.add_self_eq_zero, zero_add]
  refine ⟨hval, ?_⟩
  intro hzero
  rw [hzero, map_zero] at hval
  exact zero_ne_one hval

/-! ### Theorem 5: Frobenius Even-Power Trap & Cubic Odd-Moment `4`-Tuple Non-Vanishing -/

private lemma char2_cubic_four_zero_sum {K : Type*} [CommRing K] [CharP K 2] (a b c : K) :
    a ^ 3 + b ^ 3 + c ^ 3 + (a + b + c) ^ 3 = (a + b) * (a + c) * (b + c) := by
  have two_eq : (2 : K) = 0 := CharP.cast_eq_zero K 2
  have four_eq : (4 : K) = 0 := by
    calc (4 : K) = 2 * 2 := by norm_num
      _ = 0 := by rw [two_eq, mul_zero]
  calc a ^ 3 + b ^ 3 + c ^ 3 + (a + b + c) ^ 3
      = (a + b) * (a + c) * (b + c) +
        2 * (a ^ 3 + b ^ 3 + c ^ 3 + a ^ 2 * b + a * b ^ 2 + a ^ 2 * c + a * c ^ 2 +
             b ^ 2 * c + b * c ^ 2) +
        4 * (a * b * c) := by ring
    _ = (a + b) * (a + c) * (b + c) := by rw [two_eq, four_eq]; ring

private lemma sum_pow_two_pow_char2 {K : Type*} [CommRing K] [CharP K 2]
    {ι : Type*} (S : Finset ι) (y : ι → K) :
    ∀ r : ℕ, (∑ i ∈ S, (y i) ^ (2 ^ r)) = (∑ i ∈ S, y i) ^ (2 ^ r)
  | 0 => by simp
  | r + 1 => by
    have hstep : ∀ x : K, x ^ (2 ^ (r + 1)) = (x ^ (2 ^ r)) ^ 2 := fun x => by
      rw [pow_succ, pow_mul]
    simp_rw [hstep]
    have hsq : ∀ (T : Finset ι) (f : ι → K), (∑ i ∈ T, (f i) ^ 2) = (∑ i ∈ T, f i) ^ 2 := by
      intro T f
      induction T using Finset.cons_induction with
      | empty => simp
      | cons a s _ ih =>
        rw [Finset.sum_cons, Finset.sum_cons, ih, add_pow_two]
        have h2 : (2 : K) = 0 := CharP.cast_eq_zero K 2
        have hmid : 2 * f a * (∑ x ∈ s, f x) = 0 := by rw [h2]; ring
        rw [hmid, add_zero]
    rw [hsq, sum_pow_two_pow_char2 S y r]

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
  refine ⟨?_, ?_⟩
  · intro ι S y r hsum
    rw [sum_pow_two_pow_char2 S y r, hsum, zero_pow (Nat.pos_iff_ne_zero.mp (by positivity))]
  · intro y hy
    have hne (i j : Fin 4) (hij : i ≠ j) : y i + y j ≠ 0 := by
      intro h0
      exact hij (hy (char2_eq_of_add_eq_zero h0))
    have hzero_case : y 0 + y 1 + y 2 + y 3 = 0 →
        y 0 ^ 3 + y 1 ^ 3 + y 2 ^ 3 + y 3 ^ 3 =
          (y 0 + y 1) * (y 0 + y 2) * (y 1 + y 2) ∧
        y 0 ^ 3 + y 1 ^ 3 + y 2 ^ 3 + y 3 ^ 3 ≠ 0 := by
      intro h0
      have hy3 : y 3 = y 0 + y 1 + y 2 := (char2_eq_of_add_eq_zero h0).symm
      have hid : y 0 ^ 3 + y 1 ^ 3 + y 2 ^ 3 + y 3 ^ 3 =
          (y 0 + y 1) * (y 0 + y 2) * (y 1 + y 2) := by
        rw [hy3]
        exact char2_cubic_four_zero_sum (y 0) (y 1) (y 2)
      refine ⟨hid, ?_⟩
      rw [hid]
      exact mul_ne_zero (mul_ne_zero (hne 0 1 (by decide)) (hne 0 2 (by decide)))
        (hne 1 2 (by decide))
    refine ⟨hzero_case, ?_⟩
    by_cases h1 : (∑ i : Fin 4, (y i) ^ 1) = 0
    · right
      simp only [Fin.sum_univ_four, pow_one] at h1
      simp only [Fin.sum_univ_four]
      exact (hzero_case h1).2
    · left
      exact h1

/-! ### Theorem 6: `CRT + OddMom4` `T_4(2k)` Rank Restoration & `GF(2^16) ↪ GF(2^32)` Witness -/

private lemma best4_distinct_residues (k : ℕ) (hk : 2 ≤ k) :
    crtBest4Seq k 2 % (2 * k - 1) ≠ 0 ∧
    crtBest4Seq k 1 % (2 * k) ≠ 0 ∧
    crtBest4Seq k 1 % (2 * k + 1) ≠ 0 := by
  rcases best4_vals k with ⟨_, v1, v2, _⟩
  rw [v1, v2]
  refine ⟨?_, ?_, ?_⟩
  · have hsum : k * (2 * k + 1) = 1 + (k + 1) * (2 * k - 1) := by
      zify [show 1 ≤ 2 * k by omega]
      ring
    rw [hsum, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
    omega
  · have h1 : k * (2 * k - 1) = k + (k - 1) * (2 * k) := by
      zify [show 1 ≤ 2 * k by omega, show 1 ≤ k by omega]
      ring
    rw [h1, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
    omega
  · have h1 : k * (2 * k - 1) = 1 + (k - 1) * (2 * k + 1) := by
      zify [show 1 ≤ 2 * k by omega, show 1 ≤ k by omega]
      ring
    rw [h1, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
    omega

private lemma crt_odd_mom4_best4_nonsingular_general
    {K : Type*} [Field K] [CharP K 2] (k : ℕ) (hk : 2 ≤ k)
    (y : ℕ → K) (hy : Function.Injective (fun u : Fin 4 => y (crtBest4Seq k u))) :
    ∃ (w0 w1 w2 : Fin 4 → ℕ → K) (wm : Fin 4 → Fin 4 → K),
      let M : Matrix (Fin 4) (Fin 4) K := Matrix.of fun r u =>
        crtOddMom4Coeff (2 * k - 1) (2 * k) (2 * k + 1)
          (w0 r) (w1 r) (w2 r) (wm r) y (crtBest4Seq k u)
      M.det ≠ 0 ∧ M.rank = 4 := by
  classical
  obtain ⟨hm0a, hm0b⟩ := best4_mod_m0 k (by omega)
  obtain ⟨hm1a, hm1b⟩ := best4_mod_m1 k (by omega)
  obtain ⟨hm2a, hm2b⟩ := best4_mod_m2 k (by omega)
  obtain ⟨hne0, hne1, hne2⟩ := best4_distinct_residues k hk
  have hz0_0 : crtBest4Seq k 0 % (2 * k - 1) = 0 := by rw [(best4_vals k).1, Nat.zero_mod]
  have hz0_1 : crtBest4Seq k 0 % (2 * k) = 0 := by rw [(best4_vals k).1, Nat.zero_mod]
  have hz0_2 : crtBest4Seq k 0 % (2 * k + 1) = 0 := by rw [(best4_vals k).1, Nat.zero_mod]
  have h10 : crtBest4Seq k 1 % (2 * k - 1) = 0 := hm0a.symm.trans hz0_0
  have h30 : crtBest4Seq k 3 % (2 * k - 1) ≠ 0 := by rw [← hm0b]; exact hne0
  have h31 : crtBest4Seq k 3 % (2 * k) = 0 := hm1a.symm.trans hz0_1
  have h21 : crtBest4Seq k 2 % (2 * k) ≠ 0 := by rw [← hm1b]; exact hne1
  have h22 : crtBest4Seq k 2 % (2 * k + 1) = 0 := hm2a.symm.trans hz0_2
  have h32 : crtBest4Seq k 3 % (2 * k + 1) ≠ 0 := by rw [← hm2b]; exact hne2
  have hor := (odd_power_moments_frobenius_trap_and_best4_cure (K := K)).2
    (fun u => y (crtBest4Seq k u)) hy
  let use_y1 : Prop := (∑ u : Fin 4, (y (crtBest4Seq k u)) ^ 1) ≠ 0
  let w0 : Fin 4 → ℕ → K := fun r i => if r = 0 then (if i = 0 then 1 else 0) else 0
  let w1 : Fin 4 → ℕ → K := fun r j => if r = 1 then (if j = 0 then 1 else 0) else 0
  let w2 : Fin 4 → ℕ → K := fun r l => if r = 2 then (if l = 0 then 1 else 0) else 0
  let wm : Fin 4 → Fin 4 → K := fun r j =>
    if r = 3 then
      if use_y1 then (if j = 0 then 1 else 0) else (if j = 1 then 1 else 0)
    else 0
  refine ⟨w0, w1, w2, wm, ?_⟩
  let M : Matrix (Fin 4) (Fin 4) K := Matrix.of fun r u =>
    crtOddMom4Coeff (2 * k - 1) (2 * k) (2 * k + 1)
      (w0 r) (w1 r) (w2 r) (wm r) y (crtBest4Seq k u)
  have hM0 (u : Fin 4) : M 0 u = if crtBest4Seq k u % (2 * k - 1) = 0 then 1 else 0 := by
    have : (0 : Fin 4) ≠ 1 ∧ (0 : Fin 4) ≠ 2 ∧ (0 : Fin 4) ≠ 3 := by decide
    simp [M, crtOddMom4Coeff, crtBareCoeff, w0, w1, w2, wm, this.1, this.2.1, this.2.2]
  have hM1 (u : Fin 4) : M 1 u = if crtBest4Seq k u % (2 * k) = 0 then 1 else 0 := by
    have : (1 : Fin 4) ≠ 0 ∧ (1 : Fin 4) ≠ 2 ∧ (1 : Fin 4) ≠ 3 := by decide
    simp [M, crtOddMom4Coeff, crtBareCoeff, w0, w1, w2, wm, this.1, this.2.1, this.2.2]
  have hM2 (u : Fin 4) : M 2 u = if crtBest4Seq k u % (2 * k + 1) = 0 then 1 else 0 := by
    have : (2 : Fin 4) ≠ 0 ∧ (2 : Fin 4) ≠ 1 ∧ (2 : Fin 4) ≠ 3 := by decide
    simp [M, crtOddMom4Coeff, crtBareCoeff, w0, w1, w2, wm, this.1, this.2.1, this.2.2]
  have hM3 (u : Fin 4) : M 3 u =
      if use_y1 then (y (crtBest4Seq k u)) ^ 1 else (y (crtBest4Seq k u)) ^ 3 := by
    have : (3 : Fin 4) ≠ 0 ∧ (3 : Fin 4) ≠ 1 ∧ (3 : Fin 4) ≠ 2 := by decide
    by_cases hy1 : use_y1 <;>
      simp [M, crtOddMom4Coeff, crtBareCoeff, w0, w1, w2, wm, this.1, this.2.1, this.2.2, hy1]
  have hdet : M.det ≠ 0 := by
    intro hdet0
    obtain ⟨v, hv_ne, hv_zero⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet0
    have hrow0 : v 0 + v 1 = 0 := by
      have h := congrFun hv_zero 0
      simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_four, Pi.zero_apply, hM0,
        hz0_0, h10, hne0, h30, ↓reduceIte] at h
      linear_combination h
    have hrow1 : v 0 + v 3 = 0 := by
      have h := congrFun hv_zero 1
      simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_four, Pi.zero_apply, hM1,
        hz0_1, hne1, h21, h31, ↓reduceIte] at h
      linear_combination h
    have hrow2 : v 0 + v 2 = 0 := by
      have h := congrFun hv_zero 2
      simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_four, Pi.zero_apply, hM2,
        hz0_2, hne2, h22, h32, ↓reduceIte] at h
      linear_combination h
    have hv1 : v 1 = v 0 := (char2_eq_of_add_eq_zero hrow0).symm
    have hv2 : v 2 = v 0 := (char2_eq_of_add_eq_zero hrow2).symm
    have hv3 : v 3 = v 0 := (char2_eq_of_add_eq_zero hrow1).symm
    have hrow3 := congrFun hv_zero 3
    simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_four, Pi.zero_apply, hM3,
      hv1, hv2, hv3] at hrow3
    have hv0_zero : v 0 = 0 := by
      by_cases hy1 : use_y1
      · simp only [hy1, ↓reduceIte] at hrow3
        have hfac : ((∑ u : Fin 4, (y (crtBest4Seq k u)) ^ 1)) * v 0 = 0 := by
          simp only [Fin.sum_univ_four]
          linear_combination hrow3
        exact (mul_eq_zero.mp hfac).resolve_left hy1
      · simp only [hy1, ↓reduceIte] at hrow3
        have hy3_ne : (∑ u : Fin 4, (y (crtBest4Seq k u)) ^ 3) ≠ 0 :=
          hor.2.resolve_left hy1
        have hfac : ((∑ u : Fin 4, (y (crtBest4Seq k u)) ^ 3)) * v 0 = 0 := by
          simp only [Fin.sum_univ_four]
          linear_combination hrow3
        exact (mul_eq_zero.mp hfac).resolve_left hy3_ne
    apply hv_ne
    ext idx
    fin_cases idx <;> simp [hv1, hv2, hv3, hv0_zero]
  refine ⟨hdet, ?_⟩
  simpa using Matrix.rank_of_det_ne_zero hdet

private noncomputable def v3CauchyNullPoly
    {L : Type*} [CommRing L] {e : ℕ} (z y : Fin e → L) : L[X] :=
  ∑ j : Fin e, Polynomial.C (z j) *
    ∏ k ∈ Finset.univ.erase j, (Polynomial.X + Polynomial.C (y k))

private lemma v3_topBitCauchyMatrix_det_ne_zero
    {L : Type*} [Field L] [CharP L 2]
    {τ : L} {e : ℕ} (rowOff srcCoord : Fin e → L)
    (hrow_inj : Function.Injective rowOff) (hsrc_inj : Function.Injective srcCoord)
    (hdisj : ∀ i u : Fin e, (τ + rowOff i) + srcCoord u ≠ 0) :
    (topBitCauchyMatrix τ rowOff srcCoord).det ≠ 0 := by
  classical
  intro hdet0
  rcases Matrix.exists_mulVec_eq_zero_iff.mpr hdet0 with ⟨z, hz_ne, hz0⟩
  have he_pos : 1 ≤ e := by
    by_contra h0
    have he0 : e = 0 := by omega
    subst he0
    exact hz_ne (Subsingleton.elim z 0)
  have hex : ∃ j₀ : Fin e, z j₀ ≠ 0 := by
    by_contra h
    simp only [not_exists, not_not] at h
    exact hz_ne (funext h)
  rcases hex with ⟨j₀, hzj₀⟩
  have hP_ne : v3CauchyNullPoly z srcCoord ≠ 0 := by
    intro hP0
    have hev0 : (v3CauchyNullPoly z srcCoord).eval (srcCoord j₀) = 0 := by simp [hP0]
    have hev : (v3CauchyNullPoly z srcCoord).eval (srcCoord j₀) =
        z j₀ * ∏ k ∈ Finset.univ.erase j₀, (srcCoord j₀ + srcCoord k) := by
      simp only [v3CauchyNullPoly, Polynomial.eval_finsetSum, Polynomial.eval_mul,
        Polynomial.eval_C, Polynomial.eval_prod, Polynomial.eval_add, Polynomial.eval_X]
      rw [Finset.sum_eq_single j₀]
      · intro j _ hne
        have hmem : j₀ ∈ Finset.univ.erase j :=
          Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ j₀⟩
        rw [Finset.prod_eq_zero hmem (CharTwo.add_self_eq_zero (srcCoord j₀)), mul_zero]
      · intro hnot
        exact absurd (Finset.mem_univ j₀) hnot
    rw [hev] at hev0
    have hprod_ne : ∏ k ∈ Finset.univ.erase j₀, (srcCoord j₀ + srcCoord k) ≠ 0 := by
      refine Finset.prod_ne_zero_iff.mpr ?_
      intro k hk h0
      exact (Finset.ne_of_mem_erase hk) (hsrc_inj (char2_eq_of_add_eq_zero h0).symm)
    exact mul_ne_zero hzj₀ hprod_ne hev0
  have hP_deg : (v3CauchyNullPoly z srcCoord).natDegree ≤ e - 1 := by
    unfold v3CauchyNullPoly
    refine Polynomial.natDegree_sum_le_of_forall_le _ _ ?_
    intro j _
    refine le_trans (Polynomial.natDegree_C_mul_le (z j) _) ?_
    rw [Polynomial.natDegree_prod_of_monic _ _ (fun k _ => Polynomial.monic_X_add_C (srcCoord k))]
    simp [Finset.card_erase_of_mem (Finset.mem_univ j)]
  let xMap : Fin e → L := fun i => τ + rowOff i
  have hx_inj : Function.Injective xMap := fun a b hab => hrow_inj (add_left_cancel hab)
  let B : Finset L := Finset.univ.image xMap
  have hB_card : B.card = e := by
    rw [Finset.card_image_of_injective _ hx_inj, Finset.card_fin]
  have hsub : B ⊆ (v3CauchyNullPoly z srcCoord).roots.toFinset := by
    intro x hxB
    rcases Finset.mem_image.mp hxB with ⟨i, _, rfl⟩
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hP_ne, Polynomial.IsRoot]
    have hi := congrFun hz0 i
    simp only [topBitCauchyMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.zero_apply] at hi
    have hsum0 : ∑ j : Fin e, z j * (xMap i + srcCoord j)⁻¹ = 0 := by
      simpa only [mul_comm, xMap] using hi
    have hident : (∏ k : Fin e, (xMap i + srcCoord k)) *
        (∑ j : Fin e, z j * (xMap i + srcCoord j)⁻¹) =
        (v3CauchyNullPoly z srcCoord).eval (xMap i) := by
      rw [Finset.mul_sum]
      simp only [v3CauchyNullPoly, Polynomial.eval_finsetSum, Polynomial.eval_mul,
        Polynomial.eval_C, Polynomial.eval_prod, Polynomial.eval_add, Polynomial.eval_X]
      refine Finset.sum_congr rfl ?_
      intro j _
      rw [← Finset.mul_prod_erase Finset.univ (fun k => xMap i + srcCoord k) (Finset.mem_univ j)]
      calc ((xMap i + srcCoord j) * ∏ k ∈ Finset.univ.erase j, (xMap i + srcCoord k)) *
              (z j * (xMap i + srcCoord j)⁻¹)
          = z j * (∏ k ∈ Finset.univ.erase j, (xMap i + srcCoord k)) *
              ((xMap i + srcCoord j) * (xMap i + srcCoord j)⁻¹) := by ring
        _ = z j * ∏ k ∈ Finset.univ.erase j, (xMap i + srcCoord k) := by
              rw [mul_inv_cancel₀ (hdisj i j), mul_one]
    rw [← hident, hsum0, mul_zero]
  have hle : B.card ≤ e - 1 := by
    calc B.card
        ≤ (v3CauchyNullPoly z srcCoord).roots.toFinset.card := Finset.card_le_card hsub
      _ ≤ Multiset.card (v3CauchyNullPoly z srcCoord).roots := Multiset.toFinset_card_le _
      _ ≤ (v3CauchyNullPoly z srcCoord).natDegree := Polynomial.card_roots' _
      _ ≤ e - 1 := hP_deg
  rw [hB_card] at hle
  omega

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
  refine ⟨fun k hk y hy => crt_odd_mom4_best4_nonsingular_general k hk y hy, ?_⟩
  classical
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let K : Type := GaloisField 2 16
  let _ : Fintype K := Fintype.ofFinite K
  have hcharK : CharP K 2 := inferInstance
  have hcardK : Fintype.card K = 65536 := by
    rw [Fintype.card_eq_nat_card, GaloisField.card 2 16 (by norm_num)]
    norm_num
  let L_ext : Type := FiniteField.Extension K 2 2
  let _ : Fintype L_ext := Fintype.ofFinite L_ext
  have hfinrank : Module.finrank K L_ext = 2 := FiniteField.finrank_extension K 2 2
  have hcardL : Fintype.card L_ext = 4294967296 := by
    rw [Fintype.card_eq_nat_card, Module.natCard_eq_pow_finrank (K := K) (V := L_ext),
      ← Fintype.card_eq_nat_card, hcardK, hfinrank]
    norm_num
  have hcharL : CharP L_ext 2 :=
    charP_of_injective_algebraMap (algebraMap K L_ext).injective 2
  let imgK : Finset L_ext := Finset.univ.image (algebraMap K L_ext)
  have himg_le : imgK.card ≤ 65536 := by
    calc imgK.card ≤ (Finset.univ : Finset K).card := Finset.card_image_le
      _ = 65536 := by rw [Finset.card_univ, hcardK]
  have hcompl_pos : 0 < ((Finset.univ : Finset L_ext) \ imgK).card := by
    rw [Finset.card_sdiff_of_subset (Finset.subset_univ imgK), Finset.card_univ, hcardL]
    omega
  obtain ⟨τ, hτ_mem⟩ := Finset.card_pos.mp hcompl_pos
  have hτ_not_range : τ ∉ Set.range (algebraMap K L_ext) := by
    rintro ⟨x, rfl⟩
    have hmem_img : algebraMap K L_ext x ∈ imgK :=
      Finset.mem_image.mpr ⟨x, Finset.mem_univ x, rfl⟩
    exact (Finset.mem_sdiff.mp hτ_mem).2 hmem_img
  let eU : Fin (Fintype.card Kˣ) ≃ Kˣ := (Fintype.equivFin Kˣ).symm
  have hcardU : Fintype.card Kˣ = 65535 := by
    rw [Fintype.card_units, hcardK]
  let y : ℕ → K := fun s =>
    if hs : s < Fintype.card Kˣ then (eU ⟨s, hs⟩ : K) else (1 : K)
  have hy_nz : ∀ s < 4096, y s ≠ 0 := by
    intro s hs
    have hsU : s < Fintype.card Kˣ := by omega
    simp only [y, hsU, ↓reduceDIte]
    exact Units.ne_zero _
  have hy_inj : ∀ {a b : ℕ}, a < 4096 → b < 4096 → y a = y b → a = b := by
    intro a b ha hb hab
    have haU : a < Fintype.card Kˣ := by omega
    have hbU : b < Fintype.card Kˣ := by omega
    simp only [y, haU, hbU, ↓reduceDIte] at hab
    exact Fin.mk.inj (eU.injective (Units.ext hab))
  have hy_best4_inj : Function.Injective (fun u : Fin 4 => y (crtBest4Seq 8 u)) := by
    intro i j hij
    have hlt : ∀ u : Fin 4, crtBest4Seq 8 u < 4096 := by
      intro u; fin_cases u <;> simp [crtBest4Seq]
    have hseq_eq : crtBest4Seq 8 i = crtBest4Seq 8 j := hy_inj (hlt i) (hlt j) hij
    fin_cases i <;> fin_cases j <;> simp [crtBest4Seq] at hseq_eq ⊢
  obtain ⟨w0, w1, w2, wm, hdet_best4, _⟩ :=
    crt_odd_mom4_best4_nonsingular_general (K := K) 8 (by norm_num) y hy_best4_inj
  let eK : Fin (Fintype.card K) ≃ K := (Fintype.equivFin K).symm
  let rowOff : Fin 64 → K := fun i => eK ⟨i.1, by omega⟩
  have hrow_inj : Function.Injective rowOff := by
    intro i j hij
    exact Fin.ext (Fin.mk.inj (eK.injective hij))
  refine ⟨K, L_ext, inferInstance, inferInstance, hcharK,
    inferInstance, inferInstance, hcharL, inferInstance,
    τ, y, w0, w1, w2, wm, rowOff,
    hcardK, hcardL, hτ_not_range, hy_nz, hy_inj, ?_, hdet_best4, hrow_inj, ?_⟩
  · intro bw0 bw1 bw2
    have hsing := (crt_best4_kernel_singular_without_moments (F := K) 8 (by norm_num)).2.2.2.2
      bw0 bw1 bw2
    simpa using hsing
  · intro sSeq hs_inj hs_lt
    let rowL : Fin 64 → L_ext := fun i => algebraMap K L_ext (rowOff i)
    let colL : Fin 64 → L_ext := fun u => algebraMap K L_ext (y (sSeq u))
    have hcol_inj : Function.Injective colL := by
      intro u v huv
      have hy_eq : y (sSeq u) = y (sSeq v) := (algebraMap K L_ext).injective huv
      exact hs_inj (hy_inj (hs_lt u) (hs_lt v) hy_eq)
    have hrowL_inj : Function.Injective rowL :=
      (algebraMap K L_ext).injective.comp hrow_inj
    have hdisj : ∀ i u : Fin 64, (τ + rowL i) + colL u ≠ 0 := by
      intro i u h0
      have hτ_eq : τ = algebraMap K L_ext (rowOff i + y (sSeq u)) := by
        have h1 : τ + (rowL i + colL u) = 0 := by rw [← add_assoc]; exact h0
        have h2 := char2_eq_of_add_eq_zero h1
        rw [h2, map_add]
      exact hτ_not_range ⟨rowOff i + y (sSeq u), hτ_eq.symm⟩
    exact v3_topBitCauchyMatrix_det_ne_zero rowL colL hrowL_inj hcol_inj hdisj

end ServalV2Bounds
