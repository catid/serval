module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Algebra.Group.Subgroup.Basic
public import Mathlib.Algebra.Polynomial.AlgebraMap
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Div
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Data.Fin.Tuple.Basic
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Finset.Powerset
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.FieldTheory.Finite.Extension
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.FieldTheory.Minpoly.Field
public import Mathlib.LinearAlgebra.Basis.Basic
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Dimension.Finite
public import Mathlib.LinearAlgebra.FiniteDimensional.Basic
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

/-!
# Hybrid Rolling + Sticky-Tail Cauchy Overflow Singularity & Conditional Window Recovery

Formal proofs of all four theorems in Section 4 of `Challenge.lean`:
- `naive_mixed_rolling_cauchy_two_erasure_singularity`
- `mixed_rolling_nullvector_cauchy_bad_label_bound`
- `sticky_tail_frozen_cursor_cauchy_mds_recovery`
- `nonvacuous_gf32_hybrid_rolling_cauchy_and_sticky_tail`
-/

open scoped BigOperators Matrix Polynomial

namespace ServalV2Bounds

/-! ### Public Exposed Definitions (Identical to `Challenge.lean`) -/

/-- Shift-and-reduce step in `GF(2^8) = GF(2)[x] / (x^8 + x^4 + x^3 + x^2 + 1)` (`0x11D`). -/
@[expose] def servalGf8Step0x11D (p a b : UInt32) : UInt32 × UInt32 × UInt32 :=
  (if (b &&& 1) == 1 then p ^^^ a else p,
   ((a <<< 1) &&& 0xFF) ^^^ (if (a &&& 0x80) != 0 then 0x1D else 0), b >>> 1)

/-- Multiplication in `GF(2^8)` modulo `0x11D`. -/
@[expose] def servalGf8Mul0x11D (a b : UInt32) : UInt32 :=
  let s1 := servalGf8Step0x11D 0 (a &&& 0xFF) (b &&& 0xFF)
  let s2 := servalGf8Step0x11D s1.1 s1.2.1 s1.2.2; let s3 := servalGf8Step0x11D s2.1 s2.2.1 s2.2.2
  let s4 := servalGf8Step0x11D s3.1 s3.2.1 s3.2.2; let s5 := servalGf8Step0x11D s4.1 s4.2.1 s4.2.2
  let s6 := servalGf8Step0x11D s5.1 s5.2.1 s5.2.2; let s7 := servalGf8Step0x11D s6.1 s6.2.1 s6.2.2
  (servalGf8Step0x11D s7.1 s7.2.1 s7.2.2).1

/-- Multiplication in `GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20)`. -/
@[expose] def servalGf16Mul0x20 (a b : UInt32) : UInt32 :=
  let a0 := a &&& 0xFF; let a1 := (a >>> 8) &&& 0xFF; let b0 := b &&& 0xFF; let b1 := (b >>> 8) &&& 0xFF
  let p0 := servalGf8Mul0x11D a0 b0; let p1 := servalGf8Mul0x11D 0x20 (servalGf8Mul0x11D a1 b1)
  (p0 ^^^ p1) ||| ((p0 ^^^ servalGf8Mul0x11D (a0 ^^^ a1) (b0 ^^^ b1)) <<< 8)

/-- Multiplication in Serval's canonical `GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000)` tower. -/
@[expose] def servalTower32Mul (a b : UInt32) : UInt32 :=
  let a0 := a &&& 0xFFFF; let a1 := (a >>> 16) &&& 0xFFFF; let b0 := b &&& 0xFFFF; let b1 := (b >>> 16) &&& 0xFFFF
  let p0 := servalGf16Mul0x20 a0 b0; let p1 := servalGf16Mul0x20 0x2000 (servalGf16Mul0x20 a1 b1)
  (p0 ^^^ p1) ||| ((p0 ^^^ servalGf16Mul0x20 (a0 ^^^ a1) (b0 ^^^ b1)) <<< 16)

/-- `2 × 2` mixed recovery matrix combining one rolling parity row `(a, b)` with one Cauchy
overflow row `((x + y₀)⁻¹, (x + y₁)⁻¹)` on two erased source packets at coordinates `(y₀, y₁)`. -/
@[expose] noncomputable def hybridMixed2x2
    {L : Type*} [Field L] (a b x y₀ y₁ : L) : Matrix (Fin 2) (Fin 2) L :=
  Matrix.of ![![a, b], ![(x + y₀)⁻¹, (x + y₁)⁻¹]]

/-- Cleared Cauchy-orthogonality polynomial `P_z(X) = ∑_j z_j ∏_{k ≠ j} (X + y_k) ∈ L[X]`
for a right-nullvector `z : Fin e → L` against erased source coordinates `y : Fin e → L`. -/
@[expose] noncomputable def cauchyNullClearedPoly
    {L : Type*} [CommRing L] {e : ℕ} (z y : Fin e → L) : L[X] :=
  ∑ j : Fin e, Polynomial.C (z j) *
    ∏ k ∈ Finset.univ.erase j, (Polynomial.X + Polynomial.C (y k))

/-- Top-bit-separated `m × w` Cauchy overflow matrix `C_{i,j} = ((τ + rowOff i) + srcCoord j)⁻¹`,
modeling `x_k = 0x80000000 | k = τ + rowOff_i` (`τ ∉ H`, `rowOff_i ∈ H`) and
`y_s = s mod 2^31 = srcCoord_j` (`srcCoord_j ∈ H`). -/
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

/-- Execute a burst of `m` sticky-tail repair emissions (`req_tail = true`) at a fixed endpoint. -/
@[expose] def hybridStickyTailBurst (rolling_budget : ℕ) :
    HybridStickyState → ℕ → HybridStickyState
  | st, 0 => st
  | st, m + 1 =>
      hybridStickyTailBurst rolling_budget (hybridEmitStep rolling_budget true st).1 m

/-! ### Private Characteristic-2 & Cauchy Helpers -/

private lemma charTwo_add_eq_zero_iff {R : Type*} [Ring R] [CharP R 2] {u v : R} :
    u + v = 0 ↔ u = v := by
  constructor
  · intro h
    calc u = u + (v + v) := by rw [CharTwo.add_self_eq_zero, add_zero]
      _ = (u + v) + v := by rw [add_assoc]
      _ = v := by rw [h, zero_add]
  · intro h
    subst h
    exact CharTwo.add_self_eq_zero u

private lemma charTwo_sub_eq_add {R : Type*} [Ring R] [CharP R 2] (u v : R) :
    u - v = u + v := by
  have hneg : -v = v := charTwo_add_eq_zero_iff.mp (neg_add_cancel v)
  rw [sub_eq_add_neg, hneg]

private lemma topBit_coset_add_ne_zero
    {L : Type*} [Field L] [CharP L 2]
    (H : AddSubgroup L) {τ r y : L} (hτ : τ ∉ H) (hr : r ∈ H) (hy : y ∈ H) :
    (τ + r) + y ≠ 0 := by
  intro h0
  have hτ_eq : τ = r + y := by
    apply charTwo_add_eq_zero_iff.mp
    simpa [add_assoc] using h0
  exact hτ (hτ_eq ▸ H.add_mem hr hy)

/-! ### 1. Theorem A: Naive Mixed Rolling+Cauchy 2-Erasure Singularity Counterexample -/

/-- **Naive Mixed Rolling+Cauchy 2-Erasure Singularity & `GF(2^32)` Counterexample:**
1. Over any characteristic-2 field `L`, a `2 × 2` mixed recovery matrix `hybridMixed2x2 a b x y₀ y₁`
   with `x + y₀ ≠ 0` and `x + y₁ ≠ 0` is singular iff `a * (x + y₀) = b * (x + y₁)`
   (equivalently `(a + b) * x = a * y₀ + b * y₁`).
2. Top-bit domain separation (`τ ∉ H`, `y₀ ≠ y₁` in `H`, `r ∈ H`, `x = τ + r`) eliminates zero
   Cauchy denominators (`x + y₀ ≠ 0`, `x + y₁ ≠ 0`), yet for every such `(y₀, y₁, r)` there exist
   nonzero distinct rolling weights `a, b ∈ L` (`a ≠ 0`, `b ≠ 0`, `a ≠ b`) making
   `hybridMixed2x2 a b x y₀ y₁` singular and admitting distinct 2-packet source vectors
   `d₁ ≠ d₂ : Fin 2 → L` with identical rolling and Cauchy repair equations.
3. In Serval's canonical `0x11D / 0x20 / 0x2000` `GF(2^32)` tower, the concrete 2-erasure pattern
   `s₀ = 4121`, `s₁ = 12791`, top-bit Cauchy label `x₆₀ = 0x8000003c` (`k = 60`), and rolling row
   `(a, b) = (0xc7d49780, 0x8ecb4d74)` with Cauchy inverses `(c, d) = (0xc398e5b6, 0x9af17028)`
   satisfies `a * (x₆₀ ⊕ 4121) = 0x2e9124da = b * (x₆₀ ⊕ 12791)` and `a * d ⊕ b * c = 0`. -/
theorem naive_mixed_rolling_cauchy_two_erasure_singularity
    {L : Type*} [Field L] [CharP L 2]
    (H : AddSubgroup L) (τ : L) (hτ : τ ∉ H)
    (y₀ y₁ r : L) (hy₀ : y₀ ∈ H) (hy₁ : y₁ ∈ H) (hr : r ∈ H) (hy_ne : y₀ ≠ y₁) :
    (∀ a b x : L, x + y₀ ≠ 0 → x + y₁ ≠ 0 →
      ((hybridMixed2x2 a b x y₀ y₁).det = 0 ↔ a * (x + y₀) = b * (x + y₁)) ∧
      (a * (x + y₀) = b * (x + y₁) ↔ (a + b) * x = a * y₀ + b * y₁)) ∧
    (∃ a b : L,
      let x := τ + r
      a ≠ 0 ∧ b ≠ 0 ∧ a ≠ b ∧ x + y₀ ≠ 0 ∧ x + y₁ ≠ 0 ∧
      (hybridMixed2x2 a b x y₀ y₁).det = 0 ∧
      ∃ d₁ d₂ : Fin 2 → L, d₁ ≠ d₂ ∧
        hybridMixed2x2 a b x y₀ y₁ *ᵥ d₁ = hybridMixed2x2 a b x y₀ y₁ *ᵥ d₂) ∧
    ((0x8000003c : UInt32) >>> 31 = 1 ∧
      (4121 : UInt32) >>> 31 = 0 ∧
      (12791 : UInt32) >>> 31 = 0 ∧
      servalTower32Mul (0x8000003c ^^^ 4121) 0xc398e5b6 = 1 ∧
      servalTower32Mul (0x8000003c ^^^ 12791) 0x9af17028 = 1 ∧
      servalTower32Mul 0xc7d49780 (0x8000003c ^^^ 4121) = 0x2e9124da ∧
      servalTower32Mul 0x8ecb4d74 (0x8000003c ^^^ 12791) = 0x2e9124da ∧
      (servalTower32Mul 0xc7d49780 0x9af17028 ^^^ servalTower32Mul 0x8ecb4d74 0xc398e5b6) = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro a b x hx0 hx1
    have hdet : (hybridMixed2x2 a b x y₀ y₁).det = a * (x + y₁)⁻¹ + b * (x + y₀)⁻¹ := by
      simp [hybridMixed2x2, Matrix.det_fin_two, charTwo_sub_eq_add]
    have hlin : (a * (x + y₀) + b * (x + y₁)) + ((a + b) * x + (a * y₀ + b * y₁)) = 0 := by
      calc (a * (x + y₀) + b * (x + y₁)) + ((a + b) * x + (a * y₀ + b * y₁))
          = (a * x + a * x) + (b * x + b * x) + (a * y₀ + a * y₀) + (b * y₁ + b * y₁) := by ring
        _ = 0 := by simp [CharTwo.add_self_eq_zero]
    constructor
    · rw [hdet, charTwo_add_eq_zero_iff]
      constructor
      · intro h
        have h1 : a * (x + y₁)⁻¹ * ((x + y₀) * (x + y₁)) =
            b * (x + y₀)⁻¹ * ((x + y₀) * (x + y₁)) := by rw [h]
        have hL : a * (x + y₁)⁻¹ * ((x + y₀) * (x + y₁)) = a * (x + y₀) := by
          calc a * (x + y₁)⁻¹ * ((x + y₀) * (x + y₁))
              = a * (x + y₀) * ((x + y₁)⁻¹ * (x + y₁)) := by ring
            _ = a * (x + y₀) := by rw [inv_mul_cancel₀ hx1, mul_one]
        have hR : b * (x + y₀)⁻¹ * ((x + y₀) * (x + y₁)) = b * (x + y₁) := by
          calc b * (x + y₀)⁻¹ * ((x + y₀) * (x + y₁))
              = b * (x + y₁) * ((x + y₀)⁻¹ * (x + y₀)) := by ring
            _ = b * (x + y₁) := by rw [inv_mul_cancel₀ hx0, mul_one]
        rwa [hL, hR] at h1
      · intro h
        have h1 : a * (x + y₀) * ((x + y₀)⁻¹ * (x + y₁)⁻¹) =
            b * (x + y₁) * ((x + y₀)⁻¹ * (x + y₁)⁻¹) := by rw [h]
        have hL : a * (x + y₀) * ((x + y₀)⁻¹ * (x + y₁)⁻¹) = a * (x + y₁)⁻¹ := by
          calc a * (x + y₀) * ((x + y₀)⁻¹ * (x + y₁)⁻¹)
              = a * (x + y₁)⁻¹ * ((x + y₀) * (x + y₀)⁻¹) := by ring
            _ = a * (x + y₁)⁻¹ := by rw [mul_inv_cancel₀ hx0, mul_one]
        have hR : b * (x + y₁) * ((x + y₀)⁻¹ * (x + y₁)⁻¹) = b * (x + y₀)⁻¹ := by
          calc b * (x + y₁) * ((x + y₀)⁻¹ * (x + y₁)⁻¹)
              = b * (x + y₀)⁻¹ * ((x + y₁) * (x + y₁)⁻¹) := by ring
            _ = b * (x + y₀)⁻¹ := by rw [mul_inv_cancel₀ hx1, mul_one]
        rwa [hL, hR] at h1
    · rw [← charTwo_add_eq_zero_iff (u := a * (x + y₀)) (v := b * (x + y₁)),
          ← charTwo_add_eq_zero_iff (u := (a + b) * x) (v := a * y₀ + b * y₁)]
      have heq := charTwo_add_eq_zero_iff.mp hlin
      rw [heq]
  · have hx0 : (τ + r) + y₀ ≠ 0 := topBit_coset_add_ne_zero H hτ hr hy₀
    have hx1 : (τ + r) + y₁ ≠ 0 := topBit_coset_add_ne_zero H hτ hr hy₁
    refine ⟨(τ + r) + y₁, (τ + r) + y₀, hx1, hx0, ?_, hx0, hx1, ?_, ?_⟩
    · intro hab
      exact hy_ne (add_left_cancel hab).symm
    · simp only [hybridMixed2x2, Matrix.det_fin_two_of, charTwo_sub_eq_add]
      rw [mul_inv_cancel₀ hx1, mul_inv_cancel₀ hx0, CharTwo.add_self_eq_zero]
    · refine ⟨![(τ + r) + y₀, (τ + r) + y₁], ![0, 0], ?_, ?_⟩
      · intro heq
        have h00 := congrFun heq 0
        simp at h00
        exact hx0 h00
      · ext i
        fin_cases i
        · simp only [Fin.zero_eta, hybridMixed2x2, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
            Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero, add_zero]
          rw [mul_comm ((τ + r) + y₁) ((τ + r) + y₀), CharTwo.add_self_eq_zero]
        · simp only [Fin.mk_one, hybridMixed2x2, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
            Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero, add_zero]
          rw [inv_mul_cancel₀ hx0, inv_mul_cancel₀ hx1, CharTwo.add_self_eq_zero]
  · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ### 2. Theorem A2: Cleared-Denominator Root Bound on Mixed Rolling+Cauchy Collisions -/

/-- **Cleared-Denominator Degree Ceiling on Mixed Rolling+Cauchy Collisions:**
Over any characteristic-2 field `L`, for every nonzero vector `z : Fin e → L` (`z ≠ 0`, such as
a nonzero right-nullvector of a rank-deficient rolling subsystem) and injective missing-source
coordinates `y : Fin e → L`, the cleared polynomial `P_z = cauchyNullClearedPoly z y` is nonzero,
has `P_z.natDegree ≤ e - 1`, satisfies `∑_j z_j (x + y_j)⁻¹ = 0 ↔ P_z.eval x = 0` for all
`x ∉ range y`, and therefore at most `e - 1` Cauchy row labels `x ∈ L` outside `range y` can
ever annihilate `z` (so when `z` is a nonzero right-nullvector of prior rows, failure of a Cauchy
row label `x ∉ range y` to advance row-space rank implies annihilation of `z`, limiting rank-stalling
labels outside `range y` to at most `e - 1`). -/
theorem mixed_rolling_nullvector_cauchy_bad_label_bound
    {L : Type*} [Field L] [CharP L 2]
    {e : ℕ} (z y : Fin e → L) (hz : z ≠ 0) (hy : Function.Injective y) :
    let P := cauchyNullClearedPoly z y
    P ≠ 0 ∧
    P.natDegree ≤ e - 1 ∧
    (∀ x : L, (∀ j : Fin e, x + y j ≠ 0) →
      ((∑ j : Fin e, z j * (x + y j)⁻¹ = 0) ↔ P.eval x = 0)) ∧
    (∀ B : Finset L,
      (∀ x ∈ B, (∀ j : Fin e, x + y j ≠ 0) ∧ ∑ j : Fin e, z j * (x + y j)⁻¹ = 0) →
      B.card ≤ e - 1) := by
  classical
  dsimp only
  have hex : ∃ j₀ : Fin e, z j₀ ≠ 0 := by
    by_contra h
    simp only [not_exists, not_not] at h
    exact hz (funext h)
  rcases hex with ⟨j₀, hzj₀⟩
  have hP_ne : cauchyNullClearedPoly z y ≠ 0 := by
    intro hP0
    have hev0 : (cauchyNullClearedPoly z y).eval (y j₀) = 0 := by simp [hP0]
    have hev : (cauchyNullClearedPoly z y).eval (y j₀) =
        z j₀ * ∏ k ∈ Finset.univ.erase j₀, (y j₀ + y k) := by
      simp only [cauchyNullClearedPoly, Polynomial.eval_finsetSum, Polynomial.eval_mul,
        Polynomial.eval_C, Polynomial.eval_prod, Polynomial.eval_add, Polynomial.eval_X]
      rw [Finset.sum_eq_single j₀]
      · intro j _ hne
        have hmem : j₀ ∈ Finset.univ.erase j :=
          Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ j₀⟩
        have hprod0 : ∏ k ∈ Finset.univ.erase j, (y j₀ + y k) = 0 :=
          Finset.prod_eq_zero hmem (CharTwo.add_self_eq_zero (y j₀))
        rw [hprod0, mul_zero]
      · intro hnot
        exact absurd (Finset.mem_univ j₀) hnot
    rw [hev] at hev0
    have hprod_ne : ∏ k ∈ Finset.univ.erase j₀, (y j₀ + y k) ≠ 0 := by
      refine Finset.prod_ne_zero_iff.mpr ?_
      intro k hk
      have hkj : k ≠ j₀ := Finset.ne_of_mem_erase hk
      intro h0
      exact hkj (hy (charTwo_add_eq_zero_iff.mp h0).symm)
    exact mul_ne_zero hzj₀ hprod_ne hev0
  have hP_deg : (cauchyNullClearedPoly z y).natDegree ≤ e - 1 := by
    unfold cauchyNullClearedPoly
    refine Polynomial.natDegree_sum_le_of_forall_le _ _ ?_
    intro j _
    refine le_trans (Polynomial.natDegree_C_mul_le (z j) _) ?_
    rw [Polynomial.natDegree_prod_of_monic _ _ (fun k _ => Polynomial.monic_X_add_C (y k))]
    simp [Finset.card_erase_of_mem (Finset.mem_univ j)]
  have hP_iff : ∀ x : L, (∀ j : Fin e, x + y j ≠ 0) →
      ((∑ j : Fin e, z j * (x + y j)⁻¹ = 0) ↔ (cauchyNullClearedPoly z y).eval x = 0) := by
    intro x hden
    have hP_prod : ∏ k : Fin e, (x + y k) ≠ 0 :=
      Finset.prod_ne_zero_iff.mpr (fun k _ => hden k)
    have hident : (∏ k : Fin e, (x + y k)) * (∑ j : Fin e, z j * (x + y j)⁻¹) =
        (cauchyNullClearedPoly z y).eval x := by
      rw [Finset.mul_sum]
      simp only [cauchyNullClearedPoly, Polynomial.eval_finsetSum, Polynomial.eval_mul,
        Polynomial.eval_C, Polynomial.eval_prod, Polynomial.eval_add, Polynomial.eval_X]
      refine Finset.sum_congr rfl ?_
      intro j _
      have hsplit : (∏ k : Fin e, (x + y k)) =
          (x + y j) * ∏ k ∈ Finset.univ.erase j, (x + y k) :=
        (Finset.mul_prod_erase Finset.univ (fun k => x + y k) (Finset.mem_univ j)).symm
      rw [hsplit]
      calc ((x + y j) * ∏ k ∈ Finset.univ.erase j, (x + y k)) * (z j * (x + y j)⁻¹)
          = z j * (∏ k ∈ Finset.univ.erase j, (x + y k)) * ((x + y j) * (x + y j)⁻¹) := by ring
        _ = z j * ∏ k ∈ Finset.univ.erase j, (x + y k) := by
              rw [mul_inv_cancel₀ (hden j), mul_one]
    rw [← hident]
    exact ⟨fun h => by rw [h, mul_zero], fun h => (mul_eq_zero.mp h).resolve_left hP_prod⟩
  refine ⟨hP_ne, hP_deg, hP_iff, ?_⟩
  intro B hB
  have hsub : B ⊆ (cauchyNullClearedPoly z y).roots.toFinset := by
    intro x hx
    rcases hB x hx with ⟨hden, hsum⟩
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hP_ne, Polynomial.IsRoot]
    exact (hP_iff x hden).mp hsum
  calc B.card
      ≤ (cauchyNullClearedPoly z y).roots.toFinset.card := Finset.card_le_card hsub
    _ ≤ Multiset.card (cauchyNullClearedPoly z y).roots := Multiset.toFinset_card_le _
    _ ≤ (cauchyNullClearedPoly z y).natDegree := Polynomial.card_roots' _
    _ ≤ e - 1 := hP_deg

/-! ### 3. Theorem B: Sticky-Tail Frozen-Cursor Transition & Conditional Window Uniqueness -/

private lemma stickyTailBurst_invariants (rolling_budget : ℕ) :
    ∀ (m : ℕ) (st : HybridStickyState),
      (hybridStickyTailBurst rolling_budget st m).rolling_next = st.rolling_next ∧
      (hybridStickyTailBurst rolling_budget st m).cauchy_next = st.cauchy_next + m ∧
      (1 ≤ m → (hybridStickyTailBurst rolling_budget st m).tail_mode = true)
  | 0, st => ⟨rfl, by simp [hybridStickyTailBurst], fun h => absurd h (Nat.not_succ_le_zero 0)⟩
  | m + 1, st => by
      have hstep : (hybridEmitStep rolling_budget true st).1 =
          { st with cauchy_next := st.cauchy_next + 1, tail_mode := true } := by
        simp [hybridEmitStep]
      rcases stickyTailBurst_invariants rolling_budget m
        { st with cauchy_next := st.cauchy_next + 1, tail_mode := true } with ⟨hr, hc, ht⟩
      refine ⟨?_, ?_, ?_⟩
      · simpa [hybridStickyTailBurst, hstep] using hr
      · simp only [hybridStickyTailBurst, hstep, hc]
        omega
      · intro _
        cases m with
        | zero => simp [hybridStickyTailBurst, hstep]
        | succ m' =>
            simpa [hybridStickyTailBurst, hstep] using ht (Nat.succ_le_succ (Nat.zero_le m'))

/-- **Sticky-Tail Frozen-Cursor Cauchy Overflow Transition & Conditional Window Uniqueness:**
Over any characteristic-2 field `L` with additive subgroup `H < L` (modeling the 31-bit `MSB = 0`
hyperplane) and top-bit coset shift `τ ∈ L \ H` (`0x80000000`):
1. Transition model: executing an `m`-step requested-tail burst
   `hybridStickyTailBurst rolling_budget st m` freezes `rolling_next`, advances `cauchy_next` by
   `m`, and for `m ≥ 1` sets `tail_mode = true`, makes one subsequent non-explicit
   `hybridEmitStep` emit Cauchy ordinal `st.cauchy_next + m` without advancing `rolling_next`, and
   resets `tail_mode = false` upon `hybridAddSourceStep` (modeling the sticky-latch state machine
   rather than arbitrary C++ event traces).
2. Every square `e × e` top-bit Cauchy overflow matrix `topBitCauchyMatrix τ rowOffE srcCoordE`
   with injective `rowOffE, srcCoordE : Fin e → L` inside `H` has all denominators nonzero and
   `det ≠ 0`.
3. Conditional full-window injectivity: for every active window of size `w`, erasure set
   `E ⊆ Fin w` with `|E| ≤ m`, and injective `rowOff : Fin m → L` and `srcCoord : Fin w → L` in
   `H`, any two candidate windows `u₁, u₂` that agree on all surviving source symbols outside `E`
   (`∀ j ∉ E, u₁ j = u₂ j`) and produce identical Cauchy repair observations coincide (`u₁ = u₂`). -/
theorem sticky_tail_frozen_cursor_cauchy_mds_recovery
    {L : Type*} [Field L] [CharP L 2]
    (H : AddSubgroup L) (τ : L) (hτ : τ ∉ H) :
    (∀ (rolling_budget m : ℕ) (st : HybridStickyState),
      let st' := hybridStickyTailBurst rolling_budget st m
      st'.rolling_next = st.rolling_next ∧
      st'.cauchy_next = st.cauchy_next + m ∧
      (1 ≤ m → st'.tail_mode = true ∧
        (hybridEmitStep rolling_budget false st').1.rolling_next = st.rolling_next ∧
        (hybridEmitStep rolling_budget false st').2 = Sum.inr (st.cauchy_next + m) ∧
        (hybridAddSourceStep st').tail_mode = false)) ∧
    (∀ {e : ℕ} (rowOffE srcCoordE : Fin e → L),
      Function.Injective rowOffE → Function.Injective srcCoordE →
      (∀ i, rowOffE i ∈ H) → (∀ j, srcCoordE j ∈ H) →
      (∀ i j, (τ + rowOffE i) + srcCoordE j ≠ 0) ∧
      (topBitCauchyMatrix τ rowOffE srcCoordE).det ≠ 0) ∧
    (∀ {m w : ℕ} (rowOff : Fin m → L) (srcCoord : Fin w → L),
      Function.Injective rowOff → Function.Injective srcCoord →
      (∀ i, rowOff i ∈ H) → (∀ j, srcCoord j ∈ H) →
      ∀ (E : Finset (Fin w)), E.card ≤ m →
      ∀ (u₁ u₂ : Fin w → L),
        (∀ j ∉ E, u₁ j = u₂ j) →
        topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₁ = topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₂ →
        u₁ = u₂) := by
  classical
  have hrec : ∀ {m w : ℕ} (rowOff : Fin m → L) (srcCoord : Fin w → L),
      Function.Injective rowOff → Function.Injective srcCoord →
      (∀ i, rowOff i ∈ H) → (∀ j, srcCoord j ∈ H) →
      ∀ (E : Finset (Fin w)), E.card ≤ m →
      ∀ (u₁ u₂ : Fin w → L),
        (∀ j ∉ E, u₁ j = u₂ j) →
        topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₁ = topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₂ →
        u₁ = u₂ := by
    intro m w rowOff srcCoord hrow_inj hsrc_inj hrowH hsrcH E hEm u₁ u₂ hagree hmul
    by_contra hne
    have hex_j : ∃ j₀ : Fin w, u₁ j₀ ≠ u₂ j₀ := by
      by_contra hall
      simp only [not_exists, not_not] at hall
      exact hne (funext hall)
    rcases hex_j with ⟨j₀, hj₀_ne⟩
    have hj₀E : j₀ ∈ E := by
      by_contra hjnot
      exact hj₀_ne (hagree j₀ hjnot)
    have hE_pos : 1 ≤ E.card := Finset.card_pos.mpr ⟨j₀, hj₀E⟩
    let eqv : E ≃ Fin E.card := E.equivFin
    let z : Fin E.card → L := fun k => u₁ (eqv.symm k).1 + u₂ (eqv.symm k).1
    let y : Fin E.card → L := fun k => srcCoord (eqv.symm k).1
    have hz_ne : z ≠ 0 := by
      intro hz0
      have hk := congrFun hz0 (eqv ⟨j₀, hj₀E⟩)
      simp only [z, Equiv.symm_apply_apply, Pi.zero_apply] at hk
      exact hj₀_ne (charTwo_add_eq_zero_iff.mp hk)
    have hy_inj : Function.Injective y := by
      intro a b hab
      exact eqv.symm.injective (Subtype.ext (hsrc_inj hab))
    rcases mixed_rolling_nullvector_cauchy_bad_label_bound z y hz_ne hy_inj with
      ⟨_, _, _, hB_bound⟩
    let xMap : Fin m → L := fun i => τ + rowOff i
    have hx_inj : Function.Injective xMap := fun a b hab => hrow_inj (add_left_cancel hab)
    let B : Finset L := Finset.univ.image xMap
    have hB_card : B.card = m := by
      rw [Finset.card_image_of_injective _ hx_inj, Finset.card_fin]
    have hB_ok : ∀ x ∈ B, (∀ k : Fin E.card, x + y k ≠ 0) ∧
        ∑ k : Fin E.card, z k * (x + y k)⁻¹ = 0 := by
      intro x hxB
      rcases Finset.mem_image.mp hxB with ⟨i, _, rfl⟩
      refine ⟨fun k => topBit_coset_add_ne_zero H hτ (hrowH i) (hsrcH (eqv.symm k).1), ?_⟩
      have hrow_eq := congrFun hmul i
      have hdiff0 : ((topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₁) i) +
          ((topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₂) i) = 0 :=
        charTwo_add_eq_zero_iff.mpr hrow_eq
      have hsum_w : ((topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₁) i) +
          ((topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₂) i) =
          ∑ j : Fin w, (u₁ j + u₂ j) * ((xMap i + srcCoord j)⁻¹) := by
        simp only [topBitCauchyMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply, xMap]
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl ?_
        intro j _
        ring
      rw [hsum_w] at hdiff0
      have hsum_E : ∑ j : Fin w, (u₁ j + u₂ j) * ((xMap i + srcCoord j)⁻¹) =
          ∑ j ∈ E, (u₁ j + u₂ j) * ((xMap i + srcCoord j)⁻¹) := by
        symm
        refine Finset.sum_subset (Finset.subset_univ E) ?_
        intro j _ hjnot
        rw [hagree j hjnot, CharTwo.add_self_eq_zero, zero_mul]
      rw [hsum_E] at hdiff0
      have hsum_eqv : ∑ k : Fin E.card, z k * (xMap i + y k)⁻¹ =
          ∑ j ∈ E, (u₁ j + u₂ j) * ((xMap i + srcCoord j)⁻¹) := by
        refine Finset.sum_bij (fun (k : Fin E.card) _ => (eqv.symm k).1)
          (fun k _ => (eqv.symm k).2)
          (fun a _ b _ h => eqv.symm.injective (Subtype.ext h))
          (fun j hj => ⟨eqv ⟨j, hj⟩, Finset.mem_univ _, by simp⟩)
          (fun _ _ => rfl)
      rw [hsum_eqv]
      exact hdiff0
    have hle : B.card ≤ E.card - 1 := hB_bound B hB_ok
    rw [hB_card] at hle
    omega
  refine ⟨?_, ?_, hrec⟩
  · intro rolling_budget m st
    rcases stickyTailBurst_invariants rolling_budget m st with ⟨hr, hc, ht⟩
    refine ⟨hr, hc, ?_⟩
    intro hm
    have htm : (hybridStickyTailBurst rolling_budget st m).tail_mode = true := ht hm
    refine ⟨htm, ?_, ?_, rfl⟩
    · simp [hybridEmitStep, htm, hr]
    · simp [hybridEmitStep, htm, hc]
  · intro e rowOffE srcCoordE hrow_inj hsrc_inj hrowH hsrcH
    refine ⟨fun i j => topBit_coset_add_ne_zero H hτ (hrowH i) (hsrcH j), ?_⟩
    intro hdet0
    rcases Matrix.exists_mulVec_eq_zero_iff.mpr hdet0 with ⟨v, hv_ne, hv0⟩
    have huniv : (Finset.univ : Finset (Fin e)).card ≤ e := by simp
    have hv_eq : v = 0 := by
      apply hrec rowOffE srcCoordE hrow_inj hsrc_inj hrowH hsrcH Finset.univ huniv v 0
      · intro j hj; exact absurd (Finset.mem_univ j) hj
      · simpa using hv0
    exact hv_ne hv_eq

/-! ### 4. Constructive `GF(2^32)` Non-Vacuity Witness -/

/-- **Constructive `GF(2^32)` Non-Vacuity Witness (`|L| = 2^32`, `|H| = 2^31`, `W = 16384`):**
There exist a characteristic-2 finite field `L` of order `2^32`, an index-2 additive hyperplane
`H < L` of cardinality `2^31` (`MSB = 0`), a top-bit shift `τ ∈ L \ H`, injective window source
coordinates `srcCoord : Fin 16384 → L` in `H`, and injective overflow row offsets
`rowOff : Fin 16 → L` in `H` simultaneously realizing:
1. the 2-erasure mixed rolling+Cauchy singularity (`s₀ = 4121`, `s₁ = 12791`, `det = 0`, and
   distinct `d₁ ≠ d₂` with equal mixed repair payloads); and
2. nonzero `16`-erasure sticky-tail Cauchy determinants (`det ≠ 0`) and conditional full-window
   uniqueness across all `|E| ≤ 16` erasure patterns in a `16384`-packet window (for candidate
   windows agreeing on surviving source symbols outside `E` with matching Cauchy repair rows). -/
theorem nonvacuous_gf32_hybrid_rolling_cauchy_and_sticky_tail :
    ∃ (L : Type) (_ : Field L) (_ : CharP L 2) (_ : Fintype L)
      (H : AddSubgroup L) (_ : Fintype H) (τ : L)
      (rowOff : Fin 16 → L) (srcCoord : Fin 16384 → L),
      Fintype.card L = 2 ^ 32 ∧
      Fintype.card H = 2 ^ 31 ∧
      τ ∉ H ∧
      Function.Injective rowOff ∧
      Function.Injective srcCoord ∧
      (∀ i, rowOff i ∈ H) ∧
      (∀ j, srcCoord j ∈ H) ∧
      (∃ a b : L,
        let x := τ + rowOff 0
        let y₀ := srcCoord 4121
        let y₁ := srcCoord 12791
        a ≠ 0 ∧ b ≠ 0 ∧ a ≠ b ∧
        (hybridMixed2x2 a b x y₀ y₁).det = 0 ∧
        ∃ d₁ d₂ : Fin 2 → L, d₁ ≠ d₂ ∧
          hybridMixed2x2 a b x y₀ y₁ *ᵥ d₁ = hybridMixed2x2 a b x y₀ y₁ *ᵥ d₂) ∧
      (topBitCauchyMatrix τ rowOff (fun i : Fin 16 => srcCoord ⟨i.1, Nat.lt_trans i.2 (of_decide_eq_true rfl)⟩)).det ≠ 0 ∧
      (∀ (E : Finset (Fin 16384)), E.card ≤ 16 →
        ∀ u₁ u₂ : Fin 16384 → L,
          (∀ j ∉ E, u₁ j = u₂ j) →
          topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₁ = topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₂ →
          u₁ = u₂) := by
  classical
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let L := GaloisField 2 32
  let _ : Fintype L := Fintype.ofFinite L
  have hchar : CharP L 2 := charP_of_injective_algebraMap (algebraMap (ZMod 2) L).injective 2
  have hcardL : Fintype.card L = 2 ^ 32 :=
    Fintype.card_eq_nat_card.trans (GaloisField.card 2 32 (by norm_num))
  have hfinrankL : Module.finrank (ZMod 2) L = 32 :=
    GaloisField.finrank 2 (by norm_num : (32 : ℕ) ≠ 0)
  have hfinrankV : Module.finrank (ZMod 2) (Fin 32 → ZMod 2) = 32 := by simp
  let e32 : (Fin 32 → ZMod 2) ≃ₗ[ZMod 2] L :=
    LinearEquiv.ofFinrankEq (Fin 32 → ZMod 2) L (hfinrankV.trans hfinrankL.symm)
  let topBitIdx : Fin 32 := ⟨31, by decide⟩
  let pi31 : L →+ ZMod 2 :=
    { toFun := fun x => (e32.symm x) topBitIdx
      map_zero' := by simp
      map_add' := fun x y => by simp }
  let H : AddSubgroup L := pi31.ker
  let τ : L := e32 (Pi.single topBitIdx 1)
  have hτ : τ ∉ H := by
    change pi31 τ ≠ 0
    simp [pi31, τ]
  let lift31 : (Fin 31 → ZMod 2) ≃ H :=
    { toFun := fun v =>
        ⟨e32 (Fin.snoc v 0), by
          change (e32.symm (e32 (Fin.snoc v 0))) topBitIdx = 0
          simp [topBitIdx, Fin.snoc]⟩
      invFun := fun h => fun i => (e32.symm h.1) i.castSucc
      left_inv := fun v => by
        ext i
        simp [Fin.snoc]
      right_inv := fun h => by
        apply Subtype.ext
        apply e32.symm.injective
        ext j
        refine Fin.lastCases ?_ ?_ j
        · have hh : (e32.symm h.1) topBitIdx = 0 := h.2
          simpa [topBitIdx, Fin.snoc] using hh.symm
        · intro i
          simp [Fin.snoc] }
  let _ : Fintype H := Fintype.ofEquiv (Fin 31 → ZMod 2) lift31
  have hcardH : Fintype.card H = 2 ^ 31 := by
    rw [← Fintype.card_congr lift31]
    simp [ZMod.card]
  let bitVec31 : ℕ → (Fin 31 → ZMod 2) :=
    fun n i => if n.testBit i.1 then 1 else 0
  have hbit_inj : ∀ {a b : ℕ}, a < 2 ^ 31 → b < 2 ^ 31 → bitVec31 a = bitVec31 b → a = b := by
    intro a b ha hb hab
    apply Nat.eq_of_testBit_eq
    intro k
    by_cases hk : k < 31
    · have hval := congrFun hab ⟨k, hk⟩
      dsimp [bitVec31] at hval
      cases hta : a.testBit k <;> cases htb : b.testBit k
      · rfl
      · simp [hta, htb] at hval
      · simp [hta, htb] at hval
      · rfl
    · have hpow : 2 ^ 31 ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hk)
      rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le ha hpow),
          Nat.testBit_lt_two_pow (lt_of_lt_of_le hb hpow)]
  let embedNat : ℕ → L := fun n => (lift31 (bitVec31 n)).1
  have hembedH : ∀ n : ℕ, embedNat n ∈ H := fun n => (lift31 (bitVec31 n)).2
  have hembed_inj : ∀ {a b : ℕ}, a < 2 ^ 31 → b < 2 ^ 31 → embedNat a = embedNat b → a = b := by
    intro a b ha hb heq
    have hsub : lift31 (bitVec31 a) = lift31 (bitVec31 b) := Subtype.ext heq
    exact hbit_inj ha hb (lift31.injective hsub)
  let rowOff : Fin 16 → L := fun i => embedNat i.1
  let srcCoord : Fin 16384 → L := fun j => embedNat j.1
  have hrow_inj : Function.Injective rowOff := by
    intro a b hab
    exact Fin.ext (hembed_inj (by omega) (by omega) hab)
  have hsrc_inj : Function.Injective srcCoord := by
    intro a b hab
    exact Fin.ext (hembed_inj (by omega) (by omega) hab)
  have hrowH : ∀ i, rowOff i ∈ H := fun i => hembedH i.1
  have hsrcH : ∀ j, srcCoord j ∈ H := fun j => hembedH j.1
  have hy_ne : srcCoord 4121 ≠ srcCoord 12791 := by
    intro heq
    have hidx : (4121 : ℕ) = 12791 := congrArg Fin.val (hsrc_inj heq)
    omega
  rcases naive_mixed_rolling_cauchy_two_erasure_singularity H τ hτ
      (srcCoord 4121) (srcCoord 12791) (rowOff 0)
      (hsrcH _) (hsrcH _) (hrowH _) hy_ne with
    ⟨_, ⟨a, b, ha, hb, hab_ne, _, _, hdet2_0, d₁, d₂, hd_ne, hd_eq⟩, _⟩
  rcases sticky_tail_frozen_cursor_cauchy_mds_recovery H τ hτ with ⟨_, hdet_sq, hmds⟩
  have hsrc16_inj : Function.Injective (fun i : Fin 16 => srcCoord ⟨i.1, Nat.lt_trans i.2 (of_decide_eq_true rfl)⟩) := by
    intro u v huv
    have h1 := hsrc_inj huv
    exact Fin.ext (Fin.mk.inj h1)
  have hdet16 : (topBitCauchyMatrix τ rowOff (fun i : Fin 16 => srcCoord ⟨i.1, Nat.lt_trans i.2 (of_decide_eq_true rfl)⟩)).det ≠ 0 :=
    (hdet_sq rowOff _ hrow_inj hsrc16_inj hrowH (fun _ => hsrcH _)).2
  exact ⟨L, inferInstance, hchar, inferInstance, H, inferInstance, τ, rowOff, srcCoord,
    hcardL, hcardH, hτ, hrow_inj, hsrc_inj, hrowH, hsrcH,
    ⟨a, b, ha, hb, hab_ne, hdet2_0, d₁, d₂, hd_ne, hd_eq⟩,
    hdet16,
    hmds rowOff srcCoord hrow_inj hsrc_inj hrowH hsrcH⟩

end ServalV2Bounds
