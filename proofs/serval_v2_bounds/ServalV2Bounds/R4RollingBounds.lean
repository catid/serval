module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Algebra.Group.Subgroup.Basic
public import Mathlib.Algebra.Polynomial.AlgebraMap
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Div
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Sum
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.FieldTheory.Finite.Basic
public import Mathlib.FieldTheory.Finite.Extension
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv

public section

/-!
# `R4` / `R6` Rolling-Window Coefficient Rank Ceilings & Sticky-Tail Cauchy Overflow

Formal proofs of all four theorems in Section 4 of `Challenge.lean`, directly formalizing
Serval's `R4`/`R6` rolling-window coefficient rule (`src/internal/v2_common/v2_primitives.cpp`):
- `r4_single_bank_equal_residue_rank_le`
- `r4_single_bank_admissible_schedule_singular`
- `r4_w2048_global_rolling_rank_lt_window`
- `r4_cauchy_overflow_restores_full_rank`
-/

open scoped BigOperators Matrix Polynomial

namespace ServalV2Bounds

/-! ### Public Exposed `R4` / `R6` Rolling & Sticky-Tail Definitions (Identical to `Challenge.lean`) -/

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

/-! ### Private Algebraic & Cauchy Helpers -/

private lemma pow_mod_of_pow_eq_one {K : Type*} [Monoid K] {g : K} {M : ℕ}
    (hg : g ^ M = 1) (n : ℕ) : g ^ (n % M) = g ^ n := by
  conv_rhs => rw [← Nat.div_add_mod n M, pow_add, pow_mul, hg, one_pow, one_mul]

private lemma pow_r4_mod_65535 {K : Type*} [CommMonoid K] {g : K}
    (hg : g ^ 65535 = 1) (f s : ℕ) :
    g ^ ((f * (s % 65535)) % 65535) = g ^ (f * s) := by
  rw [pow_mod_of_pow_eq_one hg, pow_mul]
  have hgf : (g ^ f) ^ 65535 = 1 := by
    rw [← pow_mul, mul_comm, pow_mul, hg, one_pow]
  rw [pow_mod_of_pow_eq_one hgf, ← pow_mul]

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

private lemma topBit_coset_add_ne_zero
    {L : Type*} [Ring L] [CharP L 2]
    (H : AddSubgroup L) {τ r y : L} (hτ : τ ∉ H) (hr : r ∈ H) (hy : y ∈ H) :
    (τ + r) + y ≠ 0 := by
  intro h0
  rw [add_assoc] at h0
  have hτ_eq : τ = r + y := charTwo_add_eq_zero_iff.mp h0
  rw [hτ_eq] at hτ
  exact hτ (H.add_mem hr hy)

private noncomputable def cauchyNullClearedPolyAux
    {L : Type*} [CommRing L] {e : ℕ} (z y : Fin e → L) : L[X] :=
  ∑ j : Fin e, Polynomial.C (z j) *
    ∏ k ∈ Finset.univ.erase j, (Polynomial.X + Polynomial.C (y k))

private lemma cauchy_nullvector_bad_label_card_le
    {L : Type*} [Field L] [CharP L 2]
    {e : ℕ} (z y : Fin e → L) (hz : z ≠ 0) (hy : Function.Injective y)
    (B : Finset L)
    (hB : ∀ x ∈ B, (∀ j : Fin e, x + y j ≠ 0) ∧ ∑ j : Fin e, z j * (x + y j)⁻¹ = 0) :
    B.card ≤ e - 1 := by
  classical
  have hex : ∃ j₀ : Fin e, z j₀ ≠ 0 := by
    by_contra h
    simp only [not_exists, not_not] at h
    exact hz (funext h)
  rcases hex with ⟨j₀, hzj₀⟩
  have hP_ne : cauchyNullClearedPolyAux z y ≠ 0 := by
    intro hP0
    have hev0 : (cauchyNullClearedPolyAux z y).eval (y j₀) = 0 := by simp [hP0]
    have hev : (cauchyNullClearedPolyAux z y).eval (y j₀) =
        z j₀ * ∏ k ∈ Finset.univ.erase j₀, (y j₀ + y k) := by
      simp only [cauchyNullClearedPolyAux, Polynomial.eval_finsetSum, Polynomial.eval_mul,
        Polynomial.eval_C, Polynomial.eval_prod, Polynomial.eval_add, Polynomial.eval_X]
      rw [Finset.sum_eq_single j₀]
      · intro j _ hne
        have hmem : j₀ ∈ Finset.univ.erase j :=
          Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ j₀⟩
        rw [Finset.prod_eq_zero hmem (CharTwo.add_self_eq_zero (y j₀)), mul_zero]
      · intro hnot
        exact absurd (Finset.mem_univ j₀) hnot
    rw [hev] at hev0
    have hprod_ne : ∏ k ∈ Finset.univ.erase j₀, (y j₀ + y k) ≠ 0 := by
      refine Finset.prod_ne_zero_iff.mpr ?_
      intro k hk h0
      exact (Finset.ne_of_mem_erase hk) (hy (charTwo_add_eq_zero_iff.mp h0).symm)
    exact mul_ne_zero hzj₀ hprod_ne hev0
  have hP_deg : (cauchyNullClearedPolyAux z y).natDegree ≤ e - 1 := by
    unfold cauchyNullClearedPolyAux
    refine Polynomial.natDegree_sum_le_of_forall_le _ _ ?_
    intro j _
    refine le_trans (Polynomial.natDegree_C_mul_le (z j) _) ?_
    rw [Polynomial.natDegree_prod_of_monic _ _ (fun k _ => Polynomial.monic_X_add_C (y k))]
    simp [Finset.card_erase_of_mem (Finset.mem_univ j)]
  have hsub : B ⊆ (cauchyNullClearedPolyAux z y).roots.toFinset := by
    intro x hx
    rcases hB x hx with ⟨hden, hsum⟩
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hP_ne, Polynomial.IsRoot]
    have hident : (∏ k : Fin e, (x + y k)) * (∑ j : Fin e, z j * (x + y j)⁻¹) =
        (cauchyNullClearedPolyAux z y).eval x := by
      rw [Finset.mul_sum]
      simp only [cauchyNullClearedPolyAux, Polynomial.eval_finsetSum, Polynomial.eval_mul,
        Polynomial.eval_C, Polynomial.eval_prod, Polynomial.eval_add, Polynomial.eval_X]
      refine Finset.sum_congr rfl ?_
      intro j _
      rw [← Finset.mul_prod_erase Finset.univ (fun k => x + y k) (Finset.mem_univ j)]
      calc ((x + y j) * ∏ k ∈ Finset.univ.erase j, (x + y k)) * (z j * (x + y j)⁻¹)
          = z j * (∏ k ∈ Finset.univ.erase j, (x + y k)) * ((x + y j) * (x + y j)⁻¹) := by ring
        _ = z j * ∏ k ∈ Finset.univ.erase j, (x + y k) := by
              rw [mul_inv_cancel₀ (hden j), mul_one]
    rw [← hident, hsum, mul_zero]
  calc B.card
      ≤ (cauchyNullClearedPolyAux z y).roots.toFinset.card := Finset.card_le_card hsub
    _ ≤ Multiset.card (cauchyNullClearedPolyAux z y).roots := Multiset.toFinset_card_le _
    _ ≤ (cauchyNullClearedPolyAux z y).natDegree := Polynomial.card_roots' _
    _ ≤ e - 1 := hP_deg

private lemma topBitCauchyMatrix_det_ne_zero
    {L : Type*} [Field L] [CharP L 2]
    (H : AddSubgroup L) {τ : L} (hτ : τ ∉ H)
    {e : ℕ} (rowOff srcCoord : Fin e → L)
    (hrow_inj : Function.Injective rowOff) (hsrc_inj : Function.Injective srcCoord)
    (hrowH : ∀ i, rowOff i ∈ H) (hsrcH : ∀ j, srcCoord j ∈ H) :
    (topBitCauchyMatrix τ rowOff srcCoord).det ≠ 0 := by
  classical
  intro hdet0
  rcases Matrix.exists_mulVec_eq_zero_iff.mpr hdet0 with ⟨z, hz_ne, hz0⟩
  have he_pos : 1 ≤ e := by
    by_contra h0
    have he0 : e = 0 := by omega
    subst he0
    exact hz_ne (Subsingleton.elim z 0)
  let xMap : Fin e → L := fun i => τ + rowOff i
  have hx_inj : Function.Injective xMap := fun a b hab => hrow_inj (add_left_cancel hab)
  let B : Finset L := Finset.univ.image xMap
  have hB_card : B.card = e := by
    rw [Finset.card_image_of_injective _ hx_inj, Finset.card_fin]
  have hB_ok : ∀ x ∈ B, (∀ j : Fin e, x + srcCoord j ≠ 0) ∧
      ∑ j : Fin e, z j * (x + srcCoord j)⁻¹ = 0 := by
    intro x hxB
    rcases Finset.mem_image.mp hxB with ⟨i, _, rfl⟩
    refine ⟨fun j => topBit_coset_add_ne_zero H hτ (hrowH i) (hsrcH j), ?_⟩
    have hi := congrFun hz0 i
    simp only [topBitCauchyMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.zero_apply] at hi
    simpa only [mul_comm, xMap] using hi
  have hle : B.card ≤ e - 1 := cauchy_nullvector_bad_label_card_le z srcCoord hz_ne hsrc_inj B hB_ok
  rw [hB_card] at hle
  omega

private lemma hybridRollingStepState_invariants (rolling_budget : ℕ) (st : HybridStickyState)
    (htail : st.tail_mode = false) :
    ∀ k : ℕ, st.endpoint_rolling_emits + k ≤ rolling_budget →
      let stk := hybridRollingStepState rolling_budget st k
      stk.rolling_next = st.rolling_next + k ∧
      stk.endpoint_rolling_emits = st.endpoint_rolling_emits + k ∧
      stk.tail_mode = false
  | 0, _ => ⟨by simp [hybridRollingStepState], by simp [hybridRollingStepState], htail⟩
  | k + 1, hk => by
      rcases hybridRollingStepState_invariants rolling_budget st htail k (by omega) with
        ⟨hrn, hem, htm⟩
      have hlt : st.endpoint_rolling_emits + k < rolling_budget := by omega
      simp only [hybridRollingStepState, hybridEmitStep, htm, hrn, hem, hlt, decide_true,
        Bool.not_false, Bool.and_self, ↓reduceIte]
      exact ⟨by omega, by omega, trivial⟩

private lemma stickyTailBurst_invariants (rolling_budget : ℕ) :
    ∀ (n : ℕ) (st : HybridStickyState),
      (hybridStickyTailBurst rolling_budget st n).rolling_next = st.rolling_next ∧
      (hybridStickyTailBurst rolling_budget st n).cauchy_next = st.cauchy_next + n ∧
      (1 ≤ n → (hybridStickyTailBurst rolling_budget st n).tail_mode = true)
  | 0, st => ⟨rfl, by simp [hybridStickyTailBurst], fun h => absurd h (Nat.not_succ_le_zero 0)⟩
  | n + 1, st => by
      have hstep : (hybridEmitStep rolling_budget true st).1 =
          { st with cauchy_next := st.cauchy_next + 1, tail_mode := true } := by
        simp [hybridEmitStep]
      rcases stickyTailBurst_invariants rolling_budget n
        { st with cauchy_next := st.cauchy_next + 1, tail_mode := true } with ⟨hr, hc, ht⟩
      refine ⟨?_, ?_, ?_⟩
      · simpa [hybridStickyTailBurst, hstep] using hr
      · simp only [hybridStickyTailBurst, hstep, hc]
        omega
      · intro _
        cases n with
        | zero => simp [hybridStickyTailBurst, hstep]
        | succ n' =>
            simpa [hybridStickyTailBurst, hstep] using ht (Nat.succ_le_succ (Nat.zero_le n'))

/-! ### 1. Seed-Independent Single-Bank Stride-`L` Rank Ceiling (`rank ≤ m + 1`) -/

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
  let sSeq : Fin E → ℕ := fun u => s₀ + u.1 * L
  let A : Matrix (Fin R) (Unit ⊕ Fin m) L_ext :=
    Matrix.of fun i k =>
      match k with
      | Sum.inl () => algebraMap K L_ext (g ^ (((rOrd i) % L) * (65535 / L) * s₀))
      | Sum.inr j => a (rOrd i) j
  let B : Matrix (Unit ⊕ Fin m) (Fin E) L_ext :=
    Matrix.of fun k u =>
      match k with
      | Sum.inl () => algebraMap K L_ext (g ^ (f_bank q * sSeq u))
      | Sum.inr j => algebraMap K L_ext ((coord (sSeq u % W)) ^ (j : ℕ))
  have hfac : r4RollingMatrixGeneral L W m f_bank g coord a rOrd sSeq = A * B := by
    ext i u
    simp only [r4RollingMatrixGeneral, r4CoeffGeneral, Matrix.mul_apply, Matrix.of_apply,
      Fintype.sum_sum_type, Finset.univ_unique, Finset.sum_singleton, A, B]
    congr 1
    rw [pow_r4_mod_65535 hg, ← map_mul, ← pow_add]
    have hdivL : (65535 / L) * L = 65535 := Nat.div_mul_cancel hL
    have hexp : r4FreqGeneral L f_bank (rOrd i) * sSeq u =
        (((rOrd i) % L) * (65535 / L) * s₀ + f_bank q * sSeq u) +
          65535 * (((rOrd i) % L) * u.1) := by
      simp only [r4FreqGeneral, hbank i, sSeq]
      calc (f_bank q + (rOrd i % L) * (65535 / L)) * (s₀ + u.1 * L)
          = (rOrd i % L) * (65535 / L) * s₀ + f_bank q * (s₀ + u.1 * L) +
              ((65535 / L) * L) * ((rOrd i % L) * u.1) := by ring
        _ = (((rOrd i) % L) * (65535 / L) * s₀ + f_bank q * (s₀ + u.1 * L)) +
              65535 * (((rOrd i) % L) * u.1) := by rw [hdivL]
    rw [hexp, pow_add, pow_mul, hg, one_pow, mul_one]
  rw [hfac]
  calc (A * B).rank
      ≤ A.rank := Matrix.rank_mul_le_left A B
    _ ≤ Fintype.card (Unit ⊕ Fin m) := Matrix.rank_le_card_width A
    _ = m + 1 := by simp [Nat.add_comm]

/-! ### 2. Specified-Encoder Admissible-Schedule Singularity (`det = 0` for Every Seed) -/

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
  dsimp only
  let rOrd : Fin (m + 2) → ℕ := fun i => q * L + j₀ + i.1
  let sSeq : Fin (m + 2) → ℕ := fun u => s₀ + u.1 * L
  let M := r4RollingMatrix L base_scale B_period W m g coord a rOrd sSeq
  have hr_inj : Function.Injective rOrd := by
    intro i₁ i₂ h
    dsimp [rOrd] at h
    exact Fin.ext (by omega)
  have hs_inj : Function.Injective sSeq := by
    intro u₁ u₂ h
    dsimp [sSeq] at h
    have hmul : u₁.1 * L = u₂.1 * L := by omega
    exact Fin.ext (Nat.eq_of_mul_eq_mul_right hL_pos hmul)
  have hsched : ∀ i : Fin (m + 2),
      (hybridEmitStep rolling_budget false
        (hybridRollingStepState rolling_budget st i.1)).2 = Sum.inl (rOrd i) ∧
      rOrd i / L = q := by
    intro i
    rcases hybridRollingStepState_invariants rolling_budget st htail i.1 (by omega) with
      ⟨hrn, hem, htm⟩
    have hlt : (hybridRollingStepState rolling_budget st i.1).endpoint_rolling_emits <
        rolling_budget := by omega
    refine ⟨?_, ?_⟩
    · simp [hybridEmitStep, htm, hlt, hrn, hstart, rOrd, Nat.add_assoc]
    · have hrem_lt : j₀ + i.1 < L := by omega
      have hdecomp : rOrd i = (j₀ + i.1) + L * q := by
        dsimp [rOrd]
        ring
      rw [hdecomp, Nat.add_mul_div_left _ _ hL_pos, Nat.div_eq_zero_iff.mpr (Or.inr hrem_lt),
        zero_add]
  have hrank : M.rank ≤ m + 1 :=
    r4_single_bank_equal_residue_rank_le L W m q s₀ hL (r4BankBaseFreq base_scale B_period)
      g hg coord a rOrd (fun i => (hsched i).2)
  have hdet : M.det = 0 := by
    by_contra hne
    have hfull : M.rank = Fintype.card (Fin (m + 2)) := Matrix.rank_of_det_ne_zero hne
    rw [Fintype.card_fin] at hfull
    omega
  exact ⟨hr_inj, hs_inj, hs_win, hsched, hrank, hdet,
    Matrix.exists_mulVec_eq_zero_iff.mpr hdet⟩

/-! ### 3. Global Multi-Bank Rolling Rank Ceiling at `W = 2048` (`rank ≤ 2040 + m < 2048`) -/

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
  classical
  have hbound : ∀ {R E : ℕ} (m : ℕ) (a : ℕ → Fin m → L_ext)
      (rOrd : Fin R → ℕ) (sSeq : Fin E → ℕ),
      (r4RollingMatrix 85 1 24 2048 m g coord a rOrd sSeq).rank ≤ 2040 + m := by
    intro R E m a rOrd sSeq
    let freqIdx : ℕ → Fin 2040 := fun r =>
      ⟨((r / 85) % 24) * 85 + (r % 85), by omega⟩
    let freqVal : Fin 2040 → ℕ := fun k =>
      (1 + k.1 / 85) + (k.1 % 85) * (65535 / 85)
    have hfreq_eq : ∀ r : ℕ, freqVal (freqIdx r) = r4Freq 85 1 24 r := by
      intro r
      dsimp [freqVal, freqIdx, r4Freq, r4FreqGeneral, r4BankBaseFreq]
      omega
    let A : Matrix (Fin R) (Fin 2040 ⊕ Fin m) L_ext :=
      Matrix.of fun i k =>
        match k with
        | Sum.inl fk => if fk = freqIdx (rOrd i) then 1 else 0
        | Sum.inr j => a (rOrd i) j
    let B : Matrix (Fin 2040 ⊕ Fin m) (Fin E) L_ext :=
      Matrix.of fun k u =>
        match k with
        | Sum.inl fk => algebraMap K L_ext (g ^ ((freqVal fk * ((sSeq u) % 65535)) % 65535))
        | Sum.inr j => algebraMap K L_ext ((coord ((sSeq u) % 2048)) ^ (j : ℕ))
    have hfac : r4RollingMatrix 85 1 24 2048 m g coord a rOrd sSeq = A * B := by
      ext i u
      simp only [r4RollingMatrix, r4RollingMatrixGeneral, r4CoeffGeneral, Matrix.mul_apply,
        Matrix.of_apply, Fintype.sum_sum_type, A, B, ite_mul, one_mul, zero_mul,
        Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      rw [hfreq_eq (rOrd i), r4Freq]
    rw [hfac]
    calc (A * B).rank
        ≤ A.rank := Matrix.rank_mul_le_left A B
      _ ≤ Fintype.card (Fin 2040 ⊕ Fin m) := Matrix.rank_le_card_width A
      _ = 2040 + m := by simp
  refine ⟨hbound, ?_, ?_, ?_⟩
  · intro R a4 rOrd sBase
    have h4 := hbound 4 a4 rOrd (fun u : Fin 2048 => sBase + u.1)
    exact ⟨by omega, by omega⟩
  · intro R a6 rOrd sBase
    have h6 := hbound 6 a6 rOrd (fun u : Fin 2048 => sBase + u.1)
    exact ⟨by omega, by omega⟩
  · intro m hm a rOrd sBase
    by_contra hne
    have hfull : (r4RollingMatrix 85 1 24 2048 m g coord a rOrd
        (fun u : Fin 2048 => sBase + u.1)).rank = Fintype.card (Fin 2048) :=
      Matrix.rank_of_det_ne_zero hne
    have hle := hbound m a rOrd (fun u : Fin 2048 => sBase + u.1)
    rw [Fintype.card_fin] at hfull
    omega

/-! ### 4. Top-Bit Cauchy Overflow Full-Rank Restoration on Admissible Stride-`L` Schedules -/

private lemma r4_cauchy_overflow_general
    {K L_ext : Type*} [Field K] [Field L_ext] [CharP L_ext 2] [Algebra K L_ext]
    (L W m s₀ rolling_budget : ℕ)
    (hL_pos : 0 < L)
    (hs_win : ∀ u : Fin (m + 2), s₀ + u.1 * L < W)
    (st : HybridStickyState)
    (τ : L_ext) (hτ : τ ∉ Set.range (algebraMap K L_ext))
    (rowOff : Fin (m + 2) → K) (hrow_inj : Function.Injective rowOff)
    (coord : ℕ → K)
    (hcoord_inj : ∀ {x y : ℕ}, x < W → y < W → coord x = coord y → x = y) :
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
    C.rank = m + 2 := by
  dsimp only
  rcases stickyTailBurst_invariants rolling_budget (m + 2) st with ⟨hrn, hcn, htm⟩
  let H : AddSubgroup L_ext := (algebraMap K L_ext).toAddMonoidHom.range
  have hτH : τ ∉ H := hτ
  let rowOffL : Fin (m + 2) → L_ext := fun i => algebraMap K L_ext (rowOff i)
  let srcCoordL : Fin (m + 2) → L_ext :=
    fun u => algebraMap K L_ext (coord ((s₀ + u.1 * L) % W))
  have hrowH : ∀ i, rowOffL i ∈ H := fun i => ⟨rowOff i, rfl⟩
  have hsrcH : ∀ u, srcCoordL u ∈ H := fun u => ⟨coord ((s₀ + u.1 * L) % W), rfl⟩
  have hrowL_inj : Function.Injective rowOffL :=
    (algebraMap K L_ext).injective.comp hrow_inj
  have hsrcL_inj : Function.Injective srcCoordL := by
    intro u₁ u₂ heq
    have hc_eq : coord ((s₀ + u₁.1 * L) % W) = coord ((s₀ + u₂.1 * L) % W) :=
      (algebraMap K L_ext).injective heq
    rw [Nat.mod_eq_of_lt (hs_win u₁), Nat.mod_eq_of_lt (hs_win u₂)] at hc_eq
    have hs_eq : s₀ + u₁.1 * L = s₀ + u₂.1 * L :=
      hcoord_inj (hs_win u₁) (hs_win u₂) hc_eq
    have hmul : u₁.1 * L = u₂.1 * L := by omega
    exact Fin.ext (Nat.eq_of_mul_eq_mul_right hL_pos hmul)
  have hdet : (topBitCauchyMatrix τ rowOffL srcCoordL).det ≠ 0 :=
    topBitCauchyMatrix_det_ne_zero H hτH rowOffL srcCoordL hrowL_inj hsrcL_inj hrowH hsrcH
  have hrank : (topBitCauchyMatrix τ rowOffL srcCoordL).rank = m + 2 := by
    simpa using Matrix.rank_of_det_ne_zero hdet
  exact ⟨hrn, hcn, htm (by omega),
    fun i u => topBit_coset_add_ne_zero H hτH (hrowH i) (hsrcH u), hdet, hrank⟩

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
  refine ⟨fun L W m s₀ rb hL hs st τ hτ rO hrO co hco =>
    r4_cauchy_overflow_general L W m s₀ rb hL hs st τ hτ rO hrO co hco, ?_⟩
  classical
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let K : Type := GaloisField 2 16
  let _ : Fintype K := Fintype.ofFinite K
  have hcardK : Fintype.card K = 65536 := by
    rw [Fintype.card_eq_nat_card, GaloisField.card 2 16 (by norm_num)]
    norm_num
  obtain ⟨gu, hgu⟩ := IsCyclic.exists_generator (α := Kˣ)
  let g : K := gu
  have hcardU : Fintype.card Kˣ = 65535 := by
    rw [Fintype.card_units, hcardK]
  have hg_pow : g ^ 65535 = 1 := by
    have hu_pow : gu ^ Fintype.card Kˣ = 1 := pow_card_eq_one
    rw [hcardU] at hu_pow
    dsimp only [g]
    rw [← Units.val_pow_eq_pow_val, hu_pow, Units.val_one]
  have hg_ne_one : g ≠ 1 := by
    intro hg1
    have hgu1 : gu = 1 := Units.ext hg1
    have hsub : Subsingleton Kˣ := by
      refine ⟨fun a b => ?_⟩
      rcases hgu a with ⟨na, rfl⟩
      rcases hgu b with ⟨nb, rfl⟩
      simp [hgu1]
    have hle1 : Fintype.card Kˣ ≤ 1 := Fintype.card_le_one_iff_subsingleton.mpr hsub
    omega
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
  let eK : Fin (Fintype.card K) ≃ K := (Fintype.equivFin K).symm
  let rowOff : Fin 6 → K := fun i => eK ⟨i.1, by omega⟩
  have hrow_inj : Function.Injective rowOff := by
    intro i j hij
    have hfin := eK.injective hij
    exact Fin.ext (Fin.mk.inj hfin)
  let coord : ℕ → K := fun x => if hx : x < Fintype.card K then eK ⟨x, hx⟩ else 0
  have hcoord_inj : ∀ {x y : ℕ}, x < 2048 → y < 2048 → coord x = coord y → x = y := by
    intro x y hx hy heq
    have hxK : x < Fintype.card K := by omega
    have hyK : y < Fintype.card K := by omega
    simp only [coord, hxK, hyK, ↓reduceDIte] at heq
    exact Fin.mk.inj (eK.injective heq)
  have hs_win : ∀ u : Fin 6, 0 + u.1 * 85 < 2048 := by
    intro u
    omega
  refine ⟨K, L_ext, inferInstance, inferInstance, inferInstance, inferInstance,
    hcharL, inferInstance, g, τ, rowOff, coord,
    hcardK, hcardL, hg_ne_one, hg_pow, hτ_not_range, hrow_inj, hcoord_inj, ?_, ?_⟩
  · intro a
    have hsched := r4_single_bank_admissible_schedule_singular
      85 1 24 2048 4 0 0 0 2048 (by omega) (by norm_num) (by omega) hs_win
      ⟨0, 0, 0, false⟩ rfl rfl (by dsimp; omega) g hg_pow coord a
    simpa using hsched.2.2.2.2.2.1
  · have hcau := r4_cauchy_overflow_general
      85 2048 4 0 2048 (by omega) hs_win ⟨0, 0, 2048, false⟩ τ hτ_not_range
      rowOff hrow_inj coord hcoord_inj
    simpa using hcau.2.2.2.2.1

end ServalV2Bounds
