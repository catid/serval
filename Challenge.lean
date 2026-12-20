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

public section

/-!
# Serval Streaming Erasure-Coding Bounds and Algebraic Nonsingularity Theorems

This file is the human-auditable statement surface (`Challenge.lean`) for four
foundational algebraic and combinatorial theorem families spanning the unified
`Serval` sliding-window streaming erasure-coding architecture and its historical
`PC6`/`PC5` and `T64` design models:

1. **Constant-Read Low-RAM Rateless MDS Impossibility:**
   For both linear encoders with linear repair functionals over an arbitrary field
   `F` and arbitrary (possibly nonlinear) encoders and repair maps over a finite
   alphabet `α` with `1 < Fintype.card α`, any non-adaptive packet-cell erasure
   code storing `M` cells (`1 ≤ K`, `K - 1 ≤ M`) where each of `R` repair packets
   reads at most `d` predetermined stored cells and any `K + t` received repair
   packets uniquely determine the `K` source symbols satisfies
   `R * (K - 1).choose d ≤ (K + t - 1) * M.choose d` (yielding the finite floor
   ceiling `R ≤ ((K + t - 1) * M.choose d) / (K - 1).choose d` for linear codes
   whenever `d ≤ K - 1`), ruling out rateless exact-MDS (`t = 0`) linear codes
   under constant read degree (with exact integer upper bounds `R ≤ 2003`, `6556`,
   `26626`, `123871` on the four historical `PC6`/`PC5` stored-cell anchor regimes).
2. **Degree-`D` Matrix-Pencil Non-Vanishing & Historical `PC6`/`PC5` Repair-Pencil Models (`A + θ B`):**
   Evaluating an `m × m` matrix pencil `A + X B` over a field `F` at an algebraic
   element `θ ∈ L` of minimal-polynomial degree `D > m` preserves determinant
   non-vanishing (`det(A + θ B) = 0 ↔ det(A + X B) = 0`), preserves maximal-minor
   full column rank on rectangular `r × f` pencils (`f < D`), makes every
   Krylov-reduced system `θ I_f + T` unconditionally nonsingular, and yields the
   binary `48 × 48` degree-64 (`GF(2) → GF(2^64)`) historical `PC6`/`PC5` pencil
   criterion (historical block-pencil design models, absent from the active
   unified streaming C++ runtime). Lifting any genuine Stage-1 binary
   sparse-nullspace basis `G_free ∈ GF(2)^{n × f}` (`IsPcBinaryNullspaceBasis`,
   `f ≤ 48`) to `L^n` proves exact equivalence between triviality of the joint
   homogeneous `(H_pre, pkt, A + θ B)` kernel over `L` and full `GF(2)[X]` column
   rank of the `48 × f` repair pencil `(A G_free) + X (B G_free)` (implying
   conditional pairwise block and source uniqueness `D₁ = D₂ ∧ src₁ = src₂`),
   proves under `IsPcBinaryNullspaceBasis` that every sufficient `GF(2)`
   block-upper-triangular recursive singular-`B'` + Krylov-core reduction
   certificate (`IsPcSingularBKrylovSchedule`, `num_rec ≤ f`) implies that
   rank condition and conditional pairwise recovery, and constructs explicit
   deterministic 3-bucket 2D Latin-67 (`PC6`, `K = 1024`), 2D Latin-87 (`PC5`,
   `K = 4096`), and 3D Triple-80 (`PC5`, `K = 16384`) historical design models
   (with pairwise distinct `K + 48` systematic and repair packet rows) proving
   total unique systematic encoding (`∀ src, ∃! D`) and—for each prescribed
   `+0`-overhead prefix-replacement schedule (`0 ≤ r ≤ 48`, erasing systematic
   packet IDs `0 .. r - 1` and receiving repair packet IDs `K .. K + r - 1`)—nonzero
   repair pencil determinant `det((A G_free) + X (B G_free)) ≠ 0` in `GF(2)[X]`
   (with both `A G_free` and `B G_free` individually singular at `r = 48`) and
   unique `+0`-overhead recovery.
3. **Masked Shifted-Cauchy Cleared-Determinant & Trace-Mismatch Nonsingularity
   (Shipped `T32` & Historical `T64`):**
   Clearing visible denominators in a masked shifted-Cauchy matrix
   `G_{i,j} = (T + x_i + y_j)⁻¹` (`M_{i,j} = true`) over an extension `L/K` with
   `[K(T) : K] = D ≥ 2` yields an explicit numerator polynomial `P_M ∈ K[X]` such
   that `det G ≠ 0 ↔ aeval T P_M ≠ 0`, implying nonsingularity both when
   `P_M ≠ 0` has degree `< D` and at critical degree `= D` under trace mismatch
   `P_M.coeff (D - 1) ≠ P_M.coeff D * (minpoly K T).coeff (D - 1)`. Specializing
   to characteristic 2 with separately injective row and column label families
   `x` and `y` inside an additive subgroup `W < K` avoiding `(minpoly K T).coeff (D - 1)`
   proves nonsingularity across all `30` causal sliding-window staircase masks
   of shipped streaming mode `T32` (`e ∈ {1, 2, 3}`, `D = 4`, under separately
   injective `x, y`) and all `3` critical degree-8 four-hole masks of the
   historical `T64` (`e = 4`, `D = 8`) design model.
4. **Hybrid Rolling + Sticky-Tail Cauchy Overflow Singularity & Conditional Window Recovery:**
   Proves the characteristic-2 Möbius pole condition `(a + b) x = a y₀ + b y₁`
   and explicit `0x11D / 0x20 / 0x2000` `GF(2^32)` two-erasure mixed rolling+Cauchy
   singularity counterexample despite top-bit separation, the degree-`≤ e - 1`
   cleared nullvector annihilation bound, sticky-latch transition invariants with
   nonzero square top-bit Cauchy determinants, and conditional full-window
   uniqueness (`u₁ = u₂` from agreement on surviving source symbols outside `E`
   and matching full-support sticky-tail Cauchy repair observations).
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

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the `PC6` linear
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

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the `PC5` linear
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

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the `PC5` linear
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

/-- Concrete `+0` (`t = 0`) exact-MDS integer upper bound for the `K65536` linear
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

/-! ## 2. Degree-`D` Matrix-Pencil Non-Vanishing & `PC6`/`PC5` Repair-Pencil Recovery (`A + θ B`) -/

/-- **Degree-`D` Matrix-Pencil Non-Vanishing Theorem (`minpoly` form):**
For `m × m` matrices `A, B` over a field `F` and an element `θ` in an extension
field `L/F` with `m < (minpoly F θ).natDegree`, the evaluated pencil `A + θ B`
is singular over `L` if and only if the formal polynomial pencil `A + X B` is
identically singular in `F[X]`. -/
theorem matrix_pencil_det_eq_zero_iff
    {F L : Type*} [Field F] [Field L] [Algebra F L]
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι F) (θ : L)
    (hdeg : Fintype.card ι < (minpoly F θ).natDegree) :
    (A.map (algebraMap F L) + θ • B.map (algebraMap F L)).det = 0 ↔
      (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C).det = 0 := by
  sorry

/-- **Irreducible-Polynomial / `AdjoinRoot` Matrix-Pencil Non-Vanishing Theorem:**
For `m × m` matrices `A, B` over a field `F`, any irreducible polynomial
`p ∈ F[X]` with `m < p.natDegree`, and any root `θ` of `p` in a nontrivial
commutative `F`-algebra `L` (e.g. `L = AdjoinRoot p`), `det(A + θ B) = 0` in `L`
if and only if `det(A + X B) = 0` in `F[X]`. -/
theorem matrix_pencil_det_eq_zero_iff_of_irreducible
    {F L : Type*} [Field F] [CommRing L] [Nontrivial L] [Algebra F L]
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι F) {p : F[X]} (hp : Irreducible p)
    (θ : L) (hθ : Polynomial.aeval θ p = 0)
    (hdeg : Fintype.card ι < p.natDegree) :
    (A.map (algebraMap F L) + θ • B.map (algebraMap F L)).det = 0 ↔
      (A.map Polynomial.C + (Polynomial.X : F[X]) • B.map Polynomial.C).det = 0 := by
  sorry

/-- **Rectangular `r × f` Matrix-Pencil Full-Column-Rank Preservation (`f < D`):**
When elimination leaves an `r × f` pencil `A' + θ B'` with `f < (minpoly F θ).natDegree`,
the evaluated matrix over `L` has trivial right nullspace (unique recovery of the
`f` active variables) if and only if `A' + X B'` has a nonzero `f × f` minor in `F[X]`. -/
theorem rectangular_matrix_pencil_full_col_rank_iff
    {F L : Type*} [Field F] [Field L] [Algebra F L]
    {r f : ℕ} (A' B' : Matrix (Fin r) (Fin f) F) (θ : L)
    (hdeg : f < (minpoly F θ).natDegree) :
    (∀ v : Fin f → L,
      (A'.map (algebraMap F L) + θ • B'.map (algebraMap F L)).mulVec v = 0 → v = 0) ↔
      ∃ g : Fin f → Fin r,
        (((A'.map Polynomial.C + (Polynomial.X : F[X]) • B'.map Polynomial.C).submatrix g id).det) ≠ 0 := by
  sorry

/-- **Krylov Reduced Companion-Pencil Nonsingularity (`det(θ I_f + T) ≠ 0`):**
After left-inverting a full-column-rank `B'`, the reduced `f × f` system `θ I_f + T`
evaluated at a root `θ ∈ L` of an irreducible polynomial `p ∈ F[X]` is
unconditionally nonsingular for *every* matrix `T ∈ F^{f × f}` whenever `f < deg p`. -/
theorem krylov_reduced_pencil_det_ne_zero
    {F L : Type*} [Field F] [CommRing L] [Nontrivial L] [Algebra F L]
    {f : ℕ} (T : Matrix (Fin f) (Fin f) F)
    {p : F[X]} (hp : Irreducible p) (θ : L) (hθ : Polynomial.aeval θ p = 0)
    (hdeg : f < p.natDegree) :
    (θ • (1 : Matrix (Fin f) (Fin f) L) + T.map (algebraMap F L)).det ≠ 0 := by
  sorry

/-- **Explicit Binary `PC6`/`PC5` (`f ≤ 48`, `D = 64`) Pencil Corollary:**
Over `GF(2)` (`ZMod 2`), any `f × f` binary matrix pencil `A + θ B` with `f ≤ 48`
evaluated at a root `θ ∈ L` of an irreducible degree-64 polynomial `p ∈ GF(2)[X]`
is nonsingular over `L` if and only if `det(A + X B) ≠ 0` in `GF(2)[X]`. -/
theorem pc6_binary_pencil_48_deg64_nonsingular_iff
    {L : Type*} [Field L] [Algebra (ZMod 2) L]
    {f : ℕ} (hf : f ≤ 48)
    (A B : Matrix (Fin f) (Fin f) (ZMod 2))
    {p : (ZMod 2)[X]} (hp : Irreducible p) (hp_deg : p.natDegree = 64)
    (θ : L) (hθ : Polynomial.aeval θ p = 0) :
    (A.map (algebraMap (ZMod 2) L) + θ • B.map (algebraMap (ZMod 2) L)).det ≠ 0 ↔
      (A.map Polynomial.C + (Polynomial.X : (ZMod 2)[X]) • B.map Polynomial.C).det ≠ 0 := by
  sorry

/-- **Non-Vacuity Witness for Binary Degree-64 `PC6`/`PC5` Pencils:**
There exist a finite extension field `L` of order `2^64` over `GF(2)` (`ZMod 2`),
an irreducible degree-64 polynomial `p ∈ GF(2)[X]`, and a root `θ ∈ L` of `p`
realizing the hypotheses of `pc6_binary_pencil_48_deg64_nonsingular_iff` (and
making `θ I_48 + T` nonsingular for every `T ∈ GF(2)^{48 × 48}`). -/
theorem nonvacuous_pc6_binary_pencil_48_deg64 :
    ∃ (L : Type) (_ : Field L) (_ : Fintype L) (_ : Algebra (ZMod 2) L)
      (p : (ZMod 2)[X]) (θ : L),
      Fintype.card L = 2 ^ 64 ∧
      Irreducible p ∧ p.natDegree = 64 ∧ Polynomial.aeval θ p = 0 ∧
      ∀ T : Matrix (Fin 48) (Fin 48) (ZMod 2),
        (θ • (1 : Matrix (Fin 48) (Fin 48) L) + T.map (algebraMap (ZMod 2) L)).det ≠ 0 := by
  sorry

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
reduction certificate (matching the output shape of the historical `PC6`/`PC5`
`compile_pencil_schedule` block-pencil design model): `L_sel ∈ GF(2)^{f × h}` and invertible `R_col ∈ GL_f(GF(2))` reduce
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

/-- **Two-Stage `(K, s, 48)` `PC6`/`PC5` Unique Block-Recovery Criterion:**
Whenever Stage-1 binary sparse elimination (`H_pre` and `M_rx` received packets)
leaves a `GF(2)` nullspace basis `G_free ∈ GF(2)^{(K + s + 48) × f}` of dimension
`f ≤ 48`, scalar-extension lifting over any extension field `L/GF(2)` containing
a root `θ` of an irreducible degree-64 polynomial `p ∈ GF(2)[X]` yields:
1. triviality of the joint homogeneous `(H_pre, pkt, A + θ B)` kernel over `L` if
   and only if the `48 × f` binary repair pencil `(A G_free) + X (B G_free)` has
   a nonzero `f × f` polynomial minor in `GF(2)[X]`; and
2. under that polynomial rank condition, conditional pairwise uniqueness
   (`D₁ = D₂ ∧ src₁ = src₂`) of any valid intermediate codewords and `K`-symbol
   source blocks agreeing on the `M_rx` received packets. -/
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
  sorry

/-- **Recursive Singular-`B'` + Krylov-Core Schedule Rank & Recovery Guarantee:**
Given a genuine Stage-1 `GF(2)` sparse-nullspace basis `G_free ∈ GF(2)^{(K + s + 48) × f}`
(`hbasis : IsPcBinaryNullspaceBasis H_pre pktRow pktId G_free`, `f ≤ 48`), if
`L_sel ∈ GF(2)^{f × 48}` and `R_col ∈ GL_f(GF(2))` form a sufficient `GF(2)`
block-upper-triangular reduction certificate
`hsched : IsPcSingularBKrylovSchedule (A * G_free) (B * G_free) num_rec L_sel R_col`
(with `num_rec ≤ f` singular-`B'` degree-0 `A`-pivots above an invertible
`(f - num_rec) × (f - num_rec)` `B_core` block, matching the historical `PC6`/`PC5`
block-pencil schedule shape), then `(A G_free) + X (B G_free)` has a nonzero `f × f`
minor in `GF(2)[X]` and any valid intermediate codewords and `K`-symbol source blocks
agreeing on the `M_rx` received packets satisfy `D₁ = D₂ ∧ src₁ = src₂` over any
extension field `L/GF(2)` containing a root `θ` of an irreducible degree-64 `p ∈ GF(2)[X]`. -/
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
  sorry

/-- **Explicit Structured 3-Bucket Latin-67 `PC6` (`K = 1024, s = 72, h = 48`)
Repair-Pencil Rank, Unique Encoding & Prescribed Prefix-Replacement `+0`-Overhead
Recovery Theorem:**
Constructs a deterministic 3-bucket 2D Latin-67 `PC6` code (`n = 1144`, `m = 67`,
all six `48 × 67` bucket tables nonzero, injective 2D Latin tag coordinates,
precode row weight `3` and column weight `≤ 2`, pairwise distinct binary packet
rows across all `1024 + 48` systematic and repair packet IDs, and packet support
degree `∈ {5, 6}` attaining both `5` and `6`) and proves analytically—without
pseudorandom ensemble assumptions—that:
1. for each prescribed `+0`-overhead prefix-replacement schedule (`0 ≤ r ≤ 48`,
   erasing systematic packet IDs `0 .. r - 1` and receiving repair packet IDs
   `1024 .. 1024 + r - 1`), Stage-1 binary sparse elimination leaves a `48`-column
   nullspace basis `G_free` whose `48 × 48` binary repair pencil
   `(A G_free) + X (B G_free)` has nonzero polynomial determinant in `GF(2)[X]`
   (with both coefficient matrices `A G_free` and `B G_free` individually
   singular at `r = 48`); and
2. over any extension field `L/GF(2)` containing a root `θ` of an irreducible
   degree-64 polynomial `p ∈ GF(2)[X]`, total unique systematic encoding
   (`∀ src, ∃! D`) and unique `+0`-overhead recovery (`D₁ = D₂ ∧ src₁ = src₂`)
   hold for each of the `49` prescribed prefix-replacement schedules (`0 ≤ r ≤ 48`). -/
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
  sorry

/-- **Explicit Structured 3-Bucket Latin-87 `PC5` (`K = 4096, s = 355, h = 48`)
Repair-Pencil Rank, Unique Encoding & Prescribed Prefix-Replacement `+0`-Overhead
Recovery Theorem:**
Constructs a deterministic 3-bucket 2D Latin-87 `PC5` code (`n = 4499`, `m = 87`,
all six `48 × 87` bucket tables nonzero, injective 2D Latin tag coordinates,
precode row weight `3` and column weight `≤ 2`, pairwise distinct binary packet
rows across all `4096 + 48` systematic and repair packet IDs, and uniform packet
support degree `5`) and proves analytically that total unique systematic encoding
(`∀ src, ∃! D`) holds and, for each prescribed `+0`-overhead prefix-replacement
schedule (`0 ≤ r ≤ 48`, erasing systematic packet IDs `0 .. r - 1` and receiving
repair packet IDs `4096 .. 4096 + r - 1`), `det((A G_free) + X (B G_free)) ≠ 0`
in `GF(2)[X]` (with both `A G_free` and `B G_free` individually singular at
`r = 48`) and unique `+0`-overhead recovery (`D₁ = D₂ ∧ src₁ = src₂`) hold. -/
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
  sorry

/-- **Explicit Structured 3-Bucket Triple-80 `PC5` (`K = 16384, s = 1622, h = 48`)
Repair-Pencil Rank, Unique Encoding & Prescribed Prefix-Replacement `+0`-Overhead
Recovery Theorem:**
Constructs a deterministic 3-bucket 3D Triple-80 `PC5` code (`n = 18054`, `m = 80`,
all six `48 × 80` bucket tables nonzero, injective 3D Triple tag coordinates,
precode row weight `3` and column weight `≤ 2`, pairwise distinct binary packet
rows across all `16384 + 48` systematic and repair packet IDs, and uniform packet
support degree `5`) and proves analytically that total unique systematic encoding
(`∀ src, ∃! D`) holds and, for each prescribed `+0`-overhead prefix-replacement
schedule (`0 ≤ r ≤ 48`, erasing systematic packet IDs `0 .. r - 1` and receiving
repair packet IDs `16384 .. 16384 + r - 1`), `det((A G_free) + X (B G_free)) ≠ 0`
in `GF(2)[X]` (with both `A G_free` and `B G_free` individually singular at
`r = 48`) and unique `+0`-overhead recovery (`D₁ = D₂ ∧ src₁ = src₂`) hold. -/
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
  sorry

/-! ## 3. Masked Shifted-Cauchy Cleared-Determinant & Trace-Mismatch Nonsingularity -/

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

/-! ## 4. Hybrid Rolling + Sticky-Tail Cauchy Overflow Singularity & Conditional Window Recovery -/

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

/-- `2 × 2` mixed recovery matrix `[a, b; (x + y₀)⁻¹, (x + y₁)⁻¹]` on two erased source packets. -/
@[expose] noncomputable def hybridMixed2x2 {L : Type*} [Field L] (a b x y₀ y₁ : L) : Matrix (Fin 2) (Fin 2) L :=
  Matrix.of ![![a, b], ![(x + y₀)⁻¹, (x + y₁)⁻¹]]

/-- Cleared Cauchy-orthogonality polynomial `P_z(X) = ∑_j z_j ∏_{k ≠ j} (X + y_k) ∈ L[X]`. -/
@[expose] noncomputable def cauchyNullClearedPoly {L : Type*} [CommRing L] {e : ℕ} (z y : Fin e → L) : L[X] :=
  ∑ j : Fin e, Polynomial.C (z j) * ∏ k ∈ Finset.univ.erase j, (Polynomial.X + Polynomial.C (y k))

/-- Top-bit-separated `m × w` Cauchy overflow matrix `C_{i,j} = ((τ + rowOff i) + srcCoord j)⁻¹`. -/
@[expose] noncomputable def topBitCauchyMatrix {L : Type*} [Field L] {m w : ℕ}
    (τ : L) (rowOff : Fin m → L) (srcCoord : Fin w → L) : Matrix (Fin m) (Fin w) L :=
  Matrix.of fun i j => ((τ + rowOff i) + srcCoord j)⁻¹

/-- Encoder scheduling state for Serval's hybrid rolling + sticky-tail Cauchy overflow emitter. -/
structure HybridStickyState where
  rolling_next : ℕ
  endpoint_rolling_emits : ℕ
  cauchy_next : ℕ
  tail_mode : Bool

/-- Source-insertion state transition resetting per-endpoint counters and sticky `tail_mode`. -/
@[expose] def hybridAddSourceStep (st : HybridStickyState) : HybridStickyState :=
  { st with endpoint_rolling_emits := 0, cauchy_next := 0, tail_mode := false }

/-- Single repair-emission step: freezes `rolling_next` and emits Cauchy overflow once the
per-endpoint rolling allowance is reached or sticky `tail_mode` / `req_tail` is active. -/
@[expose] def hybridEmitStep (rolling_budget : ℕ) (req_tail : Bool) (st : HybridStickyState) :
    HybridStickyState × (ℕ ⊕ ℕ) :=
  if !st.tail_mode && !req_tail && decide (st.endpoint_rolling_emits < rolling_budget) then
    ({ st with rolling_next := st.rolling_next + 1, endpoint_rolling_emits := st.endpoint_rolling_emits + 1 },
     Sum.inl st.rolling_next)
  else
    ({ st with cauchy_next := st.cauchy_next + 1, tail_mode := st.tail_mode || req_tail }, Sum.inr st.cauchy_next)

/-- Execute a burst of `m` sticky-tail repair emissions (`req_tail = true`) at a fixed endpoint. -/
@[expose] def hybridStickyTailBurst (rolling_budget : ℕ) : HybridStickyState → ℕ → HybridStickyState
  | st, 0 => st
  | st, m + 1 => hybridStickyTailBurst rolling_budget (hybridEmitStep rolling_budget true st).1 m

/-- **Naive Mixed Rolling+Cauchy 2-Erasure Singularity & `GF(2^32)` Counterexample:**
Under `x + y₀ ≠ 0` and `x + y₁ ≠ 0`, proves `det = 0 ↔ (a + b) x = a y₀ + b y₁`; for distinct
`y₀ ≠ y₁` and `r` in `H` (`τ ∉ H`), constructs nonzero distinct rolling weights `a, b` with
`d₁ ≠ d₂` yielding identical syndromes; and kernel-verifies the `0x11D / 0x20 / 0x2000` `GF(2^32)`
witness (`s₀ = 4121`, `s₁ = 12791`, `x₆₀ = 0x8000003c`, `a = 0xc7d49780`, `b = 0x8ecb4d74`). -/
theorem naive_mixed_rolling_cauchy_two_erasure_singularity {L : Type*} [Field L] [CharP L 2]
    (H : AddSubgroup L) (τ : L) (hτ : τ ∉ H)
    (y₀ y₁ r : L) (hy₀ : y₀ ∈ H) (hy₁ : y₁ ∈ H) (hr : r ∈ H) (hy_ne : y₀ ≠ y₁) :
    (∀ a b x : L, x + y₀ ≠ 0 → x + y₁ ≠ 0 →
      ((hybridMixed2x2 a b x y₀ y₁).det = 0 ↔ a * (x + y₀) = b * (x + y₁)) ∧
      (a * (x + y₀) = b * (x + y₁) ↔ (a + b) * x = a * y₀ + b * y₁)) ∧
    (∃ a b : L, let x := τ + r
      a ≠ 0 ∧ b ≠ 0 ∧ a ≠ b ∧ x + y₀ ≠ 0 ∧ x + y₁ ≠ 0 ∧ (hybridMixed2x2 a b x y₀ y₁).det = 0 ∧
      ∃ d₁ d₂ : Fin 2 → L, d₁ ≠ d₂ ∧ hybridMixed2x2 a b x y₀ y₁ *ᵥ d₁ = hybridMixed2x2 a b x y₀ y₁ *ᵥ d₂) ∧
    ((0x8000003c : UInt32) >>> 31 = 1 ∧ (4121 : UInt32) >>> 31 = 0 ∧ (12791 : UInt32) >>> 31 = 0 ∧
      servalTower32Mul (0x8000003c ^^^ 4121) 0xc398e5b6 = 1 ∧
      servalTower32Mul (0x8000003c ^^^ 12791) 0x9af17028 = 1 ∧
      servalTower32Mul 0xc7d49780 (0x8000003c ^^^ 4121) = 0x2e9124da ∧
      servalTower32Mul 0x8ecb4d74 (0x8000003c ^^^ 12791) = 0x2e9124da ∧
      (servalTower32Mul 0xc7d49780 0x9af17028 ^^^ servalTower32Mul 0x8ecb4d74 0xc398e5b6) = 0) := by
  sorry

/-- **Cleared-Denominator Degree Ceiling on Mixed Rolling+Cauchy Collisions:**
For any nonzero right-nullvector `z : Fin e → L` and injective missing-source coordinates `y`,
`P_z = cauchyNullClearedPoly z y` is nonzero of degree `≤ e - 1`, so at most `e - 1` Cauchy row
labels `x ∉ range y` can annihilate `z` (bounding rank-advancement failures as a corollary). -/
theorem mixed_rolling_nullvector_cauchy_bad_label_bound {L : Type*} [Field L] [CharP L 2]
    {e : ℕ} (z y : Fin e → L) (hz : z ≠ 0) (hy : Function.Injective y) :
    let P := cauchyNullClearedPoly z y
    P ≠ 0 ∧ P.natDegree ≤ e - 1 ∧
    (∀ x : L, (∀ j : Fin e, x + y j ≠ 0) → ((∑ j : Fin e, z j * (x + y j)⁻¹ = 0) ↔ P.eval x = 0)) ∧
    (∀ B : Finset L, (∀ x ∈ B, (∀ j : Fin e, x + y j ≠ 0) ∧ ∑ j : Fin e, z j * (x + y j)⁻¹ = 0) →
      B.card ≤ e - 1) := by
  sorry

/-- **Sticky-Tail Frozen-Cursor Cauchy Overflow Transition & Conditional Window Uniqueness:**
Proves the requested-tail burst transition invariants on `HybridStickyState`, nonzero square
top-bit Cauchy determinants (`τ ∉ H`, injective coordinates in `H`), and full-window injectivity
(`u₁ = u₂`) from agreement on surviving symbols outside `E` (`|E| ≤ m`) and matching Cauchy rows. -/
theorem sticky_tail_frozen_cursor_cauchy_mds_recovery {L : Type*} [Field L] [CharP L 2]
    (H : AddSubgroup L) (τ : L) (hτ : τ ∉ H) :
    (∀ (rolling_budget m : ℕ) (st : HybridStickyState),
      let st' := hybridStickyTailBurst rolling_budget st m
      st'.rolling_next = st.rolling_next ∧ st'.cauchy_next = st.cauchy_next + m ∧
      (1 ≤ m → st'.tail_mode = true ∧
        (hybridEmitStep rolling_budget false st').1.rolling_next = st.rolling_next ∧
        (hybridEmitStep rolling_budget false st').2 = Sum.inr (st.cauchy_next + m) ∧
        (hybridAddSourceStep st').tail_mode = false)) ∧
    (∀ {e : ℕ} (rowOffE srcCoordE : Fin e → L),
      Function.Injective rowOffE → Function.Injective srcCoordE →
      (∀ i, rowOffE i ∈ H) → (∀ j, srcCoordE j ∈ H) →
      (∀ i j, (τ + rowOffE i) + srcCoordE j ≠ 0) ∧ (topBitCauchyMatrix τ rowOffE srcCoordE).det ≠ 0) ∧
    (∀ {m w : ℕ} (rowOff : Fin m → L) (srcCoord : Fin w → L),
      Function.Injective rowOff → Function.Injective srcCoord →
      (∀ i, rowOff i ∈ H) → (∀ j, srcCoord j ∈ H) →
      ∀ (E : Finset (Fin w)), E.card ≤ m → ∀ (u₁ u₂ : Fin w → L), (∀ j ∉ E, u₁ j = u₂ j) →
        topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₁ = topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₂ →
        u₁ = u₂) := by
  sorry

/-- **Constructive `GF(2^32)` Non-Vacuity Witness (`|L| = 2^32`, `|H| = 2^31`, `W = 16384`):**
Simultaneously instantiates the 2-erasure mixed rolling+Cauchy singularity (`s₀ = 4121`,
`s₁ = 12791`), nonzero `16 × 16` sticky-tail Cauchy determinants, and conditional 16-erasure
window uniqueness (given agreement outside `E` and matching Cauchy repair rows) over `GF(2^32)`. -/
theorem nonvacuous_gf32_hybrid_rolling_cauchy_and_sticky_tail :
    ∃ (L : Type) (_ : Field L) (_ : CharP L 2) (_ : Fintype L)
      (H : AddSubgroup L) (_ : Fintype H) (τ : L)
      (rowOff : Fin 16 → L) (srcCoord : Fin 16384 → L),
      Fintype.card L = 2 ^ 32 ∧ Fintype.card H = 2 ^ 31 ∧ τ ∉ H ∧
      Function.Injective rowOff ∧ Function.Injective srcCoord ∧
      (∀ i, rowOff i ∈ H) ∧ (∀ j, srcCoord j ∈ H) ∧
      (∃ a b : L,
        let x := τ + rowOff 0
        let y₀ := srcCoord 4121
        let y₁ := srcCoord 12791
        a ≠ 0 ∧ b ≠ 0 ∧ a ≠ b ∧ (hybridMixed2x2 a b x y₀ y₁).det = 0 ∧
        ∃ d₁ d₂ : Fin 2 → L, d₁ ≠ d₂ ∧
          hybridMixed2x2 a b x y₀ y₁ *ᵥ d₁ = hybridMixed2x2 a b x y₀ y₁ *ᵥ d₂) ∧
      (topBitCauchyMatrix τ rowOff (fun i : Fin 16 => srcCoord ⟨i.1, Nat.lt_trans i.2 (of_decide_eq_true rfl)⟩)).det ≠ 0 ∧
      (∀ (E : Finset (Fin 16384)), E.card ≤ 16 → ∀ u₁ u₂ : Fin 16384 → L, (∀ j ∉ E, u₁ j = u₂ j) →
        topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₁ = topBitCauchyMatrix τ rowOff srcCoord *ᵥ u₂ →
        u₁ = u₂) := by
  sorry

end ServalV2Bounds
