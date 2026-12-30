module

public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Finset.Powerset
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Data.ZMod.Basic
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.FiniteDimensional.Defs
public import Mathlib.LinearAlgebra.StdBasis

public section

/-!
# Constant-Read Low-RAM Rateless MDS Impossibility Proofs

Formal proofs of all eight theorems in Section 1 of `Challenge.lean`:
- `rateless_constant_read_mds_bound`
- `rateless_constant_read_mds_div_bound`
- `rateless_constant_read_nonlinear_mds_bound`
- `rateless_mds_ceiling_k1024_m1144_d6` (`R ≤ 2003`)
- `rateless_mds_ceiling_k4096_m4499_d5` (`R ≤ 6556`)
- `rateless_mds_ceiling_k16384_m18054_d5` (`R ≤ 26626`)
- `rateless_mds_ceiling_k65536_m74434_d5` (`R ≤ 123871`)
- `rateless_constant_read_mds_tight_witness`
-/

open scoped BigOperators

namespace ServalV2Bounds

/-! ### Combinatorial Double-Counting Engine -/

private lemma card_supersets_in_powersetCard
    {M k d : ℕ} (hdk : d ≤ k)
    (S : Finset (Fin M)) (hS : S.card = d) :
    (((Finset.univ : Finset (Fin M)).powersetCard k).filter (fun U => S ⊆ U)).card =
      Nat.choose (M - d) (k - d) := by
  set 𝒜 := ((Finset.univ : Finset (Fin M)).powersetCard k).filter (fun U => S ⊆ U)
  set ℬ := ((Finset.univ \ S : Finset (Fin M)).powersetCard (k - d))
  have hbij : ℬ.card = 𝒜.card := by
    refine Finset.card_bij (fun W _ => S ∪ W) ?_ ?_ ?_
    · intro W hW
      rw [Finset.mem_powersetCard] at hW
      rcases hW with ⟨hW_sub, hW_card⟩
      have hdisj : Disjoint S W :=
        Finset.disjoint_left.mpr fun x hxS hxW => (Finset.mem_sdiff.mp (hW_sub hxW)).2 hxS
      rw [Finset.mem_filter, Finset.mem_powersetCard]
      refine ⟨⟨Finset.subset_univ _, ?_⟩, Finset.subset_union_left⟩
      rw [Finset.card_union_of_disjoint hdisj, hS, hW_card]
      omega
    · intro W₁ hW₁ W₂ hW₂ hEq
      rw [Finset.mem_powersetCard] at hW₁ hW₂
      have hd₁ : Disjoint S W₁ :=
        Finset.disjoint_left.mpr fun x hxS hxW => (Finset.mem_sdiff.mp (hW₁.1 hxW)).2 hxS
      have hd₂ : Disjoint S W₂ :=
        Finset.disjoint_left.mpr fun x hxS hxW => (Finset.mem_sdiff.mp (hW₂.1 hxW)).2 hxS
      have hs₁ : (S ∪ W₁) \ S = W₁ := Finset.union_sdiff_cancel_left hd₁
      have hs₂ : (S ∪ W₂) \ S = W₂ := Finset.union_sdiff_cancel_left hd₂
      rw [← hs₁, ← hs₂, hEq]
    · intro U hU
      rw [Finset.mem_filter, Finset.mem_powersetCard] at hU
      rcases hU with ⟨⟨_, hU_card⟩, hSU⟩
      refine ⟨U \ S, ?_, Finset.union_sdiff_of_subset hSU⟩
      rw [Finset.mem_powersetCard]
      refine ⟨Finset.sdiff_subset_sdiff (Finset.subset_univ U) (fun _ h => h), ?_⟩
      rw [Finset.card_sdiff_of_subset hSU, hU_card, hS]
  have huniv : (Finset.univ \ S).card = M - d := by
    rw [Finset.card_sdiff_of_subset (Finset.subset_univ S), Finset.card_univ,
      Fintype.card_fin, hS]
  rw [← hbij, Finset.card_powersetCard, huniv]

private lemma double_count_supports
    {K M R d B : ℕ} (hKM : K - 1 ≤ M)
    (supp : Fin R → Finset (Fin M))
    (hsupp : ∀ r, (supp r).card ≤ d)
    (hcap : ∀ U : Finset (Fin M), U.card = K - 1 →
      (Finset.univ.filter (fun r : Fin R => supp r ⊆ U)).card ≤ B) :
    R * Nat.choose (K - 1) d ≤ B * Nat.choose M d := by
  by_cases hd : d ≤ K - 1
  · have hdM : d ≤ M := le_trans hd hKM
    have hex : ∀ r : Fin R, ∃ S : Finset (Fin M), supp r ⊆ S ∧ S.card = d := by
      intro r
      have hrem : d - (supp r).card ≤ (Finset.univ \ supp r).card := by
        rw [Finset.card_sdiff_of_subset (Finset.subset_univ (supp r)), Finset.card_univ,
          Fintype.card_fin]
        have := hsupp r
        omega
      obtain ⟨W, hW_sub, hW_card⟩ := Finset.exists_subset_card_eq hrem
      have hdisj : Disjoint (supp r) W :=
        Finset.disjoint_left.mpr fun x hxS hxW => (Finset.mem_sdiff.mp (hW_sub hxW)).2 hxS
      refine ⟨supp r ∪ W, Finset.subset_union_left, ?_⟩
      rw [Finset.card_union_of_disjoint hdisj, hW_card]
      have := hsupp r
      omega
    choose S hS_sub hS_card using hex
    set 𝒜 := (Finset.univ : Finset (Fin M)).powersetCard (K - 1)
    have hsum_eq :
        (∑ r : Fin R, (𝒜.filter (fun U => S r ⊆ U)).card) =
          ∑ U ∈ 𝒜, (Finset.univ.filter (fun r : Fin R => S r ⊆ U)).card := by
      simp_rw [Finset.card_filter]
      exact Finset.sum_comm
    have hLHS :
        (∑ r : Fin R, (𝒜.filter (fun U => S r ⊆ U)).card) =
          R * Nat.choose (M - d) (K - 1 - d) := by
      have hterm : ∀ r : Fin R,
          (𝒜.filter (fun U => S r ⊆ U)).card = Nat.choose (M - d) (K - 1 - d) :=
        fun r => card_supersets_in_powersetCard hd (S r) (hS_card r)
      simp [hterm]
    have hRHS :
        (∑ U ∈ 𝒜, (Finset.univ.filter (fun r : Fin R => S r ⊆ U)).card) ≤
          B * Nat.choose M (K - 1) := by
      have hle : ∀ U ∈ 𝒜, (Finset.univ.filter (fun r : Fin R => S r ⊆ U)).card ≤ B := by
        intro U hU
        rw [Finset.mem_powersetCard] at hU
        refine le_trans (Finset.card_le_card ?_) (hcap U hU.2)
        intro r hr
        rw [Finset.mem_filter] at hr ⊢
        exact ⟨hr.1, fun x hx => hr.2 (hS_sub r hx)⟩
      calc
        (∑ U ∈ 𝒜, (Finset.univ.filter (fun r : Fin R => S r ⊆ U)).card)
            ≤ ∑ _U ∈ 𝒜, B := Finset.sum_le_sum hle
        _ = 𝒜.card * B := by simp
        _ = B * Nat.choose M (K - 1) := by
            rw [Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin, mul_comm]
    have hineq : R * Nat.choose (M - d) (K - 1 - d) ≤ B * Nat.choose M (K - 1) := by
      linarith [hsum_eq, hLHS, hRHS]
    have hchoose_id :
        Nat.choose M (K - 1) * Nat.choose (K - 1) d =
          Nat.choose M d * Nat.choose (M - d) (K - 1 - d) :=
      Nat.choose_mul (n := M) hd
    have hmul :
        (R * Nat.choose (K - 1) d) * Nat.choose (M - d) (K - 1 - d) ≤
          (B * Nat.choose M d) * Nat.choose (M - d) (K - 1 - d) := by
      calc
        (R * Nat.choose (K - 1) d) * Nat.choose (M - d) (K - 1 - d)
            = (R * Nat.choose (M - d) (K - 1 - d)) * Nat.choose (K - 1) d := by ring
        _ ≤ (B * Nat.choose M (K - 1)) * Nat.choose (K - 1) d :=
            Nat.mul_le_mul_right _ hineq
        _ = B * (Nat.choose M (K - 1) * Nat.choose (K - 1) d) := by ring
        _ = B * (Nat.choose M d * Nat.choose (M - d) (K - 1 - d)) := by rw [hchoose_id]
        _ = (B * Nat.choose M d) * Nat.choose (M - d) (K - 1 - d) := by ring
    have hpos : 0 < Nat.choose (M - d) (K - 1 - d) :=
      Nat.choose_pos (by omega)
    exact Nat.le_of_mul_le_mul_right hmul hpos
  · have hzero : Nat.choose (K - 1) d = 0 := Nat.choose_eq_zero_of_lt (by omega)
    rw [hzero, mul_zero]
    exact Nat.zero_le _

/-! ### Main Linear and Nonlinear Impossibility Theorems -/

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
  refine double_count_supports hKM supp hsupp ?_
  intro U hU
  by_contra hgt
  have hge : K + t ≤ (Finset.univ.filter (fun r : Fin R => supp r ⊆ U)).card := by omega
  obtain ⟨I, hI_sub, hI_card⟩ := Finset.exists_subset_card_eq hge
  let resU : (Fin K → F) →ₗ[F] (U → F) :=
    { toFun := fun x m => enc x m.1
      map_add' := fun x y => by ext m; simp
      map_smul' := fun c x => by ext m; simp }
  have hnot_inj : ¬ Function.Injective resU := by
    intro hinj
    have hdim := LinearMap.finrank_le_finrank_of_injective hinj
    rw [Module.finrank_pi, Module.finrank_pi, Fintype.card_fin, Fintype.card_coe, hU] at hdim
    omega
  rw [Function.Injective] at hnot_inj
  push Not at hnot_inj
  rcases hnot_inj with ⟨x, y, hEqU, hne⟩
  have hmds_eq :
      (fun r : I => readMap r.1 (enc x)) = (fun r : I => readMap r.1 (enc y)) := by
    funext r
    have hrU : supp r.1 ⊆ U := (Finset.mem_filter.mp (hI_sub r.2)).2
    have hdiff_zero : readMap r.1 (enc (x - y)) = 0 := by
      apply hsupp_zero r.1 (enc (x - y))
      intro m hm
      have hxy : resU x ⟨m, hrU hm⟩ = resU y ⟨m, hrU hm⟩ := congrFun hEqU ⟨m, hrU hm⟩
      simp [resU, sub_eq_zero] at hxy ⊢
      exact hxy
    rw [map_sub, map_sub, sub_eq_zero] at hdiff_zero
    exact hdiff_zero
  exact hne (hmds I hI_card hmds_eq)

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
  have hmul := rateless_constant_read_mds_bound hK hKM enc supp hsupp readMap hsupp_zero hmds
  exact (Nat.le_div_iff_mul_le (Nat.choose_pos hd)).mpr hmul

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
  refine double_count_supports hKM supp hsupp ?_
  intro U hU
  by_contra hgt
  have hge : K + t ≤ (Finset.univ.filter (fun r : Fin R => supp r ⊆ U)).card := by omega
  obtain ⟨I, hI_sub, hI_card⟩ := Finset.exists_subset_card_eq hge
  let resU : (Fin K → α) → (U → α) := fun x m => enc x m.1
  have hcard_lt : Fintype.card (U → α) < Fintype.card (Fin K → α) := by
    rw [Fintype.card_fun, Fintype.card_fun, Fintype.card_coe, Fintype.card_fin, hU]
    exact Nat.pow_lt_pow_right hα (by omega)
  obtain ⟨x, y, hne, hEqU⟩ := Fintype.exists_ne_map_eq_of_card_lt resU hcard_lt
  have hmds_eq :
      (fun r : I => readFn r.1 (enc x)) = (fun r : I => readFn r.1 (enc y)) := by
    funext r
    have hrU : supp r.1 ⊆ U := (Finset.mem_filter.mp (hI_sub r.2)).2
    apply hread r.1 (enc x) (enc y)
    intro m hm
    exact congrFun hEqU ⟨m, hrU hm⟩
  exact hne (hmds I hI_card hmds_eq)

/-! ### Fast Exact Binomial Product Lemmas & Four Concrete Table 15.3 Ceilings -/

private lemma choose_five_mul (n : ℕ) :
    Nat.choose n 5 * 120 = n * (n - 1) * (n - 2) * (n - 3) * (n - 4) := by
  have h1 : Nat.choose n 1 = n := Nat.choose_one_right n
  have h2 : Nat.choose n 2 * 2 = Nat.choose n 1 * (n - 1) :=
    Nat.choose_succ_right_eq n 1
  have h3 : Nat.choose n 3 * 3 = Nat.choose n 2 * (n - 2) :=
    Nat.choose_succ_right_eq n 2
  have h4 : Nat.choose n 4 * 4 = Nat.choose n 3 * (n - 3) :=
    Nat.choose_succ_right_eq n 3
  have h5 : Nat.choose n 5 * 5 = Nat.choose n 4 * (n - 4) :=
    Nat.choose_succ_right_eq n 4
  calc
    Nat.choose n 5 * 120 = (Nat.choose n 5 * 5) * 24 := by ring
    _ = (Nat.choose n 4 * 4) * (n - 4) * 6 := by rw [h5]; ring
    _ = (Nat.choose n 3 * 3) * (n - 3) * (n - 4) * 2 := by rw [h4]; ring
    _ = (Nat.choose n 2 * 2) * (n - 2) * (n - 3) * (n - 4) := by rw [h3]; ring
    _ = n * (n - 1) * (n - 2) * (n - 3) * (n - 4) := by rw [h2, h1]

private lemma choose_six_mul (n : ℕ) :
    Nat.choose n 6 * 720 = n * (n - 1) * (n - 2) * (n - 3) * (n - 4) * (n - 5) := by
  have h5 := choose_five_mul n
  have h6 : Nat.choose n 6 * 6 = Nat.choose n 5 * (n - 5) :=
    Nat.choose_succ_right_eq n 5
  calc
    Nat.choose n 6 * 720 = (Nat.choose n 6 * 6) * 120 := by ring
    _ = (Nat.choose n 5 * 120) * (n - 5) := by rw [h6]; ring
    _ = n * (n - 1) * (n - 2) * (n - 3) * (n - 4) * (n - 5) := by rw [h5]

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
  have hb := rateless_constant_read_mds_bound (t := 0) (by omega) (by omega)
    enc supp hsupp readMap hsupp_zero (by simpa using hmds)
  have hmul : R * (Nat.choose 1023 6 * 720) ≤ 1023 * (Nat.choose 1144 6 * 720) := by
    calc
      R * (Nat.choose 1023 6 * 720) = (R * Nat.choose (1024 - 1) 6) * 720 := by ring
      _ ≤ ((1024 + 0 - 1) * Nat.choose 1144 6) * 720 := Nat.mul_le_mul_right 720 hb
      _ = 1023 * (Nat.choose 1144 6 * 720) := by ring
  rw [choose_six_mul 1023, choose_six_mul 1144] at hmul
  omega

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
  have hb := rateless_constant_read_mds_bound (t := 0) (by omega) (by omega)
    enc supp hsupp readMap hsupp_zero (by simpa using hmds)
  have hmul : R * (Nat.choose 4095 5 * 120) ≤ 4095 * (Nat.choose 4499 5 * 120) := by
    calc
      R * (Nat.choose 4095 5 * 120) = (R * Nat.choose (4096 - 1) 5) * 120 := by ring
      _ ≤ ((4096 + 0 - 1) * Nat.choose 4499 5) * 120 := Nat.mul_le_mul_right 120 hb
      _ = 4095 * (Nat.choose 4499 5 * 120) := by ring
  rw [choose_five_mul 4095, choose_five_mul 4499] at hmul
  omega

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
  have hb := rateless_constant_read_mds_bound (t := 0) (by omega) (by omega)
    enc supp hsupp readMap hsupp_zero (by simpa using hmds)
  have hmul : R * (Nat.choose 16383 5 * 120) ≤ 16383 * (Nat.choose 18054 5 * 120) := by
    calc
      R * (Nat.choose 16383 5 * 120) = (R * Nat.choose (16384 - 1) 5) * 120 := by ring
      _ ≤ ((16384 + 0 - 1) * Nat.choose 18054 5) * 120 := Nat.mul_le_mul_right 120 hb
      _ = 16383 * (Nat.choose 18054 5 * 120) := by ring
  rw [choose_five_mul 16383, choose_five_mul 18054] at hmul
  omega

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
  have hb := rateless_constant_read_mds_bound (t := 0) (by omega) (by omega)
    enc supp hsupp readMap hsupp_zero (by simpa using hmds)
  have hmul : R * (Nat.choose 65535 5 * 120) ≤ 65535 * (Nat.choose 74434 5 * 120) := by
    calc
      R * (Nat.choose 65535 5 * 120) = (R * Nat.choose (65536 - 1) 5) * 120 := by ring
      _ ≤ ((65536 + 0 - 1) * Nat.choose 74434 5) * 120 := Nat.mul_le_mul_right 120 hb
      _ = 65535 * (Nat.choose 74434 5 * 120) := by ring
  rw [choose_five_mul 65535, choose_five_mul 74434] at hmul
  omega

/-! ### Non-Vacuity & Equality-Tightness Witness (`K = 2, M = 2, R = 4, d = 1, t = 1`) -/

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
  let idx : Fin 4 → Fin 2 := fun r => ⟨r.1 / 2, by omega⟩
  let enc : (Fin 2 → ZMod 2) →ₗ[ZMod 2] (Fin 2 → ZMod 2) :=
    { toFun := fun x i => if i = 0 then x 0 + x 1 else x 1
      map_add' := by
        intro x y; funext i; fin_cases i
        · dsimp; ring
        · rfl
      map_smul' := by
        intro c x; funext i; fin_cases i
        · dsimp; ring
        · rfl }
  have henc_ne : enc ≠ LinearMap.id := by
    intro heq
    have hv : enc (![0, 1] : Fin 2 → ZMod 2) 0 = LinearMap.id (![0, 1] : Fin 2 → ZMod 2) 0 :=
      congrFun (LinearMap.congr_fun heq ![0, 1]) 0
    dsimp [enc] at hv
    exact one_ne_zero hv
  refine ⟨enc, fun r => {idx r}, fun r => LinearMap.proj (idx r), henc_ne, ?_, ?_, ?_, ?_⟩
  · intro r
    simp
  · intro r u hu
    exact hu (idx r) (Finset.mem_singleton_self _)
  · intro I hI x y hxy
    have h0 : (0 : Fin 4) ∈ I ∨ (1 : Fin 4) ∈ I := by
      by_contra hnone
      push Not at hnone
      have hsub : I ⊆ ({2, 3} : Finset (Fin 4)) := by
        intro r hr
        fin_cases r <;> simp_all
      have hle := Finset.card_le_card hsub
      have h23 : ({2, 3} : Finset (Fin 4)).card ≤ 2 := Finset.card_insert_le _ _
      omega
    have h1 : (2 : Fin 4) ∈ I ∨ (3 : Fin 4) ∈ I := by
      by_contra hnone
      push Not at hnone
      have hsub : I ⊆ ({0, 1} : Finset (Fin 4)) := by
        intro r hr
        fin_cases r <;> simp_all
      have hle := Finset.card_le_card hsub
      have h01 : ({0, 1} : Finset (Fin 4)).card ≤ 2 := Finset.card_insert_le _ _
      omega
    have he1 : x 1 = y 1 := by
      rcases h1 with hr | hr
      · simpa [idx, enc] using congrFun hxy ⟨2, hr⟩
      · simpa [idx, enc] using congrFun hxy ⟨3, hr⟩
    have he01 : x 0 + x 1 = y 0 + y 1 := by
      rcases h0 with hr | hr
      · simpa [idx, enc] using congrFun hxy ⟨0, hr⟩
      · simpa [idx, enc] using congrFun hxy ⟨1, hr⟩
    rw [he1] at he01
    have he0 : x 0 = y 0 := add_right_cancel he01
    funext i
    fin_cases i
    · exact he0
    · exact he1
  · decide

end ServalV2Bounds
