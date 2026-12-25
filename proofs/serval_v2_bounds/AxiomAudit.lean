module

public meta import Lean
public import Solution

public meta section

/-!
# Compile-Time Axiom, Equivalence & Witness Structure Audit (`AxiomAudit.lean`)

Verifies at compile time across `Challenge`, `Solution`, `comparator.json`, `formalization.yaml`,
and all `ServalV2Bounds` modules:
1. `Challenge` (`<= 950` physical lines, well below Palomar's `1,000`-line hard cap, `<= 102,400` B)
   imports only `Init` / `Mathlib.*` and contains `0` definition `sorry`s, custom axioms, opaques,
   unsafe declarations, or compiler-trust reductions.
2. Every one of the `29` advertised public theorems exists as `ConstantInfo.thmInfo` in both
   `Challenge` and `Solution` with identical universe parameters and kernel/meta definitionally
   equal types (`isDefEq`), synchronized with both `comparator.json` and `formalization.yaml`, and
   every `Challenge` domain definition is definitionally equal to its `Solution` counterpart.
3. Transitive axioms (`Lean.collectAxioms`) of all `29` `Solution` theorems lie strictly within
   `{propext, Quot.sound, Classical.choice}`.
4. Full project-module scan across `ServalV2Bounds*`, `Solution`, and `AxiomAudit` — inspecting
   every constant type **and** every definition/theorem body via `ci.value? (allowOpaque := true)`
   (with a compile-time negative self-test on an unadvertised theorem body) — finds `0` custom
   axioms, `0` opaques, `0` unsafe declarations, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
   `0` `Lean.trustCompiler`, and `0` vacuous `True` theorems.
5. Witness declaration and syntactic structure validation across **all 5 pillars** (`5 / 5`):
   confirms that `rateless_constant_read_mds_tight_witness`,
   `nonvacuous_t32_and_t64_trace_mismatch`,
   `r4_cauchy_overflow_restores_full_rank`,
   `priority_gf256_width128_admissible_minors_nonsingular`, and
   `crt_odd_moments_cure_best4_and_gf32_cauchy_witness` carry proved existential non-vacuity
   propositions referencing their expected domain symbols.
-/

namespace ServalV2Bounds.AxiomAudit

open Lean Meta Elab Command

private def advertisedTheorems : List Name := [
  `ServalV2Bounds.rateless_constant_read_mds_bound,
  `ServalV2Bounds.rateless_constant_read_mds_div_bound,
  `ServalV2Bounds.rateless_constant_read_nonlinear_mds_bound,
  `ServalV2Bounds.rateless_mds_ceiling_k1024_m1144_d6,
  `ServalV2Bounds.rateless_mds_ceiling_k4096_m4499_d5,
  `ServalV2Bounds.rateless_mds_ceiling_k16384_m18054_d5,
  `ServalV2Bounds.rateless_mds_ceiling_k65536_m74434_d5,
  `ServalV2Bounds.rateless_constant_read_mds_tight_witness,
  `ServalV2Bounds.masked_shifted_cauchy_clearing_identity,
  `ServalV2Bounds.masked_shifted_cauchy_det_ne_zero_of_lt_natDegree,
  `ServalV2Bounds.masked_shifted_cauchy_det_ne_zero_of_trace_mismatch,
  `ServalV2Bounds.t32_band_three_hole_cleared_poly,
  `ServalV2Bounds.t32_causal_staircase_nonsingular,
  `ServalV2Bounds.t64_four_hole_critical_deg8_cleared_polys,
  `ServalV2Bounds.t64_four_hole_critical_deg8_nonsingular,
  `ServalV2Bounds.nonvacuous_t32_and_t64_trace_mismatch,
  `ServalV2Bounds.r4_single_bank_equal_residue_rank_le,
  `ServalV2Bounds.r4_single_bank_admissible_schedule_singular,
  `ServalV2Bounds.r4_w2048_global_rolling_rank_lt_window,
  `ServalV2Bounds.r4_cauchy_overflow_restores_full_rank,
  `ServalV2Bounds.priority_gf256_width128_admissible_minors_nonsingular,
  `ServalV2Bounds.priority_two_all_one_scoped_width_le_half_card,
  `ServalV2Bounds.promoted_gf32_scoped_tail_row_rank_increment,
  `ServalV2Bounds.crt_tiered_triple_coprime_and_bijective,
  `ServalV2Bounds.crt_three_bank_rank_le_and_parity_fold,
  `ServalV2Bounds.crt_best4_kernel_singular_without_moments,
  `ServalV2Bounds.crt_odd_functional_three_bank_nonzero_guard,
  `ServalV2Bounds.odd_power_moments_frobenius_trap_and_best4_cure,
  `ServalV2Bounds.crt_odd_moments_cure_best4_and_gf32_cauchy_witness
]

private def nonVacuityWitnesses : List (Name × List Name) := [
  (`ServalV2Bounds.rateless_constant_read_mds_tight_witness,
   [`LinearMap.id, `Function.Injective, `Nat.choose]),
  (`ServalV2Bounds.nonvacuous_t32_and_t64_trace_mismatch,
   [`minpoly, `Function.Injective]),
  (`ServalV2Bounds.r4_cauchy_overflow_restores_full_rank,
   [`ServalV2Bounds.r4RollingMatrix, `ServalV2Bounds.topBitCauchyMatrix,
    `ServalV2Bounds.hybridStickyTailBurst]),
  (`ServalV2Bounds.priority_gf256_width128_admissible_minors_nonsingular,
   [`ServalV2Bounds.priorityWidth128Generator, `ServalV2Bounds.IsPriorityHallAdmissible]),
  (`ServalV2Bounds.crt_odd_moments_cure_best4_and_gf32_cauchy_witness,
   [`ServalV2Bounds.crtOddMom4Coeff, `ServalV2Bounds.crtBareCoeff,
    `ServalV2Bounds.topBitCauchyMatrix])
]

private def permittedAxioms : List Name := [
  ``propext,
  ``Quot.sound,
  ``Classical.choice
]

private def forbiddenRefs : List Name := [
  ``sorryAx,
  `Lean.ofReduceBool,
  `Lean.trustCompiler
]

private def isProjectModule (m : Name) : Bool :=
  let s := m.toString
  s == "ServalV2Bounds" || s.startsWith "ServalV2Bounds." ||
  s == "Solution" || s == "AxiomAudit"

private def isAllowedChallengeImport (m : Name) : Bool :=
  let s := m.toString
  s == "Init" || s.startsWith "Init." || s == "Mathlib" || s.startsWith "Mathlib."

private def hasExistentialWitness (e : Expr) : Bool :=
  match e.consumeMData with
  | .app (.app (.const ``Exists _) _) _ => true
  | .app (.app (.const ``And _) _) rhs =>
    match rhs.consumeMData with
    | .app (.app (.const ``Exists _) _) _ => true
    | _ => false
  | _ => false

private def countPhysicalLines (s : String) : Nat :=
  let nl := s.foldl (fun acc c => if c == '\n' then acc + 1 else acc) 0
  if !s.isEmpty && !s.endsWith "\n" then nl + 1 else nl

private def extractYamlAlignmentTheorems (yamlText : String) : List Name :=
  yamlText.splitOn "\n" |>.filterMap fun line =>
    match line.splitOn "lean: \"" with
    | [_, rest] =>
      match rest.splitOn "\"" with
      | nameStr :: _ => some nameStr.toName
      | [] => none
    | _ => none

private def auditConstantClean (modName : Name) (ci : ConstantInfo) : CommandElabM Bool := do
  match ci with
  | .axiomInfo _ =>
    throwError "AxiomAudit: forbidden custom axiom '{ci.name}' in '{modName}'"
  | .opaqueInfo _ =>
    throwError "AxiomAudit: forbidden opaque declaration '{ci.name}' in '{modName}'"
  | .thmInfo tv =>
    if tv.type.isConstOf ``True then
      throwError "AxiomAudit: vacuous True theorem '{ci.name}' in '{modName}'"
  | _ => pure ()
  if ci.isUnsafe then
    throwError "AxiomAudit: forbidden unsafe declaration '{ci.name}' in '{modName}'"
  for u in ci.type.getUsedConstants do
    if forbiddenRefs.contains u then
      throwError "AxiomAudit: '{ci.name}' in '{modName}' references '{u}' in its type"
  if let some v := ci.value? (allowOpaque := true) then
    for u in v.getUsedConstants do
      if forbiddenRefs.contains u then
        throwError "AxiomAudit: '{ci.name}' in '{modName}' references '{u}' in its body"
    return (ci matches .thmInfo _)
  else
    if ci matches .thmInfo _ then
      throwError "AxiomAudit: missing theorem body for '{ci.name}' in '{modName}'"
    return false

elab "#run_serval_streaming_axiom_audit" : command => do
  if advertisedTheorems.length != 29 || advertisedTheorems.eraseDups.length != 29 then
    throwError "AxiomAudit: expected 29 unique advertised theorems"

  -- Self-test: ensure `auditConstantClean` rejects forbidden refs inside an unadvertised `.thmInfo` body
  let fakeBadThm : ConstantInfo := .thmInfo {
    name := `_AxiomAuditSelfTest.badHelper
    levelParams := []
    type := mkConst ``False
    value := mkConst `Lean.ofReduceBool
    all := [`_AxiomAuditSelfTest.badHelper]
  }
  let caughtBad ← try
      let _ ← auditConstantClean `_SelfTest fakeBadThm
      pure false
    catch _ =>
      pure true
  if !caughtBad then
    throwError "AxiomAudit self-test FAILED: auditConstantClean did not inspect theorem body!"

  let challBytes ← liftIO (IO.FS.readBinFile "Challenge.lean")
  let challText ← liftIO (IO.FS.readFile "Challenge.lean")
  let challLines := countPhysicalLines challText
  if challLines > 950 || challBytes.size > 102400 then
    throwError "AxiomAudit: Challenge.lean ({challLines} lines, {challBytes.size} B) exceeds 950 lines / 102400 B"

  let compRaw ← liftIO (IO.FS.readFile "comparator.json")
  let .ok compJson := Json.parse compRaw
    | throwError "AxiomAudit: invalid comparator.json"
  let .ok compArr := compJson.getObjValAs? (Array String) "theorem_names"
    | throwError "AxiomAudit: missing theorem_names in comparator.json"
  if compArr.toList.map String.toName != advertisedTheorems then
    throwError "AxiomAudit: comparator.json theorem_names mismatch"

  let yamlRaw ← liftIO (IO.FS.readFile "formalization.yaml")
  if extractYamlAlignmentTheorems yamlRaw != advertisedTheorems then
    throwError "AxiomAudit: formalization.yaml alignment statements mismatch"

  Lean.initSearchPath (← Lean.findSysroot)
  let envSol  ← liftIO (Lean.importModules #[{ module := `Solution, importAll := true }] {})
  let envChal ← liftIO (Lean.importModules #[{ module := `Challenge, importAll := true }] {})

  let some chalIdx := envChal.header.moduleNames.findIdx? (· == `Challenge)
    | throwError "AxiomAudit: Challenge module missing from imported Challenge environment"
  let chalModData := envChal.header.moduleData[chalIdx]!
  for imp in chalModData.imports do
    if !isAllowedChallengeImport imp.module then
      throwError "AxiomAudit: Challenge imports disallowed module '{imp.module}'"

  let mut chalDefsChecked : Nat := 0
  for ci in chalModData.constants do
    match ci with
    | .axiomInfo _ =>
      throwError "AxiomAudit: Challenge contains custom axiom '{ci.name}'"
    | .opaqueInfo _ =>
      throwError "AxiomAudit: Challenge contains opaque '{ci.name}'"
    | .thmInfo tv =>
      for u in ci.type.getUsedConstants do
        if forbiddenRefs.contains u then
          throwError "AxiomAudit: Challenge theorem '{ci.name}' has forbidden '{u}' in type"
      if ci.name.isInternalDetail || (`ServalV2Bounds.HybridStickyState).isPrefixOf ci.name then
        for u in tv.value.getUsedConstants do
          if forbiddenRefs.contains u then
            throwError "AxiomAudit: internal Challenge theorem '{ci.name}' uses forbidden '{u}'"
        let some (ConstantInfo.thmInfo tvSolAux) := envSol.find? ci.name
          | throwError "AxiomAudit: auxiliary Challenge theorem '{ci.name}' missing in Solution"
        let (eqAux, _) ← liftIO ((Meta.isDefEq tv.type tvSolAux.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        if !eqAux then
          throwError "AxiomAudit: auxiliary Challenge theorem '{ci.name}' failed isDefEq"
      else if !advertisedTheorems.contains ci.name then
        throwError "AxiomAudit: Challenge declares unadvertised theorem '{ci.name}'"
    | _ =>
      if ci.isUnsafe then
        throwError "AxiomAudit: Challenge declaration '{ci.name}' is unsafe"
      for u in ci.type.getUsedConstants do
        if forbiddenRefs.contains u then
          throwError "AxiomAudit: Challenge definition '{ci.name}' has forbidden '{u}' in type"
      if let some v := ci.value? (allowOpaque := true) then
        for u in v.getUsedConstants do
          if forbiddenRefs.contains u then
            throwError "AxiomAudit: Challenge definition '{ci.name}' uses forbidden '{u}' (definition sorry!)"
      if let .defnInfo dvChal := ci then
        let some (ConstantInfo.defnInfo dvSol) := envSol.find? ci.name
          | throwError "AxiomAudit: Challenge definition '{ci.name}' missing as defnInfo in Solution"
        if dvChal.levelParams != dvSol.levelParams then
          throwError "AxiomAudit: universe parameter mismatch on definition '{ci.name}'"
        let (eqType, _) ← liftIO ((Meta.isDefEq dvChal.type dvSol.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        let (eqVal, _)  ← liftIO ((Meta.isDefEq dvChal.value dvSol.value).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        if !eqType || !eqVal then
          throwError "AxiomAudit: Challenge/Solution definition '{ci.name}' failed isDefEq"
        chalDefsChecked := chalDefsChecked + 1

  for thm in advertisedTheorems do
    let some (ConstantInfo.thmInfo tvChal) := envChal.find? thm
      | throwError "AxiomAudit: advertised theorem '{thm}' missing as thmInfo in Challenge"
    let some (ConstantInfo.thmInfo tvSol) := envSol.find? thm
      | throwError "AxiomAudit: advertised theorem '{thm}' missing as thmInfo in Solution"
    if tvSol.type.isConstOf ``True then
      throwError "AxiomAudit: Solution theorem '{thm}' has vacuous True type"
    if tvChal.levelParams != tvSol.levelParams then
      throwError "AxiomAudit: universe parameter mismatch between Challenge and Solution on '{thm}'"
    let (eqThm, _) ← liftIO ((Meta.isDefEq tvChal.type tvSol.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
    if !eqThm then
      throwError "AxiomAudit: Challenge and Solution types are NOT isDefEq for '{thm}'"
    let (axs, _) ← liftIO (((Lean.collectAxioms thm : CoreM (Array Name))).toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
    for ax in axs do
      if !permittedAxioms.contains ax then
        throwError "AxiomAudit: theorem '{thm}' depends on unpermitted axiom '{ax}'"

  for (wName, reqSyms) in nonVacuityWitnesses do
    let some (ConstantInfo.thmInfo wv) := envSol.find? wName
      | throwError "AxiomAudit: missing non-vacuity witness '{wName}'"
    if !hasExistentialWitness wv.type then
      throwError "AxiomAudit: non-vacuity witness '{wName}' must carry an existential witness proposition"
    let usedType := wv.type.getUsedConstants
    for req in reqSyms do
      if !usedType.contains req then
        throwError "AxiomAudit: non-vacuity witness '{wName}' missing required domain symbol '{req}'"

  let modNames := envSol.header.moduleNames
  let modData  := envSol.header.moduleData
  let mut scannedMods : Nat := 0
  let mut scannedThmBodies : Nat := 0
  for idx in [:modNames.size] do
    let mName := modNames[idx]!
    if isProjectModule mName then
      scannedMods := scannedMods + 1
      for ci in modData[idx]!.constants do
        if (← auditConstantClean mName ci) then
          scannedThmBodies := scannedThmBodies + 1
  let envSelf ← getEnv
  for (_, ci) in envSelf.constants.map₂.toList do
    if (← auditConstantClean `AxiomAudit ci) then
      scannedThmBodies := scannedThmBodies + 1
  if scannedMods < 7 then
    throwError "AxiomAudit: expected >= 7 project modules scanned, got {scannedMods}"
  if scannedThmBodies < 350 then
    throwError "AxiomAudit: expected >= 350 theorem bodies scanned with allowOpaque := true, got {scannedThmBodies}"

  logInfo m!"AxiomAudit PASS: 29/29 theorems isDefEq (Challenge == Solution, JSON/YAML synced), {chalDefsChecked} Challenge defs sorry-free & isDefEq, 5/5 witness declarations structurally validated, {scannedMods} project modules & {scannedThmBodies} theorem bodies scanned (axioms <= \{propext, Quot.sound, Classical.choice}, 0 sorryAx/ofReduceBool/trustCompiler)."

#run_serval_streaming_axiom_audit

end ServalV2Bounds.AxiomAudit
