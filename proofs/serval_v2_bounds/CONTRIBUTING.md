# Contributing to Serval's Lean proofs

A reviewer should be able to understand a claim in [Challenge.lean](Challenge.lean) before reading its proof. Start with the smallest statement that captures the result, including the field, support and distinctness assumptions it needs.

## Where does the change belong?

| Change | Files to check |
| --- | --- |
| Improve a proof or add a private helper | The relevant module in [ServalV2Bounds/](ServalV2Bounds/) |
| Change a definition used in a statement | The definition in `Challenge.lean` and its counterpart in the proof library |
| Add or change an advertised theorem | Both statement and proof, [AxiomAudit.lean](AxiomAudit.lean), [comparator.json](comparator.json), [formalization.yaml](formalization.yaml) and the [theorem guide](../../docs/math/04-proofs-and-bounds.md) |
| Add a module | [ServalV2Bounds.lean](ServalV2Bounds.lean) and the [package guide](README.md) |

Keep [Solution.lean](Solution.lean) as a re-export of the proof library. The challenge and solution elaborate independently. Check the qualified names, universe parameters and types on both sides. The audit compares the values of shared definitions as well.

## What does the audit allow?

- Use `sorry` only for the advertised theorem bodies in `Challenge.lean`. Keep every definition complete. The challenge uses Mathlib imports and the Lean prelude.
- Keep the proofs symbolic. The allowed axioms are `propext`, `Quot.sound` and `Classical.choice`. The audit checks for `sorryAx`, `Lean.ofReduceBool` and `Lean.trustCompiler`, including in helper proofs. Avoid `native_decide`.
- Keep the ordered list of 29 advertised statements synchronized. If it changes, update the audit's list and count, the two metadata files, any affected witness checks and the documentation together.
- Preserve the `v0.4` metadata format and the proof package's [Apache-2.0 license](LICENSE). The validator checks required sections and unfilled template values.

## How big can the files be?

[The source checker](scripts/check-lean-sources.py) counts physical lines, including blanks and comments. LF and CRLF each end a line. An unterminated last line counts once. A final newline adds no empty line.

| File | Limit | Header |
| --- | --- | --- |
| `Challenge.lean` | The local audit enforces **950 lines** and **102,400 bytes**, within the 1,000-line submission limit | `module` |
| Other regular Lean sources | 10,000 lines each | `module` |
| `lakefile.lean` if present | 10,000 lines | Header optional |

Ordinary comments may precede `module`. Put documentation comments after it. Expose the definitions needed by clients and use `public import` for public dependencies. See [Lean's module and visibility reference](https://lean-lang.org/doc/reference/latest/Source-Files-and-Modules/#modules-and-visibility).

The scan includes contained projects, local path dependencies and generated Lean files. It skips `.git` and `.lake` and rejects symbolic links to Lean sources. Apply the same checks to separately submitted source repositories behind thin wrappers. For external Git dependencies pinned by revision, Lean checks module compatibility and the submission size limits apply only to your own sources.

## How do I check my changes?

Run from this directory with the [pinned toolchain](lean-toolchain). For a fresh checkout, fetch the Mathlib cache as described in the [build guide](README.md#how-do-i-build-the-proofs).

```bash
python3 -B scripts/check-lean-sources.py
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb
lake build Challenge ServalV2Bounds Solution AxiomAudit
lake env leanchecker ServalV2Bounds
lake env leanchecker Solution
lake env leanchecker AxiomAudit
./scripts/verify-comparator.sh
```

The source scan, metadata tests, Lean audit, kernel replay and [comparator](scripts/verify-comparator.sh) check different things. If the comparator stops at `bwrap`, the independent kernels have yet to run. Report that separately from the Lean build result.
