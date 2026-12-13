# Contributing to `ServalV2Bounds`

`ServalV2Bounds` is a Palomar Registry Lean 4 (`leanprover/lean4:v4.35.0-rc2` + Mathlib) formalization repository covering the constant-read rateless MDS bounds, degree-`D` matrix-pencil non-vanishing theorems, and masked shifted-Cauchy trace-mismatch nonsingularity theorems of the Serval v2 erasure-coding architecture.

When extending or maintaining this repository:

1. Keep `Challenge.lean` as a small, independently auditable statement-only surface (`sorry` placeholders, importing only `Mathlib.*`) and implement all proofs inside `ServalV2Bounds/` (re-exported by `Solution.lean`).
2. Keep `comparator.json` and `formalization.yaml` (`version: "v0.4"`, `project.license: "Apache-2.0"`, Apache-2.0 root `LICENSE`) synchronized whenever advertised theorem declarations change, avoiding `sorry`, `native_decide`, or custom axioms outside `["propext", "Quot.sound", "Classical.choice"]`.
3. Run `python3 scripts/check-lean-sources.py`, `ruby scripts/validate-formalization.rb`, `lake build`, `(cd docbuild && lake build ServalV2Bounds:docs)`, and `./scripts/verify-comparator.sh` before submitting revisions.

## Module system and file sizes

Every regular `.lean` source file in the submitted repository must use Lean's
module system and contain at most **10,000 physical lines**. This includes
Challenge, Solution, unused source files, generated certificates, contained
projects, and local path dependencies. Ordinary comments may precede the
`module` header; module documentation belongs after it. Blank and comment lines
count. LF and CRLF each delimit one line; an unterminated final line counts,
and a final newline does not add an empty line.

Lake configuration files named `lakefile.lean` are exempt from the module
header requirement, but still have the 10,000-line cap. Files below `.git` or
`.lake` are excluded; submitted `.lean` symbolic links are rejected so a link
cannot hide an oversized source file. Separately declared
substantive source repositories for thin wrappers receive the same checks.
External pinned Git dependencies are outside this per-file limit; Lean still
checks their compatibility with the module system. The existing Challenge
limits of **1,000 lines and 100 KiB** also apply.

Porting requires more than adding `module`: make the declarations needed by
other modules public, use `public import` where the public interface needs an
import, and expose definitions whose bodies clients need. See
[Lean's modules and visibility reference](https://lean-lang.org/doc/reference/latest/Source-Files-and-Modules/#modules-and-visibility).
Rebuild and rerun Comparator after porting. Split oversized files into smaller
modules or reduce generated certificates; do not hide them in excluded paths.

The submission form and HTTPS intake check a bounded subset of the submitted
repository at the exact commit and report incomplete scans explicitly. They do
not scan separately declared substantive repositories; preparation checks those. The verifier scans the complete
checkout before builds and confirms headers with Lean's parser before running
submitted Lake code. Violations identify the file and require a corrected new
commit. These rules apply to new ordinary submissions and revisions; metadata
corrections retain their registered source and are not retroactively rejected.

Run `python3 scripts/check-lean-sources.py` before `lake build`. CI repeats this
non-executing check before installing dependencies or building. The supplied
modules use public imports and declarations; keep this structure as you add
files. This local check complements the full Palomar reusable workflow.
