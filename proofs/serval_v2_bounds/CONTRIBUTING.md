# Contributing to `ServalV2Bounds`

`ServalV2Bounds` is a Palomar Registry Lean 4 (`leanprover/lean4:v4.35.0-rc2` + Mathlib) formalization repository (`29` machine-checked theorems) covering five mathematical pillars of the Serval causal sliding-window streaming erasure-coding architecture: (1) constant-read low-RAM rateless MDS impossibility bounds (`ServalV2Bounds/RatelessMdsBound.lean`, `8` theorems), (2) masked shifted-Cauchy denominator-clearing and trace-mismatch nonsingularity theorems (`ServalV2Bounds/ShiftedCauchy.lean`, `8` theorems), (3) `R4`/`R6` rolling-window rank ceilings and sticky-tail Cauchy overflow restoration theorems (`ServalV2Bounds/R4RollingBounds.lean`, `4` theorems), (4) sharp width-`128` 3-row byte priority code nonsingularity, projective-line involution optimality, and promoted `GF(2^32)` scoped tail rank increment theorems (`ServalV2Bounds/PriorityWidth128.lean`, `3` theorems), and (5) `Serval 3.0.0` tiered pure-XOR CRT-bucket, odd-moment, and `GF(2^32)` Cauchy overflow bounds (`ServalV2Bounds/CrtBucketBounds.lean`, `6` theorems).

When extending or maintaining this repository:

1. Keep `Challenge.lean` as a small, independently auditable statement-only surface (`<= 1,000` physical lines, `<= 102,400` bytes, `0` definition holes, `sorry` strictly on advertised theorem bodies, importing only `Mathlib.*`) and implement all proofs inside `ServalV2Bounds/` (re-exported by `Solution.lean`).
2. Keep `comparator.json`, `formalization.yaml` (`version: "v0.4"`, `project.license: "Apache-2.0"`, Apache-2.0 root `LICENSE`), and `AxiomAudit.lean` synchronized whenever advertised theorem declarations change, avoiding `sorry` outside `Challenge.lean`, `native_decide`, or custom axioms outside `["propext", "Quot.sound", "Classical.choice"]`.
3. Run `python3 -B scripts/check-lean-sources.py`, `ruby scripts/validate-formalization.rb formalization.yaml`, `ruby test/validate_formalization_test.rb`, `lake build Challenge ServalV2Bounds Solution AxiomAudit`, `lake env leanchecker ServalV2Bounds`, `lake env leanchecker Solution`, `lake env leanchecker AxiomAudit`, and `./scripts/verify-comparator.sh` before submitting revisions.

## Module system and file sizes

Every regular `.lean` source file in the submitted repository must use Lean's
module system and contain at most **10,000 physical lines**. This includes
Challenge, Solution, AxiomAudit, unused source files, generated certificates,
contained projects, and local path dependencies. Ordinary comments may precede
the `module` header; module documentation belongs after it. Blank and comment
lines count. LF and CRLF each delimit one line; an unterminated final line
counts, and a final newline does not add an empty line.

Lake configuration files named `lakefile.lean` are exempt from the module
header requirement, but still have the 10,000-line cap. Files below `.git` or
`.lake` are excluded; submitted `.lean` symbolic links are rejected so a link
cannot hide an oversized source file. Separately declared substantive source
repositories for thin wrappers receive the same checks. External pinned Git
dependencies are outside this per-file limit; Lean still checks their
compatibility with the module system. The Challenge limits of **1,000 lines and
100 KiB (`102,400` bytes)** also apply.

Porting requires more than adding `module`: make the declarations needed by
other modules public, use `public import` where the public interface needs an
import, and expose definitions whose bodies clients need. See
[Lean's modules and visibility reference](https://lean-lang.org/doc/reference/latest/Source-Files-and-Modules/#modules-and-visibility).
Rebuild and rerun `./scripts/verify-comparator.sh` after porting.
