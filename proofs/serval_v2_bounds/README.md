# Serval proofs in Lean

Why does the HIGH-only row use a square? Why does Tiny need a 32-bit field for 64-byte packets? The [mathematical guide](../../math.md) gives the intuition. This package lets you check the exact claims with Lean and Mathlib.

**`ServalV2Bounds` advertises 29 theorems in five proof modules.** They concern matrices, finite fields and counting bounds. Applying one to a stream requires checking its hypotheses against the actual labels, support and decoder state.

## Where should I start?

| If you're interested in… | Open this proof module | Theorems |
| --- | --- | ---: |
| What can be recovered from repairs that each read a fixed number of cells | [RatelessMdsBound](ServalV2Bounds/RatelessMdsBound.lean) | 8 |
| Clearing denominators and proving Tiny body matrices invertible | [ShiftedCauchy](ServalV2Bounds/ShiftedCauchy.lean) | 8 |
| Rank limits for a specified row family and a Cauchy tail model | [R4RollingBounds](ServalV2Bounds/R4RollingBounds.lean) | 4 |
| The sharp width of a three-row byte code and conditions for promotion to add rank | [PriorityWidth128](ServalV2Bounds/PriorityWidth128.lean) | 3 |
| Three residue groups, four-packet cancellation, odd powers and Cauchy examples | [CrtBucketBounds](ServalV2Bounds/CrtBucketBounds.lean) | 6 |

[Chapter 4](../../docs/math/04-proofs-and-bounds.md) lists every advertised theorem by name with its assumptions. For the encoder's actual rolling coefficient rule, read [chapter 2](../../docs/math/02-general-and-tiny.md) alongside `CrtBucketBounds`. Use the row definitions in `R4RollingBounds` only when its own hypotheses hold.

### How do I read a statement?

Try `t32_causal_staircase_nonsingular` in [Challenge.lean](Challenge.lean). Start at the conclusion, a nonzero determinant. Then work back through the inputs.

- The shift has degree four over a field of characteristic two. The cubic coefficient of its minimal polynomial lies outside the additive subgroup containing the labels.
- There are one to three missing bodies. The selected row labels are distinct and the source labels are distinct.
- The left and right edges of the visibility intervals are monotone and each row sees its diagonal entry.

Now compare the [Tiny example](../../codec_details.md#4-tiny-mode). The theorem explains why the bodies have a unique solution. The last byte of each repair carries a separate system for length flags. That system has to be checked on its own.

## How do I build the proofs?

Run these commands from `proofs/serval_v2_bounds`. The [toolchain file](lean-toolchain) pins `leanprover/lean4:v4.35.0-rc2`. [Lake](lakefile.toml) uses the dependency revisions in [lake-manifest.json](lake-manifest.json). A fresh checkout needs access to those dependencies and the Mathlib cache.

```bash
python3 -B scripts/check-lean-sources.py
lake exe cache get
lake build Challenge ServalV2Bounds Solution AxiomAudit
lake env leanchecker ServalV2Bounds
lake env leanchecker Solution
lake env leanchecker AxiomAudit
```

The default `lake build` includes the four named targets. Look for **`AxiomAudit PASS`**. A build of `Challenge` alone checks that the statements elaborate. It does not check their proofs.

<details>
<summary>Why does Lean warn about sorry in Challenge?</summary>

[Challenge.lean](Challenge.lean) contains the definitions and the 29 statements with deliberately unfilled theorem bodies. The [solution](Solution.lean) imports [the proof library](ServalV2Bounds.lean) independently. The actual proofs are in [ServalV2Bounds/](ServalV2Bounds/).

[The audit](AxiomAudit.lean) loads the two environments separately and checks that corresponding theorem types, definitions and definition bodies are definitionally equal. It checks the ordered names against [comparator.json](comparator.json) and [formalization.yaml](formalization.yaml). The permitted axioms are `propext`, `Quot.sound` and `Classical.choice`.

The audit checks 50 challenge definitions and the structure of five witness declarations. With the pinned dependencies it reports seven project modules and 417 theorem bodies including helpers. That larger number counts internal proofs too. The public list still contains 29.

</details>

## How do I check the submission files?

The metadata checks use Ruby. The comparator script uses Bash, Python 3, `bwrap` with permission to create namespaces, and the bundled Lean tools. It prepares a temporary configuration for the independent NanoDa and `con-ron` kernels.

```bash
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb
./scripts/verify-comparator.sh
```

This Lean proof project uses [Apache-2.0](LICENSE). The Serval codec uses [BSD-3-Clause](../../License.md).

[Contributing](CONTRIBUTING.md) · [Serval library](../../README.md)
