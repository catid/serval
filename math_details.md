# Serval mathematics

Why do two repairs sometimes recover two missing packets and sometimes recover none? Start with [the five-minute explanation](math.md) or [work through an actual pair of repairs](codec_details.md#the-same-loss-on-the-wire).

The five chapters below follow the calculation from field arithmetic through the guarantees you can use on a live stream.

| Chapter | A question it answers |
| --- | --- |
| 1. [Fields and byte layout](docs/math/01-fields-and-layout.md) | How does `9a12 · 7b53` become `1b66`, and where do the two answer bytes go? |
| 2. [General and Tiny](docs/math/02-general-and-tiny.md) | Why can a rolling repair miss a packet at 256 positions? When does a Cauchy repair give a guarantee? |
| 3. [Priority](docs/math/03-priority.md) | Can three equations recover both HIGH packets when four packets are missing? |
| 4. [Proofs and bounds](docs/math/04-proofs-and-bounds.md) | Which statements did Lean check? What assumptions do they need? |
| 5. [Measurements and references](docs/math/05-measurements-and-references.md) | Which measurements cover my workload, and where do the formulas come from? |

## How do I read the equations?

Packets are vectors. A scalar weight multiplies each field element of a packet. Field addition, subtraction and XOR produce the same bits. Use ordinary integer arithmetic for sequence numbers, modular indices and byte counts.

| Symbol | Meaning in the codec chapters |
| --- | --- |
| $`s,D_s`$ | Sequence number and framed source. Sequence numbers start at zero. |
| $`W,w`$ | Configured window size and the number of sources currently in it |
| $`E,I_E`$ | Exclusive endpoint and the full window $`[\max(0,E-W),E)`$ |
| $`S`$ | Coded body size in bytes when counting work |
| $`S_r`$ | Support of repair $`r`$, the positions included in the equation |
| $`c_{r,s}`$ | Coefficient of source $`s`$ in repair $`r`$ |
| $`e,G`$ | Number of unknown packets and their coefficient matrix |
| $`F,K,L`$ | The nested fields with $`2^8`$, $`2^{16}`$ and $`2^{32}`$ elements |
| $`u,v`$ | Extension elements satisfying $`u^2=u+\mathtt{20}`$ and $`v^2=v+\mathtt{2000}`$ with hexadecimal constants |

A coefficient of zero is possible even for a selected source in a wide rolling window. To work out actual rank, build the matrix from the weights. A pattern of covered and uncovered positions alone is enough only under specific hypotheses.

<details>
<summary>What do the letters on the implementation side mean?</summary>

`R4` is the General rolling encoder, `M2-DEC` its incremental decoder, and `T32` the Tiny code. `UEP` means unequal error protection. The public API calls it Priority.

In the [workspace reference](code_math.md), `U` limits active erasures, `J` controls reordering and `Q` controls pending repairs. They describe local resources. The peers agree on the coding parameters, and each receiver chooses its own limits.

In a theorem, letters are local to the statement. For instance `K` in the constant-read counting bound counts source symbols. In the field chapter it names the 16-bit field.

</details>

## Where can I check a result?

- [Recompute the hexadecimal examples](scripts/verify_doc_examples.py) with `python3 -B scripts/verify_doc_examples.py`.
- [Read the design constraints](docs/FUNDAMENTAL_ALGORITHMS.md) or [build the 29 Lean proofs](proofs/serval_v2_bounds/README.md).
- [Decode a wire header](code_math.md), [follow a vector multiply](simd_details.md) or [trace the cache decisions](docs/ALGORITHMIC_OPTIMIZATIONS.md).
- [Compare measurements](BENCHMARKS.md) with the [saved results](results/).
