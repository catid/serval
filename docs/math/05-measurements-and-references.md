# 5. What do the measurements tell us?

[Proofs and bounds](04-proofs-and-bounds.md) · [Chapter index](../../math_details.md) · [Benchmark tables](../../BENCHMARKS.md) · [Code and memory layouts](../../code_math.md)

A sender protects 1,024 recent packets. Each contains 1,408 bytes. To make a repair, how much data does the encoder need to read?

**1,441,792 bytes** for a direct full-window dot product. **30,976 bytes** of summaries for a rolling repair. That's a factor of about 47 in input size. Does the application get 47 times faster?

## 5.1 Where did the work go?

Count the bytes in [the encoder](../../src/internal/v2_stream/r4_stream.cpp) for fixed-size General packets. The 63, 64 and 65 buckets in [chapter 2](02-general-and-tiny.md) add up to 192. They live alongside four moments and a ring holding the originals.

| Quantity | Calculation | Bytes |
| --- | --- | ---: |
| Original packets | 1,024 × 1,408 | 1,441,792 |
| Buckets and moments | (192 + 4) × 1,408 | 275,968 |
| Scratch packet | 1 × 1,408 | 1,408 |
| Encoder state on the benchmark build | Rounded to 64-byte alignment | 512 |
| **Whole encoder workspace** | Sum of the four lines above | **1,719,680** |
| Input to one rolling repair | (3 × 6 + 4) × 1,408 | 30,976 |

The last line counts a subset of the stored data. It measures neither extra space nor traffic to main memory. Some of those bytes might already be in cache. The [SIMD guide](../../simd_details.md#will-those-bytes-be-in-cache) shows the loads and prefetches. Use `serval_plan` for the actual allocation on your build.

The encoder updates its summaries for **every** source. If you send one repair per $`c`$ originals, use the two mean call times to estimate the average cost per original.

```math
\begin{aligned}
t_{\rm source}&=\overline{t}_{\rm add}+\frac{\overline{t}_{\rm emit}}{c},\\
G_{\rm source}&=\frac{S}{t_{\rm source}}.
\end{aligned}
```

For this example, $`S=1{,}408`$ bytes and $`c=4`$. The [native results](../../results/serval_v2_benchmarks.csv) give 178.16 ns per source on one warm AVX-512+GFNI stream. Dividing gives **7.90 GB/s**. To estimate the rate of coded payload generated, divide again by four.

The median repair latency is **240 ns**. It's useful for a different question. If a repair is due now, how long might the call take? You can't substitute the median for the mean in the formula.

<details>
<summary>What changes if I interleave 32 streams?</summary>

The 32 encoder workspaces alone occupy about 52.48 MiB. With the same worker, window, packet size and cadence, `combined_ns` rises to 412.02 and median repair latency to 330 ns. The implied source rate falls to 3.42 GB/s.

Both rows are in the same CSV. Select `suite=r4`, `isa=avx512_gfni`, `W=1024`, `S=1408`, `cadence=4` and `threads=1`. Compare `L1_L2_warm` with `Cold_SFU_32x`. These names specify how the benchmark rotates streams. They don't report hardware cache misses.

</details>

## 5.2 How much extra traffic do I need?

Suppose you pay for each original once and each repair once. Ignore transport headers. If $`N`$ fixed originals carry $`S`$ bytes each and $`R`$ repairs carry $`F`$ bytes **including** their headers, the extra fraction is

```math
\eta=\frac{RF}{NS}.
```

Four 1,408-byte originals plus one 1,416-byte General repair cost 7,048 bytes. The repair adds **25.14%**. A strict 25% byte allowance would leave you eight bytes short. One 67-byte Tiny repair per four 17-byte originals adds **98.53%**.

With variable lengths, add the actual byte counts. Priority includes three framing bytes in each covered source before field alignment and a 20-byte repair header. Two repairs covering the same number of packets can have different sizes. See the [wire reference](../../code_math.md#priority).

For each successful call to `serval_encoder_emit_repair`, `frame.bytes` includes the repair header. The [video simulation](../../simulations/uep_eval/README.md) also charges for feedback, resends and application framing.

## 5.3 What did the decoder actually recover?

Take the [symmetric-loss run](../../results/serval_symmetric_loss.csv) with eight workers, 128-packet windows and 10% nominal loss on both paths. The decoder saw 12,358 repairs. It reported 6,225 dependent rows and recovered all 6,133 dropped sources.

A dependent row adds no independent equation. It can be perfectly normal. For example, the last repair of a burst might arrive after all the missing originals have already been rebuilt.

**One dependent row arrived while a loss in its window was still outstanding.** The harness counted a rank collision. A later repair could still supply the missing information. This is why the benchmark records both collisions and unrecovered packets.

| If you want to know… | Use… |
| --- | --- |
| Whether any set of rows will work | The [guarantees and assumptions](../../math.md#what-can-i-rely-on) and [proofs](04-proofs-and-bounds.md) |
| How many missing bytes the decoder produces per second | [Rebuilt throughput](../../BENCHMARKS.md#what-does-the-decoder-time) with the observed loss fraction |
| Whether important video arrives by its deadline | [Playable pictures and freeze time](../../BENCHMARKS.md#can-the-viewer-keep-watching) at the appropriate RTT |
| What a machine can sustain with many streams | [Warm and cold runs](../../BENCHMARKS.md#how-many-streams-can-share-a-worker) with comparable workers, traffic and memory |

## 5.4 Where do the ideas come from?

### Fields and coefficients

- **The Stacks Project Authors**, *The Stacks Project*, [Tag 09I7](https://stacks.math.columbia.edu/tag/09I7) (*Artin–Schreier extensions*), Columbia University, accessed Dec. 27, 2026.
  Serval builds its [16-bit and 32-bit fields](01-fields-and-layout.md) from the byte field with two successive quadratic extensions.

- **D. G. Cantor**, “On Arithmetical Algorithms over Finite Fields,” *Journal of Combinatorial Theory, Series A*, vol. 50, no. 2, pp. 285–300, Mar. 1989. DOI: [10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4).
  Cantor’s work explains how to organize arithmetic in towers of binary fields like Serval’s.

- **J.-P. Aumasson and D. J. Bernstein**, “SipHash: A Fast Short-Input PRF,” in *Progress in Cryptology – INDOCRYPT 2012*, Lecture Notes in Computer Science, vol. 7668, pp. 489–508, Springer, 2012. DOI: [10.1007/978-3-642-34931-7_28](https://doi.org/10.1007/978-3-642-34931-7_28).
  Serval’s encoder and decoder use SipHash-2-4 to [derive the same rolling weights](../../src/internal/v2_common/v2_primitives.cpp) from a shared seed, epoch and repair ordinal.

### Recovery and fixed windows

- **I. S. Reed and G. Solomon**, “Polynomial Codes Over Certain Finite Fields,” *Journal of the Society for Industrial and Applied Mathematics*, vol. 8, no. 2, pp. 300–304, June 1960. DOI: [10.1137/0108018](https://doi.org/10.1137/0108018).
  Serval’s [three-row Priority banks](03-priority.md#33-why-do-the-byte-rows-change-at-128) evaluate successive powers at distinct field elements.

- **S. Schechter**, “On the Inversion of Certain Matrices,” *Mathematical Tables and Other Aids to Computation*, vol. 13, no. 66, pp. 73–77, Apr. 1959. DOI: [10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2).
  Serval’s [Cauchy batch solver](02-general-and-tiny.md#when-does-the-decoder-use-a-closed-form-inverse) uses Schechter’s product formula to recover missing packets.

- **J. Blömer, M. Kalfane, R. M. Karp, M. Karpinski, M. Luby, and D. Zuckerman**, “An XOR-Based Erasure-Resilient Coding Scheme,” International Computer Science Institute (ICSI) Technical Report [TR-95-048](https://www.cs.utexas.edu/~diz/pubs/erasure.pdf), Berkeley, CA, pp. 1–19, Aug. 1995.
  Serval’s [fixed-window repairs](02-general-and-tiny.md#24-when-do-e-repairs-guarantee-recovery-of-e-losses) likewise use Cauchy matrices over binary fields, where addition is XOR.

### Streaming and deadlines

- **V. Roca and B. Teibi**, “Sliding Window Random Linear Code (RLC) Forward Erasure Correction (FEC) Schemes for FECFRAME,” IETF [RFC 8681](https://www.rfc-editor.org/rfc/rfc8681.html), pp. 1–37, Jan. 2020. DOI: [10.17487/RFC8681](https://doi.org/10.17487/RFC8681).
  Serval also protects a sliding window of source packets and defines its own [packet formats](../../code_math.md).

- **C. A. Taylor**, *Causal Sliding-Window, Rolling-Moment, Variable-Length Multi-Tier Unequal Error Protection, and Shifted-Cauchy Tiny-Packet Streaming Erasure Codes*, technical paper, Technical Disclosure Commons [14146](https://www.tdcommons.org/dpubs_series/14146/), Dec. 22, 2026 ([PDF](../papers/02_streaming_uep_fec.pdf), pp. 1–37).
  The paper explains how Serval’s [Priority decoder](03-priority.md) can recover important packets while lower-priority packets remain missing.

- **Christopher A. Taylor**, [Siamese](https://github.com/catid/siamese), [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar), [Leopard](https://github.com/catid/leopard), [Wirehair](https://github.com/catid/wirehair), and [Cheetah](https://github.com/catid/cheetah), open-source erasure coding projects, GitHub, accessed Dec. 27, 2026.
  Serval builds on Siamese, and its [comparison harness](../../bench/competitors/README.md) benchmarks both Siamese and CauchyCaterpillar.

[Back to the chapter index](../../math_details.md) · [Try the codec](../../README.md#quick-start) · [Reproduce the benchmarks](../../BENCHMARKS.md#how-do-i-repeat-a-measurement)
