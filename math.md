# When can Serval recover a packet?

You lost packets B and C. The next two repairs arrive. Are you done?

**Count independent equations about the missing packets.** Two different repairs can say exactly the same thing about B and C, even if they differ everywhere else.

This is a five-minute tour of the math. For a calculation you can do with a pencil, start with [four packets and two losses](codec_details.md#1-recover-two-packets-by-hand). For a particular mode, jump to [the guarantees](#what-can-i-rely-on).

## What makes a repair useful?

A repair is a weighted sum of recent packets. A weight applies to every position in the packet. The decoder knows which originals have arrived, so it removes their contributions. Suppose that leaves

```math
\begin{aligned}
B+C&=\mathtt{11},\\
2B+3C&=\mathtt{11}.
\end{aligned}
```

The right sides match. The weights don't. Double the first equation and add it to the second. In Serval's arithmetic addition is XOR, so $`2B+2B=0`$ and $`2C+3C=C`$. We get **`C = 22 ⊕ 11 = 33`**, then **`B = 11 ⊕ 33 = 22`**.

With $`e`$ missing packets the same question becomes a rank test. Keep only the missing columns of the coefficient matrix $`G`$. Assuming consistent equations, the receiver can determine every missing packet exactly when $`\mathrm{rank}\,G=e`$.

<details>
<summary>What does multiplying a packet by 3 mean?</summary>

For a byte, double by shifting left and reducing with `0x11d` if the high bit spills out. XOR the result with the original to multiply by three. For example, `3 · 9a = 29 ⊕ 9a = b3` in hex.

This arithmetic forms a finite field. Every nonzero weight has an inverse. Serval builds 16-bit and 32-bit fields on top of the byte field, so a byte weight works unchanged in all three. [Chapter 1](docs/math/01-fields-and-layout.md) derives the construction. [The SIMD guide](simd_details.md) shows how one buffer supports all three widths.

</details>

## How does General avoid reading the entire window?

At endpoint $`E`$ the newest source is $`E-1`$. The encoder can use up to $`W`$ recent packets. At `W = 1,024`, a direct repair may need all 1,024. A rolling repair reads **22 packet-sized summaries**.

The sender puts each packet into one XOR bucket in each of three groups. At this window size the groups have 63, 64 and 65 buckets. Packet $`s`$ goes into bucket $`s\bmod m`$ in a group of size $`m`$. The three indices together give every packet in the window a distinct address.

But different addresses can still cancel in pairs. The sender also keeps four weighted sums, called moments.

```math
M_j=\sum_{s\text{ in window}} y_s^{2j+1}D_s,\qquad j=0,1,2,3.
```

The labels $`y_s`$ stay with the packets and are nonzero and distinct within the window. The powers 1, 3, 5 and 7 make the four moments independent on any four positions. A repair combines **all four** into one row, along with six selected buckets per group in this example.

The saving has a cost. Each arrival updates the summaries, even when no repair goes out. Removing the oldest packet uses the same XOR operations as adding it. See [the actual slide](codec_details.md#what-happens-when-the-window-slides) and [the measurements](BENCHMARKS.md).

## Why switch to a different kind of repair?

Stop adding sources. Every rolling row now comes from a fixed set of summaries. At `W = 128` there are 24 buckets and four moments. Each group of buckets sums to the same total, so two of the 28 summaries are redundant. **No amount of mixing can give more than 26 independent rows.**

General allows at most four rolling rows per endpoint, fewer during startup. It then reads the originals directly and uses Cauchy weights in the 32-bit field. Windows below 64 use Cauchy rows from the start.

```math
C_{ij}=\frac{1}{x_i+y_j}.
```

The row labels have their high bit set and the packet labels have it clear. Distinct labels within each family give an invertible matrix on every square selection. On one fixed window, **any e distinct Cauchy repairs recover e losses** once the remaining sources are known.

Request `SERVAL_TAIL` immediately if you want that guarantee from the first row. A mixture of rolling and Cauchy rows can be dependent. [Chapter 2](docs/math/02-general-and-tiny.md) gives an explicit pair.

### What about a late packet?

The General decoder, M2-DEC, saves reduced equations. If it knows $`B+C`$ and C arrives, B is ready. It can use B to unlock other rows right away.

Even expiration can leave useful information. If A ages out while the decoder knows $`A+B`$ and $`A+C`$, it can keep $`B+C`$. This is [projection](codec_details.md#what-survives-when-a-packet-expires). It preserves what the equations say about the remaining packets.

## Why does Tiny need a separate argument?

Moving the window makes some coefficients zero. A repair sent before C existed cannot cover C. A later repair might miss A because A has left the window. Even a Cauchy matrix can become singular after you zero entries.

Tiny shifts the denominators into a degree-four extension of the byte field. This makes every **matchable** sliding pattern of up to three missing bodies invertible under the label conditions below. Matchable means each loss can be assigned a distinct repair that covers it.

A 67-byte repair carries a two-byte header, 64 coded body bytes and a byte combining full-length flags. Why the last byte? The short packet `41 00` and the full 64-byte string beginning `41 00 01` followed by zeros have the same coded input body. [The flag distinguishes them](codec_details.md#how-can-the-receiver-tell-where-a-packet-ends).

## Can Priority solve just the important part?

Yes. Suppose the receiver knows $`H+L_1+L_2`$ and $`L_1+L_2`$. Adding the two reveals H even though neither LOW packet is known.

More generally, suppose $`h`$ HIGH packets are missing. Let $`G_O`$ contain just the columns of the other missing packets. All $`h`$ HIGH packets are determined precisely when

```math
\mathrm{rank}\,G-\mathrm{rank}\,G_O=h.
```

Priority gives HIGH packets more chances by scheduling HIGH-only, HIGH-and-MED, and all-tier repairs. Actual coverage depends on which sources qualify and fit the support descriptor. The [Priority chapter](docs/math/03-priority.md) shows how to recover two HIGH packets from three equations with four unknowns.

## What can I rely on?

Read the table after cancelling known contributions. Assume consistent data, the right stream settings and enough decoder capacity to retain the equations.

| Situation | What follows |
| --- | --- |
| General rolling, `64 ≤ W ≤ 255` | One row covers each single loss with nonzero weight. Multiple losses require a rank check. |
| General rolling, `W ≥ 256` | Even a single coefficient can be zero. [Here is a wire example.](docs/math/02-general-and-tiny.md#a-packet-with-zero-weight) |
| General, distinct Cauchy rows at one endpoint | Any `e` rows suffice for `e` losses. |
| Mixed rolling and Cauchy rows, or moving supports | Count rank on the actual missing columns. |
| Tiny bodies, fixed window | The Cauchy guarantee holds for distinct row labels. |
| Tiny bodies, moving windows | For one to three losses, as many matchable rows suffice with distinct labels in each family. Larger systems need a rank check. |
| Tiny lengths | Known flags for fixed lengths or a maximum below 64. Otherwise solve the separate binary equations. |
| Priority, common full support | Distinct rows from one full-support Cauchy family have the fixed-window guarantee. |
| Priority, byte banks through `W = 128` | Within one three-row construction, every matchable square selection works with the specified two broad rows and one masked row. |
| Priority, a fourth or a promoted row | Check the [row and support conditions](docs/math/03-priority.md#35-what-can-a-fourth-row-add). Delivery order depends on arrivals. |
| Any mode | A packet can expire or exceed the decoder's limits before the required information arrives. |

[All five chapters](math_details.md) · [29 Lean theorems and their limits](docs/math/04-proofs-and-bounds.md) · [Wire and memory reference](code_math.md) · [Using Serval](docs/USAGE.md)

## Papers and supporting material

Read the [paper](docs/papers/02_streaming_uep_fec.pdf) on [TDCommons](https://www.tdcommons.org/dpubs_series/14146/) or [Zenodo](https://doi.org/10.5281/zenodo.25472227), plus the [December 2026 addendum](https://doi.org/10.5281/zenodo.25765389) ([TDCommons #14576](https://www.tdcommons.org/dpubs_series/14576)).
