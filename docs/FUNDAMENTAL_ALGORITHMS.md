# What can a repair promise?

Suppose you have room for **two more packets** before a deadline. Should you send two rolling repairs, two full-window repairs, or an extra copy of the most important packet?

First decide what the receiver must recover. Two arbitrary losses in a fixed window, two recent losses in a moving window and one HIGH loss among many LOW losses are three different promises.

[Work a repair by hand](../codec_details.md) · [Recovery guarantees](../math.md#what-can-i-rely-on) · [Implementation choices](ALGORITHMIC_OPTIMIZATIONS.md)

## 1. Can two different packets look the same to the encoder?

An XOR of the window will tell you exactly what one missing packet was. With two missing packets it only tells you their XOR. Change both by the same amount and the repair stays the same.

General keeps more information. It puts each packet into three buckets according to its sequence number. At a window of 128 the groups have sizes 7, 8 and 9. A pair that meets in one group must separate in at least one of the other two.

Now change **four** packets by the same amount. Here are the pairs that meet.

| Group | First pair | Second pair |
| --- | --- | --- |
| 7 | 0 and 28 in bucket 0 | 36 and 64 in bucket 1 |
| 8 | 0 and 64 in bucket 0 | 28 and 36 in bucket 4 |
| 9 | 0 and 36 in bucket 0 | 28 and 64 in bucket 1 |

Each occupied bucket gets the change twice. **Every bucket stays the same.** It doesn't matter which ones a repair reads or how cleverly it weights them.

Serval also maintains four sums weighted by the first, third, fifth and seventh powers of each packet's label. On any four positions the four sums form an invertible system. They can distinguish this change. A rolling repair sends one combination of the buckets and sums, so it still takes independent repairs to recover several packets.

<details>
<summary>What's special about odd powers?</summary>

Take four distinct byte labels `01 02 04 07`. Their XOR is zero. The XOR of their squares is also zero, since squaring distributes over addition in a binary field. Repeated squaring keeps giving zero. The XOR of the cubes is `22`.

More generally, factor the nonzero label $`y`$ out of each column of the four odd powers. That leaves $`1,y^2,(y^2)^2,(y^2)^3`$. Squaring preserves distinctness, so the remaining matrix is Vandermonde with distinct evaluation points.

The byte example and the four bucket positions above are separate calculations. [Example (c)](../scripts/verify_doc_examples.py) checks both. [Chapter 2](math/02-general-and-tiny.md#23-why-four-odd-powers) derives the determinant.

</details>

## 2. Can I keep sending cheap repairs until everything comes back?

Freeze the same 128-packet window. The encoder has 24 buckets and four sums. Adding all the buckets in any one group gives the same window XOR. Two of the 28 equations are redundant, leaving **at most 26 independent equations**. In this example the rank is exactly 26.

If 27 packets are missing, even sending the entire set of summaries cannot determine them all. Reading the original packets again buys access to information that the summaries don't have.

This is why General sends at most four rolling repairs at one endpoint. It uses fewer during startup, and none at all for windows below 64. Further repairs at that endpoint use **Cauchy rows**. You can ask for `SERVAL_TAIL` on the first call to use Cauchy rows immediately. The setting lasts until the encoder accepts another source.

### Is the limit just a consequence of choosing these particular sums?

The number 26 is. A more general bound applies even to nonlinear codes over finite alphabets.

Put $`K`$ source symbols into $`M`$ cells of the same size. Each of $`R`$ repairs reads a predetermined set of up to $`d`$ cells. Suppose every set of $`K+t`$ repairs must identify the source. Then

```math
R\binom{K-1}{d}\le (K+t-1)\binom{M}{d}.
```

Why? Pick any $`K-1`$ cells. If $`K+t`$ repairs read only those cells, the cells would encode the whole message. There are too few possible cell contents. Count how many ways each repair's read set fits into a choice of $`K-1`$ cells.

For example, store 1,024 symbols in 1,144 cells and read six per repair. If **any** 1,024 repairs must suffice, there can be at most 2,003 repairs in the family. This example illustrates the [counting theorem](math/04-proofs-and-bounds.md#41-what-can-a-repair-learn-from-d-cells). The actual 1,024-packet rolling encoder reads 22 summaries.

## 3. Do a rolling row and a Cauchy row make a good pair?

Often. But even perfect coverage doesn't guarantee independence.

Take two missing packets with sequence numbers 196,586 and 196,617. Both fit in a window of 64. Use epoch 1, seed bytes `00` through `1f`, and rolling row zero. Its two weights are `dd04` and `efc2`. Now calculate the determinant on those two columns.

| Rows chosen | Determinant in hex | Recover both? |
| --- | --- | --- |
| Rolling 0 and Cauchy 47,853 | `00000000` | No |
| Cauchy 47,853 and Cauchy 47,854 | `bd97f8f4` | Yes |

These are algebraic row numbers. [Chapter 2](math/02-general-and-tiny.md) shows how to find the dependent pair. The [example script](../scripts/verify_doc_examples.py) checks the numbers.

For a **fixed** window, any two distinct General Cauchy rows will do if all the other packets are known. The same holds for any number of losses and as many distinct Cauchy rows, subject to decoder capacity. The row number has 31 bits. The high bit separates the row labels from the source labels.

If the window moves, the columns change. In a sufficiently wide window even one rolling coefficient [can be zero](math/02-general-and-tiny.md#a-packet-with-zero-weight). Check which losses the arriving equations actually cover.

## 4. Can the decoder know all the bytes and still wait?

Yes. A two-byte Tiny packet `41 00` gets a marker and padding. A 64-byte packet may already have those exact contents. Both give `41 00 01` followed by 61 zeros.

With a variable maximum of 64, each missing packet therefore needs one more bit. Is the body full? Tiny codes those flags into the last byte of every repair. The body equations and flag equations can have different ranks.

<details>
<summary>See six solved bodies waiting for one bit</summary>

The [stream test](../tests/test_stream.cpp) uses a window of 64 and loses packets 128, 129, 138, 144, 149 and 154. It supplies six specific repair labels through the internal encoder. The endpoint is one past the newest source. Each entry is the **hex weight of one flag** in the last byte of a repair.

| Endpoint | Label | 128 | 129 | 138 | 144 | 149 | 154 |
| ---: | ---: | --- | --- | --- | --- | --- | --- |
| 139 | 18 | `44` | `4f` | `0b` | `00` | `00` | `00` |
| 145 | 64 | `12` | `59` | `62` | `29` | `00` | `00` |
| 150 | 75 | `5a` | `62` | `59` | `78` | `19` | `00` |
| 150 | 109 | `21` | `6d` | `f1` | `ff` | `42` | `00` |
| 155 | 70 | `a3` | `9e` | `85` | `d7` | `f6` | `99` |
| 155 | 126 | `7e` | `fd` | `03` | `b2` | `b4` | `86` |

XOR across any row. The answer is zero. **Flipping all six flags leaves every repair byte unchanged.** Expanding the six bytes into 48 binary equations gives rank five. The [body matrix](math/02-general-and-tiny.md#26-how-does-tiny-protect-a-moving-window) has rank six.

The test also fills the available storage with earlier deliveries. The decoder returns `SERVAL_DRAIN` on the last repair. After those deliveries are popped, retrying the repair succeeds. No new packet comes out yet.

Now supply original 154. It fixes one flag, which settles all the others. Five exact packets come out. Packet 154 has already arrived as an original.

</details>

The [three-loss staircase result](math/04-proofs-and-bounds.md#42-when-is-a-masked-cauchy-matrix-invertible) is about bodies with distinct row labels and distinct source labels. For fixed lengths or a maximum below 64, the flags are known in advance.

## 5. What if only the HIGH packets matter right now?

Suppose the receiver knows `H ⊕ L₁ ⊕ L₂`. A second equation giving `L₁ ⊕ L₂` would recover H immediately. It would leave the two LOW packets unresolved. An equation that contains no H can still be valuable.

[Priority](math/03-priority.md) uses nested sets of packets. A broad repair can help all tiers. A narrow repair can leave out traffic that would otherwise introduce more unknowns.

**Where you put the zeros matters.** In one byte-field construction, the broad rows have weights `1` and `z`. The narrow row uses `z²` on its selected positions. Through 128 positions, every square selection with a matching between losses and covering rows is invertible, even as the mask changes.

- Move the mask to the `z` row and labels 0, 1 and 84 can give a singular system.
- Keep the correct mask but append a broad `z³` row. Labels 0, 1, 2 and 78 can still give rank three. Serval's [special fourth row](math/03-priority.md#35-what-can-a-fourth-row-add) uses a 16-bit weight and gets rank four on that example.

The [128-position bound](math/04-proofs-and-bounds.md) concerns two broad rows and one masked row with a guarantee for every mask. Larger Priority windows work under different conditions. The decoder solves whatever the received rows determine. HIGH is a protection preference, never a promise about delivery order.

## What should I send?

| What you need | A useful starting point |
| --- | --- |
| Low routine repair cost on a wide moving window | General with normal repairs. Budget for the updates on every source. |
| A known number of losses at a fixed General endpoint | Start with `SERVAL_TAIL` and count distinct Cauchy rows received. |
| 0–64 byte messages and a window of at most 128 | Consider Tiny. Every repair costs 67 bytes, including for very short messages. |
| Some losses are much more expensive than others | Label the sources and use Priority. Check the actual scope, wire budget and deadline. |

For any mode, a packet outside every future repair window needs information already at the receiver or another delivery path. Size the window, decoder storage and repair schedule together.

[Try the API](USAGE.md) · [See the measurements](../BENCHMARKS.md) · [Read the proofs](math/04-proofs-and-bounds.md)
