# 3. Can we recover the important packets first?

[General and Tiny](02-general-and-tiny.md) · [Chapter index](../../math_details.md) · [Priority wire format](../../code_math.md#priority) · [Next chapter](04-proofs-and-bounds.md)

Suppose four packets are missing. Two are HIGH and two are LOW. Three repairs cannot determine all four. Can they determine **both** HIGH packets?

Yes. The important question is how many independent equations remain when we cancel the LOW terms.

## 3.1 Try it by hand

Call the unknown bytes $`H_2,H_3,L_0,L_1`$. We have already cancelled the known packets. All numbers below are hexadecimal. Multiplication uses [the byte field](01-fields-and-layout.md).

```text
76·H₂ ⊕ 78·H₃             = 12
   H₂         ⊕ L₀ ⊕ L₁  = a2
   H₂ ⊕    H₃ ⊕ L₀ ⊕ L₁  = 40
```

XOR the last two rows. Both LOW terms and the first HIGH term cancel, leaving `H₃ = a2 ⊕ 40 = e2`. Put that into the first row to get `H₂ = (12 ⊕ 78·e2) / 76 = 9c`.

The second row now says `L₀ ⊕ L₁ = 3e`. The pair `41, 7f` fits. So does `00, 3e`. **We can deliver both HIGH packets while neither LOW packet is unique.**

This is the algebra in [the worked diagram](../diagrams/priority_uep_schur.svg) and test 5 of the [example checker](../../scripts/verify_doc_examples.py). The two overlapping XOR rows illustrate elimination. The encoder can assign different row labels to overlapping windows. For an actual sequence of requests, see [the four-loss wire example](#35-what-can-a-fourth-row-add).

### What is the exact rank test?

Partition the unknowns into $`H`$ and the others $`O`$, including MED and LOW. Write the coefficient matrix as $`G=[G_H\;G_O]`$. Each possible vector of HIGH values gives a right side modulo the column space of $`G_O`$. Its image in that quotient has dimension

```math
\mathrm{rank}\,G-\mathrm{rank}\,G_O.
```

For consistent equations and this known partition, every HIGH value is unique exactly when this difference equals $`\lvert H\rvert`$. In the example the ranks are three and one. Their difference is two.

### Where is the Schur complement in that calculation?

Choose independent pivots for the other variables, eliminate those columns and keep the equations with only HIGH terms remaining. Equivalently choose rows of $`N`$ forming a basis of the left nullspace of $`G_O`$. Multiplying the system by $`N`$ gives

```math
NG_H H=NB,\qquad NG_O=0.
```

This system has the rank difference above. With an invertible pivot block, ordinary block elimination gives the same remaining constraints by taking its Schur complement.

The [Priority decoder](../../src/internal/v2_stream/uep_stream.cpp) learns which missing positions are HIGH from explicitly HIGH-only support. It can mark variables, change pivots and keep HIGH-only rows separate from mixed rows. A mixed row prefers a pivot outside the marked set. When those terms disappear, a HIGH-only equation can emerge. The decoder looks for solved HIGH-only rows first. It cannot infer every missing source's tier just from a gap in the sequence numbers.

## 3.2 Which packets does a row cover?

A **scope** specifies eligible tiers. A **support** is the set of positions that actually participate. Give a packet outside the support weight zero. This distinction matters whenever the sender applies filters or cannot describe the whole set in one header.

| Request | Eligible tiers |
| --- | --- |
| `SERVAL_HIGH_ONLY` | HIGH |
| `SERVAL_HIGH_MED` | HIGH and MED |
| `SERVAL_ALL` | All three |
| `SERVAL_NORMAL` | Rotates through the three choices above on successful normal emissions |
| `SERVAL_TAIL` | All three, with the tail rule for the selected profile |

An optional `span` restricts the most recent positions, and `max_source_bytes` filters by payload length. Zero leaves the corresponding limit unset. A normal request can widen an empty selection. An explicit tier request can return `SERVAL_EMPTY`.

For a span of at most 64 positions an arbitrary subset fits in one bitmap. For a longer span the header can represent the whole span, up to four runs, or a bitmap covering at most 48 consecutive positions. A normal request can widen a fragmented selection to the whole span if all lengths qualify. Otherwise a subset may be necessary. Read the [support descriptor](../../code_math.md#priority) to find out what was sent.

### Does one long LOW packet make every repair long?

A source of length $`n_s`$ contributes `LE16(n_s + 1)`, the tier byte and its payload. For support $`S_r`$ and field unit size $`d\in\{1,2,4\}`$, the wire size is

```math
20+d\left\lceil\frac{3+\max_{s\in S_r} n_s}{d}\right\rceil.
```

Only included packets count. With a longest included payload of 100 bytes, a byte repair is 123 bytes and a four-plane repair is 124 bytes. In either case the decoder treats shorter contributions as zero-extended. The 20-byte header includes a CRC-16 over selected header fields and stream context. The body is outside the CRC.

## 3.3 Why do the byte rows change at 128?

`SERVAL_MODE_PRIORITY` chooses `PRIORITY_8` through `W = 176` and `PRIORITY_16` above it. Explicit profile choices allow the following ranges.

| Profile | Window | Ordinary rows |
| --- | ---: | --- |
| `SERVAL_MODE_PRIORITY_8` | 16–128 | 64 full-support byte rows and four three-row banks with some shared labels |
| `SERVAL_MODE_PRIORITY_8` | 129–224 | 15 normalized byte Cauchy rows |
| `SERVAL_MODE_PRIORITY_16` | 16–256 | 16-bit Cauchy rows |

The choice at 176 is a policy in [the configuration resolver](../../src/serval_c.cpp). The number 128 has a mathematical reason.

For the smaller byte windows, let $`y=s\bmod128`$. Every label belongs to the additive subgroup $`H=\{0,\ldots,127\}`$ of the byte field $`F`$. Choose $`\tau\notin H`$ and put $`z=(\tau+y)^{-1}`$. All the labels and poles in the next table are decimal.

| Bank | Pole | Broad row labels | Narrow row label | Three weights in that order |
| --- | ---: | --- | ---: | --- |
| 0 | 192 | 0, 1 | 64 | $`1,z,z^2`$ |
| 1 | 255 | 65, 66 | 67 | $`z,z^2,z^3`$ |
| 2 | 128 | 68, 69 | 70 | $`z,z^2,z^3`$ |
| 3 | 129 | 71, 72 | 73 | $`z,z^2,z^3`$ |

The two broad rows see a common set. The narrow row sees a subset. For example, the broad set could be HIGH and MED, with HIGH alone as the narrow set. On any columns in the broad set, multiplying each column by its nonzero $`z`$ changes the first bank's template to the shifted banks' template for the chosen pole. Such scaling preserves rank.

### Which minor is difficult?

Select two columns A and B that the narrow row sees, and one C that it misses. Write their parameters as $`a,b,c`$. The determinant factors as

```math
\begin{aligned}
G&=\begin{pmatrix}
1&1&1\\
a&b&c\\
a^2&b^2&0
\end{pmatrix},\\
\det G&=(a+c)b^2+(b+c)a^2\\
&=(a+b)abc\,(a^{-1}+b^{-1}+c^{-1}).
\end{aligned}
```

The first factors are nonzero because the parameters are distinct and nonzero. Each inverse has its high bit set. XORing three of them leaves it set. This proves the last factor is nonzero.

If all three columns are visible to the narrow row, use the Vandermonde determinant. With just one visible column, expand along that row. With none visible there is no matching. Smaller minors follow from distinct nonzero parameters and the injectivity of squaring.

Thus **every square minor of this three-row construction is invertible exactly when its columns can be matched to distinct covering rows**. The [Lean upper bound](04-proofs-and-bounds.md) shows that no fixed byte matrix with two broad rows and one dynamically masked row can have this property for all masks on 129 positions.

<details>
<summary>Can I move the mask to a different row?</summary>

Keep bank 0's three weights and omit the third column in just one row. Masking $`z`$ gives a singular matrix on labels `0, 1, 84`. Masking $`1`$ gives one on `0, 2, 111`. Both patterns still admit a matching. [Test 4](../../scripts/verify_doc_examples.py) checks the two determinants.

The theorem covers the specified nested supports, columns and row roles. It does not turn three arbitrary repairs from different windows or three different scopes into a guaranteed solve.

</details>

## 3.4 How does the sender choose a label?

For a common full support through `W = 128`, row 0 is XOR. For labels $`1\le r\le63`$ use the reciprocal of `(191 + r) XOR y`. These are distinct poles outside $`H`$. Including a constant row corresponds to a Cauchy pole at infinity.

Why is that family invertible on any matching square selection with common support? A combination of $`e`$ rows, after clearing the finite poles, has numerator degree at most $`e-1`$. If it vanished on $`e`$ distinct source labels, it would be identically zero. Evaluating at the poles forces each reciprocal coefficient to vanish. Any constant term must vanish too.

Rows 0 and 1 also belong to bank 0. For a narrow request the scheduler can start with row 64, keep rows 0 and 1 available for broader requests and try a shifted bank if earlier windows overlap. It tracks used labels, spans and effective scopes. A third distinct scope, incompatible earlier choices or exhausted labels can lead to promotion.

For `129 ≤ W ≤ 224` in the byte profile, let `y = s mod 240`. For row $`i`$ from 0 through 14, use

```text
weight = (240 XOR y) / ((240 + i) XOR y)
```

This is a Cauchy matrix scaled by a nonzero factor per column. Row zero is again all ones. The fixed-support guarantee survives that scaling. The three-row masking guarantee above applies only to the small-window banks.

## 3.5 What can a fourth row add?

Try this on a fresh `SERVAL_MODE_PRIORITY` stream with epoch zero, `W = 128`, variable lengths and a one-byte maximum. Send packets 0 through 78. Give packet `s` the single byte `s`. Mark 0, 1 and 2 HIGH and the rest LOW. Lose 0, 1, 2 and 78.

Hold the endpoint at 79. Each repair below is 24 bytes. The first byte tells us the family and support format. The row identifier is the number in bytes 16–17.

| Request | First byte | Row identifier | Body in hex |
| --- | --- | ---: | --- |
| `SERVAL_HIGH_ONLY` | `b6` | 64 | `e1 00 00 7d` |
| `SERVAL_ALL` | `b8` | 0 | `02 00 00 4f` |
| `SERVAL_ALL` | `b8` | 1 | `76 00 b7 ab` |
| `SERVAL_ALL` | `ac` | 0 (bank) | `dc 02 0c af` |
| `SERVAL_ALL` | `a8` | 0 (Cauchy) | `19 e1 a2 7e` |

**The fourth repair recovers all four losses.** Why did the first byte change to `ac`? In bank 0 a fourth broad row with byte weights $`z^3`$ would have rank only three together with the first three rows on these columns. Serval uses $`z^2+u z^3`$ instead, where $`u`$ is the 16-bit extension element from [chapter 1](01-fields-and-layout.md). In a shifted bank the coefficient becomes $`z^3+u z^4`$.

The scheduler considers this special row when the three bank labels have been used at the same endpoint and span, with one narrower and two broader rows, and the next request matches the broader set. It checks for conflicting spans, length filters, prior promotion and prior use of this bank's fourth row. The coefficient lies in the 16-bit subfield, but **the wire has four planes**. The bank identifier leaves the ordinary promoted Cauchy counter untouched.

<details>
<summary>Why does adding the extension term help?</summary>

Consider four distinct columns in the common broad support with at least one in the narrow set. Call the masked third row $`m`$. The three rows $`1,z,m`$ are independent by the three-column result. With last row $`z^2+u z^3`$, linearity of the determinant gives $`A+uB`$, where $`A`$ and $`B`$ use the broad last rows $`z^2`$ and $`z^3`$ respectively.

If both determinants vanished, the span of $`1,z,m`$ would contain all four rows $`1,z,z^2,z^3`$. Those four form an invertible Vandermonde matrix, which cannot fit in a three-dimensional space. Thus at least one of $`A,B`$ is nonzero. They are byte values, and $`1,u`$ are independent over the byte field. The determinant cannot vanish.

Dividing each column of a shifted bank by its nonzero $`z`$ gives the same argument. This calculation assumes the stated roles and actual masks. It is separate from the promoted-row theorem below.

</details>

## 3.6 What does promotion preserve?

A byte equation remains valid when its coefficients are embedded in the 32-bit field and its logical bytes regrouped into the matching planes. The decoder can use it alongside a promoted row. A successful `SERVAL_TAIL` request promotes the byte profile immediately. Subsequent normal requests at that endpoint use all tiers. Adding a source releases the tail setting.

The 16-bit profile uses its own 16-bit Cauchy rows throughout. Each endpoint allows up to 32,768 such labels. The byte profile allows up to 65,536 ordinary promoted Cauchy labels per endpoint. These budgets count distinct labels. They do not count independent constraints on an arbitrary loss set.

<details>
<summary>How are the two Cauchy coordinates derived from the epoch?</summary>

For either family let `n` be the field width in bits, `r` the wire row identifier and `s` the source sequence. The [coordinate functions](../../src/internal/v2_stream/uep_stream.cpp) use unsigned integer operations. Reduce the epoch product to 64 bits before the XOR.

```text
mix  = (epoch * 0x9e3779b97f4a7c15 mod 2^64) XOR constant
bias = (mix XOR (mix >> n)) mod 2^(n−2)
pair = (multiplier * floor(r / 2) + bias) mod 2^(n−2)
x    = 2^(n−1) + 2 * pair + (r mod 2)
y    = s mod 2^(n−1)
```

| Width | Constant | Multiplier | `x` at epoch 0, row 0 |
| ---: | --- | --- | --- |
| 16 | `0x2545f4914f6cdd1d` | `0x2f2d` | `0xa4e2` |
| 32 | `0x14057b7ef767814f` | `0x2c957f2d` | `0xc6c5f462` |

The coefficient is the field inverse of `x XOR y` on the support and zero elsewhere. The odd multipliers permute pair indices. The low bit distinguishes the two members of each pair. The top bit separates row labels from source labels. As in [chapter 2](02-general-and-tiny.md), distinct Cauchy rows on common support give the fixed-window guarantee.

</details>

### Does a promoted row always increase rank?

One [proved sufficient condition](04-proofs-and-bounds.md) starts with a matrix over the byte field and a nonzero right-nullvector supported on at most four positions, all covered by the new row. On those positions the new denominators must have the form $`\tau+y_j`$ with distinct byte coordinates $`y_j`$ and a common $`\tau`$ of degree at least four over the byte field.

For example, source labels sharing their upper 24 bits let us absorb that common part into the pole. The high bit of the shifted pole is still set, so it lies outside the 16-bit subfield and has degree four. For positions crossing a byte boundary, check the hypothesis separately.

Multiply the new row by the nullvector and clear its denominators. The numerator is a polynomial of degree at most three. It is nonzero, as evaluation at a pole corresponding to a nonzero entry shows. It cannot vanish at $`\tau`$. The new row therefore increases rank by exactly one under these conditions.

This argument does not promise that every scoped row helps, or that all HIGH packets arrive before a playout deadline. Those questions depend on the received supports and timing. See the [video experiment](../../simulations/uep_eval/README.md).

[Try the Priority API](../USAGE.md) · [Trace a header](../../code_math.md#read-an-actual-header) · [Next, proofs and bounds](04-proofs-and-bounds.md)
