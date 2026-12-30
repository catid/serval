# 2. Which repairs are independent?

[Fields and layout](01-fields-and-layout.md) · [Chapter index](../../math_details.md) · [Wire reference](../../code_math.md) · [Next chapter](03-priority.md)

Lose one packet in a General window of 255. A rolling repair covering it is enough if all the other packets are known. Increase the window to 256 and that statement can fail. **What changes at 256?**

We'll derive the coefficients, calculate an example on each side of the boundary and then look at two different guarantees. General can make a fixed window recoverable with Cauchy rows. Tiny can protect certain losses even when the window moves.

## 2.1 What does a rolling row measure?

Let $`I_E`$ be the [window ending just before sequence E](01-fields-and-layout.md). Write $`F`$, $`K`$ and $`L`$ for Serval's 8-, 16- and 32-bit fields. Addition in all three is XOR. Remainders, byte offsets and index arithmetic are ordinary integers.

For `W < 64` General goes straight to [Cauchy coding](#24-when-do-e-repairs-guarantee-recovery-of-e-losses). Otherwise the [R4 encoder](../../src/internal/v2_stream/r4_stream.cpp) stores three groups of XOR buckets and four moments. Group $`b`$ has $`m_b`$ buckets. Packet $`s`$ goes into bucket $`s\bmod m_b`$.

```math
\begin{aligned}
B_{b,t}&=\sum_{\substack{s\in I_E\\s\bmod m_b=t}} D_s,\\
M_j&=\sum_{s\in I_E} y_s^{2j+1}D_s,\quad 0\le j\lt4.
\end{aligned}
```

The label $`y_s`$ is the field element with integer representation `1 + (s mod 255)` through `W = 255` and `1 + (s mod 65535)` above it. These labels are nonzero and distinct within any one window. They stay attached to the packet when the window slides.

| Window | Group sizes | Address period | Picks per group | Strides | Step |
| --- | --- | ---: | ---: | --- | ---: |
| 64–128 | 7, 8, 9 | 504 | 2 | 2, 3, 5 | 5 |
| 129–255 | 15, 16, 17 | 4,080 | 2 | 2, 3, 5 | 7 |
| 256–2,048 | 63, 64, 65 | 262,080 | 6 | 11, 13, 17 | 17 |
| 2,049–16,384 | 127, 128, 129 | 2,097,024 | 8 | 11, 13, 17 | 17 |

Each triple consists of pairwise coprime numbers. By the Chinese remainder theorem (CRT) a packet's three-bucket address repeats after the product in the third column. Distinct addresses help, but combinations of packets can still cancel.

### How do we reproduce a row?

Number the picks in each group from zero. For rolling ordinal $`r`$, pick $`i`$ in group $`b`$ selects the bucket

```math
t_{b,i}=\big((r\cdot\mathrm{step}+i)\cdot\mathrm{stride}_b\big)\bmod m_b.
```

For row zero at `W = 64`, take buckets `0, 2` in the first group, `0, 3` in the second and `0, 5` in the third. With seed bytes `00` through `1f` and epoch 1, the respective weights are `17 7d`, `df 5f` and `9b 43`. The moment weights are `c6e8 c03f 897e ed9d`.

Let $`w_{r,b}(t)`$ be the assigned byte weight, or zero for an unselected bucket. Let $`a_{r,j}`$ be the 16-bit moment weights. Distributing the weights over the summaries gives the coefficient used by the decoder.

```math
\begin{aligned}
R_r&=\sum_{b,t}w_{r,b}(t)B_{b,t}+\sum_{j=0}^3 a_{r,j}M_j,\\
c_{r,s}&=\sum_{b=0}^2 w_{r,b}(s\bmod m_b)
           +\sum_{j=0}^3 a_{r,j}y_s^{2j+1},\\
R_r&=\sum_{s\in I_E} c_{r,s}D_s.
\end{aligned}
```

For example, packet 0 has $`y_0=1`$ and contributes to all three selected zero buckets. Its coefficient is `17 ⊕ df ⊕ 9b ⊕ c6e8 ⊕ c03f ⊕ 897e ⊕ ed9d = 6267`. The [worked slide](../../codec_details.md#how-does-a-repair-use-the-summaries) compares both ways of computing a complete repair.

<details>
<summary>Exactly how do the seed, epoch and row number produce those weights?</summary>

[`derive_v3_raw8_and_wm16`](../../src/internal/v2_common/v2_primitives.cpp) computes SipHash-2-4 on 17 bytes. Concatenate the little-endian 64-bit epoch, the little-endian 64-bit rolling ordinal and a one-byte tag. Denote the 64-bit result by `h(tag)`. Even tags use the first 16 seed bytes and odd tags use the last 16.

1. Take the little-endian bytes of `h(0x10)`, then `h(0x11)` and `h(0x12)` as needed. Keep 6, 18 or 24 bytes in group order, then pick order. Set bit `r mod 8` in each byte. If all three selected weights for a packet meet, their XOR still has this bit set. Two weights can cancel. This argument concerns only the bucket contribution.
2. Compute `H = h(0x20) XOR rotl64(h(0x21), 1)` and number its bytes `H[0]` through `H[7]`, low byte first.
3. Through `W = 255` take `H[0..3]` as the four low bytes and use the construction below for the high bytes. For `W ≥ 256` split `H` into four little-endian 16-bit words. If word `j` has a zero high byte, set bit `8 + j` in that word.

The [bucket selection code](../../src/internal/v2_common/v2_primitives.hpp) and [row preparation](../../src/internal/v2_common/v2_primitives.cpp) use the same rule for every payload position. Sorting the address list on larger windows keeps the assigned weights paired with their buckets.

</details>

## 2.2 Why can one loss be easier at 255 than at 256?

Through `W = 255` the label $`y`$ fits in $`F`$. The encoder chooses a nonzero byte $`b`$, a byte $`g`$ and a noncube $`d`$. With $`\rho=\mathtt{02}`$, the generator of $`F^\times`$, the exact choices are

```math
\begin{aligned}
b&=\rho^{H[4]\bmod255},\\
g&=H[5],\\
d&=\rho^{3(H[6]\bmod85)+1+(H[7]\bmod2)}.
\end{aligned}
```

The exponent of $`d`$ is never a multiple of three. Take the high bytes of the four moment weights to be $`b(g^3+d),bg^2,bg,b`$. Bucket weights have zero high byte. Since $`y`$ lies in the byte field, the high byte of the **entire** coefficient is

```math
\begin{gathered}
b\big((g^3+d)y+g^2 y^3+g y^5+y^7\big)\\
=by\big((y^2+g)^3+d\big).
\end{gathered}
```

Both $`b`$ and $`y`$ are nonzero. The last factor cannot vanish because a cube cannot equal $`d`$. This proves single-loss coverage for **every** rolling row in the two smaller ranges.

### A packet with zero weight

At `W = 256` the moment labels can extend outside $`F`$. Setting a nonzero high byte in each weight no longer proves the sum is nonzero.

Use a zero seed, epoch 32, and fixed four-byte packets. Fill the window with zeros except for packet 75, which contains `01 00 00 00`. Emit two normal repairs at endpoint 256.

| Rolling ordinal | Body on the wire | Coefficient of packet 75 |
| --- | --- | --- |
| 0 | `00 00 00 00` | `0000` |
| 1 | `3f 00 f7 00` | `f73f` |

Packet 75 goes to buckets 12, 11 and 10. Row zero selects none of them. The four moment terms at label `004c` are `2483 ⊕ eefb ⊕ b41f ⊕ 7e67 = 0000`. Losing just this packet leaves the first repair useless. The second can recover it.

## 2.3 Why four odd powers?

At `W = 128`, packets 0, 28, 36 and 64 occur in pairs in every occupied bucket. Change all four by the same amount and all the buckets stay unchanged. Their moment columns, however, have the form

```math
y_s\begin{pmatrix}1\\y_s^2\\(y_s^2)^2\\(y_s^2)^3\end{pmatrix}.
```

Squaring is injective in a field of characteristic two. For any $`e\le4`$ distinct labels in the window, the first $`e`$ moment rows form a scaled Vandermonde matrix with determinant

```math
\left(\prod_j y_j\right)\prod_{i\lt j}(y_i^2+y_j^2)\ne0.
```

This is a statement about **the stored moments**. The receiver gets a single combination per repair. It cannot ask for each moment separately.

<details>
<summary>How many independent repairs can one set of summaries support?</summary>

Write the summary matrix as $`B`$ and the matrix mixing summaries as $`A`$. On a fixed window the transmitted matrix is $`AB`$. Its rank is at most the rank of $`B`$.

Every group of buckets sums to the same total packet XOR. This gives two independent relations between the three group totals. Even with four extra moment rows, the rank is at most $`m_0+m_1+m_2-2+4`$, also bounded by the number of packets. The four respective ceilings are 26, 50, 194 and 386. [Example (c)](../../scripts/verify_doc_examples.py) computes rank 26 for the complete 128-packet summary matrix.

For group sizes $`2k-1,2k,2k+1`$, the four indices $`0,k(2k-1),k(2k+1),4k^2`$ give the same pairing pattern as above. This example fits a particular window only when its span fits. At $`k=8`$ it needs 257 consecutive positions, beyond the configured range for those groups.

</details>

## 2.4 When do e repairs guarantee recovery of e losses?

Hold the window fixed and send **distinct General Cauchy rows**. Row $`k`$ and packet $`s`$ use these labels in $`L`$, written as packed integers.

```math
\begin{aligned}
x_k&=2^{31}+k,\\
q_s&=s\bmod 2^{31},\\
C_{ks}&=\frac{1}{x_k+q_s}.
\end{aligned}
```

The plus sign in the denominator is field addition. The labels have opposite high bits, so every denominator is nonzero. The row labels are distinct, as are the source labels within the window. For any square selection of rows and columns the Cauchy determinant in characteristic two is

```math
\det C=
\frac{\prod_{i\lt j}(x_i+x_j)\prod_{i\lt j}(q_i+q_j)}
     {\prod_{i,j}(x_i+q_j)}\ne0.
```

After cancelling the known sources, any $`e`$ such rows recover $`e`$ missing packets. The receiver must still have room for them and interpret the same endpoint.

[The encoder](../../src/serval_c.cpp) scans the active sources for a Cauchy repair. Below `W = 64` it always does this. Otherwise, normal requests use at most `min(4, E, W)` rolling rows at each endpoint while rolling ordinals remain. Then the encoder sends Cauchy rows. **Request `SERVAL_TAIL` to start with a Cauchy row.** Subsequent requests stay on that path until a new source arrives.

### Why can't I count a rolling row toward the same guarantee?

Take a rolling row with two nonzero weights $`a,b`$ and a Cauchy row with label $`x`$. On missing columns $`q_0,q_1`$ their determinant vanishes precisely when

```math
\begin{gathered}
\frac{a}{x+q_1}+\frac{b}{x+q_0}=0\\
\Longleftrightarrow\quad
(a+b)x=aq_0+bq_1.
\end{gathered}
```

Use `W = 64`, epoch 1, seed bytes `00` through `1f` and rolling ordinal zero. Sequences 196,586 and 196,617 fit together. The weights are `dd04` and `efc2`. The equation gives `x = 8000baed`, a valid Cauchy label for ordinal 47,853.

[Example (d)](../../scripts/verify_doc_examples.py) checks that this pair of coefficient rows has determinant zero. The Cauchy rows at ordinals 47,853 and 47,854 on the same columns have determinant `bd97f8f4`. This is an algebraic choice of row identifiers, independent of which requests an application makes.

## 2.5 What does M2-DEC keep?

The [General decoder](../../src/internal/v2_stream/m2_dec.cpp) keeps reduced equations over $`L`$. For each new row it removes known packets, reduces against previous pivots and, if independent, normalizes a new pivot. Clearing that pivot from the other rows can leave a single variable in several equations at once.

An arriving original can do the same job as a new equation. A row that reduces to zero coefficients and a zero payload is dependent. A nonzero residual with no unknown left is a contradiction.

### What if a variable gets too old?

For an expiring unknown $`A`$, choose one row with a nonzero coefficient of $`A`$, normalize that coefficient and eliminate $`A`$ from the other rows. Then release the chosen row. The equations left are exactly the constraints on the remaining variables for which **some** value of $`A`$ would work.

For instance, $`A+B=\mathtt{454647c8}`$ and $`A+C=\mathtt{898a8b8c}`$ leave $`B+C=\mathtt{cccccc44}`$. Discarding every equation that touched $`A`$ would lose this relation. This operation is `project_expired_below`.

### When does the decoder use a closed-form inverse?

`m2_decoder_try_cauchy_batch` can handle a batch of $`e\ge32`$ distinct Cauchy rows at a common endpoint with exactly $`e`$ holes. It checks capacity, the retention horizon and ring space. It needs an idle equation system with no queued deliveries, outstanding deferred repairs or pending row work. If the batch is ineligible, the public entry point can process the rows individually.

For source labels $`q_j`$ and row labels $`x_i`$, Schechter's formula gives

```math
\begin{aligned}
u_j&=\frac{\prod_m(x_m+q_j)}{\prod_{m\ne j}(q_j+q_m)},\\
v_i&=\frac{\prod_m(x_i+q_m)}{\prod_{m\ne i}(x_i+x_m)},\\
(C^{-1})_{ji}&=\frac{u_jv_i}{x_i+q_j}.
\end{aligned}
```

Preparing the factors costs $`O(e^2)`$ field operations. If the active window has $`w`$ packets of $`S`$ coded bytes, removing known contributions can cost $`O(e(w-e)S)`$. Applying the inverse to the residuals costs $`O(e^2 S)`$. The formula saves coefficient work. The payload work remains.

For a small hand check, take Cauchy rows 0, 1, 2 and missing sequences 0, 5, 10. The determinant is `91878c4e`. [Example (d)](../../scripts/verify_doc_examples.py) applies the formula to recover `deadbeef`, `cafebabe` and `01234567`. A three-row API call uses the incremental path.

## 2.6 How does Tiny protect a moving window?

The [Tiny encoder](../../src/internal/v2_stream/t32_stream.cpp) sends a two-byte header, a 64-byte coded body and a single byte for the length flags. Each source has a body $`B_s`$ and a bit $`f_s`$. A 64-byte payload uses its full body and sets the bit. For a shorter payload, append `01`, zero-fill and clear the bit.

The physical modulus $`P`$ is 64 for `W ≤ 64` and 128 otherwise. The row label $`x_i`$ advances modulo 128, with at most 128 repairs at one endpoint. The source label is $`y_s=s\bmod P`$. Put $`T=\mathtt{0x80000000}`$ in $`L`$. At endpoint $`E_i`$ the two equations are

```math
\begin{aligned}
R_i&=\sum_{s\in I_{E_i}}\frac{B_s}{T+x_i+y_s},\\
m_i&=\sum_{s\in I_{E_i}}\frac{f_s}{\mathtt{0x80}+x_i+y_s}.
\end{aligned}
```

The first sum is over $`L`$, the second over $`F`$. With one body missing, cancel the others and multiply by $`T+x_i+y_s`$.

### What changes when a packet enters or leaves?

A fixed window gives a Cauchy matrix. For several endpoints, put a zero wherever a repair cannot see a missing packet. Sort repairs by endpoint and holes by sequence number. In each row the visible columns form an interval. Both ends of those intervals move only to the right. This is a **staircase**.

A necessary condition for an invertible square system is a matching of every missing packet to a different visible row. For intervals with monotone ends, any crossed pair in a matching can be uncrossed. Thus a matching exists precisely when each row sees its diagonal entry.

For **one, two or three missing bodies**, the matchable staircases number 1, 4 and 25. All 30 are nonsingular if the selected row labels are distinct and the selected source labels are distinct. A row label may equal a source label. Across a long run of windows, check for repeats within each family.

### Why does the shift T matter for the two missing corners?

Consider the following visibility pattern, with `1` meaning that the coefficient is present.

```math
M=\begin{pmatrix}
1&1&0\\
1&1&1\\
0&1&1
\end{pmatrix}.
```

Use row labels `111, 1, 2` in decimal and source labels `0, 1, 2`. With the byte shift `80` in hexadecimal, the full matrix has determinant `70`. After masking, the determinant becomes zero. With the 32-bit shift $`T`$ the masked determinant is `69fa69bc`. The [example checker](../../scripts/verify_doc_examples.py) prints both matrices.

To see why this works generally, replace $`T`$ by an indeterminate $`X`$ and multiply the determinant by every visible denominator. For the pattern above the resulting polynomial is monic of degree four. Its cubic coefficient is $`x_0+x_2+y_0+y_2`$. The high bit of each byte label is clear, so the sum has the same property.

The [tower construction](01-fields-and-layout.md) gives $`T=\mathtt{80}\,uv`$. Its minimal polynomial over the byte field is

```math
\begin{aligned}
m_T(X)&=X^4+\mathtt{80}X^3+\mathtt{8f}X^2\\
      &\quad+\mathtt{c0}X+\mathtt{28}.
\end{aligned}
```

The cubic coefficient has the high bit **set**. A monic quartic vanishing at $`T`$ would have to equal $`m_T`$. The two coefficients disagree, so the determinant cannot vanish. [The Lean proof](04-proofs-and-bounds.md) also handles the other staircase shapes. It gives no general four-loss moving-window guarantee for Tiny.

### Is a solved body enough?

With a fixed length or maximum below 64 the flag is known. For a variable maximum of 64, each final byte supplies eight equations over $`\mathbb F_2`$. The decoder can have a [solved body waiting for its flag](../FUNDAMENTAL_ALGORITHMS.md#4-can-the-decoder-know-all-the-bytes-and-still-wait).

For example, the three byte weights for indices `0, 1, 19` in row zero are `1b`, `54` and `4f`. Their XOR is zero. Flipping all three flags leaves the same final byte. Holding those positions fixed and using labels 0, 1 and 2 gives binary rank three. This example shows why counting eight bits per repair alone cannot predict the rank.

[Try a moving-window recovery](../../codec_details.md#4-tiny-mode) · [Read the decoder optimizations](../ALGORITHMIC_OPTIMIZATIONS.md) · [Next, Priority](03-priority.md)
