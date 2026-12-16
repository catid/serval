# Chapter 2: Subfield-Collapsed Additive FFTs & Zero-Multiply Calculus

[← Ch. 1: Paradigms & Tower](01-paradigms-and-tower.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 7: Serval v1 Causal Streaming →](07-mode2-causal-streaming.md)

> [!NOTE]
> **What you'll learn in this chapter:** How Lin–Chung–Han (LCH) novel-basis butterflies evaluate and interpolate polynomials over power-of-two additive subspaces, why unit-normalized vanishing polynomials collapse upper stages of $`\Phi_{16}`$ and $`\Phi_{32}`$ into decoupled $`\mathbb{F}_{2^8}`$ and $`\mathbb{F}_{2^{16}}`$ arithmetic, and how formal derivatives and novel-to-monomial basis conversions reduce to pure XOR sweeps with zero field multiplications.

---

## 3. Subfield-Collapsed Additive FFTs and Zero-Multiply Calculus

### 3.1 The LCH Novel Basis and Its Butterflies

Following Lin, Chung, and Han ([LCH 2014](08-calibration-references-and-map.md#ref-lch2014); [LCH 2016](08-calibration-references-and-map.md#ref-lch2016)), represent a polynomial of degree $`\lt 2^q`$ in the novel basis

```math
P(x) = \sum_{k=0}^{2^q - 1} c_k\, \bar{X}_k(x), \qquad \bar{X}_k(x) = \prod_{j : k_j = 1} s_j(x).
```

To evaluate $`P`$ on an affine coset $`\gamma \oplus V_q = \{\gamma \oplus \omega_i : 0 \le i \lt 2^q\}`$, split $`P = P_{\mathrm{lo}} \oplus s_{st}\, P_{\mathrm{hi}}`$ at stage $`st`$ ($`h = 2^{st}`$). Since $`s_{st}`$ vanishes on $`V_{st}`$ and equals $`1`$ at $`v_{st}`$, on the two halves of group $`g`$ it takes the constant values $`w = s_{st}(\gamma) \oplus s_{st}(\omega_{2gh})`$ and $`w \oplus 1`$:

```text
  Forward radix-2 (twiddle w):               Inverse radix-2 (twiddle w):

    x ----------(+)-------+---> x'             x' --+----------(+)---> x
                 ^        |                         |           ^
                 | * w    v                         v           | * w
    y ---+------>*-------(+)--> y'             y' --(+)----+--->*
         +---------------+                                 +--------> y

    x' = x ^ (w * y)                           y = x' ^ y'
    y' = x' ^ y = x ^ ((w ^ 1) * y)            x = x' ^ (w * y)
```

- **Radix-2.** One field multiply and two XORs per pair; $`w = 0`$ costs one XOR, $`w = 1`$ one XOR and a swap. Advancing $`g \to g + 1`$ updates $`w`$ by XOR with a precomputed difference indexed by $`\mathrm{ctz}(g + 1)`$.
- **Cantor radix-4.** Two adjacent stages fuse into 4 multiplies and 8 XORs per 4 points. By Theorem 2.1(4), on every even stage the two twiddles differ by $`\zeta_4`$.
- **Depth-1 $`\mathbb{F}_4`$ radix-4.** On the zero-shift coset the 4-point additive FFT on $`V_2 = \mathbb{F}_4`$ needs one fixed multiply by $`\zeta_4`$ and five XORs.
- **Fused radix-8.** Three stages fuse into 12 multiplies and 24 XORs per 8 points, a $`3\times`$ reduction in memory passes over radix-2 on pure-$`\mathbb{F}_{2^8}`$ stages.

### 3.2 Theorem 3.1: Per-Stage and Shifted Subfield Collapse

Let $`N = 2^q`$ ($`q \le 24`$) and let $`\gamma \in \mathbb{F}_{2^{32}}`$ be arbitrary. The twiddles of stage $`st`$ form the set $`s_{st}(\gamma) \oplus \mathrm{span}_{\mathbb{F}_2}\{ s_{st}(v_k) : st \lt k \lt q \}`$.

**Theorem 3.1 (Dynamic Stage-Tier Collapse and Shifted Narrowing).**

1. *(Bitwise-OR classification.)* Let $`\mathrm{mask}(st, \gamma, q)`$ be the bitwise OR of $`s_{st}(\gamma)`$ and $`s_{st}(v_k)`$ for $`st \lt k \lt q`$. Every twiddle of stage $`st`$ lies in $`\mathbb{F}_{2^8}`$ iff the bits above bit 7 of the mask are zero (generic cost `0.50` base multiplies per byte per stage); in $`\mathbb{F}_{2^{16}}`$ iff the bits above bit 15 are zero (`0.75`); otherwise the stage is a genuine $`\mathbb{F}_{2^{32}}`$ stage (`1.125`).
2. *(Unshifted optimality, $`\gamma = 0`$.)* Since $`\dim \mathrm{im}(s_{st}\vert_{V_q}) = q - st`$, at most 8 stages can be $`\mathbb{F}_{2^8}`$ stages and at most 16 can be $`\mathbb{F}_{2^{16}}`$ stages, and both bounds are attained:
   - The 16-bit tower transform $`\Phi_{16}`$ ($`9 \le q \le 16`$): the top 8 stages are $`\mathbb{F}_{2^8}`$ stages and the bottom $`q - 8`$ are $`\mathbb{F}_{2^{16}}`$ stages ($`0.75q - 2`$ base multiplies per byte).
   - The 32-bit tower transform $`\Phi_{32}`$ ($`17 \le q \le 24`$): the top 8 stages are $`\mathbb{F}_{2^8}`$, the middle 8 are $`\mathbb{F}_{2^{16}}`$, and only the bottom $`q - 16 \le 8`$ are $`\mathbb{F}_{2^{32}}`$ ($`1.125q - 8`$ per byte; `-29.6%` at $`q = 24`$).
3. *(Shifted narrowing for $`\mathbb{F}_{2^{16}}`$-valued inputs.)* Let the input coefficients lie in $`\mathbb{F}_{2^{16}}`$, let $`\gamma = \omega_{\mathrm{idx}}`$ with $`h = \lfloor \log_2 \mathrm{idx} \rfloor \ge 16`$, and let $`t \le 16`$. Then for stages $`0 \le st \lt t`$:
   - $`st \in [\max(0, h - 7), t)`$: $`s_{st}(\gamma) \in \mathbb{F}_{2^8}`$;
   - $`st \in [\max(0, h - 15), \min(t, h - 7))`$: $`s_{st}(\gamma) \in \mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$;
   - $`st \in [0, \min(t, h - 15))`$: $`s_{st}(\gamma) \in \mathbb{F}_{2^{32}} \setminus \mathbb{F}_{2^{16}}`$ — at most $`\min(t, h - 15)`$ stages.

   A forward transform runs top-down, so every intermediate value stays in $`\mathbb{F}_{2^{16}}`$ for all stages $`st \gt h - 16`$. For $`h = 16`$, $`t = 16`$: 7 stages ($`st = 15, \dots, 9`$) use $`\mathbb{F}_{2^8}`$ twiddles, 8 stages ($`st = 8, \dots, 1`$) use $`\mathbb{F}_{2^{16}}`$ twiddles, and only stage $`0`$ widens to $`\mathbb{F}_{2^{32}}`$, by multiplying an $`\mathbb{F}_{2^{16}}`$ operand into the two $`\mathbb{F}_{2^{16}}`$ limbs of the twiddle (two $`\mathbb{F}_{2^{16}}`$ products, no full $`\mathbb{F}_{2^{32}}`$ product).

**Proof.** (1) Bitwise OR of packed tower elements has zero upper bytes iff every element of their $`\mathbb{F}_2`$-span does. (2) For $`x = b_0 + b_1 u + b_2 v \in V_q`$, $`b_2 \in V_{\max(0, q - 16)}`$, so $`s_{st}(x) \in \mathbb{F}_{2^{16}}`$ whenever $`st \ge q - 16`$ (because $`\phi_{16}(s_{st}(x)) \oplus s_{st}(x) = s_{st}(b_2) = 0`$) and $`s_{st}(x) \in \mathbb{F}_{2^8}`$ whenever $`st \ge q - 8`$. (3) $`\gamma \in V_{h+1} \setminus V_h`$. For $`d \in \{8, 16\}`$, seam composition gives $`s_{st}(\gamma) \in \ker s_d = \mathbb{F}_{2^d} \iff s_{st+d}(\gamma) = 0 \iff \gamma \in V_{st+d} \iff h \lt st + d`$. Intersecting with $`0 \le st \lt t`$ gives the three ranges. $`\blacksquare`$

```mermaid
flowchart LR
    In["Unshifted input, 17 <= q <= 24, 4 byte planes"] --> Top8["Top 8 stages: GF(2^8), 4 decoupled planes, 0.50 mul/B"]
    Top8 --> Mid8["Middle 8 stages: GF(2^16), 2 decoupled plane pairs, 0.75 mul/B"]
    Mid8 --> Bot["Bottom q-16 <= 8 stages: GF(2^32), 1.125 mul/B"]
    Bot --> Out["4-plane output"]
```

**Corollary 3.1a (Outer stages of a 16-bit-shift transform).** *If $`\gamma \in \mathbb{F}_{2^{16}}`$, every stage $`st \ge 8`$ of a transform of dimension $`\le 16`$ at shift $`\gamma`$ has $`\mathbb{F}_{2^8}`$ twiddles.* Indeed $`\gamma \in V_{16} \subseteq V_{st+8}`$, and the local generators $`v_k`$ ($`k \lt 16`$) lie in $`V_{16}`$ as well.

### 3.3 Zero-Multiply Novel-Basis Derivative

Because $`s'_j \equiv 1`$ at every stage, the product rule gives $`\bar{X}'_k = \bigoplus_{j : k_j = 1} \bar{X}_{k \,\mathrm{xor}\, 2^j}`$. Relabeling, for any length $`\mathrm{len} \ge 1`$ (including $`T + 1`$):

```math
(Df)[i] = \bigoplus_{\substack{j \ge 0,\; i_j = 0 \\ (i \mid 2^j) < \mathrm{len}}} f[i \mid 2^j] \qquad (0 \le i < \mathrm{len}).
```

**Lemma 3.1 (Ascending in-place correctness).** *Every source index $`i \mid 2^j = i + 2^j`$ exceeds $`i`$. Therefore overwriting $`f[i] \leftarrow (Df)[i]`$ in ascending order of $`i`$, or in ascending aligned blocks of $`B`$ rows, is alias-free in place and needs no auxiliary buffer.*

**Blocked algorithm.** Split $`i = 16b + r`$. For each ascending block $`b`$: (i) form the low-bit sums $`\mathrm{acc}[r] = \bigoplus_{j \lt 4,\; r_j = 0,\; 16b + (r \mid 2^j) \lt \mathrm{len}} f[16b + (r \mid 2^j)]`$, which read only rows $`1, \dots, 15`$ of the block and give $`\mathrm{acc}[15] = 0`$ (rows at or beyond $`\mathrm{len}`$ are virtual zeros and are not loaded, here and below); (ii) for each high bit $`k \ge 4`$ with $`b_{k-4} = 0`$, XOR the rows of the partner block $`b \mid 2^{k-4}`$ that lie below $`\mathrm{len}`$ into the corresponding accumulators (rows at or beyond $`\mathrm{len}`$ count as zero); (iii) store the rows of the block that lie below $`\mathrm{len}`$, once. The algorithm uses only XORs and writes each output row once in one ascending output pass; an input row may contribute to several outputs. For scalar coefficient arrays of arbitrary length $`\mathrm{len} \ge 1`$, the base case $`\mathrm{len} = 1`$ sets $`(Df)[0] = 0`$, and for $`\mathrm{len} \ge 2`$ letting $`H = 2^{\lceil \log_2 \mathrm{len} \rceil - 1}`$ be the largest power of two strictly below $`\mathrm{len}`$ and $`u := \mathrm{len} - H \le H`$, the identical operator splits recursively in place without auxiliary memory as $`(Df)[0..u - 1] = (D f_{\mathrm{lo}})[0..u - 1] \oplus f_{\mathrm{hi}}`$, $`(Df)[u..H - 1] = (D f_{\mathrm{lo}})[u..H - 1]`$, and $`(Df)[H..\mathrm{len} - 1] = D f_{\mathrm{hi}}`$, applying the contiguous length-$`u`$ cross-term XOR with the original $`f_{\mathrm{hi}}`$ before overwriting $`f_{\mathrm{hi}} \leftarrow D f_{\mathrm{hi}}`$ in place.

> [!IMPORTANT]
> **Full-domain derivative invariant.** Never truncate the novel-basis derivative below the full power-of-two transform length $`N`$. Zero-padded trailing slots live in the *evaluation* domain, not the coefficient domain: the inverse transform yields a polynomial of full degree up to $`N - 1`$, and output row $`i`$ reads partners $`i \mid 2^j \lt N`$. Always differentiate over the full length $`N`$.

**Worked example ($`V_2 = \mathbb{F}_4`$).** For $`f = [\mathtt{0x12}, \mathtt{0x34}, \mathtt{0x56}, \mathtt{0x78}]`$: $`(Df)[0] = f[1] \oplus f[2] = \mathtt{0x62}`$, $`(Df)[1] = (Df)[2] = f[3] = \mathtt{0x78}`$, $`(Df)[3] = 0`$. Directly, $`f(x) = \mathtt{0x12} \oplus \mathtt{0x34}\,x \oplus \mathtt{0x56}(x^2 \oplus x) \oplus \mathtt{0x78}(x^3 \oplus x^2)`$, so $`f'(x) = \mathtt{0x62} \oplus \mathtt{0x78}\,x^2 = \mathtt{0x62}\,\bar{X}_0 \oplus \mathtt{0x78}\,\bar{X}_1 \oplus \mathtt{0x78}\,\bar{X}_2`$.

### 3.4 Subtree-Skipping Evaluation and Dense-Subtree Promotion

1. **Output-pruned evaluation on one aligned coset.** From $`x' = x \oplus wy`$ and $`y' = x \oplus (w \oplus 1)y`$, evaluating a polynomial of degree $`\lt T = 2^t`$ on one aligned sub-coset $`\gamma \oplus \omega_{\mathrm{sub}} \oplus V_b`$ of size $`B = 2^b \le T`$ (with $`\mathrm{sub}`$ divisible by $`B`$) keeps only the half of each upper butterfly that leads to the target:

```math
\sum_{st = b}^{t - 1} 2^{st} = T - B \text{ directed half-butterflies},
```

followed by one size-$`B`$ transform — $`O(T + B \log B)`$ instead of $`O(T \log T)`$. For an arbitrary target set, a subtree whose target density is high enough can be promoted to a dense transform; promotion computes unrequested points but writes only the requested ones.

2. **Input-pruned interpolation.** An inverse transform with an arbitrary active mask can skip empty subtrees, and promote a subtree to a fused dense transform once it is sufficiently occupied (after zeroing its inactive rows). Random half-density masks tend to stay partially occupied until small subtrees, which is why promotion uses density rather than full occupancy. The exact promotion predicates are recorded in [code_math.md §3](../../code_math.md#3-additive-ffts).

### 3.5 Pure-XOR Basis Conversion, Newton Reciprocal, and Multipoint Evaluation

By Theorem 2.1(1) and Lucas's theorem over $`\mathbb{F}_2`$, each subspace polynomial expands in monomials strictly over bitwise submasks of its index:

```math
s_j(x) = \bigoplus_{r \preceq j} x^{2^r} \qquad \big(r \preceq j \iff (r \mathbin{\&} j) = r\big),
```

which has exactly $`2^{\mathrm{popcount}(j)}`$ nonzero terms. Converting a degree-$`\lt N = 2^m`$ polynomial between the novel basis $`\{\bar{X}_k\}`$ and the monomial basis $`\{x^k\}`$ by direct bottom-up stage expansion of $`P = P_0 \oplus s_j P_1`$ ($`j = 0, \dots, m - 1`$) uses zero field multiplications but performs $`X_{\mathrm{direct}}(2^m) = 2^{m - 1}\sum_{j = 0}^{m - 1}\big(2^{\mathrm{popcount}(j)} - 1\big)`$ element XORs; at $`m = 2^k`$, this equals $`\frac{N}{2}(3^k - 2^k) = \Theta\!\big(N (\log_2 N)^{\log_2 3}\big)`$ (`2,432` XORs at $`N = 256`$, `2,129,920` at $`N = 65{,}536`$).

**Proposition 3.2 (Blocked In-Place Binomial-Shift Basis Conversion).** *For $`N = 2^m`$ ($`m \ge 3`$), let $`L = 2^{\lceil \log_2 m \rceil - 1}`$ be the largest power of two strictly below $`m`$, and set $`D := 2^L`$, $`M_{\mathrm{out}} := N / D = 2^{m - L}`$. Because $`L`$ is a power of two, $`s_L(x) = x^D \oplus x`$ is a binomial, and the composition rule $`\bar{X}_{q D + r}(x) = \bar{X}_r(x)\,\bar{X}_q(s_L(x))`$ factors novel-to-monomial conversion in place with zero auxiliary storage into three steps:*

1. *Convert each of the $`M_{\mathrm{out}}`$ contiguous length-$`D`$ inner blocks from $`\{\bar{X}_r(x)\}_{r \lt D}`$ to $`\{x^r\}_{r \lt D}`$.*
2. *Treating each $`D`$-element block as a single vector coefficient, convert the length-$`M_{\mathrm{out}}`$ outer polynomial from $`\{\bar{X}_q(y)\}_{q \lt M_{\mathrm{out}}}`$ to $`\{y^q\}_{q \lt M_{\mathrm{out}}}`$, where $`y := s_L(x) = x^D \oplus x`$.*
3. *Unexpand $`y = x^D \oplus x \mapsto x^D`$ across the $`m - L`$ halving levels $`n \in \{2D, 4D, \dots, N\}`$ bottom-up: at size $`n = 2h`$ ($`h = q D`$, $`q = 2^s`$), Freshman's Dream gives $`y^q = x^h \oplus x^q`$, so writing $`P = P_{\mathrm{lo}} \oplus y^q P_{\mathrm{hi}}`$ requires XORing $`P_{\mathrm{hi}}[0..h - q - 1]`$ into $`P_{\mathrm{lo}}[q..h - 1]`$ followed by XORing $`P_{\mathrm{hi}}[h - q..h - 1]`$ into $`P_{\mathrm{hi}}[0..q - 1]`$. Because $`L \ge 1 \implies D \ge 2 \implies q = h/D \le h/2 \le h - q`$, each contiguous XOR individually has strictly disjoint source and destination spans, and running the first before the second avoids overwriting $`P_{\mathrm{hi}}[0..q - 1]`$ prior to its read.*

*Monomial-to-novel conversion executes the exact inverse in reverse order (top-down Taylor expansion, outer conversion, inner conversions). The total element-XOR count satisfies*

```math
X_{\mathrm{blk}}(2^m) = 2^{m - L} X_{\mathrm{blk}}(2^L) + 2^L X_{\mathrm{blk}}(2^{m - L}) + (m - L)\,2^{m - 1}, \qquad X_{\mathrm{blk}}(2) = 0,\; X_{\mathrm{blk}}(4) = 2,
```

*which for every power-of-two exponent $`m = 2^k`$ ($`k \ge 1`$) solves exactly to $`X_{\mathrm{blk}}(2^{2^k}) = \frac{N}{4}(\log_2 N)\log_2(\log_2 N)`$ — reducing element XORs to `1,536` at $`N = 256`$ (`-36.84%`) and `1,048,576` at $`N = 65{,}536`$ (`-50.77%`) while operating entirely on contiguous disjoint spans with zero scratch.*

*Proof.* Because $`L`$ has Hamming weight 1, its only bitwise submasks are $`0`$ and $`L`$, giving $`s_L(x) = x^{2^L} \oplus x = x^D \oplus x`$. After steps (1) and (2), the array holds $`\sum_{q = 0}^{M_{\mathrm{out}} - 1} B_q(x)\, y^q`$ with $`\deg B_q \lt D`$. Inducting on $`n = 2h \gt D`$, once both halves $`P_{\mathrm{lo}}`$ and $`P_{\mathrm{hi}}`$ are unexpanded in $`x`$ (degree $`\lt h`$), multiplying $`P_{\mathrm{hi}}`$ by $`y^q = (x^D \oplus x)^q = x^{qD} \oplus x^q = x^h \oplus x^q`$ adds $`x^q P_{\mathrm{hi}}(x)`$ to $`P_{\mathrm{lo}}(x) \oplus x^h P_{\mathrm{hi}}(x)`$: degrees $`[q, h)`$ add $`P_{\mathrm{hi}}[0..h - q - 1]`$ into $`P_{\mathrm{lo}}[q..h - 1]`$ and degrees $`[h, h + q)`$ add $`P_{\mathrm{hi}}[h - q..h - 1]`$ into $`P_{\mathrm{hi}}[0..q - 1]`$. Since $`q \le h - q`$, executing the first XOR before overwriting $`P_{\mathrm{hi}}[0..q - 1]`$ is exact and alias-free in place. Each of the $`m - L`$ levels performs $`q + (h - q) = h`$ XORs per subproblem, summing to $`(m - L)\,2^{m - 1}`$. At $`m = 2^k`$ ($`L = m - L = 2^{k - 1}`$), setting $`f(2^k) := X_{\mathrm{blk}}(2^{2^k}) / 2^{2^k}`$ yields $`f(2^k) = 2 f(2^{k - 1}) + 2^{k - 2}`$ with $`f(2) = \frac{1}{2}`$, whose unique solution is $`f(2^k) = k \cdot 2^{k - 2} = \frac{m}{4}\log_2 m`$. $`\blacksquare`$

For division $`A \bmod M`$ with $`M`$ monic of degree $`d`$, invert the reversal $`M_{\mathrm{rev}}(x) = x^d M(1/x)`$, whose constant term is $`1`$ (also for $`M = x`$). If $`M_{\mathrm{rev}} G_k \equiv 1 \pmod{x^k}`$, squaring in characteristic 2 gives $`M_{\mathrm{rev}}^2 G_k^2 \equiv 1 \pmod{x^{2k}}`$, so

```math
G_{2k} = \big( M_{\mathrm{rev}} \bmod x^{2k} \big)\, G_k^2 \bmod x^{2k}.
```

$`G_k^2 = \sum g_i^2 x^{2i}`$ has no cross terms and costs $`O(k)`$ squarings, so each doubling costs one polynomial multiplication instead of two. With $`M(n) = O(n \log n)`$ multiplication, level $`j`$ of a subproduct tree has $`O(k/2^j)`$ nodes of cost $`O(2^j j)`$; summing over $`O(\log k)`$ levels gives $`O(k \log^2 k)`$ multipoint evaluation at $`k`$ points **for an input of degree** $`O(k)`$. A longer input must first be reduced modulo the degree-$`k`$ root polynomial, at additional cost. In $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$, when the target points avoid some aligned coset, the transposed (adjoint) form of a shifted novel-basis transform gives an alternative multipoint evaluator; the monomial Newton path remains the general fallback ([Bostan–Lecerf–Schost, 2003](08-calibration-references-and-map.md#ref-bls2003)).

### 3.6 Arithmetic Cost Summary

| Operation | Field multiplies (generic twiddles, per processed byte) | Notes |
| :--- | :--- | :--- |
| Radix-2 stage, $`\mathbb{F}_{2^8}`$ twiddles | `0.50` | 4 independent byte planes |
| Radix-2 stage, $`\mathbb{F}_{2^{16}}`$ twiddles | `0.75` | Pre-folded 3-multiply Karatsuba |
| Radix-2 stage, $`\mathbb{F}_{2^{32}}`$ twiddles | `1.125` | Two-level 9-multiply Karatsuba |
| Cantor radix-4 / fused radix-8 | 4 per 4 points / 12 per 8 points | 2 / 3 stages per memory pass |
| Novel-basis derivative | `0` | XOR only (§3.3) |
| One aligned coset of $`B \le T`$ outputs (start divisible by $`B`$) | $`T - B`$ half-butterflies $`+\frac{B}{2}\log_2 B`$ pairs | §3.4 |
| Novel $`\leftrightarrow`$ monomial conversion | `0` | XOR only (§3.5) |

These are scheduled generic-twiddle costs per processed byte: a stage whose twiddle is $`0`$ or $`1`$ needs no multiplies, and a four-plane pass processes $`4\lceil S/4\rceil`$ bytes per $`S`$-byte packet, so the rate per source byte is larger by the factor $`4\lceil S/4\rceil / S`$. How these live values map onto the register files of particular instruction sets, and the audited properties of the compiled kernels, are documented in [code_math.md §3](../../code_math.md#3-additive-ffts).

---

[← Ch. 1: Paradigms & Tower](01-paradigms-and-tower.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 7: Serval v1 Causal Streaming →](07-mode2-causal-streaming.md)
