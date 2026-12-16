# Chapter 3: Mode 1 Core — Quarter-Plane Layout & Horizon-Free Swap-Ratio Decoding

[← Ch. 2: Additive FFT Calculus](02-additive-fft-calculus.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4: Locators & Epoch Rebase →](04-mode1-locators-and-epochs.md)

> [!NOTE]
> **What you'll learn in this chapter:** How quarter-plane packet packing lets one wire representation escalate lazily from $`\mathbb{F}_{2^8}`$ to $`\mathbb{F}_{2^{16}}`$ to $`\mathbb{F}_{2^{32}}`$ without byte shuffling, how online tournament setup encodes source packets incrementally, and how Swap-Ratio decoding reconstructs any $`K`$ packets across the $`2^{32}`$ coordinate horizon using workspace independent of the largest received coordinate and adaptive regime dispatch.

---

## 4. Mode 1: Exact-MDS Horizon-Free Block Fountain

### 4.1 Quarter-Plane Layout, Theorem 4.1 (Lazy Tier Escalation), and Odd-Length Framing

Given $`K`$ packets of $`S \ge 1`$ bytes, set $`L = \lceil S/4\rceil`$ and split each packet $`D_m`$ into four contiguous byte planes $`P^{(0)}_m, \dots, P^{(3)}_m`$ of $`L`$ bytes, zero-padding bytes $`[S, 4L)`$. At every lane $`k \in [0, L)`$ the four bytes simultaneously represent:

- **Tier 1 ($`\mathbb{F}_{2^8}`$):** four independent symbols $`P^{(0)}_m[k], \dots, P^{(3)}_m[k]`$;
- **Tier 2 ($`\mathbb{F}_{2^{16}}`$):** two symbols $`P^{(0)}_m[k] + u P^{(1)}_m[k]`$ and $`P^{(2)}_m[k] + u P^{(3)}_m[k]`$;
- **Tier 3 ($`\mathbb{F}_{2^{32}}`$):** one symbol $`(P^{(0)}_m[k] + u P^{(1)}_m[k]) + v\,(P^{(2)}_m[k] + u P^{(3)}_m[k])`$.

```text
  Source packet D_m (S bytes)  -->  4 contiguous quarter-planes of L = ceil(S/4) bytes
  +------------+------------+------------+------------+
  |  P0 [L]    |  P1 [L]    |  P2 [L]    |  P3 [L]    |   bytes [S, 4L) are zero
  +------------+------------+------------+------------+
   Tier 1 symbol:  each plane on its own            (coordinates < 256)
   Tier 2 symbol:  (P0 + u P1), (P2 + u P3)          (coordinates 256 .. 65,535)
   Tier 3 symbol:  (P0 + u P1) + v (P2 + u P3)       (coordinates 65,536 .. 2^32 - 1)
```

**Theorem 4.1 (Zero-Shuffle Lazy Tier Escalation).** *Let $`T = 2^t = \mathrm{next\_pow2}(K)`$, with shortened inputs $`D_m = 0`$ for $`K \le m \lt T`$.*

1. *If $`T \le 256`$, four independent $`\mathbb{F}_{2^8}`$ inverse transforms (one per plane) produce bit-for-bit the same novel-basis coefficient array as two $`\Phi_{16}`$ or one $`\Phi_{32}`$ inverse transform.*
2. *If $`256 \lt T \le 65{,}536`$, two $`\Phi_{16}`$ inverse transforms produce bit-for-bit the same coefficient array as one $`\Phi_{32}`$ inverse transform.*

*Hence escalating repair generation from Tier 1 to Tier 2 (coordinate `255 -> 256`) or from Tier 2 to Tier 3 (`65,535 -> 65,536`, onward to $`2^{32} - 1`$) needs no byte shuffling and no recomputation of the coefficients.*

**Proof.** At shift $`0`$, stage $`st`$ uses twiddles in $`\mathrm{span}_{\mathbb{F}_2}\{ s_{st}(v_k) : st \lt k \lt t \}`$. For $`t \le 8`$ every $`v_k`$ lies in $`\mathbb{F}_{2^8}`$, and $`s_{st}`$ maps $`\mathbb{F}_{2^8}`$ into itself, so every twiddle $`w`$ lies in $`\mathbb{F}_{2^8}`$ and acts diagonally on the four planes: $`w(b_0 + b_1 u + b_2 v + b_3 uv) = wb_0 + (wb_1) u + (wb_2) v + (wb_3) uv`$. For $`t \le 16`$ the same argument with $`\mathbb{F}_{2^{16}}`$ gives diagonal action on the two plane pairs: $`w(A_0 + A_1 v) = wA_0 + (wA_1) v`$. $`\blacksquare`$

**Odd-length framing.** When $`S \not\equiv 0 \pmod 4`$, the $`4L - S \in \{1, 2, 3\}`$ padding bytes stay zero under Tier-1 arithmetic (planes are independent), so a Tier-1 repair is exactly $`S`$ bytes long. Tier-2/3 twiddles can mix lower planes into padded tail lanes, e.g. $`(a_0 + 0 \cdot u)(w_0 + w_1 u) = a_0 w_0 + (a_0 w_1) u`$ whenever $`w_1 \ne 0`$. Repairs at those tiers therefore carry all $`4L`$ bytes — also for a constant polynomial ($`K = T = 1`$), where the planes are merely copied. Source packets are always exactly $`S`$ bytes. (The byte-level packet and header layout is specified in [code_math.md §4.1](../../code_math.md#41-wire-format).)

**Worked example ($`K = 3`$, $`T = 4`$, $`S = 1`$, $`L = 1`$).** Sources $`D = (\mathtt{0x01}, \mathtt{0x02}, \mathtt{0x03})`$ and shortened $`D_3 = 0`$, so each packet's planes are $`(D_m, 0, 0, 0)`$.

1. The $`\mathbb{F}_{2^8}`$ inverse transform gives $`c = [\mathtt{0x01}, \mathtt{0x03}, \mathtt{0x66}, \mathtt{0x00}]`$, i.e. $`P(x) = \mathtt{0x01} \oplus \mathtt{0x03}\, x \oplus \mathtt{0x66}\,(x^2 \oplus x)`$.
2. Tier 1, coordinate `4` ($`\omega_4 = \mathtt{0x4E}`$): $`P(\mathtt{0x4E}) = \mathtt{0x00000007}`$; the upper three bytes stay zero and one byte, `0x07`, is transmitted.
3. Tier 2, coordinate `256` ($`\omega_{256} = u`$): with the same $`c`$ and $`u^2 \oplus u = \alpha`$, $`P(u) = (\mathtt{0x01} \oplus \mathtt{0x66} \cdot \mathtt{0x20}) \oplus \mathtt{0x03}\, u = \mathtt{0x0000035D}`$. Byte 1 is nonzero, so the repair carries $`4L = 4`$ bytes: `5D 03 00 00`.
4. Tier 3, coordinate `65,536` ($`\omega_{65536} = v`$): with $`v^2 \oplus v = \beta = \mathtt{0x20}\, u`$, $`P(v) = \mathtt{0x01} \oplus \mathtt{0x5C}\, u \oplus \mathtt{0x03}\, v = \mathtt{0x00035C01}`$: `01 5C 03 00`.

### 4.2 Coordinates, Online Encoding, and Repair Emission

- **Coordinates and the largest packet identifier.** Source packet $`k \in [0, K)`$ has coordinate index $`k`$ inside $`V_t \subseteq W_{24}`$; repair ordinal $`r`$ has packet identifier $`K + r`$ and coordinate index $`T + r`$. The largest coordinate index is $`2^{32} - 1`$, so the largest valid packet identifier is $`2^{32} - 1 - (T - K)`$; at $`K = 2^{24} - 1`$ there are `4,278,190,080` repairs and the largest identifier is `0xFFFFFFFE`.
- **Online tournament encoding.** Sources may arrive in any order. Whenever the contiguous received prefix grows, every newly crossed prefix length $`\ell`$ completes the dyadic subtrees that end at $`\ell`$, and their $`\mathrm{ctz}(\ell)`$ levels are folded then; a full power-of-two block thus performs exactly $`\frac{1}{2} T \log_2 T`$ butterfly pairs in total. How much of this precedes the last arrival depends on the arrival order: in-order arrival leaves only the final merges, while if source `0` arrives last every merge is deferred to it. At finalization, wholly absent upper subtrees in $`[K, T)`$ use the zero-input butterfly $`y' = x`$, $`x' = (w \oplus 1)\, x`$, while partially occupied subtrees still merge fully. A bulk encoder instead transforms each base-tier plane group directly; group widths are one, two, and four planes in Tiers 1, 2, and 3.
- **Aligned micro-cosets.** A run of $`B = 2^b \le T`$ consecutive repair coordinates that starts at a multiple of $`B`$ is one aligned coset and costs $`T - B`$ directed half-butterflies plus one size-$`B`$ transform (§3.4); other runs are split into aligned pieces.
- **Arbitrary target sets.** A request list is grouped by aligned block $`\lfloor \mathrm{coordinate} / T \rfloor`$, sorted, and deduplicated. Per block, the cost is $`T - 1`$ half-butterflies for a single point and $`\frac{T}{2}\log_2 T`$ radix-2 pairs for a dense block. When many Tier-2/3 blocks each receive only a few points, a transposed sparse multipoint evaluation across blocks can be cheaper; it is selected by a modeled cost comparison. The total work is the grouping and sorting cost plus the sum of the selected per-block or transposed costs, and only requested outputs are written.

The horizon-free epoch rebase that keeps repair generation in $`\mathbb{F}_{2^{16}}`$ arithmetic for all coordinates is developed in §4.6.

### 4.3 Theorem 4.2: Horizon-Free Swap-Ratio Decoding

Let $`R_{\mathrm{set}} \subset [T, 2^{32})`$ be any $`e_0`$ distinct received repair coordinate indices, anywhere in the horizon. Define

```math
L(x) = \prod_{\ell \in L_0} (x \oplus \omega_\ell), \qquad R(x) = \prod_{r \in R_{\mathrm{set}}} (x \oplus \omega_r), \qquad A_{B'}(x) = \frac{s_t(x)\, R(x)}{L(x)}.
```

Every $`\omega_\ell`$ ($`\ell \in L_0`$) is a simple root of $`s_t`$, so $`L \mid s_t`$ and $`A_{B'}`$ is a monic polynomial of degree exactly $`T`$ whose simple roots are the $`T`$ known coordinates $`\{\omega_i : i \in B'\}`$, $`B' = S_0 \cup [K, T) \cup R_{\mathrm{set}}`$.

**Theorem 4.2 (Horizon-Free Swap-Ratio Decoding).** *For every erased index $`\ell \in L_0`$:*

1. *(Values and derivatives of $`A_{B'}`$.)*
   - At $`m \in S_0`$: $`s_t(\omega_m) = 0`$ and $`s'_t \equiv 1`$ give $`A'_{B'}(\omega_m) = R(\omega_m) / L(\omega_m)`$.
   - At $`r \in R_{\mathrm{set}}`$: $`R(\omega_r) = 0`$ gives $`A'_{B'}(\omega_r) = s_t(\omega_r)\, R'(\omega_r) / L(\omega_r)`$.
   - At $`\ell \in L_0`$: $`s_t(\omega_\ell) = L(\omega_\ell) = 0`$ and $`s'_t \equiv 1`$ give $`A_{B'}(\omega_\ell) = R(\omega_\ell) / L'(\omega_\ell)`$.

2. *(Direct swap-ratio identity.)* Lagrange interpolation of $`P`$ ($`\deg P \lt T`$, zero on $`[K, T)`$) over $`B'`$ gives

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[\, \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\,(\omega_\ell \oplus \omega_m)} \;\oplus\; \bigoplus_{r \in R_{\mathrm{set}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)} \right].
```

With $`z_m = P(\omega_m) L(\omega_m) / R(\omega_m)`$ on $`S_0`$ (zero elsewhere on $`V_t`$) and $`Z`$ the inverse transform of $`z`$ on $`V_t`$, $`Z(x) = s_t(x) \bigoplus_{m \in S_0} z_m / (x \oplus \omega_m)`$, and the zero-multiply derivative evaluates the whole systematic sum at once:

```math
Z'(\omega_\ell) = \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\,(\omega_\ell \oplus \omega_m)}.
```

3. *(Forward residual form.)* Let $`P_{\mathrm{known}}`$ interpolate $`P`$ on $`S_0`$ and zero on $`L_0 \cup [K, T)`$, and let $`\Delta_r = P(\omega_r) \oplus P_{\mathrm{known}}(\omega_r)`$. Then $`P \oplus P_{\mathrm{known}}`$ vanishes on $`S_0 \cup [K, T)`$ and

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \bigoplus_{r \in R_{\mathrm{set}}} \frac{\Delta_r\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)}.
```

4. *(Remainder form.)* With $`y_0(m) = P(\omega_m) L(\omega_m)`$ and $`E_0`$ its inverse transform, $`P L = E_0 \oplus s_t Q`$, where $`Q(\omega_r) = (P(\omega_r) L(\omega_r) \oplus E_0(\omega_r)) / s_t(\omega_r)`$, and $`P(\omega_\ell) = (E'_0(\omega_\ell) \oplus Q(\omega_\ell)) / L'(\omega_\ell)`$. (The weights $`1/R(\omega_m)`$ of form 2 and the quotient $`Q`$ of form 4 must not be mixed.)

5. *(Dense-block absorption.)* For an aligned repair block $`\mathrm{blk} \ge 1`$ occupying the coset $`\gamma_b \oplus V_t`$, $`\gamma_b = \omega_{\mathrm{blk} \cdot T}`$, the value $`C_b = s_t(\gamma_b) = s_t(\omega_r) \ne 0`$ is constant on the block. With pre-scaled weights carrying exponent $`-2`$,

```math
\tilde{w}_r = \frac{P(\omega_r)\, L(\omega_r)}{C_b^2\, R'(\omega_r)} \quad (r \in R_{\mathrm{blk}}), \qquad Y_{\mathrm{blk}} = \text{inverse transform of } \tilde{w} \text{ on } \gamma_b \oplus V_t \text{ (global novel basis)},
```

one has, for every $`\omega_\ell \in V_t`$,

```math
Y_{\mathrm{blk}}(\omega_\ell) = \bigoplus_{r \in R_{\mathrm{blk}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)}.
```

**Proof of the $`C_b^{-2}`$ factor.** $`Y_{\mathrm{blk}}`$ is the unique polynomial of degree $`\lt T`$ matching $`\tilde{w}_r`$ on $`R_{\mathrm{blk}}`$ and $`0`$ on the other points of the coset. The vanishing polynomial of $`\gamma_b \oplus V_t`$ is $`s_t(x \oplus \gamma_b) = s_t(x) \oplus C_b`$, with derivative $`1`$, so Lagrange interpolation gives

```math
Y_{\mathrm{blk}}(x) = \big( s_t(x) \oplus C_b \big) \bigoplus_{r \in R_{\mathrm{blk}}} \frac{\tilde{w}_r}{x \oplus \omega_r}.
```

At $`x = \omega_\ell \in V_t`$, $`s_t(\omega_\ell) = 0`$, which leaves one factor $`C_b`$:

```math
Y_{\mathrm{blk}}(\omega_\ell) = C_b \bigoplus_{r} \frac{\tilde{w}_r}{\omega_\ell \oplus \omega_r} = \bigoplus_{r} \frac{P(\omega_r)\, L(\omega_r)}{C_b\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)}.
```

One factor $`C_b^{-1}`$ is the $`s_t(\omega_r)^{-1}`$ of form 2; the other cancels the $`C_b`$ produced by evaluating a coset interpolant on $`V_t`$. Because $`Z'`$ and every $`Y_{\mathrm{blk}}`$ are expressed in the same global novel basis with degree $`\lt T`$, they are summed coefficientwise, $`g = Z' \oplus \bigoplus_{\mathrm{blk}} Y_{\mathrm{blk}}`$, and a single output-pruned transform of $`g`$ on $`L_0`$ followed by the scale $`R(\omega_\ell)/L'(\omega_\ell)`$ recovers every erasure. $`\blacksquare`$

**Worked example ($`K = T = 2`$, $`S = 1`$, block `2`, $`C_2 = \mathtt{0xD7} \ne 1`$).** Over $`\mathbb{F}_{2^8}`$ take $`D = (\mathtt{0x01}, \mathtt{0x00})`$, so $`P(x) = \mathtt{0x01} \oplus x`$. Erase $`D_0`$ ($`L(x) = x`$, $`L'(0) = 1`$) and receive repair ordinal `2` (coordinate `4`, block `2`, coset $`\{\omega_4, \omega_5\} = \{\mathtt{0x4E}, \mathtt{0x4F}\}`$).

- *Tier boundary for this $`P`$:* coordinate `4` transmits `0x4F` (1 byte); coordinate `255` ($`\omega_{255} = \mathtt{0xEC}`$) transmits `0xED` (1 byte); coordinate `256` ($`\omega_{256} = u`$) gives $`P(u) = \mathtt{0x0101}`$, transmitted as `01 01 00 00` (4 bytes).
- *Coset constant:* $`C_2 = s_1(\mathtt{0x4E}) = \mathtt{0x4E}^2 \oplus \mathtt{0x4E} = \mathtt{0xD7} \in \mathbb{F}_4 \setminus \{0, 1\}`$, so $`C_2^{-1} = \mathtt{0xD6}`$ and $`C_2^{-2} = \mathtt{0xD7}`$.
- *Raw weight:* $`P(\omega_4) = \mathtt{0x4F}`$, $`L(\omega_4) = \mathtt{0x4E}`$, $`R(\omega_0) = \mathtt{0x4E}`$, $`R'(\omega_4) = 1`$, $`Z' = 0`$. The raw weight is $`w_4 = \mathtt{0x4F} \cdot \mathtt{0x4E} = \mathtt{0xD7}`$; the stage-0 inverse transform of $`[w_4, 0]`$ on the coset (twiddle $`s_0(\mathtt{0x4E}) = \mathtt{0x4E}`$) gives $`c_1 = \mathtt{0xD7}`$, $`c_0 = \mathtt{0xD7} \oplus \mathtt{0x4E} \cdot \mathtt{0xD7} = \mathtt{0x0A}`$, so $`F_2(0) = \mathtt{0x0A}`$.
- *Recovery:* $`\frac{R(\omega_0)}{L'(0)} \cdot C_2^{-2} \cdot F_2(0) = \mathtt{0x4E} \cdot \mathtt{0xD7} \cdot \mathtt{0x0A} = \mathtt{0x01} = D_0`$, exactly, whereas the wrong exponent gives $`\mathtt{0x4E} \cdot \mathtt{0xD6} \cdot \mathtt{0x0A} = \mathtt{0xD7}`$. Block `1` has $`C_1 = s_1(v_1) = 1`$, which would hide an exponent error completely.

**Boundary case $`e_0 = K = T`$.** When every source of a power-of-two block is lost, $`L = s_t = \bar{X}_T`$ has degree $`T`$, $`L'(\omega_\ell) = 1`$, and $`L(\omega_r) = s_t(\omega_r)`$. The monic $`R`$ needs $`T + 1`$ novel coefficients ($`R[T] = 1`$): evaluating $`R`$ on a coset $`\gamma \oplus V_t`$ folds $`R[0] \mathrel{\oplus}= R[T]\, s_t(\gamma)`$ into a size-$`T`$ transform, the derivative folds $`R'[0] \mathrel{\oplus}= R[T]`$, and products of monic factors with $`d_a + d_b = T`$ stay in size $`T`$ because $`s_t(V_t) = \{0\}`$.

**Corollary 4.2a (Known-zero late join).** *If no systematic packet is received ($`S_0 = \varnothing`$, $`e_0 = K`$), the systematic term vanishes identically — $`z \equiv 0`$, hence $`Z \equiv 0`$ and $`Z' \equiv 0`$ — because the only known points of $`V_t`$ are the shortened slots, where $`P = 0`$. Decoding a late-joining receiver therefore needs no Block-0 inverse transform at all, for every $`K \le T`$ including non-powers of two; the shortened slots act as $`T - K`$ free known-zero survivors.* $`\blacksquare`$

### 4.4 Decoding Regimes and Dispatch

The decoder reports one of six regimes: **zero loss**, **Regime A-direct**, **Regime A-residual**, **Regime B (dense)**, **Regime C (sparse)**, and **Regime B+C (hybrid)**. Zero loss returns before any repair processing. For $`e_0 \ge 1`$ the decoder sorts the $`r`$ retained repairs ($`O(r \log r)`$, which is $`O(e_0 \log e_0)`$ when $`r = e_0`$), selects $`e_0`$ of them, classifies the touched aligned repair blocks into $`D`$ dense blocks and $`k_s`$ sparse points, and only then dispatches. Three thresholds govern dispatch: $`\tau_{\mathrm{direct}}`$, $`\tau_{\mathrm{residual}}`$, and the sparse-direct cutoff $`\tau_{\mathrm{sp}}`$ (default `32`).

```mermaid
flowchart TD
    Start["Decode with e_0 lost sources"] --> Z{"e_0 == 0?"}
    Z -->|"Yes"| R0["Zero loss: copy survivors"]
    Z -->|"No"| Cls["Sort retained repairs, select e_0, classify blocks into D dense blocks and k_s sparse points"]
    Cls --> Dir{"1 <= e_0 <= tau_direct?"}
    Dir -->|"Yes"| R1["Regime A-direct: tiled Cauchy product"]
    Dir -->|"No"| CB1{"Complete single block and automatic residual threshold?"}
    CB1 -->|"Yes"| R2["Regime B: complete-block shortcut, 1 inverse + 1 forward transform"]
    CB1 -->|"No"| Res{"tau_residual > tau_direct, e_0 <= tau_residual, at most 2 blocks?"}
    Res -->|"Yes"| R3["Regime A-residual (when reached): forward residual subtraction"]
    Res -->|"No"| CB2{"Complete single block?"}
    CB2 -->|"Yes"| R2
    CB2 -->|"No"| Part["Dispatch on computed D and k_s"]
    Part -->|"D >= 1, k_s = 0"| R4["Regime B: dense swap-ratio"]
    Part -->|"D = 0, k_s > 0"| R5["Regime C: direct Cauchy if min(k_s, e_0) <= tau_sp, else sparse subproduct tree"]
    Part -->|"D >= 1, k_s > 0"| R6["Regime B+C: dense cosets plus sparse terms"]
```

A block is *complete* when $`e_0 = K = T`$, a single block is touched, and it is classified dense. Regime A-direct is tested first, so for example $`K = T = 2`$ with both repairs in one block reports Regime A-direct unless $`\tau_{\mathrm{direct}}`$ is lowered.

1. **Regime A-direct ($`1 \le e_0 \le \tau_{\mathrm{direct}}`$).** Evaluate form 2 of Theorem 4.2 directly: batch-invert the Cauchy denominators and apply one tiled $`e_0 \times (\text{known})`$ Cauchy matrix product.
2. **Regime A-residual (when reached: $`\tau_{\mathrm{direct}} \lt e_0 \le \tau_{\mathrm{residual}}`$, at most 2 touched blocks).** Interpolate the survivors with one base-tier inverse transform (skipped when no source survived), evaluate $`P_{\mathrm{known}}`$ at the repair points, and solve form 3 of Theorem 4.2. For $`\mathbb{F}_{2^8}`$ and $`\mathbb{F}_{2^{16}}`$ with $`e_0 \le 256`$, the scaled inverse Cauchy matrix is constructed directly from discrete logarithms modulo `255` or `65,535`, using symmetric within-set difference sums; the resulting matrix is generally nonsymmetric because its row and column factors differ. Otherwise the Cauchy weights are computed with an $`O(e_0 \log^2 e_0)`$ subproduct tree. The default $`\tau_{\mathrm{residual}}`$ scales as $`4\lfloor \sqrt{K} \rfloor`$ (or $`3\lfloor \sqrt{K} \rfloor`$ on non-GFNI vector hardware for $`K \le 1024`$), clamped to $`[32, 1024]`$ and capped at $`K`$.
3. **Regime B ($`D \ge 1`$, $`k_s = 0`$).** Common Block-0 transforms ($`O(T \log T)`$), one pruned or full inverse transform per dense block (each at most $`O(T \log T)`$), and dense accumulation across the payload width. The *complete-block shortcut*, when reached, recovers all $`K`$ packets with one inverse transform on the repair coset and one forward transform on $`V_t`$, with no locators and no derivatives.
4. **Regimes C and B+C ($`k_s \gt 0`$).**
   - *Block classification.* In order: an explicitly configured dense-count threshold; the complete-block rule; for $`T \le 256`$, a count threshold $`\max(4, \lfloor t/2 \rfloor)`$ or a full block; otherwise a modeled partition search (falling back to a threshold $`\max(8, T \gg 5)`$ if scratch is unavailable).
   - *Modeled partition search.* At identical occupancy, uniformly scattered repairs cost about `5.12x` more radix-2 pairs per block than a prefix-packed set (`349,485.6` expected versus `68,299` at $`T = 65{,}536`$, $`m = 650`$; maximally spread, `368,630 = 5.40x`). Exact occupied-subtree counts feed the search: difference histograms and per-block stage scans cost $`O(e_0 + Bt)`$ ($`t \le 24`$), sorting the $`B`$ touched blocks costs $`O(B \log B)`$, and the finish recursion and candidate partitions (including ordered prefixes) are priced. Dense blocks receive weight $`C_b^{-2}`$ (Theorem 4.2(5)); sparse repairs receive the full weight $`w_r = P(\omega_r) L(\omega_r) / (s_t(\omega_r) R'(\omega_r))`$ with the full $`R'`$ across both sets, so the hybrid sums cleanly.
   - *Sparse accumulation.* If $`\min(k_s, e_0) \le \tau_{\mathrm{sp}}`$, sparse contributions are accumulated by a direct tiled Cauchy product. Otherwise build the subproduct tree of $`A_{\mathrm{sp}}(x) = \prod_{r \in R_{\mathrm{sparse}}} (x \oplus \omega_r)`$ (reusing the repair-locator tree when there are no dense blocks), cache the transforms of the two children at every node, emit leaves of size $`d \le 8`$ directly as $`N_j = \bigoplus_i [\bar{X}_j]\big(A_I / (x \oplus \omega_{r_i})\big)\, w_i`$ (about $`8\times`$ fewer internal merges than leaves of size 1), and merge

```math
\bigoplus_{r \in R_{\mathrm{sparse}}} \frac{w_r}{x \oplus \omega_r} = \frac{N_{\mathrm{sp}}(x)}{A_{\mathrm{sp}}(x)}, \qquad N_{\mathrm{node}} = N_L A_R \oplus N_R A_L \quad (\deg N_{\mathrm{node}} < k_L + k_R).
```

The merge costs $`O(k_s \log^2 k_s)`$ per lane, and a copy-free recursion keeps its internal peak below $`3\,\mathrm{next\_pow2}(k_s)`$ rows per plane. Zero-pad $`N_{\mathrm{sp}}`$ to $`T`$ coefficients, evaluate it at the lost positions with an output-pruned transform, combine $`N_{\mathrm{sp}}/A_{\mathrm{sp}}`$ with any existing contribution, and apply $`R/L'`$. In pure Regime C with no survivor term, $`A_{\mathrm{sp}} = R`$, so the result simplifies to $`N_{\mathrm{sp}}/L'`$.

Loss percentage is not itself a dispatch rule. In the recorded single-core cells at $`S = 1408`$ B: $`K = 64`$ selected A-direct at 5% ($`e_0 = 1`$) and A-residual at 50% ($`e_0 = 32`$); $`K \in \{1024, 4096\}`$ selected A-residual at 5% and B at 50%; $`K \ge 16{,}384`$ selected B at both 5% and 50%; and every recorded 99% row selected pure C (avoiding a modeled `27.7 GB` of XOR traffic at $`K = 65{,}536`$). Experiment 4 (§6.1) calibrates the crossovers. §4.7 refines the dense branch for repairs spread over several 65,536-coordinate epochs and for a few sparse repairs beside dense blocks.

---

[← Ch. 2: Additive FFT Calculus](02-additive-fft-calculus.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4: Locators & Epoch Rebase →](04-mode1-locators-and-epochs.md)
