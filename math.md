# Mathematical & Algorithmic Foundations of Serval

This document develops the **first-principles mathematics behind Serval**: the finite-field tower, the additive FFTs built on it, the two erasure codes (a horizon-free exact-MDS block fountain and a zero-delay causal sliding-window code), complete proofs, worked hexadecimal examples, cost models, and the empirical calibration results that fix the algorithmic crossovers. Serval builds on the finite-field tower architecture of Cheetah-RS ([Taylor, `catid/cheetah`](#ref-cheetah)).

> **Implementation mapping.** This document is deliberately free of source-code identifiers. The exact correspondence between every theorem, equation, and algorithm here and the C++ sources, public API names, wire structures, kernels, and tests lives in **[code_math.md](code_math.md)**, organized by the section numbers of this document.

- **Mode 1 — Exact-MDS horizon-free block fountain.** Any source block size $`1 \le K \le 2^{24} - 1 = 16{,}777{,}215`$ and any payload length $`S \ge 1`$ byte; **zero extra-packet overhead ($`\epsilon = 0`$)** across the full $`2^{32}`$-point coordinate horizon (at least $`2^{32} - 2^{24} = 4{,}278{,}190{,}080`$ distinct repairs for every valid $`K`$); zero-shuffle lazy escalation through $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$; online streaming setup; $`O(T + B \log B)`$ evaluation of any aligned repair coset of size $`B`$; an additive epoch rebase that keeps repair generation in $`\mathbb{F}_{2^{16}}`$ arithmetic across the entire horizon; and horizon-free Swap-Ratio decoding whose memory never depends on the largest received coordinate.
- **Mode 2 — Zero-delay causal sliding-window code.** Continuous streams over a causal window $`16 \le W \le 16{,}384`$; repairs are emitted on demand with no block buffering; masked Cauchy parity equations are evaluated through origin-translated subspace transforms whose unshifted chunk IFFTs use only $`\mathbb{F}_{2^8}`$ twiddles; keyed-permutation parity cosets; and a three-stage causal decoder with a two-sided coset-compressed Cauchy burst solver.

> **Why is Serval both exact and fast?** Mode 1's zero-overhead guarantee is the polynomial root bound: $`T`$ distinct evaluations determine a polynomial of degree $`< T`$ (§1.2). Speed, the $`2^{32}`$ horizon, and shuffle-free tier escalation come from the **iterated Artin–Schreier tower** $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ with a unit-normalized 32-dimensional evaluation basis built from the 8-dimensional Cantor basis. Unit normalization ($`\rho_j = s'_j \equiv 1`$ at every stage) makes formal derivatives multiplication-free, collapses the upper stages of unshifted transforms into $`\mathbb{F}_{2^8}`$ and $`\mathbb{F}_{2^{16}}`$ arithmetic, and makes byte planes decouple exactly.

> **Lineage.** The field polynomials ($`\mathtt{0x11B}`$, $`\alpha = \mathtt{0x20}`$, $`\beta = \mathtt{0x2000}`$), the byte and element packing orders, the Cantor-8 basis, the vanishing polynomials, and the subfield-collapsed tower transform conventions ($`\Phi_{16}`$, $`\Phi_{32}`$ of §3.2) coincide with Cheetah-RS bit for bit.

---

## Table of Contents

1. [Rateless and Causal Erasure Coding from First Principles](#1-rateless-and-causal-erasure-coding-from-first-principles)
2. [The 32-Dimensional Iterated Artin–Schreier Tower](#2-the-32-dimensional-iterated-artinschreier-tower)
3. [Subfield-Collapsed Additive FFTs and Zero-Multiply Calculus](#3-subfield-collapsed-additive-ffts-and-zero-multiply-calculus)
4. [Mode 1: Exact-MDS Horizon-Free Block Fountain](#4-mode-1-exact-mds-horizon-free-block-fountain)
5. [Mode 2: Zero-Delay Causal Sliding-Window Coding](#5-mode-2-zero-delay-causal-sliding-window-coding)
6. [Empirical Calibration and Optimization Ledger](#6-empirical-calibration-and-optimization-ledger)
7. [Primary Literature and References](#7-primary-literature-and-references)
8. [Implementation Mapping](#8-implementation-mapping)

---

## Notation and Conventions

| Symbol | Meaning |
| :--- | :--- |
| $`\mathbb{F}_{2^b}`$ | Binary field of extension degree $`b \in \{8, 16, 32\}`$ and cardinality $`2^b`$. Characteristic 2: $`a + b = a - b = a \oplus b`$. |
| $`K, S`$ | Mode 1 source packet count ($`1 \le K \le 2^{24} - 1`$) and payload length in bytes ($`S \ge 1`$). |
| $`T = 2^t`$ | Mode 1 transform size, $`T = \mathrm{next\_pow2}(K)`$, $`K \le T \le 2^{24}`$. Shortened slots $`m \in [K, T)`$ carry the known value $`0`$. |
| $`L`$ | Quarter-plane length $`L = \lceil S/4 \rceil`$ bytes. Byte-plane counts are written $`n_p \in \{2, 4\}`$. |
| $`v_0, \dots, v_{31}`$ | Ordered $`\mathbb{F}_2`$-basis of $`\mathbb{F}_{2^{32}}`$ (§2.4). $`V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})`$, $`\lvert V_j \rvert = 2^j`$, with $`V_8 = \mathbb{F}_{2^8}`$, $`V_{16} = \mathbb{F}_{2^{16}}`$, $`V_{32} = \mathbb{F}_{2^{32}}`$. |
| $`W_{24} \subset W_{32}`$ | $`W_{24} = V_{24}`$ contains every unshifted single-block transform domain; $`W_{32} = V_{32} = \mathbb{F}_{2^{32}}`$ is the coordinate horizon. |
| $`\omega_i`$ | The $`\mathbb{F}_2`$-linear indexing bijection $`\omega_i = \bigoplus_{j : i_j = 1} v_j`$ from $`[0, 2^{32})`$ onto $`\mathbb{F}_{2^{32}}`$; $`\omega_{i \oplus e} = \omega_i \oplus \omega_e`$. |
| $`s_j(x)`$ | Monic vanishing polynomial of $`V_j`$, $`\deg s_j = 2^j`$, with $`s_j(v_j) = 1`$ for $`j < 32`$ and $`s'_j \equiv 1`$ (Theorem 2.1). |
| $`\bar{X}_k(x)`$ | Lin–Chung–Han novel basis polynomial $`\bar{X}_k = \prod_{j : k_j = 1} s_j`$, of degree $`k`$. |
| $`S_0, L_0, e_0`$ | Mode 1 surviving systematic indices, lost systematic indices, and $`e_0 = \lvert L_0 \rvert`$. |
| $`R_{\mathrm{set}}`$ | The $`e_0`$ selected repair coordinate indices, all in $`[T, 2^{32})`$. |
| $`L(x), R(x)`$ | Erasure locator $`\prod_{\ell \in L_0} (x \oplus \omega_\ell)`$ and repair locator $`\prod_{r \in R_{\mathrm{set}}} (x \oplus \omega_r)`$. |
| $`U_b`$ | Translation operator $`(U_b f)(x) = f(x \oplus b)`$ on polynomials (§4.6). |
| $`W, G, B_p`$ | Mode 2 window width, chunk size $`G = 2^g`$ ($`16 \le G \le 256`$), parity micro-coset size $`B_p = 2^p`$ ($`p = 4`$). |
| Conventions | Empty sums are $`0`$ and empty products are $`1`$. $`k_j`$ denotes bit $`j`$ of the integer $`k`$. "xor" on integers is bitwise. |

---

## 1. Rateless and Causal Erasure Coding from First Principles

### 1.1 Three Paradigms: Fixed-Rate, Rateless Fountain, Causal Streaming

A sender transmits equal-length $`S`$-byte packets $`D_0, D_1, \dots`$ over an erasure channel (bursty wireless loss, UDP/QUIC congestion, satellite fades, receivers that join late). Three coding paradigms serve different needs:

| Paradigm | Representative codecs | Block latency | Redundancy horizon | Failure probability with exactly $`K`$ packets | Typical workload |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Fixed-rate MDS | Cheetah, Leopard, ISA-L (with an MDS generator, e.g. Cauchy) | Full block | Fixed $`R`$, chosen up front | $`0`$ (MDS) | Storage stripes with known redundancy |
| Probabilistic rateless fountain | Wirehair V1/V2, RaptorQ (RFC 6330) | Full block | $`2^{24}`$ ESIs (RaptorQ), $`2^{32}`$ (Wirehair) | Nonzero under random repair loss | Broadcast under very heavy scattered loss |
| Exact-MDS algebraic fountain (Serval Mode 1) | Serval | Online or block | Full $`2^{32}`$ coordinates | $`0`$, proven (§1.2) | File delivery over time, multicast, NACK repair, bulk sync |
| Zero-delay causal sliding window (Serval Mode 2) | Serval, Siamese, CauchyCaterpillar, SWiF codec, and the sliding-window RLC schemes of RFC 8681 | Zero (per-packet emission) | Unbounded stream, window $`W \le 16{,}384`$ | Rank-dependent (§5) | Real-time media, interactive traffic |

For Mode 2, an unmasked common-support Cauchy block is MDS when the selected repair coordinates are pairwise distinct, the source coordinates are pairwise distinct, and the two sets are disjoint; a masked system with full column rank over the parity field recovers all of its unknowns, and full column rank is also necessary when the unknowns are unrestricted field symbols (§5.5). Byte-valued unknowns lie in a subfield and can occasionally be determined by fewer equations.

### 1.2 Polynomial Evaluation and the Exact-MDS Rateless Guarantee

A classical $`(N, K)`$ Reed–Solomon code ([Reed & Solomon, 1960](#ref-rs1960)) fixes $`N`$ distinct points $`\xi_0, \dots, \xi_{N-1}`$ of a field $`\mathbb{F}`$ with $`\lvert \mathbb{F} \rvert \ge N`$, interpolates the unique $`P \in \mathbb{F}[x]_{<K}`$ with $`P(\xi_k) = D_k`$, and transmits evaluations of $`P`$.

**Mode 1 code polynomial.** Let $`T = \mathrm{next\_pow2}(K)`$. The code polynomial $`P \in \mathbb{F}_{2^{32}}[x]`$ is the unique polynomial of degree $`< T`$ with

```math
P(\omega_k) = D_k \quad (0 \le k < K), \qquad P(\omega_m) = 0 \quad (K \le m < T).
```

Source packet $`k`$ is $`D_k`$ itself; repair ordinal $`r \ge 0`$ is the evaluation $`P(\omega_{T+r})`$, so repairs occupy coordinate indices $`[T, 2^{32})`$, which never meet the shortened set $`[K, T)`$.

**Theorem 1.1 (Shortened Exact-MDS Factorization).** *Let $`G = \{\omega_K, \dots, \omega_{T-1}\}`$ and $`D_G(x) = \prod_{g \in G} (x \oplus g)`$. Then:*

1. *$`P(x) = D_G(x)\, F_0(x)`$ for a unique $`F_0`$ of degree $`< K`$, so on each unrestricted field lane Mode 1 is the ambient generalized Reed–Solomon code of dimension $`K`$ with column multipliers $`D_G(x_i)`$. Restricting messages to byte-plane values selects a subset of its codewords and preserves recovery from any $`K`$ valid packets.*
2. *$`D_G`$ is a product of exactly $`\mathrm{popcount}(T - K) \le t`$ affine linearized factors: writing $`[K, T)`$ as a disjoint union of aligned dyadic blocks $`[c, c + 2^j)`$,*

```math
D_G(x) = \prod_{\text{blocks } [c,\, c + 2^j)} \big( s_j(x) \oplus s_j(\omega_c) \big).
```

3. *Any $`K`$ distinct valid packets — sources in $`[0, K)`$ and repairs anywhere in $`[T, 2^{32})`$ — determine $`D_0, \dots, D_{K-1}`$ uniquely. The failure probability with exactly $`K`$ packets is $`0`$.*

**Proof.** (1) $`P`$ vanishes on the $`T - K`$ distinct points of $`G`$, so $`D_G \mid P`$ and $`\deg F_0 = \deg P - (T - K) < K`$. (2) An aligned block $`\{\omega_i : c \le i < c + 2^j\}`$ equals $`\omega_c \oplus V_j`$ because $`\omega`$ is $`\mathbb{F}_2`$-linear and $`c`$ is a multiple of $`2^j`$. Its monic vanishing polynomial is $`s_j(x \oplus \omega_c) = s_j(x) \oplus s_j(\omega_c)`$ by linearity of $`s_j`$ (Theorem 2.1). The aligned decomposition of $`[K, T)`$ has one block per set bit of $`T - K`$. (3) The received indices avoid $`[K, T)`$, and $`\omega`$ is injective, so $`D_G(x_i) \ne 0`$ at every received point $`x_i`$. The $`K`$ received values $`P(x_i) = D_G(x_i) F_0(x_i)`$ therefore determine $`F_0(x_i)`$ at $`K`$ distinct points. A nonzero polynomial of degree $`< K`$ has fewer than $`K`$ roots, so $`F_0`$, and hence $`P`$ and every $`D_k = P(\omega_k)`$, is unique. ■

The same argument shows that the systematic values alone, the repairs alone, or any mixture suffice; no rank deficiency is possible. Recorded Monte Carlo cohorts (`0 / 10,000` failures at $`K \in \{64, 1024\}`$, $`S = 1408`$ B, $`50\%`$ loss) are implementation checks of this theorem, not evidence for it.

Serval's two modes require four algebraic capabilities simultaneously:

1. **A large field without a small-loss tax.** Billions of repairs need $`\lvert \mathbb{F} \rvert = 2^{32}`$, yet blocks whose coordinates fit in $`\mathbb{F}_{2^8}`$ or $`\mathbb{F}_{2^{16}}`$ must not pay for 32-bit arithmetic or byte shuffling (Theorem 4.1). Coordinates far into the horizon should still be generated with $`\mathbb{F}_{2^{16}}`$ transforms (Theorem 4.4).
2. **Sub-quadratic evaluation of aligned repair ranges.** An aligned coset of $`B`$ repairs at index $`10^9`$ must not touch the coordinates below it; the subtree-skipping transform of §3.4 costs $`O(T + B \log B)`$.
3. **Horizon-independent decoding.** Classical LCH erasure decoders ([Chen et al., 2026](#ref-it2026)) work over a fixed code length $`N`$; embedding arbitrary received coordinates in an unreindexed fixed-length transform forces $`N`$ to cover the largest received index. Theorem 4.2 decodes any $`K`$ packets from anywhere in $`[0, 2^{32})`$ with memory independent of the coordinates received.
4. **Zero-delay causal protection.** Theorem 5.1 decomposes a sliding window into dyadic chunks whose unshifted transforms use only $`\mathbb{F}_{2^8}`$ twiddles while repairs are emitted on every arrival.

### 1.3 Block Setup, Per-Repair Work, and Measured Crossovers

RaptorQ ([RFC 6330](#ref-rfc6330)) and Wirehair ([Taylor, Wirehair](#ref-wirehair)) use inactivation-decoding precodes: RaptorQ combines binary LDPC constraints with dense HDPC constraints over $`\mathbb{F}_{256}`$, and Wirehair combines binary peeling and mixing rows with a small $`\mathbb{F}_{256}`$ heavy submatrix. Once the intermediate symbols exist, a degree-$`d`$ repair costs $`O(d)`$ symbol operations ($`O(dS)`$ byte work); block preprocessing cost depends on the codec and solver. The comparison with Serval's algebraic transforms is a genuine engineering trade-off:

1. **Exactness.** Receiving all $`K`$ systematic symbols never fails for any systematic code, but under random repair loss probabilistic fountains fail with nonzero probability at exactly $`K`$ symbols. RFC 6330 §5.8 requires a decoding failure probability of at most $`10^{-2}`$ when $`K'`$ symbols with independently and uniformly chosen ESIs are received, for each supported $`K'`$ of its Table 2; the recorded 2026-12-09 runs observed $`0.43\%`$ ($`K = 64`$) and $`0.51\%`$ ($`K = 1024`$) for RaptorQ, at most $`+1`$ extra symbol for Wirehair V2, and maximum overheads of $`+6`$ and $`+109`$ for Wirehair V1. Serval Mode 1 fails with probability $`0`$ (Theorem 1.1).
2. **Ceilings.** RFC 6330 caps $`K \le 56{,}403`$ and ESIs below $`2^{24}`$; Wirehair supports $`2 \le K \le 64{,}000`$. Serval supports $`1 \le K \le 2^{24} - 1`$ (about $`262\times`$ larger blocks) and $`2^{32}`$ coordinates.
3. **Setup latency and mid-loss rates.** In the recorded runs, Wirehair V1/V2 setup took $`35.295 / 36.702`$ ms at $`K = 1024`$, $`S = 64`$ KiB and $`101.8 / 88.6`$ ms at $`K = 50{,}000`$, $`S = 1408`$ B; RaptorQ's setup figure measures encoding-plan generation ($`0.684`$ ms at $`K = 1024`$ with its actual $`65{,}528`$-byte symbol; $`94.2`$ ms at $`K = 50{,}000`$). Serval's setup is an incremental transform (§4.2). At $`K = 1024`$, $`S = 1408`$ B on one AVX-512+GFNI core, the recorded pre-final-sweep Serval rates were $`12.29 / 4.26`$ GB/s (encode/decode) at $`5\%`$ loss and $`6.97 / 2.69`$ GB/s at $`50\%`$ loss. On some large-block single-core $`50\%`$ decode cells Wirehair V2 was ahead in that campaign (for example $`K = 4096`$: Serval $`1.3501`$ vs. Wirehair V2 $`1.9463`$ GB/s).
4. **The 99% scattered-loss boundary.** With independent $`99\%`$ loss, collecting $`K`$ packets takes about $`100K`$ transmissions, so the received repairs span roughly $`99K/T`$ disjoint aligned blocks at about $`1\%`$ density each. A sparse binary code evaluates each scattered repair independently in $`O(\bar d)`$ row operations regardless of the span, whereas algebraic decoding must merge contributions across all touched blocks ($`O(k_s \log^2 k_s)`$ polynomial arithmetic for $`k_s`$ sparse repairs, §4.4). In the recorded comparison at $`K = 4096`$, $`S = 1408`$ B, $`99\%`$ loss, Serval ran at $`0.1072 / 0.1757`$ GB/s against Wirehair V1's $`2.2221 / 1.2300`$ GB/s (about $`20.7\times`$ encode, $`7.0\times`$ decode); at $`K = 50{,}000`$ the ratios were about $`29.4\times`$ and $`6.5\times`$. This boundary is algebraic and is stated as such.

Exact data sources for every figure in this section are listed in [code_math.md §1](code_math.md#1-rateless-and-causal-erasure-coding).

---

## 2. The 32-Dimensional Iterated Artin–Schreier Tower

In a characteristic-2 field $`\mathbb{F}_{2^b}`$:

- addition and subtraction coincide with bitwise XOR, $`a + b = a - b = a \oplus b`$, and $`a \oplus a = 0`$;
- the Freshman's Dream holds: $`(a \oplus b)^{2^k} = a^{2^k} \oplus b^{2^k}`$ for every $`k \ge 0`$;
- the Frobenius map $`\phi_k(x) = x^{2^k}`$ is a field automorphism, both $`\mathbb{F}_2`$-linear and multiplicative.

Serval uses the three-tier tower $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ of Cheetah-RS and extends its unit-normalized evaluation basis from 24 to all 32 dimensions, which provides the full $`2^{32}`$ coordinate horizon.

```mermaid
flowchart BT
    F2["GF(2) = {0, 1}"]
    F4["GF(4) = {0x00, 0x01, 0xBC, 0xBD}"]
    F8["Tier 1: GF(2^8) = GF(2)[x] / (0x11B), 1 byte, 0.50 mul/B/stage"]
    F16["Tier 2: GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20), 2 bytes, 0.75 mul/B/stage"]
    F32["Tier 3: GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000), 4 bytes, 1.125 mul/B/stage"]
    F2 -->|"degree 2"| F4
    F4 -->|"degree 4"| F8
    F8 -->|"alpha = 0x20, Tr(alpha) = 1"| F16
    F16 -->|"beta = 0x2000 = alpha u"| F32
```

### 2.1 Tier 1: The Base Field, Its F4 Subfield, and the Cantor-8 Basis

The base field is the AES field

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x + 1) \qquad (\text{hex } \mathtt{0x11B}).
```

- **Primitive element.** $`g = \mathtt{0x03}`$ has multiplicative order $`255 = 3 \cdot 5 \cdot 17`$.
- **The subfield $`\mathbb{F}_4`$.** $`\mathbb{F}_4 = \{\mathtt{0x00}, \mathtt{0x01}, \zeta_4, \zeta_4^2\}`$ with $`\zeta_4 = \mathtt{0xBC} = g^{170}`$, $`\zeta_4^2 = \mathtt{0xBD} = g^{85}`$, $`\zeta_4^2 \oplus \zeta_4 \oplus 1 = 0`$, and $`\zeta_4^3 = 1`$.
- **Absolute trace.** $`\mathrm{Tr}(a) = \bigoplus_{r=0}^{7} a^{2^r} \in \{0, 1\}`$. Because $`\mathrm{Tr}(a^2 \oplus a) = 0`$, the trace splits $`\mathbb{F}_{2^8}`$ into the 128-element Artin–Schreier image $`H_0 = \ker \mathrm{Tr}`$ and its coset $`H_1`$. The smallest nonzero trace-1 element is $`\alpha = x^5 = \mathtt{0x20}`$.
- **Cantor-8 basis** ([Cantor, 1989](#ref-cantor1989)). Solving $`e_0 = 1`$ and $`e_k^2 \oplus e_k = e_{k-1}`$ for $`k = 1, \dots, 7`$ gives

```math
\mathrm{cb}_8 = [\, \mathtt{0x01}, \mathtt{0xBC}, \mathtt{0x5C}, \mathtt{0x0C}, \mathtt{0xAE}, \mathtt{0x5A}, \mathtt{0x0E}, \mathtt{0x84} \,],
```

with $`e_1 = \zeta_4`$, $`\mathrm{span}_{\mathbb{F}_2}(e_0, \dots, e_6) = H_0`$, and $`\mathrm{Tr}(e_7) = 1`$.
- **Constant multiplication is an $`8 \times 8`$ bit matrix.** For fixed $`c`$, the map $`x \mapsto c x`$ is $`\mathbb{F}_2`$-linear; its matrix has column $`k`$ equal to the bits of $`c \cdot x^k`$. Hardware affine-transform instructions apply such matrices to whole vectors of bytes; the bit and byte orientation used, with golden matrices, is recorded in [code_math.md §2](code_math.md#2-tower-arithmetic).

### 2.2 Tier 2: The Quadratic Extension with Alpha = 0x20

Because $`\mathrm{Tr}(\mathtt{0x20}) = 1`$, the polynomial $`u^2 + u + \alpha`$ has no root in $`\mathbb{F}_{2^8}`$ (a root $`r`$ would give $`0 = \mathrm{Tr}(r^2 \oplus r) = \mathrm{Tr}(\alpha) = 1`$). Hence

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \mathtt{0x20}), \qquad a = a_0 + a_1 u \;\longleftrightarrow\; a_0 + 2^8 a_1 .
```

- **Embedding.** $`\mathbb{F}_{2^8}`$ is the set $`a_1 = 0`$, with no bit permutation.
- **Generator.** The smallest primitive element $`\ge 256`$ (order $`65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257`$) is $`g_{16} = \mathtt{0x0108} = \mathtt{0x08} + u`$; its discrete logarithm and exponential tables back all scalar $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ arithmetic.
- **Frobenius, trace, norm, inverse.** Iterating $`u^2 = u \oplus \alpha`$ eight times gives $`u^{2^8} = u \oplus \mathrm{Tr}(\alpha) = u \oplus 1`$, so on $`\mathbb{F}_{2^{16}}`$

```math
\phi_8(a_0 + a_1 u) = (a_0 \oplus a_1) + a_1 u, \qquad \mathrm{Tr}_{16/8}(a) = a_1, \qquad \mathrm{Tr}_{16/2}(a) = \mathrm{Tr}(a_1),
```

```math
N_{16/8}(a) = a\,\phi_8(a) = a_0(a_0 \oplus a_1) \oplus \alpha a_1^2 \in \mathbb{F}_{2^8}, \qquad a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)} \quad (a \ne 0).
```

- **Pre-folded three-multiply Karatsuba.** For a constant twiddle $`w = w_0 + w_1 u`$, precompute $`(K_0, K_1, K_2) = (w_0, \alpha w_1, w_0 \oplus w_1)`$. Then

```math
p_0 = a_0 K_0, \qquad p_1 = a_1 K_1, \qquad p_2 = (a_0 \oplus a_1) K_2, \qquad a w = (p_0 \oplus p_1) + (p_0 \oplus p_2)\, u .
```

A general constant product costs 3 base-field multiplies and 3 XORs — $`3/4 = 0.75`$ base-field multiplies per processed byte per radix-2 stage (generic twiddles). A subfield twiddle ($`w_1 = 0`$) decouples into $`(a_0 K_0, a_1 K_0)`$: 2 multiplies, $`0.50`$ per byte. Since $`\alpha \notin \{0, 1\}`$, the conditions $`w_1 = 1`$ and $`K_1 = 1`$ are mutually exclusive; the zero and unit patterns of $`w_0`$, $`w_1`$, $`K_1 = \alpha w_1`$, and $`K_2 = w_0 \oplus w_1`$ partition $`\mathbb{F}_{2^{16}}`$ into 14 special twiddle classes plus the general class (enumerated in [code_math.md §2](code_math.md#2-tower-arithmetic)).

**Worked example ($`\mathbb{F}_{2^{16}}`$ Karatsuba and inverse).** Let $`a = \mathtt{0x8357} = \mathtt{0x57} + \mathtt{0x83}\,u`$ and $`w = \mathtt{0xA431}`$.

1. $`K_0 = \mathtt{0x31}`$, $`K_1 = \mathtt{0x20} \cdot \mathtt{0xA4} = \mathtt{0x47}`$, $`K_2 = \mathtt{0x31} \oplus \mathtt{0xA4} = \mathtt{0x95}`$.
2. $`p_0 = \mathtt{0x5E}`$, $`p_1 = \mathtt{0x29}`$, $`p_2 = \mathtt{0xD4} \cdot \mathtt{0x95} = \mathtt{0x7F}`$, so $`a w = (\mathtt{0x5E} \oplus \mathtt{0x29}) + (\mathtt{0x5E} \oplus \mathtt{0x7F})\,u = \mathtt{0x2177}`$.
3. $`\phi_8(a) = \mathtt{0x83D4}`$, $`N_{16/8}(a) = \mathtt{0x02}`$, $`N^{-1} = \mathtt{0x8D}`$, and $`a^{-1} = \mathtt{0xCC6A}`$; indeed $`\mathtt{0x8357} \cdot \mathtt{0xCC6A} = \mathtt{0x0001}`$.

### 2.3 Tier 3: The Iterated Extension with Beta = 0x2000

Set $`\beta = \alpha u = \mathtt{0x2000}`$. Then $`\mathrm{Tr}_{16/2}(\beta) = \mathrm{Tr}(\alpha) = 1`$, so $`v^2 + v + \beta`$ is irreducible over $`\mathbb{F}_{2^{16}}`$ and

```math
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \mathtt{0x2000}), \qquad A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u)\, v \;\longleftrightarrow\; A_0 + 2^{16} A_1 .
```

- **Sparse Frobenius.** Expanding $`\delta(\beta) = \bigoplus_{r=0}^{7} (\alpha u)^{2^r}`$ gives $`\delta(\beta) = u`$ for $`\alpha = \mathtt{0x20}`$, hence

```math
\phi_8(v) = v \oplus u, \qquad \phi_{16}(v) = v \oplus 1, \qquad \phi_8(b_0, b_1, b_2, b_3) = (b_0 \oplus b_1 \oplus \alpha b_3,\; b_1 \oplus b_2,\; b_2 \oplus b_3,\; b_3),
```

and $`\phi_{16}(A_0 + A_1 v) = (A_0 \oplus A_1) + A_1 v`$.
- **Recursive norm inverse.**

```math
N_{32/16}(A) = A\,\phi_{16}(A) = A_0(A_0 \oplus A_1) \oplus \beta A_1^2 \in \mathbb{F}_{2^{16}}, \qquad A^{-1} = \frac{\phi_{16}(A)}{N_{32/16}(A)} \quad (A \ne 0).
```

Inversion descends $`\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$ and needs no table indexed by a full $`\mathbb{F}_{2^{32}}`$ element.
- **Two-level pre-folded Karatsuba.** For a constant $`W = W_0 + W_1 v`$, pre-folding the three $`\mathbb{F}_{2^{16}}`$ constants $`W_0`$, $`\beta W_1`$, $`W_0 \oplus W_1`$ yields nine base-field constants, so a general constant product costs 9 base-field multiplies — $`9/8 = 1.125`$ per processed byte per radix-2 stage for a generic twiddle.
- **Three-logarithm scalar multiplication.** For scalar (non-payload) arithmetic, write $`A B`$ with the three $`\mathbb{F}_{2^{16}}`$ limb products

```math
p = A_0 B_0, \qquad q = \beta A_1 B_1 = g_{16}^{\,(\log A_1 + \log B_1 + \log \beta) \bmod 65535}, \qquad r = (A_0 \oplus A_1)(B_0 \oplus B_1),
```

so $`A B = (p \oplus q) + (p \oplus r)\, v`$, with each limb product defined as $`0`$ when an operand is $`0`$. Here $`\log \beta = \log \mathtt{0x2000} = 5{,}445`$. Folding $`\beta`$ into the exponent makes a general product cost three logarithmic limb products instead of up to fifteen nonzero base-field multiplies in the generic two-variable schedule. The unreduced exponent sum can reach $`65{,}534 + 65{,}534 + 5{,}445 = 136{,}513`$, which bounds the size of an exponential table that avoids a modular reduction.

**Worked example ($`\mathbb{F}_{2^{32}}`$ inverse).** Let $`A = \mathtt{0x05128357} = \mathtt{0x8357} + \mathtt{0x0512}\, v`$. Then $`\phi_{16}(A) = \mathtt{0x05128645}`$, $`N_{32/16}(A) = \mathtt{0x8357} \cdot \mathtt{0x8645} \oplus \mathtt{0x2000} \cdot \mathtt{0x0512}^2 = \mathtt{0xEE56}`$, $`N^{-1} = \mathtt{0x8955}`$, and $`A^{-1} = \mathtt{0xC06B0B89}`$; indeed $`\mathtt{0x05128357} \cdot \mathtt{0xC06B0B89} = 1`$.

### 2.4 Theorem 2.1: Transform Subspace, Full Horizon, and Triple Subfield Collapse

Two nested dimensions must be distinguished.

- **Transform subspace $`W_{24}`$.** Every unshifted single-block transform domain $`V_t`$ ($`T = 2^t \le 2^{24}`$) lies in $`W_{24} = V_{24} = \{b_0 + b_1 u + b_2 v\}`$. This bounds $`T \le 2^{24}`$, matching Cheetah-RS's largest transform; the supported source-count limit is $`K \le 2^{24} - 1`$.
- **Coordinate horizon $`W_{32}`$.** To provide $`2^{32}`$ coordinates — at least $`2^{32} - 2^{24} = 4{,}278{,}190{,}080`$ repairs even at $`K = 2^{24} - 1`$ — the basis is extended over all 32 dimensions:

```math
v_j = \mathrm{cb}_8[j], \qquad v_{8+j} = \mathrm{cb}_8[j]\, u, \qquad v_{16+j} = \mathrm{cb}_8[j]\, v, \qquad v_{24+j} = \mathrm{cb}_8[j]\, uv \qquad (0 \le j < 8).
```

In packed form $`v_{8q+j}`$ is $`\mathrm{cb}_8[j]`$ placed in byte $`q`$, so $`\omega_i`$ applies the Cantor-8 map to each byte of $`i`$ independently. Since $`\bigoplus_{j} \mathrm{cb}_8[j] = \mathtt{0x93}`$,

```math
\omega_{\mathtt{0xFFFFFFFF}} = \mathtt{0x93939393}, \qquad \omega_{2^{16}} = \mathtt{0x00010000} = v, \qquad \omega_{2^{24}} = \mathtt{0x01000000} = uv .
```

Define $`s_0(x) = x`$ and $`s_{j+1}(x) = s_j(x)^2 \oplus s_j(x)`$.

**Theorem 2.1 (32-Dimensional Artin–Schreier Vanishing and Triple Subfield Collapse).** *Over the tower with basis $`v_0, \dots, v_{31}`$:*

1. *(Linearity and Lucas expansion.) Each $`s_j`$ is a monic $`\mathbb{F}_2`$-linearized polynomial of degree $`2^j`$ with coefficients in $`\mathbb{F}_2`$:*

```math
s_j(x) = \bigoplus_{\substack{0 \le r \le j \\ r \,\&\, j = r}} x^{2^r} .
```

*In particular $`s_8(x) = x^{2^8} \oplus x`$, $`s_{16}(x) = x^{2^{16}} \oplus x`$, $`s_{24}(x) = x^{2^{24}} \oplus x^{2^{16}} \oplus x^{2^8} \oplus x`$, and $`s_{32}(x) = x^{2^{32}} \oplus x`$ vanishes on $`\mathbb{F}_{2^{32}}`$.*

2. *(Subfield projections and seam composition.) For $`A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u)\, v`$,*

```math
s_8(a_0 + a_1 u) = a_1, \qquad s_{16}(A_0 + A_1 v) = A_1, \qquad s_{24}(A) = b_3,
```

*and for every $`r \ge 0`$,*

```math
s_{8+r} = s_r \circ s_8, \qquad s_{16+r} = s_r \circ s_{16}, \qquad s_{24+r} = s_r \circ s_{24}.
```

3. *(Lower-triangular orthogonality and unit derivatives.) For all $`528`$ pairs $`0 \le k \le j < 32`$, $`s_j(v_k) = \delta_{jk}`$. Hence $`\rho_j = s_j(v_j) = 1`$ for $`0 \le j < 32`$, while $`s'_j(x) \equiv 1`$ and $`s_j(x) = \prod_{z \in V_j} (x \oplus z)`$ hold for $`0 \le j \le 32`$.*

4. *($`\mathbb{F}_4`$ pairing.) For every even stage $`2r`$ ($`0 \le r < 16`$), $`s_{2r}(v_{2r+1}) = \zeta_4 = \mathtt{0xBC}`$.*

**Proof.**

1. Induction: squaring shifts $`x^{2^r} \mapsto x^{2^{r+1}}`$, so the coefficients satisfy Pascal's rule, and Lucas's theorem gives $`\binom{j}{r} \equiv 1 \pmod 2`$ iff $`r \,\&\, j = r`$. The submasks of $`8`$, $`16`$, $`24`$ give the explicit forms. Each $`x^{2^r}`$ is $`\mathbb{F}_2`$-linear.
2. By §2.2–2.3, $`s_8(a) = \phi_8(a) \oplus a = a_1`$ on $`\mathbb{F}_{2^{16}}`$ and $`s_{16}(A) = \phi_{16}(A) \oplus A = A_1`$ on $`\mathbb{F}_{2^{32}}`$, so $`s_{24}(A) = s_8(b_2 + b_3 u) = b_3`$. Iterating $`y \mapsto y^2 \oplus y`$ gives the compositions.
3. Direct evaluation on $`\mathrm{cb}_8`$ gives $`s_j(v_k) = \delta_{jk}`$ for $`0 \le k \le j < 8`$. For $`j = 8q + r`$ with $`q \in \{1, 2, 3\}`$: if $`k < 8q`$ then $`s_{8q}(v_k) = 0`$ (the top bytes of $`v_k`$ vanish), so $`s_j(v_k) = s_r(0) = 0`$; if $`k = 8q + m`$ then $`s_{8q}(v_k) = v_m`$, so $`s_j(v_k) = s_r(v_m) = \delta_{rm}`$. Since $`s_j`$ is monic of degree $`2^j`$ and vanishes on $`V_j`$, it is the vanishing polynomial of $`V_j`$. Differentiating the Lucas form kills every $`x^{2^r}`$ with $`r \ge 1`$, leaving $`s'_j = 1`$.
4. For $`r = 4q + m`$, $`s_{8q+2m}(v_{8q+2m+1}) = s_{2m}(v_{2m+1}) = \zeta_4`$ by seam composition and direct evaluation. ■

> **Quantifier caution.** Identity (3) holds on the lower triangle only: $`s_0(v_1) = \zeta_4 \ne 0`$. The one-step Cantor chain $`v_k^2 \oplus v_k = v_{k-1}`$ fails beyond the first byte — both at the seams ($`s_1(v_8) = \alpha = \mathtt{0x20} \ne v_7 = \mathtt{0x84}`$) and inside upper bytes ($`s_1(v_9) = \mathtt{0x014A} \ne v_8 = \mathtt{0x0100}`$). Every proof in this document uses only seam composition and lower-triangular orthogonality.

### 2.5 Why an Iterated Quadratic 32-Bit Field Beats a Cubic 24-Bit Field

A binary field $`\mathbb{F}_{2^k}`$ is a subfield of $`\mathbb{F}_{2^b}`$ iff $`k \mid b`$, so $`\mathbb{F}_{2^{24}}`$ cannot contain $`\mathbb{F}_{2^{16}}`$ ($`16 \nmid 24`$). Consequently:

1. **Horizon.** $`\mathbb{F}_{2^{24}}`$ has only $`2^{24}`$ coordinates, leaving no repair space when $`K`$ approaches $`2^{24}`$.
2. **Collapse.** $`\mathbb{F}_{2^{24}} / \mathbb{F}_{2^8}`$ is an indivisible cubic extension, so standard 8- or 9-multiply cubic schedules spend $`1.333`$–$`1.50`$ base multiplies per byte per stage on all 16 lower stages ($`25.33`$–$`28.0`$ per byte at $`n = 24`$), on unaligned 3-byte symbols.
3. **Iterated quadratic.** The transform $`\Phi_{32}`$ (§3.2) enjoys an $`8 + 8 + (n - 16)`$ double collapse ($`19.0`$ base multiplies per byte at $`n = 24`$ under the two-level Karatsuba schedule), recursive norm inversion, 4-byte power-of-two alignment, and a $`256\times`$ larger horizon.

---

## 3. Subfield-Collapsed Additive FFTs and Zero-Multiply Calculus

### 3.1 The LCH Novel Basis and Its Butterflies

Following Lin, Chung, and Han ([LCH 2014](#ref-lch2014); [LCH 2016](#ref-lch2016)), represent a polynomial of degree $`< 2^q`$ in the novel basis

```math
P(x) = \sum_{k=0}^{2^q - 1} c_k\, \bar{X}_k(x), \qquad \bar{X}_k(x) = \prod_{j : k_j = 1} s_j(x).
```

To evaluate $`P`$ on an affine coset $`\gamma \oplus V_q = \{\gamma \oplus \omega_i : 0 \le i < 2^q\}`$, split $`P = P_{\mathrm{lo}} \oplus s_{st}\, P_{\mathrm{hi}}`$ at stage $`st`$ ($`h = 2^{st}`$). Since $`s_{st}`$ vanishes on $`V_{st}`$ and equals $`1`$ at $`v_{st}`$, on the two halves of group $`g`$ it takes the constant values $`w = s_{st}(\gamma) \oplus s_{st}(\omega_{2gh})`$ and $`w \oplus 1`$:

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

Let $`N = 2^q`$ ($`q \le 24`$) and let $`\gamma \in \mathbb{F}_{2^{32}}`$ be arbitrary. The twiddles of stage $`st`$ form the set $`s_{st}(\gamma) \oplus \mathrm{span}_{\mathbb{F}_2}\{ s_{st}(v_k) : st < k < q \}`$.

**Theorem 3.1 (Dynamic Stage-Tier Collapse and Shifted Narrowing).**

1. *(Bitwise-OR classification.) Let $`\mathrm{mask}(st, \gamma, q)`$ be the bitwise OR of $`s_{st}(\gamma)`$ and $`s_{st}(v_k)`$ for $`st < k < q`$. Every twiddle of stage $`st`$ lies in $`\mathbb{F}_{2^8}`$ iff the bits above bit 7 of the mask are zero (generic cost $`0.50`$ base multiplies per byte per stage); in $`\mathbb{F}_{2^{16}}`$ iff the bits above bit 15 are zero ($`0.75`$); otherwise the stage is a genuine $`\mathbb{F}_{2^{32}}`$ stage ($`1.125`$).*
2. *(Unshifted optimality, $`\gamma = 0`$.) Since $`\dim \mathrm{im}(s_{st}|_{V_q}) = q - st`$, at most 8 stages can be $`\mathbb{F}_{2^8}`$ stages and at most 16 can be $`\mathbb{F}_{2^{16}}`$ stages, and both bounds are attained:*
   - *The 16-bit tower transform $`\Phi_{16}`$ ($`9 \le q \le 16`$): the top 8 stages are $`\mathbb{F}_{2^8}`$ stages and the bottom $`q - 8`$ are $`\mathbb{F}_{2^{16}}`$ stages ($`0.75q - 2`$ base multiplies per byte).*
   - *The 32-bit tower transform $`\Phi_{32}`$ ($`17 \le q \le 24`$): the top 8 stages are $`\mathbb{F}_{2^8}`$, the middle 8 are $`\mathbb{F}_{2^{16}}`$, and only the bottom $`q - 16 \le 8`$ are $`\mathbb{F}_{2^{32}}`$ ($`1.125q - 8`$ per byte; $`-29.6\%`$ at $`q = 24`$).*
3. *(Shifted narrowing for $`\mathbb{F}_{2^{16}}`$-valued inputs.) Let the input coefficients lie in $`\mathbb{F}_{2^{16}}`$, let $`\gamma = \omega_{\mathrm{idx}}`$ with $`h = \lfloor \log_2 \mathrm{idx} \rfloor \ge 16`$, and let $`t \le 16`$. Then for stages $`0 \le st < t`$:*
   - *$`st \in [\max(0, h - 7), t)`$: $`s_{st}(\gamma) \in \mathbb{F}_{2^8}`$;*
   - *$`st \in [\max(0, h - 15), \min(t, h - 7))`$: $`s_{st}(\gamma) \in \mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$;*
   - *$`st \in [0, \min(t, h - 15))`$: $`s_{st}(\gamma) \in \mathbb{F}_{2^{32}} \setminus \mathbb{F}_{2^{16}}`$ — at most $`\min(t, h - 15)`$ stages.*

   *A forward transform runs top-down, so every intermediate value stays in $`\mathbb{F}_{2^{16}}`$ for all stages $`st > h - 16`$. For $`h = 16`$, $`t = 16`$: 7 stages ($`st = 15, \dots, 9`$) use $`\mathbb{F}_{2^8}`$ twiddles, 8 stages ($`st = 8, \dots, 1`$) use $`\mathbb{F}_{2^{16}}`$ twiddles, and only stage $`0`$ widens to $`\mathbb{F}_{2^{32}}`$, by multiplying an $`\mathbb{F}_{2^{16}}`$ operand into the two $`\mathbb{F}_{2^{16}}`$ limbs of the twiddle (two $`\mathbb{F}_{2^{16}}`$ products, no full $`\mathbb{F}_{2^{32}}`$ product).*

**Proof.** (1) Bitwise OR of packed tower elements has zero upper bytes iff every element of their $`\mathbb{F}_2`$-span does. (2) For $`x = b_0 + b_1 u + b_2 v \in V_q`$, $`b_2 \in V_{\max(0, q - 16)}`$, so $`s_{st}(x) \in \mathbb{F}_{2^{16}}`$ whenever $`st \ge q - 16`$ (because $`\phi_{16}(s_{st}(x)) \oplus s_{st}(x) = s_{st}(b_2) = 0`$) and $`s_{st}(x) \in \mathbb{F}_{2^8}`$ whenever $`st \ge q - 8`$. (3) $`\gamma \in V_{h+1} \setminus V_h`$. For $`d \in \{8, 16\}`$, seam composition gives $`s_{st}(\gamma) \in \ker s_d = \mathbb{F}_{2^d} \iff s_{st+d}(\gamma) = 0 \iff \gamma \in V_{st+d} \iff h < st + d`$. Intersecting with $`0 \le st < t`$ gives the three ranges. ■

```mermaid
flowchart LR
    In["Unshifted input, 17 <= q <= 24, 4 byte planes"] --> Top8["Top 8 stages: GF(2^8), 4 decoupled planes, 0.50 mul/B"]
    Top8 --> Mid8["Middle 8 stages: GF(2^16), 2 decoupled plane pairs, 0.75 mul/B"]
    Mid8 --> Bot["Bottom q-16 <= 8 stages: GF(2^32), 1.125 mul/B"]
    Bot --> Out["4-plane output"]
```

**Corollary 3.1a (Outer stages of a 16-bit-shift transform).** *If $`\gamma \in \mathbb{F}_{2^{16}}`$, every stage $`st \ge 8`$ of a transform of dimension $`\le 16`$ at shift $`\gamma`$ has $`\mathbb{F}_{2^8}`$ twiddles.* Indeed $`\gamma \in V_{16} \subseteq V_{st+8}`$, and the local generators $`v_k`$ ($`k < 16`$) lie in $`V_{16}`$ as well.

### 3.3 Zero-Multiply Novel-Basis Derivative

Because $`s'_j \equiv 1`$ at every stage, the product rule gives $`\bar{X}'_k = \bigoplus_{j : k_j = 1} \bar{X}_{k \,\mathrm{xor}\, 2^j}`$. Relabeling, for any length $`\mathrm{len} \ge 1`$ (including $`T + 1`$):

```math
(Df)[i] = \bigoplus_{\substack{j \ge 0,\; i_j = 0 \\ (i \mid 2^j) < \mathrm{len}}} f[i \mid 2^j] \qquad (0 \le i < \mathrm{len}).
```

**Lemma 3.1 (Ascending in-place correctness).** *Every source index $`i \mid 2^j = i + 2^j`$ exceeds $`i`$. Therefore overwriting $`f[i] \leftarrow (Df)[i]`$ in ascending order of $`i`$, or in ascending aligned blocks of $`B`$ rows, is alias-free in place and needs no auxiliary buffer.*

**Blocked algorithm.** Split $`i = 16b + r`$. For each ascending block $`b`$: (i) form the low-bit sums $`\mathrm{acc}[r] = \bigoplus_{j < 4,\; r_j = 0,\; 16b + (r \mid 2^j) < \mathrm{len}} f[16b + (r \mid 2^j)]`$, which read only rows $`1, \dots, 15`$ of the block and give $`\mathrm{acc}[15] = 0`$ (rows at or beyond $`\mathrm{len}`$ are virtual zeros and are not loaded, here and below); (ii) for each high bit $`k \ge 4`$ with $`b_{k-4} = 0`$, XOR the rows of the partner block $`b \mid 2^{k-4}`$ that lie below $`\mathrm{len}`$ into the corresponding accumulators (rows at or beyond $`\mathrm{len}`$ count as zero); (iii) store the rows of the block that lie below $`\mathrm{len}`$, once. The algorithm uses only XORs and writes each output row once in one ascending output pass; an input row may contribute to several outputs.

> **Shortened-block invariant ($`K < T`$).** Never truncate the derivative at $`K`$. The slots $`[K, T)`$ are zero in the *evaluation* domain, not the coefficient domain: the inverse transform yields a polynomial of full degree up to $`T - 1`$, and output row $`i < K`$ reads partners $`i \mid 2^j \in [K, T)`$. Always differentiate over the full length $`T`$, or $`T + 1`$ when $`e_0 = T`$.

**Worked example ($`V_2 = \mathbb{F}_4`$).** For $`f = [\mathtt{0x12}, \mathtt{0x34}, \mathtt{0x56}, \mathtt{0x78}]`$: $`(Df)[0] = f[1] \oplus f[2] = \mathtt{0x62}`$, $`(Df)[1] = (Df)[2] = f[3] = \mathtt{0x78}`$, $`(Df)[3] = 0`$. Directly, $`f(x) = \mathtt{0x12} \oplus \mathtt{0x34}\,x \oplus \mathtt{0x56}(x^2 \oplus x) \oplus \mathtt{0x78}(x^3 \oplus x^2)`$, so $`f'(x) = \mathtt{0x62} \oplus \mathtt{0x78}\,x^2 = \mathtt{0x62}\,\bar{X}_0 \oplus \mathtt{0x78}\,\bar{X}_1 \oplus \mathtt{0x78}\,\bar{X}_2`$.

### 3.4 Subtree-Skipping Evaluation and Dense-Subtree Promotion

1. **Output-pruned evaluation on one aligned coset.** From $`x' = x \oplus wy`$ and $`y' = x \oplus (w \oplus 1)y`$, evaluating a polynomial of degree $`< T = 2^t`$ on one aligned sub-coset $`\gamma \oplus \omega_{\mathrm{sub}} \oplus V_b`$ of size $`B = 2^b \le T`$ (with $`\mathrm{sub}`$ divisible by $`B`$) keeps only the half of each upper butterfly that leads to the target:

```math
\sum_{st = b}^{t - 1} 2^{st} = T - B \text{ directed half-butterflies},
```

followed by one size-$`B`$ transform — $`O(T + B \log B)`$ instead of $`O(T \log T)`$. For an arbitrary target set, a subtree whose target density is high enough can be promoted to a dense transform; promotion computes unrequested points but writes only the requested ones.

2. **Input-pruned interpolation.** An inverse transform with an arbitrary active mask can skip empty subtrees, and promote a subtree to a fused dense transform once it is sufficiently occupied (after zeroing its inactive rows). Random half-density masks tend to stay partially occupied until small subtrees, which is why promotion uses density rather than full occupancy. The exact promotion predicates are recorded in [code_math.md §3](code_math.md#3-additive-ffts).

### 3.5 Pure-XOR Basis Conversion, Newton Reciprocal, and Multipoint Evaluation

Writing $`P = P_0 \oplus s_{q-1} P_1`$ with $`\deg P_0, \deg P_1 < 2^{q-1}`$ and expanding $`s_{q-1}`$ by Theorem 2.1(1) converts between the novel basis and monomials with XORs only (bottom-up in one direction, the exact reverse loop in the other).

For division $`A \bmod M`$ with $`M`$ monic of degree $`d`$, invert the reversal $`M_{\mathrm{rev}}(x) = x^d M(1/x)`$, whose constant term is $`1`$ (also for $`M = x`$). If $`M_{\mathrm{rev}} G_k \equiv 1 \pmod{x^k}`$, squaring in characteristic 2 gives $`M_{\mathrm{rev}}^2 G_k^2 \equiv 1 \pmod{x^{2k}}`$, so

```math
G_{2k} = \big( M_{\mathrm{rev}} \bmod x^{2k} \big)\, G_k^2 \bmod x^{2k}.
```

$`G_k^2 = \sum g_i^2 x^{2i}`$ has no cross terms and costs $`O(k)`$ squarings, so each doubling costs one polynomial multiplication instead of two. With $`M(n) = O(n \log n)`$ multiplication, level $`j`$ of a subproduct tree has $`O(k/2^j)`$ nodes of cost $`O(2^j j)`$; summing over $`O(\log k)`$ levels gives $`O(k \log^2 k)`$ multipoint evaluation at $`k`$ points **for an input of degree** $`O(k)`$. A longer input must first be reduced modulo the degree-$`k`$ root polynomial, at additional cost. In $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$, when the target points avoid some aligned coset, the transposed (adjoint) form of a shifted novel-basis transform gives an alternative multipoint evaluator; the monomial Newton path remains the general fallback ([Bostan–Lecerf–Schost, 2003](#ref-bls2003)).

### 3.6 Arithmetic Cost Summary

| Operation | Field multiplies (generic twiddles, per processed byte) | Notes |
| :--- | :--- | :--- |
| Radix-2 stage, $`\mathbb{F}_{2^8}`$ twiddles | $`0.50`$ | 4 independent byte planes |
| Radix-2 stage, $`\mathbb{F}_{2^{16}}`$ twiddles | $`0.75`$ | Pre-folded 3-multiply Karatsuba |
| Radix-2 stage, $`\mathbb{F}_{2^{32}}`$ twiddles | $`1.125`$ | Two-level 9-multiply Karatsuba |
| Cantor radix-4 / fused radix-8 | 4 per 4 points / 12 per 8 points | 2 / 3 stages per memory pass |
| Novel-basis derivative | $`0`$ | XOR only (§3.3) |
| One aligned coset of $`B \le T`$ outputs (start divisible by $`B`$) | $`T - B`$ half-butterflies $`+\ \tfrac{B}{2}\log_2 B`$ pairs | §3.4 |
| Novel $`\leftrightarrow`$ monomial conversion | $`0`$ | XOR only (§3.5) |

These are scheduled generic-twiddle costs per processed byte: a stage whose twiddle is $`0`$ or $`1`$ needs no multiplies, and a four-plane pass processes $`4\lceil S/4 \rceil`$ bytes per $`S`$-byte packet, so the rate per source byte is larger by the factor $`4\lceil S/4 \rceil / S`$. How these live values map onto the register files of particular instruction sets, and the audited properties of the compiled kernels, are documented in [code_math.md §3](code_math.md#3-additive-ffts).

---

## 4. Mode 1: Exact-MDS Horizon-Free Block Fountain

### 4.1 Quarter-Plane Layout, Theorem 4.1 (Lazy Tier Escalation), and Odd-Length Framing

Given $`K`$ packets of $`S \ge 1`$ bytes, set $`L = \lceil S/4 \rceil`$ and split each packet $`D_m`$ into four contiguous byte planes $`P^{(0)}_m, \dots, P^{(3)}_m`$ of $`L`$ bytes, zero-padding bytes $`[S, 4L)`$. At every lane $`k \in [0, L)`$ the four bytes simultaneously represent:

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

**Theorem 4.1 (Zero-Shuffle Lazy Tier Escalation).** *Let $`T = 2^t = \mathrm{next\_pow2}(K)`$, with shortened inputs $`D_m = 0`$ for $`K \le m < T`$.*

1. *If $`T \le 256`$, four independent $`\mathbb{F}_{2^8}`$ inverse transforms (one per plane) produce bit-for-bit the same novel-basis coefficient array as two $`\Phi_{16}`$ or one $`\Phi_{32}`$ inverse transform.*
2. *If $`256 < T \le 65{,}536`$, two $`\Phi_{16}`$ inverse transforms produce bit-for-bit the same coefficient array as one $`\Phi_{32}`$ inverse transform.*

*Hence escalating repair generation from Tier 1 to Tier 2 (coordinate $`255 \to 256`$) or from Tier 2 to Tier 3 ($`65{,}535 \to 65{,}536`$, onward to $`2^{32} - 1`$) needs no byte shuffling and no recomputation of the coefficients.*

**Proof.** At shift $`0`$, stage $`st`$ uses twiddles in $`\mathrm{span}_{\mathbb{F}_2}\{ s_{st}(v_k) : st < k < t \}`$. For $`t \le 8`$ every $`v_k`$ lies in $`\mathbb{F}_{2^8}`$, and $`s_{st}`$ maps $`\mathbb{F}_{2^8}`$ into itself, so every twiddle $`w`$ lies in $`\mathbb{F}_{2^8}`$ and acts diagonally on the four planes: $`w(b_0 + b_1 u + b_2 v + b_3 uv) = wb_0 + (wb_1) u + (wb_2) v + (wb_3) uv`$. For $`t \le 16`$ the same argument with $`\mathbb{F}_{2^{16}}`$ gives diagonal action on the two plane pairs: $`w(A_0 + A_1 v) = wA_0 + (wA_1) v`$. ■

**Odd-length framing.** When $`S \not\equiv 0 \pmod 4`$, the $`4L - S \in \{1, 2, 3\}`$ padding bytes stay zero under Tier-1 arithmetic (planes are independent), so a Tier-1 repair is exactly $`S`$ bytes long. Tier-2/3 twiddles can mix lower planes into padded tail lanes, e.g. $`(a_0 + 0 \cdot u)(w_0 + w_1 u) = a_0 w_0 + (a_0 w_1) u`$ whenever $`w_1 \ne 0`$. Repairs at those tiers therefore carry all $`4L`$ bytes — also for a constant polynomial ($`K = T = 1`$), where the planes are merely copied. Source packets are always exactly $`S`$ bytes. (The byte-level packet and header layout is specified in [code_math.md §4.1](code_math.md#41-wire-format).)

**Worked example ($`K = 3`$, $`T = 4`$, $`S = 1`$, $`L = 1`$).** Sources $`D = (\mathtt{0x01}, \mathtt{0x02}, \mathtt{0x03})`$ and shortened $`D_3 = 0`$, so each packet's planes are $`(D_m, 0, 0, 0)`$.

1. The $`\mathbb{F}_{2^8}`$ inverse transform gives $`c = [\mathtt{0x01}, \mathtt{0x03}, \mathtt{0xDD}, \mathtt{0x00}]`$, i.e. $`P(x) = \mathtt{0x01} \oplus \mathtt{0x03}\, x \oplus \mathtt{0xDD}\,(x^2 \oplus x)`$.
2. Tier 1, coordinate $`4`$ ($`\omega_4 = \mathtt{0x5C}`$): $`P(\mathtt{0x5C}) = \mathtt{0x0000005A}`$; the upper three bytes stay zero and one byte, $`\mathtt{0x5A}`$, is transmitted.
3. Tier 2, coordinate $`256`$ ($`\omega_{256} = u`$): with the same $`c`$ and $`u^2 \oplus u = \alpha`$, $`P(u) = (\mathtt{0x01} \oplus \mathtt{0xDD} \cdot \mathtt{0x20}) \oplus \mathtt{0x03}\, u = \mathtt{0x000003FF}`$. Byte 1 is nonzero, so the repair carries $`4L = 4`$ bytes: `FF 03 00 00`.
4. Tier 3, coordinate $`65{,}536`$ ($`\omega_{65536} = v`$): with $`v^2 \oplus v = \beta = \mathtt{0x20}\, u`$, $`P(v) = \mathtt{0x01} \oplus \mathtt{0xFE}\, u \oplus \mathtt{0x03}\, v = \mathtt{0x0003FE01}`$: `01 FE 03 00`.

### 4.2 Coordinates, Online Encoding, and Repair Emission

- **Coordinates and the largest packet identifier.** Source packet $`k \in [0, K)`$ has coordinate index $`k`$ inside $`V_t \subseteq W_{24}`$; repair ordinal $`r`$ has packet identifier $`K + r`$ and coordinate index $`T + r`$. The largest coordinate index is $`2^{32} - 1`$, so the largest valid packet identifier is $`2^{32} - 1 - (T - K)`$; at $`K = 2^{24} - 1`$ there are $`4{,}278{,}190{,}080`$ repairs and the largest identifier is $`\mathtt{0xFFFFFFFE}`$.
- **Online tournament encoding.** Sources may arrive in any order. Whenever the contiguous received prefix grows, every newly crossed prefix length $`\ell`$ completes the dyadic subtrees that end at $`\ell`$, and their $`\mathrm{ctz}(\ell)`$ levels are folded then; a full power-of-two block thus performs exactly $`\tfrac12 T \log_2 T`$ butterfly pairs in total. How much of this precedes the last arrival depends on the arrival order: in-order arrival leaves only the final merges, while if source $`0`$ arrives last every merge is deferred to it. At finalization, wholly absent upper subtrees in $`[K, T)`$ use the zero-input butterfly $`y' = x`$, $`x' = (w \oplus 1)\, x`$, while partially occupied subtrees still merge fully. A bulk encoder instead transforms each base-tier plane group directly; group widths are one, two, and four planes in Tiers 1, 2, and 3.
- **Aligned micro-cosets.** A run of $`B = 2^b \le T`$ consecutive repair coordinates that starts at a multiple of $`B`$ is one aligned coset and costs $`T - B`$ directed half-butterflies plus one size-$`B`$ transform (§3.4); other runs are split into aligned pieces.
- **Arbitrary target sets.** A request list is grouped by aligned block $`\lfloor \text{coordinate} / T \rfloor`$, sorted, and deduplicated. Per block, the cost is $`T - 1`$ half-butterflies for a single point and $`\tfrac{T}{2}\log_2 T`$ radix-2 pairs for a dense block. When many Tier-2/3 blocks each receive only a few points, a transposed sparse multipoint evaluation across blocks can be cheaper; it is selected by a modeled cost comparison. The total work is the grouping and sorting cost plus the sum of the selected per-block or transposed costs, and only requested outputs are written.

The horizon-free epoch rebase that keeps repair generation in $`\mathbb{F}_{2^{16}}`$ arithmetic for all coordinates is developed in §4.6.

### 4.3 Theorem 4.2: Horizon-Free Swap-Ratio Decoding

Let $`R_{\mathrm{set}} \subset [T, 2^{32})`$ be any $`e_0`$ distinct received repair coordinate indices, anywhere in the horizon. Define

```math
L(x) = \prod_{\ell \in L_0} (x \oplus \omega_\ell), \qquad R(x) = \prod_{r \in R_{\mathrm{set}}} (x \oplus \omega_r), \qquad A_{B'}(x) = \frac{s_t(x)\, R(x)}{L(x)} .
```

Every $`\omega_\ell`$ ($`\ell \in L_0`$) is a simple root of $`s_t`$, so $`L \mid s_t`$ and $`A_{B'}`$ is a monic polynomial of degree exactly $`T`$ whose simple roots are the $`T`$ known coordinates $`\{\omega_i : i \in B'\}`$, $`B' = S_0 \cup [K, T) \cup R_{\mathrm{set}}`$.

**Theorem 4.2 (Horizon-Free Swap-Ratio Decoding).** *For every erased index $`\ell \in L_0`$:*

1. *(Values and derivatives of $`A_{B'}`$.)*
   - *At $`m \in S_0`$: $`s_t(\omega_m) = 0`$ and $`s'_t \equiv 1`$ give $`A'_{B'}(\omega_m) = R(\omega_m) / L(\omega_m)`$.*
   - *At $`r \in R_{\mathrm{set}}`$: $`R(\omega_r) = 0`$ gives $`A'_{B'}(\omega_r) = s_t(\omega_r)\, R'(\omega_r) / L(\omega_r)`$.*
   - *At $`\ell \in L_0`$: $`s_t(\omega_\ell) = L(\omega_\ell) = 0`$ and $`s'_t \equiv 1`$ give $`A_{B'}(\omega_\ell) = R(\omega_\ell) / L'(\omega_\ell)`$.*
2. *(Direct swap-ratio identity.) Lagrange interpolation of $`P`$ ($`\deg P < T`$, zero on $`[K, T)`$) over $`B'`$ gives*

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[\, \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\,(\omega_\ell \oplus \omega_m)} \;\oplus\; \bigoplus_{r \in R_{\mathrm{set}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)} \right].
```

   *With $`z_m = P(\omega_m) L(\omega_m) / R(\omega_m)`$ on $`S_0`$ (zero elsewhere on $`V_t`$) and $`Z`$ the inverse transform of $`z`$ on $`V_t`$, $`Z(x) = s_t(x) \bigoplus_{m \in S_0} z_m / (x \oplus \omega_m)`$, and the zero-multiply derivative evaluates the whole systematic sum at once:*

```math
Z'(\omega_\ell) = \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\,(\omega_\ell \oplus \omega_m)} .
```

3. *(Forward residual form.) Let $`P_{\mathrm{known}}`$ interpolate $`P`$ on $`S_0`$ and zero on $`L_0 \cup [K, T)`$, and let $`\Delta_r = P(\omega_r) \oplus P_{\mathrm{known}}(\omega_r)`$. Then $`P \oplus P_{\mathrm{known}}`$ vanishes on $`S_0 \cup [K, T)`$ and*

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \bigoplus_{r \in R_{\mathrm{set}}} \frac{\Delta_r\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)} .
```

4. *(Remainder form.) With $`y_0(m) = P(\omega_m) L(\omega_m)`$ and $`E_0`$ its inverse transform, $`P L = E_0 \oplus s_t Q`$, where $`Q(\omega_r) = (P(\omega_r) L(\omega_r) \oplus E_0(\omega_r)) / s_t(\omega_r)`$, and $`P(\omega_\ell) = (E'_0(\omega_\ell) \oplus Q(\omega_\ell)) / L'(\omega_\ell)`$. (The weights $`1/R(\omega_m)`$ of form 2 and the quotient $`Q`$ of form 4 must not be mixed.)*
5. *(Dense-block absorption.) For an aligned repair block $`\mathrm{blk} \ge 1`$ occupying the coset $`\gamma_b \oplus V_t`$, $`\gamma_b = \omega_{\mathrm{blk} \cdot T}`$, the value $`C_b = s_t(\gamma_b) = s_t(\omega_r) \ne 0`$ is constant on the block. With pre-scaled weights carrying exponent $`-2`$,*

```math
\tilde{w}_r = \frac{P(\omega_r)\, L(\omega_r)}{C_b^2\, R'(\omega_r)} \quad (r \in R_{\mathrm{blk}}), \qquad Y_{\mathrm{blk}} = \text{inverse transform of } \tilde{w} \text{ on } \gamma_b \oplus V_t \text{ (global novel basis)},
```

   *one has, for every $`\omega_\ell \in V_t`$,*

```math
Y_{\mathrm{blk}}(\omega_\ell) = \bigoplus_{r \in R_{\mathrm{blk}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)} .
```

**Proof of the $`C_b^{-2}`$ factor.** $`Y_{\mathrm{blk}}`$ is the unique polynomial of degree $`< T`$ matching $`\tilde{w}_r`$ on $`R_{\mathrm{blk}}`$ and $`0`$ on the other points of the coset. The vanishing polynomial of $`\gamma_b \oplus V_t`$ is $`s_t(x \oplus \gamma_b) = s_t(x) \oplus C_b`$, with derivative $`1`$, so Lagrange interpolation gives

```math
Y_{\mathrm{blk}}(x) = \big( s_t(x) \oplus C_b \big) \bigoplus_{r \in R_{\mathrm{blk}}} \frac{\tilde{w}_r}{x \oplus \omega_r} .
```

At $`x = \omega_\ell \in V_t`$, $`s_t(\omega_\ell) = 0`$, which leaves one factor $`C_b`$:

```math
Y_{\mathrm{blk}}(\omega_\ell) = C_b \bigoplus_{r} \frac{\tilde{w}_r}{\omega_\ell \oplus \omega_r} = \bigoplus_{r} \frac{P(\omega_r)\, L(\omega_r)}{C_b\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)} .
```

One factor $`C_b^{-1}`$ is the $`s_t(\omega_r)^{-1}`$ of form 2; the other cancels the $`C_b`$ produced by evaluating a coset interpolant on $`V_t`$. Because $`Z'`$ and every $`Y_{\mathrm{blk}}`$ are expressed in the same global novel basis with degree $`< T`$, they are summed coefficientwise, $`g = Z' \oplus \bigoplus_{\mathrm{blk}} Y_{\mathrm{blk}}`$, and a single output-pruned transform of $`g`$ on $`L_0`$ followed by the scale $`R(\omega_\ell)/L'(\omega_\ell)`$ recovers every erasure. ■

**Worked example ($`K = T = 2`$, $`S = 1`$, block $`2`$, $`C_2 = \mathtt{0xBC} \ne 1`$).** Over $`\mathbb{F}_{2^8}`$ take $`D = (\mathtt{0x01}, \mathtt{0x00})`$, so $`P(x) = \mathtt{0x01} \oplus x`$. Erase $`D_0`$ ($`L(x) = x`$, $`L'(0) = 1`$) and receive repair ordinal $`2`$ (coordinate $`4`$, block $`2`$, coset $`\{\omega_4, \omega_5\} = \{\mathtt{0x5C}, \mathtt{0x5D}\}`$).

- *Tier boundary for this $`P`$:* coordinate $`4`$ transmits $`\mathtt{0x5D}`$ (1 byte); coordinate $`255`$ ($`\omega_{255} = \mathtt{0x93}`$) transmits $`\mathtt{0x92}`$ (1 byte); coordinate $`256`$ ($`\omega_{256} = u`$) gives $`P(u) = \mathtt{0x0101}`$, transmitted as `01 01 00 00` (4 bytes).
- *Coset constant:* $`C_2 = s_1(\mathtt{0x5C}) = \mathtt{0x5C}^2 \oplus \mathtt{0x5C} = \mathtt{0xBC} \in \mathbb{F}_4 \setminus \{0, 1\}`$, so $`C_2^{-1} = \mathtt{0xBD}`$ and $`C_2^{-2} = \mathtt{0xBC}`$.
- *Raw weight:* $`P(\omega_4) = \mathtt{0x5D}`$, $`L(\omega_4) = \mathtt{0x5C}`$, $`R(\omega_0) = \mathtt{0x5C}`$, $`R'(\omega_4) = 1`$, $`Z' = 0`$. The raw weight is $`w_4 = \mathtt{0x5D} \cdot \mathtt{0x5C} = \mathtt{0xBC}`$; the stage-0 inverse transform of $`[w_4, 0]`$ on the coset (twiddle $`s_0(\mathtt{0x5C}) = \mathtt{0x5C}`$) gives $`c_1 = \mathtt{0xBC}`$, $`c_0 = \mathtt{0xBC} \oplus \mathtt{0x5C} \cdot \mathtt{0xBC} = \mathtt{0x0C}`$, so $`F_2(0) = \mathtt{0x0C}`$.
- *Recovery:* $`\frac{R(\omega_0)}{L'(0)} \cdot C_2^{-2} \cdot F_2(0) = \mathtt{0x5C} \cdot \mathtt{0xBC} \cdot \mathtt{0x0C} = \mathtt{0x01} = D_0`$, exactly, whereas the wrong exponent gives $`\mathtt{0x5C} \cdot \mathtt{0xBD} \cdot \mathtt{0x0C} = \mathtt{0xBC}`$. Block $`1`$ has $`C_1 = s_1(v_1) = 1`$, which would hide an exponent error completely.

**Boundary case $`e_0 = K = T`$.** When every source of a power-of-two block is lost, $`L = s_t = \bar{X}_T`$ has degree $`T`$, $`L'(\omega_\ell) = 1`$, and $`L(\omega_r) = s_t(\omega_r)`$. The monic $`R`$ needs $`T + 1`$ novel coefficients ($`R[T] = 1`$): evaluating $`R`$ on a coset $`\gamma \oplus V_t`$ folds $`R[0] \mathrel{\oplus}= R[T]\, s_t(\gamma)`$ into a size-$`T`$ transform, the derivative folds $`R'[0] \mathrel{\oplus}= R[T]`$, and products of monic factors with $`d_a + d_b = T`$ stay in size $`T`$ because $`s_t(V_t) = \{0\}`$.

**Corollary 4.2a (Known-zero late join).** *If no systematic packet is received ($`S_0 = \varnothing`$, $`e_0 = K`$), the systematic term vanishes identically — $`z \equiv 0`$, hence $`Z \equiv 0`$ and $`Z' \equiv 0`$ — because the only known points of $`V_t`$ are the shortened slots, where $`P = 0`$. Decoding a late-joining receiver therefore needs no Block-0 inverse transform at all, for every $`K \le T`$ including non-powers of two; the shortened slots act as $`T - K`$ free known-zero survivors.* ■

### 4.4 Decoding Regimes and Dispatch

The decoder reports one of six regimes: **zero loss**, **Regime A-direct**, **Regime A-residual**, **Regime B (dense)**, **Regime C (sparse)**, and **Regime B+C (hybrid)**. Zero loss returns before any repair processing. For $`e_0 \ge 1`$ the decoder sorts the $`r`$ retained repairs ($`O(r \log r)`$, which is $`O(e_0 \log e_0)`$ when $`r = e_0`$), selects $`e_0`$ of them, classifies the touched aligned repair blocks into $`D`$ dense blocks and $`k_s`$ sparse points, and only then dispatches. Three thresholds govern dispatch: $`\tau_{\mathrm{direct}}`$, $`\tau_{\mathrm{residual}}`$, and the sparse-direct cutoff $`\tau_{\mathrm{sp}}`$ (default $`32`$).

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
2. **Regime A-residual (when reached: $`\tau_{\mathrm{direct}} < e_0 \le \tau_{\mathrm{residual}}`$, at most 2 touched blocks).** Interpolate the survivors with one base-tier inverse transform (skipped when no source survived), evaluate $`P_{\mathrm{known}}`$ at the repair points, and solve form 3 of Theorem 4.2. For $`\mathbb{F}_{2^8}`$ and $`\mathbb{F}_{2^{16}}`$ with $`e_0 \le 256`$, the scaled inverse Cauchy matrix is constructed directly from discrete logarithms modulo $`255`$ or $`65{,}535`$, using symmetric within-set difference sums; the resulting matrix is generally nonsymmetric because its row and column factors differ. Otherwise the Cauchy weights are computed with an $`O(e_0 \log^2 e_0)`$ subproduct tree. The default $`\tau_{\mathrm{residual}}`$ scales as $`4\lfloor \sqrt{K} \rfloor`$ (or $`3\lfloor \sqrt K \rfloor`$ on non-GFNI vector hardware for $`K \le 1024`$), clamped to $`[32, 1024]`$ and capped at $`K`$.
3. **Regime B ($`D \ge 1`$, $`k_s = 0`$).** Common Block-0 transforms ($`O(T \log T)`$), one pruned or full inverse transform per dense block (each at most $`O(T \log T)`$), and dense accumulation across the payload width. The *complete-block shortcut*, when reached, recovers all $`K`$ packets with one inverse transform on the repair coset and one forward transform on $`V_t`$, with no locators and no derivatives.
4. **Regimes C and B+C ($`k_s > 0`$).**
   - *Block classification.* In order: an explicitly configured dense-count threshold; the complete-block rule; for $`T \le 256`$, a count threshold $`\max(4, \lfloor t/2 \rfloor)`$ or a full block; otherwise a modeled partition search (falling back to a threshold $`\max(8, T \gg 5)`$ if scratch is unavailable).
   - *Modeled partition search.* At identical occupancy, uniformly scattered repairs cost about $`5.12\times`$ more radix-2 pairs per block than a prefix-packed set ($`349{,}485.6`$ expected versus $`68{,}299`$ at $`T = 65{,}536`$, $`m = 650`$; maximally spread, $`368{,}630 = 5.40\times`$). Exact occupied-subtree counts feed the search: difference histograms and per-block stage scans cost $`O(e_0 + Bt)`$ ($`t \le 24`$), sorting the $`B`$ touched blocks costs $`O(B \log B)`$, and the finish recursion and candidate partitions (including ordered prefixes) are priced. Dense blocks receive weight $`C_b^{-2}`$ (Theorem 4.2(5)); sparse repairs receive the full weight $`w_r = P(\omega_r) L(\omega_r) / (s_t(\omega_r) R'(\omega_r))`$ with the full $`R'`$ across both sets, so the hybrid sums cleanly.
   - *Sparse accumulation.* If $`\min(k_s, e_0) \le \tau_{\mathrm{sp}}`$, sparse contributions are accumulated by a direct tiled Cauchy product. Otherwise build the subproduct tree of $`A_{\mathrm{sp}}(x) = \prod_{r \in R_{\mathrm{sparse}}} (x \oplus \omega_r)`$ (reusing the repair-locator tree when there are no dense blocks), cache the transforms of the two children at every node, emit leaves of size $`d \le 8`$ directly as $`N_j = \bigoplus_i [\bar{X}_j]\big(A_I / (x \oplus \omega_{r_i})\big)\, w_i`$ (about $`8\times`$ fewer internal merges than leaves of size 1), and merge

```math
\bigoplus_{r \in R_{\mathrm{sparse}}} \frac{w_r}{x \oplus \omega_r} = \frac{N_{\mathrm{sp}}(x)}{A_{\mathrm{sp}}(x)}, \qquad N_{\mathrm{node}} = N_L A_R \oplus N_R A_L \quad (\deg N_{\mathrm{node}} < k_L + k_R).
```

   The merge costs $`O(k_s \log^2 k_s)`$ per lane, and a copy-free recursion keeps its internal peak below $`3\,\mathrm{next\_pow2}(k_s)`$ rows per plane. Zero-pad $`N_{\mathrm{sp}}`$ to $`T`$ coefficients, evaluate it at the lost positions with an output-pruned transform, combine $`N_{\mathrm{sp}}/A_{\mathrm{sp}}`$ with any existing contribution, and apply $`R/L'`$. In pure Regime C with no survivor term, $`A_{\mathrm{sp}} = R`$, so the result simplifies to $`N_{\mathrm{sp}}/L'`$.

Loss percentage is not itself a dispatch rule. In the recorded single-core cells at $`S = 1408`$ B: $`K = 64`$ selected A-direct at $`5\%`$ ($`e_0 = 1`$) and A-residual at $`50\%`$ ($`e_0 = 32`$); $`K \in \{1024, 4096\}`$ selected A-residual at $`5\%`$ and B at $`50\%`$; $`K \ge 16{,}384`$ selected B at both $`5\%`$ and $`50\%`$; and every recorded $`99\%`$ row selected pure C (avoiding a modeled $`27.7`$ GB of XOR traffic at $`K = 65{,}536`$). Experiment 4 (§6.1) calibrates the crossovers. §4.7 refines the dense branch for repairs spread over several $`65{,}536`$-coordinate epochs and for a few sparse repairs beside dense blocks.

### 4.5 Erasure and Repair Locators

#### 4.5.1 End-Around-Carry FWHT Modulo 255 and 65,535

Over $`\mathbb{F}_{2^w}`$ ($`w \in \{8, 16\}`$, $`M = 2^w - 1`$), discrete logarithms turn locator products into XOR-convolutions modulo $`M`$. For a root set $`E \subseteq [0, N)`$ ($`N = 2^k \le 2^w`$) and shift $`\gamma`$, set $`g_\gamma[d] = \log(\gamma \oplus \omega_d)`$, and $`g_\gamma[d] = 0`$ when $`\gamma \oplus \omega_d = 0`$. Then

```math
h_\gamma[m] = \sum_{e \in E} g_\gamma[m \oplus e] \pmod{M}
```

evaluates $`L(\gamma \oplus \omega_m)`$ off the roots and $`L'(\gamma \oplus \omega_m)`$ on the roots (the self-term is skipped by the sentinel $`0`$) as $`g_w^{\,h_\gamma[m]}`$, where $`g_w`$ is the primitive element of the selected field ($`g = \mathtt{0x03}`$ for $`w = 8`$, $`g_{16} = \mathtt{0x0108}`$ for $`w = 16`$), using Walsh–Hadamard transforms over $`\mathbb{Z}_M`$ ([Didier, 2009](#ref-didier2009), with the shorter-transform refinement of [Tang–Han–Chen, 2026](#ref-thc2026)).

- **Inverse of $`N`$.** Since $`2^w \equiv 1 \pmod M`$, $`N^{-1} \equiv 2^{(w - (k \bmod w)) \bmod w} \pmod M`$; it is folded into the cached kernel spectra.
- **Canonical end-around carry.** For $`N = 65{,}536`$ unreduced sums would reach $`65{,}534 \cdot 65{,}536 > 2^{31}`$. Keep every butterfly output canonical in $`[0, M - 1]`$ with unsigned 32-bit arithmetic and logical shifts, where $`s = x + y`$ and $`d = (x - y) \bmod 2^{32}`$:

```math
\mathrm{add}_M(x, y) = \big( s + ((s + 1) \gg w) \big) \,\&\, M, \qquad \mathrm{sub}_M(x, y) = \big( d - (d \gg 31) \big) \,\&\, M .
```

  Pointwise products $`p = xy \le 65{,}534^2 < 2^{32}`$ reduce via $`(p \,\&\, M) + (p \gg w) \le 2M - 3`$ followed by one conditional subtraction of $`M`$ when the result is at least $`M`$.
- **Two-block linearity.** For repairs in two aligned blocks, linearity of the log-domain convolution needs only 3 mask transforms, at most 4 kernel transforms (fewer when cached kernel spectra apply: one for shift $`0`$ and one for shift $`\omega_T`$ — absolute block 1 — which also serves a pair of blocks whose relative shift is $`\omega_T`$), and 6 inverse transforms: 13 FWHTs instead of 27, and 9 when $`e_0 = T`$ (then $`L = s_t`$ needs no transform).

#### 4.5.2 Shifted 16-Bit Subfield Tier-3 Locators (Theorems 4.3A and 4.3B)

In Tier 3, computing $`R`$ and $`R'`$ with an $`\mathbb{F}_{2^{32}}`$ subproduct tree dominated the pre-optimization decode at large $`K`$: an inferred $`95.7\%`$ of wall time at $`K = 65{,}536`$ and $`75.4\%`$ at $`K = 262{,}144`$ ($`S = 1408`$ B, $`50\%`$ loss), although every repair set touched only one or two aligned blocks.

**Theorem 4.3A (One- and Two-Block Subfield Locator Collapse, $`T \le 65{,}536`$).** *Let a touched aligned repair block $`b`$ have 32-bit shift $`h_b = \omega_{\mathrm{blk}_b \cdot T}`$ and local occupied offsets $`U_b \subseteq [0, T)`$, $`c_b = \lvert U_b \rvert`$. Define the translated local factor over the 16-bit subfield,*

```math
Q_b(y) = \prod_{u \in U_b} \big( y \oplus \omega_u \big) \in \mathbb{F}_{2^{16}}[y], \qquad R_b(x) = Q_b(x \oplus h_b).
```

*Because $`(h_b \oplus \omega_u) \oplus (h_b \oplus \omega_{u'}) = \omega_u \oplus \omega_{u'} \in \mathbb{F}_{2^{16}}`$, evaluation splits into three exclusive cases:*

- *Empty ($`c_b = 0`$): $`Q_b \equiv 1`$; its cross-block contribution is $`1`$.*
- *Full ($`c_b = T`$): $`Q_b = s_t = \bar{X}_T`$; its home derivative is $`1`$, and its value on another block at relative shift $`d \notin V_t`$ is the constant $`s_t(d)`$, evaluated in $`\mathbb{F}_{2^{32}}`$. A full coset must never be routed through the partial case: zeroing all $`T`$ samples would interpolate the zero polynomial instead of $`\bar{X}_T`$, turning for example $`s_{16}(\omega_{65536}) = 1`$ into $`0`$.*
- *Partial ($`0 < c_b < T`$, so $`\deg Q_b = c_b < T`$):*
  1. *One zero-shift $`\mathbb{F}_{2^{16}}`$ log-domain convolution, using two FWHTs and a cached kernel spectrum, gives $`Q'_b(\omega_u) = R'_b(h_b \oplus \omega_u)`$ on $`U_b`$ and $`Q_b(\omega_u)`$ off $`U_b`$; the root derivatives are saved.*
  2. *Zeroing the occupied slots and one $`\mathbb{F}_{2^{16}}`$ inverse transform give the novel coefficients of $`Q_b`$.*
  3. *A top-down transform of these $`\mathbb{F}_{2^{16}}`$ coefficients at the full 32-bit relative shift ($`h_b`$ onto Block 0, $`h_0 \oplus h_1`$ between the blocks) evaluates $`Q_b`$ elsewhere; by Theorem 3.1(3) the first Tier-3 block needs no full $`\mathbb{F}_{2^{32}}`$ product. For the roadmap workload $`T = 65{,}536`$, $`e_0 = 32{,}671`$, one block, the two shifted transforms together need about $`1.05`$ million mostly $`\mathbb{F}_{2^8}`$/$`\mathbb{F}_{2^{16}}`$ multiplications, against an estimated $`4.97`$ million $`\mathbb{F}_{2^{32}}`$ multiplications for the repair-locator tree alone.*

*This path applies when $`e_0 \ge \max(64, T \gg 6)`$.*

**Theorem 4.3B ($`V_{16}`$-coset decomposition for $`T \in \{131{,}072, 262{,}144\}`$).** *Split each touched $`T`$-block (global origin $`h_b`$) into $`C = T / 65{,}536 \in \{2, 4\}`$ cosets of $`V_{16}`$ with local offsets $`\eta_c = \omega_{c \cdot 2^{16}}`$ and global origins $`h_b \oplus \eta_c`$. Apply the three exclusive cases of Theorem 4.3A to each $`65{,}536`$-point subcoset, using $`\mathbb{F}_{2^{16}}`$ FWHTs and inverse transforms on partial subcosets and $`\mathbb{F}_{2^{16}}`$-input transforms at shift $`\eta_c \oplus \eta_d`$ between subcosets (never a 16-bit FWHT across subcosets, since $`\eta_c \oplus \eta_d \notin \mathbb{F}_{2^{16}}`$). Then apply the split again to the enclosing $`T`$-block: an empty block contributes $`1`$; a partial block ($`0 < c_b < T`$) keeps its home derivatives, zeroes its occupied value slots, is interpolated by a length-$`T`$ $`\mathbb{F}_{2^{32}}`$ inverse transform, and is evaluated at the relative shift by a length-$`T`$ transform; a full block ($`c_b = T`$) is $`s_t`$ itself, with home derivative $`1`$ and value $`s_t(d)`$ at relative shift $`d`$. This path applies with one touched block when $`e_0 \ge T/32`$ ($`4{,}096`$ or $`8{,}192`$) and with two when $`e_0 \ge \lfloor T/24 \rfloor`$ ($`5{,}461`$ or $`10{,}922`$).*

**Worked example (Theorem 4.3A algebra, $`T = 4`$, block $`16{,}384`$).** ($`T = 4`$ is below the production threshold and serves only to check the identity.) $`V_2 = \{\mathtt{0x00}, \mathtt{0x01}, \mathtt{0xBC}, \mathtt{0xBD}\}`$; the block has shift $`h_0 = \omega_{65536} = v = \mathtt{0x00010000}`$ and offsets $`U_0 = \{0, 1\}`$ (coordinates $`65{,}536`$ and $`65{,}537`$).

1. $`Q_0(y) = y(y \oplus 1) = s_1(y)`$. The FWHT outputs $`[Q'_0(0), Q'_0(1), Q_0(\mathtt{0xBC}), Q_0(\mathtt{0xBD})] = [1, 1, 1, 1]`$; the saved derivatives are $`[1, 1]`$.
2. Zeroing $`U_0`$ gives $`[0, 0, 1, 1]`$, and the 4-point inverse transform over $`\mathbb{F}_{2^{16}}`$ gives novel coefficients $`[0, 0, 1, 0]`$, i.e. $`\bar{X}_2 = s_1`$.
3. At shift $`v`$: $`s_1(v \oplus \omega_m) = (v^2 \oplus v) \oplus s_1(\omega_m) = \beta \oplus s_1(\omega_m)`$, so $`R`$ on $`V_2`$ is $`[\mathtt{0x00002000}, \mathtt{0x00002000}, \mathtt{0x00002001}, \mathtt{0x00002001}]`$, matching $`\prod_{u \in \{0,1\}} (\omega_m \oplus v \oplus \omega_u)`$ directly.

#### 4.5.3 Multi-Window Dyadic Subfield Locators (Theorem 4.3C)

Theorems 4.3A–B need every repair to lie in one or two aligned $`T`$-blocks. A late-joining receiver's repair window is generally unaligned: a window of span about $`2T`$ usually touches three aligned blocks, and windows that straddle the boundaries at $`2^{15}`$, $`2^{16}`$, $`2^{20}`$, or $`\mathtt{0xFFFF0000}`$ do not fit in any single small aligned window. The following lemma and theorem remove both restrictions.

**Lemma 4.3 (Dyadic split).** *Let $`a < b`$ be the smallest and largest coordinate indices of a repair set, and $`\Delta = b - a + 1`$. (i) If $`a`$ and $`b`$ lie in one epoch, let $`h = \lfloor \log_2 (a \oplus b) \rfloor`$; then $`h`$ is the most significant bit of $`\bigvee_i (r_i \oplus r_0)`$, and the split boundary is $`m = \lfloor b / 2^h \rfloor\, 2^h`$. (ii) If they lie in two adjacent epochs, the split boundary is the epoch boundary $`m = \lfloor b / 2^{16} \rfloor\, 2^{16}`$. In both cases the parts $`[a, m - 1]`$ and $`[m, b]`$ are covered by aligned dyadic windows $`[B_s, B_s + W_s)`$, $`W_s = 2^{w_s}`$, $`B_s \equiv 0 \pmod{W_s}`$, of widths exactly $`\mathrm{next\_pow2}(m - a)`$ and $`\mathrm{next\_pow2}(b - m + 1)`$, each at most $`\min(65{,}536, \mathrm{next\_pow2}(\Delta))`$; a one-point part has width $`1`$. Membership is the wraparound-free test $`(r \oplus B_s) < W_s`$.*

**Proof.** (i) $`a`$ and $`b`$ agree above bit $`h`$, with $`a_h = 0`$ and $`b_h = 1`$; every $`r \in [a, b]`$ shares that prefix, so every $`r_i \oplus r_0 < 2^{h+1}`$, and since $`r_0`$ agrees with one of $`a, b`$ at bit $`h`$, some $`r_i \oplus r_0`$ has bit $`h`$ set. With $`\pi`$ the common prefix, $`m = \pi + 2^h`$, so $`m - a \le 2^h`$ and $`b - m + 1 \le 2^h \le 2^{15}`$. (ii) $`a`$ lies in the epoch below $`m`$ and $`b`$ in the epoch starting at $`m`$, so both parts have at most $`65{,}536`$ elements. Widths: let $`m`$ be a multiple of $`2^j`$ with $`m - 2^j \le x < m`$. The aligned block of size $`2^e \le 2^j`$ containing $`m - 1`$ starts at $`m - 2^e`$, so the smallest aligned window containing $`[x, m - 1]`$ has size $`\mathrm{next\_pow2}(m - x)`$; symmetrically the smallest aligned window containing $`[m, y]`$ has size $`\mathrm{next\_pow2}(y - m + 1)`$. Both lengths are at most $`\Delta`$ and at most $`65{,}536`$. Membership: $`B_s`$ is a multiple of $`W_s`$, so $`r \in [B_s, B_s + W_s)`$ iff $`r \oplus B_s < W_s`$, with no overflow at $`\mathtt{0xFFFFFFFF}`$. ■

**Theorem 4.3C (Multi-window subfield locator).** *Suppose the repair set admits a partition into at most four aligned dyadic windows $`[B_s, B_s + W_s)`$ with $`W_s \le 65{,}536`$ — Lemma 4.3 provides one or two windows for a repair set lying in one epoch or in two adjacent epochs, and up to four arise for $`T \in \{131{,}072, 262{,}144\}`$ — plus at most $`32`$ stray points and at most $`64`$ directly handled points in total. (This cover is an eligibility hypothesis, not a consequence of $`T`$ or of the density gate: five well-separated dense epochs, for example, admit no such cover. When it does not exist, or the gates below fail, decoding falls back to Theorem 4.3B or to the general subproduct tree.) The directly handled points are $`x_k`$ (stray epochs, tiny buckets, singleton halves, and windows with at most 8 points or with at most 16 points occupying less than $`1/64`$ of the window). Because $`\omega`$ is $`\mathbb{F}_2`$-linear and $`\omega`$ restricted to indices below $`2^{16}`$ is the 16-bit indexing map, every window repair is $`x = b_s \oplus y`$ with $`b_s = \omega_{B_s}`$ and $`y = \omega_{r \oplus B_s} \in V_{w_s}`$. Hence*

```math
R(x) = \prod_{s} Q_s(x \oplus b_s) \cdot \prod_{k} (x \oplus x_k), \qquad Q_s(y) = \prod_{r \in \text{window } s} \big( y \oplus \omega_{r \oplus B_s} \big) \in \mathbb{F}_{2^{16}}[y],
```

*and for each window:*

- *(Transform window, $`1 < c_s < W_s`$.) One $`\mathbb{F}_{2^{16}}`$ log-domain convolution, using two FWHTs and a cached kernel spectrum, gives $`Q_s`$ on $`V_{w_s}`$ and $`Q'_s`$ at its roots; one $`\mathbb{F}_{2^{16}}`$ inverse transform gives its novel coefficients ($`\deg Q_s = c_s < W_s`$).*
- *(Full window, $`c_s = W_s`$, after verifying the points are distinct.) $`Q_s = s_{w_s}`$ in closed form, with home derivative $`1`$. At a target point $`\delta \oplus z`$, where $`\delta = \omega_{B_s \oplus B_u}`$ is the relative shift and $`z \in V_{w_u}`$, its value is $`s_{w_s}(\delta) \oplus s_{w_s}(z)`$, which is the constant $`s_{w_s}(\delta)`$ on the whole target window exactly when $`V_{w_u} \subseteq V_{w_s}`$.*
- *(Cross-evaluation.) On another window $`u`$, $`Q_s`$ is evaluated by one transform over $`V_{w_u}`$ ($`w_u \le 16`$) at the relative shift $`\delta = \omega_{B_s \oplus B_u}`$: the arithmetic stays entirely in $`\mathbb{F}_{2^{16}}`$ when $`\delta \in \mathbb{F}_{2^{16}}`$ (same epoch), uses $`\mathbb{F}_{2^{16}}`$-input / $`\mathbb{F}_{2^{32}}`$-output arithmetic otherwise, and folds into the target size only when $`\deg Q_s \ge W_u`$. On Block 0 it uses one such transform per $`V_{16}`$-coset of $`V_t`$, each at that coset's relative shift (a single transform on $`V_t`$ when $`T \le 65{,}536`$).*

*The resulting $`R`$ and $`R'`$ values equal those of the general subproduct tree bit for bit. Duplicate coordinates are rejected, not silently merged. The path applies when at least one dense window exists, the windows contain more than 32 repairs, and $`e_0 \ge \max(64, \lceil \max(V, T)/64 \rceil)`$, where $`V`$ is the total size of the transform windows. Above $`65{,}536`$ the path supports only $`T \in \{131{,}072, 262{,}144\}`$, additionally requires $`e_0 \ge T/32`$ when one $`T`$-block is touched and $`e_0 \ge \lfloor T/24 \rfloor`$ otherwise, and defers to Theorem 4.3B when that path is modeled to be cheaper.*

**Proof.** The factorization is a regrouping of the roots of $`R`$ using $`\omega_r = \omega_{B_s} \oplus \omega_{r \oplus B_s}`$ for $`r`$ in window $`s`$. Each $`Q_s`$ has its roots in $`V_{w_s} \subseteq \mathbb{F}_{2^{16}}`$, so Theorem 4.3A's three cases apply with $`T`$ replaced by $`W_s`$, except that a full window's cross-evaluation is the pointwise rule above (linearity of $`s_{w_s}`$). The cross-evaluation arithmetic follows from Theorem 3.1(3): an $`\mathbb{F}_{2^{16}}`$-coefficient polynomial evaluated on a coset $`\delta \oplus V_w`$ with $`\delta \in \mathbb{F}_{2^{16}}`$ and $`V_w \subseteq V_{16}`$ never leaves $`\mathbb{F}_{2^{16}}`$. The direction-space condition is necessary: $`Q(y) = y`$ on $`V_{17}`$ at shift $`0`$ takes the value $`v_{16} = v \notin \mathbb{F}_{2^{16}}`$, which is why Block 0 with $`T > 65{,}536`$ is split into $`V_{16}`$-cosets. ■

In the recorded straddling late-join measurements ($`S = 1408`$ B, $`50\%`$ loss, one core), locator time fell by $`4.5\times`$–$`14.7\times`$ and total decode rose by $`1.4\times`$–$`3.25\times`$ (§6.2).

### 4.6 Horizon-Free Tier-2 Emission: The Additive Epoch Rebase

By Theorem 4.1, repairs at coordinates $`\ge 65{,}536`$ are Tier-3 evaluations and a direct transform there pays $`\mathbb{F}_{2^{32}}`$ arithmetic on its lower stages. This section shows that, after one translation per $`65{,}536`$-coordinate **epoch**, every repair in the whole horizon can be produced by $`\mathbb{F}_{2^{16}}`$ transforms — with bit-identical outputs, since the same polynomial is evaluated.

Coordinate index $`c`$ belongs to epoch $`E = \lfloor c / 2^{16} \rfloor`$. Because $`\omega`$ is $`\mathbb{F}_2`$-linear, $`\omega_c = b_E \oplus z`$ with

```math
b_E = \omega_{E \cdot 2^{16}}, \qquad z = \omega_{c \bmod 2^{16}} \in V_{16} = \mathbb{F}_{2^{16}} .
```

Let $`U_b`$ denote translation, $`(U_b f)(x) = f(x \oplus b)`$. Then $`U_a U_c = U_{a \oplus c}`$, and $`P(\omega_c) = (U_{b_E} P)(z)`$.

**Theorem 4.4 (Diagonal–superset-zeta–diagonal rebase).** *Let $`P = \sum_{k < 2^m} c_k \bar{X}_k`$ with $`m \le 32`$ and let $`b \in \mathbb{F}_{2^{32}}`$. Put $`\lambda_i = s_i(b)`$, $`S = \{ i < m : \lambda_i \ne 0 \}`$, and $`w_k = \prod_{i \in S,\, k_i = 1} \lambda_i`$. Then $`U_b P = \sum_j c'_j \bar{X}_j`$ with*

```math
c'_j = w_j^{-1} \bigoplus_{k \supseteq_S j} w_k\, c_k \qquad (0 \le j < 2^m),
```

*where $`k \supseteq_S j`$ means that $`k`$ contains $`j`$ as a bit set and $`k`$ and $`j`$ differ only in positions of $`S`$. In matrix form, $`U_b = \mathrm{diag}(w)^{-1}\, Z_S\, \mathrm{diag}(w)`$ with $`Z_S`$ the superset-sum (zeta) transform over the coordinates in $`S`$.*

**Proof.** By linearity of $`s_i`$, $`s_i(x \oplus b) = s_i(x) \oplus \lambda_i`$, so

```math
\bar{X}_k(x \oplus b) = \prod_{i : k_i = 1} \big( s_i(x) \oplus \lambda_i \big) = \bigoplus_{\substack{j \subseteq k \\ k \setminus j \,\subseteq\, S}} \bar{X}_j(x) \prod_{i \in k \setminus j} \lambda_i .
```

(Terms with some $`i \in k \setminus j`$ outside $`S`$ carry the factor $`\lambda_i = 0`$.) For such $`j \subseteq k`$, $`k \cap S = (j \cap S) \sqcup (k \setminus j)`$, hence $`\prod_{i \in k \setminus j} \lambda_i = w_k / w_j`$. Summing $`c_k \bar{X}_k(x \oplus b)`$ over $`k`$ and collecting the coefficient of $`\bar{X}_j`$ gives the claim. ■

**Cost.** Build $`(w_k, w_k^{-1})`$ by subset doubling with at most $`m`$ scalar inversions; scale the rows by $`w`$ (rows with subfield weights cost less, and $`w_0 = 1`$); run $`\lvert S \rvert \le m`$ dyadic XOR sweeps (for each $`i \in S`$ and each $`j`$ with $`j_i = 0`$, $`y_j \mathrel{\oplus}= y_{j + 2^i}`$); scale by $`w^{-1}`$. No multiplication occurs inside the zeta sweeps, and no novel-to-monomial conversion is needed.

**Corollary 4.4a (Exact plane decoupling inside an epoch).** *Let $`\deg P < 2^{16}`$ and $`P_E = U_{b_E} P = \sum_j c'_j \bar{X}_j`$. Writing $`c'_j = A_j + B_j v`$ with $`A_j, B_j \in \mathbb{F}_{2^{16}}`$, every repair of epoch $`E`$ is*

```math
P(\omega_c) = A(z) + B(z)\, v, \qquad A = \sum_j A_j \bar{X}_j,\; B = \sum_j B_j \bar{X}_j \in \mathbb{F}_{2^{16}}[x], \qquad z = \omega_{c \bmod 2^{16}} .
```

*Hence the plane pairs $`(P^{(0)}, P^{(1)})`$ and $`(P^{(2)}, P^{(3)})`$ evolve as two independent $`\mathbb{F}_{2^{16}}`$ polynomials, and every one of the $`65{,}536`$ coordinates of the epoch is evaluated by $`\Phi_{16}`$ transforms with no $`\mathbb{F}_{2^{32}}`$ butterfly, for every epoch up to coordinate $`2^{32} - 1`$. The repair indices in epoch $`E`$ are $`[E\,2^{16}, (E+1)\,2^{16}) \cap [T, 2^{32})`$.*

**Proof.** For $`z \in \mathbb{F}_{2^{16}}`$ and $`j < 2^{16}`$, $`\bar{X}_j(z) \in \mathbb{F}_{2^{16}}`$ because each $`s_i`$ maps $`\mathbb{F}_{2^{16}}`$ into itself. Then $`c'_j \bar{X}_j(z) = A_j \bar{X}_j(z) + (B_j \bar{X}_j(z))\, v`$. ■

**Theorem 4.4b (Outer folding for $`T > 65{,}536`$).** *Let $`T = 2^t`$ with $`17 \le t \le 24`$ and write $`k = r + 2^{16} q`$ with $`r < 2^{16}`$. Then*

```math
P(x) = \sum_{r < 2^{16}} \bar{X}_r(x)\, A_r\big( s_{16}(x) \big), \qquad A_r(y) = \sum_{q < 2^{t - 16}} c_{r + 2^{16} q}\, \bar{X}_q(y),
```

*and on epoch $`E`$, $`s_{16}(b_E \oplus z) = s_{16}(b_E) = \omega_E`$ for every $`z \in \mathbb{F}_{2^{16}}`$. Consequently the folded polynomial $`\sum_r \bar{X}_r(x)\, A_r(\omega_E)`$ of degree $`< 2^{16}`$ agrees with $`P`$ on the whole epoch, and the fold uses only the $`\mathbb{F}_{2^{16}}`$ scalars $`\bar{X}_q(\omega_E)`$.*

**Proof.** $`\bar{X}_{r + 2^{16} q} = \bar{X}_r \prod_{i : q_i = 1} s_{16 + i} = \bar{X}_r \prod_{i : q_i = 1} s_i \circ s_{16} = \bar{X}_r \cdot (\bar{X}_q \circ s_{16})`$ by seam composition. $`s_{16}`$ is linear and vanishes on $`\mathbb{F}_{2^{16}}`$, so $`s_{16}(b_E \oplus z) = s_{16}(b_E)`$. Finally, $`b_E`$ is the element whose upper half is $`\omega_E`$ in packed form, so $`s_{16}(b_E) = \omega_E`$ by Theorem 2.1(2). ■

The fold costs $`2^{t-16} - 1`$ scalar-by-row products per output row, each an $`\mathbb{F}_{2^{16}}`$ scalar times an $`\mathbb{F}_{2^{32}}`$ payload symbol, after which Theorem 4.4 rebases the folded polynomial by $`b_E`$.

**Lemma 4.4c (Persistent leaf traversal).** *Inside an epoch, split each transform of size $`M = \min(T, 2^{16})`$ into aligned 256-point leaves. All stages $`st \ge 8`$ of these $`\mathbb{F}_{2^{16}}`$-shift transforms have $`\mathbb{F}_{2^8}`$ twiddles (Corollary 3.1a). For $`M \le 256`$ there is a single leaf and no outer work. For $`M \ge 512`$, a depth-first traversal that keeps the partially reduced right sibling at every outer level computes each outer split once; a complete traversal of all $`M/256`$ leaves therefore costs $`(M/2)(\log_2 M - 8)`$ radix-2 pairs of outer work, an average of $`128(\log_2 M - 8)`$ per leaf, instead of the $`M - 256`$ half-butterflies of an independent per-leaf evaluation.*

The rebase is worthwhile whenever its cost, amortized over an epoch, is below the $`\mathbb{F}_{2^{32}}`$-stage savings. For $`T \le 256`$ and epochs below $`32`$ (coordinates below $`2^{21}`$), Theorem 3.1(3) already leaves at most five $`\mathbb{F}_{2^{32}}`$ stages in a direct transform, and the direct transform is used instead.

**Theorem 4.5 (Plane-decoupling lower bound).** *Let $`b \in \{8, 16\}`$, $`K \ge 2`$, and let $`\mathcal{C}`$ be an $`[N, K]`$ MDS code over $`\mathbb{F}_{2^{32}}`$ that is plane-decoupled over $`\mathbb{F}_{2^b}`$: each $`\mathbb{F}_{2^b}`$ plane group of every codeword symbol depends only on the same plane group of the message, through one $`\mathbb{F}_{2^b}`$-linear $`[N, K]`$ code. Then $`N \le K + 2^b - 1`$, i.e. $`N \le K + 255`$ for $`b = 8`$ and $`N \le K + 65{,}535`$ for $`b = 16`$.*

**Proof.** Any $`K`$ symbols of $`\mathcal{C}`$ determine the message, hence each plane group of it, so the $`\mathbb{F}_{2^b}`$ code is MDS of length $`N`$ and dimension $`K`$. Shortening it on $`K - 2`$ information positions yields an $`[N - K + 2, 2]`$ MDS code over $`\mathbb{F}_{2^b}`$, whose $`N - K + 2`$ generator columns must be pairwise linearly independent, i.e. distinct points of the projective line over $`\mathbb{F}_{2^b}`$, which has $`2^b + 1`$ points. Hence $`N - K + 2 \le 2^b + 1`$. ■

Thus, for $`K \ge 2`$, no single fixed message-plane representation makes $`K + 2^b`$ coordinates all plane-decoupled; the bound is attained, e.g. for $`K = 2`$ by the columns $`(1, a)`$, $`a \in \mathbb{F}_{2^b}`$, together with $`(0, 1)`$. The bound constrains the representation, not the number or timing of arithmetic operations. The epoch rebase uses decoupled runs of one epoch ($`65{,}536`$ coordinates), within a factor $`1 + (K - 1)/65{,}536`$ of the longest length $`K + 65{,}535`$ the bound permits ($`0.39\%`$ at $`K = 256`$, $`1.56\%`$ at $`K = 1024`$). In particular, for $`K \ge 2`$ no single fixed $`\mathbb{F}_{2^8}`$- or $`\mathbb{F}_{2^{16}}`$-decoupled representation covers the full $`2^{32}`$ horizon. (For $`K = 1`$ the repetition code is plane-decoupled at every length.)

### 4.7 Horizon-Free Decoding Across Epochs

#### 4.7.1 Anchor-epoch basis shift (Theorem 4.6)

Swap-Ratio decoding (Theorem 4.2) accumulates $`g = Z' \oplus \bigoplus_{\mathrm{blk}} Y_{\mathrm{blk}}`$ in the global novel basis and evaluates $`g`$ once on $`L_0`$. A dense block in epoch $`E \ge 1`$ has a Tier-3 shift, so a direct inverse transform there pays $`\mathbb{F}_{2^{32}}`$ arithmetic. Choosing a different basis origin removes this cost.

**Theorem 4.6 (Anchor-epoch basis shift).** *Fix an anchor epoch $`E^*`$ with origin $`b^* = b_{E^*}`$, and represent every accumulated polynomial $`G`$ by its translate $`\tilde G = U_{b^*} G`$. Then:*

1. *(Derivative commutes with translation.) $`D\, U_b = U_b\, D`$ for every $`b`$; in particular $`\widetilde{Z'} = (\tilde Z)'`$.*
2. *(Dense blocks in the anchor epoch.) For a dense block with global shift $`h_b = b^* \oplus \eta`$, $`\eta \in \mathbb{F}_{2^{16}}`$, the inverse transform of its pre-scaled weights on the coset $`\eta \oplus V_t`$ is exactly $`\tilde{Y}_{\mathrm{blk}} = U_{b^*} Y_{\mathrm{blk}}`$, and the factor $`C_b = s_t(h_b)`$ is unchanged.*
3. *(Systematic block.) The inverse transform of $`z`$ on the coset $`b^* \oplus V_t`$ is $`\tilde Z`$.*
4. *(Output.) $`g(\omega_\ell) = \tilde g(\omega_\ell \oplus b^*)`$, so the erasures are read by one forward transform of $`\tilde g`$ at shift $`b^*`$, restricted to $`L_0`$.*

*Consequently, when $`T \le 65{,}536`$ (every block then lies inside one epoch), every dense block of the anchor epoch is processed with $`\mathbb{F}_{2^{16}}`$-shift transforms — two decoupled $`\mathbb{F}_{2^{16}}`$ plane-pair transforms, as in Corollary 4.4a — and with no rebase at all. For $`T > 65{,}536`$ identities (1)–(4) still hold, but a block spans several epochs and its local domain $`V_t`$ has generators outside $`\mathbb{F}_{2^{16}}`$ (for example the stage-0 twiddle $`s_0(v_{16}) = v`$ even at $`\eta = 0`$), so the two-transform conclusion does not apply. In every case the prescale uses the global $`C_b = s_t(h_b)`$.*

**Proof.** (1) The formal derivative satisfies the chain rule, and $`\frac{d}{dx}(x \oplus b) = 1`$, so $`\frac{d}{dx} f(x \oplus b) = f'(x \oplus b)`$. (2) Let $`F`$ be the inverse transform on $`\eta \oplus V_t`$ of the samples $`\tilde w_i`$ taken at $`h_b \oplus \omega_i`$; then $`F(\eta \oplus \omega_i) = \tilde w_i = Y_{\mathrm{blk}}(h_b \oplus \omega_i)`$, and $`h_b \oplus \omega_i = b^* \oplus (\eta \oplus \omega_i)`$, so $`F`$ and $`U_{b^*} Y_{\mathrm{blk}}`$ agree on $`T`$ points and both have degree $`< T`$. $`C_b`$ depends only on the global coset. (3) $`\tilde Z(b^* \oplus \omega_m) = Z(\omega_m) = z_m`$. (4) Definition of $`U_{b^*}`$. ■

**Corollary 4.6a (Chained multi-epoch accumulation).** *Write $`F_E = U_{b_E} G_E`$ for the contribution $`G_E`$ of the dense blocks of epoch $`E`$, accumulated in that epoch's own basis. Then*

```math
U_{b_A \oplus b_B} F_A \oplus F_B = U_{b_B}\big( G_A \oplus G_B \big).
```

*Ordering the touched epochs with the anchor last, a single accumulator is translated once per non-anchor epoch, by $`b_{E_{\mathrm{cur}}} \oplus b_{E_{\mathrm{next}}} = b_{E_{\mathrm{cur}} \oplus E_{\mathrm{next}}}`$ (Theorem 4.4), and ends in the anchor basis $`U_{b^*}\big(\bigoplus_E G_E\big)`$; no extra accumulation buffer is needed.*

**Proof.** $`U_{b_B} U_{b_A \oplus b_B} = U_{b_A}`$, and translation is linear. ■

An epoch run is chained only if the transform work it saves exceeds the cost of one rebase sweep; the blocks of a non-qualifying run are transformed directly with $`\mathbb{F}_{2^{32}}`$ arithmetic at their relative shift $`h_b \oplus b^*`$. Anchor selection applies only when $`T \le 65{,}536`$; the anchor is the epoch that maximizes the modeled savings, and epoch $`0`$, which keeps the systematic block and the output evaluation in $`\mathbb{F}_{2^{16}}`$, receives credit for that. When $`T \le 65{,}536`$ and the anchor is epoch $`0`$, the systematic block itself is processed as two $`\mathbb{F}_{2^{16}}`$ plane-pair transforms (Theorem 4.1).

#### 4.7.2 Direct fusion of a few sparse repairs (Proposition 4.7)

A late-join window usually leaves a few repairs outside the dense blocks (for example a handful of points clipped by an epoch or block boundary).

**Proposition 4.7 (Dense decode with direct sparse terms).** *Let the selected repairs split into dense blocks and $`k_s`$ sparse points $`r_1, \dots, r_{k_s}`$. With $`g`$ accumulated from the systematic block and the dense blocks only,*

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[\, g(\omega_\ell) \;\oplus\; \bigoplus_{j=1}^{k_s} \frac{w_{r_j}}{\omega_\ell \oplus \omega_{r_j}} \right], \qquad w_r = \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)} .
```

*For $`k_s \le \tau_{\mathrm{sp}}`$ the bracketed sparse term is an $`e_0 \times k_s`$ Cauchy product added to each evaluated output tile before the final scale, so a few clipped repairs no longer force the general hybrid path.*

**Proof.** This is form 2 of Theorem 4.2 with the repair sum split into dense and sparse parts; the dense part is absorbed by Theorem 4.2(5) and the systematic part by $`Z'`$. ■

Recorded straddling late-join cases improved total decode by $`1.4\times`$–$`3.25\times`$ when Theorems 4.3C, 4.6, and Proposition 4.7 were combined (§6.2).

### 4.8 Memory Independence of the Horizon and Thread-Independent Determinism

- **Encoder memory** is $`O(T L)`$ for the coefficient planes, plus a small aligned-coset cache, plus — for epoch emission — two $`M`$-row plane-pair buffers ($`M = \min(T, 2^{16})`$) for the rebased polynomial when $`t \ge 1`$, plus two more $`M`$-row traversal buffers when $`M \ge 32`$.
- **Decoder memory** is independent of the largest received coordinate, even at $`2^{32} - 1`$: $`O(T L)`$ packet staging plus per-worker transform slabs, a scalar subproduct-tree pool of $`K(\lceil \log_2 K \rceil + 2) + (2K + 1)`$ coefficients ($`14{,}337`$ at $`K = 1024`$), and a sparse frequency pool of $`4T(\log_2 T + 2)`$ elements, plus node metadata.
- **Determinism.** All field arithmetic is exact. Parallel workers partition disjoint byte lanes, plane groups, or coset blocks and join before results are consumed. For fixed $`(K, S)`$, source bytes, and packet identifiers, encoded packets and decoded outputs are bit-identical for every worker count and every instruction-set backend, including an encoder and a decoder using different worker counts.

The exact encoder workspace formula with a worked example, and the decoder estimator terms, are in [code_math.md §4.8](code_math.md#48-workspace-formulas).

---

## 5. Mode 2: Zero-Delay Causal Sliding-Window Coding

### 5.1 The Causal Cauchy Parity Model

Mode 2 protects a stream $`D_0, D_1, \dots`$ (consecutive sequence numbers, bounded by $`2^{64} - 33`$) over a causal window $`[W_{\mathrm{start}}, W_{\mathrm{end}})`$ of width at most $`W \le 16{,}384`$. The sender may emit a repair immediately after any source packet; there is no block-buffering delay. For consistent covering equations with coefficient matrix $`A`$, all missing symbols are uniquely determined exactly when $`A`$ has full column rank for unrestricted symbols, or when $`\ker A \cap U = \{0\}`$ for inputs restricted to a subspace $`U`$. The decoder may require additional repairs. Sequence numbers map cyclically into the 15-dimensional subspace $`V_{15} \subset \mathbb{F}_{2^{16}}`$ through the 15-bit *index* (bit 15 of the index is zero; this is not a statement about bit 15 of the field element — for example index $`512`$ maps to $`\omega_{512} = \mathtt{0xBC00}`$):

```math
y(\mathrm{seq}) = \omega_{\mathrm{seq} \bmod 2^{15}} \in V_{15} .
```

Since $`W \le 16{,}384 < 32{,}768 = \lvert V_{15} \rvert`$, the source coordinates in any window are pairwise distinct. Encoder-generated repair coordinates lie outside $`V_{15}`$ (repair indices below $`2^{16}`$ for the $`\mathbb{F}_{2^{16}}`$ parity field and below $`2^{24}`$ for $`\mathbb{F}_{2^{32}}`$); an externally supplied repair may use an index whose element $`x_r`$ lies in $`V_{15}`$ provided $`x_r`$ avoids every source coordinate it covers. A repair at coordinate $`x_r`$ covering $`[L_r, U_r)`$ is

```math
P_r = \bigoplus_{j = L_r}^{U_r - 1} \frac{D_j}{x_r \oplus y(j)} .
```

Repairs carry $`n_p \lceil S / n_p \rceil`$ bytes, where $`n_p = 2`$ half-planes for the $`\mathbb{F}_{2^{16}}`$ parity field and $`n_p = 4`$ quarter-planes for $`\mathbb{F}_{2^{32}}`$; source packets carry exactly $`S`$ bytes. At each lane, the $`n_p`$ plane bytes jointly form one parity-field symbol. Known padding can restrict its possible values; the recovery statements below are for unrestricted field symbols. (The repair header and its validation rules are specified in [code_math.md §5.1](code_math.md#51-wire-format-and-validation).)

### 5.2 Theorem 5.1: Origin-Translated Subspace-Cauchy Chunk Factorization

Direct accumulation over $`W = 16{,}384`$ sources costs $`O(W)`$ vector multiplies per repair. Mode 2 instead groups sources into dyadically aligned chunks of size $`G = 2^g \in [16, 256]`$ whose *unshifted* transforms use only $`\mathbb{F}_{2^8}`$ twiddles ($`0.50`$ base multiplies per byte per stage on every decoupled byte plane), while the plane groups represent elements of the configured parity field.

**Theorem 5.1 (Origin-Translated Subspace-Cauchy Factorization).** *Let $`[\beta_0, \beta_0 + G)`$ be an aligned chunk ($`G \mid \beta_0`$) that does not cross a multiple of $`2^{15}`$, so $`y(\beta_0 + t) = o \oplus \omega_t`$ with $`o = \omega_{\beta_0 \bmod 2^{15}}`$ for $`0 \le t < G`$. Let $`\tilde D`$ be the inverse transform of $`(D_{\beta_0}, \dots, D_{\beta_0 + G - 1})`$ on $`V_g`$ at shift $`0`$ (all twiddles in $`\mathbb{F}_{2^8}`$ for $`G \le 256`$). For every parity coordinate $`x_r \notin o \oplus V_g`$, with $`Z = x_r \oplus o`$,*

```math
\bigoplus_{t=0}^{G-1} \frac{D_{\beta_0 + t}}{x_r \oplus y(\beta_0 + t)} = \bigoplus_{t=0}^{G-1} \frac{D_{\beta_0 + t}}{Z \oplus \omega_t} = \frac{\tilde D(Z)}{s_g(Z)} .
```

*No derivative, coefficient reversal, or extra scaling constant is needed.*

**Proof.** $`\tilde D`$ is the unique polynomial of degree $`< G`$ with $`\tilde D(\omega_t) = D_{\beta_0 + t}`$, and $`s_g = \prod_{z \in V_g}(x \oplus z)`$ has $`s'_g \equiv 1`$. Lagrange interpolation over $`V_g`$ gives $`\tilde D(Z) = s_g(Z) \bigoplus_t D_{\beta_0 + t} / (Z \oplus \omega_t)`$, and $`Z \notin V_g`$ gives $`s_g(Z) \ne 0`$. ■

**Why chunks have $`G \ge 16`$.** Repairs are emitted in aligned micro-cosets $`\gamma_m \oplus V_p`$ of size $`B_p = 2^p = 16`$, so $`x_r = \gamma_m \oplus \omega_q`$ ($`0 \le q < 16`$) and $`Z_q = h \oplus \omega_q`$ with $`h = \gamma_m \oplus o`$. Then

```math
s_g(Z_q) = s_g(h) \oplus s_g(\omega_q).
```

- If $`g \ge p`$, every $`\omega_q \in V_4 \subseteq V_g`$ gives $`s_g(\omega_q) = 0`$, so $`s_g(Z_q) = s_g(h) \ne 0`$ is the same for all 16 parities.
- If $`g < p`$, $`s_g(\omega_q)`$ takes $`2^{p-g}`$ distinct values (including $`0`$), so for a disjoint coset the 16 denominators are nonzero but not shared. Chunks are therefore committed only for $`G \ge 16`$, aligned to the 16-packet grid (larger chunks are unions of aligned 16-packet chunks), so at most 15 packets at each window edge are accumulated directly; this preserves zero-delay emission without splitting denominators.

### 5.3 Theorem 5.2: The Single-Read Weighted Fold

Folding a committed 256-chunk down to 16 parities with four upper sub-coset stages ($`256 \to 128 \to 64 \to 32 \to 16`$) moves $`3(128 + 64 + 32 + 16) = 720`$ logical rows per chunk ($`752`$ if a separate $`s_g(h)^{-1}`$ scale reads and writes the 16 output rows). Factoring out the upper novel-basis constants replaces all of this with one weighted read.

**Theorem 5.2 (Single-read weighted fold).** *Let a chunk of size $`G = 2^g`$ ($`4 \le g \le 8`$) have unshifted coefficients $`d_0, \dots, d_{G-1}`$ and coset shift $`h = \gamma_m \oplus o`$. Since $`s_i(h \oplus \omega_u) = s_i(h)`$ for every $`i \ge 4`$ and $`u < 16`$, $`\bar{X}_{16t+j}(h \oplus \omega_u) = \bar{X}_j(h \oplus \omega_u) \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}}`$, and*

```math
\lambda_t = s_g(h)^{-1} \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}} \quad (0 \le t < G/16), \qquad p_j = \bigoplus_{t=0}^{G/16 - 1} \lambda_t\, d_{16t + j} \quad (0 \le j < 16),
```

*after which one 16-point forward transform of $`p`$ at shift $`h`$ is added into the coset's accumulator.*

**Proof.** With $`k = 16t + j`$, $`\tilde D(h \oplus \omega_u) / s_g(h) = \bigoplus_{j} \bar{X}_j(h \oplus \omega_u) \bigoplus_t \lambda_t d_{16t+j} = \bigoplus_j p_j \bar{X}_j(h \oplus \omega_u)`$, which is the forward transform of $`p`$ at shift $`h`$, evaluated at $`u`$. ■

- **Traffic.** In the upper-fold row model at $`G = 256`$ the fold moves $`272`$ instead of $`720`$ rows per chunk ($`2.65\times`$); at $`W = 16{,}384`$ with $`S = 1408`$ B that saves about $`38.5`$ MiB per rebuild of the 64 chunks.
- **Flat chunks versus a dyadic ramp.** A Bentley–Saxe ramp ([Bentley & Saxe, 1980](#ref-bs1980)) re-transforms arriving packets through $`16 \to 32 \to \dots \to 1024`$. In the benchmarked ramp, sibling merges above $`G = 256`$ recompute a fresh inverse transform because the shifted right half needs translation; that is the benchmarked implementation's choice, not a mathematical lower bound. The flat schedule runs one size-256 transform per chunk. Experiment 5 (§6.1) measured the flat schedule faster on throughput and on every tail-latency statistic it recorded.

**Worked example (Theorems 5.1–5.2, $`G = 32`$, $`B_p = 16`$, $`\gamma = v_{15} = \mathtt{0x8400}`$).** Take the chunk $`[0, 32)`$ with byte values $`D_t = (37t + 11) \bmod 256`$ and parity anchor $`\gamma = \omega_{\mathtt{0x8000}} = \mathtt{0x8400}`$.

1. The unshifted inverse transform on $`V_5`$ uses $`\mathbb{F}_{2^8}`$ twiddles, so all 32 coefficients of $`\tilde D`$ are bytes.
2. In $`\mathbb{F}_{2^{16}}`$: $`s_4(\mathtt{0x8400}) = \mathtt{0x0CC2}`$ and $`s_5(\mathtt{0x8400}) = \mathtt{0x5C19}`$, so $`\lambda_0 = \mathtt{0x5C19}^{-1} = \mathtt{0xDE3A}`$ and $`\lambda_1 = \lambda_0\, s_4(h) = \mathtt{0x12A0}`$.
3. Folding $`p_j = \lambda_0 \tilde D_j \oplus \lambda_1 \tilde D_{16+j}`$ and transforming at shift $`\mathtt{0x8400}`$ gives $`P[0] = \mathtt{0x20B4}`$ and $`P[1] = \mathtt{0xD9BC}`$, matching the direct sum $`\bigoplus_{t} D_t / ((\mathtt{0x8400} \oplus \omega_q) \oplus \omega_t)`$ in all 16 slots.

### 5.4 Keyed Parity Cosets and the 8×8 F4 Syzygy

Source indices occupy $`[0, 2^{15})`$ (mapping into $`V_{15}`$) and encoder-generated parity micro-cosets lie in the disjoint upper half, which guarantees $`x_r \ne y(\mathrm{seq})`$ and $`s_g(h) \ne 0`$. The $`\mathbb{F}_{2^{16}}`$ parity field is the default for every window size; $`\mathbb{F}_{2^{32}}`$ is an explicit option.

- **$`\mathbb{F}_{2^{16}}`$ parities (two half-planes).** The $`2{,}048`$ disjoint cosets of $`V_4`$ inside $`v_{15} \oplus V_{15}`$ are visited by a keyed odd-stride permutation,

```math
\gamma_m = v_{15} \oplus \omega_{16\, ((k_{\mathrm{odd}}\, m + k_{\mathrm{off}}) \bmod 2048)}, \qquad k_{\mathrm{odd}} \text{ odd},
```

  so coordinates repeat only after $`2{,}048`$ anchors, i.e. $`32{,}768`$ parity coordinates.
- **$`\mathbb{F}_{2^{32}}`$ parities (four quarter-planes).** $`524{,}288`$ disjoint cosets of $`V_4`$ inside $`v_{23} \oplus V_{23}`$ (period $`8{,}388{,}608`$ coordinates), while chunk transforms still use $`\mathbb{F}_{2^8}`$ twiddles.

**Why a keyed permutation.** With random hashing into the $`2{,}048`$ anchors, a birthday collision appears after about $`\sqrt{2048} \approx 45`$ batches; reusing a coordinate duplicates a row whenever the support also matches. Any odd-stride permutation — keyed or not, e.g. $`k_{\mathrm{odd}} = 1`$, $`k_{\mathrm{off}} = 0`$ — is collision-free within one period; keying is a design choice. Experiment 1 ($`13.8`$ million trials) compared the chosen permutation with random hashing:

- **Continuous windows** ($`900{,}000`$ staircases at $`B_p = 1`$ and $`900{,}000`$ at $`B_p = 16`$, both fields evaluated on each): at $`B_p = 16`$ the $`\mathbb{F}_{2^{16}}`$ code stalled at exactly $`+0`$ extra repairs in $`16 / 900{,}000`$ cases ($`1.78 \times 10^{-5}`$), never with one additional covering repair, and the $`\mathbb{F}_{2^{32}}`$ code never stalled at $`+0`$.
- **Staggered multi-burst windows** ($`2.7`$ million trials per micro-coset size and field, over $`W \in \{256, 1024, 4096\}`$, losses of $`5`$, $`15`$, and $`30`$ percent, bursts $`E \in \{16, 64, 128\}`$):

| $`B_p`$ | $`\mathbb{F}_{2^{16}}`$, keyed, $`+0`$ | $`\mathbb{F}_{2^{16}}`$, keyed, $`+1`$ covering | $`\mathbb{F}_{2^{32}}`$, keyed, $`+0`$ | $`\mathbb{F}_{2^{32}}`$, keyed, $`+1`$ covering | $`\mathbb{F}_{2^{16}}`$, random hash, $`+0`$ ($`E = 128`$) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | $`1.89 \times 10^{-5}`$ (51) | 0 | 0 | 0 | $`3.27 \times 10^{-2}`$ |
| 4 | $`2.70 \times 10^{-5}`$ (73) | 0 | $`3.70 \times 10^{-7}`$ (1) | 0 | $`1.20 \times 10^{-2}`$ |
| 8 | $`2.37 \times 10^{-5}`$ (64) | 0 | $`3.70 \times 10^{-7}`$ (1) | 0 | $`7.07 \times 10^{-3}`$ |
| **16 (default)** | **$`2.11 \times 10^{-5}`$ (57)** | **0** | **0** | **0** | $`3.89 \times 10^{-3}`$ |

At $`B_p = 16`$ one additional *ordinary* (tail-causal, not covering) repair still left $`41 / 2{,}700{,}000`$ stalls.

**The 8×8 field-independent syzygy.** The two $`\mathbb{F}_{2^{32}}`$ stalls at $`B_p \in \{4, 8\}`$ are explained by an $`8 \times 8`$ masked staircase over two $`V_2`$-cosets whose determinant vanishes over *every* extension of $`\mathbb{F}_{2^8}`$ (rank $`7`$ regardless of field size); the observed additional covering repair cleared it — a covering repair row $`a`$ clears it exactly when $`a \cdot v \ne 0`$ for the null vector $`v`$ below. A reproducible witness over $`\mathbb{F}_{2^8}`$ (invariant under embedding): erased sources $`(2, 6, 9, 10, 11, 13, 14, 15)`$, repairs at coordinates $`128, \dots, 131`$ covering all eight, and repairs at $`144, \dots, 147`$ covering the last six. The masked Cauchy matrix has rank exactly $`7`$, with right null vector $`[\mathtt{0x81}, \mathtt{0x13}, \mathtt{0x7F}, \mathtt{0x43}, \mathtt{0x3C}, \mathtt{0x5C}, \mathtt{0x5D}, \mathtt{0x01}]`$.

### 5.5 The Three-Stage Causal Decoder

```mermaid
flowchart TD
    Rx["Incoming source or repair batch"] --> S12["Stages 1 and 2: cancel intact and damaged aligned chunks (Theorems 5.1, 5.2) or cancel directly"]
    S12 --> S3a["Stage 3a: degree-one peeling, O(S) solve plus O(dS) propagation"]
    S3a -->|"all resolved, or fewer than 2 active equations"| Out["Return; emit committed recoveries, if any"]
    S3a --> Dup["Same-coordinate duplicate pruning and endpoint-difference peeling"]
    Dup -->|"endpoint shrinkage"| S3a
    Dup -->|"no shrinkage, fewer than 2 descriptors"| Out
    Dup -->|"no shrinkage, at least 2 descriptors"| Comp{"Next unexamined component?"}
    Comp -->|"Yes"| S3b{"Width-k support with at least k distinct coordinates?"}
    S3b -->|"Yes"| B3b["Stage 3b: closed-form Cauchy burst solve (Theorem 5.3)"]
    B3b -->|"progress"| S3a
    S3b -->|"No"| EarlyWait{"Common support, distinct coordinates, m < E?"}
    EarlyWait -->|"Yes"| Comp
    EarlyWait -->|"No"| S3c["Stage 3c: bounded pivoted elimination, interior Hall scans, multi-block Schur complement"]
    S3c -->|"progress"| S3a
    S3c -->|"no progress"| Comp
    Comp -->|"No, all components exhausted without progress"| CSR["Final same-coordinate cycle check and singleton extraction"]
    CSR -->|"progress"| S3a
    CSR -->|"no progress"| Wait["No progress: await new information"]
```

- **Stages 1 and 2 (chunk cancellation).** An intact aligned chunk is cancelled from the covering repairs through Theorems 5.1 and 5.2. A damaged chunk qualifies when more than a third of its rows are known and a valid coset exists; its absent rows are zeroed and a fresh transform is computed. Previously computed chunk transforms may be reused and corrected for newly known rows directly. Ineligible chunks and unaligned edge fragments are cancelled directly.
- **Stage 3a (peeling).** An equation with one unknown is solved in $`O(S)`$ by multiplying by $`(x_r \oplus y_e)`$; propagating the solution into $`d`$ incident equations costs $`O(dS)`$ plus discovery. Afterwards, duplicate equations with identical coordinate and support are checked for consistency and retired, and pairs with the same coordinate whose supports differ by an endpoint are subtracted to expose new degree-one equations ($`O(m \log m)`$ descriptor work plus up to $`O(mS)`$ payload work per pass).
- **Stage 3b (closed-form burst solve, Theorem 5.3).** For a closed block of $`E`$ unknowns $`\{y_b\}`$ covered by at least $`E`$ equations with distinct coordinates and identical support, select exactly $`E`$ distinct repair rows $`\{x_a\}`$ and set $`A(z) = \prod_{a} (z \oplus x_a)`$ and $`B(z) = \prod_b (z \oplus y_b)`$. Then

```math
D_b = r_{y_b} \bigoplus_{a=0}^{E-1} \frac{d_{x_a}\, R_a}{y_b \oplus x_a}, \qquad r_y = \frac{A(y)}{B'(y)}, \qquad d_x = \frac{B(x)}{A'(x)} .
```

  The direct product costs $`E^2`$ payload multiply-accumulates and $`E^2`$ reciprocal entries ($`1{,}048{,}576`$ at $`E = 1024`$). For larger bursts the rows and unknowns are grouped into occupied cosets of $`V_4`$, $`\mathcal{C}_m = \gamma_m \oplus V_4`$ and $`\tilde{\mathcal{C}}_c = \delta_c \oplus V_4`$ (each coset key obtained by clearing the low four bits of the coordinate *index*), and the product is compressed by globally shifted 16-point transforms.

**Theorem 5.3 (Two-sided coset-compressed Cauchy apply).** *Let $`a_m = s_4(\gamma_m)`$ and $`b_c = s_4(\delta_c)`$, where $`s_4(z) = z^{16} \oplus z`$, $`\ker s_4 = V_4`$, $`s'_4 \equiv 1`$. For each occupied repair coset $`\mathcal{C}_m`$ let $`W_m[q] = d_{\gamma_m \oplus \omega_q} R_{\gamma_m \oplus \omega_q}`$ on present slots and $`0`$ on absent ones, and let $`C_m[0..15]`$ be its inverse transform at shift $`\gamma_m`$ (global novel basis).*

1. *(Compression.) If $`a_m \ne b_c`$ for all $`(m, c)`$, then*

```math
\bigoplus_{a=0}^{E-1} \frac{d_{x_a} R_a}{(\delta_c \oplus \omega_u) \oplus x_a} = \mathrm{FFT}_{16,\ \text{shift } \delta_c}\!\left[ \Big( \bigoplus_{m} \frac{C_{m, j}}{b_c \oplus a_m} \Big)_{j = 0}^{15} \right]_u .
```

   *The middle step is one $`K_y \times K_x`$ Cauchy product over all 16 channels: $`16 K_x K_y`$ payload multiply-accumulates and $`K_x K_y`$ reciprocal entries. With full cosets on both sides ($`K_x = K_y = E/16`$) that is $`1/16`$ of the direct payload work and $`1/256`$ of its reciprocal entries. The guard is necessary: a coset key can coincide with an erased source's key while every point denominator is valid, e.g. $`(\omega_3 \oplus \omega_4)^{-1} = \mathtt{0x0D}`$ exists although $`s_4(\omega_3) = s_4(\omega_4) = 0`$; then the direct solver is used.*
2. *(Full-coset scale absorption.) When both sides consist of full cosets, $`A(z) = F_A(s_4(z))`$ and $`B(z) = F_B(s_4(z))`$ are polynomials of degree $`E/16`$ in $`s_4(z)`$, and the scales $`r_c = F_A(b_c) / F'_B(b_c)`$ and $`d_m = F_B(a_m) / F'_A(a_m)`$ fold into $`H_{c, m} = r_c d_m / (b_c \oplus a_m)`$, eliminating all $`2E`$ payload scaling passes.*
3. *(Flag isomorphism.) For $`0 \le r \le 28`$, $`s_4(V_{4+r}) = V_r`$ exactly, and $`V_{4+r} / V_4 \cong V_r`$; e.g. $`s_4(V_{15}) = V_{11}`$, of size $`2{,}048`$. Individual basis images can differ across seams ($`s_4(v_8) = \mathtt{0x4F} \ne v_4 = \mathtt{0xAE}`$), but the subspace images are exact.*

**Proof.** On $`\mathcal{C}_m`$ the vanishing polynomial is $`L_m(z) = s_4(z) \oplus a_m`$ with $`L'_m \equiv 1`$, so the interpolant $`Q_m(z) = L_m(z) \bigoplus_q W_m[q] / (z \oplus \gamma_m \oplus \omega_q)`$ has global coefficients $`C_m`$. At $`z = \delta_c \oplus \omega_u`$, $`L_m(z) = b_c \oplus a_m \ne 0`$, hence $`\bigoplus_q W_m[q] / (z \oplus \gamma_m \oplus \omega_q) = Q_m(z) / (b_c \oplus a_m)`$; summing over $`m`$ and moving the linear shifted transform outside the sum gives (1). For (2), $`A'(z) = F'_A(s_4(z))\, s'_4(z) = F'_A(s_4(z))`$ is constant on each full coset. For (3), $`s_r \circ s_4 = s_{r+4}`$ gives $`s_4(V_{4+r}) \subseteq V_r`$, and $`\ker s_4 = V_4`$ gives $`\dim s_4(V_{4+r}) = r`$. ■

- **Stage 3c (masked systems).**
  - *Common-support wait.* After scanning a component, if it has identical full support and distinct coordinates but only $`m < E`$ equations, the decision (constant time once the scan is done) skips elimination and moves to the next component; another component can still recover packets in the same call.
  - *Bounded pivoted elimination.* Staggered windows create structural zeros outside $`[L_r, U_r)`$, and a masked Cauchy matrix can then be rank-deficient even with distinct coordinates and a perfect Hall matching. The initial matrix has these structural zeros, and pivoted Gauss–Jordan elimination, bounded to $`\min(W, 1024)`$ unknowns, tracks the fill-in it creates; and interior Hall scans emit determined interior and prefix unknowns mid-burst. A component that makes no progress yields to the next one (a bounded pass need not establish full rank).
  - *Multi-block Schur complement.* For a component wider than the elimination bound that contains maximal unmasked dense Cauchy blocks $`C_{BB}`$, eliminate them in closed form through $`S = D - C_{AB} C_{BB}^{-1} C_{BA}`$ without forming an $`O(E^2)`$ dense matrix.
  - *Same-coordinate cycle check.* When all components are exhausted without progress, equations sharing a coordinate $`x_r`$ (their interval differences carry the exact factor $`1/(x_r \oplus y)`$) form a spanning forest over the compressed interval endpoints. Every fundamental cycle is checked against a one-row buffer (contradictory cycles are rejected), and any exact one-gap path singleton is extracted, verified, and fed back to peeling.
  - *Transactions and integrity.* Each component's operations are logged reversibly, and evicted state is copied before reuse. Before committing recoveries, the decoder verifies the zero padding at byte offsets $`[S, n_p \lceil S/n_p \rceil)`$ and the residual of every equation that becomes fully known. A repair whose window is retained and already fully known is checked for consistency, and conflicting duplicate source packets are rejected while retained.

**Worked example (rank deficiency despite a Hall matching, $`W = 16`$).** Sources $`(0, 1, 2) \mapsto y = (\mathtt{0x00}, \mathtt{0x01}, \mathtt{0xBC})`$ carry $`D = (\mathtt{0x01}, \mathtt{0x02}, \mathtt{0x03})`$. Four externally supplied repairs at coordinates $`(128, 132, 160, 185) \mapsto x = (\mathtt{0x84}, \mathtt{0xD8}, \mathtt{0xDE}, \mathtt{0x7D})`$ cover $`[0, 2)`$, $`[0, 3)`$, $`[1, 3)`$, $`[1, 3)`$, giving right-hand sides $`(\mathtt{0x70}, \mathtt{0x42}, \mathtt{0x3C}, \mathtt{0x21})`$. Over $`\mathbb{F}_{2^8}`$ (and identically after embedding), the first three equations form

```math
M_{\mathrm{sing}} = \begin{pmatrix} \mathtt{0x96} & \mathtt{0x73} & \mathtt{0x00} \\ \mathtt{0x94} & \mathtt{0x8B} & \mathtt{0x49} \\ \mathtt{0x00} & \mathtt{0x6B} & \mathtt{0xAF} \end{pmatrix}, \qquad \det M_{\mathrm{sing}} = \mathtt{0x00}, \qquad \det \begin{pmatrix} \mathtt{0x96} & \mathtt{0x73} \\ \mathtt{0x94} & \mathtt{0x8B} \end{pmatrix} = \mathtt{0x11} \ne 0 .
```

The coordinates are distinct and a Hall matching exists, yet the rank is $`2`$ and no unknown is determined. The fourth repair (coordinate $`185`$, $`\omega_{185} = \mathtt{0x7D}`$, support $`[1, 3)`$) replaces row 3 by $`(\mathtt{0x00}, \mathtt{0xA1}, \mathtt{0x28})`$; then $`\det M_{\mathrm{full}} = \mathtt{0xE3} \ne 0`$ and $`D`$ is recovered exactly.

### 5.6 Memory and Deterministic Replay

- **Memory.** The decoder keeps a source history ring of $`\mathrm{next\_pow2}(\mathrm{clamp}(hW, 256, 65536))`$ slots ($`h`$ windows of history, default $`h = 2`$), a store of retained equations whose default capacity is $`\max(2W, 256)`$ (a positive override $`c`$ gives $`\max(16, c)`$, with valid overrides up to $`65{,}536`$), chunk transform caches, and a bounded scratch arena sized for the larger of the chunk-cancellation and Stage-3 peaks plus the transaction logs. Every buffer is a function of the configuration, independent of the stream length.
- **Determinism.** For a fixed configuration, source payloads, repair coordinates, and arrival and window-advance order, repairs and recovered outputs are bit-identical across worker counts and instruction-set backends.

Capacity formulas and the decoder scratch formula are in [code_math.md §5.6](code_math.md#56-mode-2-workspace).

---

## 6. Empirical Calibration and Optimization Ledger

The dispatch thresholds referred to in §3–§5 were calibrated on an idle 64-core AMD Ryzen Threadripper 9980X (Zen 5; 8 CCDs of 8 cores; 32 MiB L3 per CCD; 1 MiB 16-way L2 and 48 KiB 12-way L1d per core) with an isolated experiment suite. Each timed suite runs representative correctness checks before its sweep. Raw logs, result files, and the threshold definitions are listed in [code_math.md §6](code_math.md#6-calibration-data-and-provenance).

### 6.1 The Six Calibration Experiments

| Exp | Question | Result and adopted rule |
| :---: | :--- | :--- |
| 1 | Mode 2 parity field and anchor placement at $`B_p = 16`$ ($`13.8`$ M trials: $`10.8`$ M staggered, $`1.8`$ M continuous, $`1.2`$ M hashing diagnostics) | Keep the two-plane $`\mathbb{F}_{2^{16}}`$ parity field as default for all $`W`$, with keyed period-unique anchors. Staggered: $`57 / 2.7`$ M stalls at $`+0`$, $`41 / 2.7`$ M with one ordinary extra repair, $`0 / 2.7`$ M with one covering repair. Continuous at $`B_p = 16`$: $`16 / 900`$ k at $`+0`$, $`0 / 900`$ k with one covering repair; $`\mathbb{F}_{2^{32}}`$: $`0 / 900`$ k at $`+0`$. Random hashing stalled in $`0.389`$–$`3.27`$ percent of the $`E = 128`$ cells. $`\mathbb{F}_{2^{32}}`$ remains an option ($`0 / 2.7`$ M staggered at $`+0`$). |
| 2 | Non-power-of-two $`K`$: dyadic Newton interpolation versus a pruned size-$`T`$ inverse transform | Calibration only (no production use). Dyadic wins for $`\mathrm{popcount}(K) \le 2`$ ($`1.05`$–$`1.57\times`$ on the transform; $`1.89`$–$`3.68\times`$ on eligible 256-repair emission) and for $`\mathrm{popcount}(K) = 3`$ with $`K/T \le 0.62`$ at $`S \ge 16`$ KiB; the pruned transform wins by $`1.22`$–$`5.76\times`$ for $`\mathrm{popcount}(K) \ge 4`$. |
| 3 | Conjugate-orbit additive FFT ($`0.50`$ multiplies per byte) versus the tower transforms $`\Phi_{16}`$ / $`\Phi_{32}`$ | Disable the orbit transform in every tier: $`\Phi_{16}`$ / $`\Phi_{32}`$ is faster by $`1.54`$–$`2.56\times`$ (Tier 2) and $`3.33`$–$`4.75\times`$ (Tier 3), because per-coset orbit folding consumed $`43.8`$–$`80.3`$ percent of the orbit transform's time. |
| 4 | Mode 1 decode crossovers among Regimes A-direct, A-residual, and B | A-direct for $`1 \le e_0 \le \tau_{\mathrm{direct}}`$ ($`8 / 16 / 32`$ at $`K = 1\mathrm{K} / 4\mathrm{K} / 16\mathrm{K}`$, $`S = 1408`$ B; $`8 / 32 / 32`$ at $`S = 64`$ KiB, GFNI). A-residual beat B by $`1.32`$–$`2.14\times`$ on the displayed $`K = 4096`$, $`S = 1408`$ B, AVX2+GFNI slice ($`1.05`$–$`4.47\times`$ over all recorded residual-band cells) up to $`\tau_{\mathrm{residual}}`$. Production dispatch follows §4.4. |
| 5 | Mode 2 schedule: flat 256-chunk ring versus a dyadic ramp $`16 \dots 1024`$ | Flat schedule by default for all $`W`$, with effective chunk caps (in packets) of $`16`$ for $`W \le 128`$, $`\min(g_{\mathrm{cfg}}, 2^{\lfloor \log_2 \lfloor W/2 \rfloor \rfloor})`$ for $`128 < W < 512`$, and $`g_{\mathrm{cfg}}`$ for $`W \ge 512`$. Across all six paired cells: $`+24`$ to $`+76`$ percent throughput; $`13.03`$–$`58.0\times`$ lower source-add p99; $`1.7`$–$`2.5\times`$ lower source-add p99.9; $`1.03`$–$`5.85\times`$ lower full-tick p99. Full-tick p99.9 improved $`1.47\times`$, $`1.02\times`$, $`1.74\times`$ at $`W = 1024, 4096, 16384`$ on AVX2+GFNI, and $`1.61\times`$, $`1.10\times`$, $`1.60\times`$ on AVX2. |
| 6 | Partitioning one transform across CCDs and cores | Thread caps by footprint: 1 thread below 256 KiB, at most 8 (one CCD) below 16 MiB, 16 below 20 MiB, 32 below 48 MiB, up to 64 above. With enough 256-byte column slabs per worker, barrier-free column slabs win: at $`K = 4096`$, $`S = 65{,}536`$, $`3.32\times`$ at 32 threads (256 B slabs, $`26.12`$ GB/s) and $`4.07\times`$ at 64 threads (512 B slabs) over coset blocks. For MTU packets, quarter-plane coset blocks win: at $`K = 16{,}384`$, $`S = 1408`$, $`2.83\times`$ at 8 threads and $`6.74\times`$ at 32 threads over 256 B slabs. |
| — | Power-of-two row strides | Pad the 64-byte-rounded row stride by 64 bytes whenever it is a multiple of 1 KiB, mitigating set aliasing at 1, 2, 4, 16, and 32 KiB strides: $`2.5`$–$`12\times`$ at $`S = 65{,}536`$ (from $`0.11`$ to $`1.29`$ GB/s on one thread at $`N = 65{,}536`$). |

### 6.2 Optimization Ledger

Each entry separates modeled operation counts, projections, and measurements. Historical microbenchmark reports without checked-in raw rows are labeled as such; the final post-optimization sweep supersedes all of them.

| Optimization | Mechanism | Modeled, projected, or measured effect |
| :--- | :--- | :--- |
| Tier-3 subfield locators | Theorems 4.3A–B, two-block log-domain FWHT linearity, three-log scalar arithmetic | *Measured, single core, $`S = 1408`$ B, $`50\%`$:* decode $`606.3 \to 166.9`$ ms (AVX2+GFNI, $`3.63\times`$) and $`128.8`$ ms (AVX-512+GFNI, $`4.71\times`$ against the AVX2+GFNI baseline) at $`K = 65{,}536`$; $`4{,}229.6 \to 782.3 / 665.1`$ ms ($`5.41\times / 6.36\times`$) at $`K = 262{,}144`$. *Inferred:* locator share $`95.7\% \to 1.79\%`$ and $`75.4\% \to 5.25\%`$ (cross-run estimates: isolated locator time over measured end-to-end time); isolated locator time $`\approx 580 \to 2.3`$ ms and $`\approx 3{,}190 \to 34.9`$ ms (historical report). |
| Mask-geometry partition and sparse tree | §4.4 modeled search, 8-point leaves, copy-free merge, transposed sparse emission | *Modeled:* $`2.2`$–$`10\times`$ fewer operations and $`27.7`$ GB less XOR traffic at $`K = 65{,}536`$, $`99\%`$ loss. *Projected:* more than $`6\times`$ end-to-end versus naive Regime B at $`S = 64`$ KiB, $`99\%`$ loss. |
| Two-sided coset-compressed Cauchy | Theorem 5.3 | *Modeled operations:* $`8.0\times / 12.8\times / 15.1\times`$ at $`E = 64 / 256 / 1024`$. *Projected wall time:* about $`3.5\times / 9.6\times / 14\times`$ (about $`24 \to 1.65`$ ms at $`E = 1024`$). |
| Single-read weighted fold | Theorem 5.2 | *Modeled traffic:* $`2.65\times`$ ($`720 \to 272`$ rows per chunk; $`38.5`$ MiB per rebuild at $`W = 16{,}384`$, $`S = 1408`$ B). |
| Memory-footprint wave ($`K = 1024`$, $`S = 1408`$ B) | Ascending blocked derivative, guarded dense-subtree promotion, copy-eliding target transforms, direct emission into caller buffers, direct-pointer decode, log-domain inverse Cauchy construction | *Historical microbenchmark reports:* derivative $`3.44\times`$ ($`130.4 \to 37.9`$ µs), pruned interpolation $`2.45\times`$ ($`187.8 \to 76.8`$ µs), log-domain Cauchy setup $`24.4\times`$ ($`\approx 66 \to 2.70`$ µs). |
| Additive epoch rebase for emission | Theorem 4.4, Corollary 4.4a, Theorem 4.4b, Lemma 4.4c | *Research-prototype measurements before integration*, single core, $`S = 1408`$ B, 256-repair batches near coordinate $`4 \times 10^9`$: $`6.20 \to 13.65`$ GB/s at $`K = 1024`$ (AVX-512+GFNI, $`2.20\times`$) and $`3.02 \to 6.19`$ GB/s (AVX2, $`2.05\times`$); persistent traversal raised $`K = 16{,}384`$ from $`0.211`$ to $`2.22`$ GB/s. Rebase cost per epoch: about $`30`$ µs ($`K = 256`$), $`164`$ µs ($`K = 1024`$), $`5.5`$ ms ($`K = 16{,}384`$), amortized over $`65{,}536`$ repairs. |
| Straddling late-join decode | Theorem 4.3C, Theorem 4.6 with Corollary 4.6a, Proposition 4.7 | *Research-prototype measurements before integration*, single core, $`S = 1408`$ B, $`50\%`$ loss, windows straddling $`2^{15}`$, $`2^{16}`$, $`2^{20}`$, or $`\mathtt{0xFFFF0000}`$: locator time $`4.5`$–$`14.7\times`$ lower; total decode $`1.4`$–$`3.25\times`$ faster on AVX-512+GFNI; non-straddling high-epoch cases also gained $`18`$–$`32`$ percent from removing per-block rebases. |

The final, integrated measurements for every row are produced by the post-optimization benchmark sweep.

---

## 7. Primary Literature and References

- <a id="ref-rs1960"></a>**Reed–Solomon codes (1960).** Irving S. Reed and Gustave Solomon, "Polynomial Codes over Certain Finite Fields," *Journal of the Society for Industrial and Applied Mathematics*, 8(2):300–304, 1960. [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)
- <a id="ref-bs1980"></a>**Static-to-dynamic decomposable structures (1980).** Jon L. Bentley and James B. Saxe, "Decomposable Searching Problems I: Static-to-Dynamic Transformation," *Journal of Algorithms*, 1(4):301–358, 1980. [DOI: 10.1016/0196-6774(80)90015-2](https://doi.org/10.1016/0196-6774(80)90015-2)
- <a id="ref-cantor1989"></a>**Cantor bases and additive polynomial arithmetic (1989).** David G. Cantor, "On Arithmetical Algorithms over Finite Fields," *Journal of Combinatorial Theory, Series A*, 50(2):285–300, 1989. [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)
- <a id="ref-bls2003"></a>**Transposition principle and subproduct-tree evaluation (2003).** Alin Bostan, Grégoire Lecerf, and Éric Schost, "Tellegen's Principle into Practice," *Proc. ISSAC 2003*, pp. 37–44. [DOI: 10.1145/860854.860870](https://doi.org/10.1145/860854.860870)
- <a id="ref-didier2009"></a>**Log-domain Walsh locator convolution (2009).** Frédéric Didier, "Efficient erasure decoding of Reed-Solomon codes," 2009. [arXiv:0901.1886](https://arxiv.org/abs/0901.1886)
- <a id="ref-gm2010"></a>**Additive FFTs over binary fields (2010).** Shuhong Gao and Todd Mateer, "Additive Fast Fourier Transforms Over Finite Fields," *IEEE Transactions on Information Theory*, 56(12):6265–6272, 2010. [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)
- <a id="ref-rfc6330"></a>**RaptorQ (RFC 6330, 2011).** Michael Luby, Amin Shokrollahi, Mark Watson, Thomas Stockhammer, and Lorenz Minder, "RaptorQ Forward Error Correction Scheme for Object Delivery," IETF RFC 6330, August 2011. [RFC 6330](https://datatracker.ietf.org/doc/html/rfc6330)
- <a id="ref-lch2014"></a>**LCH novel polynomial basis (FOCS 2014).** Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, "Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes," *Proc. FOCS 2014*, pp. 316–325. [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)
- <a id="ref-lch2016"></a>**LCH-FFT erasure codes (IEEE TIT 2016).** Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, "Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes," *IEEE Transactions on Information Theory*, 62(11):6284–6299, 2016. [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)
- <a id="ref-rfc8681"></a>**Sliding-window RLC FEC (RFC 8681, 2020).** Vincent Roca and Belkacem Teibi, "Sliding Window Random Linear Code (RLC) Forward Erasure Correction (FEC) Schemes for FECFRAME," IETF RFC 8681, January 2020. [RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681)
- <a id="ref-it2026"></a>**Fast LCH erasure decoding (IEEE TIT 2026).** Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, "Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT," *IEEE Transactions on Information Theory*, 72(6):3784–3798, 2026. [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)
- <a id="ref-thc2026"></a>**Vanishing polynomials via FWHT (2026).** Nianqi Tang, Yunghsiang S. Han, and Chao Chen, "Computing Vanishing Polynomials with Fast Walsh-Hadamard Transforms," 2026. [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)
- <a id="ref-cheetah"></a>**Cheetah-RS, Leopard-RS, Wirehair, Siamese.** Christopher A. Taylor: [Cheetah-RS](https://github.com/catid/cheetah) (subfield-collapsed tower LCH transforms), [Leopard-RS](https://github.com/catid/leopard), <a id="ref-wirehair"></a>[Wirehair](https://github.com/catid/wirehair), and [Siamese](https://github.com/catid/siamese).

---

## 8. Implementation Mapping

Every theorem, equation, and algorithm above is mapped to its C++ realization — public API names, internal functions, kernels, wire structures, thresholds, tests, and data files — in **[code_math.md](code_math.md)**, section by section.
