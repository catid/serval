# Chapter 1: Coding Paradigms & the 32-Bit Iterated Artin–Schreier Tower

[**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch 2: Additive FFT Calculus →](02-additive-fft-calculus.md)

> [!NOTE]
> **What you'll learn in this chapter:** Why polynomial evaluation gives Serval an exact-MDS (`ε = 0`, zero failure probability at `K` packets) rateless fountain alongside causal streaming, where the 99%-scattered-loss algebraic boundary sits relative to sparse binary precodes, and how stacking two quadratic Artin–Schreier extensions (`GF(2⁸) ⊂ GF(2¹⁶) ⊂ GF(2³²)`, `0x11B` / `α = 0x20` / `β = 0x2000`) unlocks a `2³²` coordinate horizon with triple subfield collapse and zero-multiply Frobenius conjugation.

---

## 1. Rateless and Causal Erasure Coding from First Principles

### 1.1 Three Paradigms: Fixed-Rate, Rateless Fountain, Causal Streaming

A sender transmits equal-length `S`-byte packets `D_0, D_1, ...` over an erasure channel (bursty wireless loss, UDP/QUIC congestion, satellite fades, receivers that join late). Three coding paradigms serve different needs:

| Paradigm | Representative codecs | Block latency | Redundancy horizon | Failure probability with exactly `K` packets | Typical workload |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Fixed-rate MDS | Cheetah, Leopard, ISA-L (with an MDS generator, e.g. Cauchy) | Full block | Fixed `R`, chosen up front | `0` (MDS) | Storage stripes with known redundancy |
| Probabilistic rateless fountain | Wirehair V1/V2, RaptorQ (RFC 6330) | Full block | `2^24` ESIs (RaptorQ), `2^32` (Wirehair) | Nonzero under random repair loss | Broadcast under very heavy scattered loss |
| Exact-MDS algebraic fountain (Serval Mode 1) | Serval | Online or block | Full `2^32` coordinates | `0`, proven (§1.2) | File delivery over time, multicast, NACK repair, bulk sync |
| Zero-delay causal sliding window (Serval Mode 2) | Serval, Siamese, CauchyCaterpillar, SWiF codec, and the sliding-window RLC schemes of RFC 8681 | Zero (per-packet emission) | Unbounded stream, window `W <= 16,384` | Rank-dependent (§5) | Real-time media, interactive traffic |

For Mode 2, an unmasked common-support Cauchy block is MDS when the selected repair coordinates are pairwise distinct, the source coordinates are pairwise distinct, and the two sets are disjoint; a masked system with full column rank over the parity field recovers all of its unknowns, and full column rank is also necessary when the unknowns are unrestricted field symbols (§5.5). Byte-valued unknowns lie in a subfield and can occasionally be determined by fewer equations.

### 1.2 Polynomial Evaluation and the Exact-MDS Rateless Guarantee

A classical `(N, K)` Reed–Solomon code ([Reed & Solomon, 1960](08-calibration-references-and-map.md#ref-rs1960)) fixes `N` distinct points $`\xi_0, \dots, \xi_{N-1}`$ of a field $`\mathbb{F}`$ with $`\lvert \mathbb{F} \rvert \ge N`$, interpolates the unique $`P \in \mathbb{F}[x]_{<K}`$ with $`P(\xi_k) = D_k`$, and transmits evaluations of `P`.

**Mode 1 code polynomial.** Let $`T = \mathrm{next\_pow2}(K)`$. The code polynomial $`P \in \mathbb{F}_{2^{32}}[x]`$ is the unique polynomial of degree `< T` with

```math
P(\omega_k) = D_k \quad (0 \le k < K), \qquad P(\omega_m) = 0 \quad (K \le m < T).
```

Source packet `k` is `D_k` itself; repair ordinal `r >= 0` is the evaluation $`P(\omega_{T+r})`$, so repairs occupy coordinate indices `[T, 2^32)`, which never meet the shortened set `[K, T)`.

**Theorem 1.1 (Shortened Exact-MDS Factorization).** *Let $`G = \{\omega_K, \dots, \omega_{T-1}\}`$ and $`D_G(x) = \prod_{g \in G} (x \oplus g)`$. Then:*

1. *`P(x) = D_G(x) F_0(x)` for a unique `F_0` of degree `< K`, so on each unrestricted field lane Mode 1 is the ambient generalized Reed–Solomon code of dimension `K` with column multipliers `D_G(x_i)`. Restricting messages to byte-plane values selects a subset of its codewords and preserves recovery from any `K` valid packets.*
2. *`D_G` is a product of exactly `popcount(T - K) <= t` affine linearized factors: writing `[K, T)` as a disjoint union of aligned dyadic blocks `[c, c + 2^j)`,*

```math
D_G(x) = \prod_{\text{blocks } [c,\, c + 2^j)} \big( s_j(x) \oplus s_j(\omega_c) \big).
```

3. *Any `K` distinct valid packets — sources in `[0, K)` and repairs anywhere in `[T, 2^32)` — determine `D_0, ..., D_(K-1)` uniquely. The failure probability with exactly `K` packets is `0`.*

**Proof.** (1) `P` vanishes on the `T - K` distinct points of `G`, so $`D_G \mid P`$ and `deg F_0 = deg P - (T - K) < K`. (2) An aligned block $`\{\omega_i : c \le i < c + 2^j\}`$ equals $`\omega_c \oplus V_j`$ because $`\omega`$ is `GF(2)`-linear and `c` is a multiple of `2^j`. Its monic vanishing polynomial is $`s_j(x \oplus \omega_c) = s_j(x) \oplus s_j(\omega_c)`$ by linearity of `s_j` (Theorem 2.1). The aligned decomposition of `[K, T)` has one block per set bit of `T - K`. (3) The received indices avoid `[K, T)`, and $`\omega`$ is injective, so `D_G(x_i) != 0` at every received point `x_i`. The `K` received values `P(x_i) = D_G(x_i) F_0(x_i)` therefore determine `F_0(x_i)` at `K` distinct points. A nonzero polynomial of degree `< K` has fewer than `K` roots, so `F_0`, and hence `P` and every $`D_k = P(\omega_k)`$, is unique. ■

The same argument shows that the systematic values alone, the repairs alone, or any mixture suffice; no rank deficiency is possible. Recorded Monte Carlo cohorts (`0 / 10,000` failures at `K in {64, 1024}`, `S = 1408` B, 50% loss) are implementation checks of this theorem, not evidence for it.

Serval's two modes require four algebraic capabilities simultaneously:

1. **A large field without a small-loss tax.** Billions of repairs need $`\lvert \mathbb{F} \rvert = 2^{32}`$, yet blocks whose coordinates fit in `GF(2^8)` or `GF(2^16)` must not pay for 32-bit arithmetic or byte shuffling (Theorem 4.1). Coordinates far into the horizon should still be generated with `GF(2^16)` transforms (Theorem 4.4).
2. **Sub-quadratic evaluation of aligned repair ranges.** An aligned coset of `B` repairs at index `10^9` must not touch the coordinates below it; the subtree-skipping transform of §3.4 costs `O(T + B log B)`.
3. **Horizon-independent decoding.** Classical LCH erasure decoders ([Chen et al., 2026](08-calibration-references-and-map.md#ref-it2026)) work over a fixed code length `N`; embedding arbitrary received coordinates in an unreindexed fixed-length transform forces `N` to cover the largest received index. Theorem 4.2 decodes any `K` packets from anywhere in `[0, 2^32)` with memory independent of the coordinates received.
4. **Zero-delay causal protection.** Theorem 5.1 decomposes a sliding window into dyadic chunks whose unshifted transforms use only `GF(2^8)` twiddles while repairs are emitted on every arrival.

### 1.3 Block Setup, Per-Repair Work, and Measured Crossovers

RaptorQ ([RFC 6330](08-calibration-references-and-map.md#ref-rfc6330)) and Wirehair ([Taylor, Wirehair](08-calibration-references-and-map.md#ref-wirehair)) use inactivation-decoding precodes: RaptorQ combines binary LDPC constraints with dense HDPC constraints over `GF(256)`, and Wirehair combines binary peeling and mixing rows with a small `GF(256)` heavy submatrix. Once the intermediate symbols exist, a degree-`d` repair costs `O(d)` symbol operations (`O(dS)` byte work); block preprocessing cost depends on the codec and solver. The comparison with Serval's algebraic transforms is a genuine engineering trade-off:

1. **Exactness.** Receiving all `K` systematic symbols never fails for any systematic code, but under random repair loss probabilistic fountains fail with nonzero probability at exactly `K` symbols. RFC 6330 §5.8 requires a decoding failure probability of at most `10^-2` when `K'` symbols with independently and uniformly chosen ESIs are received, for each supported `K'` of its Table 2; the recorded 2026-12-09 runs observed 0.43% (`K = 64`) and 0.51% (`K = 1024`) for RaptorQ, at most +1 extra symbol for Wirehair V2, and maximum overheads of +6 and +109 for Wirehair V1. Serval Mode 1 fails with probability `0` (Theorem 1.1).
2. **Ceilings.** RFC 6330 caps `K <= 56,403` and ESIs below `2^24`; Wirehair supports `2 <= K <= 64,000`. Serval supports `1 <= K <= 2^24 - 1` (about 262x larger blocks) and `2^32` coordinates.
3. **Setup latency and mid-loss rates.** In the recorded runs, Wirehair V1/V2 setup took `35.295 / 36.702` ms at `K = 1024`, `S = 64` KiB and `101.8 / 88.6` ms at `K = 50,000`, `S = 1408` B; RaptorQ's setup figure measures encoding-plan generation (0.684 ms at `K = 1024` with its actual 65,528-byte symbol; 94.2 ms at `K = 50,000`). Serval's setup is an incremental transform (§4.2). At `K = 1024`, `S = 1408` B on one AVX-512+GFNI core, the recorded pre-final-sweep Serval rates were `12.29 / 4.26` GB/s (encode/decode) at 5% loss and `6.97 / 2.69` GB/s at 50% loss. On some large-block single-core 50% decode cells Wirehair V2 was ahead in that campaign (for example `K = 4096`: Serval 1.3501 vs. Wirehair V2 1.9463 GB/s).
4. **The 99% scattered-loss boundary.** With independent 99% loss, collecting `K` packets takes about `100K` transmissions, so the received repairs span roughly `99K/T` disjoint aligned blocks at about 1% density each. A sparse binary code evaluates each scattered repair independently in $`O(\bar d)`$ row operations regardless of the span, whereas algebraic decoding must merge contributions across all touched blocks (`O(k_s log^2 k_s)` polynomial arithmetic for `k_s` sparse repairs, §4.4). In the recorded comparison at `K = 4096`, `S = 1408` B, 99% loss, Serval ran at `0.1072 / 0.1757` GB/s against Wirehair V1's `2.2221 / 1.2300` GB/s (about 20.7x encode, 7.0x decode); at `K = 50,000` the ratios were about 29.4x and 6.5x. This boundary is algebraic and is stated as such.

Exact data sources for every figure in this section are listed in [code_math.md §1](../../code_math.md#1-rateless-and-causal-erasure-coding).

---

## 2. The 32-Dimensional Iterated Artin–Schreier Tower

In a characteristic-2 field `GF(2^b)`:

- addition and subtraction coincide with bitwise XOR, $`a + b = a - b = a \oplus b`$, and $`a \oplus a = 0`$;
- the Freshman's Dream holds: $`(a \oplus b)^{2^k} = a^{2^k} \oplus b^{2^k}`$ for every `k >= 0`;
- the Frobenius map $`\phi_k(x) = x^{2^k}`$ is a field automorphism, both `GF(2)`-linear and multiplicative.

Serval uses the three-tier tower $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ of Cheetah-RS and extends its unit-normalized evaluation basis from 24 to all 32 dimensions, which provides the full `2^32` coordinate horizon.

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

- **Primitive element.** `g = 0x03` has multiplicative order `255 = 3 * 5 * 17`.
- **The subfield `GF(4)`.** $`\mathbb{F}_4 = \{\mathtt{0x00}, \mathtt{0x01}, \zeta_4, \zeta_4^2\}`$ with $`\zeta_4 = \mathtt{0xBC} = g^{170}`$, $`\zeta_4^2 = \mathtt{0xBD} = g^{85}`$, $`\zeta_4^2 \oplus \zeta_4 \oplus 1 = 0`$, and $`\zeta_4^3 = 1`$.
- **Absolute trace.** $`\mathrm{Tr}(a) = \bigoplus_{r=0}^{7} a^{2^r} \in \{0, 1\}`$. Because $`\mathrm{Tr}(a^2 \oplus a) = 0`$, the trace splits `GF(2^8)` into the 128-element Artin–Schreier image $`H_0 = \ker \mathrm{Tr}`$ and its coset `H_1`. The smallest nonzero trace-1 element is $`\alpha = x^5 = \mathtt{0x20}`$.
- **Cantor-8 basis** ([Cantor, 1989](08-calibration-references-and-map.md#ref-cantor1989)). Solving `e_0 = 1` and $`e_k^2 \oplus e_k = e_{k-1}`$ for `k = 1, ..., 7` gives

```math
\mathrm{cb}_8 = [\, \mathtt{0x01}, \mathtt{0xBC}, \mathtt{0x5C}, \mathtt{0x0C}, \mathtt{0xAE}, \mathtt{0x5A}, \mathtt{0x0E}, \mathtt{0x84} \,],
```

with $`e_1 = \zeta_4`$, $`\mathrm{span}_{\mathbb{F}_2}(e_0, \dots, e_6) = H_0`$, and `Tr(e_7) = 1`.
- **Constant multiplication is an `8 x 8` bit matrix.** For fixed `c`, the map `x |-> c x` is `GF(2)`-linear; its matrix has column `k` equal to the bits of `c * x^k`. Hardware affine-transform instructions apply such matrices to whole vectors of bytes; the bit and byte orientation used, with golden matrices, is recorded in [code_math.md §2](../../code_math.md#2-tower-arithmetic).

### 2.2 Tier 2: The Quadratic Extension with Alpha = 0x20

Because `Tr(0x20) = 1`, the Artin–Schreier polynomial $`u^2 + u + \alpha`$ ([Artin &amp; Schreier, 1927](08-calibration-references-and-map.md#ref-as1927)) has no root in `GF(2^8)` (a root `r` would give $`0 = \mathrm{Tr}(r^2 \oplus r) = \mathrm{Tr}(\alpha) = 1`$). Hence

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \mathtt{0x20}), \qquad a = a_0 + a_1 u \;\longleftrightarrow\; a_0 + 2^8 a_1 .
```

- **Embedding.** `GF(2^8)` is the set `a_1 = 0`, with no bit permutation.
- **Generator.** The smallest primitive element `>= 256` (order `65,535 = 3 * 5 * 17 * 257`) is `g_16 = 0x0108 = 0x08 + u`; its discrete logarithm and exponential tables back all scalar `GF(2^16)` and `GF(2^32)` arithmetic.
- **Frobenius, trace, norm, inverse.** Iterating $`u^2 = u \oplus \alpha`$ eight times gives $`u^{2^8} = u \oplus \mathrm{Tr}(\alpha) = u \oplus 1`$, so on `GF(2^16)`

```math
\phi_8(a_0 + a_1 u) = (a_0 \oplus a_1) + a_1 u, \qquad \mathrm{Tr}_{16/8}(a) = a_1, \qquad \mathrm{Tr}_{16/2}(a) = \mathrm{Tr}(a_1),
```

```math
N_{16/8}(a) = a\,\phi_8(a) = a_0(a_0 \oplus a_1) \oplus \alpha a_1^2 \in \mathbb{F}_{2^8}, \qquad a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)} \quad (a \ne 0).
```

- **Pre-folded three-multiply Karatsuba.** For a constant twiddle `w = w_0 + w_1 u`, precompute $`(K_0, K_1, K_2) = (w_0, \alpha w_1, w_0 \oplus w_1)`$. Then

```math
p_0 = a_0 K_0, \qquad p_1 = a_1 K_1, \qquad p_2 = (a_0 \oplus a_1) K_2, \qquad a w = (p_0 \oplus p_1) + (p_0 \oplus p_2)\, u .
```

A general constant product costs 3 base-field multiplies and 3 XORs — `3/4 = 0.75` base-field multiplies per processed byte per radix-2 stage (generic twiddles). A subfield twiddle (`w_1 = 0`) decouples into `(a_0 K_0, a_1 K_0)`: 2 multiplies, 0.50 per byte. Since $`\alpha \notin \{0, 1\}`$, the conditions `w_1 = 1` and `K_1 = 1` are mutually exclusive; the zero and unit patterns of `w_0`, `w_1`, $`K_1 = \alpha w_1`$, and $`K_2 = w_0 \oplus w_1`$ partition `GF(2^16)` into 14 special twiddle classes plus the general class (enumerated in [code_math.md §2](../../code_math.md#2-tower-arithmetic)).

**Worked example (`GF(2^16)` Karatsuba and inverse).** Let `a = 0x8357 = 0x57 + 0x83 u` and `w = 0xA431`.

1. `K_0 = 0x31`, `K_1 = 0x20 * 0xA4 = 0x47`, $`K_2 = \mathtt{0x31} \oplus \mathtt{0xA4} = \mathtt{0x95}`$.
2. `p_0 = 0x5E`, `p_1 = 0x29`, `p_2 = 0xD4 * 0x95 = 0x7F`, so $`a w = (\mathtt{0x5E} \oplus \mathtt{0x29}) + (\mathtt{0x5E} \oplus \mathtt{0x7F})\,u = \mathtt{0x2177}`$.
3. $`\phi_8(a) = \mathtt{0x83D4}`$, $`N_{16/8}(a) = \mathtt{0x02}`$, `N^-1 = 0x8D`, and `a^-1 = 0xCC6A`; indeed `0x8357 * 0xCC6A = 0x0001`.

### 2.3 Tier 3: The Iterated Extension with Beta = 0x2000

Set $`\beta = \alpha u = \mathtt{0x2000}`$. Then $`\mathrm{Tr}_{16/2}(\beta) = \mathrm{Tr}(\alpha) = 1`$, so $`v^2 + v + \beta`$ is irreducible over `GF(2^16)` and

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

Inversion descends $`\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$ and needs no table indexed by a full `GF(2^32)` element; when inverting `B` denominators simultaneously, simultaneous batch inversion ([Montgomery, 1987](08-calibration-references-and-map.md#ref-montgomery1987)) reduces `B` field inversions to 1 inversion and `3(B - 1)` multiplications.
- **Two-level pre-folded Karatsuba.** For a constant `W = W_0 + W_1 v`, pre-folding the three `GF(2^16)` constants `W_0`, $`\beta W_1`$, $`W_0 \oplus W_1`$ yields nine base-field constants, so a general constant product costs 9 base-field multiplies — `9/8 = 1.125` per processed byte per radix-2 stage for a generic twiddle.
- **Three-logarithm scalar multiplication.** For scalar (non-payload) arithmetic, write `A B` with the three `GF(2^16)` limb products

```math
p = A_0 B_0, \qquad q = \beta A_1 B_1 = g_{16}^{\,(\log A_1 + \log B_1 + \log \beta) \bmod 65535}, \qquad r = (A_0 \oplus A_1)(B_0 \oplus B_1),
```

so $`A B = (p \oplus q) + (p \oplus r)\, v`$, with each limb product defined as `0` when an operand is `0`. Here $`\log \beta = \log \mathtt{0x2000} = 5{,}445`$. Folding $`\beta`$ into the exponent makes a general product cost three logarithmic limb products instead of up to fifteen nonzero base-field multiplies in the generic two-variable schedule. The unreduced exponent sum can reach `65,534 + 65,534 + 5,445 = 136,513`, which bounds the size of an exponential table that avoids a modular reduction.

**Worked example (`GF(2^32)` inverse).** Let `A = 0x05128357 = 0x8357 + 0x0512 v`. Then $`\phi_{16}(A) = \mathtt{0x05128645}`$, $`N_{32/16}(A) = \mathtt{0x8357} \cdot \mathtt{0x8645} \oplus \mathtt{0x2000} \cdot \mathtt{0x0512}^2 = \mathtt{0xEE56}`$, `N^-1 = 0x8955`, and `A^-1 = 0xC06B0B89`; indeed `0x05128357 * 0xC06B0B89 = 1`.

### 2.4 Theorem 2.1: Transform Subspace, Full Horizon, and Triple Subfield Collapse

Two nested dimensions must be distinguished.

- **Transform subspace `W_24`.** Every unshifted single-block transform domain `V_t` (`T = 2^t <= 2^24`) lies in `W_24 = V_24 = {b_0 + b_1 u + b_2 v}`. This bounds `T <= 2^24`, matching Cheetah-RS's largest transform; the supported source-count limit is `K <= 2^24 - 1`.
- **Coordinate horizon `W_32`.** To provide `2^32` coordinates — at least `2^32 - 2^24 = 4,278,190,080` repairs even at `K = 2^24 - 1` — the basis is extended over all 32 dimensions:

```math
v_j = \mathrm{cb}_8[j], \qquad v_{8+j} = \mathrm{cb}_8[j]\, u, \qquad v_{16+j} = \mathrm{cb}_8[j]\, v, \qquad v_{24+j} = \mathrm{cb}_8[j]\, uv \qquad (0 \le j < 8).
```

In packed form `v_(8q+j)` is `cb_8[j]` placed in byte `q`, so $`\omega_i`$ applies the Cantor-8 map to each byte of `i` independently. Since $`\bigoplus_{j} \mathrm{cb}_8[j] = \mathtt{0x93}`$,

```math
\omega_{\mathtt{0xFFFFFFFF}} = \mathtt{0x93939393}, \qquad \omega_{2^{16}} = \mathtt{0x00010000} = v, \qquad \omega_{2^{24}} = \mathtt{0x01000000} = uv .
```

Define `s_0(x) = x` and $`s_{j+1}(x) = s_j(x)^2 \oplus s_j(x)`$.

**Theorem 2.1 (32-Dimensional Artin–Schreier Vanishing and Triple Subfield Collapse).** *Over the tower with basis `v_0, ..., v_31`:*

1. *(Linearity and Lucas expansion.) Each `s_j` is a monic `GF(2)`-linearized polynomial of degree `2^j` with coefficients in `GF(2)`:*

```math
s_j(x) = \bigoplus_{\substack{0 \le r \le j \\ r \,\&\, j = r}} x^{2^r} .
```

*In particular $`s_8(x) = x^{2^8} \oplus x`$, $`s_{16}(x) = x^{2^{16}} \oplus x`$, $`s_{24}(x) = x^{2^{24}} \oplus x^{2^{16}} \oplus x^{2^8} \oplus x`$, and $`s_{32}(x) = x^{2^{32}} \oplus x`$ vanishes on `GF(2^32)`.*

2. *(Subfield projections and seam composition.) For `A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u) v`,*

```math
s_8(a_0 + a_1 u) = a_1, \qquad s_{16}(A_0 + A_1 v) = A_1, \qquad s_{24}(A) = b_3,
```

*and for every `r >= 0`,*

```math
s_{8+r} = s_r \circ s_8, \qquad s_{16+r} = s_r \circ s_{16}, \qquad s_{24+r} = s_r \circ s_{24}.
```

3. *(Lower-triangular orthogonality and unit derivatives.) For all 528 pairs `0 <= k <= j < 32`, $`s_j(v_k) = \delta_{jk}`$. Hence $`\rho_j = s_j(v_j) = 1`$ for `0 <= j < 32`, while $`s'_j(x) \equiv 1`$ and $`s_j(x) = \prod_{z \in V_j} (x \oplus z)`$ hold for `0 <= j <= 32`.*

4. *(`GF(4)` pairing.) For every even stage `2r` (`0 <= r < 16`), $`s_{2r}(v_{2r+1}) = \zeta_4 = \mathtt{0xBC}`$.*

**Proof.**

1. Induction: squaring shifts $`x^{2^r} \mapsto x^{2^{r+1}}`$, so the coefficients satisfy Pascal's rule, and Lucas's theorem gives $`\binom{j}{r} \equiv 1 \pmod 2`$ iff $`r \,\&\, j = r`$. The submasks of `8`, 16, 24 give the explicit forms. Each $`x^{2^r}`$ is `GF(2)`-linear.
2. By §2.2–2.3, $`s_8(a) = \phi_8(a) \oplus a = a_1`$ on `GF(2^16)` and $`s_{16}(A) = \phi_{16}(A) \oplus A = A_1`$ on `GF(2^32)`, so `s_24(A) = s_8(b_2 + b_3 u) = b_3`. Iterating $`y \mapsto y^2 \oplus y`$ gives the compositions.
3. Direct evaluation on `cb_8` gives $`s_j(v_k) = \delta_{jk}`$ for `0 <= k <= j < 8`. For `j = 8q + r` with `q in {1, 2, 3}`: if `k < 8q` then `s_(8q)(v_k) = 0` (the top bytes of `v_k` vanish), so `s_j(v_k) = s_r(0) = 0`; if `k = 8q + m` then `s_(8q)(v_k) = v_m`, so $`s_j(v_k) = s_r(v_m) = \delta_{rm}`$. Since `s_j` is monic of degree `2^j` and vanishes on `V_j`, it is the vanishing polynomial of `V_j`. Differentiating the Lucas form kills every $`x^{2^r}`$ with `r >= 1`, leaving `s'_j = 1`.
4. For `r = 4q + m`, $`s_{8q+2m}(v_{8q+2m+1}) = s_{2m}(v_{2m+1}) = \zeta_4`$ by seam composition and direct evaluation. ■

> **Quantifier caution.** Identity (3) holds on the lower triangle only: $`s_0(v_1) = \zeta_4 \ne 0`$. The one-step Cantor chain $`v_k^2 \oplus v_k = v_{k-1}`$ fails beyond the first byte — both at the seams ($`s_1(v_8) = \alpha = \mathtt{0x20} \ne v_7 = \mathtt{0x84}`$) and inside upper bytes (`s_1(v_9) = 0x014A != v_8 = 0x0100`). Every proof in this document uses only seam composition and lower-triangular orthogonality.

### 2.5 Why an Iterated Quadratic 32-Bit Field Beats a Cubic 24-Bit Field

A binary field `GF(2^k)` is a subfield of `GF(2^b)` iff $`k \mid b`$, so `GF(2^24)` cannot contain `GF(2^16)` ($`16 \nmid 24`$). Consequently:

1. **Horizon.** `GF(2^24)` has only `2^24` coordinates, leaving no repair space when `K` approaches `2^24`.
2. **Collapse.** $`\mathbb{F}_{2^{24}} / \mathbb{F}_{2^8}`$ is an indivisible cubic extension, so standard 8- or 9-multiply cubic schedules spend 1.333–1.50 base multiplies per byte per stage on all 16 lower stages (25.33–28.0 per byte at `n = 24`), on unaligned 3-byte symbols.
3. **Iterated quadratic.** The transform $`\Phi_{32}`$ (§3.2) enjoys an `8 + 8 + (n - 16)` double collapse (19.0 base multiplies per byte at `n = 24` under the two-level Karatsuba schedule), recursive norm inversion, 4-byte power-of-two alignment, and a 256x larger horizon.

---

[**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch 2: Additive FFT Calculus →](02-additive-fft-calculus.md)
