# Chapter 1: Coding Paradigms & the 32-Bit Iterated Artin–Schreier Tower

[**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 2: Additive FFT Calculus →](02-additive-fft-calculus.md)

> [!NOTE]
> **What you'll learn in this chapter:** Why polynomial evaluation gives **Serval v1 Mode 1** an exact-MDS ($`\varepsilon = 0`$, zero failure probability at $`K`$ packets) rateless fountain alongside causal streaming — contrasted with **Serval v2's** conditional-rank matrix-pencil fountains ([Ch. 9](09-block-pencil-and-streaming-v2.md)) — and how stacking two quadratic Artin–Schreier extensions ($`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$, `0x11D` / $`\alpha = \mathtt{0x20}`$ / $`\beta = \mathtt{0x2000}`$) unlocks a $`2^{32}`$ coordinate horizon with triple subfield collapse and zero-multiply Frobenius conjugation.

---

## 1. Rateless and Causal Erasure Coding from First Principles

### 1.1 Three Paradigms: Fixed-Rate, Rateless Fountain, Causal Streaming

A sender transmits equal-length $`S`$-byte packets $`D_0, D_1, \dots`$ over an erasure channel. Four architectural families serve distinct latency and overhead budgets:

| Paradigm | Representative Codecs | Block Latency | Redundancy Horizon | Failure Probability at $`K`$ Packets | Typical Workload |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Fixed-rate MDS | Cheetah, Leopard, ISA-L (MDS) | Full block | Fixed $`R`$, chosen up front | $`0`$ (MDS) | Storage stripes with fixed redundancy |
| Sparse / matrix-pencil fountain | **Serval v2 `BLOCK_PC` / `P32`**, Wirehair, RaptorQ | Full block | $`2^{24}`$–$`2^{32}`$ | Conditional on full rank ([Ch. 9–10](09-block-pencil-and-streaming-v2.md)) | Constant-read broadcast & heavy scattered loss |
| Exact-MDS algebraic fountain | **Serval v1 Mode 1** | Online or block | $`2^{32} - T`$ repairs | $`0`$, proven (§1.2) | File delivery, optical diode, NACK repair |
| Zero-delay causal sliding window | **Serval v1 Mode 2**, **v2 `R4`/`T32`/`T64`**, Siamese, RFC 8681 | Zero (per-packet) | Unbounded stream ($`W \le 16{,}384`$) | Rank-dependent ([Ch. 7](07-mode2-causal-streaming.md), [Ch. 9](09-block-pencil-and-streaming-v2.md)) | Real-time media, interactive RPC |

For v1 Mode 2, an unmasked common-support Cauchy block is MDS when repair and source coordinates are pairwise distinct and disjoint; a masked system recovers all unrestricted field unknowns if and only if it has full column rank (§5.5).

### 1.2 Polynomial Evaluation and the Exact-MDS Rateless Guarantee

A classical $`(N, K)`$ Reed–Solomon code ([Reed & Solomon, 1960](08-calibration-references-and-map.md#ref-rs1960)) interpolates a unique polynomial $`P \in \mathbb{F}[x]_{\lt K}`$ over distinct evaluation points $`\xi_0, \dots, \xi_{N-1}`$.

**v1 Mode 1 code polynomial.** Let $`T = \mathrm{next\_pow2}(K)`$ ($`1 \le K \le 2^{24} - 1`$). The code polynomial $`P \in \mathbb{F}_{2^{32}}[x]`$ is the unique polynomial of degree $`\lt T`$ satisfying:

```math
P(\omega_k) = D_k \quad (0 \le k < K), \qquad P(\omega_m) = 0 \quad (K \le m < T).
```

Source packet $`k`$ is $`D_k`$; repair ordinal $`r \ge 0`$ evaluates $`P(\omega_{T + r})`$, occupying $`[T, 2^{32})`$ disjoint from the shortened ghost set $`G = [K, T)`$ ($`2^{32} - T`$ repair coordinates, $`2^{32} - (T - K)`$ usable total coordinates).

**Theorem 1.1 (Shortened Exact-MDS Factorization, v1 Mode 1).** *Let $`G = \{\omega_K, \dots, \omega_{T-1}\}`$ and $`D_G(x) = \prod_{g \in G}(x \oplus g)`$. Then:*

1. $`P(x) = D_G(x) F_0(x)`$ *for a unique $`F_0`$ of degree $`\lt K`$, so on each unrestricted field lane v1 Mode 1 is an ambient GRS code of dimension $`K`$ with column multipliers $`D_G(x_i)`$. Restricting messages to byte-plane values preserves recovery from any $`K`$ valid packets.*
2. $`D_G`$ *factors into $`\mathrm{popcount}(T - K) \le t`$ affine linearized polynomials over the maximal aligned dyadic blocks $`[c, c + 2^j)`$ partitioning $`[K, T)`$:*

```math
D_G(x) = \prod_{\text{blocks } [c,\, c + 2^j)} \big(s_j(x) \oplus s_j(\omega_c)\big).
```

3. *Any $`K`$ distinct valid packets — sources in $`[0, K)`$ and repairs anywhere in $`[T, 2^{32})`$ — determine $`D_0, \dots, D_{K-1}`$ uniquely (`0` rank-failure probability).*

**Proof.** (1) $`P`$ vanishes on $`G`$, so $`D_G \mid P`$ and $`\deg F_0 \lt K`$. (2) By $`\mathbb{F}_2`$-linearity of $`\omega`$, each aligned block $`[c, c + 2^j)`$ maps to $`\omega_c \oplus V_j`$, whose monic vanishing polynomial is $`s_j(x \oplus \omega_c) = s_j(x) \oplus s_j(\omega_c)`$ (Theorem 2.1). (3) Every received index avoids $`G`$, so $`D_G(x_i) \ne 0`$; dividing out $`D_G(x_i)`$ fixes $`F_0`$ at $`K`$ distinct points, uniquely determining $`F_0`$ and $`P`$. $`\blacksquare`$

### 1.3 Block Setup, Per-Repair Work, and Measured Crossovers

Sparse inactivation-peeling precodes (RaptorQ [RFC 6330](08-calibration-references-and-map.md#ref-rfc6330), Wirehair, and **Serval v2 `BLOCK_PC` / `BLOCK_P32`**) trade unconditional exact-MDS for $`O(\bar{d})`$ per-repair reads:

1. **Exactness vs. Constant-Read Impossibility:** Receiving $`K`$ random repairs carries a nonzero rank-deficiency floor in probabilistic fountains (e.g., $`\le 10^{-2}`$ target in RFC 6330 §5.8), whereas v1 Mode 1 fails with probability `0` (Theorem 1.1). Conversely, Lean-proved Theorem 10.1 ([Ch. 10 §10.1](10-serval-v2-formal-proofs.md#101-constant-read-low-ram-rateless-mds-impossibility-8-theorems)) proves $`R \binom{K-1}{d} \le (K + t - 1)\binom{M}{d}`$, showing no constant-read low-RAM encoder can sustain billion-coordinate unconditional MDS — which is why v2 `BLOCK_PC`/`P32` use conditional-rank $`\mathbb{F}_{2^{64}}`$ pencils while v1 Mode 1 uses algebraic LCH transforms.
2. **Ceilings:** RFC 6330 caps $`K \le 56{,}403`$ and ESIs $`\lt 2^{24}`$; Wirehair supports $`2 \le K \le 64{,}000`$; v1 Mode 1 supports $`1 \le K \le 2^{24} - 1`$ across $`2^{32} - (T - K)`$ usable coordinates.
3. **The 99% Scattered-Loss Boundary:** Under independent 99% loss, $`K`$ received repairs span roughly $`99 K / T`$ disjoint aligned blocks at ~1% density. Sparse binary precodes (including v2 `BLOCK_PC`/`P32`) evaluate scattered rows in $`O(\bar{d})`$ ops regardless of span, whereas v1 Mode 1's algebraic subproduct-tree decoder pays $`O(k_s \log^2 k_s)`$ polynomial arithmetic (e.g., `0.1072 / 0.1757` GB/s vs. Wirehair V1's `2.2221 / 1.2300` GB/s at $`K = 4096, S = 1408`$ B, 99% loss; exact provenance in [code_math.md §1](../../code_math.md#1-rateless-and-causal-erasure-coding)).

---

## 2. The 32-Dimensional Iterated Artin–Schreier Tower

In characteristic $`2`$, $`a + b = a - b = a \oplus b`$, $`(a \oplus b)^{2^k} = a^{2^k} \oplus b^{2^k}`$ (Freshman's Dream), and $`\phi_k(x) = x^{2^k}`$ is a field automorphism. Serval shares Cheetah-RS's three-tier tower $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$, extends its unit-normalized basis from 24 to 32 dimensions, and adds a fourth rung $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$ for v2 `T64` ([Ch. 9 §9.1](09-block-pencil-and-streaming-v2.md#91-dual-gf264-finite-field-representations)).

```mermaid
flowchart BT
    F2["GF(2) = {0, 1}"]
    F4["GF(4) = {0x00, 0x01, 0xD7, 0xD6}"]
    F8["Tier 1: GF(2^8) = GF(2)[x] / (0x11D), 1 byte, 0.50 mul/B/stage"]
    F16["Tier 2: GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20), 2 bytes, 0.75 mul/B/stage"]
    F32["Tier 3: GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000), 4 bytes, 1.125 mul/B/stage"]
    F2 -->|"degree 2"| F4
    F4 -->|"degree 4"| F8
    F8 -->|"alpha = 0x20, Tr(alpha) = 1"| F16
    F16 -->|"beta = 0x2000 = alpha u"| F32
```

### 2.1 Tier 1: The Base Field, Its F4 Subfield, and the Cantor-8 Basis

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\mathtt{0x11D}).
```

- **Primitive element:** $`g = \mathtt{0x02}`$ (order $`255 = 3 \cdot 5 \cdot 17`$).
- **Subfield $`\mathbb{F}_4`$:** $`\{\mathtt{0x00}, \mathtt{0x01}, \zeta_4, \zeta_4^2\}`$ with $`\zeta_4 = \mathtt{0xD7} = g^{170}`$, $`\zeta_4^2 = \mathtt{0xD6} = g^{85}`$.
- **Absolute trace:** $`\mathrm{Tr}(a) = \bigoplus_{r=0}^7 a^{2^r} \in \{0, 1\}`$ splits $`\mathbb{F}_{2^8}`$ into $`H_0 = \ker \mathrm{Tr}`$ and $`H_1`$; $`\alpha = x^5 = \mathtt{0x20}`$ has $`\mathrm{Tr}(\alpha) = 1`$.
- **Cantor-8 basis ([Cantor, 1989](08-calibration-references-and-map.md#ref-cantor1989)):** Solving $`e_0 = 1`$ and $`e_k^2 \oplus e_k = e_{k-1}`$ ($`k = 1 \dots 7`$) yields:

```math
\mathrm{cb}_8 = [\,\mathtt{0x01},\; \mathtt{0xD7},\; \mathtt{0x4E},\; \mathtt{0x0A},\; \mathtt{0xC5},\; \mathtt{0x48},\; \mathtt{0x09},\; \mathtt{0xFA}\,],
```

  with $`e_1 = \zeta_4`$, $`\mathrm{span}_{\mathbb{F}_2}(e_0, \dots, e_6) = H_0`$, and $`\mathrm{Tr}(e_7) = 1`$.

### 2.2 Tier 2: The Quadratic Extension with Alpha = 0x20

Since $`\mathrm{Tr}(\mathtt{0x20}) = 1`$, $`u^2 + u + \alpha`$ is irreducible over $`\mathbb{F}_{2^8}`$ ([Artin & Schreier, 1927](08-calibration-references-and-map.md#ref-as1927)):

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \mathtt{0x20}), \qquad a = a_0 + a_1 u \longleftrightarrow a_0 + 2^8 a_1.
```

- **Generator:** $`g_{16} = \mathtt{0x0104} = \mathtt{0x04} + u`$ (primitive of order $`65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257`$).
- **Frobenius, trace, norm & inverse:** Iterating $`u^2 = u \oplus \alpha`$ gives $`u^{2^8} = u \oplus 1`$:

```math
\phi_8(a_0 + a_1 u) = (a_0 \oplus a_1) + a_1 u, \qquad \mathrm{Tr}_{16/8}(a) = a_1, \qquad N_{16/8}(a) = a_0(a_0 \oplus a_1) \oplus \alpha a_1^2 \in \mathbb{F}_{2^8}, \qquad a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)}.
```

- **Pre-folded 3-multiply Karatsuba:** With $`(K_0, K_1, K_2) = (w_0, \alpha w_1, w_0 \oplus w_1)`$, $`p_0 = a_0 K_0`$, $`p_1 = a_1 K_1`$, $`p_2 = (a_0 \oplus a_1) K_2`$ gives $`a w = (p_0 \oplus p_1) + (p_0 \oplus p_2) u`$ (`0.75` muls/B/stage generic; `0.50` when $`w_1 = 0`$). Exhaustive zero/unit patterns of $`(w_0, w_1, K_1, K_2)`$ yield 16 algebraic patterns grouped into 15 dispatch classes in [code_math.md §2](../../code_math.md#2-tower-arithmetic). *(Worked example: $`a = \mathtt{0x8357}`$, $`w = \mathtt{0xA431} \implies (K_0, K_1, K_2) = (\mathtt{0x31}, \mathtt{0x39}, \mathtt{0x95})`$, $`a w = \mathtt{0x58E6}`$, $`a^{-1} = \mathtt{0x46AF}`$.)*

### 2.3 Tier 3: The Iterated Extension with Beta = 0x2000

Set $`\beta = \alpha u = \mathtt{0x2000}`$ ($`\mathrm{Tr}_{16/2}(\beta) = \mathrm{Tr}(\alpha) = 1`$, $`\delta(\beta) = u`$):

```math
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \mathtt{0x2000}), \qquad A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u) v.
```

- **Sparse Frobenius & Recursive Norm Inverse:** $`\phi_8(v) = v \oplus u`$, $`\phi_{16}(v) = v \oplus 1`$, $`\phi_{16}(A_0 + A_1 v) = (A_0 \oplus A_1) + A_1 v`$, and $`N_{32/16}(A) = A_0(A_0 \oplus A_1) \oplus \beta A_1^2 \in \mathbb{F}_{2^{16}}`$ reduces $`\mathbb{F}_{2^{32}}`$ inversion to $`\mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$ (batchable via [Montgomery, 1987](08-calibration-references-and-map.md#ref-montgomery1987)).
- **Two-Level Karatsuba & 3-Log Scalar Multiply:** Generic payload constants cost 9 byte multiplies (`1.125` muls/B/stage). Scalar multiplication folds $`\log_{g_{16}}(\beta) = 52{,}470`$ into three $`\mathbb{F}_{2^{16}}`$ log/exp products $`p = A_0 B_0`$, $`q = \beta A_1 B_1`$, $`r = (A_0 \oplus A_1)(B_0 \oplus B_1)`$. *(Example: $`A = \mathtt{0x05128357} \implies N_{32/16}(A) = \mathtt{0x0CCC}`$, $`A^{-1} = \mathtt{0x51B0DA44}`$.)*

### 2.4 Theorem 2.1: Transform Subspace, Full Horizon, and Triple Subfield Collapse

Every unshifted single-block transform domain $`V_t`$ ($`T = 2^t \le 2^{24}`$) lies in $`W_{24} = V_{24} = \{b_0 + b_1 u + b_2 v\}`$, while the coordinate horizon $`W_{32} = \mathbb{F}_{2^{32}}`$ extends the basis across all 32 dimensions:

```math
v_j = \mathrm{cb}_8[j], \qquad v_{8+j} = \mathrm{cb}_8[j]\, u, \qquad v_{16+j} = \mathrm{cb}_8[j]\, v, \qquad v_{24+j} = \mathrm{cb}_8[j]\, uv \qquad (0 \le j < 8).
```

Define $`s_0(x) = x`$ and $`s_{j+1}(x) = s_j(x)^2 \oplus s_j(x)`$.

**Theorem 2.1 (32-Dimensional Artin–Schreier Vanishing & Triple Subfield Collapse).**
1. *(Lucas expansion.)* $`s_j(x) = \bigoplus_{0 \le r \le j,\, r \preceq j} x^{2^r}`$, so $`s_8(x) = x^{2^8} \oplus x`$, $`s_{16}(x) = x^{2^{16}} \oplus x`$, $`s_{24}(x) = x^{2^{24}} \oplus x^{2^{16}} \oplus x^{2^8} \oplus x`$, and $`s_{32}(x) = x^{2^{32}} \oplus x`$.
2. *(Subfield projections & seam composition.)* $`s_8(a_0 + a_1 u) = a_1`$, $`s_{16}(A_0 + A_1 v) = A_1`$, $`s_{24}(A) = b_3`$, and $`s_{8+r} = s_r \circ s_8`$, $`s_{16+r} = s_r \circ s_{16}`$, $`s_{24+r} = s_r \circ s_{24}`$.
3. *(Lower-triangular orthogonality & unit derivatives.)* For all 528 pairs $`0 \le k \le j \lt 32`$, $`s_j(v_k) = \delta_{j, k}`$. Thus $`\rho_j = s_j(v_j) = 1`$ ($`j \lt 32`$), $`s'_j(x) \equiv 1`$, and $`s_j(x) = \prod_{z \in V_j}(x \oplus z)`$ ($`j \le 32`$).
4. *($`\mathbb{F}_4`$ pairing.)* For every even stage $`2r`$ ($`0 \le r \lt 16`$), $`s_{2r}(v_{2r+1}) = \zeta_4 = \mathtt{0xD7}`$.

**Proof.** (1) Induction via Pascal's rule and Lucas's theorem mod $`2`$. (2) Immediate from $`s_8 = \phi_8 \oplus \mathrm{Id}`$ on $`\mathbb{F}_{2^{16}}`$, $`s_{16} = \phi_{16} \oplus \mathrm{Id}`$ on $`\mathbb{F}_{2^{32}}`$, and iteration of $`y \mapsto y^2 \oplus y`$. (3) Direct check on $`\mathrm{cb}_8`$ combined with seam composition at $`j = 8q + r`$; differentiating the Lucas expansion leaves $`x^{2^0} \mapsto 1`$. (4) Seam composition reduces $`s_{8q+2m}(v_{8q+2m+1})`$ to $`s_{2m}(v_{2m+1}) = \zeta_4`$. $`\blacksquare`$

*(Quantifier caution: $`s_j(v_k) = \delta_{j, k}`$ holds on the lower triangle $`k \le j`$ only; the single-step Cantor chain $`v_k^2 \oplus v_k = v_{k-1}`$ breaks beyond byte $`0`$. All proofs rely solely on seam composition and lower-triangular orthogonality.)*

### 2.5 Why an Iterated Quadratic 32-Bit Field Beats a Cubic 24-Bit Field

Because $`16 \nmid 24`$, $`\mathbb{F}_{2^{24}}`$ cannot contain $`\mathbb{F}_{2^{16}}`$, capping the horizon at $`2^{24}`$ and forcing indivisible cubic arithmetic (`25.33–28.0` byte-muls/B at $`n = 24`$ on unaligned 3-byte symbols). By contrast, $`\Phi_{32}`$ enjoys `8 + 8 + (n - 16)` double collapse (`19.0` byte-muls/B at $`n = 24`$), recursive norm inversion, 4-byte alignment, and a $`256\times`$ larger horizon.

---

[**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 2: Additive FFT Calculus →](02-additive-fft-calculus.md)
