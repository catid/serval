# Chapter 1: Coding Paradigms & the 32-Bit Iterated Artin–Schreier Tower

[**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 2: Additive FFT Calculus →](02-additive-fft-calculus.md)

> [!NOTE]
> **What you'll learn in this chapter:** Why causal sliding-window erasure coding eliminates block-buffering delay for live streams — comparing **Serval v1 Mode 2** (subspace-Cauchy streaming) and **Serval v2** (`R4`/`R6` + `M2-DEC`, `T32`/`T64`, [Ch. 9](09-serval-v2-streaming.md)) against fixed-rate block codes — and how stacking quadratic Artin–Schreier extensions ($`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}} \subset \mathbb{F}_{2^{64}}^{\mathrm{tower}}`$, `0x11D` / $`\alpha = \mathtt{0x20}`$ / $`\beta = \mathtt{0x2000}`$) unlocks triple subfield collapse and zero-multiply Frobenius conjugation.

---

## 1. Causal Streaming Erasure Coding from First Principles

### 1.1 Streaming vs. Block Erasure Coding

A sender transmits packets $`D_0, D_1, \dots`$ over an erasure channel. Block codes buffer an entire block of $`K`$ source packets before closing a coding window, whereas causal sliding-window streaming codes emit source packets immediately with zero buffering latency and protect a rolling window of the most recent $`W`$ packets:

| Paradigm | Representative Codecs | Block Latency | Redundancy Horizon | Recovery Guarantee | Typical Workload |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Fixed-rate MDS | Cheetah, Leopard, ISA-L | Full block | Fixed $`R`$, chosen up front | $`0`$ failure (MDS) | Storage stripes with fixed redundancy |
| Zero-delay causal sliding window | **Serval v1 Mode 2**, **Serval v2 `R4`/`R6`/`M2-DEC`/`T32`/`T64`**, Siamese, CauchyCaterpillar, RFC 8681 | Zero (per-packet) | Unbounded stream ($`W \le 16{,}384`$) | Full column rank ([Ch. 7](07-mode2-causal-streaming.md), [Ch. 9](09-serval-v2-streaming.md)) | Real-time video, VoIP, gaming, telemetry, QUIC/UDP |

For v1 Mode 2, an unmasked common-support Cauchy block is MDS whenever repair and source coordinates are pairwise distinct and disjoint; a masked staircase recovers all unrestricted field unknowns if and only if it has full column rank ([Ch. 7 §5.5](07-mode2-causal-streaming.md#55-the-three-stage-causal-decoder)). For v2 `T32`/`T64`, shifted-Cauchy trace-mismatch theorems machine-checked in Lean 4 certify nonsingularity across every `T32` ($`e \le 3`$) staircase and all critical degree-8 `T64` ($`e = 4`$) masks ([Ch. 10 §10.3](10-serval-v2-formal-proofs.md#103-shifted-cauchy-trace-mismatch-8-theorems)).

### 1.2 Classical Reed–Solomon & Causal Cauchy Foundations

A classical $`(N, K)`$ Reed–Solomon code ([Reed & Solomon, 1960](08-calibration-references-and-map.md#ref-rs1960)) interpolates a unique polynomial $`P \in \mathbb{F}[x]_{\lt K}`$ over distinct evaluation points $`\xi_0, \dots, \xi_{N-1}`$. Expressing the evaluation at a repair coordinate $`x_r`$ via Lagrange interpolation yields a Cauchy linear combination of the covered source packets $`D_j`$ weighted by $`(x_r \oplus y_j)^{-1}`$. Serval v1 Mode 2 evaluates aligned $`G`$-packet chunks of this Cauchy sum via $`\mathbb{F}_{2^8}`$-collapsed Lin–Chung–Han additive FFTs ([Ch. 2](02-additive-fft-calculus.md), [Ch. 7](07-mode2-causal-streaming.md)), while Serval v2 `R4`/`R6` replaces chunk transforms on steady-state windows with odd-order multiplicative DFTs plus moving-origin polynomial moments ([Ch. 9](09-serval-v2-streaming.md)).

---

## 2. The 32-Dimensional Iterated Artin–Schreier Tower

In characteristic $`2`$, $`a + b = a - b = a \oplus b`$, $`(a \oplus b)^{2^k} = a^{2^k} \oplus b^{2^k}`$ (Freshman's Dream), and $`\phi_k(x) = x^{2^k}`$ is a field automorphism. Serval shares Cheetah-RS's three-tier tower $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$, extends its unit-normalized basis from 24 to 32 dimensions, and adds a fourth rung $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$ for v2 `T64` ([Ch. 9 §9.1](09-serval-v2-streaming.md#91-tower-gf264-fourth-rung-for-t64)).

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
