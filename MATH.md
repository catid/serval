# Mathematical & Algorithmic Foundations of Cheetah-Rateless

This document presents the **first-principles mathematical theory, exact algebraic proofs, and golden regression vectors** behind **Cheetah-Rateless** — a dual-mode exact-MDS rateless erasure coding library uniting:

- **Mode 1 (`FountainEncoder` / `FountainDecoder`):** A **horizon-free, exact-MDS block fountain** supporting $1 \le K \le 16{,}777{,}215$ ($2^{24} - 1$) repairable source packets, arbitrary payload lengths $S \ge 1$ bytes, **0.000% reception overhead** (any $K$ distinct packets across the full $2^{32} = 4{,}294{,}967{,}296$ field coordinate horizon — up to $4{,}278{,}190{,}080$ distinct repairs even at $K = 16{,}777{,}215$ — reconstruct the block bit-for-bit), zero-shuffle lazy field escalation across $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$, $O(T + B_{\mathrm{emit}} \log B_{\mathrm{emit}})$ micro-batched repair emission, and $O(K \log K)$ horizon-free Swap-Ratio decoding.
- **Mode 2 (`StreamEncoder` / `StreamDecoder`):** A **zero-delay causal sliding-window streaming FEC** supporting $16 \le W \le 16{,}384$ active packets, zero block-buffering latency, unshifted pure-$\mathbb{F}_{2^8}$ Origin-Translated Subspace-Cauchy chunk transforms, collision-free keyed parity cosets, and a 3-stage causal staircase peeler with $O(E^2)$ / $O(E \log^2 E)$ closed-form Cauchy burst recovery.

> **Architectural lineage:** All finite-field constants, byte/element packing orders, Artin–Schreier Cantor basis vectors, vanishing polynomials, GFNI affine matrix orientations, and subfield-collapsed `PhiLCH16` / `PhiLCH32` additive FFT conventions match **Cheetah-RS** (`catid/cheetah`) bit-for-bit.

---

## Table of Contents

1. [Notation & Global Conventions](#notation--global-conventions)
2. [Iterated Artin–Schreier Finite-Field Tower & Cantor Basis](#1-iterated-artinschreier-finite-field-tower--cantor-basis)
3. [Mode 1: Exact-MDS Horizon-Free Block Fountain](#2-mode-1-exact-mds-horizon-free-block-fountain)
4. [Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC](#3-mode-2-zero-delay-causal-sliding-window-streaming-fec)
5. [Empirical Dispatch Thresholds](#4-empirical-dispatch-thresholds)
6. [Primary Literature & References](#5-primary-literature--references)

---

## Notation & Global Conventions

| Symbol | Meaning |
| :--- | :--- |
| $\mathbb{F}_{2^b} = \mathrm{GF}(2^b)$ | Binary finite field of extension degree $b \in \{8, 16, 32\}$; addition and subtraction both equal bitwise XOR ($\oplus$). |
| $K, S$ | Source block packet count ($1 \le K \le 2^{24} - 1 = 16{,}777{,}215$, ALL repairable out to coordinate $2^{32} - 1 = \texttt{0xFFFFFFFF}$!) and packet payload size in bytes ($S \ge 1$, arbitrary odd or aligned). |
| $T = 2^t = \operatorname{next\_pow2}(K)$ | Power-of-two Block-0 transform domain size ($K \le T \le 2^{24} = 16{,}777{,}216$); shortened slots $[K, T)$ carry known value $0$. |
| $L = \lceil S / 4 \rceil$ | Quarter-plane byte length per packet; internal SIMD plane row stride is $L_{\mathrm{stride}} = \operatorname{alias\_free\_row\_stride}(L, 64)$ (64B-aligned with $+64\,\mathrm{B}$ padding whenever $L_{\mathrm{stride}} \equiv 0 \pmod{1024}$ to prevent L1d/L2 set-associativity aliasing). |
| $W_{32} = \operatorname{span}_{\mathbb{F}_2}(v_0, \dots, v_{31}) = \mathbb{F}_{2^{32}}$ | Full 32-dimensional Frobenius-aligned Artin–Schreier Cantor basis spanning **all** $2^{32} = 4{,}294{,}967{,}296$ elements of $\mathbb{F}_{2^{32}}$. |
| $V_j = \operatorname{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})$ | $j$-dimensional prefix subspace of $W_{32}$ ($\lvert V_j \rvert = 2^j$, $V_0 = \{0\}$, $V_8 = \mathbb{F}_{2^8}$, $V_{16} = \mathbb{F}_{2^{16}}$, $V_{32} = \mathbb{F}_{2^{32}}$). |
| $\omega_i = \bigoplus_{j : (i \gg j)\,\&\,1} v_j$ | $\mathbb{F}_2$-linear evaluation bijection $\{0, \dots, 2^{32}-1\} \xrightarrow{\sim} \mathbb{F}_{2^{32}}$ ($\omega_0 = 0$, $\omega_{i \oplus e} = \omega_i \oplus \omega_e$). |
| $s_j(x), \rho_j, \kappa_j$ | Monic vanishing polynomial on $V_j$, normalization constant $\rho_j = s_j(v_j) = 1$, and formal derivative $\kappa_j = s'_j(x) = 1$ across all $32$ stages ($0 \le j < 32$). |
| $\bar{X}_k(x) = \prod_{j : (k \gg j)\,\&\,1} s_j(x)$ | Lin–Chung–Han (LCH) monic novel polynomial basis of degree $k$ ($0 \le k < 2^{24}$ for Block-0 transforms). |
| $S_0, L_0, R_{\mathrm{set}}$ | Mode 1 surviving systematic indices $S_0 \subseteq [0, K)$, lost systematic indices $L_0 = [0, K) \setminus S_0$ ($\lvert L_0 \rvert = e_0$), and received repair coordinates $R_{\mathrm{set}} \subset [T, 2^{32})$ ($\lvert R_{\mathrm{set}} \rvert = e_0$). |
| $W, G = 2^g, B_p = 2^p$ | Mode 2 causal sliding-window width ($16 \le W \le 16{,}384$), aligned source chunk size ($G \ge 16$), and parity micro-coset size ($p = 4, B_p = 16$). |
| Conventions | Empty sums equal $0$; empty products equal $1$; $\deg(0) = -\infty$; `xor` / $\oplus$ denotes bitwise / $\mathbb{F}_2$ addition. |

---

## 1. Iterated Artin–Schreier Finite-Field Tower & Cantor Basis

### 1.1 Three-Tier Field Tower ($\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$)

Cheetah-Rateless builds a nested chain of quadratic Artin–Schreier extensions over the AES base field:

#### Tier 1: Base Field $\mathbb{F}_{2^8}$ (`0x11B`)

```math
\mathbb{F}_{2^8} \;=\; \mathbb{F}_2[x] \,/\, (x^8 + x^4 + x^3 + x + 1) \qquad (\texttt{0x11B}),
```

matching x86 VEX GFNI `vgf2p8mulb` (`_mm256_gf2p8mul_epi8`) bit-for-bit.

- **Primitive element:** $g = \texttt{0x03}$ (multiplicative order $255$).
- **Embedded subfield $\mathbb{F}_4$:** $\{ \texttt{0x00},\; \texttt{0x01},\; w = \texttt{0xBC} = g^{170},\; w^2 = \texttt{0xBD} = g^{85} \}$, satisfying $w^2 \oplus w \oplus 1 = 0$ and $w^3 = 1$.
- **Absolute trace:** $\operatorname{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(a) = \bigoplus_{i=0}^{7} a^{2^i} \in \{0, 1\}$.
- **Canonical Cantor-8 basis:**

```math
\mathrm{cb}_8 \;=\; (\texttt{0x01},\; \texttt{0xBC},\; \texttt{0x5C},\; \texttt{0x0C},\; \texttt{0xAE},\; \texttt{0x5A},\; \texttt{0x0E},\; \texttt{0x84}).
```

- **GFNI `vgf2p8affineqb` Matrix Orientation:** Under `_mm256_gf2p8affine_epi64_epi8(x, M, imm8)`, output bit $i \in \{0, \dots, 7\}$ ($0 = \text{LSB}$, $7 = \text{MSB}$) is:

```math
\mathrm{out}[i] \;=\; \operatorname{parity}\!\big(M.\mathrm{byte}[7 - i] \;\&\; x\big) \;\oplus\; \mathrm{imm8}[i], \qquad M.\mathrm{byte}[k] = (M \gg 8k) \;\&\; \texttt{0xFF}.
```

For any $\mathbb{F}_2$-linear map $f: \mathbb{F}_{2^8} \to \mathbb{F}_{2^8}$, bit $k$ of row $M.\mathrm{byte}[7 - i]$ equals bit $i$ of $f(1 \ll k)$. Golden test vectors for constant multiplication $x \mapsto c \cdot x$ (`imm8 = 0`):

| Multiplier $c$ | Exact 64-bit `vgf2p8affineqb` Matrix `gf8_affine_matrix(c)` |
| :--- | :--- |
| `0x00` | `0x0000000000000000ULL` |
| `0x01` (identity) | `0x0102040810204080ULL` |
| `0x02` ($x \mapsto x \cdot \texttt{0x02} \bmod \texttt{0x11B}$) | `0x8081028488102040ULL` |

#### Tier 2: Quadratic Extension $\mathbb{F}_{2^{16}}$ ($\alpha = \texttt{0x20}$)

Since $\operatorname{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\texttt{0x20}) = 1$, the Artin–Schreier polynomial $u^2 + u + \alpha$ with $\alpha = \texttt{0x20} = x^5$ is irreducible over $\mathbb{F}_{2^8}$:

```math
\mathbb{F}_{2^{16}} \;=\; \mathbb{F}_{2^8}[u] \,/\, (u^2 + u + \texttt{0x20}).
```

- **Packed layout:** $a = a_0 + a_1 u \;\longleftrightarrow\; \mathrm{uint16\_t}(a_0) \mid (\mathrm{uint16\_t}(a_1) \ll 8)$. The subfield $\mathbb{F}_{2^8}$ embeds directly at $a_1 = 0$.
- **1-XOR Frobenius endomorphism $\phi_8(a) = a^{2^8}$:** Because $u^2 = u \oplus \alpha$, iterating squaring 8 times gives $u^{2^8} = u \oplus \operatorname{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = u \oplus 1$. Since $a_0^{2^8} = a_0$ and $a_1^{2^8} = a_1$:

```math
\phi_8(a_0 + a_1 u) \;=\; (a_0 \oplus a_1) + a_1 u.
```

- **Relative trace, absolute trace, norm, and inverse:**

```math
\operatorname{Tr}_{16/8}(a) = a \oplus \phi_8(a) = a_1, \qquad
\operatorname{Tr}_{16/2}(a) = \operatorname{Tr}_8(a_1),
```
```math
N_{16/8}(a) = a \cdot \phi_8(a) = a_0(a_0 \oplus a_1) \oplus \alpha\, a_1^2 \in \mathbb{F}_{2^8}, \qquad
a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)} \quad (a \neq 0).
```

- **Pre-folded 3-multiply Karatsuba:** For any constant twiddle $w = w_0 + w_1 u$, precompute $(K_0, K_1, K_2) = (w_0,\; \alpha\, w_1,\; w_0 \oplus w_1) \in \mathbb{F}_{2^8}^3$. Then for any $a = a_0 + a_1 u$:

```math
p_0 = a_0 K_0, \quad p_1 = a_1 K_1, \quad p_2 = (a_0 \oplus a_1) K_2, \qquad
a \cdot w = (p_0 \oplus p_1) + (p_0 \oplus p_2)\, u.
```

This reduces constant multiplication in $\mathbb{F}_{2^{16}}$ to at most 3 $\mathbb{F}_{2^8}$ multiplies ($0.75$ muls/byte/stage across the 2-byte symbol), and collapses further to $0$, $1$, or $2$ multiplies on the 14 sparse twiddle loci (`Zero`, `One`, `Subfield`, `Imaginary*`, `Diagonal*`, `UnitK*`).

#### Tier 3: Iterated Quadratic Extension $\mathbb{F}_{2^{32}}$ ($\beta = \texttt{0x2000}$)

Setting $\beta = \alpha \cdot u = \texttt{0x2000} \in \mathbb{F}_{2^{16}}$, its absolute trace is $\operatorname{Tr}_{16/2}(\beta) = \operatorname{Tr}_8(\alpha) = 1$, so $v^2 + v + \beta$ is irreducible over $\mathbb{F}_{2^{16}}$:

```math
\mathbb{F}_{2^{32}} \;=\; \mathbb{F}_{2^{16}}[v] \,/\, (v^2 + v + \texttt{0x2000}).
```

- **Packed layout:** $A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u) v \;\longleftrightarrow\; \mathrm{uint32\_t}(A_0) \mid (\mathrm{uint32\_t}(A_1) \ll 16)$. Both $\mathbb{F}_{2^8}$ ($b_1 = b_2 = b_3 = 0$) and $\mathbb{F}_{2^{16}}$ ($b_2 = b_3 = 0$) embed without bit permutation.
- **Frobenius $\phi_{16}(A) = A^{2^{16}}$ and norm:** Because $v^{2^{16}} = v \oplus \operatorname{Tr}_{16/2}(\beta) = v \oplus 1$:

```math
\phi_{16}(A_0 + A_1 v) = (A_0 \oplus A_1) + A_1 v, \qquad
N_{32/16}(A) = A_0(A_0 \oplus A_1) \oplus \beta\, A_1^2 \in \mathbb{F}_{2^{16}}, \qquad
A^{-1} = \frac{\phi_{16}(A)}{N_{32/16}(A)}.
```

- **2-level pre-folded Karatsuba (`LinTw32`):** For constant $W = W_0 + W_1 v$, precomputing $m_0 = \mathrm{tw}_{16}(W_0)$, $m_1 = \mathrm{tw}_{16}(\beta W_1)$, and $m_2 = \mathrm{tw}_{16}(W_0 \oplus W_1)$ yields 9 $\mathbb{F}_{2^8}$ bytes enabling full $\mathbb{F}_{2^{32}}$ constant multiplication in 9 $\mathbb{F}_{2^8}$ multiplies ($2.25$ muls/byte/stage, or $1.125$ muls/byte/stage per butterfly since one half-butterfly shares the multiply).

---

### 1.2 Full 32-Dimensional Cantor Basis $W_{32} = \mathbb{F}_{2^{32}}$, Vanishing Polynomials $s_j(x)$, and Triple Subfield Collapse

Define all 32 ordered $\mathbb{F}_2$-basis vectors $v_0, \dots, v_{31} \in \mathbb{F}_{2^{32}}$:

```math
v_j = \mathrm{cb}_8[j], \qquad
v_{8 + j} = \mathrm{cb}_8[j] \cdot u = \mathrm{cb}_8[j] \ll 8, \qquad
v_{16 + j} = \mathrm{cb}_8[j] \cdot v = \mathrm{cb}_8[j] \ll 16, \qquad
v_{24 + j} = \mathrm{cb}_8[j] \cdot u v = \mathrm{cb}_8[j] \ll 24 \qquad (0 \le j < 8).
```

The evaluation bijection $\omega_i = \bigoplus_{j : (i \gg j)\,\&\,1} v_j$ maps $\{0, \dots, 2^{32}-1\}$ onto **all of $\mathbb{F}_{2^{32}}$** ($W_{32} = \{ b_0 + b_1 u + b_2 v + b_3 uv : b_0, b_1, b_2, b_3 \in \mathbb{F}_{2^8} \}$), applying the 256-entry Cantor-8 LUT independently to each of the 4 bytes of `idx` (with exact inverse `omega32_index`).

Define the Artin–Schreier vanishing polynomials recursively by:

```math
s_0(x) = x, \qquad s_{j+1}(x) = s_j(x)^2 \oplus s_j(x) \qquad (j \ge 0).
```

#### Theorem 1.0 (Full 32-Dimensional Artin–Schreier Tower Vanishing & Triple Subfield Collapse)

Over the tower $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$ with basis $v_0, \dots, v_{31}$:

1. **Linearity & Lucas monomial expansion:** Every $s_j(x)$ is a monic $\mathbb{F}_2$-linearized polynomial of degree $2^j$ with coefficients strictly in $\mathbb{F}_2$:
   ```math
   s_j(x) \;=\; \sum_{r=0}^{j} \left[\binom{j}{r} \bmod 2\right] x^{2^r} \;=\; \bigoplus_{\substack{0 \le r \le j \\ (r \,\&\, j) = r}} x^{2^r}.
   ```
   In particular, $s_8(x) = x^{2^8} \oplus x$, $s_{16}(x) = x^{2^{16}} \oplus x$, $s_{24}(x) = x^{2^{24}} \oplus x^{2^{16}} \oplus x^{2^8} \oplus x = s_8(s_{16}(x))$, and $s_{32}(x) = x^{2^{32}} \oplus x \equiv 0$ on $\mathbb{F}_{2^{32}}$.
2. **Exact subfield projection identities:**
   - For every $a = a_0 + a_1 u \in \mathbb{F}_{2^{16}}$: $s_8(a) = \phi_8(a) \oplus a = a_1 \in \mathbb{F}_{2^8}$.
   - For every $A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u) v \in \mathbb{F}_{2^{32}}$:
     $s_{16}(A) = \phi_{16}(A) \oplus A = A_1 \in \mathbb{F}_{2^{16}}$,
     $s_{24}(A) = s_8(s_{16}(A)) = s_8(A_1) = b_3 = (A \gg 24) \in \mathbb{F}_{2^8}$,
     and $s_8(v) = u = \texttt{0x00000100}$.
   - Composition holds identically on all of $\mathbb{F}_{2^{32}}$: $s_{8+r}(x) = s_r(s_8(x))$, $s_{16+r}(x) = s_r(s_{16}(x))$, and $s_{24+r}(x) = s_r(s_{24}(x)) = s_r(x \gg 24)$ for every $r \ge 0$.
3. **Triangular Cantor orthogonality & unit derivatives across all 32 dimensions:** For all $0 \le k \le j < 32$ ($528$ pairs, proved at compile time via `static_assert(verify_tower_cantor32_constexpr())`):
   ```math
   s_j(v_k) \;=\; \delta_{j, k} \;=\; \begin{cases} 0 & k < j, \\ 1 & k = j, \end{cases}
   \qquad \rho_j = s_j(v_j) = 1, \qquad \kappa_j = s'_j(x) = 1.
   ```
4. **Universal $\mathbb{F}_4$-decoupled pairing:** For every even stage $2r$ ($r = 0, \dots, 15$), $s_{2r}(v_{2r+1}) = \texttt{0xBC} = w \in \mathbb{F}_4$.

**Proof.**
1. Proceed by induction on $j$. For $j=0$, $s_0(x) = x = \binom{0}{0} x^{2^0}$. Assuming the formula holds for $j$, squaring in characteristic 2 shifts exponents $r \mapsto r + 1$, giving
   $s_{j+1}(x) = \bigoplus_{r} \big[\binom{j}{r-1} + \binom{j}{r}\big] x^{2^r} = \bigoplus_{r=0}^{j+1} \binom{j+1}{r} x^{2^r}$ by Pascal's identity, and Lucas's theorem yields $\binom{j}{r} \equiv 1 \pmod{2} \iff (r \,\&\, j) = r$. Since $8 = 2^3, 16 = 2^4, 32 = 2^5$ have Hamming weight 1, $s_8(x) = x^{2^8} \oplus x$, $s_{16}(x) = x^{2^{16}} \oplus x$, and $s_{32}(x) = x^{2^{32}} \oplus x$; for $24 = (11000)_2$, the submasks are $\{0, 8, 16, 24\}$, giving $s_{24}(x) = s_8(s_{16}(x))$. Every $x \mapsto x^{2^r}$ is $\mathbb{F}_2$-linear, so $s_j(x \oplus y) = s_j(x) \oplus s_j(y)$.
2. On $\mathbb{F}_{2^{16}}$, $s_8(a_0 + a_1 u) = \phi_8(a_0 + a_1 u) \oplus (a_0 + a_1 u) = a_1$. On $\mathbb{F}_{2^{32}}$, $s_{16}(A_0 + A_1 v) = \phi_{16}(A_0 + A_1 v) \oplus (A_0 + A_1 v) = A_1$, and hence $s_{24}(A) = s_8(s_{16}(A)) = s_8(b_2 + b_3 u) = b_3 = A \gg 24 \in \mathbb{F}_{2^8}$. Applying the Artin–Schreier map $y \mapsto y^2 \oplus y$ $r$ times to $s_8(x)$, $s_{16}(x)$, and $s_{24}(x)$ yields $s_{8+r}(x) = s_r(s_8(x))$, $s_{16+r}(x) = s_r(s_{16}(x))$, and $s_{24+r}(x) = s_r(s_{24}(x))$. For $v \in \mathbb{F}_{2^{32}}$, direct induction gives $s_8(v) = \bigoplus_{k=0}^{7} (\alpha u)^{2^k} = u \cdot \operatorname{Tr}_8(\alpha) \oplus \bigoplus_{0 \le m < k \le 7} \alpha^{2^k + 2^m} = u \oplus 0 = u$ (and hence $s_{16}(v) = s_8(u) = 1$).
3. By direct verification on $\mathrm{cb}_8$ over $\mathbb{F}_{2^8}$, $s_j(v_k) = \delta_{j,k}$ for $0 \le k \le j < 8$ and $s_{2r}(v_{2r+1}) = \texttt{0xBC}$ for $r \in \{0,1,2,3\}$. For $8 \le j = 8 + r < 16$: if $k < 8$ then $v_k \in \mathbb{F}_{2^8} \implies s_8(v_k) = 0 \implies s_{8+r}(v_k) = 0$; if $k = 8 + m$ ($m \le r$), $s_8(v_{8+m}) = \mathrm{cb}_8[m] = v_m$, so $s_{8+r}(v_{8+m}) = s_r(v_m) = \delta_{r,m}$ and $s_{8+2q}(v_{8+2q+1}) = \texttt{0xBC}$. Identically, for $16 \le j = 16 + r < 24$: $s_{16}(v_k) = 0$ for $k < 16$ and $s_{16}(v_{16+m}) = v_m$, giving $s_{16+r}(v_k) = \delta_{16+r, k}$ and $s_{16+2q}(v_{16+2q+1}) = \texttt{0xBC}$. Finally, for $24 \le j = 24 + r < 32$: every $v_k$ with $k < 24$ has byte-3 $b_3 = 0 \implies s_{24}(v_k) = 0 \implies s_{24+r}(v_k) = 0$, while $v_{24+m} = \mathrm{cb}_8[m] \ll 24$ has $s_{24}(v_{24+m}) = \mathrm{cb}_8[m] = v_m$, giving $s_{24+r}(v_{24+m}) = s_r(v_m) = \delta_{r, m}$ and $s_{24+2q}(v_{24+2q+1}) = s_{2q}(v_{2q+1}) = \texttt{0xBC}$! Differentiating $s_j(x) = x \oplus \bigoplus_{r \ge 1, (r\&j)=r} x^{2^r}$ annihilates every even power $x^{2^r}$ ($r \ge 1$) in characteristic 2, leaving $s'_j(x) = 1$ identically across all $32$ stages. ■

Because $s_j(V_j) = \{0\}$ and $\deg(s_j) = 2^j = \lvert V_j \rvert$, $s_j(x) = \prod_{u \in V_j} (x \oplus u)$ is the exact monic vanishing polynomial of $V_j$.

---

### 1.3 Novel Polynomial Basis, Dynamic Subfield Collapse (`PhiLCH16` / `PhiLCH32`), Formal Derivative & Basis Conversion

For $k \in \{0, \dots, 2^{24}-1\}$, the monic Lin–Chung–Han **novel basis** is:

```math
\bar{X}_k(x) \;=\; \prod_{j : (k \gg j)\,\&\,1} s_j(x) \qquad (\deg \bar{X}_k = k).
```

For a polynomial $P(x) = \sum_{k=0}^{N-1} c_k \bar{X}_k(x)$ of degree $< N = 2^q$ evaluated on the coset $\gamma \oplus V_q = \{ \gamma \oplus \omega_i : 0 \le i < N \}$:

- **Forward LCH-FFT** ($st = q-1$ down to $0$, half-stride $h = 2^{st}$, group $g \in [0, N/(2h))$):
  With twiddle $w = s_{st}(\gamma) \oplus s_{st}(\omega_{g \cdot 2h})$,
  ```math
  x' = x \oplus w \cdot y, \qquad y' = x' \oplus y \;=\; x \oplus (w \oplus 1) \cdot y.
  ```
- **Inverse LCH-IFFT** ($st = 0$ up to $q-1$, exact inverse):
  ```math
  y' = x \oplus y, \qquad x' = x \oplus w \cdot y'.
  ```
- **Dynamic Per-Stage Subfield Collapse:** Across all groups $g$ of stage $st$ in a size-$2^q$ transform at field shift $\gamma$, the set of twiddles spans $s_{st}(\gamma) \oplus \operatorname{span}_{\mathbb{F}_2}\{ s_{st}(v_k) : st < k < q \}$. Computing the bitwise OR
  ```math
  \mathrm{mask\_or}(st, \gamma, q) \;=\; s_{st}(\gamma) \;\big|\; \bigvee_{k = st + 1}^{q - 1} s_{st}(v_k)
  ```
  provably classifies the exact minimal subfield containing every twiddle of stage $st$:
  - $(\mathrm{mask\_or} \gg 8) = 0 \implies$ **pure $\mathbb{F}_{2^8}$** (all 4 byte planes decouple independently $\to$ Fused Radix-8, $0.50$ muls/byte/stage);
  - $(\mathrm{mask\_or} \gg 16) = 0 \implies$ **pure $\mathbb{F}_{2^{16}}$** (planes $(P_0, P_1)$ and $(P_2, P_3)$ decouple $\to$ Fused Radix-4, $0.75$ muls/byte/stage);
  - otherwise $\implies$ **full $\mathbb{F}_{2^{32}}$** (Radix-2, $1.125$ muls/byte/stage).
  For $\gamma = 0$: in `PhiLCH16` ($q \le 16$), stages $st \in [8, 15]$ collapse to pure $\mathbb{F}_{2^8}$; in `PhiLCH32` ($q \le 24$), stages $[16, 23]$ collapse to pure $\mathbb{F}_{2^8}$ and stages $[8, 15]$ collapse to pure $\mathbb{F}_{2^{16}}$. For arbitrary full-field coset shifts $\gamma \in \mathbb{F}_{2^{32}}$ (including byte-3 coordinates $\ge 2^{24}$), `stage_tier_for_shift` dynamically checks $s_{st}(\gamma)$ so stages $[16, 23]$ safely remain in $\mathbb{F}_{2^{16}}$ whenever $b_3 \neq 0$ (and collapse to $\mathbb{F}_{2^8}$ whenever $b_3 = 0$).

- **Zero-Multiply Novel-Basis Formal Derivative (Arbitrary Length $\mathrm{len}$):**
  Because $s'_j(x) = 1$ for all $j = 0, \dots, 31$, the product rule gives $\bar{X}'_k(x) = \bigoplus_{j : k_j = 1} \bar{X}_{k \setminus \{j\}}(x)$. Hence for any polynomial $P(x) = \sum_{k=0}^{\mathrm{len}-1} c_k \bar{X}_k(x)$ of **any** length $\mathrm{len} \ge 1$ (including non-power-of-two $\mathrm{len} = T + 1$):
  ```math
  [P']_h \;=\; \bigoplus_{\substack{j \ge 0 \\ h_j = 0,\; (h \mid 2^j) < \mathrm{len}}} c_{h \mid 2^j} \qquad (0 \le h < \mathrm{len}).
  ```
  Every read index $h \mid 2^j$ satisfies $h \mid 2^j > h$, so evaluating $h = 0, 1, \dots, \mathrm{len}-1$ runs **in-place with zero multiplications and zero scratch memory**.

- **Pure-XOR Novel $\leftrightarrow$ Monomial Conversion & Characteristic-2 Newton Reciprocal:**
  Writing $P(x) = P_0(x) \oplus s_{q-1}(x) P_1(x)$ with $\deg P_0, \deg P_1 < H = 2^{q-1}$ and using the Lucas expansion $s_{q-1}(x) = x^H \oplus \bigoplus_{r < q-1,\; (r \& (q-1))=r} x^{2^r}$:
  - `novel_to_monomial`: bottom-up over $H = 2, 4, \dots, N/2$; for $i = 0 \dots H-1$, XOR `val = blk[H + i]` into `blk[i + 2^r]`. Because $i + 2^r < H + i$, `blk[H + i]` is untouched when read.
  - `monomial_to_novel`: exact reverse loop ($H = N/2$ down to $2$, $i = H-1$ down to $0$).
  Both conversions require **zero field multiplications** (at most $2^{\operatorname{popcount}(q-1)} \le 16$ XORs per element for $q \le 24$). Combined with characteristic-2 Newton series inversion ($M G \equiv 1 \pmod{x^k} \implies G_{\mathrm{new}} = G^2 M \bmod x^{2k}$, where $G(x)^2 = \sum g_i^2 x^{2i}$ has zero cross terms and costs only **1** LCH-FFT polynomial multiply per doubling), arbitrary monic polynomial remainders $A(x) \bmod M(x)$ and binary subproduct-tree multipoint evaluations run in **$O(k \log^2 k)$** over all three tiers.

---

## 2. Mode 1: Exact-MDS Horizon-Free Block Fountain

### 2.1 Theorem 1.1: Zero-Shuffle Quarter-Plane Lazy Escalation & Odd-$S$ Wire Framing

Given $K$ source packets $D_0, \dots, D_{K-1}$ of arbitrary length $S \ge 1$ bytes, define the quarter-plane length $L = \lceil S / 4 \rceil$. Partition each source packet $D_m$ into 4 contiguous byte planes $P^{(0)}_m, P^{(1)}_m, P^{(2)}_m, P^{(3)}_m$ of length $L$ bytes ($P^{(q)}_m[k] = D_m[qL + k]$ when $qL + k < S$, and $0$ for trailing tail lanes $qL + k \ge S$). At lane $k \in [0, L)$, the 4 bytes simultaneously represent:
- **Tier 1 ($\mathbb{F}_{2^8}$):** 4 independent $\mathbb{F}_{2^8}$ symbols $P^{(0)}_m[k], P^{(1)}_m[k], P^{(2)}_m[k], P^{(3)}_m[k]$;
- **Tier 2 ($\mathbb{F}_{2^{16}}$):** 2 independent $\mathbb{F}_{2^{16}}$ symbols $P^{(0)}_m[k] + u P^{(1)}_m[k]$ and $P^{(2)}_m[k] + u P^{(3)}_m[k]$;
- **Tier 3 ($\mathbb{F}_{2^{32}}$):** 1 $\mathbb{F}_{2^{32}}$ symbol $\big(P^{(0)}_m[k] + u P^{(1)}_m[k]\big) + v \big(P^{(2)}_m[k] + u P^{(3)}_m[k]\big)$.

#### Theorem 1.1 (Zero-Shuffle Lazy Tier Escalation)

Let $T = 2^t = \operatorname{next\_pow2}(K)$ with shortened inputs $D_m = 0$ for $K \le m < T$.
1. When $T \le 256$ ($t \le 8$), running 4 independent pure-$\mathbb{F}_{2^8}$ $\mathrm{IFFT}_0$ transforms on planes $q \in \{0,1,2,3\}$ produces the **exact bit-identical novel-basis coefficient array** as running 2 `PhiLCH16` $\mathrm{IFFT}_0$ transforms on $\big((P^{(0)}, P^{(1)}), (P^{(2)}, P^{(3)})\big)$ and as running 1 `PhiLCH32` $\mathrm{IFFT}_0$ transform on $(P^{(0)}, P^{(1)}, P^{(2)}, P^{(3)})$.
2. When $256 < T \le 65{,}536$ ($8 < t \le 16$), running 2 `PhiLCH16` $\mathrm{IFFT}_0$ transforms produces the **exact bit-identical novel-basis coefficient array** as running 1 `PhiLCH32` $\mathrm{IFFT}_0$ transform.

**Proof.**
At `shift = 0`, every stage $st \in \{0, \dots, t-1\}$ of $\mathrm{IFFT}_0$ uses twiddles $w \in \operatorname{span}_{\mathbb{F}_2}\{ s_{st}(v_k) : st < k < t \}$.
- For $t \le 8$, every $v_k \in \mathbb{F}_{2^8}$ and $s_{st}(\mathbb{F}_{2^8}) \subseteq \mathbb{F}_{2^8}$, so every twiddle $w \in \mathbb{F}_{2^8}$ has $w_1 = w_2 = w_3 = 0$. In $\mathbb{F}_{2^{16}}$ and $\mathbb{F}_{2^{32}}$, scalar multiplication by $w \in \mathbb{F}_{2^8}$ acts diagonally on every byte plane: $w \cdot (b_0 + b_1 u + b_2 v + b_3 uv) = (w b_0) + (w b_1) u + (w b_2) v + (w b_3) uv$.
- For $t \le 16$, every $v_k \in \mathbb{F}_{2^{16}}$ and $s_{st}(\mathbb{F}_{2^{16}}) \subseteq \mathbb{F}_{2^{16}}$, so every twiddle $w \in \mathbb{F}_{2^{16}}$ has $W_1 = 0$ and acts diagonally on the two $\mathbb{F}_{2^{16}}$ halves: $w \cdot (A_0 + A_1 v) = (w A_0) + (w A_1) v$.

Therefore, escalating an active encoder from Tier 1 $\to$ Tier 2 (at repair coordinate `coord >= 256`) or Tier 2 $\to$ Tier 3 (at `coord >= 65536`) requires **zero byte shuffling and zero $\mathrm{IFFT}_0$ recomputation**. ■

#### Odd-$S$ Wire Framing Invariant

When $S \not\equiv 0 \pmod{4}$, the $4L - S \in \{1, 2, 3\}$ zero-padded tail bytes remain identically $0$ in Tier 1 (pure $\mathbb{F}_{2^8}$ acts plane-independently, so Tier 1 wire repairs carry exact $S$ bytes). In Tier 2/3, however, evaluating at coordinates $\ge 256$ introduces twiddles with $w_1 \neq 0$ (or $W_1 \neq 0$ at $\ge 65536$), which mix low nonzero planes into high zero-padded tail lanes:
$$(a_0 + 0 \cdot u)(w_0 + w_1 u) = (a_0 w_0) + (a_0 w_1) u \neq a_0 w_0.$$
Truncating Tier 2/3 repairs to $S$ bytes would discard information-theoretically required high-plane symbols. Consequently:
- **Source packets** (`packet_id < K`): exact $S$ bytes on the wire.
- **Tier 1 repair packets** ($T \le 256$ and $\mathrm{coord} < 256$): exact $S$ bytes on the wire.
- **Tier 2 & Tier 3 repair packets** ($T > 256$ or $\mathrm{coord} \ge 256$): $4L = \operatorname{align\_up}(S, 4)$ bytes on the wire. Upon decoding, recovered source packets strip back to exact $S$ bytes.

---

### 2.2 Shortened Domains, Streaming `ctz` Tournament Tree, and `w ^ 1` Micro-Batch Emission

- **Shortened domain rule:** Source packets occupy indices $[0, K)$; shortened slots $[K, T)$ are fixed to $P(\omega_m) = 0$. Repair packet $r \ge 0$ (`packet_id = K + r`) evaluates $P$ at parent coordinate **`coord = T + r`** (never inside $[K, T)$, where $P$ is identically zero!). In the decoder, shortened slots $[K, T)$ are **known survivors of value $0$**, never erasures in $L_0$.
- **Online `ctz(idx + 1)` tournament tree:** As each source packet `idx` arrives, executing inverse butterfly stages $st = 0, \dots, \operatorname{ctz}(\mathrm{idx} + 1) - 1$ folds every completed dyadic suffix immediately in $O(1)$ amortized passes. At `finalize_source()`, only the incomplete right spine $[K, T)$ executes `zero_hi` pruned inverse butterflies ($y' = x,\; x' = x \oplus w y' = (w \oplus 1) x$).
- **`w ^ 1` Subtree-Skipping Aligned Micro-Batch Emission (`fft_subcoset`):**
  To evaluate $P(x)$ (degree $< T = 2^t$) on an aligned micro-coset $\gamma \oplus \omega_{\mathrm{sub}} \oplus V_b$ of size $B_{\mathrm{emit}} = 2^b \le T$ ($\mathrm{sub} = \text{offset aligned to } 2^b$), notice that at each top stage $st = t-1, \dots, b$, the bit $d = (\mathrm{sub} \gg st) \,\&\, 1$ selects **only one half** of the butterfly:
  ```math
  \begin{cases}
    \text{left half } (d = 0): & x' = x \oplus w \cdot y, \\
    \text{right half } (d = 1): & y' = x \oplus (w \oplus 1) \cdot y.
  \end{cases}
  ```
  Each top stage halves the working polynomial size from $2^{st+1}$ to $2^{st}$. Summing the geometric series yields exactly
  ```math
  \sum_{st=b}^{t-1} 2^{st} \;=\; T - B_{\mathrm{emit}} \;\text{ half-butterflies} \;+\; 1 \text{ size-}B_{\mathrm{emit}} \text{ FFT},
  ```
  reducing the emission of e.g. $B_{\mathrm{emit}} = 16$ repairs on $T = 16{,}384$ from $O(T \log T)$ to $O(T + B_{\mathrm{emit}} \log B_{\mathrm{emit}})$ without ever computing the $T - B_{\mathrm{emit}}$ unwanted outputs.

---

### 2.3 Theorem 1.2: Horizon-Free Swap-Ratio Decoding & Exact Dense-Block $C_b^{-2}$ Proof

Let $S_0 \subseteq [0, K)$ be the surviving systematic indices, $L_0 = [0, K) \setminus S_0$ ($\lvert L_0 \rvert = e_0$) the lost systematic indices, and $R_{\mathrm{set}} \subset [T, 2^{32})$ ($\lvert R_{\mathrm{set}} \rvert = e_0$) the received repair coordinates. Define the monic erasure locator, repair locator, and rational swap-ratio polynomial:

```math
L(x) = \prod_{\ell \in L_0} (x \oplus \omega_\ell), \qquad
R(x) = \prod_{r \in R_{\mathrm{set}}} (x \oplus \omega_r), \qquad
A_{B'}(x) = \frac{s_t(x) \, R(x)}{L(x)}.
```

Because every $\omega_\ell \in V_t$ is a simple root of $s_t(x)$, $A_{B'}(x)$ is a **monic polynomial of degree exactly $T$** whose simple roots are the $T$ known coordinates $B' = S_0 \cup [K, T) \cup R_{\mathrm{set}}$!

#### Theorem 1.2 (Horizon-Free Swap-Ratio Interpolation — Three Exact Forms)

For every erased index $\ell \in L_0$:

1. **Formal derivatives of $A_{B'}$ on $B'$:**
   - At any $m \in S_0$: $s_t(\omega_m) = 0$ and $s'_t(\omega_m) = 1$, so $A'_{B'}(\omega_m) = R(\omega_m) / L(\omega_m)$.
   - At any $r \in R_{\mathrm{set}}$: $R(\omega_r) = 0$, so $A'_{B'}(\omega_r) = s_t(\omega_r) R'(\omega_r) / L(\omega_r)$.
   - At any $\ell \in L_0$: $s_t(\omega_\ell) = L(\omega_\ell) = 0$ and $s'_t(\omega_\ell) = 1$, so by L'Hôpital's rule $A_{B'}(\omega_\ell) = R(\omega_\ell) / L'(\omega_\ell)$.

2. **Exact Lagrange identity (Eq. 2 — Direct Single-Pass Swap-Ratio):**
   Because $\deg(P) < T = \deg(A_{B'})$ and $P(\omega_m) = 0$ on shortened $[K, T)$, Lagrange interpolation of $P$ over the root set $B'$ gives:
   ```math
   P(\omega_\ell) \;=\; \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[
     \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\, (\omega_\ell \oplus \omega_m)}
     \;\oplus\;
     \bigoplus_{r \in R_{\mathrm{set}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}
   \right].
   ```
   Defining Block-0 pre-scaled values $z_m = P(\omega_m) L(\omega_m) / R(\omega_m)$ for $m \in S_0$ (and $z_m = 0$ for $m \notin S_0$), let $Z = \mathrm{IFFT}_0(z)$ be the unique degree-$< T$ polynomial with $Z(\omega_m) = z_m$. By Lagrange interpolation over $V_t$ (where $s'_t \equiv 1$):
   ```math
   Z(x) \;=\; s_t(x) \bigoplus_{m \in S_0} \frac{z_m}{x \oplus \omega_m}
   \quad\Longrightarrow\quad
   Z'(\omega_\ell) \;=\; s'_t(\omega_\ell) \bigoplus_{m \in S_0} \frac{z_m}{\omega_\ell \oplus \omega_m}
   \;=\; \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\, (\omega_\ell \oplus \omega_m)}!
   ```
   Hence the entire Block-0 survivor sum is computed in **one $\mathrm{IFFT}_0$ + one zero-multiply `deriv_novel`!**

3. **Eq. (1) Residual Swap-Ratio (No Payload Derivative):**
   Alternatively, zeroing $L_0$ in Block 0 to form $P_{\mathrm{known}}(x)$ ($\deg < T$) and subtracting residuals $\Delta_r = P(\omega_r) \oplus P_{\mathrm{known}}(\omega_r)$ yields a polynomial $E(x) = P(x) \oplus P_{\mathrm{known}}(x)$ vanishing on all $S_0 \cup [K, T)$. Applying Eq. (2) to $E$ cancels the Block-0 sum identically:
   ```math
   P(\omega_\ell) \;=\; \frac{R(\omega_\ell)}{L'(\omega_\ell)} \bigoplus_{r \in R_{\mathrm{set}}} \frac{\Delta_r\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}.
   ```

4. **Eq. (3) Remainder-Division Form (Distinct from Eqs. 1–2):**
   If one instead defines unweighted $y_0(m) = P(\omega_m) L(\omega_m)$ (omitting $1/R(\omega_m)$) and $E_0 = \mathrm{IFFT}_0(y_0)$, then $P(x) L(x) = E_0(x) \oplus s_t(x) Q(x)$ where $\deg Q < e_0$ satisfies $Q(\omega_r) = (P(\omega_r) L(\omega_r) \oplus E_0(\omega_r)) / s_t(\omega_r)$, giving $P(\omega_\ell) = (E'_0(\omega_\ell) \oplus Q(\omega_\ell)) / L'(\omega_\ell)$. *(Implementation note: Eqs. (1), (2), and (3) are mathematically equivalent but have distinct weights — never mix `1/R(m)` from Eq. 2 with $Q$ from Eq. 3.)* ■

---

#### Exact Proof of the Dense-Block $C_b^{-2}$ Absorption Factor

Consider a dense repair block $\mathrm{blk} \ge 1$ occupying coset $\gamma_b \oplus V_t$ where $\gamma_b = \omega_{\mathrm{blk} \cdot T}$. Because $s_t(x)$ is $\mathbb{F}_2$-linear and vanishes on $V_t$, it is **constant** across the entire block:

```math
C_b \;=\; s_t(\omega_{\mathrm{blk} \cdot T}) \;=\; s_t(\omega_r) \neq 0 \qquad \forall\, r \in [\mathrm{blk}\cdot T,\; (\mathrm{blk}+1)T).
```

Let $f_r$ be any array of weights placed on active slots $r \in R_{\mathrm{blk}}$ (and $0$ on inactive slots of block $\mathrm{blk}$), and let $F_b = \mathrm{IFFT}_{\mathrm{blk}}(f)$ be the degree-$< T$ polynomial in the **global unshifted novel basis** satisfying $F_b(\omega_r) = f_r$ on $\gamma_b \oplus V_t$. Because the vanishing polynomial of $\gamma_b \oplus V_t$ is $s_t(x \oplus \gamma_b) = s_t(x) \oplus C_b$ (with derivative $1$), Lagrange interpolation of $F_b$ over $\gamma_b \oplus V_t$ gives:

```math
F_b(x) \;=\; \big(s_t(x) \oplus C_b\big) \bigoplus_{r \in R_{\mathrm{blk}}} \frac{f_r}{x \oplus \omega_r}.
```

Evaluating at any Block-0 point $x = \omega_\ell \in V_t$ (where $s_t(\omega_\ell) = 0$) yields:

```math
F_b(\omega_\ell) \;=\; C_b \bigoplus_{r \in R_{\mathrm{blk}}} \frac{f_r}{\omega_\ell \oplus \omega_r}
\quad\Longleftrightarrow\quad
\bigoplus_{r \in R_{\mathrm{blk}}} \frac{f_r}{\omega_\ell \oplus \omega_r} \;=\; C_b^{-1}\, F_b(\omega_\ell).
```

Now compare this with the required repair term in Theorem 1.2:
- If we feed **already-normalized** weights $f_r = \frac{P(\omega_r) L(\omega_r)}{C_b \, R'(\omega_r)}$ into $\mathrm{IFFT}_{\mathrm{blk}}$, we multiply $F_b$ by **$C_b^{-1}$**.
- If we feed **raw** weights $w_r = \frac{P(\omega_r) L(\omega_r)}{R'(\omega_r)}$ into $\mathrm{IFFT}_{\mathrm{blk}}$, the $C_b^{-1}$ from $A'_{B'}(\omega_r)$ multiplies the $C_b^{-1}$ from coset Lagrange evaluation, yielding a total pre-scale factor of **$C_b^{-2} = s_t(\omega_{\mathrm{blk} \cdot T})^{-2}$**:

```math
\tilde{w}_r \;=\; \frac{P(\omega_r)\, L(\omega_r)}{C_b^2 \, R'(\omega_r)}
\quad\Longrightarrow\quad
Y_{\mathrm{blk}} = \mathrm{IFFT}_{\mathrm{blk}}(\tilde{w})
\quad\Longrightarrow\quad
Y_{\mathrm{blk}}(\omega_\ell) \;=\; \bigoplus_{r \in R_{\mathrm{blk}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}.
```

Because $Z'$ and every $Y_{\mathrm{blk}}$ share the exact same global novel basis $\bar{X}_k(x)$ ($\deg < T$), we simply XOR-accumulate $g = Z' \oplus \bigoplus_{\mathrm{blk}} Y_{\mathrm{blk}}$ and execute **one single `w ^ 1` output-pruned $\mathrm{FFT}_0(g)$ onto $L_0$**!

> **Golden Regression Vector ($C_b \neq 1$, catches the $C_b^{-1}$ vs $C_b^{-2}$ bug immediately):**
> Set $T = 2$ ($t = 1$), $D_0 = \texttt{0x01}$, $D_1 = \texttt{0x00}$ over $\mathbb{F}_{2^8}$, so $P(x) = \texttt{0x01} \oplus x$.
> Erase $D_0$ ($L_0 = \{0\}$, $L(x) = x$, $L'(0) = \texttt{0x01}$) and receive repair $r = 4$ in block $\mathrm{blk} = 2$ (coset $\{\omega_4 = \texttt{0x5C},\; \omega_5 = \texttt{0x5D}\}$):
> - $C_b = s_1(\texttt{0x5C}) = \texttt{0x5C}^2 \oplus \texttt{0x5C} = \texttt{0x5C} \cdot \texttt{0x5D} = \texttt{0xBC} \in \mathbb{F}_4 \setminus \{0, 1\}$, hence $C_b^{-1} = \texttt{0xBD}$ and $C_b^{-2} = \texttt{0xBC}$ (since $C_b^3 = 1$).
> - $R_4 = P(\texttt{0x5C}) = \texttt{0x01} \oplus \texttt{0x5C} = \texttt{0x5D}$, $L(\omega_4) = \texttt{0x5C}$, $R(\omega_0) = \texttt{0x5C}$, $R'(\omega_4) = \texttt{0x01}$, $Z'(0) = 0$.
> - Raw weight $w_4 = R_4 L(\omega_4) / R'(\omega_4) = \texttt{0x5D} \cdot \texttt{0x5C} = \texttt{0xBC}$. Running stage-0 $\mathrm{IFFT}_{\mathrm{blk}=2}([w_4, 0])$ with stage-0 twiddle $s_0(\texttt{0x5C}) = \texttt{0x5C}$ produces $c_1 = w_4 = \texttt{0xBC}$ and $c_0 = w_4 \oplus \texttt{0x5C} \cdot w_4 = \texttt{0x5D} \cdot \texttt{0xBC} = \texttt{0x0C}$, i.e., $F_2(x) = \texttt{0x0C} \oplus \texttt{0xBC}\, x$ with $F_2(0) = \texttt{0x0C}$.
> - Applying $C_b^{-2}$ recovers $\frac{R(\omega_0)}{L'(0)} \cdot C_b^{-2} \cdot F_2(0) = \texttt{0x5C} \cdot \texttt{0xBC} \cdot \texttt{0x0C} = \texttt{0x01}$ (**EXACT**; equivalently, pre-scaling $\tilde{w}_4 = w_4 C_b^{-2} = \texttt{0xBD}$ gives $Y_2(0) = \texttt{0x5D} \cdot \texttt{0xBD} = \texttt{0x51}$ and $\texttt{0x5C} \cdot \texttt{0x51} = \texttt{0x01}$), whereas scaling by $C_b^{-1} = \texttt{0xBD}$ yields $\texttt{0x5C} \cdot \texttt{0xBD} \cdot \texttt{0x0C} = \texttt{0xBC}$ (**WRONG!**). *(Block $\mathrm{blk} = 1$ has $C_1 = s_1(v_1) = 1$, which completely hides this exponent bug!)*

---

### 2.4 Boundary Case $e_0 = K = T$ (`T + 1` Coefficients)

When $K = T = 2^t$ and **100% of systematic packets are lost** ($e_0 = T$):
- $L(x) = \prod_{i=0}^{T-1}(x \oplus \omega_i) = s_t(x) = \bar{X}_T(x)$ has degree $T$ ($T + 1$ coefficients: $L[T] = 1$, $L[0 \dots T-1] = 0$), $L'(\omega_\ell) = 1$ identically, and $L(\omega_r) = s_t(\omega_r)$ in $O(1)$.
- $R(x) = \prod_{r \in R_{\mathrm{set}}} (x \oplus \omega_r)$ is monic of degree $T$ ($T + 1$ coefficients, $R[T] = 1$).
  - **Coset folding:** On any coset $\gamma \oplus V_t$, $s_t(\gamma \oplus \omega_i) = s_t(\gamma)$ is constant, so folding $R[0] \mathrel{\oplus}= R[T] \cdot s_t(\gamma)$ reduces evaluation on $\gamma \oplus V_t$ to a standard size-$T$ LCH-FFT!
  - **Formal derivative:** `deriv_novel_scalar(R, T + 1)` automatically folds $R'[0] \mathrel{\oplus}= R[T]$ and sets $R'[T] = 0$ (since $s'_t(x) = 1$).
  - **Monic multiplication:** Multiplying two monic trees of degrees $d_a + d_b = T$ runs in a size-$T$ LCH-FFT (never $2T$!) because $s_t(V_t) = \{0\}$ vanishes on the grid, recovering $R[0 \dots T-1]$ exactly and setting $R[T] = 1$.

---

### 2.5 End-Around-Carry FWHT mod $255$ and mod $65535$

In Tier 1 ($\mathbb{F}_{2^8}$, $M = 255 = 2^8 - 1$) and Tier 2 ($\mathbb{F}_{2^{16}}$, $M = 65535 = 2^{16} - 1$), multiplicative discrete logs map locator products into additive XOR-convolutions over $\mathbb{Z}/M\mathbb{Z}$. For any root subset $E \subseteq [0, N)$ ($N = 2^k \le 2^b$) and **arbitrary** field shift $\gamma \in \mathbb{F}_{2^b}$, define indicator $f[e] = \mathbf{1}_{e \in E}$ and kernel:

```math
g_\gamma[d] \;=\; \begin{cases} \log(\gamma \oplus \omega_d) & \text{if } \gamma \oplus \omega_d \neq 0, \\ 0 & \text{if } \gamma \oplus \omega_d = 0. \end{cases}
```

Then for every $m \in [0, N)$, the XOR-convolution $h_\gamma[m] = \sum_{e \in E} g_\gamma[m \oplus e] \pmod{M}$ skips the unique $e$ where $\gamma \oplus \omega_m = \omega_e$ (since $g_\gamma[m \oplus e] = 0$), yielding simultaneously:

```math
\exp\!\big(h_\gamma[m]\big) \;=\; \begin{cases} L(\gamma \oplus \omega_m) & \text{if } \gamma \oplus \omega_m \notin \{\omega_e : e \in E\}, \\ L'(\gamma \oplus \omega_m) & \text{if } \gamma \oplus \omega_m \in \{\omega_e : e \in E\}. \end{cases}
```

- **Exact modular inverse of $N = 2^k$:** Since $M = 2^b - 1$ is odd and $2^b \equiv 1 \pmod{M}$, $N^{-1} \equiv 2^{(b - (k \bmod b)) \bmod b} \pmod{M}$. (Never use right-shift `>> k` over $\mathbb{Z}/M\mathbb{Z}$!)
- **End-around-carry canonicalization (overflow elimination):** At $M = 65535, N = 65536$, an unreduced FWHT sum reaches $65534 \times 65536 = 4{,}294{,}836{,}224 > \mathrm{INT32\_MAX}$. Cheetah-Rateless enforces strict canonical range $[0, M - 1]$ at **every** butterfly stage using branchless end-around-carry `uint32_t` SIMD (mod $M = 2^b - 1$, $b \in \{8, 16\}$, mask $= M$):
  ```math
  \mathrm{add}_M(a, b) = \big((a+b) + ((a+b+1) \gg b)\big) \,\&\, M, \qquad
  \mathrm{sub}_M(a, b) = \big((a-b) - ((a-b) \gg 31)\big) \,\&\, M.
  ```
  For pointwise modular products of canonical inputs $a, b \in [0, M-1]$: $65534^2 = 4{,}294{,}705{,}156 < 2^{32}$ fits exactly in unsigned 32 bits (`_mm256_mullo_epi32`), and since $(p \,\&\, M) \le M$ and $(p \gg b) \le (M - 1)^2 \gg b = M - 3$, the first fold $t = (p \,\&\, M) + (p \gg b) \le 2M - 3 < 2M$ reduces to exact $[0, M-1]$ in **one** carry fold $(t + ((t+1) \gg b)) \,\&\, M$.

---

### 2.6 Three-Regime Adaptive Decoder & Regime C Frequency-Cached Payload Merge

1. **Regime A ($1 \le e_0 \le \tau_{\mathrm{direct}}$):** Direct locator evaluation + Montgomery batch inversion + 1 L2-tiled SIMD Cauchy matrix-matrix multiply (`matmul_gf{8,16,32}`).
2. **Regime B (Dense Coset Swap-Ratio, $O(K \log K)$):** Partition repairs into dense blocks ($\lvert R_{\mathrm{blk}} \rvert \ge \tau_{\mathrm{dense}}$) and ultra-sparse leftovers $R_{\mathrm{sparse}}$ ($\lvert R_{\mathrm{sparse}} \rvert = k_s$). Compute Block-0 $Z' = \mathrm{deriv\_novel}(\mathrm{IFFT}_0(z))$ and dense block $\mathrm{IFFT}_{\mathrm{blk}}(\tilde{w})$ with $C_b^{-2}$ absorption, accumulate $g$, and run one `w ^ 1` output-pruned $\mathrm{FFT}_0(g)$ onto $L_0$.
3. **Regime C ($k_s > 0$, $>99.9\%$ Scattered Loss out to Full $2^{32}$ Horizon `0xFFFFFFFF`):**
   Each sparse repair carries full weight $w_r = P(\omega_r) L(\omega_r) / (s_t(\omega_r) R'(\omega_r))$ (using the **full** $R'(\omega_r)$ across both dense and sparse repairs so Hybrid B + C sums cleanly!). Build a binary subproduct tree for $A_{\mathrm{sp}}(x) = \prod_{r \in R_{\mathrm{sparse}}} (x \oplus \omega_r)$ and cache the scalar LCH-FFT frequencies $\mathrm{FFT}(A_L, S)$ and $\mathrm{FFT}(A_R, S)$ **once** per decode (`build_sparse_payload_tree`). Across each parallel byte slab, merge:
   ```math
   \bigoplus_{r \in R_{\mathrm{sparse}}} \frac{w_r}{x \oplus \omega_r} \;=\; \frac{N_{\mathrm{sp}}(x)}{A_{\mathrm{sp}}(x)},
   \qquad N_{\mathrm{node}} = N_L A_R \oplus N_R A_L \quad (\deg N_{\mathrm{node}} < k_L + k_R \le S),
   ```
   in $O(k_s \log^2 k_s)$ payload FFTs (using size $S = \operatorname{next\_pow2}(k_L + k_R)$ cleanly at every level since $\deg N_{\mathrm{node}} < S$ strictly!), evaluate $N_{\mathrm{sp}}(\omega_\ell)$ via one size-$T$ $\mathrm{FFT}_0$, divide by $A_{\mathrm{sp}}(\omega_\ell)$, XOR into $G[\ell]$, and post-scale $P(\omega_\ell) = (R(\omega_\ell) / L'(\omega_\ell)) \cdot G[\ell]$.

---

## 3. Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC

### 3.1 Causal Cauchy Parity Model & Coordinate Separation

Mode 2 protects an infinite packet stream $D_0, D_1, \dots$ over a causal sliding window $[W_{\mathrm{start}}, W_{\mathrm{end}})$ of width $W_{\mathrm{end}} - W_{\mathrm{start}} \le W \le 16{,}384$ with **zero block-buffering delay**. Each source packet `seq` maps to the low 15-bit subspace $V_{15}$:

```math
y(\mathrm{seq}) \;=\; \omega_{\mathrm{seq} \,\&\, 32767} \;\in\; V_{15} \subset \mathbb{F}_{2^{16}}.
```

Because $W \le 16{,}384 < 32{,}768$, all active window source coordinates are guaranteed pairwise distinct. Every emitted repair packet at coordinate $x_r$ covering $[L_r, U_r)$ satisfies the **exact Cauchy parity identity**:

```math
P_r \;=\; \bigoplus_{j = L_r}^{U_r - 1} \frac{D_j}{x_r \oplus y(j)}.
```

---

### 3.2 Theorem 2.1: Origin-Translated Subspace-Cauchy Identity & the $g < p$ Denominator Trap

#### Theorem 2.1 (Origin-Translated Subspace-Cauchy Chunk Transform)

Let $C = [\mathrm{base}, \mathrm{base} + G)$ be a dyadically aligned source chunk of size $G = 2^g$ satisfying:
1. **Dyadic alignment:** $(\mathrm{base} \,\&\, (G - 1)) = 0$ (and $C$ does not cross a $32{,}768$ rollover boundary), so $y(\mathrm{base} + t) = \omega_{\mathrm{base} \bmod 32768} \oplus \omega_t$ for all $0 \le t < G$.
2. **Unshifted chunk interpolation:** Let $\tilde{D} = \mathrm{IFFT}_{V_g}(D_{\mathrm{base}}, \dots, D_{\mathrm{base}+G-1})$ at `shift = 0` (when $G \le 256$, this runs **100% in pure $\mathbb{F}_{2^8}$** at $0.50$ muls/byte/stage across all byte planes!).

Then for **every** parity coordinate $x_r \notin \omega_{\mathrm{base} \bmod 32768} \oplus V_g$, setting $Z = x_r \oplus \omega_{\mathrm{base} \bmod 32768}$:

```math
\bigoplus_{t=0}^{G-1} \frac{D_{\mathrm{base}+t}}{x_r \oplus y(\mathrm{base}+t)}
\;=\;
\bigoplus_{t=0}^{G-1} \frac{D_{\mathrm{base}+t}}{Z \oplus \omega_t}
\;=\;
\frac{\tilde{D}(Z)}{s_g(Z)}.
```

*(There is **no** formal derivative, **no** coefficient reversal, and **no** extra scaling constant.)*

**Proof.**
Because $\tilde{D}(x)$ is the unique polynomial of degree $< G = 2^g$ with $\tilde{D}(\omega_t) = D_{\mathrm{base}+t}$ on $V_g$, and the vanishing polynomial of $V_g$ is $s_g(x)$ with constant formal derivative $s'_g(x) = 1$, Lagrange interpolation over $V_g$ gives identically:
```math
\tilde{D}(Z) \;=\; s_g(Z) \bigoplus_{t=0}^{G-1} \frac{\tilde{D}(\omega_t)}{s'_g(\omega_t)\,(Z \oplus \omega_t)}
\;=\; s_g(Z) \bigoplus_{t=0}^{G-1} \frac{D_{\mathrm{base}+t}}{Z \oplus \omega_t}.
```
Because $x_r \notin \omega_{\mathrm{base} \bmod 32768} \oplus V_g$, we have $Z \notin V_g$, hence $s_g(Z) \neq 0$. Dividing by $s_g(Z)$ completes the proof. ■

#### Parity Micro-Coset Batching & the Critical $g \ge p$ vs $g < p$ Distinction

Parities are emitted in aligned micro-cosets $C^{\mathrm{par}}_m = \gamma_m \oplus V_p$ of size $B_p = 2^p = 16$ ($p = 4$), so $x_r = \gamma_m \oplus \omega_q$ ($0 \le q < 16$) and $Z_q = h \oplus \omega_q$ with $h = \gamma_m \oplus \omega_{\mathrm{base} \bmod 32768}$:

```math
s_g(Z_q) \;=\; s_g(h) \oplus s_g(\omega_q).
```

- **When $g \ge p$ ($G \ge 16$):** Every $\omega_q \in V_4 \subseteq V_g$, so $s_g(\omega_q) \equiv 0$ and $s_g(Z_q) = s_g(h)$ is **strictly constant across all 16 parities!** Accumulating an entire $G$-packet chunk into all 16 parities costs only one `fft_subcoset` ($G - 16$ half-butterflies + size-16 FFT at shift $h$) and one scalar multiply by $s_g(h)^{-1}$.
- **When $g < p$ ($G \in \{1, 2, 4, 8\}$):** $s_g(\omega_q)$ takes $2^{p - g}$ distinct nonzero values across $q \in [0, 16)$ (one per $V_g$-subcoset of $V_p$). Therefore Mode 2 commits aligned source chunks **strictly at $G \ge 16$** (keeping the $< 16$ unaligned left-edge and right live-tail packets in direct SIMD Cauchy accumulators — avoiding the $g < p$ denominator split completely while guaranteeing 0-delay emission!).
- **Bentley–Saxe sibling merge invariant:** When merging two aligned sibling chunks $[\mathrm{a}, \mathrm{a}+G)$ and $[\mathrm{a}+G, \mathrm{a}+2G)$ (only allowed when $(\mathrm{a} \,\&\, (2G - 1)) = 0$!), note that standalone $\mathrm{IFFT}_{V_g}(D_R)$ uses `shift = 0`, whereas the right half of $\mathrm{IFFT}_{V_{g+1}}([D_L, D_R])$ requires `shift = v_g` (nonzero twiddles $s_{st}(v_g)$). Mode 2 therefore runs fresh pure-$\mathbb{F}_{2^8}$ $\mathrm{IFFT}_{V_{g+1}}$ on the raw sibling payloads (at most 3 $\mathbb{F}_{2^8}$ passes for $G \le 256$).

---

### 3.3 Collision-Free Keyed Parity Cosets & `exp1` Empirical Analysis (13.8M Trials)

Placing source coordinates in $V_{15}$ (bit $15 = 0$) and parity micro-cosets in the disjoint high half guarantees $x_r \neq y(\mathrm{seq})$ and $s_g(h) \neq 0$ unconditionally:
- **Default `GF16` mode (2 half-planes, 2× less memory):** $2{,}048$ disjoint $V_4$-cosets in $v_{15} \oplus V_{15}$ via a **keyed bijection**:
  ```math
  \gamma_m \;=\; v_{15} \;\oplus\; \omega_{\big((k_{\mathrm{odd}} \cdot m + k_{\mathrm{off}}) \,\&\, 2047\big) \ll 4}, \qquad k_{\mathrm{odd}} \equiv 1 \pmod{2}.
  ```
- **Opt-in `GF32` mode (4 quarter-planes):** $524{,}288$ disjoint $V_4$-cosets in $v_{23} \oplus V_{23}$ via an analogous odd-stride bijection (zero collisions across $8{,}388{,}608$ consecutive parities, while source chunk $\mathrm{IFFT}$s stay 100% in unshifted $\mathbb{F}_{2^8}$).

**Why keyed bijection is mathematically mandatory (13.8M-trial Monte Carlo `exp1`):**
A naive random hash into $2{,}048$ cosets hits a birthday collision around $\sqrt{2048} \approx 45$ batches, producing duplicate parity rows and rank deficits (`0.389%` stall at $E = 128, B_p = 16$; `3.27%` at $B_p = 1$). Replacing random hashing with the keyed bijection drops `GF16` aggregate $+0$-packet staircase stalls across **2,700,000** multi-burst trials ($W \in \{256, 1024, 4096\}$, loss $\in \{5\%, 15\%, 30\%\}$, $E \in \{16, 64, 128\}$) to **$2.11 \times 10^{-5}$ ($0.0021\%$)** and active-window **$+1$ covering-repair stalls to $0 / 2{,}700{,}000$**:

| Micro-Coset $B_p$ | `GF16` Keyed `+0` | `GF16` Keyed `+1cov` | `GF32` Keyed `+0` | `GF32` Keyed `+1cov` | `GF16` Random-Hash `+0` ($E=128$) |
|---:|---:|---:|---:|---:|---:|
| $1$ | $1.89 \times 10^{-5}$ (51) | $0.00$ (0) | $0.00$ (0) | $0.00$ (0) | $3.27 \times 10^{-2}$ (3.27%) |
| $4$ | $2.70 \times 10^{-5}$ (73) | $0.00$ (0) | $3.70 \times 10^{-7}$ (1) | $0.00$ (0) | $1.20 \times 10^{-2}$ (1.20%) |
| $8$ | $2.37 \times 10^{-5}$ (64) | $0.00$ (0) | $3.70 \times 10^{-7}$ (1) | $0.00$ (0) | $7.07 \times 10^{-3}$ (0.71%) |
| **$16$ (default)** | **$2.11 \times 10^{-5}$ (57)** | **$0.00$ (0)** | **$0.00$ (0)** | **$0.00$ (0)** | $3.89 \times 10^{-3}$ (0.39%) |

> **Algebraic discovery (`V_2 = F_4` field-independent syzygy):** The 2 rare $+0$ stalls observed in `GF32` at $B_p \in \{4, 8\}$ were audited and proved to arise from an exact $8 \times 8$ masked-staircase $V_2$-coset syzygy of rank $7/8$ that persists over **every** extension field $\mathbb{F}_{2^{16}}, \mathbb{F}_{2^{32}}, \dots$ and is cleared immediately by $+1$ covering repair ($0 / 2.7\text{M}$).

---

### 3.4 Three-Stage Causal Decoder & Stage-3 Staircase Singularity

The streaming decoder eliminates known source packets via:
- **Stage 1:** Intact aligned chunk batch cancellation via Theorem 2.1 (`IFFT` + `fft_subcoset` + $1/s_g(h)$).
- **Stage 2:** Damaged aligned chunk batch survivor cancellation (zero erasures $\to$ Theorem 2.1 when survivor count $s > G/3$, else direct SIMD Cauchy).
- **Stage 3 (Unresolved Erasure Solver):**
  - **3a (Degree-1 Peeling):** Any equation with 1 remaining unknown solves immediately in $O(S)$ and cascades.
  - **3b (Closed Dense Unmasked Cauchy Block):** Whenever $E$ unresolved unknowns $\{e_0, \dots, e_{E-1}\}$ are covered by $E$ equations **all spanning the full interval** ($\max_a L_{r_a} \le e_0$ and $\min_a U_{r_a} \ge e_{E-1}$, zero structural holes), setting $A(z) = \prod_{a=0}^{E-1} (z \oplus x_a)$ and $B(z) = \prod_{b=0}^{E-1} (z \oplus y_b)$ yields the **exact closed-form Cauchy inverse** (no $S_0$ factor!):
    ```math
    (C^{-1})_{b, a} \;=\; \frac{A(y_b)\, B(x_a)}{B'(y_b)\, A'(x_a)\, (x_a \oplus y_b)}
    \;=\; \frac{\mathrm{row\_scale}[b] \cdot \mathrm{col\_scale}[a]}{x_a \oplus y_b},
    ```
    computed in $O(E^2)$ for $E \le 64$ or $O(E \log^2 E)$ via binary subproduct trees (`compute_cauchy_burst_weights`) for $E > 64$, followed by one tiled SIMD `matmul`.
  - **3c (Masked Staircase Incremental Pivoted Elimination):** When causal windows differ and create structural zeros outside $[L_r, U_r]$, a masked Cauchy submatrix is **not** guaranteed full-rank even when all coordinates are distinct and Hall's marriage condition holds! Stage 3c therefore preserves structural zeros explicitly, maintains an incremental Gauss–Jordan pivot table over unresolved unknowns, emits any determined Hall-prefix unknowns **immediately mid-burst**, and holds rank-deficient rows cleanly until a subsequent repair restores rank.

> **Golden Regression Counterexample (Exact Rank-2 Causal Staircase):**
> Take 3 source indices $(0, 1, 2) \mapsto y = (\texttt{0x00},\; \texttt{0x01},\; \texttt{0xBC})$ and 3 repair indices $(128, 132, 160) \mapsto x = (\texttt{0x84},\; \texttt{0xD8},\; \texttt{0xDE})$ with causal supports $\{0,1\}$, $\{0,1,2\}$, and $\{1,2\}$ (pairwise distinct coordinates, perfect matching, valid causal window width $W = 3$). Over $\mathbb{F}_{2^8}$ (and identically embedded in $\mathbb{F}_{2^{16}}$ and $\mathbb{F}_{2^{32}}$), the masked Cauchy matrix is:
> ```math
> M \;=\; \begin{pmatrix}
>   \texttt{0x96} & \texttt{0x73} & \texttt{0x00} \\
>   \texttt{0x94} & \texttt{0x8B} & \texttt{0x49} \\
>   \texttt{0x00} & \texttt{0x6B} & \texttt{0xAF}
> \end{pmatrix}, \qquad \det(M) \;=\; \texttt{0x00} \quad (\mathrm{rank} = 2 < 3).
> ```
> Arriving repair index `185` ($\omega_{185} = \texttt{0x7D}$) on support $\{1, 2\}$ replaces row 2 with $(\texttt{0x00},\; (\texttt{0x7D}\oplus\texttt{0x01})^{-1},\; (\texttt{0x7D}\oplus\texttt{0xBC})^{-1}) = (\texttt{0x00},\; \texttt{0xA1},\; \texttt{0x28})$, yielding $\det = \texttt{0xE3} \neq 0$ (exact rank 3) and immediately recovering all three source packets.

---

## 4. Empirical Dispatch Thresholds

Runtime architecture and microarchitecture dispatch thresholds are empirically calibrated on the 64-core **AMD Ryzen Threadripper 9980X** (Zen 5, 8 CCDs × 8 physical cores, 32 MiB L3/CCD, 1 MiB 16-way L2/core, 48 KiB 12-way L1d/core, VEX-only `AVX2+GFNI` and pure-`AVX2` `vpshufb`) via the isolated experiment suite in `bench/experiments/` (full data in `bench/experiments/RESULTS.md`, compiled `constexpr` dispatch rules in `src/internal/core/thresholds.hpp` and `alias_free_row_stride` in `include/cheetah_rateless/types.hpp`). Every experiment passed 100% bit-exact algebraic / `memcmp == 0` validation before timing.

### 4.1 Summary of All Six Architectural Verdicts & Zen 5 Stride-Aliasing Discovery

| Decision / Crossover | Experiment | Measured Verdict & Compiled Rule (`src/internal/core/thresholds.hpp`) |
| :--- | :--- | :--- |
| **Mode 2 Parity Anchors & Keyed Bijection** | `exp1_staggered_rank_mc` | **Keep 2-plane `GF(2^16)` (`v_15 ^ V_15`, $B_p = 16$) WITH mandatory keyed bijection** (`+0` stall $2.11\times 10^{-5}$, worst cell $9.0\times 10^{-5}$, `+1cov` stall **$0 / 2.7\text{M}$**; naive random hash fails at $0.389\%$ for $E=128$). `GF(2^32)` opt-in ($0 / 2.7\text{M}$ at `+0`). |
| **Mode 1 Non-Pow2 $K$:** Dyadic Newton vs Pruned-$T$ | `exp2_dyadic_vs_padded_k` | **Joint $(\operatorname{popcount}(K), K/T)$ rule (`use_dyadic_newton_block0`):** Dyadic Newton wins strictly when $\operatorname{popcount}(K) \le 2$ ($1.05\times\text{–}1.56\times$ faster $\mathrm{IFFT}_0$, $1.9\times\text{–}2.5\times$ faster `Emit256`) or $\operatorname{popcount}(K) = 3 \land K/T \le 0.62$ at $S \ge 16\,\mathrm{KB}$. Single-domain input-pruned $T$ wins by **$1.22\times\text{–}5.76\times$** whenever $\operatorname{popcount}(K) \ge 4$ or $\operatorname{popcount}(K)=3 \land K/T \ge 0.68$. |
| **Conjugate-Orbit `FAFFT` vs `PhiLCH16`/`PhiLCH32`** | `exp3_fafft_orbit_vs_philch` | **Disable `FAFFT` in ALL tiers & ISAs.** `PhiLCH16`/`PhiLCH32` beats `FAFFT` by **$1.54\times\text{–}2.57\times$** in Tier 2 (`4096`: $6.14$ vs $2.39\,\mathrm{GB/s}$ GFNI, $4.39$ vs $2.10\,\mathrm{GB/s}$ AVX2) and **$3.4\times\text{–}4.7\times$** in Tier 3 (`65536`: $1.19$ vs $0.25\,\mathrm{GB/s}$ GFNI) because per-coset orbit folding (`n2m + c^k + m2n + split`) consumes **45%–80%** of total wall time. |
| **Mode 1 Decode Regime Crossovers** | `exp4_mode1_regime_crossovers` | **3-regime law (`mode1_tau_direct`, `mode1_tau_residual`):** Direct Cauchy for $e_0 \le \tau_{\mathrm{direct}}$ ($8/16/32$ at $K=1\text{K}/4\text{K}/16\text{K}$ GFNI); **Forward Residual Subtraction (Eq. 1)** beats Regime B by **$1.35\times\text{–}2.14\times$** up to **$\tau_{\mathrm{residual}} = 4\sqrt{K}$** ($128/256/512$, clamped $[32, 1024]$; $96$ at $1\text{K}$ on AVX2); Swap-Ratio Regime B above $\tau_{\mathrm{residual}}$. |
| **Mode 2 Schedule:** Flat $G=256$ vs Bentley–Saxe | `exp5_mode2_flat_vs_dyadic_jitter` | **Default to `Flat256Ring` for $W \ge 512$ (`choose_mode2_chunk_policy`).** Beats Bentley–Saxe `[16..1024]` on BOTH throughput (**$+24\%$ to $+76\%$**) and tail latency (**$11\times\text{–}58\times$** lower `add` p99, **$1.7\times\text{–}2.5\times$** lower `add` p99.9, **$4.7\times\text{–}5.9\times$** lower `tick` p99) because each packet undergoes exactly **one** pure-$\mathbb{F}_{2^8}$ $\mathrm{IFFT}_{V_8}$ ever. |
| **8-CCD / 64-Core Parallel Partitioning Cliff** | `exp6_threadripper_ccd_scaling` | **2-axis CCD law (`choose_parallel_plan`, `ccd_thread_cap`):** Zero-barrier **256B/512B Column-Slab** (up to **$26.1\,\mathrm{GB/s}$** at 32T, **$23.8\,\mathrm{GB/s}$** at 64T — $3.3\times$ faster than Coset-Block at $S=64\,\mathrm{KB}$) when $2\lceil L_q/256\rceil \ge \text{threads}$; **Quarter-Plane × Coset-Block** (up to **$26.0\,\mathrm{GB/s}$** on 1 CCD — $5.1\times\text{–}6.6\times$ faster than Slab at $S=1408\,\mathrm{B}$), capped at $\le 32\text{T}$ (4 CCDs) to prevent 8-CCD barrier convoying. |
| **Zen 5 1 KB Row-Stride Set-Conflict Cliff** | `exp2` & `exp3` microarch discovery | **Mandatory `+64 B` stride padding whenever `(stride & 1023) == 0` (`alias_free_row_stride`).** Eliminates L1d/L2 set-associativity thrashing at power-of-two plane strides ($1, 2, 4, 16, 32\,\mathrm{KB}$), delivering a **$2.5\times\text{–}12\times$ speedup** at $S = 65{,}536\,\mathrm{B}$ ($0.11 \to 1.29\,\mathrm{GB/s}$ single-core at $N = 65{,}536$). |

### 4.2 Mode 1 Decode Crossover Curve (`exp4`: $\tau_{\mathrm{direct}}$ and $\tau_{\mathrm{residual}} \approx 4\sqrt{K}$)

| ISA | $K$ | $S = 1408\,\mathrm{B}$: $\tau_{\mathrm{direct}}$ / $\tau_{\mathrm{residual}}$ | $S = 65536\,\mathrm{B}$: $\tau_{\mathrm{direct}}$ / $\tau_{\mathrm{residual}}$ | Mid-$e_0$ FwdResid vs Regime B Speedup |
| :--- | ---: | :---: | :---: | :---: |
| `AVX2+GFNI` | $1{,}024$ | $\le 8$ / $\le 128$ | $\le 8$ / $\le 128$ | $1.95\times$ ($e_0 = 32$) |
| `AVX2+GFNI` | $4{,}096$ | $\le 16$ / $\le 256$ | $\le 32$ / $\le 256$ | $2.14\times$ ($e_0 = 32$) |
| `AVX2+GFNI` | $16{,}384$ | $\le 32$ / $\le 512$ | $\le 32$ / $\le 512$ | $1.78\times$ ($e_0 = 64$) |
| `AVX2 (vpshufb)` | $1{,}024$ | $\le 8$ / $\le 96$ | $\le 8$ / $\le 96$ | $1.82\times$ ($e_0 = 32$) |
| `AVX2 (vpshufb)` | $4{,}096$ | $\le 8$ / $\le 256$ | $\le 16$ / $\le 256$ | $1.72\times$ ($e_0 = 96$) |
| `AVX2 (vpshufb)` | $16{,}384$ | $\le 16$ / $\le 512$ | $\le 32$ / $\le 512$ | $1.80\times$ ($e_0 = 64$) |

### 4.3 Threadripper 9980X CCD Footprint & Partitioning Law (`exp6`)

Because each Zen 5 CCD couples 8 physical cores to one 32 MiB shared L3 slice, spanning a second CCD before the working set exceeds single-CCD L3 bandwidth causes inter-CCD Infinity Fabric snoop traffic to **regress** throughput ($5.77\,\mathrm{MB}$ peaks at 1 CCD = $8\text{T}$ at **$25.99\,\mathrm{GB/s}$** and drops to $17.37\,\mathrm{GB/s}$ at $32\text{T}$). The compiled `choose_parallel_plan` / `ccd_thread_cap` thresholds enforce:

| Payload Footprint $K \cdot S$ | Max CCDs / Physical Cores | Optimal Partitioning Strategy | Measured Peak (`AVX2+GFNI`) |
| :--- | :---: | :--- | ---: |
| $< 256\,\mathrm{KiB}$ | Serial ($1\text{T}$) | Inline single-core (zero wake overhead) | — |
| $256\,\mathrm{KiB} \dots < 16\,\mathrm{MiB}$ | **1 CCD ($\le 8\text{T}$)** | Quarter-Plane × Coset-Block (MTU) / 256B Slab (large $S$) | **$25.99\,\mathrm{GB/s}$** ($8\text{T}$, $5.77\,\mathrm{MB}$) |
| $16\,\mathrm{MiB} \dots < 48\,\mathrm{MiB}$ | **2–4 CCDs ($\le 32\text{T}$)** | Quarter-Plane × Coset-Block (capped $\le 32\text{T}$) / 256B Slab | **$21.89\,\mathrm{GB/s}$** ($32\text{T}$, $23.1\,\mathrm{MB}$) |
| $\ge 48\,\mathrm{MiB}$ ($S \ge 16\,\mathrm{KB}$) | **4–8 CCDs ($32\text{–}64\text{T}$)** | Zero-barrier **256B / 512B Column-Slab** | **$26.12\,\mathrm{GB/s}$** ($32\text{T}$) / **$23.75\,\mathrm{GB/s}$** ($64\text{T}$) |

---

## 5. Primary Literature & References

1. **Reed & Solomon (1960).** I. S. Reed and G. Solomon, *"Polynomial Codes over Certain Finite Fields,"* Journal of the Society for Industrial and Applied Mathematics, 8(2):300–304.
2. **Bentley & Saxe (1980).** J. L. Bentley and J. B. Saxe, *"Decomposable Searching Problems I: Static-to-Dynamic Transformation,"* Journal of Algorithms, 1(4):301–358.
3. **Cantor (1989).** D. G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* Journal of Combinatorial Theory, Series A, 50(2):285–300.
4. **Bostan, Lecerf & Schost (2003).** A. Bostan, G. Lecerf, and É. Schost, *"Tellegen's Principle into Practice,"* Proc. ISSAC 2003, pp. 37–44.
5. **Gao & Mateer (2010).** S. Gao and T. Mateer, *"Additive Fast Fourier Transforms over Finite Fields,"* IEEE Transactions on Information Theory, 56(12):6265–6272.
6. **Lin, Chung & Han (2014 / 2016).** S.-J. Lin, W.-H. Chung, and Y. S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* Proc. FOCS 2014, pp. 316–325; and *"FFT Algorithm for Binary Extension Finite Fields and Its Application to Reed–Solomon Erasure Codes,"* IEEE Trans. Information Theory, 62(8):4476–4486, 2016.
7. **Taylor (2017–2026).** C. A. Taylor, *Cheetah-RS* (`catid/cheetah`: Subfield-Collapsed Artin–Schreier `PhiLCH16`/`PhiLCH32`), *Leopard-RS* (`catid/leopard`), *Wirehair* (`catid/wirehair`), and *Siamese* (`catid/siamese`).
8. **Tang, Han & Chen (2026).** *Coset-Partitioned Polynomial Bridge & Subfield-Collapsed Additive FFT Decoders* (arXiv:2611.39008).
