# Chapter 1: Causal Streaming Paradigms & the 32-Bit Iterated Artin–Schreier Tower

[**Chapter Index**](../../math_details.md) · [Visual Walkthrough](../../code_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 2: Tiered CRT + Odd Moments, Cauchy Overflow, `M2-DEC` & Tiny `T32` →](09-serval-v2-streaming.md)

> [!NOTE]
> **What you'll learn in this chapter:** Why causal sliding-window streaming erasure coding eliminates block-buffering delay for live packet traffic, how Serval unifies rolling steady-state windows, top-bit Cauchy tail/blackout overflow, 3-tier priority media protection, and 67-byte tiny framing under one API, and how stacking quadratic Artin–Schreier extensions ($`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$, `0x11D` $`\to \mathtt{0x20} \to \mathtt{0x2000}`$) unlocks planar Karatsuba SIMD dispatch, single-instruction GFNI column-basis affine descriptors, and `PMULL.P8` + split-nibble lookup-table ARM64 reduction.

---

## 1. Causal Streaming Erasure Coding from First Principles

### 1.1 Streaming vs. Block Erasure Coding

A live sender transmits datagrams $`D_0, D_1, \dots`$ immediately as an application produces them. Block erasure codes buffer $`K`$ source packets before closing a stripe (adding $`K`$ packet intervals of queuing latency before the first block parity can protect packet $`0`$), whereas **causal sliding-window codes** emit source packets with **zero block-buffering delay** and weave inline repair frames covering the trailing window $`I_r = [\max(0, E_r - W), E_r)`$:

| Paradigm | Representative Libraries | Queuing Delay | Window / Block Horizon | Recovery Condition | Target Workloads |
| :--- | :--- | :---: | :---: | :--- | :--- |
| Fixed-rate MDS block | [`catid/cheetah`](https://github.com/catid/cheetah), Leopard, ISA-L | Full $`K`$-packet block | Fixed $`(K, R)`$ stripe | Any $`K`$ of $`K + R`$ shards | Distributed storage stripes, data availability |
| Rateless block fountain | [`catid/wirehair`](https://github.com/catid/wirehair), RaptorQ ([RFC 6330](08-calibration-references-and-map.md#ref-rfc6330)) | Full $`K`$-packet object | Finite $`K`$-packet object | $`\approx K`$ received symbols | File, firmware, or object delivery |
| **Causal sliding window** | **Serval**, [`catid/siamese`](https://github.com/catid/siamese), [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar), [RFC 8681](08-calibration-references-and-map.md#ref-rfc8681) | **Zero (inline)** | Continuous stream ($`W \le 16{,}384`$) | Full column rank on active erasures ([Ch. 2](09-serval-v2-streaming.md), [Ch. 3](11-serval-v2-uep-streaming.md)) | Live video, SFU media routers, VoIP, gaming, robotics, QUIC/UDP |

### 1.2 Why Unified Serval Combines Three Complementary Laws

No single fixed generator matrix is simultaneously optimal across steady-state wide windows, stationary multi-packet tail bursts, unequal-importance variable-length video, and 64-byte VoIP ticks:

1. **Steady-State Moving Windows + Stationary Overflow Tails ([Ch. 2 §2.1–§2.3](09-serval-v2-streaming.md#21-tiered-coprime-pure-xor-crt--4-odd-gf216-moments)):** Re-evaluating a dense Cauchy row across $`W = 4{,}096`$ packets reads $`4{,}096 \cdot S`$ bytes from cache on every repair. Maintaining three pairwise-coprime pure-XOR Chinese Remainder Theorem (CRT) bucket banks (`(7, 8, 9)`, `(15, 16, 17)`, `(63, 64, 65)`, or `(127, 128, 129)`) paired with four global odd-power moments $`\{y_s^1, y_s^3, y_s^5, y_s^7\}`$ (pure $`\mathbb{F}_{2^8}`$ coordinates $`y_s = (s \bmod 255) + 1`$ for $`64 \le W \le 255`$ and $`\mathbb{F}_{2^{16}}`$ coordinates $`y_s = (s \bmod 65{,}535) + 1`$ for $`256 \le W \le 16{,}384`$) lowers steady-state emission to `6` (`W <= 255`), `18` (`256 <= W <= 2,048`), or `24` (`W >= 2,049`) strided byte-field bucket reads plus `4` odd moments (`0` Horner origin shifts and `0` background bank warmups; narrow windows $`1 \le W \le 63`$ emit top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy directly), while top-bit-separated $`\mathbb{F}_{2^{32}}`$ Cauchy overflow (`SERVAL_TAIL`, $`2^{31}`$ distinct row ordinals) supplies exact-MDS equations up to the active window dimension (`max_active_erasures` $`\le 16{,}384`$) when a window stops advancing.
2. **Tiny `0..64 B` Real-Time Ticks ([Ch. 2 §2.4](09-serval-v2-streaming.md#24-automatic-67-byte-shifted-cauchy-tiny-framing-t32)):** Under `SERVAL_MODE_TINY` (or `SERVAL_MODE_AUTO` when $`1 \le S_{\max} \le 64`$ B and $`1 \le W \le 128`$), an 8-byte header plus 4-byte length prefix would waste 19% wire overhead on 64-byte audio/game packets. Switching automatically to 67-byte shifted-Cauchy `T32` frames cuts total repair framing overhead to **3 bytes** (`2 B` header + `1 B` length-flag marker) inside `29.5625 KiB` (`30,272 B`) LP64 caller workspace at $`W = 64`$ (`40.0625 KiB` / `41,024 B` layout-calculated at $`W = 128`$).
3. **Multi-Tier Variable-Length Live Media ([Ch. 3](11-serval-v2-uep-streaming.md)):** Equal-protection codes treat disposable leaf frames identically to keyframes, coupling keyframe unknowns with missing leaf frames across dense multi-packet bursts. Under `SERVAL_MODE_PRIORITY` (auto-selecting `SERVAL_MODE_PRIORITY_8` for $`16 \le W \le 176`$ [explicit up to $`W \le 224`$, subject to $`W + 2Q \le 240`$, with `64` `GF(2^8)` rows/endpoint for $`16 \le W \le 128`$ and `15` `GF(2^8)` rows/endpoint for $`129 \le W \le 224`$] and `SERVAL_MODE_PRIORITY_16` over $`\mathbb{F}_{2^{16}}`$ Cauchy for $`177 \le W \le 256`$), nested Expanding-Generator-Submatrix (EGS) equations over unpadded planar slots (`0..16,383 B`, `20 B` `CRC-16/CCITT`-protected header) and a two-stage H-first Schur RREF solver harvest scope-classified `SERVAL_HIGH` singletons ahead of unresolved non-`HIGH` unknowns (subject to delivery-queue capacity and unpinned ring slots), promoting `SERVAL_MODE_PRIORITY_8` losslessly from $`\mathbb{F}_{2^8}`$ (`0x11D`) to $`\mathbb{F}_{2^{32}}`$ on `SERVAL_TAIL` or upon exhausting the endpoint's `GF(2^8)` row budget.

---

## 2. The 32-Bit Iterated Artin–Schreier Tower

In characteristic $`2`$, $`a + b = a - b = a \oplus b`$, $`(a \oplus b)^{2^k} = a^{2^k} \oplus b^{2^k}`$, and the Frobenius map $`\phi_k(x) = x^{2^k}`$ is an $`\mathbb{F}_2`$-linear field automorphism ([Artin & Schreier, 1927](08-calibration-references-and-map.md#ref-as1927); [Cantor, 1989](08-calibration-references-and-map.md#ref-cantor1989)). Serval builds a three-tier quadratic tower matching [`catid/cheetah`](https://github.com/catid/cheetah):

```mermaid
flowchart BT
    F2["GF(2) = {0, 1}"]
    F4["GF(4) = {0x00, 0x01, 0xD7, 0xD6}"]
    F8["Tier 1: GF(2^8) = GF(2)[x] / (0x11D), 1 byte/symbol"]
    F16["Tier 2: GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20), 2 bytes/symbol"]
    F32["Tier 3: GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000), 4 bytes/symbol"]
    F2 -->|"degree 2"| F4
    F4 -->|"degree 4"| F8
    F8 -->|"alpha = 0x20, Tr(alpha) = 1"| F16
    F16 -->|"beta = 0x2000 = alpha u, Tr(beta) = 1"| F32
```

### 2.1 Tier 1: Primitive Reed–Solomon Byte Field `GF(2^8)` (`0x11D`)

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\mathtt{0x11D}).
```

- **Primitive generator & trace:** $`g_8 = \mathtt{0x02}`$ has multiplicative order $`255 = 3 \cdot 5 \cdot 17`$. Half-trace calibration yields $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(x^i) = 1`$ only at $`i = 5`$, fixing the canonical trace-1 extension constant $`\alpha = x^5 = \mathtt{0x20}`$ and embedded $`\mathbb{F}_4 = \{\mathtt{0x00}, \mathtt{0x01}, \mathtt{0xD7}, \mathtt{0xD6}\}`$.
- **Single-Instruction Hardware GFNI Column-Basis Descriptors (`gf8_affine_matrix`):** Intel/AMD `VGF2P8AFFINEQB(x, M, 0)` computes output bit $`i \in \{0 \dots 7\}`$ as the parity of `M_byte[7 - i] & x_byte`, keeping input bits in standard LSB-first polynomial-basis order while indexing matrix rows in reverse byte order $`7 - i`$. In `src/internal/core/tower.hpp`, `gf8_affine_matrix(c)` evaluates each basis product $`p_k = \mathrm{gf8\_mul}(c, 2^k)`$ ($`k = 0 \dots 7`$) and packs row $`i`$ into descriptor byte $`7 - i`$:

```math
\mathrm{byte}_{7 - i}\!\big(M_{\mathrm{gfni}}(c)\big) = \sum_{k=0}^{7} \big(\big(\mathrm{gf8\_mul}(c, 2^k) \gg i\big) \mathbin{\&} 1\big)\, 2^k.
```

  Loading $`M_{\mathrm{gfni}}(c)`$ evaluates exact `0x11D` byte multiplication $`x \mapsto c \cdot x`$ across 64 bytes (`ZMM`) or 32 bytes (`YMM`) in **one `VGF2P8AFFINEQB` instruction** with zero runtime bit-shuffling.
- **`PMULL.P8` + Split-Nibble Reduction on ARM64 NEON & Split-Nibble `PSHUFB` on x86:** Over portable `ARMv8.0-A` NEON (`kernels_neon_impl.hpp`), unreduced 16-bit carry-less products are accumulated via 8-bit polynomial multiplies (`vmull_p8`, zero crypto/`PMULL64` dependencies), and the high product byte is reduced modulo `0x11D` via two 16-entry split-nibble lookup tables (`vtbl`) and XORed into the low byte (upgrading 3-way XORs to `veor3q_u8` / `EOR3` on `ARMv8.2-A+SHA3`). On non-GFNI x86 (`AVX-512`, `AVX2`, `AVX-128`, `SSSE3`), each multiplier $`c`$ expands into two 16-byte low/high nibble tables $`T_{\mathrm{lo}}[x \mathbin{\&} \mathtt{0x0F}] \oplus T_{\mathrm{hi}}[x \gg 4]`$ evaluated in two `VPSHUFB` + one `VPXOR`.

### 2.2 Tier 2: Quadratic Extension `GF(2^16)` with `Alpha = 0x20`

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \mathtt{0x20}), \qquad a = a_0 + a_1 u \;\; (a_0, a_1 \in \mathbb{F}_{2^8}).
```

- **Primitive generator & atomic 3-state log/exp tables:** $`g_{16} = u + \mathtt{0x04} = \mathtt{0x0104}`$ has full multiplicative order $`65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257`$, embedding $`\mathbb{F}_{2^8}^\times`$ at stride $`257`$ ($`g_{16}^{257} \in \mathbb{F}_{2^8}^\times`$). `gf16_log_exp_tables()` lazily initializes one immutable 384 KiB table (`log_table[65536]` + `exp_table[131072]`) via atomic 3-state synchronization (`g_gf16_tables_state` in `tower_tables.cpp`, `0` `.init_array` static constructors) and caches the pointer inside encoder and decoder handles at creation time.
- **Frobenius conjugate & norm inversion:** Because $`u^{2^8} = u \oplus \mathrm{Tr}(\alpha) = u \oplus 1`$, the conjugate of $`a = a_0 + a_1 u`$ is $`\phi_8(a) = (a_0 \oplus a_1) + a_1 u`$, giving norm $`N_{16/8}(a) = a \cdot \phi_8(a) = a_0(a_0 \oplus a_1) \oplus \mathtt{0x20}\,a_1^2 \in \mathbb{F}_{2^8}^\times`$ and exact inverse $`a^{-1} = \phi_8(a) \cdot N_{16/8}(a)^{-1}`$.
- **3-Multiply Karatsuba:** Precomputing $`(K_0, K_1, K_2) = (w_0,\, \mathtt{0x20} \cdot w_1,\, w_0 \oplus w_1)`$ evaluates $`(a_0 + a_1 u)(w_0 + w_1 u) = (p_0 \oplus p_1) + (p_0 \oplus p_2)u`$ via three $`\mathbb{F}_{2^8}`$ products $`p_0 = a_0 K_0`$, $`p_1 = a_1 K_1`$, $`p_2 = (a_0 \oplus a_1) K_2`$ (`2` products whenever $`w_1 = 0`$, i.e., $`w \in \mathbb{F}_{2^8}`$).

### 2.3 Tier 3: Iterated Extension `GF(2^32)` with `Beta = 0x2000` & Planar Layout

Setting $`\beta = \alpha u = \mathtt{0x2000}`$ gives $`\mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_2}(\beta) = \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha \cdot \mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_{2^8}}(u)) = \mathrm{Tr}(\alpha \cdot 1) = 1`$:

```math
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \mathtt{0x2000}), \qquad A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u)v.
```

1. **Three-Logarithm Scalar Product & Norm Inverse:** Scalar $`\mathbb{F}_{2^{32}}`$ multiplication (`gf32_mul_log_with_tables`) evaluates $`p = A_0 B_0`$, $`q = \mathtt{0x2000} \cdot A_1 B_1`$ (folding $`\log_{g_{16}}(\mathtt{0x2000}) = 52{,}470`$ into the table lookup with a single conditional subtraction `if (s >= 131070) s -= 65535`), and $`r = (A_0 \oplus A_1)(B_0 \oplus B_1)`$ to return $`(p \oplus q) + (p \oplus r)v`$. Inversion (`gf32_inv_log_with_tables`) reduces to one $`\mathbb{F}_{2^{16}}`$ table inverse via $`N_{32/16}(A) = A_0(A_0 \oplus A_1) \oplus \mathtt{0x2000}\,A_1^2 \in \mathbb{F}_{2^{16}}^\times`$.
2. **Two-Level Planar `[p0, p2, p1, p3]` Packet Layout:** For any 4-byte-multiple coded buffer $`S = 4P`$, storing the four byte components in the interleaved plane order

```math
\text{slot}[0 \dots 4P - 1] = \big[\underbrace{b_0}_{p_0\;(P\text{ B})},\; \underbrace{b_2}_{p_2\;(P\text{ B})},\; \underbrace{b_1}_{p_1\;(P\text{ B})},\; \underbrace{b_3}_{p_3\;(P\text{ B})}\big]
```

   aligns **all three tower rungs simultaneously without transposing bytes**:
   - **$`\mathbb{F}_{2^8}`$ operations (`KernelTable::mul_add_gf8`):** Both $`A_0`$ and $`A_1`$ scale bytewise by $`c \in \mathbb{F}_{2^8}`$, reducing to **1 contiguous $`4P`$-byte SIMD call** (`1.0` byte-mul/B).
   - **$`\mathbb{F}_{2^{16}}`$ operations (`KernelTable::mul_add_gf16`):** Scaling $`A = (b_0 + b_1 u) + (b_2 + b_3 u)v`$ by $`w = w_0 + w_1 u \in \mathbb{F}_{2^{16}}`$ scales $`A_0`$ and $`A_1`$ identically, so $`(p_0 \Vert p_2)`$ is the contiguous $`2P`$-byte low half and $`(p_1 \Vert p_3)`$ is the contiguous $`2P`$-byte high half — **1 contiguous $`2P`$-byte 3-Karatsuba SIMD call** (`1.5` byte-muls/B).
   - **$`\mathbb{F}_{2^{32}}`$ operations (`KernelTable::mul_add_gf32`):** Recursively applies 3-Karatsuba across $`(p_0, p_1)`$, $`(p_2, p_3)`$, and $`(p_0 \oplus p_2, p_1 \oplus p_3)`$ in **9 byte-multiplies per 4 bytes** (`2.25` byte-muls/B vs. `4.0` for general $`4 \times 4`$ byte matrices).

---

[**Chapter Index**](../../math_details.md) · [Visual Walkthrough](../../code_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 2: Tiered CRT + Odd Moments, Cauchy Overflow, `M2-DEC` & Tiny `T32` →](09-serval-v2-streaming.md)
