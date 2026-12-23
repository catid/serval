# Chapter 2: Hybrid Rolling `R4`, Top-Bit Cauchy Overflow, `M2-DEC` & Tiny `T32` Framing

[← Ch. 1: Paradigms & 32-Bit Tower](01-paradigms-and-tower.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 3: Multi-Tier Priority Streaming →](11-serval-v2-uep-streaming.md)

> [!NOTE]
> **What you'll learn in this chapter:** The exact wire equations and fast algorithms of Serval's non-priority streaming regimes (`SERVAL_MODE_GENERAL` and `SERVAL_MODE_TINY`) — steady-state **Rolling `R4`** odd-order DFTs + moving-origin Horner moments across all nine power-of-two rolling profile windows (and their exact $`4 + N_{\mathrm{banks}}`$ equal-residue rank ceiling on a common covered erasure support), persistent-cursor top-bit **`GF(2^32)` Cauchy overflow** & sticky **`SERVAL_TAIL`**, the **`M2-DEC`** panel-blocked rectangular RREF + closed-form Schechter Cauchy burst decoder, and **67-byte `T32`** shifted-Cauchy tiny-packet framing.

---

## 2.1 Rolling `R4`: Folded Odd-DFT + Horner Shifted Moments

In `SERVAL_MODE_GENERAL` (auto-selected whenever $`S_{\max} \gt 64`$ or $`W \gt 128`$, with $`1 \le W \le 16{,}384`$ and $`1 \le S_{\max} \le 65{,}536`$), variable-length framing (`SERVAL_VARLEN`) prepends a 4-byte little-endian payload length and zero-pads to $`S = \lceil (4 + S_{\max}) / 4 \rceil \cdot 4`$ coded bytes (directly into the raw ring slot in lazy `Mode 2B`, or via internal scratch slot `7` on the incremental `Mode 2A` sender); `SERVAL_FIXED_SIZE` with $`S_{\max} \bmod 4 = 0`$ skips length framing (`fast_general_fixed`, $`S = S_{\max}`$). Every General repair frame is self-describing in exact wire length $`8 + S`$ bytes (`8 B` big-endian header `(is_cauchy << 63) | ((E_r & 0xFFFFFFFF) << 31) | ord31` + $`S`$-byte coded body).

Across all **nine power-of-two rolling profile windows** $`W \in \{64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384\}`$ (arbitrary non-power-of-two window widths route directly to $`\mathbb{F}_{2^{32}}`$ Cauchy equations), let $`g = \mathtt{0x0104}`$ generate $`\mathbb{F}_{2^{16}}^\times`$ (order $`65{,}535`$) and decompose rolling ordinal $`r = q L + j`$ ($`0 \le j \lt L`$) with odd period $`L = A \cdot d \mid 255`$:

| Window $`W`$ | Period $`L = A \cdot d`$ | Base Scale $`c`$ | Bank Period $`B`$ | Background Scan Steps $`N`$ | Delay Overlap $`W \bmod L`$ |
|---:|---:|---:|---:|---:|---:|
| 64 | $`15 = 5 \cdot 3`$ | 257 | 16 | 12 | $`4`$ (`4`-slot delay FIFO) |
| 128 | $`15 = 5 \cdot 3`$ | 257 | 16 | 12 | $`8 \ne 4`$ (`1`-pass fused `r0`) |
| 256 / 512 | $`85 = 17 \cdot 5`$ | 1 | 24 | 76 | $`1 / 2 \ne 4`$ (`1`-pass fused `r0`) |
| 1,024 | $`85 = 17 \cdot 5`$ | 1 | 24 | 76 | $`4`$ (`4`-slot delay FIFO) |
| 2,048 | $`85 = 17 \cdot 5`$ | 1 | 24 | 76 | $`8 \ne 4`$ (`1`-pass fused `r0`) |
| 4,096 / 8,192 / 16,384 | $`255 = 51 \cdot 5`$ | 1 | 68 | 229 | $`16 / 32 / 64 \ne 4`$ (`1`-pass fused `r0`) |

With bank base frequency $`b_q = c(1 + (q \bmod B))`$, repair frequency $`f_r = b_q + j \frac{65535}{L}`$, and source residue $`y_s = s \bmod W \in \mathbb{F}_{2^{16}}`$, rolling repair $`r \in [0, 2^{31})`$ (`bit 63 == 0` on wire) combines active window sources $`s \in I_r = [\max(0, E_r - W), E_r)`$ with coefficient:

```math
c_{r, s}^{\mathrm{roll}} = g^{\,f_r s \bmod 65535} \;\oplus\; \sum_{i=0}^{3} a_{r, i}\, y_s^i \;\in\; \mathbb{F}_{2^{32}},
```

where the four moment witnesses $`a_{r, 0}, \dots, a_{r, 3} \in \mathbb{F}_{2^{32}}`$ are derived deterministically from `(code_seed, epoch, r)` via SipHash-2-4.

1. **Folded $`\mathbb{F}_{2^8}`$ Frequency Sum:** Because $`L \mid 255`$, both $`\omega = g^{65535 / L}`$ and $`\rho = \omega^A`$ lie in the base byte field $`\mathbb{F}_{2^8}^\times`$ ($`\mathrm{ord}(\rho) = d \in \{3, 5\}`$). Maintaining $`L`$ residue bins $`B_\ell = \bigoplus_{s \in I_r,\, s \bmod L = \ell} g^{b_q s} D_s`$ and pre-folding them into $`A \times d`$ class buffers $`F_{a, h} = \bigoplus_{k=0}^{d-1} \rho^{h k} B_{a + A k}`$ evaluates the folded-bin DFT term in just $`A`$ byte-field multiplies (`5`, `17`, or `51` class terms rather than $`W`$), combined in `r4_encoder_emit_repair` with any pending delay/FIFO terms, a batched $`\mathbb{F}_{2^{16}}`$ dot, and the four shifted moments:

```math
\bigoplus_{s \in I_r} g^{\,f_r s \bmod 65535} D_s = \bigoplus_{a=0}^{A-1} \omega^{j a}\, F_{a,\, j \bmod d}.
```

2. **Moving-Origin Characteristic-2 Horner Moments:** Tracking high-byte origin $`h = y_s \mathbin{\&} \mathtt{0xFF00}`$ ensures $`z_s = y_s \oplus h \in \mathbb{F}_{2^8}`$ throughout each 256-packet stripe (`r4_encoder_add_source` updates moments $`M_i(h) = \bigoplus_{s \in I_r} (y_s \oplus h)^i D_s`$ using pure byte multipliers $`z_s, z_s^2, z_s^3`$). Whenever $`h`$ advances to $`h'`$ ($`\delta = h \oplus h' \in \mathbb{F}_{2^{16}}`$), Lucas's theorem mod $`2`$ ($`\binom{j}{i} \equiv 1 \pmod 2 \iff i \preceq j`$) shifts the four moments and query weights exactly:

```math
M'_1 = M_1 \oplus \delta M_0, \quad M'_2 = M_2 \oplus \delta^2 M_0, \quad M'_3 = M_3 \oplus \delta(M_2 \oplus \delta M'_1), \qquad
a'_i = \bigoplus_{j : i \preceq j} a_{r, j}\, h^{j - i}.
```

3. **2-Bank Physical Cursor & `r_delay = 0` Fused Fastpath:** While bank $`q`$ serves repairs $`j = 0 \dots L - 1`$, a background physical cursor incrementally builds bank $`q + 1`$ over $`N`$ bounded scan steps ($`\le 72`$ packets/step at $`W = 16{,}384`$) and folds $`\le 2`$ classes per repair, swapping banks in $`O(1)`$ via generation tags **upon entering bank $`q + 1`$** (`0` bulk `memset` stalls). When $`W \bmod L = 4`$ ($`W \in \{64, 1024\}`$), packets $`s - 4`$ and $`s - W`$ collide modulo $`L`$ and combine through a 4-slot delay ring (`stream_r4_add_src_fused`). When $`W \bmod L \ne 4`$ ($`W \in \{128, 256, 512, 2048, 4096, 8192, 16384\}`$), steady-state `r4_encoder_add_source` runs a single-pass sweep (`stream_r4_add_src_r0_fused`) updating raw parity, shifted moments, and active bank bins together.

---

## 2.2 Equal-Residue `R4` Rank Bound, Top-Bit `GF(2^32)` Cauchy Overflow & Sticky `SERVAL_TAIL`

Suppose $`e`$ erased packets fall into a single residue class modulo $`L`$ ($`s_0 \equiv s_1 \equiv \dots \equiv s_{e-1} \pmod L`$) **and every selected rolling repair row covers all $`e`$ erasures** ($`\{s_0, \dots, s_{e-1}\} \subseteq I_r`$ for every selected row $`r`$, as in a stationary burst or fully overlapping window interval; shifting causal supports introduce distinct zero-mask indicator vectors and can exceed this bound). On that common covered erasure support, for all repairs within one rolling bank $`q`$, the DFT multiplier $`g^{(b_q + j \cdot 65535/L) s} = \omega^{j(s \bmod L)} g^{b_q s}`$ is a scalar multiple of the single bank-phase vector $`(g^{b_q s_0}, \dots, g^{b_q s_{e-1}})`$, while the $`m = 4`$ moments span at most a 4-dimensional Vandermonde subspace over $`y_s = s \bmod W`$. Consequently, across $`N_{\mathrm{banks}}`$ distinct rolling banks jointly covering those $`e`$ equal-residue erasures, the rolling `R4` submatrix rank satisfies

```math
\mathrm{rank}_{\mathrm{eq\text{-}res}}(\mathrm{R4}) \;\le\; 4 + N_{\mathrm{banks}}
```

(`5` within a single bank $`N_{\mathrm{banks}} = 1`$, or `6` across one bank transition $`N_{\mathrm{banks}} = 2`$; for example, at $`W = 4{,}096, L = 255`$, `7` equal-residue erasures spanning two banks have rolling rank at most $`4 + 2 = 6 \lt 7`$). To guarantee full MDS rank for arbitrary stationary bursts and non-profile window widths, Serval pairs rolling `R4` with **top-bit-separated $`\mathbb{F}_{2^{32}}`$ Cauchy overflow** (`cauchy_coeff_gf32` in `src/internal/v2_common/v2_primitives.hpp`):

```math
c_{k, s}^{\mathrm{cauchy}} = \big(x_k \oplus y_s\big)^{-1}_{\mathbb{F}_{2^{32}}}, \qquad
x_k = \mathtt{0x80000000} \mid (k \mathbin{\&} \mathtt{0x7FFFFFFF}), \quad
y_s = s \mathbin{\&} \mathtt{0x7FFFFFFF},
```

transmitted in the self-describing 8-byte wire header `(1ULL << 63) | ((E_r & 0xFFFFFFFFULL) << 31) | k` (`bit 63 == 1`, finite 31-bit budget $`0 \le k \lt 2^{31}`$).

- **Disjoint Hyperplane Guarantee:** Every source coordinate $`y_s`$ lies in the 31-bit index-2 additive hyperplane $`H = \{z \in \mathbb{F}_{2^{32}} : \mathrm{bit}_{31}(z) = 0\}`$, while every Cauchy row label $`x_k`$ lies in the disjoint coset $`\mathtt{0x80000000} \oplus H`$. Thus $`x_k \oplus y_s \ne 0`$ for all $`(k, s)`$, and every square $`e \times e`$ pure Cauchy submatrix over any active window ($`e \le W \le 16{,}384 \ll 2^{31}`$) under distinct row ordinals $`k_i`$ and distinct 31-bit source coordinates $`y_{s_j}`$ has nonzero Cauchy determinant $`\prod_{i \lt j}(x_{k_i} \oplus x_{k_j})(y_{s_i} \oplus y_{s_j}) / \prod_{i, j}(x_{k_i} \oplus y_{s_j}) \ne 0`$. Unique recovery of $`e`$ active erasures holds whenever the decoder receives $`\ge e`$ distinct pure-Cauchy observations covering those erasures with consistent known inputs outside the erasure set and configured solver capacity `max_active_erasures` $`\ge e`$.
- **Sticky Tail Latch (`tail_mode`) & Caller Protocol:** As formalized in **[Ch. 4 §4.4](10-serval-v2-formal-proofs.md#44-pillar-4--specified-r4r6-rolling-rank-ceilings--sticky-tail-cauchy-overflow-4-theorems)** (`R4RollingBounds.lean`), pure `R4`/`R6` rolling emission has structural single-bank stride-$`L`$ rank $`\le m + 1`$ (and global $`W = 2{,}048`$ rolling rank $`\le 2040 + m \lt 2048`$) for every PRF seed, whereas latching top-bit Cauchy overflow restores full rank (while naively mixing rolling and Cauchy rows across $`e = 2`$ erasures can vanish at the Möbius pole $`(a \oplus b)x_k = a y_0 \oplus b y_1`$). Because the encoder has no implicit channel knowledge of receiver blackouts, callers flushing a stream tail or frozen-window burst should request `SERVAL_TAIL` **from the first repair of that stationary burst**:
  1. On a profile window, while `rolling_next` $`\lt 2^{31}`$, up to $`\min(4, E_r, W)`$ non-tail repairs at endpoint $`E_r`$ emit 31-bit rolling `R4` ordinals (`rolling_next++`); once `endpoint_rolling_emits` reaches $`\min(4, E_r, W)`$ (or `rolling_next` reaches $`2^{31}`$), further emissions at stationary endpoint $`E_r`$ automatically overflow to Cauchy (`cauchy_cursor = (cauchy_cursor + 1) & 0x7FFFFFFF`, up to $`2^{31}`$ Cauchy emissions per endpoint) without latching `tail_mode` across advancing endpoints.
  2. Any explicit `request->scope == SERVAL_TAIL` call immediately emits a Cauchy repair (with multi-row L1D-strip-mined GEMM batching via `serval_encoder_emit_repair_batch`), leaves `rolling_next` untouched, and latches `tail_mode = true` until the next `serval_encoder_add_source` resets `endpoint_rolling_emits = 0`, `endpoint_cauchy_emits = 0`, and `tail_mode = false`. Crucially, `cauchy_cursor` **persists across advancing endpoints** (wrapping modulo $`2^{31}`$ rather than resetting to `0` on `add_source`), keeping Cauchy row coordinates $`x_k`$ distinct across overlapping windows throughout each $`2^{31}`$-emission cycle.

---

## 2.3 `M2-DEC`: Rectangular `GF(2^32)` Sliding-Window RREF Decoder

For any incoming General repair (rolling `bit 63 == 0` or Cauchy `bit 63 == 1`) covering $`I_r = [\max(0, E_r - W), E_r)`$, `M2-DEC` partitions $`I_r`$ into known sources $`K_I`$ and missing unknowns $`X_I`$, cancels $`\bigoplus_{s \in K_I} c_{r, s} D_s`$, and inserts the reduced equation into a rectangular **$`U \times V`$ full Gauss–Jordan RREF tableau over $`\mathbb{F}_{2^{32}}`$** (default $`U = 256`$, horizon-bounded $`V = \min(2U,\, \max(U,\, W + J + 128),\, 32{,}768)`$, configurable via `max_active_erasures` up to $`U = 16{,}384`$; source ring $`R = W + J + 128`$, default $`J = 64, Q = 64`$):

1. **Fast In-Order Source Ingest (`30 ns` `p50`) & `m2_fast_empty` Pop Bypass:** When `active_pivots == 0` and `deferred_count == 0`, arriving in-order sources store directly into the ring buffer and advance a monotonic contiguous-known watermark `known_contig_end` in $`O(1)`$ without touching RREF memory. Separately, the wrapper flag `m2_fast_empty` caches whether pending deliveries and replay state are empty (regardless of `active_pivots`), allowing `serval_decoder_pop_recovered` to return `SERVAL_EMPTY` immediately when nothing is queued.
2. **Symmetric-Difference Cache Patching & $`d = 5`$ Folding Hysteresis:** For rolling repairs, `M2-DEC` caches known-source DFT bins and shifted moments over $`K`$ and patches only the symmetric difference $`K \triangle K'`$ as the window slides. Whenever an evicted known packet $`s`$ and newly arrived known packet $`s + W`$ pair up, $`s \equiv s + W \pmod W`$ lets all SIMD backends fuse their four moment updates in one pass (`stream_m2_patch_pair_unfolded`):

```math
\Delta M_i(h) = (y_s \oplus h)^i \, (D_s \oplus D_{s + W}).
```

   On $`d = 5`$ rolling profiles ($`A = 17`$ at $`W \in \{256, 512, 1024, 2048\}`$ and $`A = 51`$ at $`W \in \{4096, 8192, 16384\}`$; $`d = 3, A = 5`$ at $`W \in \{64, 128\}`$ stays unfolded), an EWMA patch counter $`\bar{\Delta}`$ switches between unfolded ($`L`$ bins) and folded ($`A \times d`$) cache layouts with $`A`$-scaled hysteresis (fold when $`8\bar{\Delta} \le \lfloor 72 A / 17 \rfloor`$, unfold when $`8\bar{\Delta} \ge \lfloor 104 A / 17 \rfloor`$).
3. **Single-Erasure Residual Fastpath, `B = 8` Panel RREF, Schechter Cauchy Burst Solve & Expiration Projection:** After $`O(K S)`$ known-source cancellation, isolated single erasures (`total_unknowns == 1 && active_pivots == 0`) solve the residual in $`O(1 + S)`$ without RREF hash insertion (writing directly into the ring slot on unpadded fixed-size destinations and validating varlen/padded framing via scratch before commit). General multi-erasure ingestion maintains exact scalar RREF over active high-water bitmask words (breaking pivot ties toward minimum `ref_count` fill) while deferring payload elimination in `8`-row right-looking panels (`flush_m2_panel` via `stream_dot_gf32_1dst`). For admissible pure-Cauchy `serval_decoder_add_repair_batch` bursts ($`e \ge 32`$ rows sharing a common endpoint with distinct Cauchy ordinals, `total_unknowns == e <= u_cap`, and empty conflicting solver state), defining $`C_{i, j} = (x_i \oplus y_j)^{-1}`$, $`A(t) = \prod_j (t \oplus y_j)`$, and $`B(t) = \prod_i (t \oplus x_i)`$, `M2-DEC` applies Schechter's exact Cauchy inverse $`(C^{-1})_{j, i} = \frac{A(x_i)\, B(y_j)}{(x_i \oplus y_j)\, A'(y_j)\, B'(x_i)}`$ in $`O(e^2 + e(e + K)S)`$ arithmetic work ($`O(e^2)`$ scalar weight synthesis, $`O(e K S)`$ known-source cancellation, and $`O(e^2 S)`$ inverse payload multiplication). When frontier $`H`$ advances so that older unknown source indices fall below $`H - R`$ ($`s \lt H - R`$), `M2-DEC` projects expired $`x_s`$ out algebraically so older losses never stall younger solvable packets.

---

## 2.4 Automatic 67-Byte Shifted-Cauchy Tiny Framing (`T32`)

In `SERVAL_MODE_TINY` (or `SERVAL_MODE_AUTO` when $`1 \le S_{\max} \le 64`$ B and $`1 \le W \le 128`$), Serval routes automatically to **`T32`** (`src/internal/v2_stream/t32_stream.cpp`):

- **Bijective `0..64 B` Source Encoding:** A 64-byte packet sets $`B_s = D_s`$ and flag $`f_s = 1`$ (admitting all $`256^{64}`$ full-length byte strings). A shorter packet ($`0 \le \ell_s \lt 64`$) sets $`B_s = D_s \Vert \mathtt{0x01} \Vert \mathtt{0x00}^{63 - \ell_s}`$ and $`f_s = 0`$ (on recovery, $`f_s = 0`$ requires a `0x01` sentinel at the highest nonzero byte; all-zero bodies with $`f_s = 0`$ are rejected as `SERVAL_INCONSISTENT`).
- **67-Byte Wire Frame & Continuous Label Renewal:** With physical ring modulus $`P_{\mathrm{phys}} = 64`$ for $`W \le 64`$ and $`P_{\mathrm{phys}} = 128`$ for $`65 \le W \le 128`$, row label $`x_r = r \bmod 128`$ (unique across up to `128` emissions at a single frozen endpoint), and source label $`y_s = s \bmod P_{\mathrm{phys}}`$ (injective across any active $`W`$-packet window, with both labels in $`\{\mathtt{0x00} \dots \mathtt{0x7F}\}`$), each emitted repair writes a 2-byte big-endian header `0x8000 | ((r & 0x7F) << 8) | (E_r & 0xFF)`, a 64-byte $`\mathbb{F}_{2^{32}}`$ shifted-Cauchy body, and a 1-byte `0x11D` $`\mathbb{F}_{2^8}`$-inverse marker:

```math
B_r = \bigoplus_{s \in I_r} (\mathtt{0x80000000} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^{32}}} B_s, \qquad
m_r = \bigoplus_{s \in I_r} f_s\, (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^8}}.
```

  `t32_encoder_emit_next_repair` advances monotonically across the 128-label cycle and resets per-endpoint emission count whenever `add_source` advances the window (`endpoint_emits < 128`), providing continuous label renewal across arbitrarily long streams inside **`30.5625 KiB`** (`31,296 B`) LP64 caller workspace at $`W = 64`$ (`5,568 B` encoder + `25,728 B` decoder, default `U = 32, V = 64, J = 16, Q = 16`; backend `5,376 + 25,536 B`) or layout-calculated **`42.0625 KiB`** (`43,072 B`) at $`W = 128`$ (`10,688 + 32,384 B`).
- **Zero-Inversion Factored 1-Hole Fastpath & Joint Body+Flag Preflight:** Because $`z = x_r \oplus y_s \in \mathbb{F}_{2^8}`$, $`(\mathtt{0x80000000} \oplus z)^{-1}`$ has exact inverse $`\mathtt{0x80000000} \oplus z`$, evaluating the inverse scale in `3` `VGF2P8AFFINEQB` instructions on `AVX-512+GFNI` (`5` on `AVX2+GFNI`) with zero inversions (`160 ns` median per-repair 1-hole ingestion latency at $`W = 64`$). Multi-hole bursts run a transactional preflight across both the $`\mathbb{F}_{2^{32}}`$ body RREF and a persistent $`V`$-column $`\mathbb{F}_2`$ flag RREF (`8` incoming binary flag equations per repair, since body rank and binary flag rank are independent obligations), validating consistency and `0x01` sentinel framing before mutating decoder state.

---

[← Ch. 1: Paradigms & 32-Bit Tower](01-paradigms-and-tower.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 3: Multi-Tier Priority Streaming →](11-serval-v2-uep-streaming.md)
