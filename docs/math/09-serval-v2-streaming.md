# Chapter 9: Serval v2 — Linear-Window & Tiny-Packet Streaming

[← Ch. 8: Calibration, Bounds & Refs](08-calibration-references-and-map.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 10: Serval v2 Lean 4 Proofs →](10-serval-v2-formal-proofs.md)

> [!NOTE]
> **What you'll learn in this chapter (§9.1–§9.4):** The exact algebraic definitions of all Serval v2 streaming wire profiles — the fourth tower rung $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$, `M2-DEC` rectangular $`\mathbb{F}_{2^{32}}`$ RREF decoding, `R4`/`R6` odd-DFT + polynomial-moment steady-state streaming, and `T32`/`T64` 67-byte shifted-Cauchy tiny burst codecs with 1-byte $`\mathbb{F}_{2^8}`$-inv variable-length markers.

---

## 9.1 Tower GF(2^64) Fourth Rung for `T64`

Serval v2 preserves `SERVAL_WIRE_V1 = 0` untouched and extends v1's iterated Artin–Schreier tower (`0x11D` $`\to \alpha = \mathtt{0x20} \to \beta = \mathtt{0x2000}`$) by one quadratic rung for exact-MDS tiny-packet `T64`:

```math
\mathbb{F}_{2^{64}}^{\mathrm{tower}} = \mathbb{F}_{2^{32}}[w] / (w^2 + w + \gamma), \qquad \gamma = \mathtt{0x20000000}.
```

Because all three tower constants ($`\mathtt{0x20}, \mathtt{0x2000}, \mathtt{0x20000000}`$) have absolute trace $`1`$, every rung is irreducible and obeys identical Karatsuba multiplication and quadratic norm inversion:

```math
(a + b z)(d + e z) = (a d \oplus c b e) + (a e \oplus b d \oplus b e) z, \qquad (a + b z)^{-1} = \frac{(a \oplus b) + b z}{a(a \oplus b) \oplus c b^2}.
```

---

## 9.2 `M2-DEC`: Rectangular GF(2^32) Sliding-Window Decoder

For repair ordinal $`r`$, exclusive endpoint $`E`$, and causal window $`I = [\max(0, E - W), E)`$, a streaming repair satisfies $`P_r = \bigoplus_{s \in I} c_{r, s} D_s`$. Partitioning $`I`$ into known sources $`K_I`$ and unknowns $`X_I`$ inserts the reduced equation

```math
\bigoplus_{s \in X_I} c_{r, s} D_s = P_r \oplus \bigoplus_{s \in K_I} c_{r, s} D_s
```

into a rectangular **$`U \times V`$ full Gauss–Jordan RREF tableau over $`\mathbb{F}_{2^{32}}`$** (defaults: $`U = 256, V = 512, W = 1024, J = 64, Q = 64`$, source ring capacity $`R = W + J + 128`$):

- **Insertion & Capacity:** Each incoming equation reduces against active pivots; if nonzero, it normalizes a new pivot, eliminates that column from all existing rows, and harvests singleton variables immediately. A zero row with zero RHS is `DEPENDENT_REPAIR`; zero row with nonzero RHS is `INCONSISTENT_EQUATION`. One transient pivot enables synchronous bursts up to $`U + 1`$ recoveries (`257` at default $`U = 256`$), and proportional free-variable rows can reuse an occupied pivot slot without raising retained rank.
- **Known-Source Cache, Paired Patching & $`A`$-Scaled Folding Hysteresis:** Maintains `R4`/`R6` frequency bins and moving-origin moments over cached known sources $`K`$. On window motion $`K \to K'`$, `M2-DEC` applies the symmetric difference $`K \triangle K'`$. Whenever an exiting packet $`s`$ and arriving packet $`s + W`$ match, they share the same moment coordinate $`y_s = s \bmod W = (s + W) \bmod W`$, combining their moment update in one pass across all 7 ISA backends (GFNI, hoisted-LUT non-GFNI SIMD, and Scalar; `R6` uses general updates):

```math
\Delta M_i = (y_s \oplus h)^i (D_s \oplus D_{s + W}).
```

  Frequency-bin updates keep individual exponents. Because maintaining a folded class-major cache pays $`d`$ writes per patch while saving $`L - A`$ multiplies per repair evaluation, `M2-DEC` switches between unfolded ($`L`$ bins) and folded ($`A \times d`$) cache layouts via $`A`$-scaled hysteresis on the EWMA patch count $`\bar{\Delta}`$ (fold when $`8 \bar{\Delta} \le \lfloor 72 A / 17 \rfloor`$, unfold when $`8 \bar{\Delta} \ge \lfloor 104 A / 17 \rfloor`$, scaling cleanly from $`A = 17`$ at $`W = 1024`$ to $`A = 51`$ at $`W \in \{4096, 8192, 16384\}`$). Backward-endpoint repairs evaluate directly off a frozen primary cache without allocating shadow-data RAM.
- **Amortized $`O(1)`$ Contiguous Frontier & `+0 B` Lazy Replay Horizon:** A monotonic frontier `known_contig_end` skips already-contiguous known prefixes in $`O(1)`$ alongside a zero-SWAR `~0ULL` bitmask scan on dense known spans. Under opt-in `SERVAL_V2_FLAG_M2_LAZY_HORIZON`, repairs whose trailing unknown lies within a bounded reorder horizon defer inside the existing fixed deferred ring (`+0 B` RAM) so late out-of-order sources cancel in $`O(1)`$ before RREF insertion.
- **Existential Expiration Projection:** When high-water endpoint $`H`$ advances so an active variable satisfies $`s \lt H - R`$, `M2-DEC` projects $`x_s`$ out algebraically: picking any row $`p`$ with $`a_{p, s} \ne 0`$, applying $`R_i \leftarrow R_i \oplus (a_{i, s} / a_{p, s}) R_p`$ to all other rows, and discarding row $`p`$ and column $`s`$ preserves the exact constraint subspace on all surviving variables.
- **Transactional Admission:** Window age, variable/pivot capacity, overlap, and delivery queue bounds are validated before mutating solver state (eligible future repairs defer cleanly).

---

## 9.3 `R4` & `R6`: Steady-State Linear-Window Repair Law

Let $`g = \mathtt{0x0104}`$ be the primitive generator of $`\mathbb{F}_{2^{16}}^\times`$ (order $`65{,}535`$). Decompose repair ordinal $`r = q L + j`$ ($`0 \le j \lt L`$) with period $`L = A d`$:

| Window $`W`$ | Period $`L = A d`$ | Base Scale $`c`$ | Bank Period $`B`$ | Scan Steps $`N`$ |
|---:|---:|---:|---:|---:|
| 64, 128 | $`15 = 5 \cdot 3`$ | 257 | 16 | 12 |
| 1024 | $`85 = 17 \cdot 5`$ | 1 | 24 | 76 |
| 4096, 8192, 16384 | $`255 = 51 \cdot 5`$ | 1 | 68 | 229 |

Define bank base frequency $`b_q = c(1 + (q \bmod B))`$, repair frequency $`f_r = b_q + j \frac{65535}{L}`$, and source residue $`y_s = s \bmod W`$ (packed into $`\mathbb{F}_{2^{16}}`$). The exact wire coefficient ($`m = 4`$ for `R4`, $`m = 6`$ for `R6`) is:

```math
c_{r, s} = g^{\,f_r s \bmod 65535} \;\oplus\; \sum_{i=0}^{m-1} a_{r, i}\, y_s^i \;\in\; \mathbb{F}_{2^{32}},
```

where moment witnesses $`a_{r, i} \in \mathbb{F}_{2^{32}}`$ derive from SipHash-2-4 (or reference SHAKE128 on `R{m}/41789/{r}`).

1. **Folded $`\mathbb{F}_{2^8}`$ Frequency Evaluation:** Setting $`\omega = g^{65535 / L}`$ and $`\rho = \omega^A`$ (both lie in $`\mathbb{F}_{2^8}^\times`$ since $`L \mid 255`$), folding the $`L`$ residue bins $`B_\ell = \bigoplus_{s \bmod L = \ell} g^{b_q s} D_s`$ into $`F_{a, h} = \bigoplus_{k=0}^{d-1} \rho^{h k} B_{a + A k}`$ computes the frequency sum of repair $`r = q L + j`$ in $`A`$ pure-$`\mathbb{F}_{2^8}`$ multiplies:

```math
\bigoplus_{a=0}^{A-1} \omega^{j a} F_{a,\, j \bmod d}.
```

2. **Moving-Origin Char-2 Shifted Moments & Horner Update:** Tracking origin $`h = y_s \mathbin{\&} \mathtt{0xFF00}`$ keeps $`y_s \oplus h \in \mathbb{F}_{2^8}`$ for all same-stripe sources. Writing $`M_i(h) = \bigoplus_s (y_s \oplus h)^i D_s`$ and $`\delta = h \oplus h'`$, Lucas's theorem over $`\mathbb{F}_2`$ ($`i \preceq j \iff i \mathbin{\&} j = i`$) gives exact origin transport and witness shifting:

```math
M_j(h') = \bigoplus_{i \preceq j} \delta^{j - i} M_i(h), \qquad a'_i = \bigoplus_{j : i \preceq j} a_{r, j} h^{j - i}, \qquad \sum_{i=0}^{m-1} a_{r, i} y_s^i = \sum_{i=0}^{m-1} a'_i (y_s \oplus h)^i.
```

   For `R4` ($`m = 4`$), shifting the 4 moments collapses to four Horner multiplies: $`M'_1 = M_1 \oplus \delta M_0`$, $`M'_3 = M_3 \oplus \delta(M_2 \oplus \delta M'_1)`$, and $`M'_2 = M_2 \oplus \delta^2 M_0`$.
3. **2-Bank Physical Cursor vs. Lazy Full-Scan & Fused `r_delay = 0` Path:** The default 2-bank physical cursor incrementally prepares bank $`q + 1`$ over $`N`$ scan steps (advancing physical cursor to $`\lfloor (j + 1) W / N \rfloor`$, then folding $`\le 2`$ classes/step, swapping banks in $`O(1)`$ via generation tags). When $`W \bmod L = 4`$ ($`W \in \{64, 1024\}`$), sources $`s - 4`$ and $`s - W`$ share the same residue mod $`L`$, so a 4-slot delay ring plus drain-before-enqueue FIFO ($`D \in \{3, 5\}`$) combines their scaled updates (reconstructing delayed entries cleanly at bank swap). When $`W \bmod L \ne 4`$ ($`W \in \{128, 4096, 8192, 16384\}`$, $`r_{\mathrm{delay}} = 0`$), steady-state `R4` executes a 1-pass zero-copy fused `add_source` that updates raw parity, 4 shifted moments, and both evicted/incoming bin scales in one payload sweep. On non-GFNI 32-register `AVX-512`, hoisted-LUT ZMM kernels with masked `__mmask64` tails (`3-src`/`2-src` $`\mathbb{F}_{2^{16}}`$ dot, 1-pass $`d \in \{3, 5\}`$ folded-cache eval, alias-safe hoisted-9-LUT $`\mathbb{F}_{2^{32}}`$ dot/mul-add, and `vpternlogq` 3-input XOR fusion) execute with zero vector spills under GCC 13.3 `-O3`. Opt-in lazy full-scan (`LAZY_FULL_SCAN`) performs copy-only `add_source` and full-window folded `emit_repair`, producing bit-identical wire packets.
4. **Continuous Rolling Streams vs. Frozen Fixed-Window / Heterogeneous Multicast:** Rolling `R4`/`R6` + `M2-DEC` is the default law for continuous streams whose repair endpoint advances with incoming traffic within `reorder_capacity` ($`64`$ packets by default, admitting repairs lagging by $`\le 64`$ sequence numbers behind the decoder frontier and expiring $`\ge 65`$). On a *frozen* window endpoint, repairs within a single bank $`q`$ ($`L = 15`$ for $`W \in \{64, 128\}`$, $`L = 85`$ for $`W = 1024`$, $`L = 255`$ for $`W \in \{4096, 8192, 16384\}`$) share bank base frequency $`b_q`$ across residue classes mod $`L`$ plus $`m \in \{4, 6\}`$ polynomial moments, so one bank contributes at most $`1 + m`$ independent equations onto erasures concentrated in a single residue class mod $`L`$ (for example, $`5`$ holes $`\equiv 3 \pmod{15}`$ at $`W = 128`$ reach rank $`4`$ across sequential intra-bank ordinals until a bank jump supplies the fifth pivot, and fixed-endpoint multi-bank bursts over $`k \gt m + 1`$ holes can exhibit isolated rank-$`(k - 1)`$ subsets when holes concentrate into two residue classes mod $`L`$). For frozen-window batch recovery, heterogeneous multicast (diverse receivers sampling arbitrary subsets of one shared repair burst), or reorder lag $`\gt 64`$, emit via **`Serval v1` causal sliding-window streaming** (`serval_stream_encoder_emit_repair_batch_contiguous`), whose $`\mathbb{F}_{2^{16}}`$ shifted-Cauchy matrix is unconditionally full-rank on every $`k \times k`$ repair subset.

---

## 9.4 `T32` (67 B) & `T64`: Tiny Variable-Length Burst Codecs

Both `T32` (profile `2`, body field $`\mathbb{F}_{2^{32}}`$, shift $`T_{32} = \mathtt{0x80000000}`$, $`W \in \{64, 128\}`$, $`y_s = s \bmod W`$, degree $`D = 4`$ over $`\mathbb{F}_{2^8}`$) and experimental `T64` (profile `100`, body field $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$, shift $`T_{64} = 2^{63}`$, $`W = 64`$, $`y_s = s \bmod 128`$, degree $`D = 8`$ over $`\mathbb{F}_{2^8}`$) emit **exact 67-byte repairs**:

- **Variable-Length Source Framing ($`0 \dots 64`$ B):** Length $`\ell = 64`$ stores the unmodified 64 B body with flag $`f_s = 1`$; length $`\ell \lt 64`$ stores $`D_s \Vert \mathtt{0x01} \Vert \mathtt{0x00}^{63 - \ell}`$ with flag $`f_s = 0`$ (recovering $`f_s = 0`$ requires final nonzero byte `0x01`).
- **Shifted-Cauchy Body & 1-Byte $`\mathbb{F}_{2^8}`$-Inv Marker:** With $`x_r = r \bmod 128`$, the 67-byte wire packet carries a 2-byte big-endian header $`\mathtt{0x8000} \mid ((r \mathbin{\&} 127) \ll 8) \mid (E \mathbin{\&} 255)`$, 64-byte shifted-Cauchy body $`B_r`$, and 1-byte $`\mathbb{F}_{2^8}`$ marker $`m_r`$:

```math
C_{r, s} = (T \oplus x_r \oplus y_s)^{-1}, \qquad B_r = \bigoplus_{s \in I} C_{r, s} B_s, \qquad m_r = \bigoplus_{s \in I} f_s (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^8}}.
```

- **Factored Shifted-Cauchy Inverse Fastpath & Pure-SIMD Twiddle Transpose:** Because every wire coefficient has the exact form $`C_{r, s} = (T \oplus z)^{-1}`$ with $`z = x_r \oplus y_s \in \mathbb{F}_{2^8}`$, its exact inverse requires **zero field inversion** and factors linearly across byte lanes:

```math
C_{r, s}^{-1} = T \oplus z, \qquad (T \oplus z) \cdot X = z \cdot X \;\oplus\; T \cdot X,
```

  where $`z \cdot X`$ is a single broadcast $`\mathbb{F}_{2^8}`$ multiply across all 4 (`T32`) or 8 (`T64`) tower lanes and $`T \cdot X`$ is a fixed linear map evaluated by 2 (`T32`, 3 total `vgf2p8affineqb`) or 3 (`T64`, 4 total `vgf2p8affineqb`) constant ZMM products over `0x11D`. Single-erasure windows solve directly in $`O(1)`$ without entering RREF, complete burst-closing solves commit straight from preflight-validated buffers without RREF write-then-erase roundtrips, and GFNI dot kernels pack 4/8 packet twiddles via pure-SIMD $`4 \times 4`$ YMM / $`8 \times 4`$ ZMM transposes with zero GPR/stack staging.
- **Joint Body + Flag RREF & 128-Label Horizon:** Each repair inserts one extension-field body equation and 8 binary $`\mathbb{F}_2`$ flag equations under joint transactional preflight (checking contradictions, `0x01` padding, and pending capacity before commit). The 128-label horizon persists across moving windows until reset (admitted ordinal span $`\lt 128`$).
- **Trace-Mismatch Nonsingularity:** For any causal staircase mask $`M`$, clearing denominators yields polynomial $`P_M(X) = \det[M_{i, j}/(X \oplus x_i \oplus y_j)] \prod_{M_{i, j} = 1}(X \oplus x_i \oplus y_j)`$. Whenever $`P_M \ne 0`$ and $`\deg P_M \lt D`$, or at critical degree $`\deg P_M = D`$ with $`[P_M]_{D-1} \ne [P_M]_D [\mu_T]_{D-1}`$, the masked Cauchy submatrix is unconditionally nonsingular. Both shifts $`T_{32}`$ and $`T_{64}`$ have relative trace `0x80` into $`\mathbb{F}_{2^8}`$, strictly outside the additive label subgroup $`\mathtt{0x00} \dots \mathtt{0x7F}`$ (formalized in [Ch. 10 §10.3](10-serval-v2-formal-proofs.md#103-shifted-cauchy-trace-mismatch-8-theorems)). *Important:* body rank and binary flag rank are distinct obligations — a 6-hole witness exists where all bodies solve while a nonzero flag nullspace remains.

---

[← Ch. 8: Calibration, Bounds & Refs](08-calibration-references-and-map.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 10: Serval v2 Lean 4 Proofs →](10-serval-v2-formal-proofs.md)
