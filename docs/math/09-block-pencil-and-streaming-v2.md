# Chapter 9: Serval v2 — Matrix-Pencil Block Fountains & Linear-Window / Tiny Streaming

[← Ch. 8: Calibration, Bounds & Refs](08-calibration-references-and-map.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 10: Serval v2 Lean 4 Proofs →](10-serval-v2-formal-proofs.md)

> [!NOTE]
> **What you'll learn in this chapter (§9.1–§9.6):** The exact algebraic definitions of all Serval v2 additive wire profiles — dual $`\mathbb{F}_{2^{64}}`$ field representations, `M2-DEC` rectangular $`\mathbb{F}_{2^{32}}`$ RREF decoding, `R4`/`R6` odd-DFT + polynomial-moment steady-state streaming, `T32`/`T64` 67-byte shifted-Cauchy tiny burst codecs with 1-byte $`\mathbb{F}_{2^8}`$-inv variable-length markers, `BLOCK_PC` (`PC6`/`PC5`, $`h = 48`$) and `BLOCK_P32` ($`h = 32`$) Krylov matrix-pencil fountains over $`\mathbb{F}_{2^{64}}`$, and experimental S-5 profiles (`101..103`).

---

## 9.1 Dual GF(2^64) Finite-Field Representations

Serval v2 preserves `SERVAL_WIRE_V1 = 0` untouched and introduces two isomorphic but **representationally distinct** 64-bit finite fields tuned to their respective engines:

1. **Iterated Artin–Schreier Tower (Streaming `R4`/`R6`, `T32`, `T64`):** Extends v1's tower (`0x11D` $`\to \alpha = \mathtt{0x20} \to \beta = \mathtt{0x2000}`$) by one quadratic rung for `T64`:

```math
\mathbb{F}_{2^{64}}^{\mathrm{tower}} = \mathbb{F}_{2^{32}}[w] / (w^2 + w + \gamma), \qquad \gamma = \mathtt{0x20000000}.
```

Because all three tower constants ($`\mathtt{0x20}, \mathtt{0x2000}, \mathtt{0x20000000}`$) have absolute trace $`1`$, every rung is irreducible and obeys identical Karatsuba multiplication and quadratic norm inversion:

```math
(a + b z)(d + e z) = (a d \oplus c b e) + (a e \oplus b d \oplus b e) z, \qquad (a + b z)^{-1} = \frac{(a \oplus b) + b z}{a(a \oplus b) \oplus c b^2}.
```

2. **Polynomial-Basis Pencil Field (Fountains `BLOCK_PC` & `BLOCK_P32`):** Uses the irreducible primitive-style low-weight pentanomial with shift generator $`\theta = x`$:

```math
L = \mathbb{F}_2[x] / (x^{64} + x^4 + x^3 + x + 1) \qquad (\text{reduction } \mathtt{0x1B},\;\; \theta = x = \mathtt{0x2}).
```

Multiplying any element of $`L`$ by $`\theta`$ is a 1-bit shift plus conditional XOR with `0x1B`, minimizing Krylov matrix-pencil evaluation cost across 64-bit vector lanes.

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

   For `R4` ($`m = 4`$), shifting the 4 moments collapses to three Horner multiplies: $`M'_1 = M_1 \oplus \delta M_0`$, $`M'_3 = M_3 \oplus \delta(M_2 \oplus \delta M'_1)`$, and $`M'_2 = M_2 \oplus \delta^2 M_0`$.
3. **Mode 2A (2-Bank Physical Cursor) vs. Mode 2B (Lazy Scan) & Fused `r_delay = 0` Path:** Mode 2A incrementally prepares bank $`q + 1`$ over $`N`$ scan steps (advancing physical cursor to $`\lfloor (j + 1) W / N \rfloor`$, then folding $`\le 2`$ classes/step, swapping banks in $`O(1)`$ via generation tags). When $`W \bmod L = 4`$ ($`W \in \{64, 1024\}`$), sources $`s - 4`$ and $`s - W`$ share the same residue mod $`L`$, so a 4-slot delay ring plus drain-before-enqueue FIFO ($`D \in \{3, 5\}`$) combines their scaled updates (reconstructing delayed entries cleanly at bank swap). When $`W \bmod L \ne 4`$ ($`W \in \{128, 4096, 8192, 16384\}`$, $`r_{\mathrm{delay}} = 0`$), steady-state `R4` executes a 1-pass zero-copy fused `add_source` that updates raw parity, 4 shifted moments, and both evicted/incoming bin scales in one payload sweep. On non-GFNI 32-register `AVX-512`, hoisted-LUT ZMM kernels with masked `__mmask64` tails (`3-src`/`2-src` $`\mathbb{F}_{2^{16}}`$ dot, 1-pass $`d \in \{3, 5\}`$ folded-cache eval, alias-safe hoisted-9-LUT $`\mathbb{F}_{2^{32}}`$ dot/mul-add, and `vpternlogq` 3-input XOR fusion) execute with zero vector spills. Mode 2B (`LAZY_FULL_SCAN`) performs copy-only `add_source` and full-window folded `emit_repair`, producing bit-identical wire packets.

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

## 9.5 `BLOCK_PC` (`PC6`/`PC5`), `BLOCK_P32` & Experimental S-5 Fountains

### Joint Binary-Plus-Pencil System over the Polynomial Field L

Both `BLOCK_PC` (profile `3`, $`h = 48`$) and `BLOCK_P32` (profile `4`, $`h = 32`$) encode $`K`$ source packets into $`n = K + s + h`$ intermediate symbols $`Z \in L^n`$:

| $`K`$ | Precode Checks $`s`$ | `BLOCK_PC` $`n`$ ($`h=48`$) | `BLOCK_P32` $`n`$ ($`h=32`$) | Tag Structure | Support $`(d_{\mathrm{act}}, d_{\mathrm{perm}})`$ Weights (out of 32) |
|---:|---:|---:|---:|---|---|
| 1024 | 72 | 1144 | 1128 | `PC6` Latin-67 ($`m=67`$) | $`(2,4):17,\; (3,2):3,\; (6,0):12`$ |
| 4096 | 355 | 4499 | 4483 | `PC5` Latin-87 ($`m=87`$) | $`(2,3):15,\; (3,2):4,\; (5,0):13`$ |
| 16384 | 1622 | 18054 | 18038 | `PC5` Triple-80 ($`m=80`$) | $`(2,3):15,\; (3,2):5,\; (5,0):12`$ |

All packet supports sample without replacement within active and permanent intermediate populations via HKDF-SHA256 + SipHash-2-4 (or reference SHAKE128). Every intermediate symbol carries a $`2h`$-bit heavy tag generated by Latin 3-bucket sums $`R_0[a] \oplus R_1[b] \oplus R_2[(a+b) \bmod m]`$ or Triple sums $`R_0[a] \oplus R_1[b] \oplus R_2[c]`$, forming binary matrices $`A, B \in \mathbb{F}_2^{h \times n}`$. The full decoding system is:

```math
H_{\mathrm{pre}} Z = 0, \qquad P_{\mathrm{rx}} Z = Y, \qquad (A + \theta B) Z = 0.
```

### Two-Stage Binary Nullspace Lifting & Krylov Companion-Chain Solver

1. **Stage 1 (Pure Binary Inactivation Peeling + M4RI RREF):** Solving the binary equations $`H_{\mathrm{pre}} Z = 0`$ and $`P_{\mathrm{rx}} Z = Y`$ over $`\mathbb{F}_2`$ parameterizes all solutions as $`Z = Z_0 + G_{\mathrm{free}} u`$, where $`G_{\mathrm{free}} \in \mathbb{F}_2^{n \times f}`$ and $`f = \dim u \le h \lt 64`$ is required for unique recovery.
2. **Stage 2 (Recursive Singular-$`B'`$ + Krylov Companion Pencil over $`L`$):** Substituting $`Z = Z_0 + G_{\mathrm{free}} u`$ into $`(A + \theta B) Z = 0`$ gives the $`h \times f`$ binary matrix pencil

```math
(A' + \theta B') u = (A + \theta B) Z_0, \qquad A' = A G_{\mathrm{free}},\;\; B' = B G_{\mathrm{free}} \in \mathbb{F}_2^{h \times f}.
```

   Since $`f \le h \lt \deg(\mathrm{minpoly}_{\mathbb{F}_2}(\theta)) = 64`$, evaluating at $`\theta`$ preserves rank identically against $`\mathbb{F}_2[X]`$ ([Ch. 10 §10.2](10-serval-v2-formal-proofs.md#102-matrix-pencil-rank--pc6pc5-recovery-11-theorems)). Whenever $`B'`$ is column-rank-deficient, pick $`v \ne 0 \in \ker B'`$: if $`A' v = 0`$, the pencil fails rank; otherwise $`A' v`$ forms a constant pivot and recursion shrinks dimension. On the full-column-rank core $`B'`$, choosing left inverse $`C B' = I`$ produces $`(\theta I + T) u = C b`$ ($`T = C A'`$). Decomposing $`T`$ into Krylov companion chains $`v, T v, \dots, T^{\ell - 1} v`$ ($`\ell \le f \lt 64`$) reduces inversion to scalar polynomials $`p(X) = X^\ell + \sum_{i \lt \ell} a_i X^i`$, where $`p(\theta) \ne 0`$ unconditionally! Reverse chain substitution, recursive back-substitution, and full verification of all $`h`$ heavy checks complete recovery with at most $`2h - 2`$ $`\theta`$-shifts ($`\le 94`$ for `BLOCK_PC`, $`\le 62`$ for `BLOCK_P32`).

### `BLOCK_P32` Grounded Spanning-Forest Precode & Experimental S-5 Profiles

- **`BLOCK_P32` ($`h = 32`$):** Builds an invertible precode $`H_C`$ on $`[0, n - 33]`$ by grounding degree-1 checks, connecting degree-2 check edges, and completing a spanning forest with higher-degree columns projected onto ungrounded components, yielding the fast systematic transform $`D = G P Q(Z_L + T_{\mathrm{toe}} Z_J)`$ ($`8 \times 8`$ invertible binary blocks $`G`$, permutation $`P`$, lag-8 XOR $`Q`$, binary Toeplitz $`T_{\mathrm{toe}}`$, final 32 coordinates $`J`$).
- **Experimental S-5 Profiles (opt-in, disabled by default):**
  - `101` (`CAUCHY_SMALL`): $`64 \le K \le 256`$, $`\mathbb{F}_{2^{16}}`$, $`P_r = \bigoplus_{i \lt K} D_i / (r \oplus i)`$, MDS for $`K \le r \lt 2^{16}`$.
  - `102` (`B32_HEAVY`): $`K \in \{1024, 4096\}`$, $`n = K + 32`$, 32 dense binary-pencil checks over $`L`$, circular binary repair bands of width $`104`$ or $`224`$ (rank-dependent).
  - `103` (`CAUCHY32_EXACT`): $`64 \le K \le 4096`$, $`\mathbb{F}_{2^{32}}`$, same Cauchy law, MDS for $`K \le r \lt 2^{32}`$.

---

[← Ch. 8: Calibration, Bounds & Refs](08-calibration-references-and-map.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 10: Serval v2 Lean 4 Proofs →](10-serval-v2-formal-proofs.md)
