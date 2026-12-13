# Chapter 7: Mode 2 — Zero-Delay Causal Sliding-Window Coding

[← Ch 6: Adjoint & Fiber Quotients](06-mode1-adjoint-and-fiber-interpolation.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch 8: Calibration, Bounds & Refs →](08-calibration-references-and-map.md)

> [!NOTE]
> **What you'll learn in this chapter:** How Mode 2 protects real-time packet streams up to `W = 16,384` with zero block-buffering delay by factoring masked Cauchy sums through unshifted `GF(2⁸)`-twiddle chunk IFFTs and single-read 16-repair micro-coset folds, and how the three-stage progressive causal decoder combines two-sided coset-compressed burst inversion, global rolling survivor polynomials, and hot/cold active-state partitioning.

---

## 5. Mode 2: Zero-Delay Causal Sliding-Window Coding

### 5.1 The Causal Cauchy Parity Model

Mode 2 protects a stream `D_0, D_1, ...` (consecutive sequence numbers, bounded by `2^64 - 33`) over a causal window `[W_start, W_end)` of width at most `W <= 16,384`. The sender may emit a repair immediately after any source packet; there is no block-buffering delay. For consistent covering equations with coefficient matrix `A`, all missing symbols are uniquely determined exactly when `A` has full column rank for unrestricted symbols, or when $`\ker A \cap U = \{0\}`$ for inputs restricted to a subspace `U`. The decoder may require additional repairs. Sequence numbers map cyclically into the 15-dimensional subspace $`V_{15} \subset \mathbb{F}_{2^{16}}`$ through the 15-bit *index* (bit 15 of the index is zero; this is not a statement about bit 15 of the field element — for example index 512 maps to $`\omega_{512} = \mathtt{0xBC00}`$):

```math
y(\mathrm{seq}) = \omega_{\mathrm{seq} \bmod 2^{15}} \in V_{15} .
```

Since $`W \le 16{,}384 < 32{,}768 = \lvert V_{15} \rvert`$, the source coordinates in any window are pairwise distinct. Encoder-generated repair coordinates lie outside `V_15` (repair indices below `2^16` for the `GF(2^16)` parity field and below `2^24` for `GF(2^32)`); an externally supplied repair may use an index whose element `x_r` lies in `V_15` provided `x_r` avoids every source coordinate it covers. A repair at coordinate `x_r` covering `[L_r, U_r)` is

```math
P_r = \bigoplus_{j = L_r}^{U_r - 1} \frac{D_j}{x_r \oplus y(j)} .
```

Repairs carry `n_p ceil(S / n_p)` bytes, where `n_p = 2` half-planes for the `GF(2^16)` parity field and `n_p = 4` quarter-planes for `GF(2^32)`; source packets carry exactly `S` bytes. At each lane, the `n_p` plane bytes jointly form one parity-field symbol. Known padding can restrict its possible values; the recovery statements below are for unrestricted field symbols. (The repair header and its validation rules are specified in [code_math.md §5.1](../../code_math.md#51-wire-format-and-validation).)

### 5.2 Theorem 5.1: Origin-Translated Subspace-Cauchy Chunk Factorization

Direct accumulation over `W = 16,384` sources costs `O(W)` vector multiplies per repair. Mode 2 instead groups sources into dyadically aligned chunks of size `G = 2^g in [16, 256]` whose *unshifted* transforms use only `GF(2^8)` twiddles (0.50 base multiplies per byte per stage on every decoupled byte plane), while the plane groups represent elements of the configured parity field.

**Theorem 5.1 (Origin-Translated Subspace-Cauchy Factorization).** *Let $`[\beta_0, \beta_0 + G)`$ be an aligned chunk ($`G \mid \beta_0`$) that does not cross a multiple of `2^15`, so $`y(\beta_0 + t) = o \oplus \omega_t`$ with $`o = \omega_{\beta_0 \bmod 2^{15}}`$ for `0 <= t < G`. Let $`\tilde D`$ be the inverse transform of $`(D_{\beta_0}, \dots, D_{\beta_0 + G - 1})`$ on `V_g` at shift `0` (all twiddles in `GF(2^8)` for `G <= 256`). For every parity coordinate $`x_r \notin o \oplus V_g`$, with $`Z = x_r \oplus o`$,*

```math
\bigoplus_{t=0}^{G-1} \frac{D_{\beta_0 + t}}{x_r \oplus y(\beta_0 + t)} = \bigoplus_{t=0}^{G-1} \frac{D_{\beta_0 + t}}{Z \oplus \omega_t} = \frac{\tilde D(Z)}{s_g(Z)} .
```

*No derivative, coefficient reversal, or extra scaling constant is needed.*

**Proof.** $`\tilde D`$ is the unique polynomial of degree `< G` with $`\tilde D(\omega_t) = D_{\beta_0 + t}`$, and $`s_g = \prod_{z \in V_g}(x \oplus z)`$ has $`s'_g \equiv 1`$. Lagrange interpolation over `V_g` gives $`\tilde D(Z) = s_g(Z) \bigoplus_t D_{\beta_0 + t} / (Z \oplus \omega_t)`$, and $`Z \notin V_g`$ gives `s_g(Z) != 0`. ■

**Why chunks have `G >= 16`.** Repairs are emitted in aligned micro-cosets $`\gamma_m \oplus V_p`$ of size `B_p = 2^p = 16`, so $`x_r = \gamma_m \oplus \omega_q`$ (`0 <= q < 16`) and $`Z_q = h \oplus \omega_q`$ with $`h = \gamma_m \oplus o`$. Then

```math
s_g(Z_q) = s_g(h) \oplus s_g(\omega_q).
```

- If `g >= p`, every $`\omega_q \in V_4 \subseteq V_g`$ gives $`s_g(\omega_q) = 0`$, so `s_g(Z_q) = s_g(h) != 0` is the same for all 16 parities.
- If `g < p`, $`s_g(\omega_q)`$ takes `2^(p-g)` distinct values (including `0`), so for a disjoint coset the 16 denominators are nonzero but not shared. Chunks are therefore committed only for `G >= 16`, aligned to the 16-packet grid (larger chunks are unions of aligned 16-packet chunks), so at most 15 packets at each window edge are accumulated directly; this preserves zero-delay emission without splitting denominators.

### 5.3 Theorem 5.2: The Single-Read Weighted Fold

Folding a committed 256-chunk down to 16 parities with four upper sub-coset stages (`256 -> 128 -> 64 -> 32 -> 16`) moves `3(128 + 64 + 32 + 16) = 720` logical rows per chunk (752 if a separate `s_g(h)^-1` scale reads and writes the 16 output rows). Factoring out the upper novel-basis constants replaces all of this with one weighted read.

**Theorem 5.2 (Single-read weighted fold).** *Let a chunk of size `G = 2^g` (`4 <= g <= 8`) have unshifted coefficients `d_0, ..., d_(G-1)` and coset shift $`h = \gamma_m \oplus o`$. Since $`s_i(h \oplus \omega_u) = s_i(h)`$ for every `i >= 4` and `u < 16`, $`\bar{X}_{16t+j}(h \oplus \omega_u) = \bar{X}_j(h \oplus \omega_u) \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}}`$, and*

```math
\lambda_t = s_g(h)^{-1} \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}} \quad (0 \le t < G/16), \qquad p_j = \bigoplus_{t=0}^{G/16 - 1} \lambda_t\, d_{16t + j} \quad (0 \le j < 16),
```

*after which one 16-point forward transform of `p` at shift `h` is added into the coset's accumulator.*

**Proof.** With `k = 16t + j`, $`\tilde D(h \oplus \omega_u) / s_g(h) = \bigoplus_{j} \bar{X}_j(h \oplus \omega_u) \bigoplus_t \lambda_t d_{16t+j} = \bigoplus_j p_j \bar{X}_j(h \oplus \omega_u)`$, which is the forward transform of `p` at shift `h`, evaluated at `u`. ■

- **Traffic.** In the upper-fold row model at `G = 256` the fold moves 272 instead of 720 rows per chunk (2.65x); at `W = 16,384` with `S = 1408` B that saves about 38.5 MiB per rebuild of the 64 chunks.
- **Flat chunks versus a dyadic ramp.** A Bentley–Saxe ramp ([Bentley & Saxe, 1980](08-calibration-references-and-map.md#ref-bs1980)) re-transforms arriving packets through `16 -> 32 -> ... -> 1024`. In the benchmarked ramp, sibling merges above `G = 256` recompute a fresh inverse transform because the shifted right half needs translation; that is the benchmarked implementation's choice, not a mathematical lower bound. The flat schedule runs one size-256 transform per chunk. Experiment 5 (§6.1) measured the flat schedule faster on throughput and on every tail-latency statistic it recorded.

**Worked example (Theorems 5.1–5.2, `G = 32`, `B_p = 16`, $`\gamma = v_{15} = \mathtt{0x8400}`$).** Take the chunk `[0, 32)` with byte values `D_t = (37t + 11) mod 256` and parity anchor $`\gamma = \omega_{\mathtt{0x8000}} = \mathtt{0x8400}`$.

1. The unshifted inverse transform on `V_5` uses `GF(2^8)` twiddles, so all 32 coefficients of $`\tilde D`$ are bytes.
2. In `GF(2^16)`: `s_4(0x8400) = 0x0CC2` and `s_5(0x8400) = 0x5C19`, so $`\lambda_0 = \mathtt{0x5C19}^{-1} = \mathtt{0xDE3A}`$ and $`\lambda_1 = \lambda_0\, s_4(h) = \mathtt{0x12A0}`$.
3. Folding $`p_j = \lambda_0 \tilde D_j \oplus \lambda_1 \tilde D_{16+j}`$ and transforming at shift `0x8400` gives `P[0] = 0x20B4` and `P[1] = 0xD9BC`, matching the direct sum $`\bigoplus_{t} D_t / ((\mathtt{0x8400} \oplus \omega_q) \oplus \omega_t)`$ in all 16 slots.

#### 5.3.1 Polynomial-Domain Super-Block Pacing, Deferred Straddling-Front Cancellation, and Terminal Singleton Folding

Three linearity identities over characteristic 2 smooth single-thread sliding-window repair tail latency while preserving the exact wire equations of §5.1:

1. **Zero-Extra-FFT `V_4` Polynomial-Domain Super-Block Accumulation:** Partition an aligned super-block of size `B = 2^b <= 256` ($`16 \mid B`$, origin `o_B in V_15`) into `B / 16 <= 16` aligned 16-row leaves indexed by $`u \in \{0, \dots, B/16 - 1\}`$, where leaf `u` stores its shifted `GF(2^8)`-twiddle inverse transform $`\tilde{D}_u(X)`$ ($`\deg \tilde{D}_u \lt 16`$) at local offset $`\omega_{16 u} \in V_b`$ relative to `o_B`. For any parity micro-coset $`\gamma \oplus V_4`$ with shifted super-block offset $`h_B := \gamma \oplus o_B \notin V_b`$, the vanishing polynomial of $`\omega_{16 u} \oplus V_4`$ is $`s_4(Z \oplus \omega_{16 u}) = s_4(Z) \oplus s_4(\omega_{16 u})`$ (unit derivative, constant on $`h_B \oplus V_4`$ since $`s_4(\omega_q) = 0`$), so leaf `u` contributes $`\lambda_u\, \tilde{D}_u(h_B \oplus \omega_q)`$ with $`\lambda_u := \big(s_4(h_B) \oplus s_4(\omega_{16 u})\big)^{-1} \neq 0`$. By linearity of the 16-point shifted additive transform $`\mathrm{FFT}_{16, h_B}`$, any subset $`U \subseteq \{0, \dots, B/16 - 1\}`$ of leaves obeys

```math
\bigoplus_{u \in U} \mathrm{FFT}_{16, h_B}\!\big(\lambda_u\, \tilde{D}_u\big) \;=\; \mathrm{FFT}_{16, h_B}\!\left(\bigoplus_{u \in U} \lambda_u\, \tilde{D}_u\right).
```

   Pacing a super-block incrementally across several repair emissions therefore accumulates the degree-`< 16` polynomial $`P_B(X) := \bigoplus_{u \in U} \lambda_u \tilde{D}_u(X)`$ directly in the `V_4` novel basis and defers the **single** 16-point additive transform $`\mathrm{FFT}_{16, h_B}(P_B)`$ until each uninterrupted accumulated run flushes (one forward transform for a continuously accumulated super-block), eliminating intermediate per-step forward transforms within each run. Likewise, aligning consecutive 16-row leaves on small windows (`16 <= W <= 128`) to the encoder ring-contiguous super-block span $`B = \min(256, C_{\mathrm{enc}}) = 2^{\lceil \log_2 W \rceil}`$ (where $`C_{\mathrm{enc}} = 2^{\lceil \log_2 W \rceil}`$ is the encoder source-ring capacity) fuses multiple adjacent leaves into one shared 16-point transform at shift `h_B`.
2. **Characteristic-2 Deferred Straddling-Front Cancellation:** When window advancement `w_start` enters an aligned 16-row front chunk `[b_pf, b_pf + 16)` (`b_pf < w_start < b_pf + 16`) whose contribution is still resident in the active coset bank covering committed range `[b_pf, c_hi)` (`b_pf + 16 <= c_hi <= w_end`), characteristic-2 self-cancellation ($`A \oplus A = 0`$) gives the exact partition identity

```math
\bigoplus_{j = w_{\mathrm{start}}}^{w_{\mathrm{end}} - 1} \frac{D_j}{x_r \oplus y(j)}
\;=\;
\left(\bigoplus_{j = b_{\mathrm{pf}}}^{c_{\mathrm{hi}} - 1} \frac{D_j}{x_r \oplus y(j)}\right)
\;\oplus\;
\left(\bigoplus_{j = b_{\mathrm{pf}}}^{w_{\mathrm{start}} - 1} \frac{D_j}{x_r \oplus y(j)}\right)
\;\oplus\;
\left(\bigoplus_{j = c_{\mathrm{hi}}}^{w_{\mathrm{end}} - 1} \frac{D_j}{x_r \oplus y(j)}\right).
```

   Because the first term is already held in the active bank, accumulating the `<= 15` expired prefix packets `[b_pf, w_start)` directly alongside the `<= 15` uncommitted right-tail packets `[c_hi, w_end)` cancels the expired prefix algebraically in one direct Cauchy pass and permits postponing physical removal of the straddling chunk from the bank until subsequent bank synchronization.
3. **Terminal-Slot Direct Singleton Folding and Right-Leaf Deferral:** On the final (16th) slot of a valid bank's last remaining coset about to rotate out of service, an eligible aligned untransformed right-frontier delta ($`\Delta \in \{16, 32\}`$) can be accumulated directly into that single target coordinate `x_15` via one $`1 \times \Delta`$ direct Cauchy product rather than transforming and folding all 16 coset slots only to discard 15 of them. Symmetrically, when a single untransformed 16-row right-frontier leaf arrives on an eligible busy singleton emission slot, leaving it untransformed and including it in the direct tail pass defers its coset fold, permitting compatible consecutive arriving leaves in the same aligned super-block to fuse into one shared 16-point transform.

### 5.4 Keyed Parity Cosets and the 8×8 F4 Syzygy

Source indices occupy `[0, 2^15)` (mapping into `V_15`) and encoder-generated parity micro-cosets lie in the disjoint upper half, which guarantees `x_r != y(seq)` and `s_g(h) != 0`. The `GF(2^16)` parity field is the default for every window size; `GF(2^32)` is an explicit option.

- **`GF(2^16)` parities (two half-planes).** The 2,048 disjoint cosets of `V_4` inside $`v_{15} \oplus V_{15}`$ are visited by a keyed odd-stride permutation,

```math
\gamma_m = v_{15} \oplus \omega_{16\, ((k_{\mathrm{odd}}\, m + k_{\mathrm{off}}) \bmod 2048)}, \qquad k_{\mathrm{odd}} \text{ odd},
```

  so coordinates repeat only after 2,048 anchors, i.e. 32,768 parity coordinates.
- **`GF(2^32)` parities (four quarter-planes).** 524,288 disjoint cosets of `V_4` inside $`v_{23} \oplus V_{23}`$ (period 8,388,608 coordinates), while chunk transforms still use `GF(2^8)` twiddles.

**Why a keyed permutation.** With random hashing into the 2,048 anchors, a birthday collision appears after about $`\sqrt{2048} \approx 45`$ batches; reusing a coordinate duplicates a row whenever the support also matches. Any odd-stride permutation — keyed or not, e.g. `k_odd = 1`, `k_off = 0` — is collision-free within one period; keying is a design choice. Experiment 1 (13.8 million trials) compared the chosen permutation with random hashing:

- **Continuous windows** (900,000 staircases at `B_p = 1` and 900,000 at `B_p = 16`, both fields evaluated on each): at `B_p = 16` the `GF(2^16)` code stalled at exactly +0 extra repairs in `16 / 900,000` cases (`1.78 x 10^-5`), never with one additional covering repair, and the `GF(2^32)` code never stalled at +0.
- **Staggered multi-burst windows** (2.7 million trials per micro-coset size and field, over `W in {256, 1024, 4096}`, losses of `5`, 15, and 30 percent, bursts `E in {16, 64, 128}`):

| `B_p` | `GF(2^16)`, keyed, +0 | `GF(2^16)`, keyed, +1 covering | `GF(2^32)`, keyed, +0 | `GF(2^32)`, keyed, +1 covering | `GF(2^16)`, random hash, +0 (`E = 128`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.89 x 10^-5` (51) | 0 | 0 | 0 | `3.27 x 10^-2` |
| 4 | `2.70 x 10^-5` (73) | 0 | `3.70 x 10^-7` (1) | 0 | `1.20 x 10^-2` |
| 8 | `2.37 x 10^-5` (64) | 0 | `3.70 x 10^-7` (1) | 0 | `7.07 x 10^-3` |
| **16 (default)** | **`2.11 x 10^-5` (57)** | **0** | **0** | **0** | `3.89 x 10^-3` |

At `B_p = 16` one additional *ordinary* (tail-causal, not covering) repair still left `41 / 2,700,000` stalls.

**The 8×8 field-independent syzygy.** The two `GF(2^32)` stalls at `B_p in {4, 8}` are explained by an `8 x 8` masked staircase over two `V_2`-cosets whose determinant vanishes over *every* extension of `GF(2^8)` (rank `7` regardless of field size); the observed additional covering repair cleared it — a covering repair row `a` clears it exactly when `a * v != 0` for the null vector `v` below. A reproducible witness over `GF(2^8)` (invariant under embedding): erased sources `(2, 6, 9, 10, 11, 13, 14, 15)`, repairs at coordinates `128, ..., 131` covering all eight, and repairs at `144, ..., 147` covering the last six. The masked Cauchy matrix has rank exactly `7`, with right null vector `[0x81, 0x13, 0x7F, 0x43, 0x3C, 0x5C, 0x5D, 0x01]`.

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
    Comp -->|"No, all components exhausted without progress"| CSR["Final same-coordinate spanning-forest singleton extraction (and opt-in cycle check)"]
    CSR -->|"progress"| S3a
    CSR -->|"no progress"| Wait["No progress: await new information"]
```

- **Stages 1 and 2 (chunk cancellation).** An intact aligned chunk is cancelled from the covering repairs through Theorems 5.1 and 5.2. A damaged chunk qualifies when more than a third of its rows are known and a valid coset exists; its absent rows are zeroed and a fresh transform is computed. Previously computed chunk transforms may be reused and corrected for newly known rows directly. Ineligible chunks and unaligned edge fragments are cancelled directly.
- **Stage 3a (peeling).** An equation with one unknown is solved in `O(S)` by multiplying by $`(x_r \oplus y_e)`$; propagating the solution into `d` incident equations costs `O(dS)` plus discovery. Afterwards, duplicate equations with identical coordinate and support are retired in `O(1)` without payload comparison by default (or checked for residual consistency first when strict wire-consistency verification is enabled), and pairs with the same coordinate whose supports differ by an endpoint are subtracted to expose new degree-one equations (`O(m log m)` descriptor work plus up to `O(mS)` payload work per pass).
- **Stage 3b (closed-form burst solve, Theorem 5.3).** For a closed block of `E` unknowns `{y_b}` covered by at least `E` equations with distinct coordinates and identical support, select exactly `E` distinct repair rows `{x_a}` and set $`A(z) = \prod_{a} (z \oplus x_a)`$ and $`B(z) = \prod_b (z \oplus y_b)`$. Then by closed-form Cauchy inversion ([Schechter, 1959](08-calibration-references-and-map.md#ref-schechter1959)),

```math
D_b = r_{y_b} \bigoplus_{a=0}^{E-1} \frac{d_{x_a}\, R_a}{y_b \oplus x_a}, \qquad r_y = \frac{A(y)}{B'(y)}, \qquad d_x = \frac{B(x)}{A'(x)} .
```

  The direct product costs `E^2` payload multiply-accumulates and `E^2` reciprocal entries (1,048,576 at `E = 1024`). For larger bursts the rows and unknowns are grouped into occupied cosets of `V_4`, $`\mathcal{C}_m = \gamma_m \oplus V_4`$ and $`\tilde{\mathcal{C}}_c = \delta_c \oplus V_4`$ (each coset key obtained by clearing the low four bits of the coordinate *index*), and the product is compressed by globally shifted 16-point transforms.

**Theorem 5.3 (Two-sided coset-compressed Cauchy apply).** *Let $`a_m = s_4(\gamma_m)`$ and $`b_c = s_4(\delta_c)`$, where $`s_4(z) = z^{16} \oplus z`$, $`\ker s_4 = V_4`$, $`s'_4 \equiv 1`$. For each occupied repair coset $`\mathcal{C}_m`$ let $`W_m[q] = d_{\gamma_m \oplus \omega_q} R_{\gamma_m \oplus \omega_q}`$ on present slots and `0` on absent ones, and let `C_m[0..15]` be its inverse transform at shift $`\gamma_m`$ (global novel basis).*

1. *(Compression.) If `a_m != b_c` for all `(m, c)`, then*

```math
\bigoplus_{a=0}^{E-1} \frac{d_{x_a} R_a}{(\delta_c \oplus \omega_u) \oplus x_a} = \mathrm{FFT}_{16,\ \text{shift } \delta_c}\!\left[ \Big( \bigoplus_{m} \frac{C_{m, j}}{b_c \oplus a_m} \Big)_{j = 0}^{15} \right]_u .
```

   *The middle step is one `K_y x K_x` Cauchy product over all 16 channels: `16 K_x K_y` payload multiply-accumulates and `K_x K_y` reciprocal entries. With full cosets on both sides (`K_x = K_y = E/16`) that is `1/16` of the direct payload work and `1/256` of its reciprocal entries. The guard is necessary: a coset key can coincide with an erased source's key while every point denominator is valid, e.g. $`(\omega_3 \oplus \omega_4)^{-1} = \mathtt{0x0D}`$ exists although $`s_4(\omega_3) = s_4(\omega_4) = 0`$; in that case the compressed solver zeroes the colliding quotient term and resolves each shared-coset contribution via the pure-XOR shared-coset formal derivative (§5.5.1), falling back to direct evaluation only when the compressed solver is bypassed.*
2. *(Full-coset scale absorption.) When both sides consist of full cosets, `A(z) = F_A(s_4(z))` and `B(z) = F_B(s_4(z))` are polynomials of degree `E/16` in `s_4(z)`, and the scales `r_c = F_A(b_c) / F'_B(b_c)` and `d_m = F_B(a_m) / F'_A(a_m)` fold into $`H_{c, m} = r_c d_m / (b_c \oplus a_m)`$, eliminating all `2E` payload scaling passes.*
3. *(Flag isomorphism.) For `0 <= r <= 28`, `s_4(V_(4+r)) = V_r` exactly, and $`V_{4+r} / V_4 \cong V_r`$; e.g. `s_4(V_15) = V_11`, of size 2,048. Individual basis images can differ across seams (`s_4(v_8) = 0x4F != v_4 = 0xAE`), but the subspace images are exact.*

**Proof.** On $`\mathcal{C}_m`$ the vanishing polynomial is $`L_m(z) = s_4(z) \oplus a_m`$ with $`L'_m \equiv 1`$, so the interpolant $`Q_m(z) = L_m(z) \bigoplus_q W_m[q] / (z \oplus \gamma_m \oplus \omega_q)`$ has global coefficients `C_m`. At $`z = \delta_c \oplus \omega_u`$, $`L_m(z) = b_c \oplus a_m \ne 0`$, hence $`\bigoplus_q W_m[q] / (z \oplus \gamma_m \oplus \omega_q) = Q_m(z) / (b_c \oplus a_m)`$; summing over `m` and moving the linear shifted transform outside the sum gives (1). For (2), `A'(z) = F'_A(s_4(z)) s'_4(z) = F'_A(s_4(z))` is constant on each full coset. For (3), $`s_r \circ s_4 = s_{r+4}`$ gives `s_4(V_(4+r)) subseteq V_r`, and $`\ker s_4 = V_4`$ gives $`\dim s_4(V_{4+r}) = r`$. ■

- **Stage 3c (masked systems).**
  - *Common-support wait.* After scanning a component, if it has identical full support and distinct coordinates but only `m < E` equations, the decision (constant time once the scan is done) skips elimination and moves to the next component; another component can still recover packets in the same call.
  - *Bounded pivoted elimination.* Staggered windows create structural zeros outside `[L_r, U_r)`, and a masked Cauchy matrix can then be rank-deficient even with distinct coordinates and a perfect Hall matching. The initial matrix has these structural zeros, and pivoted Gauss–Jordan elimination, bounded to `min(C_ring, 1024)` unknowns (where `C_ring` is the history-ring capacity of §5.6, e.g. 512 at `W = 256, h = 2`; persistent tableau up to `min(W, C_ring, 512)`, ephemeral elimination up to `min(C_ring, 1024)`), tracks the fill-in it creates; and interior Hall scans emit determined interior and prefix unknowns mid-burst. A component that makes no progress yields to the next one (a bounded pass need not establish full rank).
  - *Multi-block Schur complement.* For a component wider than the elimination bound that contains maximal unmasked dense Cauchy blocks `C_BB` with mutually non-interfering private column subsets fitting the residual bounds, eliminate them in closed form through `S = D - C_AB C_BB^-1 C_BA` without forming an `O(E^2)` dense matrix.
  - *Same-coordinate spanning forest and opt-in cycle check.* When all components are exhausted without progress, equations sharing a coordinate `x_r` (their interval differences carry the exact factor $`1/(x_r \oplus y)`$) form a spanning forest over the compressed interval endpoints. Every exact one-gap tree-path singleton is extracted (with fail-closed zero-padding verification) and fed back to peeling; when strict wire-consistency verification is enabled, every fundamental cycle is also checked against a one-row buffer and contradictory cycles are rejected.
  - *Transactions and integrity.* Each component's operations are logged reversibly, and evicted state is copied before reuse. Structural header and window bounds, zero payload on empty-window repairs, and zero padding at byte offsets `[S, n_p ceil(S/n_p))` on recovered sources are **always** checked fail-closed before commit. Beyond those structural checks, the decoder **trusts the authenticated transport layer by default**: redundant repairs whose entire window is already known, duplicate retained source packets, duplicate active repairs, and overdetermined newly-zero-degree or linearly-dependent equations are discarded in `O(1)` without `O(W)` payload re-verification. Applications running over unauthenticated links or performing diagnostics can explicitly opt in to strict algebraic wire-consistency verification (prospective when toggled mid-stream), which checks every retained duplicate source, redundant all-known repair, duplicate active repair, newly-zero-degree or dependent residual, and fundamental same-coordinate cycle before committing.

**Worked example (rank deficiency despite a Hall matching, `W = 16`).** Sources `(0, 1, 2) |-> y = (0x00, 0x01, 0xBC)` carry `D = (0x01, 0x02, 0x03)`. Four externally supplied repairs at coordinates `(128, 132, 160, 185) |-> x = (0x84, 0xD8, 0xDE, 0x7D)` cover `[0, 2)`, `[0, 3)`, `[1, 3)`, `[1, 3)`, giving right-hand sides `(0x70, 0x42, 0x3C, 0x21)`. Over `GF(2^8)` (and identically after embedding), the first three equations form

```math
M_{\mathrm{sing}} = \begin{pmatrix} \mathtt{0x96} & \mathtt{0x73} & \mathtt{0x00} \\ \mathtt{0x94} & \mathtt{0x8B} & \mathtt{0x49} \\ \mathtt{0x00} & \mathtt{0x6B} & \mathtt{0xAF} \end{pmatrix}, \qquad \det M_{\mathrm{sing}} = \mathtt{0x00}, \qquad \det \begin{pmatrix} \mathtt{0x96} & \mathtt{0x73} \\ \mathtt{0x94} & \mathtt{0x8B} \end{pmatrix} = \mathtt{0x11} \ne 0 .
```

The coordinates are distinct and a Hall matching exists, yet the rank is `2` and no unknown is determined. The fourth repair (coordinate 185, $`\omega_{185} = \mathtt{0x7D}`$, support `[1, 3)`) replaces row 3 by `(0x00, 0xA1, 0x28)`; then $`\det M_{\mathrm{full}} = \mathtt{0xE3} \ne 0`$ and `D` is recovered exactly.

#### 5.5.1 Quotiented Log-Domain Burst Weights, Three-Route Burst Solving, and Global Rolling Survivor Polynomials

Three algebraic upgrades accelerate large-burst and large-window Mode 2 decoding while preserving the exact v1 wire equations:

1. **`s_4`-Quotiented Log-Domain FWHT Burst Weights (`E > 1,024` in `GF(2^16)`):** In Cantor's basis over `GF(2^16)`, `s_4(Z)` is monic of degree 16 with `s'_4(0) = 1`, so for any full `V_4`-coset $`u \oplus V_4`$, $`\prod_{v \in V_4} (Z \oplus u \oplus v) = s_4(Z) \oplus s_4(u)`$, and for $`Z \in u \oplus V_4`$, $`\prod_{v \in V_4 \setminus \{0\}} v = s'_4(0) = 1 \implies \log_g(1) = 0`$. Decomposing `X` and `Y` into full `V_4`-cosets plus small boundary remainders `rem_X, rem_Y` (gated on $`\lvert\mathrm{rem}_X\rvert, \lvert\mathrm{rem}_Y\rvert \le 96`$ and $`(\lvert\mathrm{rem}_X\rvert + \lvert\mathrm{rem}_Y\rvert) E \le 262{,}144`$) reduces `log_g A(y_b), log_g B'(y_b), log_g B(x_a), log_g A'(x_a)` to two 4,096-point XOR convolutions $`\pmod{65{,}535}`$ with the pre-scaled kernel $`K_{s_4}[0] = 0`$, $`K_{s_4}[d] = 16 \cdot \log_g s_4(\omega_{16 d}) \pmod{65{,}535}`$ (absorbing the inverse-FWHT factor via $`4{,}096 \cdot 16 = 65{,}536 \equiv 1 \pmod{65{,}535}`$), plus $`O\big((\lvert\mathrm{rem}_X\rvert + \lvert\mathrm{rem}_Y\rvert) E\big)`$ direct remainder sums (falling back to two sequential 65,536-point FWHT passes when the remainder bounds are exceeded).
2. **Three-Route Accelerated Stage-3b Burst Solver** (combining an adaptive compressed quotient route with two conditionally sub-quadratic transform routes):
   - *Route 1 (Adaptive `V_b`-Coset Compression + Pure-XOR Shared-Coset Derivative):* Generalizes Theorem 5.3 from `b = 4` to occupancy-selected `b in [4, 14]` in `GF(2^16)` (`b in [4, 13]` in `GF(2^32)`) under a bounded scratch guardrail, executing a dense $`\Theta(2^b K_x K_y)`$ quotient Cauchy product across the `2^b` channels (with direct quadratic fallback on tiny or bypassed instances). When an erased source `y_j` and repair subset `X_u` share a coset $`u \oplus V_b`$, the coset interpolant $`F_u(X) = s_b(X \oplus u) \bigoplus_{x_a \in X_u} \frac{d_{x_a} R_a}{X \oplus x_a}`$ vanishes at $`y_j \in (u \oplus V_b) \setminus X_u`$ with $`s'_b(y_j \oplus u) = 1`$; differentiating both sides resolves the removable singularity directly via the zero-multiply novel-basis formal derivative (§3.3):

```math
\bigoplus_{x_a \in X_u} \frac{d_{x_a} R_a}{y_j \oplus x_a} = F'_u(y_j), \qquad c'_h = \bigoplus_{\substack{0 \le r \lt b \\ h_r = 0}} c_{h + 2^r}.
```

   - *Route 2 (`s_4`-Quotient Sparse Payload Tree + `s_4`-Factored `GF(2^32)` Weights):* Requires disjoint `V_4`-coset images (`a_m != b_c` for all `(m, c)`, i.e., zero shared `V_4`-cosets) so every quotient denominator $`b_c \oplus a_m`$ is nonzero. Under that precondition, evaluates the `K_y4 x K_x4` quotient Cauchy transform across all 16 novel-basis channels simultaneously in `O(K_x4 log^2 K_x4 + N_y log N_y)` (tree build/merge on `K_x4` repair cosets plus length-`N_y` target-grid forward transform, eliding the root spectrum transform when the target `s_4`-block starts at shift `0` within the source grid), paired with conditional `s_4`-factored partial-coset weights over `GF(2^32)` (when each side has at least 16 full cosets and at most 64 remainder points).
   - *Route 3 (`GF(2^16)` Factored $`V_{15} = V_8(\mathbb{F}_{2^{16}}) \times V_7(\mathbb{F}_{2^8})`$ Transform):* Requires all repair coordinates to lie in the canonical upper parity half $`v_{15} \oplus V_{15}`$ (guaranteeing $`a_m \in v_7 \oplus V_7`$ disjoint from `b_c in V_7`). By Theorem 2.1, $`s_8(\mathbb{F}_{2^{16}}) = \mathbb{F}_{2^8}`$ maps the source domain `V_15` (`[0, 32,768)`) onto `V_7` (`[0, 128)`) and $`v_{15} \oplus V_{15}`$ (`[32,768, 65,536)`) onto $`v_7 \oplus V_7`$ (`[128, 256)`) with $`s_7(v_7) = s_7(\omega_{128}) = 1`$. Applying Theorem 5.3 at `V_8` produces 256 novel-basis channels whose quotient Cauchy sum $`\bigoplus_m C_{m, j} / (b_c \oplus a_m)`$ (`b_c in V_7`, $`a_m \in v_7 \oplus V_7`$) equals the evaluation on `V_7` of the degree-`< 128` interpolant of $`C_{\cdot, j}`$ on $`v_7 \oplus V_7`$ (zero-extended on unoccupied repair cosets, since $`s_7(b_c \oplus v_7) = s_7(b_c) \oplus 1 = 1`$). Large `GF(2^16)` bursts therefore factor the entire 32,768-point transform into 256-point `GF(2^16)` leaf inverse transforms, 128-point pure-`GF(2^8)` inverse and forward transforms, and 256-point `GF(2^16)` forward transforms.
3. **Global Rolling 16-Row Survivor Polynomial $`Q_\gamma(X)`$:** For large windows (`W >= 1,024`) at moderate packet sizes, replacing per-chunk transform caches with `M` global rolling 16-row banks stores each intact 16-row leaf $`\ell`$ directly in-place in the source history ring as its global-coordinate novel-basis interpolant $`P_\ell(X)`$ on $`u_\ell \oplus V_4`$, and also folds eligible **damaged** interior 16-row leaves (`>= 6` of 16 rows known, absent rows zeroed in scratch and incrementally updated via delta folds as missing packets arrive). Excluding any leaf with $`s_4(u_\ell) = s_4(\gamma)`$ (which is routed to direct Cauchy cancellation so $`s_4(\gamma) \oplus s_4(u_\ell) \neq 0`$ holds unconditionally), the active bank folds every eligible leaf $`\ell \in \mathcal{L}_\gamma`$ by upcoming parity coset anchor $`\gamma`$:

```math
Q_\gamma(X) := \bigoplus_{\ell \in \mathcal{L}_\gamma} \frac{P_\ell(X)}{s_4(\gamma) \oplus s_4(u_\ell)} \qquad (\deg Q_\gamma \lt 16).
```

   By Theorem 5.3, cancelling every folded leaf $`\ell \in \mathcal{L}_\gamma`$ for any repair at $`x_r \in \gamma \oplus V_4`$ reduces to a single 16-row novel-basis evaluation $`Q_\gamma(x_r)`$, while newly completed, incrementally updated, or evicted 16-row leaves reconcile in `O(W / 16)` bitset operations and remaining low-occupancy, edge, or `s_4`-colliding packets are cancelled directly.

#### 5.5.2 Bounded Active-State Partitioning, Exiting-Leaf Reversion, and Multi-Step Modular Stride Learning

Three structural invariants decouple steady-state causal decoding from worst-case window capacity without altering the wire equations or recovery semantics:

1. **Two-tier hot/cold active-state partitioning with lossless tableau promotion.** Although worst-case buffer sizing scales with the configured equation limit (`max(2W, 256)`) and persistent RREF column ceiling (`min(W, C_ring, 512)`), steady-state bursts typically keep at most a small frontier of active equations and unknowns simultaneously live. Partitioning the persistent equation payload planes and persistent RREF tableau into a compact contiguous hot prefix (capacity `H = 64` active equations and a `64 x 64` augmented $`[A \mid T]`$ persistent RREF tableau — up to 16 KiB in `GF(2^16)` or 32 KiB in `GF(2^32)`, capped by the configured row and column bounds) followed by a demand-paged cold tail preserves exact worst-case bounds while leaving cold pages untouched during normal operation:
   - *Priority slot reclamation with lazy watermark:* A monotonic fresh-slot watermark allocates indices `[0, H)` before ever addressing indices `>= H`, and two segregated free stacks recycle hot slots strictly ahead of cold slots so newly admitted equations steer back into `[0, H)` immediately after a transient overflow (existing cold equations remain at their assigned indices until retired, draining steady-state traffic back into the hot prefix).
   - *Lossless hot-to-cold tableau promotion:* Whenever an active component fits within `E <= H` unknowns, persistent RREF operates strictly inside the hot tableau. If a cached component with rank `r <= H` expands across the `E > H` threshold, its `r` active pivot rows, column metadata, and basis-equation identifiers are copied losslessly into the wider cold tableau (zero-padding the newly exposed trailing columns) without losing accumulated Gaussian-elimination work; every invalidation immediately re-binds to the hot prefix so an invalid tableau never addresses cold storage at stable exits. Components exceeding the persistent tableau ceiling bypass the cold persistent tableau altogether via ephemeral scratch elimination.
   - *Bounded transient scratch:* A single-repair ingestion starting with strictly fewer than `H` active equations can hold at most `H` live equations in total (hence at most `H` recoveries by the rank bound, at least one free hot slot requiring zero equation-reuse backups, and at most `3H` reversible transaction-log entries); likewise a single-source ingestion with at most `H` active equations bounds its recovery and peeling queues to `H`. Both paths cap their initial Stage-3 unknown-index array at 128 entries, rewinding and retrying at full ring capacity `C_ring` if the active span contains `>= 128` unknowns while preserving exact transactional rollback semantics.
2. **Cache-bounded exiting-leaf reversion.** Under the global rolling survivor polynomial $`Q_\gamma(X)`$ (§5.5.1), intact 16-row leaves reside in-place in the history ring in shifted-IFFT form. When the history-ring byte footprint exceeds private L2 cache (`> 1` MiB) yet remains within a per-core L3 slice (`<= 4` MiB), reverting an exiting intact leaf (whose sequence base has fallen behind the active window start and which is no longer held by any predicted future coset bank) back to raw byte form immediately after its final eviction fold executes the 16-point forward transform while all 16 rows remain L1d-hot, avoiding cold cache misses when the ring later wraps.
3. **Multi-step modular coset-stride learning under skipped windows.** In keyed parity-coset schedules (§5.4), consecutive anchored parity cosets advance by a fixed odd modular stride $`d \pmod{2^s}`$ (`s = 11` in `GF(2^16)`, `s = 19` in `GF(2^32)`). When `k - 1` intermediate parity cosets are skipped (for example, all-known zero-unknown windows or dropped repairs), the observed modular gap between anchored cosets is $`\Delta \equiv k d \pmod{2^s}`$. Once an odd candidate stride `d` has been observed, matching $`\Delta \equiv k d \pmod{2^s}`$ over $`k \in \{2, \dots, 8\}`$ whenever `d` has already been confirmed by a prior single-step transition (or whenever $`\Delta`$ is even and therefore cannot represent a fresh odd stride) preserves `d` and divides the window-advance difference $`(W_{\mathrm{end}} - W_{\mathrm{end,prev}}) / k`$ before updating the exponential moving average of per-coset window advance; strictly regressing out-of-order arrivals ($`W_{\mathrm{end}} < W_{\mathrm{end,prev}}`$) are ignored for stride, anchor, and EMA updates so delayed packets never distort lookahead estimates.

### 5.6 Memory and Deterministic Replay

- **Memory.** The decoder keeps a source history ring of $`\mathrm{next\_pow2}(\mathrm{clamp}(hW, 256, 65536))`$ slots (`h` windows of history, default `h = 2`), a store of retained equations whose default capacity is `max(2W, 256)` (a positive override `c` gives `max(16, c)`, with valid overrides up to 65,536), chunk transform caches, and a bounded scratch arena sized for the larger of the chunk-cancellation and Stage-3 peaks plus the transaction logs. Every buffer is a function of the configuration, independent of the stream length.
- **Determinism.** For a fixed configuration, source payloads, repair coordinates, and arrival and window-advance order, repairs and recovered outputs are bit-identical across worker counts and instruction-set backends.

Capacity formulas and the decoder scratch formula are in [code_math.md §5.6](../../code_math.md#56-mode-2-workspace).

---

[← Ch 6: Adjoint & Fiber Quotients](06-mode1-adjoint-and-fiber-interpolation.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch 8: Calibration, Bounds & Refs →](08-calibration-references-and-map.md)
