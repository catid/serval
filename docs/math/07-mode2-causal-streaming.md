# Chapter 7: v1 Mode 2 — Zero-Delay Causal Sliding-Window Coding

[← Ch. 6: Adjoint & Fiber Quotients](06-mode1-adjoint-and-fiber-interpolation.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 7b: v1 Mode 2 Burst & State Details →](07b-mode2-burst-and-state-details.md)

> [!NOTE]
> **Scope (`SERVAL_WIRE_V1 = 0`):** This chapter covers **Serval v1 Mode 2** (causal subspace-Cauchy streaming up to $`W = 16{,}384`$, Theorems 5.1–5.3). For **Serval v2** streaming engines (`M2-DEC` rectangular $`\mathbb{F}_{2^{32}}`$ RREF, `R4`/`R6` odd-DFT + moment windows, and 67-byte `T32`/`T64` shifted-Cauchy burst codecs), see **[Chapter 9](09-block-pencil-and-streaming-v2.md)**.

---

## 5. Mode 2: Zero-Delay Causal Sliding-Window Coding

### 5.1 The Causal Cauchy Parity Model

v1 Mode 2 protects a stream $`D_0, D_1, \dots`$ (sequence numbers $`\le 2^{64} - 33`$) over a causal window $`[W_{\mathrm{start}}, W_{\mathrm{end}})`$ of width $`W \le 16{,}384`$ with zero block-buffering delay. Sequence numbers map cyclically into the 15-dimensional subspace $`V_{15} \subset \mathbb{F}_{2^{16}}`$ through the 15-bit index:

```math
y(\mathrm{seq}) = \omega_{\mathrm{seq} \bmod 2^{15}} \in V_{15}.
```

Since $`W \le 16{,}384 \lt 32{,}768 = \lvert V_{15} \rvert`$, source coordinates inside any window are pairwise distinct. Encoder repair coordinates $`x_r`$ lie outside $`V_{15}`$ (below $`2^{16}`$ in $`\mathbb{F}_{2^{16}}`$ or $`2^{24}`$ in $`\mathbb{F}_{2^{32}}`$). A repair at $`x_r`$ covering $`[L_r, U_r)`$ is

```math
P_r = \bigoplus_{j = L_r}^{U_r - 1} \frac{D_j}{x_r \oplus y(j)},
```

packed into $`n_p \lceil S / n_p \rceil`$ bytes ($`n_p = 2`$ half-planes for $`\mathbb{F}_{2^{16}}`$; $`n_p = 4`$ quarter-planes for $`\mathbb{F}_{2^{32}}`$). Unrestricted field unknowns are uniquely determined if and only if the active covering matrix has full column rank.

### 5.2 Theorem 5.1: Origin-Translated Subspace-Cauchy Chunk Factorization

Direct accumulation costs $`O(W)`$ vector multiplies per repair. Mode 2 instead commits dyadically aligned chunks of size $`G = 2^g \in [16, 256]`$ whose unshifted inverse transforms use pure-$`\mathbb{F}_{2^8}`$ twiddles (`0.50` muls/B/stage).

**Theorem 5.1 (Origin-Translated Subspace-Cauchy Factorization).** *Let $`[\beta_0, \beta_0 + G)`$ ($`G \mid \beta_0`$) be an aligned chunk not crossing a multiple of $`2^{15}`$, so $`y(\beta_0 + t) = o \oplus \omega_t`$ with $`o = \omega_{\beta_0 \bmod 2^{15}}`$. Let $`\tilde{D}`$ be the unshifted inverse LCH transform of $`(D_{\beta_0}, \dots, D_{\beta_0 + G - 1})`$ on $`V_g`$. For every parity coordinate $`x_r \notin o \oplus V_g`$, setting $`Z = x_r \oplus o`$:*

```math
\bigoplus_{t=0}^{G-1} \frac{D_{\beta_0 + t}}{x_r \oplus y(\beta_0 + t)} = \bigoplus_{t=0}^{G-1} \frac{D_{\beta_0 + t}}{Z \oplus \omega_t} = \frac{\tilde{D}(Z)}{s_g(Z)}.
```

**Proof.** $`\tilde{D}`$ is the unique degree-$`\lt G`$ interpolant on $`V_g`$, and $`s_g = \prod_{z \in V_g}(x \oplus z)`$ has $`s'_g \equiv 1`$. Lagrange interpolation gives $`\tilde{D}(Z) = s_g(Z)\bigoplus_t D_{\beta_0 + t}/(Z \oplus \omega_t)`$ with $`s_g(Z) \ne 0`$. $`\blacksquare`$

Repairs emit in aligned 16-repair micro-cosets $`\gamma_m \oplus V_4`$ ($`B_p = 16`$, $`h = \gamma_m \oplus o`$). Whenever $`g \ge 4`$, $`s_g(\omega_q) = 0`$ on $`V_4`$, so all 16 parities share the single constant denominator $`s_g(h) \ne 0`$ (committing chunks for $`G \ge 16`$ leaves $`\le 15`$ edge packets per side for direct accumulation).

### 5.3 Theorem 5.2: The Single-Read Weighted Fold

**Theorem 5.2 (Single-Read Weighted Fold).** *For a committed chunk of size $`G = 2^g`$ ($`4 \le g \le 8`$) with coefficients $`d_0, \dots, d_{G-1}`$ and coset shift $`h = \gamma_m \oplus o`$, since $`s_i(h \oplus \omega_u) = s_i(h)`$ for all $`i \ge 4`$ and $`u \lt 16`$:*

```math
\lambda_t = s_g(h)^{-1} \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}} \quad (0 \le t < G/16), \qquad p_j = \bigoplus_{t=0}^{G/16 - 1} \lambda_t d_{16 t + j} \quad (0 \le j < 16),
```

*followed by one shifted 16-point forward transform of $`p`$ added into the micro-coset accumulator.*

**Proof.** Writing $`k = 16 t + j`$, $`\bar{X}_{16t+j}(h \oplus \omega_u) = \bar{X}_j(h \oplus \omega_u) \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}}`$, so $`\tilde{D}(h \oplus \omega_u)/s_g(h) = \bigoplus_j p_j \bar{X}_j(h \oplus \omega_u)`$. $`\blacksquare`$

At $`G = 256`$, this cuts upper-fold row traffic $`2.65\times`$ (`720 -> 272` rows/chunk, saving `38.5 MiB` per rebuild at $`W = 16{,}384, S = 1408`$ B) and reduces per-repair work $`16`$-fold to $`O(W / 16)`$.

#### 5.3.1 Polynomial-Domain Super-Block Pacing, Deferred Straddling-Front Cancellation, and Terminal Singleton Folding

Three characteristic-2 linearity identities smooth single-thread tail latency without altering wire outputs: (1) deferring the shared 16-point transform $`\mathrm{FFT}_{16, h_B}(\bigoplus_{u \in U} \lambda_u \tilde{D}_u)`$ across paced leaves of an aligned super-block ($`B \le 256`$); (2) algebraically canceling $`\le 15`$ expired prefix packets inside a straddling 16-row front chunk via $`A \oplus A = 0`$ in the same direct pass as right-tail packets; and (3) directly accumulating small right-frontier deltas into the final slot of an expiring coset instead of folding all 16 slots. (*Full equations and worked hexadecimal example in [Ch. 7b §1](07b-mode2-burst-and-state-details.md#1-super-block-pacing-straddling-front-cancellation--worked-examples).*)

### 5.4 Keyed Parity Cosets and the 8×8 F4 Syzygy

Encoder parity micro-cosets visit the disjoint upper half via a collision-free keyed odd-stride permutation: 2,048 cosets (32,768 coordinates) in $`v_{15} \oplus V_{15}`$ for default $`\mathbb{F}_{2^{16}}`$ parities ($`\gamma_m = v_{15} \oplus \omega_{16((k_{\mathrm{odd}} m + k_{\mathrm{off}}) \bmod 2048)}`$), or 524,288 cosets (8,388,608 coordinates) in $`v_{23} \oplus V_{23}`$ for $`\mathbb{F}_{2^{32}}`$ parities.

In Experiment 1 (`2.7M` staggered multi-burst trials at $`B_p = 16`$), $`\mathbb{F}_{2^{16}}`$ keyed cosets stalled in $`2.11 \times 10^{-5}`$ (`57 / 2.7M`) at $`+0`$ extra repairs and **`0 / 2.7M`** with $`+1`$ covering repair (versus `3.89 x 10^-3` for random hashing), while $`\mathbb{F}_{2^{32}}`$ stalled `0 / 2.7M` at $`+0`$ ($`B_p = 16`$). At $`B_p \in \{4, 8\}`$, two $`\mathbb{F}_{2^{32}}`$ stalls exposed a field-independent $`8 \times 8`$ staircase syzygy over two $`V_2`$-cosets (rank `7` over every extension of $`\mathbb{F}_{2^8}`$; witness in [Ch. 7b §1](07b-mode2-burst-and-state-details.md#1-super-block-pacing-straddling-front-cancellation--worked-examples)).

### 5.5 The Three-Stage Causal Decoder

```mermaid
flowchart TD
    Rx["Incoming source or repair batch"] --> S12["Stages 1-2: cancel intact/damaged chunks (Thms 5.1-5.2) or direct"]
    S12 --> S3a["Stage 3a: degree-1 peeling O(S) + endpoint differencing"]
    S3a -->|"all resolved or < 2 active eqs"| Out["Return; emit recoveries"]
    S3a --> S3b{"Closed width-E block with >= E distinct coords?"}
    S3b -->|"Yes"| B3b["Stage 3b: closed-form / coset-compressed Cauchy burst (Thm 5.3)"]
    B3b -->|"progress"| S3a
    S3b -->|"No"| S3c["Stage 3c: bounded pivoted RREF, Hall scans, Schur complement, spanning forest"]
    S3c -->|"progress"| S3a
    S3c -->|"no progress"| Wait["Await new information"]
```

- **Stages 1–2 & 3a:** Intact and eligible damaged chunks cancel via Theorems 5.1–5.2; degree-1 equations peel in $`O(S)`$ via $`(x_r \oplus y_e)`$ and same-coordinate endpoint differencing exposes new singletons.
- **Stage 3b (Closed-Form & Two-Sided Coset-Compressed Burst Solve):** A closed $`E`$-unknown unmasked block inverts by [Schechter (1959)](08-calibration-references-and-map.md#ref-schechter1959):

```math
D_b = r_{y_b} \bigoplus_{a=0}^{E-1} \frac{d_{x_a} R_a}{y_b \oplus x_a}, \qquad r_y = \frac{A(y)}{B'(y)}, \qquad d_x = \frac{B(x)}{A'(x)}.
```

**Theorem 5.3 (Two-Sided Coset-Compressed Cauchy Apply).** *Group repairs and erasures into $`V_4`$-cosets $`\mathcal{C}_m = \gamma_m \oplus V_4`$ and $`\tilde{\mathcal{C}}_c = \delta_c \oplus V_4`$ with quotient images $`a_m = s_4(\gamma_m)`$, $`b_c = s_4(\delta_c)`$ ($`s_4(z) = z^{16} \oplus z`$, $`s'_4 \equiv 1`$), and let $`C_m[0\dots 15]`$ be the shifted inverse transform of $`W_m[q] = d_{\gamma_m \oplus \omega_q} R_{\gamma_m \oplus \omega_q}`$. Whenever $`a_m \ne b_c`$ for all $`(m, c)`$:*

```math
\bigoplus_{a=0}^{E-1} \frac{d_{x_a} R_a}{(\delta_c \oplus \omega_u) \oplus x_a} = \mathrm{FFT}_{16,\; \text{shift } \delta_c}\!\left[\Big(\bigoplus_m \frac{C_{m, j}}{b_c \oplus a_m}\Big)_{j=0}^{15}\right]_u.
```

*On full cosets ($`K_x = K_y = E/16`$), this cuts payload MACs $`16\times`$ and scalar reciprocals $`256\times`$, and folds all $`2E`$ payload scales into $`H_{c, m} = r_c d_m / (b_c \oplus a_m)`$.* (*Proof and shared-coset derivative handling in [Ch. 7b §2](07b-mode2-burst-and-state-details.md#2-proof-of-theorem-53-three-route-burst-solver--rolling-survivors).*)

- **Stage 3c (Masked Systems & Integrity):** Runs common-support waits, bounded pivoted Gauss–Jordan elimination (up to $`\min(C_{\mathrm{ring}}, 1024)`$ unknowns; persistent tableau $`\le \min(W, C_{\mathrm{ring}}, 512)`$) with interior Hall-matching commits, multi-block Schur complements, and same-coordinate spanning-forest extraction. Structural headers and trailing padding are checked fail-closed; strict algebraic wire-consistency verification is opt-in.

#### 5.5.1 Quotiented Log-Domain Burst Weights, Three-Route Burst Solving, and Global Rolling Survivor Polynomials

Large-window v1 Mode 2 decoding combines $`s_4`$-quotiented 4,096-point FWHT burst weights ($`E \gt 1{,}024`$), a three-route Stage-3b burst solver (adaptive $`V_b`$-coset compression + pure-XOR shared-coset derivative $`F'_u(y_j)`$, $`s_4`$-quotient sparse payload trees, and factored $`V_{15} = V_8(\mathbb{F}_{2^{16}}) \times V_7(\mathbb{F}_{2^8})`$ transforms), and global rolling 16-row survivor polynomials $`Q_\gamma(X) := \bigoplus_{\ell \in \mathcal{L}_\gamma} P_\ell(X)/(s_4(\gamma) \oplus s_4(u_\ell))`$. (*Full derivations in [Ch. 7b §2](07b-mode2-burst-and-state-details.md#2-proof-of-theorem-53-three-route-burst-solver--rolling-survivors).*)

#### 5.5.2 Bounded Active-State Partitioning, Exiting-Leaf Reversion, and Multi-Step Modular Stride Learning

Steady-state decoding decouples from worst-case capacity via a cache-hot $`H = 64`$ active-equation prefix and $`64 \times 64`$ persistent RREF tableau with lossless hot-to-cold promotion, cache-bounded exiting-leaf reversion (`1 MiB < ring <= 4 MiB`), and multi-step modular coset-stride learning ($`\Delta \equiv k d \pmod{2^s}`$, $`k \in \{2 \dots 8\}`$). (*Full invariants in [Ch. 7b §3](07b-mode2-burst-and-state-details.md#3-hotcold-state-partitioning-exiting-leaf-reversion--stride-learning).*)

### 5.6 Memory and Deterministic Replay

Decoder memory is bounded by configuration ($`C_{\mathrm{ring}} = \mathrm{next\_pow2}(\mathrm{clamp}(h W, 256, 65536))`$, retained equations $`\max(2W, 256)`$, chunk/rolling caches, and scratch arena), independent of stream length, with bit-identical deterministic outputs across thread counts and ISAs ([code_math.md §5.6](../../code_math.md#56-mode-2-workspace)).

---

[← Ch. 6: Adjoint & Fiber Quotients](06-mode1-adjoint-and-fiber-interpolation.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 7b: v1 Mode 2 Burst & State Details →](07b-mode2-burst-and-state-details.md)
