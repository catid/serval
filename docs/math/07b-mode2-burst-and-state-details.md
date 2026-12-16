# Chapter 7b: Serval v1 — Burst Solver Derivations, Pacing & Hot/Cold State Invariants

[← Ch. 7: Serval v1 Causal Streaming](07-mode2-causal-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 8: Calibration, Bounds & Refs →](08-calibration-references-and-map.md)

> [!NOTE]
> **Companion details & proofs for Chapter 7 (§5.3–§5.5):** Super-block pacing and straddling-front cancellation identities, worked hexadecimal examples (Theorems 5.1–5.2 and rank-deficient Hall-matching staircase), proof of Theorem 5.3, three-route Stage-3b burst solvers, global rolling survivor polynomials $`Q_\gamma(X)`$, and hot/cold active-state partitioning invariants.

---

## 1. Super-Block Pacing, Straddling-Front Cancellation & Worked Examples

### Worked Example of Theorems 5.1–5.2 ($`G = 32, B_p = 16, \gamma = v_{15} = \mathtt{0xFA00}`$)

Take chunk $`[0, 32)`$ with byte values $`D_t = (37 t + 11) \bmod 256`$ and parity anchor $`\gamma = \omega_{\mathtt{0x8000}} = \mathtt{0xFA00}`$.
1. Unshifted IFFT on $`V_5`$ uses pure-$`\mathbb{F}_{2^8}`$ twiddles, so all 32 coefficients of $`\tilde{D}`$ are bytes.
2. In $`\mathbb{F}_{2^{16}}`$: $`s_4(\mathtt{0xFA00}) = \mathtt{0x0A9F}`$ and $`s_5(\mathtt{0xFA00}) = \mathtt{0x4EAC}`$, yielding $`\lambda_0 = \mathtt{0x4EAC}^{-1} = \mathtt{0x2E41}`$ and $`\lambda_1 = \lambda_0 s_4(h) = \mathtt{0x62E5}`$.
3. Folding $`p_j = \lambda_0 \tilde{D}_j \oplus \lambda_1 \tilde{D}_{16+j}`$ and transforming at shift $`\mathtt{0xFA00}`$ yields $`P[0] = \mathtt{0xE5DE}`$ and $`P[1] = \mathtt{0x9668}`$, matching direct Cauchy summation in all 16 slots.

### Super-Block Pacing & Deferred Straddling-Front Identities (§5.3.1)

1. **Zero-Extra-FFT $`V_4`$ Super-Block Accumulation:** Partition an aligned super-block of size $`B = 2^b \le 256`$ ($`16 \mid B`$, origin $`o_B \in V_{15}`$) into $`B / 16`$ aligned 16-row leaves $`\tilde{D}_u(X)`$ at local offset $`\omega_{16 u} \in V_b`$. For parity coset $`\gamma \oplus V_4`$ ($`h_B = \gamma \oplus o_B \notin V_b`$), $`\lambda_u = (s_4(h_B) \oplus s_4(\omega_{16 u}))^{-1} \ne 0`$, and linearity of $`\mathrm{FFT}_{16, h_B}`$ defers the single 16-point transform until a continuous run flushes:

```math
\bigoplus_{u \in U} \mathrm{FFT}_{16, h_B}\!\big(\lambda_u \tilde{D}_u\big) = \mathrm{FFT}_{16, h_B}\!\left(\bigoplus_{u \in U} \lambda_u \tilde{D}_u\right).
```

2. **Deferred Straddling-Front Cancellation:** When $`w_{\mathrm{start}}`$ enters an active 16-row front chunk $`[b_{\mathrm{pf}}, b_{\mathrm{pf}} + 16)`$ resident in the bank covering $`[b_{\mathrm{pf}}, c_{\mathrm{hi}})`$, self-cancellation $`A \oplus A = 0`$ gives:

```math
\bigoplus_{j = w_{\mathrm{start}}}^{w_{\mathrm{end}} - 1} \frac{D_j}{x_r \oplus y(j)} = \left(\bigoplus_{j = b_{\mathrm{pf}}}^{c_{\mathrm{hi}} - 1} \frac{D_j}{x_r \oplus y(j)}\right) \oplus \left(\bigoplus_{j = b_{\mathrm{pf}}}^{w_{\mathrm{start}} - 1} \frac{D_j}{x_r \oplus y(j)}\right) \oplus \left(\bigoplus_{j = c_{\mathrm{hi}}}^{w_{\mathrm{end}} - 1} \frac{D_j}{x_r \oplus y(j)}\right),
```

   canceling the $`\le 15`$ expired prefix packets alongside the $`\le 15`$ uncommitted tail packets in one direct pass.
3. **Terminal-Slot Singleton Folding & Right-Leaf Deferral:** On the 16th slot of an expiring coset, an aligned right-frontier delta ($`\Delta \in \{16, 32\}`$) accumulates directly into $`x_{15}`$ via one $`1 \times \Delta`$ Cauchy product instead of folding all 16 slots; symmetrically, deferring a single arriving right-frontier leaf lets consecutive leaves in the same super-block fuse into one 16-point transform.

### Field-Independent $`8 \times 8`$ Syzygy & $`3 \times 3`$ Rank-Deficient Hall Witness

- **$`8 \times 8`$ Syzygy (§5.4):** Erased sources `(2, 6, 9, 10, 11, 13, 14, 15)`, repairs `128..131` covering all eight, and repairs `144..147` covering the last six form an $`8 \times 8`$ masked Cauchy matrix of rank exactly `7` over every extension of $`\mathbb{F}_{2^8}`$, with right null vector `[0xFE, 0x13, 0x7F, 0x57, 0x28, 0x4E, 0x4F, 0x01]`.
- **Rank-Deficient Hall Matching ($`W = 16`$, §5.5):** Sources `(0, 1, 2)` ($`y = (\mathtt{0x00}, \mathtt{0x01}, \mathtt{0xD7})`$, $`D = (\mathtt{0x01}, \mathtt{0x02}, \mathtt{0x03})`$) with three repairs at coordinates `(128, 132, 160)` ($`x = (\mathtt{0xFA}, \mathtt{0xB4}, \mathtt{0xB2})`$) covering `[0, 2)`, `[0, 3)`, `[1, 3)` have distinct coordinates and a perfect Hall matching yet $`\det M_{\mathrm{sing}} = 0`$ (rank `2`); replacing row 3 with repair coordinate `185` ($`\omega_{185} = \mathtt{0x7C}`$) yields $`\det M_{\mathrm{full}} = \mathtt{0x9B} \ne 0`$.

---

## 2. Proof of Theorem 5.3, Three-Route Burst Solver & Rolling Survivors

### Proof of Theorem 5.3 (Two-Sided Coset-Compressed Cauchy Apply)

On repair coset $`\mathcal{C}_m = \gamma_m \oplus V_4`$, the vanishing polynomial is $`L_m(z) = s_4(z) \oplus a_m`$ with $`L'_m \equiv 1`$. The degree-$`\lt 16`$ interpolant $`Q_m(z) = L_m(z)\bigoplus_q W_m[q]/(z \oplus \gamma_m \oplus \omega_q)`$ has global novel coefficients $`C_m`$. At $`z = \delta_c \oplus \omega_u`$, $`L_m(z) = b_c \oplus a_m \ne 0`$, so $`\bigoplus_q W_m[q]/(z \oplus \gamma_m \oplus \omega_q) = Q_m(z)/(b_c \oplus a_m)`$; summing over $`m`$ and pulling the linear shifted $`\mathrm{FFT}_{16, \delta_c}`$ outside gives Part (1). When both sides are full cosets, $`A(z) = F_A(s_4(z))`$ and $`B(z) = F_B(s_4(z))`$ satisfy $`A'(z) = F'_A(s_4(z)) s'_4(z) = F'_A(s_4(z))`$ (constant on each coset), absorbing all $`2E`$ payload scales into $`H_{c, m} = r_c d_m / (b_c \oplus a_m)`$. Finally, $`s_r \circ s_4 = s_{r+4}`$ and $`\ker s_4 = V_4`$ establish the flag isomorphism $`s_4(V_{4+r}) = V_r`$ ($`0 \le r \le 28`$). $`\blacksquare`$

### Quotiented Log-Domain Weights, Three-Route Stage-3b & Rolling $`Q_\gamma(X)`$ (§5.5.1)

1. **$`s_4`$-Quotiented Log-Domain FWHT Weights ($`E \gt 1{,}024`$ in $`\mathbb{F}_{2^{16}}`$):** Decomposing $`X`$ and $`Y`$ into full $`V_4`$-cosets plus small boundary remainders ($`\lvert\mathrm{rem}_X\rvert, \lvert\mathrm{rem}_Y\rvert \le 96`$, $`(\lvert\mathrm{rem}_X\rvert + \lvert\mathrm{rem}_Y\rvert) E \le 262{,}144`$) shrinks burst weight computation to two 4,096-point XOR convolutions $`\pmod{65{,}535}`$ with pre-scaled kernel $`K_{s_4}[d] = 16 \log_g s_4(\omega_{16 d}) \pmod{65{,}535}`$ ($`4{,}096 \cdot 16 \equiv 1 \pmod{65{,}535}`$).
2. **Three-Route Accelerated Stage-3b Burst Solver:**
   - *Route 1 (Adaptive $`V_b`$-Coset Compression + Shared-Coset Formal Derivative):* Generalizes Theorem 5.3 to $`b \in [4, 14]`$ ($`\mathbb{F}_{2^{16}}`$) or $`b \in [4, 13]`$ ($`\mathbb{F}_{2^{32}}`$). Whenever an erased source $`y_j`$ shares coset $`u \oplus V_b`$ with repair subset $`X_u`$, differentiating $`F_u(X) = s_b(X \oplus u)\bigoplus_{x_a \in X_u} d_{x_a} R_a / (X \oplus x_a)`$ resolves the removable singularity via the zero-multiply formal derivative:

```math
\bigoplus_{x_a \in X_u} \frac{d_{x_a} R_a}{y_j \oplus x_a} = F'_u(y_j), \qquad c'_h = \bigoplus_{\substack{0 \le r < b \\ h_r = 0}} c_{h + 2^r}.
```

   - *Route 2 ($`s_4`$-Quotient Sparse Payload Tree):* When $`a_m \ne b_c`$ for all $`(m, c)`$, evaluates the $`K_{y4} \times K_{x4}`$ quotient Cauchy sum across all 16 channels in $`O(K_{x4} \log^2 K_{x4} + N_y \log N_y)`$.
   - *Route 3 ($`\mathbb{F}_{2^{16}}`$ Factored $`V_{15} = V_8(\mathbb{F}_{2^{16}}) \times V_7(\mathbb{F}_{2^8})`$ Transform):* When all repairs lie in $`v_{15} \oplus V_{15}`$, $`s_8`$ maps $`V_{15} \to V_7`$ and $`v_{15} \oplus V_{15} \to v_7 \oplus V_7`$ with $`s_7(v_7) = 1`$, factoring the 32,768-point burst into 256-point $`\mathbb{F}_{2^{16}}`$ leaf IFFTs, 128-point pure-$`\mathbb{F}_{2^8}`$ IFFT/FFTs, and 256-point $`\mathbb{F}_{2^{16}}`$ FFTs.
3. **Global Rolling 16-Row Survivor Polynomial $`Q_\gamma(X)`$:** For $`W \ge 1{,}024`$, intact leaves live in-place in the history ring as shifted-IFFT interpolants $`P_\ell(X)`$ (eligible damaged leaves with $`\ge 6/16`$ known rows fold via delta updates). Excluding $`s_4`$-colliding leaves (routed directly), each upcoming parity coset anchor $`\gamma`$ maintains

```math
Q_\gamma(X) := \bigoplus_{\ell \in \mathcal{L}_\gamma} \frac{P_\ell(X)}{s_4(\gamma) \oplus s_4(u_\ell)} \qquad (\deg Q_\gamma < 16),
```

   canceling all folded leaves for any $`x_r \in \gamma \oplus V_4`$ via one 16-row evaluation $`Q_\gamma(x_r)`$.

---

## 3. Hot/Cold State Partitioning, Exiting-Leaf Reversion & Stride Learning

1. **Two-Tier Hot/Cold Active-State Partitioning (§5.5.2):** Splits equation planes and persistent RREF into a cache-hot prefix ($`H = 64`$ active equations, $`64 \times 64`$ augmented $`[A \mid T]`$ tableau: $`\le 16`$ KiB in $`\mathbb{F}_{2^{16}}`$, $`\le 32`$ KiB in $`\mathbb{F}_{2^{32}}`$) plus a demand-paged cold tail. Segregated free stacks steer recycled slots back into $`[0, H)`$; if an active component grows past $`H`$, its pivot rows promote losslessly into the cold tableau and immediately re-bind to hot on invalidation. Initial Stage-3 scratch caps at 128 unknowns and retries transactionally at full $`C_{\mathrm{ring}}`$ if exceeded.
2. **Cache-Bounded Exiting-Leaf Reversion:** When $`1\text{ MiB} \lt \text{ring bytes} \le 4\text{ MiB}`$, exiting intact leaves no longer needed by predicted future coset banks revert from shifted-IFFT back to raw bytes immediately while L1d-hot.
3. **Multi-Step Modular Stride Learning:** Under odd stride $`d \pmod{2^s}`$ ($`s = 11`$ in $`\mathbb{F}_{2^{16}}`$, $`s = 19`$ in $`\mathbb{F}_{2^{32}}`$), when $`k - 1`$ cosets are skipped ($`k \in \{2 \dots 8\}`$), matching $`\Delta \equiv k d \pmod{2^s}`$ preserves $`d`$ and normalizes the window-advance EMA by $`(W_{\mathrm{end}} - W_{\mathrm{end,prev}}) / k`$ while ignoring regressing out-of-order arrivals.

---

[← Ch. 7: Serval v1 Causal Streaming](07-mode2-causal-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 8: Calibration, Bounds & Refs →](08-calibration-references-and-map.md)
