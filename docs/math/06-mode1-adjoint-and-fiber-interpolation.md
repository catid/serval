# Chapter 6: Mode 1 Interpolation — Adjoint Weights, Fiber Quotients & Unsplit Aligned Grids

[← Ch. 5: Hermite Jets & (K+1) Check](05-mode1-jets-and-syndrome.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 7: Mode 2 Causal Streaming →](07-mode2-causal-streaming.md)

> [!NOTE]
> **What you'll learn in this chapter:** How Freshman's Dream in characteristic 2 computes subproduct-tree derivative weights directly on the unshifted grid $`V_t`$ ($`\sigma = 0`$) without root-free coset search (§4.9.6), how aligned $`V_j`$-coset burst patterns factor along $`Y = s_j(X)`$ into L1-resident $`b`$-point transforms plus a $`b`$-fold smaller quotient interpolation problem (§4.9.7), and how narrow-$`q`$ unsplit contraction collapses small-erasure repair sets lying in one or two aligned cosets into Gray-code $`\mathbb{F}_{2^8}`$ sweeps with closed-form equal-2-run transport (§4.9.8).

---

## 4.9.6 On-Grid Adjoint Interpolation Weights on the Natural Coset (Theorem 4.11)

In the midpoint two-way and ragged dyadic Regime C decoders (§4.9.3), scalar setup must evaluate the full shortened-locator derivative $`H'(\omega_u) = D_G(\omega_u) A'(\omega_u)`$ at every received coordinate $`u \in U = S_0 \sqcup R`$, where $`A(X) = \prod_{i = 0}^{m - 1} A_i(X)`$ ($`m \in \{2, 3, 4\}`$) and $`H(X) := D_G(X) A(X)`$ is monic of degree $`T`$. Standard transposed multipoint evaluation searches for an auxiliary root-free coset $`\sigma \oplus V_t`$ ($`\sigma \neq 0`$), builds a shifted root spectrum on $`\sigma \oplus V_t`$, and runs a dual-channel adjoint descent. Over $`\mathbb{F}_{2^{32}}`$, the characteristic-2 Freshman's Dream eliminates both the coset search and the dual channel by working **directly on the natural grid $`V_t`$ ($`\sigma = 0`$)**, reusing the shift-$`0`$ locator spectra $`A_i\vert_{V_t}`$ already computed for output combination.

**Theorem 4.11 (On-Grid Squared-Adjoint Interpolation Weights).** *Partition $`V_t = S_0 \sqcup L_0 \sqcup G`$ with $`\lvert S_0 \rvert + \lvert R \rvert = K \le T = 2^t`$, $`\lvert L_0 \rvert = \lvert R \rvert = e_0`$, $`R \subset [T, 2^{32})`$, $`\lvert G \rvert = T - K`$, and $`D_G(X) := \prod_{g \in G}(X \oplus \omega_g)`$ ($`G = [K, T)`$ on the unquotiented grid, or $`G = G_Y`$ in Theorem 4.12), and let $`A(X) = \prod_{i = 0}^{m - 1} A_i(X) = \prod_{u \in S_0 \sqcup R}(X \oplus \omega_u)`$ ($`m \in \{2, 3, 4\}`$), $`B_i(X) := \prod_{j \neq i} A_j(X)`$, and $`H(X) := D_G(X) A(X)`$. Then:*

1. *(All-systematic boundary.)* If $`e_0 = 0`$, then $`H(X) = s_t(X)`$ and $`H'(\omega_u) = 1`$ for every $`u \in S_0`$ (including shortened $`K \lt T`$).
2. *(Surviving systematic points, $`e_0 \gt 0`$.)* Evaluating $`H\vert_{V_t}`$ yields $`H(\omega_z) = D_G(\omega_z) A(\omega_z) \neq 0`$ on $`z \in L_0`$ and $`0`$ on $`S_0 \sqcup G`$. For every surviving systematic index $`s \in S_0`$,

```math
H'(\omega_s) = \mathrm{FFT}_{V_t,\, 0}\!\Big(\mathrm{D}_{\mathrm{nov}}\!\big(\mathrm{IFFT}_{V_t,\, 0}(H\vert_{V_t})\big) \oplus 1\Big)[s].
```

3. *(Repair points via single-channel squared adjoint, $`e_0 \gt 0`$.)* Define $`\eta : V_t \to \mathbb{F}_{2^{32}}`$ by

```math
\eta(z) := \begin{cases} \sqrt{D_G(\omega_z) / A(\omega_z)} & z \in L_0, \\ 0 & z \in S_0 \sqcup G, \end{cases}
```

where $`\sqrt{x} = x^{2^{31}}`$ is the $`\mathbb{F}_2`$-linear Frobenius inverse in $`\mathbb{F}_{2^{32}}`$. Let $`\mathcal{M}_i^\top`$ denote the adjoint of tree $`i`$'s partial-fraction evaluation map on $`V_t`$, mapping $`\eta`$ to $`(\mathcal{M}_i^\top \eta)_r := \bigoplus_{z \in V_t} \eta(z)\, B_i(\omega_z)\, A_i(\omega_z) / (\omega_z \oplus \omega_r)`$. Then for every repair root $`r \in R`$ belonging to tree $`i`$ ($`s_t(\omega_r) \neq 0`$):

```math
H'(\omega_r) = s_t(\omega_r)\,\big[(\mathcal{M}_i^\top \eta)_r\big]^2.
```

*Proof.* (1) When $`e_0 = 0`$, $`S_0 \sqcup G = V_t`$, so monic $`H`$ has root set $`V_t`$ and equals $`s_t(X)`$; Theorem 2.1(1) gives $`s'_t \equiv 1`$. (2) Because $`L_0`$ is disjoint from $`S_0 \sqcup G \sqcup R`$, both $`A(\omega_z)`$ and $`D_G(\omega_z)`$ are nonzero on $`L_0`$, while $`H`$ vanishes on $`S_0 \sqcup G`$. Because $`H`$ and $`s_t`$ are both monic of degree $`T`$, $`H(X) \oplus s_t(X)`$ has degree $`\lt T`$ and coincides with $`H`$ on $`V_t`$ (where $`s_t \equiv 0`$), so $`H(X) = s_t(X) \oplus \mathrm{IFFT}_{V_t, 0}(H\vert_{V_t})(X)`$. Differentiating with $`s'_t \equiv 1`$ gives $`H'(X) = 1 \oplus \mathrm{D}_{\mathrm{nov}}(\mathrm{IFFT}_{V_t, 0}(H\vert_{V_t}))(X)`$, and evaluating on $`V_t`$ gives the stated identity. (3) Because $`s'_t \equiv 1`$, Lagrange interpolation on $`V_t`$ writes $`H(X) \oplus s_t(X) = s_t(X) \bigoplus_{z \in L_0} H(\omega_z) / (X \oplus \omega_z)`$, hence

```math
H(X) = s_t(X)\left(1 \oplus \bigoplus_{z \in L_0} \frac{H(\omega_z)}{X \oplus \omega_z}\right).
```

Differentiating in characteristic 2 with $`s'_t \equiv 1`$ and $`\frac{d}{dX}(X \oplus \omega_z)^{-1} = (X \oplus \omega_z)^{-2}`$ produces

```math
H'(X) = \left(1 \oplus \bigoplus_{z \in L_0} \frac{H(\omega_z)}{X \oplus \omega_z}\right) \oplus s_t(X) \bigoplus_{z \in L_0} \frac{H(\omega_z)}{(X \oplus \omega_z)^2}.
```

At any repair root $`r \in R`$, $`H(\omega_r) = 0`$ and $`s_t(\omega_r) \neq 0`$, so the first parenthesized sum vanishes identically. Because $`\eta(z)^2 A(\omega_z)^2 = \big(D_G(\omega_z)/A(\omega_z)\big) A(\omega_z)^2 = D_G(\omega_z) A(\omega_z) = H(\omega_z)`$ on $`L_0`$ and $`0`$ outside $`L_0`$, Freshman's Dream moves the square inside the XOR sum:

```math
s_t(\omega_r)\,\big[(\mathcal{M}_i^\top \eta)_r\big]^2 = s_t(\omega_r)\left(\bigoplus_{z \in L_0} \frac{\eta(z)\, A(\omega_z)}{\omega_r \oplus \omega_z}\right)^{\!2} = s_t(\omega_r) \bigoplus_{z \in L_0} \frac{H(\omega_z)}{(\omega_r \oplus \omega_z)^2} = H'(\omega_r). \quad \blacksquare
```

- **Frequency-mode half-0 / quarter-0 transform elision.** At the top level of the adjoint descent into child tree $`i`$ (capacity $`C = T/2`$ for $`m = 2`$ or $`C = T/4`$ for $`m \in \{3, 4\}`$), folding the $`r = T / C \in \{2, 4\}`$ sub-cosets $`P_q := (\eta \odot B_i)\vert_{\omega_{q C} \oplus V_{\log_2 C}}`$ computes $`\bigoplus_{q = 0}^{r - 1} \mathrm{IFFT}_{C, \omega_{q C}}(P_q)`$. Whenever child $`i`$'s root is a radix-4 spectral supernode matching capacity $`C`$, its first step applies $`\mathrm{FFT}_{C, 0}`$; by linearity and $`\mathrm{FFT}_{C, 0} \circ \mathrm{IFFT}_{C, 0} = \mathrm{Id}`$,

```math
\mathrm{FFT}_{C, 0}\!\left(\bigoplus_{q = 0}^{r - 1} \mathrm{IFFT}_{C, \omega_{q C}}(P_q)\right) = P_0 \oplus \mathrm{FFT}_{C, 0}\!\left(\bigoplus_{q = 1}^{r - 1} \mathrm{IFFT}_{C, \omega_{q C}}(P_q)\right),
```

eliminating the $`q = 0`$ inverse transform and entering the supernode directly in frequency mode. Furthermore, both $`\sqrt{x} = x^{2^{31}}`$ and $`x \mapsto s_t(x)`$ are $`\mathbb{F}_2`$-linear on $`\mathbb{F}_{2^{32}}`$, so each reduces to four 256-entry byte-table lookups and three XORs.

## 4.9.7 Subspace-Fiber Quotient Interpolation for Aligned Coset Loss (Theorem 4.12)

While independent Bernoulli scattered loss produces virtually no aligned multi-packet fibers (§6.3), bursty and strided erasures frequently preserve aligned $`V_j`$-cosets of size $`b = 2^j \in \{4, 8, \dots, 256\}`$. Factoring the code polynomial along the quotient map $`Y = s_j(X)`$ collapses a single $`K`$-point interpolation (physical degree $`\lt T`$, dimension $`K`$ after ghost-factor removal) into $`b`$ independent quotient polynomials of degree $`\lt T / b`$ sharing **one** $`C = K / b`$-point scalar geometry.

**Theorem 4.12 (Subspace-Fiber Quotient Factorization).** *Let $`b = 2^j`$ with $`2 \le j \le \min(8, t - 1)`$ divide $`K`$ ($`C := K / b \ge 2`$, $`T_b := T / b = 2^{t - j} \ge 2`$), let $`P(X) = \sum_{k = 0}^{T - 1} c_k \bar{X}_k(X)`$ be a shortened Mode 1 codeword polynomial vanishing on $`G = [K, T)`$ ($`P(\omega_g) = 0`$ for all $`g \in G`$), and suppose $`S_0 \subseteq [0, K)`$ and $`R_{\mathrm{set}} \subset [T, 2^{32})`$ satisfy $`\lvert S_0 \rvert + \lvert R_{\mathrm{set}} \rvert = K`$ and are each disjoint unions of complete aligned $`V_j`$-cosets $`[a, a + b)`$ ($`b \mid a`$), so $`L_0 = [0, K) \setminus S_0`$ consists of $`c_0 = e_0 / b`$ missing systematic fibers indexed by $`L_f \subseteq [0, C)`$ and $`G = [K, T)`$ consists of $`T_b - C`$ shortened ghost fibers. Define the quotient index map $`q_{\mathrm{idx}}(m) := \omega^{-1}\!\big(s_j(\omega_{m \cdot 2^j})\big)`$ for $`m \in [0, 2^{32 - j})`$. Then:*

1. *(Flag bijection, tier closure, and shortened suffix preservation.)* For every $`0 \le r \le 32 - j`$, $`s_j(V_{r+j}) = V_r`$ bijectively modulo $`V_j`$, so $`q_{\mathrm{idx}}([0, 2^r)) = [0, 2^r)`$. In particular: (i) if all received coordinates lie in tower tier $`\mathbb{F}_{2^B}`$ ($`B \in \{8, 16, 32\}`$, $`j \lt B`$), every quotient point $`\omega_{q_{\mathrm{idx}}(m)}`$ remains in the same tier $`\mathbb{F}_{2^B}`$; (ii) $`q_{\mathrm{idx}}(m) \lt T_b`$ for every systematic fiber ($`m \lt C`$) and $`q_{\mathrm{idx}}(m) \ge T_b`$ for every repair fiber ($`m \ge T_b`$); and (iii) writing $`[C, T_b)`$ as its maximal disjoint union of $`\mathrm{popcount}(T_b - C)`$ aligned dyadic blocks $`[u, u + 2^r)`$, each block maps onto the aligned dyadic coset $`\omega_{2^r \lfloor q_{\mathrm{idx}}(u) / 2^r \rfloor} \oplus V_r \subset V_{t - j}`$, giving the $`\mathrm{popcount}(T_b - C)`$-factor quotient ghost polynomial

```math
D_{G_Y}(Y) := \prod_{m = C}^{T_b - 1} \big(Y \oplus \omega_{q_{\mathrm{idx}}(m)}\big) = \prod_{\text{max.\ blocks } [u,\, u + 2^r) \subseteq [C, T_b)} \Big(s_r(Y) \oplus s_r\!\big(\omega_{q_{\mathrm{idx}}(u)}\big)\Big).
```

2. *(Fiber polynomial decomposition.)* Grouping $`k = q b + \ell`$ ($`0 \le \ell \lt b`$, $`0 \le q \lt T_b`$), the composition rule $`\bar{X}_{q b + \ell}(X) = \bar{X}_\ell(X)\,\bar{X}_q(s_j(X))`$ and $`P\vert_G \equiv 0`$ yield

```math
P(X) = \sum_{\ell = 0}^{b - 1} \bar{X}_\ell(X)\, Q_\ell\!\big(s_j(X)\big), \qquad Q_\ell(Y) := \sum_{q = 0}^{T_b - 1} c_{q b + \ell}\, \bar{X}_q(Y) = D_{G_Y}(Y)\, R_\ell(Y),
```

with $`\deg R_\ell \lt C = K / b`$ and $`\deg Q_\ell \lt T_b = T / b`$ for every $`\ell \in \{0, \dots, b - 1\}`$ (for power-of-two $`K = T`$, $`D_{G_Y} \equiv 1`$ and $`\deg Q_\ell \lt C = T_b`$).

3. *(Three-stage shared-geometry recovery.)*
   - *Stage 1 (Fiber extraction):* On every received fiber $`\gamma_m \oplus V_j`$ ($`\gamma_m := \omega_{m \cdot 2^j}`$, $`y_m := s_j(\gamma_m) = \omega_{q_{\mathrm{idx}}(m)}`$), $`s_j(X) \equiv y_m`$ is constant across all $`b`$ points, so a single shifted $`b`$-point inverse transform extracts all $`b`$ channel evaluations $`\big(Q_0(y_m), \dots, Q_{b - 1}(y_m)\big) = \mathrm{IFFT}_{V_j, \gamma_m}\!\big(P\vert_{\gamma_m \oplus V_j}\big)`$.
   - *Stage 2 (Shared dimension-$`C`$ quotient solve):* All $`b`$ polynomials $`Q_0, \dots, Q_{b-1}`$ share the identical $`C`$ received quotient points $`U_Y`$, $`c_0`$ missing target quotient points $`L_Y`$, and ghost factor $`D_{G_Y}`$; one shared dimension-$`C`$ scalar setup (direct $`c_0 \times C`$ Cauchy matrix for $`C \le 32`$, or midpoint two-way subproduct trees with Theorem 4.11 weights and root-spectrum bypass for $`C \gt 32`$) evaluates $`Q_\ell(y_m)`$ at every missing fiber $`m \in L_f`$ across all $`b`$ channels simultaneously.
   - *Stage 3 (Fiber reconstruction):* For each missing systematic fiber $`m \in L_f`$, a single shifted $`b`$-point forward transform recovers all $`b`$ missing source packets: $`P\vert_{\gamma_m \oplus V_j} = \mathrm{FFT}_{V_j, \gamma_m}\!\big(Q_0(y_m), \dots, Q_{b - 1}(y_m)\big)`$.

*Proof.* (1) By Theorem 2.1(1), $`s_r \circ s_j = s_{r + j}`$ and $`\ker s_j = V_j`$, so $`s_j(V_{r + j}) \subseteq \ker s_r = V_r`$ with $`\dim_{\mathbb{F}_2} s_j(V_{r + j}) = (r + j) - j = r = \dim_{\mathbb{F}_2} V_r`$; hence $`s_j(V_{r+j}) = V_r`$. Setting $`r = B - j`$ gives tier closure in $`\mathbb{F}_{2^B}`$; setting $`r = t - j`$ gives $`s_j(V_t) = V_{t-j}`$, preserving separation of systematic ($`V_t`$) and repair ($`\mathbb{F}_{2^{32}} \setminus V_t`$) coordinates. For any aligned dyadic block $`[u, u + 2^r) \subseteq [C, T_b)`$, the fiber bases $`\{\omega_{m \cdot 2^j} : u \le m \lt u + 2^r\}`$ form a set of coset representatives of $`(\omega_{u \cdot 2^j} \oplus V_{j + r}) / V_j`$, whose image under $`\mathbb{F}_2`$-linear $`s_j`$ is identically $`s_j(\omega_{u \cdot 2^j}) \oplus s_j(V_{j + r}) = \omega_{q_{\mathrm{idx}}(u)} \oplus V_r`$; since $`V_r`$ absorbs the low $`r`$ index bits, this equals $`\omega_{2^r \lfloor q_{\mathrm{idx}}(u) / 2^r \rfloor} \oplus V_r`$ with vanishing polynomial $`s_r(Y) \oplus s_r(\omega_{q_{\mathrm{idx}}(u)})`$. (2) Grouping indices $`k = q b + \ell`$ gives $`P(X) = \sum_{\ell = 0}^{b - 1} \bar{X}_\ell(X) Q_\ell(s_j(X))`$ with $`\deg Q_\ell \lt T_b`$. On any ghost fiber $`m \in [C, T_b)`$, $`P\vert_{\gamma_m \oplus V_j} \equiv 0`$ forces the unique degree-$`\lt b`$ interpolant $`\sum_{\ell = 0}^{b - 1} Q_\ell(y_m) \bar{X}_\ell(X)`$ on $`\gamma_m \oplus V_j`$ to vanish identically, so $`Q_\ell(y_m) = 0`$ for every $`\ell`$ and every $`m \in [C, T_b)`$; therefore $`D_{G_Y} \mid Q_\ell`$ with $`\deg R_\ell = \deg Q_\ell - (T_b - C) \lt C`$. (3) On any fiber $`\gamma_m \oplus V_j`$, $`s_j(\gamma_m \oplus v) = s_j(\gamma_m) = y_m`$ for all $`v \in V_j`$, so $`P(\gamma_m \oplus v) = \sum_{\ell = 0}^{b - 1} Q_\ell(y_m) \bar{X}_\ell(\gamma_m \oplus v)`$, establishing the exact inverse/forward transform pair of Stages 1 and 3; Stage 2 recovers $`Q_\ell`$ uniquely because $`D_{G_Y}`$ is nonvanishing on the $`C`$ distinct points $`U_Y`$ and $`\deg R_\ell \lt C`$. $`\blacksquare`$

Scalar work shrinks from $`O(K \log^2 K)`$ to $`O(C \log^2 C)`$ (an up to $`b\times`$ reduction in subproduct-tree degree), while payload work shifts from full-block $`O(K S \log^2 K)`$ trees to L1-resident $`b`$-point transforms plus $`b`$ independent (or horizontally packed) dimension-$`C`$ solves. Under tight transient memory budgets, any aligned $`V_j`$-coset decomposition is also an aligned $`V_{j-1}`$-coset decomposition, allowing progressive fiber halving $`b \to b/2`$ down to $`b = 4`$ before falling back to the standard Regime B/C decoders.

## 4.9.8 Unsplit Narrow-q Single-Run and Equal-2-Run Aligned Repair-Grid Decoding (Theorem 4.13)

When a small erasure count $`e_0 \in [1, 128]`$ ($`K \in [256, 65{,}536]`$, $`T \ge 256`$, $`q = \max(2, \mathrm{next\_pow2}(e_0)) = 2^{\lg} \le 128`$) is repaired mostly by coordinates falling inside either a single aligned $`q`$-coset ($`h = 1`$) or two disjoint aligned $`(q / 2)`$-cosets ($`h = 2`$), standard Regime A-residual evaluates $`P_{\mathrm{known}}`$ via a full $`T`$-point forward transform over all $`K`$ sources. Instead, contracting surviving systematic packets directly into a **single $`q`$-row novel-basis accumulator** via Gray-code $`\mathbb{F}_{2^8}`$ sweeps avoids the $`O(T \log T)`$ full-domain transform altogether while allocating zero extra public workspace.

**Theorem 4.13 (Unsplit Narrow-q Aligned Repair-Grid Contraction).** *Let $`q = 2^{\lg} \ge \max(2, e_0)`$ with $`e_0 \le 128 \lt 256 \le T = 2^t`$, and let $`\tilde{D}_y := P(\omega_y) / R(\omega_y)`$ ($`y \in S_0`$) and $`u_r := L(\omega_r) / \big(s_t(\omega_r) R'(\omega_r)\big)`$ ($`r \in R_{\mathrm{set}}`$). Choose a repair grid $`\mathcal{G} \subset \mathbb{F}_{2^B} \setminus V_t`$ ($`B \in \{16, 32\}`$) of size $`q`$ in one of two shapes, partitioning $`R_{\mathrm{set}} = R_{\mathrm{grid}} \sqcup R_{\mathrm{rem}}`$ ($`R_{\mathrm{grid}} = R_{\mathrm{set}} \cap \mathcal{G}`$):*

- *Single aligned run ($`h = 1`$, $`m = q`$, $`d = \lg`$):* $`\mathcal{G} = \gamma_0 \oplus V_d`$, $`a := s_d(\gamma_0)`$, vanishing polynomial $`\Lambda(x) := s_d(x) \oplus a`$ ($`\Lambda'(x) \equiv 1`$).
- *Equal-2-run union ($`h = 2`$, $`m = q / 2`$, $`d = \lg - 1`$, $`q \ge 8`$):* $`\mathcal{G} = (\gamma_0 \oplus V_d) \sqcup (\gamma_1 \oplus V_d)`$ (disjoint cosets), $`a := s_d(\gamma_0)`$, $`b := s_d(\gamma_1) \neq a`$, vanishing polynomial $`\Lambda(x) := (s_d(x) \oplus a)(s_d(x) \oplus b)`$ ($`\Lambda'(x) \equiv a \oplus b \neq 0`$).

*Define the degree-$`\lt q`$ systematic contraction polynomial*

```math
A(x) := \bigoplus_{y \in S_0} \tilde{D}_y\,\frac{s_{\lg}(x) \oplus s_{\lg}(\omega_y)}{x \oplus \omega_y}
     = \bigoplus_{\text{aligned } [c,\, c + q) \subseteq [0, T)} \mathrm{IFFT}_{q,\, \omega_c}\!\big(\tilde{D}\vert_{[c,\, c + q)}\big)(x),
```

*and the degree-$`\lt q`$ target polynomial*

```math
J(x) := \bigoplus_{y \in S_0} \tilde{D}_y\,\frac{\Lambda(x)\, L(\omega_y) \oplus \Lambda(\omega_y)\, L(x)}{x \oplus \omega_y}
     \;\oplus\; \Lambda(x) \bigoplus_{r \in R_{\mathrm{grid}}} \frac{u_r\, P(\omega_r)}{x \oplus \omega_r}.
```

*Then:*

1. *(Nonvanishing denominator.)* Because $`\mathcal{G} \cap V_t = \varnothing`$ and $`V_d \subset V_t`$, $`\Lambda(\omega_\ell) \neq 0`$ for every $`\ell \in L_0`$.
2. *(Closed-form grid evaluation and interpolation.)* Writing $`A(x) = A_0(x) \oplus s_d(x) A_1(x)`$ and $`J(x) = J_0(x) \oplus s_d(x) J_1(x)`$ with $`\deg A_i, \deg J_i \lt m`$ when $`h = 2`$, define $`Z\vert_{\mathcal{G}}`$ by $`Z := A`$ ($`h = 1`$) or the closed-form pair

```math
Z_0 := A_0 \oplus (b \oplus 1) A_1 \quad \text{on } \gamma_0 \oplus V_d, \qquad
Z_1 := A_0 \oplus (a \oplus 1) A_1 \quad \text{on } \gamma_1 \oplus V_d \qquad (h = 2).
```

   *At every grid point $`x \in \mathcal{G}`$, $`J(x) = L(x)\, Z(x) \oplus \mathbf{1}_{x = \omega_r \in R_{\mathrm{grid}}}\, \Lambda'(\omega_r)\, u_r\, P(\omega_r)`$. For $`h = 1`$, one $`q`$-point shifted IFFT on $`\mathcal{G}`$ recovers $`J`$; for $`h = 2`$, two $`m`$-point shifted IFFTs recover $`Y_0 = J_0 \oplus a J_1`$ and $`Y_1 = J_0 \oplus b J_1`$, inverting without pivoting via*

```math
J_1 = (a \oplus b)^{-1}\big(Y_0 \oplus Y_1\big), \qquad J_0 = Y_0 \oplus a J_1.
```

3. *(Exact recovery with partial-coverage residual.)* Evaluating $`J`$ on $`L_0`$ and adding the $`n = \lvert R_{\mathrm{rem}} \rvert`$ unabsorbed repairs recovers every lost source packet identically:

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)\,\Lambda(\omega_\ell)}\left[\, J(\omega_\ell) \;\oplus\; \Lambda(\omega_\ell) \bigoplus_{r \in R_{\mathrm{rem}}} \frac{u_r\, P(\omega_r)}{\omega_\ell \oplus \omega_r} \right] \qquad (\forall\, \ell \in L_0).
```

*Proof.* (1) Any $`\omega_\ell \in V_t`$ and $`\gamma_i \notin V_t`$ satisfy $`\omega_\ell \oplus \gamma_i \notin V_t \supset V_d = \ker s_d`$, so $`s_d(\omega_\ell) \neq s_d(\gamma_i)`$ and $`\Lambda(\omega_\ell) \neq 0`$. (2) On every aligned block $`[c, c + q)`$, $`s_{\lg}`$ is constant on $`\omega_c \oplus V_{\lg}`$ with $`s'_{\lg} \equiv 1`$, so Lagrange interpolation gives $`\mathrm{IFFT}_{q, \omega_c}(\tilde{D}\vert_{[c, c+q)})(x) = \bigoplus_{y \in [c, c+q)} \tilde{D}_y (s_{\lg}(x) \oplus s_{\lg}(\omega_y)) / (x \oplus \omega_y)`; summing over all blocks yields $`A(x)`$. Because $`\deg \Lambda = q`$ and $`\deg L = e_0 \le q`$, every summand of $`J`$ is a polynomial of degree $`\lt q`$. For $`h = 1`$, evaluating at $`x \in \mathcal{G}`$ gives $`s_{\lg}(x) = a`$ and $`\Lambda(x) = 0`$, so $`A(x) = \bigoplus_{y \in S_0} \tilde{D}_y \Lambda(\omega_y) / (x \oplus \omega_y)`$. For $`h = 2`$, using $`s_{\lg}(x) = s_d(x)^2 \oplus s_d(x)`$ and $`K_y(x) := (s_d(x) \oplus s_d(\omega_y)) / (x \oplus \omega_y)`$ ($`\deg K_y \lt m`$) gives $`(s_{\lg}(x) \oplus s_{\lg}(\omega_y))/(x \oplus \omega_y) = (s_d(\omega_y) \oplus 1) K_y(x) \oplus s_d(x) K_y(x)`$, so $`A_0 = \bigoplus_y \tilde{D}_y (s_d(\omega_y) \oplus 1) K_y`$ and $`A_1 = \bigoplus_y \tilde{D}_y K_y`$. Therefore $`Z_0(x) = \bigoplus_y \tilde{D}_y (s_d(\omega_y) \oplus b) K_y(x)`$, which at $`x \in \gamma_0 \oplus V_d`$ ($`s_d(x) = a`$) equals $`\bigoplus_y \tilde{D}_y \Lambda(\omega_y) / (x \oplus \omega_y)`$; symmetry gives the identical expression for $`Z_1`$ on $`\gamma_1 \oplus V_d`$. At every $`x \in \mathcal{G}`$, $`\Lambda(x) = 0`$ leaves $`L(x) Z(x)`$ from the source sum, while the simple root at $`x = \omega_r \in R_{\mathrm{grid}}`$ contributes $`\Lambda'(\omega_r) u_r P(\omega_r)`$ (with $`\Lambda' \equiv 1`$ for $`h = 1`$ and $`\Lambda' = (s_d \oplus b) \oplus (s_d \oplus a) = a \oplus b \neq 0`$ for $`h = 2`$). Inverting the $`2 \times 2`$ system $`Y_0 = J_0 \oplus a J_1`$, $`Y_1 = J_0 \oplus b J_1`$ immediately yields $`J_1, J_0`$. (3) At every erasure $`x = \omega_\ell`$ ($`\ell \in L_0`$), $`L(\omega_\ell) = 0`$ annihilates the $`\Lambda(\omega_y) L(\omega_\ell)`$ term in $`J(\omega_\ell)`$, leaving $`\Lambda(\omega_\ell)`$ times the combined systematic and $`R_{\mathrm{grid}}`$ sums of Theorem 4.2(2); adding the $`R_{\mathrm{rem}}`$ residual and scaling by $`R(\omega_\ell) / (L'(\omega_\ell)\Lambda(\omega_\ell))`$ yields $`P(\omega_\ell)`$. $`\blacksquare`$

- **Gray-code $`\mathbb{F}_{2^8}`$ contraction & partial-coverage gate:** Grouping $`[0, K)`$ into aligned 256-packet sub-blocks lets every local $`q`$-point transform run in pure $`\mathbb{F}_{2^8}`$ arithmetic (`ifft_gf8` at local offset $`\omega_{c \mathbin{\&} 255}`$); iterating 256-packet origins in reflected Gray-code order flips one bit per origin step so each novel-basis accumulator translation applies only the active $`s_j(\Delta)`$ butterfly stages. Missing grid weights $`L(x)`$ for unoccupied slots $`x \in \mathcal{G} \setminus R_{\mathrm{grid}}`$ evaluate via one small $`p`$-point transform ($`p = \mathrm{next\_pow2}(e_0 + 1)`$) from `L_sys`. Because $`J`$ lives in a $`q`$-row L2-tiled slab ($`2 q + e_0`$ rows total, strictly inside existing `Workspace` with `+0 B` overhead), the fastpath preserves deterministic nominal regime classification and activates when $`\lvert R_{\mathrm{grid}} \rvert \ge \frac{3}{4} e_0`$ with bounded residual $`n \le 24`$ ($`h = 1`$) or $`n \le 16`$ ($`h = 2`$).

---

[← Ch. 5: Hermite Jets & (K+1) Check](05-mode1-jets-and-syndrome.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 7: Mode 2 Causal Streaming →](07-mode2-causal-streaming.md)
