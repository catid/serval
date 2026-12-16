# Chapter 5: Mode 1 Advanced — Hermite Jets, Supernodes, $`(K+1)`$ Verification & Multi-Stripe Plans

[← Ch. 4b: Locator & Epoch Proofs](04b-mode1-epoch-and-locator-proofs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 6: Adjoint & Fiber Quotients →](06-mode1-adjoint-and-fiber-interpolation.md)

> [!NOTE]
> **What you'll learn in this chapter:** Piecewise-linear incremental Tier-3 epoch pacing (§4.9.1), finite-band bivariate rational Hermite jets for isolated random-ID repair queries (§4.9.2, Theorem 4.8), radix-4 spectral supernodes and ragged dyadic partitions (§4.9.3), exact $`(K+1)`$-packet barycentric syndrome verification (§4.9.4, Theorem 4.9), and separable multi-stripe scalar geometry with $`O(1)`$-stack monotonic-threshold admission (§4.9.5, Theorem 4.10).

---

## 4.9 Advanced Block-Fountain Algorithms

### 4.9.1 Piecewise-Linear Incremental Tier-3 Epoch Rebase

Executing $`U_{b_{E+1}}`$ (Theorem 4.4) on the first repair of epoch $`E + 1`$ causes a periodic latency spike proportional to $`M L`$. Opt-in double-buffered incremental pacing removes that spike across uninterrupted eligible sequential Tier-3 traversal (all Tier-3 epochs $`E \ge 1`$ for $`T \ge 512`$, including fused $`T \gt 65{,}536`$ outer-group folds, plus $`E \ge 32`$ for $`2 \le T \le 256`$ when epoch buffers are active, and traversal-state lookahead for $`512 \le T \le 32{,}768`$) without changing any wire byte: while emitting from epoch $`E`$, the encoder advances $`U_{b_{E+1}}`$ in bounded micro-steps into a twin buffer and swaps in $`O(1)`$ at the epoch boundary (suppressing lookahead at $`E = 65{,}535`$ so coordinates never wrap past $`2^{32} - 1`$).

### 4.9.2 Sublinear Isolated Random-Repair Evaluation via Bivariate Rational Hermite Jets (Theorem 4.8)

In an exact-MDS systematic code $`G = [I_K \mid A]`$, every repair column of $`A`$ has full weight $`K`$. More generally, by the Lean-verified constant-read impossibility bound ([Theorem 10.1](10-serval-v2-formal-proofs.md#101-constant-read-low-ram-rateless-mds-impossibility-8-theorems)), any encoder (linear or nonlinear over a finite alphabet) storing $`M`$ packet-sized cells whose $`R`$ repair queries each read at most $`d`$ predetermined cells while guaranteeing recovery from every $`(K + t)`$-subset obeys

```math
R \binom{K - 1}{d} \le (K + t - 1) \binom{M}{d}.
```

Redundant preprocessing ($`M \gt K`$ stored cells) relaxes this barrier over the **finite indexed domain band $`2^9 \le T \le 2^{16}`$** via bivariate rational Hermite interpolation (related to [Bhargava et al., 2022](08-calibration-references-and-map.md#ref-bhargava2022); note that finite-band probe reductions on $`T \le 2^{16}`$ do not by themselves establish asymptotic sublinearity for unbounded $`T`$).

**Theorem 4.8 (Bivariate Rational Hermite Jet Index with Subfield-Image Compression).** *Factor $`T = m \cdot n`$ ($`m = 2^{\ell_m}, n = 2^{\ell_n}`$) and choose $`b \in [0, \min(5, \ell_m)]`$ with $`n \le 2^{8 - b}`$. By $`\bar{X}_{p + m q}(x) = \bar{X}_p(x)\bar{X}_q(s_{\ell_m}(x))`$, $`P(x) = F\big(x, s_b(s_{\ell_m - b}(x))\big)`$ where $`F(X, Y) := \sum_{p \lt m}\sum_{q \lt n} c_{p + m q} \bar{X}_p(X) \bar{X}_q(Y)`$. For every $`z \in \mathbb{F}_{2^{32}}`$:*

1. *(Rational parametrization over $`\mathbb{F}_{2^8}`$.)* Set $`y_{\mathrm{in}} := s_{\ell_m - b}(z)`$. Depending on whether $`z`$ lies in $`\mathbb{F}_{2^8}`$, $`\mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$, or $`\mathbb{F}_{2^{32}} \setminus \mathbb{F}_{2^{16}}`$ (where $`\{1, z, z^2, y_{\mathrm{in}}, z y_{\mathrm{in}}\}`$ are 5 vectors in 4-dim $`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^8}`$), there exist coprime $`A, B_1 \in \mathbb{F}_{2^8}[X]`$ with $`\deg A \le 2`$, $`\deg B_1 \le 1`$, $`B_1 \not\equiv 0`$, and $`y_{\mathrm{in}} = A(z) / B_1(z)`$ ($`B_1(z) \ne 0`$ for all $`z \notin \mathbb{F}_{2^8}`$).
2. *(Cleared-denominator univariate polynomial.)* Setting

```math
H(X) := B_1(X)^{2^b (n - 1)} F\!\left(X,\; s_b\!\left(\frac{A(X)}{B_1(X)}\right)\right)
```

   gives $`\deg H \lt D_{\mathrm{full}} := m + 2^{b + 1}(n - 1)`$ and $`P(z) = H(z) / B_1(z)^{2^b(n - 1)}`$ for all $`z \notin \mathbb{F}_{2^8}`$ (every repair coordinate when $`T \ge 512`$).
3. *(Subfield-image compression & pole chart.)* $`s_b(\mathbb{F}_{2^8}) = V_{8 - b}`$ shrinks finite ordinates to $`2^{8 - b}`$. At poles $`B_1(a) = 0`$ ($`A(a) \ne 0`$), setting $`u(Z) = B_1(a \oplus Z)/A(a \oplus Z)`$, $`P_b(u) = u^{2^b} s_b(1/u)`$, $`W(Z) = u(Z)^{2^b}/P_b(u(Z))`$, and $`F_\infty(X, W) = W^{n - 1} F(X, 1/W)`$ yields the pole-free chart $`H(a \oplus Z) = \big(A(a \oplus Z)^{2^b} P_b(u(Z))\big)^{n - 1} F_\infty(a \oplus Z, W(Z))`$.
4. *(Balanced Hermite reconstruction & 0-mul Hasse derivatives.)* Choosing balanced multiplicities $`r_a \in \{u, u + 1\}`$ summing to $`D = 256 u + v`$ with $`M(X) = \prod_{a \in \mathbb{F}_{2^8}}(X \oplus a)^{r_a}`$ and $`M_a(X) = M(X)/(X \oplus a)^{r_a}`$, precomputing bivariate Hasse derivatives $`F^{[i, j]}(a, y)`$ ($`i + j \lt r_a`$, zero field multiplies via $`\sigma_{k, d} = \sigma_{k-1, d} \oplus [2 \mid d]\sigma_{k-1, d/2}`$) over $`V_{8 - b} \cup \{\infty\}`$ reconstructs $`H(z)`$ in at most $`C = 256 \binom{u + 1}{2} + v(u + 1)`$ payload probes (storing $`(2^{8 - b} + 1) C`$ rows):

```math
H(z) = \bigoplus_{\substack{a \in \mathbb{F}_{2^8} \\ r_a > 0}} M_a(z) \left[\frac{H(a \oplus Z)}{M_a(a \oplus Z)} \bmod Z^{r_a}\right]_{Z = z \oplus a}.
```

*Proof.* (1) Linear algebra over $`\mathbb{F}_{2^8}`$ gives $`B_1(z) y_{\mathrm{in}} = A(z)`$ with $`\deg B_1 \le 1, \deg A \le 2`$; canceling $`\gcd(A, B_1)`$ leaves $`B_1(z) \ne 0`$ whenever $`z \notin \mathbb{F}_{2^8}`$. (2) $`\deg\big(B_1^{2^b} s_b(A/B_1)\big) \le 2^{b+1}`$ bounds $`\deg H \lt D_{\mathrm{full}}`$. (3) $`B_1^{2^b} = A^{2^b} P_b(u) W`$ transforms $`F`$ into $`F_\infty`$. (4) Pairwise coprimality of $`(X \oplus a)^{r_a}`$ and $`\deg H \lt D = \deg M`$ give exact CRT recovery. $`\blacksquare`$

At $`b = 0`$, splitting $`F = F_{\mathrm{low}} \oplus F_{\mathrm{res}}`$ at target degree budget $`D \lt D_{\mathrm{full}}`$ (`p + q + n - 1 < D`) trades jet-table RAM against probes monotonically across compact/balanced/fast tiers on $`2^9 \le T \le 2^{16}`$ (down to `507` probes at $`T = 16{,}384`$ and `1,527` at $`T = 65{,}536`$).

### 4.9.3 Radix-4 Spectral Supernodes and Ragged Dyadic Top Partition

- **Radix-4 spectral supernodes:** In a radix-4 merge on size-$`4Q`$ ($`4Q \ge 32`$), any child with degree $`Q/2 \lt d_c \le Q`$ returns its length-$`Q`$ evaluation spectrum on $`V_{\log_2 Q}`$ directly to the parent, saving its $`q = 0`$ forward transform and running one size-$`Q`$ IFFT only after quarter $`0`$.
- **Ragged dyadic top partition:** For $`T/2 \lt K \le 7T/8`$ ($`T \ge 16, Q = T/4`$), partitioning $`K`$ into $`m \in \{3, 4\}`$ blocks of sizes $`1 \le d_i \le Q`$ keeps all child trees within length-$`Q`$ transforms and evaluates $`A'_{\mathrm{full}}(r)`$ via one top-level radix-4 adjoint descent on $`V_{\log_2 T}`$ when eligible.

### 4.9.4 Exact (K+1)-Packet Barycentric Syndrome Verification (Theorem 4.9)

Adding **one** distinct packet turns any $`K`$ packets of v1 Mode 1 into a $`[K + 1, K, d_{\min} = 2]`$ MDS check code.

**Theorem 4.9 (Exact $`(K + 1)`$-Packet Shortened Barycentric Syndrome).** *Let $`C = S_0 \cup R_{\mathrm{phys}}`$ be the $`K`$ resident coordinates ($`L_0 = [0, K) \setminus S_0`$, $`e_0 = \lvert L_0 \rvert = \lvert R_{\mathrm{phys}} \rvert`$, locators $`L, R`$), and let $`(c^*, Y^*)`$ be any distinct $`(K + 1)`$-th packet at $`a^* = \omega_{c^*}`$. Over the smallest tier containing $`V_t \cup R_{\mathrm{phys}} \cup \{c^*\}`$, all $`K + 1`$ packets lie on a valid shortened codeword $`P`$ ($`P|_G \equiv 0`$) iff*

```math
\bigoplus_{m \in S_0} \frac{L(\omega_m)}{R(\omega_m)(\omega_m \oplus a^*)}\, P(\omega_m)
\;\oplus\;
\bigoplus_{r \in R_{\mathrm{phys}}} \frac{L(\omega_r)}{s_t(\omega_r) R'(\omega_r)(\omega_r \oplus a^*)}\, P(\omega_r)
\;\oplus\;
\lambda^* Y^* = 0,
```

*where $`\lambda^* = L'(a^*)/R(a^*)`$ if $`c^* \in L_0`$ and $`\lambda^* = L(a^*)/(s_t(a^*) R(a^*))`$ if $`c^* \ge T`$. At $`e_0 = 0`$, this simplifies to $`\bigoplus_{m=0}^{K-1} P(\omega_m)/(\omega_m \oplus a^*) \oplus Y^*/s_t(a^*) = 0`$ in $`O(K)`$ scalar ops.*

*Proof.* $`W(x) := s_t(x) R(x)(x \oplus a^*)/L(x)`$ is the monic vanishing polynomial of $`C \cup G \cup \{a^*\}`$ ($`\deg W = T + 1`$). Since $`P/W`$ has degree $`\le -2`$, its residue sum vanishes: $`\bigoplus_{p \in C \cup G \cup \{a^*\}} P(p)/W'(p) = 0`$. Since $`P|_G \equiv 0`$ and $`\lambda^* = 1/W'(a^*) \ne 0`$, the identity is both necessary and sufficient. $`\blacksquare`$

Any single protected-symbol corruption changes the syndrome by $`\Delta / W'(p) \ne 0`$ (probability `1` detection); multi-packet corruptions ($`e \ge 2`$) can cancel under $`d_{\min} = 2`$ and require extra packets or a cryptographic MAC.

### 4.9.5 Separable Multi-Stripe Scalar Geometry and the Monotonic-Threshold Admission Theorem (Theorem 4.10)

Separating $`S`$-independent scalar planning ($`C_s`$) from payload execution ($`C_p`$) amortizes setup across $`b`$ lockstep stripes by $`\frac{b(C_s + C_p)}{C_s + b C_p}`$.

**Theorem 4.10 (Monotonic-Threshold Logical Repair Retention).** *With $`c(r) = T + (r - K)`$ ($`r \ge K`$), scanning valid packet IDs $`p_0, \dots, p_{n-1}`$ under lowest-coordinate retention (logical repair pool $`R_{\mathrm{log}}`$ of capacity $`K`$; physical pool retaining all received systematic packets plus the $`e_0`$ smallest-coordinate repairs) after the earliest prefix $`i_0`$ with $`K`$ distinct packets satisfies, for all $`i \ge i_0`$ with $`R_{\mathrm{log}}(i_0) \ne \emptyset`$ and $`M_{\mathrm{log}}(i) := \max_{r \in R_{\mathrm{log}}(i)} c(r)`$:*
1. $`M_{\mathrm{log}}(i + 1) \le M_{\mathrm{log}}(i)`$ *(monotonically non-increasing);*
2. $`R_{\mathrm{log}}(i) = \{r = p_j \ge K : j \lt i \land c(r) \le M_{\mathrm{log}}(i)\}`$ *(characterized solely by $`M_{\mathrm{log}}`$);*
3. *The maximum physical coordinate $`M_{\mathrm{phys}} = \max R_{\mathrm{phys}} \le M_{\mathrm{log}}(n)`$ is found in $`\le 32`$ binary-search passes over $`[T, M_{\mathrm{log}}(n)]`$ in $`O(1)`$ stack space with zero heap allocation.*

*Proof.* Base $`i = i_0`$ holds by definition. For $`i \ge i_0`$, surplus repairs ($`c(r) \gt M_{\mathrm{log}}(i)`$) and systematic arrivals leave $`M_{\mathrm{log}}`$ unchanged, while fresh repairs $`c(r) \lt M_{\mathrm{log}}(i)`$ either grow $`R_{\mathrm{log}}`$ below $`M_{\mathrm{log}}(i)`$ or evict the unique maximum, strictly decreasing $`M_{\mathrm{log}}`$. Monotonicity ensures every $`r`$ with $`c(r) \le M_{\mathrm{log}}(i)`$ was admitted and never evicted (hence occurs at most once in $`[0, i)`$). Physical evictions likewise always remove the highest-coordinate resident repair, leaving the $`e_0`$ smallest coordinates of $`R_{\mathrm{log}}(n)`$, whose threshold $`M_{\mathrm{phys}}`$ is uniquely identified by binary-search counting. $`\blacksquare`$

---

[← Ch. 4b: Locator & Epoch Proofs](04b-mode1-epoch-and-locator-proofs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 6: Adjoint & Fiber Quotients →](06-mode1-adjoint-and-fiber-interpolation.md)
