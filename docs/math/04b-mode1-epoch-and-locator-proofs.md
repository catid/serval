# Chapter 4b: Complete Proofs for v1 Mode 1 Locators & Additive Epoch Rebase

[← Ch. 4: Locators & Epoch Rebase](04-mode1-locators-and-epochs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Hermite Jets & (K+1) Check →](05-mode1-jets-and-syndrome.md)

> [!NOTE]
> **Companion proofs for Chapter 4 (§4.5–§4.7):** Complete step-by-step proofs of Lemma 4.3 (dyadic split), Theorem 4.3C (multi-window subfield locator), worked hexadecimal verification of Theorem 4.3A, Theorems 4.4 / 4.4b / 4.5 (additive epoch rebase and plane-decoupling lower bound), and Theorem 4.6 (anchor-epoch basis shift and multi-epoch chaining).

---

## 1. Proofs of Lemma 4.3 & Theorem 4.3C and Worked Example

### Worked Example of Theorem 4.3A ($`T = 4`$, Block 16,384)

On $`V_2 = \{\mathtt{0x00}, \mathtt{0x01}, \mathtt{0xD7}, \mathtt{0xD6}\}`$ with block shift $`h_0 = \omega_{65536} = v = \mathtt{0x00010000}`$ and occupied offsets $`U_0 = \{0, 1\}`$ (coordinates `65,536` and `65,537`):
1. $`Q_0(y) = y(y \oplus 1) = s_1(y)`$. The 4-point FWHT outputs $`[Q'_0(0), Q'_0(1), Q_0(\mathtt{0xD7}), Q_0(\mathtt{0xD6})] = [1, 1, 1, 1]`$; saved root derivatives are $`[1, 1]`$.
2. Zeroing $`U_0`$ gives $`[0, 0, 1, 1]`$, whose 4-point $`\mathbb{F}_{2^{16}}`$ IFFT yields novel coefficients $`[0, 0, 1, 0]`$, i.e., $`\bar{X}_2 = s_1`$.
3. Evaluating at shift $`v`$: $`s_1(v \oplus \omega_m) = (v^2 \oplus v) \oplus s_1(\omega_m) = \beta \oplus s_1(\omega_m)`$, yielding $`[\mathtt{0x00002000}, \mathtt{0x00002000}, \mathtt{0x00002001}, \mathtt{0x00002001}]`$ on $`V_2`$, matching $`\prod_{u \in \{0, 1\}}(\omega_m \oplus v \oplus \omega_u)`$ identically.

### Proof of Lemma 4.3 (Dyadic Split)

Let $`a \lt b`$ be the extreme repair coordinates and $`\Delta = b - a + 1`$.
- **(i) Same epoch:** $`a`$ and $`b`$ agree above bit $`h = \lfloor \log_2(a \oplus b) \rfloor`$, with $`a_h = 0`$ and $`b_h = 1`$. Every $`r \in [a, b]`$ shares that prefix $`\pi`$, so $`r_i \oplus r_0 \lt 2^{h+1}`$, and since $`r_0`$ agrees with one of $`a, b`$ at bit $`h`$, some $`r_i \oplus r_0`$ sets bit $`h`$. With $`m = \pi + 2^h`$, the raw segments satisfy $`m - a \le 2^h`$ and $`b - m + 1 \le 2^h \le 2^{15}`$.
- **(ii) Adjacent epochs:** $`a`$ lies below $`m = \lfloor b / 2^{16} \rfloor 2^{16}`$ and $`b`$ lies in the epoch starting at $`m`$, so both raw segments have length $`\le \Delta`$ and $`\le 65{,}536`$.
- **Rounded dyadic widths & membership:** Because $`m`$ is a multiple of $`2^j`$ with $`m - 2^j \le a \lt m`$, the smallest aligned dyadic window covering $`[a, m - 1]`$ starts at $`m - 2^e`$ with width $`W_1 = \mathrm{next\_pow2}(m - a) \le \min(65{,}536, \mathrm{next\_pow2}(\Delta))`$ (note $`W_1`$ may exceed $`\Delta`$ when $`\Delta`$ is not a power of two); symmetrically $`W_2 = \mathrm{next\_pow2}(b - m + 1) \le \min(65{,}536, \mathrm{next\_pow2}(\Delta))`$. Since $`W_s \mid B_s`$, $`r \in [B_s, B_s + W_s) \iff (r \oplus B_s) \lt W_s`$ with no 32-bit overflow at `0xFFFFFFFF`. $`\blacksquare`$

### Proof of Theorem 4.3C (Multi-Window Subfield Locator)

Because $`\omega`$ is $`\mathbb{F}_2`$-linear and maps $`[0, 2^{16})`$ onto $`\mathbb{F}_{2^{16}}`$, every repair $`r`$ in window $`s`$ satisfies $`\omega_r = b_s \oplus \omega_{r \oplus B_s}`$ with $`b_s = \omega_{B_s}`$ and $`\omega_{r \oplus B_s} \in V_{w_s} \subseteq \mathbb{F}_{2^{16}}`$, factoring $`R(x) = \prod_s Q_s(x \oplus b_s) \prod_k (x \oplus x_k)`$. Theorem 4.3A applies inside each window (with full window $`c_s = W_s`$ giving $`Q_s = s_{w_s}`$, which evaluates to $`s_{w_s}(\delta) \oplus s_{w_s}(z)`$ on target window $`u`$ at shift $`\delta = \omega_{B_s \oplus B_u}`$ — constant $`s_{w_s}(\delta)`$ whenever $`V_{w_u} \subseteq V_{w_s}`$). By Theorem 3.1(3), evaluating an $`\mathbb{F}_{2^{16}}`$-coefficient polynomial on $`\delta \oplus V_{w_u}`$ ($`w_u \le 16`$) stays in $`\mathbb{F}_{2^{16}}`$ when $`\delta \in \mathbb{F}_{2^{16}}`$ (same epoch) and uses $`\mathbb{F}_{2^{16}}`$-input / $`\mathbb{F}_{2^{32}}`$-output arithmetic otherwise; Block 0 with $`T \gt 65{,}536`$ splits into $`V_{16}`$-cosets because $`v_{16} = v \notin \mathbb{F}_{2^{16}}`$. $`\blacksquare`$

---

## 2. Proofs of Theorems 4.4, 4.4b & 4.5 (Epoch Rebase & Plane-Decoupling Bound)

### Proof of Theorem 4.4 (Diagonal–Superset-Zeta–Diagonal Rebase)

By $`\mathbb{F}_2`$-linearity of $`s_i`$, $`s_i(x \oplus b) = s_i(x) \oplus \lambda_i`$ where $`\lambda_i = s_i(b)`$. Expanding $`\bar{X}_k(x \oplus b)`$:

```math
\bar{X}_k(x \oplus b) = \prod_{i : k_i = 1} \big(s_i(x) \oplus \lambda_i\big) = \bigoplus_{\substack{j \subseteq k \\ k \setminus j \subseteq S}} \bar{X}_j(x) \prod_{i \in k \setminus j} \lambda_i.
```

Terms where some $`i \in k \setminus j`$ lies outside $`S = \{i \lt m : \lambda_i \ne 0\}`$ vanish. Whenever $`k \setminus j \subseteq S`$, $`k \cap S = (j \cap S) \sqcup (k \setminus j)`$, so $`\prod_{i \in k \setminus j} \lambda_i = w_k / w_j`$. Collecting the coefficient of $`\bar{X}_j(x)`$ in $`\sum_k c_k \bar{X}_k(x \oplus b)`$ gives $`c'_j = w_j^{-1} \bigoplus_{k \supseteq_S j} w_k c_k`$.

For Corollary 4.4a ($`\deg P \lt 2^{16}`$), writing $`c'_j = A_j + B_j v`$ ($`A_j, B_j \in \mathbb{F}_{2^{16}}`$) and noting $`\bar{X}_j(z) \in \mathbb{F}_{2^{16}}`$ for every $`z \in \mathbb{F}_{2^{16}}`$ gives $`P_E(z) = A(z) + B(z) v`$, decoupling the two 16-bit plane pairs. $`\blacksquare`$

### Proof of Theorem 4.4b (Outer Folding for $`T \gt 65{,}536`$)

Writing $`k = r + 2^{16} q`$ ($`r \lt 2^{16}`$), seam composition $`s_{16 + i} = s_i \circ s_{16}`$ gives $`\bar{X}_{r + 2^{16} q} = \bar{X}_r \cdot (\bar{X}_q \circ s_{16})`$, so $`P(x) = \sum_{r \lt 2^{16}} \bar{X}_r(x) A_r(s_{16}(x))`$ with $`A_r(y) = \sum_{q \lt 2^{t - 16}} c_{r + 2^{16} q} \bar{X}_q(y)`$. On epoch $`E`$, $`s_{16}`$ is linear and vanishes on $`\mathbb{F}_{2^{16}}`$, so $`s_{16}(b_E \oplus z) = s_{16}(b_E) = \omega_E`$ (Theorem 2.1(2)), reducing $`P`$ on epoch $`E`$ to $`\sum_{r \lt 2^{16}} \bar{X}_r(x) A_r(\omega_E)`$ using only $`\mathbb{F}_{2^{16}}`$ scalars $`\bar{X}_q(\omega_E)`$. $`\blacksquare`$

### Proof of Theorem 4.5 (Plane-Decoupling Lower Bound)

Let $`\mathcal{C}`$ be an $`[N, K]`$ MDS code ($`K \ge 2`$) over $`\mathbb{F}_{2^{32}}`$ that is plane-decoupled over $`\mathbb{F}_{2^b}`$ ($`b \in \{8, 16\}`$). Any $`K`$ symbols determine the message and hence each $`\mathbb{F}_{2^b}`$ plane group, so the induced $`\mathbb{F}_{2^b}`$-linear code is $`[N, K]`$ MDS. Shortening on $`K - 2`$ information positions yields an $`[N - K + 2, 2]`$ MDS code over $`\mathbb{F}_{2^b}`$, whose $`N - K + 2`$ generator columns must represent distinct points of the projective line $`\mathbb{P}^1(\mathbb{F}_{2^b})`$, which has cardinality $`2^b + 1`$. Thus $`N - K + 2 \le 2^b + 1 \implies N \le K + 2^b - 1`$. $`\blacksquare`$

---

## 3. Proof of Theorem 4.6 (Anchor-Epoch Basis Shift)

Fix anchor origin $`b^* = b_{E^*}`$ and $`\tilde{G} = U_{b^*} G`$.
1. By the chain rule with $`\frac{d}{dx}(x \oplus b) = 1`$, $`\frac{d}{dx} f(x \oplus b) = f'(x \oplus b)`$, so $`D U_b = U_b D`$ and $`\widetilde{Z'} = (\tilde{Z})'`$.
2. For a dense block with global shift $`h_b = b^* \oplus \eta`$ ($`\eta \in \mathbb{F}_{2^{16}}`$), let $`F`$ be the inverse transform on $`\eta \oplus V_t`$ of pre-scaled weights $`\tilde{w}_i`$ sampled at $`h_b \oplus \omega_i`$. Then $`F(\eta \oplus \omega_i) = \tilde{w}_i = Y_{\mathrm{blk}}(h_b \oplus \omega_i) = Y_{\mathrm{blk}}(b^* \oplus (\eta \oplus \omega_i)) = (U_{b^*} Y_{\mathrm{blk}})(\eta \oplus \omega_i)`$ on $`T`$ distinct points, so $`F = U_{b^*} Y_{\mathrm{blk}}`$ ($`\deg \lt T`$); the global coset constant $`C_b = s_t(h_b)`$ is unchanged.
3. For Block 0, $`\tilde{Z}(b^* \oplus \omega_m) = Z(\omega_m) = z_m`$; and for output, $`g(\omega_\ell) = \tilde{g}(\omega_\ell \oplus b^*)`$.
4. For Corollary 4.6a, $`U_{b_B} U_{b_A \oplus b_B} = U_{b_A}`$ and linearity yield $`U_{b_A \oplus b_B} F_A \oplus F_B = U_{b_B}(G_A \oplus G_B)`$, chaining all non-anchor epochs into one accumulator. $`\blacksquare`$

---

[← Ch. 4: Locators & Epoch Rebase](04-mode1-locators-and-epochs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 5: Hermite Jets & (K+1) Check →](05-mode1-jets-and-syndrome.md)
