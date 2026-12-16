# Chapter 4: Mode 1 Locators, Additive Epoch Rebase & Multi-Epoch Decoding

[← Ch. 3: Mode 1 Core & Swap-Ratio](03-mode1-core-and-swap-ratio.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4b: Locator & Epoch Proofs →](04b-mode1-epoch-and-locator-proofs.md)

> [!NOTE]
> **What you'll learn in this chapter:** How end-around-carry Fast Walsh–Hadamard Transforms (FWHT) and shifted 16-bit subfield decompositions accelerate v1 Mode 1 Tier-2/Tier-3 locator evaluation (Theorems 4.3A–C), how translating $`P`$ once per `65,536`-packet epoch keeps high-horizon emission in $`\mathbb{F}_{2^{16}}`$ (Theorems 4.4–4.5), and how anchor-epoch chaining decodes windows straddling multiple epochs (Theorem 4.6 & Proposition 4.7).

---

## 4.5 Erasure and Repair Locators

### 4.5.1 End-Around-Carry FWHT Modulo 255 and 65,535

Over $`\mathbb{F}_{2^w}`$ ($`w \in \{8, 16\}`$, $`M = 2^w - 1`$), discrete logarithms turn locator products into XOR-convolutions modulo $`M`$. For root set $`E \subseteq [0, N)`$ ($`N = 2^k \le 2^w`$) and shift $`\gamma`$, set $`g_\gamma[d] = \log(\gamma \oplus \omega_d)`$ ($`g_\gamma[d] = 0`$ when $`\gamma \oplus \omega_d = 0`$). Then

```math
h_\gamma[m] = \sum_{e \in E} g_\gamma[m \oplus e] \pmod{M}
```

evaluates $`L(\gamma \oplus \omega_m)`$ off roots and $`L'(\gamma \oplus \omega_m)`$ on roots (the sentinel $`0`$ skips the self-term) as $`g_w^{h_\gamma[m]}`$ ($`g_8 = \mathtt{0x02}`$, $`g_{16} = \mathtt{0x0104}`$) via Walsh–Hadamard transforms over $`\mathbb{Z}_M`$ ([Didier, 2009](08-calibration-references-and-map.md#ref-didier2009); [Tang–Han–Chen, 2026](08-calibration-references-and-map.md#ref-thc2026)).

- **Inverse of $`N`$:** $`N^{-1} \equiv 2^{(w - (k \bmod w)) \bmod w} \pmod{M}`$, folded into cached kernel spectra.
- **Canonical end-around carry:** Keeping every butterfly output canonical in $`[0, M - 1]`$ avoids 32-bit overflow at $`N = 65{,}536`$ ($`s = x + y`$, $`d = (x - y) \bmod 2^{32}`$):

```math
\mathrm{add}_M(x, y) = \big(s + ((s + 1) \gg w)\big) \mathbin{\&} M, \qquad \mathrm{sub}_M(x, y) = \big(d - (d \gg 31)\big) \mathbin{\&} M.
```

- **Two-block linearity:** Repairs across two aligned blocks need at most 13 FWHTs instead of 27 (9 when $`e_0 = T`$, since $`L = s_t`$ needs no transform).

### 4.5.2 Shifted 16-Bit Subfield Tier-3 Locators (Theorems 4.3A and 4.3B)

**Theorem 4.3A (One- and Two-Block Subfield Locator Collapse, $`T \le 65{,}536`$).** *Let a touched aligned repair block $`b`$ have 32-bit shift $`h_b = \omega_{\mathrm{blk}_b \cdot T}`$ and local occupied offsets $`U_b \subseteq [0, T)`$ ($`c_b = \lvert U_b \rvert`$). Define the translated $`\mathbb{F}_{2^{16}}`$ factor*

```math
Q_b(y) = \prod_{u \in U_b} (y \oplus \omega_u) \in \mathbb{F}_{2^{16}}[y], \qquad R_b(x) = Q_b(x \oplus h_b).
```

*Evaluation splits into three exclusive cases (active when $`e_0 \ge \max(64, T \gg 6)`$):*
- *Empty ($`c_b = 0`$):* $`Q_b \equiv 1`$.
- *Full ($`c_b = T`$):* $`Q_b = s_t = \bar{X}_T`$ with home derivative $`1`$ and cross-block constant $`s_t(d)`$ (never routed through the partial case, which would zero all $`T`$ samples).
- *Partial ($`0 \lt c_b \lt T`$, $`\deg Q_b \lt T`$):* (1) one zero-shift $`\mathbb{F}_{2^{16}}`$ FWHT yields $`Q'_b(\omega_u) = R'_b(h_b \oplus \omega_u)`$ on $`U_b`$ and $`Q_b(\omega_u)`$ off $`U_b`$; (2) zeroing $`U_b`$ and running one $`\mathbb{F}_{2^{16}}`$ IFFT gives novel coefficients of $`Q_b`$; (3) one top-down transform of those $`\mathbb{F}_{2^{16}}`$ coefficients at 32-bit shift ($`h_b`$ onto Block 0, $`h_0 \oplus h_1`$ across blocks) evaluates $`Q_b`$ elsewhere (no full $`\mathbb{F}_{2^{32}}`$ products on the first Tier-3 block by Theorem 3.1(3)).

**Theorem 4.3B ($`V_{16}`$-Coset Decomposition for $`T \in \{131{,}072, 262{,}144\}`$).** *Splits each touched $`T`$-block into $`C = T / 65{,}536 \in \{2, 4\}`$ cosets of $`V_{16}`$ ($`\eta_c = \omega_{c \cdot 2^{16}}`$), applying Theorem 4.3A inside each 65,536-point subcoset and interpolating/evaluating partial enclosing $`T`$-blocks via length-$`T`$ $`\mathbb{F}_{2^{32}}`$ transforms (gated on $`e_0 \ge T/32`$ for one block, $`e_0 \ge \lfloor T/24 \rfloor`$ for two).*

### 4.5.3 Multi-Window Dyadic Subfield Locators (Theorem 4.3C)

Unaligned late-join repair windows straddling `2^15`, `2^16`, `2^20`, or `0xFFFF0000` can touch three or more aligned $`T`$-blocks.

**Lemma 4.3 (Dyadic Split).** *Let $`a \lt b`$ be the extreme repair coordinate indices and $`\Delta = b - a + 1`$. (i) Within one epoch, let $`h = \lfloor \log_2(a \oplus b) \rfloor`$ and split at $`m = \lfloor b / 2^h \rfloor 2^h`$. (ii) Across two adjacent epochs, split at $`m = \lfloor b / 2^{16} \rfloor 2^{16}`$. Both raw segments $`[a, m - 1]`$ and $`[m, b]`$ have lengths $`\le \Delta`$ and $`\le 65{,}536`$, and their smallest covering aligned dyadic windows $`[B_s, B_s + W_s)`$ ($`W_s = 2^{w_s}`$) have rounded widths $`\mathrm{next\_pow2}(m - a)`$ and $`\mathrm{next\_pow2}(b - m + 1)`$, each at most $`\min(65{,}536, \mathrm{next\_pow2}(\Delta))`$ (note rounded widths may exceed $`\Delta`$ up to $`\mathrm{next\_pow2}(\Delta)`$). Membership is wraparound-free: $`(r \oplus B_s) \lt W_s`$.*

**Theorem 4.3C (Multi-Window Subfield Locator).** *Whenever repairs partition into $`\le 4`$ aligned dyadic windows ($`W_s \le 65{,}536`$) plus $`\le 32`$ stray and $`\le 64`$ directly handled points (falling back to Theorem 4.3B or the subproduct tree otherwise), factoring*

```math
R(x) = \prod_s Q_s(x \oplus b_s) \cdot \prod_k (x \oplus x_k), \qquad Q_s(y) = \prod_{r \in \text{window } s}(y \oplus \omega_{r \oplus B_s}) \in \mathbb{F}_{2^{16}}[y]
```

*runs $`\mathbb{F}_{2^{16}}`$ FWHTs/IFFTs on partial windows ($`1 \lt c_s \lt W_s`$), uses closed-form $`s_{w_s}`$ on full windows ($`c_s = W_s`$), and cross-evaluates windows strictly in $`\mathbb{F}_{2^{16}}`$ within an epoch (or $`\mathbb{F}_{2^{16}}`$-input / $`\mathbb{F}_{2^{32}}`$-output across epochs, splitting Block 0 into $`V_{16}`$-cosets when $`T \gt 65{,}536`$), producing bit-identical values to the subproduct tree.* (*Proofs and worked example in [Ch. 4b §1](04b-mode1-epoch-and-locator-proofs.md#1-proofs-of-lemma-43--theorem-43c-and-worked-example).*)

---

## 4.6 Horizon-Free Tier-2 Emission: The Additive Epoch Rebase

Partition coordinates into `65,536`-coordinate epochs $`E = \lfloor c / 2^{16} \rfloor`$: $`\omega_c = b_E \oplus z`$ with $`b_E = \omega_{E \cdot 2^{16}}`$ and $`z = \omega_{c \bmod 2^{16}} \in V_{16} = \mathbb{F}_{2^{16}}`$. Let $`(U_b f)(x) = f(x \oplus b)`$.

**Theorem 4.4 (Diagonal–Superset-Zeta–Diagonal Rebase).** *For $`P = \sum_{k \lt 2^m} c_k \bar{X}_k`$ ($`m \le 32`$) and $`b \in \mathbb{F}_{2^{32}}`$, set $`\lambda_i = s_i(b)`$, $`S = \{i \lt m : \lambda_i \ne 0\}`$, and $`w_k = \prod_{i \in S,\, k_i = 1} \lambda_i`$. Then $`U_b P = \sum_j c'_j \bar{X}_j`$ with $`U_b = \mathrm{diag}(w)^{-1} Z_S \mathrm{diag}(w)`$:*

```math
c'_j = w_j^{-1} \bigoplus_{k \supseteq_S j} w_k c_k \qquad (0 \le j < 2^m).
```

- **Corollary 4.4a (Plane Decoupling):** For $`\deg P \lt 2^{16}`$, writing $`P_E = U_{b_E} P = A(z) + B(z) v`$ ($`A, B \in \mathbb{F}_{2^{16}}[z]`$) decouples the four planes into two independent $`\mathbb{F}_{2^{16}}`$ polynomials across all 65,536 coordinates of epoch $`E`$ via $`\Phi_{16}`$ transforms (early small-domain epochs $`T \le 256, E \lt 32`$ remain on direct transforms).
- **Theorem 4.4b (Outer Folding for $`T \gt 65{,}536`$):** For $`17 \le t \le 24`$, $`P(x) = \sum_{r \lt 2^{16}} \bar{X}_r(x) A_r(s_{16}(x))`$ folds onto degree $`\lt 2^{16}`$ on epoch $`E`$ via $`s_{16}(b_E \oplus z) = \omega_E`$ in $`2^{t-16} - 1`$ $`\mathbb{F}_{2^{16}} \times \mathbb{F}_{2^{32}}`$ products per row before rebasing by $`b_E`$.
- **Lemma 4.4c (Persistent Leaf Traversal):** Splitting $`M = \min(T, 2^{16}) \ge 512`$ into 256-point leaves executes **outer** stages ($`\mathrm{st} \ge 8`$) with $`\mathbb{F}_{2^8}`$ twiddles (`128(log2 M - 8)` pairs/leaf amortized via DFS), while shifted 256-point leaves use $`\mathbb{F}_{2^{16}}`$ twiddles.
- **Theorem 4.5 (Plane-Decoupling Lower Bound):** Any $`[N, K]`$ MDS code over $`\mathbb{F}_{2^{32}}`$ ($`K \ge 2`$) that is plane-decoupled over $`\mathbb{F}_{2^b}`$ ($`b \in \{8, 16\}`$) satisfies $`N \le K + 2^b - 1`$ — proving no single fixed $`\mathbb{F}_{2^{16}}`$-decoupled representation can cover $`2^{32}`$ coordinates; epoch rebasing runs within a factor $`1 + (K - 1)/65{,}536`$ of this limit. (*Proofs in [Ch. 4b §2](04b-mode1-epoch-and-locator-proofs.md#2-proofs-of-theorems-44-44b--45-epoch-rebase--plane-decoupling-bound).*)

---

## 4.7 Horizon-Free Decoding Across Epochs

### 4.7.1 Anchor-Epoch Basis Shift (Theorem 4.6)

**Theorem 4.6 (Anchor-Epoch Basis Shift) & Corollary 4.6a (Chained Multi-Epoch Accumulation).** *Fixing anchor epoch $`E^*`$ with origin $`b^* = b_{E^*}`$ and representing every accumulated polynomial $`G`$ by $`\tilde{G} = U_{b^*} G`$: (1) formal differentiation commutes with translation ($`D U_b = U_b D`$); (2) every dense block in $`E^*`$ ($`h_b = b^* \oplus \eta`$, $`\eta \in \mathbb{F}_{2^{16}}`$, $`T \le 65{,}536`$) runs two decoupled $`\mathbb{F}_{2^{16}}`$ plane-pair inverse transforms at shift $`\eta`$ with global factor $`C_b = s_t(h_b)`$; (3) multiple epochs chain into one accumulator via $`U_{b_A \oplus b_B} F_A \oplus F_B = U_{b_B}(G_A \oplus G_B)`$ (at most one rebase per non-anchor epoch); and (4) output reads erasures via one forward transform of $`\tilde{g}`$ at shift $`b^*`$.* (*Proof in [Ch. 4b §3](04b-mode1-epoch-and-locator-proofs.md#3-proof-of-theorem-46-anchor-epoch-basis-shift).*)

### 4.7.2 Direct Fusion of a Few Sparse Repairs (Proposition 4.7)

**Proposition 4.7 (Dense Decode with Direct Sparse Terms).** *Splitting repairs into dense blocks (absorbed into $`g`$) and $`k_s \le \tau_{\mathrm{sp}}`$ clipped sparse points $`r_1, \dots, r_{k_s}`$ fuses the sparse term as one $`e_0 \times k_s`$ Cauchy product per output tile:*

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[\, g(\omega_\ell) \;\oplus\; \bigoplus_{j=1}^{k_s} \frac{w_{r_j}}{\omega_\ell \oplus \omega_{r_j}} \right], \qquad w_r = \frac{P(\omega_r) L(\omega_r)}{s_t(\omega_r) R'(\omega_r)}.
```

## 4.8 Memory Independence of the Horizon and Thread-Independent Determinism

Encoder memory is $`O(T L)`$ plus aligned-coset/epoch plane-pair buffers ($`M = \min(T, 2^{16})`$); decoder memory is $`O(T L)`$ plus $`K(\lceil \log_2 K \rceil + 2) + (2K + 1)`$ scalar-tree coefficients and $`4T(\log_2 T + 2)`$ sparse-frequency elements — strictly independent of the largest received coordinate up to $`2^{32} - 1`$. All outputs are bit-identical across thread counts and ISA backends ([code_math.md §4.8](../../code_math.md#48-workspace-formulas)).

---

[← Ch. 3: Mode 1 Core & Swap-Ratio](03-mode1-core-and-swap-ratio.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4b: Locator & Epoch Proofs →](04b-mode1-epoch-and-locator-proofs.md)
