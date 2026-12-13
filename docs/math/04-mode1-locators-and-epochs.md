# Chapter 4: Mode 1 Locators, Additive Epoch Rebase & Multi-Epoch Decoding

[← Ch 3: Mode 1 Core & Swap-Ratio](03-mode1-core-and-swap-ratio.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch 5: Hermite Jets & (K+1) Check →](05-mode1-jets-and-syndrome.md)

> [!NOTE]
> **What you'll learn in this chapter:** How discrete-log Fast Walsh–Hadamard Transforms (FWHT) and shifted 16-bit subfield decompositions accelerate Tier-2 and Tier-3 locator evaluation, how translating the code polynomial once per `65,536`-packet epoch keeps repair emission in `GF(2¹⁶)` across all four billion coordinates, and how anchor-epoch chaining decodes windows straddling multiple epochs.

---

## 4.5 Erasure and Repair Locators

### 4.5.1 End-Around-Carry FWHT Modulo 255 and 65,535

Over `GF(2^w)` (`w in {8, 16}`, `M = 2^w - 1`), discrete logarithms turn locator products into XOR-convolutions modulo `M`. For a root set `E subseteq [0, N)` (`N = 2^k <= 2^w`) and shift $`\gamma`$, set $`g_\gamma[d] = \log(\gamma \oplus \omega_d)`$, and $`g_\gamma[d] = 0`$ when $`\gamma \oplus \omega_d = 0`$. Then

```math
h_\gamma[m] = \sum_{e \in E} g_\gamma[m \oplus e] \pmod{M}
```

evaluates $`L(\gamma \oplus \omega_m)`$ off the roots and $`L'(\gamma \oplus \omega_m)`$ on the roots (the self-term is skipped by the sentinel `0`) as $`g_w^{\,h_\gamma[m]}`$, where `g_w` is the primitive element of the selected field (`g = 0x03` for `w = 8`, `g_16 = 0x0108` for `w = 16`), using Walsh–Hadamard transforms over $`\mathbb{Z}_M`$ ([Didier, 2009](08-calibration-references-and-map.md#ref-didier2009), with the shorter-transform refinement of [Tang–Han–Chen, 2026](08-calibration-references-and-map.md#ref-thc2026)).

- **Inverse of `N`.** Since $`2^w \equiv 1 \pmod M`$, $`N^{-1} \equiv 2^{(w - (k \bmod w)) \bmod w} \pmod M`$; it is folded into the cached kernel spectra.
- **Canonical end-around carry.** For `N = 65,536` unreduced sums would reach `65,534 * 65,536 > 2^31`. Keep every butterfly output canonical in `[0, M - 1]` with unsigned 32-bit arithmetic and logical shifts, where `s = x + y` and `d = (x - y) mod 2^32`:

```math
\mathrm{add}_M(x, y) = \big( s + ((s + 1) \gg w) \big) \,\&\, M, \qquad \mathrm{sub}_M(x, y) = \big( d - (d \gg 31) \big) \,\&\, M .
```

  Pointwise products `p = xy <= 65,534^2 < 2^32` reduce via $`(p \,\&\, M) + (p \gg w) \le 2M - 3`$ followed by one conditional subtraction of `M` when the result is at least `M`.
- **Two-block linearity.** For repairs in two aligned blocks, linearity of the log-domain convolution needs only 3 mask transforms, at most 4 kernel transforms (fewer when cached kernel spectra apply: one for shift `0` and one for shift $`\omega_T`$ — absolute block 1 — which also serves a pair of blocks whose relative shift is $`\omega_T`$), and 6 inverse transforms: 13 FWHTs instead of 27, and 9 when `e_0 = T` (then `L = s_t` needs no transform).

### 4.5.2 Shifted 16-Bit Subfield Tier-3 Locators (Theorems 4.3A and 4.3B)

In Tier 3, computing `R` and `R'` with an `GF(2^32)` subproduct tree dominated the pre-optimization decode at large `K`: an inferred 95.7% of wall time at `K = 65,536` and 75.4% at `K = 262,144` (`S = 1408` B, 50% loss), although every repair set touched only one or two aligned blocks.

**Theorem 4.3A (One- and Two-Block Subfield Locator Collapse, `T <= 65,536`).** *Let a touched aligned repair block `b` have 32-bit shift $`h_b = \omega_{\mathrm{blk}_b \cdot T}`$ and local occupied offsets `U_b subseteq [0, T)`, `c_b = |U_b|`. Define the translated local factor over the 16-bit subfield,*

```math
Q_b(y) = \prod_{u \in U_b} \big( y \oplus \omega_u \big) \in \mathbb{F}_{2^{16}}[y], \qquad R_b(x) = Q_b(x \oplus h_b).
```

*Because $`(h_b \oplus \omega_u) \oplus (h_b \oplus \omega_{u'}) = \omega_u \oplus \omega_{u'} \in \mathbb{F}_{2^{16}}`$, evaluation splits into three exclusive cases:*

- *Empty (`c_b = 0`): $`Q_b \equiv 1`$; its cross-block contribution is `1`.*
- *Full (`c_b = T`): $`Q_b = s_t = \bar{X}_T`$; its home derivative is `1`, and its value on another block at relative shift $`d \notin V_t`$ is the constant `s_t(d)`, evaluated in `GF(2^32)`. A full coset must never be routed through the partial case: zeroing all `T` samples would interpolate the zero polynomial instead of $`\bar{X}_T`$, turning for example $`s_{16}(\omega_{65536}) = 1`$ into `0`.*
- *Partial (`0 < c_b < T`, so `deg Q_b = c_b < T`):*
  1. *One zero-shift `GF(2^16)` log-domain convolution, using two FWHTs and a cached kernel spectrum, gives $`Q'_b(\omega_u) = R'_b(h_b \oplus \omega_u)`$ on `U_b` and $`Q_b(\omega_u)`$ off `U_b`; the root derivatives are saved.*
  2. *Zeroing the occupied slots and one `GF(2^16)` inverse transform give the novel coefficients of `Q_b`.*
  3. *A top-down transform of these `GF(2^16)` coefficients at the full 32-bit relative shift (`h_b` onto Block 0, $`h_0 \oplus h_1`$ between the blocks) evaluates `Q_b` elsewhere; by Theorem 3.1(3) the first Tier-3 block needs no full `GF(2^32)` product. For the roadmap workload `T = 65,536`, `e_0 = 32,671`, one block, the two shifted transforms together need about 1.05 million mostly `GF(2^8)`/`GF(2^16)` multiplications, against an estimated 4.97 million `GF(2^32)` multiplications for the repair-locator tree alone.*

*This path applies when $`e_0 \ge \max(64, T \gg 6)`$.*

**Theorem 4.3B (`V_16`-coset decomposition for `T in {131,072, 262,144}`).** *Split each touched `T`-block (global origin `h_b`) into `C = T / 65,536 in {2, 4}` cosets of `V_16` with local offsets $`\eta_c = \omega_{c \cdot 2^{16}}`$ and global origins $`h_b \oplus \eta_c`$. Apply the three exclusive cases of Theorem 4.3A to each 65,536-point subcoset, using `GF(2^16)` FWHTs and inverse transforms on partial subcosets and `GF(2^16)`-input transforms at shift $`\eta_c \oplus \eta_d`$ between subcosets (never a 16-bit FWHT across subcosets, since $`\eta_c \oplus \eta_d \notin \mathbb{F}_{2^{16}}`$). Then apply the split again to the enclosing `T`-block: an empty block contributes `1`; a partial block (`0 < c_b < T`) keeps its home derivatives, zeroes its occupied value slots, is interpolated by a length-`T` `GF(2^32)` inverse transform, and is evaluated at the relative shift by a length-`T` transform; a full block (`c_b = T`) is `s_t` itself, with home derivative `1` and value `s_t(d)` at relative shift `d`. This path applies with one touched block when `e_0 >= T/32` (4,096 or 8,192) and with two when `e_0 >= floor(T/24)` (5,461 or 10,922).*

**Worked example (Theorem 4.3A algebra, `T = 4`, block 16,384).** (`T = 4` is below the production threshold and serves only to check the identity.) `V_2 = {0x00, 0x01, 0xBC, 0xBD}`; the block has shift $`h_0 = \omega_{65536} = v = \mathtt{0x00010000}`$ and offsets `U_0 = {0, 1}` (coordinates 65,536 and 65,537).

1. $`Q_0(y) = y(y \oplus 1) = s_1(y)`$. The FWHT outputs `[Q'_0(0), Q'_0(1), Q_0(0xBC), Q_0(0xBD)] = [1, 1, 1, 1]`; the saved derivatives are `[1, 1]`.
2. Zeroing `U_0` gives `[0, 0, 1, 1]`, and the 4-point inverse transform over `GF(2^16)` gives novel coefficients `[0, 0, 1, 0]`, i.e. $`\bar{X}_2 = s_1`$.
3. At shift `v`: $`s_1(v \oplus \omega_m) = (v^2 \oplus v) \oplus s_1(\omega_m) = \beta \oplus s_1(\omega_m)`$, so `R` on `V_2` is `[0x00002000, 0x00002000, 0x00002001, 0x00002001]`, matching $`\prod_{u \in \{0,1\}} (\omega_m \oplus v \oplus \omega_u)`$ directly.

### 4.5.3 Multi-Window Dyadic Subfield Locators (Theorem 4.3C)

Theorems 4.3A–B need every repair to lie in one or two aligned `T`-blocks. A late-joining receiver's repair window is generally unaligned: a window of span about `2T` usually touches three aligned blocks, and windows that straddle the boundaries at `2^15`, `2^16`, `2^20`, or `0xFFFF0000` do not fit in any single small aligned window. The following lemma and theorem remove both restrictions.

**Lemma 4.3 (Dyadic split).** *Let `a < b` be the smallest and largest coordinate indices of a repair set, and $`\Delta = b - a + 1`$. (i) If `a` and `b` lie in one epoch, let $`h = \lfloor \log_2 (a \oplus b) \rfloor`$; then `h` is the most significant bit of $`\bigvee_i (r_i \oplus r_0)`$, and the split boundary is `m = floor(b / 2^h) 2^h`. (ii) If they lie in two adjacent epochs, the split boundary is the epoch boundary $`m = \lfloor b / 2^{16} \rfloor\, 2^{16}`$. In both cases the parts `[a, m - 1]` and `[m, b]` are covered by aligned dyadic windows `[B_s, B_s + W_s)`, $`W_s = 2^{w_s}`$, $`B_s \equiv 0 \pmod{W_s}`$, of widths exactly $`\mathrm{next\_pow2}(m - a)`$ and $`\mathrm{next\_pow2}(b - m + 1)`$, each at most $`\min(65{,}536, \mathrm{next\_pow2}(\Delta))`$; a one-point part has width `1`. Membership is the wraparound-free test $`(r \oplus B_s) < W_s`$.*

**Proof.** (i) `a` and `b` agree above bit `h`, with `a_h = 0` and `b_h = 1`; every `r in [a, b]` shares that prefix, so every $`r_i \oplus r_0 < 2^{h+1}`$, and since `r_0` agrees with one of `a, b` at bit `h`, some $`r_i \oplus r_0`$ has bit `h` set. With $`\pi`$ the common prefix, $`m = \pi + 2^h`$, so `m - a <= 2^h` and `b - m + 1 <= 2^h <= 2^15`. (ii) `a` lies in the epoch below `m` and `b` in the epoch starting at `m`, so both parts have at most 65,536 elements. Widths: let `m` be a multiple of `2^j` with `m - 2^j <= x < m`. The aligned block of size `2^e <= 2^j` containing `m - 1` starts at `m - 2^e`, so the smallest aligned window containing `[x, m - 1]` has size $`\mathrm{next\_pow2}(m - x)`$; symmetrically the smallest aligned window containing `[m, y]` has size $`\mathrm{next\_pow2}(y - m + 1)`$. Both lengths are at most $`\Delta`$ and at most 65,536. Membership: `B_s` is a multiple of `W_s`, so `r in [B_s, B_s + W_s)` iff $`r \oplus B_s < W_s`$, with no overflow at `0xFFFFFFFF`. ■

**Theorem 4.3C (Multi-window subfield locator).** *Suppose the repair set admits a partition into at most four aligned dyadic windows `[B_s, B_s + W_s)` with `W_s <= 65,536` — Lemma 4.3 provides one or two windows for a repair set lying in one epoch or in two adjacent epochs, and up to four arise for `T in {131,072, 262,144}` — plus at most 32 stray points and at most 64 directly handled points in total. (This cover is an eligibility hypothesis, not a consequence of `T` or of the density gate: five well-separated dense epochs, for example, admit no such cover. When it does not exist, or the gates below fail, decoding falls back to Theorem 4.3B or to the general subproduct tree.) The directly handled points are `x_k` (stray epochs, tiny buckets, singleton halves, and windows with at most 8 points or with at most 16 points occupying less than `1/64` of the window). Because $`\omega`$ is `GF(2)`-linear and $`\omega`$ restricted to indices below `2^16` is the 16-bit indexing map, every window repair is $`x = b_s \oplus y`$ with $`b_s = \omega_{B_s}`$ and $`y = \omega_{r \oplus B_s} \in V_{w_s}`$. Hence*

```math
R(x) = \prod_{s} Q_s(x \oplus b_s) \cdot \prod_{k} (x \oplus x_k), \qquad Q_s(y) = \prod_{r \in \text{window } s} \big( y \oplus \omega_{r \oplus B_s} \big) \in \mathbb{F}_{2^{16}}[y],
```

*and for each window:*

- *(Transform window, `1 < c_s < W_s`.) One `GF(2^16)` log-domain convolution, using two FWHTs and a cached kernel spectrum, gives `Q_s` on $`V_{w_s}`$ and `Q'_s` at its roots; one `GF(2^16)` inverse transform gives its novel coefficients (`deg Q_s = c_s < W_s`).*
- *(Full window, `c_s = W_s`, after verifying the points are distinct.) $`Q_s = s_{w_s}`$ in closed form, with home derivative `1`. At a target point $`\delta \oplus z`$, where $`\delta = \omega_{B_s \oplus B_u}`$ is the relative shift and $`z \in V_{w_u}`$, its value is $`s_{w_s}(\delta) \oplus s_{w_s}(z)`$, which is the constant $`s_{w_s}(\delta)`$ on the whole target window exactly when $`V_{w_u} \subseteq V_{w_s}`$.*
- *(Cross-evaluation.) On another window `u`, `Q_s` is evaluated by one transform over $`V_{w_u}`$ (`w_u <= 16`) at the relative shift $`\delta = \omega_{B_s \oplus B_u}`$: the arithmetic stays entirely in `GF(2^16)` when $`\delta \in \mathbb{F}_{2^{16}}`$ (same epoch), uses `GF(2^16)`-input / `GF(2^32)`-output arithmetic otherwise, and folds into the target size only when `deg Q_s >= W_u`. On Block 0 it uses one such transform per `V_16`-coset of `V_t`, each at that coset's relative shift (a single transform on `V_t` when `T <= 65,536`).*

*The resulting `R` and `R'` values equal those of the general subproduct tree bit for bit. Duplicate coordinates are rejected, not silently merged. The path applies when at least one dense window exists, the windows contain more than 32 repairs, and $`e_0 \ge \max(64, \lceil \max(V, T)/64 \rceil)`$, where `V` is the total size of the transform windows. Above 65,536 the path supports only `T in {131,072, 262,144}`, additionally requires `e_0 >= T/32` when one `T`-block is touched and `e_0 >= floor(T/24)` otherwise, and defers to Theorem 4.3B when that path is modeled to be cheaper.*

**Proof.** The factorization is a regrouping of the roots of `R` using $`\omega_r = \omega_{B_s} \oplus \omega_{r \oplus B_s}`$ for `r` in window `s`. Each `Q_s` has its roots in $`V_{w_s} \subseteq \mathbb{F}_{2^{16}}`$, so Theorem 4.3A's three cases apply with `T` replaced by `W_s`, except that a full window's cross-evaluation is the pointwise rule above (linearity of $`s_{w_s}`$). The cross-evaluation arithmetic follows from Theorem 3.1(3): an `GF(2^16)`-coefficient polynomial evaluated on a coset $`\delta \oplus V_w`$ with $`\delta \in \mathbb{F}_{2^{16}}`$ and `V_w subseteq V_16` never leaves `GF(2^16)`. The direction-space condition is necessary: `Q(y) = y` on `V_17` at shift `0` takes the value $`v_{16} = v \notin \mathbb{F}_{2^{16}}`$, which is why Block 0 with `T > 65,536` is split into `V_16`-cosets. ■

In the recorded straddling late-join measurements (`S = 1408` B, 50% loss, one core), locator time fell by 4.5x–14.7x and total decode rose by 1.4x–3.25x (§6.2).

## 4.6 Horizon-Free Tier-2 Emission: The Additive Epoch Rebase

By Theorem 4.1, repairs at coordinates `>= 65,536` are Tier-3 evaluations and a direct transform there pays `GF(2^32)` arithmetic on its lower stages. This section shows that, after one translation per 65,536-coordinate **epoch**, every repair in the whole horizon can be produced by `GF(2^16)` transforms — with bit-identical outputs, since the same polynomial is evaluated.

Coordinate index `c` belongs to epoch $`E = \lfloor c / 2^{16} \rfloor`$. Because $`\omega`$ is `GF(2)`-linear, $`\omega_c = b_E \oplus z`$ with

```math
b_E = \omega_{E \cdot 2^{16}}, \qquad z = \omega_{c \bmod 2^{16}} \in V_{16} = \mathbb{F}_{2^{16}} .
```

Let `U_b` denote translation, $`(U_b f)(x) = f(x \oplus b)`$. Then $`U_a U_c = U_{a \oplus c}`$, and $`P(\omega_c) = (U_{b_E} P)(z)`$.

**Theorem 4.4 (Diagonal–superset-zeta–diagonal rebase).** *Let $`P = \sum_{k < 2^m} c_k \bar{X}_k`$ with `m <= 32` and let $`b \in \mathbb{F}_{2^{32}}`$. Put $`\lambda_i = s_i(b)`$, $`S = \{ i < m : \lambda_i \ne 0 \}`$, and $`w_k = \prod_{i \in S,\, k_i = 1} \lambda_i`$. Then $`U_b P = \sum_j c'_j \bar{X}_j`$ with*

```math
c'_j = w_j^{-1} \bigoplus_{k \supseteq_S j} w_k\, c_k \qquad (0 \le j < 2^m),
```

*where $`k \supseteq_S j`$ means that `k` contains `j` as a bit set and `k` and `j` differ only in positions of `S`. In matrix form, `U_b = diag(w)^-1 Z_S diag(w)` with `Z_S` the superset-sum (zeta) transform over the coordinates in `S`.*

**Proof.** By linearity of `s_i`, $`s_i(x \oplus b) = s_i(x) \oplus \lambda_i`$, so

```math
\bar{X}_k(x \oplus b) = \prod_{i : k_i = 1} \big( s_i(x) \oplus \lambda_i \big) = \bigoplus_{\substack{j \subseteq k \\ k \setminus j \,\subseteq\, S}} \bar{X}_j(x) \prod_{i \in k \setminus j} \lambda_i .
```

(Terms with some $`i \in k \setminus j`$ outside `S` carry the factor $`\lambda_i = 0`$.) For such `j subseteq k`, $`k \cap S = (j \cap S) \sqcup (k \setminus j)`$, hence $`\prod_{i \in k \setminus j} \lambda_i = w_k / w_j`$. Summing $`c_k \bar{X}_k(x \oplus b)`$ over `k` and collecting the coefficient of $`\bar{X}_j`$ gives the claim. ■

**Cost.** Build `(w_k, w_k^-1)` by subset doubling with at most `m` scalar inversions; scale the rows by `w` (rows with subfield weights cost less, and `w_0 = 1`); run `|S| <= m` dyadic XOR sweeps (for each `i in S` and each `j` with `j_i = 0`, $`y_j \mathrel{\oplus}= y_{j + 2^i}`$); scale by `w^-1`. No multiplication occurs inside the zeta sweeps, and no novel-to-monomial conversion is needed.

**Corollary 4.4a (Exact plane decoupling inside an epoch).** *Let `deg P < 2^16` and $`P_E = U_{b_E} P = \sum_j c'_j \bar{X}_j`$. Writing `c'_j = A_j + B_j v` with $`A_j, B_j \in \mathbb{F}_{2^{16}}`$, every repair of epoch `E` is*

```math
P(\omega_c) = A(z) + B(z)\, v, \qquad A = \sum_j A_j \bar{X}_j,\; B = \sum_j B_j \bar{X}_j \in \mathbb{F}_{2^{16}}[x], \qquad z = \omega_{c \bmod 2^{16}} .
```

*Hence the plane pairs $`(P^{(0)}, P^{(1)})`$ and $`(P^{(2)}, P^{(3)})`$ evolve as two independent `GF(2^16)` polynomials, and every one of the 65,536 coordinates of the epoch is evaluated by $`\Phi_{16}`$ transforms with no `GF(2^32)` butterfly, for every epoch up to coordinate `2^32 - 1`. The repair indices in epoch `E` are $`[E\,2^{16}, (E+1)\,2^{16}) \cap [T, 2^{32})`$.*

**Proof.** For $`z \in \mathbb{F}_{2^{16}}`$ and `j < 2^16`, $`\bar{X}_j(z) \in \mathbb{F}_{2^{16}}`$ because each `s_i` maps `GF(2^16)` into itself. Then $`c'_j \bar{X}_j(z) = A_j \bar{X}_j(z) + (B_j \bar{X}_j(z))\, v`$. ■

**Theorem 4.4b (Outer folding for `T > 65,536`).** *Let `T = 2^t` with `17 <= t <= 24` and write `k = r + 2^16 q` with `r < 2^16`. Then*

```math
P(x) = \sum_{r < 2^{16}} \bar{X}_r(x)\, A_r\big( s_{16}(x) \big), \qquad A_r(y) = \sum_{q < 2^{t - 16}} c_{r + 2^{16} q}\, \bar{X}_q(y),
```

*and on epoch `E`, $`s_{16}(b_E \oplus z) = s_{16}(b_E) = \omega_E`$ for every $`z \in \mathbb{F}_{2^{16}}`$. Consequently the folded polynomial $`\sum_r \bar{X}_r(x)\, A_r(\omega_E)`$ of degree `< 2^16` agrees with `P` on the whole epoch, and the fold uses only the `GF(2^16)` scalars $`\bar{X}_q(\omega_E)`$.*

**Proof.** $`\bar{X}_{r + 2^{16} q} = \bar{X}_r \prod_{i : q_i = 1} s_{16 + i} = \bar{X}_r \prod_{i : q_i = 1} s_i \circ s_{16} = \bar{X}_r \cdot (\bar{X}_q \circ s_{16})`$ by seam composition. `s_16` is linear and vanishes on `GF(2^16)`, so $`s_{16}(b_E \oplus z) = s_{16}(b_E)`$. Finally, `b_E` is the element whose upper half is $`\omega_E`$ in packed form, so $`s_{16}(b_E) = \omega_E`$ by Theorem 2.1(2). ■

The fold costs `2^(t-16) - 1` scalar-by-row products per output row, each an `GF(2^16)` scalar times an `GF(2^32)` payload symbol, after which Theorem 4.4 rebases the folded polynomial by `b_E`.

**Lemma 4.4c (Persistent leaf traversal).** *Inside an epoch, split each transform of size `M = min(T, 2^16)` into aligned 256-point leaves. All stages `st >= 8` of these `GF(2^16)`-shift transforms have `GF(2^8)` twiddles (Corollary 3.1a). For `M <= 256` there is a single leaf and no outer work. For `M >= 512`, a depth-first traversal that keeps the partially reduced right sibling at every outer level computes each outer split once; a complete traversal of all `M/256` leaves therefore costs `(M/2)(log2 M - 8)` radix-2 pairs of outer work, an average of `128(log2 M - 8)` per leaf, instead of the `M - 256` half-butterflies of an independent per-leaf evaluation.*

The rebase is worthwhile whenever its cost, amortized over an epoch, is below the `GF(2^32)`-stage savings. For `T <= 256` and epochs below 32 (coordinates below `2^21`), Theorem 3.1(3) already leaves at most five `GF(2^32)` stages in a direct transform, and the direct transform is used instead.

**Theorem 4.5 (Plane-decoupling lower bound).** *Let `b in {8, 16}`, `K >= 2`, and let $`\mathcal{C}`$ be an `[N, K]` MDS code over `GF(2^32)` that is plane-decoupled over `GF(2^b)`: each `GF(2^b)` plane group of every codeword symbol depends only on the same plane group of the message, through one `GF(2^b)`-linear `[N, K]` code. Then `N <= K + 2^b - 1`, i.e. `N <= K + 255` for `b = 8` and `N <= K + 65,535` for `b = 16`.*

**Proof.** Any `K` symbols of $`\mathcal{C}`$ determine the message, hence each plane group of it, so the `GF(2^b)` code is MDS of length `N` and dimension `K`. Shortening it on `K - 2` information positions yields an `[N - K + 2, 2]` MDS code over `GF(2^b)`, whose `N - K + 2` generator columns must be pairwise linearly independent, i.e. distinct points of the projective line over `GF(2^b)`, which has `2^b + 1` points. Hence `N - K + 2 <= 2^b + 1`. ■

Thus, for `K >= 2`, no single fixed message-plane representation makes `K + 2^b` coordinates all plane-decoupled; the bound is attained, e.g. for `K = 2` by the columns `(1, a)`, $`a \in \mathbb{F}_{2^b}`$, together with `(0, 1)`. The bound constrains the representation, not the number or timing of arithmetic operations. The epoch rebase uses decoupled runs of one epoch (65,536 coordinates), within a factor `1 + (K - 1)/65,536` of the longest length `K + 65,535` the bound permits (0.39% at `K = 256`, 1.56% at `K = 1024`). In particular, for `K >= 2` no single fixed `GF(2^8)`- or `GF(2^16)`-decoupled representation covers the full `2^32` horizon. (For `K = 1` the repetition code is plane-decoupled at every length.)

## 4.7 Horizon-Free Decoding Across Epochs

### 4.7.1 Anchor-epoch basis shift (Theorem 4.6)

Swap-Ratio decoding (Theorem 4.2) accumulates $`g = Z' \oplus \bigoplus_{\mathrm{blk}} Y_{\mathrm{blk}}`$ in the global novel basis and evaluates `g` once on `L_0`. A dense block in epoch `E >= 1` has a Tier-3 shift, so a direct inverse transform there pays `GF(2^32)` arithmetic. Choosing a different basis origin removes this cost.

**Theorem 4.6 (Anchor-epoch basis shift).** *Fix an anchor epoch `E^*` with origin $`b^* = b_{E^*}`$, and represent every accumulated polynomial `G` by its translate $`\tilde G = U_{b^*} G`$. Then:*

1. *(Derivative commutes with translation.) `D U_b = U_b D` for every `b`; in particular $`\widetilde{Z'} = (\tilde Z)'`$.*
2. *(Dense blocks in the anchor epoch.) For a dense block with global shift $`h_b = b^* \oplus \eta`$, $`\eta \in \mathbb{F}_{2^{16}}`$, the inverse transform of its pre-scaled weights on the coset $`\eta \oplus V_t`$ is exactly $`\tilde{Y}_{\mathrm{blk}} = U_{b^*} Y_{\mathrm{blk}}`$, and the factor `C_b = s_t(h_b)` is unchanged.*
3. *(Systematic block.) The inverse transform of `z` on the coset $`b^* \oplus V_t`$ is $`\tilde Z`$.*
4. *(Output.) $`g(\omega_\ell) = \tilde g(\omega_\ell \oplus b^*)`$, so the erasures are read by one forward transform of $`\tilde g`$ at shift `b^*`, restricted to `L_0`.*

*Consequently, when `T <= 65,536` (every block then lies inside one epoch), every dense block of the anchor epoch is processed with `GF(2^16)`-shift transforms — two decoupled `GF(2^16)` plane-pair transforms, as in Corollary 4.4a — and with no rebase at all. For `T > 65,536` identities (1)–(4) still hold, but a block spans several epochs and its local domain `V_t` has generators outside `GF(2^16)` (for example the stage-0 twiddle `s_0(v_16) = v` even at $`\eta = 0`$), so the two-transform conclusion does not apply. In every case the prescale uses the global `C_b = s_t(h_b)`.*

**Proof.** (1) The formal derivative satisfies the chain rule, and $`\frac{d}{dx}(x \oplus b) = 1`$, so $`\frac{d}{dx} f(x \oplus b) = f'(x \oplus b)`$. (2) Let `F` be the inverse transform on $`\eta \oplus V_t`$ of the samples $`\tilde w_i`$ taken at $`h_b \oplus \omega_i`$; then $`F(\eta \oplus \omega_i) = \tilde w_i = Y_{\mathrm{blk}}(h_b \oplus \omega_i)`$, and $`h_b \oplus \omega_i = b^* \oplus (\eta \oplus \omega_i)`$, so `F` and $`U_{b^*} Y_{\mathrm{blk}}`$ agree on `T` points and both have degree `< T`. `C_b` depends only on the global coset. (3) $`\tilde Z(b^* \oplus \omega_m) = Z(\omega_m) = z_m`$. (4) Definition of $`U_{b^*}`$. ■

**Corollary 4.6a (Chained multi-epoch accumulation).** *Write $`F_E = U_{b_E} G_E`$ for the contribution `G_E` of the dense blocks of epoch `E`, accumulated in that epoch's own basis. Then*

```math
U_{b_A \oplus b_B} F_A \oplus F_B = U_{b_B}\big( G_A \oplus G_B \big).
```

*Ordering the touched epochs with the anchor last, a single accumulator is translated once per non-anchor epoch, by $`b_{E_{\mathrm{cur}}} \oplus b_{E_{\mathrm{next}}} = b_{E_{\mathrm{cur}} \oplus E_{\mathrm{next}}}`$ (Theorem 4.4), and ends in the anchor basis $`U_{b^*}\big(\bigoplus_E G_E\big)`$; no extra accumulation buffer is needed.*

**Proof.** $`U_{b_B} U_{b_A \oplus b_B} = U_{b_A}`$, and translation is linear. ■

An epoch run is chained only if the transform work it saves exceeds the cost of one rebase sweep; the blocks of a non-qualifying run are transformed directly with `GF(2^32)` arithmetic at their relative shift $`h_b \oplus b^*`$. Anchor selection applies only when `T <= 65,536`; the anchor is the epoch that maximizes the modeled savings, and epoch `0`, which keeps the systematic block and the output evaluation in `GF(2^16)`, receives credit for that. When `T <= 65,536` and the anchor is epoch `0`, the systematic block itself is processed as two `GF(2^16)` plane-pair transforms (Theorem 4.1).

### 4.7.2 Direct fusion of a few sparse repairs (Proposition 4.7)

A late-join window usually leaves a few repairs outside the dense blocks (for example a handful of points clipped by an epoch or block boundary).

**Proposition 4.7 (Dense decode with direct sparse terms).** *Let the selected repairs split into dense blocks and `k_s` sparse points $`r_1, \dots, r_{k_s}`$. With `g` accumulated from the systematic block and the dense blocks only,*

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[\, g(\omega_\ell) \;\oplus\; \bigoplus_{j=1}^{k_s} \frac{w_{r_j}}{\omega_\ell \oplus \omega_{r_j}} \right], \qquad w_r = \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)} .
```

*For $`k_s \le \tau_{\mathrm{sp}}`$ the bracketed sparse term is an `e_0 x k_s` Cauchy product added to each evaluated output tile before the final scale, so a few clipped repairs no longer force the general hybrid path.*

**Proof.** This is form 2 of Theorem 4.2 with the repair sum split into dense and sparse parts; the dense part is absorbed by Theorem 4.2(5) and the systematic part by `Z'`. ■

Recorded straddling late-join cases improved total decode by 1.4x–3.25x when Theorems 4.3C, 4.6, and Proposition 4.7 were combined (§6.2).

## 4.8 Memory Independence of the Horizon and Thread-Independent Determinism

- **Encoder memory** is `O(T L)` for the coefficient planes, plus a small aligned-coset cache, plus — for epoch emission — two `M`-row plane-pair buffers (`M = min(T, 2^16)`) for the rebased polynomial when `t >= 1`, plus two more `M`-row traversal buffers when `M >= 32`.
- **Decoder memory** is independent of the largest received coordinate, even at `2^32 - 1`: `O(T L)` packet staging plus per-worker transform slabs, a scalar subproduct-tree pool of $`K(\lceil \log_2 K \rceil + 2) + (2K + 1)`$ coefficients (14,337 at `K = 1024`), and a sparse frequency pool of `4T(log2 T + 2)` elements, plus node metadata.
- **Determinism.** All field arithmetic is exact. Parallel workers partition disjoint byte lanes, plane groups, or coset blocks and join before results are consumed. For fixed `(K, S)`, source bytes, and packet identifiers, encoded packets and decoded outputs are bit-identical for every worker count and every instruction-set backend, including an encoder and a decoder using different worker counts.

The exact encoder workspace formula with a worked example, and the decoder estimator terms, are in [code_math.md §4.8](../../code_math.md#48-workspace-formulas).

---

[← Ch 3: Mode 1 Core & Swap-Ratio](03-mode1-core-and-swap-ratio.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch 5: Hermite Jets & (K+1) Check →](05-mode1-jets-and-syndrome.md)
