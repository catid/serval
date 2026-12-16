# How Serval Works — A 5-Minute Mathematical Tour

Serval provides a versioned dual-generation erasure-coding architecture spanning **Serval v1 (`SERVAL_WIRE_V1 = 0`, frozen wire format)** and additive opt-in **Serval v2** profiles:

- **v1 Mode 1 — Exact-MDS Block Fountain & One-Way Optical Diode:** Encodes $`1 \le K \le 16{,}777{,}215`$ equal-sized packets into $`2^{32} - T`$ repair coordinates ($`T = \mathrm{next\_pow2}(K)`$, $`2^{32} - (T - K)`$ usable total coordinates). **Any $`K`$ distinct packets** recover the block with **zero extra-packet overhead** ($`0\%`$ rank-failure probability at $`+0`$ overhead).
- **v1 Mode 2 — Causal Cauchy Sliding-Window Streaming:** Protects a live stream across a rolling window $`16 \le W \le 16{,}384`$ with **zero block-buffering delay** via subspace-Cauchy chunk transforms and a three-stage causal decoder.
- **v2 Block Fountains (`BLOCK_PC` / `BLOCK_P32`) & Streaming (`M2-DEC`, `R4`/`R6`, `T32`, `T64`):** Trades v1's dense exact-MDS billion-repair promise for constant-read binary-plus-$`\mathbb{F}_{2^{64}}`$ matrix-pencil fountains (conditional rank-based recovery), linear-window steady-state DFT+moment streaming (`R4`/`R6` + rectangular RREF `M2-DEC`), and 67-byte variable-length tiny burst codecs (`T32`/`T64`) backed by a **27-theorem Lean 4 formalization** ([proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)).

> **Where to go deeper.** Full theorem statements, proofs, hexadecimal examples, and v2 derivations live in **[math_details.md](math_details.md)** (`docs/math/01..10`). Exact C++20/C99 symbols, wire headers, SIMD kernels, and memory formulas live in **[code_math.md](code_math.md)**.

---

## 1. Paradigms & Finite-Field Engines (v1 vs. v2)

All Serval profiles work over binary finite fields of characteristic $`2`$ (where $`a + b = a - b = a \oplus b`$). Unlike v1's single three-tier tower, v1 and v2 employ **two distinct 64-bit representations** alongside the shared 32-bit tower:

| Profile Family | Generation | Active Field(s) | Core Recovery Guarantee |
| :--- | :---: | :--- | :--- |
| **Mode 1 Block Fountain** | v1 (`0`) | Tower $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ | **Unconditional exact MDS:** any $`K`$ of $`2^{32} - (T - K)`$ packets succeed (`0` failure). |
| **Mode 2 Causal Cauchy** | v1 (`0`) | Tower $`\mathbb{F}_{2^{16}}`$ (default) or $`\mathbb{F}_{2^{32}}`$ | Unique recovery whenever covering Cauchy rows have full column rank. |
| **`STREAM_R4`/`R6` + `M2-DEC`** | v2 (`1`) | Tower $`\mathbb{F}_{2^{16}}`$ freq + $`\mathbb{F}_{2^{32}}`$ moments | Full Gauss–Jordan RREF over $`\mathbb{F}_{2^{32}}`$ ($`U \times V`$ tableau) on steady-state windows. |
| **`STREAM_T32` / `T64`** | v2 (`2`, `100`) | Tower $`\mathbb{F}_{2^{32}}`$ / $`\mathbb{F}_{2^{64}}`$ ($`\gamma = \mathtt{0x20000000}`$) | Shifted-Cauchy trace-mismatch nonsingularity + 1-byte $`\mathbb{F}_{2^8}`$-inv flag marker (`67 B`). |
| **`BLOCK_PC` / `BLOCK_P32`** | v2 (`3`, `4`) | $`\mathbb{F}_2`$ sparse + $`\mathbb{F}_2[x]/(x^{64}+x^4+x^3+x+1)`$ | **Conditional full-rank** Krylov matrix-pencil over $`\mathbb{F}_{2^{64}}`$ (`0x1B`, $`\theta = x`$, $`h \in \{48, 32\}`$). |

---

## 2. The Iterated Artin–Schreier Tower & Subfield-Collapsed Additive FFT

Serval stacks quadratic Artin–Schreier extensions over the primitive Reed–Solomon byte field $`\mathbb{F}_{2^8}`$ (`0x11D`), adding a fourth rung for v2 `T64`:

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(\mathtt{0x11D}), \quad
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20}), \quad
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \mathtt{0x2000}), \quad
\mathbb{F}_{2^{64}}^{\mathrm{tower}} = \mathbb{F}_{2^{32}}[w]/(w^2 + w + \mathtt{0x20000000}).
```

In v1 Mode 1, splitting an $`S`$-byte packet into four quarter-planes of $`L = \lceil S / 4 \rceil`$ bytes lets the identical layout act without shuffling as four $`\mathbb{F}_{2^8}`$ symbols (Tier 1), two $`\mathbb{F}_{2^{16}}`$ symbols (Tier 2), or one $`\mathbb{F}_{2^{32}}`$ symbol (Tier 3).

Because $`\lvert \mathbb{F}_{2^b}^* \rvert = 2^b - 1`$ is odd, multiplicative FFTs cannot use nontrivial **power-of-two-order** roots of unity in characteristic $`2`$ (odd-order multiplicative DFTs still exist and power v2 `R4`/`R6`). For power-of-two block transforms, v1 evaluates polynomials on $`\mathbb{F}_2`$-linear subspaces $`V_t`$ in the **Lin–Chung–Han (LCH) novel basis**:

```math
P(x) = \sum_{k=0}^{T-1} c_k\, \bar{X}_k(x), \qquad \bar{X}_k(x) = \prod_{j : k_j = 1} s_j(x), \qquad s_0(x) = x,\;\; s_{j+1}(x) = s_j(x)^2 \oplus s_j(x).
```

Extending Cantor's 8-bit basis across all 32 dimensions ([Ch. 1 §2](docs/math/01-paradigms-and-tower.md#2-the-32-dimensional-iterated-artinschreier-tower), [Ch. 2 §3](docs/math/02-additive-fft-calculus.md#3-subfield-collapsed-additive-ffts-and-zero-multiply-calculus)) yields **triple subfield collapse** (top 8 stages pure $`\mathbb{F}_{2^8}`$, middle 8 stages pure $`\mathbb{F}_{2^{16}}`$, bottom $`\max(0, t - 16)`$ stages $`\mathbb{F}_{2^{32}}`$), **zero-multiply formal derivatives** ($`s'_j \equiv 1`$), and **$`O(T + B \log B)`$ subtree-skipping evaluation**.

---

## 3. v1 Mode 1: Exact Zero-Overhead Fountain & Epoch Rebase

Setting $`P(\omega_k) = D_k`$ ($`0 \le k \lt K`$) and $`P(\omega_m) = 0`$ on ghost slots $`G = [K, T)`$ factors $`P(x) = D_G(x) F_0(x)`$ ($`\deg F_0 \lt K`$). Because repairs occupy $`[T, 2^{32})`$ disjoint from $`G`$, dividing out $`D_G(x_i) \ne 0`$ from any $`K`$ packets uniquely fixes $`F_0`$ (**0 failure probability**, [Theorem 1.1](docs/math/01-paradigms-and-tower.md#12-polynomial-evaluation-and-the-exact-mds-rateless-guarantee)).

- **Horizon-Free Swap-Ratio Decoding ([Theorem 4.2](docs/math/03-mode1-core-and-swap-ratio.md#43-theorem-42-horizon-free-swap-ratio-decoding)):** With erasure locator $`L(x)`$ and repair locator $`R(x)`$, Lagrange interpolation collapses onto $`V_t`$:

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[\,
\bigoplus_{m \in S_0} \frac{P(\omega_m) L(\omega_m)}{R(\omega_m)(\omega_\ell \oplus \omega_m)}
\;\oplus\;
\bigoplus_{r \in R_{\mathrm{set}}} \frac{P(\omega_r) L(\omega_r)}{s_t(\omega_r) R'(\omega_r)(\omega_\ell \oplus \omega_r)}
\right].
```

  Decoder RAM stays $`O(T S)`$ independent of coordinate horizon. Adaptive dispatch routes small losses to tiled Cauchy (`A-direct`), forward residual subtraction (`A-residual`, when at most two aligned blocks are touched), or narrow-$`q`$ unsplit aligned repair-grid contraction for $`1`$-run and closed-form equal-$`2`$-run losses ([Theorem 4.13](docs/math/06-mode1-adjoint-and-fiber-interpolation.md#498-unsplit-narrow-q-single-run-and-equal-2-run-aligned-repair-grid-decoding-theorem-413)), dense blocks to LCH transforms with eligible FWHT/multi-window subfield locators (falling back to subproduct trees), aligned $`V_j`$-coset bursts to shared quotient solves ([Theorem 4.12](docs/math/06-mode1-adjoint-and-fiber-interpolation.md#497-subspace-fiber-quotient-interpolation-for-aligned-coset-loss-theorem-412)), and heavy scattered loss to sparse trees with on-grid squared-adjoint weights ([Theorem 4.11](docs/math/06-mode1-adjoint-and-fiber-interpolation.md#496-on-grid-adjoint-interpolation-weights-on-the-natural-coset-theorem-411)). Adding one $`(K+1)`$-th packet yields an exact $`d_{\min} = 2`$ barycentric check ([Theorem 4.9](docs/math/05-mode1-jets-and-syndrome.md#494-exact-k1-packet-barycentric-syndrome-verification-theorem-49)).
- **Optical-Diode Epoch Rebase ([Theorem 4.4](docs/math/04-mode1-locators-and-epochs.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase)):** Translating $`P_E(z) = P(b_E \oplus z)`$ once per 65,536-coordinate epoch via $`U_{b_E} = \mathrm{diag}(w)^{-1} Z_S \mathrm{diag}(w)`$ splits $`P_E(z) = A(z) + B(z) v`$ into two decoupled $`\mathbb{F}_{2^{16}}`$ polynomials (after an outer $`2^{t-16}`$-fold reduction when $`T \gt 65{,}536`$). Early small-domain epochs ($`T \le 256, E \lt 32`$) stay on direct transforms; for $`M = \min(T, 2^{16}) \ge 512`$, persistent traversal executes **outer** stages in $`\mathbb{F}_{2^8}`$ while shifted 256-point leaves use $`\mathbb{F}_{2^{16}}`$ twiddles, and opt-in incremental pacing smooths epoch transitions.

---

## 4. v1 Mode 2: Zero-Delay Causal Sliding-Window Streaming

v1 Mode 2 maps sequence numbers into $`V_{15} \subset \mathbb{F}_{2^{16}}`$ ($`y(\mathrm{seq}) = \omega_{\mathrm{seq} \bmod 32768}`$) and emits Cauchy sums $`P_r = \bigoplus_{j = L_r}^{U_r - 1} D_j / (x_r \oplus y(j))`$ from keyed upper-half parity cosets of size $`B_p = 16`$. Aligned chunks $`G \in [16, 256]`$ precompute unshifted $`\mathbb{F}_{2^8}`$-twiddle transforms $`\tilde{D}`$, folding into 16-repair micro-cosets via a single-read weighted fold ($`2.65\times`$ less upper-fold row traffic, $`O(W / 16)`$ ops/repair, [Theorems 5.1–5.2](docs/math/07-mode2-causal-streaming.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization)). Decoding runs progressive chunk cancellation, degree-1 peeling, two-sided coset-compressed burst inversion ($`16\times`$ fewer payload MACs, [Theorem 5.3](docs/math/07-mode2-causal-streaming.md#55-the-three-stage-causal-decoder)), and hot/cold bounded Gauss–Jordan elimination.

---

## 5. Serval v2: Matrix-Pencil Fountains, `R4`/`M2-DEC`, `T32`/`T64` & 27 Lean Proofs

Serval v2 ([Ch. 9](docs/math/09-block-pencil-and-streaming-v2.md) & [Ch. 10](docs/math/10-serval-v2-formal-proofs.md)) adds four purpose-built algebraic engines and a **27-theorem Palomar Lean 4 proof suite**:

1. **`BLOCK_PC` (`PC6`/`PC5`, $`h = 48`$) & `BLOCK_P32` ($`h = 32`$) Matrix-Pencil Fountains:** Constant-read low-RAM encoders cannot be unconditionally exact MDS across billions of repairs — proved in Lean as $`R \binom{K - 1}{d} \le (K + t - 1)\binom{M}{d}`$ (exact `+0` linear ceilings: $`R \le 2{,}003`$ for $`K = 1024, M = 1144, d = 6`$; $`6{,}556`$ for $`K = 4096`$; $`26{,}626`$ for $`K = 16384`$). Instead, v2 solves the joint system over $`L = \mathbb{F}_2[x]/(x^{64} + x^4 + x^3 + x + 1)`$ (`0x1B`, $`\theta = x`$):

```math
H_{\mathrm{pre}} Z = 0, \qquad P_{\mathrm{rx}} Z = Y, \qquad (A + \theta B) Z = 0,
```

   where all matrices before $`\theta`$ are **binary**. Binary inactivation peeling and M4RI RREF collapse the system to $`Z = Z_0 + G_{\mathrm{free}} u`$ ($`f = \dim u \le h \lt 64`$), after which recursive singular-$`B'`$ reduction and Krylov companion chains $`(\theta I + T) u = C b`$ guarantee $`\det(A' + \theta B') \ne 0 \iff \det(A' + X B') \ne 0`$ in $`\mathbb{F}_2[X]`$ (every companion factor $`p(\theta) \ne 0`$ since $`\ell \lt 64`$). `BLOCK_P32` adds a grounded spanning-forest precode with systematic transform $`D = G P Q(Z_L + T_{\mathrm{toe}} Z_J)`$.
2. **`R4`/`R6` Linear-Window Streaming & `M2-DEC` Rectangular RREF:** Replaces Cauchy chunking with odd-order multiplicative DFTs ($`L = A d \in \{15, 85, 255\}`$, $`\omega, \rho \in \mathbb{F}_{2^8}`$) plus $`m \in \{4, 6\}`$ PRF-keyed $`\mathbb{F}_{2^{32}}`$ polynomial moments:

```math
c_{r, s} = g^{f_r s \bmod 65535} \oplus \sum_{i=0}^{m-1} a_{r, i}\, y_s^i \qquad (y_s = s \bmod W,\;\; g = \mathtt{0x0104}),
```

   paired with moving-origin Horner moment shifts, Mode 2A 2-bank physical cursors (covering $`W \in \{64, 128, 1024, 4096, 8192, 16384\}`$ with a 1-pass fused `r_delay = 0` `add_source` and zero-spill hoisted-LUT `__mmask64` non-GFNI `AVX-512` kernels), and **`M2-DEC`**: a rectangular $`U \times V`$ full Gauss–Jordan RREF decoder over $`\mathbb{F}_{2^{32}}`$ with multi-ISA paired cache patching $`\Delta M_i = (y_s \oplus h)^i(D_s \oplus D_{s+W})`$, $`A`$-scaled folding hysteresis, `+0 B` lazy replay horizon with an amortized $`O(1)`$ contiguous-known frontier, existential variable expiration projection, and transactional preflight.
3. **`T32` (67 B) & `T64` Tiny Burst Codecs:** Encode variable-length $`0\dots 64`$ B packets using shifted Cauchy weights $`(T \oplus x_r \oplus y_s)^{-1}`$ over $`\mathbb{F}_{2^{32}}`$ ($`T_{32} = \mathtt{0x80000000}`$, degree $`D = 4`$ over $`\mathbb{F}_{2^8}`$) or tower $`\mathbb{F}_{2^{64}}`$ ($`T_{64} = 2^{63}`$, $`D = 8`$) plus a 1-byte $`\mathbb{F}_{2^8}`$-inv flag marker $`m_r = \bigoplus_{s \in I} f_s (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}`$. Single-erasure windows invert directly via the factored identity $`(T \oplus z) X = z X \oplus T X`$ (zero field inversion) alongside pure-SIMD $`4 \times 4`$ / $`8 \times 4`$ twiddle transposes and zero-roundtrip burst commits. Because both shifts have relative trace $`\mathtt{0x80}`$ outside the additive label subgroup $`\mathtt{0x00}\dots\mathtt{0x7F}`$, Lean certifies trace-mismatch nonsingularity across all 30 `T32` causal staircase masks ($`e \le 3`$) and all 3 critical degree-8 `T64` 4-hole masks.

---

## 6. Deep-Dive Reference Map

| Topic | Full Proofs & Derivations (`math_details.md`) | Code / Proof Artifact |
| :--- | :--- | :--- |
| Paradigms, v1 exact-MDS & 32-dim Artin–Schreier tower | [Ch. 1 (§1–§2)](docs/math/01-paradigms-and-tower.md) | [code_math.md §1–§2](code_math.md#1-rateless-and-causal-erasure-coding) |
| Subfield-collapsed LCH-FFT, XOR derivative & basis conversion | [Ch. 2 (§3)](docs/math/02-additive-fft-calculus.md) | [code_math.md §3](code_math.md#3-additive-ffts) |
| v1 Mode 1 Swap-Ratio, locators, epoch rebase, jets & fibers | [Ch. 3](docs/math/03-mode1-core-and-swap-ratio.md) · [Ch. 4](docs/math/04-mode1-locators-and-epochs.md) · [Ch. 4b](docs/math/04b-mode1-epoch-and-locator-proofs.md) · [Ch. 5](docs/math/05-mode1-jets-and-syndrome.md) · [Ch. 6](docs/math/06-mode1-adjoint-and-fiber-interpolation.md) | [code_math.md §4](code_math.md#4-mode-1-block-fountain) |
| v1 Mode 2 subspace-Cauchy chunks, burst solver & hot/cold state | [Ch. 7](docs/math/07-mode2-causal-streaming.md) · [Ch. 7b](docs/math/07b-mode2-burst-and-state-details.md) | [code_math.md §5](code_math.md#5-mode-2-sliding-window) |
| **v2 `M2-DEC`, `R4`/`R6`, `T32`/`T64`, `BLOCK_PC` & `BLOCK_P32`** | **[Ch. 9 (§9)](docs/math/09-block-pencil-and-streaming-v2.md)** | [code_math.md §11](code_math.md#11-serval-v2-engines-and-streaming-kernel-map) |
| **Palomar Lean 4 Suite (27 Theorems: MDS, Pencils, Trace Mismatch)** | **[Ch. 10 (§10)](docs/math/10-serval-v2-formal-proofs.md)** | [proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md) |
| Zen 5 calibration, algebraic bounds & 18 primary references | [Ch. 8 (§6–§8)](docs/math/08-calibration-references-and-map.md) | [code_math.md §6](code_math.md#6-calibration-data-and-provenance) |
