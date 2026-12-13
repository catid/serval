# How Serval Works — A 5-Minute Mathematical Tour

Serval implements two complementary erasure codes on top of one binary finite-field engine:

- **Mode 1 — Exact-MDS Block Fountain & One-Way Optical Diode:** Encodes a block of `1 <= K <= 16,777,215` equal-sized packets into an unbounded stream of up to `2^32` coordinates (`> 4.27 billion` unique repairs). **Any `K` distinct packets** — systematic sources, repairs billions of packets into the stream, or any mix — recover the original block with **zero extra-packet overhead** (`0%` failure probability at `+0` overhead).
- **Mode 2 — Causal Sliding-Window Streaming:** Protects a live packet stream across a rolling causal window `16 <= W <= 16,384` with **zero block-buffering delay**, emitting on-demand Cauchy parity packets and recovering both isolated drops and multi-hundred-packet bursts on the fly.

> **Where to go deeper.** Full theorem statements, step-by-step proofs, hexadecimal worked examples, and algebraic bounds are organized into eight fast-rendering chapters (`docs/math/01..08`) indexed by the **[math_details.md](math_details.md)** Chapter Index & Notation Hub. Exact C++20/C99 symbols, wire headers, SIMD kernels, and memory formulas live in **[code_math.md](code_math.md)**.

---

## 1. Two Paradigms, One Algebraic Principle

Probabilistic fountain codes (such as LT, Raptor, and RaptorQ) XOR sparse subsets of intermediate symbols; they achieve fast linear-time peeling under heavy scattered loss, but carry a nonzero rank-deficiency floor at exactly `K` packets and cap block sizes and symbol IDs.

Serval instead builds both modes out of **polynomial evaluation and Cauchy interpolation over binary extension fields** (characteristic 2, where addition and subtraction are both bitwise XOR, $`a + b = a - b = a \oplus b`$):

| Property | Mode 1 (Block Fountain & Diode) | Mode 2 (Causal Sliding Window) |
| :--- | :--- | :--- |
| **Input model** | Block of `K` packets (`K < 2^24`) | Continuous stream, causal window `W <= 16,384` |
| **Buffering latency** | Online incremental or full block | **Zero** (repairs emit after any packet) |
| **Core equation** | Degree-`< T` polynomial evaluation $`P(\omega_i)`$ | Masked Cauchy sum $`\bigoplus_j D_j / (x_r \oplus y_j)`$ |
| **Recovery guarantee** | **Exact MDS:** *any* `K` packets succeed (`0` failure) | Unique recovery whenever covering repair rows have full column rank (`GF(2^16)` or `GF(2^32)`) |
| **Coordinate horizon** | `2^32` coordinates (`>= 4.27B` repairs) | `64`-bit sequence numbers (capped at `2^64 - 33`) |

---

## 2. The 32-Bit Field Tower and Subfield-Collapsed Additive FFT

To reach `4.29 billion` distinct evaluation points without paying slow 32-bit field multiplications on common workloads, Serval constructs a **three-tier iterated Artin–Schreier tower** `GF(2^8) subset GF(2^16) subset GF(2^32)`:

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(x^8 + x^4 + x^3 + x + 1), \qquad
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20}), \qquad
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \mathtt{0x2000}).
```

Mode 1 splits every `S`-byte packet into four contiguous quarter-planes of `L = ceil(S / 4)` bytes; because the tower embeddings require **zero bit shuffling**, those four planes simultaneously represent four `GF(2^8)` symbols (Tier 1), two `GF(2^16)` symbols (Tier 2), or one `GF(2^32)` symbol (Tier 3). Mode 2 repairs pack directly into `n_p` planes matching their configured parity field: **2 half-planes** (`ceil(S / 2)` bytes each) for `GF(2^16)` and **4 quarter-planes** (`ceil(S / 4)` bytes each) for `GF(2^32)`.

### Unit-Normalized Cantor Basis & Lin–Chung–Han (LCH) Additive FFT

Instead of classical multiplicative FFTs (which require roots of unity of order $`2^t`$, impossible in characteristic 2), Serval evaluates polynomials on `GF(2)`-linear subspaces $`V_t = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{t-1})`$ using the **Lin–Chung–Han novel polynomial basis**:

```math
P(x) = \sum_{k=0}^{T-1} c_k\, \bar{X}_k(x), \qquad
\bar{X}_k(x) = \prod_{j \,:\, k_j = 1} s_j(x), \qquad
s_0(x) = x,\;\; s_{j+1}(x) = s_j(x)^2 \oplus s_j(x).
```

Here $`s_j(x) = \prod_{z \in V_j}(x \oplus z)`$ is the monic vanishing polynomial of $`V_j`$. Extending Cantor's 8-bit basis across all four bytes (`32` dimensions) gives three decisive hardware speedups ([Ch 1 §2](docs/math/01-paradigms-and-tower.md#2-the-32-dimensional-iterated-artinschreier-tower), [Ch 2 §3](docs/math/02-additive-fft-calculus.md#3-subfield-collapsed-additive-ffts-and-zero-multiply-calculus)):

1. **Triple Subfield Collapse:** In an unshifted transform of size $`T = 2^t \le 2^{24}`$, up to the top 8 butterfly stages use only `GF(2^8)` twiddles (`0.50` base-field multiplies/byte/stage across 4 decoupled byte planes), up to the next 8 stages use `GF(2^16)` Karatsuba twiddles (`0.75` multiplies/byte/stage), and only the remaining `max(0, t - 16)` bottom stages touch `GF(2^32)` (`1.125` multiplies/byte/stage).
2. **Zero-Multiply Formal Derivatives:** Because every vanishing polynomial is unit-normalized ($`s_j(v_j) = 1`$ and formal derivative $`s'_j(x) \equiv 1`$), differentiating a length-`len` novel-basis polynomial requires **zero field multiplications** — only an in-place ascending XOR sweep $`(Df)[i] = \bigoplus_{j \,:\, i_j = 0,\; i + 2^j < \mathrm{len}} f[i \mid 2^j]`$ ([Ch 2 §3.3](docs/math/02-additive-fft-calculus.md#33-zero-multiply-novel-basis-derivative)).
3. **Subtree Skipping (`O(T + B log B)`):** Evaluating a power-of-two aligned batch of `B = 2^b <= T` repairs anywhere in the `2^32` horizon prunes unused FFT branches to `T - B` directed half-butterflies plus one local size-`B` transform ([Ch 2 §3.4](docs/math/02-additive-fft-calculus.md#34-subtree-skipping-evaluation-and-dense-subtree-promotion)).

---

## 3. Mode 1: Exact Zero-Overhead Rateless Fountain

### Why Any `K` Packets Always Succeed

Let `T = next_pow2(K)`. Mode 1 defines the unique code polynomial $`P \in \mathbb{F}_{2^{32}}[x]`$ of degree `< T` satisfying:

```math
P(\omega_k) = D_k \quad (0 \le k < K), \qquad P(\omega_m) = 0 \quad (K \le m < T),
```

where $`\omega_i = \bigoplus_{j \,:\, i_j = 1} v_j`$ maps integer coordinates bijectively onto `GF(2^32)`. Systematic packet `k` transmits $`D_k`$; repair ordinal `r >= 0` evaluates $`P(\omega_{T + r})`$ at coordinates in `[T, 2^32)`, disjoint from the shortened ghost slots `G = [K, T)`.

Because `P` vanishes on all `T - K` ghost points, it factors as $`P(x) = D_G(x)\, F_0(x)`$ where $`D_G(x) = \prod_{g \in [K, T)}(x \oplus \omega_g)`$ is known and nonvanishing outside `[K, T)`, and $`\deg F_0 < K`$. Any `K` distinct received packets divide out $`D_G(x_i) \ne 0`$ to pin down $`F_0`$ at `K` distinct points — uniquely determining $`F_0`$, `P`, and every source packet with **zero probability of rank failure** ([Theorem 1.1](docs/math/01-paradigms-and-tower.md#12-polynomial-evaluation-and-the-exact-mds-rateless-guarantee)).

### Horizon-Free Swap-Ratio Decoding

Suppose `e_0` systematic indices $`L_0 \subset [0, K)`$ are lost (`S_0` survive) and replaced by *any* `e_0` distinct repair coordinates $`R_{\mathrm{set}} \subset [T, 2^{32})`$, even scattered across coordinates near `4 x 10^9`. With erasure locator $`L(x) = \prod_{\ell \in L_0}(x \oplus \omega_\ell)`$ and repair locator $`R(x) = \prod_{r \in R_{\mathrm{set}}}(x \oplus \omega_r)`$, Lagrange interpolation collapses onto the base domain $`V_t`$ ([Theorem 4.2](docs/math/03-mode1-core-and-swap-ratio.md#43-theorem-42-horizon-free-swap-ratio-decoding)):

```math
P(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[\,
\bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\,(\omega_\ell \oplus \omega_m)}
\;\oplus\;
\bigoplus_{r \in R_{\mathrm{set}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\,(\omega_\ell \oplus \omega_r)}
\right].
```

- **Decoder RAM never depends on the horizon:** Dominant payload workspace scales as `O(T * S)` (plus logarithmic `O(K log K)` / `O(T log T)` scalar and frequency scratch pools), independent of whether repairs arrive from coordinate `1,024` or `4,294,967,295`.
- **Adaptive regime dispatch:** Small erasures solve directly via tiled Cauchy products (`e_0 <= tau_direct`) or residual `e_0 x e_0` Cauchy solves (`tau_direct < e_0 <= tau_residual`, using discrete-log weights or subproduct trees); dense blocks dispatch to `O(T log T)` LCH transforms paired with log-domain Walsh–Hadamard (FWHT) locator convolutions; aligned burst patterns composed of **complete** `b`-packet `V_j`-coset fibers factor along $`Y = s_j(X)`$ into a shared degree-`K / b` solve ([Theorem 4.12](docs/math/06-mode1-adjoint-and-fiber-interpolation.md#497-subspace-fiber-quotient-interpolation-for-aligned-coset-loss-theorem-412)); and scattered `99%` loss merges sparse subproduct trees with on-grid squared-adjoint weights $`H'(\omega_r) = s_t(\omega_r)[(\mathcal{M}_i^\top \eta)_r]^2`$ ([Theorem 4.11](docs/math/06-mode1-adjoint-and-fiber-interpolation.md#496-on-grid-adjoint-interpolation-weights-on-the-natural-coset-theorem-411)).
- **Single-packet corruption catch:** Adding one `(K + 1)`-th packet turns the block into a $`[K + 1, K, d_{\min} = 2]`$ code verified by an exact barycentric residue sum — collapsing to `O(K)` scalar ops on the zero-loss (`e_0 = 0`) check, and using swap-ratio locator weights in general ([Theorem 4.9](docs/math/05-mode1-jets-and-syndrome.md#494-exact-k1-packet-barycentric-syndrome-verification-theorem-49)).

---

## 4. One-Way Optical Diode (`2^32` Horizon at `GF(2^16)` Speed)

Directly evaluating coordinates `c >= 65,536` enters Tier 3 (`GF(2^32)`). Serval eliminates `GF(2^32)` FFT butterflies across the **entire 4-billion-packet horizon** by partitioning coordinates into `65,536`-packet **epochs** `E = floor(c / 65536)`, writing $`\omega_c = b_E \oplus z`$ with $`z \in \mathbb{F}_{2^{16}}`$ ([Theorem 4.4](docs/math/04-mode1-locators-and-epochs.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase)). For `T > 65,536`, an outer `2^(t-16)`-fold reduction first collapses degree `< T` down to degree `< 65,536` on epoch `E` (`2^(t-16) - 1` `GF(2^16) x GF(2^32)` scalar-by-row products per output row, Theorem 4.4b).

Translating $`P_E(z) = P(b_E \oplus z)`$ once per epoch via a multiplication-free superset-XOR (zeta) sweep flanked by two diagonal scalings,

```math
U_{b_E} = \mathrm{diag}(w)^{-1}\, Z_S\, \mathrm{diag}(w), \qquad
P_E(z) = A(z) + B(z)\, v \quad \big(A, B \in \mathbb{F}_{2^{16}}[z]\big),
```

splits the four byte planes into **two independent `GF(2^16)` polynomials** `A(z)` and `B(z)`. All `65,536` repairs of the epoch then emit via fast 16-bit transforms: small blocks on early epochs (`T <= 256`, `E < 32`) use a direct transform (already at most five `GF(2^32)` stages), `M = min(T, 2^16) >= 512` uses persistent 256-point `GF(2^8)`-twiddle leaf traversal, and opt-in double-buffered incremental pacing removes epoch-boundary latency spikes across eligible uninterrupted sequential Tier-3 streams (all Tier-3 epochs `E >= 1` for `T >= 512` — including fused `T > 65,536` outer-group folds — plus later epochs `E >= 32` for `2 <= T <= 256` when epoch buffers are active, with persistent traversal-state lookahead for `512 <= T <= 32,768`).

---

## 5. Mode 2: Zero-Delay Causal Sliding-Window Streaming

Mode 2 maps sequence numbers cyclically into the 15-bit subspace $`y(\mathrm{seq}) = \omega_{\mathrm{seq} \bmod 32768} \in V_{15} \subset \mathbb{F}_{2^{16}}`$ (collision-free for every window `W <= 16,384`) and places parity coordinates $`x_r`$ in the disjoint upper half via a keyed odd-stride coset permutation. Each repair covering `[L_r, U_r)` is a causal Cauchy sum:

```math
P_r = \bigoplus_{j = L_r}^{U_r - 1} \frac{D_j}{x_r \oplus y(j)}.
```

1. **Chunked Micro-Coset Encoding (`O(W / 16)` payload ops/repair; [Theorems 5.1–5.2](docs/math/07-mode2-causal-streaming.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization)):** Naive encoding over `W = 16,384` packets touches `16,384` packets per repair. Instead, aligned chunks of size `G in [16, 256]` precompute an unshifted `GF(2^8)`-twiddle inverse LCH transform $`\tilde{D}`$ once (`0.50` multiplies/byte/stage). By Lagrange's identity on $`V_g`$, a chunk's Cauchy sum at shifted coordinate $`Z = x_r \oplus o`$ collapses to $`\tilde{D}(Z) / s_g(Z)`$; for each `16`-repair parity micro-coset (`B_p = 16`), Theorem 5.2's single-read weighted fold collapses each chunk into `16` rows (cutting `G = 256` upper-fold row traffic `2.65x`, `720 -> 272` rows/chunk), reducing per-repair payload multiply-accumulates **`16`-fold** (`O(W / 16)` per repair) while amortizing `16`-point forward transforms and `s_g(h)` evaluations to `O(W / G)` chunks per micro-coset.
2. **Three-Stage Progressive Causal Decoding ([Ch 7 §5.5](docs/math/07-mode2-causal-streaming.md#55-the-three-stage-causal-decoder)):**
   - **Stages 1–2 & 3a (Chunk Cancellation + Peeling):** Known aligned chunks cancel in bulk via rolling survivor polynomials; single-unknown equations peel immediately in `O(S)` and expose new singletons via same-coordinate endpoint differencing.
   - **Stage 3b (Coset-Compressed & Sub-Quadratic Burst Solver, [Theorem 5.3 (Ch 7 §5.5)](docs/math/07-mode2-causal-streaming.md#55-the-three-stage-causal-decoder)):** Unmasked bursts of `E` erasures invert in closed Cauchy form $`D_b = r_{y_b} \bigoplus_a d_{x_a} R_a / (y_b \oplus x_a)`$; when both erasure and repair sets consist of full aligned `16`-element `V_4` cosets, two-sided coset compression cuts payload multiply-accumulates by `16x` and scalar reciprocals by `256x` (with adaptive `V_b` compression, sparse/factored transform routes on large eligible bursts, and quadratic Cauchy fallback on irregular or tiny gaps).
   - **Stage 3c (Staggered Eliminator & Hot/Cold Partitioning):** Overlapping partial windows run bounded pivoted Gauss–Jordan elimination (up to `min(C_ring, 1024)` unknowns; persistent tableau up to `min(W, C_ring, 512)`) with interior Hall-matching commits; steady-state active equations stay in a cache-hot `64`-equation prefix (and `64 x 64` hot tableau), promoting to the demand-paged cold overflow tail only during extreme multi-burst loss.

---

## 6. Deep-Dive Reference Map

| Topic | Full Proofs & Worked Examples | C++20 / C99 Realization |
| :--- | :--- | :--- |
| Rateless exact-MDS factorization & paradigm tradeoffs | [Ch 1 §1](docs/math/01-paradigms-and-tower.md#1-rateless-and-causal-erasure-coding-from-first-principles) | [code_math.md §1](code_math.md#1-rateless-and-causal-erasure-coding) |
| 32-dim Artin–Schreier tower, Karatsuba & norm inverses | [Ch 1 §2](docs/math/01-paradigms-and-tower.md#2-the-32-dimensional-iterated-artinschreier-tower) | [code_math.md §2](code_math.md#2-tower-arithmetic) |
| Subfield-collapsed LCH-FFT, XOR derivative & basis conversion | [Ch 2 §3](docs/math/02-additive-fft-calculus.md#3-subfield-collapsed-additive-ffts-and-zero-multiply-calculus) | [code_math.md §3](code_math.md#3-additive-ffts) |
| Mode 1 Swap-Ratio decode, FWHT locators, epoch rebase & jets | [Ch 3 §4.1–§4.4](docs/math/03-mode1-core-and-swap-ratio.md#4-mode-1-exact-mds-horizon-free-block-fountain) · [Ch 4 §4.5–§4.8](docs/math/04-mode1-locators-and-epochs.md#45-erasure-and-repair-locators) · [Ch 5 §4.9.1–§4.9.5](docs/math/05-mode1-jets-and-syndrome.md#49-advanced-block-fountain-algorithms) · [Ch 6 §4.9.6–§4.9.7](docs/math/06-mode1-adjoint-and-fiber-interpolation.md#496-on-grid-adjoint-interpolation-weights-on-the-natural-coset-theorem-411) | [code_math.md §4](code_math.md#4-mode-1-block-fountain) |
| Mode 2 subspace-Cauchy chunks, burst solver & hot/cold state | [Ch 7 §5](docs/math/07-mode2-causal-streaming.md#5-mode-2-zero-delay-causal-sliding-window-coding) | [code_math.md §5](code_math.md#5-mode-2-sliding-window) |
| Zen 5 calibration experiments & algebraic bounds | [Ch 8 §6](docs/math/08-calibration-references-and-map.md#6-empirical-calibration-and-optimization-ledger) | [code_math.md §6](code_math.md#6-calibration-data-and-provenance) |

---

## 7. Primary Literature and References

- **Reed & Solomon (1960)** — Polynomial erasure codes over finite fields ([DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)).
- **Schechter (1959)** — Closed-form Cauchy matrix inversion ([DOI: 10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2)).
- **Artin & Schreier (1927)** & **Cantor (1989)** — Characteristic-2 quadratic towers and additive polynomial bases ([DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)).
- **Lin, Chung & Han (FOCS 2014 / IEEE TIT 2016)** — Novel polynomial basis and additive LCH-FFT erasure coding ([arXiv:1404.3458](https://arxiv.org/abs/1404.3458)).
- **Didier (2009)** & **Tang, Han & Chen (2026)** — Log-domain Walsh–Hadamard locator convolutions ([arXiv:0901.1886](https://arxiv.org/abs/0901.1886), [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)).
- **Chen et al. (IEEE TIT 2026)** — LCH-FFT Reed–Solomon erasure decoding ([DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)).
- **Luby et al. (RFC 6330)** & **Roca & Teibi (RFC 8681)** — RaptorQ and sliding-window RLC standards.
- **Taylor (`catid`)** — [Cheetah-RS](https://github.com/catid/cheetah), [Leopard-RS](https://github.com/catid/leopard), [Wirehair](https://github.com/catid/wirehair), and [Siamese](https://github.com/catid/siamese).

Complete bibliographic citations (including available DOIs, arXiv identifiers, and RFCs) for all eighteen references appear in **[Ch 8 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)**.
