# Mathematical & Algorithmic Foundations of Serval — Chapter Index & Notation Hub

This guide indexes the complete **first-principles mathematical theory behind Serval v1 and Serval v2**: the 32-bit and 64-bit iterated Artin–Schreier towers, subfield-collapsed Lin–Chung–Han (LCH) additive FFTs, **v1 Mode 1** (exact-MDS $`\varepsilon = 0`$ block fountain across $`2^{32} - T`$ repair coordinates), **v1 Mode 2** (zero-delay causal Cauchy streaming), **v2 streaming & block-fountain engines** (`M2-DEC`, `R4`/`R6`, `T32`/`T64`, `BLOCK_PC`, `BLOCK_P32`, and experimental S-5 profiles), empirical Zen 5 calibration, algebraic lower bounds, and the **27-theorem Palomar Lean 4 formalization** ([proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)).

> **Quick 5-minute overview.** For a concise architectural tour without full proofs, start with **[math.md](math.md)**.

> **Implementation mapping.** Both v1 and v2 theorems, algorithms, SIMD kernels, and tests are mapped section-by-section to C++20/C99 sources in **[code_math.md](code_math.md)** (v1 in §1–§10; v2 engines under `src/internal/v2_common/`, `src/internal/v2_stream/`, and `src/internal/v2_fountain/` in §11).

- **Serval v1 (`SERVAL_WIRE_V1 = 0`, [Ch. 1–7b](docs/math/01-paradigms-and-tower.md)):** Unconditional exact-MDS Mode 1 block fountain ($`1 \le K \le 2^{24} - 1`$, $`2^{32} - T`$ repair coordinates, shuffle-free lazy tier escalation, $`\mathbb{F}_{2^{16}}`$ epoch rebase, Hermite jets, $`(K + 1)`$ barycentric check, squared-adjoint weights, fiber quotients) plus v1 Mode 2 causal subspace-Cauchy sliding-window streaming ($`16 \le W \le 16{,}384`$).
- **Serval v2 (opt-in additive profiles, [Ch. 9](docs/math/09-block-pencil-and-streaming-v2.md) & [Ch. 10](docs/math/10-serval-v2-formal-proofs.md)):** `STREAM_R4`/`R6` steady-state odd-DFT + polynomial-moment linear windows decoded by `M2-DEC` ($`U \times V`$ rectangular $`\mathbb{F}_{2^{32}}`$ RREF), `STREAM_T32`/`T64` 67-byte variable-length shifted-Cauchy burst codecs, and `BLOCK_PC` (`PC6`/`PC5`, $`h = 48`$) / `BLOCK_P32` ($`h = 32`$) conditional-rank Krylov matrix-pencil fountains over $`\mathbb{F}_2[x]/(x^{64}+x^4+x^3+x+1)`$ (`0x1B`, $`\theta = x`$), backed by **27 machine-checked Lean 4 theorems**.

> **Lineage.** The base tower polynomials (primitive RS `0x11D`, $`\alpha = \mathtt{0x20}`$, $`\beta = \mathtt{0x2000}`$), Cantor-8 basis, and subfield-collapsed $`\Phi_{16}/\Phi_{32}`$ conventions match [Cheetah-RS](docs/math/08-calibration-references-and-map.md#ref-cheetah) bit for bit.

---

## Chapter Guide (`docs/math/`)

Every chapter below is kept compact (`< 22 KiB`) for fast GitHub MathJax rendering and cross-linked to notation, references, and Lean proofs:

| # | Chapter | Scope & Headline Theorems | Read Time |
| :---: | :--- | :--- | :---: |
| **1** | [**Ch. 1: Paradigms & Tower**](docs/math/01-paradigms-and-tower.md) | §1–§2: v1 exact-MDS factorization (Thm. 1.1) vs. v2 conditional-rank tradeoffs; 32-dim Artin–Schreier tower & triple collapse (Thm. 2.1). | ~8 min |
| **2** | [**Ch. 2: Additive FFT Calculus**](docs/math/02-additive-fft-calculus.md) | §3: LCH butterflies, shifted stage collapse (Thm. 3.1), 0-mul derivative (Lem. 3.1) & XOR basis conversion (Prop. 3.2). | ~6 min |
| **3** | [**Ch. 3: v1 Mode 1 Core & Swap-Ratio**](docs/math/03-mode1-core-and-swap-ratio.md) | §4.1–§4.4: Lazy tier escalation (Thm. 4.1), online setup, Swap-Ratio decode (Thm. 4.2) & regime dispatch. | ~8 min |
| **4** | [**Ch. 4: Locators & Epoch Rebase**](docs/math/04-mode1-locators-and-epochs.md) | §4.5–§4.8: Subfield/multi-window locators (Thms. 4.3A–C), additive epoch rebase (Thms. 4.4–4.5), anchor shift (Thm. 4.6) & sparse fusion (Prop. 4.7). | ~7 min |
| **4b** | [**Ch. 4b: Locator & Epoch Proofs**](docs/math/04b-mode1-epoch-and-locator-proofs.md) | §4.5–§4.7 Proofs: Full proofs of Lemma 4.3, Theorems 4.3C, 4.4, 4.4b, 4.5, 4.6, and worked hexadecimal examples. | ~5 min |
| **5** | [**Ch. 5: Hermite Jets & $`(K+1)`$ Check**](docs/math/05-mode1-jets-and-syndrome.md) | §4.9.1–§4.9.5: Incremental rebase, Hermite jets (Thm. 4.8), $`(K+1)`$ syndrome check (Thm. 4.9) & monotonic admission (Thm. 4.10). | ~8 min |
| **6** | [**Ch. 6: Adjoint, Fibers & Aligned Grids**](docs/math/06-mode1-adjoint-and-fiber-interpolation.md) | §4.9.6–§4.9.8: On-grid squared-adjoint weights (Thm. 4.11), subspace-fiber quotient interpolation (Thm. 4.12) & unsplit narrow-$`q`$ aligned repair-grid contraction (Thm. 4.13). | ~7 min |
| **7** | [**Ch. 7: v1 Mode 2 Causal Streaming**](docs/math/07-mode2-causal-streaming.md) | §5.1–§5.6: Subspace-Cauchy chunks (Thm. 5.1), single-read fold (Thm. 5.2), 3-stage causal decoder & coset-compressed burst solver (Thm. 5.3). | ~7 min |
| **7b** | [**Ch. 7b: v1 Mode 2 Burst & State Details**](docs/math/07b-mode2-burst-and-state-details.md) | §5.3.1–§5.5.2 Proofs & Mechanics: Super-block pacing, 3-route Stage-3b bursts, global rolling survivor polynomials & hot/cold partitioning. | ~6 min |
| **8** | [**Ch. 8: Calibration, Bounds & Refs**](docs/math/08-calibration-references-and-map.md) | §6–§8: Zen 5 calibration suite, optimization ledger, v1 + v2 impossibility bounds & 18 primary references. | ~6 min |
| **9** | [**Ch. 9: Serval v2 Pencils & Streaming**](docs/math/09-block-pencil-and-streaming-v2.md) | §9: Dual $`\mathbb{F}_{2^{64}}`$ fields, `M2-DEC` RREF (`A`-scaled hysteresis, lazy replay), `R4`/`R6` linear windows (`W ≤ 16K`), `T32`/`T64` shifted-Cauchy fastpaths, `BLOCK_PC`/`P32` Krylov pencils & S-5. | ~8 min |
| **10** | [**Ch. 10: Serval v2 Lean 4 Formalization**](docs/math/10-serval-v2-formal-proofs.md) | §10: Complete 27-theorem Palomar Lean 4 suite (8 constant-read MDS + 11 matrix-pencil/PC + 8 shifted-Cauchy trace-mismatch proofs) & scope boundaries. | ~6 min |

### Recommended Reading Paths

- **New to algebraic erasure coding (~22 min):** [**Ch. 1**](docs/math/01-paradigms-and-tower.md) → [**Ch. 2**](docs/math/02-additive-fft-calculus.md) → [**Ch. 3**](docs/math/03-mode1-core-and-swap-ratio.md).
- **Serval v2 architecture & formal proofs (~15 min):** [**Ch. 9**](docs/math/09-block-pencil-and-streaming-v2.md) → [**Ch. 10**](docs/math/10-serval-v2-formal-proofs.md) → [**Ch. 8 (§6.3)**](docs/math/08-calibration-references-and-map.md#63-fundamental-impossibility-bounds-and-algebraic-limits).
- **v1 Mode 1 horizon-free block fountain (~30 min):** [**Ch. 3**](docs/math/03-mode1-core-and-swap-ratio.md) → [**Ch. 4**](docs/math/04-mode1-locators-and-epochs.md) → [**Ch. 5**](docs/math/05-mode1-jets-and-syndrome.md) → [**Ch. 6**](docs/math/06-mode1-adjoint-and-fiber-interpolation.md).
- **v1 Mode 2 real-time causal streaming (~15 min):** [**Ch. 7**](docs/math/07-mode2-causal-streaming.md) → [**Ch. 7b**](docs/math/07b-mode2-burst-and-state-details.md).

---

## Notation and Conventions

| Symbol | Meaning |
| :--- | :--- |
| $`\mathbb{F}_{2^b}`$ | Binary field of degree $`b \in \{8, 16, 32, 64\}`$ and cardinality $`2^b`$; characteristic 2 ($`a + b = a - b = a \oplus b`$). |
| $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$ vs. $`L`$ | Two isomorphic but distinct 64-bit representations: Artin–Schreier tower $`\mathbb{F}_{2^{32}}[w]/(w^2+w+\mathtt{0x20000000})`$ (`T64`) vs. polynomial field $`L = \mathbb{F}_2[x]/(x^{64}+x^4+x^3+x+1)`$ (`0x1B`, $`\theta = x`$, `BLOCK_PC`/`BLOCK_P32`). |
| $`K, S`$ | Block source packet count (v1: $`1 \le K \le 2^{24} - 1`$; v2 `BLOCK_PC`/`P32`: $`K \in \{1024, 4096, 16384\}`$) and payload length $`S \ge 1`$ B. |
| $`T = 2^t`$ | v1 Mode 1 transform size $`T = \mathrm{next\_pow2}(K)`$; shortened ghost slots $`G = [K, T)`$ carry $`0`$. |
| $`v_0, \dots, v_{31},\; \omega_i`$ | Ordered $`\mathbb{F}_2`$-basis of $`\mathbb{F}_{2^{32}}`$, subspaces $`V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})`$, bijection $`\omega_i = \bigoplus_{j : i_j = 1} v_j`$. |
| $`s_j(x),\; \bar{X}_k(x)`$ | Monic vanishing polynomial of $`V_j`$ ($`s_j(v_j) = 1`$, $`s'_j \equiv 1`$) and LCH novel basis $`\bar{X}_k = \prod_{j : k_j = 1} s_j`$. |
| $`S_0, L_0, e_0, R_{\mathrm{set}}`$ | v1 Mode 1 surviving systematic indices, lost systematic indices ($`e_0 = \lvert L_0 \rvert`$), and selected repair coordinates in $`[T, 2^{32})`$. |
| $`W, G, B_p`$ | Streaming window width $`W`$, v1 chunk size $`G = 2^g \in [16, 256]`$, and v1 parity micro-coset size $`B_p = 16`$. |
| $`U, V, L_{\mathrm{dft}}, m`$ | v2 streaming parameters: `M2-DEC` RREF tableau ($`U \times V`$), `R4`/`R6` DFT period $`L = A d \in \{15, 85, 255\}`$, moment count $`m \in \{4, 6\}`$. |
| $`s, h, n, f`$ | v2 block fountain parameters: sparse precode checks $`s`$, heavy pencil rows $`h \in \{48, 32\}`$, intermediate count $`n = K + s + h`$, free binary nullspace dimension $`f \le h`$. |
| Conventions | Empty sums equal $`0`$; empty products equal $`1`$; $`0^0 = 1`$; $`i \preceq j`$ denotes bitwise submask inclusion ($`i \mathbin{\&} j = i`$). |
