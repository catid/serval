# Mathematical & Algorithmic Foundations of Serval — Chapter Index & Notation Hub

This guide indexes the complete **first-principles mathematical theory behind Serval's streaming erasure-coding engines**: the 32-bit and 64-bit iterated Artin–Schreier towers, subfield-collapsed Lin–Chung–Han (LCH) additive FFTs, **Serval v1** (zero-delay causal subspace-Cauchy streaming), **v2 streaming engines** (`M2-DEC`, `R4`/`R6`, `T32`, `T64`, and `STREAM_UEP`), empirical Zen 5 calibration, algebraic bounds, and the **27-theorem Lean 4 formalization** ([proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md), including the 8 shifted-Cauchy trace-mismatch theorems directly backing `T32` and `T64`).

> **Quick 5-minute overview.** For a concise architectural tour without full proofs, start with **[math.md](math.md)**.

> **Implementation mapping.** Both v1 and v2 theorems, algorithms, SIMD kernels, and tests are mapped section-by-section to C++20/C99 sources in **[code_math.md](code_math.md)** (Serval v1 in §1–§9; v2 streaming engines under `src/internal/v2_common/` and `src/internal/v2_stream/` in §10).

- **Serval v1 (`SERVAL_WIRE_V1 = 0`, [Ch. 1–2](docs/math/01-paradigms-and-tower.md), [Ch. 7–7b](docs/math/07-mode2-causal-streaming.md)):** Causal subspace-Cauchy sliding-window streaming ($`16 \le W \le 16{,}384`$), origin-translated $`\mathbb{F}_{2^8}`$-twiddle chunk transforms, single-read micro-coset folding, three-stage causal decoding with coset-compressed dense burst solves, and demand-paged hot/cold Gauss–Jordan staircases.
- **Serval v2 Streaming ([Ch. 9](docs/math/09-serval-v2-streaming.md), [Ch. 10](docs/math/10-serval-v2-formal-proofs.md) & [Ch. 11](docs/math/11-serval-v2-uep-streaming.md)):** `STREAM_R4`/`R6` steady-state odd-DFT + polynomial-moment linear windows decoded by `M2-DEC` ($`U \times V`$ rectangular $`\mathbb{F}_{2^{32}}`$ RREF), `STREAM_T32`/experimental `T64` 67-byte variable-length shifted-Cauchy burst codecs (verified by `ShiftedCauchy.lean`, 8 theorems inside the 27-theorem Lean 4 package), and `STREAM_UEP` variable-length multi-tier priority streaming (`GF(2^8)`/`GF(2^16)`/`GF(2^32)`, Jeff Reid self-reciprocal `SR4`/`SR6` RS cohorts, and 2-stage H-first Schur RREF).

> **Lineage.** The base tower polynomials (primitive RS `0x11D`, $`\alpha = \mathtt{0x20}`$, $`\beta = \mathtt{0x2000}`$), Cantor-8 basis, and subfield-collapsed $`\Phi_{16}/\Phi_{32}`$ conventions match [Cheetah-RS](docs/math/08-calibration-references-and-map.md#ref-cheetah) bit for bit.

---

## Chapter Guide (`docs/math/`)

Every chapter below is kept compact (`< 22 KiB`) for fast GitHub MathJax rendering and cross-linked to notation, references, and Lean proofs:

| # | Chapter | Scope & Headline Theorems | Read Time |
| :---: | :--- | :--- | :---: |
| **1** | [**Ch. 1: Paradigms & Tower**](docs/math/01-paradigms-and-tower.md) | §1–§2: Streaming paradigms & 32-dim / 64-dim iterated Artin–Schreier tower with triple subfield collapse (Thm. 2.1). | ~6 min |
| **2** | [**Ch. 2: Additive FFT Calculus**](docs/math/02-additive-fft-calculus.md) | §3: LCH butterflies, shifted stage collapse (Thm. 3.1), 0-mul derivative (Lem. 3.1) & XOR basis conversion (Prop. 3.2). | ~6 min |
| **7** | [**Ch. 7: Serval v1 Causal Streaming**](docs/math/07-mode2-causal-streaming.md) | §5.1–§5.6: Subspace-Cauchy chunks (Thm. 5.1), single-read fold (Thm. 5.2), 3-stage causal decoder & coset-compressed burst solver (Thm. 5.3). | ~7 min |
| **7b** | [**Ch. 7b: Serval v1 Burst & State Details**](docs/math/07b-mode2-burst-and-state-details.md) | §5.3.1–§5.5.2 Proofs & Mechanics: Super-block pacing, 3-route Stage-3b bursts, global rolling survivor polynomials & hot/cold partitioning. | ~6 min |
| **8** | [**Ch. 8: Calibration, Bounds & Refs**](docs/math/08-calibration-references-and-map.md) | §6–§8: Zen 5 calibration suite, optimization ledger, algebraic bounds & primary references. | ~6 min |
| **9** | [**Ch. 9: Serval v2 Streaming Engines**](docs/math/09-serval-v2-streaming.md) | §9: Tower $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$, `M2-DEC` RREF (`A`-scaled hysteresis, lazy replay), `R4`/`R6` linear windows (`W <= 16K`), and `T32`/`T64` shifted-Cauchy fastpaths. | ~7 min |
| **10** | [**Ch. 10: Serval v2 Lean 4 Formalization**](docs/math/10-serval-v2-formal-proofs.md) | §10: Complete 27-theorem Lean 4 suite (highlighting the 8 `ShiftedCauchy.lean` trace-mismatch streaming theorems alongside the archived constant-read/pencil theorems in `proofs/serval_v2_bounds/`). | ~6 min |
| **11** | [**Ch. 11: Serval v2 UEP Streaming**](docs/math/11-serval-v2-uep-streaming.md) | §11: Unpadded variable-length planar slots, nested `HIGH`/`MID`/`LOW` EGS equations, Jeff Reid self-reciprocal `SR4`/`SR6` RS cohorts, 2-stage H-first Schur decoding & 16 B `CRC-16` framing. | ~7 min |

### Recommended Reading Paths

- **New to algebraic streaming erasure coding (~19 min):** [**Ch. 1**](docs/math/01-paradigms-and-tower.md) → [**Ch. 2**](docs/math/02-additive-fft-calculus.md) → [**Ch. 7**](docs/math/07-mode2-causal-streaming.md).
- **Serval v1 real-time causal streaming (~13 min):** [**Ch. 7**](docs/math/07-mode2-causal-streaming.md) → [**Ch. 7b**](docs/math/07b-mode2-burst-and-state-details.md).
- **Serval v2 streaming, UEP & Lean 4 formal proofs (~20 min):** [**Ch. 9**](docs/math/09-serval-v2-streaming.md) → [**Ch. 10**](docs/math/10-serval-v2-formal-proofs.md) → [**Ch. 11**](docs/math/11-serval-v2-uep-streaming.md).

---

## Notation and Conventions

| Symbol | Meaning |
| :--- | :--- |
| $`\mathbb{F}_{2^b}`$ | Binary field of degree $`b \in \{8, 16, 32, 64\}`$ and cardinality $`2^b`$; characteristic 2 ($`a + b = a - b = a \oplus b`$). |
| $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$ | Fourth Artin–Schreier tower rung $`\mathbb{F}_{2^{32}}[w]/(w^2 + w + \mathtt{0x20000000})`$ used by v2 `T64`. |
| $`S`$ | Payload length per packet ($`S \ge 1`$ B in Serval v1 / `R4`/`R6`; variable $`0 \le S \le 64`$ B in `T32`/`T64`). |
| $`v_0, \dots, v_{31},\; \omega_i`$ | Ordered $`\mathbb{F}_2`$-basis of $`\mathbb{F}_{2^{32}}`$, subspaces $`V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})`$, bijection $`\omega_i = \bigoplus_{j : i_j = 1} v_j`$. |
| $`s_j(x),\; \bar{X}_k(x)`$ | Monic vanishing polynomial of $`V_j`$ ($`s_j(v_j) = 1`$, $`s'_j \equiv 1`$) and LCH novel basis $`\bar{X}_k = \prod_{j : k_j = 1} s_j`$. |
| $`W, G, B_p`$ | Streaming window width $`W`$, v1 chunk size $`G = 2^g \in [16, 256]`$, and v1 parity micro-coset size $`B_p = 16`$. |
| $`U, V, L_{\mathrm{dft}}, m`$ | v2 streaming parameters: `M2-DEC` RREF tableau ($`U \times V`$), `R4`/`R6` DFT period $`L = A d \in \{15, 85, 255\}`$, moment count $`m \in \{4, 6\}`$. |
| $`T_{32}, T_{64}`$ | Shifted-Cauchy trace-mismatch shifts: $`T_{32} = \mathtt{0x80000000}`$ (`T32`) and $`T_{64} = 2^{63}`$ (`T64`). |
| $`\tau_s,\; q_{\mathrm{wire}},\; g_4, g_6`$ | `STREAM_UEP` priority tier $`\tau_s \in \{0, 1, 2\}`$ (`HIGH`, `MID`, `LOW`), per-plane wire watermark $`q_{\mathrm{wire}}`$, and palindromic RS cohort generators $`g_4(x), g_6(x)`$ over $`\mathbb{F}_{2^8}`$ (`0x11D`). |
| Conventions | Empty sums equal $`0`$; empty products equal $`1`$; $`0^0 = 1`$; $`i \preceq j`$ denotes bitwise submask inclusion ($`i \mathbin{\&} j = i`$). |
