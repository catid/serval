# Mathematical & Algorithmic Foundations of Serval — Chapter Index & Notation Hub

This guide indexes the complete **first-principles mathematical theory behind Serval**: the 32-bit iterated Artin–Schreier finite-field tower, subfield-collapsed Lin–Chung–Han (LCH) additive FFTs, Mode 1 (an exact-MDS `ε = 0` block fountain across the full `2³²` coordinate horizon), Mode 2 (a zero-delay causal sliding-window streaming code), worked hexadecimal examples, algebraic lower bounds, and empirical Zen 5 calibration crossovers. Serval builds directly on the finite-field tower architecture of Cheetah-RS ([Taylor, `catid/cheetah`](docs/math/08-calibration-references-and-map.md#ref-cheetah)).

> **Quick 5-minute overview.** For a concise architectural tour of the core ideas without full proofs, start with **[math.md](math.md)**.

> **Implementation mapping.** The principal theorems, equations, and implemented algorithms in these chapters are mapped section-by-section to their C++20/C99 sources, wire headers, SIMD kernels, and verification tests in **[code_math.md](code_math.md)**.

- **Mode 1 — Exact-MDS horizon-free block fountain ([Ch 3](docs/math/03-mode1-core-and-swap-ratio.md), [Ch 4](docs/math/04-mode1-locators-and-epochs.md), [Ch 5](docs/math/05-mode1-jets-and-syndrome.md), [Ch 6](docs/math/06-mode1-adjoint-and-fiber-interpolation.md)).** Protects any block size `1 <= K <= 2^24 - 1 = 16,777,215` (`S >= 1` B) with **zero extra-packet overhead (`ε = 0`)** across `2³²` coordinates, shuffle-free lazy tier escalation through `GF(2⁸) ⊂ GF(2¹⁶) ⊂ GF(2³²)`, `O(T + B log B)` subtree-skipping coset emission, `GF(2¹⁶)` additive epoch rebasing, bivariate Hermite random-access jets, `(K + 1)`-packet barycentric verification, and horizon-free Swap-Ratio decoding.
- **Mode 2 — Zero-delay causal sliding-window code ([Ch 7](docs/math/07-mode2-causal-streaming.md)).** Protects continuous real-time streams over windows `16 <= W <= 16,384` with zero block-buffering delay via origin-translated `GF(2⁸)`-twiddle subspace-Cauchy chunks, single-read `16`-repair micro-coset folds, and a three-stage progressive causal and coset-compressed burst decoder.

> **Lineage.** The field polynomials (`0x11B`, `α = 0x20`, `β = 0x2000`), the byte and element packing orders, the Cantor-8 basis, the vanishing polynomials, and the subfield-collapsed tower transform conventions (`Φ₁₆`, `Φ₃₂` of [Ch 2 §3.2](docs/math/02-additive-fft-calculus.md#32-theorem-31-per-stage-and-shifted-subfield-collapse)) coincide with Cheetah-RS ([Taylor, `catid/cheetah`](docs/math/08-calibration-references-and-map.md#ref-cheetah)) bit for bit.

---

## Chapter Guide (`docs/math/`)

Each chapter is focused, fast-rendering in GitHub's browser viewer, and cross-linked to notation, primary references, and code:

| # | Chapter | Scope & Headline Theorems | Reading Time |
| :---: | :--- | :--- | :---: |
| **1** | [**Ch 1: Paradigms & Tower**](docs/math/01-paradigms-and-tower.md) | §1–§2: Exact-MDS factorization (Thm 1.1), 32-dim Artin–Schreier tower & triple collapse (Thm 2.1) | ~8 min |
| **2** | [**Ch 2: Additive FFT Calculus**](docs/math/02-additive-fft-calculus.md) | §3: LCH butterflies, shifted stage collapse (Thm 3.1), 0-mul derivative (Lem 3.1) & XOR basis conversion (Prop 3.2) | ~6 min |
| **3** | [**Ch 3: Mode 1 Core & Swap-Ratio**](docs/math/03-mode1-core-and-swap-ratio.md) | §4.1–§4.4: Lazy tier escalation (Thm 4.1), online setup, Swap-Ratio decode (Thm 4.2) & regime dispatch | ~8 min |
| **4** | [**Ch 4: Locators & Epoch Rebase**](docs/math/04-mode1-locators-and-epochs.md) | §4.5–§4.8: Subfield/MW locators (Thms 4.3A–C), additive epoch rebase (Thms 4.4, 4.4b), anchor shift (Thm 4.6) & direct sparse fusion (Prop 4.7) | ~9 min |
| **5** | [**Ch 5: Hermite Jets & (K+1) Check**](docs/math/05-mode1-jets-and-syndrome.md) | §4.9.1–§4.9.5: Incremental rebase, Hermite jets (Thm 4.8), `(K+1)` syndrome check (Thm 4.9) & monotonic admission (Thm 4.10) | ~8 min |
| **6** | [**Ch 6: Adjoint & Fiber Quotients**](docs/math/06-mode1-adjoint-and-fiber-interpolation.md) | §4.9.6–§4.9.7: On-grid squared-adjoint weights (Thm 4.11) & subspace-fiber quotient interpolation (Thm 4.12) | ~5 min |
| **7** | [**Ch 7: Mode 2 Causal Streaming**](docs/math/07-mode2-causal-streaming.md) | §5.1–§5.6: Subspace-Cauchy chunks (Thm 5.1), single-read fold (Thm 5.2), 3-stage causal decoder & Stage-3b coset-compressed Cauchy burst solver (Thm 5.3) | ~10 min |
| **8** | [**Ch 8: Calibration, Bounds & Refs**](docs/math/08-calibration-references-and-map.md) | §6–§8: Zen 5 calibration suite, optimization ledger, seven algebraic bounds & performance barriers, and 18 primary references | ~6 min |

### Recommended Reading Paths

- **New to algebraic erasure coding (~22 min):** Read [**Ch 1: Paradigms & Tower**](docs/math/01-paradigms-and-tower.md) → [**Ch 2: Additive FFT Calculus**](docs/math/02-additive-fft-calculus.md) → [**Ch 3: Mode 1 Core & Swap-Ratio**](docs/math/03-mode1-core-and-swap-ratio.md) for the complete self-contained path from polynomial evaluation to subfield-collapsed LCH butterflies and Swap-Ratio decoding.
- **Mode 1 horizon-free block fountain (~30 min):** Start at [**Ch 3**](docs/math/03-mode1-core-and-swap-ratio.md) and [**Ch 4**](docs/math/04-mode1-locators-and-epochs.md) for lazy tier escalation, locator engines, and `GF(2¹⁶)` epoch rebasing, then continue to [**Ch 5**](docs/math/05-mode1-jets-and-syndrome.md) and [**Ch 6**](docs/math/06-mode1-adjoint-and-fiber-interpolation.md) for Hermite jets, `(K + 1)` syndrome verification, squared-adjoint weights, and fiber-quotient burst decoding.
- **Mode 2 real-time causal streaming (~18 min):** Read [**Ch 1 (§1.1–§1.2)**](docs/math/01-paradigms-and-tower.md) + [**Ch 2 (§3.1–§3.2)**](docs/math/02-additive-fft-calculus.md), then jump straight to [**Ch 7: Mode 2 Causal Streaming**](docs/math/07-mode2-causal-streaming.md).
- **Systems calibration, lower bounds & code audit (~15 min):** Pair [**Ch 8: Calibration, Bounds & Refs**](docs/math/08-calibration-references-and-map.md) with **[code_math.md](code_math.md)** and **[docs/ALGORITHMIC_OPTIMIZATIONS.md](docs/ALGORITHMIC_OPTIMIZATIONS.md)**.

---

## Notation and Conventions

| Symbol | Meaning |
| :--- | :--- |
| `GF(2^b)` | Binary field of extension degree `b in {8, 16, 32}` and cardinality `2^b`. Characteristic 2: $`a + b = a - b = a \oplus b`$. |
| `K, S` | Mode 1 source packet count (`1 <= K <= 2^24 - 1`) and payload length in bytes (`S >= 1`). |
| `T = 2^t` | Mode 1 transform size, $`T = \mathrm{next\_pow2}(K)`$, `K <= T <= 2^24`. Shortened slots `m in [K, T)` carry the known value `0`. |
| `L` | Quarter-plane length `L = ceil(S/4)` bytes. Byte-plane counts are written `n_p in {2, 4}`. |
| `v_0, ..., v_31` | Ordered `GF(2)`-basis of `GF(2^32)` (§2.4). $`V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})`$, $`\lvert V_j \rvert = 2^j`$, with $`V_8 = \mathbb{F}_{2^8}`$, $`V_{16} = \mathbb{F}_{2^{16}}`$, $`V_{32} = \mathbb{F}_{2^{32}}`$. |
| $`W_{24} \subset W_{32}`$ | `W_24 = V_24` contains every unshifted single-block transform domain; $`W_{32} = V_{32} = \mathbb{F}_{2^{32}}`$ is the coordinate horizon. |
| $`\omega_i`$ | The `GF(2)`-linear indexing bijection $`\omega_i = \bigoplus_{j : i_j = 1} v_j`$ from `[0, 2^32)` onto `GF(2^32)`; $`\omega_{i \oplus e} = \omega_i \oplus \omega_e`$. |
| `s_j(x)` | Monic vanishing polynomial of `V_j`, `deg s_j = 2^j`, with `s_j(v_j) = 1` for `j < 32` and $`s'_j \equiv 1`$ (Theorem 2.1). |
| $`\bar{X}_k(x)`$ | Lin–Chung–Han novel basis polynomial $`\bar{X}_k = \prod_{j : k_j = 1} s_j`$, of degree `k`. |
| `S_0, L_0, e_0` | Mode 1 surviving systematic indices, lost systematic indices, and $`e_0 = \lvert L_0 \rvert`$. |
| `R_set` | The `e_0` selected repair coordinate indices, all in `[T, 2^32)`. |
| `L(x), R(x)` | Erasure locator $`\prod_{\ell \in L_0} (x \oplus \omega_\ell)`$ and repair locator $`\prod_{r \in R_{\mathrm{set}}} (x \oplus \omega_r)`$. |
| `U_b` | Translation operator $`(U_b f)(x) = f(x \oplus b)`$ on polynomials (§4.6). |
| `W, G, B_p` | Mode 2 window width, chunk size `G = 2^g` (`16 <= G <= 256`), parity micro-coset size `B_p = 2^p` (`p = 4`). |
| Conventions | Empty sums are `0` and empty products are `1`. `k_j` denotes bit `j` of the integer `k`. "xor" on integers is bitwise. |
