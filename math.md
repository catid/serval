# How Serval Works — A 5-Minute Mathematical Tour

Serval is a versioned dual-generation **causal sliding-window streaming erasure-coding** library spanning **Serval v1 (`SERVAL_WIRE_V1 = 0`, frozen wire format)** and opt-in **Serval v2** streaming profiles:

- **Serval v1 — Causal Subspace-Cauchy Sliding-Window Streaming:** Protects a live stream across a rolling window $`16 \le W \le 16{,}384`$ with **zero block-buffering delay** via origin-translated subspace-Cauchy chunk transforms and a three-stage causal decoder (`GF(2^16)` default or `GF(2^32)`).
- **v2 Streaming (`R4`/`R6` + `M2-DEC`, `T32`, `T64`, `STREAM_UEP`):** Adds linear-window steady-state odd-DFT + polynomial-moment streaming (`R4`/`R6` decoded by rectangular RREF `M2-DEC`), 67-byte variable-length tiny-packet burst codecs (`T32` / opt-in experimental exact-MDS `GF(2^64)` `T64`) backed by machine-checked Lean 4 trace-mismatch nonsingularity proofs within the **27-theorem Lean 4 formalization** ([proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)), and first-class variable-length multi-tier Unequal Error Protection (`STREAM_UEP`) with two-stage H-first Schur decoding and Jeff Reid self-reciprocal Reed–Solomon cohorts.

> **Where to go deeper.** Full theorem statements, proofs, hexadecimal examples, and v2 derivations live in **[math_details.md](math_details.md)** (`docs/math/`). Exact C++20/C99 symbols, wire headers, SIMD kernels, and memory formulas live in **[code_math.md](code_math.md)**.

---

## 1. Streaming Paradigms & Finite-Field Engines (v1 vs. v2)

All Serval streaming profiles work over binary finite fields of characteristic $`2`$ (where $`a + b = a - b = a \oplus b`$):

| Profile Family | Generation | Active Field(s) | Core Recovery Guarantee |
| :--- | :---: | :--- | :--- |
| **Serval v1 Causal Cauchy** | v1 (`0`) | Tower $`\mathbb{F}_{2^{16}}`$ (default) or $`\mathbb{F}_{2^{32}}`$ | Unique recovery whenever covering Cauchy rows have full column rank; supports arbitrary burst lengths $`E \le W`$. |
| **`STREAM_R4`/`R6` + `M2-DEC`** | v2 (`1`) | Tower $`\mathbb{F}_{2^{16}}`$ freq + $`\mathbb{F}_{2^{32}}`$ moments | Full Gauss–Jordan RREF over $`\mathbb{F}_{2^{32}}`$ ($`U \times V`$ tableau) on steady-state rolling windows ($`W \in \{64..16{,}384\}`$). |
| **`STREAM_T32` / `T64`** | v2 (`2`, `100`) | Tower $`\mathbb{F}_{2^{32}}`$ / $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$ ($`\gamma = \mathtt{0x20000000}`$) | Shifted-Cauchy trace-mismatch nonsingularity + 1-byte $`\mathbb{F}_{2^8}`$-inv flag marker (`67 B`, `0..64 B` variable payloads). |
| **`STREAM_UEP`** | v2 (`101`) | $`\mathbb{F}_{2^8}`$ (`0x11D`), $`\mathbb{F}_{2^{16}}`$ or $`\mathbb{F}_{2^{32}}`$ | Unpadded variable-length planar slots + nested `HIGH`/`MID`/`LOW` priority EGS equations, Jeff Reid self-reciprocal `SR4`/`SR6` RS cohorts, and 2-stage H-first Schur RREF. |

---

## 2. The Iterated Artin–Schreier Tower & Subfield-Collapsed Additive FFT

Serval stacks quadratic Artin–Schreier extensions over the primitive Reed–Solomon byte field $`\mathbb{F}_{2^8}`$ (`0x11D`), adding a fourth rung for v2 `T64`:

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(\mathtt{0x11D}), \quad
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20}), \quad
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \mathtt{0x2000}), \quad
\mathbb{F}_{2^{64}}^{\mathrm{tower}} = \mathbb{F}_{2^{32}}[w]/(w^2 + w + \mathtt{0x20000000}).
```

Because $`\lvert \mathbb{F}_{2^b}^* \rvert = 2^b - 1`$ is odd, multiplicative FFTs cannot use nontrivial **power-of-two-order** roots of unity in characteristic $`2`$ (odd-order multiplicative DFTs still exist and power v2 `R4`/`R6`). For power-of-two chunk transforms in Serval v1, Serval evaluates polynomials on $`\mathbb{F}_2`$-linear subspaces $`V_g`$ in the **Lin–Chung–Han (LCH) novel basis**:

```math
P(x) = \sum_{k=0}^{G-1} c_k\, \bar{X}_k(x), \qquad \bar{X}_k(x) = \prod_{j : k_j = 1} s_j(x), \qquad s_0(x) = x,\;\; s_{j+1}(x) = s_j(x)^2 \oplus s_j(x).
```

Extending Cantor's 8-bit basis across all 32 dimensions ([Ch. 1 §2](docs/math/01-paradigms-and-tower.md#2-the-32-dimensional-iterated-artinschreier-tower), [Ch. 2 §3](docs/math/02-additive-fft-calculus.md#3-subfield-collapsed-additive-ffts-and-zero-multiply-calculus)) yields **triple subfield collapse** (top 8 stages pure $`\mathbb{F}_{2^8}`$, middle 8 stages pure $`\mathbb{F}_{2^{16}}`$, bottom $`\max(0, t - 16)`$ stages $`\mathbb{F}_{2^{32}}`$), **zero-multiply formal derivatives** ($`s'_j \equiv 1`$), and $`O(G \log G)`$ chunk transforms whose internal butterflies run entirely in $`\mathbb{F}_{2^8}`$ for $`G \le 256`$.

---

## 3. Serval v1: Zero-Delay Causal Sliding-Window Streaming

Serval v1 ([Ch. 7](docs/math/07-mode2-causal-streaming.md) & [Ch. 7b](docs/math/07b-mode2-burst-and-state-details.md)) maps packet sequence numbers into the lower half-space $`V_{15} \subset \mathbb{F}_{2^{16}}`$ ($`y(\mathrm{seq}) = \omega_{\mathrm{seq} \bmod 32768}`$) and emits Cauchy sums from keyed upper-half parity cosets of size $`B_p = 16`$:

```math
P_r = \bigoplus_{j = L_r}^{U_r - 1} \frac{D_j}{x_r \oplus y(j)}, \qquad x_r \in \mathbb{F}_{2^{16}} \setminus V_{15}\;\; (\text{or } \mathbb{F}_{2^{32}} \setminus V_{15}).
```

- **Origin-Translated Subspace-Cauchy Chunks ([Theorems 5.1–5.2](docs/math/07-mode2-causal-streaming.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization)):** Each aligned chunk of $`G = 2^g \in [16, 256]`$ source packets precomputes an unshifted $`\mathbb{F}_{2^8}`$-twiddle transform $`\tilde{D}`$ once. Folding all active chunks into a 16-repair micro-coset uses a single-read weighted fold ($`2.65\times`$ less upper-fold row traffic, $`O(W / 16)`$ operations per emitted repair) followed by one 16-point LCH evaluation.
- **Three-Stage Causal Decoder ([Theorem 5.3](docs/math/07-mode2-causal-streaming.md#55-the-three-stage-causal-decoder)):**
  1. **Stage 1 & 2 (Intact & Damaged Chunk Cancellation):** Batch-cancels intact or high-survival aligned chunks across all active parities in a coset via one $`\mathbb{F}_{2^8}`$ transform, falling back to direct SIMD Cauchy when survival is sparse.
  2. **Stage 3a (Degree-1 Peeling):** Resolves single-unknown equations in $`O(S)`$ and cascades immediately.
  3. **Stage 3b (Coset-Compressed Dense Burst Solver):** Compresses closed unmasked Cauchy bursts ($`E`$ erasures) into a $`16\times`$ smaller payload MAC via two-sided coset factorization, scaling cleanly past $`E = 1{,}024`$.
  4. **Stage 3c (Hot/Cold Pivoted Gauss–Jordan Staircase):** Preserves exact structural zeros on staggered or rank-deficient staircases, emits early-decodable prefixes mid-burst, and keeps resident memory strictly bounded via demand-paged hot/cold workspace slabs.

---

## 4. Serval v2: `R4`/`M2-DEC`, Tiny `T32`/`T64`, Multi-Tier `STREAM_UEP` & Lean 4 Proofs

Serval v2 ([Ch. 9](docs/math/09-serval-v2-streaming.md), [Ch. 10](docs/math/10-serval-v2-formal-proofs.md) & [Ch. 11](docs/math/11-serval-v2-uep-streaming.md)) adds three purpose-built streaming engines, with `T32` and experimental `T64` shifted-Cauchy trace-mismatch nonsingularity verified by 8 Lean 4 theorems inside the 27-theorem [proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md) suite:

1. **`R4`/`R6` Linear-Window Streaming & `M2-DEC` Rectangular RREF:** Replaces Cauchy chunking with odd-order multiplicative DFTs ($`L = A d \in \{15, 85, 255\}`$, $`\omega, \rho \in \mathbb{F}_{2^8}`$) plus $`m \in \{4, 6\}`$ PRF-keyed $`\mathbb{F}_{2^{32}}`$ polynomial moments:

```math
c_{r, s} = g^{f_r s \bmod 65535} \oplus \sum_{i=0}^{m-1} a_{r, i}\, y_s^i \qquad (y_s = s \bmod W,\;\; g = \mathtt{0x0104}),
```

   paired with moving-origin Horner moment shifts, 2-bank physical cursors covering $`W \in \{64, 128, 1024, 4096, 8192, 16384\}`$ (1-pass fused `r_delay = 0` `add_source` and hoisted-LUT `__mmask64` non-GFNI `AVX-512` kernels with zero vector spills under GCC 13.3 `-O3`), and **`M2-DEC`**: a rectangular $`U \times V`$ full Gauss–Jordan RREF decoder over $`\mathbb{F}_{2^{32}}`$ with multi-ISA paired cache patching $`\Delta M_i = (y_s \oplus h)^i(D_s \oplus D_{s+W})`$, $`A`$-scaled folding hysteresis, `+0 B` lazy replay horizon with an amortized $`O(1)`$ contiguous-known frontier, existential variable expiration projection, and transactional preflight.

2. **`T32` (67 B) & `T64` Tiny Burst Codecs:** Encode variable-length $`0\dots 64`$ B packets using shifted Cauchy weights $`(T \oplus x_r \oplus y_s)^{-1}`$ over $`\mathbb{F}_{2^{32}}`$ ($`T_{32} = \mathtt{0x80000000}`$, degree $`D = 4`$ over $`\mathbb{F}_{2^8}`$) or tower $`\mathbb{F}_{2^{64}}^{\mathrm{tower}}`$ ($`T_{64} = 2^{63}`$, $`D = 8`$) plus a 1-byte $`\mathbb{F}_{2^8}`$-inv flag marker $`m_r = \bigoplus_{s \in I} f_s (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}`$. Single-erasure windows invert directly via the factored identity $`(T \oplus z) X = z X \oplus T X`$ (zero field inversion) alongside pure-SIMD $`4 \times 4`$ / $`8 \times 4`$ twiddle transposes and zero-roundtrip burst commits. Because both shifts have relative trace $`\mathtt{0x80}`$ outside the additive label subgroup $`\mathtt{0x00}\dots\mathtt{0x7F}`$, Lean 4 (`ShiftedCauchy.lean`, 8 theorems within the 27-theorem `proofs/serval_v2_bounds/` suite) certifies trace-mismatch nonsingularity across all 30 `T32` causal staircase masks ($`e \le 3`$) and all 3 critical degree-8 `T64` 4-hole masks.

3. **`STREAM_UEP` Variable-Length & Multi-Tier Priority Streaming ([Ch. 11](docs/math/11-serval-v2-uep-streaming.md)):** Packs arbitrary variable-length packets ($`0 \dots 16{,}383`$ B with 1-byte priority tier $`\tau_s \in \{0, 1, 2\}`$ via zero-copy `SERVAL_V2_FLAG_UEP_SEPARATE_TIER`, or $`1 \dots 16{,}384`$ B untiered) into unpadded planar watermarks $`q_{\mathrm{wire}}`$ prefixed by a 16-byte `CRC-16/CCITT` header. Supports dyadic-paired shifted Cauchy over $`\mathbb{F}_{2^{32}}`$ and $`\mathbb{F}_{2^{16}}`$, Row-0-XOR normalized Cauchy over $`\mathbb{F}_{2^8}`$, and palindromic self-reciprocal cyclic Reed–Solomon cohort polynomials ($`g_4(x) = x^4 \oplus \mathtt{0x38}x^3 \oplus \mathtt{0xCF}x^2 \oplus \mathtt{0x38}x \oplus 1`$, $`g_6(x) = x^6 \oplus \mathtt{0x25}x^5 \oplus \mathtt{0x6C}x^4 \oplus \mathtt{0x8E}x^3 \oplus \mathtt{0x6C}x^2 \oplus \mathtt{0x25}x \oplus 1`$, **Correspondence with Jeff Reid `<jeffareid@jeffareid.net>`**), paired with a two-stage incremental H-first Schur decoder that eliminates lower-priority `MID`/`LOW` unknowns from `HIGH` equations so base-layer video frames recover early under heavy bursts.

---

## 5. Deep-Dive Reference Map

| Topic | Full Proofs & Derivations (`math_details.md`) | Code / Proof Artifact |
| :--- | :--- | :--- |
| Paradigms & 32-dim / 64-dim Artin–Schreier tower | [Ch. 1 (§1–§2)](docs/math/01-paradigms-and-tower.md) | [code_math.md §1–§2](code_math.md#1-causal-streaming-erasure-coding) |
| Subfield-collapsed LCH-FFT, XOR derivative & basis conversion | [Ch. 2 (§3)](docs/math/02-additive-fft-calculus.md) | [code_math.md §3](code_math.md#3-additive-ffts) |
| Serval v1 subspace-Cauchy chunks, burst solver & hot/cold state | [Ch. 7](docs/math/07-mode2-causal-streaming.md) · [Ch. 7b](docs/math/07b-mode2-burst-and-state-details.md) | [code_math.md §4](code_math.md#4-v1-causal-sliding-window) |
| **v2 `M2-DEC`, `R4`/`R6` & `T32`/`T64` Streaming** | **[Ch. 9 (§9)](docs/math/09-serval-v2-streaming.md)** | [code_math.md §10](code_math.md#10-serval-v2-streaming-engines-and-kernel-map) |
| **Lean 4 Formalization (27 Theorems incl. 8 `ShiftedCauchy` Streaming Proofs)** | **[Ch. 10 (§10)](docs/math/10-serval-v2-formal-proofs.md)** | [proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md) |
| **v2 `STREAM_UEP` Multi-Tier Priority & Self-Reciprocal RS Streaming** | **[Ch. 11 (§11)](docs/math/11-serval-v2-uep-streaming.md)** | [code_math.md §10](code_math.md#10-serval-v2-streaming-engines-and-kernel-map) |
| Zen 5 calibration, algebraic bounds & primary references | [Ch. 8 (§6–§8)](docs/math/08-calibration-references-and-map.md) | [code_math.md §5](code_math.md#5-calibration-data-and-provenance) |
