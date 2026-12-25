# How Serval Works — A 5-Minute Mathematical Tour

Serval is a unified **causal sliding-window streaming erasure-coding** library behind `#include <serval/serval.h>` and `#include <serval/serval.hpp>`. Given a live packet stream $`D_0, D_1, \dots`$ with window width $`1 \le W \le 16{,}384`$, configured maximum payload $`1 \le S_{\max} \le 65{,}536`$ B, and individual packet payloads $`0 \le \ell_s \le S_{\max}`$, `serval_stream_params_t` routes across three self-describing streaming regimes sharing one 32-bit binary finite-field tower:

| Streaming Regime | Selection Rule (`serval_stream_params_t`) | Active Field(s) | Algebraic Law & Recovery Guarantee |
| :--- | :--- | :---: | :--- |
| **3-Tier Variable-Length Priority Media** | `SERVAL_MODE_PRIORITY` / `PRIORITY_8` / `PRIORITY_16` ($`16 \le W \le 256`$, $`1 \le S_{\max} \le 16{,}383`$ B) | $`\mathbb{F}_{2^8}`$ (`0x11D`), $`\mathbb{F}_{2^{16}}`$, or promoted $`\mathbb{F}_{2^{32}}`$ | Unpadded planar slots + self-describing `20 B` `CRC-16/CCITT`-protected headers + nested `SERVAL_HIGH`/`SERVAL_MED`/`SERVAL_LOW` EGS equations (`PriorityWidth128` subgroup-coset + `64`-row projective Cauchy or `15 x 240` Row-0-XOR $`\mathbb{F}_{2^8}`$ Cauchy), two-stage H-first Schur RREF decoding, and lossless `0xAC` $`\mathbb{F}_{2^{16}}`$-subfield / `0xA0` $`\mathbb{F}_{2^{32}}`$ Cauchy promotion. |
| **Automatic 67-Byte Tiny Framing (`T32`)** | `SERVAL_MODE_TINY`, or `SERVAL_MODE_AUTO` with $`1 \le S_{\max} \le 64`$ B and $`1 \le W \le 128`$ | $`\mathbb{F}_{2^{32}}`$ body + $`\mathbb{F}_{2^8}`$ flag | Self-describing 67-byte shifted-Cauchy repairs ($`T_{32} = \mathtt{0x80000000}`$) + 1-byte `0x11D` $`\mathbb{F}_{2^8}`$-inverse length-flag marker (`0..64 B` unpadded), continuous label renewal, and Lean-certified $`\mathbb{F}_{2^{32}}`$ body-matrix trace-mismatch nonsingularity across all 30 monotone Hall-feasible causal $`e \le 3`$ staircases. |
| **General Tiered CRT + Odd Moments + Cauchy Overflow** | `SERVAL_MODE_GENERAL`, or `SERVAL_MODE_AUTO` with $`S_{\max} \gt 64`$ or $`W \gt 128`$ | $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ | Up to $`\min(4, E_r, W)`$ strided 3-bank pure-XOR CRT + 4 odd-moment (`{y^1, y^3, y^5, y^7}`) rolling repairs per endpoint across all windows $`64 \le W \le 16{,}384`$, persistent-cursor top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy overflow & sticky `SERVAL_TAIL` ($`2^{31}`$ budget; direct Cauchy for $`W \lt 64`$), decoded by ring-backed panel-blocked $`U \times V`$ RREF + Schechter pure-Cauchy burst inversion (`M2-DEC`, `max_active_erasures` $`\le 16{,}384`$). |

> **Where to go deeper.** Complete derivations and proofs live in **[math_details.md](math_details.md)** ([`docs/math/`](docs/math/01-paradigms-and-tower.md)). Exact C99/C++20 structs, wire headers, 9-slot `KernelTable` + 17-leaf dispatch tables, and workspace formulas live in **[code_math.md](code_math.md)**. Machine-checked proofs of **`29` Lean 4 theorems** live in **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)**.

---

## 1. The 32-Bit Iterated Artin–Schreier Tower & Planar SIMD Arithmetic

All arithmetic operates in characteristic $`2`$ ($`a + b = a - b = a \oplus b`$) over a three-rung quadratic Artin–Schreier tower stacked above the primitive Reed–Solomon byte field $`\mathbb{F}_{2^8}`$ (`0x11D`):

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(x^8 + x^4 + x^3 + x^2 + 1), \quad
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20}), \quad
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \mathtt{0x2000}).
```

Because $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\mathtt{0x20}) = 1`$ and $`\mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_2}(\mathtt{0x2000}) = 1`$, both quadratic polynomials are irreducible ([Ch. 1 §2](docs/math/01-paradigms-and-tower.md#2-the-32-bit-iterated-artinschreier-tower)):

1. **Nested Planar Packet Layout:** A coded packet of $`S = 4P`$ bytes is stored in four contiguous $`P`$-byte planes $`[p_0, p_2, p_1, p_3]`$, where $`A = (b_0 + b_1 u) + (b_2 + b_3 u)v`$ places $`b_0 \in p_0`$, $`b_2 \in p_2`$, $`b_1 \in p_1`$, and $`b_3 \in p_3`$. Consequently, a bytewise $`\mathbb{F}_{2^8}`$ scale touches $`4P`$ contiguous bytes in 1 call, an $`\mathbb{F}_{2^{16}}`$ scale treats $`(p_0 \Vert p_2)`$ and $`(p_1 \Vert p_3)`$ as one $`2P`$-byte pair (`3` Karatsuba byte products instead of `4`), and an $`\mathbb{F}_{2^{32}}`$ scale executes two-level Karatsuba across all four planes (`9` byte products instead of `16`).
2. **Hardware GFNI Column-Basis Descriptors & NEON Carry-Less + Split-Nibble Reduction:** In `gf8_affine_matrix(c)`, Serval generates each column $`k \in \{0 \dots 7\}`$ directly as $`\mathrm{gf8\_mul}(c, 2^k)`$ and packs output row $`i`$ into descriptor byte $`7 - i`$ so x86 `VGF2P8AFFINEQB(x, M, 0)` keeps input bits in standard polynomial-basis order and evaluates exact `0x11D` byte multiplication in **one instruction per vector** (`0` runtime bit-reversals). On `ARMv8.0-A` NEON, `PMULL.P8` (`vmull_p8`) carry-less accumulation reduces high product bytes via split-nibble lookup tables (`vtbl`) and XOR (upgrading 3-way XORs to `EOR3` / `veor3q_u8` on `ARMv8.2-A+SHA3`), while non-GFNI x86 backends (`AVX-512`, `AVX2`, `AVX-128`, `SSSE3`) use split-nibble `PSHUFB` lookup tables.

---

## 2. Tiered Pure-XOR CRT + Odd Moments, Top-Bit `GF(2^32)` Cauchy Overflow & `M2-DEC`

Scanning an entire $`W`$-packet window from scratch costs $`O(W \cdot S)`$ memory reads per repair. Across every sliding window $`64 \le W \le 16{,}384`$, Serval maintains three pairwise-coprime pure-XOR Chinese Remainder Theorem (CRT) residue banks $`(m_0, m_1, m_2) = (2k - 1, 2k, 2k + 1)`$ — **Tier 0a** $`(7, 8, 9)`$ ($`W \le 128`$, `step = 5`) and **Tier 0b** $`(15, 16, 17)`$ ($`129 \le W \le 255`$, `step = 7`, `taps = 2`, `6` CRT reads), **Tier 1** $`(63, 64, 65)`$ (`taps = 6`, `18` sorted CRT reads) for $`256 \le W \le 2{,}048`$, and **Tier 2** $`(127, 128, 129)`$ (`taps = 8`, `24` sorted CRT reads) for $`2{,}049 \le W \le 16{,}384`$ — paired with four global odd-power moments ([Ch. 2 §2.1](docs/math/09-serval-v2-streaming.md#21-tiered-coprime-pure-xor-crt--4-odd-gf216-moments)):

```math
c_{r, s}^{\mathrm{roll}} = w_{r, 0}(s \bmod m_0) \;\oplus\; w_{r, 1}(s \bmod m_1) \;\oplus\; w_{r, 2}(s \bmod m_2) \;\oplus\; \sum_{j=0}^{3} a_{r, j}\, y_s^{2j + 1} \;\in\; \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}},
```

where $`y_s = (s \bmod 255) + 1 \in \mathbb{F}_{2^8}^\times`$ on Tier 0 and $`y_s = (s \bmod 65{,}535) + 1 \in \mathbb{F}_{2^{16}}^\times`$ on Tiers 1–2, strided tap weights $`w_{r, b} \in \mathbb{F}_{2^8}^\times`$ carry rotating guard bit $`2^{r \bmod 8}`$, and SipHash-2-4 odd-moment weights satisfy $`a_{r, j} \in \mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$ (with Galois non-cube $`u`$-plane weights on Tier 0 guaranteeing `0` single-erasure zeros across all `255` $`\mathbb{F}_{2^8}^\times`$ coordinates). Because $`y_s`$ is global and CRT buckets store pure unweighted XORs, `SlideExact` updates (`stream_v3_add_src_slide`) require `0` Horner origin shifts and `0` 2-bank background warmups, while odd powers $`\{y_s^1, y_s^3, y_s^5, y_s^7\}`$ avoid characteristic-2 Frobenius even-power collapse ($`\bigoplus y_i = 0 \implies \bigoplus y_i^{2^r} = 0`$) and cure the 4-packet bare-CRT stopping set $`T_4(2k)`$ ([Ch. 4 §4.5](docs/math/10-serval-v2-formal-proofs.md#45-pillar-5--tiered-pure-xor-crt-bucket-odd-moment--gf232-cauchy-bounds-6-theorems)).

**Why Sticky Top-Bit Cauchy Overflow Matters:** Within a frozen endpoint $`E_r`$, emitting more than $`\min(4, E_r, W)`$ repairs (or requesting `SERVAL_TAIL`, or configuring $`W \lt 64`$) emits deterministic top-bit-separated $`\mathbb{F}_{2^{32}}`$ Cauchy equations from a persistent ordinal cursor $`k`$ wrapping modulo $`2^{31}`$:

```math
c_{k, s}^{\mathrm{cauchy}} = \big((\mathtt{0x80000000} \mid k) \;\oplus\; (s \mathbin{\&} \mathtt{0x7FFFFFFF})\big)^{-1} \;\in\; \mathbb{F}_{2^{32}}, \qquad 0 \le k \lt 2^{31},
```

tagged in bit 63 of the 8-byte big-endian repair header. Because any rolling state spans finite rank ($`\le m_0 + m_1 + m_2 + 2`$), callers flushing a stream tail or frozen-window burst should request `SERVAL_TAIL` from the first repair of that burst: explicit `SERVAL_TAIL` latches `tail_mode = true` until the next `add_source` and guarantees full MDS Cauchy rank across the active window ($`k \lt 2^{31}`$).

On the receiver, **`M2-DEC`** cancels known window packets via an incrementally patched CRT/odd-moment cache (`stream_v3_eval_cache`, `stream_v3_patch_cache_batch`), stores active pivot RHS payloads directly inside vacant erased ring slots (`0` dedicated $`U \times S`$ pivot arena), solves isolated 1-hole repairs in $`O(1 + S)`$, batches multi-row Gauss–Jordan RREF over $`\mathbb{F}_{2^{32}}`$ in `B = 8` panels (plus Schechter closed-form inversion on pure-Cauchy bursts), and projects expired unknowns out algebraically ([Ch. 2 §2.3](docs/math/09-serval-v2-streaming.md#23-m2-dec-rectangular-gf232-sliding-window-rref-decoder)).

---

## 3. Automatic 67-Byte Shifted-Cauchy Tiny Framing (`T32`)

For low-latency VoIP, gaming, and control streams (`SERVAL_MODE_TINY`, or `SERVAL_MODE_AUTO` when $`1 \le S_{\max} \le 64`$ B and $`1 \le W \le 128`$), every variable-length payload $`0 \le \ell_s \le S_{\max}`$ maps bijectively into a 64-byte body $`B_s`$ plus a 1-bit flag $`f_s \in \{0, 1\}`$ ($`\ell_s = 64 \implies f_s = 1`$; $`\ell_s \lt 64 \implies D_s \Vert \mathtt{0x01} \Vert \mathtt{0x00}^{63 - \ell_s}, f_s = 0`$). With physical ring modulus $`P_{\mathrm{phys}} = 64`$ ($`W \le 64`$) or $`128`$ ($`65 \le W \le 128`$), repair $`r`$ ($`x_r = r \bmod 128`$, $`y_s = s \bmod P_{\mathrm{phys}}`$) emits an exact **67-byte** frame (`2 B` header + `64 B` body + `1 B` marker):

```math
B_r = \bigoplus_{s \in I_r} (T_{32} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^{32}}} B_s, \qquad
m_r = \bigoplus_{s \in I_r} f_s\, (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^8}}, \qquad
T_{32} = \mathtt{0x80000000}.
```

1. **Zero-Inversion Factored Single-Hole Solve:** Because $`z = x_r \oplus y_s \in \mathbb{F}_{2^8}`$, the inverse of $`C_{r, s} = (T_{32} \oplus z)^{-1}`$ is simply $`T_{32} \oplus z`$, decomposing $`(T_{32} \oplus z) X = z X \oplus T_{32} X`$ into one broadcast $`\mathbb{F}_{2^8}`$ scale plus a fixed sparse linear map (`3` `VGF2P8AFFINEQB` instructions on `AVX-512+GFNI` or `5` on `AVX2+GFNI` for the inverse scale, `0` field inversions, `160 ns` median per-repair 1-hole ingestion latency at $`W = 64`$).
2. **Trace-Mismatch Nonsingularity:** For separately injective row and source labels in the trace-avoiding subgroup $`\{\mathtt{0x00} \dots \mathtt{0x7F}\}`$, clearing denominators in any monotone Hall-feasible $`e \times e`$ causal staircase mask $`M`$ ($`1 \le e \le 3`$) yields $`P_M(X) \in \mathbb{F}_{2^8}[X]`$ of degree $`\le 4`$. Because $`T_{32}`$ has degree $`D = 4`$ over $`\mathbb{F}_{2^8}`$ and relative cubic trace $`[X^3]\mathrm{minpoly}_{\mathbb{F}_{2^8}}(T_{32}) = \mathtt{0x80} \notin \{\mathtt{0x00} \dots \mathtt{0x7F}\}`$, all 30 causal `T32` staircase masks have nonsingular $`\mathbb{F}_{2^{32}}`$ body matrices ([Ch. 4 §4.2](docs/math/10-serval-v2-formal-proofs.md#42-pillar-2--masked-shifted-cauchy-trace-mismatch-nonsingularity-8-theorems); binary $`\mathbb{F}_2`$ length-flag rank and sentinel consistency are verified jointly at runtime).

---

## 4. Built-In 3-Tier Variable-Length Priority Media & H-First Schur Decoding

In Priority mode (`SERVAL_MODE_PRIORITY` / `PRIORITY_8` / `PRIORITY_16`, $`16 \le W \le 256`$, $`1 \le S_{\max} \le 16{,}383`$), each packet $`s`$ carries a priority tier $`\tau_s \in \{0, 1, 2\}`$ (`SERVAL_HIGH`, `SERVAL_MED`, `SERVAL_LOW`) and unaligned length $`0 \le \ell_s \le S_{\max}`$ ([Ch. 3](docs/math/11-serval-v2-uep-streaming.md)):

1. **Unpadded Planar Watermarks & `20 B` Support Header:** Each slot packs $`B_s = [L_{s,\mathrm{lo}}, L_{s,\mathrm{hi}}, \tau_s, D_s]`$ ($`L_s = 1 + \ell_s`$) across $`u \in \{1, 2, 4\}`$ field planes, and each repair transmits a **`20`-byte `CRC-16/CCITT`-protected support header** plus $`u \cdot q_{\mathrm{wire}}(S_r)`$ payload bytes covering the encoded support's maximum length (`0` trailing MTU padding on short audio/P/B frames).
2. **Nested Expanding-Generator-Submatrix (EGS) Equations & H-First Schur RREF:** During ordinary non-tail operation, successful `SERVAL_NORMAL` emissions cycle across nested tier scopes `HIGH` $`\to`$ `HIGH+MED` $`\to`$ `ALL` with empty-tier fallback (overriding to `ALL` under latched `SERVAL_TAIL` or `GF(2^8)` endpoint row exhaustion, whereas explicit empty `SERVAL_HIGH_ONLY` / `SERVAL_HIGH_MED` requests return `SERVAL_EMPTY`). In `UepDecoder`, unknowns observed in explicit `HIGH`-only equations are classified by `var_is_h = 1`: rows supported purely on `var_is_h == 1` unknowns enter Stage 1 (`piv_stage == 1`) and trigger singleton harvest whenever `piv_nnz == 1`, recovering missing `SERVAL_HIGH` keyframes before unresolved non-`HIGH` unknowns once scope-classified `HIGH`-only constraints (after Stage-2 Schur elimination of non-`HIGH` unknowns) isolate each keyframe ([Ch. 3 §3.3](docs/math/11-serval-v2-uep-streaming.md#33-two-stage-incremental-h-first-schur-rref-decoder)).
3. **Lean-Proven `PriorityWidth128` (`W <= 128`), `15 x 240` Cauchy (`129 <= W <= 224`) & Lossless Subfield/`GF(2^32)` Promotion:** `SERVAL_MODE_PRIORITY` selects `SERVAL_MODE_PRIORITY_8` for $`16 \le W \le 176`$ (`15 x 240` Row-0-XOR Cauchy for $`129 \le W \le 224`$, $`W + 2Q \le 240`$) and `SERVAL_MODE_PRIORITY_16` ($`\mathbb{F}_{2^{16}}`$ Cauchy, `32,768` emissions/endpoint) for $`177 \le W \le 256`$. At $`16 \le W \le 128`$, `PriorityWidth128Table` maps $`y_s = s \bmod 128 \in H = \{0,\dots,127\} \subset \mathbb{F}_{2^8}`$ (`0x11D`) across `64` projective Cauchy rows (`0..63`, row `0` pure XOR) plus subgroup-coset priority banks `B0 = {0: 1, 1: z_0, 64: z_0^2}` ($`z_{0,y} = (192 \oplus y)^{-1}`$) and shifted banks `B1..B3` (`65..73` at poles `255, 128, 129`), eliminating `100%` of $`3 \times 3`$ Hall-admissible minor singularities across all $`2^{128}`$ priority masks in `GF(2^8)` while encoding the 4th 2-scope `ALL` row in the 2-plane subfield $`\mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ (`0xAC`, $`z_{0,y}^2 + z_{0,y}^3 u`$). Requesting `SERVAL_TAIL`, exhausting the $`\mathbb{F}_{2^8}`$ row budget, or emitting further mixed-scope repairs promotes seamlessly to 4-plane $`\mathbb{F}_{2^{32}}`$ Cauchy (`65,536` promoted repairs/endpoint).

---

## 5. Machine-Checked Lean 4 Formalization (`29` Proved Theorems)

The self-contained Lean 4 + Mathlib package in **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)** ([Ch. 4](docs/math/10-serval-v2-formal-proofs.md), audited at compile time by `AxiomAudit.lean` with `0` `sorry` in `Solution`, `29` statement-only stubs in `914`-line `Challenge.lean`, `0` custom axioms, and `0` `native_decide`) proves **`29` theorems** across five streaming pillars:
- **Pillar 1 (`RatelessMdsBound.lean`, `8` theorems):** Linear and nonlinear constant-read rateless MDS ceilings $`R \binom{K - 1}{d} \le (K + t - 1)\binom{M}{d}`$ for fixed non-adaptive cell supports ($`1 \le K, K - 1 \le M, d \le K - 1`$), exact anchor ceilings, and a non-identity $`\mathbb{F}_2`$ shear tight witness.
- **Pillar 2 (`ShiftedCauchy.lean`, `8` theorems):** Masked shifted-Cauchy denominator clearing and trace-mismatch $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity across all `30` monotone Hall-feasible causal staircase masks of shipped `T32` ($`1 \le e \le 3, D = 4`$) and all `3` critical degree-8 four-hole masks of historical `T64` ($`e = 4, D = 8`$).
- **Pillar 3 (`R4RollingBounds.lean`, `4` theorems):** Historical `v2` `r4_coeff` single-bank stride-$`L`$ rank ceiling $`\le m + 1`$, admissible causal $`(m + 2)`$-erasure singularity, global $`W = 2{,}048`$ rank ceiling $`\le 2040 + m \lt 2048`$, and sticky-tail `topBitCauchyMatrix` full-rank restoration + $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ witness.
- **Pillar 4 (`PriorityWidth128.lean`, `3` theorems):** Constructive width-`128` 3-row byte priority code Hall-admissible minor nonsingularity over $`\mathbb{F}_{2^8}`$ (`PriorityWidth128Table`), unconditional projective-line involution bound $`n \le 2^{m - 1}`$ over any size-$`2^m`$ field ($`m \ge 2`$), and promoted $`\mathbb{F}_{2^{32}}`$ scoped tail `+1` rank increment.
- **Pillar 5 (`CrtBucketBounds.lean`, `6` theorems):** Universal $`(2k - 1, 2k, 2k + 1)`$ coprimality & CRT bijection, 3-bank $`M - 2`$ rank ceiling & lossless parity fold, 4-packet bare-CRT stopping-set singularity on $`T_4(2k)`$, rotating odd-functional 3-bank nonzero guard, characteristic-2 Frobenius even-power trap vs. cubic odd-moment cure, and `crtOddMom4Coeff` rank-`4` restoration + $`\mathbb{F}_{2^{16}} \hookrightarrow \mathbb{F}_{2^{32}}`$ Cauchy witness.
