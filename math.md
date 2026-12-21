# How Serval Works — A 5-Minute Mathematical Tour

Serval is a unified **causal sliding-window streaming erasure-coding** library behind `#include <serval/serval.h>` and `#include <serval/serval.hpp>`. Given a live packet stream $`D_0, D_1, \dots`$ with window width $`1 \le W \le 16{,}384`$, configured maximum payload $`1 \le S_{\max} \le 65{,}536`$ B, and individual packet payloads $`0 \le \ell_s \le S_{\max}`$, `serval_stream_params_t` routes across three self-describing streaming regimes sharing one 32-bit binary finite-field tower:

| Streaming Regime | Selection Rule (`serval_stream_params_t`) | Active Field(s) | Algebraic Law & Recovery Guarantee |
| :--- | :--- | :---: | :--- |
| **3-Tier Variable-Length Priority Media** | `SERVAL_MODE_PRIORITY` / `PRIORITY_8` / `PRIORITY_16` ($`16 \le W \le 256`$, $`1 \le S_{\max} \le 16{,}383`$ B) | $`\mathbb{F}_{2^8}`$ (`0x11D`), $`\mathbb{F}_{2^{16}}`$, or promoted $`\mathbb{F}_{2^{32}}`$ | Unpadded planar slots + self-describing `20 B` `CRC-16/CCITT`-protected headers + nested `SERVAL_HIGH`/`SERVAL_MED`/`SERVAL_LOW` EGS equations (`64 x 192` or `15 x 240` Row-0-XOR $`\mathbb{F}_{2^8}`$ Cauchy), two-stage H-first Schur RREF decoding, and automatic lossless $`\mathbb{F}_{2^8} \to \mathbb{F}_{2^{32}}`$ tail/overflow promotion. |
| **Automatic 67-Byte Tiny Framing (`T32`)** | `SERVAL_MODE_TINY`, or `SERVAL_MODE_AUTO` with $`1 \le S_{\max} \le 64`$ B and $`1 \le W \le 128`$ | $`\mathbb{F}_{2^{32}}`$ body + $`\mathbb{F}_{2^8}`$ flag | Self-describing 67-byte shifted-Cauchy repairs ($`T_{32} = \mathtt{0x80000000}`$) + 1-byte `0x11D` $`\mathbb{F}_{2^8}`$-inverse length-flag marker (`0..64 B` unpadded), continuous label renewal, and Lean-certified $`\mathbb{F}_{2^{32}}`$ body-matrix trace-mismatch nonsingularity across all 30 monotone Hall-feasible causal $`e \le 3`$ staircases. |
| **General Hybrid Rolling + Cauchy Overflow** | `SERVAL_MODE_GENERAL`, or `SERVAL_MODE_AUTO` with $`S_{\max} \gt 64`$ or $`W \gt 128`$ | $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ | Up to $`\min(4, E_r, W)`$ odd-DFT + 4-moment rolling `R4` repairs per endpoint across all **nine** power-of-two rolling profile windows $`W \in \{64 \dots 16384\}`$, persistent-cursor top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy overflow & sticky `SERVAL_TAIL` ($`2^{31}`$ budget), decoded by panel-blocked rectangular $`U \times V`$ RREF + Schechter pure-Cauchy burst inversion (`M2-DEC`, `max_active_erasures` $`\le 16{,}384`$). |

> **Where to go deeper.** Complete derivations and proofs live in **[math_details.md](math_details.md)** ([`docs/math/`](docs/math/01-paradigms-and-tower.md)). Exact C99/C++20 structs, wire headers, 9-slot `KernelTable` + 17-leaf dispatch tables, and workspace formulas live in **[code_math.md](code_math.md)**. Machine-checked proofs of **`31` Lean 4 theorems** live in **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)**.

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

## 2. Hybrid Rolling `R4`, Top-Bit `GF(2^32)` Cauchy Overflow & `M2-DEC`

Scanning an entire $`W`$-packet window from scratch costs $`O(W \cdot S)`$ memory reads per repair. Across all nine power-of-two rolling profile windows $`W \in \{64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384\}`$, Serval's **Rolling `R4`** sender maintains an odd-order multiplicative DFT ($`L = A \cdot d \in \{15, 85, 255\}`$ dividing $`255 = \lvert\mathbb{F}_{2^8}^\times\rvert`$) plus $`m = 4`$ SipHash-2-4-keyed polynomial moments over $`\mathbb{F}_{2^{32}}`$ ([Ch. 2 §2.1](docs/math/09-serval-v2-streaming.md#21-rolling-r4-folded-odd-dft--horner-shifted-moments)):

```math
c_{r, s}^{\mathrm{roll}} = g^{\,f_r s \bmod 65535} \;\oplus\; \sum_{i=0}^{3} a_{r, i}\, y_s^i \;\in\; \mathbb{F}_{2^{32}}, \qquad y_s = s \bmod W,
```

where $`g = \mathtt{0x0104}`$ generates $`\mathbb{F}_{2^{16}}^\times`$ (order $`65{,}535`$). Folding $`L`$ residue bins into $`A`$ classes evaluates the folded-bin DFT sum in $`A`$ pure-$`\mathbb{F}_{2^8}`$ multiplies (`5` at $`W \in \{64, 128\}`$, `17` at $`W \in \{256, 512, 1024, 2048\}`$, `51` at $`W \in \{4096, 8192, 16384\}`$, alongside pending delay/FIFO terms, a batched $`\mathbb{F}_{2^{16}}`$ dot, 4 shifted moments, and bounded background next-bank scan/fold steps), while tracking moving origin $`h = y_s \mathbin{\&} \mathtt{0xFF00}`$ keeps $`y_s \oplus h \in \mathbb{F}_{2^8}`$ and shifts all 4 moments across 256-packet boundaries in four Horner multiplies via Lucas's theorem.

**Why Sticky Top-Bit Cauchy Overflow Matters (`HybridRollingCauchy.lean`):** Within a frozen endpoint $`E_r`$, emitting more than $`\min(4, E_r, W)`$ repairs (or requesting `SERVAL_TAIL`, or configuring any non-power-of-two window width) emits deterministic top-bit-separated $`\mathbb{F}_{2^{32}}`$ Cauchy equations from a persistent ordinal cursor $`k`$ wrapping modulo $`2^{31}`$:

```math
c_{k, s}^{\mathrm{cauchy}} = \big((\mathtt{0x80000000} \mid k) \;\oplus\; (s \mathbin{\&} \mathtt{0x7FFFFFFF})\big)^{-1} \;\in\; \mathbb{F}_{2^{32}}, \qquad 0 \le k \lt 2^{31},
```

tagged in bit 63 of the 8-byte big-endian repair header. As proved in Lean 4 ([Ch. 4 §4.4](docs/math/10-serval-v2-formal-proofs.md#44-pillar-4--hybrid-rolling--sticky-tail-cauchy-overflow-4-theorems)), top-bit separation guarantees nonzero Cauchy denominators and unconditional invertibility of every pure Cauchy square submatrix up to the active window dimension under distinct coordinates ($`k \lt 2^{31}`$), whereas naively mixing rolling and Cauchy rows across $`e = 2`$ erasures $`y_0 \ne y_1`$ hits $`2 \times 2`$ rank collapse whenever the Möbius pole relation $`(a \oplus b)x = a y_0 \oplus b y_1`$ holds (concrete `0x11D`/`0x20`/`0x2000` witness at $`s_0 = 4121, s_1 = 12791, x_{60} = \mathtt{0x8000003c}`$). Callers flushing a stream tail or frozen-window burst should request `SERVAL_TAIL` from the first repair of that burst: explicit `SERVAL_TAIL` latches `tail_mode = true` until the next `add_source`, whereas automatic overflow once `endpoint_rolling_emits` reaches $`\min(4, E_r, W)`$ switches remaining non-explicit emissions at that stationary endpoint $`E_r`$ to Cauchy without latching `tail_mode` across advancing endpoints (with the Cauchy cursor persisting modulo $`2^{31}`$ across endpoints).

On the receiver, **`M2-DEC`** cancels known window packets via an incrementally patched known-source DFT/moment cache (fusing evicted/arriving $`(s, s+W)`$ moment updates because $`s \equiv s + W \pmod W`$, with $`A`$-scaled EWMA folding hysteresis on $`d = 5`$ profiles $`W \in \{256, 512, 1024, 2048, 4096, 8192, 16384\}`$) and inserts residual equations into a rectangular $`U \times V`$ Gauss–Jordan RREF tableau over $`\mathbb{F}_{2^{32}}`$, projecting expired variables out algebraically so older losses never stall younger solvable packets ([Ch. 2 §2.3](docs/math/09-serval-v2-streaming.md#23-m2-dec-rectangular-gf232-sliding-window-rref-decoder)).

---

## 3. Automatic 67-Byte Shifted-Cauchy Tiny Framing (`T32`)

For low-latency VoIP, gaming, and control streams (`SERVAL_MODE_TINY`, or `SERVAL_MODE_AUTO` when $`1 \le S_{\max} \le 64`$ B and $`1 \le W \le 128`$), every variable-length payload $`0 \le \ell_s \le S_{\max}`$ maps bijectively into a 64-byte body $`B_s`$ plus a 1-bit flag $`f_s \in \{0, 1\}`$ ($`\ell_s = 64 \implies f_s = 1`$; $`\ell_s \lt 64 \implies D_s \Vert \mathtt{0x01} \Vert \mathtt{0x00}^{63 - \ell_s}, f_s = 0`$). With physical ring modulus $`P_{\mathrm{phys}} = 64`$ ($`W \le 64`$) or $`128`$ ($`65 \le W \le 128`$), repair $`r`$ ($`x_r = r \bmod 128`$, $`y_s = s \bmod P_{\mathrm{phys}}`$) emits an exact **67-byte** frame (`2 B` header + `64 B` body + `1 B` marker):

```math
B_r = \bigoplus_{s \in I_r} (T_{32} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^{32}}} B_s, \qquad
m_r = \bigoplus_{s \in I_r} f_s\, (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^8}}, \qquad
T_{32} = \mathtt{0x80000000}.
```

1. **Zero-Inversion Factored Single-Hole Solve:** Because $`z = x_r \oplus y_s \in \mathbb{F}_{2^8}`$, the inverse of $`C_{r, s} = (T_{32} \oplus z)^{-1}`$ is simply $`T_{32} \oplus z`$, decomposing $`(T_{32} \oplus z) X = z X \oplus T_{32} X`$ into one broadcast $`\mathbb{F}_{2^8}`$ scale plus a fixed sparse linear map (`3` `VGF2P8AFFINEQB` instructions on `AVX-512+GFNI` or `5` on `AVX2+GFNI` for the inverse scale, `0` field inversions, `160 ns` median per-repair 1-hole ingestion latency at $`W = 64`$).
2. **Trace-Mismatch Nonsingularity:** For separately injective row and source labels in the trace-avoiding subgroup $`\{\mathtt{0x00} \dots \mathtt{0x7F}\}`$, clearing denominators in any monotone Hall-feasible $`e \times e`$ causal staircase mask $`M`$ ($`1 \le e \le 3`$) yields $`P_M(X) \in \mathbb{F}_{2^8}[X]`$ of degree $`\le 4`$. Because $`T_{32}`$ has degree $`D = 4`$ over $`\mathbb{F}_{2^8}`$ and relative cubic trace $`[X^3]\mathrm{minpoly}_{\mathbb{F}_{2^8}}(T_{32}) = \mathtt{0x80} \notin \{\mathtt{0x00} \dots \mathtt{0x7F}\}`$, all 30 causal `T32` staircase masks have nonsingular $`\mathbb{F}_{2^{32}}`$ body matrices ([Ch. 4 §4.3](docs/math/10-serval-v2-formal-proofs.md#43-pillar-3--masked-shifted-cauchy-trace-mismatch-nonsingularity-8-theorems); binary $`\mathbb{F}_2`$ length-flag rank and sentinel consistency are verified jointly at runtime).

---

## 4. Built-In 3-Tier Variable-Length Priority Media & H-First Schur Decoding

In Priority mode (`SERVAL_MODE_PRIORITY` / `PRIORITY_8` / `PRIORITY_16`, $`16 \le W \le 256`$, $`1 \le S_{\max} \le 16{,}383`$), each packet $`s`$ carries a priority tier $`\tau_s \in \{0, 1, 2\}`$ (`SERVAL_HIGH`, `SERVAL_MED`, `SERVAL_LOW`) and unaligned length $`0 \le \ell_s \le S_{\max}`$ ([Ch. 3](docs/math/11-serval-v2-uep-streaming.md)):

1. **Unpadded Planar Watermarks & `20 B` Support Header:** Each slot packs $`B_s = [L_{s,\mathrm{lo}}, L_{s,\mathrm{hi}}, \tau_s, D_s]`$ ($`L_s = 1 + \ell_s`$) across $`u \in \{1, 2, 4\}`$ field planes, and each repair transmits a **`20`-byte `CRC-16/CCITT`-protected support header** plus $`u \cdot q_{\mathrm{wire}}(S_r)`$ payload bytes covering the encoded support's maximum length (`0` trailing MTU padding on short audio/P/B frames).
2. **Nested Expanding-Generator-Submatrix (EGS) Equations & H-First Schur RREF:** During ordinary non-tail operation, successful `SERVAL_NORMAL` emissions cycle across nested tier scopes `HIGH` $`\to`$ `HIGH+MED` $`\to`$ `ALL` with empty-tier fallback (overriding to `ALL` under latched `SERVAL_TAIL` or `GF(2^8)` endpoint row exhaustion, whereas explicit empty `SERVAL_HIGH_ONLY` / `SERVAL_HIGH_MED` requests return `SERVAL_EMPTY`). In `UepDecoder`, unknowns observed in explicit `HIGH`-only equations are classified by `var_is_h = 1`: rows supported purely on `var_is_h == 1` unknowns enter Stage 1 (`piv_stage == 1`) and trigger singleton harvest whenever `piv_nnz == 1`, recovering missing `SERVAL_HIGH` keyframes before unresolved non-`HIGH` unknowns once scope-classified `HIGH`-only constraints (after Stage-2 Schur elimination of non-`HIGH` unknowns) isolate each keyframe, provided delivery-queue capacity is available and the target ring slot is unpinned ([Ch. 3 §3.3](docs/math/11-serval-v2-uep-streaming.md#33-two-stage-incremental-h-first-schur-rref-decoder)).
3. **Row-0-XOR `GF(2^8)` Normalized Cauchy (`64 x 192` & `15 x 240`) & Lossless `GF(2^32)` Tail Promotion:** `SERVAL_MODE_PRIORITY` selects `SERVAL_MODE_PRIORITY_8` for $`16 \le W \le 176`$ and `SERVAL_MODE_PRIORITY_16` for $`177 \le W \le 256`$. In `SERVAL_MODE_PRIORITY_8` (explicit up to $`W \le 224`$, subject to receiver capacity check $`W + 2Q \le 240`$), the coefficient partition depends solely on $`W`$ (`64`-row `0..63` for $`16 \le W \le 128`$; `15`-row `0..14` for $`129 \le W \le 224`$) over $`\mathbb{F}_{2^8}`$ (`0x11D`, row `0` pure XOR; persistent cursor rotating through all rows `0..R_max-1` across endpoints). Requesting `SERVAL_TAIL` or exhausting the endpoint's $`\mathbb{F}_{2^8}`$ row budget promotes seamlessly to $`\mathbb{F}_{2^{32}}`$ Cauchy equations (`promoted_to_gf32`, up to `65,536` promoted repairs/endpoint), while `SERVAL_MODE_PRIORITY_16` runs directly over $`\mathbb{F}_{2^{16}}`$ Cauchy (`32,768` emissions/endpoint).

---

## 5. Machine-Checked Lean 4 Formalization (`31` Proved Theorems)

The self-contained Lean 4 + Mathlib package in **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)** ([Ch. 4](docs/math/10-serval-v2-formal-proofs.md), audited at compile time by `AxiomAudit.lean` with `0` `sorry` in the `Solution` proof closure, `31` statement-only stubs in `Challenge.lean` per Palomar convention, `0` custom axioms, and `0` `native_decide`) proves **`31` theorems** across four pillars:
- **Pillar 1 (`RatelessMdsBound.lean`, `8` theorems):** Linear and information-theoretic nonlinear constant-read rateless MDS ceilings $`R \binom{K - 1}{d} \le (K + t - 1)\binom{M}{d}`$ for fixed non-adaptive cell supports ($`1 \le K, K - 1 \le M, d \le K - 1`$, motivating Serval's dense $`\mathbb{F}_{2^{32}}`$ Cauchy overflow design), exact ceilings on four historical `PC6`/`PC5` tuples, and a non-identity $`\mathbb{F}_2`$ shear tight witness.
- **Pillar 2 (`MatrixPencil.lean`, `11` theorems):** Degree-$`D`$ matrix-pencil determinant equivalence $`\det(A + \theta B) = 0 \iff \det(A + X B) = 0`$ ($`m \lt D`$), rectangular rank lifting ($`f \lt D`$), Krylov companion cores $`\det(\theta I_f + T) \ne 0`$ ($`f \lt D`$), and historical `PC6`/`PC5` 3-bucket constructions.
- **Pillar 3 (`ShiftedCauchy.lean`, `8` theorems):** Masked shifted-Cauchy denominator clearing and trace-mismatch $`\mathbb{F}_{2^{32}}`$ body-matrix nonsingularity (under separately injective selected row and source labels in the trace-avoiding subgroup) across all `30` monotone Hall-feasible causal staircase masks of shipped `T32` ($`1 \le e \le 3, D = 4`$) and all `3` critical degree-8 four-hole masks of the historical `T64` ($`e = 4, D = 8`$) model, backed by normal-basis $`\mathbb{F}_{2^8}`$ witnesses.
- **Pillar 4 (`HybridRollingCauchy.lean`, `4` theorems):** Unified Serval's mixed rolling+Cauchy 2-erasure Möbius pole theorem & concrete `0x11D`/`0x20`/`0x2000` $`\mathbb{F}_{2^{32}}`$ counterexample (`rfl`), the degree-$`(e - 1)`$ nullvector bad-label bound (over Cauchy labels satisfying $`\forall j, x + y_j \ne 0`$), sticky-tail transition invariants (preserving Cauchy emission on the next non-explicit step after a nonempty explicit-tail burst) & conditional window uniqueness under injective $`H`$-coordinates, and a non-vacuous $`\lvert L \rvert = 2^{32}, W = 16{,}384`$ witness.
