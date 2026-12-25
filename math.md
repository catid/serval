# How Serval 3.0.0 Works — A Progressive Mathematical Tour

Serval is a unified **causal sliding-window streaming erasure-coding** library (`<serval/serval.h>`, `<serval/serval.hpp>`). A sender transmits live datagrams $`D_0, D_1, \dots`$ immediately (`0` block delay) and emits inline self-describing repairs over the trailing window $`I_r = [\max(0, E_r - w_r), E_r)`$ ($`E_r = \mathrm{newest\_seq} + 1`$, $`1 \le w_r \le W \le 16{,}384`$, payload lengths $`0 \le \ell_s \le S_{\max} \le 65{,}536`$ B).

- **Visual diagrams, worked hex traces & pseudocode:** **[code_details.md](code_details.md)** (verified by `python3 -B scripts/verify_doc_examples.py`).
- **Full chapter derivations, ABI byte maps & formal proofs:** **[math_details.md](math_details.md)** ([`docs/math/`](docs/math/01-paradigms-and-tower.md)), **[code_math.md](code_math.md)**, and **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)** (**`29` machine-checked Lean 4 theorems**).

---

## 1. Rolling XOR, Moments, Folded CRT Bins & `SlideExact`

In characteristic $`2`$, addition and subtraction are bitwise XOR ($`a + b = a - b = a \oplus b`$). Rescanning $`W`$ buffered packets per repair costs $`O(W \cdot S)`$ reads; a single rolling XOR $`S_0 = \bigoplus_{s \in I_r} D_s`$ updates in $`O(S)`$ ($`S_0 \leftarrow S_0 \oplus D_{s - W} \oplus D_s`$) and recovers `1` loss, but repeats the same equation on `2+` losses.

**Polynomial moments & moving-origin vs. global coordinates.** Weighting packets by distinct coordinates $`M_m = \bigoplus_{s \in I_r} x_s^m D_s`$ ($`0 \le m \lt 4`$) separates up to `4` losses. Under a moving window origin ($`x' = x \oplus \Delta`$), characteristic-2 binomial expansion $`(x \oplus \Delta)^3 = x^3 \oplus \Delta x^2 \oplus \Delta^2 x \oplus \Delta^3`$ translates $`(M_0 \dots M_3)`$ in `0` multiplies for $`\Delta = 1`$ and `4` multiplies for general $`\Delta`$. **Shipped `Serval 3.0.0` eliminates origin shifts completely** by anchoring $`y_s`$ to global sequence $`s`$ — $`y_s = (s \bmod 255) + 1 \in \mathbb{F}_{2^8}^\times`$ on **Tier 0** ($`64 \le W \le 255`$, injective up to $`\lvert\mathbb{F}_{2^8}^\times\rvert = 255`$) and $`y_s = (s \bmod 65{,}535) + 1 \in \mathbb{F}_{2^{16}}^\times`$ on **Tiers 1–2** ($`256 \le W \le 16{,}384`$) — and maintaining four **odd-power** moments $`O_j = \bigoplus_{s \in I_r} y_s^{2j+1} D_s`$ ($`j \in \{0,1,2,3\}`$).

**3-bank centered coprime pure-XOR CRT (`V3CrtTier`).** Folding $`I_r`$ into $`m`$ pure-XOR residue bins $`B_u = \bigoplus_{s \equiv u \pmod m} D_s`$ costs `0` multiplies on ingest, and pairing three pairwise-coprime banks $`(m_0, m_1, m_2) = (2k - 1, 2k, 2k + 1)`$ yields CRT period $`M(k) = m_0 m_1 m_2`$ (**Tier 0a** $`(7,8,9)`$, $`W \le 128`$, `24` slots, `6` CRT reads; **Tier 0b** $`(15,16,17)`$, $`W \le 255`$, `48` slots, `6` reads; **Tier 1** $`(63,64,65)`$, $`W \le 2{,}048`$, `192` slots, `18` sorted reads; **Tier 2** $`(127,128,129)`$, $`W \le 16{,}384`$, `384` slots, `24` sorted reads; narrow $`1 \le W \le 63`$ skips rolling and emits pure Cauchy directly):

```math
c_{r, s}^{\mathrm{roll}} = w_{r, 0}(s \bmod m_0) \;\oplus\; w_{r, 1}(s \bmod m_1) \;\oplus\; w_{r, 2}(s \bmod m_2) \;\oplus\; \sum_{j=0}^{3} a_{r, j}\, y_s^{2j + 1} \;\in\; \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}.
```

Once $`s \ge W`$, `SlideExact` updates the ring, XORs $`D_{s - W}`$ and $`D_s`$ out of/into each bank (coalescing $`D_{s - W} \oplus D_s`$ when $`W \bmod m_b = 0`$), and updates $`O_0 \dots O_3`$ in one sweep (`0` background warmups). Active CRT tap bytes OR rotating guard bit $`2^{r \bmod 8}`$, and Tier-0 moment weights use a Galois non-cube $`\delta \notin (\mathbb{F}_{2^8}^\times)^3`$ so the $`u`$-plane $`\beta y_s((y_s^2 \oplus \gamma)^3 \oplus \delta)`$ has **`0 / 255` single-loss roots**.

---

## 2. Rolling Rank Ceilings ($`C = A B`$), Cauchy Overflow & `M2-DEC`

**Why $`C = A B`$ bounds pure rolling rank.** Every rolling repair reads from the $`M_{\mathrm{sum}}`$-slot summary state ($`M_{\mathrm{sum}} = m_0 + m_1 + m_2 + 4`$), so any $`R \times e`$ rolling submatrix factors as $`C = A B`$ with $`\mathrm{rank}(C) \le \mathrm{rank}(B)`$ ([Ch. 4 §4.5](docs/math/10-serval-v2-formal-proofs.md#45-pillar-5--tiered-pure-xor-crt-bucket-odd-moment--gf232-cauchy-bounds-6-theorems)). Two cross-bank parity relations cap bare 3-bank CRT at rank $`m_0 + m_1 + m_2 - 2`$, and the 4-packet tuple $`T_4(2k) = (0, k(2k-1), k(2k+1), 4k^2)`$ annihilates every bare-CRT row. Over characteristic `2`, Frobenius linearity $`(\bigoplus y_i)^{2^r} = \bigoplus y_i^{2^r}`$ makes even powers $`y^2, y^4`$ vanish whenever $`\bigoplus y_i = 0`$, whereas $`y_0^3 \oplus y_1^3 \oplus y_2^3 \oplus y_3^3 = (y_0 \oplus y_1)(y_0 \oplus y_2)(y_1 \oplus y_2) \ne 0`$ restores full `4 x 4` rank on $`T_4(2k)`$. Any $`e \ge 6`$ erasures congruent mod $`M(k)`$ share one CRT bucket per bank (`1` constant + `4` moments $`\implies \mathrm{rank}(B) \le 5 \lt 6`$), frozen-window rolling rank is $`\le 6k + 2 \in \{26, 50, 194, 386\}`$, and rolling parity lives in $`\mathbb{F}_{2^{16}}`$ (never $`2^{-32}`$).

**Top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy overflow & sticky `SERVAL_TAIL`.** After $`\min(4, E_r, W)`$ rolling repairs at one endpoint (non-sticky auto-overflow), on $`W \lt 64`$, or on explicit `SERVAL_TAIL` (latching `tail_mode = true` stickily until `add_source`), Serval emits top-bit Cauchy equations (`bit 63 = 1`) from persistent 31-bit cursor $`k`$:

```math
c_{k, s}^{\mathrm{cauchy}} = \big((\mathtt{0x80000000} \mid k) \;\oplus\; (s \mathbin{\&} \mathtt{0x7FFFFFFF})\big)^{-1} \;\in\; \mathbb{F}_{2^{32}}, \qquad 0 \le k \lt 2^{31}.
```

Disjoint MSBs keep $`x_k \ne y_s`$, making every frozen-window pure-Cauchy $`e \times e`$ submatrix **deterministic MDS**. Mixing `1` rolling $`\mathbb{F}_{2^{16}}`$ row $`(a,b)`$ with `1` Cauchy row has `0` collisions inside any single $`2^{16}`$-aligned epoch, but can hit the Möbius pole $`(a \oplus b)x_k = a y_1 \oplus b y_0`$ when $`[s_0, s_1]`$ straddles $`65{,}536 m`$ (witness: $`W=64, s_0=196{,}586, s_1=196{,}617, r=0, k=47{,}853`$), so stationary bursts wanting strict MDS from repair `1` should pass `SERVAL_TAIL` immediately.

**Incremental `M2-DEC` & expired-variable projection.** `M2-DEC` cancels known packets via a 4-mode adaptive CRT/moment cache (`1`-hole $`O(1+S)`$ fastpath), pins active pivot RHS payloads inside vacant erased ring slots (`0` extra $`U \times S`$ arena), batches $`U \times V`$ Gauss–Jordan RREF in `B = 8` panels (plus Schechter's $`O(e^2)`$ Cauchy inverse on pure-Cauchy bursts $`e \ge 32`$), and **projects expired unknowns out algebraically** (`project_expired_below`: eliminating expiring $`A`$ between $`A \oplus B = R_1`$ and $`A \oplus C = R_2`$ retains $`B \oplus C = R_1 \oplus R_2`$ in-window).

---

## 3. Tiny Mode (`T32`, `67 B`) — Causal Staircases & Trace Mismatch

Under `SERVAL_MODE_TINY` (or `AUTO` when $`1 \le S_{\max} \le 64`$, $`1 \le W \le 128`$), payload $`D_s`$ ($`0 \le \ell_s \le 64`$) maps bijectively to `64 B` body $`B_s`$ and flag $`f_s \in \{0,1\}`$ ($`\ell_s = 64 \implies B_s = D_s, f_s = 1`$; $`\ell_s \lt 64 \implies D_s \Vert \mathtt{0x01} \Vert \mathtt{0x00}^{63-\ell_s}, f_s = 0`$). With $`P_{\mathrm{phys}} \in \{64, 128\}`$, $`x_r = r \bmod 128,\, y_s = s \bmod P_{\mathrm{phys}} \in W_{128} = \{0 \dots 127\}`$, and $`T_{32} = \mathtt{0x80000000}`$, each `67 B` frame (`2 B` header + `64 B` body + `1 B` marker) evaluates:

```math
B_r = \bigoplus_{s \in I_r} (T_{32} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^{32}}} B_s, \qquad
m_r = \bigoplus_{s \in I_r} f_s\, (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^8}}.
```

Inline causal repairs induce staircase masks $`M \odot C(T_{32})`$ where ordinary $`\mathbb{F}_{2^8}`$ Cauchy can vanish ($`\det = 0`$ on tridiagonal `L=[0,0,1], R=[1,2,2]` at $`x=(111,1,2), y=(0,1,2)`$). Clearing denominators yields $`P_M(X) \in \mathbb{F}_{2^8}[X]`$ of degree $`\le 4`$, while $`m_T(X) = X^4 + \mathtt{0x80}X^3 + \mathtt{0x8F}X^2 + \mathtt{0xC0}X + \mathtt{0x28}`$ is irreducible over `0x11D` $`\mathbb{F}_{2^8}`$: `29 / 30` Hall-feasible $`1 \le e \le 3`$ staircases have $`\deg P_M \lt 4`$, and the unique degree-4 tridiagonal mask has cubic trace $`x_0 \oplus x_2 \oplus y_0 \oplus y_2 \in W_{128} \not\ni \mathtt{0x80}`$, guaranteeing $`P_M(T_{32}) \ne 0`$. Single holes solve with `0` inversions via $`(T_{32} \oplus z) R'`$; under `VARLEN` with $`S_{\max} = 64`$, byte `[66]` supplies `8` $`\mathbb{F}_2`$ flag equations/repair solved jointly with $`B_s`$.

---

## 4. Priority Mode (`UEP`), `PriorityWidth128` & `H`-First Schur RREF

In `SERVAL_MODE_PRIORITY` ($`16 \le W \le 256`$, $`1 \le S_{\max} \le 16{,}383`$), unpadded slots pack $`[L_{\mathrm{lo}}, L_{\mathrm{hi}}, \tau_s, D_s]`$ (`20 B` `CRC-16/CCITT` support header + $`u \cdot q_{\mathrm{wire}}(S_r)`$ bytes) across nested scopes `HIGH_ONLY` $`\subseteq`$ `HIGH_MED` $`\subseteq`$ `ALL`.

At $`16 \le W \le 128`$, `PriorityWidth128Table` maps $`y_s = s \bmod 128 \in H = \{0 \dots 127\} \subset \mathbb{F}_{2^8}`$ with coset pole $`192 \notin H`$ and $`z_y = (192 \oplus y)^{-1}`$ (`74` $`\mathbb{F}_{2^8}`$ rows: `0` XOR, `1..63` `ALL` Cauchy, `64` completing `B0 = {1, z_0, z_0^2}`, `65..73` shifted `B1..B3` at poles `255, 128, 129`), assigning **`ALL` $`\to \{1, z\}`$ and `SCOPED` $`\to z^2`$** (masking `z` or `1` fails!). Every `2 ALL + 1 SCOPED` minor reduces to $`z_0^{-1} \oplus z_1^{-1} \oplus z_2^{-1} = 192 \oplus y_0 \oplus y_1 \oplus y_2 \notin H`$ ($`0 / 341{,}376`$ drops; width `128` is sharp by $`n \le 2^{m-1}`$). A `4th` 2-scope row emits `0xAC..0xAF` $`z^2 + u z^3 \in \mathbb{F}_{2^{16}}`$ ($`A + u B = 0 \implies A = B = 0`$ over $`\mathbb{F}_{2^8}`$ data), while `5th+` / 3-tier / $`W \in [129, 224]`$ scoped / `SERVAL_TAIL` rows promote to $`\mathbb{F}_{2^{32}}`$ Cauchy (`PRIORITY_16` uses $`\mathbb{F}_{2^{16}}`$ Cauchy up to $`W = 256`$). In `UepDecoder` (`[A 0; B C]` over $`X_H \sqcup X_{ML}`$), Stage 2 pivots on $`X_{ML}`$ (`C`) first and promotes Schur-cancelled rows to Stage 1, recovering $`X_H`$ iff $`\mathrm{rank}([G_H \mid G_{ML}]) - \mathrm{rank}(G_{ML}) = \lvert X_H \rvert`$.

---

## 5. Shared 32-Bit Artin–Schreier Tower & `[p0, p2, p1, p3]` Layout

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(\mathtt{0x11D}), \quad
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20}), \quad
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \mathtt{0x2000}).
```

Because $`\mathrm{Tr}_{8/2}(\mathtt{0x20}) = \mathrm{Tr}_{16/2}(\mathtt{0x2000}) = 1`$, both extensions are irreducible, and any $`k \in \mathbb{F}_{2^{16}}`$ satisfies $`k(A_0 + A_1 v) = (k A_0) + (k A_1)v`$ on $`A = (b_0 + b_1 u) + (b_2 + b_3 u)v`$. Storing $`S = 4P`$ bytes as quarter-planes **`[p0 (b0) | p2 (b2) | p1 (b1) | p3 (b3)]`** aligns all three rungs with **zero byte transposes**: `0` byte-muls/`4 B` for XOR, `4` for $`\mathbb{F}_{2^8}`$ (`1` $`4P`$-byte sweep), `6` for $`\mathbb{F}_{2^{16}}`$ (`1` $`2P`$-byte 3-Karatsuba sweep on $`[p_0 \Vert p_2]`$ vs. $`[p_1 \Vert p_3]`$), and `9` (vs. `16`) for 2-level $`\mathbb{F}_{2^{32}}`$ Karatsuba (`1` `VGF2P8AFFINEQB`/mul on x86 GFNI; `vmull_p8` + `vtbl` on `ARMv8.0-A` NEON).

---

## 6. Recovery-Guarantee Matrix (`Serval 3.0.0` — Zero Overclaiming)

| # | Mechanism / Regime | Classification | Exact Guarantee, Conditions & Failure Modes | Lean 4 Theorem(s) (`proofs/serval_v2_bounds/`) | Shipped C++ Source |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **General rolling (`R4`) random loss** | **`Probabilistic`** + **`Empirically Observed`** | Within $`\min(4, E_r, W)`$ repairs/endpoint ($`W \ge 64`$), 3-bank CRT + `4` odd moments cure `Best4` & Frobenius traps (`0/255` Tier-0 1-loss zeroes); **not MDS** (`> 0` $`\mathbb{F}_{2^8}/\mathbb{F}_{2^{16}}`$ PRF collision ceiling). | `crt_tiered_triple_coprime_and_bijective`; `odd_power_moments_frobenius_trap_and_best4_cure` | `v2_primitives.hpp`; `r4_stream.cpp` |
| **2** | **General rolling (`R4`) rank ceilings** | **`Machine-Checked`** (upper bounds) & **`Not Guaranteed`** past ceiling | Constant-read codes obey $`R\binom{K-1}{d} \le (K+t-1)\binom{M}{d}`$. Any $`e \ge 6`$ erasures congruent mod $`M(k)`$ have rolling rank $`\le 5 \lt 6`$; frozen-window rolling rank is $`\le 6k + 2 \in \{26, 50, 194, 386\}`$. | `rateless_constant_read_mds_bound`; `crt_three_bank_rank_le_and_parity_fold`; `r4_single_bank_equal_residue_rank_le` | `v2_primitives.hpp`; `test_algebraic_theorems.cpp` |
| **3** | **Frozen-window pure Cauchy (`SERVAL_TAIL` / `W < 64`)** | **`Machine-Checked`** + **`Conditional`** (distinct `31`-bit $`k`$) | On a frozen window ($`W \le 16{,}384`$) with all $`e`$ rows from top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy under distinct `31`-bit cursors $`k`$, every $`e \times e`$ submatrix is **deterministic MDS (`0` failure rate)**. | `r4_cauchy_overflow_restores_full_rank`; `crt_odd_moments_cure_best4_and_gf32_cauchy_witness` | `v2_primitives.hpp`; `r4_stream.cpp`; `m2_dec.cpp` |
| **4** | **Mixed rolling (`R4`) + Cauchy overflow** | **`Probabilistic`** (**`Not Guaranteed`** deterministic MDS) | Mixing `<= 4` rolling $`\mathbb{F}_{2^{16}}`$ rows with Cauchy rows can inherit rolling rank drops or hit a $`2^{16}`$-straddling Möbius pole unless `SERVAL_TAIL` is used from repair `1` or extra Cauchy slack arrives. | *None for mixed square MDS* (Lean proves pure `SERVAL_TAIL` Cauchy MDS) | `serval_c.cpp`; `m2_dec.cpp` |
| **5** | **Advancing-window causal Cauchy (`General` / `Priority` $`\mathbb{F}_{2^{32}}`$)** | **`Conditional`** + **`Probabilistic`** | Sliding windows apply causal masks $`M \odot C`$ over `31`-bit $`\mathbb{F}_{2^{32}}`$ labels: requires Hall feasibility and gives high-probability ($`1 - O(e / 2^{32})`$) nonsingularity, not trace-mismatch deterministic MDS. | *None* (`ShiftedCauchy.lean` applies strictly to `7`-bit `T32` labels) | `v2_primitives.hpp`; `uep_stream.cpp` |
| **6** | **Tiny (`T32`) `64 B` body matrix ($`e \le 3`$ vs. $`e \ge 4`$)** | **`Machine-Checked`** + **`Conditional`** ($`e \le 3`$); **`Probabilistic`** ($`e \ge 4`$) | **`1 <= e <= 3`:** `100%` of the `30` monotone Hall-feasible causal staircases are deterministically nonsingular under distinct `7`-bit labels in $`W_{128}`$. **`e >= 4`:** cleared degree $`\ge 4`$ (probabilistic over $`\mathbb{F}_{2^{32}}`$). | `t32_causal_staircase_nonsingular`; `t32_band_three_hole_cleared_poly`; `masked_shifted_cauchy_det_ne_zero_of_trace_mismatch` | `v2_primitives.hpp`; `t32_stream.cpp` |
| **7** | **Tiny (`T32`) `1`-bit length-flag & `0x01` sentinel** | **`Mathematically Proved`** (`FIXED` / $`S_{\max} \le 63`$); **`Conditional`** (`VARLEN` `64`) | Deterministic (`0` flag eqs) when `SERVAL_FIXED_SIZE` or $`S_{\max} \le 63`$. Under `VARLEN` with $`S_{\max} = 64`$, requires `8`-bit/repair $`\mathbb{F}_2`$ flag RREF full column rank (`<= 16` `WaitFlag` slots) + `0x01` sentinel. | *None* (separate $`\mathbb{F}_2^8`$ binary flag linear system) | `t32_stream.cpp` |
| **8** | **`PriorityWidth128` `3`-row masked minors ($`W \le 128`$)** | **`Machine-Checked`** (`B0`) + **`Mathematically Proved`** (`B1..B3`) + **`Conditional`** | Within one single-window bank (`B0..B3`) assigning `SCOPED` $`\to l_{\mathrm{top}}`$ and `ALL` $`\to \{l_{\mathrm{all0}}, l_{\mathrm{mid}}\}`$, every Hall-admissible $`k \le 3`$ minor is `100%` nonsingular (`0/341,376` drops); width `128` is sharp. | `priority_gf256_width128_admissible_minors_nonsingular`; `priority_two_all_one_scoped_width_le_half_card` | `uep_stream.cpp` |
| **9** | **`PriorityWidth128` `4th` row `0xAC` ($`z^2 + u z^3 \in \mathbb{F}_{2^{16}}`$)** | **`Mathematically Proved`** + **`Conditional`** (2-scope bank, $`\mathbb{F}_{2^8}`$ data) | `{1, u}` $`\mathbb{F}_{2^8}`$-basis decoupling forces both $`\sum z_j^2 w_j = 0`$ and $`\sum z_j^3 w_j = 0`$, curing `100%` of 2-scope single-bank `4 x 4` rank drops (`verify_doc_examples.py`). | *None* (proved algebraically & exhaustively verified in Python/C++ tests) | `uep_stream.cpp` |
| **10** | **Priority overflow (`5th+`, `W > 128`, `PRIORITY_16`) & `H`-first Schur** | **`Machine-Checked`** (`+1` rank on $`\le 4`$ nullvector) + **`Conditional`** / **`Probabilistic`** | Promoted $`\mathbb{F}_{2^{32}}`$ scoped row guarantees `+1` rank on $`\le 4`$-unknown $`\mathbb{F}_{2^8}`$ nullvectors; general sliding staircases are high-probability. Early `HIGH` solve is **guaranteed** iff $`\mathrm{rank}([G_H \mid G_{ML}]) - \mathrm{rank}(G_{ML}) = \lvert X_H \rvert`$ (**preferential** via 3-turn cycle; **opportunistic** from `ALL`-only). | `promoted_gf32_scoped_tail_row_rank_increment` | `uep_stream.cpp` |
| **11** | **Expiration & bounded solver caps (`U, V, J, Q, WaitFlag`)** | **`Not Guaranteed`** once expired or cap-saturated | Zero hot-path heap growth: `M2-DEC` projects expired unknowns out (`project_expired_below`) so newer unknowns stay solvable while expired packets are permanently lost; exceeding `U, V, J, Q, WaitFlag`, or unwrap horizons drops/evicts cleanly. | *None* (bounded-memory systems contract & C++ projection) | `m2_dec.cpp`; `t32_stream.cpp`; `uep_stream.cpp` |

---

## 7. Honest Complexity & Regime Crossovers

For coded slot size $`S`$, steady-state General `add_source` ($`W \ge 64`$) runs in $`O(S)`$ (`SlideExact`: `3` XOR buckets + `4` odd moments, `0` background scans) so `emit_repair` runs in $`O(T_{\mathrm{tier}} \cdot S)`$ (`10, 22, 28` summary reads — **independent of $`W`$**), whereas `M2-DEC` solves `1`-holes in $`O(S)`$, multi-loss RREF in $`O(e^2 + e S)`$/row, and pure-Cauchy bursts ($`e \ge 32`$) via Schechter's $`O(e^2 + e^2 S)`$ inverse. Rolling summaries do **not** beat direct Cauchy when $`W \lt 64`$ (where Serval disables rolling automatically) or at ultra-low repair cadences ($`\lt 1\text{--}2\%`$ on small windows), and `1`-byte $`\mathbb{F}_{2^8}`$ codecs (`Siamese`, `CauchyCaterpillar`) decode short windows faster on legacy `AVX2`-only CPUs lacking `GFNI`; see **[code_details.md §7](code_details.md#7-per-operation-complexity-crossovers--library-selection-guide)** and **[BENCHMARKS.md §6](BENCHMARKS.md#6-candid-engineering-tradeoffs-when-to-choose-another-library)**.
