# Chapter 2: Tiered CRT + Odd Moments, Top-Bit Cauchy Overflow, `M2-DEC` & Tiny `T32`

[← Ch. 1: Paradigms & 32-Bit Tower](01-paradigms-and-tower.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 3: Multi-Tier Priority Streaming →](11-serval-v2-uep-streaming.md)

> [!NOTE]
> **What you'll learn in this chapter:** The exact wire equations and fast algorithms of Serval's non-priority streaming regimes (`SERVAL_MODE_GENERAL` and `SERVAL_MODE_TINY`) — steady-state **tiered coprime pure-XOR CRT rolling buckets** paired with **four global odd-power $`\mathbb{F}_{2^{16}}`$ moments** across all sliding windows $`64 \le W \le 16{,}384`$, persistent-cursor top-bit **`GF(2^32)` Cauchy overflow** & sticky **`SERVAL_TAIL`**, the **ring-backed `M2-DEC`** panel-blocked rectangular RREF + closed-form Schechter Cauchy burst decoder, and **67-byte `T32`** shifted-Cauchy tiny-packet framing.

---

## 2.1 Tiered Coprime Pure-XOR CRT + 4 Odd `GF(2^16)` Moments

In `SERVAL_MODE_GENERAL` (auto-selected whenever $`S_{\max} \gt 64`$ or $`W \gt 128`$, with $`1 \le W \le 16{,}384`$ and $`1 \le S_{\max} \le 65{,}536`$), variable-length framing (`SERVAL_VARLEN`) prepends a 4-byte little-endian payload length and zero-pads to $`S = \lceil (4 + S_{\max}) / 4 \rceil \cdot 4`$ coded bytes; `SERVAL_FIXED_SIZE` with $`S_{\max} \bmod 4 = 0`$ skips length framing (`fast_general_fixed`, $`S = S_{\max}`$). Every General repair frame is self-describing in exact wire length $`8 + S`$ bytes (`8 B` big-endian header `(is_cauchy << 63) | ((E_r & 0xFFFFFFFF) << 31) | ord31` + $`S`$-byte coded body).

Across **every integer sliding window $`1 \le W \le 16{,}384`$**: narrow windows $`1 \le W \le 63`$ disable rolling summaries (`has_rolling = false`, `0` field multiplies on `add_source`, emitting `bit 63 = 1` top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy frames directly and rejecting `bit 63 = 0` frames with `SERVAL_INCONSISTENT`), while every window $`64 \le W \le 16{,}384`$ selects a centered pairwise-coprime modulus triple $`(m_0, m_1, m_2) = (2k - 1,\, 2k,\, 2k + 1)`$ via `v3_crt_tier_for_w(W)` (worked hex traces in **[code_details.md §2](../../code_details.md#2-general-mode-from-first-principles-serval_mode_general)**):

| Tier & Window Range | Coprime Moduli $`(m_0, m_1, m_2)`$ | CRT Period $`m_0 m_1 m_2`$ | Stored CRT Slots | Taps / Bank (`3 * taps` Reads) | Tap Strides $`(s_0, s_1, s_2)`$ & Base Step | Odd-Moment Coordinate $`y_s`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tier 0a** ($`64 \le W \le 128`$, $`k = 4`$) | $`(7, 8, 9)`$ | $`504`$ | `24` (`[0..6, 7..14, 15..23]`) | `2` (`6` CRT reads) | $`(2, 3, 5)`$, step `5` | $`(s \bmod 255) + 1 \in \mathbb{F}_{2^8}^\times`$ |
| **Tier 0b** ($`129 \le W \le 255`$, $`k = 8`$) | $`(15, 16, 17)`$ | $`4{,}080`$ | `48` (`[0..14, 15..30, 31..47]`) | `2` (`6` CRT reads) | $`(2, 3, 5)`$, step `7` | $`(s \bmod 255) + 1 \in \mathbb{F}_{2^8}^\times`$ |
| **Tier 1** ($`256 \le W \le 2{,}048`$, $`k = 32`$) | $`(63, 64, 65)`$ | $`262{,}080`$ | `192` (`[0..62, 63..126, 127..191]`) | `6` (`18` sorted CRT reads) | $`(11, 13, 17)`$, step `17` | $`(s \bmod 65{,}535) + 1 \in \mathbb{F}_{2^{16}}^\times`$ |
| **Tier 2** ($`2{,}049 \le W \le 16{,}384`$, $`k = 64`$) | $`(127, 128, 129)`$ | $`2{,}097{,}024`$ | `384` (`[0..126, 127..254, 255..383]`) | `8` (`24` sorted CRT reads) | $`(11, 13, 17)`$, step `17` | $`(s \bmod 65{,}535) + 1 \in \mathbb{F}_{2^{16}}^\times`$ |

For rolling repair ordinal $`r \in [0, 2^{31})`$ (`bit 63 == 0` on wire), active window sources $`s \in I_r = [\max(0, E_r - W), E_r)`$ combine over the subfield $`\mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ with coefficient:

```math
c_{r, s}^{\mathrm{roll}} = w_{r, 0}(s \bmod m_0) \;\oplus\; w_{r, 1}(s \bmod m_1) \;\oplus\; w_{r, 2}(s \bmod m_2) \;\oplus\; \sum_{j=0}^{3} a_{r, j}\, y_s^{2j + 1} \;\in\; \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}.
```

1. **Strided Pure-XOR CRT Buckets & Monotonic Slot Evaluation:** Each bank $`b \in \{0, 1, 2\}`$ maintains $`m_b`$ pure-XOR residue buckets $`B_{b, u} = \bigoplus_{s \in I_r,\, s \bmod m_b = u} D_s`$ (`0` field multiplications per bucket on ingest). Repair $`r`$ sets starting bank index $`\mathrm{base}_b = ((r \bmod m_b) \cdot \mathrm{step}) \bmod m_b`$ and activates `taps` strided slots $`u_{b, i} = ((\mathrm{base}_b + i) \cdot s_b) \bmod m_b`$ ($`0 \le i \lt \mathrm{taps}`$) with SipHash-2-4 byte weights $`w_{r, b}(u_{b, i}) \in \mathbb{F}_{2^8}^\times`$ (tags `0x10..0x15` with rotating guard bit $`2^{r \bmod 8}`$ ORed into every active tap byte; all unselected bank slots carry weight `0`). On Tiers 1 and 2 (`18` or `24` CRT reads across `192..384` slots), `v3_fill_sorted_emit_slots` drains per-bank 64-bit occupancy bitmasks via `baseline_ctz64` (`bsfq`) so SIMD dot-product sweeps traverse `crt_data` in strictly ascending memory order.
2. **Global Unshifted Odd-Power Moments & `SlideExact` Maintenance:** Because $`y_s \in \mathbb{F}_{2^{16}}^\times`$ is anchored to global sequence index $`s`$ via division-free Mersenne folding ($`2^{16} \equiv 1 \pmod{65{,}535}`$, $`2^8 \equiv 1 \pmod{255}`$) rather than a moving window origin, the four odd-moment accumulators $`M_j = \bigoplus_{s \in I_r} y_s^{2j + 1} D_s`$ ($`j \in \{0, 1, 2, 3\}`$) require **zero Horner origin shifts** and **zero 2-bank background warmup scans**. When $`I_r`$ slides past $`W`$, `stream_v3_add_src_slide` XORs evicted packet $`D_{s - W}`$ and arriving packet $`D_s`$ out of/into their `3` CRT slots (coalescing $`D_{s - W} \oplus D_s`$ into a single bucket read-modify-write whenever $`W \bmod m_b = 0`$) and updates all `4` odd moments in one streaming pass (pure-`GF(2^8)` moments on Tier 0 weighted by Galois non-cube $`a_{r, j} = \alpha_j + \beta_j u`$ with $`(\beta_0, \beta_1, \beta_2, \beta_3) = \beta(\gamma^3 \oplus \delta, \gamma^2, \gamma, 1)`$, $`\delta \notin (\mathbb{F}_{2^8}^\times)^3`$ so $`\beta y_s((y_s^2 \oplus \gamma)^3 \oplus \delta) \ne 0`$ across all `255` $`y_s \in \mathbb{F}_{2^8}^\times`$; `GF(2^16)` moments on Tiers 1–2 with high byte `0x0100 << j` forced whenever zero).

---

## 2.2 CRT Stopping-Set & Rank Bounds, Top-Bit `GF(2^32)` Cauchy Overflow & Sticky `SERVAL_TAIL`

As machine-checked in **[Ch. 4 §4.5](10-serval-v2-formal-proofs.md#45-pillar-5--tiered-pure-xor-crt-bucket-odd-moment--gf232-cauchy-bounds-6-theorems)** (`CrtBucketBounds.lean`), the three components of `Serval 3.0.0`'s General generator solve distinct characteristic-2 algebraic obligations:

1. **Three-Bank CRT Rank Ceiling & Stopping Set $`T_4(2k)`$:** Because every source packet contributes once to each bank, two cross-bank parity relations cap any bare three-bank CRT matrix at $`\mathrm{rank} \le m_0 + m_1 + m_2 - 2`$. Moreover, the 4-packet configuration $`T_4(2k) = (0,\, k(2k - 1),\, k(2k + 1),\, 4k^2)`$ (`(0, 120, 136, 256)` at $`k = 8`$ on $`(15, 16, 17)`$) satisfies $`H \cdot (1, 1, 1, 1)^{\mathsf{T}} = 0`$ over characteristic `2`, annihilating every bare-CRT repair row.
2. **Why Odd Powers $`\{y^1, y^3, y^5, y^7\}`$ Cure the Frobenius Trap:** Over characteristic `2`, Frobenius linearity $`(\bigoplus_{i \in S} y_i)^{2^r} = \bigoplus_{i \in S} y_i^{2^r}`$ makes every power-of-two even moment $`y^{2^r}`$ ($`y^2, y^4, \dots`$) vanish simultaneously whenever $`\bigoplus_{i \in S} y_i = 0`$. By contrast, for any `4` distinct coordinates with $`y_0 \oplus y_1 \oplus y_2 \oplus y_3 = 0`$, the cubic sum factors as

```math
y_0^3 \oplus y_1^3 \oplus y_2^3 \oplus y_3^3 = (y_0 \oplus y_1)(y_0 \oplus y_2)(y_1 \oplus y_2) \neq 0,
```

   so pairing CRT buckets with odd moments $`\{y_s^1, y_s^3, y_s^5, y_s^7\}`$ restores full rank `4` on $`T_4(2k)`$, while the rotating bit guard $`2^{r \bmod 8}`$ prevents 3-bank tap cancellation ($`1 \oplus 1 \oplus 1 = 1 \ne 0`$) and $`a_{r, j} \in \mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$ keeps the $`u`$-plane of odd moments linearly independent of $`\mathbb{F}_{2^8}`$ CRT taps.
3. **Top-Bit `GF(2^32)` Cauchy Overflow & Sticky `SERVAL_TAIL`:** Because rolling CRT + 4 odd moments spans at most $`m_0 + m_1 + m_2 - 2 + 4`$ dimensions (`26` on Tier 0a, `50` on Tier 0b, `194` on Tier 1, `386` on Tier 2 — analogously to the historical folded-DFT rolling rank ceilings in [Ch. 4 §4.3](10-serval-v2-formal-proofs.md#43-pillar-3--specified-r4r6-rolling-rank-ceilings--sticky-tail-cauchy-overflow-4-theorems)), Serval pairs rolling emission with **top-bit-separated $`\mathbb{F}_{2^{32}}`$ Cauchy overflow** (`cauchy_coeff_gf32` in `src/internal/v2_common/v2_primitives.hpp`):

```math
c_{k, s}^{\mathrm{cauchy}} = \big(x_k \oplus y_s\big)^{-1}_{\mathbb{F}_{2^{32}}}, \qquad
x_k = \mathtt{0x80000000} \mid (k \mathbin{\&} \mathtt{0x7FFFFFFF}), \quad
y_s = s \mathbin{\&} \mathtt{0x7FFFFFFF},
```

   transmitted with `bit 63 == 1` ($`0 \le k \lt 2^{31}`$). Because $`y_s`$ lies in the 31-bit hyperplane $`\mathrm{bit}_{31}(z) = 0`$ and $`x_k`$ lies in the disjoint coset $`\mathtt{0x80000000} \oplus H`$, $`x_k \oplus y_s \ne 0`$ for all $`(k, s)`$ and every square $`e \times e`$ pure Cauchy submatrix over any active window ($`e \le W \le 16{,}384 \ll 2^{31}`$) under distinct ordinals $`k_i`$ has nonzero Cauchy determinant. Callers flushing a stream tail or frozen-window burst should request `SERVAL_TAIL` **from the first repair of that stationary burst**. Specifically, a mixed $`2 \times 2`$ system pairing one rolling $`\mathbb{F}_{2^{16}}`$ row $`(a, b)`$ with one Cauchy row $`((x_k \oplus y_0)^{-1}, (x_k \oplus y_1)^{-1})`$ vanishes iff $`(a \oplus b)x_k = a y_1 \oplus b y_0`$: inside any single $`2^{16}`$-aligned epoch ($`\lfloor s_0 / 65{,}536 \rfloor = \lfloor s_1 / 65{,}536 \rfloor`$), $`y_0 \oplus y_1 \in \mathbb{F}_{2^{16}}`$ while $`x_k \notin \mathbb{F}_{2^{16}}`$, so **`0` collisions can occur**, whereas a window straddling $`65{,}536 m`$ flips bit `16` ($`v`$) and admits a unique Möbius-pole cursor $`k`$ (verified $`W = 64`$ witness: $`s_0 = 196{,}586,\, s_1 = 196{,}617,\, r = 0,\, k = 47{,}853 \implies \det = 0`$):
   - Up to $`\min(4, E_r, W)`$ non-tail repairs at endpoint $`E_r`$ ($`W \ge 64`$) emit 31-bit rolling ordinals (`rolling_next++`); further non-explicit emissions at stationary $`E_r`$ overflow automatically to Cauchy (`cauchy_cursor = (cauchy_cursor + 1) & 0x7FFFFFFF`) without latching `tail_mode` across advancing endpoints.
   - Explicit `SERVAL_TAIL` immediately emits Cauchy repairs (L1D-strip-mined via `serval_encoder_emit_repair_batch`), freezes `rolling_next`, and latches `tail_mode = true` until `add_source`, while `cauchy_cursor` **persists modulo $`2^{31}`$ across advancing endpoints**.

---

## 2.3 `M2-DEC`: Rectangular `GF(2^32)` Sliding-Window RREF Decoder

For any incoming General repair (rolling `bit 63 == 0` or Cauchy `bit 63 == 1`) covering $`I_r = [\max(0, E_r - W), E_r)`$, `M2-DEC` partitions $`I_r`$ into known sources $`K_I`$ and missing unknowns $`X_I`$, cancels $`\bigoplus_{s \in K_I} c_{r, s} D_s`$, and inserts the reduced equation into a rectangular **$`U \times V`$ full Gauss–Jordan RREF tableau over $`\mathbb{F}_{2^{32}}`$** (default $`U = 256`$, horizon-bounded $`V = \min(2U,\, \max(U,\, W + J + 128),\, 32{,}768)`$, configurable via `max_active_erasures` up to $`U = 16{,}384`$; source ring $`R = W + J + 128`$, default $`J = 64, Q = 64`$):

1. **Fast In-Order Source Ingest & `m2_fast_empty` Pop Bypass:** When `active_pivots == 0` and `deferred_count == 0`, arriving in-order sources store directly into the ring buffer and advance `known_contig_end` in $`O(1)`$ without touching RREF memory; `m2_fast_empty` short-circuits `serval_decoder_pop_recovered` to `SERVAL_EMPTY` whenever nothing is queued.
2. **Symmetric-Difference CRT + Odd-Moment Cache (`stream_v3_eval_cache`, `stream_v3_patch_cache_batch`):** For rolling repairs, `M2-DEC` caches known-source CRT buckets and `4` odd moments over $`K`$ and patches only the symmetric difference $`K \triangle K'`$ as the window slides (`0` periodic moment origin resets because $`y_s`$ is global). On Tier 0a ($`W \le 128`$, `(7, 8, 9)`), all ISAs maintain the `24`-slot `6`-read CRT cache + `4` pure-`GF(2^8)` odd moments with `64`-entry inline `VPTERNLOGQ` symmetric-difference patching; on Tier 0b ($`129 \le W \le 255`$, `(15, 16, 17)`), `AVX-512+GFNI` evaluates `4` odd moments plus sparse ring slots at low loss (activating the 48-slot CRT cache under dense loss), while all other ISAs and Tiers 1–2 evaluate the sorted CRT cache directly.
3. **Ring-Backed Pivot RHS, 1-Erasure Residual Fastpath, `B = 8` Panel RREF, Schechter Cauchy Burst Solve & Expiration Projection:** Active RREF pivots store their RHS coded payloads **directly inside vacant erased ring slots** (`PivotMeta::rhs_ring_slot` + `RingTag::pinned_pivot_plus1`, eliminating a separate $`U \times S`$ pivot arena). Isolated single erasures (`total_unknowns == 1 && active_pivots == 0`) fuse coefficient evaluation via `v3_make_emit_and_1coeff` and solve in $`O(1 + S)`$ without RREF hash insertion. Multi-erasure ingestion maintains exact scalar RREF over active high-water bitmask words while deferring payload updates in `8`-row right-looking panels (`flush_m2_panel` via `stream_dot_gf32_1dst`). Admissible pure-Cauchy `serval_decoder_add_repair_batch` bursts ($`e \ge 32`$ rows at a common endpoint with distinct Cauchy ordinals, `total_unknowns == e <= u_cap`, and empty conflicting solver state) apply Schechter's closed-form Cauchy inverse $`(C^{-1})_{j, i} = \frac{A(x_i)\, B(y_j)}{(x_i \oplus y_j)\, A'(y_j)\, B'(x_i)}`$ in $`O(e^2 + e(e + K)S)`$ work, and when an unsolved packet $`s_{\mathrm{exp}}`$ slides below the live retention floor ($`s_{\mathrm{exp}} \lt \mathrm{high\_end} - R`$), `project_expired_below` pivots on one equation containing $`s_{\mathrm{exp}}`$ ($`D_{s_{\mathrm{exp}}} \oplus \bigoplus_{j} c_j D_j = R_0`$) and eliminates $`s_{\mathrm{exp}}`$ from all remaining active rows ($`A \oplus B = R_1,\, A \oplus C = R_2 \implies B \oplus C = R_1 \oplus R_2`$) before retiring $`R_0`$, preserving every algebraic constraint among younger in-window unknowns.

---

## 2.4 Automatic 67-Byte Shifted-Cauchy Tiny Framing (`T32`)

In `SERVAL_MODE_TINY` (or `SERVAL_MODE_AUTO` when $`1 \le S_{\max} \le 64`$ B and $`1 \le W \le 128`$), Serval routes automatically to **`T32`** (`src/internal/v2_stream/t32_stream.cpp`):

- **Bijective `0..64 B` Source Encoding:** A 64-byte packet sets $`B_s = D_s`$ and flag $`f_s = 1`$ (admitting all $`256^{64}`$ full-length byte strings). A shorter packet ($`0 \le \ell_s \lt 64`$) sets $`B_s = D_s \Vert \mathtt{0x01} \Vert \mathtt{0x00}^{63 - \ell_s}`$ and $`f_s = 0`$ (on recovery, $`f_s = 0`$ requires a `0x01` sentinel at the highest nonzero byte; all-zero bodies with $`f_s = 0`$ are rejected as `SERVAL_INCONSISTENT`).
- **67-Byte Wire Frame & Continuous Label Renewal:** With physical ring modulus $`P_{\mathrm{phys}} = 64`$ for $`W \le 64`$ and $`P_{\mathrm{phys}} = 128`$ for $`65 \le W \le 128`$, row label $`x_r = r \bmod 128`$ (unique across up to `128` emissions at a single frozen endpoint), and source label $`y_s = s \bmod P_{\mathrm{phys}}`$ (injective across any active $`W`$-packet window, with both labels in $`\{\mathtt{0x00} \dots \mathtt{0x7F}\}`$), each emitted repair writes a 2-byte big-endian header `0x8000 | ((r & 0x7F) << 8) | (E_r & 0xFF)`, a 64-byte $`\mathbb{F}_{2^{32}}`$ shifted-Cauchy body, and a 1-byte `0x11D` $`\mathbb{F}_{2^8}`$-inverse marker:

```math
B_r = \bigoplus_{s \in I_r} (\mathtt{0x80000000} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^{32}}} B_s, \qquad
m_r = \bigoplus_{s \in I_r} f_s\, (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}_{\mathbb{F}_{2^8}}.
```

  `t32_encoder_emit_next_repair` advances monotonically across the 128-label cycle and resets per-endpoint emission count whenever `add_source` advances the window (`endpoint_emits < 128`), providing continuous label renewal across arbitrarily long streams inside **`29.5625 KiB`** (`30,272 B`) LP64 caller workspace at $`W = 64`$ (`4,544 B` encoder + `25,728 B` decoder, default `U = 32, V = 64, J = 16, Q = 16`; backend `4,352 + 25,536 B`) or layout-calculated **`40.0625 KiB`** (`41,024 B`) at $`W = 128`$ (`8,640 + 32,384 B`; backend `8,448 + 32,192 B`).
- **Zero-Inversion Factored 1-Hole Fastpath & Joint Body+Flag Preflight:** Because $`z = x_r \oplus y_s \in \mathbb{F}_{2^8}`$, $`(\mathtt{0x80000000} \oplus z)^{-1}`$ has exact inverse $`\mathtt{0x80000000} \oplus z`$, evaluating the inverse scale in `3` `VGF2P8AFFINEQB` instructions on `AVX-512+GFNI` (`5` on `AVX2+GFNI`) with zero inversions (`160 ns` median per-repair 1-hole ingestion latency at $`W = 64`$). Multi-hole bursts run a transactional preflight across both the $`\mathbb{F}_{2^{32}}`$ body RREF and a persistent $`V`$-column $`\mathbb{F}_2`$ flag RREF (`8` incoming binary flag equations per repair, since body rank and binary flag rank are independent obligations), validating consistency and `0x01` sentinel framing before mutating decoder state.

---

[← Ch. 1: Paradigms & 32-Bit Tower](01-paradigms-and-tower.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 3: Multi-Tier Priority Streaming →](11-serval-v2-uep-streaming.md)
