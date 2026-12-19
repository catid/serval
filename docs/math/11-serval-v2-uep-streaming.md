# Chapter 11: Serval v2 — Multi-Tier Unequal Error Protection (`STREAM_UEP`)

[← Ch. 10: Serval v2 Lean 4 Proofs](10-serval-v2-formal-proofs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md)

> [!NOTE]
> **What you'll learn in this chapter (§11.1–§11.5):** The algebraic and systems design of Serval v2's first-class variable-length and causal multi-tier Unequal Error Protection profile (`SERVAL_WIRE_V2_STREAM_UEP = 101`) — unpadded planar variable-length slot framing, nested Expanding-Generator-Submatrix (EGS) priority equations, the four finite-field generator laws (including Jeff Reid's self-reciprocal cyclic Reed–Solomon recurrence), two-stage incremental H-first Schur decoding, the 16-byte `CRC-16/CCITT` wire header, and chronological cumulative wire-budget accounting for live video.

---

## 11.1 Variable-Length Planar Framing & Nested Priority Equations

Live video, XR, and real-time media streams emit variable-length datagrams (`1..1,400 B`) partitioned into unequal importance tiers: base-layer keyframes and IDR headers (`HIGH`, $`\tau = 0`$), temporal mid-layer references (`MID`, $`\tau = 1`$), and discardable leaf frames (`LOW`, $`\tau = 2`$). Equal-protection sliding-window codes spend identical parity rank on leaf packets and reference headers, stalling base-layer recovery whenever total burst erasures exceed total parity count.

`SERVAL_WIRE_V2_STREAM_UEP` removes both fixed-size alignment padding and equal-rank coupling:

1. **Zero-Padding Variable-Length Planar Slots:** Every `STREAM_UEP` source packet $`s`$ carries an unaligned payload $`D_s`$ of length $`0 \le \ell_s \le S_{\max} \le 16{,}383`$ alongside a 1-byte priority tier $`\tau_s \in \{0, 1, 2\}`$ (callers wanting uniform equal protection simply pass $`\tau_s = 0`$), packed in one zero-copy pass through the unified `serval_stream_v2_*` API. The 2-byte little-endian length prefix stores the **logical length** $`L_s = 1 + \ell_s`$ (covering $`\tau_s`$ plus $`D_s`$), packing the byte vector

```math
B_s = \big[L_{s,\mathrm{lo}},\; L_{s,\mathrm{hi}},\; \tau_s,\; D_s[0 \dots \ell_s - 1]\big], \qquad \lvert B_s \rvert = 2 + L_s = 3 + \ell_s,
```

   across $`u \in \{1, 2, 4\}`$ tower byte planes ($`u = 1`$ for $`\mathbb{F}_{2^8}`$, $`u = 2`$ for $`\mathbb{F}_{2^{16}}`$, $`u = 4`$ for $`\mathbb{F}_{2^{32}}`$, using plane order $`(p_0, p_2, p_1, p_3)`$ on $`\mathbb{F}_{2^{32}}`$) and zeroing only up to the previous slot watermark. For example, an empty `HIGH` packet ($`\ell_0 = 0, \tau_0 = 0`$) has logical length $`L_0 = 1`$ and exact 3-byte slot vector `B_0 = 01 00 00` ($`q_{\mathrm{wire}} = 3`$ on $`\mathbb{F}_{2^8}`$), which under `GF8_NORM_CAUCHY` row `0` (`session_epoch = 0x42`, `ord31 = 0`, `newest_seq = 0`, `W = 128`) emits the verified 19-byte repair packet `b4 42 03 00 01 00 00 00 00 00 00 00 00 00 17 c7 01 00 00`. A repair covering active support $`S_r`$ transmits only the active per-plane watermark

```math
q_{\mathrm{wire}}(S_r) = \left\lceil \frac{2 + \max_{s \in S_r} L_s}{u} \right\rceil, \qquad \text{wire bytes} = 16 + u \cdot q_{\mathrm{wire}}(S_r),
```

   eliminating trailing MTU padding on short frames while clamping internal SIMD loops to 64-byte multiples $`q_{\mathrm{simd}} = \min(P,\, 64 \lceil q_{\mathrm{wire}} / 64 \rceil)`$.

2. **Nested Expanding-Generator-Submatrix (EGS) Equations:** Within causal window $`I_r = [\max(0, E_r - w_r),\, E_r)`$ ($`1 \le w_r \le W`$, exclusive newest endpoint $`E_r = \mathrm{newest\_seq} + 1`$), active sources partition by tier into nested subsets $`I_r^{(0)} \subseteq I_r^{(0,1)} \subseteq I_r`$, where $`I_r^{(0)} = \{s \in I_r : \tau_s = 0\}`$ (`HIGH`) and $`I_r^{(0,1)} = \{s \in I_r : \tau_s \le 1\}`$ (`HIGH + MID`). Each 64-bit `repair_ord` packs a 31-bit ordinal $`r \in [0, 2^{31})`$ with a 3-bit repair-time scope directive $`d \in \{0, \dots, 7\}`$ (selecting law-default cadence, `H`-only, `H+M`, `Full`, latest `H`-run, or custom-span / `qwire_cap`-bounded `H`, `H+M`, or `Full`), emitting

```math
P_r = \bigoplus_{s \in S_r} c_{r, s}\, B_s, \qquad S_r \subseteq I_r.
```

   Whenever total erasures exceed total repairs ($`\lvert X_I \rvert \gt k`$) but the received `H`-only equations ($`S_r \subseteq I_r^{(0)}`$) form a restricted coefficient matrix over the missing `HIGH` subset $`X_I^{(0)} = X_I \cap I_r^{(0)}`$ of full column rank $`\lvert X_I^{(0)} \rvert`$, every missing `HIGH` packet recovers immediately without waiting for `MID`/`LOW` solvability. For the full-support Cauchy/Reed–Solomon non-singularity guarantee over identical supports covering $`X_I^{(0)}`$, the received equations must (i) use distinct repair coordinates within the active field's coordinate period ($`2^{15} = 32{,}768`$ ordinals on `GF(2^16)`, $`2^{31}`$ on `GF(2^32)`, $`15`$ on `GF(2^8)` Norm-Cauchy, and $`4`$ / $`6`$ on `SR4` / `SR6`; differently masked supports can still be linearly independent even if coordinates repeat) and (ii) cover every missing packet in $`X_I^{(0)}`$ within the encoded wire descriptors (note that when $`w_r \gt 64`$, sparse supports exceeding both `Runs4`'s 4-run limit and `AnchorMask48`'s 48-slot span truncate older positions outside the chosen descriptor).

---

## 11.2 Multi-Field UEP Generator Families & Self-Reciprocal RS Cohorts

`STREAM_UEP` provides four algebraically verified generator families over Serval's primitive Reed–Solomon binary tower ($`\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(\mathtt{0x11D})`$, $`\alpha_{\mathrm{twr}} = \mathtt{0x20}`$, $`\beta_{\mathrm{twr}} = \mathtt{0x2000}`$):

### 1. Dyadic-Paired Shifted Cauchy over GF(2^32) and GF(2^16)

For `SERVAL_V2_LAW_UEP_2TIER_EGS` (`10`), `SERVAL_V2_LAW_UEP_3TIER_EGS` (`11`, both over $`\mathbb{F}_{2^{32}}`$, $`b = 32`$, $`W \le 256`$), and `SERVAL_V2_LAW_UEP_GF16_CAUCHY` (`13`, over $`\mathbb{F}_{2^{16}}`$, $`b = 16`$, $`W \le 256`$), source sequence numbers map into the lower half-space $`y_s = s \bmod 2^{b-1}`$ (top bit $`0`$), while repair ordinals $`\tilde{r} = r \bmod 2^{b-1}`$ map bijectively into the upper half-space (top bit $`1`$) via an odd-multiplier affine permutation of $`\lfloor \tilde{r} / 2 \rfloor`$ seeded by `session_epoch`:

```math
x_r = 2^{b-1} \;\lor\; \Big(\big((a_b \cdot \lfloor \tilde{r} / 2 \rfloor + \eta_b) \bmod 2^{b-2}\big) \ll 1\Big) \;\lor\; (\tilde{r} \mathbin{\&} 1), \qquad c_{r, s} = (x_r \oplus y_s)^{-1} \in \mathbb{F}_{2^b},
```

with $`(b, a_{32}) = (32, \mathtt{0x2C957F2D})`$ and $`(b, a_{16}) = (16, \mathtt{0x2F2D})`$. Because $`\gcd(a_b, 2^{b-2}) = 1`$ and $`\mathrm{msb}(x_r) = 1 \ne 0 = \mathrm{msb}(y_s)`$, $`x_r`$ is a bijection across $`2^{b-1}`$ distinct ordinals per epoch ($`2^{31}`$ distinct repairs in $`\mathbb{F}_{2^{32}}`$, and $`2^{15} = 32{,}768`$ distinct repairs in $`\mathbb{F}_{2^{16}}`$ where `ord31` is masked to 15 bits), $`x_r \oplus y_s \ne 0`$ unconditionally, and consecutive pairs satisfy $`x_{2k \oplus 1} = x_{2k} \oplus 1`$. Every full-support square minor built from distinct repair coordinates $`x_r`$ (modulo $`2^{b-1}`$) and distinct source coordinates $`y_s`$ is a true Cauchy determinant and therefore unconditionally non-singular.

### 2. Row-0-XOR Normalized Cauchy over GF(2^8) (`0x11D`)

`SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY` (`12`, $`W \le 240`$, up to $`15`$ repairs per frozen support) partitions $`\mathbb{F}_{2^8}`$ into source labels $`y_j = j \in \{0, \dots, 239\}`$ ($`j = s \bmod 240`$) and parity labels $`x_i = 240 + i \in \{240, \dots, 254\}`$, scaling column $`j`$ by $`(240 \oplus j)`$ so row $`i = 0`$ collapses to pure bytewise XOR:

```math
c_{i, j} = \begin{cases} 1, & i = 0, \\ (240 \oplus j) \cdot \big((240 + i) \oplus j\big)^{-1} \in \mathbb{F}_{2^8}, & 1 \le i \lt 15. \end{cases}
```

Because every column scale factor $`240 \oplus j \in [16, 255]`$ is nonzero, scaling columns preserves the determinant up to a nonzero product: every $`k \times k`$ full-support minor ($`1 \le k \le 15`$) with distinct row labels $`i \in \{0, \dots, 14\}`$ is unconditionally MDS (`20,474 / 20,474` minors verified non-singular on `24+4`), while repair `0` executes at memory-copy XOR speed without GF multiplies.

### 3. Self-Reciprocal Cyclic Reed–Solomon Cohort Profiles (`SR4` & `SR6`)

> **Attribution:** Self-reciprocal Reed–Solomon polynomial constant-sharing and paired-vector SIMD scheduling: **Correspondence with Jeff Reid `<jeffareid@jeffareid.net>`**.

`SERVAL_V2_LAW_UEP_GF8_SR_COHORT` (`14`, $`W \le 240`$) eliminates per-source Cauchy coefficient lookups during multi-parity cohort emission by choosing $`m \in \{4, 6\}`$ consecutive roots of primitive element $`\alpha = \mathtt{0x02} \in \mathbb{F}_{2^8}`$ (`0x11D`) centered symmetrically around $`\alpha^{127.5}`$ ($`\alpha^{126 \dots 129}`$ for default **`SR4`** when `opts.attempt != 6`, e.g., `0` or `4`; $`\alpha^{125 \dots 130}`$ for **`SR6`** when **`opts.attempt == 6`**, independent of `u_cap`). Because $`\alpha^{127} \cdot \alpha^{128} = \alpha^{255} = 1`$, the monic generator polynomials are **palindromic (self-reciprocal)**, satisfying $`x^m g_m(x^{-1}) = g_m(x)`$:

```math
\begin{aligned}
g_4(x) &= \prod_{k=126}^{129} (x \oplus \alpha^k) = x^4 \oplus \mathtt{0x38}\,x^3 \oplus \mathtt{0xCF}\,x^2 \oplus \mathtt{0x38}\,x \oplus 1, \\
g_6(x) &= \prod_{k=125}^{130} (x \oplus \alpha^k) = x^6 \oplus \mathtt{0x25}\,x^5 \oplus \mathtt{0x6C}\,x^4 \oplus \mathtt{0x8E}\,x^3 \oplus \mathtt{0x6C}\,x^2 \oplus \mathtt{0x25}\,x \oplus 1.
\end{aligned}
```

Ordering active cohort packets from oldest to newest, systematic division updates the $`m`$-parity state $`(R_0, \dots, R_{m-1})`$ via $`f = R_{m-1} \oplus B_s`$:

```math
\text{SR4:}\;\;
\begin{cases}
R'_3 = R_2 \oplus \mathtt{0x38}\,f, \\
R'_2 = R_1 \oplus \mathtt{0xCF}\,f, \\
R'_1 = R_0 \oplus \mathtt{0x38}\,f, \\
R'_0 = f,
\end{cases}
\qquad\qquad
\text{SR6:}\;\;
\begin{cases}
R'_5 = R_4 \oplus \mathtt{0x25}\,f, \;\; R'_4 = R_3 \oplus \mathtt{0x6C}\,f, \\
R'_3 = R_2 \oplus \mathtt{0x8E}\,f, \;\; R'_2 = R_1 \oplus \mathtt{0x6C}\,f, \\
R'_1 = R_0 \oplus \mathtt{0x25}\,f, \;\; R'_0 = f.
\end{cases}
```

Palindromic symmetry cuts distinct constant-multiply products per source byte from $`4 \to 2`$ (`SR4`) and $`6 \to 3`$ (`SR6`). Retiming a `4-Vec` (`256 B`) strip on `AVX-512+GFNI` (`2-Vec` / `64 B` on `AVX2+GFNI`) for `SR4` and a `2-Vec` (`128 B`) strip on `AVX-512+GFNI` (`1-Vec` / `32 B` on `AVX2+GFNI`) for `SR6` in vector registers fuses all $`m`$ parities into a single pass over the active source ring with zero vector register spills and zero encoder coefficient tables, while decoders read the precomputed remainder column $`c_{j, d} = [x^j]\big(x^{m + d} \bmod g_m(x)\big)`$ (`kSrRem`, $`0 \le d \lt 240`$, where all `20,474 / 20,474` `24+4` `SR4` minors and all `593,774 / 593,774` `24+6` `SR6` minors are verified non-singular).

---

## 11.3 Two-Stage Incremental H-First Schur Decoder & Staircase Algebra

The UEP decoder maintains a bounded $`U \times V`$ RREF tableau (`u_cap x v_max`) with virtual row permutation (zero physical payload row swaps) and two priority-aware elimination stages:

1. **Stage 1 (Known Cancellation & Virtual-Pivot Reduction):** Known active sources in $`S_r \cap K`$ cancel in batch SIMD dot-product passes before insertion. Under the default configuration, an all-known repair ($`S_r \subseteq K`$, `n_unk == 0`) takes the zero-unknown early-out and returns `SERVAL_STATUS_DEPENDENT_REPAIR` without evaluating the residual payload; enabling opt-in `SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK` evaluates the known linear combination and rejects any nonzero residual with `SERVAL_STATUS_INCONSISTENT_EQUATION`. When unknowns remain, the residual equation reduces against existing pivot columns; if all unknown coefficients vanish, zero RHS returns `SERVAL_STATUS_DEPENDENT_REPAIR` while nonzero RHS returns `SERVAL_STATUS_INCONSISTENT_EQUATION`.
2. **Stage 2 (Incremental H-First Repivoting & Schur Complement):** When `HIGH`-tier packets and lower-tier (`MID`/`LOW`) packets share mixed equations, pivoting naively on leftmost `HIGH` variables leaves `LOW` nuisance columns inside `HIGH` rows, preventing `HIGH` recovery until every `LOW` packet solves. Instead, Stage 2 pivots **non-`HIGH` columns first** to eliminate `MID`/`LOW` unknowns out of `HIGH` rows; whenever the selected non-`HIGH` nuisance pivot block $`A_{LL}`$ is invertible, the reduced `HIGH`-only rows form the Schur complement

```math
\begin{pmatrix} A_{LL} & A_{LH} \\ A_{HL} & A_{HH} \end{pmatrix}
\begin{pmatrix} X_L \\ X_H \end{pmatrix}
=
\begin{pmatrix} Y_L \\ Y_H \end{pmatrix}
\;\;\Longrightarrow\;\;
\big(A_{HH} \oplus A_{HL} A_{LL}^{-1} A_{LH}\big) X_H = Y_H \oplus A_{HL} A_{LL}^{-1} Y_L.
```

   More generally, incremental RREF pivots on every available non-`HIGH` column first and reduces any rows whose remaining support lies solely inside $`X_H`$; whenever those `HIGH`-only rows produce singletons (or achieve full `HIGH` column rank $`\lvert X_H \rvert`$), `HIGH`-tier keyframes recover immediately via `pop_recovered` even while `LOW`-tier leaf equations remain underdetermined.
3. **Transactional Clash Rollback & Existential Expiration:** Every candidate singleton recovery must pass `validate_and_unpack_tiered_slot` (`1 <= L_s <= 1 + S_max`, valid tier byte $`\tau_s \in \{0, 1, 2\}`$, and exact zero tail padding across all planes). If corrupted unauthenticated wire bytes trigger an inconsistent equation or invalid slot unpack mid-step, transactional rollback restores pivot masks, `piv_is_xor`, and `piv_qsimd` watermarks (evicting poisoned pivots on independent clashes) without corrupting live state. Variables sliding behind $`\mathrm{newest\_seq} - (W + R)`$ are projected out algebraically (`project_expired_vars`) and zero-reference variable slots are reclaimed immediately.

**Full-Support MDS vs. Partial-Support Staircase Minors.** While every full-support square minor of `GF32`, `GF16`, `GF8_NORM_CAUCHY`, and `GF8_SR_COHORT` with distinct field coordinates is unconditionally non-singular, stacking $`k_H`$ zero-padded `H`-only rows $`[C_{r, H} \;\; 0]`$ atop $`e - k_H`$ Full rows $`[C_{r, H} \;\; C_{r, L}]`$ when $`e_H \gt k_H`$ produces a non-Cauchy 2-tier block-staircase matrix. Over $`\mathbb{F}_{2^8}`$, random mixed-tier staircase draws encounter determinant collisions at empirical rate $`\sim 3.8 \times 10^{-4}`$ (`38 / 100,000`, resolved by one extra covering repair), whereas $`\mathbb{F}_{2^{32}}`$ (`2TIER_EGS` / `3TIER_EGS`) suppresses multi-tier staircase determinant collisions heuristically to $`O(2^{-32})`$.

---

## 11.4 16-Byte `CRC-16/CCITT` Wire Header & Support Descriptors

Every `STREAM_UEP` repair packet begins with a self-contained 16-byte little-endian header (`kUepWireHeaderBytes = 16`):

| Bytes | Field | Description |
| :---: | :--- | :--- |
| `0` | `hdr_mode` | High nibble: law family (`0xA0` `GF32`, `0xB0` `GF8` Cauchy / `DEFAULT`, `0xC0` `GF16`, `0xD0` `GF8` SR). Low nibble: bits `1..0` support descriptor (`0 = All`, `1 = Mask64`, `2 = Runs4`, `3 = AnchorMask48`); bits `2` (`0x04`, explicit all-`H` scope) and `3` (`0x08`, non-`H`/fallback scope) are mutually exclusive (`0x00` and `0x0C` rejected fail-closed). |
| `1` | `epoch8` | Low byte of `session_epoch` ($`\mathrm{session\_epoch} \mathbin{\&} \mathtt{0xFF}`$). |
| `2..3` | `q_wire` | Active per-plane byte length (`uint16_t` LE); total packet length equals $`16 + u \cdot q_{\mathrm{wire}}`$. |
| `4..5` | `win_span` | Active causal span $`w_r \in [1, W]`$ covering $`[\mathrm{newest\_seq} - w_r + 1,\, \mathrm{newest\_seq}]`$ (`uint16_t` LE). |
| `6..13` | `mask_or_runs` | 64-bit little-endian canonical support descriptor: `0` for `All`; 64-bit membership bitmap for `Mask64` ($`w_r \le 64`$); up to four `[offset8, len8]` runs for `Runs4`; **`[offset8, span8, bitmap48]`** for `AnchorMask48` (byte `6` = `offset8`, byte `7` = `span8` $`\in \{1, \dots, 48\}`$ with `offset8 + span8 <= win_span`, bytes `8..13` = 48-bit LE `bitmap48` with bits `0` and `span8 - 1` set and all bits $`\ge \mathrm{span8}`$ clear). |
| `14..15` | `crc16` | `CRC-16/CCITT-FALSE` (poly `0x1021`, init `0xFFFF`) over `hdr[0..13]` plus the 28-byte LE context `[effective_coding_law(4B), session_epoch(8B), ord31(8B), newest_seq(8B)]` (where `SERVAL_V2_LAW_DEFAULT` resolves to `SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY = 12`). |

**Verified `AnchorMask48` Wire Example (`GF8_NORM_CAUCHY`, `W = 128`, `session_epoch = 0x42`, `ord31 = 0`, `newest_seq = 79`):** With `win_span = 80` (`0x0050`) and 5 isolated `HIGH` packets at sequences `{40, 42, 44, 46, 48}` (exceeding `Runs4`'s 4-run limit, each carrying 2-byte payload `[seq, 0xA5]`, so $`L_s = 3`$ and $`q_{\mathrm{wire}} = 5`$), the encoder emits `AnchorMask48` with `offset8 = 40` (`0x28`), `span8 = 9` (`0x09`), and `bitmap48 = 0x0155` (bits `{0, 2, 4, 6, 8}`):

```text
b7 42 05 00 50 00  28 09 55 01 00 00 00 00  55 3a  03 00 00 30 a5
│  │  │     │      │  │  └─ bitmap48 LE ─┘  │      └─ 5 B XOR payload (L=3, tier=0, [0x30, 0xA5])
│  │  │     │      │  └─ span8 = 9 (1..48)  └─ crc16 = 0x3A55 LE
│  │  │     │      └─ offset8 = 40 (win_start + 40 = seq 40)
│  │  │     └─ win_span = 80 (0x0050 LE)
│  │  └─ q_wire = 5 (0x0005 LE)
│  └─ epoch8 = 0x42
└─ hdr_mode = 0xB7 (0xB0 GF8 Cauchy | 0x04 all-H | 0x03 AnchorMask48)
```

Binding `coding_law`, full 64-bit `session_epoch`, `ord31`, and `newest_seq` into `crc16` alongside `epoch8` reduces accidental cross-session header acceptance under random nonces to $`2^{-24} \approx 5.96 \times 10^{-8}`$, while RREF consistency and planar length/tier/padding checks reject stale support mismatches (`0` corrupted deliveries across `6,000,030` unconditional and `22,500` forced-CRC-collision trials). On untrusted public links, pair Serval with cryptographic transport authentication (`SRTP`, `DTLS 1.3`, or `QUIC` AEAD).

**Ordinal Periodicity, Context-Local `GF8` Tracking & Scheduling-Hint Directives.** Three wire-contract invariants govern `repair_ord` across `STREAM_UEP` laws: (i) in `UEP_GF16_CAUCHY`, `ord14 = (ord31 & 0x7FFF) >> 1` with low-bit parity separation gives a deterministic **`32,768`-ordinal Cauchy row period** $`x(r + 32768) = x(r)`$ at fixed `session_epoch` (whereas `GF32` laws use the full $`31`$-bit domain), so callers emitting independent equations on an unchanged support should keep active `GF16` ordinals within a `32,768`-wide stride; (ii) `GF8` duplicate-row tracking (`15` Cauchy labels or `4`/`6` SR cohort rows) is scoped to the most recent `(newest_seq, hdr_mode, win_span, mask_or_runs)` context (`A -> B -> A` support transitions reset the single-context mask cleanly); and (iii) packed `repair_ord` bits `31..63` (`directive`, `custom_span`, `qwire_cap`) act strictly as **encoder-side scheduling hints** (with automatic non-empty support fallback), while `crc16` binds the canonical low `31`-bit `ord31` and encoded support descriptor.

---

## 11.5 Chronological Cumulative Wire-Budget Law for Interactive Video

When pairing streaming UEP with selective feedback (`RTCP NACK` retransmissions and reference-frame `RTCP PLI` recovery) under a target overhead cap $`\rho_{\max}`$ (such as $`\rho_{\max} = 1.25\times`$), post-hoc average bitrate accounting can mask backdated control traffic. A causal live-media sender instead enforces a **strictly monotonic chronological cumulative prefix budget** across every wall-clock event $`t_1 \le t_2 \le \dots \le t_k`$:

```math
\forall k \ge 1:\qquad t_k \ge t_{k-1} \quad\text{and}\quad W(t_k) \le \rho_{\max}\, M(t_k) \quad \big(4\, W(t_k) \le 5\, M(t_k) \text{ at } \rho_{\max} = 1.25\big),
```

where $`M(t_k)`$ is cumulative mandatory source media bytes released up to $`t_k`$ and $`W(t_k)`$ is cumulative total wire bytes (mandatory media + UEP parity + paid `RTCP NACK`s + paid retransmissions + paid `RTCP PLI`s) admitted up to $`t_k`$. Any optional parity or retransmission event that would violate $`W(t_k) + \Delta w \le \rho_{\max}\, M(t_k)`$ at its true causal emission timestamp $`t_k`$ is skipped deterministically, preventing backdated admissions and guaranteeing the overhead cap on every cumulative prefix $`[0, t_k]`$. Because accumulated unused allowance $`\rho_{\max}\, M(t_k) - W(t_k)`$ may be spent during a later keyframe or burst, applications requiring a strict instantaneous short-interval rate ceiling should pair this cumulative budget with a standard leaky-bucket pacer.

---

[← Ch. 10: Serval v2 Lean 4 Proofs](10-serval-v2-formal-proofs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md)
