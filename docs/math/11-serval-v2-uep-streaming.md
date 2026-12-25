# Chapter 3: Multi-Tier Variable-Length Priority Streaming & Lossless Tail Promotion

[← Ch. 2: Tiered CRT + Odd Moments, Cauchy Overflow, `M2-DEC` & Tiny `T32`](09-serval-v2-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4: Lean 4 Formalization (`29` Theorems) →](10-serval-v2-formal-proofs.md)

> [!NOTE]
> **What you'll learn in this chapter:** How Serval's priority streaming regime (`SERVAL_MODE_PRIORITY` / `PRIORITY_8` / `PRIORITY_16`, $`16 \le W \le 256`$, $`1 \le S_{\max} \le 16{,}383`$) protects variable-length live video and audio without padding — combining unpadded planar watermarks, 3-turn nested Expanding-Generator-Submatrix (EGS) priority equations, Lean-proven `PriorityWidth128` ($`W \le 128`$: Row-0-XOR `64`-row projective Cauchy + `{1, z, z^2}` subgroup-coset priority banks + `0xAC` $`\mathbb{F}_{2^{16}}`$-subfield 4th mixed-scope row) and `15 x 240` ($`129 \le W \le 224`$) Row-0-XOR $`\mathbb{F}_{2^8}`$ normalized Cauchy, $`\mathbb{F}_{2^{16}}`$ Cauchy ($`W \le 256`$), automatic lossless $`\mathbb{F}_{2^8} \to \mathbb{F}_{2^{32}}`$ Cauchy promotion, exact two-stage H-first Schur RREF decoding, self-describing `20`-byte `CRC-16/CCITT`-protected framing, and strict chronological wire-budget accounting (including RTCP NACK and PLI control traffic).

---

## 3.1 Unpadded Planar Variable-Length Slots & Nested Priority Equations

Live video bitstreams (`H.264/AVC`, `H.265/HEVC`, `AV1`) emit variable-length packets (`1..1,400 B`) across unequal dependency tiers: causal base-layer keyframes and headers (`SERVAL_HIGH`, $`\tau = 0`$), temporal mid-layer references (`SERVAL_MED`, $`\tau = 1`$), and discardable leaf frames (`SERVAL_LOW`, $`\tau = 2`$).

1. **Zero-Padding Variable-Length Planar Slots:** Each source packet $`s`$ of length $`0 \le \ell_s \le S_{\max} \le 16{,}383`$ and tier $`\tau_s \in \{0, 1, 2\}`$ stores a 2-byte little-endian logical length $`L_s = 1 + \ell_s`$ followed by $`\tau_s`$ and payload $`D_s`$:

```math
B_s = \big[L_{s,\mathrm{lo}},\; L_{s,\mathrm{hi}},\; \tau_s,\; D_s[0 \dots \ell_s - 1]\big], \qquad \lvert B_s \rvert = 2 + L_s = 3 + \ell_s,
```

   distributed across $`u \in \{1, 2, 4\}`$ tower planes ($`u = 1`$ for $`\mathbb{F}_{2^8}`$, $`u = 2`$ for $`\mathbb{F}_{2^{16}}`$, $`u = 4`$ for $`\mathbb{F}_{2^{32}}`$ in plane order $`[p_0, p_2, p_1, p_3]`$). On slot reuse, `uep_stream.cpp` zeroes through $`\max(q_{\mathrm{simd}}^{\mathrm{cur}}, q_{\mathrm{simd}}^{\mathrm{prev}})`$ so stale trailing bytes never leak across variable-length packets. A repair covering wire-encoded support $`S_r \subseteq I_r`$ transmits only the active per-plane watermark (`max_qwire` in `GF(2^8)`):

```math
q_{\mathrm{wire}}(S_r) = \left\lceil \frac{2 + \max_{s \in S_r} L_s}{u} \right\rceil, \qquad \text{wire bytes} = 20 + u \cdot q_{\mathrm{wire}}(S_r),
```

   eliminating trailing MTU padding on short packets while clamping multi-plane SIMD loops to 64-byte multiples $`q_{\mathrm{simd}} = \min(P,\, 64 \lceil q_{\mathrm{wire}} / 64 \rceil)`$.
2. **Nested Expanding-Generator-Submatrix (EGS) Scopes & Support Encoding:** Within causal window $`I_r = [\max(0, E_r - w_r), E_r)`$ ($`1 \le w_r \le W`$), eligible packets form nested subsets $`I_r^{(0)} \subseteq I_r^{(0,1)} \subseteq I_r`$ where $`I_r^{(0)} = \{s \in I_r : \tau_s = 0\}`$ (`SERVAL_HIGH`) and $`I_r^{(0,1)} = \{s \in I_r : \tau_s \le 1\}`$ (`SERVAL_HIGH + SERVAL_MED`). When the eligible subset spans $`w_r \gt 64`$ and is not all-ones (`All`), subsets with at most `4` contiguous runs encode losslessly via `Runs4` and subsets spanning at most `48` positions encode losslessly via `AnchorMask48`; whenever a `> 4`-run subset also spans `> 48` positions (e.g., `64` alternating `SERVAL_HIGH` packets across $`W = 128`$) and all window slots satisfy length eligibility, `uep_encoder_emit_core` escalates `SERVAL_NORMAL` requests (`allow_tier_fallback == true`) cleanly to `All` (`FallbackNonH = 0x08`) so zero older `HIGH`/`MED` positions are ever silently truncated, while explicit `SERVAL_HIGH_ONLY` / `SERVAL_HIGH_MED` requests (or `max_source_bytes`-filtered windows) preserve strict tier/byte scoping via the denser trailing `AnchorMask48` vs. `Runs4` descriptor. Through `serval_request_t` (`scope`, optional `span`, optional `max_source_bytes`), callers emit:
   - `SERVAL_NORMAL`: during ordinary non-tail operation, cycles across **3 turns** (`HIGH` $`\to`$ `HIGH+MED` $`\to`$ `ALL`) on successful emissions with empty-tier fallback (overriding to `ALL` whenever `tail_mode` is latched or the current endpoint's `GF(2^8)` row budget (`64` rows for $`W \le 128`$, `15` rows for $`129 \le W \le 224`$) is exhausted).
   - `SERVAL_HIGH_ONLY`, `SERVAL_HIGH_MED`, `SERVAL_ALL`: explicitly targets tier subset $`\tau_s = 0`$, $`\tau_s \le 1`$, or $`\tau_s \le 2`$ (returning `SERVAL_EMPTY` without fallback if an explicitly requested `SERVAL_HIGH_ONLY` or `SERVAL_HIGH_MED` subset is empty).
   - `SERVAL_TAIL`: on the `GF(2^8)` priority path (`SERVAL_MODE_PRIORITY_8`), promotes immediately to $`\mathbb{F}_{2^{32}}`$ Cauchy equations (`65,536` promoted ordinals `0..65535` per endpoint before `SERVAL_EXHAUSTED`) and latches promoted emission until the next successful `add_source`; on the `GF(2^16)` path (`SERVAL_MODE_PRIORITY_16`, auto-selected by `SERVAL_MODE_PRIORITY` for $`177 \le W \le 256`$), emits $`\mathbb{F}_{2^{16}}`$ Cauchy equations directly (`32,768` ordinals per endpoint).

---

## 3.2 Finite-Field Generator Families & Lossless `GF(2^8) -> GF(2^32)` Promotion

`serval_c.cpp` resolves the peer-shared priority field solely from `(mode, window_packets)` (`SERVAL_MODE_PRIORITY` selects `SERVAL_MODE_PRIORITY_8` for $`16 \le W \le 176`$ and `SERVAL_MODE_PRIORITY_16` for $`177 \le W \le 256`$), while validating receiver-local deferred capacity $`Q = \text{effective\_pending\_repairs}`$ (default `0`) separately:

1. **Lean-Proven `PriorityWidth128` ($`16 \le W \le 128`$) and `15 x 240` ($`129 \le W \le 224`$) Row-0-XOR `GF(2^8)` (`0x11D`) Families:** In `SERVAL_MODE_PRIORITY_8` (valid for $`16 \le W \le 224`$ subject to receiver capacity validation $`W + 2Q \le 240`$), the $`\mathbb{F}_{2^8}`$ generator family is determined **solely by $`W`$** (independent of $`Q`$):
   - **Sharp width-`128` subgroup-coset + projective Cauchy split (`PriorityWidth128Table`, when $`16 \le W \le 128`$):** Source sequence numbers map into the 7-dimensional additive subgroup $`H = \{0, \dots, 127\} \subset \mathbb{F}_{2^8}`$ ($`y_s = s \bmod 128 \in H`$). Labels `0..63` form a **64-row projective Cauchy MDS basis** over $`H`$ with **row `0` identically `1`** (pure `VPXORQ`/`VEORQ`) and rows `1..63` given by $`c_r(y) = ((191 + r) \oplus y)^{-1}`$ (`poles 192..254` outside $`H`$, keeping 64-repair full-scope bursts in single-plane $`\mathbb{F}_{2^8}`$). Label `64` completes Primary Priority Bank `B0 = {0: 1, 1: z_0, 64: z_0^2}` ($`z_{0,y} = (192 \oplus y)^{-1}`$, coset shift $`\tau_0 = 192 \notin H`$), while labels `65..73` provide three shifted banks `B1..B3 = {z_b, z_b^2, z_b^3}` at poles `255, 128, 129` outside $`H`$ for overlapping causal sub-windows.
   - **Wide-window split (`15 x 240`, when $`129 \le W \le 224`$):** `NormCauchy15x240Table` assigns **`15` Row-0-XOR normalized Cauchy rows** $`C^{\mathrm{norm}}_{0, s} = 1`$, $`C^{\mathrm{norm}}_{m, s} = (\mathtt{0xF0} \oplus Y_s) / ((\mathtt{0xF0} + m) \oplus Y_s)`$ ($`m \in \{0 \dots 14\}`$, $`Y_s = s \bmod 240`$). Automatic emission tracks each label's last exclusive endpoint $`E_{\mathrm{last},m}`$ and exact `LRU` order across the `64` (`W <= 128`) or `15` (`129 <= W <= 224`) Cauchy rows (with an $`O(1)`$ `MRU-1..3` fastpath), assigning row `0` immediately whenever a multi-tier window is disjoint from prior row-`0` windows:

```math
c_0(y) = 1, \quad c_r(y) = ((191 + r) \oplus y)^{-1} \; (1 \le r \le 63), \quad c_{64}(y) = (192 \oplus y)^{-2} \quad (y \in H = \{0,\dots,127\}).
```

   *(Research attribution: During priority codec development, self-reciprocal cyclic Reed–Solomon generator recurrences `SR4`/`SR6` based on correspondence with **Jeff Reid** were also evaluated in our multi-ISA shootout; Row-0-XOR normalized Cauchy + H-first Schur was selected as the unified runtime law because it pairs single-plane `GF(2^8)` speed — `13.00–13.91 GB/s` `1T` mean (`13.08–14.02 GB/s` median), `198.7 GB/s` mean / `204.1 GB/s` median `16`-stream warm on `16` cores — with descriptor-encoded non-contiguous `HIGH`-subset support.)*
2. **Zero-Singularity Mixed-Scope `PriorityWidth128` Banks, `0xAC` `GF(2^16)`-Subfield 4th Row & Lossless `GF(2^32)` Promotion ([Ch. 4 §4.4](10-serval-v2-formal-proofs.md#44-pillar-4--sharp-width-128-byte-priority-code-involution-optimality--promoted-scoped-gf232-tail-3-theorems)):** At $`W \le 128`$, any 2-scope (`2 ALL + 1 SCOPED` in any arrival order) cohort draws its two wide `ALL` rows from $`\{l_{\mathrm{all0}}, l_{\mathrm{mid}}\} = \{1, z_0\}`$ and its narrow `SCOPED` row from $`l_{\mathrm{top}} = z_0^2`$ in Bank `B0` (`{0, 1, 64}`) — or from the first disjoint shifted bank `B1..B3` (`65..73`, column-scaled by $`z_b \ne 0`$) when `B0` overlaps an earlier window. Assigning `SCOPED` strictly to $`l_{\mathrm{top}}`$ reduces every `2 ALL + 1 SCOPED` $`3 \times 3`$ determinant on distinct $`y_0, y_1, y_2 \in H`$ to $`(z_0 \oplus z_1) z_0 z_1 z_2 (z_0^{-1} \oplus z_1^{-1} \oplus z_2^{-1})`$ with $`z_0^{-1} \oplus z_1^{-1} \oplus z_2^{-1} = 192 \oplus y_0 \oplus y_1 \oplus y_2 \notin H`$, guaranteeing **`0 / 341,376` singular Hall-admissible minors across all $`2^{128}`$ dynamic priority masks** in single-plane `GF(2^8)` (whereas masking $`z`$ or $`1`$ fails on $`H`$; see **[code_details.md §5.2](../../code_details.md#52-complete-step-by-step-prioritywidth128-subgroup-coset-derivation-w--128)**). A 4th `ALL` repair on that cohort emits a `0xAC..0xAF` frame (`wire_family = 0xA0`, tier bits `0x0C`, `ord16 = b in 0..3`) in the 2-plane subfield $`\mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ ($`c_{\mathrm{sub16}}(0, y) = z_{0,y}^2 + z_{0,y}^3 u`$; $`c_{\mathrm{sub16}}(b, y) = z_{b,y}^3 + z_{b,y}^4 u`$ for $`b \in \{1, 2, 3\}`$): because source bytes $`w_j \in \mathbb{F}_{2^8}`$ satisfy $`\sum (z_j^2 + u z_j^3) w_j = 0 \iff \sum z_j^2 w_j = 0 \land \sum z_j^3 w_j = 0`$, one `2`-plane repair (`2` byte-muls/B instead of `9`) cures `100%` of `4 x 4` 2-scope single-bank rank drops. Whenever a caller requests `SERVAL_TAIL`, exhausts the `GF(2^8)` row budget, emits a 3rd+ mixed-scope repair at $`129 \le W \le 224`$ (where `PriorityWidth128.lean` proves 3-row byte impossibility $`n \le 128`$), or emits a 5th+ / multi-tier (`HO + HM + ALL`) / overlapping-incompatible narrow-tier repair at $`W \le 128`$, `emit_promoted_gf32_striped` invokes single-pass `stream_uep_gf8_to_gf32_dot_1dst_*` across all 10 ISA leaves to emit up to `65,536` `0xA4..0xAB` $`\mathbb{F}_{2^{32}}`$ Cauchy frames per endpoint (`UepDecoder` promotes active pivot rows in place while keeping its source ring in 1-byte `GF(2^8)` and auto-demotes in `O(1)` when idle).
3. **Cauchy over `GF(2^16)` (`SERVAL_MODE_PRIORITY_16`, auto for $`177 \le W \le 256`$):** Uses disjoint 15-bit repair coordinates (`bit 15 == 1`, `32,768` emissions per endpoint before `SERVAL_EXHAUSTED`) and injective 15-bit source coordinates (`bit 15 == 0`) over $`\mathbb{F}_{2^{16}}`$, reaching `209.3 GB/s` median (`203.4 GB/s` mean) across `16` warm streams on `16` cores.

---

## 3.3 Two-Stage Incremental H-First Schur RREF Decoder

Let $`X_I = X_H \sqcup X_{ML}`$ partition active window unknowns into missing `SERVAL_HIGH` packets $`X_H`$ and missing `SERVAL_MED`/`SERVAL_LOW` packets $`X_{ML}`$ (at runtime, `UepDecoder` infers `var_is_h` conservatively from received `ExplicitHOnly` / `FallbackNonH` scoped frames, while any isolated 1-unknown repair can also solve its packet directly). Viewed under a conceptual column reordering placing `HIGH`-classified unknowns ahead of remaining unknowns, `UepDecoder` maintains a **two-stage Schur RREF system**:

```math
\begin{pmatrix}
I_{r_1} & F_{HH} & 0 \\
0 & S_{H,\,ML} & G_{ML}
\end{pmatrix}
\begin{pmatrix}
X_{H,\mathrm{piv}} \\
X_{H,\mathrm{free}} \\
X_{ML}
\end{pmatrix}
=
\begin{pmatrix}
R_1 \\
R_2
\end{pmatrix}.
```

1. **Stage Assignment & Stage-1-First Singleton Harvest (`piv_nnz == 1`):** Newly reduced equations supported solely on $`X_H`$ enter Stage 1 (`piv_stage == 1`, pivoting on an $`X_H`$ variable), while equations retaining nonzero $`X_{ML}`$ coefficients enter Stage 2 (`piv_stage == 2`). Harvest passes scan Stage-1 rows before Stage-2 rows and decode any singleton row (`piv_nnz == 1`), queuing it for `pop_recovered` whenever delivery-queue capacity and ring-pin checks allow (or setting `pending_harvest` / returning `SERVAL_DRAIN` until the caller drains queued packets) — even while $`X_{ML}`$ remains underdetermined.
2. **Conditional Repivoting, Schur Elimination & Exact Sufficiency:** When an incoming `HIGH`-scoped equation collides with an existing Stage-2 row pivoted on a `HIGH` variable, `UepDecoder` conditionally repivots that Stage-2 row onto an unpivoted non-`HIGH` column if one remains, or relabels it to `piv_stage == 1` once its non-`HIGH` tail is empty (and demotes a Stage-1 row to Stage 2 if a newly discovered non-`HIGH` unknown enters). Writing a consistent received linear system over true active unknowns $`X_H \sqcup X_{ML}`$ as $`G_H X_H \oplus G_{ML} X_{ML} = Y`$, $`X_H`$ is **algebraically uniquely determined** **if and only if**

```math
\mathrm{rank}\big([G_H \;\mid\; G_{ML}]\big) - \mathrm{rank}(G_{ML}) \;=\; \lvert X_H \rvert,
```

equivalently when the `HIGH`-only constraints together with mixed equations whose $`X_{ML}`$ columns eliminate to zero span all $`\lvert X_H \rvert`$ missing `SERVAL_HIGH` coordinates (rows retaining unresolved non-zero $`X_{ML}`$ support cannot uniquely determine $`X_H`$ until $`G_{ML}`$ supplies enough rank to cancel them; at runtime, Stage-1 singleton harvest queues solved packets once scoped evidence classifies `var_is_h` and delivery-queue / ring-pin capacity permits).

---

## 3.4 20-Byte `CRC-16/CCITT`-Protected Support Header

Every priority repair frame begins with a self-describing **20-byte header** (`kUepWireHeaderBytes = 20`) protected by `CRC-16/CCITT` (`poly = 0x1021, init = 0xFFFF`):

| Byte Offset | Field | Meaning |
| :---: | :--- | :--- |
| `0` | `hdr_mode` | High nibble: wire field (`0xA0` = `GF(2^32)` / `0xAC` subfield, `0xB0` = `GF(2^8)` `PriorityWidth128`/NormCauchy, `0xC0` = `GF(2^16)`). Low nibble: support format (`0..3`) plus scope bits (`0x04` = `ExplicitHOnly`, `0x08` = `FallbackNonH`; `0x0C` selects the 2-plane `GF(2^16)`-subfield promoted 4th row `0xAC..0xAF` exclusively when `wire_family == 0xA0, W <= 128, ord16 < 4`). |
| `1` | `epoch_lo8` | Low 8 bits of `params.epoch` (`session_epoch`), rejecting cross-epoch stale packets before matrix touch. |
| `2..3` | `wire_qwire` (`LE16`) | Active per-plane payload length $`q_{\mathrm{wire}}`$ (`total_wire = 20 + u * wire_qwire`). |
| `4..5` | `avail_span` (`LE16`) | Covered causal window span $`w_r \in [1, 256]`$. |
| `6..13` | `support_desc` (`LE64`) | Compact active-support bitmask/run descriptor (`All`, `Mask64`, `Runs4`, or `AnchorMask48`) so encoder and decoder agree bit-for-bit on $`S_r \subseteq I_r`$ even when intermediate source packets were dropped. |
| `14..15` | `crc16_le` (`LE16`) | `CRC-16/CCITT` over the 34-byte transcript $`\text{header}[0..13] \Vert \mathrm{LE32}(\mathrm{ord16}) \Vert \mathrm{LE64}(\mathrm{session\_epoch}) \Vert \mathrm{LE64}(\mathrm{end} - 1)`$. |
| `16..17` | `ord16` (`LE16`) | Repair ordinal (`0..73` for `PriorityWidth128` `GF(2^8)` at $`W \le 128`$, `0..3` bank index for `0xAC..0xAF` `GF(2^16)`-subfield 4th row at $`W \le 128`$, `0..14` for `15 x 240` at $`129 \le W \le 224`$, `0..32767` for `GF(2^16)`, `0..65535` for promoted `GF(2^32)`). |
| `18..19` | `end_lo16` (`LE16`) | Self-describing low 16 bits of exclusive endpoint $`E_r = \mathrm{newest\_seq} + 1`$ (unwrapped against the decoder's 64-bit causal frontier and verified inside `crc16_le`). Short/oversized buffers return `SERVAL_SIZE`; CRC, epoch, mode, or ordinal mismatches return `SERVAL_INCONSISTENT`. |

---

## 3.5 Chronological Cumulative Wire-Budget Law for Live Video

In live video trace simulations ([BENCHMARKS.md §5.1](../../BENCHMARKS.md#51-1080p60-3-layer-live-video-playout-under-strict-125x-chronological-wire-cap)), every codec arm is constrained at every frame emission instant $`t`$ by the chronological wire budget

```math
B_{\mathrm{wire}}(t) = B_{\mathrm{src}}(t) + B_{\mathrm{rep}}(t) + B_{\mathrm{rtcp\_nack}}(t) + B_{\mathrm{rtcp\_pli}}(t) + B_{\mathrm{retx}}(t) \;\le\; (1 + \rho_{\mathrm{fec}}) \sum_{i \le t} L_{\mathrm{media}}(i),
```

charging every systematic framing byte, priority repair header byte (`20 B` `kUepWireHeaderBytes` in the unified runtime; `16 B` in the committed trace-evaluation CSV artifact, plus simulator framing), `16`-byte reverse-path RTCP `NACK` packet ($`B_{\mathrm{rtcp\_nack}}(t)`$), `16`-byte reverse-path RTCP `PLI` keyframe-recovery request ($`B_{\mathrm{rtcp\_pli}}(t)`$), and `NACK` retransmission packet against the same $`1 + \rho_{\mathrm{fec}} = 1.25\times`$ ceiling (`0` chronological overshoots across all `197` summary rows).

---

[← Ch. 2: Tiered CRT + Odd Moments, Cauchy Overflow, `M2-DEC` & Tiny `T32`](09-serval-v2-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4: Lean 4 Formalization (`29` Theorems) →](10-serval-v2-formal-proofs.md)
