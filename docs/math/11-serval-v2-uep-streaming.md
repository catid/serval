# Chapter 3: Multi-Tier Variable-Length Priority Streaming & Lossless Tail Promotion

[← Ch. 2: Rolling `R4`, Cauchy Overflow, `M2-DEC` & Tiny `T32`](09-serval-v2-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4: Lean 4 Formalization (`29` Theorems) →](10-serval-v2-formal-proofs.md)

> [!NOTE]
> **What you'll learn in this chapter:** How Serval's priority streaming regime (`SERVAL_MODE_PRIORITY` / `PRIORITY_8` / `PRIORITY_16`, $`16 \le W \le 256`$, $`1 \le S_{\max} \le 16{,}383`$) protects variable-length live video and audio without padding — combining unpadded planar watermarks, 3-turn nested Expanding-Generator-Submatrix (EGS) priority equations, Row-0-XOR `64 x 192` ($`W \le 128`$) and `15 x 240` ($`129 \le W \le 224`$) $`\mathbb{F}_{2^8}`$ normalized Cauchy, $`\mathbb{F}_{2^{16}}`$ Cauchy ($`W \le 256`$), automatic lossless $`\mathbb{F}_{2^8} \to \mathbb{F}_{2^{32}}`$ tail promotion, exact two-stage H-first Schur RREF decoding, self-describing `20`-byte `CRC-16/CCITT`-protected framing, and strict chronological wire-budget accounting (including RTCP NACK and PLI control traffic).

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

1. **Adaptive `64 x 192` ($`16 \le W \le 128`$) and `15 x 240` ($`129 \le W \le 224`$) Row-0-XOR Normalized Cauchy over `GF(2^8)` (`0x11D`):** In `SERVAL_MODE_PRIORITY_8` (valid for $`16 \le W \le 224`$ subject to receiver capacity validation $`W + 2Q \le 240`$), the $`\mathbb{F}_{2^8}`$ coordinate partition `(R_max, C_mod, X_0)` is determined **solely by $`W`$** (independent of $`Q`$):
   - **Wide-row split (`64 x 192`, when $`16 \le W \le 128`$):** `NormCauchy64x192Table` assigns **`64` repair row coordinates** $`X_m = \mathtt{0xC0} + m`$ ($`m \in \{0 \dots 63\}`$, `0xC0..0xFF`) and `192` source column coordinates $`Y_s = s \bmod 192 \in \{\mathtt{0x00} \dots \mathtt{0xBF}\}`$, allowing full 64-repair keyframe bursts to stay entirely in single-plane $`\mathbb{F}_{2^8}`$ without promoting to $`\mathbb{F}_{2^{32}}`$.
   - **Wide-window split (`15 x 240`, when $`129 \le W \le 224`$):** `NormCauchy15x240Table` assigns **`15` repair row coordinates** $`X_m = \mathtt{0xF0} + m`$ ($`m \in \{0 \dots 14\}`$, `0xF0..0xFE`) and `240` source column coordinates $`Y_s = s \bmod 240 \in \{\mathtt{0x00} \dots \mathtt{0xEF}\}`$.

   Normalizing standard Cauchy entries $`(X_m \oplus Y_s)^{-1}`$ by row `0` makes **every row `0` (`m = 0`) coefficient identically `1` (pure `VPXORQ` / `VEORQ` with zero multiplications)**. Automatic emission tracks each label's last exclusive endpoint $`E_{\mathrm{last},m}`$ together with exact least-recently-emitted (`LRU`) order across all $`R_{\max}`$ labels (`0..63` for $`W \le 128`$, `0..14` for $`129 \le W \le 224`$): if `endpoint_gf8_used` has exhausted all $`R_{\max}`$ labels — or exhausted all $`R_{\max} - 1`$ non-zero labels while row `0` overlaps an earlier row-`0` window ($`w_{\mathrm{start}} \lt E_{\mathrm{last},0}`$) — emission promotes directly to $`\mathbb{F}_{2^{32}}`$. Otherwise, multi-tier windows strictly disjoint from all prior row-`0` emissions ($`w_{\mathrm{start}} \ge E_{\mathrm{last},0}`$) take row `0` immediately, and all other requests select the least-recently-emitted unused label that is strictly disjoint from its prior window (deferring row `0` on `HIGH`-only requests while a disjoint non-zero label remains), falling back to the globally least-recently-emitted unused label across `0..(R_max - 1)` when every unused label overlaps a prior window so any contiguous run of $`k \le R_{\max}`$ mutually overlapping automatic GF8 repairs receives $`k`$ pairwise-distinct labels (or promotes to $`\mathbb{F}_{2^{32}}`$):

```math
C^{\mathrm{norm}}_{0, s} = 1, \qquad
C^{\mathrm{norm}}_{m, s} = \frac{X_0 \oplus Y_s}{(X_0 + m) \oplus Y_s} \in \mathbb{F}_{2^8}^\times \quad (0 \le m \lt R_{\max},\; Y_s = s \bmod C_{\mathrm{mod}}).
```

   *(Research attribution: During priority codec development, self-reciprocal cyclic Reed–Solomon generator recurrences `SR4`/`SR6` based on correspondence with **Jeff Reid** were also evaluated in our multi-ISA shootout; Row-0-XOR normalized Cauchy + H-first Schur was selected as the unified runtime law because it pairs single-plane `GF(2^8)` speed — `13.00–13.91 GB/s` `1T` mean (`13.08–14.02 GB/s` median), `198.7 GB/s` mean / `204.1 GB/s` median `16`-stream warm on `16` cores — with descriptor-encoded non-contiguous `HIGH`-subset support.)*
2. **Order-Symmetric Mixed-Scope Protection & Lossless `GF(2^8) -> GF(2^32)` Promotion ([Ch. 4 §4.5](10-serval-v2-formal-proofs.md#45-pillar-5--sharp-width-128-byte-priority-code-involution-optimality--promoted-scoped-gf232-tail-3-theorems)):** On 2-scope (`1` narrower + `2` wider) cohorts with $`w_r \le 48, h \le 16, W \le 128`$, the 3rd repair selects a collision-free $`\mathbb{F}_{2^8}`$ label via the exact linear quotient $`P(b)/(b \oplus a_2)`$ over `0x11D` (eliminating `100%` of $`3 \times 3`$ mixed-scope singularities in single-plane `GF(2^8)`). Whenever a caller requests `SERVAL_TAIL`, exhausts all $`R_{\max}`$ (`64` or `15`) `GF(2^8)` row labels, or emits any other mixed-scope 3rd/4th+ repair across all 15 mixed-scope permutations (preserving target tier scope to cure `100%` of mixed-scope byte-Cauchy singular triples via $`\deg P_w \le 3 \lt 4`$), `emit_promoted_gf32_striped` invokes `fused_dot_1dst_gf8_slots_to_gf32` (single-pass register-deinterleaved `stream_uep_gf8_to_gf32_dot_1dst_avx512_gfni` on `AVX-512+GFNI`, or `256 B` `stream_deinterleave4_*` strips + `fused_dot_1dst_gf32` on other ISAs) to emit up to `65,536` `0xA0`-family $`\mathbb{F}_{2^{32}}`$ Cauchy frames per endpoint (`SERVAL_EXHAUSTED` on the `65,537`th). On receipt of a `0xA0`-family frame, `UepDecoder` promotes active pivot rows in place (`promoted_to_gf32 = true`) while keeping its source ring in 1-byte `GF(2^8)` (`0` ring-slot conversions, `O(1)` auto-demotion back to `GF(2^8)` once active pivots/unknowns drain).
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
| `0` | `hdr_mode` | High nibble: wire field (`0xA0` = `GF(2^32)`, `0xB0` = `GF(2^8)` NormCauchy, `0xC0` = `GF(2^16)`). Low nibble: support format (`0` = `All`, `1` = `Mask64`, `2` = `Runs4`, `3` = `AnchorMask48`) plus **exactly one** scope bit (`0x04` = `ExplicitHOnly` or `0x08` = `FallbackNonH`). |
| `1` | `epoch_lo8` | Low 8 bits of `params.epoch` (`session_epoch`), rejecting cross-epoch stale packets before matrix touch. |
| `2..3` | `wire_qwire` (`LE16`) | Active per-plane payload length $`q_{\mathrm{wire}}`$ (`total_wire = 20 + u * wire_qwire`). |
| `4..5` | `avail_span` (`LE16`) | Covered causal window span $`w_r \in [1, 256]`$. |
| `6..13` | `support_desc` (`LE64`) | Compact active-support bitmask/run descriptor (`All`, `Mask64`, `Runs4`, or `AnchorMask48`) so encoder and decoder agree bit-for-bit on $`S_r \subseteq I_r`$ even when intermediate source packets were dropped. |
| `14..15` | `crc16_le` (`LE16`) | `CRC-16/CCITT` over the 34-byte transcript $`\text{header}[0..13] \Vert \mathrm{LE32}(\mathrm{ord16}) \Vert \mathrm{LE64}(\mathrm{session\_epoch}) \Vert \mathrm{LE64}(\mathrm{end} - 1)`$. |
| `16..17` | `ord16` (`LE16`) | Repair ordinal (`0..63` for `64 x 192` `GF(2^8)` NormCauchy at $`W \le 128`$, `0..14` for `15 x 240` at $`129 \le W \le 224`$, `0..32767` for `GF(2^16)`, `0..65535` for promoted `GF(2^32)`). |
| `18..19` | `end_lo16` (`LE16`) | Self-describing low 16 bits of exclusive endpoint $`E_r = \mathrm{newest\_seq} + 1`$ (unwrapped against the decoder's 64-bit causal frontier and verified inside `crc16_le`). Short/oversized buffers return `SERVAL_SIZE`; CRC, epoch, mode, or ordinal mismatches return `SERVAL_INCONSISTENT`. |

---

## 3.5 Chronological Cumulative Wire-Budget Law for Live Video

In live video trace simulations ([BENCHMARKS.md §5.1](../../BENCHMARKS.md#51-1080p60-3-layer-live-video-playout-under-strict-125x-chronological-wire-cap)), every codec arm is constrained at every frame emission instant $`t`$ by the chronological wire budget

```math
B_{\mathrm{wire}}(t) = B_{\mathrm{src}}(t) + B_{\mathrm{rep}}(t) + B_{\mathrm{rtcp\_nack}}(t) + B_{\mathrm{rtcp\_pli}}(t) + B_{\mathrm{retx}}(t) \;\le\; (1 + \rho_{\mathrm{fec}}) \sum_{i \le t} L_{\mathrm{media}}(i),
```

charging every systematic framing byte, priority repair header byte (`20 B` in the current unified runtime; `16 B` in the historical `483d87d95b01` trace-shootout build, where `E11_R4_GF8_M1_Schur_Champion` evaluated `GF(2^8)` normalized Cauchy + Schur RREF and `E11_R4_Unified_Champion` evaluated `GF(2^32)` 3-tier EGS Cauchy, plus simulator repair framing), `16`-byte reverse-path RTCP `NACK` packet ($`B_{\mathrm{rtcp\_nack}}(t)`$), `16`-byte reverse-path RTCP `PLI` keyframe-recovery request ($`B_{\mathrm{rtcp\_pli}}(t)`$), and `NACK` retransmission packet against the same $`1 + \rho_{\mathrm{fec}} = 1.25\times`$ ceiling (`0` chronological overshoots across all `197` summary rows).

---

[← Ch. 2: Rolling `R4`, Cauchy Overflow, `M2-DEC` & Tiny `T32`](09-serval-v2-streaming.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 4: Lean 4 Formalization (`29` Theorems) →](10-serval-v2-formal-proofs.md)
