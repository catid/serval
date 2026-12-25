# Chapter 5: Empirical Calibration, Algebraic Limits & Primary Literature

[← Ch. 4: Lean 4 Formalization (`29` Theorems)](10-serval-v2-formal-proofs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md)

> [!NOTE]
> **What you'll learn in this chapter:** The Threadripper 9980X (Zen 5) calibration experiments and optimization ledger behind Serval's unified streaming kernels, the fundamental algebraic and information-theoretic limits governing causal sliding-window erasure coding (formalized in **[Ch. 4](10-serval-v2-formal-proofs.md)**), and complete bibliographic citations.

---

## 6. Empirical Calibration and Optimization Ledger

All unified streaming dispatch crossovers and cache layouts were calibrated on an idle 64-core AMD Ryzen Threadripper 9980X (Zen 5; 8 CCDs of 8 physical cores). Exact struct sizes, cache-line layouts, and kernel dispatch tables across all x86-64, ARM64 NEON, WebAssembly `SIMD128`, and Scalar backends are mapped in **[code_math.md](../../code_math.md)**.

### 6.1 Unified Streaming Calibration Decisions

| Study | Engineering Question | Measured Outcome & Adopted Rule |
| :---: | :--- | :--- |
| **1** | Monotonic sorted CRT cache vs. fused Tier-0 ring scan in `M2-DEC` ($`W = 64 \dots 16{,}384`$) | Sorting the `18` (`Tier 1 (63,64,65)`) or `24` (`Tier 2 (127,128,129)`) strided CRT tap indices into strictly ascending stored-slot order eliminates cross-page L2 jumps, while on `W <= 128` (`(7,8,9)`, `24` CRT slots = `33.8 KiB`) all ISAs maintain the L3-resident `6`-read CRT cache with multi-bank (`126 = 2 * 7 * 9`) `VPTERNLOGQ` pair fusion, and on `129 <= W <= 255` (`(15,16,17)`) `AVX-512+GFNI` evaluates `4` odd moments + sparse ring slots directly at low loss (activating the 48-slot CRT cache under high-density loss). |
| **2** | Two-sided `SlideExact` CRT + global odd moments in `r4_encoder_add_source` | Anchoring $`y_s`$ to global sequence index $`s`$ ($`(s \bmod 255)+1`$ on Tier 0, $`(s \bmod 65535)+1`$ on Tiers 1–2) and storing pure-XOR CRT buckets eliminates Horner origin-shift spikes and 2-bank background scan/fold warmups, enabling a single-pass `stream_v3_add_src_slide` sweep across all windows $`64 \le W \le 16{,}384`$ alongside ring-backed `M2-DEC` pivot RHS slots (`0` dedicated $`U \times S`$ pivot arena). |
| **3** | Priority UEP field selection & frozen-endpoint overflow ($`W \in [16, 256]`$) | Lean-proven `PriorityWidth128` ($`W \le 128`$: Row-0-XOR `64`-row projective Cauchy + `{1, z, z^2}` subgroup-coset priority banks + `0xAC` $`\mathbb{F}_{2^{16}}`$-subfield 4th mixed-scope row) and `15 x 240` ($`129 \le W \le 224`$) Row-0-XOR $`\mathbb{F}_{2^8}`$ normalized Cauchy (`0x11D`) delivers `13.00–13.91 GB/s` `1T` mean (`198.7 GB/s` mean / `204.1 GB/s` median `GF(2^8)` and `203.4` / `209.3 GB/s` `GF(2^16)` `16`-stream warm on `16` cores) encode and `8.55 s/min` simulated reference-chain freeze (`9.91 s/min` display-tick freeze) on `1080p60` traces; pairing it with lossless $`\mathbb{F}_{2^8} \to \mathbb{F}_{2^{32}}`$ promotion removes the `GF(2^8)` row ceiling on `SERVAL_TAIL` bursts. |
| **4** | Non-multiple-of-32 planar tails on `AVX2+GFNI` (`1,204 B` coded packets, `half = 602 B`) | Overlapping masked/blended 32-byte `YMM` vector tails at `off = len - 32` (`vpblendvb` overwrite / `vpand + vpxor` accumulate) eliminate 6,630 scalar tail multiplies per repair, lifting `AVX2+GFNI` `1,204 B` encode to `3.21 GB/s` (`1T`) and decode to `8.15 GB/s` (`W = 128, 1,408 B`). |

### 6.2 Active Optimization Ledger

| Mechanism | Chapter / Code Reference | Verified 9980X Impact |
| :--- | :--- | :--- |
| Tiered pure-XOR CRT + 4 global odd `GF(2^16)` moments (`SlideExact`) | [Ch. 2 §2.1](09-serval-v2-streaming.md#21-tiered-coprime-pure-xor-crt--4-odd-gf216-moments) (`r4_stream.cpp`) | Constant-degree `6`-read (`W <= 255`) / `18`- or `24`-read monotonic sorted (`W >= 256`) emit with `0` background bank warmups (historical `v2` pinned CSV baseline: `351–360 ns` at `W = 128`, `631–651 ns` at `W = 1,024`, `1.05–1.08 us` at `W = 4,096`). |
| Ring-backed pivot RHS, symmetric-diff CRT/moment cache & in-order fastpath (`M2-DEC`) | [Ch. 2 §2.3](09-serval-v2-streaming.md#23-m2-dec-rectangular-gf232-sliding-window-rref-decoder) (`m2_dec.cpp`) | Eliminates dedicated $`U \times S`$ pivot arena (`1.14 MiB` at `W = 128, J = 64`), `O(1)` in-order `add_source`, and zero periodic moment resets (historical `v2` pinned CSV baseline: `10.10 GB/s` `W = 128, 5%` `1T`, `48.63 GB/s` `8T` `10%`). |
| Factored $`(T_{32} \oplus z)`$ zero-inversion solve & continuous label renewal (`T32`) | [Ch. 2 §2.4](09-serval-v2-streaming.md#24-automatic-67-byte-shifted-cauchy-tiny-framing-t32) (`t32_stream.cpp`) | **`100–110 ns`** emit `p50` and **`160–221 ns`** per-repair `1..3`-packet burst ingest `p50` at `W = 64` inside **`30.5625 KiB`** (`31,296 B`) caller workspace (`42.0625 KiB` / `43,072 B` layout-calculated at `W = 128`). |
| `PriorityWidth128` ($`W \le 128`$) / `15 x 240` ($`129 \le W \le 224`$) Row-0-XOR $`\mathbb{F}_{2^8}`$ + 2-stage H-first Schur RREF | [Ch. 3 §3.2–§3.3](11-serval-v2-uep-streaming.md#32-finite-field-generator-families--lossless-gf28---gf232-promotion) (`uep_stream.cpp`) | **`198.7 GB/s`** mean (`204.1 GB/s` median; `203.4` / `209.3 GB/s` on `GF(2^16)`) `16`-stream warm encode & **`39.4 GB/s`** mean (`41.1 GB/s` median) `16`-stream warm SFU relay (`16` cores); **`8.55 s/min`** ref-chain (`9.91 s/min` display-tick) `1080p60` freeze. |

### 6.3 Fundamental Algebraic Limits

| Algebraic Barrier | Proven Bound or Equivalence | Architectural Consequence in Serval |
| :--- | :--- | :--- |
| **Tiered CRT + odd-moment stopping-set cure, rolling rank ceilings & Cauchy restoration** ([Lean Thms. 17–20, 24–29](10-serval-v2-formal-proofs.md#45-pillar-5--tiered-pure-xor-crt-bucket-odd-moment--gf232-cauchy-bounds-6-theorems)) | *Proven structural bounds:* Bare 3-bank CRT has rank $`\le m_0 + m_1 + m_2 - 2`$ and vanishes on $`T_4(2k)`$, while $`2^r`$ even moments fall into the Frobenius trap ($`\sum y_i = 0 \implies \sum y_i^{2^r} = 0`$); odd moments $`\{y^1, y^3, y^5, y^7\}`$ restore rank `4` on $`T_4(2k)`$, and sticky top-bit Cauchy overflow restores full window rank beyond finite rolling dimensions. | `Serval 3.0.0` pairs centered coprime CRT banks with `4` odd $`\mathbb{F}_{2^{16}}`$ moments and rotating odd-functional bit guards for steady-state repairs, and callers request `SERVAL_TAIL` from the start of stationary bursts (`tail_mode = true` until `add_source`, $`2^{31}`$ Cauchy budget). |
| **Sharp 3-row priority width $`n \le 2^{m - 1}`$ & scoped `GF(2^32)` tail** ([Lean Thms. 21–23](10-serval-v2-formal-proofs.md#44-pillar-4--sharp-width-128-byte-priority-code-involution-optimality--promoted-scoped-gf232-tail-3-theorems)) | *Proven optimality & rank increment:* Every 3-row (`2 ALL + 1 SCOPED`) Hall-admissible code over $`\mathbb{F}_{2^m}`$ has $`n \le 2^{m - 1}`$ (`128` over $`\mathbb{F}_{2^8}`$), while one promoted $`\mathbb{F}_{2^{32}}`$ scoped tail row ($`\deg P_w \le 3 \lt 4`$) strictly increments rank by `+1`. | `PriorityWidth128Table` (`W <= 128`) realizes the constructive `{1, z, z^2}` subgroup-coset banks (`0` singular $`3 \times 3`$ minors across all $`2^{128}`$ masks) + `0xAC` 2-plane $`\mathbb{F}_{2^{16}}`$-subfield 4th row, while `129 <= W <= 224` (`r >= 2`) and 5th+ / multi-tier cohorts promote to scoped 4-plane $`\mathbb{F}_{2^{32}}`$ (`0xA4..0xAB`). |
| **Shifted-Cauchy trace-mismatch nonsingularity** ([Lean Thms. 9–16](10-serval-v2-formal-proofs.md#42-pillar-2--masked-shifted-cauchy-trace-mismatch-nonsingularity-8-theorems)) | *Proven criterion:* Under separately injective labels in $`W`$ with $`[X^{D - 1}]\mathrm{minpoly}_K(T) \notin W`$, masked staircases with $`P_M \ne 0, \deg P_M \lt D`$ (or $`\deg P_M = D`$ trace mismatch) have $`\det G \ne 0`$. | Certifies $`\mathbb{F}_{2^{32}}`$ body nonsingularity across all `30` monotone Hall-feasible causal $`e \le 3`$ `T32` staircases; binary $`\mathbb{F}_2`$ flag-marker rank is checked jointly by preflight RREF. |
| **Constant-read rateless MDS ceiling** ([Lean Thms. 1–8](10-serval-v2-formal-proofs.md#41-pillar-1--constant-read-low-ram-rateless-mds-impossibility-8-theorems)) | *Proven bound:* Reading $`\le d`$ fixed non-adaptive cells from $`M`$ stored cells ($`1 \le K, K - 1 \le M`$) limits exact $`(K + t)`$-any-subset MDS horizon to $`R \binom{K - 1}{d} \le (K + t - 1)\binom{M}{d}`$ (linear and nonlinear). | Motivates evaluating full active-window Cauchy equations over $`\mathbb{F}_{2^{32}}`$ ($`2^{31}`$ ordinal budget) on `SERVAL_TAIL` overflow rather than bounded-degree fixed cell reads. |
| **Online materialization & cryptographic integrity** | *Information-theoretic bound:* Reconstructing $`E`$ lost $`S`$-byte packets requires $`\Omega(E S)`$ memory writes, and linear parity/`CRC-16` checks are not cryptographic MACs. | On untrusted networks, run Serval inside an authenticated encrypted transport (QUIC, DTLS, SRTP, or WireGuard) so forged datagrams are rejected before FEC ingestion. |

---

## 7. Primary Literature and References

- <a id="ref-as1927"></a>**Artin–Schreier extensions in characteristic $`p`$ (1927).** Emil Artin and Otto Schreier, "Eine Kennzeichnung der reell abgeschlossenen Körper," *Abh. Math. Sem. Univ. Hamburg*, 5:225–231, 1927. [DOI: 10.1007/BF02952522](https://doi.org/10.1007/BF02952522)
- <a id="ref-weil1948"></a>**Kloosterman exponential-sum bound (1948).** André Weil, "On Some Exponential Sums," *PNAS*, 34(5):204–207, 1948. [DOI: 10.1073/pnas.34.5.204](https://doi.org/10.1073/pnas.34.5.204)
- <a id="ref-schechter1959"></a>**Closed-form Cauchy matrix inversion (1959).** Samuel Schechter, "On the Inversion of Certain Matrices," *Math. Comp.*, 13(66):73–77, 1959. [DOI: 10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2)
- <a id="ref-rs1960"></a>**Reed–Solomon codes (1960).** Irving S. Reed and Gustave Solomon, "Polynomial Codes over Certain Finite Fields," *J. SIAM*, 8(2):300–304, 1960. [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)
- <a id="ref-bs1980"></a>**Static-to-dynamic decomposable structures (1980).** Jon L. Bentley and James B. Saxe, "Decomposable Searching Problems I," *J. Algorithms*, 1(4):301–358, 1980. [DOI: 10.1016/0196-6774(80)90015-2](https://doi.org/10.1016/0196-6774(80)90015-2)
- <a id="ref-montgomery1987"></a>**Simultaneous batch inversion (1987).** Peter L. Montgomery, "Speeding the Pollard and Elliptic Curve Methods of Factorization," *Math. Comp.*, 48(177):243–264, 1987. [DOI: 10.1090/S0025-5718-1987-0866113-7](https://doi.org/10.1090/S0025-5718-1987-0866113-7)
- <a id="ref-cantor1989"></a>**Cantor bases and additive polynomial arithmetic (1989).** David G. Cantor, "On Arithmetical Algorithms over Finite Fields," *J. Comb. Theory Ser. A*, 50(2):285–300, 1989. [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)
- <a id="ref-blomer1995"></a>**XOR-based Cauchy Reed–Solomon erasure codes (1995).** Johannes Blömer, Malik Kalfane, Richard Karp, Marek Karpinski, Michael Luby, and David Zuckerman, "An XOR-Based Erasure-Resilient Coding Scheme," Technical Report TR-95-048, International Computer Science Institute (ICSI), Berkeley, CA, August 1995.
- <a id="ref-bls2003"></a>**Transposition principle and subproduct-tree evaluation (2003).** Alin Bostan, Grégoire Lecerf, and Éric Schost, "Tellegen's Principle into Practice," *Proc. ISSAC 2003*, pp. 37–44. [DOI: 10.1145/860854.860870](https://doi.org/10.1145/860854.860870)
- <a id="ref-didier2009"></a>**Log-domain Walsh locator convolution (2009).** Frédéric Didier, "Efficient erasure decoding of Reed-Solomon codes," 2009. [arXiv:0901.1886](https://arxiv.org/abs/0901.1886)
- <a id="ref-gm2010"></a>**Additive FFTs over binary fields (2010).** Shuhong Gao and Todd Mateer, "Additive Fast Fourier Transforms Over Finite Fields," *IEEE TIT*, 56(12):6265–6272, 2010. [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)
- <a id="ref-rfc6330"></a>**RaptorQ (RFC 6330, 2011).** M. Luby, A. Shokrollahi, M. Watson, T. Stockhammer, and L. Minder, IETF RFC 6330, 2011. [RFC 6330](https://datatracker.ietf.org/doc/html/rfc6330)
- <a id="ref-siphash2012"></a>**SipHash short-input PRF (INDOCRYPT 2012).** Jean-Philippe Aumasson and Daniel J. Bernstein, "SipHash: a fast short-input PRF," *Proc. INDOCRYPT 2012*, LNCS 7668, pp. 489–508, 2012. [DOI: 10.1007/978-3-642-34931-7_28](https://doi.org/10.1007/978-3-642-34931-7_28)
- <a id="ref-lch2014"></a>**LCH novel polynomial basis (FOCS 2014).** S.-J. Lin, W.-H. Chung, and Y. S. Han, *Proc. FOCS 2014*, pp. 316–325. [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)
- <a id="ref-lch2016"></a>**LCH-FFT erasure codes (IEEE TIT 2016).** S.-J. Lin, T. Y. Al-Naffouri, Y. S. Han, and W.-H. Chung, *IEEE TIT*, 62(11):6284–6299, 2016. [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)
- <a id="ref-rfc8681"></a>**Sliding-window RLC FEC (RFC 8681, 2020).** V. Roca and B. Teibi, IETF RFC 8681, 2020. [RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681)
- <a id="ref-bhargava2022"></a>**Fast multivariate multipoint evaluation (FOCS 2022).** V. Bhargava, S. Ghosh, Z. Guo, M. Kumar, and C. Umans, *Proc. FOCS 2022*. [arXiv:2205.00342](https://arxiv.org/abs/2205.00342)
- <a id="ref-it2026"></a>**Fast LCH erasure decoding (IEEE TIT 2026).** C. Chen, S.-J. Lin, N. Tang, Y. S. Han, et al., *IEEE TIT*, 72(6):3784–3798, 2026. [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)
- <a id="ref-thc2026"></a>**Vanishing polynomials via FWHT (2026).** N. Tang, Y. S. Han, and C. Chen, 2026. [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)
- <a id="ref-reid2026"></a>**Self-reciprocal Reed–Solomon polynomials & paired SIMD recurrences (2026).** Jeff Reid, correspondence on palindromic Reed–Solomon generator polynomials over `GF(2^8)` (`0x11D`) and paired-vector recurrence scheduling evaluated in Serval's priority streaming research.
- <a id="ref-cheetah"></a>**Cheetah-RS, Leopard-RS, Wirehair, Siamese, CauchyCaterpillar.** Christopher A. Taylor (`<mrcatid@gmail.com>`): [Cheetah-RS](https://github.com/catid/cheetah), [Leopard-RS](https://github.com/catid/leopard), <a id="ref-wirehair"></a>[Wirehair](https://github.com/catid/wirehair), [Siamese](https://github.com/catid/siamese), and [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar).

---

## 8. Implementation Mapping

Every active mathematical equation, wire packet layout, SIMD dispatch slot, and workspace sizing formula maps directly to C++20/C99 source files in **[code_math.md](../../code_math.md)**, with machine-checked formal proofs in **[proofs/serval_v2_bounds/](../../proofs/serval_v2_bounds/README.md)** ([Ch. 4](10-serval-v2-formal-proofs.md)).

---

[← Ch. 4: Lean 4 Formalization (`29` Theorems)](10-serval-v2-formal-proofs.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md)
