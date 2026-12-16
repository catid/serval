# Chapter 8: Empirical Calibration, Impossibility Bounds & Primary References

[← Ch. 7b: Serval v1 Burst & State Details](07b-mode2-burst-and-state-details.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 9: Serval v2 Streaming →](09-serval-v2-streaming.md)

> [!NOTE]
> **What you'll learn in this chapter:** The Threadripper 9980X (Zen 5) calibration experiments fixing Serval's streaming dispatch crossovers, the streaming optimization ledger, the algebraic bounds governing causal streaming and shifted-Cauchy burst decoding (formalized in **[Ch. 10](10-serval-v2-formal-proofs.md)**), and complete bibliographic references.

---

## 6. Empirical Calibration and Optimization Ledger

The streaming dispatch thresholds were calibrated on an idle 64-core AMD Ryzen Threadripper 9980X (Zen 5; 8 CCDs of 8 cores; 32 MiB L3/CCD; 1 MiB L2 and 48 KiB L1d/core). Raw logs and threshold definitions live in [code_math.md §5](../../code_math.md#5-calibration-data-and-provenance).

### 6.1 Streaming Calibration Experiments

| Exp | Question | Result and Adopted Rule |
| :---: | :--- | :--- |
| 1 | Serval v1 parity field & anchor placement at $`B_p = 16`$ (`13.8 M` trials) | Keep two-plane $`\mathbb{F}_{2^{16}}`$ default with keyed period-unique anchors: `57 / 2.7 M` staggered stalls at $`+0`$, `0 / 2.7 M` with $`+1`$ covering repair (`16 / 900 k` continuous at $`+0`$, `0 / 900 k` at $`+1`$). $`\mathbb{F}_{2^{32}}`$ option had `0 / 2.7 M` staggered and `0 / 900 k` continuous at $`+0`$. |
| 3 | Conjugate-orbit additive FFT vs. $`\Phi_{16}`$ / $`\Phi_{32}`$ | Disable orbit FFT: $`\Phi_{16}/\Phi_{32}`$ is `1.54–2.56x` (Tier 2) and `3.33–4.75x` (Tier 3) faster because orbit folding took `43.8–80.3%` of wall time. |
| 5 | Serval v1 schedule: flat 256-chunk ring vs. dyadic ramp `16..1024` | Flat schedule default with effective chunk cap $`16`$ ($`W \le 128`$) and $`\max(16, \min(g_{\mathrm{cfg}}, \mathrm{clamp}(2^{\lfloor \log_2 \lfloor W/4 \rfloor \rfloor}, 64, 256)))`$ ($`W \ge 129`$): `+24%` to `+76%` throughput and `13–58x` lower source-add p99. |
| 6 | Multi-core CCD partitioning & row-stride padding | Thread caps by footprint (`1 / 8 / 16 / 32 / 64`); barrier-free column slabs win at $`S = 64`$ KiB (`3.32–4.07x`), quarter-plane coset blocks win at MTU (`2.83–6.74x`). Adding `64 B` to 1 KiB-multiple strides eliminates set aliasing (`2.5–12x` at $`S = 65{,}536`$). |

### 6.2 Streaming Optimization Ledger

| Optimization | Mechanism | Modeled or Measured Effect |
| :--- | :--- | :--- |
| Two-sided coset-compressed Cauchy | Thm. 5.3 | *Modeled ops:* `8.0x / 12.8x / 15.1x` fewer payload MACs at $`E = 64 / 256 / 1024`$. |
| Single-read weighted fold | Thm. 5.2 | *Modeled traffic:* `2.65x` (`720 -> 272` rows/chunk; `38.5 MiB` saved at $`W = 16{,}384`$). |
| Folded odd-DFT + moving-origin Horner moments (`R4`) | Ch. 9 §9.3 | *Measured (`AVX-512+GFNI`, `1,408 B`):* `380 ns` (`W = 128`), `691 ns` (`W = 1,024`), `1.15 us` (`W = 4,096`) emit `p50` (`2.71x–11.19x` faster than Siamese). |
| Factored shifted-Cauchy inverse + SIMD transpose (`T32`/`T64`) | Ch. 9 §9.4 | *Measured (`AVX-512+GFNI`, `64 B`):* `120–160 ns` emit `p50` and `170–461 ns` burst decode in `29.4–37.7 KiB` RAM. |

### 6.3 Fundamental Algebraic Limits

Key mathematical bounds governing Serval's streaming architecture:

| Limit | Proven Bound or Algebraic Barrier | Consequence |
| :--- | :--- | :--- |
| **Shifted-Cauchy trace-mismatch nonsingularity** (Lean §10.3) | *Proven bound:* When $`[X^{D-1}]\mu_T`$ lies outside the additive label subgroup $`W`$, cleared-determinant degree $`\le D`$ staircases with $`P_M \ne 0`$ and either $`\deg P_M \lt D`$ or trace mismatch $`[P_M]_{D-1} \ne [P_M]_D [\mu_T]_{D-1}`$ are unconditionally nonsingular. | Certifies all 30 `T32` ($`e \le 3, D = 4`$) staircases and all 3 critical degree-8 `T64` ($`e = 4, D = 8`$) masks; binary flag rank remains a separate check. |
| **Staggered Serval v1 permutation limit** | *Proven bound:* Nested 3-erasure supports in $`\mathbb{F}_{2^{16}}`$ admit 8,128–8,256 bad early-row pairs per later anchor by Weil's Kloosterman bound ([Weil, 1948](#ref-weil1948)). | Stage-3c rank detection remains necessary under arbitrary skipped repairs. |
| **Online materialization & cryptographic integrity limits** | *Proven bound:* Materializing $`E`$ missing packets costs $`\Omega(E S)`$ writes; linear erasure codes cannot authenticate hostile payloads without a cryptographic MAC. | Unauthenticated relative framing fails closed unless wrapped in an explicit authenticated transport anchor; Byzantine integrity requires a cryptographic MAC. |
| **Archived block-coding bounds** (Lean §10.1–§10.2) | *Proven bounds:* Constant-read MDS ceiling $`R \binom{K - 1}{d} \le (K + t - 1)\binom{M}{d}`$ and matrix-pencil rank equivalence for $`f \lt \deg(\mathrm{minpoly}_F(\theta))`$. | Retained verbatim inside the self-contained 27-theorem `proofs/serval_v2_bounds/` Lean 4 suite ([Ch. 10](10-serval-v2-formal-proofs.md)). |

---

## 7. Primary Literature and References

- <a id="ref-as1927"></a>**Artin–Schreier extensions in characteristic $`p`$ (1927).** Emil Artin and Otto Schreier, "Eine Kennzeichnung der reell abgeschlossenen Körper," *Abh. Math. Sem. Univ. Hamburg*, 5:225–231, 1927. [DOI: 10.1007/BF02952522](https://doi.org/10.1007/BF02952522)
- <a id="ref-weil1948"></a>**Kloosterman exponential-sum bound (1948).** André Weil, "On Some Exponential Sums," *PNAS*, 34(5):204–207, 1948. [DOI: 10.1073/pnas.34.5.204](https://doi.org/10.1073/pnas.34.5.204)
- <a id="ref-schechter1959"></a>**Closed-form Cauchy matrix inversion (1959).** Samuel Schechter, "On the Inversion of Certain Matrices," *Math. Comp.*, 13(66):73–77, 1959. [DOI: 10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2)
- <a id="ref-rs1960"></a>**Reed–Solomon codes (1960).** Irving S. Reed and Gustave Solomon, "Polynomial Codes over Certain Finite Fields," *J. SIAM*, 8(2):300–304, 1960. [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)
- <a id="ref-bs1980"></a>**Static-to-dynamic decomposable structures (1980).** Jon L. Bentley and James B. Saxe, "Decomposable Searching Problems I," *J. Algorithms*, 1(4):301–358, 1980. [DOI: 10.1016/0196-6774(80)90015-2](https://doi.org/10.1016/0196-6774(80)90015-2)
- <a id="ref-montgomery1987"></a>**Simultaneous batch inversion (1987).** Peter L. Montgomery, "Speeding the Pollard and Elliptic Curve Methods of Factorization," *Math. Comp.*, 48(177):243–264, 1987. [DOI: 10.1090/S0025-5718-1987-0866113-7](https://doi.org/10.1090/S0025-5718-1987-0866113-7)
- <a id="ref-cantor1989"></a>**Cantor bases and additive polynomial arithmetic (1989).** David G. Cantor, "On Arithmetical Algorithms over Finite Fields," *J. Comb. Theory Ser. A*, 50(2):285–300, 1989. [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)
- <a id="ref-bls2003"></a>**Transposition principle and subproduct-tree evaluation (2003).** Alin Bostan, Grégoire Lecerf, and Éric Schost, "Tellegen's Principle into Practice," *Proc. ISSAC 2003*, pp. 37–44. [DOI: 10.1145/860854.860870](https://doi.org/10.1145/860854.860870)
- <a id="ref-didier2009"></a>**Log-domain Walsh locator convolution (2009).** Frédéric Didier, "Efficient erasure decoding of Reed-Solomon codes," 2009. [arXiv:0901.1886](https://arxiv.org/abs/0901.1886)
- <a id="ref-gm2010"></a>**Additive FFTs over binary fields (2010).** Shuhong Gao and Todd Mateer, "Additive Fast Fourier Transforms Over Finite Fields," *IEEE TIT*, 56(12):6265–6272, 2010. [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)
- <a id="ref-rfc6330"></a>**RaptorQ (RFC 6330, 2011).** M. Luby, A. Shokrollahi, M. Watson, T. Stockhammer, and L. Minder, IETF RFC 6330, 2011. [RFC 6330](https://datatracker.ietf.org/doc/html/rfc6330)
- <a id="ref-lch2014"></a>**LCH novel polynomial basis (FOCS 2014).** S.-J. Lin, W.-H. Chung, and Y. S. Han, *Proc. FOCS 2014*, pp. 316–325. [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)
- <a id="ref-lch2016"></a>**LCH-FFT erasure codes (IEEE TIT 2016).** S.-J. Lin, T. Y. Al-Naffouri, Y. S. Han, and W.-H. Chung, *IEEE TIT*, 62(11):6284–6299, 2016. [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)
- <a id="ref-rfc8681"></a>**Sliding-window RLC FEC (RFC 8681, 2020).** V. Roca and B. Teibi, IETF RFC 8681, 2020. [RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681)
- <a id="ref-bhargava2022"></a>**Fast multivariate multipoint evaluation (FOCS 2022).** V. Bhargava, S. Ghosh, Z. Guo, M. Kumar, and C. Umans, *Proc. FOCS 2022*. [arXiv:2205.00342](https://arxiv.org/abs/2205.00342)
- <a id="ref-it2026"></a>**Fast LCH erasure decoding (IEEE TIT 2026).** C. Chen, S.-J. Lin, N. Tang, Y. S. Han, et al., *IEEE TIT*, 72(6):3784–3798, 2026. [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)
- <a id="ref-thc2026"></a>**Vanishing polynomials via FWHT (2026).** N. Tang, Y. S. Han, and C. Chen, 2026. [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)
- <a id="ref-cheetah"></a>**Cheetah-RS, Leopard-RS, Wirehair, Siamese.** Christopher A. Taylor: [Cheetah-RS](https://github.com/catid/cheetah), [Leopard-RS](https://github.com/catid/leopard), <a id="ref-wirehair"></a>[Wirehair](https://github.com/catid/wirehair), and [Siamese](https://github.com/catid/siamese).

---

## 8. Implementation Mapping

The v1 streaming theorems and algorithms map to C++20/C99 sources in **[code_math.md](../../code_math.md)**; v2 streaming profiles (`M2-DEC`, `R4`/`R6`, `T32`, `T64`) are detailed in **[Ch. 9](09-serval-v2-streaming.md)** and backed by the machine-checked proofs in **[Ch. 10](10-serval-v2-formal-proofs.md)** (`proofs/serval_v2_bounds/`).

---

[← Ch. 7b: Serval v1 Burst & State Details](07b-mode2-burst-and-state-details.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 9: Serval v2 Streaming →](09-serval-v2-streaming.md)
