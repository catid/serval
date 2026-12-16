# Chapter 8: Empirical Calibration, Impossibility Bounds & Primary References

[← Ch. 7b: v1 Mode 2 Burst & State Details](07b-mode2-burst-and-state-details.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 9: Serval v2 Pencils & Streaming →](09-block-pencil-and-streaming-v2.md)

> [!NOTE]
> **What you'll learn in this chapter:** The six Threadripper 9980X (Zen 5) calibration experiments fixing Serval v1 dispatch crossovers, the v1 optimization ledger, the expanded v1 + v2 algebraic impossibility bounds and barriers (including constant-read rateless MDS impossibility, matrix-pencil rank equivalence, and shifted-Cauchy trace mismatch formalized in **[Ch. 10](10-serval-v2-formal-proofs.md)**), and complete bibliographic references.

---

## 6. Empirical Calibration and Optimization Ledger

The v1 dispatch thresholds in §3–§5 were calibrated on an idle 64-core AMD Ryzen Threadripper 9980X (Zen 5; 8 CCDs of 8 cores; 32 MiB L3/CCD; 1 MiB L2 and 48 KiB L1d/core). Raw logs and threshold definitions live in [code_math.md §6](../../code_math.md#6-calibration-data-and-provenance).

### 6.1 The Six Calibration Experiments

| Exp | Question | Result and Adopted Rule |
| :---: | :--- | :--- |
| 1 | v1 Mode 2 parity field & anchor placement at $`B_p = 16`$ (`13.8 M` trials) | Keep two-plane $`\mathbb{F}_{2^{16}}`$ default with keyed period-unique anchors: `57 / 2.7 M` staggered stalls at $`+0`$, `0 / 2.7 M` with $`+1`$ covering repair (`16 / 900 k` continuous at $`+0`$, `0 / 900 k` at $`+1`$). $`\mathbb{F}_{2^{32}}`$ option had `0 / 2.7 M` staggered and `0 / 900 k` continuous at $`+0`$. |
| 2 | Non-power-of-two $`K`$: dyadic Newton vs. pruned size-$`T`$ IFFT | Calibration only: dyadic wins for $`\mathrm{popcount}(K) \le 2`$ (`1.05–1.57x`); pruned transform wins by `1.22–5.76x` for $`\mathrm{popcount}(K) \ge 4`$. |
| 3 | Conjugate-orbit additive FFT vs. $`\Phi_{16}`$ / $`\Phi_{32}`$ | Disable orbit FFT: $`\Phi_{16}/\Phi_{32}`$ is `1.54–2.56x` (Tier 2) and `3.33–4.75x` (Tier 3) faster because orbit folding took `43.8–80.3%` of wall time. |
| 4 | v1 Mode 1 decode crossovers (A-direct, A-residual, B) | A-direct for $`1 \le e_0 \le \tau_{\mathrm{direct}}`$ (`8 / 16 / 32` at $`K = 1\text{K}/4\text{K}/16\text{K}`$, $`S = 1408`$ B); A-residual beat B by `1.05–4.47x` across residual-band cells (at most 2 touched blocks). |
| 5 | v1 Mode 2 schedule: flat 256-chunk ring vs. dyadic ramp `16..1024` | Flat schedule default with effective chunk cap $`16`$ ($`W \le 128`$) and $`\max(16, \min(g_{\mathrm{cfg}}, \mathrm{clamp}(2^{\lfloor \log_2 \lfloor W/4 \rfloor \rfloor}, 64, 256)))`$ ($`W \ge 129`$): `+24%` to `+76%` throughput and `13–58x` lower source-add p99. |
| 6 | Multi-core CCD partitioning & row-stride padding | Thread caps by footprint (`1 / 8 / 16 / 32 / 64`); barrier-free column slabs win at $`S = 64`$ KiB (`3.32–4.07x`), quarter-plane coset blocks win at MTU (`2.83–6.74x`). Adding `64 B` to 1 KiB-multiple strides eliminates set aliasing (`2.5–12x` at $`S = 65{,}536`$). |

### 6.2 Optimization Ledger

| Optimization | Mechanism | Modeled, Projected, or Measured Effect |
| :--- | :--- | :--- |
| Tier-3 subfield locators | Thms. 4.3A–B, two-block FWHT linearity, 3-log scalar arithmetic | *Measured, 1T, $`S = 1408`$ B, 50%:* decode `606.3 -> 166.9 / 128.8` ms (`3.63x / 4.71x`) at $`K = 65{,}536`$; `4229.6 -> 782.3 / 665.1` ms (`5.41x / 6.36x`) at $`K = 262{,}144`$. |
| Mask-geometry partition & sparse tree | §4.4 modeled search, 8-pt leaves, copy-free merge | *Modeled:* `2.2–10x` fewer ops and `27.7 GB` less XOR traffic at $`K = 65{,}536`$, 99% loss. |
| Two-sided coset-compressed Cauchy | Thm. 5.3 | *Modeled ops:* `8.0x / 12.8x / 15.1x` at $`E = 64 / 256 / 1024`$. |
| Single-read weighted fold | Thm. 5.2 | *Modeled traffic:* `2.65x` (`720 -> 272` rows/chunk; `38.5 MiB` saved at $`W = 16{,}384`$). |
| Additive epoch rebase & straddling decode | Thms. 4.3C, 4.4, 4.4b, 4.6, Lem. 4.4c, Prop. 4.7 | *Pre-integration prototype, 1T, $`S = 1408`$ B:* `2.05–2.20x` emission near $`4 \times 10^9`$; straddling locator `4.5–14.7x` faster, total decode `1.4–3.25x` faster. |

### 6.3 Fundamental Impossibility Bounds and Algebraic Limits

Ten mathematical bounds and barriers govern Serval v1 and v2:

| Limit | Proven Bound or Algebraic Barrier | Consequence |
| :--- | :--- | :--- |
| **Constant-read low-RAM rateless MDS impossibility** (Lean Thm. 10.1) | *Proven bound (linear & nonlinear):* Storing $`M`$ cells with $`\le d`$ predetermined reads/repair and guaranteed $`(K + t)`$-subset recovery forces $`R \binom{K - 1}{d} \le (K + t - 1)\binom{M}{d}`$ (exact `+0` linear ceilings: $`R \le 2{,}003 / 6{,}556 / 26{,}626 / 123{,}871`$ at $`K = 1\text{K}/4\text{K}/16\text{K}/64\text{K}`$). | Proves constant-read fountains (`BLOCK_PC`/`P32`) cannot be unconditionally exact MDS over $`2^{32}`$ repairs; v1 Mode 1 achieves exact MDS via dense transforms, while v2 achieves constant-read speed via conditional-rank $`\mathbb{F}_{2^{64}}`$ pencils. |
| **Matrix-pencil rank equivalence** (Lean §10.2) | *Proven bound:* Over $`L / F`$ with $`\deg(\mathrm{minpoly}_F(\theta)) = D \gt f`$, $`\det(A + \theta B) = 0 \iff \det(A + X B) = 0`$ in $`F[X]`$ and $`\det(\theta I_f + T) \ne 0`$ for all $`T \in F^{f \times f}`$. | Guarantees zero algebraic rank loss when lifting binary $`f \le 48 \lt 64`$ Krylov pencils into $`\mathbb{F}_{2^{64}}`$. |
| **Shifted-Cauchy trace-mismatch nonsingularity** (Lean §10.3) | *Proven bound:* When $`[X^{D-1}]\mu_T`$ lies outside the additive label subgroup $`W`$, cleared-determinant degree $`\le D`$ staircases with $`\deg P_M \lt D`$ or trace mismatch $`[P_M]_{D-1} \ne [P_M]_D [\mu_T]_{D-1}`$ are unconditionally nonsingular. | Certifies all 30 `T32` ($`e \le 3, D = 4`$) staircases and all 3 critical degree-8 `T64` ($`e = 4, D = 8`$) masks; binary flag rank remains a separate check. |
| **Exact-MDS support & $`K`$-cell probe bound** | *Proven bound:* Every systematic exact-MDS repair has weight $`K`$; $`K`$ stored cells force mean probes $`\bar{t} \ge K(1 - (K - 1)/R)`$. | Sublinear isolated random-repair queries require redundant preprocessing ($`M \gt K`$, realized on finite band $`2^9 \le T \le 2^{16}`$ by Thm. 4.8). |
| **Sharp deterministic $`h`$-packet overhead frontier** | *Proven bound (assuming an exact $`(K + h)`$-recoverable code exists over a sufficiently large field):* Allowing guaranteed recovery from any $`K + h`$ of $`K + R`$ packets lowers minimum mean and worst-case source weights only to $`K(1 - h/R)`$ and $`K - \lfloor K h / R \rfloor`$. | Over $`2^{32}`$ repairs, small deterministic overhead $`h`$ leaves nearly every row dense and cannot buy LT sparsity. |
| **Gray-code epoch non-sparsity & gate rank** | *Proven bound:* For $`N = 2^m \le 65{,}536`$ and $`b \notin \mathbb{F}_{2^{16}}`$, $`U_b`$ has $`3^m`$ nonzeros and non-subfield gate rank $`N / 2`$. | Epoch reordering cannot make translation sparse; smoothing relies on incremental pacing (§4.9.1). |
| **Unstructured 99% scattered-loss barrier** | *Algorithmic/empirical barrier:* Algebraic subproduct trees take $`O(K \log^2 K)`$ on unstructured 99% loss; aligned 4-point fibers occur with probability $`10^{-8}`$. | v1 optimizes scattered loss via spectral supernodes & ragged partitioning (§4.9.3); v2 `BLOCK_PC`/`P32` provide $`O(\bar{d})`$ scattered-loss speed. |
| **Staggered v1 Mode 2 permutation limit** | *Proven bound:* Nested 3-erasure supports in $`\mathbb{F}_{2^{16}}`$ admit 8,128–8,256 bad early-row pairs per later anchor by Weil's Kloosterman bound ([Weil, 1948](#ref-weil1948)). | Stage-3c rank detection remains necessary under arbitrary skipped repairs. |
| **Short-payload horizon limit** | *Proven bound:* Shortening any exact-MDS code over alphabet $`A = 2^{8S}`$ to dimension 2 gives $`n \le A + K - 1`$ ($`K \ge 2`$). | Unpadded 1–3 B packets cannot sustain a $`2^{32}`$ MDS horizon without framing/padding (Thm. 4.1). |
| **Online materialization & $`K`$-packet integrity limits** | *Proven bound:* Materializing $`E`$ missing MDS packets costs $`\Omega(E S)`$ writes; any $`K`$ unrestricted MDS symbols biject onto messages. | Deterministic single-symbol detection requires $`K + 1`$ packets (Thm. 4.9); Byzantine integrity requires a cryptographic MAC. |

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

The v1 theorems and algorithms across Chapters 1–8 map to C++20/C99 sources in **[code_math.md](../../code_math.md)**; v2 profiles (`M2-DEC`, `R4`/`R6`, `T32`/`T64`, `BLOCK_PC`, `BLOCK_P32`, S-5) are detailed in **[Ch. 9](09-block-pencil-and-streaming-v2.md)** and machine-checked in **[Ch. 10](10-serval-v2-formal-proofs.md)** (`proofs/serval_v2_bounds/`).

---

[← Ch. 7b: v1 Mode 2 Burst & State Details](07b-mode2-burst-and-state-details.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Code-to-Math Map](../../code_math.md) · [Ch. 9: Serval v2 Pencils & Streaming →](09-block-pencil-and-streaming-v2.md)
