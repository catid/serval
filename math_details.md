# Serval Mathematical Reference — Chapter Index & Notation Hub

This hub indexes the five split proof and derivation chapters under [`docs/math/`](docs/math/) accompanying **[Serval (`catid/serval`)](README.md)**. Every chapter is kept strictly under `22 KiB` so GitHub MathJax renders every equation instantaneously without page timeouts.

- **New here?** Start with the 5-minute overview in **[math.md](math.md)**.
- **Looking for C99/C++20 structs, wire byte offsets, or SIMD dispatch slots?** See **[code_math.md](code_math.md)**.
- **Looking for machine-checked formal proofs?** See **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)** (**`23` Lean 4 theorems**).

---

## Chapter Guide (`docs/math/`)

| # | Chapter | Scope & Key Results | Read Time |
| :---: | :--- | :--- | :---: |
| **1** | [**Ch. 1: Paradigms & 32-Bit Tower**](docs/math/01-paradigms-and-tower.md) | Causal sliding-window vs. block erasure coding; the 32-bit iterated Artin–Schreier tower (`0x11D` $`\to \mathtt{0x20} \to \mathtt{0x2000}`$), planar `[p0, p2, p1, p3]` Karatsuba layout, hardware GFNI column-basis affine descriptors, and `PMULL.P8` + split-nibble lookup-table ARM64 reduction. | ~6 min |
| **2** | [**Ch. 2: Rolling `R4`, Cauchy Overflow, `M2-DEC` & Tiny `T32`**](docs/math/09-serval-v2-streaming.md) | Folded odd-order multiplicative DFTs ($`L \in \{15, 85, 255\}`$) + 4 moving-origin Horner moments across all 9 power-of-two rolling profile windows ($`4 + N_{\mathrm{banks}}`$ equal-residue rank bound on a common covered erasure set), persistent-cursor top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy overflow & sticky `SERVAL_TAIL`, `M2-DEC` `B=8` panel RREF + Schechter pure-Cauchy burst solve + expiration projection, and `T32` 67-byte shifted-Cauchy framing. | ~7 min |
| **3** | [**Ch. 3: Multi-Tier Priority Streaming & Tail Promotion**](docs/math/11-serval-v2-uep-streaming.md) | Unpadded `0..16,383 B` planar watermarks, 3-turn nested `SERVAL_HIGH`/`SERVAL_MED`/`SERVAL_LOW` EGS priority equations, Lean-proven `PriorityWidth128` ($`W \le 128`$: Row-0-XOR `64`-row projective Cauchy + `{1, z, z^2}` subgroup-coset priority banks + `0xAC` $`\mathbb{F}_{2^{16}}`$-subfield 4th mixed-scope row) & `15 x 240` ($`129 \le W \le 224`$) Row-0-XOR $`\mathbb{F}_{2^8}`$ normalized Cauchy, $`\mathbb{F}_{2^{16}}`$ Cauchy, lossless $`\mathbb{F}_{2^8} \to \mathbb{F}_{2^{32}}`$ promotion, exact two-stage H-first Schur rank law, self-describing `20 B` `CRC-16/CCITT` framing, and `1.25x` wire accounting with RTCP NACK/PLI. | ~7 min |
| **4** | [**Ch. 4: Lean 4 Formalization (`23` Theorems)**](docs/math/10-serval-v2-formal-proofs.md) | Complete guide to all `23` machine-checked Lean 4 theorems across `RatelessMdsBound.lean` (`8`), `ShiftedCauchy.lean` (`8`), `R4RollingBounds.lean` (`4`), and `PriorityWidth128.lean` (`3`), `AxiomAudit.lean` compile-time verification, and explicit design-model vs. runtime scope boundaries. | ~5 min |
| **5** | [**Ch. 5: Calibration, Algebraic Limits & Bibliography**](docs/math/08-calibration-references-and-map.md) | Threadripper 9980X calibration & optimization ledger, fundamental algebraic barriers (mixed rolling+Cauchy Möbius pole, shifted-Cauchy trace mismatch, constant-read MDS ceiling, cryptographic MAC boundary), and **complete unabbreviated primary literature (`§7`)**. | ~6 min |

---

## Notation and Conventions

| Symbol | Meaning |
| :--- | :--- |
| $`\mathbb{F}_{2^b}`$ | Binary finite field of degree $`b \in \{8, 16, 32\}`$ and size $`2^b`$; addition and subtraction are bitwise XOR ($`a + b = a - b = a \oplus b`$). |
| $`g_8 = \mathtt{0x02},\; g_{16} = \mathtt{0x0104}`$ | Primitive generators of $`\mathbb{F}_{2^8}^\times`$ (`0x11D`, order $`255`$) and $`\mathbb{F}_{2^{16}}^\times`$ ($`u^2 + u + \mathtt{0x20}`$, order $`65{,}535`$). |
| $`\alpha = \mathtt{0x20},\; \beta = \mathtt{0x2000}`$ | Trace-1 quadratic Artin–Schreier extension constants lifting $`\mathbb{F}_{2^8} \to \mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{16}} \to \mathbb{F}_{2^{32}}`$ ($`\beta = \alpha u`$). |
| $`W,\; S_{\max},\; \ell_s`$ | Sliding-window width $`W \in [1, 16{,}384]`$, configured maximum payload $`S_{\max} \ge 1`$, and actual byte length $`0 \le \ell_s \le S_{\max}`$ of source packet $`s`$. |
| $`E_r,\; I_r,\; S_r`$ | Exclusive repair endpoint $`E_r = \mathrm{newest\_seq} + 1`$ (`serval_frame_t::end`), covered causal window $`I_r = [\max(0, E_r - w_r), E_r)`$, and encoded priority wire support $`S_r \subseteq I_r`$. |
| $`L = A \cdot d,\; B,\; N`$ | Rolling `R4` DFT period $`L \in \{15, 85, 255\}`$ factored into $`A`$ folded classes of order $`d \in \{3, 5\}`$, bank period $`B \in \{16, 24, 68\}`$, and background scan steps $`N \in \{12, 76, 229\}`$. |
| $`U,\; V,\; J,\; Q,\; R`$ | Solver capacities: max active pivots $`U`$, max active variables $`V`$, reorder depth $`J`$, deferred repair pins $`Q`$, and `M2-DEC` source ring size $`R = W + J + 128`$. |
| $`T_{32} = \mathtt{0x80000000}`$ | Shifted-Cauchy top-bit shift separating repair and source label hyperplanes in `T32` bodies and General $`\mathbb{F}_{2^{32}}`$ Cauchy overflow. |
| $`\tau_s,\; q_{\mathrm{wire}},\; q_{\mathrm{simd}}`$ | Priority tier $`\tau_s \in \{0, 1, 2\}`$ (`SERVAL_HIGH`, `SERVAL_MED`, `SERVAL_LOW`), unpadded wire plane length $`q_{\mathrm{wire}}`$, and 64-byte-clamped SIMD plane length $`q_{\mathrm{simd}}`$. |
| Bitwise conventions | Empty sums equal $`0`$; empty products equal $`1`$; $`0^0 = 1`$; $`i \preceq j`$ denotes bitwise submask inclusion ($`i \mathbin{\&} j = i`$). |
