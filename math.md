# Mathematical & Algorithmic Foundations of Serval (`cheetah-rateless`)

This document presents the **first-principles mathematical theory, complete algebraic proofs, concrete hex numerical examples, SIMD source-level register budgets and historical object audits, and empirical calibration ledger** behind **Serval** (`cheetah-rateless`) — a dual-mode, zero-dependency C++20 rateless and causal sliding-window erasure coding library built atop the finite-field tower architecture of [**Cheetah-RS** (`catid/cheetah`)](#ref-cheetah):

- **Mode 1 — Exact-MDS Horizon-Free Block Fountain (`FountainEncoder` / `FountainDecoder`):** Supports **$1 \le K \le 16{,}777{,}215$ ($2^{24} - 1$)** repairable source packets, arbitrary payload lengths $S \ge 1$ bytes, **0.000% extra-packet overhead ($\epsilon = 0$)** across the **full $2^{32} = 4{,}294{,}967{,}296$ field coordinate horizon** (at least $4{,}278{,}190{,}080$ distinct repairs even at $K = 2^{24} - 1$), zero-shuffle lazy field escalation across $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$, streaming `ctz` tournament encoding, $O(T + B_{\mathrm{emit}} \log B_{\mathrm{emit}})$ single-aligned-coset micro-batch emission plus selective-NACK `emit_repair_set`, and 6-diagnostic (`FountainDecodeRegime`) adaptive horizon-free Swap-Ratio decoding (separating common Block-0 transforms, per-block pruned/full dense IFFTs, dense accumulation, and $O(k_s \log^2 k_s)$ sparse-tree polynomial arithmetic across payload width $S$).
- **Mode 2 — Zero-Delay Causal Sliding-Window FEC (`StreamEncoder` / `StreamDecoder`):** Protects continuous packet streams (up to `kStreamMaxSequence = UINT64_MAX - 32`) over a causal sliding window $16 \le W \le 16{,}384$ with zero block-buffering emission delay, causal masked-Cauchy coding (MDS on any unmasked common-support Cauchy block with distinct, disjoint coordinates), Origin-Translated Subspace-Cauchy chunk transforms whose unshifted $G \le 256$ IFFTs use pure-$\mathbb{F}_{2^8}$ twiddles, single-read weighted `Flat256` coset folding, keyed-bijection parity cosets (anchor-collision-free within each permutation period of `2,048` `GF16` / `524,288` `GF32` anchors; `GF16` default across all $W$, `GF32` opt-in), and a 3-stage causal staircase decoder featuring a two-sided $V_4$-coset compressed Cauchy burst solver, dynamic multi-block Schur-complement wide staircase reduction, CSR spanning-forest cycle verification, and scoped transactional rollback (`ComponentTx` reversible log + `EvictionTx` slot/equation backups).

> **Why is Serval fast — and exact MDS in Mode 1 — across every CPU?**  
> Mode 1's exact-MDS zero-extra-packet guarantee follows directly from the fundamental polynomial root bound over any finite field ($T$ distinct evaluations uniquely determine a degree-$< T$ polynomial; §1.2). Serval's **asymptotic speed, $2^{32}$ coordinate horizon, and zero-shuffle lazy escalation** come from **iterated Artin–Schreier tower algebra**, not from any single hardware instruction: building $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$ as a nested chain of quadratic Artin–Schreier extensions with a **unit-normalized 32-dimensional tower evaluation basis $W_{32}$ built from the 8-dimensional Cantor basis** yields unit vanishing normalization ($\rho_j = \kappa_j = s'_j \equiv 1$) across all 32 stages, collapses upper unshifted transform stages into plane-decoupled $\mathbb{F}_{2^8}$ (`0.50` generic radix-2 muls/B/stage) and $\mathbb{F}_{2^{16}}$ (`0.75` muls/B/stage) arithmetic, eliminates byte shuffling across tier boundaries, and supplies $2^{32}$ distinct evaluation coordinates.

> **Architectural lineage:** All finite-field polynomials (`0x11B`, $\alpha = \mathtt{0x20}$, $\beta = \mathtt{0x2000}$), byte/element packing orders, Cantor-8 basis vectors, vanishing polynomials, GFNI affine matrix orientations, and subfield-collapsed `PhiLCH16` / `PhiLCH32` additive FFT conventions match **Cheetah-RS** (`catid/cheetah`) bit-for-bit.

---

## Table of Contents

1. [Rateless & Causal Erasure Coding from First Principles](#1-rateless--causal-erasure-coding-from-first-principles)
2. [32-Dimensional Iterated Artin–Schreier Tower & Cantor Basis](#2-32-dimensional-iterated-artinschreier-tower--cantor-basis)
3. [Subfield-Collapsed Additive FFTs (`PhiLCH16` / `PhiLCH32`), Zero-Multiply Calculus & SIMD Register Analysis](#3-subfield-collapsed-additive-ffts-philch16--philch32-zero-multiply-calculus--simd-register-analysis)
4. [Mode 1: Exact-MDS Horizon-Free Block Fountain (`FountainEncoder` / `FountainDecoder`)](#4-mode-1-exact-mds-horizon-free-block-fountain-fountainencoder--fountaindecoder)
5. [Mode 2: Zero-Delay Causal Sliding-Window FEC (`StreamEncoder` / `StreamDecoder`)](#5-mode-2-zero-delay-causal-sliding-window-fec-streamencoder--streamdecoder)
6. [Empirical Microarchitecture Calibration (`exp1`–`exp6`) & Algorithmic Optimization Ledger](#6-empirical-microarchitecture-calibration-exp1exp6--algorithmic-optimization-ledger)
7. [Primary Literature & References](#7-primary-literature--references)

---

### Notation & Global Conventions

To keep notation consistent across finite-field towers, additive FFTs, Mode 1 fountain codes, and Mode 2 causal sliding-window codes, this document adheres to the following global conventions:

| Symbol | Meaning |
| :--- | :--- |
| $\mathbb{F}_{2^b}$ = `GF(2^b)` | Binary finite field of extension degree $b \in \{8, 16, 32\}$ and cardinality $\lvert\mathbb{F}_{2^b}\rvert = 2^b$; characteristic 2 means $a + b = a - b = a \oplus b$. (Transform dimension uses $q$ or $t$; byte-plane count uses $n_p \in \{2, 4\}$; $p$ is reserved for the Mode 2 micro-coset dimension.) |
| $K, S$ | Mode 1 source block packet count ($1 \le K \le 2^{24} - 1 = 16{,}777{,}215$) and arbitrary packet payload size in bytes ($S \ge 1$, odd or aligned). |
| $T = 2^t = \operatorname{next\_pow2}(K)$ | Mode 1 dyadic Block-0 transform size ($K \le T \le 2^{24} = 16{,}777{,}216$); shortened slots $[K, T)$ carry known value $0$. |
| $L = \lceil S / 4 \rceil$, $L_{\mathrm{stride}}$ | Quarter-plane byte length per packet and 64-byte-aligned row stride $L_{\mathrm{stride}} = \operatorname{alias\_free\_row\_stride}(L, 64)$ padded to mitigate the measured 1 KiB set-aliasing pattern (rounds $L$ up to a 64 B multiple $r$, then adds $+64\,\mathrm{B}$ whenever $r \equiv 0 \pmod{1024}$). |
| $W_{24} \subset W_{32} = \mathbb{F}_{2^{32}}$ | **`kMaxTransformDim = 24`** single-block FFT subspace $V_t \subseteq W_{24} = \operatorname{span}(v_0, \dots, v_{23})$ ($T \le 2^{24}$, $1 \le K \le 16{,}777{,}215$) vs. **`kMaxTowerDim = 32`** full 32-dim coordinate horizon (unit-normalized tower evaluation basis built from the 8-dimensional Cantor basis) $W_{32} = \operatorname{span}(v_0, \dots, v_{31}) = \mathbb{F}_{2^{32}}$ ($2^{32} = 4{,}294{,}967{,}296$ coordinates, $\ge 4{,}278{,}190{,}080$ distinct repairs for every valid $K$). |
| $V_j = \operatorname{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})$ | $j$-dimensional prefix subspace of $W_{32}$ ($\lvert V_j \rvert = 2^j$; $V_0 = \{0\}$, $V_8 = \mathbb{F}_{2^8}$, $V_{16} = \mathbb{F}_{2^{16}}$, $V_{32} = \mathbb{F}_{2^{32}}$). |
| $\omega_i = \bigoplus_{j : (i \gg j)\,\&\,1} v_j$ | $\mathbb{F}_2$-linear bijection $\{0, \dots, 2^{32}-1\} \xrightarrow{\sim} \mathbb{F}_{2^{32}}$ ($\omega_0 = 0$, $\omega_{i \oplus e} = \omega_i \oplus \omega_e$). |
| $s_j(x), \rho_j, \kappa_j$ | Monic vanishing polynomial on $V_j$ ($\deg s_j = 2^j$), evaluation constant $\rho_j = s_j(v_j) = 1$, and constant formal derivative $\kappa_j = s'_j(x) = 1$ for all $0 \le j < 32$. |
| $\bar{X}_k(x) = \prod_{j : (k \gg j)\,\&\,1} s_j(x)$ | Lin–Chung–Han (LCH) monic novel polynomial basis of degree $k$ ($0 \le k < 2^{24}$ for Block-0 transforms). |
| $S_0, L_0, R_{\mathrm{set}}, e_0$ | Mode 1 surviving systematic indices $S_0 \subseteq [0, K)$, lost systematic indices $L_0 = [0, K) \setminus S_0$ ($\lvert L_0 \rvert = e_0$), and selected repair coordinates $R_{\mathrm{set}} \subset [T, 2^{32})$ ($\lvert R_{\mathrm{set}} \rvert = e_0$). |
| $L(x), R(x), A_{B'}(x)$ | Mode 1 erasure locator $L(x) = \prod_{\ell \in L_0}(x \oplus \omega_\ell)$, repair locator $R(x) = \prod_{r \in R_{\mathrm{set}}}(x \oplus \omega_r)$, and rational Swap-Ratio polynomial $A_{B'}(x) = s_t(x) R(x) / L(x)$. |
| $W, G = 2^g, B_p = 2^p$ | Mode 2 causal sliding-window width ($16 \le W \le 16{,}384$), dyadically aligned source chunk size ($16 \le G \le 256$), and parity micro-coset size ($p = 4, B_p = 16$). |
| Algebraic conventions | Empty sums equal $0$; empty products equal $1$; $\deg(0) = -\infty$; `xor` denotes bitwise integer XOR while $\oplus$ denotes characteristic-2 field addition. |

---

## 1. Rateless & Causal Erasure Coding from First Principles

### 1.1 Three Erasure-Coding Paradigms: Fixed-Rate, Rateless Fountain, and Causal Streaming

Suppose a sender transmits equal-sized $S$-byte source packets $D_0, D_1, \dots$ across an erasure channel that drops packets unpredictably (bursty wireless interference, UDP/QUIC congestion, satellite fades, or asynchronous multicast subscribers joining at arbitrary times). Three fundamentally distinct coding paradigms address different system requirements:

| Paradigm | Representative Codecs | Block Latency | Redundancy Horizon | Exact-$K$ Failure Rate ($\epsilon = 0$) | Ideal Workload |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Fixed-Rate MDS** | `cheetah`, `leopard`, `ISA-L` | Full block ($K$) | Fixed $R$ up front | **0.000%** (MDS) | Object storage, RAID, archival stripes with known $R$ |
| **Probabilistic Rateless Fountain** | `wirehair` (V1/V2), `raptorq` (RFC 6330) | Full block ($K$) | $2^{24}$ (`raptorq`, ESI `0..16,777,215`) / $2^{32}$ (`wirehair`) | Nonzero under random repair loss (RFC 6330 §5.8 requirement $\le 10^{-2}$ at $+0$, measured `0.43%`/`0.51%`; Wirehair V2 max `+1`, V1 max `+6`/`+109`) | Bulk broadcast under extreme $99\%$ scattered loss |
| **Exact-MDS Algebraic Fountain (Serval Mode 1)** | **`serval::Fountain*`** | Online stream / block ($K$) | **Full $2^{32}$** ($\ge 4.278\times 10^9$ repairs) | **0.000% exact MDS** (proven algebraically; `0 / 10,000` in each recorded $K \in \{64, 1024\}, S=1408, 50\%$ cohort) | File-over-time, multicast, NACK retransmission, bulk sync |
| **Zero-Delay Causal Sliding Window (Serval Mode 2)** | **`serval::Stream*`**, `siamese`, `CauchyCaterpillar`, `swif-codec` | **Zero** (per-packet causal emission) | Continuous session (`<= UINT64_MAX - 32`), window $W \le 16{,}384$ | **Causal masked-Cauchy:** for Serval, an unmasked common-support Cauchy block is MDS when the selected repair coordinates are distinct, source coordinates are distinct, and the two sets are disjoint; a masked system recovers all unknowns when it has full column rank (Serval staggered `GF16`: $2.11\times 10^{-5}$ at $+0$, `41/2.7M` at `+1csl`, **`0/2.7M` at `+1cov`, observed**) | Real-time media, VoIP/gaming, low-latency QUIC/UDP |

### 1.2 Polynomial Evaluation & the Exact-MDS Rateless Guarantee

A classical $(N, K)$ Reed–Solomon code ([Reed & Solomon, 1960](#ref-rs1960)) fixes $N = K + R$ distinct evaluation points $\xi_0, \dots, \xi_{N-1}$ inside a finite field $\mathbb{F}$ of size $\lvert\mathbb{F}\rvert \ge N$, interpolates the unique polynomial $P(x) \in \mathbb{F}[x]_{< K}$ satisfying $P(\xi_k) = D_k$ for $k \in [0, K)$, and evaluates $P$ at the remaining $R$ points.

**Shortened Exact-$K$ MDS Proof (Mode 1):** Let $T = \operatorname{next\_pow2}(K)$ for any $1 \le K \le 2^{24} - 1$. Mode 1 defines $P(x) \in \mathbb{F}_{2^{32}}[x]_{< T}$ (degree strictly less than $T$) by fixing the $K$ source evaluations $P(\omega_k) = D_k$ ($k \in [0, K)$) together with **$T - K$ prescribed shortened zeros** $P(\omega_m) = 0$ ($m \in [K, T)$). Any $K$ distinct valid, uncorrupted received packets (sources in $[0, K)$ and/or repairs at coordinates $T + r \in [T, 2^{32})$) supply $K$ evaluations disjoint from $[K, T)$; combined with the $T - K$ shortened zeros, they specify $P(x)$ at **$T$ pairwise-distinct points** in $\mathbb{F}_{2^{32}}$. Because any nonzero polynomial of degree $< T$ has at most $T - 1$ roots in a field, $P(x)$ is **uniquely determined with zero additional received packets ($\epsilon = 0$)** for all valid uncorrupted inputs. *(Empirical `0 / 10,000` Monte Carlo rows in `results/` independently verify the implementation against this algebraic theorem at specific $(K, S, \text{loss})$ points.)*

To deliver Serval's **two modes** — a horizon-free exact-MDS rateless fountain (Mode 1) and a zero-delay causal sliding-window codec (Mode 2) — Serval requires four algebraic properties simultaneously:

1. **Huge field capacity without small-loss tax:** Evaluating billions of distinct repair packets requires $\lvert\mathbb{F}\rvert = 2^{32}$, yet transforms whose largest base-domain index $T - 1$ and active repair coordinates lie inside Tier 1 ($\le 255$) or Tier 2 ($\le 65{,}535$) must not pay 32-bit arithmetic or shuffle overhead *(note that once $T = 65{,}536$, even the very first repair sits at `coord = 65,536` in Tier 3 $\mathbb{F}_{2^{32}}$)*. Serval solves this via **Theorem 4.1 (Zero-Shuffle Lazy Tier Escalation)** over $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$.
2. **Sub-quadratic evaluation on aligned repair ranges:** Generating an aligned repair micro-coset of size $B_{\mathrm{emit}}$ at repair index $r = 10^9$ cannot touch coordinates $[0, 10^9)$. Serval evaluates $P(x)$ on any single aligned coset in **$O(T + B_{\mathrm{emit}} \log B_{\mathrm{emit}})$** using **`w ^ 1` subtree-skipping LCH-FFT** directly in the novel polynomial basis; for arbitrary NACK lists (`emit_repair_set`), cost is grouping and sorting plus the sum of the selected per-block target-transform (or cost-selected transposed sparse evaluation) costs, writing only the requested outputs.
3. **Horizon-independent decoding:** Classical LCH erasure decoders ([Chen et al., 2026](#ref-it2026)) allocate scratch proportional to the highest received coordinate $N_{\mathrm{par}} = O(\max \mathrm{coord})$ — impossible when a late-joining receiver catches packets at `coord = 1,000,000,000`. Serval's **Theorem 4.2 (Horizon-Free Swap-Ratio Decoding)** decodes any $K$ packets from anywhere in $[0, 2^{32})$ with workspace completely independent of `max_packet_id` (packet slabs + per-thread scratch + $K(\lceil\log_2 K\rceil + 2) + (2K + 1)$ scalar tree coefficient elements + $4T(\log_2 T + 2)$ sparse frequency-pool elements, plus node metadata/temporaries; see §4.6).
4. **Zero-delay causal streaming without block boundaries:** When packets must be protected *as they are generated* (Mode 2), waiting for $K$ packets to form a block adds unacceptable latency. Serval's **Theorem 5.1 (Origin-Translated Subspace-Cauchy Factorization)** decomposes a sliding window into dyadic chunks ($G \le 256$) whose unshifted transforms use pure-$\mathbb{F}_{2^8}$ twiddles (`0.50` generic muls/B/stage) while emitting causal Cauchy parities instantaneously on every packet arrival.

### 1.3 Block Setup, Per-Repair Work, and Measured Crossovers: Algebraic LCH, Wirehair, and RaptorQ

Probabilistic fountain codes like **RaptorQ** ([RFC 6330](#ref-rfc6330)) and **Wirehair** ([Taylor, Wirehair](#ref-wirehair)) use inactivation-decoding pre-codes: RaptorQ combines binary LDPC constraints with dense HDPC constraints over $\mathbb{F}_{256}$, and Wirehair combines binary peeling and mixing rows with a small $\mathrm{GF}(256)$ heavy submatrix. After intermediate symbols are available, generating a degree-$d$ repair takes $O(d)$ symbol operations, or $O(dS)$ byte work; block preprocessing depends on the codec and solver. Comparing their behavior against Serval's algebraic `PhiLCH16` / `PhiLCH32` reveals a sharp, honest engineering tradeoff:

1. **Exact MDS ($\epsilon = 0$) vs. probabilistic rank deficits:** Receiving all $K$ systematic symbols trivially incurs zero failure for any systematic code, but under random repair loss Wirehair and RaptorQ carry a nonzero exact-$K$ failure probability: RFC 6330 §5.8 specifies a decoder performance requirement $P_{\text{fail}}(+0) \le 10^{-2}$ under its stated random-ESI conditions (and our `2026-12-09` `results/competitors/mode1_montecarlo.csv` observed `0.43%` at $K = 64$ and `0.51%` at $K = 1024$); Wirehair V2 needed up to `+1` extra symbol in those runs and on `late_join_1m`, while Wirehair V1 reached maximum overheads of `+6` and `+109`. Serval is **100% deterministic exact MDS** (proven algebraically in §1.2, with `0 / 10,000` failures in each recorded $(K \in \{64, 1024\}, S = 1408\,\mathrm{B}, 50\%)$ cohort).
2. **Hard $K$ and ESI ceilings:** RFC 6330 RaptorQ caps $K \le 56{,}403$ and encoding symbol IDs at 24 bits (`0..16,777,215` inclusive, $< 2^{24}$), and Wirehair V1/V2 supports $2 \le K \le 64{,}000$. Serval supports **$1 \le K \le 16{,}777{,}215$** ($262\times$ larger blocks) and **$2^{32}$** distinct coordinates.
3. **Cache locality, setup latency, and honest mid-loss comparison:** In sparse-graph fountain encoders, generating the intermediate symbols requires an upfront sparse+dense block solve whose cost depends on the codec and solver. In the `2026-12-09` recorded runs ([`results/competitors/mode1_fountain.csv`](results/competitors/mode1_fountain.csv), `5%` rows), Wirehair V1/V2 setup took `35.295 / 36.702 ms` at $K = 1024, S = 64\,\mathrm{KiB}$ and `101.8 / 88.6 ms` at $K = 50{,}000, S = 1408\,\mathrm{B}$, while RaptorQ's setup column measures encoding-plan generation (`0.684 ms` at $K = 1024$ with its actual `65,528 B` symbol; `94.2 ms` at $K = 50{,}000$). Serval's structured radix-4/radix-8 butterflies stream sequentially in cache with incremental streaming setup (`ctz` tournament tree) and scale across multi-core workloads — e.g., at $K = 1024, S = 1408\,\mathrm{B}$ (`results/competitors/serval_mode1.csv`, `AVX-512+GFNI` 1T), Serval achieves `12.29 GB/s` encode / `4.26 GB/s` decode at `5%` loss and `6.97 GB/s` encode / `2.69 GB/s` decode at `50%` loss *(separate post-Wave-1 pinned-core runs reported `10.00 GB/s` encode and `5.42 GB/s` decode at `50%` loss, pending the final idle sweep CSV)*. On some large-block 1-core `50%` decode cells in the pre-Wave-1 CSV, Wirehair V2 remained ahead (e.g., `K = 4096, S = 1408 B, 50%` 1T `AVX-512+GFNI`: pre-Wave-1 CSV Serval `1.3501 GB/s` vs. Wirehair V2 `1.9463 GB/s`, with a separate post-Wave-1 pinned-core run reporting `3.240 GB/s`).
4. **Honest tradeoff — Extreme $99\%$ scattered loss:** Under $99\%$ independent packet loss (only $1\%$ survival), the expected transmitted count to collect $K$ packets is $100K$, spanning roughly **$99K / T$ disjoint repair blocks** after the systematic prefix (e.g., $\sim 99$ blocks at power-of-two $K = T$, or $\sim 50$ blocks at $K = 32{,}769, T = 65{,}536$) with $\sim 1\%$ density per block. Binary $O(N)$ codes like Wirehair (which combine sparse random XOR rows with a small dense $\mathbb{F}_{2^8}$ heavy-row core) evaluate each scattered repair independently in $O(\bar{d})$ row operations, independent of how many blocks the repairs span. By contrast, algebraic LCH must evaluate or merge across those scattered repair blocks (costing $O(k_s \log^2 k_s)$ polynomial arithmetic in Regime C decode). Even with Serval's mask-geometry cost selector and `max_leaf = 8` subproduct tree, **Wirehair remains substantially faster at $99\%$ scattered loss** — e.g., in the `2026-12-09` 1-core `AVX-512+GFNI` comparison at $K = 4{,}096, S = 1408\,\mathrm{B}, 99\%$ loss, recorded encode/decode rates are `0.1072 / 0.1757 GB/s` for Serval vs. `2.2221 / 1.2300 GB/s` for Wirehair V1 reuse (`~20.7×` encode / `~7.00×` decode; at $K = 50{,}000$, Wirehair V1's encode ratio grows to `~29.4×` while its decode ratio is `~6.47×`, and $K = 65{,}536$ is `unsupported_K` for Wirehair). This is a genuine algebraic boundary documented candidly throughout Serval's benchmarks and documentation.

---

## 2. 32-Dimensional Iterated Artin–Schreier Tower & Cantor Basis

In characteristic-2 binary fields $\mathbb{F}_{2^b}$:
- Addition and subtraction coincide and equal bitwise XOR: $a + b = a - b = a \oplus b$, with $a \oplus a = 0$.
- The **Freshman's Dream** holds identically: $(a \oplus b)^{2^k} = a^{2^k} \oplus b^{2^k}$ for every integer $k \ge 0$.
- The **Frobenius map** $\phi_k(x) := x^{2^k}$ is a field automorphism (simultaneously $\mathbb{F}_2$-linear and multiplicative).

Serval constructs a **three-tier iterated Artin–Schreier tower** $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$ identical to **Cheetah-RS** ([Taylor, `catid/cheetah`](#ref-cheetah)), and extends its unit-normalized tower evaluation basis (built from the 8-dimensional Cantor basis) from 24 dimensions ($W_{24}$) to **all 32 dimensions ($W_{32} = \mathbb{F}_{2^{32}}$)** to unlock the full $2^{32}$ rateless coordinate horizon.

```mermaid
flowchart BT
    F2["GF(2) = {0, 1}  (bits / XOR)"]
    F4["GF(4) = {0x00, 0x01, 0xBC, 0xBD}  (z^2 + z + 1 = 0)"]
    F8["Tier 1: GF(2^8) = GF(2)[x] / (0x11B)  (1 byte, 256 coords, 0.50 mul/B/stage)"]
    F16["Tier 2: GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20)  (2 bytes, 65,536 coords, 0.75 mul/B/stage)"]
    F32["Tier 3: GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000)  (4 bytes, 2^32 = 4.29B coords, 1.125 mul/B/stage)"]
    F2 -->|"deg 2"| F4
    F4 -->|"deg 4"| F8
    F8 -->|"Artin-Schreier: alpha = 0x20, Tr(alpha) = 1, phi_8(u) = u + 1"| F16
    F16 -->|"Artin-Schreier: beta = 0x2000 = alpha*u, delta(beta) = u, phi_16(v) = v + 1"| F32
```

### 2.1 Tier 1: Base Field $\mathbb{F}_{2^8}$ (`0x11B`), $\mathbb{F}_4$, Cantor-8 Basis & GFNI Orientation

The base field is the standard AES binary field:

```math
\mathbb{F}_{2^8} \;=\; \mathbb{F}_2[x] \,/\, (x^8 + x^4 + x^3 + x + 1) \qquad (\text{hex } \mathtt{0x11B}),
```

matching x86 GFNI `vgf2p8mulb` (`_mm256_gf2p8mul_epi8` / `_mm512_gf2p8mul_epi8`) bit-for-bit.

- **Primitive element:** $g = \mathtt{0x03}$ (multiplicative order $255 = 3 \cdot 5 \cdot 17$).
- **Embedded subfield $\mathbb{F}_4 \subset \mathbb{F}_{2^8}$:**
  ```math
  \mathbb{F}_4 \;=\; \{ \mathtt{0x00},\; \mathtt{0x01},\; \zeta_4 = \mathtt{0xBC} = g^{170},\; \zeta_4^2 = \mathtt{0xBD} = g^{85} \},
  \qquad \zeta_4^2 \oplus \zeta_4 \oplus 1 = 0, \quad \zeta_4^3 = 1.
  ```
- **Absolute trace:** $\operatorname{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(a) := \bigoplus_{r=0}^{7} a^{2^r} \in \{0, 1\}$. Since $\operatorname{Tr}(a^2 \oplus a) = 0$, the trace partitions $\mathbb{F}_{2^8}$ into the 128-element Artin–Schreier image $H_0 = \{z : \operatorname{Tr}(z) = 0\}$ and its coset $H_1 = \{z : \operatorname{Tr}(z) = 1\}$. The smallest nonzero trace-1 element in `0x11B` is **$\alpha = x^5 = \mathtt{0x20}$**.
- **Canonical 8-bit Cantor basis ([Cantor, 1989](#ref-cantor1989)):** Solving $e_0 = 1$, $e_k^2 \oplus e_k = e_{k-1}$ ($k = 1, \dots, 7$) in `0x11B` gives:
  ```math
  \mathrm{cb}_8 \;=\; [\,\mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0x5C},\; \mathtt{0x0C},\; \mathtt{0xAE},\; \mathtt{0x5A},\; \mathtt{0x0E},\; \mathtt{0x84}\,],
  ```
  with $e_1 = \zeta_4 = \mathtt{0xBC}$, $\operatorname{span}_{\mathbb{F}_2}(e_0, \dots, e_6) = H_0$, and $\operatorname{Tr}(e_7) = \operatorname{Tr}(\mathtt{0x84}) = 1$.
- **GFNI `vgf2p8affineqb` Matrix Orientation:** Under `_mm{256,512}_gf2p8affine_epi64_epi8(x, M, imm8)`, output bit $i \in \{0, \dots, 7\}$ ($0 = \text{LSB}$, $7 = \text{MSB}$) is:
  ```math
  \mathrm{out}[i] \;=\; \operatorname{parity}\!\big(M.\mathrm{byte}[7 - i] \;\&\; x\big) \;\oplus\; \mathrm{imm8}[i], \qquad M.\mathrm{byte}[k] = (M \gg 8k) \;\&\; \mathtt{0xFF}.
  ```
  For constant multiplication $x \mapsto c \cdot x$ (`imm8 = 0`), bit $k$ of row $M.\mathrm{byte}[7 - i]$ equals bit $i$ of $c \cdot (1 \ll k)$. Golden `gf8_affine_matrix(c)` vectors (`0x00`, `0x01`, `0x02` compile-time asserted alongside an `0x83` multiplication test in `include/cheetah_rateless/tower.hpp`; `0xBC` independently Python-verified):

  | Multiplier $c$ | Exact 64-bit `vgf2p8affineqb` Matrix `gf8_affine_matrix(c)` |
  | :--- | :--- |
  | `0x00` | `0x0000000000000000ULL` |
  | `0x01` (identity) | `0x0102040810204080ULL` |
  | `0x02` ($x \mapsto \mathtt{0x02}\cdot x \bmod \mathtt{0x11B}$) | `0x8081028488102040ULL` |
  | `0xBC` ($\zeta_4 \in \mathbb{F}_4$) | `0x9AAE5D21D9B366CDULL` |

### 2.2 Tier 2: Quadratic Artin–Schreier Extension $\mathbb{F}_{2^{16}}$ ($\alpha = \mathtt{0x20}$)

Because $\operatorname{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\mathtt{0x20}) = 1$, $u^2 + u + \alpha$ has no root in $\mathbb{F}_{2^8}$ (any root $r$ would satisfy $0 = \operatorname{Tr}(r^2 \oplus r) = \operatorname{Tr}(\alpha) = 1$, contradiction), defining the degree-2 tower extension:

```math
\mathbb{F}_{2^{16}} \;=\; \mathbb{F}_{2^8}[u] \,/\, (u^2 + u + \mathtt{0x20}), \qquad a = a_0 + a_1 u \;\longleftrightarrow\; \mathrm{uint16\_t}(a_0) \mid (\mathrm{uint16\_t}(a_1) \ll 8).
```

- **Subfield embedding:** $\mathbb{F}_{2^8}$ embeds directly at $a_1 = 0$ with zero bit permutation.
- **Primitive generator (`src/internal/core/tower_tables.cpp`):** The smallest primitive element $\ge 256$ in $\mathbb{F}_{2^{16}}$ (order $65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257$) is **$g_{16} = \mathtt{0x0108} = \mathtt{0x08} + u$**, powering the cached `Gf16LogExpTables` (`log_table[65536]`, `exp_table[131072]`; one thread initializes; contenders briefly spin, then yield, then sleep between readiness checks on POSIX and Windows; a ready hit takes one acquire load).
- **1-XOR Frobenius $\phi_8(a) = a^{2^8}$ (for $\mathbb{F}_{2^{16}}$ input), Trace, Norm, and Inverse:** Iterating $u^2 = u \oplus \alpha$ eight times gives $u^{2^8} = u \oplus \operatorname{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = u \oplus 1$, yielding on $\mathbb{F}_{2^{16}}$ *(for full $\mathbb{F}_{2^{32}}$ inputs, $\phi_8$ adds the $\alpha b_3$ term derived in §2.3)*:
  ```math
  \phi_8(a_0 + a_1 u) = (a_0 \oplus a_1) + a_1 u, \qquad
  \operatorname{Tr}_{16/8}(a) = a \oplus \phi_8(a) = a_1, \qquad
  \operatorname{Tr}_{16/2}(a) = \operatorname{Tr}_8(a_1),
  ```
  ```math
  N_{16/8}(a) = a \cdot \phi_8(a) = a_0(a_0 \oplus a_1) \oplus \alpha\, a_1^2 \in \mathbb{F}_{2^8}, \qquad
  a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)} = (a_0 \oplus a_1) N^{-1} + (a_1 N^{-1}) u \quad (a \neq 0).
  ```
- **Pre-Folded 3-Multiply Karatsuba & 15 Twiddle Classes (`14` Special + `General`):** Expanding $(a_0 + a_1 u)(w_0 + w_1 u) \bmod (u^2 + u + \alpha)$ and precomputing $(K_0, K_1, K_2) := (w_0,\; \alpha w_1,\; w_0 \oplus w_1) \in \mathbb{F}_{2^8}^3$ for any constant twiddle $w$ gives:
  ```math
  p_0 = a_0 K_0, \qquad p_1 = a_1 K_1, \qquad p_2 = (a_0 \oplus a_1) K_2, \qquad
  a \cdot w = (p_0 \oplus p_1) + (p_0 \oplus p_2)\, u.
  ```
  Every general $\mathbb{F}_{2^{16}}$ constant product costs **3 $\mathbb{F}_{2^8}$ multiplies + 3 XORs** (`3/4 = 0.75` generic radix-2 $\mathbb{F}_{2^8}$ muls/B/stage across a 4-byte butterfly pair). Whenever $w_1 = 0$ (a **subfield scalar** $w \in \mathbb{F}_{2^8}$), the product decouples into $(a_0 K_0, a_1 K_0)$ — just **2 $\mathbb{F}_{2^8}$ multiplies and 0 overhead XORs** (`1/2 = 0.50` muls/B/stage). Because $\operatorname{Tr}(\alpha) = 1 \implies \alpha \notin \{0, 1\}$, the conditions $w_1 = 1$ and $K_1 = \alpha w_1 = 1$ are mutually exclusive, partitioning all $65{,}536$ elements of $\mathbb{F}_{2^{16}}$ into **15 exact `Twiddle16Kind` classes (`14` special + `General`)**: `Zero`, `One`, `Subfield`, `ImaginaryUnitW1`, `ImaginaryUnitK1`, `Imaginary`, `DiagonalUnit`, `DiagonalUnitK1`, `Diagonal`, `UnitK0K1`, `UnitK1K2`, `UnitK0`, `UnitK1`, `UnitK2`, and `General` (`include/cheetah_rateless/tower.hpp`).

> **Worked Hex Example ($\mathbb{F}_{2^{16}}$ Karatsuba & Norm Inverse):**  
> Let $a = \mathtt{0x8357} = \mathtt{0x57} + \mathtt{0x83}\,u$ and constant $w = \mathtt{0xA431} = \mathtt{0x31} + \mathtt{0xA4}\,u$.
> 1. *Pre-folded constants:* $K_0 = \mathtt{0x31}$, $K_1 = \mathtt{0x20}\cdot\mathtt{0xA4} = \mathtt{0x47}$, $K_2 = \mathtt{0x31} \oplus \mathtt{0xA4} = \mathtt{0x95}$.
> 2. *3-mul Karatsuba:* $p_0 = \mathtt{0x57}\cdot\mathtt{0x31} = \mathtt{0x5E}$, $p_1 = \mathtt{0x83}\cdot\mathtt{0x47} = \mathtt{0x29}$, $p_2 = (\mathtt{0x57}\oplus\mathtt{0x83})\cdot\mathtt{0x95} = \mathtt{0xD4}\cdot\mathtt{0x95} = \mathtt{0x7F}$.  
>    Product: $r_0 = \mathtt{0x5E}\oplus\mathtt{0x29} = \mathtt{0x77}$, $r_1 = \mathtt{0x5E}\oplus\mathtt{0x7F} = \mathtt{0x21} \implies a \cdot w = \mathtt{0x2177}$.
> 3. *Norm inverse of $a$:* $\phi_8(a) = (\mathtt{0x57}\oplus\mathtt{0x83}) + \mathtt{0x83}\,u = \mathtt{0x83D4}$; $N_{16/8}(a) = \mathtt{0x57}\cdot\mathtt{0xD4} \oplus \mathtt{0x20}\cdot\mathtt{0x83}^2 = \mathtt{0x02}$; $N^{-1} = \mathtt{0x02}^{-1} = \mathtt{0x8D}$; $a^{-1} = (\mathtt{0xD4}\cdot\mathtt{0x8D}) + (\mathtt{0x83}\cdot\mathtt{0x8D})\,u = \mathtt{0xCC6A}$ (check: $\mathtt{0x8357}\cdot\mathtt{0xCC6A} = \mathtt{0x0001}$).

### 2.3 Tier 3: Iterated Quadratic Extension $\mathbb{F}_{2^{32}}$ ($\beta = \mathtt{0x2000}$) & 3-Log Multiplication

Setting $\beta := \alpha u = \mathtt{0x2000} \in \mathbb{F}_{2^{16}}$, we have $\operatorname{Tr}_{16/2}(\beta) = \operatorname{Tr}_8(\alpha) = 1$, so $v^2 + v + \beta$ is irreducible over $\mathbb{F}_{2^{16}}$:

```math
\mathbb{F}_{2^{32}} \;=\; \mathbb{F}_{2^{16}}[v] \,/\, (v^2 + v + \mathtt{0x2000}), \qquad
A = A_0 + A_1 v = (b_0 + b_1 u) + (b_2 + b_3 u) v \;\longleftrightarrow\; \mathrm{uint32\_t}(A_0) \mid (\mathrm{uint32\_t}(A_1) \ll 16).
```

- **Sparse Frobenius $\phi_8$ and $\phi_{16}$:** Expanding $\delta(\beta) := \bigoplus_{r=0}^{7} (\alpha u)^{2^r} = u\operatorname{Tr}_8(\alpha) \oplus \bigoplus_{0 \le i < r \le 7} \alpha^{2^i + 2^r}$ gives $e_2(\alpha, \dots, \alpha^{128}) = 0$ identically for $\alpha = \mathtt{0x20}$, so $\delta(\beta) = u$. Hence:
  ```math
  \phi_8(v) = v \oplus u, \qquad \phi_{16}(v) = \phi_8^2(v) = v \oplus 1, \qquad \phi_8(uv) = (u \oplus 1)(v \oplus u) = uv \oplus v \oplus \alpha,
  ```
  ```math
  \phi_8(b_0, b_1, b_2, b_3) = (b_0 \oplus b_1 \oplus \alpha b_3,\; b_1 \oplus b_2,\; b_2 \oplus b_3,\; b_3), \qquad
  \phi_{16}(A_0 + A_1 v) = (A_0 \oplus A_1) + A_1 v.
  ```
- **Recursive Quadratic Norm & Inverse:**
  ```math
  N_{32/16}(A) = A \cdot \phi_{16}(A) = A_0(A_0 \oplus A_1) \oplus \beta A_1^2 \in \mathbb{F}_{2^{16}}, \qquad
  A^{-1} = \frac{\phi_{16}(A)}{N_{32/16}(A)} \quad (A \neq 0).
  ```
  Inverting any nonzero $\mathbb{F}_{2^{32}}$ element descends recursively $\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}$ with **no lookup table indexed by a full $\mathbb{F}_{2^{32}}$ element**.
- **2-Level Pre-Folded Karatsuba (`LinTw32`):** For constant $W = W_0 + W_1 v$, precomputing $m_0 = \mathrm{tw}_{16}(W_0)$, $m_1 = \mathrm{tw}_{16}(\beta W_1)$, and $m_2 = \mathrm{tw}_{16}(W_0 \oplus W_1)$ yields 9 $\mathbb{F}_{2^8}$ bytes enabling general $\mathbb{F}_{2^{32}}$ constant multiplication in **9 $\mathbb{F}_{2^8}$ multiplies** (`9 / 8 = 1.125` muls/B/stage across an 8-byte butterfly pair).
- **Fast Runtime 3-Log Multiplication (`gf32_mul_log`):** For scalar locator/subproduct-tree arithmetic, Serval uses the cached `Gf16LogExpTables` (**`131,072`**-entry `exp_table[0..131071]`, `65,536`-entry `log_table[0..65535]`) with folded $\log(\beta) = \log(\mathtt{0x2000}) = 5{,}445$, defining each limb product as $0$ whenever either operand is $0$ and otherwise:
  ```math
  p = A_0 B_0, \qquad q = \beta A_1 B_1 = \exp\!\big((\log A_1 + \log B_1 + 5{,}445) \bmod 65{,}535\big), \qquad r = (A_0 \oplus A_1)(B_0 \oplus B_1),
  ```
  returning $(p \oplus q) + (p \oplus r)\,v$ via **three $\mathbb{F}_{2^{16}}$ log-domain limb products with the $\beta$ factor folded into the exponent** (versus up to 15 nonzero $\mathbb{F}_{2^8}$ multiplies in the generic two-variable tower schedule in `include/cheetah_rateless/tower.hpp`). Because $\max(\log A_1 + \log B_1 + \log \beta) = 65{,}534 + 65{,}534 + 5{,}445 = 136{,}513$ exceeds the `131,070` ($= 2 \cdot 65{,}535$) reduction threshold of the 131,072-entry table, `gf32_mul_log` guards `if (s >= 131070u) s -= 65535u;` — and hoisted-twiddle FFT loops pre-reduce $(\log W_1 + \log \beta) \bmod 65{,}535$ once per group so inner butterfly sums stay $\le 131{,}068 < 131{,}070$, eliminating the `>= 131,070` reduction branch on every inner butterfly (retaining only the zero-operand check).

> **Worked Hex Example ($\mathbb{F}_{2^{32}}$ Frobenius & Recursive Norm Inverse):**  
> Let $A = \mathtt{0x05128357} = \mathtt{0x8357} + \mathtt{0x0512}\,v$.  
> $\phi_{16}(A) = (\mathtt{0x8357}\oplus\mathtt{0x0512}) + \mathtt{0x0512}\,v = \mathtt{0x05128645}$; $N_{32/16}(A) = \mathtt{0x8357}\cdot\mathtt{0x8645} \oplus \mathtt{0x2000}\cdot\mathtt{0x0512}^2 = \mathtt{0xEE56} \in \mathbb{F}_{2^{16}}$; $N^{-1} = \mathtt{0xEE56}^{-1} = \mathtt{0x8955}$; $A^{-1} = (\mathtt{0x8645}\cdot\mathtt{0x8955}) + (\mathtt{0x0512}\cdot\mathtt{0x8955})\,v = \mathtt{0xC06B0B89}$ (check: $\mathtt{0x05128357}\cdot\mathtt{0xC06B0B89} = \mathtt{0x00000001}$).

### 2.4 Theorem 2.1: Transform Subspace $W_{24}$ vs. Full 32-Dimensional Horizon $W_{32}$ & Triple Subfield Collapse

It is essential to distinguish the two nested dimensions of Serval's tower (`include/cheetah_rateless/types.hpp`):

- **Transform Subspace $W_{24}$ (`kMaxTransformDim = 24`):** Single-block additive FFT domains $V_t$ ($T = 2^t \le 2^{24} = 16{,}777{,}216$) lie inside $W_{24} = \operatorname{span}_{\mathbb{F}_2}(v_0, \dots, v_{23}) = \{b_0 + b_1 u + b_2 v\}$, capping Mode 1 source block size at $1 \le K \le 2^{24} - 1 = 16{,}777{,}215$ (matching Cheetah-RS's `PhiLCH32` transform ceiling).
- **Full Coordinate Horizon $W_{32}$ (`kMaxTowerDim = 32`):** To give Mode 1 a **full $2^{32} = 4{,}294{,}967{,}296$ rateless packet horizon** — yielding at least $2^{32} - 2^{24} = 4{,}278{,}190{,}080$ distinct repair coordinates even at $K = 2^{24} - 1$ — Serval extends the ordered $\mathbb{F}_2$-basis across **all 32 dimensions** of $\mathbb{F}_{2^{32}}$:

```math
v_j = \mathrm{cb}_8[j], \qquad
v_{8 + j} = \mathrm{cb}_8[j]\,u = \mathrm{cb}_8[j] \ll 8, \qquad
v_{16 + j} = \mathrm{cb}_8[j]\,v = \mathrm{cb}_8[j] \ll 16, \qquad
v_{24 + j} = \mathrm{cb}_8[j]\,u v = \mathrm{cb}_8[j] \ll 24 \qquad (0 \le j < 8).
```

The evaluation bijection $\omega_i := \bigoplus_{j : (i \gg j)\,\&\,1} v_j$ maps $\{0, \dots, 2^{32}-1\} \xrightarrow{\sim} \mathbb{F}_{2^{32}}$ by applying the 256-byte Cantor-8 LUT independently to each of the 4 bytes of `idx` (with exact byte-wise inverse `omega32_index`). For example, $\bigoplus_{j=0}^{7} \mathrm{cb}_8[j] = \mathtt{0x93}$, so the maximum 32-bit coordinate maps to:

```math
\omega_{32}(\mathtt{0xFFFFFFFF}) \;=\; \mathtt{0x93939393}, \qquad
\omega_{32}(2^{16}) = \mathtt{0x00010000} = v, \qquad
\omega_{32}(2^{24}) = \mathtt{0x01000000} = uv.
```

Define the Artin–Schreier vanishing polynomials recursively by $s_0(x) = x$, $s_{j+1}(x) = s_j(x)^2 \oplus s_j(x)$ ($j \ge 0$).

> **Theorem 2.1 (Full 32-Dimensional Artin–Schreier Vanishing & Triple Subfield Collapse).**  
> *Over the tower $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$ with full 32-dimensional basis $v_0, \dots, v_{31}$:*
> 1. **Linearity & Lucas Monomial Expansion:** *Every $s_j(x)$ is a monic $\mathbb{F}_2$-linearized polynomial of degree $2^j$ with coefficients strictly in $\mathbb{F}_2$:*
>    ```math
>    s_j(x) \;=\; \sum_{r=0}^{j} \left[\binom{j}{r} \bmod 2\right] x^{2^r} \;=\; \bigoplus_{\substack{0 \le r \le j \\ (r \,\&\, j) = r}} x^{2^r}.
>    ```
>    *In particular, $s_8(x) = x^{2^8} \oplus x$, $s_{16}(x) = x^{2^{16}} \oplus x$, $s_{24}(x) = s_8(s_{16}(x)) = x^{2^{24}} \oplus x^{2^{16}} \oplus x^{2^8} \oplus x$, and $s_{32}(x) = x^{2^{32}} \oplus x \equiv 0$ on $\mathbb{F}_{2^{32}}$.*
> 2. **Exact Subfield Projections & Seam Composition:** *For every $A = (b_0 + b_1 u) + (b_2 + b_3 u)v = A_0 + A_1 v \in \mathbb{F}_{2^{32}}$:*
>    ```math
>    s_8(a_0 + a_1 u) = a_1 \in \mathbb{F}_{2^8}, \qquad
>    s_{16}(A_0 + A_1 v) = A_1 \in \mathbb{F}_{2^{16}}, \qquad
>    s_{24}(A) = s_8(s_{16}(A)) = b_3 = (A \gg 24) \in \mathbb{F}_{2^8},
>    ```
>    *and composition holds identically across all three tower seams for every $r \ge 0$:*
>    ```math
>    s_{8+r}(x) = s_r(s_8(x)), \qquad s_{16+r}(x) = s_r(s_{16}(x)), \qquad s_{24+r}(x) = s_r(s_{24}(x)) = s_r(x \gg 24).
>    ```
> 3. **Triangular Cantor Orthogonality & Unit Derivatives Across All 32 Stages:** *Although the one-step Cantor chain $v_k^2 \oplus v_k = v_{k-1}$ fails beyond the first byte (at the seams $k \in \{8, 16, 24\}$ and also inside upper bytes, e.g. $s_1(v_9) = \mathtt{014A} \neq v_8$), the following triangular identities hold for all $528$ pairs $0 \le k \le j < 32$ (compile-time proved via `static_assert(verify_tower_cantor32_constexpr())` in `include/cheetah_rateless/tower.hpp`):*
>    ```math
>    s_j(v_k) \;=\; \delta_{j, k} \;=\; \begin{cases} 0 & k < j, \\ 1 & k = j, \end{cases}
>    \qquad \rho_j := s_j(v_j) = 1, \qquad \kappa_j := s'_j(x) = 1.
>    ```
>    *Consequently $s_j(x) = \prod_{z \in V_j}(x \oplus z)$ is the exact monic vanishing polynomial of $V_j$ for every $0 \le j \le 32$.*
> 4. **Universal $\mathbb{F}_4$-Decoupled Pairing:** *For every even stage $2r$ ($r = 0, \dots, 15$), $s_{2r}(v_{2r+1}) = \mathtt{0xBC} = \zeta_4 \in \mathbb{F}_4 \setminus \{0, 1\}$.*

**Proof.**
1. Induction on $j$: $s_0(x) = x = \binom{0}{0} x^{2^0}$. Squaring in characteristic 2 shifts $r \mapsto r + 1$, giving $s_{j+1}(x) = \bigoplus_r [\binom{j}{r-1} + \binom{j}{r}] x^{2^r} = \bigoplus_{r=0}^{j+1} \binom{j+1}{r} x^{2^r}$ by Pascal's identity, and Lucas's theorem yields $\binom{j}{r} \equiv 1 \pmod{2} \iff (r \,\&\, j) = r$. Since $8 = 2^3, 16 = 2^4, 32 = 2^5$ have Hamming weight 1 and $24 = (11000)_2$ has submasks $\{0, 8, 16, 24\}$, the explicit formulas follow immediately. Each $x^{2^r}$ is $\mathbb{F}_2$-linear, so $s_j(x \oplus y) = s_j(x) \oplus s_j(y)$.
2. By Sections 2.2–2.3, $s_8(a_0 + a_1 u) = \phi_8(a) \oplus a = a_1$ on $\mathbb{F}_{2^{16}}$, and $s_{16}(A_0 + A_1 v) = \phi_{16}(A) \oplus A = A_1$ on $\mathbb{F}_{2^{32}}$. Therefore $s_{24}(A) = s_8(s_{16}(A)) = s_8(b_2 + b_3 u) = b_3 = A \gg 24 \in \mathbb{F}_{2^8}$. Iterating the map $y \mapsto y^2 \oplus y$ $r$ times on $s_8, s_{16}, s_{24}$ yields all three seam composition identities identically on $\mathbb{F}_{2^{32}}$.
3. Direct verification on $\mathrm{cb}_8$ establishes $s_j(v_k) = \delta_{j,k}$ ($0 \le k \le j < 8$) and $s_{2q}(v_{2q+1}) = \mathtt{0xBC}$ ($q \in \{0,1,2,3\}$).
   - For $j = 8 + r$ ($0 \le r < 8$): if $k < 8$, $v_k \in \mathbb{F}_{2^8} \implies s_8(v_k) = 0 \implies s_{8+r}(v_k) = 0$; if $k = 8 + m$ ($0 \le m \le r$), $s_8(v_{8+m}) = \mathrm{cb}_8[m] = v_m$, so $s_{8+r}(v_{8+m}) = s_r(v_m) = \delta_{r,m}$.
   - For $j = 16 + r$ ($0 \le r < 8$): $s_{16}(v_k) = 0$ for all $k < 16$, and for $k = 16 + m$ ($0 \le m \le r$), $s_{16}(v_{16+m}) = v_m$, so $s_{16+r}(v_{16+m}) = s_r(v_m) = \delta_{r,m}$.
   - For $j = 24 + r$ ($0 \le r < 8$): every $v_k$ with $k < 24$ has byte-3 $b_3 = 0 \implies s_{24}(v_k) = 0 \implies s_{24+r}(v_k) = 0$, while for $k = 24 + m$ ($0 \le m \le r$), $v_{24+m} = \mathrm{cb}_8[m] \ll 24$ has $s_{24}(v_{24+m}) = v_m$, giving $s_{24+r}(v_{24+m}) = s_r(v_m) = \delta_{r,m}$!
   Since $s_j(V_j) = \{0\}$ and $s_j$ is monic of degree $2^j = \lvert V_j \rvert$, $s_j(x) = \prod_{z \in V_j}(x \oplus z)$. Differentiating $s_j(x) = x \oplus \bigoplus_{r \ge 1, (r\&j)=r} x^{2^r}$ annihilates every even power $x^{2^r}$ ($r \ge 1$) in characteristic 2, proving $s'_j(x) \equiv 1$ across all 32 stages.
4. For $r = 4q + m$ ($q \in \{0, 1, 2, 3\}$, $m \in \{0, 1, 2, 3\}$), seam composition gives $s_{8q + 2m}(v_{8q + 2m + 1}) = s_{2m}(s_{8q}(v_{8q + 2m + 1})) = s_{2m}(v_{2m+1}) = \mathtt{0xBC}$. ■

> **Important Quantifier & Tower-Seam Caution:** Identity (3) holds **strictly on the lower triangle $0 \le k \le j < 32$** — unrestricted $s_j(v_k) = \delta_{j,k}$ already fails at $s_0(v_1) = \mathtt{0xBC} \neq 0$. Similarly, the single-step Cantor shift $s_1(v_k) = v_{k-1}$ does **not** hold above $k = 7$ (neither at the tower seams, e.g. $s_1(v_8) = u^2 \oplus u = \alpha = \mathtt{0x20} \neq v_7 = \mathtt{0x84}$, nor at higher indices, e.g. $s_1(v_9) = \mathtt{0x014A} \neq v_8 = \mathtt{0x0100}$). All proofs using Serval's tower-basis identities rely strictly on the exact seam composition $s_{8q + r} = s_r \circ s_{8q}$ and the lower-triangular orthogonality of Theorem 2.1.

### 2.5 Why Iterated Quadratic $\mathbb{F}_{2^{32}}$ Beats Cubic $\mathbb{F}_{2^{24}}$ ($16 \nmid 24$)

A 24-bit field $\mathbb{F}_{2^{24}}$ cannot contain $\mathbb{F}_{2^{16}}$ as a subfield because $16 \nmid 24$ (a binary subfield $\mathbb{F}_{2^k} \subseteq \mathbb{F}_{2^b}$ exists iff $k \mid b$). Consequently:
1. **Horizon limit:** $\mathbb{F}_{2^{24}}$ caps total coordinates at $2^{24} = 16.7\text{M}$, leaving zero room for rateless repair generation when $K$ approaches $2^{24}$.
2. **Subfield collapse loss:** Above $\mathbb{F}_{2^8}$, $\mathbb{F}_{2^{24}}/\mathbb{F}_{2^8}$ is an indivisible degree-3 extension (supplying no intermediate $\mathbb{F}_{2^{16}}$ subfield), so standard 8-mul/9-mul cubic schedules spend `1.333`–`1.50` generic $\mathbb{F}_{2^8}$ muls/B/stage across all 16 lower stages (`25.33`–`28.0` muls/B at $n = 24$) with awkward 3-byte unaligned symbols.
3. **Iterated quadratic `PhiLCH32`:** Enjoys symmetric `8 + 8 + (n - 16)` double subfield collapse (`19.0` generic $\mathbb{F}_{2^8}$ muls/B at $n = 24$ under our 2-level Karatsuba schedule), recursive norm inversion, 4-byte power-of-two quarter-plane SIMD alignment, **and** a $256\times$ larger $2^{32}$ rateless horizon.

---

## 3. Subfield-Collapsed Additive FFTs (`PhiLCH16` / `PhiLCH32`), Zero-Multiply Calculus & SIMD Register Analysis

### 3.1 LCH Novel Polynomial Basis & Butterfly Equations

In binary fields, the multiplicative group has odd order ($2^b - 1$), ruling out radix-2 multiplicative FFTs. Instead, the **Lin–Chung–Han (LCH) novel basis** ([Lin, Chung & Han, 2014](#ref-lch2014), [2016](#ref-lch2016)) operates over nested additive subspaces $V_0 \subset V_1 \subset \dots \subset V_{32}$. Because $\rho_j = s_j(v_j) = 1$ across all 32 stages (Theorem 2.1), the normalized vanishing polynomials equal $s_j(x)$ identically, and the degree-$k$ novel basis polynomial is:

```math
\bar{X}_k(x) \;=\; \prod_{j : (k \gg j)\,\&\,1} s_j(x) \qquad (\deg \bar{X}_k = k).
```

To evaluate $P(x) = \sum_{k=0}^{2^q - 1} c_k \bar{X}_k(x)$ on any affine coset $\gamma \oplus V_q = \{\gamma \oplus \omega_i : 0 \le i < 2^q\}$, split $P(x) = P_{\mathrm{lo}}(x) \oplus s_{st}(x)\,P_{\mathrm{hi}}(x)$ at stage $st$ ($h = 2^{st}$). Since $s_{st}$ vanishes on $V_{st}$ and equals $1$ at $v_{st}$, on the two half-cosets of group $g$ it takes constant values $w := s_{st}(\gamma \oplus \omega_{2gh}) = s_{st}(\gamma) \oplus s_{st}(\omega_{2gh})$ and $w \oplus 1$:

```text
  Forward LCH Radix-2 (twiddle w):              Inverse LCH Radix-2 (twiddle w):

    x ──────────(+)───────┬──► x'                 x' ──┬──────────(+)──► x
                 ▲        │                            │           ▲
                 │ * w    ▼                            ▼           │ * w
    y ───┬──────►●───────(+)─► y'                 y' ──(+)────┬───►●
         └───────────────┘                                    └────────► y

    x' = x ^ (w * y)                              y  = x' ^ y'
    y' = x' ^ y  = x ^ ((w ^ 1) * y)              x  = x' ^ (w * y)
```

- **Radix-2:** 1 field multiply + 2 XORs per butterfly pair ($w = 0 \implies 0$ muls, 1 XOR; $w = 1 \implies 0$ muls, 1 XOR + swap). Advancing $g \to g + 1$ updates $w$ in $O(1)$ via `w ^= tw_diff[st][ctz(g + 1)]`.
- **Cantor Radix-4:** Fuses two adjacent stages $(st + 1, st)$ in registers (`4` field muls, `8` XORs, halving memory traffic). By Theorem 2.1(4), for every even stage $2r$, $w_1 = w_0 \oplus \zeta_4$ ($\zeta_4 = \mathtt{0xBC}$).
- **Depth-1 $\mathbb{F}_4$ Radix-4 (at $\mu_0 = 0$):** On the zero-shift coset ($w = 0$), the 4-point transform collapses to $\mathrm{DFT}_{\mathbb{F}_4}(\zeta_4)$ costing just **1 fixed $\mathbb{F}_4$ multiply** ($\zeta_4 \cdot (a_1 \oplus a_3)$) + 5 XORs.
- **Fused Radix-8:** Fuses **3 consecutive stages** (`8` points, `12` field muls, `24` XORs), cutting memory passes by **$3\times$** over Radix-2 across pure-$\mathbb{F}_{2^8}$ stages.

### 3.2 Theorem 3.1: Dynamic Per-Stage & Shifted Subfield Collapse

Let $N = 2^q$ ($q \le 24$) be a transform size at **arbitrary** shift $\gamma \in \mathbb{F}_{2^{32}}$. Across all groups $g$ of stage $st \in \{0, \dots, q-1\}$, the twiddle set is $s_{st}(\gamma) \oplus \operatorname{span}_{\mathbb{F}_2}\{s_{st}(v_k) : st < k < q\}$.

> **Theorem 3.1 (Dynamic Stage-Tier Collapse & Shifted Top-Down Narrowing).**
> 1. **Exact Bitwise-OR Classification (`stage_tier_for_shift`):** *For any shift $\gamma$ and transform dimension $q$, define $\mathrm{mask\_or}(st, \gamma, q) := s_{st}(\gamma) \,\big|\, \bigvee_{k=st+1}^{q-1} s_{st}(v_k)$ (checking **both** the global shift image $s_{st}(\gamma)$ and every local group generator $s_{st}(v_k)$ for $st < k < q$). Because $\mathbb{F}_{2^8}$ and $\mathbb{F}_{2^{16}}$ are closed under $\oplus$ and coincide with zero high bytes ($b_1 = b_2 = b_3 = 0$ and $b_2 = b_3 = 0$), every twiddle of stage $st$ lies inside:*
>    - *$\mathbb{F}_{2^8}$ iff $(\mathrm{mask\_or} \gg 8) = 0$ (all 4 byte planes decouple $\to$ generic radix-2 cost **$1/2 = 0.50$ $\mathbb{F}_{2^8}$ muls / payload byte / stage** before special-twiddle skipping or pruning);*
>    - *$\mathbb{F}_{2^{16}}$ iff $(\mathrm{mask\_or} \gg 16) = 0$ (plane pairs $(P_0, P_1)$ and $(P_2, P_3)$ decouple $\to$ generic radix-2 cost **$3/4 = 0.75$ $\mathbb{F}_{2^8}$ muls / payload byte / stage**);*
>    - *$\mathbb{F}_{2^{32}}$ otherwise (generic radix-2 cost **$9/8 = 1.125$ $\mathbb{F}_{2^8}$ muls / payload byte / stage**).*
> 2. **Unshifted Rank–Nullity Optimality ($\gamma = 0$):** *Since $\dim_{\mathbb{F}_2}\operatorname{im}(s_{st}\vert_{V_q}) = q - st$, at most 8 stages can land in $\mathbb{F}_{2^8}$ and at most 16 in $\mathbb{F}_{2^{16}}$. Both bounds are attained with equality:*
>    - **`PhiLCH16` ($9 \le q \le 16$):** Top **8 stages** $[q - 8, q - 1]$ collapse to pure $\mathbb{F}_{2^8}$; only bottom $q - 8$ stages run $\mathbb{F}_{2^{16}}$ (`0.75q - 2.0` generic $\mathbb{F}_{2^8}$ muls/B, saving `2.0` muls/B flat).
>    - **`PhiLCH32` ($17 \le q \le 24$):** Top **8 stages** $[q - 8, q - 1]$ collapse to pure $\mathbb{F}_{2^8}$, middle **8 stages** $[q - 16, q - 9]$ collapse to pure $\mathbb{F}_{2^{16}}$, and only bottom **$q - 16 \le 8$ stages** run $\mathbb{F}_{2^{32}}$ (`1.125q - 8.0` generic $\mathbb{F}_{2^8}$ muls/B, saving `8.0` muls/B flat — `-29.6%` at $2^{24}$).
> 3. **Shifted Top-Down Narrowing for $\mathbb{F}_{2^{16}}$-Valued Inputs (Rank #1 Tier-3 Scalar Locators):** *Suppose the input polynomial has coefficients strictly in the 16-bit subfield $Q_b \in \mathbb{F}_{2^{16}}[y]$ (specifically `lch_fft_scalar_gf32_from_gf16` in `src/internal/poly/poly_trees.cpp`, NOT arbitrary 4-plane $\mathbb{F}_{2^{32}}$ payload transforms) and shift $\gamma = \omega_{32}(\mathrm{idx})$ has highest set bit $h = \lfloor \log_2(\mathrm{idx}) \rfloor \ge 16$ with transform dimension $t \le 16$. Intersecting each range with the active stage indices $0 \le st < t$:*
>    - *Stages $st \in [\max(0, h - 7),\; t)$: $s_{st}(\gamma) \in \mathbb{F}_{2^8}$ (**pure `Tier8` twiddles**);*
>    - *Stages $st \in [\max(0, h - 15),\; \min(t, h - 7))$: $s_{st}(\gamma) \in \mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}$ (**pure `Tier16` twiddles**);*
>    - *Stages $st \in [0,\; \min(t, h - 15))$: $s_{st}(\gamma) \in \mathbb{F}_{2^{32}} \setminus \mathbb{F}_{2^{16}}$ (**at most $\min(t, h - 15)$ `Tier32` stages** — e.g., at $t = 1, h = 31$ there is 1 `Tier32` stage, $st = 0$).*
>    *Because forward LCH executes top-down ($st = t-1 \to 0$) starting from $\mathbb{F}_{2^{16}}$ coefficients, **both twiddles and all intermediate values stay 100% inside $\mathbb{F}_{2^{16}}$** for every stage $st > h - 16$. At `blk = 1` ($h = 16, T = 65{,}536$): **7 stages ($st = 15 \dots 9$) use `GF8` twiddles, 8 stages ($st = 8 \dots 1$) use `GF16` twiddles, and ONLY the final stage $st = 0$ widens `GF16 -> GF32` by multiplying a `GF16` operand into the two `GF16` limbs of the `GF32` twiddle (2 `gf16_mul_log`s — zero full `GF32 × GF32` products)**. Arbitrary 4-plane `GF32` payload data does not satisfy the `GF16`-input hypothesis and executes full 4-plane arithmetic at stage $st = 0$.*

**Proof.** Part (1) holds because bitwise OR of packed tower elements has zero upper bytes iff every element in their $\mathbb{F}_2$-span has zero upper bytes. Part (2) follows from Theorem 2.1(2): for $x = b_0 + b_1 u + b_2 v \in V_q$ ($q \le 24$), $b_2 \in V_{\max(0, q-16)}$; hence $s_{st}(x) \in \mathbb{F}_{2^{16}}$ whenever $st \ge q - 16$ (since $\phi_{16}(s_{st}(x)) \oplus s_{st}(x) = s_{st}(b_2) = 0$) and $s_{st}(x) \in \mathbb{F}_{2^8}$ whenever $st \ge q - 8$. For Part (3), $\mathrm{idx}$ has MSB $h$, so $\gamma \in V_{h+1} \setminus V_h$. By seam composition $s_{st + d} = s_d \circ s_{st}$ (Theorem 2.1), for $d \in \{8, 16\}$ we have the exact equivalence $s_{st}(\gamma) \in \ker s_d = \mathbb{F}_{2^d} \iff s_{st + d}(\gamma) = 0 \iff \gamma \in V_{st + d} \iff h < st + d$. Intersecting with $0 \le st < t$ gives all three exact stage ranges. Since forward FFT executes top-down ($st = t-1$ down to $0$), starting in $\mathbb{F}_{2^{16}}$ preserves membership in $\mathbb{F}_{2^{16}}$ until $st = h - 16$ is reached. ■

```mermaid
flowchart LR
    In["Unshifted (gamma=0, 17<=q<=24) 4-Plane Input (2^q rows)"] --> Top8["Top 8 Stages st = q-1..q-8: Pure GF(2^8), 4x Decoupled R8 (0.50 mul/B)"]
    Top8 --> Mid8["Middle 8 Stages st = q-9..q-16: Pure GF(2^16), 2x Decoupled R4 (0.75 mul/B)"]
    Mid8 --> Bot["Bottom (q-16 <= 8) Stages st = q-17..0: Local GF(2^32) 9-Mul (1.125 mul/B)"]
    Bot --> Out["4-Plane Output"]
```

### 3.3 Zero-Multiply Novel-Basis Formal Derivative & Single-Pass Ascending 16-Row Derivation

Because $s'_j(x) \equiv 1$ across **all 32 stages** (Theorem 2.1(3)), applying the product rule to $\bar{X}_k(x) = \prod_{j : k_j = 1} s_j(x)$ gives $\bar{X}'_k(x) = \bigoplus_{j : k_j = 1} \bar{X}_{k \mathbin{\mathrm{xor}} 2^j}(x)$. Relabeling $i = k \mathbin{\mathrm{xor}} 2^j$ yields the **exact zero-multiply formal derivative** for **any** polynomial length $\mathrm{len} \ge 1$ (including non-power-of-two $\mathrm{len} = T + 1$):

```math
(Df)[i] \;=\; \bigoplus_{\substack{j \ge 0 \\ (i \,\&\, 2^j) = 0,\; (i \mid 2^j) < \mathrm{len}}} f[i \mid 2^j] \qquad (0 \le i < \mathrm{len}).
```

> **Lemma 3.1 (Single-Pass Ascending Register-Blocked In-Place Correctness).**  
> *For every index $i$ and every bit $j$ satisfying $(i \,\&\, 2^j) = 0$, the read source index obeys $i \mid 2^j = i + 2^j > i$ strictly. Therefore, updating $f[i] \leftarrow (Df)[i]$ in ascending order of $i$ — or in ascending aligned $B$-row blocks ($B = 16$ on 32-ZMM AVX-512 / 32-Q NEON; $B = 8$ on 16-YMM AVX2) — is **100% alias-safe in-place with zero auxiliary payload slab**.*

**16-Row Register-Blocked Algorithm (`avx512_deriv_16rows_accum_impl` in `src/internal/kernels/kernels_avx512{,_gfni}.cpp`):** Split each index into block $b = i \gg 4$ and lane $r = i \,\&\, 15$. For each ascending full 16-row block $b = 0, 1, \dots, \lfloor \mathrm{len}/16 \rfloor - 1$:
1. Load input rows `1..15` (`f[16b + 1 .. 16b + 15]`) into vector temporaries (row `0` is never a right-hand source for any low-bit term) and initialize the 16 low-bit accumulators `acc[0..14] = XOR_{j<4, (r&2^j)=0} row[r | 2^j]` with `acc[15] = 0`.
2. For each high bit $k \ge 4$ with $(b \,\&\, 2^{k-4}) = 0$ and $(b \mid 2^{k-4}) \cdot 16 < \mathrm{len}$, stream-XOR the partner block $b' = b \mid 2^{k-4}$ into `acc[0..15]` using 4 partner-block vector temporaries (folding any partial final high block `part_hi` before the store, keeping total live schedule at `16 acc + 4 partner temporaries = 20/32` ZMMs).
3. Store `acc[0..15]` back to $f[16b + 0 \dots 16b + 15]$ **once**. Handle any trailing $\mathrm{len} \bmod 16$ rows ascending.

This single-pass blocked algorithm eliminates recursive `xor_buf` call overhead completely (in Wave-1 pinned-core microbenchmark reports at $K = 1024, S = 1408\,\mathrm{B}$ — historical reports without separate checked-in CSV rows — reducing `deriv_novel` from `130.4 us -> 37.9 us` [`3.44×`] on AVX2+GFNI, and `1.64×–3.4×` on AVX-512+GFNI across 1.5 MiB cold to L2-hot rings).

> **Shortened-Block Safety Invariant (`K < T`):** Never truncate `deriv_novel` at $K$ when $K < T$! Shortened slots $[K, T)$ are zero in the **evaluation** domain, not the **polynomial-coefficient** domain: $\mathrm{IFFT}_0$ produces a polynomial of full degree up to $T - 1$, so output row $h < K$ still reads nonzero partner coefficients at $h \mid 2^j \in [K, T)$. Always differentiate across the full length $T$ (or $T + 1$ when $e_0 = T$).

> **Worked 4-Point Example ($V_2 = \mathbb{F}_4$):** For $f = [\mathtt{0x12}, \mathtt{0x34}, \mathtt{0x56}, \mathtt{0x78}]$ ($\mathrm{len} = 4$):  
> $(Df)[0] = f[1] \oplus f[2] = \mathtt{0x34} \oplus \mathtt{0x56} = \mathtt{0x62}$, $(Df)[1] = f[3] = \mathtt{0x78}$, $(Df)[2] = f[3] = \mathtt{0x78}$, $(Df)[3] = 0$. Checking directly: $f(x) = \mathtt{0x12} \oplus \mathtt{0x34}\,x \oplus \mathtt{0x56}(x^2 \oplus x) \oplus \mathtt{0x78}(x^3 \oplus x^2) \implies f'(x) = (\mathtt{0x34} \oplus \mathtt{0x56}) \oplus \mathtt{0x78}(x^2) = \mathtt{0x62} \oplus \mathtt{0x78}(x \oplus (x^2 \oplus x)) = \mathtt{0x62}\,\bar{X}_0 \oplus \mathtt{0x78}\,\bar{X}_1 \oplus \mathtt{0x78}\,\bar{X}_2$. Exact!

### 3.4 `w ^ 1` Subtree-Skipping Pruning & Dense-Subtree Occupancy Handoff

1. **`w ^ 1` Output-Pruned Evaluation (`fft_subcoset` / `fft_targets`):** From the forward butterfly $x' = x \oplus w y$ and $y' = x \oplus (w \oplus 1) y$, evaluating a degree-$< T = 2^t$ polynomial on **one aligned** micro-coset $\gamma \oplus \omega_{\mathrm{sub}} \oplus V_b$ ($B_{\mathrm{emit}} = 2^b \le T$) requires:
   ```math
   \sum_{st=b}^{t-1} 2^{st} \;=\; T - B_{\mathrm{emit}} \text{ directed half-butterflies},
   ```
   followed by **one additional** size-$B_{\mathrm{emit}}$ FFT, reducing e.g. $B_{\mathrm{emit}} = 16$ on $T = 16{,}384$ from $O(T \log T)$ to **$O(T + B_{\mathrm{emit}} \log B_{\mathrm{emit}})$**. For arbitrary sparse target index sets `targets[0..cnt-1]` (`fft_targets`), `src/internal/kernels/kernels_avx512.cpp` and `src/internal/kernels/kernels_avx512_gfni.cpp` promote a subtree to a fused dense transform either via the full-target shortcut (`cnt == n`) or when `cnt * 4 >= n` AND both children hold at least `max(1, half >> 3)` targets (note that dense promotion computes unrequested points inside the scratch slab while writing only requested outputs); on promotion, distinct source and work slabs fuse the first pass (or the fused R4 top pair on AVX2+GFNI) with the transfer **out-of-place `src -> work`**, while an already-materialized, aliased work slab uses the in-place dense kernel; both paths avoid a preliminary full-slab copy.
2. **Per-Child Guarded Dense-Subtree Occupancy Handoff (`ifft_pruned`):** In input-pruned `ifft_pruned` with an arbitrary `active_mask`, random $50\%$ masks tend to stay partially occupied until small subtrees rather than hitting a fully active node early, forcing unfused Radix-2 passes. In `src/internal/kernels/kernels_avx512.cpp` and `src/internal/kernels/kernels_avx512_gfni.cpp`, a subtree of size $n \ge 16$ promotes to the fused R8+R4 `ifft_gf{8,16,32}_slab` kernel family when **all four guards hold**: `(n - valid_in_node) < 256` (splitting suffix-crossing blocks like `K = 50,000 / 65,536`), `active_cnt * 4 >= n` ($\ge 25\%$ density), and both children meet `min_half` (`(half * 3) >> 2` when one child is already full and `n > 256`, else `half >> 3`). Zeroing only inactive rows inside the slab and invoking the fused kernel family reduced Wave-1 pinned-core microbenchmark $50\%$ random-mask `IFFT_1` at `K = 1024, S = 1408 B` from `187.8 us -> 76.8 us` (`2.45×` on AVX2+GFNI; historical microbenchmark report without a checked-in CSV row).

### 3.5 Pure-XOR Novel $\leftrightarrow$ Monomial Conversion, Characteristic-2 Newton Reciprocal & Adjoint Multipoint Evaluation

Writing $P(x) = P_0(x) \oplus s_{q-1}(x)\,P_1(x)$ ($\deg P_0, \deg P_1 < H = 2^{q-1}$) and expanding $s_{q-1}(x) = x^H \oplus \bigoplus_{r < q-1,\; (r \& (q-1)) = r} x^{2^r}$ via Theorem 2.1(1) converts between the novel basis $\{\bar{X}_k\}$ and monomials $\{x^k\}$ with **zero field multiplications** (pure XORs, in-place: bottom-up for `novel_to_monomial`, exact reverse loop for `monomial_to_novel`).

For fast monic polynomial division $A(x) \bmod M(x)$ ($\deg M = d$) in binary subproduct trees (`src/internal/poly/poly_trees.cpp`), Serval inverts the **reversed** monic polynomial $M_{\mathrm{rev}}(x) := x^d M(1/x)$, whose constant term is guaranteed to be $M_{\mathrm{rev}}(0) = 1$ (including for $M(x) = x$). Using **characteristic-2 Frobenius Newton reciprocal doubling**, given $M_{\mathrm{rev}}(x)\,G_k(x) \equiv 1 \pmod{x^k}$, squaring by Freshman's Dream gives $M_{\mathrm{rev}}(x)^2 G_k(x)^2 \equiv 1 \pmod{x^{2k}}$, so:

```math
G_{2k}(x) \;=\; \big(M_{\mathrm{rev}}(x) \bmod x^{2k}\big) \cdot G_k(x)^2 \bmod x^{2k}.
```

Because $G_k(x)^2 = \sum g_i^2 x^{2i}$ has zero cross-terms and runs in $O(k)$ scalar squarings, each doubling step costs **one polynomial multiply per doubling** instead of two. Assuming $M(n) = O(n \log n)$ polynomial multiplication in the stated arithmetic model, level $j$ of the binary subproduct tree has $O(k / 2^j)$ nodes costing $O(2^j j)$ each; summing $O(k j)$ over $O(\log k)$ levels gives **$O(k \log^2 k)$** multipoint evaluation at $k$ points across all three tiers **for an input polynomial of degree $O(k)$**; for a longer input, account separately for its initial reduction modulo the degree-$k$ root polynomial. In `GF16`/`GF32` scalar multipoint evaluation (`src/internal/poly/poly_trees.cpp`), after small-input and whole-field fast paths, Serval selects a **shifted-coset novel-basis adjoint evaluator** whenever a suitable empty coset is found, retaining the monomial Newton-reciprocal path as fallback.

### 3.6 SIMD Register-Pressure Analysis Across 512-Bit, 256-Bit, and 128-Bit ISAs

Serval implements **8 isolated ISA backends** behind strict per-TU compilation flags and compiles the target-appropriate subset. The named Wave-1 GCC 13.3 and Clang 20.1.8 x86-64 Release audits (historical results summarized in `README.md`; the AVX2 review identifies its Release object by SHA-256 `806b52c0b2157a86e6bc92f5def693c6b98aaf87636dcedc6c8ddaab09c8e89a`) reported zero disallowed baseline instructions and zero COMDAT groups in the six specialized SIMD objects. GCC 13.3 `-O3` produced zero vector spills in the audited hot loops. The separate GCC `-O0` check covered linkage and COMDAT emission. For the AVX-512 source versions documented here, Clang 20.1.8 `-O3` has recorded spills in the plain GF32 radix-4 loops and the GFNI GF16 out-of-place quarter kernel. The table below lists the **source-level live-value register schedules** designed for each hot kernel loop:

| ISA Backend | Vector Width & Regs | GF(2<sup>8</sup>) Core Primitive | Implemented Hot-Kernel Live-Value Schedule (`Live / Available`) |
| :--- | :---: | :--- | :--- |
| **`AVX-512+GFNI`** | 512-bit (`32 ZMM`) | `vgf2p8mulb` / `vgf2p8affineqb` | `GF8` 2-stripe R8: `16 data + 7 tw + 2 tmp = 25/32`; `GF16` R4: `8 data + 9 tw + 6 tmp = 23/32`; `GF32` R2 (`gf32_r2_*_group`): `8 data + 9 LinTw32 + 6 tmp = 23/32`; `deriv` 16-row (`avx512_deriv_16rows_accum_impl`): `16 acc + 4 partner tmp = 20/32`. |
| **`AVX-512` (No GFNI)** | 512-bit (`32 ZMM`) | `vpshufb` 4-bit split-nibble LUT | `GF8` R8: `8 data + 14 lo/hi LUTs + 4 tmp + 1 mask_0f = 27/32`; `GF16` R4: `8 data + 12 LUTs + 6 tmp + 1 mask = 27/32`; `deriv` 16-row (`avx512_deriv_16rows_accum_impl`): `16 acc + 4 partner tmp = 20/32`. |
| **`AVX2+GFNI`** | 256-bit (`16 YMM`, VEX-only, `0` EVEX) | `vgf2p8mulb` / `vgf2p8affineqb` | `GF8` R8: `8 data + 4 rotating tw + 3 tmp = 15/16`; `GF16` R4 (and OOP R4 top stage): `8 data + 3 rotating tw + 4 tmp = 15/16`; `deriv` 8-row: `8 acc + 2 tmp = 10/16`. |
| **`AVX2` (No GFNI)** | 256-bit (`16 YMM`) | `vpshufb` split-nibble LUT | `GF8` R4: `4 data + 6 LUT + 4 tmp + 1 mask_0f = 15/16`; `GF16` R2 / staged R4: `<= 15/16`; `deriv` 8-row: `10/16`; MatMul `kSrcBatch = 32` L1d tiled. |
| **`AVX-128`** | 128-bit (`16 XMM`, VEX, `0` YMM/`vzeroupper`) | 128-bit VEX `vpshufb` | Identical `16`-reg budget to `AVX2` (`<= 15/16` XMMs, zero YMM transition penalty). |
| **`SSSE3`** | 128-bit (`16 XMM`, `0` VEX/AVX) | Legacy `pshufb` (+ `PCLMULQDQ` dispatch gate) | Same `<= 15/16` XMM budget using legacy SSE encoding. |
| **`ARM64 NEON`** | 128-bit (`32 Q-regs`) | `vqtbl1q_u8` split-nibble LUT (constant-twiddle path; general products use `PMULL.P8` with deferred `0x11B` reduction) | 32 vector registers match AVX-512 register count (`GF8` R8 `<= 27/32` Q-regs; `GF16` R4 `<= 30/32` Q-regs). |
| **`Scalar`** | 64-bit GPR | 64-bit XOR + `gf8_nibble_tables()` split-nibble lookups | Portable C++20 baseline (x86 baseline permits SSE2; `0` AVX/SSSE3/GFNI). |

> **Why AVX-512 `GF(2^8)` Radix-16 Is Explicitly Rejected:** Although 1 stripe of 16-row Radix-16 fits in `16 data + 15 twiddles + 1 temp = 32 ZMMs`, it (i) sacrifices 2-stripe Radix-8 ILP (starving dual 512-bit GFNI pipes), and (ii) accesses **16 simultaneous rows**, which exceeds Zen 5's **12-way, 64-set, 48 KiB L1d** associativity **whenever those 16 row pointers map to the same L1d set** (e.g., power-of-two multiples of 4 KiB). Two-stripe Radix-8 (`25/32 ZMMs`) keeps 8 simultaneous rows per stripe comfortably below 12 ways, mitigating L1d set-conflict thrashing alongside `alias_free_row_stride`.

---

## 4. Mode 1: Exact-MDS Horizon-Free Block Fountain (`FountainEncoder` / `FountainDecoder`)

### 4.1 Zero-Shuffle Quarter-Plane Layout, Theorem 4.1 (Lazy Tier Escalation) & Odd-$S$ Wire Framing

Given $K$ source packets $D_0, \dots, D_{K-1}$ of arbitrary byte length $S \ge 1$, set $L := \lceil S / 4 \rceil$. Partition each packet $D_m$ into 4 contiguous byte planes $P^{(0)}_m, P^{(1)}_m, P^{(2)}_m, P^{(3)}_m$ of length $L$ bytes (zero-padded for byte indices $qL + k \ge S$, and padded internally to 64-byte-aligned stride $L_{\mathrm{stride}} = \operatorname{alias\_free\_row\_stride}(L, 64)$ padded to mitigate the measured 1 KiB set-aliasing pattern). At every lane $k \in [0, L)$, the 4 bytes simultaneously represent:
- **Tier 1 ($\mathbb{F}_{2^8}$):** 4 independent $\mathbb{F}_{2^8}$ symbols $P^{(0)}_m[k], P^{(1)}_m[k], P^{(2)}_m[k], P^{(3)}_m[k]$;
- **Tier 2 ($\mathbb{F}_{2^{16}}$):** 2 independent $\mathbb{F}_{2^{16}}$ symbols $P^{(0)}_m[k] + u P^{(1)}_m[k]$ and $P^{(2)}_m[k] + u P^{(3)}_m[k]$;
- **Tier 3 ($\mathbb{F}_{2^{32}}$):** 1 $\mathbb{F}_{2^{32}}$ symbol $(P^{(0)}_m[k] + u P^{(1)}_m[k]) + v (P^{(2)}_m[k] + u P^{(3)}_m[k])$.

```text
  Source Packet D_m (S bytes)  ──►  4 Contiguous Quarter-Planes (L = ceil(S/4) bytes each):
  ┌────────────┬────────────┬────────────┬──────────────┐
  │ P^(0) [L]  │ P^(1) [L]  │ P^(2) [L]  │ P^(3) [L]    │  (bytes [S, 4L) = 0)
  └─────┬──────┴─────┬──────┴─────┬──────┴──────┬───────┘
        │            │            │             │
   Source packets (packet_id < K):       always exact S wire bytes
   Tier 1 repairs (coord < 256):         4 independent GF(2^8) lanes    (repair wire = S bytes)
   Tier 2 repairs (coord 256..65,535):   (P0 + u*P1), (P2 + u*P3)       (repair wire = 4L bytes)
   Tier 3 repairs (coord 65,536..2^32-1):(P0+u*P1) + v*(P2+u*P3)        (repair wire = 4L bytes)
```

> **Theorem 4.1 (Zero-Shuffle Lazy Tier Escalation Across $255 \to 256$ and $65{,}535 \to 65{,}536$).**  
> *Let $T = 2^t = \operatorname{next\_pow2}(K)$ with shortened zero inputs $D_m = 0$ for $K \le m < T$.*
> 1. *When $T \le 256$ ($t \le 8$), executing 4 independent $\mathbb{F}_{2^8}$ $\mathrm{IFFT}_0$ transforms on planes $q \in \{0, 1, 2, 3\}$ produces the **bit-identical novel-basis coefficient array** as executing 2 `PhiLCH16` $\mathrm{IFFT}_0$ transforms or 1 `PhiLCH32` $\mathrm{IFFT}_0$ transform.*
> 2. *When $256 < T \le 65{,}536$ ($8 < t \le 16$), executing 2 `PhiLCH16` $\mathrm{IFFT}_0$ transforms produces the **bit-identical novel-basis coefficient array** as executing 1 `PhiLCH32` $\mathrm{IFFT}_0$ transform.*
> *Therefore, escalating an active encoder from Tier 1 $\to$ Tier 2 (at repair coordinate `255 -> 256`) or Tier 2 $\to$ Tier 3 (at `65,535 -> 65,536`, all the way to `4,294,967,295`) requires **zero byte shuffling and zero $\mathrm{IFFT}_0$ recomputation**.*

**Proof.** At `shift = 0`, every stage $st \in \{0, \dots, t-1\}$ of $\mathrm{IFFT}_0$ uses twiddles $w \in \operatorname{span}_{\mathbb{F}_2}\{s_{st}(v_k) : st < k < t\}$.
- For $t \le 8$, every participating generator ($k < t$) satisfies $v_k \in \mathbb{F}_{2^8}$ and $s_{st}(\mathbb{F}_{2^8}) \subseteq \mathbb{F}_{2^8}$, so every twiddle $w$ has $w_1 = w_2 = w_3 = 0$. Scalar multiplication by $w \in \mathbb{F}_{2^8}$ acts diagonally across all 4 byte planes: $w(b_0 + b_1 u + b_2 v + b_3 uv) = (wb_0) + (wb_1)u + (wb_2)v + (wb_3)uv$.
- For $t \le 16$, every participating generator ($k < t$) satisfies $v_k \in \mathbb{F}_{2^{16}}$ and $s_{st}(\mathbb{F}_{2^{16}}) \subseteq \mathbb{F}_{2^{16}}$, so every twiddle $w$ has $W_1 = 0$ and acts diagonally on both 16-bit halves: $w(A_0 + A_1 v) = (wA_0) + (wA_1)v$. ■

**Mode 1 Byte-Level Wire Format & Odd-$S$ Framing Invariant:** When $S \not\equiv 0 \pmod{4}$, the $4L - S \in \{1, 2, 3\}$ zero-padded tail bytes stay identically $0$ in Tier 1 (plane-independent $\mathbb{F}_{2^8}$), so Tier-1 wire repairs carry exact $S$ bytes. Tier-2/3 twiddles can mix lower planes into padded tail lanes (e.g., $(a_0 + 0\cdot u)(w_0 + w_1 u) = (a_0 w_0) + (a_0 w_1)u$ whenever $w_1 \neq 0$). Consequently the wire format carries all $4L$ bytes at those tiers, including for the constant-polynomial case (e.g., $K = T = 1$, where even coordinate `65,536` copies the planes with zero butterflies).

| Packet / Framing Component | Byte Offsets / Wire Length | Encoding & Admission Rules (`include/cheetah_rateless/fountain.hpp`) |
| :--- | :--- | :--- |
| **Optional `FountainPacketHeader`** | **`16` bytes** (little-endian) | `0..3`: `block_id` (`u32`), `4..7`: `packet_id` (`u32`), `8..11`: `k` (`u32`), `12..15`: `payload_bytes` (`u32`, original source length $S$ representable as `u32`, even when a Tier 2/3 repair carries $4\lceil S/4\rceil$ wire bytes). Validated by `FountainPacketHeader::make(...)`. |
| **Source Packet** (`packet_id < K`) | Exact **`S` bytes** | Raw application bytes. `FountainDecoder::add_packet` also accepts padded `4*ceil(S/4)` buffers and ignores trailing slack bytes past `S`. |
| **Tier 1 Repair** ($T \le 256$ & `coord < 256`) | Exact **`S` bytes** | Unpadded quarter-plane slice `P0 \|\| P1 \|\| P2 \|\| P3` truncated at `S`. Decoder also accepts padded `4*ceil(S/4)` buffers and ignores slack. |
| **Tier 2 / Tier 3 Repair** ($T > 256$ or `coord >= 256`) | Exact **`4 * ceil(S / 4)` bytes** | Full 4-plane wire layout `P0[0..L-1] \|\| P1[0..L-1] \|\| P2[0..L-1] \|\| P3[0..L-1]`. Never truncate to `S` when $S \not\equiv 0 \pmod 4$. Equals exact `S` whenever $S \equiv 0 \pmod 4$. |

> **Worked Hex Example (Lazy Tier Escalation & Odd-$S$ Wire Framing, $K = 3, T = 4, S = 1, L = 1$):**  
> Source packets: $D_0 = \mathtt{0x01}$, $D_1 = \mathtt{0x02}$, $D_2 = \mathtt{0x03}$, shortened $D_3 = \mathtt{0x00}$. Quarter-plane symbols: $(P^{(0)}, P^{(1)}, P^{(2)}, P^{(3)}) = (D_m, 0, 0, 0)$.  
> 1. *Pure-$\mathbb{F}_{2^8}$ $\mathrm{IFFT}_0$:* Novel coefficients are $c = [\mathtt{0x01}, \mathtt{0x03}, \mathtt{0xDD}, \mathtt{0x00}]$, i.e., $P(x) = \mathtt{0x01} \oplus \mathtt{0x03}\,x \oplus \mathtt{0xDD}\,(x^2 \oplus x)$.
> 2. *Tier 1 repair (`repair_idx = 0`, `coord = 4`, $\omega_4 = \mathtt{0x5C}$):* $P(\mathtt{0x5C}) = \mathtt{0x0000005A}$ — high 3 bytes stay `00 00 00`; exact 1 byte `0x5A` goes on the wire.
> 3. *Lazy Tier 2 escalation (`coord = 256`, $\omega_{256} = u = \mathtt{0x0100}$):* Using the exact same `c` array with zero reshuffle, $u^2 \oplus u = \alpha = \mathtt{0x20}$ gives $P(u) = \mathtt{0x01} \oplus \mathtt{0x03}\,u \oplus \mathtt{0xDD}\cdot\mathtt{0x20} = (\mathtt{0x01} \oplus \mathtt{0xFE}) \oplus \mathtt{0x03}\,u = \mathtt{0x000003FF}$! Byte 1 (`0x03`) is now **nonzero** $\implies$ wire carries $4L = 4$ bytes (`FF 03 00 00`).
> 4. *Lazy Tier 3 escalation (`coord = 65,536`, $\omega_{65536} = v = \mathtt{0x00010000}$):* Still reusing `c` unchanged, $v^2 \oplus v = \beta = \mathtt{0x20}\,u$ gives $P(v) = \mathtt{0x01} \oplus \mathtt{0x03}\,v \oplus (\mathtt{0xDD}\cdot\mathtt{0x20})\,u = \mathtt{0x01} \oplus \mathtt{0xFE}\,u \oplus \mathtt{0x03}\,v = \mathtt{0x0003FE01}$ (`01 FE 03 00` on the wire).

### 4.2 Streaming `ctz` Tournament Encoding & `w ^ 1` Micro-Batch / `emit_repair_set` Emission

- **Shortened Coordinate Mapping (`W_24` Block-0 vs. `W_32` Horizon & Exact Max Packet ID):** Source packet `id` $\in [0, K)$ maps to `coord = id` inside the Block-0 transform subspace $V_t \subseteq W_{24}$ ($T = 2^t \le 2^{24}$, `kMaxTransformDim = 24`); shortened slots $[K, T)$ are fixed to $P(\omega_m) = 0$. Repair ordinal $r \in [0, 2^{32} - T)$ has **`packet_id = K + r`** and maps strictly to **`coord = T + r`** across the full 32-dimensional horizon $W_{32} = \mathbb{F}_{2^{32}}$ (`kMaxTowerDim = 32`, never colliding with shortened $[K, T)$). Consequently:
  - The largest valid coordinate is always **`0xFFFFFFFF`** ($2^{32} - 1$), and the **largest valid `packet_id` is `0xFFFFFFFF - (T - K)`** (e.g., at $K = 2^{24} - 1 = 16{,}777{,}215$, $T = 2^{24}$, giving `4,278,190,080` distinct repairs and max valid `packet_id = 0xFFFFFFFE`).
  - Always validate IDs with `FountainEncoder::is_valid_packet_id(K, pid)` or `packet_id_to_coord64(K, pid)` (returning `kInvalidCoord = 2^32` on error), because the 32-bit convenience helper returns `UINT32_MAX`, which collides numerically with valid coordinate `0xFFFFFFFF`.
- **Online `ctz(idx + 1)` Tournament Tree:** `add_source_packet(idx, data)` accepts source packets in any order (including out-of-order arrivals) and advances the **contiguous received prefix** as gaps close, folding each newly completed dyadic suffix (`st = 0 .. ctz(prefix) - 1`), executing a total of $\frac{1}{2} T \log_2 T$ butterfly pairs across a full power-of-two block and reducing post-last-source time-to-first-repair. At `finalize_source()`, wholly absent upper subtrees inside the incomplete right spine $[K, T)$ execute `zero_hi` pruned inverse butterflies ($y' = x,\; x' = x \oplus w y' = (w \oplus 1) x$), while partially occupied upper subtrees (such as $K = 3, T = 4$ at the root) still execute a full merge. Bulk `encode_block` unpacks each slab of a base-tier plane group and immediately applies its full or pruned unshifted IFFT. Group widths are one, two, and four planes in Tiers 1, 2, and 3 (groups and slabs can be scheduled in parallel). The tiling targets cache locality (the slab floor can exceed private L2 capacity).
- **Micro-Coset Cache (`single_emit_cache_rows`), `emit_repair_batch` & `emit_repair_set`:**
  - Single-packet `emit_repair(r)` caches an aligned micro-coset of `single_emit_cache_rows` rows (`default = 16`, disabled when `0` or $T < 64$, rounded down to a power of two, and capped at $\min(256, T / 4)$).
  - Sequential aligned micro-cosets reuse `w ^ 1` subtree-skipping `fft_subcoset` ($T - B$ upper half-butterflies + 1 size-$B$ FFT per aligned coset), packing requested outputs from scratch.
  - For arbitrary unsorted, sparse, or cross-tier repair lists, `FountainEncoder::emit_repair_set` groups, sorts, and deduplicates requests by aligned block `blk = coord >> t`. For each Tier-2/3 chunk with $T \ge 32$, at least 16 block groups, and $1 \le u \le T$ unique points, it tries **transposed sparse evaluation** only if the strict modeled-cost test `20 * per_blk_ops > 27 * sparse_ops` holds (`should_use_sparse_emit` in `src/internal/fountain/fountain_encoder.cpp`; equality selects per-block evaluation) and its scratch fits. Otherwise it uses **per-block evaluation** — `fft_targets` for multi-target blocks, plus singleton and low-scratch pointwise `fft_subcoset` evaluation — writing only the requested outputs directly to caller wire buffers when scratch permits. On the per-block path, `choose_emit_slab_bytes` targets `<= 768 KiB / (T * planes)` **subject to the slab floor** (`cap = min(row_stride, 512)`, floor `min(cap, 192 B)` when `T * planes <= 16,384` and `64 B` above — e.g., at $T = 4096$ with 4 planes, the `192 B` floor gives a `3 MiB` transform slab, while `required_emit_set_scratch_bytes` additionally accounts for eligible transposed sparse evaluation). Arbitrary target-list work is grouping and sorting plus the sum of the selected per-block or transposed costs: a single requested point in one block takes $T - 1$ directed half-butterflies, a dense full-block FFT costs $(T/2)\log_2 T$ radix-2 pairs, and the low-scratch pointwise fallback can cost up to $T(T-1)$ directed half-butterflies for all $T$ outputs of one block.

### 4.3 Theorem 4.2: Horizon-Free Swap-Ratio Decoding & Exact Dense-Block $C_b^{-2}$ Proof

Let $S_0 \subseteq [0, K)$ be the surviving systematic indices, $L_0 = [0, K) \setminus S_0$ ($\lvert L_0 \rvert = e_0$) the lost systematic indices, and $R_{\mathrm{set}} \subset [T, 2^{32})$ ($\lvert R_{\mathrm{set}} \rvert = e_0$) any $e_0$ distinct received repair coordinates anywhere in the $2^{32}$ horizon. Define the monic erasure locator, repair locator, and Swap-Ratio polynomial:

```math
L(x) := \prod_{\ell \in L_0} (x \oplus \omega_\ell), \qquad
R(x) := \prod_{r \in R_{\mathrm{set}}} (x \oplus \omega_r), \qquad
A_{B'}(x) := \frac{s_t(x)\, R(x)}{L(x)}.
```

Because every $\omega_\ell \in V_t$ is a simple root of $s_t(x)$, $L(x)$ divides $s_t(x)$, so $A_{B'}(x)$ is a **monic polynomial of degree exactly $T$** whose simple roots are the $T$ known field coordinates $\{\omega_i : i \in B'\}$ where $B' = S_0 \cup [K, T) \cup R_{\mathrm{set}}$.

> **Theorem 4.2 (Horizon-Free Swap-Ratio Decoding — Three Exact Forms & Dense-Block $C_b^{-2}$ Absorption).**  
> *For every erased source index $\ell \in L_0$:*
> 1. **Exact Values and Formal Derivatives of $A_{B'}$:**
>    - *At $m \in S_0$:* $s_t(\omega_m) = 0$ and $s'_t \equiv 1 \implies A'_{B'}(\omega_m) = R(\omega_m) / L(\omega_m)$.
>    - *At $r \in R_{\mathrm{set}}$:* $R(\omega_r) = 0 \implies A'_{B'}(\omega_r) = s_t(\omega_r) R'(\omega_r) / L(\omega_r)$.
>    - *At $\ell \in L_0$:* $s_t(\omega_\ell) = L(\omega_\ell) = 0$ and $s'_t \equiv 1 \implies A_{B'}(\omega_\ell) = R(\omega_\ell) / L'(\omega_\ell)$ (L'Hôpital).
> 2. **Eq. (2) — Direct Single-Pass Swap-Ratio Identity:** *Lagrange interpolation of $P(x)$ ($\deg P < T = \deg A_{B'}$, vanishing on shortened $[K, T)$) over $B'$ yields:*
>    ```math
>    P(\omega_\ell) \;=\; \frac{R(\omega_\ell)}{L'(\omega_\ell)} \left[
>      \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\, (\omega_\ell \oplus \omega_m)}
>      \;\oplus\;
>      \bigoplus_{r \in R_{\mathrm{set}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}
>    \right].
>    ```
>    *Setting $z_m := P(\omega_m) L(\omega_m) / R(\omega_m)$ on $S_0$ ($0$ elsewhere) and $Z := \mathrm{IFFT}_0(z)$ gives $Z(x) = s_t(x) \bigoplus_{m \in S_0} \frac{z_m}{x \oplus \omega_m}$, whose zero-multiply derivative at $\omega_\ell$ evaluates the entire Block-0 sum directly:*
>    ```math
>    Z'(\omega_\ell) \;=\; s'_t(\omega_\ell) \bigoplus_{m \in S_0} \frac{z_m}{\omega_\ell \oplus \omega_m} \;=\; \bigoplus_{m \in S_0} \frac{P(\omega_m)\, L(\omega_m)}{R(\omega_m)\, (\omega_\ell \oplus \omega_m)}.
>    ```
> 3. **Eq. (1) — Forward Residual Subtraction (Zero Payload Derivative):** *Zeroing $L_0$ in Block 0 to form $P_{\mathrm{known}}(x)$ ($\deg < T$) and subtracting residuals $\Delta_r := P(\omega_r) \oplus P_{\mathrm{known}}(\omega_r)$ gives $E(x) = P(x) \oplus P_{\mathrm{known}}(x)$ vanishing on $S_0 \cup [K, T)$, canceling the Block-0 sum identically:*
>    ```math
>    P(\omega_\ell) \;=\; \frac{R(\omega_\ell)}{L'(\omega_\ell)} \bigoplus_{r \in R_{\mathrm{set}}} \frac{\Delta_r\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}.
>    ```
> 4. **Eq. (3) — Remainder-Division Form:** *Unweighted $y_0(m) = P(\omega_m) L(\omega_m)$, $E_0 = \mathrm{IFFT}_0(y_0)$ gives $P L = E_0 \oplus s_t Q$ with $Q(\omega_r) = (P(\omega_r) L(\omega_r) \oplus E_0(\omega_r)) / s_t(\omega_r)$ and $P(\omega_\ell) = (E'_0(\omega_\ell) \oplus Q(\omega_\ell)) / L'(\omega_\ell)$. (Never mix Eq. 2's $1/R(\omega_m)$ with Eq. 3's $Q$!)*
> 5. **Dense-Block $C_b^{-2}$ Absorption Factor:** *For any aligned repair block $\mathrm{blk} \ge 1$ occupying coset $\gamma_b \oplus V_t$ ($\gamma_b = \omega_{\mathrm{blk}\cdot T}$), $s_t(x)$ is strictly constant across the entire block: $C_b := s_t(\omega_{\mathrm{blk}\cdot T}) = s_t(\omega_r) \neq 0$. Defining pre-scaled weights with exponent **$-2$**:*
>    ```math
>    \tilde{w}_r \;=\; \frac{P(\omega_r)\, L(\omega_r)}{C_b^2\, R'(\omega_r)} \quad (r \in R_{\mathrm{blk}}), \qquad
>    Y_{\mathrm{blk}} := \mathrm{IFFT}_{\mathrm{blk}}(\tilde{w}) \quad (\text{global novel basis}),
>    ```
>    *gives identically on Block 0 ($\omega_\ell \in V_t$):*
>    ```math
>    Y_{\mathrm{blk}}(\omega_\ell) \;=\; \bigoplus_{r \in R_{\mathrm{blk}}} \frac{P(\omega_r)\, L(\omega_r)}{s_t(\omega_r)\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}.
>    ```

**Proof of the $C_b^{-2}$ Factor.** Let $Y_{\mathrm{blk}} = \mathrm{IFFT}_{\mathrm{blk}}(\tilde{w})$ be the unique degree-$< T$ polynomial in the global unshifted novel basis matching $\tilde{w}_r$ on $R_{\mathrm{blk}}$ and $0$ on inactive slots of block $\mathrm{blk}$. The monic vanishing polynomial of $\gamma_b \oplus V_t$ is $s_t(x \oplus \gamma_b) = s_t(x) \oplus C_b$ (with constant derivative $1$). By Lagrange interpolation over $\gamma_b \oplus V_t$:

```math
Y_{\mathrm{blk}}(x) \;=\; \big(s_t(x) \oplus C_b\big) \bigoplus_{r \in R_{\mathrm{blk}}} \frac{\tilde{w}_r}{x \oplus \omega_r}.
```

Evaluating at any Block-0 point $x = \omega_\ell \in V_t$ (where $s_t(\omega_\ell) = 0$) produces an extra multiplicative factor of **$C_b$**:

```math
Y_{\mathrm{blk}}(\omega_\ell) \;=\; C_b \bigoplus_{r \in R_{\mathrm{blk}}} \frac{\tilde{w}_r}{\omega_\ell \oplus \omega_r}
\;=\; C_b \bigoplus_{r \in R_{\mathrm{blk}}} \frac{P(\omega_r)\, L(\omega_r)}{C_b^2\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}
\;=\; \bigoplus_{r \in R_{\mathrm{blk}}} \frac{P(\omega_r)\, L(\omega_r)}{C_b\, R'(\omega_r)\, (\omega_\ell \oplus \omega_r)}.
```

One factor of $C_b^{-1}$ comes from $A'_{B'}(\omega_r)$ in Theorem 4.2(1); the second factor of $C_b^{-1}$ cancels the $C_b$ from evaluating a coset-$\gamma_b$ interpolant back onto Block 0! Because $Z'$ and every $Y_{\mathrm{blk}}$ share the identical global novel basis $\bar{X}_k(x)$ ($\deg < T$), we XOR-accumulate $g = Z' \oplus \bigoplus_{\mathrm{blk}} Y_{\mathrm{blk}}$ and run **one single `w ^ 1` output-pruned $\mathrm{FFT}_0(g)$ onto $L_0$**. ■

> **Worked Small-Field Hex Golden Decode Trace ($K = T = 2, S = 1, \mathrm{blk} = 2, C_2 = \mathtt{0xBC} \neq 1$ — Catches $C_b^{-1}$ vs $C_b^{-2}$ & Tier $1 \to 2$ Wire Framing!):**  
> Set $K = T = 2$ ($t = 1$), $S = 1$, $D = (\mathtt{0x01},\; \mathtt{0x00})$ over $\mathbb{F}_{2^8}$, so $P(x) = \mathtt{0x01} \oplus x$. Erase $D_0$ ($L_0 = \{0\}$, $L(x) = x$, $L'(0) = \mathtt{0x01}$) and receive repair ordinal $2$ (`packet_id = coord = 4`, block $\mathrm{blk} = 2$, coset $\{\omega_4 = \mathtt{0x5C},\; \omega_5 = \mathtt{0x5D}\}$):
> - **Wire byte & Tier $1 \to 2$ boundary for the same polynomial $P(x) = \mathtt{0x01} \oplus x$:** `coord = 4` emits `0x5D` (`1` B); `coord = 255` ($\omega_{255} = \mathtt{0x93}$) emits `0x92` (`1` B, last Tier-1 repair); `coord = 256` ($\omega_{256} = u = \mathtt{0x0100}$) lazily escalates to Tier 2 and emits $P(u) = \mathtt{0x0101}$, serialized as **`01 01 00 00`** (`4` B).
> - **Coset constant & exponent check:** $C_2 = s_1(\mathtt{0x5C}) = \mathtt{0x5C}^2 \oplus \mathtt{0x5C} = \mathtt{0xBC} \in \mathbb{F}_4 \setminus \{0, 1\}$, so $C_2^{-1} = \mathtt{0xBD}$ and $C_2^{-2} = \mathtt{0xBC}$ (since $\mathtt{0xBC}^3 = 1$).
> - **Raw weights vs. pre-divided weights:** $P(\omega_4) = \mathtt{0x5D}$, $L(\omega_4) = \mathtt{0x5C}$, $R(\omega_0) = \mathtt{0x5C}$, $R'(\omega_4) = \mathtt{0x01}$, $Z'(0) = 0$. Using **raw** weight $w_4 = P(\omega_4) L(\omega_4) / R'(\omega_4) = \mathtt{0x5D}\cdot\mathtt{0x5C} = \mathtt{0xBC}$, stage-0 $\mathrm{IFFT}_{\mathrm{blk}=2}([w_4, 0])$ (twiddle $s_0(\mathtt{0x5C}) = \mathtt{0x5C}$) gives $c_1 = \mathtt{0xBC}$, $c_0 = \mathtt{0xBC} \oplus \mathtt{0x5C}\cdot\mathtt{0xBC} = \mathtt{0x0C}$, so $F_2(0) = \mathtt{0x0C}$.
> - **Exact recovery:** Scaling raw-weight $F_2(0)$ by **$C_2^{-2} = \mathtt{0xBC}$** yields $\frac{R(\omega_0)}{L'(0)}\cdot C_2^{-2}\cdot F_2(0) = \mathtt{0x5C}\cdot\mathtt{0xBC}\cdot\mathtt{0x0C} = \mathtt{0x01} = D_0$ (**EXACT**), whereas scaling by $C_2^{-1} = \mathtt{0xBD}$ yields $\mathtt{0x5C}\cdot\mathtt{0xBD}\cdot\mathtt{0x0C} = \mathtt{0xBC}$ (**WRONG!**). *(Equivalently, if the weight already includes one factor of $C_b^{-1}$ as $P(\omega_r)L(\omega_r)/(C_b R'(\omega_r))$, then one remaining $C_b^{-1}$ is needed after the shifted IFFT, for the same total exponent $C_b^{-2}$. Note that Block $\mathrm{blk} = 1$ has $C_1 = s_1(v_1) = 1$, which hides this exponent bug completely!)*

**Boundary Case $e_0 = K = T$ (`T + 1` Coefficients):** When 100% of systematic packets are lost on a power-of-two $K = T$, $L(x) = s_t(x) = \bar{X}_T(x)$ has degree $T$ ($L'(\omega_\ell) \equiv 1$, $L(\omega_r) = s_t(\omega_r)$ in $O(1)$), and monic $R(x)$ requires **`T + 1` novel-basis coefficients** ($R[T] = 1$). Evaluating $R$ on any coset $\gamma \oplus V_t$ folds $R[0] \mathrel{\oplus}= R[T]\cdot s_t(\gamma)$ into a size-$T$ LCH-FFT, `deriv_novel` folds $R'[0] \mathrel{\oplus}= R[T]$ and sets $R'[T] = 0$, and monic subproduct multiplication of degrees $d_a + d_b = T$ runs cleanly in size $T$ (never $2T$!) because $s_t(V_t) = \{0\}$.

### 4.4 The 6 Public `FountainDecodeRegime` Diagnostics & Adaptive Dispatch Architecture

`FountainDecodeStats::regime` (`FountainDecodeRegime` in `include/cheetah_rateless/fountain.hpp`) exposes **6 non-`None` diagnostic regimes** (`ZeroLoss`, `RegimeA_Direct`, `RegimeA_Residual`, `RegimeB_Dense`, `RegimeC_Sparse`, `RegimeBC_Hybrid`). `ZeroLoss` returns before any repair sorting. For $e_0 \ge 1$, `FountainDecoder` sorts the $r = \texttt{received\_repair\_count}$ retained repair pairs (`O(r log r)`, which equals `O(e_0 log e_0)` when $r = e_0$), selects the first $e_0$, classifies the active repair blocks into $D$ dense blocks and $k_s$ sparse points, and only then dispatches in the exact precedence order implemented in `src/internal/fountain/fountain_decoder.cpp`:

```mermaid
flowchart TD
    Start["Decode K packets (e_0 lost sources)"] --> Z{"e_0 == 0?"}
    Z -->|"Yes"| R0["ZeroLoss: Direct Copy (no repair sort)"]
    Z -->|"No (e_0 >= 1)"| Cls["Sort r retained repairs, select e_0, classify blocks into D dense blocks + k_s sparse points"]
    Cls --> Dir{"1 <= e_0 <= eff_tau_direct?"}
    Dir -->|"Yes"| R1["RegimeA_Direct: Direct Tiled Cauchy MatMul"]
    Dir -->|"No"| CB1{"Complete (e0==K, K==T, total_blocks==1, num_dense_blocks==1) AND residual==Auto?"}
    CB1 -->|"Yes"| R2["RegimeB_Dense (Fast Full-Coset Shortcut when reached: 1 IFFT_blk + 1 FFT_0, 0 locators)"]
    CB1 -->|"No"| Res{"eff_tau_residual > eff_tau_direct AND e_0 <= eff_tau_residual AND total_blocks <= 2?"}
    Res -->|"Yes"| R3["RegimeA_Residual (when reached): Forward Residual Eq. 1 (skips known IFFT if 0 survivors; log-domain inverse construction if GF8/16 & e_0<=256, else weights fallback)"]
    Res -->|"No"| CB2{"Complete (e0==K, K==T, total_blocks==1, num_dense_blocks==1)?"}
    CB2 -->|"Yes"| R2
    CB2 -->|"No"| Part["Dispatch using the computed D, k_s"]
    Part -->|"D >= 1, k_s == 0"| R4["RegimeB_Dense (guarded Compact Pure-B Slab-Fused or Full-Stride Swap-Ratio)"]
    Part -->|"D == 0, k_s > 0"| R5["RegimeC_Sparse (Direct Cauchy if min(k_s,e_0)<=cfg.sparse_direct_max_count [default 32], else max_leaf=8 Subproduct Tree)"]
    Part -->|"D >= 1, k_s > 0"| R6["RegimeBC_Hybrid: Dense Cosets (C_b^-2) + Sparse Direct/Tree (C_b^-1)"]
```

*(Note the precedence order: `RegimeA_Direct` is tested **before** the complete-block shortcut — for example, default $K = T = 2$ with 2 repairs filling 1 block reports `RegimeA_Direct` unless `direct_cauchy_max_erasures` is lowered!)*

1. **`ZeroLoss` ($e_0 = 0$):** Copies surviving systematic packets directly with zero transforms.
2. **`RegimeA_Direct` ($1 \le e_0 \le \tau_{\mathrm{direct}}$):** Evaluates Eq. (2) directly via log-domain / Montgomery batch inversion and a single L2-tiled SIMD Cauchy matrix-matrix multiply (`matmul_gf{8,16,32}`), reaching `26–31 GB/s` on 1 core at $K = 64, 5\%$ loss.
3. **`RegimeA_Residual` (when reached, i.e., not intercepted by the complete-block shortcut: $\tau_{\mathrm{direct}} < e_0 \le \tau_{\mathrm{residual}}$ AND $\le 2$ active repair blocks, where `mode1_tau_residual` scales as $4\lfloor\sqrt{K}\rfloor$ — or $3\lfloor\sqrt{K}\rfloor$ on non-GFNI **SIMD** for $K \le 1024$; `Scalar` uses `4` — clamped to $[32, 1024]$ and capped at $K$):** Runs one unweighted base-tier `IFFT_0` on known survivors when at least one source survived (skipped when `0` survivors; uses full fused `ifft` whenever $(K - e_0)\cdot 4 \ge T$), evaluates $P_{\mathrm{known}}(\omega_r)$ via `fft_targets` to form residuals $\Delta_r = P(\omega_r) \oplus P_{\mathrm{known}}(\omega_r)$, and solves the $e_0 \times e_0$ Cauchy system $E(\omega_\ell) = \frac{R(\omega_\ell)}{L'(\omega_\ell)} \bigoplus_r \frac{\Delta_r L(\omega_r)}{s_t(\omega_r) R'(\omega_r)(\omega_\ell \oplus \omega_r)}$:
   - For **`GF8` and `GF16` with $e_0 \le 256$** (when the log-matrix path is available), uses **direct construction of the scaled `GF8`/`GF16` inverse Cauchy matrix using logs modulo 255 / 65,535 and symmetric within-set difference sums** (`build_log_cauchy_inverse_matrix`; the resulting matrix is generally nonsymmetric because its row and column factors differ — zero `SubproductTree`s, zero $E^2$ inversions; in a historical Wave-1 pinned-core microbenchmark report at `K = 1024, S = 1408 B, E = 57` without a checked-in CSV row, this reduced scalar setup **`24.4×`**: `~66 us -> 2.70 us`).
   - For **`GF32`**, $e_0 > 256$, or when the log-matrix path is unavailable, falls back to $O(e_0 \log^2 e_0)$ `CauchyBurstWeights` + tiled `matmul`. Across the displayed $K = 4096, S = 1408\,\mathrm{B}$, `AVX2+GFNI` slice of [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md) Exp 4, `RegimeA_Residual` outperformed `RegimeB_Dense` by **`1.32×`–`2.14×`** (`1.05×`–`4.47×` across all recorded residual-band cells in `build-experiments/exp4_output.txt`).
4. **`RegimeB_Dense` ($k_s = 0$, $D \ge 1$ Dense Cosets — selected as a function of active repair blocks and configuration; common Block-0 transforms $O(T \log T)$ + sum of per-block pruned/full dense IFFTs [up to $O(T \log T)$ each] + dense accumulation across width $S$):**
   - *Fast Full-Coset Shortcut (when reached):* When $e_0 = K = T$ and all $T$ received repairs fill a single complete classified-dense aligned block $\mathrm{blk}^* \ge 1$, `coeffs = IFFT_{blk*}(R)` followed by `FFT_0(coeffs)` recovers all $K$ packets in **1 IFFT + 1 FFT with zero locators and zero derivatives** (reporting `FountainDecodeRegime::RegimeB_Dense`).
   - *Guarded Compact Pure-B Slab-Fused Swap-Ratio (with full-stride fallback):* In synchronous `decode_block()`, borrowed-input direct-pointer indexing bypasses staging inputs into the persistent `src_plane`/`rep_plane` staging banks (which reserve **`3.0 MiB`** of capacity across both 4-plane banks at $K = 1024, S = 1408, d = 384$, avoiding **`1.5 MiB`** of staging writes for one selection of $K$ padded rows, while `required_workspace_bytes` still reserves full staging capacity). When eligible, Tier-2 quarter-planes pack as `[P0 | P2]` and `[P1 | P3]` (`2L = 704 B = 11` full ZMMs at `S = 1408 B`, zero `{k1}` tail mask, zero wire change) inside compact DTLB-friendly slabs (`local_stride = w_slab`). Inside each slab: `pre-scale` $S_0 \to \text{local\_g}$, occupancy-gated full `IFFT_0`, single-pass ascending `deriv_novel`, dense-block `IFFT_{blk}` with $C_b^{-2}$ pre-scale XORed into `local_g`, leaf-occupancy-gated `FFT_0`, and **fused `post_scale` + lost-only egress** directly to `out_src_ptrs[L_0]` while cache-hot.
5. **`RegimeC_Sparse` ($D = 0, k_s > 0$) & 6. `RegimeBC_Hybrid` ($D \ge 1, k_s > 0$):**
   - **Block Classification & Mask-Geometry Modeled Partition Search:** Block classification (performed before the `Dir`/`Res` tests) uses, in order: an explicit `dense_block_min_packets` threshold when configured; the complete-block rule ($e_0 = K = T$ with one active block); for $T \le 256$, a count threshold $\max(4, \lfloor t/2 \rfloor)$ (or a full block); otherwise the modeled partition search below (with an allocation-failure fallback threshold $\max(8, T \gg 5)$). In that eligible branch, uniformly scattered repairs cost **`5.12×` in expectation** more radix-2 pairs per block than prefix-packed repairs at identical occupancy ($349{,}485.6$ expected vs. $68{,}299$ prefix at $T = 65{,}536, m = 650$; maximally spread reaches $368{,}630 = 5.40\times$). Starting from sorted block offsets, **exact occupied-subtree counts feed the modeled partition search**: adjacent `xor` difference histograms and per-block stage scans ($O(e_0 + Bt)$, with $t \le 24$) compute each block's exact occupied subtree counts $a_j(U_b)$, stage-tier-weighted butterfly cost $W_D(U_b)$ (accounting for `count * 4 >= T` full-IFFT promotion), and XOR accumulation cost; sorting the $B$ active blocks ($O(B \log B)$) and pricing the finish recursion and candidate partitions (including ordered prefixes) splits them into $S_{\mathrm{dense}}$ (`RegimeB_Dense`, weight $C_b^{-2}$) and $R_{\mathrm{sparse}}$ (`RegimeC_Sparse`, weight $C_b^{-1}$). Loss percentage is not itself a dispatch rule: in the recorded `results/competitors/serval_mode1.csv` cells ($S = 1408\,\mathrm{B}$, 1T `AVX-512+GFNI`), $K = 64$ at `5%` selected `RegimeA_Direct` ($e_0 = 1$) and at `50%` selected `RegimeA_Residual` ($e_0 = 32$); $K \in \{1024, 4096\}$ selected `RegimeA_Residual` at `5%` and `RegimeB_Dense` at `50%`; $K \ge 16{,}384$ selected `RegimeB_Dense` at both `5%` and `50%`; and every recorded `99%` row selected pure `RegimeC_Sparse` (avoiding a modeled `27.7 GB` of XOR churn at $K = 65{,}536$).
   - **Sparse Accumulation (`cfg.sparse_direct_max_count`, default `32`, & Frequency-Cached `max_leaf = 8` Subproduct Tree):** For $R_{\mathrm{sparse}}$ ($\lvert R_{\mathrm{sparse}} \rvert = k_s$), each sparse repair carries full weight $w_r = P(\omega_r) L(\omega_r) / (s_t(\omega_r) R'(\omega_r))$ (using full $R'(\omega_r)$ across both dense and sparse sets so `RegimeBC_Hybrid` sums cleanly). When $\min(k_s, e_0) \le \text{cfg.sparse\_direct\_max\_count}$ (default `32`), sparse contributions accumulate via direct tiled Cauchy without a payload tree. Above that threshold, Serval builds the scalar binary subproduct tree for $A_{\mathrm{sp}}(x) = \prod_{r \in R_{\mathrm{sparse}}}(x \oplus \omega_r)$ (**reusing an eligible, available `r_tree`** when $S_{\mathrm{dense}} = \emptyset$) and caches $\mathrm{FFT}(A_L, S_{\mathrm{node}})$ and $\mathrm{FFT}(A_R, S_{\mathrm{node}})$ once. Leaves of size $d \le 8$ emit $N_j = \bigoplus_i ([\bar{X}_j] (A_I / (x \oplus \omega_{r_i})))\, w_i$ directly (approximately `8×` fewer internal merge nodes than `max_leaf = 1`), and internal nodes merge via a zero-copy recursive merge whose internal peak is below $3\,\operatorname{next\_pow2}(k_s)$ rows per plane (`src/internal/poly/poly_trees.cpp`, while the fountain decoder's outer workspace estimator in `src/internal/fountain/fountain_decoder.cpp` retains its conservative 4-row-factor bound; the same library also provides transposed sparse scale-building and slab-evaluation APIs used by `emit_repair_set` in §4.2):
     ```math
     \bigoplus_{r \in R_{\mathrm{sparse}}} \frac{w_r}{x \oplus \omega_r} \;=\; \frac{N_{\mathrm{sp}}(x)}{A_{\mathrm{sp}}(x)},
     \qquad N_{\mathrm{node}} = N_L A_R \oplus N_R A_L \quad (\deg N_{\mathrm{node}} < k_L + k_R \le S_{\mathrm{node}})
     ```
     The merge costs $O(k_s \log^2 k_s)$ per lane across payload width $S$. The decoder zero-pads its numerator to $T$ coefficients and evaluates the lost positions with output-pruned `fft_targets` on $L_0$, combines $N_{\mathrm{sp}}/A_{\mathrm{sp}}$ with any existing contribution, and applies $R/L'$. In pure `RegimeC_Sparse` without a survivor term ($A_{\mathrm{sp}} = R$), the result simplifies to $N_{\mathrm{sp}}/L'$, which the decoder scales directly (skipping the separate denominator evaluation, division, and XOR accumulation).

### 4.5 End-Around-Carry FWHT & Rank #1 Shifted-$\mathbb{F}_{2^{16}}$ FWHT Tier-3 Locators

#### 1. Tier 1 & Tier 2: End-Around-Carry SIMD FWHT mod $255$ / $65535$ (`27 -> 13` Collapse)

Over $\mathbb{F}_{2^w}$ ($w \in \{8, 16\}$, $M = 2^w - 1$), discrete logs turn locator products into modular XOR-convolutions. For root subset $E \subseteq [0, N)$ ($N = 2^k \le 2^w$) and shift $\gamma \in \mathbb{F}_{2^w}$, setting $g_\gamma[d] = \log(\gamma \oplus \omega_d)$ (and $0$ when $\gamma \oplus \omega_d = 0$) makes $h_\gamma[m] = \sum_{e \in E} g_\gamma[m \oplus e] \pmod{M}$ evaluate **both** $L(\gamma \oplus \omega_m)$ (off-root) and $L'(\gamma \oplus \omega_m)$ (on-root, self-term skipped by sentinel $0$) simultaneously via $\exp(h_\gamma[m])$.

- **Exact modular inverse of $N = 2^k$:** Since $2^w \equiv 1 \pmod{2^w - 1}$, $N^{-1} \equiv 2^{(w - (k \bmod w)) \bmod w} \pmod{M}$ (pre-baked into every cached kernel spectrum $\widehat{K}_\gamma$).
- **Strict canonical end-around-carry SIMD (`src/internal/core/fwht_{avx512,avx2}.cpp`):** Unreduced $N = 65{,}536$ sums reach $65{,}534 \times 65{,}536 > \mathrm{INT32\_MAX}$. Serval enforces canonical $[0, M - 1]$ at every butterfly stage via branchless unsigned 32-bit end-around-carry with **logical** right shifts (`s = x + y`, `d = (x - y) mod 2^32` for $x, y \in [0, M - 1]$):
  ```math
  \mathrm{add}_M(x, y) = \big(s + ((s + 1) \gg w)\big) \,\&\, M, \qquad
  \mathrm{sub}_M(x, y) = \big(d - (d \gg 31)\big) \,\&\, M,
  ```
  and folds canonical pointwise products $p = x \cdot y \le 65{,}534^2 < 2^{32}$ via $t = (p \,\&\, M) + (p \gg w) \le 2M - 3$ into $[0, M - 1]$ in one carry step.
- **2-Block Log-Domain Linearity (`27 -> 13` FWHTs, `9` if $e_0 = T$) & Cached `.bss` Spectra:** A cold 2-block call computes only 3 mask transforms ($A = H\mathbf{1}_L$, $B_0 = H\mathbf{1}_{U_0}$, $B_1 = H\mathbf{1}_{U_1}$), 4 kernel builds (or fewer on warm calls reusing `.bss`-cached $\widehat{K}_0$ and $\widehat{K}_{s_1}$, using one initializing thread while contenders briefly spin, then yield, then sleep between readiness checks on POSIX and Windows, and a ready hit takes one acquire load, with 0 `__cxa_guard` and 0 global constructors), and 6 inverse FWHTs (`13` total, dropping to `9` when $e_0 = T$ since $L = s_t$ needs no FWHT). *(In a historical Wave-1 pinned-core microbenchmark report on `AVX-512+GFNI` at $T = 1024, e_0 = 507$ without a checked-in CSV row, warm locator time was `3.62 us`.)*

#### 2. Rank #1 Breakthrough: Shifted-$\mathbb{F}_{2^{16}}$ FWHT Tier-3 Locators (Theorems 4.3A & 4.3B)

In pre-optimization baseline sweeps (`results/baseline_pre_opt/competitors/serval_mode1.csv`, `S = 1408 B`, `50%` loss, 1T `AVX2+GFNI`), full-block Mode 1 decode took **`606.3 ms`** at $K = 65{,}536$ and **`4,229.6 ms`** at $K = 262{,}144$, with naive $\mathbb{F}_{2^{32}}$ scalar `SubproductTree` locators accounting for an inferred **`95.7%`** at $K = 65{,}536$ (`~580 ms`) and **`75.4%`** at $K = 262{,}144$ (`~3,190 ms`) of wall time (*the separate `67%` figure in [`docs/ALGORITHMIC_OPTIMIZATIONS.md`](docs/ALGORITHMIC_OPTIMIZATIONS.md) applies to $K = 50{,}000$*), even though all repairs occupied $B \in \{1, 2\}$ aligned $T$-blocks.

> **Theorem 4.3A (1-Block & 2-Block Shifted-$\mathbb{F}_{2^{16}}$ Tier-3 Locator Collapse, $T \le 65{,}536$).**  
> *Dispatch gate (`compute_swap_ratio_locators_gf32` in `src/internal/poly/locators.cpp`): 1 or 2 selected repair blocks, $T \le 65{,}536$, and $e_0 \ge \max(64, T \gg 6)$. Let aligned repair block $b \in \{0, 1\}$ have 32-bit shift $h_b = \omega_{32}(\mathrm{blk}_b \cdot T)$ and local occupied offset set $U_b \subseteq [0, T)$ ($c_b = \lvert U_b \rvert$). Define the translated local polynomial inside the **16-bit subfield**:*
> ```math
> Q_b(y) \;=\; \prod_{u \in U_b} (y \oplus \omega_{16}(u)) \;\in\; \mathbb{F}_{2^{16}}[y], \qquad R_b(x) \;=\; Q_b(x \oplus h_b).
> ```
> *Because $(h_b \oplus \omega_u) \oplus (h_b \oplus \omega_v) = \omega_u \oplus \omega_v \in \mathbb{F}_{2^{16}}$, evaluation splits into **three mutually exclusive occupancy branches**:*
> - **Case 1 — Empty ($c_b = 0$):** *$Q_b(y) \equiv 1$ (no work; cross-block contribution is $1$).*
> - **Case 2 — Full Coset ($c_b = T$, i.e., $U_b = [0, T)$):** *$Q_b(y) = s_t(y) = \bar{X}_T(y)$ directly — home derivative is $R'_b \equiv 1$, and cross-block evaluation at any shift $d \notin V_t$ is constant $Q_b(d \oplus \omega_m) = s_t(d)$ (computed via `eval_s_gf32(t, d)`, never `eval_s_gf16`). **Never pass a full coset through Case 3's zero-and-$T$-point-IFFT step**: zeroing all $T$ samples would wrongly interpolate the zero polynomial instead of $\bar{X}_T$, changing e.g. at $t = 16$ the value $Q_b(\omega_{65536}) = s_{16}(\omega_{65536})$ from `1` to `0`!*
> - **Case 3 — Partial Occupancy ($0 < c_b < T$, so $\deg Q_b = c_b < T$):**
>   1. *16-Bit Self-Evaluation:* Run one zero-shift `eval_locator_gf16_fwht_precomputed` using cached $\widehat{K}_0$ to obtain $Q'_b(\omega_u) = R'_b(h_b \oplus \omega_u)$ on $U_b$ and $Q_b(\omega_u)$ off $U_b$. **Save root derivatives on $U_b$ immediately.**
>   2. *16-Bit Interpolation (Root-Zeroing Guard):* Zero every occupied slot $u \in U_b$ (since $Q_b(\omega_u) = 0$) and run one zero-shift `lch_ifft_scalar_gf16` to recover the exact novel-basis coefficients of $Q_b \in \mathbb{F}_{2^{16}}[y]$.
>   3. *Subfield-Collapsed Cross-Block Evaluation in $\mathbb{F}_{2^{32}}$ (Full 32-Bit Shift Guard):* Run top-down `lch_fft_scalar_gf32_from_gf16(in16, out32, T, rel_shift)` at full 32-bit `rel_shift = h_b` (onto Block 0) or `rel_shift = h_0 ^ h_1` (between blocks 0 and 1, never truncated to 16 bits). By Theorem 3.1(3), `blk = 1` executes **zero full `gf32_mul`s**. For the roadmap's $T = 65{,}536, e_0 = 32{,}671, B = 1$ workload ([`docs/ALGORITHMIC_OPTIMIZATIONS.md`](docs/ALGORITHMIC_OPTIMIZATIONS.md)), the two shifted FFTs together account for approximately `1.05M` mostly `GF8`/`GF16` multiplications; the comparison `r_tree` build alone was estimated at `4.97M` `GF32` multiplications.

> **Theorem 4.3B ($C \in \{2, 4\}$ $V_{16}$-Coset Decomposition for $T \in \{131{,}072,\; 262{,}144\}$).**  
> *Dispatch gate (`compute_swap_ratio_locators_gf32` in `src/internal/poly/locators.cpp`): 1 or 2 selected repair blocks, $T \in \{131{,}072,\; 262{,}144\}$, and `e0 >= (T >> 5)` for 1 selected repair block (`4,096` at $T = 131{,}072$; `8,192` at $T = 262{,}144$) or `e0 >= T / 24` for 2 selected repair blocks (`5,461` at $T = 131{,}072$; `10,922` at $T = 262{,}144$). Split each $T$-block (global origin $h_b$) into $C = T / 65{,}536 \in \{2, 4\}$ $V_{16}$-cosets with block-local offsets $\eta_c = \omega_{32}(c \ll 16)$ and **global coset origins $h_b \oplus \eta_c$**. Apply the exact same **three exclusive empty / full ($s_{16}$) / partial branches** per $65{,}536$-point subcoset — using zero-shift $\mathbb{F}_{2^{16}}$ FWHT + $\mathbb{F}_{2^{16}}$ IFFT on partial subcosets and `lch_fft_scalar_gf32_from_gf16(in16, out32, 65536, eta_c ^ eta_d)` for intra-block cross-coset evaluation (never 16-bit FWHT since $\eta_c \oplus \eta_d \notin \mathbb{F}_{2^{16}}$). Then **apply the occupancy split again to the enclosing $T$-block**:*
> - *An **empty** block ($c_b = 0$) contributes $1$.*
> - *For **partial occupancy** ($0 < c_b < T$), preserve the home derivatives, put zero at occupied value slots, interpolate the degree-$< T$ local factor with a length-$T$ `GF32` IFFT, and evaluate it at the relative cross-block shift via a length-$T$ `GF32` FFT.*
> - *For a **full** enclosing block ($c_b = T$), the local factor is $s_t = \bar{X}_T$ directly: its home derivative is $1$, and its value on a block at relative shift $d$ is `eval_s_gf32(t, d)` (never zero all $T$ samples into a length-$T$ IFFT, which would wrongly return $0$ instead of $s_t$).*

- **Measured End-to-End Impact vs. Isolated Locator Collapse (`S = 1408 B`, `50%` loss, 1T):**
  - *Isolated scalar locator collapse (`docs/ALGORITHMIC_OPTIMIZATIONS.md` inferred baseline vs. separate isolated Wave-1 shifted-FWHT report without a checked-in CSV row):* Eliminating `SubproductTree` construction reduces scalar locator work from `~580 ms -> ~2.3 ms` (**`252.2×`**) at $K = 65{,}536$ and from `~3,190 ms -> ~34.9 ms` (**`91.4×`**) at $K = 262{,}144$.
  - *Measured full end-to-end Mode 1 decode (`results/baseline_pre_opt/competitors/serval_mode1.csv` $\to$ `results/competitors/serval_mode1.csv`):* Once scalar locators drop from **`95.7%`** (at `65K`) and **`75.4%`** (at `262K`) down to **`1.79%`** (`2.3 / 128.8`) and **`5.25%`** (`34.9 / 665.1`) of the quoted `AVX-512+GFNI` totals (cross-run estimates from isolated locator time divided by measured end-to-end CSV time; the CSVs contain no locator profile column), payload Tier-3 FFTs become the bottleneck — delivering **`3.63×` (`AVX2+GFNI`: `606.3 ms -> 166.9 ms`) / `4.71×` (`AVX-512+GFNI`: `128.8 ms` vs `AVX2+GFNI` baseline)** end-to-end at $K = 65{,}536$, and **`5.41×` (`AVX2+GFNI`: `4,229.6 ms -> 782.3 ms`) / `6.36×` (`AVX-512+GFNI`: `665.1 ms` vs `AVX2+GFNI` baseline)** end-to-end at $K = 262{,}144$.

> **Worked Hex Example (Theorem 4.3A Shifted-$\mathbb{F}_{2^{16}}$ Tier-3 Locator Algebra, $T = 4, \mathrm{blk} = 16{,}384$):**  
> *(Note: $T = 4$ verifies the Theorem 4.3A algebraic identity directly; the live production gate requires $e_0 \ge \max(64, T \gg 6)$.)* Suppose $T = 4$ ($V_2 = \{\mathtt{0x00}, \mathtt{0x01}, \mathtt{0xBC}, \mathtt{0xBD}\}$) and repair block $\mathrm{blk} = 16{,}384$ has 32-bit shift $h_0 = \omega_{32}(65{,}536) = v = \mathtt{0x00010000}$ with occupied offsets $U_0 = \{0, 1\}$ (coords `65536, 65537`; partial occupancy $0 < c_0 = 2 < 4$).
> 1. *16-bit local FWHT:* $Q_0(y) = (y \oplus 0)(y \oplus 1) = y^2 \oplus y = s_1(y)$. Raw FWHT outputs $[Q'_0(0), Q'_0(1), Q_0(\mathtt{0xBC}), Q_0(\mathtt{0xBD})] = [1, 1, 1, 1]$. Save derivatives $R'_0 = [1, 1]$.
> 2. *Zero roots & 4-point IFFT over $\mathbb{F}_{2^{16}}$:* Zero $U_0 \to [0, 0, 1, 1] \xrightarrow{\text{4-pt IFFT over }\mathbb{F}_{2^{16}}} \text{novel coeffs } [0, 0, 1, 0]$ (exact $\bar{X}_2 = s_1(y)$).
> 3. *32-bit cross-block FFT at `rel_shift = 0x00010000`:* Since $s_1(v \oplus \omega_m) = (v^2 \oplus v) \oplus s_1(\omega_m) = \beta \oplus s_1(\omega_m) = \mathtt{0x2000} \oplus s_1(\omega_m)$, evaluating $Q_0$ on Block 0 yields $R(V_2) = [\mathtt{0x00002000},\; \mathtt{0x00002000},\; \mathtt{0x00002001},\; \mathtt{0x00002001}]$, matching direct $\prod_{u \in \{0,1\}}(\omega_m \oplus v \oplus \omega_u)$ bit-for-bit!

### 4.6 Mode 1 Memory Footprint Estimators, Best-Effort Huge Pages & Thread-Independent Wire Determinism (`T_enc != T_dec`)

- **Exact Persistent Encoder Workspace Formula (`FountainEncoder::required_workspace_bytes` in `src/internal/fountain/fountain_encoder.cpp`):** For valid $(K, S)$ with dyadic domain $T = \operatorname{next\_pow2}(K)$, quarter-plane alias-free row stride $d = \operatorname{fountain\_plane\_row\_stride}(S)$, and effective micro-coset cache rows $c = \text{compute\_emit\_cache\_rows}(T, \mathrm{cfg}) \in [0, \min(256, T/4)]$, persistent encoder workspace (excluding caller-supplied emit scratch) is:
  ```math
  \mathrm{WS}_{\mathrm{enc}}(K, S, \mathrm{cfg}) \;=\; 4(T + c)\,d \;+\; \operatorname{align}_{64}(K) \;+\; 256 \text{ bytes}.
  ```
  *Worked concrete example:* At $K = 100, S = 1409$ (default `single_emit_cache_rows = 16`): $T = 128$, $c = 16$, $L = \lceil 1409/4 \rceil = 353$, $d = \operatorname{align}_{64}(353) = 384$ (not a 1024 B multiple), $\operatorname{align}_{64}(100) = 128$, giving $4(128 + 16)(384) + 128 + 256 = \mathbf{221{,}568\text{ bytes}}$.
- **Horizon-Independent Decoder Workspace (`FountainDecoder::required_workspace_bytes` in `src/internal/fountain/fountain_decoder.cpp`):** Completely **independent of `max_packet_id`** even at coordinate `0xFFFFFFFF`, combining:
  1. persistent packet staging planes ($O(T \cdot L_{\mathrm{stride}})$) and per-thread transform slab scratch;
  2. the scalar subproduct-tree coefficient pool reserving **$K(\lceil \log_2 K \rceil + 2) + (2K + 1)$ coefficient elements** (`14,337` elements at $K = 1024$), with node metadata and temporary work charged separately (`src/internal/poly/poly_trees.cpp`); and
  3. the separate sparse-tree frequency pool reserving **$4T(\log_2 T + 2)$ tier elements**, with leaf matrices and node metadata charged additionally (non-negligible for very small $S$).
- **Best-Effort Linux Huge-Page Hint (`src/workspace.cpp`):** For qualifying owned `Workspace` allocations of at least `2 MiB` on Linux, the allocator attempts 2 MiB alignment and advises `madvise(MADV_HUGEPAGE)` on that successful path to reduce DTLB misses on multi-megabyte transform arenas, falling back cleanly to ordinary 64-byte alignment if 2 MiB allocation is unavailable.
- **Strict Thread-Independent Wire Determinism (`T_enc != T_dec`):** Because all finite-field arithmetic is exact and associative/commutative over $\mathbb{F}_{2^{32}}$, parallel `ParallelForFn` workers partition strictly disjoint byte lanes, quarter-planes, or independent coset blocks and execute a synchronous join before any consumer reads results. Fixing $(K, S, \text{source bytes}, \text{packet IDs})$ guarantees **bit-identical wire packets and decoded outputs regardless of worker count or host ISA** — verified across asymmetric combinations (`16 -> 1`, `1 -> 16`, cross-ISA `7 -> 3`, and `64 -> 1` / `7 -> 13`) in `tests/test_fuzz_differential.cpp`.

---

## 5. Mode 2: Zero-Delay Causal Sliding-Window FEC (`StreamEncoder` / `StreamDecoder`)

### 5.1 Causal Cauchy Parity Model, Coordinate Disjointness & Byte-Level Wire Format

Mode 2 protects a continuous source packet stream $D_0, D_1, \dots$ (consecutive sequence numbers up to public limit `kStreamMaxSequence = UINT64_MAX - 32` in `include/cheetah_rateless/stream.hpp`) over a causal sliding window $[W_{\mathrm{start}}, W_{\mathrm{end}})$ of width $W_{\mathrm{end}} - W_{\mathrm{start}} \le W \le 16{,}384$ with **zero block-buffering emission delay** — meaning the sender can emit a causal repair packet immediately upon any source packet arrival without waiting to fill a block, while receiver recovery latency depends on the algebraic rank of the covering masked-Cauchy equations. Source sequence `seq` maps cyclically into the low 15-bit subspace $V_{15} \subset \mathbb{F}_{2^{16}}$ using the **15-bit coordinate index** (`bit 15 = 0` on the index, NOT bit 15 of the field element — e.g., index `512` maps to $\omega_{512} = \mathtt{0xBC00}$):

```math
y(\mathrm{seq}) \;=\; \omega_{\mathrm{seq} \,\&\, 32767} \;\in\; V_{15}.
```

Because $W \le 16{,}384 < 32{,}768 = \lvert V_{15} \rvert$, every active source packet in any window has a guaranteed pairwise-distinct coordinate. Encoder-generated parity coordinates lie strictly outside $V_{15}$ (integer index `repair_coord` in $[0, 2^{16})$ for `GF16` and $[0, 2^{24})$ for `GF32`; a legal custom `RepairHeader` may also supply an index whose field element $x_r = \omega_{\texttt{repair\_coord}}$ lies inside $V_{15}$ provided it avoids every covered source coordinate in $[L_r, U_r)$). Every causal repair packet emitted at field coordinate $x_r$ covering $[L_r, U_r)$ satisfies the **exact Cauchy parity oracle identity**:

```math
P_r \;=\; \bigoplus_{j = L_r}^{U_r - 1} \frac{D_j}{x_r \oplus y(j)}.
```

**Mode 2 Byte-Level Wire & Header Layout (`RepairHeader` in `include/cheetah_rateless/stream.hpp`, validation in `src/internal/stream/stream_decoder.cpp`):**

| Component | Native Size / Offsets | Field Semantics & Wire Rules |
| :--- | :--- | :--- |
| **`RepairHeader`** | **`32` bytes** (zero padding) | `0..7`: `win_start` (`u64`, inclusive), `8..15`: `win_end_exclusive` (`u64`, exclusive), `16..23`: `repair_seq` (`u64`, monotonic ordinal for encoder-generated repairs; decoder admission permits reordering), `24..27`: `repair_coord` (`u32`, integer index $< 2^{16}$ for `GF16` / $< 2^{24}$ for `GF32`), `28..29`: `flags` (`u16`; bit 0 = `kRepairFlagParityGf32`, **all other bits MUST be 0**), `30..31`: `reserved` (`u16`, **MUST be 0**). *(Native struct layout; serialize explicitly in little-endian byte order when transmitting across heterogeneous architectures.)* |
| **Source Packet** | Exact **`S` bytes** | Raw application payload. |
| **`GF16` Repair Payload** (default) | Exact **`2 * ceil(S / 2)` bytes** | 2 half-planes `P0[0..L-1] \|\| P1[0..L-1]` ($L = \lceil S/2 \rceil$, final byte of `P1` zero-padded on source input when $S$ is odd; never truncate repair bytes). |
| **`GF32` Repair Payload** (opt-in) | Exact **`4 * ceil(S / 4)` bytes** | 4 quarter-planes `P0 \|\| P1 \|\| P2 \|\| P3` ($L = \lceil S/4 \rceil$, bytes $[S, 4L)$ zero-padded on source input — including when $S \equiv 2 \pmod 4$; never truncate repair bytes). |

### 5.2 Theorem 5.1: Origin-Translated Subspace-Cauchy Chunk Factorization

Direct Cauchy accumulation over $W = 16{,}384$ costs $O(W)$ vector multiplies per repair. Mode 2 instead groups contiguous source packets into dyadically aligned chunks of size $G = 2^g \in [16, 256]$ whose unshifted transforms use **pure-$\mathbb{F}_{2^8}$ twiddles** (`0.50` generic radix-2 muls/B/stage across each decoupled byte plane, while multi-plane lanes represent elements of the configured `GF16` or `GF32` parity field):

> **Theorem 5.1 (Origin-Translated Subspace-Cauchy Chunk Factorization).**  
> *Let $C = [\mathrm{base}, \mathrm{base} + G)$ be a dyadically aligned source chunk ($G = 2^g$, $(\mathrm{base} \,\&\, (G - 1)) = 0$, not crossing a $32{,}768$ rollover boundary), so $y(\mathrm{base} + t) = \omega_{\mathrm{base} \bmod 32768} \oplus \omega_t$ for all $0 \le t < G$. Let $\tilde{D} = \mathrm{IFFT}_{V_g}(D_{\mathrm{base}}, \dots, D_{\mathrm{base}+G-1})$ at **`shift = 0`** (using pure-$\mathbb{F}_{2^8}$ twiddles whenever $G \le 256$). Then for every parity coordinate $x_r \notin \omega_{\mathrm{base} \bmod 32768} \oplus V_g$, setting $Z := x_r \oplus \omega_{\mathrm{base} \bmod 32768}$:*
> ```math
> \bigoplus_{t=0}^{G-1} \frac{D_{\mathrm{base}+t}}{x_r \oplus y(\mathrm{base}+t)}
> \;=\;
> \bigoplus_{t=0}^{G-1} \frac{D_{\mathrm{base}+t}}{Z \oplus \omega_t}
> \;=\;
> \frac{\tilde{D}(Z)}{s_g(Z)}.
> ```
> *(No formal-derivative computation since $s'_g \equiv 1$, no coefficient reversal, and no extra scaling constant!)*

**Proof.** Because $\tilde{D}(x)$ is the unique degree-$< G = 2^g$ polynomial satisfying $\tilde{D}(\omega_t) = D_{\mathrm{base}+t}$ on $V_g$, and $s_g(x) = \prod_{z \in V_g}(x \oplus z)$ has constant derivative $s'_g \equiv 1$ (Theorem 2.1), Lagrange interpolation over $V_g$ gives $\tilde{D}(Z) = s_g(Z) \bigoplus_{t=0}^{G-1} \frac{D_{\mathrm{base}+t}}{Z \oplus \omega_t}$. Since $x_r \notin \omega_{\mathrm{base}\bmod 32768} \oplus V_g$, $Z \notin V_g \implies s_g(Z) \neq 0$; dividing by $s_g(Z)$ completes the proof. ■

**The $g \ge p$ vs. $g < p$ Denominator Trap:** Parities are emitted in aligned $V_4$ micro-cosets $C^{\mathrm{par}}_m = \gamma_m \oplus V_p$ of size $B_p = 2^p = 16$ ($p = 4$), so $x_r = \gamma_m \oplus \omega_q$ ($0 \le q < 16$) and $Z_q = h \oplus \omega_q$ with $h = \gamma_m \oplus \omega_{\mathrm{base}\bmod 32768}$:

```math
s_g(Z_q) \;=\; s_g(h) \oplus s_g(\omega_q).
```

- **When $g \ge p$ ($G \ge 16$):** Every $\omega_q \in V_4 \subseteq V_g \implies s_g(\omega_q) \equiv 0$, so $s_g(Z_q) = s_g(h) \neq 0$ is **strictly constant across all 16 parities**!
- **When $g < p$ ($G \in \{1, 2, 4, 8\}$):** $s_g(\omega_q)$ takes $2^{p-g}$ distinct values **including zero** ($s_g(\omega_q) = 0$ on $V_g \subset V_p$). For a disjoint parity coset ($h \notin V_p$), the **translated denominators $s_g(h \oplus \omega_q) = s_g(h) \oplus s_g(\omega_q)$** are all strictly nonzero, yet vary across $2^{p-g}$ distinct values over $q \in [0, 16)$, breaking shared denominator scaling. Mode 2 therefore commits chunks strictly at $G \ge 16$ and handles the $< 16$ unaligned left-edge and live right-tail packets via direct SIMD Cauchy accumulation — preserving zero-delay emission with zero denominator splits.

### 5.3 Theorem 5.2: Single-Read Weighted `Flat256` Fold ($\lambda_t$) & Why `Flat256Ring` Beats Bentley–Saxe

Naively folding each committed 256-chunk down to 16 parities via 4 upper `fft_subcoset` stages (`256 -> 128 -> 64 -> 32 -> 16`) transfers $3(128 + 64 + 32 + 16) = 720$ logical rows per chunk (or `752` logical rows if a separately materialized $s_g(h)^{-1}$ scale reads and writes the 16 output rows). Factoring out the upper novel-basis constants collapses all upper stages and the $s_g(h)^{-1}$ division into **one single-read linear combination** in the configured parity field:

> **Theorem 5.2 (Single-Read Weighted `Flat256` Fold).**  
> *Let a committed chunk of size $G = 2^g$ ($4 \le g \le 8$) have unshifted `shift = 0` IFFT coefficients $d_0, \dots, d_{G-1}$ (computed with pure-$\mathbb{F}_{2^8}$ twiddles) and coset shift $h = \gamma_m \oplus \omega_{\mathrm{base}\bmod 32768}$. Because $s_i(h \oplus \omega_u) = s_i(h)$ is strictly constant across all $u \in [0, 16)$ for every $i \ge 4$, factoring $\bar{X}_{16t + j}(h \oplus \omega_u) = \bar{X}_j(h \oplus \omega_u) \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}}$ yields identically in the configured parity field (`GF16` or `GF32`):*
> ```math
> \lambda_t \;=\; s_g(h)^{-1} \prod_{i=4}^{g-1} s_i(h)^{t_{i-4}} \quad (0 \le t < G/16), \qquad
> p_j \;=\; \bigoplus_{t=0}^{G/16 - 1} \lambda_t \, d_{16t + j} \quad (0 \le j < 16),
> ```
> *followed by **one** 16-point shifted $\mathrm{FFT}_{16}(p, \mathrm{shift} = h)$ XORed into the 16-row coset accumulator!*

**Proof.** Writing $k = 16t + j$ ($0 \le j < 16$, $0 \le t < 2^{g-4}$), $\tilde{D}(h \oplus \omega_u) / s_g(h) = \bigoplus_{j=0}^{15} \bar{X}_j(h \oplus \omega_u) \bigoplus_{t=0}^{2^{g-4}-1} \big[s_g(h)^{-1}\prod_{i=4}^{g-1} s_i(h)^{t_{i-4}}\big] d_{16t+j} = \bigoplus_{j=0}^{15} p_j \bar{X}_j(h \oplus \omega_u) = \mathrm{FFT}_{16}(p, h)[u]$. ■

- **Bandwidth, Multi-Coset Banks & Slab Widths (`src/internal/stream/stream_encoder.cpp`):** Under the upper-fold logical row-traffic model at $G = 256$, Theorem 5.2 reduces upper-fold transfers **`2.65×`** (`720 -> 272` rows/chunk; `64` chunks × `1,408 B/row` saves **`38.5 MiB`** per rebuild at $W = 16{,}384$). The live `StreamEncoder` implementation updates cache-resident 16-row accumulators across **`4,096 B` (`GF16`) or `2,048 B` (`GF32`)** L2/DTLB column slabs (plus a contiguous super-row fast path up to `24 KiB`), folds **`M = 1`** active coset per bank for $W \le 1024$ and up to **`M = 4`** cosets per shared $\tilde{D}$ scan for $W > 1024$ with a deadline-paced `next_bank` for $W > 256$, and then executes the final 16-point shifted `FFT_16`.
- **Why `Flat256Ring` Beats Bentley–Saxe (`bench/experiments/RESULTS.md` Exp 5):** In the Exp 5 dyadic-ramp benchmark implementation (`bench/experiments/exp5_mode2_flat_vs_dyadic_jitter.cpp`), a Bentley–Saxe dyadic ramp repeatedly re-transforms arriving packets across $16 \to 32 \to 64 \to 128 \to 256 \to 512 \to 1024$ (entering `PhiLCH16` above $G = 256$, where sibling merges in that benchmark recompute a fresh $\mathrm{IFFT}_{V_{g+1}}$ — since the shifted right half requires translation, full recomputation is that ramp implementation's choice rather than a mathematical lower bound). By contrast, `Flat256Ring` runs **one** size-256 $\mathrm{IFFT}_{V_8}$ per committed chunk — beating Bentley–Saxe across all 6 paired cells ($W \in \{1024, 4096, 16384\}$, `AVX2+GFNI` and `AVX2`) by **`+24%` to `+76%` throughput**, **`13.03×`–`58.0×` lower `add_source` p99**, **`1.7×`–`2.5×` lower `add_source` p99.9**, and **`1.03×`–`5.85×` lower full-tick p99** (`1.03×` at `W = 1024` up to `5.85×` at `W = 16384`; for full-tick p99.9 on **`AVX2+GFNI`**, `W = 4096` is `169.5 vs 173.0 us = 1.02×` because coset rebuild dominates the top `0.1%` tail while `W = 1024` and `W = 16384` improve **`1.47×`** and **`1.74×`**; plain **`AVX2`** improved `1.61×` at `W = 1024` and `1.60×` at `W = 16384`).

> **Worked Hex Example (Theorems 5.1 & 5.2, $G = 32 \to B_p = 16$ at $\gamma = v_{15} = \mathtt{0x8400}$):**  
> Take chunk $[0, 32)$ with byte-valued $D_t = (37t + 11) \bmod 256 \in \mathbb{F}_{2^8}$ and parity anchor $\gamma = \omega_{32}(\mathtt{0x8000}) = \mathtt{0x8400} \in \mathbb{F}_{2^{16}}$.
> 1. Unshifted $\tilde{D} = \mathrm{IFFT}_{V_5}(D)$ uses pure-$\mathbb{F}_{2^8}$ twiddles (so for byte-valued $D_t$, all 32 coefficients stay $< 256$).
> 2. Fold weights in $\mathbb{F}_{2^{16}}$: $s_4(\mathtt{0x8400}) = \mathtt{0x0CC2}$, $s_5(\mathtt{0x8400}) = \mathtt{0x5C19}$, so $\lambda_0 = \mathtt{0x5C19}^{-1} = \mathtt{0xDE3A}$ and $\lambda_1 = \lambda_0 \cdot s_4(h) = \mathtt{0x12A0}$.
> 3. Folding $p_j = \lambda_0 \tilde{D}_j \oplus \lambda_1 \tilde{D}_{16+j}$ ($j = 0 \dots 15$) and running $\mathrm{FFT}_{16}(p, \mathrm{shift} = \mathtt{0x8400})$ in $\mathbb{F}_{2^{16}}$ yields $P[0] = \mathtt{0x20B4}$, $P[1] = \mathtt{0xD9BC}$, matching direct $\bigoplus_{t=0}^{31} D_t / ((\mathtt{0x8400}\oplus\omega_q)\oplus\omega_t)$ bit-for-bit across all 16 slots!

### 5.4 Keyed-Bijection Parity Cosets (Period-Unique Anchors) & the $8 \times 8$ $V_2 = \mathbb{F}_4$ Syzygy (`exp1`, 13.8M Trials)

Placing source coordinate indices in $[0, 2^{15})$ (`bit 15 = 0` on the index, mapping to $V_{15}$) and encoder-generated parity micro-cosets in the disjoint high half guarantees $x_r \neq y(\mathrm{seq})$ and $s_g(h) \neq 0$ unconditionally, with generated anchors unique **within one permutation period of `2,048` `GF16` anchors or `524,288` `GF32` anchors**. **`StreamParityField::GF16` is the configured default across ALL valid windows $16 \le W \le 16{,}384$; `StreamParityField::GF32` is strictly explicit opt-in (`kDefaultStreamParityField` in `include/cheetah_rateless/stream.hpp` — there is NO automatic switch at $W = 4096$):**
- **Default `GF16` mode (2 half-planes, period `32,768` individual parity coordinates = `2,048` anchors × `16` slots):** $2{,}048$ disjoint $V_4$-cosets in $v_{15} \oplus V_{15}$ stepped by a **keyed odd-stride bijection**:
  ```math
  \gamma_m \;=\; v_{15} \;\oplus\; \omega_{\big((k_{\mathrm{odd}}\cdot m + k_{\mathrm{off}}) \,\&\, 2047\big) \ll 4}, \qquad k_{\mathrm{odd}} \equiv 1 \pmod{2}.
  ```
- **Opt-in `GF32` mode (4 quarter-planes, period `8,388,608` individual parity coordinates = `524,288` anchors × `16` slots):** $524{,}288$ disjoint $V_4$-cosets in $v_{23} \oplus V_{23}$ (while unshifted source chunk `IFFT`s still use pure-$\mathbb{F}_{2^8}$ twiddles). Note that at $S = 1408\,\mathrm{B}$, wire payloads are `1,408 B` in both fields; `GF32` uses 4 quarter-planes vs. 2 half-planes with field-dependent row padding (`1,536 B` vs. `1,408 B` aligned rows at $S = 1408$) and scratch.

**Why Serval Uses a Keyed Anchor Permutation (`bench/experiments/RESULTS.md` Exp 1, `13.8M` Total Trials = `10.8M` Staggered + `1.8M` Continuous-Window + `1.2M` Random-Hash Diagnostics):** At $B_p = 16$, naive random hashing into $2{,}048$ coset anchors hits a birthday collision around $\sqrt{2048} \approx 45$ batches (reusing a coordinate duplicates a row whenever its support and coefficients match), driving **`0.389%` (`B_p=16`) to `3.27%` (`B_p=1`)** rank stalls in the $E = 128$ random-hash cells (`1.2M`-trial cohort). Any odd-stride bijection (keyed or not — e.g., $k_{\mathrm{odd}} = 1, k_{\mathrm{off}} = 0$) eliminates parity-anchor collisions **within one permutation period of `2,048` `GF16` anchors or `524,288` `GF32` anchors**; keying is a design choice, and Experiment 1 compares the chosen keyed permutation against random hashing:
- **Continuous-window cohort (`1.8M` trials = `900,000` staircases at $B_p = 1$ and `900,000` staircases at $B_p = 16$, evaluating both `GF16` and `GF32` on each staircase):** At $B_p = 16$, `GF16` exact `+0` had rate **`1.78 × 10^-5`** (`16 / 900,000`), `GF16` targeted `+1cov` had **`0 / 900,000`**, and `GF32` exact `+0` had **`0 / 900,000`**.
- **Staggered multi-burst cohort (`10.8M` trials = `2.7M` per $(B_p, \text{field})$ across $W \in \{256, 1024, 4096\}$, loss $\in \{5\%, 15\%, 30\%\}$, $E \in \{16, 64, 128\}$):** `GF16` at $B_p = 16$ observed **`57 / 2.7M` ($2.11 \times 10^{-5}$) at `+0`**, **`41 / 2.7M` at `+1csl`** (ordinary tail causal repair), and **`0 / 2.7M` at `+1cov`** (an additional *covering* repair), while `GF32` at $B_p = 16$ observed **`0 / 2.7M`** even at exact `+0`:

| Micro-Coset $B_p$ | `GF16` Keyed `+0` | `GF16` Keyed `+1cov` (obs.) | `GF32` Keyed `+0` | `GF32` Keyed `+1cov` (obs.) | `GF16` Naive Random-Hash `+0` ($E=128$ cell) |
|---:|---:|---:|---:|---:|---:|
| `1` | $1.89 \times 10^{-5}$ (51) | **0** | **0** | **0** | $3.27 \times 10^{-2}$ (`3.27%`) |
| `4` | $2.70 \times 10^{-5}$ (73) | **0** | $3.70 \times 10^{-7}$ (1)\* | **0** | $1.20 \times 10^{-2}$ (`1.20%`) |
| `8` | $2.37 \times 10^{-5}$ (64) | **0** | $3.70 \times 10^{-7}$ (1)\* | **0** | $7.07 \times 10^{-3}$ (`0.71%`) |
| **`16` (default)** | **$2.11 \times 10^{-5}$ (57)** | **0** | **0** | **0** | $3.89 \times 10^{-3}$ (`0.39%`) |

> **\*Algebraic Discovery — Explicit $8 \times 8$ $V_2 = \mathbb{F}_4$ Field-Independent Syzygy Witness:** Auditing the 2 rare $+0$ stalls observed in `GF32` at $B_p \in \{4, 8\}$ revealed an exact **$8 \times 8$ masked-staircase $V_2$-coset syzygy** whose determinant vanishes identically over **every** extension field $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}} \subset \dots$ (`rank = 7/8` regardless of field size), cleared immediately by `+1cov` (`0 / 2.7M`). As a reproducible textbook witness exhibiting this exact geometry *(constructed independently over $\mathbb{F}_{2^8}$ and invariant under embedding into $\mathbb{F}_{2^{16}}$ or $\mathbb{F}_{2^{32}}$)*, take 8 erased source indices `(2, 6, 9, 10, 11, 13, 14, 15)` covered by two $V_2$-cosets of repairs: `128..131` covering all 8 sources and `144..147` covering the last 6 sources `(9, 10, 11, 13, 14, 15)`. The resulting $8 \times 8$ masked Cauchy matrix has **exact rank 7** and nontrivial right-null vector **`[0x81, 0x13, 0x7F, 0x43, 0x3C, 0x5C, 0x5D, 0x01]`** (verified $A \mathbf{v} = \mathbf{0}$ across all 8 rows).

### 5.5 Three-Stage Causal Decoder (`StreamDecoder`)

```mermaid
flowchart TD
    Rx["Incoming Source / Repair Batch"] --> S12["Stages 1 & 2: Intact & Damaged Chunk Cancellation (Thm 5.1 + 5.2 / subset reuse / Direct fallback)"]
    S12 --> S3a["Stage 3a: Degree-1 Peeling Cascade (O(S) solve + O(dS) propagation)"]
    S3a -->|"all resolved, or fewer than 2 active eqs"| Out["Return; emit committed recoveries, if any (Callback + Pull FIFO)"]
    S3a --> Dup["Same-Coord Duplicate Pruning & Endpoint-Difference Peeling (O(m log m) descriptors + up to O(mS) payload per pass)"]
    Dup -->|"endpoint shrinkage"| S3a
    Dup -->|"no endpoint shrinkage, fewer than 2 descriptors"| Out
    Dup -->|"no endpoint shrinkage, at least 2 descriptors"| Comp{"Next unexamined component?"}
    Comp -->|"Yes"| S3b{"Width-k support with at least k distinct coordinates?"}
    S3b -->|"Yes"| B3b["Stage 3b: Dense Cauchy Burst Solver (guarded V_4-coset compression Thm 5.3)"]
    B3b -->|"progress"| S3a
    S3b -->|"No"| EarlyWait{"Common-support, distinct-coord, m < E? (O(1) decision after scan)"}
    EarlyWait -->|"Yes"| Comp
    EarlyWait -->|"No"| S3c["Stage 3c: Bounded Pivoted RREF (<=min(W,1024)) / Eligible Interior Hall / Multi-Block Schur"]
    S3c -->|"progress"| S3a
    S3c -->|"no progress"| Comp
    Comp -->|"No (all components exhausted without progress)"| CSR["Final Same-Coord CSR Cycle Check & 1-Gap Singleton Extraction"]
    CSR -->|"progress"| S3a
    CSR -->|"no progress"| Wait["No Progress; Await New Information (early validated recoveries emitted under ComponentTx / EvictionTx)"]
```

- **Stage 1 & Stage 2 (Aligned Chunk Survivor Cancellation, `src/internal/stream/stream_decoder.cpp`):** Intact aligned chunks qualify for transform cancellation via Theorem 5.1 + 5.2 (`IFFT_{V_g}` + single-read weighted fold + 16-pt FFT); damaged chunks qualify when **`3 * known > G`** and a valid coset exists (explicitly zeroing absent rows and invoking fused `ifft_gf8` on the fresh transform path + Theorem 5.2). Valid intact `g_max` chunks use the Stage 1 aggregate, which the decoder reuses, updates, or rebuilds. For chunks handled by the per-chunk cache, the decoder reuses a matching subset when population is disabled or its delta is below `16`, and cancels the delta directly. On a miss, it populates only when `worth_populate` permits (its degree hint counts unknowns across the whole repair window). For a single repair whose entire window is one valid aligned $G = 16$ chunk with 15 known rows, both hints are one, so a cold miss cancels those rows directly. The direct SIMD Cauchy path also handles ineligible chunks and remaining unaligned fragments.
- **Stage 3a (Degree-1 Peeling) & Pre-Dense Same-Coordinate Reduction:** Any equation with 1 remaining unknown solves immediately in $O(S)$ via scalar multiplication by $(x_r \oplus y_e)$; propagating that solution into $d$ incident payload equations costs $O(dS)$ plus discovery. Once degree-1 peeling quiesces, `run_stage3` returns early if fewer than two active equations remain; otherwise it executes a same-coordinate duplicate-pruning and endpoint-difference peeling pass ($O(m \log m)$ descriptor work plus up to $O(mS)$ payload work per pass, restarting after shrinkage) (verifying identical-row consistency, retiring duplicates while preserving committed rows, and peeling 1-gap endpoint differences back into Stage 3a whenever shrinkage occurs).
- **Stage 3b — Theorem 5.3 (Two-Sided $V_4$-Coset Compressed Cauchy Burst Solver):** Whenever a closed sub-block of $E$ unresolved unknowns $\{y_b\}$ is covered by at least $E$ equations with **distinct** repair coordinates over identical unknown support (zero structural holes), Stage 3b selects **exactly $E$ distinct repair rows** $\{x_0, \dots, x_{E-1}\}$ (`src/internal/stream/stream_decoder.cpp`). Setting $A(z) = \prod_{a=0}^{E-1} (z \oplus x_a)$ and $B(z) = \prod_{b=0}^{E-1} (z \oplus y_b)$ yields the exact closed-form inverse Cauchy formula:
  ```math
  D_b \;=\; r_{y_b} \bigoplus_{a=0}^{E-1} \frac{d_{x_a}\, R_a}{y_b \oplus x_a}, \qquad
  r_y = \frac{A(y)}{B'(y)}, \qquad d_x = \frac{B(x)}{A'(x)}.
  ```
  Directly multiplying this $E \times E$ matrix costs $E^2$ payload MACs and $E^2$ reciprocal denominator entries (`1,048,576` at $E = 1024$). When **`E >= 32`** (live Wave-2 gate in `src/internal/stream/stream_decoder.cpp`, lowered from initial `48`, paired with disjoint source/repair coset keys and a tile-aware cost test), grouping the $E$ selected repairs into $K_x$ occupied $V_4$-cosets $\mathcal{C}_m = \gamma_m \oplus V_4$ and the $E$ erased sources into $K_y$ occupied $V_4$-cosets $\tilde{\mathcal{C}}_c = \delta_c \oplus V_4$ — forming each coset key by clearing the low 4 bits of the **coordinate index before** applying $\omega$ (`gamma_m = omega(coord & ~15u)`) — collapses the dense apply via globally shifted 16-point transforms *(contrasting with the encoder's origin-translated unshifted `shift = 0` chunk `IFFT`)*:

> **Theorem 5.3 (Two-Sided $V_4$-Coset Compressed Cauchy Apply, Full-Coset Scale Absorption & Universal Flag Isomorphism).**  
> *Let $a_m := s_4(\gamma_m)$ and $b_c := s_4(\delta_c)$ (where $s_4(z) = z^{16} \oplus z$ has $\ker s_4 = V_4$ and $s'_4 \equiv 1$). For each occupied repair coset $\mathcal{C}_m = \gamma_m \oplus V_4$, set $W_m[q] := d_{\gamma_m \oplus \omega_q} R_{\gamma_m \oplus \omega_q}$ on present slots ($0$ on absent slots) and compute the global novel-basis coefficient vector $C_m[0 \dots 15] := \mathrm{LCH\text{-}IFFT}_{16}(W_m, \mathrm{shift} = \gamma_m)$ (globally shifted).*
> 1. **Two-Sided Coset Compression (Mandatory $a_m \neq b_c$ Disjoint-Coset Guard):** *Whenever $a_m \neq b_c$ for all $(m, c)$:*
>    ```math
>    \bigoplus_{a=0}^{E-1} \frac{d_{x_a} R_a}{(\delta_c \oplus \omega_u) \oplus x_a}
>    \;=\;
>    \mathrm{LCH\text{-}FFT}_{16,\;\mathrm{shift}=\delta_c}\!\left[\left(\bigoplus_{m=0}^{K_x - 1} \frac{C_{m, j}}{b_c \oplus a_m}\right)_{j=0}^{15}\right]_u.
>    ```
>    *The middle step is ONE $K_y \times K_x$ Cauchy `matmul` across all 16 channels simultaneously costing **`16 K_x K_y` payload MACs** and **`K_x K_y` reciprocal denominator entries** — achieving the full **$16\times$ MAC reduction** and **$256\times$ reciprocal-entry reduction** (note: `GF16` uses log/exp lookups while `GF32` batches inversions) when **both sides have full $V_4$-coset occupancy** ($K_x = E/16$, $K_y = E/16$). (Mandatory guard: although encoder-generated anchors always have $a_m \neq b_c$, a legal custom `RepairHeader` can share a $V_4$-coset key with an erased source while all point denominators remain valid — e.g., $(\omega_3 \oplus \omega_4)^{-1} = \mathtt{0x0D}$ is nonsingular despite $s_4(\omega_3) = s_4(\omega_4) = 0$. If any $a_m = b_c$, Stage 3b falls back cleanly to the direct $E \times E$ solver.)*
> 2. **Full-Coset Scale Collapse & Dual Absorption:** *When **both** sides consist of full $V_4$-cosets, $A(z) = F_A(s_4(z))$ and $B(z) = F_B(s_4(z))$ collapse degree-$E$ trees to degree-$(E/16)$ trees in $t = s_4(z)$, and both scales $r_c = F_A(b_c)/F'_B(b_c)$ and $d_m = F_B(a_m)/F'_A(a_m)$ absorb directly into $H_{c, m} = r_c d_m / (b_c \oplus a_m)$, eliminating all $2E$ payload pre/post-scale passes.*
> 3. **Universal Flag Isomorphism (Exact Set Equality $s_4(V_{4+r}) = V_r$):** *For every $0 \le r \le 28$, $s_r \circ s_4 = s_{r+4}$ gives $s_4(V_{4+r}) \subseteq V_r$, and $\ker s_4 = V_4$ gives $\dim s_4(V_{4+r}) = r$, proving **exact set equality $s_4(V_{4+r}) = V_r$** and the induced bijection $V_{4+r} / V_4 \xrightarrow{\sim} V_r$ (e.g., $s_4(V_{15}) = V_{11}$ of size `2,048` in both `GF16` and `GF32`). Individual basis images can differ across seams (e.g., $s_4(v_8) = \mathtt{0x4F} \neq v_4 = \mathtt{0xAE}$), while the subspace image is exact.*

**Proof.** On repair coset $\mathcal{C}_m = \gamma_m \oplus V_4$, the monic vanishing polynomial is $L_m(z) = s_4(z) \oplus a_m$ ($L'_m \equiv 1$). Lagrange interpolation yields $Q_m(z) = L_m(z) \bigoplus_q \frac{W_m[q]}{z \oplus \gamma_m \oplus \omega_q}$ with $Q_m(\gamma_m \oplus \omega_q) = W_m[q]$, so globally shifted $C_m = \mathrm{LCH\text{-}IFFT}_{16}(W_m, \gamma_m)$ recovers $Q_m$ in the global novel basis. Evaluating at $z = \delta_c \oplus \omega_u \in \tilde{\mathcal{C}}_c$ gives $L_m(z) = b_c \oplus a_m \neq 0$, hence $\bigoplus_q \frac{W_m[q]}{z \oplus \gamma_m \oplus \omega_q} = \frac{Q_m(z)}{b_c \oplus a_m}$. Summing over $m$ and pulling the linear globally shifted $\mathrm{LCH\text{-}FFT}_{16}(\cdot, \delta_c)$ outside the sum proves (1). For (2), $A'(z) = F'_A(s_4(z)) \cdot s'_4(z) = F'_A(s_4(z))$ is constant on each full $V_4$-coset. ■

- **Stage 3c — Common-Support $m < E$ Wait, 0-Masked Pivoted RREF, Interior Hall Scans, Multi-Block Cauchy Schur-Complement, CSR Cycle Verification & Scoped Transactional Rollback (`src/internal/stream/stream_decoder.cpp`):**
  - **Exact Structural-Zero Preservation, Common-Support Wait & Bounded Pivoted RREF:** After scanning a component's support and coordinate distinctness, if it has identical full support and all distinct coordinates with $m < E$, the $O(1)$ decision skips RREF and continues to the **next component** (another component can still recover packets in the same call). Otherwise, when staggered causal windows introduce structural zeros outside $[L_r, U_r)$, a masked Cauchy matrix can be rank-deficient even when all coordinates are distinct and Hall's marriage condition holds. Stage 3c preserves structural zeros explicitly via bounded pivoted Gauss–Jordan RREF (ordinary RREF limit **`min(W, 1024)`**), performs eligible interior Hall scans to identify and emit determined **interior** and prefix unknowns mid-burst, and moves on to the next component when it makes no progress (a bounded pass need not establish the full component rank). After the component scan exhausts all components without progress, the decoder runs the final same-coordinate CSR check. A verified singleton restarts peeling. If the check yields no recovery, it returns and awaits new information. *(Persistent incremental pivot caching across arrivals remains future work.)*
  - **Dynamic Multi-Block Cauchy Schur-Complement (`E > min(W, 1024)`):** When a wide staggered staircase component exceeds the ordinary RREF limit and contains eligible maximal unmasked dense Cauchy blocks $C_{BB}$ leaving a bounded remaining system, Stage 3c eliminates those dense blocks via closed-form Cauchy Schur complements $S = D - C_{AB} C_{BB}^{-1} C_{BA}$ without allocating an $O(E^2)$ dense matrix, cascading recoveries back into Stages 3a/3b.
  - **CSR Same-Coordinate Spanning-Forest Cycle Verification & 1-Gap Extraction:** Before exiting Stage 3 when no further progress occurs, `StreamDecoder` groups equations sharing identical field coordinate $x_r$ (whose interval differences $I_1 \triangle I_2$ carry exact factor $1/(x_r \oplus y)$), builds a zero-per-vertex-payload CSR spanning forest over compressed unknown interval boundaries `[col_lo, col_hi)`, checks every fundamental cycle against a single 1-row buffer (rejecting forged contradictory cycles with `InvalidArgument`), and extracts any exact 1-gap tree-path singleton verified before commit.
  - **Scoped Transactional Commit/Rollback (`ComponentTx` & `EvictionTx`) & Candidate Integrity Checks (`verify_candidates_before_commit`):** `ComponentTx` records a reversible operation log over active equations and slot masks, while `EvictionTx` **backs up (copies)** overwritten known slots and reused equation payloads when an evicting call advances the horizon. Before committing candidate recoveries or firing callbacks, `StreamDecoder` verifies (a) zero padding at byte offsets $[S, n_p\lceil S/n_p \rceil)$ where $n_p = 2$ (`GF16`) or $n_p = 4$ (`GF32`) planes, and (b) residual consistency on every **unmarked active equation that becomes degree 0** under the candidate recoveries (equations that retain remaining unknowns cannot validate a candidate this way). On a non-evicting call, independently validated components may commit and emit callbacks before an error is returned for a separate invalid component. Even when a repair arrives over an already-known window (`unk_count == 0`, degree 0), `StreamDecoder` performs a consistency check (`residual == 0` by default) and rejects conflicting duplicate `add_source_packet` payloads against retained bytes with `Status::InvalidArgument`.

> **Worked Golden Counterexample & Successful Causal Decode Trace (`tests/test_algebraic_theorems.cpp`, Configured $W = 16$):**  
> Configure $W = 16$ with source indices $(0, 1, 2) \mapsto y = (\mathtt{0x00},\; \mathtt{0x01},\; \mathtt{0xBC})$ carrying a single field lane $D = (\mathtt{0x01},\; \mathtt{0x02},\; \mathtt{0x03})$, and feed four custom repairs at coordinates `(128, 132, 160, 185)` $\mapsto x = (\mathtt{0x84},\; \mathtt{0xD8},\; \mathtt{0xDE},\; \mathtt{0x7D})$ with causal supports `[0, 2)`, `[0, 3)`, `[1, 3)`, and `[1, 3)` — producing exact right-hand sides `RHS = (0x70, 0x42, 0x3C, 0x21)`. Over $\mathbb{F}_{2^8}$ (and identically embedded in $\mathbb{F}_{2^{16}}$ and $\mathbb{F}_{2^{32}}$), the first three equations form:
> ```math
> M_{\mathrm{sing}} \;=\; \begin{pmatrix}
>   \mathtt{0x96} & \mathtt{0x73} & \mathtt{0x00} \\
>   \mathtt{0x94} & \mathtt{0x8B} & \mathtt{0x49} \\
>   \mathtt{0x00} & \mathtt{0x6B} & \mathtt{0xAF}
> \end{pmatrix}, \qquad
> \det(M_{\mathrm{sing}}) = \mathtt{0x00}, \quad
> \det\!\begin{pmatrix}\mathtt{0x96} & \mathtt{0x73} \\ \mathtt{0x94} & \mathtt{0x8B}\end{pmatrix} = \mathtt{0x11} \neq 0 \implies \mathrm{rank}(M_{\mathrm{sing}}) = 2.
> ```
> Despite distinct coordinates and a perfect Hall matching, the first three repairs leave all three unknowns underdetermined (rank exactly 2). When the fourth repair arrives (`coord = 185`, $\omega_{185} = \mathtt{0x7D}$, support `[1, 3)`, `RHS = 0x21`), replacing row 3 with $(\mathtt{0x00},\; \mathtt{0xA1},\; \mathtt{0x28})$ yields $\det(M_{\mathrm{full}}) = \mathtt{0xE3} \neq 0$ (exact rank 3), immediately recovering $D = (\mathtt{0x01},\; \mathtt{0x02},\; \mathtt{0x03})$ bit-for-bit!

### 5.6 Mode 2 Memory Breakdown & Deterministic Causal Replay

- **Persistent Workspace & Peak Scratch Components (`StreamEncoder::required_workspace_bytes` & `StreamDecoder::required_workspace_bytes` in `src/internal/stream/`):**
  1. **Source History Ring (`ring_cap` slots × $n_p$ planes × `plane_stride`):** Decoder sizes `ring_cap = next_pow2(clamp(decoder_history_windows * W, 256, 65536))` (e.g., at $W = 16$ with default `decoder_history_windows = 2`, `ring_cap = 256` slots) across $n_p = 2$ (`GF16`) or $n_p = 4$ (`GF32`) planes.
  2. **Retained Active Repair Equations (`max_eqs` slots × $n_p$ planes × `plane_stride`):** Stores live unresolved causal residuals and equation descriptors (`default = max(2*W, 256)`, up to `65,536`).
  3. **Chunk / Coset Transform Caches:** Encoder stores single-ring source/$\tilde{D}$ chunk planes plus the active coset bank (`M = 1` coset for $W \le 1024$, up to `M = 4` cosets for $W > 1024$, plus a deadline-paced `next_bank` for $W > 256$); decoder caches aligned chunk transforms for Stage 1/2 batch cancellation.
  4. **Peak Solver & Transaction Scratch (`required_scratch_bytes`):** Bounded bump arena sized by `compute_scratch_breakdown` (`src/internal/stream/stream_decoder.cpp`) as **`align64(outer + max(stage12, stage3) + 4096)`** — where `outer` covers the admission buffers, `ComponentTx` op log, and `EvictionTx` slot/equation backup planes; `stage12` covers duplicate/deg-0 scratch and Stage 1/2 chunk FFT or direct Cauchy cancellation; and `stage3` covers the Stage 3 header arrays plus `max(s3_dense, s3_rref, s3_schur, s3_cycle)` (dense Cauchy, bounded RREF, multi-block Schur, and CSR spanning-forest cycle scratch) and 1-row candidate verification — with zero hot-path `malloc`/`free`.
- **Deterministic Causal Replay:** Fixing `(StreamConfig, source payloads, repair headers/coordinates, and exact arrival + advance_window/ACK order)` yields 100% deterministic, cross-ISA bit-identical repair packets and recovered output sequences across arbitrary encoder/decoder thread counts (`T_enc != T_dec`) — verified by differential multi-ISA and Mode 2 trace tests in `tests/test_fuzz_differential.cpp`.

---

## 6. Empirical Microarchitecture Calibration (`exp1`–`exp6`) & Algorithmic Optimization Ledger

The named runtime dispatch thresholds in `src/internal/core/thresholds.hpp` were empirically calibrated on an idle 64-core **AMD Ryzen Threadripper 9980X** (Zen 5, 8 CCDs × 8 physical cores, 32 MiB shared L3/CCD = 256 MiB total, 1 MiB 16-way L2/core, 48 KiB 12-way L1d/core) via the isolated experiment suite in [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md) (the timed suites run representative correctness checks before their sweeps; the recorded verification scope is given by each experiment).

### 6.1 Summary of the 6 Empirical Architecture Verdicts & Zen 5 Stride-Aliasing Discovery

| Exp | Decision Question | Empirical Verdict & Compiled Rule (`src/internal/core/thresholds.hpp`) |
| :---: | :--- | :--- |
| **Exp 1** | Mode 2 parity anchors: `GF(2^16)` vs `GF(2^32)` at $B_p = 16$? (`13.8M` = `10.8M` staggered + `1.8M` continuous + `1.2M` hash) | **Keep 2-plane `GF(2^16)` (`v_15 ^ V_15`) default across ALL $16 \le W \le 16{,}384$; production uses a keyed bijection with period-unique anchors:** staggered `+0` `57/2.7M` (`2.11e-5`), `+1csl` `41/2.7M`, `+1cov` **`0/2.7M`**; continuous-window (`900k` staircases at $B_p=1$ + `900k` at $B_p=16$, both fields evaluated on each staircase) at $B_p = 16$: `GF16` `+0` `16/900k` (`1.78e-5`), `+1cov` **`0/900k`**, `GF32` `+0` **`0/900k`**; naive random hash fails `0.389%–3.27%` at $E=128$. `GF(2^32)` explicit opt-in (`0/2.7M` staggered `+0` at $B_p=16$). |
| **Exp 2** | Mode 1 non-pow2 $K$: Dyadic Newton vs Pruned-$T$ `IFFT_0`? | **Calibration-only rule (`use_dyadic_newton_block0`, non-pow2 guard, no production `FountainEncoder` call site in this checkout):** Over both backends and payload lengths, Dyadic wins for $\operatorname{popcount}(K) \le 2$ (**`1.05×–1.57×`** $\mathrm{IFFT}_0$, **`1.89×–3.68×`** eligible `Emit256`; `1.89×–2.25×` on `AVX2+GFNI, S=1408`) or $\operatorname{popcount}(K) = 3 \land K/T \le 0.62$ at $S \ge 16\,\mathrm{KiB}$; Pruned-$T$ wins **`1.22×–5.76×`** for $\operatorname{popcount}(K) \ge 4$. |
| **Exp 3** | Conjugate-Orbit `FAFFT` (`0.50` muls/B) vs `PhiLCH16/32`? | **Disable `FAFFT` in ALL tiers & ISAs.** `PhiLCH16/32` beats `FAFFT` by **`1.54×–2.56×`** (Tier 2) and **`3.33×–4.75×`** (Tier 3) across GFNI and `vpshufb` because per-coset orbit folding (`n2m + c^k + m2n + split`) consumes **43.8%–80.3%** of wall time across the recorded cells. |
| **Exp 4** | Mode 1 decode crossovers (`Regime A` / `FwdResid` / `Regime B`)? | **Positive-loss crossover measurements:** `RegimeA_Direct` for $1 \le e_0 \le \tau_{\mathrm{direct}}$ (`8/16/32` at $K=1\text{K}/4\text{K}/16\text{K}$, `1408B` GFNI; `8/32/32` at `64KiB` GFNI); **`RegimeA_Residual` (Eq. 1)** wins **`1.32×–2.14×`** on the displayed $K=4096, S=1408$, `AVX2+GFNI` slice (`1.05×–4.47×` across all recorded residual-band cells) up to `mode1_tau_residual` ($4\lfloor\sqrt{K}\rfloor$ or $3\lfloor\sqrt{K}\rfloor$ on non-GFNI **SIMD** for $K \le 1\text{K}$ [`Scalar` uses `4`], clamped $[32, 1024]$, capped at $K$, and $\le 2$ active repair blocks); Production dispatch follows §4.4, including `ZeroLoss`, complete-block precedence, and the classified dense and sparse cases. |
| **Exp 5** | Mode 2 schedule: Flat `G=256` ring vs Bentley–Saxe `[16..1024]`? | **`src/internal/core/thresholds.hpp` Exp 5 rule ($W \ge 512$); `StreamConfig::chunk_schedule` defaults to `Flat256` across ALL $16 \le W \le 16{,}384$** with disjoint effective chunk-size caps: **$W \le 128$: `16`; $128 < W < 512$: $\min(g_{\mathrm{cfg}}, 2^{\lfloor \log_2 \lfloor W/2 \rfloor \rfloor})$; $W \ge 512$: $g_{\mathrm{cfg}}$**. Beats Bentley–Saxe across all 6 paired cells on throughput (**`+24%`–`+76%`**) and tail latency (**`13.03×–58.0×`** lower `add` p99, **`1.7×–2.5×`** lower `add` p99.9, **`1.03×–5.85×`** lower `tick` p99; `AVX2+GFNI` `tick` p99.9 improves `1.47×` at $W=1024$, `1.02×` [`169.5 vs 173.0 us`] at $W=4096$, and `1.74×` at $W=16384$, while plain `AVX2` improves `1.61×` at $W=1024$ and `1.60×` at $W=16384$). |
| **Exp 6** | Threadripper 9980X 8-CCD / 64-core partitioning cliff (`PhiLCH16` `IFFT_0+FFT_1`)? | **2-axis CCD law (`choose_parallel_plan`, `ccd_thread_cap`, exact thresholds `256 KiB / 16 MiB / 20 MiB / 48 MiB`):** `1T` `< 256 KiB`, `<= 8T` (1 CCD) `< 16 MiB`, `<= 16T` (2 CCDs) `< 20 MiB`, `<= 32T` (4 CCDs) `< 48 MiB`, `<= 64T` (8 CCDs) `>= 48 MiB`; zero-barrier **256B/512B Column-Slab** (when enough 256 B slabs exist for target workers: at $K = 4096, S = 65{,}536$, faster measured slab gives **`3.32×` at `32T` [256 B slab, `26.12 GB/s`]** and **`4.07×` at `64T` [512 B slab]** over Coset-Block) vs **Quarter-Plane × Coset-Block** (at $K = 16{,}384, S = 1408$, Coset-Block beats 256 B slab by **`2.83×` at `8T`** and **`6.74×` at `32T`**, capped $\le 32\text{T}$). |
| **Bonus** | Zen 5 1 KB row-stride L1d/L2 set-conflict cliff (`exp2`/`exp3`) | **Mandatory `+64 B` stride padding whenever the 64B-rounded stride $r$ obeys `(r & 1023) == 0` (`alias_free_row_stride`).** Mitigates power-of-two L1d/L2 set-aliasing thrashing ($1, 2, 4, 16, 32\,\mathrm{KiB}$), delivering a **`2.5×–12×` speedup** at $S = 65{,}536\,\mathrm{B}$ (`0.11 -> 1.29 GB/s` 1T at $N = 65{,}536$). |

### 6.2 Algorithmic Subproblem Breakthroughs ([`docs/ALGORITHMIC_OPTIMIZATIONS.md`](docs/ALGORITHMIC_OPTIMIZATIONS.md))

| Optimization | Target Subproblem | Algorithmic Mechanism | Model / Projection vs. Measured Impact |
| :--- | :--- | :--- | :--- |
| **Tier-3 Shifted-`GF16` FWHT Locators (`1A` + `1B` + `1C` + `3-log`)** | Mode 1 $K = 50\text{K}..262\text{K}$ (`5%`–`50%`) | Theorems 4.3A/B + 2-block `27 -> 13` FWHT + `.bss`-cached `k0_hat`/`ks1_hat` (spin → yield → sleep wait for contenders; one acquire load on ready hit) + 3-log `gf32_mul_log` | **Isolated scalar locators (inferred baseline $\to$ separate Wave-1 shifted-FWHT report without checked-in CSV):** `~580 ms -> ~2.3 ms` (**`252.2×`** at `65K`) / `~3,190 ms -> ~34.9 ms` (**`91.4×`** at `262K`). **Measured end-to-end 1T decode (`S=1408B, 50%`, checked-in CSVs):** `606.3 -> 166.9 ms` (`3.63×` `AVX2+GFNI`) / `128.8 ms` (`4.71×` `AVX-512+GFNI` vs `AVX2+GFNI` baseline; locator share `95.7% -> 1.79%`) at `65K`; `4,229.6 -> 782.3 / 665.1 ms` (`5.41× / 6.36×`; locator share `75.4% -> 5.25%`) at `262K` (post-change shares are cross-run estimates: isolated locator time divided by measured end-to-end CSV time). |
| **Mask-Geometry Modeled Selector + `SparsePayloadTree` `max_leaf = 8` + Transposed Sparse Eval** | Mode 1 $99\%$ extreme scattered loss | Exact occupied-subtree counts (`O(e_0 + Bt)` scans + `O(B log B)` sort + finish/candidate pricing; `5.12×` expected / `5.40×` worst-case spread) + 8-root direct leaf + pure-sparse `r_tree` reuse + zero-copy merge (`< 3 next_pow2(k_s)` internal rows/plane) + cost-selected transposed `emit_repair_set` | **Modeled op/traffic reduction & roadmap projection (`docs/ALGORITHMIC_OPTIMIZATIONS.md`):** `2.2×–10×` fewer modeled ops, `-27.7 GB` modeled XOR traffic at $K = 65\text{K}$; projected `6×+` end-to-end speedup vs naive Regime B on `S = 64 KiB` `99%` sweeps (awaiting final idle sweep CSV). |
| **Two-Sided $V_4$-Coset Compressed Cauchy + Full-Coset Collapse** | Mode 2 Stage 3b bursts (`E >= 32` live gate) | Theorem 5.3 (`16 K_x K_y` MACs = up to `16×` cut, `K_x K_y` reciprocal entries = up to `256×` fewer entries, full-coset dual scale absorption) | **Modeled ops vs. roadmap wall-time projection (`docs/ALGORITHMIC_OPTIMIZATIONS.md`):** **`8.0× / 12.8× / 15.1×`** modeled ops at $E = 64 / 256 / 1024$; **`~3.5× / 9.6× / 14×`** projected wall-time speedup (projected `~24 ms -> ~1.65 ms` at $E = 1024$; `results/competitors/serval_mode2.csv` currently holds only its header awaiting the final idle sweep). |
| **Single-Read Weighted `Flat256` Fold + `4 KiB`/`2 KiB` L2 Slab & `M = 4` Bank** | Mode 2 streaming $W = 4\text{K}..16\text{K}$ | Theorem 5.2 (upper-fold model `720 -> 272` rows/chunk; `4096 B` GF16 / `2048 B` GF32 slabs; `M = 4` multi-coset bank + paced `next_bank`) | **Modeled upper-fold traffic:** **`2.65×`** reduction (`-38.5 MiB`/rebuild at $W = 16{,}384$, `64` chunks × `1,408 B/row`). |
| **`K = 1024, S = 1408 B` & Memory-Footprint Wave** | Mode 1 1T & 64T `multi_stream` | Single-pass ascending `deriv_novel`, guarded dense-subtree handoff (`n - valid_in_node < 256` & child floor), `768 KiB` slab target subject to floor, copy-eliding target FFT handoff, cost-selected direct-to-wire `emit_repair_set`, direct-pointer `decode_block` (bypassing `1.5 MiB` of staging writes across `3.0 MiB` reserved staging banks at $K=1024, S=1408, d=384$), scaled `GF8`/`GF16` inverse Cauchy construction using logs modulo 255/65,535 and symmetric within-set difference sums (`GF16` in this benchmark), best-effort Linux `2 MiB` `MADV_HUGEPAGE` | **Historical Wave-1 pinned-core microbenchmark reports (no checked-in raw CSV rows):** `deriv_novel` `3.44×` (`130.4 -> 37.9 us`, AVX2+GFNI), `ifft_pruned` `2.45×` (`187.8 -> 76.8 us`, AVX2+GFNI), $\mathbb{Z}_{65535}$ log-Cauchy `24.4×` (`~66 -> 2.70 us`), and separate Wave-1 1T `K = 1024, S = 1408 B, 50%` `AVX-512+GFNI` decode `265.9 us` (`5.42 GB/s`; checked-in pre-Wave-1 `results/competitors/serval_mode1.csv` row is `535.080 us`; final idle sweep pending). |

---

## 7. Primary Literature & References

- <a id="ref-rs1960"></a>**Original Reed–Solomon Codes (1960):**  
  Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* Journal of the Society for Industrial and Applied Mathematics (J. SIAM), vol. 8, no. 2, pp. 300–304, 1960.  
  [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)

- <a id="ref-bs1980"></a>**Static-to-Dynamic Decomposable Structures (1980):**  
  Jon L. Bentley and James B. Saxe, *"Decomposable Searching Problems I: Static-to-Dynamic Transformation,"* Journal of Algorithms, vol. 1, no. 4, pp. 301–358, 1980.  
  [DOI: 10.1016/0196-6774(80)90015-2](https://doi.org/10.1016/0196-6774(80)90015-2)

- <a id="ref-cantor1989"></a>**Cantor Basis & Additive Polynomial Arithmetic (1989):**  
  David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* Journal of Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989.  
  [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)

- <a id="ref-bls2003"></a>**Transposition Principle & Subproduct-Tree Multipoint Evaluation (2003):**  
  Alin Bostan, Grégoire Lecerf, and Éric Schost, *"Tellegen's Principle into Practice,"* Proc. International Symposium on Symbolic and Algebraic Computation (**ISSAC 2003**), pp. 37–44, 2003.  
  [DOI: 10.1145/860854.860870](https://doi.org/10.1145/860854.860870)

- <a id="ref-gm2010"></a>**Additive Fast Fourier Transforms over Binary Fields (2010):**  
  Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Transactions on Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010.  
  [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)

- <a id="ref-rfc6330"></a>**RaptorQ Forward Error Correction Scheme (IETF RFC 6330, 2011):**  
  Michael Luby, Amin Shokrollahi, Mark Watson, Thomas Stockhammer, and Lorenz Minder, *"RaptorQ Forward Error Correction Scheme for Object Delivery,"* IETF RFC 6330, August 2011.  
  [RFC 6330](https://datatracker.ietf.org/doc/html/rfc6330)

- <a id="ref-lch2014"></a>**LCH Novel Polynomial Basis (FOCS 2014):**  
  Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* IEEE 55th Annual Symposium on Foundations of Computer Science (**FOCS 2014**), pp. 316–325, 2014.  
  [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)

- <a id="ref-lch2016"></a>**LCH-FFT & Reed–Solomon Erasure Codes (IEEE TIT 2016):**  
  Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Transactions on Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016.  
  [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)

- <a id="ref-rfc8681"></a>**Sliding Window Random Linear Code (RLC) FEC Schemes (IETF RFC 8681, 2020):**  
  Vincent Roca and Belkacem Teibi, *"Sliding Window Random Linear Code (RLC) Forward Erasure Correction (FEC) Schemes for FECFRAME,"* IETF RFC 8681, January 2020.  
  [RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681)

- <a id="ref-it2026"></a>**Fast High-Rate & Low-Rate LCH Erasure Decoding (Algorithms 4 & 5, IEEE TIT 2026):**  
  Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Transactions on Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026.  
  [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)

- <a id="ref-thc2026"></a>**Coset-Partitioned Vanishing Polynomials via FWHT (2026):**  
  Nianqi Tang, Yunghsiang S. Han, and Chao Chen, *"Computing Vanishing Polynomials with Fast Walsh-Hadamard Transforms,"* 2026.  
  [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)

- <a id="ref-cheetah"></a>**Cheetah-RS, Leopard-RS, Wirehair & Siamese (2017–2026):**  
  Christopher A. Taylor (`catid`), *Cheetah-RS* ([github.com/catid/cheetah](https://github.com/catid/cheetah): Subfield-Collapsed Artin–Schreier `PhiLCH16` / `PhiLCH32`), *Leopard-RS* ([github.com/catid/leopard](https://github.com/catid/leopard)), <a id="ref-wirehair"></a>*Wirehair* ([github.com/catid/wirehair](https://github.com/catid/wirehair)), and *Siamese* ([github.com/catid/siamese](https://github.com/catid/siamese)).
