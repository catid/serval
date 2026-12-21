# Causal Sliding-Window, Rolling-Moment, Variable-Length Multi-Tier Unequal Error Protection, and Shifted-Cauchy Tiny-Packet Streaming Erasure Codes

**Author:** Christopher A. Taylor — PurrFEC Technical Whitepaper Portfolio, Paper 2 of 4  
**Date:** 2026

**Open Defensive Disclosure Notice.** This paper is an open defensive technical disclosure intended to establish public prior art under 35 U.S.C. § 102, Article 54 of the European Patent Convention (EPC), and the applicable Patent Cooperation Treaty (PCT) prior-art and international-search rules, including Rule 33.1 [1, 2, 3]. It describes algorithms, mathematical constructions, wire formats, implementation techniques and alternatives for public study, implementation and examination. The permanent identifiers INV-S1 through INV-S5 provide an examination index. The legal effect of any disclosure depends on its actual public availability, relevant dates, subject matter and applicable law. This publication provides **no legal warranty of global patent freedom**, patent validity, non-infringement or freedom to operate.

## Abstract

A live packet stream must often transmit each source immediately, recover losses before playout, and protect reference information more strongly than disposable traffic. This paper discloses five streaming erasure-coding constructions. The first evaluates causal subspace-Cauchy equations by translated additive transforms and supports arbitrary repair subsets on a common frozen window. The second combines odd-order Fourier bins and shifted polynomial moments with a one-bit-tagged extension-field Cauchy overflow and a sticky pure-Cauchy multicast tail, freezing the rolling ordinal across overflow emissions to avoid bank rebuilds. The third maintains a rectangular reduced-row-echelon decoder with cached known-source contributions and algebraic expiration up to full-window erasures. The fourth combines variable-length planar coding, nested three-tier priority supports, normalized Cauchy and self-reciprocal Reed–Solomon generators, invertible byte-to-word tower promotion with transactional rollback, and priority-aware Schur elimination. The fifth uses shifted-Cauchy body equations, separate binary length markers, and endpoint-scoped continuous seven-bit label renewal to protect packets of up to 64 bytes in 67-byte repairs within compact sub-32 KiB individual encoder and decoder caller workspaces at $`W=64`$ with default tiny-mode capacities $`U=32,V=64,J=Q=16`$ ($`30.56`$ KiB combined). The five constructions are implemented across the open-source Serval C/C++ library (<https://github.com/catid/serval>) and its archived reference implementations, with the active unified runtime exposing a 22-function C99 interface and accompanied by an inventory of 31 Lean 4 theorems (`ServalV2Bounds`) distinguishing formal algebraic guarantees from implementation tests and empirical measurements alongside explicit rank conditions, counterexamples, wire encodings and hardware schedules separating active unified-runtime mechanisms from disclosed archived embodiments.

---

**Keywords.** Streaming forward error correction, causal coding, sliding-window erasure codes, unequal error protection, additive FFT, rolling moments, Cauchy matrices, Reed–Solomon codes, SIMD, Lean 4.

## 1. Introduction and Motivation

A sender releases source packet $`D_s`$ at sequence number $`s`$. A receiver may lose the packet, receive it out of order, or obtain it too late to meet an application deadline. Automatic repeat request (ARQ) depends on feedback and another transmission opportunity. Forward error correction (FEC) permits a receiver to use redundant packets already in flight. For live traffic, waiting to collect a complete source block can itself consume the available latency budget.

The design objective is therefore a systematic causal encoder. It immediately releases each source and maintains enough state to generate repairs from the available history. A source need not wait for a future packet. A lost source still requires sufficient independent information, decoder admission capacity and processing time before it can be delivered. Zero block-buffering delay describes the sender's systematic operation.

Three operating regimes motivate distinct constructions.

1. Continuous high-rate streams require bounded incremental work as the source window advances. A multicast tail may instead remain stationary while receivers independently sample a shared burst of repairs.
2. Video streams contain packets of different lengths and different dependency costs. A missing reference picture may affect subsequent pictures that otherwise arrived intact. Useful protection must account for both the rank assigned to reference data and the actual transmitted bytes.
3. Voice, interactive games and control links carry small datagrams. A repair format designed for a large maximum transmission unit can impose disproportionate overhead on these packets.

The historical and mathematical context includes low-delay burst correction, streaming codes for mixed erasure channels, sliding-window random linear coding and on-the-fly network coding [18, 19, 20, 21, 22]. The five constructions disclosed below address the generator, state representation, decoding and SIMD scheduling decisions that arise in low-latency packet recovery, and are implemented across the open-source Serval C/C++ streaming erasure-coding library (<https://github.com/catid/serval>) and its archived reference implementations, with the active unified runtime exposed behind a 22-function C99 interface.

### 1.1. Historical Context – Patent Encumbrances in Error-Correction Coding

Berrou, Glavieux and Thitimajshima presented turbo codes in 1993 [4]. The France Telecom and TDF patent family includes French application 91 05280 of April 23, 1991 and US5446747A, filed April 16, 1992 and granted August 29, 1995 [5]. Its history spans approximately two decades of patent and licensing activity, including a publicly documented fee-bearing licensing agreement in 2003 [6]. The Digital Fountain and Qualcomm history of Raptor and RaptorQ includes RFCs 5053 and 6330 and associated IETF intellectual-property disclosures [7, 8, 9]. Licensing conditions are relevant to default distribution in browsers, WebRTC stacks, Linux distributions and independent media applications where ARQ and fixed-rate Reed–Solomon (RS) codes are alternatives. Open-source RaptorQ implementations also exist [10]. The available records do not establish an industry-wide causal account of deployment choices.

Intel's SIMD table-lookup application US20040054879A1, filed July 1, 2003 and published March 18, 2004, describes `PSHUFB` and issued as US7739319B2 on June 15, 2010 [11]. In February 2013, Plank, Greenan and Miller published split-nibble SIMD `PSHUFB` Galois-field multiplication techniques at USENIX FAST alongside the open-source GF-Complete library [13] (subsequently adopted in Jerasure 2.0 in January 2014). StreamScale's application 13/341,833, filed December 30, 2011, issued as US8683296B2 on March 25, 2014 [12]. Subsequent patent assertions appear in the public GF-Complete/Jerasure notice and in *StreamScale, Inc. v. Cloudera, Inc.* [14, 15]. Modern 3GPP NR specifications include LDPC and polar coding, alongside an established standards-essential patent declaration framework [16, 17]. Wireless and storage coding implementers consequently have reason to document specific algorithms and machine realizations. For live streaming, WebRTC, selective forwarding units (SFUs), VoIP and control links, searchable disclosures should connect each mathematical construction to the actual packet representation and SIMD or hardware operations.

In response to this patent history, the author hereby releases all new methods, algorithms, wire formats, and mathematical constructions originated in this paper into the public domain as open defensive prior art. The author seeks no patent rights over any disclosed method, so that engineers, researchers, standards bodies, and independent projects may implement, adapt, and extend these techniques freely without royalties or patent-licensing barriers imposed by the author. The accompanying reference C/C++ source code is distributed under the permissive BSD-3-Clause license, the machine-checked Lean 4 formalizations under the Apache-2.0 license, and this manuscript text under Creative Commons Attribution 4.0 International (CC BY 4.0); as noted in the opening disclosure notice, defensive prior-art publication establishes public technical disclosure and does not constitute a legal opinion or warranty regarding third-party patents or freedom to operate.

## 2. Unified Single-Codec Architecture and Innovation Index

The technical reference is unified Serval mainline revision `2ab155c054eaaef731dd6adcfbc5b7103fdace39` [29] (single-SHA 9980X benchmark certification recorded at code revision `f57a6a784314`, whose `src/` and `include/` trees are byte-identical to `2ab155c0`), paired with standalone Palomar Registry Lean 4 proof snapshot `8225471385678874cebea06271baf2159ea874a7` on `palomar/serval-streaming-mds` (synchronized in mainline `proofs/serval_v2_bounds/`) [42] and archived pre-unification subspace-Cauchy, self-reciprocal RS, and experimental `T64` artifacts preserved on `archive/serval-v1` at `b1f857710eea0ffa8084c59398c610ad38960eeb` [45, 41]. Its authoritative public interface is `include/serval/serval.h` (paired with the header-only C++20 wrapper `include/serval/serval.hpp`), exposing a unified 22-function `serval_*` C99 surface (4 introspection, 3 workspace/sizing, 6 encoder, and 9 decoder functions) configured through a 72-byte `serval_options_t` structure, a 12-byte `serval_request_t` repair directive, and a 56-byte `serval_stats_t` diagnostic block inside a single 64-byte-aligned caller-owned workspace with zero separate scratch allocation and zero steady-state heap allocation.

**Table 1:** Permanent index of the five disclosed streaming constructions.

| Identifier | Streaming regime | Field | Principal result | Application |
| :--- | :--- | :--- | :--- | :--- |
| INV-S1 | Subspace-Cauchy chunked window (archived `b1f85771`) | $`\mathbb{F}_{2^{16}}`$ or $`\mathbb{F}_{2^{32}}`$ | Translated interpolation, weighted coset fold and compressed Cauchy inversion | Telemetry and frozen-window multicast |
| INV-S2 | General hybrid rolling + overflow | $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ | Odd-DFT + moments, 1-bit BE64 Cauchy overflow, mixed-rank bound and sticky tail MDS | Continuous media, wide windows and multicast |
| INV-S3 | General incremental solver | $`\mathbb{F}_{2^{32}}`$ | Incremental cached rectangular RREF and existential projection ($`U\le 16384`$) | Media receivers and SFUs |
| INV-S4 | Three-tier priority UEP | $`\mathbb{F}_{2^{8}}`$, $`\mathbb{F}_{2^{16}}`$, $`\mathbb{F}_{2^{32}}`$ | 20-B CRC-16 header, $`\Phi_{8\to 32}`$ promotion/rollback, reciprocal RS and Schur recovery | Layered video and priority media |
| INV-S5 | Compact tiny-packet burst | $`\mathbb{F}_{2^{32}}`$ (archived $`\mathbb{F}_{2^{64}}`$) + flags | Compact 67-B framing, continuous 7-bit label renewal and 31 Lean 4 theorems | Voice, game state and control datagrams |

**Notation and field representation.** Let $`W`$ be the maximum source-window width, $`E`$ the exclusive endpoint, and $`I(E)=[\max(0,E-W),E)`$ for a zero-based stream. A repair ordinal is $`r`$. Its support $`S_r`$ is a subset of the current window. Unless otherwise specified, addition is XOR, denoted $`\oplus`$, and multiplication is field multiplication. Products of field scalars with packets act componentwise. An empty sum is zero, an empty product is one, and $`0^0=1`$.

Write $`F_b=\mathbb{F}_{2^{b}}`$. The characteristic-two quadratic tower (spanning $`F_8,F_{16},F_{32}`$ in the unified runtime and extending to $`F_{64}`$ for the archived `T64` profile at `b1f85771`) is

```math
\begin{aligned}
F_8&=\mathbb{F}_2[t]/(t^8+t^4+t^3+t^2+1),\\
F_{16}&=F_8[u]/(u^2+u+\mathtt{0x20}),\\
F_{32}&=F_{16}[v]/(v^2+v+\mathtt{0x2000}),\\
F_{64}&=F_{32}[w]/(w^2+w+\mathtt{0x20000000}).
\end{aligned} \tag{1}
```

The base polynomial has bit representation $`\mathtt{0x11D}`$ and primitive element $`\alpha=\mathtt{0x02}`$. At each quadratic extension the lower component occupies the less significant half of the packed field word. The constants have absolute trace one, which gives irreducibility of the corresponding Artin–Schreier polynomial [31, 35].

For $`z^2+z+c=0`$, the multiplication and inversion rules are

```math
\begin{align}
(a+bz)(d+ez)&=(ad\oplus cbe)+(ae\oplus bd\oplus be)z, \tag{2} \\
(a+bz)^{-1}&=\frac{(a\oplus b)+bz}{a(a\oplus b)\oplus cb^2},
\qquad a+bz\ne0. \tag{3}
\end{align}
```

The nontrivial quadratic conjugation sends $`z`$ to $`z+1`$. Multiplication by a fixed scalar admits a recursive three-product Karatsuba schedule. For example, setting $`p_0=ad`$, $`p_1=b(ce)`$ and $`p_2=(a+b)(d+e)`$ gives the two output components $`p_0+p_1`$ and $`p_0+p_2`$.

**Causal equations and rank.** For any of the linear body laws, let $`K_r`$ denote the known portion of the support and $`X_r=S_r\setminus K_r`$. The transmitted and reduced equations are

```math
P_r=\bigoplus_{s\in S_r}c_{r,s}D_s,\qquad
\bigoplus_{s\in X_r}c_{r,s}D_s
=P_r\oplus\bigoplus_{s\in K_r}c_{r,s}D_s. \tag{4}
```

For consistent equations over a field, all unrestricted unknown components are uniquely determined precisely when the coefficient matrix has full column rank. A particular packet can be unique before the entire system is determined. This distinction is central to INV-S3 and INV-S4.

**Automatic semantic dispatch.** Callers configure semantic session properties rather than internal matrix numbers. Following creation or reset, the encoder ingests source packets with consecutive zero-based sequence numbers $`s=0,1,2,\dots`$, whereas the decoder accepts arbitrary arrival order across surviving sources and repairs subject to erasures, duplicates, and bounded reordering; both endpoints deterministically select the same internal streaming engine from `serval_options_t` (requiring binary flags `fixed_size`, `enable_priority` $`\in\{0,1\}`$ in `src/serval_c.cpp`):

1. *Three-tier priority UEP* (`enable_priority != 0`, $`16\le W\le 256`$, $`1\le S_{\max}\le 16383`$): uses normalized $`\mathbb{F}_{2^{8}}`$ Cauchy with automatic lossless $`\mathbb{F}_{2^{8}}\leftrightarrow\mathbb{F}_{2^{32}}`$ overflow/tail promotion whenever $`W\le 240`$ and $`W+2Q\le 240`$, or native $`\mathbb{F}_{2^{16}}`$ Cauchy for $`241\le W+2Q`$ ($`W\le 256`$).
2. *Compact tiny-packet burst MDS* (`enable_priority == 0`, $`1\le S_{\max}\le 64`$ B, $`1\le W\le 128`$): dispatches the 67-byte shifted-Cauchy $`F_{32}`$ engine (`T32`) with endpoint-scoped continuous seven-bit label renewal.
3. *General hybrid rolling + Cauchy overflow* (all other `enable_priority == 0` sessions, $`1\le W\le 16384`$, $`1\le S_{\max}\le 65536`$ B): combines steady-state rolling four-moment encoding (`R4`) on the six profile widths $`W\in\{64,128,1024,4096,8192,16384\}`$ with automatic one-bit-tagged $`F_{32}`$ Cauchy overflow, sticky `SERVAL_TAIL` multicast repairs, pure $`F_{32}`$ Cauchy emission on arbitrary non-profile window widths, and incremental rectangular RREF decoding (`M2-DEC`) up to $`U\le 16384`$ simultaneous active erasures.

## 3. [INV-S1] Causal Sliding-Window and Frozen-Window Contiguous Multicast Streaming over Primitive Byte and Subspace-Cauchy Tower Fields

### 3.1. The Innovation

In the archived pre-unification subspace-Cauchy chunked embodiment (preserved at `b1f85771`, superseded in the active unified runtime by the hybrid rolling-plus-Cauchy engine of Section 4), the encoder maintains a moving window of $`16\le W\le16384`$ source packets of fixed positive byte length $`S`$. The first source establishes the initial sequence. Subsequent sources occupy consecutive sequence numbers, bounded by $`2^{64}-33`$. A plane-major ring retains the active data, with oldest entries leaving as the width reaches its limit. Aligned portions are converted to reusable polynomial representations. Repairs can be emitted before the window fills.

**A normalized subspace basis.** The byte-field Cantor basis in increasing index order is

```math
(e_0,\ldots,e_7)=
(\mathtt{0x01},\mathtt{0xD7},\mathtt{0x4E},\mathtt{0x0A},
 \mathtt{0xC5},\mathtt{0x48},\mathtt{0x09},\mathtt{0xFA}).
```

For $`0\le j \lt 8`$ define

```math
v_j=e_j,\quad v_{8+j}=e_ju,\quad
v_{16+j}=e_jv,\quad v_{24+j}=e_juv.
```

Write $`\omega_i=\bigoplus_{j:i_j=1}v_j`$ for the field element indexed by the binary digits $`i_j`$ of $`i`$. Define $`V_g`$ as the binary span of the first $`g`$ basis elements and put

```math
s_0(X)=X,\qquad s_{g+1}(X)=s_g(X)^2\oplus s_g(X),\qquad
\bar X_k(X)=\prod_{i:k_i=1}s_i(X). \tag{5}
```

This is a unit-normalized realization of the novel polynomial basis used in additive fast Fourier transforms [25, 26, 31]. It satisfies $`s_j(v_k)=\delta_{jk}`$ for $`k\le j \lt 32`$, $`s'_j=1`$, and $`s_j(X)=\prod_{a\in V_j}(X+a)`$. The lower-triangular qualification matters at tower boundaries.

**Source and repair coordinates.** Set $`y_s=\omega_{s\bmod 32768}`$. The window-width bound makes these coordinates pairwise distinct within any active window. The encoder visits disjoint parity cosets of $`V_4`$ using a keyed odd-stride permutation. For $`r=16m+j`$, $`0\le j \lt 16`$, its repair index is

```math
i_r=2^b+16\big((am+d)\bmod 2^{b-4}\big)+j,\qquad
x_r=\omega_{i_r}, \tag{6}
```

where $`b=15`$ for $`F_{16}`$ and $`b=23`$ for $`F_{32}`$. Here $`a`$ is odd. For reproducibility, define the following unsigned 32-bit mixing map $`H`$, with products reduced modulo $`2^{32}`$:

```math
\begin{aligned}
z_1&=z\oplus(z\mathbin{\gg}16),&
z_2&=\mathtt{0x7FEB352D}\,z_1,\\
z_3&=z_2\oplus(z_2\mathbin{\gg}15),&
z_4&=\mathtt{0x846CA68B}\,z_3,\\
H(z)&=z_4\oplus(z_4\mathbin{\gg}16).
\end{aligned}
```

For the configured seed $`k`$, use $`a=H(k\oplus\mathtt{0x9E3779B9})\mathbin{\mathrm{OR}}1`$ and $`d=H(k\oplus\mathtt{0x85EBCA6B})`$. The two parity domains contain respectively $`32768`$ and $`8388608`$ distinct coordinates before repetition. A receiver obtains the actual coordinate index from the header.

The causal repair for a window $`[L,U)`$ is

```math
P_r=\bigoplus_{s=L}^{U-1}\frac{D_s}{x_r\oplus y_s}. \tag{7}
```

The common-support version freezes $`L,U`$ while advancing $`r`$. In the archived pre-unification API (`b1f85771`), `StreamEncoder::emit_repair_batch` accepted an array of per-packet output pointers (with no stride argument), while only the archived contiguous C99 wrapper `serval_stream_encoder_emit_repair_batch_contiguous` interpreted a zero stride as the repair wire length. By contrast, in the unified single-codec interface (`include/serval/serval.h` and `include/serval/serval.hpp`), a positive-count batch in `serval_encoder_emit_repair_batch` and `serval::Encoder::emit_repair_batch` requires a nonzero `stride` (returning `SERVAL_SIZE` if `stride == 0` or $`(n-1)\cdot\texttt{stride}\ge\texttt{capacity}`$): each nonfinal slot $`i \lt n-1`$ receives available capacity $`\min(\texttt{stride},\texttt{capacity}-i\cdot\texttt{stride})`$ and must fit its emitted frame within that stride-delimited slot, whereas the final slot $`i=n-1`$ may use all remaining output-buffer capacity $`\texttt{capacity}-(n-1)\cdot\texttt{stride}`$. A stride covering the maximum repair size suffices for uniform slot allocation.

**Wire representation.** For $`n_p=2`$ or $`4`$, split the source into contiguous planes of $`\lceil S/n_p\rceil`$ bytes, zero-extending the final plane as needed. Equal offsets across the planes form field symbols, in increasing component-byte order. Concatenate the active portions of the repair planes. The resulting body is $`n_p\lceil S/n_p\rceil`$ bytes. The fixed repair header is specified in Table 2.

**Table 2:** Subspace-Cauchy fixed repair header, little-endian integer fields.

| Byte offsets | Field | Meaning |
| :--- | :--- | :--- |
| 0–7 | `win_start` | Inclusive oldest covered sequence |
| 8–15 | `win_end_exclusive` | Exclusive endpoint |
| 16–23 | `repair_seq` | Encoder repair ordinal |
| 24–27 | `repair_coord` | Evaluation index, below $`2^{16}`$ or $`2^{24}`$ |
| 28–29 | `flags` | Bit 0 selects $`F_{32}`$, all remaining bits zero |
| 30–31 | `reserved` | Zero |

Across the compact wire framings (`StreamShortFrame`, `StreamRelativeFrame`, `M2-Var`, and `M2-R`), source headers span 2–9 B and repair headers span 5–14 B: the variable-length compact repair representation consumes 8–14 B, short framing supports 2–9 B source headers and 6–8 B short $`F_{16}`$ repair headers when the active width is at most 256 and the start is below $`2^{32}`$, and the relative frame format transmits a 2 B source header or a 5-, 6- or 7 B repair header. It requires a transport-supplied, authenticated sequence interval with width strictly below $`32768`$ to reconstruct the omitted sequence bits [33].

**Ring and bank maintenance.** Commit aligned groups of $`G=2^g`$ source rows with $`4\le g\le8`$. An unshifted inverse additive transform converts the group's samples to coefficients. The transform uses byte-field twiddles because $`G\le256`$. Maintain accumulated parity contributions for forthcoming 16-coordinate cosets. A completed group can contribute to the current and future banks while source ingestion continues.

When the left boundary cuts through a retained 16-row group $`[b,b+16)`$, an accumulator containing the old interval $`[b,c)`$ is corrected by adding the expired contribution $`[b,L)`$ and the new tail $`[c,U)`$. Every expired term cancels itself in characteristic two. The boundary passes each contain at most 15 rows when the interior consists of complete 16-row groups. For $`W\le128`$ and $`S\le128`$, the implementation can bypass the transformed banks and directly evaluate the Cauchy combination.

### 3.2. Algorithmic Impact

The direct implementation performs $`W`$ packet-scale multiplications per repair on a full window. The weighted folding construction in Section 3.4 shares work among 16 repair positions. For $`G=256`$, the documented upper-fold row traffic decreases from 720 to 272 rows per chunk, a factor of approximately $`2.65`$. The corresponding dominant folded work per repair is $`O(W/16)`$ packet operations. The asymptotic dependence on $`W`$ remains linear.

The decoder first cancels known rows, then peels singletons and differences of compatible equations. Closed common-support components admit direct Cauchy inversion. Remaining masked components enter bounded elimination, including persistent RREF and Schur-based routes. The default history capacity is

```math
C_{\mathrm{ring}}=
\operatorname{nextpow2}\big(\operatorname{clamp}(2W,256,65536)\big),
\qquad C_{\mathrm{eq}}=\max(2W,256).
```

The history multiplier is configurable from one to four. A hot prefix of 64 equations and a persistent $`64\times64`$ augmented tableau reduce ordinary working-set traffic. The augmented coefficient storage is at most 16 KiB for $`F_{16}`$ and 32 KiB for $`F_{32}`$. The first bounded transient elimination attempt uses a 128-unknown cap and can retry using the larger reserved scratch area.

The archived single-core $`W=1024`$, $`S=1408`$, 25% repair, 15% uniform-loss row reports $`3.5169\,\mathrm{GB/s}`$ encoding and $`3.1161\,\mathrm{GB/s}`$ decoding for AVX-512+GFNI with staged output copying. The stationary 128-repair emission-loop measurement (`4718188:bench/bench_rateless.cpp`, timing a loop of 128 individual repair emissions rather than the contiguous batch wrapper) at the same window and payload reports $`1.1910\,\mathrm{GB/s}`$ (versus $`0.57\,\mathrm{GB/s}`$ for `catid/siamese`). At $`W=4096`$, $`S=1408`$ B and 10% repair (5% uniform loss), archived single-core encoding and decoding reach $`3.88\,\mathrm{GB/s}`$ and $`4.71\,\mathrm{GB/s}`$, outperforming `catid/siamese` by $`2.70\times`$ on encoding ($`1.44\,\mathrm{GB/s}`$) and $`1.93\times`$ on decoding ($`2.44\,\mathrm{GB/s}`$), while recovering 1024-packet contiguous blackouts in $`2.83`$ ms ($`2827.167\,\mu\mathrm{s}`$) at 10% repair and $`2.81`$ ms ($`2808.139\,\mu\mathrm{s}`$) at 25% repair, beyond `Siamese`'s 255-erasure ceiling. On 32-packet bursts at $`W=128`$, $`S=1408`$ B and 25% repair, median recovery takes $`31\,\mu\mathrm{s}`$ ($`1.78\times`$ faster than `Siamese` at $`55\,\mu\mathrm{s}`$ and $`88\times`$ faster than RFC 8681 `irtf-nwcrg/swif-codec` at $`2710\,\mu\mathrm{s}`$). On the $`W=1024`$, $`S=1408`$, 25% repair, 15% drop memory test, the documented $`F_{16}`$ decoder workspace plus scratch occupied 3.07 MiB resident out of 12.19 MiB virtual [44, 45]. These archived subspace-Cauchy measurements precede the migration from $`\mathtt{0x11B}`$ to $`\mathtt{0x11D}`$ and characterize that earlier archived evaluation.

In the unified single-codec library [34], caller-provided 64-byte-aligned workspaces eliminate separate scratch allocations and achieve zero steady-state heap allocation across all 22 public C99 entry points. The eight public ISA selections are scalar, NEON, SSSE3, AVX128, AVX2, AVX2+GFNI, AVX-512 and AVX-512+GFNI. Separate translation units isolate ISA-specific instructions; baseline NEON targets ARMv8.0-A, with optional SHA3 instructions isolated in dedicated translation units.

### 3.3. Downstream Applications

A telemetry distributor can transmit each sample immediately and emit repairs periodically over the recent history. A market-data publisher can freeze the window at a sequence boundary and issue a shared repair batch. Receivers with different missing packets may consume different subsets of that batch.

In an SFU, the sender can retain a bounded source history while a subscriber encounters a temporary outage. A frozen interval also provides a tail flush when a video segment ends. For an unmasked common support, a receiver with $`e`$ unknown packets requires $`e`$ distinct covering repair rows, subject to decoder capacity and correct payloads.

### 3.4. Proved Theorems and Machine-Checked Formalizations

The following results correspond to Theorems 5.1–5.3 of the repository mathematics chapters [32]. They are mathematical derivations outside the 31-declaration Lean inventory.

**Theorem 3.1 (Origin-translated subspace-Cauchy factorization).** Let $`G=2^g`$, $`4\le g\le8`$, and let $`[\beta,\beta+G)`$ be an aligned source group with $`G\mid\beta`$ that does not cross a source-coordinate wrap. Set $`o=\omega_{\beta\bmod32768}`$ and let $`\widetilde D`$ be the degree-$`\lt G`$ interpolant of $`D_{\beta+t}`$ at $`\omega_t`$, $`0\le t \lt G`$. For $`x\notin o+V_g`$ and $`Z=x+o`$,

```math
\bigoplus_{t=0}^{G-1}\frac{D_{\beta+t}}{x+y_{\beta+t}}
=\frac{\widetilde D(Z)}{s_g(Z)}.
```

*Proof.* Alignment gives $`y_{\beta+t}=o+\omega_t`$. The vanishing polynomial of the interpolation set is $`s_g`$, and its derivative is identically one. Lagrange interpolation therefore gives $`\widetilde D(Z)=s_g(Z)\sum_t D_{\beta+t}/(Z+\omega_t)`$. The hypothesis makes the denominator nonzero. ∎

**Theorem 3.2 (Single-read weighted fold).** Write $`\widetilde D(X)=\sum_{k \lt G}d_k\bar X_k(X)`$ and let $`h=\gamma+o`$ for a parity coset $`\gamma+V_4`$ outside the translated group. Define

```math
\lambda_t=s_g(h)^{-1}\prod_{i=4}^{g-1}s_i(h)^{t_{i-4}},
\qquad
p_j=\bigoplus_{t=0}^{G/16-1}\lambda_t d_{16t+j}. \tag{8}
```

Here $`t_i`$ denotes bit $`i`$ of $`t`$. The sixteen group contributions are the shifted 16-point forward transform of $`(p_0,\ldots,p_{15})`$ at shift $`h`$.

*Proof.* For $`i\ge4`$ and $`u \lt 16`$, $`s_i(h+\omega_u)=s_i(h)`$. Factor the upper binary digits out of $`\bar X_{16t+j}(h+\omega_u)`$. The remaining factor is $`\bar X_j(h+\omega_u)`$. Substitution into Theorem 3.1 gives (8). ∎

A forward radix-two butterfly maps $`(a,b)`$ to $`(a+wb,a+(w+1)b)`$, where $`w`$ is the relevant subspace-polynomial value on the first half of the shifted domain. Its inverse first recovers $`b`$ by adding the outputs and then recovers $`a`$. These butterflies implement the transforms in the two preceding theorems without an explicit interpolation matrix.

For the documented $`G=32`$ example, take $`D_t=(37t+11)\bmod256`$, $`\beta=0`$ and $`\gamma=\mathtt{0xFA00}`$. Then $`s_4(\gamma)=\mathtt{0x0A9F}`$, $`s_5(\gamma)=\mathtt{0x4EAC}`$, $`\lambda_0=\mathtt{0x2E41}`$ and $`\lambda_1=\mathtt{0x62E5}`$. The first two repair symbols are $`\mathtt{0xE5DE}`$ and $`\mathtt{0x9668}`$.

**Theorem 3.3 (Two-sided coset-compressed Cauchy apply).** Let $`x_a`$ be distinct repair points and $`y_b`$ distinct erased source points, with disjoint point sets. Define

```math
A(X)=\prod_a(X+x_a),\quad B(X)=\prod_b(X+y_b),\quad
d_x=\frac{B(x)}{A'(x)},\quad r_y=\frac{A(y)}{B'(y)}.
```

For equal-sized sets and residuals $`R_a`$ from (4),

```math
D_b=r_{y_b}\bigoplus_a\frac{d_{x_a}R_a}{y_b+x_a}.
```

Group the repair and source points into $`V_4`$-cosets with respective anchors $`\gamma_m,\delta_c`$. Let $`a_m=s_4(\gamma_m)`$, $`b_c=s_4(\delta_c)`$, and let $`C_{m,j}`$ be the global novel-basis coefficients of the degree-$`\lt 16`$ polynomial interpolating the weighted repair values in coset $`m`$, with absent entries zero. If $`a_m\ne b_c`$ for every participating pair, then the unscaled inner sum at $`y_b=\delta_c+\omega_u`$ is

```math
\operatorname{FFT}_{16,\delta_c}
\left[
\left(\bigoplus_m\frac{C_{m,j}}{b_c+a_m}\right)_{j=0}^{15}
\right]_u.
```

*Proof.* The first identity is the closed-form inverse of a Cauchy matrix [24]. For coset $`m`$, its vanishing polynomial is $`L_m(X)=s_4(X)+a_m`$, with $`s_4(X)=X^{16}+X`$ and $`L'_m=1`$. The interpolant of the weighted residuals is $`Q_m(X)=L_m(X)\sum_{x_a\in\gamma_m+V_4}d_{x_a}R_a/(X+x_a)`$. At the requested source point $`L_m(y_b)=b_c+a_m`$. Linearity permits summation before the shifted forward transform. For complete cosets, $`A`$ and $`B`$ factor through $`s_4`$ and their derivatives are constant within each coset. ∎

Complete cosets reduce the inner payload multiply-accumulate count by a factor of 16 and the pairwise scalar reciprocal count by a factor of 256. A colliding quotient requires separate handling.

**Frozen-window guarantee and its boundary.** The determinant of a square unmasked Cauchy matrix in characteristic two is

```math
\det C=
\frac{\prod_{i<j}(x_i+x_j)\prod_{i<j}(y_i+y_j)}
{\prod_{i,j}(x_i+y_j)}. \tag{9}
```

All factors are nonzero under the stated distinctness and disjointness conditions. The archived contiguous-batch regression in `tests/test_serval_r4_fixed_window_fixtures.cpp` (at snapshot `b1f85771` [41]) checks all $`\binom{27}{2}=351`$ choices of two lost repairs for each of three frozen 25-hole masks at $`W=1024`$.

A moving endpoint can destroy the determinant factorization. A three-row example in the repository has source indices $`(0,1,2)`$, repair indices $`(128,132,160)`$ and respective supports $`[0,2)`$, $`[0,3)`$ and $`[1,3)`$. A perfect matching exists, yet the masked matrix has rank two. Replacing the last repair index by 185 gives determinant $`\mathtt{0x9B}`$. These are algebraic coordinate examples for masked systems [32].

### 3.5. Broad Parametric and Hardware Generalizations

The interpolation construction extends to a binary extension field with a nested additive-subspace flag, appropriate normalization and enough disjoint evaluation points. A micro-coset of size $`2^b`$ permits the same decomposition into low $`b`$ basis digits and an upper weighted fold. A different basis may introduce derivative factors in Lagrange interpolation.

Over a general finite field $`\mathrm{GF}(q)`$, the ordinary Cauchy construction uses $`(x_i-y_j)^{-1}`$ with disjoint point sets. Additive subspaces over the prime field provide corresponding vanishing polynomials. The XOR-specific cancellation and radix-two schedules require modification in odd characteristic.

A scalar implementation can evaluate field products through log tables or direct polynomial reduction. SIMD implementations can use two nibble-indexed shuffle tables or fixed binary affine maps. An FPGA implementation can hold source planes in independent memory banks, streaming coefficients into butterfly pipelines and parity accumulators. A GPU can tile the coefficient and packet dimensions independently. An ASIC or SmartNIC can retain coset accumulators and ring-generation tags locally, using host memory for inactive history. Each realization must preserve the coordinate permutation, plane ordering and support boundaries.

## 4. [INV-S2] Hybrid Rolling Odd-DFT/Polynomial-Moment Streaming with One-Bit-Tagged Cauchy Overflow and Sticky Tail MDS

### 4.1. The Innovation

The general streaming engine combines a steady-state cyclic frequency component and $`m`$ moving-origin polynomial moments ($`m=4`$ in default `R4` and delayed-FIFO `R4_D5`, or $`m=6`$ in orthogonal `R6_ORTHO`) with an automatic one-bit-tagged $`F_{32}`$ Cauchy overflow and a sticky pure-Cauchy multicast tail. When `fixed_size == 1` and $`4\mid S_{\max}`$, the protected source representation has coded length $`S_c = S_{\max}`$ with zero framing overhead; unaligned fixed-length packets ($`4\nmid S_{\max}`$) are zero-padded to $`S_c = 4\lceil S_{\max}/4\rceil`$ as $`\text{payload}\Vert 0^{S_c-S_{\max}}`$, and variable-length sessions (`fixed_size == 0`) encode an $`\ell`$-byte payload ($`0\le\ell\le S_{\max}`$) inside $`S_c = 4\lceil (S_{\max}+4)/4\rceil`$ coded bytes using a little-endian 32-bit length prefix and trailing zero padding, $`\operatorname{LE}_{32}(\ell)\Vert\text{payload}\Vert 0^{S_c-4-\ell}`$ (distinct from the separate 8-byte big-endian repair header prepended on the wire). The four contiguous $`S_c/4`$-byte planes are interpreted in $`\mathtt{0x11D}`$-tower component order $`(p_0,p_2,p_1,p_3)`$.

**Table 3:** Exact rolling profile parameters from
`r4_get_profile_params`.

| $`W`$ | $`L`$ | $`A`$ | $`d`$ | $`c`$ | $`B`$ | $`N`$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 64, 128 | 15 | 5 | 3 | 257 | 16 | 12 |
| 1024 | 85 | 17 | 5 | 1 | 24 | 76 |
| 4096, 8192, 16384 | 255 | 51 | 5 | 1 | 68 | 229 |

**Generator law.** Let $`g=\mathtt{0x0104}`$ be the primitive generator of $`F_{16}^{\times}`$, of order $`65535`$. Write $`r=qL+j`$, $`0\le j \lt L`$, $`L=Ad`$. Define

```math
b_q=c(1+(q\bmod B)),\qquad
f_r=b_q+j\frac{65535}{L},\qquad y_s=s\bmod W. \tag{10}
```

The residue $`y_s`$ is interpreted as the packed $`F_{16}`$ element. The coefficient and repair law are

```math
c_{r,s}=g^{f_rs\bmod65535}\oplus
\bigoplus_{i=0}^{m-1}a_{r,i}y_s^i,\qquad
P_r=\bigoplus_{s\in I(E)}c_{r,s}D_s, \tag{11}
```

with the frequency embedded in $`F_{32}`$ and $`a_{r,i}\in F_{32}`$.

The default witness generator uses a 32-byte code seed and a 64-bit session epoch. For witness-pair index $`t=0,1`$ and additionally $`t=2`$ for R6, construct the 17-byte input

```math
\operatorname{LE}_{64}(\mathrm{epoch})\Vert\operatorname{LE}_{64}(r)\Vert[t].
```

Evaluate SipHash-2-4 using the first 16 seed bytes for $`t=0,2`$ and the second 16 bytes for $`t=1`$. The low and high 32-bit halves of each result supply $`a_{r,2t}`$ and $`a_{r,2t+1}`$. The optional reference path reads $`4m`$ SHAKE128 output bytes in little-endian words, using the ASCII message `R`*m*`/41789/`*r*, with decimal $`m,r`$ and no terminating zero. Both endpoints must select the same path [35].

**Odd-order Fourier folding.** Set $`\omega=g^{65535/L}`$ and $`\rho=\omega^A`$. Since $`L\mid255`$, both belong to $`F_8^\times`$. Maintain the frequency residue sums

```math
B_\ell^{(q)}=\bigoplus_{\substack{s\in I(E)\\s\bmod L=\ell}}
g^{b_qs}D_s,\qquad
F_{a,h}^{(q)}=\bigoplus_{k=0}^{d-1}\rho^{hk}B_{a+Ak}^{(q)}. \tag{12}
```

For a given repair, the frequency contribution becomes

```math
P_r^{\mathrm{freq}}=
\bigoplus_{a=0}^{A-1}\omega^{ja}F_{a,j\bmod d}^{(q)}. \tag{13}
```

The folded representation trades additional writes on a bin update for an evaluation over $`A`$ classes.

**Incremental replacement.** Suppose a full window accepts $`D_s`$ and removes $`D_{s-W}`$. At fixed bank $`q`$, the raw updates are

```math
\begin{align}
B_{s\bmod L}^{(q)}
&\mathrel{\gets}B_{s\bmod L}^{(q)}\oplus g^{b_qs}D_s, \\
B_{(s-W)\bmod L}^{(q)}
&\mathrel{\gets}B_{(s-W)\bmod L}^{(q)}
 \oplus g^{b_q(s-W)}D_{s-W}. \tag{14}
\end{align}
```

A bin delta $`\Delta`$ at $`\ell=a+Ak`$ changes each folded entry $`F_{a,h}`$ by $`\rho^{hk}\Delta`$. In the filling phase the removal term is absent.

Use the moving origin $`h=y_s\mathbin{\mathrm{AND}}\mathtt{0xFF00}`$ and store

```math
M_i(h)=\bigoplus_{t\in I(E)}(y_t+h)^iD_t. \tag{15}
```

Because $`y_s=y_{s-W}`$, the replacement changes a moment by

```math
\Delta M_i(h)=(y_s+h)^i(D_s+D_{s-W}). \tag{16}
```

For the current 256-residue stripe, $`y_s+h`$ is a byte-field element.

**Bank transitions.** The physical-cursor sender maintains a current and a next bank. During the first $`N`$ sequential repair positions of a bank, the target next-bank scan progress is $`\lfloor(j+1)W/N\rfloor`$. The remaining positions fold up to two classes per step. Source replacements patch the portions of each bank whose physical slots have already been included. Generation tags permit a bank swap without zeroing the full bank.

When $`W\bmod L=4`$, namely $`W=64`$ or $`1024`$, the sequence positions $`s-4`$ and $`s-W`$ occupy the same residue class modulo $`L`$. A four-slot delay ring and a drain-before-enqueue FIFO combine their scaled frequency contributions. The FIFO capacity is three by default and five under internal law 1 (`SERVAL_V2_LAW_R4_D5`; internal law 2 instead designates six-moment `SERVAL_V2_LAW_R6_ORTHO`). Outstanding delayed terms participate in repair evaluation. With zero delay, the steady-state R4 path fuses source storage, moment updates and frequency deltas into one payload sweep.

Nonconsecutive repair ordinals would otherwise require catch-up or full-bank reconstruction. To support arbitrary paused-window bursts and multicast tails without disturbing steady-state bank schedules, the unified sender prepends an 8-byte big-endian repair header ahead of the $`S_c`$-byte coded body ($`8+S_c`$ wire bytes total) whose bit 63 serves as a one-bit `OVERFLOW` discriminator:

1. *Rolling mode* ($`\text{bit }63 = 0`$, bits $`62..0 = r\in[0,2^{63})`$): at any source endpoint $`E`$, rolling emission is selected when $`W`$ belongs to Table 3, sticky `tail_mode` is inactive, `endpoint_rolling_emits` $`\lt T_{\mathrm{overflow}}(E,W)=\min(4,E,W)`$, and `rolling_next` $`\lt 2^{63}`$. Each rolling emission writes the 8-byte big-endian header $`\operatorname{BE}_{64}(r)`$ and increments both `rolling_next` and `endpoint_rolling_emits`. Each successful source addition (`serval_encoder_add_source`) resets the per-endpoint overflow cursor `cauchy_next = 0`, resets `endpoint_rolling_emits = 0`, and clears `tail_mode = false`, while `rolling_next` continues monotonically across endpoints.
2. *Cauchy overflow and sticky `SERVAL_TAIL`* ($`\text{bit }63 = 1`$, bits $`30..0 = k\in[0,2^{31})`$, bits $`62..31 = 0`$): once `endpoint_rolling_emits` reaches $`T_{\mathrm{overflow}}(E,W)`$, once `rolling_next` reaches $`2^{63}`$, whenever $`W`$ is a non-profile window width, or immediately upon any `scope == SERVAL_TAIL` request, the encoder freezes `rolling_next`, emits pure $`F_{32}`$ Cauchy rows over the active window $`I(E)`$ with header $`\operatorname{BE}_{64}(2^{63}\mathbin{\mathrm{OR}} k)`$ using $`k =`$ `cauchy_next` (incrementing `cauchy_next` and freezing `rolling_next`, or returning `SERVAL_EXHAUSTED` once `cauchy_next` reaches $`2^{31}`$; an explicit `SERVAL_TAIL` request latches `tail_mode = true` across all general framing paths until the next successful `serval_encoder_add_source`, while the aligned fixed-size fast path additionally sets `tail_mode = true` on the first automatic overflow emission and unaligned/variable-length automatic overflow remains identically sticky at endpoint $`E`$ because rolling quota stays exhausted), and evaluates

```math
x_k = \mathtt{0x80000000}\mathbin{\mathrm{OR}} k,\qquad
y_s = s\bmod 2^{31},\qquad
C_{k,s} = (x_k\oplus y_s)^{-1}_{F_{32}},\qquad s\in I(E). \tag{17}
```

Because `rolling_next` never advances during overflow, on eligible profile widths with remaining rolling ordinal space (`rolling_next` $`\lt 2^{63}`$) the dual frequency banks remain positioned on consecutive rolling ordinals and resume $`O(1)`$ incremental replacement with zero jump rebuilds as soon as source ingestion continues.

### 4.2. Algorithmic Impact

At fixed $`m,d,S`$, the replacement in (14)–(16) has a bounded number of packet operations independent of the window width. The bank swap has constant metadata cost. Background scanning for consecutive ordinals touches at most $`\lceil W/N\rceil`$ physical positions per scan step, which is at most 14 for the listed widths through 1024 and is 18, 36 and 72 respectively for the three wider widths. The Fourier query uses $`A`$ folded classes plus the outstanding queue contributions. The complete emission cost therefore retains an explicit dependence on the profile and the background scan.

**Table 4:** Certified unified R4 measurements at $`S=1408`$ B (`fixed_size = 1`),
four sources per repair (25% cadence), one AVX-512+GFNI core. Combined
time is amortized per source; workspace is total public caller workspace.

| $`W`$ | Emit p50 (ns) | Emit p99 (ns) | Combined (ns) | Encoder workspace (B) |
| :--- | :--- | :--- | :--- | :--- |
| 128 | 371 | 411 | 267.12 | 246080 |
| 1024 | 640 | 711 | 281.89 | 1718720 |
| 4096 | 1061 | 1142 | 431.21 | 6544448 |
| 8192 | 1462 | 1582 | 524.94 | 12344384 |
| 16384 | 2804 | 3895 | 866.04 | 23944256 |

Table 4 transcribes the certified unified `r4` rows from `results/serval_v2_benchmarks.csv` [46] (where $`1408 / t_{\mathrm{comb}}`$ corresponds to $`5.27\,\mathrm{GB/s}`$ offered throughput at $`W=128`$, $`4.99\,\mathrm{GB/s}`$ at $`W=1024`$, and $`3.27\,\mathrm{GB/s}`$ at $`W=4096`$; at 10% cadence, emission `p50/p99` is $`361/401\,\mathrm{ns}`$ [$`6.30\,\mathrm{GB/s}`$] at $`W=128`$, $`651/831\,\mathrm{ns}`$ [$`6.83\,\mathrm{GB/s}`$] at $`W=1024`$, and $`1082/1172\,\mathrm{ns}`$ [$`4.71\,\mathrm{GB/s}`$] at $`W=4096`$, outpacing `catid/siamese` by $`12.13\times`$ on `p50` and $`41.9\times`$ on `p99` at $`W=4096`$ 10% cadence and $`11.96\times`$ / $`13.8\times`$ at 25% cadence [44]). In the unified library (`src/serval_c.cpp`), both `serval_encoder_t` and `serval_decoder_t` use 64-byte-aligned 192-byte wrapper structures (`alignas(64)`, 192 B on x86-64); querying `serval_encoder_workspace_bytes` and `serval_decoder_workspace_bytes` with `fixed_size = 1` ($`U=256`$, $`V=512`$, $`J=64`$, $`Q=64`$) yields total public caller workspaces of $`246{,}080`$ B encoder and $`1{,}531{,}200`$ B decoder at $`W=128`$, $`S_{\max}=1408`$ B, and $`1{,}718{,}720`$ B encoder and $`2{,}906{,}048`$ B decoder at $`W=1024`$, $`S_{\max}=1408`$ B (at $`W=128`$, $`S_{\max}=1200`$ B, `fixed_size = 1`, total public workspaces are $`210{,}176`$ B encoder and $`1{,}392{,}512`$ B decoder for $`U=256`$, or $`619{,}904`$ B decoder for $`U=64`$). The harness computes combined time as mean source-add time plus mean emission time divided by cadence. At $`W=1024`$ and cadence four, the AVX-512, AVX2+GFNI, AVX2, AVX-128, SSSE3 and scalar emission medians are respectively $`901\,\mathrm{ns}`$, $`831\,\mathrm{ns}`$, $`1222\,\mathrm{ns}`$ ($`2.81\,\mathrm{GB/s}`$, $`2.52\times`$ faster `p50` than matched AVX2 `Siamese` at $`3085\,\mathrm{ns}`$), $`2584\,\mathrm{ns}`$, $`2574\,\mathrm{ns}`$ and $`14142\,\mathrm{ns}`$. The CSV provides R4 measurements. The six-moment R6 law has separate algebraic fixtures, and no R6 timing is inferred from those rows.

The rolling sender stores a raw source ring, two frequency banks, moment packets, delay/FIFO entries and reusable scratch. Large-window memory is consequently linear in $`WS`$. The sender implementation separates the lazy and rolling layouts [35].

### 4.3. Downstream Applications

Continuous live-video encoding, cloud gaming and remote desktop transport can schedule repairs every fixed number of source packets. An application with variable repair cadence can treat the ordinal as a separate transmission counter. The lower source-replacement cost is particularly useful when the source rate substantially exceeds the repair rate.

Internally, the engine provides an implementation flag (`SERVAL_V2_FLAG_LAZY_FULL_SCAN`, not exposed in public `serval_options_t`) for lazy full-window scanning when repair emissions are rare. For a heterogeneous frozen-window multicast, the common-support construction in Section 3 provides a stronger arbitrary-subset guarantee.

### 4.4. Proved Theorems and Machine-Checked Formalizations

**Proposition 4.1 (Fourier and shifted-moment equivalence).** Equations (12) and (13) reproduce exactly the frequency component of (11). If $`i\preceq j`$ denotes binary submask inclusion and $`\delta=h+h'`$, then

```math
\begin{align}
M_j(h')&=\bigoplus_{i\preceq j}\delta^{j-i}M_i(h), \tag{18} \\
a'_{r,i}&=\bigoplus_{\substack{j<m\\i\preceq j}}a_{r,j}h^{j-i},
\qquad
P_r^{\mathrm{mom}}=\bigoplus_{i=0}^{m-1}a'_{r,i}M_i(h). \tag{19}
\end{align}
```

*Proof.* Write $`s\bmod L=a+Ak`$. Then $`\omega^{js}=\omega^{ja}\rho^{jk}`$. The order of $`\rho`$ divides $`d`$, giving (13). In the binomial expansion of $`(z+\delta)^j`$ over characteristic two, the surviving coefficients are exactly those with $`i\preceq j`$. Apply this identity first to $`z=y_s+h`$ and then to $`y_s=z+h`$. Collecting source coefficients gives both moment identities. ∎

For R4, the implementation orders the updates as

```math
\begin{aligned}
M'_0&=M_0,&
M'_1&=M_1+\delta M_0,\\
M'_3&=M_3+\delta(M_2+\delta M'_1),&
M'_2&=M_2+\delta^2M_0.
\end{aligned} \tag{20}
```

The old $`M_2`$ is consumed before it is overwritten. Four packet-scale multiplications implement this translation.

**Proposition 4.2 (Frozen single-bank rank limitation).** Fix the source endpoint and a bank $`q`$. On a set of erased positions all congruent to $`\ell`$ modulo $`L`$, the repair rows of (11) have rank at most $`m+1`$. If the vector $`(g^{b_qs})_s`$ lies in the span of the $`m`$ moment vectors $`(y_s^i)_s`$, the rank is at most $`m`$.

*Proof.* On the selected columns the Fourier component is the single vector $`(g^{b_qs})_s`$ multiplied by $`\omega^{j\ell}`$. Each remaining term is an ordinal-dependent multiple of one of the $`m`$ fixed moment vectors. The dimension bound follows. ∎

For $`m+1`$ distinct residues $`y_j`$, define

```math
\lambda_j=\left(\prod_{k\ne j}(y_j+y_k)\right)^{-1}.
```

Lagrange interpolation gives $`\sum_j\lambda_j y_j^i=0`$ for $`0\le i \lt m`$. Thus the additional condition $`\sum_j\lambda_jg^{b_qs_j}=0`$ exhibits a right null vector for every row in that bank.

The archived regression `test_r4_r6_m1_orthogonality_witnesses` in `tests/test_serval_v2_stream.cpp` (at snapshot `b1f85771` [41]) includes the following examples.

| $`m`$ | $`W`$ | First ordinal | Erased sequences |
| :--- | :--- | :--- | :--- |
| 4 | 128 | 60 | $`0,15,30,75,105`$ |
| 6 | 128 | 210 | $`1,16,31,46,61,91,121`$ |
| 4 | 1024 | 255 | $`85,340,425,510,850`$ |
| 6 | 1024 | 340 | $`85,255,425,510,595,680,1020`$ |

It checks annihilation across the entire indicated bank and a nonzero dot product on the next bank's first row. A separate fixed-window fixture at $`W=128`$ loses $`(18,33,63,93,138)`$ with newest sequence 138. In the archived fixture `tests/test_serval_r4_fixed_window_fixtures.cpp` (`b1f85771` [41]), sequential ordinals 195–225 require 31 sends, including 26 dependent repairs, whereas ordinals 195–198 followed by 240 recover the same five packets with five sends.

These examples establish explicit limitations of the pure rolling law on a paused window and motivate the hybrid overflow and sticky-tail theorems below.

**Theorem 4.3 (Mixed rolling-plus-Cauchy rank criterion, 2-erasure singularity counterexample, and sticky `SERVAL_TAIL` Cauchy MDS recovery).** Fix an active window $`I(E)`$ of width $`|I(E)|\le W\le 16384 \lt 2^{31}`$ and an erased subset $`U = \{s_1,\dots,s_e\}\subseteq I(E)`$ of size $`1\le e\le |I(E)|`$.

1. **(a) Mixed-rank criterion and extension bound.** Let $`A\in F_{32}^{r_0\times e}`$ denote $`r_0`$ received rolling rows restricted to $`U`$, with $`\operatorname{rank}(A)=r \lt e`$, and let $`Z\in F_{32}^{e\times(e-r)}`$ have columns forming a basis for $`\ker(A)`$. For any $`t\times e`$ Cauchy overflow block $`C`$ with distinct labels $`k_1,\dots,k_t\in[0,2^{31})`$,

```math
\operatorname{rank}\begin{pmatrix}A\\ C\end{pmatrix} = r + \operatorname{rank}(CZ). \tag{21}
```

Select a nonzero witness $`z\in\ker(A)`$ supported on at most $`r+1`$ columns of $`U`$ (obtained by expressing one non-pivot column in terms of at most $`r`$ pivot columns of $`A`$). Clearing the $`r+1`$ denominators of $`\sum_{j} z_j (x\oplus y_{s_j})^{-1} = 0`$ produces a nonzero polynomial in $`x`$ of degree at most $`r`$. Hence at most $`r`$ labels in $`[0,2^{31})`$ can fail to increase the rank above $`r`$: under an idealized mathematical sampling model selecting uniformly among the $`2^{31}-t`$ unused labels ($`t \lt 2^{31}`$), rank fails to increment with probability at most $`r/(2^{31}-t)`$, while deterministic sequential overflow labels encounter at most $`r`$ dependent collisions before strictly increasing rank.
2. **(b) Explicit 2-erasure mixed singularity counterexample.** Top-bit denominator separation ($`x_k\oplus y_s\ne 0`$) does *not* make a mixed rolling-plus-Cauchy pair unconditionally MDS. At $`W=16384`$, $`E=16384`$, zero 32-byte seed, epoch $`0`$, and missing sources $`s_1=4121`$ and $`s_2=12791`$, rolling ordinal $`r=0`$ has $`F_{32}`$ coefficients $`(a,b)=(\mathtt{0xc7d49780},\mathtt{0x8ecb4d74})`$ over the $`\mathtt{0x11D}`$ tower, while Cauchy overflow label $`k=60`$ ($`x_{60}=\mathtt{0x8000003c}`$) has $`(c,d)=(\mathtt{0xc398e5b6},\mathtt{0x9af17028})`$. Direct evaluation in $`F_{32}`$ gives

```math
a\cdot(\mathtt{0x8000003c}\oplus 4121)
= b\cdot(\mathtt{0x8000003c}\oplus 12791)
= \mathtt{0x2e9124da},\qquad
ad\oplus bc = \mathtt{0x00000000}, \tag{22}
```

so the $`2\times 2`$ mixed matrix has rank $`1 \lt 2`$. By claim (a) with $`r=1`$, at most one Cauchy label can collide with $`(a,b)`$: the decoder rejects $`k=60`$ as `SERVAL_DEPENDENT` with zero false emissions, and label $`k=61`$ ($`x_{61}=\mathtt{0x8000003d}`$) restores full rank $`2`$ (`tests/test_frozen_window.cpp` [40]).
3. **(c) Sticky `SERVAL_TAIL` conditional full-window MDS theorem.** When `scope == SERVAL_TAIL` is requested from the first tail emission, `tail_mode` suppresses rolling rows until the next source insertion. Every emitted tail repair at endpoint $`E`$ (before the $`2^{31}`$ overflow-ordinal ceiling `SERVAL_EXHAUSTED`) uses (17) with bit $`31(x_k)=1`$ and bit $`31(y_s)=0`$, so $`x_k\oplus y_s\ne 0`$, distinct labels $`k_1,\dots,k_e\in[0,2^{31})`$ yield pairwise-distinct $`x_{k_i}`$, and $`|I(E)|\le 16384 \lt 2^{31}`$ guarantees pairwise-distinct $`y_{s_j}`$ even when 64-bit sequence numbers cross a $`2^{31}`$ boundary. By Schechter's Cauchy determinant identity,

```math
\det\big((x_{k_i}\oplus y_{s_j})^{-1}_{1\le i,j\le e}\big)
= \frac{\prod_{1\le i<j\le e}(x_{k_i}\oplus x_{k_j})(y_{s_i}\oplus y_{s_j})}
       {\prod_{i=1}^{e}\prod_{j=1}^{e}(x_{k_i}\oplus y_{s_j})} \ne 0. \tag{23}
```

Consequently, any $`e`$ received repairs with distinct overflow labels emitted at the common endpoint $`E`$ (covering common support $`I(E)`$) form a nonsingular $`e\times e`$ system over $`F_{32}`$ on $`U`$, uniquely determining all $`e`$ missing packets whenever the surviving source symbols outside $`U`$ are known, the received equations are consistent, and the receiver is provisioned with sufficient erasure, variable, and reorder capacity to admit and retain those $`e`$ equations.

*Proof.* For claim (a), because the $`e-r`$ columns of $`Z`$ form a basis of $`\ker(A)`$, a vector $`v\in F_{32}^e`$ lies in the kernel of the stacked matrix $`\binom{A}{C}`$ if and only if $`Av=0`$ and $`Cv=0`$, which holds if and only if $`v=Zy`$ for a unique $`y\in F_{32}^{e-r}`$ satisfying $`(CZ)y=0`$. Hence $`\dim\ker\binom{A}{C} = \dim\ker(CZ) = (e-r)-\operatorname{rank}(CZ)`$, and rank-nullity on the $`e`$ columns gives $`\operatorname{rank}\binom{A}{C} = e - \dim\ker\binom{A}{C} = r + \operatorname{rank}(CZ)`$, proving (21) without assuming a direct-sum complement in characteristic two. If $`z\in\ker(A)\setminus\{0\}`$ has support $`J\subseteq U`$ with $`1\le |J|\le r+1`$, multiplying $`g(x)=\sum_{s\in J} z_s (x\oplus y_s)^{-1}`$ by $`P(x)=\prod_{s\in J}(x\oplus y_s)`$ gives $`Q(x)=\sum_{s\in J} z_s \prod_{u\in J\setminus\{s\}}(x\oplus y_u)`$ of degree at most $`|J|-1\le r`$. For any $`s^*\in J`$ with $`z_{s^*}\ne 0`$, $`Q(y_{s^*}) = z_{s^*}\prod_{u\in J\setminus\{s^*\}}(y_{s^*}\oplus y_u)\ne 0`$, so $`Q\not\equiv 0`$ has at most $`r`$ roots in $`F_{32}`$. Claims (b) and (c) follow from tower arithmetic (2)–(3) and Cauchy's determinant formula. Declarations S28–S31 (`HybridRollingCauchy.lean` in Section 7.4) machine-check the $`2\times 2`$ mixed singularity criterion and $`\mathtt{0x11D}`$-tower $`F_{32}`$ counterexample (22), the cleared-denominator degree-$`(e-1)`$ nullvector annihilation bound, the sticky-latch burst transitions and conditional full-window Cauchy uniqueness, and a symbolic $`F_{32}`$ witness at $`W=16384`$ (while multi-bank rollover and direct coefficient-oracle checks for the odd-DFT/moment law are preserved in the archived streaming suite [41], and the unified tests [40] regression-check the six supported rolling profile widths, frozen-window rank examples, mixed rolling/Cauchy singularity, and overflow/tail transitions). ∎

### 4.5. Broad Parametric and Hardware Generalizations

For a field $`\mathrm{GF}(q)`$ with an element of order $`L=Ad`$, replace $`65535/L`$ by the appropriate exponent step. A subfield containing the $`L`$-th roots of unity can reduce the folded evaluation cost. Different frequency-bank schedules, source-coordinate periods, moment counts and deterministic witness families preserve the rolling decomposition when their coefficients are separable in the source and repair indices.

The moving-origin formula extends through the ordinary binomial coefficients in the field's characteristic. In characteristic $`p`$, Lucas's theorem gives a base-$`p`$ digit test for nonzero coefficients. The single-bank rank analysis must be repeated when new basis functions are introduced.

A SIMD sender can keep coefficient tables resident across packet strips and combine several source contributions before writing back. A GPU realization can assign residue classes to work groups. An FPGA or ASIC can implement separate frequency and moment pipelines with dual-bank memories, generation counters and a delay FIFO. A media DSP can exploit the short byte-domain stripe updates. Each alternative must define behavior at partial initialization, window wrap, reset and skipped ordinal boundaries.

## 5. [INV-S3] Incremental Cached Rectangular RREF Decoding with Pivot-Row Caching and Strip-Level SIMD Back-Substitution

### 5.1. The Innovation

M2-DEC is the receiver for the rolling fixed-size profile. It maintains a rectangular $`U\times V`$ tableau over $`F_{32}`$, with private right-hand-side (RHS) packet storage. Each live variable maps to a source sequence. A pivot map identifies its normalized row, and support masks identify the nonzero columns.

In the public `serval_options_default` configuration (`include/serval/serval.h`), general streaming defaults to $`W=128`$ and variable-length $`S_{\max}=1408`$ B (`fixed_size = 0`), resolving to $`U=256`$, $`V=512`$, reorder capacity $`J=64`$, and deferred-repair capacity $`Q=64`$ (whereas the consolidated rolling benchmark suite evaluates fixed-size $`W=1024`$, $`S=1408`$ B with $`U=256`$, $`V=512`$, $`J=64`$, $`Q=64`$). The source ring contains $`R=W+J+128`$ positions. Inline 64-bit bitmasks use four words (`kMaxUWords` $`=4`$) along the pivot dimension ($`U\le 256`$, including each variable column's pivot-incidence mask) and eight words (`kMaxVWords` $`=8`$) along the variable dimension ($`V\le 512`$, including each pivot row's free-variable mask), with the per-row and per-column incidence tables stored in the prepared workspace; the committed unified general-mode decoder permits $`1\le U\le 16384`$ and $`V=\min(\max(2U,U),32768)=2U\le 32768`$ (with $`0\le J,Q\le 64`$) by allocating additional workspace-backed wide bitmasks whenever either inline threshold is exceeded (`src/serval_c.cpp`, `m2_dec.cpp`) [34, 36].

**Admission and the known-source cache.** For high-water exclusive endpoint $`H`$, a repair ending before $`\max(0,H-J)`$ is expired. A newly accepted repair identifies its known and unknown positions. A cache of known-source Fourier bins and shifted moments supplies the second term on the right of (4).

When the cached known set changes from $`K`$ to $`K'`$, only $`K\mathbin{\triangle}K'`$ requires patching when the cache remains applicable. Matched deletions and insertions $`s,s+W`$ have a common moment coordinate. Their R4 contribution can be patched as

```math
\Delta M_i=(y_s+h)^i(D_s+D_{s+W}). \tag{24}
```

Frequency terms retain their individual exponents. The paired routine is used for eligible R4 changes, including nonempty removal and addition sets of at most 64 each. R6 has the general moment-update path.

For the class-major cache, let $`d_t`$ be the patch-operation count clamped to 255 and let $`z_t`$ store eight times the smoothed count. Initialize $`z_0=8d_0`$ and update

```math
z_t=\left\lfloor\frac{7z_{t-1}+8d_t}{8}\right\rfloor. \tag{25}
```

The unfolded cache enters folded mode when $`z_t\le\lfloor72A/17\rfloor`$ and the folded cache leaves it when $`z_t\ge\lfloor104A/17\rfloor`$. The gap prevents repeated layout transitions near a single threshold. A backward repair can be evaluated while keeping the forward cache unchanged. A contiguous-known frontier and word masks skip known ranges.

**Incremental insertion.** Write the incoming row as $`(a,b)`$ and a cached pivot row as $`(p_i,y_i)`$, where $`p_{i,i}=1`$. The operations below apply to the complete RHS packet for each scalar row operation.

1. Cancel all known data and reduce against existing pivots. For each nonzero incoming pivot coefficient $`a_i`$, replace $`(a,b)`$ by $`(a,b)+a_i(p_i,y_i)`$.
2. If $`a=0`$, return a dependent-row status when $`b=0`$. A nonzero residual indicates an inconsistent equation.
3. Select a nonzero free column $`j`$ and divide the row by $`a_j`$. This creates a candidate with unit pivot in column $`j`$.
4. For every retained pivot row containing column $`j`$, add the candidate multiplied by that row's coefficient in column $`j`$. This is incremental Gauss–Jordan back elimination.
5. Harvest singleton rows, transfer validated solutions into the known ring and delivery queue, and reclaim unused variable slots.

The decoder preflights capacity and relevant state changes before committing the insertion. A transient pivot permits a closing equation to yield up to $`U+1`$ synchronous recoveries. A proportional free-variable row can also permit a retained pivot slot to be reused.

When a systematic packet arrives for an active free variable, its contribution is removed from all affected equations. When it supplies a pivot variable, its cached equation becomes a residual constraint on the remaining variables and can be reinserted through the reduced-row path.

**Expiration and deferred repair handling.** When $`s \lt H-R`$, an active variable is projected out of the equation system. This preserves constraints on the surviving variables as proved below. An internal lazy-horizon mode can hold incoming repairs in the existing deferred ring to allow eligible reordered sources to arrive before spending elimination work, adding zero separate workspace. When `max_active_erasures` exceeds the inline word masks, `M2-DEC` automatically switches to workspace-backed wide bitmasks supporting up to $`U\le 16384`$ simultaneous erasures ($`V\le 32768`$). A caller receiving `SERVAL_DRAIN` drains pending solutions and retries the unconsumed input. At the end of a talkspurt, additional covering or sufficiently advanced repairs can flush underdetermined staged work.

### 5.2. Algorithmic Impact

A retained pivot is reduced against an incoming row only when the relevant coefficient is nonzero. Already reduced pivot columns do not require repeated elimination from an independently reconstructed system. For $`u`$ retained pivot rows and $`v`$ active variable columns, a dense insertion has coefficient work $`O(uv)`$ and RHS work $`O(uS)`$ at fixed field-word width. Sparsity and singleton delivery reduce actual work. These are upper bounds for insertion, excluding known-source reconstruction, expiration and deferred replay.

The SIMD organization separates the downward many-source/one-destination dot product from the upward one-source/many-destination update. The AVX-512+GFNI implementation stages up to 32 scalar coefficients per such kernel group and operates on 64-byte plane strips with masked tails. In the upward pass, the four input planes of a pivot strip can remain in registers while several output rows are updated. This avoids a separate payload traversal for every individual scalar coefficient operation.

The decoder keeps the coefficient tableau, RHS packets, delivery storage and scratch in the prepared workspace. Its implementation header records a stack-frame design bound below 4 KiB and zero hot-path heap allocations. The certified $`W=1024`$, $`S=1408`$ B benchmark reports $`2{,}906{,}048`$ B public decoder caller workspace for in-order runs ($`J=64`$, $`2{,}905{,}856`$ B backend plus the 192-byte `serval_decoder_t` wrapper; $`2{,}860{,}480`$ B for reordered $`R=16`$ runs configured with $`J=32`$), and $`1{,}531{,}200`$ B ($`R=0`$) / $`1{,}485{,}632`$ B ($`R=16`$) at $`W=128`$, $`S=1408`$ B [46, 36]. At $`W=128`$, $`S=1408`$ B on one AVX-512+GFNI core, in-order 5% uniform-loss decode goodput reaches $`8.3031\,\mathrm{GB/s}`$ ($`4.9851\,\mathrm{GB/s}`$ at $`R=16`$), while the configured 99% pre-tail independent-loss stress row ($`U=W`$, delivering the final 16 sources cleanly so whole-pass loss is at most $`96.875\%`$ warm and $`93.75\%`$ cold at $`W=128`$, with catch-up repairs emitted upon each accumulated loss) sustains $`2.1750\,\mathrm{GB/s}`$ on one core and $`17.4896\,\mathrm{GB/s}`$ across eight warm cores ($`4.8879\,\mathrm{GB/s}`$ across eight `Cold_SFU_32x` cores).

**Table 5:** Certified M2-DEC measurements at $`W=1024`$, $`S=1408`$ B, one
AVX-512+GFNI core. The last two columns report median API call times.

| Loss (%) | Reorder | Decode (GB/s) | Add source (ns) | Add repair (ns) |
| :--- | :--- | :--- | :--- | :--- |
| 5 | 0 | 6.3589 | 30 | 1873 |
| 5 | 16 | 4.0059 | 80 | 2644 |
| 10 | 0 | 4.5945 | 30 | 1632 |
| 10 | 16 | 2.7960 | 110 | 2284 |
| 15 | 0 | 3.6989 | 30 | 1352 |
| 15 | 16 | 2.2697 | 131 | 1892 |
| 25 | 0 | 2.8485 | 30 | 1031 |
| 25 | 16 | 1.6399 | 211 | 1613 |

The measurement harness divides total timed source payload bytes ($`4W`$ sources per warm pass, $`W+128`$ per stream per cold pass, using synchronized per-pass max worker time for multi-threaded rows) by accumulated decoder-call time. In the ordinary-loss branch ($`5\%`$–$`25\%`$), it pairs nominal repair cadence with an inline catch-up repair whenever four losses accumulate since the preceding emission plus a trailing repair flush, whereas the configured 99% high-loss branch ($`U=W`$, guaranteed clean final 16 sources) emits catch-up repairs upon each accumulated loss [46, 44]. These results describe controlled decoder workloads rather than end-to-end recovery deadlines.

### 5.3. Downstream Applications

A receiver can maintain playout progress across successive repairs without repeatedly reconstructing all previous elimination work. Caching particularly benefits a continuous media stream in which only a small fraction of the source window changes between repairs.

An SFU can assign separate bounded workspaces to independent rooms. Ingress decoding can restore missing sources before packet selection and downstream re-encoding. The receiver's reorder setting can be matched to the application's packet latency tolerance. Sizing the delivery queue and promptly consuming recovered packets are necessary to sustain admission during a burst.

### 5.4. Proved Theorems and Machine-Checked Formalizations

**Proposition 5.1 (Incremental RREF invariant).** Assume a consistent retained system in reduced row-echelon form. After inserting a consistent equation by the reduction, normalization and back-elimination operations of Section 5.1, the resulting equations have the same solution set as the old system intersected with the new equation. A nonzero reduced coefficient row increases rank by one before solved-variable removal.

*Proof.* Adding a scalar multiple of another equation and scaling by a nonzero element are invertible row operations. Reduction eliminates existing pivot coordinates from the candidate. A remaining nonzero row is independent of the retained row space. Its normalization, followed by elimination of its pivot from the retained rows, leaves every pivot column a unit column. Substitution of a uniquely solved variable preserves the remaining solution set. ∎

**Theorem 5.2 (Existential expiration projection).** Let $`A x=b`$ be consistent, and expire a variable $`x_s`$. If some row $`p`$ has $`a_{p,s}\ne0`$, perform

```math
R_i\mathrel{\gets}R_i+
\frac{a_{i,s}}{a_{p,s}}R_p\qquad(i\ne p) \tag{26}
```

over the binary extension field. Delete row $`p`$ and column $`s`$. The remaining system describes exactly the projection of the original solution set onto the retained coordinates.

*Proof.* All transformed rows except $`p`$ have zero coefficient in column $`s`$. An original solution restricts to a solution of the retained equations. Conversely, any solution of those equations extends to a solution of row $`p`$ by choosing

```math
x_s=a_{p,s}^{-1}\left(b_p+
\sum_{j\ne s}a_{p,j}x_j\right).
```

Inverting the row operations recovers a solution of the original system. If the column was already zero, deletion of the column alone performs the projection. ∎

**Proportional-row reuse.** Suppose a retained equation is $`x_i+\lambda z=b_i`$, where $`z`$ denotes a linear combination of free variables, and a reduced candidate is $`z=b`$. Substitution determines $`x_i=b_i+\lambda b`$ and releases its former pivot position. The candidate can occupy that position without increasing retained row count. This is the algebraic mechanism underlying the capacity-preserving path.

The archived regression suites (`b1f85771` [41]) include the 257-source closing case at the 256-row cap (`test_serval_v2_stream.cpp`) and the lag-64 admission / lag-65 expiration boundary fixtures (`test_serval_r4_fixed_window_fixtures.cpp`), while the unified suite (`tests/test_stream.cpp` [40]) verifies a 257-source contiguous burst under $`U=512`$. The M2-DEC state machine and SIMD routines are outside the Lean theorem inventory. The matrix-pencil results in Section 7.4 concern a separate block construction.

### 5.5. Broad Parametric and Hardware Generalizations

The RREF and projection results apply to arbitrary fields. Over odd characteristic, elimination uses subtraction. A receiver can use a different pivot ordering, sparse adjacency records, dense bitmaps, blocked elimination or a variable-size cache, provided that each committed change preserves the represented constraints.

An FPGA implementation can store pivot metadata in small on-chip memories and RHS strips in independent banks. A SmartNIC may keep the common small-rank state on the device and transfer larger components to host memory. A GPU can execute batched row updates over independent streams. On a media DSP, a bounded pivot cache and predetermined scratch schedule can be paired with a playout clock. The implementation must distinguish an input rejected before consumption from a committed equation whose solutions await delivery.

## 6. [INV-S4] Unpadded Variable-Length Planar Multi-Tier Unequal Error Protection, Nested EGS Equations, Self-Reciprocal RS Cohorts, and Incremental H-First Schur Decoding

### 6.1. The Innovation

The `STREAM_UEP` wire profile, numerical value 101, combines variable-length source representation with explicit priority support. Its public maximum packet size $`S_{\max}`$ lies in $`[1,16383]`$. An actual source may have length $`0\le\ell_s\le S_{\max}`$. The one-byte tier is

```math
\tau_s=
\begin{cases}
0&\text{HIGH,}\\
1&\text{MID,}\\
2&\text{LOW.}
\end{cases}
```

When `enable_priority != 0`, the unified configuration resolves defaults to

```math
W=128,\quad S_{\max}=1408,\quad U=64,\quad V=128,\quad
J=32,\quad Q=0
```

($`1\le U\le 256`$, $`V=\min(\max(2U,128),512)`$, $`0\le J,Q\le 64`$), automatically selecting normalized $`F_8`$ Cauchy (with lossless $`F_8\leftrightarrow F_{32}`$ overflow/tail promotion) whenever $`16\le W\le 240`$ and $`W+2Q\le 240`$, and paired $`F_{16}`$ Cauchy whenever $`W \gt 240`$ or $`W+2Q \gt 240`$ ($`16\le W\le 256`$) [34, 37, 38].

**Planar framing and watermarks.** Use a logical length $`L_s=1+\ell_s`$, including the tier. The protected byte string is

```math
B_s=\operatorname{LE}_{16}(L_s)\Vert[\tau_s]\Vert D_s,\qquad
|B_s|=3+\ell_s. \tag{27}
```

For $`u=1,2,4`$ byte planes, corresponding to $`F_8,F_{16},F_{32}`$, distribute successive groups of $`u`$ logical bytes across the planes. The $`F_{32}`$ physical order is $`(p_0,p_2,p_1,p_3)`$. For example, the first quadruple consists of the low length byte, high length byte, tier and first payload byte, with the last value zero for an empty source.

For support $`S_r\ne\varnothing`$ the transmitted per-plane watermark and exact repair size are

```math
q_{\mathrm{wire}}=\max_{s\in S_r}\left\lceil\frac{2+L_s}{u}\right\rceil,
\qquad B_{\mathrm{repair}}=20+uq_{\mathrm{wire}} \tag{28}
```

(extending the archived 16-byte pre-unification header formula $`16+uq_{\mathrm{wire}}`$ by four `ord31` bytes). Let $`P`$ be the aligned physical plane stride. The internal vectorized watermark is

```math
q_{\mathrm{simd}}=\min\left(P,\;64\left\lceil\frac{q_{\mathrm{wire}}}{64}\right\rceil\right).
```

The packer writes directly into the ring's planar destination. It clears incomplete symbols and the dirty tail up to the maximum of the previous and new SIMD watermarks. There is no intermediate maximum-MTU padded source object. The caller's payload bytes are copied into retained state, and the wider-field emission paths copy active planar prefixes into the wire buffer. The direct packing optimization eliminates an intermediate staging copy.

A repair contains only its active per-plane prefixes. Algebraic zero extension of shorter sources and final-symbol rounding remain necessary. For $`u=1`$, an empty HIGH source is the three-byte string `01 00 00`.

**Nested expanding-generator-submatrix equations.** For a selected span $`w_r`$, let $`I_r=[E-w_r,E)`$ and define

```math
I_r^{\mathrm{H}}=\{s\in I_r:\tau_s=0\},\qquad
I_r^{\mathrm{H}\mathrm{M}}=\{s\in I_r:\tau_s\le1\}.
```

Then $`I_r^{\mathrm{H}}\subseteq I_r^{\mathrm{H}\mathrm{M}}\subseteq I_r`$. The expanding-generator-submatrix (EGS) construction selects an actual support $`S_r`$ and emits

```math
P_r=\bigoplus_{s\in S_r}c_{r,s}B_s. \tag{29}
```

The descriptor transmitted in the header determines membership, including any truncation.

In the public C99/C++20 API, callers pass no packed repair ordinal; instead, `serval_encoder_emit_repair` accepts the 12-byte `serval_request_t` directive containing `scope` (`SERVAL_NORMAL` $`=0`$, `SERVAL_HIGH_ONLY` $`=1`$, `SERVAL_HIGH_MED` $`=2`$, `SERVAL_ALL` $`=3`$, `SERVAL_TAIL` $`=4`$), an optional causal `span` ($`0 \lt`$ `span` $`\lt W`$ shortens the candidate window), and an optional raw-payload ceiling $`B_{\mathrm{cap}} =`$ `max_source_bytes` (disabled when $`B_{\mathrm{cap}} = 0`$, and otherwise filtering eligible slots by raw payload byte length $`\ell_s\le\min(B_{\mathrm{cap}},S_{\max})`$). When `scope == SERVAL_NORMAL`, sticky `tail_mode` is inactive, and the endpoint-wide 15-bit byte-field bitmap `endpoint_gf8_used` has not yet reached $`\mathtt{0x7FFF}`$, the unified UEP scheduler rotates requested coverage across HIGH, HIGH+MID, and Full according to `sched_turn` $`\bmod 3`$ (advancing `sched_turn` only on a successful `SERVAL_NORMAL` emission). Once `endpoint_gf8_used` reaches $`\mathtt{0x7FFF}`$ on an $`F_8`$ session, `SERVAL_NORMAL` overrides the rotation to force Full coverage (`req_tier` $`=2`$) and promotes to $`\mathtt{0xA0}`$-tagged $`F_{32}`$ even without a prior `SERVAL_TAIL` request. Explicit tier requests (`SERVAL_HIGH_ONLY`, `SERVAL_HIGH_MED`, `SERVAL_ALL`) preserve their requested tier (including across $`\mathtt{0xA0}`$ promotion) without advancing `sched_turn`, while `SERVAL_TAIL` covers all tiers and latches `tail_mode = true` until the next `add_source`. Tier fallback (`HIGH` $`\to`$ `HIGH+MID` $`\to`$ `Full`) is enabled exclusively for `SERVAL_NORMAL`; if an explicit tier request finds no eligible source packets, the encoder returns public status `SERVAL_EMPTY` ($`1`$, mapped from internal `SERVAL_STATUS_NEED_MORE_PACKETS`). Header scope bits distinguish explicit all-HIGH equations from non-HIGH or fallback equations.

**Internal packed ordinal representation.** Internally, `uep_make_repair_ord` (defined in `src/internal/v2_stream/uep_stream.hpp` and called in `uep_stream.cpp`, whereas the archived C99 header `b1f85771:include/serval/serval_c.h` exported `serval_stream_v2_pack_uep_repair_ord`) packs the 31-bit ordinal into bits 0–30; `uep_stream.cpp` ORs bit 59 (`kUepOrdForceGf32Tail`, forcing $`\mathtt{0xA0}`$-tagged $`F_{32}`$ promotion) separately, requires bit 31 and bits 60–63 to be zero (mask $`\mathtt{0xF000000080000000}`$), and places a three-bit internal directive in bits 56–58 (for directives 5–7, bits 48–55 carry `custom_span` and bits 32–47 carry an internal per-plane $`q_{\mathrm{wire}}`$ cap, set to zero when the public wrapper filters by raw `max_source_bytes` out-of-band; bits 32–55 must be zero for directives 0–4; under internal directive 0, internal law 11 rotates by $`r\bmod 3`$ while other internal laws alternate HIGH and Full by $`r\bmod 2`$):

| Internal directive | Requested support |
| :--- | :--- |
| 0 | Internal law-default cadence |
| 1 | HIGH only |
| 2 | HIGH and MID |
| 3 | Full window |
| 4 | Latest contiguous HIGH run |
| 5, 6, 7 | Respectively HIGH, HIGH and MID, or Full with optional `custom_span` and internal per-plane $`q_{\mathrm{wire}}`$ cap |

**Four disclosed generator families (active unified laws vs. archived SR cohorts).** In the committed unified runtime (`v2_primitives.hpp`), the active internal UEP law constants are $`10,11,12,13,15`$, with public sessions dispatching law 12 ($`W+2Q\le 240`$, promoting to $`F_{32}`$ on overflow or tail) or law 13 ($`W+2Q \gt 240`$). Law 14 (self-reciprocal cyclic RS cohorts) is an archived historical embodiment preserved on `archive/serval-v1` (`b1f85771`). Together these span four algebraic generator families:

1. **Paired $`F_{32}`$ Cauchy (internal laws 10, 11, and 15; active promoted overflow/tail law).** Use $`b=32`$ in the coordinate construction (31) below.
2. **Paired $`F_{16}`$ Cauchy (internal law 13; active wide-window UEP law).** Use $`b=16`$ in the same construction whenever $`W \gt 240`$ or $`W+2Q \gt 240`$.
3. **Normalized $`F_8`$ Cauchy (internal law 12; active default UEP law for $`W+2Q\le 240`$).** Let $`i=r_{31}\in\{0,\dots,14\}`$ on the unified wire ($`r_{31} \lt 15`$ enforced on receipt; modulo-15 reduction applied only in archived internal callers) and $`j=s\bmod 240`$. The coefficient is

```math
c_{i,j}=\frac{240\oplus j}{(240+i)\oplus j}. \tag{30}
```

Here the integer labels are interpreted as byte-field elements. For $`i=0`$, all coefficients equal one and the repair requires only XOR.
4. **Self-reciprocal cyclic RS cohorts (historical law 14, preserved at `b1f85771`).** In the archived pre-unification API (which exposed `opts.attempt`, absent from unified `serval_options_t`), setting `opts.attempt == 6` selected six parities (SR6) and otherwise four (SR4). The disclosed generators and paired-vector recurrences are given below.

For the first two families set $`\widetilde r=r\bmod2^{b-1}`$ and $`y_s=s\bmod2^{b-1}`$. The unsigned integer construction of the paired repair label is

```math
\begin{aligned}
p_b&=\left(a_b\left\lfloor\widetilde r/2\right\rfloor+
                 \eta_b\right)\bmod2^{b-2},\\
x_r&=2^{b-1}+2p_b+(\widetilde r\bmod2),&
c_{r,s}&=(x_r\oplus y_s)^{-1}.
\end{aligned} \tag{31}
```

The multipliers are $`a_{32}=\mathtt{0x2C957F2D}`$ and $`a_{16}=\mathtt{0x2F2D}`$. For the 64-bit session epoch $`e`$, form

```math
\begin{aligned}
z_b&=\big(e\cdot\mathtt{0x9E3779B97F4A7C15}\bmod2^{64}\big)\oplus k_b,\\
\eta_b&=\big(z_b\oplus(z_b\mathbin{\gg}b)\big)\bmod2^{b-2},\\
k_{32}&=\mathtt{0x14057B7EF767814F},&
k_{16}&=\mathtt{0x2545F4914F6CDD1D}.
\end{aligned}
```

The odd multiplier permutes the $`2^{b-2}`$ pair indices and $`x_{2k+1}=x_{2k}\oplus1`$ within the ordinal domain. The source and repair labels occupy opposite half-spaces. The $`F_{16}`$ coordinate period is $`32768`$. The $`F_{32}`$ construction uses all $`2^{31}`$ available ordinals.

**Reciprocal generators and paired-vector recurrence.** Centering the roots of a cyclic Reed–Solomon generator symmetrically around $`\alpha^{127}`$ and $`\alpha^{128}`$ produces a palindromic (self-reciprocal) polynomial whose mirrored coefficients permit reuse of intermediate products, requiring two distinct nontrivial constant products per source byte for SR4 and three for SR6 while supporting paired-vector SIMD recurrence scheduling (Equations (32)–(34)). In $`F_8`$ with $`\alpha=\mathtt{0x02}`$ define

```math
\begin{aligned}
g_4(X)
&=\prod_{k=126}^{129}(X+\alpha^k)\\
&=X^4+\mathtt{0x38}X^3+\mathtt{0xCF}X^2+\mathtt{0x38}X+1,\\
g_6(X)
&=\prod_{k=125}^{130}(X+\alpha^k)\\
&=X^6+\mathtt{0x25}X^5+\mathtt{0x6C}X^4+\mathtt{0x8E}X^3\\
&\quad+\mathtt{0x6C}X^2+\mathtt{0x25}X+1.
\end{aligned} \tag{32}
```

The roots occur in inverse pairs because $`\alpha^{255}=1`$. Consequently $`X^mg_m(X^{-1})=g_m(X)`$.

Initialize the $`m`$ parity vectors to zero and process active packets from oldest to newest. For SR4, let $`f=R_3+B_s`$ and compute

```math
\begin{aligned}
a&=\mathtt{0x38}f,& b&=\mathtt{0xCF}f,\\
R'_3&=R_2+a,& R'_2&=R_1+b,\\
R'_1&=R_0+a,& R'_0&=f.
\end{aligned} \tag{33}
```

For SR6, let $`f=R_5+B_s`$ and compute

```math
\begin{aligned}
a&=\mathtt{0x25}f,& b&=\mathtt{0x6C}f,& c&=\mathtt{0x8E}f,\\
R'_5&=R_4+a,& R'_4&=R_3+b,& R'_3&=R_2+c,\\
R'_2&=R_1+b,& R'_1&=R_0+a,& R'_0&=f.
\end{aligned} \tag{34}
```

All additions in (33) and (34) are XORs. Each distinct tap product serves both mirror positions when the positions differ. The encoder can rotate register names in successive steps and update independent packet strips in parallel.

For a cohort of $`n`$ active sources and zero-based active position $`i`$, the decoder uses $`d=n-1-i`$ and

```math
c_{j,d}=[X^j]\big(X^{m+d}\bmod g_m(X)\big),
\qquad j=r\bmod m. \tag{35}
```

The implementation precomputes these remainder columns for $`0\le d \lt 240`$ and caches the cohort's parity outputs.

In the active unified $`F_8`$ encoder, a 15-bit endpoint-wide bitmap `endpoint_gf8_used` ($`\mathtt{0x7FFF}`$) shares a single budget of 15 byte-field row labels $`0\ldots 14`$ across all support selections at the current endpoint $`E`$ (preferring XOR-only row $`0`$ on multi-tier emissions and reserving rows $`1\ldots 14`$ until needed); once all 15 $`F_8`$ labels at endpoint $`E`$ are consumed, upon any `SERVAL_TAIL` request, or if an internal caller reuses an already consumed row label within the matching support context (`gf8_used_rows_mask`), the encoder automatically promotes emissions to $`\mathtt{0xA0}`$-tagged $`F_{32}`$ Cauchy rows rather than failing. (In the archived pre-promotion byte-field implementation at `b1f85771`, the sender tracked used row labels modulo 15 or modulo $`m\in\{4,6\}`$ within the most recent matching support context and returned `SERVAL_STATUS_CAPACITY_EXCEEDED` immediately on any row-label reuse within that context, including before all 15 normalized-Cauchy or four/six SR cohort labels had been consumed.)

**Twenty-byte self-describing UEP wire header.** Table 6 specifies the serialized 20-byte UEP wire header in unified Serval (extending the 16-byte descriptor-plus-CRC prefix with the explicit 31-bit little-endian repair ordinal at bytes 16–19 so `serval_decoder_add_repair` requires only the frame buffer and causal window endpoint `frame.end`).

**Table 6:** Unified 20-byte UEP repair header. Multi-byte fields are little-endian.

| Bytes | Field | Definition |
| :--- | :--- | :--- |
| 0 | `hdr_mode` | High nibble $`\mathtt{0xA0}`$ for $`F_{32}`$ (including promoted tail/overflow), $`\mathtt{0xB0}`$ for normalized $`F_8`$ Cauchy, or $`\mathtt{0xC0}`$ for $`F_{16}`$ Cauchy ($`\mathtt{0xD0}`$ reserved in historical SR studies). Bits 0–1 select the support descriptor. Exactly one of bits 2 and 3 must be set. |
| 1 | `epoch8` | Low byte of the session epoch |
| 2–3 | `q_wire` | Active field-element count per transmitted plane |
| 4–5 | `win_span` | Causal span from 1 to $`W`$ |
| 6–13 | `mask_or_runs` | Eight-byte support description |
| 14–15 | `crc16` | CRC-16/CCITT-FALSE over bytes 0–13 and session context |
| 16–19 | `ord31` | Little-endian 31-bit repair ordinal (bit 31 must be 0; valid wire ranges `ord31` $`\lt 15`$ for $`\mathtt{0xB0}`$ $`F_8`$, $`\lt 32768`$ for $`\mathtt{0xC0}`$ $`F_{16}`$, and $`\lt 2^{31}`$ for $`\mathtt{0xA0}`$ $`F_{32}`$) |

Bit 2 ($`\mathtt{0x04}`$) specifies an explicit all-HIGH support. Bit 3 ($`\mathtt{0x08}`$) specifies a non-HIGH or fallback scope. Bits 0–1 encode the exact two-bit support descriptor codepoints below, with offsets relative to the oldest position in the span:

| Code | Descriptor | Semantics |
| :--- | :--- | :--- |
| `0x00` | `All` | Zero `mask_or_runs` field; includes every position in the span. |
| `0x01` | `Mask64` | Nonempty 64-bit membership bitmap for spans at most 64, with unused high bits clear. |
| `0x02` | `Runs4` | Up to four ordered, separated $`(\mathrm{offset8},\mathrm{length8})`$ runs; unused pairs are zero. |
| `0x03` | `AnchorMask48` | Offset byte, span byte in $`[1,48]`$, and 48-bit little-endian bitmap with both endpoint bits set, unused high bits clear, and interval within the window. |

For nontrivial supports wider than 64 positions, the encoder uses up to four runs when possible. A larger number of runs can be represented by the anchored bitmap when their occupied span fits. If the complete support exceeds both representations, the encoder compares the last four runs with the eligible positions in the most recent 48-slot region ending at the last eligible position. It chooses the larger represented set, favoring the bitmap on a tie. Protection decisions must use the resulting encoded support.

The CRC uses polynomial $`\mathtt{0x1021}`$, initial value $`\mathtt{0xFFFF}`$, the nonreflected left-shift recurrence and no final XOR. In the unified 20-byte wire format, it digests a 34-byte transcript ($`14+4+8+8=34`$ B) consisting of header bytes 0–13 followed by the 20-byte context string

```math
\operatorname{LE}_{32}(r_{31})\Vert \operatorname{LE}_{64}(e)\Vert \operatorname{LE}_{64}(E-1), \tag{36}
```

where $`r_{31}\in[0,2^{31})`$ is `ord31`, $`e`$ is the 64-bit session epoch, and $`E-1 = \texttt{frame.end}-1`$ is the newest ingested source sequence at the exclusive causal repair endpoint $`E`$ regardless of whether sequence $`E-1`$ belongs to the selected sparse support $`S_r`$ (whereas the archived pre-unification 16-byte internal header hashed $`\operatorname{LE}_{32}(\mathrm{law}_{\mathrm{eff}})\Vert\operatorname{LE}_{64}(e)\Vert\operatorname{LE}_{64}(r_{31})\Vert\operatorname{LE}_{64}(E-1)`$). The CRC checks for accidental corruption of the 14-byte header prefix and 20-byte session context (encoded support, repair ordinal, epoch, and causal endpoint) before any decoder state mutation or field promotion occurs; it covers header metadata rather than the coded payload body and provides no cryptographic origin authentication.

**Reproducible wire example.** Take $`W=128`$, normalized $`F_8`$ Cauchy ($`W\le 240`$), epoch $`\mathtt{0x42}`$, and 80 ingested sources ($`0\ldots 79`$, newest sequence $`E-1=79`$), where sequences $`40,42,44,46,48`$ have priority `SERVAL_HIGH` and 2-byte payload $`[s,\mathtt{0xA5}]`$, while all other packets have lower priority. The active span is 80, the anchored offset is 40, the bitmap span is 9, and the 48-bit bitmap is $`\mathtt{0x0155}`$, with $`q_{\mathrm{wire}}=5`$. For row label $`r_{31}=0`$ (the all-one XOR row), (36) yields CRC $`\mathtt{0x9834}`$ and the 25-byte packet

> b7 42 05 00 50 00 28 09 55 01 00 00 00 00 34 98 00 00 00 00  
> 03 00 00 30 a5

whose 5-byte body stores logical length 3, tier zero, and the XORed payload bytes $`\mathtt{0x30},\mathtt{0xA5}`$. Calling `serval_encoder_emit_repair` with `scope = SERVAL_HIGH_ONLY` selects Cauchy row $`r_{31}=1`$ (CRC $`\mathtt{0xAD87}`$), emitting `... 87 ad 01 00 00 00 45 00 00 bc 17`.

**Two-stage H-first Schur decoding.** The decoder retains a bounded rectangular tableau, row-support masks, virtual pivot assignments and per-row physical watermarks. It first removes known sources and reduces against existing pivots. An all-known repair can either exit immediately as `SERVAL_DEPENDENT` or evaluate the full payload residual to reject inconsistent equations before committing frontier advances.

The priority stage separates identified HIGH variables from the other variables. When later HIGH-only information identifies a HIGH variable that leads a mixed row, the decoder can repivot that row on an available non-HIGH variable. Eliminating non-HIGH nuisance columns exposes the available HIGH-only constraints. This gives HIGH recovery priority even when mixed equations arrived first.

For a selected invertible nuisance block $`A_{LL}`$, the reduction is

```math
\begin{aligned}
\begin{pmatrix}A_{LL}&A_{LH}\\A_{HL}&A_{HH}\end{pmatrix}
\begin{pmatrix}X_L\\X_H\end{pmatrix}
&=\begin{pmatrix}Y_L\\Y_H\end{pmatrix},\\
\left(A_{HH}+A_{HL}A_{LL}^{-1}A_{LH}\right)X_H
&=Y_H+A_{HL}A_{LL}^{-1}Y_L.
\end{aligned} \tag{37}
```

The general rectangular procedure uses available nuisance pivots and retains any remaining HIGH-only equations.

Every candidate source must decode to $`1\le L_s\le1+S_{\max}`$, a tier in $`\{0,1,2\}`$ and a zero unused tail.

**Invertible $`F_8\leftrightarrow F_{32}`$ overflow promotion and transactional rollback.** When $`W\le 240`$ and $`W+2Q\le 240`$, the UEP session executes over normalized $`F_8`$ Cauchy (sharing an endpoint-wide budget of 15 byte-field row labels at each endpoint $`E`$), using single-plane byte strides to target L1/L2 cache locality. If an endpoint exhausts its 15 $`F_8`$ rows or receives a `SERVAL_TAIL` request, the encoder automatically emits an $`\mathtt{0xA0}`$-tagged $`F_{32}`$ Cauchy repair of plane width $`q_{32}=\lceil q_{\mathrm{wire}}/4\rceil`$ by packing each 4-byte source quadruple $`(b_0,b_1,b_2,b_3)\in F_8^4`$ into one $`\mathtt{0x11D}`$-tower element

```math
\Phi_{8\to 32}(b_0,b_1,b_2,b_3)
= (b_0 + b_2 u) + (b_1 + b_3 u)v \in F_{32}, \tag{38}
```

matching `gf32_pack4(b0, b2, b1, b3)` in planar order $`(p_0,p_2,p_1,p_3)`$. Upon receiving an $`\mathtt{0xA0}`$ packet that passes 20-byte header and CRC-16 validation, an $`F_8`$ decoder snapshots `pre_promo_ring_qsimd`, `pre_promo_piv_qsimd`, `pre_promo_piv_used`, and `pre_promo_piv_is_xor`, and promotes active ring slots and pivot RHS planes in-place via $`\Phi_{8\to 32}`$. Because $`F_8\subset F_{16}\subset F_{32}`$ acts componentwise on the tower basis $`\{1,u,v,uv\}`$,

```math
\Phi_{8\to 32}(c\cdot B) = c\cdot\Phi_{8\to 32}(B)
\qquad\forall\, c\in F_8,\; B\in F_8^4, \tag{39}
```

so every retained $`F_8`$ pivot row and known-source cancellation remains exact in $`F_{32}`$ without re-solving prior pivots (verified across $`65{,}536`$ deterministic sampled scalar-vector checks covering all 256 byte scalars in `tests/test_algebraic_theorems.cpp` [40]). If the incoming $`F_{32}`$ equation fails detected pre-commit consistency or slot-framing validation, `revert_uep_decoder_gf32_to_gf8` applies $`\Phi_{8\to 32}^{-1}`$ and restores the exact pre-promotion `ring_qsimd` and `piv_qsimd` watermarks bit-for-bit, preventing a rejected pre-commit packet from permanently widening the $`F_8`$ decoder; similarly, `serval_decoder_reset` restores the base $`F_8`$ plane stride and clears promoted planar storage without out-of-bounds watermark scans. Independently conflicting retained pivots can be evicted, expired variables are projected out, and unreferenced slots are reclaimed.

**Chronological wire-budget scheduling.** Let $`M(t_k)`$ denote the cumulative mandatory media bytes released by event $`k`$, and let $`C(t_k)`$ denote cumulative admitted wire bytes. The latter include source traffic, parity, paid NACKs, retransmissions and picture-loss indications (PLIs). At a $`1.25\times`$ budget, require

```math
t_k\ge t_{k-1},\qquad 4C(t_k)\le5M(t_k). \tag{40}
```

An optional transmission costing $`b`$ bytes passes the immediate admission test if $`4(C+b)\le5M`$. The simulation ledger also accounts for any reserved bytes and checks affected chronological prefixes. The reported video protocol charges 16 bytes for each paid RTCP NACK and PLI [47].

Unused allowance can accumulate for a later burst. A transport seeking a short-interval rate ceiling can additionally pace transmissions. Equation (40) supplies a cumulative prefix constraint.

### 6.2. Algorithmic Impact

The transmitted length in (28) is controlled by the largest selected source. Length filtering can exclude a large source from a short-data repair. Priority filtering can reduce both the number of participating sources and the transmitted watermark. For normalized Cauchy, row zero uses no field products. SR4 and SR6 need respectively two and three distinct nontrivial constant products per source byte.

In the archived SR kernel study (`b1f85771`), the AVX-512+GFNI SR4 kernel processes four vectors, or 256 bytes, per main strip, SR6 processes two vectors (128 bytes), and the AVX2+GFNI counterparts process 64 and 32 bytes respectively. The kernel transposes the usual loop order so that several parity vectors remain in registers throughout the source traversal. The UEP header documents a below-4-KiB stack-frame design and zero hot-path heap allocations [38].

**Table 7:** Single-core warm-cache priority and general measurements at
$`W=128`$, reorder $`J=16`$ on AVX-512+GFNI (Priority $`F_8`$:
`max_packet_bytes` 1200 B, $`U=32`$, $`Q=0`$; Priority $`F_{16}`$:
1200 B, $`U=32`$, $`Q=64`$; General R4, both rows: fixed-size 1204 B,
$`U=64`$, $`Q=16`$, differing only in $`857.08`$ B VBR media vs. 1204 B
coded-slot throughput denominator). Top four rows report certified
unified medians (means in parentheses) and public caller workspaces;
bottom three rows report archived `dd8aced3c216` internal
sub-arena means.

| Engine / law | Encode (GB/s) | Decode (GB/s) | Encoder B | Decoder B |
| :--- | :--- | :--- | :--- | :--- |
| Priority $`F_8`$ normalized (unified) | 13.61 (13.52) | 3.14 (3.10) | 162816 | 410816 |
| Priority $`F_{16}`$ Cauchy (unified) | 12.04 (12.04) | 2.96 (2.92) | 169728 | 410816 |
| General R4 VBR media (unified) | 3.18 (3.18) | 4.19 (4.12) | 210944 | 503936 |
| General R4 1204-B slot (unified) | 4.44 (4.45) | 5.65 (5.58) | 210944 | 503936 |
| SR4 cohort (archived `dd8aced3c216`) | 12.2271 | 2.57438 | 166720 | 392064 |
| SR6 16+6 cohort (archived `dd8aced3c216`) | 7.49813 | 1.95143 | 169152 | 392064 |
| $`F_{32}`$ EGS (archived `dd8aced3c216`) | 5.89928 | 2.20379 | 170112 | 410624 |

All unified rows and non-SR6 archived rows in Table 7 use 24 source packets and four repairs with three source drops per cohort ($`2.39\,\mathrm{GB/s}`$ median / $`2.41\,\mathrm{GB/s}`$ mean single-core warm SFU relay for unified Priority $`F_8`$, and $`12.65\,\mathrm{GB/s}`$ mean / $`12.69\,\mathrm{GB/s}`$ median single-core warm Priority $`F_8`$ encode in the companion multi-stream scaling suite). The archived 16-source SR6 cohort (six repairs, four drops) averages $`970`$ B original media payload versus $`857.08`$ B across the 24-source cohorts (its separate matched 24-source encoder row at `dd8aced3c216` reported $`11.2687\,\mathrm{GB/s}`$). Decode and relay rows check recovered packets byte-for-byte ($`4{,}032`$ verified packets on unified SIMD single-core decode and relay rows, $`2{,}016`$ on unified scalar single-core rows, and $`5{,}376`$ on archived SR6 decode and relay rows), whereas encode-only rows time the sender and record zero verified-packet counts [48]. In the unified `serval_*` runtime at $`W=128`$ ($`J=32`$, $`Q=0`$), total public workspaces returned by `serval_encoder_workspace_bytes` and `serval_decoder_workspace_bytes` reserve headroom for lossless $`F_8\to F_{32}`$ promotion (including the 192-byte unified wrapper): at $`S_{\max}=1200`$ B, $`162{,}816`$ B encoder and $`470{,}720`$ B decoder for default $`U=64`$ ($`410{,}816`$ B decoder for $`U=32`$); at $`S_{\max}=1408`$ B, $`196{,}096`$ B encoder and $`553{,}152`$ B decoder for $`U=64`$ ($`485{,}056`$ B decoder for $`U=32`$). These distinctions prevent treating different cohort sizes and operations as interchangeable measurements.

### 6.3. Downstream Applications

A WebRTC sender can classify reference-picture fragments, decoder configuration and base-layer data as HIGH. Temporal references can be assigned MID, with disposable enhancements assigned LOW. An SFU can use the same classification at each outbound protection boundary. The classification is supplied by the application and can be adapted to scalable video coding, AV1 or H.265 dependency structures.

This organization is useful when a burst exceeds the rank available for complete reconstruction but leaves adequate information to recover the reference layer. A packet-level regression at $`W=128`$ uses eight isolated HIGH positions from 40 through 68 in steps of four. It loses HIGH packets 56 and 64 together with eight LOW packets. A Full repair arrives first, followed by two HIGH-only equations. The archived regression in `tests/test_serval_v2_stream.cpp` (`b1f85771` [41]) verifies that both HIGH packets are delivered while the eight LOW erasures remain unresolved.

The 1080p60 simulation summarized in Section 8 measures the effects on playback. It provides evidence for specific scheduling, channel and dependency configurations. The profile itself does not guarantee a particular freeze duration or codec-specific quality level.

### 6.4. Proved Theorems and Machine-Checked Formalizations

**Proposition 6.1 (Full-support Cauchy and normalized-Cauchy rank).** For a common support with distinct source labels and distinct repair labels, every square minor of either paired Cauchy law or the normalized byte-field law is nonsingular.

*Proof.* The paired coordinate permutation places all repair labels in the upper half-space, disjoint from the source labels. Equation (9) applies. In (30) each column is multiplied by the nonzero factor $`240\oplus j`$. The determinant changes by their nonzero product. ∎

**Theorem 6.2 (Self-reciprocal systematic cohort).** For $`m\in\{4,6\}`$, the generator in (32) is self-reciprocal. Equations (33) and (34) compute the systematic remainder of the chronological source polynomial multiplied by $`X^m`$. For an active cohort of $`n\le240`$ source positions, any $`m`$ or fewer erasures among its $`n+m`$ systematic and parity positions are uniquely correctable from the remaining positions.

*Proof.* Negation of the consecutive root exponents modulo 255 permutes each root set. Their product equals one, proving reciprocity. Writing the current remainder as $`R(X)`$, each chronological byte updates it to

```math
\big(XR(X)+B_sX^m\big)\bmod g_m(X).
```

The coefficient of $`X^m`$ before reduction is $`R_{m-1}+B_s`$. Eliminating this term with the monic generator gives precisely the stated recurrences and the impulse columns (35).

Each resulting codeword vanishes at $`m`$ consecutive powers of $`\alpha`$. If a nonzero difference of two valid codewords occupied $`k\le m`$ positions, evaluating it at the first $`k`$ such powers would give a homogeneous system consisting of a Vandermonde matrix on the distinct position labels, multiplied by nonzero diagonal factors. The labels are distinct because $`n+m\le246 \lt 255`$. The system has only the zero solution, a contradiction. ∎

The archived matrix checks report zero singular minors among 20474 tested minors for normalized $`24+4`$ and SR4 $`24+4`$, 74612 for SR6 $`16+6`$, and 593774 for SR6 $`24+6`$ [49]. These finite checks concern the indicated full-support cohorts.

**Theorem 6.3 (Early HIGH identifiability).** Consider a consistent system $`A_LX_L+A_HX_H=Y`$ over a field. All HIGH variables are uniquely determined if and only if

```math
\operatorname{rank}[\,A_L\;\;A_H\,]-\operatorname{rank} A_L=\dim X_H. \tag{41}
```

In particular, a full-column-rank collection of HIGH-only equations suffices even if the complete system has a nontrivial nullspace.

*Proof.* Project the observation space onto its quotient by $`\operatorname{im}A_L`$. The induced map of $`X_H`$ into that quotient has rank equal to the left side of (41). Its kernel consists exactly of HIGH-valued differences that can be compensated by a change of nuisance variables. Uniqueness is equivalent to triviality of this kernel. Row elimination produces a basis of the quotient constraints, giving (37) when a square nuisance pivot block is selected. ∎

**Proposition 6.4 (Cumulative budget invariant).** If mandatory releases and optional admissions preserve (40) in chronological order, induction on the event index gives the cap at every prefix. No optional event can use a future source release to justify its current cost.

*Proof.* At the empty prefix both counters vanish. At a mandatory release, update both counters using the actual released media and source wire bytes. At an optional event, increase only the wire counter and perform the admission test. Each accepted update preserves the inequality. A rejected update leaves the counters unchanged. ∎

Different support masks can create a staircase matrix with zeroed entries. The full-support MDS proof does not apply to every such matrix. The appropriate general test is rank or the HIGH-specific condition (41). The UEP generator, header, decoder and wire-budget scheduler have no dedicated Lean declarations in the 31-theorem package.

### 6.5. Broad Parametric and Hardware Generalizations

For $`T`$ ordered tiers, form the nested supports $`S^{(j)}=\{s:\tau_s\le j\}`$, $`0\le j \lt T`$. A scheduler can choose coverage according to packet deadlines, dependency graphs, current losses and available budget. A decoder can repeat the quotient-space construction from the lowest-priority nuisance space toward the highest-priority target. More general overlapping support families require their actual incidence matrices to be checked.

The length prefix, maximum length, number of planes, descriptor capacity, ordinal width and integrity field are parameters. A different RS design can select inverse-closed root sets in $`\mathrm{GF}(q)^\times`$. For a monic reciprocal polynomial with symmetric taps, mirror coefficient products can be shared. In odd characteristic the feedback and remainder operations must use the appropriate signs.

A GPU can process large sets of independent cohorts using register tiles. An FPGA or ASIC can implement one feedback multiplier per distinct tap and distribute the output to both mirror positions. An SFU SmartNIC can combine descriptor construction, byte accounting, CRC calculation and parity emission. A media DSP can maintain length watermarks adjacent to codec packet buffers. These variants require their own interoperability profiles when they change serialized fields or coefficient laws.

## 7. [INV-S5] Shifted-Cauchy Trace-Mismatch Tiny-Packet Burst MDS Codecs over Binary Extension Fields of Degrees 32 and 64

### 7.1. The Innovation

Shipped unified `T32` ($`1\le W\le 128`$, $`1\le S_{\max}\le 64`$ B, internal coded body fixed at 64 B) and the archived experimental `T64` construction (preserved at `b1f85771`) protect variable-length payloads of 0–64 bytes with an exact 67-byte repair. In unified Serval (`v2_primitives.hpp`), internal profile IDs are `R4` $`=2`$, `T32` $`=3`$, and `UEP` $`=101`$ (whereas the archived pre-unification header assigned ID $`2`$ to `T32` at $`W\in\{64,128\}`$ and ID $`100`$ to experimental `T64`). Unified `T32` projects source sequence numbers modulo the physical ring width

```math
P_{\mathrm{phys}} = \begin{cases}64,&1\le W\le 64,\\ 128,&65\le W\le 128,\end{cases}
\qquad y_s = s\bmod P_{\mathrm{phys}}
```

(`t32_stream.cpp`), agreeing with $`s\bmod W`$ at $`W\in\{64,128\}`$ while preserving distinctness across arbitrary $`1\le W\le 128`$. Table 8 summarizes both embodiments.

**Table 8:** Tiny-packet coefficient parameters ($`D`$ is the extension
degree of the shift $`T`$ over $`F_8`$).

| Profile | ID | Admitted $`W`$ | Body field | $`D`$ | Shift $`T`$ | $`y_s`$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| T32 (unified) | 3 (hist. 2) | $`1\ldots 128`$ | $`F_{32}`$ | 4 | $`\mathtt{0x80000000}`$ | $`s\bmod P_{\mathrm{phys}}`$ |
| T64 (archived `b1f85771`) | 100 | $`64`$ | $`F_{64}`$ | 8 | $`2^{63}`$ | $`s\bmod128`$ |

The archived T64 source label uses seven bits even though its sender ring uses six. This distinction preserves the algebraic separation needed by the larger staircase construction. The receiver's physical ring index is likewise separate from the source coordinate.

**Variable-length transformation.** For an $`\ell`$-byte source $`D_s`$ define a 64-byte body $`B_s`$ and a binary flag $`f_s`$ by

```math
(B_s,f_s)=
\begin{cases}
(D_s,1),&\ell=64,\\
(D_s\Vert[\mathtt{0x01}]\Vert[\mathtt{0x00}]^{63-\ell},0),
   &0\le\ell<64.
\end{cases} \tag{42}
```

A decoder with $`f_s=1`$ returns all 64 bytes. For $`f_s=0`$ it scans backward through the zero suffix and requires the last nonzero byte to equal $`\mathtt{0x01}`$. Removing that byte and its suffix recovers the original length and payload. This convention permits arbitrary payload contents, including trailing zeros.

T32 interprets the body as sixteen $`F_{32}`$ symbols in four 16-byte planes, in physical order $`(p_0,p_2,p_1,p_3)`$. T64 uses eight $`F_{64}`$ symbols with eight-byte planes in order $`(p_0,p_2,p_1,p_3,p_4,p_6,p_5,p_7)`$.

**Repair and marker equations.** Let $`x_r=r\bmod128`$ and $`z_{r,s}=x_r\oplus y_s`$. Define

```math
\begin{aligned}
C_{r,s}&=(T\oplus z_{r,s})^{-1},\\
B_r^{\mathrm{rep}}&=\bigoplus_{s\in I(E)} C_{r,s}B_s,\\
m_r&=\bigoplus_{s\in I(E)}
      f_s(\mathtt{0x80}\oplus z_{r,s})^{-1}_{F_8}.
\end{aligned} \tag{43}
```

The 128 possible values of $`z_{r,s}`$ permit precomputed body and marker coefficient tables. The high bit of $`\mathtt{0x80}`$ separates marker denominators from the seven-bit label subspace.

**Table 9:** Complete 67-byte T32 and T64 repair representation.

| Bytes | Size | Content |
| :--- | :--- | :--- |
| 0–1 | 2 | Big-endian word $`\mathtt{0x8000}\mathbin{\mathrm{OR}}((r\bmod128)\mathbin{\ll}8) \mathbin{\mathrm{OR}}(E\bmod256)`$ |
| 2–65 | 64 | Shifted-Cauchy body $`B_r^{\mathrm{rep}}`$ |
| 66 | 1 | Byte-field marker $`m_r`$ |

Byte 0 carries $`\mathtt{0x80}\mathbin{\mathrm{OR}}(r\bmod 128)`$, byte 1 carries $`E\bmod 256`$, bytes 2–65 carry the 64-byte shifted-Cauchy body, and byte 66 carries the 1-byte $`F_8`$ flag marker $`m_r`$ (whose contradiction check rejects length-flag mismatches before output commit). In unified Serval, the receiver obtains the full endpoint $`E`$ from `frame.end` and replaces session-wide 128-repair exhaustion with *continuous endpoint-scoped seven-bit label renewal*: the decoder maintains per-endpoint tags `ep_win_end[ring_cap]` and 128-bit label bitmaps `ep_used[ring_cap]` (alongside a four-entry recent-repair digest ring), permitting up to 128 distinct repairs *at each window endpoint* $`E`$ across successive endpoints within the supported 64-bit sequence and repair-ordinal ranges while rejecting duplicate labels within the retained `ring_cap`-endpoint horizon and four-entry digest ring. When a partial window slide leaves an incoming repair partially older than the active window while its endpoint metadata $`(E, r\bmod 128)`$ remains retained in `ep_used`, the decoder deterministically returns `SERVAL_DUPLICATE` rather than a false `SERVAL_EXPIRED` error on network replays (repairs whose entire window lies strictly past `high_end - ring_cap` return `SERVAL_EXPIRED`).

**Joint decoding.** Each incoming repair supplies one extension-field packet equation and eight binary equations in the flags. The decoder subtracts known bodies and flags, reduces both systems and preflights the consequences before committing. It checks framing consistency and availability of space for pending deliveries and bodies awaiting flags. A candidate whose body is uniquely determined may remain pending until its flag is uniquely determined.

For one unknown and an unmodified coefficient, division by the shifted-Cauchy coefficient becomes

```math
C_{r,s}^{-1}X=(T+z_{r,s})X=TX+z_{r,s}X. \tag{44}
```

The first term is a fixed binary linear map and the second uses a broadcast byte-field scalar. No general extension-field inversion is needed for this normalization.

### 7.2. Algorithmic Impact

Generation is a causal dot product over at most 64 or 128 tiny bodies. Its table index is a seven-bit XOR. The single-unknown solve after known cancellation uses (44) and the marker consistency test, bypassing general tableau insertion. A complete burst-closing solve can commit directly from preflighted buffers, avoiding an intermediate write and deletion of solved RREF rows.

The AVX-512+GFNI implementation realizes the factored single-body scale with three `VGF2P8AFFINEQB` operations for unified `T32` (`v2_stream_tiny_avx512_gfni.cpp`) and four for archived `T64` (preserved at `b1f85771:src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp`). Its dot-product implementation supports vector rearrangement of precomputed twiddles. The documented transpose shapes include $`4\times4`$ on YMM registers and $`8\times4`$ on ZMM registers [35, 39].

**Table 10:** Tiny-packet one-core AVX-512+GFNI measurements at $`W=64`$
(times in nanoseconds; per-repair ingest is `dec_rep_p50_ns`).
Unified `T32` rows report public caller workspaces; archived
`T64` rows (`70152fc`) report historical internal sub-arenas.

| Profile | Burst | Emit p50 | Emit p99 | Ingest p50 | Encoder B | Decoder B |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| T32 (unified) | 1 | 110 | 120 | 160 | 5568 | 25728 |
| T32 (unified) | 2 | 110 | 121 | 230 | 5568 | 25728 |
| T32 (unified) | 3 | 110 | 121 | 270 | 5568 | 25728 |
| T64 (archived `70152fc`) | 1 | 141 | 230 | 200 | 5440 | 33152 |
| T64 (archived `70152fc`) | 2 | 150 | 221 | 300 | 5440 | 33152 |
| T64 (archived `70152fc`) | 3 | 160 | 230 | 401 | 5440 | 33152 |
| T64 (archived `70152fc`) | 4 | 160 | 190 | 461 | 5440 | 33152 |

Table 10 evaluates rotating variable-length payloads $`0..64`$ B (`fixed_size = 0`), pairing certified unified `T32` rows (also sustaining $`110/130\,\mathrm{ns}`$ emit and $`260\,\mathrm{ns}`$ per-repair ingest on one `Cold_SFU_32x` core, or $`120/140\,\mathrm{ns}`$ and $`281\,\mathrm{ns}`$ across eight concurrent cold cores) with the archived $`\mathbb{F}_{2^{64}}`$ `T64` comparison baseline recorded at `70152fc`. Under the default tiny-mode capacities ($`U=32, V=64, J=16, Q=16`$), the complete unified `T32` caller workspace (including the 192-byte `serval_encoder_t`/`serval_decoder_t` wrappers, 16-byte `T32DefMeta`, and endpoint-scoped `ep_used` bitmaps) at $`S_{\max}=64`$ is $`5{,}568`$ B ($`5.44`$ KiB) encoder plus $`25{,}728`$ B ($`25.125`$ KiB) decoder $`=31{,}296`$ B ($`30.56`$ KiB combined) at $`W=64`$, and layout-calculated $`10{,}688`$ B plus $`32{,}384`$ B ($`31.625`$ KiB) $`=43{,}072`$ B ($`42.06`$ KiB combined) at $`W=128`$, keeping each individual default-capacity arena under 32 KiB (larger caller-configured erasure capacities scale accordingly, such as $`97{,}152`$ B and $`103{,}808`$ B decoder workspaces at $`U=128`$ for $`W=64`$ and $`W=128`$). The decoder measurement (`dec_rep_p50_ns`) excludes recovered packet extraction and represents the median processing time of an individual repair-add call [46].

### 7.3. Downstream Applications

For VoIP, an application can send a small audio payload immediately and supply causal protection before its playout deadline. For an online game, the body can contain a short state delta, input record or event message of up to 64 bytes. Control applications can carry compact command and telemetry packets in separate sessions with independent delivery deadlines.

A teleoperation design can use the fixed repair size to provision transmission slots while retaining the true length of recovered commands. Recovery remains subject to the receiver's sequencing, freshness and application-level validity requirements. Erasure correction alone supplies no guarantee that a late command is safe to execute.

### 7.4. Proved Theorems and Machine-Checked Formalizations

The standalone Palomar proof snapshot `palomar/serval-streaming-mds` (commit `8225471385678874cebea06271baf2159ea874a7` [42], synchronized with mainline `proofs/serval_v2_bounds/` and Chapter 4 [43]) contains the `ServalV2Bounds` namespace and advertises 31 machine-checked theorem declarations across four source modules: eight constant-read rateless bounds (`RatelessMdsBound.lean`), eleven matrix-pencil and historical `PC6`/`PC5` block-pencil theorems (`MatrixPencil.lean`, modeling historical design studies absent from the active streaming runtime), eight masked shifted-Cauchy theorems covering shipped `T32` and historical `T64` (`ShiftedCauchy.lean`), and four hybrid rolling-plus-Cauchy overflow and sticky-tail theorems (`HybridRollingCauchy.lean`). All 31 declarations are listed below in exact `comparator.json` order under stable identifiers S01–S31.

**Cleared determinant and the trace criterion.** Let $`K\subseteq L`$ be fields, $`T\in L`$ algebraic over $`K`$ with minimal polynomial $`\mu_T`$ of degree $`D\ge2`$, and $`x_i,y_j\in K`$. For an $`e\times e`$ Boolean mask $`M`$, write $`\mathcal E=\{(i,j):M_{ij}=1\}`$. Define

```math
G_{ij}=
\begin{cases}
(T+x_i+y_j)^{-1},&(i,j)\in\mathcal E,\\
0,&\text{otherwise}.
\end{cases} \tag{45}
```

The cleared polynomial in $`K[X]`$ is

```math
P_M(X)=
\sum_{\substack{\sigma\in\mathfrak S_e\\
                  (i,\sigma(i))\in\mathcal E\ \forall i}}
\operatorname{sgn}(\sigma)
\prod_{\substack{(i,j)\in\mathcal E\\j\ne\sigma(i)}}
(X+x_i+y_j). \tag{46}
```

**Theorem 7.1 (Masked shifted-Cauchy clearing and trace mismatch).** Every $`T+c`$ with $`c\in K`$ is nonzero and

```math
\left(\prod_{(i,j)\in\mathcal E}(T+x_i+y_j)\right)\det G=P_M(T). \tag{47}
```

Consequently $`\det G\ne0`$ whenever $`P_M\ne0`$ and $`\deg P_M \lt D`$. The same conclusion holds when $`\deg P_M=D`$ and

```math
[X^{D-1}]P_M\ne [X^D]P_M\,[X^{D-1}]\mu_T. \tag{48}
```

*Proof.* A vanishing $`T+c`$ would place $`T`$ in the base field. Expand the determinant by permutations and multiply by the product of all visible denominators. Each permutation contribution cancels its selected denominators and gives the corresponding summand in (46). If $`P_M(T)=0`$, minimal-polynomial divisibility implies $`\mu_T\mid P_M`$. A nonzero polynomial of smaller degree is excluded. At equal degree divisibility forces $`P_M=([X^D]P_M)\mu_T`$, contradicting (48). ∎

In characteristic two the subleading coefficient of a separable minimal polynomial is the field trace of its root. For the specific tower shifts, the relative trace is $`\mathtt{0x80}`$ into $`F_8`$. Indeed the relative trace of $`a+bz`$ through each quadratic rung is $`b`$. Applying this operation successively to $`\mathtt{0x80000000}`$ or $`2^{63}`$ yields $`\mathtt{0x80}`$. The label subgroup

```math
\mathcal W=\{\mathtt{0x00},\ldots,\mathtt{0x7F}\}\subset F_8
```

is closed under addition and excludes that trace.

**Staircase masks.** A causal staircase has nondecreasing left and right boundaries $`L_i,R_i`$ with $`L_i\le i\le R_i`$, and visibility $`M_{ij}=1`$ precisely when $`L_i\le j\le R_i`$. These are the hypotheses of the Lean staircase definition. The relevant row and column label families are separately injective.

For the T32 three-hole band, the boundary tuples are $`(0,0,1)`$ and $`(1,2,2)`$. Its cleared polynomial is monic of degree four with

```math
[X^3]P_M=x_0+x_2+y_0+y_2.
```

This coefficient belongs to $`\mathcal W`$. The mismatch with $`[X^3]\mu_T`$ gives nonsingularity even at the critical degree. The formal T32 result covers all 30 staircase masks for $`1\le e\le3`$.

For the three critical four-hole T64 masks, write $`\lambda=[X^8]P_M`$ and $`\nu=[X^7]P_M`$. The exact formulas are

| Left and right boundary tuples | $`\lambda`$ | $`\nu`$ |
| :--- | :--- | :--- |
| $`(0,0,0,1)`$, $`(1,2,3,3)`$ | $`1`$ | $`x_0+x_2+y_1+y_3`$ |
| $`(0,0,0,1)`$, $`(2,3,3,3)`$ | $`(x_1+x_2)(y_1+y_2)`$ | $`0`$ |
| $`(0,0,1,2)`$, $`(2,3,3,3)`$ | $`1`$ | $`x_1+x_3+y_0+y_2`$ |

In the middle case, separate injectivity makes $`\lambda`$ nonzero. The other two cases have $`\nu\in\mathcal W`$. In all three cases $`\nu\ne\lambda[X^7]\mu_T`$ under the stated trace hypothesis.

**Complete Lean inventory, declarations S01–S08 (`RatelessMdsBound.lean`).** The module `RatelessMdsBound.lean` formalizes an incidence ceiling on non-adaptive predetermined-access repair generation. Let $`K_0\ge1`$ source symbols be encoded into $`M_0\ge K_0-1`$ stored cells, with $`R_0`$ repair maps each reading a fixed cell subset of cardinality at most $`d`$ such that every $`(K_0+t)`$-element subset of repairs is injective on the $`K_0`$-symbol source:

```math
R_0\binom{K_0-1}{d}
\le(K_0+t-1)\binom{M_0}{d}. \tag{49}
```

**S01** `rateless_constant_read_mds_bound` For linear storage and repair maps over an arbitrary field $`F`$ ($`1\le K_0`$, $`K_0-1\le M_0`$, $`|\operatorname{supp}(r)|\le d`$, and $`(K_0+t)`$-subset injectivity), proves (49).

**S02** `rateless_constant_read_mds_div_bound` For linear codes with $`d\le K_0-1`$, derives the natural-number floor-division ceiling $`R_0\le\lfloor(K_0+t-1)\binom{M_0}{d}/\binom{K_0-1}{d}\rfloor`$.

**S03** `rateless_constant_read_nonlinear_mds_bound` Proves (49) for arbitrary (possibly nonlinear) encoders and repair maps over any finite alphabet $`\alpha`$ with $`|\alpha| \gt 1`$.

**S04** `rateless_mds_ceiling_k1024_m1144_d6` Historical `PC6` linear anchor $`(K_0,M_0,d,t)=(1024,1144,6,0)`$ implies $`R_0\le2003`$.

**S05** `rateless_mds_ceiling_k4096_m4499_d5` Historical `PC5` linear anchor $`(4096,4499,5,0)`$ implies $`R_0\le6556`$.

**S06** `rateless_mds_ceiling_k16384_m18054_d5` Historical `PC5` linear anchor $`(16384,18054,5,0)`$ implies $`R_0\le26626`$.

**S07** `rateless_mds_ceiling_k65536_m74434_d5` Historical linear anchor $`(65536,74434,5,0)`$ implies $`R_0\le123871`$.

**S08** `rateless_constant_read_mds_tight_witness` Exhibits a non-identity invertible $`\mathbb{F}_2`$ shear encoder ($`\mathrm{enc}\ne\mathrm{id}`$) at $`(K_0,M_0,R_0,d,t)=(2,2,4,1,1)`$ attaining exact equality in (49).

The proof counts support incidence with sets of $`K_0-1`$ cells. No such set can contain the supports of $`K_0+t`$ repairs, since those outputs would factor through insufficient stored information. The linear case uses dimension and the finite-alphabet case uses cardinality. Padding each support to $`d`$ when $`d\le K_0-1`$ and double-counting gives

```math
R_0\binom{M_0-d}{K_0-1-d}
\le(K_0+t-1)\binom{M_0}{K_0-1},
```

which yields (49). For $`d \gt K_0-1`$ the left binomial factor in (49) is zero.

**Complete Lean inventory, declarations S09–S19 (`MatrixPencil.lean`).** The module `MatrixPencil.lean` proves general degree-$`D`$ matrix-pencil rank preservation (S09–S12) and formalizes historical `PC6`/`PC5` binary block-pencil design models (S13–S19, absent from the active unified streaming C++ runtime). Let $`A,B`$ have entries in $`F`$ and let $`\theta`$ have minimal polynomial $`\mu_\theta`$ of degree $`D`$ over $`F`$.

**S09** `matrix_pencil_det_eq_zero_iff` For a field extension $`L/F`$ and square order $`m \lt \deg\mu_\theta`$, proves $`\det(A+\theta B)=0`$ in $`L`$ iff $`\det(A+XB)=0`$ in $`F[X]`$.

**S10** `matrix_pencil_det_eq_zero_iff_of_irreducible` Proves the same determinant equivalence in any nontrivial commutative $`F`$-algebra at a root $`\theta`$ of irreducible $`p\in F[X]`$ with $`m \lt \deg p`$.

**S11** `rectangular_matrix_pencil_full_col_rank_iff` For an $`r\times f`$ pencil over a field extension $`L/F`$ with strict degree cap $`f \lt \deg\mu_\theta`$, proves trivial right nullspace of $`A'+\theta B'`$ iff $`A'+XB'`$ has a nonzero $`f\times f`$ polynomial minor in $`F[X]`$ using all $`f`$ columns (requiring $`f\le r`$).

**S12** `krylov_reduced_pencil_det_ne_zero` For every $`T_0\in F^{f\times f}`$ and root $`\theta`$ of irreducible $`p\in F[X]`$ in a nontrivial commutative $`F`$-algebra with $`f \lt \deg p`$, proves $`\det(\theta I_f+T_0)\ne0`$.

**S13** `pc6_binary_pencil_48_deg64_nonsingular_iff` Historical binary specialization ($`f\le48`$) at a root $`\theta\in L`$ of an irreducible degree-64 polynomial $`p\in\mathbb{F}_2[X]`$.

**S14** `nonvacuous_pc6_binary_pencil_48_deg64` Exhibits a finite field $`|L|=2^{64}`$ and root $`\theta`$ of an irreducible degree-64 polynomial satisfying $`\det(\theta I_{48}+T_0)\ne0`$ for all $`T_0\in\mathbb{F}_2^{48\times48}`$.

**S15** `pc_two_stage_unique_recovery_iff` Given a genuine Stage-1 binary sparse-nullspace basis $`G_{\mathrm{free}}\in\mathbb{F}_2^{(K_0+s+48)\times f}`$ (`IsPcBinaryNullspaceBasis`, $`f\le48`$) and root $`\theta\in L`$ of irreducible degree-64 $`p\in\mathbb{F}_2[X]`$, equates triviality of the joint homogeneous $`(H_{\mathrm{pre}},\mathrm{pkt},A+\theta B)`$ kernel over $`L`$ with existence of a nonzero $`f\times f`$ minor of $`(AG_{\mathrm{free}})+X(BG_{\mathrm{free}})`$ in $`\mathbb{F}_2[X]`$ using all $`f`$ columns, implying conditional pairwise uniqueness ($`D_1=D_2\land\mathrm{src}_1=\mathrm{src}_2`$) on consistent observations.

**S16** `pc_singular_b_krylov_schedule_rank_and_recovery` Under `IsPcBinaryNullspaceBasis` ($`f\le48`$) and a binary block-upper-triangular reduction certificate `IsPcSingularBKrylovSchedule` ($`n_{\mathrm{rec}}\le f`$ degree-0 $`A`$-pivots above invertible $`B_{\mathrm{core}}`$), proves existence of a nonzero $`f\times f`$ polynomial minor using all $`f`$ columns and conditional pairwise recovery uniqueness.

**S17** `pc6_k1024_latin67_repair_pencil_rank_and_recovery` Historical 3-bucket 2D Latin-67 `PC6` design model ($`K_0=1024`$, $`s=72`$, $`h=48`$) proving total unique systematic encoding ($`\forall\,\mathrm{src},\exists!\,D`$) and nonzero repair-pencil determinant across all 49 prescribed prefix-replacement schedules ($`0\le r\le 48`$).

**S18** `pc5_k4096_latin87_repair_pencil_rank_and_recovery` Historical 3-bucket 2D Latin-87 `PC5` design model ($`K_0=4096`$, $`s=355`$, $`h=48`$) with the same total systematic-encoding and 49-schedule recovery guarantees.

**S19** `pc5_k16384_triple80_repair_pencil_rank_and_recovery` Historical 3-bucket 3D Triple-80 `PC5` design model ($`K_0=16384`$, $`s=1622`$, $`h=48`$) with the same total systematic-encoding and 49-schedule recovery guarantees.

For declarations S17–S19, the constructed $`K_0+48`$ packet rows are pairwise distinct. Precode rows have support three and precode column support at most two. The PC6 packet weights are five or six, including both weights among systematic packets. Both PC5 constructions have packet weight five.

Each construction proves unique systematic encoding for every source and supplies a binary nullspace basis for each of the 49 schedules $`0\le r\le48`$. Schedule $`r`$ replaces systematic IDs $`0,\ldots,r-1`$ by repair IDs $`K_0,\ldots,K_0+r-1`$. The reduced pencil determinant is a nonzero polynomial for each schedule. At $`r=48`$, both reduced coefficient matrices individually have nontrivial kernels. Evaluation nevertheless gives unique recovery under the degree-64 extension hypothesis.

The proof mechanism uses degree bounds on determinants, scalar extension of the binary nullspace and reduction of the heavy equations. In the certificate case, upper-triangular constant pivots leave a core with invertible $`B`$ coefficient. Factoring that coefficient reduces the remaining nonsingularity question to $`\theta I+T_0`$. These three constructive results concern the prescribed schedules. They supply no arbitrary-erasure MDS claim for the block designs.

**Complete Lean inventory, declarations S20–S27 (`ShiftedCauchy.lean`).** The module `ShiftedCauchy.lean` formalizes masked shifted-Cauchy clearing and trace-mismatch nonsingularity across shipped streaming mode `T32` and the historical `T64` design model.

**S20** `masked_shifted_cauchy_clearing_identity` For $`[K(T):K]=D\ge2`$, proves $`T+c\ne0`$ for all $`c\in K`$, clearing identity (47), and $`\det G\ne0\iff P_M(T)\ne0`$.

**S21** `masked_shifted_cauchy_det_ne_zero_of_lt_natDegree` Under $`D\ge2`$, $`P_M\ne0`$, and strict sub-degree $`\deg P_M \lt D`$, proves $`\det G\ne0`$.

**S22** `masked_shifted_cauchy_det_ne_zero_of_trace_mismatch` At critical degree $`\deg P_M=D\ge2`$ under trace mismatch (48), proves $`P_M(T)\ne0`$ and $`\det G\ne0`$.

**S23** `t32_band_three_hole_cleared_poly` In characteristic two, proves monicity, degree $`4`$, and cubic trace coefficient $`x_0+x_2+y_0+y_2`$ for the unique tridiagonal three-hole causal staircase.

**S24** `t32_causal_staircase_nonsingular` For shipped `T32` ($`D=4`$, characteristic two, $`1\le e\le 3`$), separately injective row and column labels $`x,y`$ in an additive subgroup $`\mathcal W \lt K`$, and $`[X^3]\mu_T\notin\mathcal W`$, proves nonsingularity for all 30 causal sliding-window staircase masks.

**S25** `t64_four_hole_critical_deg8_cleared_polys` For characteristic two and separately injective four-element label families $`x,y`$, proves the exact degree-8 leading and subleading coefficients of the three critical four-hole `T64` staircase masks.

**S26** `t64_four_hole_critical_deg8_nonsingular` For historical `T64` ($`D=8`$, characteristic two) with separately injective $`x,y`$ in $`\mathcal W \lt K`$ and $`[X^7]\mu_T\notin\mathcal W`$, proves nonsingularity of all three critical degree-8 four-hole matrices.

**S27** `nonvacuous_t32_and_t64_trace_mismatch` Constructs a field $`|K|=256`$ of characteristic two, degree-4 and degree-8 shifts $`T_{32},T_{64}`$, a subgroup $`\mathcal W \lt K`$ avoiding both subleading minimal-polynomial coefficients, and separately injective label families in $`\mathcal W`$.

**Complete Lean inventory, declarations S28–S31 (`HybridRollingCauchy.lean`).** The module `HybridRollingCauchy.lean` formalizes the active unified hybrid rolling-plus-Cauchy overflow singularity, nullvector annihilation bound, and sticky-tail Cauchy recovery of Section 4.4.

**S28** `naive_mixed_rolling_cauchy_two_erasure_singularity` In characteristic two under $`x+y_0\ne0`$ and $`x+y_1\ne0`$, proves $`\det=0\iff(a+b)x=ay_0+by_1`$; for $`\tau\notin H`$, $`r\in H`$, and distinct $`y_0\ne y_1`$ in $`H`$ ($`x=\tau+r`$), constructs nonzero distinct rolling weights $`a\ne b`$ and distinct candidate erased-symbol vectors $`d_1\ne d_2`$ producing identical mixed syndromes; and kernel-verifies (`rfl`, zero `native_decide`) the $`\mathtt{0x11D}/\mathtt{0x20}/\mathtt{0x2000}`$ $`F_{32}`$ counterexample (22) at $`s_0=4121`$, $`s_1=12791`$, $`x_{60}=\mathtt{0x8000003c}`$.

**S29** `mixed_rolling_nullvector_cauchy_bad_label_bound` For any nonzero vector $`z\in L^e`$ and injective missing-source coordinates $`y`$ in characteristic two, proves the cleared orthogonality polynomial $`P_z(X)`$ is nonzero of degree at most $`e-1`$, bounding annihilating Cauchy labels ($`x+y_j\ne0`$) to at most $`e-1`$.

**S30** `sticky_tail_frozen_cursor_cauchy_mds_recovery` Proves requested-tail burst transition invariants on `HybridStickyState` (freezing `rolling_next`, advancing `cauchy_next` by $`m`$, latching `tail_mode` for $`m\ge1`$, and resetting on `hybridAddSourceStep`), nonzero square top-bit Cauchy determinants ($`\tau\notin H`$, injective coordinates in $`H`$), and conditional full-window uniqueness ($`u_1=u_2`$) given agreement on all surviving symbols outside $`E`$ ($`|E|\le m`$) and $`m`$ matching full-support Cauchy repair rows.

**S31** `nonvacuous_gf32_hybrid_rolling_cauchy_and_sticky_tail` Constructs $`|L|=2^{32}`$ with an index-2 hyperplane $`|H|=2^{31}`$, $`\tau\notin H`$, 16 injective overflow row offsets, and $`16{,}384`$ injective window coordinates simultaneously instantiating the $`(4121,12791)`$ mixed singularity, nonzero $`16\times16`$ Cauchy determinant, and conditional 16-erasure window uniqueness.

**Scope of the exact-MDS terminology.** For a frozen common support, the shifted labels yield a Cauchy matrix over the body field, and the usual full-support determinant argument applies. The archived experimental T64 suite (`tests/test_serval_v2_stream.cpp` at `b1f85771` [41]) additionally contains staircase regression cases for all $`1+4+25+196=226`$ mask shapes through four holes, using concrete realizations, with additional tests of exceptional shapes and a negative control for the incorrect $`s\bmod64`$ mapping.

The Lean proof of the T64 critical-degree argument covers three of the 196 four-hole shapes. The other 193 are outside that formal enumeration. The concrete hexadecimal tower constants are also outside its abstract field-existence declarations. The abstract criteria, the symbolic critical cases and the concrete regression tests have distinct evidentiary scope.

**Independent length-rank obligation.** The binary flag system can have a nontrivial kernel even when the extension-field bodies are uniquely determined. The regression suite contains a six-hole example with sequence offsets $`(0,1,10,16,21,26)`$ from base 128. Repair ordinals $`(18,64,75,109,70,126)`$ use newest sequences $`(138,144,149,149,154,154)`$, respectively. Every corresponding visible marker-coefficient sum is zero, so the all-ones binary vector is in the flag kernel. The final repair can determine all six bodies while the flags remain unresolved. A subsequent systematic source at sequence 154 supplies the missing information for the other five deliveries [40].

This example is relevant to application-level correctness. The body $`[\mathtt{0x01},0,\ldots,0]`$ can represent either an empty payload with flag zero or a literal 64-byte payload with flag one. A decoder must obtain sufficient information about both systems before announcing a recovered length.

### 7.5. Broad Parametric and Hardware Generalizations

Let $`K=\mathrm{GF}(q)`$ and choose a shift $`T`$ outside the base field with a prescribed minimal-polynomial degree. A label subgroup or other restricted label set can be selected so that the leading and subleading cleared coefficients avoid the minimal-polynomial relation. The general criterion is (48). For a new mask family one must establish polynomial nonvanishing, degree bounds and any required critical-degree formulas.

A tiny-body design can vary the number of bytes, use separate length or type metadata, employ a longer ordinal horizon, or encode multiple metadata bits through independent equations. A new choice must establish identifiability of the metadata together with the body. The body field and the metadata field need not have equal cardinality.

An FPGA can store all shifted reciprocals in a small lookup memory and realize multiplication by $`T`$ as a fixed XOR network. An ASIC can execute body and marker reductions in parallel. A packet processor can use one vector register for the 64-byte body, while a GPU can batch independent short streams. A media DSP can implement the fixed linear maps and broadcast subfield multiplications without a general-purpose extension-field divider.

## 8. Cross-Cutting Machine-Checked Formal Verification Ledger, Empirical Performance Summary, and Protocol/Hardware Generalization Matrix

**Formal verification ledger.** The proof package pins Lean and Mathlib to `v4.35.0-rc2`. Its `Challenge.lean` file supplies the statement surface and `Solution.lean` imports the completed modules. The submitted `comparator.json` manifest permits `propext`, `Quot.sound` and `Classical.choice` with an empty definition-name list, while `scripts/verify-comparator.sh` strips any legacy `enable_nanoda` key and registers the bundled `nanoda` and `con-ron` external kernels for `lake comparator`. The package metadata records zero solution proof placeholders and zero definition holes [42]. Table 11 counts the advertised theorems, excluding helper lemmas and the statement-only declarations.

**Table 11:** Verified `ServalV2Bounds` declaration inventory and applicability (`palomar/serval-streaming-mds` @ `82254713`).

| Source module | Count | Manifest IDs | Scope |
| :--- | :--- | :--- | :--- |
| `RatelessMdsBound` | 8 | S01–S08 | Linear and nonlinear predetermined-access repair bounds, ceilings, and shear witness |
| `MatrixPencil` | 11 | S09–S19 | Degree-$`D`$ matrix-pencil rank and historical `PC6`/`PC5` block-pencil design models |
| `ShiftedCauchy` | 8 | S20–S27 | Clearing, trace mismatch, all 30 shipped `T32` staircases ($`1\le e\le 3`$), and three critical historical `T64` cases |
| `HybridRollingCauchy` | 4 | S28–S31 | Active hybrid rolling+Cauchy $`2\times2`$ singularity, degree-$`(e-1)`$ collision bound, sticky-tail transitions, and conditional window uniqueness |
| Total | 31 | S01–S31 | All advertised names reproduced in Section 7.4 |

The source-level inventory corresponds one-for-one to `comparator.json` [42, 43]. Within the package verification workflow, `AxiomAudit.lean` performs compile-time declaration and manifest alignment, cross-environment `isDefEq`, transitive axiom collection, forbidden-constant inspection (zero `sorryAx` and zero `native_decide`), and witness validation; `leanchecker` performs fresh kernel replay of the compiled environment; and `scripts/verify-comparator.sh` runs `lake comparator` across Lean's default kernel (`v4.35.0-rc2`), `nanoda`, and `con-ron`. The scope of the declarations is mathematical. They do not establish C++ memory safety, the correctness of all wire parsers, SIMD instruction sequences or the empirical latency distributions.

**Measurement methodology and provenance.** All performance values in this paper are drawn from archived results and their matching descriptions. GB/s denotes $`10^9`$ payload bytes per second. KiB and MiB denote $`2^{10}`$ and $`2^{20}`$ bytes. The single-core CPU results use the reported AMD Ryzen Threadripper 9980X platform. Historical subspace-Cauchy sweeps and $`\mathtt{0x11D}`$-tower streaming measurements are separated in Table 12.

**Table 12:** Benchmark measurement revisions versus live unified repository and archive snapshots.

| Workload | Measured revision | Repository snapshot | Interpretation |
| :--- | :--- | :--- | :--- |
| Subspace-Cauchy archive | `4718188`, `f357118` | `b1f85771` (archive) | Archived pre-migration $`\mathtt{0x11B}`$ sliding-window timing sweeps preserved on `archive/serval-v1` |
| R4, M2-DEC, T32 (unified) | `f57a6a784314` | `2ab155c0` (`main`) | Certified single-SHA 9980X streaming CSV (115 active verified rows: 75 M2-DEC, 19 R4, 21 T32) |
| T64 tiny archive | `70152fc` | `b1f85771` (archive) | Historical 24-row $`\mathbb{F}_{2^{64}}`$ tiny-packet comparison sweep via `70152fc:bench/bench_serval_v2.cpp` |
| UEP 1080p60 video | `483d87d95b01` | `2ab155c0` (`main`) | Held-out 24-trace `TL3_0B` chronological playout shootout CSV preserved in unified repository |
| UEP throughput & SFU relay | `f57a6a784314` (SR: `dd8aced3c216`) | `2ab155c0` (`main`) | Certified 360-row multi-ISA and 150-row 1–16-core SFU scaling CSVs on `main`; archived SR4/SR6 rows from `dd8aced3c216` |

Across the three certified unified $`\mathtt{0x11D}`$ performance CSVs on `main` (`2ab155c0`, recorded from code revision `f57a6a784314`), the $`115+360+150=625`$ active rows comprise $`115+240+90=445`$ rows carrying positive verification evidence ($`115`$ `verified=1` streaming rows plus $`240`$ multi-ISA and $`90`$ SFU decode/relay rows with positive byte-verified packet counts) and $`120+60=180`$ encode-only sender-timing rows. The repository's mathematical overview and the archived design studies distinguish subsequently implemented algorithms from exploratory proposals [30, 50].

**Video playout results.** Table 13 reports two suites from the archived `TL3_0B` temporal-hierarchy simulation. The open-loop suite uses a 50 ms deadline without a feedback channel. The closed-loop suite uses a 100 ms deadline and 60 ms round-trip time. The open suite covers 144 cells with eight seeds per cell, and the closed suite covers 96 cells with eight seeds per cell. These correspond to 1152 and 768 seeded runs per arm. Each displayed row has zero recorded chronological overshoot trials and zero backdated events.

**Table 13:** 1080p60 simulation under the $`1.25\times`$ chronological
wire cap. Freeze values retain the CSV unit of milliseconds per minute.

| Suite | Protection arm | Playable L0 (%) | Playable all (%) | Freeze |
| :--- | :--- | :--- | :--- | :--- |
| Open | R4 equal protection | 31.071 | 29.347 | 42018.5 |
| Open | Time-paced expanding-window RS | 47.622 | 44.868 | 32422.5 |
| Open | UEP normalized $`F_8`$ Schur | 46.871 | 44.026 | 32807.9 |
| Open | UEP $`F_{32}`$ | 46.657 | 43.826 | 32935.2 |
| Closed | R4 equal protection | 79.534 | 76.429 | 13515.6 |
| Closed | Time-paced expanding-window RS | 87.037 | 83.100 | 9337.7 |
| Closed | UEP normalized $`F_8`$ Schur | 87.749 | 83.482 | 8546.9 |
| Closed | UEP $`F_{32}`$ | 87.587 | 83.317 | 8654.5 |

At the 100 ms closed-loop deadline (60 ms RTT), the normalized byte-field UEP arm reduces reference-chain freeze (`freeze_ms_per_min`) to $`8.55`$ s/min and display-tick freeze (`dag_freeze_ms_per_min`) to $`9.91`$ s/min ($`8.65 / 10.01`$ s/min for Priority $`F_{32}`$ Cauchy), compared with $`9.34 / 10.14`$ s/min for pure-FEC time-paced expanding-window RS ($`9.52 / 10.29`$ s/min for tuned EW-RS) and $`13.52 / 14.14`$ s/min for pure-FEC R4 equal protection; in closed-loop regimes with $`\mathrm{RTT}\le\text{deadline}`$, the UEP arms allocate part of their $`1.25\times`$ wire cap to paid 16-byte RTCP NACKs and `SERVAL_HIGH`/`SERVAL_MED` retransmissions (in the same `483d87d95b01` CSV, EW-RS with paid NACK `B4_EW_RS_NACK` records $`87.29\%`$ playable L0 and $`9.73 / 10.72`$ s/min freeze, while a separate historical equal-protection plus NACK runner `B5_NACK_FEC_Hybrid` records $`81.39\%`$ and $`12.67 / 13.41`$ s/min). Under the 50 ms open-loop suite without feedback, time-paced EW-RS leads ($`47.62\%`$, $`32.42 / 33.08`$ s/min versus $`46.87\%`$, $`32.81 / 33.58`$ s/min).

The underlying UEP simulation rows across the 24 held-out `TL3_0B` 1080p60 H.264/HEVC/AV1 traces (16-byte historical priority header) are `E11_R4_GF8_M1_Schur_Champion` and `E11_R4_Unified_Champion`, compared against `B3_Serval_v2_R4` and `B4_EW_RS_Paced_Tau` [47, 44].

**Parallel multi-stream and SFU relay measurements.** Across 16 physical cores in the certified multi-stream scaling suite (`r4_stage1_sfu_multistream.csv` [48]), warm-cache Priority $`F_8`$ normalized-Cauchy encoding (16 streams, one per core) reaches $`198.86\,\mathrm{GB/s}`$ mean ($`199.42\,\mathrm{GB/s}`$ median, $`1.66 / 1.81\,\mu\mathrm{s}`$ cohort `p50/p99`; $`177.45 / 179.47\,\mathrm{GB/s}`$ for Priority $`F_{16}`$ and $`64.41 / 65.67\,\mathrm{GB/s}`$ for 1204-byte General R4), H-first Schur decoding reaches $`47.64\,\mathrm{GB/s}`$ mean ($`48.50\,\mathrm{GB/s}`$ median, $`7.31 / 8.26\,\mu\mathrm{s}`$), and full ingress-decode-to-egress-re-encode SFU relay reaches $`34.59\,\mathrm{GB/s}`$ mean ($`34.89\,\mathrm{GB/s}`$ median, $`8.92 / 10.31\,\mu\mathrm{s}`$ `p50/p99`; corresponding General R4 SFU relay reaches $`24.69\,\mathrm{GB/s}`$ VBR media or $`34.11\,\mathrm{GB/s}`$ 1204-byte coded slot, $`12.28 / 17.08\,\mu\mathrm{s}`$). Under `Cold_SFU_32x` (512 concurrent streams across 16 cores, $`280.1`$ MiB across 512 encoder/decoder pairs or $`359.6`$ MiB including 512 SFU egress encoders), 16-core Priority $`F_8`$ sustains $`32.80\,\mathrm{GB/s}`$ mean ($`33.70\,\mathrm{GB/s}`$ median, $`3.36 / 5.24\,\mu\mathrm{s}`$) encode, $`37.51\,\mathrm{GB/s}`$ mean ($`36.84\,\mathrm{GB/s}`$ median, $`10.10 / 12.06\,\mu\mathrm{s}`$) decode, and $`17.55\,\mathrm{GB/s}`$ mean ($`17.44\,\mathrm{GB/s}`$ median, $`17.90 / 22.37\,\mu\mathrm{s}`$) SFU relay. Each 16-core decode and relay row records $`64{,}512`$ byte-verified packets [48]. This workload includes ingress decoding followed by fresh egress encoding. A relay cohort latency and a single repair-add latency measure different operations.

**Protocol and hardware matrix.** Table 14 separates invariants of the disclosed code from possible realizations. GPU, FPGA, ASIC, SmartNIC and DSP entries describe implementable extensions. The CPU benchmark records supply no performance estimates for those alternatives.

**Table 14:** Generalization matrix for the five constructions.

| ID | Mathematical invariant | Protocol parameters | Candidate hardware organization |
| :--- | :--- | :--- | :--- |
| S1 | Disjoint coordinate sets and normalized subspace interpolation | Window, history, cluster size, repair schedule, compact or relative headers | SIMD butterflies, GPU transform tiles, FPGA coset banks |
| S2 | Separable frequencies and polynomial basis translation | Moment count, odd period, cadence, bank schedule, witness law | DSP rolling state, ASIC accumulators, dual-bank FPGA |
| S3 | Row-space preservation and valid projection | Rank limit, reorder horizon, pending capacity, pivot policy | SIMD pivot strips, SmartNIC row cache, GPU batched updates |
| S4 | Represented support, exact logical lengths and priority rank | Tier hierarchy, length coding, support descriptors, pacing and feedback | Paired-vector RS, FPGA feedback taps, media-aware SmartNIC |
| S5 | Shift degree, label injectivity, independent metadata rank | Body length, marker coding, ordinal horizon, reset agreement | Fixed XOR maps, SIMD broadcast products, parallel body/flag hardware |

**Interoperability and integrity.** A deployment can encapsulate source and repair objects in UDP, RTP-associated transports, QUIC datagrams or an application-specific multicast format. It must agree on the profile, field polynomial, tower basis, source sequence, repair ordinal, relevant endpoint, epoch, coefficient law and framing conventions. A changed basis requires an explicit representation conversion or a new profile agreement.

Integrity checks should cover the enclosing identifiers as well as the repair body. A CRC detects classes of accidental corruption. It supplies no cryptographic origin authentication. On untrusted links, a transport with authenticated packet protection should validate the required context before admitting equations. Algebraic consistency tests and recovered-source framing checks provide additional validation within the FEC layer.

**Reproduction index.** The following paths are relative to the technical reference revision. They identify the source artifacts needed to reconstruct the disclosed operations and audit the reported numerical claims.

| Subject | Primary files |
| :--- | :--- |
| Public API | `include/serval/serval.h`, `include/serval/serval.hpp` and `src/serval_c.cpp` |
| Field tower | `src/internal/core/tower.hpp` and `src/internal/core/tower_tables.cpp` |
| Primitives | `src/internal/v2_common/v2_primitives.cpp` and `v2_primitives.hpp` |
| Hybrid rolling | `src/internal/v2_stream/r4_stream.cpp`, `m2_dec.cpp` and `tests/test_frozen_window.cpp` |
| Priority UEP | `src/internal/v2_stream/uep_stream.cpp`, `v2_stream_uep_avx512_gfni.cpp` and `v2_stream_uep_avx2_gfni.cpp` |
| Tiny burst | `src/internal/v2_stream/t32_stream.cpp`, `v2_stream_tiny_avx512_gfni.cpp` and `v2_stream_tiny_avx2_gfni.cpp` |
| Formal | `Challenge.lean`, `Solution.lean`, `AxiomAudit.lean`, `comparator.json`, and the four `ServalV2Bounds` modules on `palomar/serval-streaming-mds` (`82254713`) |
| Benchmarks | `BENCHMARKS.md`, unified `bench/bench_serval.cpp` (historical `70152fc:bench/bench_serval_v2.cpp` and `dd8aced3c216:simulations/uep_eval/serval_uep_sfu_bench.cpp`), `results/` and `simulations/uep_eval/results/` |

## 9. Prior Art Positioning, Academic Citations, and Attribution

**Streaming erasure coding.** Martinian and Sundberg studied burst-erasure correction with low decoding delay [18]. Badr, Khisti, Tan and Apostolopoulos studied recovery over channels admitting bursts and isolated losses [19]. RFC 8680 extends the FEC framework to sliding-window codes. RFC 8681 specifies sliding-window random linear coding schemes, and RFC 9407 describes the Tetrys on-the-fly coding protocol [20, 21, 22]. RFCs 5053 and 6330 document related object-delivery fountain-code designs [7, 8]. For unequal error protection, Sejdinović, Vukobratović, Doufexi, Šenk, and Piechocki introduced expanding-window fountain codes that sample nested importance windows probabilistically over blocks [27, 28].

The present index identifies concrete alternative constructions and implementation decisions within that wider literature. Unlike probabilistic expanding-window block fountain sampling [27, 28], INV-S4 combines causal sliding-window deterministic normalized-Cauchy and paired-Cauchy (plus archived self-reciprocal RS) equations, explicit 20-byte CRC-16-protected two-bit support descriptors (`All`, `Mask64`, `Runs4`, `AnchorMask48`), lossless $`\Phi_{8\to 32}`$ tower promotion with pre-commit rollback, H-first Schur repivoting, and a deterministic chronological wire-budget scheduler. Their distinguishing details include translated subspace-Cauchy group evaluation, an odd-order Fourier term coupled to rolling polynomial moments, a cache-aware rectangular decoder, dynamically described priority supports and a two-field tiny-packet representation.

**Algebraic foundations.** Reed and Solomon established polynomial coding over finite fields [23]. Schechter's Cauchy inverse supplies the basis for the closed-block formula [24]. Cantor's polynomial arithmetic and the Lin–Chung–Han novel polynomial basis supply foundations for the subspace transforms [25, 26]. The specific use of these tools for aligned causal groups, shared micro-cosets, boundary cancellation and frozen-window subset recovery is described by INV-S1. The moment, nuisance-elimination and shifted-determinant arguments make their respective rank hypotheses explicit.

**Implementation and attribution.** The Intel SIMD application and patent document packed byte-shuffle table lookup [11], and Plank, Greenan and Miller document split-nibble SIMD Galois-field arithmetic in open-source erasure-coding software [13]. The StreamScale patent and associated notices and litigation filings are separately identifiable public records [12, 14, 15]. Their inclusion establishes a technical and historical comparison point motivating open defensive disclosure. This manuscript makes no determination of claim construction, infringement, enforceability or patent validity.

**Disclosure boundaries and conclusion.** The five identifiers distinguish the following reusable technical combinations.

1. A causal source ring, translated subspace interpolation, weighted coset folding, and a contiguous frozen-window multicast interface with closed-form burst recovery.
2. An odd-order frequency generator combined with moving-origin polynomial moments, incremental source replacement, generation-tagged bank transitions, one-bit-tagged $`F_{32}`$ Cauchy overflow with frozen rolling ordinals, and sticky `SERVAL_TAIL` Cauchy MDS multicast recovery.
3. A rectangular cached elimination state with known-source patching, strip-level row operations, wide-mask scaling to full-window $`U\le 16384`$ erasures, and algebraic expiration.
4. A variable-length tiered source representation with planar watermarks, a 20-byte CRC-16-protected wire header, invertible $`\Phi_{8\to 32}`$ field promotion and transactional rollback, shared reciprocal RS tap products, priority-aware Schur repivoting, and a chronological transport budget.
5. A shifted-Cauchy body with independently coded length flags, compact 67-byte repair framing (sub-32 KiB individual default-capacity arenas at $`U=32,V=64,J=Q=16`$), continuous endpoint-scoped seven-bit label renewal across supported sequence and ordinal ranges, partial-slide replay detection within retained endpoint metadata, factored inverse scaling and minimal-polynomial trace criteria for masked nonsingularity.

The equations, wire layouts, state transitions, implementation alternatives, formal inventories and counterexamples together define the scope of this disclosure. The index is intended to support technical comparison at the level of individual operations and their combinations. It makes no assertion that every component originated with this work.

## References

1. United States Code. *35 U.S.C. § 102, Conditions for patentability, novelty*. Office of the Law Revision Counsel. [Statutory text](https://uscode.house.gov/us/usc/119-120/t35/s102/).
2. European Patent Office. *European Patent Convention, Article 54, Novelty*. [Article 54](https://www.epo.org/en/legal/epc/2020/a54.html).
3. World Intellectual Property Organization. *Regulations under the PCT, Rule 33, Relevant Prior Art for the International Search*. [Rule 33.1](https://www.wipo.int/en/web/pct-system/texts/rules/r33).
4. C. Berrou, A. Glavieux and P. Thitimajshima. "Near Shannon limit error-correcting coding and decoding: Turbo-codes. 1." *Proceedings of IEEE ICC*, vol. 2, pp. 1064–1070, 1993. [DOI 10.1109/ICC.1993.397441](https://doi.org/10.1109/ICC.1993.397441).
5. C. Berrou. *Error-correction coding method with at least two systematic convolutional codings in parallel, corresponding iterative decoding method, decoding module and decoder*. France Telecom and Telediffusion de France. [FR2675971B1](https://patents.google.com/patent/FR2675971B1/en), French application 91 05280, April 23, 1991. [US5446747A](https://patents.google.com/patent/US5446747A/en), U.S. application 07/870,614, filed April 16, 1992, granted August 29, 1995.
6. Qualcomm and France Telecom. "Qualcomm enters France Telecom's Turbo Codes Licensing Program for 3G applications." November 2003. [Licensing announcement](https://www.qualcomm.com/news/releases/2003/11/qualcomm-enters-france-telecoms-turbo-codes-licensing-program-3g).
7. M. Luby et al. *Raptor Forward Error Correction Scheme for Object Delivery*. IETF RFC 5053, October 2007. [RFC 5053](https://www.rfc-editor.org/info/rfc5053/).
8. M. Luby, A. Shokrollahi, M. Watson, T. Stockhammer and L. Minder. *RaptorQ Forward Error Correction Scheme for Object Delivery*. IETF RFC 6330, August 2011. [RFC 6330](https://www.rfc-editor.org/info/rfc6330/).
9. Qualcomm Incorporated. Statements concerning intellectual property related to RFCs 5053 and 6330. IETF Datatracker disclosures [1957](https://datatracker.ietf.org/ipr/1957/) and [2554](https://datatracker.ietf.org/ipr/2554/).
10. OpenRQ Team. *OpenRQ, an open-source implementation of RFC 6330*. [Project documentation](https://openrq-team.github.io/openrq/).
11. W. Macy, E. Debes, Y.-K. Chen and M. Yeung. *Method and apparatus for parallel table lookup using SIMD instructions*. Intel Corporation, U.S. application 10/612,592, filed July 1, 2003. [US20040054879A1](https://patents.google.com/patent/US20040054879A1/en), published March 18, 2004. [US7739319B2](https://patents.google.com/patent/US7739319B2/en), granted June 15, 2010.
12. M. H. Anderson and S. Mann. *Accelerated erasure coding system and method*. StreamScale, Inc., U.S. application 13/341,833, filed December 30, 2011. [US8683296B2](https://patents.google.com/patent/US8683296B2/en), granted March 25, 2014.
13. J. S. Plank, K. M. Greenan and E. L. Miller. "Screaming fast Galois field arithmetic using Intel SIMD instructions." *11th USENIX Conference on File and Storage Technologies (FAST '13)*, February 2013, pp. 299–306. [FAST 2013 paper](https://www.usenix.org/conference/fast13/technical-sessions/presentation/plank_james_simd).
14. J. S. Plank et al. *GF-Complete: A Comprehensive Open Source Library for Galois Field Arithmetic*, version 1.0. University of Tennessee Technical Report CS-13-716. See the accompanying notice concerning GF-Complete, Jerasure and U.S. Patent 8,683,296. [Report and notice](https://web.eecs.utk.edu/~jplank/plank/papers/CS-13-716.html).
15. *StreamScale, Inc. v. Cloudera, Inc. et al.*, U.S. District Court for the Western District of Texas, No. 6:21-cv-00198. First amended complaint, Document 44, May 28, 2021. [USPTO-hosted litigation exhibit](https://ptacts.uspto.gov/ptacts/public-informations/petitions/1548093/download-documents?artifactId=z_aYBhKrSiwQYAHtrohkyCkpO_AiD35fgU6s_l24s3zvUwZvXK334Kc).
16. 3GPP and ETSI. *5G NR, Multiplexing and Channel Coding*. 3GPP TS 38.212, version 18.4.0, Release 18. [ETSI TS 138 212](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/18.04.00_60/ts_138212v180400p.pdf).
17. European Telecommunications Standards Institute. *ETSI Guide on Intellectual Property Rights*. [ETSI IPR guidance](https://www.etsi.org/images/files/IPR/etsi-guide-on-ipr.pdf).
18. E. Martinian and C.-E. W. Sundberg. "Burst erasure correction codes with low decoding delay." *IEEE Transactions on Information Theory*, vol. 50, no. 10, pp. 2494–2502, 2004. [DOI 10.1109/TIT.2004.834844](https://doi.org/10.1109/TIT.2004.834844).
19. A. Badr, A. Khisti, W.-T. Tan and J. Apostolopoulos. "Streaming codes for channels with burst and isolated erasures." 2012. [arXiv:1208.0072](https://arxiv.org/abs/1208.0072).
20. IETF. *Forward Error Correction (FEC) Framework Extension to Sliding Window Codes*. RFC 8680, January 2020. [RFC 8680](https://www.rfc-editor.org/rfc/rfc8680.html).
21. V. Roca and B. Teibi. *Sliding Window Random Linear Code (RLC) Forward Erasure Correction (FEC) Schemes for FECFRAME*. IETF RFC 8681, January 2020. [RFC 8681](https://www.rfc-editor.org/rfc/rfc8681.html).
22. IRTF. *Tetrys: An On-the-Fly Network Coding Protocol*. RFC 9407, June 2023. [RFC 9407](https://www.rfc-editor.org/rfc/rfc9407.html).
23. I. S. Reed and G. Solomon. "Polynomial codes over certain finite fields." *Journal of the Society for Industrial and Applied Mathematics*, vol. 8, no. 2, pp. 300–304, 1960. [DOI 10.1137/0108018](https://doi.org/10.1137/0108018).
24. S. Schechter. "On the inversion of certain matrices." *Mathematics of Computation*, vol. 13, no. 66, pp. 73–77, 1959. [DOI 10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2).
25. D. G. Cantor. "On arithmetical algorithms over finite fields." *Journal of Combinatorial Theory, Series A*, vol. 50, no. 2, pp. 285–300, 1989. [DOI 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4).
26. S.-J. Lin, W.-H. Chung and Y. S. Han. "Novel polynomial basis and its application to Reed–Solomon erasure codes." *Proceedings of the IEEE Symposium on Foundations of Computer Science (FOCS)*, pp. 316–325, 2014. [arXiv:1404.3458](https://arxiv.org/abs/1404.3458).
27. D. Sejdinović, D. Vukobratović, A. Doufexi, V. Šenk, and R. J. Piechocki. Expanding window fountain codes for unequal error protection. In *Conference Record of the Forty-First Asilomar Conference on Signals, Systems and Computers (ACSSC)*, Pacific Grove, CA, November 4–7, 2007, pp. 1020–1024. [University of Bristol publication record](https://research-information.bris.ac.uk/en/publications/expanding-window-fountain-codes-for-unequal-error-protection-2/).
28. D. Sejdinović, D. Vukobratović, A. Doufexi, V. Šenk, and R. J. Piechocki. Expanding window fountain codes for unequal error protection. *IEEE Transactions on Communications*, 57(9):2510–2516, 2009. [doi:10.1109/TCOMM.2009.09.070616](https://doi.org/10.1109/TCOMM.2009.09.070616).
29. C. A. Taylor. *Serval, Unified Real-Time Streaming Packet Recovery*. PurrFEC software and technical documentation, 2026. [Source revision 2ab155c0](https://github.com/catid/serval/tree/2ab155c054eaaef731dd6adcfbc5b7103fdace39).
30. C. A. Taylor. Serval mathematical overview and chapter index, `math.md` and `math_details.md`, revision `2ab155c0`. [Mathematical overview](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/math.md).
31. C. A. Taylor. Serval mathematical foundations: `01-paradigms-and-tower.md` and `08-calibration-references-and-map.md` on unified `main` (`2ab155c0`), together with archived `b1f85771:docs/math/02-additive-fft-calculus.md`. [Mathematics directory](https://github.com/catid/serval/tree/2ab155c054eaaef731dd6adcfbc5b7103fdace39/docs/math).
32. C. A. Taylor. Serval archived subspace-Cauchy mathematical chapters (preserved on `archive/serval-v1` at `b1f85771`): `07-mode2-causal-streaming.md` and `07b-mode2-burst-and-state-details.md`. [Archived causal streaming chapter](https://github.com/catid/serval/blob/b1f857710eea0ffa8084c59398c610ad38960eeb/docs/math/07-mode2-causal-streaming.md).
33. C. A. Taylor. *Serval code-to-mathematics mapping*. `code_math.md`, Sections 1–6, revision `2ab155c0`. [Implementation map](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/code_math.md).
34. C. A. Taylor. Serval unified 22-function C99 interface and ISA audit. `include/serval/serval.h`, `include/serval/serval.hpp`, `src/serval_c.cpp` and `tests/audit_isa.py`. [Public C99 header](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/include/serval/serval.h).
35. C. A. Taylor. Serval mathematical foundations, Chapter 2, *Linear-Window Rolling and Tiny-Packet Streaming* (`docs/math/09-serval-v2-streaming.md`); see also `v2_primitives.cpp`, `r4_stream.cpp` and their headers. [Rolling and tiny-packet mathematics](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/docs/math/09-serval-v2-streaming.md).
36. C. A. Taylor. Serval rectangular receiver implementation, `src/internal/v2_stream/m2_dec.cpp` and `m2_dec.hpp`. [M2-DEC source](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/src/internal/v2_stream/m2_dec.cpp).
37. C. A. Taylor. Serval mathematical foundations, Chapter 3, *Multi-Tier Priority Streaming* (`docs/math/11-serval-v2-uep-streaming.md`). [UEP mathematics and wire specification](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/docs/math/11-serval-v2-uep-streaming.md).
38. C. A. Taylor. Serval UEP encoder, decoder and vector kernels. `src/internal/v2_stream/uep_stream.cpp`, `uep_stream.hpp` and the ISA-specific UEP translation units. [UEP implementation](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/src/internal/v2_stream/uep_stream.cpp).
39. C. A. Taylor. Serval compact tiny-packet burst engine and fixed-width SIMD kernels. Unified `T32` sources `t32_stream.cpp`, `v2_stream_scalar.cpp`, and `v2_stream_tiny_avx512_gfni.cpp` (revision `2ab155c0`), together with archived `T64` kernels at `b1f85771:src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp`. [Streaming implementation directory](https://github.com/catid/serval/tree/2ab155c054eaaef731dd6adcfbc5b7103fdace39/src/internal/v2_stream).
40. C. A. Taylor. Serval unified algebraic, frozen-window and streaming regression suites (revision `2ab155c0`): `tests/test_algebraic_theorems.cpp`, `tests/test_frozen_window.cpp` and `tests/test_stream.cpp`. [Unified test sources](https://github.com/catid/serval/tree/2ab155c054eaaef731dd6adcfbc5b7103fdace39/tests).
41. C. A. Taylor. Serval archived pre-unification fixed-window and streaming regression suites (preserved on `archive/serval-v1` at snapshot `b1f85771`): `tests/test_serval_r4_fixed_window_fixtures.cpp` and `tests/test_serval_v2_stream.cpp`. [Archived test sources](https://github.com/catid/serval/tree/b1f857710eea0ffa8084c59398c610ad38960eeb/tests).
42. C. A. Taylor. *ServalV2Bounds, Lean 4 Formalization of Streaming Erasure-Coding Bounds and Nonsingularity Proofs* (31 theorems). Standalone Palomar Registry branch `palomar/serval-streaming-mds` snapshot `82254713`, including `Challenge.lean`, `Solution.lean`, `AxiomAudit.lean`, `comparator.json`, and `formalization.yaml`. [Palomar formal proof package](https://github.com/catid/serval/tree/8225471385678874cebea06271baf2159ea874a7).
43. C. A. Taylor. Serval mathematical foundations, Chapter 4, *Machine-Checked Lean 4 Formalization (31 Proved Theorems)* (`docs/math/10-serval-v2-formal-proofs.md` and `proofs/serval_v2_bounds/`, revision `2ab155c0`). [Formal results and scope boundaries](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/docs/math/10-serval-v2-formal-proofs.md).
44. C. A. Taylor. Serval benchmark methodology, external competitor comparisons, measured performance and caller-workspace tables (revision `2ab155c0`). [BENCHMARKS.md](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/BENCHMARKS.md).
45. Serval archived subspace-Cauchy streaming benchmark data (measured at `4718188` and `f357118` via `4718188:bench/bench_rateless.cpp`; preserved at snapshot `b1f85771`). `results/serval_mode2_vs_cauchy.csv`, `serval_stream_m2_progressive.csv` and `serval_stream_m2_bursts.csv`. [Archived CSV directory](https://github.com/catid/serval/tree/b1f857710eea0ffa8084c59398c610ad38960eeb/results).
46. Serval consolidated streaming benchmark data. `results/serval_v2_benchmarks.csv` (115 active verified `M2`/`R4`/`T32` rows certified at code revision `f57a6a784314` via `2ab155c0:bench/bench_serval.cpp`; archived `T64` comparison rows recorded at `70152fc` via `70152fc:bench/bench_serval_v2.cpp`). [Benchmark CSV](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/results/serval_v2_benchmarks.csv).
47. Serval priority-video simulation. `simulations/uep_eval/results/` `r4_stage2_full_shootout_summary.csv` (recorded at `483d87d95b01`). Chronological budget implementation in `serval_uep_channel.hpp`. [Video simulation CSV](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv).
48. Serval UEP public-API throughput and SFU relay measurements. `r4_stage3_multi_isa_sr_ab.csv` (360 rows) and `r4_stage1_sfu_multistream.csv` (150 rows), certified at code revision `f57a6a784314` via `2ab155c0:simulations/uep_eval/serval_uep_sfu_bench.cpp` (archived SR4/SR6 comparison rows recorded at `dd8aced3c216`). [UEP measurements](https://github.com/catid/serval/tree/2ab155c054eaaef731dd6adcfbc5b7103fdace39/simulations/uep_eval/results).
49. Serval UEP generator matrix verification. `r4_stage1_track_b_matrices.csv`. [Minor enumeration results](https://github.com/catid/serval/blob/2ab155c054eaaef731dd6adcfbc5b7103fdace39/simulations/uep_eval/results/r4_stage1_track_b_matrices.csv).
50. C. A. Taylor. Serval algorithmic research and optimization records. `docs/ALGORITHMIC_OPTIMIZATIONS.md` and `docs/FUNDAMENTAL_ALGORITHMS.md` (revision `2ab155c0`). [Research and implementation documentation](https://github.com/catid/serval/tree/2ab155c054eaaef731dd6adcfbc5b7103fdace39/docs).
