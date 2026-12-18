# Serval: Code ↔ Math Cross-Reference

This document maps the implemented streaming algorithms and mathematical results of the [math_details.md](math_details.md) chapter suite (`docs/math/`, 5-minute overview in [math.md](math.md)) to their C++20/C99 realization: the public API, internal functions, SIMD kernels, wire structures, thresholds, tests, and data files. [math.md](math.md) and the [math_details.md](math_details.md) chapter suite (`docs/math/`) contain the mathematics; this file contains the implementation mapping and engineering details.

**Namespaces.** The primary C++ namespace is `serval` (umbrella header `include/serval.hpp`). `cheetah_rateless` is an unconditional, permanent alias of `serval`. The legacy alias `cheetah` is defined only when both `CHEETAH_RS_H` and `SERVAL_NO_CHEETAH_ALIAS` are undefined; a translation unit that includes Cheetah-RS *after* Serval must define `SERVAL_NO_CHEETAH_ALIAS` (`include/cheetah_rateless/types.hpp`). The module headers `include/serval/{types,tower,dispatch,workspace,thread_pool,stream}.hpp` forward to the implementation headers under `include/cheetah_rateless/`, `include/serval/serval.hpp` forwards to the umbrella, `include/serval.hpp` (`namespace serval::v2`) exposes C++20 aliases over the v2 streaming C99 types/helpers, and `include/serval/serval_c.h` holds the `101`-symbol C99 ABI declarations. Paths below name the implementation headers, where the declarations live.

---

## Table of Contents

1. [Causal Streaming Erasure Coding](#1-causal-streaming-erasure-coding)
2. [Tower Arithmetic](#2-tower-arithmetic)
3. [Additive FFTs](#3-additive-ffts)
4. [v1 Causal Sliding Window](#4-v1-causal-sliding-window)
5. [Calibration Data and Provenance](#5-calibration-data-and-provenance)
6. [Source Layout Summary](#6-source-layout-summary)
7. [Super-Block Folding, Tiny Windows & Short/Relative Frames](#7-super-block-folding-tiny-windows--shortrelative-frames)
8. [Large-Burst v1 Streaming Upgrades, 101-Export C99 ABI & Governance](#8-large-burst-v1-streaming-upgrades-101-export-c99-abi--governance)
9. [Hot/Cold Working-Set Split & Blocked Basis Conversion](#9-hotcold-working-set-split--blocked-basis-conversion)
10. [Serval v2 Streaming Engines and Kernel Map](#10-serval-v2-streaming-engines-and-kernel-map)

---

## 1. Causal Streaming Erasure Coding

| Theory reference ([Ch 1 §1](docs/math/01-paradigms-and-tower.md#1-causal-streaming-erasure-coding-from-first-principles)) | Code |
| :--- | :--- |
| [§1.1–§1.2](docs/math/01-paradigms-and-tower.md#11-streaming-vs-block-erasure-coding) Serval v1 causal subspace-Cauchy streaming | `serval::StreamEncoder` / `serval::StreamDecoder` (`include/cheetah_rateless/stream.hpp`, `src/internal/stream/stream_{encoder,decoder}.cpp`) |
| [§1.1](docs/math/01-paradigms-and-tower.md#11-streaming-vs-block-erasure-coding) Serval v2 streaming (`R4`/`R6` + `M2-DEC`, `T32`, experimental `T64`, `STREAM_UEP`) | `include/serval/serval_c.h` (`serval::v2` in `include/serval.hpp`), `src/internal/v2_stream/{r4_stream,m2_dec,t32_stream,t64_stream,uep_stream}.cpp` |
| End-to-end algebraic & differential tests | `tests/test_stream.cpp`, `tests/test_stream_algo_upgrades.cpp`, `tests/test_serval_v2_stream.cpp`, `tests/test_algebraic_theorems.cpp`, `tests/test_fuzz_differential.cpp` |
| Streaming competitor data | `results/serval_mode2_vs_cauchy.csv`, `results/competitors/mode2_streaming.csv`, `results/serval_v2_benchmarks.csv`, `results/competitors/siamese_progressive_fresh.csv`, `results/competitors/environment.txt` |

---

## 2. Tower Arithmetic

All field arithmetic is declared in `include/cheetah_rateless/tower.hpp`, which also defines the constant tables `kGf8Tables`, `kCantor8`, and `kTowerLchTables`. `src/internal/core/tower_tables.cpp` owns the shared split-nibble and affine tables and the lazily built $`\mathbb{F}_{2^{16}}`$ tables.

| Theory reference ([Ch 1 §2](docs/math/01-paradigms-and-tower.md#2-the-32-dimensional-iterated-artinschreier-tower)) | Code |
| :--- | :--- |
| [§2.1](docs/math/01-paradigms-and-tower.md#21-tier-1-the-base-field-its-f4-subfield-and-the-cantor-8-basis) base field, Cantor-8 basis | `kGf8Tables` (log/exp/inverse tables) and `kCantor8` (`include/cheetah_rateless/tower.hpp`); `gf8_nibble_tables()` (shared split-nibble tables used by the scalar kernels; the shuffle-based SIMD backends build private tables) |
| [§2.1](docs/math/01-paradigms-and-tower.md#21-tier-1-the-base-field-its-f4-subfield-and-the-cantor-8-basis) constant multiplication as a bit matrix | `gf8_affine_matrix(c)` — 64-bit matrices for the x86 affine-transform instruction (table below) |
| [§2.2](docs/math/01-paradigms-and-tower.md#22-tier-2-the-quadratic-extension-with-alpha--0x20) $`\mathbb{F}_{2^{16}}`$ tables, Karatsuba, twiddle classes | `gf16_log_exp_tables()` returning `Gf16LogExpTables` (`log_table[65536]`, `exp_table[131072]`); `Twiddle16Kind`, `Tower16Twiddle`; `gf16_inv_log` |
| [§2.3](docs/math/01-paradigms-and-tower.md#23-tier-3-the-iterated-extension-with-beta--0x2000) $`\mathbb{F}_{2^{32}}`$ inverse and three-logarithm product | `gf32_inv`, `gf32_mul_log` / `gf32_mul_log_with_tables` |
| [§2.4](docs/math/01-paradigms-and-tower.md#24-theorem-21-transform-subspace-full-horizon-and-triple-subfield-collapse) dimensions, indexing map, Theorem 2.1 | `kMaxTransformDim = 24` and `kMaxTowerDim = 32` (`include/cheetah_rateless/types.hpp`); `omega32` / `omega32_index`; `eval_s_omega`, `eval_s_gf32`; the 528 lower-triangle identities are a compile-time `static_assert(verify_tower_cantor32_constexpr())` |

**Affine-matrix orientation & `0x11D` GFNI mapping.** Under the x86 `gf2p8affineqb` instruction with immediate `0`, output bit $`i`$ is the parity of `M.byte[7 - i] & x`, where `M.byte[k] = (M >> 8k) & 0xFF`; for constant multiplication over primitive RS `0x11D`, bit $`k`$ of row `M.byte[7 - i]` equals bit $`i`$ of $`c \cdot x^k \pmod{\mathtt{0x11D}}`$. Planar GFNI constant multiplies run directly through `vgf2p8affineqb` with zero basis conversion, while variable-vector products conjugate `vgf2p8mulb` via the self-inverse Pascal involution `kPascalIso11B11D = 0xFFAACC88F0A0C080` ($`T^2 = I`$, `include/cheetah_rateless/tower.hpp:364`). Golden matrices (`0x00`, `0x01`, `0x02`, and `kPascalIso11B11D` involution are compile-time asserted next to an `0x83` multiplication test):

| Multiplier | `gf8_affine_matrix(c)` |
| :--- | :--- |
| `0x00` | `0x0000000000000000` |
| `0x01` | `0x0102040810204080` |
| `0x02` | `0x8001828488102040` |
| `0xD7` | `0xF7EF29A4BF7EFDFB` |

**Twiddle classes.** The 15 classes of [§2.2](docs/math/01-paradigms-and-tower.md#22-tier-2-the-quadratic-extension-with-alpha--0x20) are the enumerators of `Twiddle16Kind`: `Zero`, `One`, `Subfield`, `ImaginaryUnitW1`, `ImaginaryUnitK1`, `Imaginary`, `DiagonalUnit`, `DiagonalUnitK1`, `Diagonal`, `UnitK0K1`, `UnitK1K2`, `UnitK0`, `UnitK1`, `UnitK2`, `General`.

**Three-logarithm reduction.** The 131,072-entry exponential table makes a single conditional subtraction (`if (s >= 131070) s -= 65535`) sufficient for the exponent sum of [§2.3](docs/math/01-paradigms-and-tower.md#23-tier-3-the-iterated-extension-with-beta--0x2000); transform loops with hoisted twiddles pre-reduce $`(\log W_1 + \log \beta) \bmod 65535`$ once per group so inner sums stay below 131,070.

**Lazy table initialization.** The $`\mathbb{F}_{2^{16}}`$ tables (and the cached FWHT spectra in `src/internal/poly/locators.cpp`) are built once by one thread. Contenders spin for up to 64 iterations, then yield for 16 iterations (an OS yield, or a 1 µs sleep where only a sleep primitive is available), then sleep between readiness checks (100 µs on POSIX, 1 ms on Windows); targets without a detected OS wait primitive fall back to CPU relaxation. A ready hit is one acquire load. There is no `__cxa_guard` and no global constructor.

---

## 3. Additive FFTs

The per-backend kernels implement the `KernelTable` interface declared in `src/internal/kernels/kernels.hpp`; runtime selection lives in `src/internal/kernels/kernels_dispatch.cpp` and `src/cheetah_rateless_cpu.cpp`.

| Theory reference ([Ch 2 §3](docs/math/02-additive-fft-calculus.md#3-subfield-collapsed-additive-ffts-and-zero-multiply-calculus)) | Code |
| :--- | :--- |
| [§3.1](docs/math/02-additive-fft-calculus.md#31-the-lch-novel-basis-and-its-butterflies) butterflies, radix-2/4/8 | `KernelTable::ifft_gf{8,16,32}` and `fft_gf{8,16,32}`. The SIMD backends implement fused radix-4/8 slab kernels (`ifft_gf{8,16,32}_slab` in `kernels_avx512_gfni.cpp`, `kernels_ssse3.cpp`, `kernels_avx128.cpp`; `gfni_ifft_gf{8,16,32}_slab` in `kernels_avx2_gfni.cpp`); the scalar backend's `scalar_ifft_gf{8,16,32}_slab` (`kernels_scalar.cpp`) advance one radix-2 stage at a time |
| [§3.2](docs/math/02-additive-fft-calculus.md#32-theorem-31-per-stage-and-shifted-subfield-collapse) transforms $`\Phi_{16}`$, $`\Phi_{32}`$ | Called `PhiLCH16` and `PhiLCH32` in the sources and in Cheetah-RS |
| [Theorem 3.1](docs/math/02-additive-fft-calculus.md#32-theorem-31-per-stage-and-shifted-subfield-collapse) stage classification | `stage_tier_for_shift` (`include/cheetah_rateless/tower.hpp`) |
| [Theorem 3.1(3)](docs/math/02-additive-fft-calculus.md#32-theorem-31-per-stage-and-shifted-subfield-collapse) $`\mathbb{F}_{2^{16}}`$-input narrowing | `lch_fft_scalar_gf32_from_gf16(in16, out32, T, rel_shift)` (`src/internal/poly/poly_trees.hpp`); also `lch_fft_scalar_gf16`, `lch_ifft_scalar_gf16` |
| [§3.3](docs/math/02-additive-fft-calculus.md#33-zero-multiply-novel-basis-derivative) derivative, Lemma 3.1 | `KernelTable::deriv_novel_plane`; AVX-512 blocked helper `avx512_deriv_16rows_accum_impl` (`kernels_avx512.cpp`, `kernels_avx512_gfni.cpp`); 8-row blocks on AVX2 and 128-bit backends, 16-row blocks on NEON; scalar coefficient-array recursion `deriv_novel_scalar_{gf8,gf16,gf32}` / `deriv_novel_rec_t` (`src/internal/poly/poly_trees.cpp`, §9.2) |
| [§3.4](docs/math/02-additive-fft-calculus.md#34-subtree-skipping-evaluation-and-dense-subtree-promotion) one aligned coset, target sets | `fft_subcoset_gf*`, `fft_targets_gf*` |
| [§3.4](docs/math/02-additive-fft-calculus.md#34-subtree-skipping-evaluation-and-dense-subtree-promotion) input-pruned interpolation | `ifft_pruned_gf*` |
| [§3.5](docs/math/02-additive-fft-calculus.md#35-pure-xor-basis-conversion-newton-reciprocal-and-multipoint-evaluation) basis conversion, Proposition 3.2, Newton, multipoint | `novel_to_monomial_t`, `monomial_to_novel_t` (blocked in-place Taylor/Lucas-Zeta recursion `c2m_blocked_inplace_t` / `m2c_blocked_inplace_t`, §9.2), `SubproductTree`, adjoint evaluator `scalar_adjoint_eval_rec`, a translation-unit-local template in `serval::poly` (`src/internal/poly/poly_trees.cpp`) |

**Promotion predicates (AVX-512 backends).** An output-pruned target subtree of size $`n`$ with $`c`$ targets is promoted to a dense transform if $`c = n`$, or if $`4c \ge n`$ and both children hold at least $`\max(1, (n/2) \gg 3)`$ targets. On promotion, distinct source and work slabs fuse the first pass with the transfer; an aliased work slab uses the in-place kernel. A fully active input subtree takes the dense path immediately (also below $`n = 16`$); a partially active input-pruned subtree of size $`n \ge 16`$ is promoted to the fused slab kernels when $`n - \mathrm{valid} \lt 256`$, $`4 \cdot \mathrm{active} \ge n`$, and both children meet a floor of $`\lfloor 3(n/2)/4 \rfloor`$ (when one child is full and $`n \gt 256`$) or $`(n/2) \gg 3`$ otherwise. The 128-bit and NEON backends use the same input predicate.

**Row stride.** `alias_free_row_stride(L, 64)` rounds $`L`$ up to a multiple of 64 bytes and adds 64 more when the result is a multiple of 1 KiB (`include/cheetah_rateless/types.hpp`).

**Backends and register budgets.** Eight backends are implemented and the target-appropriate subset is compiled: AVX-512+GFNI, AVX-512, AVX2+GFNI, AVX2, AVX-128, SSSE3 (with PCLMULQDQ), ARM64 NEON, and portable scalar. The budgets documented in the kernel sources for the main hot loops are:

| Backend | Registers | Documented live registers |
| :--- | :---: | :--- |
| AVX-512+GFNI | 32 ZMM | GF8 fused radix-8 (one 64-byte stripe, all 7 twiddles hoisted): 15; GF16 fused radix-4 (all 9 Karatsuba twiddles hoisted): 20; 16-row derivative: about 20 (16 accumulators + 4 partner loads) |
| AVX-512 | 32 ZMM | GF8 fused radix-8 (7 nibble-table pairs hoisted): 26; GF16 fused radix-4 (9 table pairs hoisted): 30 |
| AVX2+GFNI | 16 YMM (VEX only) | Forward GF8 fused radix-8: 10; forward GF16 fused radix-4: 11 |
| AVX2 | 16 YMM | GF8 fused radix-4: at most 12; 8-row derivative: 9 |
| AVX-128, SSSE3, ARM64 NEON, scalar | 16 XMM / 32 Q / GPRs | See the header comments of `kernels_avx128.cpp`, `kernels_ssse3.cpp`, `kernels_neon.cpp`, `kernels_scalar.cpp`; NEON constant products use split-nibble lookups and general products use AdvSIMD `PMULL.P8` (non-Crypto `.8h`) with deferred 2-step `0x1D` reduction; scalar uses `gf8_nibble_tables()` |

The historical design analysis in [`docs/ALGORITHMIC_OPTIMIZATIONS.md`](docs/ALGORITHMIC_OPTIMIZATIONS.md) records why AVX-512 GF8 radix-16 was rejected: one stripe would fit in 32 registers, but it gives up two-stripe radix-8 instruction-level parallelism and touches 16 rows at once, which exceeds the 12-way L1d associativity when the row pointers alias to one set.

**Build audits.** Historical results are summarized in `README.md`; the AVX2 review identifies its Release object by SHA-256 `806b52c0b2157a86e6bc92f5def693c6b98aaf87636dcedc6c8ddaab09c8e89a`. In the audited GCC 13.3 and Clang 20.1.8 x86-64 Release builds, baseline translation units contained no disallowed instructions and the six specialized SIMD objects had no COMDAT groups; GCC 13.3 `-O3` produced no vector spills in the audited hot loops. For the AVX-512 sources, Clang 20.1.8 `-O3` records spills in the plain-AVX-512 GF32 radix-4 loops (`gf32_r4_{fwd,inv}_group`) and the out-of-place `gf32_r4_fwd_oop_group` of both AVX-512 backends, and in the GFNI GF16 out-of-place quarter kernel (`gf16_r4_quarter_oop_group`) — see the headers of `kernels_avx512.cpp` and `kernels_avx512_gfni.cpp`.

---

## 4. v1 Causal Sliding Window

### 4.1 Wire Format and Validation

`RepairHeader` (`include/cheetah_rateless/stream.hpp`; decoder-side validation in `src/internal/stream/stream_decoder.cpp`) is 32 bytes in native layout. `RepairHeader::validate` checks the fields structurally, and `RepairHeader::serialize` / `deserialize` produce and parse the 32-byte little-endian wire form for exchange between heterogeneous hosts.

| Bytes | Field | Rules |
| :--- | :--- | :--- |
| 0–7 | `win_start` | Inclusive window start |
| 8–15 | `win_end_exclusive` | Exclusive window end |
| 16–23 | `repair_seq` | Monotonic for encoder-generated repairs; the decoder accepts reordering |
| 24–27 | `repair_coord` | Coordinate *index*: below $`2^{16}`$ for the $`\mathbb{F}_{2^{16}}`$ field, below $`2^{24}`$ for $`\mathbb{F}_{2^{32}}`$; for a nonempty window, `repair_coord == (source_seq mod 32768)` must fail for every covered source sequence number (only the source sequence is reduced; e.g. `0x8000` passes for window `[0,1)`) |
| 28–29 | `flags` | Bit 0 is `kRepairFlagParityGf32`; all other bits must be 0 |
| 30–31 | `reserved` | Must be 0 |

Compact and relative forms (`include/cheetah_rateless/stream.hpp`; all omit `repair_seq`, which deserializes as 0 and is never read by the decoder):

| Form | Size | Rules |
| :--- | :--- | :--- |
| M2-Var anchored | 8, 10 or 12 bytes (GF16); 9, 11 or 13 bytes (GF32) | `serialize_compact` / `deserialize_compact`, `compact_serialized_size`. Applies when `is_canonical_anchored_repair()` holds: `validate()`, a window length of 1–16,384, and the parity anchor bit (`0x8000` for GF16, `0x800000` for GF32), which every encoder-generated repair satisfies. Tag byte: bits 7:6 hold the `win_start` width (4, 6 or 8 bytes), bit 5 the field, and bits 4:0 the low five bits of $`\mathrm{len} - 1`$. Next comes a 3-byte (GF16) or 4-byte (GF32) little-endian word holding `coord_low << 9`, with the high nine bits of $`\mathrm{len} - 1`$ in its low bits. `win_start` follows in the minimal width: 4 bytes below $`2^{32}`$, 6 below $`2^{48}`$, otherwise 8. Non-minimal widths are rejected |
| M2-Var general escape | 13 bytes (GF16), 14 bytes (GF32) | Tag `0xC0`, then 8-byte `win_start`, a 2-byte length field (bit 15 = GF32, low 15 bits = the actual window length, which may be 0), and a 2- or 3-byte `repair_coord`. Used for valid headers that are not canonical anchored; a canonical header sent through the escape is rejected |
| `StreamCompactFrame` | 5, 7 or 9 bytes (source); 8–14 bytes (repair) | Source tags `0xC1`–`0xC3` followed by a 4-, 6- or 8-byte sequence number (`source_serialized_size`; at most `kStreamMaxSequence`; widths must be minimal); repair tags `0x00`–`0xC0` as above; `0xC4`–`0xFF` rejected; `encoded_size_from_prefix` needs 1 byte, or 11 for `0xC0` |
| M2-R relative | 6 bytes (GF16), 7 bytes (GF32) (`kRelativeGf16Bytes`, `kRelativeGf32Bytes`) | `serialize_relative` / `deserialize_relative(in, min_win_start, max_win_start, out, consumed)`, only for canonical anchored repairs. Byte layout: (1) byte 0 holds the field bit (bit 7) and bits 0–6 of $`\mathrm{len} - 1`$; (2) byte 1 holds bits 7–13 of $`\mathrm{len} - 1`$ and, in bit 7, bit 0 of `r = win_start mod 2^18`; (3) bytes 2–3 hold bits 1–16 of `r`, little-endian; (4) the 2-byte (GF16) or 3-byte (GF32) little-endian tail holds `(coord_low << 1) \| (bit 17 of r)`. Decoding requires `min_win_start <= max_win_start` and `max_win_start - min_win_start < kRelativeMaxSpan` ($`2^{18}`$). It reconstructs `win_start = min_win_start + ((r - min_win_start) mod 2^18)`, rejects results outside the interval and 64-bit `win_start + len` overflow, and re-checks canonical anchoring. Because $`2^{18}`$ is a multiple of the 32,768-entry source domain, the transport must authenticate the interval for this specific datagram |
| `StreamShortFrame` (F1) | 2–9 bytes (source); 6–8 bytes (short repair), otherwise 8–14 bytes | `include/cheetah_rateless/stream.hpp`; `kMinBytes = 2`, `kMaxBytes = 14`. Source: tags `0xC4`, `0xC5`, `0xC6` followed by a 1-, 2- or 3-byte sequence number (2, 3 or 4 bytes), and the `StreamCompactFrame` tags `0xC1`–`0xC3` above that (5, 7 or 9 bytes); widths are minimal. Repair: when `is_short_repair()` holds (canonical anchored, GF16, window length at most 256, `win_start` below $`2^{32}`$), tags `0xC7`, `0xC8`, `0xC9` carry a 2-, 3- or 4-byte little-endian `win_start` (the minimal width) and a 3-byte little-endian word `((len - 1) & 0xFF) \| (coord_low << 8)` with bit 23 clear; any other valid header uses the M2-Var form. `repair_seq` is dropped. `encoded_size_from_prefix` needs 1 byte (11 for `0xC0`); `0xCA`–`0xFF` are rejected, and so is an M2-Var encoding of a header that has a short form |
| `StreamRelativeFrame` (F2) | 2 bytes (source); 5, 6 or 7 bytes (repair) | `include/cheetah_rateless/stream.hpp`; big-endian bit fields with the kind in the top bits of byte 0. `0` + 15-bit sequence (2-byte source); `11` + 15-bit `win_start` + 15-bit coordinate + 8-bit $`\mathrm{len} - 1`$ (5-byte GF16, window 1–256); `1000` + 15-bit `win_start` + 14-bit $`\mathrm{len} - 1`$ + 15-bit coordinate (6-byte GF16, window 257–16,384); `1010` + 15-bit `win_start` + 14-bit $`\mathrm{len} - 1`$ + 23-bit coordinate (7-byte GF32); `1001` and `1011` are reserved. Repairs must be canonical anchored. `deserialize(in, min_seq, max_seq, out, consumed)` rejects `max_seq < min_seq` before subtracting, then requires `max_seq - min_seq < 32768` (`kMaxSpan`), reconstructs `min_seq + ((low15 - min_seq) mod 2^15)` and rejects results beyond `max_seq`, sources above `kStreamMaxSequence`, `win_start + len` overflow, and a 6-byte GF16 repair whose window is at most 256. The coordinate fields carry `coord_low`; decoding restores the anchor bit (`0x8000` for GF16, `0x800000` for GF32) before re-checking canonical anchoring. Because $`2^{15}`$ equals the source domain, F2 is for transports that authenticate `[min_seq, max_seq]`; use F1 or M2-Var otherwise |

`RepairHeader::validate` additionally requires `win_end_exclusive >= win_start` and a window length below $`2^{15}`$. Decoder admission (`validate_repair_header`) further requires the configured parity field, a window length within the configured window and history ring, and the exact repair payload length. Repair payloads are $`2\lceil S/2 \rceil`$ bytes (`StreamParityField::GF16`, the default `kDefaultStreamParityField`) or $`4\lceil S/4 \rceil`$ bytes (`StreamParityField::GF32`). Encoder source sequence numbers are bounded by `kStreamMaxSequence` $`= 2^{64} - 33`$; `repair_seq` may reach $`2^{64} - 1`$, after which repair emission reports exhaustion.

### 4.2–4.4 Encoder

| Theory reference ([Ch 7 §5.2–§5.4](docs/math/07-mode2-causal-streaming.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization)) | Code (`src/internal/stream/stream_encoder.cpp`) |
| :--- | :--- |
| [Theorem 5.1](docs/math/07-mode2-causal-streaming.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization), chunk commit | `serval::StreamEncoder::add_source_packet`; schedule `StreamChunkSchedule::Flat256`. The production encoder cap is `compute_encoder_max_chunk`: 16 for $`W \le 128`$, and for $`W \ge 129`$ the configured cap limited to $`\mathrm{clamp}(\mathrm{floor\_pow2}(W/4), 64, 256)`$, which with the default cap gives 64 for $`W \le 511`$, 128 for $`512 \le W \le 1023`$ and 256 above. When $`W \le 128`$ and $`S \le 128`$, the E1 direct-Cauchy path (§7.2) bypasses chunks and banks entirely; the public `stream_effective_max_chunk_size` returns only the configured cap (e.g. 128 at $`W = 128`$, where the encoder uses 16) |
| [Theorem 5.2](docs/math/07-mode2-causal-streaming.md#53-theorem-52-the-single-read-weighted-fold) weighted fold & [§5.3.1](docs/math/07-mode2-causal-streaming.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) pacing | The 16-row coset accumulators. Eligible contiguous folds process the whole active width in one pass (`fold_superblock_run_contiguous`, §7.1); the compact descriptor path steps over column slabs of at most 4,096 bytes ($`\mathbb{F}_{2^{16}}`$) or 2,048 bytes ($`\mathbb{F}_{2^{32}}`$), clipping the last slab. One active coset per bank for $`W \le 1024`$, up to four above, and a deadline-paced next bank for $`W \ge 128`$ (`compute_use_next_bank`, off under E1; pacing in §7.1 and polynomial-domain pacing / multi-leaf fusion / deferred front drain in §8.3) |
| [§5.4](docs/math/07-mode2-causal-streaming.md#54-keyed-parity-cosets-and-the-88-f4-syzygy) keyed anchors | Coordinate generator in `include/cheetah_rateless/stream.hpp` |
| Emission | `StreamEncoder::emit_repair`, `emit_repair_batch`, `advance_window` |

### 4.5 Decoder

| Theory reference ([Ch 7 §5.5](docs/math/07-mode2-causal-streaming.md#55-the-three-stage-causal-decoder)) | Code (`src/internal/stream/stream_decoder.cpp`) |
| :--- | :--- |
| Stages 1–3 driver | `serval::StreamDecoder::add_source_packet`, `add_repair_packet`, `add_repair_batch`; `run_stage3` |
| Stage 3b, Theorem 5.3 & [§5.5.1](docs/math/07-mode2-causal-streaming.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `solve_dense_cauchy_block` (`stream_decoder.cpp:6013`): coset compression from $`E \ge 32`$ plus Wave-D 3-route accelerated burst solver (`4B.1`) and $`s_4`$-quotiented FWHT weights (`4B.2`, §8.1) |
| Stage 3c & [§5.5.2](docs/math/07-mode2-causal-streaming.md#552-bounded-active-state-partitioning-exiting-leaf-reversion-and-multi-step-modular-stride-learning) | `run_staircase_rref` (general bound $`\min(\mathrm{ring\_cap}, 1024)`$ via `compute_rref_limit`; persistent tableau $`\min(W, \mathrm{rref\_lim}, 512)`$ via `compute_prref_col_cap` / `compute_prref_row_cap`, `stream_decoder.cpp:492-518`, partitioned into `kHotEqCap = 64` / `kHotPrrefCap = 64` hot prefix + demand-paged cold tail, §9.1), the multi-block Schur path, the same-coordinate spanning forest and opt-in cycle check |
| Transactions, integrity & trust-transport default | `ComponentTx`, `EvictionTx`, `verify_candidates_before_commit`; `StreamConfig::verify_wire_consistency` (`include/cheetah_rateless/stream.hpp:178`, default `false` — trusts authenticated transport, skipping redundant all-known repair / duplicate source / duplicate active repair / overdetermined / fundamental-cycle payload re-verification in $`O(1)`$; toggle prospectively via `StreamDecoder::set_verify_wire_consistency` at `include/cheetah_rateless/stream.hpp:2295` / `stream_decoder.cpp:15645`; odd-$`S`$ zero-padding, empty-window zero payload, and header/bounds checks remain always fail-closed) |
| Recovery delivery | `StreamRecoverCallback` or `StreamDecoder::pop_recovered` |
| Rank-deficiency trace ([Ch 7 §5.5](docs/math/07-mode2-causal-streaming.md#55-the-three-stage-causal-decoder)) | The singular and full-rank determinants are checked in `tests/test_algebraic_theorems.cpp` (its stream payloads come from a seeded generator, so the literal right-hand sides and the [Ch 7 §5.3](docs/math/07-mode2-causal-streaming.md#53-theorem-52-the-single-read-weighted-fold) fold values `0x20B4` / `0xD9BC` are not asserted there); v1 streaming behavior in `tests/test_stream.cpp` |

### 4.6 v1 Streaming Workspace

The exact totals are `StreamEncoder::required_workspace_bytes`, `StreamEncoder::required_scratch_bytes`, `StreamDecoder::required_workspace_bytes`, and `StreamDecoder::required_scratch_bytes`. `StreamDecoder::required_workspace_bytes` sizes the history ring with `compute_ring_capacity` ($`\mathrm{next\_pow2}(\mathrm{clamp}(hW, 256, 65536))`$, $`h`$ = `decoder_history_windows`, default 2) and the equation store with `compute_max_active_eqs`: with $`c =`$ `decoder_max_active_repairs`, $`c = 0`$ selects $`\max(2W, 256)`$, $`1 \le c \le 65{,}536`$ selects $`\max(16, c)`$, and larger values are invalid. It also budgets the chunk transform caches and the recovery FIFO. On Linux, owned `Workspace` allocations of at least 2 MiB first try 2 MiB alignment and `madvise(MADV_HUGEPAGE)`, falling back to ordinary alignment (`src/workspace.cpp`). `required_scratch_bytes` comes from `compute_scratch_breakdown`:

```math
\mathrm{scratch} = \mathrm{align}_{64}\big( \mathrm{outer} + \max(\mathrm{stage12}, \mathrm{stage3}) + 4096 \big),
```

where `outer` covers admission buffers, the `ComponentTx` log, and the `EvictionTx` backup planes; `stage12` covers chunk cancellation; and `stage3` covers the Stage-3 headers plus the largest of the dense, elimination, Schur, and cycle-check scratch, and one-row candidate verification.

---

## 5. Calibration Data and Provenance

| Theory reference ([Ch 8 §6](docs/math/08-calibration-references-and-map.md#6-empirical-calibration-and-optimization-ledger)) | Source |
| :--- | :--- |
| [§6.1](docs/math/08-calibration-references-and-map.md#61-streaming-calibration-experiments) streaming calibration | `src/internal/core/thresholds.hpp` (`choose_parallel_plan`, `ccd_thread_cap`, `choose_mode2_chunk_policy`) and `compute_encoder_max_chunk` (`src/internal/stream/stream_encoder.cpp`) |
| [§6.2](docs/math/08-calibration-references-and-map.md#62-streaming-optimization-ledger) ledger | [`docs/ALGORITHMIC_OPTIMIZATIONS.md`](docs/ALGORITHMIC_OPTIMIZATIONS.md), `results/serval_mode2_vs_cauchy.csv`, `results/competitors/mode2_streaming.csv`, `results/serval_v2_benchmarks.csv`, and `results/competitors/siamese_progressive_fresh.csv` |

---

## 6. Source Layout Summary

| Path | Contents |
| :--- | :--- |
| `include/serval.hpp`, `include/serval/` | Public umbrella (`serval.hpp`, incl. `namespace serval::v2`) and per-module headers (C++20), plus the `101`-symbol C99 ABI header `serval_c.h` |
| `include/cheetah_rateless/` | Declarations: `types.hpp`, `tower.hpp`, `dispatch.hpp`, `workspace.hpp`, `thread_pool.hpp`, `stream.hpp` |
| `src/internal/core/` | Tower tables, FWHTs, thresholds |
| `src/internal/kernels/` | Eight SIMD/Scalar backends and runtime dispatch |
| `src/internal/poly/` | Subproduct trees, sparse trees, locators, basis conversion |
| `src/internal/stream/` | Serval v1 causal sliding-window encoder and decoder |
| `src/internal/v2_common/`, `src/internal/v2_stream/` | Serval v2 streaming engines (`M2-DEC`, `R4`/`R6`, `T32`, `T64`, `STREAM_UEP`) and per-ISA streaming kernels |
| `src/serval_c.cpp`, `src/serval_c_stream.cpp`, `src/serval_v2_c.cpp`, `cmake/c_api.cmake` | Pure-streaming C99 ABI implementation (`SERVAL_C_ABI_VERSION == 1`; exact **`101`** exported `serval_*` functions: `16` common/ISA/thread-pool + `67` v1 stream + `18` unified v2 streaming symbols) |
| `tests/`, `.github/workflows/ci.yml` | Unit, theorem, differential, adversarial, C99/C11 ABI tests, manifest-driven ELF/ABI/ARM64 auditor `tests/audit_isa.py`, and CI workflow `.github/workflows/ci.yml` |

---

## 7. Super-Block Folding, Tiny Windows & Short/Relative Frames

Throughout, $`w_s = s_s(x)`$ denotes the subspace polynomials at the evaluation point, computed as $`w_0 = x`$, $`w_{s+1} = w_s^2 \oplus w_s`$, and `kTowerLchTables.s_basis[s][p]` $`= s_s(v_p)`$.

### 7.1 v1 Encoder Super-Block Fold

The encoder's weighted fold is [Theorem 5.2](docs/math/07-mode2-causal-streaming.md#53-theorem-52-the-single-read-weighted-fold) with a shifted chunk origin, called "Theorem 4A" in the sources. A chunk of $`G = 2^g`$ rows at `base` lies in the aligned super-block of $`B`$ = `eff_max_chunk` rows that contains it, and its inverse transform $`\hat{d}`$ is taken at the shift $`\omega_{\mathrm{base} \bmod B}`$ (an $`\mathbb{F}_{2^8}`$ element). With $`h_c`$ the anchor relative to the chunk origin and $`h_B`$ the anchor relative to the super-block origin, the weights are

```math
\lambda_t = s_g(h_c)^{-1} \prod_{r=0}^{g-5} s_{4+r}(h_B)^{t_r}, \qquad p_j = \bigoplus_t \lambda_t\, \hat{d}_{16t+j},
```

and every chunk of the super-block shares the same final 16-point forward transform at shift $`h_B`$. Derivation: §6.3 of `docs/FUNDAMENTAL_ALGORITHMS.md`.

| Item | Math | Code (`src/internal/stream/stream_encoder.cpp`) |
| :--- | :--- | :--- |
| Shifted-origin fold weights | $`\lambda_t`$ above, built by doubling $`\lambda_{2^r + t} = \lambda_t\, s_{4+r}(h_B)`$ for $`t \lt 2^r`$ | `compute_fold_weights_gf16` / `_gf32` (`:453`, `:479`); `h_c = omega(anchor ^ (base & 32767))`, and `h_B` is the same with `base & 32767` rounded down to a multiple of $`B`$ (the super-block size, called `G` in the source comment) |
| `W3-ZM`: zero-merge at `cur_log = 4` | Each 16-row leaf $`u`$ is transformed on its own at shift $`\omega_{16u}`$; its weight is $`1 / s_4(h_B \oplus \omega_{16u}) = 1 / \big(s_4(h_B) \oplus s_4(\omega_{16u})\big)`$, and $`s_4(\omega_{16u}) \lt 256`$ is the same byte in $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ | `kS4LeafOffsets` (`:532`); `fill_superblock_curlog4_weights_gf16` / `_gf32` (`:537`, `:568`) with one `KernelTable::batch_inv_gf{16,32}` over all anchors and leaves; `transform_planes_curlog4_slab` (`:821`). `ChunkMeta::cur_log` records the transform granularity (0 = raw). Single-threaded, `merge_two_siblings` (`:1025`) and the `Flat256` branch of `try_promote_at_start` (`:1078`) only coalesce metadata (no butterfly stages); with a thread pool they run the merge stages to the full chunk size. The fold side selects `cur_log = 4` when `parallel_for` is disabled |
| `W3-E`: fused super-block fold | $`p_j = \bigoplus_{\mathrm{chunks}} \bigoplus_t \lambda^{(c)}_t \hat{d}^{(c)}_{16t+j}`$ over a contiguous run of chunks in one super-block, then one 16-point transform per anchor | `collect_chunk_superblock_run` (`:2235`, at most 16 groups); `compute_superblock_run_weights_gf16` / `_gf32` (`:1646`, `:1695`), which takes the `W3-ZM` path when every piece is at `cur_log = 4`; `fold_superblock_run_contiguous` (`:1818`): one `KernelTable::matmul_gf{16,32}` of (anchors × groups), or `scale` + `mul_add` for one anchor, then `fft_gf*` of size 16 at shift $`h_B`$. Compact-descriptor form: `prepare_superblock_fold_desc` (`:1746`). Callers: `fold_pieces_run_into_bank` (`:2179`), `fold_chunk_range_into_bank` (`:2273`), `rebuild_bank_full` (`:2335`), `drain_evict_into_bank` (`:2437`), which are also reached from `materialize_pending_front` and `step_next_bank_pacing` |
| `W3-A+`: pending-front reconstruction | When the window start enters a transformed pending chunk, split it dyadically at $`\min(\mathrm{align}_{16}(W_{\mathrm{start}}), \mathrm{end})`$ and undo only the merge stages above each surviving piece | `materialize_pending_front` (`:2736`). Branch A (`cur_log == 4`, `W3-ZM`): no un-merge stages; at most two 16-point forward transforms, on the straddling leaf and on the 16-row front survivor. Branch B (`cur_log > 4`): one parallel pass of top-down `bfly_r2_fwd_gf8`; surviving pieces of at most 32 rows return to raw, pieces of 64 or more stay transformed |
| `W3-C`: next-bank deadline pacing | With $`F`$ the super-blocks in the next bank's range, start the next bank once fewer than $`F + \mathrm{margin}`$ repairs remain in the active bank (margin 2 for $`F \le 6`$, else 4), and spread its folds over the remaining repairs | `count_superblocks_in_range` (`:1634`); `compute_pacing_threshold` (`:3355`: capped at 6 for $`W \le 256`$; with `eff_max_chunk >= 128`, at least 8 for $`513 \le W \le 1024`$ and $`\min(2F + 2, 36)`$ for $`W \gt 1024`$, $`F \le 32`$); `step_next_bank_pacing` (`:3387`) |
| `W3-F`: AVX-512+GFNI $`\mathbb{F}_{2^{16}}`$ matmul tile | 3-multiply Karatsuba over $`\mathbb{F}_{2^8}[x]/(x^2 + x + \alpha)`$ | `gfni512_matmul_gf16_tile_u<2, 4>` (`kernels_avx512_gfni.cpp:2621`): 4 destination rows × 128 bytes per iteration in 2,048-byte tiles, at most 27 ZMM registers; used by `gfni512_matmul_gf16` (`:2776`) when at least 4 rows remain after the 8-row tiles and the range is at least 128 bytes. The encoder reaches it with 4 anchors per bank (`compute_bank_m`, `:399`: 1 for $`W \le 1024`$, `kMaxBankCosets = 4` above) |

### 7.2 Tiny Windows, Short and Relative Frames, and C ABI

| Item | Math | Code |
| :--- | :--- | :--- |
| E1 direct-Cauchy encoder for $`W \le 128`$ and $`S \le 128`$ | $`P_r = \bigoplus_c D_c / (x_r \oplus y_c)`$ ([§5.1](docs/math/07-mode2-causal-streaming.md#51-the-causal-cauchy-parity-model)) evaluated directly, 4 repairs at a time: one batch inversion of the $`4 \times n`$ matrix $`x_r \oplus y_c`$, then one $`4 \times n`$ matrix product | Gate `compute_tiny_direct_cauchy` (`stream_encoder.cpp`: `window_size <= 128 && packet_bytes <= 128`), which also disables the coset banks, the next bank and the eviction stash. Source coordinates are cached on arrival (`TinyCoordBuf`); emitters `emit_tiny_direct_cauchy_gf16` / `_gf32`, `kTinyBatchRows = 4`, writing straight to the wire when `plane_bytes` is a multiple of 32 |
| E1 single-row kernel ("+K") | One destination row, all sources, two-way instruction-level parallelism | `gfni512_matmul_gf16_row1_64` / `_row1_32` (`kernels_avx512_gfni.cpp`) and `gfni_matmul_gf16_m1_32` / `_m1_64` (`kernels_avx2_gfni.cpp`), taken by `matmul_gf16` when there is one destination row of 32 or 64 bytes ($`\mathbb{F}_{2^{16}}`$ only) |
| F1 `StreamShortFrame` | | `include/cheetah_rateless/stream.hpp`; layout in §4.1 |
| F2 `StreamRelativeFrame` | 15-bit relative sequence numbers | `include/cheetah_rateless/stream.hpp`; layout in §4.1 |
| C ABI | | 12 framing exports in `include/serval/serval_c.h`: `serval_stream_short_frame_{size_from_prefix, source_size, repair_size, serialize_source, serialize_repair, deserialize}` and `serval_stream_relative_frame_{size_from_prefix, source_size, repair_size, serialize_source, serialize_repair, deserialize}` (both deserializers fill `serval_stream_compact_frame_t`), plus the `SERVAL_STREAM_FRAME_SHORT_*` and `SERVAL_STREAM_FRAME_RELATIVE_*` size macros |

---

## 8. Large-Burst v1 Streaming Upgrades, 101-Export C99 ABI & Governance

### 8.1 v1 Decoder: `4B.2`, `4B.1` Three-Route Burst Solver & `4B.4` Global Rolling `Q_gamma`

Implemented in `src/internal/poly/locators.cpp` and `src/internal/stream/stream_decoder.cpp` (`+0 B` scratch HWM; `-75..-272 KiB` net workspace RAM on eligible moderate-stride `is_global_q_fold_config` configs with `W >= 1,024` and `plane_stride <= 8,192 B`):

| Item | Math Link | Symbols & Verified Lines |
| :--- | :--- | :--- |
| `4B.2` $`s_4`$-quotiented log-domain FWHT (`GF16`, `E > 1,024`) | [§5.5.1 (1)](docs/math/07-mode2-causal-streaming.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `g_ks4_hat_gf16` (`locators.cpp:179`), `LocTraits<uint16_t>::cached_ks4_hat` (`:342`), `compute_cauchy_burst_weights_t` (`:1682`; Fastpath A 4,096-pt $`s_4`$-FWHT gated on `rem_x <= 96 && rem_y <= 96 && (rem_x + rem_y) * E <= 262,144` and Fastpath B 2-pass 65,536-pt FWHT at `:1845-2025`) |
| `4B.1` Route 1: Adaptive $`V_b`$ ($`b \in [4, 14]`$ GF16, $`[4, 13]`$ GF32) + Pure-XOR $`F'_u(y)`$ | [§5.5.1 (2)](docs/math/07-mode2-causal-streaming.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `solve_dense_cauchy_block` (`stream_decoder.cpp:6013`; adaptive $`V_b`$ selection & $`b = 4`$ rewind guardrail `:6201-6342, :7414-7839`; Step 2b pure-XOR shared-coset derivative `:7841-7878`; hooks-ON diag counters `kDiagAdaptiveVbSolves` `:282`, `kDiagSharedCosetDeriv` `:283`) |
| `4B.1` Route 2: $`s_4`$-quotient `SparsePayloadTree<GF>` + $`s_4`$-factored GF32 weights | [§5.5.1 (2)](docs/math/07-mode2-causal-streaming.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `try_s4_factored_weights_gf32` (`stream_decoder.cpp:6364-6581`), Route 2 dispatch (`:6344-6362, :6919-7412`, requiring `num_shared4 == 0` and calling `merge_sparse_payload_slab_{root_spectrum_,}gf{16,32}` with root-spectrum elision; counter `kDiagS4TreeSolves` `:284`) |
| `4B.1` Route 3: GF16 factored $`V_{15} = V_8(\mathbb{F}_{2^{16}}) \times V_7(\mathbb{F}_{2^8})`$ | [§5.5.1 (2)](docs/math/07-mode2-causal-streaming.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `stream_decoder.cpp:6583-6917` (`disjoint_halves` upper-half repairs; `256`-pt `ifft_gf16` → `128`-pt in-place `ifft_gf8`/`fft_gf8` → `256`-pt `fft_gf16` for `E >= 6,144` or scattered `E >= 2,048, K_x4 > 320`; counter `kDiagV8V7FactoredSolves` `:285`) |
| `4B.4` Global rolling 16-row survivor polynomial $`Q_\gamma(X)`$ | [§5.5.1 (3)](docs/math/07-mode2-causal-streaming.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `is_global_q_fold_config` (`stream_decoder.cpp:347`, `W >= 1,024` & `plane_stride <= 8192`, `chunk_cache_slots = 0`), `compute_s1_bank_count` (`:456`, target `{8, 16, 24}` halved under 1 MiB budget down to floor `4`, yielding $`M \in \{4, 6, 8, 12, 16, 24\}`$), `cancel_known_global_q_fold` (`:3664`, bitwise leaf reconciliation including damaged interior leaves with `>= 6` known rows, `s4_gamma0 ^ s4_u == 0` direct fallback, dead-lane `slot_q == 15` guard, `EvictionTx`-safe global-coord `IFFT4` leaf rollback/unpack/compare; counter `kDiagGlobalQFoldEvals` `:281`) |

### 8.2 Pure-Streaming C99 ABI (`101/101` Exports) & ELF / CI Governance

- **Pure-Streaming C99 ABI (`include/serval/serval_c.h`, `src/serval_c.cpp`, `src/serval_c_stream.cpp`, `src/serval_v2_c.cpp`, `cmake/c_api.cmake`):** Exports exactly **`101`** `SERVAL_C_API` functions verified 1-to-1 across header, sources, linker version script (`SERVAL_1.0`), and `tests/audit_isa.py`:
  - *Common / ISA / Thread Pool (`16` symbols):* `serval_abi_version`, `serval_version_string`, `serval_status_string`, `serval_tier_name`, `serval_isa_*` (8 functions), `serval_has_forced_isa`, and `serval_thread_pool_{create,destroy,num_threads}`.
  - *Serval v1 Streaming (`67` symbols):* `serval_stream_config_default`, `serval_stream_{encoder,decoder}_*`, `serval_stream_repair_header_*`, `serval_stream_{compact,short,relative}_frame_*`, and `serval_stream_decoder_{set,get}_verify_wire_consistency`.
  - *v2 Unified Streaming (`18` symbols):* `serval_wire_profile_name`, `14` unified `serval_stream_v2_*` functions covering `R4`/`R6`, `M2-DEC`, `T32`, experimental `T64`, and `STREAM_UEP` (with `tier` / `out_tier` folded directly into `add_source` and `pop_recovered`), plus `3` helper exports (`serval_stream_v2_repair_max_wire_bytes`, `serval_stream_v2_pack_uep_repair_ord`, `serval_stream_v2_uep_decoder_stats`).
- **ELF Purity Auditor & Governance:** `tests/audit_isa.py` parses `CMakeLists.txt` + `cmake/*.cmake` to audit all `21/21` baseline TUs (`0 tzcnt`, `0 f3 0f bc`, `0` VEX/EVEX/BMI/SSSE3/SSE4/AVX/`.init_array`, permitting baseline x86-64 SSE/SSE2), all `15/15` x86-64 SIMD leaves (`0` `.text` COMDAT, `0` weak `FUNC`), `0` Hooks-OFF symbol leaks across `.o`/`.a`/`.so`, exact `101/101` `@@SERVAL_1.0` `libserval.so` exports, and `--arm64-obj` ARMv8.0-A NEON purity.

### 8.3 v1 Encoder: Polynomial-Domain Super-Block Pacing & Multi-Leaf Fusion (`src/internal/stream/stream_encoder.cpp`)

All upgrades below preserve `+0 B` workspace/scratch (`sizeof(CosetBank) == 176` at `:620-621`, `sizeof(Impl) == 768` at `:6813-6815`, with `bank_right_rows` + `kBankSlidBit` / `kBankRightRowsMask` packed into `Impl`'s existing 2 B padding at `:908-910` and partial-block state packed into `CosetBank`'s 4 B tail at `:573-576`) and `0` wire/ABI changes:

| Item | Math Link | Symbols & Verified Lines (`src/internal/stream/stream_encoder.cpp`) |
| :--- | :--- | :--- |
| Zero-extra-FFT $`V_4`$ polynomial-domain super-block accumulation (`PartialPolyAcc`) | [§5.3.1 (1)](docs/math/07-mode2-causal-streaming.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) | `CosetBank::{partial_dir, has_poly_partial, partial_lo, partial_hi}` (`:576, :582, :598, :603`, `partial_dir in {3, 4}` for poly-L / poly-R); `poly_acc_available` (`:2935`: 1T contiguous fastpath, `bank_m == 1`, `W > 128`, `evict_row_cap >= 32`); `can_poly_acc_range` (`:2945`); `accumulate_poly_range` (`:2981`, writing directly into `dst_bank.planes[0]` when `direct_into_bank` / `has_written == 0` for `0` `memcpy`/`xor_buf`, else into reserved tail `evict_planes[evict_row_cap - 16 ..]`); `flush_poly_partial_into_bank` (`:3143`, single `fft_gf{16,32}(4)` + optional `xor_buf`); `complete_poly_partial_into_bank` (`:3206`); strict `evict_stash` disjointness guards in `record_retired_chunk_for_banks` (`:1702, :1734-1743`), `record_retired_pending_front` (`:1778, :1811-1820`), `retire_chunks_before` (`:1880-1886`), `drain_evict_into_bank` (`:3388, :3397`), and `sync_banks_retired` (`:4000, :4016`) |
| Multi-leaf super-block fusion & 1-emit deferred straddling-front cancellation (`W <= 128`) | [§5.3.1 (1)–(2)](docs/math/07-mode2-causal-streaming.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) | `fold_block_size` (`:1140`: aligns 16-row leaves to `min(256, ring_cap)` when `W <= 128` and `eff_max_chunk == 16`, with `chunk_block_offset` `:1148` / `chunk_block_coord` `:1156`); `struct DeferredFrontEmit` (`:3832`); `materialize_pending_front` (`:3848`, reporting actual work via `out_pf_work_rows` `:3849, :4159, :4246, :4390, :4399`; gated at `:7278-7288` on `count == 1`, `!parallel_for`, contiguous fastpath, `W <= 128`, `slot < 15`, and at `:4103-4161` on `pf.size == 16`, `evict_count == 0`, moving `pf`'s $`\tilde{D}`$ into `evict_planes[0..15]` for next-slot drain while `emit_same_batch_repairs` `:6417-6472` cancels the `<= 15` expired prefix rows directly) |
| Terminal-slot direct singleton folding & lazy right-leaf deferral | [§5.3.1 (3)](docs/math/07-mode2-causal-streaming.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) | `ensure_active_bank_ready` (`:4407`): `is_terminal_singleton` (`:4409, :4481-4539`, set at `:6425-6427` on slot 15 / `m == 1` to apply `<= 32` raw right-delta rows via one `1 x delta` `matmul_gf{16,32}` directly into slot 15); `allow_defer_right_leaf` (`:4410, :4547-4554`, set at `:6428-6434` on `W in [513, 1024]` busy `pf` slots) propagating `active_right_deferred` (`:6411, :6473-6482`) into `step_next_bank_pacing` (`:4737, :4741, :4772, :5479`) and `emit_same_batch_repairs` (`:6392`, `tail_count <= 46 <= 48`, `mat[kStreamCosetSize * 30u]` at `:6568, :6600`); sliding tracker `current_bank_right_rows` / `add_bank_right_rows` (`:1121-1138`) |

---

## 9. Hot/Cold Working-Set Split & Blocked Basis Conversion

### 9.1 v1 Decoder: Hot/Cold Working-Set Split, Bounded Scratch, Exiting-Leaf Reversion & Multi-Step EMA

Implemented in `src/internal/stream/stream_decoder.cpp` (`0` wire/ABI changes, `+0 B` `required_scratch_bytes` HWM, zero heap allocations, `reset()` writes zero bytes in the cold tail):

| Item | Math Link | Symbols & Verified Lines (`src/internal/stream/stream_decoder.cpp`) |
| :--- | :--- | :--- |
| Contiguous Hot/Cold persistent `dec_ws` physical split | [§5.5.2 (1)](docs/math/07-mode2-causal-streaming.md#552-bounded-active-state-partitioning-exiting-leaf-reversion-and-multi-step-modular-stride-learning) | `kHotEqCap = 64u` (`:110`), `kHotPrrefCap = 64u` (`:111`); hot augmented `[A \| T]` `prref` planes (up to `2 * 64 * 64 = 8,192 B` per byte plane -> up to `16 KiB` GF16 / `32 KiB` GF32, capped by `hot_prref_{row,col}_cap`) + `hot_eq_planes` + hot prefix `[0..hot_eq_cap-1]` of `active_list`/`eqs` laid out contiguously ahead of the untouched demand-paged cold tail (`cold_free_stack`, `cold_eq_planes`, `cold_prref_*`) in `StreamDecoder::required_workspace_bytes` (`:14996-15140`) and `StreamDecoder::reset` (`:15153-15634`, zero cold-tail writes) |
| Priority slot reclamation & split row addressing | [§5.5.2 (1)](docs/math/07-mode2-causal-streaming.md#552-bounded-active-state-partitioning-exiting-leaf-reversion-and-multi-step-modular-stride-learning) | `hot_free_stack[kHotEqCap]` (`:1351`), `cold_free_stack` (`:1353`), lazy watermark `next_fresh_eq` (`:1355`); `eq_plane_row(eq_idx, q)` (`:1434`, `const` overload `:1442`), `pop_free_eq` (`:1450`, hot stack → fresh hot → cold stack → fresh cold), `push_free_eq` (`:1466`), `remove_free_eq_if_present` (`:1478`) |
| Hot/cold persistent RREF routing & lossless promotion | [§5.5.2 (1)](docs/math/07-mode2-causal-streaming.md#552-bounded-active-state-partitioning-exiting-leaf-reversion-and-multi-step-modular-stride-learning) | `bind_prref_storage(bool use_hot)` (`:1498`), lossless `promote_hot_prref_to_cold()` (`:1520`), `invalidate_prref()` (`:1986`, unconditionally re-binding hot via `bind_prref_storage(true)` at `:1999` so `!prref_valid ==> prref_is_hot` holds after invalidation and at every stable exit; during a cold rebuild/update `prref_valid` is temporarily cleared at `:8397` while mutating `cold_prref_*`, with any abort re-binding hot via `invalidate_prref()`); `run_staircase_rref_persistent` (`:8236`) sets `want_hot = !has_cold_prref \|\| (E <= hot_prref_col_cap)` (`:8263`), allocates scratch with target strides before mutating `prref`, promotes `hot -> cold` only on verified `cache_hit` (`:8354`), and binds `want_hot` on miss (`:8373`); `run_staircase_rref` (`:8832`) takes ephemeral scratch-only RREF whenever `E > prref_col_cap \|\| min(m, E) > prref_row_cap`, never faulting cold `prref` |
| Bounded hot transient `dec_sc` & `kHotUnkCap` rewind | [§5.5.2 (1)](docs/math/07-mode2-causal-streaming.md#552-bounded-active-state-partitioning-exiting-leaf-reversion-and-multi-step-modular-stride-learning) | `ingest_repair_batch_typed` (`:13792`): `hot_outer = (count == 1u) && (num_active < hot_eq_cap)` (`:13818`) bounds `outer_eq_cap = hot_eq_cap`, `outer_rec_cap = min(hot_eq_cap, ring_cap)`, `tx_log_cap = 3 * hot_eq_cap`, `tx_max_xor = hot_eq_cap`, and lazy `ensure_ev_tx_buffers` (`ev_reuse_cap = 0u`, `ev_eq_cap = max(num_active, 1)`, `ev_slot_cap = min(num_active + 1, chk_batch)` at `:13845-13900`); `ingest_source_typed` (`:13578`) bounds `newly_recovered`/`deg1_buf` when `hot_src_outer = (num_active <= hot_eq_cap)` (`:13642`); `run_stage3` (`:11378`, `kHotUnkCap = 128u` at `:11426`) and `run_stage3_transactional` (`:13012`, `kHotUnkCap = 128u` at `:13111`) attempt bounded `U_all`/`U_part` allocation first and rewind/retry at `ring_cap` on saturation, threading `newly_recovered_cap` across all recovery push sites |
| Cache-bounded L1d-hot exiting-leaf RAW reversion | [§5.5.2 (2)](docs/math/07-mode2-causal-streaming.md#552-bounded-active-state-partitioning-exiting-leaf-reversion-and-multi-step-modular-stride-learning) | Inside `cancel_known_global_q_fold` (`:3664`), after each `rem_ops` eviction fold batch when `1 MiB < ring_bytes <= 4 MiB` (`:4181`), calls `ensure_leaf_raw(rop.lf)` (`:1626`, invoked at `:4196`) for exiting intact leaves (`rop.base < win_start && leaf_is_ifft(rop.lf)`) not referenced by any predicted future bank `s1_banks[1..s1_bank_count-1]` |
| `skipped_cosets` modular-step EMA protection | [§5.5.2 (3)](docs/math/07-mode2-causal-streaming.md#552-bounded-active-state-partitioning-exiting-leaf-reversion-and-multi-step-modular-stride-learning) | `coset_step_confirmed` (`:1365`), `ema_step_per_gamma` (`:1368`), and `cancel_known_into_planes` (`:4585-4623`): ignores out-of-order regressing windows (`win_end < last_gamma_win_end`), detects `skipped_cosets = k in [2..8]` when `((k * learned_coset_step) & kCosetMask) == delta` (`:4589-4601`, gated on `coset_step_confirmed \|\| ((delta & 1u) == 0u)`), and normalizes `(win_end - last_gamma_win_end) / skipped_cosets` before updating `ema_step_per_gamma` |

### 9.2 Blocked Taylor Basis Conversion & Recursive Scalar Derivative

Implemented in `src/internal/poly/poly_trees.{hpp,cpp}` (`+0 B` scratch, bit-exact across all tiers):

| Item | Math Link | Symbols (`src/internal/poly/poly_trees.{hpp,cpp}`) |
| :--- | :--- | :--- |
| Blocked `+0 B` Taylor / Lucas-Zeta basis conversion | [Proposition 3.2](docs/math/02-additive-fft-calculus.md#35-pure-xor-basis-conversion-newton-reciprocal-and-multipoint-evaluation) | `basis_xor_elems_t`, `c2m_leaf16_t` / `m2c_leaf16_t`, `taylor_expand_blocked_t`, `taylor_unexpand_blocked_t`, `c2m_blocked_inplace_t`, `m2c_blocked_inplace_t`, `novel_to_monomial_gf{8,16,32}` / `monomial_to_novel_gf{8,16,32}` |
| Zero-scratch recursive SIMD scalar novel derivative | [§3.3](docs/math/02-additive-fft-calculus.md#33-zero-multiply-novel-basis-derivative) | `deriv_novel_scalar_{gf8,gf16,gf32}`, `deriv_novel_rec_t`, `deriv_novel_scalar_t` |

---

## 10. Serval v2 Streaming Engines and Kernel Map

This section maps the **Serval v2** streaming engines ([Ch. 9](docs/math/09-serval-v2-streaming.md), [Ch. 10](docs/math/10-serval-v2-formal-proofs.md) & [Ch. 11](docs/math/11-serval-v2-uep-streaming.md)) and their multi-ISA SIMD kernels (`101` C99 ABI exports total, with `tests/audit_isa.py --arm64-obj` auditing baseline AArch64 ELF objects for zero Crypto/SVE/DOTPROD/RCpc2/FP16 leaks).

### 10.1 Streaming Engines (`M2-DEC`, `R4`/`R6`, `T32`/`T64`, `STREAM_UEP`)

| Algorithm / Mechanism | Math Link | Symbols (`src/internal/v2_*`) |
| :--- | :--- | :--- |
| `R4`/`R6` profile table (`W in {64, 128, 1024, 4096, 8192, 16384}`) | [§9.3](docs/math/09-serval-v2-streaming.md#93-r4--r6-steady-state-linear-window-repair-law) | `v2_common/v2_primitives.cpp` (`W in {4096, 8192, 16384}` share $`L = 255 = 51 \cdot 5`$, $`B = 68`$, $`N = 229`$, `r4_bank_base_freq`) |
| `R4`/`R6` 2-bank physical cursor, fused `r_delay == 0` 1-pass `add_source` & lazy full-scan | [§9.3 (1)–(3)](docs/math/09-serval-v2-streaming.md#93-r4--r6-steady-state-linear-window-repair-law) | `v2_stream/r4_stream.cpp`: `r4_encoder_add_source`, `r_delay == 4` fused steady-state, outlined 1-pass zero-copy `r_delay == 0` steady-state (`stream_r4_add_src_r0_fused`), `r4_encoder_emit_repair`, lazy full-scan `SERVAL_V2_FLAG_LAZY_FULL_SCAN` |
| `M2-DEC` rectangular $`\mathbb{F}_{2^{32}}`$ RREF, $`A`$-scaled folding hysteresis, `known_contig_end` & `+0 B` lazy replay horizon | [§9.2](docs/math/09-serval-v2-streaming.md#92-m2-dec-rectangular-gf232-sliding-window-decoder) | `v2_stream/m2_dec.cpp`: `known_contig_end` / `advance_known_contig_end`, $`A`$-scaled fold/unfold hysteresis `fold_thresh_x8 = (A * 72) / 17` / `unfold_thresh_x8 = (A * 104) / 17`, zero-SWAR `~0ULL` known-mask scan, `+0 B` `SERVAL_V2_FLAG_M2_LAZY_HORIZON` / `effective_lazy_horizon` / maturity replay, `m2_decoder_add_source` |
| `T32` & `T64` factored shifted-Cauchy inverse fastpath & zero-roundtrip complete-burst commit | [§9.4](docs/math/09-serval-v2-streaming.md#94-t32-67-b--t64-tiny-variable-length-burst-codecs) | `v2_stream/t32_stream.cpp` (direct 0/1-unknown solve via `kT32ShiftT ^ min_body_z`, complete-burst direct commit) & `v2_stream/t64_stream.cpp` (direct 0/1-unknown solve via `(1ULL << 63) ^ min_body_z`, complete-burst direct commit) |
| `STREAM_UEP` variable-length planar slots, 16 B `CRC-16/CCITT` framing, nested `HIGH`/`MID`/`LOW` EGS equations, Jeff Reid `SR4`/`SR6` RS cohorts & 2-stage H-first Schur RREF | [Ch. 11 (§11.1–§11.4)](docs/math/11-serval-v2-uep-streaming.md) | `v2_stream/uep_stream.{hpp,cpp}`: `kNormCauchy24x4` / `kNormCauchy15x240`, `kSrRem` (`g_4`, `g_6` — Correspondence with Jeff Reid `<jeffareid@jeffareid.net>`), `uep_cauchy_coeff_gf{16,32}`, always-tiered zero-copy slot packing (`pack_tiered_logical_to_slot` / `validate_and_unpack_tiered_slot`), `effective_uep_law`, `compute_uep_hdr_crc16`, 2-stage H-first Schur repivoting, `handle_indep_clash`, `project_expired_vars` |

### 10.2 Streaming Multi-ISA SIMD Kernels & Lean 4 Proof Suite

| Kernel / Artifact Family | Math Link | Symbols (`src/internal/v2_stream/` & `proofs/`) |
| :--- | :--- | :--- |
| GFNI `T32`/`T64` factored inverse & pure-SIMD twiddle transpose | [§9.4](docs/math/09-serval-v2-streaming.md#94-t32-67-b--t64-tiny-variable-length-burst-codecs) | `v2_stream/v2_stream_tiny_avx512_gfni.cpp` (`kPascalIso11B11D`, `T32` 3-`vgf2p8affineqb` & `T64` 4-`vgf2p8affineqb` factored inverse with `0` spills, 4-ZMM $`8 \times 4`$ transpose, `r0_fused`, paired patching) & `v2_stream/v2_stream_tiny_avx2_gfni.cpp` (4-YMM $`4 \times 4`$ transpose, factored inverse via `vgf2p8affineqb`, `r0_fused`, paired patching) |
| Non-GFNI hoisted-LUT & `__mmask64` plain `AVX-512` streaming kernels | [§9.2–§9.4](docs/math/09-serval-v2-streaming.md#92-m2-dec-rectangular-gf232-sliding-window-decoder) | `v2_stream/v2_stream_avx512.cpp` (`Avx512NibbleOps`, `vpternlogq` `madd_split_both`) & `v2_stream/v2_stream_nibble_impl.hpp` (`impl_tiny_{scale,dot}_gf{32,64}_64b*`, 3-src/2-src hoisted-LUT `impl_stream_dot_gf16_1dst`, 1-pass `d = 3`/`5` `impl_stream_m2_eval_cache*`, `impl_stream_r4_add_src_r0_fused`, `impl_stream_m2_patch_{pair_unfolded,folded_d5}`, alias-safe hoisted-9-LUT `impl_stream_{dot,mul_add}_gf32_*`); runtime dispatch in `v2_stream/v2_stream_kernels_dispatch.hpp` & `v2_stream/v2_stream_dispatch.cpp` (plus `v2_stream_{avx2,ssse3,neon,scalar}.cpp`) |
| Dedicated UEP multi-ISA SIMD kernels (`SR4` 4-Vec `AVX-512` / 2-Vec `AVX2` & `SR6` 2-Vec `AVX-512` / 1-Vec `AVX2` retimed recurrence, `GF(2^8)` Norm-Cauchy fused dot & strided `GF(2^32)` dot) | [§11.2](docs/math/11-serval-v2-uep-streaming.md#112-multi-field-uep-generator-families--self-reciprocal-rs-cohorts) | `v2_stream/v2_stream_uep_avx512_gfni.cpp` & `v2_stream/v2_stream_uep_avx2_gfni.cpp` (isolated from EP `v2_stream_tiny_*` TUs) + `v2_stream/v2_stream_{avx512,avx2,ssse3,neon,scalar}.cpp` (`dispatch_stream_uep_sr{4,6}_gf8` / `stream_uep_sr{4,6}_gf8_*`, `fused_dot_1dst_gf8` in `uep_stream.cpp`, `dispatch_stream_uep_dot_gf32_1dst` / `stream_uep_dot_gf32_1dst_*`; zero vector spills) |
| Formal proof suite (27 machine-checked Lean 4 theorems) | [Ch. 10](docs/math/10-serval-v2-formal-proofs.md) | `proofs/serval_v2_bounds/README.md` (incl. 8 `ShiftedCauchy.lean` trace-mismatch theorems directly backing `T32` and `T64`) |
