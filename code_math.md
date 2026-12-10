# Serval: Code ↔ Math Cross-Reference

This document maps the implemented algorithms and selected mathematical results of [math.md](math.md) to their C++ realization: the public API, internal functions, kernels, wire structures, thresholds, tests, and data files. It was verified against commit `3b92dd0`. The emission rows in §4.2 and §4.6 were re-verified after commit `5b7f3d6`, against the change that promotes sequential single-packet emission into `dfs_dual_`. The compact framing (§4.1, §5.1), cache-policy (§4.2, §4.8) and sparse-merge tiling (§4.8) entries were verified against the working tree after commit `1bb5300`. [math.md](math.md) contains only the mathematics; this file contains only the mapping and the implementation-specific details that the mathematics deliberately omits.

**Namespaces.** The primary C++ namespace is `serval` (umbrella header `include/serval.hpp`). `cheetah_rateless` is an unconditional, permanent alias of `serval`. The legacy alias `cheetah` is defined only when both `CHEETAH_RS_H` and `SERVAL_NO_CHEETAH_ALIAS` are undefined; a translation unit that includes Cheetah-RS *after* Serval must define `SERVAL_NO_CHEETAH_ALIAS` (`include/cheetah_rateless/types.hpp`). The module headers `include/serval/{types,tower,dispatch,workspace,thread_pool,fountain,stream}.hpp` forward to the implementation headers under `include/cheetah_rateless/`, `include/serval/serval.hpp` forwards to the umbrella, and `include/serval/serval_c.h` holds the C ABI declarations. Paths below name the implementation headers, where the declarations live.

---

## Table of Contents

1. [Rateless and Causal Erasure Coding](#1-rateless-and-causal-erasure-coding)
2. [Tower Arithmetic](#2-tower-arithmetic)
3. [Additive FFTs](#3-additive-ffts)
4. [Mode 1 Block Fountain](#4-mode-1-block-fountain)
5. [Mode 2 Sliding Window](#5-mode-2-sliding-window)
6. [Calibration Data and Provenance](#6-calibration-data-and-provenance)
7. [Source Layout Summary](#7-source-layout-summary)

---

## 1. Rateless and Causal Erasure Coding

| math.md item | Code |
| :--- | :--- |
| [§1.2](math.md#12-polynomial-evaluation-and-the-exact-mds-rateless-guarantee) Mode 1 code polynomial, coordinates $`[0, K)`$ and $`[T, 2^{32})`$ | `serval::FountainEncoder` / `serval::FountainDecoder` (`include/cheetah_rateless/fountain.hpp`; coordinate rules in the header's leading comment); `FountainEncoder::repair_packet_id`, `is_valid_packet_id`, `packet_id_to_coord64` |
| [Theorem 1.1](math.md#12-polynomial-evaluation-and-the-exact-mds-rateless-guarantee) exact-MDS factorization | Exercised end to end by `tests/test_fountain.cpp`, `tests/test_algebraic_theorems.cpp`, and `tests/test_fuzz_differential.cpp` |
| [§1.3](math.md#13-block-setup-per-repair-work-and-measured-crossovers) competitor figures | `results/competitors/mode1_fountain.csv` (setup, encode, decode), `results/competitors/mode1_montecarlo.csv` (RaptorQ and Wirehair trials), `results/baseline_pre_opt/serval_montecarlo.csv` (Serval `0 / 10,000` cohorts), `results/competitors/serval_mode1.csv` as of commit `3b92dd0` (Serval rates, including the $`99\%`$ rows), `results/competitors/environment.txt` (host, toolchain, competitor revisions) |

---

## 2. Tower Arithmetic

All field arithmetic is declared in `include/cheetah_rateless/tower.hpp`, which also defines the constant tables `kGf8Tables`, `kCantor8`, and `kTowerLchTables`. `src/internal/core/tower_tables.cpp` owns the shared split-nibble and affine tables and the lazily built $`\mathbb{F}_{2^{16}}`$ tables.

| math.md item | Code |
| :--- | :--- |
| [§2.1](math.md#21-tier-1-the-base-field-its-f4-subfield-and-the-cantor-8-basis) base field, Cantor-8 basis | `kGf8Tables` (log/exp/inverse tables) and `kCantor8` (`include/cheetah_rateless/tower.hpp`); `gf8_nibble_tables()` (shared split-nibble tables used by the scalar kernels; the shuffle-based SIMD backends build private tables) |
| [§2.1](math.md#21-tier-1-the-base-field-its-f4-subfield-and-the-cantor-8-basis) constant multiplication as a bit matrix | `gf8_affine_matrix(c)` — 64-bit matrices for the x86 affine-transform instruction (table below) |
| [§2.2](math.md#22-tier-2-the-quadratic-extension-with-alpha--0x20) $`\mathbb{F}_{2^{16}}`$ tables, Karatsuba, twiddle classes | `gf16_log_exp_tables()` returning `Gf16LogExpTables` (`log_table[65536]`, `exp_table[131072]`); `Twiddle16Kind`, `Tower16Twiddle`; `gf16_inv_log` |
| [§2.3](math.md#23-tier-3-the-iterated-extension-with-beta--0x2000) $`\mathbb{F}_{2^{32}}`$ inverse and three-logarithm product | `gf32_inv`, `gf32_mul_log` / `gf32_mul_log_with_tables` |
| [§2.4](math.md#24-theorem-21-transform-subspace-full-horizon-and-triple-subfield-collapse) dimensions, indexing map, Theorem 2.1 | `kMaxTransformDim = 24` and `kMaxTowerDim = 32` (`include/cheetah_rateless/types.hpp`); `omega32` / `omega32_index`; `eval_s_omega`, `eval_s_gf32`; the 528 lower-triangle identities are a compile-time `static_assert(verify_tower_cantor32_constexpr())` |

**Affine-matrix orientation.** Under the x86 `gf2p8affineqb` instruction with immediate `0`, output bit $`i`$ is the parity of `M.byte[7 - i] & x`, where `M.byte[k] = (M >> 8k) & 0xFF`; for constant multiplication, bit $`k`$ of row `M.byte[7 - i]` equals bit $`i`$ of $`c \cdot x^k`$. Golden matrices (`0x00`, `0x01`, `0x02` are compile-time asserted next to an `0x83` multiplication test):

| Multiplier | `gf8_affine_matrix(c)` |
| :--- | :--- |
| `0x00` | `0x0000000000000000` |
| `0x01` | `0x0102040810204080` |
| `0x02` | `0x8081028488102040` |
| `0xBC` | `0x9AAE5D21D9B366CD` |

**Twiddle classes.** The 15 classes of [§2.2](math.md#22-tier-2-the-quadratic-extension-with-alpha--0x20) are the enumerators of `Twiddle16Kind`: `Zero`, `One`, `Subfield`, `ImaginaryUnitW1`, `ImaginaryUnitK1`, `Imaginary`, `DiagonalUnit`, `DiagonalUnitK1`, `Diagonal`, `UnitK0K1`, `UnitK1K2`, `UnitK0`, `UnitK1`, `UnitK2`, `General`.

**Three-logarithm reduction.** The 131,072-entry exponential table makes a single conditional subtraction (`if (s >= 131070) s -= 65535`) sufficient for the exponent sum of [§2.3](math.md#23-tier-3-the-iterated-extension-with-beta--0x2000); transform loops with hoisted twiddles pre-reduce $`(\log W_1 + \log \beta) \bmod 65535`$ once per group so inner sums stay below 131,070.

**Lazy table initialization.** The $`\mathbb{F}_{2^{16}}`$ tables (and the cached FWHT spectra of [§4.5](math.md#45-erasure-and-repair-locators)) are built once by one thread. Contenders spin for up to 64 iterations, then yield for 16 iterations (an OS yield, or a 1 µs sleep where only a sleep primitive is available), then sleep between readiness checks (100 µs on POSIX, 1 ms on Windows); targets without a detected OS wait primitive fall back to CPU relaxation. A ready hit is one acquire load. There is no `__cxa_guard` and no global constructor.

---

## 3. Additive FFTs

The per-backend kernels implement the `KernelTable` interface declared in `src/internal/kernels/kernels.hpp`; runtime selection lives in `src/internal/kernels/kernels_dispatch.cpp` and `src/cheetah_rateless_cpu.cpp`.

| math.md item | Code |
| :--- | :--- |
| [§3.1](math.md#31-the-lch-novel-basis-and-its-butterflies) butterflies, radix-2/4/8 | `KernelTable::ifft_gf{8,16,32}` and `fft_gf{8,16,32}`. The SIMD backends implement fused radix-4/8 slab kernels (`ifft_gf{8,16,32}_slab` in `kernels_avx512_gfni.cpp`, `kernels_ssse3.cpp`, `kernels_avx128.cpp`; `gfni_ifft_gf{8,16,32}_slab` in `kernels_avx2_gfni.cpp`); the scalar backend's `scalar_ifft_gf{8,16,32}_slab` (`kernels_scalar.cpp`) advance one radix-2 stage at a time |
| [§3.2](math.md#32-theorem-31-per-stage-and-shifted-subfield-collapse) transforms $`\Phi_{16}`$, $`\Phi_{32}`$ | Called `PhiLCH16` and `PhiLCH32` in the sources and in Cheetah-RS |
| [Theorem 3.1](math.md#32-theorem-31-per-stage-and-shifted-subfield-collapse) stage classification | `stage_tier_for_shift` (`include/cheetah_rateless/tower.hpp`) |
| [Theorem 3.1(3)](math.md#32-theorem-31-per-stage-and-shifted-subfield-collapse) $`\mathbb{F}_{2^{16}}`$-input narrowing | `lch_fft_scalar_gf32_from_gf16(in16, out32, T, rel_shift)` (`src/internal/poly/poly_trees.hpp`); also `lch_fft_scalar_gf16`, `lch_ifft_scalar_gf16` |
| [§3.3](math.md#33-zero-multiply-novel-basis-derivative) derivative, Lemma 3.1 | `KernelTable::deriv_novel_plane`; AVX-512 blocked helper `avx512_deriv_16rows_accum_impl` (`kernels_avx512.cpp`, `kernels_avx512_gfni.cpp`); 8-row blocks on AVX2 and 128-bit backends, 16-row blocks on NEON |
| [§3.4](math.md#34-subtree-skipping-evaluation-and-dense-subtree-promotion) one aligned coset, target sets | `fft_subcoset_gf*`, `fft_targets_gf*` |
| [§3.4](math.md#34-subtree-skipping-evaluation-and-dense-subtree-promotion) input-pruned interpolation | `ifft_pruned_gf*` |
| [§3.5](math.md#35-pure-xor-basis-conversion-newton-reciprocal-and-multipoint-evaluation) basis conversion, Newton, multipoint | `novel_to_monomial_t`, `monomial_to_novel_t`, `SubproductTree`, adjoint evaluator `scalar_adjoint_eval_rec`, a translation-unit-local template in `serval::poly` (`src/internal/poly/poly_trees.cpp`) |

**Promotion predicates (AVX-512 backends).** An output-pruned target subtree of size $`n`$ with $`c`$ targets is promoted to a dense transform if $`c = n`$, or if $`4c \ge n`$ and both children hold at least $`\max(1, (n/2) \gg 3)`$ targets. On promotion, distinct source and work slabs fuse the first pass with the transfer; an aliased work slab uses the in-place kernel. A fully active input subtree takes the dense path immediately (also below $`n = 16`$); a partially active input-pruned subtree of size $`n \ge 16`$ is promoted to the fused slab kernels when $`n - \mathrm{valid} < 256`$, $`4 \cdot \mathrm{active} \ge n`$, and both children meet a floor of $`\lfloor 3(n/2)/4 \rfloor`$ (when one child is full and $`n > 256`$) or $`(n/2) \gg 3`$ otherwise. The 128-bit and NEON backends use the same input predicate.

**Row stride.** `alias_free_row_stride(L, 64)` rounds $`L`$ up to a multiple of 64 bytes and adds 64 more when the result is a multiple of 1 KiB (`include/cheetah_rateless/types.hpp`); `fountain_plane_row_stride(S)` applies it to $`L = \lceil S/4 \rceil`$.

**Backends and register budgets.** Eight backends are implemented and the target-appropriate subset is compiled: AVX-512+GFNI, AVX-512, AVX2+GFNI, AVX2, AVX-128, SSSE3 (with PCLMULQDQ), ARM64 NEON, and portable scalar. The budgets documented in the kernel sources for the main hot loops are:

| Backend | Registers | Documented live registers |
| :--- | :---: | :--- |
| AVX-512+GFNI | 32 ZMM | GF8 fused radix-8 (one 64-byte stripe, all 7 twiddles hoisted): 15; GF16 fused radix-4 (all 9 Karatsuba twiddles hoisted): 20; 16-row derivative: about 20 (16 accumulators + 4 partner loads) |
| AVX-512 | 32 ZMM | GF8 fused radix-8 (7 nibble-table pairs hoisted): 26; GF16 fused radix-4 (9 table pairs hoisted): 30 |
| AVX2+GFNI | 16 YMM (VEX only) | Forward GF8 fused radix-8: 10; forward GF16 fused radix-4: 11 |
| AVX2 | 16 YMM | GF8 fused radix-4: at most 12; 8-row derivative: 9 |
| AVX-128, SSSE3, ARM64 NEON, scalar | 16 XMM / 32 Q / GPRs | See the header comments of `kernels_avx128.cpp`, `kernels_ssse3.cpp`, `kernels_neon.cpp`, `kernels_scalar.cpp`; NEON constant products use split-nibble lookups and general products use `PMULL.P8` with deferred `0x11B` reduction; scalar uses `gf8_nibble_tables()` |

The historical design analysis in [`docs/ALGORITHMIC_OPTIMIZATIONS.md`](docs/ALGORITHMIC_OPTIMIZATIONS.md) records why AVX-512 GF8 radix-16 was rejected: one stripe would fit in 32 registers, but it gives up two-stripe radix-8 instruction-level parallelism and touches 16 rows at once, which exceeds the 12-way L1d associativity when the row pointers alias to one set.

**Build audits.** Historical results are summarized in `README.md`; the AVX2 review identifies its Release object by SHA-256 `806b52c0b2157a86e6bc92f5def693c6b98aaf87636dcedc6c8ddaab09c8e89a`. In the audited GCC 13.3 and Clang 20.1.8 x86-64 Release builds, baseline translation units contained no disallowed instructions and the six specialized SIMD objects had no COMDAT groups; GCC 13.3 `-O3` produced no vector spills in the audited hot loops. For the AVX-512 sources, Clang 20.1.8 `-O3` records spills in the plain-AVX-512 GF32 radix-4 loops (`gf32_r4_{fwd,inv}_group`) and the out-of-place `gf32_r4_fwd_oop_group` of both AVX-512 backends, and in the GFNI GF16 out-of-place quarter kernel (`gf16_r4_quarter_oop_group`) — see the headers of `kernels_avx512.cpp` and `kernels_avx512_gfni.cpp`. (`README.md` currently names only the first and last of these; it will be synchronized in the post-benchmark README update.)

---

## 4. Mode 1 Block Fountain

### 4.1 Wire Format

| Item | Size | Rules (`include/cheetah_rateless/fountain.hpp`) |
| :--- | :--- | :--- |
| Optional `FountainPacketHeader` | 16 bytes, little-endian | Bytes 0–3 `block_id`, 4–7 `packet_id`, 8–11 `k`, 12–15 `payload_bytes` (the original $`S`$, also for repairs carrying $`4\lceil S/4 \rceil`$ bytes); built by `FountainPacketHeader::make` |
| Compact M1-Var header | 4–16 bytes (`kMinCompactBytes`, `kMaxCompactBytes`) | `serialize_compact` / `deserialize_compact`; `compact_serialized_size`, `compact_encoded_size_from_tag`. Byte 0 is a tag with four 2-bit codes: `blk_code` (bits 1:0) gives 0, 1, 2 or 4 bytes for `block_id`; `pid_code` (bits 3:2) gives 1–4 bytes for `packet_id`; `k_code` (bits 5:4) gives 1–3 bytes for $`k - 1`$, with 3 reserved; `s_code` (bits 7:6) gives 1–4 bytes for $`S - 1`$. The fields follow in that order, little-endian and in the minimal canonical width. Admission matches `validate()`, which is the intersection of `make()` and a nonzero `packet_wire_bytes` |
| Session-known $`(K, S)`$ headers (M1-S4, M1-B6, M1-B8) | 4, 6 or 8 bytes | `serialize_session_id4` (`packet_id`), `serialize_session_blk16_id4` (16-bit `block_id`, then `packet_id`), `serialize_session_blk32_id4` (32-bit `block_id`, then `packet_id`), with matching `deserialize_session_*` that take $`K`$, $`S`$ (and the block ID for `id4`) from the session |
| Source packet ($`\mathrm{id} < K`$) | Exactly $`S`$ bytes | The decoder also accepts padded $`4\lceil S/4 \rceil`$-byte buffers and ignores the slack |
| Tier-1 repair | Exactly $`S`$ bytes | The four quarter-planes concatenated and truncated at $`S`$; padded buffers accepted |
| Tier-2/3 repair | Exactly $`4\lceil S/4 \rceil`$ bytes | All four planes, never truncated |

Helpers: `FountainEncoder::max_repair_wire_bytes(S)`, `repair_wire_bytes_for_index(S, K, r)`, `base_tier_for_k(K)`. Validate identifiers with `is_valid_packet_id(K, pid)` or `packet_id_to_coord64(K, pid)`, which returns `kInvalidCoord` $`= 2^{32}`$ on error; the 32-bit convenience form returns `UINT32_MAX`, which collides with the valid coordinate `0xFFFFFFFF`.

### 4.2 Encoder

| math.md item | Code (`src/internal/fountain/fountain_encoder.cpp`) |
| :--- | :--- |
| [§4.2](math.md#42-coordinates-online-encoding-and-repair-emission) online tournament encoding | `FountainEncoder::add_source_packet`, `finalize_source` |
| Bulk transform by plane group | `FountainEncoder::encode_block` |
| Single and batched emission | For $`K = 1`$ ($`T = 1`$), `emit_repair` and `emit_repair_planes` copy the constant source packet directly. Otherwise they try four paths in order. (1) A hit on the most recently evaluated `dfs_dual_` leaf, under the same eligibility as step (3). (2) A hit on the micro-coset cache of `FountainConfig::single_emit_cache_rows` rows (default 16; disabled when 0 or $`T < 64`$; rounded down to a power of two; capped at $`\min(256, T/4)`$), sized by `compute_emit_cache_rows`. (3) Sequential promotion. This applies when the coordinate is Tier 2/3, `single_emit_cache_rows > 0`, and `dfs_dual_` exists ($`T \ge 32`$). The coordinate must equal the end of the current `dfs_dual_` leaf or the end of the micro-coset cache, both checked in 64-bit arithmetic. When $`T = 32`$, the micro-coset cache is off. If the coordinate does not match the `dfs_dual_` leaf end, it can still match `cache_blk_ + 1`, the coordinate right after the previous single-point emission, which is marked by the sentinel `cache_sub_offset_ == 1`. On a match, `dfs_eval_leaf_` writes the next leaf into `dfs_dual_`, using no scratch, with `ensure_epoch_dual_` called first when the epoch is $`\ge 1`$ or $`M \le 256`$. (4) Otherwise, a cold micro-coset fill or a single-point evaluation. `emit_repair_batch` can use the `dfs_dual_` leaves, both on the Tier-3 epoch-rebase path and on epoch 0 when $`T \ge 512`$. Otherwise it uses the direct sub-coset planner, for example on epoch 0 at $`T = 256`$. On eligible Tier-3 epochs with $`T \le 16`$, it uses `emit_small_epoch_range` instead (see §4.6) |
| Arbitrary target sets | `emit_repair_set`; transposed sparse evaluation is selected by `should_use_sparse_emit` (Tier 2/3, $`T \ge 32`$, at least 16 block groups, at most $`T`$ unique points, strict test `20 * per_blk_ops > 27 * sparse_ops`) and runs `poly::eval_sparse_payload_slab_gf{16,32}`; the per-block slab width comes from `choose_emit_slab_bytes` (target $`768\,\mathrm{KiB} / (T \cdot \mathrm{planes})`$, cap $`\min(\mathrm{row\ stride}, 512)`$, floor $`\min(\mathrm{cap}, 192)`$ when $`T \cdot \mathrm{planes} \le 16384`$ and 64 bytes above) |
| Scratch sizing | `required_emit_scratch_bytes`, including a `FountainCachePolicy` overload: for $`T > 1`$ it is $`\mathrm{clamp}(\mathrm{max\_threads}, 1, 128) \cdot \max(4Td, D) + 256`$, with $`D = 2 M d_2`$ for `Full` and `NoDfs` and $`D = 0`$ for `Minimal`. For $`K = 1`$ it is 64, after the four-plane overflow check, and it is 0 on invalid input or overflow. It does not depend on the persistent total. `required_emit_set_scratch_bytes` does not depend on the policy |
| Persistent cache policy | `FountainCachePolicy::{Full, NoDfs, Minimal}` through the `required_workspace_bytes(..., policy)` and `reset(..., policy)` overloads. The policy is stored in bits 9:8 of the private `dfs_leaf_log_` (`kCachePolicyShift = 8`), so the class layout is unchanged, and is read back by `cache_policy()`. `NoDfs` allocates no `dfs_dual_`. `Minimal` additionally allocates no `epoch_dual_` and sets the micro-coset rows $`c`$ to 0. Without `dfs_dual_`, `NoDfs` keeps `epoch_dual_` and serves Tier-3 epoch ranges of `emit_repair_batch` with `emit_small_epoch_range` and temporary dual buffers, even when $`T \ge 32`$. `Minimal` uses direct four-plane single-point emission and the direct planner for batches when $`T > 1`$. `emit_repair_set` uses the same planner under every policy. Repair bytes are identical under all three policies |

### 4.3 Swap-Ratio Decoding

| math.md item | Code |
| :--- | :--- |
| [Theorem 4.2](math.md#43-theorem-42-horizon-free-swap-ratio-decoding) | `FountainDecoder::add_packet`, `decode`, `decode_block` (`src/internal/fountain/fountain_decoder.cpp`) |
| Golden trace ($`K = T = 2`$, block 2, $`C_2 = \mathtt{0xBC}`$) | Checked in `tests/test_algebraic_theorems.cpp`. The other worked examples of math.md are verified by independent arithmetic, not asserted literally by the test suite |
| [Corollary 4.2a](math.md#43-theorem-42-horizon-free-swap-ratio-decoding) late join | The systematic inverse transform is skipped when no source survived (`num_sys == 0`) |

### 4.4 Regimes, Dispatch, and Thresholds

| math.md name | `FountainDecodeRegime` enumerator |
| :--- | :--- |
| Zero loss | `ZeroLoss` |
| Regime A-direct | `RegimeA_Direct` |
| Regime A-residual | `RegimeA_Residual` |
| Regime B (dense) | `RegimeB_Dense` |
| Regime C (sparse) | `RegimeC_Sparse` |
| Regime B+C (hybrid) | `RegimeBC_Hybrid` |

The regime is reported in `FountainDecodeStats::regime` via `FountainDecoder::last_stats`. Thresholds and options:

| Symbol in math.md | Code |
| :--- | :--- |
| $`\tau_{\mathrm{direct}}`$ | `FountainConfig::direct_cauchy_max_erasures` (automatic: `thresholds::mode1_tau_direct`) |
| $`\tau_{\mathrm{residual}}`$ | `FountainConfig::residual_fastpath_max_erasures` (automatic: `thresholds::mode1_tau_residual`; the scalar backend uses factor 4) |
| $`\tau_{\mathrm{sp}}`$ | `FountainConfig::sparse_direct_max_count` (default 32, set in `FountainConfig`) |
| Explicit dense-count threshold | `FountainConfig::dense_block_min_packets` (default in `FountainConfig`) |

The automatic direct and residual thresholds live in `src/internal/core/thresholds.hpp`; the configurable dense and sparse defaults live in `FountainConfig` (`include/cheetah_rateless/fountain.hpp`). The log-domain inverse Cauchy construction is `build_log_cauchy_inverse_matrix`; the sparse tree is `poly::SparsePayloadTree` (leaves of up to 8 points); the Cauchy weights for large residual sets come from `CauchyBurstWeights`.

### 4.5 Locators

Swap-ratio locator dispatch and construction are in `src/internal/poly/locators.cpp`; the FWHTs and `eval_locator_gf16_fwht_precomputed` are in `src/internal/core/fwht_{scalar,avx2,avx512}.cpp` (the latter in `fwht_scalar.cpp`).

| math.md item | Code |
| :--- | :--- |
| [§4.5.1](math.md#451-end-around-carry-fwht-modulo-255-and-65535) log-domain FWHT, cached spectra | `eval_locator_gf16_fwht_precomputed`; cached kernel spectra (`LocTraits<...>::cached_k0_hat`) with the lazy initialization described in §2 above |
| [Theorem 4.3A](math.md#452-shifted-16-bit-subfield-tier-3-locators-theorems-43a-and-43b) | "Fastpath 1A" in `compute_swap_ratio_locators_gf32`: $`T \le 65536`$, at most two blocks, $`e_0 \ge \max(64, T \gg 6)`$ |
| [Theorem 4.3C](math.md#453-multi-window-dyadic-subfield-locators-theorem-43c) | "Fastpath 1A-MW": `try_swap_ratio_mw_t` returning `MwStatus::{Success, DeclineFallback, InvalidDuplicate}`; window kinds `MwKind::{Transform, Full}`; at most `kMwMaxWins = 4` windows, `kMwMaxStrays = 32` stray points, `kMwMaxDirect = 64` direct points; tiny-window rule `mw_is_tiny` (at most 8 points, or at most 16 with $`64c < W`$); gate `mw_min_e0` $`= \max(64, \lceil \max(V, T)/64 \rceil)`$. Tier 2 calls it from `compute_swap_ratio_fwht_or_tree_t` when three or more blocks are touched or $`T > 32768`$ |
| [Theorem 4.3B](math.md#452-shifted-16-bit-subfield-tier-3-locators-theorems-43a-and-43b) | "Fastpath 1B" in `compute_swap_ratio_locators_gf32`: $`T \in \{131072, 262144\}`$, at most two blocks, $`e_0 \ge T/32`$ (one block) or $`e_0 \ge \lfloor T/24 \rfloor`$ (two) |
| Fallback | `SubproductTree` |

Order of attempts in Tier 3: $`e_0 = 0`$ returns immediately; for $`e_0 > 0`$ the direct solver `compute_swap_ratio_direct_t` runs first when $`e_0 \le 32`$ and ($`e_0 \le 16`$ or $`T \le 2048`$); then Fastpath 1A, 1A-MW, 1B, and finally the subproduct tree. `InvalidDuplicate` aborts the decode instead of falling back.

### 4.6 Epoch Rebase for Emission

| math.md item | Code (`src/internal/fountain/fountain_encoder.cpp`) |
| :--- | :--- |
| [Theorem 4.4](math.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase) weights $`w_k, w_k^{-1}`$ | `AdditiveRebasePlan::init`: full $`\mathbb{F}_{2^{32}}`$ weight factors indexed by the low and high bytes of $`k`$, combined in the field as $`w_k = w_{\mathrm{lo}}[k \,\&\, 255] \cdot w_{\mathrm{hi}}[k \gg 8]`$ (and likewise for the inverses) |
| Zeta sweeps | `superset_zeta_plane_slice` |
| [Corollary 4.4a](math.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase) plane-pair buffers | `FountainEncoder::ensure_epoch_dual_` filling `epoch_dual_[0..1]` (layout `[P0 \| P2]`, `[P1 \| P3]`) |
| [Theorem 4.4b](math.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase) outer fold | `AdditiveRebasePlan::outer_alpha` (computed from `omega16(epoch)`) |
| [Lemma 4.4c](math.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase) persistent traversal | `FountainEncoder::dfs_eval_leaf_` with `dfs_dual_[0..1]` (256-point leaves for $`\log_2 M \ge 9`$; single-leaf path for $`M \in \{32, \dots, 256\}`$). Leaves are produced by `emit_repair_batch` and by the sequential promotion in consecutive `emit_repair` / `emit_repair_planes` calls (§4.2) |
| Eligibility and use | `should_use_epoch_rebase`: $`t \ge 1`$, epoch $`\ge 1`$, and ($`t \ge 9`$ or epoch $`\ge 32`$). Single emission (`emit_repair_planes`, `emit_repair`) first tries the `dfs_dual_` hit, the micro-coset hit, and sequential promotion (§4.2). On a cold or non-sequential miss for an eligible epoch, it takes the epoch path if that epoch is already cached or if `prospective_t3_hits` reaches 16. Sequential promotion can fill `epoch_dual_` for an ineligible epoch, but later cold misses there still use the 4-plane evaluation. That count includes the current request: `last_t3_hits_ + 1` (saturating) for the same epoch, otherwise 1. It attempts the rebased evaluation only when its scratch allocations succeed, and otherwise falls back to the 4-plane evaluation. `record_t3_epoch_hit` updates `last_t3_epoch_` / `last_t3_hits_` only on successful exits: dfs or micro-coset hits, promotions, and cold evaluations. A `WorkspaceTooSmall` failure therefore leaves the count unchanged. Requests to ineligible epochs, such as epoch 0, also leave it unchanged. For an eligible epoch $`\ge 1`$, batch emission (`emit_repair_batch`) engages the epoch path in three cases: the epoch is already cached, the batch spans at least 16 coordinates of it, or the accumulated hit count reaches 16. That count includes the batch's span. On epoch 0 with $`T \ge 512`$, a sub-block batch uses the persistent `dfs_dual_` traversal if it spans at least 16 coordinates or starts at or after the most recently evaluated leaf of the same block. Otherwise it uses the direct planner |

Callers: `emit_repair_planes`, `emit_repair`, `emit_repair_batch`.

### 4.7 Decoding Across Epochs

| math.md item | Code (`src/internal/fountain/fountain_decoder.cpp`) |
| :--- | :--- |
| [Theorem 4.6](math.md#471-anchor-epoch-basis-shift-theorem-46) anchor selection | `build_epoch_plan` returning `EpochPlan` (up to `kMaxEpochRuns = 16` runs; anchor credit for epoch 0 covers the systematic block and the output evaluation) |
| [Corollary 4.6a](math.md#471-anchor-epoch-basis-shift-theorem-46) chaining | `build_additive_rebase_plan(log_t, cur ^ next, ...)`, `apply_additive_rebase_dual`, `apply_additive_rebase_4plane` |
| Rebase qualification | `epoch_rebase_threshold_x8` for chained runs: $`108 + 2t`$ on GFNI backends, $`56 + t`$ otherwise; `complete_block_rebase_threshold_x8` for the complete-block shortcut: $`36 + t`$ on GFNI backends, $`32`$ otherwise (units of 1/8 multiply per byte) |
| [Proposition 4.7](math.md#472-direct-fusion-of-a-few-sparse-repairs-proposition-47) | `compact_c1_allowed` holds when $`k_s = 0`$ (even with the test cap set) or when $`k_s \le`$ `sparse_direct_max_count` with no test cap override; the compact path also requires a polynomial term, $`t \ge 1`$, at most 16 dense blocks, a scratch fit, and, for dense masks, an independent 1 MiB mask ceiling. The scaled $`e_0 \times k_s`$ matrix `c1_mat` is built once before the workers start, with one batch inversion per row tile; tiles target 65,536 elements but always contain at least one whole row |

### 4.8 Workspace Formulas

**Encoder** (`FountainEncoder::required_workspace_bytes`, via `compute_persistent_layout`). With $`T = 2^t`$, $`d =`$ `fountain_plane_row_stride(S)`, $`d_2 =`$ `alias_free_row_stride(2L)`, $`c =`$ `compute_emit_cache_rows(T, cfg)`, $`M = \min(T, 65536)`$, and indicators $`F`$ (policy `Full`) and $`N`$ (policy not `Minimal`):

```math
\mathrm{WS}_{\mathrm{enc}} = 4Td + \mathrm{align}_{64}(K) + N \cdot 4cd + N \cdot [\,t \ge 1\,] \cdot 2 M d_2 \cdot \big( 1 + F \cdot [\,\min(t, 16) \ge 5\,] \big) + 512 .
```

Worked example, $`K = 100`$, $`S = 1409`$, default configuration: $`T = 128`$, $`t = 7`$, $`L = 353`$, $`d = 384`$, $`d_2 = 768`$, $`c = 16`$, $`M = 128`$. Then $`4Td = 196{,}608`$, $`\mathrm{align}_{64}(100) = 128`$, $`4cd = 24{,}576`$, the epoch and traversal buffers take $`2 \cdot 2 \cdot 128 \cdot 768 = 393{,}216`$, and the alignment slack is 512, for a total of **615,040 bytes** (`Full`). `NoDfs` drops one traversal buffer pair, giving 418,432 bytes. `Minimal` keeps only the planes, mask and slack, giving 197,248 bytes. Emission scratch is separate (`required_emit_scratch_bytes`, `required_emit_set_scratch_bytes`).

**Decoder** (`FountainDecoder::required_workspace_bytes` is the exact total; the terms here are its main components). Independent of the largest packet identifier. It combines decoder state, hash and index arrays, packet staging planes ($`O(TL)`$), per-worker transform slabs and decode scratch, 2,048 bytes of slack, the scalar subproduct-tree pool of $`K(\lceil \log_2 K \rceil + 2) + (2K + 1)`$ coefficients plus node metadata (`src/internal/poly/poly_trees.cpp`), and the sparse frequency pool of $`4T(\log_2 T + 2)`$ elements plus leaf matrices and metadata. The sparse merge's internal peak is below $`3\,\mathrm{next\_pow2}(k_s)`$ rows per plane; the decoder's outer estimate keeps a conservative four-row factor. That merge (step C2 of Regime C) splits each worker's column slice into strips of at most `kSparseMergeMaxTileBytes` = 256 bytes and reuses one task buffer across the strips. Its per-task scratch therefore scales with the strip width rather than the slab width. At run time, `check_merge_fit` sizes each task as `poly::sparse_payload_merge_scratch_bytes(tier, k_s, tiled_w)` for the actual sparse count $`k_s`$, aligned up to 64 bytes (at least 64). The workspace estimator instead uses $`K`$ and takes the maximum with its conservative four-row strip bound. The estimate takes the maximum over all permitted slab counts, so it is non-decreasing in `max_threads` wherever the estimate is representable. An overflow, as can happen on ILP32 targets, returns 0. The untiled bound is still checked once, which preserves the overflow guards. The polynomial-path total and `residual_peak` are combined as `std::max(poly_total, residual_peak)`. `residual_peak` budgets a reachable two-block `RegimeA_Residual` decode, including its delta slab. Example, one thread: $`K = 16384`$, $`S = 65536`$ needs 4.108 GiB, down from 8.045 GiB before tiling.

**Large allocations.** On Linux, owned `Workspace` allocations of at least 2 MiB first try 2 MiB alignment and `madvise(MADV_HUGEPAGE)`, falling back to ordinary alignment (`src/workspace.cpp`).

**Determinism tests.** Asymmetric worker counts (16→1, 1→16, 64→1, 7→13) and cross-ISA pairs are exercised in `tests/test_fuzz_differential.cpp`.

---

## 5. Mode 2 Sliding Window

### 5.1 Wire Format and Validation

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

`RepairHeader::validate` additionally requires `win_end_exclusive >= win_start` and a window length below $`2^{15}`$. Decoder admission (`validate_repair_header`) further requires the configured parity field, a window length within the configured window and history ring, and the exact repair payload length. Repair payloads are $`2\lceil S/2 \rceil`$ bytes (`StreamParityField::GF16`, the default `kDefaultStreamParityField`) or $`4\lceil S/4 \rceil`$ bytes (`StreamParityField::GF32`). Encoder source sequence numbers are bounded by `kStreamMaxSequence` $`= 2^{64} - 33`$; `repair_seq` may reach $`2^{64} - 1`$, after which repair emission reports exhaustion.

### 5.2–5.4 Encoder

| math.md item | Code (`src/internal/stream/stream_encoder.cpp`) |
| :--- | :--- |
| [Theorem 5.1](math.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization), chunk commit | `serval::StreamEncoder::add_source_packet`; schedule `StreamChunkSchedule::Flat256`. The production encoder cap is `compute_encoder_max_chunk` (16 for $`W \le 128`$; at most the largest power of two $`\le \lfloor W/2 \rfloor`$ for $`128 < W < 512`$; the configured cap otherwise); the public `stream_effective_max_chunk_size` returns only the configured cap (e.g. 128 at $`W = 128`$, where the encoder uses 16) |
| [Theorem 5.2](math.md#53-theorem-52-the-single-read-weighted-fold) weighted fold | The 16-row coset accumulators. Eligible contiguous folds process the whole active width in one pass (`fold_chunk_contiguous_bank`); the compact descriptor path steps over column slabs of at most 4,096 bytes ($`\mathbb{F}_{2^{16}}`$) or 2,048 bytes ($`\mathbb{F}_{2^{32}}`$), clipping the last slab. One active coset per bank for $`W \le 1024`$, up to four above, and a deadline-paced next bank for $`W > 256`$ |
| [§5.4](math.md#54-keyed-parity-cosets-and-the-88-f4-syzygy) keyed anchors | Coordinate generator in `include/cheetah_rateless/stream.hpp` |
| Emission | `StreamEncoder::emit_repair`, `emit_repair_batch`, `advance_window` |

### 5.5 Decoder

| math.md item | Code (`src/internal/stream/stream_decoder.cpp`) |
| :--- | :--- |
| Stages 1–3 driver | `serval::StreamDecoder::add_source_packet`, `add_repair_packet`, `add_repair_batch`; `run_stage3` |
| Stage 3b, Theorem 5.3 | `solve_dense_cauchy_block` (coset compression from $`E \ge 32`$, with the disjoint-key guard and a tile-aware cost test) |
| Stage 3c | `run_staircase_rref` (bound $`\min(W, 1024)`$), the multi-block Schur path, the same-coordinate cycle check |
| Transactions and integrity | `ComponentTx`, `EvictionTx`, `verify_candidates_before_commit` |
| Recovery delivery | `StreamRecoverCallback` or `StreamDecoder::pop_recovered` |
| Rank-deficiency trace | The singular and full-rank determinants are checked in `tests/test_algebraic_theorems.cpp` (its stream payloads come from a seeded generator, so the literal right-hand sides and the §5.3 fold values `0x20B4` / `0xD9BC` are not asserted there); Mode 2 behavior in `tests/test_stream.cpp` |

### 5.6 Mode 2 Workspace

The exact totals are `StreamEncoder::required_workspace_bytes`, `StreamEncoder::required_scratch_bytes`, `StreamDecoder::required_workspace_bytes`, and `StreamDecoder::required_scratch_bytes`; the encoder's are not expanded here. `StreamDecoder::required_workspace_bytes` sizes the history ring with `compute_ring_capacity` ($`\mathrm{next\_pow2}(\mathrm{clamp}(hW, 256, 65536))`$, $`h`$ = `decoder_history_windows`, default 2) and the equation store with `compute_max_active_eqs`: with $`c =`$ `decoder_max_active_repairs`, $`c = 0`$ selects $`\max(2W, 256)`$, $`1 \le c \le 65{,}536`$ selects $`\max(16, c)`$, and larger values are invalid. It also budgets the chunk transform caches and the recovery FIFO. `required_scratch_bytes` comes from `compute_scratch_breakdown`:

```math
\mathrm{scratch} = \mathrm{align}_{64}\big( \mathrm{outer} + \max(\mathrm{stage12}, \mathrm{stage3}) + 4096 \big),
```

where `outer` covers admission buffers, the `ComponentTx` log, and the `EvictionTx` backup planes; `stage12` covers chunk cancellation; and `stage3` covers the Stage-3 headers plus the largest of the dense, elimination, Schur, and cycle-check scratch, and one-row candidate verification.

---

## 6. Calibration Data and Provenance

| math.md item | Source |
| :--- | :--- |
| [§6.1](math.md#61-the-six-calibration-experiments) experiments | Programs `bench/experiments/exp1_staggered_rank_mc.cpp`, `exp2_dyadic_vs_padded_k.cpp`, `exp3_fafft_orbit_vs_philch.cpp`, `exp4_mode1_regime_crossovers.cpp`, `exp5_mode2_flat_vs_dyadic_jitter.cpp`, `exp6_threadripper_ccd_scaling.cpp`; summary [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md); raw logs are written to the untracked `build-experiments/exp*_output.txt` |
| Adopted rules | `src/internal/core/thresholds.hpp` (`mode1_tau_direct`, `mode1_tau_residual`, `choose_parallel_plan`, `ccd_thread_cap`; `use_dyadic_newton_block0` is calibration-only). The production Mode 2 chunk cap of Exp 5 is `compute_encoder_max_chunk` (`src/internal/stream/stream_encoder.cpp`); the chunk-schedule policy in `thresholds.hpp` (`choose_mode2_chunk_policy`) is calibration output — at $`W = 256`$ it selects `SmallFlat64Ring`, while the default production cap is 128 |
| [§6.2](math.md#62-optimization-ledger) ledger | [`docs/ALGORITHMIC_OPTIMIZATIONS.md`](docs/ALGORITHMIC_OPTIMIZATIONS.md); measured end-to-end rows in `results/baseline_pre_opt/competitors/serval_mode1.csv` (before) and `results/competitors/serval_mode1.csv` **as of commit `3b92dd0`** (after; e.g. its $`K = 1024`$, $`S = 1408`$ B, $`50\%`$ row reads $`6.9659 / 2.6945`$ GB/s, the rates quoted in math.md §1.3). The working-tree copy of that file is rewritten by each benchmark sweep, so cite a result revision with any integrated figure |
| Epoch rebase and straddling rows | Pre-integration research reports on the project board (`#695`, `#725`). Integrated figures are produced by `bench_rateless --suite diode --csv-dir <dir>`, which writes `<dir>/serval_diode.csv` (CSV output requires a nonempty `--csv-dir`; no such file is in the result tree at `3b92dd0`) |

---

## 7. Source Layout Summary

| Path | Contents |
| :--- | :--- |
| `include/serval.hpp`, `include/serval/` | Public umbrella and per-module headers (C++20), plus the C ABI header `serval_c.h` |
| `include/cheetah_rateless/` | Declarations: `types.hpp`, `tower.hpp`, `dispatch.hpp`, `workspace.hpp`, `thread_pool.hpp`, `fountain.hpp`, `stream.hpp` |
| `src/internal/core/` | Tower tables, FWHTs, thresholds |
| `src/internal/kernels/` | The eight backends and dispatch |
| `src/internal/poly/` | Subproduct trees, sparse trees, locators, basis conversion |
| `src/internal/fountain/` | Mode 1 encoder and decoder |
| `src/internal/stream/` | Mode 2 encoder and decoder |
| `src/serval_c.cpp` | C ABI implementation (ABI version 1, `SERVAL_C_ABI_VERSION`; 136 exported `serval_*` functions, including the compact-header, `StreamCompactFrame`, relative-header and `*_with_policy` helpers) |
| `tests/` | Unit, theorem, differential, adversarial, and C ABI tests |
