# Serval: Code ↔ Math Cross-Reference

This document maps the implemented algorithms and selected mathematical results of [math.md](math.md) to their C++ realization: the public API, internal functions, kernels, wire structures, thresholds, tests, and data files. It was verified against commit `3b92dd0`. The emission rows in §4.2 and §4.6 were re-verified after commit `5b7f3d6`, against the change that promotes sequential single-packet emission into `dfs_dual_`. The compact framing (§4.1, §5.1), cache-policy (§4.2, §4.8) and sparse-merge tiling (§4.8) entries were verified against the working tree after commit `1bb5300`. Section 8 (the Wave C-2.5 algorithms) and the `StreamShortFrame` / `StreamRelativeFrame` rows of §5.1 were verified after commit `c1c04e1`. Section 9 (the Wave D algorithms, Wave C-4.5 trust-transport consistency policy, 200-export C99 ABI, and ELF/CI governance) and the updated §5.5 / §7 summaries were verified against the frozen Wave D working tree. [math.md](math.md) contains only the mathematics; this file contains only the mapping and the implementation-specific details that the mathematics deliberately omits.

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
8. [Wave C-2.5 Algorithms](#8-wave-c-25-algorithms)
9. [Wave D Algorithms, 200-Export C99 ABI & Governance](#9-wave-d-algorithms-200-export-c99-abi--governance)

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

**Build audits.** Historical results are summarized in `README.md`; the AVX2 review identifies its Release object by SHA-256 `806b52c0b2157a86e6bc92f5def693c6b98aaf87636dcedc6c8ddaab09c8e89a`. In the audited GCC 13.3 and Clang 20.1.8 x86-64 Release builds, baseline translation units contained no disallowed instructions and the six specialized SIMD objects had no COMDAT groups; GCC 13.3 `-O3` produced no vector spills in the audited hot loops. For the AVX-512 sources, Clang 20.1.8 `-O3` records spills in the plain-AVX-512 GF32 radix-4 loops (`gf32_r4_{fwd,inv}_group`) and the out-of-place `gf32_r4_fwd_oop_group` of both AVX-512 backends, and in the GFNI GF16 out-of-place quarter kernel (`gf16_r4_quarter_oop_group`) — see the headers of `kernels_avx512.cpp` and `kernels_avx512_gfni.cpp`.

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
| Single and batched emission | For $`K = 1`$ ($`T = 1`$), `emit_repair` and `emit_repair_planes` copy the constant source packet directly. Otherwise they try four paths in order. (1) A hit on any already-evaluated leaf of the resident DFS block (same epoch and local block), served from `dfs_dual_` under `Full` or from the borrowed `epoch_dual_` under `NoDfs` in epoch 0 (§8.4); this needs `single_emit_cache_rows > 0`, a Tier 2/3 coordinate and an active DFS buffer. (2) A hit on the micro-coset cache of `FountainConfig::single_emit_cache_rows` rows (default 16; disabled when 0 or $`T < 64`$; rounded down to a power of two; capped at $`\min(256, T/4)`$), sized by `compute_emit_cache_rows`. (3) Sequential promotion, under the same eligibility as (1) (`dfs_dual_` exists for $`T \ge 32`$ under `Full`; the `NoDfs` borrow needs $`512 \le T \le 32{,}768`$). The coordinate must equal the DFS frontier (the position of the next unevaluated leaf, `dfs_next_leaf_`, of the resident block) or the end of the micro-coset cache, both checked in 64-bit arithmetic. When the micro-coset cache is off (for example at $`T = 32`$), it can instead match `cache_blk_ + 1`, the coordinate right after the previous single-point emission, which is marked by the sentinel `cache_sub_offset_ == 1`. On a match, `dfs_eval_leaf_` evaluates the next leaf into the DFS buffer, with `ensure_epoch_dual_` called first when the epoch is $`\ge 1`$ or $`M \le 256`$. Under `Full` this uses no scratch; the borrowed `NoDfs` path first runs the preflight `has_single_emit_scratch_cap` and returns `WorkspaceTooSmall` if it fails. (4) Otherwise, a cold micro-coset fill or a single-point evaluation. ISA and size crossovers (§8.1) choose between the zero-scratch kernels (the micro-coset kernel only for at most 16 rows) and the scratch-backed `fft_subcoset_gf*` path, and the public scratch-capacity preflight runs in either case, so the scratch contract does not depend on the instruction set. `emit_repair_batch` first replays, with zero scratch, any request that lies entirely in already-evaluated leaves of the resident DFS block. Otherwise it can use the DFS leaves on the Tier-3 epoch-rebase path and on epoch 0 when $`T \ge 512`$ (under `NoDfs`, the wavefront traversal below or the epoch-0 borrow); else it uses the direct sub-coset planner, for example on epoch 0 at $`T = 256`$. On eligible Tier-3 epochs with $`T \le 16`$, it uses `emit_small_epoch_range` instead (see §4.6) |
| Arbitrary target sets | `emit_repair_set`; transposed sparse evaluation is selected by `should_use_sparse_emit` (Tier 2/3, $`T \ge 32`$, at least 16 block groups, at most $`T`$ unique points, strict test `20 * per_blk_ops > 27 * sparse_ops`) and runs `poly::eval_sparse_payload_slab_gf{16,32}`; the per-block slab width comes from `choose_emit_slab_bytes` (target $`768\,\mathrm{KiB} / (T \cdot \mathrm{planes})`$, cap $`\min(\mathrm{row\ stride}, 512)`$, floor $`\min(\mathrm{cap}, 192)`$ when $`T \cdot \mathrm{planes} \le 16384`$ and 64 bytes above) |
| Scratch sizing | `required_emit_scratch_bytes`, including a `FountainCachePolicy` overload: for $`T > 1`$ it is $`\mathrm{clamp}(\mathrm{max\_threads}, 1, 128) \cdot W + 256`$ with the per-worker term $`W = \max(4Td, 2 M d_2)`$ for `Full` and `NoDfs`, and $`W = 4T \min(d, w)`$ for `Minimal`, whose emission runs in column tiles of $`w = 256`$ bytes ($`w = 128`$ when $`T = 65{,}536`$; `minimal_emit_tile_bytes`). For $`K = 1`$ it is 64, after the four-plane overflow check, and it is 0 on invalid input or overflow. It does not depend on the persistent total. `required_emit_set_scratch_bytes` does not depend on the policy. `required_const_emit_scratch_bytes(K, S, max_threads)` equals the `Minimal` value and sizes the `const` single-repair and batch overloads; the `const` `emit_repair_set` uses `required_emit_set_scratch_bytes` |
| Persistent cache policy | `FountainCachePolicy::{Full, NoDfs, Minimal}` through the `required_workspace_bytes(..., policy)` and `reset(..., policy)` overloads. The policy is stored in bits 9:8 of the private `dfs_leaf_log_` (`kCachePolicyShift = 8`), so the class layout is unchanged, and is read back by `cache_policy()`. `NoDfs` allocates no `dfs_dual_`. `Minimal` additionally allocates no `epoch_dual_` and sets the micro-coset rows $`c`$ to 0. Without `dfs_dual_`, `NoDfs` serves eligible Tier-3 epoch ranges of `emit_repair_batch` with a reversible in-place multi-radix $`\mathbb{F}_{2^8}`$ wavefront traversal directly on `epoch_dual_` (`build_nodfs_wavefront_schedule`, `eval_wavefront_leaf_to_impl`, `eval_wavefront_region_to_impl`), with an optional frontier checkpoint in scratch; it falls back to `emit_small_epoch_range` and temporary dual buffers when $`M < 32`$ or scratch cannot hold one leaf dual buffer. `Minimal` uses direct four-plane single-point emission and the direct planner for batches when $`T > 1`$. `emit_repair_set` uses the same planner under every policy. Repair bytes are identical under all three policies. Under `NoDfs`, epoch 0 of $`512 \le T \le 32{,}768`$ lends the idle `epoch_dual_` to the DFS traversal (§8.4) |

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
| [Lemma 4.4c](math.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase) persistent traversal | `FountainEncoder::dfs_eval_leaf_` with `dfs_dual_[0..1]`, or the borrowed `epoch_dual_` under `NoDfs` in epoch 0 (§8.4) (256-point leaves for $`\log_2 M \ge 9`$; single-leaf path for $`M \in \{32, \dots, 256\}`$). Leaves are produced by `emit_repair_batch` and by the sequential promotion in consecutive `emit_repair` / `emit_repair_planes` calls (§4.2) |
| Eligibility and use | `should_use_epoch_rebase`: $`t \ge 1`$, epoch $`\ge 1`$, and ($`t \ge 9`$ or epoch $`\ge 32`$). Single emission (`emit_repair_planes`, `emit_repair`) first tries the resident-leaf hit, the micro-coset hit, and sequential promotion (§4.2). On a cold or non-sequential miss for an eligible epoch, it takes the epoch path if that epoch is already cached or if `prospective_t3_hits` reaches 16. Sequential promotion can fill `epoch_dual_` for an ineligible epoch, but later cold misses there still use the 4-plane evaluation. That count includes the current request: `last_t3_hits_ + 1` (saturating) for the same epoch, otherwise 1. It attempts the rebased evaluation only when its scratch allocations succeed, and otherwise falls back to the 4-plane evaluation. `record_t3_epoch_hit` updates `last_t3_epoch_` / `last_t3_hits_` only on successful exits: dfs or micro-coset hits, promotions, and cold evaluations. A `WorkspaceTooSmall` failure therefore leaves the count unchanged. Requests to ineligible epochs, such as epoch 0, also leave it unchanged. For an eligible epoch $`\ge 1`$, batch emission (`emit_repair_batch`) engages the epoch path in three cases: the epoch is already cached, the batch spans at least 16 coordinates of it, or the accumulated hit count reaches 16. That count includes the batch's span. On epoch 0 with $`T \ge 512`$ and an `epoch_dual_` buffer, a sub-block batch uses the persistent DFS traversal (`dfs_dual_`, or the borrowed `epoch_dual_` under `NoDfs`) if it spans at least 16 coordinates or the traversal is already warm on the same block, whatever its starting leaf. Otherwise it uses the direct planner |

Callers: `emit_repair_planes`, `emit_repair`, `emit_repair_batch`.

### 4.7 Decoding Across Epochs

| math.md item | Code (`src/internal/fountain/fountain_decoder.cpp`) |
| :--- | :--- |
| [Theorem 4.6](math.md#471-anchor-epoch-basis-shift-theorem-46) anchor selection | `build_epoch_plan` returning `EpochPlan` (up to `kMaxEpochRuns = 16` runs; anchor credit for epoch 0 covers the systematic block and the output evaluation) |
| [Corollary 4.6a](math.md#471-anchor-epoch-basis-shift-theorem-46) chaining | `build_additive_rebase_plan(log_t, cur ^ next, ...)`, `apply_additive_rebase_dual`, `apply_additive_rebase_4plane` |
| Rebase qualification | `epoch_rebase_threshold_x8` for chained runs: $`108 + 2t`$ on GFNI backends, $`56 + t`$ otherwise; `complete_block_rebase_threshold_x8` for the complete-block shortcut: $`36 + t`$ on GFNI backends, $`32`$ otherwise (units of 1/8 multiply per byte) |
| [Proposition 4.7](math.md#472-direct-fusion-of-a-few-sparse-repairs-proposition-47) | `compact_c1_allowed` holds when $`k_s = 0`$ (even with the test cap set) or when $`k_s \le`$ `sparse_direct_max_count` with no test cap override; the compact path also requires a polynomial term, $`t \ge 1`$, at most 16 dense blocks, a scratch fit, and, for dense masks, an independent 1 MiB mask ceiling. The scaled $`e_0 \times k_s`$ matrix `c1_mat` is built once before the workers start, with one batch inversion per row tile; tiles target 65,536 elements but always contain at least one whole row |

### 4.8 Workspace Formulas

**Encoder** (`FountainEncoder::required_workspace_bytes`, via `compute_persistent_layout`). With $`T = 2^t`$, $`d =`$ `fountain_plane_row_stride(S)`, $`d_2 =`$ `alias_free_row_stride(2L)`, $`c =`$ `compute_emit_cache_rows(T, cfg)`, $`M = \min(T, 65536)`$, $`A =`$ `sizeof(EncoderAuxState)` (the traversal bitmaps and masks; 128 bytes after alignment on x86-64), and indicators $`F`$ (policy `Full`), $`N`$ (policy not `Minimal`), and $`I`$ (`cfg.incremental_epoch_rebase == true`):

```math
\mathrm{WS}_{\mathrm{enc}} = 4Td + \mathrm{align}_{64}(K) + \mathrm{align}_{64}(A) + N \cdot 4cd + N \cdot [\,t \ge 1\,] \cdot 2 M d_2 \cdot \big( 1 + F \cdot [\,\min(t, 16) \ge 5\,] \big) + 640 + \Delta\mathrm{WS}_{\mathrm{inc}} ,
```

where $`\Delta\mathrm{WS}_{\mathrm{inc}} = 0`$ for the default $`I = 0`$ (and whenever $`N = 0`$ or $`t = 0`$), and for opt-in `incremental_epoch_rebase == true` ($`I = N = [\,t \ge 1\,] = 1`$, `fountain_encoder.cpp:4836-4855`):

```math
\Delta\mathrm{WS}_{\mathrm{inc}} = \mathrm{align}_{64}\!\big(\mathrm{sizeof}(\mathrm{IncrementalRebaseState})\big) + 2 M d_2 \cdot \big(1 + F \cdot [\,9 \le t \le 15\,]\big) + 384
```

(raising alignment slack from $`640`$ to $`1{,}024`$ bytes, and reserving the twin traversal buffer when `has_dfs && epoch_log_rows >= 9 && epoch_log_rows < 16`, i.e., `Full` and $`9 \le t \le 15`$). Worked example, $`K = 100`$, $`S = 1409`$, default configuration ($`I = 0`$): $`T = 128`$, $`t = 7`$, $`L = 353`$, $`d = 384`$, $`d_2 = 768`$, $`c = 16`$, $`M = 128`$. Then $`4Td = 196{,}608`$, $`\mathrm{align}_{64}(100) = 128`$, $`\mathrm{align}_{64}(A) = 128`$, $`4cd = 24{,}576`$, the epoch and traversal buffers take $`2 \cdot 2 \cdot 128 \cdot 768 = 393{,}216`$, and the alignment slack is 640, for a total of **615,296 bytes** (`Full`). `NoDfs` drops one traversal buffer pair, giving 418,688 bytes. `Minimal` keeps only the planes, mask, auxiliary state and slack, giving 197,504 bytes. Emission scratch is separate (`required_emit_scratch_bytes`, `required_emit_set_scratch_bytes`).

**Decoder** (`FountainDecoder::required_workspace_bytes` is the exact total; the terms here are its main components). It is independent of the largest packet identifier and is the larger of two layouts. The stateful layout (`reset`, `add_packet`, `decode`) holds the decoder state, a $`K`$-slot physical payload pool of four $`K`$-row planes ($`4Kd`$ bytes, about 1.004 times the block), the slot, heap and repair-hash arrays, the decode scratch, and 2,048 bytes of slack. The borrowed layout (`decode_block` and the stateless form) omits the pool, adds the wire pointer tables, and reserves the larger of the decode scratch and a survivor-overlap staging area of $`KS`$ bytes plus one `DstInterval` per source. The decode scratch (`compute_decode_scratch_bytes`) is the index, mask and Cauchy-tile tables, plus `std::max(swap_total, midpoint_total)`, plus 16 KiB of alignment padding. `swap_total` covers the Swap-Ratio locators plus the larger of the sparse-tree-and-worker-pool term and the Cauchy burst weights; `midpoint_total` covers the two half `SparsePayloadTree`s of the midpoint bypass (§8.2) plus the larger of their scalar evaluation scratch (doubled with two or more threads) and the worker pool. The worker pool is the maximum, over every permitted slab count, of per-worker vertically tiled arenas: Regime C2, midpoint and hybrid tiles of $`T + K`$ rows plus `poly::sparse_payload_merge_scratch_bytes` at a tile width capped by `effective_sparse_tile_cap` (256 bytes on one worker, 128 or 64 bytes on larger pools when $`T`$ times the plane count is large), and dense, hybrid and residual tiles of $`2T + K + 32`$ rows at a width of 64 to 256 bytes chosen so that a tile stays near 2 MiB. No regime allocates a full-width slab. At run time `check_bc_fit` and `check_bypass_fit` size the actual layout, stepping the tile width down on tight workspaces; on one thread the bypass may use a 384-byte tile (`bypass_sparse_tile_cap`), and the dual-packed merge spans `r_off + L` bytes. The historical untiled bound is still checked once against the unsplit width, which preserves the overflow guards (for example $`K = 9`$ with $`S = 2^{58}`$ returns 0), and an overflow, as can happen on ILP32 targets, returns 0. Example, one thread: $`K = 16384`$, $`S = 65536`$ needs about 1.110 GiB (about 1.199 GiB with eight threads), down from 4.108 GiB at `625a433` and 8.045 GiB untiled (`tests/test_fountain_decoder_ram.cpp`).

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
| `StreamShortFrame` (F1) | 2–9 bytes (source); 6–8 bytes (short repair), otherwise 8–14 bytes | `include/cheetah_rateless/stream.hpp`; `kMinBytes = 2`, `kMaxBytes = 14`. Source: tags `0xC4`, `0xC5`, `0xC6` followed by a 1-, 2- or 3-byte sequence number (2, 3 or 4 bytes), and the `StreamCompactFrame` tags `0xC1`–`0xC3` above that (5, 7 or 9 bytes); widths are minimal. Repair: when `is_short_repair()` holds (canonical anchored, GF16, window length at most 256, `win_start` below $`2^{32}`$), tags `0xC7`, `0xC8`, `0xC9` carry a 2-, 3- or 4-byte little-endian `win_start` (the minimal width) and a 3-byte little-endian word `((len - 1) & 0xFF) \| (coord_low << 8)` with bit 23 clear; any other valid header uses the M2-Var form. `repair_seq` is dropped. `encoded_size_from_prefix` needs 1 byte (11 for `0xC0`); `0xCA`–`0xFF` are rejected, and so is an M2-Var encoding of a header that has a short form |
| `StreamRelativeFrame` (F2) | 2 bytes (source); 5, 6 or 7 bytes (repair) | `include/cheetah_rateless/stream.hpp`; big-endian bit fields with the kind in the top bits of byte 0. `0` + 15-bit sequence (2-byte source); `11` + 15-bit `win_start` + 15-bit coordinate + 8-bit $`\mathrm{len} - 1`$ (5-byte GF16, window 1–256); `1000` + 15-bit `win_start` + 14-bit $`\mathrm{len} - 1`$ + 15-bit coordinate (6-byte GF16, window 257–16,384); `1010` + 15-bit `win_start` + 14-bit $`\mathrm{len} - 1`$ + 23-bit coordinate (7-byte GF32); `1001` and `1011` are reserved. Repairs must be canonical anchored. `deserialize(in, min_seq, max_seq, out, consumed)` rejects `max_seq < min_seq` before subtracting, then requires `max_seq - min_seq < 32768` (`kMaxSpan`), reconstructs `min_seq + ((low15 - min_seq) mod 2^15)` and rejects results beyond `max_seq`, sources above `kStreamMaxSequence`, `win_start + len` overflow, and a 6-byte GF16 repair whose window is at most 256. The coordinate fields carry `coord_low`; decoding restores the anchor bit (`0x8000` for GF16, `0x800000` for GF32) before re-checking canonical anchoring. Because $`2^{15}`$ equals the source domain, F2 is for transports that authenticate `[min_seq, max_seq]`; use F1 or M2-Var otherwise |

`RepairHeader::validate` additionally requires `win_end_exclusive >= win_start` and a window length below $`2^{15}`$. Decoder admission (`validate_repair_header`) further requires the configured parity field, a window length within the configured window and history ring, and the exact repair payload length. Repair payloads are $`2\lceil S/2 \rceil`$ bytes (`StreamParityField::GF16`, the default `kDefaultStreamParityField`) or $`4\lceil S/4 \rceil`$ bytes (`StreamParityField::GF32`). Encoder source sequence numbers are bounded by `kStreamMaxSequence` $`= 2^{64} - 33`$; `repair_seq` may reach $`2^{64} - 1`$, after which repair emission reports exhaustion.

### 5.2–5.4 Encoder

| math.md item | Code (`src/internal/stream/stream_encoder.cpp`) |
| :--- | :--- |
| [Theorem 5.1](math.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization), chunk commit | `serval::StreamEncoder::add_source_packet`; schedule `StreamChunkSchedule::Flat256`. The production encoder cap is `compute_encoder_max_chunk`: 16 for $`W \le 128`$, and for $`W \ge 129`$ the configured cap limited to $`\mathrm{clamp}(\mathrm{floor\_pow2}(W/4), 64, 256)`$, which with the default cap gives 64 for $`W \le 511`$, 128 for $`512 \le W \le 1023`$ and 256 above. When $`W \le 128`$ and $`S \le 128`$, the E1 direct-Cauchy path (§8.5) bypasses chunks and banks entirely; the public `stream_effective_max_chunk_size` returns only the configured cap (e.g. 128 at $`W = 128`$, where the encoder uses 16) |
| [Theorem 5.2](math.md#53-theorem-52-the-single-read-weighted-fold) weighted fold & [§5.3.1](math.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) pacing | The 16-row coset accumulators. Eligible contiguous folds process the whole active width in one pass (`fold_superblock_run_contiguous`, §8.3); the compact descriptor path steps over column slabs of at most 4,096 bytes ($`\mathbb{F}_{2^{16}}`$) or 2,048 bytes ($`\mathbb{F}_{2^{32}}`$), clipping the last slab. One active coset per bank for $`W \le 1024`$, up to four above, and a deadline-paced next bank for $`W \ge 128`$ (`compute_use_next_bank`, off under E1; pacing in §8.3 and polynomial-domain pacing / multi-leaf fusion / deferred front drain in §9.6) |
| [§5.4](math.md#54-keyed-parity-cosets-and-the-88-f4-syzygy) keyed anchors | Coordinate generator in `include/cheetah_rateless/stream.hpp` |
| Emission | `StreamEncoder::emit_repair`, `emit_repair_batch`, `advance_window` |

### 5.5 Decoder

| math.md item | Code (`src/internal/stream/stream_decoder.cpp`) |
| :--- | :--- |
| Stages 1–3 driver | `serval::StreamDecoder::add_source_packet`, `add_repair_packet`, `add_repair_batch`; `run_stage3` |
| Stage 3b, Theorem 5.3 & [§5.5.1](math.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `solve_dense_cauchy_block` (`stream_decoder.cpp:5780`): coset compression from $`E \ge 32`$ plus Wave-D 3-route accelerated burst solver (`4B.1`) and $`s_4`$-quotiented FWHT weights (`4B.2`, §9.4) |
| Stage 3c | `run_staircase_rref` (general bound $`\min(\mathrm{ring\_cap}, 1024)`$ via `compute_rref_limit`; persistent tableau $`\min(W, \mathrm{rref\_lim}, 512)`$ via `compute_prref_col_cap`, `stream_decoder.cpp:487-509`), the multi-block Schur path, the same-coordinate spanning forest and opt-in cycle check |
| Transactions, integrity & trust-transport default | `ComponentTx`, `EvictionTx`, `verify_candidates_before_commit`; `StreamConfig::verify_wire_consistency` (`include/cheetah_rateless/stream.hpp:178`, default `false` — trusts authenticated transport, skipping redundant all-known repair / duplicate source / duplicate active repair / overdetermined / fundamental-cycle payload re-verification in $`O(1)`$; toggle prospectively via `StreamDecoder::set_verify_wire_consistency` at `include/cheetah_rateless/stream.hpp:2295` / `stream_decoder.cpp:15133`; odd-$`S`$ zero-padding, empty-window zero payload, and header/bounds checks remain always fail-closed) |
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
| Adopted rules | `src/internal/core/thresholds.hpp` (`mode1_tau_direct`, `mode1_tau_residual`, `choose_parallel_plan`, `ccd_thread_cap`; `use_dyadic_newton_block0` is calibration-only). The production Mode 2 chunk cap of Exp 5 is `compute_encoder_max_chunk` (`src/internal/stream/stream_encoder.cpp`); the chunk-schedule policy in `thresholds.hpp` (`choose_mode2_chunk_policy`) is calibration output — at $`W = 256`$ it selects `SmallFlat64Ring`, and the default production cap there is also 64 |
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
| `src/serval_c.cpp`, `cmake/c_api.cmake` | C ABI implementation (ABI version 1, `SERVAL_C_ABI_VERSION`; **`200`** exported `serval_*` functions across `include/serval/serval_c.h` and `cmake/c_api.cmake`: `168` immutable baseline exports — the `166` of Wave C-2.5 plus `serval_stream_decoder_{set_,get_}verify_wire_consistency` from Wave C-4.5 — plus `32` Wave-D additive exports detailed in §9.5; `sizeof(serval_fountain_config_t) == 24 B` unchanged) |
| `tests/`, `.github/workflows/ci.yml` | Unit, theorem, differential, adversarial, C ABI tests, manifest-driven ELF/ABI auditor `tests/audit_isa.py`, and 7-job CI workflow `.github/workflows/ci.yml` |

---

## 8. Wave C-2.5 Algorithms

This section was verified against the working tree after commit `c1c04e1`. Line numbers name the current definitions and will drift as the files change; the function names are the stable references. The derivations of the new identities, which [math.md](math.md) does not yet contain, are in §6 of `docs/FUNDAMENTAL_ALGORITHMS.md`. Throughout, $`w_s = s_s(x)`$ denotes the subspace polynomials at the evaluation point, computed as $`w_0 = x`$, $`w_{s+1} = w_s^2 \oplus w_s`$, and `kTowerLchTables.s_basis[s][p]` $`= s_s(v_p)`$.

> [!NOTE]
> The track names overlap. "W1" and "W5+" in `poly_trees.cpp` comments refer to the earlier Wave B-3A changes (the 1D $`\mathbb{F}_{2^{32}}`$ transform decoupled into two $`\mathbb{F}_{2^{16}}`$ halves, and the adjoint-evaluator cancellation). "Track W-1" through "Track W-5" are the Wave C-2.5 tracks mapped below.

### 8.1 Zero-Scratch Single-Point and Small Sub-Coset Evaluation (Track W-1)

All kernels are `KernelTable` members (`src/internal/kernels/kernels.hpp`, section 10). The scalar definitions are the defaults; AVX2, AVX2+GFNI, AVX-512 and AVX-512+GFNI override them, and the NEON, SSSE3 and AVX-128 tables inherit the scalar kernels. `isa_has_native_eval_point` and `isa_has_native_eval_subcoset_small` (`fountain_encoder.cpp:781`, `:795`) detect an override by comparing the table entry with the scalar default.

| Item | Math | Code |
| :--- | :--- | :--- |
| Cand 1b: full single-point fold | $`P(x) = P_{\mathrm{lo}}(x) \oplus w_{n-1} P_{\mathrm{hi}}(x)`$ applied recursively over all $`2^n`$ rows ([§3.1](math.md#31-the-lch-novel-basis-and-its-butterflies) split at the top stage) | `eval_point_gf{8,16,32}` with `shortened_log_q >= log_n - 1` (including `kEvalNoShortening`); radix-4 leaves and a carry stack of at most 22 strip slots. Scalar: `scalar_eval_point_gf8` / `_gf16` / `_gf32` (`kernels_scalar.cpp:2904`, `:3016`, `:3148`); SIMD: `avx2_eval_point_gf*` (`kernels_avx2.cpp:9215`), `gfni_eval_point_gf*` (`kernels_avx2_gfni.cpp:7903`), `avx512_eval_point_gf*` (`kernels_avx512.cpp:8095`), `gfni512_eval_point_gf*` (`kernels_avx512_gfni.cpp:8464`) |
| Cand 1d: shortened-$`K`$ contraction | With $`p = n - 1`$, $`h = 2^p`$, $`Q = 2^q \le T/4`$: $`P(x) = (1 \oplus w_p) P_{\mathrm{lo}}(x) \oplus \gamma\, R_{\mathrm{tail}}(x)`$, $`\gamma = w_p \prod_{s=q}^{p-1} (1 \oplus s_s(v_p) \oplus w_s)`$, where $`R_{\mathrm{tail}}`$ has the coefficients $`c_{h-Q+k} \oplus c_{2h-Q+k}`$, $`0 \le k < Q`$ | Same kernels with `shortened_log_q <= log_n - 2`; they read exactly $`h + Q`$ rows (`src[h .. 2h-Q-1]` is never touched). The exponent is `shortened_eval_log_q` (`fountain_encoder.cpp:1420`): $`q = 0`$ when $`K \le h`$, else $`\lceil \log_2(K - h) \rceil`$, and `kEvalNoShortening` unless $`q \le t - 2`$. Valid only on the unrebased shift-0 `plane_[0..3]`; rebased `epoch_dual_` slabs and row-split chunks pass `kEvalNoShortening` |
| Cand P5: aligned sub-coset of at most 16 rows | Outputs $`P(z \oplus \omega_j)`$, $`0 \le j < m = 2^{\mu}`$, $`\mu \le 4`$, $`z = \mathrm{shift} \oplus \omega_{\mathrm{sub}}`$; the top $`n - \mu`$ stages fold along one path, then one size-$`m`$ transform ([§3.4](math.md#34-subtree-skipping-evaluation-and-dense-subtree-promotion)) | `eval_subcoset_small_gf{8,16,32}` (`kEvalSmallSubcosetMaxLog = 4`; accumulator of at most 4 KiB, no workspace). `sub_log_n == 0` forwards to `eval_point_gf*` at $`z`$. The Cand 1d contraction is used only when `sub_log_n <= shortened_log_q`; otherwise all $`2^n`$ rows are read. Scalar: `scalar_eval_subcoset_small_gf*` (`kernels_scalar.cpp:3294`) |
| Cand 2: row-split parallel single point | $`\bar{X}_{a 2^m + j}(x) = \bar{X}_j(x)\, \bar{X}_a(s_m(x))`$, so $`P(x) = \bigoplus_a \bar{X}_a(s_m(x))\, P_a(x)`$ over chunks $`P_a`$ of $`2^m`$ rows; chunk weights are $`\prod_{b : a_b = 1} w_{m+b}`$ | `try_eval_point_row_split_impl` (`fountain_encoder.cpp:2027`): at most `kCand2MaxRowChunks = 16` chunks, partials on the stack (`16 * 4 * 384` bytes), each chunk at least `parallel_min_slab_bytes`, at most `eff_threads` workers. Shortened blocks split $`P_{\mathrm{lo}}`$ into at most 8 chunks, chunk $`a`$ weighted $`(1 \oplus w_p) \prod_{b : a_b = 1} w_{m+b}`$; when $`q \ge m`$ the tail adds $`k = 2^{q-m}`$ chunks from rows $`[2h - Q, 2h)`$, tail chunk $`b`$ weighted $`\gamma \prod_{i : b_i = 1} w_{m+i}`$, and the same term is XORed into the weight of the overlapping low chunk $`2^{p-m} - k + b`$ (which covers rows $`[h - Q, h)`$); when $`q < m`$ the tail is one $`Q`$-row chunk of $`C_{[h-Q, h)} \oplus C_{[2h-Q, 2h)}`$ weighted $`\gamma`$, folded inline after the join when no spare thread exists or it is below `parallel_min_slab_bytes` |
| Cand 2: column split | Lanes are independent | `eval_point_hybrid_to_wire` / `_to_planes` (`fountain_encoder.cpp:2388`, `:2472`): column slabs of whole cache lines when `plane_bytes > 384` or at least two lines per thread; row split when `plane_bytes <= kCand2MaxRowSplitPlaneBytes` (384) and $`t \ge 3`$ ($`t \ge 4`$ if shortened); otherwise one serial `eval_point` pass if `use_w1_eval_point_1t` holds, else the legacy `fft_subcoset` path |
| L2 row blocking | Same chunk identity with `eval_high_weight` (`:1525`) | `eval_point_l2_blocked_range` (`:1652`): power-of-two row blocks of at most 384 KiB and 256-byte column tiles, chosen by `should_l2_block_eval_point` (`:1852`: $`t \ge 5`$, range above 64 bytes, and an active footprint above 384 KiB or at least 64 rows with a row stride of at least 4,096 bytes) |
| Low-offset collapse in an epoch | For $`u = \mathrm{coord} \bmod 2^{16} < 2^d`$, $`\omega_u \in V_d`$, so $`\bar{X}_k(\omega_u) = 0`$ for $`k \ge 2^d`$ | `eval_point_epoch_dual_to_planes` (`:2816`) reads only $`2^{\min(\log_2 M,\ \lfloor \log_2 u \rfloor + 1)}`$ rows of `epoch_dual_`; $`u = 0`$ copies row 0 |

**Dispatch and crossovers.** The measured gates are `use_w1_eval_point_1t` (`:812`; always on AVX2+GFNI and AVX-512+GFNI, and whenever a plane is at least 1,024 bytes), `use_w1_p5_planes` (`:872`), `use_w1_p5_epoch_dual` (`:936`) and the multi-thread probes `p5_planes_is_mt_active` (`:844`) and `p5_epoch_dual_is_mt_active` (`:917`). On AVX-512+GFNI with one worker, a high in-epoch offset, $`M \ge 4096`$ rows and planes below 1,024 bytes, `eval_point_epoch_dual_to_planes` keeps the single-pass `fft_subcoset_gf16` path.

**Callers.** Cold or non-sequential misses of `emit_repair` / `emit_repair_planes` (step 4 of the order in §4.2) use the P5 micro-coset fill (`eval_subcoset_p5_planes`, `:3011`, or `eval_subcoset_p5_epoch_dual`, `:2934`; at most 16 rows) or the hybrid single-point evaluator when the crossovers above select them, and the scratch-backed `fft_subcoset_gf*` path otherwise. Singleton blocks in `emit_repair_set` use `eval_point_gf*` through `emit_group_slab_direct` under the same `use_w1_eval_point_1t` crossover. The zero-scratch paths still run the public scratch-capacity preflight, so the scratch contract is the same on every instruction set. The `ParallelForFn` overloads of `emit_repair` and `emit_repair_planes` pass the pool to the hybrid evaluator. The `const` overloads evaluate only from the immutable `plane_[0..3]`, rewind `scratch`, and never touch the caches, `active_tier()` or `emitted_repairs()`; any nonzero `required_const_emit_scratch_bytes(K, S, max_threads)` (`:4282`, equal to the `Minimal`-policy emission scratch of §4.2) is sufficient for the `const` single-repair and batch overloads, while the `const` `emit_repair_set` is sized by `required_emit_set_scratch_bytes`.

### 8.2 Regime C Midpoint Bypass Kernels (Track W-2)

Track W-2 accelerates the packet-midpoint shortened-Lagrange decode with root-spectrum bypass, `decode_regime_c_root_bypass` (`fountain_decoder.cpp:5531`). That decode splits the $`K`$ received coordinates into $`U_L`$ ($`\lfloor K/2 \rfloor`$ points) and $`U_R`$ (the rest), builds one `SparsePayloadTree` per half, and writes each missing output as

```math
P(\omega_l) = D_G(\omega_l) \big( \widehat{N}_L[l]\, \widehat{A}_R[l] \oplus \widehat{N}_R[l]\, \widehat{A}_L[l] \big), \qquad D_G(x) = \prod_{g = K}^{T - 1} (x \oplus \omega_g),
```

with the received-point weights $`v_i = Y_i / \big(D_G(a_i) A'(a_i)\big)`$ and $`A'(a_i) = A_L'(a_i)\, A_R(a_i)`$ for $`i \in U_L`$ (symmetrically for $`U_R`$). Track W-2 changes how these quantities are computed, not the formula. The new kernels are `KernelTable` section 11 (`kernels.hpp`), with GFNI overrides of all five and AVX2 / AVX-512 overrides of all but `mul_vec_gf32`.

| Item | Math | Code |
| :--- | :--- | :--- |
| `[W2-S1a]` fused tree build ("fused R4") | Children's spectra and leaf quotient matrices in one bottom-up pass; a radix-4 supernode absorbs its two children, whose coefficient polynomials are never materialized | `build_sparse_payload_tree_gf32_fused` (`poly_trees.cpp:9836`; layout counted by `count_sparse_tree_layout_gf32_rec`, `:4211`); pointwise products by `KernelTable::mul_vec_gf32`. The omitted children carry the tag pair `poly[0] = kOmittedR4Magic0` (`0x4F4D4954`, "OMIT") and `poly[deg] = kOmittedR4MagicLead` (`0x52344F4D`, "R4OM"), checked by `is_omitted_absorbed_r4_child`, and `SparsePayloadTree::absorbed_r4_polys_omitted` is set. Consumers that need those polynomials obtain them without mutating the tree: the Bostan fallback given the sparse tree inverse-transforms the cached child spectra, the generic Bostan path multiplies the materialized monic grandchildren, and the frequency-domain adjoint evaluator transforms both grandchildren and multiplies |
| `[W2-MT]` two trees in parallel | $`U_L`$ and $`U_R`$ are independent | `build_two_sparse_payload_trees_gf32_par` (`:9841`), used when $`K \ge 256`$ and both tree workspaces fit |
| `[W2-S1b]` simultaneous derivative and cross evaluation | One transposed (adjoint) descent of the tree evaluates two right-hand sides at all roots $`r_i`$ of $`A`$: the formal derivative $`A'`$ (§3.3, with $`\bar{X}_{S_0}' = 1`$ when $`\deg A = S_0`$) and $`B \bmod A`$ for the other half's locator $`B`$ | `eval_deriv_and_cross_with_sparse_tree_gf32` (`:9855`): one empty-coset search `find_empty_coset_gf32` giving the shift $`\sigma`$, one root transform, one `batch_inv_gf32`, and the shared descent `sparse_adjoint_dual_eval_rec_gf32`; direct evaluation for $`\deg A \le 16`$; `eval_deriv_and_cross_bostan_fallback_gf32` when no empty coset exists or scratch is tight. Two-tree parallel form: `eval_deriv_and_cross_two_trees_gf32_par` (`:9864`), which also returns the shift-0 root spectra $`\widehat{A}_L`$, $`\widehat{A}_R`$ |
| `[W2-S2]` 2D Cantor planar transform | Index $`k = rC + c`$ with $`C = 2^{\ell}`$: $`\bar{X}_k(x) = \bar{X}_c(x)\, \bar{X}_r(s_{\ell}(x))`$, so the top $`q - \ell`$ stages are an $`M`$-point transform in $`y = s_{\ell}(x)`$ at shift $`s_{\ell}(\mathrm{shift})`$ on every column, followed by one $`C`$-point transform per row at shift $`\mathrm{shift} \oplus \omega_{rC}`$ | `lch_gf16_planar_2d_with_scratch` (`:454`) and `lch_gf32_planar_2d_with_scratch` (`:792`), $`q \in [11, 16]`$, $`\ell = 12`$ for $`q \ge 15`$ (recursing into $`16 \times 256`$) and $`\ell = 8`$ otherwise, 8 / 16 KiB of stack planes and column tiles of at least 64 bytes. Only the **AVX2+GFNI** and **AVX-512+GFNI** tables provide native `lch_fft_1d_gf16` / `lch_ifft_1d_gf16` overrides (plain AVX2 at `kernels_avx2.cpp:10533` and plain AVX-512 at `kernels_avx512.cpp:9223` install `&detail::scalar_lch_fft_1d_gf16`). The $`\mathbb{F}_{2^{16}}`$ planar 2D form runs on every non-GFNI SIMD table (AVX2, AVX-512, NEON, SSSE3, AVX-128) for $`q \ge 11`$; the $`\mathbb{F}_{2^{32}}`$ planar 2D form runs for high shifts ($`\mathrm{shift} \gg 16 \ne 0`$) on every SIMD table and for low shifts on the non-GFNI SIMD tables (while GFNI tables take the decoupled native 1D path on low shifts). Below $`q = 11`$ those non-GFNI tables use the scalar loops |
| `[W2-P1]` radix-4 merge | $`N_u = \bigoplus_{i=0}^{3} B_i N_{c_i}`$ with $`B_i`$ the product of the other three child locators, formed per quarter coset $`\omega_{iQ} \oplus V_{\log_2 Q}`$ of the size-$`S`$ grid, then one size-$`S`$ inverse transform | `merge_sparse_rec_gf32` (`:7105`), radix-4 branch: quarters are processed in order 0, 1, 2, 3 with one fused `KernelTable::mac4_rows_gf32` pass each. For quarters 0–2 the children enter the multiply-accumulate in operand order 3, 0, 1, 2, because child 3 is transformed out of place straight into the destination quarter (exact alias `s0 == dst`); quarter 3 runs last, after in-place child transforms, in order 0, 1, 2, 3. Transforms go through `fft_gf32_decoupled` / `ifft_gf32_decoupled` / `fft_oop_gf32_decoupled` (`:6887`, `:6907`, `:6927`), which run two $`\mathbb{F}_{2^{16}}`$ plane pairs when every twiddle is in $`\mathbb{F}_{2^{16}}`$. Peak scratch $`1.75 S`$ rows with an in-place destination, $`2.75 S`$ without |
| `[W2-P2]` in-place root | | `merge_sparse_payload_slab_gf32(..., dst_row_cap)`: with `byte_begin == 0`, `dst_row_cap >= next_pow2(k_s)` and `row_stride == align_up(byte_end, 64)`, the root merge works in the output slab |
| `[W2-P3]` dual-packed L+R merge | The merge is lane-wise linear and both trees have the same topology when $`\lvert U_L \rvert = \lvert U_R \rvert`$, so one transform serves both halves packed side by side in a row; only the pointwise spectra differ | `merge_sparse_dual_payload_slab_gf32` (`:10044`) and the parallel `merge_sparse_dual_payload_slab_par_gf32` (`:10065`, stepping down 16 → 8 → 4 → 2 → 1 ways on tight workspaces); kernel `KernelTable::mac4_dual_rows_gf32` (left slice `[0, w)` with coefficients `cL`, right slice `[r_off, r_off + w)` with `cR`; the gap `[w, r_off)` is zeroed before inverse transforms). The decoder enables it when the tier is 32, $`L \le 32`$ bytes, $`\deg A_L = \deg A_R`$ and there is one strip, with `r_off` 16 for $`L \le 16`$ and 32 otherwise (`use_dual_packed`, `fountain_decoder.cpp:6054`) |
| 1-CCD 8T under AUTO | Sparse work is $`O(K \log^2 K)`$, not $`O(KS)`$ | `effective_sparse_parallel_threads` (`fountain_decoder.cpp:3437`): estimated work $`4 K L \lceil \log_2 K \rceil^2`$; the CCD footprint is $`\max(KS, \min(\mathrm{work}, 15\,\mathrm{MiB}))`$, which stays below the 16 MiB two-CCD cliff of `thresholds::ccd_thread_cap`, so for payloads below 16 MiB AUTO stops at 8 threads (one CCD). `CappedParallelFor` (`:3469`) bounds every dispatch to that many chunks |

### 8.3 Mode 2 Encoder Super-Block Fold (Track W-3)

The encoder's weighted fold is [Theorem 5.2](math.md#53-theorem-52-the-single-read-weighted-fold) with a shifted chunk origin, called "Theorem 4A" in the sources. A chunk of $`G = 2^g`$ rows at `base` lies in the aligned super-block of $`B`$ = `eff_max_chunk` rows that contains it, and its inverse transform $`\hat{d}`$ is taken at the shift $`\omega_{\mathrm{base} \bmod B}`$ (an $`\mathbb{F}_{2^8}`$ element). With $`h_c`$ the anchor relative to the chunk origin and $`h_B`$ the anchor relative to the super-block origin, the weights are

```math
\lambda_t = s_g(h_c)^{-1} \prod_{r=0}^{g-5} s_{4+r}(h_B)^{t_r}, \qquad p_j = \bigoplus_t \lambda_t\, \hat{d}_{16t+j},
```

and every chunk of the super-block shares the same final 16-point forward transform at shift $`h_B`$. Derivation: §6.3 of `docs/FUNDAMENTAL_ALGORITHMS.md`.

| Item | Math | Code (`src/internal/stream/stream_encoder.cpp`) |
| :--- | :--- | :--- |
| Shifted-origin fold weights | $`\lambda_t`$ above, built by doubling $`\lambda_{2^r + t} = \lambda_t\, s_{4+r}(h_B)`$ for $`t < 2^r`$ | `compute_fold_weights_gf16` / `_gf32` (`:453`, `:479`); `h_c = omega(anchor ^ (base & 32767))`, and `h_B` is the same with `base & 32767` rounded down to a multiple of $`B`$ (the super-block size, called `G` in the source comment) |
| `W3-ZM`: zero-merge at `cur_log = 4` | Each 16-row leaf $`u`$ is transformed on its own at shift $`\omega_{16u}`$; its weight is $`1 / s_4(h_B \oplus \omega_{16u}) = 1 / \big(s_4(h_B) \oplus s_4(\omega_{16u})\big)`$, and $`s_4(\omega_{16u}) < 256`$ is the same byte in $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ | `kS4LeafOffsets` (`:532`); `fill_superblock_curlog4_weights_gf16` / `_gf32` (`:537`, `:568`) with one `KernelTable::batch_inv_gf{16,32}` over all anchors and leaves; `transform_planes_curlog4_slab` (`:821`). `ChunkMeta::cur_log` records the transform granularity (0 = raw). Single-threaded, `merge_two_siblings` (`:1025`) and the `Flat256` branch of `try_promote_at_start` (`:1078`) only coalesce metadata (no butterfly stages); with a thread pool they run the merge stages to the full chunk size. The fold side selects `cur_log = 4` when `parallel_for` is disabled |
| `W3-E`: fused super-block fold | $`p_j = \bigoplus_{\mathrm{chunks}} \bigoplus_t \lambda^{(c)}_t \hat{d}^{(c)}_{16t+j}`$ over a contiguous run of chunks in one super-block, then one 16-point transform per anchor | `collect_chunk_superblock_run` (`:2235`, at most 16 groups); `compute_superblock_run_weights_gf16` / `_gf32` (`:1646`, `:1695`), which takes the `W3-ZM` path when every piece is at `cur_log = 4`; `fold_superblock_run_contiguous` (`:1818`): one `KernelTable::matmul_gf{16,32}` of (anchors × groups), or `scale` + `mul_add` for one anchor, then `fft_gf*` of size 16 at shift $`h_B`$. Compact-descriptor form: `prepare_superblock_fold_desc` (`:1746`). Callers: `fold_pieces_run_into_bank` (`:2179`), `fold_chunk_range_into_bank` (`:2273`), `rebuild_bank_full` (`:2335`), `drain_evict_into_bank` (`:2437`), which are also reached from `materialize_pending_front` and `step_next_bank_pacing` |
| `W3-A+`: pending-front reconstruction | When the window start enters a transformed pending chunk, split it dyadically at $`\min(\mathrm{align}_{16}(W_{\mathrm{start}}), \mathrm{end})`$ and undo only the merge stages above each surviving piece | `materialize_pending_front` (`:2736`). Branch A (`cur_log == 4`, `W3-ZM`): no un-merge stages; at most two 16-point forward transforms, on the straddling leaf and on the 16-row front survivor. Branch B (`cur_log > 4`): one parallel pass of top-down `bfly_r2_fwd_gf8`; surviving pieces of at most 32 rows return to raw, pieces of 64 or more stay transformed |
| `W3-C`: next-bank deadline pacing | With $`F`$ the super-blocks in the next bank's range, start the next bank once fewer than $`F + \mathrm{margin}`$ repairs remain in the active bank (margin 2 for $`F \le 6`$, else 4), and spread its folds over the remaining repairs | `count_superblocks_in_range` (`:1634`); `compute_pacing_threshold` (`:3355`: capped at 6 for $`W \le 256`$; with `eff_max_chunk >= 128`, at least 8 for $`513 \le W \le 1024`$ and $`\min(2F + 2, 36)`$ for $`W > 1024`$, $`F \le 32`$); `step_next_bank_pacing` (`:3387`) |
| `W3-F`: AVX-512+GFNI $`\mathbb{F}_{2^{16}}`$ matmul tile | 3-multiply Karatsuba over $`\mathbb{F}_{2^8}[x]/(x^2 + x + \alpha)`$ | `gfni512_matmul_gf16_tile_u<2, 4>` (`kernels_avx512_gfni.cpp:2621`): 4 destination rows × 128 bytes per iteration in 2,048-byte tiles, at most 27 ZMM registers; used by `gfni512_matmul_gf16` (`:2776`) when at least 4 rows remain after the 8-row tiles and the range is at least 128 bytes. The encoder reaches it with 4 anchors per bank (`compute_bank_m`, `:399`: 1 for $`W \le 1024`$, `kMaxBankCosets = 4` above) |

### 8.4 Cache-Policy Role Sharing and Decoder Reciprocals (Track W-4)

**NoDfs epoch-0 role sharing ("1C+").** Under `FountainCachePolicy::NoDfs` there is no `dfs_dual_`, but `epoch_dual_` is allocated and is idle whenever emission stays in epoch 0, because epoch 0 needs no additive rebase ([§4.6](math.md#46-horizon-free-tier-2-emission-the-additive-epoch-rebase)). The encoder lends it to the persistent multi-radix DFS traversal for epoch 0, so `NoDfs` gains the sequential DFS emission path with no extra memory: the `NoDfs` workspace formula of §4.8 is unchanged and `sizeof(FountainEncoder)` stays 320 bytes on x86-64.

| Item | Code (`src/internal/fountain/fountain_encoder.cpp`) |
| :--- | :--- |
| Eligibility | `nodfs_borrows_epoch_dual_for_ep0` (`:3764`): `dfs_dual_[0] == nullptr`, `epoch_dual_[0] != nullptr`, epoch 0, and $`9 \le t \le 15`$ ($`512 \le T \le 32{,}768`$; at $`T = 65{,}536`$ every repair coordinate is already in epoch 1 or later) |
| Buffer selection | `active_dfs_buf_for_epoch` (`:3772`) returns `dfs_dual_` under `Full`, the borrowed `epoch_dual_` under the rule above, and `nullptr` otherwise |
| Mutual exclusion | Borrowing clears `epoch_valid_` and `aux->wf_active`; a later call for epoch $`\ge 1`$ that reaches `ensure_epoch_dual_` (`:6264`) clears `dfs_valid_` and rebuilds `epoch_dual_` by a direct rebase from the immutable `plane_[0..3]`. Cold misses and micro-coset hits leave borrowed epoch-0 state untouched |
| Users | `dfs_eval_leaf_` (`:6895`), sequential promotion in `emit_repair` / `emit_repair_planes` (step 3 of §4.2), the zero-scratch resident-leaf replay at the top of `emit_repair_batch` (`:7802`), and the Tier-2 DFS branch of the batch planner (path B). `has_single_emit_scratch_cap` (`:3788`) is the scratch preflight for single-packet promotion, matching `alloc_plane_scratch(T/2, row_stride)` without moving the high-water mark |

**Retired Wave C-2.5 `StreamDecoder` transform cache (`A1_fast_GO`).** In commit `c1c04e1`, `StreamDecoder` cached $`\tilde{d}`$ (the unshifted $`\mathbb{F}_{2^8}`$ inverse transform of a $`g_{\max}`$-row chunk) via `compute_dtilde_cache_slots`, `DtildeCacheSlot`, `dtilde_slot_index`, `dtilde_recip`, `mulhi_u64`, and `kMaxDtildeBytes` (using non-power-of-two slot counts $`\lfloor W / g_{\max} \rfloor + 2`$ for $`g_{\max} \ge 128`$ with 128-bit reciprocal modular indexing). All six `DtildeCacheSlot` symbols have since been **removed** from `src/internal/stream/stream_decoder.cpp` and superseded by reversible in-place 16-row shifted IFFT leaves together with the Wave D `4B.4` global rolling survivor polynomial $`Q_\gamma(X)`$ banks mapped in §9.4.

### 8.5 Tiny Windows, Short and Relative Frames, and C ABI (Track W-5)

| Item | Math | Code |
| :--- | :--- | :--- |
| E1 direct-Cauchy encoder for $`W \le 128`$ and $`S \le 128`$ | $`P_r = \bigoplus_c D_c / (x_r \oplus y_c)`$ ([§5.1](math.md#51-the-causal-cauchy-parity-model)) evaluated directly, 4 repairs at a time: one batch inversion of the $`4 \times n`$ matrix $`x_r \oplus y_c`$, then one $`4 \times n`$ matrix product | Gate `compute_tiny_direct_cauchy` (`stream_encoder.cpp:409`: `window_size <= 128 && packet_bytes <= 128`), which also disables the coset banks, the next bank and the eviction stash. Source coordinates are cached on arrival (`TinyCoordBuf`); emitters `emit_tiny_direct_cauchy_gf16` / `_gf32` (`:3877`, `:3980`), `kTinyBatchRows = 4`, writing straight to the wire when `plane_bytes` is a multiple of 32 |
| E1 single-row kernel ("+K") | One destination row, all sources, two-way instruction-level parallelism | `gfni512_matmul_gf16_row1_64` / `_row1_32` (`kernels_avx512_gfni.cpp:2693`, `:2731`) and `gfni_matmul_gf16_m1_32` / `_m1_64` (`kernels_avx2_gfni.cpp:1825`, `:1878`), taken by `matmul_gf16` when there is one destination row of 32 or 64 bytes ($`\mathbb{F}_{2^{16}}`$ only) |
| F1 `StreamShortFrame` | | `include/cheetah_rateless/stream.hpp:1111`; layout in §5.1 |
| F2 `StreamRelativeFrame` | 15-bit relative sequence numbers | `include/cheetah_rateless/stream.hpp:1468`; layout in §5.1 |
| C ABI | | 12 additive v1 exports in `include/serval/serval_c.h`: `serval_stream_short_frame_{size_from_prefix, source_size, repair_size, serialize_source, serialize_repair, deserialize}` and `serval_stream_relative_frame_{size_from_prefix, source_size, repair_size, serialize_source, serialize_repair, deserialize}` (both deserializers fill `serval_stream_compact_frame_t`), plus the `SERVAL_STREAM_FRAME_SHORT_*` and `SERVAL_STREAM_FRAME_RELATIVE_*` size macros. Historical Wave C-2.5 total: 166 `SERVAL_C_API` functions (subsequently expanded to 168 in Wave C-4.5 and 200 in Wave D; see §7 and §9.5) |

### 8.6 Tests

| Track | Tests |
| :--- | :--- |
| W-1 | `test_w1_eval_point_and_small_subcoset` (`tests/test_kernels.cpp`); `test_wave_c25_w1_eval_point_p5_and_cand2` (`tests/test_fountain.cpp`) |
| W-2 | `test_w2_sparse_and_decoupling_kernels` (`tests/test_kernels.cpp`); `test_wave_c25_w2` (`tests/test_poly_trees.cpp`); `test_wave_c25_track_w2` (`tests/test_fountain_decoder_ram.cpp`) |
| W-3 | `test_w3_zero_merge_superblock_and_pacing` (`tests/test_stream_algo_upgrades.cpp`); the `W3-F` tile boundaries in `tests/test_kernels.cpp` |
| W-4 | `test_wave_c25_nodfs_ep0_pair6_role_sharing` (`tests/test_fountain.cpp`); `test_wave_c25_w4_a1_fast_go` (`tests/test_stream.cpp`) |
| W-5 | `test_w5_e1_tiny_direct_cauchy` (`tests/test_stream_algo_upgrades.cpp`); the `W-5 +K` cases in `tests/test_kernels.cpp`; `test_short_frame_exhaustive` and `test_relative_frame_exhaustive` (`tests/test_headers.cpp`); `test_wave_c25_short_and_relative_framing` (`tests/test_c_api.cpp`) |

---

## 9. Wave D Algorithms, 200-Export C99 ABI & Governance

This section maps the frozen Wave D tracks (`D-0`, `D-1`, `D-2`, `D-3`, `D-4` C99 ABI, and `S7` ELF/CI governance) and the frozen Round-2 Mode 2 encoder pacing upgrade (§9.6) against the live repository sources. Every `file:line` citation below was verified directly against the frozen files.

### 9.1 Frozen Wave-D C++20 Mode 1 Contract (`include/cheetah_rateless/fountain.hpp`)

Additive API extensions with zero breaking changes on LP64 and `+0 B` default workspace growth (LP64 sizes unchanged: `FountainConfig == 48 B`, `FountainEncoder == 320 B`, `FountainDecoder == 128 B`, `FountainDecodeStats == 32 B`, `FountainRandomRepairIndex == 8 B`, `FountainDecodePlan == 8 B`; on 32-bit ILP32 targets `sizeof(FountainConfig)` grows from `32 B` to `36 B` per `fountain.hpp:215-217`, while the C99 `serval_fountain_config_t == 24 B` ABI struct is unchanged across all platforms):

| Wave-D Item | Math Link | Public Symbols (`include/cheetah_rateless/fountain.hpp`) |
| :--- | :--- | :--- |
| `F3-Alt` Incremental Tier-3 Epoch Rebase | [§4.9.1](math.md#491-piecewise-linear-incremental-tier-3-epoch-rebase) | `FountainConfig::incremental_epoch_rebase = false` (`:217`, packed in trailing LP64 padding; zero persistent workspace change when `false` or under `FountainCachePolicy::Minimal`) |
| `F2-A` Bivariate Rational Hermite Jet Index | [§4.9.2](math.md#492-sublinear-isolated-random-repair-evaluation-via-bivariate-rational-hermite-jets-theorem-48) | `enum class RandomRepairIndexMode : uint8_t { Balanced = 0u, Fast = 1u, Compact = 2u }` (`:159`); opaque move-only `class FountainRandomRepairIndex` (`:1532`) borrowing a finalized `FountainEncoder` and its persistent workspace |
| `7.4a` Exact `(K+1)` Barycentric Syndrome Check | [§4.9.4](math.md#494-exact-k1-packet-barycentric-syndrome-verification-theorem-49) | `FountainDecoder::required_verify_extra_scratch_bytes` (`:1759`) and `verify_extra_packet const` (`:1862`, `:1872`; canonical physical-`K` arrival-order invariance, quiescent concurrent `const` support, `*out_consistent` untouched on preflight error) |
| `7.5a` Separable Multi-Stripe Decode Plan | [§4.9.5](math.md#495-separable-multi-stripe-scalar-geometry-and-the-monotonic-threshold-admission-theorem-theorem-410) | Opaque move-only `class FountainDecodePlan` (`:1997`): `required_{workspace,init_scratch,stripe_scratch}_bytes`, plan-tight `stripe_scratch_bytes`, `init`, immutable read-only concurrent `decode_stripe` (explicit-`K` and inline overloads with nullable surviving outputs; per-call private `Workspace` and optional thread pool) |

### 9.2 Mode 1 Encoder: Incremental Epoch Rebase (`F3-Alt`) & Hermite Jet Index (`F2-A`)

All implementations reside in `src/internal/fountain/fountain_encoder.cpp` (with `6.1` SMT 192 B L2-slab halving recorded as an honest `#987` No-Go, keeping the dynamic `768 KiB` L2 target operating at `w_slab = 384 B` on `K = 1,024, S = 1,408 B` with zero dead code):

| Item | Math Link | Symbols & Verified Lines (`src/internal/fountain/fountain_encoder.cpp`) |
| :--- | :--- | :--- |
| `F3-Alt` double-buffered rebase state | [§4.9.1](math.md#491-piecewise-linear-incremental-tier-3-epoch-rebase) | `struct IncrementalRebaseState` (`:4349`, carved behind `EncoderAuxState` in caller `Workspace`, trivially destructible, zero heap); `reset_aux_runtime` (`:4522`); `inc_step_epoch_impl` (`:8449`, invoked across batch emission and both Step-1 and `NoDfs` Step-2 `cache_plane_` single-emit hits at `:9658, :9682`), with `0xFFFF` horizon guard |
| `F2-A` operating-point planner & strict persistent-RAM monotonicity | [§4.9.2](math.md#492-sublinear-isolated-random-repair-evaluation-via-bivariate-rational-hermite-jets-theorem-48) | `select_f2a_plan` (`:12257`, `out_overflow` ILP32 guard, direct fallback for `log_t <= 8 \|\| log_t >= 17`; `Balanced` `:12321`, `Fast` `:12333`, `Compact` `:12345-12361` guaranteeing `Compact < Balanced < Fast` persistent jet-table RAM across `log_t = 9..16` with `50.6%..100%` indexed coverage and `n <= ord_finite`, `1 <= r_max <= 5`) |
| `F2-A` Hasse DP, infinity pole chart & rational parametrization | [Theorem 4.8](math.md#492-sublinear-isolated-random-repair-evaluation-via-bivariate-rational-hermite-jets-theorem-48) | `f2a_compute_sigma_bits` (`:12491`, exact $`\mathbb{F}_2`$ `[Z^d] s_k(Z)`), `f2a_compute_inf_coeffs` (`:12510`, reciprocal infinity chart $`F_\infty`$), `f2a_hasse_dp_1d_rows` (`:12564`, zero-multiply XOR Hasse DP via `kt.xor_buf`), `f2a_rational_param` (`:12601`, coprime $`A, B_1 \in \mathbb{F}_{2^8}[X]`$), `f2a_check_range_disjoint_from_state` (`:12704`), `f2a_eval_indexed_to_planes` (`:12740`, SIMD `batch_inv_gf32` over 256 denominators + `P_b(u)` pole branch `:12879-12906` + hybrid residual `:12953` + contiguous `kt.matmul_gf32`) |
| `F2-A` public methods | [§4.9.2](math.md#492-sublinear-isolated-random-repair-evaluation-via-bivariate-rational-hermite-jets-theorem-48) | `FountainRandomRepairIndex::required_workspace_bytes` (`:13085`), `init` (`:13166`, full `&encoder` + prior-state aliasing guards and atomic rollback), `emit_repair_planes` (`:13636`), `emit_repair` (`:13741`) |

### 9.3 Mode 1 Decoder: `F1-A2`, `F1-A1`, `7.4a` Verification & `7.5a` Decode Plan

Implemented in `src/internal/poly/poly_trees.{hpp,cpp}` and `src/internal/fountain/fountain_decoder.cpp` (with `F1-C` exact-`K` reversible truncated LCH rejected on algebraic and workspace grounds with zero dead code):

| Item | Math Link | Symbols & Verified Lines |
| :--- | :--- | :--- |
| `F1-A2` Radix-4 spectral supernodes | [§4.9.3](math.md#493-radix-4-spectral-supernodes-and-ragged-dyadic-top-partition) | `is_r4_supernode_shape` (`poly_trees.cpp:3823`), `combine_r4_supernode_gf32` (`:4410`), `merge_sparse_rec_gf32` (`:7743`, relocating single `IFFT(Q)` to parent after quarter `q = 0` when `next_pow2(deg_c) == Q`) |
| `F1-A1` Ragged dyadic top partition (`K in (T/2, 7T/8]`) | [§4.9.3](math.md#493-radix-4-spectral-supernodes-and-ragged-dyadic-top-partition) | `eval_full_product_deriv_multi_tree_gf32_par` (`poly_trees.hpp:560`, `poly_trees.cpp:6345, :10822`), `merge_sparse_payload_slab_gf32` (`poly_trees.hpp:622`, `poly_trees.cpp:10969`), `merge_sparse_payload_slab_root_spectrum_gf32` (`poly_trees.cpp:11092`), `decode_regime_c_ragged_dyadic` (`fountain_decoder.cpp:6861`) |
| `7.4a` Exact `(K+1)` barycentric verification | [Theorem 4.9](math.md#494-exact-k1-packet-barycentric-syndrome-verification-theorem-49) | `verify_extra_packet_tier<Traits>` (`fountain_decoder.cpp:13817`, all 3 tiers + `O(K)` `e_0 == 0` collapse), `FountainDecoder::required_verify_extra_scratch_bytes` (`:13988`), `FountainDecoder::verify_extra_packet` (`:14031`, canonical physical-`K` duplicate filter at `:14077-14090`, accepting displaced surplus repairs with `rep_phys_slot == kNoPhysSlot`) |
| `7.5a` Immutable multi-stripe `FountainDecodePlan` & Monotonic-`M` scanner | [Theorem 4.10](math.md#495-separable-multi-stripe-scalar-geometry-and-the-monotonic-threshold-admission-theorem-theorem-410) | `enum class PlanScalarKind` (`fountain_decoder.cpp:109`, 8 paths: `ZeroLoss`, `DirectE1`, `DirectGeneral`, `Residual`, `CompleteBlock`, `RaggedDyadic`, `Midpoint2Way`, `SwapRatioBC`), `struct PlanScalars` (`:2831`), `plan_scan_packet_ids_noheap` (`:14961`, zero-heap `<= 15 KiB` stack exact left-to-right logical-pool scan via Monotonic-`M` + `<= 32`-step binary search for the `e_0`-th physical repair), `FountainDecodePlan::required_workspace_bytes` (`:16116`), `required_init_scratch_bytes` (`:16359`), `init` (`:16763`), `decode_stripe` (`:17101`) |

### 9.4 Mode 2 Decoder: `4B.2`, `4B.1` Three-Route Burst Solver & `4B.4` Global Rolling `Q_gamma`

Implemented in `src/internal/poly/locators.cpp` and `src/internal/stream/stream_decoder.cpp` (`+0 B` scratch HWM; `-75..-272 KiB` net workspace RAM on eligible moderate-stride `is_global_q_fold_config` configs with `W >= 1,024` and `plane_stride <= 8,192 B`):

| Item | Math Link | Symbols & Verified Lines |
| :--- | :--- | :--- |
| `4B.2` $`s_4`$-quotiented log-domain FWHT (`GF16`, `E > 1,024`) | [§5.5.1 (1)](math.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `g_ks4_hat_gf16` (`locators.cpp:179`), `LocTraits<uint16_t>::cached_ks4_hat` (`:342`), `compute_cauchy_burst_weights_t` (`:1682`; Fastpath A 4,096-pt $`s_4`$-FWHT gated on `rem_x <= 96 && rem_y <= 96 && (rem_x + rem_y) * E <= 262,144` and Fastpath B 2-pass 65,536-pt FWHT at `:1845-2025`) |
| `4B.1` Route 1: Adaptive $`V_b`$ ($`b \in [4, 14]`$ GF16, $`[4, 13]`$ GF32) + Pure-XOR $`F'_u(y)`$ | [§5.5.1 (2)](math.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `solve_dense_cauchy_block` (`stream_decoder.cpp:5780`; adaptive $`V_b`$ selection & $`b = 4`$ rewind guardrail `:5956-6084, :7187-7615`; Step 2b pure-XOR shared-coset derivative `:7616-7652`; hooks-ON diag counters `kDiagAdaptiveVbSolves` `:280`, `kDiagSharedCosetDeriv` `:281`) |
| `4B.1` Route 2: $`s_4`$-quotient `SparsePayloadTree<GF>` + $`s_4`$-factored GF32 weights | [§5.5.1 (2)](math.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `try_s4_factored_weights_gf32` (`stream_decoder.cpp:6131-6348`), Route 2 dispatch (`:6111-6126, :6689-7185`, requiring `num_shared4 == 0` and calling `merge_sparse_payload_slab_{root_spectrum_,}gf{16,32}` with root-spectrum elision; counter `kDiagS4TreeSolves` `:282`) |
| `4B.1` Route 3: GF16 factored $`V_{15} = V_8(\mathbb{F}_{2^{16}}) \times V_7(\mathbb{F}_{2^8})`$ | [§5.5.1 (2)](math.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `stream_decoder.cpp:6350-6687` (`disjoint_halves` upper-half repairs; `256`-pt `ifft_gf16` → `128`-pt in-place `ifft_gf8`/`fft_gf8` → `256`-pt `fft_gf16` for `E >= 6,144` or scattered `E >= 2,048, K_x4 > 320`; counter `kDiagV8V7FactoredSolves` `:283`) |
| `4B.4` Global rolling 16-row survivor polynomial $`Q_\gamma(X)`$ | [§5.5.1 (3)](math.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials) | `is_global_q_fold_config` (`stream_decoder.cpp:345`, `W >= 1,024` & `plane_stride <= 8192`, `chunk_cache_slots = 0`), `compute_s1_bank_count` (`:454`, target `{8, 16, 24}` halved under 1 MiB budget down to floor `4`, yielding $`M \in \{4, 6, 8, 12, 16, 24\}`$), `cancel_known_global_q_fold` (`:3483`, bitwise leaf reconciliation including damaged interior leaves with `>= 6` known rows, `s4_gamma0 ^ s4_u == 0` direct fallback, dead-lane `slot_q == 15` guard, `EvictionTx`-safe global-coord `IFFT4` leaf rollback/unpack/compare; counter `kDiagGlobalQFoldEvals` `:279`) |

### 9.5 Wave-D C99 ABI (`200/200` Exports) & `S7` ELF / CI Governance

- **Additive C99 ABI (`include/serval/serval_c.h`, `src/serval_c.cpp`, `cmake/c_api.cmake`):** Preserves all `168` baseline exports and `sizeof(serval_fountain_config_t) == 24 B` unchanged, appending `32` Wave-D exports (`200` total `SERVAL_C_API` functions, verified 1-to-1 across header, source, `cmake/c_api.cmake`, and `tests/audit_isa.py`):
  - *`F3-Alt` (`4` symbols):* `serval_fountain_encoder_{workspace_bytes_ex,create_ex,reset_ex,incremental_epoch_rebase}` (`serval_c.h:499, :565, :613, :852`; `serval_c.cpp:2802`).
  - *`F2-A` (`11` symbols + fixed-width 32-bit `serval_random_repair_index_mode_t` at `serval_c.h:221`, `-fshort-enums` immune):* `serval_random_repair_index_mode_name` and `serval_fountain_random_repair_index_{workspace_bytes,init_scratch_bytes,emit_scratch_bytes,create,destroy,emit_repair,source_count,domain_size,packet_bytes,mode}` (`serval_c.h:919`, `serval_c.cpp:4445`, enforcing full parent-encoder & parent-workspace overlap checks).
  - *`7.4a` (`2` symbols):* `serval_fountain_decoder_{verify_extra_scratch_bytes,verify_extra_packet}` (`serval_c.h:1052, :1098`, `serval_c.cpp:5014`, running zero-alloc `empty_ws` preflight before scratch sizing/allocation to preserve exact error precedence).
  - *`7.5a` (`15` symbols):* `serval_fountain_decode_plan_{workspace_bytes,init_scratch_bytes,stripe_scratch_bytes,plan_stripe_scratch_bytes,create,destroy,decode_stripe,decode_stripe_contiguous,source_count,domain_size,input_packet_count,lost_source_count,dense_block_count,sparse_repair_count,active_tier}` (`serval_c.h:1334`, `serval_c.cpp:6052`).
- **ELF Purity Auditor & Governance (`S7`):** `tests/audit_isa.py` parses `CMakeLists.txt` + `cmake/*.cmake` to audit all `13/13` baseline TUs (`0 tzcnt`, `0 f3 0f bc`, `0` VEX/EVEX/BMI/SSSE3/SSE4/AVX/`.init_array`, permitting baseline x86-64 SSE/SSE2), all `8/8` x86-64 SIMD leaves (`0` `.text` COMDAT, `0` weak `FUNC`), `0` Hooks-OFF symbol leaks across `.o`/`.a`/`.so`, and exact `200/200` `libserval.so` exports; `.github/workflows/ci.yml` runs the 7-job GCC/Clang/ARM64/relocated-pure-C/sanitizer/`libFuzzer`/Python/Rust/Go matrix alongside `CHANGELOG.md` and `SECURITY.md`.
- **Wave-D Test Coverage:** `tests/test_fountain.cpp` (Test 25: `F3-Alt` & `F2-A`), `tests/test_fountain_decoder_ram.cpp` (18/18: `F1-A1/A2`, `7.4a`, `7.5a`), `tests/test_stream.cpp` (16/16: `4B.1`, `4B.2`, `4B.4`), `tests/test_stream_algo_upgrades.cpp` (Test 13: Mode 2 polynomial-domain pacing, multi-leaf fusion, deferred front drain, terminal singleton & right-leaf deferral), and `tests/test_c_api.cpp` (Test 17: all 32 Wave-D C99 exports + whitebox zero-alloc checks).

### 9.6 Mode 2 Encoder: Polynomial-Domain Super-Block Pacing & Multi-Leaf Fusion (`src/internal/stream/stream_encoder.cpp`)

All upgrades below preserve `+0 B` workspace/scratch (`sizeof(CosetBank) == 176` at `:620-621`, `sizeof(Impl) == 768` at `:6813-6815`, with `bank_right_rows` + `kBankSlidBit` / `kBankRightRowsMask` packed into `Impl`'s existing 2 B padding at `:908-910` and partial-block state packed into `CosetBank`'s 4 B tail at `:573-576`) and `0` wire/ABI changes:

| Item | Math Link | Symbols & Verified Lines (`src/internal/stream/stream_encoder.cpp`) |
| :--- | :--- | :--- |
| Zero-extra-FFT $`V_4`$ polynomial-domain super-block accumulation (`PartialPolyAcc`) | [§5.3.1 (1)](math.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) | `CosetBank::{partial_dir, has_poly_partial, partial_lo, partial_hi}` (`:576, :582, :598, :603`, `partial_dir in {3, 4}` for poly-L / poly-R); `poly_acc_available` (`:2935`: 1T contiguous fastpath, `bank_m == 1`, `W > 128`, `evict_row_cap >= 32`); `can_poly_acc_range` (`:2945`); `accumulate_poly_range` (`:2981`, writing directly into `dst_bank.planes[0]` when `direct_into_bank` / `has_written == 0` for `0` `memcpy`/`xor_buf`, else into reserved tail `evict_planes[evict_row_cap - 16 ..]`); `flush_poly_partial_into_bank` (`:3143`, single `fft_gf{16,32}(4)` + optional `xor_buf`); `complete_poly_partial_into_bank` (`:3206`); strict `evict_stash` disjointness guards in `record_retired_chunk_for_banks` (`:1702, :1734-1743`), `record_retired_pending_front` (`:1778, :1811-1820`), `retire_chunks_before` (`:1880-1886`), `drain_evict_into_bank` (`:3388, :3397`), and `sync_banks_retired` (`:4000, :4016`) |
| Multi-leaf super-block fusion & 1-emit deferred straddling-front cancellation (`W <= 128`) | [§5.3.1 (1)–(2)](math.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) | `fold_block_size` (`:1140`: aligns 16-row leaves to `min(256, ring_cap)` when `W <= 128` and `eff_max_chunk == 16`, with `chunk_block_offset` `:1148` / `chunk_block_coord` `:1156`); `struct DeferredFrontEmit` (`:3832`); `materialize_pending_front` (`:3848`, reporting actual work via `out_pf_work_rows` `:3849, :4159, :4246, :4390, :4399`; gated at `:7278-7288` on `count == 1`, `!parallel_for`, contiguous fastpath, `W <= 128`, `slot < 15`, and at `:4103-4161` on `pf.size == 16`, `evict_count == 0`, moving `pf`'s $`\tilde{D}`$ into `evict_planes[0..15]` for next-slot drain while `emit_same_batch_repairs` `:6417-6472` cancels the `<= 15` expired prefix rows directly) |
| Terminal-slot direct singleton folding & lazy right-leaf deferral | [§5.3.1 (3)](math.md#531-polynomial-domain-super-block-pacing-deferred-straddling-front-cancellation-and-terminal-singleton-folding) | `ensure_active_bank_ready` (`:4407`): `is_terminal_singleton` (`:4409, :4481-4539`, set at `:6425-6427` on slot 15 / `m == 1` to apply `<= 32` raw right-delta rows via one `1 x delta` `matmul_gf{16,32}` directly into slot 15); `allow_defer_right_leaf` (`:4410, :4547-4554`, set at `:6428-6434` on `W in [513, 1024]` busy `pf` slots) propagating `active_right_deferred` (`:6411, :6473-6482`) into `step_next_bank_pacing` (`:4737, :4741, :4772, :5479`) and `emit_same_batch_repairs` (`:6392`, `tail_count <= 46 <= 48`, `mat[kStreamCosetSize * 30u]` at `:6568, :6600`); sliding tracker `current_bank_right_rows` / `add_bank_right_rows` (`:1121-1138`) |
