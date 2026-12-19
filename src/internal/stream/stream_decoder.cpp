// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 2: 3-Stage Zero-Delay Causal Sliding-Window StreamDecoder
//   - Stage 1: Intact aligned chunk cancellation via lazy in-place shifted
//              16-row GF(2^8) IFFT4 leaves (`leaf_ifft_bits`), reciprocal fold
//              weights, and 4-stage parity FFTs, accelerated by persistent
//              16-row multi-anchor coset accumulators (`S1Bank`, omitted when
//              `W <= 128 && L <= 64`).
//   - Stage 2: Damaged aligned chunk survivor cancellation via shifted IFFT4
//              leaves (zeroing erased slots in temporary 16-row leaf buffers
//              when `s > G / 3`, with LRU coset cache + delta direct Cauchy),
//              falling back to direct SIMD Cauchy matmul when `s <= G / 3`,
//              on cold singletons, or on tiny windows (`W <= 128 && L <= 64`).
//   - Stage 3: Incremental online causal staircase peeler:
//                3a. O(S) degree-1 peeling cascade (bounded ring queue)
//                3b. Closed dense unmasked Cauchy block solver:
//                    O(E^2) closed-form inverse for E <= 64,
//                    O(E log^2 E) poly_trees Cauchy weights for E > 64,
//                    64x64 tiled SIMD matmul_gf{16,32} (zero O(E^2) memory)
//                3c. General 0-masked pivoted Gauss-Jordan (RREF) staircase
//                    solver preserving exact structural zeros, supporting
//                    mid-burst early causal emission, interior Hall-closed
//                    sub-blocks, closed-form Schur complement Cauchy reduction
//                    for wide E > 1024 staircases, same-coord difference
//                    peeling, overdetermined consistency verification, and
//                    graceful holding on rank-deficient/singular staircases
//                    (Astra-6.2 #16).
//
// Compiled strictly at baseline ISA with -fno-exceptions -fno-rtti.
// Zero hot-path heap allocations: all state is carved from Workspace&.

#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__SSE4A__) || defined(__3dNOW__) || defined(__3dNOW_A__) || defined(__POPCNT__) || \
    defined(__ABM__) || defined(__CRC32__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || \
    defined(__AES__) || defined(__VAES__) || defined(__SHA__) || defined(__SHA512__) || \
    defined(__SM3__) || defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__) || defined(__TBM__) || defined(__LWP__) || defined(__MOVBE__) || \
    defined(__ADX__) || defined(__RDRND__) || defined(__RDSEED__) || defined(__RDPRU__) || \
    defined(__INVPCID__) || defined(__RTM__) || defined(__HLE__) || defined(__CLFLUSHOPT__) || \
    defined(__CLWB__) || defined(__CLZERO__) || defined(__CLDEMOTE__) || defined(__FSGSBASE__) || \
    defined(__XSAVE__) || defined(__XSAVEOPT__) || defined(__XSAVEC__) || defined(__XSAVES__) || \
    defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PCONFIG__) || defined(__SGX__) || \
    defined(__SHSTK__) || defined(__RDPID__) || defined(__WBNOINVD__) || defined(__WAITPKG__) || \
    defined(__SERIALIZE__) || defined(__TSXLDTRK__) || defined(__UINTR__) || \
    defined(__HRESET__) || defined(__CMPCCXADD__) || defined(__PREFETCHI__) || \
    defined(__PTWRITE__) || defined(__ENQCMD__) || defined(__USERMSR__) || defined(__MOVRS__) || \
    defined(__KL__) || defined(__WIDEKL__) || defined(__AMX_TILE__) || defined(__AMX_AVX512__) || \
    defined(__AMX_FP8__) || defined(__AMX_MOVRS__) || defined(__AMX_TF32__) || \
    defined(__AMX_TRANSPOSE__) || defined(__APX_F__) || defined(__EGPR__) || \
    defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) || \
    defined(__NF__) || defined(__ZU__) || defined(__CF__) || defined(__EVEX256__) || \
    defined(__EVEX512__) || defined(__FMA__) || defined(__FMA4__) || defined(__XOP__) || \
    defined(__F16C__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVXVNNI__) || \
    defined(__AVXIFMA__) || defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || \
    defined(__AVXNECONVERT__) || defined(__RAOINT__) || defined(__GFNI__) || \
    defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX512BW__) || \
    defined(__AVX512DQ__) || defined(__AVX512CD__) || defined(__AVX512ER__) || \
    defined(__AVX512PF__) || defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || \
    defined(__AVX512IFMA__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || \
    defined(__AVX512VNNI__) || defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || \
    defined(__AVX512BF16__) || defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) || \
    defined(__AVX10_1__) || defined(__AVX10_1_512__) || defined(__AVX10_2__) || \
    defined(__AVX10_2_512__) || defined(__AVX10_VER__) || \
    ((defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)) || \
    (!defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) && \
     defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16))
# error "stream_decoder.cpp must be compiled at baseline x86-64 (SSE2) ISA without extended ISA feature flags"
#endif
#endif

#include "cheetah_rateless/stream.hpp"

#include <algorithm>
#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
# include <atomic>
#endif
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/thresholds.hpp"
#include "kernels/kernels.hpp"
#include "poly/poly_trees.hpp"

namespace serval {

namespace {

constexpr uint32_t kInvalidCoord = 0xFFFFFFFFu;
constexpr uint32_t kCauchySmallMax = 64u;
constexpr uint32_t kCauchyTileSize = 64u;
constexpr uint32_t kMaxRrefUnknowns = 1024u;
constexpr uint32_t kPersistentRrefMaxCols = 512u;
constexpr uint32_t kTwoWindowHankelMinE = 16u;
constexpr uint32_t kRrefExtraRows = 64u;
constexpr uint32_t kBatchChunkSize = 64u;
constexpr uint64_t kParallelMinWorkBytes = 65536ull;
constexpr size_t kParallelMinSlabBytes = 128u;
constexpr size_t kChunkParallelMinPlaneBytes = 4096u;
constexpr uint32_t kMaxKnownWords = 1024u;  // 65536 / 64
constexpr uint32_t kMaxChunkS1Banks = 4u;
constexpr uint32_t kMaxS1Banks = 32u;
constexpr uint32_t kHotEqCap = 64u;
constexpr uint32_t kHotPrrefCap = 64u;

// Precomputed F_2-linear offset table s_4(omega(16*u)) for u in [0, 15] (`a63-4 Item 3`).
// Because 16*u < 256, omega(16*u) lies in embedded GF(2^8) and s_4 maps GF(2^8) -> GF(2^8),
// so s_4(h_B ^ omega(16*u)) = s_4(h_B) ^ kS4LeafOffsets.v[u] in BOTH GF(2^16) and GF(2^32)!
struct S4LeafOffsetTable {
    uint8_t v[kStreamCosetSize]{};
};

consteval S4LeafOffsetTable make_s4_leaf_offsets() noexcept {
    S4LeafOffsetTable t{};
    for (uint32_t u = 0u; u < kStreamCosetSize; ++u) {
        t.v[u] = static_cast<uint8_t>(eval_s_omega(kStreamCosetLogSize, u << kStreamCosetLogSize));
    }
    return t;
}

consteval bool verify_s4_leaf_offsets() noexcept {
    for (uint32_t u = 0u; u < kStreamCosetSize; ++u) {
        if (eval_s_omega(kStreamCosetLogSize, u << kStreamCosetLogSize) >= 256u) {
            return false;
        }
    }
    return true;
}

static_assert(verify_s4_leaf_offsets(),
              "s_4(omega(16*u)) must lie in embedded GF(2^8) for all u in [0, 15]");
constexpr S4LeafOffsetTable kS4LeafOffsets = make_s4_leaf_offsets();

// Compile-time 4 KiB `.rodata` table of exact 16x16 forward FFT_{V_4, omega_8(16*u)} matrices
// matching `scalar_fft_gf8_slab(..., log_n=4, shift=omega8(16*u))` (0 `.init_array`!).
// Enables O(1) const-safe row reconstruction (`copy_source_packet`, `matches_retained_source`)
// and zero-mutation direct Cauchy projection over in-place IFFT4 leaves (`a63-4 Item 3`).
struct LeafFftMatTable {
    uint8_t m[kStreamCosetSize][kStreamCosetSize][kStreamCosetSize]{};
};

consteval LeafFftMatTable make_leaf_fft_mat() noexcept {
    LeafFftMatTable tbl{};
    for (uint32_t u = 0u; u < kStreamCosetSize; ++u) {
        const uint8_t shift = omega8(static_cast<uint8_t>(u << kStreamCosetLogSize));
        for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
            uint8_t v[kStreamCosetSize]{};
            v[j] = 1u;
            for (int s = static_cast<int>(kStreamCosetLogSize) - 1; s >= 0; --s) {
                const uint32_t st = static_cast<uint32_t>(s);
                const uint32_t half = uint32_t{1u} << st;
                const uint32_t step = half << 1u;
                const uint32_t num_g = kStreamCosetSize >> (st + 1u);
                uint8_t tw = eval_s_gf8(st, shift);
                for (uint32_t g = 0u; g < num_g; ++g) {
                    if (g > 0u) {
                        uint32_t cg = 0u;
                        uint32_t tmp = g;
                        while ((tmp & 1u) == 0u) {
                            tmp >>= 1u;
                            ++cg;
                        }
                        tw = static_cast<uint8_t>(
                            tw ^ static_cast<uint8_t>(lch_twiddle_diff(st, cg)));
                    }
                    const uint32_t base = g * step;
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint8_t x = v[base + i];
                        const uint8_t y = v[base + i + half];
                        const uint8_t nx = static_cast<uint8_t>(x ^ gf8_mul(tw, y));
                        v[base + i] = nx;
                        v[base + i + half] = static_cast<uint8_t>(nx ^ y);
                    }
                }
            }
            for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                tbl.m[u][t][j] = v[t];
            }
        }
    }
    return tbl;
}

consteval bool verify_leaf_fft_mat(const LeafFftMatTable& tbl) noexcept {
    for (uint32_t u = 0u; u < kStreamCosetSize; ++u) {
        const uint8_t shift = omega8(static_cast<uint8_t>(u << kStreamCosetLogSize));
        for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
            uint8_t v[kStreamCosetSize]{};
            for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                v[t] = tbl.m[u][t][j];
            }
            for (uint32_t st = 0u; st < kStreamCosetLogSize; ++st) {
                const uint32_t half = uint32_t{1u} << st;
                const uint32_t step = half << 1u;
                const uint32_t num_g = kStreamCosetSize >> (st + 1u);
                uint8_t tw = eval_s_gf8(st, shift);
                for (uint32_t g = 0u; g < num_g; ++g) {
                    if (g > 0u) {
                        uint32_t cg = 0u;
                        uint32_t tmp = g;
                        while ((tmp & 1u) == 0u) {
                            tmp >>= 1u;
                            ++cg;
                        }
                        tw = static_cast<uint8_t>(
                            tw ^ static_cast<uint8_t>(lch_twiddle_diff(st, cg)));
                    }
                    const uint32_t base = g * step;
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint8_t x = v[base + i];
                        const uint8_t y = static_cast<uint8_t>(v[base + i + half] ^ x);
                        v[base + i] = static_cast<uint8_t>(x ^ gf8_mul(tw, y));
                        v[base + i + half] = y;
                    }
                }
            }
            for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                if (v[t] != ((t == j) ? 1u : 0u)) {
                    return false;
                }
            }
        }
    }
    return true;
}

constexpr LeafFftMatTable kLeafFftMat = make_leaf_fft_mat();
static_assert(verify_leaf_fft_mat(kLeafFftMat),
              "kLeafFftMat must invert 4-stage IFFT_{V_4, omega_8(16*u)} for all u in [0, 15]");

#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
// Test-only white-box `.bss` diagnostic counters (compiled ONLY into test targets, NEVER into
// production `cheetah_rateless` / `libserval` -> strictly 0 bytes / 0 instructions / 0 calls in
// both `-O3` Release and `-O0` Debug builds!).
constexpr uint32_t kDiagLeafIfftHits = 0u;
constexpr uint32_t kDiagLeafIfftTransforms = 1u;
constexpr uint32_t kDiagChunkCacheRefreshes = 2u;
constexpr uint32_t kDiagPureMdsBypasses = 3u;
constexpr uint32_t kDiagFastASolves = 4u;
constexpr uint32_t kDiagDirectDenseSolves = 5u;
constexpr uint32_t kDiagFastASingleXTile = 6u;
constexpr uint32_t kDiagFastAMultiXTile = 7u;
constexpr uint32_t kDiagFastACachedTiles = 8u;
constexpr uint32_t kDiagFastAUncachedTiles = 9u;
constexpr uint32_t kDiagFastAPartialBigWeights = 10u;
constexpr uint32_t kDiagLazyEvTxAlloc = 11u;
constexpr uint32_t kDiagRrefMultiTileRhs = 12u;
constexpr uint32_t kDiagRrefClampedLo = 13u;
constexpr uint32_t kDiagMultiBatchCancelFull = 14u;
constexpr uint32_t kDiagSuperRowFold = 15u;
constexpr uint32_t kDiagPerRowFold = 16u;
constexpr uint32_t kDiagChunkFoldParallel = 17u;
constexpr uint32_t kDiagTwoWindowHankelSolves = 18u;
constexpr uint32_t kDiagTwoWindowHankelSingular = 19u;
constexpr uint32_t kDiagTwoWindowHankelVerifyFail = 20u;
constexpr uint32_t kDiagPrrefHits = 21u;
constexpr uint32_t kDiagPrrefRebuilds = 22u;
constexpr uint32_t kDiagS1CacheHits = 23u;
constexpr uint32_t kDiagMultiAnchorFolds = 24u;
constexpr uint32_t kDiagS1ExpiredCacheHits = 25u;
constexpr uint32_t kDiagPrrefPostPreflightReject = 26u;
constexpr uint32_t kDiagVerifyOuterEqChecked = 27u;
constexpr uint32_t kDiagVerifyOuterEqReject = 28u;
constexpr uint32_t kDiagSuperRowTailChecked = 29u;
constexpr uint32_t kDiagSuperRowTailNonZero = 30u;
constexpr uint32_t kDiagCorePeels = 31u;
constexpr uint32_t kDiagCertifiedRetireSkip = 32u;
constexpr uint32_t kDiagDirectLeafProjections = 33u;
constexpr uint32_t kDiagNextS1Promoted = 34u;
constexpr uint32_t kDiagLeftComplementFold = 35u;
constexpr uint32_t kDiagLeafRawReversions = 36u;
constexpr uint32_t kDiagTinyDirectCauchy = 37u;
constexpr uint32_t kDiagColdSingletonDirect = 38u;
constexpr uint32_t kDiagGlobalQFoldEvals = 39u;
constexpr uint32_t kDiagAdaptiveVbSolves = 40u;
constexpr uint32_t kDiagSharedCosetDeriv = 41u;
constexpr uint32_t kDiagS4TreeSolves = 42u;
constexpr uint32_t kDiagV8V7FactoredSolves = 43u;
constexpr uint32_t kDecoderDiagCount = 44u;

static_assert(std::atomic<bool>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

std::atomic<bool> g_decoder_diag_enabled{false};
std::atomic<uint64_t> g_decoder_diag[kDecoderDiagCount]{};

inline void diag_inc_impl(uint32_t id) noexcept {
    if (g_decoder_diag_enabled.load(std::memory_order_relaxed)) [[unlikely]] {
        g_decoder_diag[id].fetch_add(1u, std::memory_order_relaxed);
    }
}
# define CHEETAH_STREAM_DECODER_DIAG_INC(id) diag_inc_impl(id)
#else
# define CHEETAH_STREAM_DECODER_DIAG_INC(id) ((void)0)
#endif

[[nodiscard]] constexpr uint32_t compute_ring_capacity(const StreamConfig& cfg) noexcept {
    const uint64_t desired =
        static_cast<uint64_t>(cfg.window_size) * static_cast<uint64_t>(cfg.decoder_history_windows);
    uint32_t clamped = (desired > 65536ull) ? 65536u : static_cast<uint32_t>(desired);
    if (clamped < kStreamMaxChunkSize) {
        clamped = kStreamMaxChunkSize;
    }
    return next_pow2(clamped);
}

[[nodiscard]] constexpr uint32_t compute_max_active_eqs(const StreamConfig& cfg) noexcept {
    if (cfg.decoder_max_active_repairs > 0u) {
        return (cfg.decoder_max_active_repairs < 16u) ? 16u : cfg.decoder_max_active_repairs;
    }
    const uint32_t auto_cap = cfg.window_size * 2u;
    return (auto_cap < 256u) ? 256u : auto_cap;
}

[[nodiscard]] constexpr uint32_t compute_decoder_max_chunk_size(const StreamConfig& cfg) noexcept {
    uint32_t g = stream_effective_max_chunk_size(cfg);
    // Wave B-2B `R2-U6(a)` (`#1111` 3-way `#987` A/B winner): When caller leaves `max_chunk_size`
    // at default (256) and `W >= 128`, cap the decoder's Stage 1/2 aligned chunk size to
    // `max(32, floor_pow2(W / 4))` (`W=64->64`, `W=128->32`, `W=256..384->64`, `W=512..768->128`,
    // `W>=1024->256`). Wins +3%..+18% at W=128 with zero regression at W=64 or W>=1024, while
    // preserving explicit caller overrides (`16, 32, 64, 128`) and zero API/ABI/wire changes.
    if (cfg.max_chunk_size == kStreamMaxChunkSize && cfg.window_size >= 128u) {
        const uint32_t q = cfg.window_size >> 2u;
        const uint32_t cap = (q >= 32u) ? (uint32_t{1u} << floor_log2(q)) : 32u;
        if (g > cap) {
            g = cap;
        }
    }
    return g;
}

// `#3.3`: Tiny-packet configs (`W <= 128 && L <= 64`) always route `cancel_known_into_planes`
// through the L1d-hot direct SIMD Cauchy stack fastpath (`[M2-PGO-4A]`), so S1 banks and
// `chunk_cache` are unreachable and omitted (`0` slots -> saves ~38 KiB GF16 / ~74 KiB GF32).
[[nodiscard]] constexpr bool is_tiny_direct_config(const StreamConfig& cfg) noexcept {
    return (cfg.window_size <= 128u) &&
           (stream_plane_bytes(cfg.packet_bytes, cfg.parity_field) <= 64u);
}

[[nodiscard]] constexpr bool is_global_q_fold_config(const StreamConfig& cfg) noexcept {
    return (cfg.window_size >= 1024u) &&
           (stream_plane_stride(cfg.packet_bytes, cfg.parity_field) <= 8192u) &&
           !is_tiny_direct_config(cfg);
}

[[nodiscard]] constexpr uint32_t compute_chunk_cache_slots(const StreamConfig& cfg) noexcept {
    if (is_tiny_direct_config(cfg) || is_global_q_fold_config(cfg)) {
        return 0u;
    }
    if (cfg.packet_bytes > 16384u) {
        return 8u;
    }
    if (cfg.packet_bytes > 4096u) {
        return 12u;
    }
    const uint32_t g_max = compute_decoder_max_chunk_size(cfg);
    uint32_t slots = (cfg.window_size / g_max) + 12u;
    if (slots < 16u) {
        slots = 16u;
    }
    if (slots > 80u) {
        slots = 80u;
    }
    return slots;
}

[[nodiscard]] constexpr size_t add_size(size_t a, size_t b) noexcept {
    if (a == std::numeric_limits<size_t>::max() ||
        b > std::numeric_limits<size_t>::max() - a) {
        return std::numeric_limits<size_t>::max();
    }
    return a + b;
}

[[nodiscard]] constexpr size_t mul_size(size_t a, size_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<size_t>::max() / b) {
        return std::numeric_limits<size_t>::max();
    }
    return a * b;
}

[[nodiscard]] constexpr size_t bump_size(size_t cur,
                                         size_t bytes,
                                         size_t align = kWorkspaceAlignment) noexcept {
    if (cur == std::numeric_limits<size_t>::max() ||
        bytes == std::numeric_limits<size_t>::max()) {
        return std::numeric_limits<size_t>::max();
    }
    if (bytes == 0u) {
        return cur;
    }
    const size_t aligned = align_up(cur, align);
    if (aligned < cur || bytes > std::numeric_limits<size_t>::max() - aligned) {
        return std::numeric_limits<size_t>::max();
    }
    return aligned + bytes;
}

template <typename T>
[[nodiscard]] constexpr size_t bump_array(size_t cur, size_t count) noexcept {
    if (count == 0u) {
        return cur;
    }
    const size_t bytes = mul_size(count, sizeof(T));
    const size_t align = (alignof(T) > kWorkspaceAlignment) ? alignof(T) : kWorkspaceAlignment;
    return bump_size(cur, bytes, align);
}

[[nodiscard]] constexpr uint64_t mul_sat_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

// Baseline x86-64 strict-0-TZCNT nonzero trailing-zero count (`a63-4` P2):
// Compilers lower `std::countr_zero` / `__builtin_ctz*` to `rep bsf` (`f3 0f bc`),
// which disassembles as `tzcnt` even under `-march=x86-64 -mno-bmi`. Emit an explicit
// baseline `bsfq`/`bsfl` on GNU/Clang x86 when `!defined(__BMI__)`, and use
// `std::countr_zero` everywhere else (ARM64, MSVC, BMI1+).
[[nodiscard]] inline uint32_t ctz_nonzero_u64(uint64_t x) noexcept {
    assert(x != 0u);
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(__BMI__)
    uint64_t idx = 0u;
    __asm__("{bsfq %1, %0|bsf %0, %1}" : "=r"(idx) : "rm"(x) : "cc");
    return static_cast<uint32_t>(idx);
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__i386__) && !defined(__BMI__)
    const uint32_t lo = static_cast<uint32_t>(x);
    if (lo != 0u) {
        uint32_t idx = 0u;
        __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(idx) : "rm"(lo) : "cc");
        return idx;
    }
    uint32_t idx = 0u;
    const uint32_t hi = static_cast<uint32_t>(x >> 32u);
    __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(idx) : "rm"(hi) : "cc");
    return 32u + idx;
#else
    return static_cast<uint32_t>(std::countr_zero(x));
#endif
}

[[nodiscard]] constexpr uint32_t compute_s1_bank_count(const StreamConfig& cfg,
                                                       uint32_t g_max,
                                                       size_t plane_stride) noexcept {
    if (is_tiny_direct_config(cfg)) {
        return 0u;
    }
    if (is_global_q_fold_config(cfg)) {
        // Wave D `4B.4`: Global rolling 16-row survivor polynomial Q_gamma(X) across
        // 8/16/24 predicted anchors (exact multiples of AVX-512 GF16 8-row & GF32 4-row tiles),
        // halving down to a 4-bank floor whenever `target * bank_bytes > 1 MiB` (<= 768 KiB
        // L2-resident at S = 1408 with strictly smaller net workspace RAM!).
        const uint32_t q_cnt = stream_plane_count(cfg.parity_field);
        const size_t bank_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride * q_cnt;
        uint32_t target = (cfg.window_size >= 8192u) ? 24u : ((cfg.window_size >= 2048u) ? 16u : 8u);
        while (target > 4u &&
               static_cast<size_t>(target) * bank_bytes > (size_t{1024u} << 10u)) {
            target = (target >= 8u) ? (target >> 1u) : 4u;
        }
        return target;
    }
    // Active coset bank + up to 3 future predicted coset banks for single-pass multi-anchor
    // fold fusion (`a63-4 Item 3`); requires W >= 256 (multiple cosets per chunk lifetime)
    // and payloads <= 8 KiB/plane so small-window / jumbo configs pay zero wasted folds or RAM.
    return (cfg.window_size >= 256u && cfg.window_size >= (g_max * 2u) && plane_stride <= 8192u)
               ? kMaxChunkS1Banks
               : 2u;
}

[[nodiscard]] constexpr uint32_t compute_leaf_words(uint32_t ring_cap) noexcept {
    const uint32_t num_leaves = ring_cap >> kStreamCosetLogSize;
    return (num_leaves + 63u) >> 6u;
}

// BUG-05 (`bug_hunt_B2` [B2-01]): Size general RREF limit against retained component
// capacity (capped at `kMaxRrefUnknowns`), NOT individual repair window width `W`, so
// full-rank multi-window staircases (`W < E <= min(ring_cap, 1024)`) always solve cleanly!
[[nodiscard]] constexpr uint32_t compute_rref_limit(const StreamConfig& cfg) noexcept {
    const uint32_t ring_cap = compute_ring_capacity(cfg);
    return (ring_cap > kMaxRrefUnknowns) ? kMaxRrefUnknowns : ring_cap;
}

[[nodiscard]] constexpr uint32_t compute_max_m_rref(const StreamConfig& cfg) noexcept {
    const uint32_t max_eqs = compute_max_active_eqs(cfg);
    const uint32_t rref_lim = compute_rref_limit(cfg);
    const uint32_t cap = rref_lim + kRrefExtraRows;
    return (max_eqs < cap) ? max_eqs : cap;
}

// Keep persistent RREF tableau sized to `min(W, rref_lim, kPersistentRrefMaxCols)` so
// small-`W` persistent workspaces pay zero RAM growth while wider components (`E > W`)
// solve cleanly via ephemeral RREF up to `rref_lim`!
[[nodiscard]] constexpr uint32_t compute_prref_col_cap(const StreamConfig& cfg) noexcept {
    const uint32_t w_cap =
        (cfg.window_size < kPersistentRrefMaxCols) ? cfg.window_size : kPersistentRrefMaxCols;
    const uint32_t rref_lim = compute_rref_limit(cfg);
    return (w_cap < rref_lim) ? w_cap : rref_lim;
}

[[nodiscard]] constexpr uint32_t compute_prref_row_cap(const StreamConfig& cfg) noexcept {
    const uint32_t col_cap = compute_prref_col_cap(cfg);
    const uint32_t max_eqs = compute_max_active_eqs(cfg);
    return (max_eqs < col_cap) ? max_eqs : col_cap;
}

inline void fill_canonical_chunk_mask(uint32_t g_size, uint64_t out_mask[4]) noexcept {
    out_mask[0] = (g_size >= 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << g_size) - 1u);
    out_mask[1] = (g_size >= 128u) ? ~uint64_t{0u} : 0u;
    out_mask[2] = (g_size >= 192u) ? ~uint64_t{0u} : 0u;
    out_mask[3] = (g_size >= 256u) ? ~uint64_t{0u} : 0u;
}

[[nodiscard]] inline bool is_exact_full_chunk_mask(const uint64_t mask[4],
                                                   uint32_t g_size) noexcept {
    uint64_t full[4]{};
    fill_canonical_chunk_mask(g_size, full);
    return mask[0] == full[0] && mask[1] == full[1] &&
           mask[2] == full[2] && mask[3] == full[3];
}

// Trivially default-constructible private scratch/pool records (`#280` D1):
// `Workspace::alloc<T>` performs C++20 default-initialization with ZERO bulk stores
// while starting proper array object lifetimes (`alloc_zeroed<T>` zeroes when needed).
struct Equation {
    uint64_t win_start;
    uint64_t win_end;
    uint64_t uid;
    uint32_t repair_coord;
    uint32_t x_elem;
    uint32_t deg;
    uint32_t active_pos;
    uint8_t active;
    uint8_t in_deg1;
    uint8_t tentative;
    uint8_t tmp_mark;
    uint8_t ev_clamped;
    uint8_t in_prref;
    uint8_t tx_locked;
};
static_assert(sizeof(Equation) == 48u, "Equation must remain 48 bytes with zero workspace growth");

struct ChunkCosetCacheSlot {
    uint64_t base = 0u;
    uint64_t mask[4]{};
    uint64_t lru_tick = 0u;
    uint32_t chunk_g = 0u;
    uint32_t gamma_coord = kInvalidCoord;
    uint8_t* planes[4]{};
};

struct S1Bank {
    uint32_t gamma_coord = kInvalidCoord;
    uint32_t chunk_count = 0u;
    uint32_t damaged_count = 0u;
    uint64_t min_leaf_seq = std::numeric_limits<uint64_t>::max();
    uint64_t max_leaf_seq = 0u;
    uint64_t* chunk_bases = nullptr;       // non-global mode only (max_s1_chunks)
    uint16_t* leaf_masks = nullptr;        // global Q-fold mode only (ring_cap >> 4)
    uint64_t* leaf_base_seqs = nullptr;    // global Q-fold mode only (ring_cap >> 4)
    uint64_t* leaf_active_bits = nullptr;  // global Q-fold mode only (leaf_words)
    uint64_t* leaf_damaged_bits = nullptr; // global Q-fold mode only (leaf_words, partial masks only)
    uint8_t* planes[4]{};
};

struct GlobalLeafOp {
    uint64_t base;
    uint32_t lf;
    uint16_t mask;
    uint16_t pad;
};

struct EqDesc {
    uint32_t eq_idx;
    uint32_t col_lo;
    uint32_t col_hi;
    uint32_t x_elem;
};

struct SupportGroup {
    uint32_t eq_begin;
    uint32_t eq_end;
    uint32_t col_lo_rel;
    uint32_t col_hi_rel;
    uint32_t distinct_cnt;
    uint32_t committed_cnt;
};

struct SchurBlock {
    uint32_t g_lo_rel;
    uint32_t g_hi_rel;
    uint32_t r1_off;
    uint32_t D;
    uint32_t touched_off;
    uint32_t num_touched;
};

struct CosetGroup {
    uint32_t base_coord;
    uint32_t start_off;
    uint32_t count;
    uint32_t shift_elem;
    uint32_t s4_key;
};

enum class TxOpKind : uint8_t {
    Retire = 0u,
    CancelWave = 1u,
    XorEq = 2u,
};

struct TxOp {
    TxOpKind kind;
    uint32_t a;
    uint32_t b;
    uint32_t old_deg;
    uint64_t old_ws;
    uint64_t old_we;
};

struct ComponentTx {
    TxOp* ops = nullptr;
    uint32_t len = 0u;
    uint32_t cap = 0u;
    uint32_t xor_ops = 0u;
    uint32_t max_xor_ops = 0u;
    bool mutated_committed_from_tentative = false;
    bool xor_capped = false;

    void push(const TxOp& op) noexcept {
        assert(len < cap);
        if (len < cap) {
            ops[len++] = op;
        }
    }
};

struct ClampedEq {
    uint32_t eq_idx;
    uint64_t old_win_start;
};

struct ReusedEqBackup {
    uint32_t eq_idx;
    Equation meta;
};

static_assert(std::is_trivially_default_constructible_v<Equation>);
static_assert(std::is_trivially_default_constructible_v<EqDesc>);
static_assert(std::is_trivially_default_constructible_v<SupportGroup>);
static_assert(std::is_trivially_default_constructible_v<SchurBlock>);
static_assert(std::is_trivially_default_constructible_v<CosetGroup>);
static_assert(std::is_trivially_default_constructible_v<TxOp>);
static_assert(std::is_trivially_default_constructible_v<ClampedEq>);
static_assert(std::is_trivially_default_constructible_v<ReusedEqBackup>);

struct EvictionTx {
    bool active = false;
    bool mutated_committed_eq = false;
    bool saved_has_horizon = false;
    uint64_t saved_highest_seq = 0u;
    uint64_t saved_min_retained = 0u;
    uint32_t saved_fifo_head = 0u;
    uint32_t saved_fifo_count = 0u;
    uint64_t* saved_known_bits = nullptr;
    uint32_t* evicted_eqs = nullptr;
    uint32_t num_evicted_eqs = 0u;
    ClampedEq* clamped_eqs = nullptr;
    uint32_t num_clamped_eqs = 0u;
    uint32_t max_backups = 0u;
    uint32_t max_reused_eqs = 0u;
    uint32_t* slot_backup_idx = nullptr;
    uint8_t* slot_backup_planes[4]{};
    uint32_t num_slot_backups = 0u;
    ReusedEqBackup* reused_eqs = nullptr;
    uint8_t* reused_eq_planes[4]{};
    uint32_t num_reused_eqs = 0u;

    [[nodiscard]] uint32_t avail_reusable_slots() const noexcept {
        if (!active || num_evicted_eqs == 0u || num_reused_eqs >= max_reused_eqs) {
            return 0u;
        }
        const uint32_t rem = max_reused_eqs - num_reused_eqs;
        return (num_evicted_eqs < rem) ? num_evicted_eqs : rem;
    }
};

[[nodiscard]] constexpr uint32_t compute_chk_batch(size_t plane_stride) noexcept {
    return (plane_stride > 4096u) ? 4u : ((plane_stride > 1024u) ? 16u : kCauchyTileSize);
}

struct Deg1Queue {
    uint32_t* buf = nullptr;
    uint32_t cap = 0u;
    uint32_t head = 0u;
    uint32_t count = 0u;

    void push(uint32_t eq_idx, Equation* eqs) noexcept {
        if (eqs[eq_idx].active == 0u || eqs[eq_idx].in_deg1 != 0u || count >= cap) {
            return;
        }
        uint32_t tail = head + count;
        if (tail >= cap) {
            tail -= cap;
        }
        buf[tail] = eq_idx;
        ++count;
        eqs[eq_idx].in_deg1 = 1u;
    }

    [[nodiscard]] bool pop(uint32_t& out_idx, Equation* eqs) noexcept {
        if (count == 0u) {
            return false;
        }
        out_idx = buf[head];
        ++head;
        if (head >= cap) {
            head = 0u;
        }
        --count;
        eqs[out_idx].in_deg1 = 0u;
        return true;
    }

    void clear(Equation* eqs) noexcept {
        uint32_t idx = 0u;
        while (pop(idx, eqs)) {
        }
        head = 0u;
        count = 0u;
    }
};

// Field arithmetic adapters for unified GF16 / GF32 templates.
template <typename GF>
struct FieldOps;

template <>
struct FieldOps<uint16_t> {
    static constexpr uint32_t kPlanes = 2u;

    [[nodiscard]] static uint16_t add(uint16_t a, uint16_t b) noexcept { return gf16_add(a, b); }
    [[nodiscard]] static uint16_t mul(uint16_t a, uint16_t b) noexcept { return gf16_mul_log(a, b); }
    [[nodiscard]] static uint16_t inv(uint16_t a) noexcept { return gf16_inv_log(a); }
    [[nodiscard]] static uint16_t source_elem(uint64_t seq) noexcept {
        return stream_source_elem_gf16(seq);
    }
    [[nodiscard]] static uint16_t coord_elem(uint32_t coord) noexcept {
        return omega16(static_cast<uint16_t>(coord));
    }
    [[nodiscard]] static uint16_t eval_s(uint32_t g, uint16_t x) noexcept {
        return eval_s_gf16(g, x);
    }
    static void batch_inv(const uint16_t* in, uint16_t* out, size_t n) noexcept {
        get_kernels().batch_inv_gf16(in, out, n);
    }
    static bool compute_cauchy_weights(const uint16_t* y_erased,
                                       const uint16_t* x_repairs,
                                       uint32_t E,
                                       poly::CauchyBurstWeights<uint16_t>& out,
                                       Workspace& ws) noexcept {
        return poly::compute_cauchy_burst_weights_gf16(y_erased, x_repairs, E, out, ws);
    }
    static bool build_subproduct_tree(const uint16_t* roots,
                                      uint32_t n,
                                      poly::SubproductTree<uint16_t>& out,
                                      Workspace& ws) noexcept {
        return poly::build_subproduct_tree_gf16(roots, n, out, ws);
    }
    static bool eval_multipoint_with_tree(const uint16_t* poly_c,
                                          size_t poly_len,
                                          const poly::SubproductTree<uint16_t>& tree,
                                          uint16_t* out_vals,
                                          Workspace& ws) noexcept {
        return poly::eval_multipoint_with_tree_gf16(poly_c, poly_len, tree, out_vals, ws);
    }
    static bool eval_derivative_at_roots(const poly::SubproductTree<uint16_t>& tree,
                                         uint16_t* out_deriv,
                                         Workspace& ws) noexcept {
        return poly::eval_derivative_at_roots_gf16(tree, out_deriv, ws);
    }
    static void scale_row(const KernelTable& kt,
                          uint8_t* const d[4],
                          const uint8_t* const s[4],
                          uint16_t c,
                          size_t nbytes) noexcept {
        kt.scale_gf16(d[0], d[1], s[0], s[1], c, nbytes);
    }
    static void mul_add_row(const KernelTable& kt,
                            uint8_t* const d[4],
                            const uint8_t* const s[4],
                            uint16_t c,
                            size_t nbytes) noexcept {
        kt.mul_add_gf16(d[0], d[1], s[0], s[1], c, nbytes);
    }
    static void matmul(const KernelTable& kt,
                       PlaneRows dsts,
                       uint32_t num_dst,
                       ConstPlaneRows srcs,
                       uint32_t num_src,
                       const uint16_t* mat,
                       size_t b0,
                       size_t b1,
                       bool accumulate) noexcept {
        kt.matmul_gf16(dsts, num_dst, srcs, num_src, mat, b0, b1, accumulate);
    }
    static void fft(const KernelTable& kt,
                    PlaneSlab slab,
                    uint32_t log_n,
                    uint16_t shift,
                    size_t b0,
                    size_t b1) noexcept {
        kt.fft_gf16(slab, log_n, shift, b0, b1);
    }
    static void ifft(const KernelTable& kt,
                     PlaneSlab slab,
                     uint32_t log_n,
                     uint16_t shift,
                     size_t b0,
                     size_t b1) noexcept {
        kt.ifft_gf16(slab, log_n, shift, b0, b1);
    }
};

template <>
struct FieldOps<uint32_t> {
    static constexpr uint32_t kPlanes = 4u;

    [[nodiscard]] static uint32_t add(uint32_t a, uint32_t b) noexcept { return gf32_add(a, b); }
    [[nodiscard]] static uint32_t mul(uint32_t a, uint32_t b) noexcept { return gf32_mul_log(a, b); }
    [[nodiscard]] static uint32_t inv(uint32_t a) noexcept { return gf32_inv_log(a); }
    [[nodiscard]] static uint32_t source_elem(uint64_t seq) noexcept {
        return stream_source_elem_gf32(seq);
    }
    [[nodiscard]] static uint32_t coord_elem(uint32_t coord) noexcept { return omega32(coord); }
    [[nodiscard]] static uint32_t eval_s(uint32_t g, uint32_t x) noexcept {
        return eval_s_gf32(g, x);
    }
    static void batch_inv(const uint32_t* in, uint32_t* out, size_t n) noexcept {
        get_kernels().batch_inv_gf32(in, out, n);
    }
    static bool compute_cauchy_weights(const uint32_t* y_erased,
                                       const uint32_t* x_repairs,
                                       uint32_t E,
                                       poly::CauchyBurstWeights<uint32_t>& out,
                                       Workspace& ws) noexcept {
        return poly::compute_cauchy_burst_weights_gf32(y_erased, x_repairs, E, out, ws);
    }
    static bool build_subproduct_tree(const uint32_t* roots,
                                      uint32_t n,
                                      poly::SubproductTree<uint32_t>& out,
                                      Workspace& ws) noexcept {
        return poly::build_subproduct_tree_gf32(roots, n, out, ws);
    }
    static bool eval_multipoint_with_tree(const uint32_t* poly_c,
                                          size_t poly_len,
                                          const poly::SubproductTree<uint32_t>& tree,
                                          uint32_t* out_vals,
                                          Workspace& ws) noexcept {
        return poly::eval_multipoint_with_tree_gf32(poly_c, poly_len, tree, out_vals, ws);
    }
    static bool eval_derivative_at_roots(const poly::SubproductTree<uint32_t>& tree,
                                         uint32_t* out_deriv,
                                         Workspace& ws) noexcept {
        return poly::eval_derivative_at_roots_gf32(tree, out_deriv, ws);
    }
    static void scale_row(const KernelTable& kt,
                          uint8_t* const d[4],
                          const uint8_t* const s[4],
                          uint32_t c,
                          size_t nbytes) noexcept {
        kt.scale_gf32(d, s, c, nbytes);
    }
    static void mul_add_row(const KernelTable& kt,
                            uint8_t* const d[4],
                            const uint8_t* const s[4],
                            uint32_t c,
                            size_t nbytes) noexcept {
        kt.mul_add_gf32(d, s, c, nbytes);
    }
    static void matmul(const KernelTable& kt,
                       PlaneRows dsts,
                       uint32_t num_dst,
                       ConstPlaneRows srcs,
                       uint32_t num_src,
                       const uint32_t* mat,
                       size_t b0,
                       size_t b1,
                       bool accumulate) noexcept {
        kt.matmul_gf32(dsts, num_dst, srcs, num_src, mat, b0, b1, accumulate);
    }
    static void fft(const KernelTable& kt,
                    PlaneSlab slab,
                    uint32_t log_n,
                    uint32_t shift,
                    size_t b0,
                    size_t b1) noexcept {
        kt.fft_gf32(slab, log_n, shift, b0, b1);
    }
    static void ifft(const KernelTable& kt,
                     PlaneSlab slab,
                     uint32_t log_n,
                     uint32_t shift,
                     size_t b0,
                     size_t b1) noexcept {
        kt.ifft_gf32(slab, log_n, shift, b0, b1);
    }
};

// 64B cache-line aligned parallel slab dispatch with Exp 6 CCD thread-cap
// (zero odd-row false sharing, 64-bit overflow-safe work calculation).
template <typename GF>
void run_matmul_slabs(const KernelTable& kt,
                      PlaneRows dsts,
                      uint32_t num_dst,
                      ConstPlaneRows srcs,
                      uint32_t num_src,
                      const GF* mat,
                      size_t l_bytes,
                      bool accumulate,
                      ParallelForFn parallel_for) noexcept {
    if (num_dst == 0u || num_src == 0u || l_bytes == 0u) {
        return;
    }
    const uint64_t l64 = static_cast<uint64_t>(l_bytes);
    const uint64_t work_factor =
        mul_sat_u64(mul_sat_u64(num_dst, num_src), FieldOps<GF>::kPlanes);
    const uint64_t work_bytes = mul_sat_u64(work_factor, l64);
    const uint64_t resident_rows =
        static_cast<uint64_t>(num_dst) + static_cast<uint64_t>(num_src);
    const uint64_t resident_bytes =
        mul_sat_u64(mul_sat_u64(resident_rows, FieldOps<GF>::kPlanes), l64);
    const uint32_t ccd_threads =
        parallel_for.enabled()
            ? thresholds::ccd_thread_cap(resident_bytes, parallel_for.num_threads, true)
            : 1u;
    if (ccd_threads <= 1u || work_bytes < kParallelMinWorkBytes ||
        l_bytes < (kParallelMinSlabBytes * 2u)) {
        FieldOps<GF>::matmul(kt, dsts, num_dst, srcs, num_src, mat, 0u, l_bytes, accumulate);
        return;
    }
    const size_t min_slab = thresholds::kCcdThresholds.preferred_slab_bytes;
    const size_t max_slabs = l_bytes / min_slab;
    if (max_slabs <= 1u) {
        FieldOps<GF>::matmul(kt, dsts, num_dst, srcs, num_src, mat, 0u, l_bytes, accumulate);
        return;
    }
    const size_t num_slabs =
        (static_cast<size_t>(ccd_threads) < max_slabs)
            ? static_cast<size_t>(ccd_threads)
            : max_slabs;
    const size_t raw_chunk = (l_bytes + num_slabs - 1u) / num_slabs;
    const size_t chunk = align_up(raw_chunk, kCacheLineBytes);
    if (chunk == 0u) {
        FieldOps<GF>::matmul(kt, dsts, num_dst, srcs, num_src, mat, 0u, l_bytes, accumulate);
        return;
    }
    const size_t actual_slabs = l_bytes / chunk + ((l_bytes % chunk) != 0u ? 1u : 0u);
    if (actual_slabs <= 1u) {
        FieldOps<GF>::matmul(kt, dsts, num_dst, srcs, num_src, mat, 0u, l_bytes, accumulate);
        return;
    }
    parallel_for.run(actual_slabs, [&](size_t s_begin, size_t s_end) noexcept {
        const size_t b0 = s_begin * chunk;
        size_t b1 = (s_end >= actual_slabs) ? l_bytes : (s_end * chunk);
        if (b1 > l_bytes) {
            b1 = l_bytes;
        }
        if (b0 < b1) {
            FieldOps<GF>::matmul(kt, dsts, num_dst, srcs, num_src, mat, b0, b1, accumulate);
        }
    });
}

// Precondition: caller passes a nonempty window `win_start < win_end`.
[[nodiscard]] bool coord_collides_with_window(uint32_t repair_coord,
                                              uint64_t win_start,
                                              uint64_t win_end) noexcept {
    assert(win_start < win_end);
    if (repair_coord >= kStreamSourceDomainSize) {
        return false;
    }
    const uint64_t len = win_end - win_start;
    if (len >= kStreamSourceDomainSize) {
        return true;
    }
    const uint32_t start_mod = static_cast<uint32_t>(win_start & kStreamSourceCoordMask);
    const uint32_t end_mod = static_cast<uint32_t>((win_end - 1u) & kStreamSourceCoordMask);
    if (start_mod <= end_mod) {
        return repair_coord >= start_mod && repair_coord <= end_mod;
    }
    return repair_coord >= start_mod || repair_coord <= end_mod;
}

[[nodiscard]] bool is_buffer_zero(const uint8_t* ptr, size_t nbytes) noexcept {
    size_t i = 0u;
    uint64_t acc = 0u;
    while (i + 8u <= nbytes) {
        uint64_t w = 0u;
        std::memcpy(&w, ptr + i, 8u);
        acc |= w;
        i += 8u;
    }
    uint8_t tail = 0u;
    while (i < nbytes) {
        tail |= ptr[i++];
    }
    return acc == 0u && tail == 0u;
}

// ----------------------------------------------------------------------------
// Portable Byte-Planar SIMD `[A | T]` Matrix Primitives (Wave B-2B `R2-U1`)
//   Zero inline SIMD intrinsics (100% baseline x86-64 ELF pure); all vector
//   arithmetic dispatches through `KernelTable` (`scale_gf*` / `mul_add_gf*`),
//   with endian-neutral 64-bit SWAR span tightening & overflow-safe 16-bit `nnz`.
// ----------------------------------------------------------------------------

[[nodiscard]] inline uint64_t load_u64_le(const uint8_t* ptr) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, ptr, 8u);
    if constexpr (std::endian::native == std::endian::big) {
        v = ((v & 0x00000000000000FFull) << 56u) | ((v & 0x000000000000FF00ull) << 40u) |
            ((v & 0x0000000000FF0000ull) << 24u) | ((v & 0x00000000FF000000ull) << 8u) |
            ((v & 0x000000FF00000000ull) >> 8u) | ((v & 0x0000FF0000000000ull) >> 24u) |
            ((v & 0x00FF000000000000ull) >> 40u) | ((v & 0xFF00000000000000ull) >> 56u);
    }
    return v;
}

[[nodiscard]] inline uint32_t planar_align_width(const KernelTable& kt) noexcept {
    if (kt.isa == IsaLevel::Avx512 || kt.isa == IsaLevel::Avx512Gfni) {
        return 64u;
    }
    if (kt.isa == IsaLevel::Avx2 || kt.isa == IsaLevel::Avx2Gfni) {
        return 32u;
    }
    if (kt.isa == IsaLevel::Scalar) {
        return 1u;
    }
    return 16u;
}

template <typename GF>
[[nodiscard]] inline GF planar_get_elem(const uint8_t* const p[4],
                                        size_t row_off,
                                        uint32_t col) noexcept {
    const size_t idx = row_off + static_cast<size_t>(col);
    if constexpr (sizeof(GF) == 2u) {
        return gf16_pack(p[0][idx], p[1][idx]);
    } else {
        return gf32_pack4(p[0][idx], p[1][idx], p[2][idx], p[3][idx]);
    }
}

template <typename GF>
inline void planar_set_elem(uint8_t* const p[4],
                            size_t row_off,
                            uint32_t col,
                            GF val) noexcept {
    const size_t idx = row_off + static_cast<size_t>(col);
    if constexpr (sizeof(GF) == 2u) {
        p[0][idx] = gf16_lo(val);
        p[1][idx] = gf16_hi(val);
    } else {
        p[0][idx] = static_cast<uint8_t>(val & 0xFFu);
        p[1][idx] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
        p[2][idx] = static_cast<uint8_t>((val >> 16u) & 0xFFu);
        p[3][idx] = static_cast<uint8_t>((val >> 24u) & 0xFFu);
    }
}

template <typename GF>
inline void planar_xor_elem(uint8_t* const p[4],
                            size_t row_off,
                            uint32_t col,
                            GF val) noexcept {
    const size_t idx = row_off + static_cast<size_t>(col);
    if constexpr (sizeof(GF) == 2u) {
        p[0][idx] ^= gf16_lo(val);
        p[1][idx] ^= gf16_hi(val);
    } else {
        p[0][idx] ^= static_cast<uint8_t>(val & 0xFFu);
        p[1][idx] ^= static_cast<uint8_t>((val >> 8u) & 0xFFu);
        p[2][idx] ^= static_cast<uint8_t>((val >> 16u) & 0xFFu);
        p[3][idx] ^= static_cast<uint8_t>((val >> 24u) & 0xFFu);
    }
}

template <typename GF>
inline void compute_novel_basis_eval_vec(GF x, GF out[kStreamCosetSize]) noexcept {
    const GF s0 = x;
    const GF s1 = FieldOps<GF>::add(FieldOps<GF>::mul(s0, s0), s0);
    const GF s2 = FieldOps<GF>::add(FieldOps<GF>::mul(s1, s1), s1);
    const GF s3 = FieldOps<GF>::add(FieldOps<GF>::mul(s2, s2), s2);
    out[0] = GF{1u};
    out[1] = s0;
    out[2] = s1;
    out[3] = FieldOps<GF>::mul(s1, s0);
    for (uint32_t i = 0u; i < 4u; ++i) {
        out[4u + i] = FieldOps<GF>::mul(s2, out[i]);
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[8u + i] = FieldOps<GF>::mul(s3, out[i]);
    }
}

template <typename GF>
inline void planar_zero_row(uint8_t* const p[4], size_t row_off, size_t stride) noexcept {
    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
        std::memset(p[q] + row_off, 0, stride);
    }
}

template <typename GF>
inline void planar_copy_row(uint8_t* const dst[4],
                            size_t dst_off,
                            const uint8_t* const src[4],
                            size_t src_off,
                            size_t stride) noexcept {
    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
        std::memcpy(dst[q] + dst_off, src[q] + src_off, stride);
    }
}

template <typename GF>
inline void planar_swap_span(uint8_t* const p[4],
                             size_t off_a,
                             size_t off_b,
                             uint32_t lo,
                             uint32_t hi) noexcept {
    if (lo >= hi) {
        return;
    }
    const size_t n = static_cast<size_t>(hi - lo);
    uint8_t tmp[64];
    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
        uint8_t* a = p[q] + off_a + lo;
        uint8_t* b = p[q] + off_b + lo;
        size_t pos = 0u;
        while (pos < n) {
            const size_t chunk = (n - pos < sizeof(tmp)) ? (n - pos) : sizeof(tmp);
            std::memcpy(tmp, a + pos, chunk);
            std::memcpy(a + pos, b + pos, chunk);
            std::memcpy(b + pos, tmp, chunk);
            pos += chunk;
        }
    }
}

// In-place SIMD row scale on `[lo, hi)` rounded to `align_w` (requires zero padding outside [lo, hi)).
template <typename GF>
inline void planar_scale_span(const KernelTable& kt,
                              uint32_t align_w,
                              uint8_t* const p[4],
                              size_t row_off,
                              uint32_t lo,
                              uint32_t hi,
                              GF factor) noexcept {
    if (lo >= hi || factor == GF{1u}) {
        return;
    }
    const uint32_t mask = align_w - 1u;
    const uint32_t s0 = lo & ~mask;
    const uint32_t s1 = (hi + mask) & ~mask;
    const size_t len = static_cast<size_t>(s1 - s0);
    uint8_t* d[4]{};
    const uint8_t* s[4]{};
    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
        d[q] = p[q] + row_off + s0;
        s[q] = d[q];
    }
    FieldOps<GF>::scale_row(kt, d, s, factor, len);
}

// Disjoint SIMD row mul-add: `dst[lo..hi) ^= factor * src[lo..hi)` rounded to `align_w`.
template <typename GF>
inline void planar_mul_add_span(const KernelTable& kt,
                                uint32_t align_w,
                                uint8_t* const dst_p[4],
                                size_t dst_off,
                                const uint8_t* const src_p[4],
                                size_t src_off,
                                uint32_t lo,
                                uint32_t hi,
                                GF factor) noexcept {
    if (lo >= hi || factor == GF{0u}) {
        return;
    }
    const uint32_t mask = align_w - 1u;
    const uint32_t s0 = lo & ~mask;
    const uint32_t s1 = (hi + mask) & ~mask;
    const size_t len = static_cast<size_t>(s1 - s0);
    uint8_t* d[4]{};
    const uint8_t* s[4]{};
    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
        d[q] = dst_p[q] + dst_off + s0;
        s[q] = src_p[q] + src_off + s0;
    }
    FieldOps<GF>::mul_add_row(kt, d, s, factor, len);
}

// Endian-neutral 64-bit SWAR span-tightening + overflow-safe exact `nnz` (`<= 2040` cols).
// Caller guarantees all bytes outside `[io_lo, io_hi)` within `[0, stride)` are strictly zero.
template <typename GF>
[[nodiscard]] inline uint32_t planar_tighten_and_count_nnz(const uint8_t* const p[4],
                                                           size_t row_off,
                                                           uint32_t& io_lo,
                                                           uint32_t& io_hi) noexcept {
    if (io_lo >= io_hi) {
        io_lo = 0u;
        io_hi = 0u;
        return 0u;
    }
    constexpr uint64_t kLo7 = 0x7F7F7F7F7F7F7F7Full;
    constexpr uint64_t kHi1 = 0x8080808080808080ull;
    const uint32_t w_lo = io_lo >> 3u;
    const uint32_t w_hi = (io_hi + 7u) >> 3u;
    assert(w_hi - w_lo <= 255u);

    uint32_t new_lo = 0u;
    uint32_t new_hi = 0u;
    bool found = false;
    uint64_t sum_bytes = 0u;

    for (uint32_t w = w_lo; w < w_hi; ++w) {
        const size_t off = row_off + (static_cast<size_t>(w) << 3u);
        uint64_t m = load_u64_le(p[0] + off) | load_u64_le(p[1] + off);
        if constexpr (sizeof(GF) == 4u) {
            m |= load_u64_le(p[2] + off) | load_u64_le(p[3] + off);
        }
        if (m != 0u) {
            const uint64_t nz = (((m & kLo7) + kLo7) | m) & kHi1;
            if (!found) {
                new_lo = (w << 3u) + (ctz_nonzero_u64(nz) >> 3u);
                found = true;
            }
            new_hi = (w << 3u) + ((63u - static_cast<uint32_t>(std::countl_zero(nz))) >> 3u) + 1u;
            sum_bytes += (nz >> 7u);
        }
    }
    if (!found) {
        io_lo = 0u;
        io_hi = 0u;
        return 0u;
    }
    io_lo = new_lo;
    io_hi = new_hi;
    // Widen byte lanes to 16-bit before horizontal sum so nnz in [0, 2040] NEVER overflows 8 bits!
    uint64_t s16 =
        (sum_bytes & 0x00FF00FF00FF00FFull) + ((sum_bytes >> 8u) & 0x00FF00FF00FF00FFull);
    return static_cast<uint32_t>(((s16 * 0x0001000100010001ull) >> 48u) & 0xFFFFu);
}

}  // namespace

// ============================================================================
// StreamDecoder::Impl
// ============================================================================

struct StreamDecoder::Impl {
    StreamConfig cfg{};
    StreamRecoverCallback on_recover{};
    StreamDecoderStats stats{};

    uint32_t q_count = 0u;
    size_t l_bytes = 0u;
    size_t plane_stride = 0u;
    size_t repair_wire = 0u;
    uint32_t g_max = 0u;
    uint32_t log_g_max = 0u;

    uint32_t ring_cap = 0u;
    uint32_t ring_mask = 0u;
    uint32_t known_words = 0u;
    uint32_t leaf_words = 0u;
    uint32_t num_leaves = 0u;
    bool use_global_q_fold = false;
    uint32_t max_eqs = 0u;
    uint32_t hot_eq_cap = 0u;
    uint32_t cold_eq_cap = 0u;
    uint32_t max_s1_chunks = 0u;
    uint32_t s1_bank_count = 0u;
    uint32_t chunk_cache_slots = 0u;
    uint32_t rref_limit = 0u;
    uint32_t max_m_rref = 0u;
    uint32_t prref_col_cap = 0u;
    uint32_t prref_row_cap = 0u;
    uint32_t hot_prref_col_cap = 0u;
    uint32_t hot_prref_row_cap = 0u;
    size_t hot_prref_a_stride = 0u;
    size_t hot_prref_t_stride = 0u;
    size_t cold_prref_a_stride = 0u;
    size_t cold_prref_t_stride = 0u;
    size_t prref_a_stride = 0u;
    size_t prref_t_stride = 0u;
    bool has_cold_prref = false;
    bool prref_is_hot = true;
    size_t stage3_scratch_bytes = 0u;
    size_t min_evict_inner_scratch_bytes = 0u;
    size_t hankel_scratch_budget = 0u;

    bool has_horizon = false;
    bool stage3_quiescent = true;
    bool stage3_retire_cert = true;
    bool pure_mds_valid = false;
    bool max_active_win_end_dirty = false;
    StreamDecoder** active_owner_slot = nullptr;
    uint64_t next_eq_uid = 1u;
    uint64_t highest_seq = 0u;
    uint64_t min_retained_seq = 0u;
    uint64_t max_active_win_end = 0u;
    uint64_t pure_mds_first_unk = 0u;
    uint64_t pure_mds_last_unk = 0u;
    uint32_t pure_mds_deg = 0u;

    // Active transactional rollback contexts (non-null only inside ingest_repair_batch_typed).
    ComponentTx* active_tx = nullptr;
    EvictionTx* active_ev_tx = nullptr;

    // Source ring buffer (plane-major: src_planes[q] + slot * plane_stride).
    // Intact 16-row ring leaves (`lf = slot >> 4`) may be stored in-place in shifted
    // `IFFT_{V_4, omega_8(16*(lf&15))}` domain (`leaf_ifft_bits` bit = 1) for zero-copy
    // Stage 1/2 folding without any separate `dtilde_cache` (`a63-4 Item 3`)!
    uint8_t* src_planes[4]{};
    uint64_t* slot_seq = nullptr;
    uint8_t* slot_state = nullptr;
    uint64_t* known_bits = nullptr;
    uint64_t* leaf_ifft_bits = nullptr;
    uint32_t leaf_ifft_count = 0u;

    // NW-1 Hot/Cold split active equation pool:
    //   [0 .. hot_eq_cap - 1]         -> hot_eq_planes[q] (L2/L3-hot contiguous prefix)
    //   [hot_eq_cap .. max_eqs - 1]   -> cold_eq_planes[q] (untouched cold tail unless peak > 64)
    Equation* eqs = nullptr;
    uint8_t* hot_eq_planes[4]{};
    uint8_t* cold_eq_planes[4]{};
    uint32_t* active_list = nullptr;
    uint32_t hot_free_stack[kHotEqCap]{};
    uint32_t hot_free_count = 0u;
    uint32_t* cold_free_stack = nullptr;
    uint32_t cold_free_count = 0u;
    uint32_t next_fresh_eq = 0u;
    uint32_t num_active = 0u;
    uint32_t num_free = 0u;

    // Stage 1 multi-anchor intact G_max coset banks (`s1_banks[0]` = active coset,
    // `s1_banks[1..s1_bank_count-1]` = future predicted cosets populated via single-pass
    // multi-anchor fold fusion, `a63-4 Item 3`).
    S1Bank s1_banks[kMaxS1Banks]{};
    uint32_t last_anchored_gamma = kInvalidCoord;
    uint32_t learned_coset_step = 0u;
    bool coset_step_confirmed = false;
    uint32_t cold_direct_gamma = kInvalidCoord;
    uint64_t last_gamma_win_end = 0u;
    uint32_t ema_step_per_gamma = 0u;

    // Stage 1/2 LRU coset cache for damaged and dyadic chunks.
    ChunkCosetCacheSlot* chunk_cache = nullptr;
    uint64_t cache_tick = 0u;

    // Pull-based recovered packet FIFO (circular buffer of seqs).
    uint64_t* fifo_seqs = nullptr;
    uint32_t fifo_head = 0u;
    uint32_t fifo_count = 0u;
    uint64_t min_fifo_seq = std::numeric_limits<uint64_t>::max();

    // Pre-allocated S-byte unpack buffer for StreamRecoverCallback.
    uint8_t* unpack_buf = nullptr;

    // Persistent Incremental Byte-Planar SIMD `[A | T]` RREF Cache (Wave B-2B `R2-U1` + NW-1 Hot/Cold):
    // Active `prref_*` pointers bind to `hot_prref_*` (`<= 64` cols/rows, 16 KiB GF16 / 32 KiB GF32
    // L1d-hot) by default and promote losslessly to `cold_prref_*` (`<= 512` cols/rows) whenever `E > 64`.
    bool prref_valid = false;
    uint32_t prref_num_cols = 0u;
    uint32_t prref_num_basis = 0u;
    uint32_t prref_rank = 0u;
    uint64_t prref_min_col_seq = 0u;
    uint64_t prref_max_col_seq = 0u;
    uint8_t* prref_A_p[4]{};
    uint8_t* prref_T_p[4]{};
    uint64_t* prref_col_seq = nullptr;
    uint32_t* prref_col_y = nullptr;
    uint32_t* prref_piv_row_for_col = nullptr;
    uint32_t* prref_piv_col = nullptr;
    uint32_t* prref_a_lo = nullptr;
    uint32_t* prref_a_hi = nullptr;
    uint32_t* prref_a_nnz = nullptr;
    uint32_t* prref_t_lo = nullptr;
    uint32_t* prref_t_hi = nullptr;
    uint32_t* prref_basis_eq_idx = nullptr;
    uint64_t* prref_basis_eq_uid = nullptr;

    uint8_t* hot_prref_A_p[4]{};
    uint8_t* hot_prref_T_p[4]{};
    uint64_t* hot_prref_col_seq = nullptr;
    uint32_t* hot_prref_col_y = nullptr;
    uint32_t* hot_prref_piv_row_for_col = nullptr;
    uint32_t* hot_prref_piv_col = nullptr;
    uint32_t* hot_prref_a_lo = nullptr;
    uint32_t* hot_prref_a_hi = nullptr;
    uint32_t* hot_prref_a_nnz = nullptr;
    uint32_t* hot_prref_t_lo = nullptr;
    uint32_t* hot_prref_t_hi = nullptr;
    uint32_t* hot_prref_basis_eq_idx = nullptr;
    uint64_t* hot_prref_basis_eq_uid = nullptr;

    uint8_t* cold_prref_A_p[4]{};
    uint8_t* cold_prref_T_p[4]{};
    uint64_t* cold_prref_col_seq = nullptr;
    uint32_t* cold_prref_col_y = nullptr;
    uint32_t* cold_prref_piv_row_for_col = nullptr;
    uint32_t* cold_prref_piv_col = nullptr;
    uint32_t* cold_prref_a_lo = nullptr;
    uint32_t* cold_prref_a_hi = nullptr;
    uint32_t* cold_prref_a_nnz = nullptr;
    uint32_t* cold_prref_t_lo = nullptr;
    uint32_t* cold_prref_t_hi = nullptr;
    uint32_t* cold_prref_basis_eq_idx = nullptr;
    uint64_t* cold_prref_basis_eq_uid = nullptr;

    [[nodiscard]] inline uint8_t* eq_plane_row(uint32_t eq_idx, uint32_t q) noexcept {
        assert(eq_idx < max_eqs && q < q_count);
        if (eq_idx < hot_eq_cap) [[likely]] {
            return hot_eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
        }
        return cold_eq_planes[q] + static_cast<size_t>(eq_idx - hot_eq_cap) * plane_stride;
    }

    [[nodiscard]] inline const uint8_t* eq_plane_row(uint32_t eq_idx, uint32_t q) const noexcept {
        assert(eq_idx < max_eqs && q < q_count);
        if (eq_idx < hot_eq_cap) [[likely]] {
            return hot_eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
        }
        return cold_eq_planes[q] + static_cast<size_t>(eq_idx - hot_eq_cap) * plane_stride;
    }

    [[nodiscard]] inline uint32_t pop_free_eq() noexcept {
        assert(num_free > 0u);
        --num_free;
        if (hot_free_count > 0u) {
            return hot_free_stack[--hot_free_count];
        }
        if (next_fresh_eq < hot_eq_cap) {
            return next_fresh_eq++;
        }
        if (cold_free_count > 0u) {
            return cold_free_stack[--cold_free_count];
        }
        assert(next_fresh_eq < max_eqs);
        return next_fresh_eq++;
    }

    inline void push_free_eq(uint32_t idx) noexcept {
        assert(idx < next_fresh_eq);
        if (idx < hot_eq_cap) {
            assert(hot_free_count < hot_eq_cap);
            hot_free_stack[hot_free_count++] = idx;
        } else {
            assert(cold_free_count < cold_eq_cap);
            cold_free_stack[cold_free_count++] = idx;
        }
        ++num_free;
    }

    inline void remove_free_eq_if_present(uint32_t idx) noexcept {
        if (idx < hot_eq_cap) {
            for (uint32_t f = 0u; f < hot_free_count; ++f) {
                if (hot_free_stack[f] == idx) {
                    hot_free_stack[f] = hot_free_stack[--hot_free_count];
                    --num_free;
                    return;
                }
            }
        } else {
            for (uint32_t f = 0u; f < cold_free_count; ++f) {
                if (cold_free_stack[f] == idx) {
                    cold_free_stack[f] = cold_free_stack[--cold_free_count];
                    --num_free;
                    return;
                }
            }
        }
    }

    void bind_prref_storage(bool use_hot) noexcept {
        const bool hot = use_hot || !has_cold_prref;
        prref_is_hot = hot;
        prref_a_stride = hot ? hot_prref_a_stride : cold_prref_a_stride;
        prref_t_stride = hot ? hot_prref_t_stride : cold_prref_t_stride;
        for (uint32_t q = 0u; q < 4u; ++q) {
            prref_A_p[q] = hot ? hot_prref_A_p[q] : cold_prref_A_p[q];
            prref_T_p[q] = hot ? hot_prref_T_p[q] : cold_prref_T_p[q];
        }
        prref_col_seq = hot ? hot_prref_col_seq : cold_prref_col_seq;
        prref_col_y = hot ? hot_prref_col_y : cold_prref_col_y;
        prref_piv_row_for_col = hot ? hot_prref_piv_row_for_col : cold_prref_piv_row_for_col;
        prref_piv_col = hot ? hot_prref_piv_col : cold_prref_piv_col;
        prref_a_lo = hot ? hot_prref_a_lo : cold_prref_a_lo;
        prref_a_hi = hot ? hot_prref_a_hi : cold_prref_a_hi;
        prref_a_nnz = hot ? hot_prref_a_nnz : cold_prref_a_nnz;
        prref_t_lo = hot ? hot_prref_t_lo : cold_prref_t_lo;
        prref_t_hi = hot ? hot_prref_t_hi : cold_prref_t_hi;
        prref_basis_eq_idx = hot ? hot_prref_basis_eq_idx : cold_prref_basis_eq_idx;
        prref_basis_eq_uid = hot ? hot_prref_basis_eq_uid : cold_prref_basis_eq_uid;
    }

    void promote_hot_prref_to_cold() noexcept {
        if (!prref_is_hot || !has_cold_prref) {
            return;
        }
        assert(prref_num_cols <= hot_prref_col_cap);
        assert(prref_rank <= hot_prref_row_cap);
        assert(prref_num_basis <= hot_prref_row_cap);
        for (uint32_t q = 0u; q < q_count; ++q) {
            for (uint32_t r = 0u; r < prref_rank; ++r) {
                uint8_t* dst_a = cold_prref_A_p[q] + static_cast<size_t>(r) * cold_prref_a_stride;
                const uint8_t* src_a =
                    hot_prref_A_p[q] + static_cast<size_t>(r) * hot_prref_a_stride;
                std::memcpy(dst_a, src_a, hot_prref_a_stride);
                if (cold_prref_a_stride > hot_prref_a_stride) {
                    std::memset(dst_a + hot_prref_a_stride,
                                0,
                                cold_prref_a_stride - hot_prref_a_stride);
                }
                uint8_t* dst_t = cold_prref_T_p[q] + static_cast<size_t>(r) * cold_prref_t_stride;
                const uint8_t* src_t =
                    hot_prref_T_p[q] + static_cast<size_t>(r) * hot_prref_t_stride;
                std::memcpy(dst_t, src_t, hot_prref_t_stride);
                if (cold_prref_t_stride > hot_prref_t_stride) {
                    std::memset(dst_t + hot_prref_t_stride,
                                0,
                                cold_prref_t_stride - hot_prref_t_stride);
                }
            }
        }
        if (prref_num_cols > 0u) {
            std::memcpy(cold_prref_col_seq, hot_prref_col_seq, prref_num_cols * sizeof(uint64_t));
            std::memcpy(cold_prref_col_y, hot_prref_col_y, prref_num_cols * sizeof(uint32_t));
            std::memcpy(cold_prref_piv_row_for_col,
                        hot_prref_piv_row_for_col,
                        prref_num_cols * sizeof(uint32_t));
        }
        if (prref_rank > 0u) {
            std::memcpy(cold_prref_piv_col, hot_prref_piv_col, prref_rank * sizeof(uint32_t));
            std::memcpy(cold_prref_a_lo, hot_prref_a_lo, prref_rank * sizeof(uint32_t));
            std::memcpy(cold_prref_a_hi, hot_prref_a_hi, prref_rank * sizeof(uint32_t));
            std::memcpy(cold_prref_a_nnz, hot_prref_a_nnz, prref_rank * sizeof(uint32_t));
            std::memcpy(cold_prref_t_lo, hot_prref_t_lo, prref_rank * sizeof(uint32_t));
            std::memcpy(cold_prref_t_hi, hot_prref_t_hi, prref_rank * sizeof(uint32_t));
        }
        if (prref_num_basis > 0u) {
            std::memcpy(cold_prref_basis_eq_idx,
                        hot_prref_basis_eq_idx,
                        prref_num_basis * sizeof(uint32_t));
            std::memcpy(cold_prref_basis_eq_uid,
                        hot_prref_basis_eq_uid,
                        prref_num_basis * sizeof(uint64_t));
        }
        bind_prref_storage(false);
    }

    // ------------------------------------------------------------------------
    // Ring-Buffer Bitset, Residual Consistency & Horizon Helpers
    // ------------------------------------------------------------------------

    [[nodiscard]] bool is_known(uint64_t seq) const noexcept {
        if (!has_horizon || seq < min_retained_seq) {
            return false;
        }
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        return slot_state[slot] != 0u && slot_seq[slot] == seq;
    }

    void set_known_bit(uint32_t slot) noexcept {
        known_bits[slot >> 6u] |= (uint64_t{1u} << (slot & 63u));
    }

    void clear_known_bit(uint32_t slot) noexcept {
        known_bits[slot >> 6u] &= ~(uint64_t{1u} << (slot & 63u));
    }

    [[nodiscard]] bool leaf_is_ifft(uint32_t lf) const noexcept {
        return leaf_ifft_count != 0u &&
               ((leaf_ifft_bits[lf >> 6u] >> (lf & 63u)) & 1u) != 0u;
    }

    void set_leaf_ifft(uint32_t lf) noexcept {
        const uint64_t bit = uint64_t{1u} << (lf & 63u);
        if ((leaf_ifft_bits[lf >> 6u] & bit) == 0u) {
            leaf_ifft_bits[lf >> 6u] |= bit;
            ++leaf_ifft_count;
        }
    }

    void clear_leaf_ifft(uint32_t lf) noexcept {
        const uint64_t bit = uint64_t{1u} << (lf & 63u);
        if ((leaf_ifft_bits[lf >> 6u] & bit) != 0u) {
            leaf_ifft_bits[lf >> 6u] &= ~bit;
            assert(leaf_ifft_count > 0u);
            --leaf_ifft_count;
        }
    }

    [[nodiscard]] bool is_leaf_known_intact(uint32_t lf) const noexcept {
        const uint32_t slot0 = lf << kStreamCosetLogSize;
        const uint32_t word_idx = slot0 >> 6u;
        const uint32_t bit_off = slot0 & 63u;
        return ((known_bits[word_idx] >> bit_off) & 0xFFFFull) == 0xFFFFull;
    }

    // Losslessly revert an in-place IFFT4 leaf `lf` back to RAW plane bytes.
    // Preserves `[l_bytes, plane_stride)` zero stride tails untouched.
    void ensure_leaf_raw(uint32_t lf) noexcept {
        if (!leaf_is_ifft(lf)) {
            return;
        }
        const KernelTable& kt = get_kernels();
        const size_t leaf_off = static_cast<size_t>(lf << kStreamCosetLogSize) * plane_stride;
        if (use_global_q_fold) {
            const uint64_t leaf_base = slot_seq[lf << kStreamCosetLogSize] & ~uint64_t{15u};
            const PlaneSlab slab{
                {src_planes[0] + leaf_off,
                 src_planes[1] + leaf_off,
                 (q_count == 4u) ? (src_planes[2] + leaf_off) : nullptr,
                 (q_count == 4u) ? (src_planes[3] + leaf_off) : nullptr},
                plane_stride};
            if (cfg.parity_field == StreamParityField::GF16) {
                FieldOps<uint16_t>::fft(kt,
                                        slab,
                                        kStreamCosetLogSize,
                                        FieldOps<uint16_t>::source_elem(leaf_base),
                                        0u,
                                        l_bytes);
            } else {
                FieldOps<uint32_t>::fft(kt,
                                        slab,
                                        kStreamCosetLogSize,
                                        FieldOps<uint32_t>::source_elem(leaf_base),
                                        0u,
                                        l_bytes);
            }
        } else {
            const uint32_t u = lf & (kStreamCosetSize - 1u);
            const uint8_t shift8 = omega8(static_cast<uint8_t>(u << kStreamCosetLogSize));
            for (uint32_t q = 0u; q < q_count; ++q) {
                kt.fft_gf8(
                    src_planes[q] + leaf_off, plane_stride, kStreamCosetLogSize, shift8, 0u, l_bytes);
            }
        }
        clear_leaf_ifft(lf);
        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLeafRawReversions);
    }

    // Const-safe zero-mutation source unpack supporting RAW and intact in-place IFFT4 leaves
    // (both local GF(2^8) and Wave D `4B.4` global!).
    void unpack_slot_to_bytes(uint32_t slot, uint8_t* out_data) const noexcept {
        const uint32_t lf = slot >> kStreamCosetLogSize;
        if (!leaf_is_ifft(lf)) {
            const uint8_t* ptrs[4]{};
            for (uint32_t q = 0u; q < q_count; ++q) {
                ptrs[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
            }
            stream_unpack_planes_to_source(ptrs, cfg.packet_bytes, cfg.parity_field, out_data);
            return;
        }
        const uint32_t leaf_slot0 = lf << kStreamCosetLogSize;
        const KernelTable& kt = get_kernels();
        if (use_global_q_fold) {
            alignas(64) uint8_t tmp[4][256]{};
            uint8_t* dst_ptrs[4][1]{};
            for (uint32_t q = 0u; q < q_count; ++q) {
                dst_ptrs[q][0] = tmp[q];
            }
            const PlaneRows dst_rows =
                (q_count == 2u)
                    ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                    : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);
            const uint8_t* src_ptrs[4][kStreamCosetSize]{};
            uint16_t xbar16[kStreamCosetSize]{};
            uint32_t xbar32[kStreamCosetSize]{};
            if (cfg.parity_field == StreamParityField::GF16) {
                compute_novel_basis_eval_vec<uint16_t>(
                    FieldOps<uint16_t>::source_elem(slot_seq[slot]), xbar16);
            } else {
                compute_novel_basis_eval_vec<uint32_t>(
                    FieldOps<uint32_t>::source_elem(slot_seq[slot]), xbar32);
            }
            for (size_t pos = 0u; pos < l_bytes; pos += 256u) {
                const size_t chunk = (l_bytes - pos < 256u) ? (l_bytes - pos) : 256u;
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t roff = static_cast<size_t>(leaf_slot0 + j) * plane_stride + pos;
                    for (uint32_t q = 0u; q < q_count; ++q) {
                        src_ptrs[q][j] = src_planes[q] + roff;
                    }
                }
                const ConstPlaneRows src_rows =
                    (q_count == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(
                              src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                if (cfg.parity_field == StreamParityField::GF16) {
                    FieldOps<uint16_t>::matmul(
                        kt, dst_rows, 1u, src_rows, kStreamCosetSize, xbar16, 0u, chunk, false);
                } else {
                    FieldOps<uint32_t>::matmul(
                        kt, dst_rows, 1u, src_rows, kStreamCosetSize, xbar32, 0u, chunk, false);
                }
                for (uint32_t q = 0u; q < q_count; ++q) {
                    const size_t base_off = static_cast<size_t>(q) * l_bytes + pos;
                    if (base_off >= cfg.packet_bytes) {
                        break;
                    }
                    const size_t rem = cfg.packet_bytes - base_off;
                    const size_t cpy = (rem < chunk) ? rem : chunk;
                    if (cpy > 0u) {
                        std::memcpy(out_data + base_off, tmp[q], cpy);
                    }
                }
            }
            return;
        }
        const uint32_t u = lf & (kStreamCosetSize - 1u);
        const uint32_t t = slot & (kStreamCosetSize - 1u);
        const uint8_t* w = kLeafFftMat.m[u][t];
        for (uint32_t q = 0u; q < q_count; ++q) {
            const size_t offset = static_cast<size_t>(q) * l_bytes;
            if (offset >= cfg.packet_bytes) {
                break;
            }
            const size_t rem = cfg.packet_bytes - offset;
            const size_t copy_len = (rem < l_bytes) ? rem : l_bytes;
            if (copy_len == 0u) {
                continue;
            }
            uint8_t* dst_ptr = out_data + offset;
            const uint8_t* rows16[kStreamCosetSize];
            for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                rows16[j] = src_planes[q] + static_cast<size_t>(leaf_slot0 + j) * plane_stride;
            }
            kt.matmul_gf8(&dst_ptr, 1u, rows16, kStreamCosetSize, w, 0u, copy_len, false);
        }
    }

    [[nodiscard]] bool is_eq_residual_zero(uint32_t eq_idx) const noexcept {
        for (uint32_t q = 0u; q < q_count; ++q) {
            if (!is_buffer_zero(eq_plane_row(eq_idx, q), l_bytes)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool are_eq_residuals_equal(uint32_t eq_a, uint32_t eq_b) const noexcept {
        for (uint32_t q = 0u; q < q_count; ++q) {
            if (std::memcmp(eq_plane_row(eq_a, q), eq_plane_row(eq_b, q), l_bytes) != 0) {
                return false;
            }
        }
        return true;
    }

    // Verify all logical source-padding bytes in [packet_bytes, Q * L) are strictly zero.
    [[nodiscard]] bool is_source_padding_zero(const uint8_t* const ptrs[4]) const noexcept {
        const size_t total_wire = static_cast<size_t>(q_count) * l_bytes;
        if (total_wire == cfg.packet_bytes) {
            return true;
        }
        for (uint32_t q = 0u; q < q_count; ++q) {
            const size_t offset = static_cast<size_t>(q) * l_bytes;
            const size_t copy_len =
                (offset < cfg.packet_bytes)
                    ? ((cfg.packet_bytes - offset < l_bytes) ? (cfg.packet_bytes - offset) : l_bytes)
                    : 0u;
            if (copy_len < l_bytes && !is_buffer_zero(ptrs[q] + copy_len, l_bytes - copy_len)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] uint32_t count_known_in_range(uint64_t begin, uint64_t end) const noexcept {
        if (begin >= end || !has_horizon) {
            return 0u;
        }
        if (begin < min_retained_seq) {
            begin = min_retained_seq;
        }
        if (begin >= end) {
            return 0u;
        }
        const uint64_t total = end - begin;
        if (total > ring_cap) {
            return 0u;
        }
        uint32_t known = 0u;
        uint64_t cur = begin;
        while (cur < end) {
            const uint32_t slot = static_cast<uint32_t>(cur & ring_mask);
            const uint32_t word_idx = slot >> 6u;
            const uint32_t bit_off = slot & 63u;
            const uint32_t avail_in_word = 64u - bit_off;
            const uint64_t rem = end - cur;
            const uint32_t take =
                (rem < static_cast<uint64_t>(avail_in_word)) ? static_cast<uint32_t>(rem) : avail_in_word;
            const uint64_t mask = (take == 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << take) - 1u);
            const uint64_t bits = (known_bits[word_idx] >> bit_off) & mask;
            known += static_cast<uint32_t>(std::popcount(bits));
            cur += take;
        }
        return known;
    }

    [[nodiscard]] uint32_t count_unknown_in_range(uint64_t begin, uint64_t end) const noexcept {
        if (begin >= end) {
            return 0u;
        }
        const uint32_t len = static_cast<uint32_t>(end - begin);
        return len - count_known_in_range(begin, end);
    }

    [[nodiscard]] uint32_t extract_chunk_known_mask(uint64_t base,
                                                    uint32_t g_size,
                                                    uint64_t out_mask[4]) const noexcept {
        out_mask[0] = 0u;
        out_mask[1] = 0u;
        out_mask[2] = 0u;
        out_mask[3] = 0u;
        if (!has_horizon || base < min_retained_seq) {
            return 0u;
        }
        const uint32_t slot0 = static_cast<uint32_t>(base & ring_mask);
        if (g_size >= 64u) {
            const uint32_t w0 = slot0 >> 6u;
            const uint32_t nw = g_size >> 6u;
            uint32_t pop = 0u;
            for (uint32_t i = 0u; i < nw; ++i) {
                const uint64_t w = known_bits[w0 + i];
                out_mask[i] = w;
                pop += static_cast<uint32_t>(std::popcount(w));
            }
            return pop;
        }
        const uint32_t word_idx = slot0 >> 6u;
        const uint32_t bit_off = slot0 & 63u;
        const uint64_t mask = (uint64_t{1u} << g_size) - 1u;
        const uint64_t bits = (known_bits[word_idx] >> bit_off) & mask;
        out_mask[0] = bits;
        return static_cast<uint32_t>(std::popcount(bits));
    }

    [[nodiscard]] bool is_chunk_intact(uint64_t base, uint32_t g_size) const noexcept {
        if (!has_horizon || base < min_retained_seq) {
            return false;
        }
        const uint32_t slot0 = static_cast<uint32_t>(base & ring_mask);
        if (g_size == 256u) {
            const uint32_t w0 = slot0 >> 6u;
            return (known_bits[w0] & known_bits[w0 + 1u] &
                    known_bits[w0 + 2u] & known_bits[w0 + 3u]) == ~uint64_t{0u};
        }
        if (g_size == 128u) {
            const uint32_t w0 = slot0 >> 6u;
            return (known_bits[w0] & known_bits[w0 + 1u]) == ~uint64_t{0u};
        }
        if (g_size == 64u) {
            return known_bits[slot0 >> 6u] == ~uint64_t{0u};
        }
        const uint32_t word_idx = slot0 >> 6u;
        const uint32_t bit_off = slot0 & 63u;
        const uint64_t mask = (uint64_t{1u} << g_size) - 1u;
        return ((known_bits[word_idx] >> bit_off) & mask) == mask;
    }

    [[nodiscard]] uint64_t find_first_unknown(uint64_t begin, uint64_t end) const noexcept {
        uint64_t cur = begin;
        while (cur < end) {
            const uint32_t slot = static_cast<uint32_t>(cur & ring_mask);
            const uint32_t word_idx = slot >> 6u;
            const uint32_t bit_off = slot & 63u;
            const uint32_t avail_in_word = 64u - bit_off;
            const uint64_t rem = end - cur;
            const uint32_t take =
                (rem < static_cast<uint64_t>(avail_in_word)) ? static_cast<uint32_t>(rem) : avail_in_word;
            const uint64_t mask = (take == 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << take) - 1u);
            const uint64_t missing = (~(known_bits[word_idx] >> bit_off)) & mask;
            if (missing != 0u) {
                return cur + static_cast<uint64_t>(ctz_nonzero_u64(missing));
            }
            cur += take;
        }
        return end;
    }

    [[nodiscard]] uint64_t find_last_unknown(uint64_t begin, uint64_t end) const noexcept {
        uint64_t cur = end;
        while (cur > begin) {
            const uint64_t last_seq = cur - 1u;
            const uint32_t slot = static_cast<uint32_t>(last_seq & ring_mask);
            const uint32_t word_idx = slot >> 6u;
            const uint32_t bit_hi = slot & 63u;
            const uint32_t avail_in_word = bit_hi + 1u;
            const uint64_t rem = cur - begin;
            const uint32_t take =
                (rem < static_cast<uint64_t>(avail_in_word)) ? static_cast<uint32_t>(rem) : avail_in_word;
            const uint32_t bit_lo = avail_in_word - take;
            const uint64_t mask = (take == 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << take) - 1u);
            const uint64_t missing = (~(known_bits[word_idx] >> bit_lo)) & mask;
            if (missing != 0u) {
                const uint32_t top_bit = 63u - static_cast<uint32_t>(std::countl_zero(missing));
                return (cur - take) + static_cast<uint64_t>(top_bit);
            }
            cur -= take;
        }
        return end;
    }

    uint32_t collect_unknowns_in_range(uint64_t begin,
                                       uint64_t end,
                                       uint64_t* out,
                                       uint32_t max_out) const noexcept {
        uint32_t n = 0u;
        uint64_t cur = begin;
        while (cur < end && n < max_out) {
            const uint32_t slot = static_cast<uint32_t>(cur & ring_mask);
            const uint32_t word_idx = slot >> 6u;
            const uint32_t bit_off = slot & 63u;
            const uint32_t avail_in_word = 64u - bit_off;
            const uint64_t rem = end - cur;
            const uint32_t take =
                (rem < static_cast<uint64_t>(avail_in_word)) ? static_cast<uint32_t>(rem) : avail_in_word;
            const uint64_t mask = (take == 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << take) - 1u);
            uint64_t missing = (~(known_bits[word_idx] >> bit_off)) & mask;
            while (missing != 0u && n < max_out) {
                const uint32_t tz = ctz_nonzero_u64(missing);
                out[n++] = cur + static_cast<uint64_t>(tz);
                missing &= missing - 1u;
            }
            cur += take;
        }
        return n;
    }

    uint32_t collect_known_in_range(uint64_t begin,
                                    uint64_t end,
                                    uint64_t* out,
                                    uint32_t max_out) const noexcept {
        uint32_t n = 0u;
        uint64_t cur = begin;
        while (cur < end && n < max_out) {
            const uint32_t slot = static_cast<uint32_t>(cur & ring_mask);
            const uint32_t word_idx = slot >> 6u;
            const uint32_t bit_off = slot & 63u;
            const uint32_t avail_in_word = 64u - bit_off;
            const uint64_t rem = end - cur;
            const uint32_t take =
                (rem < static_cast<uint64_t>(avail_in_word)) ? static_cast<uint32_t>(rem) : avail_in_word;
            const uint64_t mask = (take == 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << take) - 1u);
            uint64_t present = (known_bits[word_idx] >> bit_off) & mask;
            while (present != 0u && n < max_out) {
                const uint32_t tz = ctz_nonzero_u64(present);
                out[n++] = cur + static_cast<uint64_t>(tz);
                present &= present - 1u;
            }
            cur += take;
        }
        return n;
    }

    // ------------------------------------------------------------------------
    // Equation Pool Allocation & Retirement
    // ------------------------------------------------------------------------

    void invalidate_prref() noexcept {
        for (uint32_t b = 0u; b < prref_num_basis; ++b) {
            const uint32_t idx = prref_basis_eq_idx[b];
            if (idx < max_eqs) {
                eqs[idx].in_prref = 0u;
            }
        }
        prref_valid = false;
        prref_num_cols = 0u;
        prref_num_basis = 0u;
        prref_rank = 0u;
        prref_min_col_seq = 0u;
        prref_max_col_seq = 0u;
        bind_prref_storage(true);
    }

    void assign_fresh_eq_uid(Equation& e) noexcept {
        uint64_t u = next_eq_uid++;
        if (u == 0u) {
            invalidate_prref();
            u = next_eq_uid++;
        }
        e.uid = u;
        e.in_prref = 0u;
    }

    [[nodiscard]] uint32_t alloc_equation() noexcept {
        if (num_free == 0u) {
            return kInvalidCoord;
        }
        const uint32_t idx = pop_free_eq();
        Equation& e = eqs[idx];
        e.active = 1u;
        e.in_deg1 = 0u;
        e.tentative = 0u;
        e.tmp_mark = 0u;
        e.ev_clamped = 0u;
        e.tx_locked = 0u;
        assign_fresh_eq_uid(e);
        e.active_pos = num_active;
        active_list[num_active++] = idx;
        return idx;
    }

    void invalidate_stage3_fast_state() noexcept {
        stage3_quiescent = false;
        stage3_retire_cert = false;
        pure_mds_valid = false;
    }

    void refresh_max_active_win_end() noexcept {
        uint64_t mx = 0u;
        for (uint32_t i = 0u; i < num_active; ++i) {
            const uint64_t we = eqs[active_list[i]].win_end;
            if (we > mx) {
                mx = we;
            }
        }
        max_active_win_end = mx;
        max_active_win_end_dirty = false;
    }

    // Re-establish `pure_mds_valid` right after a full whole-active-set Stage 3 pass succeeded:
    // because full Stage 3 deduplicated identical `(x_elem, col_lo, col_hi)` rows across ALL
    // active equations, identical `(deg, first_unk, last_unk)` with `num_active < deg` proves
    // a single homogeneous underdetermined Cauchy block with pairwise distinct `x_elem`s!
    void try_reestablish_pure_mds_after_full_stage3() noexcept {
        if (!stage3_quiescent || num_active == 0u) {
            pure_mds_valid = false;
            return;
        }
        const Equation& e0 = eqs[active_list[0]];
        const uint32_t d0 = e0.deg;
        if (d0 < 2u || num_active >= d0) {
            pure_mds_valid = false;
            return;
        }
        const uint64_t f0 = find_first_unknown(e0.win_start, e0.win_end);
        const uint64_t l0 = find_last_unknown(e0.win_start, e0.win_end);
        if (f0 >= e0.win_end || l0 >= e0.win_end) {
            pure_mds_valid = false;
            return;
        }
        for (uint32_t i = 1u; i < num_active; ++i) {
            const Equation& ei = eqs[active_list[i]];
            if (ei.deg != d0 || ei.win_start > f0 || ei.win_end <= l0) {
                pure_mds_valid = false;
                return;
            }
        }
        pure_mds_valid = true;
        pure_mds_first_unk = f0;
        pure_mds_last_unk = l0;
        pure_mds_deg = d0;
    }

    void invalidate_chunk_caches() noexcept {
        for (uint32_t b = 0u; b < s1_bank_count; ++b) {
            s1_banks[b].gamma_coord = kInvalidCoord;
            s1_banks[b].chunk_count = 0u;
            s1_banks[b].damaged_count = 0u;
            s1_banks[b].min_leaf_seq = std::numeric_limits<uint64_t>::max();
            s1_banks[b].max_leaf_seq = 0u;
            if (s1_banks[b].leaf_active_bits != nullptr) {
                std::memset(s1_banks[b].leaf_active_bits, 0, leaf_words * sizeof(uint64_t));
            }
            if (s1_banks[b].leaf_damaged_bits != nullptr) {
                std::memset(s1_banks[b].leaf_damaged_bits, 0, leaf_words * sizeof(uint64_t));
            }
        }
        cold_direct_gamma = kInvalidCoord;
        for (uint32_t c = 0u; c < chunk_cache_slots; ++c) {
            chunk_cache[c].gamma_coord = kInvalidCoord;
        }
    }

    // Back up a previously-known evicted ring slot BEFORE overwriting src_planes[slot]
    // with a speculative candidate inside an active eviction transaction.
    [[nodiscard]] bool backup_evicted_slot_if_needed(uint32_t slot) noexcept {
        EvictionTx* ev = active_ev_tx;
        if (ev == nullptr || !ev->active) {
            assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
            return true;
        }
        if (((ev->saved_known_bits[slot >> 6u] >> (slot & 63u)) & 1u) == 0u) {
            assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
            return true;
        }
        for (uint32_t k = 0u; k < ev->num_slot_backups; ++k) {
            if (ev->slot_backup_idx[k] == slot) {
                assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
                return true;
            }
        }
        if (ev->num_slot_backups >= ev->max_backups) {
            return false;
        }
        // Revert an evicted intact IFFT4 leaf to RAW BEFORE backing up or mutating any slot
        // inside it so rollback restores exact RAW rows with `leaf_ifft_bits[lf] == 0`!
        const uint32_t lf = slot >> kStreamCosetLogSize;
        if (leaf_is_ifft(lf)) {
            ensure_leaf_raw(lf);
        }
        const uint32_t b_idx = ev->num_slot_backups++;
        ev->slot_backup_idx[b_idx] = slot;
        const size_t src_off = static_cast<size_t>(slot) * plane_stride;
        const size_t dst_off = static_cast<size_t>(b_idx) * plane_stride;
        for (uint32_t q = 0u; q < q_count; ++q) {
            std::memcpy(ev->slot_backup_planes[q] + dst_off, src_planes[q] + src_off, l_bytes);
        }
        return true;
    }

    [[nodiscard]] uint32_t alloc_equation_tx(EvictionTx& ev) noexcept {
        if (num_free > 0u) {
            return alloc_equation();
        }
        if (ev.avail_reusable_slots() == 0u) {
            return kInvalidCoord;
        }
        const uint32_t idx = ev.evicted_eqs[--ev.num_evicted_eqs];
        if (eqs[idx].in_prref != 0u) {
            invalidate_prref();
        }
        const uint32_t r_idx = ev.num_reused_eqs++;
        ev.reused_eqs[r_idx] = ReusedEqBackup{idx, eqs[idx]};
        const size_t dst_off = static_cast<size_t>(r_idx) * plane_stride;
        for (uint32_t q = 0u; q < q_count; ++q) {
            std::memcpy(ev.reused_eq_planes[q] + dst_off, eq_plane_row(idx, q), l_bytes);
        }
        Equation& e = eqs[idx];
        e.active = 1u;
        e.in_deg1 = 0u;
        e.tentative = 0u;
        e.tmp_mark = 0u;
        e.ev_clamped = 0u;
        e.tx_locked = 0u;
        assign_fresh_eq_uid(e);
        e.active_pos = num_active;
        active_list[num_active++] = idx;
        return idx;
    }

    void retire_equation(uint32_t idx) noexcept {
        Equation& e = eqs[idx];
        if (e.active == 0u) {
            return;
        }
        if (e.in_prref != 0u) {
            invalidate_prref();
        }
        const uint32_t old_deg = e.deg;
        const uint64_t old_we = e.win_end;
        const uint32_t pos = e.active_pos;
        const uint32_t last_idx = active_list[--num_active];
        if (pos < num_active) {
            active_list[pos] = last_idx;
            eqs[last_idx].active_pos = pos;
        }
        e.active = 0u;
        e.deg = 0u;
        e.tmp_mark = 0u;
        if (active_tx != nullptr) {
            // Defer pushing retired equations (committed & tentative) onto free_stack until
            // ComponentTx commits so reverse rollback can restore every equation in the component!
            active_tx->push(TxOp{TxOpKind::Retire, idx, 0u, old_deg, 0u, 0u});
        } else {
            e.tentative = 0u;
            e.ev_clamped = 0u;
            e.tx_locked = 0u;
            push_free_eq(idx);
        }
        if (num_active == 0u && active_tx == nullptr) {
            max_active_win_end = 0u;
            max_active_win_end_dirty = false;
            stage3_quiescent = true;
            stage3_retire_cert = true;
            pure_mds_valid = false;
        } else {
            if (old_we >= max_active_win_end) {
                max_active_win_end_dirty = true;
            }
            pure_mds_valid = false;
        }
    }

    // BUG-04 (`#1696` P1-1): When a 100%-committed connected component outside any reversible
    // repair/eviction transaction proves mathematically inconsistent (`Status::InvalidArgument`),
    // retire all active committed equations in that connected component while preserving every
    // disjoint valid committed component. Never called on retryable errors (`WorkspaceTooSmall` /
    // `CapacityExceeded`) or inside `active_tx != nullptr` / active `ev_tx`.
    void retire_committed_component_touching(uint64_t seed_lo, uint64_t seed_hi) noexcept {
        if (active_tx != nullptr || (active_ev_tx != nullptr && active_ev_tx->active) ||
            num_active == 0u || seed_lo >= seed_hi) {
            return;
        }
        uint64_t comp_lo = find_first_unknown(seed_lo, seed_hi);
        uint64_t comp_hi = find_last_unknown(seed_lo, seed_hi);
        if (comp_lo >= seed_hi || comp_hi >= seed_hi) {
            return;
        }
        bool expanded = true;
        while (expanded) {
            expanded = false;
            for (uint32_t i = 0u; i < num_active; ++i) {
                const Equation& e = eqs[active_list[i]];
                if (e.win_start <= comp_hi && e.win_end > comp_lo) {
                    const uint64_t elo = find_first_unknown(e.win_start, e.win_end);
                    const uint64_t ehi = find_last_unknown(e.win_start, e.win_end);
                    if (elo < e.win_end && ehi < e.win_end && elo <= comp_hi && ehi >= comp_lo) {
                        if (elo < comp_lo) {
                            comp_lo = elo;
                            expanded = true;
                        }
                        if (ehi > comp_hi) {
                            comp_hi = ehi;
                            expanded = true;
                        }
                    }
                }
            }
        }
        for (uint32_t i = 0u; i < num_active; ++i) {
            const Equation& e = eqs[active_list[i]];
            if (e.win_start <= comp_hi && e.win_end > comp_lo) {
                const uint64_t elo = find_first_unknown(e.win_start, e.win_end);
                const uint64_t ehi = find_last_unknown(e.win_start, e.win_end);
                if (elo < e.win_end && ehi < e.win_end && elo <= comp_hi && ehi >= comp_lo &&
                    e.tentative != 0u) {
                    return;
                }
            }
        }
        uint32_t i = 0u;
        while (i < num_active) {
            const uint32_t eq_idx = active_list[i];
            const Equation& e = eqs[eq_idx];
            if (e.win_start <= comp_hi && e.win_end > comp_lo) {
                const uint64_t elo = find_first_unknown(e.win_start, e.win_end);
                const uint64_t ehi = find_last_unknown(e.win_start, e.win_end);
                if (elo < e.win_end && ehi < e.win_end && elo <= comp_hi && ehi >= comp_lo) {
                    retire_equation(eq_idx);
                    continue;
                }
            }
            ++i;
        }
        invalidate_prref();
        invalidate_stage3_fast_state();
    }

    // Find an existing active equation with the exact same (x_elem, residual unknown support).
    [[nodiscard]] uint32_t find_duplicate_active_eq(uint32_t x_elem,
                                                    uint64_t first_unk,
                                                    uint64_t last_unk,
                                                    uint32_t deg) const noexcept {
        if (pure_mds_valid && deg == pure_mds_deg &&
            first_unk == pure_mds_first_unk && last_unk == pure_mds_last_unk) {
            // Fast O(num_active) scan: every active equation shares (first_unk, last_unk, deg).
            for (uint32_t i = 0u; i < num_active; ++i) {
                const uint32_t idx = active_list[i];
                if (eqs[idx].x_elem == x_elem) {
                    return idx;
                }
            }
            return kInvalidCoord;
        }
        for (uint32_t i = 0u; i < num_active; ++i) {
            const uint32_t idx = active_list[i];
            const Equation& e = eqs[idx];
            if (e.x_elem == x_elem && e.deg == deg &&
                e.win_start <= first_unk && e.win_end > last_unk) {
                if (find_first_unknown(e.win_start, e.win_end) == first_unk &&
                    find_last_unknown(e.win_start, e.win_end) == last_unk) {
                    return idx;
                }
            }
        }
        return kInvalidCoord;
    }

    // Check whether advancing horizon to `seq` would retire any active equation.
    [[nodiscard]] bool horizon_advance_would_retire_active(uint64_t seq) const noexcept {
        if (!has_horizon || num_active == 0u || seq <= highest_seq) {
            return false;
        }
        const uint64_t new_min = (seq >= ring_cap) ? (seq - (ring_cap - 1u)) : 0u;
        if (new_min <= min_retained_seq) {
            return false;
        }
        for (uint32_t i = 0u; i < num_active; ++i) {
            const Equation& e = eqs[active_list[i]];
            if (e.win_start < new_min) {
                const uint64_t clamp_end = (e.win_end < new_min) ? e.win_end : new_min;
                if (e.win_end <= new_min || count_unknown_in_range(e.win_start, clamp_end) > 0u) {
                    return true;
                }
            }
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // Horizon Advancement & Stale State Eviction (Strictly Bounded O(W) Memory)
    // ------------------------------------------------------------------------

    void prune_expired_fifo(uint64_t new_min) noexcept {
        if (fifo_count == 0u || new_min <= min_fifo_seq) {
            return;
        }
        uint32_t kept = 0u;
        uint64_t new_min_fifo = std::numeric_limits<uint64_t>::max();
        for (uint32_t k = 0u; k < fifo_count; ++k) {
            const uint64_t fseq = fifo_seqs[(fifo_head + k) & ring_mask];
            if (fseq >= new_min && is_known(fseq)) {
                fifo_seqs[(fifo_head + kept) & ring_mask] = fseq;
                if (fseq < new_min_fifo) {
                    new_min_fifo = fseq;
                }
                ++kept;
            }
        }
        fifo_count = kept;
        min_fifo_seq = new_min_fifo;
        if (fifo_count == 0u) {
            fifo_head = 0u;
        }
    }

    void begin_ev_tx(EvictionTx& ev) noexcept {
        ev.active = true;
        ev.mutated_committed_eq = false;
        ev.saved_has_horizon = has_horizon;
        ev.saved_highest_seq = highest_seq;
        ev.saved_min_retained = min_retained_seq;
        ev.saved_fifo_head = fifo_head;
        ev.saved_fifo_count = fifo_count;
        std::memcpy(ev.saved_known_bits, known_bits, known_words * sizeof(uint64_t));
        ev.num_evicted_eqs = 0u;
        ev.num_clamped_eqs = 0u;
        ev.num_slot_backups = 0u;
        ev.num_reused_eqs = 0u;
    }

    void commit_ev_tx(EvictionTx& ev) noexcept {
        if (!ev.active) {
            return;
        }
        for (uint32_t k = 0u; k < ev.num_clamped_eqs; ++k) {
            eqs[ev.clamped_eqs[k].eq_idx].ev_clamped = 0u;
        }
        for (uint32_t k = 0u; k < ev.num_evicted_eqs; ++k) {
            const uint32_t idx = ev.evicted_eqs[k];
            Equation& e = eqs[idx];
            e.active = 0u;
            e.deg = 0u;
            e.tentative = 0u;
            e.tmp_mark = 0u;
            e.ev_clamped = 0u;
            e.tx_locked = 0u;
            push_free_eq(idx);
        }
        ev.num_evicted_eqs = 0u;
        ev.num_clamped_eqs = 0u;
        ev.num_slot_backups = 0u;
        ev.num_reused_eqs = 0u;
        ev.mutated_committed_eq = false;
        // Clear `leaf_ifft_bits` for any leaf evicted during `ev_tx` that is no longer intact.
        if (leaf_ifft_count != 0u) {
            for (uint32_t w = 0u; w < leaf_words; ++w) {
                uint64_t bits = leaf_ifft_bits[w];
                while (bits != 0u) {
                    const uint32_t tz = ctz_nonzero_u64(bits);
                    const uint32_t lf = (w << 6u) + tz;
                    if (!is_leaf_known_intact(lf)) {
                        clear_leaf_ifft(lf);
                    }
                    bits &= bits - 1u;
                }
            }
        }
        prune_expired_fifo(min_retained_seq);
        ev.active = false;
    }

    void rollback_ev_tx(EvictionTx& ev) noexcept {
        if (!ev.active) {
            return;
        }
        // 1. Restore any overwritten known evicted ring slot payloads (all backed-up leaves were
        //    reverted to RAW in `backup_evicted_slot_if_needed` before mutation).
        for (uint32_t k = 0u; k < ev.num_slot_backups; ++k) {
            const uint32_t slot = ev.slot_backup_idx[k];
            assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
            const size_t dst_off = static_cast<size_t>(slot) * plane_stride;
            const size_t src_off = static_cast<size_t>(k) * plane_stride;
            for (uint32_t q = 0u; q < q_count; ++q) {
                std::memcpy(src_planes[q] + dst_off, ev.slot_backup_planes[q] + src_off, l_bytes);
                if (l_bytes < plane_stride) {
                    std::memset(src_planes[q] + dst_off + l_bytes, 0, plane_stride - l_bytes);
                }
            }
        }
        // 2. Restore any reused evicted equation slots (tentative users already retired).
        for (uint32_t k = ev.num_reused_eqs; k-- > 0u;) {
            const uint32_t idx = ev.reused_eqs[k].eq_idx;
            // Remove idx from free stack if tentative retirement pushed it there!
            remove_free_eq_if_present(idx);
            eqs[idx] = ev.reused_eqs[k].meta;
            const size_t src_off = static_cast<size_t>(k) * plane_stride;
            for (uint32_t q = 0u; q < q_count; ++q) {
                std::memcpy(eq_plane_row(idx, q), ev.reused_eq_planes[q] + src_off, l_bytes);
            }
            eqs[idx].active = 1u;
            eqs[idx].in_deg1 = 0u;
            eqs[idx].tmp_mark = 0u;
            eqs[idx].tx_locked = 0u;
            eqs[idx].active_pos = num_active;
            active_list[num_active++] = idx;
        }
        // 3. Restore all remaining hidden evicted equations back to active_list.
        for (uint32_t k = 0u; k < ev.num_evicted_eqs; ++k) {
            const uint32_t idx = ev.evicted_eqs[k];
            Equation& e = eqs[idx];
            e.active = 1u;
            e.in_deg1 = 0u;
            e.tmp_mark = 0u;
            e.tx_locked = 0u;
            e.active_pos = num_active;
            active_list[num_active++] = idx;
        }
        // 4. Restore clamped equation win_starts in reverse order.
        for (uint32_t k = ev.num_clamped_eqs; k-- > 0u;) {
            Equation& ce = eqs[ev.clamped_eqs[k].eq_idx];
            ce.win_start = ev.clamped_eqs[k].old_win_start;
            ce.ev_clamped = 0u;
        }
        // 5. Restore known_bits, slot_state, slot_seq, horizon, FIFO, and caches!
        std::memcpy(known_bits, ev.saved_known_bits, known_words * sizeof(uint64_t));
        const uint32_t base_slot = static_cast<uint32_t>(ev.saved_min_retained & ring_mask);
        for (uint32_t slot = 0u; slot < ring_cap; ++slot) {
            if (((known_bits[slot >> 6u] >> (slot & 63u)) & 1u) != 0u) {
                const uint32_t delta = (slot - base_slot) & ring_mask;
                slot_seq[slot] = ev.saved_min_retained + static_cast<uint64_t>(delta);
                slot_state[slot] = 1u;
            } else {
                slot_state[slot] = 0u;
            }
        }
        has_horizon = ev.saved_has_horizon;
        highest_seq = ev.saved_highest_seq;
        min_retained_seq = ev.saved_min_retained;
        fifo_head = ev.saved_fifo_head;
        fifo_count = ev.saved_fifo_count;
        min_fifo_seq = 0u;  // Conservative lower bound after rollback
        refresh_max_active_win_end();
        invalidate_stage3_fast_state();
        invalidate_prref();
        invalidate_chunk_caches();
        ev.num_evicted_eqs = 0u;
        ev.num_clamped_eqs = 0u;
        ev.num_slot_backups = 0u;
        ev.num_reused_eqs = 0u;
        ev.mutated_committed_eq = false;
        ev.active = false;
    }

    [[nodiscard]] bool has_exact_chunk_cache(uint64_t base,
                                             uint32_t g_size,
                                             uint32_t gamma_coord) const noexcept {
        for (uint32_t c = 0u; c < chunk_cache_slots; ++c) {
            const ChunkCosetCacheSlot& slot = chunk_cache[c];
            if (slot.gamma_coord == gamma_coord && slot.base == base && slot.chunk_g == g_size &&
                is_exact_full_chunk_mask(slot.mask, g_size)) {
                return true;
            }
        }
        return false;
    }

    void advance_horizon_tx(uint64_t seq, EvictionTx& ev) noexcept {
        if (!has_horizon) {
            has_horizon = true;
            highest_seq = seq;
            min_retained_seq = (seq >= ring_cap) ? (seq - (ring_cap - 1u)) : 0u;
            return;
        }
        if (seq <= highest_seq) {
            return;
        }
        const uint64_t old_min = min_retained_seq;
        highest_seq = seq;
        const uint64_t new_min = (seq >= ring_cap) ? (seq - (ring_cap - 1u)) : 0u;
        if (new_min <= old_min) {
            return;
        }

        // 1. Journal-evict or journal-clamp active equations referencing < new_min.
        bool evicted_any_eq = false;
        uint32_t i = 0u;
        while (i < num_active) {
            const uint32_t eq_idx = active_list[i];
            Equation& e = eqs[eq_idx];
            if (e.win_start < new_min) {
                const uint64_t clamp_end = (e.win_end < new_min) ? e.win_end : new_min;
                if (count_unknown_in_range(e.win_start, clamp_end) > 0u || e.win_end <= new_min) {
                    evicted_any_eq = true;
                    if (e.in_prref != 0u) {
                        invalidate_prref();
                    }
                    if (ev.active && e.tentative == 0u) {
                        ev.mutated_committed_eq = true;
                        if (e.win_end >= max_active_win_end) {
                            max_active_win_end_dirty = true;
                        }
                        const uint32_t pos = e.active_pos;
                        const uint32_t last_idx = active_list[--num_active];
                        if (pos < num_active) {
                            active_list[pos] = last_idx;
                            eqs[last_idx].active_pos = pos;
                        }
                        e.active = 0u;
                        e.in_deg1 = 0u;
                        e.tmp_mark = 0u;
                        ev.evicted_eqs[ev.num_evicted_eqs++] = eq_idx;
                    } else {
                        retire_equation(eq_idx);
                    }
                    continue;
                }
                if (e.in_prref != 0u) {
                    invalidate_prref();
                }
                if (ev.active && e.tentative == 0u && e.ev_clamped == 0u) {
                    ev.mutated_committed_eq = true;
                    e.ev_clamped = 1u;
                    ev.clamped_eqs[ev.num_clamped_eqs++] = ClampedEq{eq_idx, e.win_start};
                }
                e.win_start = new_min;
            }
            ++i;
        }
        if (evicted_any_eq && num_active > 0u) {
            invalidate_stage3_fast_state();
        }

        // 2. Evict ring slots in [old_min, new_min) (payloads stay intact unless backed up!).
        //    Before partially evicting an intact IFFT4 leaf straddling `new_min`, revert it to
        //    RAW so remaining slots stay directly readable (`a63-4 Item 3`).
        if ((new_min & (kStreamCosetSize - 1u)) != 0u && (new_min - old_min) < ring_cap) {
            const uint32_t split_lf =
                static_cast<uint32_t>((new_min & ring_mask) >> kStreamCosetLogSize);
            if (leaf_is_ifft(split_lf)) {
                ensure_leaf_raw(split_lf);
            }
        }
        if (prref_valid && prref_min_col_seq < new_min) {
            invalidate_prref();
        }
        if (new_min - old_min >= ring_cap) {
            std::memset(slot_state, 0, ring_cap * sizeof(uint8_t));
            std::memset(known_bits, 0, known_words * sizeof(uint64_t));
            if (!ev.active && leaf_ifft_count != 0u) {
                std::memset(leaf_ifft_bits, 0, leaf_words * sizeof(uint64_t));
                leaf_ifft_count = 0u;
            }
        } else {
            for (uint64_t s = old_min; s < new_min; ++s) {
                const uint32_t slot = static_cast<uint32_t>(s & ring_mask);
                if (slot_state[slot] != 0u && slot_seq[slot] == s) {
                    slot_state[slot] = 0u;
                    clear_known_bit(slot);
                }
            }
            if (!ev.active && leaf_ifft_count != 0u) {
                const uint64_t lf_begin = old_min & ~static_cast<uint64_t>(kStreamCosetSize - 1u);
                const uint64_t lf_end = new_min & ~static_cast<uint64_t>(kStreamCosetSize - 1u);
                for (uint64_t lb = lf_begin; lb < lf_end; lb += kStreamCosetSize) {
                    clear_leaf_ifft(
                        static_cast<uint32_t>((lb & ring_mask) >> kStreamCosetLogSize));
                }
            }
        }
        min_retained_seq = new_min;

        // 3. Invalidate partial-mask Stage 1 / Stage 2 chunks referencing < new_min.
        //    Exact full-mask `chunk_cache` entries are immutable for absolute 64-bit `(base, g, gamma)`
        //    and retained across forward horizon advances (`#1126` #3, `#1134` P1-4) so `s1_banks`
        //    can evict expired chunks in O(1) without recomputing or touching expired ring slots!
        for (uint32_t c = 0u; c < chunk_cache_slots; ++c) {
            if (chunk_cache[c].gamma_coord != kInvalidCoord && chunk_cache[c].base < new_min &&
                !is_exact_full_chunk_mask(chunk_cache[c].mask, chunk_cache[c].chunk_g)) {
                chunk_cache[c].gamma_coord = kInvalidCoord;
            }
        }
        for (uint32_t b = 0u; b < s1_bank_count; ++b) {
            if (s1_banks[b].gamma_coord != kInvalidCoord) {
                if (use_global_q_fold) {
                    if (s1_banks[b].chunk_count > 0u && s1_banks[b].min_leaf_seq < new_min) {
                        s1_banks[b].gamma_coord = kInvalidCoord;
                        s1_banks[b].chunk_count = 0u;
                        s1_banks[b].damaged_count = 0u;
                        s1_banks[b].min_leaf_seq = std::numeric_limits<uint64_t>::max();
                        s1_banks[b].max_leaf_seq = 0u;
                        if (s1_banks[b].leaf_active_bits != nullptr) {
                            std::memset(
                                s1_banks[b].leaf_active_bits, 0, leaf_words * sizeof(uint64_t));
                        }
                        if (s1_banks[b].leaf_damaged_bits != nullptr) {
                            std::memset(
                                s1_banks[b].leaf_damaged_bits, 0, leaf_words * sizeof(uint64_t));
                        }
                    }
                } else {
                    for (uint32_t c = 0u; c < s1_banks[b].chunk_count; ++c) {
                        if (s1_banks[b].chunk_bases[c] < new_min &&
                            !has_exact_chunk_cache(
                                s1_banks[b].chunk_bases[c], g_max, s1_banks[b].gamma_coord)) {
                            s1_banks[b].gamma_coord = kInvalidCoord;
                            s1_banks[b].chunk_count = 0u;
                            break;
                        }
                    }
                }
            }
        }
        if (num_active == 0u) {
            max_active_win_end = 0u;
            max_active_win_end_dirty = false;
            stage3_quiescent = true;
            stage3_retire_cert = true;
            pure_mds_valid = false;
        }

        // 4. Defer FIFO compaction until ev_tx commits (immediate when !ev.active).
        if (!ev.active) {
            prune_expired_fifo(new_min);
        }
    }

    void advance_horizon(uint64_t seq) noexcept {
        EvictionTx no_tx{};
        advance_horizon_tx(seq, no_tx);
    }

    // Push a recovered sequence number to the pull FIFO and fire callback (reentrancy-guarded).
    void emit_recovered_packet(uint64_t seq) noexcept {
        if (!is_known(seq)) {
            return;
        }
        if (fifo_count == ring_cap) {
            fifo_head = (fifo_head + 1u) & ring_mask;
            --fifo_count;
        }
        const uint32_t tail = (fifo_head + fifo_count) & ring_mask;
        fifo_seqs[tail] = seq;
        ++fifo_count;
        if (seq < min_fifo_seq) {
            min_fifo_seq = seq;
        }

        if (on_recover.fn != nullptr &&
            (active_owner_slot == nullptr || *active_owner_slot != nullptr)) {
            const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
            unpack_slot_to_bytes(slot, unpack_buf);
            struct CallbackGuard {
                StreamDecoder** owner_slot;
                explicit CallbackGuard(StreamDecoder** s) noexcept : owner_slot(s) {
                    if (owner_slot != nullptr && *owner_slot != nullptr) {
                        (*owner_slot)->active_cb_slot_ = owner_slot;
                    }
                }
                ~CallbackGuard() noexcept {
                    if (owner_slot != nullptr && *owner_slot != nullptr) {
                        (*owner_slot)->active_cb_slot_ = nullptr;
                    }
                }
            } cb_guard(active_owner_slot);
            on_recover.invoke(seq, unpack_buf, cfg.packet_bytes);
        }
    }

    void flush_newly_recovered(uint64_t* newly_recovered, uint32_t& num_newly_recovered) noexcept {
        if (num_newly_recovered == 0u) {
            return;
        }
        if (num_newly_recovered > 1u) {
            std::sort(newly_recovered, newly_recovered + num_newly_recovered);
        }
        for (uint32_t k = 0u; k < num_newly_recovered; ++k) {
            emit_recovered_packet(newly_recovered[k]);
        }
        num_newly_recovered = 0u;
    }

    // Common state publication for slots whose stride padding `[l_bytes, plane_stride)` is
    // ALREADY zeroed (raw `stream_pack_source_to_planes` ingestion — avoids redundant double
    // stride-tail `memset`, `a63-4` P2!).
    void mark_slot_known_packed(uint64_t seq) noexcept {
        if (prref_valid && seq >= prref_min_col_seq && seq <= prref_max_col_seq) {
            invalidate_prref();
        }
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
        slot_seq[slot] = seq;
        slot_state[slot] = 1u;
        set_known_bit(slot);
    }

    // State publication for Stage-3-recovered slots (writes `[0, l_bytes)` only): zero the
    // stride padding tail `[l_bytes, plane_stride)` (including any anti-alias padding) so
    // unzeroed `src_planes` arenas (`W2` `#1164`) never expose poisoned tail bytes to full-stride
    // super-row reads!
    void mark_slot_known(uint64_t seq) noexcept {
        if (l_bytes < plane_stride) {
            const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
            const size_t tail = plane_stride - l_bytes;
            const size_t off = static_cast<size_t>(slot) * plane_stride + l_bytes;
            for (uint32_t q = 0u; q < q_count; ++q) {
                std::memset(src_planes[q] + off, 0, tail);
            }
        }
        mark_slot_known_packed(seq);
    }

    // ------------------------------------------------------------------------
    // Stage 1 / Stage 2 Reversible In-Place 16-Row Leaf Multi-Coset Evaluator
    // (`a63-4 Item 3`):
    //   - Intact 16-row leaves `lf = (base >> 4) + k` are lazily transformed ONCE
    //     in-place inside `src_planes` via shifted 4-stage `ifft_gf8(4, omega8(16*u))`
    //     (zero `dtilde_cache`, zero raw->dtilde copies, 2x fewer butterfly stages!).
    //   - All intact leaves in `[base, base + g_size)` fold into `1 <= m_cnt <= 4`
    //     coset anchors simultaneously via a single register-accumulated
    //     `matmul_gf{16,32}` (`tile_u<2u, 4u>` at m_cnt=4 -> ~1 read/block lifetime!).
    //   - Damaged leaves (m_cnt == 1) use ONE reusable L1d-hot 16-row `leaf_tmp`
    //     scratch buffer (`16 * plane_stride * Q` bytes, 16x smaller than g_max=256).
    // ------------------------------------------------------------------------

    template <typename GF>
    bool eval_chunk_multi_coset_into(uint64_t base,
                                     uint32_t g_size,
                                     bool intact,
                                     const uint64_t known_mask[4],
                                     const uint32_t* gamma_coords,
                                     uint8_t* const out_planes_arr[kMaxChunkS1Banks][4],
                                     uint32_t m_cnt,
                                     Workspace& scratch,
                                     ParallelForFn parallel_for,
                                     uint64_t out_used_mask[4] = nullptr) noexcept {
        assert(g_size >= kStreamMinChunkSize && g_size <= kStreamMaxChunkSize && is_pow2(g_size));
        assert((base & (g_size - 1u)) == 0u);
        assert(m_cnt >= 1u && m_cnt <= kMaxChunkS1Banks);
        assert(intact || m_cnt == 1u);

        uint64_t eff_mask[4]{known_mask[0], known_mask[1], known_mask[2], known_mask[3]};
        if (intact) {
            fill_canonical_chunk_mask(g_size, eff_mask);
        }
        if (out_used_mask != nullptr) {
            for (uint32_t w = 0u; w < 4u; ++w) {
                out_used_mask[w] = eff_mask[w];
            }
        }

        const uint64_t super_base = base & ~static_cast<uint64_t>(kStreamMaxChunkSize - 1u);
        const uint32_t u0 = static_cast<uint32_t>((base - super_base) >> kStreamCosetLogSize);
        const uint32_t chunk_leaves = g_size >> kStreamCosetLogSize;
        const uint32_t slot0 = static_cast<uint32_t>(base & ring_mask);
        const uint32_t lf0 = slot0 >> kStreamCosetLogSize;
        assert(slot0 + g_size <= ring_cap);
        assert((lf0 & (kStreamCosetSize - 1u)) == u0);

        const GF super_elem = FieldOps<GF>::source_elem(super_base);
        GF h_B[kMaxChunkS1Banks]{};
        GF denoms[kMaxChunkS1Banks * kStreamCosetSize]{};
        GF lam_all[kMaxChunkS1Banks * kStreamCosetSize]{};
        for (uint32_t a = 0u; a < m_cnt; ++a) {
            const GF g_elem = FieldOps<GF>::coord_elem(gamma_coords[a]);
            h_B[a] = FieldOps<GF>::add(g_elem, super_elem);
            const GF s4_B = FieldOps<GF>::eval_s(kStreamCosetLogSize, h_B[a]);
            for (uint32_t k = 0u; k < chunk_leaves; ++k) {
                const GF d = FieldOps<GF>::add(s4_B, static_cast<GF>(kS4LeafOffsets.v[u0 + k]));
                if (d == 0u) {
                    return false;
                }
                denoms[a * chunk_leaves + k] = d;
            }
        }
        FieldOps<GF>::batch_inv(denoms, lam_all, static_cast<size_t>(m_cnt) * chunk_leaves);

        uint16_t leaf_mask[kStreamCosetSize]{};
        uint32_t intact_ks[kStreamCosetSize]{};
        uint32_t intact_cnt = 0u;
        uint32_t raw_intact_ks[kStreamCosetSize]{};
        uint32_t raw_intact_cnt = 0u;
        uint32_t dmg_ks[kStreamCosetSize]{};
        uint32_t dmg_cnt = 0u;

        // For small windows (`W < 256`, `g_max <= 64`) single-anchor chunks rarely outlive 1 coset,
        // so keep newly evaluated single-anchor small-W leaves RAW via L1d-hot 16-row `leaf_tmp`
        // while allowing in-place IFFT4 for `W >= 256` or multi-anchor fusion (`m_cnt > 1`) and
        // always honoring any leaf already tagged `leaf_is_ifft(lf)`.
        const bool allow_inplace_leaf = (cfg.window_size >= 256u) || (m_cnt > 1u);
        for (uint32_t k = 0u; k < chunk_leaves; ++k) {
            uint16_t m16 = 0xFFFFu;
            if (!intact) {
                const uint32_t bit_pos = k << kStreamCosetLogSize;
                m16 = static_cast<uint16_t>(
                    (eff_mask[bit_pos >> 6u] >> (bit_pos & 63u)) & 0xFFFFull);
            }
            leaf_mask[k] = m16;
            const uint32_t lf = lf0 + k;
            if (m16 == 0xFFFFu && (allow_inplace_leaf || leaf_is_ifft(lf))) {
                intact_ks[intact_cnt++] = k;
                if (leaf_is_ifft(lf)) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLeafIfftHits);
                } else {
                    raw_intact_ks[raw_intact_cnt++] = k;
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLeafIfftTransforms);
                }
            } else if (m16 != 0u) {
                assert(!leaf_is_ifft(lf));
                dmg_ks[dmg_cnt++] = k;
            }
        }
        assert(dmg_cnt == 0u || m_cnt == 1u);

        if (m_cnt > 1u && intact_cnt > 0u) {
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagMultiAnchorFolds);
        }

        if (intact_cnt == 0u && dmg_cnt == 0u) {
            for (uint32_t a = 0u; a < m_cnt; ++a) {
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    std::memset(out_planes_arr[a][q],
                                0,
                                static_cast<size_t>(kStreamCosetSize) * plane_stride);
                }
            }
            return true;
        }

#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
        if (g_decoder_diag_enabled.load(std::memory_order_relaxed) && l_bytes < plane_stride) {
            const size_t tail = plane_stride - l_bytes;
            for (uint32_t i = 0u; i < raw_intact_cnt; ++i) {
                const uint32_t leaf_s0 = (lf0 + raw_intact_ks[i]) << kStreamCosetLogSize;
                for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                    diag_inc_impl(kDiagSuperRowTailChecked);
                    const size_t src_tail =
                        static_cast<size_t>(leaf_s0 + t) * plane_stride + l_bytes;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        if (!is_buffer_zero(src_planes[q] + src_tail, tail)) {
                            diag_inc_impl(kDiagSuperRowTailNonZero);
                        }
                    }
                }
            }
            for (uint32_t d = 0u; d < dmg_cnt; ++d) {
                const uint32_t k = dmg_ks[d];
                const uint32_t leaf_s0 = (lf0 + k) << kStreamCosetLogSize;
                const uint16_t m16 = leaf_mask[k];
                for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                    if (((m16 >> t) & 1u) != 0u) {
                        diag_inc_impl(kDiagSuperRowTailChecked);
                        const size_t src_tail =
                            static_cast<size_t>(leaf_s0 + t) * plane_stride + l_bytes;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            if (!is_buffer_zero(src_planes[q] + src_tail, tail)) {
                                diag_inc_impl(kDiagSuperRowTailNonZero);
                            }
                        }
                    }
                }
            }
        }
#endif

        // Compact weight matrix for intact leaves (`m_cnt x intact_cnt`, row-major by anchor).
        GF intact_lam[kMaxChunkS1Banks * kStreamCosetSize]{};
        if (intact_cnt > 0u) {
            for (uint32_t a = 0u; a < m_cnt; ++a) {
                for (uint32_t i = 0u; i < intact_cnt; ++i) {
                    intact_lam[a * intact_cnt + i] = lam_all[a * chunk_leaves + intact_ks[i]];
                }
            }
        }

        const size_t super_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        Workspace::Scope leaf_scope(scratch);
        uint8_t* leaf_tmp[4]{};
        if (dmg_cnt > 0u) {
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                leaf_tmp[q] = scratch.alloc<uint8_t>(super_bytes, kWorkspaceAlignment);
                if (leaf_tmp[q] == nullptr) {
                    return false;
                }
            }
        }

        const KernelTable& kt = get_kernels();
        PlaneSlab out_slabs[kMaxChunkS1Banks]{};
        for (uint32_t a = 0u; a < m_cnt; ++a) {
            out_slabs[a] = PlaneSlab{{out_planes_arr[a][0],
                                      out_planes_arr[a][1],
                                      out_planes_arr[a][2],
                                      out_planes_arr[a][3]},
                                     plane_stride};
        }
        const bool can_super_row =
            ((plane_stride - l_bytes) <= l_bytes) &&
            (super_bytes * static_cast<size_t>(FieldOps<GF>::kPlanes) <= 24576u);

        auto run_slab = [&](size_t b0, size_t b1) noexcept {
            // 1. Lazily transform any raw intact leaves in-place over disjoint columns [b0, b1).
            for (uint32_t i = 0u; i < raw_intact_cnt; ++i) {
                const uint32_t k = raw_intact_ks[i];
                const uint32_t lf = lf0 + k;
                const uint8_t shift8 =
                    omega8(static_cast<uint8_t>((u0 + k) << kStreamCosetLogSize));
                const size_t leaf_off =
                    static_cast<size_t>(lf << kStreamCosetLogSize) * plane_stride;
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    kt.ifft_gf8(
                        src_planes[q] + leaf_off, plane_stride, kStreamCosetLogSize, shift8, b0, b1);
                }
            }

            const bool use_super = can_super_row && b0 == 0u && b1 == l_bytes;

            if (use_super) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagSuperRowFold);
                if (intact_cnt > 0u) {
                    if (m_cnt == 1u) {
                        // Single-anchor super-row fold (`#348` + `#987` A/B): linear `scale_row` +
                        // `mul_add_row` over L1d-hot `super_bytes` beats `matmul(1 x K)` by +14..28%
                        // on 8T CCD while `m_cnt >= 2` uses register-accumulated `matmul` (`tile_u<2u,4u>`).
                        const size_t src_off0 =
                            static_cast<size_t>((lf0 + intact_ks[0]) << kStreamCosetLogSize) *
                            plane_stride;
                        const uint8_t* src0[4] = {
                            src_planes[0] + src_off0,
                            src_planes[1] + src_off0,
                            (FieldOps<GF>::kPlanes == 4u) ? (src_planes[2] + src_off0) : nullptr,
                            (FieldOps<GF>::kPlanes == 4u) ? (src_planes[3] + src_off0) : nullptr,
                        };
                        FieldOps<GF>::scale_row(
                            kt, out_planes_arr[0], src0, intact_lam[0], super_bytes);
                        for (uint32_t i = 1u; i < intact_cnt; ++i) {
                            const size_t src_off =
                                static_cast<size_t>((lf0 + intact_ks[i]) << kStreamCosetLogSize) *
                                plane_stride;
                            const uint8_t* srci[4] = {
                                src_planes[0] + src_off,
                                src_planes[1] + src_off,
                                (FieldOps<GF>::kPlanes == 4u) ? (src_planes[2] + src_off) : nullptr,
                                (FieldOps<GF>::kPlanes == 4u) ? (src_planes[3] + src_off) : nullptr,
                            };
                            FieldOps<GF>::mul_add_row(
                                kt, out_planes_arr[0], srci, intact_lam[i], super_bytes);
                        }
                    } else {
                        uint8_t* dst_ptrs[4][kMaxChunkS1Banks]{};
                        const uint8_t* src_ptrs[4][kStreamCosetSize]{};
                        for (uint32_t a = 0u; a < m_cnt; ++a) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                dst_ptrs[q][a] = out_planes_arr[a][q];
                            }
                        }
                        for (uint32_t i = 0u; i < intact_cnt; ++i) {
                            const size_t src_off =
                                static_cast<size_t>((lf0 + intact_ks[i]) << kStreamCosetLogSize) *
                                plane_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][i] = src_planes[q] + src_off;
                            }
                        }
                        PlaneRows dst_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                                : make_plane_rows4(
                                      dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);
                        ConstPlaneRows src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        FieldOps<GF>::matmul(kt,
                                             dst_rows,
                                             m_cnt,
                                             src_rows,
                                             intact_cnt,
                                             intact_lam,
                                             0u,
                                             super_bytes,
                                             /*accumulate=*/false);
                    }
                }

                for (uint32_t d = 0u; d < dmg_cnt; ++d) {
                    const uint32_t k = dmg_ks[d];
                    const uint32_t leaf_s0 = (lf0 + k) << kStreamCosetLogSize;
                    const uint16_t m16 = leaf_mask[k];
                    const uint8_t shift8 =
                        omega8(static_cast<uint8_t>((u0 + k) << kStreamCosetLogSize));
                    for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                        const size_t dst_off = static_cast<size_t>(t) * plane_stride;
                        if (((m16 >> t) & 1u) != 0u) {
                            const size_t src_off =
                                static_cast<size_t>(leaf_s0 + t) * plane_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                std::memcpy(
                                    leaf_tmp[q] + dst_off, src_planes[q] + src_off, plane_stride);
                            }
                        } else {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                std::memset(leaf_tmp[q] + dst_off, 0, plane_stride);
                            }
                        }
                    }
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        kt.ifft_gf8(
                            leaf_tmp[q], plane_stride, kStreamCosetLogSize, shift8, 0u, l_bytes);
                    }
                    const uint8_t* tmp_in[4] = {
                        leaf_tmp[0],
                        leaf_tmp[1],
                        (FieldOps<GF>::kPlanes == 4u) ? leaf_tmp[2] : nullptr,
                        (FieldOps<GF>::kPlanes == 4u) ? leaf_tmp[3] : nullptr,
                    };
                    if (intact_cnt == 0u && d == 0u) {
                        FieldOps<GF>::scale_row(
                            kt, out_planes_arr[0], tmp_in, lam_all[k], super_bytes);
                    } else {
                        FieldOps<GF>::mul_add_row(
                            kt, out_planes_arr[0], tmp_in, lam_all[k], super_bytes);
                    }
                }

                for (uint32_t a = 0u; a < m_cnt; ++a) {
                    FieldOps<GF>::fft(kt, out_slabs[a], kStreamCosetLogSize, h_B[a], 0u, l_bytes);
                }
                return;
            }

            // Non-super-row path (large S or parallel column slabs [b0, b1)):
            // L2-hot column slabs (`4 KiB` GF16 / `2 KiB` GF32 -> <= 512 KiB L2 across m_cnt<=4).
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPerRowFold);
            constexpr size_t kFoldSlabBytes = (FieldOps<GF>::kPlanes == 4u) ? 2048u : 4096u;
            for (size_t sb = b0; sb < b1; sb += kFoldSlabBytes) {
                const size_t sb_end = (sb + kFoldSlabBytes < b1) ? (sb + kFoldSlabBytes) : b1;
                const size_t slab_len = sb_end - sb;

                if (intact_cnt > 0u) {
                    if (m_cnt == 1u && intact_cnt == 1u) {
                        const uint32_t leaf_s0 = (lf0 + intact_ks[0]) << kStreamCosetLogSize;
                        for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                            const size_t dst_off = static_cast<size_t>(j) * plane_stride + sb;
                            const size_t src_off =
                                static_cast<size_t>(leaf_s0 + j) * plane_stride + sb;
                            uint8_t* dst_r[4] = {
                                out_planes_arr[0][0] + dst_off,
                                out_planes_arr[0][1] + dst_off,
                                (FieldOps<GF>::kPlanes == 4u) ? (out_planes_arr[0][2] + dst_off)
                                                              : nullptr,
                                (FieldOps<GF>::kPlanes == 4u) ? (out_planes_arr[0][3] + dst_off)
                                                              : nullptr,
                            };
                            const uint8_t* src_r[4] = {
                                src_planes[0] + src_off,
                                src_planes[1] + src_off,
                                (FieldOps<GF>::kPlanes == 4u) ? (src_planes[2] + src_off) : nullptr,
                                (FieldOps<GF>::kPlanes == 4u) ? (src_planes[3] + src_off) : nullptr,
                            };
                            FieldOps<GF>::scale_row(kt, dst_r, src_r, intact_lam[0], slab_len);
                        }
                    } else {
                        uint8_t* dst_ptrs[4][kMaxChunkS1Banks]{};
                        const uint8_t* src_ptrs[4][kStreamCosetSize]{};
                        for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                            const size_t j_off = static_cast<size_t>(j) * plane_stride;
                            for (uint32_t a = 0u; a < m_cnt; ++a) {
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    dst_ptrs[q][a] = out_planes_arr[a][q] + j_off;
                                }
                            }
                            for (uint32_t i = 0u; i < intact_cnt; ++i) {
                                const size_t src_off =
                                    static_cast<size_t>(
                                        ((lf0 + intact_ks[i]) << kStreamCosetLogSize) + j) *
                                    plane_stride;
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    src_ptrs[q][i] = src_planes[q] + src_off;
                                }
                            }
                            PlaneRows dst_rows =
                                (FieldOps<GF>::kPlanes == 2u)
                                    ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                                    : make_plane_rows4(
                                          dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);
                            ConstPlaneRows src_rows =
                                (FieldOps<GF>::kPlanes == 2u)
                                    ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                    : make_const_plane_rows4(
                                          src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                            FieldOps<GF>::matmul(kt,
                                                 dst_rows,
                                                 m_cnt,
                                                 src_rows,
                                                 intact_cnt,
                                                 intact_lam,
                                                 sb,
                                                 sb_end,
                                                 /*accumulate=*/false);
                        }
                    }
                }

                for (uint32_t d = 0u; d < dmg_cnt; ++d) {
                    const uint32_t k = dmg_ks[d];
                    const uint32_t leaf_s0 = (lf0 + k) << kStreamCosetLogSize;
                    const uint16_t m16 = leaf_mask[k];
                    const uint8_t shift8 =
                        omega8(static_cast<uint8_t>((u0 + k) << kStreamCosetLogSize));
                    for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                        const size_t dst_off = static_cast<size_t>(t) * plane_stride + sb;
                        if (((m16 >> t) & 1u) != 0u) {
                            const size_t src_off =
                                static_cast<size_t>(leaf_s0 + t) * plane_stride + sb;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                std::memcpy(
                                    leaf_tmp[q] + dst_off, src_planes[q] + src_off, slab_len);
                            }
                        } else {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                std::memset(leaf_tmp[q] + dst_off, 0, slab_len);
                            }
                        }
                    }
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        kt.ifft_gf8(
                            leaf_tmp[q], plane_stride, kStreamCosetLogSize, shift8, sb, sb_end);
                    }
                    const GF lk = lam_all[k];
                    const bool first_write = (intact_cnt == 0u && d == 0u);
                    for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                        const size_t row_off = static_cast<size_t>(j) * plane_stride + sb;
                        uint8_t* dst_r[4] = {
                            out_planes_arr[0][0] + row_off,
                            out_planes_arr[0][1] + row_off,
                            (FieldOps<GF>::kPlanes == 4u) ? (out_planes_arr[0][2] + row_off)
                                                          : nullptr,
                            (FieldOps<GF>::kPlanes == 4u) ? (out_planes_arr[0][3] + row_off)
                                                          : nullptr,
                        };
                        const uint8_t* src_r[4] = {
                            leaf_tmp[0] + row_off,
                            leaf_tmp[1] + row_off,
                            (FieldOps<GF>::kPlanes == 4u) ? (leaf_tmp[2] + row_off) : nullptr,
                            (FieldOps<GF>::kPlanes == 4u) ? (leaf_tmp[3] + row_off) : nullptr,
                        };
                        if (first_write) {
                            FieldOps<GF>::scale_row(kt, dst_r, src_r, lk, slab_len);
                        } else {
                            FieldOps<GF>::mul_add_row(kt, dst_r, src_r, lk, slab_len);
                        }
                    }
                }

                for (uint32_t a = 0u; a < m_cnt; ++a) {
                    FieldOps<GF>::fft(kt, out_slabs[a], kStreamCosetLogSize, h_B[a], sb, sb_end);
                }
            }
        };

        const uint64_t l64 = static_cast<uint64_t>(l_bytes);
        const uint64_t active_leaves = static_cast<uint64_t>(intact_cnt + dmg_cnt);
        const uint64_t ifft_leaves = static_cast<uint64_t>(raw_intact_cnt + dmg_cnt);
        const uint64_t work_rows =
            active_leaves * static_cast<uint64_t>(kStreamCosetSize) *
                static_cast<uint64_t>(m_cnt + 1u) +
            ifft_leaves * static_cast<uint64_t>(kStreamCosetSize) * 4u;
        const uint64_t chunk_work =
            mul_sat_u64(mul_sat_u64(work_rows, FieldOps<GF>::kPlanes), l64);
        const uint64_t resident_rows =
            active_leaves * static_cast<uint64_t>(kStreamCosetSize) +
            static_cast<uint64_t>(m_cnt) * static_cast<uint64_t>(kStreamCosetSize);
        const uint64_t resident_bytes =
            mul_sat_u64(mul_sat_u64(resident_rows, FieldOps<GF>::kPlanes), l64);
        const uint32_t ccd_threads =
            parallel_for.enabled()
                ? thresholds::ccd_thread_cap(resident_bytes, parallel_for.num_threads, true)
                : 1u;

        if (ccd_threads <= 1u || chunk_work < kParallelMinWorkBytes ||
            l_bytes < kChunkParallelMinPlaneBytes) {
            run_slab(0u, l_bytes);
        } else {
            const size_t max_slabs = l_bytes / 1024u;
            const size_t num_slabs =
                (static_cast<size_t>(ccd_threads) < max_slabs)
                    ? static_cast<size_t>(ccd_threads)
                    : max_slabs;
            const size_t raw_chunk = (l_bytes + num_slabs - 1u) / num_slabs;
            const size_t chunk = align_up(raw_chunk, kCacheLineBytes);
            const size_t actual_slabs =
                (chunk > 0u) ? (l_bytes / chunk + ((l_bytes % chunk) != 0u ? 1u : 0u)) : 1u;
            if (actual_slabs <= 1u) {
                run_slab(0u, l_bytes);
            } else {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagChunkFoldParallel);
                parallel_for.run(actual_slabs, [&](size_t s0, size_t s1) noexcept {
                    const size_t b0 = s0 * chunk;
                    size_t b1 = (s1 >= actual_slabs) ? l_bytes : (s1 * chunk);
                    if (b1 > l_bytes) {
                        b1 = l_bytes;
                    }
                    if (b0 < b1) {
                        run_slab(b0, b1);
                    }
                });
            }
        }

        // Publish in-place IFFT4 tags strictly AFTER `parallel_for` joins (TSan-clean!).
        for (uint32_t i = 0u; i < raw_intact_cnt; ++i) {
            set_leaf_ifft(lf0 + raw_intact_ks[i]);
        }
        return true;
    }

    template <typename GF>
    bool eval_chunk_coset_into(uint64_t base,
                               uint32_t g_size,
                               bool intact,
                               const uint64_t known_mask[4],
                               uint32_t gamma_coord,
                               uint8_t* const out_planes[4],
                               Workspace& scratch,
                               ParallelForFn parallel_for,
                               uint64_t out_used_mask[4] = nullptr) noexcept {
        uint8_t* out_arr[kMaxChunkS1Banks][4]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            out_arr[0][q] = out_planes[q];
        }
        return eval_chunk_multi_coset_into<GF>(base,
                                               g_size,
                                               intact,
                                               known_mask,
                                               &gamma_coord,
                                               out_arr,
                                               1u,
                                               scratch,
                                               parallel_for,
                                               out_used_mask);
    }

    [[nodiscard]] ChunkCosetCacheSlot* reserve_chunk_cache_slot(
        uint64_t base,
        uint32_t g_size,
        uint32_t gamma_coord,
        bool allow_evict_same_coset) noexcept {
        if (chunk_cache_slots == 0u || chunk_cache == nullptr) {
            return nullptr;
        }
        uint32_t lru_idx = 0u;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (uint32_t i = 0u; i < chunk_cache_slots; ++i) {
            const ChunkCosetCacheSlot& slot = chunk_cache[i];
            if (slot.gamma_coord == gamma_coord && slot.base == base && slot.chunk_g == g_size) {
                lru_idx = i;
                best_tick = 0u;
                break;
            }
            if (slot.gamma_coord == kInvalidCoord) {
                if (best_tick > 0u) {
                    lru_idx = i;
                    best_tick = 0u;
                }
            } else if (slot.lru_tick < best_tick) {
                best_tick = slot.lru_tick;
                lru_idx = i;
            }
        }
        if (!allow_evict_same_coset && chunk_cache[lru_idx].gamma_coord == gamma_coord &&
            !(chunk_cache[lru_idx].base == base && chunk_cache[lru_idx].chunk_g == g_size)) {
            return nullptr;
        }
        return &chunk_cache[lru_idx];
    }

    template <typename GF>
    ChunkCosetCacheSlot* lookup_or_populate_chunk_cache(uint64_t base,
                                                        uint32_t g_size,
                                                        bool intact,
                                                        const uint64_t now_mask[4],
                                                        uint32_t gamma_coord,
                                                        bool allow_populate,
                                                        Workspace& scratch,
                                                        ParallelForFn parallel_for,
                                                        bool require_exact_mask = false,
                                                        bool allow_evict_same_coset = true) noexcept {
        if (chunk_cache_slots == 0u || chunk_cache == nullptr) {
            return nullptr;
        }
        uint64_t eff_now[4]{now_mask[0], now_mask[1], now_mask[2], now_mask[3]};
        if (intact) {
            fill_canonical_chunk_mask(g_size, eff_now);
        }
        uint32_t lru_idx = 0u;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (uint32_t i = 0u; i < chunk_cache_slots; ++i) {
            ChunkCosetCacheSlot& slot = chunk_cache[i];
            if (slot.gamma_coord == gamma_coord && slot.base == base && slot.chunk_g == g_size) {
                const uint64_t invalid_bits =
                    (slot.mask[0] & ~eff_now[0]) | (slot.mask[1] & ~eff_now[1]) |
                    (slot.mask[2] & ~eff_now[2]) | (slot.mask[3] & ~eff_now[3]);
                if (invalid_bits == 0u) {
                    const uint32_t delta_cnt =
                        static_cast<uint32_t>(std::popcount(eff_now[0] ^ slot.mask[0])) +
                        static_cast<uint32_t>(std::popcount(eff_now[1] ^ slot.mask[1])) +
                        static_cast<uint32_t>(std::popcount(eff_now[2] ^ slot.mask[2])) +
                        static_cast<uint32_t>(std::popcount(eff_now[3] ^ slot.mask[3]));
                    if (require_exact_mask) {
                        if (delta_cnt == 0u) {
                            slot.lru_tick = ++cache_tick;
                            return &slot;
                        }
                        if (allow_populate) {
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagChunkCacheRefreshes);
                        }
                    } else if (delta_cnt < 16u) {
                        slot.lru_tick = ++cache_tick;
                        return &slot;
                    } else if (allow_populate) {
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagChunkCacheRefreshes);
                    }
                }
                lru_idx = i;
                best_tick = 0u;
                break;
            }
            if (slot.gamma_coord == kInvalidCoord) {
                if (best_tick > 0u) {
                    lru_idx = i;
                    best_tick = 0u;
                }
            } else if (slot.lru_tick < best_tick) {
                best_tick = slot.lru_tick;
                lru_idx = i;
            }
        }

        if (!allow_populate) {
            return nullptr;
        }
        if (!allow_evict_same_coset && chunk_cache[lru_idx].gamma_coord == gamma_coord &&
            !(chunk_cache[lru_idx].base == base && chunk_cache[lru_idx].chunk_g == g_size)) {
            return nullptr;
        }

        ChunkCosetCacheSlot& dst = chunk_cache[lru_idx];
        dst.gamma_coord = kInvalidCoord;
        uint64_t used_mask[4]{eff_now[0], eff_now[1], eff_now[2], eff_now[3]};
        if (!eval_chunk_coset_into<GF>(base,
                                       g_size,
                                       intact,
                                       eff_now,
                                       gamma_coord,
                                       dst.planes,
                                       scratch,
                                       parallel_for,
                                       require_exact_mask ? nullptr : used_mask)) {
            return nullptr;
        }
        dst.base = base;
        dst.chunk_g = g_size;
        dst.gamma_coord = gamma_coord;
        for (uint32_t w = 0u; w < 4u; ++w) {
            dst.mask[w] = require_exact_mask ? eff_now[w] : used_mask[w];
        }
        dst.lru_tick = ++cache_tick;
        return &dst;
    }

    // ------------------------------------------------------------------------
    // Direct SIMD Cauchy Cancellation of Known Packet List Into Target Planes
    // ------------------------------------------------------------------------

    template <typename GF>
    Status cancel_direct_cauchy_into(uint8_t* const target_planes[4],
                                     GF x_r,
                                     const uint64_t* seqs,
                                     uint32_t count,
                                     Workspace& scratch,
                                     ParallelForFn parallel_for) noexcept {
        if (count == 0u) {
            return Status::Ok;
        }
        const KernelTable& kt = get_kernels();

        bool any_ifft = false;
        if (leaf_ifft_count != 0u) {
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t lf =
                    static_cast<uint32_t>(seqs[i] & ring_mask) >> kStreamCosetLogSize;
                if (((leaf_ifft_bits[lf >> 6u] >> (lf & 63u)) & 1u) != 0u) {
                    any_ifft = true;
                    break;
                }
            }
        }

        if (any_ifft) {
            // Zero-mutation Cauchy projection over in-place IFFT4 leaves (`a63-4 Item 3`):
            // projects all selected rows in each IFFT4 leaf `lf` onto `lf`'s 16 stored
            // coefficients via `kLeafFftMat.m[u][t]`, avoiding `fft_gf8` & `RAW <-> IFFT4`
            // thrashing with 0 Workspace scratch!
            uint8_t* dst_single[4][1]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                dst_single[q][0] = target_planes[q];
            }
            PlaneRows dst_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_plane_rows2(dst_single[0], dst_single[1])
                    : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);

            const uint8_t* batch_ptrs[4][128u]{};
            GF batch_w[128u]{};
            uint32_t batch_cnt = 0u;
            auto flush_batch = [&]() noexcept {
                if (batch_cnt == 0u) {
                    return;
                }
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(batch_ptrs[0], batch_ptrs[1])
                        : make_const_plane_rows4(
                              batch_ptrs[0], batch_ptrs[1], batch_ptrs[2], batch_ptrs[3]);
                run_matmul_slabs<GF>(
                    kt, dst_rows, 1u, src_rows, batch_cnt, batch_w, l_bytes, true, parallel_for);
                batch_cnt = 0u;
            };

            GF diffs_stk[128u];
            GF coeffs_stk[128u];
            uint32_t base_i = 0u;
            while (base_i < count) {
                uint32_t take = (count - base_i < 128u) ? (count - base_i) : 128u;
                // Avoid splitting a contiguous IFFT4 leaf across the 128-element chunk boundary.
                if (base_i + take < count && take > kStreamCosetSize) {
                    const uint32_t boundary_lf =
                        static_cast<uint32_t>(seqs[base_i + take] & ring_mask) >>
                        kStreamCosetLogSize;
                    if (leaf_is_ifft(boundary_lf)) {
                        uint32_t trimmed = take;
                        while (trimmed > 1u &&
                               (static_cast<uint32_t>(seqs[base_i + trimmed - 1u] & ring_mask) >>
                                kStreamCosetLogSize) == boundary_lf) {
                            --trimmed;
                        }
                        if (trimmed > 0u) {
                            take = trimmed;
                        }
                    }
                }
                for (uint32_t k = 0u; k < take; ++k) {
                    diffs_stk[k] =
                        FieldOps<GF>::add(x_r, FieldOps<GF>::source_elem(seqs[base_i + k]));
                }
                FieldOps<GF>::batch_inv(diffs_stk, coeffs_stk, take);

                uint32_t k = 0u;
                while (k < take) {
                    const uint32_t slot = static_cast<uint32_t>(seqs[base_i + k] & ring_mask);
                    const uint32_t lf = slot >> kStreamCosetLogSize;
                    if (!leaf_is_ifft(lf)) {
                        if (batch_cnt == 128u) {
                            flush_batch();
                        }
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            batch_ptrs[q][batch_cnt] =
                                src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                        }
                        batch_w[batch_cnt++] = coeffs_stk[k];
                        ++k;
                    } else {
                        GF w[kStreamCosetSize]{};
                        const uint32_t u = lf & (kStreamCosetSize - 1u);
                        while (k < take) {
                            const uint32_t sk =
                                static_cast<uint32_t>(seqs[base_i + k] & ring_mask);
                            if ((sk >> kStreamCosetLogSize) != lf) {
                                break;
                            }
                            const uint32_t t = sk & (kStreamCosetSize - 1u);
                            const GF ck = coeffs_stk[k];
                            if (use_global_q_fold) {
                                GF xbar[kStreamCosetSize];
                                compute_novel_basis_eval_vec<GF>(
                                    FieldOps<GF>::source_elem(seqs[base_i + k]), xbar);
                                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                                    if (xbar[j] != GF{0u}) {
                                        w[j] = FieldOps<GF>::add(w[j], FieldOps<GF>::mul(ck, xbar[j]));
                                    }
                                }
                            } else {
                                const uint8_t* mrow = kLeafFftMat.m[u][t];
                                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                                    if (mrow[j] != 0u) {
                                        w[j] = FieldOps<GF>::add(
                                            w[j], FieldOps<GF>::mul(ck, static_cast<GF>(mrow[j])));
                                    }
                                }
                            }
                            ++k;
                        }
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagDirectLeafProjections);
                        if (batch_cnt + kStreamCosetSize > 128u) {
                            flush_batch();
                        }
                        const uint32_t leaf_slot0 = lf << kStreamCosetLogSize;
                        for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                            if (w[j] != 0u) {
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    batch_ptrs[q][batch_cnt] =
                                        src_planes[q] +
                                        static_cast<size_t>(leaf_slot0 + j) * plane_stride;
                                }
                                batch_w[batch_cnt++] = w[j];
                            }
                        }
                    }
                }
                base_i += take;
            }
            flush_batch();
            return Status::Ok;
        }

        if (count == 1u) {
            const uint32_t slot = static_cast<uint32_t>(seqs[0] & ring_mask);
            const GF denom = FieldOps<GF>::add(x_r, FieldOps<GF>::source_elem(seqs[0]));
            const GF coeff = FieldOps<GF>::inv(denom);
            const uint8_t* src_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                src_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
            }
            FieldOps<GF>::mul_add_row(kt, target_planes, src_p, coeff, l_bytes);
            return Status::Ok;
        }

        // [M2-PGO-4B] Scoped stack fastpath for `count <= 128` (zero Workspace traffic;
        // avoids scratch allocations for small direct-Cauchy lists).
        if (count <= 128u) {
            GF diffs_stk[128u];
            GF coeffs_stk[128u];
            const uint8_t* ptrs_stk[4][128u]{};
            for (uint32_t i = 0u; i < count; ++i) {
                const uint64_t seq = seqs[i];
                diffs_stk[i] = FieldOps<GF>::add(x_r, FieldOps<GF>::source_elem(seq));
                const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    ptrs_stk[q][i] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                }
            }
            FieldOps<GF>::batch_inv(diffs_stk, coeffs_stk, count);

            uint8_t* dst_single[4][1]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                dst_single[q][0] = target_planes[q];
            }
            PlaneRows dst_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_plane_rows2(dst_single[0], dst_single[1])
                    : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);
            ConstPlaneRows src_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_const_plane_rows2(ptrs_stk[0], ptrs_stk[1])
                    : make_const_plane_rows4(ptrs_stk[0], ptrs_stk[1], ptrs_stk[2], ptrs_stk[3]);

            run_matmul_slabs<GF>(
                kt, dst_rows, 1u, src_rows, count, coeffs_stk, l_bytes, true, parallel_for);
            return Status::Ok;
        }

        Workspace::Scope scope(scratch);
        GF* diffs = scratch.alloc<GF>(count);
        GF* coeffs = scratch.alloc<GF>(count);
        const uint8_t** src_ptr_buf[4]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            src_ptr_buf[q] = scratch.alloc<const uint8_t*>(count);
        }
        if (diffs == nullptr || coeffs == nullptr || src_ptr_buf[0] == nullptr ||
            (FieldOps<GF>::kPlanes >= 2u && src_ptr_buf[1] == nullptr) ||
            (FieldOps<GF>::kPlanes == 4u && (src_ptr_buf[2] == nullptr || src_ptr_buf[3] == nullptr))) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t i = 0u; i < count; ++i) {
            const uint64_t seq = seqs[i];
            diffs[i] = FieldOps<GF>::add(x_r, FieldOps<GF>::source_elem(seq));
            const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                src_ptr_buf[q][i] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
            }
        }
        FieldOps<GF>::batch_inv(diffs, coeffs, count);

        uint8_t* dst_single[4][1]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            dst_single[q][0] = target_planes[q];
        }
        PlaneRows dst_rows =
            (FieldOps<GF>::kPlanes == 2u)
                ? make_plane_rows2(dst_single[0], dst_single[1])
                : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);
        ConstPlaneRows src_rows =
            (FieldOps<GF>::kPlanes == 2u)
                ? make_const_plane_rows2(src_ptr_buf[0], src_ptr_buf[1])
                : make_const_plane_rows4(src_ptr_buf[0], src_ptr_buf[1], src_ptr_buf[2], src_ptr_buf[3]);

        run_matmul_slabs<GF>(kt, dst_rows, 1u, src_rows, count, coeffs, l_bytes, true, parallel_for);
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Wave D `4B.4`: Global Rolling 16-Row Survivor Polynomial `Q_gamma(X)`
    //   For `W >= 1,024` (`plane_stride <= 8192`), maintains up to 8/16/32
    //   predicted `gamma` coset banks directly in global novel-basis polynomial
    //   space `Q_gamma(X) = sum_lf F_lf(X) / (s_4(gamma) ^ s_4(o_lf))`:
    //   - Reuses freed `chunk_cache` RAM -> strictly smaller workspace than legacy.
    //   - Multi-anchor `M x K` SIMD `matmul` folds entering leaves ONCE across up to
    //     32 future `gamma` cosets (eliminating 6x-25x DRAM re-reads and all per-block FFTs!).
    //   - Single `1 x 16` SIMD `matmul` evaluates `Q_gamma(x)` across the entire window!
    // ------------------------------------------------------------------------

    template <typename GF>
    Status cancel_known_global_q_fold(uint8_t* const target_planes[4],
                                      uint64_t win_start,
                                      uint64_t win_end,
                                      uint32_t gamma_coord,
                                      GF x_elem,
                                      bool allow_damaged_fold,
                                      const uint32_t* pred_gammas,
                                      uint32_t num_pred,
                                      Workspace& scratch,
                                      ParallelForFn parallel_for) noexcept {
        Workspace::Scope scope(scratch);
        const KernelTable& kt = get_kernels();
        const GF gamma_elem = FieldOps<GF>::coord_elem(gamma_coord);
        const GF s4_gamma0 = FieldOps<GF>::eval_s(kStreamCosetLogSize, gamma_elem);
        const size_t super_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;

        const uint64_t first_lf_seq = (win_start + 15u) & ~uint64_t{15u};
        const uint64_t last_lf_seq = win_end & ~uint64_t{15u};
        if (first_lf_seq < win_start || first_lf_seq >= last_lf_seq) {
            uint64_t* dlist = scratch.alloc<uint64_t>(win_end - win_start);
            if (dlist == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            const uint32_t dcnt = collect_known_in_range(
                win_start, win_end, dlist, static_cast<uint32_t>(win_end - win_start));
            return cancel_direct_cauchy_into<GF>(
                target_planes, x_elem, dlist, dcnt, scratch, parallel_for);
        }

        const uint32_t win_len_u32 = static_cast<uint32_t>(win_end - win_start);
        uint64_t* direct_list = scratch.alloc<uint64_t>(win_len_u32);
        if (direct_list == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        uint32_t direct_count = 0u;
        if (win_start < first_lf_seq) {
            direct_count += collect_known_in_range(
                win_start, first_lf_seq, direct_list + direct_count, win_len_u32 - direct_count);
        }
        if (last_lf_seq < win_end) {
            direct_count += collect_known_in_range(
                last_lf_seq, win_end, direct_list + direct_count, win_len_u32 - direct_count);
        }

        // Inner scope unwinds `add_ops`/`rem_ops`/`delta_ops` and lazy `leaf_tmp` strictly BEFORE
        // Step 7 (`cancel_direct_cauchy_into`) so peak scratch stays minimal under tight arenas!
        {
        Workspace::Scope fold_scope(scratch);
        GlobalLeafOp* add_ops = scratch.alloc<GlobalLeafOp>(num_leaves);
        GlobalLeafOp* rem_ops = scratch.alloc<GlobalLeafOp>(num_leaves);
        GlobalLeafOp* delta_ops = scratch.alloc<GlobalLeafOp>(num_leaves);
        if (add_ops == nullptr || rem_ops == nullptr || delta_ops == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        auto reset_bank = [&](S1Bank& bk, uint32_t g_coord) noexcept {
            bk.gamma_coord = g_coord;
            bk.chunk_count = 0u;
            bk.damaged_count = 0u;
            bk.min_leaf_seq = std::numeric_limits<uint64_t>::max();
            bk.max_leaf_seq = 0u;
            std::memset(bk.leaf_active_bits, 0, leaf_words * sizeof(uint64_t));
            std::memset(bk.leaf_damaged_bits, 0, leaf_words * sizeof(uint64_t));
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                std::memset(bk.planes[q], 0, super_bytes);
            }
        };

        auto bank_has_lf = [](const S1Bank& bk, uint32_t lf) noexcept -> bool {
            return ((bk.leaf_active_bits[lf >> 6u] >> (lf & 63u)) & 1u) != 0u;
        };

        auto bank_set_lf = [](S1Bank& bk, uint32_t lf, uint64_t base, uint16_t mask) noexcept {
            const uint64_t bit = uint64_t{1u} << (lf & 63u);
            if ((bk.leaf_active_bits[lf >> 6u] & bit) == 0u) {
                bk.leaf_active_bits[lf >> 6u] |= bit;
                ++bk.chunk_count;
            }
            const bool was_dmg = (bk.leaf_damaged_bits[lf >> 6u] & bit) != 0u;
            if (mask != 0xFFFFu) {
                if (!was_dmg) {
                    bk.leaf_damaged_bits[lf >> 6u] |= bit;
                    ++bk.damaged_count;
                }
            } else {
                if (was_dmg) {
                    bk.leaf_damaged_bits[lf >> 6u] &= ~bit;
                    assert(bk.damaged_count > 0u);
                    --bk.damaged_count;
                }
            }
            bk.leaf_base_seqs[lf] = base;
            bk.leaf_masks[lf] = mask;
            if (base < bk.min_leaf_seq) {
                bk.min_leaf_seq = base;
            }
            if (base > bk.max_leaf_seq) {
                bk.max_leaf_seq = base;
            }
        };

        auto bank_clear_lf = [](S1Bank& bk, uint32_t lf) noexcept {
            const uint64_t bit = uint64_t{1u} << (lf & 63u);
            if ((bk.leaf_active_bits[lf >> 6u] & bit) != 0u) {
                bk.leaf_active_bits[lf >> 6u] &= ~bit;
                assert(bk.chunk_count > 0u);
                --bk.chunk_count;
            }
            if ((bk.leaf_damaged_bits[lf >> 6u] & bit) != 0u) {
                bk.leaf_damaged_bits[lf >> 6u] &= ~bit;
                assert(bk.damaged_count > 0u);
                --bk.damaged_count;
            }
            bk.leaf_masks[lf] = 0u;
        };

        // 1. O(1) bank promotion from pre-folded future banks (defer future-bank matching &
        //    `s4_pred` until `allow_future_fold` triggers -> O(1) zero-overhead on 15/16 repairs!).
        //    Swapping may move a formerly active bank with damaged leaves into a non-zero slot;
        //    Step 2 reconciliation handles any damaged leaves cleanly if that bank is promoted back.
        if (s1_banks[0].gamma_coord != gamma_coord) {
            for (uint32_t b = 1u; b < s1_bank_count; ++b) {
                if (s1_banks[b].gamma_coord == gamma_coord && s1_banks[b].chunk_count > 0u) {
                    std::swap(s1_banks[0], s1_banks[b]);
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagNextS1Promoted);
                    break;
                }
            }
        }
        if (s1_banks[0].gamma_coord != gamma_coord) {
            reset_bank(s1_banks[0], gamma_coord);
        }

        auto extract_leaf_mask = [&](uint64_t base) noexcept -> uint16_t {
            if (has_horizon && base >= min_retained_seq && base + 15u <= highest_seq) {
                const uint32_t slot0 = static_cast<uint32_t>(base & ring_mask);
                return static_cast<uint16_t>((known_bits[slot0 >> 6u] >> (slot0 & 63u)) & 0xFFFFull);
            }
            uint16_t m = 0u;
            for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                if (is_known(base + t)) {
                    m |= static_cast<uint16_t>(uint32_t{1u} << t);
                }
            }
            return m;
        };

        auto push_mask_to_direct = [&](uint64_t base, uint16_t mask) noexcept {
            uint32_t m = mask;
            while (m != 0u) {
                const uint32_t t = ctz_nonzero_u64(static_cast<uint64_t>(m));
                direct_list[direct_count++] = base + t;
                m &= m - 1u;
            }
        };

        S1Bank& cur = s1_banks[0];
        uint32_t rem_cnt = 0u;
        uint32_t add_cnt = 0u;
        uint32_t intact_add_cnt = 0u;
        uint32_t delta_cnt = 0u;
        const uint32_t target_leaves =
            static_cast<uint32_t>((last_lf_seq - first_lf_seq) >> kStreamCosetLogSize);
        const uint32_t leaf_mask = num_leaves - 1u;
        const uint32_t lf_start =
            static_cast<uint32_t>((first_lf_seq & ring_mask) >> kStreamCosetLogSize);

        // Build `O(leaf_words)` cyclic bitmask `target_bits` for `[first_lf_seq, last_lf_seq)`.
        assert(leaf_words <= 64u);
        uint64_t target_bits[64]{};
        auto set_bit_range = [&](uint32_t lo, uint32_t hi) noexcept {
            uint32_t w = lo >> 6u;
            const uint32_t w_end = (hi - 1u) >> 6u;
            const uint64_t m_lo = (~uint64_t{0u}) << (lo & 63u);
            const uint32_t hi_rem = hi & 63u;
            const uint64_t m_hi =
                (hi_rem == 0u) ? (~uint64_t{0u}) : ((uint64_t{1u} << hi_rem) - 1u);
            if (w == w_end) {
                target_bits[w] |= (m_lo & m_hi);
            } else {
                target_bits[w++] |= m_lo;
                while (w < w_end) {
                    target_bits[w++] = ~uint64_t{0u};
                }
                target_bits[w_end] |= m_hi;
            }
        };
        if (lf_start + target_leaves <= num_leaves) {
            set_bit_range(lf_start, lf_start + target_leaves);
        } else {
            set_bit_range(lf_start, num_leaves);
            set_bit_range(0u, (lf_start + target_leaves) - num_leaves);
        }

        // O(1) wraparound & retention alias guard: guarantees `|base1 - base2| < ring_cap` so
        // every active leaf in `cur` intersecting `target_bits` has identical sequence base!
        bool need_rebuild = (cur.chunk_count == 0u) || !has_horizon ||
                            (cur.min_leaf_seq < min_retained_seq) ||
                            (last_lf_seq > cur.min_leaf_seq + ring_cap) ||
                            (cur.max_leaf_seq >= first_lf_seq + ring_cap);
        const uint32_t direct_save = direct_count;

        // 2. O(leaf_words) bitwise reconciliation of `cur` against `target_bits`!
        if (!need_rebuild) {
            for (uint32_t w = 0u; w < leaf_words && !need_rebuild; ++w) {
                uint64_t extra = cur.leaf_active_bits[w] & ~target_bits[w];
                while (extra != 0u) {
                    const uint32_t b_idx = ctz_nonzero_u64(extra);
                    extra &= extra - 1u;
                    const uint32_t lf = (w << 6u) + b_idx;
                    const uint64_t base = cur.leaf_base_seqs[lf];
                    const uint16_t old_m = cur.leaf_masks[lf];
                    const uint16_t now_m = extract_leaf_mask(base);
                    if ((old_m & ~now_m) != 0u) {
                        need_rebuild = true;
                        break;
                    }
                    rem_ops[rem_cnt++] = GlobalLeafOp{base, lf, old_m, 0u};
                }
                if (need_rebuild) {
                    break;
                }
                uint64_t dmg = cur.leaf_damaged_bits[w] & target_bits[w];
                while (dmg != 0u) {
                    const uint32_t b_idx = ctz_nonzero_u64(dmg);
                    dmg &= dmg - 1u;
                    const uint32_t lf = (w << 6u) + b_idx;
                    const uint64_t base = cur.leaf_base_seqs[lf];
                    const uint16_t old_m = cur.leaf_masks[lf];
                    const uint16_t now_m = extract_leaf_mask(base);
                    if ((old_m & ~now_m) != 0u) {
                        need_rebuild = true;
                        break;
                    }
                    const uint16_t diff = static_cast<uint16_t>(now_m & ~old_m);
                    if (diff != 0u) {
                        delta_ops[delta_cnt++] = GlobalLeafOp{base, lf, diff, 0u};
                    }
                }
#ifndef NDEBUG
                if (!need_rebuild) {
                    uint64_t intact =
                        cur.leaf_active_bits[w] & target_bits[w] & ~cur.leaf_damaged_bits[w];
                    while (intact != 0u) {
                        const uint32_t b_idx = ctz_nonzero_u64(intact);
                        intact &= intact - 1u;
                        const uint32_t lf = (w << 6u) + b_idx;
                        const uint32_t rel = (lf - lf_start) & leaf_mask;
                        const uint64_t exp_base =
                            first_lf_seq + (static_cast<uint64_t>(rel) << kStreamCosetLogSize);
                        assert(cur.leaf_base_seqs[lf] == exp_base);
                        assert(cur.leaf_masks[lf] == 0xFFFFu);
                        assert(extract_leaf_mask(exp_base) == 0xFFFFu);
                    }
                }
#endif
            }
        }

        auto emit_missing_word = [&](uint32_t w, uint64_t bits) noexcept {
            while (bits != 0u) {
                const uint32_t b_idx = ctz_nonzero_u64(bits);
                bits &= bits - 1u;
                const uint32_t lf = (w << 6u) + b_idx;
                const uint32_t rel = (lf - lf_start) & leaf_mask;
                const uint64_t base =
                    first_lf_seq + (static_cast<uint64_t>(rel) << kStreamCosetLogSize);
                const uint16_t now_m = extract_leaf_mask(base);
                if (now_m == 0u) {
                    continue;
                }
                const GF u_elem = FieldOps<GF>::source_elem(base);
                const GF s4_u = FieldOps<GF>::eval_s(kStreamCosetLogSize, u_elem);
                if (FieldOps<GF>::add(s4_gamma0, s4_u) == GF{0u}) {
                    push_mask_to_direct(base, now_m);
                    continue;
                }
                if (now_m == 0xFFFFu) {
                    add_ops[add_cnt++] = GlobalLeafOp{base, lf, 0xFFFFu, 0u};
                    ++intact_add_cnt;
                } else {
                    const uint32_t pop = static_cast<uint32_t>(std::popcount(now_m));
                    if (allow_damaged_fold && pop >= 6u && (base + 32u <= last_lf_seq)) {
                        add_ops[add_cnt++] = GlobalLeafOp{base, lf, now_m, 0u};
                    } else {
                        push_mask_to_direct(base, now_m);
                    }
                }
            }
        };

        auto scan_add_ops = [&](bool full_rebuild) noexcept {
            const uint32_t w0 = lf_start >> 6u;
            const uint32_t bit0 = lf_start & 63u;
            const uint64_t hi_mask = (~uint64_t{0u}) << bit0;
            auto word_missing = [&](uint32_t w) noexcept -> uint64_t {
                return full_rebuild ? target_bits[w]
                                    : (target_bits[w] & ~cur.leaf_active_bits[w]);
            };
            emit_missing_word(w0, word_missing(w0) & hi_mask);
            for (uint32_t w = w0 + 1u; w < leaf_words; ++w) {
                emit_missing_word(w, word_missing(w));
            }
            for (uint32_t w = 0u; w < w0; ++w) {
                emit_missing_word(w, word_missing(w));
            }
            if (bit0 > 0u) {
                const uint64_t lo_mask = (uint64_t{1u} << bit0) - 1u;
                emit_missing_word(w0, word_missing(w0) & lo_mask);
            }
        };

        if (!need_rebuild) {
            scan_add_ops(false);
            if (rem_cnt + add_cnt >= target_leaves && cur.chunk_count > 0u) {
                need_rebuild = true;
            }
        }
        if (need_rebuild) {
            reset_bank(cur, gamma_coord);
            rem_cnt = 0u;
            delta_cnt = 0u;
            add_cnt = 0u;
            intact_add_cnt = 0u;
            direct_count = direct_save;
            scan_add_ops(true);
        }

        // Lazy L1d-hot 16-row `leaf_tmp` buffer (only allocated if damaged/delta leaves exist).
        uint8_t* leaf_tmp[4]{};
        auto ensure_leaf_tmp = [&]() noexcept -> bool {
            if (leaf_tmp[0] != nullptr) {
                return true;
            }
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                leaf_tmp[q] = scratch.alloc<uint8_t>(super_bytes, kWorkspaceAlignment);
                if (leaf_tmp[q] == nullptr) {
                    return false;
                }
            }
            return true;
        };

        const bool can_super_row =
            ((plane_stride - l_bytes) <= l_bytes) &&
            (super_bytes * static_cast<size_t>(FieldOps<GF>::kPlanes) <= 24576u);

        // Helper: apply `m_use x k_use` fold from `src_leaf_ptrs` into `dst_bank_ptrs` (accumulate).
        constexpr uint32_t kMaxLeafBatch = 24u;
        auto fold_leaves_into_banks = [&](uint8_t* dst_b[4][kMaxS1Banks],
                                          uint32_t m_use,
                                          const uint8_t* src_l[4][kMaxLeafBatch],
                                          uint32_t k_use,
                                          const GF* lam_mat) noexcept {
            const uint64_t work_bytes = mul_sat_u64(
                mul_sat_u64(static_cast<uint64_t>(m_use) * k_use, FieldOps<GF>::kPlanes),
                static_cast<uint64_t>(kStreamCosetSize) * static_cast<uint64_t>(l_bytes));
            if (parallel_for.enabled() && work_bytes >= kParallelMinWorkBytes) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagChunkFoldParallel);
                parallel_for.run(kStreamCosetSize, [&](size_t r_beg, size_t r_end) noexcept {
                    uint8_t* row_d[4][kMaxS1Banks]{};
                    const uint8_t* row_s[4][kMaxLeafBatch]{};
                    for (size_t rs = r_beg; rs < r_end; ++rs) {
                        const size_t roff = rs * plane_stride;
                        for (uint32_t a = 0u; a < m_use; ++a) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                row_d[q][a] = dst_b[q][a] + roff;
                            }
                        }
                        for (uint32_t k = 0u; k < k_use; ++k) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                row_s[q][k] = src_l[q][k] + roff;
                            }
                        }
                        const PlaneRows d_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_plane_rows2(row_d[0], row_d[1])
                                : make_plane_rows4(row_d[0], row_d[1], row_d[2], row_d[3]);
                        const ConstPlaneRows s_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(row_s[0], row_s[1])
                                : make_const_plane_rows4(row_s[0], row_s[1], row_s[2], row_s[3]);
                        FieldOps<GF>::matmul(
                            kt, d_rows, m_use, s_rows, k_use, lam_mat, 0u, l_bytes, true);
                    }
                });
            } else if (can_super_row) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagSuperRowFold);
                if (m_use == 1u && k_use == 1u) {
                    uint8_t* d0[4] = {dst_b[0][0], dst_b[1][0], dst_b[2][0], dst_b[3][0]};
                    const uint8_t* s0[4] = {src_l[0][0], src_l[1][0], src_l[2][0], src_l[3][0]};
                    FieldOps<GF>::mul_add_row(kt, d0, s0, lam_mat[0], super_bytes);
                } else {
                    const PlaneRows d_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_b[0], dst_b[1])
                            : make_plane_rows4(dst_b[0], dst_b[1], dst_b[2], dst_b[3]);
                    const ConstPlaneRows s_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_const_plane_rows2(src_l[0], src_l[1])
                            : make_const_plane_rows4(src_l[0], src_l[1], src_l[2], src_l[3]);
                    FieldOps<GF>::matmul(
                        kt, d_rows, m_use, s_rows, k_use, lam_mat, 0u, super_bytes, true);
                }
            } else {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPerRowFold);
                uint8_t* row_d[4][kMaxS1Banks]{};
                const uint8_t* row_s[4][kMaxLeafBatch]{};
                for (uint32_t r = 0u; r < kStreamCosetSize; ++r) {
                    const size_t roff = static_cast<size_t>(r) * plane_stride;
                    for (uint32_t a = 0u; a < m_use; ++a) {
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            row_d[q][a] = dst_b[q][a] + roff;
                        }
                    }
                    for (uint32_t k = 0u; k < k_use; ++k) {
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            row_s[q][k] = src_l[q][k] + roff;
                        }
                    }
                    const PlaneRows d_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(row_d[0], row_d[1])
                            : make_plane_rows4(row_d[0], row_d[1], row_d[2], row_d[3]);
                    const ConstPlaneRows s_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_const_plane_rows2(row_s[0], row_s[1])
                            : make_const_plane_rows4(row_s[0], row_s[1], row_s[2], row_s[3]);
                    FieldOps<GF>::matmul(
                        kt, d_rows, m_use, s_rows, k_use, lam_mat, 0u, l_bytes, true);
                }
            }
        };

        // Helper: build global-coord `F_u^{(mask)}` in `leaf_tmp` (const on `src_planes`!).
        auto build_partial_leaf_into_tmp = [&](uint32_t lf, uint64_t base, uint16_t mask) noexcept {
            const uint32_t slot0 = lf << kStreamCosetLogSize;
            const GF u_elem = FieldOps<GF>::source_elem(base);
            const PlaneSlab tmp_slab{
                {leaf_tmp[0], leaf_tmp[1], leaf_tmp[2], leaf_tmp[3]}, plane_stride};
            if (leaf_is_ifft(lf)) {
                const size_t leaf_off = static_cast<size_t>(slot0) * plane_stride;
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    std::memcpy(leaf_tmp[q], src_planes[q] + leaf_off, super_bytes);
                }
                FieldOps<GF>::fft(kt, tmp_slab, kStreamCosetLogSize, u_elem, 0u, l_bytes);
                for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                    if (((mask >> t) & 1u) == 0u) {
                        const size_t roff = static_cast<size_t>(t) * plane_stride;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            std::memset(leaf_tmp[q] + roff, 0, plane_stride);
                        }
                    }
                }
            } else {
                for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                    const size_t roff = static_cast<size_t>(t) * plane_stride;
                    if (((mask >> t) & 1u) != 0u) {
                        const size_t src_off = static_cast<size_t>(slot0 + t) * plane_stride;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            std::memcpy(leaf_tmp[q] + roff, src_planes[q] + src_off, plane_stride);
                        }
                    } else {
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            std::memset(leaf_tmp[q] + roff, 0, plane_stride);
                        }
                    }
                }
            }
            FieldOps<GF>::ifft(kt, tmp_slab, kStreamCosetLogSize, u_elem, 0u, l_bytes);
        };

        // 3. Process `rem_ops` (evict exiting leaves from `cur = s1_banks[0]` ONLY).
        if (rem_cnt > 0u) {
            bool evicted_min = false;
            uint32_t idx = 0u;
            while (idx < rem_cnt) {
                // Batch up to 24 intact in-place IFFT4 evictions with one batch_inv!
                uint32_t k_batch = 0u;
                GF denoms[kMaxLeafBatch]{};
                GF lams[kMaxLeafBatch]{};
                const uint8_t* src_l[4][kMaxLeafBatch]{};
                while (idx < rem_cnt && k_batch < kMaxLeafBatch &&
                       rem_ops[idx].mask == 0xFFFFu && leaf_is_ifft(rem_ops[idx].lf)) {
                    const GlobalLeafOp& op = rem_ops[idx++];
                    const GF s4_u =
                        FieldOps<GF>::eval_s(kStreamCosetLogSize, FieldOps<GF>::source_elem(op.base));
                    denoms[k_batch] = FieldOps<GF>::add(s4_gamma0, s4_u);
                    const size_t leaf_off =
                        static_cast<size_t>(op.lf << kStreamCosetLogSize) * plane_stride;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        src_l[q][k_batch] = src_planes[q] + leaf_off;
                    }
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLeafIfftHits);
                    if (op.base == cur.min_leaf_seq || op.base == cur.max_leaf_seq) {
                        evicted_min = true;
                    }
                    bank_clear_lf(cur, op.lf);
                    ++k_batch;
                }
                if (k_batch > 0u) {
                    FieldOps<GF>::batch_inv(denoms, lams, k_batch);
                    uint8_t* dst_b[4][kMaxS1Banks]{};
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        dst_b[q][0] = cur.planes[q];
                    }
                    fold_leaves_into_banks(dst_b, 1u, src_l, k_batch, lams);
                    // NW-1c: When `src_planes` exceeds L2 (> 1 MiB) yet fits within a per-core L3
                    // slice (<= 4 MiB, e.g. W = 512..1024 at S = 1200..1408), revert exiting intact
                    // IFFT4 leaves (`rop.base < win_start`) to RAW immediately while all 16 rows are
                    // L1d-hot from `fold_leaves_into_banks`, provided no predicted future bank still
                    // holds `(rop.lf, rop.base)`. Below 1 MiB the ring stays L2-hot; above 4 MiB
                    // dirtying exiting leaves early adds DRAM writebacks on multi-stream workloads
                    // (`ring_cap - W` packets before `pack` overwrites).
                    const size_t ring_bytes =
                        static_cast<size_t>(ring_cap) * plane_stride *
                        static_cast<size_t>(FieldOps<GF>::kPlanes);
                    if (ring_bytes > (size_t{1u} << 20u) && ring_bytes <= (size_t{4u} << 20u)) {
                        for (uint32_t rk = 0u; rk < k_batch; ++rk) {
                            const GlobalLeafOp& rop = rem_ops[idx - k_batch + rk];
                            if (rop.base < win_start && leaf_is_ifft(rop.lf)) {
                                bool needed_by_future = false;
                                for (uint32_t b = 1u; b < s1_bank_count; ++b) {
                                    const S1Bank& sb = s1_banks[b];
                                    if (sb.gamma_coord != kInvalidCoord &&
                                        bank_has_lf(sb, rop.lf) &&
                                        sb.leaf_base_seqs[rop.lf] == rop.base) {
                                        needed_by_future = true;
                                        break;
                                    }
                                }
                                if (!needed_by_future) {
                                    ensure_leaf_raw(rop.lf);
                                }
                            }
                        }
                    }
                    continue;
                }
                // Single damaged (or raw) eviction via `leaf_tmp`.
                const GlobalLeafOp& op = rem_ops[idx++];
                if (!ensure_leaf_tmp()) {
                    reset_bank(cur, kInvalidCoord);
                    return Status::WorkspaceTooSmall;
                }
                build_partial_leaf_into_tmp(op.lf, op.base, op.mask);
                const GF s4_u =
                    FieldOps<GF>::eval_s(kStreamCosetLogSize, FieldOps<GF>::source_elem(op.base));
                const GF lam = FieldOps<GF>::inv(FieldOps<GF>::add(s4_gamma0, s4_u));
                uint8_t* dst_b[4][kMaxS1Banks]{};
                const uint8_t* src_one[4][kMaxLeafBatch]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_b[q][0] = cur.planes[q];
                    src_one[q][0] = leaf_tmp[q];
                }
                fold_leaves_into_banks(dst_b, 1u, src_one, 1u, &lam);
                if (op.base == cur.min_leaf_seq || op.base == cur.max_leaf_seq) {
                    evicted_min = true;
                }
                bank_clear_lf(cur, op.lf);
            }
            if (evicted_min) {
                uint64_t new_min_lf = std::numeric_limits<uint64_t>::max();
                uint64_t new_max_lf = 0u;
                for (uint32_t w = 0u; w < leaf_words; ++w) {
                    uint64_t bits = cur.leaf_active_bits[w];
                    while (bits != 0u) {
                        const uint32_t b_idx = ctz_nonzero_u64(bits);
                        bits &= bits - 1u;
                        const uint64_t bs = cur.leaf_base_seqs[(w << 6u) + b_idx];
                        if (bs < new_min_lf) {
                            new_min_lf = bs;
                        }
                        if (bs > new_max_lf) {
                            new_max_lf = bs;
                        }
                    }
                }
                cur.min_leaf_seq = new_min_lf;
                cur.max_leaf_seq = new_max_lf;
            }
        }

        // 4. Process `add_ops` (self-batching multi-anchor `M x K` SIMD fusion across predicted
        //    future banks: mid-coset K < 12 arrivals fold ONLY into L1d-hot `cur = s1_banks[0]`,
        //    and batch into `M x 12..24` packed-L1d `matmul` on coset promotion -> zero K<12
        //    L2 write amp or 4K-aliasing!).
        if (add_cnt > 0u) {
            const uint64_t est_step = (ema_step_per_gamma >= 16u) ? ema_step_per_gamma : 160u;
            const bool allow_future_fold =
                (num_pred > 1u) && ((intact_add_cnt >= 12u) || need_rebuild);

            uint32_t bank_for_step[kMaxS1Banks]{};
            GF s4_pred[kMaxS1Banks]{};
            uint64_t pred_ws[kMaxS1Banks]{};
            bank_for_step[0] = 0u;
            s4_pred[0] = s4_gamma0;
            pred_ws[0] = win_start;
            if (allow_future_fold) {
                for (uint32_t s = 1u; s < num_pred; ++s) {
                    bank_for_step[s] = kInvalidCoord;
                    s4_pred[s] = FieldOps<GF>::eval_s(
                        kStreamCosetLogSize, FieldOps<GF>::coord_elem(pred_gammas[s]));
                    const uint64_t step_off =
                        (est_step <=
                         std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(s))
                            ? (static_cast<uint64_t>(s) * est_step)
                            : std::numeric_limits<uint64_t>::max();
                    const uint64_t pred_end_s =
                        (win_end <= std::numeric_limits<uint64_t>::max() - step_off)
                            ? (win_end + step_off)
                            : std::numeric_limits<uint64_t>::max();
                    uint64_t ws_s =
                        (pred_end_s > cfg.window_size) ? (pred_end_s - cfg.window_size) : 0u;
                    if (ws_s < win_start) {
                        ws_s = win_start;
                    }
                    pred_ws[s] = ws_s;
                }
                bool bank_used[kMaxS1Banks]{};
                bank_used[0] = true;
                for (uint32_t s = 1u; s < num_pred; ++s) {
                    for (uint32_t b = 1u; b < s1_bank_count; ++b) {
                        if (!bank_used[b] && s1_banks[b].gamma_coord == pred_gammas[s]) {
                            bank_for_step[s] = b;
                            bank_used[b] = true;
                            break;
                        }
                    }
                }
                for (uint32_t s = 1u; s < num_pred; ++s) {
                    if (bank_for_step[s] != kInvalidCoord) {
                        continue;
                    }
                    for (uint32_t b = 1u; b < s1_bank_count; ++b) {
                        if (!bank_used[b]) {
                            reset_bank(s1_banks[b], pred_gammas[s]);
                            bank_for_step[s] = b;
                            bank_used[b] = true;
                            break;
                        }
                    }
                }
            }

            // Compute target bank bitmask (up to `s1_bank_count <= 32` banks) for an intact leaf.
            auto compute_bank_mask = [&](const GlobalLeafOp& op, GF s4_u) noexcept -> uint32_t {
                uint32_t bmask = uint32_t{1u};  // bit 0 = step 0 (`cur = s1_banks[0]`)
                if (!allow_future_fold || op.mask != 0xFFFFu) {
                    return bmask;
                }
                for (uint32_t s = 1u; s < num_pred; ++s) {
                    if (op.base < pred_ws[s]) {
                        break;
                    }
                    const uint32_t bk_idx = bank_for_step[s];
                    if (bk_idx == kInvalidCoord || bk_idx >= s1_bank_count) {
                        continue;
                    }
                    const S1Bank& fb = s1_banks[bk_idx];
                    if (fb.gamma_coord != pred_gammas[s]) {
                        continue;
                    }
                    if (bank_has_lf(fb, op.lf)) {
                        continue;
                    }
                    if (fb.chunk_count > 0u && op.base >= fb.min_leaf_seq + ring_cap) {
                        continue;
                    }
                    if (FieldOps<GF>::add(s4_pred[s], s4_u) == GF{0u}) {
                        continue;
                    }
                    bmask |= uint32_t{1u} << s;
                }
                return bmask;
            };

            uint32_t idx = 0u;
            while (idx < add_cnt) {
                if (add_ops[idx].mask == 0xFFFFu) {
                    // Batch up to 24 consecutive intact leaves sharing identical `bank_mask`
                    // (exact multiple of AVX-512 `kPackJb = 12` for full packed-L1d tiles)!
                    const GF s4_u0 = FieldOps<GF>::eval_s(
                        kStreamCosetLogSize, FieldOps<GF>::source_elem(add_ops[idx].base));
                    const uint32_t bmask = compute_bank_mask(add_ops[idx], s4_u0);

                    uint32_t steps_sel[kMaxS1Banks]{};
                    uint32_t m_use = 0u;
                    {
                        uint32_t bm = bmask;
                        while (bm != 0u) {
                            const uint32_t s = ctz_nonzero_u64(static_cast<uint64_t>(bm));
                            bm &= bm - 1u;
                            steps_sel[m_use++] = s;
                        }
                    }

                    uint32_t k_batch = 0u;
                    GF s4_us[kMaxLeafBatch]{};
                    const uint8_t* src_l[4][kMaxLeafBatch]{};
                    GlobalLeafOp batch_ops[kMaxLeafBatch]{};

                    while (idx < add_cnt && k_batch < kMaxLeafBatch &&
                           add_ops[idx].mask == 0xFFFFu) {
                        const GlobalLeafOp& op = add_ops[idx];
                        const GF u_elem = FieldOps<GF>::source_elem(op.base);
                        const GF s4_u = FieldOps<GF>::eval_s(kStreamCosetLogSize, u_elem);
                        if (k_batch > 0u && compute_bank_mask(op, s4_u) != bmask) {
                            break;
                        }
                        const size_t leaf_off =
                            static_cast<size_t>(op.lf << kStreamCosetLogSize) * plane_stride;
                        if (leaf_is_ifft(op.lf)) {
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLeafIfftHits);
                        } else {
                            const PlaneSlab slab{
                                {src_planes[0] + leaf_off,
                                 src_planes[1] + leaf_off,
                                 (FieldOps<GF>::kPlanes == 4u) ? (src_planes[2] + leaf_off)
                                                               : nullptr,
                                 (FieldOps<GF>::kPlanes == 4u) ? (src_planes[3] + leaf_off)
                                                               : nullptr},
                                plane_stride};
                            FieldOps<GF>::ifft(kt, slab, kStreamCosetLogSize, u_elem, 0u, l_bytes);
                            set_leaf_ifft(op.lf);
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLeafIfftTransforms);
                        }
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            src_l[q][k_batch] = src_planes[q] + leaf_off;
                        }
                        s4_us[k_batch] = s4_u;
                        batch_ops[k_batch] = op;
                        ++k_batch;
                        ++idx;
                    }

                    GF denoms[kMaxS1Banks * kMaxLeafBatch]{};
                    GF lams[kMaxS1Banks * kMaxLeafBatch]{};
                    uint8_t* dst_b[4][kMaxS1Banks]{};
                    for (uint32_t a = 0u; a < m_use; ++a) {
                        const uint32_t s = steps_sel[a];
                        const S1Bank& bk = s1_banks[bank_for_step[s]];
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_b[q][a] = bk.planes[q];
                        }
                        const GF sg = s4_pred[s];
                        for (uint32_t k = 0u; k < k_batch; ++k) {
                            denoms[a * k_batch + k] = FieldOps<GF>::add(sg, s4_us[k]);
                        }
                    }
                    FieldOps<GF>::batch_inv(denoms, lams, static_cast<size_t>(m_use) * k_batch);
                    if (m_use > 1u) {
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagMultiAnchorFolds);
                    }
                    fold_leaves_into_banks(dst_b, m_use, src_l, k_batch, lams);
                    for (uint32_t a = 0u; a < m_use; ++a) {
                        S1Bank& bk = s1_banks[bank_for_step[steps_sel[a]]];
                        for (uint32_t k = 0u; k < k_batch; ++k) {
                            bank_set_lf(bk, batch_ops[k].lf, batch_ops[k].base, 0xFFFFu);
                        }
                    }
                } else {
                    // Damaged leaf (`pop >= 6`): fold once into L1d-hot `cur = s1_banks[0]` only!
                    const GlobalLeafOp& op = add_ops[idx++];
                    if (!ensure_leaf_tmp()) {
                        reset_bank(cur, kInvalidCoord);
                        return Status::WorkspaceTooSmall;
                    }
                    build_partial_leaf_into_tmp(op.lf, op.base, op.mask);
                    const GF s4_u = FieldOps<GF>::eval_s(
                        kStreamCosetLogSize, FieldOps<GF>::source_elem(op.base));
                    const GF lam = FieldOps<GF>::inv(FieldOps<GF>::add(s4_gamma0, s4_u));
                    uint8_t* dst_b[4][kMaxS1Banks]{};
                    const uint8_t* src_one[4][kMaxLeafBatch]{};
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        dst_b[q][0] = cur.planes[q];
                        src_one[q][0] = leaf_tmp[q];
                    }
                    fold_leaves_into_banks(dst_b, 1u, src_one, 1u, &lam);
                    bank_set_lf(cur, op.lf, op.base, op.mask);
                }
            }
        }

        // 5. Process `delta_ops` (newly arrived/recovered packets in already-folded damaged leaves
        //    of `cur`: Step 4 folds only intact `0xFFFFu` leaves into future banks, and any swapped
        //    older bank promoted later reconciles damaged leaves cleanly in Step 2).
        for (uint32_t i = 0u; i < delta_cnt; ++i) {
            const GlobalLeafOp& op = delta_ops[i];
            if (!ensure_leaf_tmp()) {
                reset_bank(cur, kInvalidCoord);
                return Status::WorkspaceTooSmall;
            }
            build_partial_leaf_into_tmp(op.lf, op.base, op.mask);
            const GF s4_u =
                FieldOps<GF>::eval_s(kStreamCosetLogSize, FieldOps<GF>::source_elem(op.base));
            const GF d = FieldOps<GF>::add(s4_gamma0, s4_u);
            if (d != GF{0u} && bank_has_lf(cur, op.lf) && cur.leaf_base_seqs[op.lf] == op.base &&
                (cur.leaf_masks[op.lf] & op.mask) == 0u) {
                const GF lam = FieldOps<GF>::inv(d);
                uint8_t* dst_b[4][kMaxS1Banks]{};
                const uint8_t* src_one[4][kMaxLeafBatch]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_b[q][0] = cur.planes[q];
                    src_one[q][0] = leaf_tmp[q];
                }
                fold_leaves_into_banks(dst_b, 1u, src_one, 1u, &lam);
                cur.leaf_masks[op.lf] |= op.mask;
                if (cur.leaf_masks[op.lf] == 0xFFFFu) {
                    const uint64_t bit = uint64_t{1u} << (op.lf & 63u);
                    if ((cur.leaf_damaged_bits[op.lf >> 6u] & bit) != 0u) {
                        cur.leaf_damaged_bits[op.lf >> 6u] &= ~bit;
                        assert(cur.damaged_count > 0u);
                        --cur.damaged_count;
                    }
                }
            }
        }
        }  // end fold_scope (reclaims ops + leaf_tmp before Step 7 direct Cauchy!)

        // 6. Evaluate global `Q_{gamma_0}(x_elem)` straight into `target_planes`:
        //    `xbar[0] == 1` identically -> pure `xor_buf` on row 0 + `1 x 15` SIMD matmul!
        S1Bank& cur_eval = s1_banks[0];
        if (cur_eval.chunk_count > 0u) {
            GF xbar[kStreamCosetSize];
            compute_novel_basis_eval_vec<GF>(x_elem, xbar);
            uint8_t* dst_single[4][1]{};
            const uint8_t* q_ptrs[4][kStreamCosetSize - 1u]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                kt.xor_buf(target_planes[q], cur_eval.planes[q], l_bytes);
                dst_single[q][0] = target_planes[q];
                for (uint32_t j = 1u; j < kStreamCosetSize; ++j) {
                    q_ptrs[q][j - 1u] = cur_eval.planes[q] + static_cast<size_t>(j) * plane_stride;
                }
            }
            const PlaneRows dst_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_plane_rows2(dst_single[0], dst_single[1])
                    : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);
            const ConstPlaneRows src_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_const_plane_rows2(q_ptrs[0], q_ptrs[1])
                    : make_const_plane_rows4(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3]);
            run_matmul_slabs<GF>(kt,
                                 dst_rows,
                                 1u,
                                 src_rows,
                                 kStreamCosetSize - 1u,
                                 xbar + 1u,
                                 l_bytes,
                                 true,
                                 parallel_for);
        }

        // 7. Cancel tiny overhang / fresh-right-edge packets directly before bumping stats so a
        //    retryable `WorkspaceTooSmall` never leaks cancellation statistics or diag counts!
        if (direct_count > 0u) {
            const Status dst = cancel_direct_cauchy_into<GF>(
                target_planes, x_elem, direct_list, direct_count, scratch, parallel_for);
            if (!is_ok(dst)) {
                return dst;
            }
        }
        if (cur_eval.chunk_count > 0u) {
            assert(cur_eval.damaged_count <= cur_eval.chunk_count);
            stats.stage1_chunk_cancellations += (cur_eval.chunk_count - cur_eval.damaged_count);
            stats.stage2_chunk_cancellations += cur_eval.damaged_count;
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagGlobalQFoldEvals);
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 1 + Stage 2 Cancellation of All Known Packets in [win_start, win_end)
    // ------------------------------------------------------------------------

    template <typename GF>
    Status cancel_known_into_planes(uint8_t* const target_planes[4],
                                    uint64_t win_start,
                                    uint64_t win_end,
                                    uint32_t repair_coord,
                                    GF x_elem,
                                    uint32_t deg_hint,
                                    uint32_t same_coset_hint,
                                    Workspace& scratch,
                                    ParallelForFn parallel_for) noexcept {
        // [M2-PGO-4A] + `#3.3`: Tiny-packet direct L1d SIMD Cauchy fastpath (`W <= 128, L <= 64 B`):
        // skips Stage 1/2 coset-cache & scratch machinery in favor of one L1d-hot `batch_inv` +
        // `matmul_gf*` over a stack-collected known sequence list! `validate_repair_header` enforces
        // `win_end - win_start <= cfg.window_size <= 128`, so `s1_banks`/`chunk_cache` are never used.
        if (cfg.window_size <= 128u && l_bytes <= 64u) {
            assert((win_end - win_start) <= 128u);
            uint64_t tiny_seqs[128u];
            const uint32_t tiny_cnt =
                collect_known_in_range(win_start, win_end, tiny_seqs, 128u);
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagTinyDirectCauchy);
            return cancel_direct_cauchy_into<GF>(
                target_planes, x_elem, tiny_seqs, tiny_cnt, scratch, parallel_for);
        }

        const uint32_t gamma_coord = repair_coord & ~(kStreamCosetSize - 1u);
        const uint32_t slot_q = repair_coord & (kStreamCosetSize - 1u);
        const GF gamma_elem = FieldOps<GF>::coord_elem(gamma_coord);
        const KernelTable& kt = get_kernels();

        // [M2-PGO-2A] Seed-agnostic modular coset step self-learning & multi-coset prediction:
        // learns ONLY from odd field-valid anchored coset transitions so arbitrary/mismatched
        // encoder `key_seed` schedules predict accurately with zero false triggers on custom tests.
        uint32_t pred_gammas[kMaxS1Banks]{};
        pred_gammas[0] = gamma_coord;
        uint32_t num_pred = 1u;
        {
            constexpr uint32_t kAnchorBit =
                (sizeof(GF) == 4u) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
            constexpr uint32_t kCosetMask =
                (sizeof(GF) == 4u) ? (kStreamGf32CosetCount - 1u) : (kStreamGf16CosetCount - 1u);
            if (gamma_coord >= kAnchorBit && gamma_coord < (kAnchorBit << 1u)) {
                const uint32_t cur_slot = (gamma_coord ^ kAnchorBit) >> kStreamCosetLogSize;
                if (last_anchored_gamma != kInvalidCoord && gamma_coord != last_anchored_gamma) {
                    // Ignore out-of-order regressing repairs (`win_end < last_gamma_win_end`)
                    // so late packets from older cosets never corrupt learned step or EMA!
                    if (win_end >= last_gamma_win_end) {
                        const uint32_t prev_slot =
                            (last_anchored_gamma ^ kAnchorBit) >> kStreamCosetLogSize;
                        const uint32_t delta = (cur_slot - prev_slot) & kCosetMask;
                        uint32_t skipped_cosets = 1u;
                        if ((learned_coset_step & 1u) != 0u) {
                            if (delta == learned_coset_step) {
                                coset_step_confirmed = true;
                            } else if (coset_step_confirmed || ((delta & 1u) == 0u)) {
                                for (uint32_t k = 2u; k <= 8u; ++k) {
                                    if (((k * learned_coset_step) & kCosetMask) == delta) {
                                        skipped_cosets = k;
                                        break;
                                    }
                                }
                            }
                        }
                        if (skipped_cosets == 1u && (delta & 1u) != 0u) {
                            if (delta != learned_coset_step) {
                                coset_step_confirmed = false;
                            }
                            learned_coset_step = delta;
                        }
                        if (win_end > last_gamma_win_end) {
                            const uint64_t step_we =
                                (win_end - last_gamma_win_end) / skipped_cosets;
                            if (step_we >= 16u && step_we <= cfg.window_size) {
                                ema_step_per_gamma =
                                    (ema_step_per_gamma == 0u)
                                        ? static_cast<uint32_t>(step_we)
                                        : static_cast<uint32_t>(
                                              (static_cast<uint64_t>(ema_step_per_gamma) * 3u +
                                               step_we + 2u) >>
                                              2u);
                            }
                        }
                        last_gamma_win_end = win_end;
                        last_anchored_gamma = gamma_coord;
                    }
                } else if (last_anchored_gamma == kInvalidCoord) {
                    last_gamma_win_end = win_end;
                    last_anchored_gamma = gamma_coord;
                }
                if ((learned_coset_step & 1u) != 0u) {
                    // `learned_coset_step` is odd and `s1_bank_count <= 32 < 2048 <= kCosetMask+1`,
                    // so `(cur_slot + s * learned_coset_step) & kCosetMask` is provably unique!
                    for (uint32_t s = 1u; s < s1_bank_count; ++s) {
                        const uint32_t next_slot =
                            (cur_slot + s * learned_coset_step) & kCosetMask;
                        pred_gammas[num_pred++] = kAnchorBit | (next_slot << kStreamCosetLogSize);
                    }
                }
            }
        }

        // [a63-4 Item 1] Cold-Singleton Direct-Cauchy Route:
        // When a genuinely cold isolated degree-1 repair arrives (`win_len <= 1024`, single
        // repair, no populated `s1_banks` / overlapping `chunk_cache` for this coset, no
        // intersecting in-place IFFT4 leaves in `[win_start, win_end)`, and either first cold
        // singleton in this coset or dead final lane `slot_q == 15`), run one direct SIMD Cauchy
        // pass instead of building 16 coset evaluation lanes (`3.1x-4.5x` lower cold E=1 latency!).
        if (deg_hint == 1u && same_coset_hint <= 1u && (win_end - win_start) <= 1024u &&
            (cold_direct_gamma != gamma_coord || slot_q == (kStreamCosetSize - 1u))) {
            bool warm_any = false;
            for (uint32_t b = 0u; b < s1_bank_count; ++b) {
                if (s1_banks[b].gamma_coord == gamma_coord && s1_banks[b].chunk_count > 0u) {
                    warm_any = true;
                    break;
                }
            }
            if (!warm_any) {
                for (uint32_t c = 0u; c < chunk_cache_slots; ++c) {
                    const ChunkCosetCacheSlot& cs = chunk_cache[c];
                    if (cs.gamma_coord == gamma_coord && cs.base < win_end &&
                        (cs.base + static_cast<uint64_t>(cs.chunk_g)) > win_start) {
                        warm_any = true;
                        break;
                    }
                }
            }
            if (!warm_any && leaf_ifft_count != 0u && win_start < win_end) {
                const uint64_t l_begin = win_start & ~static_cast<uint64_t>(kStreamCosetSize - 1u);
                const uint64_t l_last =
                    (win_end - 1u) & ~static_cast<uint64_t>(kStreamCosetSize - 1u);
                for (uint64_t lb = l_begin;; lb += kStreamCosetSize) {
                    const uint32_t lf =
                        static_cast<uint32_t>((lb & ring_mask) >> kStreamCosetLogSize);
                    if (leaf_is_ifft(lf)) {
                        warm_any = true;
                        break;
                    }
                    if (lb >= l_last) {
                        break;
                    }
                }
            }
            if (!warm_any) {
                Workspace::Scope cold_scope(scratch);
                uint64_t* cold_list = scratch.alloc<uint64_t>(win_end - win_start);
                if (cold_list == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
                const uint32_t cold_cnt = collect_known_in_range(
                    win_start, win_end, cold_list, static_cast<uint32_t>(win_end - win_start));
                const Status dst = cancel_direct_cauchy_into<GF>(
                    target_planes, x_elem, cold_list, cold_cnt, scratch, parallel_for);
                if (is_ok(dst)) {
                    cold_direct_gamma = gamma_coord;
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagColdSingletonDirect);
                }
                return dst;
            }
        }

        if (use_global_q_fold) {
            const bool allow_damaged_fold =
                (slot_q + 1u < kStreamCosetSize) || (same_coset_hint > 1u);
            return cancel_known_global_q_fold<GF>(target_planes,
                                                  win_start,
                                                  win_end,
                                                  gamma_coord,
                                                  x_elem,
                                                  allow_damaged_fold,
                                                  pred_gammas,
                                                  num_pred,
                                                  scratch,
                                                  parallel_for);
        }

        Workspace::Scope scope(scratch);

        uint64_t* direct_list = scratch.alloc<uint64_t>(ring_cap);
        uint64_t* new_s1_bases = scratch.alloc<uint64_t>(max_s1_chunks);
        uint64_t* add_s1_bases = scratch.alloc<uint64_t>(max_s1_chunks);
        uint64_t* rem_s1_bases = scratch.alloc<uint64_t>(max_s1_chunks);
        if (direct_list == nullptr || new_s1_bases == nullptr || add_s1_bases == nullptr ||
            rem_s1_bases == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        uint32_t direct_count = 0u;
        uint32_t new_s1_count = 0u;
        uint32_t s1_stat_exclude = 0u;

        auto process_aligned_chunk =
            [&](uint64_t base, uint32_t g_size, bool credit_s1_stats = true) noexcept {
            const uint32_t log_g = floor_log2(g_size);
            const GF base_elem = FieldOps<GF>::source_elem(base);
            const GF h = FieldOps<GF>::add(gamma_elem, base_elem);
            const bool coset_valid = (FieldOps<GF>::eval_s(log_g, h) != 0u);

            uint64_t now_mask[4]{};
            const uint32_t s_known = extract_chunk_known_mask(base, g_size, now_mask);
            if (s_known == 0u) {
                return;
            }
            const bool intact = (s_known == g_size);

            const bool eligible =
                coset_valid && (intact || (s_known * 3u > g_size));
            // R2-U6(d): Stop speculatively populating 16-row coset caches on the dead final lane
            // `slot_q == 15` (0 future lanes left, unless `same_coset_hint >= 2u` in a batch) while
            // keeping `slot_q == 14` (2 lanes left: `14` & `15`, proven faster under `#987` A/B!).
            // Existing cache entries still hit at `slot_q == 15` via `allow_populate = false`.
            const bool worth_populate =
                (same_coset_hint >= 2u) ||
                (slot_q < (kStreamCosetSize - 1u) && ((deg_hint >= 2u) || (g_size >= 32u)));

            if (eligible) {
                ChunkCosetCacheSlot* slot = lookup_or_populate_chunk_cache<GF>(
                    base, g_size, intact, now_mask, gamma_coord, worth_populate, scratch, parallel_for);
                if (slot != nullptr) {
                    const size_t row_off = static_cast<size_t>(slot_q) * plane_stride;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        kt.xor_buf(target_planes[q], slot->planes[q] + row_off, l_bytes);
                    }
                    if (intact) {
                        if (credit_s1_stats) {
                            ++stats.stage1_chunk_cancellations;
                        }
                    } else {
                        ++stats.stage2_chunk_cancellations;
                    }
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        uint64_t delta = now_mask[w] & ~slot->mask[w];
                        while (delta != 0u) {
                            const uint32_t tz = ctz_nonzero_u64(delta);
                            direct_list[direct_count++] =
                                base + static_cast<uint64_t>((w << 6u) + tz);
                            delta &= delta - 1u;
                        }
                    }
                    return;
                }
            }

            for (uint32_t w = 0u; w < 4u; ++w) {
                uint64_t present = now_mask[w];
                while (present != 0u) {
                    const uint32_t tz = ctz_nonzero_u64(present);
                    direct_list[direct_count++] = base + static_cast<uint64_t>((w << 6u) + tz);
                    present &= present - 1u;
                }
            }
        };

        auto process_overhang =
            [&](uint64_t lo, uint64_t hi, bool credit_s1_stats = true) noexcept {
            if (lo >= hi) {
                return;
            }
            const uint64_t rem_lo = lo & (kStreamMinChunkSize - 1u);
            const uint64_t pad_lo = (rem_lo == 0u) ? 0u : (kStreamMinChunkSize - rem_lo);
            if (pad_lo >= hi - lo) {
                direct_count += collect_known_in_range(lo, hi, direct_list + direct_count, ring_cap - direct_count);
                return;
            }
            const uint64_t aligned_lo = lo + pad_lo;
            if (lo < aligned_lo) {
                direct_count +=
                    collect_known_in_range(lo, aligned_lo, direct_list + direct_count, ring_cap - direct_count);
            }
            uint64_t cur = aligned_lo;
            while (hi - cur >= kStreamMinChunkSize) {
                uint32_t g = g_max >> 1u;
                if (g < kStreamMinChunkSize) {
                    g = kStreamMinChunkSize;
                }
                while (g > kStreamMinChunkSize) {
                    if ((cur & (g - 1u)) == 0u && hi - cur >= g) {
                        break;
                    }
                    g >>= 1u;
                }
                process_aligned_chunk(cur, g, credit_s1_stats);
                cur += g;
            }
            if (cur < hi) {
                direct_count += collect_known_in_range(cur, hi, direct_list + direct_count, ring_cap - direct_count);
            }
        };

        uint64_t canonical_gmax_mask[4]{};
        fill_canonical_chunk_mask(g_max, canonical_gmax_mask);

        auto are_chunk_leaves_ifft = [&](uint64_t base, uint32_t g_size) noexcept -> bool {
            const uint32_t lf0 = static_cast<uint32_t>((base & ring_mask) >> kStreamCosetLogSize);
            const uint32_t nl = g_size >> kStreamCosetLogSize;
            for (uint32_t k = 0u; k < nl; ++k) {
                if (!leaf_is_ifft(lf0 + k)) {
                    return false;
                }
            }
            return true;
        };

        const uint64_t rem_start = win_start & (g_max - 1u);
        const uint64_t pad_start = (rem_start == 0u) ? 0u : (g_max - rem_start);
        const uint64_t last_gmax = win_end & ~static_cast<uint64_t>(g_max - 1u);

        bool used_left_complement = false;
        uint64_t left_comp_base = 0u;

        if (pad_start >= win_end - win_start || (win_start + pad_start) >= last_gmax) {
            process_overhang(win_start, win_end);
        } else {
            const uint64_t first_gmax = win_start + pad_start;
            for (uint64_t base = first_gmax; base < last_gmax; base += g_max) {
                const GF base_elem = FieldOps<GF>::source_elem(base);
                const GF h = FieldOps<GF>::add(gamma_elem, base_elem);
                const bool coset_valid = (FieldOps<GF>::eval_s(log_g_max, h) != 0u);
                if (coset_valid && is_chunk_intact(base, g_max)) {
                    new_s1_bases[new_s1_count++] = base;
                } else {
                    process_aligned_chunk(base, g_max);
                }
            }
            process_overhang(last_gmax, win_end);

            // [M2-PGO-2B] Guarded Left-Overhang Complement-Folding (Safeguard 2.2):
            // When the left overhang `[win_start, first_gmax)` exceeds `g_max / 2`, fold its
            // intact retained parent block `prev_gmax = first_gmax - g_max` via `s1_banks[0]` and
            // cancel only the strictly shorter complement `[prev_gmax, win_start)` (XOR self-inverse
            // in GF(2^k)), strictly guarded against poles, cold IFFTs, and S1 stat drift!
            if (pad_start > (g_max >> 1u) && first_gmax >= g_max && new_s1_count < max_s1_chunks) {
                const uint64_t prev_gmax = first_gmax - g_max;
                if (prev_gmax >= min_retained_seq && is_chunk_intact(prev_gmax, g_max) &&
                    !coord_collides_with_window(repair_coord, prev_gmax, win_start)) {
                    const GF prev_h =
                        FieldOps<GF>::add(gamma_elem, FieldOps<GF>::source_elem(prev_gmax));
                    if (FieldOps<GF>::eval_s(log_g_max, prev_h) != 0u) {
                        bool warm_prev =
                            has_exact_chunk_cache(prev_gmax, g_max, gamma_coord) ||
                            are_chunk_leaves_ifft(prev_gmax, g_max);
                        if (!warm_prev) {
                            const uint64_t* src_bases = nullptr;
                            uint32_t src_cnt = 0u;
                            for (uint32_t b = 0u; b < s1_bank_count; ++b) {
                                if (s1_banks[b].gamma_coord == gamma_coord &&
                                    s1_banks[b].chunk_count > 0u) {
                                    src_bases = s1_banks[b].chunk_bases;
                                    src_cnt = s1_banks[b].chunk_count;
                                    break;
                                }
                            }
                            if (src_cnt > 0u &&
                                std::binary_search(src_bases, src_bases + src_cnt, prev_gmax)) {
                                // Only treat `in_s1` as warm when reconciliation of
                                // `src_bases -> {prev_gmax} U new_s1_bases` will actually stay
                                // incremental (`can_evict` for every removed base AND
                                // `cand_add + cand_rem < cand_new_cnt`), preventing cold rebuilds!
                                bool cand_inc = true;
                                uint32_t cand_add = 0u;
                                uint32_t cand_rem = 0u;
                                const uint32_t cand_new_cnt = new_s1_count + 1u;
                                uint32_t ca = 0u;
                                uint32_t cb = 0u;
                                while (ca < src_cnt && cb < cand_new_cnt) {
                                    const uint64_t nb =
                                        (cb == 0u) ? prev_gmax : new_s1_bases[cb - 1u];
                                    if (src_bases[ca] == nb) {
                                        ++ca;
                                        ++cb;
                                    } else if (src_bases[ca] < nb) {
                                        const uint64_t ob = src_bases[ca++];
                                        const bool evictable =
                                            (ob >= min_retained_seq && is_chunk_intact(ob, g_max)) ||
                                            has_exact_chunk_cache(ob, g_max, gamma_coord);
                                        if (!evictable) {
                                            cand_inc = false;
                                            break;
                                        }
                                        ++cand_rem;
                                    } else {
                                        ++cand_add;
                                        ++cb;
                                    }
                                }
                                while (cand_inc && ca < src_cnt) {
                                    const uint64_t ob = src_bases[ca++];
                                    const bool evictable =
                                        (ob >= min_retained_seq && is_chunk_intact(ob, g_max)) ||
                                        has_exact_chunk_cache(ob, g_max, gamma_coord);
                                    if (!evictable) {
                                        cand_inc = false;
                                        break;
                                    }
                                    ++cand_rem;
                                }
                                if (cand_inc) {
                                    cand_add += (cand_new_cnt - cb);
                                    if ((cand_add + cand_rem) < cand_new_cnt) {
                                        warm_prev = true;
                                    }
                                }
                            }
                        }
                        if (warm_prev) {
                            // Insert `prev_gmax` at index 0 so `new_s1_bases` stays strictly ascending!
                            for (uint32_t mv = new_s1_count; mv > 0u; --mv) {
                                new_s1_bases[mv] = new_s1_bases[mv - 1u];
                            }
                            new_s1_bases[0] = prev_gmax;
                            ++new_s1_count;
                            s1_stat_exclude = 1u;
                            used_left_complement = true;
                            left_comp_base = prev_gmax;
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLeftComplementFold);
                        }
                    }
                }
            }
            if (!used_left_complement) {
                process_overhang(win_start, first_gmax);
            }
        }

        if (new_s1_count > 0u) {
            Workspace::Scope s1_scope(scratch);
            // [a63-4 Item 3] O(1) bank promotion from any pre-folded `s1_banks[1..]` on coset transition!
            if (s1_banks[0].gamma_coord != gamma_coord) {
                for (uint32_t b = 1u; b < s1_bank_count; ++b) {
                    if (s1_banks[b].gamma_coord == gamma_coord && s1_banks[b].chunk_count > 0u) {
                        std::swap(s1_banks[0], s1_banks[b]);
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagNextS1Promoted);
                        break;
                    }
                }
            }

            // Two-pass assignment of future banks `s1_banks[1..s1_bank_count-1]` to
            // `pred_gammas[1..num_pred-1]` preserving every live pre-folded future bank!
            uint32_t bank_for_step[kMaxS1Banks]{};
            for (uint32_t s = 0u; s < kMaxS1Banks; ++s) {
                bank_for_step[s] = kInvalidCoord;
            }
            bank_for_step[0] = 0u;
            if (num_pred > 1u) {
                bool bank_used[kMaxS1Banks]{};
                bank_used[0] = true;
                for (uint32_t s = 1u; s < num_pred; ++s) {
                    for (uint32_t b = 1u; b < s1_bank_count; ++b) {
                        if (!bank_used[b] && s1_banks[b].gamma_coord == pred_gammas[s]) {
                            bank_for_step[s] = b;
                            bank_used[b] = true;
                            break;
                        }
                    }
                }
                for (uint32_t s = 1u; s < num_pred; ++s) {
                    if (bank_for_step[s] != kInvalidCoord) {
                        continue;
                    }
                    for (uint32_t b = 1u; b < s1_bank_count; ++b) {
                        if (!bank_used[b]) {
                            s1_banks[b].gamma_coord = pred_gammas[s];
                            s1_banks[b].chunk_count = 0u;
                            bank_for_step[s] = b;
                            bank_used[b] = true;
                            break;
                        }
                    }
                }
            }

            S1Bank& s1_cur = s1_banks[0];
            bool can_incremental = (s1_cur.gamma_coord == gamma_coord);
            uint32_t add_count = 0u;
            uint32_t rem_count = 0u;
            if (can_incremental) {
                auto can_evict_s1_base = [&](uint64_t base) noexcept -> bool {
                    if (base >= min_retained_seq && is_chunk_intact(base, g_max)) {
                        return true;
                    }
                    return has_exact_chunk_cache(base, g_max, gamma_coord);
                };
                uint32_t a = 0u;
                uint32_t b = 0u;
                while (a < s1_cur.chunk_count && b < new_s1_count) {
                    if (s1_cur.chunk_bases[a] == new_s1_bases[b]) {
                        ++a;
                        ++b;
                    } else if (s1_cur.chunk_bases[a] < new_s1_bases[b]) {
                        if (!can_evict_s1_base(s1_cur.chunk_bases[a])) {
                            can_incremental = false;
                            break;
                        }
                        rem_s1_bases[rem_count++] = s1_cur.chunk_bases[a++];
                    } else {
                        add_s1_bases[add_count++] = new_s1_bases[b++];
                    }
                }
                while (can_incremental && a < s1_cur.chunk_count) {
                    if (!can_evict_s1_base(s1_cur.chunk_bases[a])) {
                        can_incremental = false;
                        break;
                    }
                    rem_s1_bases[rem_count++] = s1_cur.chunk_bases[a++];
                }
                while (can_incremental && b < new_s1_count) {
                    add_s1_bases[add_count++] = new_s1_bases[b++];
                }
                if (can_incremental && (add_count + rem_count) >= new_s1_count) {
                    can_incremental = false;
                }
            }

            const size_t coset_plane_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;

            auto copy_coset_into_bank = [&](S1Bank& dst_b, uint8_t* const src_p[4]) noexcept {
                if (l_bytes == plane_stride) {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        std::memcpy(dst_b.planes[q], src_p[q], coset_plane_bytes);
                    }
                } else {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        for (uint32_t row = 0u; row < kStreamCosetSize; ++row) {
                            const size_t off = static_cast<size_t>(row) * plane_stride;
                            std::memcpy(dst_b.planes[q] + off, src_p[q] + off, l_bytes);
                        }
                    }
                }
            };

            auto xor_coset_into_bank = [&](S1Bank& dst_b, uint8_t* const src_p[4]) noexcept {
                if (l_bytes == plane_stride) {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        kt.xor_buf(dst_b.planes[q], src_p[q], coset_plane_bytes);
                    }
                } else {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        for (uint32_t row = 0u; row < kStreamCosetSize; ++row) {
                            const size_t off = static_cast<size_t>(row) * plane_stride;
                            kt.xor_buf(dst_b.planes[q] + off, src_p[q] + off, l_bytes);
                        }
                    }
                }
            };

            uint8_t* tmp_eval_p[kMaxChunkS1Banks][4]{};
            auto ensure_tmp_eval = [&](uint32_t slot_idx) noexcept -> bool {
                if (tmp_eval_p[slot_idx][0] != nullptr) {
                    return true;
                }
                uint8_t* p[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    p[q] = scratch.alloc<uint8_t>(coset_plane_bytes, kWorkspaceAlignment);
                    if (p[q] == nullptr) {
                        return false;
                    }
                }
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    tmp_eval_p[slot_idx][q] = p[q];
                }
                return true;
            };

            const uint64_t raw_step_unit =
                (ring_cap >= (static_cast<uint64_t>(cfg.window_size) * 2u))
                    ? static_cast<uint64_t>(g_max >> 1u)
                    : static_cast<uint64_t>(g_max);
            const uint64_t fuse_step_unit = (raw_step_unit < 128u) ? 128u : raw_step_unit;

            auto calc_future_steps = [&](uint64_t base) noexcept -> uint32_t {
                if (num_pred <= 1u || (used_left_complement && base == left_comp_base)) {
                    return 0u;
                }
                const uint64_t margin = (base >= win_start) ? (base - win_start) : 0u;
                uint32_t steps = 0u;
                for (uint32_t s = 1u; s < num_pred; ++s) {
                    if (margin >= static_cast<uint64_t>(s) * fuse_step_unit) {
                        steps = s;
                    } else {
                        break;
                    }
                }
                return steps;
            };

            auto apply_s1_chunk = [&](uint64_t base,
                                      bool allow_pop,
                                      bool is_copy,
                                      uint32_t max_future_steps) noexcept -> bool {
                ChunkCosetCacheSlot* hit = lookup_or_populate_chunk_cache<GF>(
                    base,
                    g_max,
                    true,
                    canonical_gmax_mask,
                    gamma_coord,
                    /*allow_populate=*/false,
                    scratch,
                    parallel_for,
                    /*require_exact_mask=*/true);
                if (hit != nullptr) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagS1CacheHits);
                    assert(is_exact_full_chunk_mask(hit->mask, g_max));
                    if (is_copy) {
                        copy_coset_into_bank(s1_cur, hit->planes);
                    } else {
                        xor_coset_into_bank(s1_cur, hit->planes);
                    }
                    return true;
                }

                ChunkCosetCacheSlot* pop_slot = nullptr;
                if (allow_pop) {
                    pop_slot = reserve_chunk_cache_slot(
                        base, g_max, gamma_coord, /*allow_evict_same_coset=*/false);
                }

                uint32_t gammas[kMaxChunkS1Banks]{};
                uint8_t* out_arr[kMaxChunkS1Banks][4]{};
                uint32_t fut_bank[kMaxChunkS1Banks]{};
                bool fut_xor[kMaxChunkS1Banks]{};
                gammas[0] = gamma_coord;
                if (pop_slot != nullptr) {
                    pop_slot->gamma_coord = kInvalidCoord;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        out_arr[0][q] = pop_slot->planes[q];
                    }
                } else if (is_copy) {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        out_arr[0][q] = s1_cur.planes[q];
                    }
                } else {
                    if (!ensure_tmp_eval(0u)) {
                        return false;
                    }
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        out_arr[0][q] = tmp_eval_p[0][q];
                    }
                }

                uint32_t m_cnt = 1u;
                if (max_future_steps > 0u) {
                    const GF base_elem = FieldOps<GF>::source_elem(base);
                    for (uint32_t s = 1u; s < num_pred && s <= max_future_steps; ++s) {
                        const uint32_t bk = bank_for_step[s];
                        if (bk == kInvalidCoord || bk >= s1_bank_count) {
                            continue;
                        }
                        S1Bank& fb = s1_banks[bk];
                        if (fb.gamma_coord != pred_gammas[s] || fb.chunk_count >= max_s1_chunks) {
                            continue;
                        }
                        if (std::binary_search(
                                fb.chunk_bases, fb.chunk_bases + fb.chunk_count, base)) {
                            continue;
                        }
                        const GF fh = FieldOps<GF>::add(
                            FieldOps<GF>::coord_elem(pred_gammas[s]), base_elem);
                        if (FieldOps<GF>::eval_s(log_g_max, fh) == 0u) {
                            continue;
                        }
                        if (fb.chunk_count == 0u) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                out_arr[m_cnt][q] = fb.planes[q];
                            }
                            fut_xor[m_cnt] = false;
                        } else {
                            if (!ensure_tmp_eval(m_cnt)) {
                                break;
                            }
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                out_arr[m_cnt][q] = tmp_eval_p[m_cnt][q];
                            }
                            fut_xor[m_cnt] = true;
                        }
                        gammas[m_cnt] = pred_gammas[s];
                        fut_bank[m_cnt] = bk;
                        ++m_cnt;
                    }
                }

                if (!eval_chunk_multi_coset_into<GF>(base,
                                                     g_max,
                                                     true,
                                                     canonical_gmax_mask,
                                                     gammas,
                                                     out_arr,
                                                     m_cnt,
                                                     scratch,
                                                     parallel_for,
                                                     nullptr)) {
                    return false;
                }

                if (pop_slot != nullptr) {
                    pop_slot->base = base;
                    pop_slot->chunk_g = g_max;
                    pop_slot->gamma_coord = gamma_coord;
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        pop_slot->mask[w] = canonical_gmax_mask[w];
                    }
                    pop_slot->lru_tick = ++cache_tick;
                    if (is_copy) {
                        copy_coset_into_bank(s1_cur, pop_slot->planes);
                    } else {
                        xor_coset_into_bank(s1_cur, pop_slot->planes);
                    }
                } else if (!is_copy) {
                    xor_coset_into_bank(s1_cur, tmp_eval_p[0]);
                }

                for (uint32_t a = 1u; a < m_cnt; ++a) {
                    S1Bank& fb = s1_banks[fut_bank[a]];
                    if (fut_xor[a]) {
                        xor_coset_into_bank(fb, tmp_eval_p[a]);
                    }
                    uint64_t* ins =
                        std::lower_bound(fb.chunk_bases, fb.chunk_bases + fb.chunk_count, base);
                    const uint32_t ins_pos = static_cast<uint32_t>(ins - fb.chunk_bases);
                    for (uint32_t mv = fb.chunk_count; mv > ins_pos; --mv) {
                        fb.chunk_bases[mv] = fb.chunk_bases[mv - 1u];
                    }
                    fb.chunk_bases[ins_pos] = base;
                    ++fb.chunk_count;
                }
                return true;
            };

            const bool coset_has_future =
                (same_coset_hint >= 2u) || (slot_q < (kStreamCosetSize - 1u));
            const uint32_t half_cache = chunk_cache_slots >> 1u;

            if (!can_incremental) {
                s1_cur.gamma_coord = gamma_coord;
                s1_cur.chunk_count = 0u;
                const uint32_t cache_cap =
                    !coset_has_future
                        ? 0u
                        : ((new_s1_count <= half_cache)
                               ? new_s1_count
                               : ((chunk_cache_slots >= 8u && plane_stride <= 8192u) ? 2u : 1u));
                // Iterate in reverse (`new_s1_count - 1` down to `0`) so `new_s1_bases[0]`
                // (next to exit on the left) is always MRU in `chunk_cache`!
                for (uint32_t rev = new_s1_count; rev-- > 0u;) {
                    const uint64_t b = new_s1_bases[rev];
                    const bool pop_here = (rev < cache_cap);
                    const bool is_first = (rev == new_s1_count - 1u);
                    if (!apply_s1_chunk(b, pop_here, is_first, calc_future_steps(b))) {
                        s1_cur.gamma_coord = kInvalidCoord;
                        s1_cur.chunk_count = 0u;
                        return Status::WorkspaceTooSmall;
                    }
                }
                std::memcpy(s1_cur.chunk_bases, new_s1_bases, new_s1_count * sizeof(uint64_t));
                s1_cur.chunk_count = new_s1_count;
            } else {
                // Pass 1: Evict cache-only/expired `rem_s1_bases` first (strictly read-only hits,
                // zero risk of LRU-evicting another expired chunk before it is removed!).
                for (uint32_t i = 0u; i < rem_count; ++i) {
                    const uint64_t rb = rem_s1_bases[i];
                    if (rb < min_retained_seq || !is_chunk_intact(rb, g_max)) {
                        ChunkCosetCacheSlot* slot = lookup_or_populate_chunk_cache<GF>(
                            rb,
                            g_max,
                            true,
                            canonical_gmax_mask,
                            gamma_coord,
                            /*allow_populate=*/false,
                            scratch,
                            parallel_for,
                            /*require_exact_mask=*/true);
                        if (slot == nullptr) {
                            s1_cur.gamma_coord = kInvalidCoord;
                            s1_cur.chunk_count = 0u;
                            return Status::WorkspaceTooSmall;
                        }
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagS1CacheHits);
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagS1ExpiredCacheHits);
                        assert(is_exact_full_chunk_mask(slot->mask, g_max));
                        xor_coset_into_bank(s1_cur, slot->planes);
                    }
                }
                // Pass 2: Evict remaining intact `rem_s1_bases` (read-only cache hit or tmp_eval;
                // never pollute `chunk_cache` or future banks with a dead exiting chunk!).
                for (uint32_t i = 0u; i < rem_count; ++i) {
                    const uint64_t rb = rem_s1_bases[i];
                    if (rb >= min_retained_seq && is_chunk_intact(rb, g_max)) {
                        if (!apply_s1_chunk(rb, /*allow_pop=*/false, /*is_copy=*/false, 0u)) {
                            s1_cur.gamma_coord = kInvalidCoord;
                            s1_cur.chunk_count = 0u;
                            return Status::WorkspaceTooSmall;
                        }
                    }
                }
                // Pass 3: Add entering `add_s1_bases` (fuse entering chunks into future banks!).
                const bool pop_add = coset_has_future && (new_s1_count <= half_cache);
                for (uint32_t i = 0u; i < add_count; ++i) {
                    const uint64_t ab = add_s1_bases[i];
                    if (!apply_s1_chunk(ab, pop_add, /*is_copy=*/false, calc_future_steps(ab))) {
                        s1_cur.gamma_coord = kInvalidCoord;
                        s1_cur.chunk_count = 0u;
                        return Status::WorkspaceTooSmall;
                    }
                }
                std::memcpy(s1_cur.chunk_bases, new_s1_bases, new_s1_count * sizeof(uint64_t));
                s1_cur.chunk_count = new_s1_count;
            }

            const size_t row_off = static_cast<size_t>(slot_q) * plane_stride;
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                kt.xor_buf(target_planes[q], s1_cur.planes[q] + row_off, l_bytes);
            }
            stats.stage1_chunk_cancellations += (new_s1_count - s1_stat_exclude);
        }

        if (used_left_complement) {
            process_overhang(left_comp_base, win_start, /*credit_s1_stats=*/false);
        }

        return cancel_direct_cauchy_into<GF>(
            target_planes, x_elem, direct_list, direct_count, scratch, parallel_for);
    }

    // ------------------------------------------------------------------------
    // Online Cancellation of Newly Known Source Packet(s) from Active Equations
    //   Under `verify_wire_consistency == true`, verifies zero wire residual when
    //   any active equation hits deg == 0; under default `false`, retires directly.
    // ------------------------------------------------------------------------

    template <typename GF>
    Status cancel_single_known_from_equations(uint64_t seq,
                                              Deg1Queue& deg1_q,
                                              bool* out_touched = nullptr) noexcept {
        if (out_touched != nullptr) {
            *out_touched = false;
        }
        if (num_active == 0u) {
            return Status::Ok;
        }
        const KernelTable& kt = get_kernels();
        const GF y_seq = FieldOps<GF>::source_elem(seq);
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
        const uint8_t* src_p[4]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            src_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
        }

        Status res = Status::Ok;
        bool touched_any = false;
        uint32_t i = 0u;
        while (i < num_active) {
            const uint32_t eq_idx = active_list[i];
            Equation& e = eqs[eq_idx];
            if (seq >= e.win_start && seq < e.win_end) {
                touched_any = true;
                if (e.in_prref != 0u) {
                    invalidate_prref();
                }
                assert(e.deg > 0u);
                if (!cfg.verify_wire_consistency && e.deg == 1u) {
                    // `1B`: Trust-transport direct O(1) retirement without payload mul_add!
                    // (Safe because `ingest_source_typed` has `active_tx == nullptr`, and
                    // `cancel_wave_known_from_equations` retires full-hit rows in Pass 1
                    // strictly before logging `CancelWave`.)
                    assert(active_tx == nullptr);
                    retire_equation(eq_idx);
                    continue;
                }
                const GF x_e = static_cast<GF>(e.x_elem);
                const GF coeff = FieldOps<GF>::inv(FieldOps<GF>::add(x_e, y_seq));
                uint8_t* dst_p[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_p[q] = eq_plane_row(eq_idx, q);
                }
                FieldOps<GF>::mul_add_row(kt, dst_p, src_p, coeff, l_bytes);
                --e.deg;
                if (e.deg == 0u) {
                    if (cfg.verify_wire_consistency && !is_eq_residual_zero(eq_idx)) {
                        res = Status::InvalidArgument;
                    }
                    retire_equation(eq_idx);
                    continue;
                }
                if (e.deg == 1u) {
                    deg1_q.push(eq_idx, eqs);
                }
            }
            ++i;
        }
        if (touched_any) {
            pure_mds_valid = false;
        }
        if (out_touched != nullptr) {
            *out_touched = touched_any;
        }
        return res;
    }

    template <typename GF>
    Status cancel_batch_known_from_equations(const uint64_t* sorted_seqs,
                                             uint32_t count,
                                             Deg1Queue& deg1_q,
                                             ParallelForFn parallel_for) noexcept {
        if (count == 0u || num_active == 0u) {
            return Status::Ok;
        }
        if (count == 1u) {
            return cancel_single_known_from_equations<GF>(sorted_seqs[0], deg1_q);
        }

        const KernelTable& kt = get_kernels();
        const uint64_t batch_min = sorted_seqs[0];
        const uint64_t batch_max = sorted_seqs[count - 1u];

        // D4d: Two-pass cancellation with automatic batching (up to 16 active equations sharing
        // the same `(it_lo, it_hi)` slice -> 1 multi-row SIMD matmul instead of 16 single-row reads!).
        constexpr uint32_t kEqBatch = 16u;
        uint32_t batch_eqs[kEqBatch];
        const uint64_t* batch_lo = nullptr;
        uint32_t batch_hit = 0u;
        uint32_t batch_n = 0u;

        auto flush_eq_batch = [&]() noexcept {
            if (batch_n == 0u) {
                return;
            }
#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
            if (batch_n == kEqBatch) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagMultiBatchCancelFull);
            }
#endif
            uint8_t* dst_ptrs[4][kEqBatch]{};
            for (uint32_t b = 0u; b < batch_n; ++b) {
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_ptrs[q][b] = eq_plane_row(batch_eqs[b], q);
                }
            }
            PlaneRows dst_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                    : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

            GF batch_mat[kEqBatch * kCauchyTileSize];
            GF diffs[kCauchyTileSize];
            GF y_tile[kCauchyTileSize];
            const uint8_t* src_ptrs[4][kCauchyTileSize];

            uint32_t off = 0u;
            while (off < batch_hit) {
                const uint32_t take =
                    (batch_hit - off < kCauchyTileSize) ? (batch_hit - off) : kCauchyTileSize;
                for (uint32_t j = 0u; j < take; ++j) {
                    const uint64_t seq = batch_lo[off + j];
                    y_tile[j] = FieldOps<GF>::source_elem(seq);
                    const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                    assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        src_ptrs[q][j] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                    }
                }
                if constexpr (sizeof(GF) == 2u) {
                    const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                    for (uint32_t b = 0u; b < batch_n; ++b) {
                        const uint16_t xb = static_cast<uint16_t>(eqs[batch_eqs[b]].x_elem);
                        uint16_t* row_m = batch_mat + static_cast<size_t>(b) * take;
                        for (uint32_t j = 0u; j < take; ++j) {
                            const uint16_t d = static_cast<uint16_t>(xb ^ y_tile[j]);
                            row_m[j] = tbl.exp_table[kMod65535 - static_cast<uint32_t>(tbl.log_table[d])];
                        }
                    }
                } else {
                    for (uint32_t b = 0u; b < batch_n; ++b) {
                        const GF xb = static_cast<GF>(eqs[batch_eqs[b]].x_elem);
                        for (uint32_t j = 0u; j < take; ++j) {
                            diffs[j] = FieldOps<GF>::add(xb, y_tile[j]);
                        }
                        FieldOps<GF>::batch_inv(diffs, batch_mat + static_cast<size_t>(b) * take, take);
                    }
                }
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                run_matmul_slabs<GF>(
                    kt, dst_rows, batch_n, src_rows, take, batch_mat, l_bytes, true, parallel_for);
                off += take;
            }
            for (uint32_t b = 0u; b < batch_n; ++b) {
                Equation& eb = eqs[batch_eqs[b]];
                assert(eb.deg >= batch_hit);
                eb.deg -= batch_hit;
            }
            batch_n = 0u;
        };

        bool touched_any = false;
        for (uint32_t i = 0u; i < num_active; ++i) {
            const uint32_t eq_idx = active_list[i];
            Equation& e = eqs[eq_idx];
            if (e.win_end <= batch_min || e.win_start > batch_max) {
                continue;
            }
            const uint64_t* it_lo =
                std::lower_bound(sorted_seqs, sorted_seqs + count, e.win_start);
            const uint64_t* it_hi =
                std::lower_bound(it_lo, sorted_seqs + count, e.win_end);
            const uint32_t hit_count = static_cast<uint32_t>(it_hi - it_lo);
            if (hit_count == 0u) {
                continue;
            }
            if (e.in_prref != 0u) {
                invalidate_prref();
            }
            touched_any = true;
            if (hit_count == 1u) {
                const uint64_t seq = *it_lo;
                const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                const GF coeff = FieldOps<GF>::inv(
                    FieldOps<GF>::add(static_cast<GF>(e.x_elem), FieldOps<GF>::source_elem(seq)));
                uint8_t* dst_p[4]{};
                const uint8_t* src_p[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_p[q] = eq_plane_row(eq_idx, q);
                    src_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                }
                FieldOps<GF>::mul_add_row(kt, dst_p, src_p, coeff, l_bytes);
                assert(e.deg >= 1u);
                --e.deg;
                continue;
            }
            if (batch_n > 0u && (it_lo != batch_lo || hit_count != batch_hit || batch_n == kEqBatch)) {
                flush_eq_batch();
            }
            if (batch_n == 0u) {
                batch_lo = it_lo;
                batch_hit = hit_count;
            }
            batch_eqs[batch_n++] = eq_idx;
        }
        flush_eq_batch();

        if (!touched_any) {
            return Status::Ok;
        }
        pure_mds_valid = false;

        Status res = Status::Ok;
        uint32_t i = 0u;
        while (i < num_active) {
            const uint32_t eq_idx = active_list[i];
            Equation& e = eqs[eq_idx];
            if (e.deg == 0u) {
                if (cfg.verify_wire_consistency && !is_eq_residual_zero(eq_idx)) {
                    res = Status::InvalidArgument;
                }
                retire_equation(eq_idx);
                continue;
            }
            if (e.deg == 1u) {
                deg1_q.push(eq_idx, eqs);
            }
            ++i;
        }
        return res;
    }

    // Centralized Two-Mode Wave Cancellation (`1B` + `#1747` Catch #1):
    //   - Strict mode (`cfg.verify_wire_consistency == true`): pushes `TxOpKind::CancelWave`
    //     BEFORE full XOR + zero-residual check + retire, so reverse rollback restores
    //     `active=1, deg=0` first and then un-XORs the full wave cleanly.
    //   - Trust-transport mode (`cfg.verify_wire_consistency == false`):
    //       Pass 1: directly retires all full-hit equations (`0 < hit_count == e.deg`) with
    //               ZERO payload XOR, logging untouched `old_deg` in `TxOpKind::Retire` BEFORE
    //               `CancelWave`.
    //       Pass 2: only if partially-hit survivors (`0 < hit_count < e.deg`) remain, pushes
    //               `TxOpKind::CancelWave` AFTER Pass 1 retirements and XORs/decrements survivors.
    //     On rollback, reverse replay runs `CancelWave` while Pass-1 rows have `active == 0`
    //     (skipping unmutated rows), then restores Pass-1 rows with untouched payload & `old_deg`,
    //     so earlier waves also uncancel bit-exactly!
    template <typename GF>
    Status cancel_wave_known_from_equations(const uint64_t* sorted_seqs,
                                            uint32_t count,
                                            uint32_t wave_start,
                                            uint32_t wave_cnt,
                                            Deg1Queue& deg1_q,
                                            ParallelForFn parallel_for) noexcept {
        if (count == 0u || num_active == 0u) {
            return Status::Ok;
        }
        assert(wave_cnt == count);
        if (cfg.verify_wire_consistency) {
            if (active_tx != nullptr && wave_cnt > 0u) {
                active_tx->push(TxOp{TxOpKind::CancelWave, wave_start, wave_cnt, 0u, 0u, 0u});
            }
            return (count == 1u)
                       ? cancel_single_known_from_equations<GF>(sorted_seqs[0], deg1_q)
                       : cancel_batch_known_from_equations<GF>(
                             sorted_seqs, count, deg1_q, parallel_for);
        }

        const uint64_t batch_min = sorted_seqs[0];
        const uint64_t batch_max = sorted_seqs[count - 1u];
        bool retired_any = false;
        bool has_partial = false;
        uint32_t i = 0u;
        while (i < num_active) {
            const uint32_t eq_idx = active_list[i];
            const Equation& e = eqs[eq_idx];
            if (e.win_end <= batch_min || e.win_start > batch_max) {
                ++i;
                continue;
            }
            uint32_t hit_count = 0u;
            if (count == 1u) {
                hit_count = 1u;
            } else {
                const uint64_t* it_lo =
                    std::lower_bound(sorted_seqs, sorted_seqs + count, e.win_start);
                const uint64_t* it_hi =
                    std::lower_bound(it_lo, sorted_seqs + count, e.win_end);
                hit_count = static_cast<uint32_t>(it_hi - it_lo);
            }
            if (hit_count == 0u) {
                ++i;
                continue;
            }
            assert(hit_count <= e.deg);
            if (hit_count == e.deg) {
                if (e.in_prref != 0u) {
                    invalidate_prref();
                }
                retire_equation(eq_idx);
                retired_any = true;
                continue;
            }
            has_partial = true;
            ++i;
        }
        if (retired_any) {
            pure_mds_valid = false;
        }
        if (!has_partial) {
            return Status::Ok;
        }
        if (active_tx != nullptr && wave_cnt > 0u) {
            active_tx->push(TxOp{TxOpKind::CancelWave, wave_start, wave_cnt, 0u, 0u, 0u});
        }
        return (count == 1u)
                   ? cancel_single_known_from_equations<GF>(sorted_seqs[0], deg1_q)
                   : cancel_batch_known_from_equations<GF>(
                         sorted_seqs, count, deg1_q, parallel_for);
    }

    // Exact self-inverse XOR rollback of a cancelled wave `sorted_seqs[0..count-1]` from one
    // active equation (committed or tentative) `eq_idx` (zero scratch allocations; bit-exact!).
    template <typename GF>
    void uncancel_wave_from_eq(uint32_t eq_idx,
                               const uint64_t* sorted_seqs,
                               uint32_t count,
                               ParallelForFn parallel_for) noexcept {
        if (count == 0u) {
            return;
        }
        Equation& e = eqs[eq_idx];
        const uint64_t batch_min = sorted_seqs[0];
        const uint64_t batch_max = sorted_seqs[count - 1u];
        if (e.win_end <= batch_min || e.win_start > batch_max) {
            return;
        }
        const uint64_t* it_lo =
            std::lower_bound(sorted_seqs, sorted_seqs + count, e.win_start);
        const uint64_t* it_hi =
            std::lower_bound(it_lo, sorted_seqs + count, e.win_end);
        const uint32_t hit_count = static_cast<uint32_t>(it_hi - it_lo);
        if (hit_count == 0u) {
            return;
        }

        const KernelTable& kt = get_kernels();
        const GF x_e = static_cast<GF>(e.x_elem);
        uint8_t* dst_single[4][1]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            dst_single[q][0] = eq_plane_row(eq_idx, q);
        }

        if (hit_count == 1u) {
            const uint64_t seq = *it_lo;
            const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
            assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
            const GF coeff =
                FieldOps<GF>::inv(FieldOps<GF>::add(x_e, FieldOps<GF>::source_elem(seq)));
            uint8_t* dst_p[4]{};
            const uint8_t* src_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                dst_p[q] = dst_single[q][0];
                src_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
            }
            FieldOps<GF>::mul_add_row(kt, dst_p, src_p, coeff, l_bytes);
        } else {
            PlaneRows dst_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_plane_rows2(dst_single[0], dst_single[1])
                    : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);
            GF diffs[kCauchyTileSize];
            GF coeffs[kCauchyTileSize];
            const uint8_t* src_ptrs[4][kCauchyTileSize];

            uint32_t off = 0u;
            while (off < hit_count) {
                const uint32_t take =
                    (hit_count - off < kCauchyTileSize) ? (hit_count - off) : kCauchyTileSize;
                for (uint32_t j = 0u; j < take; ++j) {
                    const uint64_t seq = it_lo[off + j];
                    diffs[j] = FieldOps<GF>::add(x_e, FieldOps<GF>::source_elem(seq));
                    const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                    assert(!leaf_is_ifft(slot >> kStreamCosetLogSize));
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        src_ptrs[q][j] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                    }
                }
                FieldOps<GF>::batch_inv(diffs, coeffs, take);
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                run_matmul_slabs<GF>(
                    kt, dst_rows, 1u, src_rows, take, coeffs, l_bytes, true, parallel_for);
                off += take;
            }
        }
        e.deg += hit_count;
    }

    // Verify staged candidate recoveries (written in currently-UNKNOWN src_planes slots) BEFORE
    // committing known tags, retirements, stats, or notifications:
    //   1. Logical source-padding bytes in [packet_bytes, Q * L) MUST be strictly zero (always on,
    //      fail-closed regardless of `verify_wire_consistency`, P1 #7).
    //   2. Under `verify_wire_consistency == true`, every active non-marked equation (`tmp_mark == 0`)
    //      that would become degree-0 under `sorted_seqs` MUST cancel to exact zero across all planes.
    template <typename GF>
    Status verify_candidates_before_commit(const uint64_t* sorted_seqs,
                                           uint32_t count,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for) noexcept {
        if (count == 0u) {
            return Status::Ok;
        }
        if (static_cast<size_t>(q_count) * l_bytes != cfg.packet_bytes) {
            for (uint32_t s = 0u; s < count; ++s) {
                const uint32_t slot = static_cast<uint32_t>(sorted_seqs[s] & ring_mask);
                const uint8_t* ptrs[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    ptrs[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                }
                if (!is_source_padding_zero(ptrs)) {
                    return Status::InvalidArgument;
                }
            }
        }
        if (!cfg.verify_wire_consistency || num_active == 0u) {
            return Status::Ok;
        }

        const KernelTable& kt = get_kernels();
        const uint64_t batch_min = sorted_seqs[0];
        const uint64_t batch_max = sorted_seqs[count - 1u];

        Workspace::Scope verify_scope(scratch);
        uint8_t* tmp_p[4]{};
        bool tmp_allocated = false;

        for (uint32_t i = 0u; i < num_active; ++i) {
            const uint32_t eq_idx = active_list[i];
            const Equation& e = eqs[eq_idx];
            if (e.tmp_mark != 0u || e.win_end <= batch_min || e.win_start > batch_max) {
                continue;
            }
            const uint64_t* it_lo =
                std::lower_bound(sorted_seqs, sorted_seqs + count, e.win_start);
            const uint64_t* it_hi =
                std::lower_bound(it_lo, sorted_seqs + count, e.win_end);
            const uint32_t hit_count = static_cast<uint32_t>(it_hi - it_lo);
            if (hit_count == 0u || hit_count != e.deg) {
                continue;
            }

            if (!tmp_allocated) {
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    tmp_p[q] = scratch.alloc<uint8_t>(plane_stride, kWorkspaceAlignment);
                    if (tmp_p[q] == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }
                }
                tmp_allocated = true;
            }
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagVerifyOuterEqChecked);
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                std::memcpy(tmp_p[q], eq_plane_row(eq_idx, q), l_bytes);
            }

            const GF x_e = static_cast<GF>(e.x_elem);
            if (hit_count == 1u) {
                const uint64_t seq = *it_lo;
                const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                const GF coeff =
                    FieldOps<GF>::inv(FieldOps<GF>::add(x_e, FieldOps<GF>::source_elem(seq)));
                const uint8_t* src_p[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    src_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                }
                FieldOps<GF>::mul_add_row(kt, tmp_p, src_p, coeff, l_bytes);
            } else {
                uint8_t* dst_single[4][1]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_single[q][0] = tmp_p[q];
                }
                PlaneRows dst_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_plane_rows2(dst_single[0], dst_single[1])
                        : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);
                GF diffs[kCauchyTileSize];
                GF coeffs[kCauchyTileSize];
                const uint8_t* src_ptrs[4][kCauchyTileSize];

                uint32_t off = 0u;
                while (off < hit_count) {
                    const uint32_t take =
                        (hit_count - off < kCauchyTileSize) ? (hit_count - off) : kCauchyTileSize;
                    for (uint32_t j = 0u; j < take; ++j) {
                        const uint64_t seq = it_lo[off + j];
                        diffs[j] = FieldOps<GF>::add(x_e, FieldOps<GF>::source_elem(seq));
                        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            src_ptrs[q][j] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                        }
                    }
                    FieldOps<GF>::batch_inv(diffs, coeffs, take);
                    ConstPlaneRows src_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                            : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                    run_matmul_slabs<GF>(
                        kt, dst_rows, 1u, src_rows, take, coeffs, l_bytes, true, parallel_for);
                    off += take;
                }
            }

            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                if (!is_buffer_zero(tmp_p[q], l_bytes)) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagVerifyOuterEqReject);
                    return Status::InvalidArgument;
                }
            }
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3a: O(S) Degree-1 Peeling Cascade (Bounded Ring Queue)
    // ------------------------------------------------------------------------

    template <typename GF>
    Status run_deg1_peeling(Deg1Queue& deg1_q,
                            uint64_t* newly_recovered,
                            uint32_t& num_newly_recovered,
                            uint32_t newly_recovered_cap,
                            Workspace& scratch,
                            ParallelForFn parallel_for) noexcept {
        // Seed any live deg-1 equations in the current active set.
        for (uint32_t i = 0u; i < num_active; ++i) {
            const uint32_t idx = active_list[i];
            if (eqs[idx].deg == 1u) {
                deg1_q.push(idx, eqs);
            }
        }

        const KernelTable& kt = get_kernels();
        uint32_t eq_idx = 0u;
        while (deg1_q.pop(eq_idx, eqs)) {
            if (eqs[eq_idx].active == 0u || eqs[eq_idx].deg != 1u) {
                continue;
            }
            const uint64_t win_start = eqs[eq_idx].win_start;
            const uint64_t win_end = eqs[eq_idx].win_end;
            const GF x_e = static_cast<GF>(eqs[eq_idx].x_elem);
            const uint64_t u_seq = find_first_unknown(win_start, win_end);
            if (u_seq >= win_end) {
                if (cfg.verify_wire_consistency && !is_eq_residual_zero(eq_idx)) {
                    if (active_tx == nullptr && eqs[eq_idx].tentative == 0u) {
                        retire_equation(eq_idx);
                    }
                    deg1_q.clear(eqs);
                    return Status::InvalidArgument;
                }
                retire_equation(eq_idx);
                continue;
            }

            const GF scale = FieldOps<GF>::add(x_e, FieldOps<GF>::source_elem(u_seq));
            const uint32_t dst_slot = static_cast<uint32_t>(u_seq & ring_mask);
            if (!backup_evicted_slot_if_needed(dst_slot)) {
                deg1_q.clear(eqs);
                return Status::CapacityExceeded;
            }
            uint8_t* dst_p[4]{};
            const uint8_t* src_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                dst_p[q] = src_planes[q] + static_cast<size_t>(dst_slot) * plane_stride;
                src_p[q] = eq_plane_row(eq_idx, q);
            }
            FieldOps<GF>::scale_row(kt, dst_p, src_p, scale, l_bytes);

            // BUG-04 (`bug_hunt_B2` [B2-02]): When a committed degree-1 equation independently
            // produces nonzero logical source padding outside a reversible repair transaction,
            // retire that provably invalid equation before returning `InvalidArgument` so it
            // can never permanently wedge future horizon advances or Stage 3 drains!
            // Inside a reversible repair transaction (`active_tx != nullptr`), preserve full
            // atomic rollback; multi-equation disagreements stay separated in `verify_candidates`.
            if (static_cast<size_t>(q_count) * l_bytes != cfg.packet_bytes &&
                !is_source_padding_zero(dst_p)) {
                if (active_tx == nullptr && eqs[eq_idx].tentative == 0u) {
                    retire_equation(eq_idx);
                }
                deg1_q.clear(eqs);
                return Status::InvalidArgument;
            }

            // Stage & verify padding + every covering deg-1 equation BEFORE committing!
            eqs[eq_idx].tmp_mark = 1u;
            const Status vst =
                verify_candidates_before_commit<GF>(&u_seq, 1u, scratch, parallel_for);
            eqs[eq_idx].tmp_mark = 0u;
            if (!is_ok(vst)) {
                if (vst == Status::InvalidArgument) {
                    retire_committed_component_touching(u_seq, u_seq + 1u);
                }
                deg1_q.clear(eqs);
                return vst;
            }

            mark_slot_known(u_seq);
            retire_equation(eq_idx);

            ++stats.stage3_deg1_peels;
            ++stats.packets_recovered;
            const uint32_t wave_start = num_newly_recovered;
            assert(num_newly_recovered < newly_recovered_cap);
            if (num_newly_recovered < newly_recovered_cap) {
                newly_recovered[num_newly_recovered++] = u_seq;
            }
            const uint32_t wave_cnt = num_newly_recovered - wave_start;
            const Status cst = cancel_wave_known_from_equations<GF>(
                &u_seq, 1u, wave_start, wave_cnt, deg1_q, parallel_for);
            if (!is_ok(cst)) {
                deg1_q.clear(eqs);
                return cst;
            }
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3b: Closed Dense Unmasked Cauchy Burst Solver
    //   - Rank #3 Fast-A (E >= 32, disjoint V_4-cosets, occupancy-gated):
    //     Two-sided V_4-coset 16x compressed Cauchy apply:
    //       num_y_tiles * K_x shifted 16-pt IFFTs -> K_y x K_x Cauchy matmul
    //       (16x fewer MACs, 256x fewer inversions for K_y <= 64) -> K_y shifted
    //       16-pt FFTs, with full-coset s_4-compressed weights (>100x faster) &
    //       scale absorption!
    //   - Direct fallback (E < 32, scattered cosets, or custom shared V_4-coset):
    //     O(E^2) / O(E log^2 E) weights + 64x64 tiled SIMD matmul_gf{16,32}.
    // ------------------------------------------------------------------------

    template <typename GF>
    Status solve_dense_cauchy_block(const uint64_t* u_seqs,
                                    const uint32_t* chosen_eqs,
                                    uint32_t E,
                                    Workspace& scratch,
                                    ParallelForFn parallel_for) noexcept {
        if (active_ev_tx != nullptr && active_ev_tx->active) {
            for (uint32_t b = 0u; b < E; ++b) {
                if (!backup_evicted_slot_if_needed(static_cast<uint32_t>(u_seqs[b] & ring_mask))) {
                    return Status::CapacityExceeded;
                }
            }
        }
        Workspace::Scope scope(scratch);
        const KernelTable& kt = get_kernels();

        // Helper: compute exact O(n^2) or O(n log^2 n) Cauchy inverse row/col scales.
        // D5: For GF16, ALWAYS route to `#278` symmetric Z_{65535} log-domain weights (n <= 1024)
        // or subproduct tree (n > 1024); for GF32 n <= 64 use hoisted gf32_mul_log_with_tables!
        auto compute_weights_pair = [&](const GF* ys,
                                        const GF* xs,
                                        uint32_t n,
                                        const GF*& out_rs,
                                        const GF*& out_cs) noexcept -> Status {
            if constexpr (sizeof(GF) == 4u) {
                if (n <= kCauchySmallMax) {
                    GF* rs = scratch.alloc<GF>(n);
                    GF* cs = scratch.alloc<GF>(n);
                    GF* denoms = scratch.alloc<GF>(static_cast<size_t>(n) * 2u);
                    GF* inv_denoms = scratch.alloc<GF>(static_cast<size_t>(n) * 2u);
                    if (rs == nullptr || cs == nullptr || denoms == nullptr || inv_denoms == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }
                    const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                    for (uint32_t b = 0u; b < n; ++b) {
                        uint32_t num = 1u;
                        uint32_t den = 1u;
                        const uint32_t yb = ys[b];
                        for (uint32_t a = 0u; a < n; ++a) {
                            num = gf32_mul_log_with_tables(num, yb ^ xs[a], tbl);
                            if (a != b) {
                                den = gf32_mul_log_with_tables(den, yb ^ ys[a], tbl);
                            }
                        }
                        rs[b] = num;
                        denoms[b] = den;
                    }
                    for (uint32_t a = 0u; a < n; ++a) {
                        uint32_t num = 1u;
                        uint32_t den = 1u;
                        const uint32_t xa = xs[a];
                        for (uint32_t b = 0u; b < n; ++b) {
                            num = gf32_mul_log_with_tables(num, xa ^ ys[b], tbl);
                            if (b != a) {
                                den = gf32_mul_log_with_tables(den, xa ^ xs[b], tbl);
                            }
                        }
                        cs[a] = num;
                        denoms[n + a] = den;
                    }
                    FieldOps<GF>::batch_inv(denoms, inv_denoms, static_cast<size_t>(n) * 2u);
                    for (uint32_t i = 0u; i < n; ++i) {
                        rs[i] = gf32_mul_log_with_tables(rs[i], inv_denoms[i], tbl);
                        cs[i] = gf32_mul_log_with_tables(cs[i], inv_denoms[n + i], tbl);
                    }
                    out_rs = rs;
                    out_cs = cs;
                    return Status::Ok;
                }
            }
            poly::CauchyBurstWeights<GF> w{};
            if (!FieldOps<GF>::compute_cauchy_weights(ys, xs, n, w, scratch)) {
                return Status::WorkspaceTooSmall;
            }
            out_rs = w.row_scale;
            out_cs = w.col_scale;
            return Status::Ok;
        };

        // Rank #3 + D5 + Wave D `4B.1`: Adaptive Two-Sided V_b-Coset Compressed Cauchy Apply
        // (b in [4, 14] with dynamic <= 1 MiB L2 slab narrowing + pure-XOR removable-singularity
        // F'_u(y) for shared cosets + GF32 s_4-quotient SparsePayloadTree for strided large bursts).
        if (E >= 32u) {
            Workspace::Scope fast_scope(scratch);
            uint32_t* y_order = scratch.alloc<uint32_t>(E);
            uint32_t* x_order = scratch.alloc<uint32_t>(E);
            CosetGroup* y_groups = scratch.alloc<CosetGroup>(E);
            CosetGroup* x_groups = scratch.alloc<CosetGroup>(E);
            if (y_order == nullptr || x_order == nullptr ||
                y_groups == nullptr || x_groups == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t i = 0u; i < E; ++i) {
                y_order[i] = i;
                x_order[i] = i;
            }
            std::sort(y_order, y_order + E, [&](uint32_t a, uint32_t b) noexcept {
                return static_cast<uint32_t>(u_seqs[a] & kStreamSourceCoordMask) <
                       static_cast<uint32_t>(u_seqs[b] & kStreamSourceCoordMask);
            });
            std::sort(x_order, x_order + E, [&](uint32_t a, uint32_t b) noexcept {
                return eqs[chosen_eqs[a]].repair_coord < eqs[chosen_eqs[b]].repair_coord;
            });

            auto build_groups_for_dim = [&](uint32_t b_dim,
                                            uint32_t& out_Ky,
                                            uint32_t& out_Kx,
                                            bool& out_all_y_full,
                                            bool& out_all_x_full,
                                            uint32_t& out_num_shared) noexcept {
                const uint32_t coset_P = uint32_t{1u} << b_dim;
                const uint32_t base_mask = ~(coset_P - 1u);
                out_Ky = 0u;
                out_all_y_full = true;
                for (uint32_t i = 0u; i < E;) {
                    const uint32_t base =
                        static_cast<uint32_t>(u_seqs[y_order[i]] & kStreamSourceCoordMask) &
                        base_mask;
                    uint32_t j = i + 1u;
                    while (j < E &&
                           (static_cast<uint32_t>(u_seqs[y_order[j]] & kStreamSourceCoordMask) &
                            base_mask) == base) {
                        ++j;
                    }
                    const uint32_t cnt = j - i;
                    if (cnt != coset_P) {
                        out_all_y_full = false;
                    }
                    const GF sh = FieldOps<GF>::coord_elem(base);
                    const GF sb = FieldOps<GF>::eval_s(b_dim, sh);
                    y_groups[out_Ky++] = CosetGroup{
                        base, i, cnt, static_cast<uint32_t>(sh), static_cast<uint32_t>(sb)};
                    i = j;
                }
                out_Kx = 0u;
                out_all_x_full = true;
                for (uint32_t i = 0u; i < E;) {
                    const uint32_t base = eqs[chosen_eqs[x_order[i]]].repair_coord & base_mask;
                    uint32_t j = i + 1u;
                    while (j < E &&
                           (eqs[chosen_eqs[x_order[j]]].repair_coord & base_mask) == base) {
                        ++j;
                    }
                    const uint32_t cnt = j - i;
                    if (cnt != coset_P) {
                        out_all_x_full = false;
                    }
                    const GF sh = FieldOps<GF>::coord_elem(base);
                    const GF sb = FieldOps<GF>::eval_s(b_dim, sh);
                    x_groups[out_Kx++] = CosetGroup{
                        base, i, cnt, static_cast<uint32_t>(sh), static_cast<uint32_t>(sb)};
                    i = j;
                }
                out_num_shared = 0u;
                uint32_t ci = 0u;
                uint32_t mi = 0u;
                while (ci < out_Ky && mi < out_Kx) {
                    if (y_groups[ci].base_coord == x_groups[mi].base_coord) {
                        ++out_num_shared;
                        ++ci;
                        ++mi;
                    } else if (y_groups[ci].base_coord < x_groups[mi].base_coord) {
                        ++ci;
                    } else {
                        ++mi;
                    }
                }
            };

            uint32_t K_y = 0u;
            uint32_t K_x = 0u;
            bool all_y_full = true;
            bool all_x_full = true;
            uint32_t num_shared = 0u;
            build_groups_for_dim(kStreamCosetLogSize, K_y, K_x, all_y_full, all_x_full, num_shared);

            const uint32_t K_y4 = K_y;
            const uint32_t K_x4 = K_x;
            const uint32_t num_shared4 = num_shared;
            const bool full_both_4 = all_x_full && all_y_full && (num_shared4 == 0u);
            const uint64_t num_y_tiles_4 =
                (static_cast<uint64_t>(K_y4) + kCauchyTileSize - 1u) / kCauchyTileSize;
            const uint64_t x_passes_4 = (K_x4 <= kCauchyTileSize) ? 1ull : num_y_tiles_4;
            const uint64_t comp_ops_4 =
                16ull * static_cast<uint64_t>(K_x4) * static_cast<uint64_t>(K_y4) +
                64ull * (x_passes_4 * static_cast<uint64_t>(K_x4) + static_cast<uint64_t>(K_y4)) +
                static_cast<uint64_t>(num_shared4) * 32ull +
                (full_both_4 ? 0ull : (x_passes_4 + 1ull) * static_cast<uint64_t>(E));

            // Select optimal adaptive subspace dimension `b_dim in [4, 14]` for `E >= 512`,
            // enforcing Carbon's `<= 1 MiB` L2/RAM slab-narrowing guardrail (`+0 B` scratch!)
            // and accounting for the AVX-512 64B vector-width cliff when slabs narrow < 64B.
            uint32_t best_b = kStreamCosetLogSize;
            uint64_t best_ops = comp_ops_4;
            size_t best_slab_w = 0u;
            uint32_t best_tile_m = (K_x4 < kCauchyTileSize) ? K_x4 : kCauchyTileSize;
            uint32_t best_tile_c = (K_y4 < kCauchyTileSize) ? K_y4 : kCauchyTileSize;

            if (E >= 512u) {
                constexpr uint32_t kMaxB = (sizeof(GF) == 2u) ? 14u : 13u;
                const uint32_t b_hi = (floor_log2(E) + 1u < kMaxB) ? (floor_log2(E) + 1u) : kMaxB;
                // Reserve metadata, optional `cached_tiles`, and persistent weight outputs before checking fit.
                const size_t tile_mat_res =
                    static_cast<size_t>(kCauchyTileSize) * kCauchyTileSize * sizeof(GF) *
                        ((sizeof(GF) == 4u) ? 3u : 1u) +
                    static_cast<size_t>(16384u) * sizeof(GF) +
                    static_cast<size_t>(E) * sizeof(GF) * 8u + 8192u;
                const size_t avail_buf =
                    (scratch.remaining() > tile_mat_res) ? (scratch.remaining() - tile_mat_res) : 0u;
                constexpr size_t kAdaptiveTotalCap = size_t{1u} << 20u;  // 1 MiB L2 guardrail
                const size_t total_buf_cap =
                    (avail_buf < kAdaptiveTotalCap) ? avail_buf : kAdaptiveTotalCap;
                const size_t per_plane_cap = total_buf_cap / (static_cast<size_t>(2u) * FieldOps<GF>::kPlanes);

                for (uint32_t cand_b = 5u; cand_b <= b_hi; ++cand_b) {
                    const uint32_t P = uint32_t{1u} << cand_b;
                    const uint32_t bmask = ~(P - 1u);
                    // Count occupied V_b-cosets directly by merging sorted V_4 groups in O(K_y4 + K_x4).
                    uint32_t ky_b = 0u;
                    bool fy_b = true;
                    uint32_t prev_base = kInvalidCoord;
                    uint32_t run_cnt = 0u;
                    for (uint32_t c = 0u; c < K_y4; ++c) {
                        const uint32_t cb = y_groups[c].base_coord & bmask;
                        if (cb != prev_base) {
                            if (ky_b > 0u && run_cnt != P) fy_b = false;
                            prev_base = cb;
                            run_cnt = y_groups[c].count;
                            ++ky_b;
                        } else {
                            run_cnt += y_groups[c].count;
                        }
                    }
                    if (ky_b > 0u && run_cnt != P) fy_b = false;

                    uint32_t kx_b = 0u;
                    bool fx_b = true;
                    prev_base = kInvalidCoord;
                    run_cnt = 0u;
                    for (uint32_t m = 0u; m < K_x4; ++m) {
                        const uint32_t mb = x_groups[m].base_coord & bmask;
                        if (mb != prev_base) {
                            if (kx_b > 0u && run_cnt != P) fx_b = false;
                            prev_base = mb;
                            run_cnt = x_groups[m].count;
                            ++kx_b;
                        } else {
                            run_cnt += x_groups[m].count;
                        }
                    }
                    if (kx_b > 0u && run_cnt != P) fx_b = false;

                    uint32_t sh_b = 0u;
                    {
                        uint32_t ci = 0u;
                        uint32_t mi = 0u;
                        while (ci < K_y4 && mi < K_x4) {
                            const uint32_t cb = y_groups[ci].base_coord & bmask;
                            const uint32_t mb = x_groups[mi].base_coord & bmask;
                            if (cb == mb) {
                                ++sh_b;
                                while (ci < K_y4 && (y_groups[ci].base_coord & bmask) == cb) ++ci;
                                while (mi < K_x4 && (x_groups[mi].base_coord & bmask) == mb) ++mi;
                            } else if (cb < mb) {
                                while (ci < K_y4 && (y_groups[ci].base_coord & bmask) == cb) ++ci;
                            } else {
                                while (mi < K_x4 && (x_groups[mi].base_coord & bmask) == mb) ++mi;
                            }
                        }
                    }

                    // Dynamic slab narrowing (`slab_B <= 512 KiB / 2^b`, total c_buf+u_buf <= 1 MiB).
                    size_t sw = (P <= 64u) ? 256u : 128u;
                    if (plane_stride < sw) {
                        sw = plane_stride;
                    }
                    if (sw == 0u) {
                        continue;
                    }
                    while (static_cast<size_t>(P) * sw > per_plane_cap && sw > 16u) {
                        sw >>= 1u;
                    }
                    if (static_cast<size_t>(P) * sw > per_plane_cap) {
                        continue;
                    }
                    size_t cbytes = static_cast<size_t>(P) * sw;
                    uint32_t max_cosets = static_cast<uint32_t>(per_plane_cap / cbytes);
                    if (max_cosets < 1u) max_cosets = 1u;
                    if (max_cosets > kCauchyTileSize) max_cosets = kCauchyTileSize;
                    uint32_t tm = (kx_b < max_cosets) ? kx_b : max_cosets;
                    uint32_t tc = (ky_b < max_cosets) ? ky_b : max_cosets;
                    // For 2-coset targets (`ky_b == 2`) with >= 4 source cosets, halving `sw`
                    // from >= 128 -> >= 64 (preserving full 64B AVX-512 width!) raises `tc` -> 2.
                    if (ky_b == 2u && tc == 1u && kx_b >= 4u && sw >= 128u &&
                        static_cast<size_t>(P) * (sw >> 1u) * 2u <= per_plane_cap) {
                        sw >>= 1u;
                        cbytes = static_cast<size_t>(P) * sw;
                        max_cosets = static_cast<uint32_t>(per_plane_cap / cbytes);
                        if (max_cosets > kCauchyTileSize) max_cosets = kCauchyTileSize;
                        tm = (kx_b < max_cosets) ? kx_b : max_cosets;
                        tc = (ky_b < max_cosets) ? ky_b : max_cosets;
                    }

                    const uint64_t ny_tiles =
                        (static_cast<uint64_t>(ky_b) + tc - 1u) / static_cast<uint64_t>(tc);
                    const uint64_t xp = (kx_b <= tm) ? 1ull : ny_tiles;
                    const bool fb = fx_b && fy_b && (sh_b == 0u);
                    // Empirically measured AVX-512/AVX2 slab-width cliff on `ifft`/`fft`:
                    // `sw >= 64` hits full ZMM (1x), `sw == 32` drops ~5x, `sw == 16` drops ~9x.
                    const uint64_t narrow_pen =
                        (plane_stride >= 64u && sw < 32u)
                            ? 9ull
                            : ((plane_stride >= 64u && sw < 64u) ? 5ull : 1ull);
                    const uint64_t raw_ops =
                        static_cast<uint64_t>(P) * static_cast<uint64_t>(kx_b) *
                            static_cast<uint64_t>(ky_b) +
                        static_cast<uint64_t>(cand_b) * static_cast<uint64_t>(P) *
                            (xp * static_cast<uint64_t>(kx_b) + static_cast<uint64_t>(ky_b)) +
                        static_cast<uint64_t>(sh_b) * static_cast<uint64_t>(cand_b) *
                            (static_cast<uint64_t>(P) >> 1u) +
                        (fb ? 0ull : (xp + 1ull) * static_cast<uint64_t>(E));
                    const uint64_t cand_ops = raw_ops * narrow_pen;
                    if (cand_ops < best_ops) {
                        best_ops = cand_ops;
                        best_b = cand_b;
                        best_slab_w = sw;
                        best_tile_m = tm;
                        best_tile_c = tc;
                    }
                }
            }

            // Route 2 (`4B.1` s_4-Quotient SparsePayloadTree Accelerator for BOTH GF16 & GF32!):
            // Whenever repairs span many V_4-cosets (`K_x4 >= 64`, `K_y4 >= 64`, `num_shared4 == 0`),
            // evaluate the `K_y4 x K_x4` quotient Cauchy transform in O(K_x4 log^2 K_x4) across all
            // 16 novel-basis channels simultaneously (with root-spectrum elision when `s4_y_base == 0`
            // and `N_s4 <= next_pow2(K_x4)`), staying strictly inside existing scratch (`+0 B` HWM!).
            const uint64_t route2_ops =
                (num_shared4 == 0u && K_x4 >= 64u && K_y4 >= 64u && K_x4 <= 2048u)
                    ? (48ull * static_cast<uint64_t>(K_x4) *
                           static_cast<uint64_t>(floor_log2(K_x4)) +
                       64ull * (static_cast<uint64_t>(K_x4) + static_cast<uint64_t>(K_y4)))
                    : ~uint64_t{0u};
            const bool try_route2 = (route2_ops < best_ops);
            const uint64_t eff_best_ops = try_route2 ? route2_ops : best_ops;
            const bool use_fast_a =
                (eff_best_ops * 4ull < 3ull * static_cast<uint64_t>(E) * E);

            if (use_fast_a) {
                // Helper: O((K_x4 + K_y4) log^2 K + |rem|*E) s_4-factored GF32 Cauchy weights
                // when most V_4-cosets are full (e.g. unaligned `+7` bursts with `|rem| <= 64`).
                // Eliminates the O(E log^2 E) GF32 SubproductTree bottleneck (~15x faster weights!).
                auto try_s4_factored_weights_gf32 = [&](const GF*& out_row_s,
                                                        const GF*& out_col_s) noexcept -> bool {
                    if constexpr (sizeof(GF) != 4u) {
                        (void)out_row_s;
                        (void)out_col_s;
                        return false;
                    } else {
                        if (E < 256u || full_both_4) {
                            return false;
                        }
                        // Quick pass on b=4 groups (still intact!) to count full vs partial cosets.
                        uint32_t full_x_cnt = 0u;
                        uint32_t rem_x_cnt = 0u;
                        for (uint32_t m = 0u; m < K_x4; ++m) {
                            const uint32_t cnt = x_groups[m].count;
                            if (cnt > kStreamCosetSize) return false;
                            if (cnt == kStreamCosetSize) {
                                uint32_t occ = 0u;
                                for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                                    const uint32_t a = x_order[x_groups[m].start_off + t];
                                    occ |= uint32_t{1u} << (eqs[chosen_eqs[a]].repair_coord & 15u);
                                }
                                if (occ != 0xFFFFu) return false;
                                ++full_x_cnt;
                            } else {
                                rem_x_cnt += cnt;
                            }
                        }
                        uint32_t full_y_cnt = 0u;
                        uint32_t rem_y_cnt = 0u;
                        for (uint32_t c = 0u; c < K_y4; ++c) {
                            const uint32_t cnt = y_groups[c].count;
                            if (cnt > kStreamCosetSize) return false;
                            if (cnt == kStreamCosetSize) {
                                uint32_t occ = 0u;
                                for (uint32_t t = 0u; t < kStreamCosetSize; ++t) {
                                    const uint32_t b = y_order[y_groups[c].start_off + t];
                                    occ |= uint32_t{1u} << static_cast<uint32_t>(u_seqs[b] & 15u);
                                }
                                if (occ != 0xFFFFu) return false;
                                ++full_y_cnt;
                            } else {
                                rem_y_cnt += cnt;
                            }
                        }
                        if (full_x_cnt < 16u || full_y_cnt < 16u ||
                            rem_x_cnt > 64u || rem_y_cnt > 64u ||
                            (rem_x_cnt == 0u && rem_y_cnt == 0u)) {
                            return false;
                        }
                        const Workspace::Mark entry_mark = scratch.mark();
                        uint32_t* rs_buf = scratch.alloc<uint32_t>(E);
                        uint32_t* cs_buf = scratch.alloc<uint32_t>(E);
                        if (rs_buf == nullptr || cs_buf == nullptr) {
                            scratch.rewind(entry_mark);
                            return false;
                        }
                        bool ok = false;
                        {
                            Workspace::Scope w_scope(scratch);
                            const uint32_t part_x_groups = K_x4 - full_x_cnt;
                            const uint32_t part_y_groups = K_y4 - full_y_cnt;
                            uint32_t* full_x_s4 = scratch.alloc<uint32_t>(full_x_cnt);
                            uint32_t* full_y_s4 = scratch.alloc<uint32_t>(full_y_cnt);
                            uint32_t* x_grp_map = scratch.alloc<uint32_t>(K_x4);
                            uint32_t* y_grp_map = scratch.alloc<uint32_t>(K_y4);
                            uint32_t* q_a4 = scratch.alloc<uint32_t>(K_y4 + part_x_groups);
                            uint32_t* val_a4 = scratch.alloc<uint32_t>(K_y4 + part_x_groups);
                            uint32_t* q_b4 = scratch.alloc<uint32_t>(K_x4 + part_y_groups);
                            uint32_t* val_b4 = scratch.alloc<uint32_t>(K_x4 + part_y_groups);
                            uint32_t* a4_deriv = scratch.alloc<uint32_t>(full_x_cnt);
                            uint32_t* b4_deriv = scratch.alloc<uint32_t>(full_y_cnt);
                            uint32_t* num_all = scratch.alloc<uint32_t>(2u * E);
                            uint32_t* den_all = scratch.alloc<uint32_t>(2u * E);
                            uint32_t* inv_all = scratch.alloc<uint32_t>(2u * E);
                            if (full_x_s4 && full_y_s4 && x_grp_map && y_grp_map &&
                                q_a4 && val_a4 && q_b4 && val_b4 &&
                                a4_deriv && b4_deriv && num_all && den_all && inv_all) {
                                uint32_t rem_x_elems[64]{};
                                uint32_t rem_x_pos[64]{};
                                uint32_t rem_y_elems[64]{};
                                uint32_t rem_y_pos[64]{};
                                uint32_t fx_i = 0u;
                                uint32_t px_i = 0u;
                                uint32_t rx_i = 0u;
                                for (uint32_t m = 0u; m < K_x4; ++m) {
                                    q_b4[m] = x_groups[m].s4_key;
                                    if (x_groups[m].count == kStreamCosetSize) {
                                        x_grp_map[m] = fx_i;
                                        full_x_s4[fx_i++] = x_groups[m].s4_key;
                                    } else {
                                        x_grp_map[m] = 0x80000000u | px_i;
                                        q_a4[K_y4 + px_i++] = x_groups[m].s4_key;
                                        for (uint32_t t = 0u; t < x_groups[m].count; ++t) {
                                            const uint32_t a = x_order[x_groups[m].start_off + t];
                                            rem_x_pos[rx_i] = a;
                                            rem_x_elems[rx_i++] = eqs[chosen_eqs[a]].x_elem;
                                        }
                                    }
                                }
                                uint32_t fy_i = 0u;
                                uint32_t py_i = 0u;
                                uint32_t ry_i = 0u;
                                for (uint32_t c = 0u; c < K_y4; ++c) {
                                    q_a4[c] = y_groups[c].s4_key;
                                    if (y_groups[c].count == kStreamCosetSize) {
                                        y_grp_map[c] = fy_i;
                                        full_y_s4[fy_i++] = y_groups[c].s4_key;
                                    } else {
                                        y_grp_map[c] = 0x80000000u | py_i;
                                        q_b4[K_x4 + py_i++] = y_groups[c].s4_key;
                                        for (uint32_t t = 0u; t < y_groups[c].count; ++t) {
                                            const uint32_t b = y_order[y_groups[c].start_off + t];
                                            rem_y_pos[ry_i] = b;
                                            rem_y_elems[ry_i++] = FieldOps<uint32_t>::source_elem(u_seqs[b]);
                                        }
                                    }
                                }
                                poly::SubproductTree<uint32_t> tree_a4{};
                                poly::SubproductTree<uint32_t> tree_b4{};
                                if (poly::build_subproduct_tree_gf32(full_x_s4, full_x_cnt, tree_a4, scratch) &&
                                    poly::build_subproduct_tree_gf32(full_y_s4, full_y_cnt, tree_b4, scratch) &&
                                    poly::eval_derivative_at_roots_gf32(tree_a4, a4_deriv, scratch) &&
                                    poly::eval_derivative_at_roots_gf32(tree_b4, b4_deriv, scratch) &&
                                    poly::eval_multipoint_gf32(tree_a4.root_poly(), tree_a4.root_poly_len(),
                                                               q_a4, K_y4 + part_x_groups, val_a4, scratch) &&
                                    poly::eval_multipoint_gf32(tree_b4.root_poly(), tree_b4.root_poly_len(),
                                                               q_b4, K_x4 + part_y_groups, val_b4, scratch)) {
                                    const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                                    bool nonsingular = true;
                                    for (uint32_t c = 0u; c < K_y4 && nonsingular; ++c) {
                                        const bool is_full = ((y_grp_map[c] & 0x80000000u) == 0u);
                                        const uint32_t idx = y_grp_map[c] & 0x7FFFFFFFu;
                                        const uint32_t base_a4 = val_a4[c];
                                        const uint32_t base_b4 =
                                            is_full ? b4_deriv[idx] : val_b4[K_x4 + idx];
                                        for (uint32_t t = 0u; t < y_groups[c].count; ++t) {
                                            const uint32_t b = y_order[y_groups[c].start_off + t];
                                            const uint32_t yb = FieldOps<uint32_t>::source_elem(u_seqs[b]);
                                            uint32_t nv = base_a4;
                                            for (uint32_t r = 0u; r < rem_x_cnt; ++r) {
                                                nv = gf32_mul_log_with_tables(nv, yb ^ rem_x_elems[r], tbl);
                                            }
                                            uint32_t dv = base_b4;
                                            if (is_full) {
                                                for (uint32_t r = 0u; r < rem_y_cnt; ++r) {
                                                    dv = gf32_mul_log_with_tables(dv, yb ^ rem_y_elems[r], tbl);
                                                }
                                            } else {
                                                for (uint32_t r = 0u; r < rem_y_cnt; ++r) {
                                                    if (rem_y_pos[r] != b) {
                                                        dv = gf32_mul_log_with_tables(dv, yb ^ rem_y_elems[r], tbl);
                                                    }
                                                }
                                            }
                                            if (nv == 0u || dv == 0u) {
                                                nonsingular = false;
                                                break;
                                            }
                                            num_all[b] = nv;
                                            den_all[b] = dv;
                                        }
                                    }
                                    for (uint32_t m = 0u; m < K_x4 && nonsingular; ++m) {
                                        const bool is_full = ((x_grp_map[m] & 0x80000000u) == 0u);
                                        const uint32_t idx = x_grp_map[m] & 0x7FFFFFFFu;
                                        const uint32_t base_b4 = val_b4[m];
                                        const uint32_t base_a4 =
                                            is_full ? a4_deriv[idx] : val_a4[K_y4 + idx];
                                        for (uint32_t t = 0u; t < x_groups[m].count; ++t) {
                                            const uint32_t a = x_order[x_groups[m].start_off + t];
                                            const uint32_t xa = eqs[chosen_eqs[a]].x_elem;
                                            uint32_t nv = base_b4;
                                            for (uint32_t r = 0u; r < rem_y_cnt; ++r) {
                                                nv = gf32_mul_log_with_tables(nv, xa ^ rem_y_elems[r], tbl);
                                            }
                                            uint32_t dv = base_a4;
                                            if (is_full) {
                                                for (uint32_t r = 0u; r < rem_x_cnt; ++r) {
                                                    dv = gf32_mul_log_with_tables(dv, xa ^ rem_x_elems[r], tbl);
                                                }
                                            } else {
                                                for (uint32_t r = 0u; r < rem_x_cnt; ++r) {
                                                    if (rem_x_pos[r] != a) {
                                                        dv = gf32_mul_log_with_tables(dv, xa ^ rem_x_elems[r], tbl);
                                                    }
                                                }
                                            }
                                            if (nv == 0u || dv == 0u) {
                                                nonsingular = false;
                                                break;
                                            }
                                            num_all[E + a] = nv;
                                            den_all[E + a] = dv;
                                        }
                                    }
                                    if (nonsingular) {
                                        FieldOps<uint32_t>::batch_inv(den_all, inv_all, 2u * E);
                                        for (uint32_t b = 0u; b < E; ++b) {
                                            rs_buf[b] = gf32_mul_log_with_tables(num_all[b], inv_all[b], tbl);
                                        }
                                        for (uint32_t a = 0u; a < E; ++a) {
                                            cs_buf[a] = gf32_mul_log_with_tables(num_all[E + a], inv_all[E + a], tbl);
                                        }
                                        ok = true;
                                    }
                                }
                            }
                        }
                        if (!ok) {
                            scratch.rewind(entry_mark);
                            return false;
                        }
                        out_row_s = rs_buf;
                        out_col_s = cs_buf;
                        return true;
                    }
                };

                // Route 3 (`4B.1` GF16 Factored V_15 = V_8(GF16) x V_7(GF8) Transform):
                // Since s_8(GF(2^16)) == GF(2^8), s_8(0..32767) == [0..127], s_8(32768..65535) == [128..255],
                // and s_7(omega8(128)) == 1 in Cantor's tower, any GF16 burst with E >= 6144 (or
                // scattered K_x4 > 320 at E >= 2048) factors the full 32768-pt Cauchy transform into:
                //   (1) L1-resident 256-pt ifft_gf16 on occupied V_8-cosets at sw=64..128B (full ZMM),
                //   (2) L2-resident 128-pt ifft_gf8 + fft_gf8 in-place per plane (GF(2^8) only, inv_s15==1!),
                //   (3) L1-resident 256-pt fft_gf16 on occupied target V_8-cosets at sw=64..128B.
                // Uses ONE in-place 4-8 MiB buffer (4 MiB at r3_sw=64B, up to 8 MiB at r3_sw=128B;
                // +0 B required_scratch_bytes HWM!), 0 SubproductTree, 0 matmul!
                if constexpr (sizeof(GF) == 2u) {
                    if (E >= 6144u || (E >= 2048u && K_x4 > 320u)) {
                        bool disjoint_halves = true;
                        for (uint32_t m = 0u; m < K_x4; ++m) {
                            if ((x_groups[m].base_coord & ~uint32_t{0x7FFFu}) != 0x8000u) {
                                disjoint_halves = false;
                                break;
                            }
                        }
                        for (uint32_t c = 0u; disjoint_halves && c < K_y4; ++c) {
                            if ((y_groups[c].base_coord & ~uint32_t{0x7FFFu}) != 0u) {
                                disjoint_halves = false;
                                break;
                            }
                        }
                        const size_t r3_base_res =
                            static_cast<size_t>(E) * sizeof(uint16_t) * 4u + 16384u;
                        size_t r3_sw = (plane_stride < 128u) ? plane_stride : 128u;
                        if (r3_sw > 64u &&
                            scratch.remaining() <
                                size_t{2u} * size_t{128u} * size_t{256u} * r3_sw + r3_base_res) {
                            r3_sw = 64u;
                        }
                        const size_t r3_gb = size_t{256u} * r3_sw;
                        const size_t r3_need = size_t{2u} * size_t{128u} * r3_gb + r3_base_res;
                        if (disjoint_halves && r3_sw > 0u && scratch.remaining() >= r3_need) {
                            Workspace::Scope r3_scope(scratch);
                            const uint16_t* r3_row_s = nullptr;
                            const uint16_t* r3_col_s = nullptr;
                            const uint16_t* r3_q_row_s = nullptr;
                            const uint16_t* r3_q_col_s = nullptr;
                            bool r3_weights_ok = false;
                            if (full_both_4) {
                                uint16_t* b_keys = scratch.alloc<uint16_t>(K_x4);
                                uint16_t* a_keys = scratch.alloc<uint16_t>(K_x4);
                                if (b_keys != nullptr && a_keys != nullptr) {
                                    for (uint32_t k = 0u; k < K_x4; ++k) {
                                        b_keys[k] = static_cast<uint16_t>(y_groups[k].s4_key);
                                        a_keys[k] = static_cast<uint16_t>(x_groups[k].s4_key);
                                    }
                                    const Status wst = compute_weights_pair(
                                        b_keys, a_keys, K_x4, r3_q_row_s, r3_q_col_s);
                                    if (!is_ok(wst) && wst != Status::WorkspaceTooSmall) {
                                        return wst;
                                    }
                                    r3_weights_ok = is_ok(wst);
                                }
                            } else {
                                uint16_t* y_arr = scratch.alloc<uint16_t>(E);
                                uint16_t* x_arr = scratch.alloc<uint16_t>(E);
                                if (y_arr != nullptr && x_arr != nullptr) {
                                    for (uint32_t i = 0u; i < E; ++i) {
                                        y_arr[i] = FieldOps<uint16_t>::source_elem(u_seqs[i]);
                                        x_arr[i] = static_cast<uint16_t>(eqs[chosen_eqs[i]].x_elem);
                                    }
                                    const Status wst = compute_weights_pair(
                                        y_arr, x_arr, E, r3_row_s, r3_col_s);
                                    if (!is_ok(wst) && wst != Status::WorkspaceTooSmall) {
                                        return wst;
                                    }
                                    r3_weights_ok = is_ok(wst);
                                }
                            }
                            if (r3_weights_ok) {
                                uint8_t* r3_buf0 = scratch.alloc<uint8_t>(
                                    size_t{128u} * r3_gb, kWorkspaceAlignment);
                                uint8_t* r3_buf1 = scratch.alloc<uint8_t>(
                                    size_t{128u} * r3_gb, kWorkspaceAlignment);
                                if (r3_buf0 != nullptr && r3_buf1 != nullptr) {
                                    uint8_t s8_x_row[128]{};
                                    uint8_t s8_y_row[128]{};
                                    for (uint32_t m8 = 0u; m8 < 128u; ++m8) {
                                        s8_x_row[m8] = static_cast<uint8_t>(
                                            omega8_index(gf16_lo(eval_s_gf16(
                                                8u, omega16(static_cast<uint16_t>(0x8000u | (m8 << 8u)))))) -
                                            128u);
                                        s8_y_row[m8] = static_cast<uint8_t>(
                                            omega8_index(gf16_lo(eval_s_gf16(
                                                8u, omega16(static_cast<uint16_t>(m8 << 8u))))));
                                    }
                                    // Map each V_8 coset m8 in [0..127] to its contiguous range [lo, hi)
                                    // inside sorted b=4 x_groups and y_groups!
                                    uint32_t x8_lo[128]{};
                                    uint32_t x8_hi[128]{};
                                    uint32_t y8_lo[128]{};
                                    uint32_t y8_hi[128]{};
                                    for (uint32_t m4 = 0u; m4 < K_x4;) {
                                        const uint32_t m8 = (x_groups[m4].base_coord & 0x7FFFu) >> 8u;
                                        x8_lo[m8] = m4;
                                        while (m4 < K_x4 &&
                                               ((x_groups[m4].base_coord & 0x7FFFu) >> 8u) == m8) {
                                            ++m4;
                                        }
                                        x8_hi[m8] = m4;
                                    }
                                    for (uint32_t c4 = 0u; c4 < K_y4;) {
                                        const uint32_t c8 = y_groups[c4].base_coord >> 8u;
                                        y8_lo[c8] = c4;
                                        while (c4 < K_y4 && (y_groups[c4].base_coord >> 8u) == c8) {
                                            ++c4;
                                        }
                                        y8_hi[c8] = c4;
                                    }
                                    const uint8_t inv_s15 = gf8_inv(eval_s_gf8(7u, omega8(128u)));
                                    const size_t gf8_chunk = (r3_gb < 2048u) ? r3_gb : 2048u;

                                    for (size_t b0 = 0u; b0 < l_bytes; b0 += r3_sw) {
                                        const size_t slab_len =
                                            (l_bytes - b0 < r3_sw) ? (l_bytes - b0) : r3_sw;
                                        // 1. Zero + Pack (+ scale) + L1-resident 256-pt IFFT_GF16 per V_8-coset.
                                        auto run_r3_step1 = [&](size_t m8_beg, size_t m8_end) noexcept {
                                            for (size_t m8_s = m8_beg; m8_s < m8_end; ++m8_s) {
                                                const uint32_t m8 = static_cast<uint32_t>(m8_s);
                                                const size_t row_off =
                                                    static_cast<size_t>(s8_x_row[m8]) * r3_gb;
                                                if (x8_lo[m8] == x8_hi[m8]) {
                                                    std::memset(r3_buf0 + row_off, 0, r3_gb);
                                                    std::memset(r3_buf1 + row_off, 0, r3_gb);
                                                    continue;
                                                }
                                                const bool full_v8 =
                                                    full_both_4 && (x8_hi[m8] - x8_lo[m8] == 16u) &&
                                                    (slab_len == r3_sw);
                                                if (!full_v8) {
                                                    std::memset(r3_buf0 + row_off, 0, r3_gb);
                                                    std::memset(r3_buf1 + row_off, 0, r3_gb);
                                                }
                                                for (uint32_t m4 = x8_lo[m8]; m4 < x8_hi[m8]; ++m4) {
                                                    const CosetGroup& xg = x_groups[m4];
                                                    if (full_both_4) {
                                                        const uint32_t sub_base = xg.base_coord & 0xF0u;
                                                        for (uint32_t t = 0u; t < 16u; ++t) {
                                                            const uint32_t a = x_order[xg.start_off + t];
                                                            const uint32_t eq_idx = chosen_eqs[a];
                                                            const uint32_t slot =
                                                                eqs[eq_idx].repair_coord & 0xFFu;
                                                            const size_t dst_off =
                                                                row_off + static_cast<size_t>(slot) * r3_sw;
                                                            std::memcpy(r3_buf0 + dst_off,
                                                                        eq_plane_row(eq_idx, 0u) + b0,
                                                                        slab_len);
                                                            std::memcpy(r3_buf1 + dst_off,
                                                                        eq_plane_row(eq_idx, 1u) + b0,
                                                                        slab_len);
                                                        }
                                                        const uint16_t sc = r3_q_col_s[m4];
                                                        if (sc != 1u) {
                                                            const size_t blk_off =
                                                                row_off +
                                                                static_cast<size_t>(sub_base) * r3_sw;
                                                            uint8_t* dp[4] = {r3_buf0 + blk_off,
                                                                              r3_buf1 + blk_off,
                                                                              nullptr,
                                                                              nullptr};
                                                            const uint8_t* sp[4] = {dp[0], dp[1],
                                                                                    nullptr, nullptr};
                                                            FieldOps<uint16_t>::scale_row(
                                                                kt, dp, sp, sc, size_t{16u} * r3_sw);
                                                        }
                                                    } else {
                                                        for (uint32_t t = 0u; t < xg.count; ++t) {
                                                            const uint32_t a = x_order[xg.start_off + t];
                                                            const uint32_t eq_idx = chosen_eqs[a];
                                                            const uint32_t slot =
                                                                eqs[eq_idx].repair_coord & 0xFFu;
                                                            const size_t dst_off =
                                                                row_off + static_cast<size_t>(slot) * r3_sw;
                                                            uint8_t* dp[4] = {r3_buf0 + dst_off,
                                                                              r3_buf1 + dst_off,
                                                                              nullptr,
                                                                              nullptr};
                                                            const uint8_t* sp[4] = {
                                                                eq_plane_row(eq_idx, 0u) + b0,
                                                                eq_plane_row(eq_idx, 1u) + b0,
                                                                nullptr,
                                                                nullptr};
                                                            FieldOps<uint16_t>::scale_row(
                                                                kt, dp, sp, r3_col_s[a], slab_len);
                                                        }
                                                    }
                                                }
                                                const PlaneSlab cs{
                                                    {r3_buf0 + row_off, r3_buf1 + row_off, nullptr, nullptr},
                                                    r3_sw};
                                                FieldOps<uint16_t>::ifft(
                                                    kt,
                                                    cs,
                                                    8u,
                                                    omega16(static_cast<uint16_t>(0x8000u | (m8 << 8u))),
                                                    0u,
                                                    slab_len);
                                            }
                                        };
                                        if (parallel_for.enabled()) {
                                            parallel_for.run(128u, run_r3_step1);
                                        } else {
                                            run_r3_step1(0u, 128u);
                                        }

                                        // 2. L2-resident 128-pt GF(2^8) IFFT + FFT per plane (in-place!).
                                        const size_t gf8_chunks =
                                            (r3_gb + gf8_chunk - 1u) / gf8_chunk;
                                        auto run_r3_step2 = [&](size_t c_beg, size_t c_end) noexcept {
                                            for (size_t ci = c_beg; ci < c_end; ++ci) {
                                                const size_t off = ci * gf8_chunk;
                                                const size_t clen = (r3_gb - off < gf8_chunk)
                                                                        ? (r3_gb - off)
                                                                        : gf8_chunk;
                                                kt.ifft_gf8(r3_buf0 + off, r3_gb, 7u, omega8(128u), 0u, clen);
                                                kt.ifft_gf8(r3_buf1 + off, r3_gb, 7u, omega8(128u), 0u, clen);
                                                if (inv_s15 != 1u) {
                                                    for (uint32_t r = 0u; r < 128u; ++r) {
                                                        kt.scale_gf8(r3_buf0 + r * r3_gb + off,
                                                                     r3_buf0 + r * r3_gb + off,
                                                                     inv_s15,
                                                                     clen);
                                                        kt.scale_gf8(r3_buf1 + r * r3_gb + off,
                                                                     r3_buf1 + r * r3_gb + off,
                                                                     inv_s15,
                                                                     clen);
                                                    }
                                                }
                                                kt.fft_gf8(r3_buf0 + off, r3_gb, 7u, 0u, 0u, clen);
                                                kt.fft_gf8(r3_buf1 + off, r3_gb, 7u, 0u, 0u, clen);
                                            }
                                        };
                                        if (parallel_for.enabled() && gf8_chunks >= 2u) {
                                            parallel_for.run(gf8_chunks, run_r3_step2);
                                        } else {
                                            run_r3_step2(0u, gf8_chunks);
                                        }

                                        // 3. L1-resident 256-pt FFT_GF16 on occupied target V_8-cosets + unpack!
                                        auto run_r3_step3 = [&](size_t c8_beg, size_t c8_end) noexcept {
                                            for (size_t c8_s = c8_beg; c8_s < c8_end; ++c8_s) {
                                                const uint32_t c8 = static_cast<uint32_t>(c8_s);
                                                if (y8_lo[c8] == y8_hi[c8]) continue;
                                                const size_t row_off =
                                                    static_cast<size_t>(s8_y_row[c8]) * r3_gb;
                                                const PlaneSlab ys{
                                                    {r3_buf0 + row_off, r3_buf1 + row_off, nullptr, nullptr},
                                                    r3_sw};
                                                FieldOps<uint16_t>::fft(
                                                    kt,
                                                    ys,
                                                    8u,
                                                    omega16(static_cast<uint16_t>(c8 << 8u)),
                                                    0u,
                                                    slab_len);
                                                for (uint32_t c4 = y8_lo[c8]; c4 < y8_hi[c8]; ++c4) {
                                                    const CosetGroup& yg = y_groups[c4];
                                                    if (full_both_4) {
                                                        const uint32_t sub_base = yg.base_coord & 0xF0u;
                                                        const uint16_t sc = r3_q_row_s[c4];
                                                        if (sc != 1u) {
                                                            const size_t blk_off =
                                                                row_off +
                                                                static_cast<size_t>(sub_base) * r3_sw;
                                                            uint8_t* dp[4] = {r3_buf0 + blk_off,
                                                                              r3_buf1 + blk_off,
                                                                              nullptr,
                                                                              nullptr};
                                                            const uint8_t* sp[4] = {dp[0], dp[1],
                                                                                    nullptr, nullptr};
                                                            FieldOps<uint16_t>::scale_row(
                                                                kt, dp, sp, sc, size_t{16u} * r3_sw);
                                                        }
                                                        for (uint32_t t = 0u; t < 16u; ++t) {
                                                            const uint32_t b = y_order[yg.start_off + t];
                                                            const uint32_t ring_slot =
                                                                static_cast<uint32_t>(u_seqs[b] & ring_mask);
                                                            const uint32_t slot =
                                                                static_cast<uint32_t>(u_seqs[b] & 0xFFu);
                                                            const size_t dst_off =
                                                                static_cast<size_t>(ring_slot) * plane_stride +
                                                                b0;
                                                            const size_t src_off =
                                                                row_off + static_cast<size_t>(slot) * r3_sw;
                                                            std::memcpy(src_planes[0] + dst_off,
                                                                        r3_buf0 + src_off,
                                                                        slab_len);
                                                            std::memcpy(src_planes[1] + dst_off,
                                                                        r3_buf1 + src_off,
                                                                        slab_len);
                                                        }
                                                    } else {
                                                        for (uint32_t t = 0u; t < yg.count; ++t) {
                                                            const uint32_t b = y_order[yg.start_off + t];
                                                            const uint32_t ring_slot =
                                                                static_cast<uint32_t>(u_seqs[b] & ring_mask);
                                                            const uint32_t slot =
                                                                static_cast<uint32_t>(u_seqs[b] & 0xFFu);
                                                            const size_t dst_off =
                                                                static_cast<size_t>(ring_slot) * plane_stride +
                                                                b0;
                                                            const size_t src_off =
                                                                row_off + static_cast<size_t>(slot) * r3_sw;
                                                            uint8_t* dp[4] = {src_planes[0] + dst_off,
                                                                              src_planes[1] + dst_off,
                                                                              nullptr,
                                                                              nullptr};
                                                            const uint8_t* sp[4] = {r3_buf0 + src_off,
                                                                                    r3_buf1 + src_off,
                                                                                    nullptr,
                                                                                    nullptr};
                                                            FieldOps<uint16_t>::scale_row(
                                                                kt, dp, sp, r3_row_s[b], slab_len);
                                                        }
                                                    }
                                                }
                                            }
                                        };
                                        if (parallel_for.enabled()) {
                                            parallel_for.run(128u, run_r3_step3);
                                        } else {
                                            run_r3_step3(0u, 128u);
                                        }
                                    }
                                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagFastASolves);
                                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagV8V7FactoredSolves);
                                    return Status::Ok;
                                }
                            }
                        }
                    }
                }

                // Try Route 2 (`s_4`-Quotient `SparsePayloadTree<GF>`) for BOTH GF16 and GF32
                // while `y_groups`/`x_groups` are still at `b = 4`!
                if (try_route2) {
                    Workspace::Scope s4_tree_scope(scratch);
                    uint32_t* s4_x_coords = scratch.alloc<uint32_t>(K_x4);
                    uint32_t* s4_y_coords = scratch.alloc<uint32_t>(K_y4);
                    bool coords_ok = (s4_x_coords != nullptr && s4_y_coords != nullptr);
                    for (uint32_t m = 0u; coords_ok && m < K_x4; ++m) {
                        const uint32_t idx =
                            (sizeof(GF) == 2u)
                                ? static_cast<uint32_t>(
                                      omega16_index(static_cast<uint16_t>(x_groups[m].s4_key)))
                                : omega32_index(x_groups[m].s4_key);
                        if (idx >= kMaxDomainSize) {
                            coords_ok = false;
                        } else {
                            s4_x_coords[m] = idx;
                        }
                    }
                    uint32_t y_spread = 0u;
                    for (uint32_t c = 0u; coords_ok && c < K_y4; ++c) {
                        const uint32_t idx =
                            (sizeof(GF) == 2u)
                                ? static_cast<uint32_t>(
                                      omega16_index(static_cast<uint16_t>(y_groups[c].s4_key)))
                                : omega32_index(y_groups[c].s4_key);
                        if (idx >= kMaxDomainSize) {
                            coords_ok = false;
                        } else {
                            s4_y_coords[c] = idx;
                            if (c > 0u) {
                                y_spread |= idx ^ s4_y_coords[0];
                            }
                        }
                    }
                    const uint32_t b_s4 =
                        (y_spread == 0u) ? 0u : (floor_log2(y_spread) + 1u);
                    const uint32_t N_s4 = (b_s4 <= 12u) ? (uint32_t{1u} << b_s4) : 0u;
                    const uint32_t N_pow2_x = next_pow2(K_x4);
                    const uint32_t N_out_cap = (N_pow2_x > N_s4) ? N_pow2_x : N_s4;
                    constexpr Tier kRoute2Tier = (sizeof(GF) == 2u) ? Tier::Tier16 : Tier::Tier32;
                    // Quick fit check at minimum slab (4B) before building tree/weights.
                    const size_t min_r2_bytes =
                        poly::sparse_payload_tree_workspace_bytes(kRoute2Tier, K_x4) +
                        static_cast<size_t>(FieldOps<GF>::kPlanes) *
                            (static_cast<size_t>(K_x4) + N_out_cap + 1u) * 64u +
                        poly::sparse_payload_merge_inplace_scratch_bytes(kRoute2Tier, K_x4, 64u) +
                        static_cast<size_t>(E) * sizeof(GF) * 2u + 16384u;
                    if (coords_ok && b_s4 >= 4u && b_s4 <= 12u && K_x4 <= 2u * N_s4 &&
                        scratch.remaining() >= min_r2_bytes) {
                        const uint32_t s4_y_base = s4_y_coords[0] & ~(N_s4 - 1u);
                        const GF s4_y_shift =
                            (sizeof(GF) == 2u)
                                ? static_cast<GF>(omega16(static_cast<uint16_t>(s4_y_base)))
                                : static_cast<GF>(omega32(s4_y_base));
                        const GF* r2_row_s = nullptr;
                        const GF* r2_col_s = nullptr;
                        const GF* r2_q_row_s = nullptr;
                        const GF* r2_q_col_s = nullptr;
                        bool weights_ok = false;
                        if (full_both_4) {
                            GF* b_keys = scratch.alloc<GF>(K_x4);
                            GF* a_keys = scratch.alloc<GF>(K_x4);
                            if (b_keys != nullptr && a_keys != nullptr) {
                                for (uint32_t k = 0u; k < K_x4; ++k) {
                                    b_keys[k] = static_cast<GF>(y_groups[k].s4_key);
                                    a_keys[k] = static_cast<GF>(x_groups[k].s4_key);
                                }
                                const Status wst =
                                    compute_weights_pair(b_keys, a_keys, K_x4, r2_q_row_s, r2_q_col_s);
                                if (!is_ok(wst) && wst != Status::WorkspaceTooSmall) {
                                    return wst;
                                }
                                weights_ok = is_ok(wst);
                            }
                        } else if (try_s4_factored_weights_gf32(r2_row_s, r2_col_s)) {
                            weights_ok = true;
                        } else {
                            GF* y_arr = scratch.alloc<GF>(E);
                            GF* x_arr = scratch.alloc<GF>(E);
                            if (y_arr != nullptr && x_arr != nullptr) {
                                for (uint32_t i = 0u; i < E; ++i) {
                                    y_arr[i] = FieldOps<GF>::source_elem(u_seqs[i]);
                                    x_arr[i] = static_cast<GF>(eqs[chosen_eqs[i]].x_elem);
                                }
                                const Status wst =
                                    compute_weights_pair(y_arr, x_arr, E, r2_row_s, r2_col_s);
                                if (!is_ok(wst) && wst != Status::WorkspaceTooSmall) {
                                    return wst;
                                }
                                weights_ok = is_ok(wst);
                            }
                        }
                        if (weights_ok) {
                            poly::SparsePayloadTree<GF> x_tree{};
                            GF* a4_evals = scratch.alloc<GF>(N_s4);
                            GF* a4_at_y = scratch.alloc<GF>(K_y4);
                            GF* inv_a4 = scratch.alloc<GF>(K_y4);
                            bool tree_built = false;
                            if (a4_evals != nullptr && a4_at_y != nullptr && inv_a4 != nullptr) {
                                if constexpr (sizeof(GF) == 2u) {
                                    tree_built = poly::build_sparse_payload_tree_gf16(
                                        s4_x_coords, K_x4, x_tree, scratch);
                                } else {
                                    tree_built = poly::build_sparse_payload_tree_gf32_fused(
                                        s4_x_coords, K_x4, x_tree, scratch);
                                }
                            }
                            if (tree_built) {
                                if constexpr (sizeof(GF) == 2u) {
                                    poly::fold_poly_to_coset_gf16(x_tree.scalar_tree.root_poly(),
                                                                  x_tree.scalar_tree.root_poly_len(),
                                                                  b_s4,
                                                                  s4_y_shift,
                                                                  a4_evals);
                                    poly::lch_fft_scalar_gf16(a4_evals, N_s4, s4_y_shift);
                                } else {
                                    poly::fold_poly_to_coset_gf32(x_tree.scalar_tree.root_poly(),
                                                                  x_tree.scalar_tree.root_poly_len(),
                                                                  b_s4,
                                                                  s4_y_shift,
                                                                  a4_evals);
                                    poly::lch_fft_scalar_gf32(a4_evals, N_s4, s4_y_shift);
                                }
                                for (uint32_t c = 0u; c < K_y4; ++c) {
                                    a4_at_y[c] = a4_evals[s4_y_coords[c] - s4_y_base];
                                }
                                FieldOps<GF>::batch_inv(a4_at_y, inv_a4, K_y4);
                                if (full_both_4) {
                                    if constexpr (sizeof(GF) == 2u) {
                                        for (uint32_t c = 0u; c < K_y4; ++c) {
                                            inv_a4[c] = FieldOps<uint16_t>::mul(
                                                inv_a4[c], r2_q_row_s[c]);
                                        }
                                    } else {
                                        const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                                        for (uint32_t c = 0u; c < K_y4; ++c) {
                                            inv_a4[c] = gf32_mul_log_with_tables(
                                                inv_a4[c], r2_q_row_s[c], tbl);
                                        }
                                    }
                                }
                                size_t t_slab_w = 0u;
                                bool route2_fit = false;
                                size_t merge_bytes_need = 0u;
                                size_t row_grp_bytes = 0u;
                                const size_t avail_r2 = scratch.remaining();
                                const size_t l_al4 = (align_up(l_bytes, 4u) < 4u)
                                                         ? size_t{4u}
                                                         : align_up(l_bytes, 4u);
                                const size_t slab_cands[8] = {
                                    (l_al4 < 192u) ? l_al4 : size_t{192u},
                                    128u, 64u, 32u, 16u, 8u, 4u, 0u};
                                for (uint32_t ci = 0u; slab_cands[ci] != 0u; ++ci) {
                                    const size_t cand_sw = slab_cands[ci];
                                    if (cand_sw > l_al4) continue;
                                    const size_t s_str = align_up(cand_sw, 4u);
                                    const size_t gb = static_cast<size_t>(kStreamCosetSize) * s_str;
                                    const size_t c_all_b =
                                        static_cast<size_t>(FieldOps<GF>::kPlanes) *
                                        static_cast<size_t>(K_x4) * gb;
                                    const size_t out_n_b =
                                        static_cast<size_t>(FieldOps<GF>::kPlanes) *
                                        static_cast<size_t>(N_out_cap) * gb;
                                    const size_t m_need =
                                        poly::sparse_payload_merge_inplace_scratch_bytes(
                                            kRoute2Tier, K_x4, gb);
                                    const size_t ptr_b =
                                        static_cast<size_t>(FieldOps<GF>::kPlanes) * K_x4 *
                                        sizeof(const uint8_t*);
                                    const size_t tot = c_all_b + out_n_b + m_need + ptr_b + 8192u;
                                    if (tot <= avail_r2) {
                                        route2_fit = true;
                                        t_slab_w = cand_sw;
                                        merge_bytes_need = m_need;
                                        row_grp_bytes = gb;
                                        break;
                                    }
                                }
                                if (route2_fit) {
                                    const size_t s_str = align_up(t_slab_w, 4u);
                                    uint8_t* c_all[4]{};
                                    uint8_t* out_n[4]{};
                                    const uint8_t** c_ptrs_r2[4]{};
                                    bool alloc_ok = true;
                                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                        c_all[q] = scratch.alloc<uint8_t>(
                                            static_cast<size_t>(K_x4) * row_grp_bytes,
                                            kWorkspaceAlignment);
                                        out_n[q] = scratch.alloc<uint8_t>(
                                            static_cast<size_t>(N_out_cap) * row_grp_bytes,
                                            kWorkspaceAlignment);
                                        c_ptrs_r2[q] = scratch.alloc<const uint8_t*>(K_x4);
                                        if (c_all[q] == nullptr || out_n[q] == nullptr ||
                                            c_ptrs_r2[q] == nullptr) {
                                            alloc_ok = false;
                                        }
                                    }
                                    uint8_t* merge_buf = scratch.alloc<uint8_t>(
                                        merge_bytes_need, kWorkspaceAlignment);
                                    if (alloc_ok && merge_buf != nullptr) {
                                        for (uint32_t m = 0u; m < K_x4; ++m) {
                                            const size_t m_off =
                                                static_cast<size_t>(m) * row_grp_bytes;
                                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                                c_ptrs_r2[q][m] = c_all[q] + m_off;
                                            }
                                        }
                                        const ConstPlaneRows c_rows_r2 =
                                            (FieldOps<GF>::kPlanes == 2u)
                                                ? make_const_plane_rows2(c_ptrs_r2[0], c_ptrs_r2[1])
                                                : make_const_plane_rows4(c_ptrs_r2[0],
                                                                         c_ptrs_r2[1],
                                                                         c_ptrs_r2[2],
                                                                         c_ptrs_r2[3]);
                                        const PlaneSlab out_n_slab{
                                            {out_n[0], out_n[1], out_n[2], out_n[3]},
                                            row_grp_bytes};
                                        // Root-spectrum elision: when `s4_y_base == 0 && N_s4 <= N_pow2_x`,
                                        // `merge_sparse_payload_slab_root_spectrum_gf*` directly outputs
                                        // `N(omega(r))` for all `0 <= r < N_pow2_x` — skipping BOTH the
                                        // root IFFT inside merge AND our final N_s4-point forward FFT!
                                        const bool use_root_spectrum =
                                            (s4_y_base == 0u && N_s4 <= N_pow2_x);
                                        const GF s_sh =
                                            (!use_root_spectrum && K_x4 > N_s4)
                                                ? FieldOps<GF>::eval_s(b_s4, s4_y_shift)
                                                : GF{0u};

                                        bool r2_ok = true;
                                        for (size_t b0 = 0u; b0 < l_bytes; b0 += t_slab_w) {
                                            const size_t slab_len = (l_bytes - b0 < t_slab_w)
                                                                        ? (l_bytes - b0)
                                                                        : t_slab_w;
                                            // 1. Pack (+ pre-scale) & shifted 16-pt IFFT all K_x4 repair cosets.
                                            auto run_r2_step1 = [&](size_t m_beg, size_t m_end) noexcept {
                                                for (size_t ms = m_beg; ms < m_end; ++ms) {
                                                    const uint32_t m = static_cast<uint32_t>(ms);
                                                    const CosetGroup& xg = x_groups[m];
                                                    const size_t m_off =
                                                        static_cast<size_t>(m) * row_grp_bytes;
                                                    if (xg.count < kStreamCosetSize ||
                                                        slab_len < s_str) {
                                                        for (uint32_t q = 0u;
                                                             q < FieldOps<GF>::kPlanes;
                                                             ++q) {
                                                            std::memset(c_all[q] + m_off,
                                                                        0,
                                                                        row_grp_bytes);
                                                        }
                                                    }
                                                    for (uint32_t t = 0u; t < xg.count; ++t) {
                                                        const uint32_t a = x_order[xg.start_off + t];
                                                        const uint32_t eq_idx = chosen_eqs[a];
                                                        const uint32_t slot_q =
                                                            eqs[eq_idx].repair_coord &
                                                            (kStreamCosetSize - 1u);
                                                        const size_t dst_off =
                                                            m_off +
                                                            static_cast<size_t>(slot_q) * s_str;
                                                        const GF sc =
                                                            full_both_4 ? r2_q_col_s[m] : r2_col_s[a];
                                                        if (sc == GF{1u}) {
                                                            for (uint32_t q = 0u;
                                                                 q < FieldOps<GF>::kPlanes;
                                                                 ++q) {
                                                                std::memcpy(c_all[q] + dst_off,
                                                                            eq_plane_row(eq_idx, q) + b0,
                                                                            slab_len);
                                                            }
                                                        } else {
                                                            uint8_t* dst_r[4]{};
                                                            const uint8_t* src_r[4]{};
                                                            for (uint32_t q = 0u;
                                                                 q < FieldOps<GF>::kPlanes;
                                                                 ++q) {
                                                                dst_r[q] = c_all[q] + dst_off;
                                                                src_r[q] = eq_plane_row(eq_idx, q) + b0;
                                                            }
                                                            FieldOps<GF>::scale_row(
                                                                kt, dst_r, src_r, sc, slab_len);
                                                        }
                                                    }
                                                    const PlaneSlab c_slab{
                                                        {c_all[0] ? c_all[0] + m_off : nullptr,
                                                         c_all[1] ? c_all[1] + m_off : nullptr,
                                                         c_all[2] ? c_all[2] + m_off : nullptr,
                                                         c_all[3] ? c_all[3] + m_off : nullptr},
                                                        s_str};
                                                    FieldOps<GF>::ifft(
                                                        kt,
                                                        c_slab,
                                                        kStreamCosetLogSize,
                                                        static_cast<GF>(xg.shift_elem),
                                                        0u,
                                                        slab_len);
                                                }
                                            };
                                            if (parallel_for.enabled() && K_x4 >= 8u) {
                                                parallel_for.run(K_x4, run_r2_step1);
                                            } else {
                                                run_r2_step1(0u, K_x4);
                                            }

                                            // 2. O(K_x4 log^2 K_x4) SparsePayloadTree merge across all 16 channels!
                                            Workspace merge_ws = Workspace::from_external(
                                                merge_buf, merge_bytes_need);
                                            bool merged = false;
                                            if (use_root_spectrum) {
                                                if constexpr (sizeof(GF) == 2u) {
                                                    merged = poly::merge_sparse_payload_slab_root_spectrum_gf16(
                                                        x_tree,
                                                        c_rows_r2,
                                                        out_n_slab,
                                                        0u,
                                                        row_grp_bytes,
                                                        merge_ws,
                                                        &kt,
                                                        N_out_cap);
                                                } else {
                                                    merged = poly::merge_sparse_payload_slab_root_spectrum_gf32(
                                                        x_tree,
                                                        c_rows_r2,
                                                        out_n_slab,
                                                        0u,
                                                        row_grp_bytes,
                                                        merge_ws,
                                                        &kt,
                                                        N_out_cap);
                                                }
                                            } else {
                                                if constexpr (sizeof(GF) == 2u) {
                                                    merged = poly::merge_sparse_payload_slab_gf16(
                                                        x_tree,
                                                        c_rows_r2,
                                                        out_n_slab,
                                                        0u,
                                                        row_grp_bytes,
                                                        merge_ws,
                                                        &kt,
                                                        N_out_cap);
                                                } else {
                                                    merged = poly::merge_sparse_payload_slab_gf32(
                                                        x_tree,
                                                        c_rows_r2,
                                                        out_n_slab,
                                                        0u,
                                                        row_grp_bytes,
                                                        merge_ws,
                                                        &kt,
                                                        N_out_cap);
                                                }
                                            }
                                            if (!merged) {
                                                if (b0 == 0u) {
                                                    // Before any `src_planes` mutation: fall through
                                                    // cleanly out of `r2_scope` to Route 1!
                                                    r2_ok = false;
                                                    break;
                                                }
                                                // Earlier slabs already wrote `src_planes`: unwind
                                                // so `ComponentTx` rolls back cleanly!
                                                return Status::WorkspaceTooSmall;
                                            }

                                            // 3. If not root-spectrum elided: fold onto s4_y_shift + V_{b_s4}
                                            //    and run ONE N_s4-point FFT across all 16 channels!
                                            if (!use_root_spectrum) {
                                                if (K_x4 > N_s4) {
                                                    if (s_sh != 0u) {
                                                        for (uint32_t r = N_s4; r < K_x4; ++r) {
                                                            const size_t dst_off =
                                                                static_cast<size_t>(r - N_s4) *
                                                                row_grp_bytes;
                                                            const size_t src_off =
                                                                static_cast<size_t>(r) *
                                                                row_grp_bytes;
                                                            uint8_t* dst_r[4]{};
                                                            const uint8_t* src_r[4]{};
                                                            for (uint32_t q = 0u;
                                                                 q < FieldOps<GF>::kPlanes;
                                                                 ++q) {
                                                                dst_r[q] = out_n[q] + dst_off;
                                                                src_r[q] = out_n[q] + src_off;
                                                            }
                                                            FieldOps<GF>::mul_add_row(
                                                                kt,
                                                                dst_r,
                                                                src_r,
                                                                s_sh,
                                                                row_grp_bytes);
                                                        }
                                                    }
                                                } else if (K_x4 < N_s4) {
                                                    const size_t z_off =
                                                        static_cast<size_t>(K_x4) * row_grp_bytes;
                                                    const size_t z_len =
                                                        static_cast<size_t>(N_s4 - K_x4) *
                                                        row_grp_bytes;
                                                    for (uint32_t q = 0u;
                                                         q < FieldOps<GF>::kPlanes;
                                                         ++q) {
                                                        std::memset(out_n[q] + z_off, 0, z_len);
                                                    }
                                                }
                                                FieldOps<GF>::fft(kt,
                                                                  out_n_slab,
                                                                  b_s4,
                                                                  s4_y_shift,
                                                                  0u,
                                                                  row_grp_bytes);
                                            }

                                            // 4. Divide by A_4(b_c) (+ q_row_scale) IN-PLACE on out_n, shifted 16-pt FFT, unpack!
                                            auto run_r2_step4 = [&](size_t c_beg, size_t c_end) noexcept {
                                                for (size_t cs = c_beg; cs < c_end; ++cs) {
                                                    const uint32_t c = static_cast<uint32_t>(cs);
                                                    const CosetGroup& yg = y_groups[c];
                                                    const size_t row_off =
                                                        static_cast<size_t>(s4_y_coords[c] - s4_y_base) *
                                                        row_grp_bytes;
                                                    uint8_t* row_p[4]{};
                                                    const uint8_t* src_r[4]{};
                                                    for (uint32_t q = 0u;
                                                         q < FieldOps<GF>::kPlanes;
                                                         ++q) {
                                                        row_p[q] = out_n[q] + row_off;
                                                        src_r[q] = row_p[q];
                                                    }
                                                    if (inv_a4[c] != GF{1u}) {
                                                        FieldOps<GF>::scale_row(
                                                            kt, row_p, src_r, inv_a4[c], row_grp_bytes);
                                                    }
                                                    const PlaneSlab row_slab{
                                                        {row_p[0], row_p[1], row_p[2], row_p[3]}, s_str};
                                                    FieldOps<GF>::fft(
                                                        kt,
                                                        row_slab,
                                                        kStreamCosetLogSize,
                                                        static_cast<GF>(yg.shift_elem),
                                                        0u,
                                                        slab_len);
                                                    for (uint32_t t = 0u; t < yg.count; ++t) {
                                                        const uint32_t b = y_order[yg.start_off + t];
                                                        const uint32_t ring_slot =
                                                            static_cast<uint32_t>(u_seqs[b] & ring_mask);
                                                        const uint32_t u_slot = static_cast<uint32_t>(
                                                            u_seqs[b] & (kStreamCosetSize - 1u));
                                                        const size_t dst_row_off =
                                                            static_cast<size_t>(ring_slot) *
                                                                plane_stride +
                                                            b0;
                                                        const size_t src_row_off =
                                                            static_cast<size_t>(u_slot) * s_str;
                                                        if (full_both_4) {
                                                            for (uint32_t q = 0u;
                                                                 q < FieldOps<GF>::kPlanes;
                                                                 ++q) {
                                                                std::memcpy(src_planes[q] + dst_row_off,
                                                                            row_p[q] + src_row_off,
                                                                            slab_len);
                                                            }
                                                        } else {
                                                            uint8_t* dst_r[4]{};
                                                            const uint8_t* s_r[4]{};
                                                            for (uint32_t q = 0u;
                                                                 q < FieldOps<GF>::kPlanes;
                                                                 ++q) {
                                                                dst_r[q] = src_planes[q] + dst_row_off;
                                                                s_r[q] = row_p[q] + src_row_off;
                                                            }
                                                            FieldOps<GF>::scale_row(
                                                                kt, dst_r, s_r, r2_row_s[b], slab_len);
                                                        }
                                                    }
                                                }
                                            };
                                            if (parallel_for.enabled() && K_y4 >= 8u) {
                                                parallel_for.run(K_y4, run_r2_step4);
                                            } else {
                                                run_r2_step4(0u, K_y4);
                                            }
                                        }
                                        if (r2_ok) {
                                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagFastASolves);
                                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagS4TreeSolves);
                                            return Status::Ok;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Route 1: Adaptive V_b-Coset Compressed Cauchy Apply (b in [4, 14] + F'_u(y)!).
                // Compute partial-coset s_4-factored GF32 weights before rebuilding b > 4 groups!
                const GF* row_scale = nullptr;
                const GF* col_scale = nullptr;
                const GF* q_row_scale = nullptr;
                const GF* q_col_scale = nullptr;
                bool have_factored_gf32_weights = false;
                if constexpr (sizeof(GF) == 4u) {
                    if (!full_both_4) {
                        have_factored_gf32_weights =
                            try_s4_factored_weights_gf32(row_scale, col_scale);
                    }
                }

                const Workspace::Mark r1_mark = scratch.mark();
                uint32_t coset_P = 0u;
                uint32_t coset_mask = 0u;
                bool full_both = false;
                uint32_t tile_m = 0u;
                uint32_t tile_c = 0u;
                size_t slab_w = 0u;
                size_t s_stride = 0u;
                size_t coset_bytes = 0u;
                GF* tile_diffs = nullptr;
                GF* tile_inv = nullptr;
                GF* tile_mat = nullptr;
                uint8_t* c_buf[4]{};
                uint8_t* u_buf[4]{};

                for (;;) {
                    if (best_b > kStreamCosetLogSize) {
                        build_groups_for_dim(best_b, K_y, K_x, all_y_full, all_x_full, num_shared);
                    }

                    coset_P = uint32_t{1u} << best_b;
                    coset_mask = coset_P - 1u;
                    full_both = all_x_full && all_y_full && (num_shared == 0u);

                    const GF* cur_row_scale = have_factored_gf32_weights ? row_scale : nullptr;
                    const GF* cur_col_scale = have_factored_gf32_weights ? col_scale : nullptr;
                    const GF* cur_q_row_scale = nullptr;
                    const GF* cur_q_col_scale = nullptr;
                    Status setup_st = Status::Ok;

                    if (full_both) {
                        assert(K_x == K_y);
                        const uint32_t K = K_x;
                        GF* b_keys = scratch.alloc<GF>(K);
                        GF* a_keys = scratch.alloc<GF>(K);
                        if (b_keys == nullptr || a_keys == nullptr) {
                            setup_st = Status::WorkspaceTooSmall;
                        } else {
                            for (uint32_t k = 0u; k < K; ++k) {
                                b_keys[k] = static_cast<GF>(y_groups[k].s4_key);
                                a_keys[k] = static_cast<GF>(x_groups[k].s4_key);
                            }
                            setup_st = compute_weights_pair(
                                b_keys, a_keys, K, cur_q_row_scale, cur_q_col_scale);
                        }
                    } else if (!have_factored_gf32_weights) {
                        GF* y_arr = scratch.alloc<GF>(E);
                        GF* x_arr = scratch.alloc<GF>(E);
                        if (y_arr == nullptr || x_arr == nullptr) {
                            setup_st = Status::WorkspaceTooSmall;
                        } else {
                            for (uint32_t i = 0u; i < E; ++i) {
                                y_arr[i] = FieldOps<GF>::source_elem(u_seqs[i]);
                                x_arr[i] = static_cast<GF>(eqs[chosen_eqs[i]].x_elem);
                            }
                            setup_st = compute_weights_pair(
                                y_arr, x_arr, E, cur_row_scale, cur_col_scale);
                        }
                    }

                    if (is_ok(setup_st)) {
                        tile_m = best_tile_m;
                        tile_c = best_tile_c;
                        slab_w = best_slab_w;
                        if (best_b == kStreamCosetLogSize) {
                            tile_m = (K_x < kCauchyTileSize) ? K_x : kCauchyTileSize;
                            tile_c = (K_y < kCauchyTileSize) ? K_y : kCauchyTileSize;
                            const uint32_t max_tile = (tile_m > tile_c) ? tile_m : tile_c;
                            slab_w = (max_tile <= 16u) ? 256u : ((max_tile <= 32u) ? 128u : 64u);
                            if (plane_stride < slab_w) {
                                slab_w = plane_stride;
                            }
                        }
                        s_stride = slab_w;
                        coset_bytes = static_cast<size_t>(coset_P) * s_stride;

                        tile_diffs = nullptr;
                        tile_inv = nullptr;
                        if constexpr (sizeof(GF) == 4u) {
                            tile_diffs = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
                            tile_inv = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
                            if (tile_diffs == nullptr || tile_inv == nullptr) {
                                setup_st = Status::WorkspaceTooSmall;
                            }
                        }
                    }
                    if (is_ok(setup_st)) {
                        tile_mat = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
                        if (tile_mat == nullptr) {
                            setup_st = Status::WorkspaceTooSmall;
                        }
                    }
                    if (is_ok(setup_st)) {
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            c_buf[q] = scratch.alloc<uint8_t>(
                                static_cast<size_t>(tile_m) * coset_bytes, kWorkspaceAlignment);
                            u_buf[q] = scratch.alloc<uint8_t>(
                                static_cast<size_t>(tile_c) * coset_bytes, kWorkspaceAlignment);
                            if (c_buf[q] == nullptr || u_buf[q] == nullptr) {
                                setup_st = Status::WorkspaceTooSmall;
                                break;
                            }
                        }
                    }

                    if (is_ok(setup_st)) {
                        row_scale = cur_row_scale;
                        col_scale = cur_col_scale;
                        q_row_scale = cur_q_row_scale;
                        q_col_scale = cur_q_col_scale;
                        break;
                    }
                    if (setup_st == Status::WorkspaceTooSmall && best_b > kStreamCosetLogSize) {
                        // Locally self-contained `+0 B` fallback: rewind and retry at `b = 4`.
                        scratch.rewind(r1_mark);
                        best_b = kStreamCosetLogSize;
                        build_groups_for_dim(
                            kStreamCosetLogSize, K_y, K_x, all_y_full, all_x_full, num_shared);
                        continue;
                    }
                    return setup_st;
                }

                auto fill_coset_tile_mat = [&](GF* dst_mat,
                                               uint32_t c0,
                                               uint32_t nc,
                                               uint32_t m0,
                                               uint32_t nm) noexcept {
                    if constexpr (sizeof(GF) == 2u) {
                        const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                        if (full_both) {
                            uint32_t log_col[kCauchyTileSize];
                            for (uint32_t m = 0u; m < nm; ++m) {
                                log_col[m] = tbl.log_table[q_col_scale[m0 + m]];
                            }
                            for (uint32_t c = 0u; c < nc; ++c) {
                                const uint16_t bc = static_cast<uint16_t>(y_groups[c0 + c].s4_key);
                                const uint32_t log_rc = tbl.log_table[q_row_scale[c0 + c]];
                                uint16_t* dst_row = dst_mat + static_cast<size_t>(c) * nm;
                                for (uint32_t m = 0u; m < nm; ++m) {
                                    const uint16_t diff = static_cast<uint16_t>(
                                        bc ^ static_cast<uint16_t>(x_groups[m0 + m].s4_key));
                                    uint32_t s = log_rc + log_col[m];
                                    if (s >= kMod65535) {
                                        s -= kMod65535;
                                    }
                                    dst_row[m] = tbl.exp_table[s + kMod65535 -
                                                               static_cast<uint32_t>(tbl.log_table[diff])];
                                }
                            }
                        } else {
                            for (uint32_t c = 0u; c < nc; ++c) {
                                const uint16_t bc = static_cast<uint16_t>(y_groups[c0 + c].s4_key);
                                uint16_t* dst_row = dst_mat + static_cast<size_t>(c) * nm;
                                for (uint32_t m = 0u; m < nm; ++m) {
                                    const uint16_t diff = static_cast<uint16_t>(
                                        bc ^ static_cast<uint16_t>(x_groups[m0 + m].s4_key));
                                    dst_row[m] =
                                        (diff == 0u)
                                            ? uint16_t{0u}
                                            : tbl.exp_table[kMod65535 -
                                                            static_cast<uint32_t>(tbl.log_table[diff])];
                                }
                            }
                        }
                    } else {
                        const size_t mn = static_cast<size_t>(nc) * static_cast<size_t>(nm);
                        bool any_zero = false;
                        for (uint32_t c = 0u; c < nc; ++c) {
                            const GF bc = static_cast<GF>(y_groups[c0 + c].s4_key);
                            for (uint32_t m = 0u; m < nm; ++m) {
                                const GF d =
                                    FieldOps<GF>::add(bc, static_cast<GF>(x_groups[m0 + m].s4_key));
                                if (d == 0u) {
                                    any_zero = true;
                                    tile_diffs[static_cast<size_t>(c) * nm + m] = 1u;
                                } else {
                                    tile_diffs[static_cast<size_t>(c) * nm + m] = d;
                                }
                            }
                        }
                        if (full_both) {
                            const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                            FieldOps<GF>::batch_inv(tile_diffs, tile_inv, mn);
                            for (uint32_t c = 0u; c < nc; ++c) {
                                const uint32_t rc = q_row_scale[c0 + c];
                                for (uint32_t m = 0u; m < nm; ++m) {
                                    const size_t pos = static_cast<size_t>(c) * nm + m;
                                    dst_mat[pos] = gf32_mul_log_with_tables(
                                        gf32_mul_log_with_tables(rc, q_col_scale[m0 + m], tbl),
                                        tile_inv[pos],
                                        tbl);
                                }
                            }
                        } else {
                            FieldOps<GF>::batch_inv(tile_diffs, dst_mat, mn);
                            if (any_zero) {
                                for (uint32_t c = 0u; c < nc; ++c) {
                                    const GF bc = static_cast<GF>(y_groups[c0 + c].s4_key);
                                    for (uint32_t m = 0u; m < nm; ++m) {
                                        if (FieldOps<GF>::add(
                                                bc, static_cast<GF>(x_groups[m0 + m].s4_key)) ==
                                            0u) {
                                            dst_mat[static_cast<size_t>(c) * nm + m] = 0u;
                                        }
                                    }
                                }
                            }
                        }
                    }
                };

                const bool single_tile = (K_y <= tile_c && K_x <= tile_m);
                const bool single_x_tile = (K_x <= tile_m);
                GF* cached_tiles = nullptr;
                if (single_tile) {
                    fill_coset_tile_mat(tile_mat, 0u, K_y, 0u, K_x);
                } else if (static_cast<uint64_t>(K_y) * static_cast<uint64_t>(K_x) <= 16384ull) {
                    // D5: Opportunistically precompute all (c0, m0) scalar tiles ONCE outside the b0
                    // slab loop; if tight scratch denies the cache, fall back cleanly to `tile_mat`!
                    cached_tiles = scratch.alloc<GF>(static_cast<size_t>(K_y) * static_cast<size_t>(K_x));
                    if (cached_tiles != nullptr) {
                        for (uint32_t c0 = 0u; c0 < K_y; c0 += tile_c) {
                            const uint32_t nc = (K_y - c0 < tile_c) ? (K_y - c0) : tile_c;
                            for (uint32_t m0 = 0u; m0 < K_x; m0 += tile_m) {
                                const uint32_t nm = (K_x - m0 < tile_m) ? (K_x - m0) : tile_m;
                                GF* tile_dst = cached_tiles +
                                               static_cast<size_t>(c0) * static_cast<size_t>(K_x) +
                                               static_cast<size_t>(nc) * static_cast<size_t>(m0);
                                fill_coset_tile_mat(tile_dst, c0, nc, m0, nm);
                            }
                        }
                    }
                }
#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagFastASolves);
                CHEETAH_STREAM_DECODER_DIAG_INC(single_x_tile ? kDiagFastASingleXTile
                                                              : kDiagFastAMultiXTile);
                if (!single_tile) {
                    CHEETAH_STREAM_DECODER_DIAG_INC((cached_tiles != nullptr)
                                                        ? kDiagFastACachedTiles
                                                        : kDiagFastAUncachedTiles);
                }
                if (best_b > kStreamCosetLogSize) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagAdaptiveVbSolves);
                }
                if (num_shared > 0u) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagSharedCosetDeriv);
                }
                if (!full_both && E > 1024u) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagFastAPartialBigWeights);
                }
#endif

                auto pack_and_ifft_c_tile = [&](uint32_t m0,
                                                uint32_t nm,
                                                size_t b0,
                                                size_t slab_len) noexcept {
                    for (uint32_t m = 0u; m < nm; ++m) {
                        const CosetGroup& xg = x_groups[m0 + m];
                        const size_t m_off = static_cast<size_t>(m) * coset_bytes;
                        if (xg.count < coset_P) {
                            if (slab_len == s_stride) {
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    std::memset(c_buf[q] + m_off, 0, coset_bytes);
                                }
                            } else {
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    for (uint32_t slot_r = 0u; slot_r < coset_P; ++slot_r) {
                                        std::memset(c_buf[q] + m_off +
                                                        static_cast<size_t>(slot_r) * s_stride,
                                                    0,
                                                    slab_len);
                                    }
                                }
                            }
                        }
                        for (uint32_t t = 0u; t < xg.count; ++t) {
                            const uint32_t a = x_order[xg.start_off + t];
                            const uint32_t eq_idx = chosen_eqs[a];
                            const uint32_t slot_q = eqs[eq_idx].repair_coord & coset_mask;
                            const size_t dst_row_off =
                                m_off + static_cast<size_t>(slot_q) * s_stride;
                            if (full_both) {
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    std::memcpy(c_buf[q] + dst_row_off,
                                                eq_plane_row(eq_idx, q) + b0,
                                                slab_len);
                                }
                            } else {
                                uint8_t* dst_r[4]{};
                                const uint8_t* src_r[4]{};
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    dst_r[q] = c_buf[q] + dst_row_off;
                                    src_r[q] = eq_plane_row(eq_idx, q) + b0;
                                }
                                FieldOps<GF>::scale_row(kt, dst_r, src_r, col_scale[a], slab_len);
                            }
                        }
                        const PlaneSlab c_slab{
                            {c_buf[0] ? c_buf[0] + m_off : nullptr,
                             c_buf[1] ? c_buf[1] + m_off : nullptr,
                             c_buf[2] ? c_buf[2] + m_off : nullptr,
                             c_buf[3] ? c_buf[3] + m_off : nullptr},
                            s_stride};
                        FieldOps<GF>::ifft(kt,
                                           c_slab,
                                           best_b,
                                           static_cast<GF>(xg.shift_elem),
                                           0u,
                                           slab_len);
                    }
                };

                uint8_t* u_ptrs[4][kCauchyTileSize];
                const uint8_t* c_ptrs[4][kCauchyTileSize];

                for (size_t b0 = 0u; b0 < l_bytes; b0 += slab_w) {
                    const size_t slab_len =
                        (l_bytes - b0 < slab_w) ? (l_bytes - b0) : slab_w;
                    const bool full_slab = (slab_len == s_stride);

                    // D5: When K_x <= tile_m, pack + IFFT c_buf ONCE per b0 slab outside c0 loop!
                    if (single_x_tile) {
                        pack_and_ifft_c_tile(0u, K_x, b0, slab_len);
                    }

                    for (uint32_t c0 = 0u; c0 < K_y; c0 += tile_c) {
                        const uint32_t nc = (K_y - c0 < tile_c) ? (K_y - c0) : tile_c;

                        for (uint32_t m0 = 0u; m0 < K_x; m0 += tile_m) {
                            const uint32_t nm = (K_x - m0 < tile_m) ? (K_x - m0) : tile_m;
                            const GF* cur_mat = tile_mat;
                            if (cached_tiles != nullptr) {
                                cur_mat = cached_tiles +
                                          static_cast<size_t>(c0) * static_cast<size_t>(K_x) +
                                          static_cast<size_t>(nc) * static_cast<size_t>(m0);
                            } else if (!single_tile) {
                                fill_coset_tile_mat(tile_mat, c0, nc, m0, nm);
                            }

                            // Step 1: Pack (and pre-scale if !full_both) + shifted 2^b-pt IFFT per repair coset.
                            if (!single_x_tile) {
                                pack_and_ifft_c_tile(m0, nm, b0, slab_len);
                            }

                            // Step 2: Single nc x nm Cauchy matmul across all 2^b novel-basis channels!
                            if (full_slab) {
                                for (uint32_t c = 0u; c < nc; ++c) {
                                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                        u_ptrs[q][c] = u_buf[q] + static_cast<size_t>(c) * coset_bytes;
                                    }
                                }
                                for (uint32_t m = 0u; m < nm; ++m) {
                                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                        c_ptrs[q][m] = c_buf[q] + static_cast<size_t>(m) * coset_bytes;
                                    }
                                }
                                PlaneRows u_rows =
                                    (FieldOps<GF>::kPlanes == 2u)
                                        ? make_plane_rows2(u_ptrs[0], u_ptrs[1])
                                        : make_plane_rows4(u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3]);
                                ConstPlaneRows c_rows =
                                    (FieldOps<GF>::kPlanes == 2u)
                                        ? make_const_plane_rows2(c_ptrs[0], c_ptrs[1])
                                        : make_const_plane_rows4(
                                              c_ptrs[0], c_ptrs[1], c_ptrs[2], c_ptrs[3]);
                                run_matmul_slabs<GF>(kt,
                                                     u_rows,
                                                     nc,
                                                     c_rows,
                                                     nm,
                                                     cur_mat,
                                                     coset_bytes,
                                                     /*accumulate=*/(m0 > 0u),
                                                     parallel_for);
                            } else {
                                for (uint32_t j = 0u; j < coset_P; ++j) {
                                    const size_t j_off = static_cast<size_t>(j) * s_stride;
                                    for (uint32_t c = 0u; c < nc; ++c) {
                                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                            u_ptrs[q][c] =
                                                u_buf[q] + static_cast<size_t>(c) * coset_bytes + j_off;
                                        }
                                    }
                                    for (uint32_t m = 0u; m < nm; ++m) {
                                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                            c_ptrs[q][m] =
                                                c_buf[q] + static_cast<size_t>(m) * coset_bytes + j_off;
                                        }
                                    }
                                    PlaneRows u_rows =
                                        (FieldOps<GF>::kPlanes == 2u)
                                            ? make_plane_rows2(u_ptrs[0], u_ptrs[1])
                                            : make_plane_rows4(
                                                  u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3]);
                                    ConstPlaneRows c_rows =
                                        (FieldOps<GF>::kPlanes == 2u)
                                            ? make_const_plane_rows2(c_ptrs[0], c_ptrs[1])
                                            : make_const_plane_rows4(
                                                  c_ptrs[0], c_ptrs[1], c_ptrs[2], c_ptrs[3]);
                                    run_matmul_slabs<GF>(kt,
                                                         u_rows,
                                                         nc,
                                                         c_rows,
                                                         nm,
                                                         cur_mat,
                                                         slab_len,
                                                         /*accumulate=*/(m0 > 0u),
                                                         parallel_for);
                                }
                            }

                            // Step 2b (Wave D `4B.1`): Removable-singularity shared-coset derivative
                            // `F'_u(y)` in novel basis (pure XOR: c'[h] = XOR_{r: (h&2^r)==0} c[h|2^r])!
                            if (num_shared > 0u) {
                                uint32_t ci = 0u;
                                uint32_t mi = 0u;
                                while (ci < nc && mi < nm) {
                                    const uint32_t cb = y_groups[c0 + ci].base_coord;
                                    const uint32_t mb = x_groups[m0 + mi].base_coord;
                                    if (cb == mb) {
                                        const size_t c_off = static_cast<size_t>(ci) * coset_bytes;
                                        const size_t m_off = static_cast<size_t>(mi) * coset_bytes;
                                        for (uint32_t h = 0u; h < coset_P; ++h) {
                                            const size_t dst_row =
                                                c_off + static_cast<size_t>(h) * s_stride;
                                            for (uint32_t r = 0u; r < best_b; ++r) {
                                                const uint32_t bit = uint32_t{1u} << r;
                                                if ((h & bit) == 0u) {
                                                    const size_t src_row =
                                                        m_off +
                                                        static_cast<size_t>(h | bit) * s_stride;
                                                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes;
                                                         ++q) {
                                                        kt.xor_buf(u_buf[q] + dst_row,
                                                                   c_buf[q] + src_row,
                                                                   slab_len);
                                                    }
                                                }
                                            }
                                        }
                                        ++ci;
                                        ++mi;
                                    } else if (cb < mb) {
                                        ++ci;
                                    } else {
                                        ++mi;
                                    }
                                }
                            }
                        }

                        // Step 3: Shifted 2^b-pt FFT + unpack (and post-scale if !full_both) per source coset.
                        for (uint32_t c = 0u; c < nc; ++c) {
                            const CosetGroup& yg = y_groups[c0 + c];
                            const size_t c_off = static_cast<size_t>(c) * coset_bytes;
                            const PlaneSlab u_slab{
                                {u_buf[0] ? u_buf[0] + c_off : nullptr,
                                 u_buf[1] ? u_buf[1] + c_off : nullptr,
                                 u_buf[2] ? u_buf[2] + c_off : nullptr,
                                 u_buf[3] ? u_buf[3] + c_off : nullptr},
                                s_stride};
                            FieldOps<GF>::fft(kt,
                                              u_slab,
                                              best_b,
                                              static_cast<GF>(yg.shift_elem),
                                              0u,
                                              slab_len);
                            for (uint32_t t = 0u; t < yg.count; ++t) {
                                const uint32_t b = y_order[yg.start_off + t];
                                const uint32_t ring_slot = static_cast<uint32_t>(u_seqs[b] & ring_mask);
                                const uint32_t u_slot =
                                    static_cast<uint32_t>(u_seqs[b] & coset_mask);
                                const size_t dst_row_off =
                                    static_cast<size_t>(ring_slot) * plane_stride + b0;
                                const size_t src_row_off =
                                    c_off + static_cast<size_t>(u_slot) * s_stride;
                                if (full_both) {
                                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                        std::memcpy(src_planes[q] + dst_row_off,
                                                    u_buf[q] + src_row_off,
                                                    slab_len);
                                    }
                                } else {
                                    uint8_t* dst_r[4]{};
                                    const uint8_t* src_r[4]{};
                                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                        dst_r[q] = src_planes[q] + dst_row_off;
                                        src_r[q] = u_buf[q] + src_row_off;
                                    }
                                    FieldOps<GF>::scale_row(kt, dst_r, src_r, row_scale[b], slab_len);
                                }
                            }
                        }
                    }
                }
                return Status::Ok;
            }
        }

        // Direct 64x64 tiled SIMD Cauchy inverse (E < 32 or heavily scattered cosets where direct beats V_b/Tree).
        GF* y_arr = scratch.alloc<GF>(E);
        GF* x_arr = scratch.alloc<GF>(E);
        if (y_arr == nullptr || x_arr == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t i = 0u; i < E; ++i) {
            y_arr[i] = FieldOps<GF>::source_elem(u_seqs[i]);
            x_arr[i] = static_cast<GF>(eqs[chosen_eqs[i]].x_elem);
        }

        const GF* row_scale = nullptr;
        const GF* col_scale = nullptr;
        const Status wst = compute_weights_pair(y_arr, x_arr, E, row_scale, col_scale);
        if (!is_ok(wst)) {
            return wst;
        }

        GF* tile_diffs = nullptr;
        GF* tile_inv = nullptr;
        if constexpr (sizeof(GF) == 4u) {
            tile_diffs = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
            tile_inv = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
            if (tile_diffs == nullptr || tile_inv == nullptr) {
                return Status::WorkspaceTooSmall;
            }
        }
        GF* tile_mat = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
        if (tile_mat == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagDirectDenseSolves);

        uint8_t* dst_ptrs[4][kCauchyTileSize];
        const uint8_t* src_ptrs[4][kCauchyTileSize];

        for (uint32_t b0 = 0u; b0 < E; b0 += kCauchyTileSize) {
            const uint32_t nb = (E - b0 < kCauchyTileSize) ? (E - b0) : kCauchyTileSize;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t slot = static_cast<uint32_t>(u_seqs[b0 + b] & ring_mask);
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_ptrs[q][b] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                }
            }
            PlaneRows dst_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                    : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

            for (uint32_t a0 = 0u; a0 < E; a0 += kCauchyTileSize) {
                const uint32_t na = (E - a0 < kCauchyTileSize) ? (E - a0) : kCauchyTileSize;
                for (uint32_t a = 0u; a < na; ++a) {
                    const uint32_t eq_idx = chosen_eqs[a0 + a];
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        src_ptrs[q][a] = eq_plane_row(eq_idx, q);
                    }
                }
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);

                if constexpr (sizeof(GF) == 2u) {
                    const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                    uint32_t log_col[kCauchyTileSize];
                    for (uint32_t a = 0u; a < na; ++a) {
                        log_col[a] = tbl.log_table[col_scale[a0 + a]];
                    }
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint16_t yb = y_arr[b0 + b];
                        const uint32_t log_rb = tbl.log_table[row_scale[b0 + b]];
                        uint16_t* dst_row = tile_mat + static_cast<size_t>(b) * na;
                        for (uint32_t a = 0u; a < na; ++a) {
                            const uint16_t diff = static_cast<uint16_t>(x_arr[a0 + a] ^ yb);
                            uint32_t s = log_rb + log_col[a];
                            if (s >= kMod65535) {
                                s -= kMod65535;
                            }
                            dst_row[a] =
                                tbl.exp_table[s + kMod65535 -
                                              static_cast<uint32_t>(tbl.log_table[diff])];
                        }
                    }
                } else {
                    const size_t tile_n = static_cast<size_t>(nb) * static_cast<size_t>(na);
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const GF yb = y_arr[b0 + b];
                        for (uint32_t a = 0u; a < na; ++a) {
                            tile_diffs[static_cast<size_t>(b) * na + a] =
                                FieldOps<GF>::add(x_arr[a0 + a], yb);
                        }
                    }
                    FieldOps<GF>::batch_inv(tile_diffs, tile_inv, tile_n);
                    const Gf16LogExpTables& tbl = gf16_log_exp_tables();
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint32_t rb = row_scale[b0 + b];
                        for (uint32_t a = 0u; a < na; ++a) {
                            const size_t pos = static_cast<size_t>(b) * na + a;
                            tile_mat[pos] = gf32_mul_log_with_tables(
                                gf32_mul_log_with_tables(rb, col_scale[a0 + a], tbl),
                                tile_inv[pos],
                                tbl);
                        }
                    }
                }

                run_matmul_slabs<GF>(kt,
                                     dst_rows,
                                     nb,
                                     src_rows,
                                     na,
                                     tile_mat,
                                     l_bytes,
                                     /*accumulate=*/(a0 > 0u),
                                     parallel_for);
            }
        }

        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Shared Byte-Planar SIMD Gauss-Jordan RREF Core on [A (m x E) | T (m x m)]
    //   (Wave B-2B `R2-U1`, `#1111`, `#1126`, `#1134`)
    // ------------------------------------------------------------------------

    template <typename GF>
    uint32_t gauss_jordan_rref_simd(uint8_t* const A_p[4],
                                    size_t a_stride,
                                    uint8_t* const T_p[4],
                                    size_t t_stride,
                                    uint32_t m,
                                    uint32_t E,
                                    uint32_t* row_lo,
                                    uint32_t* row_hi,
                                    uint32_t* row_nnz,
                                    uint32_t* t_lo,
                                    uint32_t* t_hi,
                                    uint32_t* orig_eq,
                                    uint32_t* piv_col) noexcept {
        const KernelTable& kt = get_kernels();
        const uint32_t align_w = planar_align_width(kt);
        uint32_t rank = 0u;
        for (uint32_t col = 0u; col < E && rank < m; ++col) {
            uint32_t piv = kInvalidCoord;
            // Prefer previously accepted (tentative == 0) rows as pivots so an independent
            // accepted equation is never displaced into [rank, m) by a tentative new row.
            for (uint32_t r = rank; r < m; ++r) {
                if (col >= row_lo[r] && col < row_hi[r] &&
                    planar_get_elem<GF>(A_p, static_cast<size_t>(r) * a_stride, col) != 0u) {
                    if (eqs[orig_eq[r]].tentative == 0u) {
                        piv = r;
                        break;
                    }
                    if (piv == kInvalidCoord) {
                        piv = r;
                    }
                }
            }
            if (piv == kInvalidCoord) {
                continue;
            }

            if (piv != rank) {
                const size_t ra_off = static_cast<size_t>(rank) * a_stride;
                const size_t pa_off = static_cast<size_t>(piv) * a_stride;
                const uint32_t s_lo = std::min(row_lo[rank], row_lo[piv]);
                const uint32_t s_hi = std::max(row_hi[rank], row_hi[piv]);
                planar_swap_span<GF>(A_p, ra_off, pa_off, s_lo, s_hi);

                const size_t rt_off = static_cast<size_t>(rank) * t_stride;
                const size_t pt_off = static_cast<size_t>(piv) * t_stride;
                const uint32_t ts_lo = std::min(t_lo[rank], t_lo[piv]);
                const uint32_t ts_hi = std::max(t_hi[rank], t_hi[piv]);
                planar_swap_span<GF>(T_p, rt_off, pt_off, ts_lo, ts_hi);

                std::swap(row_lo[rank], row_lo[piv]);
                std::swap(row_hi[rank], row_hi[piv]);
                std::swap(row_nnz[rank], row_nnz[piv]);
                std::swap(t_lo[rank], t_lo[piv]);
                std::swap(t_hi[rank], t_hi[piv]);
                std::swap(orig_eq[rank], orig_eq[piv]);
            }

            const size_t piv_a_off = static_cast<size_t>(rank) * a_stride;
            const size_t piv_t_off = static_cast<size_t>(rank) * t_stride;
            const GF pval = planar_get_elem<GF>(A_p, piv_a_off, col);
            if (pval != GF{1u}) {
                const GF inv_p = FieldOps<GF>::inv(pval);
                // Scale full support INCLUDING pivot column (`#1134` P1-2: turns pval -> 1 via SIMD!).
                planar_scale_span<GF>(kt, align_w, A_p, piv_a_off, col, row_hi[rank], inv_p);
                planar_scale_span<GF>(kt, align_w, T_p, piv_t_off, t_lo[rank], t_hi[rank], inv_p);
            }
            row_lo[rank] = col;
            piv_col[rank] = col;

            const uint32_t p_hi = row_hi[rank];
            const uint32_t pt_lo = t_lo[rank];
            const uint32_t pt_hi = t_hi[rank];

            for (uint32_t r = 0u; r < m; ++r) {
                if (r == rank || col < row_lo[r] || col >= row_hi[r]) {
                    continue;
                }
                const size_t r_a_off = static_cast<size_t>(r) * a_stride;
                const GF factor = planar_get_elem<GF>(A_p, r_a_off, col);
                if (factor == 0u) {
                    continue;
                }
                const size_t r_t_off = static_cast<size_t>(r) * t_stride;
                // Eliminate full support INCLUDING pivot column (`factor ^ factor * 1 == 0` via SIMD!).
                planar_mul_add_span<GF>(
                    kt, align_w, A_p, r_a_off, A_p, piv_a_off, col, p_hi, factor);
                planar_mul_add_span<GF>(
                    kt, align_w, T_p, r_t_off, T_p, piv_t_off, pt_lo, pt_hi, factor);

                if (p_hi > row_hi[r]) {
                    row_hi[r] = p_hi;
                }
                row_nnz[r] =
                    planar_tighten_and_count_nnz<GF>(A_p, r_a_off, row_lo[r], row_hi[r]);

                if (pt_lo < t_lo[r]) {
                    t_lo[r] = pt_lo;
                }
                if (pt_hi > t_hi[r]) {
                    t_hi[r] = pt_hi;
                }
            }
            ++rank;
        }
        return rank;
    }

    // Verify that `sum_{j=t_lo[r]..t_hi[r)-1} T_p[dep_row, j] * eq_planes[comp_eqs[j].eq_idx] == 0`.
    template <typename GF>
    Status verify_dependent_rows_zero_planar(const uint8_t* const T_p[4],
                                             size_t t_stride,
                                             uint32_t rank,
                                             uint32_t m,
                                             const uint32_t* t_lo,
                                             const uint32_t* t_hi,
                                             const EqDesc* comp_eqs,
                                             Workspace& scratch,
                                             ParallelForFn parallel_for) noexcept {
        if (rank >= m) {
            return Status::Ok;
        }
        Workspace::Scope scope(scratch);
        uint8_t* check_p[4]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            check_p[q] = scratch.alloc<uint8_t>(plane_stride, kWorkspaceAlignment);
            if (check_p[q] == nullptr) {
                return Status::WorkspaceTooSmall;
            }
        }
        const KernelTable& kt = get_kernels();
        uint8_t* dst_single[4][1]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            dst_single[q][0] = check_p[q];
        }
        PlaneRows dst_rows =
            (FieldOps<GF>::kPlanes == 2u)
                ? make_plane_rows2(dst_single[0], dst_single[1])
                : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);

        const uint8_t* src_ptrs[4][kCauchyTileSize];
        GF tile_vec[kCauchyTileSize];
        for (uint32_t r = rank; r < m; ++r) {
            const uint32_t j_lo = t_lo[r];
            const uint32_t j_hi = t_hi[r];
            if (j_lo >= j_hi) {
                continue;
            }
            const size_t t_off = static_cast<size_t>(r) * t_stride;
            for (uint32_t j0 = j_lo; j0 < j_hi; j0 += kCauchyTileSize) {
                const uint32_t nj = (j_hi - j0 < kCauchyTileSize) ? (j_hi - j0) : kCauchyTileSize;
                for (uint32_t j = 0u; j < nj; ++j) {
                    tile_vec[j] = planar_get_elem<GF>(T_p, t_off, j0 + j);
                    const uint32_t eq_idx = comp_eqs[j0 + j].eq_idx;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        src_ptrs[q][j] = eq_plane_row(eq_idx, q);
                    }
                }
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                run_matmul_slabs<GF>(
                    kt, dst_rows, 1u, src_rows, nj, tile_vec, l_bytes, (j0 > j_lo), parallel_for);
            }
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                if (!is_buffer_zero(check_p[q], l_bytes)) {
                    return Status::InvalidArgument;
                }
            }
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3c-1a: Persistent Incremental Byte-Planar SIMD `[A | T]` RREF
    //   (Wave B-2B `R2-U1`, `#1111`, `#1126`, `#1134`)
    //   Eliminates O(E^4) rebuilds on 1-by-1 UDP & chunked staggered arrivals.
    // ------------------------------------------------------------------------

    template <typename GF>
    Status run_staircase_rref_persistent(const uint64_t* u_seqs,
                                         uint32_t E,
                                         const EqDesc* comp_eqs,
                                         uint32_t m,
                                         Deg1Queue& deg1_q,
                                         uint64_t* newly_recovered,
                                         uint32_t& num_newly_recovered,
                                         uint32_t newly_recovered_cap,
                                         bool& made_progress,
                                         bool& retired_any,
                                         Workspace& scratch,
                                         ParallelForFn parallel_for,
                                         bool* out_deferred_dep = nullptr) noexcept {
        assert(E > 0u);
        made_progress = false;
        retired_any = false;
        if (out_deferred_dep != nullptr) {
            *out_deferred_dep = false;
        }
        // NW-1 Hot/Cold Persistent RREF storage routing:
        //   - Keep `E <= 64` components in L1d-hot `hot_prref_*` (`16 KiB` GF16 / `32 KiB` GF32;
        //     `0` cold pages touched!). Because `prref_rank <= min(E, m) <= min(hot_prref_col_cap,
        //     prref_row_cap) == hot_prref_row_cap`, checking `E <= hot_prref_col_cap` keeps
        //     `E <= 64` hot even when `max_active_repairs < 64`.
        //   - Allocate scratch with target strides BEFORE any `prref` mutation so a
        //     `WorkspaceTooSmall` or disjoint cache miss never dirties `cold_prref_*` pages, and
        //     promote `hot -> cold` ONLY on a verified `cache_hit` (`kDiagPrrefRebuilds` preserved!).
        const bool want_hot = !has_cold_prref || (E <= hot_prref_col_cap);
        const size_t dst_a_stride = want_hot ? hot_prref_a_stride : cold_prref_a_stride;
        const size_t dst_t_stride = want_hot ? hot_prref_t_stride : cold_prref_t_stride;
        Workspace::Scope scope(scratch);

        uint8_t* seen_u = scratch.alloc_zeroed<uint8_t>(E);
        uint32_t* new_eqs = scratch.alloc<uint32_t>(m);
        uint32_t* dep_eqs = scratch.alloc<uint32_t>(m);
        uint8_t* dep_can_retire = scratch.alloc<uint8_t>(m);
        uint32_t* active_cols = scratch.alloc<uint32_t>(E);
        GF* row_diffs = scratch.alloc<GF>(E);
        GF* row_invs = scratch.alloc<GF>(E);
        uint32_t* singleton_rows = scratch.alloc<uint32_t>(E);
        uint64_t* solved_seqs = scratch.alloc<uint64_t>(E);
        uint32_t* sort_idx = scratch.alloc<uint32_t>(E);
        uint32_t* sorted_srows = scratch.alloc<uint32_t>(E);
        uint8_t* wA_p[4]{};
        uint8_t* wT_p[4]{};
        bool alloc_ok =
            (seen_u != nullptr && new_eqs != nullptr && dep_eqs != nullptr &&
             dep_can_retire != nullptr && active_cols != nullptr && row_diffs != nullptr &&
             row_invs != nullptr && singleton_rows != nullptr && solved_seqs != nullptr &&
             sort_idx != nullptr && sorted_srows != nullptr);
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes && alloc_ok; ++q) {
            wA_p[q] = scratch.alloc<uint8_t>(dst_a_stride, kWorkspaceAlignment);
            wT_p[q] = scratch.alloc<uint8_t>(dst_t_stride, kWorkspaceAlignment);
            if (wA_p[q] == nullptr || wT_p[q] == nullptr) {
                alloc_ok = false;
            }
        }
        if (!alloc_ok) {
            return Status::WorkspaceTooSmall;
        }

        // Exact cache-hit verification (`#1134` P0-2):
        //   1. All existing `prref_col_seq[0..prref_num_cols-1]` remain in `u_seqs[0..E-1]`.
        //   2. All existing `prref_basis_eq_idx/uid[0..prref_num_basis-1]` are in `comp_eqs[0..m-1]`,
        //      active, marked `in_prref`, and committed (`tentative == 0`).
        bool cache_hit = prref_valid && (prref_num_cols <= E) && (prref_num_basis <= m);
        if (cache_hit) {
            for (uint32_t c = 0u; c < prref_num_cols; ++c) {
                const uint64_t seq = prref_col_seq[c];
                const uint64_t* it = std::lower_bound(u_seqs, u_seqs + E, seq);
                if (it == u_seqs + E || *it != seq) {
                    cache_hit = false;
                    break;
                }
                const uint32_t pos = static_cast<uint32_t>(it - u_seqs);
                if (seen_u[pos] != 0u) {
                    cache_hit = false;
                    break;
                }
                seen_u[pos] = 1u;
            }
        }

        uint32_t num_new = 0u;
        if (cache_hit) {
            for (uint32_t r = 0u; r < m; ++r) {
                eqs[comp_eqs[r].eq_idx].tmp_mark = 1u;
            }
            for (uint32_t b = 0u; b < prref_num_basis; ++b) {
                const uint32_t b_idx = prref_basis_eq_idx[b];
                if (b_idx >= max_eqs || eqs[b_idx].active == 0u || eqs[b_idx].tmp_mark != 1u ||
                    eqs[b_idx].tentative != 0u || eqs[b_idx].uid != prref_basis_eq_uid[b] ||
                    eqs[b_idx].in_prref == 0u) {
                    cache_hit = false;
                    break;
                }
                eqs[b_idx].tmp_mark = 2u;
            }
            if (cache_hit) {
                // Collect remaining equations in `comp_eqs`, committed first then tentative (`P0-3`).
                for (int pass = 0; pass < 2; ++pass) {
                    const uint8_t want_tent = static_cast<uint8_t>(pass);
                    for (uint32_t r = 0u; r < m; ++r) {
                        const uint32_t eq_idx = comp_eqs[r].eq_idx;
                        if (eqs[eq_idx].tmp_mark == 1u && eqs[eq_idx].tentative == want_tent) {
                            new_eqs[num_new++] = eq_idx;
                        }
                    }
                }
            }
            for (uint32_t r = 0u; r < m; ++r) {
                eqs[comp_eqs[r].eq_idx].tmp_mark = 0u;
            }
        }

        if (cache_hit) {
            assert(!(!prref_is_hot && want_hot));
            if (prref_is_hot && !want_hot) {
                promote_hot_prref_to_cold();
            }
            assert(prref_a_stride == dst_a_stride && prref_t_stride == dst_t_stride);
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPrrefHits);
            // Append newly seen unknown columns to the right of existing columns (all existing rows
            // already hold strictly zero bytes in `[old_num_cols, prref_a_stride)`!).
            for (uint32_t i = 0u; i < E; ++i) {
                if (seen_u[i] == 0u) {
                    const uint32_t c = prref_num_cols++;
                    prref_col_seq[c] = u_seqs[i];
                    prref_col_y[c] = static_cast<uint32_t>(FieldOps<GF>::source_elem(u_seqs[i]));
                    prref_piv_row_for_col[c] = kInvalidCoord;
                }
            }
            assert(prref_num_cols == E);
            prref_min_col_seq = u_seqs[0];
            prref_max_col_seq = u_seqs[E - 1u];
        } else {
            invalidate_prref();
            bind_prref_storage(want_hot);
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPrrefRebuilds);
            prref_num_cols = E;
            prref_min_col_seq = u_seqs[0];
            prref_max_col_seq = u_seqs[E - 1u];
            for (uint32_t c = 0u; c < E; ++c) {
                prref_col_seq[c] = u_seqs[c];
                prref_col_y[c] = static_cast<uint32_t>(FieldOps<GF>::source_elem(u_seqs[c]));
                prref_piv_row_for_col[c] = kInvalidCoord;
            }
            num_new = 0u;
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t want_tent = static_cast<uint8_t>(pass);
                for (uint32_t r = 0u; r < m; ++r) {
                    const uint32_t eq_idx = comp_eqs[r].eq_idx;
                    if (eqs[eq_idx].tentative == want_tent) {
                        new_eqs[num_new++] = eq_idx;
                    }
                }
            }
        }

        // Clear `prref_valid` BEFORE mutating any tableau row (`#1134` P0-2): re-published ONLY
        // at verified success exit when `num_singletons == 0`.
        prref_valid = false;
        auto abort_prref = [&](Status err) noexcept -> Status {
            invalidate_prref();
            return err;
        };

        const KernelTable& kt = get_kernels();
        const uint32_t align_w = planar_align_width(kt);
        uint32_t num_dep = 0u;

        // Verify a newly reduced dependent row:
        //   `eq_planes[dep_eq] ^ sum_{j=wT_lo..wT_hi-1} wT[j] * eq_planes[basis_eq[j]] == 0`.
        auto verify_dep_working_row = [&](uint32_t dep_eq,
                                          uint32_t wT_lo,
                                          uint32_t wT_hi) noexcept -> Status {
            Workspace::Scope chk_scope(scratch);
            uint8_t* check_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                check_p[q] = scratch.alloc<uint8_t>(plane_stride, kWorkspaceAlignment);
                if (check_p[q] == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
                std::memcpy(check_p[q], eq_plane_row(dep_eq, q), l_bytes);
            }
            if (wT_lo < wT_hi) {
                uint8_t* dst_single[4][1]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_single[q][0] = check_p[q];
                }
                PlaneRows dst_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_plane_rows2(dst_single[0], dst_single[1])
                        : make_plane_rows4(dst_single[0], dst_single[1], dst_single[2], dst_single[3]);
                const uint8_t* src_ptrs[4][kCauchyTileSize];
                GF tile_vec[kCauchyTileSize];
                for (uint32_t j0 = wT_lo; j0 < wT_hi; j0 += kCauchyTileSize) {
                    const uint32_t nj =
                        (wT_hi - j0 < kCauchyTileSize) ? (wT_hi - j0) : kCauchyTileSize;
                    for (uint32_t j = 0u; j < nj; ++j) {
                        tile_vec[j] = planar_get_elem<GF>(wT_p, 0u, j0 + j);
                        const uint32_t b_eq = prref_basis_eq_idx[j0 + j];
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            src_ptrs[q][j] = eq_plane_row(b_eq, q);
                        }
                    }
                    ConstPlaneRows src_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                            : make_const_plane_rows4(
                                  src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                    run_matmul_slabs<GF>(
                        kt, dst_rows, 1u, src_rows, nj, tile_vec, l_bytes, true, parallel_for);
                }
            }
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                if (!is_buffer_zero(check_p[q], l_bytes)) {
                    return Status::InvalidArgument;
                }
            }
            return Status::Ok;
        };

        for (uint32_t k = 0u; k < num_new; ++k) {
            const uint32_t eq_idx = new_eqs[k];
            const Equation& cur_e = eqs[eq_idx];
            const GF x_r = static_cast<GF>(cur_e.x_elem);

            planar_zero_row<GF>(wA_p, 0u, prref_a_stride);
            planar_zero_row<GF>(wT_p, 0u, prref_t_stride);

            uint32_t n_act = 0u;
            uint32_t wA_lo = prref_num_cols;
            uint32_t wA_hi = 0u;
            for (uint32_t c = 0u; c < prref_num_cols; ++c) {
                const uint64_t seq = prref_col_seq[c];
                if (seq >= cur_e.win_start && seq < cur_e.win_end) {
                    active_cols[n_act] = c;
                    row_diffs[n_act] = FieldOps<GF>::add(x_r, static_cast<GF>(prref_col_y[c]));
                    ++n_act;
                    if (c < wA_lo) {
                        wA_lo = c;
                    }
                    if (c + 1u > wA_hi) {
                        wA_hi = c + 1u;
                    }
                }
            }
            FieldOps<GF>::batch_inv(row_diffs, row_invs, n_act);
            for (uint32_t j = 0u; j < n_act; ++j) {
                planar_set_elem<GF>(wA_p, 0u, active_cols[j], row_invs[j]);
            }

            // `cur_e`'s own unit coefficient is implicit during forward reduction (`#1134` P1-1)!
            uint32_t wT_lo = prref_num_basis;
            uint32_t wT_hi = 0u;
            if (wA_lo < wA_hi) {
                for (uint32_t c = wA_lo; c < wA_hi; ++c) {
                    const uint32_t pr = prref_piv_row_for_col[c];
                    if (pr == kInvalidCoord) {
                        continue;
                    }
                    const GF factor = planar_get_elem<GF>(wA_p, 0u, c);
                    if (factor == 0u) {
                        continue;
                    }
                    const size_t pr_a_off = static_cast<size_t>(pr) * prref_a_stride;
                    const size_t pr_t_off = static_cast<size_t>(pr) * prref_t_stride;
                    planar_mul_add_span<GF>(kt,
                                            align_w,
                                            wA_p,
                                            0u,
                                            prref_A_p,
                                            pr_a_off,
                                            prref_a_lo[pr],
                                            prref_a_hi[pr],
                                            factor);
                    planar_mul_add_span<GF>(kt,
                                            align_w,
                                            wT_p,
                                            0u,
                                            prref_T_p,
                                            pr_t_off,
                                            prref_t_lo[pr],
                                            prref_t_hi[pr],
                                            factor);
                    if (prref_a_hi[pr] > wA_hi) {
                        wA_hi = prref_a_hi[pr];
                    }
                    if (prref_t_lo[pr] < wT_lo) {
                        wT_lo = prref_t_lo[pr];
                    }
                    if (prref_t_hi[pr] > wT_hi) {
                        wT_hi = prref_t_hi[pr];
                    }
                }
            }

            const uint32_t w_nnz =
                (wA_lo < wA_hi) ? planar_tighten_and_count_nnz<GF>(wA_p, 0u, wA_lo, wA_hi) : 0u;

            if (w_nnz == 0u) {
                // Linearly dependent row: verify `T_dep * rhs == 0` under strict mode (`#1134` P0-3, `3A`)!
                if (cfg.verify_wire_consistency) {
                    const Status vst = verify_dep_working_row(eq_idx, wT_lo, wT_hi);
                    if (!is_ok(vst)) {
                        return abort_prref(vst);
                    }
                }
                // BUG-06 (`bug_hunt_B2` [B2-03]): Retire a dependent equation (tentative OR
                // committed) ONLY when every nonzero supporting basis row both satisfies
                // transaction safety AND has `first_unknown >= cur_first_unk`, so a newer
                // repair surviving future eviction is never discarded in favor of older rows!
                const uint64_t cur_first_unk =
                    find_first_unknown(cur_e.win_start, cur_e.win_end);
                uint8_t can_ret = 1u;
                for (uint32_t j = wT_lo; j < wT_hi; ++j) {
                    if (planar_get_elem<GF>(wT_p, 0u, j) == 0u) {
                        continue;
                    }
                    const Equation& sup = eqs[prref_basis_eq_idx[j]];
                    if ((cur_e.tentative == 0u && sup.tentative != 0u) ||
                        find_first_unknown(sup.win_start, sup.win_end) < cur_first_unk) {
                        can_ret = 0u;
                        break;
                    }
                }
                dep_eqs[num_dep] = eq_idx;
                dep_can_retire[num_dep] = can_ret;
                ++num_dep;
                continue;
            }

            // Linearly independent pivot row!
            assert(prref_rank < prref_row_cap && prref_num_basis < prref_row_cap);
            const uint32_t new_b = prref_num_basis;
            const uint32_t pc = wA_lo;
            planar_set_elem<GF>(wT_p, 0u, new_b, GF{1u});
            if (new_b < wT_lo) {
                wT_lo = new_b;
            }
            if (new_b + 1u > wT_hi) {
                wT_hi = new_b + 1u;
            }

            const GF pval = planar_get_elem<GF>(wA_p, 0u, pc);
            if (pval != GF{1u}) {
                const GF inv_p = FieldOps<GF>::inv(pval);
                planar_scale_span<GF>(kt, align_w, wA_p, 0u, wA_lo, wA_hi, inv_p);
                planar_scale_span<GF>(kt, align_w, wT_p, 0u, wT_lo, wT_hi, inv_p);
            }

            for (uint32_t r = 0u; r < prref_rank; ++r) {
                if (pc < prref_a_lo[r] || pc >= prref_a_hi[r]) {
                    continue;
                }
                const size_t r_a_off = static_cast<size_t>(r) * prref_a_stride;
                const GF factor = planar_get_elem<GF>(prref_A_p, r_a_off, pc);
                if (factor == 0u) {
                    continue;
                }
                const size_t r_t_off = static_cast<size_t>(r) * prref_t_stride;
                planar_mul_add_span<GF>(
                    kt, align_w, prref_A_p, r_a_off, wA_p, 0u, wA_lo, wA_hi, factor);
                planar_mul_add_span<GF>(
                    kt, align_w, prref_T_p, r_t_off, wT_p, 0u, wT_lo, wT_hi, factor);
                if (wA_hi > prref_a_hi[r]) {
                    prref_a_hi[r] = wA_hi;
                }
                prref_a_nnz[r] = planar_tighten_and_count_nnz<GF>(
                    prref_A_p, r_a_off, prref_a_lo[r], prref_a_hi[r]);
                if (wT_lo < prref_t_lo[r]) {
                    prref_t_lo[r] = wT_lo;
                }
                if (wT_hi > prref_t_hi[r]) {
                    prref_t_hi[r] = wT_hi;
                }
            }

            const size_t dst_a_off = static_cast<size_t>(prref_rank) * prref_a_stride;
            const size_t dst_t_off = static_cast<size_t>(prref_rank) * prref_t_stride;
            planar_copy_row<GF>(prref_A_p, dst_a_off, wA_p, 0u, prref_a_stride);
            planar_copy_row<GF>(prref_T_p, dst_t_off, wT_p, 0u, prref_t_stride);
            prref_piv_col[prref_rank] = pc;
            prref_piv_row_for_col[pc] = prref_rank;
            prref_a_lo[prref_rank] = wA_lo;
            prref_a_hi[prref_rank] = wA_hi;
            prref_a_nnz[prref_rank] = w_nnz;
            prref_t_lo[prref_rank] = wT_lo;
            prref_t_hi[prref_rank] = wT_hi;
            prref_basis_eq_idx[new_b] = eq_idx;
            prref_basis_eq_uid[new_b] = cur_e.uid;
            eqs[eq_idx].in_prref = 1u;
            ++prref_num_basis;
            ++prref_rank;
        }

        uint32_t num_singletons = 0u;
        for (uint32_t r = 0u; r < prref_rank; ++r) {
            if (prref_a_nnz[r] == 1u) {
                singleton_rows[num_singletons] = r;
                solved_seqs[num_singletons] = prref_col_seq[prref_piv_col[r]];
                sort_idx[num_singletons] = num_singletons;
                ++num_singletons;
            }
        }

        if (num_singletons > 1u) {
            std::sort(sort_idx, sort_idx + num_singletons, [&](uint32_t a, uint32_t b) noexcept {
                return solved_seqs[a] < solved_seqs[b];
            });
            for (uint32_t s = 0u; s < num_singletons; ++s) {
                sorted_srows[s] = singleton_rows[sort_idx[s]];
            }
            for (uint32_t s = 0u; s < num_singletons; ++s) {
                singleton_rows[s] = sorted_srows[s];
                solved_seqs[s] = prref_col_seq[prref_piv_col[sorted_srows[s]]];
            }
        }

        if (num_singletons > 0u) {
            // `#1134` P1-1: Preflight reconstruction tile + outer `verify_candidates_before_commit`
            // scratch BEFORE backing up evicted slots or writing the first candidate byte!
            const size_t tile_need =
                kWorkspaceAlignment +
                align_up(static_cast<size_t>(kCauchyTileSize) * kCauchyTileSize * sizeof(GF),
                         kWorkspaceAlignment);
            const size_t verify_need =
                kWorkspaceAlignment +
                static_cast<size_t>(FieldOps<GF>::kPlanes) *
                    align_up(plane_stride, kWorkspaceAlignment);
            const size_t post_need = (tile_need > verify_need) ? tile_need : verify_need;
            if (scratch.remaining() < post_need) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPrrefPostPreflightReject);
                return abort_prref(Status::WorkspaceTooSmall);
            }

            {
                Workspace::Scope mat_scope(scratch);
                GF* tile_mat = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
                if (tile_mat == nullptr) {
                    return abort_prref(Status::WorkspaceTooSmall);
                }
                uint8_t* dst_ptrs[4][kCauchyTileSize];
                const uint8_t* src_ptrs[4][kCauchyTileSize];

                for (uint32_t s0 = 0u; s0 < num_singletons; s0 += kCauchyTileSize) {
                    const uint32_t ns = (num_singletons - s0 < kCauchyTileSize)
                                            ? (num_singletons - s0)
                                            : kCauchyTileSize;
                    uint32_t j_lo = prref_num_basis;
                    uint32_t j_hi = 0u;
                    for (uint32_t s = 0u; s < ns; ++s) {
                        const uint32_t sr = singleton_rows[s0 + s];
                        if (prref_t_lo[sr] < j_lo) {
                            j_lo = prref_t_lo[sr];
                        }
                        if (prref_t_hi[sr] > j_hi) {
                            j_hi = prref_t_hi[sr];
                        }
                        const uint32_t slot = static_cast<uint32_t>(solved_seqs[s0 + s] & ring_mask);
                        if (!backup_evicted_slot_if_needed(slot)) {
                            return abort_prref(Status::CapacityExceeded);
                        }
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_ptrs[q][s] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                        }
                    }
                    if (j_lo >= j_hi) {
                        for (uint32_t s = 0u; s < ns; ++s) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                std::memset(dst_ptrs[q][s], 0, l_bytes);
                            }
                        }
                        continue;
                    }
#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
                    if (j_lo > 0u) {
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagRrefClampedLo);
                    }
#endif
                    PlaneRows dst_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    for (uint32_t j0 = j_lo; j0 < j_hi; j0 += kCauchyTileSize) {
#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
                        if (j0 > j_lo) {
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagRrefMultiTileRhs);
                        }
#endif
                        const uint32_t nj =
                            (j_hi - j0 < kCauchyTileSize) ? (j_hi - j0) : kCauchyTileSize;
                        for (uint32_t j = 0u; j < nj; ++j) {
                            const uint32_t eq_idx = prref_basis_eq_idx[j0 + j];
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][j] = eq_plane_row(eq_idx, q);
                            }
                        }
                        ConstPlaneRows src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);

                        for (uint32_t s = 0u; s < ns; ++s) {
                            const size_t sr_off =
                                static_cast<size_t>(singleton_rows[s0 + s]) * prref_t_stride;
                            GF* dst_row = tile_mat + static_cast<size_t>(s) * nj;
                            for (uint32_t j = 0u; j < nj; ++j) {
                                dst_row[j] = planar_get_elem<GF>(prref_T_p, sr_off, j0 + j);
                            }
                        }
                        run_matmul_slabs<GF>(kt,
                                             dst_rows,
                                             ns,
                                             src_rows,
                                             nj,
                                             tile_mat,
                                             l_bytes,
                                             /*accumulate=*/(j0 > j_lo),
                                             parallel_for);
                    }
                }
            }

            // Verify source padding + any active equations outside comp_eqs becoming deg-0
            // BEFORE retiring dependent rows or committing candidates!
            for (uint32_t r = 0u; r < m; ++r) {
                eqs[comp_eqs[r].eq_idx].tmp_mark = 1u;
            }
            const Status vst = verify_candidates_before_commit<GF>(
                solved_seqs, num_singletons, scratch, parallel_for);
            for (uint32_t r = 0u; r < m; ++r) {
                eqs[comp_eqs[r].eq_idx].tmp_mark = 0u;
            }
            if (!is_ok(vst)) {
                return abort_prref(vst);
            }
        }

        const uint32_t completed_rank = prref_rank;
        const uint32_t full_possible = (m < E) ? m : E;

        // Deferred retirement of verified dependent rows (`in_prref == 0u`, preserves live tableau!).
        for (uint32_t d = 0u; d < num_dep; ++d) {
            if (dep_can_retire[d] != 0u) {
                retire_equation(dep_eqs[d]);
                retired_any = true;
            } else if (out_deferred_dep != nullptr) {
                *out_deferred_dep = true;
            }
        }

        if (num_singletons > 0u) {
            invalidate_prref();
            const uint32_t wave_start = num_newly_recovered;
            for (uint32_t s = 0u; s < num_singletons; ++s) {
                mark_slot_known(solved_seqs[s]);
                ++stats.packets_recovered;
                assert(num_newly_recovered < newly_recovered_cap);
                if (num_newly_recovered < newly_recovered_cap) {
                    newly_recovered[num_newly_recovered++] = solved_seqs[s];
                }
            }
            const uint32_t wave_cnt = num_newly_recovered - wave_start;
            const Status cst = cancel_wave_known_from_equations<GF>(
                solved_seqs, num_singletons, wave_start, wave_cnt, deg1_q, parallel_for);
            if (!is_ok(cst)) {
                return cst;
            }
            made_progress = true;
        } else {
            prref_valid = true;
        }

        // Credit staircase pivot & singular-hold stats strictly AFTER dependent-row checks,
        // pre-write scratch preflight, candidate verification, and post-commit cancellation
        // succeed (`#1185` P1-1, `#1197` #1, `#1220` P1-1) so every error return is 100%
        // side-effect-free even on non-tentative drains!
        stats.stage3_staircase_pivots += completed_rank;
        if (completed_rank < full_possible) {
            ++stats.singular_holds;
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3c-1: 0-Masked Pivoted Gauss-Jordan (RREF) Staircase Solver
    //   Routes `E <= prref_col_cap && min(E, m) <= prref_row_cap` through the
    //   persistent incremental SIMD tableau; larger components (`E <= rref_limit`)
    //   run ephemeral byte-planar SIMD `[A | T]` banded RREF in `scratch`.
    // ------------------------------------------------------------------------

    template <typename GF>
    Status run_staircase_rref(const uint64_t* u_seqs,
                              uint32_t E,
                              const EqDesc* comp_eqs,
                              uint32_t m,
                              uint32_t comp_col_base,
                              Deg1Queue& deg1_q,
                              uint64_t* newly_recovered,
                              uint32_t& num_newly_recovered,
                              uint32_t newly_recovered_cap,
                              bool& made_progress,
                              bool& retired_any,
                              Workspace& scratch,
                              ParallelForFn parallel_for,
                              bool* out_deferred_dep = nullptr) noexcept {
        const uint32_t min_em = (m < E) ? m : E;
        if (E <= prref_col_cap && min_em <= prref_row_cap) {
            return run_staircase_rref_persistent<GF>(u_seqs,
                                                     E,
                                                     comp_eqs,
                                                     m,
                                                     deg1_q,
                                                     newly_recovered,
                                                     num_newly_recovered,
                                                     newly_recovered_cap,
                                                     made_progress,
                                                     retired_any,
                                                     scratch,
                                                     parallel_for,
                                                     out_deferred_dep);
        }

        made_progress = false;
        retired_any = false;
        if (out_deferred_dep != nullptr) {
            *out_deferred_dep = false;
        }
        Workspace::Scope scope(scratch);

        const size_t m_sz = static_cast<size_t>(m);
        const size_t a_stride = align_up(static_cast<size_t>(E), kWorkspaceAlignment);
        const size_t t_stride = align_up(m_sz, kWorkspaceAlignment);
        uint8_t* A_p[4]{};
        uint8_t* T_p[4]{};
        bool alloc_ok = true;
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            A_p[q] = scratch.alloc_zeroed<uint8_t>(m_sz * a_stride, kWorkspaceAlignment);
            T_p[q] = scratch.alloc_zeroed<uint8_t>(m_sz * t_stride, kWorkspaceAlignment);
            if (A_p[q] == nullptr || T_p[q] == nullptr) {
                alloc_ok = false;
            }
        }
        GF* y_arr = scratch.alloc<GF>(E);
        GF* row_diffs = scratch.alloc<GF>(E);
        GF* row_invs = scratch.alloc<GF>(E);
        uint32_t* row_lo = scratch.alloc<uint32_t>(m);
        uint32_t* row_hi = scratch.alloc<uint32_t>(m);
        uint32_t* row_nnz = scratch.alloc<uint32_t>(m);
        uint32_t* t_lo = scratch.alloc<uint32_t>(m);
        uint32_t* t_hi = scratch.alloc<uint32_t>(m);
        uint32_t* orig_eq = scratch.alloc<uint32_t>(m);
        uint32_t* piv_col = scratch.alloc<uint32_t>(m);
        uint32_t* singleton_rows = scratch.alloc<uint32_t>(E);
        uint64_t* solved_seqs = scratch.alloc<uint64_t>(E);
        if (!alloc_ok || y_arr == nullptr || row_diffs == nullptr || row_invs == nullptr ||
            row_lo == nullptr || row_hi == nullptr || row_nnz == nullptr || t_lo == nullptr ||
            t_hi == nullptr || orig_eq == nullptr || piv_col == nullptr ||
            singleton_rows == nullptr || solved_seqs == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t c = 0u; c < E; ++c) {
            y_arr[c] = FieldOps<GF>::source_elem(u_seqs[c]);
        }

        for (uint32_t r = 0u; r < m; ++r) {
            const uint32_t lo = comp_eqs[r].col_lo - comp_col_base;
            const uint32_t hi = comp_eqs[r].col_hi - comp_col_base;
            const uint32_t span = hi - lo;
            const GF x_r = static_cast<GF>(comp_eqs[r].x_elem);
            for (uint32_t j = 0u; j < span; ++j) {
                row_diffs[j] = FieldOps<GF>::add(x_r, y_arr[lo + j]);
            }
            FieldOps<GF>::batch_inv(row_diffs, row_invs, span);
            const size_t a_off = static_cast<size_t>(r) * a_stride;
            for (uint32_t j = 0u; j < span; ++j) {
                planar_set_elem<GF>(A_p, a_off, lo + j, row_invs[j]);
            }
            row_lo[r] = lo;
            row_hi[r] = hi;
            row_nnz[r] = span;
            planar_set_elem<GF>(T_p, static_cast<size_t>(r) * t_stride, r, GF{1u});
            t_lo[r] = r;
            t_hi[r] = r + 1u;
            orig_eq[r] = comp_eqs[r].eq_idx;
            piv_col[r] = kInvalidCoord;
        }

        const uint32_t rank = gauss_jordan_rref_simd<GF>(
            A_p, a_stride, T_p, t_stride, m, E, row_lo, row_hi, row_nnz, t_lo, t_hi, orig_eq, piv_col);

        const uint32_t full_possible = (m < E) ? m : E;

        // Verify all dependent rows satisfy T[r] * rhs == 0 under strict mode (`3A`) BEFORE publishing!
        if (rank < m && cfg.verify_wire_consistency) {
            const Status vst = verify_dependent_rows_zero_planar<GF>(
                T_p, t_stride, rank, m, t_lo, t_hi, comp_eqs, scratch, parallel_for);
            if (!is_ok(vst)) {
                return vst;
            }
        }

        uint32_t num_singletons = 0u;
        for (uint32_t r = 0u; r < rank; ++r) {
            const uint32_t pc = piv_col[r];
            if (row_nnz[r] == 1u) {
                singleton_rows[num_singletons] = r;
                solved_seqs[num_singletons] = u_seqs[pc];
                ++num_singletons;
            }
        }

        if (num_singletons > 0u) {
            const size_t tile_need =
                kWorkspaceAlignment +
                align_up(static_cast<size_t>(kCauchyTileSize) * kCauchyTileSize * sizeof(GF),
                         kWorkspaceAlignment);
            const size_t verify_need =
                kWorkspaceAlignment +
                static_cast<size_t>(FieldOps<GF>::kPlanes) *
                    align_up(plane_stride, kWorkspaceAlignment);
            const size_t post_need = (tile_need > verify_need) ? tile_need : verify_need;
            if (scratch.remaining() < post_need) {
                return Status::WorkspaceTooSmall;
            }

            {
                Workspace::Scope mat_scope(scratch);
                const KernelTable& kt = get_kernels();
                GF* tile_mat = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
                if (tile_mat == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
                uint8_t* dst_ptrs[4][kCauchyTileSize];
                const uint8_t* src_ptrs[4][kCauchyTileSize];

                for (uint32_t s0 = 0u; s0 < num_singletons; s0 += kCauchyTileSize) {
                    const uint32_t ns =
                        (num_singletons - s0 < kCauchyTileSize) ? (num_singletons - s0) : kCauchyTileSize;
                    uint32_t j_lo = m;
                    uint32_t j_hi = 0u;
                    for (uint32_t s = 0u; s < ns; ++s) {
                        const uint32_t sr = singleton_rows[s0 + s];
                        if (t_lo[sr] < j_lo) {
                            j_lo = t_lo[sr];
                        }
                        if (t_hi[sr] > j_hi) {
                            j_hi = t_hi[sr];
                        }
                        const uint32_t slot = static_cast<uint32_t>(solved_seqs[s0 + s] & ring_mask);
                        if (!backup_evicted_slot_if_needed(slot)) {
                            return Status::CapacityExceeded;
                        }
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_ptrs[q][s] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                        }
                    }
                    if (j_lo >= j_hi) {
                        for (uint32_t s = 0u; s < ns; ++s) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                std::memset(dst_ptrs[q][s], 0, l_bytes);
                            }
                        }
                        continue;
                    }
#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
                    if (j_lo > 0u) {
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagRrefClampedLo);
                    }
#endif
                    PlaneRows dst_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    for (uint32_t j0 = j_lo; j0 < j_hi; j0 += kCauchyTileSize) {
#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
                        if (j0 > j_lo) {
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagRrefMultiTileRhs);
                        }
#endif
                        const uint32_t nj = (j_hi - j0 < kCauchyTileSize) ? (j_hi - j0) : kCauchyTileSize;
                        for (uint32_t j = 0u; j < nj; ++j) {
                            const uint32_t eq_idx = comp_eqs[j0 + j].eq_idx;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][j] = eq_plane_row(eq_idx, q);
                            }
                        }
                        ConstPlaneRows src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);

                        for (uint32_t s = 0u; s < ns; ++s) {
                            const size_t t_off = static_cast<size_t>(singleton_rows[s0 + s]) * t_stride;
                            GF* dst_row = tile_mat + static_cast<size_t>(s) * nj;
                            for (uint32_t j = 0u; j < nj; ++j) {
                                dst_row[j] = planar_get_elem<GF>(T_p, t_off, j0 + j);
                            }
                        }
                        run_matmul_slabs<GF>(kt,
                                             dst_rows,
                                             ns,
                                             src_rows,
                                             nj,
                                             tile_mat,
                                             l_bytes,
                                             /*accumulate=*/(j0 > j_lo),
                                             parallel_for);
                    }
                }
            }

            // Verify source padding + any active equations outside comp_eqs becoming deg-0
            // BEFORE retiring dependent rows or committing candidates!
            for (uint32_t r = 0u; r < m; ++r) {
                eqs[comp_eqs[r].eq_idx].tmp_mark = 1u;
            }
            const Status vst =
                verify_candidates_before_commit<GF>(solved_seqs, num_singletons, scratch, parallel_for);
            for (uint32_t r = 0u; r < m; ++r) {
                eqs[comp_eqs[r].eq_idx].tmp_mark = 0u;
            }
            if (!is_ok(vst)) {
                return vst;
            }
        }

        if (rank < m) {
            for (uint32_t r = rank; r < m; ++r) {
                const uint32_t dep_eq = orig_eq[r];
                const uint64_t cur_first_unk =
                    find_first_unknown(eqs[dep_eq].win_start, eqs[dep_eq].win_end);
                // Defer retiring if dependence uses a tentative row (for committed dep_eq)
                // OR any supporting row with an earlier first unknown (`BUG-06` [B2-03])!
                bool can_retire = true;
                const size_t t_off = static_cast<size_t>(r) * t_stride;
                for (uint32_t j = t_lo[r]; j < t_hi[r]; ++j) {
                    const uint32_t sup_idx = comp_eqs[j].eq_idx;
                    if (sup_idx == dep_eq || planar_get_elem<GF>(T_p, t_off, j) == 0u) {
                        continue;
                    }
                    const Equation& sup = eqs[sup_idx];
                    if ((eqs[dep_eq].tentative == 0u && sup.tentative != 0u) ||
                        find_first_unknown(sup.win_start, sup.win_end) < cur_first_unk) {
                        can_retire = false;
                        break;
                    }
                }
                if (can_retire) {
                    retire_equation(dep_eq);
                    retired_any = true;
                } else if (out_deferred_dep != nullptr) {
                    *out_deferred_dep = true;
                }
            }
        }

        if (num_singletons > 0u) {
            const uint32_t wave_start = num_newly_recovered;
            for (uint32_t s = 0u; s < num_singletons; ++s) {
                mark_slot_known(solved_seqs[s]);
                ++stats.packets_recovered;
                assert(num_newly_recovered < newly_recovered_cap);
                if (num_newly_recovered < newly_recovered_cap) {
                    newly_recovered[num_newly_recovered++] = solved_seqs[s];
                }
            }
            const uint32_t wave_cnt = num_newly_recovered - wave_start;
            const Status cst = cancel_wave_known_from_equations<GF>(
                solved_seqs, num_singletons, wave_start, wave_cnt, deg1_q, parallel_for);
            if (!is_ok(cst)) {
                return cst;
            }
            made_progress = true;
        }
        // Credit staircase pivot & singular-hold stats strictly AFTER verification & commit succeed!
        stats.stage3_staircase_pivots += rank;
        if (rank < full_possible) {
            ++stats.singular_holds;
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3c-2: Multi-Block Closed-Form Schur Complement Cauchy Reduction
    //   Given a wide component [comp_col_base, comp_col_base + E) containing
    //   B >= 1 compatible identical-support Cauchy groups R_1^{(0..B-1)} with
    //   mutually non-interfering private column subsets C_1^{(b)} subseteq
    //   Private(b) = I_b \ Union_{b'!=b} I_{b'} (|C_1^{(b)}| = D_b,
    //   D_total = sum D_b, k_2 = E - D_total <= rref_limit):
    //   Because A_{11} = diag(C_{11}^{(0)}, ..., C_{11}^{(B-1)}) is EXACTLY
    //   block-diagonal, the Schur complement is the exact XOR over b = 0..B-1:
    //     S = A_{22} ^ XOR_b A_{21}^{(b)} (C_{11}^{(b)})^{-1} C_{12}^{(b)},
    //     T_2 b_2_tilde = T_2 b_2 ^ XOR_b (T_2 A_{21}^{(b)} (C_{11}^{(b)})^{-1}) b_1^{(b)}.
    //   Supports both full-rank multi-block wide staircases (P0 #1, e.g. 2050 pkts)
    //   and rectangular partial recoveries when m_2 < k_2 (P1 #6).
    // ------------------------------------------------------------------------

    template <typename GF>
    Status run_multi_schur_cauchy_rref(const uint64_t* u_seqs,
                                       uint32_t E,
                                       uint32_t comp_col_base,
                                       SchurBlock* blocks,
                                       uint32_t num_blocks,
                                       const uint32_t* cover_cnt,
                                       const uint32_t* r1_eqs,
                                       uint32_t D_total,
                                       const EqDesc* r2_descs,
                                       uint32_t m2,
                                       Deg1Queue& deg1_q,
                                       uint64_t* newly_recovered,
                                       uint32_t& num_newly_recovered,
                                       uint32_t newly_recovered_cap,
                                       bool& made_progress,
                                       bool& retired_any,
                                       Workspace& scratch,
                                       ParallelForFn parallel_for,
                                       bool* out_deferred_dep = nullptr) noexcept {
        made_progress = false;
        retired_any = false;
        if (out_deferred_dep != nullptr) {
            *out_deferred_dep = false;
        }
        const uint32_t k2 = E - D_total;
        if (num_blocks == 0u || D_total == 0u || k2 == 0u || m2 == 0u ||
            k2 > rref_limit || m2 > max_m_rref) {
            return Status::Ok;
        }

        uint32_t max_g_span = 0u;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            const uint32_t span = blocks[b].g_hi_rel - blocks[b].g_lo_rel;
            if (span > max_g_span) {
                max_g_span = span;
            }
        }

        Workspace::Scope schur_scope(scratch);

        // 1. Partition columns [0, E) into disjoint C_1^{(b)} subseteq Private(b)
        //    (picking D_b columns with fewest R_2 hits per block) and C_2 (k_2 cols).
        const size_t m2_sz = static_cast<size_t>(m2);
        const size_t k2_sz = static_cast<size_t>(k2);
        const size_t s_stride = align_up(k2_sz, kWorkspaceAlignment);
        int32_t* hit_diff = scratch.alloc_zeroed<int32_t>(E + 1u);
        uint32_t* col_hits = scratch.alloc<uint32_t>(E);
        uint32_t* g_cols = scratch.alloc<uint32_t>(max_g_span);
        uint8_t* is_c1 = scratch.alloc_zeroed<uint8_t>(E);
        uint32_t* c1_col = scratch.alloc<uint32_t>(D_total);
        uint32_t* c2_col = scratch.alloc<uint32_t>(k2);
        uint32_t* touched_c1 = scratch.alloc<uint32_t>(D_total);
        GF* y1 = scratch.alloc<GF>(D_total);
        GF* x1 = scratch.alloc<GF>(D_total);
        GF* y2 = scratch.alloc<GF>(k2);
        GF* u_scale = scratch.alloc_zeroed<GF>(D_total);
        GF* col_scale = scratch.alloc_zeroed<GF>(D_total);
        GF* v_scale = scratch.alloc_zeroed<GF>(k2);
        uint8_t* S_p[4]{};
        bool s_alloc_ok = true;
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            S_p[q] = scratch.alloc_zeroed<uint8_t>(m2_sz * s_stride, kWorkspaceAlignment);
            if (S_p[q] == nullptr) {
                s_alloc_ok = false;
            }
        }
        GF* row_diffs = scratch.alloc<GF>(k2);
        GF* row_invs = scratch.alloc<GF>(k2);
        if (!s_alloc_ok || hit_diff == nullptr || col_hits == nullptr || g_cols == nullptr ||
            is_c1 == nullptr || c1_col == nullptr || c2_col == nullptr || touched_c1 == nullptr ||
            y1 == nullptr || x1 == nullptr || y2 == nullptr || u_scale == nullptr ||
            col_scale == nullptr || v_scale == nullptr || row_diffs == nullptr ||
            row_invs == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t r = 0u; r < m2; ++r) {
            const uint32_t lo = r2_descs[r].col_lo - comp_col_base;
            const uint32_t hi = r2_descs[r].col_hi - comp_col_base;
            ++hit_diff[lo];
            --hit_diff[hi];
        }
        int32_t run_hits = 0;
        for (uint32_t c = 0u; c < E; ++c) {
            run_hits += hit_diff[c];
            col_hits[c] = static_cast<uint32_t>(run_hits);
        }

        uint32_t touched_cursor = 0u;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            SchurBlock& blk = blocks[b];
            uint32_t p_cnt = 0u;
            for (uint32_t c = blk.g_lo_rel; c < blk.g_hi_rel; ++c) {
                if (cover_cnt[c] == 1u) {
                    g_cols[p_cnt++] = c;
                }
            }
            assert(p_cnt >= blk.D);
            std::nth_element(g_cols, g_cols + blk.D, g_cols + p_cnt,
                             [&](uint32_t a, uint32_t c_idx) noexcept {
                                 if (col_hits[a] != col_hits[c_idx]) {
                                     return col_hits[a] < col_hits[c_idx];
                                 }
                                 return a < c_idx;
                             });
            std::sort(g_cols, g_cols + blk.D);

            blk.touched_off = touched_cursor;
            for (uint32_t i = 0u; i < blk.D; ++i) {
                const uint32_t c = g_cols[i];
                const uint32_t ci = blk.r1_off + i;
                is_c1[c] = 1u;
                c1_col[ci] = c;
                y1[ci] = FieldOps<GF>::source_elem(u_seqs[c]);
                x1[ci] = static_cast<GF>(eqs[r1_eqs[ci]].x_elem);
                if (col_hits[c] > 0u) {
                    touched_c1[touched_cursor++] = ci;
                }
            }
            blk.num_touched = touched_cursor - blk.touched_off;
        }

        uint32_t n2 = 0u;
        for (uint32_t c = 0u; c < E; ++c) {
            if (is_c1[c] == 0u) {
                c2_col[n2] = c;
                y2[n2] = FieldOps<GF>::source_elem(u_seqs[c]);
                ++n2;
            }
        }
        assert(n2 == k2);

        // 2. Initialize S = A_{22}.
        for (uint32_t r = 0u; r < m2; ++r) {
            const uint32_t lo = r2_descs[r].col_lo - comp_col_base;
            const uint32_t hi = r2_descs[r].col_hi - comp_col_base;
            const GF x_r = static_cast<GF>(r2_descs[r].x_elem);
            const uint32_t j_lo =
                static_cast<uint32_t>(std::lower_bound(c2_col, c2_col + k2, lo) - c2_col);
            const uint32_t j_hi =
                static_cast<uint32_t>(std::lower_bound(c2_col + j_lo, c2_col + k2, hi) - c2_col);
            const uint32_t span = j_hi - j_lo;
            for (uint32_t t = 0u; t < span; ++t) {
                row_diffs[t] = FieldOps<GF>::add(x_r, y2[j_lo + t]);
            }
            FieldOps<GF>::batch_inv(row_diffs, row_invs, span);
            const size_t s_off = static_cast<size_t>(r) * s_stride;
            for (uint32_t t = 0u; t < span; ++t) {
                planar_set_elem<GF>(S_p, s_off, j_lo + t, row_invs[t]);
            }
        }

        // 3. Per-block O(D_b log^2 D_b + k_2 log^2 D_b) Cauchy scaling & tiled S accumulation!
        //    Computes u_scale & col_scale for ALL blocks (so C_1 private-column back-substitution
        //    can recover determined private packets even when num_touched == 0!), while skipping
        //    tiled S accumulation whenever num_touched == 0 or v_scale == 0!
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            const SchurBlock& blk = blocks[b];
            const uint32_t D_b = blk.D;
            const uint32_t r1_off = blk.r1_off;
            bool any_block_v = false;

            {
                Workspace::Scope tree_scope(scratch);
                poly::SubproductTree<GF> tree_A1{};
                poly::SubproductTree<GF> tree_B1{};
                poly::SubproductTree<GF> tree_Y2{};
                GF* a1_y1 = scratch.alloc<GF>(D_b);
                GF* b1_dy1 = scratch.alloc<GF>(D_b);
                GF* b1_x1 = scratch.alloc<GF>(D_b);
                GF* a1_dx1 = scratch.alloc<GF>(D_b);
                GF* a1_y2 = scratch.alloc<GF>(k2);
                GF* b1_y2 = scratch.alloc<GF>(k2);
                GF* inv_tmp = scratch.alloc<GF>(D_b);
                GF* inv_y2 = scratch.alloc<GF>(k2);
                if (a1_y1 == nullptr || b1_dy1 == nullptr || b1_x1 == nullptr || a1_dx1 == nullptr ||
                    a1_y2 == nullptr || b1_y2 == nullptr || inv_tmp == nullptr || inv_y2 == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
                if (!FieldOps<GF>::build_subproduct_tree(x1 + r1_off, D_b, tree_A1, scratch) ||
                    !FieldOps<GF>::build_subproduct_tree(y1 + r1_off, D_b, tree_B1, scratch) ||
                    !FieldOps<GF>::build_subproduct_tree(y2, k2, tree_Y2, scratch)) {
                    return Status::WorkspaceTooSmall;
                }
                if (!FieldOps<GF>::eval_multipoint_with_tree(
                        tree_A1.root_poly(), tree_A1.root_poly_len(), tree_B1, a1_y1, scratch) ||
                    !FieldOps<GF>::eval_derivative_at_roots(tree_B1, b1_dy1, scratch) ||
                    !FieldOps<GF>::eval_multipoint_with_tree(
                        tree_B1.root_poly(), tree_B1.root_poly_len(), tree_A1, b1_x1, scratch) ||
                    !FieldOps<GF>::eval_derivative_at_roots(tree_A1, a1_dx1, scratch) ||
                    !FieldOps<GF>::eval_multipoint_with_tree(
                        tree_A1.root_poly(), tree_A1.root_poly_len(), tree_Y2, a1_y2, scratch) ||
                    !FieldOps<GF>::eval_multipoint_with_tree(
                        tree_B1.root_poly(), tree_B1.root_poly_len(), tree_Y2, b1_y2, scratch)) {
                    return Status::WorkspaceTooSmall;
                }

                FieldOps<GF>::batch_inv(b1_dy1, inv_tmp, D_b);
                for (uint32_t i = 0u; i < D_b; ++i) {
                    u_scale[r1_off + i] = FieldOps<GF>::mul(a1_y1[i], inv_tmp[i]);
                }
                FieldOps<GF>::batch_inv(a1_dx1, inv_tmp, D_b);
                for (uint32_t a = 0u; a < D_b; ++a) {
                    col_scale[r1_off + a] = FieldOps<GF>::mul(b1_x1[a], inv_tmp[a]);
                }
                FieldOps<GF>::batch_inv(a1_y2, inv_y2, k2);
                for (uint32_t j = 0u; j < k2; ++j) {
                    if (c2_col[j] >= blk.g_lo_rel && c2_col[j] < blk.g_hi_rel) {
                        v_scale[j] = FieldOps<GF>::mul(b1_y2[j], inv_y2[j]);
                        if (v_scale[j] != 0u) {
                            any_block_v = true;
                        }
                    } else {
                        v_scale[j] = 0u;  // Column j is structurally 0 in R_1^{(b)}!
                    }
                }
            }

            if (blk.num_touched == 0u || !any_block_v) {
                continue;
            }

            {
                Workspace::Scope accum_scope(scratch);
                GF* w_tile = scratch.alloc<GF>(m2_sz * kCauchyTileSize);
                GF* tile_a = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
                GF* tile_b = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
                if (w_tile == nullptr || tile_a == nullptr || tile_b == nullptr) {
                    return Status::WorkspaceTooSmall;
                }

                const uint32_t* blk_touched = touched_c1 + blk.touched_off;
                for (uint32_t i0 = 0u; i0 < blk.num_touched; i0 += kCauchyTileSize) {
                    const uint32_t ni = (blk.num_touched - i0 < kCauchyTileSize)
                                            ? (blk.num_touched - i0)
                                            : kCauchyTileSize;
                    for (uint32_t r = 0u; r < m2; ++r) {
                        const uint32_t lo = r2_descs[r].col_lo - comp_col_base;
                        const uint32_t hi = r2_descs[r].col_hi - comp_col_base;
                        const GF x_r = static_cast<GF>(r2_descs[r].x_elem);
                        GF* wr = w_tile + static_cast<size_t>(r) * ni;
                        uint32_t hit_ti[kCauchyTileSize];
                        GF d_buf[kCauchyTileSize];
                        GF inv_buf[kCauchyTileSize];
                        uint32_t nh = 0u;
                        for (uint32_t ti = 0u; ti < ni; ++ti) {
                            const uint32_t ci = blk_touched[i0 + ti];
                            const uint32_t col = c1_col[ci];
                            if (col >= lo && col < hi) {
                                hit_ti[nh] = ti;
                                d_buf[nh] = FieldOps<GF>::add(x_r, y1[ci]);
                                ++nh;
                            } else {
                                wr[ti] = 0u;
                            }
                        }
                        if (nh > 0u) {
                            FieldOps<GF>::batch_inv(d_buf, inv_buf, nh);
                            for (uint32_t h = 0u; h < nh; ++h) {
                                const uint32_t ti = hit_ti[h];
                                const uint32_t ci = blk_touched[i0 + ti];
                                wr[ti] = FieldOps<GF>::mul(u_scale[ci], inv_buf[h]);
                            }
                        }
                    }

                    for (uint32_t j0 = 0u; j0 < k2; j0 += kCauchyTileSize) {
                        const uint32_t nj =
                            (k2 - j0 < kCauchyTileSize) ? (k2 - j0) : kCauchyTileSize;
                        bool any_v = false;
                        for (uint32_t j = 0u; j < nj; ++j) {
                            if (v_scale[j0 + j] != 0u) {
                                any_v = true;
                                break;
                            }
                        }
                        if (!any_v) {
                            continue;
                        }
                        const size_t mn = static_cast<size_t>(ni) * static_cast<size_t>(nj);
                        for (uint32_t ti = 0u; ti < ni; ++ti) {
                            const GF yi = y1[blk_touched[i0 + ti]];
                            for (uint32_t j = 0u; j < nj; ++j) {
                                tile_a[static_cast<size_t>(ti) * nj + j] =
                                    (v_scale[j0 + j] != 0u) ? FieldOps<GF>::add(yi, y2[j0 + j])
                                                            : GF{0u};
                            }
                        }
                        FieldOps<GF>::batch_inv(tile_a, tile_b, mn);
                        for (uint32_t ti = 0u; ti < ni; ++ti) {
                            for (uint32_t j = 0u; j < nj; ++j) {
                                const size_t p = static_cast<size_t>(ti) * nj + j;
                                tile_b[p] = FieldOps<GF>::mul(tile_b[p], v_scale[j0 + j]);
                            }
                        }

                        for (uint32_t r = 0u; r < m2; ++r) {
                            const GF* wr = w_tile + static_cast<size_t>(r) * ni;
                            GF s_acc[kCauchyTileSize]{};
                            bool any_w = false;
                            for (uint32_t ti = 0u; ti < ni; ++ti) {
                                const GF wv = wr[ti];
                                if (wv == 0u) {
                                    continue;
                                }
                                any_w = true;
                                const GF* m_row = tile_b + static_cast<size_t>(ti) * nj;
                                for (uint32_t j = 0u; j < nj; ++j) {
                                    const GF mv = m_row[j];
                                    if (mv != 0u) {
                                        s_acc[j] =
                                            FieldOps<GF>::add(s_acc[j], FieldOps<GF>::mul(wv, mv));
                                    }
                                }
                            }
                            if (any_w) {
                                const size_t s_off = static_cast<size_t>(r) * s_stride;
                                for (uint32_t j = 0u; j < nj; ++j) {
                                    if (s_acc[j] != 0u) {
                                        planar_xor_elem<GF>(S_p, s_off, j0 + j, s_acc[j]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Phase 2: Allocate byte-planar T_2 + RREF metadata + RHS tiles (never overlaps tree_scope!).
        const size_t t2_stride = align_up(m2_sz, kWorkspaceAlignment);
        uint8_t* T2_p[4]{};
        bool t2_alloc_ok = true;
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            T2_p[q] = scratch.alloc_zeroed<uint8_t>(m2_sz * t2_stride, kWorkspaceAlignment);
            if (T2_p[q] == nullptr) {
                t2_alloc_ok = false;
            }
        }
        uint32_t* row_lo = scratch.alloc<uint32_t>(m2);
        uint32_t* row_hi = scratch.alloc<uint32_t>(m2);
        uint32_t* row_nnz = scratch.alloc<uint32_t>(m2);
        uint32_t* t_lo = scratch.alloc<uint32_t>(m2);
        uint32_t* t_hi = scratch.alloc<uint32_t>(m2);
        uint32_t* orig_eq = scratch.alloc<uint32_t>(m2);
        uint32_t* piv_col = scratch.alloc<uint32_t>(m2);
        uint32_t* singleton_rows = scratch.alloc<uint32_t>(k2);
        uint64_t* solved_seqs = scratch.alloc<uint64_t>(E);
        GF* w_vec = scratch.alloc<GF>(m2);
        GF* tile_a = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
        GF* tile_b = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
        GF* tile_c = scratch.alloc<GF>(kCauchyTileSize * kCauchyTileSize);
        if (!t2_alloc_ok || row_lo == nullptr || row_hi == nullptr || row_nnz == nullptr ||
            t_lo == nullptr || t_hi == nullptr || orig_eq == nullptr || piv_col == nullptr ||
            singleton_rows == nullptr || solved_seqs == nullptr || w_vec == nullptr ||
            tile_a == nullptr || tile_b == nullptr || tile_c == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t r = 0u; r < m2; ++r) {
            uint32_t lo = 0u;
            uint32_t hi = k2;
            row_nnz[r] =
                planar_tighten_and_count_nnz<GF>(S_p, static_cast<size_t>(r) * s_stride, lo, hi);
            row_lo[r] = lo;
            row_hi[r] = hi;
            planar_set_elem<GF>(T2_p, static_cast<size_t>(r) * t2_stride, r, GF{1u});
            t_lo[r] = r;
            t_hi[r] = r + 1u;
            orig_eq[r] = r2_descs[r].eq_idx;
            piv_col[r] = kInvalidCoord;
        }

        // Exact byte-planar SIMD RREF on [S | T_2].
        const uint32_t rank = gauss_jordan_rref_simd<GF>(
            S_p, s_stride, T2_p, t2_stride, m2, k2, row_lo, row_hi, row_nnz, t_lo, t_hi, orig_eq, piv_col);

        const uint32_t full_possible = (m2 < k2) ? m2 : k2;

        const KernelTable& kt = get_kernels();

        // Helper: apply exact multi-block Schur RHS combination for `n_rows` weight vectors
        // (either planar rows `T2_p[t_row_indices[0..n_rows-1]]` or a single `single_w_vec`)
        // into `dst_ptrs[q][0..n_rows-1]` via 64x64 tiled SIMD matmul over R_2 and all R_1^{(b)}!
        auto apply_schur_rhs_rows = [&](const uint32_t* t_row_indices,
                                        const GF* single_w_vec,
                                        uint32_t n_rows,
                                        uint8_t* const dst_ptrs[4][kCauchyTileSize],
                                        bool accum_initial) noexcept {
            PlaneRows dst_rows =
                (FieldOps<GF>::kPlanes == 2u)
                    ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                    : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);
            const uint8_t* src_ptrs[4][kCauchyTileSize];

            // Part A: T_rows * b_2
            for (uint32_t j0 = 0u; j0 < m2; j0 += kCauchyTileSize) {
                const uint32_t nj = (m2 - j0 < kCauchyTileSize) ? (m2 - j0) : kCauchyTileSize;
                for (uint32_t j = 0u; j < nj; ++j) {
                    const uint32_t eq_idx = r2_descs[j0 + j].eq_idx;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        src_ptrs[q][j] = eq_plane_row(eq_idx, q);
                    }
                }
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                for (uint32_t s = 0u; s < n_rows; ++s) {
                    GF* dst_row = tile_c + static_cast<size_t>(s) * nj;
                    if (t_row_indices != nullptr) {
                        const size_t t_off = static_cast<size_t>(t_row_indices[s]) * t2_stride;
                        for (uint32_t j = 0u; j < nj; ++j) {
                            dst_row[j] = planar_get_elem<GF>(T2_p, t_off, j0 + j);
                        }
                    } else {
                        std::memcpy(dst_row, single_w_vec + j0, nj * sizeof(GF));
                    }
                }
                run_matmul_slabs<GF>(kt,
                                     dst_rows,
                                     n_rows,
                                     src_rows,
                                     nj,
                                     tile_c,
                                     l_bytes,
                                     (accum_initial || j0 > 0u),
                                     parallel_for);
            }

            // Part B: XOR_{b=0..num_blocks-1} (T_rows * A_{21}^{(b)} * (C_{11}^{(b)})^{-1}) * b_1^{(b)}
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                const SchurBlock& blk = blocks[b];
                if (blk.num_touched == 0u) {
                    continue;
                }
                const uint32_t* blk_touched = touched_c1 + blk.touched_off;
                const uint32_t r1_off = blk.r1_off;
                const uint32_t D_b = blk.D;

                for (uint32_t i0 = 0u; i0 < blk.num_touched; i0 += kCauchyTileSize) {
                    const uint32_t ni = (blk.num_touched - i0 < kCauchyTileSize)
                                            ? (blk.num_touched - i0)
                                            : kCauchyTileSize;
                    std::memset(tile_a, 0, static_cast<size_t>(n_rows) * ni * sizeof(GF));
                    for (uint32_t r = 0u; r < m2; ++r) {
                        const uint32_t lo = r2_descs[r].col_lo - comp_col_base;
                        const uint32_t hi = r2_descs[r].col_hi - comp_col_base;
                        const GF x_r = static_cast<GF>(r2_descs[r].x_elem);
                        uint32_t hit_ti[kCauchyTileSize];
                        GF d_buf[kCauchyTileSize];
                        GF inv_buf[kCauchyTileSize];
                        uint32_t nh = 0u;
                        for (uint32_t ti = 0u; ti < ni; ++ti) {
                            const uint32_t ci = blk_touched[i0 + ti];
                            const uint32_t col = c1_col[ci];
                            if (col >= lo && col < hi) {
                                hit_ti[nh] = ti;
                                d_buf[nh] = FieldOps<GF>::add(x_r, y1[ci]);
                                ++nh;
                            }
                        }
                        if (nh == 0u) {
                            continue;
                        }
                        FieldOps<GF>::batch_inv(d_buf, inv_buf, nh);
                        for (uint32_t h = 0u; h < nh; ++h) {
                            const uint32_t ci = blk_touched[i0 + hit_ti[h]];
                            inv_buf[h] = FieldOps<GF>::mul(u_scale[ci], inv_buf[h]);
                        }
                        for (uint32_t s = 0u; s < n_rows; ++s) {
                            const GF tv = (t_row_indices != nullptr)
                                              ? planar_get_elem<GF>(
                                                    T2_p,
                                                    static_cast<size_t>(t_row_indices[s]) * t2_stride,
                                                    r)
                                              : single_w_vec[r];
                            if (tv == 0u) {
                                continue;
                            }
                            GF* q_row = tile_a + static_cast<size_t>(s) * ni;
                            for (uint32_t h = 0u; h < nh; ++h) {
                                const uint32_t ti = hit_ti[h];
                                q_row[ti] =
                                    FieldOps<GF>::add(q_row[ti], FieldOps<GF>::mul(tv, inv_buf[h]));
                            }
                        }
                    }

                    for (uint32_t a0 = 0u; a0 < D_b; a0 += kCauchyTileSize) {
                        const uint32_t na =
                            (D_b - a0 < kCauchyTileSize) ? (D_b - a0) : kCauchyTileSize;
                        const size_t nia = static_cast<size_t>(ni) * static_cast<size_t>(na);
                        GF diff_tmp[kCauchyTileSize * kCauchyTileSize];
                        for (uint32_t ti = 0u; ti < ni; ++ti) {
                            const GF yi = y1[blk_touched[i0 + ti]];
                            for (uint32_t a = 0u; a < na; ++a) {
                                diff_tmp[static_cast<size_t>(ti) * na + a] =
                                    FieldOps<GF>::add(x1[r1_off + a0 + a], yi);
                            }
                        }
                        FieldOps<GF>::batch_inv(diff_tmp, tile_b, nia);

                        std::memset(tile_c, 0, static_cast<size_t>(n_rows) * na * sizeof(GF));
                        for (uint32_t s = 0u; s < n_rows; ++s) {
                            const GF* q_row = tile_a + static_cast<size_t>(s) * ni;
                            GF* k_row = tile_c + static_cast<size_t>(s) * na;
                            for (uint32_t ti = 0u; ti < ni; ++ti) {
                                const GF qv = q_row[ti];
                                if (qv == 0u) {
                                    continue;
                                }
                                const GF* iv_row = tile_b + static_cast<size_t>(ti) * na;
                                for (uint32_t a = 0u; a < na; ++a) {
                                    k_row[a] = FieldOps<GF>::add(k_row[a],
                                                                 FieldOps<GF>::mul(qv, iv_row[a]));
                                }
                            }
                            for (uint32_t a = 0u; a < na; ++a) {
                                k_row[a] = FieldOps<GF>::mul(k_row[a], col_scale[r1_off + a0 + a]);
                            }
                        }

                        for (uint32_t a = 0u; a < na; ++a) {
                            const uint32_t eq_idx = r1_eqs[r1_off + a0 + a];
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][a] = eq_plane_row(eq_idx, q);
                            }
                        }
                        ConstPlaneRows src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(
                            kt, dst_rows, n_rows, src_rows, na, tile_c, l_bytes, true, parallel_for);
                    }
                }
            }
        };

        // 5. Verify consistency of any dependent rows in batched tiles under strict mode (`3A`)!
        if (rank < m2 && cfg.verify_wire_consistency) {
            Workspace::Scope chk_scope(scratch);
            const uint32_t chk_batch =
                (plane_stride > 4096u) ? 4u : ((plane_stride > 1024u) ? 16u : kCauchyTileSize);
            uint8_t* chk_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                chk_p[q] = scratch.alloc<uint8_t>(
                    static_cast<size_t>(chk_batch) * plane_stride, kWorkspaceAlignment);
                if (chk_p[q] == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
            }
            uint8_t* chk_dst[4][kCauchyTileSize]{};
            for (uint32_t s = 0u; s < chk_batch; ++s) {
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    chk_dst[q][s] = chk_p[q] + static_cast<size_t>(s) * plane_stride;
                }
            }
            uint32_t dep_rows[kCauchyTileSize];
            for (uint32_t r0 = rank; r0 < m2; r0 += chk_batch) {
                const uint32_t nr = (m2 - r0 < chk_batch) ? (m2 - r0) : chk_batch;
                for (uint32_t s = 0u; s < nr; ++s) {
                    dep_rows[s] = r0 + s;
                }
                apply_schur_rhs_rows(dep_rows, nullptr, nr, chk_dst, false);
                for (uint32_t s = 0u; s < nr; ++s) {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        if (!is_buffer_zero(chk_dst[q][s], l_bytes)) {
                            return Status::InvalidArgument;
                        }
                    }
                }
            }
        }

        // 6. Extract singletons in C_2 (and, if none, uniquely determined private columns in C_1
        //    by reducing D_1 = C_{11}^{-1}(b_1 + C_{12} D_2) against RREF [S | T_2], P1 #1!).
        uint32_t num_solved = 0u;
        for (uint32_t r = 0u; r < rank; ++r) {
            const uint32_t pc = piv_col[r];
            if (row_nnz[r] == 1u) {
                singleton_rows[num_solved] = r;
                solved_seqs[num_solved] = u_seqs[c2_col[pc]];
                ++num_solved;
            }
        }

        const size_t verify_need =
            kWorkspaceAlignment +
            static_cast<size_t>(FieldOps<GF>::kPlanes) * align_up(plane_stride, kWorkspaceAlignment);

        if (num_solved > 0u) {
            if (scratch.remaining() < verify_need) {
                return Status::WorkspaceTooSmall;
            }
            uint8_t* dst_ptrs[4][kCauchyTileSize]{};
            for (uint32_t s0 = 0u; s0 < num_solved; s0 += kCauchyTileSize) {
                const uint32_t ns =
                    (num_solved - s0 < kCauchyTileSize) ? (num_solved - s0) : kCauchyTileSize;
                for (uint32_t s = 0u; s < ns; ++s) {
                    const uint32_t slot = static_cast<uint32_t>(solved_seqs[s0 + s] & ring_mask);
                    if (!backup_evicted_slot_if_needed(slot)) {
                        return Status::CapacityExceeded;
                    }
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        dst_ptrs[q][s] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                    }
                }
                apply_schur_rhs_rows(singleton_rows + s0, nullptr, ns, dst_ptrs, false);
            }
        } else if (rank > 0u && rank < k2) {
            // Rectangular Schur partial recovery for private C_1 columns (Astra P1 #1):
            // Reduce M^{(b)} = (C_{11}^{(b)})^{-1} C_{12}^{(b)} against pivot rows of S!
            uint8_t is_piv_col[kMaxRrefUnknowns]{};
            for (uint32_t r = 0u; r < rank; ++r) {
                is_piv_col[piv_col[r]] = 1u;
            }
            uint32_t free_cols[kMaxRrefUnknowns];
            uint32_t num_free_cols = 0u;
            for (uint32_t j = 0u; j < k2; ++j) {
                if (is_piv_col[j] == 0u) {
                    free_cols[num_free_cols++] = j;
                }
            }

            uint32_t hit_piv_rows[kMaxRrefUnknowns];
            GF alpha_buf[kMaxRrefUnknowns];
            GF diff_buf[kMaxRrefUnknowns];
            GF inv_buf[kMaxRrefUnknowns];

            for (uint32_t b = 0u; b < num_blocks; ++b) {
                const SchurBlock& blk = blocks[b];
                const uint32_t r1_off = blk.r1_off;
                const uint32_t D_b = blk.D;

                if (num_blocks > 1u) {
                    for (uint32_t j = 0u; j < k2; ++j) {
                        if (c2_col[j] >= blk.g_lo_rel && c2_col[j] < blk.g_hi_rel) {
                            const GF yj = y2[j];
                            GF num = 1u;
                            GF den = 1u;
                            for (uint32_t k = 0u; k < D_b; ++k) {
                                num = FieldOps<GF>::mul(num, FieldOps<GF>::add(yj, y1[r1_off + k]));
                                den = FieldOps<GF>::mul(den, FieldOps<GF>::add(yj, x1[r1_off + k]));
                            }
                            v_scale[j] = num;
                            row_diffs[j] = den;
                        } else {
                            v_scale[j] = 0u;
                            row_diffs[j] = 0u;
                        }
                    }
                    FieldOps<GF>::batch_inv(row_diffs, row_invs, k2);
                    for (uint32_t j = 0u; j < k2; ++j) {
                        v_scale[j] = FieldOps<GF>::mul(v_scale[j], row_invs[j]);
                    }
                }

                uint32_t num_hit_pivs = 0u;
                for (uint32_t r = 0u; r < rank; ++r) {
                    if (v_scale[piv_col[r]] != 0u) {
                        hit_piv_rows[num_hit_pivs++] = r;
                    }
                }
                if (num_hit_pivs == 0u) {
                    continue;
                }

                for (uint32_t i = 0u; i < D_b; ++i) {
                    const uint32_t ci = r1_off + i;
                    const GF yi = y1[ci];
                    const GF ui = u_scale[ci];
                    for (uint32_t p = 0u; p < num_hit_pivs; ++p) {
                        const uint32_t pc = piv_col[hit_piv_rows[p]];
                        diff_buf[p] = FieldOps<GF>::add(yi, y2[pc]);
                    }
                    FieldOps<GF>::batch_inv(diff_buf, inv_buf, num_hit_pivs);
                    for (uint32_t p = 0u; p < num_hit_pivs; ++p) {
                        const uint32_t pc = piv_col[hit_piv_rows[p]];
                        alpha_buf[p] =
                            FieldOps<GF>::mul(FieldOps<GF>::mul(ui, v_scale[pc]), inv_buf[p]);
                    }

                    bool determined = true;
                    for (uint32_t f = 0u; f < num_free_cols; ++f) {
                        const uint32_t j = free_cols[f];
                        GF red = (v_scale[j] != 0u)
                                     ? FieldOps<GF>::mul(FieldOps<GF>::mul(ui, v_scale[j]),
                                                         FieldOps<GF>::inv(FieldOps<GF>::add(yi, y2[j])))
                                     : GF{0u};
                        for (uint32_t p = 0u; p < num_hit_pivs; ++p) {
                            const uint32_t r = hit_piv_rows[p];
                            if (j >= row_lo[r] && j < row_hi[r]) {
                                const GF sv =
                                    planar_get_elem<GF>(S_p, static_cast<size_t>(r) * s_stride, j);
                                if (sv != 0u) {
                                    red = FieldOps<GF>::add(red, FieldOps<GF>::mul(alpha_buf[p], sv));
                                }
                            }
                        }
                        if (red != 0u) {
                            determined = false;
                            break;
                        }
                    }
                    if (!determined) {
                        continue;
                    }

                    // Private column `ci` is 100% uniquely determined!
                    // Preflight verify scratch BEFORE backing up or mutating `src_planes`!
                    if (num_solved == 0u && scratch.remaining() < verify_need) {
                        return Status::WorkspaceTooSmall;
                    }
                    // Stage D_1[ci] = ((C_{11}^{(b)})^{-1} b_1^{(b)})_i ^ (sum_p alpha_p T2[r_p]) b_2_tilde!
                    const uint64_t seq = u_seqs[c1_col[ci]];
                    const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                    if (!backup_evicted_slot_if_needed(slot)) {
                        return Status::CapacityExceeded;
                    }
                    uint8_t* dst_single[4][kCauchyTileSize]{};
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        dst_single[q][0] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
                    }
                    PlaneRows dst_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_single[0], dst_single[1])
                            : make_plane_rows4(
                                  dst_single[0], dst_single[1], dst_single[2], dst_single[3]);

                    // Term 1: ((C_{11}^{(b)})^{-1} b_1^{(b)})_i
                    const uint8_t* src_ptrs[4][kCauchyTileSize];
                    GF c_diffs[kCauchyTileSize];
                    GF c_invs[kCauchyTileSize];
                    for (uint32_t a0 = 0u; a0 < D_b; a0 += kCauchyTileSize) {
                        const uint32_t na =
                            (D_b - a0 < kCauchyTileSize) ? (D_b - a0) : kCauchyTileSize;
                        for (uint32_t a = 0u; a < na; ++a) {
                            c_diffs[a] = FieldOps<GF>::add(x1[r1_off + a0 + a], yi);
                            const uint32_t eq_idx = r1_eqs[r1_off + a0 + a];
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][a] = eq_plane_row(eq_idx, q);
                            }
                        }
                        FieldOps<GF>::batch_inv(c_diffs, c_invs, na);
                        for (uint32_t a = 0u; a < na; ++a) {
                            c_invs[a] = FieldOps<GF>::mul(
                                FieldOps<GF>::mul(ui, col_scale[r1_off + a0 + a]), c_invs[a]);
                        }
                        ConstPlaneRows src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(kt,
                                             dst_rows,
                                             1u,
                                             src_rows,
                                             na,
                                             c_invs,
                                             l_bytes,
                                             /*accumulate=*/(a0 > 0u),
                                             parallel_for);
                    }

                    // Term 2: w_vec = XOR_p alpha[p] * T2[hit_piv_rows[p], :] applied to b_2_tilde!
                    std::memset(w_vec, 0, m2_sz * sizeof(GF));
                    for (uint32_t p = 0u; p < num_hit_pivs; ++p) {
                        const uint32_t r = hit_piv_rows[p];
                        const GF ap = alpha_buf[p];
                        if (ap == 0u) {
                            continue;
                        }
                        const size_t t_off = static_cast<size_t>(r) * t2_stride;
                        for (uint32_t j = t_lo[r]; j < t_hi[r]; ++j) {
                            const GF tv = planar_get_elem<GF>(T2_p, t_off, j);
                            if (tv != 0u) {
                                w_vec[j] = FieldOps<GF>::add(w_vec[j], FieldOps<GF>::mul(ap, tv));
                            }
                        }
                    }
                    apply_schur_rhs_rows(nullptr, w_vec, 1u, dst_single, /*accum_initial=*/true);

                    solved_seqs[num_solved++] = seq;
                }
            }

            if (num_solved > 1u) {
                std::sort(solved_seqs, solved_seqs + num_solved);
            }
        }

        if (num_solved > 0u) {
            for (uint32_t a = 0u; a < D_total; ++a) {
                eqs[r1_eqs[a]].tmp_mark = 1u;
            }
            for (uint32_t r = 0u; r < m2; ++r) {
                eqs[r2_descs[r].eq_idx].tmp_mark = 1u;
            }
            const Status vst = verify_candidates_before_commit<GF>(
                solved_seqs, num_solved, scratch, parallel_for);
            for (uint32_t a = 0u; a < D_total; ++a) {
                eqs[r1_eqs[a]].tmp_mark = 0u;
            }
            for (uint32_t r = 0u; r < m2; ++r) {
                eqs[r2_descs[r].eq_idx].tmp_mark = 0u;
            }
            if (!is_ok(vst)) {
                return vst;
            }
        }

        // P1 #2 + BUG-06 (`bug_hunt_B2` [B2-03]): Defer retiring any R_2 dependent row whose
        // linear dependence may rely on a tentative R_1/R_2 row (for committed dep_eq) OR any
        // supporting R_1/R_2 row with an earlier first unknown (`r1_min_first_unk` is a sound
        // conservative lower bound over the eliminated Schur basis R_1)!
        if (rank < m2) {
            bool r1_has_tentative = false;
            uint64_t r1_min_first_unk = std::numeric_limits<uint64_t>::max();
            for (uint32_t a = 0u; a < D_total; ++a) {
                const Equation& r1e = eqs[r1_eqs[a]];
                if (r1e.tentative != 0u) {
                    r1_has_tentative = true;
                }
                const uint64_t fu = find_first_unknown(r1e.win_start, r1e.win_end);
                if (fu < r1_min_first_unk) {
                    r1_min_first_unk = fu;
                }
            }
            for (uint32_t r = rank; r < m2; ++r) {
                const uint32_t dep_eq = orig_eq[r];
                const uint64_t cur_first_unk =
                    find_first_unknown(eqs[dep_eq].win_start, eqs[dep_eq].win_end);
                bool can_retire =
                    (r1_min_first_unk >= cur_first_unk) &&
                    ((eqs[dep_eq].tentative != 0u) || !r1_has_tentative);
                if (can_retire) {
                    const size_t t_off = static_cast<size_t>(r) * t2_stride;
                    for (uint32_t j = t_lo[r]; j < t_hi[r]; ++j) {
                        const uint32_t sup_idx = r2_descs[j].eq_idx;
                        if (sup_idx == dep_eq || planar_get_elem<GF>(T2_p, t_off, j) == 0u) {
                            continue;
                        }
                        const Equation& sup = eqs[sup_idx];
                        if ((eqs[dep_eq].tentative == 0u && sup.tentative != 0u) ||
                            find_first_unknown(sup.win_start, sup.win_end) < cur_first_unk) {
                            can_retire = false;
                            break;
                        }
                    }
                }
                if (can_retire) {
                    retire_equation(dep_eq);
                    retired_any = true;
                } else if (out_deferred_dep != nullptr) {
                    *out_deferred_dep = true;
                }
            }
        }

        if (num_solved > 0u) {
            const uint32_t wave_start = num_newly_recovered;
            for (uint32_t s = 0u; s < num_solved; ++s) {
                mark_slot_known(solved_seqs[s]);
                ++stats.packets_recovered;
                assert(num_newly_recovered < newly_recovered_cap);
                if (num_newly_recovered < newly_recovered_cap) {
                    newly_recovered[num_newly_recovered++] = solved_seqs[s];
                }
            }
            const uint32_t wave_cnt = num_newly_recovered - wave_start;
            const Status cst = cancel_wave_known_from_equations<GF>(
                solved_seqs, num_solved, wave_start, wave_cnt, deg1_q, parallel_for);
            if (!is_ok(cst)) {
                return cst;
            }
            made_progress = true;
        }
        // Credit staircase pivot & singular-hold stats strictly AFTER verification & commit succeed!
        stats.stage3_staircase_pivots += rank;
        if (rank < full_possible) {
            ++stats.singular_holds;
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3c-0: Exact Two-Window Staggered Staircase Hankel Reduction
    //   (Track T3 / Theorem 4.3, `#952`, `#1004`, `#1020`):
    //   Reduces an E x E strictly 2-window staggered Cauchy component
    //   (supports L U C and C U R, overlap c = |C|, defect h = min(h1, h2) <= c/2)
    //   to an exact h x h scalar Hankel linear system M * alpha = b over GF(2^16)
    //   or GF(2^32) (M, M_inv are Theta(h^2); Q_0 is Theta(c * m2); h^3 <= E^3/64
    //   at 50% overlap), then reconstructs D_{C U R} and D_L via tiled SIMD matmul
    //   without materializing full E x E dense P^(1), P^(2), K^(2), or V^(2) matrices.
    //   Side-effect-free on singularity (`rank(M) < h`) or tight caller scratch:
    //   unwinds cleanly before any candidate write so Stage 3c RREF handles fallback.
    // ------------------------------------------------------------------------

    template <typename GF>
    static bool invert_hankel_matrix(GF* M,
                                     GF* M_inv,
                                     uint32_t h,
                                     uint32_t* i_lo,
                                     uint32_t* i_hi) noexcept {
        const size_t h_sz = static_cast<size_t>(h);
        const Gf16LogExpTables& tbl = gf16_log_exp_tables();
        for (uint32_t r = 0u; r < h; ++r) {
            M_inv[static_cast<size_t>(r) * h_sz + r] = GF{1u};
            i_lo[r] = r;
            i_hi[r] = r + 1u;
        }

        // Forward elimination with partial pivoting (exact over finite fields, no principal-minor assumption).
        for (uint32_t k = 0u; k < h; ++k) {
            uint32_t piv = kInvalidCoord;
            for (uint32_t r = k; r < h; ++r) {
                if (M[static_cast<size_t>(r) * h_sz + k] != 0u) {
                    piv = r;
                    break;
                }
            }
            if (piv == kInvalidCoord) {
                return false;
            }
            if (piv != k) {
                GF* m1 = M + static_cast<size_t>(k) * h_sz;
                GF* m2 = M + static_cast<size_t>(piv) * h_sz;
                for (uint32_t c = k; c < h; ++c) {
                    std::swap(m1[c], m2[c]);
                }
                GF* inv1 = M_inv + static_cast<size_t>(k) * h_sz;
                GF* inv2 = M_inv + static_cast<size_t>(piv) * h_sz;
                const uint32_t s_lo = std::min(i_lo[k], i_lo[piv]);
                const uint32_t s_hi = std::max(i_hi[k], i_hi[piv]);
                for (uint32_t j = s_lo; j < s_hi; ++j) {
                    std::swap(inv1[j], inv2[j]);
                }
                std::swap(i_lo[k], i_lo[piv]);
                std::swap(i_hi[k], i_hi[piv]);
            }

            GF* m_piv = M + static_cast<size_t>(k) * h_sz;
            GF* inv_piv = M_inv + static_cast<size_t>(k) * h_sz;
            const GF pval = m_piv[k];
            const uint32_t pk_lo = i_lo[k];
            const uint32_t pk_hi = i_hi[k];
            if (pval != GF{1u}) {
                m_piv[k] = GF{1u};
                if constexpr (sizeof(GF) == 2u) {
                    const uint32_t log_inv =
                        kMod65535 - static_cast<uint32_t>(tbl.log_table[pval]);
                    for (uint32_t c = k + 1u; c < h; ++c) {
                        const uint16_t v = m_piv[c];
                        if (v != 0u) {
                            m_piv[c] =
                                tbl.exp_table[log_inv + static_cast<uint32_t>(tbl.log_table[v])];
                        }
                    }
                    for (uint32_t j = pk_lo; j < pk_hi; ++j) {
                        const uint16_t v = inv_piv[j];
                        if (v != 0u) {
                            inv_piv[j] =
                                tbl.exp_table[log_inv + static_cast<uint32_t>(tbl.log_table[v])];
                        }
                    }
                } else {
                    const uint32_t inv_p = gf32_inv_log(pval);
                    for (uint32_t c = k + 1u; c < h; ++c) {
                        const uint32_t v = m_piv[c];
                        if (v != 0u) {
                            m_piv[c] = gf32_mul_log_with_tables(v, inv_p, tbl);
                        }
                    }
                    for (uint32_t j = pk_lo; j < pk_hi; ++j) {
                        const uint32_t v = inv_piv[j];
                        if (v != 0u) {
                            inv_piv[j] = gf32_mul_log_with_tables(v, inv_p, tbl);
                        }
                    }
                }
            }

            for (uint32_t r = k + 1u; r < h; ++r) {
                GF* m_row = M + static_cast<size_t>(r) * h_sz;
                const GF factor = m_row[k];
                if (factor == 0u) {
                    continue;
                }
                m_row[k] = 0u;
                GF* inv_row = M_inv + static_cast<size_t>(r) * h_sz;
                if constexpr (sizeof(GF) == 2u) {
                    const uint32_t log_f = static_cast<uint32_t>(tbl.log_table[factor]);
                    for (uint32_t c = k + 1u; c < h; ++c) {
                        const uint16_t pv = m_piv[c];
                        if (pv != 0u) {
                            m_row[c] ^=
                                tbl.exp_table[log_f + static_cast<uint32_t>(tbl.log_table[pv])];
                        }
                    }
                    for (uint32_t j = pk_lo; j < pk_hi; ++j) {
                        const uint16_t iv = inv_piv[j];
                        if (iv != 0u) {
                            inv_row[j] ^=
                                tbl.exp_table[log_f + static_cast<uint32_t>(tbl.log_table[iv])];
                        }
                    }
                } else {
                    for (uint32_t c = k + 1u; c < h; ++c) {
                        const uint32_t pv = m_piv[c];
                        if (pv != 0u) {
                            m_row[c] ^= gf32_mul_log_with_tables(factor, pv, tbl);
                        }
                    }
                    for (uint32_t j = pk_lo; j < pk_hi; ++j) {
                        const uint32_t iv = inv_piv[j];
                        if (iv != 0u) {
                            inv_row[j] ^= gf32_mul_log_with_tables(factor, iv, tbl);
                        }
                    }
                }
                if (pk_lo < i_lo[r]) {
                    i_lo[r] = pk_lo;
                }
                if (pk_hi > i_hi[r]) {
                    i_hi[r] = pk_hi;
                }
            }
        }

        // Back substitution into `M_inv` (M is unit upper-triangular).
        for (uint32_t k = h; k-- > 0u;) {
            const GF* inv_piv = M_inv + static_cast<size_t>(k) * h_sz;
            const uint32_t pk_lo = i_lo[k];
            const uint32_t pk_hi = i_hi[k];
            for (uint32_t r = 0u; r < k; ++r) {
                const GF factor = M[static_cast<size_t>(r) * h_sz + k];
                if (factor == 0u) {
                    continue;
                }
                GF* inv_row = M_inv + static_cast<size_t>(r) * h_sz;
                if constexpr (sizeof(GF) == 2u) {
                    const uint32_t log_f = static_cast<uint32_t>(tbl.log_table[factor]);
                    for (uint32_t j = pk_lo; j < pk_hi; ++j) {
                        const uint16_t iv = inv_piv[j];
                        if (iv != 0u) {
                            inv_row[j] ^=
                                tbl.exp_table[log_f + static_cast<uint32_t>(tbl.log_table[iv])];
                        }
                    }
                } else {
                    for (uint32_t j = pk_lo; j < pk_hi; ++j) {
                        const uint32_t iv = inv_piv[j];
                        if (iv != 0u) {
                            inv_row[j] ^= gf32_mul_log_with_tables(factor, iv, tbl);
                        }
                    }
                }
                if (pk_lo < i_lo[r]) {
                    i_lo[r] = pk_lo;
                }
                if (pk_hi > i_hi[r]) {
                    i_hi[r] = pk_hi;
                }
            }
        }
        return true;
    }

    template <typename GF>
    Status try_solve_two_window_hankel(const uint64_t* u_seqs,
                                       uint32_t E,
                                       const EqDesc* comp_eqs,
                                       uint32_t m,
                                       uint32_t comp_col_base,
                                       uint32_t* out_chosen_eqs,
                                       uint32_t& out_h,
                                       bool& out_solved,
                                       Workspace& scratch,
                                       ParallelForFn parallel_for) noexcept {
        out_solved = false;
        out_h = 0u;
        if (E < kTwoWindowHankelMinE || E > rref_limit || m < E) {
            return Status::Ok;
        }
        // Guarantee all E source coordinates y in L U C U R are pairwise distinct modulo 32,768.
        if (u_seqs[E - 1u] - u_seqs[0] >= kStreamSourceDomainSize) {
            return Status::Ok;
        }

        // Verify strictly 2 distinct (col_lo, col_hi) support intervals with strict stagger:
        // Group A: [lo1, hi1), Group B: [lo2, hi2), lo1 < lo2 < hi1 < hi2.
        const uint32_t lo1 = comp_eqs[0].col_lo;
        const uint32_t hi1 = comp_eqs[0].col_hi;
        if (lo1 != comp_col_base) {
            return Status::Ok;
        }
        uint32_t g1_end = 1u;
        while (g1_end < m && comp_eqs[g1_end].col_lo == lo1 && comp_eqs[g1_end].col_hi == hi1) {
            ++g1_end;
        }
        if (g1_end >= m) {
            return Status::Ok;
        }
        const uint32_t lo2 = comp_eqs[g1_end].col_lo;
        const uint32_t hi2 = comp_eqs[g1_end].col_hi;
        if (!(lo1 < lo2 && lo2 < hi1 && hi1 < hi2 && hi2 == comp_col_base + E)) {
            return Status::Ok;
        }
        for (uint32_t i = g1_end + 1u; i < m; ++i) {
            if (comp_eqs[i].col_lo != lo2 || comp_eqs[i].col_hi != hi2) {
                return Status::Ok;  // 3+ distinct support windows -> fall through to RREF.
            }
        }

        const uint32_t l0 = lo2 - lo1;
        const uint32_t c = hi1 - lo2;
        const uint32_t r0 = hi2 - hi1;
        if (l0 == 0u || c < 2u || r0 == 0u || (l0 + c + r0) != E) {
            return Status::Ok;
        }

        // Count per-group distinct x_elem rows (and committed count) since each group is sorted by x_elem.
        auto count_group_distinct = [&](uint32_t begin,
                                        uint32_t end,
                                        uint32_t& out_d,
                                        uint32_t& out_comm) noexcept {
            out_d = 0u;
            out_comm = 0u;
            uint32_t j = begin;
            while (j < end) {
                const uint32_t x = comp_eqs[j].x_elem;
                bool has_comm = (eqs[comp_eqs[j].eq_idx].tentative == 0u);
                ++j;
                while (j < end && comp_eqs[j].x_elem == x) {
                    if (eqs[comp_eqs[j].eq_idx].tentative == 0u) {
                        has_comm = true;
                    }
                    ++j;
                }
                ++out_d;
                if (has_comm) {
                    ++out_comm;
                }
            }
        };

        uint32_t d1 = 0u;
        uint32_t comm1 = 0u;
        uint32_t d2 = 0u;
        uint32_t comm2 = 0u;
        count_group_distinct(0u, g1_end, d1, comm1);
        count_group_distinct(g1_end, m, d2, comm2);

        const uint32_t a_max = (d1 < (l0 + c - 1u)) ? d1 : (l0 + c - 1u);
        const uint32_t b_max = (d2 < (c + r0 - 1u)) ? d2 : (c + r0 - 1u);
        if (a_max + b_max < E) {
            return Status::Ok;
        }

        // Select m1_sq in [E - b_max, a_max] maximizing committed rows, then minimizing defect h.
        const uint32_t m1_lo = E - b_max;
        uint32_t best_m1 = m1_lo;
        uint32_t best_comm = 0u;
        uint32_t best_h = c;
        for (uint32_t cand_m1 = m1_lo; cand_m1 <= a_max; ++cand_m1) {
            const uint32_t cand_m2 = E - cand_m1;
            const uint32_t cur_comm =
                ((cand_m1 < comm1) ? cand_m1 : comm1) + ((cand_m2 < comm2) ? cand_m2 : comm2);
            const uint32_t cur_h1 = (l0 + c) - cand_m1;
            const uint32_t cur_h2 = (c + r0) - cand_m2;
            const uint32_t cur_h = (cur_h1 < cur_h2) ? cur_h1 : cur_h2;
            if (cand_m1 == m1_lo || cur_comm > best_comm ||
                (cur_comm == best_comm && cur_h < best_h)) {
                best_m1 = cand_m1;
                best_comm = cur_comm;
                best_h = cur_h;
            }
        }
        const uint32_t m1_sq = best_m1;
        const uint32_t m2_sq = E - m1_sq;
        const uint32_t h1 = (l0 + c) - m1_sq;
        const uint32_t h2 = (c + r0) - m2_sq;
        if (h1 == 0u || h2 == 0u || (h1 + h2) != c) {
            return Status::Ok;
        }

        // Orient so h := h2_ori = min(h1, h2) <= c / 2 <= (E - 2) / 2.
        const bool swapped = (h1 < h2);
        const uint32_t l = swapped ? r0 : l0;
        const uint32_t r = swapped ? l0 : r0;
        const uint32_t m1 = swapped ? m2_sq : m1_sq;
        const uint32_t m2 = swapped ? m1_sq : m2_sq;
        const uint32_t h = swapped ? h1 : h2;
        const uint64_t* const seq_L = swapped ? (u_seqs + l0 + c) : u_seqs;
        const uint64_t* const seq_C = u_seqs + l0;
        const uint64_t* const seq_R = swapped ? u_seqs : (u_seqs + l0 + c);

        // Select deduplicated equations per oriented group (committed first, deterministic x_elem order).
        auto pick_group_eqs = [&](uint32_t begin,
                                  uint32_t end,
                                  uint32_t need,
                                  uint32_t* dst) noexcept -> uint32_t {
            uint32_t taken = 0u;
            for (int pass = 0; pass < 2 && taken < need; ++pass) {
                const bool want_comm = (pass == 0);
                uint32_t j = begin;
                while (j < end && taken < need) {
                    const uint32_t x = comp_eqs[j].x_elem;
                    uint32_t best_eq = comp_eqs[j].eq_idx;
                    bool has_comm = (eqs[best_eq].tentative == 0u);
                    ++j;
                    while (j < end && comp_eqs[j].x_elem == x) {
                        const uint32_t cand_eq = comp_eqs[j].eq_idx;
                        if (!has_comm && eqs[cand_eq].tentative == 0u) {
                            best_eq = cand_eq;
                            has_comm = true;
                        }
                        ++j;
                    }
                    if (has_comm == want_comm) {
                        dst[taken++] = best_eq;
                    }
                }
            }
            return taken;
        };

        uint32_t* const sel_eq1 = out_chosen_eqs;
        uint32_t* const sel_eq2 = out_chosen_eqs + m1;
        const uint32_t g1_b = swapped ? g1_end : 0u;
        const uint32_t g1_e = swapped ? m : g1_end;
        const uint32_t g2_b = swapped ? 0u : g1_end;
        const uint32_t g2_e = swapped ? g1_end : m;
        if (pick_group_eqs(g1_b, g1_e, m1, sel_eq1) != m1 ||
            pick_group_eqs(g2_b, g2_e, m2, sel_eq2) != m2) {
            return Status::Ok;
        }

        // `#1067` / `#1073` T3-P1-2: Preflight outer `verify_candidates_before_commit` 1-row
        // scratch BEFORE opening `hankel_scope`, backing up evicted slots, or writing any
        // candidate bytes, so an under-sized caller arena with surplus rows cleanly declines
        // Hankel and falls through to RREF instead of failing post-write.
        if (m > E) {
            const size_t verify_need =
                kWorkspaceAlignment +
                static_cast<size_t>(FieldOps<GF>::kPlanes) *
                    align_up(plane_stride, kWorkspaceAlignment);
            if (scratch.remaining() < verify_need) {
                return Status::Ok;
            }
        }

        // Everything below lives inside `hankel_scope`, unwound before returning to `run_stage3`!
        const size_t hankel_used_start = scratch.used();
        Workspace::Scope hankel_scope(scratch);
        const KernelTable& kt = get_kernels();
        const Gf16LogExpTables& tbl = gf16_log_exp_tables();

        GF* y_all = scratch.alloc<GF>(E);
        GF* x_all = scratch.alloc<GF>(E);
        GF* lam_mu = scratch.alloc<GF>(E);
        GF* row2_scale = scratch.alloc<GF>(c + r);
        GF* l_row_scale = scratch.alloc<GF>(l);
        GF* l_col_scale = scratch.alloc<GF>(l);
        GF* g_mom = scratch.alloc<GF>((2u * h) - 1u);
        GF* s2_val = scratch.alloc<GF>(m2);
        GF* M_inv = scratch.alloc_zeroed<GF>(static_cast<size_t>(h) * static_cast<size_t>(h));
        if (y_all == nullptr || x_all == nullptr || lam_mu == nullptr || row2_scale == nullptr ||
            l_row_scale == nullptr || l_col_scale == nullptr || g_mom == nullptr ||
            s2_val == nullptr || M_inv == nullptr) {
            return Status::Ok;  // Tight caller scratch -> fall through cleanly to RREF.
        }

        GF* const y_L = y_all;
        GF* const y_C = y_all + l;
        GF* const y_R = y_all + l + c;
        GF* const y_CR = y_C;  // Contiguous [C | R] of length c + r!
        GF* const x1 = x_all;
        GF* const x2 = x_all + m1;
        GF* const lambda1 = lam_mu;
        GF* const mu2 = lam_mu + m1;

        for (uint32_t i = 0u; i < l; ++i) {
            y_L[i] = FieldOps<GF>::source_elem(seq_L[i]);
        }
        for (uint32_t i = 0u; i < c; ++i) {
            y_C[i] = FieldOps<GF>::source_elem(seq_C[i]);
        }
        for (uint32_t i = 0u; i < r; ++i) {
            y_R[i] = FieldOps<GF>::source_elem(seq_R[i]);
        }
        for (uint32_t a = 0u; a < m1; ++a) {
            x1[a] = static_cast<GF>(eqs[sel_eq1[a]].x_elem);
        }
        for (uint32_t b = 0u; b < m2; ++b) {
            x2[b] = static_cast<GF>(eqs[sel_eq2[b]].x_elem);
        }

        // Phase 1: Boundary evaluations, weights, Hankel moments g_0..g_{2h-2}, and S_2(x2).
        {
            Workspace::Scope eval_scope(scratch);
            const size_t total_evals =
                static_cast<size_t>(5u) * c + static_cast<size_t>(3u) * r +
                static_cast<size_t>(2u) * m1 + static_cast<size_t>(3u) * m2 +
                static_cast<size_t>(3u) * l;
            const size_t total_den =
                static_cast<size_t>(2u) * c + static_cast<size_t>(r) +
                static_cast<size_t>(E) + static_cast<size_t>(2u) * l;

            GF* eval_pool = scratch.alloc<GF>(total_evals);
            GF* u_C = scratch.alloc<GF>(c);
            GF* den_buf = scratch.alloc<GF>(total_den);
            GF* inv_buf = scratch.alloc<GF>(total_den);
            GF* cur_pow = scratch.alloc<GF>(c);
            if (eval_pool == nullptr || u_C == nullptr || den_buf == nullptr ||
                inv_buf == nullptr || cur_pow == nullptr) {
                return Status::Ok;
            }

            size_t ep = 0u;
            GF* const L_at_C = eval_pool + ep; ep += c;
            GF* const R_at_C = eval_pool + ep; ep += c;
            GF* const Cp_at_C = eval_pool + ep; ep += c;
            GF* const X1_at_C = eval_pool + ep; ep += c;
            GF* const X2_at_C = eval_pool + ep; ep += c;
            GF* const C_at_R = eval_pool + ep; ep += r;
            GF* const Rp_at_R = eval_pool + ep; ep += r;
            GF* const X2_at_R = eval_pool + ep; ep += r;
            GF* const L_at_X1 = eval_pool + ep; ep += m1;
            GF* const X1p_at_X1 = eval_pool + ep; ep += m1;
            GF* const C_at_X2 = eval_pool + ep; ep += m2;
            GF* const R_at_X2 = eval_pool + ep; ep += m2;
            GF* const X2p_at_X2 = eval_pool + ep; ep += m2;
            GF* const T_at_L = eval_pool + ep; ep += l;
            GF* const Lp_at_L = eval_pool + ep; ep += l;
            GF* const Tp_at_T = eval_pool + ep;

            if constexpr (sizeof(GF) == 2u) {
                // GF(2^16): Direct Z_{65535} log-domain products (zero tree scratch, exact!).
                auto eval_prod_16 = [&](const uint16_t* pts,
                                        uint32_t n_pts,
                                        const uint16_t* roots,
                                        uint32_t n_roots,
                                        uint16_t* out) noexcept {
                    for (uint32_t i = 0u; i < n_pts; ++i) {
                        const uint16_t z = pts[i];
                        uint32_t sum = 0u;
                        for (uint32_t j = 0u; j < n_roots; ++j) {
                            sum += static_cast<uint32_t>(
                                tbl.log_table[static_cast<uint16_t>(z ^ roots[j])]);
                        }
                        out[i] = tbl.exp_table[sum % kMod65535];
                    }
                };
                auto eval_deriv_16 = [&](const uint16_t* roots,
                                         uint32_t n_roots,
                                         uint16_t* out) noexcept {
                    for (uint32_t i = 0u; i < n_roots; ++i) {
                        const uint16_t ri = roots[i];
                        uint32_t sum = 0u;
                        for (uint32_t j = 0u; j < n_roots; ++j) {
                            if (j != i) {
                                sum += static_cast<uint32_t>(
                                    tbl.log_table[static_cast<uint16_t>(ri ^ roots[j])]);
                            }
                        }
                        out[i] = tbl.exp_table[sum % kMod65535];
                    }
                };

                eval_prod_16(y_C, c, y_L, l, L_at_C);
                eval_prod_16(y_C, c, y_R, r, R_at_C);
                eval_deriv_16(y_C, c, Cp_at_C);
                eval_prod_16(y_C, c, x1, m1, X1_at_C);
                eval_prod_16(y_C, c, x2, m2, X2_at_C);

                eval_prod_16(y_R, r, y_C, c, C_at_R);
                eval_deriv_16(y_R, r, Rp_at_R);
                eval_prod_16(y_R, r, x2, m2, X2_at_R);

                eval_prod_16(x1, m1, y_L, l, L_at_X1);
                eval_deriv_16(x1, m1, X1p_at_X1);

                eval_prod_16(x2, m2, y_C, c, C_at_X2);
                eval_prod_16(x2, m2, y_R, r, R_at_X2);
                eval_deriv_16(x2, m2, X2p_at_X2);

                eval_prod_16(y_L, l, x1, l, T_at_L);
                eval_deriv_16(y_L, l, Lp_at_L);
                eval_deriv_16(x1, l, Tp_at_T);
            } else if (E <= kCauchySmallMax) {
                // GF(2^32), E <= 64: Direct hoisted table products (zero tree scratch!).
                auto eval_prod_32 = [&](const uint32_t* pts,
                                        uint32_t n_pts,
                                        const uint32_t* roots,
                                        uint32_t n_roots,
                                        uint32_t* out) noexcept {
                    for (uint32_t i = 0u; i < n_pts; ++i) {
                        const uint32_t z = pts[i];
                        uint32_t acc = 1u;
                        for (uint32_t j = 0u; j < n_roots; ++j) {
                            acc = gf32_mul_log_with_tables(acc, z ^ roots[j], tbl);
                        }
                        out[i] = acc;
                    }
                };
                auto eval_deriv_32 = [&](const uint32_t* roots,
                                         uint32_t n_roots,
                                         uint32_t* out) noexcept {
                    for (uint32_t i = 0u; i < n_roots; ++i) {
                        const uint32_t ri = roots[i];
                        uint32_t acc = 1u;
                        for (uint32_t j = 0u; j < n_roots; ++j) {
                            if (j != i) {
                                acc = gf32_mul_log_with_tables(acc, ri ^ roots[j], tbl);
                            }
                        }
                        out[i] = acc;
                    }
                };

                eval_prod_32(y_C, c, y_L, l, L_at_C);
                eval_prod_32(y_C, c, y_R, r, R_at_C);
                eval_deriv_32(y_C, c, Cp_at_C);
                eval_prod_32(y_C, c, x1, m1, X1_at_C);
                eval_prod_32(y_C, c, x2, m2, X2_at_C);

                eval_prod_32(y_R, r, y_C, c, C_at_R);
                eval_deriv_32(y_R, r, Rp_at_R);
                eval_prod_32(y_R, r, x2, m2, X2_at_R);

                eval_prod_32(x1, m1, y_L, l, L_at_X1);
                eval_deriv_32(x1, m1, X1p_at_X1);

                eval_prod_32(x2, m2, y_C, c, C_at_X2);
                eval_prod_32(x2, m2, y_R, r, R_at_X2);
                eval_deriv_32(x2, m2, X2p_at_X2);

                eval_prod_32(y_L, l, x1, l, T_at_L);
                eval_deriv_32(y_L, l, Lp_at_L);
                eval_deriv_32(x1, l, Tp_at_T);
            } else {
                // GF(2^32), E > 64: O(E log^2 E) SubproductTree evaluations, AT MOST ONE tree live!
                const size_t poly_pool_elems =
                    static_cast<size_t>(2u) * E + static_cast<size_t>(l) + 6u;
                uint32_t* poly_pool = scratch.alloc<uint32_t>(poly_pool_elems);
                if (poly_pool == nullptr) {
                    return Status::Ok;
                }
                size_t pp = 0u;
                uint32_t* const poly_T = poly_pool + pp; pp += (static_cast<size_t>(l) + 1u);
                uint32_t* const poly_L = poly_pool + pp; pp += (static_cast<size_t>(l) + 1u);
                uint32_t* const poly_X1 = poly_pool + pp; pp += (static_cast<size_t>(m1) + 1u);
                uint32_t* const poly_C = poly_pool + pp; pp += (static_cast<size_t>(c) + 1u);
                uint32_t* const poly_R = poly_pool + pp; pp += (static_cast<size_t>(r) + 1u);
                uint32_t* const poly_X2 = poly_pool + pp;

                // 1. Tree T (l roots)
                {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(x1, l, tr, scratch) ||
                        !FieldOps<GF>::eval_derivative_at_roots(tr, Tp_at_T, scratch)) {
                        return Status::Ok;
                    }
                    std::memcpy(poly_T, tr.root_poly(), tr.root_poly_len() * sizeof(uint32_t));
                }
                // 2. Tree L (l roots): Lp_at_L, T_at_L
                {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(y_L, l, tr, scratch) ||
                        !FieldOps<GF>::eval_derivative_at_roots(tr, Lp_at_L, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_T, static_cast<size_t>(l) + 1u, tr, T_at_L, scratch)) {
                        return Status::Ok;
                    }
                    std::memcpy(poly_L, tr.root_poly(), tr.root_poly_len() * sizeof(uint32_t));
                }
                // 3. Tree X1 (m1 roots): X1p_at_X1, L_at_X1
                {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(x1, m1, tr, scratch) ||
                        !FieldOps<GF>::eval_derivative_at_roots(tr, X1p_at_X1, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_L, static_cast<size_t>(l) + 1u, tr, L_at_X1, scratch)) {
                        return Status::Ok;
                    }
                    std::memcpy(poly_X1, tr.root_poly(), tr.root_poly_len() * sizeof(uint32_t));
                }
                // 4. Tree C (c roots): Cp_at_C, L_at_C, X1_at_C
                {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(y_C, c, tr, scratch) ||
                        !FieldOps<GF>::eval_derivative_at_roots(tr, Cp_at_C, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_L, static_cast<size_t>(l) + 1u, tr, L_at_C, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_X1, static_cast<size_t>(m1) + 1u, tr, X1_at_C, scratch)) {
                        return Status::Ok;
                    }
                    std::memcpy(poly_C, tr.root_poly(), tr.root_poly_len() * sizeof(uint32_t));
                }
                // 5. Tree R (r roots): Rp_at_R, C_at_R
                {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(y_R, r, tr, scratch) ||
                        !FieldOps<GF>::eval_derivative_at_roots(tr, Rp_at_R, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_C, static_cast<size_t>(c) + 1u, tr, C_at_R, scratch)) {
                        return Status::Ok;
                    }
                    std::memcpy(poly_R, tr.root_poly(), tr.root_poly_len() * sizeof(uint32_t));
                }
                // 6. Tree X2 (m2 roots): X2p_at_X2, C_at_X2, R_at_X2
                {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(x2, m2, tr, scratch) ||
                        !FieldOps<GF>::eval_derivative_at_roots(tr, X2p_at_X2, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_C, static_cast<size_t>(c) + 1u, tr, C_at_X2, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_R, static_cast<size_t>(r) + 1u, tr, R_at_X2, scratch)) {
                        return Status::Ok;
                    }
                    std::memcpy(poly_X2, tr.root_poly(), tr.root_poly_len() * sizeof(uint32_t));
                }
                // 7. Remaining cross-evals on R: X2_at_R
                if (r <= 16u) {
                    for (uint32_t i = 0u; i < r; ++i) {
                        X2_at_R[i] = poly::eval_novel_single_gf32(
                            poly_X2, static_cast<size_t>(m2) + 1u, y_R[i]);
                    }
                } else {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(y_R, r, tr, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_X2, static_cast<size_t>(m2) + 1u, tr, X2_at_R, scratch)) {
                        return Status::Ok;
                    }
                }
                // 8. Remaining cross-evals on C: R_at_C, X2_at_C
                if (c <= 16u) {
                    for (uint32_t i = 0u; i < c; ++i) {
                        R_at_C[i] = poly::eval_novel_single_gf32(
                            poly_R, static_cast<size_t>(r) + 1u, y_C[i]);
                        X2_at_C[i] = poly::eval_novel_single_gf32(
                            poly_X2, static_cast<size_t>(m2) + 1u, y_C[i]);
                    }
                } else {
                    Workspace::Scope ts(scratch);
                    poly::SubproductTree<uint32_t> tr{};
                    if (!FieldOps<GF>::build_subproduct_tree(y_C, c, tr, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_R, static_cast<size_t>(r) + 1u, tr, R_at_C, scratch) ||
                        !FieldOps<GF>::eval_multipoint_with_tree(
                            poly_X2, static_cast<size_t>(m2) + 1u, tr, X2_at_C, scratch)) {
                        return Status::Ok;
                    }
                }
            }

            // Combine all denominators into ONE batch_inv call.
            auto field_mul = [&](GF a, GF b) noexcept -> GF {
                if constexpr (sizeof(GF) == 2u) {
                    if (a == 0u || b == 0u) {
                        return 0u;
                    }
                    return tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a]) +
                                         static_cast<uint32_t>(tbl.log_table[b])];
                } else {
                    return gf32_mul_log_with_tables(a, b, tbl);
                }
            };

            size_t dp = 0u;
            const size_t off_RCp = dp;
            for (uint32_t i = 0u; i < c; ++i) {
                den_buf[dp++] = field_mul(R_at_C[i], Cp_at_C[i]);
            }
            const size_t off_X1C = dp;
            for (uint32_t i = 0u; i < c; ++i) {
                den_buf[dp++] = X1_at_C[i];
            }
            const size_t off_CRp = dp;
            for (uint32_t i = 0u; i < r; ++i) {
                den_buf[dp++] = field_mul(C_at_R[i], Rp_at_R[i]);
            }
            const size_t off_X1p = dp;
            for (uint32_t a = 0u; a < m1; ++a) {
                den_buf[dp++] = X1p_at_X1[a];
            }
            const size_t off_X2p = dp;
            for (uint32_t b = 0u; b < m2; ++b) {
                den_buf[dp++] = X2p_at_X2[b];
            }
            const size_t off_Lp = dp;
            for (uint32_t d = 0u; d < l; ++d) {
                den_buf[dp++] = Lp_at_L[d];
            }
            const size_t off_Tp = dp;
            for (uint32_t a = 0u; a < l; ++a) {
                den_buf[dp++] = Tp_at_T[a];
            }

            FieldOps<GF>::batch_inv(den_buf, inv_buf, dp);

            for (uint32_t i = 0u; i < c; ++i) {
                row2_scale[i] = field_mul(X2_at_C[i], inv_buf[off_RCp + i]);
                u_C[i] = field_mul(field_mul(row2_scale[i], L_at_C[i]), inv_buf[off_X1C + i]);
            }
            for (uint32_t i = 0u; i < r; ++i) {
                row2_scale[c + i] = field_mul(X2_at_R[i], inv_buf[off_CRp + i]);
            }
            for (uint32_t a = 0u; a < m1; ++a) {
                lambda1[a] = field_mul(L_at_X1[a], inv_buf[off_X1p + a]);
            }
            for (uint32_t b = 0u; b < m2; ++b) {
                mu2[b] = field_mul(field_mul(C_at_X2[b], R_at_X2[b]), inv_buf[off_X2p + b]);
            }
            for (uint32_t d = 0u; d < l; ++d) {
                l_row_scale[d] = field_mul(T_at_L[d], inv_buf[off_Lp + d]);
            }
            for (uint32_t a = 0u; a < l; ++a) {
                l_col_scale[a] = field_mul(L_at_X1[a], inv_buf[off_Tp + a]);
            }

            // Hankel moments g_k = sum_{y in C} y^k * u_y (0 <= k < 2h - 1; 0^0 = 1).
            const uint32_t num_moments = (2u * h) - 1u;
            for (uint32_t i = 0u; i < c; ++i) {
                cur_pow[i] = u_C[i];
            }
            for (uint32_t k = 0u; k < num_moments; ++k) {
                GF acc = 0u;
                for (uint32_t i = 0u; i < c; ++i) {
                    acc = FieldOps<GF>::add(acc, cur_pow[i]);
                }
                g_mom[k] = acc;
                if (k + 1u < num_moments) {
                    for (uint32_t i = 0u; i < c; ++i) {
                        cur_pow[i] = field_mul(cur_pow[i], y_C[i]);
                    }
                }
            }

            // S_2(x2[b]) = sum_{y in C} u_y / (y ^ x2[b]).
            if constexpr (sizeof(GF) == 2u) {
                // Reuse `cur_pow` as `log_u` (u_C[i] is strictly nonzero!).
                for (uint32_t i = 0u; i < c; ++i) {
                    cur_pow[i] = tbl.log_table[u_C[i]];
                }
                for (uint32_t b = 0u; b < m2; ++b) {
                    const uint16_t xb = x2[b];
                    uint16_t acc = 0u;
                    for (uint32_t i = 0u; i < c; ++i) {
                        const uint16_t d = static_cast<uint16_t>(y_C[i] ^ xb);
                        acc ^= tbl.exp_table[static_cast<uint32_t>(cur_pow[i]) + kMod65535 -
                                             static_cast<uint32_t>(tbl.log_table[d])];
                    }
                    s2_val[b] = acc;
                }
            } else {
                // Reuse `den_buf[0..c-1]` and `inv_buf[0..c-1]` (both >= c) with 0 extra allocs!
                for (uint32_t b = 0u; b < m2; ++b) {
                    const uint32_t xb = x2[b];
                    for (uint32_t i = 0u; i < c; ++i) {
                        den_buf[i] = y_C[i] ^ xb;
                    }
                    FieldOps<GF>::batch_inv(den_buf, inv_buf, c);
                    uint32_t acc = 0u;
                    for (uint32_t i = 0u; i < c; ++i) {
                        acc ^= gf32_mul_log_with_tables(u_C[i], inv_buf[i], tbl);
                    }
                    s2_val[b] = acc;
                }
            }
        }  // eval_scope unwound!

        // Phase 2: Build and invert the h x h Hankel matrix M_{i,j} = g_{i+j} (side-effect-free!).
        {
            Workspace::Scope inv_scope(scratch);
            const size_t h_sz = static_cast<size_t>(h);
            GF* M_work = scratch.alloc<GF>(h_sz * h_sz);
            uint32_t* i_lo = scratch.alloc<uint32_t>(h);
            uint32_t* i_hi = scratch.alloc<uint32_t>(h);
            if (M_work == nullptr || i_lo == nullptr || i_hi == nullptr) {
                return Status::Ok;
            }
            for (uint32_t i = 0u; i < h; ++i) {
                std::memcpy(M_work + static_cast<size_t>(i) * h_sz,
                            g_mom + i,
                            h_sz * sizeof(GF));
            }
            if (!invert_hankel_matrix<GF>(M_work, M_inv, h, i_lo, i_hi)) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagTwoWindowHankelSingular);
                return Status::Ok;  // Singular M -> unwind and fall through to Stage 3c RREF!
            }
        }  // inv_scope unwound!

        // Phase 3: Column-slab tiled SIMD payload reconstruction (Step 1: b -> alpha,
        //          Step 2: D_{C U R} = K^(2) r^(2) + V^(2) alpha, Step 3: D_L).
        {
            Workspace::Scope payload_scope(scratch);
            const uint32_t tile_dim = (E < kCauchyTileSize) ? E : kCauchyTileSize;
            const size_t tile_elems = static_cast<size_t>(tile_dim) * static_cast<size_t>(tile_dim);
            GF* tile_mat = scratch.alloc<GF>(tile_elems);
            GF* tile_diffs = nullptr;
            GF* tile_inv = nullptr;
            if constexpr (sizeof(GF) == 4u) {
                tile_diffs = scratch.alloc<GF>(tile_elems);
                tile_inv = scratch.alloc<GF>(tile_elems);
                if (tile_diffs == nullptr || tile_inv == nullptr) {
                    return Status::Ok;
                }
            }
            GF* x1_pow = scratch.alloc<GF>(m1);
            GF* q_cur = scratch.alloc<GF>(m2);
            if (tile_mat == nullptr || x1_pow == nullptr || q_cur == nullptr) {
                return Status::Ok;
            }

            // Size shared slab buffer for `slab_rows = max(2*h, l)` rows strictly within BOTH
            // `scratch.remaining()` AND Hankel's own budgeted phase allowance (`hankel_scratch_budget`,
            // `#1067`/`#1073` T3-P1-1) so Hankel never exceeds `s3_hankel` even on oversized arenas!
            const uint32_t slab_rows = (2u * h > l) ? (2u * h) : l;
            const size_t hankel_used_now = scratch.used() - hankel_used_start;
            const size_t budget_rem = (hankel_scratch_budget > hankel_used_now)
                                          ? (hankel_scratch_budget - hankel_used_now)
                                          : 0u;
            const size_t avail_bytes =
                (scratch.remaining() < budget_rem) ? scratch.remaining() : budget_rem;
            const size_t align_pad = static_cast<size_t>(FieldOps<GF>::kPlanes) * kWorkspaceAlignment;
            const size_t rem_bytes =
                (avail_bytes > align_pad) ? (avail_bytes - align_pad) : 0u;
            const size_t denom_rows =
                static_cast<size_t>(slab_rows) * static_cast<size_t>(FieldOps<GF>::kPlanes);
            const size_t max_pitch = (rem_bytes / denom_rows) & ~(kWorkspaceAlignment - 1u);
            if (max_pitch < kWorkspaceAlignment) {
                return Status::Ok;  // Decline cleanly before any candidate writes!
            }
            const size_t l2_target_bytes =
                parallel_for.enabled() ? (size_t{2048u} * 1024u) : (size_t{512u} * 1024u);
            size_t l2_pitch = (l2_target_bytes / denom_rows) & ~(kWorkspaceAlignment - 1u);
            if (l2_pitch < kWorkspaceAlignment) {
                l2_pitch = kWorkspaceAlignment;
            }
            const size_t cap_pitch = (max_pitch < l2_pitch) ? max_pitch : l2_pitch;
            size_t slab_w = (l_bytes < cap_pitch) ? l_bytes : cap_pitch;
            size_t slab_pitch = align_up(slab_w, kWorkspaceAlignment);
            if (slab_pitch > max_pitch) {
                slab_w = max_pitch;
                slab_pitch = max_pitch;
            }
            // Anti-alias stride when cache-line multiple hits 1024 B set conflict and headroom permits.
            const size_t slab_stride =
                ((slab_pitch & 1023u) == 0u && (slab_pitch + kWorkspaceAlignment) <= max_pitch)
                    ? (slab_pitch + kWorkspaceAlignment)
                    : slab_pitch;

            uint8_t* slab_buf[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                slab_buf[q] = scratch.alloc<uint8_t>(
                    static_cast<size_t>(slab_rows) * slab_stride, kWorkspaceAlignment);
                if (slab_buf[q] == nullptr) {
                    return Status::Ok;
                }
            }

            // Back up all E evicted ring slots BEFORE writing the first candidate byte (`#1020` P1-3).
            if (active_ev_tx != nullptr && active_ev_tx->active) {
                for (uint32_t b = 0u; b < E; ++b) {
                    if (!backup_evicted_slot_if_needed(
                            static_cast<uint32_t>(u_seqs[b] & ring_mask))) {
                        return Status::CapacityExceeded;
                    }
                }
            }

            auto field_mul = [&](GF a, GF b) noexcept -> GF {
                if constexpr (sizeof(GF) == 2u) {
                    if (a == 0u || b == 0u) {
                        return 0u;
                    }
                    return tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a]) +
                                         static_cast<uint32_t>(tbl.log_table[b])];
                } else {
                    return gf32_mul_log_with_tables(a, b, tbl);
                }
            };

            uint8_t* dst_ptrs[4][kCauchyTileSize]{};
            const uint8_t* src_ptrs[4][kCauchyTileSize]{};
            const uint32_t cr_len = c + r;

            for (size_t cb = 0u; cb < l_bytes; cb += slab_w) {
                const size_t slab_len =
                    (l_bytes - cb < slab_w) ? (l_bytes - cb) : slab_w;

                // ---- Step 1a: b[0..h-1] = P^(1) * r^(1) ^ P^(2) * r^(2) ----
                std::memcpy(x1_pow, lambda1, static_cast<size_t>(m1) * sizeof(GF));
                std::memcpy(q_cur, s2_val, static_cast<size_t>(m2) * sizeof(GF));

                for (uint32_t i0 = 0u; i0 < h; i0 += tile_dim) {
                    const uint32_t ni = (h - i0 < tile_dim) ? (h - i0) : tile_dim;
                    for (uint32_t ii = 0u; ii < ni; ++ii) {
                        const size_t row_off = static_cast<size_t>(i0 + ii) * slab_stride;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_ptrs[q][ii] = slab_buf[q] + row_off;
                        }
                    }
                    PlaneRows b_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    // P^(1) * r^(1)
                    for (uint32_t a0 = 0u; a0 < m1; a0 += tile_dim) {
                        const uint32_t na = (m1 - a0 < tile_dim) ? (m1 - a0) : tile_dim;
                        GF cur_local[kCauchyTileSize];
                        for (uint32_t a = 0u; a < na; ++a) {
                            cur_local[a] = x1_pow[a0 + a];
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][a] = eq_plane_row(sel_eq1[a0 + a], q) + cb;
                            }
                        }
                        for (uint32_t ii = 0u; ii < ni; ++ii) {
                            GF* t_row = tile_mat + static_cast<size_t>(ii) * na;
                            const bool advance = (i0 + ii + 1u < h);
                            for (uint32_t a = 0u; a < na; ++a) {
                                t_row[a] = cur_local[a];
                                if (advance) {
                                    cur_local[a] = field_mul(cur_local[a], x1[a0 + a]);
                                }
                            }
                        }
                        for (uint32_t a = 0u; a < na; ++a) {
                            x1_pow[a0 + a] = cur_local[a];
                        }
                        ConstPlaneRows r1_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(kt,
                                             b_rows,
                                             ni,
                                             r1_rows,
                                             na,
                                             tile_mat,
                                             slab_len,
                                             /*accumulate=*/(a0 > 0u),
                                             parallel_for);
                    }

                    // ^ P^(2) * r^(2)
                    for (uint32_t b0 = 0u; b0 < m2; b0 += tile_dim) {
                        const uint32_t nb = (m2 - b0 < tile_dim) ? (m2 - b0) : tile_dim;
                        GF cur_local[kCauchyTileSize];
                        for (uint32_t b = 0u; b < nb; ++b) {
                            cur_local[b] = q_cur[b0 + b];
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][b] = eq_plane_row(sel_eq2[b0 + b], q) + cb;
                            }
                        }
                        for (uint32_t ii = 0u; ii < ni; ++ii) {
                            GF* t_row = tile_mat + static_cast<size_t>(ii) * nb;
                            const bool advance = (i0 + ii + 1u < h);
                            const GF gi = advance ? g_mom[i0 + ii] : GF{0u};
                            for (uint32_t b = 0u; b < nb; ++b) {
                                t_row[b] = field_mul(mu2[b0 + b], cur_local[b]);
                                if (advance) {
                                    cur_local[b] =
                                        FieldOps<GF>::add(gi, field_mul(x2[b0 + b], cur_local[b]));
                                }
                            }
                        }
                        for (uint32_t b = 0u; b < nb; ++b) {
                            q_cur[b0 + b] = cur_local[b];
                        }
                        ConstPlaneRows r2_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(kt,
                                             b_rows,
                                             ni,
                                             r2_rows,
                                             nb,
                                             tile_mat,
                                             slab_len,
                                             /*accumulate=*/true,
                                             parallel_for);
                    }
                }

                // ---- Step 1b: alpha[0..h-1] (disjoint rows [h..2h-1]) = M_inv * b[0..h-1] ----
                for (uint32_t i0 = 0u; i0 < h; i0 += tile_dim) {
                    const uint32_t ni = (h - i0 < tile_dim) ? (h - i0) : tile_dim;
                    for (uint32_t ii = 0u; ii < ni; ++ii) {
                        const size_t row_off = static_cast<size_t>(h + i0 + ii) * slab_stride;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_ptrs[q][ii] = slab_buf[q] + row_off;
                        }
                    }
                    PlaneRows alpha_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    for (uint32_t j0 = 0u; j0 < h; j0 += tile_dim) {
                        const uint32_t nj = (h - j0 < tile_dim) ? (h - j0) : tile_dim;
                        for (uint32_t jj = 0u; jj < nj; ++jj) {
                            const size_t row_off = static_cast<size_t>(j0 + jj) * slab_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][jj] = slab_buf[q] + row_off;
                            }
                        }
                        ConstPlaneRows b_src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);

                        const GF* cur_mat = M_inv;
                        if (h > tile_dim) {
                            for (uint32_t ii = 0u; ii < ni; ++ii) {
                                std::memcpy(tile_mat + static_cast<size_t>(ii) * nj,
                                            M_inv + static_cast<size_t>(i0 + ii) * h + j0,
                                            static_cast<size_t>(nj) * sizeof(GF));
                            }
                            cur_mat = tile_mat;
                        }
                        run_matmul_slabs<GF>(kt,
                                             alpha_rows,
                                             ni,
                                             b_src_rows,
                                             nj,
                                             cur_mat,
                                             slab_len,
                                             /*accumulate=*/(j0 > 0u),
                                             parallel_for);
                    }
                }

                // ---- Step 2: D_{C U R} = K^(2) * r^(2) ^ V^(2) * alpha ----
                for (uint32_t z0 = 0u; z0 < cr_len; z0 += tile_dim) {
                    const uint32_t nz = (cr_len - z0 < tile_dim) ? (cr_len - z0) : tile_dim;
                    for (uint32_t z = 0u; z < nz; ++z) {
                        const uint32_t zi = z0 + z;
                        const uint64_t seq = (zi < c) ? seq_C[zi] : seq_R[zi - c];
                        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                        const size_t dst_off = static_cast<size_t>(slot) * plane_stride + cb;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_ptrs[q][z] = src_planes[q] + dst_off;
                        }
                    }
                    PlaneRows d_cr_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    // K^(2) * r^(2): K^(2)_{z,b} = row2_scale[z] * mu2[b] / (y_CR[z] ^ x2[b])
                    for (uint32_t b0 = 0u; b0 < m2; b0 += tile_dim) {
                        const uint32_t nb = (m2 - b0 < tile_dim) ? (m2 - b0) : tile_dim;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][b] = eq_plane_row(sel_eq2[b0 + b], q) + cb;
                            }
                        }
                        if constexpr (sizeof(GF) == 2u) {
                            uint32_t log_mu[kCauchyTileSize];
                            for (uint32_t b = 0u; b < nb; ++b) {
                                log_mu[b] = tbl.log_table[mu2[b0 + b]];
                            }
                            for (uint32_t z = 0u; z < nz; ++z) {
                                const uint16_t yz = y_CR[z0 + z];
                                const uint32_t log_rz = tbl.log_table[row2_scale[z0 + z]];
                                uint16_t* t_row = tile_mat + static_cast<size_t>(z) * nb;
                                for (uint32_t b = 0u; b < nb; ++b) {
                                    const uint16_t d = static_cast<uint16_t>(yz ^ x2[b0 + b]);
                                    uint32_t s = log_rz + log_mu[b];
                                    if (s >= kMod65535) {
                                        s -= kMod65535;
                                    }
                                    t_row[b] = tbl.exp_table[s + kMod65535 -
                                                             static_cast<uint32_t>(tbl.log_table[d])];
                                }
                            }
                        } else {
                            const size_t tn = static_cast<size_t>(nz) * static_cast<size_t>(nb);
                            for (uint32_t z = 0u; z < nz; ++z) {
                                const uint32_t yz = y_CR[z0 + z];
                                for (uint32_t b = 0u; b < nb; ++b) {
                                    tile_diffs[static_cast<size_t>(z) * nb + b] = yz ^ x2[b0 + b];
                                }
                            }
                            FieldOps<GF>::batch_inv(tile_diffs, tile_inv, tn);
                            for (uint32_t z = 0u; z < nz; ++z) {
                                const uint32_t rz = row2_scale[z0 + z];
                                for (uint32_t b = 0u; b < nb; ++b) {
                                    const size_t pos = static_cast<size_t>(z) * nb + b;
                                    tile_mat[pos] = gf32_mul_log_with_tables(
                                        gf32_mul_log_with_tables(rz, mu2[b0 + b], tbl),
                                        tile_inv[pos],
                                        tbl);
                                }
                            }
                        }
                        ConstPlaneRows r2_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(kt,
                                             d_cr_rows,
                                             nz,
                                             r2_rows,
                                             nb,
                                             tile_mat,
                                             slab_len,
                                             /*accumulate=*/(b0 > 0u),
                                             parallel_for);
                    }

                    // ^ V^(2) * alpha: V^(2)_{z,j} = row2_scale[z] * y_CR[z]^j (0^0 = 1)
                    GF z_pow[kCauchyTileSize];
                    for (uint32_t z = 0u; z < nz; ++z) {
                        z_pow[z] = row2_scale[z0 + z];
                    }
                    for (uint32_t j0 = 0u; j0 < h; j0 += tile_dim) {
                        const uint32_t nj = (h - j0 < tile_dim) ? (h - j0) : tile_dim;
                        for (uint32_t j = 0u; j < nj; ++j) {
                            const size_t row_off = static_cast<size_t>(h + j0 + j) * slab_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][j] = slab_buf[q] + row_off;
                            }
                        }
                        for (uint32_t z = 0u; z < nz; ++z) {
                            const GF yz = y_CR[z0 + z];
                            GF cur = z_pow[z];
                            GF* t_row = tile_mat + static_cast<size_t>(z) * nj;
                            for (uint32_t j = 0u; j < nj; ++j) {
                                t_row[j] = cur;
                                if (j0 + j + 1u < h) {
                                    cur = field_mul(cur, yz);
                                }
                            }
                            z_pow[z] = cur;
                        }
                        ConstPlaneRows alpha_src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(kt,
                                             d_cr_rows,
                                             nz,
                                             alpha_src_rows,
                                             nj,
                                             tile_mat,
                                             slab_len,
                                             /*accumulate=*/true,
                                             parallel_for);
                    }
                }

                // ---- Step 3: Reuse slab_buf[0..l-1] as r1_tilde, cancel D_C, invert T x L ----
                for (uint32_t a = 0u; a < l; ++a) {
                    const size_t dst_off = static_cast<size_t>(a) * slab_stride;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        std::memcpy(
                            slab_buf[q] + dst_off, eq_plane_row(sel_eq1[a], q) + cb, slab_len);
                    }
                }
                for (uint32_t a0 = 0u; a0 < l; a0 += tile_dim) {
                    const uint32_t na = (l - a0 < tile_dim) ? (l - a0) : tile_dim;
                    for (uint32_t a = 0u; a < na; ++a) {
                        const size_t row_off = static_cast<size_t>(a0 + a) * slab_stride;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_ptrs[q][a] = slab_buf[q] + row_off;
                        }
                    }
                    PlaneRows r1t_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    for (uint32_t u0 = 0u; u0 < c; u0 += tile_dim) {
                        const uint32_t nu = (c - u0 < tile_dim) ? (c - u0) : tile_dim;
                        for (uint32_t u = 0u; u < nu; ++u) {
                            const uint32_t slot = static_cast<uint32_t>(seq_C[u0 + u] & ring_mask);
                            const size_t src_off = static_cast<size_t>(slot) * plane_stride + cb;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][u] = src_planes[q] + src_off;
                            }
                        }
                        if constexpr (sizeof(GF) == 2u) {
                            for (uint32_t a = 0u; a < na; ++a) {
                                const uint16_t xa = x1[a0 + a];
                                uint16_t* t_row = tile_mat + static_cast<size_t>(a) * nu;
                                for (uint32_t u = 0u; u < nu; ++u) {
                                    const uint16_t d = static_cast<uint16_t>(xa ^ y_C[u0 + u]);
                                    t_row[u] = tbl.exp_table[kMod65535 -
                                                             static_cast<uint32_t>(tbl.log_table[d])];
                                }
                            }
                        } else {
                            const size_t tn = static_cast<size_t>(na) * static_cast<size_t>(nu);
                            for (uint32_t a = 0u; a < na; ++a) {
                                const uint32_t xa = x1[a0 + a];
                                for (uint32_t u = 0u; u < nu; ++u) {
                                    tile_diffs[static_cast<size_t>(a) * nu + u] = xa ^ y_C[u0 + u];
                                }
                            }
                            FieldOps<GF>::batch_inv(tile_diffs, tile_mat, tn);
                        }
                        ConstPlaneRows dc_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(kt,
                                             r1t_rows,
                                             na,
                                             dc_rows,
                                             nu,
                                             tile_mat,
                                             slab_len,
                                             /*accumulate=*/true,
                                             parallel_for);
                    }
                }

                // D_L = C_{T,L}^{-1} * r1_tilde
                for (uint32_t d0 = 0u; d0 < l; d0 += tile_dim) {
                    const uint32_t nd = (l - d0 < tile_dim) ? (l - d0) : tile_dim;
                    for (uint32_t d = 0u; d < nd; ++d) {
                        const uint32_t slot = static_cast<uint32_t>(seq_L[d0 + d] & ring_mask);
                        const size_t dst_off = static_cast<size_t>(slot) * plane_stride + cb;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            dst_ptrs[q][d] = src_planes[q] + dst_off;
                        }
                    }
                    PlaneRows dl_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    for (uint32_t a0 = 0u; a0 < l; a0 += tile_dim) {
                        const uint32_t na = (l - a0 < tile_dim) ? (l - a0) : tile_dim;
                        for (uint32_t a = 0u; a < na; ++a) {
                            const size_t row_off = static_cast<size_t>(a0 + a) * slab_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][a] = slab_buf[q] + row_off;
                            }
                        }
                        if constexpr (sizeof(GF) == 2u) {
                            uint32_t log_col[kCauchyTileSize];
                            for (uint32_t a = 0u; a < na; ++a) {
                                log_col[a] = tbl.log_table[l_col_scale[a0 + a]];
                            }
                            for (uint32_t d = 0u; d < nd; ++d) {
                                const uint16_t yd = y_L[d0 + d];
                                const uint32_t log_rd = tbl.log_table[l_row_scale[d0 + d]];
                                uint16_t* t_row = tile_mat + static_cast<size_t>(d) * na;
                                for (uint32_t a = 0u; a < na; ++a) {
                                    const uint16_t diff = static_cast<uint16_t>(yd ^ x1[a0 + a]);
                                    uint32_t s = log_rd + log_col[a];
                                    if (s >= kMod65535) {
                                        s -= kMod65535;
                                    }
                                    t_row[a] =
                                        tbl.exp_table[s + kMod65535 -
                                                      static_cast<uint32_t>(tbl.log_table[diff])];
                                }
                            }
                        } else {
                            const size_t tn = static_cast<size_t>(nd) * static_cast<size_t>(na);
                            for (uint32_t d = 0u; d < nd; ++d) {
                                const uint32_t yd = y_L[d0 + d];
                                for (uint32_t a = 0u; a < na; ++a) {
                                    tile_diffs[static_cast<size_t>(d) * na + a] = yd ^ x1[a0 + a];
                                }
                            }
                            FieldOps<GF>::batch_inv(tile_diffs, tile_inv, tn);
                            for (uint32_t d = 0u; d < nd; ++d) {
                                const uint32_t rd = l_row_scale[d0 + d];
                                for (uint32_t a = 0u; a < na; ++a) {
                                    const size_t pos = static_cast<size_t>(d) * na + a;
                                    tile_mat[pos] = gf32_mul_log_with_tables(
                                        gf32_mul_log_with_tables(rd, l_col_scale[a0 + a], tbl),
                                        tile_inv[pos],
                                        tbl);
                                }
                            }
                        }
                        ConstPlaneRows r1t_src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(
                                      src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                        run_matmul_slabs<GF>(kt,
                                             dl_rows,
                                             nd,
                                             r1t_src_rows,
                                             na,
                                             tile_mat,
                                             slab_len,
                                             /*accumulate=*/(a0 > 0u),
                                             parallel_for);
                    }
                }
            }
        }  // payload_scope unwound!

        out_h = h;
        out_solved = true;
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3 Master Loop:
    //   3a Degree-1 -> O(m) Dedup + Same-Coord Difference Peeling ->
    //   3b Closed Dense Cauchy -> 3c-0 Two-Window Hankel ->
    //   3c Staircase RREF + Interior Hall + Schur Cauchy
    // ------------------------------------------------------------------------

    template <typename GF>
    Status run_stage3(Deg1Queue& deg1_q,
                      uint64_t* newly_recovered,
                      uint32_t& num_newly_recovered,
                      uint32_t newly_recovered_cap,
                      Workspace& scratch,
                      ParallelForFn parallel_for,
                      bool* out_retire_cert = nullptr,
                      bool bounded_hot_scratch = false) noexcept {
        if (out_retire_cert != nullptr) {
            *out_retire_cert = false;
        }
        const KernelTable& kt = get_kernels();

        for (;;) {
            // 1. Always exhaust O(S) degree-1 peeling cascade first!
            {
                const Status pst = run_deg1_peeling<GF>(deg1_q,
                                                        newly_recovered,
                                                        num_newly_recovered,
                                                        newly_recovered_cap,
                                                        scratch,
                                                        parallel_for);
                if (!is_ok(pst)) {
                    return pst;
                }
            }

            if (num_active < 2u) {
                if (out_retire_cert != nullptr) {
                    *out_retire_cert = true;
                }
                return Status::Ok;
            }

            bool iter_retire_cert = true;

            uint64_t u_min = std::numeric_limits<uint64_t>::max();
            uint64_t u_max = 0u;
            for (uint32_t i = 0u; i < num_active; ++i) {
                const Equation& e = eqs[active_list[i]];
                if (e.win_start < u_min) {
                    u_min = e.win_start;
                }
                if (e.win_end > u_max) {
                    u_max = e.win_end;
                }
            }

            constexpr uint32_t kHotUnkCap = 128u;
            uint32_t u_cap =
                (bounded_hot_scratch && kHotUnkCap < ring_cap) ? kHotUnkCap : ring_cap;
            const uint32_t chosen_cap =
                (bounded_hot_scratch && num_active < ring_cap) ? num_active : ring_cap;

            Workspace::Scope s3_scope(scratch);
            const Workspace::Mark u_mark = scratch.mark();
            uint64_t* U_all = scratch.alloc<uint64_t>(u_cap);
            if (U_all == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            uint32_t total_unk = collect_unknowns_in_range(u_min, u_max, U_all, u_cap);
            if (total_unk == u_cap && u_cap < ring_cap) {
                scratch.rewind(u_mark);
                u_cap = ring_cap;
                U_all = scratch.alloc<uint64_t>(u_cap);
                if (U_all == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
                total_unk = collect_unknowns_in_range(u_min, u_max, U_all, u_cap);
            }
            if (total_unk == 0u) {
                if (out_retire_cert != nullptr) {
                    *out_retire_cert = true;
                }
                return Status::Ok;
            }
            EqDesc* eq_descs = scratch.alloc<EqDesc>(num_active);
            uint32_t* chosen_eqs = scratch.alloc<uint32_t>(chosen_cap);
            if (eq_descs == nullptr || chosen_eqs == nullptr) {
                return Status::WorkspaceTooSmall;
            }

            uint32_t desc_count = 0u;
            for (uint32_t i = 0u; i < num_active; ++i) {
                const uint32_t eq_idx = active_list[i];
                const Equation& e = eqs[eq_idx];
                const uint32_t clo = static_cast<uint32_t>(
                    std::lower_bound(U_all, U_all + total_unk, e.win_start) - U_all);
                const uint32_t chi = static_cast<uint32_t>(
                    std::lower_bound(U_all + clo, U_all + total_unk, e.win_end) - U_all);
                if (chi <= clo) {
                    continue;
                }
                eq_descs[desc_count++] = EqDesc{eq_idx, clo, chi, e.x_elem};
            }
            if (desc_count < 2u) {
                if (out_retire_cert != nullptr) {
                    *out_retire_cert = true;
                }
                return Status::Ok;
            }

            // 1b. O(m log m) exact duplicate pruning & same-coord endpoint difference peeling!
            //     Always shrinks the wider row (`cur ^= prev`) in a single reverse pass so
            //     neither `cur` nor `prev` ever moves its `first_unknown` earlier (BUG-06!),
            //     while `ComponentTx` logs every `XorEq` & `Retire` uniformly across committed
            //     and tentative rows for exact reverse rollback (`a63-3 P1-1`).
            std::sort(eq_descs, eq_descs + desc_count, [](const EqDesc& a, const EqDesc& b) noexcept {
                if (a.x_elem != b.x_elem) return a.x_elem < b.x_elem;
                if (a.col_lo != b.col_lo) return a.col_lo < b.col_lo;
                return a.col_hi < b.col_hi;
            });

            bool shrunk_any = false;
            uint32_t write_idx = 0u;
            for (uint32_t i = 0u; i < desc_count; ++i) {
                EqDesc cur = eq_descs[i];
                if (write_idx > 0u) {
                    EqDesc& prev = eq_descs[write_idx - 1u];
                    if (cur.x_elem == prev.x_elem && cur.col_lo == prev.col_lo &&
                        cur.col_hi == prev.col_hi) {
                        // Exact duplicate Cauchy row: verify consistency under strict mode (`3A`) & retire!
                        if (cfg.verify_wire_consistency &&
                            !are_eq_residuals_equal(prev.eq_idx, cur.eq_idx)) {
                            retire_committed_component_touching(
                                U_all[cur.col_lo], U_all[cur.col_hi - 1u] + 1u);
                            return Status::InvalidArgument;
                        }
                        // Always keep committed (tentative == 0) row over tentative duplicate!
                        if (eqs[prev.eq_idx].tentative != 0u && eqs[cur.eq_idx].tentative == 0u) {
                            retire_equation(prev.eq_idx);
                            prev = cur;
                        } else {
                            retire_equation(cur.eq_idx);
                        }
                        continue;
                    }
                }
                eq_descs[write_idx++] = cur;
            }
            desc_count = write_idx;

            if (desc_count >= 2u) {
                // Reverse pass over same (x_elem, col_lo) with `prev.col_hi < cur.col_hi`:
                // shrinks each wider `cur` against its immediate narrower neighbor `prev` in O(m)
                // without mutating `prev` before `i - 1` reads it!
                for (uint32_t i = desc_count; i-- > 1u;) {
                    const EqDesc& prev = eq_descs[i - 1u];
                    EqDesc& cur = eq_descs[i];
                    if (cur.x_elem == prev.x_elem && cur.col_lo == prev.col_lo &&
                        prev.col_hi < cur.col_hi) {
                        Equation& ec = eqs[cur.eq_idx];
                        const bool need_log_xor = (active_tx != nullptr) && (ec.tx_locked != 0u);
                        if (need_log_xor && active_tx->xor_ops >= active_tx->max_xor_ops) {
                            active_tx->xor_capped = true;
                            iter_retire_cert = false;
                            continue;
                        }
                        if (ec.in_prref != 0u) {
                            invalidate_prref();
                        }
                        if (need_log_xor) {
                            ++active_tx->xor_ops;
                            eqs[prev.eq_idx].tx_locked = 1u;
                            if (ec.tentative == 0u && eqs[prev.eq_idx].tentative != 0u) {
                                active_tx->mutated_committed_from_tentative = true;
                            }
                            active_tx->push(TxOp{TxOpKind::XorEq,
                                                 cur.eq_idx,
                                                 prev.eq_idx,
                                                 ec.deg,
                                                 ec.win_start,
                                                 ec.win_end});
                        }
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            kt.xor_buf(
                                eq_plane_row(cur.eq_idx, q), eq_plane_row(prev.eq_idx, q), l_bytes);
                        }
                        const uint64_t old_we = ec.win_end;
                        ec.win_start = U_all[prev.col_hi];
                        ec.win_end = U_all[cur.col_hi - 1u] + 1u;
                        if (old_we >= max_active_win_end && ec.win_end < old_we) {
                            max_active_win_end_dirty = true;
                        }
                        ec.deg = cur.col_hi - prev.col_hi;
                        if (ec.deg == 1u) {
                            deg1_q.push(cur.eq_idx, eqs);
                        }
                        cur.col_lo = prev.col_hi;
                        shrunk_any = true;
                    }
                }
            }
            if (shrunk_any) {
                continue;  // Restart to peel any newly created deg-1 rows & re-dedup!
            }

            if (desc_count >= 2u) {
                // Reverse pass over same (x_elem, col_hi) with `cur.col_lo < prev.col_lo`:
                // always shrinks wider `cur` to `[cur.col_lo, prev.col_lo)` while leaving narrower
                // `prev` (`[prev.col_lo, col_hi)`) untouched, preserving `BUG-06` lifetime AND
                // exposing solvable dense blocks / strict contradictions immediately (`a63-3 P1-1`)!
                std::sort(eq_descs, eq_descs + desc_count, [](const EqDesc& a, const EqDesc& b) noexcept {
                    if (a.x_elem != b.x_elem) return a.x_elem < b.x_elem;
                    if (a.col_hi != b.col_hi) return a.col_hi < b.col_hi;
                    return a.col_lo > b.col_lo;  // narrowest (largest col_lo) first
                });
                for (uint32_t i = desc_count; i-- > 1u;) {
                    const EqDesc& prev = eq_descs[i - 1u];
                    EqDesc& cur = eq_descs[i];
                    if (cur.x_elem == prev.x_elem && cur.col_hi == prev.col_hi &&
                        cur.col_lo < prev.col_lo) {
                        Equation& ec = eqs[cur.eq_idx];
                        const bool need_log_xor = (active_tx != nullptr) && (ec.tx_locked != 0u);
                        if (need_log_xor && active_tx->xor_ops >= active_tx->max_xor_ops) {
                            active_tx->xor_capped = true;
                            iter_retire_cert = false;
                            continue;
                        }
                        if (ec.in_prref != 0u) {
                            invalidate_prref();
                        }
                        if (need_log_xor) {
                            ++active_tx->xor_ops;
                            eqs[prev.eq_idx].tx_locked = 1u;
                            if (ec.tentative == 0u && eqs[prev.eq_idx].tentative != 0u) {
                                active_tx->mutated_committed_from_tentative = true;
                            }
                            active_tx->push(TxOp{TxOpKind::XorEq,
                                                 cur.eq_idx,
                                                 prev.eq_idx,
                                                 ec.deg,
                                                 ec.win_start,
                                                 ec.win_end});
                        }
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            kt.xor_buf(
                                eq_plane_row(cur.eq_idx, q), eq_plane_row(prev.eq_idx, q), l_bytes);
                        }
                        const uint64_t old_we = ec.win_end;
                        ec.win_start = U_all[cur.col_lo];
                        ec.win_end = U_all[prev.col_lo - 1u] + 1u;
                        if (old_we >= max_active_win_end && ec.win_end < old_we) {
                            max_active_win_end_dirty = true;
                        }
                        ec.deg = prev.col_lo - cur.col_lo;
                        if (ec.deg == 1u) {
                            deg1_q.push(cur.eq_idx, eqs);
                        }
                        cur.col_hi = prev.col_lo;
                        shrunk_any = true;
                    }
                }
            }

            if (shrunk_any) {
                continue;  // Restart to peel any newly created deg-1 rows & re-dedup!
            }
            if (desc_count < 2u) {
                if (out_retire_cert != nullptr) {
                    *out_retire_cert = iter_retire_cert;
                }
                return Status::Ok;
            }

            // Sort by (col_lo, col_hi, x_elem) for connected components & dense-block detection.
            std::sort(eq_descs, eq_descs + desc_count, [](const EqDesc& a, const EqDesc& b) noexcept {
                if (a.col_lo != b.col_lo) return a.col_lo < b.col_lo;
                if (a.col_hi != b.col_hi) return a.col_hi < b.col_hi;
                return a.x_elem < b.x_elem;
            });

            bool any_progress = false;

            // Unified solver for a connected (sub-)component `[sub_col_base, sub_col_base + sE)`
            // with `sm >= 2` equations (`sub_descs[0..sm-1]`, sorted by `(col_lo, col_hi, x_elem)`).
            auto solve_subcomponent = [&](const uint64_t* sub_U,
                                          uint32_t sE,
                                          const EqDesc* sub_descs,
                                          uint32_t sm,
                                          uint32_t sub_col_base,
                                          bool check_mds_wait) noexcept -> Status {
                const uint32_t sub_col_hi = sub_col_base + sE;
                if (check_mds_wait && sm < sE) {
                    bool same_full = true;
                    bool dist_x = true;
                    uint32_t prev_x = kInvalidCoord;
                    for (uint32_t j = 0u; j < sm; ++j) {
                        if (sub_descs[j].col_lo != sub_col_base ||
                            sub_descs[j].col_hi != sub_col_hi) {
                            same_full = false;
                            break;
                        }
                        if (j > 0u && sub_descs[j].x_elem == prev_x) {
                            dist_x = false;
                            break;
                        }
                        prev_x = sub_descs[j].x_elem;
                    }
                    if (same_full && dist_x) {
                        if (sE > rref_limit) {
                            iter_retire_cert = false;
                        }
                        return Status::Ok;  // O(1) MDS wait on isolated pure Cauchy sub-component!
                    }
                }

                // 3c-0. Exact Two-Window Staggered Staircase Hankel Fastpath (Track T3 / Theorem 4.3).
                if (sE >= kTwoWindowHankelMinE && sE <= rref_limit && sm >= sE) {
                    uint32_t hankel_h = 0u;
                    bool hankel_solved = false;
                    const Status hst = try_solve_two_window_hankel<GF>(sub_U,
                                                                       sE,
                                                                       sub_descs,
                                                                       sm,
                                                                       sub_col_base,
                                                                       chosen_eqs,
                                                                       hankel_h,
                                                                       hankel_solved,
                                                                       scratch,
                                                                       parallel_for);
                    if (!is_ok(hst)) {
                        return hst;
                    }
                    if (hankel_solved) {
                        for (uint32_t a = 0u; a < sE; ++a) {
                            eqs[chosen_eqs[a]].tmp_mark = 1u;
                        }
                        const Status vst = verify_candidates_before_commit<GF>(
                            sub_U, sE, scratch, parallel_for);
                        for (uint32_t a = 0u; a < sE; ++a) {
                            eqs[chosen_eqs[a]].tmp_mark = 0u;
                        }
                        if (!is_ok(vst)) {
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagTwoWindowHankelVerifyFail);
                            return vst;
                        }

                        stats.stage3_staircase_pivots += hankel_h;
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagTwoWindowHankelSolves);
                        for (uint32_t a = 0u; a < sE; ++a) {
                            retire_equation(chosen_eqs[a]);
                        }
                        const uint32_t wave_start = num_newly_recovered;
                        for (uint32_t b = 0u; b < sE; ++b) {
                            const uint64_t seq = sub_U[b];
                            mark_slot_known(seq);
                            ++stats.packets_recovered;
                            assert(num_newly_recovered < newly_recovered_cap);
                            if (num_newly_recovered < newly_recovered_cap) {
                                newly_recovered[num_newly_recovered++] = seq;
                            }
                        }
                        const uint32_t wave_cnt = num_newly_recovered - wave_start;
                        const Status cst = cancel_wave_known_from_equations<GF>(
                            sub_U, sE, wave_start, wave_cnt, deg1_q, parallel_for);
                        if (!is_ok(cst)) {
                            return cst;
                        }
                        any_progress = true;
                        return Status::Ok;
                    }
                }

                // 4. General Path 3c: Staggered / 0-Masked Staircase Solver!
                if (sE <= rref_limit && sm <= max_m_rref) {
                    bool prog = false;
                    bool retired = false;
                    bool deferred_dep = false;
                    const Status st = run_staircase_rref<GF>(sub_U,
                                                             sE,
                                                             sub_descs,
                                                             sm,
                                                             sub_col_base,
                                                             deg1_q,
                                                             newly_recovered,
                                                             num_newly_recovered,
                                                             newly_recovered_cap,
                                                             prog,
                                                             retired,
                                                             scratch,
                                                             parallel_for,
                                                             &deferred_dep);
                    if (!is_ok(st)) {
                        return st;
                    }
                    if (deferred_dep) {
                        iter_retire_cert = false;
                    }
                    if (prog) {
                        any_progress = true;
                    }
                    return Status::Ok;
                }
                if (sE <= rref_limit) {
                    iter_retire_cert = false;  // Truncated `sm > max_m_rref`!
                    bool prog = false;
                    bool retired = false;
                    const Status st = run_staircase_rref<GF>(sub_U,
                                                             sE,
                                                             sub_descs,
                                                             max_m_rref,
                                                             sub_col_base,
                                                             deg1_q,
                                                             newly_recovered,
                                                             num_newly_recovered,
                                                             newly_recovered_cap,
                                                             prog,
                                                             retired,
                                                             scratch,
                                                             parallel_for);
                    if (!is_ok(st)) {
                        return st;
                    }
                    if (prog || retired) {
                        any_progress = true;
                    }
                    return Status::Ok;
                }

                // Wide staggered component (sE > rref_limit):
                //   - Hall scan: interior Hall-closed sub-intervals [c_lo, c_lo + k), 2 <= k <= rref_limit.
                //   - Multi-block Schur: whole-component closed-form Schur reduction when sE - sum D_b <= rref_limit.
                auto run_wide_hall_scan = [&]() noexcept -> Status {
                    Workspace::Scope hall_scope(scratch);
                    EqDesc* sub_eqs = scratch.alloc<EqDesc>(max_m_rref);
                    uint32_t* cnt_by_len = scratch.alloc<uint32_t>(rref_limit + 1u);
                    if (sub_eqs == nullptr || cnt_by_len == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }

                    uint32_t anchor = 0u;
                    while (anchor < sm && !any_progress) {
                        const uint32_t c_lo = sub_descs[anchor].col_lo;
                        const uint32_t max_k = (sub_col_hi - c_lo < rref_limit)
                                                   ? (sub_col_hi - c_lo)
                                                   : rref_limit;
                        if (max_k >= 2u) {
                            std::memset(cnt_by_len,
                                        0,
                                        static_cast<size_t>(max_k + 1u) * sizeof(uint32_t));
                            for (uint32_t j = anchor; j < sm; ++j) {
                                if (sub_descs[j].col_lo >= c_lo + max_k) {
                                    break;
                                }
                                if (eqs[sub_descs[j].eq_idx].active == 0u) {
                                    continue;
                                }
                                if (sub_descs[j].col_hi <= c_lo + max_k) {
                                    ++cnt_by_len[sub_descs[j].col_hi - c_lo];
                                }
                            }
                            uint32_t pref = 0u;
                            for (uint32_t k = 1u; k <= max_k; ++k) {
                                pref += cnt_by_len[k];
                                if (k >= 2u && pref >= k) {
                                    uint32_t sub_m = 0u;
                                    for (uint32_t j = anchor; j < sm && sub_m < max_m_rref; ++j) {
                                        if (sub_descs[j].col_lo >= c_lo + k) {
                                            break;
                                        }
                                        if (eqs[sub_descs[j].eq_idx].active != 0u &&
                                            sub_descs[j].col_hi <= c_lo + k) {
                                            sub_eqs[sub_m++] = sub_descs[j];
                                        }
                                    }
                                    if (sub_m >= k) {
                                        bool prog = false;
                                        bool retired = false;
                                        bool deferred_dep = false;
                                        const Status st =
                                            run_staircase_rref<GF>(sub_U + (c_lo - sub_col_base),
                                                                   k,
                                                                   sub_eqs,
                                                                   sub_m,
                                                                   c_lo,
                                                                   deg1_q,
                                                                   newly_recovered,
                                                                   num_newly_recovered,
                                                                   newly_recovered_cap,
                                                                   prog,
                                                                   retired,
                                                                   scratch,
                                                                   parallel_for,
                                                                   &deferred_dep);
                                        if (!is_ok(st)) {
                                            return st;
                                        }
                                        if (deferred_dep) {
                                            iter_retire_cert = false;
                                        }
                                        if (prog || retired) {
                                            any_progress = true;
                                            break;
                                        }
                                    }
                                    break;  // Checked minimal Hall interval at this c_lo.
                                }
                            }
                        }
                        while (anchor < sm && sub_descs[anchor].col_lo == c_lo) {
                            ++anchor;
                        }
                    }
                    return Status::Ok;
                };

                auto run_wide_multi_schur = [&]() noexcept -> Status {
                    Workspace::Scope wide_schur_scope(scratch);
                    EqDesc* sub_eqs = scratch.alloc<EqDesc>(max_m_rref);
                    SupportGroup* groups = scratch.alloc<SupportGroup>(sm);
                    uint32_t* group_order_by_d = scratch.alloc<uint32_t>(sm);
                    uint32_t* group_order_by_slack = scratch.alloc<uint32_t>(sm);
                    SchurBlock* sel_blocks = scratch.alloc<SchurBlock>(sm);
                    uint32_t* cover_cnt = scratch.alloc_zeroed<uint32_t>(sE);
                    uint32_t* priv_cnt = scratch.alloc<uint32_t>(sm);
                    uint8_t* skip_group = scratch.alloc_zeroed<uint8_t>(sm);
                    uint32_t* sel_group_idx = scratch.alloc<uint32_t>(sm);
                    if (sub_eqs == nullptr || groups == nullptr || group_order_by_d == nullptr ||
                        group_order_by_slack == nullptr || sel_blocks == nullptr ||
                        cover_cnt == nullptr || priv_cnt == nullptr || skip_group == nullptr ||
                        sel_group_idx == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }

                    uint32_t num_groups = 0u;
                    uint32_t sum_d_max = 0u;
                    bool all_equal_da = true;
                    uint32_t first_da = 0u;
                    uint32_t gr = 0u;
                    while (gr < sm) {
                        const uint32_t g_lo = sub_descs[gr].col_lo;
                        const uint32_t g_hi = sub_descs[gr].col_hi;
                        uint32_t gr_end = gr + 1u;
                        while (gr_end < sm && sub_descs[gr_end].col_lo == g_lo &&
                               sub_descs[gr_end].col_hi == g_hi) {
                            ++gr_end;
                        }
                        uint32_t d_cnt = 0u;
                        uint32_t comm_cnt = 0u;
                        uint32_t prev_x = kInvalidCoord;
                        for (uint32_t j = gr; j < gr_end; ++j) {
                            const uint32_t eq_idx = sub_descs[j].eq_idx;
                            if (eqs[eq_idx].active == 0u) {
                                continue;
                            }
                            if (d_cnt == 0u || sub_descs[j].x_elem != prev_x) {
                                ++d_cnt;
                                if (eqs[eq_idx].tentative == 0u) {
                                    ++comm_cnt;
                                }
                                prev_x = sub_descs[j].x_elem;
                            }
                        }
                        if (d_cnt > 0u) {
                            const uint32_t span_g = g_hi - g_lo;
                            const uint32_t d_max_g =
                                (d_cnt < span_g) ? d_cnt : ((span_g > 1u) ? (span_g - 1u) : 0u);
                            sum_d_max += d_max_g;
                            if (num_groups == 0u) {
                                first_da = d_max_g;
                            }
                            if (d_max_g == 0u || d_max_g != first_da) {
                                all_equal_da = false;
                            }
                            groups[num_groups] = SupportGroup{gr,
                                                              gr_end,
                                                              g_lo - sub_col_base,
                                                              g_hi - sub_col_base,
                                                              d_cnt,
                                                              comm_cnt};
                            group_order_by_d[num_groups] = num_groups;
                            ++num_groups;
                        }
                        gr = gr_end;
                    }

                    // Exact Wide-Schur Impossibility Guard (`[M2-PGO-1]`):
                    // Every valid selection requires `total_D <= min(sm - 1, sum_g d_max_g)` (at
                    // least 1 residual row in R_2) AND `sE - total_D <= rref_limit`. Never skip on
                    // `sm < sE` alone (preserves `4 x 1026` rectangular wide-Schur recovery!).
                    const uint32_t max_possible_D =
                        (sm > 1u) ? (((sm - 1u) < sum_d_max) ? (sm - 1u) : sum_d_max) : 0u;
                    if (num_groups == 0u || max_possible_D < (sE - rref_limit)) {
                        return Status::Ok;
                    }

                    // Exact 2-Group Nested-Cauchy MDS Wait Theorem:
                    bool nested_mds_wait = false;
                    if (num_groups == 2u) {
                        const SupportGroup& g0 = groups[0];
                        const SupportGroup& g1 = groups[1];
                        const uint32_t span0 = g0.col_hi_rel - g0.col_lo_rel;
                        const uint32_t span1 = g1.col_hi_rel - g1.col_lo_rel;
                        const bool g0_in_g1 = (g1.col_lo_rel <= g0.col_lo_rel &&
                                               g0.col_hi_rel <= g1.col_hi_rel);
                        const bool g1_in_g0 = (g0.col_lo_rel <= g1.col_lo_rel &&
                                               g1.col_hi_rel <= g0.col_hi_rel);
                        if ((g0_in_g1 && g0.distinct_cnt < span0 &&
                             g1.distinct_cnt < (span1 - span0)) ||
                            (g1_in_g0 && g1.distinct_cnt < span1 &&
                             g0.distinct_cnt < (span0 - span1))) {
                            nested_mds_wait = true;
                        }
                    }

                    if (!nested_mds_wait) {
                        // Pre-sort group orders ONCE across all retries (`[M2-PGO-1]`):
                        std::sort(
                            group_order_by_d,
                            group_order_by_d + num_groups,
                            [&](uint32_t a, uint32_t b) noexcept {
                                const uint32_t sa = groups[a].col_hi_rel - groups[a].col_lo_rel;
                                const uint32_t sb = groups[b].col_hi_rel - groups[b].col_lo_rel;
                                const uint32_t da =
                                    (groups[a].distinct_cnt < sa) ? groups[a].distinct_cnt
                                                                  : (sa > 0u ? sa - 1u : 0u);
                                const uint32_t db =
                                    (groups[b].distinct_cnt < sb) ? groups[b].distinct_cnt
                                                                  : (sb > 0u ? sb - 1u : 0u);
                                if (da != db) {
                                    return da > db;
                                }
                                if (sa != sb) {
                                    return sa < sb;
                                }
                                if (groups[a].committed_cnt != groups[b].committed_cnt) {
                                    return groups[a].committed_cnt > groups[b].committed_cnt;
                                }
                                return groups[a].col_lo_rel < groups[b].col_lo_rel;
                            });
                        if (!all_equal_da) {
                            for (uint32_t k = 0u; k < num_groups; ++k) {
                                group_order_by_slack[k] = k;
                            }
                            std::sort(
                                group_order_by_slack,
                                group_order_by_slack + num_groups,
                                [&](uint32_t a, uint32_t b) noexcept {
                                    const uint32_t sa = groups[a].col_hi_rel - groups[a].col_lo_rel;
                                    const uint32_t sb = groups[b].col_hi_rel - groups[b].col_lo_rel;
                                    const uint32_t da =
                                        (groups[a].distinct_cnt < sa) ? groups[a].distinct_cnt
                                                                      : (sa > 0u ? sa - 1u : 0u);
                                    const uint32_t db =
                                        (groups[b].distinct_cnt < sb) ? groups[b].distinct_cnt
                                                                      : (sb > 0u ? sb - 1u : 0u);
                                    const uint32_t slack_a = (da > 0u) ? (sa - da) : ~uint32_t{0u};
                                    const uint32_t slack_b = (db > 0u) ? (sb - db) : ~uint32_t{0u};
                                    if (slack_a != slack_b) {
                                        return slack_a < slack_b;
                                    }
                                    if (da != db) {
                                        return da > db;
                                    }
                                    if (sa != sb) {
                                        return sa < sb;
                                    }
                                    if (groups[a].committed_cnt != groups[b].committed_cnt) {
                                        return groups[a].committed_cnt > groups[b].committed_cnt;
                                    }
                                    return groups[a].col_lo_rel < groups[b].col_lo_rel;
                                });
                        }

                        uint32_t num_sel = 0u;
                        uint32_t total_D = 0u;

                        auto try_select = [&](const uint32_t* order,
                                              const uint8_t* excluded) noexcept {
                            std::memset(cover_cnt, 0, static_cast<size_t>(sE) * sizeof(uint32_t));
                            num_sel = 0u;
                            total_D = 0u;

                            for (uint32_t oi = 0u; oi < num_groups; ++oi) {
                                const uint32_t gi = order[oi];
                                if (excluded != nullptr && excluded[gi] != 0u) {
                                    continue;
                                }
                                const SupportGroup& g = groups[gi];
                                const uint32_t g_span = g.col_hi_rel - g.col_lo_rel;
                                const uint32_t cand_d_max =
                                    (g.distinct_cnt < g_span)
                                        ? g.distinct_cnt
                                        : (g_span > 1u ? (g_span - 1u) : 0u);
                                if (cand_d_max == 0u) {
                                    continue;
                                }
                                uint32_t cand_priv = 0u;
                                for (uint32_t c = g.col_lo_rel; c < g.col_hi_rel; ++c) {
                                    if (cover_cnt[c] == 0u) {
                                        ++cand_priv;
                                    }
                                }
                                const uint32_t new_d =
                                    (cand_d_max < cand_priv) ? cand_d_max : cand_priv;
                                if (new_d == 0u) {
                                    continue;
                                }
                                const bool need_more = (num_sel == 0u) ||
                                                       (sE - total_D > rref_limit) ||
                                                       (new_d >= 16u);
                                if (!need_more) {
                                    continue;
                                }
                                bool compat = true;
                                uint32_t total_drop = 0u;
                                for (uint32_t b = 0u; b < num_sel; ++b) {
                                    const uint32_t ov_lo =
                                        (g.col_lo_rel > sel_blocks[b].g_lo_rel)
                                            ? g.col_lo_rel
                                            : sel_blocks[b].g_lo_rel;
                                    const uint32_t ov_hi =
                                        (g.col_hi_rel < sel_blocks[b].g_hi_rel)
                                            ? g.col_hi_rel
                                            : sel_blocks[b].g_hi_rel;
                                    if (ov_lo < ov_hi) {
                                        uint32_t lost = 0u;
                                        for (uint32_t c = ov_lo; c < ov_hi; ++c) {
                                            if (cover_cnt[c] == 1u) {
                                                ++lost;
                                            }
                                        }
                                        if (priv_cnt[b] <= lost) {
                                            compat = false;
                                            break;
                                        }
                                        const uint32_t rem_priv = priv_cnt[b] - lost;
                                        if (sel_blocks[b].D > rem_priv) {
                                            total_drop += (sel_blocks[b].D - rem_priv);
                                        }
                                    }
                                }
                                if (!compat || new_d <= total_drop) {
                                    continue;
                                }

                                for (uint32_t b = 0u; b < num_sel; ++b) {
                                    const uint32_t ov_lo =
                                        (g.col_lo_rel > sel_blocks[b].g_lo_rel)
                                            ? g.col_lo_rel
                                            : sel_blocks[b].g_lo_rel;
                                    const uint32_t ov_hi =
                                        (g.col_hi_rel < sel_blocks[b].g_hi_rel)
                                            ? g.col_hi_rel
                                            : sel_blocks[b].g_hi_rel;
                                    if (ov_lo < ov_hi) {
                                        uint32_t lost = 0u;
                                        for (uint32_t c = ov_lo; c < ov_hi; ++c) {
                                            if (cover_cnt[c] == 1u) {
                                                ++lost;
                                            }
                                        }
                                        priv_cnt[b] -= lost;
                                        if (sel_blocks[b].D > priv_cnt[b]) {
                                            total_D -= (sel_blocks[b].D - priv_cnt[b]);
                                            sel_blocks[b].D = priv_cnt[b];
                                        }
                                    }
                                }
                                for (uint32_t c = g.col_lo_rel; c < g.col_hi_rel; ++c) {
                                    ++cover_cnt[c];
                                }

                                sel_blocks[num_sel] =
                                    SchurBlock{g.col_lo_rel, g.col_hi_rel, total_D, new_d, 0u, 0u};
                                sel_group_idx[num_sel] = gi;
                                priv_cnt[num_sel] = cand_priv;
                                total_D += new_d;
                                ++num_sel;
                            }
                        };

                        // Attempt 1: largest distinct_cnt first (narrower & committed on ties).
                        try_select(group_order_by_d, nullptr);
                        // Attempt 2: smallest slack (span - D) first (skip when all da identical!).
                        if (!all_equal_da &&
                            (num_sel == 0u || sE <= total_D || (sE - total_D) > rref_limit)) {
                            try_select(group_order_by_slack, nullptr);
                        }
                        // Attempt 3: iteratively exclude widest blocking selected group!
                        const uint32_t max_retries = (num_groups < 16u) ? num_groups : 16u;
                        for (uint32_t retry = 0u;
                             retry < max_retries &&
                             (num_sel == 0u || sE <= total_D || (sE - total_D) > rref_limit);
                             ++retry) {
                            if (num_sel == 0u) {
                                break;
                            }
                            uint32_t worst_gi = sel_group_idx[0];
                            uint32_t worst_slack =
                                (groups[worst_gi].col_hi_rel - groups[worst_gi].col_lo_rel) -
                                sel_blocks[0].D;
                            for (uint32_t b = 1u; b < num_sel; ++b) {
                                const uint32_t gi = sel_group_idx[b];
                                const uint32_t sl =
                                    (groups[gi].col_hi_rel - groups[gi].col_lo_rel) -
                                    sel_blocks[b].D;
                                if (sl > worst_slack) {
                                    worst_slack = sl;
                                    worst_gi = gi;
                                }
                            }
                            skip_group[worst_gi] = 1u;
                            try_select(group_order_by_d, skip_group);
                            if (!all_equal_da &&
                                (num_sel == 0u || sE <= total_D || (sE - total_D) > rref_limit)) {
                                try_select(group_order_by_slack, skip_group);
                            }
                        }

                        if (num_sel >= 1u && total_D >= 1u && sE > total_D &&
                            (sE - total_D) <= rref_limit) {
                            uint32_t cursor = 0u;
                            for (uint32_t b = 0u; b < num_sel; ++b) {
                                const SupportGroup& g = groups[sel_group_idx[b]];
                                sel_blocks[b].r1_off = cursor;
                                uint32_t prev_x = kInvalidCoord;
                                uint32_t added_d = 0u;
                                for (uint32_t j = g.eq_begin;
                                     j < g.eq_end && added_d < sel_blocks[b].D; ++j) {
                                    const uint32_t eq_idx = sub_descs[j].eq_idx;
                                    if (eqs[eq_idx].active == 0u) {
                                        continue;
                                    }
                                    if (added_d == 0u || sub_descs[j].x_elem != prev_x) {
                                        chosen_eqs[cursor++] = eq_idx;
                                        eqs[eq_idx].tmp_mark = 1u;
                                        ++added_d;
                                        prev_x = sub_descs[j].x_elem;
                                    }
                                }
                                sel_blocks[b].D = added_d;
                            }
                            total_D = cursor;

                            uint32_t sub_m2 = 0u;
                            for (uint32_t pass = 0u; pass < 2u && sub_m2 < max_m_rref; ++pass) {
                                for (uint32_t j = 0u; j < sm && sub_m2 < max_m_rref; ++j) {
                                    const uint32_t eq_idx = sub_descs[j].eq_idx;
                                    if (eqs[eq_idx].active == 0u || eqs[eq_idx].tmp_mark != 0u) {
                                        continue;
                                    }
                                    const bool is_narrow =
                                        (sub_descs[j].col_hi - sub_descs[j].col_lo) <= rref_limit;
                                    if ((pass == 0u && is_narrow) || (pass == 1u && !is_narrow)) {
                                        sub_eqs[sub_m2++] = sub_descs[j];
                                    }
                                }
                            }
                            for (uint32_t a = 0u; a < total_D; ++a) {
                                eqs[chosen_eqs[a]].tmp_mark = 0u;
                            }

                            if (total_D >= 1u && sE > total_D && (sE - total_D) <= rref_limit &&
                                sub_m2 >= 1u) {
                                bool prog = false;
                                bool retired = false;
                                bool deferred_dep = false;
                                const Status st =
                                    run_multi_schur_cauchy_rref<GF>(sub_U,
                                                                    sE,
                                                                    sub_col_base,
                                                                    sel_blocks,
                                                                    num_sel,
                                                                    cover_cnt,
                                                                    chosen_eqs,
                                                                    total_D,
                                                                    sub_eqs,
                                                                    sub_m2,
                                                                    deg1_q,
                                                                    newly_recovered,
                                                                    num_newly_recovered,
                                                                    newly_recovered_cap,
                                                                    prog,
                                                                    retired,
                                                                    scratch,
                                                                    parallel_for,
                                                                    &deferred_dep);
                                if (!is_ok(st)) {
                                    return st;
                                }
                                if (deferred_dep) {
                                    iter_retire_cert = false;
                                }
                                if (prog || retired) {
                                    any_progress = true;
                                }
                            }
                        }
                    }
                    return Status::Ok;
                };

                const Status st_hall = run_wide_hall_scan();
                if (!is_ok(st_hall)) {
                    return st_hall;
                }
                if (!any_progress) {
                    const Status st_schur = run_wide_multi_schur();
                    if (!is_ok(st_schur)) {
                        return st_schur;
                    }
                }
                if (!any_progress) {
                    iter_retire_cert = false;  // Unresolved wide component (`sE > rref_limit`).
                }
                return Status::Ok;
            };

            uint32_t idx = 0u;
            while (idx < desc_count) {
                const uint32_t comp_eq_begin = idx;
                const uint32_t comp_col_lo = eq_descs[idx].col_lo;
                uint32_t comp_col_hi = eq_descs[idx].col_hi;
                ++idx;
                while (idx < desc_count && eq_descs[idx].col_lo < comp_col_hi) {
                    if (eq_descs[idx].col_hi > comp_col_hi) {
                        comp_col_hi = eq_descs[idx].col_hi;
                    }
                    ++idx;
                }
                const uint32_t comp_eq_end = idx;
                const uint32_t m = comp_eq_end - comp_eq_begin;
                const uint32_t E = comp_col_hi - comp_col_lo;
                if (m < 2u) {
                    continue;
                }

                // 2. Fastpath 3b: Scan identical-(col_lo, col_hi) groups for ANY closed dense
                //    unmasked Cauchy block of size k = col_hi - col_lo.
                bool dense_solved = false;
                bool all_same_full_support = true;
                bool all_distinct_x = true;

                uint32_t r = comp_eq_begin;
                while (r < comp_eq_end) {
                    const uint32_t g_lo = eq_descs[r].col_lo;
                    const uint32_t g_hi = eq_descs[r].col_hi;
                    if (g_lo != comp_col_lo || g_hi != comp_col_hi) {
                        all_same_full_support = false;
                    }
                    uint32_t r_end = r + 1u;
                    while (r_end < comp_eq_end && eq_descs[r_end].col_lo == g_lo &&
                           eq_descs[r_end].col_hi == g_hi) {
                        ++r_end;
                    }

                    const uint32_t k = g_hi - g_lo;
                    uint32_t distinct_cnt = 0u;
                    uint32_t prev_x = kInvalidCoord;
                    for (uint32_t j = r; j < r_end; ++j) {
                        if (j == r || eq_descs[j].x_elem != prev_x) {
                            if (distinct_cnt < k) {
                                chosen_eqs[distinct_cnt] = eq_descs[j].eq_idx;
                            }
                            ++distinct_cnt;
                            prev_x = eq_descs[j].x_elem;
                        } else {
                            all_distinct_x = false;
                        }
                    }

                    if (distinct_cnt >= k) {
                        const Status st = solve_dense_cauchy_block<GF>(
                            U_all + g_lo, chosen_eqs, k, scratch, parallel_for);
                        if (!is_ok(st)) {
                            return st;
                        }
                        for (uint32_t a = 0u; a < k; ++a) {
                            eqs[chosen_eqs[a]].tmp_mark = 1u;
                        }
                        const Status vst = verify_candidates_before_commit<GF>(
                            U_all + g_lo, k, scratch, parallel_for);
                        for (uint32_t a = 0u; a < k; ++a) {
                            eqs[chosen_eqs[a]].tmp_mark = 0u;
                        }
                        if (!is_ok(vst)) {
                            if (vst == Status::InvalidArgument) {
                                retire_committed_component_touching(
                                    U_all[comp_col_lo], U_all[comp_col_hi - 1u] + 1u);
                            }
                            return vst;
                        }

                        ++stats.stage3_dense_cauchy_solves;
                        for (uint32_t a = 0u; a < k; ++a) {
                            retire_equation(chosen_eqs[a]);
                        }
                        const uint32_t wave_start = num_newly_recovered;
                        for (uint32_t b = 0u; b < k; ++b) {
                            const uint64_t seq = U_all[g_lo + b];
                            mark_slot_known(seq);
                            ++stats.packets_recovered;
                            assert(num_newly_recovered < newly_recovered_cap);
                            if (num_newly_recovered < newly_recovered_cap) {
                                newly_recovered[num_newly_recovered++] = seq;
                            }
                        }
                        const uint32_t wave_cnt = num_newly_recovered - wave_start;
                        const Status cst = cancel_wave_known_from_equations<GF>(
                            U_all + g_lo, k, wave_start, wave_cnt, deg1_q, parallel_for);
                        if (!is_ok(cst)) {
                            if (cst == Status::InvalidArgument) {
                                retire_committed_component_touching(
                                    U_all[comp_col_lo], U_all[comp_col_hi - 1u] + 1u);
                            }
                            return cst;
                        }
                        dense_solved = true;
                        any_progress = true;
                        break;
                    }
                    r = r_end;
                }
                if (dense_solved) {
                    break;
                }

                // 3. Exact Cauchy MDS Wait Check: pure unmasked Cauchy block with m < E -> O(1) wait!
                if (all_same_full_support && all_distinct_x && m < E) {
                    if (E > rref_limit) {
                        iter_retire_cert = false;
                    }
                    continue;
                }

                // 3a. [M2-PGO-1A] Exact Cauchy Core Peeling + Sub-Component Repartitioning:
                //     Outer `core_scope` holds compacted `(U_core, core_descs)` only when `m_alive < m`;
                //     inner `peel_tmp_scope` unwinds strictly BEFORE any inner solver runs!
                bool peeled_any = false;
                const uint32_t min_em_comp = (m < E) ? m : E;
                if (!(E <= prref_col_cap && min_em_comp <= prref_row_cap && m <= 3u)) {
                    Workspace::Scope core_scope(scratch);
                    uint64_t* U_core = scratch.alloc<uint64_t>(E);
                    EqDesc* core_descs = scratch.alloc<EqDesc>(m);
                    if (U_core == nullptr || core_descs == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }
                    uint32_t core_m = m;

                    {
                        Workspace::Scope peel_tmp_scope(scratch);
                        const EqDesc* comp_eqs = eq_descs + comp_eq_begin;
                        uint32_t* pts = scratch.alloc<uint32_t>(m * 2u);
                        if (pts == nullptr) {
                            return Status::WorkspaceTooSmall;
                        }
                        for (uint32_t ri = 0u; ri < m; ++ri) {
                            pts[ri * 2u] = comp_eqs[ri].col_lo - comp_col_lo;
                            pts[ri * 2u + 1u] = comp_eqs[ri].col_hi - comp_col_lo;
                        }
                        std::sort(pts, pts + m * 2u);
                        const uint32_t num_pts =
                            static_cast<uint32_t>(std::unique(pts, pts + m * 2u) - pts);
                        const uint32_t K = (num_pts > 1u) ? (num_pts - 1u) : 0u;
                        const bool skip_small_prref_peel =
                            (E <= prref_col_cap && min_em_comp <= prref_row_cap && K < 7u);

                        if (K >= 2u && !skip_small_prref_peel) {
                            uint32_t* seg_w = scratch.alloc<uint32_t>(K);
                            uint32_t* seg_deg = scratch.alloc_zeroed<uint32_t>(K);
                            uint32_t* seg_xor = scratch.alloc_zeroed<uint32_t>(K);
                            uint32_t* seg_core_off = scratch.alloc<uint32_t>(K + 1u);
                            uint32_t* row_slo = scratch.alloc<uint32_t>(m);
                            uint32_t* row_shi = scratch.alloc<uint32_t>(m);
                            uint32_t* row_priv = scratch.alloc_zeroed<uint32_t>(m);
                            uint32_t* peel_q = scratch.alloc<uint32_t>(m);
                            uint8_t* row_alive = scratch.alloc<uint8_t>(m);
                            uint8_t* in_peel_q = scratch.alloc_zeroed<uint8_t>(m);
                            if (seg_w == nullptr || seg_deg == nullptr || seg_xor == nullptr ||
                                seg_core_off == nullptr || row_slo == nullptr ||
                                row_shi == nullptr || row_priv == nullptr || peel_q == nullptr ||
                                row_alive == nullptr || in_peel_q == nullptr) {
                                return Status::WorkspaceTooSmall;
                            }

                            for (uint32_t s = 0u; s < K; ++s) {
                                seg_w[s] = pts[s + 1u] - pts[s];
                            }
                            for (uint32_t ri = 0u; ri < m; ++ri) {
                                const uint32_t slo = static_cast<uint32_t>(
                                    std::lower_bound(pts,
                                                     pts + num_pts,
                                                     comp_eqs[ri].col_lo - comp_col_lo) -
                                    pts);
                                const uint32_t shi = static_cast<uint32_t>(
                                    std::lower_bound(pts + slo,
                                                     pts + num_pts,
                                                     comp_eqs[ri].col_hi - comp_col_lo) -
                                    pts);
                                row_slo[ri] = slo;
                                row_shi[ri] = shi;
                                row_alive[ri] = 1u;
                                seg_deg[slo] += 1u;
                                seg_xor[slo] ^= ri;
                                if (shi < K) {
                                    seg_deg[shi] -= 1u;
                                    seg_xor[shi] ^= ri;
                                }
                            }
                            uint32_t run_deg = 0u;
                            uint32_t run_xor = 0u;
                            for (uint32_t s = 0u; s < K; ++s) {
                                run_deg += seg_deg[s];
                                run_xor ^= seg_xor[s];
                                seg_deg[s] = run_deg;
                                seg_xor[s] = run_xor;
                                if (run_deg == 1u) {
                                    row_priv[run_xor] += seg_w[s];
                                }
                            }

                            uint32_t pq_head = 0u;
                            uint32_t pq_tail = 0u;
                            for (uint32_t ri = 0u; ri < m; ++ri) {
                                if (row_priv[ri] >= 2u) {
                                    peel_q[pq_tail++] = ri;
                                    in_peel_q[ri] = 1u;
                                }
                            }

                            uint32_t m_alive = m;
                            bool peeled_prref_row = false;
                            auto peel_row = [&](uint32_t ri) noexcept {
                                if (row_alive[ri] == 0u) {
                                    return;
                                }
                                row_alive[ri] = 0u;
                                --m_alive;
                                if (eqs[comp_eqs[ri].eq_idx].in_prref != 0u) {
                                    peeled_prref_row = true;
                                }
                                const uint32_t s0 = row_slo[ri];
                                const uint32_t s1 = row_shi[ri];
                                for (uint32_t s = s0; s < s1; ++s) {
                                    const uint32_t old_d = seg_deg[s];
                                    seg_deg[s] = old_d - 1u;
                                    seg_xor[s] ^= ri;
                                    if (old_d == 2u) {
                                        const uint32_t sole = seg_xor[s];
                                        row_priv[sole] += seg_w[s];
                                        if (row_alive[sole] != 0u && in_peel_q[sole] == 0u &&
                                            row_priv[sole] >= 2u) {
                                            peel_q[pq_tail++] = sole;
                                            in_peel_q[sole] = 1u;
                                        }
                                    }
                                }
                            };

                            uint32_t sL = 0u;
                            uint32_t sR = K;
                            for (;;) {
                                while (pq_head < pq_tail) {
                                    peel_row(peel_q[pq_head++]);
                                }
                                if (m_alive == 0u) {
                                    break;
                                }
                                while (sL < sR && seg_deg[sL] == 0u) {
                                    ++sL;
                                }
                                while (sR > sL && seg_deg[sR - 1u] == 0u) {
                                    --sR;
                                }
                                if (sL >= sR) {
                                    break;
                                }

                                auto try_peel_extreme = [&](bool from_left) noexcept -> bool {
                                    const uint32_t end_s = from_left ? sL : (sR - 1u);
                                    const uint32_t b = seg_deg[end_s];
                                    if (b < 2u || b > 32u) {
                                        return false;
                                    }
                                    uint32_t B[32]{};
                                    uint32_t bx[32]{};
                                    uint32_t bc = 0u;
                                    uint32_t bound_seg = from_left ? sR : sL;
                                    for (uint32_t ri = 0u; ri < m; ++ri) {
                                        if (row_alive[ri] != 0u && row_slo[ri] <= end_s &&
                                            row_shi[ri] > end_s) {
                                            if (bc >= b) {
                                                return false;
                                            }
                                            const uint32_t xe = comp_eqs[ri].x_elem;
                                            for (uint32_t k = 0u; k < bc; ++k) {
                                                if (bx[k] == xe) {
                                                    return false;
                                                }
                                            }
                                            B[bc] = ri;
                                            bx[bc] = xe;
                                            ++bc;
                                            if (from_left) {
                                                if (row_shi[ri] < bound_seg) {
                                                    bound_seg = row_shi[ri];
                                                }
                                            } else {
                                                if (row_slo[ri] > bound_seg) {
                                                    bound_seg = row_slo[ri];
                                                }
                                            }
                                        }
                                    }
                                    if (bc != b) {
                                        return false;
                                    }
                                    uint32_t cut = 0u;
                                    if (from_left) {
                                        for (uint32_t s = sL; s < bound_seg && seg_deg[s] == b;
                                             ++s) {
                                            cut += seg_w[s];
                                        }
                                    } else {
                                        for (uint32_t s = sR;
                                             s > bound_seg && seg_deg[s - 1u] == b; --s) {
                                            cut += seg_w[s - 1u];
                                        }
                                    }
                                    // STRICT `cut >= b + 1` (`cut == b` is a square b x b block!).
                                    if (cut <= b) {
                                        return false;
                                    }
                                    for (uint32_t k = 0u; k < b; ++k) {
                                        peel_row(B[k]);
                                    }
                                    return true;
                                };

                                if (!try_peel_extreme(true) &&
                                    !(sL < sR && try_peel_extreme(false))) {
                                    break;
                                }
                            }

                            if (m_alive < m) {
                                peeled_any = true;
                                core_m = m_alive;
                                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagCorePeels);
                                if (peeled_prref_row) {
                                    invalidate_prref();
                                }
                                if (m_alive > 0u) {
                                    uint32_t off = 0u;
                                    seg_core_off[0] = 0u;
                                    for (uint32_t s = 0u; s < K; ++s) {
                                        if (seg_deg[s] > 0u) {
                                            const uint32_t p0 = pts[s];
                                            const uint32_t w = seg_w[s];
                                            std::memcpy(U_core + off,
                                                        U_all + comp_col_lo + p0,
                                                        static_cast<size_t>(w) * sizeof(uint64_t));
                                            off += w;
                                        }
                                        seg_core_off[s + 1u] = off;
                                    }
                                    uint32_t cw = 0u;
                                    for (uint32_t ri = 0u; ri < m; ++ri) {
                                        if (row_alive[ri] != 0u) {
                                            core_descs[cw++] = EqDesc{comp_eqs[ri].eq_idx,
                                                                      seg_core_off[row_slo[ri]],
                                                                      seg_core_off[row_shi[ri]],
                                                                      comp_eqs[ri].x_elem};
                                        }
                                    }
                                    assert(cw == m_alive);
                                }
                            }
                        }
                    }  // `peel_tmp_scope` unwound BEFORE any sub-component inner solve!

                    if (peeled_any) {
                        if (core_m == 0u) {
                            continue;
                        }
                        std::sort(core_descs,
                                  core_descs + core_m,
                                  [](const EqDesc& a, const EqDesc& b) noexcept {
                                      if (a.col_lo != b.col_lo) return a.col_lo < b.col_lo;
                                      if (a.col_hi != b.col_hi) return a.col_hi < b.col_hi;
                                      return a.x_elem < b.x_elem;
                                  });
                        uint32_t sub_idx = 0u;
                        while (sub_idx < core_m) {
                            const uint32_t sub_eq_begin = sub_idx;
                            const uint32_t sub_col_lo = core_descs[sub_idx].col_lo;
                            uint32_t sub_col_hi = core_descs[sub_idx].col_hi;
                            ++sub_idx;
                            while (sub_idx < core_m && core_descs[sub_idx].col_lo < sub_col_hi) {
                                if (core_descs[sub_idx].col_hi > sub_col_hi) {
                                    sub_col_hi = core_descs[sub_idx].col_hi;
                                }
                                ++sub_idx;
                            }
                            const uint32_t sm = sub_idx - sub_eq_begin;
                            const uint32_t sE = sub_col_hi - sub_col_lo;
                            if (sm < 2u) {
                                continue;
                            }
                            const Status sst = solve_subcomponent(U_core + sub_col_lo,
                                                                  sE,
                                                                  core_descs + sub_eq_begin,
                                                                  sm,
                                                                  sub_col_lo,
                                                                  /*check_mds_wait=*/true);
                            if (!is_ok(sst)) {
                                if (sst == Status::InvalidArgument) {
                                    retire_committed_component_touching(
                                        U_all[comp_col_lo], U_all[comp_col_hi - 1u] + 1u);
                                }
                                return sst;
                            }
                            if (any_progress) {
                                break;
                            }
                        }
                        if (any_progress) {
                            break;
                        }
                        continue;
                    }
                }  // `core_scope` unwound cleanly when `!peeled_any`!

                const Status sst = solve_subcomponent(U_all + comp_col_lo,
                                                      E,
                                                      eq_descs + comp_eq_begin,
                                                      m,
                                                      comp_col_lo,
                                                      /*check_mds_wait=*/false);
                if (!is_ok(sst)) {
                    if (sst == Status::InvalidArgument) {
                        retire_committed_component_touching(
                            U_all[comp_col_lo], U_all[comp_col_hi - 1u] + 1u);
                    }
                    return sst;
                }
                if (any_progress) {
                    break;
                }
            }

            if (!any_progress) {
                // Verify all same-coordinate interval cycle dependencies (exact GF(2) spanning
                // forest fundamental-cycle basis) and extract any 1-gap tree-path singletons
                // skipped by destructive `<` endpoint reductions (`#232` P0 #1)!
                bool cycle_recovered = false;
                uint64_t cycle_seq = 0u;
                if (desc_count >= 2u) {
                    std::sort(eq_descs, eq_descs + desc_count, [](const EqDesc& a, const EqDesc& b) noexcept {
                        if (a.x_elem != b.x_elem) return a.x_elem < b.x_elem;
                        if (a.col_lo != b.col_lo) return a.col_lo < b.col_lo;
                        return a.col_hi < b.col_hi;
                    });
                    uint32_t max_g = 0u;
                    uint32_t g0 = 0u;
                    while (g0 < desc_count) {
                        uint32_t g1 = g0 + 1u;
                        while (g1 < desc_count && eq_descs[g1].x_elem == eq_descs[g0].x_elem) {
                            ++g1;
                        }
                        if (g1 - g0 > max_g) {
                            max_g = g1 - g0;
                        }
                        g0 = g1;
                    }
                    if (max_g >= 2u) {
                        Workspace::Scope cycle_scope(scratch);
                        const uint32_t max_e2 = max_g * 2u;
                        const uint32_t v_cap =
                            (max_e2 < (total_unk + 1u)) ? max_e2 : (total_unk + 1u);
                        uint32_t* verts = scratch.alloc<uint32_t>(max_e2);
                        uint32_t* edge_u = scratch.alloc<uint32_t>(max_g);
                        uint32_t* edge_v = scratch.alloc<uint32_t>(max_g);
                        uint8_t* is_tree = scratch.alloc<uint8_t>(max_g);
                        uint32_t* head = scratch.alloc<uint32_t>(v_cap + 1u);
                        uint32_t* cur_pos = scratch.alloc<uint32_t>(v_cap);
                        uint32_t* adj_to = scratch.alloc<uint32_t>(max_e2);
                        uint32_t* adj_eq = scratch.alloc<uint32_t>(max_e2);
                        uint32_t* adj_eid = scratch.alloc<uint32_t>(max_e2);
                        uint32_t* bfs_q = scratch.alloc<uint32_t>(v_cap);
                        uint32_t* parent_v = scratch.alloc<uint32_t>(v_cap);
                        uint32_t* parent_eq = scratch.alloc<uint32_t>(v_cap);
                        uint32_t* depth = scratch.alloc<uint32_t>(v_cap);
                        uint32_t* comp_id = scratch.alloc<uint32_t>(v_cap);
                        uint8_t* tmp_p[4]{};
                        bool alloc_ok =
                            (verts != nullptr && edge_u != nullptr && edge_v != nullptr &&
                             is_tree != nullptr && head != nullptr && cur_pos != nullptr &&
                             adj_to != nullptr && adj_eq != nullptr && adj_eid != nullptr &&
                             bfs_q != nullptr && parent_v != nullptr && parent_eq != nullptr &&
                             depth != nullptr && comp_id != nullptr);
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes && alloc_ok; ++q) {
                            tmp_p[q] = scratch.alloc<uint8_t>(plane_stride, kWorkspaceAlignment);
                            if (tmp_p[q] == nullptr) {
                                alloc_ok = false;
                            }
                        }
                        if (!alloc_ok) {
                            return Status::WorkspaceTooSmall;
                        }

                        auto xor_tree_path = [&](uint32_t a, uint32_t b) noexcept {
                            auto xor_edge = [&](uint32_t eq_idx) noexcept {
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    kt.xor_buf(tmp_p[q], eq_plane_row(eq_idx, q), l_bytes);
                                }
                            };
                            while (depth[a] > depth[b]) {
                                xor_edge(parent_eq[a]);
                                a = parent_v[a];
                            }
                            while (depth[b] > depth[a]) {
                                xor_edge(parent_eq[b]);
                                b = parent_v[b];
                            }
                            while (a != b) {
                                xor_edge(parent_eq[a]);
                                xor_edge(parent_eq[b]);
                                a = parent_v[a];
                                b = parent_v[b];
                            }
                        };

                        g0 = 0u;
                        while (g0 < desc_count) {
                            uint32_t g1 = g0 + 1u;
                            while (g1 < desc_count && eq_descs[g1].x_elem == eq_descs[g0].x_elem) {
                                ++g1;
                            }
                            const uint32_t g_cnt = g1 - g0;
                            if (g_cnt >= 2u) {
                                uint32_t active_g = 0u;
                                for (uint32_t k = 0u; k < g_cnt; ++k) {
                                    const EqDesc& d = eq_descs[g0 + k];
                                    if (eqs[d.eq_idx].active == 0u) {
                                        continue;
                                    }
                                    verts[active_g * 2u] = d.col_lo;
                                    verts[active_g * 2u + 1u] = d.col_hi;
                                    ++active_g;
                                }
                                if (active_g >= 2u) {
                                    std::sort(verts, verts + active_g * 2u);
                                    const uint32_t V = static_cast<uint32_t>(
                                        std::unique(verts, verts + active_g * 2u) - verts);
                                    std::memset(head, 0, static_cast<size_t>(V + 1u) * sizeof(uint32_t));
                                    uint32_t eid = 0u;
                                    for (uint32_t k = 0u; k < g_cnt; ++k) {
                                        const EqDesc& d = eq_descs[g0 + k];
                                        if (eqs[d.eq_idx].active == 0u) {
                                            continue;
                                        }
                                        const uint32_t u = static_cast<uint32_t>(
                                            std::lower_bound(verts, verts + V, d.col_lo) - verts);
                                        const uint32_t v = static_cast<uint32_t>(
                                            std::lower_bound(verts, verts + V, d.col_hi) - verts);
                                        edge_u[eid] = u;
                                        edge_v[eid] = v;
                                        is_tree[eid] = 0u;
                                        ++head[u + 1u];
                                        ++head[v + 1u];
                                        ++eid;
                                    }
                                    for (uint32_t v = 0u; v < V; ++v) {
                                        head[v + 1u] += head[v];
                                        cur_pos[v] = head[v];
                                    }
                                    eid = 0u;
                                    for (uint32_t k = 0u; k < g_cnt; ++k) {
                                        const EqDesc& d = eq_descs[g0 + k];
                                        if (eqs[d.eq_idx].active == 0u) {
                                            continue;
                                        }
                                        const uint32_t u = edge_u[eid];
                                        const uint32_t v = edge_v[eid];
                                        const uint32_t pu = cur_pos[u]++;
                                        adj_to[pu] = v;
                                        adj_eq[pu] = d.eq_idx;
                                        adj_eid[pu] = eid;
                                        const uint32_t pv = cur_pos[v]++;
                                        adj_to[pv] = u;
                                        adj_eq[pv] = d.eq_idx;
                                        adj_eid[pv] = eid;
                                        ++eid;
                                    }
                                    for (uint32_t v = 0u; v < V; ++v) {
                                        comp_id[v] = kInvalidCoord;
                                    }
                                    uint32_t cur_comp = 0u;
                                    for (uint32_t root = 0u; root < V; ++root) {
                                        if (comp_id[root] != kInvalidCoord) {
                                            continue;
                                        }
                                        comp_id[root] = cur_comp;
                                        parent_v[root] = kInvalidCoord;
                                        parent_eq[root] = kInvalidCoord;
                                        depth[root] = 0u;
                                        uint32_t qh = 0u;
                                        uint32_t qt = 0u;
                                        bfs_q[qt++] = root;
                                        while (qh < qt) {
                                            const uint32_t u = bfs_q[qh++];
                                            for (uint32_t ai = head[u]; ai < head[u + 1u]; ++ai) {
                                                const uint32_t v = adj_to[ai];
                                                if (comp_id[v] == kInvalidCoord) {
                                                    comp_id[v] = cur_comp;
                                                    parent_v[v] = u;
                                                    parent_eq[v] = adj_eq[ai];
                                                    depth[v] = depth[u] + 1u;
                                                    is_tree[adj_eid[ai]] = 1u;
                                                    bfs_q[qt++] = v;
                                                }
                                            }
                                        }
                                        ++cur_comp;
                                    }

                                    // Check EVERY fundamental cycle has exact zero residual XOR under strict mode (`3A`)!
                                    // Keep BFS spanning forest + 1-gap tree-path singleton extraction unconditional!
                                    if (cfg.verify_wire_consistency) {
                                        eid = 0u;
                                        for (uint32_t k = 0u; k < g_cnt; ++k) {
                                            const EqDesc& d = eq_descs[g0 + k];
                                            if (eqs[d.eq_idx].active == 0u) {
                                                continue;
                                            }
                                            if (is_tree[eid] == 0u) {
                                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                                    std::memcpy(
                                                        tmp_p[q], eq_plane_row(d.eq_idx, q), l_bytes);
                                                }
                                                xor_tree_path(edge_u[eid], edge_v[eid]);
                                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                                    if (!is_buffer_zero(tmp_p[q], l_bytes)) {
                                                        retire_committed_component_touching(
                                                            U_all[d.col_lo], U_all[d.col_hi - 1u] + 1u);
                                                        return Status::InvalidArgument;
                                                    }
                                                }
                                            }
                                            ++eid;
                                        }
                                    }

                                    // Bonus: extract any 1-gap tree-path singleton `verts[vi+1] == verts[vi]+1`!
                                    if (!cycle_recovered) {
                                        const GF x_e = static_cast<GF>(eq_descs[g0].x_elem);
                                        for (uint32_t vi = 0u; vi + 1u < V; ++vi) {
                                            if (verts[vi + 1u] == verts[vi] + 1u &&
                                                comp_id[vi] == comp_id[vi + 1u]) {
                                                const uint64_t u_seq = U_all[verts[vi]];
                                                const uint32_t dst_slot =
                                                    static_cast<uint32_t>(u_seq & ring_mask);
                                                if (!backup_evicted_slot_if_needed(dst_slot)) {
                                                    return Status::CapacityExceeded;
                                                }
                                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                                    std::memset(tmp_p[q], 0, l_bytes);
                                                }
                                                xor_tree_path(vi, vi + 1u);
                                                const GF scale = FieldOps<GF>::add(
                                                    x_e, FieldOps<GF>::source_elem(u_seq));
                                                uint8_t* dst_p[4]{};
                                                const uint8_t* src_p[4]{};
                                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                                    dst_p[q] = src_planes[q] +
                                                               static_cast<size_t>(dst_slot) * plane_stride;
                                                    src_p[q] = tmp_p[q];
                                                }
                                                FieldOps<GF>::scale_row(kt, dst_p, src_p, scale, l_bytes);
                                                cycle_recovered = true;
                                                cycle_seq = u_seq;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            g0 = g1;
                        }
                    }
                }

                if (cycle_recovered) {
                    const Status vst = verify_candidates_before_commit<GF>(
                        &cycle_seq, 1u, scratch, parallel_for);
                    if (!is_ok(vst)) {
                        if (vst == Status::InvalidArgument) {
                            retire_committed_component_touching(cycle_seq, cycle_seq + 1u);
                        }
                        return vst;
                    }
                    mark_slot_known(cycle_seq);
                    ++stats.stage3_deg1_peels;
                    ++stats.packets_recovered;
                    const uint32_t wave_start = num_newly_recovered;
                    assert(num_newly_recovered < newly_recovered_cap);
                    if (num_newly_recovered < newly_recovered_cap) {
                        newly_recovered[num_newly_recovered++] = cycle_seq;
                    }
                    const uint32_t wave_cnt = num_newly_recovered - wave_start;
                    const Status cst = cancel_wave_known_from_equations<GF>(
                        &cycle_seq, 1u, wave_start, wave_cnt, deg1_q, parallel_for);
                    if (!is_ok(cst)) {
                        return cst;
                    }
                    continue;
                }
                if (out_retire_cert != nullptr) {
                    *out_retire_cert = iter_retire_cert;
                }
                return Status::Ok;
            }
        }
    }

    // Per-Component Reversible Transaction Wrapper for Tentative Repair Admissions (P0 #1):
    //   Partitions active equations into disjoint connected components over unknown columns.
    //   Each component containing tentative equations executes `run_stage3` to full quiescence
    //   under a zero-payload-copy reverse-chronological undo log (`ComponentTx`).
    //   - On `Status::Ok`: commits component retirements (and finalizes `active_ev_tx` when
    //     `atomic_all_comps` succeeds!). Independently validated components emit cleanly on
    //     non-evicting calls even if a later disjoint component fails.
    //   - On error (`InvalidArgument` / `WorkspaceTooSmall` / `CapacityExceeded`): replays all
    //     committed-equation retirements, wave cancellations, and committed XORs in reverse order,
    //     clears tentative tags/equations, and restores Stage 3 `stats` with ZERO publication!
    //   - Rollback contract (`#232` P2 #2): `stats.repairs_received` and Stage 1/2 admission
    //     counters track attempted repair ingestions, while Stage 3 counters (`packets_recovered`,
    //     `stage3_*`, `singular_holds`) roll back cleanly. Active-list order, unreferenced
    //     `slot_seq` entries in `slot_state == 0` slots, and Stage 1/2 chunk-cache invalidation
    //     are permitted rollback effects that preserve 100% live decoding state equivalence.
    template <typename GF>
    Status run_stage3_transactional(Deg1Queue& deg1_q,
                                    uint64_t* newly_recovered,
                                    uint32_t& num_newly_recovered,
                                    uint32_t newly_recovered_cap,
                                    uint32_t* comp_eq_order,
                                    uint32_t* comp_ends,
                                    uint32_t* other_active,
                                    uint8_t* was_committed,
                                    TxOp* tx_log_buf,
                                    uint32_t tx_log_cap,
                                    uint32_t tx_max_xor,
                                    bool& committed_any_recovery,
                                    bool& skipped_committed_comp,
                                    uint64_t retiring_min_seq,
                                    Workspace& scratch,
                                    ParallelForFn parallel_for,
                                    bool* out_retire_cert = nullptr,
                                    bool* out_needs_post_commit_compact = nullptr,
                                    bool allow_final_c2_commit = true,
                                    bool bounded_hot_scratch = false) noexcept {
        skipped_committed_comp = false;
        if (out_retire_cert != nullptr) {
            *out_retire_cert = false;
        }
        if (out_needs_post_commit_compact != nullptr) {
            *out_needs_post_commit_compact = false;
        }
        if (num_active == 0u) {
            if (out_retire_cert != nullptr) {
                *out_retire_cert = true;
            }
            return Status::Ok;
        }
        // [M2-PGO-4B] O(1) single-equation deg > 1 fast return (Safeguard 4.2):
        // avoids `deg1_q.clear`, component partition, and `ComponentTx` setup on tiny
        // 1-repair-in-flight frames while refreshing `max_active_win_end` & `out_retire_cert`.
        if (num_active == 1u && eqs[active_list[0]].deg > 1u) {
            if (out_retire_cert != nullptr) {
                *out_retire_cert = true;
            }
            max_active_win_end = eqs[active_list[0]].win_end;
            max_active_win_end_dirty = false;
            return Status::Ok;
        }
        bool any_tentative = false;
        for (uint32_t i = 0u; i < num_active; ++i) {
            if (eqs[active_list[i]].tentative != 0u) {
                any_tentative = true;
                break;
            }
        }
        if (!any_tentative) {
            const uint32_t before = num_newly_recovered;
            const Status st = run_stage3<GF>(deg1_q,
                                             newly_recovered,
                                             num_newly_recovered,
                                             newly_recovered_cap,
                                             scratch,
                                             parallel_for,
                                             out_retire_cert,
                                             bounded_hot_scratch);
            if (num_newly_recovered > before) {
                committed_any_recovery = true;
            }
            if (!is_ok(st)) {
                invalidate_prref();
            }
            return st;
        }

        deg1_q.clear(eqs);

        // When an eviction transaction (`active_ev_tx->active`) is live, execute ALL active
        // equations inside ONE unified reversible transaction so an unrelated non-evicting
        // component can NEVER commit an eviction if a later future component in the same
        // evicting chunk fails!
        const bool atomic_all_comps = (active_ev_tx != nullptr && active_ev_tx->active);
        uint32_t num_comps = 0u;
        if (atomic_all_comps) {
            for (uint32_t i = 0u; i < num_active; ++i) {
                comp_eq_order[i] = active_list[i];
            }
            comp_ends[0] = num_active;
            num_comps = 1u;
        } else {
            // Partition ALL active equations (including deg == 1!) into connected components,
            // then unwind the partition Scope before invoking `run_stage3` so Stage 3 has 100%
            // of its budgeted scratch!
            uint64_t u_min = std::numeric_limits<uint64_t>::max();
            uint64_t u_max = 0u;
            for (uint32_t i = 0u; i < num_active; ++i) {
                const Equation& e = eqs[active_list[i]];
                if (e.win_start < u_min) {
                    u_min = e.win_start;
                }
                if (e.win_end > u_max) {
                    u_max = e.win_end;
                }
            }
            constexpr uint32_t kHotUnkCap = 128u;
            uint32_t part_u_cap =
                (bounded_hot_scratch && kHotUnkCap < ring_cap) ? kHotUnkCap : ring_cap;
            Workspace::Scope part_scope(scratch);
            const Workspace::Mark u_mark = scratch.mark();
            uint64_t* U_part = scratch.alloc<uint64_t>(part_u_cap);
            if (U_part == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            uint32_t total_unk = collect_unknowns_in_range(u_min, u_max, U_part, part_u_cap);
            if (total_unk == part_u_cap && part_u_cap < ring_cap) {
                scratch.rewind(u_mark);
                part_u_cap = ring_cap;
                U_part = scratch.alloc<uint64_t>(part_u_cap);
                if (U_part == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
                total_unk = collect_unknowns_in_range(u_min, u_max, U_part, part_u_cap);
            }
            EqDesc* descs = scratch.alloc<EqDesc>(num_active);
            if (descs == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            uint32_t d_cnt = 0u;
            uint32_t i = 0u;
            while (i < num_active) {
                const uint32_t eq_idx = active_list[i];
                const Equation& e = eqs[eq_idx];
                const uint32_t clo = static_cast<uint32_t>(
                    std::lower_bound(U_part, U_part + total_unk, e.win_start) - U_part);
                const uint32_t chi = static_cast<uint32_t>(
                    std::lower_bound(U_part + clo, U_part + total_unk, e.win_end) - U_part);
                if (chi <= clo) {
                    if (cfg.verify_wire_consistency && !is_eq_residual_zero(eq_idx)) {
                        return Status::InvalidArgument;
                    }
                    retire_equation(eq_idx);
                    continue;
                }
                descs[d_cnt++] = EqDesc{eq_idx, clo, chi, e.x_elem};
                ++i;
            }
            if (d_cnt == 0u) {
                if (out_retire_cert != nullptr) {
                    *out_retire_cert = true;
                }
                return Status::Ok;
            }
            std::sort(descs, descs + d_cnt, [](const EqDesc& a, const EqDesc& b) noexcept {
                if (a.col_lo != b.col_lo) return a.col_lo < b.col_lo;
                if (a.col_hi != b.col_hi) return a.col_hi < b.col_hi;
                return a.x_elem < b.x_elem;
            });
            uint32_t pos = 0u;
            while (pos < d_cnt) {
                uint32_t hi = descs[pos].col_hi;
                comp_eq_order[pos] = descs[pos].eq_idx;
                ++pos;
                while (pos < d_cnt && descs[pos].col_lo < hi) {
                    if (descs[pos].col_hi > hi) {
                        hi = descs[pos].col_hi;
                    }
                    comp_eq_order[pos] = descs[pos].eq_idx;
                    ++pos;
                }
                comp_ends[num_comps++] = pos;
            }
        }

        const KernelTable& kt = get_kernels();
        bool all_visited_cert = true;
        // Identify the last component in this drain that actually requires Stage 3 work so that
        // when `allow_final_c2_commit` is true (normal chunk/pre-drain/pool-full commits, NOT
        // `flush_prefix_before_error`), the final draining component commits same-coord reductions
        // in-place without triggering a redundant Subcase-C2 rollback + second RREF pass (`#1862 P1-1`).
        uint32_t last_drain_ci = kInvalidCoord;
        {
            uint32_t scan_begin = 0u;
            for (uint32_t ci = 0u; ci < num_comps; ++ci) {
                const uint32_t scan_end = comp_ends[ci];
                for (uint32_t k = scan_begin; k < scan_end; ++k) {
                    const Equation& ce = eqs[comp_eq_order[k]];
                    if (ce.active == 0u) {
                        continue;
                    }
                    if (ce.tentative != 0u) {
                        last_drain_ci = ci;
                        break;
                    }
                    if (retiring_min_seq > 0u && ce.win_start < retiring_min_seq) {
                        const uint64_t clamp_end =
                            (ce.win_end < retiring_min_seq) ? ce.win_end : retiring_min_seq;
                        if (ce.win_end <= retiring_min_seq ||
                            count_unknown_in_range(ce.win_start, clamp_end) > 0u) {
                            last_drain_ci = ci;
                            break;
                        }
                    }
                }
                scan_begin = scan_end;
            }
        }
        uint32_t c_begin = 0u;
        for (uint32_t ci = 0u; ci < num_comps; ++ci) {
            const uint32_t c_end = comp_ends[ci];
            bool comp_needs_drain = false;
            for (uint32_t k = c_begin; k < c_end; ++k) {
                const uint32_t eq_idx = comp_eq_order[k];
                const Equation& ce = eqs[eq_idx];
                if (ce.active == 0u) {
                    continue;
                }
                if (ce.tentative != 0u) {
                    comp_needs_drain = true;
                    break;
                }
                // `#457` P0-1: On pre-eviction drain with dirty committed state, also visit any
                // committed component whose equations are about to retire before advancing horizon!
                if (retiring_min_seq > 0u && ce.win_start < retiring_min_seq) {
                    const uint64_t clamp_end =
                        (ce.win_end < retiring_min_seq) ? ce.win_end : retiring_min_seq;
                    if (ce.win_end <= retiring_min_seq ||
                        count_unknown_in_range(ce.win_start, clamp_end) > 0u) {
                        comp_needs_drain = true;
                        break;
                    }
                }
            }
            if (!comp_needs_drain) {
                skipped_committed_comp = true;
                c_begin = c_end;
                continue;
            }

            // Isolate this connected component onto `active_list`, stashing all disjoint equations.
            const uint32_t comp_n = c_end - c_begin;
            for (uint32_t k = 0u; k < comp_n; ++k) {
                const uint32_t eq_idx = comp_eq_order[c_begin + k];
                const uint8_t is_comm = (eqs[eq_idx].tentative == 0u) ? 1u : 0u;
                eqs[eq_idx].tmp_mark = 1u;
                was_committed[k] = is_comm;
                eqs[eq_idx].tx_locked = is_comm;
            }
            uint32_t other_n = 0u;
            for (uint32_t j = 0u; j < num_active; ++j) {
                const uint32_t eq_idx = active_list[j];
                if (eqs[eq_idx].tmp_mark == 0u) {
                    other_active[other_n++] = eq_idx;
                }
            }
            num_active = 0u;
            for (uint32_t k = 0u; k < comp_n; ++k) {
                const uint32_t eq_idx = comp_eq_order[c_begin + k];
                eqs[eq_idx].tmp_mark = 0u;
                if (eqs[eq_idx].active != 0u) {
                    eqs[eq_idx].active_pos = num_active;
                    active_list[num_active++] = eq_idx;
                }
            }

            const StreamDecoderStats saved_stats = stats;
            const uint32_t tx_rec_start = num_newly_recovered;
            ComponentTx tx{tx_log_buf, 0u, tx_log_cap, 0u, tx_max_xor, false, false};
            active_tx = &tx;
            bool comp_cert = false;
            const Status st = run_stage3<GF>(deg1_q,
                                             newly_recovered,
                                             num_newly_recovered,
                                             newly_recovered_cap,
                                             scratch,
                                             parallel_for,
                                             &comp_cert,
                                             bounded_hot_scratch);
            deg1_q.clear(eqs);
            active_tx = nullptr;

            if (is_ok(st)) {
                const bool recovered_here = (num_newly_recovered > tx_rec_start);
                if (tx.xor_capped && out_needs_post_commit_compact != nullptr) {
                    *out_needs_post_commit_compact = true;
                }
                const bool need_c2_rollback =
                    !recovered_here && tx.mutated_committed_from_tentative &&
                    !(allow_final_c2_commit && ci == last_drain_ci);
                if (need_c2_rollback) {
                    // Component proved consistent with 0 recoveries after XORing a tentative row
                    // into a committed row while a later draining component or prefix-error
                    // rollback can still discard tentative rows. Restore committed & locked rows
                    // plus stats (`#1865 P1-5`) cleanly (`a63-3 P1-1`) and request ONE post-commit
                    // unrestricted compaction drain once the whole chunk commits cleanly (`#1862 P1-1`).
                    if (out_needs_post_commit_compact != nullptr) {
                        *out_needs_post_commit_compact = true;
                    }
                    for (uint32_t op_i = tx.len; op_i-- > 0u;) {
                        const TxOp& op = tx.ops[op_i];
                        assert(op.kind != TxOpKind::CancelWave);
                        if (op.kind == TxOpKind::Retire) {
                            Equation& e = eqs[op.a];
                            e.active = 1u;
                            e.deg = op.old_deg;
                            e.in_deg1 = 0u;
                            e.tmp_mark = 0u;
                        } else if (op.kind == TxOpKind::XorEq) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                kt.xor_buf(eq_plane_row(op.a, q), eq_plane_row(op.b, q), l_bytes);
                            }
                            Equation& e = eqs[op.a];
                            e.win_start = op.old_ws;
                            e.win_end = op.old_we;
                            e.deg = op.old_deg;
                        }
                    }
                    num_active = 0u;
                    for (uint32_t k = 0u; k < comp_n; ++k) {
                        const uint32_t eq_idx = comp_eq_order[c_begin + k];
                        eqs[eq_idx].active = 1u;
                        eqs[eq_idx].in_deg1 = 0u;
                        eqs[eq_idx].tmp_mark = 0u;
                        eqs[eq_idx].tx_locked = 0u;
                        eqs[eq_idx].active_pos = num_active;
                        active_list[num_active++] = eq_idx;
                    }
                    for (uint32_t j = 0u; j < other_n; ++j) {
                        const uint32_t eq_idx = other_active[j];
                        eqs[eq_idx].active_pos = num_active;
                        active_list[num_active++] = eq_idx;
                    }
                    stats = saved_stats;
                    invalidate_prref();
                    all_visited_cert = false;
                    if (atomic_all_comps && active_ev_tx != nullptr && active_ev_tx->active) {
                        commit_ev_tx(*active_ev_tx);
                    }
                } else {
                    if (!comp_cert) {
                        all_visited_cert = false;
                    }
                    // Commit deferred free_stack pushes for equations retired in this component.
                    for (uint32_t op_i = 0u; op_i < tx.len; ++op_i) {
                        if (tx.ops[op_i].kind == TxOpKind::Retire) {
                            const uint32_t r_idx = tx.ops[op_i].a;
                            eqs[r_idx].tentative = 0u;
                            eqs[r_idx].ev_clamped = 0u;
                            eqs[r_idx].tx_locked = 0u;
                            push_free_eq(r_idx);
                        }
                    }
                    for (uint32_t j = 0u; j < num_active; ++j) {
                        eqs[active_list[j]].tx_locked = 0u;
                    }
                    if (recovered_here) {
                        for (uint32_t j = 0u; j < num_active; ++j) {
                            eqs[active_list[j]].tentative = 0u;
                        }
                        committed_any_recovery = true;
                    }
                    if (atomic_all_comps && active_ev_tx != nullptr && active_ev_tx->active) {
                        // Whole atomic evicting chunk validated cleanly: commit & prune expired
                        // FIFO entries BEFORE `flush_newly_recovered` invokes `on_recover`!
                        commit_ev_tx(*active_ev_tx);
                    }
                    // Restore disjoint components back onto `active_list`.
                    for (uint32_t j = 0u; j < other_n; ++j) {
                        const uint32_t eq_idx = other_active[j];
                        eqs[eq_idx].active_pos = num_active;
                        active_list[num_active++] = eq_idx;
                    }
                }
            } else {
                // Exact reverse-chronological rollback of this connected component!
                // Replays Retire, CancelWave, and XorEq uniformly across committed AND locked
                // tentative rows so any earlier committed `XorEq` reading a later-mutated
                // tentative row unwinds bit-exact before tentative rows are freed!
                for (uint32_t op_i = tx.len; op_i-- > 0u;) {
                    const TxOp& op = tx.ops[op_i];
                    if (op.kind == TxOpKind::Retire) {
                        Equation& e = eqs[op.a];
                        e.active = 1u;
                        e.deg = op.old_deg;
                        e.in_deg1 = 0u;
                        e.tmp_mark = 0u;
                    } else if (op.kind == TxOpKind::CancelWave) {
                        for (uint32_t k = 0u; k < comp_n; ++k) {
                            const uint32_t eq_idx = comp_eq_order[c_begin + k];
                            if (eqs[eq_idx].active != 0u && eqs[eq_idx].tx_locked != 0u) {
                                uncancel_wave_from_eq<GF>(
                                    eq_idx, newly_recovered + op.a, op.b, parallel_for);
                            }
                        }
                    } else if (op.kind == TxOpKind::XorEq) {
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            kt.xor_buf(eq_plane_row(op.a, q), eq_plane_row(op.b, q), l_bytes);
                        }
                        Equation& e = eqs[op.a];
                        e.win_start = op.old_ws;
                        e.win_end = op.old_we;
                        e.deg = op.old_deg;
                    }
                }
                // Clear staged known tags for packets recovered inside this failed component.
                for (uint32_t s = tx_rec_start; s < num_newly_recovered; ++s) {
                    const uint32_t slot = static_cast<uint32_t>(newly_recovered[s] & ring_mask);
                    clear_known_bit(slot);
                    slot_state[slot] = 0u;
                }
                num_newly_recovered = tx_rec_start;
                // Retire any remaining active tentative equations in this failed component.
                for (uint32_t k = 0u; k < comp_n; ++k) {
                    if (was_committed[k] != 0u) {
                        continue;
                    }
                    const uint32_t eq_idx = comp_eq_order[c_begin + k];
                    if (eqs[eq_idx].active != 0u) {
                        eqs[eq_idx].active = 0u;
                        eqs[eq_idx].deg = 0u;
                        eqs[eq_idx].tentative = 0u;
                        eqs[eq_idx].ev_clamped = 0u;
                        eqs[eq_idx].tmp_mark = 0u;
                        eqs[eq_idx].tx_locked = 0u;
                        push_free_eq(eq_idx);
                    }
                }
                // Rebuild `active_list` = disjoint components + restored committed equations of C.
                num_active = 0u;
                for (uint32_t j = 0u; j < other_n; ++j) {
                    const uint32_t eq_idx = other_active[j];
                    eqs[eq_idx].active_pos = num_active;
                    active_list[num_active++] = eq_idx;
                }
                for (uint32_t k = 0u; k < comp_n; ++k) {
                    if (was_committed[k] == 0u) {
                        continue;
                    }
                    const uint32_t eq_idx = comp_eq_order[c_begin + k];
                    eqs[eq_idx].active = 1u;
                    eqs[eq_idx].in_deg1 = 0u;
                    eqs[eq_idx].tmp_mark = 0u;
                    eqs[eq_idx].tx_locked = 0u;
                    eqs[eq_idx].active_pos = num_active;
                    active_list[num_active++] = eq_idx;
                }
                stats = saved_stats;
                refresh_max_active_win_end();
                invalidate_stage3_fast_state();
                invalidate_prref();
                invalidate_chunk_caches();
                return st;
            }
            c_begin = c_end;
        }
        refresh_max_active_win_end();
        if (out_retire_cert != nullptr) {
            *out_retire_cert = all_visited_cert;
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Unified Typed Ingestion Pipelines (GF16 / GF32)
    // ------------------------------------------------------------------------

    [[nodiscard]] bool matches_retained_source(uint64_t seq, const uint8_t* data) const noexcept {
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        const uint32_t lf = slot >> kStreamCosetLogSize;
        if (!leaf_is_ifft(lf)) {
            const size_t slot_off = static_cast<size_t>(slot) * plane_stride;
            for (uint32_t q = 0u; q < q_count; ++q) {
                const size_t offset = static_cast<size_t>(q) * l_bytes;
                if (offset >= cfg.packet_bytes) {
                    break;
                }
                const size_t rem = cfg.packet_bytes - offset;
                const size_t cmp_len = (rem < l_bytes) ? rem : l_bytes;
                if (cmp_len > 0u &&
                    std::memcmp(data + offset, src_planes[q] + slot_off, cmp_len) != 0) {
                    return false;
                }
            }
            return true;
        }
        // Const-safe zero-mutation comparison against an in-place IFFT4 leaf (`a63-4 Item 3` & `4B.4`).
        const uint32_t leaf_slot0 = lf << kStreamCosetLogSize;
        const KernelTable& kt = get_kernels();
        if (use_global_q_fold) {
            alignas(64) uint8_t tmp[4][256]{};
            uint8_t* dst_ptrs[4][1]{};
            for (uint32_t q = 0u; q < q_count; ++q) {
                dst_ptrs[q][0] = tmp[q];
            }
            const PlaneRows dst_rows =
                (q_count == 2u)
                    ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                    : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);
            const uint8_t* src_ptrs[4][kStreamCosetSize]{};
            uint16_t xbar16[kStreamCosetSize]{};
            uint32_t xbar32[kStreamCosetSize]{};
            if (cfg.parity_field == StreamParityField::GF16) {
                compute_novel_basis_eval_vec<uint16_t>(FieldOps<uint16_t>::source_elem(seq), xbar16);
            } else {
                compute_novel_basis_eval_vec<uint32_t>(FieldOps<uint32_t>::source_elem(seq), xbar32);
            }
            for (size_t pos = 0u; pos < l_bytes; pos += 256u) {
                const size_t chunk = (l_bytes - pos < 256u) ? (l_bytes - pos) : 256u;
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t roff = static_cast<size_t>(leaf_slot0 + j) * plane_stride + pos;
                    for (uint32_t q = 0u; q < q_count; ++q) {
                        src_ptrs[q][j] = src_planes[q] + roff;
                    }
                }
                const ConstPlaneRows src_rows =
                    (q_count == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(
                              src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                if (cfg.parity_field == StreamParityField::GF16) {
                    FieldOps<uint16_t>::matmul(
                        kt, dst_rows, 1u, src_rows, kStreamCosetSize, xbar16, 0u, chunk, false);
                } else {
                    FieldOps<uint32_t>::matmul(
                        kt, dst_rows, 1u, src_rows, kStreamCosetSize, xbar32, 0u, chunk, false);
                }
                for (uint32_t q = 0u; q < q_count; ++q) {
                    const size_t base_off = static_cast<size_t>(q) * l_bytes + pos;
                    if (base_off >= cfg.packet_bytes) {
                        break;
                    }
                    const size_t rem = cfg.packet_bytes - base_off;
                    const size_t cmp = (rem < chunk) ? rem : chunk;
                    if (cmp > 0u && std::memcmp(data + base_off, tmp[q], cmp) != 0) {
                        return false;
                    }
                }
            }
            return true;
        }
        alignas(64) uint8_t tmp[256];
        const uint32_t u = lf & (kStreamCosetSize - 1u);
        const uint32_t t = slot & (kStreamCosetSize - 1u);
        const uint8_t* w = kLeafFftMat.m[u][t];
        for (uint32_t q = 0u; q < q_count; ++q) {
            const size_t offset = static_cast<size_t>(q) * l_bytes;
            if (offset >= cfg.packet_bytes) {
                break;
            }
            const size_t rem = cfg.packet_bytes - offset;
            const size_t cmp_len = (rem < l_bytes) ? rem : l_bytes;
            const uint8_t* rows16[kStreamCosetSize];
            for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                rows16[j] = src_planes[q] + static_cast<size_t>(leaf_slot0 + j) * plane_stride;
            }
            for (size_t pos = 0u; pos < cmp_len; pos += sizeof(tmp)) {
                const size_t chunk = (cmp_len - pos < sizeof(tmp)) ? (cmp_len - pos) : sizeof(tmp);
                uint8_t* dst_ptr = tmp;
                const uint8_t* sub_rows[kStreamCosetSize];
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    sub_rows[j] = rows16[j] + pos;
                }
                kt.matmul_gf8(&dst_ptr, 1u, sub_rows, kStreamCosetSize, w, 0u, chunk, false);
                if (std::memcmp(data + offset + pos, tmp, chunk) != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    template <typename GF>
    Status ingest_source_typed(uint64_t seq,
                               const uint8_t* data,
                               Workspace& scratch,
                               ParallelForFn parallel_for) noexcept {
        if (seq > kStreamMaxSequence) {
            return Status::InvalidArgument;
        }
        if (has_horizon && seq < min_retained_seq) {
            return Status::Ok;
        }
        if (is_known(seq)) {
            if (!cfg.verify_wire_consistency) {
                return Status::Ok;
            }
            return matches_retained_source(seq, data) ? Status::Ok : Status::InvalidArgument;
        }

        // Fast zero-scratch path when no active unresolved equations exist OR Stage 3 is quiescent
        // and `seq` sits strictly beyond every active equation window (either non-retiring or
        // certified quiescent without a live persistent RREF tableau)!
        if (num_active > 0u && stage3_quiescent && max_active_win_end_dirty) {
            refresh_max_active_win_end();
        }
        const bool retires_on_seq = horizon_advance_would_retire_active(seq);
        const bool certified_retire_skip =
            retires_on_seq && stage3_quiescent && stage3_retire_cert && !prref_valid;
        const bool fast_no_touch =
            (num_active == 0u) ||
            (stage3_quiescent && seq >= max_active_win_end &&
             (!retires_on_seq || certified_retire_skip));
        if (fast_no_touch) {
            if (certified_retire_skip) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagCertifiedRetireSkip);
            }
            advance_horizon(seq);
            if (certified_retire_skip && num_active > 0u) {
                stage3_quiescent = true;
                stage3_retire_cert = true;
            }
            if (is_known(seq)) {
                if (!cfg.verify_wire_consistency) {
                    return Status::Ok;
                }
                return matches_retained_source(seq, data) ? Status::Ok : Status::InvalidArgument;
            }
            const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
            uint8_t* dst_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                dst_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
            }
            stream_pack_source_to_planes(data, cfg.packet_bytes, cfg.parity_field, dst_p, plane_stride);
            mark_slot_known_packed(seq);
            ++stats.source_received;
            return Status::Ok;
        }

        // Preflight FULL aligned Stage 3 scratch BEFORE mutating ANY decoder state so a late
        // WorkspaceTooSmall can never strand an identical retry (P1 #2)!
        const size_t cur_align_pad =
            align_up(scratch.used(), kWorkspaceAlignment) - scratch.used();
        if (scratch.remaining() < add_size(stage3_scratch_bytes, cur_align_pad)) {
            return Status::WorkspaceTooSmall;
        }

        const bool hot_src_outer = (num_active <= hot_eq_cap);
        const uint32_t src_rec_cap =
            hot_src_outer ? ((hot_eq_cap < ring_cap) ? hot_eq_cap : ring_cap) : ring_cap;
        const uint32_t src_deg1_cap = hot_src_outer ? hot_eq_cap : max_eqs;

        Workspace::Scope call_scope(scratch);
        uint64_t* newly_recovered = scratch.alloc<uint64_t>(src_rec_cap);
        uint32_t* deg1_buf = scratch.alloc<uint32_t>(src_deg1_cap);
        if (newly_recovered == nullptr || deg1_buf == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        Deg1Queue deg1_q{deg1_buf, src_deg1_cap, 0u, 0u};
        uint32_t num_newly_recovered = 0u;

        // Pre-eviction Stage 3 drain + flush whenever source-driven horizon advancement would
        // retire any live pending equations (P1 #3), skipping in O(1) when certified quiescent
        // with `!prref_valid` (`[M2-PGO-1B]`, Safeguards 1.2 & 1.3)!
        if (retires_on_seq) {
            if (stage3_quiescent && stage3_retire_cert && !prref_valid) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagCertifiedRetireSkip);
            } else {
                bool pre_cert = false;
                const Status dst = run_stage3<GF>(deg1_q,
                                                  newly_recovered,
                                                  num_newly_recovered,
                                                  src_rec_cap,
                                                  scratch,
                                                  parallel_for,
                                                  &pre_cert,
                                                  hot_src_outer);
                deg1_q.clear(eqs);
                flush_newly_recovered(newly_recovered, num_newly_recovered);
                if (!is_ok(dst)) {
                    invalidate_stage3_fast_state();
                    invalidate_prref();
                    return dst;
                }
                stage3_quiescent = true;
                stage3_retire_cert = (num_active == 0u) || pre_cert;
                try_reestablish_pure_mds_after_full_stage3();
            }
        }

        // Commit source packet atomically with immediate cancellation into active equations.
        const bool pre_evict_cert = stage3_quiescent && stage3_retire_cert;
        advance_horizon(seq);
        if (is_known(seq)) {
            if (!cfg.verify_wire_consistency) {
                return Status::Ok;
            }
            return matches_retained_source(seq, data) ? Status::Ok : Status::InvalidArgument;
        }
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        uint8_t* dst_p[4]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            dst_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
        }
        stream_pack_source_to_planes(data, cfg.packet_bytes, cfg.parity_field, dst_p, plane_stride);
        mark_slot_known_packed(seq);
        ++stats.source_received;

        const bool was_quiescent = stage3_quiescent;
        bool touched_any = false;
        const Status cst = cancel_single_known_from_equations<GF>(seq, deg1_q, &touched_any);
        if (touched_any) {
            invalidate_stage3_fast_state();
        }
        if (!is_ok(cst)) {
            deg1_q.clear(eqs);
            return cst;
        }
        if (!touched_any) {
            if (pre_evict_cert) {
                if (!was_quiescent && num_active > 0u) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagCertifiedRetireSkip);
                }
                stage3_quiescent = true;
                stage3_retire_cert = true;
                return Status::Ok;
            }
            if (was_quiescent) {
                return Status::Ok;
            }
        }

        bool stage3_cert = false;
        const Status st = run_stage3<GF>(deg1_q,
                                         newly_recovered,
                                         num_newly_recovered,
                                         src_rec_cap,
                                         scratch,
                                         parallel_for,
                                         &stage3_cert,
                                         hot_src_outer);
        deg1_q.clear(eqs);
        // Always flush committed recoveries in causal order even if a later stage hit an error!
        flush_newly_recovered(newly_recovered, num_newly_recovered);
        if (is_ok(st)) {
            stage3_quiescent = true;
            stage3_retire_cert = (num_active == 0u) || stage3_cert;
            if (num_active == 0u) {
                max_active_win_end = 0u;
                max_active_win_end_dirty = false;
                pure_mds_valid = false;
            } else {
                try_reestablish_pure_mds_after_full_stage3();
            }
        } else {
            invalidate_stage3_fast_state();
            invalidate_prref();
        }
        return st;
    }

    template <typename GF>
    Status validate_repair_header(const RepairHeader& hdr, size_t repair_bytes) const noexcept {
        if (repair_bytes != repair_wire) {
            return Status::InvalidSize;
        }
        if ((hdr.flags & ~kRepairFlagParityGf32) != 0u || hdr.reserved != 0u) {
            return Status::InvalidArgument;
        }
        if (repair_header_parity_field(hdr) != cfg.parity_field) {
            return Status::InvalidArgument;
        }
        if (hdr.win_end_exclusive < hdr.win_start ||
            hdr.win_end_exclusive > kStreamMaxSequence + 1u) {
            return Status::InvalidArgument;
        }
        const uint64_t win_len = hdr.win_end_exclusive - hdr.win_start;
        if (win_len > cfg.window_size || win_len > ring_cap || win_len >= kStreamSourceDomainSize) {
            return Status::InvalidArgument;
        }
        if constexpr (sizeof(GF) == 2u) {
            if (hdr.repair_coord >= 65536u) {
                return Status::InvalidArgument;
            }
        } else {
            if (hdr.repair_coord >= kMaxDomainSize) {
                return Status::InvalidArgument;
            }
        }
        if (win_len > 0u &&
            coord_collides_with_window(hdr.repair_coord, hdr.win_start, hdr.win_end_exclusive)) {
            return Status::InvalidArgument;
        }
        return Status::Ok;
    }

    template <typename GF>
    Status ingest_repair_batch_typed(const RepairHeader* hdrs,
                                     const uint8_t* const* repair_ptrs,
                                     const size_t* repair_bytes_arr,
                                     uint32_t count,
                                     Workspace& scratch,
                                     ParallelForFn parallel_for) noexcept {
        if (count == 0u) {
            return Status::Ok;
        }

        for (uint32_t i = 0u; i < count; ++i) {
            if (repair_ptrs[i] == nullptr) {
                return Status::InvalidArgument;
            }
            const Status vs = validate_repair_header<GF>(hdrs[i], repair_bytes_arr[i]);
            if (!is_ok(vs)) {
                return vs;
            }
        }

        const uint32_t chk_batch = compute_chk_batch(plane_stride);
        // NW-1 Bounded Hot Transient Scratch:
        // When ingesting 1 repair with `num_active < hot_eq_cap`, total live equations <= hot_eq_cap
        // (<= 64), total recoveries <= hot_eq_cap (rank bound), and `num_free >= 1` (`reused_eqs`
        // never needed!), shrinking outer scratch from ~242 KiB -> ~7.75 KiB and lazy `ev_tx` from
        // ~224 KiB -> ~1.7..22 KiB with 100% identical transactional rollback & worst-case fallback!
        const bool hot_outer = (count == 1u) && (num_active < hot_eq_cap);
        const uint32_t outer_eq_cap = hot_outer ? hot_eq_cap : max_eqs;
        const uint32_t outer_rec_cap =
            hot_outer ? ((hot_eq_cap < ring_cap) ? hot_eq_cap : ring_cap) : ring_cap;
        const uint32_t tx_log_cap = hot_outer ? (hot_eq_cap * 3u) : ((max_eqs * 2u) + ring_cap);
        const uint32_t tx_max_xor = hot_outer ? hot_eq_cap : max_eqs;

        Workspace::Scope call_scope(scratch);
        uint64_t* newly_recovered = scratch.alloc<uint64_t>(outer_rec_cap);
        uint32_t* deg1_buf = scratch.alloc<uint32_t>(outer_eq_cap);
        uint32_t* tx_comp_order = scratch.alloc<uint32_t>(outer_eq_cap);
        uint32_t* tx_comp_ends = scratch.alloc<uint32_t>(outer_eq_cap);
        uint32_t* tx_other_active = scratch.alloc<uint32_t>(outer_eq_cap);
        uint8_t* tx_was_committed = scratch.alloc<uint8_t>(outer_eq_cap);
        TxOp* tx_log_buf = scratch.alloc<TxOp>(tx_log_cap);

        EvictionTx ev_tx{};

        if (newly_recovered == nullptr || deg1_buf == nullptr || tx_comp_order == nullptr ||
            tx_comp_ends == nullptr || tx_other_active == nullptr ||
            tx_was_committed == nullptr || tx_log_buf == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        // D3c + NW-1: Allocate EvictionTx backup planes LAZILY only when an evicting horizon jump
        // actually occurs, sized tightly for bounded hot single-repair calls (`hot_outer`) and full
        // worst-case for batch / cold overflow calls!
        auto ensure_ev_tx_buffers = [&]() noexcept -> bool {
            if (ev_tx.saved_known_bits != nullptr) {
                return true;
            }
            const uint32_t ev_eq_cap =
                hot_outer ? ((num_active > 0u) ? num_active : 1u) : max_eqs;
            const uint32_t ev_slot_cap =
                hot_outer ? (((num_active + 1u) < chk_batch) ? (num_active + 1u) : chk_batch)
                          : chk_batch;
            const uint32_t ev_reuse_cap = hot_outer ? 0u : chk_batch;
            ev_tx.max_backups = ev_slot_cap;
            ev_tx.max_reused_eqs = ev_reuse_cap;

            ev_tx.saved_known_bits = scratch.alloc<uint64_t>(known_words);
            ev_tx.evicted_eqs = scratch.alloc<uint32_t>(ev_eq_cap);
            ev_tx.clamped_eqs = scratch.alloc<ClampedEq>(ev_eq_cap);
            ev_tx.slot_backup_idx = scratch.alloc<uint32_t>(ev_slot_cap);
            const size_t slot_plane_bytes = static_cast<size_t>(ev_slot_cap) * plane_stride;
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                ev_tx.slot_backup_planes[q] =
                    scratch.alloc<uint8_t>(slot_plane_bytes, kWorkspaceAlignment);
            }
            if (ev_reuse_cap > 0u) {
                ev_tx.reused_eqs = scratch.alloc<ReusedEqBackup>(ev_reuse_cap);
                const size_t reuse_plane_bytes = static_cast<size_t>(ev_reuse_cap) * plane_stride;
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    ev_tx.reused_eq_planes[q] =
                        scratch.alloc<uint8_t>(reuse_plane_bytes, kWorkspaceAlignment);
                }
            }
            bool ok = (ev_tx.saved_known_bits != nullptr && ev_tx.evicted_eqs != nullptr &&
                       ev_tx.clamped_eqs != nullptr && ev_tx.slot_backup_idx != nullptr);
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes && ok; ++q) {
                if (ev_tx.slot_backup_planes[q] == nullptr) {
                    ok = false;
                }
            }
            if (ok && ev_reuse_cap > 0u) {
                if (ev_tx.reused_eqs == nullptr) {
                    ok = false;
                }
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes && ok; ++q) {
                    if (ev_tx.reused_eq_planes[q] == nullptr) {
                        ok = false;
                    }
                }
            }
            if (!ok) {
                ev_tx.saved_known_bits = nullptr;
                ev_tx.max_backups = 0u;
                ev_tx.max_reused_eqs = 0u;
                return false;
            }
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagLazyEvTxAlloc);
            return true;
        };

        struct TxPointerGuard {
            Impl* self;
            ~TxPointerGuard() noexcept {
                self->active_tx = nullptr;
                self->active_ev_tx = nullptr;
            }
        } tx_guard{this};
        active_ev_tx = &ev_tx;

        Deg1Queue deg1_q{deg1_buf, outer_eq_cap, 0u, 0u};
        uint32_t num_newly_recovered = 0u;
        bool chunk_had_committed_recovery = false;

        auto drain_stage3_and_emit = [&](bool& out_skipped_committed,
                                         uint64_t retiring_min_seq = 0u,
                                         bool* out_retire_cert = nullptr,
                                         bool* out_needs_compact = nullptr,
                                         bool allow_final_c2_commit = true) noexcept -> Status {
            const Status st = run_stage3_transactional<GF>(deg1_q,
                                                           newly_recovered,
                                                           num_newly_recovered,
                                                           outer_rec_cap,
                                                           tx_comp_order,
                                                           tx_comp_ends,
                                                           tx_other_active,
                                                           tx_was_committed,
                                                           tx_log_buf,
                                                           tx_log_cap,
                                                           tx_max_xor,
                                                           chunk_had_committed_recovery,
                                                           out_skipped_committed,
                                                           retiring_min_seq,
                                                           scratch,
                                                           parallel_for,
                                                           out_retire_cert,
                                                           out_needs_compact,
                                                           allow_final_c2_commit,
                                                           hot_outer);
            deg1_q.clear(eqs);
            // Only previously validated independent components remain in newly_recovered!
            flush_newly_recovered(newly_recovered, num_newly_recovered);
            return st;
        };

        auto verify_known_window_repair = [&](const RepairHeader& hdr,
                                              const uint8_t* wire_ptr,
                                              uint32_t coset_hint) noexcept -> Status {
            Workspace::Scope z_scope(scratch);
            uint8_t* tmp_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                tmp_p[q] = scratch.alloc<uint8_t>(plane_stride, kWorkspaceAlignment);
                if (tmp_p[q] == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
            }
            stream_unpack_repair_wire_to_planes(
                wire_ptr, cfg.packet_bytes, cfg.parity_field, tmp_p, plane_stride);
            const GF x_elem = FieldOps<GF>::coord_elem(hdr.repair_coord);
            const Status cst = cancel_known_into_planes<GF>(tmp_p,
                                                            hdr.win_start,
                                                            hdr.win_end_exclusive,
                                                            hdr.repair_coord,
                                                            x_elem,
                                                            0u,
                                                            coset_hint,
                                                            scratch,
                                                            parallel_for);
            if (!is_ok(cst)) {
                return cst;
            }
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                if (!is_buffer_zero(tmp_p[q], l_bytes)) {
                    return Status::InvalidArgument;
                }
            }
            return Status::Ok;
        };

        auto verify_duplicate_repair = [&](const RepairHeader& hdr,
                                           const uint8_t* wire_ptr,
                                           GF x_elem,
                                           uint32_t unk_count,
                                           uint32_t coset_hint,
                                           uint32_t dup_idx) noexcept -> Status {
            Workspace::Scope dup_scope(scratch);
            uint8_t* tmp_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                tmp_p[q] = scratch.alloc<uint8_t>(plane_stride, kWorkspaceAlignment);
                if (tmp_p[q] == nullptr) {
                    return Status::WorkspaceTooSmall;
                }
            }
            stream_unpack_repair_wire_to_planes(
                wire_ptr, cfg.packet_bytes, cfg.parity_field, tmp_p, plane_stride);
            const Status cst = cancel_known_into_planes<GF>(tmp_p,
                                                            hdr.win_start,
                                                            hdr.win_end_exclusive,
                                                            hdr.repair_coord,
                                                            x_elem,
                                                            unk_count,
                                                            coset_hint,
                                                            scratch,
                                                            parallel_for);
            if (!is_ok(cst)) {
                return cst;
            }
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                if (std::memcmp(tmp_p[q], eq_plane_row(dup_idx, q), l_bytes) != 0) {
                    return Status::InvalidArgument;
                }
            }
            return Status::Ok;
        };

        uint32_t i = 0u;
        while (i < count) {
            uint32_t chunk_end =
                (count - i < kBatchChunkSize) ? count : (i + kBatchChunkSize);

            uint32_t coset_counts[kBatchChunkSize]{};
            for (uint32_t a = i; a < chunk_end; ++a) {
                const uint32_t ga = hdrs[a].repair_coord & ~(kStreamCosetSize - 1u);
                uint32_t mult = 0u;
                for (uint32_t b = i; b < chunk_end; ++b) {
                    if ((hdrs[b].repair_coord & ~(kStreamCosetSize - 1u)) == ga) {
                        ++mult;
                    }
                }
                coset_counts[a - i] = mult;
            }

            uint32_t chunk_admitted[kBatchChunkSize]{};
            uint32_t num_chunk_admitted = 0u;
            bool chunk_pure_mds = true;
            bool chunk_pre_retire_cert = stage3_quiescent && stage3_retire_cert;
            chunk_had_committed_recovery = false;

            bool saved_has_horizon = has_horizon;
            uint64_t saved_highest_seq = highest_seq;
            uint64_t saved_min_retained = min_retained_seq;

            auto snapshot_chunk_horizon = [&]() noexcept {
                saved_has_horizon = has_horizon;
                saved_highest_seq = highest_seq;
                saved_min_retained = min_retained_seq;
                chunk_had_committed_recovery = false;
            };

            auto commit_chunk_admitted = [&]() noexcept {
                for (uint32_t k = 0u; k < num_chunk_admitted; ++k) {
                    const uint32_t eq_idx = chunk_admitted[k];
                    if (eqs[eq_idx].active != 0u) {
                        eqs[eq_idx].tentative = 0u;
                    }
                }
                num_chunk_admitted = 0u;
                if (ev_tx.active) {
                    commit_ev_tx(ev_tx);
                }
                snapshot_chunk_horizon();
            };

            auto rollback_chunk_admitted = [&]() noexcept {
                for (uint32_t k = 0u; k < num_chunk_admitted; ++k) {
                    const uint32_t eq_idx = chunk_admitted[k];
                    if (eqs[eq_idx].active != 0u && eqs[eq_idx].tentative != 0u) {
                        retire_equation(eq_idx);
                    }
                }
                num_chunk_admitted = 0u;
                chunk_pure_mds = false;
                chunk_pre_retire_cert = false;
                invalidate_stage3_fast_state();
                invalidate_prref();
                if (!chunk_had_committed_recovery) {
                    if (ev_tx.active) {
                        rollback_ev_tx(ev_tx);
                    } else {
                        has_horizon = saved_has_horizon;
                        highest_seq = saved_highest_seq;
                        min_retained_seq = saved_min_retained;
                    }
                } else if (ev_tx.active) {
                    commit_ev_tx(ev_tx);
                }
            };

            auto flush_prefix_before_error = [&](Status err) noexcept -> Status {
                if (ev_tx.active) {
                    // Never partially commit an evicting chunk on error: all pre-eviction repairs
                    // were already drained & committed before `begin_ev_tx`, so rolling back here
                    // preserves 100% of retained history and pre-eviction state!
                    rollback_chunk_admitted();
                    return err;
                }
                if (num_chunk_admitted > 0u) {
                    const bool pre_quiescent = stage3_quiescent;
                    const bool pre_chunk_cert = chunk_pre_retire_cert;
                    const StreamDecoderStats prefix_saved_stats = stats;
                    bool skipped_committed = false;
                    bool drain_cert = false;
                    bool needs_compact = false;
                    const Status dst = drain_stage3_and_emit(
                        skipped_committed, 0u, &drain_cert, &needs_compact, false);
                    if (is_ok(dst) && chunk_had_committed_recovery) {
                        commit_chunk_admitted();
                        stage3_quiescent =
                            (num_active == 0u) || pre_quiescent || !skipped_committed;
                        stage3_retire_cert =
                            (num_active == 0u) ||
                            (drain_cert && (!skipped_committed || pre_chunk_cert));
                        if (needs_compact && !ev_tx.active) {
                            bool recheck_skipped = false;
                            bool recheck_cert = false;
                            const Status rst =
                                drain_stage3_and_emit(recheck_skipped, 0u, &recheck_cert);
                            if (is_ok(rst)) {
                                snapshot_chunk_horizon();
                                stage3_quiescent = true;
                                stage3_retire_cert = (num_active == 0u) || recheck_cert;
                            } else {
                                invalidate_stage3_fast_state();
                                invalidate_prref();
                            }
                        }
                        chunk_pre_retire_cert = stage3_quiescent && stage3_retire_cert;
                        if (stage3_quiescent) {
                            try_reestablish_pure_mds_after_full_stage3();
                        } else {
                            pure_mds_valid = false;
                        }
                    } else {
                        if (!chunk_had_committed_recovery) {
                            stats = prefix_saved_stats;
                        }
                        rollback_chunk_admitted();
                        if (dst == Status::WorkspaceTooSmall) {
                            return dst;
                        }
                    }
                } else if (!chunk_had_committed_recovery) {
                    // Empty-prefix error with no admission, eviction, recovery, or support change:
                    // restore tentative non-evicting horizon only, preserving `stage3_quiescent`
                    // and `pure_mds_valid`!
                    has_horizon = saved_has_horizon;
                    highest_seq = saved_highest_seq;
                    min_retained_seq = saved_min_retained;
                }
                return err;
            };

            for (uint32_t a = i; a < chunk_end; ++a) {
                const RepairHeader& hdr = hdrs[a];
                ++stats.repairs_received;
                if (hdr.win_end_exclusive == hdr.win_start) {
                    if (!is_buffer_zero(repair_ptrs[a], repair_wire)) {
                        return flush_prefix_before_error(Status::InvalidArgument);
                    }
                    continue;
                }

                if (has_horizon && hdr.win_start < min_retained_seq) {
                    continue;
                }
                const uint64_t max_seq = hdr.win_end_exclusive - 1u;

                const uint64_t cand_new_min =
                    (max_seq >= ring_cap) ? (max_seq - (ring_cap - 1u)) : 0u;
                const bool would_evict =
                    has_horizon && (max_seq > highest_seq) && (cand_new_min > min_retained_seq);
                // `#232` P1 #2: Also guard fresh decoders establishing a positive retention minimum!
                const bool sets_positive_fresh_min = (!has_horizon) && (cand_new_min > 0u);
                const bool needs_ev_tx = would_evict || sets_positive_fresh_min;

                // Drain pending Stage 3 BEFORE applying the current header's horizon movement when:
                //   - advancing would retire any live equation, OR
                //   - uncommitted non-evicting rows exist before starting an eviction tx, OR
                //   - the equation pool is full AND this header advances the horizon (`#232` P1 #1)!
                // Headers within the current horizon check known-window / active-duplicate FIRST
                // under the live `ev_tx` before draining on pool pressure (`#236` P1)!
                const bool advances_horizon = (!has_horizon) || (max_seq > highest_seq);
                const bool retires_active = horizon_advance_would_retire_active(max_seq);
                const bool pool_full_now = (num_free == 0u && ev_tx.avail_reusable_slots() == 0u);
                const bool skip_certified_retire =
                    retires_active && !ev_tx.active && num_chunk_admitted == 0u && !pool_full_now &&
                    stage3_quiescent && stage3_retire_cert && !prref_valid;
                if (skip_certified_retire) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagCertifiedRetireSkip);
                }
                const bool need_pre_drain =
                    (!ev_tx.active && ((retires_active && !skip_certified_retire) ||
                                       (needs_ev_tx && num_chunk_admitted > 0u) ||
                                       (pool_full_now && !stage3_retire_cert &&
                                        (advances_horizon || needs_ev_tx)))) ||
                    (ev_tx.active && retires_active) ||
                    (pool_full_now && num_chunk_admitted > 0u && advances_horizon);
                if (need_pre_drain) {
                    const bool pre_quiescent = stage3_quiescent;
                    const bool pre_chunk_cert =
                        chunk_pre_retire_cert && !(ev_tx.active && ev_tx.mutated_committed_eq);
                    const bool had_tentative_before_commit = (num_chunk_admitted > 0u);
                    const uint64_t retiring_min =
                        (retires_active && (!pre_quiescent || !pre_chunk_cert || prref_valid))
                            ? cand_new_min
                            : 0u;
                    bool skipped_committed = false;
                    bool drain_cert = false;
                    bool needs_compact = false;
                    const Status dst = drain_stage3_and_emit(
                        skipped_committed, retiring_min, &drain_cert, &needs_compact);
                    if (!is_ok(dst)) {
                        rollback_chunk_admitted();
                        return dst;
                    }
                    commit_chunk_admitted();
                    stage3_quiescent = (num_active == 0u) || pre_quiescent || !skipped_committed;
                    stage3_retire_cert =
                        (num_active == 0u) ||
                        (drain_cert && (!skipped_committed || pre_chunk_cert));
                    // Safeguard 1.1 (`#1315`) + `#1862 P1-1/P1-2`: After committing tentative rows
                    // in this batch, run ONE unrestricted committed drain (`active_tx == nullptr`)
                    // whenever Subcase C2 / `xor_capped` deferred compaction OR advancing to
                    // `max_seq` still retires active equations while `!stage3_retire_cert`!
                    if (had_tentative_before_commit &&
                        (needs_compact ||
                         (horizon_advance_would_retire_active(max_seq) && !stage3_retire_cert))) {
                        bool recheck_skipped = false;
                        bool recheck_cert = false;
                        const Status rst =
                            drain_stage3_and_emit(recheck_skipped, 0u, &recheck_cert);
                        if (!is_ok(rst)) {
                            invalidate_stage3_fast_state();
                            invalidate_prref();
                            return rst;
                        }
                        snapshot_chunk_horizon();
                        stage3_quiescent = true;
                        stage3_retire_cert = (num_active == 0u) || recheck_cert;
                    }
                    chunk_pre_retire_cert = stage3_quiescent && stage3_retire_cert;
                    if (stage3_quiescent) {
                        try_reestablish_pure_mds_after_full_stage3();
                    } else {
                        pure_mds_valid = false;
                    }
                    chunk_pure_mds = true;
                }

                // Re-evaluate post-drain eviction predicate before opening `ev_tx`.
                const bool post_would_evict =
                    has_horizon && (max_seq > highest_seq) && (cand_new_min > min_retained_seq);
                const bool post_needs_ev_tx = post_would_evict || ((!has_horizon) && (cand_new_min > 0u));
                if (post_needs_ev_tx) {
                    if (!ensure_ev_tx_buffers() ||
                        scratch.remaining() < min_evict_inner_scratch_bytes) {
                        return flush_prefix_before_error(Status::WorkspaceTooSmall);
                    }
                    if (!ev_tx.active) {
                        chunk_had_committed_recovery = false;
                        begin_ev_tx(ev_tx);
                        // Cap this evicting chunk to `chk_batch` repairs (overflow-safe `#232` P2 #1)
                        // so at most `chk_batch` future slots/evicted eqs can be overwritten!
                        const uint32_t ev_take =
                            (chk_batch < (chunk_end - a)) ? chk_batch : (chunk_end - a);
                        chunk_end = a + ev_take;
                    }
                }

                advance_horizon_tx(max_seq, ev_tx);
                if (hdr.win_start < min_retained_seq) {
                    continue;
                }

                uint32_t unk_count =
                    count_unknown_in_range(hdr.win_start, hdr.win_end_exclusive);
                if (unk_count == 0u) {
                    if (!cfg.verify_wire_consistency) {
                        continue;
                    }
                    // verify_known_window_repair unwinds its Scope BEFORE flush_prefix_before_error!
                    const Status vst =
                        verify_known_window_repair(hdr, repair_ptrs[a], coset_counts[a - i]);
                    if (!is_ok(vst)) {
                        return flush_prefix_before_error(vst);
                    }
                    continue;
                }

                const GF x_elem = FieldOps<GF>::coord_elem(hdr.repair_coord);
                uint64_t first_unk = find_first_unknown(hdr.win_start, hdr.win_end_exclusive);
                uint64_t last_unk = find_last_unknown(hdr.win_start, hdr.win_end_exclusive);

                // Pre-allocation duplicate check (`3A`): in trust mode drops in O(1); in strict
                // mode verify_duplicate_repair unwinds dup_scope BEFORE any Stage 3 cleanup drain
                // so required_scratch_bytes is never exceeded (P1 #1)!
                uint32_t dup_idx = find_duplicate_active_eq(
                    static_cast<uint32_t>(x_elem), first_unk, last_unk, unk_count);
                if (dup_idx != kInvalidCoord) {
                    if (cfg.verify_wire_consistency) {
                        const Status dst = verify_duplicate_repair(
                            hdr, repair_ptrs[a], x_elem, unk_count, coset_counts[a - i], dup_idx);
                        if (!is_ok(dst)) {
                            return flush_prefix_before_error(dst);
                        }
                    }
                    continue;
                }

                // Ensure equation pool capacity only once we know this header genuinely needs a
                // new slot (headers advancing horizon already pre-drained above; same-horizon
                // headers with admitted prefix OR uncertified committed pool drain here and
                // re-verify known/duplicate state before returning CapacityExceeded, `#1862 P1-1`).
                if (num_free == 0u && ev_tx.avail_reusable_slots() == 0u) {
                    if (num_chunk_admitted == 0u && (ev_tx.active || stage3_retire_cert)) {
                        return flush_prefix_before_error(Status::CapacityExceeded);
                    }
                    const bool had_admitted = (num_chunk_admitted > 0u);
                    const bool saved_chunk_rec = chunk_had_committed_recovery;
                    const bool pre_quiescent = stage3_quiescent;
                    const bool pre_chunk_cert =
                        chunk_pre_retire_cert && !(ev_tx.active && ev_tx.mutated_committed_eq);
                    bool skipped_committed = false;
                    bool drain_cert = false;
                    bool needs_compact = false;
                    const Status flush_st = drain_stage3_and_emit(
                        skipped_committed, 0u, &drain_cert, &needs_compact);
                    if (!is_ok(flush_st)) {
                        if (had_admitted) {
                            rollback_chunk_admitted();
                        } else {
                            chunk_had_committed_recovery = saved_chunk_rec;
                            if (!chunk_had_committed_recovery) {
                                has_horizon = saved_has_horizon;
                                highest_seq = saved_highest_seq;
                                min_retained_seq = saved_min_retained;
                            }
                            invalidate_stage3_fast_state();
                            invalidate_prref();
                        }
                        return flush_st;
                    }
                    if (had_admitted) {
                        commit_chunk_admitted();
                    } else {
                        chunk_had_committed_recovery = saved_chunk_rec;
                    }
                    stage3_quiescent = (num_active == 0u) || pre_quiescent || !skipped_committed;
                    stage3_retire_cert =
                        (num_active == 0u) ||
                        (drain_cert && (!skipped_committed || pre_chunk_cert));
                    if (had_admitted && !ev_tx.active &&
                        (needs_compact ||
                         (num_free == 0u && ev_tx.avail_reusable_slots() == 0u &&
                          !stage3_retire_cert))) {
                        bool recheck_skipped = false;
                        bool recheck_cert = false;
                        const Status rst =
                            drain_stage3_and_emit(recheck_skipped, 0u, &recheck_cert);
                        if (!is_ok(rst)) {
                            invalidate_stage3_fast_state();
                            invalidate_prref();
                            return rst;
                        }
                        snapshot_chunk_horizon();
                        stage3_quiescent = true;
                        stage3_retire_cert = (num_active == 0u) || recheck_cert;
                    }
                    chunk_pre_retire_cert = stage3_quiescent && stage3_retire_cert;
                    if (stage3_quiescent) {
                        try_reestablish_pure_mds_after_full_stage3();
                    } else {
                        pure_mds_valid = false;
                    }
                    chunk_pure_mds = true;
                    unk_count = count_unknown_in_range(hdr.win_start, hdr.win_end_exclusive);
                    if (unk_count == 0u) {
                        if (!cfg.verify_wire_consistency) {
                            continue;
                        }
                        const Status vst =
                            verify_known_window_repair(hdr, repair_ptrs[a], coset_counts[a - i]);
                        if (!is_ok(vst)) {
                            return flush_prefix_before_error(vst);
                        }
                        continue;
                    }
                    first_unk = find_first_unknown(hdr.win_start, hdr.win_end_exclusive);
                    last_unk = find_last_unknown(hdr.win_start, hdr.win_end_exclusive);
                    dup_idx = find_duplicate_active_eq(
                        static_cast<uint32_t>(x_elem), first_unk, last_unk, unk_count);
                    if (dup_idx != kInvalidCoord) {
                        if (cfg.verify_wire_consistency) {
                            const Status dst = verify_duplicate_repair(
                                hdr, repair_ptrs[a], x_elem, unk_count, coset_counts[a - i], dup_idx);
                            if (!is_ok(dst)) {
                                return flush_prefix_before_error(dst);
                            }
                        }
                        continue;
                    }
                    if (num_free == 0u && ev_tx.avail_reusable_slots() == 0u) {
                        return flush_prefix_before_error(Status::CapacityExceeded);
                    }
                }

                const uint32_t eq_idx = alloc_equation_tx(ev_tx);
                Equation& e = eqs[eq_idx];
                e.win_start = hdr.win_start;
                e.win_end = hdr.win_end_exclusive;
                e.repair_coord = hdr.repair_coord;
                e.x_elem = static_cast<uint32_t>(x_elem);
                e.deg = unk_count;
                e.tentative = 1u;
                if (e.win_end > max_active_win_end) {
                    max_active_win_end = e.win_end;
                    max_active_win_end_dirty = false;
                }

                uint8_t* eq_p[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    eq_p[q] = eq_plane_row(eq_idx, q);
                }
                stream_unpack_repair_wire_to_planes(
                    repair_ptrs[a], cfg.packet_bytes, cfg.parity_field, eq_p, plane_stride);

                const Status cst = cancel_known_into_planes<GF>(eq_p,
                                                                e.win_start,
                                                                e.win_end,
                                                                e.repair_coord,
                                                                x_elem,
                                                                e.deg,
                                                                coset_counts[a - i],
                                                                scratch,
                                                                parallel_for);
                if (!is_ok(cst)) {
                    const bool had_pure_mds = pure_mds_valid;
                    retire_equation(eq_idx);
                    if (!ev_tx.active && num_chunk_admitted == 0u) {
                        pure_mds_valid = had_pure_mds;
                    }
                    return flush_prefix_before_error(cst);
                }

                chunk_admitted[num_chunk_admitted++] = eq_idx;
                stage3_retire_cert = false;  // Safeguard 1.2: live admission clears retire cert!
                if (e.deg == 1u) {
                    deg1_q.push(eq_idx, eqs);
                }
                // D3b + [M2-PGO-4B] (Safeguard 4.3): Maintain exact pure-Cauchy homogeneous MDS
                // invariant (num_active < deg, identical contiguous unknown interval
                // [first_unk, last_unk], distinct x_elem), even across evicting ring advances
                // that did NOT evict/clamp/reuse any committed equation!
                const bool ev_blocks_mds =
                    ev_tx.active &&
                    (ev_tx.mutated_committed_eq || ev_tx.num_evicted_eqs != 0u ||
                     ev_tx.num_reused_eqs != 0u || ev_tx.num_clamped_eqs != 0u);
                if (ev_blocks_mds) {
                    chunk_pure_mds = false;
                    pure_mds_valid = false;
                } else if (num_active == 1u && unk_count >= 2u) {
                    pure_mds_valid = true;
                    pure_mds_first_unk = first_unk;
                    pure_mds_last_unk = last_unk;
                    pure_mds_deg = unk_count;
                } else if (!(pure_mds_valid && first_unk == pure_mds_first_unk &&
                             last_unk == pure_mds_last_unk && unk_count == pure_mds_deg &&
                             num_active < pure_mds_deg)) {
                    chunk_pure_mds = false;
                    pure_mds_valid = false;
                }
            }

            if (num_chunk_admitted > 0u) {
                const bool ev_blocks_mds_commit =
                    ev_tx.active &&
                    (ev_tx.mutated_committed_eq || ev_tx.num_evicted_eqs != 0u ||
                     ev_tx.num_reused_eqs != 0u || ev_tx.num_clamped_eqs != 0u);
                if (pure_mds_valid && chunk_pure_mds && !ev_blocks_mds_commit) {
                    // O(1) MDS Wait Bypass: pure underdetermined Cauchy block (m < E) has 0
                    // dependent rows, 0 singletons, and 0 duplicates — commit directly!
                    // `commit_chunk_admitted()` commits `ev_tx` strictly AFTER the full chunk
                    // validated cleanly. Leave `stage3_retire_cert = false` (Safeguard 1.2).
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPureMdsBypasses);
                    commit_chunk_admitted();
                    stage3_quiescent = true;
                    chunk_pre_retire_cert = false;
                } else {
                    const bool pre_quiescent = stage3_quiescent;
                    const bool pre_chunk_cert =
                        chunk_pre_retire_cert && !(ev_tx.active && ev_tx.mutated_committed_eq);
                    bool skipped_committed = false;
                    bool drain_cert = false;
                    bool needs_compact = false;
                    pure_mds_valid = false;
                    const Status st =
                        drain_stage3_and_emit(skipped_committed, 0u, &drain_cert, &needs_compact);
                    if (!is_ok(st)) {
                        rollback_chunk_admitted();
                        return st;
                    }
                    commit_chunk_admitted();
                    stage3_quiescent = (num_active == 0u) || pre_quiescent || !skipped_committed;
                    stage3_retire_cert =
                        (num_active == 0u) ||
                        (drain_cert && (!skipped_committed || pre_chunk_cert));
                    // `#1862 P1-1/P1-2`: Now that the entire chunk has committed cleanly
                    // (`!ev_tx.active`, `any_tentative == false`), run ONE unrestricted committed
                    // compaction drain whenever Subcase C2 or `max_xor_ops` deferred same-coord
                    // reductions so redundant rows are retired immediately and never strand pool slots!
                    if (needs_compact && !ev_tx.active) {
                        bool recheck_skipped = false;
                        bool recheck_cert = false;
                        const Status rst =
                            drain_stage3_and_emit(recheck_skipped, 0u, &recheck_cert);
                        if (!is_ok(rst)) {
                            invalidate_stage3_fast_state();
                            invalidate_prref();
                            return rst;
                        }
                        snapshot_chunk_horizon();
                        stage3_quiescent = true;
                        stage3_retire_cert = (num_active == 0u) || recheck_cert;
                    }
                    chunk_pre_retire_cert = stage3_quiescent && stage3_retire_cert;
                    if (stage3_quiescent) {
                        try_reestablish_pure_mds_after_full_stage3();
                    } else {
                        pure_mds_valid = false;
                    }
                }
            } else if (ev_tx.active) {
                commit_ev_tx(ev_tx);
                if (chunk_pre_retire_cert && !chunk_had_committed_recovery && num_active > 0u) {
                    stage3_quiescent = true;
                    stage3_retire_cert = true;
                }
            }

            i = chunk_end;
        }

        return Status::Ok;
    }
};

namespace {

// Single source of truth for Stage 3 preflight scratch (`out_stage3_total`) and full
// `StreamDecoder::required_scratch_bytes` (`out_full_total`), guaranteeing zero drift and
// exact coverage at every `Workspace::used() % 64` alignment offset [0..63].
[[nodiscard]] bool compute_scratch_breakdown(const StreamConfig& cfg,
                                             size_t& out_stage3_total,
                                             size_t& out_inner_max,
                                             size_t& out_full_total,
                                             size_t& out_hankel_budget) noexcept {
    out_stage3_total = 0u;
    out_inner_max = 0u;
    out_full_total = 0u;
    out_hankel_budget = 0u;
    if (!validate_stream_config(cfg)) {
        return false;
    }

    const uint32_t q_count = stream_plane_count(cfg.parity_field);
    const size_t elem_size =
        (cfg.parity_field == StreamParityField::GF32) ? sizeof(uint32_t) : sizeof(uint16_t);
    const Tier tier = (cfg.parity_field == StreamParityField::GF32) ? Tier::Tier32 : Tier::Tier16;
    const size_t l_bytes = stream_plane_bytes(cfg.packet_bytes, cfg.parity_field);
    const size_t plane_stride = stream_plane_stride(cfg.packet_bytes, cfg.parity_field);
    if (l_bytes == 0u || plane_stride == 0u || plane_stride < l_bytes) {
        return false;
    }
    const uint32_t g_max = compute_decoder_max_chunk_size(cfg);
    const uint32_t ring_cap = compute_ring_capacity(cfg);
    const uint32_t known_words = ring_cap / 64u;
    const uint32_t max_eqs = compute_max_active_eqs(cfg);
    const uint32_t max_s1_chunks = (cfg.window_size / g_max) + 2u;
    const uint32_t s1_bank_count = compute_s1_bank_count(cfg, g_max, plane_stride);
    const uint32_t rref_lim = compute_rref_limit(cfg);
    const uint32_t max_m_rref = compute_max_m_rref(cfg);
    const uint32_t prref_col_cap = compute_prref_col_cap(cfg);
    const uint32_t prref_row_cap = compute_prref_row_cap(cfg);
    const size_t prref_a_stride = align_up(static_cast<size_t>(prref_col_cap), kWorkspaceAlignment);
    const size_t prref_t_stride = align_up(static_cast<size_t>(prref_row_cap), kWorkspaceAlignment);
    const uint32_t chk_batch = compute_chk_batch(plane_stride);
    const size_t chk_row_bytes =
        mul_size(q_count, add_size(mul_size(chk_batch, plane_stride), kWorkspaceAlignment));

    size_t outer_source_aligned = 0u;
    outer_source_aligned = bump_array<uint64_t>(outer_source_aligned, ring_cap);
    outer_source_aligned = bump_array<uint32_t>(outer_source_aligned, max_eqs);

    size_t outer_repair_aligned = outer_source_aligned;
    outer_repair_aligned = bump_array<uint32_t>(outer_repair_aligned, max_eqs);  // tx_comp_order
    outer_repair_aligned = bump_array<uint32_t>(outer_repair_aligned, max_eqs);  // tx_comp_ends
    outer_repair_aligned = bump_array<uint32_t>(outer_repair_aligned, max_eqs);  // tx_other_active
    outer_repair_aligned = bump_array<uint8_t>(outer_repair_aligned, max_eqs);   // tx_was_committed
    outer_repair_aligned = bump_array<TxOp>(outer_repair_aligned, (max_eqs * 2u) + ring_cap);
    outer_repair_aligned = bump_array<uint64_t>(outer_repair_aligned, known_words);
    outer_repair_aligned = bump_array<uint32_t>(outer_repair_aligned, max_eqs);       // ev.evicted_eqs
    outer_repair_aligned = bump_array<ClampedEq>(outer_repair_aligned, max_eqs);      // ev.clamped_eqs
    outer_repair_aligned = bump_array<uint32_t>(outer_repair_aligned, chk_batch);     // ev.slot_backup_idx
    outer_repair_aligned = bump_array<ReusedEqBackup>(outer_repair_aligned, chk_batch);
    const size_t backup_plane_bytes = mul_size(chk_batch, plane_stride);
    for (uint32_t q = 0u; q < q_count; ++q) {
        outer_repair_aligned = bump_size(outer_repair_aligned, backup_plane_bytes);  // slot_backup_planes
        outer_repair_aligned = bump_size(outer_repair_aligned, backup_plane_bytes);  // reused_eq_planes
    }
    const size_t outer = add_size(kWorkspaceAlignment, outer_repair_aligned);

    const size_t verify_1row_bytes =
        mul_size(q_count, add_size(plane_stride, kWorkspaceAlignment));

    // Branch A: Duplicate/deg-0 1-row scratch + Stage 1/2 cancellation + chunk FFT / direct Cauchy.
    const bool use_global_q_fold = is_global_q_fold_config(cfg);
    const uint32_t num_leaves = ring_cap >> kStreamCosetLogSize;
    size_t stage12 = 0u;
    for (uint32_t q = 0u; q < q_count; ++q) {
        stage12 = bump_size(stage12, plane_stride);  // dup_scope / z_scope tmp_p
    }
    stage12 = bump_array<uint64_t>(stage12, ring_cap);
    const size_t coset_plane_bytes = mul_size(kStreamCosetSize, plane_stride);
    if (use_global_q_fold) {
        stage12 = bump_array<GlobalLeafOp>(stage12, num_leaves);  // add_ops
        stage12 = bump_array<GlobalLeafOp>(stage12, num_leaves);  // rem_ops
        stage12 = bump_array<GlobalLeafOp>(stage12, num_leaves);  // delta_ops
        for (uint32_t q = 0u; q < q_count; ++q) {
            stage12 = bump_size(stage12, coset_plane_bytes);  // 16-row lazy leaf_tmp
        }
    } else {
        stage12 = bump_array<uint64_t>(stage12, max_s1_chunks);
        stage12 = bump_array<uint64_t>(stage12, max_s1_chunks);
        stage12 = bump_array<uint64_t>(stage12, max_s1_chunks);
        for (uint32_t b = 0u; b < s1_bank_count; ++b) {
            for (uint32_t q = 0u; q < q_count; ++q) {
                stage12 = bump_size(stage12, coset_plane_bytes);  // tmp_eval_p[b][q]
            }
        }
    }

    size_t chunk_fft = 0u;
    for (uint32_t q = 0u; q < q_count; ++q) {
        chunk_fft = bump_size(chunk_fft, coset_plane_bytes);  // 16-row damaged leaf_tmp
    }

    size_t direct_cauchy = 0u;
    direct_cauchy = bump_size(direct_cauchy, mul_size(ring_cap, elem_size));
    direct_cauchy = bump_size(direct_cauchy, mul_size(ring_cap, elem_size));
    for (uint32_t q = 0u; q < q_count; ++q) {
        direct_cauchy = bump_array<const uint8_t*>(direct_cauchy, ring_cap);
    }
    stage12 = add_size(stage12, (chunk_fft > direct_cauchy) ? chunk_fft : direct_cauchy);

    // Branch B: Stage 3 (deg-1 verify OR s3_scope + max(3b dense Cauchy, 3c-0 Hankel, 3c RREF,
    //           3c multi-block Schur, same-coord cycle check)).
    size_t stage3 = 0u;
    stage3 = bump_array<uint64_t>(stage3, ring_cap);
    stage3 = bump_array<EqDesc>(stage3, max_eqs);
    stage3 = bump_array<uint32_t>(stage3, ring_cap);

    const uint32_t max_win_e = (cfg.window_size > ring_cap) ? ring_cap : cfg.window_size;
    const uint32_t max_dense_e = (max_eqs < max_win_e) ? max_eqs : max_win_e;
    const size_t tile_bytes = mul_size(kCauchyTileSize * kCauchyTileSize, elem_size);

    size_t s3_dense = 0u;
    s3_dense = bump_array<uint32_t>(s3_dense, max_dense_e);     // y_order
    s3_dense = bump_array<uint32_t>(s3_dense, max_dense_e);     // x_order
    s3_dense = bump_array<CosetGroup>(s3_dense, max_dense_e);   // y_groups
    s3_dense = bump_array<CosetGroup>(s3_dense, max_dense_e);   // x_groups
    s3_dense = bump_size(s3_dense, mul_size(max_dense_e, elem_size));  // y_arr / b_keys
    s3_dense = bump_size(s3_dense, mul_size(max_dense_e, elem_size));  // x_arr / a_keys
    const size_t small_w = bump_size(
        bump_size(bump_size(bump_size(0u, 64u * elem_size), 64u * elem_size), 128u * elem_size),
        128u * elem_size);
    const size_t big_w = poly::cauchy_burst_weights_workspace_bytes(tier, max_dense_e);
    const size_t dense_p1 = (big_w > small_w) ? big_w : small_w;
    size_t dense_p2 = 0u;
    // Persistent outputs from compute_cauchy_weights (~6 * max_dense_e * elem_size, padded):
    for (int k = 0; k < 6; ++k) {
        dense_p2 = bump_size(dense_p2, mul_size(max_dense_e, elem_size));
    }
    dense_p2 = bump_size(dense_p2, tile_bytes);  // tile_mat
    if (cfg.parity_field == StreamParityField::GF32) {
        dense_p2 = bump_size(dense_p2, tile_bytes);  // tile_diffs
        dense_p2 = bump_size(dense_p2, tile_bytes);  // tile_inv
    }
    if (max_dense_e >= 32u) {
        const size_t per_plane_cap = 65536u;
        const size_t max_c = (max_dense_e < kCauchyTileSize) ? max_dense_e : kCauchyTileSize;
        const size_t raw_c_plane = mul_size(mul_size(max_c, kStreamCosetSize), plane_stride);
        const size_t fast_plane = (raw_c_plane < per_plane_cap) ? raw_c_plane : per_plane_cap;
        for (uint32_t q = 0u; q < q_count; ++q) {
            dense_p2 = bump_size(dense_p2, fast_plane);  // c_buf[q]
            dense_p2 = bump_size(dense_p2, fast_plane);  // u_buf[q]
        }
        if (max_dense_e > kCauchyTileSize) {
            const uint64_t max_k = static_cast<uint64_t>(max_dense_e);
            const uint64_t cache_elems = (max_k * max_k < 16384ull) ? (max_k * max_k) : 16384ull;
            dense_p2 = bump_size(dense_p2, mul_size(static_cast<size_t>(cache_elems), elem_size));
        }
    }
    s3_dense = add_size(s3_dense, (dense_p1 > dense_p2) ? dense_p1 : dense_p2);
    if (verify_1row_bytes > s3_dense) {
        s3_dense = verify_1row_bytes;
    }

    size_t s3_rref_prefix = 0u;
    s3_rref_prefix = bump_array<EqDesc>(s3_rref_prefix, max_m_rref);
    s3_rref_prefix = bump_array<uint32_t>(s3_rref_prefix, rref_lim + 1u);

    const size_t rref_a_stride = align_up(static_cast<size_t>(rref_lim), kWorkspaceAlignment);
    const size_t rref_t_stride = align_up(static_cast<size_t>(max_m_rref), kWorkspaceAlignment);
    const size_t rref_tile_need =
        add_size(kWorkspaceAlignment, align_up(tile_bytes, kWorkspaceAlignment));
    const size_t rref_tail =
        (rref_tile_need > verify_1row_bytes) ? rref_tile_need : verify_1row_bytes;

    size_t s3_rref_ephem = 0u;
    for (uint32_t q = 0u; q < q_count; ++q) {
        s3_rref_ephem = bump_size(s3_rref_ephem, mul_size(max_m_rref, rref_a_stride));
        s3_rref_ephem = bump_size(s3_rref_ephem, mul_size(max_m_rref, rref_t_stride));
    }
    s3_rref_ephem = bump_size(s3_rref_ephem, mul_size(rref_lim, elem_size));
    s3_rref_ephem = bump_size(s3_rref_ephem, mul_size(rref_lim, elem_size));
    s3_rref_ephem = bump_size(s3_rref_ephem, mul_size(rref_lim, elem_size));
    for (int k = 0; k < 7; ++k) {
        s3_rref_ephem = bump_array<uint32_t>(s3_rref_ephem, max_m_rref);
    }
    s3_rref_ephem = bump_array<uint32_t>(s3_rref_ephem, rref_lim);  // singleton_rows
    s3_rref_ephem = bump_array<uint64_t>(s3_rref_ephem, rref_lim);  // solved_seqs
    s3_rref_ephem = add_size(s3_rref_ephem, (rref_tail > chk_row_bytes) ? rref_tail : chk_row_bytes);

    size_t s3_rref_prref = 0u;
    s3_rref_prref = bump_array<uint8_t>(s3_rref_prref, prref_col_cap);   // seen_u
    s3_rref_prref = bump_array<uint32_t>(s3_rref_prref, max_m_rref);     // new_eqs
    s3_rref_prref = bump_array<uint32_t>(s3_rref_prref, max_m_rref);     // dep_eqs
    s3_rref_prref = bump_array<uint8_t>(s3_rref_prref, max_m_rref);      // dep_can_retire
    s3_rref_prref = bump_array<uint32_t>(s3_rref_prref, prref_col_cap);  // active_cols
    s3_rref_prref = bump_size(s3_rref_prref, mul_size(prref_col_cap, elem_size));  // row_diffs
    s3_rref_prref = bump_size(s3_rref_prref, mul_size(prref_col_cap, elem_size));  // row_invs
    s3_rref_prref = bump_array<uint32_t>(s3_rref_prref, prref_col_cap);  // singleton_rows
    s3_rref_prref = bump_array<uint64_t>(s3_rref_prref, prref_col_cap);  // solved_seqs
    s3_rref_prref = bump_array<uint32_t>(s3_rref_prref, prref_col_cap);  // sort_idx
    s3_rref_prref = bump_array<uint32_t>(s3_rref_prref, prref_col_cap);  // sorted_srows
    for (uint32_t q = 0u; q < q_count; ++q) {
        s3_rref_prref = bump_size(s3_rref_prref, prref_a_stride);  // wA_p[q]
        s3_rref_prref = bump_size(s3_rref_prref, prref_t_stride);  // wT_p[q]
    }
    s3_rref_prref = add_size(s3_rref_prref, rref_tail);

    const size_t s3_rref =
        bump_size(s3_rref_prefix, (s3_rref_ephem > s3_rref_prref) ? s3_rref_ephem : s3_rref_prref);

    // 3c-2: Multi-block closed-form Schur complement Cauchy reduction (E > rref_limit).
    size_t s3_schur = 0u;
    // wide_schur_scope allocations:
    s3_schur = bump_array<EqDesc>(s3_schur, max_m_rref);
    s3_schur = bump_array<SupportGroup>(s3_schur, max_eqs);
    s3_schur = bump_array<uint32_t>(s3_schur, max_eqs);  // group_order_by_d
    s3_schur = bump_array<uint32_t>(s3_schur, max_eqs);  // group_order_by_slack
    s3_schur = bump_array<SchurBlock>(s3_schur, max_eqs);
    s3_schur = bump_array<uint32_t>(s3_schur, ring_cap);
    s3_schur = bump_array<uint32_t>(s3_schur, max_eqs);
    s3_schur = bump_array<uint8_t>(s3_schur, max_eqs);
    s3_schur = bump_array<uint32_t>(s3_schur, max_eqs);
    // run_multi_schur_cauchy_rref persistent base allocations (flat across all blocks, D_total <= ring_cap):
    s3_schur = bump_array<int32_t>(s3_schur, ring_cap + 1u);
    s3_schur = bump_array<uint32_t>(s3_schur, ring_cap);
    s3_schur = bump_array<uint32_t>(s3_schur, max_win_e);
    s3_schur = bump_array<uint8_t>(s3_schur, ring_cap);
    s3_schur = bump_array<uint32_t>(s3_schur, ring_cap);
    s3_schur = bump_array<uint32_t>(s3_schur, rref_lim);
    s3_schur = bump_array<uint32_t>(s3_schur, ring_cap);
    s3_schur = bump_size(s3_schur, mul_size(ring_cap, elem_size));
    s3_schur = bump_size(s3_schur, mul_size(ring_cap, elem_size));
    s3_schur = bump_size(s3_schur, mul_size(rref_lim, elem_size));
    s3_schur = bump_size(s3_schur, mul_size(ring_cap, elem_size));
    s3_schur = bump_size(s3_schur, mul_size(ring_cap, elem_size));
    s3_schur = bump_size(s3_schur, mul_size(rref_lim, elem_size));
    for (uint32_t q = 0u; q < q_count; ++q) {
        s3_schur = bump_size(s3_schur, mul_size(max_m_rref, rref_a_stride));  // S_p[q]
    }
    s3_schur = bump_size(s3_schur, mul_size(rref_lim, elem_size));
    s3_schur = bump_size(s3_schur, mul_size(rref_lim, elem_size));

    // Sequential non-overlapping phases inside run_multi_schur_cauchy_rref:
    size_t schur_trees = 0u;
    for (int k = 0; k < 5; ++k) {
        schur_trees = bump_size(schur_trees, mul_size(max_win_e, elem_size));
    }
    for (int k = 0; k < 3; ++k) {
        schur_trees = bump_size(schur_trees, mul_size(rref_lim, elem_size));
    }
    const size_t tree_d = poly::subproduct_tree_workspace_bytes(tier, max_win_e);
    const size_t tree_k2 = poly::subproduct_tree_workspace_bytes(tier, rref_lim);
    schur_trees = add_size(schur_trees, mul_size(2u, tree_d));
    schur_trees = add_size(schur_trees, tree_k2);

    size_t schur_accum = 0u;
    schur_accum = bump_size(schur_accum, mul_size(mul_size(max_m_rref, kCauchyTileSize), elem_size));
    schur_accum = bump_size(schur_accum, tile_bytes);
    schur_accum = bump_size(schur_accum, tile_bytes);

    size_t schur_phase2 = 0u;
    for (uint32_t q = 0u; q < q_count; ++q) {
        schur_phase2 = bump_size(schur_phase2, mul_size(max_m_rref, rref_t_stride));  // T2_p[q]
    }
    for (int k = 0; k < 7; ++k) {
        schur_phase2 = bump_array<uint32_t>(schur_phase2, max_m_rref);
    }
    schur_phase2 = bump_array<uint32_t>(schur_phase2, rref_lim);
    schur_phase2 = bump_array<uint64_t>(schur_phase2, ring_cap);
    schur_phase2 = bump_size(schur_phase2, mul_size(max_m_rref, elem_size));
    schur_phase2 = bump_size(schur_phase2, tile_bytes);
    schur_phase2 = bump_size(schur_phase2, tile_bytes);
    schur_phase2 = bump_size(schur_phase2, tile_bytes);
    schur_phase2 = add_size(schur_phase2, (chk_row_bytes > verify_1row_bytes) ? chk_row_bytes
                                                                              : verify_1row_bytes);

    size_t schur_peak = (schur_trees > schur_accum) ? schur_trees : schur_accum;
    if (schur_phase2 > schur_peak) {
        schur_peak = schur_phase2;
    }
    s3_schur = add_size(s3_schur, schur_peak);

    // 3c-3: Same-coordinate interval spanning-forest cycle check (`#232` P0 #1).
    size_t s3_cycle = 0u;
    const size_t max_e2 = mul_size(max_eqs, 2u);
    const size_t ring_p1 = add_size(ring_cap, 1u);
    const size_t cycle_v_cap = (max_e2 < ring_p1) ? max_e2 : ring_p1;
    s3_cycle = bump_array<uint32_t>(s3_cycle, max_e2);               // verts
    s3_cycle = bump_array<uint32_t>(s3_cycle, max_eqs);              // edge_u
    s3_cycle = bump_array<uint32_t>(s3_cycle, max_eqs);              // edge_v
    s3_cycle = bump_array<uint8_t>(s3_cycle, max_eqs);               // is_tree
    s3_cycle = bump_array<uint32_t>(s3_cycle, add_size(cycle_v_cap, 1u));  // head
    s3_cycle = bump_array<uint32_t>(s3_cycle, cycle_v_cap);          // cur_pos
    s3_cycle = bump_array<uint32_t>(s3_cycle, max_e2);               // adj_to
    s3_cycle = bump_array<uint32_t>(s3_cycle, max_e2);               // adj_eq
    s3_cycle = bump_array<uint32_t>(s3_cycle, max_e2);               // adj_eid
    s3_cycle = bump_array<uint32_t>(s3_cycle, cycle_v_cap);          // bfs_q
    s3_cycle = bump_array<uint32_t>(s3_cycle, cycle_v_cap);          // parent_v
    s3_cycle = bump_array<uint32_t>(s3_cycle, cycle_v_cap);          // parent_eq
    s3_cycle = bump_array<uint32_t>(s3_cycle, cycle_v_cap);          // depth
    s3_cycle = bump_array<uint32_t>(s3_cycle, cycle_v_cap);          // comp_id
    for (uint32_t q = 0u; q < q_count; ++q) {
        s3_cycle = bump_size(s3_cycle, plane_stride);                // tmp_p
    }

    size_t s3_other = (s3_dense > s3_rref) ? s3_dense : s3_rref;
    if (s3_schur > s3_other) {
        s3_other = s3_schur;
    }
    if (s3_cycle > s3_other) {
        s3_other = s3_cycle;
    }

    // 3c-0: Two-Window Staggered Staircase Hankel Reduction (phase-scoped peak budget).
    // Hankel requires m >= E active equations, so E <= min(rref_lim, max_eqs) always!
    // Bound Hankel's opportunistic L2 slab allowance (`s3_hankel`) by `max(s3_hankel_min64,
    // min(s3_hankel_l2, s3_other))` (`#1067` / `#1073` T3-P1-1) so runtime allocation stays
    // strictly inside `s3_hankel` with 0 growth to `required_scratch_bytes` and full L2 slabs.
    size_t s3_hankel = 0u;
    const uint32_t max_hankel_e = (max_eqs < rref_lim) ? max_eqs : rref_lim;
    if (max_hankel_e >= kTwoWindowHankelMinE) {
        const uint32_t h_max = (max_hankel_e - 2u) / 2u;
        const size_t h_mat_bytes = mul_size(mul_size(h_max, h_max), elem_size);
        size_t h_persist = kWorkspaceAlignment;  // Initial alignment slack for any starting offset [0..63].
        for (int k = 0; k < 8; ++k) {
            h_persist = bump_size(h_persist, mul_size(max_hankel_e, elem_size));
        }
        h_persist = bump_size(h_persist, h_mat_bytes);  // M_inv

        // Disjoint sub-scope A: boundary evals + single live SubproductTree (GF32, E > 64).
        size_t h_eval = 0u;
        h_eval = bump_size(h_eval, mul_size(mul_size(8u, max_hankel_e), elem_size));  // eval_pool
        h_eval = bump_size(h_eval, mul_size(max_hankel_e, elem_size));                // u_C
        h_eval = bump_size(h_eval, mul_size(mul_size(3u, max_hankel_e), elem_size));  // den_buf
        h_eval = bump_size(h_eval, mul_size(mul_size(3u, max_hankel_e), elem_size));  // inv_buf
        h_eval = bump_size(h_eval, mul_size(max_hankel_e, elem_size));                // cur_pow
        if (cfg.parity_field == StreamParityField::GF32 && max_hankel_e > kCauchySmallMax) {
            h_eval =
                bump_size(h_eval, mul_size(add_size(mul_size(3u, max_hankel_e), 6u), elem_size));
            const size_t tree_b = poly::subproduct_tree_workspace_bytes(tier, max_hankel_e);
            const size_t eval_b = add_size(
                poly::multipoint_eval_workspace_bytes(tier, max_hankel_e - 2u, max_hankel_e),
                add_size(bump_size(0u, mul_size(add_size(max_hankel_e, 1u), elem_size)), 4096u));
            h_eval = add_size(h_eval, (tree_b > eval_b) ? tree_b : eval_b);
        }

        // Disjoint sub-scope B: Hankel [M | I] Gauss-Jordan inversion.
        size_t h_inv = 0u;
        h_inv = bump_size(h_inv, h_mat_bytes);
        h_inv = bump_array<uint32_t>(h_inv, h_max);
        h_inv = bump_array<uint32_t>(h_inv, h_max);

        // Disjoint sub-scope C: tiled SIMD payload reconstruction (min64 guaranteed, up to L2 cap).
        size_t h_pay_base = 0u;
        const uint32_t h_tile_dim =
            (max_hankel_e < kCauchyTileSize) ? max_hankel_e : kCauchyTileSize;
        const size_t h_tile_bytes = mul_size(mul_size(h_tile_dim, h_tile_dim), elem_size);
        h_pay_base = bump_size(h_pay_base, h_tile_bytes);
        if (cfg.parity_field == StreamParityField::GF32) {
            h_pay_base = bump_size(h_pay_base, h_tile_bytes);
            h_pay_base = bump_size(h_pay_base, h_tile_bytes);
        }
        h_pay_base = bump_size(h_pay_base, mul_size(max_hankel_e, elem_size));  // x1_pow
        h_pay_base = bump_size(h_pay_base, mul_size(max_hankel_e, elem_size));  // q_cur

        const size_t min_slab_plane =
            add_size(mul_size(max_hankel_e, kWorkspaceAlignment), kWorkspaceAlignment);
        size_t h_pay_min64 = h_pay_base;
        for (uint32_t q = 0u; q < q_count; ++q) {
            h_pay_min64 = bump_size(h_pay_min64, min_slab_plane);
        }

        const size_t full_pitch = align_up(l_bytes, kWorkspaceAlignment);
        const size_t full_slab_plane =
            mul_size(max_hankel_e, add_size(full_pitch, kWorkspaceAlignment));
        const size_t l2_cap_plane =
            add_size((size_t{2048u} * 1024u) / q_count, min_slab_plane);
        size_t l2_slab_plane =
            (full_slab_plane < l2_cap_plane) ? full_slab_plane : l2_cap_plane;
        if (l2_slab_plane < min_slab_plane) {
            l2_slab_plane = min_slab_plane;
        }
        size_t h_pay_l2 = h_pay_base;
        for (uint32_t q = 0u; q < q_count; ++q) {
            h_pay_l2 = bump_size(h_pay_l2, l2_slab_plane);
        }

        size_t h_peak_min64 = (h_eval > h_inv) ? h_eval : h_inv;
        if (h_pay_min64 > h_peak_min64) {
            h_peak_min64 = h_pay_min64;
        }
        size_t h_peak_l2 = (h_eval > h_inv) ? h_eval : h_inv;
        if (h_pay_l2 > h_peak_l2) {
            h_peak_l2 = h_pay_l2;
        }
        const size_t s3_hankel_min64 = add_size(h_persist, h_peak_min64);
        const size_t s3_hankel_l2 = add_size(h_persist, h_peak_l2);
        s3_hankel = (s3_hankel_l2 < s3_other) ? s3_hankel_l2 : s3_other;
        if (s3_hankel < s3_hankel_min64) {
            s3_hankel = s3_hankel_min64;
        }
    }

    const size_t s3_inner = (s3_hankel > s3_other) ? s3_hankel : s3_other;
    out_hankel_budget = s3_hankel;

    // [M2-PGO-1A] Core peeling scratch (Safeguard 1.5):
    //   - `core_persist` stays live during sub-component solves (`U_core`, `core_descs`).
    //   - `core_peel_tmp` unwinds strictly BEFORE any inner solver runs.
    size_t core_persist = 0u;
    core_persist = bump_array<uint64_t>(core_persist, ring_cap);
    core_persist = bump_array<EqDesc>(core_persist, max_eqs);

    size_t core_peel_tmp = 0u;
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_e2);               // pts
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_e2);               // seg_w
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_e2);               // seg_deg
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_e2);               // seg_xor
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, add_size(max_e2, 1u)); // seg_core_off
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_eqs);              // row_slo
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_eqs);              // row_shi
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_eqs);              // row_priv
    core_peel_tmp = bump_array<uint32_t>(core_peel_tmp, max_eqs);              // peel_q
    core_peel_tmp = bump_array<uint8_t>(core_peel_tmp, max_eqs);               // row_alive
    core_peel_tmp = bump_array<uint8_t>(core_peel_tmp, max_eqs);               // in_peel_q

    const size_t s3_body = (core_peel_tmp > s3_inner) ? core_peel_tmp : s3_inner;
    stage3 = add_size(stage3, bump_size(core_persist, s3_body));
    if (verify_1row_bytes > stage3) {
        stage3 = verify_1row_bytes;
    }

    const size_t s3_total = add_size(add_size(outer_source_aligned, stage3), 4096u);
    const size_t inner_max = (stage12 > stage3) ? stage12 : stage3;
    const size_t full_total = add_size(add_size(outer, inner_max), 4096u);
    if (s3_total > std::numeric_limits<size_t>::max() - kWorkspaceAlignment ||
        full_total > std::numeric_limits<size_t>::max() - kWorkspaceAlignment) {
        return false;
    }
    out_stage3_total = align_up(s3_total, kWorkspaceAlignment);
    out_inner_max = align_up(inner_max, kWorkspaceAlignment);
    out_full_total = align_up(full_total, kWorkspaceAlignment);
    return true;
}

}  // namespace

// ============================================================================
// StreamDecoder Public Methods
// ============================================================================

size_t StreamDecoder::required_workspace_bytes(const StreamConfig& cfg) noexcept {
    if (!validate_stream_config(cfg)) {
        return 0u;
    }

    const uint32_t q_count = stream_plane_count(cfg.parity_field);
    const size_t l_bytes = stream_plane_bytes(cfg.packet_bytes, cfg.parity_field);
    const size_t plane_stride = stream_plane_stride(cfg.packet_bytes, cfg.parity_field);
    if (l_bytes == 0u || plane_stride == 0u || plane_stride < l_bytes) {
        return 0u;
    }
    const uint32_t g_max = compute_decoder_max_chunk_size(cfg);
    const uint32_t ring_cap = compute_ring_capacity(cfg);
    const uint32_t known_words = ring_cap / 64u;
    const uint32_t leaf_words = compute_leaf_words(ring_cap);
    const uint32_t num_leaves = ring_cap >> kStreamCosetLogSize;
    const bool use_global_q_fold = is_global_q_fold_config(cfg);
    const uint32_t max_eqs = compute_max_active_eqs(cfg);
    const uint32_t hot_eq_cap = (max_eqs < kHotEqCap) ? max_eqs : kHotEqCap;
    const uint32_t cold_eq_cap = max_eqs - hot_eq_cap;
    const uint32_t max_s1_chunks = (cfg.window_size / g_max) + 2u;
    const uint32_t s1_bank_count = compute_s1_bank_count(cfg, g_max, plane_stride);
    const uint32_t cache_slots = compute_chunk_cache_slots(cfg);
    const uint32_t prref_col_cap = compute_prref_col_cap(cfg);
    const uint32_t prref_row_cap = compute_prref_row_cap(cfg);
    const uint32_t hot_prref_col_cap =
        (prref_col_cap < kHotPrrefCap) ? prref_col_cap : kHotPrrefCap;
    const uint32_t hot_prref_row_cap =
        (prref_row_cap < kHotPrrefCap) ? prref_row_cap : kHotPrrefCap;
    const bool has_cold_prref =
        (prref_col_cap > hot_prref_col_cap) || (prref_row_cap > hot_prref_row_cap);
    const size_t hot_prref_a_stride =
        align_up(static_cast<size_t>(hot_prref_col_cap), kWorkspaceAlignment);
    const size_t hot_prref_t_stride =
        align_up(static_cast<size_t>(hot_prref_row_cap), kWorkspaceAlignment);
    const size_t cold_prref_a_stride =
        align_up(static_cast<size_t>(prref_col_cap), kWorkspaceAlignment);
    const size_t cold_prref_t_stride =
        align_up(static_cast<size_t>(prref_row_cap), kWorkspaceAlignment);

    // Reserve initial 64B alignment slack so Workspace::from_external works at any byte offset [0..63].
    // NW-1 Contiguous Hot Prefix [0 .. eqs[hot_eq_cap - 1]] + Untouched Cold Tail:
    size_t total = kWorkspaceAlignment;
    total = bump_array<Impl>(total, 1u);

    const size_t ring_plane_bytes = mul_size(ring_cap, plane_stride);
    for (uint32_t q = 0u; q < q_count; ++q) {
        total = bump_size(total, ring_plane_bytes);
    }
    total = bump_array<uint64_t>(total, ring_cap);
    total = bump_array<uint8_t>(total, ring_cap);
    total = bump_array<uint64_t>(total, known_words);
    total = bump_array<uint64_t>(total, leaf_words);

    const size_t coset_plane_bytes = mul_size(kStreamCosetSize, plane_stride);
    for (uint32_t b = 0u; b < s1_bank_count; ++b) {
        if (use_global_q_fold) {
            total = bump_array<uint16_t>(total, num_leaves);
            total = bump_array<uint64_t>(total, num_leaves);
            total = bump_array<uint64_t>(total, leaf_words);
            total = bump_array<uint64_t>(total, leaf_words);
        } else {
            total = bump_array<uint64_t>(total, max_s1_chunks);
        }
        for (uint32_t q = 0u; q < q_count; ++q) {
            total = bump_size(total, coset_plane_bytes);
        }
    }

    if (cache_slots > 0u) {
        total = bump_array<ChunkCosetCacheSlot>(total, cache_slots);
        for (uint32_t s = 0u; s < cache_slots; ++s) {
            for (uint32_t q = 0u; q < q_count; ++q) {
                total = bump_size(total, coset_plane_bytes);
            }
        }
    }

    total = bump_array<uint64_t>(total, ring_cap);
    total = bump_size(total, cfg.packet_bytes);

    const size_t hot_eq_plane_bytes = mul_size(hot_eq_cap, plane_stride);
    for (uint32_t q = 0u; q < q_count; ++q) {
        total = bump_size(total, hot_eq_plane_bytes);
    }

    if (hot_prref_col_cap > 0u && hot_prref_row_cap > 0u) {
        const size_t hot_a_bytes = mul_size(hot_prref_row_cap, hot_prref_a_stride);
        const size_t hot_t_bytes = mul_size(hot_prref_row_cap, hot_prref_t_stride);
        for (uint32_t q = 0u; q < q_count; ++q) {
            total = bump_size(total, hot_a_bytes);
            total = bump_size(total, hot_t_bytes);
        }
        total = bump_array<uint64_t>(total, hot_prref_col_cap);  // hot_prref_col_seq
        total = bump_array<uint32_t>(total, hot_prref_col_cap);  // hot_prref_col_y
        total = bump_array<uint32_t>(total, hot_prref_col_cap);  // hot_prref_piv_row_for_col
        total = bump_array<uint32_t>(total, hot_prref_row_cap);  // hot_prref_piv_col
        total = bump_array<uint32_t>(total, hot_prref_row_cap);  // hot_prref_a_lo
        total = bump_array<uint32_t>(total, hot_prref_row_cap);  // hot_prref_a_hi
        total = bump_array<uint32_t>(total, hot_prref_row_cap);  // hot_prref_a_nnz
        total = bump_array<uint32_t>(total, hot_prref_row_cap);  // hot_prref_t_lo
        total = bump_array<uint32_t>(total, hot_prref_row_cap);  // hot_prref_t_hi
        total = bump_array<uint32_t>(total, hot_prref_row_cap);  // hot_prref_basis_eq_idx
        total = bump_array<uint64_t>(total, hot_prref_row_cap);  // hot_prref_basis_eq_uid
    }

    // Hot/cold boundary arrays: indices [0..hot_eq_cap-1] live in hot prefix, [hot_eq_cap..max_eqs-1]
    // spill untouched into the cold tail!
    total = bump_array<uint32_t>(total, max_eqs);  // active_list
    total = bump_array<Equation>(total, max_eqs);  // eqs

    // Cold Tail (zero writes in reset(), zero pages faulted when peak_active <= 64 & E <= 64):
    if (cold_eq_cap > 0u) {
        total = bump_array<uint32_t>(total, cold_eq_cap);  // cold_free_stack
        const size_t cold_eq_plane_bytes = mul_size(cold_eq_cap, plane_stride);
        for (uint32_t q = 0u; q < q_count; ++q) {
            total = bump_size(total, cold_eq_plane_bytes);
        }
    }

    if (has_cold_prref) {
        const size_t cold_a_bytes = mul_size(prref_row_cap, cold_prref_a_stride);
        const size_t cold_t_bytes = mul_size(prref_row_cap, cold_prref_t_stride);
        for (uint32_t q = 0u; q < q_count; ++q) {
            total = bump_size(total, cold_a_bytes);
            total = bump_size(total, cold_t_bytes);
        }
        total = bump_array<uint64_t>(total, prref_col_cap);  // cold_prref_col_seq
        total = bump_array<uint32_t>(total, prref_col_cap);  // cold_prref_col_y
        total = bump_array<uint32_t>(total, prref_col_cap);  // cold_prref_piv_row_for_col
        total = bump_array<uint32_t>(total, prref_row_cap);  // cold_prref_piv_col
        total = bump_array<uint32_t>(total, prref_row_cap);  // cold_prref_a_lo
        total = bump_array<uint32_t>(total, prref_row_cap);  // cold_prref_a_hi
        total = bump_array<uint32_t>(total, prref_row_cap);  // cold_prref_a_nnz
        total = bump_array<uint32_t>(total, prref_row_cap);  // cold_prref_t_lo
        total = bump_array<uint32_t>(total, prref_row_cap);  // cold_prref_t_hi
        total = bump_array<uint32_t>(total, prref_row_cap);  // cold_prref_basis_eq_idx
        total = bump_array<uint64_t>(total, prref_row_cap);  // cold_prref_basis_eq_uid
    }

    if (total > std::numeric_limits<size_t>::max() - kWorkspaceAlignment) {
        return 0u;
    }
    return align_up(total, kWorkspaceAlignment);
}

size_t StreamDecoder::required_scratch_bytes(const StreamConfig& cfg) noexcept {
    size_t stage3_total = 0u;
    size_t inner_max = 0u;
    size_t full_total = 0u;
    size_t hankel_budget = 0u;
    if (!compute_scratch_breakdown(cfg, stage3_total, inner_max, full_total, hankel_budget)) {
        return 0u;
    }
    return full_total;
}

Status StreamDecoder::reset(const StreamConfig& cfg,
                            Workspace& ws,
                            StreamRecoverCallback on_recover) noexcept {
    if (active_cb_slot_ != nullptr) {
        return Status::InvalidArgument;
    }
    // Copy config by value BEFORE any `ws` allocation so `dec.reset(dec.config(), ws)` on a
    // rewound same arena never aliases memory overwritten by placement-new (`#398` P0-2)!
    const StreamConfig cfg_copy = cfg;
    if (!validate_stream_config(cfg_copy)) {
        return Status::InvalidArgument;
    }
    size_t stage3_scratch = 0u;
    size_t inner_max_scratch = 0u;
    size_t full_scratch = 0u;
    size_t hankel_budget = 0u;
    if (required_workspace_bytes(cfg_copy) == 0u ||
        !compute_scratch_breakdown(
            cfg_copy, stage3_scratch, inner_max_scratch, full_scratch, hankel_budget)) {
        return Status::InvalidSize;
    }

    const uint32_t q_count = stream_plane_count(cfg_copy.parity_field);
    const size_t l_bytes = stream_plane_bytes(cfg_copy.packet_bytes, cfg_copy.parity_field);
    const size_t plane_stride = stream_plane_stride(cfg_copy.packet_bytes, cfg_copy.parity_field);
    const size_t repair_wire = stream_repair_wire_bytes(cfg_copy.packet_bytes, cfg_copy.parity_field);
    const uint32_t g_max = compute_decoder_max_chunk_size(cfg_copy);
    const uint32_t ring_cap = compute_ring_capacity(cfg_copy);
    const uint32_t known_words = ring_cap / 64u;
    const uint32_t leaf_words = compute_leaf_words(ring_cap);
    const uint32_t num_leaves = ring_cap >> kStreamCosetLogSize;
    const bool use_global_q_fold = is_global_q_fold_config(cfg_copy);
    const uint32_t max_eqs = compute_max_active_eqs(cfg_copy);
    const uint32_t hot_eq_cap = (max_eqs < kHotEqCap) ? max_eqs : kHotEqCap;
    const uint32_t cold_eq_cap = max_eqs - hot_eq_cap;
    const uint32_t max_s1_chunks = (cfg_copy.window_size / g_max) + 2u;
    const uint32_t s1_bank_count = compute_s1_bank_count(cfg_copy, g_max, plane_stride);
    const uint32_t chunk_cache_slots = compute_chunk_cache_slots(cfg_copy);
    const uint32_t prref_col_cap = compute_prref_col_cap(cfg_copy);
    const uint32_t prref_row_cap = compute_prref_row_cap(cfg_copy);
    const uint32_t hot_prref_col_cap =
        (prref_col_cap < kHotPrrefCap) ? prref_col_cap : kHotPrrefCap;
    const uint32_t hot_prref_row_cap =
        (prref_row_cap < kHotPrrefCap) ? prref_row_cap : kHotPrrefCap;
    const bool has_cold_prref =
        (prref_col_cap > hot_prref_col_cap) || (prref_row_cap > hot_prref_row_cap);
    const size_t hot_prref_a_stride =
        align_up(static_cast<size_t>(hot_prref_col_cap), kWorkspaceAlignment);
    const size_t hot_prref_t_stride =
        align_up(static_cast<size_t>(hot_prref_row_cap), kWorkspaceAlignment);
    const size_t cold_prref_a_stride =
        align_up(static_cast<size_t>(prref_col_cap), kWorkspaceAlignment);
    const size_t cold_prref_t_stride =
        align_up(static_cast<size_t>(prref_row_cap), kWorkspaceAlignment);

    // Exact byte-accurate arena preflight BEFORE placement-constructing `Impl` so a failed
    // same-arena `reset()` never clobbers a previously live decoder (`#428` P1-1)!
    static_assert(alignof(Impl) <= kWorkspaceAlignment);
    static_assert(alignof(Equation) <= kWorkspaceAlignment);
    static_assert(alignof(ChunkCosetCacheSlot) <= kWorkspaceAlignment);
    {
        const size_t cap = ws.capacity();
        size_t cur = ws.used();
        if (cur > cap) {
            return Status::WorkspaceTooSmall;
        }
        auto preflight_step = [&](size_t bytes) noexcept -> bool {
            const size_t rem_align = cur & (kWorkspaceAlignment - 1u);
            const size_t pad = (rem_align == 0u) ? 0u : (kWorkspaceAlignment - rem_align);
            if (pad > cap - cur) {
                return false;
            }
            cur += pad;
            if (bytes > cap - cur) {
                return false;
            }
            cur += bytes;
            return true;
        };
        const size_t ring_plane_bytes = static_cast<size_t>(ring_cap) * plane_stride;
        const size_t hot_eq_plane_bytes = static_cast<size_t>(hot_eq_cap) * plane_stride;
        const size_t cold_eq_plane_bytes = static_cast<size_t>(cold_eq_cap) * plane_stride;
        const size_t coset_plane_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;

        bool fits = preflight_step(sizeof(Impl));
        for (uint32_t q = 0u; fits && q < q_count; ++q) {
            fits = preflight_step(ring_plane_bytes);
        }
        fits = fits && preflight_step(static_cast<size_t>(ring_cap) * sizeof(uint64_t));
        fits = fits && preflight_step(static_cast<size_t>(ring_cap) * sizeof(uint8_t));
        fits = fits && preflight_step(static_cast<size_t>(known_words) * sizeof(uint64_t));
        fits = fits && preflight_step(static_cast<size_t>(leaf_words) * sizeof(uint64_t));
        for (uint32_t b = 0u; fits && b < s1_bank_count; ++b) {
            if (use_global_q_fold) {
                fits = preflight_step(static_cast<size_t>(num_leaves) * sizeof(uint16_t));
                fits = fits && preflight_step(static_cast<size_t>(num_leaves) * sizeof(uint64_t));
                fits = fits && preflight_step(static_cast<size_t>(leaf_words) * sizeof(uint64_t));
                fits = fits && preflight_step(static_cast<size_t>(leaf_words) * sizeof(uint64_t));
            } else {
                fits = preflight_step(static_cast<size_t>(max_s1_chunks) * sizeof(uint64_t));
            }
            for (uint32_t q = 0u; fits && q < q_count; ++q) {
                fits = preflight_step(coset_plane_bytes);
            }
        }
        if (chunk_cache_slots > 0u) {
            fits = fits &&
                   preflight_step(static_cast<size_t>(chunk_cache_slots) *
                                  sizeof(ChunkCosetCacheSlot));
            for (uint32_t s = 0u; fits && s < chunk_cache_slots; ++s) {
                for (uint32_t q = 0u; fits && q < q_count; ++q) {
                    fits = preflight_step(coset_plane_bytes);
                }
            }
        }
        fits = fits && preflight_step(static_cast<size_t>(ring_cap) * sizeof(uint64_t));
        fits = fits && preflight_step(cfg_copy.packet_bytes);
        for (uint32_t q = 0u; fits && q < q_count; ++q) {
            fits = preflight_step(hot_eq_plane_bytes);
        }
        if (fits && hot_prref_col_cap > 0u && hot_prref_row_cap > 0u) {
            const size_t hot_a_bytes = static_cast<size_t>(hot_prref_row_cap) * hot_prref_a_stride;
            const size_t hot_t_bytes = static_cast<size_t>(hot_prref_row_cap) * hot_prref_t_stride;
            for (uint32_t q = 0u; fits && q < q_count; ++q) {
                fits = preflight_step(hot_a_bytes);
                fits = fits && preflight_step(hot_t_bytes);
            }
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_col_cap) * sizeof(uint64_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_col_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_col_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(hot_prref_row_cap) * sizeof(uint64_t));
        }
        fits = fits && preflight_step(static_cast<size_t>(max_eqs) * sizeof(uint32_t));
        fits = fits && preflight_step(static_cast<size_t>(max_eqs) * sizeof(Equation));
        if (fits && cold_eq_cap > 0u) {
            fits = preflight_step(static_cast<size_t>(cold_eq_cap) * sizeof(uint32_t));
            for (uint32_t q = 0u; fits && q < q_count; ++q) {
                fits = preflight_step(cold_eq_plane_bytes);
            }
        }
        if (fits && has_cold_prref) {
            const size_t cold_a_bytes = static_cast<size_t>(prref_row_cap) * cold_prref_a_stride;
            const size_t cold_t_bytes = static_cast<size_t>(prref_row_cap) * cold_prref_t_stride;
            for (uint32_t q = 0u; fits && q < q_count; ++q) {
                fits = preflight_step(cold_a_bytes);
                fits = fits && preflight_step(cold_t_bytes);
            }
            fits = fits && preflight_step(static_cast<size_t>(prref_col_cap) * sizeof(uint64_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_col_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_col_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint32_t));
            fits = fits && preflight_step(static_cast<size_t>(prref_row_cap) * sizeof(uint64_t));
        }
        if (!fits) {
            return Status::WorkspaceTooSmall;
        }
    }

    const Workspace::Mark start_mark = ws.mark();
    Impl* impl = ws.alloc_zeroed<Impl>(1u);
    if (impl == nullptr) {
        ws.rewind(start_mark);
        return Status::WorkspaceTooSmall;
    }

    impl->cfg = cfg_copy;
    impl->on_recover = on_recover;
    impl->stats = StreamDecoderStats{};

    impl->q_count = q_count;
    impl->l_bytes = l_bytes;
    impl->plane_stride = plane_stride;
    impl->repair_wire = repair_wire;
    impl->g_max = g_max;
    impl->log_g_max = floor_log2(g_max);

    impl->ring_cap = ring_cap;
    impl->ring_mask = ring_cap - 1u;
    impl->known_words = known_words;
    impl->leaf_words = leaf_words;
    impl->num_leaves = num_leaves;
    impl->use_global_q_fold = use_global_q_fold;
    impl->max_eqs = max_eqs;
    impl->hot_eq_cap = hot_eq_cap;
    impl->cold_eq_cap = cold_eq_cap;
    impl->max_s1_chunks = max_s1_chunks;
    impl->s1_bank_count = s1_bank_count;
    impl->chunk_cache_slots = chunk_cache_slots;
    impl->rref_limit = compute_rref_limit(cfg_copy);
    impl->max_m_rref = compute_max_m_rref(cfg_copy);
    impl->prref_col_cap = prref_col_cap;
    impl->prref_row_cap = prref_row_cap;
    impl->hot_prref_col_cap = hot_prref_col_cap;
    impl->hot_prref_row_cap = hot_prref_row_cap;
    impl->hot_prref_a_stride = hot_prref_a_stride;
    impl->hot_prref_t_stride = hot_prref_t_stride;
    impl->cold_prref_a_stride = cold_prref_a_stride;
    impl->cold_prref_t_stride = cold_prref_t_stride;
    impl->has_cold_prref = has_cold_prref;
    impl->prref_is_hot = true;
    impl->prref_a_stride = hot_prref_a_stride;
    impl->prref_t_stride = hot_prref_t_stride;
    impl->stage3_scratch_bytes = stage3_scratch;
    impl->min_evict_inner_scratch_bytes = inner_max_scratch;
    impl->hankel_scratch_budget = hankel_budget;

    impl->has_horizon = false;
    impl->stage3_quiescent = true;
    impl->stage3_retire_cert = true;
    impl->pure_mds_valid = false;
    impl->max_active_win_end_dirty = false;
    impl->active_owner_slot = nullptr;
    impl->next_eq_uid = 1u;
    impl->highest_seq = 0u;
    impl->min_retained_seq = 0u;
    impl->max_active_win_end = 0u;
    impl->pure_mds_first_unk = 0u;
    impl->pure_mds_last_unk = 0u;
    impl->pure_mds_deg = 0u;
    for (uint32_t b = 0u; b < kMaxS1Banks; ++b) {
        impl->s1_banks[b].gamma_coord = kInvalidCoord;
        impl->s1_banks[b].chunk_count = 0u;
        impl->s1_banks[b].damaged_count = 0u;
        impl->s1_banks[b].min_leaf_seq = std::numeric_limits<uint64_t>::max();
        impl->s1_banks[b].max_leaf_seq = 0u;
        impl->s1_banks[b].chunk_bases = nullptr;
        impl->s1_banks[b].leaf_masks = nullptr;
        impl->s1_banks[b].leaf_base_seqs = nullptr;
        impl->s1_banks[b].leaf_active_bits = nullptr;
        impl->s1_banks[b].leaf_damaged_bits = nullptr;
        for (uint32_t q = 0u; q < 4u; ++q) {
            impl->s1_banks[b].planes[q] = nullptr;
        }
    }
    impl->last_anchored_gamma = kInvalidCoord;
    impl->coset_step_confirmed = false;
    impl->cold_direct_gamma = kInvalidCoord;
    impl->last_gamma_win_end = 0u;
    impl->ema_step_per_gamma = 0u;
    {
        const uint32_t coset_mask =
            (cfg_copy.parity_field == StreamParityField::GF32)
                ? (kStreamGf32CosetCount - 1u)
                : (kStreamGf16CosetCount - 1u);
        impl->learned_coset_step =
            (stream_key_mix32(cfg_copy.key_seed ^ 0x9E3779B9u) | 1u) & coset_mask;
    }
    impl->cache_tick = 0u;
    impl->fifo_head = 0u;
    impl->fifo_count = 0u;
    impl->min_fifo_seq = std::numeric_limits<uint64_t>::max();
    impl->prref_valid = false;
    impl->prref_num_cols = 0u;
    impl->prref_num_basis = 0u;
    impl->prref_rank = 0u;
    impl->prref_min_col_seq = 0u;
    impl->prref_max_col_seq = 0u;

    auto fail = [&]() noexcept -> Status {
        ws.rewind(start_mark);
        return Status::WorkspaceTooSmall;
    };

    // --- HOT PREFIX ---
    // W2 (`#1164`): `src_planes`, `slot_seq`, `s1_banks[*].planes`, and `fifo_seqs` are gated by
    // `slot_state`/`known_bits`, `s1_banks[*].gamma_coord`, and `fifo_count` respectively (with
    // `< plane_stride` tails zeroed in `stream_pack_source_to_planes` / `mark_slot_known` /
    // `rollback_ev_tx`), so `ws.alloc` avoids multi-MiB..GiB `memset` in `reset()` with zero
    // uninitialized reads!
    for (uint32_t q = 0u; q < impl->q_count; ++q) {
        impl->src_planes[q] = ws.alloc<uint8_t>(
            static_cast<size_t>(impl->ring_cap) * impl->plane_stride, kWorkspaceAlignment);
        if (impl->src_planes[q] == nullptr) {
            return fail();
        }
    }
    impl->slot_seq = ws.alloc<uint64_t>(impl->ring_cap);
    impl->slot_state = ws.alloc_zeroed<uint8_t>(impl->ring_cap);
    impl->known_bits = ws.alloc_zeroed<uint64_t>(impl->known_words);
    impl->leaf_ifft_bits = ws.alloc_zeroed<uint64_t>(impl->leaf_words);
    impl->leaf_ifft_count = 0u;
    if (impl->slot_seq == nullptr || impl->slot_state == nullptr ||
        impl->known_bits == nullptr || impl->leaf_ifft_bits == nullptr) {
        return fail();
    }

    for (uint32_t b = 0u; b < impl->s1_bank_count; ++b) {
        impl->s1_banks[b].gamma_coord = kInvalidCoord;
        impl->s1_banks[b].chunk_count = 0u;
        impl->s1_banks[b].damaged_count = 0u;
        impl->s1_banks[b].min_leaf_seq = std::numeric_limits<uint64_t>::max();
        impl->s1_banks[b].max_leaf_seq = 0u;
        if (impl->use_global_q_fold) {
            impl->s1_banks[b].leaf_masks = ws.alloc_zeroed<uint16_t>(impl->num_leaves);
            impl->s1_banks[b].leaf_base_seqs = ws.alloc<uint64_t>(impl->num_leaves);
            impl->s1_banks[b].leaf_active_bits = ws.alloc_zeroed<uint64_t>(impl->leaf_words);
            impl->s1_banks[b].leaf_damaged_bits = ws.alloc_zeroed<uint64_t>(impl->leaf_words);
            if (impl->s1_banks[b].leaf_masks == nullptr ||
                impl->s1_banks[b].leaf_base_seqs == nullptr ||
                impl->s1_banks[b].leaf_active_bits == nullptr ||
                impl->s1_banks[b].leaf_damaged_bits == nullptr) {
                return fail();
            }
        } else {
            impl->s1_banks[b].chunk_bases = ws.alloc_zeroed<uint64_t>(impl->max_s1_chunks);
            if (impl->s1_banks[b].chunk_bases == nullptr) {
                return fail();
            }
        }
        for (uint32_t q = 0u; q < impl->q_count; ++q) {
            impl->s1_banks[b].planes[q] = ws.alloc<uint8_t>(
                static_cast<size_t>(kStreamCosetSize) * impl->plane_stride, kWorkspaceAlignment);
            if (impl->s1_banks[b].planes[q] == nullptr) {
                return fail();
            }
        }
    }

    impl->chunk_cache = nullptr;
    if (impl->chunk_cache_slots > 0u) {
        impl->chunk_cache = ws.alloc_zeroed<ChunkCosetCacheSlot>(impl->chunk_cache_slots);
        if (impl->chunk_cache == nullptr) {
            return fail();
        }
        for (uint32_t s = 0u; s < impl->chunk_cache_slots; ++s) {
            impl->chunk_cache[s].gamma_coord = kInvalidCoord;
            for (uint32_t q = 0u; q < impl->q_count; ++q) {
                impl->chunk_cache[s].planes[q] =
                    ws.alloc<uint8_t>(static_cast<size_t>(kStreamCosetSize) * impl->plane_stride,
                                      kWorkspaceAlignment);
                if (impl->chunk_cache[s].planes[q] == nullptr) {
                    return fail();
                }
            }
        }
    }

    impl->fifo_seqs = ws.alloc<uint64_t>(impl->ring_cap);
    impl->unpack_buf = ws.alloc<uint8_t>(cfg_copy.packet_bytes, kWorkspaceAlignment);
    if (impl->fifo_seqs == nullptr || impl->unpack_buf == nullptr) {
        return fail();
    }

    for (uint32_t q = 0u; q < impl->q_count; ++q) {
        impl->hot_eq_planes[q] = ws.alloc<uint8_t>(
            static_cast<size_t>(impl->hot_eq_cap) * impl->plane_stride, kWorkspaceAlignment);
        if (impl->hot_eq_planes[q] == nullptr) {
            return fail();
        }
    }

    if (impl->hot_prref_col_cap > 0u && impl->hot_prref_row_cap > 0u) {
        const size_t hot_a_bytes =
            static_cast<size_t>(impl->hot_prref_row_cap) * impl->hot_prref_a_stride;
        const size_t hot_t_bytes =
            static_cast<size_t>(impl->hot_prref_row_cap) * impl->hot_prref_t_stride;
        for (uint32_t q = 0u; q < impl->q_count; ++q) {
            impl->hot_prref_A_p[q] = ws.alloc<uint8_t>(hot_a_bytes, kWorkspaceAlignment);
            impl->hot_prref_T_p[q] = ws.alloc<uint8_t>(hot_t_bytes, kWorkspaceAlignment);
            if (impl->hot_prref_A_p[q] == nullptr || impl->hot_prref_T_p[q] == nullptr) {
                return fail();
            }
        }
        impl->hot_prref_col_seq = ws.alloc<uint64_t>(impl->hot_prref_col_cap);
        impl->hot_prref_col_y = ws.alloc<uint32_t>(impl->hot_prref_col_cap);
        impl->hot_prref_piv_row_for_col = ws.alloc<uint32_t>(impl->hot_prref_col_cap);
        impl->hot_prref_piv_col = ws.alloc<uint32_t>(impl->hot_prref_row_cap);
        impl->hot_prref_a_lo = ws.alloc<uint32_t>(impl->hot_prref_row_cap);
        impl->hot_prref_a_hi = ws.alloc<uint32_t>(impl->hot_prref_row_cap);
        impl->hot_prref_a_nnz = ws.alloc<uint32_t>(impl->hot_prref_row_cap);
        impl->hot_prref_t_lo = ws.alloc<uint32_t>(impl->hot_prref_row_cap);
        impl->hot_prref_t_hi = ws.alloc<uint32_t>(impl->hot_prref_row_cap);
        impl->hot_prref_basis_eq_idx = ws.alloc<uint32_t>(impl->hot_prref_row_cap);
        impl->hot_prref_basis_eq_uid = ws.alloc<uint64_t>(impl->hot_prref_row_cap);
        if (impl->hot_prref_col_seq == nullptr || impl->hot_prref_col_y == nullptr ||
            impl->hot_prref_piv_row_for_col == nullptr || impl->hot_prref_piv_col == nullptr ||
            impl->hot_prref_a_lo == nullptr || impl->hot_prref_a_hi == nullptr ||
            impl->hot_prref_a_nnz == nullptr || impl->hot_prref_t_lo == nullptr ||
            impl->hot_prref_t_hi == nullptr || impl->hot_prref_basis_eq_idx == nullptr ||
            impl->hot_prref_basis_eq_uid == nullptr) {
            return fail();
        }
    }

    // Hot/cold boundary arrays (zero initialization loop in reset()!).
    impl->active_list = ws.alloc<uint32_t>(impl->max_eqs);
    impl->eqs = ws.alloc<Equation>(impl->max_eqs);
    if (impl->active_list == nullptr || impl->eqs == nullptr) {
        return fail();
    }
    impl->num_active = 0u;
    impl->num_free = impl->max_eqs;
    impl->next_fresh_eq = 0u;
    impl->hot_free_count = 0u;
    impl->cold_free_count = 0u;

    // --- COLD TAIL (0 bytes written in reset(), 0 pages faulted when peak_active <= 64 & E <= 64) ---
    if (impl->cold_eq_cap > 0u) {
        impl->cold_free_stack = ws.alloc<uint32_t>(impl->cold_eq_cap);
        if (impl->cold_free_stack == nullptr) {
            return fail();
        }
        for (uint32_t q = 0u; q < impl->q_count; ++q) {
            impl->cold_eq_planes[q] = ws.alloc<uint8_t>(
                static_cast<size_t>(impl->cold_eq_cap) * impl->plane_stride, kWorkspaceAlignment);
            if (impl->cold_eq_planes[q] == nullptr) {
                return fail();
            }
        }
    }

    if (impl->has_cold_prref) {
        const size_t cold_a_bytes =
            static_cast<size_t>(impl->prref_row_cap) * impl->cold_prref_a_stride;
        const size_t cold_t_bytes =
            static_cast<size_t>(impl->prref_row_cap) * impl->cold_prref_t_stride;
        for (uint32_t q = 0u; q < impl->q_count; ++q) {
            impl->cold_prref_A_p[q] = ws.alloc<uint8_t>(cold_a_bytes, kWorkspaceAlignment);
            impl->cold_prref_T_p[q] = ws.alloc<uint8_t>(cold_t_bytes, kWorkspaceAlignment);
            if (impl->cold_prref_A_p[q] == nullptr || impl->cold_prref_T_p[q] == nullptr) {
                return fail();
            }
        }
        impl->cold_prref_col_seq = ws.alloc<uint64_t>(impl->prref_col_cap);
        impl->cold_prref_col_y = ws.alloc<uint32_t>(impl->prref_col_cap);
        impl->cold_prref_piv_row_for_col = ws.alloc<uint32_t>(impl->prref_col_cap);
        impl->cold_prref_piv_col = ws.alloc<uint32_t>(impl->prref_row_cap);
        impl->cold_prref_a_lo = ws.alloc<uint32_t>(impl->prref_row_cap);
        impl->cold_prref_a_hi = ws.alloc<uint32_t>(impl->prref_row_cap);
        impl->cold_prref_a_nnz = ws.alloc<uint32_t>(impl->prref_row_cap);
        impl->cold_prref_t_lo = ws.alloc<uint32_t>(impl->prref_row_cap);
        impl->cold_prref_t_hi = ws.alloc<uint32_t>(impl->prref_row_cap);
        impl->cold_prref_basis_eq_idx = ws.alloc<uint32_t>(impl->prref_row_cap);
        impl->cold_prref_basis_eq_uid = ws.alloc<uint64_t>(impl->prref_row_cap);
        if (impl->cold_prref_col_seq == nullptr || impl->cold_prref_col_y == nullptr ||
            impl->cold_prref_piv_row_for_col == nullptr || impl->cold_prref_piv_col == nullptr ||
            impl->cold_prref_a_lo == nullptr || impl->cold_prref_a_hi == nullptr ||
            impl->cold_prref_a_nnz == nullptr || impl->cold_prref_t_lo == nullptr ||
            impl->cold_prref_t_hi == nullptr || impl->cold_prref_basis_eq_idx == nullptr ||
            impl->cold_prref_basis_eq_uid == nullptr) {
            return fail();
        }
    } else {
        for (uint32_t q = 0u; q < 4u; ++q) {
            impl->cold_prref_A_p[q] = impl->hot_prref_A_p[q];
            impl->cold_prref_T_p[q] = impl->hot_prref_T_p[q];
        }
        impl->cold_prref_col_seq = impl->hot_prref_col_seq;
        impl->cold_prref_col_y = impl->hot_prref_col_y;
        impl->cold_prref_piv_row_for_col = impl->hot_prref_piv_row_for_col;
        impl->cold_prref_piv_col = impl->hot_prref_piv_col;
        impl->cold_prref_a_lo = impl->hot_prref_a_lo;
        impl->cold_prref_a_hi = impl->hot_prref_a_hi;
        impl->cold_prref_a_nnz = impl->hot_prref_a_nnz;
        impl->cold_prref_t_lo = impl->hot_prref_t_lo;
        impl->cold_prref_t_hi = impl->hot_prref_t_hi;
        impl->cold_prref_basis_eq_idx = impl->hot_prref_basis_eq_idx;
        impl->cold_prref_basis_eq_uid = impl->hot_prref_basis_eq_uid;
    }
    impl->bind_prref_storage(true);

    // Transactional commit: only replace `impl_` after all validations and allocations succeed!
    impl_ = impl;
    // [M2-PGO-3A] Warm ISA dispatch table & GF(2^16) log/exp LUTs once off the hot path
    // so first-packet VoIP/gaming traffic never pays cold table-init latency.
    (void)get_kernels();
    (void)gf16_log_exp_tables();
    return Status::Ok;
}

// Intentionally permitted during `on_recover` callbacks so a receiver can safely
// self-unregister (or swap user_ctx) mid-emission; any remaining newly recovered
// packets stay intact in the pull FIFO (`pop_recovered()`).
void StreamDecoder::set_recover_callback(StreamRecoverCallback on_recover) noexcept {
    if (impl_ != nullptr) {
        impl_->on_recover = on_recover;
    }
}

Status StreamDecoder::set_verify_wire_consistency(bool enable) noexcept {
    if (impl_ == nullptr || active_cb_slot_ != nullptr) {
        return Status::InvalidArgument;
    }
    impl_->cfg.verify_wire_consistency = enable;
    return Status::Ok;
}

Status StreamDecoder::add_source_packet(uint64_t seq,
                                        const uint8_t* data,
                                        Workspace& scratch,
                                        ParallelForFn parallel_for) noexcept {
    if (impl_ == nullptr || active_cb_slot_ != nullptr || data == nullptr ||
        seq > kStreamMaxSequence) {
        return Status::InvalidArgument;
    }
    Impl* const impl = impl_;
    StreamDecoder* call_owner = this;
    struct OwnerBindGuard {
        Impl* p;
        explicit OwnerBindGuard(Impl* imp, StreamDecoder** slot) noexcept : p(imp) {
            p->active_owner_slot = slot;
        }
        ~OwnerBindGuard() noexcept { p->active_owner_slot = nullptr; }
    } owner_guard(impl, &call_owner);
    if (impl->cfg.parity_field == StreamParityField::GF32) {
        return impl->ingest_source_typed<uint32_t>(seq, data, scratch, parallel_for);
    }
    return impl->ingest_source_typed<uint16_t>(seq, data, scratch, parallel_for);
}

Status StreamDecoder::add_repair_packet(const RepairHeader& hdr,
                                        const uint8_t* repair_data,
                                        size_t repair_bytes,
                                        Workspace& scratch,
                                        ParallelForFn parallel_for) noexcept {
    if (impl_ == nullptr || active_cb_slot_ != nullptr || repair_data == nullptr) {
        return Status::InvalidArgument;
    }
    Impl* const impl = impl_;
    StreamDecoder* call_owner = this;
    struct OwnerBindGuard {
        Impl* p;
        explicit OwnerBindGuard(Impl* imp, StreamDecoder** slot) noexcept : p(imp) {
            p->active_owner_slot = slot;
        }
        ~OwnerBindGuard() noexcept { p->active_owner_slot = nullptr; }
    } owner_guard(impl, &call_owner);
    const uint8_t* ptr = repair_data;
    const size_t bytes = repair_bytes;
    if (impl->cfg.parity_field == StreamParityField::GF32) {
        return impl->ingest_repair_batch_typed<uint32_t>(&hdr, &ptr, &bytes, 1u, scratch, parallel_for);
    }
    return impl->ingest_repair_batch_typed<uint16_t>(&hdr, &ptr, &bytes, 1u, scratch, parallel_for);
}

Status StreamDecoder::validate_repair_batch_header(const RepairHeader& hdr,
                                                   size_t repair_bytes) const noexcept {
    if (impl_ == nullptr || active_cb_slot_ != nullptr) {
        return Status::InvalidArgument;
    }
    if (impl_->cfg.parity_field == StreamParityField::GF32) {
        return impl_->validate_repair_header<uint32_t>(hdr, repair_bytes);
    }
    return impl_->validate_repair_header<uint16_t>(hdr, repair_bytes);
}

Status StreamDecoder::add_repair_batch(const RepairHeader* hdrs,
                                       const uint8_t* const* repair_ptrs,
                                       const size_t* repair_bytes_arr,
                                       uint32_t count,
                                       Workspace& scratch,
                                       ParallelForFn parallel_for) noexcept {
    if (impl_ == nullptr || active_cb_slot_ != nullptr) {
        return Status::InvalidArgument;
    }
    if (count == 0u) {
        return Status::Ok;
    }
    if (hdrs == nullptr || repair_ptrs == nullptr || repair_bytes_arr == nullptr) {
        return Status::InvalidArgument;
    }
    Impl* const impl = impl_;
    StreamDecoder* call_owner = this;
    struct OwnerBindGuard {
        Impl* p;
        explicit OwnerBindGuard(Impl* imp, StreamDecoder** slot) noexcept : p(imp) {
            p->active_owner_slot = slot;
        }
        ~OwnerBindGuard() noexcept { p->active_owner_slot = nullptr; }
    } owner_guard(impl, &call_owner);
    if (impl->cfg.parity_field == StreamParityField::GF32) {
        return impl->ingest_repair_batch_typed<uint32_t>(
            hdrs, repair_ptrs, repair_bytes_arr, count, scratch, parallel_for);
    }
    return impl->ingest_repair_batch_typed<uint16_t>(
        hdrs, repair_ptrs, repair_bytes_arr, count, scratch, parallel_for);
}

const StreamConfig& StreamDecoder::config() const noexcept {
    static constexpr StreamConfig kDefaultConfig{};
    return (impl_ != nullptr) ? impl_->cfg : kDefaultConfig;
}

size_t StreamDecoder::repair_wire_bytes() const noexcept {
    return (impl_ != nullptr) ? impl_->repair_wire : 0u;
}

bool StreamDecoder::has_source_packet(uint64_t seq) const noexcept {
    return (impl_ != nullptr) && impl_->is_known(seq);
}

Status StreamDecoder::copy_source_packet(uint64_t seq, uint8_t* out_data) const noexcept {
    if (impl_ == nullptr || out_data == nullptr) {
        return Status::InvalidArgument;
    }
    if (!impl_->is_known(seq)) {
        return Status::NeedMorePackets;
    }
    const uint32_t slot = static_cast<uint32_t>(seq & impl_->ring_mask);
    impl_->unpack_slot_to_bytes(slot, out_data);
    return Status::Ok;
}

size_t StreamDecoder::pending_recovered_count() const noexcept {
    return (impl_ != nullptr) ? static_cast<size_t>(impl_->fifo_count) : 0u;
}

bool StreamDecoder::pop_recovered(uint64_t* out_seq, uint8_t* out_data) noexcept {
    if (impl_ == nullptr || active_cb_slot_ != nullptr) {
        return false;
    }
    while (impl_->fifo_count > 0u) {
        const uint64_t seq = impl_->fifo_seqs[impl_->fifo_head];
        impl_->fifo_head = (impl_->fifo_head + 1u) & impl_->ring_mask;
        --impl_->fifo_count;
        if (impl_->fifo_count == 0u) {
            impl_->min_fifo_seq = std::numeric_limits<uint64_t>::max();
        }

        if (!impl_->is_known(seq)) {
            continue;
        }
        if (out_seq != nullptr) {
            *out_seq = seq;
        }
        if (out_data != nullptr) {
            (void)copy_source_packet(seq, out_data);
        }
        return true;
    }
    impl_->min_fifo_seq = std::numeric_limits<uint64_t>::max();
    return false;
}

uint32_t StreamDecoder::active_equation_count() const noexcept {
    return (impl_ != nullptr) ? impl_->num_active : 0u;
}

uint32_t StreamDecoder::unresolved_erasure_count() const noexcept {
    if (impl_ == nullptr || impl_->num_active == 0u) {
        return 0u;
    }
    // O(num_active * (W/64) + ring_cap/64) bitset union using 8 KiB stack mask.
    uint64_t covered[kMaxKnownWords]{};
    const uint32_t words = impl_->known_words;
    assert(words <= kMaxKnownWords);
    const uint32_t ring_mask = impl_->ring_mask;

    for (uint32_t i = 0u; i < impl_->num_active; ++i) {
        const Equation& e = impl_->eqs[impl_->active_list[i]];
        uint64_t cur = e.win_start;
        const uint64_t end = e.win_end;
        while (cur < end) {
            const uint32_t slot = static_cast<uint32_t>(cur & ring_mask);
            const uint32_t w = slot >> 6u;
            const uint32_t bit_off = slot & 63u;
            const uint32_t avail = 64u - bit_off;
            const uint64_t rem = end - cur;
            const uint32_t take =
                (rem < static_cast<uint64_t>(avail)) ? static_cast<uint32_t>(rem) : avail;
            const uint64_t mask = (take == 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << take) - 1u);
            covered[w] |= (mask << bit_off);
            cur += take;
        }
    }

    uint32_t total = 0u;
    for (uint32_t w = 0u; w < words; ++w) {
        total += static_cast<uint32_t>(std::popcount(covered[w] & ~impl_->known_bits[w]));
    }
    return total;
}

StreamDecoderStats StreamDecoder::stats() const noexcept {
    return (impl_ != nullptr) ? impl_->stats : StreamDecoderStats{};
}

#if defined(CHEETAH_STREAM_DECODER_TEST_DIAG) && CHEETAH_STREAM_DECODER_TEST_DIAG
namespace detail {

void stream_decoder_diag_set_enabled(bool enabled) noexcept {
    g_decoder_diag_enabled.store(enabled, std::memory_order_relaxed);
}

void stream_decoder_diag_reset() noexcept {
    for (uint32_t i = 0u; i < kDecoderDiagCount; ++i) {
        g_decoder_diag[i].store(0u, std::memory_order_relaxed);
    }
}

uint64_t stream_decoder_diag_get(uint32_t id) noexcept {
    return (id < kDecoderDiagCount) ? g_decoder_diag[id].load(std::memory_order_relaxed) : 0u;
}

}  // namespace detail
#endif

}  // namespace serval
