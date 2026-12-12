// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 1: FountainEncoder implementation
//   - Streaming online ctz(idx + 1) tournament-tree IFFT_0 + O(T) right-spine zero_hi sweep
//   - Bulk multi-core parallel (pruned) IFFT_0 with Exp-6 CCD thread capping & 64B slab partitioning
//   - Theorem 1.1 zero-shuffle lazy Tier 1 -> Tier 2 -> Tier 3 escalation
//   - Provably optimal w^1 subtree-skipping micro-coset repair emission

#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__SSE4A__) || defined(__3dNOW__) || defined(__3dNOW_A__) || defined(__POPCNT__) || \
    defined(__ABM__) || defined(__CRC32__) || \
    ((defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)) || \
    defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AES__) || defined(__VAES__) || \
    defined(__KL__) || defined(__WIDEKL__) || defined(__SHA__) || defined(__SHA512__) || \
    defined(__SM3__) || defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__) || defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || \
    defined(__RDRND__) || defined(__RDSEED__) || defined(__RTM__) || defined(__HLE__) || \
    defined(__CLFLUSHOPT__) || defined(__CLWB__) || defined(__CLZERO__) || \
    defined(__CLDEMOTE__) || defined(__WBNOINVD__) || defined(__WAITPKG__) || \
    defined(__SERIALIZE__) || defined(__TSXLDTRK__) || defined(__UINTR__) || \
    defined(__HRESET__) || defined(__PTWRITE__) || defined(__RDPID__) || defined(__RDPRU__) || \
    defined(__INVPCID__) || defined(__USERMSR__) || defined(__MOVRS__) || \
    defined(__FSGSBASE__) || defined(__XSAVE__) || defined(__XSAVEOPT__) || \
    defined(__XSAVEC__) || defined(__XSAVES__) || defined(__MOVDIRI__) || \
    defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PREFETCHI__) || \
    defined(__SHSTK__) || defined(__ENQCMD__) || defined(__LWP__) || defined(__SGX__) || \
    defined(__PCONFIG__) || defined(__CMPCCXADD__) || defined(__RAOINT__) || \
    defined(__FMA__) || defined(__FMA4__) || defined(__XOP__) || defined(__F16C__) || \
    defined(__AVX__) || defined(__AVX2__) || defined(__AVXVNNI__) || defined(__AVXIFMA__) || \
    defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) || \
    defined(__GFNI__) || defined(__EVEX256__) || defined(__EVEX512__) || \
    defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX512BW__) || \
    defined(__AVX512DQ__) || defined(__AVX512CD__) || defined(__AVX512ER__) || \
    defined(__AVX512PF__) || defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || \
    defined(__AVX512IFMA__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || \
    defined(__AVX512VNNI__) || defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || \
    defined(__AVX512BF16__) || defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) || \
    defined(__AVX10_1__) || defined(__AVX10_1_512__) || defined(__AVX10_2__) || \
    defined(__AVX10_2_512__) || defined(__AMX_TILE__) || defined(__AMX_INT8__) || \
    defined(__AMX_BF16__) || defined(__AMX_FP16__) || defined(__AMX_FP8__) || \
    defined(__AMX_COMPLEX__) || defined(__AMX_AVX512__) || defined(__AMX_MOVRS__) || \
    defined(__AMX_TF32__) || defined(__AMX_TRANSPOSE__) || defined(__APX_F__) || \
    defined(__EGPR__) || defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) || \
    defined(__CCMP__) || defined(__NF__) || defined(__ZU__)
# error "fountain_encoder.cpp must be compiled strictly with baseline ISA flags"
#endif
#endif

#include "cheetah_rateless/fountain.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/tower.hpp"
#include "internal/core/thresholds.hpp"
#include "internal/kernels/kernels.hpp"
#include "poly/poly_trees.hpp"

namespace serval {

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace detail {

constexpr uint32_t kEncDiagRebaseC0 = 0u;
constexpr uint32_t kEncDiagRebaseDirect = 1u;
constexpr uint32_t kEncDiagWfRestore = 2u;
constexpr uint32_t kEncDiagWfRetwiddle = 3u;
constexpr uint32_t kEncDiagQuotKOuter = 4u;
constexpr uint32_t kEncDiagQuotMOuter = 5u;
constexpr uint32_t kEncDiagMinimalTiled = 6u;
constexpr uint32_t kEncDiagDfsRadix8 = 7u;
constexpr uint32_t kEncDiagDfsFrontierFft = 8u;
constexpr uint32_t kEncDiagIncActivateFused = 9u;
constexpr uint32_t kEncDiagIncActivateCanon = 10u;
constexpr uint32_t kEncDiagIncActivateDfs = 11u;
constexpr uint32_t kEncDiagCount = 12u;

static std::atomic<bool> g_fountain_enc_diag_enabled{false};
static std::atomic<uint64_t> g_fountain_enc_diag_counters[kEncDiagCount]{};

inline void enc_diag_inc(uint32_t id) noexcept {
    if (g_fountain_enc_diag_enabled.load(std::memory_order_relaxed) && id < kEncDiagCount) {
        g_fountain_enc_diag_counters[id].fetch_add(1u, std::memory_order_relaxed);
    }
}

void fountain_enc_diag_set_enabled(bool enabled) noexcept {
    g_fountain_enc_diag_enabled.store(enabled, std::memory_order_relaxed);
}

void fountain_enc_diag_reset() noexcept {
    for (uint32_t i = 0u; i < kEncDiagCount; ++i) {
        g_fountain_enc_diag_counters[i].store(0u, std::memory_order_relaxed);
    }
}

uint64_t fountain_enc_diag_get(uint32_t id) noexcept {
    return (id < kEncDiagCount) ? g_fountain_enc_diag_counters[id].load(std::memory_order_relaxed)
                                : uint64_t{0u};
}

}  // namespace detail
#define SERVAL_ENC_DIAG_INC(id) ::serval::detail::enc_diag_inc(::serval::detail::id)
#else
#define SERVAL_ENC_DIAG_INC(id) ((void)0)
#endif

namespace {

// Baseline-ISA equivalent of tower.hpp::lch_twiddle_idx (zero `tzcnt`/`rep bsfl` emissions
// under both GCC and Clang baseline x86-64 builds).
[[nodiscard]] constexpr uint32_t lch_twiddle_idx_baseline(uint32_t st,
                                                          uint32_t blk_idx) noexcept {
    if (st >= kMaxTowerDim - 1u) {
        return 0u;
    }
    uint32_t acc = 0u;
    uint32_t bits = blk_idx >> (st + 1u);
    uint32_t col = st + 1u;
    while (bits != 0u && col < kMaxTowerDim) {
        if ((bits & 1u) != 0u) {
            acc ^= kTowerLchTables.s_basis[st][col];
        }
        bits >>= 1u;
        ++col;
    }
    return acc;
}

static_assert([]() constexpr noexcept {
    for (uint32_t st = 0u; st < 24u; ++st) {
        for (uint32_t m : {uint32_t{0u}, uint32_t{1u}, uint32_t{5u}, uint32_t{0xA5A5u},
                           uint32_t{0xFFFFFFu}}) {
            const uint32_t blk_idx = m << (st + 1u);
            if (lch_twiddle_idx_baseline(st, blk_idx) != lch_twiddle_idx(st, blk_idx)) {
                return false;
            }
        }
    }
    return true;
}(), "lch_twiddle_idx_baseline mismatch");

// Exact remaining capacity of `ws` after aligning the current bump pointer up to `alignment`
// (matches Workspace::alloc_bytes padding arithmetic byte-for-byte for atomic admission checks).
[[nodiscard]] inline size_t workspace_aligned_remaining(const Workspace& ws,
                                                        size_t alignment) noexcept {
    if (ws.data() == nullptr || alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        return 0u;
    }
    const size_t rem = ws.remaining();
    const uintptr_t cur_addr = reinterpret_cast<uintptr_t>(ws.data()) + ws.used();
    const uintptr_t mask = static_cast<uintptr_t>(alignment - size_t{1u});
    if (cur_addr > std::numeric_limits<uintptr_t>::max() - mask) {
        return 0u;
    }
    const uintptr_t aligned_addr = (cur_addr + mask) & ~mask;
    const size_t pad = static_cast<size_t>(aligned_addr - cur_addr);
    return (rem > pad) ? (rem - pad) : size_t{0u};
}

[[nodiscard]] inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] inline bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] inline uint32_t compute_emit_cache_rows(uint32_t domain_t,
                                                      const FountainConfig& cfg) noexcept {
    if (cfg.single_emit_cache_rows == 0u || domain_t < 64u) {
        return 0u;
    }
    uint32_t c = uint32_t{1u} << floor_log2(cfg.single_emit_cache_rows);
    const uint32_t cap = std::min<uint32_t>(domain_t >> 2u, 256u);
    if (c > cap) {
        c = (cap == 0u) ? 0u : (uint32_t{1u} << floor_log2(cap));
    }
    return c;
}

[[nodiscard]] inline size_t work_bytes_for_isa(const KernelTable& kt,
                                               size_t plane_bytes,
                                               size_t simd_bytes,
                                               size_t row_stride) noexcept {
    if (kt.isa == IsaLevel::Scalar) {
        return plane_bytes;
    }
    if (kt.isa == IsaLevel::Avx512 || kt.isa == IsaLevel::Avx512Gfni) {
        const size_t w64 = align_up(plane_bytes, kCacheLineBytes);
        return (w64 >= plane_bytes && w64 <= row_stride) ? w64 : row_stride;
    }
    return simd_bytes;
}

// L2-pinned compact column-slab width targeting <= 768 KiB per active transform
// (fits inside Zen 5's 1 MiB private L2 without spilling dirty lines to shared L3).
// For moderate domains (`domain_t * planes <= 16384`, <= 3 MiB scratch, e.g. K=4096),
// floor at 192B (3 ZMMs / 6 YMMs) to avoid 1-ZMM inner-loop overhead, while keeping
// large K (e.g. K=131,072 -> 32 MiB < 40 MiB) at 64B.
// Always a 64B cache-line multiple in [64, min(row_stride, 512)].
[[nodiscard]] inline size_t choose_emit_slab_bytes(uint32_t domain_t,
                                                   uint32_t planes,
                                                   size_t row_stride) noexcept {
    constexpr size_t kEmitL2Target = size_t{768u} * 1024u;
    constexpr size_t kMinEmitSlab = kCacheLineBytes;
    constexpr size_t kMidMinEmitSlab = size_t{192u};
    constexpr size_t kMaxEmitSlab = size_t{512u};
    const size_t cap = std::min<size_t>(row_stride, kMaxEmitSlab) &
                       ~(kCacheLineBytes - size_t{1u});
    if (cap <= kMinEmitSlab) {
        return kMinEmitSlab;
    }
    const uint64_t denom =
        static_cast<uint64_t>(std::max<uint32_t>(1u, domain_t)) *
        static_cast<uint64_t>(std::max<uint32_t>(1u, planes));
    const size_t min_slab = (denom <= uint64_t{16384u})
                                ? std::min<size_t>(cap, kMidMinEmitSlab)
                                : kMinEmitSlab;
    const uint64_t raw = kEmitL2Target / denom;
    size_t w = (raw >= static_cast<uint64_t>(cap)) ? cap : static_cast<size_t>(raw);
    w &= ~(kCacheLineBytes - size_t{1u});
    if (w < min_slab) {
        w = min_slab;
    }
    return w;
}

// Transposed sparse payload evaluation thresholds & L2-pinned column-slab sizing.
// - At T == 16, the maximum possible chunk has 16 singleton blocks (per_blk_ops = 256,
//   sparse_ops = 240 -> 20*256 <= 27*240), so T == 16 can never pass `should_use_sparse_emit`.
//   Minimum reachable domain is T == 32 (32 singleton blocks: 20*1024 > 27*712).
// - Only Tier 2 (GF16, reachable strictly for T <= 2048 since 65536/T - 1 >= 16) and
//   Tier 3 (GF32) can form >= 16 repair blocks inside a single <= T chunk (Tier 1 has at
//   most 256/T - 1 <= 7 blocks for T >= 32).
constexpr uint32_t kMinSparseEmitDomainT = 32u;
constexpr uint32_t kMinSparseEmitBlocks = 16u;
constexpr uint32_t kMaxSparseEmitTier16DomainT = 2048u;

// Choose L2-pinned column-slab width for transposed sparse payload evaluation.
// For single-threaded high-density scattered sets (`k_s > domain_t / 2` and `domain_t <= 65536`,
// e.g. 99% loss at K=1024..65536), floor at 192 B (3 ZMMs / 6 YMMs; empirically 1.35x-1.62x
// faster than 64 B and 1.20x-1.25x faster than 352 B on Zen 5 by balancing leaf matmul setup
// against L3 working set). For multi-thread calls or sparse/very-large sets (preserving
// K=131,072 count=1000 < 40 MiB and K=1024 50% L2 scratch), floor at 64 B so multiple slabs
// parallelize cleanly across cores.
[[nodiscard]] inline size_t choose_sparse_emit_slab_bytes(uint32_t domain_t,
                                                          uint32_t k_s,
                                                          uint32_t planes,
                                                          size_t plane_bytes,
                                                          size_t target_threads) noexcept {
    constexpr size_t kSparseL2Target = size_t{768u} * 1024u;
    constexpr size_t kMinSlab = kCacheLineBytes;
    constexpr size_t kHighDens1TSlab = size_t{192u};
    constexpr size_t kMaxSlab = size_t{512u};
    const size_t aligned_l = align_up(plane_bytes, kCacheLineBytes);
    const size_t cap_raw = (aligned_l >= plane_bytes) ? aligned_l : plane_bytes;
    const size_t cap = std::min<size_t>(cap_raw, kMaxSlab) & ~(kCacheLineBytes - size_t{1u});
    if (cap <= kMinSlab) {
        return kMinSlab;
    }
    const bool use_192_floor =
        (target_threads <= size_t{1u}) && (domain_t <= uint32_t{65536u}) &&
        (k_s > (domain_t >> 1u));
    const size_t min_slab = use_192_floor ? std::min<size_t>(cap, kHighDens1TSlab) : kMinSlab;
    const uint64_t s0 = (k_s <= 1u) ? uint64_t{0u} : static_cast<uint64_t>(next_pow2(k_s));
    const uint64_t rows = static_cast<uint64_t>(std::max<uint32_t>(1u, domain_t)) +
                          uint64_t{2u} * s0;
    const uint64_t denom = rows * static_cast<uint64_t>(std::max<uint32_t>(1u, planes));
    const uint64_t raw = (denom > 0u) ? (kSparseL2Target / denom) : static_cast<uint64_t>(cap);
    size_t w = (raw >= static_cast<uint64_t>(cap)) ? cap : static_cast<size_t>(raw);
    w &= ~(kCacheLineBytes - size_t{1u});
    if (w < min_slab) {
        w = min_slab;
    }
    return w;
}

inline void zero_small_tail(uint8_t* dst, size_t n) noexcept {
    if (n == 0u) {
        return;
    }
    if (n <= 64u) {
        size_t off = 0u;
        constexpr uint64_t kZero = 0u;
        while (off + 8u <= n) {
            std::memcpy(dst + off, &kZero, 8u);
            off += 8u;
        }
        while (off < n) {
            dst[off++] = 0u;
        }
        return;
    }
    std::memset(dst, 0, n);
}

// Unpack [sb, unpack_end) of `planes` contiguous quarter-planes (q0 .. q0 + planes - 1)
// for source packets [0, k) directly into plane_[q0 .. q0 + planes - 1], zero-padding any
// bytes past valid payload bounds up to `unpack_end` without per-row libc memset calls.
inline void unpack_group_slab(const uint8_t* const* src_ptrs,
                              uint32_t k,
                              size_t packet_bytes,
                              size_t plane_bytes,
                              size_t row_stride,
                              uint8_t* const plane[4],
                              uint32_t q0,
                              uint32_t planes,
                              size_t sb,
                              size_t unpack_end) noexcept {
    const size_t span = unpack_end - sb;
    size_t src_off[4]{};
    size_t copy_len[4]{};
    size_t zero_len[4]{};
    uint8_t* dst_base[4]{};
    for (uint32_t p = 0u; p < planes; ++p) {
        const uint32_t q = q0 + p;
        const size_t q_off = static_cast<size_t>(q) * plane_bytes;
        const size_t q_valid =
            (packet_bytes > q_off) ? std::min<size_t>(plane_bytes, packet_bytes - q_off) : size_t{0u};
        const size_t clen = (q_valid > sb) ? std::min<size_t>(span, q_valid - sb) : size_t{0u};
        src_off[p] = q_off + sb;
        copy_len[p] = clen;
        zero_len[p] = span - clen;
        dst_base[p] = plane[q] + sb;
    }

    if (k == 0u) {
        return;
    }

    if (planes == 2u) {
        const size_t so0 = src_off[0], cl0 = copy_len[0], zl0 = zero_len[0];
        const size_t so1 = src_off[1], cl1 = copy_len[1], zl1 = zero_len[1];
        uint8_t* const base0 = dst_base[0];
        uint8_t* const base1 = dst_base[1];
        for (uint32_t i = 0u; i < k; ++i) {
            const size_t row_off = static_cast<size_t>(i) * row_stride;
            uint8_t* const d0 = base0 + row_off;
            uint8_t* const d1 = base1 + row_off;
            const uint8_t* const s = src_ptrs[i];
            if (cl0 > 0u) std::memcpy(d0, s + so0, cl0);
            if (zl0 > 0u) zero_small_tail(d0 + cl0, zl0);
            if (cl1 > 0u) std::memcpy(d1, s + so1, cl1);
            if (zl1 > 0u) zero_small_tail(d1 + cl1, zl1);
        }
        return;
    }

    if (planes == 1u) {
        const size_t so0 = src_off[0], cl0 = copy_len[0], zl0 = zero_len[0];
        uint8_t* const base0 = dst_base[0];
        for (uint32_t i = 0u; i < k; ++i) {
            uint8_t* const d0 = base0 + static_cast<size_t>(i) * row_stride;
            if (cl0 > 0u) std::memcpy(d0, src_ptrs[i] + so0, cl0);
            if (zl0 > 0u) zero_small_tail(d0 + cl0, zl0);
        }
        return;
    }

    // planes == 4u (Tier 3)
    uint8_t* const base0 = dst_base[0];
    uint8_t* const base1 = dst_base[1];
    uint8_t* const base2 = dst_base[2];
    uint8_t* const base3 = dst_base[3];
    for (uint32_t i = 0u; i < k; ++i) {
        const size_t row_off = static_cast<size_t>(i) * row_stride;
        uint8_t* const d0 = base0 + row_off;
        uint8_t* const d1 = base1 + row_off;
        uint8_t* const d2 = base2 + row_off;
        uint8_t* const d3 = base3 + row_off;
        const uint8_t* const s = src_ptrs[i];
        if (copy_len[0] > 0u) std::memcpy(d0, s + src_off[0], copy_len[0]);
        if (zero_len[0] > 0u) zero_small_tail(d0 + copy_len[0], zero_len[0]);
        if (copy_len[1] > 0u) std::memcpy(d1, s + src_off[1], copy_len[1]);
        if (zero_len[1] > 0u) zero_small_tail(d1 + copy_len[1], zero_len[1]);
        if (copy_len[2] > 0u) std::memcpy(d2, s + src_off[2], copy_len[2]);
        if (zero_len[2] > 0u) zero_small_tail(d2 + copy_len[2], zero_len[2]);
        if (copy_len[3] > 0u) std::memcpy(d3, s + src_off[3], copy_len[3]);
        if (zero_len[3] > 0u) zero_small_tail(d3 + copy_len[3], zero_len[3]);
    }
}

[[nodiscard]] inline Tier max_tier(Tier a, Tier b) noexcept {
    return (static_cast<uint8_t>(a) >= static_cast<uint8_t>(b)) ? a : b;
}

[[nodiscard]] inline uint32_t tier_group_count(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return 4u;
        case Tier::Tier16: return 2u;
        case Tier::Tier32: return 1u;
    }
    return 1u;
}

[[nodiscard]] inline bool valid_parallel_min_slab_bytes(size_t slab_bytes) noexcept {
    return slab_bytes <= (std::numeric_limits<size_t>::max() - (kCacheLineBytes - 1u));
}

[[nodiscard]] inline size_t effective_min_slab_bytes(const FountainConfig& cfg) noexcept {
    if (cfg.parallel_min_slab_bytes <= kCacheLineBytes) {
        return kCacheLineBytes;
    }
    if (!valid_parallel_min_slab_bytes(cfg.parallel_min_slab_bytes)) {
        return std::numeric_limits<size_t>::max() & ~(kCacheLineBytes - 1u);
    }
    return align_up(cfg.parallel_min_slab_bytes, kCacheLineBytes);
}

[[nodiscard]] inline size_t ceil_div_size(size_t n, size_t d) noexcept {
    return (n / d) + ((n % d) != 0u ? size_t{1u} : size_t{0u});
}

// Overflow-free whole-unit parallel chunk count honoring `min_slab` for EVERY worker
// (including the smallest `floor(num_units / chunks)` assignment).
[[nodiscard]] inline size_t row_parallel_chunks(uint32_t eff_t,
                                                size_t num_units,
                                                size_t unit_bytes,
                                                size_t min_slab) noexcept {
    if (eff_t <= 1u || num_units < size_t{2u} || unit_bytes == 0u) {
        return size_t{1u};
    }
    const size_t min_units =
        (min_slab == 0u) ? size_t{1u} : ceil_div_size(min_slab, unit_bytes);
    if (min_units == 0u || min_units > num_units) {
        return size_t{1u};
    }
    const size_t max_chunks = num_units / min_units;
    if (max_chunks < size_t{2u}) {
        return size_t{1u};
    }
    return std::min<size_t>(static_cast<size_t>(eff_t), max_chunks);
}

[[nodiscard]] inline uint64_t checked_footprint_u64(uint32_t rows, size_t packet_bytes) noexcept {
    const uint64_t r64 = static_cast<uint64_t>(rows);
    const uint64_t s64 = static_cast<uint64_t>(packet_bytes);
    if (r64 == 0u || s64 == 0u) {
        return 0u;
    }
    if (s64 > std::numeric_limits<uint64_t>::max() / r64) {
        return std::numeric_limits<uint64_t>::max();
    }
    return r64 * s64;
}

// Footprint-aware Exp 6 Threadripper CCD thread cap.
// Respects explicit caller overrides (cfg.max_parallel_threads, lowered cfg.parallel_min_work_bytes).
[[nodiscard]] inline uint32_t effective_parallel_threads(const ParallelForFn& parallel_for,
                                                         const FountainConfig& cfg,
                                                         uint64_t footprint_bytes,
                                                         bool zero_barrier_slabs) noexcept {
    if (!parallel_for.enabled() || footprint_bytes < static_cast<uint64_t>(cfg.parallel_min_work_bytes)) {
        return 1u;
    }
    if (cfg.max_parallel_threads != 0u) {
        return std::min<uint32_t>(parallel_for.num_threads, cfg.max_parallel_threads);
    }
    if (footprint_bytes < static_cast<uint64_t>(thresholds::kCcdThresholds.min_bytes_for_parallel)) {
        // Caller explicitly lowered parallel_min_work_bytes below 256 KiB -> keep within 1 CCD.
        return std::min<uint32_t>(parallel_for.num_threads, thresholds::kCcdThresholds.cores_per_ccd);
    }
    return thresholds::ccd_thread_cap(footprint_bytes, parallel_for.num_threads, zero_barrier_slabs);
}

// Overflow-free maximum number of 64B-aligned column slabs across `eff_plane_bytes` logical
// columns where EVERY worker processes >= `min_slab` payload bytes across `active_planes` planes.
[[nodiscard]] inline size_t max_qualifying_col_slabs(size_t eff_plane_bytes,
                                                     uint32_t active_planes,
                                                     size_t min_slab) noexcept {
    if (active_planes == 0u) {
        return size_t{0u};
    }
    const size_t num_lines = eff_plane_bytes / kCacheLineBytes;
    if (num_lines < size_t{2u}) {
        return size_t{0u};
    }
    const size_t min_cols_per_worker =
        ceil_div_size(min_slab, static_cast<size_t>(active_planes));
    const size_t min_lines_per_worker = ceil_div_size(min_cols_per_worker, kCacheLineBytes);
    if (min_lines_per_worker == 0u || min_lines_per_worker > num_lines) {
        return size_t{0u};
    }
    return num_lines / min_lines_per_worker;
}

struct GroupColParPlan {
    size_t slabs_per_grp = 1u;
    size_t workers = 1u;
    size_t num_lines = 1u;
};

// Overflow-free (plane-group x 64B-aligned column slab) planner enforcing
// `min_slab = effective_min_slab_bytes(cfg)` for EVERY worker across `groups` plane groups
// (`active_planes = 4 / groups` planes per group, `plane_bytes` logical columns per plane).
// Returns `workers <= 1` when fewer than 2 qualifying assignments fit (caller runs serially).
[[nodiscard]] inline GroupColParPlan plan_group_col_parallel(uint32_t groups,
                                                             uint32_t active_planes,
                                                             size_t plane_bytes,
                                                             uint32_t eff_threads,
                                                             size_t min_slab) noexcept {
    GroupColParPlan out{};
    if (eff_threads <= 1u || groups == 0u || active_planes == 0u || plane_bytes == 0u) {
        return out;
    }
    const size_t min_cols = ceil_div_size(min_slab, static_cast<size_t>(active_planes));
    if (plane_bytes < min_cols) {
        size_t group_bytes = 0u;
        if (!checked_mul_size(static_cast<size_t>(active_planes), plane_bytes, group_bytes) ||
            group_bytes == 0u) {
            return out;
        }
        const size_t min_grps = ceil_div_size(min_slab, group_bytes);
        const size_t max_grp_workers = static_cast<size_t>(groups) / min_grps;
        if (max_grp_workers < size_t{2u}) {
            return out;
        }
        out.slabs_per_grp = size_t{1u};
        out.workers = std::min<size_t>(static_cast<size_t>(eff_threads), max_grp_workers);
        out.num_lines = std::max<size_t>(size_t{1u}, plane_bytes / kCacheLineBytes);
        return out;
    }

    const size_t num_lines = plane_bytes / kCacheLineBytes;
    const size_t max_slabs = std::max<size_t>(
        size_t{1u}, max_qualifying_col_slabs(plane_bytes, active_planes, min_slab));
    const size_t desired_slabs =
        ceil_div_size(static_cast<size_t>(eff_threads), static_cast<size_t>(groups));
    const size_t slabs_per_grp = std::min<size_t>(max_slabs, desired_slabs);
    const size_t total_tasks = static_cast<size_t>(groups) * slabs_per_grp;
    if (total_tasks < size_t{2u}) {
        return out;
    }
    out.slabs_per_grp = slabs_per_grp;
    out.workers = std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
    out.num_lines = std::max<size_t>(size_t{1u}, num_lines);
    return out;
}

// Dispatch an embarrassingly parallel transform over (group_idx, [byte_begin, byte_end))
// strictly split along 64-byte cache-line boundaries with Exp-6 CCD thread capping and
// strict `effective_min_slab_bytes(cfg)` per-worker enforcement across all plane groups.
template <typename Fn>
inline void parallel_for_plane_slabs(const ParallelForFn& parallel_for,
                                     const FountainConfig& cfg,
                                     uint32_t groups,
                                     uint32_t rows,
                                     size_t packet_bytes,
                                     size_t work_bytes,
                                     Fn&& fn) noexcept {
    if (work_bytes == 0u || groups == 0u) {
        return;
    }

    const uint64_t footprint = checked_footprint_u64(rows, packet_bytes);
    const uint32_t eff_threads = effective_parallel_threads(parallel_for, cfg, footprint, true);
    if (eff_threads <= 1u) {
        for (uint32_t g = 0u; g < groups; ++g) {
            fn(g, size_t{0u}, work_bytes);
        }
        return;
    }

    const thresholds::ParallelPlan plan =
        thresholds::choose_parallel_plan(rows, packet_bytes, eff_threads);
    size_t min_slab = effective_min_slab_bytes(cfg);
    if (plan.mode == thresholds::ParallelPartitionMode::ColumnSlab512 &&
        cfg.parallel_min_slab_bytes == thresholds::kCcdThresholds.preferred_slab_bytes) {
        min_slab = plan.slab_bytes;
    }

    const uint32_t active_planes =
        (groups <= 4u && (4u % groups) == 0u) ? (4u / groups) : 1u;
    const size_t logical_plane_bytes =
        std::min<size_t>(work_bytes, quarter_plane_bytes(packet_bytes));
    const GroupColParPlan par =
        plan_group_col_parallel(groups, active_planes, logical_plane_bytes, eff_threads, min_slab);
    if (par.workers <= size_t{1u}) {
        for (uint32_t g = 0u; g < groups; ++g) {
            fn(g, size_t{0u}, work_bytes);
        }
        return;
    }

    const size_t total_tasks = static_cast<size_t>(groups) * par.slabs_per_grp;
    const size_t lines_q = par.num_lines / par.slabs_per_grp;
    const size_t lines_r = par.num_lines % par.slabs_per_grp;
    const size_t task_q = total_tasks / par.workers;
    const size_t task_r = total_tasks % par.workers;

    parallel_for.run(size_t{0u}, par.workers, [&](size_t c_begin, size_t c_end) noexcept {
        for (size_t c = c_begin; c < c_end; ++c) {
            const size_t t_begin = c * task_q + std::min<size_t>(c, task_r);
            const size_t t_end = (c + 1u) * task_q + std::min<size_t>(c + 1u, task_r);
            for (size_t t = t_begin; t < t_end; ++t) {
                const uint32_t g = static_cast<uint32_t>(t / par.slabs_per_grp);
                const size_t s = t % par.slabs_per_grp;
                const size_t line_begin = s * lines_q + std::min<size_t>(s, lines_r);
                const size_t line_end = (s + 1u) * lines_q + std::min<size_t>(s + 1u, lines_r);
                const size_t b_begin = line_begin * kCacheLineBytes;
                const size_t b_end =
                    (s + 1u == par.slabs_per_grp) ? work_bytes : (line_end * kCacheLineBytes);
                if (b_begin < b_end) {
                    fn(g, b_begin, b_end);
                }
            }
        }
    });
}

// ============================================================================
// Optimal Aligned Sub-Coset Planner for emit_repair_batch
// ============================================================================

struct CosetTask {
    uint32_t blk = 0u;
    uint32_t sub_log_n = 0u;
    uint32_t sub_offset = 0u;
    uint32_t want_begin = 0u;
    uint32_t want_end = 0u;
    uint32_t out_base_idx = 0u;
};

[[nodiscard]] inline uint64_t subcoset_cost(uint32_t domain_t, uint32_t sub_log_n) noexcept {
    const uint64_t sub_n = uint64_t{1u} << sub_log_n;
    return (static_cast<uint64_t>(domain_t) - sub_n) +
           ((static_cast<uint64_t>(sub_log_n) * sub_n) >> 1u);
}

[[nodiscard]] inline uint32_t enclosing_dyadic_log(uint32_t lo, uint32_t hi) noexcept {
    const uint32_t diff = lo ^ (hi - 1u);
    return (diff == 0u) ? 0u : (32u - static_cast<uint32_t>(std::countl_zero(diff)));
}

[[nodiscard]] uint64_t optimal_plan_cost(uint32_t domain_t,
                                         uint32_t log_t,
                                         uint32_t lo,
                                         uint32_t hi,
                                         bool allow_full_block) noexcept {
    const uint32_t b = enclosing_dyadic_log(lo, hi);
    const uint32_t sz = uint32_t{1u} << b;
    const uint32_t base = lo & ~(sz - 1u);
    const bool single_allowed = (b < log_t) || allow_full_block;
    if (b == 0u || (lo == base && hi == base + sz && single_allowed)) {
        return subcoset_cost(domain_t, b);
    }
    const uint32_t mid = base + (sz >> 1u);
    const uint64_t split_cost =
        optimal_plan_cost(domain_t, log_t, lo, mid, allow_full_block) +
        optimal_plan_cost(domain_t, log_t, mid, hi, allow_full_block);
    if (!single_allowed) {
        return split_cost;
    }
    const uint64_t single_cost = subcoset_cost(domain_t, b);
    return (single_cost <= split_cost) ? single_cost : split_cost;
}

template <typename EmitFn>
void plan_block_interval(uint32_t blk,
                         uint32_t domain_t,
                         uint32_t log_t,
                         uint32_t lo,
                         uint32_t hi,
                         uint32_t out_base_idx,
                         bool allow_full_block,
                         EmitFn&& emit_task) noexcept {
    const uint32_t b = enclosing_dyadic_log(lo, hi);
    const uint32_t sz = uint32_t{1u} << b;
    const uint32_t base = lo & ~(sz - 1u);
    const bool single_allowed = (b < log_t) || allow_full_block;

    if (b == 0u || (lo == base && hi == base + sz && single_allowed)) {
        emit_task(CosetTask{blk, b, base, lo, hi, out_base_idx});
        return;
    }

    const uint32_t mid = base + (sz >> 1u);
    const uint64_t split_cost =
        optimal_plan_cost(domain_t, log_t, lo, mid, allow_full_block) +
        optimal_plan_cost(domain_t, log_t, mid, hi, allow_full_block);

    if (single_allowed && subcoset_cost(domain_t, b) <= split_cost) {
        emit_task(CosetTask{blk, b, base, lo, hi, out_base_idx});
        return;
    }

    plan_block_interval(blk, domain_t, log_t, lo, mid, out_base_idx, allow_full_block, emit_task);
    plan_block_interval(blk, domain_t, log_t, mid, hi, out_base_idx + (mid - lo),
                        allow_full_block, emit_task);
}

// Execute a single subcoset evaluation of novel-basis polynomial `src_p[0..3]`
// into `dst_p[0..3]` (capacity >= (sub_log_n == log_t ? domain_t : domain_t / 2) rows).
inline void eval_subcoset_planes(const KernelTable& kt,
                                 const FountainConfig& cfg,
                                 const uint8_t* const src_p[4],
                                 uint8_t* const dst_p[4],
                                 size_t row_stride,
                                 size_t packet_bytes,
                                 size_t work_bytes,
                                 uint32_t domain_t,
                                 uint32_t log_t,
                                 Tier base_tier,
                                 uint32_t blk,
                                 uint32_t sub_log_n,
                                 uint32_t sub_offset,
                                 const ParallelForFn& parallel_for) noexcept {
    if (log_t == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(dst_p[q], src_p[q], work_bytes);
        }
        return;
    }

    const uint32_t blk_coord = blk << log_t;
    const Tier eval_tier = max_tier(base_tier, tier_for_coord(blk_coord));
    const uint32_t groups = tier_group_count(eval_tier);

    if (eval_tier == Tier::Tier8) {
        const uint8_t shift8 = omega8(static_cast<uint8_t>(blk_coord));
        parallel_for_plane_slabs(
            parallel_for, cfg, groups, domain_t, packet_bytes, work_bytes,
            [&](uint32_t q, size_t b_begin, size_t b_end) noexcept {
                kt.fft_subcoset_gf8(dst_p[q], row_stride, src_p[q], row_stride,
                                    log_t, sub_log_n, sub_offset, shift8, b_begin, b_end);
            });
    } else if (eval_tier == Tier::Tier16) {
        const uint16_t shift16 = omega16(static_cast<uint16_t>(blk_coord));
        parallel_for_plane_slabs(
            parallel_for, cfg, groups, domain_t, packet_bytes, work_bytes,
            [&](uint32_t pair, size_t b_begin, size_t b_end) noexcept {
                const uint32_t q0 = pair * 2u;
                const PlaneSlab dst_slab = make_slab2(dst_p[q0], dst_p[q0 + 1u], row_stride);
                const ConstPlaneSlab src_slab =
                    make_const_slab2(src_p[q0], src_p[q0 + 1u], row_stride);
                kt.fft_subcoset_gf16(dst_slab, src_slab, log_t, sub_log_n, sub_offset,
                                     shift16, b_begin, b_end);
            });
    } else {
        const uint32_t shift32 = omega32(blk_coord);
        parallel_for_plane_slabs(
            parallel_for, cfg, groups, domain_t, packet_bytes, work_bytes,
            [&](uint32_t /*g*/, size_t b_begin, size_t b_end) noexcept {
                const PlaneSlab dst_slab =
                    make_slab4(dst_p[0], dst_p[1], dst_p[2], dst_p[3], row_stride);
                const ConstPlaneSlab src_slab =
                    make_const_slab4(src_p[0], src_p[1], src_p[2], src_p[3], row_stride);
                kt.fft_subcoset_gf32(dst_slab, src_slab, log_t, sub_log_n, sub_offset,
                                     shift32, b_begin, b_end);
            });
    }
}

struct GroupParPlan {
    size_t max_par_per_pg = 1u;
    size_t max_par_tasks = 1u;
    size_t full_lines = 0u;
};

// Compute parallel partitioning caps for a plane group of `pl` planes (`pg_count = 4 / pl`)
// across `plane_bytes` logical columns, enforcing `min_par_bytes` symbol bytes per worker:
//   - If a whole plane group's shortest valid wire span (`eff_cols * pl` bytes) is smaller
//     than `min_par_bytes`, suppresses independent plane-group dispatch (`max_par_tasks = 1`).
//   - Otherwise caps partitions per plane group at
//     `min(ceil(plane_bytes / w_slab), max(1, full_lines / min_par_lines))` so every parallel
//     partition owns >= `min_par_bytes` bytes per row on strict 64B-aligned interior column
//     cuts while remaining <= the estimator's `compute_group_par_plan(S, L, pl, w, 64)` bound.
[[nodiscard]] inline GroupParPlan compute_group_par_plan(size_t packet_bytes,
                                                         size_t plane_bytes,
                                                         uint32_t pl,
                                                         size_t w_slab,
                                                         size_t min_par_bytes) noexcept {
    GroupParPlan out{};
    const uint32_t pg_count = 4u / pl;
    const size_t min_par_cols = ceil_div_size(min_par_bytes, static_cast<size_t>(pl));
    const size_t eff_cols =
        (pl == 1u)
            ? ((packet_bytes > size_t{3u} * plane_bytes)
                   ? (packet_bytes - size_t{3u} * plane_bytes)
                   : size_t{0u})
            : plane_bytes;
    if (eff_cols < min_par_cols) {
        return out;
    }
    const size_t num_slabs = std::max<size_t>(size_t{1u}, ceil_div_size(plane_bytes, w_slab));
    const size_t min_par_lines = ceil_div_size(min_par_cols, kCacheLineBytes);
    out.full_lines = eff_cols / kCacheLineBytes;
    out.max_par_per_pg = std::min<size_t>(
        num_slabs, std::max<size_t>(size_t{1u}, out.full_lines / min_par_lines));
    out.max_par_tasks = static_cast<size_t>(pg_count) * out.max_par_per_pg;
    return out;
}

// Runtime function-pointer capability gates (zero `#ifdef`s): automatically detect whether
// the active ISA implements native SIMD `eval_point_gf*` / `eval_subcoset_small_gf*` (keeping
// Ssse3, Avx128, and ARM64 Neon on their native 128-bit SIMD `fft_subcoset` kernels rather
// than scalar fallback!).
[[nodiscard]] inline bool isa_has_native_eval_point(const KernelTable& kt,
                                                    Tier eval_tier) noexcept {
    if (kt.isa == IsaLevel::Scalar) {
        return true;
    }
    if (eval_tier == Tier::Tier8) {
        return kt.eval_point_gf8 != &detail::scalar_eval_point_gf8;
    }
    if (eval_tier == Tier::Tier16) {
        return kt.eval_point_gf16 != &detail::scalar_eval_point_gf16;
    }
    return kt.eval_point_gf32 != &detail::scalar_eval_point_gf32;
}

[[nodiscard]] inline bool isa_has_native_eval_subcoset_small(const KernelTable& kt,
                                                             Tier eval_tier) noexcept {
    if (kt.isa == IsaLevel::Scalar) {
        return true;
    }
    if (eval_tier == Tier::Tier8) {
        return kt.eval_subcoset_small_gf8 != &detail::scalar_eval_subcoset_small_gf8;
    }
    if (eval_tier == Tier::Tier16) {
        return kt.eval_subcoset_small_gf16 != &detail::scalar_eval_subcoset_small_gf16;
    }
    return kt.eval_subcoset_small_gf32 != &detail::scalar_eval_subcoset_small_gf32;
}

// Measured 7-ISA + ARM64-portable crossover for 1T single-point Track W-1 (Cand 1b+1d) vs
// legacy `fft_subcoset` (zero regressions across Avx512Gfni, Avx512, Avx2Gfni, Avx2, Avx128,
// Ssse3, Scalar, and Neon).
[[nodiscard]] inline bool use_w1_eval_point_1t(const KernelTable& kt,
                                               Tier eval_tier,
                                               uint32_t domain_t,
                                               bool is_short,
                                               size_t plane_bytes,
                                               uint32_t coord) noexcept {
    if (!isa_has_native_eval_point(kt, eval_tier)) {
        return false;
    }
    if (kt.isa == IsaLevel::Avx512Gfni || kt.isa == IsaLevel::Avx2Gfni) {
        return true;
    }
    if (plane_bytes >= size_t{1024u}) {
        return true;
    }
    if (kt.isa == IsaLevel::Avx512) {
        return is_short;
    }
    if (kt.isa == IsaLevel::Avx2) {
        if (is_short) {
            return (eval_tier == Tier::Tier32) || (domain_t >= uint32_t{4096u});
        }
        return (eval_tier == Tier::Tier16) && (domain_t >= uint32_t{16384u});
    }
    if (kt.isa == IsaLevel::Scalar) {
        return is_short && ((eval_tier != Tier::Tier32) || ((coord >> 16u) >= 2u));
    }
    return true;
}

// Returns true when `eval_subcoset_p5_planes` will actually dispatch >= 2 qualifying parallel
// workers under `cfg.parallel_min_slab_bytes` (mirrors its exact `plan_group_col_parallel` gate).
[[nodiscard]] inline bool p5_planes_is_mt_active(const FountainConfig& cfg,
                                                 const ParallelForFn& parallel_for,
                                                 Tier eval_tier,
                                                 uint32_t domain_t,
                                                 bool short_active,
                                                 uint32_t short_q,
                                                 size_t packet_bytes,
                                                 size_t plane_bytes) noexcept {
    if (!parallel_for) {
        return false;
    }
    const uint32_t groups = tier_group_count(eval_tier);
    const uint32_t pl = 4u / groups;
    const uint32_t eff_rows =
        short_active ? ((domain_t >> 1u) + (uint32_t{1u} << short_q)) : domain_t;
    const uint32_t eff_threads = effective_parallel_threads(
        parallel_for, cfg, checked_footprint_u64(eff_rows, packet_bytes), true);
    if (eff_threads <= 1u) {
        return false;
    }
    const GroupColParPlan par =
        plan_group_col_parallel(groups, pl, plane_bytes, eff_threads,
                                effective_min_slab_bytes(cfg));
    return par.workers >= size_t{2u};
}

// Measured 7-ISA + ARM64-portable crossover for Cand P5 (`eval_subcoset_small_gf*`) on
// immutable `plane_[0..3]` vs legacy `eval_subcoset_planes`.
[[nodiscard]] inline bool use_w1_p5_planes(const KernelTable& kt,
                                           Tier eval_tier,
                                           uint32_t domain_t,
                                           uint32_t sub_log_n,
                                           bool short_active,
                                           size_t plane_bytes,
                                           bool mt_active) noexcept {
    if (!isa_has_native_eval_subcoset_small(kt, eval_tier)) {
        return false;
    }
    if (sub_log_n == 0u) {
        return mt_active ||
               use_w1_eval_point_1t(kt, eval_tier, domain_t, short_active, plane_bytes,
                                    (eval_tier == Tier::Tier32) ? uint32_t{0x00020000u} : domain_t);
    }
    // Wide payloads (`plane_bytes >= 1024`): legacy L2-slab `fft_subcoset_gf*` beats
    // multi-row `eval_subcoset_small_gf*` on unshortened dyadic blocks across all ISAs
    // (1T and MT), while gated `1d+P5` (`short_active`) wins on `Avx512Gfni` / `Avx512`
    // up to `domain_t <= 2048`.
    if (plane_bytes >= size_t{1024u}) {
        if (!short_active) {
            return false;
        }
        return (kt.isa == IsaLevel::Avx512Gfni || kt.isa == IsaLevel::Avx512) &&
               (domain_t <= uint32_t{2048u});
    }
    // Small/MTU payloads (`plane_bytes < 1024`):
    // - `mt_active`: zero-scratch P5 beats legacy across all native ISAs (1.11x-2.66x).
    // - `short_active` (`1d+P5`): beats legacy across native ISAs (1.28x-4.63x; T<=2048 Scalar).
    // - 1T unshortened dyadic: `fft_subcoset` wins on Avx512*/Scalar and Avx2*/K<16K;
    //   `eval_subcoset_small` wins at `domain_t >= 16384 && eval_tier != Tier8` on Avx2Gfni/Avx2.
    if (mt_active) {
        return true;
    }
    if (short_active) {
        return (kt.isa != IsaLevel::Scalar) || (domain_t <= uint32_t{2048u});
    }
    if (kt.isa == IsaLevel::Avx2Gfni || kt.isa == IsaLevel::Avx2) {
        return (domain_t >= uint32_t{16384u}) && (eval_tier != Tier::Tier8);
    }
    return false;
}

// Returns true when `eval_subcoset_p5_epoch_dual` will actually dispatch >= 2 qualifying
// parallel workers under `cfg.parallel_min_slab_bytes` (mirrors its `plan_group_col_parallel`).
[[nodiscard]] inline bool p5_epoch_dual_is_mt_active(const FountainConfig& cfg,
                                                     const ParallelForFn& parallel_for,
                                                     uint32_t epoch_rows,
                                                     size_t packet_bytes,
                                                     size_t plane_bytes) noexcept {
    if (!parallel_for) {
        return false;
    }
    const uint32_t eff_threads = effective_parallel_threads(
        parallel_for, cfg, checked_footprint_u64(epoch_rows, packet_bytes), true);
    if (eff_threads <= 1u) {
        return false;
    }
    const GroupColParPlan par =
        plan_group_col_parallel(2u, 2u, plane_bytes, eff_threads, effective_min_slab_bytes(cfg));
    return par.workers >= size_t{2u};
}

// Measured 7-ISA + ARM64-portable crossover for Cand P5 on canonical rebased `epoch_dual_`.
[[nodiscard]] inline bool use_w1_p5_epoch_dual(const KernelTable& kt,
                                               uint32_t epoch_rows,
                                               size_t plane_bytes,
                                               bool mt_active) noexcept {
    if (!isa_has_native_eval_subcoset_small(kt, Tier::Tier16)) {
        return false;
    }
    if (kt.isa == IsaLevel::Avx512Gfni || kt.isa == IsaLevel::Avx2Gfni) {
        return true;
    }
    if (mt_active || plane_bytes >= size_t{1024u}) {
        return true;
    }
    if (kt.isa == IsaLevel::Avx2 || kt.isa == IsaLevel::Avx512) {
        return epoch_rows >= uint32_t{16384u};
    }
    if (kt.isa == IsaLevel::Scalar) {
        return false;
    }
    return true;
}

[[nodiscard]] inline size_t tile_work_bytes_for_isa(const KernelTable& kt,
                                                    size_t len,
                                                    size_t tile_stride) noexcept;

// Compact-slab direct-to-wire evaluation of block group `grp` on plane group `plane_group_idx`
// (`q0 = plane_group_idx * planes`) and column slab `[sb, sb + len)` (`len <= w_slab`).
// Writes directly to caller `out_ptrs[uniq_first_out[...]] + q * plane_bytes + [sb, sb + len)`,
// strictly clamped to exact wire bounds (zero OOB writes even for Tier-1 odd S).
inline void emit_group_slab_direct(const KernelTable& kt,
                                   const uint8_t* const src_p[4],
                                   size_t row_stride,
                                   size_t packet_bytes,
                                   size_t plane_bytes,
                                   uint32_t domain_t,
                                   uint32_t log_t,
                                   uint32_t shortened_log_q,
                                   Tier eval_tier,
                                   uint32_t blk,
                                   const uint32_t* unique_offs,
                                   const uint32_t* uniq_first_out,
                                   uint32_t uniq_count,
                                   uint8_t* const* out_ptrs,
                                   uint32_t plane_group_idx,
                                   size_t sb,
                                   size_t w_slab,
                                   uint8_t* work_buf,
                                   uint8_t** target_ptrs,
                                   size_t sb_len = 0u) noexcept {
    const uint32_t blk_coord = blk << log_t;
    const size_t len_cap = (sb_len == 0u || sb_len > w_slab) ? w_slab : sb_len;
    const bool is_short = (log_t >= 2u) && (shortened_log_q <= log_t - 2u);
    const bool use_ep_singleton =
        (uniq_count == 1u) &&
        use_w1_eval_point_1t(kt, eval_tier, domain_t, is_short, plane_bytes,
                             blk_coord | unique_offs[0]);

    if (eval_tier == Tier::Tier8) {
        const uint32_t q = plane_group_idx;
        const size_t plane_start = static_cast<size_t>(q) * plane_bytes;
        if (plane_start >= packet_bytes || sb >= plane_bytes) {
            return;
        }
        const size_t q_wire_len = std::min<size_t>(plane_bytes, packet_bytes - plane_start);
        if (sb >= q_wire_len) {
            return;
        }
        const size_t len = std::min<size_t>(len_cap, q_wire_len - sb);
        if (uniq_count == 1u) {
            if (use_ep_singleton) {
                const uint8_t eval_pt8 = omega8(static_cast<uint8_t>(blk_coord ^ unique_offs[0]));
                kt.eval_point_gf8(out_ptrs[uniq_first_out[0]] + plane_start, src_p[q], row_stride,
                                  log_t, eval_pt8, shortened_log_q, sb, sb + len);
            } else {
                const uint8_t shift8 = omega8(static_cast<uint8_t>(blk_coord));
                const size_t q_wb = tile_work_bytes_for_isa(kt, len, w_slab);
                kt.fft_subcoset_gf8(work_buf, w_slab, src_p[q] + sb, row_stride,
                                    log_t, 0u, unique_offs[0], shift8, 0u, q_wb);
                std::memcpy(out_ptrs[uniq_first_out[0]] + plane_start + sb, work_buf, len);
            }
        } else {
            const uint8_t shift8 = omega8(static_cast<uint8_t>(blk_coord));
            const size_t base_byte_off = plane_start + sb;
            for (uint32_t u = 0u; u < uniq_count; ++u) {
                target_ptrs[u] = out_ptrs[uniq_first_out[u]] + base_byte_off;
            }
            kt.fft_targets_gf8(work_buf, w_slab, src_p[q] + sb, row_stride,
                               log_t, shift8, unique_offs, uniq_count, target_ptrs, 0u, len);
        }
        return;
    }

    if (sb >= plane_bytes) {
        return;
    }
    const size_t len = std::min<size_t>(len_cap, plane_bytes - sb);

    if (eval_tier == Tier::Tier16) {
        const uint32_t q0 = plane_group_idx * 2u;
        const size_t q0_off = static_cast<size_t>(q0) * plane_bytes;
        if (uniq_count == 1u) {
            if (use_ep_singleton) {
                const uint16_t eval_pt16 =
                    omega16(static_cast<uint16_t>(blk_coord ^ unique_offs[0]));
                uint8_t* const dst0 = out_ptrs[uniq_first_out[0]] + q0_off;
                kt.eval_point_gf16(dst0, dst0 + plane_bytes,
                                   make_const_slab2(src_p[q0], src_p[q0 + 1u], row_stride),
                                   log_t, eval_pt16, shortened_log_q, sb, sb + len);
            } else {
                const uint16_t shift16 = omega16(static_cast<uint16_t>(blk_coord));
                const size_t wb = tile_work_bytes_for_isa(kt, len, w_slab);
                const size_t half_plane_sz = static_cast<size_t>(domain_t >> 1u) * w_slab;
                const PlaneSlab ws = make_slab2(work_buf, work_buf + half_plane_sz, w_slab);
                const ConstPlaneSlab ss =
                    make_const_slab2(src_p[q0] + sb, src_p[q0 + 1u] + sb, row_stride);
                kt.fft_subcoset_gf16(ws, ss, log_t, 0u, unique_offs[0], shift16, 0u, wb);
                uint8_t* const dst0 = out_ptrs[uniq_first_out[0]] + q0_off + sb;
                std::memcpy(dst0, work_buf, len);
                std::memcpy(dst0 + plane_bytes, work_buf + half_plane_sz, len);
            }
        } else {
            const uint16_t shift16 = omega16(static_cast<uint16_t>(blk_coord));
            const ConstPlaneSlab ss =
                make_const_slab2(src_p[q0] + sb, src_p[q0 + 1u] + sb, row_stride);
            const size_t base_byte_off = q0_off + sb;
            const size_t full_plane_sz = static_cast<size_t>(domain_t) * w_slab;
            const PlaneSlab ws = make_slab2(work_buf, work_buf + full_plane_sz, w_slab);
            for (uint32_t u = 0u; u < uniq_count; ++u) {
                target_ptrs[u] = out_ptrs[uniq_first_out[u]] + base_byte_off;
            }
            // Direct-to-wire scatter: target_ptrs[u] and its strided plane offsets (+plane_bytes)
            // may be arbitrarily byte-aligned (e.g. odd S=1409 -> L=353); relies on kernels.hpp
            // §6b unaligned scatter-store contract across all ISA backends.
            const PlaneRows out_rows = make_plane_rows_strided(target_ptrs, plane_bytes);
            kt.fft_targets_gf16(ws, ss, log_t, shift16, unique_offs, uniq_count, out_rows, 0u, len);
        }
        return;
    }

    // Tier 3: GF(2^32) (4 planes)
    if (uniq_count == 1u) {
        if (use_ep_singleton) {
            const uint32_t eval_pt32 = omega32(blk_coord ^ unique_offs[0]);
            uint8_t* const base_out = out_ptrs[uniq_first_out[0]];
            uint8_t* const dst4[4] = {base_out, base_out + plane_bytes,
                                      base_out + size_t{2u} * plane_bytes,
                                      base_out + size_t{3u} * plane_bytes};
            kt.eval_point_gf32(dst4,
                               make_const_slab4(src_p[0], src_p[1], src_p[2], src_p[3], row_stride),
                               log_t, eval_pt32, shortened_log_q, sb, sb + len);
        } else {
            const uint32_t shift32 = omega32(blk_coord);
            const size_t wb = tile_work_bytes_for_isa(kt, len, w_slab);
            const size_t half_plane_sz = static_cast<size_t>(domain_t >> 1u) * w_slab;
            const PlaneSlab ws = make_slab4(work_buf,
                                            work_buf + half_plane_sz,
                                            work_buf + size_t{2u} * half_plane_sz,
                                            work_buf + size_t{3u} * half_plane_sz,
                                            w_slab);
            const ConstPlaneSlab ss = make_const_slab4(
                src_p[0] + sb, src_p[1] + sb, src_p[2] + sb, src_p[3] + sb, row_stride);
            kt.fft_subcoset_gf32(ws, ss, log_t, 0u, unique_offs[0], shift32, 0u, wb);
            uint8_t* const base_out = out_ptrs[uniq_first_out[0]] + sb;
            std::memcpy(base_out, work_buf, len);
            std::memcpy(base_out + plane_bytes, work_buf + half_plane_sz, len);
            std::memcpy(base_out + size_t{2u} * plane_bytes,
                        work_buf + size_t{2u} * half_plane_sz, len);
            std::memcpy(base_out + size_t{3u} * plane_bytes,
                        work_buf + size_t{3u} * half_plane_sz, len);
        }
    } else {
        const uint32_t shift32 = omega32(blk_coord);
        const ConstPlaneSlab ss = make_const_slab4(
            src_p[0] + sb, src_p[1] + sb, src_p[2] + sb, src_p[3] + sb, row_stride);
        const size_t full_plane_sz = static_cast<size_t>(domain_t) * w_slab;
        const PlaneSlab ws = make_slab4(work_buf,
                                        work_buf + full_plane_sz,
                                        work_buf + 2u * full_plane_sz,
                                        work_buf + 3u * full_plane_sz,
                                        w_slab);
        for (uint32_t u = 0u; u < uniq_count; ++u) {
            target_ptrs[u] = out_ptrs[uniq_first_out[u]] + sb;
        }
        const PlaneRows out_rows = make_plane_rows_strided(target_ptrs, plane_bytes);
        kt.fft_targets_gf32(ws, ss, log_t, shift32, unique_offs, uniq_count, out_rows, 0u, len);
    }
}

// Trivially default-constructible so Workspace::alloc<T> skips zero-initializing
// unused `items[]` on strictly ascending sets; every read element is explicitly assigned.
struct EmitSetReqItem {
    uint32_t blk;
    uint32_t off;
    uint32_t out_idx;
};

struct EmitSetBlockGroup {
    uint32_t blk;
    uint32_t item_begin;
    uint32_t item_end;
    uint32_t uniq_begin;
    uint32_t uniq_count;
};
static_assert(std::is_trivially_default_constructible_v<EmitSetReqItem> &&
                  std::is_trivially_default_constructible_v<EmitSetBlockGroup>,
              "EmitSet metadata structs must be trivially default-constructible");

// Non-elidable zeroing so caller pointer bit-patterns staged inside reusable Workspace
// scratch (e.g. C-heap/Go handle scratch across emit_repair_set calls) are never left
// behind by dead-store elimination.
inline void secure_zero_ptr_slots(uint8_t** ptr, size_t count) noexcept {
    if (ptr == nullptr || count == 0u) {
        return;
    }
    const size_t bytes = count * sizeof(uint8_t*);
#if defined(__GNUC__) || defined(__clang__)
    std::memset(ptr, 0, bytes);
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#else
    volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0u; i < bytes; ++i) {
        vp[i] = 0u;
    }
#endif
}

class ScopedZeroPtrSlice {
public:
    ScopedZeroPtrSlice(uint8_t** ptr, size_t count) noexcept : ptr_(ptr), count_(count) {}
    ~ScopedZeroPtrSlice() noexcept { secure_zero_ptr_slots(ptr_, count_); }
    ScopedZeroPtrSlice(const ScopedZeroPtrSlice&) = delete;
    ScopedZeroPtrSlice& operator=(const ScopedZeroPtrSlice&) = delete;

private:
    uint8_t** ptr_ = nullptr;
    size_t count_ = 0u;
};

class ScopedZeroPtrTable {
public:
    ScopedZeroPtrTable(uint8_t*** table, size_t max_slots, size_t count) noexcept
        : table_(table), max_slots_(max_slots), count_(count) {}
    ~ScopedZeroPtrTable() noexcept {
        if (table_ != nullptr && count_ > 0u) {
            for (size_t i = 0u; i < max_slots_; ++i) {
                if (table_[i] != nullptr) {
                    secure_zero_ptr_slots(table_[i], count_);
                }
            }
        }
    }
    ScopedZeroPtrTable(const ScopedZeroPtrTable&) = delete;
    ScopedZeroPtrTable& operator=(const ScopedZeroPtrTable&) = delete;

private:
    uint8_t*** table_ = nullptr;
    size_t max_slots_ = 0u;
    size_t count_ = 0u;
};

// Analytical butterfly-cost crossover deciding whether a uniform-tier chunk of
// scattered repair groups [cg_begin, cg_end) (sum(uniq_count) <= domain_t) wins
// via O(T log T + k_c log^2 k_c) transposed sparse eval vs per-block fft_targets.
[[nodiscard]] inline bool should_use_sparse_emit(Tier eval_tier,
                                                 uint32_t domain_t,
                                                 uint32_t log_t,
                                                 const EmitSetBlockGroup* groups,
                                                 uint32_t cg_begin,
                                                 uint32_t cg_end) noexcept {
    if (eval_tier == Tier::Tier8 || domain_t < kMinSparseEmitDomainT ||
        cg_end <= cg_begin || (cg_end - cg_begin) < kMinSparseEmitBlocks) {
        return false;
    }
    uint64_t per_blk_ops = 0u;
    uint32_t chunk_uniq = 0u;
    const uint64_t full_blk_ops = (static_cast<uint64_t>(domain_t) * log_t) >> 1u;
    for (uint32_t g = cg_begin; g < cg_end; ++g) {
        const uint32_t m = groups[g].uniq_count;
        chunk_uniq += m;
        if (m <= 1u) {
            per_blk_ops += domain_t;
        } else {
            const uint32_t d = ceil_log2(m);
            const uint64_t est = static_cast<uint64_t>(domain_t) +
                                 ((static_cast<uint64_t>(domain_t) * d * 7u) >> 4u);
            per_blk_ops += (est < full_blk_ops) ? est : full_blk_ops;
        }
    }
    if (chunk_uniq == 0u || chunk_uniq > domain_t) {
        return false;
    }
    const uint32_t s = (chunk_uniq <= 1u) ? 0u : ceil_log2(chunk_uniq);
    const bool elide_root =
        (chunk_uniq > poly::SparsePayloadTree<uint32_t>::kMaxLeaf) &&
        (next_pow2(chunk_uniq) == domain_t);
    const uint64_t root_ops =
        elide_root ? (full_blk_ops + domain_t)
                   : (static_cast<uint64_t>(domain_t) * log_t + full_blk_ops + domain_t);
    const uint64_t tree_ops =
        (chunk_uniq <= poly::SparsePayloadTree<uint32_t>::kMaxLeaf)
            ? (static_cast<uint64_t>(chunk_uniq) * chunk_uniq)
            : ((static_cast<uint64_t>(chunk_uniq) * s * s * 3u) >> 2u);
    const uint64_t sparse_ops = root_ops + tree_ops;
    // Require >= 1.35x modeled butterfly savings so borderline densities stay on L2 per-block.
    return (per_blk_ops * uint64_t{20u}) > (sparse_ops * uint64_t{27u});
}

[[nodiscard]] inline bool alloc_plane_scratch(Workspace& ws,
                                              size_t rows,
                                              size_t row_stride,
                                              uint8_t* out_p[4]) noexcept {
    size_t plane_sz = 0u;
    if (!checked_mul_size(rows, row_stride, plane_sz)) {
        return false;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        out_p[q] = static_cast<uint8_t*>(ws.alloc_bytes(plane_sz, kWorkspaceAlignment));
        if (out_p[q] == nullptr) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Horizon-Free Additive Epoch Rebase (Diagonal - Superset-Zeta - Diagonal)
// & Dual-Group [P0|P2] / [P1|P3] PhiLCH16 Diode Streaming Helpers
// ============================================================================

// Analytical stage-collapse gate (#695):
//   - T >= 512 (log_t >= 9): epoch rebase + PhiLCH16 always wins across all Tier-3 epochs E >= 1.
//   - T <= 256 (log_t <= 8): for d_hi <= 20 (E < 32, coord < 2M), direct PhiLCH32 already
//     collapses upper stages to GF(2^16) in 1 pass; engage epoch rebase for d_hi >= 21 (E >= 32).
[[nodiscard]] inline bool should_use_epoch_rebase(uint32_t log_t, uint32_t epoch) noexcept {
    if (epoch == 0u || log_t == 0u) {
        return false;
    }
    if (log_t >= 9u) {
        return true;
    }
    return (16u + floor_log2(epoch)) >= 21u;
}

inline void record_t3_epoch_hit(const uint8_t* epoch_dual0,
                                uint32_t log_t,
                                uint32_t epoch,
                                uint32_t& last_t3_epoch,
                                uint32_t& last_t3_hits) noexcept {
    if (epoch_dual0 != nullptr && should_use_epoch_rebase(log_t, epoch)) {
        if (epoch == last_t3_epoch) {
            if (last_t3_hits < std::numeric_limits<uint32_t>::max()) {
                ++last_t3_hits;
            }
        } else {
            last_t3_epoch = epoch;
            last_t3_hits = 1u;
        }
    }
}

inline void scale_4plane_row(const KernelTable& kt,
                             uint8_t* d0,
                             uint8_t* d1,
                             uint8_t* d2,
                             uint8_t* d3,
                             const uint8_t* s0,
                             const uint8_t* s1,
                             const uint8_t* s2,
                             const uint8_t* s3,
                             uint32_t coeff,
                             size_t nbytes) noexcept {
    if (coeff == 1u) {
        if (d0 != s0) {
            std::memcpy(d0, s0, nbytes);
            std::memcpy(d1, s1, nbytes);
            std::memcpy(d2, s2, nbytes);
            std::memcpy(d3, s3, nbytes);
        }
        return;
    }
    if ((coeff >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(coeff);
        kt.scale_gf8(d0, s0, c8, nbytes);
        kt.scale_gf8(d1, s1, c8, nbytes);
        kt.scale_gf8(d2, s2, c8, nbytes);
        kt.scale_gf8(d3, s3, c8, nbytes);
        return;
    }
    if ((coeff >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(coeff);
        kt.scale_gf16(d0, d1, s0, s1, c16, nbytes);
        kt.scale_gf16(d2, d3, s2, s3, c16, nbytes);
        return;
    }
    uint8_t* const d[4] = {d0, d1, d2, d3};
    const uint8_t* const s[4] = {s0, s1, s2, s3};
    kt.scale_gf32(d, s, coeff, nbytes);
}

// Minimal policy column-tile width for emit_repair / emit_repair_planes / emit_repair_batch.
// Always a 64B cache-line multiple <= row_stride (cap = 128 B for T >= 65536, 256 B otherwise),
// bounding Minimal scratch to 4 * T * min(row_stride, cap) bytes/worker (<= Full unconditionally;
// e.g. 16 MiB/worker at T=16384 S=65536, 32 MiB/worker at T=65536 S=65536).
[[nodiscard]] inline size_t minimal_emit_tile_bytes(uint32_t domain_t,
                                                    size_t row_stride) noexcept {
    const size_t cap = (domain_t >= uint32_t{65536u}) ? size_t{128u} : size_t{256u};
    return (row_stride <= cap) ? row_stride : cap;
}

[[nodiscard]] inline size_t tile_work_bytes_for_isa(const KernelTable& kt,
                                                    size_t len,
                                                    size_t tile_stride) noexcept {
    if (kt.isa == IsaLevel::Scalar) {
        return len;
    }
    const size_t align = (kt.isa == IsaLevel::Avx512 || kt.isa == IsaLevel::Avx512Gfni)
                             ? kCacheLineBytes
                             : kSimdAlignment;
    const size_t w = align_up(len, align);
    return (w >= len && w <= tile_stride) ? w : tile_stride;
}

inline void scale_2plane_gf16_opt(const KernelTable& kt,
                                  uint8_t* d0,
                                  uint8_t* d1,
                                  const uint8_t* s0,
                                  const uint8_t* s1,
                                  uint16_t coeff16,
                                  size_t nbytes) noexcept {
    if (coeff16 == 1u) {
        if (d0 != s0) {
            std::memcpy(d0, s0, nbytes);
            std::memcpy(d1, s1, nbytes);
        }
        return;
    }
    if ((coeff16 >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(coeff16);
        kt.scale_gf8(d0, s0, c8, nbytes);
        kt.scale_gf8(d1, s1, c8, nbytes);
        return;
    }
    kt.scale_gf16(d0, d1, s0, s1, coeff16, nbytes);
}

// Specialized GF(2^32) row fused-mul-add by v = omega32(1 << 16) = 0x00010000:
//   v * (Y0 + Y1*v) = (beta * Y1) + (Y0 ^ Y1) * v  (0.50 muls/B -> 0.25 muls/B amortized!).
inline void mul_add_v_4plane(const KernelTable& kt,
                             uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* x2,
                             uint8_t* x3,
                             const uint8_t* y0,
                             const uint8_t* y1,
                             const uint8_t* y2,
                             const uint8_t* y3,
                             size_t nbytes) noexcept {
    kt.mul_add_gf16(x0, x1, y2, y3, kTower32Beta, nbytes);
    kt.xor_buf(x2, y0, nbytes);
    kt.xor_buf(x2, y2, nbytes);
    kt.xor_buf(x3, y1, nbytes);
    kt.xor_buf(x3, y3, nbytes);
}

// Column-tiled subcoset evaluation into caller wire packets `[want_begin, want_end)` using a
// compact 4-plane scratch buffer of `tile_stride` bytes per row (`rows = T` or `T/2`).
// Strictly clamps writes to `wire_len` for odd-S Tier-1 safety.
inline void eval_subcoset_tile_to_wire(const KernelTable& kt,
                                       const uint8_t* const src_p[4],
                                       size_t src_stride,
                                       uint8_t* const tile_p[4],
                                       size_t tile_stride,
                                       size_t packet_bytes,
                                       size_t plane_bytes,
                                       uint32_t log_t,
                                       Tier base_tier,
                                       const CosetTask& task,
                                       uint8_t* const* out_ptrs,
                                       size_t sb,
                                       size_t len) noexcept {
    const uint32_t blk_coord = task.blk << log_t;
    const Tier eval_tier = max_tier(base_tier, tier_for_coord(blk_coord));
    const size_t wire_len =
        (eval_tier == Tier::Tier8) ? packet_bytes : align_up(packet_bytes, size_t{4u});
    const size_t wb = tile_work_bytes_for_isa(kt, len, tile_stride);

    if (eval_tier == Tier::Tier8) {
        const uint8_t shift8 = omega8(static_cast<uint8_t>(blk_coord));
        for (uint32_t q = 0u; q < 4u; ++q) {
            const size_t q_base = static_cast<size_t>(q) * plane_bytes + sb;
            if (q_base >= wire_len) {
                continue;
            }
            const size_t copy_n = std::min<size_t>(len, wire_len - q_base);
            const size_t q_wb = tile_work_bytes_for_isa(kt, copy_n, tile_stride);
            kt.fft_subcoset_gf8(tile_p[q], tile_stride, src_p[q] + sb, src_stride,
                                log_t, task.sub_log_n, task.sub_offset, shift8, 0u, q_wb);
        }
    } else if (eval_tier == Tier::Tier16) {
        const uint16_t shift16 = omega16(static_cast<uint16_t>(blk_coord));
        for (uint32_t pair = 0u; pair < 2u; ++pair) {
            const uint32_t q0 = pair * 2u;
            const PlaneSlab dst_slab = make_slab2(tile_p[q0], tile_p[q0 + 1u], tile_stride);
            const ConstPlaneSlab src_slab =
                make_const_slab2(src_p[q0] + sb, src_p[q0 + 1u] + sb, src_stride);
            kt.fft_subcoset_gf16(dst_slab, src_slab, log_t, task.sub_log_n, task.sub_offset,
                                 shift16, 0u, wb);
        }
    } else {
        const uint32_t shift32 = omega32(blk_coord);
        const PlaneSlab dst_slab =
            make_slab4(tile_p[0], tile_p[1], tile_p[2], tile_p[3], tile_stride);
        const ConstPlaneSlab src_slab = make_const_slab4(
            src_p[0] + sb, src_p[1] + sb, src_p[2] + sb, src_p[3] + sb, src_stride);
        kt.fft_subcoset_gf32(dst_slab, src_slab, log_t, task.sub_log_n, task.sub_offset,
                             shift32, 0u, wb);
    }

    const uint32_t n_out = task.want_end - task.want_begin;
    const uint32_t base_row = task.want_begin - task.sub_offset;
    for (uint32_t q = 0u; q < 4u; ++q) {
        const size_t q_base = static_cast<size_t>(q) * plane_bytes + sb;
        if (q_base >= wire_len) {
            break;
        }
        const size_t copy_n = std::min<size_t>(len, wire_len - q_base);
        const uint8_t* const tp = tile_p[q];
        for (uint32_t j = 0u; j < n_out; ++j) {
            const size_t row_off = static_cast<size_t>(base_row + j) * tile_stride;
            std::memcpy(out_ptrs[task.out_base_idx + j] + q_base, tp + row_off, copy_n);
        }
    }
}

// ============================================================================
// Wave C-2.5 Track W-1: Zero-Scratch Single-Point (Cand 1b + 1d), <=16-Row
// Subcoset Fill (Cand P5), & Hybrid Parallel Evaluation (Cand 2)
// ============================================================================

// Exact shortened-K exponent q = ceil_log2(K - T/2) when K < T and Q = 2^q <= T/4
// (valid ONLY on un-rebased shift==0 `plane_[0..3]`; pass `kEvalNoShortening` on
// rebased `epoch_dual_` and row-split sub-chunks per G1!).
[[nodiscard]] inline uint32_t shortened_eval_log_q(uint32_t k,
                                                   uint32_t domain_t,
                                                   uint32_t log_t) noexcept {
    if (log_t < 2u || k >= domain_t) {
        return kEvalNoShortening;
    }
    const uint32_t h = domain_t >> 1u;
    if (k <= h) {
        return 0u;
    }
    const uint32_t q = ceil_log2(k - h);
    return (q <= log_t - 2u) ? q : kEvalNoShortening;
}

// Pure aligned-capacity scratch preflights matching `alloc_plane_scratch(rows, stride)` and
// 2-plane `alloc_bytes(half_m * dual_stride, 64)` byte-for-byte without inflating HWM.
[[nodiscard]] inline bool has_plane_scratch_cap(const Workspace& scratch,
                                                size_t rows,
                                                size_t stride) noexcept {
    size_t plane_sz = 0u;
    size_t total = 0u;
    if (!checked_mul_size(rows, stride, plane_sz) ||
        !checked_mul_size(plane_sz, size_t{4u}, total)) {
        return false;
    }
    return workspace_aligned_remaining(scratch, kWorkspaceAlignment) >= total;
}

[[nodiscard]] inline bool has_dual_scratch_cap(const Workspace& scratch,
                                               size_t half_m,
                                               size_t dual_stride) noexcept {
    size_t dual_sz = 0u;
    size_t total = 0u;
    if (!checked_mul_size(half_m, dual_stride, dual_sz) ||
        !checked_mul_size(dual_sz, size_t{2u}, total)) {
        return false;
    }
    return workspace_aligned_remaining(scratch, kWorkspaceAlignment) >= total;
}

[[nodiscard]] inline uint32_t eval_point_for_tier(Tier eval_tier, uint32_t coord) noexcept {
    if (eval_tier == Tier::Tier8) {
        return static_cast<uint32_t>(omega8(static_cast<uint8_t>(coord)));
    }
    if (eval_tier == Tier::Tier16) {
        return static_cast<uint32_t>(omega16(static_cast<uint16_t>(coord)));
    }
    return omega32(coord);
}

[[nodiscard]] inline uint32_t field_sq_for_tier(Tier eval_tier, uint32_t x) noexcept {
    if (eval_tier == Tier::Tier8) {
        return static_cast<uint32_t>(gf8_square(static_cast<uint8_t>(x)));
    }
    if (eval_tier == Tier::Tier16) {
        return static_cast<uint32_t>(gf16_square(static_cast<uint16_t>(x)));
    }
    return gf32_square(x);
}

[[nodiscard]] inline uint32_t field_mul_for_tier(Tier eval_tier, uint32_t a, uint32_t b) noexcept {
    if (eval_tier == Tier::Tier8) {
        return static_cast<uint32_t>(gf8_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b)));
    }
    if (eval_tier == Tier::Tier16) {
        return static_cast<uint32_t>(gf16_mul(static_cast<uint16_t>(a), static_cast<uint16_t>(b)));
    }
    return gf32_mul(a, b);
}

inline void scale_4plane_for_tier(const KernelTable& kt,
                                  Tier eval_tier,
                                  uint8_t* d0,
                                  uint8_t* d1,
                                  uint8_t* d2,
                                  uint8_t* d3,
                                  uint32_t coeff,
                                  size_t nbytes) noexcept {
    if (coeff == 0u) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        std::memset(d2, 0, nbytes);
        std::memset(d3, 0, nbytes);
        return;
    }
    if (coeff == 1u) {
        return;
    }
    if (eval_tier == Tier::Tier8) {
        const uint8_t c8 = static_cast<uint8_t>(coeff);
        kt.scale_gf8(d0, d0, c8, nbytes);
        kt.scale_gf8(d1, d1, c8, nbytes);
        kt.scale_gf8(d2, d2, c8, nbytes);
        kt.scale_gf8(d3, d3, c8, nbytes);
        return;
    }
    if (eval_tier == Tier::Tier16) {
        const uint16_t c16 = static_cast<uint16_t>(coeff);
        scale_2plane_gf16_opt(kt, d0, d1, d0, d1, c16, nbytes);
        scale_2plane_gf16_opt(kt, d2, d3, d2, d3, c16, nbytes);
        return;
    }
    scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, coeff, nbytes);
}

[[nodiscard]] inline uint32_t eval_high_weight(uint32_t a,
                                               uint32_t r,
                                               const uint32_t* tw_hi,
                                               Tier eval_tier) noexcept {
    uint32_t w = 1u;
    for (uint32_t b = 0u; b < r; ++b) {
        if (((a >> b) & 1u) != 0u) {
            const uint32_t fac = tw_hi[b];
            if (fac == 0u) {
                return 0u;
            }
            w = field_mul_for_tier(eval_tier, w, fac);
        }
    }
    return w;
}

inline void mul_add_2plane_gf16_opt(const KernelTable& kt,
                                    uint8_t* d0,
                                    uint8_t* d1,
                                    const uint8_t* s0,
                                    const uint8_t* s1,
                                    uint16_t coeff16,
                                    size_t nbytes) noexcept {
    if (coeff16 == 0u) {
        return;
    }
    if (coeff16 == 1u) {
        kt.xor_buf(d0, s0, nbytes);
        kt.xor_buf(d1, s1, nbytes);
        return;
    }
    if ((coeff16 >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(coeff16);
        kt.mul_add_gf8(d0, s0, c8, nbytes);
        kt.mul_add_gf8(d1, s1, c8, nbytes);
        return;
    }
    kt.mul_add_gf16(d0, d1, s0, s1, coeff16, nbytes);
}

inline void scale_or_mac_2plane_gf16(const KernelTable& kt,
                                     bool first_acc,
                                     uint8_t* d0,
                                     uint8_t* d1,
                                     const uint8_t* s0,
                                     const uint8_t* s1,
                                     uint16_t coeff16,
                                     size_t nbytes) noexcept {
    if (first_acc) {
        scale_2plane_gf16_opt(kt, d0, d1, s0, s1, coeff16, nbytes);
    } else {
        mul_add_2plane_gf16_opt(kt, d0, d1, s0, s1, coeff16, nbytes);
    }
}

inline void scale_or_mac_4plane_for_tier(const KernelTable& kt,
                                         Tier eval_tier,
                                         bool first_acc,
                                         uint8_t* d0,
                                         uint8_t* d1,
                                         uint8_t* d2,
                                         uint8_t* d3,
                                         const uint8_t* s0,
                                         const uint8_t* s1,
                                         const uint8_t* s2,
                                         const uint8_t* s3,
                                         uint32_t coeff,
                                         size_t nbytes) noexcept {
    if (first_acc) {
        if (eval_tier == Tier::Tier8) {
            const uint8_t c8 = static_cast<uint8_t>(coeff);
            if (c8 == 1u) {
                std::memcpy(d0, s0, nbytes);
                std::memcpy(d1, s1, nbytes);
                std::memcpy(d2, s2, nbytes);
                std::memcpy(d3, s3, nbytes);
            } else {
                kt.scale_gf8(d0, s0, c8, nbytes);
                kt.scale_gf8(d1, s1, c8, nbytes);
                kt.scale_gf8(d2, s2, c8, nbytes);
                kt.scale_gf8(d3, s3, c8, nbytes);
            }
        } else if (eval_tier == Tier::Tier16) {
            const uint16_t c16 = static_cast<uint16_t>(coeff);
            scale_2plane_gf16_opt(kt, d0, d1, s0, s1, c16, nbytes);
            scale_2plane_gf16_opt(kt, d2, d3, s2, s3, c16, nbytes);
        } else {
            scale_4plane_row(kt, d0, d1, d2, d3, s0, s1, s2, s3, coeff, nbytes);
        }
        return;
    }
    if (coeff == 1u) {
        kt.xor_buf(d0, s0, nbytes);
        kt.xor_buf(d1, s1, nbytes);
        kt.xor_buf(d2, s2, nbytes);
        kt.xor_buf(d3, s3, nbytes);
        return;
    }
    if (eval_tier == Tier::Tier8 || (coeff >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(coeff);
        kt.mul_add_gf8(d0, s0, c8, nbytes);
        kt.mul_add_gf8(d1, s1, c8, nbytes);
        kt.mul_add_gf8(d2, s2, c8, nbytes);
        kt.mul_add_gf8(d3, s3, c8, nbytes);
        return;
    }
    if (eval_tier == Tier::Tier16 || (coeff >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(coeff);
        kt.mul_add_gf16(d0, d1, s0, s1, c16, nbytes);
        kt.mul_add_gf16(d2, d3, s2, s3, c16, nbytes);
        return;
    }
    uint8_t* const d[4] = {d0, d1, d2, d3};
    const uint8_t* const s[4] = {s0, s1, s2, s3};
    kt.mul_add_gf32(d, s, coeff, nbytes);
}

// L2-cache-pinned zero-scratch single-point evaluation over `[b0, b1)` (directly to wire `out_wire`
// OR 4 quarter-planes `out_p`). Blocks rows into `<= 384 KiB` L2-resident power-of-two slabs so
// multi-strip `eval_point` scans hit L2 cache and bound active DTLB entries (1 KiB stack temp,
// zero heap/scratch, supports both full `2^log_t` and shortened Cand 1d without reading [h..2h-Q)).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void eval_point_l2_blocked_range(const KernelTable& kt,
                                 const uint8_t* const src_p[4],
                                 size_t src_stride,
                                 size_t packet_bytes,
                                 size_t plane_bytes,
                                 uint32_t log_t,
                                 Tier eval_tier,
                                 uint32_t coord,
                                 uint32_t shortened_log_q,
                                 uint8_t* out_wire,
                                 uint8_t* const* out_p,
                                 size_t b0,
                                 size_t b1) noexcept {
    constexpr size_t kL2TargetBytes = size_t{384u} * size_t{1024u};
    constexpr size_t kColTileBytes = size_t{256u};

    const bool is_short = (log_t >= 2u) && (shortened_log_q <= log_t - 2u);
    const size_t range_bytes = b1 - b0;
    const size_t per_row_active =
        size_t{4u} * std::max<size_t>(kCacheLineBytes, align_up(range_bytes, kCacheLineBytes));
    const uint32_t m_cap = is_short ? (log_t - 2u) : (log_t - 1u);
    const size_t max_rows_l2 = std::max<size_t>(size_t{8u}, kL2TargetBytes / per_row_active);
    const uint32_t m = std::min<uint32_t>(
        m_cap, std::max<uint32_t>(3u, floor_log2(static_cast<uint32_t>(
                                          std::min<size_t>(max_rows_l2, size_t{65536u})))));

    const uint32_t eval_pt = eval_point_for_tier(eval_tier, coord);
    uint32_t tw[24]{};
    tw[0] = eval_pt;
    for (uint32_t s = 0u; s + 1u < log_t; ++s) {
        tw[s + 1u] = field_sq_for_tier(eval_tier, tw[s]) ^ tw[s];
    }

    alignas(kCacheLineBytes) uint8_t tmp[4][kColTileBytes];
    bool has_acc = false;

    auto accumulate_block = [&](uint32_t row_off, uint32_t blk_log, uint32_t weight) noexcept {
        if (weight == 0u) {
            return;
        }
        const bool first = !has_acc;
        const size_t row_byte_off = static_cast<size_t>(row_off) * src_stride;
        for (size_t cb = b0; cb < b1; cb += kColTileBytes) {
            const size_t len = std::min<size_t>(kColTileBytes, b1 - cb);
            if (eval_tier == Tier::Tier8 && out_wire != nullptr) {
                const uint8_t ep8 = static_cast<uint8_t>(eval_pt);
                const uint8_t c8 = static_cast<uint8_t>(weight);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const size_t q_start = static_cast<size_t>(q) * plane_bytes;
                    if (q_start >= packet_bytes) {
                        break;
                    }
                    const size_t q_valid = std::min<size_t>(plane_bytes, packet_bytes - q_start);
                    if (cb >= q_valid) {
                        continue;
                    }
                    const size_t q_len = std::min<size_t>(len, q_valid - cb);
                    kt.eval_point_gf8(tmp[q], src_p[q] + row_byte_off + cb, src_stride, blk_log,
                                      ep8, kEvalNoShortening, 0u, q_len);
                    uint8_t* const dq = out_wire + q_start + cb;
                    if (first) {
                        if (c8 == 1u) {
                            std::memcpy(dq, tmp[q], q_len);
                        } else {
                            kt.scale_gf8(dq, tmp[q], c8, q_len);
                        }
                    } else if (c8 == 1u) {
                        kt.xor_buf(dq, tmp[q], q_len);
                    } else {
                        kt.mul_add_gf8(dq, tmp[q], c8, q_len);
                    }
                }
            } else {
                if (eval_tier == Tier::Tier8) {
                    const uint8_t ep8 = static_cast<uint8_t>(eval_pt);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        kt.eval_point_gf8(tmp[q], src_p[q] + row_byte_off + cb, src_stride, blk_log,
                                          ep8, kEvalNoShortening, 0u, len);
                    }
                } else if (eval_tier == Tier::Tier16) {
                    const uint16_t ep16 = static_cast<uint16_t>(eval_pt);
                    kt.eval_point_gf16(tmp[0], tmp[1],
                                       make_const_slab2(src_p[0] + row_byte_off + cb,
                                                        src_p[1] + row_byte_off + cb, src_stride),
                                       blk_log, ep16, kEvalNoShortening, 0u, len);
                    kt.eval_point_gf16(tmp[2], tmp[3],
                                       make_const_slab2(src_p[2] + row_byte_off + cb,
                                                        src_p[3] + row_byte_off + cb, src_stride),
                                       blk_log, ep16, kEvalNoShortening, 0u, len);
                } else {
                    uint8_t* const t4[4] = {tmp[0], tmp[1], tmp[2], tmp[3]};
                    kt.eval_point_gf32(t4,
                                       make_const_slab4(src_p[0] + row_byte_off + cb,
                                                        src_p[1] + row_byte_off + cb,
                                                        src_p[2] + row_byte_off + cb,
                                                        src_p[3] + row_byte_off + cb, src_stride),
                                       blk_log, eval_pt, kEvalNoShortening, 0u, len);
                }
                uint8_t* const d0 = (out_wire != nullptr) ? (out_wire + cb) : (out_p[0] + cb);
                uint8_t* const d1 =
                    (out_wire != nullptr) ? (out_wire + plane_bytes + cb) : (out_p[1] + cb);
                uint8_t* const d2 = (out_wire != nullptr)
                                        ? (out_wire + size_t{2u} * plane_bytes + cb)
                                        : (out_p[2] + cb);
                uint8_t* const d3 = (out_wire != nullptr)
                                        ? (out_wire + size_t{3u} * plane_bytes + cb)
                                        : (out_p[3] + cb);
                scale_or_mac_4plane_for_tier(kt, eval_tier, first, d0, d1, d2, d3, tmp[0], tmp[1],
                                             tmp[2], tmp[3], weight, len);
            }
        }
        has_acc = true;
    };

    if (!is_short) {
        const uint32_t r = log_t - m;
        const uint32_t num_blks = uint32_t{1u} << r;
        for (uint32_t a = 0u; a < num_blks; ++a) {
            accumulate_block(a << m, m, eval_high_weight(a, r, tw + m, eval_tier));
        }
    } else {
        const uint32_t p = log_t - 1u;
        const uint32_t h = uint32_t{1u} << p;
        const uint32_t q_dim = shortened_log_q;
        const uint32_t q_rows = uint32_t{1u} << q_dim;
        const uint32_t alpha = 1u ^ tw[p];
        uint32_t gamma = tw[p];
        for (uint32_t s = q_dim; s < p; ++s) {
            const uint32_t fac = 1u ^ kTowerLchTables.s_basis[s][p] ^ tw[s];
            gamma = (gamma == 0u || fac == 0u) ? 0u : field_mul_for_tier(eval_tier, gamma, fac);
        }
        const uint32_t r_h = p - m;
        const uint32_t p_h = uint32_t{1u} << r_h;
        if (q_dim >= m) {
            const uint32_t k_q = uint32_t{1u} << (q_dim - m);
            const uint32_t overlap_base = p_h - k_q;
            for (uint32_t a = 0u; a < p_h; ++a) {
                uint32_t w = (alpha == 0u) ? 0u
                                           : field_mul_for_tier(
                                                 eval_tier, alpha,
                                                 eval_high_weight(a, r_h, tw + m, eval_tier));
                if (a >= overlap_base && gamma != 0u) {
                    const uint32_t wb = eval_high_weight(a - overlap_base, r_h, tw + m, eval_tier);
                    if (wb != 0u) {
                        w ^= field_mul_for_tier(eval_tier, gamma, wb);
                    }
                }
                accumulate_block(a << m, m, w);
            }
            if (gamma != 0u) {
                for (uint32_t b = 0u; b < k_q; ++b) {
                    const uint32_t wb = eval_high_weight(b, r_h, tw + m, eval_tier);
                    if (wb != 0u) {
                        accumulate_block((2u * h - q_rows) + (b << m), m,
                                         field_mul_for_tier(eval_tier, gamma, wb));
                    }
                }
            }
        } else {
            if (alpha != 0u) {
                for (uint32_t a = 0u; a < p_h; ++a) {
                    const uint32_t wa = eval_high_weight(a, r_h, tw + m, eval_tier);
                    if (wa != 0u) {
                        accumulate_block(a << m, m, field_mul_for_tier(eval_tier, alpha, wa));
                    }
                }
            }
            if (gamma != 0u) {
                accumulate_block(h - q_rows, q_dim, gamma);
                accumulate_block(2u * h - q_rows, q_dim, gamma);
            }
        }
    }

    if (!has_acc) {
        if (eval_tier == Tier::Tier8 && out_wire != nullptr) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                const size_t q_start = static_cast<size_t>(q) * plane_bytes;
                if (q_start >= packet_bytes) {
                    break;
                }
                const size_t q_valid = std::min<size_t>(plane_bytes, packet_bytes - q_start);
                const size_t qb0 = std::min<size_t>(b0, q_valid);
                const size_t qb1 = std::min<size_t>(b1, q_valid);
                if (qb0 < qb1) {
                    std::memset(out_wire + q_start + qb0, 0, qb1 - qb0);
                }
            }
        } else if (out_wire != nullptr) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memset(out_wire + static_cast<size_t>(q) * plane_bytes + b0, 0, b1 - b0);
            }
        } else {
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memset(out_p[q] + b0, 0, b1 - b0);
            }
        }
    }
}

[[nodiscard]] inline bool should_l2_block_eval_point(size_t src_stride,
                                                     uint32_t log_t,
                                                     uint32_t eff_rows,
                                                     size_t range_bytes) noexcept {
    if (log_t < 5u || range_bytes <= kCacheLineBytes) {
        return false;
    }
    const size_t per_row =
        size_t{4u} * std::max<size_t>(kCacheLineBytes, align_up(range_bytes, kCacheLineBytes));
    const uint64_t active_bytes = static_cast<uint64_t>(eff_rows) * static_cast<uint64_t>(per_row);
    return (active_bytes > uint64_t{384u} * uint64_t{1024u}) ||
           (eff_rows >= 64u && src_stride >= size_t{4096u});
}

// Pure stateless zero-scratch single-point evaluation over `[b0, b1)` directly into 4 quarter-planes.
inline void eval_point_to_planes_range(const KernelTable& kt,
                                       const uint8_t* const src_p[4],
                                       size_t src_stride,
                                       size_t packet_bytes,
                                       size_t plane_bytes,
                                       uint32_t log_t,
                                       Tier eval_tier,
                                       uint32_t coord,
                                       uint32_t shortened_log_q,
                                       uint8_t* const out_p[4],
                                       size_t b0,
                                       size_t b1) noexcept {
    if (b0 >= b1) {
        return;
    }
    const bool is_short = (log_t >= 2u) && (shortened_log_q <= log_t - 2u);
    const uint32_t eff_rows =
        is_short ? ((uint32_t{1u} << (log_t - 1u)) + (uint32_t{1u} << shortened_log_q))
                 : (uint32_t{1u} << log_t);
    if (should_l2_block_eval_point(src_stride, log_t, eff_rows, b1 - b0)) {
        eval_point_l2_blocked_range(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                    eval_tier, coord, shortened_log_q, nullptr, out_p, b0, b1);
        return;
    }
    if (eval_tier == Tier::Tier8) {
        const uint8_t ep8 = omega8(static_cast<uint8_t>(coord));
        for (uint32_t q = 0u; q < 4u; ++q) {
            kt.eval_point_gf8(out_p[q], src_p[q], src_stride, log_t, ep8, shortened_log_q, b0, b1);
        }
    } else if (eval_tier == Tier::Tier16) {
        const uint16_t ep16 = omega16(static_cast<uint16_t>(coord));
        kt.eval_point_gf16(out_p[0], out_p[1], make_const_slab2(src_p[0], src_p[1], src_stride),
                           log_t, ep16, shortened_log_q, b0, b1);
        kt.eval_point_gf16(out_p[2], out_p[3], make_const_slab2(src_p[2], src_p[3], src_stride),
                           log_t, ep16, shortened_log_q, b0, b1);
    } else {
        const uint32_t ep32 = omega32(coord);
        kt.eval_point_gf32(out_p,
                           make_const_slab4(src_p[0], src_p[1], src_p[2], src_p[3], src_stride),
                           log_t, ep32, shortened_log_q, b0, b1);
    }
}

// Pure stateless zero-scratch single-point evaluation over `[b0, b1)` directly into wire `out`,
// strictly clamped to exact `packet_bytes` on Tier 8 (zero OOB writes on odd S!).
inline void eval_point_to_wire_range(const KernelTable& kt,
                                     const uint8_t* const src_p[4],
                                     size_t src_stride,
                                     size_t packet_bytes,
                                     size_t plane_bytes,
                                     uint32_t log_t,
                                     Tier eval_tier,
                                     uint32_t coord,
                                     uint32_t shortened_log_q,
                                     uint8_t* out,
                                     size_t b0,
                                     size_t b1) noexcept {
    if (b0 >= b1) {
        return;
    }
    const bool is_short = (log_t >= 2u) && (shortened_log_q <= log_t - 2u);
    const uint32_t eff_rows =
        is_short ? ((uint32_t{1u} << (log_t - 1u)) + (uint32_t{1u} << shortened_log_q))
                 : (uint32_t{1u} << log_t);
    if (should_l2_block_eval_point(src_stride, log_t, eff_rows, b1 - b0)) {
        eval_point_l2_blocked_range(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                    eval_tier, coord, shortened_log_q, out, nullptr, b0, b1);
        return;
    }
    if (eval_tier == Tier::Tier8) {
        const uint8_t ep8 = omega8(static_cast<uint8_t>(coord));
        for (uint32_t q = 0u; q < 4u; ++q) {
            const size_t q_start = static_cast<size_t>(q) * plane_bytes;
            if (q_start >= packet_bytes) {
                break;
            }
            const size_t q_valid = std::min<size_t>(plane_bytes, packet_bytes - q_start);
            const size_t qb0 = std::min<size_t>(b0, q_valid);
            const size_t qb1 = std::min<size_t>(b1, q_valid);
            if (qb0 < qb1) {
                kt.eval_point_gf8(out + q_start, src_p[q], src_stride, log_t, ep8,
                                  shortened_log_q, qb0, qb1);
            }
        }
    } else if (eval_tier == Tier::Tier16) {
        const uint16_t ep16 = omega16(static_cast<uint16_t>(coord));
        kt.eval_point_gf16(out, out + plane_bytes,
                           make_const_slab2(src_p[0], src_p[1], src_stride),
                           log_t, ep16, shortened_log_q, b0, b1);
        kt.eval_point_gf16(out + size_t{2u} * plane_bytes, out + size_t{3u} * plane_bytes,
                           make_const_slab2(src_p[2], src_p[3], src_stride),
                           log_t, ep16, shortened_log_q, b0, b1);
    } else {
        const uint32_t ep32 = omega32(coord);
        uint8_t* const dst4[4] = {out, out + plane_bytes,
                                  out + size_t{2u} * plane_bytes,
                                  out + size_t{3u} * plane_bytes};
        kt.eval_point_gf32(dst4,
                           make_const_slab4(src_p[0], src_p[1], src_p[2], src_p[3], src_stride),
                           log_t, ep32, shortened_log_q, b0, b1);
    }
}

// Helper for Cand 2 row-split workers: evaluates a contiguous `2^chunk_log`-row sub-slab
// starting at `row_off` with `kEvalNoShortening` (per G1).
inline void eval_point_subchunk_to_planes(const KernelTable& kt,
                                          const uint8_t* const src_p[4],
                                          size_t src_stride,
                                          uint32_t row_off,
                                          uint32_t chunk_log,
                                          Tier eval_tier,
                                          uint32_t eval_pt,
                                          uint8_t* const dst4[4],
                                          size_t plane_bytes) noexcept {
    const size_t base_off = static_cast<size_t>(row_off) * src_stride;
    if (eval_tier == Tier::Tier8) {
        const uint8_t ep8 = static_cast<uint8_t>(eval_pt);
        for (uint32_t q = 0u; q < 4u; ++q) {
            kt.eval_point_gf8(dst4[q], src_p[q] + base_off, src_stride, chunk_log, ep8,
                              kEvalNoShortening, 0u, plane_bytes);
        }
    } else if (eval_tier == Tier::Tier16) {
        const uint16_t ep16 = static_cast<uint16_t>(eval_pt);
        kt.eval_point_gf16(dst4[0], dst4[1],
                           make_const_slab2(src_p[0] + base_off, src_p[1] + base_off, src_stride),
                           chunk_log, ep16, kEvalNoShortening, 0u, plane_bytes);
        kt.eval_point_gf16(dst4[2], dst4[3],
                           make_const_slab2(src_p[2] + base_off, src_p[3] + base_off, src_stride),
                           chunk_log, ep16, kEvalNoShortening, 0u, plane_bytes);
    } else {
        kt.eval_point_gf32(dst4,
                           make_const_slab4(src_p[0] + base_off, src_p[1] + base_off,
                                            src_p[2] + base_off, src_p[3] + base_off, src_stride),
                           chunk_log, eval_pt, kEvalNoShortening, 0u, plane_bytes);
    }
}

constexpr uint32_t kCand2MaxRowChunks = 16u;
constexpr size_t kCand2MaxRowSplitPlaneBytes = 384u;

struct Cand2RowChunk {
    uint32_t row_off = 0u;
    uint32_t row_off_tail2 = 0u;
    uint32_t chunk_log = 0u;
    uint32_t weight = 0u;
    bool is_tail_xor = false;
};

// Bounded-stack logical-chunk row-split parallel single-point evaluator (`<= 16` logical chunks,
// `16 * 4 * 384 = 24 KiB` exact 64B-aligned stack partials, zero false sharing, zero heap/scratch
// allocation). Handles both full `2^log_t` and shortened Cand 1d (`h + Q`, never reading
// `[h..2h-Q-1]`!) with exact Cantor high-index weights `bar_X_a(s_m(x))`, enforcing BOTH
// `min_slab` (`effective_min_slab_bytes(cfg)`) per chunk and `workers <= eff_threads`.
// Returns `false` (0 pool dispatches) if `min_slab` suppresses row splitting.
[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool try_eval_point_row_split_impl(const KernelTable& kt,
                                                 const uint8_t* const src_p[4],
                                                 size_t src_stride,
                                                 size_t packet_bytes,
                                                 size_t plane_bytes,
                                                 uint32_t log_t,
                                                 Tier eval_tier,
                                                 uint32_t coord,
                                                 uint32_t shortened_log_q,
                                                 uint32_t eff_threads,
                                                 size_t min_slab,
                                                 const ParallelForFn& parallel_for,
                                                 uint8_t* out_wire,
                                                 size_t wire_len,
                                                 uint8_t* const* out_planes) noexcept {
    const uint64_t min_slab_u64 = static_cast<uint64_t>(min_slab);
    const bool is_short = (log_t >= 4u) && (shortened_log_q <= log_t - 2u);

    uint32_t r_sel = 0u;
    if (!is_short) {
        const uint32_t max_r = std::min<uint32_t>(4u, log_t - 2u);
        r_sel = std::min<uint32_t>(max_r, ceil_log2(eff_threads));
        while (r_sel > 0u &&
               checked_footprint_u64(uint32_t{1u} << (log_t - r_sel), packet_bytes) <
                   min_slab_u64) {
            --r_sel;
        }
        if (r_sel == 0u) {
            return false;
        }
    } else {
        const uint32_t p = log_t - 1u;
        const uint32_t max_rh = std::min<uint32_t>(3u, p - 2u);
        r_sel = std::min<uint32_t>(max_rh, ceil_log2(eff_threads));
        while (r_sel > 0u &&
               checked_footprint_u64(uint32_t{1u} << (p - r_sel), packet_bytes) < min_slab_u64) {
            --r_sel;
        }
        if (r_sel == 0u) {
            return false;
        }
    }

    const uint32_t eval_pt = eval_point_for_tier(eval_tier, coord);
    uint32_t tw[24]{};
    tw[0] = eval_pt;
    for (uint32_t s = 0u; s + 1u < log_t; ++s) {
        tw[s + 1u] = field_sq_for_tier(eval_tier, tw[s]) ^ tw[s];
    }

    Cand2RowChunk chunks[kCand2MaxRowChunks]{};
    uint32_t num_chunks = 0u;
    bool has_inline_tail = false;
    Cand2RowChunk inline_tail_chunk{};

    if (!is_short) {
        const uint32_t r = r_sel;
        const uint32_t m = log_t - r;
        const uint32_t chunk_rows = uint32_t{1u} << m;
        num_chunks = uint32_t{1u} << r;

        uint32_t w_hi[kCand2MaxRowChunks]{};
        w_hi[0] = 1u;
        for (uint32_t b = 0u; b < r; ++b) {
            const uint32_t half_b = uint32_t{1u} << b;
            const uint32_t fac = tw[m + b];
            for (uint32_t t = 0u; t < half_b; ++t) {
                w_hi[half_b + t] = field_mul_for_tier(eval_tier, w_hi[t], fac);
            }
        }
        for (uint32_t a = 0u; a < num_chunks; ++a) {
            chunks[a].row_off = a * chunk_rows;
            chunks[a].chunk_log = m;
            chunks[a].weight = w_hi[a];
            chunks[a].is_tail_xor = false;
        }
    } else {
        // Shortened Cand 1d row-split: cap r_h <= 3 (P_h <= 8) so total chunks <= 8 + 4 = 12 <= 16.
        const uint32_t p = log_t - 1u;
        const uint32_t h = uint32_t{1u} << p;
        const uint32_t q_dim = shortened_log_q;
        const uint32_t q_rows = uint32_t{1u} << q_dim;
        const uint32_t r_h = r_sel;
        const uint32_t m = p - r_h;
        const uint32_t chunk_rows = uint32_t{1u} << m;
        const uint32_t p_h = uint32_t{1u} << r_h;

        const uint32_t alpha = 1u ^ tw[p];
        uint32_t gamma = tw[p];
        for (uint32_t s = q_dim; s < p; ++s) {
            const uint32_t sb_sp = kTowerLchTables.s_basis[s][p];
            const uint32_t fac = 1u ^ sb_sp ^ tw[s];
            gamma = (gamma == 0u || fac == 0u) ? 0u : field_mul_for_tier(eval_tier, gamma, fac);
        }

        uint32_t w_hi[8]{};
        w_hi[0] = 1u;
        for (uint32_t b = 0u; b < r_h; ++b) {
            const uint32_t half_b = uint32_t{1u} << b;
            const uint32_t fac = tw[m + b];
            for (uint32_t t = 0u; t < half_b; ++t) {
                w_hi[half_b + t] = field_mul_for_tier(eval_tier, w_hi[t], fac);
            }
        }

        if (q_dim >= m) {
            // Q is an exact multiple K_q of chunk_rows: reuse last K_q chunks of C[0..h) with
            // zero re-reads, and add K_q matching chunks from C[2h-Q..2h)!
            const uint32_t k_q = uint32_t{1u} << (q_dim - m);
            num_chunks = p_h + k_q;
            for (uint32_t a = 0u; a < p_h; ++a) {
                chunks[a].row_off = a * chunk_rows;
                chunks[a].chunk_log = m;
                chunks[a].weight = field_mul_for_tier(eval_tier, alpha, w_hi[a]);
                chunks[a].is_tail_xor = false;
            }
            const uint32_t overlap_base = p_h - k_q;
            for (uint32_t b = 0u; b < k_q; ++b) {
                const uint32_t g_wb = field_mul_for_tier(eval_tier, gamma, w_hi[b]);
                chunks[overlap_base + b].weight ^= g_wb;
                chunks[p_h + b].row_off = (2u * h - q_rows) + b * chunk_rows;
                chunks[p_h + b].chunk_log = m;
                chunks[p_h + b].weight = g_wb;
                chunks[p_h + b].is_tail_xor = false;
            }
        } else {
            // Q < chunk_rows: P_h equal chunks on C[0..h) + tiny tail C[h-Q..h) ^ C[2h-Q..2h).
            // Schedule the tail as parallel chunk p_h ONLY when a spare thread exists AND
            // `2 * Q * packet_bytes >= min_slab`; otherwise fold inline post-join.
            for (uint32_t a = 0u; a < p_h; ++a) {
                chunks[a].row_off = a * chunk_rows;
                chunks[a].chunk_log = m;
                chunks[a].weight = field_mul_for_tier(eval_tier, alpha, w_hi[a]);
                chunks[a].is_tail_xor = false;
            }
            Cand2RowChunk tail_ch{};
            tail_ch.row_off = h - q_rows;
            tail_ch.row_off_tail2 = 2u * h - q_rows;
            tail_ch.chunk_log = q_dim;
            tail_ch.weight = gamma;
            tail_ch.is_tail_xor = true;
            if (p_h < eff_threads &&
                checked_footprint_u64(uint32_t{2u} * q_rows, packet_bytes) >= min_slab_u64) {
                chunks[p_h] = tail_ch;
                num_chunks = p_h + 1u;
            } else {
                num_chunks = p_h;
                has_inline_tail = true;
                inline_tail_chunk = tail_ch;
            }
        }
    }

    // 16 * 4 * 384 = 24 KiB exact; each partials[idx] is 1,536 B = 24 cache lines (0 false sharing).
    // When is_tail_xor is active, p_h <= 8 so slot `num_chunks` (<= 9 < 16) is unused & exclusive.
    alignas(kCacheLineBytes) uint8_t partials[kCand2MaxRowChunks][4][kCand2MaxRowSplitPlaneBytes];

    // Cap dispatched work items strictly at `min(num_chunks, eff_threads)` so explicit
    // `max_parallel_threads` and AUTO 1-CCD caps are never exceeded.
    const size_t workers =
        std::min<size_t>(static_cast<size_t>(num_chunks), static_cast<size_t>(eff_threads));
    const size_t t_q = static_cast<size_t>(num_chunks) / workers;
    const size_t t_r = static_cast<size_t>(num_chunks) % workers;

    parallel_for.run(size_t{0u}, workers, [&](size_t cb, size_t ce) noexcept {
        for (size_t c = cb; c < ce; ++c) {
            const size_t idx_b = c * t_q + std::min<size_t>(c, t_r);
            const size_t idx_e = (c + 1u) * t_q + std::min<size_t>(c + 1u, t_r);
            for (size_t idx = idx_b; idx < idx_e; ++idx) {
                const Cand2RowChunk& ch = chunks[idx];
                uint8_t* const dst4[4] = {
                    partials[idx][0], partials[idx][1], partials[idx][2], partials[idx][3]};
                if (ch.weight == 0u) {
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        std::memset(dst4[q], 0, plane_bytes);
                    }
                    continue;
                }
                eval_point_subchunk_to_planes(kt, src_p, src_stride, ch.row_off, ch.chunk_log,
                                              eval_tier, eval_pt, dst4, plane_bytes);
                if (ch.is_tail_xor) {
                    uint8_t* const t2[4] = {partials[num_chunks][0], partials[num_chunks][1],
                                            partials[num_chunks][2], partials[num_chunks][3]};
                    eval_point_subchunk_to_planes(kt, src_p, src_stride, ch.row_off_tail2,
                                                  ch.chunk_log, eval_tier, eval_pt, t2,
                                                  plane_bytes);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        kt.xor_buf(dst4[q], t2[q], plane_bytes);
                    }
                }
                scale_4plane_for_tier(kt, eval_tier, dst4[0], dst4[1], dst4[2], dst4[3],
                                      ch.weight, plane_bytes);
            }
        }
    });

    for (uint32_t c = 1u; c < num_chunks; ++c) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            kt.xor_buf(partials[0][q], partials[c][q], plane_bytes);
        }
    }

    if (has_inline_tail && inline_tail_chunk.weight != 0u) {
        // num_chunks == p_h <= 8 -> slots [p_h] and [p_h + 1] (<= 9 < 16) are free scratch.
        uint8_t* const t1[4] = {partials[num_chunks][0], partials[num_chunks][1],
                                partials[num_chunks][2], partials[num_chunks][3]};
        uint8_t* const t2[4] = {partials[num_chunks + 1u][0], partials[num_chunks + 1u][1],
                                partials[num_chunks + 1u][2], partials[num_chunks + 1u][3]};
        eval_point_subchunk_to_planes(kt, src_p, src_stride, inline_tail_chunk.row_off,
                                      inline_tail_chunk.chunk_log, eval_tier, eval_pt, t1,
                                      plane_bytes);
        eval_point_subchunk_to_planes(kt, src_p, src_stride, inline_tail_chunk.row_off_tail2,
                                      inline_tail_chunk.chunk_log, eval_tier, eval_pt, t2,
                                      plane_bytes);
        for (uint32_t q = 0u; q < 4u; ++q) {
            kt.xor_buf(t1[q], t2[q], plane_bytes);
        }
        scale_4plane_for_tier(kt, eval_tier, t1[0], t1[1], t1[2], t1[3],
                              inline_tail_chunk.weight, plane_bytes);
        for (uint32_t q = 0u; q < 4u; ++q) {
            kt.xor_buf(partials[0][q], t1[q], plane_bytes);
        }
    }

    if (out_wire != nullptr) {
        fountain_pack_from_planes(partials[0][0], partials[0][1], partials[0][2], partials[0][3],
                                  packet_bytes, wire_len, out_wire);
    } else {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(out_planes[q], partials[0][q], plane_bytes);
        }
    }
    return true;
}

// Legacy native-SIMD `fft_subcoset` single-point fallback to wire `out` (used on non-native W-1
// SIMD ISAs such as Ssse3/Avx128/Neon and 1T small/MTU dyadic crossover on pure Avx2/Avx512/Scalar).
// Scratch capacity `(domain_t >> 1) * admit_stride * 4` was already preflighted by caller.
inline void eval_single_point_legacy_to_wire(const KernelTable& kt,
                                             const FountainConfig& cfg,
                                             const uint8_t* const src_p[4],
                                             size_t src_stride,
                                             size_t packet_bytes,
                                             size_t plane_bytes,
                                             size_t simd_bytes,
                                             uint32_t domain_t,
                                             uint32_t log_t,
                                             Tier base_tier,
                                             uint32_t coord,
                                             uint32_t short_q,
                                             uint8_t* out,
                                             size_t wire_len,
                                             Workspace& scratch,
                                             size_t admit_stride,
                                             const ParallelForFn& parallel_for) noexcept {
    const Tier eval_tier = max_tier(base_tier, tier_for_coord(coord));
    Workspace::Scope scope(scratch);
    uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t >> 1u), admit_stride,
                             scratch_p)) {
        eval_point_to_wire_range(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                 eval_tier, coord, short_q, out, 0u, plane_bytes);
        return;
    }
    const uint32_t blk = coord >> log_t;
    const uint32_t off = coord & (domain_t - 1u);
    if (admit_stride < src_stride) {
        const CosetTask task{blk, 0u, off, off, off + 1u, 0u};
        uint8_t* out_arr[1] = {out};
        for (size_t sb = 0u; sb < plane_bytes; sb += admit_stride) {
            const size_t len = std::min<size_t>(admit_stride, plane_bytes - sb);
            eval_subcoset_tile_to_wire(kt, src_p, src_stride, scratch_p, admit_stride,
                                       packet_bytes, plane_bytes, log_t, base_tier, task,
                                       out_arr, sb, len);
        }
    } else {
        const size_t wb = work_bytes_for_isa(kt, plane_bytes, simd_bytes, src_stride);
        eval_subcoset_planes(kt, cfg, src_p, scratch_p, src_stride, packet_bytes, wb, domain_t,
                             log_t, base_tier, blk, 0u, off, parallel_for);
        fountain_pack_from_planes(scratch_p[0], scratch_p[1], scratch_p[2], scratch_p[3],
                                  packet_bytes, wire_len, out);
    }
}

// Legacy native-SIMD `fft_subcoset` single-point fallback to 4 disjoint quarter-planes `out_p`.
inline void eval_single_point_legacy_to_planes(const KernelTable& kt,
                                               const FountainConfig& cfg,
                                               const uint8_t* const src_p[4],
                                               size_t src_stride,
                                               size_t packet_bytes,
                                               size_t plane_bytes,
                                               size_t simd_bytes,
                                               uint32_t domain_t,
                                               uint32_t log_t,
                                               Tier base_tier,
                                               uint32_t coord,
                                               uint32_t short_q,
                                               uint8_t* const out_p[4],
                                               Workspace& scratch,
                                               size_t admit_stride,
                                               const ParallelForFn& parallel_for) noexcept {
    const Tier eval_tier = max_tier(base_tier, tier_for_coord(coord));
    Workspace::Scope scope(scratch);
    uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t >> 1u), admit_stride,
                             scratch_p)) {
        eval_point_to_planes_range(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                   eval_tier, coord, short_q, out_p, 0u, plane_bytes);
        return;
    }
    const uint32_t blk = coord >> log_t;
    const uint32_t off = coord & (domain_t - 1u);
    if (admit_stride < src_stride) {
        const uint32_t blk_coord = blk << log_t;
        for (size_t sb = 0u; sb < plane_bytes; sb += admit_stride) {
            const size_t len = std::min<size_t>(admit_stride, plane_bytes - sb);
            const size_t twb = tile_work_bytes_for_isa(kt, len, admit_stride);
            if (eval_tier == Tier::Tier8) {
                const uint8_t shift8 = omega8(static_cast<uint8_t>(blk_coord));
                for (uint32_t q = 0u; q < 4u; ++q) {
                    kt.fft_subcoset_gf8(scratch_p[q], admit_stride, src_p[q] + sb, src_stride,
                                        log_t, 0u, off, shift8, 0u, twb);
                    std::memcpy(out_p[q] + sb, scratch_p[q], len);
                }
            } else if (eval_tier == Tier::Tier16) {
                const uint16_t shift16 = omega16(static_cast<uint16_t>(blk_coord));
                for (uint32_t pair = 0u; pair < 2u; ++pair) {
                    const uint32_t q0 = pair * 2u;
                    kt.fft_subcoset_gf16(
                        make_slab2(scratch_p[q0], scratch_p[q0 + 1u], admit_stride),
                        make_const_slab2(src_p[q0] + sb, src_p[q0 + 1u] + sb, src_stride),
                        log_t, 0u, off, shift16, 0u, twb);
                    std::memcpy(out_p[q0] + sb, scratch_p[q0], len);
                    std::memcpy(out_p[q0 + 1u] + sb, scratch_p[q0 + 1u], len);
                }
            } else {
                const uint32_t shift32 = omega32(blk_coord);
                kt.fft_subcoset_gf32(
                    make_slab4(scratch_p[0], scratch_p[1], scratch_p[2], scratch_p[3],
                               admit_stride),
                    make_const_slab4(src_p[0] + sb, src_p[1] + sb, src_p[2] + sb,
                                     src_p[3] + sb, src_stride),
                    log_t, 0u, off, shift32, 0u, twb);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memcpy(out_p[q] + sb, scratch_p[q], len);
                }
            }
        }
    } else {
        const size_t wb = work_bytes_for_isa(kt, plane_bytes, simd_bytes, src_stride);
        eval_subcoset_planes(kt, cfg, src_p, scratch_p, src_stride, packet_bytes, wb, domain_t,
                             log_t, base_tier, blk, 0u, off, parallel_for);
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(out_p[q], scratch_p[q], plane_bytes);
        }
    }
}

// Hybrid Cand 1b + 1d + Cand 2 single-point evaluator directly to wire `out` (`wire_len` bytes).
// Zero scratch allocations on W-1 ISAs, zero mutable encoder state touched, enforces both
// `parallel_min_slab_bytes` and `eff_threads`, and routes non-native/crossover ISAs to legacy SIMD.
inline void eval_point_hybrid_to_wire(const KernelTable& kt,
                                      const FountainConfig& cfg,
                                      const uint8_t* const src_p[4],
                                      size_t src_stride,
                                      size_t packet_bytes,
                                      size_t plane_bytes,
                                      size_t simd_bytes,
                                      uint32_t k,
                                      uint32_t domain_t,
                                      uint32_t log_t,
                                      Tier base_tier,
                                      uint32_t coord,
                                      uint8_t* out,
                                      size_t wire_len,
                                      Workspace& scratch,
                                      size_t admit_stride,
                                      const ParallelForFn& parallel_for) noexcept {
    const Tier eval_tier = max_tier(base_tier, tier_for_coord(coord));
    const uint32_t short_q = shortened_eval_log_q(k, domain_t, log_t);
    const bool is_short = (log_t >= 2u) && (short_q <= log_t - 2u);
    const uint32_t eff_rows =
        is_short ? ((domain_t >> 1u) + (uint32_t{1u} << short_q)) : domain_t;
    const uint32_t eff_threads = effective_parallel_threads(
        parallel_for, cfg, checked_footprint_u64(eff_rows, packet_bytes), true);

    const bool has_native_ep = isa_has_native_eval_point(kt, eval_tier);
    if (has_native_ep && eff_threads >= 2u) {
        const size_t min_slab = effective_min_slab_bytes(cfg);
        const size_t eff_plane_bytes =
            (eval_tier == Tier::Tier8)
                ? ((packet_bytes > size_t{3u} * plane_bytes)
                       ? (packet_bytes - size_t{3u} * plane_bytes)
                       : size_t{0u})
                : plane_bytes;
        const size_t num_lines = eff_plane_bytes / kCacheLineBytes;
        const size_t max_col_workers = max_qualifying_col_slabs(eff_plane_bytes, 4u, min_slab);
        const bool prefer_col_for_width =
            (plane_bytes > kCand2MaxRowSplitPlaneBytes) ||
            ((num_lines / size_t{2u}) >= static_cast<size_t>(eff_threads));
        if (max_col_workers >= size_t{2u} && prefer_col_for_width) {
            const size_t workers =
                std::min<size_t>(static_cast<size_t>(eff_threads), max_col_workers);
            const size_t l_q = num_lines / workers;
            const size_t l_r = num_lines % workers;
            parallel_for.run(size_t{0u}, workers, [&](size_t cb, size_t ce) noexcept {
                for (size_t c = cb; c < ce; ++c) {
                    const size_t lb = c * l_q + std::min<size_t>(c, l_r);
                    const size_t le = (c + 1u) * l_q + std::min<size_t>(c + 1u, l_r);
                    const size_t b0 = lb * kCacheLineBytes;
                    const size_t b1 =
                        (c + 1u == workers) ? plane_bytes : (le * kCacheLineBytes);
                    eval_point_to_wire_range(kt, src_p, src_stride, packet_bytes, plane_bytes,
                                             log_t, eval_tier, coord, short_q, out, b0, b1);
                }
            });
            return;
        }

        const bool can_row_split =
            (plane_bytes <= kCand2MaxRowSplitPlaneBytes) &&
            (is_short ? (log_t >= 4u) : (log_t >= 3u));
        if (can_row_split &&
            try_eval_point_row_split_impl(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                          eval_tier, coord, short_q, eff_threads, min_slab,
                                          parallel_for, out, wire_len, nullptr)) {
            return;
        }
    }

    if (use_w1_eval_point_1t(kt, eval_tier, domain_t, is_short, plane_bytes, coord)) {
        eval_point_to_wire_range(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                 eval_tier, coord, short_q, out, 0u, plane_bytes);
        return;
    }
    // If native W-1 already rejected parallel splitting due to `min_slab` or tiny `log_t`, keep
    // the legacy fallback strictly serial; non-native SIMD ISAs (Ssse3/Avx128/Neon) forward
    // `parallel_for` into `parallel_for_plane_slabs` which enforces `min_slab` directly.
    const ParallelForFn legacy_pf = has_native_ep ? ParallelForFn{} : parallel_for;
    eval_single_point_legacy_to_wire(kt, cfg, src_p, src_stride, packet_bytes, plane_bytes,
                                     simd_bytes, domain_t, log_t, base_tier, coord, short_q, out,
                                     wire_len, scratch, admit_stride, legacy_pf);
}

// Hybrid Cand 1b + 1d + Cand 2 single-point evaluator directly to 4 disjoint quarter-planes `out_p`.
inline void eval_point_hybrid_to_planes(const KernelTable& kt,
                                        const FountainConfig& cfg,
                                        const uint8_t* const src_p[4],
                                        size_t src_stride,
                                        size_t packet_bytes,
                                        size_t plane_bytes,
                                        size_t simd_bytes,
                                        uint32_t k,
                                        uint32_t domain_t,
                                        uint32_t log_t,
                                        Tier base_tier,
                                        uint32_t coord,
                                        uint8_t* const out_p[4],
                                        Workspace& scratch,
                                        size_t admit_stride,
                                        const ParallelForFn& parallel_for) noexcept {
    const Tier eval_tier = max_tier(base_tier, tier_for_coord(coord));
    const uint32_t short_q = shortened_eval_log_q(k, domain_t, log_t);
    const bool is_short = (log_t >= 2u) && (short_q <= log_t - 2u);
    const uint32_t eff_rows =
        is_short ? ((domain_t >> 1u) + (uint32_t{1u} << short_q)) : domain_t;
    const uint32_t eff_threads = effective_parallel_threads(
        parallel_for, cfg, checked_footprint_u64(eff_rows, packet_bytes), true);

    const bool has_native_ep = isa_has_native_eval_point(kt, eval_tier);
    if (has_native_ep && eff_threads >= 2u) {
        const size_t min_slab = effective_min_slab_bytes(cfg);
        const size_t num_lines = plane_bytes / kCacheLineBytes;
        const size_t max_col_workers = max_qualifying_col_slabs(plane_bytes, 4u, min_slab);
        const bool prefer_col_for_width =
            (plane_bytes > kCand2MaxRowSplitPlaneBytes) ||
            ((num_lines / size_t{2u}) >= static_cast<size_t>(eff_threads));
        if (max_col_workers >= size_t{2u} && prefer_col_for_width) {
            const size_t workers =
                std::min<size_t>(static_cast<size_t>(eff_threads), max_col_workers);
            const size_t l_q = num_lines / workers;
            const size_t l_r = num_lines % workers;
            parallel_for.run(size_t{0u}, workers, [&](size_t cb, size_t ce) noexcept {
                for (size_t c = cb; c < ce; ++c) {
                    const size_t lb = c * l_q + std::min<size_t>(c, l_r);
                    const size_t le = (c + 1u) * l_q + std::min<size_t>(c + 1u, l_r);
                    const size_t b0 = lb * kCacheLineBytes;
                    const size_t b1 =
                        (c + 1u == workers) ? plane_bytes : (le * kCacheLineBytes);
                    eval_point_to_planes_range(kt, src_p, src_stride, packet_bytes, plane_bytes,
                                               log_t, eval_tier, coord, short_q, out_p, b0, b1);
                }
            });
            return;
        }

        const bool can_row_split =
            (plane_bytes <= kCand2MaxRowSplitPlaneBytes) &&
            (is_short ? (log_t >= 4u) : (log_t >= 3u));
        if (can_row_split &&
            try_eval_point_row_split_impl(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                          eval_tier, coord, short_q, eff_threads, min_slab,
                                          parallel_for, nullptr, size_t{0u}, out_p)) {
            return;
        }
    }

    if (use_w1_eval_point_1t(kt, eval_tier, domain_t, is_short, plane_bytes, coord)) {
        eval_point_to_planes_range(kt, src_p, src_stride, packet_bytes, plane_bytes, log_t,
                                   eval_tier, coord, short_q, out_p, 0u, plane_bytes);
        return;
    }
    const ParallelForFn legacy_pf = has_native_ep ? ParallelForFn{} : parallel_for;
    eval_single_point_legacy_to_planes(kt, cfg, src_p, src_stride, packet_bytes, plane_bytes,
                                       simd_bytes, domain_t, log_t, base_tier, coord, short_q,
                                       out_p, scratch, admit_stride, legacy_pf);
}

// Zero-scratch high-stage-GF8 subcoset contraction on canonical `epoch_dual_[0..1]` over
// column slice `[b0, b1)` of one GF(2^16) plane pair (`<= 16 KiB` L1d stack buffer, 0 Workspace
// scratch HWM!). Because s_s(z16) lies in GF(2^8) for every stage s >= 8 (math.md §3.2), the
// entire outer reduction across 256-row blocks runs in pure GF(2^8) (1 vgf2p8mulb/B instead of 3)
// with zero cross-plane coupling, followed by <= 16 GF(2^16) MACs and ONE final `sub_log_n`-pt FFT.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void eval_subcoset_p5_epoch_dual_range(const KernelTable& kt,
                                       const uint8_t* src0,
                                       const uint8_t* src1,
                                       size_t src_stride,
                                       uint8_t* dst0,
                                       uint8_t* dst1,
                                       size_t dst_stride,
                                       uint32_t sub_log_n,
                                       uint16_t z16,
                                       const uint32_t* nz_a,
                                       const uint8_t* nz_alpha8,
                                       uint32_t nz_a_cnt,
                                       const uint32_t* nz_u,
                                       const uint16_t* nz_beta16,
                                       uint32_t nz_u_cnt,
                                       size_t b0,
                                       size_t b1) noexcept {
    constexpr size_t kChunk = size_t{4096u};
    const uint32_t m = uint32_t{1u} << sub_log_n;
    const uint8_t* s0_ptrs[16];
    const uint8_t* s1_ptrs[16];
    if (nz_a_cnt == 1u) {
        const size_t len = b1 - b0;
        for (uint32_t j = 0u; j < m; ++j) {
            uint8_t* d0 = dst0 + static_cast<size_t>(j) * dst_stride + b0;
            uint8_t* d1 = dst1 + static_cast<size_t>(j) * dst_stride + b0;
            if (nz_u_cnt == 1u) {
                const size_t soff =
                    static_cast<size_t>((nz_u[0] << sub_log_n) + j) * src_stride + b0;
                scale_2plane_gf16_opt(kt, d0, d1, src0 + soff, src1 + soff, nz_beta16[0], len);
            } else {
                for (uint32_t ub = 0u; ub < nz_u_cnt; ub += 16u) {
                    const uint32_t cnt = std::min<uint32_t>(16u, nz_u_cnt - ub);
                    for (uint32_t ui = 0u; ui < cnt; ++ui) {
                        const size_t soff =
                            static_cast<size_t>((nz_u[ub + ui] << sub_log_n) + j) * src_stride + b0;
                        s0_ptrs[ui] = src0 + soff;
                        s1_ptrs[ui] = src1 + soff;
                    }
                    kt.matmul_gf16(make_plane_rows2(&d0, &d1), 1u,
                                   make_const_plane_rows2(s0_ptrs, s1_ptrs), cnt, nz_beta16 + ub,
                                   0u, len, ub > 0u);
                }
            }
        }
    } else {
        alignas(kCacheLineBytes) uint8_t r_tmp[2][kChunk];
        uint8_t* const r0_ptr = r_tmp[0];
        uint8_t* const r1_ptr = r_tmp[1];
        // Batch <= 16 (AVX-512) / <= 8 (AVX2 & others) source streams per matmul_gf8 call so
        // concurrent streams stay within L1d/L2 associativity and HW prefetcher trackers.
        const uint32_t gf8_batch =
            (kt.isa == IsaLevel::Avx512Gfni || kt.isa == IsaLevel::Avx512) ? 16u : 8u;
        for (size_t cb = b0; cb < b1; cb += kChunk) {
            const size_t len = std::min<size_t>(kChunk, b1 - cb);
            for (uint32_t j = 0u; j < m; ++j) {
                uint8_t* const d0 = dst0 + static_cast<size_t>(j) * dst_stride + cb;
                uint8_t* const d1 = dst1 + static_cast<size_t>(j) * dst_stride + cb;
                for (uint32_t ui = 0u; ui < nz_u_cnt; ++ui) {
                    const uint32_t u_row = (nz_u[ui] << sub_log_n) + j;
                    for (uint32_t ab = 0u; ab < nz_a_cnt; ab += gf8_batch) {
                        const uint32_t cnt = std::min<uint32_t>(gf8_batch, nz_a_cnt - ab);
                        for (uint32_t ai = 0u; ai < cnt; ++ai) {
                            const size_t sa =
                                static_cast<size_t>((nz_a[ab + ai] << 8u) + u_row) * src_stride +
                                cb;
                            s0_ptrs[ai] = src0 + sa;
                            s1_ptrs[ai] = src1 + sa;
                        }
                        kt.matmul_gf8(&r0_ptr, 1u, s0_ptrs, cnt, nz_alpha8 + ab, 0u, len,
                                      ab > 0u);
                        kt.matmul_gf8(&r1_ptr, 1u, s1_ptrs, cnt, nz_alpha8 + ab, 0u, len,
                                      ab > 0u);
                    }
                    scale_or_mac_2plane_gf16(kt, ui == 0u, d0, d1, r0_ptr, r1_ptr, nz_beta16[ui],
                                             len);
                }
            }
        }
    }
    if (sub_log_n > 0u) {
        kt.fft_gf16(make_slab2(dst0, dst1, dst_stride), sub_log_n, z16, b0, b1);
    }
}

// 1T tightly-packed contiguous-row fastpath for `eval_subcoset_p5_epoch_dual` when
// `2 * plane_bytes == dual_stride <= 3072` (e.g. MTU S=1408 -> dual_stride = 704 B):
// processes `chunk_rows` contiguous dual rows (`chunk_rows * dual_stride` bytes, e.g. 4 * 704 B
// = 2,816 B = 44 ZMMs) across BOTH plane pairs in a single aligned GF(2^8) burst (`<= 12.5 KiB`
// stack, 0 Workspace scratch HWM!).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void eval_subcoset_p5_epoch_dual_packed(const KernelTable& kt,
                                        uint8_t* const epoch_dual[2],
                                        size_t dual_stride,
                                        uint8_t* const cache_p[4],
                                        size_t cache_stride,
                                        size_t plane_bytes,
                                        uint32_t sub_log_n,
                                        uint16_t z16,
                                        const uint32_t* nz_a,
                                        const uint8_t* nz_alpha8,
                                        uint32_t nz_a_cnt,
                                        const uint32_t* nz_u,
                                        const uint16_t* nz_beta16,
                                        uint32_t nz_u_cnt) noexcept {
    constexpr size_t kPackedBuf = size_t{3072u};
    const uint32_t m = uint32_t{1u} << sub_log_n;
    const uint32_t max_rows = static_cast<uint32_t>(kPackedBuf / dual_stride);
    const uint32_t chunk_rows = std::min<uint32_t>(m, std::max<uint32_t>(1u, max_rows));
    alignas(kCacheLineBytes) uint8_t acc_tmp[2][kPackedBuf];
    alignas(kCacheLineBytes) uint8_t r_tmp[2][kPackedBuf];
    const uint8_t* s0_ptrs[16];
    const uint8_t* s1_ptrs[16];
    uint8_t* const a0_ptr = acc_tmp[0];
    uint8_t* const a1_ptr = acc_tmp[1];
    uint8_t* const r0_ptr = r_tmp[0];
    uint8_t* const r1_ptr = r_tmp[1];

    for (uint32_t j0 = 0u; j0 < m; j0 += chunk_rows) {
        const uint32_t rows_here = std::min<uint32_t>(chunk_rows, m - j0);
        const size_t span = static_cast<size_t>(rows_here) * dual_stride;
        if (nz_a_cnt == 1u) {
            if (nz_u_cnt == 1u) {
                const size_t soff =
                    static_cast<size_t>((nz_u[0] << sub_log_n) + j0) * dual_stride;
                scale_2plane_gf16_opt(kt, a0_ptr, a1_ptr, epoch_dual[0] + soff,
                                      epoch_dual[1] + soff, nz_beta16[0], span);
            } else {
                for (uint32_t ub = 0u; ub < nz_u_cnt; ub += 16u) {
                    const uint32_t cnt = std::min<uint32_t>(16u, nz_u_cnt - ub);
                    for (uint32_t ui = 0u; ui < cnt; ++ui) {
                        const size_t soff =
                            static_cast<size_t>((nz_u[ub + ui] << sub_log_n) + j0) * dual_stride;
                        s0_ptrs[ui] = epoch_dual[0] + soff;
                        s1_ptrs[ui] = epoch_dual[1] + soff;
                    }
                    kt.matmul_gf16(make_plane_rows2(&a0_ptr, &a1_ptr), 1u,
                                   make_const_plane_rows2(s0_ptrs, s1_ptrs), cnt, nz_beta16 + ub,
                                   0u, span, ub > 0u);
                }
            }
        } else {
            const uint32_t gf8_batch =
                (kt.isa == IsaLevel::Avx512Gfni || kt.isa == IsaLevel::Avx512) ? 16u : 8u;
            for (uint32_t ui = 0u; ui < nz_u_cnt; ++ui) {
                const uint32_t u_row = (nz_u[ui] << sub_log_n) + j0;
                for (uint32_t ab = 0u; ab < nz_a_cnt; ab += gf8_batch) {
                    const uint32_t cnt = std::min<uint32_t>(gf8_batch, nz_a_cnt - ab);
                    for (uint32_t ai = 0u; ai < cnt; ++ai) {
                        const size_t sa =
                            static_cast<size_t>((nz_a[ab + ai] << 8u) + u_row) * dual_stride;
                        s0_ptrs[ai] = epoch_dual[0] + sa;
                        s1_ptrs[ai] = epoch_dual[1] + sa;
                    }
                    kt.matmul_gf8(&r0_ptr, 1u, s0_ptrs, cnt, nz_alpha8 + ab, 0u, span, ab > 0u);
                    kt.matmul_gf8(&r1_ptr, 1u, s1_ptrs, cnt, nz_alpha8 + ab, 0u, span, ab > 0u);
                }
                scale_or_mac_2plane_gf16(kt, ui == 0u, a0_ptr, a1_ptr, r0_ptr, r1_ptr,
                                         nz_beta16[ui], span);
            }
        }
        for (uint32_t r = 0u; r < rows_here; ++r) {
            const size_t aoff = static_cast<size_t>(r) * dual_stride;
            const size_t coff = static_cast<size_t>(j0 + r) * cache_stride;
            std::memcpy(cache_p[0] + coff, acc_tmp[0] + aoff, plane_bytes);
            std::memcpy(cache_p[1] + coff, acc_tmp[1] + aoff, plane_bytes);
            std::memcpy(cache_p[2] + coff, acc_tmp[0] + aoff + plane_bytes, plane_bytes);
            std::memcpy(cache_p[3] + coff, acc_tmp[1] + aoff + plane_bytes, plane_bytes);
        }
    }
    if (sub_log_n > 0u) {
        kt.fft_gf16(make_slab2(cache_p[0], cache_p[1], cache_stride), sub_log_n, z16, 0u,
                    plane_bytes);
        kt.fft_gf16(make_slab2(cache_p[2], cache_p[3], cache_stride), sub_log_n, z16, 0u,
                    plane_bytes);
    }
}

// L2-cache-pinned zero-scratch <=16-row subcoset fill over `[b0, b1)` for one plane group `g`
// of immutable `plane_[0..3]` (supports both full `2^log_t` and gated `1d+P5` shortening when
// `sub_log_n <= shortened_log_q`, `16 KiB` L1D temp buffer, skips zero-weight blocks!).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void eval_subcoset_p5_l2_blocked_group(const KernelTable& kt,
                                       const uint8_t* const src_p[4],
                                       size_t src_stride,
                                       uint8_t* const cache_p[4],
                                       size_t cache_stride,
                                       uint32_t log_t,
                                       Tier eval_tier,
                                       uint32_t g,
                                       uint32_t blk_coord,
                                       uint32_t sub_log_n,
                                       uint32_t sub_off,
                                       uint32_t shortened_log_q,
                                       size_t b0,
                                       size_t b1) noexcept {
    constexpr size_t kL2TargetBytes = size_t{512u} * size_t{1024u};
    constexpr size_t kStrip = size_t{256u};
    const uint32_t m = uint32_t{1u} << sub_log_n;
    const uint32_t pl = 4u / tier_group_count(eval_tier);
    const bool short_active =
        (log_t >= 2u) && (shortened_log_q <= log_t - 2u) && (sub_log_n <= shortened_log_q);
    const uint32_t k_cap = short_active ? (log_t - 2u) : (log_t - 1u);
    const size_t range_bytes = b1 - b0;
    const size_t strip_w = std::min<size_t>(range_bytes, kStrip);
    const size_t per_row = static_cast<size_t>(pl) *
                           std::max<size_t>(kCacheLineBytes, align_up(strip_w, kCacheLineBytes));
    const size_t max_rows_l2 = std::max<size_t>(static_cast<size_t>(m), kL2TargetBytes / per_row);
    const uint32_t k = std::min<uint32_t>(
        k_cap,
        std::max<uint32_t>(sub_log_n,
                           floor_log2(static_cast<uint32_t>(
                               std::min<size_t>(max_rows_l2, size_t{65536u})))));

    const uint32_t z = eval_point_for_tier(eval_tier, blk_coord ^ sub_off);
    uint32_t tw[24]{};
    tw[0] = z;
    for (uint32_t s = 0u; s + 1u < log_t; ++s) {
        tw[s + 1u] = field_sq_for_tier(eval_tier, tw[s]) ^ tw[s];
    }

    uint32_t alpha = 0u;
    uint32_t gamma = 0u;
    if (short_active) {
        const uint32_t p = log_t - 1u;
        alpha = 1u ^ tw[p];
        gamma = tw[p];
        for (uint32_t s = shortened_log_q; s < p; ++s) {
            const uint32_t fac = 1u ^ kTowerLchTables.s_basis[s][p] ^ tw[s];
            gamma = (gamma == 0u || fac == 0u) ? 0u : field_mul_for_tier(eval_tier, gamma, fac);
        }
    }

    alignas(kCacheLineBytes) uint8_t tmp[4][16u * kStrip];
    const uint32_t q_beg =
        (eval_tier == Tier::Tier8) ? g : (eval_tier == Tier::Tier16 ? g * 2u : 0u);

    for (size_t cb = b0; cb < b1; cb += kStrip) {
        const size_t len = std::min<size_t>(kStrip, b1 - cb);
        bool has_acc = false;

        auto accumulate_block = [&](uint32_t row_off, uint32_t blk_log, uint32_t weight) noexcept {
            if (weight == 0u) {
                return;
            }
            const bool first = !has_acc;
            const size_t row_byte_off = static_cast<size_t>(row_off) * src_stride;
            if (eval_tier == Tier::Tier8) {
                const uint8_t z8 = static_cast<uint8_t>(z);
                const uint8_t c8 = static_cast<uint8_t>(weight);
                kt.eval_subcoset_small_gf8(tmp[0], kStrip, src_p[g] + row_byte_off + cb, src_stride,
                                           blk_log, sub_log_n, 0u, z8, kEvalNoShortening, 0u, len);
                for (uint32_t row = 0u; row < m; ++row) {
                    uint8_t* const dq = cache_p[g] + static_cast<size_t>(row) * cache_stride + cb;
                    const uint8_t* const sq = tmp[0] + static_cast<size_t>(row) * kStrip;
                    if (first) {
                        if (c8 == 1u) std::memcpy(dq, sq, len);
                        else kt.scale_gf8(dq, sq, c8, len);
                    } else if (c8 == 1u) {
                        kt.xor_buf(dq, sq, len);
                    } else {
                        kt.mul_add_gf8(dq, sq, c8, len);
                    }
                }
            } else if (eval_tier == Tier::Tier16) {
                const uint32_t q0 = g * 2u;
                const uint16_t z16 = static_cast<uint16_t>(z);
                const uint16_t c16 = static_cast<uint16_t>(weight);
                kt.eval_subcoset_small_gf16(
                    make_slab2(tmp[0], tmp[1], kStrip),
                    make_const_slab2(src_p[q0] + row_byte_off + cb,
                                     src_p[q0 + 1u] + row_byte_off + cb, src_stride),
                    blk_log, sub_log_n, 0u, z16, kEvalNoShortening, 0u, len);
                for (uint32_t row = 0u; row < m; ++row) {
                    const size_t doff = static_cast<size_t>(row) * cache_stride + cb;
                    const size_t toff = static_cast<size_t>(row) * kStrip;
                    scale_or_mac_2plane_gf16(kt, first, cache_p[q0] + doff,
                                             cache_p[q0 + 1u] + doff, tmp[0] + toff, tmp[1] + toff,
                                             c16, len);
                }
            } else {
                kt.eval_subcoset_small_gf32(
                    make_slab4(tmp[0], tmp[1], tmp[2], tmp[3], kStrip),
                    make_const_slab4(src_p[0] + row_byte_off + cb, src_p[1] + row_byte_off + cb,
                                     src_p[2] + row_byte_off + cb, src_p[3] + row_byte_off + cb,
                                     src_stride),
                    blk_log, sub_log_n, 0u, z, kEvalNoShortening, 0u, len);
                for (uint32_t row = 0u; row < m; ++row) {
                    const size_t doff = static_cast<size_t>(row) * cache_stride + cb;
                    const size_t toff = static_cast<size_t>(row) * kStrip;
                    scale_or_mac_4plane_for_tier(
                        kt, Tier::Tier32, first, cache_p[0] + doff, cache_p[1] + doff,
                        cache_p[2] + doff, cache_p[3] + doff, tmp[0] + toff, tmp[1] + toff,
                        tmp[2] + toff, tmp[3] + toff, weight, len);
                }
            }
            has_acc = true;
        };

        if (!short_active) {
            const uint32_t r = log_t - k;
            const uint32_t num_blks = uint32_t{1u} << r;
            for (uint32_t a = 0u; a < num_blks; ++a) {
                accumulate_block(a << k, k, eval_high_weight(a, r, tw + k, eval_tier));
            }
        } else {
            const uint32_t p = log_t - 1u;
            const uint32_t h = uint32_t{1u} << p;
            const uint32_t q_dim = shortened_log_q;
            const uint32_t q_rows = uint32_t{1u} << q_dim;
            const uint32_t r_h = p - k;
            const uint32_t p_h = uint32_t{1u} << r_h;
            if (q_dim >= k) {
                const uint32_t k_q = uint32_t{1u} << (q_dim - k);
                const uint32_t overlap_base = p_h - k_q;
                for (uint32_t a = 0u; a < p_h; ++a) {
                    uint32_t w = (alpha == 0u) ? 0u
                                               : field_mul_for_tier(
                                                     eval_tier, alpha,
                                                     eval_high_weight(a, r_h, tw + k, eval_tier));
                    if (a >= overlap_base && gamma != 0u) {
                        const uint32_t wb =
                            eval_high_weight(a - overlap_base, r_h, tw + k, eval_tier);
                        if (wb != 0u) {
                            w ^= field_mul_for_tier(eval_tier, gamma, wb);
                        }
                    }
                    accumulate_block(a << k, k, w);
                }
                if (gamma != 0u) {
                    for (uint32_t b = 0u; b < k_q; ++b) {
                        const uint32_t wb = eval_high_weight(b, r_h, tw + k, eval_tier);
                        if (wb != 0u) {
                            accumulate_block((2u * h - q_rows) + (b << k), k,
                                             field_mul_for_tier(eval_tier, gamma, wb));
                        }
                    }
                }
            } else {
                if (alpha != 0u) {
                    for (uint32_t a = 0u; a < p_h; ++a) {
                        const uint32_t wa = eval_high_weight(a, r_h, tw + k, eval_tier);
                        if (wa != 0u) {
                            accumulate_block(a << k, k, field_mul_for_tier(eval_tier, alpha, wa));
                        }
                    }
                }
                if (gamma != 0u) {
                    accumulate_block(h - q_rows, q_dim, gamma);
                    accumulate_block(2u * h - q_rows, q_dim, gamma);
                }
            }
        }

        if (!has_acc) {
            for (uint32_t row = 0u; row < m; ++row) {
                const size_t doff = static_cast<size_t>(row) * cache_stride + cb;
                for (uint32_t q = 0u; q < pl; ++q) {
                    std::memset(cache_p[q_beg + q] + doff, 0, len);
                }
            }
        }
    }
}

// Single-point evaluation directly from canonical rebased `epoch_dual_[0..1]`
// (always passes `kEvalNoShortening` per G1; supports arbitrary unaligned `+ plane_bytes` split;
// enforces `parallel_min_slab_bytes` and routes non-native/crossover ISAs to legacy `fft_subcoset_gf16`).
inline void eval_point_epoch_dual_to_planes(const KernelTable& kt,
                                            const FountainConfig& cfg,
                                            uint8_t* const epoch_dual[2],
                                            size_t dual_bytes,
                                            size_t dual_simd_bytes,
                                            size_t dual_stride,
                                            uint8_t* const out_p[4],
                                            size_t packet_bytes,
                                            size_t plane_bytes,
                                            uint32_t epoch_rows,
                                            uint32_t epoch_log_rows,
                                            uint32_t coord,
                                            Workspace& scratch,
                                            const ParallelForFn& parallel_for) noexcept {
    // Novel-basis stage collapse for low in-epoch offsets: u = coord & 0xFFFF < 2^d implies
    // omega16(u) in V_d = ker(s_d), so X_k(omega16(u)) == 0 for all k >= 2^d!
    const uint32_t u = coord & 0xFFFFu;
    if (u == 0u) {
        std::memcpy(out_p[0], epoch_dual[0], plane_bytes);
        std::memcpy(out_p[1], epoch_dual[1], plane_bytes);
        std::memcpy(out_p[2], epoch_dual[0] + plane_bytes, plane_bytes);
        std::memcpy(out_p[3], epoch_dual[1] + plane_bytes, plane_bytes);
        return;
    }
    const uint32_t eff_log = std::min<uint32_t>(epoch_log_rows, floor_log2(u) + 1u);
    const uint32_t eff_rows = uint32_t{1u} << eff_log;
    const uint32_t eff_threads = effective_parallel_threads(
        parallel_for, cfg, checked_footprint_u64(eff_rows, packet_bytes), true);
    const size_t min_slab = effective_min_slab_bytes(cfg);
    const GroupColParPlan par =
        plan_group_col_parallel(2u, 2u, plane_bytes, eff_threads, min_slab);
    const bool has_native = isa_has_native_eval_point(kt, Tier::Tier16);

    // On Avx512Gfni 1T high-offset large-domain (`eff_rows >= 4096`) small/MTU (`plane_bytes < 1024`),
    // single-pass `dual_stride` `fft_subcoset_gf16` beats 2x `plane_bytes` DRAM sweeps of `eval_point_gf16`
    // (`274` vs `357 us`); low-offset (`eff_log + 2 <= epoch_log_rows`), MT, `eff_rows <= 2048`, and large `S`
    // stay on zero-scratch W-1 (`510x` on low-offset!).
    const bool avx512gfni_1t_hi_legacy =
        (kt.isa == IsaLevel::Avx512Gfni) && (par.workers <= size_t{1u}) &&
        (eff_log + 2u > epoch_log_rows) && (eff_rows >= uint32_t{4096u}) &&
        (plane_bytes < size_t{1024u});
    if (has_native && !avx512gfni_1t_hi_legacy &&
        (par.workers >= size_t{2u} || (eff_log + 2u <= epoch_log_rows) ||
         use_w1_eval_point_1t(kt, Tier::Tier16, eff_rows, false, plane_bytes, coord))) {
        const uint16_t eval_pt16 = omega16(static_cast<uint16_t>(u));
        auto run_pair_range = [&](uint32_t pair, size_t b0, size_t b1) noexcept {
            const uint32_t q0 = pair * 2u;
            const size_t src_off = static_cast<size_t>(pair) * plane_bytes;
            kt.eval_point_gf16(out_p[q0], out_p[q0 + 1u],
                               make_const_slab2(epoch_dual[0] + src_off, epoch_dual[1] + src_off,
                                                dual_stride),
                               eff_log, eval_pt16, kEvalNoShortening, b0, b1);
        };

        if (par.workers <= size_t{1u}) {
            run_pair_range(0u, 0u, plane_bytes);
            run_pair_range(1u, 0u, plane_bytes);
            return;
        }

        const size_t total_tasks = size_t{2u} * par.slabs_per_grp;
        const size_t l_q = par.num_lines / par.slabs_per_grp;
        const size_t l_r = par.num_lines % par.slabs_per_grp;
        const size_t t_q = total_tasks / par.workers;
        const size_t t_r = total_tasks % par.workers;
        parallel_for.run(size_t{0u}, par.workers, [&](size_t cb, size_t ce) noexcept {
            for (size_t c = cb; c < ce; ++c) {
                const size_t tb = c * t_q + std::min<size_t>(c, t_r);
                const size_t te = (c + 1u) * t_q + std::min<size_t>(c + 1u, t_r);
                for (size_t t = tb; t < te; ++t) {
                    const uint32_t pair = static_cast<uint32_t>(t / par.slabs_per_grp);
                    const size_t s = t % par.slabs_per_grp;
                    const size_t lb = s * l_q + std::min<size_t>(s, l_r);
                    const size_t le = (s + 1u) * l_q + std::min<size_t>(s + 1u, l_r);
                    const size_t b0 = lb * kCacheLineBytes;
                    const size_t b1 =
                        (s + 1u == par.slabs_per_grp) ? plane_bytes : (le * kCacheLineBytes);
                    run_pair_range(pair, b0, b1);
                }
            }
        });
        return;
    }

    // Legacy native-SIMD `fft_subcoset_gf16` fallback on `epoch_dual_` (scratch preflighted).
    // `eff_log <= epoch_log_rows` is guaranteed above; when `eff_log < epoch_log_rows`,
    // `u < 2^eff_log < epoch_rows` -> `local_blk == 0`, `shift16 == 0`, accelerating Ssse3/Avx128/Neon too!
    Workspace::Scope dual_scope(scratch);
    const size_t half_m = static_cast<size_t>(uint32_t{1u} << (eff_log - 1u));
    const size_t dual_plane_sz = half_m * dual_stride;
    uint8_t* const d0 =
        static_cast<uint8_t*>(scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
    uint8_t* const d1 =
        static_cast<uint8_t*>(scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
    if (d0 != nullptr && d1 != nullptr) {
        const uint32_t local_blk =
            (eff_log < epoch_log_rows)
                ? 0u
                : ((epoch_log_rows < 16u) ? (u >> epoch_log_rows) : 0u);
        const uint32_t local_off = (eff_log < epoch_log_rows) ? u : (coord & (epoch_rows - 1u));
        const uint16_t shift16 =
            (local_blk != 0u && epoch_log_rows < 16u)
                ? omega16(static_cast<uint16_t>(local_blk << epoch_log_rows))
                : uint16_t{0u};
        const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes, dual_simd_bytes, dual_stride);
        kt.fft_subcoset_gf16(make_slab2(d0, d1, dual_stride),
                             make_const_slab2(epoch_dual[0], epoch_dual[1], dual_stride), eff_log,
                             0u, local_off, shift16, 0u, dual_wb);
        std::memcpy(out_p[0], d0, plane_bytes);
        std::memcpy(out_p[1], d1, plane_bytes);
        std::memcpy(out_p[2], d0 + plane_bytes, plane_bytes);
        std::memcpy(out_p[3], d1 + plane_bytes, plane_bytes);
    }
}

// Cand P5 (Wave C-4): Zero-scratch high-stage-GF8 packed <= 16-row subcoset fill directly into
// `cache_plane_[0..3]` from canonical rebased `epoch_dual_[0..1]` (0 Workspace scratch HWM!).
inline void eval_subcoset_p5_epoch_dual(const KernelTable& kt,
                                        const FountainConfig& cfg,
                                        uint8_t* const epoch_dual[2],
                                        size_t dual_stride,
                                        uint8_t* const cache_p[4],
                                        size_t cache_stride,
                                        size_t packet_bytes,
                                        size_t plane_bytes,
                                        uint32_t epoch_rows,
                                        uint32_t epoch_log_rows,
                                        uint32_t sub_log_n,
                                        uint32_t local_sub_off,
                                        uint16_t shift16,
                                        const ParallelForFn& parallel_for) noexcept {
    const uint32_t eff_threads = effective_parallel_threads(
        parallel_for, cfg, checked_footprint_u64(epoch_rows, packet_bytes), true);
    const size_t min_slab = effective_min_slab_bytes(cfg);
    const GroupColParPlan par =
        plan_group_col_parallel(2u, 2u, plane_bytes, eff_threads, min_slab);

    const uint16_t z16 =
        static_cast<uint16_t>(shift16 ^ omega16(static_cast<uint16_t>(local_sub_off)));

    // Compute Artin-Schreier stage twiddles w_s = s_s(z16) for s in [0, epoch_log_rows).
    // For all s >= 8, w_s lies strictly in GF(2^8) (w_s < 256).
    uint16_t tw[16]{};
    tw[0] = z16;
    for (uint32_t s = 0u; s + 1u < epoch_log_rows; ++s) {
        tw[s + 1u] = static_cast<uint16_t>(gf16_square(tw[s]) ^ tw[s]);
    }

    const uint32_t split_log = std::min<uint32_t>(epoch_log_rows, 8u);
    const uint32_t hi_bits = (epoch_log_rows > 8u) ? (epoch_log_rows - 8u) : 0u;
    const uint32_t mid_bits = (split_log > sub_log_n) ? (split_log - sub_log_n) : 0u;
    const uint32_t num_hi = uint32_t{1u} << hi_bits;
    const uint32_t num_mid = uint32_t{1u} << mid_bits;

    uint8_t alpha8[256]{};
    alpha8[0] = 1u;
    for (uint32_t b = 0u; b < hi_bits; ++b) {
        const uint32_t half = uint32_t{1u} << b;
        const uint8_t wb = static_cast<uint8_t>(tw[8u + b]);
        if (wb == 0u) {
            std::memset(alpha8 + half, 0, half);
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                alpha8[half + i] = gf8_mul(alpha8[i], wb);
            }
        }
    }
    uint32_t nz_a[256]{};
    uint8_t nz_alpha8[256]{};
    uint32_t nz_a_cnt = 0u;
    for (uint32_t a = 0u; a < num_hi; ++a) {
        if (alpha8[a] != 0u) {
            nz_a[nz_a_cnt] = a;
            nz_alpha8[nz_a_cnt] = alpha8[a];
            ++nz_a_cnt;
        }
    }

    uint16_t beta16[256]{};
    beta16[0] = 1u;
    for (uint32_t b = 0u; b < mid_bits; ++b) {
        const uint32_t half = uint32_t{1u} << b;
        const uint16_t wb = tw[sub_log_n + b];
        if (wb == 0u) {
            std::memset(beta16 + half, 0, static_cast<size_t>(half) * sizeof(uint16_t));
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                beta16[half + i] = gf16_mul_log(beta16[i], wb);
            }
        }
    }
    uint32_t nz_u[256]{};
    uint16_t nz_beta16[256]{};
    uint32_t nz_u_cnt = 0u;
    for (uint32_t u = 0u; u < num_mid; ++u) {
        if (beta16[u] != 0u) {
            nz_u[nz_u_cnt] = u;
            nz_beta16[nz_u_cnt] = beta16[u];
            ++nz_u_cnt;
        }
    }

    if (par.workers <= size_t{1u}) {
        const size_t dual_bytes = size_t{2u} * plane_bytes;
        if (dual_bytes == dual_stride && dual_stride <= size_t{3072u}) {
            eval_subcoset_p5_epoch_dual_packed(kt, epoch_dual, dual_stride, cache_p, cache_stride,
                                               plane_bytes, sub_log_n, z16, nz_a, nz_alpha8,
                                               nz_a_cnt, nz_u, nz_beta16, nz_u_cnt);
            return;
        }
        eval_subcoset_p5_epoch_dual_range(kt, epoch_dual[0], epoch_dual[1], dual_stride,
                                          cache_p[0], cache_p[1], cache_stride, sub_log_n, z16,
                                          nz_a, nz_alpha8, nz_a_cnt, nz_u, nz_beta16, nz_u_cnt,
                                          0u, plane_bytes);
        eval_subcoset_p5_epoch_dual_range(kt, epoch_dual[0] + plane_bytes,
                                          epoch_dual[1] + plane_bytes, dual_stride, cache_p[2],
                                          cache_p[3], cache_stride, sub_log_n, z16, nz_a,
                                          nz_alpha8, nz_a_cnt, nz_u, nz_beta16, nz_u_cnt, 0u,
                                          plane_bytes);
        return;
    }

    auto run_pair_range = [&](uint32_t pair, size_t b0, size_t b1) noexcept {
        const uint32_t q0 = pair * 2u;
        const size_t src_off = static_cast<size_t>(pair) * plane_bytes;
        eval_subcoset_p5_epoch_dual_range(kt, epoch_dual[0] + src_off, epoch_dual[1] + src_off,
                                          dual_stride, cache_p[q0], cache_p[q0 + 1u], cache_stride,
                                          sub_log_n, z16, nz_a, nz_alpha8, nz_a_cnt, nz_u,
                                          nz_beta16, nz_u_cnt, b0, b1);
    };

    const size_t total_tasks = size_t{2u} * par.slabs_per_grp;
    const size_t l_q = par.num_lines / par.slabs_per_grp;
    const size_t l_r = par.num_lines % par.slabs_per_grp;
    const size_t t_q = total_tasks / par.workers;
    const size_t t_r = total_tasks % par.workers;
    parallel_for.run(size_t{0u}, par.workers, [&](size_t cb, size_t ce) noexcept {
        for (size_t c = cb; c < ce; ++c) {
            const size_t tb = c * t_q + std::min<size_t>(c, t_r);
            const size_t te = (c + 1u) * t_q + std::min<size_t>(c + 1u, t_r);
            for (size_t t = tb; t < te; ++t) {
                const uint32_t pair = static_cast<uint32_t>(t / par.slabs_per_grp);
                const size_t s = t % par.slabs_per_grp;
                const size_t lb = s * l_q + std::min<size_t>(s, l_r);
                const size_t le = (s + 1u) * l_q + std::min<size_t>(s + 1u, l_r);
                const size_t b0 = lb * kCacheLineBytes;
                const size_t b1 =
                    (s + 1u == par.slabs_per_grp) ? plane_bytes : (le * kCacheLineBytes);
                run_pair_range(pair, b0, b1);
            }
        }
    });
}

// Cand P5: Zero-scratch <= 16-row subcoset fill directly into `cache_plane_[0..3]` from
// immutable `plane_[0..3]` (passes `shortened_log_q` — kernel gates 1d+P5 on `sub_log_n <= q`).
inline void eval_subcoset_p5_planes(const KernelTable& kt,
                                    const FountainConfig& cfg,
                                    const uint8_t* const src_p[4],
                                    size_t src_stride,
                                    uint8_t* const cache_p[4],
                                    size_t cache_stride,
                                    size_t packet_bytes,
                                    size_t plane_bytes,
                                    uint32_t domain_t,
                                    uint32_t log_t,
                                    Tier base_tier,
                                    uint32_t blk,
                                    uint32_t sub_log_n,
                                    uint32_t sub_off,
                                    uint32_t shortened_log_q,
                                    const ParallelForFn& parallel_for) noexcept {
    const uint32_t blk_coord = blk << log_t;
    const Tier eval_tier = max_tier(base_tier, tier_for_coord(blk_coord));
    const uint32_t groups = tier_group_count(eval_tier);
    const uint32_t pl = 4u / groups;
    const bool short_active =
        (log_t >= 2u) && (shortened_log_q <= log_t - 2u) && (sub_log_n <= shortened_log_q);
    const uint32_t eff_rows =
        short_active ? ((domain_t >> 1u) + (uint32_t{1u} << shortened_log_q)) : domain_t;
    const uint32_t eff_threads = effective_parallel_threads(
        parallel_for, cfg, checked_footprint_u64(eff_rows, packet_bytes), true);
    const size_t min_slab = effective_min_slab_bytes(cfg);
    const GroupColParPlan par =
        plan_group_col_parallel(groups, pl, plane_bytes, eff_threads, min_slab);

    auto run_group_range = [&](uint32_t g, size_t b0, size_t b1) noexcept {
        const size_t rb = b1 - b0;
        const uint64_t active_b =
            static_cast<uint64_t>(eff_rows) *
            static_cast<uint64_t>(static_cast<size_t>(pl) * align_up(rb, kCacheLineBytes));
        const uint32_t k_cap = short_active ? (log_t - 2u) : (log_t - 1u);
        const bool use_l2_block =
            (log_t > sub_log_n) && (k_cap >= sub_log_n) &&
            (active_b > uint64_t{1024u} * uint64_t{1024u}) &&
            (rb > kCacheLineBytes || sub_log_n >= 3u);
        if (use_l2_block) {
            eval_subcoset_p5_l2_blocked_group(kt, src_p, src_stride, cache_p, cache_stride, log_t,
                                              eval_tier, g, blk_coord, sub_log_n, sub_off,
                                              shortened_log_q, b0, b1);
            return;
        }
        if (eval_tier == Tier::Tier8) {
            const uint8_t shift8 = omega8(static_cast<uint8_t>(blk_coord));
            kt.eval_subcoset_small_gf8(cache_p[g], cache_stride, src_p[g], src_stride, log_t,
                                       sub_log_n, sub_off, shift8, shortened_log_q, b0, b1);
        } else if (eval_tier == Tier::Tier16) {
            const uint32_t q0 = g * 2u;
            const uint16_t shift16 = omega16(static_cast<uint16_t>(blk_coord));
            kt.eval_subcoset_small_gf16(
                make_slab2(cache_p[q0], cache_p[q0 + 1u], cache_stride),
                make_const_slab2(src_p[q0], src_p[q0 + 1u], src_stride), log_t, sub_log_n, sub_off,
                shift16, shortened_log_q, b0, b1);
        } else {
            const uint32_t shift32 = omega32(blk_coord);
            kt.eval_subcoset_small_gf32(
                make_slab4(cache_p[0], cache_p[1], cache_p[2], cache_p[3], cache_stride),
                make_const_slab4(src_p[0], src_p[1], src_p[2], src_p[3], src_stride), log_t,
                sub_log_n, sub_off, shift32, shortened_log_q, b0, b1);
        }
    };

    if (par.workers <= size_t{1u}) {
        for (uint32_t g = 0u; g < groups; ++g) {
            run_group_range(g, 0u, plane_bytes);
        }
        return;
    }

    const size_t total_tasks = static_cast<size_t>(groups) * par.slabs_per_grp;
    const size_t l_q = par.num_lines / par.slabs_per_grp;
    const size_t l_r = par.num_lines % par.slabs_per_grp;
    const size_t t_q = total_tasks / par.workers;
    const size_t t_r = total_tasks % par.workers;
    parallel_for.run(size_t{0u}, par.workers, [&](size_t cb, size_t ce) noexcept {
        for (size_t c = cb; c < ce; ++c) {
            const size_t tb = c * t_q + std::min<size_t>(c, t_r);
            const size_t te = (c + 1u) * t_q + std::min<size_t>(c + 1u, t_r);
            for (size_t t = tb; t < te; ++t) {
                const uint32_t g = static_cast<uint32_t>(t / par.slabs_per_grp);
                const size_t s = t % par.slabs_per_grp;
                const size_t lb = s * l_q + std::min<size_t>(s, l_r);
                const size_t le = (s + 1u) * l_q + std::min<size_t>(s + 1u, l_r);
                const size_t b0 = lb * kCacheLineBytes;
                const size_t b1 =
                    (s + 1u == par.slabs_per_grp) ? plane_bytes : (le * kCacheLineBytes);
                run_group_range(g, b0, b1);
            }
        }
    });
}

// Partition wave[0..wave_count) into `num_workers <= min(max_workers, 128)` contiguous
// slices [t_begin[w], t_end[w]) such that EVERY worker emits at least `min_slab` payload
// bytes (returning 1 when fewer than 2 qualifying slices exist).
[[nodiscard]] inline size_t plan_coset_wave_workers(const CosetTask* wave,
                                                    size_t wave_count,
                                                    size_t packet_bytes,
                                                    size_t min_slab,
                                                    size_t max_workers,
                                                    size_t t_begin[128],
                                                    size_t t_end[128]) noexcept {
    if (wave_count < size_t{2u} || max_workers < size_t{2u}) {
        return size_t{1u};
    }
    const size_t cap_w = std::min<size_t>(max_workers, size_t{128u});
    const uint64_t min_slab64 = static_cast<uint64_t>(min_slab);

    size_t total_groups = 0u;
    uint64_t acc = 0u;
    for (size_t t = 0u; t < wave_count; ++t) {
        const uint32_t n_out = wave[t].want_end - wave[t].want_begin;
        const uint64_t tb = checked_footprint_u64(n_out, packet_bytes);
        acc = (tb > std::numeric_limits<uint64_t>::max() - acc)
                  ? std::numeric_limits<uint64_t>::max()
                  : (acc + tb);
        if (acc >= min_slab64) {
            ++total_groups;
            acc = 0u;
        }
    }
    if (total_groups < size_t{2u}) {
        return size_t{1u};
    }

    const size_t num_workers = std::min<size_t>(total_groups, cap_w);
    const size_t g_q = total_groups / num_workers;
    const size_t g_r = total_groups % num_workers;

    size_t cur_t = 0u;
    for (size_t w = 0u; w < num_workers; ++w) {
        t_begin[w] = cur_t;
        if (w + 1u == num_workers) {
            t_end[w] = wave_count;
            break;
        }
        const size_t want_g = g_q + ((w < g_r) ? size_t{1u} : size_t{0u});
        size_t got_g = 0u;
        uint64_t w_acc = 0u;
        while (cur_t < wave_count && got_g < want_g) {
            const uint32_t n_out = wave[cur_t].want_end - wave[cur_t].want_begin;
            const uint64_t tb = checked_footprint_u64(n_out, packet_bytes);
            w_acc = (tb > std::numeric_limits<uint64_t>::max() - w_acc)
                        ? std::numeric_limits<uint64_t>::max()
                        : (w_acc + tb);
            ++cur_t;
            if (w_acc >= min_slab64) {
                ++got_g;
                w_acc = 0u;
            }
        }
        t_end[w] = cur_t;
    }
    return num_workers;
}

// Pure stateless sub-coset wave evaluator shared by `emit_repair_batch(...) const` and
// non-`const` Path C. Takes ONLY immutable finalized geometry + polynomial planes and
// caller-owned scratch/outputs, so no mutable encoder field is even in scope.
inline void flush_coset_wave_stateless(const KernelTable& kt,
                                       const FountainConfig& cfg,
                                       const uint8_t* const src_p[4],
                                       uint32_t domain_t,
                                       uint32_t log_t,
                                       size_t packet_bytes,
                                       size_t plane_bytes,
                                       size_t row_stride,
                                       size_t wb,
                                       Tier base_tier,
                                       size_t w_tile,
                                       bool use_tiled_wave,
                                       uint8_t* const* out_ptrs,
                                       Workspace& scratch,
                                       const ParallelForFn& parallel_for,
                                       const CosetTask* wave,
                                       size_t& wave_count,
                                       Status& wave_status) noexcept {
    if (wave_count == 0u || !is_ok(wave_status)) {
        wave_count = 0u;
        return;
    }

    auto pack_task_outputs = [&](const CosetTask& task,
                                 uint8_t* const buf_p[4],
                                 const ParallelForFn& pack_pf) noexcept {
        const uint32_t n_out = task.want_end - task.want_begin;
        const uint32_t base_row = task.want_begin - task.sub_offset;
        const uint32_t blk_coord = task.blk << log_t;
        const Tier eval_tier = max_tier(base_tier, tier_for_coord(blk_coord));
        const size_t wire_len =
            (eval_tier == Tier::Tier8) ? packet_bytes : align_up(packet_bytes, size_t{4u});

        auto pack_range = [&](size_t b, size_t e) noexcept {
            for (size_t j = b; j < e; ++j) {
                const size_t row_off = (static_cast<size_t>(base_row) + j) * row_stride;
                fountain_pack_from_planes(buf_p[0] + row_off, buf_p[1] + row_off,
                                          buf_p[2] + row_off, buf_p[3] + row_off,
                                          packet_bytes, wire_len,
                                          out_ptrs[task.out_base_idx + j]);
            }
        };

        const uint64_t pack_footprint = checked_footprint_u64(n_out, wire_len);
        const uint32_t pack_threads =
            effective_parallel_threads(pack_pf, cfg, pack_footprint, true);
        const size_t pack_chunks =
            (n_out >= 4u)
                ? row_parallel_chunks(pack_threads, static_cast<size_t>(n_out), wire_len,
                                      effective_min_slab_bytes(cfg))
                : size_t{1u};
        if (pack_chunks >= size_t{2u}) {
            const size_t p_q = static_cast<size_t>(n_out) / pack_chunks;
            const size_t p_r = static_cast<size_t>(n_out) % pack_chunks;
            pack_pf.run(size_t{0u}, pack_chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t jb = cb * p_q + std::min<size_t>(cb, p_r);
                const size_t je = ce * p_q + std::min<size_t>(ce, p_r);
                pack_range(jb, je);
            });
        } else {
            pack_range(size_t{0u}, static_cast<size_t>(n_out));
        }
    };

    size_t max_rows = static_cast<size_t>(domain_t >> 1u);
    uint64_t total_wave_ops = 0u;
    Tier wave_max_tier = base_tier;
    for (size_t t = 0u; t < wave_count; ++t) {
        if (wave[t].sub_log_n == log_t) {
            max_rows = static_cast<size_t>(domain_t);
        }
        total_wave_ops += subcoset_cost(domain_t, wave[t].sub_log_n);
        wave_max_tier = max_tier(wave_max_tier, tier_for_coord(wave[t].blk << log_t));
    }
    const uint64_t wave_footprint =
        (total_wave_ops >
         std::numeric_limits<uint64_t>::max() / std::max<size_t>(size_t{1u}, packet_bytes))
            ? std::numeric_limits<uint64_t>::max()
            : (total_wave_ops * static_cast<uint64_t>(packet_bytes));
    const uint32_t eff_coset_threads =
        effective_parallel_threads(parallel_for, cfg, wave_footprint, false);
    const thresholds::ParallelPlan plan =
        thresholds::choose_parallel_plan(domain_t, packet_bytes,
                                         std::max<uint32_t>(1u, eff_coset_threads));

    const size_t bytes_per_worker = max_rows * row_stride * 4u;
    const size_t min_slab = effective_min_slab_bytes(cfg);
    const size_t max_slabs = std::max<size_t>(size_t{1u}, ceil_div_size(wb, min_slab));
    const uint32_t min_groups = tier_group_count(wave_max_tier);
    const size_t slab_parallelism = static_cast<size_t>(min_groups) * max_slabs;

    // Per Exp 6: prefer multi-coset parallelism for MTU/small-S packets (QuarterPlaneCosetBlock)
    // when byte-slab parallelism alone cannot saturate eff_coset_threads; prefer zero-barrier
    // Column-Slab for large S (>= 16 KB) where ColumnSlab256/512 wins 3.3x over Coset-Block!
    const bool prefer_coset_parallel =
        (plan.mode == thresholds::ParallelPartitionMode::QuarterPlaneCosetBlock) ||
        (slab_parallelism < static_cast<size_t>(eff_coset_threads));
    const bool try_coset_parallel =
        eff_coset_threads >= 2u &&
        wave_count >= 2u &&
        prefer_coset_parallel;

    const size_t aligned_rem = workspace_aligned_remaining(scratch, kWorkspaceAlignment);

    if (use_tiled_wave) {
        SERVAL_ENC_DIAG_INC(kEncDiagMinimalTiled);
        const size_t tile_bytes_per_worker = max_rows * w_tile * 4u;
        const size_t num_tiles = ceil_div_size(plane_bytes, w_tile);
        const size_t max_by_mem =
            (tile_bytes_per_worker > 0u) ? (aligned_rem / tile_bytes_per_worker) : size_t{0u};

        // 1. Multi-coset parallel over tiled workers (small/MTU S, multiple cosets).
        // Enforce `min_slab` payload bytes per worker via contiguous task grouping.
        if (try_coset_parallel && max_by_mem >= 2u) {
            Workspace::Scope par_scope(scratch);
            const size_t max_w = std::min<size_t>(
                static_cast<size_t>(eff_coset_threads),
                std::min<size_t>(max_by_mem, size_t{128u}));
            size_t slot_t_begin[128]{};
            size_t slot_t_end[128]{};
            const size_t num_workers = plan_coset_wave_workers(
                wave, wave_count, packet_bytes, min_slab, max_w, slot_t_begin, slot_t_end);
            if (num_workers >= 2u) {
                uint8_t* worker_p[128][4]{};
                bool all_ok = true;
                for (size_t w = 0u; w < num_workers; ++w) {
                    if (!alloc_plane_scratch(scratch, max_rows, w_tile, worker_p[w])) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    parallel_for.run(size_t{0u}, num_workers,
                                     [&](size_t wb_idx, size_t we_idx) noexcept {
                        for (size_t slot = wb_idx; slot < we_idx; ++slot) {
                            const size_t t_begin = slot_t_begin[slot];
                            const size_t t_end = slot_t_end[slot];
                            for (size_t t = t_begin; t < t_end; ++t) {
                                for (size_t sb = 0u; sb < plane_bytes; sb += w_tile) {
                                    const size_t len =
                                        std::min<size_t>(w_tile, plane_bytes - sb);
                                    eval_subcoset_tile_to_wire(
                                        kt, src_p, row_stride, worker_p[slot], w_tile,
                                        packet_bytes, plane_bytes, log_t, base_tier,
                                        wave[t], out_ptrs, sb, len);
                                }
                            }
                        }
                    });
                    wave_count = 0u;
                    return;
                }
            }
        }

        // 2. Column-tile parallel (large S, e.g. Minimal/const K=16384 S=65536 8T in 128 MiB!).
        // Partition full `w_tile` tiles across workers and absorb any partial tail tile into
        // the last worker so EVERY worker processes >= `min_bytes_per_tile_w` actual bytes.
        const size_t min_bytes_per_tile_w = std::max<size_t>(w_tile, min_slab);
        const size_t full_tiles = plane_bytes / w_tile;
        const size_t min_tiles_per_w = ceil_div_size(min_bytes_per_tile_w, w_tile);
        const size_t max_tile_workers =
            (min_tiles_per_w > 0u) ? (full_tiles / min_tiles_per_w) : size_t{0u};
        if (eff_coset_threads >= 2u && max_tile_workers >= 2u && max_by_mem >= 2u) {
            Workspace::Scope par_tile_scope(scratch);
            const size_t num_workers = std::min<size_t>(
                std::min<size_t>(max_tile_workers, static_cast<size_t>(eff_coset_threads)),
                std::min<size_t>(max_by_mem, size_t{128u}));
            if (num_workers >= 2u) {
                uint8_t* worker_p[128][4]{};
                bool all_ok = true;
                for (size_t w = 0u; w < num_workers; ++w) {
                    if (!alloc_plane_scratch(scratch, max_rows, w_tile, worker_p[w])) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    const size_t ti_q = full_tiles / num_workers;
                    const size_t ti_r = full_tiles % num_workers;
                    parallel_for.run(size_t{0u}, num_workers,
                                     [&](size_t wb_idx, size_t we_idx) noexcept {
                        for (size_t slot = wb_idx; slot < we_idx; ++slot) {
                            const size_t tb = slot * ti_q + std::min<size_t>(slot, ti_r);
                            const size_t te =
                                (slot + 1u == num_workers)
                                    ? num_tiles
                                    : ((slot + 1u) * ti_q + std::min<size_t>(slot + 1u, ti_r));
                            for (size_t t = 0u; t < wave_count; ++t) {
                                for (size_t ti = tb; ti < te; ++ti) {
                                    const size_t sb = ti * w_tile;
                                    const size_t len =
                                        std::min<size_t>(w_tile, plane_bytes - sb);
                                    eval_subcoset_tile_to_wire(
                                        kt, src_p, row_stride, worker_p[slot], w_tile,
                                        packet_bytes, plane_bytes, log_t, base_tier,
                                        wave[t], out_ptrs, sb, len);
                                }
                            }
                        }
                    });
                    wave_count = 0u;
                    return;
                }
            }
        }

        // 3. Single-worker tiled fallback (Minimal/const 1T: 16 MiB scratch at K=16384 S=65536!).
        Workspace::Scope single_tile_scope(scratch);
        uint8_t* tile_p[4] = {nullptr, nullptr, nullptr, nullptr};
        if (!alloc_plane_scratch(scratch, max_rows, w_tile, tile_p)) {
            wave_status = Status::WorkspaceTooSmall;
            wave_count = 0u;
            return;
        }
        for (size_t t = 0u; t < wave_count; ++t) {
            for (size_t sb = 0u; sb < plane_bytes; sb += w_tile) {
                const size_t len = std::min<size_t>(w_tile, plane_bytes - sb);
                eval_subcoset_tile_to_wire(
                    kt, src_p, row_stride, tile_p, w_tile, packet_bytes, plane_bytes,
                    log_t, base_tier, wave[t], out_ptrs, sb, len);
            }
        }
        wave_count = 0u;
        return;
    }

    if (try_coset_parallel) {
        Workspace::Scope par_scope(scratch);
        // Each worker allocates 4 planes of (max_rows * row_stride), which is an exact
        // multiple of kWorkspaceAlignment (64B), so aligned_rem / bytes_per_worker is exact.
        const size_t max_by_mem =
            (bytes_per_worker > 0u) ? (aligned_rem / bytes_per_worker) : size_t{0u};
        const size_t max_w = std::min<size_t>(
            static_cast<size_t>(eff_coset_threads),
            std::min<size_t>(max_by_mem, size_t{128u}));
        size_t slot_t_begin[128]{};
        size_t slot_t_end[128]{};
        const size_t num_workers = plan_coset_wave_workers(
            wave, wave_count, packet_bytes, min_slab, max_w, slot_t_begin, slot_t_end);

        if (num_workers >= 2u) {
            uint8_t* worker_p[128][4]{};
            bool all_ok = true;
            for (size_t w = 0u; w < num_workers; ++w) {
                if (!alloc_plane_scratch(scratch, max_rows, row_stride, worker_p[w])) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                parallel_for.run(size_t{0u}, num_workers,
                                 [&](size_t wb_idx, size_t we_idx) noexcept {
                    for (size_t slot = wb_idx; slot < we_idx; ++slot) {
                        const size_t t_begin = slot_t_begin[slot];
                        const size_t t_end = slot_t_end[slot];
                        for (size_t t = t_begin; t < t_end; ++t) {
                            eval_subcoset_planes(
                                kt, cfg, src_p, worker_p[slot], row_stride, packet_bytes, wb,
                                domain_t, log_t, base_tier,
                                wave[t].blk, wave[t].sub_log_n, wave[t].sub_offset,
                                ParallelForFn{});
                            pack_task_outputs(wave[t], worker_p[slot], ParallelForFn{});
                        }
                    }
                });
                wave_count = 0u;
                return;
            }
            // par_scope automatically rewinds scratch before single-buffer fallback.
        }
    }

    // Single scratch buffer + byte-slab / quarter-plane parallelism per coset.
    Workspace::Scope single_scope(scratch);
    uint8_t* buf_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!alloc_plane_scratch(scratch, max_rows, row_stride, buf_p)) {
        wave_status = Status::WorkspaceTooSmall;
        wave_count = 0u;
        return;
    }

    for (size_t t = 0u; t < wave_count; ++t) {
        eval_subcoset_planes(kt, cfg, src_p, buf_p, row_stride, packet_bytes, wb,
                             domain_t, log_t, base_tier,
                             wave[t].blk, wave[t].sub_log_n, wave[t].sub_offset,
                             parallel_for);
        pack_task_outputs(wave[t], buf_p, parallel_for);
    }
    wave_count = 0u;
}

// Check if K = 2^p + r qualifies for the V1-wire-exact 3B dyadic quotient setup fastpath:
//   p >= 10, 1 <= r <= 2^{p-3} (so Q = next_pow2(r) <= T_2 / 8).
[[nodiscard]] inline bool is_dyadic_quotient_k(uint32_t k,
                                               uint32_t domain_t,
                                               uint32_t log_t) noexcept {
    if (log_t < 11u || k >= domain_t) {
        return false;
    }
    const uint32_t t2 = domain_t >> 1u;
    if (k <= t2) {
        return false;
    }
    const uint32_t r = k - t2;
    return r <= (t2 >> 3u);
}

inline void pack_dual_row_to_wire(const uint8_t* d_lo,
                                  const uint8_t* d_hi,
                                  size_t plane_bytes,
                                  uint8_t* dst) noexcept {
    std::memcpy(dst, d_lo, plane_bytes);
    std::memcpy(dst + plane_bytes, d_hi, plane_bytes);
    std::memcpy(dst + size_t{2u} * plane_bytes, d_lo + plane_bytes, plane_bytes);
    std::memcpy(dst + size_t{3u} * plane_bytes, d_hi + plane_bytes, plane_bytes);
}

// L1d-fused 1/2/3-stage superset-zeta SOS transform on one plane slice:
//   y[j] <- XOR_{k >=_S j} y[k]  over strictly ascending bit positions `bits[0..nbits-1] < log2(rows)`.
// - `allow_3stage == true` (L2-hot inner tiles): groups 3 bits (8-row L1d-hot tuple -> 1.69x).
// - `allow_3stage == false` (outer L3-resident stages with compact stride <= 4096): groups 2 bits
//   (4-row L1d-hot tuple -> 1.58x, staying strictly inside 12-way L1d & HW prefetcher trackers).
inline void superset_zeta_stages_fused(const KernelTable& kt,
                                       uint8_t* p,
                                       size_t stride,
                                       uint32_t rows,
                                       const uint32_t* bits,
                                       uint32_t nbits,
                                       size_t len,
                                       bool allow_3stage) noexcept {
    uint32_t a = 0u;
    if (allow_3stage) {
        while (a + 2u < nbits) {
            const uint32_t s0 = uint32_t{1u} << bits[a];
            const uint32_t s1 = uint32_t{1u} << bits[a + 1u];
            const uint32_t s2 = uint32_t{1u} << bits[a + 2u];
            const size_t os0 = static_cast<size_t>(s0) * stride;
            const size_t os1 = static_cast<size_t>(s1) * stride;
            const size_t os2 = static_cast<size_t>(s2) * stride;
            for (uint32_t i3 = 0u; i3 < rows; i3 += (s2 << 1u)) {
                for (uint32_t i2 = 0u; i2 < s2; i2 += (s1 << 1u)) {
                    for (uint32_t i1 = 0u; i1 < s1; i1 += (s0 << 1u)) {
                        uint8_t* r0 = p + static_cast<size_t>(i3 + i2 + i1) * stride;
                        for (uint32_t i0 = 0u; i0 < s0; ++i0, r0 += stride) {
                            uint8_t* const r1 = r0 + os0;
                            uint8_t* const r2 = r0 + os1;
                            uint8_t* const r3 = r1 + os1;
                            uint8_t* const r4 = r0 + os2;
                            uint8_t* const r5 = r1 + os2;
                            uint8_t* const r6 = r2 + os2;
                            uint8_t* const r7 = r3 + os2;
                            kt.xor_buf(r0, r1, len);
                            kt.xor_buf(r2, r3, len);
                            kt.xor_buf(r0, r2, len);
                            kt.xor_buf(r1, r3, len);
                            kt.xor_buf(r4, r5, len);
                            kt.xor_buf(r6, r7, len);
                            kt.xor_buf(r4, r6, len);
                            kt.xor_buf(r5, r7, len);
                            kt.xor_buf(r0, r4, len);
                            kt.xor_buf(r1, r5, len);
                            kt.xor_buf(r2, r6, len);
                            kt.xor_buf(r3, r7, len);
                        }
                    }
                }
            }
            a += 3u;
        }
    }
    while (a + 1u < nbits) {
        const uint32_t s0 = uint32_t{1u} << bits[a];
        const uint32_t s1 = uint32_t{1u} << bits[a + 1u];
        const size_t os0 = static_cast<size_t>(s0) * stride;
        const size_t os1 = static_cast<size_t>(s1) * stride;
        for (uint32_t i2 = 0u; i2 < rows; i2 += (s1 << 1u)) {
            for (uint32_t i1 = 0u; i1 < s1; i1 += (s0 << 1u)) {
                uint8_t* r0 = p + static_cast<size_t>(i2 + i1) * stride;
                for (uint32_t i0 = 0u; i0 < s0; ++i0, r0 += stride) {
                    uint8_t* const r1 = r0 + os0;
                    uint8_t* const r2 = r0 + os1;
                    uint8_t* const r3 = r1 + os1;
                    kt.xor_buf(r0, r1, len);
                    kt.xor_buf(r2, r3, len);
                    kt.xor_buf(r0, r2, len);
                    kt.xor_buf(r1, r3, len);
                }
            }
        }
        a += 2u;
    }
    if (a < nbits) {
        const uint32_t step = uint32_t{1u} << bits[a];
        const uint32_t dbl = step << 1u;
        const size_t step_bytes = static_cast<size_t>(step) * stride;
        for (uint32_t base = 0u; base < rows; base += dbl) {
            uint8_t* rx = p + static_cast<size_t>(base) * stride;
            for (uint32_t off = 0u; off < step; ++off, rx += stride) {
                kt.xor_buf(rx, rx + step_bytes, len);
            }
        }
    }
}

// Cache-blocked superset-zeta SOS transform on one plane slice `[col_off, col_off + len)`:
//   y[j] <- XOR_{k >=_S j} y[k]  over bit positions S = active_bits[0..num_active-1].
// All 1-bit stages commute; tiling bits < tile_bits per L2-resident block with 3-stage L1d
// fusion and fusing compact-stride outer stages in 2-stage groups minimizes L2/L3 traffic.
inline void superset_zeta_plane_slice(const KernelTable& kt,
                                      uint8_t* plane_base,
                                      size_t stride,
                                      uint32_t rows,
                                      const uint32_t* active_bits,
                                      uint32_t num_active,
                                      size_t col_off,
                                      size_t len) noexcept {
    if (num_active == 0u || len == 0u) {
        return;
    }
    // Choose tile_rows = 2^tile_bits so tile_rows * len <= 768 KiB (fits inside 1 MiB L2).
    constexpr size_t kZetaL2Target = size_t{768u} * 1024u;
    const size_t max_tile_rows = std::max<size_t>(size_t{64u}, kZetaL2Target / len);
    const uint32_t tile_bits =
        std::min<uint32_t>(12u, floor_log2(static_cast<uint32_t>(
                                    std::min<size_t>(max_tile_rows, size_t{4096u}))));
    const uint32_t tile_rows = uint32_t{1u} << tile_bits;
    uint8_t* const p = plane_base + col_off;
    const bool compact_stride = (stride <= size_t{4096u});

    if (rows <= tile_rows) {
        if (compact_stride && (len <= size_t{2048u})) {
            superset_zeta_stages_fused(kt, p, stride, rows, active_bits, num_active, len, true);
        } else {
            for (uint32_t a = 0u; a < num_active; ++a) {
                const uint32_t step = uint32_t{1u} << active_bits[a];
                const uint32_t dbl = step << 1u;
                const size_t step_bytes = static_cast<size_t>(step) * stride;
                for (uint32_t base = 0u; base < rows; base += dbl) {
                    uint8_t* rx = p + static_cast<size_t>(base) * stride;
                    for (uint32_t off = 0u; off < step; ++off, rx += stride) {
                        kt.xor_buf(rx, rx + step_bytes, len);
                    }
                }
            }
        }
        return;
    }

    // Tile inner bits (< tile_bits) per L2-resident tile, then outer bits (>= tile_bits).
    uint32_t split_idx = 0u;
    while (split_idx < num_active && active_bits[split_idx] < tile_bits) {
        ++split_idx;
    }
    if (split_idx > 0u) {
        if (compact_stride && (len <= size_t{2048u})) {
            for (uint32_t tile_base = 0u; tile_base < rows; tile_base += tile_rows) {
                uint8_t* const tp = p + static_cast<size_t>(tile_base) * stride;
                superset_zeta_stages_fused(kt, tp, stride, tile_rows, active_bits, split_idx, len,
                                           true);
            }
        } else {
            for (uint32_t tile_base = 0u; tile_base < rows; tile_base += tile_rows) {
                uint8_t* const tp = p + static_cast<size_t>(tile_base) * stride;
                for (uint32_t a = 0u; a < split_idx; ++a) {
                    const uint32_t step = uint32_t{1u} << active_bits[a];
                    const uint32_t dbl = step << 1u;
                    const size_t step_bytes = static_cast<size_t>(step) * stride;
                    for (uint32_t base = 0u; base < tile_rows; base += dbl) {
                        uint8_t* rx = tp + static_cast<size_t>(base) * stride;
                        for (uint32_t off = 0u; off < step; ++off, rx += stride) {
                            kt.xor_buf(rx, rx + step_bytes, len);
                        }
                    }
                }
            }
        }
    }
    if (split_idx < num_active) {
        if (compact_stride && (len <= size_t{2048u})) {
            // Compact rows (e.g. MTU S=1408, stride=704): 2-stage L1d fusion cuts L3 passes 2x.
            superset_zeta_stages_fused(kt, p, stride, rows, active_bits + split_idx,
                                       num_active - split_idx, len, false);
        } else {
            // Wide multi-page rows (e.g. S=65536, stride=32832): 1-stage keeps 2-stream DTLB clean.
            for (uint32_t a = split_idx; a < num_active; ++a) {
                const uint32_t step = uint32_t{1u} << active_bits[a];
                const uint32_t dbl = step << 1u;
                const size_t step_bytes = static_cast<size_t>(step) * stride;
                for (uint32_t base = 0u; base < rows; base += dbl) {
                    uint8_t* rx = p + static_cast<size_t>(base) * stride;
                    for (uint32_t off = 0u; off < step; ++off, rx += stride) {
                        kt.xor_buf(rx, rx + step_bytes, len);
                    }
                }
            }
        }
    }
}

// Stack-only (~4.5 KiB, zero heap) scalar plan for novel-basis additive epoch translation
// P(X) -> P_b(Z) = P(b ^ Z) with b = omega32(epoch << 16), plus GF(2^16) outer folding
// T -> 65,536 for T > 65,536 (log_t in [17..24]).
struct AdditiveRebasePlan {
    uint32_t w_lo[256];
    uint32_t w_lo_inv[256];
    uint32_t w_hi[256];
    uint32_t w_hi_inv[256];
    uint32_t active_bits[16];
    uint32_t num_active = 0u;
    uint16_t outer_alpha[256];
    uint32_t outer_h = 1u;

    void init(uint32_t log_t, uint32_t log_m, uint32_t epoch) noexcept {
        init_shift(log_t, log_m, epoch, omega32(epoch << 16u), true);
    }

    // Direct additive shift plan for absolute epoch shift `b = omega32(epoch << 16)` from
    // `plane_` with `outer_h >= 1` (eligible `c = 0` incremental transitions use TensorSplitC0Plan;
    // see math.md:649-655 for the diagonal-zeta-diagonal translation identity).
    void init_shift(uint32_t log_t,
                    uint32_t log_m,
                    uint32_t epoch,
                    uint32_t b,
                    bool compute_outer) noexcept {
        const uint32_t eff_log_m = std::min<uint32_t>(log_m, 16u);
        uint32_t lam[16]{};
        uint32_t ilam[16]{};
        num_active = 0u;
        // Artin-Schreier recurrence s_0(b) = b, s_{i+1}(b) = s_i(b)^2 ^ s_i(b) (i < 16).
        uint32_t cur_s = b;
        for (uint32_t i = 0u; i < eff_log_m; ++i) {
            lam[i] = cur_s;
            if (cur_s != 0u) {
                ilam[i] = gf32_inv(cur_s);
                active_bits[num_active++] = i;
            }
            if (i + 1u < eff_log_m) {
                cur_s = gf32_square(cur_s) ^ cur_s;
            }
        }

        const auto& tbl = gf16_log_exp_tables();
        w_lo[0] = 1u;
        w_lo_inv[0] = 1u;
        const uint32_t lo_bits = std::min<uint32_t>(eff_log_m, 8u);
        for (uint32_t bit = 0u; bit < lo_bits; ++bit) {
            const uint32_t half = uint32_t{1u} << bit;
            const uint32_t lv = lam[bit];
            const uint32_t ilv = ilam[bit];
            if (lv == 0u) {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_lo[half + j] = w_lo[j];
                    w_lo_inv[half + j] = w_lo_inv[j];
                }
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_lo[half + j] = gf32_mul_log_with_tables(w_lo[j], lv, tbl);
                    w_lo_inv[half + j] = gf32_mul_log_with_tables(w_lo_inv[j], ilv, tbl);
                }
            }
        }

        w_hi[0] = 1u;
        w_hi_inv[0] = 1u;
        const uint32_t hi_bits = (eff_log_m > 8u) ? (eff_log_m - 8u) : 0u;
        for (uint32_t bit = 0u; bit < hi_bits; ++bit) {
            const uint32_t half = uint32_t{1u} << bit;
            const uint32_t lv = lam[8u + bit];
            const uint32_t ilv = ilam[8u + bit];
            if (lv == 0u) {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_hi[half + j] = w_hi[j];
                    w_hi_inv[half + j] = w_hi_inv[j];
                }
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_hi[half + j] = gf32_mul_log_with_tables(w_hi[j], lv, tbl);
                    w_hi_inv[half + j] = gf32_mul_log_with_tables(w_hi_inv[j], ilv, tbl);
                }
            }
        }

        outer_h = 1u;
        outer_alpha[0] = 1u;
        if (compute_outer && log_t > 16u) {
            const uint32_t h_log = std::min<uint32_t>(log_t - 16u, 8u);
            outer_h = uint32_t{1u} << h_log;
            uint16_t cur_s16 = omega16(static_cast<uint16_t>(epoch));
            for (uint32_t j = 0u; j < h_log; ++j) {
                const uint32_t half = uint32_t{1u} << j;
                for (uint32_t m = 0u; m < half; ++m) {
                    outer_alpha[half + m] = gf16_mul(outer_alpha[m], cur_s16);
                }
                if (j + 1u < h_log) {
                    cur_s16 = static_cast<uint16_t>(gf16_square(cur_s16) ^ cur_s16);
                }
            }
        }
    }
};

// Stack-only GF(2^16) high-factor plan for Theorem 3.1 c == 0 tensor-split rebase
// P_{E+1} = U_{lo}^{(0)}(v) o (D_{hi}^{-1} Z_{hi} D_{hi}) P_E:
//   Delta = v_{16} = 0x00010000 -> s_i(v_{16}) in GF(2^16) for ALL i >= 1 (GF(2^8) for i >= 9)!
struct TensorSplitC0Plan {
    uint16_t w_lo[256];
    uint16_t w_lo_inv[256];
    uint16_t w_hi[256];
    uint16_t w_hi_inv[256];
    uint32_t active_bits[16];
    uint32_t num_active = 0u;

    void init(uint32_t log_m) noexcept {
        const uint32_t eff_log_m = std::min<uint32_t>(log_m, 16u);
        uint16_t lam16[16]{};
        uint16_t ilam16[16]{};
        num_active = 0u;
        // s_1(v_{16}) = v^2 ^ v = kTower32Beta (0x2000) in GF(2^16)!
        uint16_t cur_s = kTower32Beta;
        for (uint32_t i = 1u; i < eff_log_m; ++i) {
            lam16[i] = cur_s;
            if (cur_s != 0u) {
                ilam16[i] = gf16_inv_log(cur_s);
                active_bits[num_active++] = i;
            }
            if (i + 1u < eff_log_m) {
                cur_s = static_cast<uint16_t>(gf16_square(cur_s) ^ cur_s);
            }
        }

        // Bit 0 is handled by U_{lo}^{(0)}(v); w_lo[0] = w_lo[1] = 1.
        w_lo[0] = 1u;
        w_lo_inv[0] = 1u;
        w_lo[1] = 1u;
        w_lo_inv[1] = 1u;
        const uint32_t lo_bits = std::min<uint32_t>(eff_log_m, 8u);
        for (uint32_t bit = 1u; bit < lo_bits; ++bit) {
            const uint32_t half = uint32_t{1u} << bit;
            const uint16_t lv = lam16[bit];
            const uint16_t ilv = ilam16[bit];
            if (lv == 0u) {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_lo[half + j] = w_lo[j];
                    w_lo_inv[half + j] = w_lo_inv[j];
                }
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_lo[half + j] = gf16_mul_log(w_lo[j], lv);
                    w_lo_inv[half + j] = gf16_mul_log(w_lo_inv[j], ilv);
                }
            }
        }

        w_hi[0] = 1u;
        w_hi_inv[0] = 1u;
        const uint32_t hi_bits = (eff_log_m > 8u) ? (eff_log_m - 8u) : 0u;
        for (uint32_t bit = 0u; bit < hi_bits; ++bit) {
            const uint32_t half = uint32_t{1u} << bit;
            const uint16_t lv = lam16[8u + bit];
            const uint16_t ilv = ilam16[8u + bit];
            if (lv == 0u) {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_hi[half + j] = w_hi[j];
                    w_hi_inv[half + j] = w_hi_inv[j];
                }
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    w_hi[half + j] = gf16_mul_log(w_hi[j], lv);
                    w_hi_inv[half + j] = gf16_mul_log(w_hi_inv[j], ilv);
                }
            }
        }
    }
};

struct IncrementalRebaseState;

struct EncoderAuxState {
    // Full policy (dfs_dual_): exact per-leaf evaluation bitmap (256 leaves) & multi-radix
    // expansion masks (3 levels, <= 32 groups/level) within active (dfs_epoch_, dfs_local_blk_).
    uint64_t dfs_leaf_eval[4]{};
    uint32_t dfs_lvl_mask[3]{};
    // NoDfs policy (epoch_dual_): exact in-place reversible multi-radix GF(2^8) wavefront masks
    // within active (wf_epoch, wf_local_blk).
    uint32_t wf_lvl_mask[3]{};
    uint32_t wf_epoch = 0u;
    uint32_t wf_local_blk = 0u;
    // Wave D F3-Alt opt-in incremental double-buffered epoch rebase state (nullptr when
    // cfg.incremental_epoch_rebase == false -> +0 B persistent workspace!).
    IncrementalRebaseState* inc_state = nullptr;
    uint16_t dfs_last_leaf = 0xFFFFu;
    bool wf_active = false;
};
static_assert(std::is_trivially_destructible_v<EncoderAuxState>);
static_assert(alignof(EncoderAuxState) <= kWorkspaceAlignment);
static_assert(sizeof(EncoderAuxState) <= size_t{128u});

[[nodiscard]] inline EncoderAuxState* encoder_aux(uint8_t* present_mask, uint32_t k) noexcept {
    if (present_mask == nullptr) {
        return nullptr;
    }
    const size_t mask_padded = align_up(static_cast<size_t>(k), kWorkspaceAlignment);
    return std::launder(reinterpret_cast<EncoderAuxState*>(present_mask + mask_padded));
}

inline void clear_wavefront_bits(EncoderAuxState* aux) noexcept {
    if (aux == nullptr) {
        return;
    }
    aux->wf_lvl_mask[0] = 0u;
    aux->wf_lvl_mask[1] = 0u;
    aux->wf_lvl_mask[2] = 0u;
    aux->wf_epoch = 0u;
    aux->wf_local_blk = 0u;
    aux->wf_active = false;
}

inline void clear_dfs_bits(EncoderAuxState* aux) noexcept {
    if (aux == nullptr) {
        return;
    }
    for (uint32_t w = 0u; w < 4u; ++w) {
        aux->dfs_leaf_eval[w] = 0ull;
    }
    aux->dfs_lvl_mask[0] = 0u;
    aux->dfs_lvl_mask[1] = 0u;
    aux->dfs_lvl_mask[2] = 0u;
    aux->dfs_last_leaf = 0xFFFFu;
}

[[nodiscard]] inline bool dfs_leaf_is_eval(const EncoderAuxState* aux, uint32_t leaf) noexcept {
    return (aux != nullptr && leaf < 256u) &&
           ((aux->dfs_leaf_eval[leaf >> 6u] & (uint64_t{1u} << (leaf & 63u))) != 0ull);
}

inline void dfs_leaf_mark_eval(EncoderAuxState* aux, uint32_t leaf) noexcept {
    if (aux != nullptr && leaf < 256u) {
        aux->dfs_leaf_eval[leaf >> 6u] |= (uint64_t{1u} << (leaf & 63u));
    }
}

[[nodiscard]] inline bool dfs_frontier_leaves_clean(const EncoderAuxState* aux,
                                                    uint32_t first_leaf,
                                                    uint32_t num_leaves) noexcept {
    if (aux == nullptr || first_leaf + num_leaves > 256u) {
        return false;
    }
    for (uint32_t i = 0u; i < num_leaves; ++i) {
        if (dfs_leaf_is_eval(aux, first_leaf + i)) {
            return false;
        }
    }
    return true;
}

inline void dfs_frontier_mark_eval(EncoderAuxState* aux,
                                   uint32_t first_leaf,
                                   uint32_t num_leaves) noexcept {
    if (aux == nullptr || first_leaf + num_leaves > 256u) {
        return;
    }
    for (uint32_t i = 0u; i < num_leaves; ++i) {
        dfs_leaf_mark_eval(aux, first_leaf + i);
    }
}

inline void dfs_mark_all_leaves_eval(EncoderAuxState* aux, uint32_t num_leaves) noexcept {
    if (aux == nullptr) {
        return;
    }
    for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t base = w << 6u;
        if (num_leaves <= base) {
            aux->dfs_leaf_eval[w] = 0ull;
        } else if (num_leaves - base >= 64u) {
            aux->dfs_leaf_eval[w] = ~uint64_t{0u};
        } else {
            aux->dfs_leaf_eval[w] = (uint64_t{1u} << (num_leaves - base)) - 1ull;
        }
    }
    aux->dfs_lvl_mask[0] = 0u;
    aux->dfs_lvl_mask[1] = 0u;
    aux->dfs_lvl_mask[2] = 0u;
    aux->dfs_last_leaf = 0xFFFFu;
}

[[nodiscard]] inline bool dfs_all_leaves_eval(const EncoderAuxState* aux,
                                              uint32_t num_leaves) noexcept {
    if (aux == nullptr || num_leaves == 0u) {
        return false;
    }
    for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t base = w << 6u;
        if (num_leaves <= base) {
            break;
        }
        const uint64_t want = (num_leaves - base >= 64u)
                                  ? ~uint64_t{0u}
                                  : ((uint64_t{1u} << (num_leaves - base)) - 1ull);
        if ((aux->dfs_leaf_eval[w] & want) != want) {
            return false;
        }
    }
    return true;
}

// Wave C-2.5 W-4 (1C+): Under `NoDfs` (`dfs_dual[0] == nullptr && epoch_dual[0] != nullptr`),
// `epoch_dual_` is idle during Tier-2 (`epoch == 0`, `9 <= log_t <= 15`, i.e. `512 <= T <= 32,768`).
// Lending `epoch_dual_` to Pair6 multi-radix DFS for `epoch == 0` adds +0 B RAM and preserves
// strict mutual exclusion: borrowing clears `epoch_valid_` and `aux->wf_active` (zero unwind),
// and any subsequent `epoch >= 1` call that triggers `ensure_epoch_dual_` clears `dfs_valid_`
// before reclaiming `epoch_dual_` via Direct Rebase from immutable `plane_[0..3]` (cold Path C /
// micro-cache calls leave borrowed epoch-0 state untouched).
[[nodiscard]] inline bool nodfs_borrows_epoch_dual_for_ep0(uint8_t* const dfs_dual[2],
                                                           uint8_t* const epoch_dual[2],
                                                           uint32_t log_t,
                                                           uint32_t epoch) noexcept {
    return (dfs_dual[0] == nullptr) && (epoch_dual[0] != nullptr) && (epoch == 0u) &&
           (log_t >= 9u) && (log_t <= 15u);
}

[[nodiscard]] inline uint8_t* const* active_dfs_buf_for_epoch(uint8_t* const dfs_dual[2],
                                                              uint8_t* const epoch_dual[2],
                                                              uint32_t log_t,
                                                              uint32_t epoch) noexcept {
    if (dfs_dual[0] != nullptr) {
        return dfs_dual;
    }
    if (nodfs_borrows_epoch_dual_for_ep0(dfs_dual, epoch_dual, log_t, epoch)) {
        return epoch_dual;
    }
    return nullptr;
}

// Guardrail 1 (#1358/#1360/#1364): Pure aligned-capacity preflight for NoDfs epoch-0 Pair6
// promotion in `emit_repair` / `emit_repair_planes` — matches `alloc_plane_scratch(T/2, row_stride)`
// byte-for-byte without mutating `scratch.used()` or inflating `scratch.high_water_mark()`.
[[nodiscard]] inline bool has_single_emit_scratch_cap(const Workspace& scratch,
                                                      uint32_t domain_t,
                                                      size_t row_stride) noexcept {
    return has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t >> 1u), row_stride);
}

// Multi-radix R8/R4/R2 outer GF(2^8) schedule for stages [leaf_log .. log_m - 1] (<= 3 levels,
// <= 32 groups/level, zero R16 register spills).
struct MultiRadixSchedule {
    uint32_t st_lo[3]{};
    uint32_t rad[3]{};
    uint32_t num_levels = 0u;
};

[[nodiscard]] inline MultiRadixSchedule build_multi_radix_schedule(
    uint32_t log_m, uint32_t leaf_log, bool prefer_r2_root = false) noexcept {
    MultiRadixSchedule s{};
    if (log_m <= leaf_log) {
        return s;
    }
    const uint32_t outer = log_m - leaf_log;
    if (prefer_r2_root && outer >= 2u && outer <= 4u) {
        // Tiny-S NoDfs (dual_bytes <= 64 B, M <= 4096): preserve 1-mul differential R2 root
        // retwiddle across frequent local_blk switches while keeping R4/R8 below (100%
        // ISA-independent schedule across Scalar..AVX512Gfni).
        s.num_levels = 2u;
        s.rad[0] = 1u;
        s.rad[1] = outer - 1u;
    } else {
        switch (outer) {
            case 1u: s.num_levels = 1u; s.rad[0] = 1u; break;
            case 2u: s.num_levels = 1u; s.rad[0] = 2u; break;
            case 3u: s.num_levels = 1u; s.rad[0] = 3u; break;
            case 4u: s.num_levels = 2u; s.rad[0] = 2u; s.rad[1] = 2u; break;
            case 5u: s.num_levels = 2u; s.rad[0] = 2u; s.rad[1] = 3u; break;
            case 6u: s.num_levels = 2u; s.rad[0] = 3u; s.rad[1] = 3u; break;
            case 7u: s.num_levels = 3u; s.rad[0] = 2u; s.rad[1] = 2u; s.rad[2] = 3u; break;
            default: s.num_levels = 3u; s.rad[0] = 2u; s.rad[1] = 3u; s.rad[2] = 3u; break;
        }
    }
    uint32_t cur = log_m;
    for (uint32_t lvl = 0u; lvl < s.num_levels; ++lvl) {
        cur -= s.rad[lvl];
        s.st_lo[lvl] = cur;
    }
    return s;
}

[[nodiscard]] inline MultiRadixSchedule build_nodfs_wavefront_schedule(
    uint32_t log_m, size_t dual_bytes) noexcept {
    const uint32_t leaf_log = std::min<uint32_t>(log_m, 8u);
    const bool prefer_r2_root = (dual_bytes <= kCacheLineBytes) && (log_m <= 12u);
    return build_multi_radix_schedule(log_m, leaf_log, prefer_r2_root);
}

constexpr size_t kFrontierL3MaxBytes = size_t{16u} * 1024u * 1024u;

[[nodiscard]] inline bool frontier_fits_l3_cap(uint32_t frontier_rows, size_t ds) noexcept {
    size_t one_p = 0u;
    size_t two_p = 0u;
    return checked_mul_size(static_cast<size_t>(frontier_rows), ds, one_p) &&
           checked_mul_size(one_p, size_t{2u}, two_p) && (two_p <= kFrontierL3MaxBytes);
}

// Wave D F3-Alt: Opt-in incremental double-buffered GF(2^16) Tier-3 epoch rebase & FFT state
// allocated inside caller persistent Workspace ONLY when `cfg.incremental_epoch_rebase == true`.
struct IncrementalRebaseState {
    struct ZetaPass {
        uint8_t b0 = 0u;
        uint8_t b1 = 0u;
        uint8_t nbits = 0u;         // 1 or 2 (or 1..6 when is_tile_pass != 0)
        uint8_t plane = 0u;         // 0 or 1
        uint8_t is_tile_pass = 0u;  // 1 => L2-tiled 3-stage fused superset_zeta_stages_fused
        uint8_t tile_log = 0u;      // tile_rows = 1 << tile_log when is_tile_pass != 0
        uint32_t tile_bits[8]{};    // bit positions < tile_log when is_tile_pass != 0
        uint32_t total_fibers = 0u;
        uint32_t fibers_per_step = 0u;
        uint32_t steps = 0u;
        uint32_t step_w = 1u;
    };

    // Pre-allocated persistent double buffers owned by caller's Workspace:
    //   - next_dual[0..1]     : M * dual_stride each (always allocated when inc_rebase active)
    //   - next_dfs_dual[0..1] : M * dual_stride each (allocated iff Full && 9 <= log_m < 16)
    uint8_t* next_dual[2] = {nullptr, nullptr};
    uint8_t* next_dfs_dual[2] = {nullptr, nullptr};
    bool has_inc_dfs = false;        // Full && 9 <= log_m < 16 (separate next_dfs_dual)
    bool fused_fft_in_next = false;  // Full && log_m == 16 (next_dual builds Rebase + FFT)

    // Cached rebase plans (initialized once per target epoch, zero heap):
    AdditiveRebasePlan plan{};
    TensorSplitC0Plan c0plan{};
    uint32_t nz_h[256]{};
    uint16_t nz_a[256]{};
    uint32_t nz_cnt = 0u;

    // Rebase (+ fused M=65536 FFT) incremental state machine:
    uint32_t target_epoch = 0u;
    uint32_t start_off = 0u;
    uint32_t deadline_off = 65536u;
    uint32_t pw_split_off = 0u;          // Piecewise-linear split (65536 - M) for has_inc_dfs
    uint64_t pw_weight_at_split = 0u;    // Target done_weight at pw_split_off
    bool active = false;
    bool rebase_ready = false;
    bool col_strip_mode = false;
    bool use_c0 = false;
    bool use_c0_oop = false;             // True when reading epoch_dual_ -> writing next_dual
    bool use_epoch_dual_for_rebase = false;
    bool wrote_canonical_to_epoch_dual = false;
    uint32_t col_strip_idx = 0u;
    uint32_t col_strip_total = 0u;
    uint32_t col_strip_bytes = 256u;
    uint32_t col_pre_chunks = 4u;
    uint32_t col_zeta_chunks = 2u;
    uint32_t col_post_chunks = 2u;
    uint32_t col_fft_chunks = 0u;
    uint32_t col_sub_per_strip = 8u;
    uint32_t col_w_pre = 10u;
    uint32_t col_w_zeta = 10u;
    uint32_t col_w_post = 8u;
    uint32_t col_w_fft = 10u;

    uint32_t blk_log = 8u;
    uint32_t blk_rows = 256u;
    uint32_t num_blks = 0u;
    uint32_t p2_sub_per_blk = 2u;
    uint8_t lo_bits[16]{};
    uint32_t n_lo = 0u;
    uint32_t hi_bits[16]{};
    uint32_t n_hi = 0u;

    ZetaPass zeta_passes[32]{};
    uint32_t num_zeta_passes = 0u;
    uint32_t phase0_steps = 0u;
    uint32_t phase1_steps = 0u;
    uint32_t phase2_steps = 0u;

    MultiRadixSchedule fft_sched{};
    bool fft_group_interleaved = false;
    uint32_t fft_outer_lvls = 0u;
    uint32_t fft_lvl_steps[3]{};
    uint32_t fft_lvl_fibers_per_step[3]{};
    uint32_t fft_num_groups = 0u;
    uint32_t fft_lvl1_steps_per_group = 0u;
    uint32_t fft_f_per_group = 0u;
    uint32_t fft_frontier_log = 8u;
    uint32_t fft_num_frontiers = 0u;
    uint32_t fft_strips_per_frontier = 1u;
    size_t fft_strip_w = 64u;
    uint32_t fft_leaf_steps = 0u;

    uint32_t w_p0 = 1u;
    uint32_t w_p2 = 1u;
    uint32_t w_p3_lvl[3]{1u, 1u, 1u};
    uint32_t w_p3_leaf = 1u;
    uint64_t total_weight = 0u;
    uint64_t done_weight = 0u;
    uint32_t cur_step = 0u;
    uint32_t total_steps = 0u;

    // Separate next_dfs_dual incremental FFT state machine (Full && 9 <= log_m < 16):
    uint32_t dfs_target_epoch = 0u;
    uint32_t dfs_target_local_blk = 0u;
    uint32_t dfs_start_in_blk = 0u;
    bool dfs_active = false;
    bool dfs_ready = false;
    bool dfs_src_is_plane0 = false;
    bool dfs_src_is_next_dual = false;
    uint32_t dfs_cur_step = 0u;
    uint32_t dfs_total_steps = 0u;
    MultiRadixSchedule dfs_sched{};
    bool dfs_group_interleaved = false;
    uint32_t dfs_outer_lvls = 0u;
    uint32_t dfs_lvl_steps[3]{};
    uint32_t dfs_lvl_fibers_per_step[3]{};
    uint32_t dfs_num_groups = 0u;
    uint32_t dfs_lvl1_steps_per_group = 0u;
    uint32_t dfs_f_per_group = 0u;
    uint32_t dfs_frontier_log = 8u;
    uint32_t dfs_num_frontiers = 0u;
    uint32_t dfs_strips_per_frontier = 1u;
    size_t dfs_strip_w = 64u;
    uint32_t dfs_leaf_steps = 0u;
    uint32_t dfs_w_lvl[3]{1u, 1u, 1u};
    uint32_t dfs_w_leaf = 1u;
    uint64_t dfs_total_weight = 0u;
    uint64_t dfs_done_weight = 0u;

    void reset_dfs_progress() noexcept {
        dfs_target_epoch = 0u;
        dfs_target_local_blk = 0u;
        dfs_start_in_blk = 0u;
        dfs_active = false;
        dfs_ready = false;
        dfs_src_is_plane0 = false;
        dfs_src_is_next_dual = false;
        dfs_group_interleaved = false;
        dfs_cur_step = 0u;
        dfs_total_steps = 0u;
        dfs_leaf_steps = 0u;
        dfs_total_weight = 0u;
        dfs_done_weight = 0u;
    }

    void reset_rebase_only() noexcept {
        target_epoch = 0u;
        start_off = 0u;
        deadline_off = 65536u;
        pw_split_off = 0u;
        pw_weight_at_split = 0u;
        active = false;
        rebase_ready = false;
        col_strip_mode = false;
        use_c0 = false;
        use_c0_oop = false;
        use_epoch_dual_for_rebase = false;
        wrote_canonical_to_epoch_dual = false;
        fft_group_interleaved = false;
        col_strip_idx = 0u;
        col_strip_total = 0u;
        num_zeta_passes = 0u;
        phase0_steps = 0u;
        phase1_steps = 0u;
        phase2_steps = 0u;
        fft_leaf_steps = 0u;
        total_weight = 0u;
        done_weight = 0u;
        cur_step = 0u;
        total_steps = 0u;
    }

    void reset_progress() noexcept {
        reset_rebase_only();
        reset_dfs_progress();
    }
};
static_assert(std::is_trivially_destructible_v<IncrementalRebaseState>);
static_assert(alignof(IncrementalRebaseState) <= kWorkspaceAlignment);

inline void reset_aux_runtime(EncoderAuxState* aux) noexcept {
    if (aux == nullptr) {
        return;
    }
    IncrementalRebaseState* const saved_inc = aux->inc_state;
    *aux = EncoderAuxState{};
    aux->inc_state = saved_inc;
    if (saved_inc != nullptr) {
        saved_inc->reset_progress();
    }
}

}  // namespace

// ============================================================================
// FountainEncoder Move Operations
// ============================================================================

FountainEncoder::FountainEncoder(FountainEncoder&& other) noexcept
    : plane_{other.plane_[0], other.plane_[1], other.plane_[2], other.plane_[3]},
      cache_plane_{other.cache_plane_[0], other.cache_plane_[1],
                   other.cache_plane_[2], other.cache_plane_[3]},
      epoch_dual_{other.epoch_dual_[0], other.epoch_dual_[1]},
      dfs_dual_{other.dfs_dual_[0], other.dfs_dual_[1]},
      present_mask_(other.present_mask_),
      k_(other.k_),
      domain_t_(other.domain_t_),
      log_t_(other.log_t_),
      packet_bytes_(other.packet_bytes_),
      plane_bytes_(other.plane_bytes_),
      simd_bytes_(other.simd_bytes_),
      row_stride_(other.row_stride_),
      dual_bytes_(other.dual_bytes_),
      dual_simd_bytes_(other.dual_simd_bytes_),
      dual_stride_(other.dual_stride_),
      added_count_(other.added_count_),
      folded_prefix_(other.folded_prefix_),
      cache_rows_(other.cache_rows_),
      cache_log_rows_(other.cache_log_rows_),
      cache_blk_(other.cache_blk_),
      cache_sub_offset_(other.cache_sub_offset_),
      cache_valid_(other.cache_valid_),
      epoch_rows_(other.epoch_rows_),
      epoch_log_rows_(other.epoch_log_rows_),
      epoch_cache_epoch_(other.epoch_cache_epoch_),
      epoch_valid_(other.epoch_valid_),
      dfs_leaf_log_(other.dfs_leaf_log_),
      dfs_epoch_(other.dfs_epoch_),
      dfs_local_blk_(other.dfs_local_blk_),
      dfs_next_leaf_(other.dfs_next_leaf_),
      dfs_valid_(other.dfs_valid_),
      last_t3_epoch_(other.last_t3_epoch_),
      last_t3_hits_(other.last_t3_hits_),
      base_tier_(other.base_tier_),
      active_tier_(other.active_tier_),
      emitted_repairs_(other.emitted_repairs_),
      config_(other.config_),
      initialized_(other.initialized_),
      finalized_(other.finalized_) {
    for (uint32_t q = 0u; q < 4u; ++q) {
        other.plane_[q] = nullptr;
        other.cache_plane_[q] = nullptr;
    }
    for (uint32_t p = 0u; p < 2u; ++p) {
        other.epoch_dual_[p] = nullptr;
        other.dfs_dual_[p] = nullptr;
    }
    other.present_mask_ = nullptr;
    other.k_ = 0u;
    other.domain_t_ = 0u;
    other.log_t_ = 0u;
    other.packet_bytes_ = 0u;
    other.plane_bytes_ = 0u;
    other.simd_bytes_ = 0u;
    other.row_stride_ = 0u;
    other.dual_bytes_ = 0u;
    other.dual_simd_bytes_ = 0u;
    other.dual_stride_ = 0u;
    other.added_count_ = 0u;
    other.folded_prefix_ = 0u;
    other.cache_rows_ = 0u;
    other.cache_log_rows_ = 0u;
    other.cache_blk_ = 0u;
    other.cache_sub_offset_ = 0u;
    other.cache_valid_ = false;
    other.epoch_rows_ = 0u;
    other.epoch_log_rows_ = 0u;
    other.epoch_cache_epoch_ = 0u;
    other.epoch_valid_ = false;
    other.dfs_leaf_log_ = 0u;
    other.dfs_epoch_ = 0u;
    other.dfs_local_blk_ = 0u;
    other.dfs_next_leaf_ = 0u;
    other.dfs_valid_ = false;
    other.last_t3_epoch_ = 0u;
    other.last_t3_hits_ = 0u;
    other.emitted_repairs_ = 0u;
    other.initialized_ = false;
    other.finalized_ = false;
}

FountainEncoder& FountainEncoder::operator=(FountainEncoder&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        plane_[q] = other.plane_[q];
        cache_plane_[q] = other.cache_plane_[q];
        other.plane_[q] = nullptr;
        other.cache_plane_[q] = nullptr;
    }
    for (uint32_t p = 0u; p < 2u; ++p) {
        epoch_dual_[p] = other.epoch_dual_[p];
        dfs_dual_[p] = other.dfs_dual_[p];
        other.epoch_dual_[p] = nullptr;
        other.dfs_dual_[p] = nullptr;
    }
    present_mask_ = other.present_mask_;
    k_ = other.k_;
    domain_t_ = other.domain_t_;
    log_t_ = other.log_t_;
    packet_bytes_ = other.packet_bytes_;
    plane_bytes_ = other.plane_bytes_;
    simd_bytes_ = other.simd_bytes_;
    row_stride_ = other.row_stride_;
    dual_bytes_ = other.dual_bytes_;
    dual_simd_bytes_ = other.dual_simd_bytes_;
    dual_stride_ = other.dual_stride_;
    added_count_ = other.added_count_;
    folded_prefix_ = other.folded_prefix_;
    cache_rows_ = other.cache_rows_;
    cache_log_rows_ = other.cache_log_rows_;
    cache_blk_ = other.cache_blk_;
    cache_sub_offset_ = other.cache_sub_offset_;
    cache_valid_ = other.cache_valid_;
    epoch_rows_ = other.epoch_rows_;
    epoch_log_rows_ = other.epoch_log_rows_;
    epoch_cache_epoch_ = other.epoch_cache_epoch_;
    epoch_valid_ = other.epoch_valid_;
    dfs_leaf_log_ = other.dfs_leaf_log_;
    dfs_epoch_ = other.dfs_epoch_;
    dfs_local_blk_ = other.dfs_local_blk_;
    dfs_next_leaf_ = other.dfs_next_leaf_;
    dfs_valid_ = other.dfs_valid_;
    last_t3_epoch_ = other.last_t3_epoch_;
    last_t3_hits_ = other.last_t3_hits_;
    base_tier_ = other.base_tier_;
    active_tier_ = other.active_tier_;
    emitted_repairs_ = other.emitted_repairs_;
    config_ = other.config_;
    initialized_ = other.initialized_;
    finalized_ = other.finalized_;

    other.present_mask_ = nullptr;
    other.k_ = 0u;
    other.domain_t_ = 0u;
    other.log_t_ = 0u;
    other.packet_bytes_ = 0u;
    other.plane_bytes_ = 0u;
    other.simd_bytes_ = 0u;
    other.row_stride_ = 0u;
    other.dual_bytes_ = 0u;
    other.dual_simd_bytes_ = 0u;
    other.dual_stride_ = 0u;
    other.added_count_ = 0u;
    other.folded_prefix_ = 0u;
    other.cache_rows_ = 0u;
    other.cache_log_rows_ = 0u;
    other.cache_blk_ = 0u;
    other.cache_sub_offset_ = 0u;
    other.cache_valid_ = false;
    other.epoch_rows_ = 0u;
    other.epoch_log_rows_ = 0u;
    other.epoch_cache_epoch_ = 0u;
    other.epoch_valid_ = false;
    other.dfs_leaf_log_ = 0u;
    other.dfs_epoch_ = 0u;
    other.dfs_local_blk_ = 0u;
    other.dfs_next_leaf_ = 0u;
    other.dfs_valid_ = false;
    other.last_t3_epoch_ = 0u;
    other.last_t3_hits_ = 0u;
    other.emitted_repairs_ = 0u;
    other.initialized_ = false;
    other.finalized_ = false;
    return *this;
}

// ============================================================================
// Workspace Requirement Estimators (Shared Checked Persistent Layout)
// ============================================================================

namespace {

constexpr uint32_t kDfsLeafLogMask = 0xFFu;
constexpr uint32_t kCachePolicyShift = 8u;

[[nodiscard]] inline bool valid_cache_policy(FountainCachePolicy policy) noexcept {
    return static_cast<uint8_t>(policy) <=
           static_cast<uint8_t>(FountainCachePolicy::Minimal);
}

struct PersistentLayout {
    uint32_t T = 0u;
    uint32_t log_t = 0u;
    size_t L = 0u;
    size_t L_simd = 0u;
    size_t row_stride = 0u;
    size_t one_plane = 0u;
    size_t mask_padded = 0u;
    size_t mask_and_aux_bytes = 0u;
    size_t dual_bytes = 0u;
    size_t dual_simd = 0u;
    size_t dual_stride = 0u;
    uint32_t cache_rows = 0u;
    size_t one_cache = 0u;
    uint32_t epoch_rows = 0u;
    uint32_t epoch_log_rows = 0u;
    size_t one_epoch_dual = 0u;
    uint32_t dfs_leaf_log = 0u;
    bool has_dfs = false;
    bool has_inc_rebase = false;
    bool has_inc_dfs = false;
    size_t inc_state_bytes = 0u;
    size_t total_bytes = 0u;
};

[[nodiscard]] inline bool compute_persistent_layout(uint32_t K,
                                                    size_t S,
                                                    const FountainConfig& cfg,
                                                    FountainCachePolicy policy,
                                                    PersistentLayout& out) noexcept {
    if (K == 0u || K > FountainEncoder::kMaxK || S == 0u ||
        S > (std::numeric_limits<size_t>::max() - kCacheLineBytes) ||
        !valid_parallel_min_slab_bytes(cfg.parallel_min_slab_bytes) ||
        !valid_cache_policy(policy)) {
        return false;
    }
    const uint32_t T = next_pow2(K);
    const uint32_t log_t = ceil_log2(K);
    const size_t L = quarter_plane_bytes(S);
    const size_t L_simd = quarter_plane_stride(S);
    const size_t row_stride = fountain_plane_row_stride(S);
    if (L == 0u || L_simd == 0u || row_stride == 0u) {
        return false;
    }

    size_t one_plane = 0u;
    size_t poly_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(T), row_stride, one_plane) ||
        !checked_mul_size(one_plane, size_t{4u}, poly_bytes)) {
        return false;
    }

    const size_t mask_padded = align_up(static_cast<size_t>(K), kWorkspaceAlignment);
    const size_t aux_bytes = align_up(sizeof(EncoderAuxState), kWorkspaceAlignment);
    size_t mask_and_aux_bytes = 0u;
    size_t total = 0u;
    if (mask_padded < static_cast<size_t>(K) || aux_bytes < sizeof(EncoderAuxState) ||
        !checked_add_size(mask_padded, aux_bytes, mask_and_aux_bytes) ||
        !checked_add_size(poly_bytes, mask_and_aux_bytes, total)) {
        return false;
    }

    const uint32_t cache_rows =
        (policy == FountainCachePolicy::Minimal) ? 0u : compute_emit_cache_rows(T, cfg);
    size_t one_cache = 0u;
    if (cache_rows > 0u) {
        size_t cache_bytes = 0u;
        if (!checked_mul_size(static_cast<size_t>(cache_rows), row_stride, one_cache) ||
            !checked_mul_size(one_cache, size_t{4u}, cache_bytes) ||
            !checked_add_size(total, cache_bytes, total)) {
            return false;
        }
    }

    // Lazy Dual-Group [P0|P2]/[P1|P3] epoch-rebased PhiLCH16 cache (M = min(T, 65536) rows)
    // and Full-policy out-of-place right-sibling DFS slot `dfs_dual_` (zero-restore, 0 scratch).
    size_t dual_bytes = 0u;
    size_t dual_simd = 0u;
    size_t dual_stride = 0u;
    uint32_t epoch_rows = 0u;
    uint32_t epoch_log_rows = 0u;
    size_t one_epoch_dual = 0u;
    bool has_dfs = false;
    bool has_inc_rebase = false;
    bool has_inc_dfs = false;
    size_t inc_state_bytes = 0u;
    uint32_t dfs_leaf_log = 0u;
    if (policy != FountainCachePolicy::Minimal) {
        if (!checked_mul_size(L, size_t{2u}, dual_bytes)) {
            return false;
        }
        dual_simd = align_up(dual_bytes, kSimdAlignment);
        dual_stride = alias_free_row_stride(dual_bytes, kCacheLineBytes);
        if (dual_simd == 0u || dual_stride == 0u) {
            return false;
        }
        epoch_rows = (log_t >= 1u) ? std::min<uint32_t>(T, uint32_t{65536u}) : 0u;
        epoch_log_rows = std::min<uint32_t>(log_t, 16u);
        has_dfs = (policy == FountainCachePolicy::Full) && (epoch_log_rows >= 5u);
        const bool has_ep0_borrow =
            (policy == FountainCachePolicy::NoDfs) && (log_t >= 9u) && (log_t <= 15u);
        dfs_leaf_log = (has_dfs || has_ep0_borrow) ? std::min<uint32_t>(epoch_log_rows, 8u) : 0u;
        if (epoch_rows > 0u) {
            size_t epoch_bytes = 0u;
            if (!checked_mul_size(static_cast<size_t>(epoch_rows), dual_stride, one_epoch_dual) ||
                !checked_mul_size(one_epoch_dual, size_t{2u}, epoch_bytes) ||
                !checked_add_size(total, epoch_bytes, total)) {
                return false;
            }
            if (has_dfs && !checked_add_size(total, epoch_bytes, total)) {
                return false;
            }
            if (cfg.incremental_epoch_rebase) {
                has_inc_rebase = true;
                has_inc_dfs = has_dfs && (epoch_log_rows >= 9u) && (epoch_log_rows < 16u);
                inc_state_bytes = align_up(sizeof(IncrementalRebaseState), kWorkspaceAlignment);
                if (inc_state_bytes < sizeof(IncrementalRebaseState) ||
                    !checked_add_size(total, inc_state_bytes, total) ||
                    !checked_add_size(total, epoch_bytes, total)) {
                    return false;
                }
                if (has_inc_dfs && !checked_add_size(total, epoch_bytes, total)) {
                    return false;
                }
            }
        }
    }

    // Alignment slack for initial bump pointer + per-allocation rounding.
    const size_t align_slack =
        has_inc_rebase ? (kWorkspaceAlignment * 16u) : (kWorkspaceAlignment * 10u);
    if (!checked_add_size(total, align_slack, total)) {
        return false;
    }

    out.T = T;
    out.log_t = log_t;
    out.L = L;
    out.L_simd = L_simd;
    out.row_stride = row_stride;
    out.one_plane = one_plane;
    out.mask_padded = mask_padded;
    out.mask_and_aux_bytes = mask_and_aux_bytes;
    out.dual_bytes = dual_bytes;
    out.dual_simd = dual_simd;
    out.dual_stride = dual_stride;
    out.cache_rows = cache_rows;
    out.one_cache = one_cache;
    out.epoch_rows = epoch_rows;
    out.epoch_log_rows = epoch_log_rows;
    out.one_epoch_dual = one_epoch_dual;
    out.dfs_leaf_log = dfs_leaf_log;
    out.has_dfs = has_dfs;
    out.has_inc_rebase = has_inc_rebase;
    out.has_inc_dfs = has_inc_dfs;
    out.inc_state_bytes = inc_state_bytes;
    out.total_bytes = total;
    return true;
}

}  // namespace

size_t FountainEncoder::required_workspace_bytes(uint32_t K,
                                                 size_t S,
                                                 const FountainConfig& cfg) noexcept {
    return required_workspace_bytes(K, S, cfg, FountainCachePolicy::Full);
}

size_t FountainEncoder::required_workspace_bytes(uint32_t K,
                                                 size_t S,
                                                 const FountainConfig& cfg,
                                                 FountainCachePolicy policy) noexcept {
    PersistentLayout layout{};
    return compute_persistent_layout(K, S, cfg, policy, layout) ? layout.total_bytes : size_t{0u};
}

size_t FountainEncoder::required_workspace_bytes(uint32_t K,
                                                 size_t S,
                                                 FountainCachePolicy policy) noexcept {
    return required_workspace_bytes(K, S, FountainConfig{}, policy);
}

size_t FountainEncoder::required_emit_scratch_bytes(uint32_t K,
                                                    size_t S,
                                                    uint32_t max_threads) noexcept {
    return required_emit_scratch_bytes(K, S, max_threads, FountainCachePolicy::Full);
}

size_t FountainEncoder::required_emit_scratch_bytes(uint32_t K,
                                                    size_t S,
                                                    uint32_t max_threads,
                                                    FountainCachePolicy policy) noexcept {
    if (K == 0u || K > kMaxK || S == 0u ||
        S > (std::numeric_limits<size_t>::max() - kCacheLineBytes) ||
        !valid_cache_policy(policy)) {
        return 0u;
    }
    const uint32_t T = next_pow2(K);
    const size_t L = quarter_plane_bytes(S);
    const size_t row_stride = fountain_plane_row_stride(S);
    if (L == 0u || row_stride == 0u) {
        return 0u;
    }

    // Decoupled from Full's 3x persistent workspace sum so Minimal callers on ILP32 never hit
    // false size_t overflow while still catching 4 * T * row_stride overflow even at K == 1.
    size_t one_plane = 0u;
    size_t one_4p = 0u;
    if (!checked_mul_size(static_cast<size_t>(T), row_stride, one_plane) ||
        !checked_mul_size(one_plane, size_t{4u}, one_4p)) {
        return 0u;
    }
    if (T <= 1u) {
        // Non-zero sentinel for valid K == 1 so `== 0` unambiguously means invalid/overflow.
        return kWorkspaceAlignment;
    }

    size_t one_dual = 0u;
    if (policy != FountainCachePolicy::Minimal) {
        size_t dual_bytes = 0u;
        if (!checked_mul_size(L, size_t{2u}, dual_bytes)) {
            return 0u;
        }
        const size_t dual_stride = alias_free_row_stride(dual_bytes, kCacheLineBytes);
        const uint32_t epoch_rows = std::min<uint32_t>(T, uint32_t{65536u});
        size_t one_epoch_dual = 0u;
        if (dual_stride == 0u ||
            !checked_mul_size(static_cast<size_t>(epoch_rows), dual_stride, one_epoch_dual) ||
            !checked_mul_size(one_epoch_dual, size_t{2u}, one_dual)) {
            return 0u;
        }
    }

    const uint32_t req_threads = (max_threads == 0u) ? 1u : max_threads;
    const size_t threads = static_cast<size_t>(std::min<uint32_t>(req_threads, 128u));
    size_t one_worker = (one_dual > one_4p) ? one_dual : one_4p;
    if (policy == FountainCachePolicy::Minimal) {
        // Minimal policy executes column-tiled subcoset transforms in `w_tile = min(row_stride, cap)`
        // (cap = 128 B for T >= 65536, 256 B otherwise), sizing each worker at 4 * T * w_tile bytes
        // (<= Full unconditionally; e.g. 16 MiB/worker for T=16384 S=65536 vs 1,028 MiB Full).
        const size_t w_tile = minimal_emit_tile_bytes(T, row_stride);
        size_t tile_plane = 0u;
        size_t tile_4p = 0u;
        if (!checked_mul_size(static_cast<size_t>(T), w_tile, tile_plane) ||
            !checked_mul_size(tile_plane, size_t{4u}, tile_4p)) {
            return 0u;
        }
        one_worker = (tile_4p < one_4p) ? tile_4p : one_4p;
    }
    size_t total = 0u;
    if (!checked_mul_size(one_worker, threads, total) ||
        !checked_add_size(total, kWorkspaceAlignment * 4u, total)) {
        return 0u;
    }
    return total;
}

size_t FountainEncoder::required_const_emit_scratch_bytes(uint32_t K,
                                                          size_t S,
                                                          uint32_t max_threads) noexcept {
    return required_emit_scratch_bytes(K, S, max_threads, FountainCachePolicy::Minimal);
}

size_t FountainEncoder::required_emit_set_scratch_bytes(uint32_t K,
                                                        size_t S,
                                                        uint32_t count,
                                                        uint32_t max_threads) noexcept {
    FountainConfig no_cache_cfg{};
    no_cache_cfg.single_emit_cache_rows = 0u;
    PersistentLayout layout{};
    if (!compute_persistent_layout(K, S, no_cache_cfg, FountainCachePolicy::Minimal, layout)) {
        return 0u;
    }
    if (count == 0u) {
        return 0u;
    }
    const uint32_t T = layout.T;
    if (T <= 1u) {
        // Non-zero sentinel for valid K == 1 (count > 0) so `== 0` means invalid/overflow/empty.
        return kWorkspaceAlignment;
    }
    const size_t L = layout.L;
    const size_t row_stride = layout.row_stride;
    const size_t cnt = static_cast<size_t>(count);
    const size_t max_u = (cnt < static_cast<size_t>(T)) ? cnt : static_cast<size_t>(T);

    // Minimum repair tier for this domain (repairs always live at coord >= T).
    const uint32_t min_planes = 4u / tier_group_count(tier_for_coord(T));
    const size_t req_threads = static_cast<size_t>(max_threads == 0u ? 1u : max_threads);

    size_t meta_items = 0u, meta_u32 = 0u, meta_groups = 0u, meta_total = 0u;
    if (!checked_mul_size(cnt, sizeof(EmitSetReqItem), meta_items) ||
        !checked_mul_size(cnt, sizeof(uint32_t), meta_u32) ||
        !checked_mul_size(cnt, sizeof(EmitSetBlockGroup), meta_groups)) {
        return 0u;
    }
    const size_t a_items = align_up(meta_items, kWorkspaceAlignment);
    const size_t a_u32 = align_up(meta_u32, kWorkspaceAlignment);
    const size_t a_groups = align_up(meta_groups, kWorkspaceAlignment);
    if (a_items < meta_items || a_u32 < meta_u32 || a_groups < meta_groups ||
        !checked_add_size(a_items, a_u32, meta_total) ||
        !checked_add_size(meta_total, a_u32, meta_total) ||
        !checked_add_size(meta_total, a_u32, meta_total) ||
        !checked_add_size(meta_total, a_groups, meta_total)) {
        return 0u;
    }

    // Split per-block budgeting into the two disjoint runtime row regimes to remove one source
    // of overestimation (pairing full T-row buffers with singleton-only worker counts), while
    // keeping the group-count upper bound conservative (matching fountain.hpp's contract):
    //   - Regime S (all-singleton blocks, range_max_uniq == 1, reachable for all count >= 1):
    //       work_rows = T / 2, out_rows = 0, up to `cnt` distinct blocks.
    //   - Regime M (at least one multi-target block, range_max_uniq >= 2, iff count >= 2):
    //       work_rows = T, out_rows = min(cnt, T), at most `cnt - 1` distinct blocks.
    size_t total = 0u;
    auto fold_per_block_regime = [&](size_t work_rows,
                                     size_t out_rows,
                                     size_t max_groups) noexcept -> bool {
        size_t ptr_plane = 0u;
        if (!checked_mul_size(out_rows, sizeof(uint8_t*), ptr_plane)) {
            return false;
        }
        const size_t a_ptr_plane = align_up(ptr_plane, kWorkspaceAlignment);
        if (a_ptr_plane < ptr_plane) {
            return false;
        }

        size_t max_work_bytes = 0u;
        size_t max_slab_tasks = 1u;
        for (uint32_t pl = min_planes; pl <= 4u; pl <<= 1u) {
            const size_t w = choose_emit_slab_bytes(T, pl, row_stride);
            size_t pl_bytes = 0u;
            size_t tot_pl = 0u;
            size_t tasks = 0u;
            if (!checked_mul_size(work_rows, w, pl_bytes) ||
                !checked_mul_size(pl_bytes, static_cast<size_t>(pl), tot_pl)) {
                return false;
            }
            tasks = compute_group_par_plan(S, L, pl, w, kCacheLineBytes).max_par_tasks;
            if (max_groups <= 1u) {
                const size_t t_w = std::min<size_t>(
                    std::min<size_t>(req_threads, tasks), size_t{128u});
                size_t one_w = 0u, workers_b = 0u, cand = 0u;
                if (!checked_add_size(tot_pl, a_ptr_plane, one_w) ||
                    !checked_add_size(one_w, kWorkspaceAlignment * 4u, one_w) ||
                    !checked_mul_size(one_w, t_w, workers_b) ||
                    !checked_add_size(meta_total, workers_b, cand) ||
                    !checked_add_size(cand, kWorkspaceAlignment * 8u, cand)) {
                    return false;
                }
                if (cand > total) {
                    total = cand;
                }
            }
            if (tot_pl > max_work_bytes) {
                max_work_bytes = tot_pl;
            }
            if (tasks > max_slab_tasks) {
                max_slab_tasks = tasks;
            }
        }

        if (max_groups >= 2u) {
            const size_t work_units = std::max<size_t>(max_groups, max_slab_tasks);
            const size_t t_w = std::min<size_t>(
                std::min<size_t>(req_threads, work_units), size_t{128u});
            size_t one_w = 0u, workers_b = 0u, cand = 0u;
            if (!checked_add_size(max_work_bytes, a_ptr_plane, one_w) ||
                !checked_add_size(one_w, kWorkspaceAlignment * 4u, one_w) ||
                !checked_mul_size(one_w, t_w, workers_b) ||
                !checked_add_size(meta_total, workers_b, cand) ||
                !checked_add_size(cand, kWorkspaceAlignment * 8u, cand)) {
                return false;
            }
            if (cand > total) {
                total = cand;
            }
        }
        return true;
    };

    if (!fold_per_block_regime(static_cast<size_t>(T >> 1u), size_t{0u}, cnt)) {
        return 0u;
    }
    if (cnt >= 2u && !fold_per_block_regime(static_cast<size_t>(T), max_u, cnt - 1u)) {
        return 0u;
    }

    // Account for reachable transposed sparse multi-block evaluation (Tier 2 for T <= 2048
    // and Tier 3 for all T >= 32) whenever T >= kMinSparseEmitDomainT and count >= 16.
    // Interval dominance (verified against poly_trees.cpp):
    //   - `choose_sparse_emit_slab_bytes(T, k_s, pl, L, mode_threads)` depends on `k_s` ONLY
    //     through `next_pow2(k_s)` (and `k_s > T/2`, which is identical to `next_pow2(k_s) == T`),
    //     so `(w_sp, sp_threads)` is constant across each dyadic bucket `(2^(m-1), 2^m]`.
    //   - `sparse_payload_tree_workspace_bytes`, `sparse_eval_scales_workspace_bytes`, and
    //     `sparse_payload_eval_scratch_bytes` are each monotonically non-decreasing in `k_s`
    //     for fixed `(T, w_sp)` (`next_pow2(k_s)` terms + linear `k_s` terms).
    // Therefore sampling `{16, 32, ..., < k_c} union {k_c}` obtains the exact maximum over
    // every sub-chunk `k_s in [16, min(count, T)]` and keeps the returned budget non-decreasing
    // over representable `(count, max_threads)` inputs. Any size_t overflow in a reachable
    // sparse candidate propagates cleanly as `0`.
    if (T >= kMinSparseEmitDomainT && count >= kMinSparseEmitBlocks) {
        constexpr size_t kSatSentinel =
            std::numeric_limits<size_t>::max() - kWorkspaceAlignment * 16u;
        const uint32_t k_c = static_cast<uint32_t>(max_u);
        const uint32_t min_sp_planes = (T <= kMaxSparseEmitTier16DomainT) ? 2u : 4u;
        auto fold_sparse_sample = [&](uint32_t k_s) noexcept -> bool {
            size_t coords_bytes = 0u;
            size_t tptr_bytes = 0u;
            if (!checked_mul_size(static_cast<size_t>(k_s), sizeof(uint32_t), coords_bytes) ||
                !checked_mul_size(static_cast<size_t>(k_s), sizeof(uint8_t*), tptr_bytes)) {
                return false;
            }
            const size_t a_coords = align_up(coords_bytes, kWorkspaceAlignment);
            const size_t a_tptr = align_up(tptr_bytes, kWorkspaceAlignment);
            if (a_coords < coords_bytes || a_tptr < tptr_bytes) {
                return false;
            }
            for (uint32_t pl = min_sp_planes; pl <= 4u; pl <<= 1u) {
                const Tier sp_tier = (pl == 2u) ? Tier::Tier16 : Tier::Tier32;
                const size_t pg_count = static_cast<size_t>(4u / pl);
                const size_t tree_b = poly::sparse_payload_tree_workspace_bytes(sp_tier, k_s);
                const size_t scales_b =
                    poly::sparse_eval_scales_workspace_bytes(sp_tier, T, k_s);
                if (tree_b == 0u || tree_b >= kSatSentinel ||
                    scales_b == 0u || scales_b >= kSatSentinel) {
                    return false;
                }
                size_t all_tptrs = 0u;
                size_t shared_b = 0u;
                if (!checked_mul_size(pg_count, a_tptr, all_tptrs) ||
                    !checked_add_size(tree_b, scales_b, shared_b) ||
                    !checked_add_size(shared_b, a_coords, shared_b) ||
                    !checked_add_size(shared_b, all_tptrs, shared_b) ||
                    !checked_add_size(shared_b, kWorkspaceAlignment * 8u, shared_b)) {
                    return false;
                }
                // Budget max(1T slab footprint, multi-thread slab footprint) so estimates are
                // non-decreasing in max_threads and always cover 1T execution.
                auto fold_sparse_mode = [&](size_t mode_threads) noexcept -> bool {
                    const size_t w_sp =
                        choose_sparse_emit_slab_bytes(T, k_s, pl, L, mode_threads);
                    const size_t eval_b =
                        poly::sparse_payload_eval_scratch_bytes(sp_tier, T, k_s, w_sp);
                    if (eval_b == 0u || eval_b >= kSatSentinel) {
                        return false;
                    }
                    const size_t a_eval = align_up(eval_b, kWorkspaceAlignment);
                    size_t sp_workers_b = 0u;
                    size_t sp_total = 0u;
                    if (a_eval < eval_b) {
                        return false;
                    }
                    const size_t sp_tasks =
                        compute_group_par_plan(S, L, pl, w_sp, kCacheLineBytes).max_par_tasks;
                    const size_t sp_threads = std::min<size_t>(
                        std::min<size_t>(mode_threads, sp_tasks), size_t{128u});
                    if (!checked_mul_size(a_eval, sp_threads, sp_workers_b) ||
                        !checked_add_size(meta_total, shared_b, sp_total) ||
                        !checked_add_size(sp_total, sp_workers_b, sp_total) ||
                        !checked_add_size(sp_total, kWorkspaceAlignment * 8u, sp_total)) {
                        return false;
                    }
                    if (sp_total > total) {
                        total = sp_total;
                    }
                    return true;
                };
                if (!fold_sparse_mode(size_t{1u})) {
                    return false;
                }
                if (req_threads > size_t{1u} && !fold_sparse_mode(req_threads)) {
                    return false;
                }
            }
            return true;
        };
        for (uint32_t k_pow = kMinSparseEmitBlocks; k_pow < k_c; k_pow <<= 1u) {
            if (!fold_sparse_sample(k_pow)) {
                return 0u;
            }
            if (k_pow > (std::numeric_limits<uint32_t>::max() >> 1u)) {
                break;
            }
        }
        if (!fold_sparse_sample(k_c)) {
            return 0u;
        }
    }
    return total;
}

// ============================================================================
// Lifecycle & Source Encoding
// ============================================================================

Status FountainEncoder::reset(uint32_t K,
                              size_t S,
                              Workspace& ws,
                              const FountainConfig& cfg_in) noexcept {
    return reset(K, S, ws, cfg_in, FountainCachePolicy::Full);
}

Status FountainEncoder::reset(uint32_t K,
                              size_t S,
                              Workspace& ws,
                              FountainCachePolicy policy) noexcept {
    return reset(K, S, ws, FountainConfig{}, policy);
}

Status FountainEncoder::reset(uint32_t K,
                              size_t S,
                              Workspace& ws,
                              const FountainConfig& cfg_in,
                              FountainCachePolicy policy) noexcept {
    // Capture cfg by value BEFORE touching `ws` so a caller-supplied cfg placed inside
    // the same arena cannot be clobbered by mask initialization before committing `config_`.
    const FountainConfig cfg = cfg_in;
    // Validate all inputs and complete all workspace allocations BEFORE mutating *this,
    // so a failed reset leaves any prior encoder state intact.
    if (K == 0u || K > kMaxK || !valid_parallel_min_slab_bytes(cfg.parallel_min_slab_bytes) ||
        !valid_cache_policy(policy)) {
        return Status::InvalidArgument;
    }
    PersistentLayout layout{};
    if (!compute_persistent_layout(K, S, cfg, policy, layout)) {
        return Status::InvalidSize;
    }

    const uint32_t T = layout.T;
    const uint32_t log_t = layout.log_t;
    const size_t L = layout.L;
    const size_t L_simd = layout.L_simd;
    const size_t row_stride = layout.row_stride;
    const uint32_t cache_rows = layout.cache_rows;

    const Workspace::Mark mark = ws.mark();

    uint8_t* new_planes[4] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t q = 0u; q < 4u; ++q) {
        new_planes[q] = static_cast<uint8_t*>(ws.alloc_bytes(layout.one_plane, kWorkspaceAlignment));
        if (new_planes[q] == nullptr) {
            ws.rewind(mark);
            return Status::WorkspaceTooSmall;
        }
    }

    uint8_t* new_mask =
        static_cast<uint8_t*>(ws.alloc_bytes(layout.mask_and_aux_bytes, kWorkspaceAlignment));
    if (new_mask == nullptr) {
        ws.rewind(mark);
        return Status::WorkspaceTooSmall;
    }

    uint8_t* new_cache[4] = {nullptr, nullptr, nullptr, nullptr};
    if (cache_rows > 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            new_cache[q] =
                static_cast<uint8_t*>(ws.alloc_bytes(layout.one_cache, kWorkspaceAlignment));
            if (new_cache[q] == nullptr) {
                ws.rewind(mark);
                return Status::WorkspaceTooSmall;
            }
        }
    }

    uint8_t* new_epoch_dual[2] = {nullptr, nullptr};
    uint8_t* new_dfs_dual[2] = {nullptr, nullptr};
    void* new_inc_raw = nullptr;
    uint8_t* new_next_dual[2] = {nullptr, nullptr};
    uint8_t* new_next_dfs_dual[2] = {nullptr, nullptr};
    if (layout.epoch_rows > 0u) {
        for (uint32_t p = 0u; p < 2u; ++p) {
            new_epoch_dual[p] =
                static_cast<uint8_t*>(ws.alloc_bytes(layout.one_epoch_dual, kWorkspaceAlignment));
            if (new_epoch_dual[p] == nullptr) {
                ws.rewind(mark);
                return Status::WorkspaceTooSmall;
            }
        }
        if (layout.has_dfs) {
            for (uint32_t p = 0u; p < 2u; ++p) {
                new_dfs_dual[p] = static_cast<uint8_t*>(
                    ws.alloc_bytes(layout.one_epoch_dual, kWorkspaceAlignment));
                if (new_dfs_dual[p] == nullptr) {
                    ws.rewind(mark);
                    return Status::WorkspaceTooSmall;
                }
            }
        }
        if (layout.has_inc_rebase) {
            new_inc_raw = ws.alloc_bytes(layout.inc_state_bytes, kWorkspaceAlignment);
            if (new_inc_raw == nullptr) {
                ws.rewind(mark);
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t p = 0u; p < 2u; ++p) {
                new_next_dual[p] = static_cast<uint8_t*>(
                    ws.alloc_bytes(layout.one_epoch_dual, kWorkspaceAlignment));
                if (new_next_dual[p] == nullptr) {
                    ws.rewind(mark);
                    return Status::WorkspaceTooSmall;
                }
            }
            if (layout.has_inc_dfs) {
                for (uint32_t p = 0u; p < 2u; ++p) {
                    new_next_dfs_dual[p] = static_cast<uint8_t*>(
                        ws.alloc_bytes(layout.one_epoch_dual, kWorkspaceAlignment));
                    if (new_next_dfs_dual[p] == nullptr) {
                        ws.rewind(mark);
                        return Status::WorkspaceTooSmall;
                    }
                }
            }
        }
    }

    // All workspace allocations succeeded; safe to initialize new_mask and placement-new aux state
    // without clobbering any live same-arena state on a failed reset().
    std::memset(new_mask, 0, static_cast<size_t>(K));
    EncoderAuxState* const new_aux =
        ::new (static_cast<void*>(new_mask + layout.mask_padded)) EncoderAuxState{};
    if (layout.has_inc_rebase) {
        IncrementalRebaseState* const new_inc =
            ::new (new_inc_raw) IncrementalRebaseState{};
        new_inc->next_dual[0] = new_next_dual[0];
        new_inc->next_dual[1] = new_next_dual[1];
        new_inc->next_dfs_dual[0] = new_next_dfs_dual[0];
        new_inc->next_dfs_dual[1] = new_next_dfs_dual[1];
        new_inc->has_inc_dfs = layout.has_inc_dfs;
        new_inc->fused_fft_in_next = layout.has_dfs && (layout.epoch_log_rows == 16u);
        new_aux->inc_state = new_inc;
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        plane_[q] = new_planes[q];
        cache_plane_[q] = new_cache[q];
    }
    for (uint32_t p = 0u; p < 2u; ++p) {
        epoch_dual_[p] = new_epoch_dual[p];
        dfs_dual_[p] = new_dfs_dual[p];
    }
    present_mask_ = new_mask;

    k_ = K;
    domain_t_ = T;
    log_t_ = log_t;
    packet_bytes_ = S;
    plane_bytes_ = L;
    simd_bytes_ = L_simd;
    row_stride_ = row_stride;
    dual_bytes_ = layout.dual_bytes;
    dual_simd_bytes_ = layout.dual_simd;
    dual_stride_ = layout.dual_stride;

    added_count_ = 0u;
    folded_prefix_ = 0u;
    cache_rows_ = cache_rows;
    cache_log_rows_ = (cache_rows > 0u) ? floor_log2(cache_rows) : 0u;
    cache_blk_ = 0u;
    cache_sub_offset_ = 0u;
    cache_valid_ = false;

    epoch_rows_ = layout.epoch_rows;
    epoch_log_rows_ = layout.epoch_log_rows;
    epoch_cache_epoch_ = 0u;
    epoch_valid_ = false;

    dfs_leaf_log_ = (static_cast<uint32_t>(policy) << kCachePolicyShift) |
                    (layout.dfs_leaf_log & kDfsLeafLogMask);
    dfs_epoch_ = 0u;
    dfs_local_blk_ = 0u;
    dfs_next_leaf_ = 0u;
    dfs_valid_ = false;

    last_t3_epoch_ = 0u;
    last_t3_hits_ = 0u;

    base_tier_ = base_tier_for_k(K);
    active_tier_ = base_tier_;
    emitted_repairs_ = 0u;
    config_ = cfg;
    initialized_ = true;
    finalized_ = false;
    return Status::Ok;
}

Status FountainEncoder::add_source_packet(uint32_t idx, const uint8_t* data) noexcept {
    if (!initialized_ || finalized_ || data == nullptr || idx >= k_) {
        return Status::InvalidArgument;
    }
    if (present_mask_[idx] != 0u) {
        return Status::DuplicatePacket;
    }

    const size_t row_off = static_cast<size_t>(idx) * row_stride_;
    fountain_unpack_to_planes(data, packet_bytes_, packet_bytes_,
                              plane_[0] + row_off, plane_[1] + row_off,
                              plane_[2] + row_off, plane_[3] + row_off,
                              row_stride_);

    present_mask_[idx] = 1u;
    ++added_count_;

    const KernelTable& kt = get_kernels();
    const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);

    // Fold every newly completed contiguous dyadic suffix via ctz(cur + 1) online IFFT_0.
    while (folded_prefix_ < k_ && present_mask_[folded_prefix_] != 0u) {
        const uint32_t cur = folded_prefix_;
        if (log_t_ > 0u && ((cur & 1u) != 0u)) {
            if (base_tier_ == Tier::Tier8) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    kt.ifft_online_step_gf8(plane_[q], row_stride_, cur, log_t_, 0u, 0u, wb);
                }
            } else if (base_tier_ == Tier::Tier16) {
                kt.ifft_online_step_gf16(make_slab2(plane_[0], plane_[1], row_stride_),
                                         cur, log_t_, 0u, 0u, wb);
                kt.ifft_online_step_gf16(make_slab2(plane_[2], plane_[3], row_stride_),
                                         cur, log_t_, 0u, 0u, wb);
            } else {
                kt.ifft_online_step_gf32(
                    make_slab4(plane_[0], plane_[1], plane_[2], plane_[3], row_stride_),
                    cur, log_t_, 0u, 0u, wb);
            }
        }
        ++folded_prefix_;
    }

    return Status::Ok;
}

Status FountainEncoder::finalize_source(ParallelForFn parallel_for) noexcept {
    if (!initialized_) {
        return Status::InvalidArgument;
    }
    if (finalized_) {
        return Status::Ok;
    }
    if (added_count_ < k_) {
        return Status::NeedMorePackets;
    }

    if (k_ == domain_t_) {
        finalized_ = true;
        cache_valid_ = false;
        cache_blk_ = 0u;
        cache_sub_offset_ = 0u;
        epoch_valid_ = false;
        dfs_valid_ = false;
        last_t3_epoch_ = 0u;
        last_t3_hits_ = 0u;
        reset_aux_runtime(encoder_aux(present_mask_, k_));
        return Status::Ok;
    }

    const KernelTable& kt = get_kernels();
    const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);

    // Right-spine sweep for shortened domain [K, T):
    // At each stage st in [0, log_t), at most one butterfly group straddles K.
    // Total butterfly pairs across all stages is <= T - 1 (< 1 single FFT pass).
    for (uint32_t st = 0u; st < log_t_; ++st) {
        const uint32_t half = uint32_t{1u} << st;
        const uint32_t step = half << 1u;
        const uint32_t base = k_ & ~(step - 1u);
        if (k_ == base) {
            // Entire group [base, base + step) lies in shortened zero region [K, T).
            continue;
        }

        const uint32_t mid = base + half;
        const bool zero_hi = (k_ <= mid);
        const uint32_t tw = lch_twiddle_idx_baseline(st, base);

        auto process_range = [&](size_t i_begin, size_t i_end) noexcept {
            for (size_t i = i_begin; i < i_end; ++i) {
                const size_t off_x = (static_cast<size_t>(base) + i) * row_stride_;
                const size_t off_y = (static_cast<size_t>(mid) + i) * row_stride_;

                if (zero_hi) {
                    // Inverse LCH butterfly with y == 0:
                    //   y' = x,   x' = (tw ^ 1) * x
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        std::memcpy(plane_[q] + off_y, plane_[q] + off_x, wb);
                    }
                    const uint32_t tw1 = tw ^ 1u;
                    if (tw1 == 0u) {
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            std::memset(plane_[q] + off_x, 0, wb);
                        }
                    } else if (tw1 == 1u) {
                        // x' = x (already in place)
                    } else if ((tw1 >> 8u) == 0u) {
                        const uint8_t c8 = static_cast<uint8_t>(tw1);
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            kt.scale_gf8(plane_[q] + off_x, plane_[q] + off_y, c8, wb);
                        }
                    } else if ((tw1 >> 16u) == 0u) {
                        const uint16_t c16 = static_cast<uint16_t>(tw1);
                        kt.scale_gf16(plane_[0] + off_x, plane_[1] + off_x,
                                      plane_[0] + off_y, plane_[1] + off_y, c16, wb);
                        kt.scale_gf16(plane_[2] + off_x, plane_[3] + off_x,
                                      plane_[2] + off_y, plane_[3] + off_y, c16, wb);
                    } else {
                        uint8_t* const dx[4] = {
                            plane_[0] + off_x, plane_[1] + off_x,
                            plane_[2] + off_x, plane_[3] + off_x,
                        };
                        const uint8_t* const sy[4] = {
                            plane_[0] + off_y, plane_[1] + off_y,
                            plane_[2] + off_y, plane_[3] + off_y,
                        };
                        kt.scale_gf32(dx, sy, tw1, wb);
                    }
                } else {
                    // Both halves active: full inverse LCH butterfly
                    //   y' = x ^ y,   x' = x ^ tw * y'
                    if (tw == 0u) {
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            kt.xor_buf(plane_[q] + off_y, plane_[q] + off_x, wb);
                        }
                    } else if ((tw >> 8u) == 0u) {
                        const uint8_t w8 = static_cast<uint8_t>(tw);
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            kt.bfly_r2_inv_gf8(plane_[q] + off_x, plane_[q] + off_y, w8, wb);
                        }
                    } else if ((tw >> 16u) == 0u) {
                        const uint16_t w16 = static_cast<uint16_t>(tw);
                        kt.bfly_r2_inv_gf16(plane_[0] + off_x, plane_[1] + off_x,
                                            plane_[0] + off_y, plane_[1] + off_y, w16, wb);
                        kt.bfly_r2_inv_gf16(plane_[2] + off_x, plane_[3] + off_x,
                                            plane_[2] + off_y, plane_[3] + off_y, w16, wb);
                    } else {
                        uint8_t* const dx[4] = {
                            plane_[0] + off_x, plane_[1] + off_x,
                            plane_[2] + off_x, plane_[3] + off_x,
                        };
                        uint8_t* const dy[4] = {
                            plane_[0] + off_y, plane_[1] + off_y,
                            plane_[2] + off_y, plane_[3] + off_y,
                        };
                        kt.bfly_r2_inv_gf32(dx, dy, tw, wb);
                    }
                }
            }
        };

        const uint64_t stage_footprint = checked_footprint_u64(half, packet_bytes_);
        const uint32_t stage_threads =
            effective_parallel_threads(parallel_for, config_, stage_footprint, false);
        const size_t chunks = row_parallel_chunks(
            stage_threads, static_cast<size_t>(half), packet_bytes_,
            effective_min_slab_bytes(config_));
        if (chunks >= size_t{2u}) {
            const size_t h_q = static_cast<size_t>(half) / chunks;
            const size_t h_r = static_cast<size_t>(half) % chunks;
            parallel_for.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t ib = cb * h_q + std::min<size_t>(cb, h_r);
                const size_t ie = ce * h_q + std::min<size_t>(ce, h_r);
                process_range(ib, ie);
            });
        } else {
            process_range(size_t{0u}, static_cast<size_t>(half));
        }
    }

    // Keep all trailing padding [wb, row_stride_) cleanly zeroed on shortened rows [K, T)
    // so polynomial_planes() has zero uninitialized padding and mid-run ISA switches stay clean.
    if (wb < row_stride_) {
        const size_t pad_len = row_stride_ - wb;
        for (uint32_t r = k_; r < domain_t_; ++r) {
            const size_t off = static_cast<size_t>(r) * row_stride_ + wb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memset(plane_[q] + off, 0, pad_len);
            }
        }
    }

    finalized_ = true;
    cache_valid_ = false;
    cache_blk_ = 0u;
    cache_sub_offset_ = 0u;
    epoch_valid_ = false;
    dfs_valid_ = false;
    last_t3_epoch_ = 0u;
    last_t3_hits_ = 0u;
    reset_aux_runtime(encoder_aux(present_mask_, k_));
    return Status::Ok;
}

Status FountainEncoder::encode_block(const uint8_t* const* src_ptrs,
                                     ParallelForFn parallel_for) noexcept {
    if (!initialized_ || src_ptrs == nullptr) {
        return Status::InvalidArgument;
    }
    for (uint32_t i = 0u; i < k_; ++i) {
        if (src_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
    }

    finalized_ = false;
    added_count_ = 0u;
    folded_prefix_ = 0u;
    cache_valid_ = false;
    cache_blk_ = 0u;
    cache_sub_offset_ = 0u;
    epoch_valid_ = false;
    dfs_valid_ = false;
    last_t3_epoch_ = 0u;
    last_t3_hits_ = 0u;
    reset_aux_runtime(encoder_aux(present_mask_, k_));
    active_tier_ = base_tier_;
    emitted_repairs_ = 0u;

    // Fused L2-tiled per-group unpack + (pruned) IFFT_0 at shift = 0.
    // Keeps each active plane group (e.g. (p0, p1) then (p2, p3) = 768 KiB at K=1024, S=1408B)
    // 100% private-L2-resident between unpack and IFFT_0, eliminating the separate full-block
    // unpack pass and parallel unpack barrier!
    if (log_t_ == 0u) {
        fountain_unpack_to_planes(src_ptrs[0], packet_bytes_, packet_bytes_,
                                  plane_[0], plane_[1], plane_[2], plane_[3],
                                  row_stride_);
    } else if (is_dyadic_quotient_k(k_, domain_t_, log_t_)) {
        // Option 3B (Theorem 6.1): V1-wire-exact zero-prescale dyadic quotient setup for
        // K = 2^p + r (p >= 10, 1 <= r <= 2^{p-3}) preserving full canonical T-row `plane_[0..3]`:
        //   lower [0, T_2)     = A(x) = IFFT_0(D_0 .. D_{T_2-1}) (pure PhiLCH16 at p <= 16!)
        //   upper [T_2, 2*T_2) = A(x) ^ B(x), where B = H_hi * prod_{i=q}^{p-1}(1 ^ s_i(v_p) ^ s_i(x)).
        // Factoring at mid_log = max(q_log, p - 7) builds tiny L2-hot H_mid (<= T_2/8 rows) and
        // materializes upper [T_2, 2*T_2) in a single fused write-once GF(2^8) mul_add pass!
        const KernelTable& kt = get_kernels();
        const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
        const uint32_t t2 = domain_t_ >> 1u;
        const uint32_t p = log_t_ - 1u;
        const uint32_t r = k_ - t2;
        const uint32_t q_rows = next_pow2(r);
        const uint32_t q_log = ceil_log2(r);
        const uint32_t v_p = kTowerBasis[p];
        const size_t half_plane_off = static_cast<size_t>(t2) * row_stride_;
        uint8_t* const u_plane[4] = {
            plane_[0] + half_plane_off,
            plane_[1] + half_plane_off,
            plane_[2] + half_plane_off,
            plane_[3] + half_plane_off,
        };

        // Step 1: Lower half A(x) of size T_2 = 2^p (2 independent PhiLCH16 groups for p <= 16!).
        const Tier lo_tier = tier_for_coord(t2 - 1u);
        const uint32_t lo_groups = tier_group_count(lo_tier);
        const uint32_t lo_planes = 4u / lo_groups;
        const size_t min_lo_slab = std::min<size_t>(wb, size_t{384u});
        const size_t lo_slab =
            std::max<size_t>(choose_emit_slab_bytes(t2, lo_planes, row_stride_), min_lo_slab);

        parallel_for_plane_slabs(
            parallel_for, config_, lo_groups, t2, packet_bytes_, wb,
            [&](uint32_t g, size_t b_begin, size_t b_end) noexcept {
                const uint32_t q0 = g * lo_planes;
                for (size_t sb = b_begin; sb < b_end;) {
                    const size_t sb_end = std::min<size_t>(b_end, sb + lo_slab);
                    const bool at_tail = (sb_end == wb && wb < row_stride_);
                    const size_t unpack_end = at_tail ? row_stride_ : sb_end;
                    unpack_group_slab(src_ptrs, t2, packet_bytes_, plane_bytes_, row_stride_,
                                      plane_, q0, lo_planes, sb, unpack_end);
                    if (lo_tier == Tier::Tier16) {
                        kt.ifft_gf16(make_slab2(plane_[q0], plane_[q0 + 1u], row_stride_),
                                     p, 0u, sb, sb_end);
                    } else {
                        kt.ifft_gf32(
                            make_slab4(plane_[0], plane_[1], plane_[2], plane_[3], row_stride_),
                            p, 0u, sb, sb_end);
                    }
                    sb = sb_end;
                }
            });

        // Step 2a: Build compact H_mid[0 .. mid_rows - 1] (mid_rows = max(Q, 2^{p-7}) <= T_2 / 8)
        // in u_plane[0..mid_rows). For all i >= p - 7 and p in [10, 23], s_8(s_i(v_p)) == 0, so
        // 1 ^ s_i(v_p) lies strictly in GF(2^8) (all_gf8 == true unconditionally for p <= 23).
        const uint32_t mid_log = std::max<uint32_t>(q_log, (p > 7u) ? (p - 7u) : 0u);
        const uint32_t mid_rows = uint32_t{1u} << mid_log;
        const uint32_t shift_k = p - mid_log;  // <= 7 -> num_k <= 128
        const uint32_t num_k = uint32_t{1u} << shift_k;
        const Tier hi_tier = (p < 16u) ? Tier::Tier16 : Tier::Tier32;
        const uint32_t hi_groups = tier_group_count(hi_tier);
        const uint32_t hi_planes = 4u / hi_groups;
        const bool hi_full = (r == q_rows);
        const bool pad_tail = (wb < row_stride_);
        const size_t pad_len = row_stride_ - wb;

        auto build_h_mid_range = [&](uint32_t g, size_t b_begin, size_t b_end) noexcept {
            const uint32_t q0 = g * hi_planes;
            const size_t len = b_end - b_begin;
            const bool at_tail = (b_end == wb && pad_tail);
            const size_t unpack_end = at_tail ? row_stride_ : b_end;

            unpack_group_slab(src_ptrs + t2, r, packet_bytes_, plane_bytes_, row_stride_,
                              u_plane, q0, hi_planes, b_begin, unpack_end);

            if (q_log > 0u) {
                if (hi_tier == Tier::Tier16) {
                    const PlaneSlab hs = make_slab2(u_plane[q0], u_plane[q0 + 1u], row_stride_);
                    const uint16_t sh16 = static_cast<uint16_t>(v_p);
                    if (hi_full) {
                        kt.ifft_gf16(hs, q_log, sh16, b_begin, b_end);
                    } else {
                        kt.ifft_pruned_gf16(hs, q_log, sh16, r, nullptr, b_begin, b_end);
                    }
                } else {
                    const PlaneSlab hs = make_slab4(
                        u_plane[0], u_plane[1], u_plane[2], u_plane[3], row_stride_);
                    if (hi_full) {
                        kt.ifft_gf32(hs, q_log, v_p, b_begin, b_end);
                    } else {
                        kt.ifft_pruned_gf32(hs, q_log, v_p, r, nullptr, b_begin, b_end);
                    }
                }
            }

            for (uint32_t i = q_log; i < mid_log; ++i) {
                const uint32_t half = uint32_t{1u} << i;
                const uint32_t c_i = 1u ^ kTowerLchTables.s_basis[i][p];
                if (hi_tier == Tier::Tier16) {
                    uint8_t* const p0 = u_plane[q0] + b_begin;
                    uint8_t* const p1 = u_plane[q0 + 1u] + b_begin;
                    const uint16_t c16 = static_cast<uint16_t>(c_i);
                    for (uint32_t j = 0u; j < half; ++j) {
                        const size_t o_lo = static_cast<size_t>(j) * row_stride_;
                        const size_t o_hi = static_cast<size_t>(j + half) * row_stride_;
                        std::memcpy(p0 + o_hi, p0 + o_lo, len);
                        std::memcpy(p1 + o_hi, p1 + o_lo, len);
                        scale_2plane_gf16_opt(kt, p0 + o_lo, p1 + o_lo,
                                              p0 + o_hi, p1 + o_hi, c16, len);
                    }
                } else {
                    uint8_t* const p0 = u_plane[0] + b_begin;
                    uint8_t* const p1 = u_plane[1] + b_begin;
                    uint8_t* const p2 = u_plane[2] + b_begin;
                    uint8_t* const p3 = u_plane[3] + b_begin;
                    for (uint32_t j = 0u; j < half; ++j) {
                        const size_t o_lo = static_cast<size_t>(j) * row_stride_;
                        const size_t o_hi = static_cast<size_t>(j + half) * row_stride_;
                        std::memcpy(p0 + o_hi, p0 + o_lo, len);
                        std::memcpy(p1 + o_hi, p1 + o_lo, len);
                        std::memcpy(p2 + o_hi, p2 + o_lo, len);
                        std::memcpy(p3 + o_hi, p3 + o_lo, len);
                        scale_4plane_row(kt, p0 + o_lo, p1 + o_lo, p2 + o_lo, p3 + o_lo,
                                         p0 + o_hi, p1 + o_hi, p2 + o_hi, p3 + o_hi, c_i, len);
                    }
                }
            }

            if (at_tail) {
                for (uint32_t pp = 0u; pp < hi_planes; ++pp) {
                    uint8_t* const up = u_plane[q0 + pp];
                    for (uint32_t row = r; row < mid_rows; ++row) {
                        zero_small_tail(up + static_cast<size_t>(row) * row_stride_ + wb, pad_len);
                    }
                }
            }
        };

        if (mid_rows >= 256u) {
            parallel_for_plane_slabs(parallel_for, config_, hi_groups, mid_rows, packet_bytes_, wb,
                                     build_h_mid_range);
        } else {
            for (uint32_t g = 0u; g < hi_groups; ++g) {
                build_h_mid_range(g, 0u, wb);
            }
        }

        // Step 2b: Precompute scalar product vector coeff_hi[0 .. num_k - 1] (pure GF(2^8) for all
        // p <= 23 when mid_log >= p - 7!) and materialize u_plane = plane_ ^ coeff_hi * H_mid
        // in ONE single fused write-once pass!
        uint32_t coeff_hi[128]{};
        coeff_hi[0] = 1u;
        bool all_gf8 = true;
        for (uint32_t b = 0u; b < shift_k; ++b) {
            const uint32_t half = uint32_t{1u} << b;
            const uint32_t c_i = 1u ^ kTowerLchTables.s_basis[mid_log + b][p];
            if ((c_i >> 8u) != 0u) {
                all_gf8 = false;
            }
            for (uint32_t j = 0u; j < half; ++j) {
                coeff_hi[j + half] = coeff_hi[j];
                coeff_hi[j] = gf32_mul(coeff_hi[j], c_i);
            }
        }

        const uint64_t fused_fp = checked_footprint_u64(t2, packet_bytes_);
        const uint32_t fused_threads =
            (fused_fp >= uint64_t{4u * 1024u * 1024u})
                ? effective_parallel_threads(parallel_for, config_, fused_fp, false)
                : 1u;

        if (all_gf8) {
            const bool l2_hot_hmid =
                (static_cast<uint64_t>(mid_rows) * static_cast<uint64_t>(row_stride_) <=
                 uint64_t{512u * 1024u});
            if (l2_hot_hmid) {
                SERVAL_ENC_DIAG_INC(kEncDiagQuotKOuter);
                // H_mid fits per-plane in L2 (<= 512 KiB): stream contiguous k-blocks across
                // 4 independent planes for maximum hardware prefetcher efficiency!
                const size_t total_tasks =
                    (num_k > 1u) ? (size_t{4u} * static_cast<size_t>(num_k - 1u)) : size_t{0u};
                auto run_qk_range = [&](size_t tb, size_t te) noexcept {
                    const size_t k_span = static_cast<size_t>(num_k - 1u);
                    for (size_t tid = tb; tid < te; ++tid) {
                        const uint32_t q = static_cast<uint32_t>(tid / k_span);
                        const uint32_t k = static_cast<uint32_t>(tid % k_span) + 1u;
                        const uint8_t c8 = static_cast<uint8_t>(coeff_hi[k]);
                        const uint8_t* const hm = u_plane[q];
                        const uint8_t* const lp = plane_[q];
                        uint8_t* const up = u_plane[q];
                        const size_t base_row = static_cast<size_t>(k) * mid_rows;
                        if (c8 == 1u) {
                            for (uint32_t m = 0u; m < mid_rows; ++m) {
                                const size_t roff = (base_row + m) * row_stride_;
                                const size_t moff = static_cast<size_t>(m) * row_stride_;
                                std::memcpy(up + roff, lp + roff, wb);
                                kt.xor_buf(up + roff, hm + moff, wb);
                                if (pad_tail) {
                                    zero_small_tail(up + roff + wb, pad_len);
                                }
                            }
                        } else {
                            for (uint32_t m = 0u; m < mid_rows; ++m) {
                                const size_t roff = (base_row + m) * row_stride_;
                                const size_t moff = static_cast<size_t>(m) * row_stride_;
                                std::memcpy(up + roff, lp + roff, wb);
                                kt.mul_add_gf8(up + roff, hm + moff, c8, wb);
                                if (pad_tail) {
                                    zero_small_tail(up + roff + wb, pad_len);
                                }
                            }
                        }
                    }
                };
                if (total_tasks > 0u) {
                    const size_t min_slab = effective_min_slab_bytes(config_);
                    const size_t chunks = row_parallel_chunks(
                        fused_threads, total_tasks,
                        static_cast<size_t>(mid_rows) * plane_bytes_, min_slab);
                    if (chunks >= size_t{2u}) {
                        const size_t t_q = total_tasks / chunks;
                        const size_t t_r = total_tasks % chunks;
                        parallel_for.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
                            const size_t tb = cb * t_q + std::min<size_t>(cb, t_r);
                            const size_t te = ce * t_q + std::min<size_t>(ce, t_r);
                            run_qk_range(tb, te);
                        });
                    } else {
                        run_qk_range(0u, total_tasks);
                    }
                }
                // Finalize k == 0 in-place on u_plane[0..mid_rows) after all readers join.
                const uint8_t c0 = static_cast<uint8_t>(coeff_hi[0]);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    uint8_t* const up = u_plane[q];
                    const uint8_t* const lp = plane_[q];
                    for (uint32_t m = 0u; m < mid_rows; ++m) {
                        const size_t moff = static_cast<size_t>(m) * row_stride_;
                        if (c0 != 1u) {
                            kt.scale_gf8(up + moff, up + moff, c0, wb);
                        }
                        kt.xor_buf(up + moff, lp + moff, wb);
                        if (pad_tail) {
                            zero_small_tail(up + moff + wb, pad_len);
                        }
                    }
                }
            } else {
                SERVAL_ENC_DIAG_INC(kEncDiagQuotMOuter);
                // Large S (e.g. S=64KiB): m outer keeps each single H_mid[q][m] row L1-hot,
                // writing k = num_k-1..1 then finalizing k = 0 in one barrier-free sweep!
                const size_t total_qm = size_t{4u} * static_cast<size_t>(mid_rows);
                auto run_qm_range = [&](size_t tb, size_t te) noexcept {
                    const uint8_t c0 = static_cast<uint8_t>(coeff_hi[0]);
                    for (size_t tid = tb; tid < te; ++tid) {
                        const uint32_t q = static_cast<uint32_t>(tid / mid_rows);
                        const uint32_t m = static_cast<uint32_t>(tid % mid_rows);
                        uint8_t* const up = u_plane[q];
                        const uint8_t* const lp = plane_[q];
                        const size_t moff = static_cast<size_t>(m) * row_stride_;
                        const uint8_t* const hrow = up + moff;
                        for (uint32_t k = num_k; k-- > 1u;) {
                            const size_t roff =
                                (static_cast<size_t>(k) * mid_rows + m) * row_stride_;
                            const uint8_t c8 = static_cast<uint8_t>(coeff_hi[k]);
                            std::memcpy(up + roff, lp + roff, wb);
                            if (c8 == 1u) {
                                kt.xor_buf(up + roff, hrow, wb);
                            } else {
                                kt.mul_add_gf8(up + roff, hrow, c8, wb);
                            }
                            if (pad_tail) {
                                zero_small_tail(up + roff + wb, pad_len);
                            }
                        }
                        if (c0 != 1u) {
                            kt.scale_gf8(up + moff, hrow, c0, wb);
                        }
                        kt.xor_buf(up + moff, lp + moff, wb);
                        if (pad_tail) {
                            zero_small_tail(up + moff + wb, pad_len);
                        }
                    }
                };
                const size_t min_slab = effective_min_slab_bytes(config_);
                const size_t chunks = row_parallel_chunks(
                    fused_threads, total_qm, static_cast<size_t>(num_k) * plane_bytes_, min_slab);
                if (chunks >= size_t{2u}) {
                    const size_t t_q = total_qm / chunks;
                    const size_t t_r = total_qm % chunks;
                    parallel_for.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
                        const size_t tb = cb * t_q + std::min<size_t>(cb, t_r);
                        const size_t te = ce * t_q + std::min<size_t>(ce, t_r);
                        run_qm_range(tb, te);
                    });
                } else {
                    run_qm_range(0u, total_qm);
                }
            }
        } else {
            // General GF(2^32) fallback (unreachable for p <= 23, kept for completeness).
            for (uint32_t m = 0u; m < mid_rows; ++m) {
                const size_t moff = static_cast<size_t>(m) * row_stride_;
                for (uint32_t k = num_k; k-- > 1u;) {
                    const size_t roff = (static_cast<size_t>(k) * mid_rows + m) * row_stride_;
                    scale_4plane_row(kt, u_plane[0] + roff, u_plane[1] + roff,
                                     u_plane[2] + roff, u_plane[3] + roff,
                                     u_plane[0] + moff, u_plane[1] + moff,
                                     u_plane[2] + moff, u_plane[3] + moff, coeff_hi[k], wb);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        kt.xor_buf(u_plane[q] + roff, plane_[q] + roff, wb);
                        if (pad_tail) {
                            zero_small_tail(u_plane[q] + roff + wb, pad_len);
                        }
                    }
                }
                scale_4plane_row(kt, u_plane[0] + moff, u_plane[1] + moff,
                                 u_plane[2] + moff, u_plane[3] + moff,
                                 u_plane[0] + moff, u_plane[1] + moff,
                                 u_plane[2] + moff, u_plane[3] + moff, coeff_hi[0], wb);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    kt.xor_buf(u_plane[q] + moff, plane_[q] + moff, wb);
                    if (pad_tail) {
                        zero_small_tail(u_plane[q] + moff + wb, pad_len);
                    }
                }
            }
        }
    } else {
        const KernelTable& kt = get_kernels();
        const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
        const uint32_t groups = tier_group_count(base_tier_);
        const uint32_t planes_per_grp = 4u / groups;
        // encode_block allocates 0 extra scratch (plane_[0..3] already exist); avoid 64B (1-ZMM)
        // over-clamping at K >= 4096 that would re-walk src_ptrs 6x..256x!
        const uint64_t enc_rows =
            static_cast<uint64_t>(domain_t_) * static_cast<uint64_t>(planes_per_grp);
        const size_t min_enc_slab =
            (enc_rows <= uint64_t{8192u})
                ? std::min<size_t>(wb, size_t{384u})
                : std::min<size_t>(wb, size_t{256u});
        const size_t enc_slab =
            std::max<size_t>(choose_emit_slab_bytes(domain_t_, planes_per_grp, row_stride_),
                             min_enc_slab);
        const bool is_full = (k_ == domain_t_);

        auto run_group_range = [&](uint32_t g, size_t b_begin, size_t b_end) noexcept {
            const uint32_t q0 = g * planes_per_grp;
            for (size_t sb = b_begin; sb < b_end;) {
                const size_t sb_end = std::min<size_t>(b_end, sb + enc_slab);
                const bool at_tail = (sb_end == wb && wb < row_stride_);
                const size_t unpack_end = at_tail ? row_stride_ : sb_end;

                unpack_group_slab(src_ptrs, k_, packet_bytes_, plane_bytes_, row_stride_,
                                  plane_, q0, planes_per_grp, sb, unpack_end);

                if (base_tier_ == Tier::Tier8) {
                    if (is_full) {
                        kt.ifft_gf8(plane_[q0], row_stride_, log_t_, 0u, sb, sb_end);
                    } else {
                        kt.ifft_pruned_gf8(plane_[q0], row_stride_, log_t_, 0u,
                                           k_, nullptr, sb, sb_end);
                    }
                } else if (base_tier_ == Tier::Tier16) {
                    const PlaneSlab slab = make_slab2(plane_[q0], plane_[q0 + 1u], row_stride_);
                    if (is_full) {
                        kt.ifft_gf16(slab, log_t_, 0u, sb, sb_end);
                    } else {
                        kt.ifft_pruned_gf16(slab, log_t_, 0u, k_, nullptr, sb, sb_end);
                    }
                } else {
                    const PlaneSlab slab =
                        make_slab4(plane_[0], plane_[1], plane_[2], plane_[3], row_stride_);
                    if (is_full) {
                        kt.ifft_gf32(slab, log_t_, 0u, sb, sb_end);
                    } else {
                        kt.ifft_pruned_gf32(slab, log_t_, 0u, k_, nullptr, sb, sb_end);
                    }
                }

                if (at_tail && !is_full) {
                    const size_t pad_len = row_stride_ - wb;
                    for (uint32_t r = k_; r < domain_t_; ++r) {
                        const size_t off = static_cast<size_t>(r) * row_stride_ + wb;
                        for (uint32_t p = 0u; p < planes_per_grp; ++p) {
                            zero_small_tail(plane_[q0 + p] + off, pad_len);
                        }
                    }
                }

                sb = sb_end;
            }
        };

        parallel_for_plane_slabs(parallel_for, config_, groups, domain_t_, packet_bytes_, wb,
                                 run_group_range);
    }

    added_count_ = k_;
    folded_prefix_ = k_;
    finalized_ = true;
    return Status::Ok;
}

// ============================================================================
// Horizon-Free Additive Epoch Rebase & Reversible Wavefront DFS
// ============================================================================

namespace {

// Column strip count per dual plane for parallel top-Zeta, computed strictly from actual
// processed `dual_wb` (never padded width) so every strip processes >= `min_slab` bytes.
[[nodiscard]] inline size_t dual_zeta_col_strips(uint32_t eff_t,
                                                 size_t dual_wb,
                                                 size_t min_slab) noexcept {
    if (eff_t <= 1u || dual_wb == 0u) {
        return size_t{0u};
    }
    const size_t full_lines = dual_wb / kCacheLineBytes;
    const size_t min_lines = ceil_div_size(min_slab, kCacheLineBytes);
    const size_t max_z_cols = (min_lines > 0u) ? (full_lines / min_lines) : size_t{0u};
    if (max_z_cols == 0u) {
        return size_t{0u};
    }
    return std::min<size_t>(max_z_cols, ceil_div_size(static_cast<size_t>(eff_t), size_t{2u}));
}

// Overflow-safe (ILP32 & LP64) parallel top-Zeta across the 2 dual planes, absorbing any
// trailing `< 64 B` partial cache line into the last strip while guaranteeing every strip
// processes `>= min_slab` actual bytes with zero overlap and 64 B interior alignment.
inline void run_dual_zeta_parallel_impl(const KernelTable& kt,
                                        const ParallelForFn& parallel_for,
                                        uint32_t eff_t,
                                        uint8_t* const epoch_dual[2],
                                        size_t dst_stride,
                                        uint32_t M,
                                        const uint32_t* active_bits,
                                        uint32_t num_active,
                                        size_t dual_wb,
                                        size_t min_slab) noexcept {
    if (num_active == 0u || dual_wb == 0u) {
        return;
    }
    const size_t z_cols = dual_zeta_col_strips(eff_t, dual_wb, min_slab);
    if (z_cols >= size_t{1u}) {
        const size_t total_z = size_t{2u} * z_cols;
        const size_t chunks = std::min<size_t>(total_z, static_cast<size_t>(eff_t));
        const size_t full_lines = dual_wb / kCacheLineBytes;
        const size_t l_q = full_lines / z_cols;
        const size_t l_r = full_lines % z_cols;
        const size_t z_q = total_z / chunks;
        const size_t z_r = total_z % chunks;
        parallel_for.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
            const size_t tb = cb * z_q + std::min<size_t>(cb, z_r);
            const size_t te = ce * z_q + std::min<size_t>(ce, z_r);
            for (size_t tid = tb; tid < te; ++tid) {
                const uint32_t pl = static_cast<uint32_t>(tid / z_cols);
                const size_t ci = tid % z_cols;
                const size_t lb = ci * l_q + std::min<size_t>(ci, l_r);
                const size_t le = (ci + 1u) * l_q + std::min<size_t>(ci + 1u, l_r);
                const size_t sb = lb * kCacheLineBytes;
                const size_t se = (ci + 1u == z_cols) ? dual_wb : (le * kCacheLineBytes);
                if (sb < se) {
                    superset_zeta_plane_slice(kt, epoch_dual[pl], dst_stride, M, active_bits,
                                              num_active, sb, se - sb);
                }
            }
        });
    } else {
        superset_zeta_plane_slice(kt, epoch_dual[0], dst_stride, M, active_bits, num_active, 0u,
                                  dual_wb);
        superset_zeta_plane_slice(kt, epoch_dual[1], dst_stride, M, active_bits, num_active, 0u,
                                  dual_wb);
    }
}

template <typename ColFn>
inline void run_dual_col_parallel_impl(const ParallelForFn& parallel_for,
                                       const FountainConfig& cfg,
                                       uint32_t rows_fp,
                                       size_t packet_bytes,
                                       size_t dual_wb,
                                       ColFn&& col_fn) noexcept {
    const uint64_t fp = checked_footprint_u64(rows_fp, packet_bytes);
    const uint32_t eff_t = effective_parallel_threads(parallel_for, cfg, fp, true);
    const size_t min_par_dual =
        align_up(ceil_div_size(effective_min_slab_bytes(cfg), size_t{2u}), kCacheLineBytes);
    const size_t max_chunks = (min_par_dual > 0u) ? (dual_wb / min_par_dual) : size_t{0u};
    if (eff_t > 1u && max_chunks >= size_t{2u}) {
        const size_t chunks = std::min<size_t>(static_cast<size_t>(eff_t), max_chunks);
        const size_t full_lines = dual_wb / kCacheLineBytes;
        const size_t l_q = full_lines / chunks;
        const size_t l_r = full_lines % chunks;
        parallel_for.run(size_t{0u}, chunks, [&](size_t cb_i, size_t ce_i) noexcept {
            if (cb_i >= ce_i) {
                return;
            }
            const size_t b0 = (cb_i * l_q + std::min<size_t>(cb_i, l_r)) * kCacheLineBytes;
            const size_t b1 =
                (ce_i == chunks) ? dual_wb
                                 : ((ce_i * l_q + std::min<size_t>(ce_i, l_r)) * kCacheLineBytes);
            if (b0 < b1) {
                col_fn(b0, b1);
            }
        });
    } else {
        col_fn(size_t{0u}, dual_wb);
    }
}

// In-place forward/inverse and out-of-place multi-radix GF(2^8) primitives on strided rows
// {base + i + k * 2^st_lo : k = 0..2^rad - 1} for `rad in {1, 2, 3}` (R2/R4/R8, zero R16 spills).
inline void radix_group_fwd_inplace_strip(const KernelTable& kt,
                                          uint8_t* dp,
                                          size_t ds,
                                          uint32_t base,
                                          uint32_t st_lo,
                                          uint32_t rad,
                                          uint8_t shift8,
                                          size_t sb,
                                          size_t se) noexcept {
    const uint32_t half = uint32_t{1u} << st_lo;
    const size_t len = se - sb;
    if (rad == 1u) {
        if (shift8 == 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * ds + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * ds + sb;
                kt.xor_buf(dp + oy, dp + ox, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * ds + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * ds + sb;
                kt.bfly_r2_fwd_gf8(dp + ox, dp + oy, shift8, len);
            }
        }
        return;
    }
    const size_t step_stride = static_cast<size_t>(half) * ds;
    for (uint32_t i = 0u; i < half; ++i) {
        kt.fft_gf8(dp + static_cast<size_t>(base + i) * ds, step_stride, rad, shift8, sb, se);
    }
}

inline void radix_group_inv_inplace_strip(const KernelTable& kt,
                                          uint8_t* dp,
                                          size_t ds,
                                          uint32_t base,
                                          uint32_t st_lo,
                                          uint32_t rad,
                                          uint8_t shift8,
                                          size_t sb,
                                          size_t se) noexcept {
    const uint32_t half = uint32_t{1u} << st_lo;
    const size_t len = se - sb;
    if (rad == 1u) {
        if (shift8 == 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * ds + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * ds + sb;
                kt.xor_buf(dp + oy, dp + ox, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * ds + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * ds + sb;
                kt.bfly_r2_inv_gf8(dp + ox, dp + oy, shift8, len);
            }
        }
        return;
    }
    const size_t step_stride = static_cast<size_t>(half) * ds;
    for (uint32_t i = 0u; i < half; ++i) {
        kt.ifft_gf8(dp + static_cast<size_t>(base + i) * ds, step_stride, rad, shift8, sb, se);
    }
}

inline void radix_group_fwd_oop_strip(const KernelTable& kt,
                                      uint8_t* dp,
                                      const uint8_t* sp,
                                      size_t ds,
                                      uint32_t base,
                                      uint32_t st_lo,
                                      uint32_t rad,
                                      uint8_t shift8,
                                      size_t sb,
                                      size_t se,
                                      bool do_tail,
                                      size_t dual_wb) noexcept {
    const uint32_t half = uint32_t{1u} << st_lo;
    const uint32_t n_grp = uint32_t{1u} << rad;
    const size_t tail_len = do_tail ? (ds - dual_wb) : size_t{0u};
    const size_t step_stride = static_cast<size_t>(half) * ds;
    for (uint32_t i = 0u; i < half; ++i) {
        const size_t row_off = static_cast<size_t>(base + i) * ds;
        kt.fft_subcoset_gf8(dp + row_off, step_stride, sp + row_off, step_stride, rad, rad, 0u,
                            shift8, sb, se);
        if (do_tail) {
            for (uint32_t k = 0u; k < n_grp; ++k) {
                zero_small_tail(dp + row_off + static_cast<size_t>(k) * step_stride + dual_wb,
                                tail_len);
            }
        }
    }
}

inline void pack_ep0_row_strip(uint8_t* dst_row,
                               const uint8_t* src_lo_row,
                               const uint8_t* src_hi_row,
                               size_t L,
                               size_t dual_bytes,
                               size_t ds,
                               size_t sb,
                               size_t se,
                               bool do_tail,
                               size_t dual_wb) noexcept {
    if (sb == 0u && se >= dual_bytes) {
        std::memcpy(dst_row, src_lo_row, L);
        std::memcpy(dst_row + L, src_hi_row, L);
        const size_t z_end = do_tail ? ds : se;
        if (z_end > dual_bytes) {
            zero_small_tail(dst_row + dual_bytes, z_end - dual_bytes);
        }
        return;
    }
    if (sb < L) {
        const size_t lo_e = std::min<size_t>(se, L);
        std::memcpy(dst_row + sb, src_lo_row + sb, lo_e - sb);
    }
    if (se > L && sb < dual_bytes) {
        const size_t hi_b = std::max<size_t>(sb, L);
        const size_t hi_e = std::min<size_t>(se, dual_bytes);
        std::memcpy(dst_row + hi_b, src_hi_row + (hi_b - L), hi_e - hi_b);
    }
    if (se > dual_bytes) {
        const size_t pad_b = std::max<size_t>(sb, dual_bytes);
        zero_small_tail(dst_row + pad_b, se - pad_b);
    }
    if (do_tail) {
        zero_small_tail(dst_row + dual_wb, ds - dual_wb);
    }
}

inline void radix_group_ep0_pack_fwd_strip(const KernelTable& kt,
                                           uint8_t* dp,
                                           const uint8_t* src_lo,
                                           const uint8_t* src_hi,
                                           size_t L,
                                           size_t dual_bytes,
                                           size_t rs,
                                           size_t ds,
                                           uint32_t st_lo,
                                           uint32_t rad,
                                           uint8_t shift8,
                                           size_t sb,
                                           size_t se,
                                           bool do_tail,
                                           size_t dual_wb) noexcept {
    const uint32_t half = uint32_t{1u} << st_lo;
    const size_t step_stride = static_cast<size_t>(half) * ds;
    const size_t len = se - sb;
    auto bfly_r2 = [&](uint8_t* dx, uint8_t* dy, uint8_t w8) noexcept {
        if (w8 == 0u) {
            kt.xor_buf(dy + sb, dx + sb, len);
        } else {
            kt.bfly_r2_fwd_gf8(dx + sb, dy + sb, w8, len);
        }
    };
    auto pack_pair_r2 = [&](uint32_t r0, uint32_t r1, uint8_t w8) noexcept {
        uint8_t* const d0 = dp + static_cast<size_t>(r0) * ds;
        uint8_t* const d1 = dp + static_cast<size_t>(r1) * ds;
        const size_t s0 = static_cast<size_t>(r0) * rs;
        const size_t s1 = static_cast<size_t>(r1) * rs;
        pack_ep0_row_strip(d0, src_lo + s0, src_hi + s0, L, dual_bytes, ds, sb, se, do_tail,
                           dual_wb);
        pack_ep0_row_strip(d1, src_lo + s1, src_hi + s1, L, dual_bytes, ds, sb, se, do_tail,
                           dual_wb);
        bfly_r2(d0, d1, w8);
    };

    // Pack pairs (at most 6 active streams <= 8-way L2 / 12-way L1d) so top-stage butterflies run
    // immediately on L1d-hot rows without 12-way set-conflict thrashing at M >= 16384.
    if (rad == 1u) {
        for (uint32_t i = 0u; i < half; ++i) {
            pack_pair_r2(i, i + half, shift8);
        }
        return;
    }
    if (rad == 2u) {
        const uint8_t w_hi = eval_s_gf8(1u, shift8);
        const uint8_t w_lo0 = shift8;
        const uint8_t w_lo1 = static_cast<uint8_t>(shift8 ^ omega8(2u));
        for (uint32_t i = 0u; i < half; ++i) {
            pack_pair_r2(i, i + (half << 1u), w_hi);
            pack_pair_r2(i + half, i + 3u * half, w_hi);
            uint8_t* const d0 = dp + static_cast<size_t>(i) * ds;
            uint8_t* const d1 = d0 + step_stride;
            uint8_t* const d2 = d1 + step_stride;
            uint8_t* const d3 = d2 + step_stride;
            bfly_r2(d0, d1, w_lo0);
            bfly_r2(d2, d3, w_lo1);
        }
        return;
    }
    // rad == 3u: 4 pairs of 6-stream top-stage pack+R2 followed by two L1d-hot R4 butterflies.
    const uint8_t w_top = eval_s_gf8(2u, shift8);
    const uint8_t sh_hi = static_cast<uint8_t>(shift8 ^ omega8(4u));
    const uint32_t h4 = half << 2u;
    const size_t s4 = step_stride << 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t r0 = i + k * half;
            pack_pair_r2(r0, r0 + h4, w_top);
        }
        uint8_t* const base_p = dp + static_cast<size_t>(i) * ds;
        kt.fft_gf8(base_p, step_stride, 2u, shift8, sb, se);
        kt.fft_gf8(base_p + s4, step_stride, 2u, sh_hi, sb, se);
    }
}

inline void radix_root_switch_strip(const KernelTable& kt,
                                    uint8_t* dp,
                                    size_t ds,
                                    uint32_t st_lo,
                                    uint32_t rad,
                                    uint8_t old_shift8,
                                    uint8_t new_shift8,
                                    size_t sb,
                                    size_t se) noexcept {
    if (old_shift8 == new_shift8) {
        return;
    }
    const uint32_t half = uint32_t{1u} << st_lo;
    const size_t len = se - sb;
    if (rad == 1u) {
        const uint8_t dw = static_cast<uint8_t>(old_shift8 ^ new_shift8);
        for (uint32_t i = 0u; i < half; ++i) {
            uint8_t* const dx = dp + static_cast<size_t>(i) * ds + sb;
            uint8_t* const dy = dp + static_cast<size_t>(i + half) * ds + sb;
            kt.xor_buf(dy, dx, len);
            kt.bfly_r2_fwd_gf8(dx, dy, dw, len);
        }
        return;
    }
    // Back-to-back L1d-hot inverse + forward on the same n_grp rows: 1 DRAM pass instead of 2!
    const size_t step_stride = static_cast<size_t>(half) * ds;
    for (uint32_t i = 0u; i < half; ++i) {
        uint8_t* const base_p = dp + static_cast<size_t>(i) * ds;
        kt.ifft_gf8(base_p, step_stride, rad, old_shift8, sb, se);
        kt.fft_gf8(base_p, step_stride, rad, new_shift8, sb, se);
    }
}

// Bottom-up multi-radix inverse restoration of marked outer GF(2^8) wavefront levels
// directly in-place on `epoch_dual_[0..1]`. Publishes cleared bits strictly post-join.
inline void restore_wavefront_levels_impl(const KernelTable& kt,
                                          const FountainConfig& cfg,
                                          uint8_t* const epoch_dual[2],
                                          EncoderAuxState* aux,
                                          uint32_t log_m,
                                          size_t packet_bytes,
                                          size_t dual_bytes,
                                          size_t dual_simd_bytes,
                                          size_t ds,
                                          const ParallelForFn& parallel_for) noexcept {
    if (aux == nullptr || !aux->wf_active || log_m <= 8u) {
        if (aux != nullptr) {
            clear_wavefront_bits(aux);
        }
        return;
    }
    const MultiRadixSchedule sched = build_nodfs_wavefront_schedule(log_m, dual_bytes);
    uint32_t max_rows_touched = 0u;
    uint32_t rest_mask[3]{};
    for (uint32_t lvl = 0u; lvl < sched.num_levels; ++lvl) {
        const uint32_t m = aux->wf_lvl_mask[lvl];
        rest_mask[lvl] = m;
        if (m != 0u) {
            const uint32_t grp_rows = uint32_t{1u} << (sched.st_lo[lvl] + sched.rad[lvl]);
            const uint32_t rows = static_cast<uint32_t>(std::popcount(m)) * grp_rows;
            if (rows > max_rows_touched) {
                max_rows_touched = rows;
            }
        }
    }
    if (max_rows_touched == 0u) {
        clear_wavefront_bits(aux);
        return;
    }
    SERVAL_ENC_DIAG_INC(kEncDiagWfRestore);

    const uint16_t blk_shift16 =
        (log_m < 16u) ? omega16(static_cast<uint16_t>(aux->wf_local_blk << log_m)) : uint16_t{0u};
    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes, dual_simd_bytes, ds);

    run_dual_col_parallel_impl(
        parallel_for, cfg, max_rows_touched, packet_bytes, dual_wb,
        [&](size_t b0, size_t b1) noexcept {
            for (uint32_t p = 0u; p < 2u; ++p) {
                uint8_t* const dp = epoch_dual[p];
                for (uint32_t lvl = sched.num_levels; lvl-- > 0u;) {
                    uint32_t bits = rest_mask[lvl];
                    if (bits == 0u) {
                        continue;
                    }
                    const uint32_t st_lo = sched.st_lo[lvl];
                    const uint32_t rad = sched.rad[lvl];
                    const uint32_t grp_shift = st_lo + rad;
                    for (uint32_t g = 0u; bits != 0u; ++g, bits >>= 1u) {
                        if ((bits & 1u) == 0u) {
                            continue;
                        }
                        const uint32_t base = g << grp_shift;
                        const uint16_t cur_shift = static_cast<uint16_t>(
                            blk_shift16 ^ omega16(static_cast<uint16_t>(base)));
                        const uint8_t shift8 =
                            static_cast<uint8_t>(eval_s_gf16(st_lo, cur_shift));
                        radix_group_inv_inplace_strip(kt, dp, ds, base, st_lo, rad, shift8, b0,
                                                      b1);
                    }
                }
            }
        });

    clear_wavefront_bits(aux);
}

// Helper: run a set of superset-zeta bits on a contiguous row block `[row_begin, row_begin + nrows)`
// of one dual plane `dp` on byte range `[col_off, col_off + len)`. All bits MUST be `< log2(nrows)`.
inline void superset_zeta_block_bits(const KernelTable& kt,
                                     uint8_t* dp,
                                     size_t ds,
                                     uint32_t row_begin,
                                     uint32_t nrows,
                                     const uint8_t* bits,
                                     uint32_t nbits,
                                     size_t col_off,
                                     size_t len) noexcept {
    if (nbits == 0u || len == 0u) {
        return;
    }
    uint32_t bits32[16]{};
    for (uint32_t bi = 0u; bi < nbits; ++bi) {
        bits32[bi] = bits[bi];
    }
    uint8_t* const base_ptr = dp + static_cast<size_t>(row_begin) * ds + col_off;
    if ((ds <= size_t{4096u}) && (len <= size_t{2048u})) {
        superset_zeta_stages_fused(kt, base_ptr, ds, nrows, bits32, nbits, len, true);
    } else {
        for (uint32_t a = 0u; a < nbits; ++a) {
            const uint32_t step = uint32_t{1u} << bits32[a];
            const uint32_t dbl = step << 1u;
            const size_t step_bytes = static_cast<size_t>(step) * ds;
            for (uint32_t base = 0u; base < nrows; base += dbl) {
                uint8_t* rx = base_ptr + static_cast<size_t>(base) * ds;
                for (uint32_t off = 0u; off < step; ++off, rx += ds) {
                    kt.xor_buf(rx, rx + step_bytes, len);
                }
            }
        }
    }
}

// Helper: execute one 64 B-aligned column strip `[cb, ce)` of full direct rebase
// (PreScale + cache-blocked Superset-Zeta + PostScale) into `dst_dual[0..1]`.
inline void run_direct_rebase_col_strip(const KernelTable& kt,
                                        const AdditiveRebasePlan& plan,
                                        const uint32_t* nz_h,
                                        const uint16_t* nz_a,
                                        uint32_t nz_cnt,
                                        const uint8_t* const plane[4],
                                        uint8_t* const dst_dual[2],
                                        uint32_t M,
                                        size_t L,
                                        size_t src_stride,
                                        size_t dual_bytes,
                                        size_t dst_stride,
                                        size_t dual_wb,
                                        size_t cb,
                                        size_t ce) noexcept {
    const auto& log_tbl = gf16_log_exp_tables();
    const size_t len = ce - cb;
    const bool full_width = (cb == 0u && ce == L);
    const bool do_tail_zero = (ce == L) && (dual_bytes < dst_stride);
    const uint32_t hi_blocks = (M + 255u) >> 8u;

    if (plan.outer_h == 1u) {
        for (uint32_t k_hi = 0u; k_hi < hi_blocks; ++k_hi) {
            const uint32_t wh = plan.w_hi[k_hi];
            const uint32_t k_base = k_hi << 8u;
            const uint32_t k_end = std::min<uint32_t>(256u, M - k_base);
            for (uint32_t k_lo = 0u; k_lo < k_end; ++k_lo) {
                const uint32_t k = k_base | k_lo;
                const uint32_t wk =
                    (k_hi == 0u) ? plan.w_lo[k_lo]
                                 : gf32_mul_log_with_tables(wh, plan.w_lo[k_lo], log_tbl);
                const size_t soff = static_cast<size_t>(k) * src_stride + cb;
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = dst_dual[0] + doff + cb;
                uint8_t* const d1 = dst_dual[1] + doff + cb;
                uint8_t* const d2 = dst_dual[0] + doff + L + cb;
                uint8_t* const d3 = dst_dual[1] + doff + L + cb;
                scale_4plane_row(kt, d0, d1, d2, d3, plane[0] + soff, plane[1] + soff,
                                 plane[2] + soff, plane[3] + soff, wk, len);
                if (do_tail_zero) {
                    zero_small_tail(dst_dual[0] + doff + dual_bytes, dst_stride - dual_bytes);
                    zero_small_tail(dst_dual[1] + doff + dual_bytes, dst_stride - dual_bytes);
                }
            }
        }
    } else {
        for (uint32_t k_hi = 0u; k_hi < hi_blocks; ++k_hi) {
            const uint32_t wh = plan.w_hi[k_hi];
            const uint32_t k_base = k_hi << 8u;
            const uint32_t k_end = std::min<uint32_t>(256u, M - k_base);
            for (uint32_t k_lo = 0u; k_lo < k_end; ++k_lo) {
                const uint32_t k = k_base | k_lo;
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = dst_dual[0] + doff + cb;
                uint8_t* const d1 = dst_dual[1] + doff + cb;
                uint8_t* const d2 = dst_dual[0] + doff + L + cb;
                uint8_t* const d3 = dst_dual[1] + doff + L + cb;
                const size_t s0_off = static_cast<size_t>(k) * src_stride + cb;
                std::memcpy(d0, plane[0] + s0_off, len);
                std::memcpy(d1, plane[1] + s0_off, len);
                std::memcpy(d2, plane[2] + s0_off, len);
                std::memcpy(d3, plane[3] + s0_off, len);
                for (uint32_t m = 0u; m < nz_cnt; ++m) {
                    const size_t sh_off =
                        (static_cast<size_t>(nz_h[m] << 16u) | k) * src_stride + cb;
                    mul_add_2plane_gf16_opt(kt, d0, d1, plane[0] + sh_off, plane[1] + sh_off,
                                            nz_a[m], len);
                    mul_add_2plane_gf16_opt(kt, d2, d3, plane[2] + sh_off, plane[3] + sh_off,
                                            nz_a[m], len);
                }
                const uint32_t wk =
                    (k_hi == 0u) ? plan.w_lo[k_lo]
                                 : gf32_mul_log_with_tables(wh, plan.w_lo[k_lo], log_tbl);
                scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wk, len);
                if (do_tail_zero) {
                    zero_small_tail(dst_dual[0] + doff + dual_bytes, dst_stride - dual_bytes);
                    zero_small_tail(dst_dual[1] + doff + dual_bytes, dst_stride - dual_bytes);
                }
            }
        }
    }

    if (full_width) {
        superset_zeta_plane_slice(kt, dst_dual[0], dst_stride, M, plan.active_bits,
                                  plan.num_active, 0u, dual_wb);
        superset_zeta_plane_slice(kt, dst_dual[1], dst_stride, M, plan.active_bits,
                                  plan.num_active, 0u, dual_wb);
    } else {
        superset_zeta_plane_slice(kt, dst_dual[0], dst_stride, M, plan.active_bits,
                                  plan.num_active, cb, len);
        superset_zeta_plane_slice(kt, dst_dual[0], dst_stride, M, plan.active_bits,
                                  plan.num_active, L + cb, len);
        superset_zeta_plane_slice(kt, dst_dual[1], dst_stride, M, plan.active_bits,
                                  plan.num_active, cb, len);
        superset_zeta_plane_slice(kt, dst_dual[1], dst_stride, M, plan.active_bits,
                                  plan.num_active, L + cb, len);
    }

    for (uint32_t k_hi = 0u; k_hi < hi_blocks; ++k_hi) {
        const uint32_t whi = plan.w_hi_inv[k_hi];
        const uint32_t k_base = k_hi << 8u;
        const uint32_t k_end = std::min<uint32_t>(256u, M - k_base);
        for (uint32_t k_lo = 0u; k_lo < k_end; ++k_lo) {
            const uint32_t k = k_base | k_lo;
            if (k == 0u) {
                continue;
            }
            const uint32_t wki =
                (k_hi == 0u) ? plan.w_lo_inv[k_lo]
                             : gf32_mul_log_with_tables(whi, plan.w_lo_inv[k_lo], log_tbl);
            const size_t doff = static_cast<size_t>(k) * dst_stride;
            uint8_t* const d0 = dst_dual[0] + doff + cb;
            uint8_t* const d1 = dst_dual[1] + doff + cb;
            uint8_t* const d2 = dst_dual[0] + doff + L + cb;
            uint8_t* const d3 = dst_dual[1] + doff + L + cb;
            scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wki, len);
        }
    }
}

// Prepare reversible multi-radix GF(2^8) wavefront on `epoch_dual_` for `(epoch, local_blk,
// out_off)` (NoDfs 2.01x RAM policy): updates ancestor levels `[0 .. stop_lvl_excl)` reversibly
// in-place on `epoch_dual_`, then evaluates the final `2^eval_log`-row leaf or L3 frontier
// out-of-place into `dst0, dst1` (`2^eval_log * ds` each) without mutating rows below
// `stop_lvl_excl`. Publishes updated wavefront masks strictly post-join!
inline void eval_wavefront_region_to_impl(const KernelTable& kt,
                                          const FountainConfig& cfg,
                                          uint8_t* const epoch_dual[2],
                                          EncoderAuxState* aux,
                                          uint32_t M,
                                          uint32_t log_m,
                                          size_t packet_bytes,
                                          size_t dual_bytes,
                                          size_t dual_simd_bytes,
                                          size_t ds,
                                          uint32_t epoch,
                                          uint32_t local_blk,
                                          uint32_t out_off,
                                          uint32_t eval_log,
                                          uint32_t stop_lvl_excl,
                                          uint32_t sub_log,
                                          uint32_t sub_off,
                                          uint8_t* dst0,
                                          uint8_t* dst1,
                                          const ParallelForFn& parallel_for) noexcept {
    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes, dual_simd_bytes, ds);
    const uint16_t blk_shift16 =
        (log_m < 16u) ? omega16(static_cast<uint16_t>(local_blk << log_m)) : uint16_t{0u};
    const uint16_t out_shift16 =
        static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(out_off)));
    const uint32_t eff_sub_log = std::min<uint32_t>(sub_log, eval_log);
    const uint32_t eff_sub_off =
        (eff_sub_log == eval_log) ? 0u : (sub_off & ~((uint32_t{1u} << eff_sub_log) - 1u));

    // Zero outer in-place levels (M <= 256 OR root-level 1K/2K transient frontier on canonical
    // epoch_dual_): single OOP fft_subcoset_gf16 with zero writes to epoch_dual_!
    if (log_m <= 8u || stop_lvl_excl == 0u) {
        const PlaneSlab dst_slab = make_slab2(dst0, dst1, ds);
        const ConstPlaneSlab src_slab = make_const_slab2(
            epoch_dual[0] + static_cast<size_t>(out_off) * ds,
            epoch_dual[1] + static_cast<size_t>(out_off) * ds, ds);
        run_dual_col_parallel_impl(
            parallel_for, cfg, uint32_t{1u} << eval_log, packet_bytes, dual_wb,
            [&](size_t b0, size_t b1) noexcept {
                kt.fft_subcoset_gf16(dst_slab, src_slab, eval_log, eff_sub_log, eff_sub_off,
                                     out_shift16, b0, b1);
            });
        return;
    }

    const MultiRadixSchedule sched = build_nodfs_wavefront_schedule(log_m, dual_bytes);
    const uint32_t eff_stop = std::min<uint32_t>(stop_lvl_excl, sched.num_levels);
    const bool blk_switch =
        aux->wf_active && aux->wf_epoch == epoch && aux->wf_local_blk != local_blk;
    if (!aux->wf_active || aux->wf_epoch != epoch) {
        clear_wavefront_bits(aux);
        aux->wf_epoch = epoch;
        aux->wf_local_blk = local_blk;
    }

    uint32_t rest_mask[3]{};
    bool has_lower_restore = false;
    const uint16_t restore_blk_shift16 =
        blk_switch ? omega16(static_cast<uint16_t>(aux->wf_local_blk << log_m)) : blk_shift16;
    bool root_stays_expanded = false;
    bool do_root_switch = false;
    uint8_t old_root_shift8 = 0u;
    uint8_t new_root_shift8 = 0u;
    uint32_t work_rows = uint32_t{1u} << eval_log;
    bool used_r8 = false;

    if (blk_switch) {
        for (uint32_t lvl = 1u; lvl < sched.num_levels; ++lvl) {
            const uint32_t m = aux->wf_lvl_mask[lvl];
            rest_mask[lvl] = m;
            if (m != 0u) {
                has_lower_restore = true;
                const uint32_t grp_rows = uint32_t{1u} << (sched.st_lo[lvl] + sched.rad[lvl]);
                const uint32_t rows = static_cast<uint32_t>(std::popcount(m)) * grp_rows;
                if (rows > work_rows) {
                    work_rows = rows;
                }
                if (sched.rad[lvl] == 3u) {
                    used_r8 = true;
                }
            }
        }
        // Carbon #1151 #2 & Astra #1154 P0-2: only switch root if lvl 0 was actually expanded!
        if ((aux->wf_lvl_mask[0] & 1u) != 0u) {
            root_stays_expanded = true;
            old_root_shift8 = static_cast<uint8_t>(eval_s_gf16(sched.st_lo[0], restore_blk_shift16));
            new_root_shift8 = static_cast<uint8_t>(eval_s_gf16(sched.st_lo[0], blk_shift16));
            if (old_root_shift8 != new_root_shift8) {
                do_root_switch = true;
                if (M > work_rows) {
                    work_rows = M;
                }
                if (sched.rad[0] == 3u) {
                    used_r8 = true;
                }
            }
        }
    }

    uint32_t pend_lvl[3]{};
    uint32_t pend_g[3]{};
    uint8_t pend_shift8[3]{};
    uint32_t pend_cnt = 0u;
    for (uint32_t lvl = 0u; lvl < eff_stop; ++lvl) {
        const uint32_t grp_shift = sched.st_lo[lvl] + sched.rad[lvl];
        const uint32_t g = out_off >> grp_shift;
        const bool already_exp =
            blk_switch ? (lvl == 0u && root_stays_expanded)
                       : (((aux->wf_lvl_mask[lvl] >> g) & 1u) != 0u);
        if (!already_exp) {
            const uint32_t base = g << grp_shift;
            const uint16_t cur_shift =
                static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(base)));
            pend_lvl[pend_cnt] = lvl;
            pend_g[pend_cnt] = g;
            pend_shift8[pend_cnt] = static_cast<uint8_t>(eval_s_gf16(sched.st_lo[lvl], cur_shift));
            ++pend_cnt;
            const uint32_t grp_rows = uint32_t{1u} << grp_shift;
            if (grp_rows > work_rows) {
                work_rows = grp_rows;
            }
            if (sched.rad[lvl] == 3u) {
                used_r8 = true;
            }
        }
    }

    if (has_lower_restore || (do_root_switch && sched.rad[0] >= 2u)) {
        SERVAL_ENC_DIAG_INC(kEncDiagWfRestore);
    }
    if (do_root_switch) {
        SERVAL_ENC_DIAG_INC(kEncDiagWfRetwiddle);
    }
    if (used_r8) {
        SERVAL_ENC_DIAG_INC(kEncDiagDfsRadix8);
    }

    const PlaneSlab dst_slab = make_slab2(dst0, dst1, ds);
    const ConstPlaneSlab out_src_slab = make_const_slab2(
        epoch_dual[0] + static_cast<size_t>(out_off) * ds,
        epoch_dual[1] + static_cast<size_t>(out_off) * ds, ds);

    // Single fused parallel region: full-width Restore -> Root Switch -> Multi-Radix Expand
    // -> OOP Leaf/Frontier FFT (zero artificial strip splitting, avoiding STLB thrashing at large S).
    run_dual_col_parallel_impl(
        parallel_for, cfg, work_rows, packet_bytes, dual_wb,
        [&](size_t b0, size_t b1) noexcept {
            if (has_lower_restore || do_root_switch || pend_cnt > 0u) {
                for (uint32_t p = 0u; p < 2u; ++p) {
                    uint8_t* const dp = epoch_dual[p];
                    if (has_lower_restore) {
                        for (uint32_t lvl = sched.num_levels; lvl-- > 1u;) {
                            uint32_t bits = rest_mask[lvl];
                            if (bits == 0u) {
                                continue;
                            }
                            const uint32_t st_lo = sched.st_lo[lvl];
                            const uint32_t rad = sched.rad[lvl];
                            const uint32_t grp_shift = st_lo + rad;
                            for (uint32_t g = 0u; bits != 0u; ++g, bits >>= 1u) {
                                if ((bits & 1u) == 0u) {
                                    continue;
                                }
                                const uint32_t base = g << grp_shift;
                                const uint16_t cur_shift = static_cast<uint16_t>(
                                    restore_blk_shift16 ^ omega16(static_cast<uint16_t>(base)));
                                const uint8_t shift8 =
                                    static_cast<uint8_t>(eval_s_gf16(st_lo, cur_shift));
                                radix_group_inv_inplace_strip(kt, dp, ds, base, st_lo, rad, shift8,
                                                              b0, b1);
                            }
                        }
                    }
                    if (do_root_switch) {
                        radix_root_switch_strip(kt, dp, ds, sched.st_lo[0], sched.rad[0],
                                                old_root_shift8, new_root_shift8, b0, b1);
                    }
                    for (uint32_t k = 0u; k < pend_cnt; ++k) {
                        const uint32_t lvl = pend_lvl[k];
                        const uint32_t st_lo = sched.st_lo[lvl];
                        const uint32_t rad = sched.rad[lvl];
                        const uint32_t base = pend_g[k] << (st_lo + rad);
                        radix_group_fwd_inplace_strip(kt, dp, ds, base, st_lo, rad, pend_shift8[k],
                                                      b0, b1);
                    }
                }
            }
            kt.fft_subcoset_gf16(dst_slab, out_src_slab, eval_log, eff_sub_log, eff_sub_off,
                                 out_shift16, b0, b1);
        });

    // Publish restored/expanded bits strictly post-join.
    if (blk_switch) {
        aux->wf_lvl_mask[1] = 0u;
        aux->wf_lvl_mask[2] = 0u;
        aux->wf_local_blk = local_blk;
    }
    for (uint32_t k = 0u; k < pend_cnt; ++k) {
        aux->wf_lvl_mask[pend_lvl[k]] |= (uint32_t{1u} << pend_g[k]);
    }
    aux->wf_active =
        ((aux->wf_lvl_mask[0] | aux->wf_lvl_mask[1] | aux->wf_lvl_mask[2]) != 0u);
}

inline void eval_wavefront_leaf_to_impl(const KernelTable& kt,
                                        const FountainConfig& cfg,
                                        uint8_t* const epoch_dual[2],
                                        EncoderAuxState* aux,
                                        uint32_t M,
                                        uint32_t log_m,
                                        size_t packet_bytes,
                                        size_t dual_bytes,
                                        size_t dual_simd_bytes,
                                        size_t ds,
                                        uint32_t epoch,
                                        uint32_t local_blk,
                                        uint32_t leaf,
                                        uint32_t sub_log,
                                        uint32_t sub_off,
                                        uint8_t* dst0,
                                        uint8_t* dst1,
                                        const ParallelForFn& parallel_for) noexcept {
    const uint32_t leaf_log = std::min<uint32_t>(log_m, 8u);
    const MultiRadixSchedule sched = build_nodfs_wavefront_schedule(log_m, dual_bytes);
    eval_wavefront_region_to_impl(kt, cfg, epoch_dual, aux, M, log_m, packet_bytes, dual_bytes,
                                  dual_simd_bytes, ds, epoch, local_blk, leaf << leaf_log,
                                  leaf_log, sched.num_levels, sub_log, sub_off, dst0, dst1,
                                  parallel_for);
}

// Evaluate an unexpanded Full-policy multi-radix bottom frontier (`frontier_log in {10, 11}`) in
// `dfs_dual_` via kernel-fused `kt.fft_gf16` / `kt.fft_subcoset_gf16`, publishing all ancestor and
// frontier leaf bits strictly post-join.
inline void dfs_eval_frontier_impl(const KernelTable& kt,
                                   const FountainConfig& cfg,
                                   uint8_t* const plane[4],
                                   uint8_t* const epoch_dual[2],
                                   uint8_t* const dfs_dual[2],
                                   EncoderAuxState* aux,
                                   uint32_t M,
                                   uint32_t log_m,
                                   uint32_t leaf_log,
                                   size_t packet_bytes,
                                   size_t plane_bytes,
                                   size_t row_stride,
                                   size_t dual_bytes,
                                   size_t dual_simd_bytes,
                                   size_t ds,
                                   uint32_t epoch,
                                   uint32_t local_blk,
                                   uint32_t frontier_idx,
                                   bool same_blk,
                                   const ParallelForFn& parallel_for) noexcept {
    const MultiRadixSchedule sched = build_multi_radix_schedule(log_m, leaf_log);
    const uint32_t last_lvl = sched.num_levels - 1u;
    const uint32_t frontier_log = leaf_log + sched.rad[last_lvl];
    const uint32_t frontier_rows = uint32_t{1u} << frontier_log;
    const uint32_t frontier_leaves = uint32_t{1u} << sched.rad[last_lvl];
    const uint32_t f_off = frontier_idx << frontier_log;
    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes, dual_simd_bytes, ds);
    const uint16_t blk_shift16 =
        (log_m < 16u) ? omega16(static_cast<uint16_t>(local_blk << log_m)) : uint16_t{0u};
    const uint16_t f_shift16 =
        static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(f_off)));

    if (!same_blk) {
        clear_dfs_bits(aux);
    }

    // Astra #1154 P0-3: When M in {1024, 2048}, num_levels == 1 so last_lvl == 0 IS the root
    // (reachable strictly on epoch >= 1 since Epoch-0 Path B requires ep_span < M).
    // Run directly on canonical epoch_dual_ (bypassing Level-0 fft_gf8!).
    if (last_lvl == 0u && epoch >= 1u) {
        SERVAL_ENC_DIAG_INC(kEncDiagDfsFrontierFft);
        const PlaneSlab dfs_slab = make_slab2(dfs_dual[0], dfs_dual[1], ds);
        const ConstPlaneSlab ep_slab = make_const_slab2(epoch_dual[0], epoch_dual[1], ds);
        run_dual_col_parallel_impl(
            parallel_for, cfg, M, packet_bytes, dual_wb, [&](size_t b0, size_t b1) noexcept {
                kt.fft_subcoset_gf16(dfs_slab, ep_slab, frontier_log, frontier_log, 0u,
                                     blk_shift16, b0, b1);
                if (b1 == dual_wb && dual_wb < ds) {
                    const size_t tail_len = ds - dual_wb;
                    for (uint32_t r = 0u; r < M; ++r) {
                        const size_t roff = static_cast<size_t>(r) * ds + dual_wb;
                        zero_small_tail(dfs_dual[0] + roff, tail_len);
                        zero_small_tail(dfs_dual[1] + roff, tail_len);
                    }
                }
            });
        aux->dfs_lvl_mask[0] |= 1u;
        dfs_frontier_mark_eval(aux, 0u, frontier_leaves);
        return;
    }

    // last_lvl >= 1 (M >= 4096): collect unexpanded ancestor levels [0 .. last_lvl - 1].
    uint32_t pend_lvl[2]{};
    uint32_t pend_g[2]{};
    uint8_t pend_shift8[2]{};
    uint32_t pend_cnt = 0u;
    uint32_t work_rows = frontier_rows;
    bool used_r8 = false;
    for (uint32_t lvl = 0u; lvl < last_lvl; ++lvl) {
        const uint32_t grp_shift = sched.st_lo[lvl] + sched.rad[lvl];
        const uint32_t g = f_off >> grp_shift;
        if (((aux->dfs_lvl_mask[lvl] >> g) & 1u) == 0u) {
            const uint32_t base = g << grp_shift;
            const uint16_t cur_shift =
                static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(base)));
            pend_lvl[pend_cnt] = lvl;
            pend_g[pend_cnt] = g;
            pend_shift8[pend_cnt] = static_cast<uint8_t>(eval_s_gf16(sched.st_lo[lvl], cur_shift));
            ++pend_cnt;
            const uint32_t grp_rows = uint32_t{1u} << grp_shift;
            if (grp_rows > work_rows) {
                work_rows = grp_rows;
            }
            if (sched.rad[lvl] == 3u) {
                used_r8 = true;
            }
        }
    }

    SERVAL_ENC_DIAG_INC(kEncDiagDfsFrontierFft);
    if (used_r8) {
        SERVAL_ENC_DIAG_INC(kEncDiagDfsRadix8);
    }

    const PlaneSlab f_slab = make_slab2(dfs_dual[0] + static_cast<size_t>(f_off) * ds,
                                        dfs_dual[1] + static_cast<size_t>(f_off) * ds, ds);

    run_dual_col_parallel_impl(
        parallel_for, cfg, work_rows, packet_bytes, dual_wb, [&](size_t b0, size_t b1) noexcept {
            if (pend_cnt > 0u) {
                const bool do_tail = (b1 == dual_wb) && (dual_wb < ds);
                for (uint32_t p = 0u; p < 2u; ++p) {
                    uint8_t* const dp = dfs_dual[p];
                    for (uint32_t k = 0u; k < pend_cnt; ++k) {
                        const uint32_t lvl = pend_lvl[k];
                        const uint32_t st_lo = sched.st_lo[lvl];
                        const uint32_t rad = sched.rad[lvl];
                        const uint32_t base = pend_g[k] << (st_lo + rad);
                        if (lvl == 0u) {
                            if (epoch >= 1u) {
                                radix_group_fwd_oop_strip(kt, dp, epoch_dual[p], ds, base, st_lo,
                                                          rad, pend_shift8[k], b0, b1, do_tail,
                                                          dual_wb);
                            } else {
                                radix_group_ep0_pack_fwd_strip(
                                    kt, dp, plane[p], plane[p + 2u], plane_bytes, dual_bytes,
                                    row_stride, ds, st_lo, rad, pend_shift8[k], b0, b1, do_tail,
                                    dual_wb);
                            }
                        } else {
                            radix_group_fwd_inplace_strip(kt, dp, ds, base, st_lo, rad,
                                                          pend_shift8[k], b0, b1);
                        }
                    }
                }
            }
            kt.fft_gf16(f_slab, frontier_log, f_shift16, b0, b1);
        });

    for (uint32_t k = 0u; k < pend_cnt; ++k) {
        aux->dfs_lvl_mask[pend_lvl[k]] |= (uint32_t{1u} << pend_g[k]);
    }
    aux->dfs_lvl_mask[last_lvl] |= (uint32_t{1u} << frontier_idx);
    dfs_frontier_mark_eval(aux, frontier_idx * frontier_leaves, frontier_leaves);
}

// ============================================================================
// Wave D F3-Alt: Incremental Double-Buffered Epoch Rebase & FFT Micro-Stepping
// ============================================================================

[[nodiscard]] inline uint32_t insert_zero_bit_u32(uint32_t x, uint32_t bit) noexcept {
    const uint32_t lo_mask = (uint32_t{1u} << bit) - 1u;
    return ((x & ~lo_mask) << 1u) | (x & lo_mask);
}

inline void superset_zeta_pass_slice(const KernelTable& kt,
                                     uint8_t* dp,
                                     size_t ds,
                                     uint32_t b0,
                                     uint32_t b1,
                                     uint32_t nbits,
                                     uint32_t f_begin,
                                     uint32_t f_end,
                                     size_t len) noexcept {
    if (f_begin >= f_end || len == 0u) {
        return;
    }
    if (nbits == 2u) {
        const size_t os0 = (size_t{1u} << b0) * ds;
        const size_t os1 = (size_t{1u} << b1) * ds;
        for (uint32_t f = f_begin; f < f_end; ++f) {
            const uint32_t r = insert_zero_bit_u32(insert_zero_bit_u32(f, b0), b1);
            uint8_t* const r0 = dp + static_cast<size_t>(r) * ds;
            uint8_t* const r1 = r0 + os0;
            uint8_t* const r2 = r0 + os1;
            uint8_t* const r3 = r1 + os1;
            kt.xor_buf(r0, r1, len);
            kt.xor_buf(r2, r3, len);
            kt.xor_buf(r0, r2, len);
            kt.xor_buf(r1, r3, len);
        }
    } else {
        const size_t os0 = (size_t{1u} << b0) * ds;
        for (uint32_t f = f_begin; f < f_end; ++f) {
            const uint32_t r = insert_zero_bit_u32(f, b0);
            uint8_t* const r0 = dp + static_cast<size_t>(r) * ds;
            kt.xor_buf(r0, r0 + os0, len);
        }
    }
}

inline void radix_group_ep0_pack_fwd_fibers(const KernelTable& kt,
                                            uint8_t* dp,
                                            const uint8_t* src_lo,
                                            const uint8_t* src_hi,
                                            size_t L,
                                            size_t dual_bytes,
                                            size_t rs,
                                            size_t ds,
                                            uint32_t st_lo,
                                            uint32_t rad,
                                            uint8_t shift8,
                                            uint32_t i_begin,
                                            uint32_t i_end,
                                            bool do_tail,
                                            size_t dual_wb,
                                            size_t col_b,
                                            size_t col_e) noexcept {
    const uint32_t half = uint32_t{1u} << st_lo;
    const size_t step_stride = static_cast<size_t>(half) * ds;
    const size_t len = col_e - col_b;
    const bool strip_tail = do_tail && (col_e == dual_wb);
    auto bfly_r2 = [&](uint8_t* dx, uint8_t* dy, uint8_t w8) noexcept {
        if (w8 == 0u) {
            kt.xor_buf(dy + col_b, dx + col_b, len);
        } else {
            kt.bfly_r2_fwd_gf8(dx + col_b, dy + col_b, w8, len);
        }
    };
    auto pack_pair_r2 = [&](uint32_t r0, uint32_t r1, uint8_t w8) noexcept {
        uint8_t* const d0 = dp + static_cast<size_t>(r0) * ds;
        uint8_t* const d1 = dp + static_cast<size_t>(r1) * ds;
        const size_t s0 = static_cast<size_t>(r0) * rs;
        const size_t s1 = static_cast<size_t>(r1) * rs;
        pack_ep0_row_strip(d0, src_lo + s0, src_hi + s0, L, dual_bytes, ds, col_b, col_e,
                           strip_tail, dual_wb);
        pack_ep0_row_strip(d1, src_lo + s1, src_hi + s1, L, dual_bytes, ds, col_b, col_e,
                           strip_tail, dual_wb);
        bfly_r2(d0, d1, w8);
    };
    if (rad == 1u) {
        for (uint32_t i = i_begin; i < i_end; ++i) {
            pack_pair_r2(i, i + half, shift8);
        }
        return;
    }
    if (rad == 2u) {
        const uint8_t w_hi = eval_s_gf8(1u, shift8);
        const uint8_t w_lo0 = shift8;
        const uint8_t w_lo1 = static_cast<uint8_t>(shift8 ^ omega8(2u));
        for (uint32_t i = i_begin; i < i_end; ++i) {
            pack_pair_r2(i, i + (half << 1u), w_hi);
            pack_pair_r2(i + half, i + 3u * half, w_hi);
            uint8_t* const d0 = dp + static_cast<size_t>(i) * ds;
            uint8_t* const d1 = d0 + step_stride;
            uint8_t* const d2 = d1 + step_stride;
            uint8_t* const d3 = d2 + step_stride;
            bfly_r2(d0, d1, w_lo0);
            bfly_r2(d2, d3, w_lo1);
        }
        return;
    }
    const uint8_t w_top = eval_s_gf8(2u, shift8);
    const uint8_t sh_hi = static_cast<uint8_t>(shift8 ^ omega8(4u));
    const uint32_t h4 = half << 2u;
    const size_t s4 = step_stride << 2u;
    for (uint32_t i = i_begin; i < i_end; ++i) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t r0 = i + k * half;
            pack_pair_r2(r0, r0 + h4, w_top);
        }
        uint8_t* const base_p = dp + static_cast<size_t>(i) * ds;
        kt.fft_gf8(base_p, step_stride, 2u, shift8, col_b, col_e);
        kt.fft_gf8(base_p + s4, step_stride, 2u, sh_hi, col_b, col_e);
    }
}

inline void radix_level_fwd_fibers_slice(const KernelTable& kt,
                                         uint8_t* const dst_dual[2],
                                         const uint8_t* const src_dual[2],
                                         const uint8_t* const plane[4],
                                         bool src_is_plane0,
                                         size_t L,
                                         size_t dual_bytes,
                                         size_t rs,
                                         size_t ds,
                                         size_t dual_wb,
                                         uint32_t lvl,
                                         uint32_t st_lo,
                                         uint32_t rad,
                                         uint16_t blk_shift16,
                                         uint32_t gf_begin,
                                         uint32_t gf_end,
                                         size_t col_b = 0u,
                                         size_t col_e = 0u) noexcept {
    if (gf_begin >= gf_end) {
        return;
    }
    if (col_e == 0u) {
        col_e = dual_wb;
    }
    const size_t len = col_e - col_b;
    const uint32_t half = uint32_t{1u} << st_lo;
    const uint32_t grp_shift = st_lo + rad;
    const uint32_t n_grp = uint32_t{1u} << rad;
    const size_t step_stride = static_cast<size_t>(half) * ds;
    const bool do_tail = (dual_wb < ds) && (col_e == dual_wb);
    const size_t tail_len = do_tail ? (ds - dual_wb) : size_t{0u};

    if (lvl == 0u && src_is_plane0) {
        const uint8_t shift8 = static_cast<uint8_t>(eval_s_gf16(st_lo, blk_shift16));
        for (uint32_t p = 0u; p < 2u; ++p) {
            radix_group_ep0_pack_fwd_fibers(kt, dst_dual[p], plane[p], plane[p + 2u], L, dual_bytes,
                                            rs, ds, st_lo, rad, shift8, gf_begin, gf_end, do_tail,
                                            dual_wb, col_b, col_e);
        }
        return;
    }
    if (lvl == 0u && src_dual != nullptr && src_dual[0] != dst_dual[0]) {
        const uint8_t shift8 = static_cast<uint8_t>(eval_s_gf16(st_lo, blk_shift16));
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint8_t* const dp = dst_dual[p];
            const uint8_t* const sp = src_dual[p];
            for (uint32_t i = gf_begin; i < gf_end; ++i) {
                const size_t row_off = static_cast<size_t>(i) * ds;
                kt.fft_subcoset_gf8(dp + row_off, step_stride, sp + row_off, step_stride, rad, rad,
                                    0u, shift8, col_b, col_e);
                if (do_tail) {
                    for (uint32_t k = 0u; k < n_grp; ++k) {
                        zero_small_tail(dp + row_off + static_cast<size_t>(k) * step_stride +
                                            dual_wb,
                                        tail_len);
                    }
                }
            }
        }
        return;
    }

    for (uint32_t p = 0u; p < 2u; ++p) {
        uint8_t* const dp = dst_dual[p];
        uint32_t gf = gf_begin;
        while (gf < gf_end) {
            const uint32_t g = gf >> st_lo;
            const uint32_t i_b = gf & (half - 1u);
            const uint32_t g_end = std::min<uint32_t>(gf_end, (g + 1u) << st_lo);
            const uint32_t i_e = i_b + (g_end - gf);
            const uint32_t base = g << grp_shift;
            const uint16_t cur_shift =
                static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(base)));
            const uint8_t shift8 = static_cast<uint8_t>(eval_s_gf16(st_lo, cur_shift));
            if (rad == 1u) {
                if (shift8 == 0u) {
                    for (uint32_t i = i_b; i < i_e; ++i) {
                        kt.xor_buf(dp + static_cast<size_t>(base + half + i) * ds + col_b,
                                   dp + static_cast<size_t>(base + i) * ds + col_b, len);
                    }
                } else {
                    for (uint32_t i = i_b; i < i_e; ++i) {
                        kt.bfly_r2_fwd_gf8(dp + static_cast<size_t>(base + i) * ds + col_b,
                                           dp + static_cast<size_t>(base + half + i) * ds + col_b,
                                           shift8, len);
                    }
                }
            } else {
                for (uint32_t i = i_b; i < i_e; ++i) {
                    kt.fft_gf8(dp + static_cast<size_t>(base + i) * ds, step_stride, rad, shift8,
                               col_b, col_e);
                }
            }
            gf = g_end;
        }
    }
}

inline void inc_plan_fft_microsteps(uint32_t M,
                                    uint32_t log_m,
                                    uint32_t leaf_log,
                                    size_t ds,
                                    size_t dual_wb,
                                    MultiRadixSchedule& out_sched,
                                    bool& out_group_interleaved,
                                    uint32_t& out_outer_lvls,
                                    uint32_t out_lvl_steps[3],
                                    uint32_t out_lvl_fps[3],
                                    uint32_t& out_num_groups,
                                    uint32_t& out_lvl1_steps_per_group,
                                    uint32_t& out_f_per_group,
                                    uint32_t& out_frontier_log,
                                    uint32_t& out_num_frontiers,
                                    uint32_t& out_strips_per_frontier,
                                    size_t& out_strip_w,
                                    uint32_t& out_leaf_steps,
                                    uint32_t out_w_lvl[3],
                                    uint32_t& out_w_leaf) noexcept {
    const bool wide_rows = (ds >= size_t{4096u});
    const size_t target_step_bytes = wide_rows ? (size_t{2u} * 1024u * 1024u)
                                               : (size_t{192u} * 1024u);
    const uint32_t cl = static_cast<uint32_t>(std::max<size_t>(size_t{1u}, ds / kCacheLineBytes));
    out_sched = build_multi_radix_schedule(log_m, leaf_log);
    out_group_interleaved = false;
    out_num_groups = 0u;
    out_lvl1_steps_per_group = 0u;
    out_f_per_group = 0u;
    for (uint32_t lvl = 0u; lvl < 3u; ++lvl) {
        out_lvl_steps[lvl] = 0u;
        out_lvl_fps[lvl] = 1u;
        out_w_lvl[lvl] = 1u;
    }

    // L3-Hot Group-Interleaved FFT for compact rows (ds < 4096 B, e.g. S=1408):
    //   - M == 65,536 (R4 -> 4x 24 MiB groups -> L1 R8 + 8x 2048-row frontiers in 256B strips):
    //     keeps every 24 MiB group L3-hot from R8 right into its 8 frontiers (-192 MiB DRAM!).
    //   - M == 16,384 (R8 -> 8x 3 MiB groups -> L1 R8 + 8x FULL-WIDTH 256-row leaves ~22 us):
    //     100% full AVX-512 width on every leaf + 100% L3-hot per group!
    if (!wide_rows && out_sched.num_levels >= 2u && (log_m == 16u || log_m == 14u) &&
        leaf_log == 8u) {
        out_group_interleaved = true;
        out_outer_lvls = 2u;
        const uint32_t rad0 = out_sched.rad[0];
        const uint32_t rad1 = out_sched.rad[1];
        const uint32_t ng0 = uint32_t{1u} << rad0;
        const uint32_t ng1 = uint32_t{1u} << rad1;
        out_num_groups = ng0;  // 4 groups (M=64K) or 8 groups (M=16K)

        // Level 0 (R4 -> 4x 24 MiB groups for M=64K; R8 -> 8x 3 MiB groups for M=16K):
        const uint32_t f0_log = log_m - rad0;
        const uint32_t fps0_log = std::min<uint32_t>(f0_log, (log_m == 16u) ? 8u : 5u);
        out_lvl_fps[0] = uint32_t{1u} << fps0_log;
        out_lvl_steps[0] = uint32_t{1u} << (f0_log - fps0_log);
        out_w_lvl[0] = std::max<uint32_t>(1u, out_lvl_fps[0] * ng0 * (2u * cl) * ((log_m == 16u) ? 6u : 7u));

        // Level 1 (R8 inside each L3-hot group g):
        const uint32_t f1_log = out_sched.st_lo[1];
        const uint32_t fps1_log = std::min<uint32_t>(f1_log, (log_m == 16u) ? 7u : 6u);
        out_lvl_fps[1] = uint32_t{1u} << fps1_log;
        out_lvl1_steps_per_group = uint32_t{1u} << (f1_log - fps1_log);
        out_lvl_steps[1] = out_num_groups * out_lvl1_steps_per_group;
        out_w_lvl[1] = std::max<uint32_t>(1u, out_lvl_fps[1] * ng1 * (2u * cl) * ((log_m == 16u) ? 5u : 3u));

        // Per-group frontiers/leaves immediately following group g's Level 1:
        out_frontier_log = out_sched.st_lo[1];  // 11 (2048 rows) for M=64K, 8 (256 rows) for M=16K
        out_f_per_group = ng1;                  // 8 frontiers/leaves per group
        out_num_frontiers = out_num_groups * out_f_per_group;
        if (log_m == 16u) {
            // 8 x 2048-row frontiers per group, 3 wide strips (256 B + 256 B + 192 B for S=1408)
            // keeping full 4-ZMM AVX-512 throughput (~96-99% sustained!) and ~75 us/step.
            out_strip_w = (dual_wb > size_t{256u}) ? size_t{256u} : dual_wb;
        } else {
            // M == 16,384: 8 x FULL-WIDTH 256-row leaves per group (1 strip/leaf, ~20 us!).
            out_strip_w = (dual_wb > size_t{1024u})
                              ? align_up((dual_wb + size_t{1u}) / size_t{2u}, kCacheLineBytes)
                              : dual_wb;
        }
        out_strip_w = std::max<size_t>(size_t{1u}, out_strip_w);
        out_strips_per_frontier = static_cast<uint32_t>((dual_wb + out_strip_w - 1u) / out_strip_w);
        out_leaf_steps = out_num_frontiers * out_strips_per_frontier;
        const uint32_t f_rows = uint32_t{1u} << out_frontier_log;
        const uint32_t strip_cl = static_cast<uint32_t>(
            std::max<size_t>(size_t{1u}, (out_strip_w + 63u) / kCacheLineBytes));
        out_w_leaf = std::max<uint32_t>(1u, f_rows * (2u * strip_cl) * ((log_m == 16u) ? 7u : 4u));
        return;
    }

    // Wide-row M == 16,384 (e.g. K=16K, S=65536): Level-0 R8 full-width (32 steps x ~1.1 ms) +
    // 8 x 2048-row frontiers in 2048 B L3-hot strips (8 MiB L3-hot each, ~1.1 ms/step!),
    // eliminating the entire 1 GiB Level-1 R8 DRAM pass (-8 GiB/epoch!).
    if (wide_rows && log_m == 14u && leaf_log == 8u && out_sched.num_levels == 2u) {
        out_outer_lvls = 1u;
        out_frontier_log = 11u;
        out_num_frontiers = 8u;
        const uint32_t rad0 = out_sched.rad[0];  // 3 (R8)
        const uint32_t ng0 = uint32_t{1u} << rad0;
        const uint32_t tot_f0 = M >> rad0;       // 2048
        out_lvl_fps[0] = 64u;                    // 32 steps x ~1.1 ms
        out_lvl_steps[0] = (tot_f0 + out_lvl_fps[0] - 1u) / out_lvl_fps[0];
        out_w_lvl[0] = std::max<uint32_t>(1u, out_lvl_fps[0] * ng0 * (2u * cl) * 9u);
        out_strip_w = std::min<size_t>(dual_wb, size_t{2048u});
        out_strips_per_frontier = static_cast<uint32_t>((dual_wb + out_strip_w - 1u) / out_strip_w);
        out_leaf_steps = out_num_frontiers * out_strips_per_frontier;
        const uint32_t strip_cl = static_cast<uint32_t>(
            std::max<size_t>(size_t{1u}, (out_strip_w + 63u) / kCacheLineBytes));
        out_w_leaf = std::max<uint32_t>(1u, uint32_t{2048u} * (2u * strip_cl) * 7u);
        return;
    }

    // General path (other wide_rows, or smaller/odd M):
    const bool fuse_last =
        !wide_rows && (out_sched.num_levels >= 1u) &&
        (out_sched.rad[out_sched.num_levels - 1u] >= 2u);
    out_outer_lvls = fuse_last ? (out_sched.num_levels - 1u) : out_sched.num_levels;
    out_frontier_log =
        fuse_last ? (leaf_log + out_sched.rad[out_sched.num_levels - 1u]) : leaf_log;
    const uint32_t f_rows = uint32_t{1u} << out_frontier_log;
    out_num_frontiers = M >> out_frontier_log;

    for (uint32_t lvl = 0u; lvl < out_outer_lvls; ++lvl) {
        const uint32_t rad = out_sched.rad[lvl];
        const uint32_t n_grp = uint32_t{1u} << rad;
        const uint32_t total_fibers = M >> rad;
        const size_t bytes_per_fiber = static_cast<size_t>(n_grp) * ds * size_t{2u};
        uint32_t fps = static_cast<uint32_t>(std::max<size_t>(
            size_t{1u}, target_step_bytes / std::max<size_t>(size_t{1u}, bytes_per_fiber)));
        if (fps > total_fibers) {
            fps = total_fibers;
        }
        out_lvl_fps[lvl] = fps;
        out_lvl_steps[lvl] = (total_fibers + fps - 1u) / fps;
        // Wide-row outer R8 takes ~1.5x per-byte vs 8 KiB leaf (calibrated from prof_f3 K=16K S=65536).
        const uint32_t rad_mult = wide_rows ? 9u : ((rad == 3u) ? 4u : 3u);
        out_w_lvl[lvl] = std::max<uint32_t>(1u, fps * n_grp * (2u * cl) * rad_mult);
    }

    size_t strip_w = dual_wb;
    if (wide_rows) {
        strip_w = std::min<size_t>(dual_wb, size_t{8192u});
    } else if (dual_wb > kCacheLineBytes) {
        const size_t cap_w = (M <= 16384u) ? size_t{256u} : size_t{384u};
        const size_t l2_bytes = size_t{1024u} * 1024u;
        const size_t l2_w = (l2_bytes / (static_cast<size_t>(f_rows) * size_t{2u})) &
                            ~(kCacheLineBytes - 1u);
        const size_t want_w = std::max<size_t>(kCacheLineBytes, std::min<size_t>(cap_w, l2_w));
        strip_w = std::min<size_t>(dual_wb, want_w);
    }
    out_strip_w = std::max<size_t>(size_t{1u}, strip_w);
    out_strips_per_frontier = static_cast<uint32_t>((dual_wb + out_strip_w - 1u) / out_strip_w);
    out_leaf_steps = out_num_frontiers * out_strips_per_frontier;
    const uint32_t strip_cl =
        static_cast<uint32_t>(std::max<size_t>(size_t{1u}, (out_strip_w + 63u) / kCacheLineBytes));
    const uint32_t f_mult = wide_rows ? 7u : 4u;
    out_w_leaf = std::max<uint32_t>(1u, f_rows * (2u * strip_cl) * f_mult);
}

inline void inc_run_one_fft_step(const KernelTable& kt,
                                 uint8_t* const dst_dual[2],
                                 const uint8_t* const src_dual[2],
                                 const uint8_t* const plane[4],
                                 bool src_is_plane0,
                                 uint32_t M,
                                 size_t L,
                                 size_t dual_bytes,
                                 size_t rs,
                                 size_t ds,
                                 size_t dual_wb,
                                 uint16_t blk_shift16,
                                 const MultiRadixSchedule& sched,
                                 bool group_interleaved,
                                 uint32_t outer_lvls,
                                 const uint32_t lvl_steps[3],
                                 const uint32_t lvl_fps[3],
                                 uint32_t lvl1_steps_per_group,
                                 uint32_t f_per_group,
                                 uint32_t frontier_log,
                                 uint32_t strips_per_frontier,
                                 size_t strip_w,
                                 uint32_t step_in_fft,
                                 const uint32_t w_lvl[3],
                                 uint32_t w_leaf,
                                 uint64_t& done_weight) noexcept {
    if (group_interleaved) {
        if (step_in_fft < lvl_steps[0]) {
            const uint32_t rad0 = sched.rad[0];
            const uint32_t total_fibers = M >> rad0;
            const uint32_t gf_b = step_in_fft * lvl_fps[0];
            const uint32_t gf_e = std::min<uint32_t>(total_fibers, gf_b + lvl_fps[0]);
            radix_level_fwd_fibers_slice(kt, dst_dual, src_dual, plane, src_is_plane0, L,
                                         dual_bytes, rs, ds, dual_wb, 0u, sched.st_lo[0], rad0,
                                         blk_shift16, gf_b, gf_e);
            done_weight += w_lvl[0];
            return;
        }
        const uint32_t rem_s = step_in_fft - lvl_steps[0];
        const uint32_t leaf_steps_per_grp = f_per_group * strips_per_frontier;
        const uint32_t steps_per_grp = lvl1_steps_per_group + leaf_steps_per_grp;
        const uint32_t g = rem_s / steps_per_grp;
        const uint32_t in_g = rem_s % steps_per_grp;
        if (in_g < lvl1_steps_per_group) {
            const uint32_t st_lo1 = sched.st_lo[1];
            const uint32_t g_fib_b = g << st_lo1;
            const uint32_t g_fib_e = (g + 1u) << st_lo1;
            const uint32_t gf_b = g_fib_b + in_g * lvl_fps[1];
            const uint32_t gf_e = std::min<uint32_t>(g_fib_e, gf_b + lvl_fps[1]);
            radix_level_fwd_fibers_slice(kt, dst_dual, src_dual, plane, false, L, dual_bytes, rs,
                                         ds, dual_wb, 1u, st_lo1, sched.rad[1], blk_shift16, gf_b,
                                         gf_e);
            done_weight += w_lvl[1];
            return;
        }
        const uint32_t ls = in_g - lvl1_steps_per_group;
        const uint32_t f_idx = g * f_per_group + (ls / strips_per_frontier);
        const uint32_t st_idx = ls % strips_per_frontier;
        const size_t sb = static_cast<size_t>(st_idx) * strip_w;
        const size_t se = std::min<size_t>(dual_wb, sb + strip_w);
        const uint32_t f_off = f_idx << frontier_log;
        const uint16_t f_shift16 =
            static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(f_off)));
        const PlaneSlab f_dst_slab = make_slab2(dst_dual[0] + static_cast<size_t>(f_off) * ds,
                                                dst_dual[1] + static_cast<size_t>(f_off) * ds, ds);
        kt.fft_gf16(f_dst_slab, frontier_log, f_shift16, sb, se);
        done_weight += w_leaf;
        return;
    }

    uint32_t s = step_in_fft;
    for (uint32_t lvl = 0u; lvl < outer_lvls; ++lvl) {
        if (s < lvl_steps[lvl]) {
            const uint32_t rad = sched.rad[lvl];
            const uint32_t total_fibers = M >> rad;
            const uint32_t gf_b = s * lvl_fps[lvl];
            const uint32_t gf_e = std::min<uint32_t>(total_fibers, gf_b + lvl_fps[lvl]);
            radix_level_fwd_fibers_slice(kt, dst_dual, src_dual, plane, src_is_plane0, L,
                                         dual_bytes, rs, ds, dual_wb, lvl, sched.st_lo[lvl], rad,
                                         blk_shift16, gf_b, gf_e);
            done_weight += w_lvl[lvl];
            return;
        }
        s -= lvl_steps[lvl];
    }

    const uint32_t f_idx = s / strips_per_frontier;
    const uint32_t st_idx = s % strips_per_frontier;
    const size_t sb = static_cast<size_t>(st_idx) * strip_w;
    const size_t se = std::min<size_t>(dual_wb, sb + strip_w);
    const uint32_t f_rows = uint32_t{1u} << frontier_log;
    const uint32_t f_off = f_idx << frontier_log;
    const uint16_t f_shift16 =
        static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(f_off)));
    const PlaneSlab f_dst_slab = make_slab2(dst_dual[0] + static_cast<size_t>(f_off) * ds,
                                            dst_dual[1] + static_cast<size_t>(f_off) * ds, ds);
    const bool do_tail = (se == dual_wb) && (dual_wb < ds);

    if (outer_lvls == 0u && src_is_plane0) {
        for (uint32_t r = 0u; r < f_rows; ++r) {
            const uint32_t row = f_off + r;
            const size_t soff = static_cast<size_t>(row) * rs;
            const size_t doff = static_cast<size_t>(row) * ds;
            pack_ep0_row_strip(dst_dual[0] + doff, plane[0] + soff, plane[2] + soff, L, dual_bytes,
                               ds, sb, se, do_tail, dual_wb);
            pack_ep0_row_strip(dst_dual[1] + doff, plane[1] + soff, plane[3] + soff, L, dual_bytes,
                               ds, sb, se, do_tail, dual_wb);
        }
        kt.fft_gf16(f_dst_slab, frontier_log, f_shift16, sb, se);
    } else if (outer_lvls == 0u && src_dual != nullptr && src_dual[0] != dst_dual[0]) {
        const ConstPlaneSlab f_src_slab = make_const_slab2(
            src_dual[0] + static_cast<size_t>(f_off) * ds,
            src_dual[1] + static_cast<size_t>(f_off) * ds, ds);
        kt.fft_subcoset_gf16(f_dst_slab, f_src_slab, frontier_log, frontier_log, 0u, f_shift16, sb,
                             se);
        if (do_tail) {
            const size_t tail_len = ds - dual_wb;
            for (uint32_t r = 0u; r < f_rows; ++r) {
                const size_t doff = static_cast<size_t>(f_off + r) * ds + dual_wb;
                zero_small_tail(dst_dual[0] + doff, tail_len);
                zero_small_tail(dst_dual[1] + doff, tail_len);
            }
        }
    } else {
        kt.fft_gf16(f_dst_slab, frontier_log, f_shift16, sb, se);
    }
    done_weight += w_leaf;
}

inline void inc_init_next_epoch_plan(IncrementalRebaseState* inc,
                                     EncoderAuxState* aux,
                                     uint32_t cur_epoch,
                                     uint32_t target_epoch,
                                     uint32_t cur_off,
                                     uint32_t log_t,
                                     uint32_t M,
                                     uint32_t log_m,
                                     uint32_t leaf_log,
                                     size_t L,
                                     size_t ds,
                                     size_t dual_wb,
                                     bool has_dfs,
                                     bool& epoch_valid,
                                     uint32_t epoch_cache_epoch,
                                     bool dfs_valid,
                                     uint32_t dfs_epoch) noexcept {
    inc->target_epoch = target_epoch;
    inc->start_off = cur_off;
    inc->pw_split_off = 0u;
    inc->pw_weight_at_split = 0u;
    inc->active = true;
    inc->rebase_ready = false;
    inc->wrote_canonical_to_epoch_dual = false;
    inc->col_strip_idx = 0u;
    inc->col_strip_total = 0u;
    inc->cur_step = 0u;
    inc->total_steps = 0u;
    inc->done_weight = 0u;
    inc->total_weight = 0u;

    // Column-strip mode ONLY for wide packets (L >= 16384, 512B-aligned, e.g. S=65536):
    // 512 B strips with 8 x 256 B L3-hot Zeta chunks (2x fewer STLB walks -> 96-115% sustained!).
    // Compact S (e.g. S=1408) stays on full-row L2-fused blk_log=8 + 1024-row L2-tiled Zeta!
    const bool wide_col_strip = (L >= size_t{16384u}) && ((L & size_t{511u}) == 0u);
    inc->col_strip_mode = wide_col_strip;

    const uint32_t num_leaves = (leaf_log > 0u) ? (M >> leaf_log) : 0u;
    const bool dfs_fully_resident =
        has_dfs && dfs_valid && (dfs_epoch == cur_epoch) && dfs_all_leaves_eval(aux, num_leaves);
    // When M == 65,536 under Full non-col-strip and all 256 leaves are already resident in
    // dfs_dual_, epoch_dual_ is 100% idle during cur_epoch: build canonical Rebase(target_epoch)
    // in epoch_dual_ (unlocking IN-PLACE GF16 c==0 on odd epochs!) and run OOP FFT into next_dual.
    inc->use_epoch_dual_for_rebase =
        !wide_col_strip && inc->fused_fft_in_next && dfs_fully_resident;

    const bool wf_clean = (aux == nullptr) || !aux->wf_active;
    const bool c0_eligible = (log_t <= 16u) && (log_m >= 2u) && wf_clean && epoch_valid &&
                             (epoch_cache_epoch == cur_epoch) &&
                             (target_epoch == cur_epoch + 1u) && ((target_epoch & 1u) != 0u);
    // Use c==0 IN-PLACE on idle epoch_dual_ (M=64K Full compact) or fused 1-pass OOP (M<64K Full
    // compact, where epoch_dual_ is 100% immutable canonical!). Never read epoch_dual_ across
    // steps under NoDfs (`!has_dfs`), because NoDfs mutates epoch_dual_ in-place via wavefront!
    const bool can_use_c0 =
        c0_eligible &&
        (inc->use_epoch_dual_for_rebase || (has_dfs && !wide_col_strip && !inc->fused_fft_in_next));
    inc->use_c0 = can_use_c0;
    inc->use_c0_oop = can_use_c0 && !inc->use_epoch_dual_for_rebase;

    if (inc->use_epoch_dual_for_rebase) {
        epoch_valid = false;
        clear_wavefront_bits(aux);
    }

    if (can_use_c0) {
        inc->c0plan.init(log_m);
        inc->nz_cnt = 0u;
    } else {
        inc->plan.init(log_t, log_m, target_epoch);
        inc->nz_cnt = 0u;
        for (uint32_t h = 1u; h < inc->plan.outer_h; ++h) {
            if (inc->plan.outer_alpha[h] != 0u) {
                inc->nz_h[inc->nz_cnt] = h;
                inc->nz_a[inc->nz_cnt] = inc->plan.outer_alpha[h];
                ++inc->nz_cnt;
            }
        }
    }

    // Deadline & piecewise-linear load balancing for M < 65,536 (e.g. K=16K, 4 local blocks):
    inc->deadline_off = 65536u;
    if (inc->has_inc_dfs) {
        const uint32_t b_last = 65536u - M;
        const uint32_t n_blks = 65536u / M;
        const uint64_t r_est = wide_col_strip ? 330u : (can_use_c0 ? 22u : 32u);
        const uint64_t d_est = wide_col_strip ? 130u : 22u;
        const uint64_t total_est = r_est + static_cast<uint64_t>(n_blks) * d_est;
        uint32_t tail_off =
            static_cast<uint32_t>((uint64_t{65536u} * d_est) / std::max<uint64_t>(1u, total_est));
        tail_off = (tail_off + 128u) & ~uint32_t{255u};
        const uint32_t min_tail = 256u;
        const uint32_t max_tail = (M > 256u) ? (M - 256u) : 256u;
        if (tail_off < min_tail) {
            tail_off = min_tail;
        }
        if (tail_off > max_tail) {
            tail_off = max_tail;
        }
        const uint32_t dl = 65536u - tail_off;
        if (cur_off < dl) {
            inc->deadline_off = dl;
            if (cur_off == 0u && dl > b_last) {
                inc->pw_split_off = b_last;
            }
        }
    }

    if (wide_col_strip) {
        // 512 B strips across wide S (e.g. S=65536 -> 32 strips):
        // Pre=512 B, Zeta=8 x 256 B (2x fewer STLB walks -> 96-114% sustained!),
        // Post=512 B, FFT=8 x 128 B (16 MiB L3-hot).
        // Exact measured chunk ms weights: Pre=10+10*nz, Zeta=48, Post=10, FFT=38!
        inc->col_strip_bytes = 512u;
        inc->col_strip_total = static_cast<uint32_t>(L / size_t{512u});
        if (inc->fused_fft_in_next) {
            inc->col_pre_chunks = 16u;
            inc->col_zeta_chunks = 8u;
            inc->col_post_chunks = 8u;
            inc->col_fft_chunks = 8u;
            inc->col_w_pre = 10u + 10u * inc->nz_cnt;
            inc->col_w_zeta = 48u;
            inc->col_w_post = 10u;
            inc->col_w_fft = 38u;
        } else {
            inc->col_pre_chunks = (inc->plan.outer_h > 1u) ? 16u : 8u;
            inc->col_zeta_chunks = 8u;
            inc->col_post_chunks = 8u;
            inc->col_fft_chunks = 0u;
            inc->col_w_pre = (inc->plan.outer_h > 1u) ? (10u + 10u * inc->nz_cnt) : 20u;
            inc->col_w_zeta = 48u;
            inc->col_w_post = 10u;
            inc->col_w_fft = 0u;
        }
        inc->col_sub_per_strip =
            inc->col_pre_chunks + inc->col_zeta_chunks + inc->col_post_chunks + inc->col_fft_chunks;
        const uint64_t w_per_strip =
            static_cast<uint64_t>(inc->col_pre_chunks) * inc->col_w_pre +
            static_cast<uint64_t>(inc->col_zeta_chunks) * inc->col_w_zeta +
            static_cast<uint64_t>(inc->col_post_chunks) * inc->col_w_post +
            static_cast<uint64_t>(inc->col_fft_chunks) * inc->col_w_fft;
        inc->total_steps = inc->col_strip_total * inc->col_sub_per_strip;
        inc->total_weight = std::max<uint64_t>(uint64_t{1u}, w_per_strip * inc->col_strip_total);
        if (inc->pw_split_off > 0u) {
            const uint64_t n_blks = uint64_t{65536u} / M;
            const uint64_t tail = uint64_t{65536u} - inc->deadline_off;
            const uint64_t mid = inc->deadline_off - inc->pw_split_off;
            if (uint64_t{65536u} > n_blks * tail) {
                const uint64_t r_units = uint64_t{65536u} - n_blks * tail;
                if (r_units > mid) {
                    inc->pw_weight_at_split = (inc->total_weight * (r_units - mid)) / r_units;
                } else {
                    inc->pw_split_off = 0u;
                }
            } else {
                inc->pw_split_off = 0u;
            }
        }
        return;
    }

    // Compact/medium rows (e.g. M=16K/64K/256K, S=1408): fuse PreScale + LocalZeta in ONE L2-hot
    // block matching baseline `ensure_epoch_dual_` (256 rows for outer_h==1 -> bits [0..7] fused
    // in L2! 128 rows for outer_h>1 -> bits [0..6] fused in L2!), then 1024-row L2-tiled Zeta
    // for remaining bits < 10, then 2-stage DRAM Zeta ONLY for bits [10..15]!
    // For M == 16,384, use 128-row blocks (~20 us/step) so each step stays < 0.4x of 58 us batch!
    constexpr size_t kTargetStepBytes = size_t{160u} * 1024u;
    uint32_t blk_log =
        std::min<uint32_t>(log_m, (!can_use_c0 && inc->plan.outer_h > 1u) ? 7u : 8u);
    if (ds > size_t{2048u}) {
        const size_t max_blk_rows = std::max<size_t>(
            size_t{2u}, (size_t{256u} * 1024u) / std::max<size_t>(size_t{1u}, ds * size_t{2u}));
        blk_log = std::min<uint32_t>(
            log_m, floor_log2(static_cast<uint32_t>(std::min<size_t>(max_blk_rows, size_t{128u}))));
    }
    if (blk_log == 0u && log_m >= 1u) {
        blk_log = 1u;
    }
    inc->blk_log = blk_log;
    inc->blk_rows = uint32_t{1u} << blk_log;
    inc->num_blks = M >> blk_log;
    inc->p2_sub_per_blk = 1u;

    const uint32_t* active_bits = can_use_c0 ? inc->c0plan.active_bits : inc->plan.active_bits;
    const uint32_t num_active = can_use_c0 ? inc->c0plan.num_active : inc->plan.num_active;
    inc->n_lo = 0u;
    inc->n_hi = 0u;
    for (uint32_t bi = 0u; bi < num_active; ++bi) {
        const uint32_t b = active_bits[bi];
        if (b < blk_log) {
            inc->lo_bits[inc->n_lo++] = static_cast<uint8_t>(b);
        } else {
            inc->hi_bits[inc->n_hi++] = b;
        }
    }

    const uint32_t cl = static_cast<uint32_t>(std::max<size_t>(size_t{1u}, ds / kCacheLineBytes));
    inc->phase0_steps = inc->num_blks;
    if (can_use_c0) {
        const uint32_t p0_m = inc->use_c0_oop ? 12u : 10u;
        inc->w_p0 = std::max<uint32_t>(1u, inc->blk_rows * cl * p0_m);
        inc->w_p2 = std::max<uint32_t>(1u, inc->blk_rows * cl * 4u);
    } else {
        inc->w_p0 = std::max<uint32_t>(1u, inc->blk_rows * cl * (18u + 18u * inc->nz_cnt));
        inc->w_p2 = std::max<uint32_t>(1u, inc->blk_rows * cl * 9u);
    }

    inc->num_zeta_passes = 0u;
    inc->phase1_steps = 0u;
    uint64_t p1_weight = 0u;

    // Split hi_bits into L2-tiled mid_bits (< tile_log, e.g. 1024-row = 704 KiB L2-hot tiles!)
    // and DRAM top_bits (>= tile_log) so bits [blk_log .. 9] NEVER spill to DRAM!
    uint32_t bi = 0u;
    const size_t max_tile_rows = std::max<size_t>(size_t{64u}, (size_t{768u} * 1024u) / std::max<size_t>(size_t{1u}, dual_wb));
    const uint32_t tile_log = std::min<uint32_t>(
        log_m, std::min<uint32_t>(10u, floor_log2(static_cast<uint32_t>(
                                           std::min<size_t>(max_tile_rows, size_t{1024u})))));
    if (tile_log > blk_log && ds <= size_t{2048u}) {
        uint32_t mid_bits[8]{};
        uint32_t n_mid = 0u;
        while (bi < inc->n_hi && inc->hi_bits[bi] < tile_log && n_mid < 8u) {
            mid_bits[n_mid++] = inc->hi_bits[bi++];
        }
        if (n_mid > 0u) {
            const uint32_t tile_rows = uint32_t{1u} << tile_log;
            const uint32_t num_tiles = M >> tile_log;
            const uint32_t tile_w = std::max<uint32_t>(1u, tile_rows * cl * (1u + n_mid));
            for (uint32_t pl = 0u; pl < 2u; ++pl) {
                IncrementalRebaseState::ZetaPass& zp = inc->zeta_passes[inc->num_zeta_passes++];
                zp.is_tile_pass = 1u;
                zp.tile_log = static_cast<uint8_t>(tile_log);
                zp.nbits = static_cast<uint8_t>(n_mid);
                zp.plane = static_cast<uint8_t>(pl);
                for (uint32_t k = 0u; k < n_mid; ++k) {
                    zp.tile_bits[k] = mid_bits[k];
                }
                zp.total_fibers = num_tiles;
                zp.fibers_per_step = 1u;
                zp.steps = num_tiles;
                zp.step_w = tile_w;
                inc->phase1_steps += num_tiles;
                p1_weight += static_cast<uint64_t>(num_tiles) * tile_w;
            }
        }
    }

    const bool allow_2stage = (ds <= size_t{4096u});
    while (bi < inc->n_hi) {
        const bool is2 = allow_2stage && (bi + 1u < inc->n_hi);
        const uint32_t b0 = inc->hi_bits[bi];
        const uint32_t b1 = is2 ? inc->hi_bits[bi + 1u] : 0u;
        const uint32_t nbits = is2 ? 2u : 1u;
        const uint32_t fiber_rows = is2 ? 4u : 2u;
        const uint32_t total_fibers = M >> nbits;
        const size_t bytes_per_fiber = static_cast<size_t>(fiber_rows) * ds;
        uint32_t fps = static_cast<uint32_t>(std::max<size_t>(
            size_t{1u}, kTargetStepBytes / std::max<size_t>(size_t{1u}, bytes_per_fiber)));
        if (fps > total_fibers) {
            fps = total_fibers;
        }
        const uint32_t steps = (total_fibers + fps - 1u) / fps;
        const uint32_t pass_step_w =
            std::max<uint32_t>(1u, fps * fiber_rows * cl * (is2 ? 3u : 2u));
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            IncrementalRebaseState::ZetaPass& zp = inc->zeta_passes[inc->num_zeta_passes++];
            zp.is_tile_pass = 0u;
            zp.b0 = static_cast<uint8_t>(b0);
            zp.b1 = static_cast<uint8_t>(b1);
            zp.nbits = static_cast<uint8_t>(nbits);
            zp.plane = static_cast<uint8_t>(pl);
            zp.total_fibers = total_fibers;
            zp.fibers_per_step = fps;
            zp.steps = steps;
            zp.step_w = pass_step_w;
            inc->phase1_steps += steps;
            p1_weight += static_cast<uint64_t>(steps) * pass_step_w;
        }
        bi += nbits;
    }

    inc->phase2_steps = (can_use_c0 && log_m < 2u) ? 0u : inc->num_blks;
    uint64_t tot_w = static_cast<uint64_t>(inc->phase0_steps) * inc->w_p0 + p1_weight +
                     static_cast<uint64_t>(inc->phase2_steps) * inc->w_p2;
    uint32_t tot_s = inc->phase0_steps + inc->phase1_steps + inc->phase2_steps;

    if (inc->fused_fft_in_next) {
        inc_plan_fft_microsteps(M, log_m, leaf_log, ds, dual_wb, inc->fft_sched,
                                inc->fft_group_interleaved, inc->fft_outer_lvls,
                                inc->fft_lvl_steps, inc->fft_lvl_fibers_per_step,
                                inc->fft_num_groups, inc->fft_lvl1_steps_per_group,
                                inc->fft_f_per_group, inc->fft_frontier_log,
                                inc->fft_num_frontiers, inc->fft_strips_per_frontier,
                                inc->fft_strip_w, inc->fft_leaf_steps, inc->w_p3_lvl,
                                inc->w_p3_leaf);
        for (uint32_t lvl = 0u; lvl < inc->fft_outer_lvls; ++lvl) {
            tot_s += inc->fft_lvl_steps[lvl];
            tot_w += static_cast<uint64_t>(inc->fft_lvl_steps[lvl]) * inc->w_p3_lvl[lvl];
        }
        tot_s += inc->fft_leaf_steps;
        tot_w += static_cast<uint64_t>(inc->fft_leaf_steps) * inc->w_p3_leaf;
    }
    inc->total_steps = tot_s;
    inc->total_weight = std::max<uint64_t>(uint64_t{1u}, tot_w);
    if (cur_off == 0u && inc->total_weight >= uint64_t{512u}) {
        const uint64_t init_w = inc->total_weight / uint64_t{512u};
        inc->total_weight += init_w;
        inc->done_weight = init_w;
    }
    if (inc->pw_split_off > 0u) {
        const uint64_t n_blks = uint64_t{65536u} / M;
        const uint64_t tail = uint64_t{65536u} - inc->deadline_off;
        const uint64_t mid = inc->deadline_off - inc->pw_split_off;
        if (uint64_t{65536u} > n_blks * tail) {
            const uint64_t r_units = uint64_t{65536u} - n_blks * tail;
            if (r_units > mid) {
                inc->pw_weight_at_split = (inc->total_weight * (r_units - mid)) / r_units;
            } else {
                inc->pw_split_off = 0u;
            }
        } else {
            inc->pw_split_off = 0u;
        }
    }
}

inline void inc_run_one_rebase_step(const KernelTable& kt,
                                    IncrementalRebaseState* inc,
                                    EncoderAuxState* aux,
                                    const uint8_t* const plane[4],
                                    uint8_t* const epoch_dual[2],
                                    uint32_t M,
                                    uint32_t log_m,
                                    size_t L,
                                    size_t src_stride,
                                    size_t dual_bytes,
                                    size_t dst_stride,
                                    size_t dual_wb,
                                    bool& epoch_valid,
                                    uint32_t& epoch_cache_epoch) noexcept {
    if (!inc->active || inc->rebase_ready) {
        return;
    }
    const bool do_tail_zero = (dual_bytes < dst_stride);
    const size_t tail_len = dst_stride - dual_bytes;
    const auto& log_tbl = gf16_log_exp_tables();

    if (inc->col_strip_mode) {
        const uint32_t strip_i = inc->cur_step / inc->col_sub_per_strip;
        const uint32_t sub = inc->cur_step % inc->col_sub_per_strip;
        const size_t cb = static_cast<size_t>(strip_i) * inc->col_strip_bytes;
        const size_t ce = std::min<size_t>(L, cb + inc->col_strip_bytes);
        const size_t len = ce - cb;
        const bool is_tail = (ce == L) && do_tail_zero;
        const uint32_t pre_n = inc->col_pre_chunks;
        const uint32_t zeta_n = inc->col_zeta_chunks;
        const uint32_t post_n = inc->col_post_chunks;

        if (sub < pre_n) {
            const uint32_t rows_per = M / pre_n;
            const uint32_t r0 = sub * rows_per;
            const uint32_t r1 = (sub + 1u == pre_n) ? M : (r0 + rows_per);
            if (inc->plan.outer_h == 1u) {
                for (uint32_t k = r0; k < r1; ++k) {
                    const uint32_t k_hi = k >> 8u;
                    const uint32_t k_lo = k & 0xFFu;
                    const uint32_t wk =
                        (k_hi == 0u)
                            ? inc->plan.w_lo[k_lo]
                            : gf32_mul_log_with_tables(inc->plan.w_hi[k_hi], inc->plan.w_lo[k_lo],
                                                       log_tbl);
                    const size_t soff = static_cast<size_t>(k) * src_stride + cb;
                    const size_t doff = static_cast<size_t>(k) * dst_stride;
                    scale_4plane_row(kt, inc->next_dual[0] + doff + cb,
                                     inc->next_dual[1] + doff + cb,
                                     inc->next_dual[0] + doff + L + cb,
                                     inc->next_dual[1] + doff + L + cb, plane[0] + soff,
                                     plane[1] + soff, plane[2] + soff, plane[3] + soff, wk, len);
                    if (is_tail) {
                        zero_small_tail(inc->next_dual[0] + doff + dual_bytes, tail_len);
                        zero_small_tail(inc->next_dual[1] + doff + dual_bytes, tail_len);
                    }
                }
            } else {
                for (uint32_t k = r0; k < r1; ++k) {
                    const size_t soff = static_cast<size_t>(k) * src_stride + cb;
                    const size_t doff = static_cast<size_t>(k) * dst_stride;
                    uint8_t* const d0 = inc->next_dual[0] + doff + cb;
                    uint8_t* const d1 = inc->next_dual[1] + doff + cb;
                    uint8_t* const d2 = inc->next_dual[0] + doff + L + cb;
                    uint8_t* const d3 = inc->next_dual[1] + doff + L + cb;
                    std::memcpy(d0, plane[0] + soff, len);
                    std::memcpy(d1, plane[1] + soff, len);
                    std::memcpy(d2, plane[2] + soff, len);
                    std::memcpy(d3, plane[3] + soff, len);
                    for (uint32_t m = 0u; m < inc->nz_cnt; ++m) {
                        const size_t sh_off =
                            (static_cast<size_t>(inc->nz_h[m] << 16u) | k) * src_stride + cb;
                        mul_add_2plane_gf16_opt(kt, d0, d1, plane[0] + sh_off, plane[1] + sh_off,
                                                inc->nz_a[m], len);
                        mul_add_2plane_gf16_opt(kt, d2, d3, plane[2] + sh_off, plane[3] + sh_off,
                                                inc->nz_a[m], len);
                    }
                    const uint32_t k_hi = k >> 8u;
                    const uint32_t k_lo = k & 0xFFu;
                    const uint32_t wk =
                        (k_hi == 0u)
                            ? inc->plan.w_lo[k_lo]
                            : gf32_mul_log_with_tables(inc->plan.w_hi[k_hi], inc->plan.w_lo[k_lo],
                                                       log_tbl);
                    scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wk, len);
                    if (is_tail) {
                        zero_small_tail(inc->next_dual[0] + doff + dual_bytes, tail_len);
                        zero_small_tail(inc->next_dual[1] + doff + dual_bytes, tail_len);
                    }
                }
            }
            inc->done_weight += inc->col_w_pre;
        } else if (sub < pre_n + zeta_n) {
            const uint32_t zi = sub - pre_n;
            // 8 L3-hot 256 B chunks (S >= 65536, 512 B strip): (plane 0/1) x (lo/hi L) x 2.
            const uint32_t pl = zi >> 2u;
            const size_t half_len = len >> 1u;
            const size_t z_off = (((zi & 2u) != 0u) ? L : size_t{0u}) + cb +
                                 (((zi & 1u) != 0u) ? half_len : size_t{0u});
            superset_zeta_plane_slice(kt, inc->next_dual[pl], dst_stride, M, inc->plan.active_bits,
                                      inc->plan.num_active, z_off, half_len);
            inc->done_weight += inc->col_w_zeta;
        } else if (sub < pre_n + zeta_n + post_n) {
            const uint32_t pi = sub - (pre_n + zeta_n);
            const uint32_t rows_per = M / post_n;
            const uint32_t r0 = (pi == 0u) ? 1u : (pi * rows_per);
            const uint32_t r1 = (pi + 1u == post_n) ? M : ((pi + 1u) * rows_per);
            for (uint32_t k = r0; k < r1; ++k) {
                const uint32_t k_hi = k >> 8u;
                const uint32_t k_lo = k & 0xFFu;
                const uint32_t wki =
                    (k_hi == 0u)
                        ? inc->plan.w_lo_inv[k_lo]
                        : gf32_mul_log_with_tables(inc->plan.w_hi_inv[k_hi],
                                                   inc->plan.w_lo_inv[k_lo], log_tbl);
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = inc->next_dual[0] + doff + cb;
                uint8_t* const d1 = inc->next_dual[1] + doff + cb;
                uint8_t* const d2 = inc->next_dual[0] + doff + L + cb;
                uint8_t* const d3 = inc->next_dual[1] + doff + L + cb;
                scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wki, len);
            }
            inc->done_weight += inc->col_w_post;
        } else if (inc->fused_fft_in_next) {
            const uint32_t fi = sub - (pre_n + zeta_n + post_n);
            const size_t f_len = len >> 2u;
            const size_t f_cb = ((fi >= 4u) ? L : size_t{0u}) + cb +
                                static_cast<size_t>(fi & 3u) * f_len;
            const PlaneSlab next_slab = make_slab2(inc->next_dual[0], inc->next_dual[1], dst_stride);
            kt.fft_gf16(next_slab, log_m, 0u, f_cb, f_cb + f_len);
            inc->done_weight += inc->col_w_fft;
        }

        ++inc->cur_step;
        if (sub + 1u == inc->col_sub_per_strip) {
            inc->col_strip_idx = strip_i + 1u;
        }
        if (inc->cur_step >= inc->total_steps) {
            inc->rebase_ready = true;
        }
        return;
    }

    uint8_t* const* const reb_dst =
        inc->use_epoch_dual_for_rebase ? epoch_dual : inc->next_dual;

    uint32_t s = inc->cur_step;
    if (s < inc->phase0_steps) {
        const uint32_t bi = s;
        const uint32_t r0 = bi << inc->blk_log;
        const uint32_t r1 = r0 + inc->blk_rows;
        if (inc->use_c0) {
            if (inc->use_c0_oop) {
                for (uint32_t row = r0; row < r1; row += 2u) {
                    const size_t ox = static_cast<size_t>(row) * dst_stride;
                    const size_t oy = static_cast<size_t>(row + 1u) * dst_stride;
                    uint8_t* const dx0 = reb_dst[0] + ox;
                    uint8_t* const dx1 = reb_dst[1] + ox;
                    uint8_t* const dy0 = reb_dst[0] + oy;
                    uint8_t* const dy1 = reb_dst[1] + oy;
                    const uint8_t* const sx0 = epoch_dual[0] + ox;
                    const uint8_t* const sx1 = epoch_dual[1] + ox;
                    const uint8_t* const sy0 = epoch_dual[0] + oy;
                    const uint8_t* const sy1 = epoch_dual[1] + oy;
                    std::memcpy(dx0, sx0, dual_bytes);
                    std::memcpy(dx1, sx1, dual_bytes);
                    if (do_tail_zero) {
                        zero_small_tail(dx0 + dual_bytes, tail_len);
                        zero_small_tail(dx1 + dual_bytes, tail_len);
                    }
                    mul_add_v_4plane(kt, dx0, dx1, dx0 + L, dx1 + L, sy0, sy1, sy0 + L, sy1 + L, L);
                    uint16_t wk16 = 1u;
                    if (log_m >= 2u && row >= 2u) {
                        const uint32_t k_hi = row >> 8u;
                        const uint32_t k_lo = row & 0xFFu;
                        wk16 = (k_hi == 0u)
                                   ? inc->c0plan.w_lo[k_lo]
                                   : gf16_mul_log(inc->c0plan.w_hi[k_hi], inc->c0plan.w_lo[k_lo]);
                    }
                    if (wk16 != 1u) {
                        scale_2plane_gf16_opt(kt, dx0, dx1, dx0, dx1, wk16, dual_wb);
                        scale_2plane_gf16_opt(kt, dy0, dy1, sy0, sy1, wk16, dual_wb);
                    } else {
                        std::memcpy(dy0, sy0, dual_bytes);
                        std::memcpy(dy1, sy1, dual_bytes);
                    }
                    if (do_tail_zero) {
                        zero_small_tail(dx0 + dual_bytes, tail_len);
                        zero_small_tail(dx1 + dual_bytes, tail_len);
                        zero_small_tail(dy0 + dual_bytes, tail_len);
                        zero_small_tail(dy1 + dual_bytes, tail_len);
                    }
                }
            } else {
                for (uint32_t row = r0; row < r1; row += 2u) {
                    const size_t ox = static_cast<size_t>(row) * dst_stride;
                    const size_t oy = static_cast<size_t>(row + 1u) * dst_stride;
                    mul_add_v_4plane(kt, reb_dst[0] + ox, reb_dst[1] + ox, reb_dst[0] + ox + L,
                                     reb_dst[1] + ox + L, reb_dst[0] + oy, reb_dst[1] + oy,
                                     reb_dst[0] + oy + L, reb_dst[1] + oy + L, L);
                    if (log_m >= 2u && row >= 2u) {
                        const uint32_t k_hi = row >> 8u;
                        const uint32_t k_lo = row & 0xFFu;
                        const uint16_t wk16 =
                            (k_hi == 0u)
                                ? inc->c0plan.w_lo[k_lo]
                                : gf16_mul_log(inc->c0plan.w_hi[k_hi], inc->c0plan.w_lo[k_lo]);
                        if (wk16 != 1u) {
                            scale_2plane_gf16_opt(kt, reb_dst[0] + ox, reb_dst[1] + ox,
                                                  reb_dst[0] + ox, reb_dst[1] + ox, wk16, dual_wb);
                            scale_2plane_gf16_opt(kt, reb_dst[0] + oy, reb_dst[1] + oy,
                                                  reb_dst[0] + oy, reb_dst[1] + oy, wk16, dual_wb);
                        }
                    }
                }
            }
        } else {
            for (uint32_t k = r0; k < r1; ++k) {
                const uint32_t k_hi = k >> 8u;
                const uint32_t k_lo = k & 0xFFu;
                const uint32_t wk =
                    (k_hi == 0u)
                        ? inc->plan.w_lo[k_lo]
                        : gf32_mul_log_with_tables(inc->plan.w_hi[k_hi], inc->plan.w_lo[k_lo],
                                                   log_tbl);
                const size_t soff = static_cast<size_t>(k) * src_stride;
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = reb_dst[0] + doff;
                uint8_t* const d1 = reb_dst[1] + doff;
                uint8_t* const d2 = reb_dst[0] + doff + L;
                uint8_t* const d3 = reb_dst[1] + doff + L;
                if (inc->plan.outer_h == 1u) {
                    scale_4plane_row(kt, d0, d1, d2, d3, plane[0] + soff, plane[1] + soff,
                                     plane[2] + soff, plane[3] + soff, wk, L);
                } else {
                    std::memcpy(d0, plane[0] + soff, L);
                    std::memcpy(d1, plane[1] + soff, L);
                    std::memcpy(d2, plane[2] + soff, L);
                    std::memcpy(d3, plane[3] + soff, L);
                    for (uint32_t m = 0u; m < inc->nz_cnt; ++m) {
                        const size_t sh_off =
                            (static_cast<size_t>(inc->nz_h[m] << 16u) | k) * src_stride;
                        mul_add_2plane_gf16_opt(kt, d0, d1, plane[0] + sh_off, plane[1] + sh_off,
                                                inc->nz_a[m], L);
                        mul_add_2plane_gf16_opt(kt, d2, d3, plane[2] + sh_off, plane[3] + sh_off,
                                                inc->nz_a[m], L);
                    }
                    scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wk, L);
                }
                if (do_tail_zero) {
                    zero_small_tail(reb_dst[0] + doff + dual_bytes, tail_len);
                    zero_small_tail(reb_dst[1] + doff + dual_bytes, tail_len);
                }
            }
        }
        if (inc->n_lo > 0u) {
            superset_zeta_block_bits(kt, reb_dst[0], dst_stride, r0, inc->blk_rows, inc->lo_bits,
                                     inc->n_lo, 0u, dual_wb);
            superset_zeta_block_bits(kt, reb_dst[1], dst_stride, r0, inc->blk_rows, inc->lo_bits,
                                     inc->n_lo, 0u, dual_wb);
        }
        inc->done_weight += inc->w_p0;
    } else if (s < inc->phase0_steps + inc->phase1_steps) {
        uint32_t ps = s - inc->phase0_steps;
        for (uint32_t pi = 0u; pi < inc->num_zeta_passes; ++pi) {
            const IncrementalRebaseState::ZetaPass& zp = inc->zeta_passes[pi];
            if (ps < zp.steps) {
                if (zp.is_tile_pass != 0u) {
                    const uint32_t tile_rows = uint32_t{1u} << zp.tile_log;
                    const uint32_t tile_base = ps << zp.tile_log;
                    uint8_t* const tp = reb_dst[zp.plane] + static_cast<size_t>(tile_base) * dst_stride;
                    superset_zeta_stages_fused(kt, tp, dst_stride, tile_rows, zp.tile_bits,
                                               zp.nbits, dual_wb, true);
                } else {
                    const uint32_t fb = ps * zp.fibers_per_step;
                    const uint32_t fe =
                        std::min<uint32_t>(zp.total_fibers, fb + zp.fibers_per_step);
                    superset_zeta_pass_slice(kt, reb_dst[zp.plane], dst_stride, zp.b0, zp.b1,
                                             zp.nbits, fb, fe, dual_wb);
                }
                inc->done_weight += zp.step_w;
                break;
            }
            ps -= zp.steps;
        }
    } else if (s < inc->phase0_steps + inc->phase1_steps + inc->phase2_steps) {
        const uint32_t bi = s - (inc->phase0_steps + inc->phase1_steps);
        const uint32_t r0 = bi << inc->blk_log;
        const uint32_t r1 = r0 + inc->blk_rows;
        if (inc->use_c0) {
            if (bi == 0u && do_tail_zero) {
                for (uint32_t k = 0u; k < std::min<uint32_t>(2u, M); ++k) {
                    const size_t doff = static_cast<size_t>(k) * dst_stride;
                    zero_small_tail(reb_dst[0] + doff + dual_bytes, tail_len);
                    zero_small_tail(reb_dst[1] + doff + dual_bytes, tail_len);
                }
            }
            for (uint32_t k = (bi == 0u ? 2u : r0); k < r1; ++k) {
                const uint32_t k_hi = k >> 8u;
                const uint32_t k_lo = k & 0xFFu;
                const uint16_t wki16 =
                    (k_hi == 0u)
                        ? inc->c0plan.w_lo_inv[k_lo]
                        : gf16_mul_log(inc->c0plan.w_hi_inv[k_hi], inc->c0plan.w_lo_inv[k_lo]);
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                if (wki16 != 1u) {
                    scale_2plane_gf16_opt(kt, reb_dst[0] + doff, reb_dst[1] + doff,
                                          reb_dst[0] + doff, reb_dst[1] + doff, wki16, dual_wb);
                }
                if (do_tail_zero) {
                    zero_small_tail(reb_dst[0] + doff + dual_bytes, tail_len);
                    zero_small_tail(reb_dst[1] + doff + dual_bytes, tail_len);
                }
            }
        } else {
            for (uint32_t k = (bi == 0u ? 1u : r0); k < r1; ++k) {
                const uint32_t k_hi = k >> 8u;
                const uint32_t k_lo = k & 0xFFu;
                const uint32_t wki =
                    (k_hi == 0u)
                        ? inc->plan.w_lo_inv[k_lo]
                        : gf32_mul_log_with_tables(inc->plan.w_hi_inv[k_hi],
                                                   inc->plan.w_lo_inv[k_lo], log_tbl);
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = reb_dst[0] + doff;
                uint8_t* const d1 = reb_dst[1] + doff;
                uint8_t* const d2 = reb_dst[0] + doff + L;
                uint8_t* const d3 = reb_dst[1] + doff + L;
                scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wki, L);
            }
        }
        inc->done_weight += inc->w_p2;
    } else if (inc->fused_fft_in_next) {
        const uint32_t step_in_fft = s - (inc->phase0_steps + inc->phase1_steps + inc->phase2_steps);
        const uint8_t* const src_dual[2] = {reb_dst[0], reb_dst[1]};
        inc_run_one_fft_step(kt, inc->next_dual, src_dual, plane, false, M, L, dual_bytes,
                             src_stride, dst_stride, dual_wb, 0u, inc->fft_sched,
                             inc->fft_group_interleaved, inc->fft_outer_lvls, inc->fft_lvl_steps,
                             inc->fft_lvl_fibers_per_step, inc->fft_lvl1_steps_per_group,
                             inc->fft_f_per_group, inc->fft_frontier_log,
                             inc->fft_strips_per_frontier, inc->fft_strip_w, step_in_fft,
                             inc->w_p3_lvl, inc->w_p3_leaf, inc->done_weight);
    }

    ++inc->cur_step;
    if (inc->use_epoch_dual_for_rebase && !inc->wrote_canonical_to_epoch_dual &&
        inc->cur_step == (inc->phase0_steps + inc->phase1_steps + inc->phase2_steps)) {
        epoch_cache_epoch = inc->target_epoch;
        epoch_valid = true;
        clear_wavefront_bits(aux);
        inc->wrote_canonical_to_epoch_dual = true;
    }
    if (inc->cur_step >= inc->total_steps) {
        inc->rebase_ready = true;
    }
}

inline void inc_init_next_dfs_plan(IncrementalRebaseState* inc,
                                   uint32_t target_ep,
                                   uint32_t target_lblk,
                                   uint32_t start_in_blk,
                                   bool src_is_plane0,
                                   bool src_is_next_dual,
                                   uint32_t M,
                                   uint32_t log_m,
                                   uint32_t leaf_log,
                                   size_t ds,
                                   size_t dual_wb) noexcept {
    inc->dfs_target_epoch = target_ep;
    inc->dfs_target_local_blk = target_lblk;
    inc->dfs_start_in_blk = start_in_blk;
    inc->dfs_active = true;
    inc->dfs_ready = false;
    inc->dfs_src_is_plane0 = src_is_plane0;
    inc->dfs_src_is_next_dual = src_is_next_dual;
    inc->dfs_cur_step = 0u;
    inc->dfs_done_weight = 0u;

    inc_plan_fft_microsteps(M, log_m, leaf_log, ds, dual_wb, inc->dfs_sched,
                            inc->dfs_group_interleaved, inc->dfs_outer_lvls, inc->dfs_lvl_steps,
                            inc->dfs_lvl_fibers_per_step, inc->dfs_num_groups,
                            inc->dfs_lvl1_steps_per_group, inc->dfs_f_per_group,
                            inc->dfs_frontier_log, inc->dfs_num_frontiers,
                            inc->dfs_strips_per_frontier, inc->dfs_strip_w, inc->dfs_leaf_steps,
                            inc->dfs_w_lvl, inc->dfs_w_leaf);
    uint32_t tot_s = 0u;
    uint64_t tot_w = 0u;
    for (uint32_t lvl = 0u; lvl < inc->dfs_outer_lvls; ++lvl) {
        tot_s += inc->dfs_lvl_steps[lvl];
        tot_w += static_cast<uint64_t>(inc->dfs_lvl_steps[lvl]) * inc->dfs_w_lvl[lvl];
    }
    tot_s += inc->dfs_leaf_steps;
    tot_w += static_cast<uint64_t>(inc->dfs_leaf_steps) * inc->dfs_w_leaf;
    inc->dfs_total_steps = tot_s;
    inc->dfs_total_weight = std::max<uint64_t>(uint64_t{1u}, tot_w);
}

inline void inc_run_one_dfs_step(const KernelTable& kt,
                                 IncrementalRebaseState* inc,
                                 const uint8_t* const plane[4],
                                 uint8_t* const epoch_dual[2],
                                 uint32_t M,
                                 uint32_t log_m,
                                 size_t L,
                                 size_t src_stride,
                                 size_t dual_bytes,
                                 size_t dst_stride,
                                 size_t dual_wb) noexcept {
    if (!inc->dfs_active || inc->dfs_ready) {
        return;
    }
    if (inc->dfs_src_is_next_dual && !inc->rebase_ready) {
        return;
    }
    const uint16_t blk_shift16 =
        (log_m < 16u) ? omega16(static_cast<uint16_t>(inc->dfs_target_local_blk << log_m))
                      : uint16_t{0u};
    const uint8_t* const src_dual[2] = {
        inc->dfs_src_is_next_dual ? inc->next_dual[0] : epoch_dual[0],
        inc->dfs_src_is_next_dual ? inc->next_dual[1] : epoch_dual[1]};

    inc_run_one_fft_step(kt, inc->next_dfs_dual, src_dual, plane, inc->dfs_src_is_plane0, M, L,
                         dual_bytes, src_stride, dst_stride, dual_wb, blk_shift16, inc->dfs_sched,
                         inc->dfs_group_interleaved, inc->dfs_outer_lvls, inc->dfs_lvl_steps,
                         inc->dfs_lvl_fibers_per_step, inc->dfs_lvl1_steps_per_group,
                         inc->dfs_f_per_group, inc->dfs_frontier_log, inc->dfs_strips_per_frontier,
                         inc->dfs_strip_w, inc->dfs_cur_step, inc->dfs_w_lvl, inc->dfs_w_leaf,
                         inc->dfs_done_weight);
    ++inc->dfs_cur_step;
    if (inc->dfs_cur_step >= inc->dfs_total_steps) {
        inc->dfs_ready = true;
    }
}

[[nodiscard]] inline uint64_t inc_next_rebase_step_weight(
    const IncrementalRebaseState* inc) noexcept {
    if (inc->rebase_ready || inc->cur_step >= inc->total_steps) {
        return 0u;
    }
    if (inc->col_strip_mode) {
        const uint32_t sub = inc->cur_step % inc->col_sub_per_strip;
        if (sub < inc->col_pre_chunks) {
            return inc->col_w_pre;
        }
        if (sub < inc->col_pre_chunks + inc->col_zeta_chunks) {
            return inc->col_w_zeta;
        }
        if (sub < inc->col_pre_chunks + inc->col_zeta_chunks + inc->col_post_chunks) {
            return inc->col_w_post;
        }
        return inc->col_w_fft;
    }
    const uint32_t s = inc->cur_step;
    if (s < inc->phase0_steps) {
        return inc->w_p0;
    }
    if (s < inc->phase0_steps + inc->phase1_steps) {
        uint32_t ps = s - inc->phase0_steps;
        for (uint32_t pi = 0u; pi < inc->num_zeta_passes; ++pi) {
            if (ps < inc->zeta_passes[pi].steps) {
                return inc->zeta_passes[pi].step_w;
            }
            ps -= inc->zeta_passes[pi].steps;
        }
        return 1u;
    }
    if (s < inc->phase0_steps + inc->phase1_steps + inc->phase2_steps) {
        return inc->w_p2;
    }
    const uint32_t sf = s - (inc->phase0_steps + inc->phase1_steps + inc->phase2_steps);
    if (inc->fft_group_interleaved) {
        if (sf < inc->fft_lvl_steps[0]) {
            return inc->w_p3_lvl[0];
        }
        const uint32_t steps_per_grp =
            inc->fft_lvl1_steps_per_group + inc->fft_f_per_group * inc->fft_strips_per_frontier;
        const uint32_t in_g = (sf - inc->fft_lvl_steps[0]) % steps_per_grp;
        return (in_g < inc->fft_lvl1_steps_per_group) ? inc->w_p3_lvl[1] : inc->w_p3_leaf;
    }
    uint32_t rs = sf;
    for (uint32_t lvl = 0u; lvl < inc->fft_outer_lvls; ++lvl) {
        if (rs < inc->fft_lvl_steps[lvl]) {
            return inc->w_p3_lvl[lvl];
        }
        rs -= inc->fft_lvl_steps[lvl];
    }
    return inc->w_p3_leaf;
}

[[nodiscard]] inline uint64_t inc_next_dfs_step_weight(const IncrementalRebaseState* inc) noexcept {
    if (inc->dfs_ready || inc->dfs_cur_step >= inc->dfs_total_steps) {
        return 0u;
    }
    if (inc->dfs_group_interleaved) {
        if (inc->dfs_cur_step < inc->dfs_lvl_steps[0]) {
            return inc->dfs_w_lvl[0];
        }
        const uint32_t steps_per_grp =
            inc->dfs_lvl1_steps_per_group + inc->dfs_f_per_group * inc->dfs_strips_per_frontier;
        const uint32_t in_g = (inc->dfs_cur_step - inc->dfs_lvl_steps[0]) % steps_per_grp;
        return (in_g < inc->dfs_lvl1_steps_per_group) ? inc->dfs_w_lvl[1] : inc->dfs_w_leaf;
    }
    uint32_t rs = inc->dfs_cur_step;
    for (uint32_t lvl = 0u; lvl < inc->dfs_outer_lvls; ++lvl) {
        if (rs < inc->dfs_lvl_steps[lvl]) {
            return inc->dfs_w_lvl[lvl];
        }
        rs -= inc->dfs_lvl_steps[lvl];
    }
    return inc->dfs_w_leaf;
}

// 5 ns O(1) double-buffer swap when incremental prep for `(epoch, local_blk)` is complete!
inline void inc_try_activate_epoch_impl(EncoderAuxState* aux,
                                        uint8_t* epoch_dual[2],
                                        uint8_t* dfs_dual[2],
                                        uint32_t M,
                                        uint32_t leaf_log,
                                        uint32_t epoch,
                                        uint32_t local_blk,
                                        bool for_ensure_epoch,
                                        bool& epoch_valid,
                                        uint32_t& epoch_cache_epoch,
                                        bool& dfs_valid,
                                        uint32_t& dfs_epoch,
                                        uint32_t& dfs_local_blk,
                                        uint32_t& dfs_next_leaf) noexcept {
    if (aux == nullptr || aux->inc_state == nullptr) {
        return;
    }
    IncrementalRebaseState* const inc = aux->inc_state;
    const uint32_t num_leaves = (leaf_log > 0u) ? (M >> leaf_log) : 0u;

    // Case 1: Fused M=65,536 Rebase + FFT inside next_dual (Full policy).
    if (inc->fused_fft_in_next) {
        if (!for_ensure_epoch && inc->rebase_ready && inc->target_epoch == epoch &&
            !(dfs_valid && dfs_epoch == epoch && dfs_all_leaves_eval(aux, num_leaves))) {
            std::swap(dfs_dual[0], inc->next_dual[0]);
            std::swap(dfs_dual[1], inc->next_dual[1]);
            dfs_valid = true;
            dfs_epoch = epoch;
            dfs_local_blk = 0u;
            dfs_next_leaf = num_leaves;
            dfs_mark_all_leaves_eval(aux, num_leaves);
            if (inc->wrote_canonical_to_epoch_dual) {
                epoch_cache_epoch = epoch;
                epoch_valid = true;
                clear_wavefront_bits(aux);
            }
            SERVAL_ENC_DIAG_INC(kEncDiagIncActivateFused);
            inc->reset_progress();
        }
        return;
    }

    // Case 2: Canonical Rebase in next_dual (Full M<65536 or NoDfs).
    if (inc->rebase_ready && inc->target_epoch == epoch &&
        (!epoch_valid || epoch_cache_epoch != epoch)) {
        std::swap(epoch_dual[0], inc->next_dual[0]);
        std::swap(epoch_dual[1], inc->next_dual[1]);
        epoch_cache_epoch = epoch;
        epoch_valid = true;
        clear_wavefront_bits(aux);
        SERVAL_ENC_DIAG_INC(kEncDiagIncActivateCanon);

        if (!for_ensure_epoch && inc->has_inc_dfs && inc->dfs_ready &&
            inc->dfs_target_epoch == epoch && inc->dfs_target_local_blk == local_blk) {
            std::swap(dfs_dual[0], inc->next_dfs_dual[0]);
            std::swap(dfs_dual[1], inc->next_dfs_dual[1]);
            dfs_valid = true;
            dfs_epoch = epoch;
            dfs_local_blk = local_blk;
            dfs_next_leaf = num_leaves;
            dfs_mark_all_leaves_eval(aux, num_leaves);
            SERVAL_ENC_DIAG_INC(kEncDiagIncActivateDfs);
            inc->reset_progress();
        } else if (for_ensure_epoch && inc->has_inc_dfs && inc->dfs_ready &&
                   inc->dfs_target_epoch == epoch) {
            // Preserve matching completed next_dfs_dual for immediate Case-3 activation!
            dfs_valid = false;
            clear_dfs_bits(aux);
            inc->reset_rebase_only();
        } else {
            dfs_valid = false;
            clear_dfs_bits(aux);
            inc->reset_progress();
        }
        return;
    }

    // Case 3: Same-epoch local_blk crossing into precomputed next_dfs_dual (Full 9<=log_m<16).
    if (!for_ensure_epoch && inc->has_inc_dfs && inc->dfs_ready &&
        inc->dfs_target_epoch == epoch && inc->dfs_target_local_blk == local_blk &&
        !(dfs_valid && dfs_epoch == epoch && dfs_local_blk == local_blk &&
          dfs_all_leaves_eval(aux, num_leaves))) {
        std::swap(dfs_dual[0], inc->next_dfs_dual[0]);
        std::swap(dfs_dual[1], inc->next_dfs_dual[1]);
        dfs_valid = true;
        dfs_epoch = epoch;
        dfs_local_blk = local_blk;
        dfs_next_leaf = num_leaves;
        dfs_mark_all_leaves_eval(aux, num_leaves);
        SERVAL_ENC_DIAG_INC(kEncDiagIncActivateDfs);
        inc->reset_dfs_progress();
    }
}

// Advance incremental preparation of epoch `cur_epoch + 1` (and next `local_blk` DFS for
// `9 <= log_m < 16`) proportionally to progress `off_end` inside `cur_epoch`.
inline void inc_step_epoch_impl(const KernelTable& kt,
                                EncoderAuxState* aux,
                                const uint8_t* const plane[4],
                                uint8_t* const epoch_dual[2],
                                uint8_t* const dfs_dual[2],
                                uint32_t log_t,
                                uint32_t M,
                                uint32_t log_m,
                                uint32_t leaf_log,
                                size_t L,
                                size_t src_stride,
                                size_t dual_bytes,
                                size_t dual_simd_bytes,
                                size_t dst_stride,
                                uint32_t cur_epoch,
                                uint32_t off_begin,
                                uint32_t off_end,
                                bool& epoch_valid,
                                uint32_t& epoch_cache_epoch,
                                bool dfs_valid,
                                uint32_t dfs_epoch) noexcept {
    if (aux == nullptr || aux->inc_state == nullptr || M == 0u || off_end <= off_begin) {
        return;
    }
    IncrementalRebaseState* const inc = aux->inc_state;
    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes, dual_simd_bytes, dst_stride);
    const bool has_dfs = (dfs_dual[0] != nullptr);

    // Zero-L3-Thrash Time-Multiplexing for compact M < 65,536 (e.g. K=16,384, S=1408 where each
    // dual buffer is 24 MiB vs 32 MiB L3!): NEVER run next_dual (Rebase) and next_dfs_dual (FFT)
    // on the same batch! Inside each M-row local block:
    //   - Blocks 0..N-2: [0, dfs_end) runs ONLY next_dfs_dual(lblk+1), [dfs_end, M) runs ONLY
    //     next_dual (1/N of rebase);
    //   - Block N-1    : [0, reb_len) finishes final 1/N of next_dual (making [dfs_end..M+reb_len)
    //     one UNINTERRUPTED L3-hot Zeta+PostScale sweep!), then [reb_len, M) runs ONLY
    //     next_dfs_dual(E+1, 0)!
    const bool use_tdm =
        inc->has_inc_dfs && !inc->col_strip_mode && (M == 16384u) && (dst_stride < size_t{4096u}) &&
        (cur_epoch < uint32_t{0xFFFFu}) && should_use_epoch_rebase(log_t, cur_epoch + 1u);
    if (use_tdm) {
        const uint32_t next_ep = cur_epoch + 1u;
        if (!inc->active || inc->target_epoch != next_ep) {
            inc_init_next_epoch_plan(inc, aux, cur_epoch, next_ep, off_begin, log_t, M, log_m,
                                     leaf_log, L, dst_stride, dual_wb, has_dfs, epoch_valid,
                                     epoch_cache_epoch, dfs_valid, dfs_epoch);
        }
        // Only engage TDM when starting from block-0 / start_off == 0; mid-epoch starts fall
        // straight through to the general proportional path below!
        if (inc->active && inc->start_off == 0u) {
            // Rebase vs DFS time share per 16,384-row block:
            //   - c==0 odd epoch (~5.5 ms rebase vs 4x 2.8 ms DFS): 22/64 rebase (5632), 42/64 DFS (10752)
            //   - direct even epoch (~7.2 ms rebase vs 4x 2.8 ms DFS): 26/64 rebase (6656), 38/64 DFS (9728)
            const uint32_t reb_len = inc->use_c0 ? 5632u : 6656u;
            const uint32_t dfs_len = M - reb_len;  // 12800 or 11264
            const uint32_t num_lblks = 65536u / M;  // 4
            const uint32_t total_reb_span = num_lblks * reb_len;

            // Compute cumulative rebase progress in [0, total_reb_span] up to off_end!
            auto cum_reb_at = [&](uint32_t off) noexcept -> uint32_t {
                uint32_t acc = 0u;
                for (uint32_t b = 0u; b < num_lblks; ++b) {
                    const uint32_t base = b * M;
                    const uint32_t rb = (b + 1u < num_lblks) ? (base + dfs_len) : base;
                    const uint32_t re = rb + reb_len;
                    if (off > rb) {
                        acc += std::min<uint32_t>(off, re) - rb;
                    }
                }
                return acc;
            };

            const uint32_t reb_done = cum_reb_at(off_end);
            if (!inc->rebase_ready && reb_done > 0u) {
                if (reb_done >= total_reb_span) {
                    while (!inc->rebase_ready) {
                        inc_run_one_rebase_step(kt, inc, aux, plane, epoch_dual, M, log_m, L,
                                                src_stride, dual_bytes, dst_stride, dual_wb,
                                                epoch_valid, epoch_cache_epoch);
                    }
                } else {
                    const uint64_t want_w =
                        (static_cast<uint64_t>(reb_done) * inc->total_weight) /
                        static_cast<uint64_t>(total_reb_span);
                    while (!inc->rebase_ready &&
                           inc->done_weight + (inc_next_rebase_step_weight(inc) >> 1u) < want_w) {
                        inc_run_one_rebase_step(kt, inc, aux, plane, epoch_dual, M, log_m, L,
                                                src_stride, dual_bytes, dst_stride, dual_wb,
                                                epoch_valid, epoch_cache_epoch);
                    }
                }
            }

            // Step next_dfs_dual inside its exclusive [win_b, win_e) window (zero overlap with rebase!):
            const uint32_t last_off = off_end - 1u;
            const uint32_t cur_lblk = last_off >> log_m;
            const uint32_t blk_base = cur_lblk << log_m;
            const bool is_last_blk = (cur_lblk + 1u == num_lblks);
            const uint32_t win_b = is_last_blk ? (blk_base + reb_len) : blk_base;
            if (off_end > win_b) {
                const uint32_t want_ep = is_last_blk ? next_ep : cur_epoch;
                const uint32_t want_lblk = is_last_blk ? 0u : (cur_lblk + 1u);
                const bool want_from_plane0 = (!is_last_blk && cur_epoch == 0u);
                const bool want_from_next_dual = is_last_blk;
                const bool ready_src =
                    want_from_next_dual
                        ? inc->rebase_ready
                        : (want_from_plane0 ||
                           (epoch_valid && epoch_cache_epoch == cur_epoch && !aux->wf_active));
                if (ready_src) {
                    const uint32_t raw_in_b = (off_begin > win_b) ? (off_begin - win_b) : 0u;
                    const uint32_t in_win_b =
                        (dfs_len > 0u) ? std::min<uint32_t>(dfs_len - 1u, raw_in_b) : 0u;
                    const uint32_t in_win_e = std::min<uint32_t>(dfs_len, off_end - win_b);
                    if (!inc->dfs_active || inc->dfs_target_epoch != want_ep ||
                        inc->dfs_target_local_blk != want_lblk) {
                        inc_init_next_dfs_plan(inc, want_ep, want_lblk, in_win_b, want_from_plane0,
                                               want_from_next_dual, M, log_m, leaf_log, dst_stride,
                                               dual_wb);
                    }
                    if (inc->dfs_active && !inc->dfs_ready && in_win_e > inc->dfs_start_in_blk) {
                        const uint32_t span = dfs_len - inc->dfs_start_in_blk;
                        const uint32_t done = in_win_e - inc->dfs_start_in_blk;
                        if (done >= span) {
                            while (!inc->dfs_ready) {
                                inc_run_one_dfs_step(kt, inc, plane, epoch_dual, M, log_m, L,
                                                     src_stride, dual_bytes, dst_stride, dual_wb);
                            }
                        } else {
                            const uint64_t want_w =
                                (static_cast<uint64_t>(done) * inc->dfs_total_weight) /
                                static_cast<uint64_t>(span);
                            while (!inc->dfs_ready &&
                                   inc->dfs_done_weight + (inc_next_dfs_step_weight(inc) >> 1u) <
                                       want_w) {
                                inc_run_one_dfs_step(kt, inc, plane, epoch_dual, M, log_m, L,
                                                     src_stride, dual_bytes, dst_stride, dual_wb);
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // 1. Step incremental Rebase (+ fused FFT for M=65536) for next_epoch = cur_epoch + 1.
    if (cur_epoch < uint32_t{0xFFFFu}) {
        const uint32_t next_ep = cur_epoch + 1u;
        if (should_use_epoch_rebase(log_t, next_ep)) {
            if (!inc->active || inc->target_epoch != next_ep) {
                inc_init_next_epoch_plan(inc, aux, cur_epoch, next_ep, off_begin, log_t, M, log_m,
                                         leaf_log, L, dst_stride, dual_wb, has_dfs, epoch_valid,
                                         epoch_cache_epoch, dfs_valid, dfs_epoch);
            }
            if (inc->active && !inc->rebase_ready && off_end > inc->start_off) {
                const uint32_t eff_deadline =
                    (inc->deadline_off > inc->start_off) ? inc->deadline_off : 65536u;
                const uint32_t span = eff_deadline - inc->start_off;
                const uint32_t clamped_end = std::min<uint32_t>(off_end, eff_deadline);
                const uint32_t done = clamped_end - inc->start_off;
                if (done >= span) {
                    while (!inc->rebase_ready) {
                        inc_run_one_rebase_step(kt, inc, aux, plane, epoch_dual, M, log_m, L,
                                                src_stride, dual_bytes, dst_stride, dual_wb,
                                                epoch_valid, epoch_cache_epoch);
                    }
                } else {
                    uint64_t want_w = 0u;
                    if (inc->pw_split_off > 0u && inc->start_off == 0u &&
                        eff_deadline > inc->pw_split_off) {
                        if (clamped_end <= inc->pw_split_off) {
                            want_w = (static_cast<uint64_t>(clamped_end) * inc->pw_weight_at_split) /
                                     static_cast<uint64_t>(inc->pw_split_off);
                        } else {
                            const uint64_t mid_span = eff_deadline - inc->pw_split_off;
                            const uint64_t mid_done = clamped_end - inc->pw_split_off;
                            const uint64_t mid_w = inc->total_weight - inc->pw_weight_at_split;
                            want_w = inc->pw_weight_at_split + (mid_done * mid_w) / mid_span;
                        }
                    } else {
                        want_w = (static_cast<uint64_t>(done) * inc->total_weight) /
                                 static_cast<uint64_t>(span);
                    }
                    while (!inc->rebase_ready &&
                           inc->done_weight + (inc_next_rebase_step_weight(inc) >> 1u) < want_w) {
                        inc_run_one_rebase_step(kt, inc, aux, plane, epoch_dual, M, log_m, L,
                                                src_stride, dual_bytes, dst_stride, dual_wb,
                                                epoch_valid, epoch_cache_epoch);
                    }
                }
            }
        }
    }

    // 2. Step incremental next_dfs_dual for `(cur_epoch, cur_lblk + 1)` or `(cur_epoch + 1, 0)`
    //    when Full && 9 <= log_m < 16 (eliminating level-0 R8 spikes on local_blk boundaries!).
    if (inc->has_inc_dfs) {
        const uint32_t last_off = off_end - 1u;
        const uint32_t cur_lblk = last_off >> log_m;
        const uint32_t num_lblks = uint32_t{1u} << (16u - log_m);
        uint32_t want_ep = 0u;
        uint32_t want_lblk = 0u;
        bool want_from_plane0 = false;
        bool want_from_next_dual = false;
        bool has_target = false;
        if (cur_lblk + 1u < num_lblks) {
            want_ep = cur_epoch;
            want_lblk = cur_lblk + 1u;
            want_from_plane0 = (cur_epoch == 0u);
            want_from_next_dual = false;
            has_target = want_from_plane0 ||
                         (epoch_valid && epoch_cache_epoch == cur_epoch && !aux->wf_active);
        } else if (cur_epoch < uint32_t{0xFFFFu} &&
                   should_use_epoch_rebase(log_t, cur_epoch + 1u) &&
                   inc->active && inc->target_epoch == cur_epoch + 1u &&
                   inc->rebase_ready) {
            want_ep = cur_epoch + 1u;
            want_lblk = 0u;
            want_from_plane0 = false;
            want_from_next_dual = true;
            has_target = true;
        }

        if (has_target) {
            const uint32_t blk_base = cur_lblk << log_m;
            const uint32_t win_base =
                (want_from_next_dual && inc->deadline_off > blk_base && inc->deadline_off < 65536u)
                    ? inc->deadline_off
                    : blk_base;
            const uint32_t win_end = want_from_next_dual ? 65536u : (blk_base + M);
            if (off_end > win_base) {
                const uint32_t in_win_b = (off_begin > win_base) ? (off_begin - win_base) : 0u;
                const uint32_t win_span_full = win_end - win_base;
                const uint32_t in_win_e = std::min<uint32_t>(win_span_full, off_end - win_base);
                if (!inc->dfs_active || inc->dfs_target_epoch != want_ep ||
                    inc->dfs_target_local_blk != want_lblk) {
                    inc_init_next_dfs_plan(inc, want_ep, want_lblk, in_win_b, want_from_plane0,
                                           want_from_next_dual, M, log_m, leaf_log, dst_stride,
                                           dual_wb);
                }
                if (inc->dfs_active && !inc->dfs_ready && in_win_e > inc->dfs_start_in_blk) {
                    const uint32_t span = win_span_full - inc->dfs_start_in_blk;
                    const uint32_t done = in_win_e - inc->dfs_start_in_blk;
                    if (done >= span) {
                        while (!inc->dfs_ready) {
                            inc_run_one_dfs_step(kt, inc, plane, epoch_dual, M, log_m, L,
                                                 src_stride, dual_bytes, dst_stride, dual_wb);
                        }
                    } else {
                        const uint64_t want_w =
                            (static_cast<uint64_t>(done) * inc->dfs_total_weight) /
                            static_cast<uint64_t>(span);
                        while (!inc->dfs_ready &&
                               inc->dfs_done_weight + (inc_next_dfs_step_weight(inc) >> 1u) <
                                   want_w) {
                            inc_run_one_dfs_step(kt, inc, plane, epoch_dual, M, log_m, L,
                                                 src_stride, dual_bytes, dst_stride, dual_wb);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

// Guarantees postcondition: `epoch_valid_ && epoch_cache_epoch_ == epoch && !aux->wf_active`
// (canonical unexpanded Dual-Group [P0|P2]/[P1|P3] polynomial in `epoch_dual_`).
void FountainEncoder::ensure_epoch_dual_(uint32_t epoch,
                                         const ParallelForFn& parallel_for) noexcept {
    EncoderAuxState* const aux = encoder_aux(present_mask_, k_);
    const KernelTable& kt = get_kernels();
    const uint32_t M = epoch_rows_;
    const uint32_t log_m = epoch_log_rows_;
    const size_t L = plane_bytes_;
    const size_t src_stride = row_stride_;
    const size_t dst_stride = dual_stride_;

    if (aux != nullptr && aux->inc_state != nullptr) {
        inc_try_activate_epoch_impl(aux, epoch_dual_, dfs_dual_, M,
                                    dfs_leaf_log_ & kDfsLeafLogMask, epoch, 0u, true,
                                    epoch_valid_, epoch_cache_epoch_, dfs_valid_, dfs_epoch_,
                                    dfs_local_blk_, dfs_next_leaf_);
    }

    if (epoch_valid_ && epoch_cache_epoch_ == epoch) {
        if (aux != nullptr && aux->wf_active) {
            restore_wavefront_levels_impl(kt, config_, epoch_dual_, aux, log_m, packet_bytes_,
                                          dual_bytes_, dual_simd_bytes_, dst_stride, parallel_for);
        }
        return;
    }

    // Reclaiming `epoch_dual_` for a new epoch: invalidate any resident DFS state and abort any
    // in-progress incremental work BEFORE mutating `epoch_dual_` or dispatching workers, keeping
    // `epoch_valid_` publication post-join.
    dfs_valid_ = false;
    clear_dfs_bits(aux);
    if (aux != nullptr && aux->inc_state != nullptr) {
        aux->inc_state->reset_progress();
    }

    // 1. Epoch 0 (Tier 2): pack plane_[0..3] into Dual-Group [P0|P2]/[P1|P3] (row-parallelizable).
    if (epoch == 0u) {
        epoch_valid_ = false;
        clear_wavefront_bits(aux);
        const bool do_tail_zero = (dual_bytes_ < dst_stride);
        const size_t tail_len = dst_stride - dual_bytes_;
        auto pack_ep0_rows = [&](size_t r_begin, size_t r_end) noexcept {
            for (size_t r = r_begin; r < r_end; ++r) {
                const size_t soff = r * src_stride;
                const size_t doff = r * dst_stride;
                std::memcpy(epoch_dual_[0] + doff, plane_[0] + soff, L);
                std::memcpy(epoch_dual_[0] + doff + L, plane_[2] + soff, L);
                std::memcpy(epoch_dual_[1] + doff, plane_[1] + soff, L);
                std::memcpy(epoch_dual_[1] + doff + L, plane_[3] + soff, L);
                if (do_tail_zero) {
                    zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                    zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
                }
            }
        };
        const uint32_t eff_t = effective_parallel_threads(
            parallel_for, config_, checked_footprint_u64(M, packet_bytes_), false);
        const size_t min_slab = effective_min_slab_bytes(config_);
        const size_t chunks =
            (M >= 8u) ? row_parallel_chunks(eff_t, static_cast<size_t>(M), packet_bytes_, min_slab)
                      : size_t{1u};
        if (chunks >= size_t{2u}) {
            const size_t q_r = static_cast<size_t>(M) / chunks;
            const size_t rem_r = static_cast<size_t>(M) % chunks;
            parallel_for.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t ib = cb * q_r + std::min<size_t>(cb, rem_r);
                const size_t ie = ce * q_r + std::min<size_t>(ce, rem_r);
                pack_ep0_rows(ib, ie);
            });
        } else {
            pack_ep0_rows(0u, static_cast<size_t>(M));
        }
        epoch_cache_epoch_ = 0u;
        epoch_valid_ = true;
        return;
    }

    const auto& log_tbl = gf16_log_exp_tables();
    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, dst_stride);
    const size_t min_slab = effective_min_slab_bytes(config_);
    const size_t min_par_cols =
        align_up(ceil_div_size(min_slab, size_t{4u}), kCacheLineBytes);
    const uint64_t rebase_fp = checked_footprint_u64(M, packet_bytes_);
    const uint32_t eff_t = effective_parallel_threads(parallel_for, config_, rebase_fp, false);
    const bool do_tail_zero = (dual_bytes_ < dst_stride);
    const size_t tail_len = dst_stride - dual_bytes_;

    // Compute exact multi-radix wavefront unwind cost (total rows touched; always 0 under Full!).
    uint64_t wf_unwind_rows = 0u;
    if (aux != nullptr && aux->wf_active && log_m > 8u) {
        const MultiRadixSchedule sched = build_nodfs_wavefront_schedule(log_m, dual_bytes_);
        for (uint32_t lvl = 0u; lvl < sched.num_levels; ++lvl) {
            const uint32_t m = aux->wf_lvl_mask[lvl];
            if (m != 0u) {
                const uint64_t grp_rows = uint64_t{1u} << (sched.st_lo[lvl] + sched.rad[lvl]);
                wf_unwind_rows += static_cast<uint64_t>(std::popcount(m)) * grp_rows;
            }
        }
    }

    // 2. Theorem 3.1 c == 0 Tensor-Split In-Place Rebase U_lo^{(0)}(v) o (D_hi^{-1} Z_hi D_hi)
    //    (strict `< 2 * M` multi-radix unwind cutoff per Carbon #1151 #1 & Astra #1154 P0-1).
    if (log_t_ <= 16u && epoch_valid_ && epoch == epoch_cache_epoch_ + 1u &&
        (epoch & 1u) != 0u && wf_unwind_rows < (static_cast<uint64_t>(M) << 1u)) {
        SERVAL_ENC_DIAG_INC(kEncDiagRebaseC0);
        if (aux != nullptr && aux->wf_active) {
            restore_wavefront_levels_impl(kt, config_, epoch_dual_, aux, log_m, packet_bytes_,
                                          dual_bytes_, dual_simd_bytes_, dst_stride, parallel_for);
        }
        TensorSplitC0Plan c0plan{};
        c0plan.init(log_m);

        // Large-S (L >= 1024 B, 64B-aligned): single-barrier column-strip Tensor-Split!
        if (L >= size_t{1024u} && ((L & (kCacheLineBytes - 1u)) == 0u)) {
            const size_t max_col_chunks = (min_par_cols > 0u) ? (L / min_par_cols) : size_t{0u};
            const bool use_col_par = (eff_t > 1u && max_col_chunks >= size_t{2u});
            const size_t strip_w = use_col_par ? ((M >= 8192u) ? kCacheLineBytes : size_t{128u})
                                               : size_t{512u};
            auto run_c0_col_range = [&](size_t col_b, size_t col_e) noexcept {
                for (size_t cb = col_b; cb < col_e; cb += strip_w) {
                    const size_t ce = std::min<size_t>(col_e, cb + strip_w);
                    const size_t len = ce - cb;
                    const bool is_tail = (ce == L) && do_tail_zero;
                    for (uint32_t row = 0u; row < M; row += 2u) {
                        const size_t ox = static_cast<size_t>(row) * dst_stride;
                        const size_t oy = static_cast<size_t>(row + 1u) * dst_stride;
                        mul_add_v_4plane(kt, epoch_dual_[0] + ox + cb, epoch_dual_[1] + ox + cb,
                                         epoch_dual_[0] + ox + L + cb, epoch_dual_[1] + ox + L + cb,
                                         epoch_dual_[0] + oy + cb, epoch_dual_[1] + oy + cb,
                                         epoch_dual_[0] + oy + L + cb, epoch_dual_[1] + oy + L + cb,
                                         len);
                        if (log_m >= 2u && row >= 2u) {
                            const uint32_t k_hi = row >> 8u;
                            const uint32_t k_lo = row & 0xFFu;
                            const uint16_t wk16 =
                                (k_hi == 0u) ? c0plan.w_lo[k_lo]
                                             : gf16_mul_log(c0plan.w_hi[k_hi], c0plan.w_lo[k_lo]);
                            if (wk16 != 1u) {
                                scale_2plane_gf16_opt(kt, epoch_dual_[0] + ox + cb,
                                                      epoch_dual_[1] + ox + cb,
                                                      epoch_dual_[0] + ox + cb,
                                                      epoch_dual_[1] + ox + cb, wk16, len);
                                scale_2plane_gf16_opt(kt, epoch_dual_[0] + ox + L + cb,
                                                      epoch_dual_[1] + ox + L + cb,
                                                      epoch_dual_[0] + ox + L + cb,
                                                      epoch_dual_[1] + ox + L + cb, wk16, len);
                                scale_2plane_gf16_opt(kt, epoch_dual_[0] + oy + cb,
                                                      epoch_dual_[1] + oy + cb,
                                                      epoch_dual_[0] + oy + cb,
                                                      epoch_dual_[1] + oy + cb, wk16, len);
                                scale_2plane_gf16_opt(kt, epoch_dual_[0] + oy + L + cb,
                                                      epoch_dual_[1] + oy + L + cb,
                                                      epoch_dual_[0] + oy + L + cb,
                                                      epoch_dual_[1] + oy + L + cb, wk16, len);
                            }
                        }
                    }
                    if (log_m >= 2u) {
                        superset_zeta_plane_slice(kt, epoch_dual_[0], dst_stride, M,
                                                  c0plan.active_bits, c0plan.num_active, cb, len);
                        superset_zeta_plane_slice(kt, epoch_dual_[0], dst_stride, M,
                                                  c0plan.active_bits, c0plan.num_active, L + cb,
                                                  len);
                        superset_zeta_plane_slice(kt, epoch_dual_[1], dst_stride, M,
                                                  c0plan.active_bits, c0plan.num_active, cb, len);
                        superset_zeta_plane_slice(kt, epoch_dual_[1], dst_stride, M,
                                                  c0plan.active_bits, c0plan.num_active, L + cb,
                                                  len);
                        for (uint32_t k = 2u; k < M; ++k) {
                            const uint32_t k_hi = k >> 8u;
                            const uint32_t k_lo = k & 0xFFu;
                            const uint16_t wki16 =
                                (k_hi == 0u)
                                    ? c0plan.w_lo_inv[k_lo]
                                    : gf16_mul_log(c0plan.w_hi_inv[k_hi], c0plan.w_lo_inv[k_lo]);
                            if (wki16 != 1u) {
                                const size_t doff = static_cast<size_t>(k) * dst_stride;
                                scale_2plane_gf16_opt(kt, epoch_dual_[0] + doff + cb,
                                                      epoch_dual_[1] + doff + cb,
                                                      epoch_dual_[0] + doff + cb,
                                                      epoch_dual_[1] + doff + cb, wki16, len);
                                scale_2plane_gf16_opt(kt, epoch_dual_[0] + doff + L + cb,
                                                      epoch_dual_[1] + doff + L + cb,
                                                      epoch_dual_[0] + doff + L + cb,
                                                      epoch_dual_[1] + doff + L + cb, wki16, len);
                            }
                        }
                    }
                    if (is_tail) {
                        for (uint32_t k = 0u; k < M; ++k) {
                            const size_t doff = static_cast<size_t>(k) * dst_stride;
                            zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                            zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
                        }
                    }
                }
            };
            if (use_col_par) {
                const size_t chunks =
                    std::min<size_t>(static_cast<size_t>(eff_t), max_col_chunks);
                const size_t full_lines = L / kCacheLineBytes;
                const size_t l_q = full_lines / chunks;
                const size_t l_r = full_lines % chunks;
                parallel_for.run(size_t{0u}, chunks, [&](size_t cb_i, size_t ce_i) noexcept {
                    if (cb_i >= ce_i) {
                        return;
                    }
                    const size_t c0 =
                        (cb_i * l_q + std::min<size_t>(cb_i, l_r)) * kCacheLineBytes;
                    const size_t c1 =
                        (ce_i == chunks)
                            ? L
                            : ((ce_i * l_q + std::min<size_t>(ce_i, l_r)) * kCacheLineBytes);
                    if (c0 < c1) {
                        run_c0_col_range(c0, c1);
                    }
                });
            } else {
                run_c0_col_range(0u, L);
            }
            epoch_cache_epoch_ = epoch;
            epoch_valid_ = true;
            return;
        }

        // Small/MTU/unaligned-S: L2-fused 256-row (U_lo + D_hi + local Z_hi[1..blk_log)) ->
        // Top Z_hi (full dual_wb on 1T; min-slab-honoring dual strips on MT) -> D_hi^{-1}.
        const uint32_t c0_blk_log = (log_m >= 9u) ? 8u : log_m;
        const uint32_t c0_blk_rows = uint32_t{1u} << c0_blk_log;
        const uint32_t c0_num_blks = M >> c0_blk_log;

        uint8_t c0_lo_bits[16]{};
        uint32_t c0_n_lo = 0u;
        uint32_t c0_hi_bits[16]{};
        uint32_t c0_n_hi = 0u;
        for (uint32_t bi = 0u; bi < c0plan.num_active; ++bi) {
            const uint32_t b = c0plan.active_bits[bi];
            if (b < c0_blk_log) {
                c0_lo_bits[c0_n_lo++] = static_cast<uint8_t>(b);
            } else {
                c0_hi_bits[c0_n_hi++] = b;
            }
        }

        auto run_fused_c0_blocks = [&](uint32_t bb, uint32_t be) noexcept {
            for (uint32_t bi = bb; bi < be; ++bi) {
                const uint32_t r0 = bi << c0_blk_log;
                const uint32_t r1 = r0 + c0_blk_rows;
                for (uint32_t row = r0; row < r1; row += 2u) {
                    const size_t ox = static_cast<size_t>(row) * dst_stride;
                    const size_t oy = static_cast<size_t>(row + 1u) * dst_stride;
                    mul_add_v_4plane(kt, epoch_dual_[0] + ox, epoch_dual_[1] + ox,
                                     epoch_dual_[0] + ox + L, epoch_dual_[1] + ox + L,
                                     epoch_dual_[0] + oy, epoch_dual_[1] + oy,
                                     epoch_dual_[0] + oy + L, epoch_dual_[1] + oy + L, L);
                    if (log_m >= 2u && row >= 2u) {
                        const uint32_t k_hi = row >> 8u;
                        const uint32_t k_lo = row & 0xFFu;
                        const uint16_t wk16 =
                            (k_hi == 0u) ? c0plan.w_lo[k_lo]
                                         : gf16_mul_log(c0plan.w_hi[k_hi], c0plan.w_lo[k_lo]);
                        if (wk16 != 1u) {
                            scale_2plane_gf16_opt(kt, epoch_dual_[0] + ox, epoch_dual_[1] + ox,
                                                  epoch_dual_[0] + ox, epoch_dual_[1] + ox, wk16,
                                                  dual_wb);
                            scale_2plane_gf16_opt(kt, epoch_dual_[0] + oy, epoch_dual_[1] + oy,
                                                  epoch_dual_[0] + oy, epoch_dual_[1] + oy, wk16,
                                                  dual_wb);
                        }
                    }
                }
                if (c0_n_lo > 0u) {
                    superset_zeta_block_bits(kt, epoch_dual_[0], dst_stride, r0, c0_blk_rows,
                                             c0_lo_bits, c0_n_lo, 0u, dual_wb);
                    superset_zeta_block_bits(kt, epoch_dual_[1], dst_stride, r0, c0_blk_rows,
                                             c0_lo_bits, c0_n_lo, 0u, dual_wb);
                }
            }
        };

        const size_t c0_blk_chunks = row_parallel_chunks(
            eff_t, static_cast<size_t>(c0_num_blks),
            static_cast<size_t>(c0_blk_rows) * packet_bytes_, min_slab);
        if (c0_blk_chunks >= size_t{2u}) {
            const size_t q_b = static_cast<size_t>(c0_num_blks) / c0_blk_chunks;
            const size_t r_b = static_cast<size_t>(c0_num_blks) % c0_blk_chunks;
            parallel_for.run(size_t{0u}, c0_blk_chunks, [&](size_t cb, size_t ce) noexcept {
                const uint32_t bb =
                    static_cast<uint32_t>(cb * q_b + std::min<size_t>(cb, r_b));
                const uint32_t be =
                    static_cast<uint32_t>(ce * q_b + std::min<size_t>(ce, r_b));
                run_fused_c0_blocks(bb, be);
            });
        } else {
            run_fused_c0_blocks(0u, c0_num_blks);
        }

        if (log_m >= 2u) {
            if (c0_n_hi > 0u) {
                run_dual_zeta_parallel_impl(kt, parallel_for, eff_t, epoch_dual_, dst_stride, M,
                                            c0_hi_bits, c0_n_hi, dual_wb, min_slab);
            }

            if (do_tail_zero) {
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const size_t doff = static_cast<size_t>(k) * dst_stride;
                    zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                    zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
                }
            }
            auto run_post_c0 = [&](uint32_t rb, uint32_t re) noexcept {
                for (uint32_t k = rb; k < re; ++k) {
                    const size_t doff = static_cast<size_t>(k) * dst_stride;
                    const uint32_t k_hi = k >> 8u;
                    const uint32_t k_lo = k & 0xFFu;
                    const uint16_t wki16 =
                        (k_hi == 0u)
                            ? c0plan.w_lo_inv[k_lo]
                            : gf16_mul_log(c0plan.w_hi_inv[k_hi], c0plan.w_lo_inv[k_lo]);
                    if (wki16 != 1u) {
                        scale_2plane_gf16_opt(kt, epoch_dual_[0] + doff, epoch_dual_[1] + doff,
                                              epoch_dual_[0] + doff, epoch_dual_[1] + doff, wki16,
                                              dual_wb);
                    }
                    if (do_tail_zero) {
                        zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                        zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
                    }
                }
            };
            const size_t c0_post_rows = static_cast<size_t>(M - 2u);
            const size_t c0_post_chunks =
                (M >= 8u) ? row_parallel_chunks(eff_t, c0_post_rows, packet_bytes_, min_slab)
                          : size_t{1u};
            if (c0_post_chunks >= size_t{2u}) {
                const size_t q_r = c0_post_rows / c0_post_chunks;
                const size_t rem_r = c0_post_rows % c0_post_chunks;
                parallel_for.run(size_t{0u}, c0_post_chunks, [&](size_t cb, size_t ce) noexcept {
                    const uint32_t rb =
                        2u + static_cast<uint32_t>(cb * q_r + std::min<size_t>(cb, rem_r));
                    const uint32_t re =
                        2u + static_cast<uint32_t>(ce * q_r + std::min<size_t>(ce, rem_r));
                    run_post_c0(rb, re);
                });
            } else {
                run_post_c0(2u, M);
            }
        } else if (do_tail_zero) {
            for (uint32_t r = 0u; r < M; ++r) {
                const size_t doff = static_cast<size_t>(r) * dst_stride;
                zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
            }
        }

        epoch_cache_epoch_ = epoch;
        epoch_valid_ = true;
        return;
    }

    // 3. Direct rebase from immutable `plane_[0..3]` -> `epoch_dual_[0..1]` (0 ns wavefront discard!).
    //    - Large-S (L >= 1024, 64B-aligned): column-strip parallel honoring cfg.parallel_min_slab_bytes
    //      (runs serially when L < 2 * min_par_cols so worker width never undercuts the slab floor).
    //    - Small/MTU-S (L < 1024 or unaligned): row-parallel PreScale+LocalZeta -> min-slab-honoring
    //      (plane x dual-strip) Top Zeta -> row-parallel PostScale (zero false sharing even at L=352!).
    //    - 1T small/MTU-S (L <= 512, log_m >= 9): L2-hot 256-row fused PreScale+LocalZeta -> Top Zeta -> PostScale.
    SERVAL_ENC_DIAG_INC(kEncDiagRebaseDirect);
    epoch_valid_ = false;
    clear_wavefront_bits(aux);
    AdditiveRebasePlan plan{};
    plan.init(log_t_, log_m, epoch);

    uint32_t nz_h[256]{};
    uint16_t nz_a[256]{};
    uint32_t nz_cnt = 0u;
    for (uint32_t h = 1u; h < plan.outer_h; ++h) {
        if (plan.outer_alpha[h] != 0u) {
            nz_h[nz_cnt] = h;
            nz_a[nz_cnt] = plan.outer_alpha[h];
            ++nz_cnt;
        }
    }

    const bool aligned_large_l = (L >= size_t{1024u}) && ((L & (kCacheLineBytes - 1u)) == 0u);
    const size_t max_col_chunks =
        aligned_large_l && (min_par_cols > 0u) ? (L / min_par_cols) : size_t{0u};
    const uint32_t dir_blk_log = (log_m >= 10u) ? 8u : ((log_m >= 2u) ? (log_m - 2u) : 0u);
    const uint32_t dir_blk_rows = uint32_t{1u} << dir_blk_log;
    const uint32_t dir_num_blks = M >> dir_blk_log;
    const size_t dir_blk_chunks =
        (!aligned_large_l && M >= 32u)
            ? row_parallel_chunks(eff_t, static_cast<size_t>(dir_num_blks),
                                  static_cast<size_t>(dir_blk_rows) * packet_bytes_, min_slab)
            : size_t{1u};
    const size_t dir_post_chunks =
        (!aligned_large_l && M >= 32u)
            ? row_parallel_chunks(eff_t, static_cast<size_t>(M - 1u), packet_bytes_, min_slab)
            : size_t{1u};
    const size_t dir_zeta_cols =
        (!aligned_large_l && M >= 32u) ? dual_zeta_col_strips(eff_t, dual_wb, min_slab) : size_t{0u};

    if (aligned_large_l && eff_t > 1u && max_col_chunks >= size_t{2u}) {
        const size_t strip_w = (M >= 8192u) ? kCacheLineBytes : size_t{256u};
        const size_t chunks = std::min<size_t>(static_cast<size_t>(eff_t), max_col_chunks);
        const size_t full_lines = L / kCacheLineBytes;
        const size_t l_q = full_lines / chunks;
        const size_t l_r = full_lines % chunks;
        parallel_for.run(size_t{0u}, chunks, [&](size_t cb_i, size_t ce_i) noexcept {
            if (cb_i >= ce_i) {
                return;
            }
            const size_t col_b = (cb_i * l_q + std::min<size_t>(cb_i, l_r)) * kCacheLineBytes;
            const size_t col_e =
                (ce_i == chunks) ? L
                                 : ((ce_i * l_q + std::min<size_t>(ce_i, l_r)) * kCacheLineBytes);
            for (size_t cb = col_b; cb < col_e; cb += strip_w) {
                const size_t ce = std::min<size_t>(col_e, cb + strip_w);
                run_direct_rebase_col_strip(kt, plan, nz_h, nz_a, nz_cnt, plane_, epoch_dual_, M, L,
                                            src_stride, dual_bytes_, dst_stride, dual_wb, cb, ce);
            }
        });
    } else if (!aligned_large_l && eff_t > 1u && M >= 32u &&
               (dir_blk_chunks >= size_t{2u} || dir_post_chunks >= size_t{2u} ||
                dir_zeta_cols >= size_t{1u})) {
        // Row-parallel PreScale + fused local Zeta -> min-slab-honoring (plane x dual strip) top
        // Zeta -> Row-parallel PostScale: zero false sharing for ALL S (incl. S=1408, odd S=1409)!
        const uint32_t blk_log = dir_blk_log;
        const uint32_t blk_rows = dir_blk_rows;
        const uint32_t num_blks = dir_num_blks;

        uint8_t lo_bits[16]{};
        uint32_t n_lo = 0u;
        uint32_t hi_bits[16]{};
        uint32_t n_hi = 0u;
        for (uint32_t bi = 0u; bi < plan.num_active; ++bi) {
            const uint32_t b = plan.active_bits[bi];
            if (b < blk_log) {
                lo_bits[n_lo++] = static_cast<uint8_t>(b);
            } else {
                hi_bits[n_hi++] = b;
            }
        }

        // Step 1: Row-block parallel PreScale + local Zeta bits < blk_log (100% L2-hot!).
        auto run_dir_blocks = [&](uint32_t bb, uint32_t be) noexcept {
            for (uint32_t bi = bb; bi < be; ++bi) {
                const uint32_t r0 = bi << blk_log;
                const uint32_t r1 = r0 + blk_rows;
                for (uint32_t k = r0; k < r1; ++k) {
                    const uint32_t k_hi = k >> 8u;
                    const uint32_t k_lo = k & 0xFFu;
                    const uint32_t wk =
                        (k_hi == 0u)
                            ? plan.w_lo[k_lo]
                            : gf32_mul_log_with_tables(plan.w_hi[k_hi], plan.w_lo[k_lo], log_tbl);
                    const size_t soff = static_cast<size_t>(k) * src_stride;
                    const size_t doff = static_cast<size_t>(k) * dst_stride;
                    uint8_t* const d0 = epoch_dual_[0] + doff;
                    uint8_t* const d1 = epoch_dual_[1] + doff;
                    uint8_t* const d2 = epoch_dual_[0] + doff + L;
                    uint8_t* const d3 = epoch_dual_[1] + doff + L;
                    if (plan.outer_h == 1u) {
                        scale_4plane_row(kt, d0, d1, d2, d3, plane_[0] + soff, plane_[1] + soff,
                                         plane_[2] + soff, plane_[3] + soff, wk, L);
                    } else {
                        std::memcpy(d0, plane_[0] + soff, L);
                        std::memcpy(d1, plane_[1] + soff, L);
                        std::memcpy(d2, plane_[2] + soff, L);
                        std::memcpy(d3, plane_[3] + soff, L);
                        for (uint32_t m = 0u; m < nz_cnt; ++m) {
                            const size_t sh_off =
                                (static_cast<size_t>(nz_h[m] << 16u) | k) * src_stride;
                            mul_add_2plane_gf16_opt(kt, d0, d1, plane_[0] + sh_off,
                                                    plane_[1] + sh_off, nz_a[m], L);
                            mul_add_2plane_gf16_opt(kt, d2, d3, plane_[2] + sh_off,
                                                    plane_[3] + sh_off, nz_a[m], L);
                        }
                        scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wk, L);
                    }
                    if (do_tail_zero) {
                        zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                        zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
                    }
                }
                if (n_lo > 0u) {
                    superset_zeta_block_bits(kt, epoch_dual_[0], dst_stride, r0, blk_rows, lo_bits,
                                             n_lo, 0u, dual_wb);
                    superset_zeta_block_bits(kt, epoch_dual_[1], dst_stride, r0, blk_rows, lo_bits,
                                             n_lo, 0u, dual_wb);
                }
            }
        };
        if (dir_blk_chunks >= size_t{2u}) {
            const size_t q_b = static_cast<size_t>(num_blks) / dir_blk_chunks;
            const size_t r_b = static_cast<size_t>(num_blks) % dir_blk_chunks;
            parallel_for.run(size_t{0u}, dir_blk_chunks, [&](size_t cb, size_t ce) noexcept {
                const uint32_t bb = static_cast<uint32_t>(cb * q_b + std::min<size_t>(cb, r_b));
                const uint32_t be = static_cast<uint32_t>(ce * q_b + std::min<size_t>(ce, r_b));
                run_dir_blocks(bb, be);
            });
        } else {
            run_dir_blocks(0u, num_blks);
        }

        // Step 2: (plane x min-slab-honoring dual strip) parallel remaining Zeta bits >= blk_log.
        if (n_hi > 0u) {
            run_dual_zeta_parallel_impl(kt, parallel_for, eff_t, epoch_dual_, dst_stride, M,
                                        hi_bits, n_hi, dual_wb, min_slab);
        }

        // Step 3: Row-parallel PostScale by w_k^{-1} over active rows k in [1, M).
        auto run_dir_post = [&](uint32_t rb, uint32_t re) noexcept {
            for (uint32_t k = rb; k < re; ++k) {
                const uint32_t k_hi = k >> 8u;
                const uint32_t k_lo = k & 0xFFu;
                const uint32_t wki =
                    (k_hi == 0u)
                        ? plan.w_lo_inv[k_lo]
                        : gf32_mul_log_with_tables(plan.w_hi_inv[k_hi], plan.w_lo_inv[k_lo],
                                                   log_tbl);
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = epoch_dual_[0] + doff;
                uint8_t* const d1 = epoch_dual_[1] + doff;
                uint8_t* const d2 = epoch_dual_[0] + doff + L;
                uint8_t* const d3 = epoch_dual_[1] + doff + L;
                scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wki, L);
            }
        };
        if (dir_post_chunks >= size_t{2u}) {
            const size_t post_rows = static_cast<size_t>(M - 1u);
            const size_t q_r = post_rows / dir_post_chunks;
            const size_t rem_r = post_rows % dir_post_chunks;
            parallel_for.run(size_t{0u}, dir_post_chunks, [&](size_t cb, size_t ce) noexcept {
                const uint32_t rb =
                    1u + static_cast<uint32_t>(cb * q_r + std::min<size_t>(cb, rem_r));
                const uint32_t re =
                    1u + static_cast<uint32_t>(ce * q_r + std::min<size_t>(ce, rem_r));
                run_dir_post(rb, re);
            });
        } else {
            run_dir_post(1u, M);
        }
    } else if (L <= size_t{512u} && log_m >= 9u) {
        // 1T MTU/small-S: L2-hot 256-row fused PreScale + local Zeta[0..7] -> Top Zeta -> PostScale.
        const uint32_t blk_log = 8u;
        const uint32_t blk_rows = 256u;
        const uint32_t num_blks = M >> blk_log;
        uint8_t lo_bits[16]{};
        uint32_t n_lo = 0u;
        uint32_t hi_bits[16]{};
        uint32_t n_hi = 0u;
        for (uint32_t bi = 0u; bi < plan.num_active; ++bi) {
            const uint32_t b = plan.active_bits[bi];
            if (b < blk_log) {
                lo_bits[n_lo++] = static_cast<uint8_t>(b);
            } else {
                hi_bits[n_hi++] = b;
            }
        }
        for (uint32_t bi = 0u; bi < num_blks; ++bi) {
            const uint32_t r0 = bi << blk_log;
            const uint32_t wh = plan.w_hi[bi];
            for (uint32_t k_lo = 0u; k_lo < blk_rows; ++k_lo) {
                const uint32_t k = r0 | k_lo;
                const uint32_t wk =
                    (bi == 0u) ? plan.w_lo[k_lo]
                               : gf32_mul_log_with_tables(wh, plan.w_lo[k_lo], log_tbl);
                const size_t soff = static_cast<size_t>(k) * src_stride;
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = epoch_dual_[0] + doff;
                uint8_t* const d1 = epoch_dual_[1] + doff;
                uint8_t* const d2 = epoch_dual_[0] + doff + L;
                uint8_t* const d3 = epoch_dual_[1] + doff + L;
                if (plan.outer_h == 1u) {
                    scale_4plane_row(kt, d0, d1, d2, d3, plane_[0] + soff, plane_[1] + soff,
                                     plane_[2] + soff, plane_[3] + soff, wk, L);
                } else {
                    std::memcpy(d0, plane_[0] + soff, L);
                    std::memcpy(d1, plane_[1] + soff, L);
                    std::memcpy(d2, plane_[2] + soff, L);
                    std::memcpy(d3, plane_[3] + soff, L);
                    for (uint32_t m = 0u; m < nz_cnt; ++m) {
                        const size_t sh_off =
                            (static_cast<size_t>(nz_h[m] << 16u) | k) * src_stride;
                        mul_add_2plane_gf16_opt(kt, d0, d1, plane_[0] + sh_off, plane_[1] + sh_off,
                                                nz_a[m], L);
                        mul_add_2plane_gf16_opt(kt, d2, d3, plane_[2] + sh_off, plane_[3] + sh_off,
                                                nz_a[m], L);
                    }
                    scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wk, L);
                }
                if (do_tail_zero) {
                    zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                    zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
                }
            }
            if (n_lo > 0u) {
                superset_zeta_block_bits(kt, epoch_dual_[0], dst_stride, r0, blk_rows, lo_bits,
                                         n_lo, 0u, dual_wb);
                superset_zeta_block_bits(kt, epoch_dual_[1], dst_stride, r0, blk_rows, lo_bits,
                                         n_lo, 0u, dual_wb);
            }
        }
        if (n_hi > 0u) {
            superset_zeta_plane_slice(kt, epoch_dual_[0], dst_stride, M, hi_bits, n_hi, 0u,
                                      dual_wb);
            superset_zeta_plane_slice(kt, epoch_dual_[1], dst_stride, M, hi_bits, n_hi, 0u,
                                      dual_wb);
        }
        for (uint32_t bi = 0u; bi < num_blks; ++bi) {
            const uint32_t r0 = bi << blk_log;
            const uint32_t whi = plan.w_hi_inv[bi];
            for (uint32_t k_lo = (bi == 0u ? 1u : 0u); k_lo < blk_rows; ++k_lo) {
                const uint32_t k = r0 | k_lo;
                const uint32_t wki =
                    (bi == 0u) ? plan.w_lo_inv[k_lo]
                               : gf32_mul_log_with_tables(whi, plan.w_lo_inv[k_lo], log_tbl);
                const size_t doff = static_cast<size_t>(k) * dst_stride;
                uint8_t* const d0 = epoch_dual_[0] + doff;
                uint8_t* const d1 = epoch_dual_[1] + doff;
                uint8_t* const d2 = epoch_dual_[0] + doff + L;
                uint8_t* const d3 = epoch_dual_[1] + doff + L;
                scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wki, L);
            }
        }
    } else {
        const size_t slab_l = (M >= 16384u) ? size_t{256u} : size_t{512u};
        const size_t eff_slab = (L <= size_t{512u}) ? L : std::min<size_t>(L, slab_l);
        for (size_t cb = 0u; cb < L; cb += eff_slab) {
            const size_t ce = std::min<size_t>(L, cb + eff_slab);
            run_direct_rebase_col_strip(kt, plan, nz_h, nz_a, nz_cnt, plane_, epoch_dual_, M, L,
                                        src_stride, dual_bytes_, dst_stride, dual_wb, cb, ce);
        }
    }

    epoch_cache_epoch_ = epoch;
    epoch_valid_ = true;
}

// Out-of-place zero-restore multi-radix R8/R4/R2 vertical-strip DFS on `dfs_dual_` (Full policy)
// or borrowed `epoch_dual_` (NoDfs epoch-0, 9 <= log_t <= 15, +0 B RAM). Uses 0 scratch, leaves
// `epoch_dual_` 100% immutable canonical under Full, and supports 0-scratch replay of EVERY
// previously evaluated leaf in the active `(epoch, local_blk)`.
void FountainEncoder::dfs_eval_leaf_(uint32_t epoch,
                                     uint32_t local_blk,
                                     uint32_t leaf,
                                     const ParallelForFn& parallel_for) noexcept {
    EncoderAuxState* const aux = encoder_aux(present_mask_, k_);
    const bool same_blk =
        dfs_valid_ && dfs_epoch_ == epoch && dfs_local_blk_ == local_blk && (aux != nullptr);
    if (same_blk && dfs_leaf_is_eval(aux, leaf)) {
        if (leaf + 1u > dfs_next_leaf_) {
            dfs_next_leaf_ = leaf + 1u;
        }
        aux->dfs_last_leaf = static_cast<uint16_t>(leaf);
        return;
    }

    const bool ep0_borrow =
        nodfs_borrows_epoch_dual_for_ep0(dfs_dual_, epoch_dual_, log_t_, epoch);
    uint8_t* const* const dst_dual = ep0_borrow ? epoch_dual_ : dfs_dual_;
    const KernelTable& kt = get_kernels();
    const uint32_t M = epoch_rows_;
    const uint32_t log_m = epoch_log_rows_;
    const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
    const uint32_t leaf_off = leaf << leaf_log;
    const size_t ds = dual_stride_;
    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, ds);
    const uint16_t blk_shift16 =
        (log_m < 16u) ? omega16(static_cast<uint16_t>(local_blk << log_m)) : uint16_t{0u};
    const uint16_t leaf_shift16 =
        static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(leaf_off)));

    if (!same_blk) {
        clear_dfs_bits(aux);
    }
    if (ep0_borrow) {
        epoch_valid_ = false;
        clear_wavefront_bits(aux);
    }

    // Single-leaf small-block case (M in {32, 64, 128, 256}, log_m == leaf_log):
    if (log_m == leaf_log) {
        const PlaneSlab dst_slab = make_slab2(dst_dual[0], dst_dual[1], ds);
        const ConstPlaneSlab src_slab = make_const_slab2(epoch_dual_[0], epoch_dual_[1], ds);
        run_dual_col_parallel_impl(
            parallel_for, config_, M, packet_bytes_, dual_wb, [&](size_t b0, size_t b1) noexcept {
                kt.fft_subcoset_gf16(dst_slab, src_slab, log_m, log_m, 0u, blk_shift16, b0, b1);
                if (b1 == dual_wb && dual_wb < ds) {
                    const size_t tail_len = ds - dual_wb;
                    for (uint32_t r = 0u; r < M; ++r) {
                        const size_t roff = static_cast<size_t>(r) * ds + dual_wb;
                        zero_small_tail(dst_dual[0] + roff, tail_len);
                        zero_small_tail(dst_dual[1] + roff, tail_len);
                    }
                }
            });
        dfs_valid_ = true;
        dfs_epoch_ = epoch;
        dfs_local_blk_ = local_blk;
        dfs_next_leaf_ = 1u;
        dfs_leaf_mark_eval(aux, 0u);
        if (aux != nullptr) {
            aux->dfs_last_leaf = 0u;
        }
        return;
    }

    // Multi-leaf multi-radix R8/R4/R2 vertical-strip DFS (log_m >= 9, leaf_log == 8).
    const MultiRadixSchedule sched = build_multi_radix_schedule(log_m, leaf_log);
    uint32_t pend_lvl[3]{};
    uint32_t pend_g[3]{};
    uint8_t pend_shift8[3]{};
    uint32_t pend_cnt = 0u;
    uint32_t work_rows = uint32_t{1u} << leaf_log;
    bool used_r8 = false;

    for (uint32_t lvl = 0u; lvl < sched.num_levels; ++lvl) {
        const uint32_t grp_shift = sched.st_lo[lvl] + sched.rad[lvl];
        const uint32_t g = leaf_off >> grp_shift;
        const bool already_exp =
            same_blk && (aux != nullptr) && (((aux->dfs_lvl_mask[lvl] >> g) & 1u) != 0u);
        if (!already_exp) {
            const uint32_t base = g << grp_shift;
            const uint16_t cur_shift =
                static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(base)));
            pend_lvl[pend_cnt] = lvl;
            pend_g[pend_cnt] = g;
            pend_shift8[pend_cnt] = static_cast<uint8_t>(eval_s_gf16(sched.st_lo[lvl], cur_shift));
            ++pend_cnt;
            const uint32_t grp_rows = uint32_t{1u} << grp_shift;
            if (grp_rows > work_rows) {
                work_rows = grp_rows;
            }
            if (sched.rad[lvl] == 3u) {
                used_r8 = true;
            }
        }
    }

    if (used_r8) {
        SERVAL_ENC_DIAG_INC(kEncDiagDfsRadix8);
    }

    const PlaneSlab leaf_slab = make_slab2(
        dst_dual[0] + static_cast<size_t>(leaf_off) * ds,
        dst_dual[1] + static_cast<size_t>(leaf_off) * ds, ds);

    run_dual_col_parallel_impl(
        parallel_for, config_, work_rows, packet_bytes_, dual_wb,
        [&](size_t b0, size_t b1) noexcept {
            if (pend_cnt > 0u) {
                const bool do_tail = (b1 == dual_wb) && (dual_wb < ds);
                for (uint32_t p = 0u; p < 2u; ++p) {
                    uint8_t* const dp = dst_dual[p];
                    for (uint32_t k = 0u; k < pend_cnt; ++k) {
                        const uint32_t lvl = pend_lvl[k];
                        const uint32_t st_lo = sched.st_lo[lvl];
                        const uint32_t rad = sched.rad[lvl];
                        const uint32_t base = pend_g[k] << (st_lo + rad);
                        if (lvl == 0u) {
                            if (epoch >= 1u) {
                                radix_group_fwd_oop_strip(kt, dp, epoch_dual_[p], ds, base, st_lo,
                                                          rad, pend_shift8[k], b0, b1, do_tail,
                                                          dual_wb);
                            } else {
                                radix_group_ep0_pack_fwd_strip(
                                    kt, dp, plane_[p], plane_[p + 2u], plane_bytes_, dual_bytes_,
                                    row_stride_, ds, st_lo, rad, pend_shift8[k], b0, b1, do_tail,
                                    dual_wb);
                            }
                        } else {
                            radix_group_fwd_inplace_strip(kt, dp, ds, base, st_lo, rad,
                                                          pend_shift8[k], b0, b1);
                        }
                    }
                }
            }
            kt.fft_gf16(leaf_slab, leaf_log, leaf_shift16, b0, b1);
        });

    dfs_valid_ = true;
    dfs_epoch_ = epoch;
    dfs_local_blk_ = local_blk;
    if (!same_blk || leaf + 1u > dfs_next_leaf_) {
        dfs_next_leaf_ = leaf + 1u;
    }
    if (aux != nullptr) {
        for (uint32_t k = 0u; k < pend_cnt; ++k) {
            aux->dfs_lvl_mask[pend_lvl[k]] |= (uint32_t{1u} << pend_g[k]);
        }
        dfs_leaf_mark_eval(aux, leaf);
        aux->dfs_last_leaf = static_cast<uint16_t>(leaf);
    }
}

// Shared sequential DFS continuation predicate for both mutable single-packet overloads
// (`emit_repair` & `emit_repair_planes`): checks BOTH the monotonic high-water frontier
// (`dfs_next_leaf_`) AND the most recently served leaf (`aux->dfs_last_leaf + 1`), plus the
// 16-row micro-cache / single-coordinate sentinel boundary. Preserves high-water continuation
// across backward hits while restoring sequential promotion after backward seeks within a block.
[[nodiscard]] inline bool is_dfs_seq_next_coord(bool dfs_valid,
                                                uint32_t dfs_epoch,
                                                uint32_t dfs_local_blk,
                                                uint32_t epoch_log_rows,
                                                uint32_t dfs_next_leaf,
                                                uint32_t leaf_log,
                                                const EncoderAuxState* aux,
                                                uint32_t cache_rows,
                                                bool cache_valid,
                                                uint32_t cache_blk,
                                                uint32_t cache_sub_offset,
                                                uint32_t log_t,
                                                uint32_t coord) noexcept {
    if (dfs_valid) {
        const uint64_t block_base =
            (static_cast<uint64_t>(dfs_epoch) << 16u) +
            (static_cast<uint64_t>(dfs_local_blk) << epoch_log_rows);
        const uint64_t dfs_end = block_base + (static_cast<uint64_t>(dfs_next_leaf) << leaf_log);
        if (static_cast<uint64_t>(coord) == dfs_end) {
            return true;
        }
        if (aux != nullptr && aux->dfs_last_leaf != 0xFFFFu) {
            const uint64_t recent_end =
                block_base + ((static_cast<uint64_t>(aux->dfs_last_leaf) + 1u) << leaf_log);
            if (static_cast<uint64_t>(coord) == recent_end) {
                return true;
            }
        }
    }
    if (cache_rows > 0u) {
        if (cache_valid) {
            const uint64_t cache_end =
                (static_cast<uint64_t>(cache_blk) << log_t) +
                static_cast<uint64_t>(cache_sub_offset) +
                static_cast<uint64_t>(cache_rows);
            return static_cast<uint64_t>(coord) == cache_end;
        }
    } else if (cache_sub_offset == 1u) {
        return static_cast<uint64_t>(coord) == static_cast<uint64_t>(cache_blk) + 1u;
    }
    return false;
}

// ============================================================================
// Rateless Repair Emission (Lazy Tier 1 -> 2 -> 3 Escalation)
// ============================================================================

Status FountainEncoder::emit_repair_planes(uint32_t repair_idx,
                                           QuarterPlaneView out_planes,
                                           Workspace& scratch) noexcept {
    return emit_repair_planes(repair_idx, out_planes, scratch, ParallelForFn{});
}

Status FountainEncoder::emit_repair_planes(uint32_t repair_idx,
                                           QuarterPlaneView out_planes,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for) noexcept {
    if (!initialized_ || !finalized_) {
        return Status::InvalidArgument;
    }
    if (out_planes.plane_bytes < plane_bytes_) {
        return Status::InvalidSize;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (out_planes.plane[q] == nullptr) {
            return Status::InvalidArgument;
        }
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t j = i + 1u; j < 4u; ++j) {
            const Status dj = detail::fountain_check_disjoint_ranges(
                out_planes.plane[i], plane_bytes_, out_planes.plane[j], plane_bytes_);
            if (!is_ok(dj)) {
                return dj;
            }
        }
    }
    if (repair_idx >= max_repair_count(k_)) {
        return Status::CapacityExceeded;
    }

    const uint32_t coord = domain_t_ + repair_idx;
    const Tier req_tier = tier_for_coord(coord);

    // Constant polynomial (K == 1, T == 1): exact direct copy, zero scratch needed.
    if (log_t_ == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(out_planes.plane[q], plane_[q], plane_bytes_);
        }
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    const uint32_t blk = coord >> log_t_;
    const uint32_t off = coord & (domain_t_ - 1u);
    const uint32_t epoch = coord >> 16u;
    const bool ep0_borrow =
        nodfs_borrows_epoch_dual_for_ep0(dfs_dual_, epoch_dual_, log_t_, epoch);
    uint8_t* const* const dfs_buf =
        active_dfs_buf_for_epoch(dfs_dual_, epoch_dual_, log_t_, epoch);
    const bool dfs_eligible = (config_.single_emit_cache_rows > 0u) &&
                              (dfs_buf != nullptr) &&
                              (req_tier != Tier::Tier8);

    // 0. Wave D F3-Alt: 5 ns O(1) activation if incremental prep for `(epoch, local_blk)` is ready.
    if (dfs_eligible) {
        EncoderAuxState* const aux_inc = encoder_aux(present_mask_, k_);
        if (aux_inc != nullptr && aux_inc->inc_state != nullptr) {
            const uint32_t log_m = epoch_log_rows_;
            const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
            inc_try_activate_epoch_impl(aux_inc, epoch_dual_, dfs_dual_, epoch_rows_,
                                        dfs_leaf_log_ & kDfsLeafLogMask, epoch, local_blk, false,
                                        epoch_valid_, epoch_cache_epoch_, dfs_valid_, dfs_epoch_,
                                        dfs_local_blk_, dfs_next_leaf_);
        }
    }

    // 1. Fast-path HIT on persistent multi-radix DFS leaf cache (Full or NoDfs ep0, 0 scratch).
    if (dfs_eligible && dfs_valid_ && dfs_epoch_ == epoch) {
        EncoderAuxState* const aux = encoder_aux(present_mask_, k_);
        const uint32_t log_m = epoch_log_rows_;
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
        const uint32_t in_blk = coord & (epoch_rows_ - 1u);
        const uint32_t leaf = in_blk >> leaf_log;
        if (local_blk == dfs_local_blk_ && dfs_leaf_is_eval(aux, leaf)) {
            if (leaf + 1u > dfs_next_leaf_) {
                dfs_next_leaf_ = leaf + 1u;
            }
            aux->dfs_last_leaf = static_cast<uint16_t>(leaf);
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            const uint8_t* const d0 = dfs_buf[0] + row_off;
            const uint8_t* const d1 = dfs_buf[1] + row_off;
            std::memcpy(out_planes.plane[0], d0, plane_bytes_);
            std::memcpy(out_planes.plane[1], d1, plane_bytes_);
            std::memcpy(out_planes.plane[2], d0 + plane_bytes_, plane_bytes_);
            std::memcpy(out_planes.plane[3], d1 + plane_bytes_, plane_bytes_);
            if (aux->inc_state != nullptr) {
                const uint32_t off16 = coord & 0xFFFFu;
                inc_step_epoch_impl(get_kernels(), aux, plane_, epoch_dual_, dfs_dual_, log_t_,
                                    epoch_rows_, epoch_log_rows_, leaf_log, plane_bytes_,
                                    row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                    off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                    dfs_epoch_);
            }
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 2. Fast-path HIT on small 16-row cache_plane_ (serves calls 1..15 after a cold call 0).
    if (cache_rows_ > 0u) {
        const uint32_t sub_off = off & ~(cache_rows_ - 1u);
        if (cache_valid_ && cache_blk_ == blk && cache_sub_offset_ == sub_off) {
            const size_t local_off = static_cast<size_t>(off - sub_off) * row_stride_;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(out_planes.plane[q], cache_plane_[q] + local_off, plane_bytes_);
            }
            EncoderAuxState* const aux_hit = encoder_aux(present_mask_, k_);
            if (aux_hit != nullptr && aux_hit->inc_state != nullptr) {
                const uint32_t off16 = coord & 0xFFFFu;
                inc_step_epoch_impl(get_kernels(), aux_hit, plane_, epoch_dual_, dfs_dual_, log_t_,
                                    epoch_rows_, epoch_log_rows_, dfs_leaf_log_ & kDfsLeafLogMask,
                                    plane_bytes_, row_stride_, dual_bytes_, dual_simd_bytes_,
                                    dual_stride_, epoch, off16, off16 + 1u, epoch_valid_,
                                    epoch_cache_epoch_, dfs_valid_, dfs_epoch_);
            }
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 3. Sequential miss -> promote directly into persistent Pair6 DFS slot (Full: dfs_dual_,
    //    0 scratch; NoDfs ep0: borrowed epoch_dual_, pure aligned-capacity preflight, 0 alloc).
    if (dfs_eligible) {
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        const EncoderAuxState* const aux = encoder_aux(present_mask_, k_);
        const bool is_seq_next = is_dfs_seq_next_coord(
            dfs_valid_, dfs_epoch_, dfs_local_blk_, epoch_log_rows_, dfs_next_leaf_, leaf_log,
            aux, cache_rows_, cache_valid_, cache_blk_, cache_sub_offset_, log_t_, coord);
        if (is_seq_next) {
            if (ep0_borrow && !has_single_emit_scratch_cap(scratch, domain_t_, row_stride_)) {
                return Status::WorkspaceTooSmall;
            }
            const uint32_t log_m = epoch_log_rows_;
            const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
            const uint32_t in_blk = coord & (epoch_rows_ - 1u);
            const uint32_t leaf = in_blk >> leaf_log;
            if (epoch >= 1u || log_m == leaf_log) {
                ensure_epoch_dual_(epoch, parallel_for);
            }
            dfs_eval_leaf_(epoch, local_blk, leaf, parallel_for);
            cache_valid_ = false;
            cache_blk_ = 0u;
            cache_sub_offset_ = 0u;
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            const uint8_t* const d0 = dfs_buf[0] + row_off;
            const uint8_t* const d1 = dfs_buf[1] + row_off;
            std::memcpy(out_planes.plane[0], d0, plane_bytes_);
            std::memcpy(out_planes.plane[1], d1, plane_bytes_);
            std::memcpy(out_planes.plane[2], d0 + plane_bytes_, plane_bytes_);
            std::memcpy(out_planes.plane[3], d1 + plane_bytes_, plane_bytes_);
            EncoderAuxState* const aux_mut = encoder_aux(present_mask_, k_);
            if (aux_mut != nullptr && aux_mut->inc_state != nullptr) {
                const uint32_t off16 = coord & 0xFFFFu;
                inc_step_epoch_impl(get_kernels(), aux_mut, plane_, epoch_dual_, dfs_dual_, log_t_,
                                    epoch_rows_, epoch_log_rows_, leaf_log, plane_bytes_,
                                    row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                    off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                    dfs_epoch_);
            }
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 4. Cold / non-sequential miss: Track W-1 zero-scratch Cand P5 micro-coset fill (cache_rows_
    //    <= 16) or Cand 1b+1d+Cand 2 direct single-point evaluation, preserving branch-equivalent
    //    alignment-aware scratch admission and kEncDiagMinimalTiled semantics.
    const KernelTable& kt = get_kernels();
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};
    const uint32_t prospective_t3_hits =
        (epoch == last_t3_epoch_)
            ? ((last_t3_hits_ < std::numeric_limits<uint32_t>::max()) ? (last_t3_hits_ + 1u)
                                                                      : last_t3_hits_)
            : 1u;
    EncoderAuxState* const aux_b4_p = encoder_aux(present_mask_, k_);
    const bool inc_ready_for_ep_p =
        (aux_b4_p != nullptr) && (aux_b4_p->inc_state != nullptr) &&
        aux_b4_p->inc_state->rebase_ready && (aux_b4_p->inc_state->target_epoch == epoch);
    const bool use_epoch_single =
        (epoch_dual_[0] != nullptr) && should_use_epoch_rebase(log_t_, epoch) &&
        ((epoch_valid_ && epoch_cache_epoch_ == epoch) || inc_ready_for_ep_p ||
         (prospective_t3_hits >= 16u));

    // Optional micro-coset cache for cold / Tier-1 single-packet emit_repair_planes() calls.
    if (cache_rows_ > 0u) {
        const uint32_t sub_off = off & ~(cache_rows_ - 1u);
        bool filled_from_epoch = false;
        if (use_epoch_single &&
            has_dual_scratch_cap(scratch, static_cast<size_t>(epoch_rows_ >> 1u), dual_stride_)) {
            const uint32_t local_blk =
                (epoch_log_rows_ < 16u) ? ((coord & 0xFFFFu) >> epoch_log_rows_) : 0u;
            const uint32_t local_sub_off = (coord & (epoch_rows_ - 1u)) & ~(cache_rows_ - 1u);
            const uint16_t shift16 =
                (epoch_log_rows_ < 16u)
                    ? omega16(static_cast<uint16_t>(local_blk << epoch_log_rows_))
                    : uint16_t{0u};
            const bool ep_p5_mt = p5_epoch_dual_is_mt_active(
                config_, parallel_for, epoch_rows_, packet_bytes_, plane_bytes_);
            if (cache_log_rows_ <= kEvalSmallSubcosetMaxLog &&
                use_w1_p5_epoch_dual(kt, epoch_rows_, plane_bytes_, ep_p5_mt)) {
                ensure_epoch_dual_(epoch, parallel_for);
                eval_subcoset_p5_epoch_dual(kt, config_, epoch_dual_, dual_stride_, cache_plane_,
                                            row_stride_, packet_bytes_, plane_bytes_, epoch_rows_,
                                            epoch_log_rows_, cache_log_rows_, local_sub_off,
                                            shift16, parallel_for);
                filled_from_epoch = true;
            } else {
                Workspace::Scope dual_scope(scratch);
                const size_t half_m = static_cast<size_t>(epoch_rows_ >> 1u);
                const size_t dual_plane_sz = half_m * dual_stride_;
                uint8_t* const d0 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                uint8_t* const d1 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                if (d0 != nullptr && d1 != nullptr) {
                    ensure_epoch_dual_(epoch, parallel_for);
                    const size_t dual_wb =
                        work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, dual_stride_);
                    kt.fft_subcoset_gf16(
                        make_slab2(d0, d1, dual_stride_),
                        make_const_slab2(epoch_dual_[0], epoch_dual_[1], dual_stride_),
                        epoch_log_rows_, cache_log_rows_, local_sub_off, shift16, 0u, dual_wb);
                    for (uint32_t r = 0u; r < cache_rows_; ++r) {
                        const size_t droff = static_cast<size_t>(r) * dual_stride_;
                        const size_t croff = static_cast<size_t>(r) * row_stride_;
                        std::memcpy(cache_plane_[0] + croff, d0 + droff, plane_bytes_);
                        std::memcpy(cache_plane_[1] + croff, d1 + droff, plane_bytes_);
                        std::memcpy(cache_plane_[2] + croff, d0 + droff + plane_bytes_,
                                    plane_bytes_);
                        std::memcpy(cache_plane_[3] + croff, d1 + droff + plane_bytes_,
                                    plane_bytes_);
                    }
                    filled_from_epoch = true;
                }
            }
        }
        if (!filled_from_epoch) {
            if (!has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u),
                                       row_stride_)) {
                return Status::WorkspaceTooSmall;
            }
            const uint32_t short_q = shortened_eval_log_q(k_, domain_t_, log_t_);
            const Tier eval_tier = max_tier(base_tier_, tier_for_coord(blk << log_t_));
            const bool short_active =
                (log_t_ >= 2u) && (short_q <= log_t_ - 2u) && (cache_log_rows_ <= short_q);
            const bool mt_active =
                p5_planes_is_mt_active(config_, parallel_for, eval_tier, domain_t_, short_active,
                                       short_q, packet_bytes_, plane_bytes_);
            if (cache_log_rows_ <= kEvalSmallSubcosetMaxLog &&
                use_w1_p5_planes(kt, eval_tier, domain_t_, cache_log_rows_, short_active,
                                 plane_bytes_, mt_active)) {
                eval_subcoset_p5_planes(kt, config_, src_p, row_stride_, cache_plane_, row_stride_,
                                        packet_bytes_, plane_bytes_, domain_t_, log_t_, base_tier_,
                                        blk, cache_log_rows_, sub_off, short_q, parallel_for);
            } else {
                Workspace::Scope plane_scope(scratch);
                uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
                if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t_ >> 1u),
                                         row_stride_, scratch_p)) {
                    return Status::WorkspaceTooSmall;
                }
                const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
                eval_subcoset_planes(kt, config_, src_p, scratch_p, row_stride_, packet_bytes_, wb,
                                     domain_t_, log_t_, base_tier_, blk, cache_log_rows_, sub_off,
                                     parallel_for);
                for (uint32_t r = 0u; r < cache_rows_; ++r) {
                    const size_t row_off = static_cast<size_t>(r) * row_stride_;
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        std::memcpy(cache_plane_[q] + row_off, scratch_p[q] + row_off,
                                    plane_bytes_);
                    }
                }
            }
        }
        cache_blk_ = blk;
        cache_sub_offset_ = sub_off;
        cache_valid_ = true;

        const size_t local_off = static_cast<size_t>(off - sub_off) * row_stride_;
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(out_planes.plane[q], cache_plane_[q] + local_off, plane_bytes_);
        }
        if (filled_from_epoch && aux_b4_p != nullptr && aux_b4_p->inc_state != nullptr) {
            const uint32_t off16 = coord & 0xFFFFu;
            inc_step_epoch_impl(kt, aux_b4_p, plane_, epoch_dual_, dfs_dual_, log_t_, epoch_rows_,
                                epoch_log_rows_, dfs_leaf_log_ & kDfsLeafLogMask, plane_bytes_,
                                row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                dfs_epoch_);
        }
        record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    // Uncached single-point evaluation (Cand 1b + 1d + Cand 2, zero scratch RFO on W-1 ISAs).
    if (use_epoch_single &&
        has_dual_scratch_cap(scratch, static_cast<size_t>(epoch_rows_ >> 1u), dual_stride_)) {
        ensure_epoch_dual_(epoch, parallel_for);
        eval_point_epoch_dual_to_planes(kt, config_, epoch_dual_, dual_bytes_, dual_simd_bytes_,
                                        dual_stride_, out_planes.plane, packet_bytes_, plane_bytes_,
                                        epoch_rows_, epoch_log_rows_, coord, scratch, parallel_for);
        if (aux_b4_p != nullptr && aux_b4_p->inc_state != nullptr) {
            const uint32_t off16 = coord & 0xFFFFu;
            inc_step_epoch_impl(kt, aux_b4_p, plane_, epoch_dual_, dfs_dual_, log_t_, epoch_rows_,
                                epoch_log_rows_, dfs_leaf_log_ & kDfsLeafLogMask, plane_bytes_,
                                row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                dfs_epoch_);
        }
        if (dfs_dual_[0] != nullptr && config_.single_emit_cache_rows > 0u) {
            cache_blk_ = coord;
            cache_sub_offset_ = 1u;
        }
        record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    const size_t w_tile = minimal_emit_tile_bytes(domain_t_, row_stride_);
    const bool prefer_tiled =
        (cache_policy() == FountainCachePolicy::Minimal) && (w_tile < row_stride_);
    const bool admit_full =
        !prefer_tiled &&
        has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u), row_stride_);
    if (!admit_full) {
        if (!has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u), w_tile)) {
            return Status::WorkspaceTooSmall;
        }
        SERVAL_ENC_DIAG_INC(kEncDiagMinimalTiled);
    }
    const size_t admit_stride = admit_full ? row_stride_ : w_tile;
    eval_point_hybrid_to_planes(kt, config_, src_p, row_stride_, packet_bytes_, plane_bytes_,
                                simd_bytes_, k_, domain_t_, log_t_, base_tier_, coord,
                                out_planes.plane, scratch, admit_stride, parallel_for);
    if (dfs_dual_[0] != nullptr && config_.single_emit_cache_rows > 0u) {
        cache_blk_ = coord;
        cache_sub_offset_ = 1u;
    }
    record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
    active_tier_ = max_tier(active_tier_, req_tier);
    ++emitted_repairs_;
    return Status::Ok;
}

Status FountainEncoder::emit_repair_planes(uint32_t repair_idx,
                                           QuarterPlaneView out_planes,
                                           Workspace& scratch) const noexcept {
    return emit_repair_planes(repair_idx, out_planes, scratch, ParallelForFn{});
}

Status FountainEncoder::emit_repair_planes(uint32_t repair_idx,
                                           QuarterPlaneView out_planes,
                                           Workspace& scratch,
                                           ParallelForFn parallel_for) const noexcept {
    if (!initialized_ || !finalized_) {
        return Status::InvalidArgument;
    }
    if (out_planes.plane_bytes < plane_bytes_) {
        return Status::InvalidSize;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (out_planes.plane[q] == nullptr) {
            return Status::InvalidArgument;
        }
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t j = i + 1u; j < 4u; ++j) {
            const Status dj = detail::fountain_check_disjoint_ranges(
                out_planes.plane[i], plane_bytes_, out_planes.plane[j], plane_bytes_);
            if (!is_ok(dj)) {
                return dj;
            }
        }
    }
    if (repair_idx >= max_repair_count(k_)) {
        return Status::CapacityExceeded;
    }

    // Constant polynomial (K == 1, T == 1): exact direct copy, zero scratch needed.
    if (log_t_ == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(out_planes.plane[q], plane_[q], plane_bytes_);
        }
        return Status::Ok;
    }

    const size_t w_tile = minimal_emit_tile_bytes(domain_t_, row_stride_);
    const bool use_tiled_admit = (w_tile < row_stride_);
    const size_t admit_stride = use_tiled_admit ? w_tile : row_stride_;
    if (!has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u), admit_stride)) {
        return Status::WorkspaceTooSmall;
    }
    if (use_tiled_admit) {
        SERVAL_ENC_DIAG_INC(kEncDiagMinimalTiled);
    }

    const uint32_t coord = domain_t_ + repair_idx;
    const KernelTable& kt = get_kernels();
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};
    eval_point_hybrid_to_planes(kt, config_, src_p, row_stride_, packet_bytes_, plane_bytes_,
                                simd_bytes_, k_, domain_t_, log_t_, base_tier_, coord,
                                out_planes.plane, scratch, admit_stride, parallel_for);
    return Status::Ok;
}

Status FountainEncoder::emit_repair(uint32_t repair_idx,
                                    uint8_t* out,
                                    Workspace& scratch,
                                    size_t* out_bytes) noexcept {
    return emit_repair(repair_idx, out, scratch, out_bytes, ParallelForFn{});
}

Status FountainEncoder::emit_repair(uint32_t repair_idx,
                                    uint8_t* out,
                                    Workspace& scratch,
                                    size_t* out_bytes,
                                    ParallelForFn parallel_for) noexcept {
    if (!initialized_ || !finalized_ || out == nullptr) {
        return Status::InvalidArgument;
    }
    if (repair_idx >= max_repair_count(k_)) {
        return Status::CapacityExceeded;
    }

    const uint32_t packet_id = k_ + repair_idx;
    const size_t wire_len = packet_wire_bytes(packet_bytes_, k_, packet_id);
    const uint32_t coord = domain_t_ + repair_idx;
    const Tier req_tier = tier_for_coord(coord);

    if (log_t_ == 0u) {
        fountain_pack_from_planes(plane_[0], plane_[1], plane_[2], plane_[3],
                                  packet_bytes_, wire_len, out);
        if (out_bytes != nullptr) {
            *out_bytes = wire_len;
        }
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    const uint32_t blk = coord >> log_t_;
    const uint32_t off = coord & (domain_t_ - 1u);
    const uint32_t epoch = coord >> 16u;
    const bool ep0_borrow =
        nodfs_borrows_epoch_dual_for_ep0(dfs_dual_, epoch_dual_, log_t_, epoch);
    uint8_t* const* const dfs_buf =
        active_dfs_buf_for_epoch(dfs_dual_, epoch_dual_, log_t_, epoch);
    const bool dfs_eligible = (config_.single_emit_cache_rows > 0u) &&
                              (dfs_buf != nullptr) &&
                              (req_tier != Tier::Tier8);

    // 0. Wave D F3-Alt: 5 ns O(1) activation if incremental prep for `(epoch, local_blk)` is ready.
    if (dfs_eligible) {
        EncoderAuxState* const aux_inc = encoder_aux(present_mask_, k_);
        if (aux_inc != nullptr && aux_inc->inc_state != nullptr) {
            const uint32_t log_m = epoch_log_rows_;
            const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
            inc_try_activate_epoch_impl(aux_inc, epoch_dual_, dfs_dual_, epoch_rows_,
                                        dfs_leaf_log_ & kDfsLeafLogMask, epoch, local_blk, false,
                                        epoch_valid_, epoch_cache_epoch_, dfs_valid_, dfs_epoch_,
                                        dfs_local_blk_, dfs_next_leaf_);
        }
    }

    // 1. Fast-path HIT on persistent multi-radix DFS leaf cache (Full or NoDfs ep0, 0 scratch).
    //    req_tier != Tier8 guarantees wire_len == 4 * plane_bytes_ (exact match for pack_dual_row_to_wire).
    if (dfs_eligible && dfs_valid_ && dfs_epoch_ == epoch) {
        EncoderAuxState* const aux = encoder_aux(present_mask_, k_);
        const uint32_t log_m = epoch_log_rows_;
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
        const uint32_t in_blk = coord & (epoch_rows_ - 1u);
        const uint32_t leaf = in_blk >> leaf_log;
        if (local_blk == dfs_local_blk_ && dfs_leaf_is_eval(aux, leaf)) {
            if (leaf + 1u > dfs_next_leaf_) {
                dfs_next_leaf_ = leaf + 1u;
            }
            aux->dfs_last_leaf = static_cast<uint16_t>(leaf);
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            pack_dual_row_to_wire(dfs_buf[0] + row_off, dfs_buf[1] + row_off,
                                  plane_bytes_, out);
            if (out_bytes != nullptr) {
                *out_bytes = wire_len;
            }
            if (aux->inc_state != nullptr) {
                const uint32_t off16 = coord & 0xFFFFu;
                inc_step_epoch_impl(get_kernels(), aux, plane_, epoch_dual_, dfs_dual_, log_t_,
                                    epoch_rows_, epoch_log_rows_, leaf_log, plane_bytes_,
                                    row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                    off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                    dfs_epoch_);
            }
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 2. Fast-path HIT on small 16-row cache_plane_ (serves calls 1..15 after a cold call 0).
    if (cache_rows_ > 0u) {
        const uint32_t sub_off = off & ~(cache_rows_ - 1u);
        if (cache_valid_ && cache_blk_ == blk && cache_sub_offset_ == sub_off) {
            const size_t local_off = static_cast<size_t>(off - sub_off) * row_stride_;
            fountain_pack_from_planes(cache_plane_[0] + local_off, cache_plane_[1] + local_off,
                                      cache_plane_[2] + local_off, cache_plane_[3] + local_off,
                                      packet_bytes_, wire_len, out);
            if (out_bytes != nullptr) {
                *out_bytes = wire_len;
            }
            EncoderAuxState* const aux_hit = encoder_aux(present_mask_, k_);
            if (aux_hit != nullptr && aux_hit->inc_state != nullptr) {
                const uint32_t off16 = coord & 0xFFFFu;
                inc_step_epoch_impl(get_kernels(), aux_hit, plane_, epoch_dual_, dfs_dual_, log_t_,
                                    epoch_rows_, epoch_log_rows_, dfs_leaf_log_ & kDfsLeafLogMask,
                                    plane_bytes_, row_stride_, dual_bytes_, dual_simd_bytes_,
                                    dual_stride_, epoch, off16, off16 + 1u, epoch_valid_,
                                    epoch_cache_epoch_, dfs_valid_, dfs_epoch_);
            }
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 3. Sequential miss -> promote directly into persistent Pair6 DFS slot (Full: dfs_dual_,
    //    0 scratch; NoDfs ep0: borrowed epoch_dual_, pure aligned-capacity preflight, 0 alloc).
    if (dfs_eligible) {
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        const EncoderAuxState* const aux = encoder_aux(present_mask_, k_);
        const bool is_seq_next = is_dfs_seq_next_coord(
            dfs_valid_, dfs_epoch_, dfs_local_blk_, epoch_log_rows_, dfs_next_leaf_, leaf_log,
            aux, cache_rows_, cache_valid_, cache_blk_, cache_sub_offset_, log_t_, coord);
        if (is_seq_next) {
            if (ep0_borrow && !has_single_emit_scratch_cap(scratch, domain_t_, row_stride_)) {
                return Status::WorkspaceTooSmall;
            }
            const uint32_t log_m = epoch_log_rows_;
            const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
            const uint32_t in_blk = coord & (epoch_rows_ - 1u);
            const uint32_t leaf = in_blk >> leaf_log;
            if (epoch >= 1u || log_m == leaf_log) {
                ensure_epoch_dual_(epoch, parallel_for);
            }
            dfs_eval_leaf_(epoch, local_blk, leaf, parallel_for);
            cache_valid_ = false;
            cache_blk_ = 0u;
            cache_sub_offset_ = 0u;
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            pack_dual_row_to_wire(dfs_buf[0] + row_off, dfs_buf[1] + row_off,
                                  plane_bytes_, out);
            if (out_bytes != nullptr) {
                *out_bytes = wire_len;
            }
            EncoderAuxState* const aux_mut = encoder_aux(present_mask_, k_);
            if (aux_mut != nullptr && aux_mut->inc_state != nullptr) {
                const uint32_t off16 = coord & 0xFFFFu;
                inc_step_epoch_impl(get_kernels(), aux_mut, plane_, epoch_dual_, dfs_dual_, log_t_,
                                    epoch_rows_, epoch_log_rows_, leaf_log, plane_bytes_,
                                    row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                    off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                    dfs_epoch_);
            }
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 4. Cold / non-sequential miss: Track W-1 zero-scratch Cand P5 micro-coset fill (cache_rows_
    //    <= 16) or Cand 1b+1d+Cand 2 direct single-point evaluation, preserving branch-equivalent
    //    alignment-aware scratch admission and kEncDiagMinimalTiled semantics.
    const KernelTable& kt = get_kernels();
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};
    const uint32_t prospective_t3_hits =
        (epoch == last_t3_epoch_)
            ? ((last_t3_hits_ < std::numeric_limits<uint32_t>::max()) ? (last_t3_hits_ + 1u)
                                                                      : last_t3_hits_)
            : 1u;
    EncoderAuxState* const aux_b4_w = encoder_aux(present_mask_, k_);
    const bool inc_ready_for_ep_w =
        (aux_b4_w != nullptr) && (aux_b4_w->inc_state != nullptr) &&
        aux_b4_w->inc_state->rebase_ready && (aux_b4_w->inc_state->target_epoch == epoch);
    const bool use_epoch_single =
        (epoch_dual_[0] != nullptr) && should_use_epoch_rebase(log_t_, epoch) &&
        ((epoch_valid_ && epoch_cache_epoch_ == epoch) || inc_ready_for_ep_w ||
         (prospective_t3_hits >= 16u));

    if (cache_rows_ > 0u) {
        const uint32_t sub_off = off & ~(cache_rows_ - 1u);
        bool filled_from_epoch = false;
        if (use_epoch_single &&
            has_dual_scratch_cap(scratch, static_cast<size_t>(epoch_rows_ >> 1u), dual_stride_)) {
            const uint32_t local_blk =
                (epoch_log_rows_ < 16u) ? ((coord & 0xFFFFu) >> epoch_log_rows_) : 0u;
            const uint32_t local_sub_off = (coord & (epoch_rows_ - 1u)) & ~(cache_rows_ - 1u);
            const uint16_t shift16 =
                (epoch_log_rows_ < 16u)
                    ? omega16(static_cast<uint16_t>(local_blk << epoch_log_rows_))
                    : uint16_t{0u};
            const bool ep_p5_mt = p5_epoch_dual_is_mt_active(
                config_, parallel_for, epoch_rows_, packet_bytes_, plane_bytes_);
            if (cache_log_rows_ <= kEvalSmallSubcosetMaxLog &&
                use_w1_p5_epoch_dual(kt, epoch_rows_, plane_bytes_, ep_p5_mt)) {
                ensure_epoch_dual_(epoch, parallel_for);
                eval_subcoset_p5_epoch_dual(kt, config_, epoch_dual_, dual_stride_, cache_plane_,
                                            row_stride_, packet_bytes_, plane_bytes_, epoch_rows_,
                                            epoch_log_rows_, cache_log_rows_, local_sub_off,
                                            shift16, parallel_for);
                filled_from_epoch = true;
            } else {
                Workspace::Scope dual_scope(scratch);
                const size_t half_m = static_cast<size_t>(epoch_rows_ >> 1u);
                const size_t dual_plane_sz = half_m * dual_stride_;
                uint8_t* const d0 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                uint8_t* const d1 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                if (d0 != nullptr && d1 != nullptr) {
                    ensure_epoch_dual_(epoch, parallel_for);
                    const size_t dual_wb =
                        work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, dual_stride_);
                    kt.fft_subcoset_gf16(
                        make_slab2(d0, d1, dual_stride_),
                        make_const_slab2(epoch_dual_[0], epoch_dual_[1], dual_stride_),
                        epoch_log_rows_, cache_log_rows_, local_sub_off, shift16, 0u, dual_wb);
                    for (uint32_t r = 0u; r < cache_rows_; ++r) {
                        const size_t droff = static_cast<size_t>(r) * dual_stride_;
                        const size_t croff = static_cast<size_t>(r) * row_stride_;
                        std::memcpy(cache_plane_[0] + croff, d0 + droff, plane_bytes_);
                        std::memcpy(cache_plane_[1] + croff, d1 + droff, plane_bytes_);
                        std::memcpy(cache_plane_[2] + croff, d0 + droff + plane_bytes_,
                                    plane_bytes_);
                        std::memcpy(cache_plane_[3] + croff, d1 + droff + plane_bytes_,
                                    plane_bytes_);
                    }
                    filled_from_epoch = true;
                }
            }
        }
        if (!filled_from_epoch) {
            if (!has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u),
                                       row_stride_)) {
                return Status::WorkspaceTooSmall;
            }
            const uint32_t short_q = shortened_eval_log_q(k_, domain_t_, log_t_);
            const Tier eval_tier = max_tier(base_tier_, tier_for_coord(blk << log_t_));
            const bool short_active =
                (log_t_ >= 2u) && (short_q <= log_t_ - 2u) && (cache_log_rows_ <= short_q);
            const bool mt_active =
                p5_planes_is_mt_active(config_, parallel_for, eval_tier, domain_t_, short_active,
                                       short_q, packet_bytes_, plane_bytes_);
            if (cache_log_rows_ <= kEvalSmallSubcosetMaxLog &&
                use_w1_p5_planes(kt, eval_tier, domain_t_, cache_log_rows_, short_active,
                                 plane_bytes_, mt_active)) {
                eval_subcoset_p5_planes(kt, config_, src_p, row_stride_, cache_plane_, row_stride_,
                                        packet_bytes_, plane_bytes_, domain_t_, log_t_, base_tier_,
                                        blk, cache_log_rows_, sub_off, short_q, parallel_for);
            } else {
                Workspace::Scope plane_scope(scratch);
                uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
                if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t_ >> 1u),
                                         row_stride_, scratch_p)) {
                    return Status::WorkspaceTooSmall;
                }
                const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
                eval_subcoset_planes(kt, config_, src_p, scratch_p, row_stride_, packet_bytes_, wb,
                                     domain_t_, log_t_, base_tier_, blk, cache_log_rows_, sub_off,
                                     parallel_for);
                for (uint32_t r = 0u; r < cache_rows_; ++r) {
                    const size_t row_off = static_cast<size_t>(r) * row_stride_;
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        std::memcpy(cache_plane_[q] + row_off, scratch_p[q] + row_off,
                                    plane_bytes_);
                    }
                }
            }
        }
        cache_blk_ = blk;
        cache_sub_offset_ = sub_off;
        cache_valid_ = true;

        const size_t local_off = static_cast<size_t>(off - sub_off) * row_stride_;
        fountain_pack_from_planes(cache_plane_[0] + local_off, cache_plane_[1] + local_off,
                                  cache_plane_[2] + local_off, cache_plane_[3] + local_off,
                                  packet_bytes_, wire_len, out);
        if (out_bytes != nullptr) {
            *out_bytes = wire_len;
        }
        if (filled_from_epoch && aux_b4_w != nullptr && aux_b4_w->inc_state != nullptr) {
            const uint32_t off16 = coord & 0xFFFFu;
            inc_step_epoch_impl(kt, aux_b4_w, plane_, epoch_dual_, dfs_dual_, log_t_, epoch_rows_,
                                epoch_log_rows_, dfs_leaf_log_ & kDfsLeafLogMask, plane_bytes_,
                                row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                dfs_epoch_);
        }
        record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    if (use_epoch_single &&
        has_dual_scratch_cap(scratch, static_cast<size_t>(epoch_rows_ >> 1u), dual_stride_)) {
        ensure_epoch_dual_(epoch, parallel_for);
        // epoch >= 1 guarantees Tier 32 -> wire_len == 4 * plane_bytes_.
        uint8_t* const out4[4] = {out, out + plane_bytes_,
                                  out + size_t{2u} * plane_bytes_,
                                  out + size_t{3u} * plane_bytes_};
        eval_point_epoch_dual_to_planes(kt, config_, epoch_dual_, dual_bytes_, dual_simd_bytes_,
                                        dual_stride_, out4, packet_bytes_, plane_bytes_,
                                        epoch_rows_, epoch_log_rows_, coord, scratch, parallel_for);
        if (out_bytes != nullptr) {
            *out_bytes = wire_len;
        }
        if (aux_b4_w != nullptr && aux_b4_w->inc_state != nullptr) {
            const uint32_t off16 = coord & 0xFFFFu;
            inc_step_epoch_impl(kt, aux_b4_w, plane_, epoch_dual_, dfs_dual_, log_t_, epoch_rows_,
                                epoch_log_rows_, dfs_leaf_log_ & kDfsLeafLogMask, plane_bytes_,
                                row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_, epoch,
                                off16, off16 + 1u, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                dfs_epoch_);
        }
        if (dfs_dual_[0] != nullptr && config_.single_emit_cache_rows > 0u) {
            cache_blk_ = coord;
            cache_sub_offset_ = 1u;
        }
        record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    const size_t w_tile = minimal_emit_tile_bytes(domain_t_, row_stride_);
    const bool prefer_tiled =
        (cache_policy() == FountainCachePolicy::Minimal) && (w_tile < row_stride_);
    const bool admit_full =
        !prefer_tiled &&
        has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u), row_stride_);
    if (!admit_full) {
        if (!has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u), w_tile)) {
            return Status::WorkspaceTooSmall;
        }
        SERVAL_ENC_DIAG_INC(kEncDiagMinimalTiled);
    }
    const size_t admit_stride = admit_full ? row_stride_ : w_tile;
    eval_point_hybrid_to_wire(kt, config_, src_p, row_stride_, packet_bytes_, plane_bytes_,
                              simd_bytes_, k_, domain_t_, log_t_, base_tier_, coord, out, wire_len,
                              scratch, admit_stride, parallel_for);
    if (out_bytes != nullptr) {
        *out_bytes = wire_len;
    }
    if (dfs_dual_[0] != nullptr && config_.single_emit_cache_rows > 0u) {
        cache_blk_ = coord;
        cache_sub_offset_ = 1u;
    }
    record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
    active_tier_ = max_tier(active_tier_, req_tier);
    ++emitted_repairs_;
    return Status::Ok;
}

Status FountainEncoder::emit_repair(uint32_t repair_idx,
                                    uint8_t* out,
                                    Workspace& scratch,
                                    size_t* out_bytes) const noexcept {
    return emit_repair(repair_idx, out, scratch, out_bytes, ParallelForFn{});
}

Status FountainEncoder::emit_repair(uint32_t repair_idx,
                                    uint8_t* out,
                                    Workspace& scratch,
                                    size_t* out_bytes,
                                    ParallelForFn parallel_for) const noexcept {
    if (!initialized_ || !finalized_ || out == nullptr) {
        return Status::InvalidArgument;
    }
    if (repair_idx >= max_repair_count(k_)) {
        return Status::CapacityExceeded;
    }

    const uint32_t packet_id = k_ + repair_idx;
    const size_t wire_len = packet_wire_bytes(packet_bytes_, k_, packet_id);

    // Constant polynomial (K == 1, T == 1): exact direct pack, zero scratch needed.
    if (log_t_ == 0u) {
        fountain_pack_from_planes(plane_[0], plane_[1], plane_[2], plane_[3],
                                  packet_bytes_, wire_len, out);
        if (out_bytes != nullptr) {
            *out_bytes = wire_len;
        }
        return Status::Ok;
    }

    const size_t w_tile = minimal_emit_tile_bytes(domain_t_, row_stride_);
    const bool use_tiled_admit = (w_tile < row_stride_);
    const size_t admit_stride = use_tiled_admit ? w_tile : row_stride_;
    if (!has_plane_scratch_cap(scratch, static_cast<size_t>(domain_t_ >> 1u), admit_stride)) {
        return Status::WorkspaceTooSmall;
    }
    if (use_tiled_admit) {
        SERVAL_ENC_DIAG_INC(kEncDiagMinimalTiled);
    }

    const uint32_t coord = domain_t_ + repair_idx;
    const KernelTable& kt = get_kernels();
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};
    eval_point_hybrid_to_wire(kt, config_, src_p, row_stride_, packet_bytes_, plane_bytes_,
                              simd_bytes_, k_, domain_t_, log_t_, base_tier_, coord, out, wire_len,
                              scratch, admit_stride, parallel_for);
    if (out_bytes != nullptr) {
        *out_bytes = wire_len;
    }
    return Status::Ok;
}

Status FountainEncoder::emit_repair_batch(uint32_t start_repair_idx,
                                          uint32_t count,
                                          uint8_t* const* out_ptrs,
                                          Workspace& scratch,
                                          ParallelForFn parallel_for) noexcept {
    if (!initialized_ || !finalized_) {
        return Status::InvalidArgument;
    }
    if (count == 0u) {
        return Status::Ok;
    }
    if (out_ptrs == nullptr) {
        return Status::InvalidArgument;
    }
    const uint32_t max_r = max_repair_count(k_);
    if (start_repair_idx >= max_r || count > max_r - start_repair_idx) {
        return Status::CapacityExceeded;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
    }

    const uint64_t first_coord64 = static_cast<uint64_t>(domain_t_) + start_repair_idx;
    const uint64_t end_coord64 = first_coord64 + count;
    const uint32_t last_coord = static_cast<uint32_t>(end_coord64 - 1u);
    const Tier req_tier = tier_for_coord(last_coord);

    // Constant polynomial (K == 1, T == 1).
    if (log_t_ == 0u) {
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t pkt_id = static_cast<uint32_t>(
                static_cast<uint64_t>(k_) + start_repair_idx + i);
            const size_t wire_len = packet_wire_bytes(packet_bytes_, k_, pkt_id);
            fountain_pack_from_planes(plane_[0], plane_[1], plane_[2], plane_[3],
                                      packet_bytes_, wire_len, out_ptrs[i]);
        }
        active_tier_ = max_tier(active_tier_, req_tier);
        emitted_repairs_ += count;
        return Status::Ok;
    }

    const KernelTable& kt = get_kernels();
    const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};
    const size_t wire_len_t23 = size_t{4u} * plane_bytes_;
    EncoderAuxState* const aux = encoder_aux(present_mask_, k_);

    auto pack_dual_rows = [&](const uint8_t* p0_base,
                              const uint8_t* p1_base,
                              uint32_t row_start,
                              uint32_t n_out,
                              uint32_t out_base,
                              const ParallelForFn& pack_pf) noexcept {
        const size_t L = plane_bytes_;
        const size_t ds = dual_stride_;
        auto pack_range = [&](size_t b, size_t e) noexcept {
            const uint8_t* p0 = p0_base + (static_cast<size_t>(row_start) + b) * ds;
            const uint8_t* p1 = p1_base + (static_cast<size_t>(row_start) + b) * ds;
            for (size_t j = b; j < e; ++j) {
                pack_dual_row_to_wire(p0, p1, L, out_ptrs[out_base + j]);
                p0 += ds;
                p1 += ds;
            }
        };

        const uint64_t pack_fp = checked_footprint_u64(n_out, wire_len_t23);
        const uint32_t pack_threads =
            effective_parallel_threads(pack_pf, config_, pack_fp, true);
        const size_t pack_chunks =
            (n_out >= 4u)
                ? row_parallel_chunks(pack_threads, static_cast<size_t>(n_out), wire_len_t23,
                                      effective_min_slab_bytes(config_))
                : size_t{1u};
        if (pack_chunks >= size_t{2u}) {
            const size_t p_q = static_cast<size_t>(n_out) / pack_chunks;
            const size_t p_r = static_cast<size_t>(n_out) % pack_chunks;
            pack_pf.run(size_t{0u}, pack_chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t jb = cb * p_q + std::min<size_t>(cb, p_r);
                const size_t je = ce * p_q + std::min<size_t>(ce, p_r);
                pack_range(jb, je);
            });
        } else {
            pack_range(size_t{0u}, static_cast<size_t>(n_out));
        }
    };

    // Wave D F3-Alt: 5 ns O(1) activation BEFORE 0-scratch resident Pair6 DFS replay fastpath.
    if (aux != nullptr && aux->inc_state != nullptr && epoch_log_rows_ >= 5u) {
        const uint32_t first_coord = static_cast<uint32_t>(first_coord64);
        const uint32_t first_ep = first_coord >> 16u;
        const uint32_t last_ep = last_coord >> 16u;
        const uint32_t log_m = epoch_log_rows_;
        const uint32_t first_lblk = (log_m < 16u) ? ((first_coord & 0xFFFFu) >> log_m) : 0u;
        const uint32_t last_lblk = (log_m < 16u) ? ((last_coord & 0xFFFFu) >> log_m) : 0u;
        if (first_ep == last_ep && first_lblk == last_lblk &&
            tier_for_coord(first_coord) != Tier::Tier8) {
            inc_try_activate_epoch_impl(aux, epoch_dual_, dfs_dual_, epoch_rows_,
                                        dfs_leaf_log_ & kDfsLeafLogMask, first_ep, first_lblk,
                                        false, epoch_valid_, epoch_cache_epoch_, dfs_valid_,
                                        dfs_epoch_, dfs_local_blk_, dfs_next_leaf_);
        }
    }

    // Astra #1154 P0-4 & Wave C-2.5 W-4: 0-scratch resident Pair6 DFS batch replay fast-path
    // (Full on dfs_dual_, NoDfs epoch-0 on borrowed epoch_dual_) — fires ONLY when the ENTIRE
    // [first_coord64, end_coord64) request resides in already-evaluated leaves of the active
    // `(dfs_epoch_, dfs_local_blk_)` (all `out_ptrs[0..count-1]` already validated non-null above;
    // any mixed request falls through to exact atomic scratch preflight with 0 partial writes!).
    if (dfs_valid_ && aux != nullptr && epoch_log_rows_ >= 5u) {
        const uint32_t first_coord = static_cast<uint32_t>(first_coord64);
        const uint32_t first_ep = first_coord >> 16u;
        uint8_t* const* const res_dfs_buf =
            active_dfs_buf_for_epoch(dfs_dual_, epoch_dual_, log_t_, first_ep);
        if (res_dfs_buf != nullptr && tier_for_coord(first_coord) != Tier::Tier8) {
            const uint32_t log_m = epoch_log_rows_;
            const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
            const uint32_t last_ep = last_coord >> 16u;
            const uint32_t first_lblk = (log_m < 16u) ? ((first_coord & 0xFFFFu) >> log_m) : 0u;
            const uint32_t last_lblk = (log_m < 16u) ? ((last_coord & 0xFFFFu) >> log_m) : 0u;
            if (first_ep == dfs_epoch_ && last_ep == dfs_epoch_ && first_lblk == dfs_local_blk_ &&
                last_lblk == dfs_local_blk_) {
                const uint32_t first_in_blk = first_coord & (epoch_rows_ - 1u);
                const uint32_t last_in_blk = last_coord & (epoch_rows_ - 1u);
                const uint32_t first_leaf = first_in_blk >> leaf_log;
                const uint32_t last_leaf = last_in_blk >> leaf_log;
                bool all_resident = true;
                for (uint32_t lf = first_leaf; lf <= last_leaf; ++lf) {
                    if (!dfs_leaf_is_eval(aux, lf)) {
                        all_resident = false;
                        break;
                    }
                }
                if (all_resident) {
                    pack_dual_rows(res_dfs_buf[0], res_dfs_buf[1], first_in_blk, count, 0u,
                                   parallel_for);
                    if (last_leaf + 1u > dfs_next_leaf_) {
                        dfs_next_leaf_ = last_leaf + 1u;
                    }
                    aux->dfs_last_leaf = static_cast<uint16_t>(last_leaf);
                    if (first_ep >= 1u && epoch_dual_[0] != nullptr &&
                        should_use_epoch_rebase(log_t_, first_ep)) {
                        if (first_ep == last_t3_epoch_) {
                            const uint32_t rem_sat =
                                std::numeric_limits<uint32_t>::max() - last_t3_hits_;
                            last_t3_hits_ += (count < rem_sat) ? count : rem_sat;
                        } else {
                            last_t3_epoch_ = first_ep;
                            last_t3_hits_ = count;
                        }
                    }
                    if (aux->inc_state != nullptr) {
                        inc_step_epoch_impl(kt, aux, plane_, epoch_dual_, dfs_dual_, log_t_,
                                            epoch_rows_, epoch_log_rows_, leaf_log, plane_bytes_,
                                            row_stride_, dual_bytes_, dual_simd_bytes_,
                                            dual_stride_, first_ep, first_coord & 0xFFFFu,
                                            (last_coord & 0xFFFFu) + 1u, epoch_valid_,
                                            epoch_cache_epoch_, dfs_valid_, dfs_epoch_);
                    }
                    active_tier_ = max_tier(active_tier_, req_tier);
                    emitted_repairs_ += count;
                    return Status::Ok;
                }
            }
        }
    }

    size_t full_blk_bytes = 0u;
    size_t half_blk_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(domain_t_), row_stride_, full_blk_bytes) ||
        !checked_mul_size(full_blk_bytes, size_t{4u}, full_blk_bytes) ||
        !checked_mul_size(static_cast<size_t>(domain_t_ >> 1u), row_stride_, half_blk_bytes) ||
        !checked_mul_size(half_blk_bytes, size_t{4u}, half_blk_bytes)) {
        return Status::InvalidSize;
    }

    const size_t w_tile = minimal_emit_tile_bytes(domain_t_, row_stride_);
    size_t full_tile_bytes = 0u;
    size_t half_tile_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(domain_t_), w_tile, full_tile_bytes) ||
        !checked_mul_size(full_tile_bytes, size_t{4u}, full_tile_bytes) ||
        !checked_mul_size(static_cast<size_t>(domain_t_ >> 1u), w_tile, half_tile_bytes) ||
        !checked_mul_size(half_tile_bytes, size_t{4u}, half_tile_bytes)) {
        return Status::InvalidSize;
    }

    // Astra T4-P0-1: preflight exact 64B-aligned remaining capacity BEFORE any output write or
    // cache mutation, and drive both tile selection and full-block admission from aligned capacity.
    const size_t avail_aligned = workspace_aligned_remaining(scratch, kWorkspaceAlignment);
    const bool use_tiled_wave =
        ((cache_policy() == FountainCachePolicy::Minimal) && (w_tile < row_stride_)) ||
        ((avail_aligned < half_blk_bytes) && (w_tile < row_stride_));
    const size_t min_wave_scratch = use_tiled_wave ? half_tile_bytes : half_blk_bytes;
    if (avail_aligned < min_wave_scratch) {
        return Status::WorkspaceTooSmall;
    }
    const size_t req_full_bytes = use_tiled_wave ? full_tile_bytes : full_blk_bytes;
    const bool allow_full_block = (avail_aligned >= req_full_bytes);

    constexpr size_t kMaxWaveTasks = 256u;
    CosetTask wave[kMaxWaveTasks];
    size_t wave_count = 0u;
    Status wave_status = Status::Ok;

    auto flush_wave = [&]() noexcept {
        flush_coset_wave_stateless(kt, config_, src_p, domain_t_, log_t_, packet_bytes_,
                                   plane_bytes_, row_stride_, wb, base_tier_, w_tile,
                                   use_tiled_wave, out_ptrs, scratch, parallel_for,
                                   wave, wave_count, wave_status);
    };

    auto push_task = [&](const CosetTask& task) noexcept {
        if (!is_ok(wave_status)) {
            return;
        }
        wave[wave_count++] = task;
        if (wave_count == kMaxWaveTasks) {
            flush_wave();
        }
    };

    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, dual_stride_);

    auto emit_via_dfs_leaves = [&](uint32_t ep,
                                   uint64_t range_begin,
                                   uint64_t range_end,
                                   uint32_t out_base) noexcept -> bool {
        if (epoch_dual_[0] == nullptr || epoch_log_rows_ < 5u) {
            return false;
        }
        const uint32_t M = epoch_rows_;
        const uint32_t log_m = epoch_log_rows_;

        // Full policy (3.0x RAM) and NoDfs Epoch-0 Pair6 role-sharing (2.01x RAM, +0 B):
        // multi-radix R8/R4/R2 vertical-strip DFS + kernel-fused L3 frontier FFT
        // (`frontier_log in {10, 11}`) on `active_dfs_buf` (0 scratch; leaves `epoch_dual_`
        // 100% immutable canonical under Full, and borrows idle `epoch_dual_` under NoDfs ep0).
        const bool ep0_borrow =
            nodfs_borrows_epoch_dual_for_ep0(dfs_dual_, epoch_dual_, log_t_, ep);
        uint8_t* const* const active_dfs_buf =
            active_dfs_buf_for_epoch(dfs_dual_, epoch_dual_, log_t_, ep);
        if (active_dfs_buf != nullptr) {
            const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
            const uint32_t leaf_size = uint32_t{1u} << leaf_log;
            const MultiRadixSchedule sched = build_multi_radix_schedule(log_m, leaf_log);
            const bool has_frontier =
                (ep >= 1u || sched.num_levels >= 2u) &&
                (sched.num_levels >= 1u) && (sched.rad[sched.num_levels - 1u] >= 2u);
            const uint32_t last_lvl = has_frontier ? (sched.num_levels - 1u) : 0u;
            const uint32_t f_rad = has_frontier ? sched.rad[last_lvl] : 0u;
            const uint32_t f_log = has_frontier ? (leaf_log + f_rad) : leaf_log;
            const uint32_t f_rows = uint32_t{1u} << f_log;
            const uint32_t f_leaves = uint32_t{1u} << f_rad;
            const bool f_l3_ok = has_frontier && frontier_fits_l3_cap(f_rows, dual_stride_);

            uint64_t p = range_begin;
            uint32_t o = out_base;
            while (p < range_end) {
                const uint32_t c32 = static_cast<uint32_t>(p);
                const uint32_t local_blk = (log_m < 16u) ? ((c32 & 0xFFFFu) >> log_m) : 0u;
                const uint32_t in_blk = c32 & (M - 1u);
                const uint32_t leaf = in_blk >> leaf_log;
                const uint32_t leaf_lo = in_blk & (leaf_size - 1u);
                const uint64_t rem = range_end - p;

                if (aux != nullptr && aux->inc_state != nullptr) {
                    inc_try_activate_epoch_impl(aux, epoch_dual_, dfs_dual_, M, leaf_log, ep,
                                                local_blk, false, epoch_valid_, epoch_cache_epoch_,
                                                dfs_valid_, dfs_epoch_, dfs_local_blk_,
                                                dfs_next_leaf_);
                }

                const bool same_blk = dfs_valid_ && dfs_epoch_ == ep &&
                                      dfs_local_blk_ == local_blk && (aux != nullptr);
                if (same_blk && dfs_leaf_is_eval(aux, leaf)) {
                    const uint32_t leaf_span = static_cast<uint32_t>(
                        std::min<uint64_t>(rem, static_cast<uint64_t>(leaf_size - leaf_lo)));
                    if (leaf + 1u > dfs_next_leaf_) {
                        dfs_next_leaf_ = leaf + 1u;
                    }
                    aux->dfs_last_leaf = static_cast<uint16_t>(leaf);
                    pack_dual_rows(active_dfs_buf[0], active_dfs_buf[1], in_blk, leaf_span, o,
                                   parallel_for);
                    p += leaf_span;
                    o += leaf_span;
                    continue;
                }

                if ((ep >= 1u || log_m == leaf_log) &&
                    (!epoch_valid_ || epoch_cache_epoch_ != ep ||
                     (aux != nullptr && aux->wf_active))) {
                    ensure_epoch_dual_(ep, parallel_for);
                }
                const bool same_blk_after = dfs_valid_ && dfs_epoch_ == ep &&
                                            dfs_local_blk_ == local_blk && (aux != nullptr);
                const uint32_t f_idx = has_frontier ? (in_blk >> f_log) : 0u;
                const bool at_frontier_start =
                    f_l3_ok && (leaf_lo == 0u) && ((leaf & (f_leaves - 1u)) == 0u);
                const bool frontier_clean =
                    at_frontier_start &&
                    (!same_blk_after || (((aux->dfs_lvl_mask[last_lvl] >> f_idx) & 1u) == 0u &&
                                         dfs_frontier_leaves_clean(aux, leaf, f_leaves)));
                const bool bulk_frontier = frontier_clean && (rem >= f_rows);
                // Adaptive sequential streaming frontier promotion: zero cold short-burst TTFR tax,
                // while promoting sequential 256-pkt streams at aligned frontier boundaries!
                const bool seq_frontier =
                    frontier_clean && same_blk_after && (aux->dfs_last_leaf != 0xFFFFu) &&
                    (leaf == static_cast<uint32_t>(aux->dfs_last_leaf) + 1u);

                if (bulk_frontier || seq_frontier) {
                    if (ep0_borrow) {
                        epoch_valid_ = false;
                        clear_wavefront_bits(aux);
                    }
                    dfs_eval_frontier_impl(kt, config_, plane_, epoch_dual_, active_dfs_buf, aux, M,
                                           log_m, leaf_log, packet_bytes_, plane_bytes_,
                                           row_stride_, dual_bytes_, dual_simd_bytes_, dual_stride_,
                                           ep, local_blk, f_idx, same_blk_after, parallel_for);
                    dfs_valid_ = true;
                    dfs_epoch_ = ep;
                    dfs_local_blk_ = local_blk;
                    const uint32_t take = bulk_frontier
                                              ? f_rows
                                              : static_cast<uint32_t>(
                                                    std::min<uint64_t>(rem, leaf_size));
                    const uint32_t served_last_leaf = ((in_blk + take - 1u) >> leaf_log);
                    if (!same_blk_after || served_last_leaf + 1u > dfs_next_leaf_) {
                        dfs_next_leaf_ = served_last_leaf + 1u;
                    }
                    if (aux != nullptr) {
                        aux->dfs_last_leaf = static_cast<uint16_t>(served_last_leaf);
                    }
                    pack_dual_rows(active_dfs_buf[0], active_dfs_buf[1], in_blk, take, o,
                                   parallel_for);
                    p += take;
                    o += take;
                    continue;
                }

                const uint32_t leaf_span = static_cast<uint32_t>(
                    std::min<uint64_t>(rem, static_cast<uint64_t>(leaf_size - leaf_lo)));
                dfs_eval_leaf_(ep, local_blk, leaf, parallel_for);
                pack_dual_rows(active_dfs_buf[0], active_dfs_buf[1], (leaf << leaf_log) + leaf_lo,
                               leaf_span, o, parallel_for);
                p += leaf_span;
                o += leaf_span;
            }
            if (aux != nullptr && aux->inc_state != nullptr && range_end > range_begin) {
                const uint32_t off_b = static_cast<uint32_t>(range_begin) & 0xFFFFu;
                const uint32_t off_e = (static_cast<uint32_t>(range_end - 1u) & 0xFFFFu) + 1u;
                inc_step_epoch_impl(kt, aux, plane_, epoch_dual_, dfs_dual_, log_t_, M, log_m,
                                    leaf_log, plane_bytes_, row_stride_, dual_bytes_,
                                    dual_simd_bytes_, dual_stride_, ep, off_b, off_e, epoch_valid_,
                                    epoch_cache_epoch_, dfs_valid_, dfs_epoch_);
            }
            return true;
        }

        // NoDfs policy (2.01x RAM): reversible multi-radix GF(2^8) wavefront directly on
        // epoch_dual_ + optional rewindable L3 frontier checkpoint in scratch (0 lower unwinds!).
        const uint32_t leaf_log = std::min<uint32_t>(log_m, 8u);
        const uint32_t leaf_size = uint32_t{1u} << leaf_log;
        const MultiRadixSchedule sched = build_nodfs_wavefront_schedule(log_m, dual_bytes_);
        const bool has_sub_frontier =
            (sched.num_levels >= 1u) && (sched.rad[sched.num_levels - 1u] >= 2u);
        const uint32_t sub_stop_lvl = has_sub_frontier ? (sched.num_levels - 1u) : 0u;
        const uint32_t sub_f_log =
            has_sub_frontier ? (leaf_log + sched.rad[sub_stop_lvl]) : log_m;
        const uint32_t sub_f_rows = uint32_t{1u} << sub_f_log;
        const uint32_t sub_f_leaves = sub_f_rows >> leaf_log;
        const bool sub_l3_ok =
            has_sub_frontier && frontier_fits_l3_cap(sub_f_rows, dual_stride_);
        const bool root_l3_ok =
            (log_m == 10u || log_m == 11u) && frontier_fits_l3_cap(M, dual_stride_);

        size_t one_leaf_plane = 0u;
        if (!checked_mul_size(static_cast<size_t>(leaf_size), dual_stride_, one_leaf_plane)) {
            return false;
        }
        {
            // Verify scratch can hold one leaf dual buffer before mutating epoch_dual_, then
            // immediately rewind so transient L3 frontier scopes can reuse 100% of scratch!
            Workspace::Scope preflight_scope(scratch);
            if (scratch.alloc_bytes(one_leaf_plane, kWorkspaceAlignment) == nullptr ||
                scratch.alloc_bytes(one_leaf_plane, kWorkspaceAlignment) == nullptr) {
                return false;
            }
        }

        // Preserve any active reversible wavefront if `ep` is already loaded on epoch_dual_.
        if (!epoch_valid_ || epoch_cache_epoch_ != ep) {
            ensure_epoch_dual_(ep, parallel_for);
        }

        uint64_t p = range_begin;
        uint32_t o = out_base;
        while (p < range_end) {
            const uint32_t c32 = static_cast<uint32_t>(p);
            const uint32_t local_blk = (log_m < 16u) ? ((c32 & 0xFFFFu) >> log_m) : 0u;
            const uint32_t in_blk = c32 & (M - 1u);
            const uint32_t leaf = in_blk >> leaf_log;
            const uint32_t leaf_lo = in_blk & (leaf_size - 1u);
            const uint64_t rem = range_end - p;

            // Transient L3 frontier checkpoint in rewindable scratch scope (Astra #1154 P0-4):
            // prefer canonical M in {1024, 2048} root frontier (0 writes to epoch_dual_) when
            // aligned and unexpanded, otherwise evaluate bottom-level `sub_f_rows` OOP!
            if (aux != nullptr && leaf_lo == 0u) {
                uint32_t try_f_log = 0u;
                uint32_t try_f_rows = 0u;
                uint32_t try_stop_lvl = 0u;
                bool try_frontier = false;
                if (root_l3_ok && in_blk == 0u && rem >= M &&
                    (!aux->wf_active || ((aux->wf_lvl_mask[0] & 1u) == 0u))) {
                    try_f_log = log_m;
                    try_f_rows = M;
                    try_stop_lvl = 0u;
                    try_frontier = true;
                } else if (sub_l3_ok && ((leaf & (sub_f_leaves - 1u)) == 0u) &&
                           rem >= sub_f_rows) {
                    const uint32_t f_idx = in_blk >> sub_f_log;
                    const bool same_wf_blk =
                        aux->wf_active && aux->wf_epoch == ep && aux->wf_local_blk == local_blk;
                    const bool last_lvl_clean =
                        same_wf_blk
                            ? (((aux->wf_lvl_mask[sub_stop_lvl] >> f_idx) & 1u) == 0u)
                            : (sub_stop_lvl > 0u || !aux->wf_active ||
                               ((aux->wf_lvl_mask[0] & 1u) == 0u));
                    if (last_lvl_clean) {
                        try_f_log = sub_f_log;
                        try_f_rows = sub_f_rows;
                        try_stop_lvl = sub_stop_lvl;
                        try_frontier = true;
                    }
                }
                if (try_frontier) {
                    Workspace::Scope frontier_scope(scratch);
                    size_t one_f_plane = 0u;
                    uint8_t* f_d0 = nullptr;
                    uint8_t* f_d1 = nullptr;
                    if (checked_mul_size(static_cast<size_t>(try_f_rows), dual_stride_,
                                         one_f_plane)) {
                        f_d0 = static_cast<uint8_t*>(
                            scratch.alloc_bytes(one_f_plane, kWorkspaceAlignment));
                        f_d1 = static_cast<uint8_t*>(
                            scratch.alloc_bytes(one_f_plane, kWorkspaceAlignment));
                    }
                    if (f_d0 != nullptr && f_d1 != nullptr) {
                        SERVAL_ENC_DIAG_INC(kEncDiagDfsFrontierFft);
                        eval_wavefront_region_to_impl(
                            kt, config_, epoch_dual_, aux, M, log_m, packet_bytes_, dual_bytes_,
                            dual_simd_bytes_, dual_stride_, ep, local_blk, in_blk, try_f_log,
                            try_stop_lvl, try_f_log, 0u, f_d0, f_d1, parallel_for);
                        pack_dual_rows(f_d0, f_d1, 0u, try_f_rows, o, parallel_for);
                        p += try_f_rows;
                        o += try_f_rows;
                        continue;
                    }
                }
            }

            const uint32_t leaf_span = static_cast<uint32_t>(
                std::min<uint64_t>(rem, static_cast<uint64_t>(leaf_size - leaf_lo)));

            uint32_t sub_log = leaf_log;
            uint32_t sub_off = 0u;
            if (leaf_span < leaf_size) {
                const uint32_t last = leaf_lo + leaf_span - 1u;
                if (leaf_lo == last) {
                    sub_log = 0u;
                    sub_off = leaf_lo;
                } else {
                    const uint32_t diff = leaf_lo ^ last;
                    sub_log = 32u - static_cast<uint32_t>(std::countl_zero(diff));
                    sub_off = leaf_lo & ~((uint32_t{1u} << sub_log) - 1u);
                }
            }
            {
                Workspace::Scope leaf_scope(scratch);
                uint8_t* const scratch_d0 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(one_leaf_plane, kWorkspaceAlignment));
                uint8_t* const scratch_d1 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(one_leaf_plane, kWorkspaceAlignment));
                eval_wavefront_leaf_to_impl(kt, config_, epoch_dual_, aux, M, log_m, packet_bytes_,
                                            dual_bytes_, dual_simd_bytes_, dual_stride_, ep,
                                            local_blk, leaf, sub_log, sub_off, scratch_d0,
                                            scratch_d1, parallel_for);
                pack_dual_rows(scratch_d0, scratch_d1, leaf_lo - sub_off, leaf_span, o,
                               parallel_for);
            }

            p += leaf_span;
            o += leaf_span;
        }
        if (aux != nullptr && aux->inc_state != nullptr && range_end > range_begin) {
            const uint32_t off_b = static_cast<uint32_t>(range_begin) & 0xFFFFu;
            const uint32_t off_e = (static_cast<uint32_t>(range_end - 1u) & 0xFFFFu) + 1u;
            inc_step_epoch_impl(kt, aux, plane_, epoch_dual_, dfs_dual_, log_t_, M, log_m,
                                leaf_log, plane_bytes_, row_stride_, dual_bytes_, dual_simd_bytes_,
                                dual_stride_, ep, off_b, off_e, epoch_valid_, epoch_cache_epoch_,
                                dfs_valid_, dfs_epoch_);
        }
        return true;
    };

    auto emit_small_epoch_range = [&](uint64_t range_begin,
                                      uint64_t range_end,
                                      uint32_t out_base,
                                      uint8_t* work_d0,
                                      uint8_t* work_d1) noexcept {
        const uint32_t M = epoch_rows_;
        const uint32_t log_m = epoch_log_rows_;
        const PlaneSlab dst_slab = make_slab2(work_d0, work_d1, dual_stride_);
        const ConstPlaneSlab src_slab = make_const_slab2(epoch_dual_[0], epoch_dual_[1], dual_stride_);
        uint64_t p = range_begin;
        uint32_t o = out_base;
        while (p < range_end) {
            const uint32_t c32 = static_cast<uint32_t>(p);
            const uint32_t local_blk = (log_m < 16u) ? ((c32 & 0xFFFFu) >> log_m) : 0u;
            const uint32_t lo = c32 & (M - 1u);
            const uint32_t span = static_cast<uint32_t>(
                std::min<uint64_t>(range_end - p, static_cast<uint64_t>(M - lo)));
            const uint16_t shift16 =
                (log_m < 16u) ? omega16(static_cast<uint16_t>(local_blk << log_m)) : uint16_t{0u};
            kt.fft_subcoset_gf16(dst_slab, src_slab, log_m, log_m, 0u, shift16, 0u, dual_wb);
            pack_dual_rows(work_d0, work_d1, lo, span, o, ParallelForFn{});
            p += span;
            o += span;
        }
    };

    // Decompose [first_coord64, end_coord64) epoch-by-epoch (uint64_t prevents 2^32 wraparound):
    //   - Path A: Tier-3 Additive Epoch Rebase + Dual-Group PhiLCH16 (multi-block MT / DFS / small-M)
    //   - Path B: Tier-2 Persistent Dual-Group PhiLCH16 DFS for sub-block streaming (T >= 512)
    //   - Path C: Direct sub-coset planner wave (Tier 1, small Tier 2, full-block Tier 2, d_hi<=20 K<=256)
    uint64_t cur_coord = first_coord64;
    uint32_t out_cursor = 0u;
    while (cur_coord < end_coord64 && is_ok(wave_status)) {
        const uint32_t epoch = static_cast<uint32_t>(cur_coord >> 16u);
        const uint64_t next_epoch_coord = (static_cast<uint64_t>(epoch) + 1u) << 16u;
        const uint64_t ep_end =
            (end_coord64 < next_epoch_coord) ? end_coord64 : next_epoch_coord;
        const uint32_t ep_span = static_cast<uint32_t>(ep_end - cur_coord);

        bool handled = false;

        // Path A: Tier-3 Additive Epoch Rebase + Dual-Group PhiLCH16
        if (epoch >= 1u && epoch_dual_[0] != nullptr && should_use_epoch_rebase(log_t_, epoch)) {
            if (epoch == last_t3_epoch_) {
                const uint32_t rem_sat = std::numeric_limits<uint32_t>::max() - last_t3_hits_;
                last_t3_hits_ += (ep_span < rem_sat) ? ep_span : rem_sat;
            } else {
                last_t3_epoch_ = epoch;
                last_t3_hits_ = ep_span;
            }
            const bool engage_epoch =
                (epoch_valid_ && epoch_cache_epoch_ == epoch) ||
                (aux != nullptr && aux->inc_state != nullptr && aux->inc_state->rebase_ready &&
                 aux->inc_state->target_epoch == epoch) ||
                (ep_span >= 16u) ||
                (last_t3_hits_ >= 16u);

            if (engage_epoch) {
                flush_wave();
                if (!is_ok(wave_status)) {
                    break;
                }

                const uint32_t M = epoch_rows_;
                const uint32_t log_m = epoch_log_rows_;

                // Multi-block parallel PhiLCH16 over full M-blocks when parallel_for is enabled.
                if (parallel_for.enabled() && log_m < 16u && ep_span >= (M << 1u)) {
                    const uint64_t m_mask = static_cast<uint64_t>(M) - 1u;
                    const uint64_t full_begin = (cur_coord + m_mask) & ~m_mask;
                    const uint64_t full_end = ep_end & ~m_mask;
                    const uint64_t num_full64 =
                        (full_end > full_begin) ? ((full_end - full_begin) >> log_m) : 0u;
                    const uint64_t par_fp = checked_footprint_u64(
                        static_cast<uint32_t>(num_full64 * M), packet_bytes_);
                    const uint32_t eff_t =
                        effective_parallel_threads(parallel_for, config_, par_fp, false);
                    size_t one_dual_plane = 0u;
                    size_t one_dual_worker = 0u;
                    if (num_full64 >= 2u && eff_t >= 2u &&
                        checked_mul_size(static_cast<size_t>(M), dual_stride_, one_dual_plane) &&
                        checked_mul_size(one_dual_plane, size_t{2u}, one_dual_worker)) {
                        size_t block_payload_bytes = 0u;
                        if (!checked_mul_size(static_cast<size_t>(M), packet_bytes_,
                                              block_payload_bytes)) {
                            block_payload_bytes = std::numeric_limits<size_t>::max();
                        }
                        const size_t max_slab_workers = row_parallel_chunks(
                            eff_t, static_cast<size_t>(num_full64), block_payload_bytes,
                            effective_min_slab_bytes(config_));
                        Workspace::Scope par_dual_scope(scratch);
                        const size_t rem_aligned =
                            workspace_aligned_remaining(scratch, kWorkspaceAlignment);
                        const size_t max_by_mem =
                            (one_dual_worker > 0u) ? (rem_aligned / one_dual_worker) : size_t{0u};
                        const size_t num_workers = std::min<size_t>(
                            max_slab_workers,
                            std::min<size_t>(max_by_mem, size_t{128u}));
                        if (num_workers >= 2u) {
                            uint8_t* w_d0[128]{};
                            uint8_t* w_d1[128]{};
                            bool all_ok = true;
                            for (size_t w = 0u; w < num_workers; ++w) {
                                w_d0[w] = static_cast<uint8_t*>(
                                    scratch.alloc_bytes(one_dual_plane, kWorkspaceAlignment));
                                w_d1[w] = static_cast<uint8_t*>(
                                    scratch.alloc_bytes(one_dual_plane, kWorkspaceAlignment));
                                if (!w_d0[w] || !w_d1[w]) {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if (all_ok) {
                                const uint32_t head_n =
                                    static_cast<uint32_t>(full_begin - cur_coord);
                                if (head_n > 0u) {
                                    if (!emit_via_dfs_leaves(epoch, cur_coord, full_begin,
                                                             out_cursor)) {
                                        ensure_epoch_dual_(epoch, parallel_for);
                                        emit_small_epoch_range(cur_coord, full_begin, out_cursor,
                                                               w_d0[0], w_d1[0]);
                                    }
                                }

                                // Astra P0-4: unconditionally ensure canonical unexpanded
                                // epoch_dual_ BEFORE parallel full-M workers read it!
                                ensure_epoch_dual_(epoch, parallel_for);

                                const size_t num_full = static_cast<size_t>(num_full64);
                                const uint32_t base_lblk =
                                    (static_cast<uint32_t>(full_begin) & 0xFFFFu) >> log_m;
                                const uint32_t full_out_base = out_cursor + head_n;
                                const ConstPlaneSlab src_slab =
                                    make_const_slab2(epoch_dual_[0], epoch_dual_[1], dual_stride_);
                                const size_t b_q = num_full / num_workers;
                                const size_t b_r = num_full % num_workers;
                                parallel_for.run(
                                    size_t{0u}, num_workers,
                                    [&](size_t wb_i, size_t we_i) noexcept {
                                        for (size_t slot = wb_i; slot < we_i; ++slot) {
                                            const size_t fb =
                                                slot * b_q + std::min<size_t>(slot, b_r);
                                            const size_t fe =
                                                (slot + 1u) * b_q +
                                                std::min<size_t>(slot + 1u, b_r);
                                            const PlaneSlab dst_slab =
                                                make_slab2(w_d0[slot], w_d1[slot], dual_stride_);
                                            for (size_t bi = fb; bi < fe; ++bi) {
                                                const uint32_t lblk =
                                                    base_lblk + static_cast<uint32_t>(bi);
                                                const uint16_t shift16 = omega16(
                                                    static_cast<uint16_t>(lblk << log_m));
                                                kt.fft_subcoset_gf16(dst_slab, src_slab, log_m,
                                                                     log_m, 0u, shift16, 0u,
                                                                     dual_wb);
                                                pack_dual_rows(
                                                    w_d0[slot], w_d1[slot], 0u, M,
                                                    full_out_base +
                                                        static_cast<uint32_t>(bi) * M,
                                                    ParallelForFn{});
                                            }
                                        }
                                    });

                                const uint32_t tail_n =
                                    static_cast<uint32_t>(ep_end - full_end);
                                if (tail_n > 0u) {
                                    const uint32_t tail_out =
                                        full_out_base + static_cast<uint32_t>(num_full) * M;
                                    if (!emit_via_dfs_leaves(epoch, full_end, ep_end, tail_out)) {
                                        emit_small_epoch_range(full_end, ep_end, tail_out,
                                                               w_d0[0], w_d1[0]);
                                    }
                                }
                                handled = true;
                            }
                        }
                    }
                }

                if (!handled) {
                    if (emit_via_dfs_leaves(epoch, cur_coord, ep_end, out_cursor)) {
                        handled = true;
                    } else {
                        Workspace::Scope small_scope(scratch);
                        size_t one_dual_plane = 0u;
                        if (checked_mul_size(static_cast<size_t>(M), dual_stride_,
                                             one_dual_plane)) {
                            uint8_t* wd0 = static_cast<uint8_t*>(
                                scratch.alloc_bytes(one_dual_plane, kWorkspaceAlignment));
                            uint8_t* wd1 = static_cast<uint8_t*>(
                                scratch.alloc_bytes(one_dual_plane, kWorkspaceAlignment));
                            if (wd0 != nullptr && wd1 != nullptr) {
                                ensure_epoch_dual_(epoch, parallel_for);
                                emit_small_epoch_range(cur_coord, ep_end, out_cursor, wd0, wd1);
                                handled = true;
                            }
                        }
                    }
                }
            }
        } else if (epoch == 0u && log_t_ >= 9u && epoch_dual_[0] != nullptr &&
                   ep_span < domain_t_) {
            // Path B: Tier-2 Persistent Pair6 DFS (Full on dfs_dual_, NoDfs on borrowed epoch_dual_)
            const uint32_t first_c32 = static_cast<uint32_t>(cur_coord);
            const uint32_t first_lblk = (first_c32 & 0xFFFFu) >> epoch_log_rows_;
            const bool dfs_warm_hit =
                (active_dfs_buf_for_epoch(dfs_dual_, epoch_dual_, log_t_, 0u) != nullptr &&
                 dfs_valid_ && dfs_epoch_ == 0u && dfs_local_blk_ == first_lblk);
            if (ep_span >= 16u || dfs_warm_hit) {
                flush_wave();
                if (!is_ok(wave_status)) {
                    break;
                }
                if (emit_via_dfs_leaves(0u, cur_coord, ep_end, out_cursor)) {
                    handled = true;
                }
            }
        }

        // Path C: Standard sub-coset planner wave
        if (!handled) {
            uint64_t p = cur_coord;
            uint32_t o = out_cursor;
            while (p < ep_end && is_ok(wave_status)) {
                const uint32_t blk = static_cast<uint32_t>(p >> log_t_);
                const uint32_t lo = static_cast<uint32_t>(p & (domain_t_ - 1u));
                const uint64_t rem_in_blk = static_cast<uint64_t>(domain_t_ - lo);
                const uint64_t rem_ep = ep_end - p;
                const uint32_t span = static_cast<uint32_t>(
                    (rem_ep < rem_in_blk) ? rem_ep : rem_in_blk);
                const uint32_t hi = lo + span;

                plan_block_interval(blk, domain_t_, log_t_, lo, hi, o,
                                    allow_full_block, push_task);

                p += span;
                o += span;
            }
        }

        cur_coord = ep_end;
        out_cursor += ep_span;
    }

    flush_wave();
    if (!is_ok(wave_status)) {
        return wave_status;
    }

    active_tier_ = max_tier(active_tier_, req_tier);
    emitted_repairs_ += count;
    return Status::Ok;
}

Status FountainEncoder::emit_repair_batch(uint32_t start_repair_idx,
                                          uint32_t count,
                                          uint8_t* const* out_ptrs,
                                          Workspace& scratch,
                                          ParallelForFn parallel_for) const noexcept {
    if (!initialized_ || !finalized_) {
        return Status::InvalidArgument;
    }
    if (count == 0u) {
        return Status::Ok;
    }
    if (out_ptrs == nullptr) {
        return Status::InvalidArgument;
    }
    const uint32_t max_r = max_repair_count(k_);
    if (start_repair_idx >= max_r || count > max_r - start_repair_idx) {
        return Status::CapacityExceeded;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
    }

    // Constant polynomial (K == 1, T == 1): exact direct pack, zero scratch needed.
    if (log_t_ == 0u) {
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t pkt_id = static_cast<uint32_t>(
                static_cast<uint64_t>(k_) + start_repair_idx + i);
            const size_t wire_len = packet_wire_bytes(packet_bytes_, k_, pkt_id);
            fountain_pack_from_planes(plane_[0], plane_[1], plane_[2], plane_[3],
                                      packet_bytes_, wire_len, out_ptrs[i]);
        }
        return Status::Ok;
    }

    size_t full_blk_bytes = 0u;
    size_t half_blk_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(domain_t_), row_stride_, full_blk_bytes) ||
        !checked_mul_size(full_blk_bytes, size_t{4u}, full_blk_bytes) ||
        !checked_mul_size(static_cast<size_t>(domain_t_ >> 1u), row_stride_, half_blk_bytes) ||
        !checked_mul_size(half_blk_bytes, size_t{4u}, half_blk_bytes)) {
        return Status::InvalidSize;
    }

    const size_t w_tile = minimal_emit_tile_bytes(domain_t_, row_stride_);
    size_t full_tile_bytes = 0u;
    size_t half_tile_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(domain_t_), w_tile, full_tile_bytes) ||
        !checked_mul_size(full_tile_bytes, size_t{4u}, full_tile_bytes) ||
        !checked_mul_size(static_cast<size_t>(domain_t_ >> 1u), w_tile, half_tile_bytes) ||
        !checked_mul_size(half_tile_bytes, size_t{4u}, half_tile_bytes)) {
        return Status::InvalidSize;
    }

    // Always prefer compact column-tiled waves when w_tile < row_stride_, independent of
    // cache_policy(), so required_const_emit_scratch_bytes(K, S, max_threads) unconditionally
    // suffices even on Full/NoDfs encoders. Preflight BEFORE writing any output!
    const size_t avail_aligned = workspace_aligned_remaining(scratch, kWorkspaceAlignment);
    const bool use_tiled_wave = (w_tile < row_stride_);
    const size_t min_wave_scratch = use_tiled_wave ? half_tile_bytes : half_blk_bytes;
    if (avail_aligned < min_wave_scratch) {
        return Status::WorkspaceTooSmall;
    }
    const size_t req_full_bytes = use_tiled_wave ? full_tile_bytes : full_blk_bytes;
    const bool allow_full_block = (avail_aligned >= req_full_bytes);

    const KernelTable& kt = get_kernels();
    const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};

    constexpr size_t kMaxWaveTasks = 256u;
    CosetTask wave[kMaxWaveTasks];
    size_t wave_count = 0u;
    Status wave_status = Status::Ok;

    auto flush_wave = [&]() noexcept {
        flush_coset_wave_stateless(kt, config_, src_p, domain_t_, log_t_, packet_bytes_,
                                   plane_bytes_, row_stride_, wb, base_tier_, w_tile,
                                   use_tiled_wave, out_ptrs, scratch, parallel_for,
                                   wave, wave_count, wave_status);
    };

    auto push_task = [&](const CosetTask& task) noexcept {
        if (!is_ok(wave_status)) {
            return;
        }
        wave[wave_count++] = task;
        if (wave_count == kMaxWaveTasks) {
            flush_wave();
        }
    };

    const uint64_t first_coord64 = static_cast<uint64_t>(domain_t_) + start_repair_idx;
    const uint64_t end_coord64 = first_coord64 + count;
    uint64_t p = first_coord64;
    uint32_t o = 0u;
    while (p < end_coord64 && is_ok(wave_status)) {
        const uint32_t blk = static_cast<uint32_t>(p >> log_t_);
        const uint32_t lo = static_cast<uint32_t>(p & (domain_t_ - 1u));
        const uint64_t rem_in_blk = static_cast<uint64_t>(domain_t_ - lo);
        const uint64_t rem_all = end_coord64 - p;
        const uint32_t span = static_cast<uint32_t>(
            (rem_all < rem_in_blk) ? rem_all : rem_in_blk);
        const uint32_t hi = lo + span;

        plan_block_interval(blk, domain_t_, log_t_, lo, hi, o, allow_full_block, push_task);

        p += span;
        o += span;
    }

    flush_wave();
    return wave_status;
}

Status FountainEncoder::emit_repair_set_impl_(const uint32_t* repair_indices,
                                              uint32_t count,
                                              uint8_t* const* out_ptrs,
                                              Workspace& scratch,
                                              ParallelForFn parallel_for,
                                              Tier* out_req_tier) const noexcept {
    if (!initialized_ || !finalized_) {
        return Status::InvalidArgument;
    }
    if (count == 0u) {
        return Status::Ok;
    }
    if (repair_indices == nullptr || out_ptrs == nullptr) {
        return Status::InvalidArgument;
    }

    const uint32_t max_r = max_repair_count(k_);
    uint32_t max_coord = 0u;
    bool is_nondecreasing = true;
    bool has_duplicates = false;
    uint32_t prev_ridx = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
        const uint32_t ridx = repair_indices[i];
        if (ridx >= max_r) {
            return Status::CapacityExceeded;
        }
        if (i > 0u) {
            if (ridx < prev_ridx) {
                is_nondecreasing = false;
            } else if (ridx == prev_ridx) {
                has_duplicates = true;
            }
        }
        prev_ridx = ridx;
        const uint32_t coord = static_cast<uint32_t>(
            static_cast<uint64_t>(domain_t_) + ridx);
        if (coord > max_coord) {
            max_coord = coord;
        }
    }

    const Tier req_tier = tier_for_coord(max_coord);

    // Constant polynomial (K == 1, T == 1).
    if (log_t_ == 0u) {
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t pkt_id = static_cast<uint32_t>(
                static_cast<uint64_t>(k_) + repair_indices[i]);
            const size_t wire_len = packet_wire_bytes(packet_bytes_, k_, pkt_id);
            fountain_pack_from_planes(plane_[0], plane_[1], plane_[2], plane_[3],
                                      packet_bytes_, wire_len, out_ptrs[i]);
        }
        if (out_req_tier != nullptr) {
            *out_req_tier = req_tier;
        }
        return Status::Ok;
    }

    Workspace::Scope scope(scratch);

    EmitSetReqItem* const items = scratch.alloc<EmitSetReqItem>(count);
    uint32_t* const unique_offs = scratch.alloc<uint32_t>(count);
    uint32_t* const uniq_first_out = scratch.alloc<uint32_t>(count);
    uint32_t* const item_to_uniq = scratch.alloc<uint32_t>(count);
    EmitSetBlockGroup* const groups = scratch.alloc<EmitSetBlockGroup>(count);
    if (!items || !unique_offs || !uniq_first_out || !item_to_uniq || !groups) {
        return Status::WorkspaceTooSmall;
    }

    // Atomic mixed-tier preflight (Carbon #1240 #2 / Astra #1221 P2-5): ensure remaining
    // aligned scratch can satisfy the highest tier's compact T/2 low-scratch fallback BEFORE
    // writing any earlier Tier-8/16 chunk, preventing partial writes on WorkspaceTooSmall.
    const Tier overall_eval_tier = max_tier(base_tier_, req_tier);
    const uint32_t max_planes_overall = 4u / tier_group_count(overall_eval_tier);
    size_t min_half_overall = 0u;
    if (!checked_mul_size(static_cast<size_t>(domain_t_ >> 1u), kCacheLineBytes,
                          min_half_overall) ||
        !checked_mul_size(min_half_overall, static_cast<size_t>(max_planes_overall),
                          min_half_overall) ||
        workspace_aligned_remaining(scratch, kWorkspaceAlignment) < min_half_overall) {
        return Status::WorkspaceTooSmall;
    }

    const uint32_t mask_t = domain_t_ - 1u;
    uint32_t num_groups = 0u;
    uint32_t uniq_cursor = 0u;
    uint32_t max_blk_unique = 0u;

    if (is_nondecreasing && !has_duplicates) {
        // Strictly ascending target fastpath: skip `items[]` / `item_to_uniq[]` writes and
        // `std::sort` completely (fanout_group_duplicates short-circuits when item_end-begin==uniq).
        uint32_t idx = 0u;
        while (idx < count) {
            const uint32_t first_coord = static_cast<uint32_t>(
                static_cast<uint64_t>(domain_t_) + repair_indices[idx]);
            const uint32_t blk = first_coord >> log_t_;
            const uint32_t item_begin = idx;
            const uint32_t uniq_begin = uniq_cursor;
            uint32_t local_u = 0u;
            while (idx < count) {
                const uint32_t coord = static_cast<uint32_t>(
                    static_cast<uint64_t>(domain_t_) + repair_indices[idx]);
                if ((coord >> log_t_) != blk) {
                    break;
                }
                unique_offs[uniq_cursor] = coord & mask_t;
                uniq_first_out[uniq_cursor] = idx;
                ++uniq_cursor;
                ++local_u;
                ++idx;
            }
            groups[num_groups++] = EmitSetBlockGroup{blk, item_begin, idx, uniq_begin, local_u};
            if (local_u > max_blk_unique) {
                max_blk_unique = local_u;
            }
        }
    } else {
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t coord = static_cast<uint32_t>(
                static_cast<uint64_t>(domain_t_) + repair_indices[i]);
            items[i] = EmitSetReqItem{coord >> log_t_, coord & mask_t, i};
        }

        if (!is_nondecreasing) {
            std::sort(items, items + count,
                      [](const EmitSetReqItem& a, const EmitSetReqItem& b) noexcept {
                          if (a.blk != b.blk) return a.blk < b.blk;
                          if (a.off != b.off) return a.off < b.off;
                          return a.out_idx < b.out_idx;
                      });
        }

        uint32_t idx = 0u;
        while (idx < count) {
            const uint32_t blk = items[idx].blk;
            const uint32_t item_begin = idx;
            const uint32_t uniq_begin = uniq_cursor;
            uint32_t local_u = 0u;
            while (idx < count && items[idx].blk == blk) {
                if (local_u == 0u || items[idx].off != unique_offs[uniq_cursor - 1u]) {
                    unique_offs[uniq_cursor] = items[idx].off;
                    uniq_first_out[uniq_cursor] = items[idx].out_idx;
                    ++uniq_cursor;
                    ++local_u;
                }
                item_to_uniq[idx] = local_u - 1u;
                ++idx;
            }
            groups[num_groups++] = EmitSetBlockGroup{blk, item_begin, idx, uniq_begin, local_u};
            if (local_u > max_blk_unique) {
                max_blk_unique = local_u;
            }
        }
    }

    const KernelTable& kt = get_kernels();
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};

    auto fanout_group_duplicates = [&](const EmitSetBlockGroup& grp, Tier eval_tier) noexcept {
        if ((grp.item_end - grp.item_begin) <= grp.uniq_count) {
            return;
        }
        const size_t wire_len =
            (eval_tier == Tier::Tier8) ? packet_bytes_ : align_up(packet_bytes_, size_t{4u});
        for (uint32_t i = grp.item_begin; i < grp.item_end; ++i) {
            const uint32_t first_idx = uniq_first_out[grp.uniq_begin + item_to_uniq[i]];
            const uint32_t dst_idx = items[i].out_idx;
            if (dst_idx != first_idx && out_ptrs[dst_idx] != out_ptrs[first_idx]) {
                std::memcpy(out_ptrs[dst_idx], out_ptrs[first_idx], wire_len);
            }
        }
    };

    const uint32_t short_q = shortened_eval_log_q(k_, domain_t_, log_t_);
    const bool short_q_active = (log_t_ >= 2u) && (short_q <= log_t_ - 2u);
    auto run_group_serial = [&](const EmitSetBlockGroup& grp,
                                uint8_t* work_buf,
                                uint8_t** target_ptrs) noexcept {
        const Tier eval_tier = max_tier(base_tier_, tier_for_coord(grp.blk << log_t_));
        if (grp.uniq_count == 1u) {
            const uint32_t coord = (grp.blk << log_t_) | unique_offs[grp.uniq_begin];
            if (use_w1_eval_point_1t(kt, eval_tier, domain_t_, short_q_active, plane_bytes_,
                                     coord)) {
                eval_point_to_wire_range(kt, src_p, row_stride_, packet_bytes_, plane_bytes_,
                                         log_t_, eval_tier, coord, short_q,
                                         out_ptrs[uniq_first_out[grp.uniq_begin]], 0u,
                                         plane_bytes_);
                fanout_group_duplicates(grp, eval_tier);
                return;
            }
        }
        const uint32_t pg_count = tier_group_count(eval_tier);
        const uint32_t pl = 4u / pg_count;
        const size_t w_slab = choose_emit_slab_bytes(domain_t_, pl, row_stride_);
        for (uint32_t pg = 0u; pg < pg_count; ++pg) {
            for (size_t sb = 0u; sb < plane_bytes_; sb += w_slab) {
                emit_group_slab_direct(
                    kt, src_p, row_stride_, packet_bytes_, plane_bytes_,
                    domain_t_, log_t_, short_q, eval_tier, grp.blk,
                    unique_offs + grp.uniq_begin, uniq_first_out + grp.uniq_begin,
                    grp.uniq_count, out_ptrs, pg, sb, w_slab, work_buf, target_ptrs);
            }
        }
        fanout_group_duplicates(grp, eval_tier);
    };

    // Emit contiguous block groups [g_begin, g_end) via direct-to-wire per-block fft_targets
    // on L2-pinned compact work_slab (multi-block, per-group column-slab, serial, or T/2 fallback).
    // When `known_max_uniq != 0`, skips the extra range scan (zero-overhead full-range bypass).
    auto emit_groups_per_block = [&](uint32_t g_begin,
                                     uint32_t g_end,
                                     uint32_t known_max_uniq = 0u) noexcept -> Status {
        if (g_begin >= g_end) {
            return Status::Ok;
        }
        const uint32_t range_groups = g_end - g_begin;
        uint32_t range_max_uniq = known_max_uniq;
        if (range_max_uniq == 0u) {
            for (uint32_t g = g_begin; g < g_end; ++g) {
                if (groups[g].uniq_count > range_max_uniq) {
                    range_max_uniq = groups[g].uniq_count;
                }
            }
        }
        const size_t out_rows =
            (range_max_uniq <= 1u) ? size_t{0u} : static_cast<size_t>(range_max_uniq);
        const size_t work_rows =
            (range_max_uniq <= 1u) ? static_cast<size_t>(domain_t_ >> 1u)
                                   : static_cast<size_t>(domain_t_);

        const size_t min_par_bytes = effective_min_slab_bytes(config_);
        size_t call_max_work_bytes = 0u;
        uint32_t max_planes_in_call = 1u;
        size_t max_group_tasks = 1u;
        bool fast_path_ok = true;
        for (uint32_t g = g_begin; g < g_end; ++g) {
            const Tier gt = max_tier(base_tier_, tier_for_coord(groups[g].blk << log_t_));
            const uint32_t pl = 4u / tier_group_count(gt);
            if (pl > max_planes_in_call) {
                max_planes_in_call = pl;
            }
            const size_t w = choose_emit_slab_bytes(domain_t_, pl, row_stride_);
            size_t pl_bytes = 0u;
            size_t tot_pl = 0u;
            if (!checked_mul_size(work_rows, w, pl_bytes) ||
                !checked_mul_size(pl_bytes, static_cast<size_t>(pl), tot_pl)) {
                fast_path_ok = false;
                break;
            }
            if (tot_pl > call_max_work_bytes) {
                call_max_work_bytes = tot_pl;
            }
            const GroupParPlan par =
                compute_group_par_plan(packet_bytes_, plane_bytes_, pl, w, min_par_bytes);
            if (par.max_par_tasks > max_group_tasks) {
                max_group_tasks = par.max_par_tasks;
            }
        }

        size_t ptr_plane_bytes = 0u;
        size_t one_worker_bytes = 0u;
        size_t one_worker_padded = 0u;
        if (fast_path_ok) {
            fast_path_ok = checked_mul_size(out_rows, sizeof(uint8_t*), ptr_plane_bytes);
        }
        if (fast_path_ok) {
            const size_t aligned_ptr_plane = align_up(ptr_plane_bytes, kWorkspaceAlignment);
            fast_path_ok = (aligned_ptr_plane >= ptr_plane_bytes) &&
                           checked_add_size(call_max_work_bytes, aligned_ptr_plane, one_worker_bytes) &&
                           checked_add_size(one_worker_bytes, kWorkspaceAlignment * 4u,
                                            one_worker_padded);
        }

        const size_t rem = scratch.remaining();

        // Fastpath: direct-to-wire output-pruned `fft_targets` on L2-pinned compact `work_slab`
        // (zero `out_p`, zero `pack_group_items`, multi-block OR per-group column-slab parallel).
        if (fast_path_ok && rem >= one_worker_padded) {
            const uint64_t blk_payload = checked_footprint_u64(domain_t_, packet_bytes_);
            const uint64_t group_payload =
                (blk_payload > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(range_groups))
                    ? std::numeric_limits<uint64_t>::max()
                    : (blk_payload * static_cast<uint64_t>(range_groups));
            const uint32_t range_items = groups[g_end - 1u].item_end - groups[g_begin].item_begin;
            const uint64_t out_payload = checked_footprint_u64(range_items, packet_bytes_);
            const uint64_t total_footprint = std::max(group_payload, out_payload);
            const uint32_t eff_threads =
                effective_parallel_threads(parallel_for, config_, total_footprint, false);
            const thresholds::ParallelPlan plan =
                thresholds::choose_parallel_plan(domain_t_, packet_bytes_,
                                                 std::max<uint32_t>(1u, eff_threads));

            const Tier range_max_tier =
                max_tier(base_tier_, tier_for_coord(groups[g_end - 1u].blk << log_t_));
            const uint32_t min_groups = tier_group_count(range_max_tier);
            const uint32_t max_pl = 4u / min_groups;
            const size_t min_w_slab = choose_emit_slab_bytes(domain_t_, max_pl, row_stride_);
            const size_t slab_parallelism =
                compute_group_par_plan(packet_bytes_, plane_bytes_, max_pl, min_w_slab,
                                       min_par_bytes)
                    .max_par_tasks;
            const bool prefer_block_parallel =
                (plan.mode == thresholds::ParallelPartitionMode::QuarterPlaneCosetBlock) ||
                (slab_parallelism < static_cast<size_t>(eff_threads));

            const size_t max_by_mem =
                (one_worker_padded > 0u) ? (rem / one_worker_padded) : size_t{0u};

            // 1a. Multi-block parallel (small/MTU S across multiple repair blocks).
            // Enforce config_.parallel_min_slab_bytes across whole-block workers too:
            // each worker receives >= min_blocks_per_worker blocks so its wire-byte span per
            // row is >= min_par_bytes (combining small blocks or running serially otherwise).
            const Tier range_min_tier =
                max_tier(base_tier_, tier_for_coord(groups[g_begin].blk << log_t_));
            const size_t min_blk_row_bytes =
                (range_min_tier == Tier::Tier8) ? packet_bytes_
                                                : (size_t{4u} * plane_bytes_);
            const size_t min_blocks_per_worker =
                (min_blk_row_bytes >= min_par_bytes)
                    ? size_t{1u}
                    : ceil_div_size(min_par_bytes, min_blk_row_bytes);
            const size_t max_block_workers =
                static_cast<size_t>(range_groups) / min_blocks_per_worker;
            if (eff_threads >= 2u && max_block_workers >= 2u && prefer_block_parallel &&
                max_by_mem >= 2u) {
                Workspace::Scope par_scope(scratch);
                const size_t num_workers = std::min<size_t>(
                    std::min<size_t>(max_block_workers, static_cast<size_t>(eff_threads)),
                    std::min<size_t>(max_by_mem, size_t{128u}));

                if (num_workers >= 2u) {
                    uint8_t* work_arr[128]{};
                    uint8_t** ptr_arr[128]{};
                    ScopedZeroPtrTable zero_ptrs(ptr_arr, num_workers, out_rows);
                    bool all_ok = true;
                    for (size_t w = 0u; w < num_workers; ++w) {
                        work_arr[w] = static_cast<uint8_t*>(
                            scratch.alloc_bytes(call_max_work_bytes, kWorkspaceAlignment));
                        if (!work_arr[w]) {
                            all_ok = false;
                            break;
                        }
                        if (out_rows > 0u) {
                            ptr_arr[w] = scratch.alloc<uint8_t*>(out_rows);
                            if (!ptr_arr[w]) {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if (all_ok) {
                        const size_t g_q = static_cast<size_t>(range_groups) / num_workers;
                        const size_t g_r = static_cast<size_t>(range_groups) % num_workers;
                        parallel_for.run(size_t{0u}, num_workers,
                                         [&](size_t wb_idx, size_t we_idx) noexcept {
                            for (size_t slot = wb_idx; slot < we_idx; ++slot) {
                                const size_t gb = slot * g_q + std::min<size_t>(slot, g_r);
                                const size_t ge =
                                    (slot + 1u) * g_q + std::min<size_t>(slot + 1u, g_r);
                                for (size_t g = gb; g < ge; ++g) {
                                    run_group_serial(groups[g_begin + g],
                                                     work_arr[slot], ptr_arr[slot]);
                                }
                            }
                        });
                        return Status::Ok;
                    }
                }
            }

            // 1b. Per-group L2-pinned Column-Slab parallel (large S, e.g. S=64KB 8..64T).
            if (eff_threads >= 2u && max_group_tasks >= 2u && max_by_mem >= 2u) {
                Workspace::Scope slab_scope(scratch);
                const size_t num_workers = std::min<size_t>(
                    std::min<size_t>(max_group_tasks, static_cast<size_t>(eff_threads)),
                    std::min<size_t>(max_by_mem, size_t{128u}));

                if (num_workers >= 2u) {
                    uint8_t* work_arr[128]{};
                    uint8_t** ptr_arr[128]{};
                    ScopedZeroPtrTable zero_ptrs(ptr_arr, num_workers, out_rows);
                    bool all_ok = true;
                    for (size_t w = 0u; w < num_workers; ++w) {
                        work_arr[w] = static_cast<uint8_t*>(
                            scratch.alloc_bytes(call_max_work_bytes, kWorkspaceAlignment));
                        if (!work_arr[w]) {
                            all_ok = false;
                            break;
                        }
                        if (out_rows > 0u) {
                            ptr_arr[w] = scratch.alloc<uint8_t*>(out_rows);
                            if (!ptr_arr[w]) {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if (all_ok) {
                        for (uint32_t g = g_begin; g < g_end; ++g) {
                            const EmitSetBlockGroup& grp = groups[g];
                            const Tier eval_tier =
                                max_tier(base_tier_, tier_for_coord(grp.blk << log_t_));
                            const uint32_t pg_count = tier_group_count(eval_tier);
                            const uint32_t pl = 4u / pg_count;
                            const size_t w_slab = choose_emit_slab_bytes(domain_t_, pl, row_stride_);
                            const GroupParPlan par = compute_group_par_plan(
                                packet_bytes_, plane_bytes_, pl, w_slab, min_par_bytes);
                            if (par.max_par_tasks < 2u) {
                                run_group_serial(grp, work_arr[0], ptr_arr[0]);
                                continue;
                            }
                            const size_t par_per_pg = std::min<size_t>(
                                par.max_par_per_pg,
                                ceil_div_size(num_workers, static_cast<size_t>(pg_count)));
                            const size_t total_tasks =
                                static_cast<size_t>(pg_count) * par_per_pg;
                            const size_t active_w = std::min<size_t>(num_workers, total_tasks);
                            if (active_w <= 1u) {
                                run_group_serial(grp, work_arr[0], ptr_arr[0]);
                                continue;
                            }
                            const size_t base_l = par.full_lines / par_per_pg;
                            const size_t rem_l = par.full_lines % par_per_pg;
                            const size_t t_q = total_tasks / active_w;
                            const size_t t_r = total_tasks % active_w;
                            parallel_for.run(size_t{0u}, active_w,
                                             [&](size_t wb_idx, size_t we_idx) noexcept {
                                for (size_t slot = wb_idx; slot < we_idx; ++slot) {
                                    const size_t tb = slot * t_q + std::min<size_t>(slot, t_r);
                                    const size_t te =
                                        (slot + 1u) * t_q + std::min<size_t>(slot + 1u, t_r);
                                    for (size_t t = tb; t < te; ++t) {
                                        const uint32_t pg = static_cast<uint32_t>(t / par_per_pg);
                                        const size_t p = t % par_per_pg;
                                        const size_t l_beg =
                                            p * base_l + std::min<size_t>(p, rem_l);
                                        const size_t l_end =
                                            (p + 1u) * base_l + std::min<size_t>(p + 1u, rem_l);
                                        const size_t p_beg = l_beg * kCacheLineBytes;
                                        const size_t p_end = (p + 1u == par_per_pg)
                                                                 ? plane_bytes_
                                                                 : (l_end * kCacheLineBytes);
                                        for (size_t sb = p_beg; sb < p_end; sb += w_slab) {
                                            const size_t sb_len =
                                                std::min<size_t>(w_slab, p_end - sb);
                                            emit_group_slab_direct(
                                                kt, src_p, row_stride_, packet_bytes_, plane_bytes_,
                                                domain_t_, log_t_, short_q, eval_tier, grp.blk,
                                                unique_offs + grp.uniq_begin,
                                                uniq_first_out + grp.uniq_begin,
                                                grp.uniq_count, out_ptrs, pg, sb, w_slab,
                                                work_arr[slot], ptr_arr[slot], sb_len);
                                        }
                                    }
                                }
                            });
                            fanout_group_duplicates(grp, eval_tier);
                        }
                        return Status::Ok;
                    }
                }
            }

            // 1c. Single-worker L2-pinned sequential fastpath (1T & 64T multi_stream!).
            Workspace::Scope single_scope(scratch);
            uint8_t* const work_buf = static_cast<uint8_t*>(
                scratch.alloc_bytes(call_max_work_bytes, kWorkspaceAlignment));
            if (!work_buf) {
                return Status::WorkspaceTooSmall;
            }
            uint8_t** target_ptrs = nullptr;
            if (out_rows > 0u) {
                target_ptrs = scratch.alloc<uint8_t*>(out_rows);
                if (!target_ptrs) {
                    return Status::WorkspaceTooSmall;
                }
            }
            ScopedZeroPtrSlice zero_target_ptrs(target_ptrs, out_rows);
            for (uint32_t g = g_begin; g < g_end; ++g) {
                run_group_serial(groups[g], work_buf, target_ptrs);
            }
            return Status::Ok;
        }

        // Low-scratch fallback (compact T/2-row point-by-point w^1 subcoset eval):
        // handles callers providing minimal scratch or 32-bit fast-path overflow cleanly.
        size_t min_half_bytes = 0u;
        const bool half_ok =
            checked_mul_size(static_cast<size_t>(domain_t_ >> 1u), kCacheLineBytes, min_half_bytes) &&
            checked_mul_size(min_half_bytes, static_cast<size_t>(max_planes_in_call), min_half_bytes);
        if (half_ok && rem >= min_half_bytes) {
            Workspace::Scope low_scope(scratch);
            const size_t half_rows = static_cast<size_t>(domain_t_ >> 1u);
            const size_t usable_rem =
                (rem > kWorkspaceAlignment) ? (rem - kWorkspaceAlignment) : rem;
            size_t max_w_fit = usable_rem / (half_rows * static_cast<size_t>(max_planes_in_call));
            max_w_fit &= ~(kCacheLineBytes - size_t{1u});
            const size_t half_w = std::max<size_t>(
                kCacheLineBytes,
                std::min<size_t>(max_w_fit, std::min<size_t>(row_stride_, size_t{512u})));
            size_t alloc_sz = 0u;
            if (!checked_mul_size(half_rows, half_w, alloc_sz) ||
                !checked_mul_size(alloc_sz, static_cast<size_t>(max_planes_in_call), alloc_sz)) {
                return Status::WorkspaceTooSmall;
            }
            uint8_t* const work_buf = static_cast<uint8_t*>(
                scratch.alloc_bytes(alloc_sz, kWorkspaceAlignment));
            if (!work_buf) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t g = g_begin; g < g_end; ++g) {
                const EmitSetBlockGroup& grp = groups[g];
                const Tier eval_tier = max_tier(base_tier_, tier_for_coord(grp.blk << log_t_));
                const uint32_t pg_count = tier_group_count(eval_tier);
                for (uint32_t u = 0u; u < grp.uniq_count; ++u) {
                    const uint32_t one_off = unique_offs[grp.uniq_begin + u];
                    const uint32_t one_first = uniq_first_out[grp.uniq_begin + u];
                    for (uint32_t pg = 0u; pg < pg_count; ++pg) {
                        for (size_t sb = 0u; sb < plane_bytes_; sb += half_w) {
                            emit_group_slab_direct(
                                kt, src_p, row_stride_, packet_bytes_, plane_bytes_,
                                domain_t_, log_t_, short_q, eval_tier, grp.blk,
                                &one_off, &one_first, 1u, out_ptrs, pg, sb, half_w,
                                work_buf, nullptr);
                        }
                    }
                }
                fanout_group_duplicates(grp, eval_tier);
            }
            return Status::Ok;
        }

        return Status::WorkspaceTooSmall;
    };

    // Fast bypass for dense / few-block calls (e.g. K=1024 5%/50%, single-coset, horizon dense):
    // zero extra overhead vs Wave 1 per-block fft_targets!
    if (domain_t_ < kMinSparseEmitDomainT || num_groups < kMinSparseEmitBlocks) {
        const Status st = emit_groups_per_block(0u, num_groups, max_blk_unique);
        if (!is_ok(st)) {
            return st;
        }
        if (out_req_tier != nullptr) {
            *out_req_tier = req_tier;
        }
        return Status::Ok;
    }

    // Transposed sparse payload evaluation for scattered multi-block Tier 2/3 chunks
    // (O(T log T + k_c log^2 k_c), strictly block-count independent: 10x-29x faster on 99% loss).
    // Returns false (rewinding scratch cleanly) if scratch cannot fit the sparse fastpath,
    // allowing seamless fallback to emit_groups_per_block(cg_begin, cg_end).
    auto try_emit_chunk_sparse = [&](Tier eval_tier,
                                     uint32_t cg_begin,
                                     uint32_t cg_end,
                                     uint32_t chunk_uniq) noexcept -> bool {
        if ((eval_tier != Tier::Tier16 && eval_tier != Tier::Tier32) ||
            chunk_uniq == 0u || chunk_uniq > domain_t_) {
            return false;
        }
        constexpr size_t kSatSentinel =
            std::numeric_limits<size_t>::max() - kWorkspaceAlignment * 16u;
        const uint32_t pg_count = tier_group_count(eval_tier);
        const uint32_t pl = 4u / pg_count;
        const uint64_t chunk_footprint =
            std::max(checked_footprint_u64(domain_t_, packet_bytes_),
                     checked_footprint_u64(chunk_uniq, packet_bytes_));
        const uint32_t eff_threads =
            effective_parallel_threads(parallel_for, config_, chunk_footprint, false);

        Workspace::Scope chunk_scope(scratch);

        uint32_t* const coords = scratch.alloc<uint32_t>(chunk_uniq);
        if (!coords) {
            return false;
        }
        uint32_t c_pos = 0u;
        for (uint32_t g = cg_begin; g < cg_end; ++g) {
            const EmitSetBlockGroup& grp = groups[g];
            const uint32_t blk_base = grp.blk << log_t_;
            for (uint32_t u = 0u; u < grp.uniq_count; ++u) {
                coords[c_pos++] = blk_base | unique_offs[grp.uniq_begin + u];
            }
        }

        // Every Tier 2/3 repair has wire length 4 * plane_bytes_, so strided direct-to-wire
        // scatter pointers stay strictly inside [0, 4 * plane_bytes_) for all S >= 1 (incl. odd S).
        uint8_t** tptrs[2] = {nullptr, nullptr};
        ScopedZeroPtrTable zero_tptrs(tptrs, static_cast<size_t>(pg_count),
                                      static_cast<size_t>(chunk_uniq));
        const uint32_t* const chunk_first_out = uniq_first_out + groups[cg_begin].uniq_begin;
        for (uint32_t pg = 0u; pg < pg_count; ++pg) {
            tptrs[pg] = scratch.alloc<uint8_t*>(chunk_uniq);
            if (!tptrs[pg]) {
                return false;
            }
            const size_t q_off = static_cast<size_t>(pg * pl) * plane_bytes_;
            for (uint32_t u = 0u; u < chunk_uniq; ++u) {
                tptrs[pg][u] = out_ptrs[chunk_first_out[u]] + q_off;
            }
        }

        poly::SparsePayloadTree<uint16_t> tree16{};
        poly::SparseEvalScales<uint16_t> scales16{};
        poly::SparsePayloadTree<uint32_t> tree32{};
        poly::SparseEvalScales<uint32_t> scales32{};
        if (eval_tier == Tier::Tier16) {
            if (!poly::build_sparse_payload_tree_gf16(coords, chunk_uniq, tree16, scratch) ||
                !poly::build_sparse_eval_scales_gf16(tree16, domain_t_, scales16, scratch)) {
                return false;
            }
        } else {
            if (!poly::build_sparse_payload_tree_gf32(coords, chunk_uniq, tree32, scratch) ||
                !poly::build_sparse_eval_scales_gf32(tree32, domain_t_, scales32, scratch)) {
                return false;
            }
        }

        const size_t rem_after = scratch.remaining();
        const size_t init_w_slab = choose_sparse_emit_slab_bytes(
            domain_t_, chunk_uniq, pl, plane_bytes_, static_cast<size_t>(eff_threads));
        size_t w_slab = init_w_slab;
        size_t one_eval_bytes =
            poly::sparse_payload_eval_scratch_bytes(eval_tier, domain_t_, chunk_uniq, w_slab);
        // Shrink slab width down to 64 B if caller supplied tight scratch that still fits 64 B.
        while (w_slab > kCacheLineBytes &&
               (one_eval_bytes == 0u || one_eval_bytes >= kSatSentinel ||
                rem_after < one_eval_bytes)) {
            w_slab -= kCacheLineBytes;
            one_eval_bytes =
                poly::sparse_payload_eval_scratch_bytes(eval_tier, domain_t_, chunk_uniq, w_slab);
        }
        if (one_eval_bytes == 0u || one_eval_bytes >= kSatSentinel || rem_after < one_eval_bytes) {
            return false;
        }
        const size_t aligned_eval_bytes = align_up(one_eval_bytes, kWorkspaceAlignment);
        if (aligned_eval_bytes < one_eval_bytes) {
            return false;
        }

        // Explicit Workspace::Scope per inner slab guarantees scratch rewind between slabs
        // without relying on any evaluator rewind postcondition.
        auto run_one_slab = [&](uint32_t pg,
                                size_t sb,
                                size_t sb_end,
                                Workspace& eval_ws) noexcept -> bool {
            Workspace::Scope slab_scope(eval_ws);
            if (eval_tier == Tier::Tier16) {
                const uint32_t q0 = pg * 2u;
                const ConstPlaneSlab in_slab =
                    make_const_slab2(src_p[q0], src_p[q0 + 1u], row_stride_);
                const PlaneRows out_rows = make_plane_rows_strided(tptrs[pg], plane_bytes_);
                return poly::eval_sparse_payload_slab_gf16(
                    tree16, scales16, in_slab, false, out_rows, sb, sb_end, eval_ws, &kt);
            }
            const ConstPlaneSlab in_slab =
                make_const_slab4(src_p[0], src_p[1], src_p[2], src_p[3], row_stride_);
            const PlaneRows out_rows = make_plane_rows_strided(tptrs[0], plane_bytes_);
            return poly::eval_sparse_payload_slab_gf32(
                tree32, scales32, in_slab, false, out_rows, sb, sb_end, eval_ws, &kt);
        };

        // Respect config_.parallel_min_slab_bytes when partitioning plane groups across workers:
        // compute partition count from pre-shrink `init_w_slab` so task count never exceeds the
        // estimator's initial-width cap even after tight-scratch shrinking, while stepping inner
        // slab evaluations by the (possibly reduced) `w_slab`.
        const size_t min_par_bytes = effective_min_slab_bytes(config_);
        const GroupParPlan par =
            compute_group_par_plan(packet_bytes_, plane_bytes_, pl, init_w_slab, min_par_bytes);
        const size_t max_by_mem = rem_after / aligned_eval_bytes;

        if (eff_threads >= 2u && par.max_par_tasks >= 2u && max_by_mem >= 2u) {
            Workspace::Scope par_scope(scratch);
            const size_t avail_w = std::min<size_t>(
                static_cast<size_t>(eff_threads), std::min<size_t>(max_by_mem, size_t{128u}));
            const size_t par_per_pg = std::min<size_t>(
                par.max_par_per_pg, ceil_div_size(avail_w, static_cast<size_t>(pg_count)));
            const size_t total_par_tasks = static_cast<size_t>(pg_count) * par_per_pg;
            const size_t active_w = std::min<size_t>(total_par_tasks, avail_w);
            if (active_w >= 2u) {
                void* worker_bufs[128]{};
                bool all_ok = true;
                for (size_t w = 0u; w < active_w; ++w) {
                    worker_bufs[w] = scratch.alloc_bytes(one_eval_bytes, kWorkspaceAlignment);
                    if (!worker_bufs[w]) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    std::atomic<bool> any_fail{false};
                    const size_t base_l = par.full_lines / par_per_pg;
                    const size_t rem_l = par.full_lines % par_per_pg;
                    const size_t t_q = total_par_tasks / active_w;
                    const size_t t_r = total_par_tasks % active_w;
                    parallel_for.run(size_t{0u}, active_w,
                                     [&](size_t wb_idx, size_t we_idx) noexcept {
                        for (size_t slot = wb_idx; slot < we_idx; ++slot) {
                            Workspace w_ws =
                                Workspace::from_external(worker_bufs[slot], one_eval_bytes);
                            const size_t tb = slot * t_q + std::min<size_t>(slot, t_r);
                            const size_t te =
                                (slot + 1u) * t_q + std::min<size_t>(slot + 1u, t_r);
                            for (size_t t = tb; t < te; ++t) {
                                const uint32_t pg = static_cast<uint32_t>(t / par_per_pg);
                                const size_t p = t % par_per_pg;
                                const size_t l_beg = p * base_l + std::min<size_t>(p, rem_l);
                                const size_t l_end =
                                    (p + 1u) * base_l + std::min<size_t>(p + 1u, rem_l);
                                const size_t p_beg = l_beg * kCacheLineBytes;
                                const size_t p_end = (p + 1u == par_per_pg)
                                                         ? plane_bytes_
                                                         : (l_end * kCacheLineBytes);
                                for (size_t sb = p_beg; sb < p_end; sb += w_slab) {
                                    const size_t sb_end = std::min<size_t>(p_end, sb + w_slab);
                                    if (!run_one_slab(pg, sb, sb_end, w_ws)) {
                                        any_fail.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                }
                            }
                        }
                    });
                    if (any_fail.load(std::memory_order_relaxed)) {
                        return false;
                    }
                    for (uint32_t g = cg_begin; g < cg_end; ++g) {
                        fanout_group_duplicates(groups[g], eval_tier);
                    }
                    return true;
                }
            }
        }

        for (uint32_t pg = 0u; pg < pg_count; ++pg) {
            for (size_t sb = 0u; sb < plane_bytes_; sb += w_slab) {
                const size_t sb_end = std::min<size_t>(plane_bytes_, sb + w_slab);
                if (!run_one_slab(pg, sb, sb_end, scratch)) {
                    return false;
                }
            }
        }
        for (uint32_t g = cg_begin; g < cg_end; ++g) {
            fanout_group_duplicates(groups[g], eval_tier);
        }
        return true;
    };

    // Locate sorted tier boundaries:
    //   [0, t8_end):           Tier 8 (odd-S wire length S, always emitted per-block)
    //   [t8_end, t16_end):     Tier 16 (wire length 4*L)
    //   [t16_end, num_groups): Tier 32 (wire length 4*L)
    uint32_t t8_end = 0u;
    while (t8_end < num_groups &&
           max_tier(base_tier_, tier_for_coord(groups[t8_end].blk << log_t_)) == Tier::Tier8) {
        ++t8_end;
    }
    uint32_t t16_end = t8_end;
    while (t16_end < num_groups &&
           max_tier(base_tier_, tier_for_coord(groups[t16_end].blk << log_t_)) == Tier::Tier16) {
        ++t16_end;
    }

    // Form the next non-Tier8 chunk [out_beg, out_end) with sum(uniq_count) <= domain_t_ and
    // choose its evaluation tier per chunk:
    //   - Pure-Tier16 chunks stay Tier 16 (2x faster GF16 arithmetic & 2 parallel plane groups).
    //   - Pure-Tier32 chunks stay Tier 32.
    //   - Only a chunk actually spanning the Tier16/Tier32 boundary considers Tier 32 promotion
    //     (Theorem 1.1: GF16 subset GF32, identical 4*L wire size); if it has >= 16 Tier-16
    //     blocks and < 16 Tier-32 blocks, split at t16_end so Tier-16 stays in GF16.
    auto next_non_t8_chunk = [&](uint32_t& cg,
                                 uint32_t& out_beg,
                                 uint32_t& out_end,
                                 uint32_t& out_uniq,
                                 Tier& out_tier) noexcept {
        out_beg = cg;
        uint32_t cu = 0u;
        while (cg < num_groups && (cu == 0u || cu + groups[cg].uniq_count <= domain_t_)) {
            cu += groups[cg].uniq_count;
            ++cg;
        }
        if (out_beg < t16_end && cg > t16_end) {
            const uint32_t t16_part = t16_end - out_beg;
            const uint32_t t32_part = cg - t16_end;
            if (t16_part >= kMinSparseEmitBlocks && t32_part < kMinSparseEmitBlocks) {
                uint32_t cu16 = 0u;
                for (uint32_t g = out_beg; g < t16_end; ++g) {
                    cu16 += groups[g].uniq_count;
                }
                cg = t16_end;
                out_end = t16_end;
                out_uniq = cu16;
                out_tier = Tier::Tier16;
                return;
            }
        }
        out_end = cg;
        out_uniq = cu;
        out_tier = (out_end <= t16_end) ? Tier::Tier16 : Tier::Tier32;
    };

    bool any_sparse_chunk = false;
    {
        uint32_t cg = t8_end;
        while (cg < num_groups) {
            uint32_t cg_beg = 0u, cg_end = 0u, cu = 0u;
            Tier chunk_tier = Tier::Tier16;
            next_non_t8_chunk(cg, cg_beg, cg_end, cu, chunk_tier);
            if (should_use_sparse_emit(chunk_tier, domain_t_, log_t_, groups, cg_beg, cg_end)) {
                any_sparse_chunk = true;
                break;
            }
        }
    }

    if (!any_sparse_chunk) {
        const Status st = emit_groups_per_block(0u, num_groups, max_blk_unique);
        if (!is_ok(st)) {
            return st;
        }
        if (out_req_tier != nullptr) {
            *out_req_tier = req_tier;
        }
        return Status::Ok;
    }

    if (t8_end > 0u) {
        const Status st = emit_groups_per_block(0u, t8_end);
        if (!is_ok(st)) {
            return st;
        }
    }

    uint32_t cg = t8_end;
    while (cg < num_groups) {
        uint32_t cg_beg = 0u, cg_end = 0u, cu = 0u;
        Tier chunk_tier = Tier::Tier16;
        next_non_t8_chunk(cg, cg_beg, cg_end, cu, chunk_tier);
        if (should_use_sparse_emit(chunk_tier, domain_t_, log_t_, groups, cg_beg, cg_end) &&
            try_emit_chunk_sparse(chunk_tier, cg_beg, cg_end, cu)) {
            continue;
        }
        const Status st = emit_groups_per_block(cg_beg, cg_end);
        if (!is_ok(st)) {
            return st;
        }
    }

    if (out_req_tier != nullptr) {
        *out_req_tier = req_tier;
    }
    return Status::Ok;
}

Status FountainEncoder::emit_repair_set(const uint32_t* repair_indices,
                                        uint32_t count,
                                        uint8_t* const* out_ptrs,
                                        Workspace& scratch,
                                        ParallelForFn parallel_for) const noexcept {
    return emit_repair_set_impl_(repair_indices, count, out_ptrs, scratch, parallel_for, nullptr);
}

Status FountainEncoder::emit_repair_set(const uint32_t* repair_indices,
                                        uint32_t count,
                                        uint8_t* const* out_ptrs,
                                        Workspace& scratch,
                                        ParallelForFn parallel_for) noexcept {
    Tier req_tier = Tier::Tier8;
    const Status st =
        emit_repair_set_impl_(repair_indices, count, out_ptrs, scratch, parallel_for, &req_tier);
    if (is_ok(st) && count != 0u) {
        active_tier_ = max_tier(active_tier_, req_tier);
        emitted_repairs_ += count;
    }
    return st;
}

// ============================================================================
// Wave D F2-A: Opt-In Caller-Allocated FountainRandomRepairIndex
//   Subfield-image compressed / low-degree hybrid rational Hermite jet index
//   for O(sqrt(T))-probe arbitrary Tier-3 random repair emission.
// ============================================================================

namespace detail {

struct FountainRandomRepairIndexState {
    uint32_t k = 0u;
    uint32_t domain_t = 0u;
    uint32_t log_t = 0u;
    size_t packet_bytes = 0u;
    size_t plane_bytes = 0u;
    size_t simd_bytes = 0u;
    size_t src_row_stride = 0u;
    size_t jet_plane_stride = 0u;
    size_t jet_row_bytes = 0u;

    Tier base_tier = Tier::Tier8;
    FountainConfig enc_config{};
    RandomRepairIndexMode mode = RandomRepairIndexMode::Balanced;
    bool use_direct_fallback = false;

    const uint8_t* src_plane[4] = {nullptr, nullptr, nullptr, nullptr};
    const uint8_t* ws_begin = nullptr;
    size_t ws_bytes = 0u;
    const void* enc_guard_ptr[15]{};
    size_t enc_guard_len[15]{};
    uint32_t num_enc_guards = 0u;

    // Indexed rational Hermite jet metadata (valid when !use_direct_fallback):
    uint32_t log_m = 0u;
    uint32_t log_n = 0u;
    uint32_t m = 0u;
    uint32_t n = 0u;
    uint32_t b = 0u;
    uint32_t ord_finite = 0u;
    uint32_t ord_total = 0u;
    uint32_t full_D = 0u;
    uint32_t D = 0u;
    uint32_t u_mul = 0u;
    uint32_t v_mul = 0u;
    uint32_t r_max = 0u;
    uint32_t total_jet_probes = 0u;
    uint32_t total_jet_rows = 0u;
    uint32_t num_residual = 0u;

    uint8_t r_a[256]{};
    uint8_t t_a[256]{};
    uint32_t ai_row_offset[256]{};
    uint8_t img_to_idx[256]{};
    uint8_t W_a[256][6]{};
    uint8_t P_b[6]{};

    uint8_t* jets_data = nullptr;
};

static_assert(std::is_trivially_destructible_v<FountainRandomRepairIndexState> &&
                  std::is_nothrow_default_constructible_v<FountainRandomRepairIndexState>,
              "FountainRandomRepairIndexState must be trivially destructible for Workspace::alloc");

}  // namespace detail

namespace {

[[nodiscard]] inline bool valid_random_repair_index_mode(RandomRepairIndexMode mode) noexcept {
    return static_cast<uint8_t>(mode) <= static_cast<uint8_t>(RandomRepairIndexMode::Compact);
}

struct F2APlan {
    uint32_t k = 0u;
    uint32_t domain_t = 0u;
    uint32_t log_t = 0u;
    size_t packet_bytes = 0u;
    size_t plane_bytes = 0u;
    size_t simd_bytes = 0u;
    size_t src_row_stride = 0u;
    size_t jet_plane_stride = 0u;
    size_t jet_row_bytes = 0u;

    bool use_direct_fallback = false;
    uint32_t log_m = 0u;
    uint32_t log_n = 0u;
    uint32_t m = 0u;
    uint32_t n = 0u;
    uint32_t b = 0u;
    uint32_t ord_finite = 0u;
    uint32_t ord_total = 0u;
    uint32_t full_D = 0u;
    uint32_t D = 0u;
    uint32_t u_mul = 0u;
    uint32_t v_mul = 0u;
    uint32_t r_max = 0u;
    uint32_t total_jet_probes = 0u;
    uint32_t total_jet_rows = 0u;
    uint32_t num_residual = 0u;
    uint32_t g_n_stride = 0u;
    size_t jets_bytes = 0u;
};

[[nodiscard]] inline bool select_f2a_plan(uint32_t K,
                                          size_t S,
                                          RandomRepairIndexMode mode,
                                          F2APlan& out,
                                          bool* out_overflow = nullptr) noexcept {
    out = F2APlan{};
    if (out_overflow != nullptr) {
        *out_overflow = false;
    }
    if (K == 0u || K > FountainRandomRepairIndex::kMaxK || S == 0u ||
        !valid_random_repair_index_mode(mode)) {
        return false;
    }
    if (S > (std::numeric_limits<size_t>::max() - kCacheLineBytes)) {
        if (out_overflow != nullptr) {
            *out_overflow = true;
        }
        return false;
    }

    const uint32_t T = next_pow2(K);
    const uint32_t log_t = ceil_log2(K);
    const size_t L = quarter_plane_bytes(S);
    const size_t L_simd = quarter_plane_stride(S);
    const size_t src_stride = fountain_plane_row_stride(S);
    if (L == 0u || L_simd == 0u || src_stride == 0u) {
        if (out_overflow != nullptr) {
            *out_overflow = true;
        }
        return false;
    }

    // Align per-plane stride to 16 B so 4*jet_plane_stride is always a 64 B cache-line multiple
    // with zero wasted padding for MTU S=1408 (L=352 -> 4*352 = 1408 = 22*64 B!).
    const size_t jet_ps = align_up(L, size_t{16u});
    size_t jet_rb = 0u;
    if (jet_ps < L || !checked_mul_size(jet_ps, size_t{4u}, jet_rb)) {
        if (out_overflow != nullptr) {
            *out_overflow = true;
        }
        return false;
    }

    out.k = K;
    out.domain_t = T;
    out.log_t = log_t;
    out.packet_bytes = S;
    out.plane_bytes = L;
    out.simd_bytes = L_simd;
    out.src_row_stride = src_stride;
    out.jet_plane_stride = jet_ps;
    out.jet_row_bytes = jet_rb;

    // Small domains (T <= 256) and ultra-large domains (T > 65,536) delegate directly to
    // FountainEncoder's zero-scratch hybrid evaluator (tiny persistent state, 100% bit-exact).
    if (log_t <= 8u || log_t >= 17u) {
        out.use_direct_fallback = true;
        return true;
    }

    uint32_t log_m = 0u;
    uint32_t b = 0u;
    uint32_t L0_opt = 0u;

    if (mode == RandomRepairIndexMode::Balanced) {
        // Subfield-image compressed operating points (report.md §2.4):
        switch (log_t) {
            case 9u:  log_m = 6u; b = 2u; L0_opt = 0u; break;
            case 10u: log_m = 7u; b = 3u; L0_opt = 0u; break;
            case 11u: log_m = 7u; b = 2u; L0_opt = 0u; break;
            case 12u: log_m = 7u; b = 1u; L0_opt = 0u; break;
            case 13u: log_m = 8u; b = 1u; L0_opt = 0u; break;
            case 14u: log_m = 8u; b = 1u; L0_opt = 0u; break;  // 98,040 rows, <= 760 probes
            case 15u: log_m = 9u; b = 1u; L0_opt = 0u; break;
            default:  log_m = 9u; b = 1u; L0_opt = 0u; break;  // log_t == 16: 328,176 rows
        }
    } else if (mode == RandomRepairIndexMode::Fast) {
        // Near-full low-degree hybrid operating points (report.md §2.5):
        switch (log_t) {
            case 9u:  log_m = 4u; b = 0u; L0_opt = 0u; break;
            case 10u: log_m = 5u; b = 0u; L0_opt = 94u; break;
            case 11u: log_m = 5u; b = 0u; L0_opt = 0u; break;
            case 12u: log_m = 6u; b = 0u; L0_opt = 190u; break;
            case 13u: log_m = 6u; b = 0u; L0_opt = 0u; break;
            case 14u: log_m = 7u; b = 0u; L0_opt = 380u; break;  // 504 + 3 = 507 probes
            case 15u: log_m = 7u; b = 0u; L0_opt = 0u; break;
            default:  log_m = 8u; b = 0u; L0_opt = 763u; break;  // log_t == 16: 1,521 + 6 = 1,527
        }
    } else {
        // Memory-minimizing Compact operating points: strictly smaller RAM than Balanced & Fast
        // at every log_t in [9, 16] (48.8%..75.2% of Balanced), with 50.6%..100% indexed coverage:
        //   - log_t 9..13: higher subfield compression b in {2..5}, 100% indexed (0 residual),
        //     strictly maintaining n <= ord_finite = (256 >> b) and r_max <= 2.
        //   - log_t 14..16: low-degree hybrid (b=0, log_m=8, D in {256, 384, 512}, r_max <= 2),
        //     indexing 63.1% / 75.6% / 50.6% of T (strictly > 50% indexed, 0 empty tables!).
        switch (log_t) {
            case 9u:  log_m = 7u; b = 4u; L0_opt = 0u; break;    //  3,808 rows (48.8% Bal)
            case 10u: log_m = 8u; b = 5u; L0_opt = 0u; break;    //  5,760 rows (72.7% Bal)
            case 11u: log_m = 8u; b = 4u; L0_opt = 0u; break;    // 11,968 rows (74.2% Bal)
            case 12u: log_m = 8u; b = 3u; L0_opt = 0u; break;    // 24,288 rows (74.7% Bal)
            case 13u: log_m = 8u; b = 2u; L0_opt = 0u; break;    // 48,880 rows (75.2% Bal)
            case 14u: log_m = 8u; b = 0u; L0_opt = 256u; break;  // 65,792 rows (67.1% Bal, 63% idx)
            case 15u: log_m = 8u; b = 0u; L0_opt = 384u; break;  // 131,584 rows (66.9% Bal, 76% idx)
            default:  log_m = 8u; b = 0u; L0_opt = 512u; break;  // 197,376 rows (60.1% Bal, 51% idx)
        }
    }

    const uint32_t log_n = log_t - log_m;
    const uint32_t m = uint32_t{1u} << log_m;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t ord_finite = uint32_t{256u} >> b;
    const uint32_t ord_total = ord_finite + 1u;
    const uint32_t full_D = m + ((uint32_t{1u} << (b + 1u)) * (n - 1u));
    const uint32_t D = (L0_opt > 0u && L0_opt < full_D) ? L0_opt : full_D;
    const uint32_t u_mul = D / 256u;
    const uint32_t v_mul = D % 256u;
    const uint32_t r_max = u_mul + ((v_mul > 0u) ? 1u : 0u);
    if (r_max == 0u || r_max > 5u || n > ord_finite) {
        return false;
    }

    const uint32_t t_hi = ((u_mul + 1u) * (u_mul + 2u)) / 2u;
    const uint32_t t_lo = (u_mul * (u_mul + 1u)) / 2u;
    const uint32_t total_probes = v_mul * t_hi + (256u - v_mul) * t_lo;
    const uint32_t total_rows = total_probes * ord_total;

    uint32_t num_res = 0u;
    if (b == 0u && D < full_D) {
        for (uint32_t q = 0u; q < n; ++q) {
            const uint32_t q_base = q + (n - 1u);
            if (q_base >= D) {
                num_res += m;
            } else {
                const uint32_t p_start = D - q_base;
                if (p_start < m) {
                    num_res += (m - p_start);
                }
            }
        }
        if (num_res >= T) {
            return false;
        }
    }

    size_t jets_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(total_rows), jet_rb, jets_bytes)) {
        if (out_overflow != nullptr) {
            *out_overflow = true;
        }
        return false;
    }

    out.log_m = log_m;
    out.log_n = log_n;
    out.m = m;
    out.n = n;
    out.b = b;
    out.ord_finite = ord_finite;
    out.ord_total = ord_total;
    out.full_D = full_D;
    out.D = D;
    out.u_mul = u_mul;
    out.v_mul = v_mul;
    out.r_max = r_max;
    out.total_jet_probes = total_probes;
    out.total_jet_rows = total_rows;
    out.num_residual = num_res;
    out.g_n_stride = n + (((n & 7u) == 0u) ? 1u : 0u);
    out.jets_bytes = jets_bytes;
    return true;
}

// Truncated GF(2^8)[Z]/(Z^r) polynomial arithmetic (r <= 5, zero heap, baseline-pure).
inline void f2a_poly_mul_gf8(const uint8_t* a,
                             const uint8_t* b,
                             uint8_t* out,
                             uint32_t r) noexcept {
    uint8_t tmp[6]{};
    for (uint32_t i = 0u; i < r; ++i) {
        if (a[i] == 0u) {
            continue;
        }
        for (uint32_t j = 0u; i + j < r; ++j) {
            if (b[j] != 0u) {
                tmp[i + j] ^= gf8_mul(a[i], b[j]);
            }
        }
    }
    for (uint32_t i = 0u; i < r; ++i) {
        out[i] = tmp[i];
    }
}

inline void f2a_poly_inv_gf8(const uint8_t* a, uint8_t* out, uint32_t r) noexcept {
    const uint8_t inv0 = gf8_inv(a[0]);
    uint8_t res[6]{};
    res[0] = inv0;
    for (uint32_t k = 1u; k < r; ++k) {
        uint8_t s = 0u;
        for (uint32_t j = 1u; j <= k; ++j) {
            s ^= gf8_mul(a[j], res[k - j]);
        }
        res[k] = gf8_mul(s, inv0);
    }
    for (uint32_t i = 0u; i < r; ++i) {
        out[i] = res[i];
    }
}

inline void f2a_poly_pow_gf8(const uint8_t* base,
                             uint32_t exp,
                             uint8_t* out,
                             uint32_t r) noexcept {
    uint8_t res[6]{};
    uint8_t cur[6]{};
    res[0] = 1u;
    for (uint32_t i = 0u; i < r; ++i) {
        cur[i] = base[i];
    }
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            f2a_poly_mul_gf8(res, cur, res, r);
        }
        exp >>= 1u;
        if (exp > 0u) {
            f2a_poly_mul_gf8(cur, cur, cur, r);
        }
    }
    for (uint32_t i = 0u; i < r; ++i) {
        out[i] = res[i];
    }
}

// Compute exact GF(2) coefficients sigma[k][d] = [Z^d] s_k(Z) for k < 16, d < r_max (<= 5).
inline void f2a_compute_sigma_bits(uint32_t max_k,
                                   uint32_t r_max,
                                   uint8_t sigma[16][6]) noexcept {
    std::memset(sigma, 0, size_t{16u} * size_t{6u});
    if (r_max > 1u && max_k > 0u) {
        sigma[0][1] = 1u;
    }
    for (uint32_t k = 1u; k < max_k; ++k) {
        for (uint32_t d = 0u; d < r_max; ++d) {
            sigma[k][d] = sigma[k - 1u][d];
            if ((d & 1u) == 0u) {
                sigma[k][d] ^= sigma[k - 1u][d >> 1u];
            }
        }
    }
}

// Compute exact GF(2) reciprocal-infinity coefficients rho[q][j] = [W^j](W^{n-1} X_q(1/W))
// for q in [n - r_max, n), j < r_max (n <= 256, r_max <= 5).
inline void f2a_compute_inf_coeffs(uint32_t n,
                                   uint32_t log_n,
                                   uint32_t r_max,
                                   uint8_t rho_inf[256][6]) noexcept {
    std::memset(rho_inf, 0, size_t{256u} * size_t{6u});
    uint8_t sk_poly[9][257]{};
    sk_poly[0][1] = 1u;
    for (uint32_t k = 1u; k < log_n; ++k) {
        for (uint32_t d = 0u; d <= n; ++d) {
            sk_poly[k][d] = sk_poly[k - 1u][d];
            if ((d & 1u) == 0u) {
                sk_poly[k][d] ^= sk_poly[k - 1u][d >> 1u];
            }
        }
    }
    const uint32_t q_start = (n > r_max) ? (n - r_max) : 0u;
    for (uint32_t q = q_start; q < n; ++q) {
        uint8_t rev[6]{};
        const uint32_t shift = (n - 1u) - q;
        if (shift >= r_max) {
            continue;
        }
        rev[shift] = 1u;
        for (uint32_t k = 0u; k < log_n; ++k) {
            if (((q >> k) & 1u) == 0u) {
                continue;
            }
            uint8_t pk[6]{};
            const uint32_t deg_k = uint32_t{1u} << k;
            for (uint32_t e = 0u; e < r_max && e <= deg_k; ++e) {
                pk[e] = sk_poly[k][deg_k - e];
            }
            uint8_t nxt[6]{};
            for (uint32_t a = 0u; a < r_max; ++a) {
                if (rev[a] == 0u) {
                    continue;
                }
                for (uint32_t b = 0u; a + b < r_max; ++b) {
                    nxt[a + b] ^= static_cast<uint8_t>(rev[a] & pk[b]);
                }
            }
            for (uint32_t e = 0u; e < r_max; ++e) {
                rev[e] = nxt[e];
            }
        }
        for (uint32_t j = 0u; j < r_max; ++j) {
            rho_inf[q][j] = rev[j];
        }
    }
}

// Zero-multiply novel-basis 1D Hasse derivative DP in-place across `d = 0..r_lim-1`.
// `buf` holds `r_lim` contiguous blocks of `block_rows` rows (`row_bytes` each), where
// `d = 0` is pre-populated with input rows `[0..N)` and `d = 1..r_lim-1` are zeroed.
inline void f2a_hasse_dp_1d_rows(const KernelTable& kt,
                                 uint8_t* buf,
                                 uint32_t block_rows,
                                 size_t row_bytes,
                                 uint32_t log_len,
                                 uint32_t r_lim,
                                 const uint8_t sigma[16][6]) noexcept {
    if (r_lim <= 1u || log_len == 0u) {
        return;
    }
    const uint32_t N = uint32_t{1u} << log_len;
    const size_t blk_bytes = static_cast<size_t>(block_rows) * row_bytes;
    for (uint32_t k = 0u; k < log_len; ++k) {
        const uint32_t bit = uint32_t{1u} << k;
        for (uint32_t p = 0u; p < N; ++p) {
            if ((p & bit) != 0u) {
                continue;
            }
            const uint32_t p1 = p | bit;
            const size_t off0 = static_cast<size_t>(p) * row_bytes;
            const size_t off1 = static_cast<size_t>(p1) * row_bytes;
            for (uint32_t d = r_lim - 1u; d >= 1u; --d) {
                uint8_t* const dst = buf + static_cast<size_t>(d) * blk_bytes + off0;
                for (uint32_t e = 1u; e <= d; ++e) {
                    if (sigma[k][e] != 0u) {
                        const uint8_t* const src =
                            buf + static_cast<size_t>(d - e) * blk_bytes + off1;
                        kt.xor_buf(dst, src, row_bytes);
                    }
                }
            }
        }
    }
}

// Rational parametrization over GF(2^8): find A (deg <= 2), B1 (deg <= 1), gcd(A,B1) = 1,
// B1 != 0 such that y = A(z) / B1(z) in GF(2^32).
inline void f2a_rational_param(uint32_t z, uint32_t y, uint8_t A[3], uint8_t B1[2]) noexcept {
    if ((z >> 8u) == 0u) {
        A[0] = static_cast<uint8_t>(y & 0xFFu);
        A[1] = 0u;
        A[2] = 0u;
        B1[0] = 1u;
        B1[1] = 0u;
        return;
    }
    if ((z >> 16u) == 0u) {
        const uint8_t zlo = static_cast<uint8_t>(z & 0xFFu);
        const uint8_t zhi = static_cast<uint8_t>((z >> 8u) & 0xFFu);
        const uint8_t ylo = static_cast<uint8_t>(y & 0xFFu);
        const uint8_t yhi = static_cast<uint8_t>((y >> 8u) & 0xFFu);
        const uint8_t a1 = gf8_mul(yhi, gf8_inv(zhi));
        const uint8_t a0 = static_cast<uint8_t>(ylo ^ gf8_mul(a1, zlo));
        A[0] = a0;
        A[1] = a1;
        A[2] = 0u;
        B1[0] = 1u;
        B1[1] = 0u;
        return;
    }

    const uint32_t z2 = gf32_square(z);
    const uint32_t z3 = gf32_mul(z2, z);
    const uint32_t zy = gf32_mul(z, y);

    uint8_t aug[4][6]{};
    const uint32_t cols[6] = {1u, z, z2, z3, y, zy};
    for (uint32_t c = 0u; c < 6u; ++c) {
        aug[0][c] = static_cast<uint8_t>(cols[c] & 0xFFu);
        aug[1][c] = static_cast<uint8_t>((cols[c] >> 8u) & 0xFFu);
        aug[2][c] = static_cast<uint8_t>((cols[c] >> 16u) & 0xFFu);
        aug[3][c] = static_cast<uint8_t>((cols[c] >> 24u) & 0xFFu);
    }

    for (uint32_t c = 0u; c < 4u; ++c) {
        uint32_t piv = c;
        while (piv < 4u && aug[piv][c] == 0u) {
            ++piv;
        }
        if (piv >= 4u) {
            continue;
        }
        if (piv != c) {
            for (uint32_t j = c; j < 6u; ++j) {
                std::swap(aug[c][j], aug[piv][j]);
            }
        }
        const uint8_t invp = gf8_inv(aug[c][c]);
        for (uint32_t j = c; j < 6u; ++j) {
            aug[c][j] = gf8_mul(aug[c][j], invp);
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (r == c || aug[r][c] == 0u) {
                continue;
            }
            const uint8_t fac = aug[r][c];
            for (uint32_t j = c; j < 6u; ++j) {
                aug[r][j] ^= gf8_mul(fac, aug[c][j]);
            }
        }
    }

    if (aug[3][4] == 0u) {
        B1[0] = 1u;
        B1[1] = 0u;
        A[0] = aug[0][4];
        A[1] = aug[1][4];
        A[2] = aug[2][4];
    } else if (aug[3][5] == 0u) {
        B1[0] = 0u;
        B1[1] = 1u;
        A[0] = aug[0][5];
        A[1] = aug[1][5];
        A[2] = aug[2][5];
    } else {
        B1[0] = aug[3][5];
        B1[1] = aug[3][4];
        for (uint32_t k = 0u; k < 3u; ++k) {
            A[k] = static_cast<uint8_t>(gf8_mul(B1[0], aug[k][4]) ^ gf8_mul(B1[1], aug[k][5]));
        }
    }

    // Cancel any common linear factor (X + r0) so gcd(A, B1) == 1 (guarantees Aa(0) != 0 at poles).
    if (B1[1] != 0u) {
        const uint8_t r0 = gf8_mul(B1[0], gf8_inv(B1[1]));
        const uint8_t val =
            static_cast<uint8_t>(A[0] ^ gf8_mul(A[1], r0) ^ gf8_mul(A[2], gf8_mul(r0, r0)));
        if (val == 0u) {
            const uint8_t q1 = A[2];
            const uint8_t q0 = static_cast<uint8_t>(A[1] ^ gf8_mul(r0, q1));
            const uint8_t ib1 = gf8_inv(B1[1]);
            A[0] = gf8_mul(q0, ib1);
            A[1] = gf8_mul(q1, ib1);
            A[2] = 0u;
            B1[0] = 1u;
            B1[1] = 0u;
        }
    }
}

[[nodiscard]] inline Status f2a_check_range_disjoint_from_state(
    const detail::FountainRandomRepairIndexState* st,
    const void* ptr,
    size_t len) noexcept {
    if (len == 0u || ptr == nullptr) {
        return Status::Ok;
    }
    if (st->ws_begin != nullptr && st->ws_bytes > 0u) {
        const Status dj = detail::fountain_check_disjoint_ranges(
            ptr, len, st->ws_begin, st->ws_bytes);
        if (!is_ok(dj)) {
            return dj;
        }
    }
    const size_t one_plane = static_cast<size_t>(st->domain_t) * st->src_row_stride;
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (st->src_plane[q] != nullptr && one_plane > 0u) {
            const Status dj = detail::fountain_check_disjoint_ranges(
                ptr, len, st->src_plane[q], one_plane);
            if (!is_ok(dj)) {
                return dj;
            }
        }
    }
    for (uint32_t g = 0u; g < st->num_enc_guards; ++g) {
        if (st->enc_guard_ptr[g] != nullptr && st->enc_guard_len[g] > 0u) {
            const Status dj = detail::fountain_check_disjoint_ranges(
                ptr, len, st->enc_guard_ptr[g], st->enc_guard_len[g]);
            if (!is_ok(dj)) {
                return dj;
            }
        }
    }
    return Status::Ok;
}

[[nodiscard]] inline Status f2a_eval_indexed_to_planes(
    const detail::FountainRandomRepairIndexState* st,
    uint32_t repair_idx,
    uint8_t* const out_p[4],
    Workspace& scratch,
    const ParallelForFn& parallel_for) noexcept {
    const KernelTable& kt = get_kernels();
    const uint32_t coord = st->domain_t + repair_idx;
    const uint32_t z = omega32(coord);
    const size_t L = st->plane_bytes;

    // Allocate dense probe pointer + weight arrays in caller scratch.
    const uint32_t max_probes = st->total_jet_probes;
    const uint8_t** const probe_ptrs = scratch.alloc_uninit<const uint8_t*>(
        static_cast<size_t>(max_probes), kWorkspaceAlignment);
    uint32_t* const probe_w =
        scratch.alloc_uninit<uint32_t>(static_cast<size_t>(max_probes), kWorkspaceAlignment);
    if (probe_ptrs == nullptr || probe_w == nullptr) {
        return Status::WorkspaceTooSmall;
    }

    uint32_t num_probes = 0u;
    if ((z >> 8u) == 0u) {
        // Tier-1 fallback (unreachable for log_t >= 9 repair_idx >= 0, kept for algebraic completeness).
        const uint8_t z8 = static_cast<uint8_t>(z & 0xFFu);
        uint32_t ai_hit = 0u;
        for (uint32_t ai = 0u; ai < 256u; ++ai) {
            if (omega8(static_cast<uint8_t>(ai)) == z8) {
                ai_hit = ai;
                break;
            }
        }
        if (st->r_a[ai_hit] > 0u) {
            const uint8_t y8 = eval_s_gf8(st->log_m, z8);
            const uint32_t bi = st->img_to_idx[y8];
            const size_t row_idx =
                static_cast<size_t>(st->ai_row_offset[ai_hit]) +
                static_cast<size_t>(bi) * st->t_a[ai_hit];
            probe_ptrs[0] = st->jets_data + row_idx * st->jet_row_bytes;
            probe_w[0] = 1u;
            num_probes = 1u;
        }
    }

    if (num_probes == 0u) {
        const uint32_t y0 = eval_s_gf32(st->log_m - st->b, z);
        uint8_t A[3]{};
        uint8_t B1[2]{};
        f2a_rational_param(z, y0, A, B1);

        // Compute G(z) = M(z) / B1(z)^{2^b * (n - 1)}.
        const uint32_t B1z = static_cast<uint32_t>(B1[0]) ^ gf32_mul(B1[1], z);
        uint32_t z256 = z;
        for (uint32_t sq = 0u; sq < 8u; ++sq) {
            z256 = gf32_square(z256);
        }
        const uint32_t z256_z = z256 ^ z;
        uint32_t Mz = 1u;
        for (uint32_t uu = 0u; uu < st->u_mul; ++uu) {
            Mz = gf32_mul(Mz, z256_z);
        }
        for (uint32_t ai = 0u; ai < st->v_mul; ++ai) {
            Mz = gf32_mul(Mz, z ^ static_cast<uint32_t>(omega8(static_cast<uint8_t>(ai))));
        }

        uint32_t B1_pow = 1u;
        {
            uint32_t base = B1z;
            uint32_t ex = (uint32_t{1u} << st->b) * (st->n - 1u);
            while (ex > 0u) {
                if ((ex & 1u) != 0u) {
                    B1_pow = gf32_mul(B1_pow, base);
                }
                ex >>= 1u;
                if (ex > 0u) {
                    base = gf32_square(base);
                }
            }
        }
        const uint32_t Gz = gf32_mul(Mz, gf32_inv(B1_pow));

        // Hardware SIMD Montgomery batch inversion of all 256 denominators (z ^ omega8(ai))!
        uint32_t denoms[256]{};
        uint32_t inv_denoms[256]{};
        for (uint32_t ai = 0u; ai < 256u; ++ai) {
            denoms[ai] = z ^ static_cast<uint32_t>(omega8(static_cast<uint8_t>(ai)));
        }
        kt.batch_inv_gf32(denoms, inv_denoms, size_t{256u});

        const uint32_t b_shift = st->b;
        const uint32_t b_pow = uint32_t{1u} << b_shift;
        const uint32_t exp_fin = b_pow * (st->n - 1u);

        for (uint32_t ai = 0u; ai < 256u; ++ai) {
            const uint32_t ra = st->r_a[ai];
            if (ra == 0u) {
                continue;
            }
            const uint8_t a_val = omega8(static_cast<uint8_t>(ai));
            const uint32_t delta = inv_denoms[ai];
            uint32_t dpow[6]{};
            dpow[0] = Gz;  // Fold G(z) directly into every probe weight (eliminates post-scale!).
            for (uint32_t k = 1u; k <= ra; ++k) {
                dpow[k] = gf32_mul(dpow[k - 1u], delta);
            }

            uint8_t Aa[6]{};
            uint8_t Ba[6]{};
            Aa[0] = static_cast<uint8_t>(A[0] ^ gf8_mul(A[1], a_val) ^
                                         gf8_mul(A[2], gf8_mul(a_val, a_val)));
            Aa[1] = A[1];
            Aa[2] = A[2];
            Ba[0] = static_cast<uint8_t>(B1[0] ^ gf8_mul(B1[1], a_val));
            Ba[1] = B1[1];

            uint32_t bi = 0u;
            uint8_t pre_scale[6]{};
            uint8_t arg_poly[6]{};

            if (Ba[0] != 0u) {
                // Finite ordinate: Y(a + Z) = s_b(A(a + Z) / B1(a + Z)) mod Z^{ra}.
                uint8_t Ba_inv[6]{};
                f2a_poly_inv_gf8(Ba, Ba_inv, ra);
                uint8_t Y_ser[6]{};
                f2a_poly_mul_gf8(Aa, Ba_inv, Y_ser, ra);
                for (uint32_t s = 0u; s < b_shift; ++s) {
                    uint8_t sq[6]{};
                    f2a_poly_mul_gf8(Y_ser, Y_ser, sq, ra);
                    for (uint32_t k = 0u; k < ra; ++k) {
                        Y_ser[k] ^= sq[k];
                    }
                }
                bi = st->img_to_idx[Y_ser[0]];
                arg_poly[0] = 0u;
                for (uint32_t k = 1u; k < ra; ++k) {
                    arg_poly[k] = Y_ser[k];
                }
                f2a_poly_pow_gf8(Ba, exp_fin, pre_scale, ra);
            } else {
                // Pole ordinate (bi == ord_finite): reciprocal coordinate u = B1/A.
                bi = st->ord_finite;
                uint8_t Aa_inv[6]{};
                f2a_poly_inv_gf8(Aa, Aa_inv, ra);
                uint8_t u_ser[6]{};
                f2a_poly_mul_gf8(Ba, Aa_inv, u_ser, ra);
                uint8_t pb_u[6]{};
                uint8_t u_p[6]{};
                u_p[0] = 1u;
                for (uint32_t deg = 0u; deg < ra; ++deg) {
                    if (st->P_b[deg] != 0u) {
                        for (uint32_t k = 0u; k < ra; ++k) {
                            pb_u[k] ^= u_p[k];
                        }
                    }
                    f2a_poly_mul_gf8(u_p, u_ser, u_p, ra);
                }
                uint8_t pb_u_inv[6]{};
                f2a_poly_inv_gf8(pb_u, pb_u_inv, ra);
                uint8_t u_2b[6]{};
                f2a_poly_pow_gf8(u_ser, b_pow, u_2b, ra);
                f2a_poly_mul_gf8(u_2b, pb_u_inv, arg_poly, ra);
                uint8_t Aa_2b[6]{};
                uint8_t ratio[6]{};
                f2a_poly_pow_gf8(Aa, b_pow, Aa_2b, ra);
                f2a_poly_mul_gf8(Aa_2b, pb_u, ratio, ra);
                f2a_poly_pow_gf8(ratio, st->n - 1u, pre_scale, ra);
            }

            const size_t base_row =
                static_cast<size_t>(st->ai_row_offset[ai]) +
                static_cast<size_t>(bi) * st->t_a[ai];
            const uint8_t* const jet_base = st->jets_data + base_row * st->jet_row_bytes;

            if (ra == 1u) {
                const uint8_t pw0 = gf8_mul(pre_scale[0], st->W_a[ai][0]);
                const uint32_t w32 = gf32_mul(static_cast<uint32_t>(pw0), dpow[1]);
                if (w32 != 0u) {
                    probe_ptrs[num_probes] = jet_base;
                    probe_w[num_probes] = w32;
                    ++num_probes;
                }
            } else {
                uint8_t pw[6]{};
                f2a_poly_mul_gf8(pre_scale, st->W_a[ai], pw, ra);
                uint8_t arg_pows[6][6]{};
                arg_pows[0][0] = 1u;
                for (uint32_t j = 1u; j < ra; ++j) {
                    f2a_poly_mul_gf8(arg_pows[j - 1u], arg_poly, arg_pows[j], ra);
                }
                uint32_t slot = 0u;
                for (uint32_t i = 0u; i < ra; ++i) {
                    for (uint32_t j = 0u; i + j < ra; ++j, ++slot) {
                        uint8_t tmp[6]{};
                        const uint32_t rem = ra - i;
                        f2a_poly_mul_gf8(arg_pows[j], pw, tmp, rem);
                        uint32_t w32 = 0u;
                        for (uint32_t k = 0u; k < rem; ++k) {
                            if (tmp[k] != 0u) {
                                w32 ^= gf32_mul(static_cast<uint32_t>(tmp[k]), dpow[rem - k]);
                            }
                        }
                        if (w32 != 0u) {
                            probe_ptrs[num_probes] =
                                jet_base + static_cast<size_t>(slot) * st->jet_row_bytes;
                            probe_w[num_probes] = w32;
                            ++num_probes;
                        }
                    }
                }
            }
        }
    }

    // Precompute Xm[0..m-1] and Xn[0..n-1] for hybrid residual accumulation (Fast/Compact).
    uint32_t Xm[256]{};
    uint32_t Xn[256]{};
    const bool has_residual = (st->num_residual > 0u) && (st->m <= 256u) && (st->n <= 256u);
    if (has_residual) {
        uint32_t s_vals[16]{};
        uint32_t cur = z;
        for (uint32_t i = 0u; i < st->log_t; ++i) {
            s_vals[i] = cur;
            cur = gf32_square(cur) ^ cur;
        }
        Xm[0] = 1u;
        for (uint32_t bit = 0u; bit < st->log_m; ++bit) {
            const uint32_t half = uint32_t{1u} << bit;
            const uint32_t sb = s_vals[bit];
            for (uint32_t j = 0u; j < half; ++j) {
                Xm[half + j] = gf32_mul(Xm[j], sb);
            }
        }
        Xn[0] = 1u;
        for (uint32_t bit = 0u; bit < st->log_n; ++bit) {
            const uint32_t half = uint32_t{1u} << bit;
            const uint32_t sb = s_vals[st->log_m + bit];
            for (uint32_t j = 0u; j < half; ++j) {
                Xn[half + j] = gf32_mul(Xn[j], sb);
            }
        }
    }

    auto eval_slab = [&](size_t sb, size_t se) noexcept {
        uint8_t* dst0 = out_p[0];
        uint8_t* dst1 = out_p[1];
        uint8_t* dst2 = out_p[2];
        uint8_t* dst3 = out_p[3];
        const PlaneRows dst_rows = make_plane_rows4(&dst0, &dst1, &dst2, &dst3);
        bool has_written = false;
        if (num_probes > 0u) {
            kt.matmul_gf32(dst_rows, 1u,
                           make_const_plane_rows_strided(probe_ptrs, st->jet_plane_stride),
                           num_probes, probe_w, sb, se, false);
            has_written = true;
        }
        if (has_residual) {
            const uint8_t* res_p0[256];
            const uint8_t* res_p1[256];
            const uint8_t* res_p2[256];
            const uint8_t* res_p3[256];
            uint32_t res_w[256];
            uint32_t rc = 0u;
            const size_t s_stride = st->src_row_stride;
            auto flush_res = [&]() noexcept {
                if (rc == 0u) {
                    return;
                }
                kt.matmul_gf32(dst_rows, 1u,
                               make_const_plane_rows4(res_p0, res_p1, res_p2, res_p3),
                               rc, res_w, sb, se, has_written);
                has_written = true;
                rc = 0u;
            };
            for (uint32_t q = 0u; q < st->n; ++q) {
                const uint32_t q_base = q + (st->n - 1u);
                const uint32_t p_start = (q_base >= st->D) ? 0u : (st->D - q_base);
                if (p_start >= st->m) {
                    continue;
                }
                const uint32_t xq = Xn[q];
                if (xq == 0u) {
                    continue;
                }
                const uint32_t row_base = q * st->m;
                for (uint32_t p = p_start; p < st->m; ++p) {
                    const uint32_t w = gf32_mul(Xm[p], xq);
                    if (w == 0u) {
                        continue;
                    }
                    const size_t off = static_cast<size_t>(row_base + p) * s_stride;
                    res_p0[rc] = st->src_plane[0] + off;
                    res_p1[rc] = st->src_plane[1] + off;
                    res_p2[rc] = st->src_plane[2] + off;
                    res_p3[rc] = st->src_plane[3] + off;
                    res_w[rc] = w;
                    ++rc;
                    if (rc == 256u) {
                        flush_res();
                    }
                }
            }
            flush_res();
        }
        if (!has_written && se > sb) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memset(out_p[q] + sb, 0, se - sb);
            }
        }
    };

    const uint64_t total_work_bytes =
        checked_footprint_u64(static_cast<uint32_t>(num_probes + st->num_residual),
                              st->packet_bytes);
    const uint32_t eff_t =
        effective_parallel_threads(parallel_for, st->enc_config, total_work_bytes, true);
    const size_t min_slab = effective_min_slab_bytes(st->enc_config);
    const uint64_t min_2_slabs =
        (static_cast<uint64_t>(min_slab) > (std::numeric_limits<uint64_t>::max() / uint64_t{2u}))
            ? std::numeric_limits<uint64_t>::max()
            : (uint64_t{2u} * static_cast<uint64_t>(min_slab));
    if (eff_t >= 2u && L >= size_t{2u} * kCacheLineBytes && total_work_bytes >= min_2_slabs) {
        const size_t n_lines = (L + kCacheLineBytes - 1u) / kCacheLineBytes;
        const size_t chunks = std::min<size_t>(static_cast<size_t>(eff_t), n_lines);
        if (chunks >= 2u) {
            const size_t q_l = n_lines / chunks;
            const size_t r_l = n_lines % chunks;
            parallel_for.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t lb = cb * q_l + std::min<size_t>(cb, r_l);
                const size_t le = ce * q_l + std::min<size_t>(ce, r_l);
                const size_t sb = lb * kCacheLineBytes;
                const size_t se = (ce == chunks) ? L : std::min<size_t>(L, le * kCacheLineBytes);
                if (sb < se) {
                    eval_slab(sb, se);
                }
            });
            return Status::Ok;
        }
    }

    eval_slab(0u, L);
    return Status::Ok;
}

}  // namespace

size_t FountainRandomRepairIndex::required_workspace_bytes(
    uint32_t K, size_t S, RandomRepairIndexMode mode) noexcept {
    F2APlan plan{};
    if (!select_f2a_plan(K, S, mode, plan)) {
        return 0u;
    }
    const size_t state_bytes =
        align_up(sizeof(detail::FountainRandomRepairIndexState), kWorkspaceAlignment);
    size_t total = 0u;
    if (plan.use_direct_fallback) {
        if (!checked_add_size(state_bytes, kWorkspaceAlignment, total)) {
            return 0u;
        }
        return total;
    }
    if (!checked_add_size(state_bytes, plan.jets_bytes, total) ||
        !checked_add_size(total, size_t{2u} * kWorkspaceAlignment, total)) {
        return 0u;
    }
    return total;
}

size_t FountainRandomRepairIndex::required_init_scratch_bytes(
    uint32_t K, size_t S, RandomRepairIndexMode mode, uint32_t max_threads) noexcept {
    F2APlan plan{};
    if (!select_f2a_plan(K, S, mode, plan)) {
        return 0u;
    }
    if (plan.use_direct_fallback) {
        return size_t{2u} * kWorkspaceAlignment;
    }
    const uint32_t eff_t = std::min<uint32_t>(256u, std::max<uint32_t>(1u, max_threads));
    size_t g_rows = 0u;
    size_t g_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(plan.D), static_cast<size_t>(plan.g_n_stride),
                          g_rows) ||
        !checked_mul_size(g_rows, plan.jet_row_bytes, g_bytes)) {
        return 0u;
    }
    const size_t block_rows = std::max<size_t>(static_cast<size_t>(plan.m), size_t{256u});
    size_t per_t_rows = 0u;
    size_t per_t_bytes = 0u;
    size_t workers_bytes = 0u;
    size_t total = 0u;
    if (!checked_mul_size(static_cast<size_t>(plan.r_max), block_rows, per_t_rows) ||
        !checked_mul_size(per_t_rows, plan.jet_row_bytes, per_t_bytes) ||
        !checked_mul_size(static_cast<size_t>(eff_t), per_t_bytes, workers_bytes) ||
        !checked_add_size(g_bytes, workers_bytes, total) ||
        !checked_add_size(total, size_t{3u} * kWorkspaceAlignment, total)) {
        return 0u;
    }
    return total;
}

size_t FountainRandomRepairIndex::required_emit_scratch_bytes(
    uint32_t K, size_t S, RandomRepairIndexMode mode, uint32_t max_threads) noexcept {
    F2APlan plan{};
    if (!select_f2a_plan(K, S, mode, plan)) {
        return 0u;
    }
    const uint32_t eff_t = std::max<uint32_t>(1u, max_threads);
    if (plan.use_direct_fallback) {
        return FountainEncoder::required_const_emit_scratch_bytes(K, S, eff_t);
    }
    size_t ptr_bytes = 0u;
    size_t w_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(plan.total_jet_probes), sizeof(const uint8_t*),
                          ptr_bytes) ||
        !checked_mul_size(static_cast<size_t>(plan.total_jet_probes), sizeof(uint32_t), w_bytes)) {
        return 0u;
    }
    const size_t ptr_pad = align_up(ptr_bytes, kWorkspaceAlignment);
    const size_t w_pad = align_up(w_bytes, kWorkspaceAlignment);
    size_t total = 0u;
    if (ptr_pad < ptr_bytes || w_pad < w_bytes || !checked_add_size(ptr_pad, w_pad, total) ||
        !checked_add_size(total, size_t{3u} * kWorkspaceAlignment, total)) {
        return 0u;
    }
    return total;
}

Status FountainRandomRepairIndex::init(const FountainEncoder& encoder,
                                       Workspace& ws,
                                       Workspace& init_scratch,
                                       RandomRepairIndexMode mode,
                                       ParallelForFn parallel_for) noexcept {
    Workspace::Scope init_sc_scope(init_scratch);

    if (!encoder.initialized_ || !encoder.finalized_ || !valid_random_repair_index_mode(mode)) {
        return Status::InvalidArgument;
    }
    if (&ws == &init_scratch) {
        return Status::InvalidArgument;
    }

    const uint8_t* const ws_rem_ptr =
        (ws.data() != nullptr && ws.remaining() > 0u) ? (ws.data() + ws.used()) : nullptr;
    const size_t ws_rem = ws.remaining();
    const uint8_t* const sc_rem_ptr =
        (init_scratch.data() != nullptr && init_scratch.remaining() > 0u)
            ? (init_scratch.data() + init_scratch.used())
            : nullptr;
    const size_t sc_rem = init_scratch.remaining();

    if (ws_rem_ptr != nullptr && sc_rem_ptr != nullptr) {
        const Status dj =
            detail::fountain_check_disjoint_ranges(ws_rem_ptr, ws_rem, sc_rem_ptr, sc_rem);
        if (!is_ok(dj)) {
            return dj;
        }
    }

    auto check_vs_enc = [&](const void* p, size_t n) noexcept -> Status {
        if (p == nullptr || n == 0u) {
            return Status::Ok;
        }
        if (ws_rem_ptr != nullptr) {
            const Status dj = detail::fountain_check_disjoint_ranges(ws_rem_ptr, ws_rem, p, n);
            if (!is_ok(dj)) {
                return dj;
            }
        }
        if (sc_rem_ptr != nullptr) {
            const Status dj = detail::fountain_check_disjoint_ranges(sc_rem_ptr, sc_rem, p, n);
            if (!is_ok(dj)) {
                return dj;
            }
        }
        return Status::Ok;
    };

    if (!is_ok(check_vs_enc(this, sizeof(FountainRandomRepairIndex))) ||
        !is_ok(check_vs_enc(&ws, sizeof(Workspace))) ||
        !is_ok(check_vs_enc(&init_scratch, sizeof(Workspace)))) {
        return Status::InvalidArgument;
    }
    if (state_ != nullptr) {
        // Protect BOTH the previous index's persistent workspace AND its backing encoder storage
        // against corruption if this reinitialization later fails (fountain.hpp:1576-1580).
        if (ws_rem_ptr != nullptr) {
            const Status dj_ws = f2a_check_range_disjoint_from_state(state_, ws_rem_ptr, ws_rem);
            if (!is_ok(dj_ws)) {
                return dj_ws;
            }
        }
        if (sc_rem_ptr != nullptr) {
            const Status dj_sc = f2a_check_range_disjoint_from_state(state_, sc_rem_ptr, sc_rem);
            if (!is_ok(dj_sc)) {
                return dj_sc;
            }
        }
    }

    const size_t enc_one_plane = static_cast<size_t>(encoder.domain_t_) * encoder.row_stride_;
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (encoder.plane_[q] == nullptr) {
            return Status::InvalidArgument;
        }
        const Status dj = check_vs_enc(encoder.plane_[q], enc_one_plane);
        if (!is_ok(dj)) {
            return dj;
        }
    }

    const void* enc_guards[15]{};
    size_t enc_guard_lens[15]{};
    uint32_t num_guards = 0u;
    auto add_enc_guard = [&](const void* p, size_t n) noexcept -> Status {
        if (p == nullptr || n == 0u) {
            return Status::Ok;
        }
        const Status dj = check_vs_enc(p, n);
        if (!is_ok(dj)) {
            return dj;
        }
        if (num_guards < 15u) {
            enc_guards[num_guards] = p;
            enc_guard_lens[num_guards] = n;
            ++num_guards;
        }
        return Status::Ok;
    };

    if (!is_ok(add_enc_guard(&encoder, sizeof(FountainEncoder)))) {
        return Status::InvalidArgument;
    }

    const size_t enc_cache_sz = static_cast<size_t>(encoder.cache_rows_) * encoder.row_stride_;
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (!is_ok(add_enc_guard(encoder.cache_plane_[q], enc_cache_sz))) {
            return Status::InvalidArgument;
        }
    }
    const size_t enc_mask_aux_sz =
        align_up(static_cast<size_t>(encoder.k_), kWorkspaceAlignment) +
        align_up(sizeof(EncoderAuxState), kWorkspaceAlignment);
    if (!is_ok(add_enc_guard(encoder.present_mask_, enc_mask_aux_sz))) {
        return Status::InvalidArgument;
    }
    const size_t enc_dual_sz = static_cast<size_t>(encoder.epoch_rows_) * encoder.dual_stride_;
    for (uint32_t p = 0u; p < 2u; ++p) {
        if (!is_ok(add_enc_guard(encoder.epoch_dual_[p], enc_dual_sz)) ||
            !is_ok(add_enc_guard(encoder.dfs_dual_[p], enc_dual_sz))) {
            return Status::InvalidArgument;
        }
    }
    const EncoderAuxState* const enc_aux = encoder_aux(encoder.present_mask_, encoder.k_);
    if (enc_aux != nullptr && enc_aux->inc_state != nullptr) {
        const IncrementalRebaseState* const inc = enc_aux->inc_state;
        const size_t inc_sz = align_up(sizeof(IncrementalRebaseState), kWorkspaceAlignment);
        if (!is_ok(add_enc_guard(inc, inc_sz))) {
            return Status::InvalidArgument;
        }
        for (uint32_t p = 0u; p < 2u; ++p) {
            if (!is_ok(add_enc_guard(inc->next_dual[p], enc_dual_sz)) ||
                !is_ok(add_enc_guard(inc->next_dfs_dual[p], enc_dual_sz))) {
                return Status::InvalidArgument;
            }
        }
    }

    F2APlan plan{};
    bool plan_overflow = false;
    if (!select_f2a_plan(encoder.k_, encoder.packet_bytes_, mode, plan, &plan_overflow)) {
        return plan_overflow ? Status::WorkspaceTooSmall : Status::InvalidArgument;
    }

    const Workspace::Mark ws_mark = ws.mark();
    detail::FountainRandomRepairIndexState* const st =
        ws.alloc_zeroed<detail::FountainRandomRepairIndexState>(1u);
    if (st == nullptr) {
        ws.rewind(ws_mark);
        return Status::WorkspaceTooSmall;
    }

    st->k = encoder.k_;
    st->domain_t = encoder.domain_t_;
    st->log_t = encoder.log_t_;
    st->packet_bytes = encoder.packet_bytes_;
    st->plane_bytes = encoder.plane_bytes_;
    st->simd_bytes = encoder.simd_bytes_;
    st->src_row_stride = encoder.row_stride_;
    st->jet_plane_stride = plan.jet_plane_stride;
    st->jet_row_bytes = plan.jet_row_bytes;
    st->base_tier = encoder.base_tier_;
    st->enc_config = encoder.config_;
    st->mode = mode;
    st->use_direct_fallback = plan.use_direct_fallback;
    for (uint32_t q = 0u; q < 4u; ++q) {
        st->src_plane[q] = encoder.plane_[q];
    }
    st->num_enc_guards = num_guards;
    for (uint32_t g = 0u; g < num_guards; ++g) {
        st->enc_guard_ptr[g] = enc_guards[g];
        st->enc_guard_len[g] = enc_guard_lens[g];
    }

    if (plan.use_direct_fallback) {
        if (init_scratch.alloc_bytes(kWorkspaceAlignment, kWorkspaceAlignment) == nullptr) {
            ws.rewind(ws_mark);
            return Status::WorkspaceTooSmall;
        }
    } else {
        st->log_m = plan.log_m;
        st->log_n = plan.log_n;
        st->m = plan.m;
        st->n = plan.n;
        st->b = plan.b;
        st->ord_finite = plan.ord_finite;
        st->ord_total = plan.ord_total;
        st->full_D = plan.full_D;
        st->D = plan.D;
        st->u_mul = plan.u_mul;
        st->v_mul = plan.v_mul;
        st->r_max = plan.r_max;
        st->total_jet_probes = plan.total_jet_probes;
        st->total_jet_rows = plan.total_jet_rows;
        st->num_residual = plan.num_residual;

        st->jets_data =
            static_cast<uint8_t*>(ws.alloc_bytes(plan.jets_bytes, kWorkspaceAlignment));
        if (st->jets_data == nullptr) {
            ws.rewind(ws_mark);
            return Status::WorkspaceTooSmall;
        }

        // Precompute metadata tables (r_a, t_a, ai_row_offset, img_to_idx, W_a, P_b).
        uint32_t running_row_off = 0u;
        uint32_t g_ai_base[256]{};
        uint32_t running_g_base = 0u;
        for (uint32_t ai = 0u; ai < 256u; ++ai) {
            const uint32_t ra = plan.u_mul + ((ai < plan.v_mul) ? 1u : 0u);
            const uint32_t ta = (ra * (ra + 1u)) / 2u;
            st->r_a[ai] = static_cast<uint8_t>(ra);
            st->t_a[ai] = static_cast<uint8_t>(ta);
            st->ai_row_offset[ai] = running_row_off;
            g_ai_base[ai] = running_g_base;
            running_row_off += ta * plan.ord_total;
            running_g_base += ra;
        }

        std::memset(st->img_to_idx, 0xFF, sizeof(st->img_to_idx));
        for (uint32_t idx = 0u; idx < plan.ord_finite; ++idx) {
            st->img_to_idx[omega8(static_cast<uint8_t>(idx))] = static_cast<uint8_t>(idx);
        }

        for (uint32_t ai = 0u; ai < 256u; ++ai) {
            const uint32_t ra = st->r_a[ai];
            if (ra == 0u) {
                continue;
            }
            uint8_t ma[6]{};
            ma[0] = 1u;
            const uint8_t a_val = omega8(static_cast<uint8_t>(ai));
            for (uint32_t k = 0u; k < 256u; ++k) {
                if (k == ai || st->r_a[k] == 0u) {
                    continue;
                }
                uint8_t lin[6]{};
                lin[0] = static_cast<uint8_t>(a_val ^ omega8(static_cast<uint8_t>(k)));
                lin[1] = 1u;
                uint8_t pwr[6]{};
                f2a_poly_pow_gf8(lin, st->r_a[k], pwr, ra);
                f2a_poly_mul_gf8(ma, pwr, ma, ra);
            }
            f2a_poly_inv_gf8(ma, st->W_a[ai], ra);
        }

        std::memset(st->P_b, 0, sizeof(st->P_b));
        st->P_b[0] = 1u;
        for (uint32_t k = 0u; k < plan.b; ++k) {
            uint8_t nxt[6]{};
            for (uint32_t d = 0u; d < 6u; ++d) {
                if ((d & 1u) == 0u) {
                    nxt[d] ^= st->P_b[d >> 1u];
                }
                if (d >= (uint32_t{1u} << k)) {
                    nxt[d] ^= st->P_b[d - (uint32_t{1u} << k)];
                }
            }
            std::memcpy(st->P_b, nxt, sizeof(st->P_b));
        }

        uint8_t sigma[16][6]{};
        f2a_compute_sigma_bits(16u, plan.r_max, sigma);
        uint8_t rho_inf[256][6]{};
        f2a_compute_inf_coeffs(plan.n, plan.log_n, plan.r_max, rho_inf);

        // Allocate intermediate G[ai, i, q] and per-worker temporary buffers in init_scratch.
        size_t g_bytes = 0u;
        const size_t block_rows = std::max<size_t>(static_cast<size_t>(plan.m), size_t{256u});
        size_t per_t_bytes = 0u;
        if (!checked_mul_size(static_cast<size_t>(plan.D) * plan.g_n_stride, plan.jet_row_bytes,
                              g_bytes) ||
            !checked_mul_size(static_cast<size_t>(plan.r_max) * block_rows, plan.jet_row_bytes,
                              per_t_bytes)) {
            ws.rewind(ws_mark);
            return Status::WorkspaceTooSmall;
        }
        uint8_t* const G_buf =
            static_cast<uint8_t*>(init_scratch.alloc_bytes(g_bytes, kWorkspaceAlignment));
        if (G_buf == nullptr) {
            ws.rewind(ws_mark);
            return Status::WorkspaceTooSmall;
        }

        const uint32_t req_t =
            parallel_for.enabled()
                ? std::min<uint32_t>(256u, std::max<uint32_t>(1u, parallel_for.num_threads))
                : 1u;
        const size_t avail_workers =
            workspace_aligned_remaining(init_scratch, kWorkspaceAlignment);
        const uint32_t fit_t =
            static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(req_t),
                                                   avail_workers / std::max<size_t>(1u, per_t_bytes)));
        if (fit_t == 0u) {
            ws.rewind(ws_mark);
            return Status::WorkspaceTooSmall;
        }
        uint8_t* const worker_bufs = static_cast<uint8_t*>(
            init_scratch.alloc_bytes(static_cast<size_t>(fit_t) * per_t_bytes,
                                     kWorkspaceAlignment));
        if (worker_bufs == nullptr) {
            ws.rewind(ws_mark);
            return Status::WorkspaceTooSmall;
        }

        const KernelTable& kt = get_kernels();
        const size_t L = plan.plane_bytes;
        const size_t jet_ps = plan.jet_plane_stride;
        const size_t jet_rb = plan.jet_row_bytes;
        const size_t pad_tail = jet_ps - L;
        const size_t s_stride = plan.src_row_stride;
        const size_t blk_bytes = block_rows * jet_rb;

        // Step 1: X-direction zero-mul Hasse DP + 256-pt GF(2^8) FFT across q in [0, n).
        auto run_step1_range = [&](size_t tid, uint32_t q_beg, uint32_t q_end) noexcept {
            uint8_t* const wbuf = worker_bufs + tid * per_t_bytes;
            for (uint32_t q = q_beg; q < q_end; ++q) {
                const uint32_t q_base = q + (plan.n - 1u);
                const uint32_t p_cut =
                    (plan.b == 0u && plan.D < plan.full_D)
                        ? ((q_base >= plan.D) ? 0u : std::min<uint32_t>(plan.m, plan.D - q_base))
                        : plan.m;

                const uint32_t row_base = q * plan.m;
                for (uint32_t p = 0u; p < p_cut; ++p) {
                    const size_t soff = static_cast<size_t>(row_base + p) * s_stride;
                    uint8_t* const dst = wbuf + static_cast<size_t>(p) * jet_rb;
                    for (uint32_t pl = 0u; pl < 4u; ++pl) {
                        std::memcpy(dst + static_cast<size_t>(pl) * jet_ps,
                                    st->src_plane[pl] + soff, L);
                        if (pad_tail > 0u) {
                            std::memset(dst + static_cast<size_t>(pl) * jet_ps + L, 0, pad_tail);
                        }
                    }
                }
                if (p_cut < block_rows) {
                    std::memset(wbuf + static_cast<size_t>(p_cut) * jet_rb, 0,
                                (block_rows - p_cut) * jet_rb);
                }
                if (plan.r_max > 1u) {
                    std::memset(wbuf + blk_bytes, 0,
                                static_cast<size_t>(plan.r_max - 1u) * blk_bytes);
                    f2a_hasse_dp_1d_rows(kt, wbuf, static_cast<uint32_t>(block_rows), jet_rb,
                                         plan.log_m, plan.r_max, sigma);
                }

                for (uint32_t i = 0u; i < plan.r_max; ++i) {
                    uint8_t* const dx_i = wbuf + static_cast<size_t>(i) * blk_bytes;
                    if (plan.m < 256u) {
                        std::memset(dx_i + static_cast<size_t>(plan.m) * jet_rb, 0,
                                    (size_t{256u} - plan.m) * jet_rb);
                    }
                    // For m == 512, s_8(a) == 0 on GF(2^8), so only rows [0..255] evaluate!
                    kt.fft_gf8(dx_i, jet_rb, 8u, 0u, 0u, jet_rb);
                    for (uint32_t ai = 0u; ai < 256u; ++ai) {
                        if (i >= st->r_a[ai]) {
                            continue;
                        }
                        const size_t g_row =
                            static_cast<size_t>(g_ai_base[ai] + i) * plan.g_n_stride + q;
                        std::memcpy(G_buf + g_row * jet_rb,
                                    dx_i + static_cast<size_t>(ai) * jet_rb, jet_rb);
                    }
                }
            }
        };

        const uint32_t s1_workers = std::min<uint32_t>(fit_t, plan.n);
        if (s1_workers >= 2u && parallel_for.enabled()) {
            const uint32_t q_per = plan.n / s1_workers;
            const uint32_t q_rem = plan.n % s1_workers;
            parallel_for.run(size_t{0u}, static_cast<size_t>(s1_workers),
                             [&](size_t wb, size_t we) noexcept {
                                 for (size_t w = wb; w < we; ++w) {
                                     const uint32_t qb = static_cast<uint32_t>(
                                         w * q_per + std::min<size_t>(w, q_rem));
                                     const uint32_t qe =
                                         qb + q_per + ((w < q_rem) ? 1u : 0u);
                                     run_step1_range(w, qb, qe);
                                 }
                             });
        } else {
            run_step1_range(0u, 0u, plan.n);
        }

        // Step 2: Y-direction zero-mul Hasse DP + (256 >> b)-pt GF(2^8) FFT + reciprocal infinity.
        const uint32_t log_ord = 8u - plan.b;
        const size_t y_blk_rows = static_cast<size_t>(plan.ord_finite);
        const size_t y_blk_bytes = y_blk_rows * jet_rb;

        auto run_step2_range = [&](size_t tid, uint32_t ai_beg, uint32_t ai_end) noexcept {
            uint8_t* const wbuf = worker_bufs + tid * per_t_bytes;
            for (uint32_t ai = ai_beg; ai < ai_end; ++ai) {
                const uint32_t ra = st->r_a[ai];
                if (ra == 0u) {
                    continue;
                }
                const uint32_t ta = st->t_a[ai];
                const size_t ai_off = static_cast<size_t>(st->ai_row_offset[ai]);
                uint32_t slot = 0u;
                for (uint32_t i = 0u; i < ra; ++i) {
                    const uint32_t j_lim = ra - i;
                    const uint8_t* const g_src =
                        G_buf + static_cast<size_t>(g_ai_base[ai] + i) * plan.g_n_stride * jet_rb;
                    std::memcpy(wbuf, g_src, static_cast<size_t>(plan.n) * jet_rb);
                    if (plan.n < plan.ord_finite) {
                        std::memset(wbuf + static_cast<size_t>(plan.n) * jet_rb, 0,
                                    (y_blk_rows - plan.n) * jet_rb);
                    }
                    if (j_lim > 1u) {
                        std::memset(wbuf + y_blk_bytes, 0,
                                    static_cast<size_t>(j_lim - 1u) * y_blk_bytes);
                        f2a_hasse_dp_1d_rows(kt, wbuf, plan.ord_finite, jet_rb, plan.log_n, j_lim,
                                             sigma);
                    }
                    const uint32_t q_inf_start = (plan.n > j_lim) ? (plan.n - j_lim) : 0u;
                    for (uint32_t j = 0u; j < j_lim; ++j, ++slot) {
                        uint8_t* const dy_j = wbuf + static_cast<size_t>(j) * y_blk_bytes;
                        if (plan.n < plan.ord_finite) {
                            std::memset(dy_j + static_cast<size_t>(plan.n) * jet_rb, 0,
                                        (y_blk_rows - plan.n) * jet_rb);
                        }
                        kt.fft_gf8(dy_j, jet_rb, log_ord, 0u, 0u, jet_rb);
                        for (uint32_t bi = 0u; bi < plan.ord_finite; ++bi) {
                            const size_t dst_row = ai_off + static_cast<size_t>(bi) * ta + slot;
                            std::memcpy(st->jets_data + dst_row * jet_rb,
                                        dy_j + static_cast<size_t>(bi) * jet_rb, jet_rb);
                        }
                        // Reciprocal infinity ordinate slot (bi == ord_finite).
                        const size_t inf_row =
                            ai_off + static_cast<size_t>(plan.ord_finite) * ta + slot;
                        uint8_t* const inf_dst = st->jets_data + inf_row * jet_rb;
                        std::memset(inf_dst, 0, jet_rb);
                        for (uint32_t q = q_inf_start; q < plan.n; ++q) {
                            if (rho_inf[q][j] != 0u) {
                                kt.xor_buf(inf_dst, g_src + static_cast<size_t>(q) * jet_rb,
                                           jet_rb);
                            }
                        }
                    }
                }
            }
        };

        const uint32_t s2_workers = std::min<uint32_t>(fit_t, 256u);
        if (s2_workers >= 2u && parallel_for.enabled()) {
            const uint32_t a_per = 256u / s2_workers;
            const uint32_t a_rem = 256u % s2_workers;
            parallel_for.run(size_t{0u}, static_cast<size_t>(s2_workers),
                             [&](size_t wb, size_t we) noexcept {
                                 for (size_t w = wb; w < we; ++w) {
                                     const uint32_t ab = static_cast<uint32_t>(
                                         w * a_per + std::min<size_t>(w, a_rem));
                                     const uint32_t ae =
                                         ab + a_per + ((w < a_rem) ? 1u : 0u);
                                     run_step2_range(w, ab, ae);
                                 }
                             });
        } else {
            run_step2_range(0u, 0u, 256u);
        }
    }

    st->ws_begin = (ws.data() != nullptr) ? (ws.data() + ws_mark.offset) : nullptr;
    st->ws_bytes = ws.used() - ws_mark.offset;
    state_ = st;
    return Status::Ok;
}

Status FountainRandomRepairIndex::emit_repair_planes(uint32_t repair_idx,
                                                     QuarterPlaneView out_planes,
                                                     Workspace& scratch,
                                                     ParallelForFn parallel_for) const noexcept {
    Workspace::Scope sc_scope(scratch);

    if (state_ == nullptr) {
        return Status::InvalidArgument;
    }
    if (out_planes.plane_bytes < state_->plane_bytes) {
        return Status::InvalidSize;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (out_planes.plane[q] == nullptr) {
            return Status::InvalidArgument;
        }
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t j = i + 1u; j < 4u; ++j) {
            const Status dj = detail::fountain_check_disjoint_ranges(
                out_planes.plane[i], state_->plane_bytes, out_planes.plane[j],
                state_->plane_bytes);
            if (!is_ok(dj)) {
                return dj;
            }
        }
    }
    if (repair_idx >= FountainEncoder::max_repair_count(state_->k)) {
        return Status::CapacityExceeded;
    }

    const uint8_t* const sc_ptr =
        (scratch.data() != nullptr && scratch.remaining() > 0u)
            ? (scratch.data() + scratch.used())
            : nullptr;
    const size_t sc_rem = scratch.remaining();

    auto check_vs_ctl = [&](const void* p, size_t n) noexcept -> Status {
        if (p == nullptr || n == 0u) {
            return Status::Ok;
        }
        const Status dj_this = detail::fountain_check_disjoint_ranges(
            p, n, this, sizeof(FountainRandomRepairIndex));
        if (!is_ok(dj_this)) {
            return dj_this;
        }
        return detail::fountain_check_disjoint_ranges(p, n, &scratch, sizeof(Workspace));
    };

    if (sc_ptr != nullptr) {
        const Status dj_sc = f2a_check_range_disjoint_from_state(state_, sc_ptr, sc_rem);
        if (!is_ok(dj_sc)) {
            return dj_sc;
        }
        const Status dj_sc_ctl = check_vs_ctl(sc_ptr, sc_rem);
        if (!is_ok(dj_sc_ctl)) {
            return dj_sc_ctl;
        }
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        const Status dj_st =
            f2a_check_range_disjoint_from_state(state_, out_planes.plane[q], state_->plane_bytes);
        if (!is_ok(dj_st)) {
            return dj_st;
        }
        const Status dj_p_ctl = check_vs_ctl(out_planes.plane[q], state_->plane_bytes);
        if (!is_ok(dj_p_ctl)) {
            return dj_p_ctl;
        }
        if (sc_ptr != nullptr) {
            const Status dj_ps = detail::fountain_check_disjoint_ranges(
                out_planes.plane[q], state_->plane_bytes, sc_ptr, sc_rem);
            if (!is_ok(dj_ps)) {
                return dj_ps;
            }
        }
    }

    if (state_->log_t == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(out_planes.plane[q], state_->src_plane[q], state_->plane_bytes);
        }
        return Status::Ok;
    }

    if (state_->use_direct_fallback) {
        const size_t w_tile = minimal_emit_tile_bytes(state_->domain_t, state_->src_row_stride);
        const size_t admit_stride =
            (w_tile < state_->src_row_stride) ? w_tile : state_->src_row_stride;
        if (!has_plane_scratch_cap(scratch, static_cast<size_t>(state_->domain_t >> 1u),
                                   admit_stride)) {
            return Status::WorkspaceTooSmall;
        }
        const uint32_t coord = state_->domain_t + repair_idx;
        eval_point_hybrid_to_planes(get_kernels(), state_->enc_config, state_->src_plane,
                                    state_->src_row_stride, state_->packet_bytes,
                                    state_->plane_bytes, state_->simd_bytes, state_->k,
                                    state_->domain_t, state_->log_t, state_->base_tier, coord,
                                    out_planes.plane, scratch, admit_stride, parallel_for);
        return Status::Ok;
    }

    return f2a_eval_indexed_to_planes(state_, repair_idx, out_planes.plane, scratch, parallel_for);
}

Status FountainRandomRepairIndex::emit_repair(uint32_t repair_idx,
                                              uint8_t* out,
                                              Workspace& scratch,
                                              size_t* out_bytes,
                                              ParallelForFn parallel_for) const noexcept {
    Workspace::Scope sc_scope(scratch);

    if (state_ == nullptr || out == nullptr) {
        return Status::InvalidArgument;
    }
    if (repair_idx >= FountainEncoder::max_repair_count(state_->k)) {
        return Status::CapacityExceeded;
    }

    const size_t wire_len =
        FountainEncoder::repair_wire_bytes_for_index(state_->packet_bytes, state_->k, repair_idx);
    if (wire_len == 0u) {
        return Status::InvalidSize;
    }

    const Status dj_ob = detail::fountain_check_out_bytes_disjoint(out, wire_len, out_bytes);
    if (!is_ok(dj_ob)) {
        return dj_ob;
    }

    const uint8_t* const sc_ptr =
        (scratch.data() != nullptr && scratch.remaining() > 0u)
            ? (scratch.data() + scratch.used())
            : nullptr;
    const size_t sc_rem = scratch.remaining();

    auto check_vs_ctl = [&](const void* p, size_t n) noexcept -> Status {
        if (p == nullptr || n == 0u) {
            return Status::Ok;
        }
        const Status dj_this = detail::fountain_check_disjoint_ranges(
            p, n, this, sizeof(FountainRandomRepairIndex));
        if (!is_ok(dj_this)) {
            return dj_this;
        }
        return detail::fountain_check_disjoint_ranges(p, n, &scratch, sizeof(Workspace));
    };

    const Status dj_out_st = f2a_check_range_disjoint_from_state(state_, out, wire_len);
    if (!is_ok(dj_out_st)) {
        return dj_out_st;
    }
    const Status dj_out_ctl = check_vs_ctl(out, wire_len);
    if (!is_ok(dj_out_ctl)) {
        return dj_out_ctl;
    }
    if (out_bytes != nullptr) {
        const Status dj_ob_st =
            f2a_check_range_disjoint_from_state(state_, out_bytes, sizeof(size_t));
        if (!is_ok(dj_ob_st)) {
            return dj_ob_st;
        }
        const Status dj_ob_ctl = check_vs_ctl(out_bytes, sizeof(size_t));
        if (!is_ok(dj_ob_ctl)) {
            return dj_ob_ctl;
        }
    }
    if (sc_ptr != nullptr) {
        const Status dj_sc_st = f2a_check_range_disjoint_from_state(state_, sc_ptr, sc_rem);
        if (!is_ok(dj_sc_st)) {
            return dj_sc_st;
        }
        const Status dj_sc_ctl = check_vs_ctl(sc_ptr, sc_rem);
        if (!is_ok(dj_sc_ctl)) {
            return dj_sc_ctl;
        }
        const Status dj_out_sc =
            detail::fountain_check_disjoint_ranges(out, wire_len, sc_ptr, sc_rem);
        if (!is_ok(dj_out_sc)) {
            return dj_out_sc;
        }
        if (out_bytes != nullptr) {
            const Status dj_ob_sc = detail::fountain_check_disjoint_ranges(
                out_bytes, sizeof(size_t), sc_ptr, sc_rem);
            if (!is_ok(dj_ob_sc)) {
                return dj_ob_sc;
            }
        }
    }

    if (state_->log_t == 0u) {
        fountain_pack_from_planes(state_->src_plane[0], state_->src_plane[1], state_->src_plane[2],
                                  state_->src_plane[3], state_->packet_bytes, wire_len, out);
        if (out_bytes != nullptr) {
            *out_bytes = wire_len;
        }
        return Status::Ok;
    }

    if (state_->use_direct_fallback) {
        const size_t w_tile = minimal_emit_tile_bytes(state_->domain_t, state_->src_row_stride);
        const size_t admit_stride =
            (w_tile < state_->src_row_stride) ? w_tile : state_->src_row_stride;
        if (!has_plane_scratch_cap(scratch, static_cast<size_t>(state_->domain_t >> 1u),
                                   admit_stride)) {
            return Status::WorkspaceTooSmall;
        }
        const uint32_t coord = state_->domain_t + repair_idx;
        eval_point_hybrid_to_wire(get_kernels(), state_->enc_config, state_->src_plane,
                                  state_->src_row_stride, state_->packet_bytes,
                                  state_->plane_bytes, state_->simd_bytes, state_->k,
                                  state_->domain_t, state_->log_t, state_->base_tier, coord, out,
                                  wire_len, scratch, admit_stride, parallel_for);
        if (out_bytes != nullptr) {
            *out_bytes = wire_len;
        }
        return Status::Ok;
    }

    // For all indexed points (T >= 512), repair coord >= 512 => Tier-2/3 => wire_len == 4*L:
    // write directly into the 4 contiguous quarter-planes of `out` with zero extra copy!
    const size_t L = state_->plane_bytes;
    uint8_t* const out_p[4] = {out, out + L, out + size_t{2u} * L, out + size_t{3u} * L};
    const Status st = f2a_eval_indexed_to_planes(state_, repair_idx, out_p, scratch, parallel_for);
    if (!is_ok(st)) {
        return st;
    }
    if (out_bytes != nullptr) {
        *out_bytes = wire_len;
    }
    return Status::Ok;
}

uint32_t FountainRandomRepairIndex::source_count() const noexcept {
    return (state_ != nullptr) ? state_->k : 0u;
}

uint32_t FountainRandomRepairIndex::domain_size() const noexcept {
    return (state_ != nullptr) ? state_->domain_t : 0u;
}

size_t FountainRandomRepairIndex::packet_bytes() const noexcept {
    return (state_ != nullptr) ? state_->packet_bytes : 0u;
}

size_t FountainRandomRepairIndex::plane_bytes() const noexcept {
    return (state_ != nullptr) ? state_->plane_bytes : 0u;
}

RandomRepairIndexMode FountainRandomRepairIndex::mode() const noexcept {
    return (state_ != nullptr) ? state_->mode : RandomRepairIndexMode::Balanced;
}

}  // namespace serval
