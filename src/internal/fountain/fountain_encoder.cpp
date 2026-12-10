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

#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/tower.hpp"
#include "internal/core/thresholds.hpp"
#include "internal/kernels/kernels.hpp"
#include "poly/poly_trees.hpp"

namespace serval {

namespace {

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

// Dispatch an embarrassingly parallel transform over (group_idx, [byte_begin, byte_end))
// strictly split along 64-byte cache-line boundaries with Exp-6 CCD thread capping.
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

    const size_t max_slabs = std::max<size_t>(size_t{1u}, ceil_div_size(work_bytes, min_slab));
    const size_t desired_slabs = ceil_div_size(static_cast<size_t>(eff_threads),
                                               static_cast<size_t>(groups));
    const size_t slabs_per_group = std::max<size_t>(
        size_t{1u}, std::min<size_t>(desired_slabs, max_slabs));
    const size_t total_tasks = static_cast<size_t>(groups) * slabs_per_group;

    if (total_tasks <= 1u) {
        for (uint32_t g = 0u; g < groups; ++g) {
            fn(g, size_t{0u}, work_bytes);
        }
        return;
    }

    const size_t num_lines = ceil_div_size(work_bytes, kCacheLineBytes);
    const size_t lines_q = num_lines / slabs_per_group;
    const size_t lines_r = num_lines % slabs_per_group;
    const size_t dispatch_chunks = std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
    const size_t task_q = total_tasks / dispatch_chunks;
    const size_t task_r = total_tasks % dispatch_chunks;

    parallel_for.run(size_t{0u}, dispatch_chunks, [&](size_t c_begin, size_t c_end) noexcept {
        for (size_t c = c_begin; c < c_end; ++c) {
            const size_t t_begin = c * task_q + std::min<size_t>(c, task_r);
            const size_t t_end = (c + 1u) * task_q + std::min<size_t>(c + 1u, task_r);
            for (size_t t = t_begin; t < t_end; ++t) {
                const uint32_t g = static_cast<uint32_t>(t / slabs_per_group);
                const size_t s = t % slabs_per_group;
                const size_t line_begin = s * lines_q + std::min<size_t>(s, lines_r);
                const size_t line_end = (s + 1u) * lines_q + std::min<size_t>(s + 1u, lines_r);
                const size_t b_begin = line_begin * kCacheLineBytes;
                const size_t b_end = std::min<size_t>(work_bytes, line_end * kCacheLineBytes);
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
        const uint8_t shift8 = omega8(static_cast<uint8_t>(blk_coord));
        const size_t base_byte_off = plane_start + sb;
        if (uniq_count == 1u) {
            kt.fft_subcoset_gf8(work_buf, w_slab, src_p[q] + sb, row_stride,
                                log_t, 0u, unique_offs[0], shift8, 0u, len);
            std::memcpy(out_ptrs[uniq_first_out[0]] + base_byte_off, work_buf, len);
        } else {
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
        const uint16_t shift16 = omega16(static_cast<uint16_t>(blk_coord));
        const ConstPlaneSlab ss = make_const_slab2(src_p[q0] + sb, src_p[q0 + 1u] + sb, row_stride);
        const size_t base_byte_off = static_cast<size_t>(q0) * plane_bytes + sb;
        if (uniq_count == 1u) {
            const size_t half_plane_sz = static_cast<size_t>(domain_t >> 1u) * w_slab;
            uint8_t* const w0 = work_buf;
            uint8_t* const w1 = work_buf + half_plane_sz;
            kt.fft_subcoset_gf16(make_slab2(w0, w1, w_slab), ss, log_t, 0u, unique_offs[0],
                                 shift16, 0u, len);
            uint8_t* const dst0 = out_ptrs[uniq_first_out[0]] + base_byte_off;
            std::memcpy(dst0, w0, len);
            std::memcpy(dst0 + plane_bytes, w1, len);
        } else {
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
    const uint32_t shift32 = omega32(blk_coord);
    const ConstPlaneSlab ss = make_const_slab4(
        src_p[0] + sb, src_p[1] + sb, src_p[2] + sb, src_p[3] + sb, row_stride);
    if (uniq_count == 1u) {
        const size_t half_plane_sz = static_cast<size_t>(domain_t >> 1u) * w_slab;
        uint8_t* const w0 = work_buf;
        uint8_t* const w1 = work_buf + half_plane_sz;
        uint8_t* const w2 = work_buf + 2u * half_plane_sz;
        uint8_t* const w3 = work_buf + 3u * half_plane_sz;
        kt.fft_subcoset_gf32(make_slab4(w0, w1, w2, w3, w_slab), ss, log_t, 0u, unique_offs[0],
                             shift32, 0u, len);
        uint8_t* const dst0 = out_ptrs[uniq_first_out[0]] + sb;
        std::memcpy(dst0, w0, len);
        std::memcpy(dst0 + plane_bytes, w1, len);
        std::memcpy(dst0 + 2u * plane_bytes, w2, len);
        std::memcpy(dst0 + 3u * plane_bytes, w3, len);
    } else {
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

struct EmitSetReqItem {
    uint32_t blk = 0u;
    uint32_t off = 0u;
    uint32_t out_idx = 0u;
};

struct EmitSetBlockGroup {
    uint32_t blk = 0u;
    uint32_t item_begin = 0u;
    uint32_t item_end = 0u;
    uint32_t uniq_begin = 0u;
    uint32_t uniq_count = 0u;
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

inline void pack_dual_row_to_wire(const uint8_t* d_lo,
                                  const uint8_t* d_hi,
                                  size_t plane_bytes,
                                  uint8_t* dst) noexcept {
    std::memcpy(dst, d_lo, plane_bytes);
    std::memcpy(dst + plane_bytes, d_hi, plane_bytes);
    std::memcpy(dst + size_t{2u} * plane_bytes, d_lo + plane_bytes, plane_bytes);
    std::memcpy(dst + size_t{3u} * plane_bytes, d_hi + plane_bytes, plane_bytes);
}

// Cache-blocked superset-zeta SOS transform on one plane slice `[col_off, col_off + len)`:
//   y[j] <- XOR_{k >=_S j} y[k]  over bit positions S = active_bits[0..num_active-1].
// All 1-bit stages commute; tiling bits < 11 per 2048-row block keeps inner stages L2-hot
// even at M = 16,384 / 65,536.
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

    if (rows <= tile_rows) {
        for (uint32_t a = 0u; a < num_active; ++a) {
            const uint32_t step = uint32_t{1u} << active_bits[a];
            const uint32_t dbl = step << 1u;
            for (uint32_t base = 0u; base < rows; base += dbl) {
                for (uint32_t off = 0u; off < step; ++off) {
                    kt.xor_buf(p + static_cast<size_t>(base + off) * stride,
                               p + static_cast<size_t>(base + off + step) * stride, len);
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
        for (uint32_t tile_base = 0u; tile_base < rows; tile_base += tile_rows) {
            uint8_t* const tp = p + static_cast<size_t>(tile_base) * stride;
            for (uint32_t a = 0u; a < split_idx; ++a) {
                const uint32_t step = uint32_t{1u} << active_bits[a];
                const uint32_t dbl = step << 1u;
                for (uint32_t base = 0u; base < tile_rows; base += dbl) {
                    for (uint32_t off = 0u; off < step; ++off) {
                        kt.xor_buf(tp + static_cast<size_t>(base + off) * stride,
                                   tp + static_cast<size_t>(base + off + step) * stride, len);
                    }
                }
            }
        }
    }
    for (uint32_t a = split_idx; a < num_active; ++a) {
        const uint32_t step = uint32_t{1u} << active_bits[a];
        const uint32_t dbl = step << 1u;
        for (uint32_t base = 0u; base < rows; base += dbl) {
            for (uint32_t off = 0u; off < step; ++off) {
                kt.xor_buf(p + static_cast<size_t>(base + off) * stride,
                           p + static_cast<size_t>(base + off + step) * stride, len);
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
        const uint32_t eff_log_m = std::min<uint32_t>(log_m, 16u);
        const uint32_t b = omega32(epoch << 16u);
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
        if (log_t > 16u) {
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

    const size_t mask_bytes = align_up(static_cast<size_t>(K), kWorkspaceAlignment);
    size_t total = 0u;
    if (mask_bytes < static_cast<size_t>(K) ||
        !checked_add_size(poly_bytes, mask_bytes, total)) {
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
    // and persistent right-sibling DFS traversal cache (Full policy only, log_m >= 5).
    size_t dual_bytes = 0u;
    size_t dual_simd = 0u;
    size_t dual_stride = 0u;
    uint32_t epoch_rows = 0u;
    uint32_t epoch_log_rows = 0u;
    size_t one_epoch_dual = 0u;
    bool has_dfs = false;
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
        dfs_leaf_log = has_dfs ? std::min<uint32_t>(epoch_log_rows, 8u) : 0u;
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
        }
    }

    // Alignment slack for initial bump pointer + per-allocation rounding.
    if (!checked_add_size(total, kWorkspaceAlignment * 8u, total)) {
        return false;
    }

    out.T = T;
    out.log_t = log_t;
    out.L = L;
    out.L_simd = L_simd;
    out.row_stride = row_stride;
    out.one_plane = one_plane;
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
    const size_t one_worker = (one_dual > one_4p) ? one_dual : one_4p;
    size_t total = 0u;
    if (!checked_mul_size(one_worker, threads, total) ||
        !checked_add_size(total, kWorkspaceAlignment * 4u, total)) {
        return 0u;
    }
    return total;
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
        static_cast<uint8_t*>(ws.alloc_bytes(static_cast<size_t>(K), kWorkspaceAlignment));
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
    }

    // All workspace allocations succeeded; safe to initialize new_mask without clobbering
    // any live same-arena state on a failed reset().
    std::memset(new_mask, 0, static_cast<size_t>(K));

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
        const uint32_t tw = lch_twiddle_idx(st, base);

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
        if (stage_threads > 1u && half >= 2u) {
            const size_t chunks = std::min<size_t>(static_cast<size_t>(half), stage_threads);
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

    std::memset(present_mask_, 1, static_cast<size_t>(k_));
    added_count_ = k_;
    folded_prefix_ = k_;
    finalized_ = true;
    return Status::Ok;
}

// ============================================================================
// Horizon-Free Additive Epoch Rebase & Persistent Right-Sibling DFS Engine
// ============================================================================

void FountainEncoder::ensure_epoch_dual_(uint32_t epoch,
                                         const ParallelForFn& parallel_for) noexcept {
    if (epoch_valid_ && epoch_cache_epoch_ == epoch) {
        return;
    }

    const uint32_t M = epoch_rows_;
    const size_t L = plane_bytes_;
    const size_t src_stride = row_stride_;
    const size_t dst_stride = dual_stride_;

    if (epoch == 0u) {
        // Epoch 0 (Tier 2, M <= 256): pack plane_[0..3] once into Dual-Group [P0|P2]/[P1|P3]
        // so single-leaf PhiLCH16 streaming reads contiguous dual rows across all Tier-2 blocks.
        const bool do_tail_zero = (dual_bytes_ < dst_stride);
        const size_t tail_len = dst_stride - dual_bytes_;
        for (uint32_t r = 0u; r < M; ++r) {
            const size_t soff = static_cast<size_t>(r) * src_stride;
            const size_t doff = static_cast<size_t>(r) * dst_stride;
            std::memcpy(epoch_dual_[0] + doff, plane_[0] + soff, L);
            std::memcpy(epoch_dual_[0] + doff + L, plane_[2] + soff, L);
            std::memcpy(epoch_dual_[1] + doff, plane_[1] + soff, L);
            std::memcpy(epoch_dual_[1] + doff + L, plane_[3] + soff, L);
            if (do_tail_zero) {
                zero_small_tail(epoch_dual_[0] + doff + dual_bytes_, tail_len);
                zero_small_tail(epoch_dual_[1] + doff + dual_bytes_, tail_len);
            }
        }
        epoch_cache_epoch_ = 0u;
        epoch_valid_ = true;
        dfs_valid_ = false;
        return;
    }

    AdditiveRebasePlan plan{};
    plan.init(log_t_, epoch_log_rows_, epoch);

    const KernelTable& kt = get_kernels();
    const auto& log_tbl = gf16_log_exp_tables();
    const size_t dual_wb = work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, dst_stride);

    // Compact list of non-zero outer GF(2^16) weights for T > 65,536 (h >= 1).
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

    // Keep MTU/moderate payloads (L <= 512 B, e.g. S <= 2048 B) as a single full-width slab so
    // Step 2 runs on 2 contiguous Dual-Group planes (zero tiny-slab call overhead) while dynamic
    // row-tiling inside superset_zeta_plane_slice keeps inner stages 100% L2-resident. For large
    // payloads (L > 512 B, e.g. S >= 4 KiB), tile columns in 512 B slabs for cache locality.
    constexpr size_t kMaxRebaseSlabL = size_t{512u};
    const size_t slab_l = (L <= kMaxRebaseSlabL) ? L : kMaxRebaseSlabL;

    auto process_col_range = [&](size_t col_begin, size_t col_end) noexcept {
        for (size_t cb = col_begin; cb < col_end;) {
            const size_t ce = std::min<size_t>(col_end, cb + slab_l);
            const size_t len = ce - cb;
            const bool do_tail_zero = (ce == L) && (dual_bytes_ < dst_stride);
            const uint32_t hi_blocks = (M + 255u) >> 8u;

            // Step 1: Outer fold (if T > 65,536) + Pre-scale by w_k into epoch_dual_[0..1].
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
                        uint8_t* const d0 = epoch_dual_[0] + doff + cb;
                        uint8_t* const d1 = epoch_dual_[1] + doff + cb;
                        uint8_t* const d2 = epoch_dual_[0] + doff + L + cb;
                        uint8_t* const d3 = epoch_dual_[1] + doff + L + cb;
                        scale_4plane_row(kt, d0, d1, d2, d3, plane_[0] + soff, plane_[1] + soff,
                                         plane_[2] + soff, plane_[3] + soff, wk, len);
                        if (do_tail_zero) {
                            zero_small_tail(epoch_dual_[0] + doff + dual_bytes_,
                                            dst_stride - dual_bytes_);
                            zero_small_tail(epoch_dual_[1] + doff + dual_bytes_,
                                            dst_stride - dual_bytes_);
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
                        uint8_t* const d0 = epoch_dual_[0] + doff + cb;
                        uint8_t* const d1 = epoch_dual_[1] + doff + cb;
                        uint8_t* const d2 = epoch_dual_[0] + doff + L + cb;
                        uint8_t* const d3 = epoch_dual_[1] + doff + L + cb;

                        const size_t s0_off = static_cast<size_t>(k) * src_stride + cb;
                        std::memcpy(d0, plane_[0] + s0_off, len);
                        std::memcpy(d1, plane_[1] + s0_off, len);
                        std::memcpy(d2, plane_[2] + s0_off, len);
                        std::memcpy(d3, plane_[3] + s0_off, len);

                        for (uint32_t m = 0u; m < nz_cnt; ++m) {
                            const size_t sh_off =
                                (static_cast<size_t>(nz_h[m] << 16u) | k) * src_stride + cb;
                            mul_add_2plane_gf16_opt(kt, d0, d1, plane_[0] + sh_off,
                                                    plane_[1] + sh_off, nz_a[m], len);
                            mul_add_2plane_gf16_opt(kt, d2, d3, plane_[2] + sh_off,
                                                    plane_[3] + sh_off, nz_a[m], len);
                        }

                        const uint32_t wk =
                            (k_hi == 0u) ? plan.w_lo[k_lo]
                                         : gf32_mul_log_with_tables(wh, plan.w_lo[k_lo], log_tbl);
                        scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wk, len);
                        if (do_tail_zero) {
                            zero_small_tail(epoch_dual_[0] + doff + dual_bytes_,
                                            dst_stride - dual_bytes_);
                            zero_small_tail(epoch_dual_[1] + doff + dual_bytes_,
                                            dst_stride - dual_bytes_);
                        }
                    }
                }
            }

            // Step 2: Plane-outermost L2-resident Superset-Zeta SOS.
            if (cb == 0u && ce == L) {
                superset_zeta_plane_slice(kt, epoch_dual_[0], dst_stride, M, plan.active_bits,
                                          plan.num_active, 0u, dual_wb);
                superset_zeta_plane_slice(kt, epoch_dual_[1], dst_stride, M, plan.active_bits,
                                          plan.num_active, 0u, dual_wb);
            } else {
                superset_zeta_plane_slice(kt, epoch_dual_[0], dst_stride, M, plan.active_bits,
                                          plan.num_active, cb, len);
                superset_zeta_plane_slice(kt, epoch_dual_[0], dst_stride, M, plan.active_bits,
                                          plan.num_active, L + cb, len);
                superset_zeta_plane_slice(kt, epoch_dual_[1], dst_stride, M, plan.active_bits,
                                          plan.num_active, cb, len);
                superset_zeta_plane_slice(kt, epoch_dual_[1], dst_stride, M, plan.active_bits,
                                          plan.num_active, L + cb, len);
            }

            // Step 3: In-place post-scale by w_k^{-1} (k == 0 has w_0^{-1} == 1).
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
                    uint8_t* const d0 = epoch_dual_[0] + doff + cb;
                    uint8_t* const d1 = epoch_dual_[1] + doff + cb;
                    uint8_t* const d2 = epoch_dual_[0] + doff + L + cb;
                    uint8_t* const d3 = epoch_dual_[1] + doff + L + cb;
                    scale_4plane_row(kt, d0, d1, d2, d3, d0, d1, d2, d3, wki, len);
                }
            }

            cb = ce;
        }
    };

    const uint64_t rebase_fp = checked_footprint_u64(M, packet_bytes_);
    const uint32_t eff_threads = effective_parallel_threads(parallel_for, config_, rebase_fp, true);
    const size_t min_par_cols =
        align_up(ceil_div_size(effective_min_slab_bytes(config_), size_t{4u}), kCacheLineBytes);
    const size_t max_chunks = (min_par_cols > 0u) ? (L / min_par_cols) : size_t{0u};
    if (eff_threads > 1u && max_chunks >= size_t{2u}) {
        const size_t chunks = std::min<size_t>(static_cast<size_t>(eff_threads), max_chunks);
        const size_t full_lines = L / kCacheLineBytes;
        const size_t l_q = full_lines / chunks;
        const size_t l_r = full_lines % chunks;
        parallel_for.run(size_t{0u}, chunks, [&](size_t c_begin, size_t c_end) noexcept {
            if (c_begin >= c_end) {
                return;
            }
            const size_t cb = (c_begin * l_q + std::min<size_t>(c_begin, l_r)) * kCacheLineBytes;
            const size_t ce =
                (c_end == chunks) ? L
                                  : ((c_end * l_q + std::min<size_t>(c_end, l_r)) * kCacheLineBytes);
            if (cb < ce) {
                process_col_range(cb, ce);
            }
        });
    } else {
        process_col_range(0u, L);
    }

    epoch_cache_epoch_ = epoch;
    epoch_valid_ = true;
    dfs_valid_ = false;
}

void FountainEncoder::dfs_eval_leaf_(uint32_t epoch,
                                     uint32_t local_blk,
                                     uint32_t leaf,
                                     const ParallelForFn& parallel_for) noexcept {
    if (dfs_valid_ && dfs_epoch_ == epoch && dfs_local_blk_ == local_blk &&
        leaf + 1u == dfs_next_leaf_) {
        return;
    }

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

    const size_t min_par_dual =
        align_up(ceil_div_size(effective_min_slab_bytes(config_), size_t{2u}), kCacheLineBytes);

    auto run_dual_col_parallel = [&](uint32_t rows_fp, auto&& col_fn) noexcept {
        const uint64_t fp = checked_footprint_u64(rows_fp, packet_bytes_);
        const uint32_t eff_t = effective_parallel_threads(parallel_for, config_, fp, true);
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
    };

    // Single-leaf small-block case (M in {32, 64, 128, 256}, log_m == leaf_log, epoch >= 1):
    // Fused zero-copy out-of-place PhiLCH16 directly from epoch_dual_ -> dfs_dual_.
    if (log_m == leaf_log) {
        const PlaneSlab dst_slab = make_slab2(dfs_dual_[0], dfs_dual_[1], ds);
        const ConstPlaneSlab src_slab = make_const_slab2(epoch_dual_[0], epoch_dual_[1], ds);
        run_dual_col_parallel(M, [&](size_t b0, size_t b1) noexcept {
            kt.fft_subcoset_gf16(dst_slab, src_slab, log_m, log_m, 0u, blk_shift16, b0, b1);
        });
        dfs_valid_ = true;
        dfs_epoch_ = epoch;
        dfs_local_blk_ = local_blk;
        dfs_next_leaf_ = 1u;
        return;
    }

    // Multi-leaf right-sibling DFS (log_m >= 9, leaf_log == 8, leaf_size == 256).
    // Every outer stage st in [8, log_m) has eval_s_gf16(st, shift) < 256 (pure GF(2^8)!),
    // so d_lo and d_hi decouple completely and descend plane-outermost for L2 locality.
    auto descend_planes = [&](uint32_t top_level, size_t b0, size_t b1) noexcept {
        if (top_level <= 8u) {
            return;
        }
        const size_t len = b1 - b0;
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint8_t* const dp = dfs_dual_[p];
            for (uint32_t st = top_level; st-- > 8u;) {
                const uint32_t half = uint32_t{1u} << st;
                const uint32_t base = leaf_off & ~((half << 1u) - 1u);
                const uint16_t cur_shift =
                    static_cast<uint16_t>(blk_shift16 ^ omega16(static_cast<uint16_t>(base)));
                const uint8_t w8 = static_cast<uint8_t>(eval_s_gf16(st, cur_shift));
                if (w8 == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const size_t ox = static_cast<size_t>(base + i) * ds + b0;
                        const size_t oy = static_cast<size_t>(base + half + i) * ds + b0;
                        kt.xor_buf(dp + oy, dp + ox, len);
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const size_t ox = static_cast<size_t>(base + i) * ds + b0;
                        const size_t oy = static_cast<size_t>(base + half + i) * ds + b0;
                        kt.bfly_r2_fwd_gf8(dp + ox, dp + oy, w8, len);
                    }
                }
            }
        }
    };

    const PlaneSlab leaf_slab = make_slab2(
        dfs_dual_[0] + static_cast<size_t>(leaf_off) * ds,
        dfs_dual_[1] + static_cast<size_t>(leaf_off) * ds, ds);

    // Advance (sequential or forward-skip) from already-cached right-sibling subtrees.
    if (dfs_valid_ && dfs_epoch_ == epoch && dfs_local_blk_ == local_blk &&
        leaf >= dfs_next_leaf_) {
        const uint32_t prev_leaf = dfs_next_leaf_ - 1u;
        const uint32_t top_level = 8u + floor_log2(prev_leaf ^ leaf);
        const uint32_t work_rows = uint32_t{1u} << top_level;
        run_dual_col_parallel(work_rows, [&](size_t b0, size_t b1) noexcept {
            descend_planes(top_level, b0, b1);
            kt.fft_gf16(leaf_slab, 8u, leaf_shift16, b0, b1);
        });
        dfs_next_leaf_ = leaf + 1u;
        return;
    }

    // Fresh entry into block (epoch, local_blk) at arbitrary starting leaf:
    // Top stage st_top = log_m - 1 reads directly from epoch_dual_ (epoch >= 1) or
    // 4-plane plane_ (epoch == 0) into dfs_dual_ with L1-hot fused top butterfly.
    const uint32_t st_top = log_m - 1u;
    const uint32_t half_top = M >> 1u;
    const uint8_t w8_top = static_cast<uint8_t>(eval_s_gf16(st_top, blk_shift16));
    const bool go_right_top = ((leaf_off >> st_top) & 1u) != 0u;

    if (epoch >= 1u) {
        run_dual_col_parallel(M, [&](size_t b0, size_t b1) noexcept {
            const size_t len = b1 - b0;
            const bool do_tail = (b1 == dual_wb) && (dual_wb < ds);
            const size_t tail_len = ds - dual_wb;
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint8_t* const sp = epoch_dual_[p];
                uint8_t* const dp = dfs_dual_[p];
                if (!go_right_top) {
                    for (uint32_t i = 0u; i < half_top; ++i) {
                        const size_t ox = static_cast<size_t>(i) * ds;
                        const size_t oy = static_cast<size_t>(i + half_top) * ds;
                        uint8_t* const dx = dp + ox + b0;
                        uint8_t* const dy = dp + oy + b0;
                        std::memcpy(dx, sp + ox + b0, len);
                        std::memcpy(dy, sp + oy + b0, len);
                        if (do_tail) {
                            zero_small_tail(dp + ox + dual_wb, tail_len);
                            zero_small_tail(dp + oy + dual_wb, tail_len);
                        }
                        if (w8_top == 0u) {
                            kt.xor_buf(dy, dx, len);
                        } else {
                            kt.bfly_r2_fwd_gf8(dx, dy, w8_top, len);
                        }
                    }
                } else {
                    const uint8_t w8_r = static_cast<uint8_t>(w8_top ^ 1u);
                    for (uint32_t i = 0u; i < half_top; ++i) {
                        const size_t ox = static_cast<size_t>(i) * ds;
                        const size_t oy = static_cast<size_t>(i + half_top) * ds;
                        uint8_t* const dy = dp + oy + b0;
                        std::memcpy(dy, sp + ox + b0, len);
                        if (do_tail) {
                            zero_small_tail(dp + oy + dual_wb, tail_len);
                        }
                        if (w8_r == 1u) {
                            kt.xor_buf(dy, sp + oy + b0, len);
                        } else if (w8_r != 0u) {
                            kt.mul_add_gf8(dy, sp + oy + b0, w8_r, len);
                        }
                    }
                }
            }
            descend_planes(st_top, b0, b1);
            kt.fft_gf16(leaf_slab, 8u, leaf_shift16, b0, b1);
        });
    } else {
        // Tier 2 (epoch == 0): fused 4-plane -> Dual-Group pack + top butterfly (row-parallelizable).
        const size_t L = plane_bytes_;
        const size_t rs = row_stride_;
        auto top_range = [&](size_t i_begin, size_t i_end) noexcept {
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint8_t* const s_lo = plane_[p];
                const uint8_t* const s_hi = plane_[p + 2u];
                uint8_t* const dp = dfs_dual_[p];
                if (!go_right_top) {
                    for (size_t i = i_begin; i < i_end; ++i) {
                        const size_t sx_off = i * rs;
                        const size_t sy_off = (i + half_top) * rs;
                        uint8_t* const dx = dp + i * ds;
                        uint8_t* const dy = dp + (i + half_top) * ds;
                        std::memcpy(dx, s_lo + sx_off, L);
                        std::memcpy(dx + L, s_hi + sx_off, L);
                        std::memcpy(dy, s_lo + sy_off, L);
                        std::memcpy(dy + L, s_hi + sy_off, L);
                        if (dual_bytes_ < ds) {
                            zero_small_tail(dx + dual_bytes_, ds - dual_bytes_);
                            zero_small_tail(dy + dual_bytes_, ds - dual_bytes_);
                        }
                        if (w8_top == 0u) {
                            kt.xor_buf(dy, dx, dual_wb);
                        } else {
                            kt.bfly_r2_fwd_gf8(dx, dy, w8_top, dual_wb);
                        }
                    }
                } else {
                    const uint8_t w8_r = static_cast<uint8_t>(w8_top ^ 1u);
                    for (size_t i = i_begin; i < i_end; ++i) {
                        const size_t sx_off = i * rs;
                        const size_t sy_off = (i + half_top) * rs;
                        uint8_t* const dy = dp + (i + half_top) * ds;
                        std::memcpy(dy, s_lo + sx_off, L);
                        std::memcpy(dy + L, s_hi + sx_off, L);
                        if (dual_bytes_ < ds) {
                            zero_small_tail(dy + dual_bytes_, ds - dual_bytes_);
                        }
                        if (w8_r == 1u) {
                            kt.xor_buf(dy, s_lo + sy_off, L);
                            kt.xor_buf(dy + L, s_hi + sy_off, L);
                        } else if (w8_r != 0u) {
                            kt.mul_add_gf8(dy, s_lo + sy_off, w8_r, L);
                            kt.mul_add_gf8(dy + L, s_hi + sy_off, w8_r, L);
                        }
                    }
                }
            }
        };

        const uint64_t top_fp = checked_footprint_u64(M, packet_bytes_);
        const uint32_t top_threads =
            effective_parallel_threads(parallel_for, config_, top_fp, false);
        if (top_threads > 1u && half_top >= 4u) {
            const size_t chunks = std::min<size_t>(static_cast<size_t>(half_top), top_threads);
            const size_t q_i = static_cast<size_t>(half_top) / chunks;
            const size_t r_i = static_cast<size_t>(half_top) % chunks;
            parallel_for.run(size_t{0u}, chunks, [&](size_t cb_i, size_t ce_i) noexcept {
                const size_t ib = cb_i * q_i + std::min<size_t>(cb_i, r_i);
                const size_t ie = ce_i * q_i + std::min<size_t>(ce_i, r_i);
                top_range(ib, ie);
            });
        } else {
            top_range(0u, static_cast<size_t>(half_top));
        }

        run_dual_col_parallel(half_top, [&](size_t b0, size_t b1) noexcept {
            descend_planes(st_top, b0, b1);
            kt.fft_gf16(leaf_slab, 8u, leaf_shift16, b0, b1);
        });
    }

    dfs_valid_ = true;
    dfs_epoch_ = epoch;
    dfs_local_blk_ = local_blk;
    dfs_next_leaf_ = leaf + 1u;
}

// ============================================================================
// Rateless Repair Emission (Lazy Tier 1 -> 2 -> 3 Escalation)
// ============================================================================

Status FountainEncoder::emit_repair_planes(uint32_t repair_idx,
                                           QuarterPlaneView out_planes,
                                           Workspace& scratch) noexcept {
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
    const bool dfs_eligible = (config_.single_emit_cache_rows > 0u) &&
                              (dfs_dual_[0] != nullptr) &&
                              (req_tier != Tier::Tier8);

    // 1. Fast-path HIT on persistent 256-row (or M-row for M in {32..256}) dfs_dual_ leaf cache.
    if (dfs_eligible) {
        const uint32_t log_m = epoch_log_rows_;
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
        const uint32_t in_blk = coord & (epoch_rows_ - 1u);
        const uint32_t leaf = in_blk >> leaf_log;
        if (dfs_valid_ && dfs_epoch_ == epoch && dfs_local_blk_ == local_blk &&
            (leaf + 1u == dfs_next_leaf_)) {
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            const uint8_t* const d0 = dfs_dual_[0] + row_off;
            const uint8_t* const d1 = dfs_dual_[1] + row_off;
            std::memcpy(out_planes.plane[0], d0, plane_bytes_);
            std::memcpy(out_planes.plane[1], d1, plane_bytes_);
            std::memcpy(out_planes.plane[2], d0 + plane_bytes_, plane_bytes_);
            std::memcpy(out_planes.plane[3], d1 + plane_bytes_, plane_bytes_);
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
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 3. Sequential miss -> promote directly into persistent right-sibling dfs_dual_ (0 scratch).
    //    Sequentiality is derived strictly from existing dfs_*/cache_* bounds (64-bit arithmetic
    //    prevents UINT32_MAX + 1 wraparound; zero FountainEncoder header/ABI changes).
    if (dfs_eligible) {
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        bool is_seq_next = false;
        if (dfs_valid_) {
            const uint64_t dfs_end =
                (static_cast<uint64_t>(dfs_epoch_) << 16u) +
                (static_cast<uint64_t>(dfs_local_blk_) << epoch_log_rows_) +
                (static_cast<uint64_t>(dfs_next_leaf_) << leaf_log);
            is_seq_next = (static_cast<uint64_t>(coord) == dfs_end);
        }
        if (!is_seq_next) {
            if (cache_rows_ > 0u) {
                if (cache_valid_) {
                    const uint64_t cache_end =
                        (static_cast<uint64_t>(cache_blk_) << log_t_) +
                        static_cast<uint64_t>(cache_sub_offset_) +
                        static_cast<uint64_t>(cache_rows_);
                    is_seq_next = (static_cast<uint64_t>(coord) == cache_end);
                }
            } else if (cache_sub_offset_ == 1u) {
                is_seq_next =
                    (static_cast<uint64_t>(coord) == static_cast<uint64_t>(cache_blk_) + 1u);
            }
        }
        if (is_seq_next) {
            const uint32_t log_m = epoch_log_rows_;
            const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
            const uint32_t in_blk = coord & (epoch_rows_ - 1u);
            const uint32_t leaf = in_blk >> leaf_log;
            if (epoch >= 1u || log_m == leaf_log) {
                ensure_epoch_dual_(epoch, ParallelForFn{});
            }
            dfs_eval_leaf_(epoch, local_blk, leaf, ParallelForFn{});
            cache_valid_ = false;
            cache_blk_ = 0u;
            cache_sub_offset_ = 0u;
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            const uint8_t* const d0 = dfs_dual_[0] + row_off;
            const uint8_t* const d1 = dfs_dual_[1] + row_off;
            std::memcpy(out_planes.plane[0], d0, plane_bytes_);
            std::memcpy(out_planes.plane[1], d1, plane_bytes_);
            std::memcpy(out_planes.plane[2], d0 + plane_bytes_, plane_bytes_);
            std::memcpy(out_planes.plane[3], d1 + plane_bytes_, plane_bytes_);
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 4. Cold / non-sequential miss: lightweight micro-coset or single-point fold (preserves TTFR).
    //    Select dual vs 4-plane path using the prospective hit count; commit last_t3_epoch_/hits_
    //    only after scratch allocation succeeds so failed WorkspaceTooSmall calls never mutate state.
    const KernelTable& kt = get_kernels();
    const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};
    const uint32_t prospective_t3_hits =
        (epoch == last_t3_epoch_)
            ? ((last_t3_hits_ < std::numeric_limits<uint32_t>::max()) ? (last_t3_hits_ + 1u)
                                                                      : last_t3_hits_)
            : 1u;
    const bool use_epoch_single =
        (epoch_dual_[0] != nullptr) && should_use_epoch_rebase(log_t_, epoch) &&
        ((epoch_valid_ && epoch_cache_epoch_ == epoch) || (prospective_t3_hits >= 16u));

    // Optional micro-coset cache for cold / Tier-1 single-packet emit_repair() calls.
    if (cache_rows_ > 0u) {
        const uint32_t sub_off = off & ~(cache_rows_ - 1u);
        bool filled_from_epoch = false;
        if (use_epoch_single) {
            Workspace::Scope dual_scope(scratch);
            const size_t half_m = static_cast<size_t>(epoch_rows_ >> 1u);
            size_t dual_plane_sz = 0u;
            if (checked_mul_size(half_m, dual_stride_, dual_plane_sz)) {
                uint8_t* d0 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                uint8_t* d1 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                if (d0 != nullptr && d1 != nullptr) {
                    ensure_epoch_dual_(epoch, ParallelForFn{});
                    const uint32_t local_blk =
                        (epoch_log_rows_ < 16u) ? ((coord & 0xFFFFu) >> epoch_log_rows_) : 0u;
                    const uint32_t local_sub_off =
                        (coord & (epoch_rows_ - 1u)) & ~(cache_rows_ - 1u);
                    const uint16_t shift16 =
                        (epoch_log_rows_ < 16u)
                            ? omega16(static_cast<uint16_t>(local_blk << epoch_log_rows_))
                            : uint16_t{0u};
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
            Workspace::Scope plane_scope(scratch);
            uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
            if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t_ >> 1u),
                                     row_stride_, scratch_p)) {
                return Status::WorkspaceTooSmall;
            }
            eval_subcoset_planes(kt, config_, src_p, scratch_p, row_stride_, packet_bytes_, wb,
                                 domain_t_, log_t_, base_tier_, blk,
                                 cache_log_rows_, sub_off, ParallelForFn{});
            for (uint32_t r = 0u; r < cache_rows_; ++r) {
                const size_t row_off = static_cast<size_t>(r) * row_stride_;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memcpy(cache_plane_[q] + row_off, scratch_p[q] + row_off, plane_bytes_);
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
        record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    // Uncached single-point w^1 subtree-skipping evaluation (sub_log_n = 0, T - 1 half-butterflies).
    if (use_epoch_single) {
        Workspace::Scope dual_scope(scratch);
        const size_t half_m = static_cast<size_t>(epoch_rows_ >> 1u);
        size_t dual_plane_sz = 0u;
        if (checked_mul_size(half_m, dual_stride_, dual_plane_sz)) {
            uint8_t* d0 = static_cast<uint8_t*>(
                scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
            uint8_t* d1 = static_cast<uint8_t*>(
                scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
            if (d0 != nullptr && d1 != nullptr) {
                ensure_epoch_dual_(epoch, ParallelForFn{});
                const uint32_t local_blk =
                    (epoch_log_rows_ < 16u) ? ((coord & 0xFFFFu) >> epoch_log_rows_) : 0u;
                const uint32_t local_off = coord & (epoch_rows_ - 1u);
                const uint16_t shift16 =
                    (epoch_log_rows_ < 16u)
                        ? omega16(static_cast<uint16_t>(local_blk << epoch_log_rows_))
                        : uint16_t{0u};
                const size_t dual_wb =
                    work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, dual_stride_);
                kt.fft_subcoset_gf16(
                    make_slab2(d0, d1, dual_stride_),
                    make_const_slab2(epoch_dual_[0], epoch_dual_[1], dual_stride_),
                    epoch_log_rows_, 0u, local_off, shift16, 0u, dual_wb);
                std::memcpy(out_planes.plane[0], d0, plane_bytes_);
                std::memcpy(out_planes.plane[1], d1, plane_bytes_);
                std::memcpy(out_planes.plane[2], d0 + plane_bytes_, plane_bytes_);
                std::memcpy(out_planes.plane[3], d1 + plane_bytes_, plane_bytes_);
                if (dfs_dual_[0] != nullptr && config_.single_emit_cache_rows > 0u) {
                    cache_blk_ = coord;
                    cache_sub_offset_ = 1u;
                }
                record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
                active_tier_ = max_tier(active_tier_, req_tier);
                ++emitted_repairs_;
                return Status::Ok;
            }
        }
    }

    Workspace::Scope scope(scratch);
    uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t_ >> 1u),
                             row_stride_, scratch_p)) {
        return Status::WorkspaceTooSmall;
    }
    eval_subcoset_planes(kt, config_, src_p, scratch_p, row_stride_, packet_bytes_, wb,
                         domain_t_, log_t_, base_tier_, blk,
                         0u, off, ParallelForFn{});

    for (uint32_t q = 0u; q < 4u; ++q) {
        std::memcpy(out_planes.plane[q], scratch_p[q], plane_bytes_);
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
                                    size_t* out_bytes) noexcept {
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
    const bool dfs_eligible = (config_.single_emit_cache_rows > 0u) &&
                              (dfs_dual_[0] != nullptr) &&
                              (req_tier != Tier::Tier8);

    // 1. Fast-path HIT on persistent 256-row (or M-row for M in {32..256}) dfs_dual_ leaf cache.
    //    req_tier != Tier8 guarantees wire_len == 4 * plane_bytes_ (exact match for pack_dual_row_to_wire).
    if (dfs_eligible) {
        const uint32_t log_m = epoch_log_rows_;
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
        const uint32_t in_blk = coord & (epoch_rows_ - 1u);
        const uint32_t leaf = in_blk >> leaf_log;
        if (dfs_valid_ && dfs_epoch_ == epoch && dfs_local_blk_ == local_blk &&
            (leaf + 1u == dfs_next_leaf_)) {
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            pack_dual_row_to_wire(dfs_dual_[0] + row_off, dfs_dual_[1] + row_off,
                                  plane_bytes_, out);
            if (out_bytes != nullptr) {
                *out_bytes = wire_len;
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
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 3. Sequential miss -> promote directly into persistent right-sibling dfs_dual_ (0 scratch).
    //    Sequentiality is derived strictly from existing dfs_*/cache_* bounds (64-bit arithmetic
    //    prevents UINT32_MAX + 1 wraparound; zero FountainEncoder header/ABI changes).
    if (dfs_eligible) {
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        bool is_seq_next = false;
        if (dfs_valid_) {
            const uint64_t dfs_end =
                (static_cast<uint64_t>(dfs_epoch_) << 16u) +
                (static_cast<uint64_t>(dfs_local_blk_) << epoch_log_rows_) +
                (static_cast<uint64_t>(dfs_next_leaf_) << leaf_log);
            is_seq_next = (static_cast<uint64_t>(coord) == dfs_end);
        }
        if (!is_seq_next) {
            if (cache_rows_ > 0u) {
                if (cache_valid_) {
                    const uint64_t cache_end =
                        (static_cast<uint64_t>(cache_blk_) << log_t_) +
                        static_cast<uint64_t>(cache_sub_offset_) +
                        static_cast<uint64_t>(cache_rows_);
                    is_seq_next = (static_cast<uint64_t>(coord) == cache_end);
                }
            } else if (cache_sub_offset_ == 1u) {
                is_seq_next =
                    (static_cast<uint64_t>(coord) == static_cast<uint64_t>(cache_blk_) + 1u);
            }
        }
        if (is_seq_next) {
            const uint32_t log_m = epoch_log_rows_;
            const uint32_t local_blk = (log_m < 16u) ? ((coord & 0xFFFFu) >> log_m) : 0u;
            const uint32_t in_blk = coord & (epoch_rows_ - 1u);
            const uint32_t leaf = in_blk >> leaf_log;
            if (epoch >= 1u || log_m == leaf_log) {
                ensure_epoch_dual_(epoch, ParallelForFn{});
            }
            dfs_eval_leaf_(epoch, local_blk, leaf, ParallelForFn{});
            cache_valid_ = false;
            cache_blk_ = 0u;
            cache_sub_offset_ = 0u;
            const size_t row_off = static_cast<size_t>(in_blk) * dual_stride_;
            pack_dual_row_to_wire(dfs_dual_[0] + row_off, dfs_dual_[1] + row_off,
                                  plane_bytes_, out);
            if (out_bytes != nullptr) {
                *out_bytes = wire_len;
            }
            record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
            active_tier_ = max_tier(active_tier_, req_tier);
            ++emitted_repairs_;
            return Status::Ok;
        }
    }

    // 4. Cold / non-sequential miss: lightweight micro-coset or single-point fold (preserves TTFR).
    //    Select dual vs 4-plane path using the prospective hit count; commit last_t3_epoch_/hits_
    //    only after scratch allocation succeeds so failed WorkspaceTooSmall calls never mutate state.
    const KernelTable& kt = get_kernels();
    const size_t wb = work_bytes_for_isa(kt, plane_bytes_, simd_bytes_, row_stride_);
    const uint8_t* const src_p[4] = {plane_[0], plane_[1], plane_[2], plane_[3]};
    const uint32_t prospective_t3_hits =
        (epoch == last_t3_epoch_)
            ? ((last_t3_hits_ < std::numeric_limits<uint32_t>::max()) ? (last_t3_hits_ + 1u)
                                                                      : last_t3_hits_)
            : 1u;
    const bool use_epoch_single =
        (epoch_dual_[0] != nullptr) && should_use_epoch_rebase(log_t_, epoch) &&
        ((epoch_valid_ && epoch_cache_epoch_ == epoch) || (prospective_t3_hits >= 16u));

    if (cache_rows_ > 0u) {
        const uint32_t sub_off = off & ~(cache_rows_ - 1u);
        bool filled_from_epoch = false;
        if (use_epoch_single) {
            Workspace::Scope dual_scope(scratch);
            const size_t half_m = static_cast<size_t>(epoch_rows_ >> 1u);
            size_t dual_plane_sz = 0u;
            if (checked_mul_size(half_m, dual_stride_, dual_plane_sz)) {
                uint8_t* d0 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                uint8_t* d1 = static_cast<uint8_t*>(
                    scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
                if (d0 != nullptr && d1 != nullptr) {
                    ensure_epoch_dual_(epoch, ParallelForFn{});
                    const uint32_t local_blk =
                        (epoch_log_rows_ < 16u) ? ((coord & 0xFFFFu) >> epoch_log_rows_) : 0u;
                    const uint32_t local_sub_off =
                        (coord & (epoch_rows_ - 1u)) & ~(cache_rows_ - 1u);
                    const uint16_t shift16 =
                        (epoch_log_rows_ < 16u)
                            ? omega16(static_cast<uint16_t>(local_blk << epoch_log_rows_))
                            : uint16_t{0u};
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
            Workspace::Scope plane_scope(scratch);
            uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
            if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t_ >> 1u),
                                     row_stride_, scratch_p)) {
                return Status::WorkspaceTooSmall;
            }
            eval_subcoset_planes(kt, config_, src_p, scratch_p, row_stride_, packet_bytes_, wb,
                                 domain_t_, log_t_, base_tier_, blk,
                                 cache_log_rows_, sub_off, ParallelForFn{});
            for (uint32_t r = 0u; r < cache_rows_; ++r) {
                const size_t row_off = static_cast<size_t>(r) * row_stride_;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memcpy(cache_plane_[q] + row_off, scratch_p[q] + row_off, plane_bytes_);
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
        record_t3_epoch_hit(epoch_dual_[0], log_t_, epoch, last_t3_epoch_, last_t3_hits_);
        active_tier_ = max_tier(active_tier_, req_tier);
        ++emitted_repairs_;
        return Status::Ok;
    }

    if (use_epoch_single) {
        Workspace::Scope dual_scope(scratch);
        const size_t half_m = static_cast<size_t>(epoch_rows_ >> 1u);
        size_t dual_plane_sz = 0u;
        if (checked_mul_size(half_m, dual_stride_, dual_plane_sz)) {
            uint8_t* d0 = static_cast<uint8_t*>(
                scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
            uint8_t* d1 = static_cast<uint8_t*>(
                scratch.alloc_bytes(dual_plane_sz, kWorkspaceAlignment));
            if (d0 != nullptr && d1 != nullptr) {
                ensure_epoch_dual_(epoch, ParallelForFn{});
                const uint32_t local_blk =
                    (epoch_log_rows_ < 16u) ? ((coord & 0xFFFFu) >> epoch_log_rows_) : 0u;
                const uint32_t local_off = coord & (epoch_rows_ - 1u);
                const uint16_t shift16 =
                    (epoch_log_rows_ < 16u)
                        ? omega16(static_cast<uint16_t>(local_blk << epoch_log_rows_))
                        : uint16_t{0u};
                const size_t dual_wb =
                    work_bytes_for_isa(kt, dual_bytes_, dual_simd_bytes_, dual_stride_);
                kt.fft_subcoset_gf16(
                    make_slab2(d0, d1, dual_stride_),
                    make_const_slab2(epoch_dual_[0], epoch_dual_[1], dual_stride_),
                    epoch_log_rows_, 0u, local_off, shift16, 0u, dual_wb);
                pack_dual_row_to_wire(d0, d1, plane_bytes_, out);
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
        }
    }

    Workspace::Scope scope(scratch);
    uint8_t* scratch_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!alloc_plane_scratch(scratch, static_cast<size_t>(domain_t_ >> 1u),
                             row_stride_, scratch_p)) {
        return Status::WorkspaceTooSmall;
    }
    eval_subcoset_planes(kt, config_, src_p, scratch_p, row_stride_, packet_bytes_, wb,
                         domain_t_, log_t_, base_tier_, blk,
                         0u, off, ParallelForFn{});
    fountain_pack_from_planes(scratch_p[0], scratch_p[1], scratch_p[2], scratch_p[3],
                              packet_bytes_, wire_len, out);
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

    size_t full_blk_bytes = 0u;
    size_t half_blk_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(domain_t_), row_stride_, full_blk_bytes) ||
        !checked_mul_size(full_blk_bytes, size_t{4u}, full_blk_bytes) ||
        !checked_mul_size(static_cast<size_t>(domain_t_ >> 1u), row_stride_, half_blk_bytes) ||
        !checked_mul_size(half_blk_bytes, size_t{4u}, half_blk_bytes)) {
        return Status::InvalidSize;
    }

    const size_t avail_scratch = scratch.remaining();
    if (avail_scratch < half_blk_bytes) {
        return Status::WorkspaceTooSmall;
    }
    const bool allow_full_block = (avail_scratch >= full_blk_bytes + kWorkspaceAlignment * 4u);

    constexpr size_t kMaxWaveTasks = 256u;
    CosetTask wave[kMaxWaveTasks];
    size_t wave_count = 0u;
    Status wave_status = Status::Ok;

    auto pack_task_outputs = [&](const CosetTask& task,
                                 uint8_t* const buf_p[4],
                                 const ParallelForFn& pack_pf) noexcept {
        const uint32_t n_out = task.want_end - task.want_begin;
        const uint32_t base_row = task.want_begin - task.sub_offset;
        const uint32_t blk_coord = task.blk << log_t_;
        const Tier eval_tier = max_tier(base_tier_, tier_for_coord(blk_coord));
        const size_t wire_len =
            (eval_tier == Tier::Tier8) ? packet_bytes_ : align_up(packet_bytes_, size_t{4u});

        auto pack_range = [&](size_t b, size_t e) noexcept {
            for (size_t j = b; j < e; ++j) {
                const size_t row_off = (static_cast<size_t>(base_row) + j) * row_stride_;
                fountain_pack_from_planes(buf_p[0] + row_off, buf_p[1] + row_off,
                                          buf_p[2] + row_off, buf_p[3] + row_off,
                                          packet_bytes_, wire_len,
                                          out_ptrs[task.out_base_idx + j]);
            }
        };

        const uint64_t pack_footprint = checked_footprint_u64(n_out, wire_len);
        const uint32_t pack_threads =
            effective_parallel_threads(pack_pf, config_, pack_footprint, true);
        if (pack_threads > 1u && n_out >= 4u) {
            const size_t chunks = std::min<size_t>(static_cast<size_t>(n_out), pack_threads);
            const size_t p_q = static_cast<size_t>(n_out) / chunks;
            const size_t p_r = static_cast<size_t>(n_out) % chunks;
            pack_pf.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t jb = cb * p_q + std::min<size_t>(cb, p_r);
                const size_t je = ce * p_q + std::min<size_t>(ce, p_r);
                pack_range(jb, je);
            });
        } else {
            pack_range(size_t{0u}, static_cast<size_t>(n_out));
        }
    };

    auto flush_wave = [&]() noexcept {
        if (wave_count == 0u || !is_ok(wave_status)) {
            wave_count = 0u;
            return;
        }

        size_t max_rows = static_cast<size_t>(domain_t_ >> 1u);
        uint64_t total_wave_ops = 0u;
        Tier wave_max_tier = base_tier_;
        for (size_t t = 0u; t < wave_count; ++t) {
            if (wave[t].sub_log_n == log_t_) {
                max_rows = static_cast<size_t>(domain_t_);
            }
            total_wave_ops += subcoset_cost(domain_t_, wave[t].sub_log_n);
            wave_max_tier = max_tier(wave_max_tier, tier_for_coord(wave[t].blk << log_t_));
        }
        const uint64_t wave_footprint =
            (total_wave_ops > std::numeric_limits<uint64_t>::max() / std::max<size_t>(size_t{1u}, packet_bytes_))
                ? std::numeric_limits<uint64_t>::max()
                : (total_wave_ops * static_cast<uint64_t>(packet_bytes_));
        const uint32_t eff_coset_threads =
            effective_parallel_threads(parallel_for, config_, wave_footprint, false);
        const thresholds::ParallelPlan plan =
            thresholds::choose_parallel_plan(domain_t_, packet_bytes_,
                                             std::max<uint32_t>(1u, eff_coset_threads));

        const size_t bytes_per_worker = max_rows * row_stride_ * 4u;
        const size_t min_slab = effective_min_slab_bytes(config_);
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

        const size_t rem = scratch.remaining();

        if (try_coset_parallel) {
            Workspace::Scope par_scope(scratch);
            // Each worker allocates 4 planes of (max_rows * row_stride_), which is already an
            // exact multiple of kWorkspaceAlignment (64B). At most one initial alignment gap of
            // < 64B is consumed across all workers, so (rem - kWorkspaceAlignment) / bytes_per_worker
            // matches required_emit_scratch_bytes(K, S, N) without off-by-1 truncation.
            const size_t max_by_mem =
                (rem >= kWorkspaceAlignment && bytes_per_worker > 0u)
                    ? ((rem - kWorkspaceAlignment) / bytes_per_worker)
                    : size_t{0u};
            const size_t num_workers = std::min<size_t>(
                std::min<size_t>(wave_count, static_cast<size_t>(eff_coset_threads)),
                std::min<size_t>(max_by_mem, size_t{128u}));

            if (num_workers >= 2u) {
                uint8_t* worker_p[128][4]{};
                bool all_ok = true;
                for (size_t w = 0u; w < num_workers; ++w) {
                    if (!alloc_plane_scratch(scratch, max_rows, row_stride_, worker_p[w])) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    const size_t t_q = wave_count / num_workers;
                    const size_t t_r = wave_count % num_workers;
                    parallel_for.run(size_t{0u}, num_workers,
                                     [&](size_t wb_idx, size_t we_idx) noexcept {
                        for (size_t slot = wb_idx; slot < we_idx; ++slot) {
                            const size_t t_begin = slot * t_q + std::min<size_t>(slot, t_r);
                            const size_t t_end = (slot + 1u) * t_q + std::min<size_t>(slot + 1u, t_r);
                            for (size_t t = t_begin; t < t_end; ++t) {
                                eval_subcoset_planes(
                                    kt, config_, src_p, worker_p[slot], row_stride_, packet_bytes_, wb,
                                    domain_t_, log_t_, base_tier_,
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
        if (!alloc_plane_scratch(scratch, max_rows, row_stride_, buf_p)) {
            wave_status = Status::WorkspaceTooSmall;
            wave_count = 0u;
            return;
        }

        for (size_t t = 0u; t < wave_count; ++t) {
            eval_subcoset_planes(kt, config_, src_p, buf_p, row_stride_, packet_bytes_, wb,
                                 domain_t_, log_t_, base_tier_,
                                 wave[t].blk, wave[t].sub_log_n, wave[t].sub_offset,
                                 parallel_for);
            pack_task_outputs(wave[t], buf_p, parallel_for);
        }
        wave_count = 0u;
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
    const size_t wire_len_t23 = size_t{4u} * plane_bytes_;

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
        if (pack_threads > 1u && n_out >= 4u) {
            const size_t chunks = std::min<size_t>(static_cast<size_t>(n_out), pack_threads);
            const size_t p_q = static_cast<size_t>(n_out) / chunks;
            const size_t p_r = static_cast<size_t>(n_out) % chunks;
            pack_pf.run(size_t{0u}, chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t jb = cb * p_q + std::min<size_t>(cb, p_r);
                const size_t je = ce * p_q + std::min<size_t>(ce, p_r);
                pack_range(jb, je);
            });
        } else {
            pack_range(size_t{0u}, static_cast<size_t>(n_out));
        }
    };

    auto emit_via_dfs_leaves = [&](uint32_t ep,
                                   uint64_t range_begin,
                                   uint64_t range_end,
                                   uint32_t out_base) noexcept {
        const uint32_t M = epoch_rows_;
        const uint32_t log_m = epoch_log_rows_;
        const uint32_t leaf_log = dfs_leaf_log_ & kDfsLeafLogMask;
        const uint32_t leaf_size = uint32_t{1u} << leaf_log;
        uint64_t p = range_begin;
        uint32_t o = out_base;
        while (p < range_end) {
            const uint32_t c32 = static_cast<uint32_t>(p);
            const uint32_t local_blk = (log_m < 16u) ? ((c32 & 0xFFFFu) >> log_m) : 0u;
            const uint32_t in_blk = c32 & (M - 1u);
            const uint32_t leaf = in_blk >> leaf_log;
            const uint32_t leaf_lo = in_blk & (leaf_size - 1u);
            const uint32_t leaf_span = static_cast<uint32_t>(
                std::min<uint64_t>(range_end - p, static_cast<uint64_t>(leaf_size - leaf_lo)));
            dfs_eval_leaf_(ep, local_blk, leaf, parallel_for);
            pack_dual_rows(dfs_dual_[0], dfs_dual_[1], (leaf << leaf_log) + leaf_lo, leaf_span, o,
                           parallel_for);
            p += leaf_span;
            o += leaf_span;
        }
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
                (ep_span >= 16u) ||
                (last_t3_hits_ >= 16u);

            if (engage_epoch) {
                flush_wave();
                if (!is_ok(wave_status)) {
                    break;
                }
                ensure_epoch_dual_(epoch, parallel_for);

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
                        Workspace::Scope par_dual_scope(scratch);
                        const size_t rem = scratch.remaining();
                        const size_t max_by_mem =
                            (rem >= kWorkspaceAlignment && one_dual_worker > 0u)
                                ? ((rem - kWorkspaceAlignment) / one_dual_worker)
                                : size_t{0u};
                        const size_t num_workers = std::min<size_t>(
                            std::min<size_t>(static_cast<size_t>(num_full64),
                                             static_cast<size_t>(eff_t)),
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
                                    if (dfs_dual_[0] != nullptr) {
                                        emit_via_dfs_leaves(epoch, cur_coord, full_begin,
                                                            out_cursor);
                                    } else {
                                        emit_small_epoch_range(cur_coord, full_begin, out_cursor,
                                                               w_d0[0], w_d1[0]);
                                    }
                                }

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
                                    if (dfs_dual_[0] != nullptr) {
                                        emit_via_dfs_leaves(epoch, full_end, ep_end, tail_out);
                                    } else {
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
                    if (dfs_dual_[0] != nullptr) {
                        emit_via_dfs_leaves(epoch, cur_coord, ep_end, out_cursor);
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
                                emit_small_epoch_range(cur_coord, ep_end, out_cursor, wd0, wd1);
                                handled = true;
                            }
                        }
                    }
                }
            }
        } else if (epoch == 0u && log_t_ >= 9u && dfs_dual_[0] != nullptr &&
                   ep_span < domain_t_) {
            // Path B: Tier-2 Persistent Dual-Group PhiLCH16 DFS for sub-block streaming (T >= 512)
            const uint32_t first_c32 = static_cast<uint32_t>(cur_coord);
            const uint32_t first_lblk = (first_c32 & 0xFFFFu) >> epoch_log_rows_;
            const uint32_t first_leaf =
                (first_c32 & (epoch_rows_ - 1u)) >> (dfs_leaf_log_ & kDfsLeafLogMask);
            const bool dfs_warm_hit =
                dfs_valid_ && dfs_epoch_ == 0u && dfs_local_blk_ == first_lblk &&
                (first_leaf + 1u >= dfs_next_leaf_);
            if (ep_span >= 16u || dfs_warm_hit) {
                flush_wave();
                if (!is_ok(wave_status)) {
                    break;
                }
                emit_via_dfs_leaves(0u, cur_coord, ep_end, out_cursor);
                handled = true;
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

Status FountainEncoder::emit_repair_set(const uint32_t* repair_indices,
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
    if (repair_indices == nullptr || out_ptrs == nullptr) {
        return Status::InvalidArgument;
    }

    const uint32_t max_r = max_repair_count(k_);
    uint32_t max_coord = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
        if (repair_indices[i] >= max_r) {
            return Status::CapacityExceeded;
        }
        const uint32_t coord = static_cast<uint32_t>(
            static_cast<uint64_t>(domain_t_) + repair_indices[i]);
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
        active_tier_ = max_tier(active_tier_, req_tier);
        emitted_repairs_ += count;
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

    const uint32_t mask_t = domain_t_ - 1u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t coord = static_cast<uint32_t>(
            static_cast<uint64_t>(domain_t_) + repair_indices[i]);
        items[i] = EmitSetReqItem{coord >> log_t_, coord & mask_t, i};
    }

    std::sort(items, items + count, [](const EmitSetReqItem& a, const EmitSetReqItem& b) noexcept {
        if (a.blk != b.blk) return a.blk < b.blk;
        if (a.off != b.off) return a.off < b.off;
        return a.out_idx < b.out_idx;
    });

    uint32_t num_groups = 0u;
    uint32_t uniq_cursor = 0u;
    uint32_t max_blk_unique = 0u;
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

    auto run_group_serial = [&](const EmitSetBlockGroup& grp,
                                uint8_t* work_buf,
                                uint8_t** target_ptrs) noexcept {
        const Tier eval_tier = max_tier(base_tier_, tier_for_coord(grp.blk << log_t_));
        const uint32_t pg_count = tier_group_count(eval_tier);
        const uint32_t pl = 4u / pg_count;
        const size_t w_slab = choose_emit_slab_bytes(domain_t_, pl, row_stride_);
        for (uint32_t pg = 0u; pg < pg_count; ++pg) {
            for (size_t sb = 0u; sb < plane_bytes_; sb += w_slab) {
                emit_group_slab_direct(
                    kt, src_p, row_stride_, packet_bytes_, plane_bytes_,
                    domain_t_, log_t_, eval_tier, grp.blk,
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
                                                domain_t_, log_t_, eval_tier, grp.blk,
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
                                domain_t_, log_t_, eval_tier, grp.blk,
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
        active_tier_ = max_tier(active_tier_, req_tier);
        emitted_repairs_ += count;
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
        active_tier_ = max_tier(active_tier_, req_tier);
        emitted_repairs_ += count;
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

    active_tier_ = max_tier(active_tier_, req_tier);
    emitted_repairs_ += count;
    return Status::Ok;
}

}  // namespace serval
