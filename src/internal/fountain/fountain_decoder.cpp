// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 1: Horizon-Free Artin-Schreier Tower-LCH Rateless Fountain Decoder
//
// Exact Algorithmic Regimes (verified against Phase-1 math audits):
//   - ZeroLoss         (e_0 == 0): direct copy/no-op.
//   - RegimeA_Direct   (1 <= e_0 <= direct_cauchy_max_erasures):
//       Exact Swap-Ratio Eq. (2) tiled Cauchy matrix-matrix multiply.
//   - RegimeA_Residual (optional, residual_fastpath_max_erasures > direct_cauchy_max_erasures,
//                       1-2 repair blocks):
//       Unweighted base-tier IFFT_0 -> fft_targets residual subtraction -> Eq. (1)
//       e_0 x e_0 Cauchy inverse solve.
//   - RegimeB_Dense / RegimeC_Sparse / RegimeBC_Hybrid (e_0 > direct_cauchy_max_erasures):
//       * Complete single repair block fastpath when e_0 == K == T and 1 block.
//       * Block 0: z_m = P(omega_m) * L(omega_m) / R(omega_m) -> IFFT_0 -> deriv_novel.
//       * Dense repair blocks (blk >= 1): w_tilde_r = P(omega_r) * L(omega_r) / (C_b^2 * R'(omega_r))
//         (EXPONENT -2!) -> input-pruned IFFT_{blk} -> XOR into g -> output-pruned FFT_0 onto L_0.
//       * Regime C sparse finisher (k_s > 0):
//           - min(k_s, e_0) <= sparse_direct_max_count: direct tiled Cauchy over
//             w_r = P(omega_r) * L(omega_r) / (s_t(omega_r) * R'(omega_r)).
//           - else: frequency-cached binary subproduct-tree payload merge
//             sum w_r / (x ^ omega_r) = N_sp(x) / A_sp(x) -> size-T fft_targets(N_sp) ->
//             divide by A_sp(omega_l) -> XOR into G[l].
//       * Final post-scale: P(omega_l) = (R(omega_l) / L'(omega_l)) * G[l].
//
// Zero exceptions, zero RTTI, zero hot-path heap allocations (all state & scratch carved
// from Workspace&), compiled strictly at baseline ISA (SIMD dispatched via KernelTable).

#if defined(__AVX__) || defined(__AVX2__) || defined(__GFNI__) || defined(__AVX512F__) || \
    defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || defined(__POPCNT__) || \
    defined(__PCLMUL__)
# error "src/internal/fountain/fountain_decoder.cpp must be compiled at strict baseline ISA"
#endif

#include "cheetah_rateless/fountain.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "cheetah_rateless/tower.hpp"
#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/workspace.hpp"
#include "core/thresholds.hpp"
#include "kernels/kernels.hpp"
#include "poly/poly_trees.hpp"

namespace serval {

namespace detail {

struct FountainDecoderState {
    uint8_t* src_plane[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* rep_plane[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* src_present = nullptr;

    uint32_t* rep_packet_id = nullptr;
    uint32_t* rep_coord = nullptr;
    uint32_t* rep_heap = nullptr;
    uint32_t max_rep_coord = 0u;
    uint32_t max_rep_slot = 0u;
    bool rep_heap_built = false;

    // Open-addressing hash table of accepted repair packet IDs.
    // Separate occupancy array allows ALL uint32_t packet IDs [0, 0xFFFFFFFF] (full 2^32 horizon).
    uint32_t* rep_hash_keys = nullptr;
    uint8_t* rep_hash_used = nullptr;
    uint32_t rep_hash_mask = 0u;

    uint8_t* scratch_buf = nullptr;
    size_t scratch_bytes = 0u;

    uint32_t k = 0u;
    uint32_t domain_t = 0u;
    uint32_t log_t = 0u;
    size_t packet_bytes = 0u;
    size_t plane_bytes = 0u;
    size_t simd_bytes = 0u;
    size_t row_stride = 0u;
    bool planes_populated = true;
};

// Internal test-only dispatch observability & tight-scratch hooks (non-ABI; zero overhead &
// zero atomic writes when disabled; trivially .bss-initialized with 0 __cxa_guard / 0 ctors;
// plain free functions only so no struct definition is ever duplicated across TUs).
// Counter IDs:
//   0 = regb_fft_targets_calls
//   1 = regb_full_fft_calls
//   2 = regb_compact_calls
//   3 = regb_full_stride_calls
//   4 = residual_log_direct_calls
//   5 = residual_tiled_fallback_calls
static constexpr uint32_t kDiagRegbFftTargets = 0u;
static constexpr uint32_t kDiagRegbFullFft = 1u;
static constexpr uint32_t kDiagRegbCompact = 2u;
static constexpr uint32_t kDiagRegbFullStride = 3u;
static constexpr uint32_t kDiagResidualLogDirect = 4u;
static constexpr uint32_t kDiagResidualTiledFallback = 5u;
static constexpr uint32_t kFountainDiagCounterCount = 6u;

static std::atomic<bool> g_fountain_diag_enabled{false};
static std::atomic<uint64_t> g_fountain_diag_counters[kFountainDiagCounterCount]{};
static std::atomic<size_t> g_test_residual_step3_cap_bytes{0u};
static std::atomic<size_t> g_test_cauchy_matmul_cap_bytes{0u};

static inline void fountain_diag_inc(uint32_t id) noexcept {
    if (g_fountain_diag_enabled.load(std::memory_order_relaxed) &&
        id < kFountainDiagCounterCount) {
        g_fountain_diag_counters[id].fetch_add(1u, std::memory_order_relaxed);
    }
}

void fountain_diag_set_enabled(bool enabled) noexcept {
    g_fountain_diag_enabled.store(enabled, std::memory_order_relaxed);
}

void fountain_diag_reset() noexcept {
    for (uint32_t i = 0u; i < kFountainDiagCounterCount; ++i) {
        g_fountain_diag_counters[i].store(0u, std::memory_order_relaxed);
    }
}

uint64_t fountain_diag_get(uint32_t id) noexcept {
    return (id < kFountainDiagCounterCount)
               ? g_fountain_diag_counters[id].load(std::memory_order_relaxed)
               : 0u;
}

void fountain_set_test_residual_step3_cap(size_t max_bytes) noexcept {
    g_test_residual_step3_cap_bytes.store(max_bytes, std::memory_order_relaxed);
}

void fountain_set_test_cauchy_matmul_cap(size_t max_bytes) noexcept {
    g_test_cauchy_matmul_cap_bytes.store(max_bytes, std::memory_order_relaxed);
}

}  // namespace detail

namespace {

// ============================================================================
// Overflow-Safe Size & Workspace Budget Helpers
// ============================================================================

inline constexpr size_t kMaxCauchyTileElems = 65536u;
inline constexpr uint32_t kMaxThreadsBudget = 128u;
inline constexpr size_t kMinParallelSlabAlign = kCacheLineBytes;
inline constexpr size_t kSparseMergeMaxTileBytes = 256u;

static_assert(kSparseMergeMaxTileBytes >= kCacheLineBytes &&
                  (kSparseMergeMaxTileBytes % kCacheLineBytes) == 0u &&
                  (kSparseMergeMaxTileBytes % kSimdAlignment) == 0u,
              "kSparseMergeMaxTileBytes must be a positive multiple of cache-line and SIMD alignment");

[[nodiscard]] inline bool add_checked(size_t a, size_t b, size_t& out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] inline bool mul_checked(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] inline uint64_t mul_sat_u64(uint64_t a, uint64_t b) noexcept {
    if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

// In-place O(n log n) heap/insertion sort (normatively 0 heap allocs & O(1) stack on every STL).
struct RepairPair {
    uint32_t coord = 0u;
    uint32_t slot = 0u;
};

void sort_repair_pairs(RepairPair* a, uint32_t n) noexcept {
    if (n <= 1u) {
        return;
    }
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; ++i) {
            const RepairPair key = a[i];
            uint32_t j = i;
            while (j > 0u && a[j - 1u].coord > key.coord) {
                a[j] = a[j - 1u];
                --j;
            }
            a[j] = key;
        }
        return;
    }
    auto sift_down = [a](uint32_t start, uint32_t count) noexcept {
        uint32_t root = start;
        for (;;) {
            const uint32_t left = root * 2u + 1u;
            if (left >= count) {
                break;
            }
            uint32_t largest = root;
            if (a[left].coord > a[largest].coord) {
                largest = left;
            }
            const uint32_t right = left + 1u;
            if (right < count && a[right].coord > a[largest].coord) {
                largest = right;
            }
            if (largest == root) {
                break;
            }
            std::swap(a[root], a[largest]);
            root = largest;
        }
    };
    for (uint32_t start = n / 2u; start-- > 0u;) {
        sift_down(start, n);
    }
    for (uint32_t end = n; end-- > 1u;) {
        std::swap(a[0], a[end]);
        sift_down(0u, end);
    }
}

// In-place O(n log n) heap/insertion sort for BlockCostEntry (zero heap allocations).
struct BlockCostEntry {
    uint64_t cost = 0u;
    uint32_t count = 0u;
    uint32_t blk_idx = 0u;
};

[[nodiscard]] inline bool block_cost_ratio_less(const BlockCostEntry& a,
                                                const BlockCostEntry& b) noexcept {
    const uint64_t lhs = a.cost * static_cast<uint64_t>(b.count);
    const uint64_t rhs = b.cost * static_cast<uint64_t>(a.count);
    return (lhs != rhs) ? (lhs < rhs) : (a.blk_idx < b.blk_idx);
}

[[nodiscard]] inline bool block_cost_abs_less(const BlockCostEntry& a,
                                              const BlockCostEntry& b) noexcept {
    if (a.cost != b.cost) {
        return a.cost < b.cost;
    }
    if (a.count != b.count) {
        return a.count > b.count;
    }
    return a.blk_idx < b.blk_idx;
}

template <typename Less>
void sort_block_costs(BlockCostEntry* a, uint32_t n, Less less) noexcept {
    if (n <= 1u) {
        return;
    }
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; ++i) {
            const BlockCostEntry key = a[i];
            uint32_t j = i;
            while (j > 0u && less(key, a[j - 1u])) {
                a[j] = a[j - 1u];
                --j;
            }
            a[j] = key;
        }
        return;
    }
    auto sift_down = [a, &less](uint32_t start, uint32_t count) noexcept {
        uint32_t root = start;
        for (;;) {
            const uint32_t left = root * 2u + 1u;
            if (left >= count) {
                break;
            }
            uint32_t largest = root;
            if (less(a[largest], a[left])) {
                largest = left;
            }
            const uint32_t right = left + 1u;
            if (right < count && less(a[largest], a[right])) {
                largest = right;
            }
            if (largest == root) {
                break;
            }
            std::swap(a[root], a[largest]);
            root = largest;
        }
    };
    for (uint32_t start = n / 2u; start-- > 0u;) {
        sift_down(start, n);
    }
    for (uint32_t end = n; end-- > 1u;) {
        std::swap(a[0], a[end]);
        sift_down(0u, end);
    }
}

// Exact O(count) aligned 2^j-subtree counter for strictly ascending offsets masked by (T - 1).
// Writes a_out[j] = number of occupied 2^j-subtrees for j = 1 .. log_t.
void count_aligned_subtrees(const uint32_t* sorted_vals,
                            uint32_t count,
                            uint32_t mask_t,
                            uint32_t log_t,
                            uint32_t a_out[25]) noexcept {
    a_out[0] = count;
    if (count == 0u || log_t == 0u) {
        for (uint32_t j = 1u; j <= log_t; ++j) {
            a_out[j] = 0u;
        }
        return;
    }
    uint32_t diff_hist[25]{};
    uint32_t prev = sorted_vals[0] & mask_t;
    for (uint32_t i = 1u; i < count; ++i) {
        const uint32_t cur = sorted_vals[i] & mask_t;
        const uint32_t diff = cur ^ prev;
        if (diff != 0u) {
            const uint32_t msb = floor_log2(diff);
            if (msb < log_t) {
                ++diff_hist[msb];
            }
        }
        prev = cur;
    }
    a_out[log_t] = 1u;
    for (uint32_t j = log_t; j-- > 1u;) {
        a_out[j] = a_out[j + 1u] + diff_hist[j];
    }
}

[[nodiscard]] inline uint64_t tier_full_mul_weight(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return 1ull;
        case Tier::Tier16: return 3ull;
        case Tier::Tier32: return 9ull;
    }
    return 9ull;
}

// Exact mask-geometry + Theorem 1.0 stage-tier cost of processing repair block `blk` via
// dense input-pruned IFFT_{blk} + T-row XOR accumulation (in GF8-mul-equivalent pair units).
[[nodiscard]] uint64_t estimate_dense_block_cost(uint32_t blk,
                                                 const uint32_t* sel_coords,
                                                 uint32_t start_idx,
                                                 uint32_t count,
                                                 uint32_t log_t,
                                                 Tier work_tier) noexcept {
    const uint64_t T = uint64_t{1u} << log_t;
    const uint64_t p = static_cast<uint64_t>(tier_planes(work_tier));
    const uint64_t fmul = tier_full_mul_weight(work_tier);
    if (log_t == 0u) {
        return static_cast<uint64_t>(count) * fmul + 2ull * p;
    }
    const uint32_t r = (blk > 0u) ? (log_t + floor_log2(blk)) : 0u;
    const bool promoted_full_ifft = (static_cast<uint64_t>(count) * 4ull >= T);

    uint64_t cost = static_cast<uint64_t>(count) * fmul;
    if (promoted_full_ifft) {
        // Execution promotes count*4 >= T to full fused kt.ifft (T/2 pairs/stage) + zero-fill of
        // T - count inactive rows.
        const uint64_t full_pairs = T >> 1u;
        for (uint32_t j = 1u; j <= log_t; ++j) {
            const uint32_t st = j - 1u;
            uint64_t sw = 1ull;
            if (work_tier == Tier::Tier16) {
                sw = (r >= st + 8u) ? 3ull : 2ull;
            } else if (work_tier == Tier::Tier32) {
                sw = (r >= st + 16u) ? 9ull : ((r >= st + 8u) ? 6ull : 4ull);
            }
            cost += full_pairs * sw;
        }
        if (static_cast<uint64_t>(count) < T) {
            cost += p * (T - static_cast<uint64_t>(count));
        }
    } else {
        uint32_t a[25]{};
        const uint32_t mask_t = static_cast<uint32_t>(T - 1u);
        count_aligned_subtrees(sel_coords + start_idx, count, mask_t, log_t, a);
        for (uint32_t j = 1u; j <= log_t; ++j) {
            const uint32_t st = j - 1u;
            const uint64_t pairs = (uint64_t{1u} << st) * static_cast<uint64_t>(a[j]);
            uint64_t sw = 1ull;
            if (work_tier == Tier::Tier16) {
                sw = (r >= st + 8u) ? 3ull : 2ull;
            } else if (work_tier == Tier::Tier32) {
                sw = (r >= st + 16u) ? 9ull : ((r >= st + 8u) ? 6ull : 4ull);
            }
            cost += pairs * sw;
        }
    }
    // T-row XOR accumulation pass into g_slab (subtracted for 1st dense block when num_sys == 0).
    cost += p * T;
    return cost;
}

// Shift-0 SparsePayloadTree merge cost for k_sp sparse repairs (with max_leaf = 8 leaf term).
[[nodiscard]] uint64_t estimate_c2_merge_cost(uint32_t k_sp, Tier work_tier) noexcept {
    if (k_sp == 0u) {
        return 0ull;
    }
    const uint64_t p = static_cast<uint64_t>(tier_planes(work_tier));
    const uint64_t fmul = tier_full_mul_weight(work_tier);
    const uint32_t q = (k_sp <= 1u) ? 0u : ceil_log2(k_sp);
    const uint64_t k = static_cast<uint64_t>(k_sp);
    uint64_t cost = 3ull * k * fmul;  // Direct leaf evaluation (<= 8 roots/leaf)
    for (uint32_t L = 4u; L <= q; ++L) {
        const uint64_t s8 = static_cast<uint64_t>(std::min<uint32_t>(L, 8u));
        const uint64_t s16 =
            (L > 8u) ? static_cast<uint64_t>(std::min<uint32_t>(L, 16u) - 8u) : 0ull;
        const uint64_t s32 = (L > 16u) ? static_cast<uint64_t>(L - 16u) : 0ull;
        const uint64_t fft_u = (3ull * k * (s8 * 4ull + s16 * 6ull + s32 * 9ull) * p) / 8ull;
        const uint64_t pw_u = 2ull * k * fmul;
        cost += fft_u + pw_u;
    }
    return cost;
}

[[nodiscard]] inline uint64_t stage_twiddle_weight(uint32_t max_coord_in_scope,
                                                   uint32_t st,
                                                   Tier work_tier) noexcept {
    if (work_tier == Tier::Tier8) {
        return 1ull;
    }
    const uint32_t r = (max_coord_in_scope > 0u) ? floor_log2(max_coord_in_scope) : 0u;
    if (work_tier == Tier::Tier16) {
        return (max_coord_in_scope > 0u && r >= st + 8u) ? 3ull : 2ull;
    }
    if (max_coord_in_scope > 0u && r >= st + 16u) {
        return 9ull;
    }
    if (max_coord_in_scope > 0u && r >= st + 8u) {
        return 6ull;
    }
    return 4ull;
}

// Mirrors in-place shift-0 output-pruned `fft_targets_gf{8,16,32}` recursion on sorted targets
// L0[tb..te) inside [local_base, local_base + 2^cq): prices each occupied node using its exact
// local shift `omega(local_base)` (Theorem 1.0 subfield tier) and switches to full-FFT stage
// pricing whenever `(te - tb) * 4 >= 2^cq`. Bounded recursion depth <= 24, zero allocations.
[[nodiscard]] uint64_t estimate_shift0_fft_targets_rec(const uint32_t* L0,
                                                       uint32_t tb,
                                                       uint32_t te,
                                                       uint32_t cq,
                                                       uint32_t local_base,
                                                       Tier work_tier) noexcept {
    if (tb >= te || cq == 0u) {
        return 0ull;
    }
    const uint32_t size = uint32_t{1u} << cq;
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t mid = local_base + half;

    uint32_t lo = tb;
    uint32_t hi = te;
    while (lo < hi) {
        const uint32_t m = lo + ((hi - lo) >> 1u);
        if (L0[m] < mid) {
            lo = m + 1u;
        } else {
            hi = m;
        }
    }
    const uint32_t tm = lo;
    const bool has_lo = (tm > tb);
    const bool has_hi = (tm < te);
    const uint64_t half_u64 = static_cast<uint64_t>(half);

    if (has_lo && !has_hi) {
        // In-place shift-0 lo-only skips work when local_base == 0 (twiddle w = eval_s(st, 0) == 0).
        const uint64_t step_cost =
            (local_base == 0u) ? 0ull : (half_u64 * stage_twiddle_weight(local_base, st, work_tier));
        return step_cost +
               estimate_shift0_fft_targets_rec(L0, tb, tm, st, local_base, work_tier);
    }
    if (!has_lo && has_hi) {
        const uint64_t step_cost = half_u64 * stage_twiddle_weight(local_base, st, work_tier);
        return step_cost +
               estimate_shift0_fft_targets_rec(L0, tm, te, st, mid, work_tier);
    }
    if ((te - tb) * 4u >= size) {
        // Kernel switches to full size-2^cq FFT over [local_base, local_base + size).
        // Split each full stage's butterfly pairs by exact Theorem 1.0 local twiddle tier:
        // group starting at `base_g` uses GF(2^8) twiddle iff `base_g < 2^(s + 8)` and
        // GF(2^16) iff `base_g < 2^(s + 16)` (boundaries always align between groups).
        if (work_tier == Tier::Tier8) {
            return half_u64 * static_cast<uint64_t>(cq);
        }
        const uint32_t end_c = local_base + size;
        uint64_t cost = 0ull;
        for (uint32_t s = 0u; s < cq; ++s) {
            const uint32_t lim8 =
                (s + 8u < 31u) ? (uint32_t{1u} << (s + 8u)) : std::numeric_limits<uint32_t>::max();
            const uint32_t cut8 = std::clamp(lim8, local_base, end_c);
            const uint64_t pairs8 = static_cast<uint64_t>(cut8 - local_base) >> 1u;
            if (work_tier == Tier::Tier16) {
                const uint64_t pairs16 = half_u64 - pairs8;
                cost += pairs8 * 2ull + pairs16 * 3ull;
            } else {
                const uint32_t lim16 = (s + 16u < 31u) ? (uint32_t{1u} << (s + 16u))
                                                       : std::numeric_limits<uint32_t>::max();
                const uint32_t cut16 = std::clamp(lim16, local_base, end_c);
                const uint64_t pairs_le16 = static_cast<uint64_t>(cut16 - local_base) >> 1u;
                const uint64_t pairs16 = pairs_le16 - pairs8;
                const uint64_t pairs32 = half_u64 - pairs_le16;
                cost += pairs8 * 4ull + pairs16 * 6ull + pairs32 * 9ull;
            }
        }
        return cost;
    }

    const uint64_t step_cost = half_u64 * stage_twiddle_weight(local_base, st, work_tier);
    return step_cost +
           estimate_shift0_fft_targets_rec(L0, tb, tm, st, local_base, work_tier) +
           estimate_shift0_fft_targets_rec(L0, tm, te, st, mid, work_tier);
}

// Extra finish cost of Regime C2 when Block 0 / dense blocks also run Step 2's fft_targets:
// zero-pad [k_sp .. T) + output-pruned shift-0 fft_targets(N_sp, L_0) + e_0 mul_add combine.
[[nodiscard]] uint64_t estimate_c2_finish_base_cost(const uint32_t* L0,
                                                    uint32_t e0,
                                                    uint32_t log_t,
                                                    Tier work_tier) noexcept {
    const uint64_t T = uint64_t{1u} << log_t;
    const uint64_t p = static_cast<uint64_t>(tier_planes(work_tier));
    const uint64_t fmul = tier_full_mul_weight(work_tier);
    uint64_t cost = T * p + static_cast<uint64_t>(e0) * fmul;
    if (log_t == 0u || e0 == 0u) {
        return cost;
    }
    cost += estimate_shift0_fft_targets_rec(L0, 0u, e0, log_t, 0u, work_tier);
    return cost;
}

[[nodiscard]] inline uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

// Knuth Algorithm R backward-shift deletion from linear-probing hash table (zero tombstones).
// Uses separate occupancy array `used` so all uint32_t keys [0, 0xFFFFFFFF] are valid.
void rep_hash_erase(uint32_t* keys, uint8_t* used, uint32_t mask, uint32_t evict_key) noexcept {
    uint32_t i = hash_u32(evict_key) & mask;
    while (used[i] != 0u && keys[i] != evict_key) {
        i = (i + 1u) & mask;
    }
    if (used[i] == 0u) {
        return;
    }
    uint32_t j = i;
    for (;;) {
        j = (j + 1u) & mask;
        if (used[j] == 0u) {
            used[i] = 0u;
            return;
        }
        const uint32_t k = keys[j];
        const uint32_t home = hash_u32(k) & mask;
        const bool home_in_ij =
            (i < j) ? (i < home && home <= j) : (i < home || home <= j);
        if (!home_in_ij) {
            keys[i] = k;
            i = j;
        }
    }
}

void rep_hash_insert(uint32_t* keys, uint8_t* used, uint32_t mask, uint32_t key) noexcept {
    uint32_t pos = hash_u32(key) & mask;
    while (used[pos] != 0u) {
        pos = (pos + 1u) & mask;
    }
    keys[pos] = key;
    used[pos] = 1u;
}

// Binary max-heap of retained repair slot indices ordered by rep_coord[slot]:
// built lazily via Floyd's O(K) heapify only on the first surplus eviction, giving
// O(log K) replacement on adversarial descending surplus floods (0 ns overhead otherwise).
void rep_heap_sift_down(uint32_t* heap,
                        const uint32_t* coords,
                        uint32_t n,
                        uint32_t idx) noexcept {
    const uint32_t slot = heap[idx];
    const uint32_t key = coords[slot];
    for (;;) {
        const uint32_t left = (idx << 1u) + 1u;
        if (left >= n) {
            break;
        }
        uint32_t best = left;
        uint32_t best_key = coords[heap[left]];
        const uint32_t right = left + 1u;
        if (right < n) {
            const uint32_t right_key = coords[heap[right]];
            if (right_key > best_key) {
                best = right;
                best_key = right_key;
            }
        }
        if (key >= best_key) {
            break;
        }
        heap[idx] = heap[best];
        idx = best;
    }
    heap[idx] = slot;
}

void rep_heap_build(uint32_t* heap, const uint32_t* coords, uint32_t n) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        heap[i] = i;
    }
    if (n <= 1u) {
        return;
    }
    for (uint32_t i = n >> 1u; i > 0u; --i) {
        rep_heap_sift_down(heap, coords, n, i - 1u);
    }
}

[[nodiscard]] inline bool aligned_add_checked(size_t& total, size_t bytes) noexcept {
    if (bytes > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
        return false;
    }
    const size_t aligned = align_up(bytes, kWorkspaceAlignment);
    return add_checked(total, aligned, total);
}

[[nodiscard]] inline bool is_saturated_size(size_t v) noexcept {
    return v >= (std::numeric_limits<size_t>::max() - (kWorkspaceAlignment * 2u));
}

[[nodiscard]] inline uint32_t repair_hash_capacity(uint32_t k) noexcept {
    const uint32_t min_cap = (k > (uint32_t{1u} << 30u)) ? (uint32_t{1u} << 31u) : (k * 2u + 1u);
    const uint32_t cap = next_pow2(min_cap < 16u ? 16u : min_cap);
    return (cap < 16u) ? 16u : cap;
}

[[nodiscard]] inline bool is_valid_config(const FountainConfig& cfg) noexcept {
    return cfg.parallel_min_slab_bytes <=
           (std::numeric_limits<size_t>::max() - (kMinParallelSlabAlign - 1u));
}

[[nodiscard]] inline size_t effective_min_slab_bytes(const FountainConfig& cfg) noexcept {
    const size_t raw = (cfg.parallel_min_slab_bytes < kMinParallelSlabAlign)
                           ? kMinParallelSlabAlign
                           : cfg.parallel_min_slab_bytes;
    if (raw > std::numeric_limits<size_t>::max() - (kMinParallelSlabAlign - 1u)) {
        return std::numeric_limits<size_t>::max() & ~(kMinParallelSlabAlign - 1u);
    }
    return align_up(raw, kMinParallelSlabAlign);
}

[[nodiscard]] inline size_t ceil_div_size(size_t n, size_t d) noexcept {
    return (n / d) + ((n % d) != 0u ? size_t{1u} : size_t{0u});
}

[[nodiscard]] inline uint32_t ceil_div_u32(uint32_t n, uint32_t d) noexcept {
    return (n / d) + ((n % d) != 0u ? uint32_t{1u} : uint32_t{0u});
}

[[nodiscard]] inline size_t compute_slab_count(size_t simd_bytes,
                                               size_t min_slab_bytes,
                                               uint32_t target_slabs) noexcept {
    if (simd_bytes == 0u || target_slabs <= 1u || min_slab_bytes == 0u) {
        return 1u;
    }
    const size_t max_slabs = std::max<size_t>(1u, simd_bytes / min_slab_bytes);
    return std::min<size_t>(static_cast<size_t>(target_slabs), max_slabs);
}

inline void compute_slab_bounds(size_t simd_bytes,
                                size_t num_slabs,
                                size_t slab_idx,
                                size_t& byte_begin,
                                size_t& byte_end) noexcept {
    if (num_slabs <= 1u) {
        byte_begin = 0u;
        byte_end = simd_bytes;
        return;
    }
    // Split into 64-byte-aligned blocks so distinct threads never share a cache line.
    const size_t total_blocks = ceil_div_size(simd_bytes, kCacheLineBytes);
    const size_t base_blocks = total_blocks / num_slabs;
    const size_t rem_blocks = total_blocks % num_slabs;
    const size_t start_block = slab_idx * base_blocks + std::min(slab_idx, rem_blocks);
    const size_t count_blocks = base_blocks + (slab_idx < rem_blocks ? 1u : 0u);
    byte_begin = start_block * kCacheLineBytes;
    const size_t raw_end = (start_block + count_blocks) * kCacheLineBytes;
    byte_end = (raw_end < simd_bytes) ? raw_end : simd_bytes;
    if (byte_begin > simd_bytes) {
        byte_begin = simd_bytes;
    }
    if (byte_end < byte_begin) {
        byte_end = byte_begin;
    }
}

[[nodiscard]] inline size_t max_slab_width(size_t simd_bytes, size_t num_slabs) noexcept {
    if (num_slabs <= 1u) {
        return simd_bytes;
    }
    const size_t total_blocks = ceil_div_size(simd_bytes, kCacheLineBytes);
    const size_t max_blocks = ceil_div_size(total_blocks, num_slabs);
    return std::min(simd_bytes, max_blocks * kCacheLineBytes);
}

[[nodiscard]] size_t compute_decode_scratch_bytes(uint32_t K,
                                                  size_t S,
                                                  const FountainConfig& cfg,
                                                  uint32_t max_threads) noexcept {
    const uint32_t T = next_pow2(K);
    if (T == 0u) {
        return 0u;
    }
    const size_t plane_bytes = quarter_plane_bytes(S);
    const size_t row_stride = fountain_plane_row_stride(S);
    if (plane_bytes == 0u || row_stride == 0u) {
        return 0u;
    }
    const size_t simd_bytes = align_up(plane_bytes, kSimdAlignment);
    if (simd_bytes == 0u) {
        return 0u;
    }
    const size_t min_slab = effective_min_slab_bytes(cfg);
    const uint32_t threads = std::clamp<uint32_t>(max_threads == 0u ? 1u : max_threads,
                                                  1u, kMaxThreadsBudget);

    size_t plane_slab_bytes = 0u;
    if (!mul_checked(static_cast<size_t>(T), row_stride, plane_slab_bytes)) {
        return 0u;
    }
    size_t full_4plane_slab = 0u;
    if (!mul_checked(plane_slab_bytes, size_t{4u}, full_4plane_slab)) {
        return 0u;
    }

    size_t total = 0u;

    // Two full 4-plane T-row slabs: g_slab and y_slab (reused across all regimes).
    size_t two_slabs = 0u;
    if (!mul_checked(full_4plane_slab, size_t{2u}, two_slabs) ||
        !aligned_add_checked(total, two_slabs)) {
        return 0u;
    }

    // Small index, sort, block descriptor, and pointer tables (checked arithmetic).
    const size_t k_sz = static_cast<size_t>(K);
    const size_t t_sz = static_cast<size_t>(T);
    size_t m1 = 0u, m2 = 0u, m3 = 0u, m4 = 0u;
    if (!mul_checked(k_sz, sizeof(uint32_t) * 18u, m1) ||
        !mul_checked(t_sz, sizeof(uint32_t) * 4u, m2) ||
        !mul_checked(k_sz, sizeof(void*) * 15u, m3) ||
        !mul_checked(t_sz, sizeof(uint8_t) * 4u, m4) ||
        !aligned_add_checked(total, m1) ||
        !aligned_add_checked(total, m2) ||
        !aligned_add_checked(total, m3) ||
        !aligned_add_checked(total, m4)) {
        return 0u;
    }

    // Cauchy tile matrices (denom + mat_tile), capped strictly at kMaxCauchyTileElems.
    const size_t k_sq = (k_sz <= 256u) ? (k_sz * k_sz) : kMaxCauchyTileElems;
    const size_t tile_elems = std::min<size_t>(k_sq, kMaxCauchyTileElems);
    const size_t cauchy_bytes = 2u * tile_elems * sizeof(uint32_t);
    if (!aligned_add_checked(total, cauchy_bytes)) {
        return 0u;
    }

    // Poly / locator / sparse subproduct-tree worst-case scratch across valid tiers.
    const size_t loc_bytes = poly::swap_ratio_locators_workspace_bytes(Tier::Tier32, T, K);
    const size_t cauchy_wt_bytes = poly::cauchy_burst_weights_workspace_bytes(Tier::Tier32, K);
    const size_t sp_tree_bytes = poly::sparse_payload_tree_workspace_bytes(Tier::Tier32, K);
    if (is_saturated_size(loc_bytes) || is_saturated_size(cauchy_wt_bytes) ||
        is_saturated_size(sp_tree_bytes)) {
        return 0u;
    }

    auto tier_merge_bytes = [&](Tier tier, uint32_t groups, size_t& out) noexcept -> bool {
        // Explicitly guard the historical untiled merge recursion bound once against the unsplit
        // simd_bytes (independent of threads) so pathological (K, S) such as (9, 2^58) continue
        // to return 0 / Status::InvalidSize for ALL max_threads, without falsely rejecting
        // representable 32-bit multi-thread tiled workspaces (e.g. K=8193, S=65024, 4T).
        size_t est_rows = 0u;
        size_t est_planes = 0u;
        size_t untiled_est_bytes = 0u;
        if (!mul_checked(size_t{4u}, t_sz, est_rows) ||
            !mul_checked(est_rows, static_cast<size_t>(tier_planes(tier)), est_planes) ||
            !mul_checked(est_planes, simd_bytes, untiled_est_bytes) ||
            !add_checked(untiled_est_bytes, size_t{16384u}, untiled_est_bytes) ||
            untiled_est_bytes > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
            return false;
        }

        // Step 3 (C2) column-tiles each worker's [b0, b1) slice into <= kSparseMergeMaxTileBytes
        // (256 B) strips, reusing task_buf across tiles with identical column-independent output.
        // Take the maximum tiled pool requirement across all permitted slab counts 1..max_num_slabs
        // (<= kMaxThreadsBudget = 128) so required_workspace_bytes is monotonically non-decreasing
        // in max_threads and reset()'s kMaxThreadsBudget cap always upper-bounds every T <= 128.
        const uint32_t target_slabs = ceil_div_u32(threads, groups);
        const size_t max_num_slabs = compute_slab_count(simd_bytes, min_slab, target_slabs);
        size_t max_out = 0u;
        for (size_t slabs = 1u; slabs <= max_num_slabs; ++slabs) {
            const size_t max_slab_w = max_slab_width(simd_bytes, slabs);
            const size_t tiled_w = std::min<size_t>(max_slab_w, kSparseMergeMaxTileBytes);
            const size_t tiled_aligned_w = align_up(tiled_w, kSimdAlignment);
            size_t est_bytes = 0u;
            if (!mul_checked(est_planes, tiled_aligned_w, est_bytes) ||
                !add_checked(est_bytes, size_t{16384u}, est_bytes) ||
                est_bytes > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                return false;
            }

            const size_t raw_est = poly::sparse_payload_merge_scratch_bytes(tier, K, tiled_w);
            if (is_saturated_size(raw_est)) {
                return false;
            }
            const size_t per_task_raw = std::max(raw_est, est_bytes);
            if (per_task_raw > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                return false;
            }
            const size_t per_task =
                std::max<size_t>(kWorkspaceAlignment, align_up(per_task_raw, kWorkspaceAlignment));

            size_t tasks = 0u;
            size_t req = 0u;
            size_t task_meta = 0u;
            size_t cand = 0u;
            if (!mul_checked(static_cast<size_t>(groups), slabs, tasks) ||
                !mul_checked(tasks, per_task, req) ||
                !mul_checked(tasks, sizeof(uint8_t*) + sizeof(size_t) * 2u, task_meta) ||
                task_meta > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) ||
                !add_checked(req, align_up(task_meta, kWorkspaceAlignment), cand)) {
                return false;
            }
            if (cand > max_out) {
                max_out = cand;
            }
        }
        out = max_out;
        return true;
    };

    size_t sp_merge_bytes = 0u;
    if (!tier_merge_bytes(Tier::Tier32, 1u, sp_merge_bytes)) {
        return 0u;
    }
    if (T <= 32768u) {
        size_t b16 = 0u;
        if (!tier_merge_bytes(Tier::Tier16, 2u, b16)) {
            return 0u;
        }
        sp_merge_bytes = std::max(sp_merge_bytes, b16);
    }
    if (T <= 128u) {
        size_t b8 = 0u;
        if (!tier_merge_bytes(Tier::Tier8, 4u, b8)) {
            return 0u;
        }
        sp_merge_bytes = std::max(sp_merge_bytes, b8);
    }

    const size_t sub_tree_bytes = poly::subproduct_tree_workspace_bytes(Tier::Tier32, K);
    if (is_saturated_size(sub_tree_bytes)) {
        return 0u;
    }
    size_t asp_eval_bytes = 0u;
    if (!add_checked(sub_tree_bytes, align_up(m2, kWorkspaceAlignment), asp_eval_bytes)) {
        return 0u;
    }

    // Feasibility invariant: calling compute_decode_scratch_bytes(..., /*max_threads=*/1u)
    // reserves the conservative serial worst-case 256 B-tiled C2 merge budget (two T-row slabs +
    // worst-case locators including persistent SubproductTree + sp_tree + 1T tiled sp_merge +
    // A_sp eval + 16 KiB alignment slack) AND the explicit 2-block RegimeA_Residual peak budget.
    // Because reset() mandates real_rem >= min_scratch, every decode regime (including 2-block
    // RegimeA_Residual and any partition routed to C2 at serial fallback par_groups=false,
    // num_slabs=1) is guaranteed to fit without WorkspaceTooSmall.
    size_t sparse_total = 0u;
    if (!add_checked(sp_tree_bytes, sp_merge_bytes, sparse_total) ||
        !add_checked(sparse_total, asp_eval_bytes, sparse_total)) {
        return 0u;
    }
    const size_t regime_extra = std::max(sparse_total, cauchy_wt_bytes);

    size_t poly_total = 0u;
    if (!add_checked(loc_bytes, regime_extra, poly_total)) {
        return 0u;
    }

    // Explicit 2-block RegimeA_Residual peak budget (num_sys > 0 && total_blocks == 2):
    //   g_slab (T rows) + y_slab (T rows) are already reserved in `two_slabs`;
    //   delta_slab allocates 4 * e0 * row_stride simultaneously with Step-3 Cauchy burst
    //   weights (or GF8/GF16 log-domain inverse matrix <= cauchy_bytes + 6 * e0 * 4).
    //   Requiring 2 <= e0 <= K - 1 (hence K >= 3) and e0 > eff_tau_direct across every
    //   IsaLevel ensures unreachable dispatches (e.g. K=2 or K<=8 under default config)
    //   charge 0 delta-slab bytes while every reachable 2-block residual decode fits cleanly.
    size_t residual_peak = 0u;
    if (K >= 3u) {
        constexpr IsaLevel kAllIsaLevels[] = {
            IsaLevel::Scalar,
            IsaLevel::Neon,
            IsaLevel::Ssse3,
            IsaLevel::Avx128,
            IsaLevel::Avx2,
            IsaLevel::Avx2Gfni,
            IsaLevel::Avx512,
            IsaLevel::Avx512Gfni,
        };
        uint32_t max_res_e0 = 0u;
        for (IsaLevel isa : kAllIsaLevels) {
            const uint32_t eff_tau_direct =
                (cfg.direct_cauchy_max_erasures == FountainConfig::kAutoThreshold)
                    ? thresholds::mode1_tau_direct(K, S, isa)
                    : cfg.direct_cauchy_max_erasures;
            const uint32_t eff_tau_res =
                (cfg.residual_fastpath_max_erasures == FountainConfig::kAutoThreshold)
                    ? thresholds::mode1_tau_residual(K, isa)
                    : cfg.residual_fastpath_max_erasures;
            const uint32_t cand_e0 = std::min<uint32_t>(K - 1u, eff_tau_res);
            if (cand_e0 >= 2u && cand_e0 > eff_tau_direct && cand_e0 > max_res_e0) {
                max_res_e0 = cand_e0;
            }
        }
        if (max_res_e0 > 0u) {
            size_t delta_plane_bytes = 0u;
            size_t delta_slab_bytes = 0u;
            size_t step3_vec_bytes = 0u;
            if (!mul_checked(static_cast<size_t>(max_res_e0), row_stride, delta_plane_bytes) ||
                delta_plane_bytes >
                    std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) ||
                !mul_checked(align_up(delta_plane_bytes, kWorkspaceAlignment), size_t{4u},
                             delta_slab_bytes) ||
                !mul_checked(static_cast<size_t>(max_res_e0), sizeof(uint32_t) * 6u,
                             step3_vec_bytes)) {
                return 0u;
            }
            const size_t res_cauchy_wt =
                poly::cauchy_burst_weights_workspace_bytes(Tier::Tier32, max_res_e0);
            if (is_saturated_size(res_cauchy_wt) ||
                !aligned_add_checked(residual_peak, delta_slab_bytes) ||
                !aligned_add_checked(residual_peak, res_cauchy_wt) ||
                !aligned_add_checked(residual_peak, step3_vec_bytes) ||
                !aligned_add_checked(residual_peak, size_t{4096u})) {
                return 0u;
            }
        }
    }

    if (!aligned_add_checked(total, std::max(poly_total, residual_peak))) {
        return 0u;
    }

    // Alignment safety padding for Workspace::from_external and internal bump allocations.
    if (!aligned_add_checked(total, size_t{16u * 1024u})) {
        return 0u;
    }
    return total;
}

// ============================================================================
// Field & Kernel Traits Specializations for Tier 1 (GF8), Tier 2 (GF16), Tier 3 (GF32)
// ============================================================================

template <Tier TVal>
struct FieldTraits;

template <>
struct FieldTraits<Tier::Tier8> {
    using Elem = uint8_t;
    static constexpr Tier kTier = Tier::Tier8;
    static constexpr uint32_t kPlaneGroups = 4u;

    static Elem mul(Elem a, Elem b) noexcept { return gf8_mul(a, b); }
    static Elem square(Elem a) noexcept { return gf8_square(a); }
    static Elem inv(Elem a) noexcept { return gf8_inv(a); }
    static Elem div(Elem a, Elem b) noexcept { return gf8_div(a, b); }
    static void batch_inv(const Elem* in, Elem* out, size_t n) noexcept {
        for (size_t i = 0u; i < n; ++i) {
            out[i] = kGf8Tables.inv_table[in[i]];
        }
    }
    static Elem omega(uint32_t coord) noexcept { return omega8(static_cast<uint8_t>(coord)); }
    static Elem eval_s_coord(uint32_t log_t, uint32_t coord) noexcept {
        return static_cast<uint8_t>(eval_s_omega(log_t, coord));
    }

    static bool compute_swap_ratio_locators(uint32_t T_domain,
                                            const uint32_t* lost_sys,
                                            const uint32_t* repair_coords,
                                            uint32_t e0,
                                            poly::SwapRatioLocators<Elem>& out,
                                            Workspace& ws,
                                            poly::SubproductTree<Elem>* out_r_tree = nullptr) noexcept {
        return poly::compute_swap_ratio_locators_gf8(T_domain, lost_sys, repair_coords, e0, out, ws, out_r_tree);
    }

    static bool compute_cauchy_burst_weights(const Elem* y_erased,
                                             const Elem* x_repairs,
                                             uint32_t E,
                                             poly::CauchyBurstWeights<Elem>& out,
                                             Workspace& ws) noexcept {
        return poly::compute_cauchy_burst_weights_gf8(y_erased, x_repairs, E, out, ws);
    }

    static bool build_sparse_payload_tree(const uint32_t* coords,
                                          uint32_t k_s,
                                          poly::SparsePayloadTree<Elem>& out,
                                          Workspace& ws) noexcept {
        return poly::build_sparse_payload_tree_gf8(coords, k_s, out, ws);
    }

    static bool build_sparse_payload_tree_from_tree(const poly::SubproductTree<Elem>& scalar_tree,
                                                    poly::SparsePayloadTree<Elem>& out,
                                                    Workspace& ws) noexcept {
        return poly::build_sparse_payload_tree_from_tree_gf8(scalar_tree, out, ws);
    }

    static void fold_poly_to_coset(const Elem* poly_c,
                                   size_t len,
                                   uint32_t coset_log_n,
                                   Elem shift,
                                   Elem* out_coset) noexcept {
        poly::fold_poly_to_coset_gf8(poly_c, len, coset_log_n, shift, out_coset);
    }

    static void lch_fft_scalar(Elem* buf, uint32_t size, Elem shift) noexcept {
        poly::lch_fft_scalar_gf8(buf, size, shift);
    }

    static bool eval_multipoint(const Elem* poly_c,
                                size_t poly_len,
                                const Elem* eval_elems,
                                uint32_t num_evals,
                                Elem* out_vals,
                                Workspace& ws) noexcept {
        return poly::eval_multipoint_gf8(poly_c, poly_len, eval_elems, num_evals, out_vals, ws);
    }

    static void scale_row(const KernelTable& kt,
                          uint8_t* const dst[4],
                          uint32_t dst_row,
                          const uint8_t* const src[4],
                          uint32_t src_row,
                          size_t row_stride,
                          uint32_t g,
                          Elem c,
                          size_t b0,
                          size_t b1) noexcept {
        kt.scale_gf8(dst[g] + static_cast<size_t>(dst_row) * row_stride + b0,
                     src[g] + static_cast<size_t>(src_row) * row_stride + b0,
                     c, b1 - b0);
    }

    static void scale_row_strided(const KernelTable& kt,
                                  uint8_t* const dst[4],
                                  uint32_t dst_row,
                                  size_t dst_stride,
                                  size_t dst_off,
                                  const uint8_t* const src[4],
                                  uint32_t src_row,
                                  size_t src_stride,
                                  size_t src_off,
                                  uint32_t g,
                                  Elem c,
                                  size_t nbytes) noexcept {
        kt.scale_gf8(dst[g] + static_cast<size_t>(dst_row) * dst_stride + dst_off,
                     src[g] + static_cast<size_t>(src_row) * src_stride + src_off,
                     c, nbytes);
    }

    static void mul_add_row(const KernelTable& kt,
                            uint8_t* const dst[4],
                            uint32_t dst_row,
                            const uint8_t* const src[4],
                            uint32_t src_row,
                            size_t row_stride,
                            uint32_t g,
                            Elem c,
                            size_t b0,
                            size_t b1) noexcept {
        kt.mul_add_gf8(dst[g] + static_cast<size_t>(dst_row) * row_stride + b0,
                       src[g] + static_cast<size_t>(src_row) * row_stride + b0,
                       c, b1 - b0);
    }

    static void xor_row(const KernelTable& kt,
                        uint8_t* const dst[4],
                        uint32_t dst_row,
                        const uint8_t* const src[4],
                        uint32_t src_row,
                        size_t row_stride,
                        uint32_t g,
                        size_t b0,
                        size_t b1) noexcept {
        kt.xor_buf(dst[g] + static_cast<size_t>(dst_row) * row_stride + b0,
                   src[g] + static_cast<size_t>(src_row) * row_stride + b0,
                   b1 - b0);
    }

    static void zero_row(uint8_t* const dst[4],
                         uint32_t dst_row,
                         size_t row_stride,
                         uint32_t g,
                         size_t b0,
                         size_t b1) noexcept {
        std::memset(dst[g] + static_cast<size_t>(dst_row) * row_stride + b0, 0, b1 - b0);
    }

    static void copy_row(uint8_t* const dst[4],
                         uint32_t dst_row,
                         const uint8_t* const src[4],
                         uint32_t src_row,
                         size_t row_stride,
                         uint32_t g,
                         size_t b0,
                         size_t b1) noexcept {
        std::memcpy(dst[g] + static_cast<size_t>(dst_row) * row_stride + b0,
                    src[g] + static_cast<size_t>(src_row) * row_stride + b0,
                    b1 - b0);
    }

    static void fft(const KernelTable& kt,
                    uint8_t* const planes[4],
                    size_t row_stride,
                    uint32_t g,
                    uint32_t log_n,
                    Elem shift,
                    size_t b0,
                    size_t b1) noexcept {
        kt.fft_gf8(planes[g], row_stride, log_n, shift, b0, b1);
    }

    static void ifft(const KernelTable& kt,
                     uint8_t* const planes[4],
                     size_t row_stride,
                     uint32_t g,
                     uint32_t log_n,
                     Elem shift,
                     size_t b0,
                     size_t b1) noexcept {
        kt.ifft_gf8(planes[g], row_stride, log_n, shift, b0, b1);
    }

    static void ifft_pruned(const KernelTable& kt,
                            uint8_t* const planes[4],
                            size_t row_stride,
                            uint32_t g,
                            uint32_t log_n,
                            Elem shift,
                            uint32_t valid_count,
                            const uint8_t* active_mask,
                            size_t b0,
                            size_t b1) noexcept {
        kt.ifft_pruned_gf8(planes[g], row_stride, log_n, shift, valid_count, active_mask, b0, b1);
    }

    static void deriv_novel(const KernelTable& kt,
                            uint8_t* const planes[4],
                            size_t row_stride,
                            uint32_t g,
                            uint32_t len,
                            size_t b0,
                            size_t b1) noexcept {
        deriv_novel_gf8(kt, planes[g], row_stride, len, b0, b1);
    }

    static void fft_targets(const KernelTable& kt,
                            uint8_t* const work_planes[4],
                            const uint8_t* const src_planes[4],
                            size_t row_stride,
                            uint32_t g,
                            uint32_t log_n,
                            Elem shift,
                            const uint32_t* sorted_targets,
                            uint32_t num_targets,
                            uint8_t* const* const out_ptrs[4],
                            size_t b0,
                            size_t b1) noexcept {
        kt.fft_targets_gf8(work_planes[g], row_stride, src_planes[g], row_stride,
                           log_n, shift, sorted_targets, num_targets, out_ptrs[g], b0, b1);
    }

    static void matmul(const KernelTable& kt,
                       uint8_t* const* const dst_ptrs[4],
                       uint32_t num_dst,
                       const uint8_t* const* const src_ptrs[4],
                       uint32_t num_src,
                       const Elem* mat_rm,
                       uint32_t g,
                       size_t b0,
                       size_t b1,
                       bool accumulate) noexcept {
        kt.matmul_gf8(dst_ptrs[g], num_dst, src_ptrs[g], num_src, mat_rm, b0, b1, accumulate);
    }

    static bool merge_sparse_slab(const KernelTable& kt,
                                  const poly::SparsePayloadTree<Elem>& tree,
                                  const uint8_t* const* const weighted_ptrs[4],
                                  uint8_t* const out_N_planes[4],
                                  size_t out_row_stride,
                                  uint32_t g,
                                  size_t b0,
                                  size_t b1,
                                  Workspace& local_ws) noexcept {
        return poly::merge_sparse_payload_slab_gf8(tree, weighted_ptrs[g], out_N_planes[g],
                                                   out_row_stride, b0, b1, local_ws, &kt);
    }
};

template <>
struct FieldTraits<Tier::Tier16> {
    using Elem = uint16_t;
    static constexpr Tier kTier = Tier::Tier16;
    static constexpr uint32_t kPlaneGroups = 2u;

    static Elem mul(Elem a, Elem b) noexcept { return gf16_mul_log(a, b); }
    static Elem square(Elem a) noexcept { return gf16_square(a); }
    static Elem inv(Elem a) noexcept { return gf16_inv_log(a); }
    static Elem div(Elem a, Elem b) noexcept { return gf16_div_log(a, b); }
    static void batch_inv(const Elem* in, Elem* out, size_t n) noexcept {
        const auto& tbl = gf16_log_exp_tables();
        for (size_t i = 0u; i < n; ++i) {
            const uint16_t v = in[i];
            out[i] = (v == 0u) ? uint16_t{0u} : tbl.exp_table[kMod65535 - tbl.log_table[v]];
        }
    }
    static Elem omega(uint32_t coord) noexcept { return omega16(static_cast<uint16_t>(coord)); }
    static Elem eval_s_coord(uint32_t log_t, uint32_t coord) noexcept {
        return static_cast<uint16_t>(eval_s_omega(log_t, coord));
    }

    static bool compute_swap_ratio_locators(uint32_t T_domain,
                                            const uint32_t* lost_sys,
                                            const uint32_t* repair_coords,
                                            uint32_t e0,
                                            poly::SwapRatioLocators<Elem>& out,
                                            Workspace& ws,
                                            poly::SubproductTree<Elem>* out_r_tree = nullptr) noexcept {
        return poly::compute_swap_ratio_locators_gf16(T_domain, lost_sys, repair_coords, e0, out, ws, out_r_tree);
    }

    static bool compute_cauchy_burst_weights(const Elem* y_erased,
                                             const Elem* x_repairs,
                                             uint32_t E,
                                             poly::CauchyBurstWeights<Elem>& out,
                                             Workspace& ws) noexcept {
        return poly::compute_cauchy_burst_weights_gf16(y_erased, x_repairs, E, out, ws);
    }

    static bool build_sparse_payload_tree(const uint32_t* coords,
                                          uint32_t k_s,
                                          poly::SparsePayloadTree<Elem>& out,
                                          Workspace& ws) noexcept {
        return poly::build_sparse_payload_tree_gf16(coords, k_s, out, ws);
    }

    static bool build_sparse_payload_tree_from_tree(const poly::SubproductTree<Elem>& scalar_tree,
                                                    poly::SparsePayloadTree<Elem>& out,
                                                    Workspace& ws) noexcept {
        return poly::build_sparse_payload_tree_from_tree_gf16(scalar_tree, out, ws);
    }

    static void fold_poly_to_coset(const Elem* poly_c,
                                   size_t len,
                                   uint32_t coset_log_n,
                                   Elem shift,
                                   Elem* out_coset) noexcept {
        poly::fold_poly_to_coset_gf16(poly_c, len, coset_log_n, shift, out_coset);
    }

    static void lch_fft_scalar(Elem* buf, uint32_t size, Elem shift) noexcept {
        poly::lch_fft_scalar_gf16(buf, size, shift);
    }

    static bool eval_multipoint(const Elem* poly_c,
                                size_t poly_len,
                                const Elem* eval_elems,
                                uint32_t num_evals,
                                Elem* out_vals,
                                Workspace& ws) noexcept {
        return poly::eval_multipoint_gf16(poly_c, poly_len, eval_elems, num_evals, out_vals, ws);
    }

    static void scale_row(const KernelTable& kt,
                          uint8_t* const dst[4],
                          uint32_t dst_row,
                          const uint8_t* const src[4],
                          uint32_t src_row,
                          size_t row_stride,
                          uint32_t g,
                          Elem c,
                          size_t b0,
                          size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        const uint32_t p1 = p0 + 1u;
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        kt.scale_gf16(dst[p0] + doff, dst[p1] + doff,
                      src[p0] + soff, src[p1] + soff, c, b1 - b0);
    }

    static void scale_row_strided(const KernelTable& kt,
                                  uint8_t* const dst[4],
                                  uint32_t dst_row,
                                  size_t dst_stride,
                                  size_t dst_off,
                                  const uint8_t* const src[4],
                                  uint32_t src_row,
                                  size_t src_stride,
                                  size_t src_off,
                                  uint32_t g,
                                  Elem c,
                                  size_t nbytes) noexcept {
        const uint32_t p0 = g * 2u;
        const uint32_t p1 = p0 + 1u;
        const size_t doff = static_cast<size_t>(dst_row) * dst_stride + dst_off;
        const size_t soff = static_cast<size_t>(src_row) * src_stride + src_off;
        kt.scale_gf16(dst[p0] + doff, dst[p1] + doff,
                      src[p0] + soff, src[p1] + soff, c, nbytes);
    }

    static void mul_add_row(const KernelTable& kt,
                            uint8_t* const dst[4],
                            uint32_t dst_row,
                            const uint8_t* const src[4],
                            uint32_t src_row,
                            size_t row_stride,
                            uint32_t g,
                            Elem c,
                            size_t b0,
                            size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        const uint32_t p1 = p0 + 1u;
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        kt.mul_add_gf16(dst[p0] + doff, dst[p1] + doff,
                        src[p0] + soff, src[p1] + soff, c, b1 - b0);
    }

    static void xor_row(const KernelTable& kt,
                        uint8_t* const dst[4],
                        uint32_t dst_row,
                        const uint8_t* const src[4],
                        uint32_t src_row,
                        size_t row_stride,
                        uint32_t g,
                        size_t b0,
                        size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        const uint32_t p1 = p0 + 1u;
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        kt.xor_buf(dst[p0] + doff, src[p0] + soff, b1 - b0);
        kt.xor_buf(dst[p1] + doff, src[p1] + soff, b1 - b0);
    }

    static void zero_row(uint8_t* const dst[4],
                         uint32_t dst_row,
                         size_t row_stride,
                         uint32_t g,
                         size_t b0,
                         size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        const uint32_t p1 = p0 + 1u;
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        std::memset(dst[p0] + doff, 0, b1 - b0);
        std::memset(dst[p1] + doff, 0, b1 - b0);
    }

    static void copy_row(uint8_t* const dst[4],
                         uint32_t dst_row,
                         const uint8_t* const src[4],
                         uint32_t src_row,
                         size_t row_stride,
                         uint32_t g,
                         size_t b0,
                         size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        const uint32_t p1 = p0 + 1u;
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        std::memcpy(dst[p0] + doff, src[p0] + soff, b1 - b0);
        std::memcpy(dst[p1] + doff, src[p1] + soff, b1 - b0);
    }

    static void fft(const KernelTable& kt,
                    uint8_t* const planes[4],
                    size_t row_stride,
                    uint32_t g,
                    uint32_t log_n,
                    Elem shift,
                    size_t b0,
                    size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        kt.fft_gf16(make_slab2(planes[p0], planes[p0 + 1u], row_stride), log_n, shift, b0, b1);
    }

    static void ifft(const KernelTable& kt,
                     uint8_t* const planes[4],
                     size_t row_stride,
                     uint32_t g,
                     uint32_t log_n,
                     Elem shift,
                     size_t b0,
                     size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        kt.ifft_gf16(make_slab2(planes[p0], planes[p0 + 1u], row_stride), log_n, shift, b0, b1);
    }

    static void ifft_pruned(const KernelTable& kt,
                            uint8_t* const planes[4],
                            size_t row_stride,
                            uint32_t g,
                            uint32_t log_n,
                            Elem shift,
                            uint32_t valid_count,
                            const uint8_t* active_mask,
                            size_t b0,
                            size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        kt.ifft_pruned_gf16(make_slab2(planes[p0], planes[p0 + 1u], row_stride),
                            log_n, shift, valid_count, active_mask, b0, b1);
    }

    static void deriv_novel(const KernelTable& kt,
                            uint8_t* const planes[4],
                            size_t row_stride,
                            uint32_t g,
                            uint32_t len,
                            size_t b0,
                            size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        deriv_novel_gf16(kt, make_slab2(planes[p0], planes[p0 + 1u], row_stride), len, b0, b1);
    }

    static void fft_targets(const KernelTable& kt,
                            uint8_t* const work_planes[4],
                            const uint8_t* const src_planes[4],
                            size_t row_stride,
                            uint32_t g,
                            uint32_t log_n,
                            Elem shift,
                            const uint32_t* sorted_targets,
                            uint32_t num_targets,
                            uint8_t* const* const out_ptrs[4],
                            size_t b0,
                            size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        kt.fft_targets_gf16(make_slab2(work_planes[p0], work_planes[p0 + 1u], row_stride),
                            make_const_slab2(src_planes[p0], src_planes[p0 + 1u], row_stride),
                            log_n, shift, sorted_targets, num_targets,
                            make_plane_rows2(out_ptrs[p0], out_ptrs[p0 + 1u]), b0, b1);
    }

    static void matmul(const KernelTable& kt,
                       uint8_t* const* const dst_ptrs[4],
                       uint32_t num_dst,
                       const uint8_t* const* const src_ptrs[4],
                       uint32_t num_src,
                       const Elem* mat_rm,
                       uint32_t g,
                       size_t b0,
                       size_t b1,
                       bool accumulate) noexcept {
        const uint32_t p0 = g * 2u;
        kt.matmul_gf16(make_plane_rows2(dst_ptrs[p0], dst_ptrs[p0 + 1u]), num_dst,
                       make_const_plane_rows2(src_ptrs[p0], src_ptrs[p0 + 1u]), num_src,
                       mat_rm, b0, b1, accumulate);
    }

    static bool merge_sparse_slab(const KernelTable& kt,
                                  const poly::SparsePayloadTree<Elem>& tree,
                                  const uint8_t* const* const weighted_ptrs[4],
                                  uint8_t* const out_N_planes[4],
                                  size_t out_row_stride,
                                  uint32_t g,
                                  size_t b0,
                                  size_t b1,
                                  Workspace& local_ws) noexcept {
        const uint32_t p0 = g * 2u;
        return poly::merge_sparse_payload_slab_gf16(
            tree,
            make_const_plane_rows2(weighted_ptrs[p0], weighted_ptrs[p0 + 1u]),
            make_slab2(out_N_planes[p0], out_N_planes[p0 + 1u], out_row_stride),
            b0, b1, local_ws, &kt);
    }
};

template <>
struct FieldTraits<Tier::Tier32> {
    using Elem = uint32_t;
    static constexpr Tier kTier = Tier::Tier32;
    static constexpr uint32_t kPlaneGroups = 1u;

    static Elem mul(Elem a, Elem b) noexcept { return gf32_mul(a, b); }
    static Elem square(Elem a) noexcept { return gf32_square(a); }
    static Elem inv(Elem a) noexcept { return gf32_inv(a); }
    static Elem div(Elem a, Elem b) noexcept { return gf32_div(a, b); }
    static void batch_inv(const Elem* in, Elem* out, size_t n) noexcept {
        batch_inv_gf32(in, out, n);
    }
    static Elem omega(uint32_t coord) noexcept { return omega32(coord); }
    static Elem eval_s_coord(uint32_t log_t, uint32_t coord) noexcept {
        return eval_s_omega(log_t, coord);
    }

    static bool compute_swap_ratio_locators(uint32_t T_domain,
                                            const uint32_t* lost_sys,
                                            const uint32_t* repair_coords,
                                            uint32_t e0,
                                            poly::SwapRatioLocators<Elem>& out,
                                            Workspace& ws,
                                            poly::SubproductTree<Elem>* out_r_tree = nullptr) noexcept {
        return poly::compute_swap_ratio_locators_gf32(T_domain, lost_sys, repair_coords, e0, out, ws, out_r_tree);
    }

    static bool compute_cauchy_burst_weights(const Elem* y_erased,
                                             const Elem* x_repairs,
                                             uint32_t E,
                                             poly::CauchyBurstWeights<Elem>& out,
                                             Workspace& ws) noexcept {
        return poly::compute_cauchy_burst_weights_gf32(y_erased, x_repairs, E, out, ws);
    }

    static bool build_sparse_payload_tree(const uint32_t* coords,
                                          uint32_t k_s,
                                          poly::SparsePayloadTree<Elem>& out,
                                          Workspace& ws) noexcept {
        return poly::build_sparse_payload_tree_gf32(coords, k_s, out, ws);
    }

    static bool build_sparse_payload_tree_from_tree(const poly::SubproductTree<Elem>& scalar_tree,
                                                    poly::SparsePayloadTree<Elem>& out,
                                                    Workspace& ws) noexcept {
        return poly::build_sparse_payload_tree_from_tree_gf32(scalar_tree, out, ws);
    }

    static void fold_poly_to_coset(const Elem* poly_c,
                                   size_t len,
                                   uint32_t coset_log_n,
                                   Elem shift,
                                   Elem* out_coset) noexcept {
        poly::fold_poly_to_coset_gf32(poly_c, len, coset_log_n, shift, out_coset);
    }

    static void lch_fft_scalar(Elem* buf, uint32_t size, Elem shift) noexcept {
        poly::lch_fft_scalar_gf32(buf, size, shift);
    }

    static bool eval_multipoint(const Elem* poly_c,
                                size_t poly_len,
                                const Elem* eval_elems,
                                uint32_t num_evals,
                                Elem* out_vals,
                                Workspace& ws) noexcept {
        return poly::eval_multipoint_gf32(poly_c, poly_len, eval_elems, num_evals, out_vals, ws);
    }

    static void scale_row(const KernelTable& kt,
                          uint8_t* const dst[4],
                          uint32_t dst_row,
                          const uint8_t* const src[4],
                          uint32_t src_row,
                          size_t row_stride,
                          uint32_t /*g*/,
                          Elem c,
                          size_t b0,
                          size_t b1) noexcept {
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        uint8_t* const d[4] = {dst[0] + doff, dst[1] + doff, dst[2] + doff, dst[3] + doff};
        const uint8_t* const s[4] = {src[0] + soff, src[1] + soff, src[2] + soff, src[3] + soff};
        kt.scale_gf32(d, s, c, b1 - b0);
    }

    static void scale_row_strided(const KernelTable& kt,
                                  uint8_t* const dst[4],
                                  uint32_t dst_row,
                                  size_t dst_stride,
                                  size_t dst_off,
                                  const uint8_t* const src[4],
                                  uint32_t src_row,
                                  size_t src_stride,
                                  size_t src_off,
                                  uint32_t /*g*/,
                                  Elem c,
                                  size_t nbytes) noexcept {
        const size_t doff = static_cast<size_t>(dst_row) * dst_stride + dst_off;
        const size_t soff = static_cast<size_t>(src_row) * src_stride + src_off;
        uint8_t* const d[4] = {dst[0] + doff, dst[1] + doff, dst[2] + doff, dst[3] + doff};
        const uint8_t* const s[4] = {src[0] + soff, src[1] + soff, src[2] + soff, src[3] + soff};
        kt.scale_gf32(d, s, c, nbytes);
    }

    static void mul_add_row(const KernelTable& kt,
                            uint8_t* const dst[4],
                            uint32_t dst_row,
                            const uint8_t* const src[4],
                            uint32_t src_row,
                            size_t row_stride,
                            uint32_t /*g*/,
                            Elem c,
                            size_t b0,
                            size_t b1) noexcept {
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        uint8_t* const d[4] = {dst[0] + doff, dst[1] + doff, dst[2] + doff, dst[3] + doff};
        const uint8_t* const s[4] = {src[0] + soff, src[1] + soff, src[2] + soff, src[3] + soff};
        kt.mul_add_gf32(d, s, c, b1 - b0);
    }

    static void xor_row(const KernelTable& kt,
                        uint8_t* const dst[4],
                        uint32_t dst_row,
                        const uint8_t* const src[4],
                        uint32_t src_row,
                        size_t row_stride,
                        uint32_t /*g*/,
                        size_t b0,
                        size_t b1) noexcept {
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        const size_t n = b1 - b0;
        for (uint32_t q = 0u; q < 4u; ++q) {
            kt.xor_buf(dst[q] + doff, src[q] + soff, n);
        }
    }

    static void zero_row(uint8_t* const dst[4],
                         uint32_t dst_row,
                         size_t row_stride,
                         uint32_t /*g*/,
                         size_t b0,
                         size_t b1) noexcept {
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t n = b1 - b0;
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memset(dst[q] + doff, 0, n);
        }
    }

    static void copy_row(uint8_t* const dst[4],
                         uint32_t dst_row,
                         const uint8_t* const src[4],
                         uint32_t src_row,
                         size_t row_stride,
                         uint32_t /*g*/,
                         size_t b0,
                         size_t b1) noexcept {
        const size_t doff = static_cast<size_t>(dst_row) * row_stride + b0;
        const size_t soff = static_cast<size_t>(src_row) * row_stride + b0;
        const size_t n = b1 - b0;
        for (uint32_t q = 0u; q < 4u; ++q) {
            std::memcpy(dst[q] + doff, src[q] + soff, n);
        }
    }

    static void fft(const KernelTable& kt,
                    uint8_t* const planes[4],
                    size_t row_stride,
                    uint32_t /*g*/,
                    uint32_t log_n,
                    Elem shift,
                    size_t b0,
                    size_t b1) noexcept {
        // Explicit 2-pair GF(2^16) dispatch whenever domain <= 65536 and shift lies in GF(2^16)
        // (e.g. Block 0 shift == 0 or Tier-2 blocks): (P0,P1) and (P2,P3) decouple completely!
        if (log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt.fft_gf16(make_slab2(planes[0], planes[1], row_stride), log_n, s16, b0, b1);
            kt.fft_gf16(make_slab2(planes[2], planes[3], row_stride), log_n, s16, b0, b1);
            return;
        }
        kt.fft_gf32(make_slab4(planes[0], planes[1], planes[2], planes[3], row_stride),
                    log_n, shift, b0, b1);
    }

    static void ifft(const KernelTable& kt,
                     uint8_t* const planes[4],
                     size_t row_stride,
                     uint32_t /*g*/,
                     uint32_t log_n,
                     Elem shift,
                     size_t b0,
                     size_t b1) noexcept {
        if (log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt.ifft_gf16(make_slab2(planes[0], planes[1], row_stride), log_n, s16, b0, b1);
            kt.ifft_gf16(make_slab2(planes[2], planes[3], row_stride), log_n, s16, b0, b1);
            return;
        }
        kt.ifft_gf32(make_slab4(planes[0], planes[1], planes[2], planes[3], row_stride),
                     log_n, shift, b0, b1);
    }

    static void ifft_pruned(const KernelTable& kt,
                            uint8_t* const planes[4],
                            size_t row_stride,
                            uint32_t /*g*/,
                            uint32_t log_n,
                            Elem shift,
                            uint32_t valid_count,
                            const uint8_t* active_mask,
                            size_t b0,
                            size_t b1) noexcept {
        if (log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt.ifft_pruned_gf16(make_slab2(planes[0], planes[1], row_stride),
                                log_n, s16, valid_count, active_mask, b0, b1);
            kt.ifft_pruned_gf16(make_slab2(planes[2], planes[3], row_stride),
                                log_n, s16, valid_count, active_mask, b0, b1);
            return;
        }
        kt.ifft_pruned_gf32(make_slab4(planes[0], planes[1], planes[2], planes[3], row_stride),
                            log_n, shift, valid_count, active_mask, b0, b1);
    }

    static void deriv_novel(const KernelTable& kt,
                            uint8_t* const planes[4],
                            size_t row_stride,
                            uint32_t /*g*/,
                            uint32_t len,
                            size_t b0,
                            size_t b1) noexcept {
        deriv_novel_gf32(kt, make_slab4(planes[0], planes[1], planes[2], planes[3], row_stride),
                         len, b0, b1);
    }

    static void fft_targets(const KernelTable& kt,
                            uint8_t* const work_planes[4],
                            const uint8_t* const src_planes[4],
                            size_t row_stride,
                            uint32_t /*g*/,
                            uint32_t log_n,
                            Elem shift,
                            const uint32_t* sorted_targets,
                            uint32_t num_targets,
                            uint8_t* const* const out_ptrs[4],
                            size_t b0,
                            size_t b1) noexcept {
        if (log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt.fft_targets_gf16(make_slab2(work_planes[0], work_planes[1], row_stride),
                                make_const_slab2(src_planes[0], src_planes[1], row_stride),
                                log_n, s16, sorted_targets, num_targets,
                                make_plane_rows2(out_ptrs[0], out_ptrs[1]), b0, b1);
            kt.fft_targets_gf16(make_slab2(work_planes[2], work_planes[3], row_stride),
                                make_const_slab2(src_planes[2], src_planes[3], row_stride),
                                log_n, s16, sorted_targets, num_targets,
                                make_plane_rows2(out_ptrs[2], out_ptrs[3]), b0, b1);
            return;
        }
        kt.fft_targets_gf32(make_slab4(work_planes[0], work_planes[1],
                                       work_planes[2], work_planes[3], row_stride),
                            make_const_slab4(src_planes[0], src_planes[1],
                                             src_planes[2], src_planes[3], row_stride),
                            log_n, shift, sorted_targets, num_targets,
                            make_plane_rows4(out_ptrs[0], out_ptrs[1],
                                             out_ptrs[2], out_ptrs[3]),
                            b0, b1);
    }

    static void matmul(const KernelTable& kt,
                       uint8_t* const* const dst_ptrs[4],
                       uint32_t num_dst,
                       const uint8_t* const* const src_ptrs[4],
                       uint32_t num_src,
                       const Elem* mat_rm,
                       uint32_t /*g*/,
                       size_t b0,
                       size_t b1,
                       bool accumulate) noexcept {
        kt.matmul_gf32(make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]),
                       num_dst,
                       make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]),
                       num_src, mat_rm, b0, b1, accumulate);
    }

    static bool merge_sparse_slab(const KernelTable& kt,
                                  const poly::SparsePayloadTree<Elem>& tree,
                                  const uint8_t* const* const weighted_ptrs[4],
                                  uint8_t* const out_N_planes[4],
                                  size_t out_row_stride,
                                  uint32_t /*g*/,
                                  size_t b0,
                                  size_t b1,
                                  Workspace& local_ws) noexcept {
        return poly::merge_sparse_payload_slab_gf32(
            tree,
            make_const_plane_rows4(weighted_ptrs[0], weighted_ptrs[1],
                                   weighted_ptrs[2], weighted_ptrs[3]),
            make_slab4(out_N_planes[0], out_N_planes[1],
                       out_N_planes[2], out_N_planes[3], out_row_stride),
            b0, b1, local_ws, &kt);
    }
};

// ============================================================================
// Common Decode Context & Block Descriptor
// ============================================================================

struct BlockRange {
    uint32_t blk = 0u;
    uint32_t start_idx = 0u;
    uint32_t count = 0u;
};

struct BorrowedWireInputs {
    const uint8_t* const* src_ptrs = nullptr;  // [K], valid for S0
    const uint8_t* const* rep_ptrs = nullptr;  // [K], valid for accepted repair slots
    const size_t* rep_lens = nullptr;          // [K], effective copy_len (S for Tier1, 4*L for Tier2/3)
};

struct DecodeContext {
    detail::FountainDecoderState* st = nullptr;
    const FountainConfig* cfg = nullptr;
    const KernelTable* kt = nullptr;
    ParallelForFn parallel_for{};
    Workspace* scratch = nullptr;

    uint32_t e0 = 0u;
    uint32_t num_sys = 0u;  // |S_0| = K - e0
    const uint32_t* L0 = nullptr;
    const uint32_t* S0 = nullptr;
    const uint32_t* sel_coords = nullptr;
    const uint32_t* sel_slots = nullptr;

    const BlockRange* all_blocks = nullptr;
    uint32_t total_blocks = 0u;
    const BlockRange* dense_blocks = nullptr;
    uint32_t num_dense_blocks = 0u;
    const uint32_t* sparse_indices = nullptr;  // indices b in [0, e0)
    uint32_t k_s = 0u;

    // Optional borrowed direct-wire pointers from one-shot decode_block() (zero src_plane/rep_plane copy).
    bool direct_wire = false;
    bool direct_outputs_written = false;
    const uint8_t* const* src_wire_ptrs = nullptr;
    const uint8_t* const* rep_wire_ptrs = nullptr;
    const size_t* rep_wire_lens = nullptr;
    uint8_t* const* out_src_ptrs = nullptr;
};

// ============================================================================
// Direct-Wire Borrowed Load / Store / Dual-Group Tier-2 Helpers (Odd-S Safe!)
// ============================================================================

inline void copy_wire_plane_slice(uint8_t* dst,
                                  const uint8_t* wire_ptr,
                                  size_t copy_len,
                                  size_t L,
                                  uint32_t q,
                                  size_t sb,
                                  size_t w) noexcept {
    const size_t q_off = static_cast<size_t>(q) * L;
    const size_t valid_q = (q_off < copy_len) ? std::min<size_t>(L, copy_len - q_off) : size_t{0u};
    const size_t avail = (sb < valid_q) ? std::min<size_t>(w, valid_q - sb) : size_t{0u};
    if (avail > 0u) {
        std::memcpy(dst, wire_ptr + q_off + sb, avail);
    }
    if (avail < w) {
        std::memset(dst + avail, 0, w - avail);
    }
}

inline void store_wire_plane_slice(uint8_t* out_wire,
                                   size_t S,
                                   size_t L,
                                   uint32_t q,
                                   size_t sb,
                                   const uint8_t* src,
                                   size_t w) noexcept {
    const size_t q_off = static_cast<size_t>(q) * L;
    const size_t valid_q = (q_off < S) ? std::min<size_t>(L, S - q_off) : size_t{0u};
    const size_t avail = (sb < valid_q) ? std::min<size_t>(w, valid_q - sb) : size_t{0u};
    if (avail > 0u) {
        std::memcpy(out_wire + q_off + sb, src, avail);
    }
}

inline void xor_wire_plane_slice(const KernelTable& kt,
                                 uint8_t* dst,
                                 const uint8_t* wire_ptr,
                                 size_t copy_len,
                                 size_t L,
                                 uint32_t q,
                                 size_t sb,
                                 size_t w) noexcept {
    const size_t q_off = static_cast<size_t>(q) * L;
    const size_t valid_q = (q_off < copy_len) ? std::min<size_t>(L, copy_len - q_off) : size_t{0u};
    const size_t avail = (sb < valid_q) ? std::min<size_t>(w, valid_q - sb) : size_t{0u};
    if (avail > 0u) {
        kt.xor_buf(dst, wire_ptr + q_off + sb, avail);
    }
}

inline void load_scale_wire_gf8(const KernelTable& kt,
                                uint8_t* dst,
                                const uint8_t* wire_ptr,
                                size_t copy_len,
                                size_t L,
                                uint32_t q,
                                size_t sb,
                                size_t w,
                                uint8_t coeff) noexcept {
    const size_t q_off = static_cast<size_t>(q) * L;
    const size_t valid_q = (q_off < copy_len) ? std::min<size_t>(L, copy_len - q_off) : size_t{0u};
    const size_t avail = (sb < valid_q) ? std::min<size_t>(w, valid_q - sb) : size_t{0u};
    if (avail > 0u) {
        kt.scale_gf8(dst, wire_ptr + q_off + sb, coeff, avail);
    }
    if (avail < w) {
        std::memset(dst + avail, 0, w - avail);
    }
}

inline void store_scale_wire_gf8(const KernelTable& kt,
                                 uint8_t* out_wire,
                                 size_t S,
                                 size_t L,
                                 uint32_t q,
                                 size_t sb,
                                 const uint8_t* src,
                                 size_t w,
                                 uint8_t coeff) noexcept {
    const size_t q_off = static_cast<size_t>(q) * L;
    const size_t valid_q = (q_off < S) ? std::min<size_t>(L, S - q_off) : size_t{0u};
    const size_t avail = (sb < valid_q) ? std::min<size_t>(w, valid_q - sb) : size_t{0u};
    if (avail > 0u) {
        kt.scale_gf8(out_wire + q_off + sb, src, coeff, avail);
    }
}

inline void load_scale_pair_wire_gf16(const KernelTable& kt,
                                      uint8_t* d0,
                                      uint8_t* d1,
                                      const uint8_t* wire_ptr,
                                      size_t copy_len,
                                      size_t L,
                                      uint32_t p0,
                                      size_t sb,
                                      size_t w,
                                      uint16_t coeff) noexcept {
    const size_t off0 = static_cast<size_t>(p0) * L;
    const size_t off1 = off0 + L;
    const size_t valid1 = (off1 < copy_len) ? std::min<size_t>(L, copy_len - off1) : size_t{0u};
    if (sb + w <= valid1) {
        kt.scale_gf16(d0, d1, wire_ptr + off0 + sb, wire_ptr + off1 + sb, coeff, w);
        return;
    }
    copy_wire_plane_slice(d0, wire_ptr, copy_len, L, p0, sb, w);
    copy_wire_plane_slice(d1, wire_ptr, copy_len, L, p0 + 1u, sb, w);
    kt.scale_gf16(d0, d1, d0, d1, coeff, w);
}

inline void store_scale_pair_wire_gf16(const KernelTable& kt,
                                       uint8_t* out_wire,
                                       size_t S,
                                       size_t L,
                                       uint32_t p0,
                                       size_t sb,
                                       const uint8_t* s0,
                                       const uint8_t* s1,
                                       size_t w,
                                       uint16_t coeff) noexcept {
    const size_t off0 = static_cast<size_t>(p0) * L;
    const size_t off1 = off0 + L;
    const size_t valid0 = (off0 < S) ? std::min<size_t>(L, S - off0) : size_t{0u};
    const size_t valid1 = (off1 < S) ? std::min<size_t>(L, S - off1) : size_t{0u};
    if (sb + w <= valid1) {
        kt.scale_gf16(out_wire + off0 + sb, out_wire + off1 + sb, s0, s1, coeff, w);
        return;
    }
    const size_t common = (sb < valid1) ? std::min<size_t>(w, valid1 - sb) : size_t{0u};
    if (common > 0u) {
        kt.scale_gf16(out_wire + off0 + sb, out_wire + off1 + sb, s0, s1, coeff, common);
    }
    size_t pos = common;
    while (pos < w) {
        const size_t chunk = std::min<size_t>(size_t{64u}, w - pos);
        uint8_t t0[64];
        uint8_t t1[64];
        kt.scale_gf16(t0, t1, s0 + pos, s1 + pos, coeff, chunk);
        const size_t cur_sb = sb + pos;
        if (cur_sb < valid0) {
            std::memcpy(out_wire + off0 + cur_sb, t0, std::min<size_t>(chunk, valid0 - cur_sb));
        }
        if (cur_sb < valid1) {
            std::memcpy(out_wire + off1 + cur_sb, t1, std::min<size_t>(chunk, valid1 - cur_sb));
        }
        pos += chunk;
    }
}

// Dual-Group Tier-2 [P0|P2] / [P1|P3] helpers (virtual width 2*L, zero wire format change):
//   [0, L)     -> quarter-plane pair (P0, P1)
//   [L, 2*L)   -> quarter-plane pair (P2, P3)
inline void copy_dual_wire_gf16(uint8_t* d_lo,
                                uint8_t* d_hi,
                                const uint8_t* wire_ptr,
                                size_t copy_len,
                                size_t L,
                                size_t tb,
                                size_t tw) noexcept {
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        copy_wire_plane_slice(d_lo, wire_ptr, copy_len, L, 0u, tb, len0);
        copy_wire_plane_slice(d_hi, wire_ptr, copy_len, L, 1u, tb, len0);
    }
    if (tb + tw > L) {
        const size_t dst_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t src_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - dst_off;
        copy_wire_plane_slice(d_lo + dst_off, wire_ptr, copy_len, L, 2u, src_off, len1);
        copy_wire_plane_slice(d_hi + dst_off, wire_ptr, copy_len, L, 3u, src_off, len1);
    }
}

inline void store_dual_wire_gf16(uint8_t* out_wire,
                                 size_t S,
                                 size_t L,
                                 const uint8_t* s_lo,
                                 const uint8_t* s_hi,
                                 size_t tb,
                                 size_t tw) noexcept {
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        store_wire_plane_slice(out_wire, S, L, 0u, tb, s_lo, len0);
        store_wire_plane_slice(out_wire, S, L, 1u, tb, s_hi, len0);
    }
    if (tb + tw > L) {
        const size_t src_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t dst_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - src_off;
        store_wire_plane_slice(out_wire, S, L, 2u, dst_off, s_lo + src_off, len1);
        store_wire_plane_slice(out_wire, S, L, 3u, dst_off, s_hi + src_off, len1);
    }
}

inline void load_scale_dual_wire_gf16(const KernelTable& kt,
                                      uint8_t* d_lo,
                                      uint8_t* d_hi,
                                      const uint8_t* wire_ptr,
                                      size_t copy_len,
                                      size_t L,
                                      size_t tb,
                                      size_t tw,
                                      uint16_t coeff) noexcept {
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        load_scale_pair_wire_gf16(kt, d_lo, d_hi, wire_ptr, copy_len, L, 0u, tb, len0, coeff);
    }
    if (tb + tw > L) {
        const size_t dst_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t src_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - dst_off;
        load_scale_pair_wire_gf16(kt, d_lo + dst_off, d_hi + dst_off, wire_ptr, copy_len, L, 2u,
                                  src_off, len1, coeff);
    }
}

inline void store_scale_dual_wire_gf16(const KernelTable& kt,
                                       uint8_t* out_wire,
                                       size_t S,
                                       size_t L,
                                       const uint8_t* s_lo,
                                       const uint8_t* s_hi,
                                       size_t tb,
                                       size_t tw,
                                       uint16_t coeff) noexcept {
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        store_scale_pair_wire_gf16(kt, out_wire, S, L, 0u, tb, s_lo, s_hi, len0, coeff);
    }
    if (tb + tw > L) {
        const size_t src_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t dst_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - src_off;
        store_scale_pair_wire_gf16(kt, out_wire, S, L, 2u, dst_off, s_lo + src_off,
                                   s_hi + src_off, len1, coeff);
    }
}

inline void copy_dual_staged_gf16(uint8_t* d_lo,
                                  uint8_t* d_hi,
                                  const uint8_t* const src_planes[4],
                                  uint32_t src_row,
                                  size_t row_stride,
                                  size_t L,
                                  size_t tb,
                                  size_t tw) noexcept {
    const size_t roff = static_cast<size_t>(src_row) * row_stride;
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        std::memcpy(d_lo, src_planes[0] + roff + tb, len0);
        std::memcpy(d_hi, src_planes[1] + roff + tb, len0);
    }
    if (tb + tw > L) {
        const size_t dst_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t src_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - dst_off;
        std::memcpy(d_lo + dst_off, src_planes[2] + roff + src_off, len1);
        std::memcpy(d_hi + dst_off, src_planes[3] + roff + src_off, len1);
    }
}

inline void store_dual_staged_gf16(uint8_t* const dst_planes[4],
                                   uint32_t dst_row,
                                   size_t row_stride,
                                   size_t L,
                                   const uint8_t* s_lo,
                                   const uint8_t* s_hi,
                                   size_t tb,
                                   size_t tw) noexcept {
    const size_t roff = static_cast<size_t>(dst_row) * row_stride;
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        std::memcpy(dst_planes[0] + roff + tb, s_lo, len0);
        std::memcpy(dst_planes[1] + roff + tb, s_hi, len0);
    }
    if (tb + tw > L) {
        const size_t src_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t dst_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - src_off;
        std::memcpy(dst_planes[2] + roff + dst_off, s_lo + src_off, len1);
        std::memcpy(dst_planes[3] + roff + dst_off, s_hi + src_off, len1);
    }
}

inline void load_scale_dual_staged_gf16(const KernelTable& kt,
                                        uint8_t* d_lo,
                                        uint8_t* d_hi,
                                        const uint8_t* const src_planes[4],
                                        uint32_t src_row,
                                        size_t row_stride,
                                        size_t L,
                                        size_t tb,
                                        size_t tw,
                                        uint16_t coeff) noexcept {
    const size_t roff = static_cast<size_t>(src_row) * row_stride;
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        kt.scale_gf16(d_lo, d_hi, src_planes[0] + roff + tb, src_planes[1] + roff + tb,
                      coeff, len0);
    }
    if (tb + tw > L) {
        const size_t dst_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t src_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - dst_off;
        kt.scale_gf16(d_lo + dst_off, d_hi + dst_off,
                      src_planes[2] + roff + src_off, src_planes[3] + roff + src_off,
                      coeff, len1);
    }
}

inline void store_scale_dual_staged_gf16(const KernelTable& kt,
                                         uint8_t* const dst_planes[4],
                                         uint32_t dst_row,
                                         size_t row_stride,
                                         size_t L,
                                         const uint8_t* s_lo,
                                         const uint8_t* s_hi,
                                         size_t tb,
                                         size_t tw,
                                         uint16_t coeff) noexcept {
    const size_t roff = static_cast<size_t>(dst_row) * row_stride;
    if (tb < L) {
        const size_t len0 = std::min<size_t>(tw, L - tb);
        kt.scale_gf16(dst_planes[0] + roff + tb, dst_planes[1] + roff + tb,
                      s_lo, s_hi, coeff, len0);
    }
    if (tb + tw > L) {
        const size_t src_off = (tb < L) ? (L - tb) : size_t{0u};
        const size_t dst_off = (tb < L) ? size_t{0u} : (tb - L);
        const size_t len1 = tw - src_off;
        kt.scale_gf16(dst_planes[2] + roff + dst_off, dst_planes[3] + roff + dst_off,
                      s_lo + src_off, s_hi + src_off, coeff, len1);
    }
}

inline void load_scale_wire_gf32(const KernelTable& kt,
                                 uint8_t* const d[4],
                                 const uint8_t* wire_ptr,
                                 size_t copy_len,
                                 size_t L,
                                 size_t sb,
                                 size_t w,
                                 uint32_t coeff) noexcept {
    const size_t off3 = size_t{3u} * L;
    const size_t valid3 = (off3 < copy_len) ? std::min<size_t>(L, copy_len - off3) : size_t{0u};
    if (sb + w <= valid3) {
        const uint8_t* const s[4] = {
            wire_ptr + sb,
            wire_ptr + L + sb,
            wire_ptr + size_t{2u} * L + sb,
            wire_ptr + off3 + sb,
        };
        kt.scale_gf32(d, s, coeff, w);
        return;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        copy_wire_plane_slice(d[q], wire_ptr, copy_len, L, q, sb, w);
    }
    const uint8_t* const s_in[4] = {d[0], d[1], d[2], d[3]};
    kt.scale_gf32(d, s_in, coeff, w);
}

inline void store_scale_wire_gf32(const KernelTable& kt,
                                  uint8_t* out_wire,
                                  size_t S,
                                  size_t L,
                                  const uint8_t* const s[4],
                                  size_t sb,
                                  size_t w,
                                  uint32_t coeff) noexcept {
    const size_t off3 = size_t{3u} * L;
    const size_t valid3 = (off3 < S) ? std::min<size_t>(L, S - off3) : size_t{0u};
    if (sb + w <= valid3) {
        uint8_t* const d[4] = {
            out_wire + sb,
            out_wire + L + sb,
            out_wire + size_t{2u} * L + sb,
            out_wire + off3 + sb,
        };
        kt.scale_gf32(d, s, coeff, w);
        return;
    }
    const size_t common = (sb < valid3) ? std::min<size_t>(w, valid3 - sb) : size_t{0u};
    if (common > 0u) {
        uint8_t* const d[4] = {
            out_wire + sb,
            out_wire + L + sb,
            out_wire + size_t{2u} * L + sb,
            out_wire + off3 + sb,
        };
        kt.scale_gf32(d, s, coeff, common);
    }
    size_t pos = common;
    while (pos < w) {
        const size_t chunk = std::min<size_t>(size_t{64u}, w - pos);
        uint8_t tbuf[4][64];
        uint8_t* const td[4] = {tbuf[0], tbuf[1], tbuf[2], tbuf[3]};
        const uint8_t* const ts[4] = {s[0] + pos, s[1] + pos, s[2] + pos, s[3] + pos};
        kt.scale_gf32(td, ts, coeff, chunk);
        const size_t cur_sb = sb + pos;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const size_t q_off = static_cast<size_t>(q) * L;
            const size_t valid_q = (q_off < S) ? std::min<size_t>(L, S - q_off) : size_t{0u};
            if (cur_sb < valid_q) {
                std::memcpy(out_wire + q_off + cur_sb, tbuf[q],
                            std::min<size_t>(chunk, valid_q - cur_sb));
            }
        }
        pos += chunk;
    }
}

// Direct single-pass log-domain Cauchy inverse matrix builder for GF(2^8) and GF(2^16) (E <= 256):
//   M[j][a] = (u_j * v_a) / (s_t(x_a) * (y_j ^ x_a))
// Zero SubproductTrees, zero multipoint evaluations, zero batch_inv!
template <typename Elem>
[[nodiscard]] bool build_log_cauchy_inverse_matrix(const Elem* y_erased,
                                                   const Elem* x_repairs,
                                                   const Elem* st_r_arr,
                                                   uint32_t E,
                                                   Elem* out_mat,
                                                   Workspace& scratch) noexcept {
    static_assert(std::is_same_v<Elem, uint8_t> || std::is_same_v<Elem, uint16_t>,
                  "Log-domain Cauchy builder is for GF(2^8) and GF(2^16)");
    constexpr uint32_t kMod = std::is_same_v<Elem, uint8_t> ? uint32_t{255u} : uint32_t{65535u};
    Workspace::Scope log_scope(scratch);

    const size_t ee = static_cast<size_t>(E) * static_cast<size_t>(E);
    Elem* const L_yx = scratch.alloc<Elem>(ee);
    uint32_t* const sum_yx_row = scratch.alloc_zeroed<uint32_t>(E);
    uint32_t* const sum_yx_col = scratch.alloc_zeroed<uint32_t>(E);
    uint32_t* const sum_yy = scratch.alloc_zeroed<uint32_t>(E);
    uint32_t* const sum_xx = scratch.alloc_zeroed<uint32_t>(E);
    uint32_t* const log_u = scratch.alloc<uint32_t>(E);
    uint32_t* const log_v_s = scratch.alloc<uint32_t>(E);
    if (!L_yx || !sum_yx_row || !sum_yx_col || !sum_yy || !sum_xx || !log_u || !log_v_s) {
        return false;
    }

    const auto* exp_ptr = [&]() noexcept -> const Elem* {
        if constexpr (std::is_same_v<Elem, uint8_t>) {
            return kGf8Tables.exp_table;
        } else {
            return gf16_log_exp_tables().exp_table;
        }
    }();
    const auto* log_ptr = [&]() noexcept -> const Elem* {
        if constexpr (std::is_same_v<Elem, uint8_t>) {
            return kGf8Tables.log_table;
        } else {
            return gf16_log_exp_tables().log_table;
        }
    }();

    for (uint32_t j = 0u; j < E; ++j) {
        const Elem yj = y_erased[j];
        Elem* const lrow = L_yx + static_cast<size_t>(j) * E;
        uint32_t rsum = 0u;
        for (uint32_t a = 0u; a < E; ++a) {
            const Elem d = static_cast<Elem>(yj ^ x_repairs[a]);
            const Elem lv = log_ptr[d];
            lrow[a] = lv;
            rsum += static_cast<uint32_t>(lv);
            sum_yx_col[a] += static_cast<uint32_t>(lv);
        }
        sum_yx_row[j] = rsum;
    }

    for (uint32_t j = 0u; j < E; ++j) {
        const Elem yj = y_erased[j];
        uint32_t sj = sum_yy[j];
        for (uint32_t k = j + 1u; k < E; ++k) {
            const uint32_t lv = static_cast<uint32_t>(log_ptr[static_cast<Elem>(yj ^ y_erased[k])]);
            sj += lv;
            sum_yy[k] += lv;
        }
        sum_yy[j] = sj;
    }

    for (uint32_t a = 0u; a < E; ++a) {
        const Elem xa = x_repairs[a];
        uint32_t sa = sum_xx[a];
        for (uint32_t b = a + 1u; b < E; ++b) {
            const uint32_t lv = static_cast<uint32_t>(log_ptr[static_cast<Elem>(xa ^ x_repairs[b])]);
            sa += lv;
            sum_xx[b] += lv;
        }
        sum_xx[a] = sa;
    }

    for (uint32_t j = 0u; j < E; ++j) {
        const uint32_t num = sum_yx_row[j] % kMod;
        const uint32_t den = sum_yy[j] % kMod;
        log_u[j] = (num >= den) ? (num - den) : (num + kMod - den);
    }
    for (uint32_t a = 0u; a < E; ++a) {
        const uint32_t num = sum_yx_col[a] % kMod;
        const uint32_t den = (sum_xx[a] + static_cast<uint32_t>(log_ptr[st_r_arr[a]])) % kMod;
        log_v_s[a] = (num >= den) ? (num - den) : (num + kMod - den);
    }

    for (uint32_t j = 0u; j < E; ++j) {
        const uint32_t lu = log_u[j];
        const Elem* const lrow = L_yx + static_cast<size_t>(j) * E;
        Elem* const mrow = out_mat + static_cast<size_t>(j) * E;
        for (uint32_t a = 0u; a < E; ++a) {
            uint32_t sum_uv = lu + log_v_s[a];
            if (sum_uv >= kMod) {
                sum_uv -= kMod;
            }
            // sum_uv in [0, kMod - 1], lrow[a] in [0, kMod - 1] -> idx in [1, 2*kMod - 1].
            mrow[a] = exp_ptr[sum_uv + kMod - static_cast<uint32_t>(lrow[a])];
        }
    }
    return true;
}

// Exp 6 footprint-aware CCD thread cap helper (honors explicit cfg->max_parallel_threads).
// Uses `estimated_work_bytes` strictly as the parallel-enable gate (`parallel_min_work_bytes`),
// and the checked resident payload footprint `K * S` for Exp 6 `ccd_thread_cap`.
[[nodiscard]] inline uint32_t effective_parallel_threads(
    const DecodeContext& ctx,
    uint64_t estimated_work_bytes,
    bool zero_barrier_slabs) noexcept {
    if (!ctx.parallel_for.enabled()) {
        return 1u;
    }
    if (estimated_work_bytes < static_cast<uint64_t>(ctx.cfg->parallel_min_work_bytes)) {
        return 1u;
    }
    const uint32_t avail = std::min<uint32_t>(ctx.parallel_for.num_threads, kMaxThreadsBudget);
    if (ctx.cfg->max_parallel_threads > 0u) {
        return std::min<uint32_t>(avail, ctx.cfg->max_parallel_threads);
    }
    const uint64_t payload_footprint = mul_sat_u64(
        static_cast<uint64_t>(ctx.st->k), static_cast<uint64_t>(ctx.st->packet_bytes));
    const uint64_t min_par_fp =
        static_cast<uint64_t>(thresholds::kCcdThresholds.min_bytes_for_parallel);
    // Preserve Exp 6's < 256 KiB -> 1T floor under defaults; only raise small payloads to
    // min_bytes_for_parallel when the caller explicitly lowered parallel_min_work_bytes.
    const uint64_t eff_footprint =
        (static_cast<uint64_t>(ctx.cfg->parallel_min_work_bytes) < min_par_fp)
            ? std::max<uint64_t>(payload_footprint, min_par_fp)
            : payload_footprint;
    const uint32_t cap = thresholds::ccd_thread_cap(eff_footprint, avail, zero_barrier_slabs);
    return std::max<uint32_t>(1u, cap);
}

// Materialize borrowed wire inputs into staged src_plane / rep_plane (used only when
// decode_block() routes to odd-S RegA_Direct, RegC_Sparse, RegBC_Hybrid, or full-stride RegB).
// Parallelizes across the num_sys + e0 packets whenever payload work exceeds parallel_min_work_bytes.
void materialize_borrowed_planes(const DecodeContext& ctx) noexcept {
    if (!ctx.direct_wire) {
        return;
    }
    const size_t S = ctx.st->packet_bytes;
    const size_t row_stride = ctx.st->row_stride;
    const size_t num_sys = static_cast<size_t>(ctx.num_sys);
    const size_t total_pkts = num_sys + static_cast<size_t>(ctx.e0);
    if (total_pkts == 0u) {
        return;
    }

    auto unpack_range = [&](size_t begin, size_t end) noexcept {
        for (size_t idx = begin; idx < end; ++idx) {
            if (idx < num_sys) {
                const uint32_t m = ctx.S0[idx];
                const size_t roff = static_cast<size_t>(m) * row_stride;
                fountain_unpack_to_planes(ctx.src_wire_ptrs[m], S, S,
                                          ctx.st->src_plane[0] + roff,
                                          ctx.st->src_plane[1] + roff,
                                          ctx.st->src_plane[2] + roff,
                                          ctx.st->src_plane[3] + roff,
                                          row_stride);
            } else {
                const uint32_t slot = ctx.sel_slots[idx - num_sys];
                const size_t roff = static_cast<size_t>(slot) * row_stride;
                fountain_unpack_to_planes(ctx.rep_wire_ptrs[slot], ctx.rep_wire_lens[slot], S,
                                          ctx.st->rep_plane[0] + roff,
                                          ctx.st->rep_plane[1] + roff,
                                          ctx.st->rep_plane[2] + roff,
                                          ctx.st->rep_plane[3] + roff,
                                          row_stride);
            }
        }
    };

    const uint64_t total_bytes =
        mul_sat_u64(static_cast<uint64_t>(total_pkts), static_cast<uint64_t>(S));
    const uint32_t eff_threads =
        effective_parallel_threads(ctx, total_bytes, /*zero_barrier_slabs=*/true);
    if (eff_threads > 1u && total_pkts > 1u) {
        const size_t chunks = std::min<size_t>(total_pkts, static_cast<size_t>(eff_threads));
        ctx.parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
            const size_t q = total_pkts / chunks;
            const size_t r = total_pkts % chunks;
            unpack_range(cb * q + std::min(cb, r), ce * q + std::min(ce, r));
        });
    } else {
        unpack_range(0u, total_pkts);
    }
}

// Parallel helper over (plane_group, byte_slab) pairs with Exp 6 CCD thread capping.
template <typename Traits, typename Fn>
void dispatch_plane_slabs(const DecodeContext& ctx,
                          uint64_t estimated_work_bytes,
                          Fn&& fn) noexcept {
    const size_t simd_bytes = ctx.st->simd_bytes;
    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);

    const uint32_t eff_threads =
        effective_parallel_threads(ctx, estimated_work_bytes, /*zero_barrier_slabs=*/true);
    if (eff_threads <= 1u) {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            fn(g, size_t{0u}, simd_bytes);
        }
        return;
    }

    const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kGroups);
    const size_t num_slabs = compute_slab_count(simd_bytes, min_slab, target_slabs);
    const size_t total_tasks = static_cast<size_t>(kGroups) * num_slabs;
    if (total_tasks <= 1u) {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            fn(g, size_t{0u}, simd_bytes);
        }
        return;
    }

    // Cap dispatched work items to eff_threads so ThreadPool never wakes excess cross-CCD cores.
    const size_t dispatch_chunks =
        std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
    ctx.parallel_for.run(dispatch_chunks, [&](size_t chunk_begin, size_t chunk_end) noexcept {
        const size_t q = total_tasks / dispatch_chunks;
        const size_t r = total_tasks % dispatch_chunks;
        const size_t task_begin = chunk_begin * q + std::min(chunk_begin, r);
        const size_t task_end = chunk_end * q + std::min(chunk_end, r);
        for (size_t task = task_begin; task < task_end; ++task) {
            const uint32_t g = static_cast<uint32_t>(task / num_slabs);
            const size_t s = task % num_slabs;
            size_t b0 = 0u;
            size_t b1 = 0u;
            compute_slab_bounds(simd_bytes, num_slabs, s, b0, b1);
            if (b0 < b1) {
                fn(g, b0, b1);
            }
        }
    });
}

// Allocate 4-plane T-row slab from Workspace.
[[nodiscard]] bool alloc_4plane_slab(Workspace& ws,
                                     uint32_t rows,
                                     size_t row_stride,
                                     uint8_t* out_planes[4]) noexcept {
    size_t one_plane = 0u;
    if (!mul_checked(static_cast<size_t>(rows), row_stride, one_plane)) {
        return false;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        out_planes[q] = static_cast<uint8_t*>(ws.alloc_bytes(one_plane, kWorkspaceAlignment));
        if (out_planes[q] == nullptr) {
            return false;
        }
    }
    return true;
}

// Execute base-tier unweighted IFFT_0 on `g_slab` (for RegimeA_Residual).
// Uses occupancy-gated full fused IFFT when `use_full_ifft` is true (`num_sys * 4 >= T`).
void run_base_tier_ifft(const KernelTable& kt,
                        Tier base_tier,
                        uint8_t* const g_slab[4],
                        size_t row_stride,
                        uint32_t log_t,
                        uint32_t valid_count,
                        const uint8_t* active_mask,
                        bool use_full_ifft,
                        const DecodeContext& ctx) noexcept {
    if (log_t == 0u) {
        return;
    }
    const uint64_t work_bytes = mul_sat_u64(
        mul_sat_u64(static_cast<uint64_t>(ctx.st->domain_t),
                    static_cast<uint64_t>(ctx.st->simd_bytes)),
        mul_sat_u64(4ull, static_cast<uint64_t>(log_t)));
    if (base_tier == Tier::Tier8) {
        dispatch_plane_slabs<FieldTraits<Tier::Tier8>>(
            ctx, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                if (use_full_ifft) {
                    kt.ifft_gf8(g_slab[g], row_stride, log_t, uint8_t{0u}, b0, b1);
                } else {
                    kt.ifft_pruned_gf8(g_slab[g], row_stride, log_t, uint8_t{0u},
                                       valid_count, active_mask, b0, b1);
                }
            });
    } else if (base_tier == Tier::Tier16) {
        dispatch_plane_slabs<FieldTraits<Tier::Tier16>>(
            ctx, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                const uint32_t p0 = g * 2u;
                if (use_full_ifft) {
                    kt.ifft_gf16(make_slab2(g_slab[p0], g_slab[p0 + 1u], row_stride),
                                 log_t, uint16_t{0u}, b0, b1);
                } else {
                    kt.ifft_pruned_gf16(make_slab2(g_slab[p0], g_slab[p0 + 1u], row_stride),
                                        log_t, uint16_t{0u}, valid_count, active_mask, b0, b1);
                }
            });
    } else {
        dispatch_plane_slabs<FieldTraits<Tier::Tier32>>(
            ctx, work_bytes, [&](uint32_t /*g*/, size_t b0, size_t b1) noexcept {
                if (use_full_ifft) {
                    kt.ifft_gf32(make_slab4(g_slab[0], g_slab[1], g_slab[2], g_slab[3], row_stride),
                                 log_t, uint32_t{0u}, b0, b1);
                } else {
                    kt.ifft_pruned_gf32(make_slab4(g_slab[0], g_slab[1], g_slab[2], g_slab[3], row_stride),
                                        log_t, uint32_t{0u}, valid_count, active_mask, b0, b1);
                }
            });
    }
}

// Zero-overhead test-only workspace cap wrapper:
//   - When test_cap == 0 (100% of production decodes): invokes fn(scratch) directly without
//     constructing any Workspace local (0 epoch atomic RMWs).
//   - When test_cap > 0: computes exact post-64B-alignment available bytes before clamping cap
//     so an unaligned cursor never causes premature alloc_bytes() failure.
template <typename Fn>
[[nodiscard]] Status with_optional_test_cap(Workspace& scratch,
                                            size_t test_cap,
                                            Fn&& fn) noexcept {
    if (test_cap == 0u) [[likely]] {
        return fn(scratch);
    }
    Workspace::Scope cap_scope(scratch);
    const size_t rem = scratch.remaining();
    const uint8_t* const base = scratch.data();
    size_t post_align_avail = 0u;
    if (base != nullptr && rem > 0u) {
        const uintptr_t cur_addr = reinterpret_cast<uintptr_t>(base) + scratch.used();
        const size_t pad = (kWorkspaceAlignment -
                            static_cast<size_t>(cur_addr & (kWorkspaceAlignment - 1u))) &
                           (kWorkspaceAlignment - 1u);
        post_align_avail = (rem > pad) ? (rem - pad) : size_t{0u};
    }
    const size_t cap = std::min<size_t>(post_align_avail, test_cap);
    void* const sub_mem = (cap > 0u) ? scratch.alloc_bytes(cap, kWorkspaceAlignment) : nullptr;
    if (sub_mem == nullptr) {
        return Status::WorkspaceTooSmall;
    }
    Workspace bounded = Workspace::from_external(sub_mem, cap);
    return fn(bounded);
}

// ============================================================================
// Tiled Cauchy Matrix Multiply Helper:
//   dst[a] = (init_accum ? dst[a] : 0) ^ sum_c (row_scale[a] * col_scale[c] / (dst_omega[a] ^ src_omega[c])) * src[c]
// ============================================================================

template <typename Traits>
[[nodiscard]] Status run_tiled_cauchy_matmul(const DecodeContext& ctx,
                                             uint8_t* const* const dst_ptrs[4],
                                             const typename Traits::Elem* dst_omega,
                                             const typename Traits::Elem* row_scale,  // nullptr => 1
                                             uint32_t num_dst,
                                             const uint8_t* const* const src_ptrs[4],
                                             const typename Traits::Elem* src_omega,
                                             const typename Traits::Elem* col_scale,
                                             uint32_t num_src,
                                             bool initial_accumulate,
                                             size_t max_bytes_clamp = 0u) noexcept {
    using Elem = typename Traits::Elem;
    if (num_dst == 0u || num_src == 0u) {
        return Status::Ok;
    }

    const size_t test_cap =
        detail::g_test_cauchy_matmul_cap_bytes.load(std::memory_order_relaxed);
    return with_optional_test_cap(
        *ctx.scratch, test_cap, [&](Workspace& active_scratch) noexcept -> Status {
            Workspace::Scope scope(active_scratch);

            // 2D row+column tiling bounded by BOTH kMaxCauchyTileElems (<= 512 KiB) AND actual
            // active_scratch.remaining() so tight-scratch fallbacks shrink cleanly down to small
            // tiles instead of failing when E^2 * 2 * sizeof(Elem) exceeds available workspace.
            // When rem_bytes <= align_slack (e.g. 128 B on a 64B-aligned cursor), fall back to 1x1
            // and let the two alloc<Elem>(1) calls decide directly (zero false rejections!).
            const size_t rem_bytes = active_scratch.remaining();
            const size_t align_slack = size_t{2u} * kWorkspaceAlignment;
            const size_t max_elems_by_mem =
                (rem_bytes > align_slack)
                    ? std::max<size_t>(size_t{1u},
                                       (rem_bytes - align_slack) / (size_t{2u} * sizeof(Elem)))
                    : size_t{1u};
            const uint32_t max_tile = static_cast<uint32_t>(
                std::min<size_t>(kMaxCauchyTileElems, max_elems_by_mem));

            uint32_t tile_rows = 1u;
            uint32_t tile_cols = 1u;
            const uint64_t full_elems =
                static_cast<uint64_t>(num_dst) * static_cast<uint64_t>(num_src);
            if (full_elems <= static_cast<uint64_t>(max_tile)) {
                tile_rows = num_dst;
                tile_cols = num_src;
            } else {
                const uint32_t pref_cols = std::min<uint32_t>(num_src, 256u);
                tile_rows = std::min<uint32_t>(
                    num_dst, std::max<uint32_t>(1u, max_tile / std::max<uint32_t>(1u, pref_cols)));
                tile_cols = std::min<uint32_t>(
                    num_src, std::max<uint32_t>(1u, max_tile / std::max<uint32_t>(1u, tile_rows)));
                // When max_tile is very small (e.g. tight-scratch fallback), keep tiles reasonably square.
                while (tile_rows < num_dst && tile_cols > 16u &&
                       static_cast<uint64_t>(tile_rows * 2u) * static_cast<uint64_t>(tile_cols / 2u) <=
                           static_cast<uint64_t>(max_tile) &&
                       tile_rows * 2u <= tile_cols) {
                    tile_rows = std::min<uint32_t>(num_dst, tile_rows * 2u);
                    tile_cols =
                        std::min<uint32_t>(num_src, std::max<uint32_t>(1u, max_tile / tile_rows));
                }
            }
            const size_t tile_elems =
                static_cast<size_t>(tile_rows) * static_cast<size_t>(tile_cols);

            Elem* const denom = active_scratch.alloc<Elem>(tile_elems);
            Elem* const mat_tile = active_scratch.alloc<Elem>(tile_elems);
            if (denom == nullptr || mat_tile == nullptr) {
                return Status::WorkspaceTooSmall;
            }

            const size_t simd_bytes = ctx.st->simd_bytes;

            for (uint32_t r0 = 0u; r0 < num_dst; r0 += tile_rows) {
                const uint32_t cur_r = std::min<uint32_t>(tile_rows, num_dst - r0);
                uint8_t* const* const tile_dst_ptrs[4] = {
                    dst_ptrs[0] + r0, dst_ptrs[1] + r0, dst_ptrs[2] + r0, dst_ptrs[3] + r0
                };
                const Elem* const tile_dst_omega = dst_omega + r0;
                const Elem* const tile_row_scale =
                    (row_scale != nullptr) ? (row_scale + r0) : nullptr;

                for (uint32_t c0 = 0u; c0 < num_src; c0 += tile_cols) {
                    const uint32_t cur_c = std::min<uint32_t>(tile_cols, num_src - c0);
                    const size_t cur_elems =
                        static_cast<size_t>(cur_r) * static_cast<size_t>(cur_c);

                    for (uint32_t a = 0u; a < cur_r; ++a) {
                        const Elem da = tile_dst_omega[a];
                        Elem* const drow = denom + static_cast<size_t>(a) * cur_c;
                        for (uint32_t j = 0u; j < cur_c; ++j) {
                            drow[j] = static_cast<Elem>(da ^ src_omega[c0 + j]);
                        }
                    }

                    Traits::batch_inv(denom, mat_tile, cur_elems);

                    for (uint32_t a = 0u; a < cur_r; ++a) {
                        Elem* const mrow = mat_tile + static_cast<size_t>(a) * cur_c;
                        if (tile_row_scale != nullptr) {
                            const Elem rs = tile_row_scale[a];
                            for (uint32_t j = 0u; j < cur_c; ++j) {
                                mrow[j] = Traits::mul(Traits::mul(rs, col_scale[c0 + j]), mrow[j]);
                            }
                        } else {
                            for (uint32_t j = 0u; j < cur_c; ++j) {
                                mrow[j] = Traits::mul(col_scale[c0 + j], mrow[j]);
                            }
                        }
                    }

                    const uint8_t* const* const tile_src_ptrs[4] = {
                        src_ptrs[0] + c0, src_ptrs[1] + c0, src_ptrs[2] + c0, src_ptrs[3] + c0
                    };
                    const bool accum = initial_accumulate || (c0 > 0u);
                    const uint64_t work_bytes = mul_sat_u64(
                        mul_sat_u64(static_cast<uint64_t>(cur_elems),
                                    static_cast<uint64_t>(simd_bytes)),
                        4ull);

                    dispatch_plane_slabs<Traits>(
                        ctx, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                            const size_t eff_b1 =
                                (max_bytes_clamp > 0u) ? std::min(b1, max_bytes_clamp) : b1;
                            if (b0 < eff_b1) {
                                Traits::matmul(*ctx.kt, tile_dst_ptrs, cur_r, tile_src_ptrs, cur_c,
                                               mat_tile, g, b0, eff_b1, accum);
                            }
                        });
                }
            }

            return Status::Ok;
        });
}

// ============================================================================
// Regime A: Direct Swap-Ratio Eq. (2) Tiled Cauchy Solve (1 <= e_0 <= tau_direct)
// ============================================================================

template <typename Traits>
[[nodiscard]] Status decode_regime_a_direct(DecodeContext& ctx) noexcept {
    using Elem = typename Traits::Elem;
    Workspace::Scope scope(*ctx.scratch);

    const uint32_t K = ctx.st->k;
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t S = ctx.st->packet_bytes;
    const size_t L = ctx.st->plane_bytes;
    const size_t row_stride = ctx.st->row_stride;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;
    const bool direct_wire_out = ctx.direct_wire && ((S & size_t{3u}) == 0u);

    if (!direct_wire_out) {
        materialize_borrowed_planes(ctx);
    }

    uint8_t** dst_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    const uint8_t** src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t q = 0u; q < 4u; ++q) {
        dst_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
        src_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(K);
        if (dst_ptrs[q] == nullptr || src_ptrs[q] == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        if (direct_wire_out) {
            const size_t q_off = static_cast<size_t>(q) * L;
            for (uint32_t a = 0u; a < e0; ++a) {
                dst_ptrs[q][a] = ctx.out_src_ptrs[ctx.L0[a]] + q_off;
            }
            for (uint32_t i = 0u; i < num_sys; ++i) {
                src_ptrs[q][i] = ctx.src_wire_ptrs[ctx.S0[i]] + q_off;
            }
            for (uint32_t b = 0u; b < e0; ++b) {
                src_ptrs[q][num_sys + b] = ctx.rep_wire_ptrs[ctx.sel_slots[b]] + q_off;
            }
        } else {
            for (uint32_t a = 0u; a < e0; ++a) {
                dst_ptrs[q][a] = ctx.st->src_plane[q] + static_cast<size_t>(ctx.L0[a]) * row_stride;
            }
            for (uint32_t i = 0u; i < num_sys; ++i) {
                src_ptrs[q][i] = ctx.st->src_plane[q] + static_cast<size_t>(ctx.S0[i]) * row_stride;
            }
            for (uint32_t b = 0u; b < e0; ++b) {
                src_ptrs[q][num_sys + b] =
                    ctx.st->rep_plane[q] + static_cast<size_t>(ctx.sel_slots[b]) * row_stride;
            }
        }
    }

    const size_t clamp_bytes = direct_wire_out ? L : size_t{0u};

    // Ultra-fast e_0 == 1 closed-form path:
    //   D_l = ((wr ^ wl) / s_t(wr)) * R_r  ^  sum_{m in S_0} ((wr ^ wl) / (wm ^ wr)) * D_m
    if (e0 == 1u) {
        const Elem wl = Traits::omega(ctx.L0[0]);
        const Elem wr = Traits::omega(ctx.sel_coords[0]);
        const Elem diff_lr = static_cast<Elem>(wl ^ wr);
        const Elem st_r = Traits::eval_s_coord(log_t, ctx.sel_coords[0]);

        Elem* const denom = ctx.scratch->alloc<Elem>(K);
        Elem* const coeffs = ctx.scratch->alloc<Elem>(K);
        if (denom == nullptr || coeffs == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t i = 0u; i < num_sys; ++i) {
            denom[i] = static_cast<Elem>(Traits::omega(ctx.S0[i]) ^ wr);
        }
        denom[num_sys] = st_r;
        Traits::batch_inv(denom, coeffs, K);
        for (uint32_t c = 0u; c < K; ++c) {
            coeffs[c] = Traits::mul(diff_lr, coeffs[c]);
        }

        const uint64_t work_bytes = mul_sat_u64(
            mul_sat_u64(static_cast<uint64_t>(K),
                        static_cast<uint64_t>(ctx.st->simd_bytes)),
            4ull);
        dispatch_plane_slabs<Traits>(
            ctx, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                const size_t eff_b1 = (clamp_bytes > 0u) ? std::min(b1, clamp_bytes) : b1;
                if (b0 < eff_b1) {
                    Traits::matmul(*ctx.kt, dst_ptrs, 1u, src_ptrs, K, coeffs, g, b0, eff_b1,
                                   false);
                }
            });
        if (direct_wire_out) {
            ctx.direct_outputs_written = true;
        }
        return Status::Ok;
    }

    Elem* const dst_omega = ctx.scratch->alloc<Elem>(e0);
    Elem* const src_omega = ctx.scratch->alloc<Elem>(K);
    Elem* const row_scale = ctx.scratch->alloc<Elem>(e0);
    Elem* const col_scale = ctx.scratch->alloc<Elem>(K);
    Elem* const tmp_in = ctx.scratch->alloc<Elem>(std::max<uint32_t>(K, e0));
    Elem* const tmp_inv = ctx.scratch->alloc<Elem>(std::max<uint32_t>(K, e0));
    if (!dst_omega || !src_omega || !row_scale || !col_scale || !tmp_in || !tmp_inv) {
        return Status::WorkspaceTooSmall;
    }

    for (uint32_t a = 0u; a < e0; ++a) {
        dst_omega[a] = Traits::omega(ctx.L0[a]);
    }
    for (uint32_t i = 0u; i < num_sys; ++i) {
        src_omega[i] = Traits::omega(ctx.S0[i]);
    }
    for (uint32_t b = 0u; b < e0; ++b) {
        src_omega[num_sys + b] = Traits::omega(ctx.sel_coords[b]);
    }

    if (e0 <= 8u) {
        // Direct O(e0 * K) locator products (zero FFT/subproduct tree overhead).
        Elem* const L_sys_val = ctx.scratch->alloc<Elem>(num_sys > 0u ? num_sys : 1u);
        Elem* const R_sys_val = ctx.scratch->alloc<Elem>(num_sys > 0u ? num_sys : 1u);
        Elem* const L_deriv = ctx.scratch->alloc<Elem>(e0);
        Elem* const R_at_L = ctx.scratch->alloc<Elem>(e0);
        Elem* const L_at_R = ctx.scratch->alloc<Elem>(e0);
        Elem* const R_deriv = ctx.scratch->alloc<Elem>(e0);
        if (!L_sys_val || !R_sys_val || !L_deriv || !R_at_L || !L_at_R || !R_deriv) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t i = 0u; i < num_sys; ++i) {
            const Elem wm = src_omega[i];
            Elem lv = 1u;
            Elem rv = 1u;
            for (uint32_t a = 0u; a < e0; ++a) {
                lv = Traits::mul(lv, static_cast<Elem>(wm ^ dst_omega[a]));
                rv = Traits::mul(rv, static_cast<Elem>(wm ^ src_omega[num_sys + a]));
            }
            L_sys_val[i] = lv;
            R_sys_val[i] = rv;
        }
        for (uint32_t a = 0u; a < e0; ++a) {
            const Elem wl = dst_omega[a];
            Elem ld = 1u;
            Elem rl = 1u;
            for (uint32_t j = 0u; j < e0; ++j) {
                if (j != a) {
                    ld = Traits::mul(ld, static_cast<Elem>(wl ^ dst_omega[j]));
                }
                rl = Traits::mul(rl, static_cast<Elem>(wl ^ src_omega[num_sys + j]));
            }
            L_deriv[a] = ld;
            R_at_L[a] = rl;
        }
        for (uint32_t b = 0u; b < e0; ++b) {
            const Elem wr = src_omega[num_sys + b];
            Elem lr = 1u;
            Elem rd = 1u;
            for (uint32_t j = 0u; j < e0; ++j) {
                lr = Traits::mul(lr, static_cast<Elem>(wr ^ dst_omega[j]));
                if (j != b) {
                    rd = Traits::mul(rd, static_cast<Elem>(wr ^ src_omega[num_sys + j]));
                }
            }
            L_at_R[b] = lr;
            R_deriv[b] = rd;
        }

        // row_scale[a] = R(omega_{l_a}) / L'(omega_{l_a})
        Traits::batch_inv(L_deriv, tmp_inv, e0);
        for (uint32_t a = 0u; a < e0; ++a) {
            row_scale[a] = Traits::mul(R_at_L[a], tmp_inv[a]);
        }

        // col_scale[0..num_sys-1] = L(omega_m) / R(omega_m)
        if (num_sys > 0u) {
            Traits::batch_inv(R_sys_val, tmp_inv, num_sys);
            for (uint32_t i = 0u; i < num_sys; ++i) {
                col_scale[i] = Traits::mul(L_sys_val[i], tmp_inv[i]);
            }
        }

        // col_scale[num_sys..K-1] = L(omega_r) / (s_t(omega_r) * R'(omega_r))
        for (uint32_t b = 0u; b < e0; ++b) {
            const Elem st_r = Traits::eval_s_coord(log_t, ctx.sel_coords[b]);
            tmp_in[b] = Traits::mul(st_r, R_deriv[b]);
        }
        Traits::batch_inv(tmp_in, tmp_inv, e0);
        for (uint32_t b = 0u; b < e0; ++b) {
            col_scale[num_sys + b] = Traits::mul(L_at_R[b], tmp_inv[b]);
        }
    } else {
        poly::SwapRatioLocators<Elem> loc{};
        if (!Traits::compute_swap_ratio_locators(T, ctx.L0, ctx.sel_coords, e0, loc, *ctx.scratch)) {
            return Status::WorkspaceTooSmall;
        }

        // row_scale[a] = R(omega_{l_a}) / L'(omega_{l_a})
        for (uint32_t a = 0u; a < e0; ++a) {
            tmp_in[a] = loc.L_sys[ctx.L0[a]];
        }
        Traits::batch_inv(tmp_in, tmp_inv, e0);
        for (uint32_t a = 0u; a < e0; ++a) {
            row_scale[a] = Traits::mul(loc.R_sys[ctx.L0[a]], tmp_inv[a]);
        }

        // col_scale for survivors: L(omega_m) / R(omega_m)
        if (num_sys > 0u) {
            for (uint32_t i = 0u; i < num_sys; ++i) {
                tmp_in[i] = loc.R_sys[ctx.S0[i]];
            }
            Traits::batch_inv(tmp_in, tmp_inv, num_sys);
            for (uint32_t i = 0u; i < num_sys; ++i) {
                col_scale[i] = Traits::mul(loc.L_sys[ctx.S0[i]], tmp_inv[i]);
            }
        }

        // col_scale for repairs: L(omega_r) / (s_t(omega_r) * R'(omega_r))
        for (uint32_t b = 0u; b < e0; ++b) {
            const Elem st_r = Traits::eval_s_coord(log_t, ctx.sel_coords[b]);
            tmp_in[b] = Traits::mul(st_r, loc.R_deriv_rep[b]);
        }
        Traits::batch_inv(tmp_in, tmp_inv, e0);
        for (uint32_t b = 0u; b < e0; ++b) {
            col_scale[num_sys + b] = Traits::mul(loc.L_rep[b], tmp_inv[b]);
        }
    }

    const Status st = run_tiled_cauchy_matmul<Traits>(ctx, dst_ptrs, dst_omega, row_scale, e0,
                                                      src_ptrs, src_omega, col_scale, K, false,
                                                      clamp_bytes);
    if (is_ok(st) && direct_wire_out) {
        ctx.direct_outputs_written = true;
    }
    return st;
}

// ============================================================================
// Regime A Residual Fastpath (Optional Forward Residual Subtraction, Eq. 1)
//   1. Unweighted base-tier IFFT_0(S_0) -> P_known
//   2. fft_targets onto each repair block -> Delta_r = R_r ^ P_known(omega_r)
//   3. e_0 x e_0 Cauchy inverse: D_l = (R(wl)/L'(wl)) * sum_r (Delta_r*L(wr)/(s_t(wr)*R'(wr)*(wl^wr)))
// ============================================================================

template <typename Traits>
[[nodiscard]] Status decode_regime_a_residual(DecodeContext& ctx) noexcept {
    using Elem = typename Traits::Elem;
    Workspace::Scope scope(*ctx.scratch);

    const uint32_t K = ctx.st->k;
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t S = ctx.st->packet_bytes;
    const size_t L = ctx.st->plane_bytes;
    const size_t row_stride = ctx.st->row_stride;
    const size_t simd_bytes = ctx.st->simd_bytes;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;
    const bool single_block = (ctx.total_blocks == 1u);
    const bool direct_wire_out = ctx.direct_wire && ((S & size_t{3u}) == 0u);
    const bool direct_odd_out = ctx.direct_wire && ((S & size_t{3u}) != 0u);

    uint8_t* g_slab[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* y_slab[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* delta_slab[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* odd_out_slab[4] = {nullptr, nullptr, nullptr, nullptr};

    if (num_sys > 0u) {
        // Single-block needs only `e0` residual rows in y_slab (saves ~1.4 MiB L3 at K=1024, 5%!).
        const uint32_t y_rows = single_block ? e0 : T;
        if (!alloc_4plane_slab(*ctx.scratch, T, row_stride, g_slab) ||
            !alloc_4plane_slab(*ctx.scratch, y_rows, row_stride, y_slab)) {
            return Status::WorkspaceTooSmall;
        }
        if (!single_block) {
            if (!alloc_4plane_slab(*ctx.scratch, e0, row_stride, delta_slab)) {
                return Status::WorkspaceTooSmall;
            }
        }
    } else if (direct_odd_out) {
        // 100% loss + direct-wire + odd S: unpack only the e0 selected repairs into e0 rows,
        // and write reconstructed lost packets into e0-row odd_out_slab before lost-only pack.
        if (!alloc_4plane_slab(*ctx.scratch, e0, row_stride, y_slab) ||
            !alloc_4plane_slab(*ctx.scratch, e0, row_stride, odd_out_slab)) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t b = 0u; b < e0; ++b) {
            const uint32_t slot = ctx.sel_slots[b];
            const size_t roff = static_cast<size_t>(b) * row_stride;
            fountain_unpack_to_planes(ctx.rep_wire_ptrs[slot], ctx.rep_wire_lens[slot], S,
                                      y_slab[0] + roff, y_slab[1] + roff,
                                      y_slab[2] + roff, y_slab[3] + roff, row_stride);
        }
    }

    uint8_t* const res_slab[4] = {
        single_block ? y_slab[0] : delta_slab[0],
        single_block ? y_slab[1] : delta_slab[1],
        single_block ? y_slab[2] : delta_slab[2],
        single_block ? y_slab[3] : delta_slab[3],
    };

    // Residual source/dest pointers & final lost-output pointers.
    uint8_t** delta_dst_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    const uint8_t** delta_src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t** out_dst_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t q = 0u; q < 4u; ++q) {
        delta_dst_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
        delta_src_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(e0);
        out_dst_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
        if (!delta_dst_ptrs[q] || !delta_src_ptrs[q] || !out_dst_ptrs[q]) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t b = 0u; b < e0; ++b) {
            if (num_sys == 0u) {
                if (direct_wire_out) {
                    delta_src_ptrs[q][b] =
                        ctx.rep_wire_ptrs[ctx.sel_slots[b]] + static_cast<size_t>(q) * L;
                } else if (direct_odd_out) {
                    delta_src_ptrs[q][b] = y_slab[q] + static_cast<size_t>(b) * row_stride;
                } else {
                    delta_src_ptrs[q][b] =
                        ctx.st->rep_plane[q] + static_cast<size_t>(ctx.sel_slots[b]) * row_stride;
                }
                delta_dst_ptrs[q][b] = nullptr;
            } else {
                delta_dst_ptrs[q][b] = res_slab[q] + static_cast<size_t>(b) * row_stride;
                delta_src_ptrs[q][b] = delta_dst_ptrs[q][b];
            }

            if (direct_wire_out) {
                out_dst_ptrs[q][b] =
                    ctx.out_src_ptrs[ctx.L0[b]] + static_cast<size_t>(q) * L;
            } else if (direct_odd_out) {
                // Reuse dead g_slab[0..e0-1] when num_sys > 0, or dedicated odd_out_slab when num_sys == 0.
                uint8_t* const out_base = (num_sys > 0u) ? g_slab[q] : odd_out_slab[q];
                out_dst_ptrs[q][b] = out_base + static_cast<size_t>(b) * row_stride;
            } else {
                out_dst_ptrs[q][b] =
                    ctx.st->src_plane[q] + static_cast<size_t>(ctx.L0[b]) * row_stride;
            }
        }
    }

    // Step 2: Evaluate P_known at repair coordinates via IFFT_0 + fft_targets + repair XOR.
    if (num_sys > 0u) {
        const Tier base_tier = FountainEncoder::base_tier_for_k(K);
        const bool use_full_ifft = (num_sys * 4u >= T);
        const uint32_t mask_t = T - 1u;
        constexpr uint32_t kPlanesPerGrp = tier_planes(Traits::kTier);

        auto load_s0_slice = [&](uint32_t g, size_t b0, size_t b1) noexcept {
            const uint32_t p0 = g * kPlanesPerGrp;
            const size_t w = b1 - b0;
            if (ctx.direct_wire) {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    const uint32_t m = ctx.S0[i];
                    const uint8_t* const wptr = ctx.src_wire_ptrs[m];
                    const size_t roff = static_cast<size_t>(m) * row_stride + b0;
                    for (uint32_t q = 0u; q < kPlanesPerGrp; ++q) {
                        copy_wire_plane_slice(g_slab[p0 + q] + roff, wptr, S, L, p0 + q, b0, w);
                    }
                }
            } else {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    const uint32_t m = ctx.S0[i];
                    Traits::copy_row(g_slab, m, ctx.st->src_plane, m, row_stride, g, b0, b1);
                }
            }
            if (use_full_ifft) {
                for (uint32_t a = 0u; a < e0; ++a) {
                    Traits::zero_row(g_slab, ctx.L0[a], row_stride, g, b0, b1);
                }
                for (uint32_t r = K; r < T; ++r) {
                    Traits::zero_row(g_slab, r, row_stride, g, b0, b1);
                }
            }
        };

        auto xor_rep_block_slice = [&](const BlockRange& br, uint32_t g, size_t b0, size_t b1) noexcept {
            const uint32_t p0 = g * kPlanesPerGrp;
            const size_t w = b1 - b0;
            if (ctx.direct_wire) {
                for (uint32_t j = 0u; j < br.count; ++j) {
                    const uint32_t b = br.start_idx + j;
                    const uint32_t slot = ctx.sel_slots[b];
                    const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
                    const size_t rlen = ctx.rep_wire_lens[slot];
                    const size_t roff = static_cast<size_t>(b) * row_stride + b0;
                    for (uint32_t q = 0u; q < kPlanesPerGrp; ++q) {
                        xor_wire_plane_slice(*ctx.kt, res_slab[p0 + q] + roff, rptr, rlen, L,
                                             p0 + q, b0, w);
                    }
                }
            } else {
                for (uint32_t j = 0u; j < br.count; ++j) {
                    const uint32_t b = br.start_idx + j;
                    Traits::xor_row(*ctx.kt, res_slab, b, ctx.st->rep_plane,
                                    ctx.sel_slots[b], row_stride, g, b0, b1);
                }
            }
        };

        uint32_t* const local_targets = ctx.scratch->alloc<uint32_t>(e0);
        if (local_targets == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        const uint64_t fft_work = mul_sat_u64(
            mul_sat_u64(static_cast<uint64_t>(T), static_cast<uint64_t>(simd_bytes)),
            mul_sat_u64(8ull, static_cast<uint64_t>(std::max<uint32_t>(1u, log_t))));

        if (single_block && base_tier == Traits::kTier) {
            // L2-fused single-pass per plane group: copy S0 + zero L0 + IFFT_0 + fft_targets + XOR!
            // Keeps (P0,P1) and (P2,P3) hot inside L2 without an intermediate full-block eviction.
            const BlockRange br = ctx.all_blocks[0];
            const Elem shift_b = Traits::omega(br.blk << log_t);
            for (uint32_t j = 0u; j < br.count; ++j) {
                local_targets[j] = ctx.sel_coords[j] & mask_t;
            }
            dispatch_plane_slabs<Traits>(
                ctx, fft_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                    load_s0_slice(g, b0, b1);
                    if (log_t > 0u) {
                        if (use_full_ifft) {
                            Traits::ifft(*ctx.kt, g_slab, row_stride, g, log_t, Elem{0u}, b0, b1);
                        } else {
                            Traits::ifft_pruned(*ctx.kt, g_slab, row_stride, g, log_t,
                                                Elem{0u}, K, ctx.st->src_present, b0, b1);
                        }
                    }
                    Traits::fft_targets(*ctx.kt, g_slab, g_slab, row_stride, g, log_t,
                                        shift_b, local_targets, br.count, delta_dst_ptrs, b0, b1);
                    xor_rep_block_slice(br, g, b0, b1);
                });
        } else {
            const uint64_t copy_work = mul_sat_u64(
                mul_sat_u64(static_cast<uint64_t>(T), static_cast<uint64_t>(simd_bytes)),
                4ull);
            dispatch_plane_slabs<Traits>(
                ctx, copy_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                    load_s0_slice(g, b0, b1);
                });

            run_base_tier_ifft(*ctx.kt, base_tier, g_slab, row_stride, log_t,
                               K, ctx.st->src_present, use_full_ifft, ctx);

            uint8_t* const work_slab[4] = {
                single_block ? g_slab[0] : y_slab[0],
                single_block ? g_slab[1] : y_slab[1],
                single_block ? g_slab[2] : y_slab[2],
                single_block ? g_slab[3] : y_slab[3],
            };

            for (uint32_t bi = 0u; bi < ctx.total_blocks; ++bi) {
                const BlockRange br = ctx.all_blocks[bi];
                const Elem shift_b = Traits::omega(br.blk << log_t);
                for (uint32_t j = 0u; j < br.count; ++j) {
                    local_targets[j] = ctx.sel_coords[br.start_idx + j] & mask_t;
                }
                uint8_t* const* const blk_out[4] = {
                    delta_dst_ptrs[0] + br.start_idx,
                    delta_dst_ptrs[1] + br.start_idx,
                    delta_dst_ptrs[2] + br.start_idx,
                    delta_dst_ptrs[3] + br.start_idx,
                };
                dispatch_plane_slabs<Traits>(
                    ctx, fft_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                        Traits::fft_targets(*ctx.kt, work_slab, g_slab, row_stride, g, log_t,
                                            shift_b, local_targets, br.count, blk_out, b0, b1);
                        xor_rep_block_slice(br, g, b0, b1);
                    });
            }
        }
    }

    // Step 3: Solve e_0 x e_0 Cauchy system.
    //   - GF(2^8) & GF(2^16) with e_0 <= 256: direct log-domain inverse matrix (0 SubproductTrees,
    //     0 multipoint evals, 0 batch_inv -> ~2.5 us vs ~66 us at E = 57!).
    //   - GF(2^32) or e_0 > 256: O(e_0 log^2 e_0) CauchyBurstWeights + tiled matmul.
    Elem* const L_omega = ctx.scratch->alloc<Elem>(e0);
    Elem* const R_omega = ctx.scratch->alloc<Elem>(e0);
    Elem* const st_r_arr = ctx.scratch->alloc<Elem>(e0);
    if (!L_omega || !R_omega || !st_r_arr) {
        return Status::WorkspaceTooSmall;
    }

    for (uint32_t i = 0u; i < e0; ++i) {
        L_omega[i] = Traits::omega(ctx.L0[i]);
        R_omega[i] = Traits::omega(ctx.sel_coords[i]);
        st_r_arr[i] = Traits::eval_s_coord(log_t, ctx.sel_coords[i]);
    }

    const size_t clamp_bytes = direct_wire_out ? L : size_t{0u};

    // Optional internal test cap for Step-3 Cauchy arena (zero Workspace ctor/epoch overhead when
    // disabled; when enabled, proves E <= 256 log-direct failure rewinds cleanly into tiled fallback).
    const size_t step3_cap =
        detail::g_test_residual_step3_cap_bytes.load(std::memory_order_relaxed);
    const Status mat_st = with_optional_test_cap(
        *ctx.scratch, step3_cap, [&](Workspace& step3_ws) noexcept -> Status {
            struct ScopedCtxScratch {
                Workspace*& slot;
                Workspace* prev;
                ScopedCtxScratch(Workspace*& s, Workspace* nw) noexcept : slot(s), prev(s) {
                    slot = nw;
                }
                ~ScopedCtxScratch() noexcept { slot = prev; }
            } swap_guard(ctx.scratch, &step3_ws);

            if constexpr (Traits::kTier == Tier::Tier8 || Traits::kTier == Tier::Tier16) {
                if (e0 <= 256u) {
                    Workspace::Scope log_mat_scope(*ctx.scratch);
                    const size_t ee = static_cast<size_t>(e0) * static_cast<size_t>(e0);
                    Elem* const mat_rm = ctx.scratch->alloc<Elem>(ee);
                    if (mat_rm &&
                        build_log_cauchy_inverse_matrix<Elem>(L_omega, R_omega, st_r_arr, e0,
                                                              mat_rm, *ctx.scratch)) {
                        const uint64_t work_bytes = mul_sat_u64(
                            mul_sat_u64(static_cast<uint64_t>(ee), static_cast<uint64_t>(simd_bytes)),
                            4ull);
                        dispatch_plane_slabs<Traits>(
                            ctx, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                                const size_t eff_b1 =
                                    (clamp_bytes > 0u) ? std::min(b1, clamp_bytes) : b1;
                                if (b0 < eff_b1) {
                                    Traits::matmul(*ctx.kt, out_dst_ptrs, e0, delta_src_ptrs, e0,
                                                   mat_rm, g, b0, eff_b1, false);
                                }
                            });
                        detail::fountain_diag_inc(detail::kDiagResidualLogDirect);
                        return Status::Ok;
                    }
                }
            }

            Elem* const inv_st_r = ctx.scratch->alloc<Elem>(e0);
            Elem* const col_scale = ctx.scratch->alloc<Elem>(e0);
            if (!inv_st_r || !col_scale) {
                return Status::WorkspaceTooSmall;
            }
            poly::CauchyBurstWeights<Elem> cw{};
            if (!Traits::compute_cauchy_burst_weights(L_omega, R_omega, e0, cw, *ctx.scratch)) {
                return Status::WorkspaceTooSmall;
            }
            Traits::batch_inv(st_r_arr, inv_st_r, e0);
            for (uint32_t b = 0u; b < e0; ++b) {
                col_scale[b] = Traits::mul(cw.col_scale[b], inv_st_r[b]);
            }
            const Status st = run_tiled_cauchy_matmul<Traits>(
                ctx, out_dst_ptrs, L_omega, cw.row_scale, e0, delta_src_ptrs, R_omega, col_scale,
                e0, false, clamp_bytes);
            if (is_ok(st)) {
                detail::fountain_diag_inc(detail::kDiagResidualTiledFallback);
            }
            return st;
        });

    if (!is_ok(mat_st)) {
        return mat_st;
    }

    if (direct_odd_out) {
        // Pack ONLY the e_0 recovered lost packets into out_src_ptrs[L0[a]] (skipping K - e0 survivors).
        uint8_t* const out_base[4] = {
            (num_sys > 0u) ? g_slab[0] : odd_out_slab[0],
            (num_sys > 0u) ? g_slab[1] : odd_out_slab[1],
            (num_sys > 0u) ? g_slab[2] : odd_out_slab[2],
            (num_sys > 0u) ? g_slab[3] : odd_out_slab[3],
        };
        for (uint32_t a = 0u; a < e0; ++a) {
            const size_t roff = static_cast<size_t>(a) * row_stride;
            fountain_pack_from_planes(out_base[0] + roff, out_base[1] + roff,
                                      out_base[2] + roff, out_base[3] + roff,
                                      S, S, ctx.out_src_ptrs[ctx.L0[a]]);
        }
    }
    if (ctx.direct_wire) {
        ctx.direct_outputs_written = true;
    }
    return Status::Ok;
}

// ============================================================================
// Horizon-Free Additive Epoch Rebase Plan (Novel-Basis Diagonal-Zeta-Diagonal)
//   Translates an intra-epoch novel-basis polynomial P_E(Z) = P(b_E ^ Z) back
//   to origin Block-0 basis P(X) = P_E(b_E ^ X) for b_E = omega32(epoch << 16):
//     c'_j = w_j^{-1} * sum_{k >=_S j} (w_k * c_k),  w_k = prod_{i in S, k_i=1} s_i(b_E).
//   Allows all dense repair blocks in one 65,536-epoch to execute pure Tier-2
//   GF(2^16) IFFTs and rebase once in L2 cache via <= 16 GF(2^32) inversions,
//   2(T - 1) tier-dispatched row scales, and |S| plane-outermost xor_buf sweeps!
// ============================================================================

[[nodiscard]] inline uint32_t gf32_mul_gf16_tbl(uint32_t a,
                                                uint16_t b,
                                                const uint16_t* log16,
                                                const uint16_t* exp16) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    const uint32_t lb = static_cast<uint32_t>(log16[b]);
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t r0 =
        (a0 == 0u) ? uint16_t{0u} : exp16[static_cast<uint32_t>(log16[a0]) + lb];
    const uint16_t r1 =
        (a1 == 0u) ? uint16_t{0u} : exp16[static_cast<uint32_t>(log16[a1]) + lb];
    return gf32_pack(r0, r1);
}

[[nodiscard]] inline uint32_t stage_cost_x8(Tier tier) noexcept {
    return (tier == Tier::Tier8) ? 4u : ((tier == Tier::Tier16) ? 6u : 9u);
}

// Per-full-block GF(2^8) multiply savings (in 1/8 muls/B units) of running PhiLCH16 at
// local shift (shift_full & 0xFFFF) instead of PhiLCH32 at shift_full.
[[nodiscard]] inline uint32_t block_rebase_saved_x8(uint32_t log_t,
                                                    uint32_t shift_full) noexcept {
    const uint32_t shift_lo = shift_full & 0xFFFFu;
    uint32_t saved = 0u;
    for (uint32_t st = 0u; st < log_t; ++st) {
        const uint32_t c32 = stage_cost_x8(stage_tier_for_shift(st, shift_full, log_t));
        const uint32_t c16 = stage_cost_x8(stage_tier_for_shift(st, shift_lo, log_t));
        if (c32 > c16) {
            saved += (c32 - c16);
        }
    }
    return saved;
}

// Break-even threshold (in 1/8 muls/B units) for 1-block complete_block_fastpath rebase
// (scored against block_rebase_saved_x8 <= 5 * log_t).
[[nodiscard]] inline uint32_t complete_block_rebase_threshold_x8(IsaLevel isa,
                                                                 uint32_t log_t) noexcept {
    const bool is_gfni = (isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx512Gfni);
    return is_gfni ? (36u + log_t) : 32u;
}

// Analytical ISA-aware break-even threshold (in 1/8 muls/B units) for chained multi-epoch
// non-anchor runs in build_epoch_plan (#725): prevents 1-block minor-epoch tails from
// paying a rebase sweep while rebasing multi-block runs.
[[nodiscard]] inline uint32_t epoch_rebase_threshold_x8(IsaLevel isa,
                                                        uint32_t log_t) noexcept {
    const bool is_gfni = (isa == IsaLevel::Avx2Gfni || isa == IsaLevel::Avx512Gfni);
    return is_gfni ? (108u + 2u * log_t) : (56u + log_t);
}

// Exact mask-aware stage-summed butterfly count of an input-pruned size-T IFFT (or target FFT)
// over sorted coordinates `coords[0..count-1]` masked to `[0, T)`.
// Runs full transform (`full_bfly = log_t * (T >> 1)`) whenever count * 4 >= T.
[[nodiscard]] inline uint64_t pruned_ifft_bfly_num(const uint32_t* coords,
                                                   uint32_t count,
                                                   uint32_t log_t) noexcept {
    const uint32_t half_t = uint32_t{1u} << (log_t - 1u);
    const uint64_t full_bfly =
        static_cast<uint64_t>(log_t) * static_cast<uint64_t>(half_t);
    if (count == 0u) {
        return 0ull;
    }
    if (count >= (half_t >> 1u) || log_t <= 2u || coords == nullptr) {
        return full_bfly;
    }
    uint32_t a[25]{};
    const uint32_t mask_t = (uint32_t{1u} << log_t) - 1u;
    count_aligned_subtrees(coords, count, mask_t, log_t, a);
    uint64_t sum = 0ull;
    for (uint32_t j = 1u; j <= log_t; ++j) {
        sum += (uint64_t{1u} << (j - 1u)) * static_cast<uint64_t>(a[j]);
    }
    return sum;
}

static constexpr uint32_t kMaxEpochRuns = 16u;

struct EpochRun {
    uint32_t epoch = 0u;
    uint32_t d_begin = 0u;
    uint32_t d_end = 0u;
    uint64_t saved_x8_num = 0u;  // unrounded sum(blk_s * pruned_ifft_bfly_num(count, log_t))
    bool qualifies = false;
    bool is_anchor = false;
};

struct EpochPlan {
    EpochRun runs[kMaxEpochRuns]{};
    uint32_t num_runs = 0u;
    uint32_t anchor_ep = 0u;
    uint32_t anchor_shift_omega = 0u;
    uint32_t num_qual_non_anchor = 0u;
    uint32_t qual_non_anchor_runs[kMaxEpochRuns]{};
    bool has_anchor_run = false;
    bool active = false;
};

inline void demote_non_anchor_rebases(EpochPlan& plan) noexcept {
    for (uint32_t r = 0u; r < plan.num_runs; ++r) {
        if (!plan.runs[r].is_anchor) {
            plan.runs[r].qualifies = false;
        }
    }
    plan.num_qual_non_anchor = 0u;
}

[[nodiscard]] inline EpochPlan build_epoch_plan(const BlockRange* dense_blocks,
                                                uint32_t num_dense_blocks,
                                                const uint32_t* sel_coords,
                                                uint32_t log_t,
                                                uint32_t T,
                                                const uint32_t* S0,
                                                uint32_t num_sys,
                                                const uint32_t* L0,
                                                uint32_t e0,
                                                bool use_fft_targets,
                                                IsaLevel isa) noexcept {
    EpochPlan plan{};
    if (log_t == 0u || log_t > 16u || num_dense_blocks == 0u) {
        return plan;
    }

    const uint64_t full_bfly =
        static_cast<uint64_t>(log_t) * static_cast<uint64_t>(T >> 1u);

    uint32_t d = 0u;
    while (d < num_dense_blocks) {
        if (plan.num_runs >= kMaxEpochRuns) {
            return EpochPlan{};
        }
        const uint32_t ep = (dense_blocks[d].blk << log_t) >> 16u;
        uint32_t d_end = d;
        uint64_t saved_num = 0ull;
        while (d_end < num_dense_blocks &&
               ((dense_blocks[d_end].blk << log_t) >> 16u) == ep) {
            const BlockRange db = dense_blocks[d_end];
            const uint32_t blk_s =
                (db.count == T) ? (9u + 3u * log_t) : (16u + 3u * log_t);
            const uint64_t bfly_w =
                pruned_ifft_bfly_num(sel_coords + db.start_idx, db.count, log_t);
            saved_num += static_cast<uint64_t>(blk_s) * bfly_w;
            ++d_end;
        }
        plan.runs[plan.num_runs++] = EpochRun{ep, d, d_end, saved_num, false, false};
        d = d_end;
    }
    plan.active = true;

    // Mask-aware global anchor selection:
    //   Keeping anchor_ep == 0 keeps Block 0 (b0_bfly) and output evaluation (out_bfly)
    //   in GF(2^16); moving to anchor_ep = E != 0 trades those for E's dense repair blocks.
    const uint64_t b0_bfly =
        (num_sys > 0u) ? pruned_ifft_bfly_num(S0, num_sys, log_t) : 0ull;
    const uint64_t out_bfly =
        use_fft_targets ? pruned_ifft_bfly_num(L0, e0, log_t) : full_bfly;
    const uint64_t origin_bonus_num =
        static_cast<uint64_t>(16u + 3u * log_t) * (b0_bfly + out_bfly);

    uint32_t anchor_ep = 0u;
    uint64_t best_score = origin_bonus_num;
    for (uint32_t r = 0u; r < plan.num_runs; ++r) {
        const uint64_t sc =
            (plan.runs[r].epoch == 0u)
                ? (plan.runs[r].saved_x8_num + origin_bonus_num)
                : plan.runs[r].saved_x8_num;
        if (sc > best_score || (sc == best_score && plan.runs[r].epoch == 0u)) {
            best_score = sc;
            anchor_ep = plan.runs[r].epoch;
        }
    }
    plan.anchor_ep = anchor_ep;
    plan.anchor_shift_omega = (anchor_ep == 0u) ? 0u : omega32(anchor_ep << 16u);

    uint32_t anchor_run_idx = plan.num_runs;
    for (uint32_t r = 0u; r < plan.num_runs; ++r) {
        if (plan.runs[r].epoch == anchor_ep) {
            anchor_run_idx = r;
            break;
        }
    }
    if (anchor_run_idx < plan.num_runs) {
        const EpochRun anc = plan.runs[anchor_run_idx];
        for (uint32_t r = anchor_run_idx; r + 1u < plan.num_runs; ++r) {
            plan.runs[r] = plan.runs[r + 1u];
        }
        plan.runs[plan.num_runs - 1u] = anc;
        plan.runs[plan.num_runs - 1u].is_anchor = true;
        plan.runs[plan.num_runs - 1u].qualifies = true;
        plan.has_anchor_run = true;
    }

    const uint64_t rebase_thresh_num =
        static_cast<uint64_t>(epoch_rebase_threshold_x8(isa, log_t)) * full_bfly;
    for (uint32_t r = 0u; r < plan.num_runs; ++r) {
        if (!plan.runs[r].is_anchor && plan.runs[r].saved_x8_num > rebase_thresh_num) {
            plan.runs[r].qualifies = true;
            plan.qual_non_anchor_runs[plan.num_qual_non_anchor++] = r;
        }
    }
    return plan;
}

struct AdditiveRebasePlan {
    uint32_t* w = nullptr;        // [T], w[0] == 1
    uint32_t* w_inv = nullptr;    // [T], w_inv[0] == 1
    uint32_t active_bits[16]{};   // bit indices i in [0, log_t) with lambda_i != 0
    uint32_t num_active = 0u;
    uint32_t T = 0u;
};

[[nodiscard]] inline size_t additive_rebase_plan_bytes(uint32_t T) noexcept {
    return static_cast<size_t>(T) * sizeof(uint32_t) * 2u + size_t{256u};
}

[[nodiscard]] bool build_additive_rebase_plan(uint32_t log_t,
                                              uint32_t epoch,
                                              AdditiveRebasePlan& out,
                                              Workspace& ws) noexcept {
    if (log_t == 0u || log_t > 16u || epoch == 0u) {
        return false;
    }
    const uint32_t T = uint32_t{1u} << log_t;
    if (ws.remaining() < additive_rebase_plan_bytes(T)) {
        return false;
    }
    uint32_t* const w = ws.alloc<uint32_t>(T);
    uint32_t* const w_inv = ws.alloc<uint32_t>(T);
    if (!w || !w_inv) {
        return false;
    }
    uint32_t lambda[16]{};
    uint32_t inv_lambda[16]{};
    const uint32_t epoch_coord = epoch << 16u;
    out.num_active = 0u;
    for (uint32_t i = 0u; i < log_t; ++i) {
        const uint32_t lam = eval_s_omega(i, epoch_coord);
        lambda[i] = lam;
        if (lam != 0u) {
            inv_lambda[i] = gf32_inv(lam);
            out.active_bits[out.num_active++] = i;
        }
    }
    w[0] = 1u;
    w_inv[0] = 1u;
    for (uint32_t i = 0u; i < log_t; ++i) {
        const uint32_t bit = uint32_t{1u} << i;
        const uint32_t lam = lambda[i];
        if (lam == 0u) {
            for (uint32_t m = 0u; m < bit; ++m) {
                w[m | bit] = w[m];
                w_inv[m | bit] = w_inv[m];
            }
        } else {
            const uint32_t ilam = inv_lambda[i];
            for (uint32_t m = 0u; m < bit; ++m) {
                w[m | bit] = gf32_mul(w[m], lam);
                w_inv[m | bit] = gf32_mul(w_inv[m], ilam);
            }
        }
    }
    out.w = w;
    out.w_inv = w_inv;
    out.T = T;
    return true;
}

// In-place Novel-Basis Additive Rebase on Dual-Group [P0|P2]/[P1|P3] compact buffer
// (row r has P0 at g_lo+r*dual_stride, P2 at +w, P1 at g_hi+r*dual_stride, P3 at +w).
inline void apply_additive_rebase_dual(const KernelTable& kt,
                                       const AdditiveRebasePlan& plan,
                                       uint8_t* g_lo,
                                       uint8_t* g_hi,
                                       size_t dual_stride,
                                       size_t w) noexcept {
    const uint32_t T = plan.T;
    const size_t two_w = size_t{2u} * w;
    if (T <= 1u || w == 0u) {
        return;
    }

    auto scale_diag = [&](const uint32_t* diag) noexcept {
        for (uint32_t k = 1u; k < T; ++k) {
            const uint32_t wk = diag[k];
            if (wk == 1u) {
                continue;
            }
            const size_t roff = static_cast<size_t>(k) * dual_stride;
            uint8_t* const rlo = g_lo + roff;
            uint8_t* const rhi = g_hi + roff;
            if ((wk >> 8u) == 0u) {
                const uint8_t c8 = static_cast<uint8_t>(wk);
                kt.scale_gf8(rlo, rlo, c8, two_w);
                kt.scale_gf8(rhi, rhi, c8, two_w);
            } else if ((wk >> 16u) == 0u) {
                kt.scale_gf16(rlo, rhi, rlo, rhi, static_cast<uint16_t>(wk), two_w);
            } else {
                uint8_t* const d4[4] = {rlo, rhi, rlo + w, rhi + w};
                const uint8_t* const s4[4] = {rlo, rhi, rlo + w, rhi + w};
                kt.scale_gf32(d4, s4, wk, w);
            }
        }
    };

    scale_diag(plan.w);

    // Plane-outermost L2-tiled superset-zeta dyadic XOR sweeps (bits commute!).
    uint32_t l2_log = 0u;
    while ((uint32_t{1u} << l2_log) < T &&
           (static_cast<size_t>(uint32_t{1u} << (l2_log + 1u)) * dual_stride) <=
               size_t{512u * 1024u}) {
        ++l2_log;
    }
    const uint32_t l2_rows = uint32_t{1u} << l2_log;
    const bool full_w = (two_w == dual_stride);
    uint8_t* const planes2[2] = {g_lo, g_hi};

    auto run_bit_range = [&](uint8_t* base_p, uint32_t bit_idx,
                             uint32_t row_begin, uint32_t row_end) noexcept {
        const uint32_t half = uint32_t{1u} << bit_idx;
        const uint32_t step = half << 1u;
        if (full_w) {
            const size_t chunk = static_cast<size_t>(half) * dual_stride;
            for (uint32_t b = row_begin; b < row_end; b += step) {
                kt.xor_buf(base_p + static_cast<size_t>(b) * dual_stride,
                           base_p + static_cast<size_t>(b + half) * dual_stride,
                           chunk);
            }
        } else {
            for (uint32_t b = row_begin; b < row_end; b += step) {
                for (uint32_t r = 0u; r < half; ++r) {
                    kt.xor_buf(base_p + static_cast<size_t>(b + r) * dual_stride,
                               base_p + static_cast<size_t>(b + half + r) * dual_stride,
                               two_w);
                }
            }
        }
    };

    for (uint32_t pl = 0u; pl < 2u; ++pl) {
        uint8_t* const base_p = planes2[pl];
        if (l2_log > 0u) {
            for (uint32_t c0 = 0u; c0 < T; c0 += l2_rows) {
                for (uint32_t ai = 0u; ai < plan.num_active; ++ai) {
                    if (plan.active_bits[ai] < l2_log) {
                        run_bit_range(base_p, plan.active_bits[ai], c0, c0 + l2_rows);
                    }
                }
            }
        }
        for (uint32_t ai = 0u; ai < plan.num_active; ++ai) {
            if (plan.active_bits[ai] >= l2_log) {
                run_bit_range(base_p, plan.active_bits[ai], 0u, T);
            }
        }
    }

    scale_diag(plan.w_inv);
}

// In-place Novel-Basis Additive Rebase on standard 4-plane full-stride slab [b0, b1).
inline void apply_additive_rebase_4plane(const KernelTable& kt,
                                         const AdditiveRebasePlan& plan,
                                         uint8_t* const slab[4],
                                         size_t row_stride,
                                         size_t b0,
                                         size_t b1) noexcept {
    const uint32_t T = plan.T;
    const size_t n = b1 - b0;
    if (T <= 1u || n == 0u) {
        return;
    }

    auto scale_diag = [&](const uint32_t* diag) noexcept {
        for (uint32_t k = 1u; k < T; ++k) {
            const uint32_t wk = diag[k];
            if (wk == 1u) {
                continue;
            }
            const size_t roff = static_cast<size_t>(k) * row_stride + b0;
            uint8_t* const d4[4] = {
                slab[0] + roff, slab[1] + roff, slab[2] + roff, slab[3] + roff
            };
            const uint8_t* const s4[4] = {d4[0], d4[1], d4[2], d4[3]};
            kt.scale_gf32(d4, s4, wk, n);
        }
    };

    scale_diag(plan.w);

    const bool full_row = (b0 == 0u && n == row_stride);
    for (uint32_t q = 0u; q < 4u; ++q) {
        uint8_t* const base_p = slab[q];
        for (uint32_t ai = 0u; ai < plan.num_active; ++ai) {
            const uint32_t half = uint32_t{1u} << plan.active_bits[ai];
            const uint32_t step = half << 1u;
            if (full_row) {
                const size_t chunk = static_cast<size_t>(half) * row_stride;
                for (uint32_t b = 0u; b < T; b += step) {
                    kt.xor_buf(base_p + static_cast<size_t>(b) * row_stride,
                               base_p + static_cast<size_t>(b + half) * row_stride,
                               chunk);
                }
            } else {
                for (uint32_t b = 0u; b < T; b += step) {
                    for (uint32_t r = 0u; r < half; ++r) {
                        kt.xor_buf(base_p + static_cast<size_t>(b + r) * row_stride + b0,
                                   base_p + static_cast<size_t>(b + half + r) * row_stride + b0,
                                   n);
                    }
                }
            }
        }
    }

    scale_diag(plan.w_inv);
}

// ============================================================================
// Regime B (Dense Coset Swap-Ratio) + Regime C (Sparse Subproduct Tree) + Hybrid B+C
// ============================================================================

template <typename Traits>
[[nodiscard]] Status decode_regime_bc(DecodeContext& ctx,
                                      bool use_complete_block_fastpath) noexcept {
    using Elem = typename Traits::Elem;
    Workspace::Scope scope(*ctx.scratch);

    const uint32_t K = ctx.st->k;
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t S = ctx.st->packet_bytes;
    const size_t L = ctx.st->plane_bytes;
    const size_t row_stride = ctx.st->row_stride;
    const size_t simd_bytes = ctx.st->simd_bytes;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;
    const uint32_t k_s = ctx.k_s;

    // ------------------------------------------------------------------------
    // Fastpath: Complete single repair block (e_0 == K == T, 1 block)
    //   P(x) = IFFT_{blk}(R_blk) -> D = FFT_0(P)
    // Runs compact L2-tiled Dual-Group Tier-2 [P0|P2]/[P1|P3] (and Tier-1/Tier-3)
    // for BOTH borrowed direct-wire decode_block() AND staged decode().
    // ------------------------------------------------------------------------
    if (use_complete_block_fastpath) {
        if (log_t == 0u) {
            if (ctx.direct_wire) {
                std::memcpy(ctx.out_src_ptrs[0], ctx.rep_wire_ptrs[ctx.sel_slots[0]], S);
                ctx.direct_outputs_written = true;
            } else {
                const size_t soff = static_cast<size_t>(ctx.sel_slots[0]) * row_stride;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memcpy(ctx.st->src_plane[q], ctx.st->rep_plane[q] + soff, L);
                }
            }
            return Status::Ok;
        }
        const uint32_t blk = ctx.all_blocks[0].blk;
        const Elem shift_b = Traits::omega(blk << log_t);
        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
        const uint64_t work_bytes = mul_sat_u64(
            mul_sat_u64(static_cast<uint64_t>(T), static_cast<uint64_t>(simd_bytes)),
            mul_sat_u64(8ull, static_cast<uint64_t>(log_t)));
        const uint32_t eff_threads =
            effective_parallel_threads(ctx, work_bytes, /*zero_barrier_slabs=*/true);

        constexpr bool kDualGf16 = (Traits::kTier == Tier::Tier16);
        const bool tier32_dual = (Traits::kTier == Tier::Tier32 && log_t <= 16u);
        constexpr uint32_t kEffGroups = kDualGf16 ? 1u : Traits::kPlaneGroups;
        constexpr size_t kPlanesPerGrp = static_cast<size_t>(tier_planes(Traits::kTier));
        const size_t total_w = kDualGf16 ? (size_t{2u} * L) : L;

        size_t num_slabs = 1u;
        size_t total_tasks = static_cast<size_t>(kEffGroups);
        size_t dispatch_chunks = 1u;
        if (eff_threads > 1u) {
            const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kEffGroups);
            num_slabs = compute_slab_count(total_w, min_slab, target_slabs);
            total_tasks = static_cast<size_t>(kEffGroups) * num_slabs;
            if (total_tasks > 1u) {
                dispatch_chunks =
                    std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
            }
        }

        const size_t single_rows = kPlanesPerGrp * static_cast<size_t>(T);
        const size_t complete_budget =
            (dispatch_chunks <= 1u && T >= 4096u) ? size_t{12u * 1024u * 1024u} : size_t{768u * 1024u};
        size_t w_slab =
            (single_rows > 0u) ? ((complete_budget / single_rows) & ~size_t{63u}) : 64u;
        if (w_slab < kCacheLineBytes) {
            w_slab = kCacheLineBytes;
        } else if (w_slab > size_t{512u}) {
            w_slab = size_t{512u};
        }
        const size_t max_worker_w64 =
            align_up(max_slab_width(total_w, num_slabs), kCacheLineBytes);
        if (w_slab > max_worker_w64) {
            w_slab = max_worker_w64;
        }

        uint32_t blk_epoch = 0u;
        bool want_complete_rebase = false;
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (tier32_dual) {
                blk_epoch = (blk << log_t) >> 16u;
                if (blk_epoch >= 1u) {
                    const uint32_t saved_x8 = block_rebase_saved_x8(log_t, shift_b);
                    want_complete_rebase =
                        (saved_x8 > complete_block_rebase_threshold_x8(ctx.kt->isa, log_t));
                }
            }
        }

        size_t one_plane_c = 0u;
        size_t worker_bytes = 0u;
        size_t all_bytes = 0u;
        bool fits = false;
        for (;;) {
            size_t worker_bytes_raw = 0u;
            bool ok =
                mul_checked(static_cast<size_t>(T), w_slab, one_plane_c) &&
                mul_checked(kPlanesPerGrp, one_plane_c, worker_bytes_raw) &&
                worker_bytes_raw <=
                    std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u);
            if (ok) {
                worker_bytes = align_up(worker_bytes_raw, kWorkspaceAlignment);
                ok = mul_checked(dispatch_chunks, worker_bytes, all_bytes) &&
                     all_bytes + size_t{256u} <= ctx.scratch->remaining();
            }
            if (ok) {
                fits = true;
                break;
            }
            if (w_slab <= kCacheLineBytes) {
                break;
            }
            w_slab = std::max<size_t>(kCacheLineBytes, (w_slab / 2u) & ~size_t{63u});
        }
        if (fits) {
            uint8_t* const pool = static_cast<uint8_t*>(
                ctx.scratch->alloc_bytes(all_bytes, kWorkspaceAlignment));
            if (pool != nullptr) {
                AdditiveRebasePlan complete_rebase{};
                const bool use_complete_rebase =
                    want_complete_rebase &&
                    build_additive_rebase_plan(log_t, blk_epoch, complete_rebase, *ctx.scratch);

                auto run_complete_worker = [&](size_t worker_id, uint32_t g,
                                               size_t b0, size_t b1) noexcept {
                    uint8_t* const wbase = pool + worker_id * worker_bytes;
                    uint8_t* lg[4] = {nullptr, nullptr, nullptr, nullptr};
                    const uint32_t p0 = g * static_cast<uint32_t>(kPlanesPerGrp);
                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                        lg[p0 + q] = wbase + q * one_plane_c;
                    }
                    for (size_t sb = b0; sb < b1; sb += w_slab) {
                        const size_t w = std::min<size_t>(w_slab, b1 - sb);
                        if constexpr (kDualGf16) {
                            uint8_t* const g_lo = lg[0];
                            uint8_t* const g_hi = lg[1];
                            if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    const uint32_t slot = ctx.sel_slots[i];
                                    copy_dual_wire_gf16(g_lo + static_cast<size_t>(i) * w_slab,
                                                        g_hi + static_cast<size_t>(i) * w_slab,
                                                        ctx.rep_wire_ptrs[slot],
                                                        ctx.rep_wire_lens[slot], L, sb, w);
                                }
                            } else {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    copy_dual_staged_gf16(g_lo + static_cast<size_t>(i) * w_slab,
                                                          g_hi + static_cast<size_t>(i) * w_slab,
                                                          ctx.st->rep_plane, ctx.sel_slots[i],
                                                          row_stride, L, sb, w);
                                }
                            }
                            ctx.kt->ifft_gf16(make_slab2(g_lo, g_hi, w_slab),
                                              log_t, shift_b, 0u, w);
                            ctx.kt->fft_gf16(make_slab2(g_lo, g_hi, w_slab),
                                             log_t, uint16_t{0u}, 0u, w);
                            if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    store_dual_wire_gf16(ctx.out_src_ptrs[i], S, L,
                                                         g_lo + static_cast<size_t>(i) * w_slab,
                                                         g_hi + static_cast<size_t>(i) * w_slab,
                                                         sb, w);
                                }
                            } else {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    store_dual_staged_gf16(ctx.st->src_plane, i, row_stride, L,
                                                           g_lo + static_cast<size_t>(i) * w_slab,
                                                           g_hi + static_cast<size_t>(i) * w_slab,
                                                           sb, w);
                                }
                            }
                        } else if (tier32_dual) {
                            // Tier-3 Dual-Group [P0|P2]/[P1|P3] (dual_stride = 2*w_slab):
                            // runs Block-0 FFT (and rebased IFFT) in ONE single 2*w PhiLCH16 call!
                            const size_t dual_stride = size_t{2u} * w_slab;
                            uint8_t* const g_lo = wbase;
                            uint8_t* const g_hi = wbase + static_cast<size_t>(T) * dual_stride;
                            if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    const uint32_t slot = ctx.sel_slots[i];
                                    const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
                                    const size_t rlen = ctx.rep_wire_lens[slot];
                                    const size_t roff = static_cast<size_t>(i) * dual_stride;
                                    copy_wire_plane_slice(g_lo + roff, rptr, rlen, L, 0u, sb, w);
                                    copy_wire_plane_slice(g_hi + roff, rptr, rlen, L, 1u, sb, w);
                                    copy_wire_plane_slice(g_lo + roff + w, rptr, rlen, L, 2u, sb, w);
                                    copy_wire_plane_slice(g_hi + roff + w, rptr, rlen, L, 3u, sb, w);
                                }
                            } else {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    const size_t soff =
                                        static_cast<size_t>(ctx.sel_slots[i]) * row_stride + sb;
                                    const size_t roff = static_cast<size_t>(i) * dual_stride;
                                    std::memcpy(g_lo + roff, ctx.st->rep_plane[0] + soff, w);
                                    std::memcpy(g_hi + roff, ctx.st->rep_plane[1] + soff, w);
                                    std::memcpy(g_lo + roff + w, ctx.st->rep_plane[2] + soff, w);
                                    std::memcpy(g_hi + roff + w, ctx.st->rep_plane[3] + soff, w);
                                }
                            }
                            if constexpr (Traits::kTier == Tier::Tier32) {
                                if (use_complete_rebase) {
                                    ctx.kt->ifft_gf16(make_slab2(g_lo, g_hi, dual_stride),
                                                      log_t, static_cast<uint16_t>(shift_b & 0xFFFFu),
                                                      0u, size_t{2u} * w);
                                    apply_additive_rebase_dual(*ctx.kt, complete_rebase,
                                                               g_lo, g_hi, dual_stride, w);
                                } else if ((shift_b >> 16u) == 0u) {
                                    ctx.kt->ifft_gf16(make_slab2(g_lo, g_hi, dual_stride),
                                                      log_t, static_cast<uint16_t>(shift_b),
                                                      0u, size_t{2u} * w);
                                } else {
                                    ctx.kt->ifft_gf32(
                                        make_slab4(g_lo, g_hi, g_lo + w, g_hi + w, dual_stride),
                                        log_t, shift_b, 0u, w);
                                }
                                ctx.kt->fft_gf16(make_slab2(g_lo, g_hi, dual_stride),
                                                 log_t, uint16_t{0u}, 0u, size_t{2u} * w);
                            }
                            if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    uint8_t* const dst_w = ctx.out_src_ptrs[i];
                                    const size_t roff = static_cast<size_t>(i) * dual_stride;
                                    store_wire_plane_slice(dst_w, S, L, 0u, sb, g_lo + roff, w);
                                    store_wire_plane_slice(dst_w, S, L, 1u, sb, g_hi + roff, w);
                                    store_wire_plane_slice(dst_w, S, L, 2u, sb, g_lo + roff + w, w);
                                    store_wire_plane_slice(dst_w, S, L, 3u, sb, g_hi + roff + w, w);
                                }
                            } else {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    const size_t doff = static_cast<size_t>(i) * row_stride + sb;
                                    const size_t roff = static_cast<size_t>(i) * dual_stride;
                                    std::memcpy(ctx.st->src_plane[0] + doff, g_lo + roff, w);
                                    std::memcpy(ctx.st->src_plane[1] + doff, g_hi + roff, w);
                                    std::memcpy(ctx.st->src_plane[2] + doff, g_lo + roff + w, w);
                                    std::memcpy(ctx.st->src_plane[3] + doff, g_hi + roff + w, w);
                                }
                            }
                        } else {
                            if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    const uint32_t slot = ctx.sel_slots[i];
                                    const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
                                    const size_t rlen = ctx.rep_wire_lens[slot];
                                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                                        copy_wire_plane_slice(
                                            lg[p0 + q] + static_cast<size_t>(i) * w_slab,
                                            rptr, rlen, L, p0 + static_cast<uint32_t>(q), sb, w);
                                    }
                                }
                            } else {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    const size_t soff =
                                        static_cast<size_t>(ctx.sel_slots[i]) * row_stride + sb;
                                    const size_t doff = static_cast<size_t>(i) * w_slab;
                                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                                        std::memcpy(lg[p0 + q] + doff,
                                                    ctx.st->rep_plane[p0 + q] + soff, w);
                                    }
                                }
                            }
                            Traits::ifft(*ctx.kt, lg, w_slab, g, log_t, shift_b, 0u, w);
                            Traits::fft(*ctx.kt, lg, w_slab, g, log_t, Elem{0u}, 0u, w);
                            if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    uint8_t* const dst_w = ctx.out_src_ptrs[i];
                                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                                        store_wire_plane_slice(
                                            dst_w, S, L, p0 + static_cast<uint32_t>(q), sb,
                                            lg[p0 + q] + static_cast<size_t>(i) * w_slab, w);
                                    }
                                }
                            } else {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    const size_t doff = static_cast<size_t>(i) * row_stride + sb;
                                    const size_t soff = static_cast<size_t>(i) * w_slab;
                                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                                        std::memcpy(ctx.st->src_plane[p0 + q] + doff,
                                                    lg[p0 + q] + soff, w);
                                    }
                                }
                            }
                        }
                    }
                };
                if (dispatch_chunks <= 1u) {
                    for (uint32_t g = 0u; g < kEffGroups; ++g) {
                        run_complete_worker(0u, g, 0u, total_w);
                    }
                } else {
                    ctx.parallel_for.run(dispatch_chunks, [&](size_t cb, size_t ce) noexcept {
                        if (cb >= ce) return;
                        const size_t q = total_tasks / dispatch_chunks;
                        const size_t r = total_tasks % dispatch_chunks;
                        const size_t tb = cb * q + std::min(cb, r);
                        const size_t te = ce * q + std::min(ce, r);
                        for (size_t task = tb; task < te; ++task) {
                            const uint32_t g = static_cast<uint32_t>(task / num_slabs);
                            const size_t s = task % num_slabs;
                            size_t b0 = 0u, b1 = 0u;
                            compute_slab_bounds(total_w, num_slabs, s, b0, b1);
                            if (b0 < b1) {
                                run_complete_worker(cb, g, b0, b1);
                            }
                        }
                    });
                }
                if (ctx.direct_wire) {
                    ctx.direct_outputs_written = true;
                }
                return Status::Ok;
            }
        }

        // Full-stride fallback (only if compact pool didn't fit even at w_slab == 64B).
        materialize_borrowed_planes(ctx);
        uint8_t* g_slab[4] = {nullptr, nullptr, nullptr, nullptr};
        if (!alloc_4plane_slab(*ctx.scratch, T, row_stride, g_slab)) {
            return Status::WorkspaceTooSmall;
        }
        dispatch_plane_slabs<Traits>(
            ctx, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                for (uint32_t i = 0u; i < T; ++i) {
                    Traits::copy_row(g_slab, i, ctx.st->rep_plane,
                                     ctx.sel_slots[i], row_stride, g, b0, b1);
                }
                Traits::ifft(*ctx.kt, g_slab, row_stride, g, log_t, shift_b, b0, b1);
                Traits::fft(*ctx.kt, g_slab, row_stride, g, log_t, Elem{0u}, b0, b1);
                for (uint32_t i = 0u; i < T; ++i) {
                    Traits::copy_row(ctx.st->src_plane, i, g_slab, i, row_stride, g, b0, b1);
                }
            });
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Step 1: Compute full Swap-Ratio scalar locators (L_sys, L_rep, R_sys, R'_rep)
    //         and precompute scalar weights (direct log-domain for GF8/GF16,
    //         Montgomery batch inversion for GF32).
    // ------------------------------------------------------------------------
    const bool want_reuse_r_tree =
        (ctx.num_dense_blocks == 0u && k_s == e0 && k_s > ctx.cfg->sparse_direct_max_count);
    poly::SubproductTree<Elem> reused_r_tree{};
    poly::SwapRatioLocators<Elem> loc{};
    if (!Traits::compute_swap_ratio_locators(T, ctx.L0, ctx.sel_coords, e0, loc, *ctx.scratch,
                                             want_reuse_r_tree ? &reused_r_tree : nullptr)) {
        return Status::WorkspaceTooSmall;
    }

    Elem* const sys_scale = (num_sys > 0u) ? ctx.scratch->alloc<Elem>(num_sys) : nullptr;
    Elem* const dense_rep_scale = ctx.scratch->alloc<Elem>(e0);
    Elem* const sparse_rep_scale = (k_s > 0u) ? ctx.scratch->alloc<Elem>(k_s) : nullptr;
    Elem* const inv_L_deriv = ctx.scratch->alloc<Elem>(e0);
    Elem* const post_scale = ctx.scratch->alloc<Elem>(e0);
    if ((num_sys > 0u && !sys_scale) ||
        !dense_rep_scale || (k_s > 0u && !sparse_rep_scale) || !inv_L_deriv || !post_scale) {
        return Status::WorkspaceTooSmall;
    }

    if constexpr (Traits::kTier == Tier::Tier8 || Traits::kTier == Tier::Tier16) {
        constexpr uint32_t kMod =
            (Traits::kTier == Tier::Tier8) ? uint32_t{255u} : uint32_t{65535u};
        const auto* const log_tbl = []() noexcept -> const Elem* {
            if constexpr (Traits::kTier == Tier::Tier8) {
                return kGf8Tables.log_table;
            } else {
                return gf16_log_exp_tables().log_table;
            }
        }();
        const auto* const exp_tbl = []() noexcept -> const Elem* {
            if constexpr (Traits::kTier == Tier::Tier8) {
                return kGf8Tables.exp_table;
            } else {
                return gf16_log_exp_tables().exp_table;
            }
        }();

        // (a) Survivor pre-scale: sys_scale[i] = L(omega_m) / R(omega_m)
        for (uint32_t i = 0u; i < num_sys; ++i) {
            const uint32_t m = ctx.S0[i];
            const Elem num = loc.L_sys[m];
            const Elem den = loc.R_sys[m];
            sys_scale[i] = (num == 0u || den == 0u)
                               ? Elem{0u}
                               : exp_tbl[static_cast<uint32_t>(log_tbl[num]) + kMod -
                                         static_cast<uint32_t>(log_tbl[den])];
        }

        // (c) Dense repair weights: L(omega_r) / (C_b^2 * R'(omega_r))  (EXPONENT -2!)
        for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
            const BlockRange db = ctx.dense_blocks[d];
            const Elem cb = Traits::eval_s_coord(log_t, db.blk << log_t);
            const uint32_t l_cb = static_cast<uint32_t>(log_tbl[cb]);
            const uint32_t l_icb2 = (l_cb == 0u) ? 0u : ((2u * kMod - 2u * l_cb) % kMod);
            for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                const Elem lr = loc.L_rep[i];
                const Elem rd = loc.R_deriv_rep[i];
                if (lr == 0u || rd == 0u || cb == 0u) {
                    dense_rep_scale[i] = Elem{0u};
                } else {
                    uint32_t s_num = static_cast<uint32_t>(log_tbl[lr]) + l_icb2;
                    if (s_num >= kMod) {
                        s_num -= kMod;
                    }
                    dense_rep_scale[i] =
                        exp_tbl[s_num + kMod - static_cast<uint32_t>(log_tbl[rd])];
                }
            }
        }

        // (d) Sparse repair weights: L(omega_r) / (s_t(omega_r) * R'(omega_r))  (EXPONENT -1!)
        for (uint32_t j = 0u; j < k_s; ++j) {
            const uint32_t b = ctx.sparse_indices[j];
            const Elem lr = loc.L_rep[b];
            const Elem rd = loc.R_deriv_rep[b];
            const Elem st_r = Traits::eval_s_coord(log_t, ctx.sel_coords[b]);
            if (lr == 0u || rd == 0u || st_r == 0u) {
                sparse_rep_scale[j] = Elem{0u};
            } else {
                uint32_t s_den =
                    static_cast<uint32_t>(log_tbl[rd]) + static_cast<uint32_t>(log_tbl[st_r]);
                if (s_den >= kMod) {
                    s_den -= kMod;
                }
                sparse_rep_scale[j] =
                    exp_tbl[static_cast<uint32_t>(log_tbl[lr]) + kMod - s_den];
            }
        }

        // (e) Final post-scale: post_scale[a] = R(omega_{l_a}) / L'(omega_{l_a}), inv_L_deriv[a] = 1 / L'.
        for (uint32_t a = 0u; a < e0; ++a) {
            const uint32_t l = ctx.L0[a];
            const Elem ld = loc.L_sys[l];
            const Elem rl = loc.R_sys[l];
            if (ld == 0u) {
                inv_L_deriv[a] = Elem{0u};
                post_scale[a] = Elem{0u};
            } else {
                const uint32_t l_ld = static_cast<uint32_t>(log_tbl[ld]);
                inv_L_deriv[a] = exp_tbl[kMod - l_ld];
                post_scale[a] = (rl == 0u) ? Elem{0u}
                                           : exp_tbl[static_cast<uint32_t>(log_tbl[rl]) + kMod - l_ld];
            }
        }
    } else {
        // Tier-3 (GF(2^32)) scalar weight computation:
        //   - Whenever T <= 65536, all omega_m (m < T) lie in subfield GF(2^16), so both
        //     L(omega_m) and L'(omega_l) lie strictly in GF(2^16) -> O(1) gf16_inv_log + 2-table mul!
        //   - Whenever all selected repairs lie in a single 65,536-epoch (sel_coords is sorted, so
        //     (sel_coords[0] >> 16) == (sel_coords[e0-1] >> 16)), pairwise differences omega_r ^ omega_{r'}
        //     cancel the upper 16 bits and lie in GF(2^16), so R'(omega_r) lies strictly in GF(2^16)!
        const bool l_in_gf16 = (T <= 65536u);
        const bool r_deriv_in_gf16 =
            (e0 > 0u) && ((ctx.sel_coords[0] >> 16u) == (ctx.sel_coords[e0 - 1u] >> 16u));
        const uint16_t* log16 = nullptr;
        const uint16_t* exp16 = nullptr;
        if (l_in_gf16 || r_deriv_in_gf16) {
            const auto& tbl16 = gf16_log_exp_tables();
            log16 = tbl16.log_table;
            exp16 = tbl16.exp_table;
        }

        Elem* const inv_R_deriv = ctx.scratch->alloc<Elem>(e0);
        Elem* const tmp_in = ctx.scratch->alloc<Elem>(std::max<uint32_t>(K, e0));
        Elem* const tmp_inv = ctx.scratch->alloc<Elem>(std::max<uint32_t>(K, e0));
        if (!inv_R_deriv || !tmp_in || !tmp_inv) {
            return Status::WorkspaceTooSmall;
        }

        if (num_sys > 0u) {
            for (uint32_t i = 0u; i < num_sys; ++i) {
                tmp_in[i] = loc.R_sys[ctx.S0[i]];
            }
            Traits::batch_inv(tmp_in, tmp_inv, num_sys);
            if (l_in_gf16) {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    const uint32_t lv = loc.L_sys[ctx.S0[i]];
                    sys_scale[i] =
                        ((lv >> 16u) == 0u)
                            ? gf32_mul_gf16_tbl(tmp_inv[i], static_cast<uint16_t>(lv), log16, exp16)
                            : Traits::mul(lv, tmp_inv[i]);
                }
            } else {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    sys_scale[i] = Traits::mul(loc.L_sys[ctx.S0[i]], tmp_inv[i]);
                }
            }
        }

        if (r_deriv_in_gf16) {
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t rd = loc.R_deriv_rep[i];
                if (rd == 0u) {
                    inv_R_deriv[i] = 0u;
                } else if ((rd >> 16u) == 0u) {
                    inv_R_deriv[i] =
                        exp16[kMod65535 - static_cast<uint32_t>(log16[static_cast<uint16_t>(rd)])];
                } else {
                    inv_R_deriv[i] = Traits::inv(rd);
                }
            }
        } else {
            Traits::batch_inv(loc.R_deriv_rep, inv_R_deriv, e0);
        }

        if (ctx.num_dense_blocks > 0u) {
            Elem* const cb_sq = ctx.scratch->alloc<Elem>(ctx.num_dense_blocks);
            Elem* const inv_cb2 = ctx.scratch->alloc<Elem>(ctx.num_dense_blocks);
            if (!cb_sq || !inv_cb2) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                const Elem cb = Traits::eval_s_coord(log_t, ctx.dense_blocks[d].blk << log_t);
                cb_sq[d] = Traits::square(cb);
            }
            Traits::batch_inv(cb_sq, inv_cb2, ctx.num_dense_blocks);
            for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                const BlockRange db = ctx.dense_blocks[d];
                const Elem icb2 = inv_cb2[d];
                if (r_deriv_in_gf16) {
                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                        const uint32_t ird = inv_R_deriv[i];
                        const uint32_t lr_ird =
                            ((ird >> 16u) == 0u)
                                ? gf32_mul_gf16_tbl(loc.L_rep[i], static_cast<uint16_t>(ird),
                                                    log16, exp16)
                                : Traits::mul(loc.L_rep[i], ird);
                        dense_rep_scale[i] = Traits::mul(lr_ird, icb2);
                    }
                } else {
                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                        dense_rep_scale[i] =
                            Traits::mul(Traits::mul(loc.L_rep[i], inv_R_deriv[i]), icb2);
                    }
                }
            }
        }

        if (k_s > 0u) {
            for (uint32_t j = 0u; j < k_s; ++j) {
                const uint32_t b = ctx.sparse_indices[j];
                tmp_in[j] = Traits::eval_s_coord(log_t, ctx.sel_coords[b]);
            }
            Traits::batch_inv(tmp_in, tmp_inv, k_s);
            for (uint32_t j = 0u; j < k_s; ++j) {
                const uint32_t b = ctx.sparse_indices[j];
                sparse_rep_scale[j] =
                    Traits::mul(Traits::mul(loc.L_rep[b], inv_R_deriv[b]), tmp_inv[j]);
            }
        }

        if (l_in_gf16) {
            for (uint32_t a = 0u; a < e0; ++a) {
                const uint32_t l = ctx.L0[a];
                const uint32_t ld = loc.L_sys[l];
                if (ld == 0u) {
                    inv_L_deriv[a] = 0u;
                    post_scale[a] = 0u;
                } else if ((ld >> 16u) == 0u) {
                    const uint16_t inv_ld16 =
                        exp16[kMod65535 - static_cast<uint32_t>(log16[static_cast<uint16_t>(ld)])];
                    inv_L_deriv[a] = static_cast<uint32_t>(inv_ld16);
                    post_scale[a] = gf32_mul_gf16_tbl(loc.R_sys[l], inv_ld16, log16, exp16);
                } else {
                    inv_L_deriv[a] = Traits::inv(ld);
                    post_scale[a] = Traits::mul(loc.R_sys[l], inv_L_deriv[a]);
                }
            }
        } else {
            for (uint32_t a = 0u; a < e0; ++a) {
                tmp_in[a] = loc.L_sys[ctx.L0[a]];
            }
            Traits::batch_inv(tmp_in, inv_L_deriv, e0);
            for (uint32_t a = 0u; a < e0; ++a) {
                post_scale[a] = Traits::mul(loc.R_sys[ctx.L0[a]], inv_L_deriv[a]);
            }
        }
    }

    const bool has_poly_term = (num_sys > 0u) || (ctx.num_dense_blocks > 0u);
    const uint32_t mask_t = T - 1u;

    // Gate output-pruned fft_targets on 16-row leaf occupancy (<= 25% of leaves) AND e_0 * 4 < T,
    // eliminating the +60.5 us scattered-L0 regression (e.g. e_0 = 57 random losses at T = 1024).
    bool use_fft_targets_regb = (e0 * 4u < T);
    if (use_fft_targets_regb && log_t >= 4u) {
        uint32_t a_l0[25]{};
        count_aligned_subtrees(ctx.L0, e0, mask_t, log_t, a_l0);
        use_fft_targets_regb = (a_l0[4] * 4u <= (T >> 4u));
    }

    // Anchor-Epoch Basis Shift + Multi-Epoch Chained Rebase Plan (Tier32, T <= 65536):
    //   Anchoring the novel-basis polynomial accumulator at dominant repair epoch E* runs ALL
    //   blocks in E* via Dual-Group PhiLCH16 with ZERO rebase sweeps, chains qualifying non-anchor
    //   runs via cur_ep ^ next_qual_or_anchor_ep on existing (g, y), and evaluates Block 0 + L_0
    //   at shift anchor_shift_omega = omega32(E* << 16).
    EpochPlan epoch_plan{};
    if constexpr (Traits::kTier == Tier::Tier32) {
        epoch_plan = build_epoch_plan(ctx.dense_blocks, ctx.num_dense_blocks, ctx.sel_coords,
                                      log_t, T, ctx.S0, num_sys, ctx.L0, e0,
                                      use_fft_targets_regb, ctx.kt->isa);
    }

    // ------------------------------------------------------------------------
    // Step 1b (Rank #5b + Tier-2/3 Dual-Group [P0|P2]/[P1|P3] + Anchor-Epoch + Compact B + C1):
    //   Per-Worker Column-Slab Fusion for Pure Regime B AND Hybrid B + C1 (k_s <= tau_c1):
    //   - For Tier16: concatenates (P0,P1) and (P2,P3) into virtual width 2*L.
    //   - For Tier32 (T <= 65536): Anchor-Epoch basis shift + chained 2-slab multi-epoch rebase.
    //   - For 0 < k_s <= sparse_direct_max_count: fuses C1 direct-wire Cauchy matmul directly
    //     into each evaluated L_0 tile before post_scale (eliminating materialize_borrowed_planes!).
    // ------------------------------------------------------------------------
    const bool compact_c1_allowed =
        (k_s == 0u) ||
        (k_s <= ctx.cfg->sparse_direct_max_count &&
         detail::g_test_cauchy_matmul_cap_bytes.load(std::memory_order_relaxed) == 0u);
    if (compact_c1_allowed && has_poly_term && log_t > 0u && ctx.num_dense_blocks <= 16u) {
        Workspace::Scope compact_scope(*ctx.scratch);

        const size_t mask_bytes = static_cast<size_t>(ctx.num_dense_blocks) * T;
        const bool masks_fit =
            (ctx.num_dense_blocks == 0u) ||
            (mask_bytes <= (size_t{1u} << 20u) &&
             mask_bytes + size_t{4096u} <= ctx.scratch->remaining());

        const size_t one_full_slab_bytes = static_cast<size_t>(T) * row_stride * 4u;
        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
        constexpr bool kDualGf16 = (Traits::kTier == Tier::Tier16);
        constexpr uint32_t kEffGroups = kDualGf16 ? 1u : Traits::kPlaneGroups;
        constexpr size_t kPlanesPerGrp = static_cast<size_t>(tier_planes(Traits::kTier));
        const size_t total_width =
            kDualGf16 ? (size_t{2u} * L) : (ctx.direct_wire ? L : simd_bytes);

        const uint64_t est_work = mul_sat_u64(
            mul_sat_u64(static_cast<uint64_t>(static_cast<size_t>(num_sys > 0u ? 1u : 0u) +
                                              ctx.num_dense_blocks),
                        static_cast<uint64_t>(T)),
            mul_sat_u64(static_cast<uint64_t>(simd_bytes),
                        mul_sat_u64(4ull, static_cast<uint64_t>(log_t))));

        const uint32_t eff_wave_threads =
            effective_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/false);
        const uint32_t wave_target_slabs =
            (eff_wave_threads > 1u) ? std::max<uint32_t>(1u, eff_wave_threads / kEffGroups) : 1u;
        const size_t wave_num_slabs = compute_slab_count(total_width, min_slab, wave_target_slabs);
        const size_t wave_group_slabs = static_cast<size_t>(kEffGroups) * wave_num_slabs;
        const bool prefer_block_wave =
            (k_s == 0u) &&
            (epoch_plan.num_qual_non_anchor == 0u) &&
            eff_wave_threads > 1u &&
            wave_group_slabs < eff_wave_threads &&
            ctx.num_dense_blocks >= 2u &&
            masks_fit &&
            ctx.scratch->remaining() >=
                mul_sat_u64(one_full_slab_bytes, 3ull) + size_t{4096u};

        if (masks_fit && !prefer_block_wave) {
            const uint32_t eff_threads =
                effective_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/true);
            size_t num_slabs = 1u;
            size_t total_tasks = static_cast<size_t>(kEffGroups);
            size_t dispatch_chunks = 1u;
            if (eff_threads > 1u) {
                const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kEffGroups);
                num_slabs = compute_slab_count(total_width, min_slab, target_slabs);
                total_tasks = static_cast<size_t>(kEffGroups) * num_slabs;
                if (total_tasks > 1u) {
                    dispatch_chunks =
                        std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
                }
            }

            // Size w_slab against ONE active transform buffer (local_g and local_y are never
            // transformed simultaneously: IFFT_0+deriv touches only local_g, IFFT_1 touches only
            // local_y, xor_buf streams linearly, FFT_0 touches only local_g):
            const size_t single_buf_budget =
                (dispatch_chunks <= 1u)
                    ? ((T <= 1024u)
                           ? (kDualGf16 ? size_t{512u * 1024u} : size_t{768u * 1024u})
                           : (kDualGf16 ? size_t{2048u * 1024u}
                                        : ((T >= 8192u) ? size_t{8u * 1024u * 1024u}
                                                        : size_t{4u * 1024u * 1024u})))
                    : size_t{512u * 1024u};
            const size_t single_rows = kPlanesPerGrp * static_cast<size_t>(T);
            size_t init_w_slab =
                (single_rows > 0u) ? ((single_buf_budget / single_rows) & ~size_t{63u}) : 64u;
            if (init_w_slab < kCacheLineBytes) {
                init_w_slab = kCacheLineBytes;
            } else if (init_w_slab > size_t{512u}) {
                init_w_slab = size_t{512u};
            }
            const size_t max_worker_w64 =
                align_up(max_slab_width(total_width, num_slabs), kCacheLineBytes);
            if (init_w_slab > max_worker_w64) {
                init_w_slab = max_worker_w64;
            }

            const bool use_fft_targets = use_fft_targets_regb;
            const bool need_y = (num_sys > 0u && ctx.num_dense_blocks > 0u) ||
                                (ctx.num_dense_blocks >= 2u) || use_fft_targets;
            const size_t slabs_per_worker = need_y ? size_t{2u} : size_t{1u};
            const bool need_out_ptrs = use_fft_targets || (k_s > 0u);
            const bool tier32_dual = (Traits::kTier == Tier::Tier32 && log_t <= 16u);
            EpochPlan compact_epoch_plan = epoch_plan;

            static_assert(kWorkspaceAlignment % sizeof(uint8_t*) == 0u,
                          "Workspace alignment must be a multiple of pointer size");
            constexpr size_t kPtrsPerLine =
                std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));

            size_t meta_bytes = 0u;
            bool meta_ok = true;
            if (ctx.num_dense_blocks > 0u) {
                meta_ok =
                    aligned_add_checked(
                        meta_bytes, static_cast<size_t>(ctx.num_dense_blocks) * sizeof(uint32_t)) &&
                    aligned_add_checked(
                        meta_bytes, static_cast<size_t>(ctx.num_dense_blocks) * sizeof(Elem)) &&
                    aligned_add_checked(meta_bytes, mask_bytes);
            }

            size_t c1_mat_elems = 0u;
            size_t c1_mat_bytes = 0u;
            size_t sp_omega_bytes = 0u;
            uint32_t c1_tile_rows = 0u;
            size_t c1_build_req = 0u;
            if (meta_ok && k_s > 0u) {
                meta_ok =
                    mul_checked(static_cast<size_t>(e0), static_cast<size_t>(k_s), c1_mat_elems) &&
                    mul_checked(c1_mat_elems, sizeof(Elem), c1_mat_bytes) &&
                    mul_checked(static_cast<size_t>(k_s), sizeof(Elem), sp_omega_bytes);
                if (meta_ok) {
                    c1_tile_rows = std::min<uint32_t>(
                        e0,
                        std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxCauchyTileElems / k_s)));
                    const size_t rem_now = ctx.scratch->remaining();
                    for (;;) {
                        size_t tile_elems = 0u;
                        size_t denom_bytes = 0u;
                        size_t peak = 0u;
                        const bool ok_build =
                            mul_checked(static_cast<size_t>(c1_tile_rows),
                                        static_cast<size_t>(k_s), tile_elems) &&
                            mul_checked(tile_elems, sizeof(Elem), denom_bytes) &&
                            aligned_add_checked(peak, meta_bytes) &&
                            aligned_add_checked(peak, c1_mat_bytes) &&
                            aligned_add_checked(peak, sp_omega_bytes) &&
                            aligned_add_checked(peak, denom_bytes) &&
                            aligned_add_checked(peak, size_t{1024u}) &&
                            peak <= rem_now;
                        if (ok_build) {
                            c1_build_req = peak;
                            break;
                        }
                        if (c1_tile_rows <= 1u) {
                            meta_ok = false;
                            break;
                        }
                        c1_tile_rows = std::max<uint32_t>(1u, c1_tile_rows / 2u);
                    }
                }
            }

            size_t worker_out_ptrs_elems = 0u;
            size_t all_out_ptrs_elems = 0u;
            size_t all_out_ptrs_bytes = 0u;
            if (meta_ok && need_out_ptrs) {
                size_t raw_ptrs_elems = 0u;
                meta_ok =
                    mul_checked(kPlanesPerGrp, static_cast<size_t>(e0), raw_ptrs_elems) &&
                    raw_ptrs_elems <= std::numeric_limits<size_t>::max() - (kPtrsPerLine - 1u);
                if (meta_ok) {
                    worker_out_ptrs_elems = align_up(raw_ptrs_elems, kPtrsPerLine);
                    meta_ok =
                        mul_checked(dispatch_chunks, worker_out_ptrs_elems, all_out_ptrs_elems) &&
                        mul_checked(all_out_ptrs_elems, sizeof(uint8_t*), all_out_ptrs_bytes);
                }
            }

            size_t worker_sp_ptrs_elems = 0u;
            size_t all_sp_ptrs_elems = 0u;
            size_t all_sp_ptrs_bytes = 0u;
            if (meta_ok && k_s > 0u) {
                size_t raw_sp_ptrs = 0u;
                meta_ok =
                    mul_checked(kPlanesPerGrp, static_cast<size_t>(k_s), raw_sp_ptrs) &&
                    raw_sp_ptrs <= std::numeric_limits<size_t>::max() - (kPtrsPerLine - 1u);
                if (meta_ok) {
                    worker_sp_ptrs_elems = align_up(raw_sp_ptrs, kPtrsPerLine);
                    meta_ok =
                        mul_checked(dispatch_chunks, worker_sp_ptrs_elems, all_sp_ptrs_elems) &&
                        mul_checked(all_sp_ptrs_elems, sizeof(const uint8_t*), all_sp_ptrs_bytes);
                }
            }

            size_t chain_plans_bytes = 0u;
            if (tier32_dual && compact_epoch_plan.active &&
                compact_epoch_plan.num_qual_non_anchor > 0u) {
                if (!mul_checked(static_cast<size_t>(compact_epoch_plan.num_qual_non_anchor),
                                 additive_rebase_plan_bytes(T), chain_plans_bytes)) {
                    demote_non_anchor_rebases(compact_epoch_plan);
                    chain_plans_bytes = 0u;
                }
            }

            size_t w_slab = init_w_slab;
            size_t one_plane_compact = 0u;
            size_t worker_slab_bytes = 0u;
            size_t all_slabs_bytes = 0u;
            size_t one_sp_plane_bytes = 0u;
            size_t worker_sp_slab_bytes = 0u;
            size_t all_sp_slabs_bytes = 0u;

            bool compact_fits = false;
            if (meta_ok) {
                const size_t rem_avail = ctx.scratch->remaining();
                for (int pass = 0; pass < 2 && !compact_fits; ++pass) {
                    if (pass == 1) {
                        if (chain_plans_bytes == 0u) {
                            break;
                        }
                        demote_non_anchor_rebases(compact_epoch_plan);
                        chain_plans_bytes = 0u;
                        w_slab = init_w_slab;
                    }
                    for (;;) {
                        size_t worker_slab_raw = 0u;
                        size_t req_total = 0u;
                        bool ok =
                            mul_checked(static_cast<size_t>(T), w_slab, one_plane_compact) &&
                            mul_checked(slabs_per_worker * kPlanesPerGrp, one_plane_compact,
                                        worker_slab_raw) &&
                            worker_slab_raw <=
                                std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u);
                        if (ok && k_s > 0u) {
                            size_t worker_sp_raw = 0u;
                            ok = mul_checked(static_cast<size_t>(k_s), w_slab,
                                             one_sp_plane_bytes) &&
                                 mul_checked(kPlanesPerGrp, one_sp_plane_bytes, worker_sp_raw) &&
                                 worker_sp_raw <= std::numeric_limits<size_t>::max() -
                                                      (kWorkspaceAlignment - 1u);
                            if (ok) {
                                worker_sp_slab_bytes = align_up(worker_sp_raw, kWorkspaceAlignment);
                                ok = mul_checked(dispatch_chunks, worker_sp_slab_bytes,
                                                 all_sp_slabs_bytes);
                            }
                        } else if (ok) {
                            one_sp_plane_bytes = 0u;
                            worker_sp_slab_bytes = 0u;
                            all_sp_slabs_bytes = 0u;
                        }
                        if (ok) {
                            worker_slab_bytes = align_up(worker_slab_raw, kWorkspaceAlignment);
                            ok = mul_checked(dispatch_chunks, worker_slab_bytes, all_slabs_bytes) &&
                                 aligned_add_checked(req_total, meta_bytes) &&
                                 aligned_add_checked(req_total, c1_mat_bytes) &&
                                 aligned_add_checked(req_total, all_slabs_bytes) &&
                                 aligned_add_checked(req_total, all_sp_slabs_bytes) &&
                                 aligned_add_checked(req_total, all_out_ptrs_bytes) &&
                                 aligned_add_checked(req_total, all_sp_ptrs_bytes) &&
                                 aligned_add_checked(req_total, chain_plans_bytes) &&
                                 aligned_add_checked(req_total, size_t{1024u}) &&
                                 req_total <= rem_avail &&
                                 c1_build_req <= rem_avail;
                        }
                        if (ok) {
                            compact_fits = true;
                            break;
                        }
                        if (w_slab <= kCacheLineBytes) {
                            break;
                        }
                        w_slab = std::max<size_t>(kCacheLineBytes, (w_slab / 2u) & ~size_t{63u});
                    }
                }
            }

            if (compact_fits) {
                uint8_t* dense_masks = nullptr;
                uint32_t* dense_valid_counts = nullptr;
                Elem* dense_shifts = nullptr;
                if (ctx.num_dense_blocks > 0u) {
                    dense_valid_counts = ctx.scratch->alloc<uint32_t>(ctx.num_dense_blocks);
                    dense_shifts = ctx.scratch->alloc<Elem>(ctx.num_dense_blocks);
                    dense_masks = ctx.scratch->alloc_zeroed<uint8_t>(mask_bytes);
                    if (!dense_valid_counts || !dense_shifts || !dense_masks) {
                        return Status::WorkspaceTooSmall;
                    }
                    for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                        const BlockRange db = ctx.dense_blocks[d];
                        dense_shifts[d] = Traits::omega(db.blk << log_t);
                        const uint32_t max_off =
                            ctx.sel_coords[db.start_idx + db.count - 1u] & mask_t;
                        dense_valid_counts[d] = max_off + 1u;
                        uint8_t* const mptr = dense_masks + static_cast<size_t>(d) * T;
                        for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                            mptr[ctx.sel_coords[i] & mask_t] = 1u;
                        }
                    }
                }

                // Precompute row-major C1 Cauchy matrix [e0 * k_s] once via tiled batch_inv
                // (transient sp_omega + c1_denom reclaimed before allocating worker slabs).
                Elem* c1_mat = nullptr;
                if (k_s > 0u) {
                    c1_mat = ctx.scratch->alloc<Elem>(c1_mat_elems);
                    if (!c1_mat) {
                        return Status::WorkspaceTooSmall;
                    }
                    Workspace::Scope c1_build_scope(*ctx.scratch);
                    Elem* const sp_omega = ctx.scratch->alloc<Elem>(k_s);
                    Elem* const c1_denom = ctx.scratch->alloc<Elem>(
                        static_cast<size_t>(c1_tile_rows) * static_cast<size_t>(k_s));
                    if (!sp_omega || !c1_denom) {
                        return Status::WorkspaceTooSmall;
                    }
                    for (uint32_t j = 0u; j < k_s; ++j) {
                        sp_omega[j] = Traits::omega(ctx.sel_coords[ctx.sparse_indices[j]]);
                    }
                    for (uint32_t r0 = 0u; r0 < e0; r0 += c1_tile_rows) {
                        const uint32_t cur_r = std::min<uint32_t>(c1_tile_rows, e0 - r0);
                        const size_t cur_elems =
                            static_cast<size_t>(cur_r) * static_cast<size_t>(k_s);
                        for (uint32_t a = 0u; a < cur_r; ++a) {
                            const Elem la = Traits::omega(ctx.L0[r0 + a]);
                            Elem* const drow = c1_denom + static_cast<size_t>(a) * k_s;
                            for (uint32_t j = 0u; j < k_s; ++j) {
                                drow[j] = static_cast<Elem>(la ^ sp_omega[j]);
                            }
                        }
                        Elem* const mbase = c1_mat + static_cast<size_t>(r0) * k_s;
                        Traits::batch_inv(c1_denom, mbase, cur_elems);
                        for (uint32_t a = 0u; a < cur_r; ++a) {
                            Elem* const mrow = mbase + static_cast<size_t>(a) * k_s;
                            for (uint32_t j = 0u; j < k_s; ++j) {
                                mrow[j] = Traits::mul(mrow[j], sparse_rep_scale[j]);
                            }
                        }
                    }
                }

                uint8_t* const compact_pool = static_cast<uint8_t*>(
                    ctx.scratch->alloc_bytes(all_slabs_bytes, kWorkspaceAlignment));
                uint8_t* const sp_pool =
                    (k_s > 0u)
                        ? static_cast<uint8_t*>(
                              ctx.scratch->alloc_bytes(all_sp_slabs_bytes, kWorkspaceAlignment))
                        : nullptr;
                // Typed alloc<uint8_t*> starts pointer-array object lifetime cleanly (C++20).
                uint8_t** const ptr_pool =
                    need_out_ptrs ? ctx.scratch->alloc<uint8_t*>(all_out_ptrs_elems) : nullptr;
                const uint8_t** const sp_ptr_pool =
                    (k_s > 0u) ? ctx.scratch->alloc<const uint8_t*>(all_sp_ptrs_elems) : nullptr;
                if (!compact_pool || (k_s > 0u && (!sp_pool || !sp_ptr_pool)) ||
                    (need_out_ptrs && !ptr_pool)) {
                    return Status::WorkspaceTooSmall;
                }

                AdditiveRebasePlan compact_chain_plans[kMaxEpochRuns]{};
                if constexpr (Traits::kTier == Tier::Tier32) {
                    if (tier32_dual && compact_epoch_plan.active &&
                        compact_epoch_plan.num_qual_non_anchor > 0u) {
                        bool plans_ok = true;
                        for (uint32_t q = 0u; q < compact_epoch_plan.num_qual_non_anchor; ++q) {
                            const uint32_t cur_ep =
                                compact_epoch_plan
                                    .runs[compact_epoch_plan.qual_non_anchor_runs[q]]
                                    .epoch;
                            const uint32_t next_ep =
                                (q + 1u < compact_epoch_plan.num_qual_non_anchor)
                                    ? compact_epoch_plan
                                          .runs[compact_epoch_plan.qual_non_anchor_runs[q + 1u]]
                                          .epoch
                                    : compact_epoch_plan.anchor_ep;
                            if (!build_additive_rebase_plan(log_t, cur_ep ^ next_ep,
                                                            compact_chain_plans[q], *ctx.scratch)) {
                                plans_ok = false;
                                break;
                            }
                        }
                        if (!plans_ok) {
                            demote_non_anchor_rebases(compact_epoch_plan);
                        }
                    }
                }

                auto run_compact_worker_range = [&](size_t worker_id, uint32_t g,
                                                    size_t b0, size_t b1) noexcept {
                    uint8_t* const wbase = compact_pool + worker_id * worker_slab_bytes;
                    const bool block0_full_ifft = (num_sys * 4u >= T);

                    if constexpr (Traits::kTier == Tier::Tier32) {
                        if (tier32_dual) {
                            // Tier-3 Dual-Group [P0|P2]/[P1|P3] (dual_stride = 2*w_slab):
                            //   - Qualifying runs + anchor_ep run ONE single 2*w PhiLCH16!
                            //   - Qualifying non-anchor runs chain-rebase in-place on (g_lo, g_hi).
                            //   - Non-qualifying tail blocks & Block 0 (when anchor_ep != 0) run
                            //     ifft_gf32 directly in anchor_ep's basis.
                            const size_t dual_stride = size_t{2u} * w_slab;
                            const size_t dual_plane_bytes = static_cast<size_t>(T) * dual_stride;
                            const uint32_t anchor_shift = compact_epoch_plan.anchor_shift_omega;
                            uint8_t* const g_lo = wbase;
                            uint8_t* const g_hi = wbase + dual_plane_bytes;
                            uint8_t* const y_lo =
                                need_y ? (wbase + size_t{2u} * dual_plane_bytes) : nullptr;
                            uint8_t* const y_hi =
                                need_y ? (wbase + size_t{3u} * dual_plane_bytes) : nullptr;
                            uint8_t* const out_lo = use_fft_targets ? y_lo : g_lo;
                            uint8_t* const out_hi = use_fft_targets ? y_hi : g_hi;

                            uint8_t** out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                            if (need_out_ptrs) {
                                uint8_t** const pbase = ptr_pool + worker_id * worker_out_ptrs_elems;
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    out_ptrs[q] =
                                        pbase + static_cast<size_t>(q) * static_cast<size_t>(e0);
                                }
                                for (uint32_t a = 0u; a < e0; ++a) {
                                    const uint32_t row = use_fft_targets ? a : ctx.L0[a];
                                    const size_t roff = static_cast<size_t>(row) * dual_stride;
                                    out_ptrs[0][a] = out_lo + roff;
                                    out_ptrs[1][a] = out_hi + roff;
                                }
                            }
                            size_t bound_out_w = 0u;
                            const bool need_4plane_out_ptrs =
                                (use_fft_targets && anchor_shift != 0u) || (k_s > 0u);

                            uint8_t* sp_planes[4] = {nullptr, nullptr, nullptr, nullptr};
                            const uint8_t** sp_src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                            if (k_s > 0u) {
                                uint8_t* const sp_base = sp_pool + worker_id * worker_sp_slab_bytes;
                                const uint8_t** const sp_pbase =
                                    sp_ptr_pool + worker_id * worker_sp_ptrs_elems;
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    sp_planes[q] =
                                        sp_base + static_cast<size_t>(q) * one_sp_plane_bytes;
                                    sp_src_ptrs[q] =
                                        sp_pbase + static_cast<size_t>(q) * static_cast<size_t>(k_s);
                                    for (uint32_t j = 0u; j < k_s; ++j) {
                                        sp_src_ptrs[q][j] =
                                            sp_planes[q] + static_cast<size_t>(j) * w_slab;
                                    }
                                }
                            }

                            auto xor_dual_into_g = [&](size_t w) noexcept {
                                const size_t two_w = size_t{2u} * w;
                                if (two_w == dual_stride) {
                                    ctx.kt->xor_buf(g_lo, y_lo, dual_plane_bytes);
                                    ctx.kt->xor_buf(g_hi, y_hi, dual_plane_bytes);
                                } else {
                                    for (uint32_t r = 0u; r < T; ++r) {
                                        const size_t roff = static_cast<size_t>(r) * dual_stride;
                                        ctx.kt->xor_buf(g_lo + roff, y_lo + roff, two_w);
                                        ctx.kt->xor_buf(g_hi + roff, y_hi + roff, two_w);
                                    }
                                }
                            };

                            auto run_dual_block0 = [&](uint8_t* t_lo, uint8_t* t_hi,
                                                       size_t sb, size_t w) noexcept {
                                if (ctx.direct_wire) {
                                    for (uint32_t i = 0u; i < num_sys; ++i) {
                                        const uint32_t m = ctx.S0[i];
                                        const size_t roff = static_cast<size_t>(m) * dual_stride;
                                        uint8_t* const d4[4] = {
                                            t_lo + roff, t_hi + roff,
                                            t_lo + roff + w, t_hi + roff + w,
                                        };
                                        load_scale_wire_gf32(*ctx.kt, d4, ctx.src_wire_ptrs[m],
                                                             S, L, sb, w, sys_scale[i]);
                                    }
                                } else {
                                    for (uint32_t i = 0u; i < num_sys; ++i) {
                                        const uint32_t m = ctx.S0[i];
                                        const size_t roff = static_cast<size_t>(m) * dual_stride;
                                        const size_t soff = static_cast<size_t>(m) * row_stride + sb;
                                        uint8_t* const d4[4] = {
                                            t_lo + roff, t_hi + roff,
                                            t_lo + roff + w, t_hi + roff + w,
                                        };
                                        const uint8_t* const s4[4] = {
                                            ctx.st->src_plane[0] + soff,
                                            ctx.st->src_plane[1] + soff,
                                            ctx.st->src_plane[2] + soff,
                                            ctx.st->src_plane[3] + soff,
                                        };
                                        ctx.kt->scale_gf32(d4, s4, sys_scale[i], w);
                                    }
                                }
                                const size_t two_w = size_t{2u} * w;
                                if (block0_full_ifft) {
                                    for (uint32_t a = 0u; a < e0; ++a) {
                                        const size_t roff =
                                            static_cast<size_t>(ctx.L0[a]) * dual_stride;
                                        std::memset(t_lo + roff, 0, two_w);
                                        std::memset(t_hi + roff, 0, two_w);
                                    }
                                    for (uint32_t r = K; r < T; ++r) {
                                        const size_t roff = static_cast<size_t>(r) * dual_stride;
                                        std::memset(t_lo + roff, 0, two_w);
                                        std::memset(t_hi + roff, 0, two_w);
                                    }
                                    if (anchor_shift == 0u) {
                                        ctx.kt->ifft_gf16(make_slab2(t_lo, t_hi, dual_stride),
                                                          log_t, uint16_t{0u}, 0u, two_w);
                                    } else {
                                        ctx.kt->ifft_gf32(
                                            make_slab4(t_lo, t_hi, t_lo + w, t_hi + w, dual_stride),
                                            log_t, anchor_shift, 0u, w);
                                    }
                                } else {
                                    if (anchor_shift == 0u) {
                                        ctx.kt->ifft_pruned_gf16(
                                            make_slab2(t_lo, t_hi, dual_stride),
                                            log_t, uint16_t{0u}, K,
                                            ctx.st->src_present, 0u, two_w);
                                    } else {
                                        ctx.kt->ifft_pruned_gf32(
                                            make_slab4(t_lo, t_hi, t_lo + w, t_hi + w, dual_stride),
                                            log_t, anchor_shift, K,
                                            ctx.st->src_present, 0u, w);
                                    }
                                }
                                deriv_novel_gf16(*ctx.kt, make_slab2(t_lo, t_hi, dual_stride),
                                                 T, 0u, two_w);
                            };

                            auto run_dual_dense_block = [&](uint32_t d, uint8_t* t_lo, uint8_t* t_hi,
                                                            size_t sb, size_t w,
                                                            bool run_local_gf16) noexcept {
                                const BlockRange db = ctx.dense_blocks[d];
                                const uint8_t* const mptr =
                                    dense_masks + static_cast<size_t>(d) * T;
                                if (ctx.direct_wire) {
                                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                        const uint32_t off = ctx.sel_coords[i] & mask_t;
                                        const uint32_t slot = ctx.sel_slots[i];
                                        const size_t roff = static_cast<size_t>(off) * dual_stride;
                                        uint8_t* const d4[4] = {
                                            t_lo + roff, t_hi + roff,
                                            t_lo + roff + w, t_hi + roff + w,
                                        };
                                        load_scale_wire_gf32(*ctx.kt, d4, ctx.rep_wire_ptrs[slot],
                                                             ctx.rep_wire_lens[slot], L, sb, w,
                                                             dense_rep_scale[i]);
                                    }
                                } else {
                                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                        const uint32_t off = ctx.sel_coords[i] & mask_t;
                                        const size_t roff = static_cast<size_t>(off) * dual_stride;
                                        const size_t soff =
                                            static_cast<size_t>(ctx.sel_slots[i]) * row_stride + sb;
                                        uint8_t* const d4[4] = {
                                            t_lo + roff, t_hi + roff,
                                            t_lo + roff + w, t_hi + roff + w,
                                        };
                                        const uint8_t* const s4[4] = {
                                            ctx.st->rep_plane[0] + soff,
                                            ctx.st->rep_plane[1] + soff,
                                            ctx.st->rep_plane[2] + soff,
                                            ctx.st->rep_plane[3] + soff,
                                        };
                                        ctx.kt->scale_gf32(d4, s4, dense_rep_scale[i], w);
                                    }
                                }
                                const size_t two_w = size_t{2u} * w;
                                const uint32_t sh = dense_shifts[d];
                                const uint32_t eff_sh =
                                    run_local_gf16 ? (sh & 0xFFFFu) : (sh ^ anchor_shift);
                                const bool run_gf16 = run_local_gf16 || ((eff_sh >> 16u) == 0u);
                                if (db.count * 4u >= T) {
                                    if (db.count < T) {
                                        for (uint32_t r = 0u; r < T; ++r) {
                                            if (mptr[r] == 0u) {
                                                const size_t roff =
                                                    static_cast<size_t>(r) * dual_stride;
                                                std::memset(t_lo + roff, 0, two_w);
                                                std::memset(t_hi + roff, 0, two_w);
                                            }
                                        }
                                    }
                                    if (run_gf16) {
                                        ctx.kt->ifft_gf16(
                                            make_slab2(t_lo, t_hi, dual_stride),
                                            log_t, static_cast<uint16_t>(eff_sh & 0xFFFFu),
                                            0u, two_w);
                                    } else {
                                        ctx.kt->ifft_gf32(
                                            make_slab4(t_lo, t_hi, t_lo + w, t_hi + w, dual_stride),
                                            log_t, eff_sh, 0u, w);
                                    }
                                } else {
                                    if (run_gf16) {
                                        ctx.kt->ifft_pruned_gf16(
                                            make_slab2(t_lo, t_hi, dual_stride),
                                            log_t, static_cast<uint16_t>(eff_sh & 0xFFFFu),
                                            dense_valid_counts[d], mptr, 0u, two_w);
                                    } else {
                                        ctx.kt->ifft_pruned_gf32(
                                            make_slab4(t_lo, t_hi, t_lo + w, t_hi + w, dual_stride),
                                            log_t, eff_sh, dense_valid_counts[d], mptr, 0u, w);
                                    }
                                }
                            };

                            for (size_t sb = b0; sb < b1; sb += w_slab) {
                                const size_t w = std::min<size_t>(w_slab, b1 - sb);
                                const size_t two_w = size_t{2u} * w;

                                bool g_initialized = false;
                                if (compact_epoch_plan.active) {
                                    // 1) Qualifying non-anchor runs: Dual-Group PhiLCH16 + chained rebase!
                                    for (uint32_t q = 0u;
                                         q < compact_epoch_plan.num_qual_non_anchor; ++q) {
                                        const EpochRun& run =
                                            compact_epoch_plan
                                                .runs[compact_epoch_plan.qual_non_anchor_runs[q]];
                                        for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                                            if (!g_initialized) {
                                                run_dual_dense_block(d, g_lo, g_hi, sb, w, true);
                                                g_initialized = true;
                                            } else {
                                                run_dual_dense_block(d, y_lo, y_hi, sb, w, true);
                                                xor_dual_into_g(w);
                                            }
                                        }
                                        apply_additive_rebase_dual(*ctx.kt, compact_chain_plans[q],
                                                                   g_lo, g_hi, dual_stride, w);
                                    }
                                    // 2) Anchor epoch run (placed last): ZERO rebases!
                                    if (compact_epoch_plan.has_anchor_run) {
                                        const EpochRun& anc =
                                            compact_epoch_plan
                                                .runs[compact_epoch_plan.num_runs - 1u];
                                        for (uint32_t d = anc.d_begin; d < anc.d_end; ++d) {
                                            if (!g_initialized) {
                                                run_dual_dense_block(d, g_lo, g_hi, sb, w, true);
                                                g_initialized = true;
                                            } else {
                                                run_dual_dense_block(d, y_lo, y_hi, sb, w, true);
                                                xor_dual_into_g(w);
                                            }
                                        }
                                    }
                                    // 3) Non-qualifying tail runs: direct ifft_gf32(..., sh ^ anchor_shift).
                                    for (uint32_t r = 0u; r < compact_epoch_plan.num_runs; ++r) {
                                        const EpochRun& run = compact_epoch_plan.runs[r];
                                        if (run.qualifies) {
                                            continue;
                                        }
                                        for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                                            if (!g_initialized) {
                                                run_dual_dense_block(d, g_lo, g_hi, sb, w, false);
                                                g_initialized = true;
                                            } else {
                                                run_dual_dense_block(d, y_lo, y_hi, sb, w, false);
                                                xor_dual_into_g(w);
                                            }
                                        }
                                    }
                                    // 4) Block 0 survivors shifted into anchor_ep basis.
                                    if (num_sys > 0u) {
                                        if (!g_initialized) {
                                            run_dual_block0(g_lo, g_hi, sb, w);
                                            g_initialized = true;
                                        } else {
                                            run_dual_block0(y_lo, y_hi, sb, w);
                                            xor_dual_into_g(w);
                                        }
                                    }
                                } else {
                                    if (num_sys > 0u) {
                                        run_dual_block0(g_lo, g_hi, sb, w);
                                        g_initialized = true;
                                    }
                                }

                                // Rebind upper-plane output row tables {lo+w, hi+w} whenever w changes!
                                if (need_4plane_out_ptrs && w != bound_out_w) {
                                    for (uint32_t a = 0u; a < e0; ++a) {
                                        out_ptrs[2][a] = out_ptrs[0][a] + w;
                                        out_ptrs[3][a] = out_ptrs[1][a] + w;
                                    }
                                    bound_out_w = w;
                                }

                                // Evaluate accumulated polynomial at Block-0 L_0 shifted by anchor_shift!
                                if (use_fft_targets) {
                                    if (anchor_shift == 0u) {
                                        ctx.kt->fft_targets_gf16(
                                            make_slab2(g_lo, g_hi, dual_stride),
                                            make_const_slab2(g_lo, g_hi, dual_stride),
                                            log_t, uint16_t{0u}, ctx.L0, e0,
                                            make_plane_rows2(out_ptrs[0], out_ptrs[1]), 0u, two_w);
                                    } else {
                                        ctx.kt->fft_targets_gf32(
                                            make_slab4(g_lo, g_hi, g_lo + w, g_hi + w, dual_stride),
                                            make_const_slab4(g_lo, g_hi, g_lo + w, g_hi + w,
                                                             dual_stride),
                                            log_t, anchor_shift, ctx.L0, e0,
                                            make_plane_rows4(out_ptrs[0], out_ptrs[1],
                                                             out_ptrs[2], out_ptrs[3]),
                                            0u, w);
                                    }
                                } else {
                                    if (anchor_shift == 0u) {
                                        ctx.kt->fft_gf16(make_slab2(g_lo, g_hi, dual_stride),
                                                         log_t, uint16_t{0u}, 0u, two_w);
                                    } else {
                                        ctx.kt->fft_gf32(
                                            make_slab4(g_lo, g_hi, g_lo + w, g_hi + w, dual_stride),
                                            log_t, anchor_shift, 0u, w);
                                    }
                                }

                                // Fused C1 Direct-Wire Cauchy accumulation into evaluated L_0 tile!
                                if (k_s > 0u) {
                                    if (ctx.direct_wire) {
                                        for (uint32_t j = 0u; j < k_s; ++j) {
                                            const uint32_t slot = ctx.sel_slots[ctx.sparse_indices[j]];
                                            const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
                                            const size_t rlen = ctx.rep_wire_lens[slot];
                                            const size_t doff = static_cast<size_t>(j) * w_slab;
                                            for (uint32_t q = 0u; q < 4u; ++q) {
                                                copy_wire_plane_slice(sp_planes[q] + doff, rptr,
                                                                      rlen, L, q, sb, w);
                                            }
                                        }
                                    } else {
                                        for (uint32_t j = 0u; j < k_s; ++j) {
                                            const uint32_t slot = ctx.sel_slots[ctx.sparse_indices[j]];
                                            const size_t soff =
                                                static_cast<size_t>(slot) * row_stride + sb;
                                            const size_t doff = static_cast<size_t>(j) * w_slab;
                                            for (uint32_t q = 0u; q < 4u; ++q) {
                                                std::memcpy(sp_planes[q] + doff,
                                                            ctx.st->rep_plane[q] + soff, w);
                                            }
                                        }
                                    }
                                    ctx.kt->matmul_gf32(
                                        make_plane_rows4(out_ptrs[0], out_ptrs[1],
                                                         out_ptrs[2], out_ptrs[3]),
                                        e0,
                                        make_const_plane_rows4(sp_src_ptrs[0], sp_src_ptrs[1],
                                                               sp_src_ptrs[2], sp_src_ptrs[3]),
                                        k_s, c1_mat, 0u, w, /*accumulate=*/true);
                                }

                                if (ctx.direct_wire) {
                                    for (uint32_t a = 0u; a < e0; ++a) {
                                        const uint32_t l = ctx.L0[a];
                                        const uint32_t src_row = use_fft_targets ? a : l;
                                        const size_t soff = static_cast<size_t>(src_row) * dual_stride;
                                        const uint8_t* const s4[4] = {
                                            out_lo + soff, out_hi + soff,
                                            out_lo + soff + w, out_hi + soff + w,
                                        };
                                        store_scale_wire_gf32(*ctx.kt, ctx.out_src_ptrs[l], S, L,
                                                              s4, sb, w, post_scale[a]);
                                    }
                                } else {
                                    for (uint32_t a = 0u; a < e0; ++a) {
                                        const uint32_t l = ctx.L0[a];
                                        const uint32_t src_row = use_fft_targets ? a : l;
                                        const size_t soff = static_cast<size_t>(src_row) * dual_stride;
                                        const size_t doff = static_cast<size_t>(l) * row_stride + sb;
                                        uint8_t* const d4[4] = {
                                            ctx.st->src_plane[0] + doff,
                                            ctx.st->src_plane[1] + doff,
                                            ctx.st->src_plane[2] + doff,
                                            ctx.st->src_plane[3] + doff,
                                        };
                                        const uint8_t* const s4[4] = {
                                            out_lo + soff, out_hi + soff,
                                            out_lo + soff + w, out_hi + soff + w,
                                        };
                                        ctx.kt->scale_gf32(d4, s4, post_scale[a], w);
                                    }
                                }
                            }
                            return;
                        }
                    }

                    uint8_t* local_g[4] = {nullptr, nullptr, nullptr, nullptr};
                    uint8_t* local_y[4] = {nullptr, nullptr, nullptr, nullptr};
                    uint8_t** local_out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    uint8_t* local_sp[4] = {nullptr, nullptr, nullptr, nullptr};
                    const uint8_t** local_sp_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    const uint32_t p0 = g * static_cast<uint32_t>(kPlanesPerGrp);
                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                        local_g[p0 + q] = wbase + q * one_plane_compact;
                        if (need_y) {
                            local_y[p0 + q] = wbase + (kPlanesPerGrp + q) * one_plane_compact;
                        }
                    }
                    if (need_out_ptrs) {
                        uint8_t** const pbase = ptr_pool + worker_id * worker_out_ptrs_elems;
                        uint8_t* const* const out_base_slab = use_fft_targets ? local_y : local_g;
                        for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                            uint8_t** const qptrs = pbase + q * static_cast<size_t>(e0);
                            local_out_ptrs[p0 + q] = qptrs;
                            uint8_t* const oplane = out_base_slab[p0 + q];
                            for (uint32_t a = 0u; a < e0; ++a) {
                                const uint32_t row = use_fft_targets ? a : ctx.L0[a];
                                qptrs[a] = oplane + static_cast<size_t>(row) * w_slab;
                            }
                        }
                    }
                    if (k_s > 0u) {
                        uint8_t* const sp_base = sp_pool + worker_id * worker_sp_slab_bytes;
                        const uint8_t** const sp_pbase =
                            sp_ptr_pool + worker_id * worker_sp_ptrs_elems;
                        for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                            local_sp[p0 + q] = sp_base + q * one_sp_plane_bytes;
                            const uint8_t** const sptrs = sp_pbase + q * static_cast<size_t>(k_s);
                            local_sp_ptrs[p0 + q] = sptrs;
                            for (uint32_t j = 0u; j < k_s; ++j) {
                                sptrs[j] = local_sp[p0 + q] + static_cast<size_t>(j) * w_slab;
                            }
                        }
                    }

                    for (size_t sb = b0; sb < b1; sb += w_slab) {
                        const size_t w = std::min<size_t>(w_slab, b1 - sb);
                        bool g_initialized = false;

                        if (num_sys > 0u) {
                            if constexpr (kDualGf16) {
                                uint8_t* const g_lo = local_g[0];
                                uint8_t* const g_hi = local_g[1];
                                if (ctx.direct_wire) {
                                    for (uint32_t i = 0u; i < num_sys; ++i) {
                                        const uint32_t m = ctx.S0[i];
                                        const size_t roff = static_cast<size_t>(m) * w_slab;
                                        load_scale_dual_wire_gf16(*ctx.kt, g_lo + roff, g_hi + roff,
                                                                  ctx.src_wire_ptrs[m], S, L, sb, w,
                                                                  sys_scale[i]);
                                    }
                                } else {
                                    for (uint32_t i = 0u; i < num_sys; ++i) {
                                        const uint32_t m = ctx.S0[i];
                                        const size_t roff = static_cast<size_t>(m) * w_slab;
                                        load_scale_dual_staged_gf16(*ctx.kt, g_lo + roff, g_hi + roff,
                                                                    ctx.st->src_plane, m, row_stride,
                                                                    L, sb, w, sys_scale[i]);
                                    }
                                }
                            } else if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < num_sys; ++i) {
                                    const uint32_t m = ctx.S0[i];
                                    const size_t roff = static_cast<size_t>(m) * w_slab;
                                    if constexpr (Traits::kTier == Tier::Tier8) {
                                        load_scale_wire_gf8(*ctx.kt, local_g[g] + roff,
                                                            ctx.src_wire_ptrs[m], S, L, g, sb, w,
                                                            sys_scale[i]);
                                    } else {
                                        uint8_t* const d4[4] = {
                                            local_g[0] + roff, local_g[1] + roff,
                                            local_g[2] + roff, local_g[3] + roff,
                                        };
                                        load_scale_wire_gf32(*ctx.kt, d4, ctx.src_wire_ptrs[m],
                                                             S, L, sb, w, sys_scale[i]);
                                    }
                                }
                            } else {
                                for (uint32_t i = 0u; i < num_sys; ++i) {
                                    const uint32_t m = ctx.S0[i];
                                    Traits::scale_row_strided(*ctx.kt, local_g, m, w_slab, 0u,
                                                              ctx.st->src_plane, m, row_stride, sb,
                                                              g, sys_scale[i], w);
                                }
                            }

                            if (block0_full_ifft) {
                                for (uint32_t a = 0u; a < e0; ++a) {
                                    Traits::zero_row(local_g, ctx.L0[a], w_slab, g, 0u, w);
                                }
                                for (uint32_t r = K; r < T; ++r) {
                                    Traits::zero_row(local_g, r, w_slab, g, 0u, w);
                                }
                                Traits::ifft(*ctx.kt, local_g, w_slab, g, log_t, Elem{0u}, 0u, w);
                            } else {
                                Traits::ifft_pruned(*ctx.kt, local_g, w_slab, g, log_t,
                                                    Elem{0u}, K, ctx.st->src_present, 0u, w);
                            }
                            Traits::deriv_novel(*ctx.kt, local_g, w_slab, g, T, 0u, w);
                            g_initialized = true;
                        }

                        for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                            const BlockRange db = ctx.dense_blocks[d];
                            const uint8_t* const mptr = dense_masks + static_cast<size_t>(d) * T;
                            uint8_t* const* const target = g_initialized ? local_y : local_g;

                            if constexpr (kDualGf16) {
                                uint8_t* const t_lo = target[0];
                                uint8_t* const t_hi = target[1];
                                if (ctx.direct_wire) {
                                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                        const uint32_t off = ctx.sel_coords[i] & mask_t;
                                        const uint32_t slot = ctx.sel_slots[i];
                                        const size_t roff = static_cast<size_t>(off) * w_slab;
                                        load_scale_dual_wire_gf16(*ctx.kt, t_lo + roff, t_hi + roff,
                                                                  ctx.rep_wire_ptrs[slot],
                                                                  ctx.rep_wire_lens[slot], L, sb, w,
                                                                  dense_rep_scale[i]);
                                    }
                                } else {
                                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                        const uint32_t off = ctx.sel_coords[i] & mask_t;
                                        const size_t roff = static_cast<size_t>(off) * w_slab;
                                        load_scale_dual_staged_gf16(*ctx.kt, t_lo + roff, t_hi + roff,
                                                                    ctx.st->rep_plane,
                                                                    ctx.sel_slots[i], row_stride, L,
                                                                    sb, w, dense_rep_scale[i]);
                                    }
                                }
                            } else if (ctx.direct_wire) {
                                for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                    const uint32_t off = ctx.sel_coords[i] & mask_t;
                                    const uint32_t slot = ctx.sel_slots[i];
                                    const size_t roff = static_cast<size_t>(off) * w_slab;
                                    if constexpr (Traits::kTier == Tier::Tier8) {
                                        load_scale_wire_gf8(*ctx.kt, target[g] + roff,
                                                            ctx.rep_wire_ptrs[slot],
                                                            ctx.rep_wire_lens[slot], L, g, sb, w,
                                                            dense_rep_scale[i]);
                                    } else {
                                        uint8_t* const d4[4] = {
                                            target[0] + roff, target[1] + roff,
                                            target[2] + roff, target[3] + roff,
                                        };
                                        load_scale_wire_gf32(*ctx.kt, d4, ctx.rep_wire_ptrs[slot],
                                                             ctx.rep_wire_lens[slot], L, sb, w,
                                                             dense_rep_scale[i]);
                                    }
                                }
                            } else {
                                for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                    const uint32_t off = ctx.sel_coords[i] & mask_t;
                                    Traits::scale_row_strided(*ctx.kt, target, off, w_slab, 0u,
                                                              ctx.st->rep_plane, ctx.sel_slots[i],
                                                              row_stride, sb, g, dense_rep_scale[i],
                                                              w);
                                }
                            }

                            // Occupancy-gated full fused IFFT when active density >= 25%!
                            if (db.count * 4u >= T) {
                                if (db.count < T) {
                                    for (uint32_t r = 0u; r < T; ++r) {
                                        if (mptr[r] == 0u) {
                                            Traits::zero_row(target, r, w_slab, g, 0u, w);
                                        }
                                    }
                                }
                                Traits::ifft(*ctx.kt, target, w_slab, g, log_t,
                                             dense_shifts[d], 0u, w);
                            } else {
                                Traits::ifft_pruned(*ctx.kt, target, w_slab, g, log_t,
                                                    dense_shifts[d], dense_valid_counts[d],
                                                    mptr, 0u, w);
                            }

                            if (g_initialized) {
                                if (w == w_slab) {
                                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                                        ctx.kt->xor_buf(local_g[p0 + q], local_y[p0 + q],
                                                        one_plane_compact);
                                    }
                                } else {
                                    for (uint32_t r = 0u; r < T; ++r) {
                                        Traits::xor_row(*ctx.kt, local_g, r, local_y, r,
                                                        w_slab, g, 0u, w);
                                    }
                                }
                            }
                            g_initialized = true;
                        }

                        // Output evaluation + optional fused C1 direct-wire matmul + FUSED post_scale!
                        uint8_t* const* const out_src_slab = use_fft_targets ? local_y : local_g;
                        if (use_fft_targets) {
                            Traits::fft_targets(*ctx.kt, local_g, local_g, w_slab, g, log_t,
                                                Elem{0u}, ctx.L0, e0, local_out_ptrs, 0u, w);
                        } else {
                            Traits::fft(*ctx.kt, local_g, w_slab, g, log_t, Elem{0u}, 0u, w);
                        }

                        if (k_s > 0u) {
                            if constexpr (kDualGf16) {
                                uint8_t* const sp_lo = local_sp[0];
                                uint8_t* const sp_hi = local_sp[1];
                                if (ctx.direct_wire) {
                                    for (uint32_t j = 0u; j < k_s; ++j) {
                                        const uint32_t slot = ctx.sel_slots[ctx.sparse_indices[j]];
                                        const size_t doff = static_cast<size_t>(j) * w_slab;
                                        copy_dual_wire_gf16(sp_lo + doff, sp_hi + doff,
                                                            ctx.rep_wire_ptrs[slot],
                                                            ctx.rep_wire_lens[slot], L, sb, w);
                                    }
                                } else {
                                    for (uint32_t j = 0u; j < k_s; ++j) {
                                        const uint32_t slot = ctx.sel_slots[ctx.sparse_indices[j]];
                                        const size_t doff = static_cast<size_t>(j) * w_slab;
                                        copy_dual_staged_gf16(sp_lo + doff, sp_hi + doff,
                                                              ctx.st->rep_plane, slot, row_stride,
                                                              L, sb, w);
                                    }
                                }
                            } else if (ctx.direct_wire) {
                                for (uint32_t j = 0u; j < k_s; ++j) {
                                    const uint32_t slot = ctx.sel_slots[ctx.sparse_indices[j]];
                                    const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
                                    const size_t rlen = ctx.rep_wire_lens[slot];
                                    const size_t doff = static_cast<size_t>(j) * w_slab;
                                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                                        copy_wire_plane_slice(
                                            local_sp[p0 + q] + doff, rptr, rlen, L,
                                            p0 + static_cast<uint32_t>(q), sb, w);
                                    }
                                }
                            } else {
                                for (uint32_t j = 0u; j < k_s; ++j) {
                                    const uint32_t slot = ctx.sel_slots[ctx.sparse_indices[j]];
                                    const size_t soff = static_cast<size_t>(slot) * row_stride + sb;
                                    const size_t doff = static_cast<size_t>(j) * w_slab;
                                    for (size_t q = 0u; q < kPlanesPerGrp; ++q) {
                                        std::memcpy(local_sp[p0 + q] + doff,
                                                    ctx.st->rep_plane[p0 + q] + soff, w);
                                    }
                                }
                            }
                            Traits::matmul(*ctx.kt, local_out_ptrs, e0, local_sp_ptrs, k_s, c1_mat,
                                           g, 0u, w, /*accumulate=*/true);
                        }

                        if constexpr (kDualGf16) {
                            const uint8_t* const s_lo = out_src_slab[0];
                            const uint8_t* const s_hi = out_src_slab[1];
                            if (ctx.direct_wire) {
                                for (uint32_t a = 0u; a < e0; ++a) {
                                    const uint32_t l = ctx.L0[a];
                                    const uint32_t src_row = use_fft_targets ? a : l;
                                    const size_t soff = static_cast<size_t>(src_row) * w_slab;
                                    store_scale_dual_wire_gf16(*ctx.kt, ctx.out_src_ptrs[l], S, L,
                                                               s_lo + soff, s_hi + soff, sb, w,
                                                               post_scale[a]);
                                }
                            } else {
                                for (uint32_t a = 0u; a < e0; ++a) {
                                    const uint32_t l = ctx.L0[a];
                                    const uint32_t src_row = use_fft_targets ? a : l;
                                    const size_t soff = static_cast<size_t>(src_row) * w_slab;
                                    store_scale_dual_staged_gf16(*ctx.kt, ctx.st->src_plane, l,
                                                                 row_stride, L, s_lo + soff,
                                                                 s_hi + soff, sb, w, post_scale[a]);
                                }
                            }
                        } else if (ctx.direct_wire) {
                            for (uint32_t a = 0u; a < e0; ++a) {
                                const uint32_t l = ctx.L0[a];
                                const uint32_t src_row = use_fft_targets ? a : l;
                                const size_t soff = static_cast<size_t>(src_row) * w_slab;
                                if constexpr (Traits::kTier == Tier::Tier8) {
                                    store_scale_wire_gf8(*ctx.kt, ctx.out_src_ptrs[l], S, L, g, sb,
                                                         out_src_slab[g] + soff, w, post_scale[a]);
                                } else {
                                    const uint8_t* const s4[4] = {
                                        out_src_slab[0] + soff, out_src_slab[1] + soff,
                                        out_src_slab[2] + soff, out_src_slab[3] + soff,
                                    };
                                    store_scale_wire_gf32(*ctx.kt, ctx.out_src_ptrs[l], S, L,
                                                          s4, sb, w, post_scale[a]);
                                }
                            }
                        } else {
                            for (uint32_t a = 0u; a < e0; ++a) {
                                const uint32_t l = ctx.L0[a];
                                const uint32_t src_row = use_fft_targets ? a : l;
                                Traits::scale_row_strided(*ctx.kt, ctx.st->src_plane, l,
                                                          row_stride, sb, out_src_slab, src_row,
                                                          w_slab, 0u, g, post_scale[a], w);
                            }
                        }
                    }
                };

                if (dispatch_chunks <= 1u) {
                    for (uint32_t g = 0u; g < kEffGroups; ++g) {
                        run_compact_worker_range(0u, g, 0u, total_width);
                    }
                } else {
                    ctx.parallel_for.run(dispatch_chunks, [&](size_t chunk_begin,
                                                              size_t chunk_end) noexcept {
                        if (chunk_begin >= chunk_end) {
                            return;
                        }
                        const size_t q = total_tasks / dispatch_chunks;
                        const size_t r = total_tasks % dispatch_chunks;
                        const size_t task_begin = chunk_begin * q + std::min(chunk_begin, r);
                        const size_t task_end = chunk_end * q + std::min(chunk_end, r);
                        for (size_t task = task_begin; task < task_end; ++task) {
                            const uint32_t g = static_cast<uint32_t>(task / num_slabs);
                            const size_t s = task % num_slabs;
                            size_t b0 = 0u;
                            size_t b1 = 0u;
                            compute_slab_bounds(total_width, num_slabs, s, b0, b1);
                            if (b0 < b1) {
                                run_compact_worker_range(chunk_begin, g, b0, b1);
                            }
                        }
                    });
                }
                detail::fountain_diag_inc(detail::kDiagRegbCompact);
                detail::fountain_diag_inc(use_fft_targets ? detail::kDiagRegbFftTargets
                                                          : detail::kDiagRegbFullFft);
                if (ctx.direct_wire) {
                    ctx.direct_outputs_written = true;
                }
                return Status::Ok;
            }
        }
    }

    // Standard full-stride path (Hybrid B+C, Pure C, > 16 dense blocks, multi-block wave, or T == 1):
    // Materialize borrowed wire inputs into staged src_plane / rep_plane before running full-stride.
    detail::fountain_diag_inc(detail::kDiagRegbFullStride);
    if (has_poly_term && log_t > 0u) {
        detail::fountain_diag_inc(use_fft_targets_regb ? detail::kDiagRegbFftTargets
                                                       : detail::kDiagRegbFullFft);
    }
    materialize_borrowed_planes(ctx);
    // Allocate two reusable 4-plane T-row slabs (g_slab, y_slab) and G_out_ptrs.
    uint8_t* g_slab[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* y_slab[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!alloc_4plane_slab(*ctx.scratch, T, row_stride, g_slab) ||
        !alloc_4plane_slab(*ctx.scratch, T, row_stride, y_slab)) {
        return Status::WorkspaceTooSmall;
    }

    // Output row pointers into src_plane[L_0] (unused lost slots).
    uint8_t** G_out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t q = 0u; q < 4u; ++q) {
        G_out_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
        if (!G_out_ptrs[q]) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t a = 0u; a < e0; ++a) {
            G_out_ptrs[q][a] =
                ctx.st->src_plane[q] + static_cast<size_t>(ctx.L0[a]) * row_stride;
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: Block 0 + Dense Repair Blocks -> g_slab -> output-pruned FFT_0 onto L_0
    // ------------------------------------------------------------------------
    if (has_poly_term) {
        Workspace::Scope poly_scope(*ctx.scratch);

        // Prebuild read-only dense block metadata (masks, shifts, max_off+1).
        uint8_t* dense_masks = nullptr;
        uint32_t* dense_valid_counts = nullptr;
        Elem* dense_shifts = nullptr;
        if (ctx.num_dense_blocks > 0u) {
            dense_valid_counts = ctx.scratch->alloc<uint32_t>(ctx.num_dense_blocks);
            dense_shifts = ctx.scratch->alloc<Elem>(ctx.num_dense_blocks);
            // Note: allocate T bytes per dense block only if <= 16 dense blocks and scratch has room.
            const size_t mask_bytes = static_cast<size_t>(ctx.num_dense_blocks) * T;
            if (ctx.num_dense_blocks <= 16u &&
                mask_bytes <= (size_t{1u} << 20u) &&
                mask_bytes + size_t{4096u} <= ctx.scratch->remaining()) {
                dense_masks = ctx.scratch->alloc_zeroed<uint8_t>(mask_bytes);
            }
            if (!dense_valid_counts || !dense_shifts) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                const BlockRange db = ctx.dense_blocks[d];
                dense_shifts[d] = Traits::omega(db.blk << log_t);
                const uint32_t max_off = ctx.sel_coords[db.start_idx + db.count - 1u] & mask_t;
                dense_valid_counts[d] = max_off + 1u;
                if (dense_masks != nullptr) {
                    uint8_t* const mptr = dense_masks + static_cast<size_t>(d) * T;
                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                        mptr[ctx.sel_coords[i] & mask_t] = 1u;
                    }
                }
            }
        }

        // Single shared active mask buffer if there were > 16 dense blocks (processed block-by-block).
        uint8_t* single_blk_mask = nullptr;
        if (ctx.num_dense_blocks > 0u && dense_masks == nullptr) {
            single_blk_mask = ctx.scratch->alloc<uint8_t>(T);
            if (!single_blk_mask) {
                return Status::WorkspaceTooSmall;
            }
        }

        const size_t one_slab_bytes = static_cast<size_t>(T) * row_stride * 4u;
        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
        constexpr uint32_t kGroups = Traits::kPlaneGroups;
        const uint64_t est_work = mul_sat_u64(
            mul_sat_u64(static_cast<uint64_t>(static_cast<size_t>(num_sys > 0u ? 1u : 0u) +
                                              ctx.num_dense_blocks),
                        static_cast<uint64_t>(T)),
            mul_sat_u64(static_cast<uint64_t>(simd_bytes),
                        mul_sat_u64(4ull, static_cast<uint64_t>(std::max<uint32_t>(1u, log_t)))));
        const uint32_t eff_block_threads =
            effective_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/false);
        const uint32_t target_slabs =
            (eff_block_threads > 1u) ? std::max<uint32_t>(1u, eff_block_threads / kGroups) : 1u;
        const size_t num_slabs = compute_slab_count(simd_bytes, min_slab, target_slabs);
        const size_t num_group_slabs = static_cast<size_t>(kGroups) * num_slabs;

        EpochPlan full_epoch_plan = epoch_plan;
        AdditiveRebasePlan full_chain_plans[kMaxEpochRuns]{};
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (full_epoch_plan.active && full_epoch_plan.num_qual_non_anchor > 0u) {
                size_t plans_need = 0u;
                bool ok = mul_checked(static_cast<size_t>(full_epoch_plan.num_qual_non_anchor),
                                      additive_rebase_plan_bytes(T), plans_need) &&
                          plans_need + size_t{4096u} <= ctx.scratch->remaining();
                if (ok) {
                    for (uint32_t q = 0u; q < full_epoch_plan.num_qual_non_anchor; ++q) {
                        const uint32_t cur_ep =
                            full_epoch_plan.runs[full_epoch_plan.qual_non_anchor_runs[q]].epoch;
                        const uint32_t next_ep =
                            (q + 1u < full_epoch_plan.num_qual_non_anchor)
                                ? full_epoch_plan
                                      .runs[full_epoch_plan.qual_non_anchor_runs[q + 1u]]
                                      .epoch
                                : full_epoch_plan.anchor_ep;
                        if (!build_additive_rebase_plan(log_t, cur_ep ^ next_ep,
                                                        full_chain_plans[q], *ctx.scratch)) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) {
                    demote_non_anchor_rebases(full_epoch_plan);
                }
            }
        }
        const Elem anchor_shift_elem = static_cast<Elem>(full_epoch_plan.anchor_shift_omega);

        // Decide whether to parallelize across dense blocks as well (small S, multiple dense blocks).
        // Capped by Exp 6 coset-block CCD limit (eff_block_threads <= 32T) and gated to <= 1
        // qualifying epoch run (no multi-epoch chained rebase).
        const bool can_par_blocks =
            eff_block_threads > 1u &&
            num_group_slabs < eff_block_threads &&
            ctx.num_dense_blocks >= 2u &&
            dense_masks != nullptr &&
            k_s == 0u &&
            full_epoch_plan.num_qual_non_anchor == 0u &&
            ctx.scratch->remaining() >= one_slab_bytes + size_t{4096u};

        auto run_block0_slice = [&](uint8_t* const target_slab[4],
                                    uint32_t g,
                                    size_t b0,
                                    size_t b1) noexcept {
            for (uint32_t i = 0u; i < num_sys; ++i) {
                const uint32_t m = ctx.S0[i];
                Traits::scale_row(*ctx.kt, target_slab, m, ctx.st->src_plane, m,
                                  row_stride, g, sys_scale[i], b0, b1);
            }
            if (log_t > 0u) {
                if (num_sys * 4u >= T) {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        Traits::zero_row(target_slab, ctx.L0[a], row_stride, g, b0, b1);
                    }
                    for (uint32_t r = K; r < T; ++r) {
                        Traits::zero_row(target_slab, r, row_stride, g, b0, b1);
                    }
                    Traits::ifft(*ctx.kt, target_slab, row_stride, g, log_t, anchor_shift_elem,
                                 b0, b1);
                } else {
                    Traits::ifft_pruned(*ctx.kt, target_slab, row_stride, g, log_t,
                                        anchor_shift_elem, K, ctx.st->src_present, b0, b1);
                }
            }
            Traits::deriv_novel(*ctx.kt, target_slab, row_stride, g, T, b0, b1);
        };

        auto run_dense_block_slice = [&](uint32_t d,
                                         const uint8_t* blk_mask,
                                         uint8_t* const target_slab[4],
                                         uint32_t g,
                                         size_t b0,
                                         size_t b1,
                                         bool run_local_gf16) noexcept {
            const BlockRange db = ctx.dense_blocks[d];
            for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                const uint32_t off = ctx.sel_coords[i] & mask_t;
                Traits::scale_row(*ctx.kt, target_slab, off, ctx.st->rep_plane,
                                  ctx.sel_slots[i], row_stride, g, dense_rep_scale[i], b0, b1);
            }
            if (log_t > 0u) {
                const Elem eff_shift =
                    run_local_gf16
                        ? static_cast<Elem>(dense_shifts[d] & 0xFFFFu)
                        : static_cast<Elem>(dense_shifts[d] ^ anchor_shift_elem);
                if (db.count * 4u >= T) {
                    if (db.count < T) {
                        for (uint32_t r = 0u; r < T; ++r) {
                            if (blk_mask[r] == 0u) {
                                Traits::zero_row(target_slab, r, row_stride, g, b0, b1);
                            }
                        }
                    }
                    Traits::ifft(*ctx.kt, target_slab, row_stride, g, log_t, eff_shift, b0, b1);
                } else {
                    Traits::ifft_pruned(*ctx.kt, target_slab, row_stride, g, log_t,
                                        eff_shift, dense_valid_counts[d], blk_mask, b0, b1);
                }
            }
        };

        auto eval_poly_to_G_slice = [&](uint32_t g, size_t b0, size_t b1) noexcept {
            if (use_fft_targets_regb || log_t == 0u) {
                Traits::fft_targets(*ctx.kt, g_slab, g_slab, row_stride, g, log_t,
                                    anchor_shift_elem, ctx.L0, e0, G_out_ptrs, b0, b1);
            } else {
                Traits::fft(*ctx.kt, g_slab, row_stride, g, log_t, anchor_shift_elem, b0, b1);
                for (uint32_t a = 0u; a < e0; ++a) {
                    const uint32_t l = ctx.L0[a];
                    Traits::copy_row(ctx.st->src_plane, l, g_slab, l, row_stride, g, b0, b1);
                }
            }
        };

        if (can_par_blocks) {
            // Parallelize across (dense_block, plane_group, byte_slab) when S is small.
            // Every block directly transforms into anchor_ep's basis (auto-GF16 for anchor_ep!).
            if (num_sys > 0u) {
                dispatch_plane_slabs<Traits>(
                    ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                        run_block0_slice(g_slab, g, b0, b1);
                    });
            } else {
                dispatch_plane_slabs<Traits>(
                    ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                        for (uint32_t r = 0u; r < T; ++r) {
                            Traits::zero_row(g_slab, r, row_stride, g, b0, b1);
                        }
                    });
            }

            const size_t extra_possible = (ctx.scratch->remaining() - size_t{4096u}) / one_slab_bytes;
            const uint32_t wave_cap = static_cast<uint32_t>(std::min<size_t>(
                ctx.num_dense_blocks,
                std::min<size_t>(static_cast<size_t>(eff_block_threads),
                                 1u + extra_possible)));

            // wave_slabs[0] reuses y_slab; wave_slabs[1..wave_cap-1] carved transiently.
            uint8_t* (*wave_slabs)[4] = ctx.scratch->alloc<uint8_t*[4]>(wave_cap);
            if (!wave_slabs) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                wave_slabs[0][q] = y_slab[q];
            }
            uint32_t actual_wave = 1u;
            for (uint32_t w = 1u; w < wave_cap; ++w) {
                if (!alloc_4plane_slab(*ctx.scratch, T, row_stride, wave_slabs[w])) {
                    break;
                }
                ++actual_wave;
            }

            for (uint32_t d0 = 0u; d0 < ctx.num_dense_blocks; d0 += actual_wave) {
                const uint32_t cur_w =
                    std::min<uint32_t>(actual_wave, ctx.num_dense_blocks - d0);
                const size_t total_wave_tasks = static_cast<size_t>(cur_w) * num_group_slabs;
                const size_t wave_chunks =
                    std::min<size_t>(total_wave_tasks, static_cast<size_t>(eff_block_threads));
                ctx.parallel_for.run(wave_chunks, [&](size_t chunk_begin, size_t chunk_end) noexcept {
                    const size_t q = total_wave_tasks / wave_chunks;
                    const size_t r = total_wave_tasks % wave_chunks;
                    const size_t tb = chunk_begin * q + std::min(chunk_begin, r);
                    const size_t te = chunk_end * q + std::min(chunk_end, r);
                    for (size_t task = tb; task < te; ++task) {
                        const uint32_t wi = static_cast<uint32_t>(task / num_group_slabs);
                        const size_t gs = task % num_group_slabs;
                        const uint32_t g = static_cast<uint32_t>(gs / num_slabs);
                        const size_t s = gs % num_slabs;
                        size_t b0 = 0u;
                        size_t b1 = 0u;
                        compute_slab_bounds(simd_bytes, num_slabs, s, b0, b1);
                        if (b0 < b1) {
                            const uint32_t d = d0 + wi;
                            run_dense_block_slice(d, dense_masks + static_cast<size_t>(d) * T,
                                                  wave_slabs[wi], g, b0, b1, false);
                        }
                    }
                });

                dispatch_plane_slabs<Traits>(
                    ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                        for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                            for (uint32_t r = 0u; r < T; ++r) {
                                Traits::xor_row(*ctx.kt, g_slab, r, wave_slabs[wi], r,
                                                row_stride, g, b0, b1);
                            }
                        }
                    });
            }

            dispatch_plane_slabs<Traits>(
                ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                    eval_poly_to_G_slice(g, b0, b1);
                });
        } else if (dense_masks != nullptr || ctx.num_dense_blocks == 0u) {
            // Fused L1/L2 cache-resident pipeline: Block 0 + all dense blocks + FFT_0 in ONE parallel dispatch!
            dispatch_plane_slabs<Traits>(
                ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                    if constexpr (Traits::kTier == Tier::Tier32) {
                        if (full_epoch_plan.active && full_epoch_plan.num_qual_non_anchor > 0u) {
                            bool g_init = false;
                            for (uint32_t q = 0u; q < full_epoch_plan.num_qual_non_anchor; ++q) {
                                const EpochRun& run =
                                    full_epoch_plan
                                        .runs[full_epoch_plan.qual_non_anchor_runs[q]];
                                for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                                    const uint8_t* const mptr =
                                        dense_masks + static_cast<size_t>(d) * T;
                                    if (!g_init) {
                                        run_dense_block_slice(d, mptr, g_slab, g, b0, b1, true);
                                        g_init = true;
                                    } else {
                                        run_dense_block_slice(d, mptr, y_slab, g, b0, b1, true);
                                        for (uint32_t r = 0u; r < T; ++r) {
                                            Traits::xor_row(*ctx.kt, g_slab, r, y_slab, r,
                                                            row_stride, g, b0, b1);
                                        }
                                    }
                                }
                                apply_additive_rebase_4plane(*ctx.kt, full_chain_plans[q], g_slab,
                                                             row_stride, b0, b1);
                            }
                            if (full_epoch_plan.has_anchor_run) {
                                const EpochRun& anc =
                                    full_epoch_plan.runs[full_epoch_plan.num_runs - 1u];
                                for (uint32_t d = anc.d_begin; d < anc.d_end; ++d) {
                                    const uint8_t* const mptr =
                                        dense_masks + static_cast<size_t>(d) * T;
                                    if (!g_init) {
                                        run_dense_block_slice(d, mptr, g_slab, g, b0, b1, true);
                                        g_init = true;
                                    } else {
                                        run_dense_block_slice(d, mptr, y_slab, g, b0, b1, true);
                                        for (uint32_t r = 0u; r < T; ++r) {
                                            Traits::xor_row(*ctx.kt, g_slab, r, y_slab, r,
                                                            row_stride, g, b0, b1);
                                        }
                                    }
                                }
                            }
                            for (uint32_t r = 0u; r < full_epoch_plan.num_runs; ++r) {
                                const EpochRun& run = full_epoch_plan.runs[r];
                                if (run.qualifies) {
                                    continue;
                                }
                                for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                                    const uint8_t* const mptr =
                                        dense_masks + static_cast<size_t>(d) * T;
                                    if (!g_init) {
                                        run_dense_block_slice(d, mptr, g_slab, g, b0, b1, false);
                                        g_init = true;
                                    } else {
                                        run_dense_block_slice(d, mptr, y_slab, g, b0, b1, false);
                                        for (uint32_t r2 = 0u; r2 < T; ++r2) {
                                            Traits::xor_row(*ctx.kt, g_slab, r2, y_slab, r2,
                                                            row_stride, g, b0, b1);
                                        }
                                    }
                                }
                            }
                            if (num_sys > 0u) {
                                if (!g_init) {
                                    run_block0_slice(g_slab, g, b0, b1);
                                    g_init = true;
                                } else {
                                    run_block0_slice(y_slab, g, b0, b1);
                                    for (uint32_t r = 0u; r < T; ++r) {
                                        Traits::xor_row(*ctx.kt, g_slab, r, y_slab, r,
                                                        row_stride, g, b0, b1);
                                    }
                                }
                            }
                            eval_poly_to_G_slice(g, b0, b1);
                            return;
                        }
                    }
                    bool g_initialized = false;
                    if (num_sys > 0u) {
                        run_block0_slice(g_slab, g, b0, b1);
                        g_initialized = true;
                    }
                    for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                        const uint8_t* const mptr = dense_masks + static_cast<size_t>(d) * T;
                        if (!g_initialized) {
                            run_dense_block_slice(d, mptr, g_slab, g, b0, b1, false);
                            g_initialized = true;
                        } else {
                            run_dense_block_slice(d, mptr, y_slab, g, b0, b1, false);
                            for (uint32_t r = 0u; r < T; ++r) {
                                Traits::xor_row(*ctx.kt, g_slab, r, y_slab, r,
                                                row_stride, g, b0, b1);
                            }
                        }
                    }
                    eval_poly_to_G_slice(g, b0, b1);
                });
        } else {
            // Many dense blocks (> 16): stream masks one block at a time without inflating RAM.
            auto stream_dense_block = [&](uint32_t d, bool& g_init, bool run_local_gf16) noexcept {
                const BlockRange db = ctx.dense_blocks[d];
                std::memset(single_blk_mask, 0, T);
                for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                    single_blk_mask[ctx.sel_coords[i] & mask_t] = 1u;
                }
                const bool write_direct = !g_init;
                dispatch_plane_slabs<Traits>(
                    ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                        if (write_direct) {
                            run_dense_block_slice(d, single_blk_mask, g_slab, g, b0, b1,
                                                  run_local_gf16);
                        } else {
                            run_dense_block_slice(d, single_blk_mask, y_slab, g, b0, b1,
                                                  run_local_gf16);
                            for (uint32_t r = 0u; r < T; ++r) {
                                Traits::xor_row(*ctx.kt, g_slab, r, y_slab, r,
                                                row_stride, g, b0, b1);
                            }
                        }
                    });
                g_init = true;
            };

            bool g_initialized = false;
            if constexpr (Traits::kTier == Tier::Tier32) {
                if (full_epoch_plan.active && full_epoch_plan.num_qual_non_anchor > 0u) {
                    for (uint32_t q = 0u; q < full_epoch_plan.num_qual_non_anchor; ++q) {
                        const EpochRun& run =
                            full_epoch_plan.runs[full_epoch_plan.qual_non_anchor_runs[q]];
                        for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                            stream_dense_block(d, g_initialized, true);
                        }
                        dispatch_plane_slabs<Traits>(
                            ctx, est_work, [&](uint32_t /*g*/, size_t b0, size_t b1) noexcept {
                                apply_additive_rebase_4plane(*ctx.kt, full_chain_plans[q], g_slab,
                                                             row_stride, b0, b1);
                            });
                    }
                    if (full_epoch_plan.has_anchor_run) {
                        const EpochRun& anc =
                            full_epoch_plan.runs[full_epoch_plan.num_runs - 1u];
                        for (uint32_t d = anc.d_begin; d < anc.d_end; ++d) {
                            stream_dense_block(d, g_initialized, true);
                        }
                    }
                    for (uint32_t r = 0u; r < full_epoch_plan.num_runs; ++r) {
                        const EpochRun& run = full_epoch_plan.runs[r];
                        if (run.qualifies) {
                            continue;
                        }
                        for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                            stream_dense_block(d, g_initialized, false);
                        }
                    }
                    dispatch_plane_slabs<Traits>(
                        ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                            if (num_sys > 0u) {
                                if (!g_initialized) {
                                    run_block0_slice(g_slab, g, b0, b1);
                                } else {
                                    run_block0_slice(y_slab, g, b0, b1);
                                    for (uint32_t r = 0u; r < T; ++r) {
                                        Traits::xor_row(*ctx.kt, g_slab, r, y_slab, r,
                                                        row_stride, g, b0, b1);
                                    }
                                }
                            }
                            eval_poly_to_G_slice(g, b0, b1);
                        });
                } else {
                    if (num_sys > 0u) {
                        dispatch_plane_slabs<Traits>(
                            ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                                run_block0_slice(g_slab, g, b0, b1);
                            });
                        g_initialized = true;
                    }
                    for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                        stream_dense_block(d, g_initialized, false);
                    }
                    dispatch_plane_slabs<Traits>(
                        ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                            eval_poly_to_G_slice(g, b0, b1);
                        });
                }
            } else {
                if (num_sys > 0u) {
                    dispatch_plane_slabs<Traits>(
                        ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                            run_block0_slice(g_slab, g, b0, b1);
                        });
                    g_initialized = true;
                }
                for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                    stream_dense_block(d, g_initialized, false);
                }
                dispatch_plane_slabs<Traits>(
                    ctx, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                        eval_poly_to_G_slice(g, b0, b1);
                    });
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 3: Regime C Sparse Finisher (k_s > 0)
    //   Accumulates sum_{r in R_sparse} w_r / (omega_l ^ omega_r) into G_out_ptrs.
    // ------------------------------------------------------------------------
    bool fused_pure_sparse_post = false;
    if (k_s > 0u) {
        Workspace::Scope sparse_scope(*ctx.scratch);

        if (std::min<uint32_t>(k_s, e0) <= ctx.cfg->sparse_direct_max_count) {
            // Sub-case C1: Direct tiled Cauchy matmul into G_out_ptrs.
            Elem* const dst_omega = ctx.scratch->alloc<Elem>(e0);
            Elem* const sp_omega = ctx.scratch->alloc<Elem>(k_s);
            const uint8_t** sp_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            if (!dst_omega || !sp_omega) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                sp_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(k_s);
                if (!sp_ptrs[q]) {
                    return Status::WorkspaceTooSmall;
                }
                for (uint32_t j = 0u; j < k_s; ++j) {
                    const uint32_t b = ctx.sparse_indices[j];
                    sp_ptrs[q][j] =
                        ctx.st->rep_plane[q] + static_cast<size_t>(ctx.sel_slots[b]) * row_stride;
                }
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                dst_omega[a] = Traits::omega(ctx.L0[a]);
            }
            for (uint32_t j = 0u; j < k_s; ++j) {
                sp_omega[j] = Traits::omega(ctx.sel_coords[ctx.sparse_indices[j]]);
            }

            const Status st = run_tiled_cauchy_matmul<Traits>(
                ctx, G_out_ptrs, dst_omega, nullptr, e0,
                sp_ptrs, sp_omega, sparse_rep_scale, k_s, has_poly_term);
            if (!is_ok(st)) {
                return st;
            }
        } else {
            // Sub-case C2: Frequency-Cached Binary Subproduct-Tree Payload Merge (O(k_s log^2 k_s))
            //   1. Build read-only scalar tree A_sp(x) + cached FFT frequency vectors.
            //   2. Evaluate inv_Asp_at_L0[a] = 1 / A_sp(omega_{l_a}).
            //   3. Pre-scale sparse repairs w_j into y_slab[0..k_s-1].
            //   4. Parallel merge_sparse_payload_slab -> N_sp in g_slab[0..k_s-1], zero [k_s..T).
            //   5. Output-pruned fft_targets(N_sp) onto L_0, scale by 1/A_sp(omega_l), XOR into G_out.
            uint32_t* const sp_coords = ctx.scratch->alloc<uint32_t>(k_s);
            Elem* const Asp_at_L0 = ctx.scratch->alloc<Elem>(e0);
            Elem* const inv_Asp_at_L0 = ctx.scratch->alloc<Elem>(e0);
            if (!sp_coords || !Asp_at_L0 || !inv_Asp_at_L0) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t j = 0u; j < k_s; ++j) {
                sp_coords[j] = ctx.sel_coords[ctx.sparse_indices[j]];
            }

            poly::SparsePayloadTree<Elem> sp_tree{};
            bool built_sp = false;
            if (want_reuse_r_tree && reused_r_tree.valid()) {
                built_sp = Traits::build_sparse_payload_tree_from_tree(reused_r_tree, sp_tree,
                                                                       *ctx.scratch);
            }
            if (!built_sp &&
                !Traits::build_sparse_payload_tree(sp_coords, k_s, sp_tree, *ctx.scratch)) {
                return Status::WorkspaceTooSmall;
            }

            // Evaluate A_sp(omega_l) for all l in L_0 (skipped when pure Regime C2 fuses
            // 1/A_sp(omega_l) * R(omega_l)/L'(omega_l) == 1/L'(omega_l) directly into Step 4!).
            const bool fuse_pure_c2 = (!has_poly_term && ctx.num_dense_blocks == 0u);
            if (!fuse_pure_c2) {
                if (ctx.num_dense_blocks == 0u) {
                    // Pure Regime C with Block-0 survivors: A_sp(x) == R(x) -> A_sp(omega_l) == R_sys[l].
                    for (uint32_t a = 0u; a < e0; ++a) {
                        Asp_at_L0[a] = loc.R_sys[ctx.L0[a]];
                    }
                } else {
                    Workspace::Scope eval_scope(*ctx.scratch);
                    if (e0 * 8u < T) {
                        Elem* const L_omega = ctx.scratch->alloc<Elem>(e0);
                        if (!L_omega) {
                            return Status::WorkspaceTooSmall;
                        }
                        for (uint32_t a = 0u; a < e0; ++a) {
                            L_omega[a] = Traits::omega(ctx.L0[a]);
                        }
                        if (!Traits::eval_multipoint(sp_tree.A_sp_poly(), sp_tree.A_sp_len(),
                                                     L_omega, e0, Asp_at_L0, *ctx.scratch)) {
                            return Status::WorkspaceTooSmall;
                        }
                    } else {
                        Elem* const eval_buf = ctx.scratch->alloc<Elem>(T);
                        if (!eval_buf) {
                            return Status::WorkspaceTooSmall;
                        }
                        Traits::fold_poly_to_coset(sp_tree.A_sp_poly(), sp_tree.A_sp_len(),
                                                   log_t, Elem{0u}, eval_buf);
                        Traits::lch_fft_scalar(eval_buf, T, Elem{0u});
                        for (uint32_t a = 0u; a < e0; ++a) {
                            Asp_at_L0[a] = eval_buf[ctx.L0[a]];
                        }
                    }
                }
                Traits::batch_inv(Asp_at_L0, inv_Asp_at_L0, e0);
            } else {
                fused_pure_sparse_post = true;
            }

            // Prepare weighted_rows pointers pointing into y_slab[0..k_s-1] and
            // (if has_poly_term) N_eval output pointers pointing into y_slab[0..e0-1].
            const uint8_t** weighted_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t** N_eval_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (uint32_t q = 0u; q < 4u; ++q) {
                weighted_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(k_s);
                if (!weighted_ptrs[q]) {
                    return Status::WorkspaceTooSmall;
                }
                for (uint32_t j = 0u; j < k_s; ++j) {
                    weighted_ptrs[q][j] = y_slab[q] + static_cast<size_t>(j) * row_stride;
                }
                if (has_poly_term) {
                    N_eval_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
                    if (!N_eval_ptrs[q]) {
                        return Status::WorkspaceTooSmall;
                    }
                    for (uint32_t a = 0u; a < e0; ++a) {
                        N_eval_ptrs[q][a] = y_slab[q] + static_cast<size_t>(a) * row_stride;
                    }
                } else {
                    N_eval_ptrs[q] = G_out_ptrs[q];
                }
            }

            // Determine parallel (plane_group, byte_slab) decomposition that fits cleanly
            // inside ctx.scratch->remaining() with zero heap allocations!
            constexpr uint32_t kGroups = Traits::kPlaneGroups;
            const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
            const uint64_t log_ks = std::max<uint32_t>(1u, ceil_log2(k_s));
            const uint64_t est_work = mul_sat_u64(
                mul_sat_u64(static_cast<uint64_t>(k_s), static_cast<uint64_t>(simd_bytes)),
                mul_sat_u64(4ull, log_ks * log_ks));
            const uint32_t eff_sparse_threads =
                effective_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/true);
            const bool want_par = (eff_sparse_threads > 1u);

            size_t num_slabs = 1u;
            bool par_groups = want_par;
            if (want_par) {
                const uint32_t target_slabs =
                    std::max<uint32_t>(1u, eff_sparse_threads / kGroups);
                num_slabs = compute_slab_count(simd_bytes, min_slab, target_slabs);
            }

            // Verify per-task 256 B column-tiled scratch + task_ok flags fit cleanly (checked
            // arithmetic, no wrap). By the reset() min_scratch invariant (reserving serial 1T
            // worst-case tiled C2 merge + retained SubproductTree scratch), this reduction loop
            // is guaranteed to succeed down to (par_groups = false, num_slabs = 1) for any valid
            // reset()-sized workspace.
            auto check_merge_fit = [&](size_t slabs, bool parallel_groups, size_t& out_per_task) noexcept -> bool {
                const size_t max_w = max_slab_width(simd_bytes, slabs);
                const size_t tiled_w = std::min<size_t>(max_w, kSparseMergeMaxTileBytes);
                const size_t raw_scratch =
                    poly::sparse_payload_merge_scratch_bytes(Traits::kTier, k_s, tiled_w);
                if (is_saturated_size(raw_scratch) ||
                    raw_scratch > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                    return false;
                }
                out_per_task = std::max<size_t>(
                    kWorkspaceAlignment, align_up(raw_scratch, kWorkspaceAlignment));
                const size_t active_tasks =
                    (parallel_groups ? static_cast<size_t>(kGroups) : 1u) * slabs;
                size_t pool_bytes = 0u;
                size_t total_req = 0u;
                if (!mul_checked(active_tasks, out_per_task, pool_bytes) ||
                    !aligned_add_checked(total_req, pool_bytes) ||
                    !aligned_add_checked(total_req, active_tasks) ||
                    !aligned_add_checked(total_req, kWorkspaceAlignment)) {
                    return false;
                }
                return total_req <= ctx.scratch->remaining();
            };

            size_t per_task_scratch = 0u;
            while (num_slabs > 1u && !check_merge_fit(num_slabs, par_groups, per_task_scratch)) {
                num_slabs >>= 1u;
            }
            if (par_groups && !check_merge_fit(num_slabs, true, per_task_scratch)) {
                par_groups = false;
                num_slabs = 1u;
            }
            if (!check_merge_fit(num_slabs, par_groups, per_task_scratch)) {
                return Status::WorkspaceTooSmall;
            }

            const size_t active_tasks =
                (par_groups ? static_cast<size_t>(kGroups) : 1u) * num_slabs;
            uint8_t* const merge_pool = static_cast<uint8_t*>(
                ctx.scratch->alloc_bytes(active_tasks * per_task_scratch, kWorkspaceAlignment));
            if (!merge_pool) {
                return Status::WorkspaceTooSmall;
            }

            auto run_sparse_slice = [&](uint32_t g, size_t b0, size_t b1,
                                        uint8_t* task_buf, size_t task_bytes) noexcept -> bool {
                Workspace local_ws = Workspace::from_external(task_buf, task_bytes);
                for (size_t sb = b0; sb < b1;) {
                    const size_t se = sb + std::min<size_t>(b1 - sb, kSparseMergeMaxTileBytes);

                    // 1. Pre-scale sparse repair payloads into y_slab[0..k_s-1].
                    for (uint32_t j = 0u; j < k_s; ++j) {
                        const uint32_t b = ctx.sparse_indices[j];
                        Traits::scale_row(*ctx.kt, y_slab, j, ctx.st->rep_plane,
                                          ctx.sel_slots[b], row_stride, g, sparse_rep_scale[j],
                                          sb, se);
                    }

                    // 2. Frequency-cached O(k_s log^2 k_s) payload subproduct merge -> g_slab[0..k_s-1].
                    {
                        Workspace::Scope tile_scope(local_ws);
                        if (!Traits::merge_sparse_slab(*ctx.kt, sp_tree, weighted_ptrs, g_slab,
                                                       row_stride, g, sb, se, local_ws)) {
                            return false;
                        }
                    }

                    // 3. Zero-pad high novel-basis coefficients [k_s .. T) of N_sp in g_slab.
                    for (uint32_t r = k_s; r < T; ++r) {
                        Traits::zero_row(g_slab, r, row_stride, g, sb, se);
                    }

                    // 4. Evaluate N_sp at L_0 via output-pruned FFT_0 (in-place work = g_slab).
                    Traits::fft_targets(*ctx.kt, g_slab, g_slab, row_stride, g, log_t,
                                        Elem{0u}, ctx.L0, e0, N_eval_ptrs, sb, se);

                    // 5. Divide by A_sp(omega_l) and accumulate into G_out_ptrs (src_plane[L_0]).
                    if (has_poly_term) {
                        for (uint32_t a = 0u; a < e0; ++a) {
                            Traits::mul_add_row(*ctx.kt, ctx.st->src_plane, ctx.L0[a],
                                                y_slab, a, row_stride, g, inv_Asp_at_L0[a],
                                                sb, se);
                        }
                    } else if (!fuse_pure_c2) {
                        for (uint32_t a = 0u; a < e0; ++a) {
                            Traits::scale_row(*ctx.kt, ctx.st->src_plane, ctx.L0[a],
                                              ctx.st->src_plane, ctx.L0[a], row_stride, g,
                                              inv_Asp_at_L0[a], sb, se);
                        }
                    }

                    sb = se;
                }
                return true;
            };

            bool ok = true;
            if (!par_groups || active_tasks <= 1u) {
                for (uint32_t g = 0u; g < kGroups; ++g) {
                    if (!run_sparse_slice(g, 0u, simd_bytes, merge_pool, per_task_scratch)) {
                        ok = false;
                        break;
                    }
                }
            } else {
                uint8_t* const task_ok = ctx.scratch->alloc<uint8_t>(active_tasks);
                if (!task_ok) {
                    return Status::WorkspaceTooSmall;
                }
                std::memset(task_ok, 1, active_tasks);
                const size_t merge_chunks =
                    std::min<size_t>(active_tasks, static_cast<size_t>(eff_sparse_threads));
                ctx.parallel_for.run(merge_chunks, [&](size_t chunk_begin, size_t chunk_end) noexcept {
                    const size_t q = active_tasks / merge_chunks;
                    const size_t r = active_tasks % merge_chunks;
                    const size_t tb = chunk_begin * q + std::min(chunk_begin, r);
                    const size_t te = chunk_end * q + std::min(chunk_end, r);
                    for (size_t task = tb; task < te; ++task) {
                        const uint32_t g = static_cast<uint32_t>(task / num_slabs);
                        const size_t s = task % num_slabs;
                        size_t b0 = 0u;
                        size_t b1 = 0u;
                        compute_slab_bounds(simd_bytes, num_slabs, s, b0, b1);
                        if (b0 < b1) {
                            if (!run_sparse_slice(g, b0, b1,
                                                  merge_pool + task * per_task_scratch,
                                                  per_task_scratch)) {
                                task_ok[task] = 0u;
                            }
                        }
                    }
                });
                for (size_t task = 0u; task < active_tasks; ++task) {
                    if (task_ok[task] == 0u) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                return Status::WorkspaceTooSmall;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 4: Final Post-Scale on L_0:
    //   Normal: P(omega_l) = (R(omega_l) / L'(omega_l)) * G[l]
    //   Fused pure Regime C2 (A_sp == R, no Block-0/dense): P(omega_l) = N_sp(omega_l) / L'(omega_l)
    // ------------------------------------------------------------------------
    const Elem* const final_scale = fused_pure_sparse_post ? inv_L_deriv : post_scale;
    const uint64_t post_work = mul_sat_u64(
        mul_sat_u64(static_cast<uint64_t>(e0), static_cast<uint64_t>(simd_bytes)),
        4ull);
    dispatch_plane_slabs<Traits>(
        ctx, post_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
            for (uint32_t a = 0u; a < e0; ++a) {
                const uint32_t l = ctx.L0[a];
                Traits::scale_row(*ctx.kt, ctx.st->src_plane, l, ctx.st->src_plane, l,
                                  row_stride, g, final_scale[a], b0, b1);
            }
        });

    return Status::Ok;
}

template <typename Traits>
[[nodiscard]] Status dispatch_tier_decode(DecodeContext& ctx,
                                          FountainDecodeRegime regime,
                                          bool complete_block_fastpath) noexcept {
    switch (regime) {
        case FountainDecodeRegime::RegimeA_Direct:
            return decode_regime_a_direct<Traits>(ctx);
        case FountainDecodeRegime::RegimeA_Residual:
            return decode_regime_a_residual<Traits>(ctx);
        case FountainDecodeRegime::RegimeB_Dense:
        case FountainDecodeRegime::RegimeC_Sparse:
        case FountainDecodeRegime::RegimeBC_Hybrid:
            return decode_regime_bc<Traits>(ctx, complete_block_fastpath);
        case FountainDecodeRegime::None:
        case FountainDecodeRegime::ZeroLoss:
            return Status::Ok;
    }
    return Status::InternalError;
}

[[nodiscard]] Status run_fountain_decode_impl(detail::FountainDecoderState* state,
                                              const FountainConfig& config,
                                              uint32_t received_source_count,
                                              uint32_t received_repair_count,
                                              uint8_t* const* out_src_ptrs,
                                              ParallelForFn parallel_for,
                                              Workspace& scratch_ws,
                                              const BorrowedWireInputs* borrowed,
                                              Tier& out_active_tier,
                                              FountainDecodeStats& out_stats) noexcept {
    const uint32_t K = state->k;
    const uint32_t T = state->domain_t;
    const uint32_t log_t = state->log_t;
    const size_t S = state->packet_bytes;
    const size_t row_stride = state->row_stride;
    const uint32_t e0 = K - received_source_count;

    // Validate output buffers for all lost source packets up front.
    for (uint32_t i = 0u; i < K; ++i) {
        if (state->src_present[i] == 0u && out_src_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
    }

    auto compute_copy_threads = [&](uint64_t total_bytes) noexcept -> uint32_t {
        if (!parallel_for.enabled() ||
            total_bytes < static_cast<uint64_t>(config.parallel_min_work_bytes)) {
            return 1u;
        }
        const uint32_t avail = std::min<uint32_t>(parallel_for.num_threads, kMaxThreadsBudget);
        if (config.max_parallel_threads > 0u) {
            return std::min<uint32_t>(avail, config.max_parallel_threads);
        }
        const uint64_t min_par_fp =
            static_cast<uint64_t>(thresholds::kCcdThresholds.min_bytes_for_parallel);
        const uint64_t eff_fp =
            (static_cast<uint64_t>(config.parallel_min_work_bytes) < min_par_fp)
                ? std::max<uint64_t>(total_bytes, min_par_fp)
                : total_bytes;
        return thresholds::ccd_thread_cap(eff_fp, avail, true);
    };

    // Pack all K packets from staged src_plane into out_src_ptrs (skipping nullptr survivors).
    auto pack_outputs = [&]() noexcept {
        const uint64_t total_pack_bytes =
            mul_sat_u64(static_cast<uint64_t>(K), static_cast<uint64_t>(S));
        const uint32_t pack_threads = compute_copy_threads(total_pack_bytes);
        auto pack_range = [&](size_t begin, size_t end) noexcept {
            for (size_t idx = begin; idx < end; ++idx) {
                uint8_t* const dst = out_src_ptrs[idx];
                if (dst == nullptr) {
                    continue;
                }
                const size_t row_off = idx * row_stride;
                fountain_pack_from_planes(state->src_plane[0] + row_off,
                                          state->src_plane[1] + row_off,
                                          state->src_plane[2] + row_off,
                                          state->src_plane[3] + row_off,
                                          S, S, dst);
            }
        };
        if (pack_threads > 1u && K > 1u) {
            const size_t chunks =
                std::min<size_t>(static_cast<size_t>(K), static_cast<size_t>(pack_threads));
            parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t q = static_cast<size_t>(K) / chunks;
                const size_t r = static_cast<size_t>(K) % chunks;
                pack_range(cb * q + std::min(cb, r), ce * q + std::min(ce, r));
            });
        } else {
            pack_range(0u, static_cast<size_t>(K));
        }
    };

    // Pack ONLY the e_0 reconstructed lost packets from staged src_plane into out_src_ptrs[L_0].
    auto pack_lost_outputs = [&](const uint32_t* l0_arr, uint32_t l0_count) noexcept {
        if (l0_count == 0u) {
            return;
        }
        const uint64_t total_pack_bytes =
            mul_sat_u64(static_cast<uint64_t>(l0_count), static_cast<uint64_t>(S));
        const uint32_t pack_threads = compute_copy_threads(total_pack_bytes);
        auto pack_range = [&](size_t begin, size_t end) noexcept {
            for (size_t i = begin; i < end; ++i) {
                const uint32_t l = l0_arr[i];
                uint8_t* const dst = out_src_ptrs[l];
                const size_t row_off = static_cast<size_t>(l) * row_stride;
                fountain_pack_from_planes(state->src_plane[0] + row_off,
                                          state->src_plane[1] + row_off,
                                          state->src_plane[2] + row_off,
                                          state->src_plane[3] + row_off,
                                          S, S, dst);
            }
        };
        if (pack_threads > 1u && l0_count > 1u) {
            const size_t chunks =
                std::min<size_t>(static_cast<size_t>(l0_count), static_cast<size_t>(pack_threads));
            parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t q = static_cast<size_t>(l0_count) / chunks;
                const size_t r = static_cast<size_t>(l0_count) % chunks;
                pack_range(cb * q + std::min(cb, r), ce * q + std::min(ce, r));
            });
        } else {
            pack_range(0u, static_cast<size_t>(l0_count));
        }
    };

    // Copy ONLY surviving systematic packets directly from borrowed wire pointers (skipping nullptr or ==).
    // Uses an O(s0_count) uintptr_t bounding-box disjointness check:
    //   - Disjoint input/output ranges (standard case): zero-overhead parallel std::memcpy.
    //   - Overlapping ranges (e.g. cross-survivor permutation out={B,A} or partial self-overlap):
    //     two-pass staging through state->src_plane (100% corruption-free and race-free!).
    auto copy_borrowed_survivors = [&](const uint32_t* s0_arr, uint32_t s0_count) noexcept {
        if (borrowed == nullptr || s0_count == 0u) {
            return;
        }
        std::uintptr_t in_lo = std::numeric_limits<std::uintptr_t>::max();
        std::uintptr_t in_hi = 0u;
        std::uintptr_t out_lo = std::numeric_limits<std::uintptr_t>::max();
        std::uintptr_t out_hi = 0u;
        uint32_t need_copy = 0u;
        for (uint32_t i = 0u; i < s0_count; ++i) {
            const uint32_t m = (s0_arr != nullptr) ? s0_arr[i] : i;
            uint8_t* const dst = out_src_ptrs[m];
            const uint8_t* const src = borrowed->src_ptrs[m];
            if (dst == nullptr || dst == src) {
                continue;
            }
            ++need_copy;
            const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src);
            const std::uintptr_t se =
                (sa <= std::numeric_limits<std::uintptr_t>::max() - S)
                    ? (sa + S)
                    : std::numeric_limits<std::uintptr_t>::max();
            const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst);
            const std::uintptr_t de =
                (da <= std::numeric_limits<std::uintptr_t>::max() - S)
                    ? (da + S)
                    : std::numeric_limits<std::uintptr_t>::max();
            if (sa < in_lo) in_lo = sa;
            if (se > in_hi) in_hi = se;
            if (da < out_lo) out_lo = da;
            if (de > out_hi) out_hi = de;
        }
        if (need_copy == 0u) {
            return;
        }

        const uint64_t total_copy_bytes =
            mul_sat_u64(static_cast<uint64_t>(need_copy), static_cast<uint64_t>(S));
        const uint32_t copy_threads = compute_copy_threads(total_copy_bytes);
        const bool boxes_overlap = (out_lo < in_hi) && (in_lo < out_hi);

        if (!boxes_overlap) {
            auto copy_range = [&](size_t begin, size_t end) noexcept {
                for (size_t i = begin; i < end; ++i) {
                    const uint32_t m = (s0_arr != nullptr) ? s0_arr[i] : static_cast<uint32_t>(i);
                    uint8_t* const dst = out_src_ptrs[m];
                    const uint8_t* const src = borrowed->src_ptrs[m];
                    if (dst != nullptr && dst != src) {
                        std::memcpy(dst, src, S);
                    }
                }
            };
            if (copy_threads > 1u && s0_count > 1u) {
                const size_t chunks = std::min<size_t>(
                    static_cast<size_t>(s0_count), static_cast<size_t>(copy_threads));
                parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                    const size_t q = static_cast<size_t>(s0_count) / chunks;
                    const size_t r = static_cast<size_t>(s0_count) % chunks;
                    copy_range(cb * q + std::min(cb, r), ce * q + std::min(ce, r));
                });
            } else {
                copy_range(0u, static_cast<size_t>(s0_count));
            }
            return;
        }

        // Two-pass overlap-safe staging via state->src_plane (already allocated, disjoint from caller):
        auto stage_range = [&](size_t begin, size_t end) noexcept {
            for (size_t i = begin; i < end; ++i) {
                const uint32_t m = (s0_arr != nullptr) ? s0_arr[i] : static_cast<uint32_t>(i);
                uint8_t* const dst = out_src_ptrs[m];
                const uint8_t* const src = borrowed->src_ptrs[m];
                if (dst != nullptr && dst != src) {
                    const size_t roff = static_cast<size_t>(m) * row_stride;
                    fountain_unpack_to_planes(src, S, S,
                                              state->src_plane[0] + roff,
                                              state->src_plane[1] + roff,
                                              state->src_plane[2] + roff,
                                              state->src_plane[3] + roff,
                                              row_stride);
                }
            }
        };
        auto emit_range = [&](size_t begin, size_t end) noexcept {
            for (size_t i = begin; i < end; ++i) {
                const uint32_t m = (s0_arr != nullptr) ? s0_arr[i] : static_cast<uint32_t>(i);
                uint8_t* const dst = out_src_ptrs[m];
                const uint8_t* const src = borrowed->src_ptrs[m];
                if (dst != nullptr && dst != src) {
                    const size_t roff = static_cast<size_t>(m) * row_stride;
                    fountain_pack_from_planes(state->src_plane[0] + roff,
                                              state->src_plane[1] + roff,
                                              state->src_plane[2] + roff,
                                              state->src_plane[3] + roff,
                                              S, S, dst);
                }
            }
        };
        if (copy_threads > 1u && s0_count > 1u) {
            const size_t chunks = std::min<size_t>(
                static_cast<size_t>(s0_count), static_cast<size_t>(copy_threads));
            parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t q = static_cast<size_t>(s0_count) / chunks;
                const size_t r = static_cast<size_t>(s0_count) % chunks;
                stage_range(cb * q + std::min(cb, r), ce * q + std::min(ce, r));
            });
            parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t q = static_cast<size_t>(s0_count) / chunks;
                const size_t r = static_cast<size_t>(s0_count) % chunks;
                emit_range(cb * q + std::min(cb, r), ce * q + std::min(ce, r));
            });
        } else {
            stage_range(0u, static_cast<size_t>(s0_count));
            emit_range(0u, static_cast<size_t>(s0_count));
        }
    };

    // Zero-loss fastpath: e_0 == 0.
    if (e0 == 0u) {
        if (borrowed != nullptr) {
            copy_borrowed_survivors(nullptr, K);
        } else {
            pack_outputs();
        }
        const Tier base = FountainEncoder::base_tier_for_k(K);
        out_active_tier = base;
        out_stats = FountainDecodeStats{
            FountainDecodeRegime::ZeroLoss,
            base,
            K,
            T,
            0u,
            0u,
            0u,
            0u,
            K - 1u,
        };
        return Status::Ok;
    }

    Workspace::Scope decode_scope(scratch_ws);

    uint32_t* const L0 = scratch_ws.alloc<uint32_t>(e0);
    const uint32_t num_sys = received_source_count;
    uint32_t* const S0 = (num_sys > 0u) ? scratch_ws.alloc<uint32_t>(num_sys) : nullptr;
    RepairPair* const pairs = scratch_ws.alloc<RepairPair>(received_repair_count);
    uint32_t* const sel_coords = scratch_ws.alloc<uint32_t>(e0);
    uint32_t* const sel_slots = scratch_ws.alloc<uint32_t>(e0);
    if (!L0 || (num_sys > 0u && !S0) || !pairs || !sel_coords || !sel_slots) {
        return Status::WorkspaceTooSmall;
    }

    uint32_t l_idx = 0u;
    uint32_t s_idx = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (state->src_present[i] != 0u) {
            S0[s_idx++] = i;
        } else {
            L0[l_idx++] = i;
        }
    }

    for (uint32_t r = 0u; r < received_repair_count; ++r) {
        pairs[r] = RepairPair{state->rep_coord[r], r};
    }
    sort_repair_pairs(pairs, received_repair_count);

    for (uint32_t b = 0u; b < e0; ++b) {
        sel_coords[b] = pairs[b].coord;
        sel_slots[b] = pairs[b].slot;
    }

    const uint32_t max_coord = std::max<uint32_t>(T - 1u, sel_coords[e0 - 1u]);
    const Tier work_tier = tier_for_coord(max_coord);

    BlockRange* const all_blocks = scratch_ws.alloc<BlockRange>(e0);
    BlockRange* const dense_blocks = scratch_ws.alloc<BlockRange>(e0);
    uint32_t* const sparse_indices = scratch_ws.alloc<uint32_t>(e0);
    if (!all_blocks || !dense_blocks || !sparse_indices) {
        return Status::WorkspaceTooSmall;
    }

    uint32_t total_blocks = 0u;
    uint32_t num_dense_blocks = 0u;
    uint32_t k_s = 0u;

    uint32_t idx = 0u;
    while (idx < e0) {
        const uint32_t blk = sel_coords[idx] >> log_t;
        uint32_t end = idx + 1u;
        while (end < e0 && (sel_coords[end] >> log_t) == blk) {
            ++end;
        }
        all_blocks[total_blocks++] = BlockRange{blk, idx, end - idx};
        idx = end;
    }

    // Partition active repair blocks into dense (Regime B) vs sparse (Regime C).
    if (config.dense_block_min_packets > 0u) {
        const uint32_t tau_dense = config.dense_block_min_packets;
        for (uint32_t bi = 0u; bi < total_blocks; ++bi) {
            const BlockRange br = all_blocks[bi];
            if (br.count >= tau_dense) {
                dense_blocks[num_dense_blocks++] = br;
            } else {
                for (uint32_t b = br.start_idx; b < br.start_idx + br.count; ++b) {
                    sparse_indices[k_s++] = b;
                }
            }
        }
    } else if (e0 == K && K == T && total_blocks == 1u) {
        dense_blocks[num_dense_blocks++] = all_blocks[0];
    } else if (T <= 256u) {
        const uint32_t tau_small = std::max<uint32_t>(4u, log_t / 2u);
        for (uint32_t bi = 0u; bi < total_blocks; ++bi) {
            const BlockRange br = all_blocks[bi];
            if (br.count >= tau_small || br.count == T) {
                dense_blocks[num_dense_blocks++] = br;
            } else {
                for (uint32_t b = br.start_idx; b < br.start_idx + br.count; ++b) {
                    sparse_indices[k_s++] = b;
                }
            }
        }
    } else {
        Workspace::Scope part_scope(scratch_ws);
        BlockCostEntry* const bcosts = scratch_ws.alloc<BlockCostEntry>(total_blocks);
        uint8_t* const is_dense_blk = scratch_ws.alloc_zeroed<uint8_t>(total_blocks);
        if (!bcosts || !is_dense_blk) {
            const uint32_t fallback_tau = std::max<uint32_t>(8u, T >> 5u);
            for (uint32_t bi = 0u; bi < total_blocks; ++bi) {
                const BlockRange br = all_blocks[bi];
                if (br.count >= fallback_tau || br.count == T) {
                    dense_blocks[num_dense_blocks++] = br;
                } else {
                    for (uint32_t b = br.start_idx; b < br.start_idx + br.count; ++b) {
                        sparse_indices[k_s++] = b;
                    }
                }
            }
        } else {
            for (uint32_t bi = 0u; bi < total_blocks; ++bi) {
                const BlockRange br = all_blocks[bi];
                bcosts[bi] = BlockCostEntry{
                    estimate_dense_block_cost(br.blk, sel_coords, br.start_idx, br.count,
                                              log_t, work_tier),
                    br.count,
                    bi,
                };
            }
            sort_block_costs(bcosts, total_blocks, block_cost_ratio_less);

            const uint64_t p_planes = static_cast<uint64_t>(tier_planes(work_tier));
            const uint64_t fmul = tier_full_mul_weight(work_tier);
            const uint64_t first_dense_xor_save =
                (num_sys == 0u) ? (p_planes * static_cast<uint64_t>(T)) : 0ull;
            const uint64_t fin_base = estimate_c2_finish_base_cost(L0, e0, log_t, work_tier);
            const uint32_t tau_c1 = config.sparse_direct_max_count;

            auto eval_partition_cost = [&](uint32_t num_d,
                                           uint64_t raw_d_cost,
                                           uint32_t k_dense) noexcept -> uint64_t {
                const uint64_t eff_d =
                    (num_d > 0u && raw_d_cost >= first_dense_xor_save)
                        ? (raw_d_cost - first_dense_xor_save)
                        : raw_d_cost;
                const uint32_t k_sp = e0 - k_dense;
                const bool has_poly = (num_sys > 0u) || (num_d > 0u);

                uint64_t sp_cost = 0ull;
                if (k_sp > 0u) {
                    if (std::min<uint32_t>(k_sp, e0) <= tau_c1) {
                        sp_cost = (static_cast<uint64_t>(e0) * static_cast<uint64_t>(k_sp) *
                                   fmul * 3ull) /
                                  4ull;
                    } else {
                        const uint64_t k_pad_save = static_cast<uint64_t>(k_sp) * p_planes;
                        const uint64_t fin =
                            has_poly
                                ? ((fin_base > k_pad_save) ? (fin_base - k_pad_save) : 0ull)
                                : 0ull;
                        const uint64_t hyb_asp =
                            (num_d > 0u) ? (static_cast<uint64_t>(T) * p_planes) : 0ull;
                        sp_cost = estimate_c2_merge_cost(k_sp, work_tier) + fin + hyb_asp;
                    }
                }
                return eff_d + sp_cost;
            };

            uint64_t best_cost = std::numeric_limits<uint64_t>::max();
            uint32_t best_ratio_d = 0u;
            uint64_t pref_d = 0ull;
            uint32_t k_dense = 0u;
            for (uint32_t num_d = 0u; num_d <= total_blocks; ++num_d) {
                if (num_d > 0u) {
                    pref_d += bcosts[num_d - 1u].cost;
                    k_dense += bcosts[num_d - 1u].count;
                }
                const uint64_t tot = eval_partition_cost(num_d, pref_d, k_dense);
                if (tot < best_cost) {
                    best_cost = tot;
                    best_ratio_d = num_d;
                }
            }
            for (uint32_t j = 0u; j < best_ratio_d; ++j) {
                is_dense_blk[bcosts[j].blk_idx] = 1u;
            }

            if (e0 > tau_c1 && tau_c1 > 0u) {
                bool use_single_blk = false;
                uint32_t best_single_blk_idx = 0u;
                for (uint32_t i = 0u; i < total_blocks; ++i) {
                    if (e0 - bcosts[i].count <= tau_c1) {
                        const uint64_t tot =
                            eval_partition_cost(1u, bcosts[i].cost, bcosts[i].count);
                        if (tot < best_cost) {
                            best_cost = tot;
                            use_single_blk = true;
                            best_single_blk_idx = bcosts[i].blk_idx;
                        }
                    }
                }

                sort_block_costs(bcosts, total_blocks, block_cost_abs_less);
                bool use_abs_prefix = false;
                uint32_t best_abs_d = 0u;
                uint64_t abs_pref_d = 0ull;
                uint32_t abs_k_dense = 0u;
                for (uint32_t num_d = 1u; num_d <= total_blocks; ++num_d) {
                    abs_pref_d += bcosts[num_d - 1u].cost;
                    abs_k_dense += bcosts[num_d - 1u].count;
                    const uint64_t tot = eval_partition_cost(num_d, abs_pref_d, abs_k_dense);
                    if (tot < best_cost) {
                        best_cost = tot;
                        use_abs_prefix = true;
                        use_single_blk = false;
                        best_abs_d = num_d;
                    }
                }

                if (use_abs_prefix) {
                    std::memset(is_dense_blk, 0, total_blocks);
                    for (uint32_t j = 0u; j < best_abs_d; ++j) {
                        is_dense_blk[bcosts[j].blk_idx] = 1u;
                    }
                } else if (use_single_blk) {
                    std::memset(is_dense_blk, 0, total_blocks);
                    is_dense_blk[best_single_blk_idx] = 1u;
                }
            }

            for (uint32_t bi = 0u; bi < total_blocks; ++bi) {
                const BlockRange br = all_blocks[bi];
                if (is_dense_blk[bi] != 0u) {
                    dense_blocks[num_dense_blocks++] = br;
                } else {
                    for (uint32_t b = br.start_idx; b < br.start_idx + br.count; ++b) {
                        sparse_indices[k_s++] = b;
                    }
                }
            }
        }
    }

    const KernelTable& kt = get_kernels();

    const uint32_t eff_tau_direct =
        (config.direct_cauchy_max_erasures == FountainConfig::kAutoThreshold)
            ? thresholds::mode1_tau_direct(K, S, kt.isa)
            : config.direct_cauchy_max_erasures;
    const uint32_t eff_tau_residual =
        (config.residual_fastpath_max_erasures == FountainConfig::kAutoThreshold)
            ? thresholds::mode1_tau_residual(K, kt.isa)
            : config.residual_fastpath_max_erasures;

    FountainDecodeRegime regime = FountainDecodeRegime::RegimeB_Dense;
    bool complete_block_fastpath = false;
    const bool is_complete_single_block =
        (e0 == K && K == T && total_blocks == 1u && num_dense_blocks == 1u);

    if (e0 <= eff_tau_direct) {
        regime = FountainDecodeRegime::RegimeA_Direct;
    } else if (is_complete_single_block &&
               config.residual_fastpath_max_erasures == FountainConfig::kAutoThreshold) {
        regime = FountainDecodeRegime::RegimeB_Dense;
        complete_block_fastpath = true;
    } else if (eff_tau_residual > eff_tau_direct &&
               e0 <= eff_tau_residual &&
               total_blocks <= 2u) {
        regime = FountainDecodeRegime::RegimeA_Residual;
    } else {
        if (is_complete_single_block) {
            regime = FountainDecodeRegime::RegimeB_Dense;
            complete_block_fastpath = true;
        } else if (num_dense_blocks == 0u) {
            regime = FountainDecodeRegime::RegimeC_Sparse;
        } else if (k_s == 0u) {
            regime = FountainDecodeRegime::RegimeB_Dense;
        } else {
            regime = FountainDecodeRegime::RegimeBC_Hybrid;
        }
    }

    if (work_tier == Tier::Tier16) {
        (void)gf16_log_exp_tables();
    }

    DecodeContext ctx{};
    ctx.st = state;
    ctx.cfg = &config;
    ctx.kt = &kt;
    ctx.parallel_for = parallel_for;
    ctx.scratch = &scratch_ws;
    ctx.e0 = e0;
    ctx.num_sys = num_sys;
    ctx.L0 = L0;
    ctx.S0 = S0;
    ctx.sel_coords = sel_coords;
    ctx.sel_slots = sel_slots;
    ctx.all_blocks = all_blocks;
    ctx.total_blocks = total_blocks;
    ctx.dense_blocks = dense_blocks;
    ctx.num_dense_blocks = num_dense_blocks;
    ctx.sparse_indices = sparse_indices;
    ctx.k_s = k_s;
    if (borrowed != nullptr) {
        ctx.direct_wire = true;
        ctx.src_wire_ptrs = borrowed->src_ptrs;
        ctx.rep_wire_ptrs = borrowed->rep_ptrs;
        ctx.rep_wire_lens = borrowed->rep_lens;
        ctx.out_src_ptrs = out_src_ptrs;
    }

    Status st = Status::Ok;
    switch (work_tier) {
        case Tier::Tier8:
            st = dispatch_tier_decode<FieldTraits<Tier::Tier8>>(
                ctx, regime, complete_block_fastpath);
            break;
        case Tier::Tier16:
            st = dispatch_tier_decode<FieldTraits<Tier::Tier16>>(
                ctx, regime, complete_block_fastpath);
            break;
        case Tier::Tier32:
            st = dispatch_tier_decode<FieldTraits<Tier::Tier32>>(
                ctx, regime, complete_block_fastpath);
            break;
    }

    if (!is_ok(st)) {
        return st;
    }

    if (ctx.direct_outputs_written) {
        // Lost sources L_0 are already written directly into out_src_ptrs[L_0];
        // copy only the surviving sources S_0 directly from borrowed wire buffers!
        copy_borrowed_survivors(S0, num_sys);
    } else if (borrowed != nullptr) {
        // Borrowed staged fallback (RegC_Sparse, RegBC_Hybrid, odd-S RegA_Direct, full-stride RegB):
        // pack ONLY the e_0 reconstructed lost packets from src_plane and copy S_0 directly
        // (preserving dst == src in-place survivors and avoiding 4-plane gather of unchanged S_0!).
        pack_lost_outputs(L0, e0);
        copy_borrowed_survivors(S0, num_sys);
    } else {
        pack_outputs();
    }

    out_active_tier = work_tier;
    out_stats = FountainDecodeStats{
        regime,
        work_tier,
        K,
        T,
        e0,
        e0,
        (regime == FountainDecodeRegime::RegimeA_Direct ||
         regime == FountainDecodeRegime::RegimeA_Residual)
            ? 0u
            : num_dense_blocks,
        (regime == FountainDecodeRegime::RegimeA_Direct ||
         regime == FountainDecodeRegime::RegimeA_Residual)
            ? 0u
            : k_s,
        max_coord,
    };
    return Status::Ok;
}

}  // namespace

// ============================================================================
// FountainDecoder Lifecycle & Public API Implementation
// ============================================================================

FountainDecoder::FountainDecoder(FountainDecoder&& other) noexcept
    : state_(other.state_),
      k_(other.k_),
      domain_t_(other.domain_t_),
      packet_bytes_(other.packet_bytes_),
      received_source_count_(other.received_source_count_),
      received_repair_count_(other.received_repair_count_),
      active_tier_(other.active_tier_),
      config_(other.config_),
      stats_(other.stats_),
      planes_populated_(other.planes_populated_) {
    other.state_ = nullptr;
    other.k_ = 0u;
    other.domain_t_ = 0u;
    other.packet_bytes_ = 0u;
    other.received_source_count_ = 0u;
    other.received_repair_count_ = 0u;
    other.active_tier_ = Tier::Tier8;
    other.stats_ = FountainDecodeStats{};
    other.planes_populated_ = false;
}

FountainDecoder& FountainDecoder::operator=(FountainDecoder&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    state_ = other.state_;
    k_ = other.k_;
    domain_t_ = other.domain_t_;
    packet_bytes_ = other.packet_bytes_;
    received_source_count_ = other.received_source_count_;
    received_repair_count_ = other.received_repair_count_;
    active_tier_ = other.active_tier_;
    config_ = other.config_;
    stats_ = other.stats_;
    planes_populated_ = other.planes_populated_;

    other.state_ = nullptr;
    other.k_ = 0u;
    other.domain_t_ = 0u;
    other.packet_bytes_ = 0u;
    other.received_source_count_ = 0u;
    other.received_repair_count_ = 0u;
    other.active_tier_ = Tier::Tier8;
    other.stats_ = FountainDecodeStats{};
    other.planes_populated_ = false;
    return *this;
}

size_t FountainDecoder::required_workspace_bytes(uint32_t K,
                                                 size_t S,
                                                 const FountainConfig& cfg,
                                                 uint32_t max_threads) noexcept {
    if (K == 0u || K > kMaxK || S == 0u || !is_valid_config(cfg)) {
        return 0u;
    }

    const size_t row_stride = fountain_plane_row_stride(S);
    if (row_stride == 0u || FountainEncoder::max_repair_wire_bytes(S) == 0u) {
        return 0u;
    }
    size_t one_k_plane = 0u;
    if (!mul_checked(static_cast<size_t>(K), row_stride, one_k_plane)) {
        return 0u;
    }
    size_t eight_k_planes = 0u;
    if (!mul_checked(one_k_plane, size_t{8u}, eight_k_planes)) {
        return 0u;
    }

    const uint32_t hash_cap = repair_hash_capacity(K);
    size_t k_u8 = 0u, k_u32 = 0u, hash_bytes = 0u, hash_used_bytes = 0u;
    if (!mul_checked(static_cast<size_t>(K), sizeof(uint8_t), k_u8) ||
        !mul_checked(static_cast<size_t>(K), sizeof(uint32_t), k_u32) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint32_t), hash_bytes) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint8_t), hash_used_bytes)) {
        return 0u;
    }

    size_t total = 0u;
    if (!aligned_add_checked(total, sizeof(detail::FountainDecoderState)) ||
        !aligned_add_checked(total, eight_k_planes) ||  // src_plane[4] + rep_plane[4]
        !aligned_add_checked(total, k_u8) ||            // src_present
        !aligned_add_checked(total, k_u32) ||           // rep_packet_id
        !aligned_add_checked(total, k_u32) ||           // rep_coord
        !aligned_add_checked(total, k_u32) ||           // rep_heap
        !aligned_add_checked(total, hash_bytes) ||      // rep_hash_keys
        !aligned_add_checked(total, hash_used_bytes)) { // rep_hash_used
        return 0u;
    }

    const size_t scratch_bytes = compute_decode_scratch_bytes(K, S, cfg, max_threads);
    if (scratch_bytes == 0u ||
        !aligned_add_checked(total, scratch_bytes) ||
        !aligned_add_checked(total, size_t{2048u})) {
        return 0u;
    }
    return total;
}

Status FountainDecoder::reset(uint32_t K,
                              size_t S,
                              Workspace& ws,
                              const FountainConfig& cfg) noexcept {
    // Transactional reset: validate and allocate into local `st` first;
    // preserve any existing live decoder state & config on failure.
    if (K == 0u || K > kMaxK || S == 0u || !is_valid_config(cfg)) {
        return Status::InvalidArgument;
    }
    if (fountain_plane_row_stride(S) == 0u || FountainEncoder::max_repair_wire_bytes(S) == 0u) {
        return Status::InvalidSize;
    }

    const uint32_t T = next_pow2(K);
    if (T == 0u) {
        return Status::InvalidArgument;
    }
    const uint32_t log_t = (K <= 1u) ? 0u : ceil_log2(K);
    const size_t plane_bytes = quarter_plane_bytes(S);
    const size_t simd_bytes = align_up(plane_bytes, kSimdAlignment);
    const size_t row_stride = fountain_plane_row_stride(S);
    if (plane_bytes == 0u || simd_bytes == 0u || row_stride == 0u) {
        return Status::InvalidSize;
    }

    const size_t min_scratch = compute_decode_scratch_bytes(K, S, cfg, 1u);
    if (min_scratch == 0u) {
        return Status::InvalidSize;
    }
    size_t max_scratch = compute_decode_scratch_bytes(K, S, cfg, kMaxThreadsBudget);
    if (max_scratch == 0u) {
        // Optional multi-thread scratch overflowed (e.g. 32-bit size_t); fall back cleanly to 1T.
        max_scratch = min_scratch;
    }

    const Workspace::Mark start_mark = ws.mark();
    auto fail_rewind = [&](Status err) noexcept -> Status {
        ws.rewind(start_mark);
        return err;
    };

    auto* st = ws.alloc_zeroed<detail::FountainDecoderState>(1u);
    if (st == nullptr) {
        return fail_rewind(Status::WorkspaceTooSmall);
    }

    size_t one_k_plane = 0u;
    if (!mul_checked(static_cast<size_t>(K), row_stride, one_k_plane)) {
        return fail_rewind(Status::InvalidSize);
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        st->src_plane[q] = static_cast<uint8_t*>(ws.alloc_bytes(one_k_plane, kWorkspaceAlignment));
        st->rep_plane[q] = static_cast<uint8_t*>(ws.alloc_bytes(one_k_plane, kWorkspaceAlignment));
        if (!st->src_plane[q] || !st->rep_plane[q]) {
            return fail_rewind(Status::WorkspaceTooSmall);
        }
    }

    st->src_present = ws.alloc_zeroed<uint8_t>(K);
    st->rep_packet_id = ws.alloc<uint32_t>(K);
    st->rep_coord = ws.alloc<uint32_t>(K);
    st->rep_heap = ws.alloc<uint32_t>(K);
    const uint32_t hash_cap = repair_hash_capacity(K);
    st->rep_hash_keys = ws.alloc<uint32_t>(hash_cap);
    st->rep_hash_used = ws.alloc_zeroed<uint8_t>(hash_cap);
    if (!st->src_present || !st->rep_packet_id || !st->rep_coord || !st->rep_heap ||
        !st->rep_hash_keys || !st->rep_hash_used) {
        return fail_rewind(Status::WorkspaceTooSmall);
    }
    st->rep_hash_mask = hash_cap - 1u;
    st->rep_heap_built = false;

    // Carve decode scratch up to max_scratch (always at least min_scratch, which reserves
    // the conservative serial 1T worst-case C2 merge + retained-tree budget so any partition
    // chosen by decode() is feasible without re-partitioning).
    const size_t cur_used_aligned = align_up(ws.used(), kWorkspaceAlignment);
    if (cur_used_aligned < ws.used() || ws.capacity() <= cur_used_aligned) {
        return fail_rewind(Status::WorkspaceTooSmall);
    }
    const size_t real_rem = ws.capacity() - cur_used_aligned;
    if (real_rem < min_scratch) {
        return fail_rewind(Status::WorkspaceTooSmall);
    }
    const size_t carve_bytes = std::min(real_rem, max_scratch);
    st->scratch_buf = static_cast<uint8_t*>(ws.alloc_bytes(carve_bytes, kWorkspaceAlignment));
    if (st->scratch_buf == nullptr) {
        return fail_rewind(Status::WorkspaceTooSmall);
    }
    st->scratch_bytes = carve_bytes;

    st->k = K;
    st->domain_t = T;
    st->log_t = log_t;
    st->packet_bytes = S;
    st->plane_bytes = plane_bytes;
    st->simd_bytes = simd_bytes;
    st->row_stride = row_stride;
    st->planes_populated = true;

    // Commit atomically on success.
    const Tier base = FountainEncoder::base_tier_for_k(K);
    state_ = st;
    k_ = K;
    domain_t_ = T;
    packet_bytes_ = S;
    received_source_count_ = 0u;
    received_repair_count_ = 0u;
    active_tier_ = base;
    config_ = cfg;
    stats_ = FountainDecodeStats{};
    stats_.k = K;
    stats_.domain_t = T;
    stats_.active_tier = base;
    planes_populated_ = true;
    return Status::Ok;
}

Status FountainDecoder::add_packet(uint32_t packet_id,
                                   const uint8_t* data,
                                   size_t len) noexcept {
    if (state_ == nullptr || !state_->planes_populated || data == nullptr) {
        return Status::InvalidArgument;
    }

    const uint32_t K = state_->k;
    const uint32_t T = state_->domain_t;
    const size_t S = state_->packet_bytes;
    const size_t wire_aligned = align_up(S, size_t{4u});
    const size_t row_stride = state_->row_stride;

    // Source packet: packet_id in [0, K).
    if (packet_id < K) {
        if (len != S && len != wire_aligned) {
            return Status::InvalidSize;
        }
        if (state_->src_present[packet_id] != 0u) {
            return Status::DuplicatePacket;
        }
        const size_t row_off = static_cast<size_t>(packet_id) * row_stride;
        // Source payloads occupy exact bytes [0, S); zero-pad [S, row_stride).
        fountain_unpack_to_planes(data, S, S,
                                  state_->src_plane[0] + row_off,
                                  state_->src_plane[1] + row_off,
                                  state_->src_plane[2] + row_off,
                                  state_->src_plane[3] + row_off,
                                  row_stride);
        state_->src_present[packet_id] = 1u;
        ++received_source_count_;
        return Status::Ok;
    }

    // Repair packet: packet_id = K + repair_idx -> coord = T + repair_idx in [T, 2^32 - 1].
    const uint64_t coord64 = static_cast<uint64_t>(T) + static_cast<uint64_t>(packet_id - K);
    if (coord64 >= FountainEncoder::kMaxCoordCount) {
        return Status::CapacityExceeded;
    }
    const uint32_t coord = static_cast<uint32_t>(coord64);
    const Tier pkt_tier = FountainEncoder::packet_tier(K, packet_id);

    if (pkt_tier == Tier::Tier8) {
        if (len != S && len != wire_aligned) {
            return Status::InvalidSize;
        }
    } else {
        if (len != wire_aligned) {
            return Status::InvalidSize;
        }
    }

    // Check duplicate against accepted repair hash table (full 32-bit key space [0, 0xFFFFFFFF]).
    const uint32_t mask = state_->rep_hash_mask;
    uint32_t pos = hash_u32(packet_id) & mask;
    for (;;) {
        if (state_->rep_hash_used[pos] == 0u) {
            break;
        }
        if (state_->rep_hash_keys[pos] == packet_id) {
            return Status::DuplicatePacket;
        }
        pos = (pos + 1u) & mask;
    }

    // Already have >= K distinct packets:
    //   - Ignore higher/equal-coord surplus repairs in O(1).
    //   - Accept lower-coord out-of-order surplus repairs into an idle slot (< K),
    //     or evict the highest-coord retained repair slot (when == K) so decode()
    //     always gets the lowest possible field tier even on 100%-loss out-of-order streams!
    const bool already_enough = (received_source_count_ + received_repair_count_ >= K);
    if (already_enough && coord >= state_->max_rep_coord) {
        return Status::Ok;
    }

    const size_t copy_len = (pkt_tier == Tier::Tier8) ? S : len;
    if (received_repair_count_ < K) {
        const uint32_t slot = received_repair_count_;
        const size_t row_off = static_cast<size_t>(slot) * row_stride;
        fountain_unpack_to_planes(data, copy_len, S,
                                  state_->rep_plane[0] + row_off,
                                  state_->rep_plane[1] + row_off,
                                  state_->rep_plane[2] + row_off,
                                  state_->rep_plane[3] + row_off,
                                  row_stride);

        state_->rep_packet_id[slot] = packet_id;
        state_->rep_coord[slot] = coord;
        state_->rep_hash_keys[pos] = packet_id;
        state_->rep_hash_used[pos] = 1u;
        if (slot == 0u || coord > state_->max_rep_coord) {
            state_->max_rep_coord = coord;
            state_->max_rep_slot = slot;
        }
        ++received_repair_count_;
        const Tier base_tier = FountainEncoder::base_tier_for_k(K);
        const Tier max_rep_tier = tier_for_coord(state_->max_rep_coord);
        active_tier_ = (static_cast<uint8_t>(max_rep_tier) > static_cast<uint8_t>(base_tier))
                           ? max_rep_tier
                           : base_tier;
    } else {
        // received_repair_count_ == K and coord < state_->max_rep_coord:
        // Replace highest-coord retained repair slot via O(log K) binary max-heap and
        // maintain hash table via Knuth Alg R.
        if (!state_->rep_heap_built) {
            rep_heap_build(state_->rep_heap, state_->rep_coord, K);
            state_->rep_heap_built = true;
        }
        const uint32_t evict_slot = state_->rep_heap[0];
        const uint32_t evict_pid = state_->rep_packet_id[evict_slot];
        rep_hash_erase(state_->rep_hash_keys, state_->rep_hash_used, mask, evict_pid);
        rep_hash_insert(state_->rep_hash_keys, state_->rep_hash_used, mask, packet_id);

        const size_t row_off = static_cast<size_t>(evict_slot) * row_stride;
        fountain_unpack_to_planes(data, copy_len, S,
                                  state_->rep_plane[0] + row_off,
                                  state_->rep_plane[1] + row_off,
                                  state_->rep_plane[2] + row_off,
                                  state_->rep_plane[3] + row_off,
                                  row_stride);
        state_->rep_packet_id[evict_slot] = packet_id;
        state_->rep_coord[evict_slot] = coord;

        rep_heap_sift_down(state_->rep_heap, state_->rep_coord, K, 0u);
        const uint32_t new_max_s = state_->rep_heap[0];
        const uint32_t new_max_c = state_->rep_coord[new_max_s];
        state_->max_rep_coord = new_max_c;
        state_->max_rep_slot = new_max_s;
        const Tier base_tier = FountainEncoder::base_tier_for_k(K);
        const Tier max_rep_tier = tier_for_coord(new_max_c);
        active_tier_ = (static_cast<uint8_t>(max_rep_tier) > static_cast<uint8_t>(base_tier))
                           ? max_rep_tier
                           : base_tier;
    }
    return Status::Ok;
}

Status FountainDecoder::decode(uint8_t* const* out_src_ptrs,
                               ParallelForFn parallel_for) noexcept {
    if (state_ == nullptr || !state_->planes_populated || out_src_ptrs == nullptr) {
        return Status::InvalidArgument;
    }
    if (!can_decode()) {
        return Status::NeedMorePackets;
    }
    Workspace scratch_ws = Workspace::from_external(state_->scratch_buf, state_->scratch_bytes);
    return run_fountain_decode_impl(state_, config_, received_source_count_, received_repair_count_,
                                    out_src_ptrs, parallel_for, scratch_ws, /*borrowed=*/nullptr,
                                    active_tier_, stats_);
}

Status FountainDecoder::decode_block(uint32_t K,
                                     size_t S,
                                     const uint32_t* packet_ids,
                                     const uint8_t* const* packet_ptrs,
                                     const size_t* packet_lens,
                                     uint32_t packet_count,
                                     uint8_t* const* out_src_ptrs,
                                     Workspace& ws,
                                     ParallelForFn parallel_for,
                                     const FountainConfig& cfg) noexcept {
    const Workspace::Mark start_mark = ws.mark();
    auto fail_rollback = [&](Status err) noexcept -> Status {
        ws.rewind(start_mark);
        state_ = nullptr;
        k_ = 0u;
        domain_t_ = 0u;
        packet_bytes_ = 0u;
        received_source_count_ = 0u;
        received_repair_count_ = 0u;
        active_tier_ = Tier::Tier8;
        config_ = FountainConfig{};
        stats_ = FountainDecodeStats{};
        planes_populated_ = false;
        return err;
    };

    if (out_src_ptrs == nullptr ||
        (packet_count > 0u && (packet_ids == nullptr || packet_ptrs == nullptr))) {
        return fail_rollback(Status::InvalidArgument);
    }

    Status st = reset(K, S, ws, cfg);
    if (!is_ok(st)) {
        return fail_rollback(st);
    }

    // One-shot borrowed-input fastpath: index caller packet_ptrs directly without staging
    // 3+ MiB into src_plane/rep_plane (touches 0 bytes of src_plane/rep_plane for ZeroLoss,
    // RegA_Direct [4B-aligned S], RegA_Residual, complete_block_fastpath, and Compact Pure-B!).
    Workspace scratch_ws = Workspace::from_external(state_->scratch_buf, state_->scratch_bytes);
    const uint8_t** const src_wire_ptrs = scratch_ws.alloc<const uint8_t*>(K);
    const uint8_t** const rep_wire_ptrs = scratch_ws.alloc<const uint8_t*>(K);
    size_t* const rep_wire_lens = scratch_ws.alloc<size_t>(K);
    if (!src_wire_ptrs || !rep_wire_ptrs || !rep_wire_lens) {
        // Fallback to staged path if scratch is unusually tight.
        for (uint32_t i = 0u; i < packet_count; ++i) {
            const uint32_t pid = packet_ids[i];
            const size_t len = (packet_lens != nullptr)
                                   ? packet_lens[i]
                                   : FountainEncoder::packet_wire_bytes(S, K, pid);
            st = add_packet(pid, packet_ptrs[i], len);
            if (!is_ok(st)) {
                return fail_rollback(st);
            }
        }
        st = decode(out_src_ptrs, parallel_for);
        if (!is_ok(st)) {
            return fail_rollback(st);
        }
        return Status::Ok;
    }

    state_->planes_populated = false;
    planes_populated_ = false;

    const uint32_t T = state_->domain_t;
    const size_t wire_aligned = align_up(S, size_t{4u});
    const uint32_t mask = state_->rep_hash_mask;
    const Tier base_tier = FountainEncoder::base_tier_for_k(K);

    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = packet_ids[i];
        const uint8_t* const data = packet_ptrs[i];
        if (data == nullptr) {
            return fail_rollback(Status::InvalidArgument);
        }
        const size_t len = (packet_lens != nullptr)
                               ? packet_lens[i]
                               : FountainEncoder::packet_wire_bytes(S, K, pid);

        if (pid < K) {
            if (len != S && len != wire_aligned) {
                return fail_rollback(Status::InvalidSize);
            }
            if (state_->src_present[pid] != 0u) {
                return fail_rollback(Status::DuplicatePacket);
            }
            src_wire_ptrs[pid] = data;
            state_->src_present[pid] = 1u;
            ++received_source_count_;
            continue;
        }

        const uint64_t coord64 = static_cast<uint64_t>(T) + static_cast<uint64_t>(pid - K);
        if (coord64 >= FountainEncoder::kMaxCoordCount) {
            return fail_rollback(Status::CapacityExceeded);
        }
        const uint32_t coord = static_cast<uint32_t>(coord64);
        const Tier pkt_tier = FountainEncoder::packet_tier(K, pid);
        if (pkt_tier == Tier::Tier8) {
            if (len != S && len != wire_aligned) {
                return fail_rollback(Status::InvalidSize);
            }
        } else {
            if (len != wire_aligned) {
                return fail_rollback(Status::InvalidSize);
            }
        }

        uint32_t pos = hash_u32(pid) & mask;
        for (;;) {
            if (state_->rep_hash_used[pos] == 0u) {
                break;
            }
            if (state_->rep_hash_keys[pos] == pid) {
                return fail_rollback(Status::DuplicatePacket);
            }
            pos = (pos + 1u) & mask;
        }

        const bool already_enough = (received_source_count_ + received_repair_count_ >= K);
        if (already_enough && coord >= state_->max_rep_coord) {
            continue;
        }

        const size_t copy_len = (pkt_tier == Tier::Tier8) ? S : len;
        if (received_repair_count_ < K) {
            const uint32_t slot = received_repair_count_;
            rep_wire_ptrs[slot] = data;
            rep_wire_lens[slot] = copy_len;
            state_->rep_packet_id[slot] = pid;
            state_->rep_coord[slot] = coord;
            state_->rep_hash_keys[pos] = pid;
            state_->rep_hash_used[pos] = 1u;
            if (slot == 0u || coord > state_->max_rep_coord) {
                state_->max_rep_coord = coord;
                state_->max_rep_slot = slot;
            }
            ++received_repair_count_;
            const Tier max_rep_tier = tier_for_coord(state_->max_rep_coord);
            active_tier_ = (static_cast<uint8_t>(max_rep_tier) > static_cast<uint8_t>(base_tier))
                               ? max_rep_tier
                               : base_tier;
        } else {
            if (!state_->rep_heap_built) {
                rep_heap_build(state_->rep_heap, state_->rep_coord, K);
                state_->rep_heap_built = true;
            }
            const uint32_t evict_slot = state_->rep_heap[0];
            const uint32_t evict_pid = state_->rep_packet_id[evict_slot];
            rep_hash_erase(state_->rep_hash_keys, state_->rep_hash_used, mask, evict_pid);
            rep_hash_insert(state_->rep_hash_keys, state_->rep_hash_used, mask, pid);

            rep_wire_ptrs[evict_slot] = data;
            rep_wire_lens[evict_slot] = copy_len;
            state_->rep_packet_id[evict_slot] = pid;
            state_->rep_coord[evict_slot] = coord;

            rep_heap_sift_down(state_->rep_heap, state_->rep_coord, K, 0u);
            const uint32_t new_max_s = state_->rep_heap[0];
            const uint32_t new_max_c = state_->rep_coord[new_max_s];
            state_->max_rep_coord = new_max_c;
            state_->max_rep_slot = new_max_s;
            const Tier max_rep_tier = tier_for_coord(new_max_c);
            active_tier_ = (static_cast<uint8_t>(max_rep_tier) > static_cast<uint8_t>(base_tier))
                               ? max_rep_tier
                               : base_tier;
        }
    }

    if ((received_source_count_ + received_repair_count_) < K) {
        return fail_rollback(Status::NeedMorePackets);
    }

    const BorrowedWireInputs borrowed{src_wire_ptrs, rep_wire_ptrs, rep_wire_lens};
    st = run_fountain_decode_impl(state_, config_, received_source_count_, received_repair_count_,
                                  out_src_ptrs, parallel_for, scratch_ws, &borrowed,
                                  active_tier_, stats_);
    if (!is_ok(st)) {
        return fail_rollback(st);
    }
    return Status::Ok;
}

}  // namespace serval
